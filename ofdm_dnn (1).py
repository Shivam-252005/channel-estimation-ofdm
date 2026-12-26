#!/usr/bin/env python3
"""
Deep learning channel estimation and signal detection for OFDM systems (single-file version).

Paper     : Ye, Li, Juang, "Power of Deep Learning for Channel Estimation and Signal Detection
            in OFDM Systems", IEEE Wireless Communications Letters, 2018
            https://arxiv.org/abs/1708.08514
Original  : https://github.com/haoyye/OFDM_DNN
This file : Python 3.10+ / TensorFlow 2 (Keras) port, reproducing Figs. 3-7 of the paper.

CONTENTS
    1. Imports
    2. Configuration: constants, scenarios, presets, command-line options
    3. Channel sources: WINNER II dataset and synthetic generator
    4. OFDM link simulator
    5. Conventional receivers: LS and MMSE
    6. DNN: model, training, BER evaluation
    7. Experiment helpers: caching and plotting
    8. Commands: prepare, train, test, fig3 ... fig7, all
    9. Entry point

SETUP
    pip install numpy "tensorflow>=2.16" matplotlib
    git clone https://github.com/haoyye/OFDM_DNN
    python ofdm_dnn.py prepare --zip_dir OFDM_DNN/H_dataset --out data     # once, about 1.5 GB

RUN
    P=OFDM_DNN/DNN_Detection                        # the authors' pilot files
    python ofdm_dnn.py all   --preset short --pilot_dir $P        # Figs. 3-7
    python ofdm_dnn.py fig3  --preset short --pilot_dir $P        # one figure
    python ofdm_dnn.py train --scenario p64 --snr 20 --pilot_dir $P
    python ofdm_dnn.py test  --scenario p64 --snr 20 --pilot_dir $P
    python ofdm_dnn.py <command> --help                           # all options

    Outputs go to results/ (figures, BER tables) and models/ (trained networks).
    Finished SNR points and models are cached, so an interrupted run can be restarted.

FIGURES
    fig3  BER vs SNR of DNN, LS and MMSE with 64 pilots and with 8 pilots
    fig4  Same comparison without a cyclic prefix
    fig5  Clipping noise, clipping ratio 1 (MMSE vs DNN)
    fig6  8 pilots + no CP + clipping, with the ideal-condition DNN as reference
    fig7  Robustness: train on 24 paths / delay 16, test on other channel statistics
    (Figs. 1 and 2 of the paper are block diagrams, so there is nothing to simulate.)

    Fig. 7 caveat: the WINNER II generator is not available, so this experiment trains AND tests
    on a synthetic multipath generator, with mismatch values chosen here (the paper lists none).

RUN-SIZE PRESETS
    preset   training steps   channel files (train/test)   test frames   use
    smoke             1,500          5 / 2                      20,000   check that it runs
    short            20,000         30 / 5                     100,000   quick look (default)
    medium          150,000        100 / 20                    200,000   clearer trends
    paper         1,000,000        300 / 100                   500,000   authors' training length

WHY THE DNN CAN END UP WORSE THAN MMSE
    1. The default preset trains for far fewer steps than the paper (20,000 vs 1,000,000).
    2. The MMSE baseline is strong: it is given the channel statistics and the exact SNR.
    3. Each network is trained at a single SNR and predicts only 16 of the 128 bits.
    4. Raw inputs are small, so learning starts slowly (--input_scale 8 helped slightly;
       the default of 1 follows the paper).
"""

# =============================================================================
# 1. IMPORTS
# =============================================================================
# TensorFlow and matplotlib are imported inside the functions that need them, so
# commands such as `prepare` and `--help` start quickly.
import argparse
import csv
import glob
import os
import queue
import sys
import threading
import time
import zipfile
from dataclasses import dataclass

import numpy as np

# Hide TensorFlow's informational messages (must be set before TensorFlow is imported).
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


# =============================================================================
# 2. CONFIGURATION
# =============================================================================
K = 64              # number of subcarriers
CP = 16             # cyclic prefix length (samples)
MU = 2              # bits per symbol (QPSK)
N_BITS = K * MU     # 128 payload bits per OFDM data block
N_IN = 4 * K        # DNN input: Re/Im of the pilot block + Re/Im of the data block
N_OUT = 16          # bits predicted by one network


@dataclass(frozen=True)
class Scenario:
    """One receiver condition."""
    name: str
    pilots: int              # number of pilot subcarriers
    cp: bool                 # is a cyclic prefix used?
    clip: float | None       # clipping ratio CR = A / sigma, None = no clipping
    title: str               # human-readable label


# The five receiver conditions used in Figs. 3-6
SCENARIOS = {
    "p64":  Scenario("p64", 64, True, None, "64 pilots, CP"),
    "p8":   Scenario("p8", 8, True, None, "8 pilots, CP"),
    "nocp": Scenario("nocp", 64, False, None, "64 pilots, no CP"),
    "clip": Scenario("clip", 64, True, 1.0, "64 pilots, CP, clipping (CR=1)"),
    "all":  Scenario("all", 8, False, 1.0, "8 pilots, no CP, clipping (CR=1)"),
}

DEFAULT_SNRS = [5, 10, 15, 20, 25, 30]      # dB

# How long / how big a run is. 'paper' mirrors the original code (20000 epochs x 50 batches).
PRESETS = {
    "smoke":  dict(steps=1_500,     train_files=5,   test_files=2,   num_test=20_000),
    "short":  dict(steps=20_000,    train_files=30,  test_files=5,   num_test=100_000),
    "medium": dict(steps=150_000,   train_files=100, test_files=20,  num_test=200_000),
    "paper":  dict(steps=1_000_000, train_files=300, test_files=100, num_test=500_000),
}


def add_common_args(p):
    """Add the options shared by every experiment command."""
    g = p.add_argument_group("data")
    g.add_argument("--data_dir", default="data", help="folder holding the extracted H_dataset")
    g.add_argument("--pilot_dir", default="pilots",
                   help="folder with Pilot_<P> files (OFDM_DNN/DNN_Detection has the authors' pilots)")

    g = p.add_argument_group("run size (--preset fills these; explicit flags override it)")
    g.add_argument("--preset", default="short", choices=list(PRESETS))
    g.add_argument("--steps", type=int, default=None, help="training steps (1 step = 1 batch)")
    g.add_argument("--train_files", type=int, default=None, help="how many of files 1..300")
    g.add_argument("--test_files", type=int, default=None, help="how many of files 301..400")
    g.add_argument("--num_test", type=int, default=None, help="random test frames per SNR point")

    g = p.add_argument_group("training")
    g.add_argument("--batch", type=int, default=1000, help="frames per training batch")
    g.add_argument("--lr", type=float, default=1e-3, help="initial learning rate")
    g.add_argument("--lr_decay_steps", type=int, default=None,
                   help="divide lr by 5 every N steps (default: steps/3)")
    g.add_argument("--workers", type=int, default=2, help="threads generating training frames")
    g.add_argument("--input_scale", type=float, default=1.0,
                   help="multiply DNN inputs by this (1 = as in the paper)")
    g.add_argument("--pred_start", type=int, default=16, help="first of the 16 predicted bits")
    g.add_argument("--snrs", type=float, nargs="+", default=DEFAULT_SNRS, help="SNR grid in dB")

    g = p.add_argument_group("output")
    g.add_argument("--model_dir", default="models")
    g.add_argument("--results_dir", default="results")
    g.add_argument("--retrain", action="store_true", help="ignore cached models / results")
    g.add_argument("--seed", type=int, default=0)
    return p


def resolve_args(args):
    """Fill preset-controlled options that were left unset."""
    for k, v in PRESETS[args.preset].items():
        if getattr(args, k, None) is None:
            setattr(args, k, v)
    if args.lr_decay_steps is None:
        args.lr_decay_steps = max(1, args.steps // 3)
    return args


# =============================================================================
# 3. CHANNEL SOURCES
# =============================================================================
# A "channel source" is any object with sample(n, rng) returning an (n, taps)
# complex array of channel impulse responses.

def prepare_dataset(zip_dir, out_dir):
    """Join H_dataset.zip.001..004 and extract the result (about 1.5 GB)."""
    parts = sorted(glob.glob(os.path.join(zip_dir, "H_dataset.zip.0*")))
    if not parts:
        sys.exit(f"No H_dataset.zip.00x files found in {zip_dir}")
    os.makedirs(out_dir, exist_ok=True)

    joined = os.path.join(out_dir, "_H_dataset_joined.zip")
    print(f"Joining {len(parts)} parts ...")
    with open(joined, "wb") as dst:
        for p in parts:
            with open(p, "rb") as src:
                while chunk := src.read(1 << 24):       # copy in 16 MB pieces
                    dst.write(chunk)

    print("Extracting ...")
    with zipfile.ZipFile(joined) as z:
        z.extractall(out_dir)
    os.remove(joined)
    print("Done. Channel files are in", find_channel_dir(out_dir))


def find_channel_dir(data_dir):
    """Locate the folder that holds 1.txt, 2.txt, ..."""
    for d in (data_dir, os.path.join(data_dir, "H_dataset"),
              os.path.join(data_dir, "H_dataset", "H_dataset")):
        if os.path.isfile(os.path.join(d, "1.txt")):
            return d
    sys.exit(f"Could not find 1.txt under {data_dir}. Run the 'prepare' command first.")


def load_channels(data_dir, first, last):
    """Load files first..last (inclusive). Each line = 16 real + 16 imaginary taps.

    The parsed array is cached as a .npy file to make later runs faster.
    """
    d = find_channel_dir(data_dir)
    cache = os.path.join(d, f"cache_{first}_{last}.npy")
    if os.path.isfile(cache):
        return np.load(cache)

    out, t0 = [], time.time()
    for i in range(first, last + 1):
        with open(os.path.join(d, f"{i}.txt")) as f:
            a = np.fromstring(f.read(), sep=" ", dtype=np.float32).reshape(-1, 32)
        out.append((a[:, :16] + 1j * a[:, 16:]).astype(np.complex64))
        if (i - first + 1) % 50 == 0:
            print(f"  loaded {i - first + 1} files ({time.time() - t0:.0f}s)", flush=True)

    h = np.concatenate(out)
    try:
        np.save(cache, h)
    except OSError:
        pass                                            # caching is optional
    return h


class DatasetChannels:
    """Draws channels at random from an array of shape (n, taps)."""

    def __init__(self, h):
        self.h = h

    def sample(self, n, rng):
        return self.h[rng.integers(0, len(self.h), n)]


class SyntheticChannels:
    """Synthetic sample-spaced multipath channel, used only for Fig. 7.

    `paths` rays with random integer delays in [0, max_delay), exponentially decaying power,
    Rayleigh gains and unit average energy. It is a stand-in for WINNER II.
    """

    def __init__(self, paths=24, max_delay=16, decay=None):
        self.paths, self.max_delay = paths, max_delay
        self.taps = max(max_delay, 16)
        self.decay = decay if decay else max_delay / 4.0

    def sample(self, n, rng):
        delay = rng.integers(0, self.max_delay, (n, self.paths))
        power = np.exp(-delay / self.decay)
        gain = np.sqrt(power / 2) * (rng.standard_normal((n, self.paths)) +
                                     1j * rng.standard_normal((n, self.paths)))
        h = np.zeros((n, self.taps), dtype=np.complex64)
        rows = np.arange(n)
        for k in range(self.paths):                     # add each ray into its delay tap
            h[rows, delay[:, k]] += gain[:, k]
        h /= np.sqrt(np.mean(np.sum(np.abs(h) ** 2, axis=1)))   # unit average energy
        return h


def load_train_test(args):
    """Same split as the authors' code: files 1-300 for training, 301-400 for testing."""
    print(f"Loading {args.train_files} training and {args.test_files} test channel files ...",
          flush=True)
    htr = load_channels(args.data_dir, 1, args.train_files)
    hte = load_channels(args.data_dir, 301, 300 + args.test_files)
    print(f"  train channels: {len(htr)}   test channels: {len(hte)}", flush=True)
    return DatasetChannels(htr), DatasetChannels(hte)


# =============================================================================
# 4. OFDM LINK SIMULATOR
# =============================================================================
# One frame = one pilot OFDM block + one data block sent through the same channel.

def qpsk(bits):
    """Map pairs of bits to QPSK symbols (first bit -> real part, second -> imaginary part)."""
    b = bits.reshape(bits.shape[:-1] + (-1, 2))
    return ((2 * b[..., 0] - 1) + 1j * (2 * b[..., 1] - 1)).astype(np.complex64)


def rand_qpsk(rng, shape):
    """Random QPSK symbols with the given shape."""
    return qpsk(rng.integers(0, 2, shape[:-1] + (shape[-1] * 2,)))


def load_pilots(P, pilot_dir):
    """Read the pilot bits from Pilot_<P>, creating the file if it does not exist."""
    path = os.path.join(pilot_dir, f"Pilot_{P}")
    if os.path.isfile(path):
        bits = np.loadtxt(path, delimiter=",").astype(np.int64)
        if bits.size != P * MU:
            sys.exit(f"{path} has {bits.size} bits, expected {P * MU}")
    else:
        os.makedirs(pilot_dir, exist_ok=True)
        bits = np.random.default_rng(0).integers(0, 2, P * MU)
        np.savetxt(path, bits, delimiter=",")
        print(f"Created pilot file {path}")
    return qpsk(bits)


class OFDMSim:
    """Scenario-aware simulator (pilots / CP / clipping).

    The SNR is set per frame: noise power = mean received power * 10^(-SNR/10).
    Without CP, the prefix is the tail of an unrelated random block (as in the authors' code).
    """

    def __init__(self, scenario, pilot_dir="pilots", seed=0):
        assert K % scenario.pilots == 0, "pilots must divide 64"
        self.scn = scenario
        self.P, self.cp, self.clip = scenario.pilots, scenario.cp, scenario.clip
        self.pilot_dir = pilot_dir
        self.pc = np.arange(K)[:: K // self.P]          # pilot subcarrier indices
        self.pv = load_pilots(self.P, pilot_dir)        # pilot symbol values
        self.rng = np.random.default_rng(seed)

    def clone(self, seed):
        """Same scenario with an independent random generator."""
        return OFDMSim(self.scn, self.pilot_dir, seed)

    def _tx(self, X):
        """Frequency-domain symbols -> transmitted time-domain signal."""
        x = np.fft.ifft(X, axis=1)
        if self.cp:
            pre = x[:, -CP:]                            # real cyclic prefix
        else:
            pre = np.fft.ifft(rand_qpsk(self.rng, X.shape), axis=1)[:, -CP:]   # interference
        s = np.concatenate([pre, x], axis=1)
        if self.clip:                                   # limit amplitude to CR * rms
            sigma = np.sqrt(np.mean(np.abs(s) ** 2, axis=1, keepdims=True))
            s = s * np.minimum(1.0, self.clip * sigma / np.maximum(np.abs(s), 1e-12))
        return s

    def _rx(self, s, h, snr_db):
        """Apply the channel and noise, then remove the prefix."""
        B, N = s.shape
        L = h.shape[1]
        y = np.zeros((B, N + L - 1), dtype=np.complex64)
        for l in range(L):                              # batched linear convolution
            y[:, l:l + N] += h[:, l:l + 1] * s
        p = np.mean(np.abs(y) ** 2, axis=1, keepdims=True)
        sig = np.sqrt(p * 10 ** (-snr_db / 10) / 2)     # noise std per real dimension
        n = sig * (self.rng.standard_normal(y.shape) + 1j * self.rng.standard_normal(y.shape))
        return (y + n.astype(np.complex64))[:, CP:CP + K]

    def frame(self, bits, h, snr_db):
        """bits (B,128) of 0/1 and h (B,taps) -> received time-domain pilot and data blocks."""
        Xp = rand_qpsk(self.rng, (B := bits.shape[0], K))   # non-pilot carriers are random
        Xp[:, self.pc] = self.pv
        Xd = qpsk(bits)
        return self._rx(self._tx(Xp), h, snr_db), self._rx(self._tx(Xd), h, snr_db)

    def batch(self, source, n, snr_db, rng):
        """Random bits + random channels -> (bits, Yp, Yd)."""
        bits = rng.integers(0, 2, (n, N_BITS))
        Yp, Yd = self.frame(bits, source.sample(n, rng), snr_db)
        return bits, Yp, Yd


def features(Yp, Yd):
    """DNN input = [Re Yp, Im Yp, Re Yd, Im Yd] in the time domain (256 numbers)."""
    return np.concatenate([Yp.real, Yp.imag, Yd.real, Yd.imag], axis=1).astype(np.float32)


# =============================================================================
# 5. CONVENTIONAL RECEIVERS: LS AND MMSE
# =============================================================================
class Baselines:
    """Pilot-based LS and MMSE channel estimation followed by zero-forcing detection."""

    def __init__(self, sim, source, n_stat=200_000):
        """The MMSE estimator is given the channel statistics (correlation + average energy),
        learned from `n_stat` channels of the training source, as in the paper."""
        self.sim = sim
        h = source.sample(n_stat, np.random.default_rng(0))
        Hf = np.fft.fft(h, n=K, axis=1)
        self.R = (Hf.T @ Hf.conj()) / len(Hf)           # frequency correlation matrix
        self.energy = float(np.mean(np.sum(np.abs(h) ** 2, axis=1)))
        grid = np.arange(K)
        # Linear interpolation matrix from the P pilots to all K subcarriers (K x P)
        self.M = np.stack([np.interp(grid, sim.pc, np.eye(sim.P)[j]) for j in range(sim.P)],
                          axis=1).astype(np.float32)

    def _bits(self, Yd, Hest):
        """One-tap zero-forcing equalisation and QPSK hard decision."""
        Xh = np.fft.fft(Yd, axis=1) / Hest
        out = np.empty((Yd.shape[0], N_BITS), dtype=np.int8)
        out[:, 0::2] = Xh.real > 0
        out[:, 1::2] = Xh.imag > 0
        return out

    def _hls(self, Yp):
        """Least-squares channel estimate at the pilot subcarriers."""
        return np.fft.fft(Yp, axis=1)[:, self.sim.pc] / self.sim.pv

    def ls(self, Yp, Yd, snr_db):
        """LS estimate, interpolated if there are fewer than 64 pilots."""
        Hls = self._hls(Yp)
        return self._bits(Yd, Hls if self.sim.P == K else Hls @ self.M.T)

    def mmse(self, Yp, Yd, snr_db):
        """Linear MMSE estimate over the pilots."""
        pc = self.sim.pc
        noise = self.energy * 10 ** (-snr_db / 10)      # noise variance of the LS estimate
        W = self.R[:, pc] @ np.linalg.inv(self.R[np.ix_(pc, pc)] + noise * np.eye(len(pc)))
        return self._bits(Yd, self._hls(Yp) @ W.T)


# =============================================================================
# 6. DNN: MODEL, TRAINING AND EVALUATION
# =============================================================================
def build_model(lr=1e-3, decay_steps=100_000, input_scale=1.0):
    """The paper's fully connected network: 256-500-250-120-16."""
    import tensorflow as tf
    init = tf.keras.initializers.TruncatedNormal(stddev=0.1)

    def dense(n, act):
        return tf.keras.layers.Dense(n, activation=act, kernel_initializer=init,
                                     bias_initializer=init)

    layers = [tf.keras.layers.Input(shape=(N_IN,))]
    if input_scale != 1.0:
        layers.append(tf.keras.layers.Rescaling(input_scale))
    layers += [dense(500, "relu"), dense(250, "relu"), dense(120, "relu"),
               dense(N_OUT, "sigmoid")]                 # one probability per bit
    model = tf.keras.Sequential(layers)
    sched = tf.keras.optimizers.schedules.ExponentialDecay(lr, decay_steps, 0.2, staircase=True)
    model.compile(optimizer=tf.keras.optimizers.RMSprop(sched), loss="mse")
    return model


def evaluate(sim, model, base, source, snr_db, n_frames, lo, hi, seed=123, chunk=20_000):
    """BER of the DNN / LS / MMSE on identical random frames, over bits lo..hi-1.

    Pass model=None to skip the DNN or base=None to skip LS and MMSE (skipped entries read 0).
    """
    rng = np.random.default_rng(seed)
    sim = sim.clone(seed + 1)
    errs = {"DNN": 0, "LS": 0, "MMSE": 0}
    total = done = 0
    while done < n_frames:                              # work in chunks to limit memory use
        n = min(chunk, n_frames - done)
        bits, Yp, Yd = sim.batch(source, n, snr_db, rng)
        tgt = bits[:, lo:hi]
        if model is not None:
            pred = model.predict(features(Yp, Yd), batch_size=10_000, verbose=0)
            errs["DNN"] += int(np.sum((pred > 0.5) != (tgt > 0.5)))
        if base is not None:
            errs["LS"] += int(np.sum(base.ls(Yp, Yd, snr_db)[:, lo:hi] != tgt))
            errs["MMSE"] += int(np.sum(base.mmse(Yp, Yd, snr_db)[:, lo:hi] != tgt))
        total += tgt.size
        done += n
    return {k: v / total for k, v in errs.items()}


def train_dnn(scn, train_src, test_src, snr_db, args, verbose=True):
    """Train one network for one scenario at one SNR.

    Training frames (fresh bits, channel and noise every step) are generated on the fly by
    background threads and passed to the training loop through a queue.
    """
    lo, hi = args.pred_start, args.pred_start + N_OUT
    model = build_model(args.lr, args.lr_decay_steps, args.input_scale)
    sim = OFDMSim(scn, args.pilot_dir, args.seed + 1)   # also used for monitoring BER
    q, stop = queue.Queue(maxsize=8), threading.Event()

    def producer(k):
        psim = OFDMSim(scn, args.pilot_dir, args.seed + 100 + k)
        rng = np.random.default_rng(args.seed + 200 + k)
        while not stop.is_set():
            bits, Yp, Yd = psim.batch(train_src, args.batch, snr_db, rng)
            item = (features(Yp, Yd), bits[:, lo:hi].astype(np.float32))
            while not stop.is_set():                    # wait for room, but stay stoppable
                try:
                    q.put(item, timeout=0.5)
                    break
                except queue.Full:
                    pass

    for k in range(max(1, args.workers)):
        threading.Thread(target=producer, args=(k,), daemon=True).start()

    log_every = max(1, args.steps // 10)                # report about 10 times
    t0, run = time.time(), 0.0
    try:
        for step in range(1, args.steps + 1):
            x, y = q.get()
            run += model.train_on_batch(x, y)
            if verbose and (step % log_every == 0 or step == args.steps):
                ber = evaluate(sim, model, None, test_src, snr_db, 20_000, lo, hi)["DNN"]
                print(f"  [{scn.name} @ {snr_db:g} dB] step {step}/{args.steps}  "
                      f"loss {run / log_every:.4f}  test BER {ber:.4f}  "
                      f"({time.time() - t0:.0f}s)", flush=True)
                run = 0.0
    finally:
        stop.set()                                      # shut the producer threads down
    return model


# =============================================================================
# 7. EXPERIMENT HELPERS: CACHING AND PLOTTING
# =============================================================================
STYLE = {"DNN": ("tab:red", "o"), "MMSE": ("tab:blue", "^"), "LS": ("tab:green", "s")}


def run_tag(args):
    """Suffix that identifies a run in file names."""
    return f"steps{args.steps}" + (
        f"_scale{args.input_scale:g}" if args.input_scale != 1.0 else "")


def model_file(args, name, snr):
    return os.path.join(args.model_dir, f"{name}_snr{snr:g}_{run_tag(args)}.keras")


def ber_vs_snr(scn_name, args, train_src, test_src):
    """Train (or reload) one DNN per SNR and measure the DNN / LS / MMSE BER.

    Resumable: results are cached in results/ber_<scenario>_<run>.csv and models in models/.
    """
    scn = SCENARIOS[scn_name]
    os.makedirs(args.results_dir, exist_ok=True)
    path = os.path.join(args.results_dir, f"ber_{scn_name}_{run_tag(args)}.csv")

    rows = {}                                           # snr -> {method: BER}
    if os.path.isfile(path) and not args.retrain:
        with open(path) as f:
            rows = {float(r["snr_db"]): {k: float(r[k]) for k in ("DNN", "LS", "MMSE")}
                    for r in csv.DictReader(f)}

    todo = [s for s in args.snrs if s not in rows]
    if todo:
        import tensorflow as tf
        sim = OFDMSim(scn, args.pilot_dir, args.seed)
        base = Baselines(sim, train_src)
        lo, hi = args.pred_start, args.pred_start + N_OUT
        for snr in todo:
            mf = model_file(args, scn_name, snr)
            if os.path.isfile(mf) and not args.retrain:
                model = tf.keras.models.load_model(mf)
            else:
                print(f"\n== {scn.title}: training at {snr:g} dB", flush=True)
                model = train_dnn(scn, train_src, test_src, snr, args)
                os.makedirs(args.model_dir, exist_ok=True)
                model.save(mf)
            rows[snr] = evaluate(sim, model, base, test_src, snr, args.num_test, lo, hi)
            print(f"== {scn.title} @ {snr:g} dB:  DNN {rows[snr]['DNN']:.5f}  "
                  f"MMSE {rows[snr]['MMSE']:.5f}  LS {rows[snr]['LS']:.5f}", flush=True)
            write_ber_csv(path, rows)                   # save after every SNR point
    return [dict(snr_db=s, **rows[s]) for s in sorted(rows) if s in args.snrs]


def write_ber_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["snr_db", "DNN", "LS", "MMSE"])
        for s in sorted(rows):
            w.writerow([s, rows[s]["DNN"], rows[s]["LS"], rows[s]["MMSE"]])


def plot_figure(fig_name, title, items, args, train_src, test_src, floor=1e-6):
    """Plot BER vs SNR into results/<fig_name>_<run>.png.

    items = [(scenario, [methods], label_suffix, linestyle), ...]
    BER values below `floor` are clipped so they can be drawn on a log axis.
    """
    import matplotlib
    matplotlib.use("Agg")                               # no display needed
    import matplotlib.pyplot as plt

    plt.figure(figsize=(6.4, 4.8))
    for scn_name, methods, suffix, ls in items:
        rows = ber_vs_snr(scn_name, args, train_src, test_src)
        snr = [r["snr_db"] for r in rows]
        for m in methods:
            c, mk = STYLE[m]
            plt.semilogy(snr, [max(r[m], floor) for r in rows], ls, color=c, marker=mk,
                         label=f"{m}{suffix}")
    plt.xlabel("SNR (dB)")
    plt.ylabel("BER")
    plt.title(title, fontsize=10)
    plt.grid(True, which="both", alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    out = os.path.join(args.results_dir, f"{fig_name}_{run_tag(args)}.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print("Saved", out)
    return out


# =============================================================================
# 8. COMMANDS
# =============================================================================
# ---------------------------------------------------------------- prepare / train / test
def cmd_prepare(a):
    """Join and extract the WINNER II channel dataset (run once)."""
    prepare_dataset(a.zip_dir, a.out)


def cmd_train(a):
    """Train ONE network for one scenario and one SNR."""
    train_src, test_src = load_train_test(a)
    model = train_dnn(SCENARIOS[a.scenario], train_src, test_src, a.snr, a)
    os.makedirs(a.model_dir, exist_ok=True)
    path = model_file(a, a.scenario, a.snr)
    model.save(path)
    print("Saved model:", path)


def cmd_test(a):
    """Test a trained network on random bits and unseen channels; compare with LS and MMSE."""
    import tensorflow as tf
    scn = SCENARIOS[a.scenario]
    train_src, test_src = load_train_test(a)
    sim = OFDMSim(scn, a.pilot_dir, a.seed)
    base = Baselines(sim, train_src)
    lo, hi = a.pred_start, a.pred_start + N_OUT
    model = tf.keras.models.load_model(a.model or model_file(a, a.scenario, a.snr))

    print(f"\n{scn.title}, SNR {a.snr:g} dB, {a.num_test} random frames")
    for k, v in evaluate(sim, model, base, test_src, a.snr, a.num_test, lo, hi).items():
        print(f"  BER {k:5s}: {v:.5f}")

    # Show the sent and detected bits of one frame
    bits, Yp, Yd = sim.clone(a.seed + 99).batch(test_src, 1, a.snr,
                                                np.random.default_rng(a.seed + 99))
    pred = (model.predict(features(Yp, Yd), verbose=0) > 0.5).astype(int)[0]
    print(f"\nOne random test frame, payload bits {lo}..{hi - 1}:")
    print("  sent    :", "".join(map(str, bits[0, lo:hi])))
    print("  detected:", "".join(map(str, pred)))


# ---------------------------------------------------------------- Figs. 3-6
# command -> (output file name, plot title, curves to draw)
FIGURES = {
    "fig3": ("fig3_pilots", "Fig. 3: DNN vs LS / MMSE, 64 and 8 pilots",
             [("p64", ["LS", "MMSE", "DNN"], " (64 pilots)", "-"),
              ("p8", ["LS", "MMSE", "DNN"], " (8 pilots)", "--")]),
    "fig4": ("fig4_no_cp", "Fig. 4: no cyclic prefix (64 pilots)",
             [("nocp", ["LS", "MMSE", "DNN"], "", "-")]),
    "fig5": ("fig5_clipping", "Fig. 5: clipping noise, CR = 1 (64 pilots)",
             [("clip", ["MMSE", "DNN"], "", "-")]),
    "fig6": ("fig6_combined", "Fig. 6: 8 pilots + no CP + clipping",
             [("all", ["MMSE", "DNN"], " (all adversities)", "-"),
              ("p64", ["DNN"], " (ideal: 64 pilots, CP, no clipping)", ":")]),
}


def run_figure(key, a):
    """Produce one of Figs. 3-6."""
    fig_name, title, items = FIGURES[key]
    train_src, test_src = load_train_test(a)
    plot_figure(fig_name, title, items, a, train_src, test_src)


# ---------------------------------------------------------------- Fig. 7
TRAIN_CFG = (24, 16)            # (paths, max delay) used for training
PATHS = [8, 16, 24, 32, 40]     # test these path counts, with delay 16
DELAYS = [8, 12, 16, 20]        # test these delays, with 24 paths (20 > CP = 16, so some ISI)


def cfg_name(c):
    return f"paths={c[0]},delay={c[1]}"


def cmd_fig7(a):
    """Robustness to a mismatch between training and deployment channel statistics."""
    scn = SCENARIOS["p64"]
    configs = sorted({(n, 16) for n in PATHS} | {(24, d) for d in DELAYS} | {TRAIN_CFG})
    os.makedirs(a.results_dir, exist_ok=True)
    path = os.path.join(a.results_dir, f"ber_fig7_{run_tag(a)}.csv")

    rows = {}                                           # (snr, config) -> (DNN BER, MMSE BER)
    if os.path.isfile(path) and not a.retrain:
        with open(path) as f:
            rows = {(float(r["snr_db"]), r["config"]): (float(r["DNN"]), float(r["MMSE"]))
                    for r in csv.DictReader(f)}

    todo = [s for s in a.snrs if any((s, cfg_name(c)) not in rows for c in configs)]
    if todo:
        import tensorflow as tf
        train_src = SyntheticChannels(*TRAIN_CFG)
        sim = OFDMSim(scn, a.pilot_dir, a.seed)
        base = Baselines(sim, train_src)                # MMSE knows the TRAINING statistics only
        lo, hi = a.pred_start, a.pred_start + N_OUT
        for snr in todo:
            mf = model_file(a, "fig7", snr)
            if os.path.isfile(mf) and not a.retrain:
                model = tf.keras.models.load_model(mf)
            else:
                print(f"\n== Fig 7: training at {snr:g} dB on {cfg_name(TRAIN_CFG)}", flush=True)
                model = train_dnn(scn, train_src, SyntheticChannels(*TRAIN_CFG), snr, a)
                os.makedirs(a.model_dir, exist_ok=True)
                model.save(mf)
            for c in configs:
                r = evaluate(sim, model, base, SyntheticChannels(*c), snr, a.num_test, lo, hi)
                rows[(snr, cfg_name(c))] = (r["DNN"], r["MMSE"])
                print(f"   {snr:g} dB  {cfg_name(c):22s} DNN {r['DNN']:.5f}  "
                      f"MMSE {r['MMSE']:.5f}", flush=True)
            with open(path, "w", newline="") as f:      # save after every SNR point
                w = csv.writer(f)
                w.writerow(["snr_db", "config", "DNN", "MMSE"])
                for (s, c), (d, m) in sorted(rows.items()):
                    w.writerow([s, c, d, m])

    plot_fig7(a, rows)


def plot_fig7(a, rows):
    """Two panels: mismatch in number of paths, and mismatch in maximum delay."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, group, label in ((axes[0], [(n, 16) for n in PATHS], "number of paths"),
                             (axes[1], [(24, d) for d in DELAYS], "max delay")):
        for c in group:
            snr = [s for s in sorted(a.snrs) if (s, cfg_name(c)) in rows]
            ber = [max(rows[(s, cfg_name(c))][0], 1e-6) for s in snr]
            matched = c == TRAIN_CFG
            ax.semilogy(snr, ber, "-o" if matched else "--s", lw=2.5 if matched else 1.2,
                        label=f"DNN, test {cfg_name(c)}" + (" (matched)" if matched else ""))
        snr = [s for s in sorted(a.snrs) if (s, cfg_name(TRAIN_CFG)) in rows]
        ax.semilogy(snr, [max(rows[(s, cfg_name(TRAIN_CFG))][1], 1e-6) for s in snr], ":",
                    color="k", label="MMSE (matched stats)")
        ax.set_xlabel("SNR (dB)")
        ax.set_title(f"Mismatch in {label}", fontsize=10)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("BER")
    fig.suptitle("Fig. 7: train 24 paths / delay 16, test on mismatched channels", fontsize=10)
    fig.tight_layout()
    out = os.path.join(a.results_dir, f"fig7_robustness_{run_tag(a)}.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("Saved", out)


def cmd_all(a):
    """Run Figs. 3-7 one after another."""
    for key in FIGURES:
        print(f"\n######## {key}", flush=True)
        run_figure(key, a)
    print("\n######## fig7", flush=True)
    cmd_fig7(a)


# =============================================================================
# 9. ENTRY POINT
# =============================================================================
def build_parser():
    parser = argparse.ArgumentParser(
        description="DNN channel estimation and signal detection for OFDM.")
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name, func, help_text, common=True):
        p = sub.add_parser(name, help=help_text, description=help_text)
        p.set_defaults(func=func)
        return add_common_args(p) if common else p

    p = add("prepare", cmd_prepare, "join and extract the channel dataset", common=False)
    p.add_argument("--zip_dir", required=True, help="folder with H_dataset.zip.001 .. .004")
    p.add_argument("--out", default="data")

    for name, func, text in (("train", cmd_train, "train one network"),
                             ("test", cmd_test, "test a trained network against LS / MMSE")):
        p = add(name, func, text)
        p.add_argument("--scenario", default="p64", choices=list(SCENARIOS))
        p.add_argument("--snr", type=float, default=20)
        if name == "test":
            p.add_argument("--model", default=None,
                           help="path to a .keras file (default: from --scenario/--snr/--preset)")

    for key, (_, title, _) in FIGURES.items():
        add(key, lambda a, key=key: run_figure(key, a), title)
    add("fig7", cmd_fig7, "Fig. 7: robustness to channel mismatch")
    add("all", cmd_all, "run Figs. 3-7")
    return parser


def main():
    args = build_parser().parse_args()
    if args.command != "prepare":
        resolve_args(args)
    args.func(args)


if __name__ == "__main__":
    main()
