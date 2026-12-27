#!/usr/bin/env python3
"""
CNN receiver for OFDM channel estimation and signal detection.

Paper    : Honkala et al., DeepRx (CNN), https://arxiv.org/abs/2005.01494
Based on : your ofdm_dnn.py (same simulator, channel split, LS / MMSE baselines and test frames)
Training : one network per scenario, trained over -4..32 dB (as in DeepRx)
Figures  : Figs. 3-7, as in ofdm_dnn.py

RUN
    pip install numpy "tensorflow>=2.16" matplotlib
    python cnn_ofdm.py prepare --zip_dir OFDM_DNN/H_dataset --out data
    python cnn_ofdm.py all --preset short --pilot_dir OFDM_DNN/DNN_Detection

Fig. 7 trains and tests on a synthetic channel generator, as in ofdm_dnn.py.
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
N_IN = 4 * K        # DNN file's input: Re/Im of the pilot block + Re/Im of the data block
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
    "smoke":  dict(steps=100,     train_files=5,   test_files=2,   num_test=20_000),
    "short":  dict(steps=2_500,   train_files=30,  test_files=5,   num_test=100_000),
    "medium": dict(steps=10_000,  train_files=100, test_files=20,  num_test=200_000),
    "paper":  dict(steps=30_000,  train_files=300, test_files=100, num_test=500_000),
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
    g.add_argument("--batch", type=int, default=64, help="frames per training batch")
    g.add_argument("--lr", type=float, default=1e-2, help="initial learning rate")
    g.add_argument("--width", default="s4", choices=["s4", "full"], help="DeepRx size")
    g.add_argument("--workers", type=int, default=2, help="threads generating training frames")
    g.add_argument("--pred_start", type=int, default=16, help="first of the 16 evaluated bits")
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
# 6. CNN (DeepRx): MODEL, TRAINING AND EVALUATION
# =============================================================================
# Honkala, Korpi, Huttunen, "DeepRx: Fully Convolutional Deep Learning Receiver".
# From the paper: 2-D convolutions over (OFDM symbol, subcarrier); input = received grid,
# pilot grid and raw channel estimate as real/imag channels; 11 pre-activation ResNet blocks
# of depthwise separable convolutions (depth multiplier 2) with the dilations of Table I;
# binary cross-entropy; LAMB, learning rate 1e-2, weight decay 1e-4, linear warm-up and decay;
# one network trained over SNRs drawn uniformly from -4 to 32 dB.
# width "s4" = the small 32-channel variant "11 S4" of Table III; "full" = Table I (64-256).
NAME = "CNN"
DILATIONS = [(1, 1), (1, 1), (2, 3), (2, 3), (2, 3), (3, 6), (2, 3), (2, 3), (2, 3), (1, 1), (1, 1)]
FULL_WIDTHS = [64, 64, 128, 128, 256, 256, 256, 128, 128, 64, 64]


def prepare_input(Yp, Yd, sim):
    """(B, 2 symbols, 64 subcarriers, 6): Re/Im of received Y, pilot Xp and raw estimate Y*conj(Xp)."""
    Y = np.stack([np.fft.fft(Yp, axis=1), np.fft.fft(Yd, axis=1)], axis=1)
    Xp = np.zeros_like(Y)
    Xp[:, 0, sim.pc] = sim.pv
    Z = np.stack([Y, Xp, Y * np.conj(Xp)], axis=-1)
    return np.concatenate([Z.real, Z.imag], axis=-1).astype(np.float32)


def training_snr(rng, n, args):
    return rng.uniform(-4.0, 32.0, (n, 1))


def targets(bits):
    return bits.astype(np.float32)                       # all 128 data bits


def build_model(args):
    import tensorflow as tf
    L = tf.keras.layers
    widths = FULL_WIDTHS if args.width == "full" else [32] * 11

    inp = L.Input(shape=(2, K, 6))
    x = L.Conv2D(widths[0], 3, padding="same")(inp)
    for w, d in zip(widths, DILATIONS):
        short = x if x.shape[-1] == w else L.Conv2D(w, 1)(x)
        y = x
        for _ in range(2):
            y = L.BatchNormalization(momentum=0.95)(y)
            y = L.ReLU()(y)
            y = L.SeparableConv2D(w, 3, padding="same", dilation_rate=d, depth_multiplier=2)(y)
        x = L.Add()([short, y])
    x = L.Conv2D(MU, 1)(x)                               # 2 bits per resource element
    x = L.Cropping2D(((1, 0), (0, 0)))(x)                # keep the data symbol only
    out = L.Activation("sigmoid")(L.Reshape((N_BITS,))(x))
    model = tf.keras.Model(inp, out)

    warm = max(1, args.steps * 800 // 30000)
    flat = int(args.steps * 0.3)

    @tf.keras.utils.register_keras_serializable(package="deeprx")
    class Schedule(tf.keras.optimizers.schedules.LearningRateSchedule):
        def __call__(self, step):
            s = tf.cast(step, tf.float32)
            up = tf.minimum(1.0, (s + 1.0) / warm)
            down = tf.minimum(1.0, tf.maximum(0.0, (args.steps - s) / (args.steps - flat)))
            return args.lr * up * down

        def get_config(self):
            return {}

    model.compile(optimizer=tf.keras.optimizers.Lamb(Schedule(), weight_decay=1e-4),
                  loss="binary_crossentropy")
    return model


def evaluate(sim, model, base, source, snr_db, n_frames, lo, hi, seed=123, chunk=20_000):
    """BER of the network / LS / MMSE on identical random frames, over bits lo..hi-1.

    Uses the same seeds as the DNN file, so the test frames are identical to the DNN's.
    Pass model=None to skip the network or base=None to skip LS and MMSE (skipped entries read 0).
    """
    rng = np.random.default_rng(seed)
    sim = sim.clone(seed + 1)
    errs = {NAME: 0, "LS": 0, "MMSE": 0}
    total = done = 0
    while done < n_frames:
        n = min(chunk, n_frames - done)
        bits, Yp, Yd = sim.batch(source, n, snr_db, rng)
        tgt = bits[:, lo:hi]
        if model is not None:
            pred = model.predict(prepare_input(Yp, Yd, sim), batch_size=2000, verbose=0)
            if pred.shape[1] == N_BITS:
                pred = pred[:, lo:hi]
            errs[NAME] += int(np.sum((pred > 0.5) != (tgt > 0.5)))
        if base is not None:
            errs["LS"] += int(np.sum(base.ls(Yp, Yd, snr_db)[:, lo:hi] != tgt))
            errs["MMSE"] += int(np.sum(base.mmse(Yp, Yd, snr_db)[:, lo:hi] != tgt))
        total += tgt.size
        done += n
    return {k: v / total for k, v in errs.items()}


def train_model(scn, train_src, test_src, args, verbose=True):
    """Train one network for one scenario on freshly generated frames."""
    import tensorflow as tf
    tf.keras.utils.set_random_seed(args.seed)
    lo, hi = args.pred_start, args.pred_start + N_OUT
    model = build_model(args)
    print(f"  {NAME}: {model.count_params()} parameters", flush=True)
    sim = OFDMSim(scn, args.pilot_dir, args.seed + 1)
    q, stop = queue.Queue(maxsize=8), threading.Event()

    def producer(k):
        psim = OFDMSim(scn, args.pilot_dir, args.seed + 100 + k)
        rng = np.random.default_rng(args.seed + 200 + k)
        while not stop.is_set():
            bits, Yp, Yd = psim.batch(train_src, args.batch, training_snr(rng, args.batch, args), rng)
            item = (prepare_input(Yp, Yd, psim), targets(bits))
            while not stop.is_set():
                try:
                    q.put(item, timeout=0.5)
                    break
                except queue.Full:
                    pass

    for k in range(max(1, args.workers)):
        threading.Thread(target=producer, args=(k,), daemon=True).start()

    log_every = max(1, args.steps // 10)
    t0, run = time.time(), 0.0
    try:
        for step in range(1, args.steps + 1):
            x, y = q.get()
            loss = float(model.train_on_batch(x, y, return_dict=True)["loss"])
            run = loss
            if verbose and (step % log_every == 0 or step == args.steps):
                ber = evaluate(sim, model, None, test_src, 20, 20_000, lo, hi)[NAME]
                print(f"  [{scn.name}] step {step}/{args.steps}  loss {run:.4f}  "
                      f"test BER at 20 dB {ber:.4f}  ({time.time() - t0:.0f}s)", flush=True)
    finally:
        stop.set()
    return model


# =============================================================================
# 7. EXPERIMENT HELPERS: CACHING AND PLOTTING
# =============================================================================
STYLE = {"CNN": ("tab:red", "o"), "MMSE": ("tab:blue", "^"), "LS": ("tab:green", "s")}


def run_tag(args):
    """Suffix that identifies a run in file names."""
    return f"cnn_steps{args.steps}"


def model_file(args, name):
    return os.path.join(args.model_dir, f"{name}_{run_tag(args)}.keras")


def get_model(args, name, scn, train_src, test_src):
    """Reload the scenario's network, or train and save it."""
    import tensorflow as tf
    mf = model_file(args, name)
    if os.path.isfile(mf) and not args.retrain:
        return tf.keras.models.load_model(mf, compile=False)
    print(f"\n== {name}: training", flush=True)
    model = train_model(scn, train_src, test_src, args)
    os.makedirs(args.model_dir, exist_ok=True)
    model.save(mf)
    return model


def ber_vs_snr(scn_name, args, train_src, test_src):
    """Train (or reload) one CNN per scenario and measure the CNN / LS / MMSE BER.

    Resumable: results are cached in results/ber_<scenario>_<run>.csv and models in models/.
    """
    scn = SCENARIOS[scn_name]
    os.makedirs(args.results_dir, exist_ok=True)
    path = os.path.join(args.results_dir, f"ber_{scn_name}_{run_tag(args)}.csv")

    rows = {}                                           # snr -> {method: BER}
    if os.path.isfile(path) and not args.retrain:
        with open(path) as f:
            rows = {float(r["snr_db"]): {k: float(r[k]) for k in (NAME, "LS", "MMSE")}
                    for r in csv.DictReader(f)}

    todo = [s for s in args.snrs if s not in rows]
    if todo:
        sim = OFDMSim(scn, args.pilot_dir, args.seed)
        base = Baselines(sim, train_src)
        lo, hi = args.pred_start, args.pred_start + N_OUT
        model = get_model(args, scn_name, scn, train_src, test_src)
        for snr in todo:
            rows[snr] = evaluate(sim, model, base, test_src, snr, args.num_test, lo, hi)
            print(f"== {scn.title} @ {snr:g} dB:  {NAME} {rows[snr][NAME]:.5f}  "
                  f"MMSE {rows[snr]['MMSE']:.5f}  LS {rows[snr]['LS']:.5f}", flush=True)
            write_ber_csv(path, rows)                   # save after every SNR point
    return [dict(snr_db=s, **rows[s]) for s in sorted(rows) if s in args.snrs]


def write_ber_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["snr_db", NAME, "LS", "MMSE"])
        for s in sorted(rows):
            w.writerow([s, rows[s][NAME], rows[s]["LS"], rows[s]["MMSE"]])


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
    """Train ONE network for one scenario."""
    train_src, test_src = load_train_test(a)
    a.retrain = True
    get_model(a, a.scenario, SCENARIOS[a.scenario], train_src, test_src)
    print("Saved model:", model_file(a, a.scenario))


def cmd_test(a):
    """Test a trained network on random bits and unseen channels; compare with LS and MMSE."""
    import tensorflow as tf
    scn = SCENARIOS[a.scenario]
    train_src, test_src = load_train_test(a)
    sim = OFDMSim(scn, a.pilot_dir, a.seed)
    base = Baselines(sim, train_src)
    lo, hi = a.pred_start, a.pred_start + N_OUT
    model = tf.keras.models.load_model(a.model or model_file(a, a.scenario), compile=False)

    print(f"\n{scn.title}, SNR {a.snr:g} dB, {a.num_test} random frames")
    for k, v in evaluate(sim, model, base, test_src, a.snr, a.num_test, lo, hi).items():
        print(f"  BER {k:5s}: {v:.5f}")

    # Show the sent and detected bits of one frame
    bits, Yp, Yd = sim.clone(a.seed + 99).batch(test_src, 1, a.snr,
                                                np.random.default_rng(a.seed + 99))
    pred = (model.predict(prepare_input(Yp, Yd, sim), verbose=0) > 0.5).astype(int)[0]
    if pred.size == N_BITS:
        pred = pred[lo:hi]
    print(f"\nOne random test frame, payload bits {lo}..{hi - 1}:")
    print("  sent    :", "".join(map(str, bits[0, lo:hi])))
    print("  detected:", "".join(map(str, pred)))


# ---------------------------------------------------------------- Figs. 3-6
# command -> (output file name, plot title, curves to draw)
FIGURES = {
    "fig3": ("fig3_pilots", "Fig. 3: CNN vs LS / MMSE, 64 and 8 pilots",
             [("p64", ["LS", "MMSE", "CNN"], " (64 pilots)", "-"),
              ("p8", ["LS", "MMSE", "CNN"], " (8 pilots)", "--")]),
    "fig4": ("fig4_no_cp", "Fig. 4: no cyclic prefix (64 pilots)",
             [("nocp", ["LS", "MMSE", "CNN"], "", "-")]),
    "fig5": ("fig5_clipping", "Fig. 5: clipping noise, CR = 1 (64 pilots)",
             [("clip", ["MMSE", "CNN"], "", "-")]),
    "fig6": ("fig6_combined", "Fig. 6: 8 pilots + no CP + clipping",
             [("all", ["MMSE", "CNN"], " (all adversities)", "-"),
              ("p64", ["CNN"], " (ideal: 64 pilots, CP, no clipping)", ":")]),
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

    rows = {}                                           # (snr, config) -> (CNN BER, MMSE BER)
    if os.path.isfile(path) and not a.retrain:
        with open(path) as f:
            rows = {(float(r["snr_db"]), r["config"]): (float(r[NAME]), float(r["MMSE"]))
                    for r in csv.DictReader(f)}

    todo = [s for s in a.snrs if any((s, cfg_name(c)) not in rows for c in configs)]
    if todo:
        train_src = SyntheticChannels(*TRAIN_CFG)
        sim = OFDMSim(scn, a.pilot_dir, a.seed)
        base = Baselines(sim, train_src)                # MMSE knows the TRAINING statistics only
        lo, hi = a.pred_start, a.pred_start + N_OUT
        model = get_model(a, "fig7", scn, train_src, SyntheticChannels(*TRAIN_CFG))
        for snr in todo:
            for c in configs:
                r = evaluate(sim, model, base, SyntheticChannels(*c), snr, a.num_test, lo, hi)
                rows[(snr, cfg_name(c))] = (r[NAME], r["MMSE"])
                print(f"   {snr:g} dB  {cfg_name(c):22s} {NAME} {r[NAME]:.5f}  "
                      f"MMSE {r['MMSE']:.5f}", flush=True)
            with open(path, "w", newline="") as f:      # save after every SNR point
                w = csv.writer(f)
                w.writerow(["snr_db", "config", NAME, "MMSE"])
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
                        label=f"CNN, test {cfg_name(c)}" + (" (matched)" if matched else ""))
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
        description="CNN channel estimation and signal detection for OFDM.")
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
