#!/usr/bin/env python3
"""
Model-driven dense DNN receiver for OFDM, in one self-contained file (no CNN layers).

WHAT IT DOES
    Recovers the 128 data bits of one OFDM block from
      * the received pilot block, the received data block,
      * the known pilot symbols, and the SNR.
    Trainable layers are Dense layers plus one learned matrix. FFT and equalisation are
    fixed operations placed between them.

SETUP
    pip install numpy "tensorflow>=2.16" matplotlib
    git clone https://github.com/haoyye/OFDM_DNN          # channel data and pilot files
    python dense_receiver.py prepare --zip_dir OFDM_DNN/H_dataset --data_dir data

USE
    P=OFDM_DNN/DNN_Detection
    python dense_receiver.py all   --pilot_dir $P            # train + test all six, then plot
    python dense_receiver.py train --scenario p8 --pilot_dir $P     # one model
    python dense_receiver.py eval  --scenario p8 --pilot_dir $P     # test saved weights
    python dense_receiver.py plot                                   # redraw the figures

SCENARIOS
    p64 = 64 pilots | p8 = 8 pilots | nocp = no cyclic prefix | clip = clipping
    all = 8 pilots + no CP + clipping | fig7 = trained on synthetic channels

OUTPUTS
    models_dnn/<scenario>.weights.h5     trained weights
    results_dnn/<scenario>.csv           bit error rates (bits 16..31 and all 128 bits)
    results_dnn/all_figures.png          graphs matching Figs. 3-7 of Ye et al. (2018)

CONTENTS
    1. Constants and scenarios      4. LS and MMSE baselines     7. Plotting
    2. Channel data                 5. The DNN                   8. Command line
    3. OFDM simulator               6. Training and testing
"""
import argparse
import csv
import glob
import os
import sys
import time
import zipfile

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")     # quieter TensorFlow (set before import)

import numpy as np
import tensorflow as tf

# =============================================================================
# 1. CONSTANTS AND SCENARIOS
# =============================================================================
K = 64              # subcarriers per OFDM block
CP = 16             # cyclic prefix length in samples
TAPS = 16           # length of the channel impulse response in the dataset
SNRS = [5, 10, 15, 20, 25, 30]      # test SNRs in dB

# name -> (number of pilots, cyclic prefix used?, clipping ratio or None)
SCENARIOS = {
    "p64":  (64, True, None),
    "p8":   (8, True, None),
    "nocp": (64, False, None),
    "clip": (64, True, 1.0),
    "all":  (8, False, 1.0),
    "fig7": (64, True, None),
}

# name -> (training steps, test frames): the settings used for the reported results
DEFAULTS = {"p64": (8000, 40000), "p8": (8000, 40000), "nocp": (8000, 40000),
            "clip": (8000, 40000), "all": (6000, 30000), "fig7": (4000, 20000)}

# Fig. 7: channel = (number of paths, maximum delay). Train on one, test on several.
TRAIN_CFG = (24, 16)
PATHS = [8, 16, 24, 32, 40]
DELAYS = [8, 12, 16, 20]


def cfg_name(c):
    return f"paths={c[0]},delay={c[1]}"


# =============================================================================
# 2. CHANNEL DATA
# =============================================================================
# A "channel source" has sample(n, rng), returning n impulse responses (complex).

def channel_dir(data_dir):
    """Find the folder that holds 1.txt, 2.txt, ..."""
    for d in (data_dir, os.path.join(data_dir, "H_dataset"),
              os.path.join(data_dir, "H_dataset", "H_dataset")):
        if os.path.isfile(os.path.join(d, "1.txt")):
            return d
    sys.exit(f"No channel files under {data_dir}. Run 'prepare' first.")


def prepare(zip_dir, data_dir):
    """Join the four zip parts from the authors' repository and extract them."""
    parts = sorted(glob.glob(os.path.join(zip_dir, "H_dataset.zip.0*")))
    if not parts:
        sys.exit(f"No H_dataset.zip.00x files in {zip_dir}")
    os.makedirs(data_dir, exist_ok=True)
    joined = os.path.join(data_dir, "_joined.zip")
    with open(joined, "wb") as dst:
        for p in parts:
            with open(p, "rb") as src:
                while chunk := src.read(1 << 24):
                    dst.write(chunk)
    with zipfile.ZipFile(joined) as z:
        z.extractall(data_dir)
    os.remove(joined)
    print("Channel files are in", channel_dir(data_dir))


class DatasetChannels:
    """WINNER II channels from files first..last. Each line = 16 real + 16 imaginary values."""

    def __init__(self, data_dir, first, last):
        d, out = channel_dir(data_dir), []
        for i in range(first, last + 1):
            with open(os.path.join(d, f"{i}.txt")) as f:
                a = np.fromstring(f.read(), sep=" ", dtype=np.float32).reshape(-1, 32)
            out.append((a[:, :16] + 1j * a[:, 16:]).astype(np.complex64))
        self.h = np.concatenate(out)

    def sample(self, n, rng):
        return self.h[rng.integers(0, len(self.h), n)]


class SyntheticChannels:
    """Random multipath channel with exponentially decaying power (used only for Fig. 7)."""

    def __init__(self, paths, max_delay):
        self.paths, self.max_delay = paths, max_delay

    def sample(self, n, rng):
        delay = rng.integers(0, self.max_delay, (n, self.paths))
        power = np.exp(-delay / (self.max_delay / 4.0))
        gain = np.sqrt(power / 2) * (rng.standard_normal((n, self.paths))
                                     + 1j * rng.standard_normal((n, self.paths)))
        h = np.zeros((n, max(self.max_delay, TAPS)), dtype=np.complex64)
        rows = np.arange(n)
        for k in range(self.paths):
            h[rows, delay[:, k]] += gain[:, k]
        return h / np.sqrt(np.mean(np.sum(np.abs(h) ** 2, axis=1)))     # unit average energy


def sources(name, data_dir):
    """Return (training source, [(label, test source), ...]) for a scenario."""
    if name == "fig7":
        cfgs = sorted({(p, 16) for p in PATHS} | {(24, d) for d in DELAYS})
        return SyntheticChannels(*TRAIN_CFG), [(cfg_name(c), SyntheticChannels(*c)) for c in cfgs]
    # Training files 1-30 and test files 301-305 do not overlap
    return DatasetChannels(data_dir, 1, 30), [(name, DatasetChannels(data_dir, 301, 305))]


# =============================================================================
# 3. OFDM SIMULATOR
# =============================================================================
def qpsk(bits):
    """Two bits -> one symbol: first bit sets the real part, second the imaginary part."""
    b = bits.reshape(bits.shape[:-1] + (-1, 2))
    return ((2 * b[..., 0] - 1) + 1j * (2 * b[..., 1] - 1)).astype(np.complex64)


class OFDMSim:
    """One frame = a pilot block followed by a data block, both through the same channel."""

    def __init__(self, name, pilot_dir, seed):
        self.name, self.pilot_dir = name, pilot_dir
        self.P, self.cp, self.clip = SCENARIOS[name]
        self.pc = np.arange(K)[:: K // self.P]                  # pilot subcarrier positions
        path = os.path.join(pilot_dir, f"Pilot_{self.P}")
        if not os.path.isfile(path):                            # never invent pilots silently
            sys.exit(f"Missing {path}. Set --pilot_dir to OFDM_DNN/DNN_Detection.")
        self.pv = qpsk(np.loadtxt(path, delimiter=",").astype(np.int64))
        self.rng = np.random.default_rng(seed)

    def random_symbols(self, n):
        return qpsk(self.rng.integers(0, 2, (n, 2 * K)))

    def transmit(self, X):
        """IFFT, add the prefix, and clip if the scenario asks for it."""
        x = np.fft.ifft(X, axis=1)
        if self.cp:
            prefix = x[:, -CP:]                                 # true cyclic prefix
        else:
            prefix = np.fft.ifft(self.random_symbols(len(X)), axis=1)[:, -CP:]  # interference
        s = np.concatenate([prefix, x], axis=1)
        if self.clip:                                           # limit peaks to CR * rms
            sigma = np.sqrt(np.mean(np.abs(s) ** 2, axis=1, keepdims=True))
            s = s * np.minimum(1.0, self.clip * sigma / np.maximum(np.abs(s), 1e-12))
        return s

    def channel(self, s, h, snr_db):
        """Multipath convolution plus noise, then remove the prefix."""
        y = np.zeros((len(s), s.shape[1] + h.shape[1] - 1), dtype=np.complex64)
        for l in range(h.shape[1]):
            y[:, l:l + s.shape[1]] += h[:, l:l + 1] * s
        power = np.mean(np.abs(y) ** 2, axis=1, keepdims=True)
        std = np.sqrt(power * 10 ** (-snr_db / 10) / 2)
        noise = std * (self.rng.standard_normal(y.shape) + 1j * self.rng.standard_normal(y.shape))
        return (y + noise.astype(np.complex64))[:, CP:CP + K]

    def frame(self, bits, h, snr_db):
        """Return the received pilot block and data block (time domain)."""
        Xp = self.random_symbols(len(bits))
        Xp[:, self.pc] = self.pv                                # put the pilots in place
        return (self.channel(self.transmit(Xp), h, snr_db),
                self.channel(self.transmit(qpsk(bits)), h, snr_db))


def pairs(a):
    """Complex array -> real array with a last axis [real, imaginary]."""
    return np.stack([a.real, a.imag], -1).astype(np.float32)


def model_inputs(sim, Yp, Yd):
    """(channel estimate at the pilots by least squares, data block in frequency domain)."""
    hls = np.fft.fft(Yp, axis=1)[:, sim.pc] / sim.pv
    return pairs(hls), pairs(np.fft.fft(Yd, axis=1))


# =============================================================================
# 4. CONVENTIONAL BASELINES: LS AND MMSE
# =============================================================================
class Baselines:
    """Estimate the channel from the pilots, divide it out, decide each bit by its sign."""

    def __init__(self, sim, source):
        self.sim = sim
        h = source.sample(200_000, np.random.default_rng(0))    # channel statistics for MMSE
        H = np.fft.fft(h, n=K, axis=1)
        self.R = (H.T @ H.conj()) / len(H)                      # correlation between subcarriers
        self.energy = float(np.mean(np.sum(np.abs(h) ** 2, axis=1)))
        self.M = np.stack([np.interp(np.arange(K), sim.pc, np.eye(sim.P)[j])
                           for j in range(sim.P)], 1).astype(np.float32)

    @staticmethod
    def decide(Y, H):
        X = Y / H
        bits = np.empty((len(Y), 2 * K), dtype=np.int8)
        bits[:, 0::2], bits[:, 1::2] = X.real > 0, X.imag > 0
        return bits

    def run(self, Yp, Yd, snr_db):
        """Return (LS bits, MMSE bits)."""
        pc, Y = self.sim.pc, np.fft.fft(Yd, axis=1)
        hls = np.fft.fft(Yp, axis=1)[:, pc] / self.sim.pv
        noise = self.energy * 10 ** (-snr_db / 10)
        W = self.R[:, pc] @ np.linalg.inv(self.R[np.ix_(pc, pc)] + noise * np.eye(len(pc)))
        H_ls = hls if self.sim.P == K else hls @ self.M.T       # interpolate if needed
        return self.decide(Y, H_ls), self.decide(Y, hls @ W.T)


# =============================================================================
# 5. THE DNN
# =============================================================================
class DenseReceiver(tf.keras.Model):
    """
    Step 1  A learned matrix turns the pilot estimates into 16 channel delay taps.
    Step 2  Three times: equalise, make a soft guess of the symbols, measure how badly the
            guess explains the received data, and let a dense block correct the taps.
    Step 3  Equalise with the final taps; a last dense block adds a correction to each bit.
    Output: 128 logits. A positive logit means the bit is 1.
    """

    def __init__(self, pilot_positions):
        super().__init__()
        # F maps 16 delay taps to 64 subcarriers (the first 16 columns of the DFT matrix)
        F = np.exp(-2j * np.pi * np.outer(np.arange(K), np.arange(TAPS)) / K).astype(np.complex64)
        self.F = tf.constant(F)
        # Learned pilots->taps matrix, started at the least-squares solution
        A = np.linalg.pinv(F[pilot_positions], rcond=1e-3)
        self.Ar = tf.Variable(A.real.astype(np.float32))
        self.Ai = tf.Variable(A.imag.astype(np.float32))

        def block(n_out):
            # The last layer starts at zero, so training begins from the plain estimator
            return tf.keras.Sequential([
                tf.keras.layers.Dense(256, activation="gelu"),
                tf.keras.layers.Dense(256, activation="gelu"),
                tf.keras.layers.Dense(128, activation="gelu"),
                tf.keras.layers.Dense(n_out, kernel_initializer="zeros")])

        self.stages = [block(96) for _ in range(3)]     # channel refinement blocks
        self.fix = block(128)                           # final per-bit correction
        self.gain = tf.Variable(4.0)                    # scales equalised symbols into logits

    def call(self, x):
        hls, Y, snr = x                                 # (B,P,2), (B,64,2), (B,1)
        to_complex = lambda a: tf.complex(a[..., 0], a[..., 1])
        split = lambda a: tf.concat([tf.math.real(a), tf.math.imag(a)], 1)

        # Normalise by the received strength so the network sees similar numbers every frame
        scale = tf.sqrt(tf.reduce_mean(tf.reduce_sum(Y ** 2, -1), 1))[:, None] + 1e-9
        Y = to_complex(Y) / tf.cast(scale, tf.complex64)
        hp = to_complex(hls) / tf.cast(scale, tf.complex64)
        noise_var = tf.pow(10.0, -snr / 10.0)

        # Step 1: first channel estimate
        h = tf.linalg.matmul(hp, tf.complex(self.Ar, self.Ai), transpose_b=True)
        h0 = h

        def equalise(h):
            H = tf.linalg.matmul(h, self.F, transpose_b=True)
            z = Y * tf.math.conj(H) / tf.cast(tf.abs(H) ** 2 + noise_var, tf.complex64)
            return H, z

        # Step 2: refine the channel using the data block
        for net in self.stages:
            H, z = equalise(h)
            # soft symbol guess: close to +-1 when confident, close to 0 when unsure
            s = tf.complex(tf.tanh(3 * tf.math.real(z)), tf.tanh(3 * tf.math.imag(z)))
            # channel error suggested by the data, moved back to the delay-tap domain
            err = (Y - H * s) * tf.math.conj(s) / tf.cast(tf.abs(s) ** 2 + 0.2, tf.complex64)
            e = tf.linalg.matmul(err, tf.math.conj(self.F)) / K
            confidence = tf.reduce_mean(tf.abs(s) ** 2, 1, keepdims=True) / 2
            features = tf.concat([4 * split(h), 4 * split(e), 4 * split(h0), snr / 30.0,
                                  confidence,
                                  tf.reduce_mean(tf.abs(H) ** 2, 1, keepdims=True)], 1)
            out = net(features)
            # Bounded updates: without these limits the training diverged
            out = tf.concat([out[:, :32] * 0.1, 0.7 * tf.tanh(out[:, 32:])], 1)
            add = tf.complex(out[:, :16], out[:, 16:32])        # direct correction
            gate = tf.complex(out[:, 32:48], out[:, 48:64])     # how much to trust the data error
            shrink = tf.complex(out[:, 64:80], out[:, 80:96])   # rescale or suppress taps
            h = h + add + gate * e + shrink * h

        # Step 3: final equalisation and per-bit correction
        _, z = equalise(h)
        z = tf.stack([tf.math.real(z), tf.math.imag(z)], -1)    # order matches the bit order
        clipped = tf.reshape(tf.clip_by_value(z, -3, 3), (-1, 2 * K))
        return (self.gain * tf.reshape(z, (-1, 2 * K))
                + self.fix(tf.concat([clipped, snr / 30.0], 1)))


# =============================================================================
# 6. TRAINING AND TESTING
# =============================================================================
def weights_path(name):
    return os.path.join("models_dnn", f"{name}.weights.h5")


def train(name, a):
    """Train on freshly generated frames, so no frame is ever repeated."""
    tf.keras.utils.set_random_seed(0)
    steps = a.steps or DEFAULTS[name][0]
    sim = OFDMSim(name, a.pilot_dir, 0)
    source, _ = sources(name, a.data_dir)
    net, rng = DenseReceiver(sim.pc), np.random.default_rng(5)
    # Learning rate falls smoothly; gradient clipping prevents sudden jumps
    opt = tf.keras.optimizers.Adam(
        tf.keras.optimizers.schedules.CosineDecay(1e-3, steps, alpha=0.05), global_clipnorm=1.0)

    @tf.function
    def step(x, y):
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(y, net(x)))
        grads = tape.gradient(loss, net.trainable_variables)
        opt.apply_gradients(zip(grads, net.trainable_variables))
        return loss

    t0 = time.time()
    for i in range(1, steps + 1):
        bits = rng.integers(0, 2, (a.batch, 2 * K))
        h = source.sample(a.batch, rng)
        snr = rng.uniform(5, 30, (a.batch, 1)).astype(np.float32)    # a different SNR per frame
        hls, Y = model_inputs(sim, *sim.frame(bits, h, snr))
        loss = step((hls, Y, snr), bits.astype(np.float32))
        if i % 500 == 0 or i == steps:
            print(f"{name}: step {i}/{steps}  loss {float(loss):.4f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)
    os.makedirs("models_dnn", exist_ok=True)
    net.save_weights(weights_path(name))


def load_model(name, sim):
    net = DenseReceiver(sim.pc)
    net((tf.zeros((1, sim.P, 2)), tf.zeros((1, K, 2)), tf.zeros((1, 1))))   # create weights
    net.load_weights(weights_path(name))
    return net


def evaluate(name, a):
    """Bit error rate of DNN, LS and MMSE on identical frames, plus an overfitting check."""
    sim = OFDMSim(name, a.pilot_dir, 0)
    source, tests = sources(name, a.data_dir)
    base, net = Baselines(sim, source), load_model(name, sim)
    predict = tf.function(net.call, reduce_retracing=True)

    def dnn_bits(s, Yp, Yd, snr):
        hls, Y = model_inputs(s, Yp, Yd)
        sn = np.full((len(Y), 1), snr, np.float32)
        return np.concatenate([predict((hls[j:j + 1000], Y[j:j + 1000], sn[j:j + 1000])).numpy() > 0
                               for j in range(0, len(Y), 1000)])

    frames = a.num_test or DEFAULTS[name][1]
    if name == "fig7":
        frames //= 2                                    # many test points, so fewer frames each
    os.makedirs("results_dnn", exist_ok=True)
    with open(os.path.join("results_dnn", f"{name}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test", "snr_db", "DNN", "DNN_all128", "LS", "MMSE"])
        for label, test_source in tests:
            for snr in SNRS:
                rng, s = np.random.default_rng(123), OFDMSim(name, a.pilot_dir, 124)
                errors = np.zeros(4)
                for start in range(0, frames, 20000):
                    n = min(20000, frames - start)
                    bits = rng.integers(0, 2, (n, 2 * K))
                    Yp, Yd = s.frame(bits, test_source.sample(n, rng), snr)
                    wrong = dnn_bits(s, Yp, Yd, snr) != bits
                    ls, mmse = base.run(Yp, Yd, snr)
                    cut = slice(16, 32)                 # same 16 bits as the original model
                    errors += [wrong[:, cut].sum(), wrong.sum() / 8,
                               (ls[:, cut] != bits[:, cut]).sum(),
                               (mmse[:, cut] != bits[:, cut]).sum()]
                ber = errors / (frames * 16)
                w.writerow([label, snr, *ber])
                print(f"{label:20s} {snr:2d} dB  DNN {ber[0]:.5f}  LS {ber[2]:.5f}  "
                      f"MMSE {ber[3]:.5f}", flush=True)

    if name != "fig7":
        # Overfitting check: similar error on seen and unseen channels = no sign of overfitting
        for label, src in (("training", source), ("unseen", tests[0][1])):
            rng, s = np.random.default_rng(7), OFDMSim(name, a.pilot_dir, 7)
            bits = rng.integers(0, 2, (20000, 2 * K))
            Yp, Yd = s.frame(bits, src.sample(20000, rng), 20)
            print(f"overfit check, {label} channels: BER "
                  f"{np.mean(dnn_bits(s, Yp, Yd, 20) != bits):.5f}")


# =============================================================================
# 7. PLOTTING
# =============================================================================
def plot():
    """Draw graphs from whatever result files exist."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    R = {}
    for name in SCENARIOS:
        path = os.path.join("results_dnn", f"{name}.csv")
        if os.path.isfile(path):
            with open(path) as f:
                R[name] = list(csv.DictReader(f))
    if not R:
        sys.exit("No results yet. Train and evaluate first.")

    def line(ax, name, key, label, test=None, **kw):
        rows = [r for r in R.get(name, []) if test is None or r["test"] == test]
        if rows:
            ax.semilogy([float(r["snr_db"]) for r in rows],
                        [max(float(r[key]), 1e-6) for r in rows], label=label, **kw)

    fig, ax = plt.subplots(3, 2, figsize=(12, 13))
    colour = {"LS": "tab:green", "MMSE": "tab:blue", "DNN": "tab:red"}
    panels = [("Fig. 3: 64 pilots (solid), 8 pilots (dashed)", [("p64", "-"), ("p8", "--")]),
              ("Fig. 4: no cyclic prefix", [("nocp", "-")]),
              ("Fig. 5: clipping", [("clip", "-")]),
              ("Fig. 6: all three problems", [("all", "-")])]
    for x, (title, items) in zip(ax.flat, panels):
        for name, style in items:
            for key in colour:
                line(x, name, key, f"{key} ({name})", color=colour[key], ls=style, marker="o")
        if title.startswith("Fig. 6"):
            line(x, "p64", "DNN", "DNN, ideal conditions", color="tab:red", ls=":")
        x.set_title(title)
    for x, title, group in ((ax[2, 0], "Fig. 7: number of paths", [(p, 16) for p in PATHS]),
                            (ax[2, 1], "Fig. 7: maximum delay", [(24, d) for d in DELAYS])):
        for c in group:
            line(x, "fig7", "DNN", f"DNN {cfg_name(c)}", test=cfg_name(c), marker="o")
        line(x, "fig7", "MMSE", "MMSE (matched test)", test=cfg_name(TRAIN_CFG), color="k", ls=":")
        x.set_title(title)
    for x in ax.flat:
        x.set_xlabel("SNR (dB)")
        x.set_ylabel("BER")
        x.grid(alpha=0.3, which="both")
        if x.get_legend_handles_labels()[0]:
            x.legend(fontsize=7)
    fig.tight_layout()
    os.makedirs("results_dnn", exist_ok=True)
    fig.savefig(os.path.join("results_dnn", "all_figures.png"), dpi=130)
    print("Saved results_dnn/all_figures.png")


# =============================================================================
# 8. COMMAND LINE
# =============================================================================
def main():
    p = argparse.ArgumentParser(description="Dense DNN receiver for OFDM.")
    p.add_argument("command", choices=["prepare", "train", "eval", "plot", "all"])
    p.add_argument("--scenario", choices=list(SCENARIOS), default="p64")
    p.add_argument("--steps", type=int, help="training steps (default depends on scenario)")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--num_test", type=int, help="test frames (default depends on scenario)")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--pilot_dir", default="OFDM_DNN/DNN_Detection")
    p.add_argument("--zip_dir", default="OFDM_DNN/H_dataset")
    a = p.parse_args()

    if a.command == "prepare":
        prepare(a.zip_dir, a.data_dir)
    elif a.command == "plot":
        plot()
    elif a.command == "train":          # train, then test
        train(a.scenario, a)
        evaluate(a.scenario, a)
    elif a.command == "eval":
        evaluate(a.scenario, a)
    else:
        for name in SCENARIOS:
            train(name, a)
            evaluate(name, a)
        plot()


if __name__ == "__main__":
    main()
