#!/usr/bin/env python3
"""
Deep-learning joint channel estimation + signal detection for OFDM
(Python 3 / TensorFlow 2 / Keras port of https://github.com/haoyye/OFDM_DNN)

Paper: H. Ye, G. Y. Li, B.-H. Juang, "Power of Deep Learning for Channel
Estimation and Signal Detection in OFDM Systems", IEEE WCL, 2018.

What is in this file
  * fast, vectorised OFDM simulator (pilot block + data block, CP / no CP,
    optional clipping, WINNER II channels from the repo's H_dataset)
  * the paper's DNN  256-500-250-120-16  (predicts 16 of the 128 payload bits)
  * LS and MMSE baselines (pilot based) for comparison
  * commands: prepare | train | test | sweep

Quick start
  pip install -r requirements.txt
  python ofdm_dnn.py prepare --zip_dir OFDM_DNN/H_dataset --out data
  python ofdm_dnn.py train   --data_dir data --snr 20 --pilots 64 --steps 20000
  python ofdm_dnn.py test    --data_dir data --model models/dnn_snr20_pilot64.keras --snr 20
  python ofdm_dnn.py sweep   --data_dir data --snrs 5 10 15 20 25 --pilots 8 --steps 20000
"""
import argparse
import csv
import glob
import os
import sys
import time
import zipfile

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

K = 64          # subcarriers
CP = 16         # cyclic prefix length
MU = 2          # bits per symbol (QPSK)
N_BITS = K * MU  # 128 payload bits per OFDM data block
N_IN = 4 * K    # DNN input: Re/Im of pilot block + Re/Im of data block
N_OUT = 16      # bits predicted by one network


# --------------------------------------------------------------------------
# Data handling
# --------------------------------------------------------------------------
def prepare_dataset(zip_dir, out_dir):
    """Join H_dataset.zip.001..004 and extract so that out_dir/H_dataset/1.txt exists."""
    parts = sorted(glob.glob(os.path.join(zip_dir, "H_dataset.zip.0*")))
    if not parts:
        sys.exit(f"No H_dataset.zip.00x files found in {zip_dir}")
    os.makedirs(out_dir, exist_ok=True)
    joined = os.path.join(out_dir, "_H_dataset_joined.zip")
    print(f"Joining {len(parts)} parts ...")
    with open(joined, "wb") as dst:
        for p in parts:
            with open(p, "rb") as src:
                while True:
                    chunk = src.read(1 << 24)
                    if not chunk:
                        break
                    dst.write(chunk)
    print("Extracting (about 1.5 GB) ...")
    with zipfile.ZipFile(joined) as z:
        z.extractall(out_dir)
    os.remove(joined)
    print("Done. Channel files are in", find_channel_dir(out_dir))


def find_channel_dir(data_dir):
    for d in (data_dir, os.path.join(data_dir, "H_dataset"),
              os.path.join(data_dir, "H_dataset", "H_dataset")):
        if os.path.isfile(os.path.join(d, "1.txt")):
            return d
    sys.exit(f"Could not find 1.txt under {data_dir}. Run the 'prepare' command first.")


def load_channels(data_dir, first, last):
    """Load channel files first..last (inclusive). Each line = 16 real + 16 imag taps."""
    d = find_channel_dir(data_dir)
    cache = os.path.join(d, f"cache_{first}_{last}.npy")
    if os.path.isfile(cache):
        return np.load(cache)
    out = []
    t0 = time.time()
    for i in range(first, last + 1):
        with open(os.path.join(d, f"{i}.txt")) as f:
            a = np.fromstring(f.read(), sep=" ", dtype=np.float32).reshape(-1, 32)
        out.append((a[:, :16] + 1j * a[:, 16:]).astype(np.complex64))
        if (i - first + 1) % 50 == 0:
            print(f"  loaded {i - first + 1} files ({time.time() - t0:.0f}s)")
    h = np.concatenate(out)
    try:
        np.save(cache, h)
    except OSError:
        pass
    return h


def load_train_test(args):
    # same split as the original code: files 1-300 train, 301-400 test
    ntr, nte = args.train_files, args.test_files
    print(f"Loading {ntr} training and {nte} test channel files ...")
    htr = load_channels(args.data_dir, 1, ntr)
    hte = load_channels(args.data_dir, 301, 300 + nte)
    print(f"  train channels: {len(htr)}   test channels: {len(hte)}")
    return htr, hte


# --------------------------------------------------------------------------
# OFDM simulator (vectorised over a batch of frames)
# --------------------------------------------------------------------------
def qpsk(bits):
    b = bits.reshape(bits.shape[:-1] + (-1, 2))
    return ((2 * b[..., 0] - 1) + 1j * (2 * b[..., 1] - 1)).astype(np.complex64)


def rand_qpsk(rng, shape):
    return qpsk(rng.integers(0, 2, shape[:-1] + (shape[-1] * 2,)))


def load_pilots(P, pilot_dir):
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
    """Frame = one pilot OFDM block + one data OFDM block through the same channel."""

    def __init__(self, pilots=64, cp=True, clip=None, pilot_dir="pilots", seed=0):
        assert K % pilots == 0, "pilots must divide 64 (8, 16, 32 or 64)"
        self.P, self.cp, self.clip = pilots, cp, clip
        self.pc = np.arange(K)[:: K // pilots]
        self.pv = load_pilots(pilots, pilot_dir)
        self.rng = np.random.default_rng(seed)

    def _tx(self, X):
        x = np.fft.ifft(X, axis=1)
        if self.cp:
            pre = x[:, -CP:]
        else:  # "no CP": prefix is the tail of an unrelated random block
            pre = np.fft.ifft(rand_qpsk(self.rng, X.shape), axis=1)[:, -CP:]
        s = np.concatenate([pre, x], axis=1)
        if self.clip:
            sigma = np.sqrt(np.mean(np.abs(s) ** 2, axis=1, keepdims=True))
            lim = self.clip * sigma
            mag = np.maximum(np.abs(s), 1e-12)
            s = s * np.minimum(1.0, lim / mag)
        return s

    def _rx(self, s, h, snr_db):
        B, N = s.shape
        L = h.shape[1]
        y = np.zeros((B, N + L - 1), dtype=np.complex64)
        for l in range(L):                       # linear convolution, batched
            y[:, l:l + N] += h[:, l:l + 1] * s
        p = np.mean(np.abs(y) ** 2, axis=1, keepdims=True)
        sig = np.sqrt(p * 10 ** (-snr_db / 10) / 2)
        n = sig * (self.rng.standard_normal(y.shape) + 1j * self.rng.standard_normal(y.shape))
        return (y + n.astype(np.complex64))[:, CP:CP + K]

    def frame(self, bits, h, snr_db):
        """bits (B,128) 0/1, h (B,16) complex.  Returns time-domain Yp, Yd (B,64)."""
        B = bits.shape[0]
        Xp = rand_qpsk(self.rng, (B, K))
        Xp[:, self.pc] = self.pv
        Xd = qpsk(bits)
        return self._rx(self._tx(Xp), h, snr_db), self._rx(self._tx(Xd), h, snr_db)

    @staticmethod
    def features(Yp, Yd):
        return np.concatenate([Yp.real, Yp.imag, Yd.real, Yd.imag], axis=1).astype(np.float32)


# --------------------------------------------------------------------------
# LS / MMSE baselines (pilot based, then zero-forcing detection)
# --------------------------------------------------------------------------
class Baselines:
    def __init__(self, sim, train_h):
        self.sim = sim
        sub = train_h[:200000]
        Hf = np.fft.fft(sub, n=K, axis=1)
        self.R = (Hf.T @ Hf.conj()) / len(Hf)             # channel frequency correlation
        self.energy = float(np.mean(np.sum(np.abs(sub) ** 2, axis=1)))
        pc = sim.pc
        grid = np.arange(K)
        # linear interpolation matrix (K x P) for LS with fewer than 64 pilots
        M = np.stack([np.interp(grid, pc, np.eye(len(pc))[j]) for j in range(len(pc))], axis=1)
        self.M = M.astype(np.float32)

    def _bits(self, Yp, Yd, Hest):
        Xh = np.fft.fft(Yd, axis=1) / Hest
        out = np.empty((Yd.shape[0], N_BITS), dtype=np.int8)
        out[:, 0::2] = Xh.real > 0
        out[:, 1::2] = Xh.imag > 0
        return out

    def ls(self, Yp, Yd, snr_db):
        Hls = np.fft.fft(Yp, axis=1)[:, self.sim.pc] / self.sim.pv
        Hest = Hls if self.sim.P == K else Hls @ self.M.T
        return self._bits(Yp, Yd, Hest)

    def mmse(self, Yp, Yd, snr_db):
        pc = self.sim.pc
        Hls = np.fft.fft(Yp, axis=1)[:, pc] / self.sim.pv
        noise = self.energy * 10 ** (-snr_db / 10)        # noise var of Hls (|pilot|^2 = 2)
        W = self.R[:, pc] @ np.linalg.inv(self.R[np.ix_(pc, pc)] + noise * np.eye(len(pc)))
        Hest = Hls @ W.T
        return self._bits(Yp, Yd, Hest)


# --------------------------------------------------------------------------
# DNN
# --------------------------------------------------------------------------
def build_model(lr=1e-3, decay_steps=100_000):
    import tensorflow as tf
    init = tf.keras.initializers.TruncatedNormal(stddev=0.1)

    def dense(n, act):
        return tf.keras.layers.Dense(n, activation=act, kernel_initializer=init, bias_initializer=init)

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(N_IN,)),
        dense(500, "relu"), dense(250, "relu"), dense(120, "relu"), dense(N_OUT, "sigmoid"),
    ])
    sched = tf.keras.optimizers.schedules.ExponentialDecay(lr, decay_steps, 0.2, staircase=True)
    model.compile(optimizer=tf.keras.optimizers.RMSprop(sched), loss="mse")
    return model


def make_batch(sim, h_set, n, snr_db, rng):
    bits = rng.integers(0, 2, (n, N_BITS))
    h = h_set[rng.integers(0, len(h_set), n)]
    Yp, Yd = sim.frame(bits, h, snr_db)
    return bits, Yp, Yd


def evaluate(sim, model, base, test_h, snr_db, n_frames, lo, hi, seed=123, chunk=20000):
    """BER of DNN / LS / MMSE on random bits and random test channels."""
    rng = np.random.default_rng(seed)
    errs = {"DNN": 0, "LS": 0, "MMSE": 0}
    total = 0
    done = 0
    while done < n_frames:
        n = min(chunk, n_frames - done)
        bits, Yp, Yd = make_batch(sim, test_h, n, snr_db, rng)
        tgt = bits[:, lo:hi]
        if model is not None:
            pred = model.predict(sim.features(Yp, Yd), batch_size=10000, verbose=0)
            errs["DNN"] += int(np.sum((pred > 0.5) != (tgt > 0.5)))
        if base is not None:
            errs["LS"] += int(np.sum(base.ls(Yp, Yd, snr_db)[:, lo:hi] != tgt))
            errs["MMSE"] += int(np.sum(base.mmse(Yp, Yd, snr_db)[:, lo:hi] != tgt))
        total += tgt.size
        done += n
    return {k: v / total for k, v in errs.items()}


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------
def make_sim(args):
    return OFDMSim(args.pilots, cp=not args.no_cp, clip=args.clip, pilot_dir=args.pilot_dir,
                   seed=args.seed)


def model_path(args, snr):
    snr = f"{snr:g}"
    return os.path.join(args.model_dir, f"dnn_snr{snr}_pilot{args.pilots}"
                        f"{'_nocp' if args.no_cp else ''}{'_clip' if args.clip else ''}.keras")


def train_one(args, sim, htr, hte, base, snr):
    lo, hi = args.pred_start, args.pred_start + N_OUT
    model = build_model(args.lr, args.lr_decay_steps)
    rng = np.random.default_rng(args.seed + 1)
    t0 = time.time()
    run = 0.0
    for step in range(1, args.steps + 1):
        bits, Yp, Yd = make_batch(sim, htr, args.batch, snr, rng)
        run += model.train_on_batch(sim.features(Yp, Yd), bits[:, lo:hi].astype(np.float32))
        if step % args.log_every == 0 or step == args.steps:
            ber = evaluate(sim, model, None, hte, snr, 20000, lo, hi)["DNN"]
            print(f"[SNR {snr} dB] step {step}/{args.steps}  loss {run / args.log_every:.4f}  "
                  f"test BER {ber:.4f}  ({time.time() - t0:.0f}s)", flush=True)
            run = 0.0
    os.makedirs(args.model_dir, exist_ok=True)
    path = model_path(args, snr)
    model.save(path)
    print("Saved model:", path)
    return model


def cmd_train(args):
    sim = make_sim(args)
    htr, hte = load_train_test(args)
    train_one(args, sim, htr, hte, None, args.snr)


def cmd_test(args):
    import tensorflow as tf
    sim = make_sim(args)
    htr, hte = load_train_test(args)
    base = Baselines(sim, htr)
    lo, hi = args.pred_start, args.pred_start + N_OUT
    model = tf.keras.models.load_model(args.model)
    print(f"\nTesting on {args.num_test} random frames, SNR {args.snr} dB, pilots {args.pilots}, "
          f"CP {'off' if args.no_cp else 'on'}, clipping {args.clip or 'off'}")
    r = evaluate(sim, model, base, hte, args.snr, args.num_test, lo, hi)
    for k, v in r.items():
        print(f"  BER {k:5s}: {v:.5f}")
    # one random frame, shown explicitly
    rng = np.random.default_rng(args.seed + 99)
    bits, Yp, Yd = make_batch(sim, hte, 1, args.snr, rng)
    pred = (model.predict(sim.features(Yp, Yd), verbose=0) > 0.5).astype(int)[0]
    print(f"\nOne random test frame, payload bits {lo}..{hi - 1}:")
    print("  sent    :", "".join(map(str, bits[0, lo:hi])))
    print("  detected:", "".join(map(str, pred)))


def cmd_sweep(args):
    sim = make_sim(args)
    htr, hte = load_train_test(args)
    base = Baselines(sim, htr)
    lo, hi = args.pred_start, args.pred_start + N_OUT
    rows = []
    for snr in args.snrs:
        model = train_one(args, sim, htr, hte, base, snr)
        r = evaluate(sim, model, base, hte, snr, args.num_test, lo, hi)
        print(f"==> SNR {snr} dB  DNN {r['DNN']:.5f}  LS {r['LS']:.5f}  MMSE {r['MMSE']:.5f}")
        rows.append((snr, r["DNN"], r["LS"], r["MMSE"]))
    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"pilot{args.pilots}{'_nocp' if args.no_cp else ''}{'_clip' if args.clip else ''}"
    with open(os.path.join(args.out_dir, f"ber_{tag}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["snr_db", "ber_dnn", "ber_ls", "ber_mmse"])
        w.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    snrs = [r[0] for r in rows]
    plt.figure(figsize=(6, 4.5))
    for i, (name, style) in enumerate([("DNN", "o-"), ("LS", "s--"), ("MMSE", "^--")], start=1):
        plt.semilogy(snrs, [max(r[i], 1e-7) for r in rows], style, label=name)
    plt.xlabel("SNR (dB)"); plt.ylabel("BER"); plt.grid(True, which="both", alpha=0.3)
    plt.title(f"OFDM, {args.pilots} pilots, CP {'off' if args.no_cp else 'on'}"
              f"{', clipping' if args.clip else ''}")
    plt.legend(); plt.tight_layout()
    out = os.path.join(args.out_dir, f"ber_{tag}.png")
    plt.savefig(out, dpi=150)
    print("Saved", out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("prepare", help="join + extract H_dataset.zip.00x")
    pp.add_argument("--zip_dir", required=True, help="folder with H_dataset.zip.001..004")
    pp.add_argument("--out", default="data")

    def common(q):
        q.add_argument("--data_dir", default="data")
        q.add_argument("--pilots", type=int, default=64, choices=[8, 16, 32, 64])
        q.add_argument("--no_cp", action="store_true", help="omit the cyclic prefix")
        q.add_argument("--clip", type=float, default=None, help="clipping ratio, e.g. 1.0")
        q.add_argument("--pilot_dir", default="pilots", help="folder for Pilot_<P> files "
                       "(point this at the repo's DNN_Detection to reuse its pilots)")
        q.add_argument("--pred_start", type=int, default=16, help="first of the 16 predicted bits")
        q.add_argument("--train_files", type=int, default=300, help="of files 1..300")
        q.add_argument("--test_files", type=int, default=100, help="of files 301..400")
        q.add_argument("--model_dir", default="models")
        q.add_argument("--seed", type=int, default=0)

    def trainargs(q):
        q.add_argument("--steps", type=int, default=20000)
        q.add_argument("--batch", type=int, default=1000)
        q.add_argument("--lr", type=float, default=1e-3)
        q.add_argument("--lr_decay_steps", type=int, default=10000, help="lr /5 every N steps")
        q.add_argument("--log_every", type=int, default=1000)

    pt = sub.add_parser("train"); common(pt); trainargs(pt)
    pt.add_argument("--snr", type=float, default=20)
    pe = sub.add_parser("test"); common(pe)
    pe.add_argument("--model", required=True)
    pe.add_argument("--snr", type=float, default=20)
    pe.add_argument("--num_test", type=int, default=100000)
    ps = sub.add_parser("sweep"); common(ps); trainargs(ps)
    ps.add_argument("--snrs", type=float, nargs="+", default=[5, 10, 15, 20, 25])
    ps.add_argument("--num_test", type=int, default=100000)
    ps.add_argument("--out_dir", default="results")

    args = p.parse_args()
    if args.cmd == "prepare":
        prepare_dataset(args.zip_dir, args.out)
    elif args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "test":
        cmd_test(args)
    elif args.cmd == "sweep":
        cmd_sweep(args)


if __name__ == "__main__":
    main()
