"""Shared machinery for the figure scripts: train/evaluate over an SNR grid with caching, and plotting."""
import csv
import os

import numpy as np

from baselines import Baselines
from channels import load_train_test
from config import SCENARIOS, N_OUT
from ofdm import OFDMSim

STYLE = {"DNN": ("tab:red", "o"), "MMSE": ("tab:blue", "^"), "LS": ("tab:green", "s")}


def run_tag(args):
    return f"steps{args.steps}" + (f"_scale{args.input_scale:g}" if args.input_scale != 1.0 else "")


def model_file(args, name, snr):
    return os.path.join(args.model_dir, f"{name}_snr{snr:g}_{run_tag(args)}.keras")


def sources(args):
    return load_train_test(args)


# ----------------------------------------------------------------- BER vs SNR (Figs 3-6)
def ber_vs_snr(scn_name, args, train_src, test_src):
    """Train (or reload) one DNN per SNR and measure DNN / LS / MMSE BER.  Resumable: results are
    cached in results/ber_<scenario>_<run>.csv and models in models/."""
    scn = SCENARIOS[scn_name]
    os.makedirs(args.results_dir, exist_ok=True)
    path = os.path.join(args.results_dir, f"ber_{scn_name}_{run_tag(args)}.csv")
    rows = {}
    if os.path.isfile(path) and not args.retrain:
        with open(path) as f:
            rows = {float(r["snr_db"]): {k: float(r[k]) for k in ("DNN", "LS", "MMSE")}
                    for r in csv.DictReader(f)}
    todo = [s for s in args.snrs if s not in rows]
    if todo:
        import tensorflow as tf
        from dnn import evaluate, train_dnn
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
            _write(path, rows)
    return [dict(snr_db=s, **rows[s]) for s in sorted(rows) if s in args.snrs]


def _write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["snr_db", "DNN", "LS", "MMSE"])
        for s in sorted(rows):
            w.writerow([s, rows[s]["DNN"], rows[s]["LS"], rows[s]["MMSE"]])


def plot_figure(fig_name, title, items, args, train_src, test_src, floor=1e-6):
    """items = [(scenario, [methods], label_prefix, linestyle), ...] -> results/<fig_name>.png"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(6.4, 4.8))
    for scn_name, methods, prefix, ls in items:
        rows = ber_vs_snr(scn_name, args, train_src, test_src)
        snr = [r["snr_db"] for r in rows]
        for m in methods:
            c, mk = STYLE[m]
            plt.semilogy(snr, [max(r[m], floor) for r in rows], ls, color=c, marker=mk,
                         label=f"{m}{prefix}")
    plt.xlabel("SNR (dB)"); plt.ylabel("BER")
    plt.title(title, fontsize=10); plt.grid(True, which="both", alpha=0.3); plt.legend(fontsize=8)
    plt.tight_layout()
    out = os.path.join(args.results_dir, f"{fig_name}_{run_tag(args)}.png")
    plt.savefig(out, dpi=150)
    print("Saved", out)
    return out
