"""Paper Fig. 7 - robustness to a mismatch between training and deployment channel statistics.

The DNN is trained on channels with 24 paths and a maximum delay of 16 (the paper's setting) and then
tested on channels whose number of paths or maximum delay differs.  The WINNER II generator is not part
of the repo, so this experiment uses the synthetic multipath generator in channels.py for BOTH training
and testing (the paper does not list the exact mismatch values; the grid below is our choice).

    python fig7_robustness.py --preset short
"""
import argparse
import csv
import os

from baselines import Baselines
from channels import SyntheticChannels
from config import SCENARIOS, N_OUT, add_common_args, resolve_args
from experiments import model_file, run_tag
from ofdm import OFDMSim

TRAIN_CFG = (24, 16)                       # (paths, max delay) used for training
PATHS = [8, 16, 24, 32, 40]                # test with delay 16
DELAYS = [8, 12, 16, 20]                   # test with 24 paths  (20 > CP = 16, so some ISI)


def cfg_name(c):
    return f"paths={c[0]},delay={c[1]}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a = resolve_args(add_common_args(p).parse_args())
    scn = SCENARIOS["p64"]
    configs = sorted({(n, 16) for n in PATHS} | {(24, d) for d in DELAYS} | {TRAIN_CFG})
    os.makedirs(a.results_dir, exist_ok=True)
    path = os.path.join(a.results_dir, f"ber_fig7_{run_tag(a)}.csv")
    rows = {}
    if os.path.isfile(path) and not a.retrain:
        with open(path) as f:
            rows = {(float(r["snr_db"]), r["config"]): (float(r["DNN"]), float(r["MMSE"]))
                    for r in csv.DictReader(f)}
    todo = [s for s in a.snrs if any((s, cfg_name(c)) not in rows for c in configs)]
    if todo:
        import tensorflow as tf
        from dnn import evaluate, train_dnn
        train_src = SyntheticChannels(*TRAIN_CFG)
        sim = OFDMSim(scn, a.pilot_dir, a.seed)
        base = Baselines(sim, train_src)          # MMSE knows the TRAINING statistics only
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
                print(f"   {snr:g} dB  {cfg_name(c):22s} DNN {r['DNN']:.5f}  MMSE {r['MMSE']:.5f}", flush=True)
            with open(path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["snr_db", "config", "DNN", "MMSE"])
                for (s, c), (d, m) in sorted(rows.items()):
                    w.writerow([s, c, d, m])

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
        ax.semilogy(snr, [max(rows[(s, cfg_name(TRAIN_CFG))][1], 1e-6) for s in snr], ":", color="k",
                    label="MMSE (matched stats)")
        ax.set_xlabel("SNR (dB)"); ax.set_title(f"Mismatch in {label}", fontsize=10)
        ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=7)
    axes[0].set_ylabel("BER")
    fig.suptitle("Fig. 7: train 24 paths / delay 16, test on mismatched channels", fontsize=10)
    fig.tight_layout()
    out = os.path.join(a.results_dir, f"fig7_robustness_{run_tag(a)}.png")
    fig.savefig(out, dpi=150)
    print("Saved", out)


if __name__ == "__main__":
    main()
