"""Test a trained network on random bits and unseen channels; compare with LS and MMSE
(like the original Test.py, which was broken).

    python test.py --scenario p64 --snr 20 --preset short
"""
import argparse
import os

import numpy as np

from baselines import Baselines
from channels import load_train_test
from config import SCENARIOS, N_OUT, add_common_args, resolve_args
from dnn import evaluate
from experiments import model_file
from ofdm import OFDMSim, features

if __name__ == "__main__":
    import tensorflow as tf
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.add_argument("--scenario", default="p64", choices=list(SCENARIOS))
    p.add_argument("--snr", type=float, default=20)
    p.add_argument("--model", default=None, help="path to a .keras file (default: from --scenario/--snr/--preset)")
    a = resolve_args(p.parse_args())
    scn = SCENARIOS[a.scenario]
    train_src, test_src = load_train_test(a)
    sim = OFDMSim(scn, a.pilot_dir, a.seed)
    base = Baselines(sim, train_src)
    lo, hi = a.pred_start, a.pred_start + N_OUT
    model = tf.keras.models.load_model(a.model or model_file(a, a.scenario, a.snr))
    print(f"\n{scn.title}, SNR {a.snr:g} dB, {a.num_test} random frames")
    for k, v in evaluate(sim, model, base, test_src, a.snr, a.num_test, lo, hi).items():
        print(f"  BER {k:5s}: {v:.5f}")
    bits, Yp, Yd = sim.clone(a.seed + 99).batch(test_src, 1, a.snr, np.random.default_rng(a.seed + 99))
    pred = (model.predict(features(Yp, Yd), verbose=0) > 0.5).astype(int)[0]
    print(f"\nOne random test frame, payload bits {lo}..{hi - 1}:")
    print("  sent    :", "".join(map(str, bits[0, lo:hi])))
    print("  detected:", "".join(map(str, pred)))
