"""Train ONE network for one scenario and one SNR (like the original Main.py / Train.py).

    python train.py --scenario p64 --snr 20 --preset short
Scenarios: p64 (64 pilots) | p8 (8 pilots) | nocp | clip | all
"""
import argparse
import os

from channels import load_train_test
from config import SCENARIOS, add_common_args, resolve_args
from dnn import train_dnn
from experiments import model_file

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.add_argument("--scenario", default="p64", choices=list(SCENARIOS))
    p.add_argument("--snr", type=float, default=20)
    a = resolve_args(p.parse_args())
    train_src, test_src = load_train_test(a)
    model = train_dnn(SCENARIOS[a.scenario], train_src, test_src, a.snr, a)
    os.makedirs(a.model_dir, exist_ok=True)
    path = model_file(a, a.scenario, a.snr)
    model.save(path)
    print("Saved model:", path)
