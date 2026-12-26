"""Constants, scenarios, presets and the command-line options shared by every script."""
import argparse
import os
from dataclasses import dataclass

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

K = 64            # subcarriers
CP = 16           # cyclic prefix length
MU = 2            # bits per symbol (QPSK)
N_BITS = K * MU   # 128 payload bits per OFDM data block
N_IN = 4 * K      # DNN input: Re/Im of pilot block + Re/Im of data block
N_OUT = 16        # bits predicted by one network


@dataclass(frozen=True)
class Scenario:
    name: str
    pilots: int
    cp: bool
    clip: float | None      # clipping ratio CR = A / sigma, None = no clipping
    title: str


# The five receiver conditions used in the paper's Figs. 3-6
SCENARIOS = {
    "p64":  Scenario("p64", 64, True, None, "64 pilots, CP"),
    "p8":   Scenario("p8", 8, True, None, "8 pilots, CP"),
    "nocp": Scenario("nocp", 64, False, None, "64 pilots, no CP"),
    "clip": Scenario("clip", 64, True, 1.0, "64 pilots, CP, clipping (CR=1)"),
    "all":  Scenario("all", 8, False, 1.0, "8 pilots, no CP, clipping (CR=1)"),
}

DEFAULT_SNRS = [5, 10, 15, 20, 25, 30]

# How long / how big a run is.  'paper' mirrors the original code (20000 epochs x 50 batches).
PRESETS = {
    "smoke":  dict(steps=1_500,     train_files=5,   test_files=2,  num_test=20_000),
    "short":  dict(steps=20_000,    train_files=30,  test_files=5,  num_test=100_000),
    "medium": dict(steps=150_000,   train_files=100, test_files=20, num_test=200_000),
    "paper":  dict(steps=1_000_000, train_files=300, test_files=100, num_test=500_000),
}


def add_common_args(p):
    g = p.add_argument_group("data")
    g.add_argument("--data_dir", default="data", help="folder holding the extracted H_dataset")
    g.add_argument("--pilot_dir", default="pilots",
                   help="folder with Pilot_<P> files (use OFDM_DNN/DNN_Detection to reuse the authors' pilots)")
    g = p.add_argument_group("run size (a --preset fills these; explicit flags override it)")
    g.add_argument("--preset", default="short", choices=list(PRESETS))
    g.add_argument("--steps", type=int, default=None, help="training steps (1 step = 1 batch)")
    g.add_argument("--train_files", type=int, default=None, help="of files 1..300")
    g.add_argument("--test_files", type=int, default=None, help="of files 301..400")
    g.add_argument("--num_test", type=int, default=None, help="random test frames per SNR point")
    g = p.add_argument_group("training")
    g.add_argument("--batch", type=int, default=1000)
    g.add_argument("--lr", type=float, default=1e-3)
    g.add_argument("--lr_decay_steps", type=int, default=None, help="lr /5 every N steps (default steps/3)")
    g.add_argument("--workers", type=int, default=2, help="threads generating training frames")
    g.add_argument("--input_scale", type=float, default=1.0, help="multiply DNN inputs (1 = as in the paper)")
    g.add_argument("--pred_start", type=int, default=16, help="first of the 16 predicted bits")
    g.add_argument("--snrs", type=float, nargs="+", default=DEFAULT_SNRS)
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
