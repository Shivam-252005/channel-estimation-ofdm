"""Paper Fig. 3 - BER vs SNR of the DNN, LS and MMSE with 64 pilots and with only 8 pilots.

    python fig3_pilots.py --preset short
"""
import argparse

from config import add_common_args, resolve_args
from experiments import plot_figure, sources

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a = resolve_args(add_common_args(p).parse_args())
    tr, te = sources(a)
    plot_figure("fig3_pilots", "Fig. 3: DNN vs LS / MMSE, 64 and 8 pilots",
                [("p64", ["LS", "MMSE", "DNN"], " (64 pilots)", "-"),
                 ("p8", ["LS", "MMSE", "DNN"], " (8 pilots)", "--")], a, tr, te)
