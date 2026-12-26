"""Paper Fig. 6 - all adversities together (8 pilots, no CP, clipping) vs the ideal condition.

    python fig6_combined.py --preset short
"""
import argparse

from config import add_common_args, resolve_args
from experiments import plot_figure, sources

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a = resolve_args(add_common_args(p).parse_args())
    tr, te = sources(a)
    plot_figure("fig6_combined", "Fig. 6: 8 pilots + no CP + clipping",
                [("all", ["MMSE", "DNN"], " (all adversities)", "-"),
                 ("p64", ["DNN"], " (ideal: 64 pilots, CP, no clipping)", ":")], a, tr, te)
