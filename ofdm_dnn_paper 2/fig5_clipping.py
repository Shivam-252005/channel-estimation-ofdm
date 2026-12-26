"""Paper Fig. 5 - BER vs SNR with clipping noise (clipping ratio CR = 1).

    python fig5_clipping.py --preset short
"""
import argparse

from config import add_common_args, resolve_args
from experiments import plot_figure, sources

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a = resolve_args(add_common_args(p).parse_args())
    tr, te = sources(a)
    plot_figure("fig5_clipping", "Fig. 5: clipping noise, CR = 1 (64 pilots)",
                [("clip", ["MMSE", "DNN"], "", "-")], a, tr, te)
