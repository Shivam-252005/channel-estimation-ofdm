"""Paper Fig. 4 - BER vs SNR without cyclic prefix.

    python fig4_no_cp.py --preset short
"""
import argparse

from config import add_common_args, resolve_args
from experiments import plot_figure, sources

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a = resolve_args(add_common_args(p).parse_args())
    tr, te = sources(a)
    plot_figure("fig4_no_cp", "Fig. 4: no cyclic prefix (64 pilots)",
                [("nocp", ["LS", "MMSE", "DNN"], "", "-")], a, tr, te)
