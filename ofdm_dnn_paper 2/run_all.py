"""Run every experiment (Figs. 3-7) one after another.  Models and results are cached, so an
interrupted run can be restarted and only the missing points are recomputed.

    python run_all.py --preset short           # quick look
    python run_all.py --preset paper           # the authors' training length (very slow)
All other options (--snrs, --steps, --data_dir, --pilot_dir ...) are passed on to every script.
"""
import subprocess
import sys

SCRIPTS = ["fig3_pilots.py", "fig4_no_cp.py", "fig5_clipping.py", "fig6_combined.py", "fig7_robustness.py"]

if __name__ == "__main__":
    for s in SCRIPTS:
        print(f"\n######## {s}", flush=True)
        subprocess.run([sys.executable, s] + sys.argv[1:], check=True)
