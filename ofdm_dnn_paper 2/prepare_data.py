"""Join and extract the WINNER II channel dataset (H_dataset.zip.001 ... .004) from the paper's repo.

    python prepare_data.py --zip_dir OFDM_DNN/H_dataset --out data
"""
import argparse

from channels import prepare_dataset

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zip_dir", required=True, help="folder containing H_dataset.zip.001 .. .004")
    p.add_argument("--out", default="data")
    a = p.parse_args()
    prepare_dataset(a.zip_dir, a.out)
