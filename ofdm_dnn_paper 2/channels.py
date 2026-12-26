"""Channel sources: the WINNER II dataset from the paper's repo, and a synthetic generator (Fig. 7)."""
import glob
import os
import sys
import time
import zipfile

import numpy as np


# ---------------------------------------------------------------- dataset files
def prepare_dataset(zip_dir, out_dir):
    """Join H_dataset.zip.001..004 and extract (about 1.5 GB)."""
    parts = sorted(glob.glob(os.path.join(zip_dir, "H_dataset.zip.0*")))
    if not parts:
        sys.exit(f"No H_dataset.zip.00x files found in {zip_dir}")
    os.makedirs(out_dir, exist_ok=True)
    joined = os.path.join(out_dir, "_H_dataset_joined.zip")
    print(f"Joining {len(parts)} parts ...")
    with open(joined, "wb") as dst:
        for p in parts:
            with open(p, "rb") as src:
                while chunk := src.read(1 << 24):
                    dst.write(chunk)
    print("Extracting ...")
    with zipfile.ZipFile(joined) as z:
        z.extractall(out_dir)
    os.remove(joined)
    print("Done. Channel files are in", find_channel_dir(out_dir))


def find_channel_dir(data_dir):
    for d in (data_dir, os.path.join(data_dir, "H_dataset"),
              os.path.join(data_dir, "H_dataset", "H_dataset")):
        if os.path.isfile(os.path.join(d, "1.txt")):
            return d
    sys.exit(f"Could not find 1.txt under {data_dir}. Run prepare_data.py first.")


def load_channels(data_dir, first, last):
    """Files first..last (inclusive); each line = 16 real + 16 imaginary taps."""
    d = find_channel_dir(data_dir)
    cache = os.path.join(d, f"cache_{first}_{last}.npy")
    if os.path.isfile(cache):
        return np.load(cache)
    out, t0 = [], time.time()
    for i in range(first, last + 1):
        with open(os.path.join(d, f"{i}.txt")) as f:
            a = np.fromstring(f.read(), sep=" ", dtype=np.float32).reshape(-1, 32)
        out.append((a[:, :16] + 1j * a[:, 16:]).astype(np.complex64))
        if (i - first + 1) % 50 == 0:
            print(f"  loaded {i - first + 1} files ({time.time() - t0:.0f}s)", flush=True)
    h = np.concatenate(out)
    try:
        np.save(cache, h)
    except OSError:
        pass
    return h


# ---------------------------------------------------------------- channel sources
class DatasetChannels:
    """Draws channels at random from an array (n, taps)."""

    def __init__(self, h):
        self.h = h

    def sample(self, n, rng):
        return self.h[rng.integers(0, len(self.h), n)]


class SyntheticChannels:
    """Sample-spaced multipath channel: `paths` rays with random integer delays in [0, max_delay),
    exponentially decaying power, Rayleigh gains, unit average energy.  Stand-in for WINNER II
    (whose generator is not in the repo) used only for the mismatch experiment of Fig. 7."""

    def __init__(self, paths=24, max_delay=16, decay=None):
        self.paths, self.max_delay = paths, max_delay
        self.taps = max(max_delay, 16)
        self.decay = decay if decay else max_delay / 4.0

    def sample(self, n, rng):
        delay = rng.integers(0, self.max_delay, (n, self.paths))
        power = np.exp(-delay / self.decay)
        gain = np.sqrt(power / 2) * (rng.standard_normal((n, self.paths)) +
                                     1j * rng.standard_normal((n, self.paths)))
        h = np.zeros((n, self.taps), dtype=np.complex64)
        rows = np.arange(n)
        for k in range(self.paths):
            h[rows, delay[:, k]] += gain[:, k]
        h /= np.sqrt(np.mean(np.sum(np.abs(h) ** 2, axis=1)))   # unit average energy
        return h


def load_train_test(args):
    """Same split as the authors' code: files 1-300 train, 301-400 test."""
    print(f"Loading {args.train_files} training and {args.test_files} test channel files ...", flush=True)
    htr = load_channels(args.data_dir, 1, args.train_files)
    hte = load_channels(args.data_dir, 301, 300 + args.test_files)
    print(f"  train channels: {len(htr)}   test channels: {len(hte)}", flush=True)
    return DatasetChannels(htr), DatasetChannels(hte)
