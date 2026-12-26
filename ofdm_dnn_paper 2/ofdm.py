"""Vectorised OFDM link simulator: one pilot block + one data block through the same channel."""
import os
import sys

import numpy as np

from config import K, CP, MU, N_BITS


def qpsk(bits):
    b = bits.reshape(bits.shape[:-1] + (-1, 2))
    return ((2 * b[..., 0] - 1) + 1j * (2 * b[..., 1] - 1)).astype(np.complex64)


def rand_qpsk(rng, shape):
    return qpsk(rng.integers(0, 2, shape[:-1] + (shape[-1] * 2,)))


def load_pilots(P, pilot_dir):
    path = os.path.join(pilot_dir, f"Pilot_{P}")
    if os.path.isfile(path):
        bits = np.loadtxt(path, delimiter=",").astype(np.int64)
        if bits.size != P * MU:
            sys.exit(f"{path} has {bits.size} bits, expected {P * MU}")
    else:
        os.makedirs(pilot_dir, exist_ok=True)
        bits = np.random.default_rng(0).integers(0, 2, P * MU)
        np.savetxt(path, bits, delimiter=",")
        print(f"Created pilot file {path}")
    return qpsk(bits)


class OFDMSim:
    """Scenario-aware simulator (pilots / CP / clipping), same channel model as the original code.

    The SNR is set per frame: noise power = mean received power * 10^(-SNR/10).
    Without CP the prefix is the tail of an unrelated random block (as in the authors' code).
    """

    def __init__(self, scenario, pilot_dir="pilots", seed=0):
        assert K % scenario.pilots == 0, "pilots must divide 64"
        self.scn = scenario
        self.P, self.cp, self.clip = scenario.pilots, scenario.cp, scenario.clip
        self.pilot_dir = pilot_dir
        self.pc = np.arange(K)[:: K // self.P]
        self.pv = load_pilots(self.P, pilot_dir)
        self.rng = np.random.default_rng(seed)

    def clone(self, seed):
        return OFDMSim(self.scn, self.pilot_dir, seed)

    def _tx(self, X):
        x = np.fft.ifft(X, axis=1)
        pre = x[:, -CP:] if self.cp else np.fft.ifft(rand_qpsk(self.rng, X.shape), axis=1)[:, -CP:]
        s = np.concatenate([pre, x], axis=1)
        if self.clip:
            sigma = np.sqrt(np.mean(np.abs(s) ** 2, axis=1, keepdims=True))
            s = s * np.minimum(1.0, self.clip * sigma / np.maximum(np.abs(s), 1e-12))
        return s

    def _rx(self, s, h, snr_db):
        B, N = s.shape
        L = h.shape[1]
        y = np.zeros((B, N + L - 1), dtype=np.complex64)
        for l in range(L):                                   # batched linear convolution
            y[:, l:l + N] += h[:, l:l + 1] * s
        p = np.mean(np.abs(y) ** 2, axis=1, keepdims=True)
        sig = np.sqrt(p * 10 ** (-snr_db / 10) / 2)
        n = sig * (self.rng.standard_normal(y.shape) + 1j * self.rng.standard_normal(y.shape))
        return (y + n.astype(np.complex64))[:, CP:CP + K]

    def frame(self, bits, h, snr_db):
        """bits (B,128) 0/1, h (B,taps).  Returns received time-domain pilot and data blocks."""
        Xp = rand_qpsk(self.rng, (B := bits.shape[0], K))
        Xp[:, self.pc] = self.pv
        Xd = qpsk(bits)
        return self._rx(self._tx(Xp), h, snr_db), self._rx(self._tx(Xd), h, snr_db)

    def batch(self, source, n, snr_db, rng):
        """Random bits + random channels -> (bits, Yp, Yd)."""
        bits = rng.integers(0, 2, (n, N_BITS))
        Yp, Yd = self.frame(bits, source.sample(n, rng), snr_db)
        return bits, Yp, Yd


def features(Yp, Yd):
    """DNN input = [Re Yp, Im Yp, Re Yd, Im Yd]  (time domain, 256 numbers)."""
    return np.concatenate([Yp.real, Yp.imag, Yd.real, Yd.imag], axis=1).astype(np.float32)
