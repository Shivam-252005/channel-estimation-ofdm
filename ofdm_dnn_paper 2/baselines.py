"""Conventional receivers: pilot-based LS and MMSE channel estimation + zero-forcing detection."""
import numpy as np

from config import K, N_BITS


class Baselines:
    def __init__(self, sim, source, n_stat=200_000):
        """The MMSE estimator is given the channel statistics (correlation + average energy),
        which it learns from `n_stat` channels of the training source -- as in the paper."""
        self.sim = sim
        h = source.sample(n_stat, np.random.default_rng(0))
        Hf = np.fft.fft(h, n=K, axis=1)
        self.R = (Hf.T @ Hf.conj()) / len(Hf)                    # frequency correlation matrix
        self.energy = float(np.mean(np.sum(np.abs(h) ** 2, axis=1)))
        grid = np.arange(K)
        self.M = np.stack([np.interp(grid, sim.pc, np.eye(sim.P)[j]) for j in range(sim.P)],
                          axis=1).astype(np.float32)             # linear interpolation (K x P)

    def _bits(self, Yd, Hest):
        Xh = np.fft.fft(Yd, axis=1) / Hest
        out = np.empty((Yd.shape[0], N_BITS), dtype=np.int8)
        out[:, 0::2] = Xh.real > 0
        out[:, 1::2] = Xh.imag > 0
        return out

    def _hls(self, Yp):
        return np.fft.fft(Yp, axis=1)[:, self.sim.pc] / self.sim.pv

    def ls(self, Yp, Yd, snr_db):
        Hls = self._hls(Yp)
        return self._bits(Yd, Hls if self.sim.P == K else Hls @ self.M.T)

    def mmse(self, Yp, Yd, snr_db):
        pc = self.sim.pc
        noise = self.energy * 10 ** (-snr_db / 10)               # noise variance of the LS estimate
        W = self.R[:, pc] @ np.linalg.inv(self.R[np.ix_(pc, pc)] + noise * np.eye(len(pc)))
        return self._bits(Yd, self._hls(Yp) @ W.T)
