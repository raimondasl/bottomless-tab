"""Adapters from the round-1 breakers' kinks API to the round-2-b oracle."""
import numpy as np
import bottomless.oracle as O


def kinks_compat(lp, lo, hi, cfg):
    r = lo.shape[0]
    kr, kz, flag = lp.kinks(np.arange(r), lo, hi, cfg)
    k = O._by_row(kr, kz, r) if kr.size else np.full((r, 1), np.nan)
    return k, flag


def nokinks(self, rows, lo, hi, cfg):
    return np.array([], dtype=int), np.array([]), np.zeros(self.mu.shape[0], dtype=bool)
