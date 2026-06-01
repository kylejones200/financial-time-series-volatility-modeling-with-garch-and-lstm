"""GARCH(1,1) log-likelihood (Gaussian innovations)."""

from __future__ import annotations

import numpy as np


def garch11_variance(
    returns: np.ndarray, omega: float, alpha: float, beta: float
) -> np.ndarray:
    r = np.asarray(returns, dtype=float)
    n = len(r)
    if n == 0:
        return np.empty(0, dtype=float)
    h = np.zeros(n, dtype=float)
    h[0] = r[0] ** 2
    for t in range(1, n):
        h[t] = omega + alpha * r[t - 1] ** 2 + beta * h[t - 1]
    return h


def garch11_loglikelihood(
    returns: np.ndarray, omega: float, alpha: float, beta: float
) -> float:
    r = np.asarray(returns, dtype=float)
    h = garch11_variance(r, omega, alpha, beta)
    ll = 0.0
    for ri, ht in zip(r, h):
        ht = max(ht, 1e-12)
        ll += -0.5 * (np.log(ht) + ri * ri / ht)
    return float(ll)
