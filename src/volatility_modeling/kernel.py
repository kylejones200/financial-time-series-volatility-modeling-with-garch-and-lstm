"""Python reference for the Rust GARCH(1,1) log-likelihood kernel in ``rust/``."""

from __future__ import annotations

import numpy as np

MIN_VARIANCE = 1e-12  # floor that keeps log(h) finite; same value as rust/core


def compute_garch11_variance(
    returns: np.ndarray, omega: float, alpha: float, beta: float
) -> np.ndarray:
    """Run the GARCH(1,1) variance recursion, seeded with the first squared return.

    Args:
        returns: Demeaned returns.
        omega: Variance intercept.
        alpha: Weight on the previous squared return.
        beta: Weight on the previous variance.

    Returns:
        Conditional variance for each period.
    """
    r = np.asarray(returns, dtype=float)
    h = np.zeros(len(r), dtype=float)
    if len(r) == 0:
        return h
    h[0] = r[0] ** 2
    for t in range(1, len(r)):
        h[t] = omega + alpha * r[t - 1] ** 2 + beta * h[t - 1]
    return h


def compute_garch11_loglikelihood(
    returns: np.ndarray, omega: float, alpha: float, beta: float
) -> float:
    """Gaussian GARCH(1,1) log-likelihood without the constant term.

    Args:
        returns: Demeaned returns.
        omega: Variance intercept.
        alpha: Weight on the previous squared return.
        beta: Weight on the previous variance.

    Returns:
        ``-0.5 * sum(log h_t + r_t^2 / h_t)``.
    """
    r = np.asarray(returns, dtype=float)
    h = np.maximum(compute_garch11_variance(r, omega, alpha, beta), MIN_VARIANCE)
    return float(-0.5 * np.sum(np.log(h) + r * r / h))
