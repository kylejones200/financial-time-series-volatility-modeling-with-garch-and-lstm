"""Tests for the Python GARCH(1,1) kernel mirrored in rust/."""

import math

import numpy as np
import pytest

from volatility_modeling.kernel import compute_garch11_loglikelihood, compute_garch11_variance


def test_variance_recursion_by_hand() -> None:
    h = compute_garch11_variance(np.array([1.0, 2.0, 0.0]), omega=0.1, alpha=0.2, beta=0.5)
    # h0 = 1^2; h1 = 0.1 + 0.2*1 + 0.5*1 = 0.8; h2 = 0.1 + 0.2*4 + 0.5*0.8 = 1.3
    np.testing.assert_allclose(h, [1.0, 0.8, 1.3])


def test_empty_returns_give_empty_variance() -> None:
    assert compute_garch11_variance(np.array([]), 0.1, 0.1, 0.8).size == 0


def test_loglikelihood_by_hand() -> None:
    r = np.array([1.0, 2.0, 0.0])
    h = np.array([1.0, 0.8, 1.3])
    expected = -0.5 * sum(math.log(v) + x * x / v for x, v in zip(r, h, strict=True))
    assert compute_garch11_loglikelihood(r, 0.1, 0.2, 0.5) == pytest.approx(expected)
