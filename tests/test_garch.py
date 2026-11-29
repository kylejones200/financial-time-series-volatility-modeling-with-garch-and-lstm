"""Tests for the GARCH fits and risk metrics on seeded synthetic returns."""

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from volatility_modeling.config import GarchConfig, RiskConfig
from volatility_modeling.garch import (
    compute_long_run_variance,
    compute_persistence,
    compute_risk_metrics,
    fit_garch,
    fit_gjr_garch,
    forecast_volatility,
    run_arch_lm_test,
)


@pytest.fixture(scope="module")
def seeded_returns() -> pd.Series:
    """2,000 returns simulated from GARCH(1,1) with omega=0.1, alpha=0.1, beta=0.85."""
    rng = np.random.default_rng(42)
    n = 2000
    omega, alpha, beta = 0.1, 0.1, 0.85
    variance = omega / (1 - alpha - beta)
    values = np.empty(n)
    for t in range(n):
        values[t] = rng.normal() * math.sqrt(variance)
        variance = omega + alpha * values[t] ** 2 + beta * variance
    return pd.Series(values)


def test_garch_recovers_persistence(seeded_returns) -> None:
    result = fit_garch(seeded_returns, GarchConfig())
    # True values: alpha 0.1, persistence 0.95, long-run variance 2.0; 2,000 draws give ~0.05 error.
    assert 0.03 < result.params["alpha[1]"] < 0.25
    assert 0.85 < compute_persistence(result) < 1.0
    assert compute_long_run_variance(result) == pytest.approx(2.0, rel=0.5)


def test_gjr_fit_has_asymmetry_and_t_parameters(seeded_returns) -> None:
    result = fit_gjr_garch(seeded_returns, GarchConfig())
    assert {"gamma[1]", "nu"} <= set(result.params.index)


def test_arch_lm_on_iid_noise_does_not_reject() -> None:
    noise = pd.Series(np.random.default_rng(0).normal(size=500))
    _, pval = run_arch_lm_test(fit_garch(noise, GarchConfig()), lags=5)
    assert pval > 0.05


def test_long_run_variance_is_infinite_without_mean_reversion() -> None:
    result = SimpleNamespace(params={"omega": 0.1, "alpha[1]": 0.2, "beta[1]": 0.8})
    assert compute_long_run_variance(result) == float("inf")


def test_forecast_volatility_is_positive(seeded_returns) -> None:
    assert forecast_volatility(fit_garch(seeded_returns, GarchConfig()), horizon=1) > 0


def test_risk_metrics_follow_the_article_formulas() -> None:
    returns = pd.Series([1.0, 2.0, 3.0])  # mean 2
    metrics = compute_risk_metrics(returns, vol_forecast=4.0, config=RiskConfig())
    z = stats.norm.ppf(0.95)
    assert metrics.value_at_risk == pytest.approx(2.0 - z * 4.0)
    assert metrics.expected_shortfall == pytest.approx(2.0 - stats.norm.pdf(z) / 0.05 * 4.0)
    assert metrics.expected_shortfall < metrics.value_at_risk
