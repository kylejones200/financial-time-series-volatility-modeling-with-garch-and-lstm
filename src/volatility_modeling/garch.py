"""GARCH(1,1), GJR-GARCH and the risk metrics built on their forecasts."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from arch import arch_model
from arch.univariate.base import ARCHModelResult
from scipy import stats

from volatility_modeling.config import GarchConfig, RiskConfig

ALPHA = "alpha[1]"  # arch parameter name of the ARCH term
BETA = "beta[1]"  # arch parameter name of the GARCH term
GAMMA = "gamma[1]"  # arch parameter name of the GJR asymmetry term
OMEGA = "omega"  # arch parameter name of the variance intercept
MU = "mu"  # arch parameter name of the constant mean
NU = "nu"  # arch parameter name of the Student-t degrees of freedom


@dataclass(frozen=True)
class RiskMetrics:
    """One-period risk figures from a volatility forecast (all in percent).

    Attributes:
        vol_forecast: Forecast standard deviation of the next return.
        value_at_risk: Return not undershot with probability ``confidence``.
        expected_shortfall: Mean return beyond the VaR threshold.
    """

    vol_forecast: float
    value_at_risk: float
    expected_shortfall: float


def fit_garch(returns: pd.Series, config: GarchConfig) -> ARCHModelResult:
    """Fit GARCH(p, q) with the article's settings.

    Args:
        returns: Log returns in percent.
        config: Model orders and innovation distribution.

    Returns:
        The fitted ``arch`` result.
    """
    model = arch_model(returns, vol="Garch", p=config.p, q=config.q, dist=config.dist)
    return model.fit(disp="off")


def fit_gjr_garch(returns: pd.Series, config: GarchConfig) -> ARCHModelResult:
    """Fit GJR-GARCH (asymmetric shocks) with Student-t innovations.

    Args:
        returns: Log returns in percent.
        config: Model orders, asymmetry order and innovation distribution.

    Returns:
        The fitted ``arch`` result.
    """
    model = arch_model(
        returns, vol="Garch", p=config.p, o=config.gjr_o, q=config.q, dist=config.gjr_dist
    )
    return model.fit(disp="off")


def compute_persistence(result: ARCHModelResult) -> float:
    """Return alpha + beta, the volatility persistence of a GARCH(1,1) fit.

    Args:
        result: Fitted GARCH(1,1) result.

    Returns:
        ``alpha[1] + beta[1]``.
    """
    return float(result.params[ALPHA] + result.params[BETA])


def compute_long_run_variance(result: ARCHModelResult) -> float:
    """Return omega / (1 - alpha - beta), the unconditional variance (percent squared).

    Args:
        result: Fitted GARCH(1,1) result.

    Returns:
        Long-run variance, or ``inf`` when persistence is 1 or more.
    """
    persistence = compute_persistence(result)
    if persistence >= 1:
        return float("inf")
    return float(result.params[OMEGA] / (1 - persistence))


def run_arch_lm_test(result: ARCHModelResult, lags: int) -> tuple[float, float]:
    """Run the ARCH LM test on standardized residuals.

    Args:
        result: Fitted ``arch`` result.
        lags: Number of lagged squared residuals in the auxiliary regression.

    Returns:
        Test statistic and p-value; a small p-value means volatility clustering remains.
    """
    test = result.arch_lm_test(lags=lags, standardized=True)
    return float(test.stat), float(test.pval)


def forecast_volatility(result: ARCHModelResult, horizon: int) -> float:
    """Forecast the standard deviation of the return ``horizon`` periods ahead.

    Args:
        result: Fitted ``arch`` result.
        horizon: Steps ahead.

    Returns:
        Forecast volatility in percent.
    """
    variance = result.forecast(horizon=horizon).variance.iloc[-1, horizon - 1]
    return float(variance**0.5)


def compute_risk_metrics(
    returns: pd.Series, vol_forecast: float, config: RiskConfig
) -> RiskMetrics:
    """Compute normal VaR and Expected Shortfall as in the article.

    Args:
        returns: Log returns in percent (their mean is the drift).
        vol_forecast: Forecast standard deviation in percent.
        config: Confidence level.

    Returns:
        VaR and ES at ``config.confidence``.
    """
    z_score = stats.norm.ppf(config.confidence)
    tail = 1 - config.confidence
    mean = float(returns.mean())
    value_at_risk = mean - z_score * vol_forecast
    expected_shortfall = mean - (stats.norm.pdf(z_score) / tail) * vol_forecast
    return RiskMetrics(vol_forecast, float(value_at_risk), float(expected_shortfall))
