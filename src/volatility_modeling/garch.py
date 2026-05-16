"""GARCH(1,1), GJR-GARCH, and risk metrics (VaR / expected shortfall)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

from arch import arch_model
from scipy import stats

from volatility_modeling.data import configure_logging, load_config, load_returns
from volatility_modeling.paths import DEFAULT_CONFIG_PATH

logger = logging.getLogger(__name__)


def _garch_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    return cfg.get("garch") or {}


def run(config_path: Path | str | None = None) -> dict[str, Any]:
    """Fit GARCH / GJR-GARCH and compute risk metrics; settings from config.yaml."""
    cfg = load_config(Path(config_path) if config_path else None)
    gcfg = _garch_cfg(cfg)
    gjr_cfg = gcfg.get("gjr") or {}
    risk_cfg = gcfg.get("risk") or {}

    returns = load_returns(config_path)
    p, q = int(gcfg.get("p", 1)), int(gcfg.get("q", 1))
    dist = str(gcfg.get("dist", "normal"))
    disp = gcfg.get("disp", "off")

    model = arch_model(returns, vol="Garch", p=p, q=q, dist=dist)
    result = model.fit(disp=disp)
    logger.info("\n%s", result.summary())

    out: dict[str, Any] = {
        "garch_result": result,
        "conditional_volatility": result.conditional_volatility,
    }

    if gjr_cfg.get("enabled", True):
        o = int(gjr_cfg.get("o", 1))
        gjr_dist = str(gjr_cfg.get("dist", "t"))
        gjr_model = arch_model(returns, vol="Garch", p=p, o=o, q=q, dist=gjr_dist)
        gjr_result = gjr_model.fit(disp=disp)
        out["gjr_result"] = gjr_result
        logger.info("\n%s", gjr_result.summary())

    var_level = float(risk_cfg.get("var_level", 0.95))
    horizon = int(risk_cfg.get("horizon", 1))
    vol_forecast = result.forecast(horizon=horizon).variance.iloc[-1, 0] ** 0.5
    z = stats.norm.ppf(var_level)
    var = returns.mean() - z * vol_forecast
    es = returns.mean() - (stats.norm.pdf(z) / (1 - var_level)) * vol_forecast

    logger.info("1-day %s VaR: %.3f%%", f"{var_level:.0%}", var)
    logger.info("1-day %s expected shortfall: %.3f%%", f"{var_level:.0%}", es)
    out.update(
        {
            "vol_forecast": float(vol_forecast),
            "var": float(var),
            "expected_shortfall": float(es),
            "var_level": var_level,
        }
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="GARCH volatility and risk metrics")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to config.yaml",
    )
    args = parser.parse_args()
    configure_logging(args.config)
    run(args.config)


if __name__ == "__main__":
    main()
