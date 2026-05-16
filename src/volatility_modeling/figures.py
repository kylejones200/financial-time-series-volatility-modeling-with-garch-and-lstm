"""Tufte-style figures for the volatility modeling article."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from volatility_modeling import garch
from volatility_modeling.data import configure_logging, load_config, load_returns
from volatility_modeling.paths import DEFAULT_CONFIG_PATH, resolve_project_path

logger = logging.getLogger(__name__)


def _setup_plot_style(cfg: dict[str, Any]) -> None:
    out = cfg.get("output") or {}
    font = out.get("font_family", "serif")
    try:
        import signalplot

        signalplot.apply(font_family=font)
    except ImportError:
        plt.rcParams.update({"font.family": font})


def _figures_dir(cfg: dict[str, Any]) -> Path:
    out = cfg.get("output") or {}
    rel = out.get("figures_dir", "outputs/figures")
    path = resolve_project_path(rel)
    path.mkdir(parents=True, exist_ok=True)
    return path


def plot_garch_volatility(
    config_path: Path | str | None = None,
    garch_result: dict[str, Any] | None = None,
) -> Path:
    """Plot returns and GARCH conditional volatility; save to configured output dir."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    cfg = load_config(path)
    _setup_plot_style(cfg)
    figures_dir = _figures_dir(cfg)
    out_cfg = cfg.get("output") or {}
    dpi = int(out_cfg.get("figure_dpi", 100))
    fmt = str(out_cfg.get("figure_format", "png"))
    filename = out_cfg.get("garch_volatility_chart", "garch_volatility.png")
    out_path = figures_dir / filename

    returns = load_returns(path)
    if garch_result is None:
        garch_result = garch.run(path)
    cond_vol = garch_result["conditional_volatility"]

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(returns.index, returns.values, linewidth=0.6, color="#333333")
    axes[0].set_ylabel("Returns (%)")
    axes[0].set_title("Daily log returns")

    axes[1].plot(cond_vol.index, cond_vol.values, linewidth=0.6, color="#333333")
    axes[1].set_ylabel("Conditional σ")
    axes[1].set_xlabel("Date")
    axes[1].set_title("GARCH(1,1) conditional volatility")

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, format=fmt, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_path)
    return out_path


def run(
    config_path: Path | str | None = None,
    garch_result: dict[str, Any] | None = None,
) -> dict[str, Path]:
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    configure_logging(path)
    return {"garch_volatility": plot_garch_volatility(path, garch_result=garch_result)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate article figures")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
