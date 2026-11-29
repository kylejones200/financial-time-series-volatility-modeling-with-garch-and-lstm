"""Command line entry point: fit the article's models and log the numbers."""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

from volatility_modeling.config import (
    OUTPUT_LOG,
    REPO_ROOT,
    GarchConfig,
    LstmConfig,
    RiskConfig,
    RunConfig,
)
from volatility_modeling.data import compute_log_returns, load_price_totals
from volatility_modeling.garch import (
    ALPHA,
    BETA,
    GAMMA,
    MU,
    NU,
    OMEGA,
    compute_long_run_variance,
    compute_persistence,
    compute_risk_metrics,
    fit_garch,
    fit_gjr_garch,
    forecast_volatility,
    run_arch_lm_test,
)
from volatility_modeling.plotting import plot_returns_and_volatility
from volatility_modeling.sequences import make_sequences, scale_returns

LOG_FORMAT = "%(message)s"  # bare report lines, no timestamps, so output.log is reproducible
FIGURE_NAME = "garch_volatility.png"
FIGURE_LABEL = "Oklahoma energy price returns"
BACKENDS = ("keras", "torch")

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser; defaults come from the config dataclasses.

    Returns:
        Configured parser.
    """
    run, garch, risk, lstm = RunConfig(), GarchConfig(), RiskConfig(), LstmConfig()
    parser = argparse.ArgumentParser(
        prog="volatility-modeling",
        description="GARCH(1,1), GJR-GARCH, VaR/ES and LSTM on Oklahoma energy price returns.",
    )
    parser.add_argument("--data", type=Path, default=run.data_path, help="EIA SEDS parquet")
    parser.add_argument("--figure-dir", type=Path, default=run.figure_dir)
    parser.add_argument("--no-figure", action="store_true", help="skip writing the figure")
    parser.add_argument("--garch-dist", default=garch.dist)
    parser.add_argument("--gjr-dist", default=garch.gjr_dist)
    parser.add_argument("--arch-lm-lags", type=int, default=garch.arch_lm_lags)
    parser.add_argument("--confidence", type=float, default=risk.confidence)
    parser.add_argument("--n-lags", type=int, default=lstm.n_lags)
    parser.add_argument("--epochs", type=int, default=lstm.epochs)
    parser.add_argument("--batch-size", type=int, default=lstm.batch_size)
    parser.add_argument("--seed", type=int, default=lstm.seed)
    parser.add_argument(
        "--lstm",
        nargs="*",
        choices=BACKENDS,
        default=list(lstm.backends),
        help="LSTM implementations to train (none: skip the LSTM)",
    )
    parser.add_argument(
        "--output-log",
        type=Path,
        default=OUTPUT_LOG,
        help=f"file that receives a copy of every reported line (default: {OUTPUT_LOG.name})",
    )
    return parser


def build_config(args: argparse.Namespace) -> RunConfig:
    """Turn parsed arguments into a frozen run config.

    Args:
        args: Output of :func:`build_parser`'s ``parse_args``.

    Returns:
        The run config.
    """
    base = RunConfig()
    return RunConfig(
        data_path=args.data,
        figure_dir=args.figure_dir,
        garch=replace(
            base.garch, dist=args.garch_dist, gjr_dist=args.gjr_dist, arch_lm_lags=args.arch_lm_lags
        ),
        risk=replace(base.risk, confidence=args.confidence),
        lstm=replace(
            base.lstm,
            n_lags=args.n_lags,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.seed,
            backends=tuple(args.lstm),
        ),
    )


def configure_logging(output_log: Path) -> logging.FileHandler:
    """Send report lines to stdout and to ``output_log`` (rewritten each run).

    Args:
        output_log: File that receives a copy of every reported line.

    Returns:
        The file handler, for the caller to remove and close when the run ends.
    """
    output_log.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(output_log, mode="w", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        handlers=[logging.StreamHandler(sys.stdout), file_handler],
    )
    root = logging.getLogger()
    if file_handler not in root.handlers:  # basicConfig is a no-op once root has handlers
        root.addHandler(file_handler)
    return file_handler


def display_path(path: Path) -> Path:
    """Show a path relative to the repository root when it lies inside it.

    Args:
        path: Path to report.

    Returns:
        ``path`` relative to ``REPO_ROOT``, or unchanged when outside it.
    """
    resolved = path.resolve()
    return resolved.relative_to(REPO_ROOT) if resolved.is_relative_to(REPO_ROOT) else path


def report_garch(returns: pd.Series, config: RunConfig) -> pd.Series:
    """Fit both GARCH models, log parameters, diagnostics and risk metrics.

    Args:
        returns: Log returns in percent.
        config: Run settings.

    Returns:
        GARCH(1,1) conditional volatility in percent.
    """
    garch = fit_garch(returns, config.garch)
    params = garch.params
    logger.info("GARCH(1,1), %s innovations", config.garch.dist)
    logger.info(
        "  mu=%.4f  omega=%.4f  alpha=%.4f  beta=%.4f",
        params[MU],
        params[OMEGA],
        params[ALPHA],
        params[BETA],
    )
    logger.info("  persistence alpha+beta=%.4f", compute_persistence(garch))
    logger.info("  long-run variance omega/(1-alpha-beta)=%.4f", compute_long_run_variance(garch))
    logger.info("  log-likelihood=%.3f  AIC=%.3f", garch.loglikelihood, garch.aic)
    stat, pval = run_arch_lm_test(garch, config.garch.arch_lm_lags)
    logger.info(
        "  ARCH LM (%d lags) on std. residuals: stat=%.3f p=%.3f",
        config.garch.arch_lm_lags,
        stat,
        pval,
    )
    vol = garch.conditional_volatility
    logger.info(
        "  conditional volatility: min=%.2f%%  max=%.2f%%  last=%.2f%% (%d)",
        vol.min(),
        vol.max(),
        vol.iloc[-1],
        vol.index[-1].year,
    )

    gjr = fit_gjr_garch(returns, config.garch)
    gparams = gjr.params
    logger.info("GJR-GARCH(1,1,1), %s innovations", config.garch.gjr_dist)
    logger.info(
        "  mu=%.4f  omega=%.4f  alpha=%.4f  gamma=%.4f  beta=%.4f  nu=%.2f",
        gparams[MU],
        gparams[OMEGA],
        gparams[ALPHA],
        gparams[GAMMA],
        gparams[BETA],
        gparams[NU],
    )
    logger.info("  log-likelihood=%.3f  AIC=%.3f", gjr.loglikelihood, gjr.aic)

    vol_forecast = forecast_volatility(garch, config.risk.horizon)
    risk = compute_risk_metrics(returns, vol_forecast, config.risk)
    level = f"{config.risk.confidence:.0%}"
    logger.info("Risk (GARCH(1,1) forecast, horizon %d year)", config.risk.horizon)
    logger.info("  volatility forecast: %.3f%%", risk.vol_forecast)
    logger.info("  one-step-ahead %s VaR: %.3f%%", level, risk.value_at_risk)
    logger.info("  one-step-ahead %s ES: %.3f%%", level, risk.expected_shortfall)
    return vol


def report_lstm(returns: pd.Series, config: RunConfig) -> None:
    """Train each selected LSTM backend and log its final losses.

    Args:
        returns: Log returns in percent.
        config: Run settings.
    """
    lstm = config.lstm
    X, y = make_sequences(scale_returns(returns), lstm.n_lags)
    logger.info("LSTM: %d sequences of %d lags, %d epochs", len(X), lstm.n_lags, lstm.epochs)
    for backend in lstm.backends:
        if backend == "keras":
            from volatility_modeling.lstm_keras import train_keras_lstm as train
        else:
            from volatility_modeling.lstm_torch import train_torch_lstm as train
        losses = train(X, y, lstm)
        logger.info(
            "  %-5s train MSE=%.6f  validation MSE=%.6f",
            backend,
            losses["train_mse"],
            losses["val_mse"],
        )


def run(config: RunConfig, write_figure: bool) -> int:
    """Run every article section with ``config``.

    Args:
        config: Run settings.
        write_figure: Save the returns/volatility figure.

    Returns:
        Process exit code.
    """
    prices = load_price_totals(config.data_path)
    returns = compute_log_returns(prices)
    logger.info("Data: %s", display_path(config.data_path))
    logger.info(
        "  %d annual totals %d-%d -> %d log returns (%%)",
        len(prices),
        prices.index[0].year,
        prices.index[-1].year,
        len(returns),
    )
    logger.info(
        "  mean=%.3f  std=%.3f  min=%.2f (%d)  max=%.2f (%d)",
        returns.mean(),
        returns.std(),
        returns.min(),
        returns.idxmin().year,
        returns.max(),
        returns.idxmax().year,
    )
    vol = report_garch(returns, config)
    if config.lstm.backends:
        report_lstm(returns, config)
    if write_figure:
        path = plot_returns_and_volatility(
            returns, vol, config.figure_dir / FIGURE_NAME, FIGURE_LABEL
        )
        logger.info("figure: %s", display_path(path))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, configure logging, and run.

    Args:
        argv: Arguments (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    args = build_parser().parse_args(argv)
    file_handler = configure_logging(args.output_log)
    try:
        return run(build_config(args), write_figure=not args.no_figure)
    finally:
        logging.getLogger().removeHandler(file_handler)
        file_handler.close()


if __name__ == "__main__":
    raise SystemExit(main())
