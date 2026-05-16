"""Run volatility models selected in config.yaml."""

from __future__ import annotations

import argparse
import copy
import logging
from pathlib import Path
from typing import Any

import numpy as np

from volatility_modeling.data import configure_logging, load_config
from volatility_modeling.paths import DEFAULT_CONFIG_PATH

logger = logging.getLogger(__name__)

PIPELINES = ("garch", "lstm_torch", "lstm_tf", "figures")


def _apply_seed(cfg: dict[str, Any]) -> None:
    seed = (cfg.get("data") or {}).get("seed")
    if seed is not None:
        np.random.seed(int(seed))


def run_all(
    config_path: Path | str | None = None,
    *,
    only: list[str] | None = None,
) -> dict[str, Any]:
    """
    Execute enabled pipelines from config.

    Returns a dict of pipeline name -> return value from each ``run()`` function.
    """
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    configure_logging(path)
    cfg = load_config(path)
    if only is not None:
        cfg = copy.deepcopy(cfg)
        cfg["run"] = {name: name in only for name in PIPELINES}

    run_cfg = cfg.get("run") or {}
    _apply_seed(cfg)

    results: dict[str, Any] = {}

    if run_cfg.get("garch", False):
        logger.info("Running GARCH pipeline")
        from volatility_modeling import garch

        results["garch"] = garch.run(path)

    if run_cfg.get("lstm_torch", False):
        logger.info("Running PyTorch LSTM pipeline")
        from volatility_modeling import lstm_torch

        results["lstm_torch"] = lstm_torch.run(path)

    if run_cfg.get("lstm_tf", False):
        logger.info("Running TensorFlow LSTM pipeline")
        from volatility_modeling import lstm_tf

        results["lstm_tf"] = lstm_tf.run(path)

    if run_cfg.get("figures", False):
        logger.info("Generating figures")
        from volatility_modeling import figures

        results["figures"] = figures.run(path, garch_result=results.get("garch"))

    if not results:
        raise ValueError(
            "No pipelines enabled. Set run.garch, run.lstm_torch, run.lstm_tf, "
            "or run.figures to true in config.yaml."
        )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run GARCH / LSTM volatility pipelines per config.yaml"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to config.yaml",
    )
    parser.add_argument(
        "--only",
        choices=PIPELINES,
        action="append",
        dest="only",
        help="Run only these pipelines (overrides config run flags)",
    )
    args = parser.parse_args()
    run_all(args.config, only=args.only)


if __name__ == "__main__":
    main()
