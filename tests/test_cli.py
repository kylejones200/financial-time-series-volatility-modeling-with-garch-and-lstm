"""CLI tests on the bundled data, LSTM skipped to stay fast."""

import logging

from volatility_modeling import cli
from volatility_modeling.config import RunConfig


def test_defaults_are_article_values() -> None:
    config = cli.build_config(cli.build_parser().parse_args([]))
    assert config == RunConfig()
    assert config.lstm.n_lags == 20
    assert config.lstm.epochs == 50
    assert config.risk.confidence == 0.95


def test_overrides_parse() -> None:
    args = cli.build_parser().parse_args(
        ["--epochs", "3", "--lstm", "torch", "--gjr-dist", "normal"]
    )
    config = cli.build_config(args)
    assert config.lstm.epochs == 3
    assert config.lstm.backends == ("torch",)
    assert config.garch.gjr_dist == "normal"


def test_run_logs_results_and_writes_figure(tmp_path, caplog) -> None:
    caplog.set_level(logging.INFO)
    output_log = tmp_path / "logs" / "output.log"
    argv = ["--lstm", "--figure-dir", str(tmp_path), "--output-log", str(output_log)]
    assert cli.main(argv) == 0
    text = output_log.read_text(encoding="utf-8")
    assert "54 annual totals 1970-2023 -> 53 log returns (%)" in text
    assert "GJR-GARCH(1,1,1), t innovations" in text
    assert "one-step-ahead 95% VaR" in text
    assert "LSTM" not in text
    assert text == "".join(f"{record.getMessage()}\n" for record in caplog.records)
    assert (tmp_path / "garch_volatility.png").stat().st_size > 0
