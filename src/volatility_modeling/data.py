"""Load energy price series for volatility modeling (FRED or bundled parquet)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

try:
    import pandas_datareader.data as web
except ImportError:  # pragma: no cover - optional dependency
    web = None

from volatility_modeling.paths import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_PARQUET_PATH,
    resolve_project_path,
)

logger = logging.getLogger(__name__)


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    config_path = config_path or DEFAULT_CONFIG_PATH
    if not config_path.exists():
        return {}
    with open(config_path) as f:
        return yaml.safe_load(f) or {}


def configure_logging(config_path: Path | str | None = None) -> None:
    """Configure root logging once (level from config ``logging.level``)."""
    if logging.getLogger().handlers:
        return
    cfg = load_config(Path(config_path) if config_path else None)
    level_name = str((cfg.get("logging") or {}).get("level", "INFO"))
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def load_fred_prices(
    series: str = "DHHNGSP",
    start: str = "2010-01-01",
    end: str | None = None,
) -> pd.Series:
    """Daily spot prices from FRED via ``pandas_datareader`` (no API key required)."""
    if web is None:
        idx = pd.date_range(start, periods=500, freq="B")
        rng = np.random.default_rng(42)
        prices = 3.0 + np.cumsum(rng.normal(0, 0.05, len(idx)))
        return pd.Series(prices, index=idx, name=series)
    kwargs: dict[str, Any] = {"start": start}
    if end is not None:
        kwargs["end"] = end

    df = web.DataReader(series, "fred", **kwargs)
    prices = df.squeeze("columns")
    if isinstance(prices, pd.DataFrame):
        prices = prices.iloc[:, 0]
    prices = prices.dropna().astype(float)
    prices.name = series
    prices.index = pd.to_datetime(prices.index)
    return prices.sort_index()


def load_parquet_prices(data_path: Path | None = None) -> pd.Series:
    """Annual Oklahoma EIA production price totals (wide MSN × year parquet)."""
    data_path = Path(data_path or DEFAULT_PARQUET_PATH)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Data file not found: {data_path}\n"
            "Expected data/pr_OK.parquet or set data.source to fred in config.yaml."
        )

    if data_path.suffix == ".parquet":
        df = pd.read_parquet(data_path)
    else:
        df = pd.read_csv(data_path)

    year_cols = [col for col in df.columns if str(col).isdigit()]
    if not year_cols:
        raise ValueError(f"No year columns found in {data_path}")

    year_totals = df[year_cols].apply(pd.to_numeric, errors="coerce").sum(axis=0)
    return pd.Series(
        data=year_totals.values,
        index=pd.to_datetime(year_totals.index.astype(str), format="%Y"),
        name="value",
    ).sort_index()


def load_prices(config_path: Path | None = None) -> pd.Series:
    """Load prices using data.source from config.yaml (fred or parquet)."""
    cfg = load_config(config_path)
    data_cfg = cfg.get("data") or {}
    source = str(data_cfg.get("source", "fred")).lower()
    if source == "fred":
        fred_cfg = data_cfg.get("fred") or {}
        return load_fred_prices(
            series=fred_cfg.get("series", "DHHNGSP"),
            start=fred_cfg.get("start", "2010-01-01"),
            end=fred_cfg.get("end"),
        )

    if source == "parquet":
        parquet_cfg = data_cfg.get("parquet") or {}
        rel = parquet_cfg.get("path", "data/pr_OK.parquet")
        return load_parquet_prices(resolve_project_path(rel))

    raise ValueError(f"Unknown data.source: {source!r} (use 'fred' or 'parquet')")


def load_returns(config_path: Path | None = None) -> pd.Series:
    """Log returns in percent from configured price series."""
    prices = load_prices(config_path)
    return np.log(prices / prices.shift(1)).dropna() * 100


def make_sequences(
    series: np.ndarray, n_lags: int = 20
) -> tuple[np.ndarray, np.ndarray]:
    """Lag windows of scaled returns -> squared return targets (LSTM volatility proxy)."""
    X, y = [], []
    for i in range(n_lags, len(series)):
        X.append(series[i - n_lags : i])
        y.append(series[i] ** 2)
    return np.array(X), np.array(y)


load_oklahoma_price_totals = load_parquet_prices
