"""Load the Oklahoma energy price file and turn it into log returns."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from volatility_modeling.config import PERCENT_PER_UNIT, SERIES_NAME


def load_price_totals(path: Path) -> pd.Series:
    """Sum every series in the EIA SEDS file by year ("Oklahoma production price totals").

    The file is wide: one row per MSN series code, one column per year. The
    article's ``["value"]`` series is the column-wise total of those rows.

    Args:
        path: Parquet (or CSV) file with year columns such as ``"1970"``.

    Returns:
        Annual totals indexed by the first day of each year, named ``"value"``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the file has no year columns.
    """
    if not path.exists():
        raise FileNotFoundError(f"data file not found: {path}")
    frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    year_columns = [column for column in frame.columns if str(column).isdigit()]
    if not year_columns:
        raise ValueError(f"no year columns in {path}")
    totals = frame[year_columns].apply(pd.to_numeric, errors="coerce").sum(axis=0)
    index = pd.to_datetime([str(year) for year in totals.index], format="%Y")
    return pd.Series(totals.to_numpy(dtype=float), index=index, name=SERIES_NAME).sort_index()


def compute_log_returns(prices: pd.Series) -> pd.Series:
    """Compute log returns in percent, dropping the first (undefined) period.

    Args:
        prices: Positive price or total series.

    Returns:
        ``100 * log(p_t / p_{t-1})``.
    """
    return np.log(prices / prices.shift(1)).dropna() * PERCENT_PER_UNIT
