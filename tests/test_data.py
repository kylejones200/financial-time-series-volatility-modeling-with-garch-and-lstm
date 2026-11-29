"""Tests for loading the EIA file and computing log returns."""

import numpy as np
import pandas as pd
import pytest

from volatility_modeling.config import DATA_PATH
from volatility_modeling.data import compute_log_returns, load_price_totals


def test_load_price_totals_sums_year_columns(tmp_path) -> None:
    frame = pd.DataFrame(
        {"MSN": ["A", "B"], "State": ["OK", "OK"], "2000": [1.0, 2.0], "2001": [3.0, 4.0]}
    )
    path = tmp_path / "prices.csv"
    frame.to_csv(path, index=False)
    totals = load_price_totals(path)
    assert totals.name == "value"
    assert totals.tolist() == [3.0, 7.0]
    assert [stamp.year for stamp in totals.index] == [2000, 2001]


def test_load_price_totals_rejects_files_without_years(tmp_path) -> None:
    path = tmp_path / "bad.csv"
    pd.DataFrame({"MSN": ["A"]}).to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_price_totals(path)


def test_compute_log_returns_is_percent() -> None:
    prices = pd.Series([100.0, 110.0, 99.0])
    returns = compute_log_returns(prices)
    np.testing.assert_allclose(returns, [100 * np.log(1.1), 100 * np.log(0.9)])


def test_bundled_file_matches_the_article_figure() -> None:
    # The article's return panel: 1970-2023 annual totals, largest move +10% in 1976, -9.5% in 1986.
    returns = compute_log_returns(load_price_totals(DATA_PATH))
    assert len(returns) == 53
    assert returns.idxmax().year == 1976
    assert returns.idxmin().year == 1986
    assert returns.max() == pytest.approx(10.14, abs=0.01)
    assert returns.min() == pytest.approx(-9.47, abs=0.01)
