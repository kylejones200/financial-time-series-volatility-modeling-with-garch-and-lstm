"""Tests for LSTM sequence building and the validation split."""

import numpy as np
import pandas as pd

from volatility_modeling.sequences import make_sequences, scale_returns, split_validation


def test_scale_returns_maps_to_unit_interval() -> None:
    scaled = scale_returns(pd.Series([-2.0, 0.0, 2.0]))
    np.testing.assert_allclose(scaled, [0.0, 0.5, 1.0])


def test_make_sequences_windows_and_squared_targets() -> None:
    series = np.arange(6, dtype=float)
    X, y = make_sequences(series, n_lags=3)
    np.testing.assert_array_equal(X, [[0, 1, 2], [1, 2, 3], [2, 3, 4]])
    np.testing.assert_array_equal(y, [9, 16, 25])


def test_article_data_gives_33_sequences() -> None:
    # 53 annual returns with 20 lags leave 33 windows.
    X, y = make_sequences(np.zeros(53), n_lags=20)
    assert X.shape == (33, 20)
    assert y.shape == (33,)


def test_split_validation_matches_keras_floor() -> None:
    # Keras 3 keeps floor(33 * 0.8) = 26 samples for training.
    assert split_validation(33, 0.2) == 26
    assert split_validation(10, 0.2) == 8
