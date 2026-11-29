"""Wiring tests for both LSTM backends with tiny networks (no downloads)."""

import math

import numpy as np
import pytest

from volatility_modeling.config import LstmConfig

TINY = LstmConfig(n_lags=5, hidden_units=(4, 2), epochs=2, batch_size=8)


@pytest.fixture
def tiny_data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = rng.uniform(size=(20, TINY.n_lags))
    return X, X[:, -1] ** 2


def test_torch_lstm_trains_and_is_repeatable(tiny_data) -> None:
    from volatility_modeling.lstm_torch import train_torch_lstm

    first = train_torch_lstm(*tiny_data, TINY)
    second = train_torch_lstm(*tiny_data, TINY)
    assert first == second
    assert all(math.isfinite(value) for value in first.values())


def test_torch_model_output_shape() -> None:
    import torch

    from volatility_modeling.lstm_torch import VolatilityLSTM

    model = VolatilityLSTM(TINY.hidden_units, TINY.dropout)
    assert model(torch.zeros(3, TINY.n_lags, 1)).shape == (3, 1)


def test_keras_lstm_matches_article_layers(tiny_data) -> None:
    pytest.importorskip("tensorflow")
    from volatility_modeling.lstm_keras import build_keras_lstm, train_keras_lstm

    model = build_keras_lstm(LstmConfig())
    names = [layer.__class__.__name__ for layer in model.layers]
    assert names == ["LSTM", "Dropout", "LSTM", "Dropout", "Dense"]
    assert model.output_shape == (None, 1)
    losses = train_keras_lstm(*tiny_data, TINY)
    assert all(math.isfinite(value) for value in losses.values())
