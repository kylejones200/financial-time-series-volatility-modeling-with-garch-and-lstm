"""Turn returns into (lag window, squared next return) pairs for the LSTM."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def scale_returns(returns: pd.Series) -> np.ndarray:
    """Min-max scale returns to [0, 1], as the article does before building sequences.

    Args:
        returns: Log returns in percent.

    Returns:
        Scaled returns as a 1-D array.
    """
    return MinMaxScaler().fit_transform(returns.to_numpy().reshape(-1, 1)).flatten()


def make_sequences(series: np.ndarray, n_lags: int) -> tuple[np.ndarray, np.ndarray]:
    """Build lag windows and squared-value targets (a realized-variance proxy).

    Args:
        series: Scaled returns.
        n_lags: Window length (periods).

    Returns:
        ``X`` with shape ``(len(series) - n_lags, n_lags)`` and ``y`` with the
        square of the value that follows each window.
    """
    windows = [series[i - n_lags : i] for i in range(n_lags, len(series))]
    targets = [series[i] ** 2 for i in range(n_lags, len(series))]
    return np.array(windows).reshape(-1, n_lags), np.array(targets)


def split_validation(n_samples: int, validation_split: float) -> int:
    """Return the number of training samples when the last share is held out.

    Matches Keras ``validation_split``: the held-out samples are the last ones and
    the training share is rounded down (Keras 3 ``train_validation_split``).

    Args:
        n_samples: Number of sequences.
        validation_split: Share held out (0 to 1).

    Returns:
        Index of the first validation sample.
    """
    return math.floor(n_samples * (1 - validation_split))
