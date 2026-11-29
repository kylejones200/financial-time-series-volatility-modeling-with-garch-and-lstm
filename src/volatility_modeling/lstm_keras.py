"""Stacked LSTM in TensorFlow / Keras, as written in the article."""

from __future__ import annotations

import numpy as np

from volatility_modeling.config import LstmConfig
from volatility_modeling.sequences import split_validation


def build_keras_lstm(config: LstmConfig):
    """Build and compile LSTM(64) -> Dropout -> LSTM(32) -> Dropout -> Dense(1).

    TensorFlow is imported here so the rest of the package loads without it.

    Args:
        config: Layer sizes, dropout and learning rate.

    Returns:
        A compiled ``tf.keras.Sequential`` model with MSE loss.
    """
    import tensorflow as tf

    first_units, second_units = config.hidden_units
    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=(config.n_lags, 1)),
            tf.keras.layers.LSTM(first_units, return_sequences=True),
            tf.keras.layers.Dropout(config.dropout),
            tf.keras.layers.LSTM(second_units),
            tf.keras.layers.Dropout(config.dropout),
            tf.keras.layers.Dense(1),
        ]
    )
    model.compile(optimizer=tf.keras.optimizers.Adam(config.learning_rate), loss="mse")
    return model


def train_keras_lstm(X: np.ndarray, y: np.ndarray, config: LstmConfig) -> dict[str, float]:
    """Train the Keras LSTM with the article's ``fit`` call and return the final losses.

    Args:
        X: Lag windows, shape ``(n, n_lags)``.
        y: Squared next scaled return, shape ``(n,)``.
        config: Training settings and seed.

    Returns:
        ``{"train_mse": ..., "val_mse": ...}`` after the last epoch, dropout off.
    """
    import tensorflow as tf

    tf.keras.utils.set_random_seed(config.seed)
    tf.config.experimental.enable_op_determinism()  # repeatable losses across runs
    model = build_keras_lstm(config)
    features = X[..., np.newaxis]
    model.fit(
        features,
        y,
        epochs=config.epochs,
        batch_size=config.batch_size,
        validation_split=config.validation_split,
        verbose=0,
    )
    # Evaluate with dropout off on the same split Keras used, like the PyTorch version.
    cut = split_validation(len(features), config.validation_split)
    return {
        "train_mse": float(model.evaluate(features[:cut], y[:cut], verbose=0)),
        "val_mse": float(model.evaluate(features[cut:], y[cut:], verbose=0)),
    }
