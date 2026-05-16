"""LSTM volatility model (TensorFlow / Keras)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.preprocessing import MinMaxScaler

from volatility_modeling.data import (
    configure_logging,
    load_config,
    load_returns,
    make_sequences,
)
from volatility_modeling.paths import DEFAULT_CONFIG_PATH

logger = logging.getLogger(__name__)


def run(config_path: Path | str | None = None) -> dict[str, Any]:
    """Train Keras LSTM; settings from config.yaml lstm section."""
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is required for the TF LSTM pipeline. "
            "Install with: uv sync --extra tensorflow"
        ) from exc

    cfg = load_config(Path(config_path) if config_path else None)
    lcfg = cfg.get("lstm") or {}
    seed = (cfg.get("data") or {}).get("seed")
    if seed is not None:
        tf.random.set_seed(int(seed))
        np.random.seed(int(seed))

    n_lags = int(lcfg.get("n_lags", 20))
    hidden = lcfg.get("hidden", [64, 32])
    h1, h2 = int(hidden[0]), int(hidden[1])
    dropout = float(lcfg.get("dropout", 0.2))
    epochs = int(lcfg.get("epochs", 50))
    batch_size = int(lcfg.get("batch_size", 32))
    validation_split = float(lcfg.get("validation_split", 0.2))
    verbose = int(lcfg.get("verbose", 0))
    optimizer = str(lcfg.get("optimizer", "adam"))

    returns = load_returns(config_path)
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(returns.values.reshape(-1, 1)).flatten()
    X, y = make_sequences(scaled, n_lags=n_lags)

    model = tf.keras.Sequential(
        [
            tf.keras.layers.LSTM(h1, input_shape=(n_lags, 1), return_sequences=True),
            tf.keras.layers.Dropout(dropout),
            tf.keras.layers.LSTM(h2),
            tf.keras.layers.Dropout(dropout),
            tf.keras.layers.Dense(1),
        ]
    )
    model.compile(optimizer=optimizer, loss="mse")
    history = model.fit(
        X[..., np.newaxis],
        y,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        verbose=verbose,
    )
    val_loss = float(min(history.history["val_loss"]))
    logger.info("Final validation MSE: %.6f", val_loss)

    return {
        "model": model,
        "history": history.history,
        "scaler": scaler,
        "val_loss": val_loss,
        "n_sequences": len(X),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="TensorFlow LSTM volatility model")
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to config.yaml"
    )
    args = parser.parse_args()
    configure_logging(args.config)
    run(args.config)


if __name__ == "__main__":
    main()
