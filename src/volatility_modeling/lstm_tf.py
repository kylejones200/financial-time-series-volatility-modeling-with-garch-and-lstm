"""LSTM volatility model (TensorFlow / Keras)."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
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


class _LSTMForecaster(nn.Module):
    """LSTM forecaster (auto-generated PyTorch replacement for Keras Sequential)."""
    def __init__(self, n_features: int, hidden: int = 64, output_size: int = 1,
                 n_layers: int = 2, dropout: float = 0.0):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=n_layers,
                            batch_first=True, dropout=dropout if n_layers > 1 else 0)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.fc(self.drop(out[:, -1, :]))

def _train_torch(model: nn.Module, X_train, y_train, *,
                 epochs: int = 50, batch_size: int = 32,
                 lr: float = 0.001, validation_split: float = 0.2,
                 patience: int = 15) -> nn.Module:
    """Standard training loop replacing  + model.fit()."""
    X_t = torch.FloatTensor(X_train)
    y_t = torch.FloatTensor(y_train)
    if y_t.dim() == 1:
        y_t = y_t.unsqueeze(1)
    n_val = max(1, int(len(X_t) * validation_split))
    X_val, y_val = X_t[-n_val:], y_t[-n_val:]
    X_tr, y_tr = X_t[:-n_val], y_t[:-n_val]
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    best, wait = float("inf"), 0
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val), y_val).item()
        if val_loss < best:
            best, wait = val_loss, 0
        else:
            wait += 1
            if wait >= patience:
                break
    return model


def _predict_torch(model: nn.Module, X_test) -> "np.ndarray":
    """Replace model.predict()."""
    model.eval()
    with torch.no_grad():
        return model(torch.FloatTensor(X_test)).numpy()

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
        torch.manual_seed(int(seed))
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

    model = Sequential(
        [
            nn.LSTM(h1, input_shape=(n_lags, 1), return_sequences=True),
            nn.Dropout(dropout),
            nn.LSTM(h2),
            nn.Dropout(dropout),
            nn.Dense(1),
        ]
    )
        history = _train_torch(model, X[..., np.newaxis])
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
