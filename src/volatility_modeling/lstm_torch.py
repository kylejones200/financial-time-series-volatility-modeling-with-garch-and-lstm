"""LSTM volatility model (PyTorch)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from volatility_modeling.data import (
    configure_logging,
    load_config,
    load_returns,
    make_sequences,
)
from volatility_modeling.paths import DEFAULT_CONFIG_PATH

logger = logging.getLogger(__name__)


class VolatilityLSTM(nn.Module):
    """Stacked LSTM -> Dropout -> Dense(1) for squared-return targets."""

    def __init__(self, hidden: list[int], dropout: float = 0.2):
        super().__init__()
        h1, h2 = int(hidden[0]), int(hidden[1])
        self.lstm1 = nn.LSTM(1, h1, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(h1, h2, batch_first=True)
        self.drop2 = nn.Dropout(dropout)
        self.fc = nn.Linear(h2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm1(x)
        out = self.drop1(out)
        out, _ = self.lstm2(out)
        out = self.drop2(out[:, -1, :])
        return self.fc(out)


def train_lstm(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    validation_split: float,
    lr: float = 1e-3,
) -> float:
    X_t = torch.as_tensor(X[..., np.newaxis], dtype=torch.float32)
    y_t = torch.as_tensor(y, dtype=torch.float32).unsqueeze(1)
    n_val = max(1, int(len(X_t) * validation_split))
    X_val, y_val = X_t[-n_val:], y_t[-n_val:]
    X_tr, y_tr = X_t[:-n_val], y_t[:-n_val]
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    val_loss = float("nan")
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val), y_val).item()

    return val_loss


def run(config_path: Path | str | None = None) -> dict[str, Any]:
    """Train PyTorch LSTM; settings from config.yaml lstm section."""
    cfg = load_config(Path(config_path) if config_path else None)
    lcfg = cfg.get("lstm") or {}
    seed = (cfg.get("data") or {}).get("seed")
    if seed is not None:
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))

    n_lags = int(lcfg.get("n_lags", 20))
    hidden = lcfg.get("hidden", [64, 32])
    dropout = float(lcfg.get("dropout", 0.2))
    epochs = int(lcfg.get("epochs", 50))
    batch_size = int(lcfg.get("batch_size", 32))
    validation_split = float(lcfg.get("validation_split", 0.2))
    returns = load_returns(config_path)
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(returns.values.reshape(-1, 1)).flatten()
    X, y = make_sequences(scaled, n_lags=n_lags)
    model = VolatilityLSTM(hidden=hidden, dropout=dropout)
    val_loss = train_lstm(
        model,
        X,
        y,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
    )
    logger.info("Final validation MSE: %.6f", val_loss)
    return {
        "model": model,
        "scaler": scaler,
        "val_loss": val_loss,
        "n_sequences": len(X),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="PyTorch LSTM volatility model")
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to config.yaml"
    )
    args = parser.parse_args()
    configure_logging(args.config)
    run(args.config)


if __name__ == "__main__":
    main()
