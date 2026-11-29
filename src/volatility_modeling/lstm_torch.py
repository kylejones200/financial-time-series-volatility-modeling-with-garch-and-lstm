"""The same stacked LSTM in PyTorch."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from volatility_modeling.config import LstmConfig
from volatility_modeling.sequences import split_validation


class VolatilityLSTM(nn.Module):
    """LSTM -> Dropout -> LSTM -> Dropout -> Linear(1) on the last time step."""

    def __init__(self, hidden_units: tuple[int, int], dropout: float) -> None:
        """Create the layers.

        Args:
            hidden_units: Units in the first and second LSTM layers.
            dropout: Dropout rate after each LSTM layer.
        """
        super().__init__()
        first_units, second_units = hidden_units
        self.lstm1 = nn.LSTM(1, first_units, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(first_units, second_units, batch_first=True)
        self.drop2 = nn.Dropout(dropout)
        self.head = nn.Linear(second_units, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``(batch, n_lags, 1)`` windows to ``(batch, 1)`` predictions."""
        out, _ = self.lstm1(x)
        out, _ = self.lstm2(self.drop1(out))
        return self.head(self.drop2(out[:, -1, :]))


def train_torch_lstm(X: np.ndarray, y: np.ndarray, config: LstmConfig) -> dict[str, float]:
    """Train with Adam on MSE, holding out the last ``validation_split`` share like Keras.

    Args:
        X: Lag windows, shape ``(n, n_lags)``.
        y: Squared next scaled return, shape ``(n,)``.
        config: Training settings and seed.

    Returns:
        ``{"train_mse": ..., "val_mse": ...}`` after the last epoch, dropout off.
    """
    torch.manual_seed(config.seed)
    features = torch.as_tensor(X[..., np.newaxis], dtype=torch.float32)
    targets = torch.as_tensor(y, dtype=torch.float32).unsqueeze(1)
    cut = split_validation(len(features), config.validation_split)
    loader = DataLoader(
        TensorDataset(features[:cut], targets[:cut]),
        batch_size=config.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(config.seed),
    )
    model = VolatilityLSTM(config.hidden_units, config.dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loss_fn = nn.MSELoss()
    for _ in range(config.epochs):
        model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss_fn(model(batch_x), batch_y).backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        train_mse = loss_fn(model(features[:cut]), targets[:cut]).item()
        val_mse = loss_fn(model(features[cut:]), targets[cut:]).item()
    return {"train_mse": float(train_mse), "val_mse": float(val_mse)}
