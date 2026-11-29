"""Run settings and fixed facts for the volatility article.

Each dataclass groups the settings of one article section. The defaults are the
values in the published post, so running the CLI without flags reproduces it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Repository layout: this file is src/volatility_modeling/config.py, so the root is two up.
REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_LOG = REPO_ROOT / "output.log"  # copy of every reported line, rewritten each run
DATA_PATH = REPO_ROOT / "data" / "pr_OK.parquet"  # EIA SEDS Oklahoma prices and expenditures
FIGURE_DIR = REPO_ROOT / "figures"

PERCENT_PER_UNIT = 100.0  # log returns are reported in percent
SERIES_NAME = "value"  # name of the annual total series, as in the article's code


@dataclass(frozen=True)
class GarchConfig:
    """Settings for the GARCH(1,1) and GJR-GARCH fits.

    Attributes:
        p: Lag order of the squared-shock (ARCH) term (periods).
        q: Lag order of the lagged-variance (GARCH) term (periods).
        dist: Innovation distribution of the GARCH(1,1) fit.
        gjr_o: Lag order of the asymmetry term in GJR-GARCH (periods).
        gjr_dist: Innovation distribution of the GJR-GARCH fit (Student-t for fat tails).
        arch_lm_lags: Lags in the ARCH LM test on standardized residuals (periods).
    """

    p: int = 1
    q: int = 1
    dist: str = "normal"
    gjr_o: int = 1
    gjr_dist: str = "t"
    arch_lm_lags: int = 5


@dataclass(frozen=True)
class RiskConfig:
    """Settings for Value at Risk and Expected Shortfall.

    Attributes:
        confidence: VaR confidence level p (0 to 1).
        horizon: Forecast horizon of the volatility used for VaR (periods).
    """

    confidence: float = 0.95
    horizon: int = 1


@dataclass(frozen=True)
class LstmConfig:
    """Settings for the stacked LSTM on squared scaled returns.

    Attributes:
        n_lags: Past returns in each input sequence (periods).
        hidden_units: Units in the first and second LSTM layers (count).
        dropout: Dropout rate after each LSTM layer (0 to 1).
        epochs: Training passes over the data (count).
        batch_size: Sequences per gradient step (count).
        validation_split: Share of the last sequences held out for validation (0 to 1).
        learning_rate: Adam step size (the Keras ``"adam"`` default).
        seed: Seed for NumPy, TensorFlow and PyTorch.
        backends: LSTM implementations to train (``"keras"`` as in the article, ``"torch"``).
    """

    n_lags: int = 20
    hidden_units: tuple[int, int] = (64, 32)
    dropout: float = 0.2
    epochs: int = 50
    batch_size: int = 32
    validation_split: float = 0.2
    learning_rate: float = 1e-3
    seed: int = 42
    backends: tuple[str, ...] = ("keras", "torch")


@dataclass(frozen=True)
class RunConfig:
    """All settings for one CLI run."""

    data_path: Path = DATA_PATH
    figure_dir: Path = FIGURE_DIR
    garch: GarchConfig = field(default_factory=GarchConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    lstm: LstmConfig = field(default_factory=LstmConfig)
