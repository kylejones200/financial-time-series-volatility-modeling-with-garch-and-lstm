"""Repository root and default paths for data, config, and outputs."""

from pathlib import Path

# src/volatility_modeling/paths.py -> repo root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_PARQUET_PATH = DEFAULT_DATA_DIR / "pr_OK.parquet"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"


def resolve_project_path(rel: str | Path) -> Path:
    """Resolve a config-relative path against the repository root."""
    path = Path(rel)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path
