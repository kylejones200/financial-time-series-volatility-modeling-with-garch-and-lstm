"""The article's figure: returns above, GARCH conditional volatility below."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

STYLE_PATH = Path(__file__).with_name("article.mplstyle")  # shared Medium article style
GAIN_COLOR = "dimgray"  # positive returns
LOSS_COLOR = "silver"  # negative returns
FILL_COLOR = "gainsboro"  # area under the volatility line
LINE_COLOR = "black"
RETURN_LIMIT_MARGIN = 3.5  # symmetric return axis = largest |return| times this, as in the post
FIGURE_SIZE_IN = (8.0, 5.0)  # width, height (inches)
LABEL_POSITION = (0.015, 0.95)  # panel label, axes fraction


def plot_returns_and_volatility(
    returns: pd.Series, conditional_vol: pd.Series, path: Path, label: str
) -> Path:
    """Draw signed returns and the GARCH volatility path, then save.

    Args:
        returns: Log returns in percent.
        conditional_vol: GARCH conditional volatility in percent.
        path: Output image path; parent directories are created.
        label: Text written in the top panel.

    Returns:
        The path written.
    """
    plt.style.use(STYLE_PATH)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=FIGURE_SIZE_IN, sharex=True)
    top.fill_between(returns.index, returns, 0, where=returns >= 0, color=GAIN_COLOR, lw=0)
    top.fill_between(returns.index, returns, 0, where=returns < 0, color=LOSS_COLOR, lw=0)
    top.axhline(0, color=LOSS_COLOR, lw=1)
    limit = float(returns.abs().max()) * RETURN_LIMIT_MARGIN
    top.set_ylim(-limit, limit)
    top.set_ylabel("Log return (%)")
    top.text(*LABEL_POSITION, label, transform=top.transAxes, va="top")
    bottom.fill_between(conditional_vol.index, conditional_vol, 0, color=FILL_COLOR)
    bottom.plot(conditional_vol.index, conditional_vol, color=LINE_COLOR)
    bottom.set_ylabel("GARCH volatility (%)")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
