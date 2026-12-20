"""Dark-Notion-Folio Matplotlib theme (Lexend + IBM Plex Mono on #0A0A0A / #0F0F0F)."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np

FONTS_DIR = Path(__file__).resolve().parent / "fonts"

# Exact tokens from dark-notion-folio/src/index.css (.dark)
BG = "#0A0A0A"          # hsl(0, 0%, 4%)
CARD = "#0F0F0F"        # hsl(0, 0%, 6%)
SURFACE = "#141414"     # hsl(0, 0%, 8%)
BORDER = "#242424"      # hsl(0, 0%, 14%)
GRID = "#1E1E1E"        # hsl(0, 0%, 12%)
TEXT_PRI = "#F2F2F2"    # hsl(0, 0%, 95%)
TEXT_SEC = "#A6A6A6"    # hsl(0, 0%, 65%)
TEXT_TER = "#737373"    # hsl(0, 0%, 45%)

# Harmonized dark-mode series palette anchored to site accents (--reading-note, --reading-quote, --destructive)
PALETTE = {
    "terminal_rl": "#EF5350",            # crimson (--destructive)
    "discounted_terminal_rl": "#D49B54", # warm amber (--reading-note)
    "discounted_dense_rl": "#4ADE80",    # crisp emerald
    "oracle_rl_centered": "#38BDF8",     # bright cyan
    "oracle_rl": "#7DD3FC",              # pale cyan
    "opsd_frozen": "#A78BFA",            # soft violet
    "opsd": "#C4B5FD",                   # muted lilac
    "opsd_k8": "#94A3B8",                # cool slate
    "opd": "#5CA4C4",                    # slate-sky (--reading-quote)
}

LABELS = {
    "terminal_rl": "Terminal RL (g=1.0)",
    "discounted_terminal_rl": "Disc. Terminal RL (g=0.9)",
    "discounted_dense_rl": "Disc. Dense RL (g=0.9)",
    "oracle_rl_centered": "Oracle RL (centered)",
    "oracle_rl": "Oracle RL (uncentered)",
    "opsd_frozen": "OPSD (frozen 4B)",
    "opsd": "OPSD (moving)",
    "opsd_k8": "OPSD K=8 (moving)",
    "opd": "OPD (14B teacher)",
}

FONT_MONO = "IBM Plex Mono"
FONT_SANS = "Lexend"


def apply_folio_theme() -> None:
    """Register Lexend + IBM Plex Mono TTFs and configure dark-notion-folio rcParams."""
    for ttf in sorted(FONTS_DIR.glob("*.ttf")):
        fm.fontManager.addfont(str(ttf))

    mpl.rcParams.update(
        {
            "figure.facecolor": BG,
            "figure.edgecolor": BG,
            "axes.facecolor": CARD,
            "axes.edgecolor": BORDER,
            "axes.linewidth": 0.9,
            "axes.labelcolor": TEXT_SEC,
            "axes.titlecolor": TEXT_PRI,
            "axes.titlesize": 11,
            "axes.titleweight": "semibold",
            "axes.labelsize": 9.5,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "grid.alpha": 0.9,
            "xtick.color": TEXT_SEC,
            "ytick.color": TEXT_SEC,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "text.color": TEXT_PRI,
            "font.family": FONT_SANS,
            "font.sans-serif": [FONT_SANS, "DejaVu Sans"],
            "font.monospace": [FONT_MONO, "DejaVu Sans Mono"],
            "legend.facecolor": CARD,
            "legend.edgecolor": BORDER,
            "legend.labelcolor": TEXT_PRI,
            "legend.fontsize": 8.8,
            "savefig.facecolor": BG,
            "savefig.edgecolor": BG,
            "savefig.dpi": 220,
        }
    )


def style_axis(ax, hide_top_right: bool = True, mono_ticks: bool = True) -> None:
    ax.set_facecolor(CARD)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_color(BORDER)
        ax.spines[side].set_linewidth(0.9)
    if hide_top_right:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax.tick_params(colors=TEXT_SEC, length=3.5, width=0.8)
    if mono_ticks:
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_fontfamily(FONT_MONO)


def kde2d(
    xs: np.ndarray,
    ys: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    bw_scale: float = 0.5,
) -> np.ndarray:
    """Pure-NumPy 2D Gaussian KDE."""
    if len(xs) < 3:
        return np.zeros_like(gx)
    sx = max(float(np.std(xs)), 1e-4) * bw_scale
    sy = max(float(np.std(ys)), 1e-4) * bw_scale
    dx = (gx[..., None] - xs[None, None, :]) / sx
    dy = (gy[..., None] - ys[None, None, :]) / sy
    return np.exp(-0.5 * (dx * dx + dy * dy)).mean(axis=-1)


def add_title_and_subtitle(fig: plt.Figure, title: str, subtitle: str, y_title: float = 0.965) -> None:
    fig.text(
        0.04,
        y_title,
        title,
        fontsize=14.5,
        fontweight="bold",
        color=TEXT_PRI,
        fontfamily=FONT_SANS,
        ha="left",
        va="top",
    )
    fig.text(
        0.04,
        y_title - 0.038,
        subtitle,
        fontsize=9.5,
        color=TEXT_SEC,
        fontfamily=FONT_SANS,
        ha="left",
        va="top",
    )
