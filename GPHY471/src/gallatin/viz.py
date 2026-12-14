"""Figure styling shared by all scripts.

Colours follow the validated categorical palette (fixed slot order; a storm type keeps
its colour in every figure) and a blue<->red diverging map with a gray midpoint for
anomalies. Marks are thin, grid/axes recessive, text in neutral inks.
"""
from __future__ import annotations

import matplotlib as mpl
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e3e3e3", "#ffffff"
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#0e3d7e", "#338ced", "#b6d5f8", "#efefef", "#f4b3b4", "#ec4647", "#9e2224"]
)


def type_color(i: int) -> str:
    return CATEGORICAL[i % len(CATEGORICAL)]


def style() -> None:
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "savefig.dpi": 200, "figure.dpi": 110,
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "regular", "axes.titlelocation": "left",
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": GRID, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 1.8, "lines.markersize": 5,
        "legend.frameon": False, "legend.fontsize": 8,
    })


def sym_limits(arrays, q: float = 98.0) -> float:
    """One symmetric colour limit shared by all panels so storm types are comparable."""
    return float(np.nanpercentile(np.abs(np.concatenate([np.ravel(a) for a in arrays])), q))


def type_names(cfg: dict, k: int) -> dict[int, str]:
    """Display names: the user's own names from config if given, else 'Type n'. Always numbered
    so a figure can be matched to a table even if a name is later changed."""
    given = (cfg.get("analysis", {}).get("type_names") or {})
    out = {}
    for t in range(k):
        nm = given.get(t, given.get(str(t)))
        out[t] = f"{t + 1}. {nm}" if nm else f"Type {t + 1}"
    return out
