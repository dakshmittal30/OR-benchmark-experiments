"""Shared paper-style matplotlib configuration + save helper.

Call `paper_style.apply()` once at the top of each analysis script.
Use `paper_style.savefig(fig, path)` to save PNG + PDF side-by-side.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import numpy as np


def apply() -> None:
    mpl.rcParams.update({
        "figure.dpi": 160,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,       # editable text in PDF
        "ps.fonttype": 42,
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9,
        "legend.frameon": True,
        "legend.framealpha": 0.85,
        "lines.linewidth": 1.8,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def savefig(fig, path, *, also_pdf: bool = True) -> None:
    """Save fig to `path` (as PNG by default) and a sibling .pdf."""
    p = Path(path)
    fig.savefig(p)
    if also_pdf and p.suffix.lower() != ".pdf":
        fig.savefig(p.with_suffix(".pdf"))


def cap_series(xs, ys, cutoff):
    """Return (xs, ys) truncated to entries with xs <= cutoff. If cutoff is
    None the inputs are returned unchanged."""
    if cutoff is None:
        return list(xs), list(ys)
    out_x, out_y = [], []
    for x, y in zip(xs, ys):
        if x > cutoff:
            break
        out_x.append(x)
        out_y.append(y)
    return out_x, out_y


_BASE_COLOR_CMAP = {
    "tab:blue":   "Blues",
    "tab:purple": "Purples",
    "tab:green":  "Greens",
    "tab:red":    "Reds",
    "tab:orange": "Oranges",
    "tab:gray":   "Greys",
    "tab:cyan":   "GnBu",
}


def shade_colors(base_color: str, n: int, low: float = 0.45, high: float = 0.92):
    """Return n light-to-dark variations of `base_color` from a matching
    matplotlib sequential colormap.

    e.g. shade_colors("tab:blue", 6) → 6 shades from light blue to navy.
    """
    import matplotlib.pyplot as plt
    cmap_name = _BASE_COLOR_CMAP.get(base_color, "viridis")
    if n <= 1:
        return [plt.get_cmap(cmap_name)(0.7)]
    return plt.get_cmap(cmap_name)(np.linspace(low, high, n))


def rolling_mean(ys, window: int) -> np.ndarray:
    """Centered rolling mean that divides by the actual valid-sample count at
    each index (no zero-padding artifact at the edges, unlike
    `np.convolve(..., mode='same')`).

    Returns an array of the same length as `ys` even when the window is
    larger than the input (np.convolve's `mode='same'` would otherwise return
    `max(len(ys), len(window))` and break callers that assume same length).
    """
    y = np.asarray(ys, dtype=float)
    if window <= 1 or y.size == 0:
        return y
    eff_window = min(int(window), y.size)
    kernel = np.ones(eff_window)
    numer = np.convolve(y, kernel, mode="same")
    denom = np.convolve(np.ones_like(y), kernel, mode="same")
    return numer / denom
