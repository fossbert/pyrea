"""Common size and text standard of the pyrea figures.

A single panel is made for **70 mm width** (about 1/3 of an A4 page) and at most **74 mm height** (1/4 of the page), with text of at least 5.5 pt at that size, so that it can
be placed in a manuscript without rescaling. Figures with many rows grow in height only beyond ``MAX_H`` (rows must stay readable). Overview figures are built from such panels
(:func:`overview_size`) and stay within the width of an A4 text block (180 mm).

``panel_size`` gives the default ``figsize`` of the plot functions; ``small_rc`` is the matching ``matplotlib`` style (``with pr.small_style(): ...``, also used inside the plot functions).
"""

from __future__ import annotations

from contextlib import contextmanager
from functools import wraps
from typing import Optional, Tuple

import matplotlib.pyplot as plt

__all__ = ["small", "MM", "PANEL_W", "PANEL_H", "MAX_H", "TEXT_W", "FONT", "panel_size", "overview_size", "small_rc", "small_style", "polish"]

MM = 1 / 25.4                    # inch per mm
PANEL_W = 70 * MM                # 1/3 of an A4 page
PANEL_H = 62 * MM                # default height of a panel
MAX_H = 74 * MM                  # 1/4 of an A4 page
TEXT_W = 180 * MM                # width of an A4 text block
FONT = {"title": 7.0, "label": 6.5, "tick": 6.0, "note": 5.5}      # pt: panel title, axis label, tick label, annotations / legends

small_rc = {
    "font.size": FONT["label"], "axes.titlesize": FONT["title"], "axes.labelsize": FONT["label"],
    "xtick.labelsize": FONT["tick"], "ytick.labelsize": FONT["tick"], "legend.fontsize": FONT["note"],
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.0, "ytick.major.size": 2.0,
    "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 2.0, "axes.titlepad": 3.0, "lines.linewidth": 0.8, "lines.markersize": 3.0,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.handlelength": 1.2, "legend.handletextpad": 0.4,
    "legend.borderaxespad": 0.3, "pdf.fonttype": 42, "svg.fonttype": "none",
}


@contextmanager
def small_style():
    """``matplotlib`` style of the small panels (6-7 pt text, thin lines, no top / right spines)."""
    with plt.rc_context(small_rc):
        yield


def small(fn):
    """Decorator: draw with the small style (:data:`small_rc`) so that text that is not sized explicitly follows the 6-7 pt standard."""
    @wraps(fn)
    def inner(*args, **kwargs):
        with plt.rc_context(small_rc):
            return fn(*args, **kwargs)
    return inner


def panel_size(rows: int = 0, cols: int = 0, row_h: float = 0.125, col_w: float = 0.2, left: float = 0.9, bottom: float = 0.5, width: Optional[float] = None,
               height: Optional[float] = None) -> Tuple[float, float]:
    """Default ``figsize`` (inch) of a panel: 70 mm wide; the height follows ``rows`` (``bottom + rows * row_h``, between 40 mm and 74 mm; more rows make it taller, since the rows must stay readable).
    ``cols`` limits the width of a matrix to ``left + cols * col_w`` (never above 70 mm). ``width`` / ``height`` (inch) override."""
    w = width if width is not None else (min(PANEL_W, left + cols * col_w) if cols else PANEL_W)
    if height is not None:
        return float(w), float(height)
    if rows:
        h = bottom + rows * row_h
        h = max(h, 40 * MM) if h <= MAX_H else h
    else:
        h = PANEL_H
    return float(w), float(h)


def overview_size(ncols: int, nrows: int = 1, panel_w: Optional[float] = None, panel_h: Optional[float] = None) -> Tuple[float, float]:
    """``figsize`` of an overview of ``ncols`` x ``nrows`` panels within 180 mm width: the panel width is ``min(70 mm, 180 mm / ncols)``, the height ``panel_h`` (default 62 mm) per row."""
    pw = panel_w if panel_w is not None else min(PANEL_W, TEXT_W / ncols)
    return float(pw * ncols), float((panel_h if panel_h is not None else PANEL_H) * nrows)


def polish(ax, grid: bool = False):
    """Apply the small style to an existing Axes (tick labels, spines, optional light grid) and return it."""
    ax.tick_params(axis="both", labelsize=FONT["tick"], length=2.0, width=0.5, pad=1.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(0.5)
    ax.xaxis.label.set_size(FONT["label"])
    ax.yaxis.label.set_size(FONT["label"])
    ax.title.set_size(FONT["title"])
    if grid:
        ax.grid(color="0.92", lw=0.4)
    return ax
