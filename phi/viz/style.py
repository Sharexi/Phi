"""One visual language for every Phi figure.

Colors are assigned by the job they do:

- **identity** (which H₁ generator, which series): the categorical slots, in
  fixed order, never cycled. On one plot, at most three slots are colour-coded;
  more are told apart by line style and direct labels.
- **magnitude** (an unsigned field): one hue, light to dark.
- **polarity** (a signed cochain, a potential): two hues with a neutral gray
  at zero, symmetric around it.

Text always uses the text inks, never a series colour. Axes and grids recede.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm

#: Categorical slots, in order (validated palette, light mode).
CATEGORICAL = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
#: How many categorical slots may share one plot when every pair can touch.
MAX_COLORED = 3
LINESTYLES = ("-", "--", ":", "-.")

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
SURFACE = "#ffffff"
STRUCTURE = "#c8c8c8"  # mesh edges, axes
FILL = "#f2f2f2"  # neutral interior fill
NEUTRAL = "#efefef"  # diverging midpoint

SEQUENTIAL = LinearSegmentedColormap.from_list(
    "phi_sequential",
    ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
)
DIVERGING = LinearSegmentedColormap.from_list(
    "phi_diverging",
    ["#0e3d7e", "#257de0", "#9dc8f7", NEUTRAL, "#f5a3a3", "#ec4647", "#9b1c1d"],
)


def series_style(i: int) -> dict[str, Any]:
    """Colour and line style for the i-th series (0-based) on a shared plot."""
    return {
        "color": CATEGORICAL[i % MAX_COLORED],
        "linestyle": LINESTYLES[(i // MAX_COLORED) % len(LINESTYLES)],
    }


def norm_for(values: np.ndarray) -> tuple[Any, Normalize]:
    """Pick the colormap and normalization for a set of values.

    Signed data gets the diverging map centred on zero; unsigned data the
    sequential map.
    """
    v = np.asarray(values, dtype=float)
    lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
    if lo < 0 < hi:
        m = max(abs(lo), abs(hi))
        return DIVERGING, TwoSlopeNorm(vmin=-m, vcenter=0.0, vmax=m)
    if lo == hi:
        lo, hi = lo - 1.0, hi + 1.0
    return SEQUENTIAL, Normalize(vmin=lo, vmax=hi)


def style_axes(ax: Any, equal: bool = True, frame: bool = False) -> Any:
    """Recessive axes: no frame by default, light ticks, text in the text inks."""
    if getattr(ax, "name", "") == "3d":
        ax.set_facecolor(SURFACE)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((1, 1, 1, 0))
            axis.line.set_color(STRUCTURE)
            axis.label.set_color(TEXT_SECONDARY)
        ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)
        ax.grid(False)
        return ax
    ax.set_facecolor(SURFACE)
    for side, spine in ax.spines.items():
        spine.set_visible(frame and side in ("left", "bottom"))
        spine.set_color(STRUCTURE)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8, length=3, color=STRUCTURE)
    ax.xaxis.label.set_color(TEXT_SECONDARY)
    ax.yaxis.label.set_color(TEXT_SECONDARY)
    ax.title.set_color(TEXT_PRIMARY)
    ax.set_aspect("equal" if equal else "auto")
    return ax


def new_axes(projection: str | None = None, size: tuple[float, float] = (6.0, 4.5)) -> Any:
    """A figure with one styled axes."""
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=size, facecolor=SURFACE)
    ax = fig.add_subplot(111, projection=projection)
    return style_axes(ax, equal=projection is None)


def title(ax: Any, text: str, subtitle: str | None = None) -> None:
    """Left-aligned title with an optional secondary line."""
    ax.set_title(text, loc="left", color=TEXT_PRIMARY, fontsize=11, pad=14 if subtitle else 6)
    if subtitle:
        if getattr(ax, "name", "") == "3d":
            ax.text2D(0.0, 1.01, subtitle, transform=ax.transAxes, color=TEXT_SECONDARY, fontsize=8.5, va="bottom")
        else:
            ax.text(0.0, 1.01, subtitle, transform=ax.transAxes, color=TEXT_SECONDARY, fontsize=8.5, va="bottom")
