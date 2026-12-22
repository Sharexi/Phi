"""Figures of domains, trajectories and conserved quantities."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from phi.geometry.base import Domain
from phi.particle.symmetry import ConservedQuantity
from phi.particle.trajectory import Trajectory
from phi.viz import style as S


def plot_domain(domain: Domain, ax: Any = None, resolution: int = 300) -> Any:
    """A 2D domain from its signed distance function: neutral interior, boundary line."""
    if domain.dim != 2:
        raise ValueError("plot_domain draws 2D domains.")
    ax = ax if ax is not None else S.new_axes()
    (x0, x1), (y0, y1) = domain.bounds()
    px, py = 0.08 * (x1 - x0), 0.08 * (y1 - y0)
    xs = np.linspace(x0 - px, x1 + px, resolution)
    ys = np.linspace(y0 - py, y1 + py, int(resolution * (y1 - y0 + 2 * py) / (x1 - x0 + 2 * px)) + 2)
    X, Y = np.meshgrid(xs, ys)
    D = domain.sdf(np.column_stack([X.ravel(), Y.ravel()])).reshape(X.shape)
    ax.contourf(X, Y, D, levels=[D.min() - 1, 0], colors=[S.FILL])
    ax.contour(X, Y, D, levels=[0], colors=[S.TEXT_SECONDARY], linewidths=1.2)
    ax.set_xlim(xs[0], xs[-1])
    ax.set_ylim(ys[0], ys[-1])
    return ax


def plot_trajectory(traj: Trajectory, ax: Any = None, label: str | None = None, index: int = 0) -> Any:
    """The path of a trajectory, with its start and end marked."""
    d = traj.q.shape[1]
    if d == 1:
        ax = ax if ax is not None else S.new_axes(size=(6.5, 3.5))
        S.style_axes(ax, equal=False, frame=True)
        ax.plot(traj.t, traj.q[:, 0], lw=2, label=label, **S.series_style(index))
        ax.set_xlabel("t  [s]")
        ax.set_ylabel("x  [m]")
        return ax
    projection = "3d" if d == 3 else None
    ax = ax if ax is not None else S.new_axes(projection)
    st = S.series_style(index)
    ax.plot(*traj.q.T, lw=2, label=label, **st)
    start, end = traj.q[0], traj.q[-1]
    ax.scatter(*start, s=36, facecolor=S.SURFACE, edgecolor=st["color"], linewidth=2, zorder=5)
    ax.scatter(*end, s=36, color=st["color"], edgecolor=S.SURFACE, linewidth=1.5, zorder=5)
    if d == 2:
        ax.annotate("start", start, xytext=(6, -10), textcoords="offset points", color=S.TEXT_SECONDARY, fontsize=8)
        ax.annotate("end", end, xytext=(6, 4), textcoords="offset points", color=S.TEXT_SECONDARY, fontsize=8)
        ax.set_xlabel("x  [m]")
        ax.set_ylabel("y  [m]")
    else:
        ax.set_xlabel("x  [m]")
        ax.set_ylabel("y  [m]")
        ax.set_zlabel("z  [m]")
    return ax


def plot_balance(
    traj: Trajectory,
    quantity: Any,
    rate: Any,
    quantity_label: str,
    rate_label: str,
    unit: str = "",
    ax: Any = None,
) -> Any:
    """Check a balance law along a trajectory: Q(t) − Q(0) against ∫₀ᵗ rate dt.

    For example angular momentum against the integrated torque, or kinetic
    energy against the integrated power. Both curves share one axis and unit.
    """
    ax = ax if ax is not None else S.new_axes(size=(6.5, 3.8))
    S.style_axes(ax, equal=False, frame=True)
    Qv = traj.evaluate(quantity)
    R = traj.evaluate(rate)
    integral = np.concatenate([[0.0], np.cumsum(0.5 * (R[1:] + R[:-1]) * np.diff(traj.t))])
    ax.axhline(0, color=S.STRUCTURE, lw=0.8)
    ax.plot(traj.t, Qv - Qv[0], lw=2.2, label=f"{quantity_label}(t) − {quantity_label}(0)", **S.series_style(0))
    second = S.series_style(1)
    second["linestyle"] = "--"
    ax.plot(traj.t, integral, lw=1.8, label=f"∫ {rate_label} dt", **second)
    ax.set_xlabel("t  [s]")
    if unit:
        ax.set_ylabel(f"[{unit}]")
    ax.legend(frameon=False, fontsize=9, labelcolor=S.TEXT_PRIMARY, loc="best")
    gap = float(np.max(np.abs(Qv - Qv[0] - integral)))
    curve = Qv - Qv[0]
    falling = curve[-1] < curve[0]
    ax.text(0.99, 0.96 if falling else 0.04, f"max mismatch {gap:.1e} {unit}".rstrip(), transform=ax.transAxes,
            ha="right", va="top" if falling else "bottom", color=S.TEXT_SECONDARY, fontsize=8)
    return ax


def plot_conserved(traj: Trajectory, quantities: Sequence[ConservedQuantity], max_panels: int = 6) -> Any:
    """Small multiples: the drift of each conserved quantity along a trajectory.

    Each quantity gets its own panel and its own scale (they have different
    units), plotted as the deviation from its initial value.
    """
    import matplotlib.pyplot as plt

    qs = list(quantities)[:max_panels]
    if not qs:
        raise ValueError("No conserved quantities to plot.")
    cols = min(3, len(qs))
    rows = int(np.ceil(len(qs) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 2.4 * rows), squeeze=False, facecolor=S.SURFACE)
    for ax, c in zip(axes.flat, qs):
        values = traj.evaluate(c.expression)
        S.style_axes(ax, equal=False, frame=True)
        ax.axhline(0, color=S.STRUCTURE, lw=0.8)
        ax.plot(traj.t, values - values[0], color=S.CATEGORICAL[0], lw=1.6)
        ax.set_title(c.name if len(c.name) < 40 else c.name[:37] + "…", loc="left", fontsize=9, color=S.TEXT_PRIMARY)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
        ax.yaxis.get_offset_text().set_color(S.TEXT_SECONDARY)
        ax.yaxis.get_offset_text().set_fontsize(7)
    for ax in list(axes.flat)[len(qs) :]:
        ax.set_visible(False)
    fig.supxlabel("t  [s]", color=S.TEXT_SECONDARY, fontsize=9)
    fig.supylabel("change from initial value", color=S.TEXT_SECONDARY, fontsize=9)
    fig.tight_layout()
    return fig


def plot_system(traj: Trajectory, species: Sequence[Sequence[int]], labels: Sequence[str] | None = None,
                ax: Any = None) -> Any:
    """Paths of every particle in a 2D system, one colour per species.

    Identical particles share a colour on purpose: their labels are descriptors,
    so the picture should not tell them apart any more than the physics does.
    """
    d = traj.theory.sig.dim
    if d != 2:
        raise ValueError("plot_system draws 2D systems.")
    ax = ax if ax is not None else S.new_axes(size=(6.0, 5.0))
    for s, group in enumerate(species):
        color = S.CATEGORICAL[s % S.MAX_COLORED]
        for k, i in enumerate(group):
            q, _ = traj.particle(i)
            label = (labels[s] if labels else f"species {s + 1}") if k == 0 else None
            ax.plot(q[:, 0], q[:, 1], lw=1.6, color=color, label=label, alpha=0.9)
            ax.scatter(*q[0], s=36, facecolor=S.SURFACE, edgecolor=color, linewidth=2, zorder=5)
            ax.scatter(*q[-1], s=36, color=color, edgecolor=S.SURFACE, linewidth=1.5, zorder=5)
    ax.set_xlabel("x  [m]")
    ax.set_ylabel("y  [m]")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8.5, labelcolor=S.TEXT_PRIMARY)
    return ax
