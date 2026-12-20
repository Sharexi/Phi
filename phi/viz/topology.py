"""Figures of meshes, chains, cochains and homology."""

from __future__ import annotations

from typing import Any

import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import Normalize

from phi.topology.chains import Chain, Cochain
from phi.topology.homology import Homology
from phi.topology.mesh import Mesh
from phi.topology.whitney import whitney_field
from phi.viz import style as S


def _axes(mesh: Mesh, ax: Any) -> Any:
    if ax is not None:
        return ax
    if mesh.ambient_dim == 3:
        ax = S.new_axes("3d", size=(6.0, 5.0))
        ax.computed_zorder = False  # draw in zorder, so highlighted chains stay on top
        ax.set_axis_off()
        return ax
    return S.new_axes()


def _points(mesh: Mesh, world: bool) -> np.ndarray:
    return mesh.world_vertices if world else mesh.vertices


def _edge_segments(mesh: Mesh, pts: np.ndarray) -> np.ndarray:
    return np.array([[pts[a], pts[b]] for a, b in mesh.complex.simplices(1)])


def _set_limits(ax: Any, pts: np.ndarray, pad: float = 0.05) -> None:
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    span = np.maximum(hi - lo, 1e-9)
    lo, hi = lo - pad * span, hi + pad * span
    if pts.shape[1] == 3:
        c, r = (lo + hi) / 2, (hi - lo).max() / 2
        ax.set_xlim(c[0] - r, c[0] + r)
        ax.set_ylim(c[1] - r, c[1] + r)
        ax.set_zlim(c[2] - r, c[2] + r)
        ax.set_box_aspect((1, 1, 1))
    else:
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])


def plot_mesh(
    mesh: Mesh,
    ax: Any = None,
    world: bool = True,
    faces: bool = True,
    edges: bool = True,
    vertices: bool = False,
    linewidth: float = 0.4,
) -> Any:
    """Draw a mesh: light faces, thin structural edges, optional vertices."""
    ax = _axes(mesh, ax)
    pts = _points(mesh, world)
    X = mesh.complex
    if mesh.ambient_dim == 3:
        from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

        if faces and X.dim >= 2:
            tris = [pts[list(t)] for t in X.simplices(2)]
            ax.add_collection3d(
                Poly3DCollection(tris, facecolor=S.FILL, edgecolor=S.STRUCTURE if edges else "none",
                                 linewidth=linewidth, alpha=0.35, zorder=1)
            )
        elif edges:
            ax.add_collection3d(Line3DCollection(_edge_segments(mesh, pts), colors=S.STRUCTURE, linewidths=linewidth))
    else:
        if faces and X.dim >= 2:
            ax.add_collection(PolyCollection([pts[list(t)] for t in X.simplices(2)], facecolor=S.FILL, edgecolor="none"))
        if edges and X.dim >= 1:
            ax.add_collection(LineCollection(_edge_segments(mesh, pts), colors=S.STRUCTURE, linewidths=linewidth))
    if vertices:
        ax.scatter(*pts.T, s=6, color=S.TEXT_SECONDARY, zorder=3)
    _set_limits(ax, pts)
    return ax


def plot_chain(
    mesh: Mesh,
    chain: Chain,
    ax: Any = None,
    index: int = 0,
    label: str | None = None,
    world: bool = True,
    arrows: bool = True,
    linewidth: float = 2.0,
) -> Any:
    """Draw a chain in the style of series `index`.

    1-chains are drawn edge by edge, with arrows showing the traversal
    direction (orientation times the sign of the coefficient).
    """
    ax = _axes(mesh, ax)
    pts = _points(mesh, world)
    st = S.series_style(index)
    simplices = mesh.complex.simplices(chain.k)
    nz = np.flatnonzero(np.abs(chain.coefficients) > 1e-12)
    if chain.k == 0:
        ax.scatter(*pts[[simplices[i][0] for i in nz]].T, s=40, color=st["color"], edgecolor=S.SURFACE,
                   linewidth=1.5, zorder=4, label=label)
    elif chain.k == 1:
        segs = []
        for i in nz:
            a, b = simplices[i]
            if chain.coefficients[i] < 0:
                a, b = b, a
            segs.append((pts[a], pts[b]))
        segs = np.array(segs)
        if mesh.ambient_dim == 3:
            from mpl_toolkits.mplot3d.art3d import Line3DCollection

            ax.add_collection3d(Line3DCollection(segs, colors=st["color"], linewidths=linewidth + 0.8,
                                                 linestyles=st["linestyle"], label=label, zorder=10))
        else:
            ax.add_collection(LineCollection(segs, colors=st["color"], linewidths=linewidth,
                                             linestyles=st["linestyle"], capstyle="round", label=label, zorder=3))
            if arrows and len(segs):
                step = max(1, len(segs) // 6)
                for p, q in segs[step // 2 :: step]:
                    m = 0.5 * (p + q)
                    ax.annotate("", xy=m + 0.2 * (q - p), xytext=m - 0.2 * (q - p),
                                arrowprops=dict(arrowstyle="-|>", color=st["color"], lw=0, mutation_scale=11),
                                zorder=4)
    elif chain.k == 2 and mesh.ambient_dim == 2:
        polys = [pts[list(simplices[i])] for i in nz]
        ax.add_collection(PolyCollection(polys, facecolor=st["color"], alpha=0.35, edgecolor="none", label=label))
    else:
        raise ValueError(f"Cannot draw a {chain.k}-chain in {mesh.ambient_dim}D.")
    return ax


def _spread(centroids: np.ndarray, count: int) -> np.ndarray:
    """Indices of about `count` points spread evenly over the plane (one per grid bin)."""
    lo, hi = centroids.min(axis=0), centroids.max(axis=0)
    span = np.maximum(hi - lo, 1e-12)
    aspect = span[0] / span[1]
    ny = max(1, int(round(np.sqrt(count / aspect))))
    nx = max(1, int(round(count / ny)))
    cells = np.floor((centroids - lo) / span * [nx - 1e-9, ny - 1e-9]).astype(int)
    keys = cells[:, 0] * (ny + 1) + cells[:, 1]
    centers = lo + (cells + 0.5) * span / [nx, ny]
    dist = np.linalg.norm(centroids - centers, axis=1)
    chosen = {}
    for i in np.argsort(dist):
        chosen.setdefault(int(keys[i]), i)
    return np.array(sorted(chosen.values()))


def plot_field(
    mesh: Mesh,
    cochain: Cochain,
    ax: Any = None,
    world: bool = True,
    colorbar: bool = True,
    label: str | None = None,
    arrows: int = 220,
) -> Any:
    """Draw a 1-cochain on a 2D triangle mesh as the vector field of its Whitney form.

    Colour shows the magnitude (sequential); arrows, spread evenly, show the direction.
    """
    if mesh.ambient_dim != 2 or mesh.complex.dim != 2:
        raise ValueError("plot_field draws 1-cochains on 2D triangle meshes.")
    ax = _axes(mesh, ax)
    pts = _points(mesh, world)
    centroids, vectors = whitney_field(mesh, cochain, world=world)
    magnitude = np.linalg.norm(vectors, axis=1)
    norm = Normalize(vmin=0.0, vmax=float(magnitude.max()) or 1.0)
    tris = np.array(mesh.complex.simplices(2))
    mappable = ax.tripcolor(pts[:, 0], pts[:, 1], tris, facecolors=magnitude, cmap=S.SEQUENTIAL, norm=norm,
                            edgecolors="none")
    pick = _spread(centroids, arrows)
    u = vectors[pick] / np.maximum(magnitude[pick, None], 1e-15)
    ax.quiver(centroids[pick, 0], centroids[pick, 1], u[:, 0], u[:, 1], color=S.TEXT_PRIMARY, alpha=0.75,
              angles="xy", pivot="mid", scale=None, width=0.0028, headwidth=3.6, headlength=4.2, zorder=3)
    _set_limits(ax, pts)
    if colorbar:
        _colorbar(ax, mappable, label or "|ω♯|")
    return ax


def _colorbar(ax: Any, mappable: Any, label: str | None) -> None:
    cb = ax.figure.colorbar(mappable, ax=ax, shrink=0.75, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=S.TEXT_SECONDARY, labelsize=8, length=0)
    if label:
        cb.set_label(label, color=S.TEXT_SECONDARY, fontsize=9)


def plot_cochain(
    mesh: Mesh,
    cochain: Cochain,
    ax: Any = None,
    world: bool = True,
    colorbar: bool = True,
    label: str | None = None,
    linewidth: float = 2.2,
    as_field: bool = True,
) -> Any:
    """Draw a cochain: on vertices (k=0), as a field or on edges (k=1), on faces (k=2).

    A 1-cochain on a 2D triangle mesh is drawn as the vector field of its
    Whitney form (`as_field=True`); edge colours depend on each edge's
    orientation and are harder to read. Signed values use the diverging map
    centred on zero; unsigned values the sequential map.
    """
    if cochain.k == 1 and as_field and mesh.ambient_dim == 2 and mesh.complex.dim == 2:
        return plot_field(mesh, cochain, ax, world=world, colorbar=colorbar, label=label)
    ax = _axes(mesh, ax)
    pts = _points(mesh, world)
    X = mesh.complex
    cmap, norm = S.norm_for(cochain.values)
    mappable = None
    if mesh.ambient_dim == 2:
        if cochain.k == 0:
            tris = np.array(X.simplices(2)) if X.dim >= 2 else None
            if tris is not None:
                mappable = ax.tripcolor(pts[:, 0], pts[:, 1], tris, cochain.values, cmap=cmap, norm=norm,
                                        shading="gouraud")
            else:
                mappable = ax.scatter(*pts.T, c=cochain.values, cmap=cmap, norm=norm, s=18, zorder=3)
        elif cochain.k == 1:
            plot_mesh(mesh, ax, world=world, edges=False)
            lc = LineCollection(_edge_segments(mesh, pts), cmap=cmap, norm=norm, linewidths=linewidth,
                                capstyle="round")
            lc.set_array(cochain.values)
            mappable = ax.add_collection(lc)
        elif cochain.k == 2:
            tris = np.array(X.simplices(2))
            mappable = ax.tripcolor(pts[:, 0], pts[:, 1], tris, facecolors=cochain.values, cmap=cmap, norm=norm,
                                    edgecolors="none")
    else:
        from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

        if cochain.k == 2:
            pc = Poly3DCollection([pts[list(t)] for t in X.simplices(2)], cmap=cmap, norm=norm, edgecolor="none")
            pc.set_array(cochain.values)
            mappable = ax.add_collection3d(pc)
        elif cochain.k == 1:
            plot_mesh(mesh, ax, world=world, edges=False)
            lc = Line3DCollection(_edge_segments(mesh, pts), cmap=cmap, norm=norm, linewidths=linewidth)
            lc.set_array(cochain.values)
            mappable = ax.add_collection3d(lc)
        else:
            mappable = ax.scatter(*pts.T, c=cochain.values, cmap=cmap, norm=norm, s=10)
    _set_limits(ax, pts)
    if colorbar and mappable is not None:
        _colorbar(ax, mappable, label)
    return ax


def plot_homology(
    mesh: Mesh,
    H: Homology | Any,
    ax: Any = None,
    world: bool = True,
    notes: Any = None,
    heading: str = "Homology",
    subtitle: str | None = None,
) -> Any:
    """The mesh with its H₁ generators, each in its own series style, with direct labels.

    Args:
        H: A `Homology`, or anything with `betti` and `h1` (e.g. gauge-invariant content's cycles).
        notes: Optional text per generator, appended to its label (e.g. a holonomy).
        heading: Figure title.
        subtitle: Replaces the default subtitle (the Betti numbers).
    """
    ax = _axes(mesh, ax)
    plot_mesh(mesh, ax, world=world)
    pts = _points(mesh, world)
    edges = mesh.complex.simplices(1)
    for i, z in enumerate(H.h1):
        name = f"z{_sub(i + 1)}"
        if notes is not None:
            name = f"{name}: {notes[i]}"
        plot_chain(mesh, z, ax, index=i, label=name, world=world, arrows=mesh.ambient_dim == 2)
        nz = np.flatnonzero(np.abs(z.coefficients) > 1e-12)
        a, b = edges[nz[len(nz) // 3]]
        anchor = 0.5 * (pts[a] + pts[b])
        if mesh.ambient_dim == 2:
            ax.annotate(name, anchor, xytext=(6, 6), textcoords="offset points", color=S.TEXT_PRIMARY, fontsize=10,
                        bbox=dict(boxstyle="round,pad=0.2", fc=S.SURFACE, ec="none", alpha=0.85), zorder=5)
        else:
            ax.text(*anchor, f"  {name}", color=S.TEXT_PRIMARY, fontsize=11, zorder=11)
    betti = ", ".join(str(b) for b in H.betti)
    S.title(ax, heading, subtitle or f"Betti numbers ({betti})  ·  {len(H.h1)} generator(s) of H₁")
    if len(H.h1) >= 2 and notes is None:
        leg = ax.legend(loc="upper right", frameon=False, fontsize=9, labelcolor=S.TEXT_PRIMARY)
        leg.set_zorder(6)
    return ax


def _sub(n: int) -> str:
    return str(n).translate(str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉"))
