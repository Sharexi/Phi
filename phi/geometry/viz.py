"""Lightweight terminal visualization helpers for 2D domains."""

from __future__ import annotations

import numpy as np

from phi.geometry.base import Domain


def render_ascii(domain: Domain, width: int = 60, height: int = 24) -> str:
    """Render a 2D Domain as ASCII art using its Signed Distance Function.

    Legend:
        `#` : boundary (|sdf| near 0)
        `.` : interior (sdf < 0)
        ` ` : exterior (sdf > 0)
    """
    if domain.dim != 2:
        raise ValueError(f"render_ascii only supports 2D domains, got dim={domain.dim}.")

    (x_min, x_max), (y_min, y_max) = domain.bounds()
    pad_x = 0.08 * (x_max - x_min)
    pad_y = 0.08 * (y_max - y_min)

    xs = np.linspace(x_min - pad_x, x_max + pad_x, width)
    ys = np.linspace(y_max + pad_y, y_min - pad_y, height)  # top-to-bottom

    dx = (x_max - x_min + 2 * pad_x) / max(width - 1, 1)
    dy = (y_max - y_min + 2 * pad_y) / max(height - 1, 1)
    edge_tol = 0.55 * max(dx, dy)

    grid_x, grid_y = np.meshgrid(xs, ys)
    pts = np.stack([grid_x.ravel(), grid_y.ravel()], axis=-1)
    vals = domain.sdf(pts).reshape(height, width)

    rows: list[str] = []
    for row in vals:
        chars = []
        for d in row:
            if abs(d) <= edge_tol:
                chars.append("#")
            elif d < 0:
                chars.append(".")
            else:
                chars.append(" ")
        rows.append("".join(chars))
    return "\n".join(rows)
