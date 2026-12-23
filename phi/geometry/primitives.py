"""Primitive geometric domains: Interval (1D), Box2D (2D) and Disk (2D).

Each primitive provides an exact signed distance function, exact (rejection-free)
interior and boundary sampling, named boundary segments, and a JSON-safe IR form.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from phi.geometry.base import Domain, ensure_points


def _check_n(n: int) -> None:
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}.")


class Interval(Domain):
    """A closed interval [a, b] in 1D. Boundary segments: "left", "right"."""

    def __init__(self, a: float, b: float) -> None:
        if a >= b:
            raise ValueError(f"An interval needs a < b, got [{a}, {b}].")
        self.a = float(a)
        self.b = float(b)

    @property
    def dim(self) -> int:
        return 1

    def bounds(self) -> tuple[tuple[float, float], ...]:
        return ((self.a, self.b),)

    def sdf(self, points: Any) -> np.ndarray:
        """|x − mid| − half-length."""
        x = ensure_points(points, dim=1)[:, 0]
        mid = 0.5 * (self.a + self.b)
        half = 0.5 * (self.b - self.a)
        return np.abs(x - mid) - half

    def faces(self, point: np.ndarray, tol: float) -> list[np.ndarray]:
        x = float(point[0])
        return [np.array([out]) for wall, out in ((self.a, -1.0), (self.b, 1.0)) if abs(x - wall) <= tol]

    def boundary_names(self) -> tuple[str, ...]:
        return ("left", "right")

    def sample_interior(
        self,
        n: int,
        rng: np.random.Generator | None = None,
        max_batches: int = 200,
    ) -> np.ndarray:
        _check_n(n)
        rng = rng or np.random.default_rng()
        return rng.uniform(self.a, self.b, size=(n, 1))

    def sample_boundary(
        self,
        n: int,
        name: str | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        _check_n(n)
        if name == "left":
            return np.full((n, 1), self.a, dtype=np.float64)
        if name == "right":
            return np.full((n, 1), self.b, dtype=np.float64)
        if name is None:
            rng = rng or np.random.default_rng()
            return rng.choice([self.a, self.b], size=(n, 1))
        raise ValueError(f"Unknown boundary {name!r}; expected one of {self.boundary_names()}.")

    def to_ir_dict(self) -> dict[str, Any]:
        return {"type": "Interval", "dim": 1, "a": self.a, "b": self.b}


class Box2D(Domain):
    """An axis-aligned rectangle [x_min, x_max] × [y_min, y_max].

    Boundary segments: "left", "right", "bottom", "top".
    """

    def __init__(self, x_range: tuple[float, float], y_range: tuple[float, float]) -> None:
        (x_min, x_max), (y_min, y_max) = x_range, y_range
        if x_min >= x_max or y_min >= y_max:
            raise ValueError(f"A box needs min < max on both axes, got {x_range}, {y_range}.")
        self.x_min, self.x_max = float(x_min), float(x_max)
        self.y_min, self.y_max = float(y_min), float(y_max)

    @property
    def dim(self) -> int:
        return 2

    def bounds(self) -> tuple[tuple[float, float], ...]:
        return ((self.x_min, self.x_max), (self.y_min, self.y_max))

    def sdf(self, points: Any) -> np.ndarray:
        """Exact Euclidean SDF: true distance outside (corners included), −distance to the nearest wall inside."""
        pts = ensure_points(points, dim=2)
        center = np.array([self.x_min + self.x_max, self.y_min + self.y_max]) / 2.0
        half = np.array([self.x_max - self.x_min, self.y_max - self.y_min]) / 2.0
        q = np.abs(pts - center) - half
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
        inside = np.minimum(np.maximum(q[:, 0], q[:, 1]), 0.0)
        return outside + inside

    def faces(self, point: np.ndarray, tol: float) -> list[np.ndarray]:
        x, y = (float(c) for c in point)
        beside, above = self.y_min - tol <= y <= self.y_max + tol, self.x_min - tol <= x <= self.x_max + tol
        found = [(abs(x - self.x_min) <= tol and beside, (-1.0, 0.0)), (abs(x - self.x_max) <= tol and beside, (1.0, 0.0)),
                 (abs(y - self.y_min) <= tol and above, (0.0, -1.0)), (abs(y - self.y_max) <= tol and above, (0.0, 1.0))]
        return [np.array(n) for near, n in found if near]

    def boundary_names(self) -> tuple[str, ...]:
        return ("left", "right", "bottom", "top")

    def sample_interior(
        self,
        n: int,
        rng: np.random.Generator | None = None,
        max_batches: int = 200,
    ) -> np.ndarray:
        _check_n(n)
        rng = rng or np.random.default_rng()
        x = rng.uniform(self.x_min, self.x_max, size=n)
        y = rng.uniform(self.y_min, self.y_max, size=n)
        return np.column_stack([x, y])

    def _edge(self, name: str, n: int, rng: np.random.Generator) -> np.ndarray:
        if name in ("left", "right"):
            x = np.full(n, self.x_min if name == "left" else self.x_max)
            y = rng.uniform(self.y_min, self.y_max, size=n)
        elif name in ("bottom", "top"):
            x = rng.uniform(self.x_min, self.x_max, size=n)
            y = np.full(n, self.y_min if name == "bottom" else self.y_max)
        else:
            raise ValueError(f"Unknown boundary {name!r}; expected one of {self.boundary_names()}.")
        return np.column_stack([x, y])

    def sample_boundary(
        self,
        n: int,
        name: str | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Sample a named edge, or the whole perimeter with density uniform in arc length."""
        _check_n(n)
        rng = rng or np.random.default_rng()
        if name is not None:
            return self._edge(name, n, rng)
        width, height = self.x_max - self.x_min, self.y_max - self.y_min
        lengths = np.array([height, height, width, width])
        choice = rng.choice(4, size=n, p=lengths / lengths.sum())
        out = np.empty((n, 2))
        for i, edge in enumerate(self.boundary_names()):
            mask = choice == i
            out[mask] = self._edge(edge, int(mask.sum()), rng)
        return out

    def to_ir_dict(self) -> dict[str, Any]:
        return {
            "type": "Box2D",
            "dim": 2,
            "x_range": [self.x_min, self.x_max],
            "y_range": [self.y_min, self.y_max],
        }


class Disk(Domain):
    """A filled circle of given center and radius. Boundary segment: "circle"."""

    def __init__(self, center: tuple[float, float], radius: float) -> None:
        c = np.asarray(center, dtype=np.float64)
        if c.shape != (2,):
            raise ValueError(f"center must have 2 components, got shape {c.shape}.")
        if radius <= 0:
            raise ValueError(f"radius must be positive, got {radius}.")
        self.center = c
        self.radius = float(radius)

    @property
    def dim(self) -> int:
        return 2

    def bounds(self) -> tuple[tuple[float, float], ...]:
        cx, cy = (float(v) for v in self.center)
        r = self.radius
        return ((cx - r, cx + r), (cy - r, cy + r))

    def sdf(self, points: Any) -> np.ndarray:
        pts = ensure_points(points, dim=2)
        return np.linalg.norm(pts - self.center, axis=1) - self.radius

    def faces(self, point: np.ndarray, tol: float) -> list[np.ndarray]:
        r = np.asarray(point, dtype=float) - self.center
        size = float(np.linalg.norm(r))
        return [r / size] if size > 0 and abs(size - self.radius) <= tol else []

    def boundary_names(self) -> tuple[str, ...]:
        return ("circle",)

    def sample_interior(
        self,
        n: int,
        rng: np.random.Generator | None = None,
        max_batches: int = 200,
    ) -> np.ndarray:
        """Area-uniform sampling: r = R √u, so density does not bunch at the center."""
        _check_n(n)
        rng = rng or np.random.default_rng()
        theta = rng.uniform(0.0, 2.0 * np.pi, size=n)
        r = self.radius * np.sqrt(rng.uniform(0.0, 1.0, size=n))
        return self.center + np.column_stack([r * np.cos(theta), r * np.sin(theta)])

    def sample_boundary(
        self,
        n: int,
        name: str | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        _check_n(n)
        if name not in (None, "circle"):
            raise ValueError(f"Unknown boundary {name!r}; expected one of {self.boundary_names()}.")
        rng = rng or np.random.default_rng()
        theta = rng.uniform(0.0, 2.0 * np.pi, size=n)
        return self.center + self.radius * np.column_stack([np.cos(theta), np.sin(theta)])

    def to_ir_dict(self) -> dict[str, Any]:
        return {
            "type": "Disk",
            "dim": 2,
            "center": [float(self.center[0]), float(self.center[1])],
            "radius": self.radius,
        }
