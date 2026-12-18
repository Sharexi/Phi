"""Primitive geometric domains: Interval (1D), Box2D (2D), and Disk (2D).

YOUR PLAYGROUND!
Implement each class below, one at a time, and run its matching test group:
    pytest -k TestInterval
    pytest -k TestBox2D
    pytest -k TestDisk

Tip: Use `ensure_points(points, self.dim)` from `phi.geometry.base` at the start
of `sdf()` so you always get a clean float64 array of shape `(N, self.dim)`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from phi.geometry.base import Domain, ensure_points


class Interval(Domain):
    """Challenge 1 (Warm-up): A 1D closed interval [a, b].

    What this class should do:
    1. `__init__(self, a: float, b: float)`:
       - Validate that `a < b` (raise `ValueError` if not).
       - Store `self.a = float(a)` and `self.b = float(b)`.
    2. `dim` property: return `1`.
    3. `bounds()`: return `((self.a, self.b),)`.
    4. `sdf(points)`:
       - Convert `points` via `pts = ensure_points(points, 1)` (shape `(N, 1)`).
       - Let `x = pts[:, 0]`, `mid = 0.5 * (self.a + self.b)`, `half = 0.5 * (self.b - self.a)`.
       - Exact 1D SDF is `np.abs(x - mid) - half`.
         (Check: at `x = mid`, sdf = `-half < 0`; at `a` or `b`, sdf = `0`; outside, `> 0`!)
    5. `boundary_names()`: return `("left", "right")`.
    6. `sample_interior(n, rng=None)`:
       - Sample `n` uniform floats in `(self.a, self.b)` and return shape `(n, 1)`.
    7. `sample_boundary(n, name=None, rng=None)`:
       - If `name == "left"`: return `n` copies of `[[self.a]]` (shape `(n, 1)`).
       - If `name == "right"`: return `n` copies of `[[self.b]]` (shape `(n, 1)`).
       - If `name is None`: randomly pick `self.a` or `self.b` with 50/50 probability (shape `(n, 1)`).
       - Any other `name`: raise `ValueError`.
    8. `to_ir_dict()`:
       - Return `{"type": "Interval", "dim": 1, "a": self.a, "b": self.b}`.
    """

    def __init__(self, a: float, b: float) -> None:
        raise NotImplementedError("Challenge 1: implement Interval.__init__")

    @property
    def dim(self) -> int:
        return 1

    def bounds(self) -> tuple[tuple[float, float], ...]:
        raise NotImplementedError("Challenge 1: implement Interval.bounds")

    def sdf(self, points: Any) -> np.ndarray:
        raise NotImplementedError("Challenge 1: implement Interval.sdf")

    def boundary_names(self) -> tuple[str, ...]:
        return ("left", "right")

    def sample_interior(
        self,
        n: int,
        rng: np.random.Generator | None = None,
        max_batches: int = 200,
    ) -> np.ndarray:
        raise NotImplementedError("Challenge 1: implement Interval.sample_interior")

    def sample_boundary(
        self,
        n: int,
        name: str | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        raise NotImplementedError("Challenge 1: implement Interval.sample_boundary")

    def to_ir_dict(self) -> dict[str, Any]:
        raise NotImplementedError("Challenge 1: implement Interval.to_ir_dict")


class Box2D(Domain):
    """Challenge 2: A 2D axis-aligned rectangle [x_min, x_max] x [y_min, y_max].

    What this class should do:
    1. `__init__(self, x_range: tuple[float, float], y_range: tuple[float, float])`:
       - Unpack `(x_min, x_max)` and `(y_min, y_max)`.
       - Validate `x_min < x_max` and `y_min < y_max` (raise `ValueError` otherwise).
       - Store `self.x_min`, `self.x_max`, `self.y_min`, `self.y_max` as floats.
    2. `dim` property: return `2`.
    3. `bounds()`: return `((self.x_min, self.x_max), (self.y_min, self.y_max))`.
    4. `sdf(points)`:
       - Exact Euclidean SDF of a centered box with half-extents `(hx, hy)`:
           1. Shift points to box center: `q = np.abs(pts - center) - half_extents`
           2. Outside distance (handles corners accurately!):
              `outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)`
           3. Inside distance (negative distance to nearest wall):
              `inside = np.minimum(np.maximum(q[:, 0], q[:, 1]), 0.0)`
           4. Return `outside + inside`!
       - Notice how elegant that formula is: outside corners get true diagonal
         Euclidean distance, while inside points get `-min(dist_to_wall)`.
    5. `boundary_names()`: return `("left", "right", "bottom", "top")`.
    6. `sample_interior(n, rng=None)`:
       - Sample `x ~ U(x_min, x_max)` and `y ~ U(y_min, y_max)` -> shape `(n, 2)`.
    7. `sample_boundary(n, name=None, rng=None)`:
       - `"left"`:   `x = x_min`, `y ~ U(y_min, y_max)`
       - `"right"`:  `x = x_max`, `y ~ U(y_min, y_max)`
       - `"bottom"`: `x ~ U(x_min, x_max)`, `y = y_min`
       - `"top"`:    `x ~ U(x_min, x_max)`, `y = y_max`
       - `None`: pick edges proportionally to their lengths (`width` for top/bottom,
         `height` for left/right) so sampling density is uniform around the perimeter!
       - Unknown `name`: raise `ValueError`.
    8. `to_ir_dict()`:
       - Return:
         `{"type": "Box2D", "dim": 2, "x_range": [self.x_min, self.x_max], "y_range": [self.y_min, self.y_max]}`
    """

    def __init__(
        self,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
    ) -> None:
        raise NotImplementedError("Challenge 2: implement Box2D.__init__")

    @property
    def dim(self) -> int:
        return 2

    def bounds(self) -> tuple[tuple[float, float], ...]:
        raise NotImplementedError("Challenge 2: implement Box2D.bounds")

    def sdf(self, points: Any) -> np.ndarray:
        raise NotImplementedError("Challenge 2: implement Box2D.sdf")

    def boundary_names(self) -> tuple[str, ...]:
        return ("left", "right", "bottom", "top")

    def sample_interior(
        self,
        n: int,
        rng: np.random.Generator | None = None,
        max_batches: int = 200,
    ) -> np.ndarray:
        raise NotImplementedError("Challenge 2: implement Box2D.sample_interior")

    def sample_boundary(
        self,
        n: int,
        name: str | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        raise NotImplementedError("Challenge 2: implement Box2D.sample_boundary")

    def to_ir_dict(self) -> dict[str, Any]:
        raise NotImplementedError("Challenge 2: implement Box2D.to_ir_dict")


class Disk(Domain):
    """Challenge 3: A 2D filled circle defined by `center=(cx, cy)` and `radius`.

    What this class should do:
    1. `__init__(self, center: tuple[float, float], radius: float)`:
       - Validate `radius > 0` (raise `ValueError` otherwise).
       - Validate `center` has length 2.
       - Store `self.center = np.asarray(center, dtype=np.float64)` and `self.radius = float(radius)`.
    2. `dim` property: return `2`.
    3. `bounds()`:
       - `((cx - r, cx + r), (cy - r, cy + r))`.
    4. `sdf(points)`:
       - `np.linalg.norm(pts - self.center, axis=1) - self.radius`.
    5. `boundary_names()`: return `("circle",)`.
    6. `sample_interior(n, rng=None)`:
       - Fun math trap! If you sample `r ~ Uniform(0, R)`, points bunch up near
         the center because area grows as `r^2`.
       - For **area-uniform** sampling inside a disk:
           `theta = rng.uniform(0.0, 2.0 * np.pi, size=n)`
           `r = self.radius * np.sqrt(rng.uniform(0.0, 1.0, size=n))`
           `x = cx + r * np.cos(theta)`, `y = cy + r * np.sin(theta)`
       - The test suite specifically checks that the point density is uniform!
    7. `sample_boundary(n, name=None, rng=None)`:
       - Allow `name is None` or `name == "circle"` (raise `ValueError` otherwise).
       - Sample `theta ~ U(0, 2*pi)` and place points at radius `self.radius`.
    8. `to_ir_dict()`:
       - Return:
         `{"type": "Disk", "dim": 2, "center": [float(cx), float(cy)], "radius": self.radius}`
    """

    def __init__(self, center: tuple[float, float], radius: float) -> None:
        raise NotImplementedError("Challenge 3: implement Disk.__init__")

    @property
    def dim(self) -> int:
        return 2

    def bounds(self) -> tuple[tuple[float, float], ...]:
        raise NotImplementedError("Challenge 3: implement Disk.bounds")

    def sdf(self, points: Any) -> np.ndarray:
        raise NotImplementedError("Challenge 3: implement Disk.sdf")

    def boundary_names(self) -> tuple[str, ...]:
        return ("circle",)

    def sample_interior(
        self,
        n: int,
        rng: np.random.Generator | None = None,
        max_batches: int = 200,
    ) -> np.ndarray:
        raise NotImplementedError("Challenge 3: implement Disk.sample_interior")

    def sample_boundary(
        self,
        n: int,
        name: str | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        raise NotImplementedError("Challenge 3: implement Disk.sample_boundary")

    def to_ir_dict(self) -> dict[str, Any]:
        raise NotImplementedError("Challenge 3: implement Disk.to_ir_dict")
