"""Constructive Solid Geometry (CSG) boolean combinations of Domains.

YOUR PLAYGROUND (Challenge 4 & Bonus)!
Because `Domain` defines `__sub__`, `__or__`, and `__and__`, once you implement
these classes you can build complex physics geometries like:

    channel = Box2D((0, 4), (0, 1)) - Disk((1.0, 0.5), radius=0.15)

And `sample_interior()` works AUTOMATICALLY via `Domain`'s rejection sampler!

Run tests with:
    pytest -k TestCSGDifference
    pytest -k TestCSGUnionIntersection
"""

from __future__ import annotations

from typing import Any

import numpy as np

from phi.geometry.base import Domain, ensure_points


class Difference(Domain):
    """Challenge 4: Subtract `right` from `left` (`left - right`).

    Example: `Box2D((0, 4), (0, 1)) - Disk((1.0, 0.5), 0.15)` creates a 2D
    channel with a circular obstacle carved out of it.

    What this class should do:
    1. `__init__(self, left: Domain, right: Domain)`:
       - Validate `left.dim == right.dim` (raise `ValueError` if mismatched).
       - Store `self.left = left` and `self.right = right`.
    2. `dim` property: return `self.left.dim`.
    3. `bounds()`:
       - Subtracting `right` can only shrink `left`, so `self.left.bounds()`
         is always a valid bounding box!
    4. `sdf(points)`:
       - In SDF geometry, carving `right` out of `left` is literally one line:
         `np.maximum(self.left.sdf(pts), -self.right.sdf(pts))`
       - Check why: a point is inside `left - right` iff `left.sdf < 0` AND
         `right.sdf > 0` (i.e. `-right.sdf < 0`), so `max(...) < 0`!
    5. `boundary_names()`:
       - Namespace the children's boundaries so names never collide:
         `tuple(f"left:{n}" for n in self.left.boundary_names()) + tuple(f"right:{n}" for n in self.right.boundary_names())`
       - E.g. for `Box2D - Disk`:
         `("left:left", "left:right", "left:bottom", "left:top", "right:circle")`.
    6. `sample_boundary(n, name=None, rng=None)`:
       - Subtle, cool geometry insight:
         * Points on `left`'s boundary are ONLY true boundary points of
           `left - right` if they lie OUTSIDE `right` (`self.right.sdf(p) >= -tol`).
         * Points on `right`'s boundary are ONLY true boundary points of
           `left - right` if they lie INSIDE `left` (`self.left.sdf(p) <= tol`).
       - If `name` starts with `"left:"`: sample from `self.left.sample_boundary(..., name=subname)`
         and keep points with `self.right.sdf(pts) >= -1e-9` until you have `n` points.
       - If `name` starts with `"right:"`: sample from `self.right.sample_boundary(..., name=subname)`
         and keep points with `self.left.sdf(pts) <= 1e-9` until you have `n` points.
       - If `name is None`: sample from both (e.g., half from filtered left boundary,
         half from filtered right boundary, or random mix) until you have `n` points.
       - Unknown `name`: raise `ValueError`.
    7. `to_ir_dict()`:
       - Return:
         `{"type": "Difference", "dim": self.dim, "left": self.left.to_ir_dict(), "right": self.right.to_ir_dict()}`
    """

    def __init__(self, left: Domain, right: Domain) -> None:
        raise NotImplementedError("Challenge 4: implement Difference.__init__")

    @property
    def dim(self) -> int:
        raise NotImplementedError("Challenge 4: implement Difference.dim")

    def bounds(self) -> tuple[tuple[float, float], ...]:
        raise NotImplementedError("Challenge 4: implement Difference.bounds")

    def sdf(self, points: Any) -> np.ndarray:
        raise NotImplementedError("Challenge 4: implement Difference.sdf")

    def boundary_names(self) -> tuple[str, ...]:
        raise NotImplementedError("Challenge 4: implement Difference.boundary_names")

    def sample_boundary(
        self,
        n: int,
        name: str | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        raise NotImplementedError("Challenge 4: implement Difference.sample_boundary")

    def to_ir_dict(self) -> dict[str, Any]:
        raise NotImplementedError("Challenge 4: implement Difference.to_ir_dict")


class Union(Domain):
    """Bonus Challenge 5a: Union of two domains (`left | right`).

    Hints:
    - `bounds()`: axis-wise `(min(l_min, r_min), max(l_max, r_max))`.
    - `sdf(points)`: `np.minimum(self.left.sdf(pts), self.right.sdf(pts))`.
    - Filtered boundary condition:
        * left boundary points kept when `right.sdf(p) >= -1e-9` (not buried inside right)
        * right boundary points kept when `left.sdf(p) >= -1e-9` (not buried inside left)
    - `to_ir_dict()`: `{"type": "Union", "dim": self.dim, "left": ..., "right": ...}`.
    """

    def __init__(self, left: Domain, right: Domain) -> None:
        raise NotImplementedError("Bonus Challenge: implement Union.__init__")

    @property
    def dim(self) -> int:
        raise NotImplementedError("Bonus Challenge: implement Union.dim")

    def bounds(self) -> tuple[tuple[float, float], ...]:
        raise NotImplementedError("Bonus Challenge: implement Union.bounds")

    def sdf(self, points: Any) -> np.ndarray:
        raise NotImplementedError("Bonus Challenge: implement Union.sdf")

    def boundary_names(self) -> tuple[str, ...]:
        raise NotImplementedError("Bonus Challenge: implement Union.boundary_names")

    def sample_boundary(
        self,
        n: int,
        name: str | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        raise NotImplementedError("Bonus Challenge: implement Union.sample_boundary")

    def to_ir_dict(self) -> dict[str, Any]:
        raise NotImplementedError("Bonus Challenge: implement Union.to_ir_dict")


class Intersection(Domain):
    """Bonus Challenge 5b: Intersection of two domains (`left & right`).

    Hints:
    - `bounds()`: axis-wise `(max(l_min, r_min), min(l_max, r_max))`.
    - `sdf(points)`: `np.maximum(self.left.sdf(pts), self.right.sdf(pts))`.
    - Filtered boundary condition:
        * left boundary points kept when `right.sdf(p) <= 1e-9` (inside right)
        * right boundary points kept when `left.sdf(p) <= 1e-9` (inside left)
    - `to_ir_dict()`: `{"type": "Intersection", "dim": self.dim, "left": ..., "right": ...}`.
    """

    def __init__(self, left: Domain, right: Domain) -> None:
        raise NotImplementedError("Bonus Challenge: implement Intersection.__init__")

    @property
    def dim(self) -> int:
        raise NotImplementedError("Bonus Challenge: implement Intersection.dim")

    def bounds(self) -> tuple[tuple[float, float], ...]:
        raise NotImplementedError("Bonus Challenge: implement Intersection.bounds")

    def sdf(self, points: Any) -> np.ndarray:
        raise NotImplementedError("Bonus Challenge: implement Intersection.sdf")

    def boundary_names(self) -> tuple[str, ...]:
        raise NotImplementedError("Bonus Challenge: implement Intersection.boundary_names")

    def sample_boundary(
        self,
        n: int,
        name: str | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        raise NotImplementedError("Bonus Challenge: implement Intersection.sample_boundary")

    def to_ir_dict(self) -> dict[str, Any]:
        raise NotImplementedError("Bonus Challenge: implement Intersection.to_ir_dict")
