"""Constructive solid geometry: boolean combinations of domains.

    channel = Box2D((0, 4), (0, 1)) - Disk((1.0, 0.5), radius=0.15)

In SDF form every operation is one line:

    union:        min(sdf_A, sdf_B)
    intersection: max(sdf_A, sdf_B)
    difference:   max(sdf_A, −sdf_B)

These are exact on the zero level set (the boundary), which is what containment
and boundary sampling rely on; away from the boundary they are bounds on the
true distance.

Boundary segments of the children are namespaced as "left:<name>" and
"right:<name>". A child's boundary point is kept only where it is still a
boundary point of the combination.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from phi.geometry.base import Domain, ensure_points

_TOL = 1e-9


class _BinaryCSG(Domain):
    """Shared machinery for binary CSG operations."""

    _type: str = ""

    def __init__(self, left: Domain, right: Domain) -> None:
        if left.dim != right.dim:
            raise ValueError(
                f"Cannot combine a {left.dim}D domain with a {right.dim}D domain."
            )
        self.left = left
        self.right = right

    @property
    def dim(self) -> int:
        return self.left.dim

    def boundary_names(self) -> tuple[str, ...]:
        return tuple(f"left:{n}" for n in self.left.boundary_names()) + tuple(
            f"right:{n}" for n in self.right.boundary_names()
        )

    #: Whether `right` enters with its inside and outside exchanged, and how the two distances combine.
    _flipped = False
    _combine = max

    def _near(self, point: np.ndarray, tol: float) -> tuple[bool, bool]:
        at = np.asarray(point, dtype=float).reshape(1, -1)
        return abs(float(self.left.sdf(at)[0])) <= tol, abs(float(self.right.sdf(at)[0])) <= tol

    def faces(self, point: np.ndarray, tol: float) -> list[np.ndarray]:
        left, right = self._near(point, tol)
        out = self.left.faces(point, tol) if left else []
        return out + [-n if self._flipped else n for n in (self.right.faces(point, tol) if right else [])]

    def leaving(self, point: np.ndarray, velocity: np.ndarray, tol: float) -> float:
        left, right = self._near(point, tol)
        rates = [self.left.leaving(point, velocity, tol)] if left else []
        if right:
            rate = self.right.leaving(point, velocity, tol)
            rates.append(-rate if self._flipped else rate)
        return type(self)._combine(rates) if rates else -np.inf

    def _keep_left(self, pts: np.ndarray) -> np.ndarray:
        """Mask of left-boundary points that survive in the combination."""
        raise NotImplementedError

    def _keep_right(self, pts: np.ndarray) -> np.ndarray:
        """Mask of right-boundary points that survive in the combination."""
        raise NotImplementedError

    def _filtered(
        self,
        child: Domain,
        keep: Any,
        n: int,
        name: str | None,
        rng: np.random.Generator,
        max_batches: int = 200,
    ) -> np.ndarray:
        collected: list[np.ndarray] = []
        total = 0
        batch = max(2 * n, 64)
        for _ in range(max_batches):
            pts = child.sample_boundary(batch, name=name, rng=rng)
            pts = pts[keep(pts)]
            if len(pts):
                collected.append(pts)
                total += len(pts)
                if total >= n:
                    return np.vstack(collected)[:n]
        raise RuntimeError(
            f"Could not collect {n} boundary points on {name or 'the boundary'}; "
            "it may be fully removed by the combination."
        )

    def sample_boundary(
        self,
        n: int,
        name: str | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        if n < 0:
            raise ValueError(f"n must be >= 0, got {n}.")
        rng = rng or np.random.default_rng()
        if n == 0:
            return np.empty((0, self.dim))
        if name is None:
            n_left = n // 2
            parts = []
            if n_left:
                parts.append(self._filtered(self.left, self._keep_left, n_left, None, rng))
            parts.append(self._filtered(self.right, self._keep_right, n - n_left, None, rng))
            return np.vstack(parts)
        side, _, sub = name.partition(":")
        if side == "left" and sub in self.left.boundary_names():
            return self._filtered(self.left, self._keep_left, n, sub, rng)
        if side == "right" and sub in self.right.boundary_names():
            return self._filtered(self.right, self._keep_right, n, sub, rng)
        raise ValueError(f"Unknown boundary {name!r}; expected one of {self.boundary_names()}.")

    def to_ir_dict(self) -> dict[str, Any]:
        return {
            "type": self._type,
            "dim": self.dim,
            "left": self.left.to_ir_dict(),
            "right": self.right.to_ir_dict(),
        }


class Difference(_BinaryCSG):
    """`left − right`: `left` with `right` carved out."""

    _type = "Difference"
    _flipped = True

    def bounds(self) -> tuple[tuple[float, float], ...]:
        return self.left.bounds()

    def sdf(self, points: Any) -> np.ndarray:
        pts = ensure_points(points, self.dim)
        return np.maximum(self.left.sdf(pts), -self.right.sdf(pts))

    def _keep_left(self, pts: np.ndarray) -> np.ndarray:
        return self.right.sdf(pts) >= -_TOL

    def _keep_right(self, pts: np.ndarray) -> np.ndarray:
        return self.left.sdf(pts) <= _TOL


class Union(_BinaryCSG):
    """`left | right`."""

    _type = "Union"
    _combine = min

    def bounds(self) -> tuple[tuple[float, float], ...]:
        return tuple(
            (min(l0, r0), max(l1, r1))
            for (l0, l1), (r0, r1) in zip(self.left.bounds(), self.right.bounds())
        )

    def sdf(self, points: Any) -> np.ndarray:
        pts = ensure_points(points, self.dim)
        return np.minimum(self.left.sdf(pts), self.right.sdf(pts))

    def _keep_left(self, pts: np.ndarray) -> np.ndarray:
        return self.right.sdf(pts) >= -_TOL

    def _keep_right(self, pts: np.ndarray) -> np.ndarray:
        return self.left.sdf(pts) >= -_TOL


class Intersection(_BinaryCSG):
    """`left & right`."""

    _type = "Intersection"

    def bounds(self) -> tuple[tuple[float, float], ...]:
        out = []
        for (l0, l1), (r0, r1) in zip(self.left.bounds(), self.right.bounds()):
            lo, hi = max(l0, r0), min(l1, r1)
            if lo > hi:
                raise ValueError("The intersection is empty.")
            out.append((lo, hi))
        return tuple(out)

    def sdf(self, points: Any) -> np.ndarray:
        pts = ensure_points(points, self.dim)
        return np.maximum(self.left.sdf(pts), self.right.sdf(pts))

    def _keep_left(self, pts: np.ndarray) -> np.ndarray:
        return self.right.sdf(pts) <= _TOL

    def _keep_right(self, pts: np.ndarray) -> np.ndarray:
        return self.left.sdf(pts) <= _TOL
