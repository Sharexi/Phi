"""Base abstractions for geometric domains in Phi.

Every physical system in Phi lives on a `Domain` — an interval, a 2D box, a
disk, or a CSG combination like `Box2D(...) - Disk(...)` (a flow channel with
an obstacle).

Phi uses Signed Distance Functions (SDFs) as the universal geometric language:
    - sdf(x) < 0  -->  x is strictly inside the domain
    - sdf(x) == 0 -->  x is on the boundary
    - sdf(x) > 0  -->  x is outside the domain

Because every Domain exposes an SDF, containment checks, outward boundary
normals, CSG boolean operations, and default interior sampling all work
automatically across every shape.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


def ensure_points(points: Any, dim: int) -> np.ndarray:
    """Validate and normalize point input to a float64 array of shape (N, dim).

    Examples:
        - In 1D: `[0.2, 0.5, 0.8]` -> shape `(3, 1)`
        - In 2D: `[0.5, 0.5]`      -> shape `(1, 2)`
        - In 2D: `[[0, 0], [1, 1]]` -> shape `(2, 2)`
    """
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim == 0:
        if dim == 1:
            return arr.reshape(1, 1)
        raise ValueError(f"Expected points of dimension {dim}, got scalar.")
    if arr.ndim == 1:
        if dim == 1:
            return arr.reshape(-1, 1)
        if arr.shape[0] == dim:
            return arr.reshape(1, dim)
        raise ValueError(
            f"1D array of length {arr.shape[0]} cannot be interpreted as "
            f"{dim}D point(s)."
        )
    if arr.ndim == 2:
        if arr.shape[1] != dim:
            raise ValueError(
                f"Expected points with shape (N, {dim}), got {arr.shape}."
            )
        return arr
    raise ValueError(f"Expected 1D or 2D array of points, got shape {arr.shape}.")


class Domain(ABC):
    """Abstract base class for all geometric domains in Phi."""

    @property
    @abstractmethod
    def dim(self) -> int:
        """Spatial dimension of the domain (e.g., 1, 2, or 3)."""

    @abstractmethod
    def bounds(self) -> tuple[tuple[float, float], ...]:
        """Axis-aligned bounding box: `((x_min, x_max), ...)` of length `dim`."""

    @abstractmethod
    def sdf(self, points: Any) -> np.ndarray:
        """Evaluate the Signed Distance Function at `points`.

        Returns a 1D float64 array of shape `(N,)` where:
            - `< 0` means inside the domain,
            - `== 0` means on the boundary,
            - `> 0` means outside the domain.
        """

    @abstractmethod
    def boundary_names(self) -> tuple[str, ...]:
        """Return the canonical names of this domain's boundary segments."""

    @abstractmethod
    def sample_boundary(
        self,
        n: int,
        name: str | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Sample `n` points on the boundary (or on the named boundary segment).

        Args:
            n: Number of points to sample (must be >= 0).
            name: Optional boundary name from `boundary_names()`. If `None`,
                sample across the entire boundary.
            rng: Optional NumPy random generator for reproducibility.

        Returns:
            Array of shape `(n, self.dim)`.
        """

    @abstractmethod
    def to_ir_dict(self) -> dict[str, Any]:
        """Serialize this domain into a canonical JSON-safe PhiIR dictionary."""

    # ------------------------------------------------------------------
    # Free capabilities inherited by every Domain subclass
    # ------------------------------------------------------------------

    def contains(self, points: Any, tol: float = 1e-12) -> np.ndarray:
        """Return a boolean array of shape `(N,)` indicating membership."""
        pts = ensure_points(points, self.dim)
        return self.sdf(pts) <= tol

    def normal(self, points: Any, eps: float = 1e-6) -> np.ndarray:
        """Estimate outward unit normals via central finite differences of `sdf`.

        Subclasses may override this with an analytical formula if desired.
        """
        pts = ensure_points(points, self.dim)
        grad = np.zeros_like(pts, dtype=np.float64)
        for axis in range(self.dim):
            offset = np.zeros(self.dim, dtype=np.float64)
            offset[axis] = eps
            grad[:, axis] = (self.sdf(pts + offset) - self.sdf(pts - offset)) / (2.0 * eps)
        norms = np.linalg.norm(grad, axis=1, keepdims=True)
        norms = np.where(norms > 0.0, norms, 1.0)
        return grad / norms

    def faces(self, point: np.ndarray, tol: float) -> list[np.ndarray]:
        """Outward unit normals of the smooth pieces of boundary that pass within `tol` of a point: several at a corner."""
        return [self.normal(point.reshape(1, -1))[0]]

    def leaving(self, point: np.ndarray, velocity: np.ndarray, tol: float) -> float:
        """The rate at which the signed distance grows from a boundary point along a velocity. Exact at corners too."""
        return max((float(n @ velocity) for n in self.faces(point, tol)), default=-np.inf)

    def sample_interior(
        self,
        n: int,
        rng: np.random.Generator | None = None,
        max_batches: int = 200,
    ) -> np.ndarray:
        """Sample `n` points uniformly inside the domain.

        This default implementation uses rejection sampling inside `self.bounds()`.
        Primitives override it with exact, rejection-free sampling; CSG
        combinations inherit it.
        """
        if n < 0:
            raise ValueError(f"n must be >= 0, got {n}.")
        if n == 0:
            return np.empty((0, self.dim), dtype=np.float64)

        rng = rng or np.random.default_rng()
        bbox = self.bounds()
        lows = np.array([lo for lo, _ in bbox], dtype=np.float64)
        highs = np.array([hi for _, hi in bbox], dtype=np.float64)

        collected: list[np.ndarray] = []
        total = 0
        batch_size = max(n * 2, 64)

        for _ in range(max_batches):
            candidates = rng.uniform(lows, highs, size=(batch_size, self.dim))
            inside = candidates[self.sdf(candidates) < 0.0]
            if len(inside) > 0:
                collected.append(inside)
                total += len(inside)
                if total >= n:
                    return np.vstack(collected)[:n]

        raise RuntimeError(
            f"Rejection sampling failed to collect {n} interior points after "
            f"{max_batches} batches (collected {total}). Is the domain empty?"
        )

    # ------------------------------------------------------------------
    # CSG Operator Overloading: A - B, A | B, A & B
    # ------------------------------------------------------------------

    def __sub__(self, other: Domain) -> Domain:
        """Subtract `other` from `self` (e.g., `box - disk` carves out a hole)."""
        if not isinstance(other, Domain):
            return NotImplemented
        from phi.geometry.csg import Difference

        return Difference(self, other)

    def __or__(self, other: Domain) -> Domain:
        """Union of `self` and `other` (`A | B`)."""
        if not isinstance(other, Domain):
            return NotImplemented
        from phi.geometry.csg import Union

        return Union(self, other)

    def __and__(self, other: Domain) -> Domain:
        """Intersection of `self` and `other` (`A & B`)."""
        if not isinstance(other, Domain):
            return NotImplemented
        from phi.geometry.csg import Intersection

        return Intersection(self, other)
