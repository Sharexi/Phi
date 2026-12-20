"""Meshes: a simplicial complex placed in space.

Following `docs/design/geometry_topology.md` §3.1, a geometric object is three
separate pieces of data:

- the **complex** (combinatorics: what is glued to what),
- the **body-frame embedding** (vertex positions in the object's own frame),
- the **pose** (a rigid motion placing the object in the world).

A rigid motion changes only the pose. The complex, and therefore all topology,
never depends on where the object sits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from phi.topology.complex import SimplicialComplex


@dataclass(frozen=True, eq=False)
class Pose:
    """A rigid motion x ↦ R x + a."""

    rotation: np.ndarray
    translation: np.ndarray

    def __post_init__(self) -> None:
        R = np.asarray(self.rotation, dtype=np.float64)
        a = np.asarray(self.translation, dtype=np.float64).reshape(-1)
        n = a.shape[0]
        if R.shape != (n, n):
            raise ValueError(f"Rotation must be {n}×{n}, got {R.shape}.")
        if not np.allclose(R.T @ R, np.eye(n), atol=1e-10) or not np.isclose(np.linalg.det(R), 1.0):
            raise ValueError("Pose rotation must be a proper rotation.")
        object.__setattr__(self, "rotation", R)
        object.__setattr__(self, "translation", a)

    @classmethod
    def identity(cls, dim: int) -> Pose:
        return cls(np.eye(dim), np.zeros(dim))

    @property
    def dim(self) -> int:
        return self.translation.shape[0]

    def apply(self, points: Any) -> np.ndarray:
        return np.asarray(points, dtype=np.float64) @ self.rotation.T + self.translation

    def then(self, other: Pose) -> Pose:
        """First self, then other."""
        return Pose(other.rotation @ self.rotation, other.rotation @ self.translation + other.translation)


@dataclass(frozen=True, eq=False)
class Mesh:
    """A simplicial complex with a body-frame embedding and a pose.

    Attributes:
        complex: The combinatorial structure.
        vertices: Body-frame positions, shape (number of vertices, ambient dimension).
            Row i is the position of vertex i.
        pose: Placement in the world.
    """

    complex: SimplicialComplex
    vertices: np.ndarray
    pose: Pose = field(default=None)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        V = np.asarray(self.vertices, dtype=np.float64)
        if V.ndim != 2:
            raise ValueError("vertices must have shape (n, ambient_dim).")
        if max(self.complex.vertices) >= V.shape[0]:
            raise ValueError("Every vertex of the complex needs a position.")
        object.__setattr__(self, "vertices", V)
        if self.pose is None:
            object.__setattr__(self, "pose", Pose.identity(V.shape[1]))
        elif self.pose.dim != V.shape[1]:
            raise ValueError("Pose and vertices must have the same ambient dimension.")

    @property
    def ambient_dim(self) -> int:
        return self.vertices.shape[1]

    @property
    def world_vertices(self) -> np.ndarray:
        """Vertex positions in the world: pose applied to the body-frame embedding."""
        return self.pose.apply(self.vertices)

    def moved(self, pose: Pose) -> Mesh:
        """The same object with an additional rigid motion. Nothing is remeshed."""
        return replace(self, pose=self.pose.then(pose))

    def volumes(self, k: int) -> np.ndarray:
        """Euclidean k-volume of every k-simplex (lengths, areas, ...). Pose-independent."""
        simplices = self.complex.simplices(k)
        if k == 0:
            return np.ones(len(simplices))
        out = np.empty(len(simplices))
        for i, s in enumerate(simplices):
            P = self.vertices[list(s)]
            E = (P[1:] - P[0]).T
            gram = E.T @ E
            out[i] = np.sqrt(max(np.linalg.det(gram), 0.0)) / math.factorial(k)
        return out

    def __repr__(self) -> str:
        return f"Mesh({self.complex!r}, in R^{self.ambient_dim})"
