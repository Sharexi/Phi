"""Rigid motions as transitions between Euclidean frames.

A rigid motion x -> R x + a acts differently on different representations:

- "point":  x -> R x + a   (positions feel translations)
- "vector": v -> R v       (displacements, velocities do not)

This is the first concrete use of the description mechanism, and the same map
will later serve as the pose of a meshed object.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from phi.core.description import Description, DescriptionKind, Transition

FRAME = DescriptionKind("frame")
POINT = "point"
VECTOR = "vector"


def frame(name: str) -> Description:
    """A Euclidean frame description."""
    return Description(FRAME, name)


def rotation_2d(angle: float) -> np.ndarray:
    """The 2D rotation matrix for `angle` radians."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def rigid_transition(
    source: Description,
    target: Description,
    rotation: Any,
    translation: Any,
) -> Transition:
    """The transition for x_target = R x_source + a.

    Args:
        source, target: Frames of the same kind.
        rotation: Orthogonal matrix R with det R = +1, shape (n, n).
        translation: Vector a, shape (n,).

    Payloads may be a single vector of shape (n,) or a stack of shape (N, n).
    """
    R = np.asarray(rotation, dtype=np.float64)
    a = np.asarray(translation, dtype=np.float64)
    n = R.shape[0]
    if R.shape != (n, n) or a.shape != (n,):
        raise ValueError(f"Expected R of shape (n, n) and a of shape (n,), got {R.shape}, {a.shape}.")
    if not np.allclose(R.T @ R, np.eye(n), atol=1e-12) or not np.isclose(np.linalg.det(R), 1.0):
        raise ValueError("rotation must be a proper rotation (orthogonal, det = +1).")

    R_inv = R.T
    a_inv = -R_inv @ a

    def as_array(p: Any) -> np.ndarray:
        return np.asarray(p, dtype=np.float64)

    return Transition(
        source,
        target,
        actions={
            POINT: lambda p: as_array(p) @ R.T + a,
            VECTOR: lambda v: as_array(v) @ R.T,
        },
        inverse_actions={
            POINT: lambda p: as_array(p) @ R_inv.T + a_inv,
            VECTOR: lambda v: as_array(v) @ R_inv.T,
        },
    )
