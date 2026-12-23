"""Orientations of a body: rotations, and the charts that describe them.

The orientation is a rotation R, the map from directions fixed in the body to
directions in space. Quaternions, Euler angles and axis with angle are ways of
writing it. None covers the rotations without a flaw: quaternions say
everything twice (q and −q), Euler angles fail where two of their axes line up.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from phi.core.refusal import refuse

IDENTITY = np.eye(3)


def as_rotation(R: Any, where: str = "orientation") -> np.ndarray:
    """R as a matrix, refused unless it is a proper rotation; rounding is removed."""
    M = np.asarray(R, dtype=float)
    if M.shape != (3, 3) or not np.isfinite(M).all():
        raise refuse("malformed", where, "must be a 3×3 matrix", found=list(M.shape))
    off = float(np.abs(M.T @ M - IDENTITY).max())
    if off > 1e-9 or np.linalg.det(M) < 0:
        raise refuse("malformed", where, "must be a rotation: orthogonal, without reflection",
                     found={"distance_from_orthogonal": off, "determinant": float(np.linalg.det(M))})
    U, _, V = np.linalg.svd(M)
    return U @ V


def cross_matrix(w: Any) -> np.ndarray:
    """The matrix of u ↦ w × u."""
    x, y, z = (float(c) for c in w)
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def from_axis_angle(axis: Any, angle: float) -> np.ndarray:
    """Rotation by `angle` radians about `axis`, right-handed."""
    a = np.asarray(axis, dtype=float)
    n = float(np.linalg.norm(a))
    if a.shape != (3,) or not n > 0:
        raise refuse("malformed", "axis", "must be a vector that is not zero", found=a.tolist())
    K = cross_matrix(a / n)
    return as_rotation(IDENTITY + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K)


def from_quaternion(q: Any) -> np.ndarray:
    """The rotation of a quaternion (w, x, y, z), of any length but zero."""
    q = np.asarray(q, dtype=float)
    n = float(q @ q) if q.shape == (4,) else 0.0
    if not n > 0:
        raise refuse("malformed", "quaternion", "must have 4 components, not all zero", found=q.tolist())
    w, u = q[0], q[1:]
    return ((w * w - u @ u) * IDENTITY + 2 * np.outer(u, u) + 2 * w * cross_matrix(u)) / n


def to_quaternion(R: Any) -> np.ndarray:
    """One of the two unit quaternions (w, x, y, z) of a rotation: the one whose first nonzero component is positive."""
    M = as_rotation(R)
    t = float(np.trace(M))
    squares = np.array([1 + t, *(1 + 2 * M[i, i] - t for i in range(3))]) / 4
    k = int(np.argmax(squares))  # the largest component, for accuracy
    q = np.zeros(4)
    q[k] = np.sqrt(squares[k])
    if k == 0:
        q[1:] = np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]]) / (4 * q[0])
    else:
        i, j, m = k - 1, k % 3, (k + 1) % 3
        q[0] = (M[m, j] - M[j, m]) / (4 * q[k])
        q[1 + j], q[1 + m] = (M[i, j] + M[j, i]) / (4 * q[k]), (M[i, m] + M[m, i]) / (4 * q[k])
    lead = next((x for x in q if abs(x) > 1e-14), 1.0)
    return q if lead > 0 else -q


def from_euler(phi: float, theta: float, psi: float) -> np.ndarray:
    """Euler angles z–x–z: R = R_z(φ) R_x(θ) R_z(ψ)."""
    z, x = (0, 0, 1), (1, 0, 0)
    return from_axis_angle(z, phi) @ from_axis_angle(x, theta) @ from_axis_angle(z, psi)


def to_euler(R: Any) -> tuple[float, float, float]:
    """Euler angles z–x–z with 0 < θ < π. Refused at θ = 0 and π, where this chart does not separate φ from ψ."""
    M = as_rotation(R)
    s = float(np.hypot(M[2, 0], M[2, 1]))
    if s < 1e-9:
        raise refuse("outside_validity", "Euler angles", "at θ = 0 or π only φ ± ψ is defined",
                     remedy="use the rotation matrix or a quaternion")
    return float(np.arctan2(M[0, 2], -M[1, 2])), float(np.arctan2(s, M[2, 2])), float(np.arctan2(M[2, 0], M[2, 1]))
