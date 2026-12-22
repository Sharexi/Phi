"""Decoration tokens: continuous payloads bound to the structure.

Every number that is data rather than structure (parameter values, geometry
sizes, holonomies, symmetry generator components, trajectory samples) becomes
a decoration. Structure tokens point to it with REF_k, its binding key.

Each decoration carries its dimension and an explicit scale: the payload is
split into an O(1) mantissa and a base-10 exponent, so values across many
orders of magnitude stay well conditioned.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np


@dataclass(frozen=True, eq=False)
class Decoration:
    """One continuous payload.

    Attributes:
        key: Binding key (the k of REF_k in the structure tokens).
        role: What it is: "param", "geometry", "number", "holonomy", "generator", "state", "count".
        value: The physical values, float64, flat.
        dimension: SI exponents [L, M, T, I, Theta, N, J], as strings.
        exact: Exact rational form for numbers that came from exact constants, else None.
    """

    key: int
    role: str
    value: np.ndarray
    dimension: tuple[str, ...] = ("0",) * 7
    exact: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", np.asarray(self.value, dtype=np.float64).reshape(-1))

    @property
    def log10_scale(self) -> float:
        m = float(np.max(np.abs(self.value))) if self.value.size else 0.0
        return 0.0 if m == 0.0 else math.floor(math.log10(m))

    @property
    def mantissa(self) -> np.ndarray:
        return self.value / 10.0**self.log10_scale


ROLES = ("param", "geometry", "number", "holonomy", "generator", "state", "count")


def pack(decorations: list[Decoration], width: int | None = None) -> dict[str, np.ndarray]:
    """Structure-of-arrays packing: key, role, mantissa (padded), mask, scale, dimension."""
    n = len(decorations)
    w = width or max([d.value.size for d in decorations] + [1])
    mantissa = np.zeros((n, w), dtype=np.float32)
    mask = np.zeros((n, w), dtype=bool)
    for i, d in enumerate(decorations):
        if d.value.size > w:
            raise ValueError(f"Decoration {d.key} has {d.value.size} values, more than width {w}.")
        mantissa[i, : d.value.size] = d.mantissa
        mask[i, : d.value.size] = True
    return {
        "key": np.array([d.key for d in decorations], dtype=np.int32),
        "role": np.array([ROLES.index(d.role) for d in decorations], dtype=np.int8),
        "mantissa": mantissa,
        "mask": mask,
        "log10_scale": np.array([d.log10_scale for d in decorations], dtype=np.float32),
        "dimension": np.array([[float(Fraction(e)) for e in d.dimension] for d in decorations],
                              dtype=np.float32).reshape(n, 7),
    }


def trajectory_decorations(traj: Any, start_key: int) -> list[Decoration]:
    """One state decoration per sample, payload (t, q₁.., v₁..) in SI units.

    The components have different dimensions (time, length, velocity), so the
    decoration's single dimension field is left dimensionless and the role
    "state" fixes the layout.
    """
    out = []
    for i, (t, q, v) in enumerate(zip(traj.t, traj.q, traj.v)):
        out.append(Decoration(start_key + i, "state", np.concatenate([[t], q, v])))
    return out
