"""Spacetime and its symmetries.

The primitive is spacetime with its metric. Events have coordinates
x^μ = (ct, x), all of them lengths, and flat spacetime has g = diag(−1, 1, …, 1).
The overall sign of g is a convention.

The Poincaré group is derived. A vector field ξ is a symmetry of the metric iff
∂_μ ξ_ν + ∂_ν ξ_μ = 0 (constant g). That forces ∂∂ξ = 0, so ξ^μ = M^μ_ν x^ν + a^μ
with gM antisymmetric: (d + 1)(d + 2)/2 generators in d dimensions of space.

**The limit c → ∞** is a one-way map. With times instead of lengths the
brackets contain c only as 1/c², and at 1/c² = 0 they are those of the Galilei
algebra. The charges remember more: {K_i, p_j} = δ_ij E/c² tends to δ_ij m, so
mass becomes a central charge there, since the rest energy m c² survives the
division by c² when every other energy does not.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from itertools import combinations

import numpy as np
import sympy as sp

from phi.core.refusal import refuse
from phi.core.units import VELOCITY, Quantity

SPEED_OF_LIGHT = Quantity(299792458.0, VELOCITY)


@dataclass(frozen=True)
class Symmetry:
    """An infinitesimal affine motion of spacetime, ξ^μ = M^μ_ν x^ν + a^μ."""

    M: sp.ImmutableMatrix
    a: sp.ImmutableMatrix

    def bracket(self, other: Symmetry) -> Symmetry:
        """The Lie bracket in the algebra of the group."""
        return Symmetry(sp.ImmutableMatrix(self.M * other.M - other.M * self.M),
                        sp.ImmutableMatrix(self.M * other.a - other.M * self.a))

    @property
    def entries(self) -> sp.Matrix:
        return sp.Matrix([*self.M, *self.a])


class Spacetime:
    """Flat spacetime with d dimensions of space and one of time."""

    def __init__(self, dim: int = 3, c: Quantity = SPEED_OF_LIGHT) -> None:
        if dim not in (1, 2, 3):
            raise ValueError(f"Space must have dimension 1, 2 or 3, got {dim}.")
        if c.dimension != VELOCITY or c.shape != () or not 0 < float(c.value) < np.inf:
            raise refuse("malformed", "c", "must be a positive speed", found=str(c))
        self.dim, self.c = dim, c

    @cached_property
    def metric(self) -> sp.Matrix:
        """g_μν in the coordinates (ct, x). It is its own inverse."""
        return sp.diag(-1, *[1] * self.dim)

    @cached_property
    def g(self) -> np.ndarray:
        return np.array(self.metric, dtype=float)

    def interval(self, x: np.ndarray, y: np.ndarray) -> float:
        """(y − x)², the invariant of two events (negative: one can influence the other)."""
        d = np.subtract(y, x)
        return float(d @ self.g @ d)

    def preserved_by(self, s: Symmetry) -> bool:
        """The Killing equation."""
        lowered = self.metric * s.M
        return lowered + lowered.T == sp.zeros(self.dim + 1)

    @cached_property
    def symmetries(self) -> tuple[Symmetry, ...]:
        """All infinitesimal symmetries of the metric, found by solving the Killing equation."""
        n = self.dim + 1
        rows = []
        for i in range(n):
            for j in range(i, n):
                row = sp.zeros(1, n * n)
                for k in range(n):  # (gM)_ij + (gM)_ji
                    row[k * n + j] += self.metric[i, k]
                    row[k * n + i] += self.metric[j, k]
                rows.append(row)
        turns = sp.Matrix.vstack(*rows).nullspace()
        zero = sp.ImmutableMatrix(sp.zeros(n, n))
        found = [Symmetry(sp.ImmutableMatrix(sp.Matrix(n, n, list(v))), sp.ImmutableMatrix(sp.zeros(n, 1))) for v in turns]
        found += [Symmetry(zero, sp.ImmutableMatrix(sp.eye(n)[:, k])) for k in range(n)]
        return tuple(found)

    def named(self, c: sp.Expr | None = None) -> dict[str, Symmetry]:
        """The usual basis, per unit of time, length, angle and velocity: H, P_i, R_ij, K_i."""
        n, zero = self.dim + 1, sp.zeros(self.dim + 1, 1)
        c = sp.nsimplify(float(self.c.value), rational=True) if c is None else c
        out = {"H": Symmetry(sp.ImmutableMatrix(sp.zeros(n, n)), sp.ImmutableMatrix(c * sp.eye(n)[:, 0]))}
        for i in range(1, n):
            out[f"P{i}"] = Symmetry(sp.ImmutableMatrix(sp.zeros(n, n)), sp.ImmutableMatrix(sp.eye(n)[:, i]))
        for i, j in combinations(range(1, n), 2):
            M = sp.zeros(n, n)
            M[j, i], M[i, j] = 1, -1
            out[f"R{i}{j}"] = Symmetry(sp.ImmutableMatrix(M), sp.ImmutableMatrix(zero))
        for i in range(1, n):
            M = sp.zeros(n, n)
            M[i, 0] = M[0, i] = 1 / c
            out[f"K{i}"] = Symmetry(sp.ImmutableMatrix(M), sp.ImmutableMatrix(zero))
        return out

    def brackets(self, slowness: sp.Expr) -> dict[tuple[str, str], dict[str, sp.Expr]]:
        """[A, B] in the usual basis, as functions of `slowness` = 1/c²."""
        c = sp.Symbol("c", positive=True)
        basis = self.named(c)
        table = sp.Matrix.hstack(*(s.entries for s in basis.values()))
        out = {}
        for (na, a), (nb, b) in combinations(basis.items(), 2):
            x = (table.T * table).LUsolve(table.T * a.bracket(b).entries)
            out[na, nb] = {n: y for n, y in zip(basis, x.applyfunc(
                lambda e: sp.simplify(e).subs(c, slowness ** sp.Rational(-1, 2)))) if y != 0}
        return out

    def galilei_limit(self) -> dict[tuple[str, str], dict[str, sp.Expr]]:
        """The same brackets at 1/c² = 0. They are polynomials in 1/c², so the limit is a substitution."""
        w = sp.Symbol("w", positive=True)
        return {pair: {n: y.subs(w, 0) for n, y in terms.items() if y.subs(w, 0) != 0}
                for pair, terms in self.brackets(w).items()}


@dataclass(frozen=True, eq=False)
class Motion:
    """A finite symmetry of spacetime, x ↦ Λx + a: a change of inertial frame, or a displacement of a system."""

    Lambda: np.ndarray
    a: np.ndarray

    def __post_init__(self) -> None:
        L, a = np.asarray(self.Lambda, dtype=float), np.asarray(self.a, dtype=float)
        n = len(a)
        g = np.diag([-1.0] + [1.0] * (n - 1))
        if L.shape != (n, n) or np.abs(L.T @ g @ L - g).max() > 1e-9 * np.abs(L).max() ** 2:
            raise refuse("malformed", "Lorentz transformation", "must preserve the metric", found=L.tolist())
        if L[0, 0] < 0 or np.linalg.det(L) < 0:
            raise refuse("unsupported", "Lorentz transformation", "must keep the direction of time and the handedness of space")
        object.__setattr__(self, "Lambda", L)
        object.__setattr__(self, "a", a)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Events, one or many (rows)."""
        return np.asarray(x) @ self.Lambda.T + self.a

    def turn(self, v: np.ndarray) -> np.ndarray:
        """Vectors, one or many (rows)."""
        return np.asarray(v) @ self.Lambda.T

    def __matmul__(self, other: Motion) -> Motion:
        return Motion(self.Lambda @ other.Lambda, self.Lambda @ other.a + self.a)

    def inverse(self) -> Motion:
        g = np.diag([-1.0] + [1.0] * (len(self.a) - 1))
        L = g @ self.Lambda.T @ g
        return Motion(L, -L @ self.a)


def boost(velocity: np.ndarray, c: float) -> Motion:
    """The motion that gives a body at rest this velocity."""
    b = np.asarray(velocity, dtype=float) / c
    b2 = float(b @ b)
    if not b2 < 1:
        raise refuse("impossible_state", "velocity", "must be below the speed of light", found=float(np.sqrt(b2)) * c, expected=f"< {c}")
    return boost_by(b / np.sqrt(1 - b2))


def boost_by(rapid: np.ndarray) -> Motion:
    """The boost with γβ given: accurate at any energy."""
    p = np.asarray(rapid, dtype=float)
    n = len(p)
    gamma = float(np.sqrt(1 + p @ p))
    L = np.eye(n + 1)
    L[0, 0], L[0, 1:], L[1:, 0] = gamma, p, p
    L[1:, 1:] += np.outer(p, p) / (1 + gamma)
    return Motion(L, np.zeros(n + 1))


def rotation(R: np.ndarray) -> Motion:
    R = np.asarray(R, dtype=float)
    L = np.eye(len(R) + 1)
    L[1:, 1:] = R
    return Motion(L, np.zeros(len(L)))


def displacement(a: np.ndarray) -> Motion:
    """A translation by (ct, x)."""
    return Motion(np.eye(len(a)), np.asarray(a, dtype=float))
