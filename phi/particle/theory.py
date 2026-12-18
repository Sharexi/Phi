"""The theory of a point-particle world: Lagrangian, forces, equation of motion.

The equation of motion is derived, never declared, from the Euler–Lagrange
equations with generalized forces (Lagrange–d'Alembert):

    d/dt (∂L/∂v) − ∂L/∂q = Q
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import sympy as sp

from phi.core.units import ACCELERATION, ENERGY, FORCE, DimensionError, dimension_of
from phi.particle.fields import Contribution
from phi.particle.signature import Signature


@dataclass(frozen=True)
class UnitReport:
    """Result of a successful dimensional check."""

    lagrangian_terms: dict[str, str]
    forces: dict[str, str]
    acceleration: str

    def __str__(self) -> str:
        lines = ["All terms are dimensionally consistent."]
        lines += [f"  L  {name}: [{dim}]" for name, dim in self.lagrangian_terms.items()]
        lines += [f"  Q  {name}: [{dim}]" for name, dim in self.forces.items()]
        lines.append(f"  equation of motion: q̈ [{self.acceleration}]")
        return "\n".join(lines)


class Theory:
    """Symbolic dynamics of one particle in a set of fields.

    Attributes:
        sig: The signature (symbols, dimensions, parameter values).
        mass: Mass symbol of the particle.
        charge: Charge symbol of the particle, or None.
        contributions: What each field contributes.
    """

    def __init__(
        self,
        sig: Signature,
        mass: sp.Symbol,
        charge: sp.Symbol | None,
        contributions: list[Contribution],
    ) -> None:
        self.sig = sig
        self.mass = mass
        self.charge = charge
        self.contributions = contributions

    # ------------------------------------------------------------------
    # Symbolic content
    # ------------------------------------------------------------------

    @property
    def kinetic(self) -> sp.Expr:
        return sp.Rational(1, 2) * self.mass * self.sig.v.dot(self.sig.v)

    @property
    def lagrangian(self) -> sp.Expr:
        """L = ½ m v² + Σ (field terms)."""
        return self.kinetic + sum((c.lagrangian for c in self.contributions), sp.Integer(0))

    @property
    def generalized_force(self) -> sp.Matrix:
        """Q = Σ (dissipative contributions)."""
        total = sp.zeros(self.sig.dim, 1)
        for c in self.contributions:
            total += c.force
        return total

    @property
    def momentum(self) -> sp.Matrix:
        """Canonical momentum p = ∂L/∂v (gauge dependent when A ≠ 0)."""
        L = self.lagrangian
        return sp.Matrix([sp.diff(L, s) for s in self.sig.v])

    @property
    def energy_function(self) -> sp.Expr:
        """h = v·p − L."""
        return sp.simplify(self.sig.v.dot(self.momentum) - self.lagrangian)

    @cached_property
    def acceleration(self) -> sp.Matrix:
        """q̈ = a(t, q, v), derived from the Euler–Lagrange equations."""
        sig, L = self.sig, self.lagrangian
        v, q, t = sig.v, sig.q, sig.t
        p = sp.Matrix([sp.diff(L, s) for s in v])
        M = p.jacobian(v)
        rhs = (
            self.generalized_force
            + sp.Matrix([sp.diff(L, s) for s in q])
            - p.jacobian(q) * v
            - sp.diff(p, t)
        )
        if M.det() == 0:
            raise ValueError("The Lagrangian is degenerate in the velocities.")
        return sp.simplify(M.LUsolve(rhs))

    # ------------------------------------------------------------------
    # Derived, gauge-invariant observables
    # ------------------------------------------------------------------

    def _potentials(self) -> tuple[sp.Expr, sp.Matrix]:
        phi, A = sp.Integer(0), sp.zeros(self.sig.dim, 1)
        for c in self.contributions:
            if c.potentials is not None:
                phi += c.potentials[0]
                A += c.potentials[1]
        return phi, A

    @property
    def electric_field(self) -> sp.Matrix:
        """E = −∇φ − ∂ₜA."""
        phi, A = self._potentials()
        grad = sp.Matrix([sp.diff(phi, s) for s in self.sig.q])
        return sp.simplify(-grad - sp.diff(A, self.sig.t))

    @property
    def magnetic_field(self) -> sp.Matrix:
        """B = ∇ × A (3D), or its single component ∂ₓA_y − ∂_yAₓ (2D)."""
        _, A = self._potentials()
        q = self.sig.q
        if self.sig.dim == 3:
            return sp.simplify(
                sp.Matrix(
                    [
                        sp.diff(A[2], q[1]) - sp.diff(A[1], q[2]),
                        sp.diff(A[0], q[2]) - sp.diff(A[2], q[0]),
                        sp.diff(A[1], q[0]) - sp.diff(A[0], q[1]),
                    ]
                )
            )
        if self.sig.dim == 2:
            return sp.Matrix([sp.simplify(sp.diff(A[1], q[0]) - sp.diff(A[0], q[1]))])
        return sp.zeros(0, 1)

    # ------------------------------------------------------------------
    # Checks
    # ------------------------------------------------------------------

    def check_units(self) -> UnitReport:
        """Verify every term dimensionally. Raises `DimensionError` on failure."""
        dims = self.sig.dims
        lag: dict[str, str] = {"kinetic": str(dimension_of(self.kinetic, dims))}
        forces: dict[str, str] = {}
        for c in self.contributions:
            if c.lagrangian != 0:
                d = dimension_of(c.lagrangian, dims)
                if d != ENERGY:
                    raise DimensionError(
                        f"Lagrangian term of {c.name} has dimension [{d}], expected [{ENERGY}]."
                    )
                lag[c.name] = str(d)
            if any(e != 0 for e in c.force):
                d = dimension_of(c.force, dims)
                if d != FORCE:
                    raise DimensionError(
                        f"Force of {c.name} has dimension [{d}], expected [{FORCE}]."
                    )
                forces[c.name] = str(d)
        acc = dimension_of(self.acceleration, dims)
        if any(e != 0 for e in self.acceleration) and acc != ACCELERATION:
            raise DimensionError(
                f"Equation of motion gives q̈ of dimension [{acc}], expected [{ACCELERATION}]."
            )
        return UnitReport(lag, forces, str(ACCELERATION))

    # ------------------------------------------------------------------
    # Numerics
    # ------------------------------------------------------------------

    def numeric(self, expr: sp.Expr | sp.Matrix) -> Callable[[float, np.ndarray, np.ndarray], np.ndarray]:
        """Compile an expression of (t, q, v) into a NumPy function f(t, q, v)."""
        sig = self.sig
        compiled = sp.lambdify(
            (sig.t, *sig.q, *sig.v), sig.substitute(sp.sympify(expr)), modules="numpy"
        )

        def f(t: float, q: np.ndarray, v: np.ndarray) -> np.ndarray:
            out = compiled(t, *np.asarray(q, dtype=float), *np.asarray(v, dtype=float))
            return np.asarray(out, dtype=float).reshape(-1) if isinstance(expr, sp.MatrixBase) else np.asarray(out, dtype=float)

        return f

    @cached_property
    def acceleration_function(self) -> Callable[[float, np.ndarray, np.ndarray], np.ndarray]:
        return self.numeric(self.acceleration)

    def __repr__(self) -> str:
        names = ", ".join(c.name for c in self.contributions) or "no fields"
        return f"Theory({self.sig.dim}D particle; {names})"
