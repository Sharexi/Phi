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
from phi.mechanics.branches import per_branch, simplify, tidy
from phi.mechanics.core import Hamiltonian, Lagrangian, PhaseSpace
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
        return tidy(self.sig.v.dot(self.momentum) - self.lagrangian)

    # ------------------------------------------------------------------
    # The mechanics core: Lagrangian and Hamiltonian descriptors
    # ------------------------------------------------------------------

    @cached_property
    def phase_space(self) -> PhaseSpace:
        """Coordinates of TQ and T*Q (Q is the particle's configuration space)."""
        return PhaseSpace.from_coordinates(self.sig.t, self.sig.q, self.sig.v)

    @cached_property
    def lagrangian_descriptor(self) -> Lagrangian:
        """The Lagrangian descriptor on TQ, with the dissipative generalized force."""
        return Lagrangian(self.phase_space, self.lagrangian, self.generalized_force)

    @cached_property
    def hamiltonian_descriptor(self) -> Hamiltonian:
        """The Hamiltonian descriptor on T*Q, by the Legendre transform."""
        return self.lagrangian_descriptor.hamiltonian()

    @property
    def hamiltonian(self) -> sp.Expr:
        """H(t, q, p)."""
        return self.hamiltonian_descriptor.H

    @property
    def kinetic_metric(self) -> sp.Matrix:
        """The kinetic metric g = ∂²L/∂v∂v (m times the identity for a free particle)."""
        return self.lagrangian_descriptor.metric

    def poisson(self, f: sp.Expr, h: sp.Expr) -> sp.Expr:
        """The canonical Poisson bracket of two functions on phase space."""
        return self.hamiltonian_descriptor.poisson(f, h)

    @cached_property
    def acceleration(self) -> sp.Matrix:
        """q̈ = a(t, q, v), derived from the Euler–Lagrange equations by the mechanics core."""
        return self.lagrangian_descriptor.acceleration

    # ------------------------------------------------------------------
    # Mechanics: forces, power, angular momentum, torque
    # ------------------------------------------------------------------

    def time_derivative(self, expr: sp.Expr | sp.Matrix) -> sp.Expr | sp.Matrix:
        """d/dt along the motion: ∂ₜ + v·∇_q + a·∇_v, with a from the equation of motion."""
        sig = self.sig
        expr = sp.sympify(expr)
        if isinstance(expr, sp.MatrixBase):
            return expr.applyfunc(self.time_derivative)
        return (
            sp.diff(expr, sig.t)
            + sum(sp.diff(expr, qi) * vi for qi, vi in zip(sig.q, sig.v))
            + sum(sp.diff(expr, vi) * ai for vi, ai in zip(sig.v, self.acceleration))
        )

    @cached_property
    def forces(self) -> dict[str, sp.Matrix]:
        """The force each field exerts, derived from its contribution.

        For a Lagrangian term Lᵢ the force is ∂Lᵢ/∂q − d/dt(∂Lᵢ/∂v); a
        dissipative contribution adds its generalized force directly. For a
        charge in (φ, A) this gives the Lorentz force q(E + v × B), with no
        gauge dependence left.
        """
        sig = self.sig
        out: dict[str, sp.Matrix] = {}
        for c in self.contributions:
            def force(Li: sp.Expr, extra: sp.Matrix) -> sp.Matrix:
                dLdq = sp.Matrix([sp.diff(Li, s) for s in sig.q])
                p = sp.Matrix([sp.diff(Li, s) for s in sig.v])  # depends on (t, q) alone
                return simplify(dLdq - sp.diff(p, sig.t) - p.jacobian(sig.q) * sig.v + extra)

            out[c.name] = per_branch(force, c.lagrangian, sp.Matrix(c.force))
        return out

    @property
    def force(self) -> sp.Matrix:
        """The total force, m q̈."""
        return self.mass * self.acceleration

    def _point(self, about: object | None) -> sp.Matrix:
        d = self.sig.dim
        if about is None:
            return sp.zeros(d, 1)
        if isinstance(about, sp.MatrixBase):
            if about.shape != (d, 1):
                raise ValueError(f"Reference point must have {d} coordinates.")
            return about
        value = getattr(about, "value", about)
        arr = [sp.nsimplify(float(x), rational=True) for x in list(np.asarray(value, dtype=float).reshape(-1))]
        if len(arr) != d:
            raise ValueError(f"Reference point must have {d} coordinates.")
        return sp.Matrix(arr)

    def _cross(self, r: sp.Matrix, w: sp.Matrix) -> sp.Matrix:
        if self.sig.dim == 3:
            return r.cross(w)
        if self.sig.dim == 2:
            return sp.Matrix([r[0] * w[1] - r[1] * w[0]])
        raise ValueError("Angular momentum and torque need a 2D or 3D world.")

    def power(self, field: str | None = None) -> sp.Expr:
        """P = F · v: of one field's force, or of the total force."""
        F = self.force if field is None else self.forces[field]
        return tidy(F.dot(self.sig.v))

    def angular_momentum(self, about: object | None = None) -> sp.Matrix:
        """Kinetic angular momentum m (q − c) × v about the point c (default: origin).

        `about` may be numbers, a `Quantity`, or a SymPy column such as a
        field's centre parameter.

        Gauge invariant. In 2D it has one component (out of the plane).
        """
        r = self.sig.q - self._point(about)
        return self._cross(r, self.mass * self.sig.v)

    def canonical_angular_momentum(self, about: object | None = None) -> sp.Matrix:
        """(q − c) × p with p = ∂L/∂v: the Noether charge of rotations. Gauge dependent when A ≠ 0."""
        r = self.sig.q - self._point(about)
        return tidy(self._cross(r, self.momentum))

    def torque(self, about: object | None = None, field: str | None = None) -> sp.Matrix:
        """τ = (q − c) × F: of one field's force, or of the total force."""
        F = self.force if field is None else self.forces[field]
        return tidy(self._cross(self.sig.q - self._point(about), F))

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
        return tidy(-grad - sp.diff(A, self.sig.t))

    @property
    def magnetic_field(self) -> sp.Matrix:
        """B = ∇ × A (3D), or its single component ∂ₓA_y − ∂_yAₓ (2D)."""
        _, A = self._potentials()
        q = self.sig.q
        if self.sig.dim == 3:
            return tidy(
                sp.Matrix(
                    [
                        sp.diff(A[2], q[1]) - sp.diff(A[1], q[2]),
                        sp.diff(A[0], q[2]) - sp.diff(A[2], q[0]),
                        sp.diff(A[1], q[0]) - sp.diff(A[0], q[1]),
                    ]
                )
            )
        if self.sig.dim == 2:
            return sp.Matrix([tidy(sp.diff(A[1], q[0]) - sp.diff(A[0], q[1]))])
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
