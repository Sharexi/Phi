"""The dynamics of one rigid body, derived from its Lagrangian.

The configuration of a free rigid body is where its centre of mass is and how
it is turned: Q = E³ × SO(3). A gravitational field pulls on every element of
the body, so its energy is the integral

    V(x, R) = ∫ ρ(y) Φ_g(x + R y) d³y.

If Φ_g is at most quadratic in position this is exact in terms of the mass and
the inertia I alone. With h the traceless part of the tide ∂²Φ_g/∂x∂x,

    V = M Φ_g(x) − ½ tr(h R I Rᵀ) + (a function of time).

**The orientation is kept as a rotation**, not as angles. Motions are written
with the angular velocity Ω in the frame of the body, Ṙ = R Ω×, and the
equations are those of Euler and Poincaré for a Lagrangian L(R, Ω):

    d/dt ∂L/∂Ω = ∂L/∂Ω × Ω − D V,     (D V)ᵢ = d/dε V(R exp(ε eᵢ×)) at ε = 0,

which here is I Ω̇ = IΩ × Ω + torque. Phase space has the momenta p and
Π = ∂L/∂Ω, with the canonical bracket on (x, p) and on (R, Π)

    {f, h} = D f·∂h/∂Π − ∂f/∂Π·D h − Π·(∂f/∂Π × ∂h/∂Π).

Since V is a sum of a part in x and a part in R, the centre moves as a
particle would and the body turns as if its centre were at rest.
"""

from __future__ import annotations

from functools import cached_property
from typing import Any

import numpy as np
import sympy as sp

from phi.body.body import INERTIA, Body
from phi.core.description import Description
from phi.core.euclidean import frame as make_frame
from phi.core.refusal import refuse
from phi.core.units import DIMENSIONLESS, ENERGY, MASS, TIME, DimensionError, Quantity, dimension_of
from phi.mechanics.branches import tidy
from phi.particle.fields import Field
from phi.particle.theory import Theory
from phi.particle.world import World


def hat(w: sp.Matrix) -> sp.Matrix:
    """The matrix of u ↦ w × u."""
    return sp.Matrix([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


class BodyWorld:
    """One rigid body in space, acted on by gravitational fields.

    A field must reach the body through its mass and be at most quadratic in
    position. Walls and other bodies would need contact, which is not
    supported yet.
    """

    def __init__(self, body: Body, frame: Description | None = None) -> None:
        if not isinstance(body, Body):
            raise TypeError(f"Expected a Body, got {type(body).__name__}.")
        self.body = body
        self.frame = frame or make_frame("inertial")
        self.fields: list[Field] = []

    def add(self, field: Field) -> BodyWorld:
        """Add a field. Returns the world, so calls can be chained."""
        if not isinstance(field, Field):
            raise TypeError(f"Expected a Field, got {type(field).__name__}.")
        if field.coupling != "gravitational":
            raise refuse("unsupported", field.name, "it must act on every element of the body, and only mass is spread "
                         "over a body so far", expected="gravitational", found=field.coupling)
        self.fields.append(field)
        return self

    def theory(self) -> BodyTheory:
        return BodyTheory(self)


class BodyTheory:
    """The symbolic dynamics of a rigid body.

    Attributes:
        centre: The theory of the centre of mass: a particle with the whole mass.
        R: The orientation, a matrix of symbols r_11 … r_33 (a rotation: R Rᵀ = 1).
        Omega: Angular velocity in the frame of the body.
        Pi: Angular momentum in the frame of the body, as a momentum coordinate.
        second_moment: S = ∫ρ y yᵀ about the centre, in the frame of the body.
        inertia: I = tr(S) 1 − S.
    """

    def __init__(self, world: BodyWorld) -> None:
        self.body = world.body
        particle = World(3, frame=world.frame)
        particle.particle(Quantity(self.body.mass, MASS))
        for f in world.fields:
            particle.add(f)
        self.centre: Theory = particle.theory()
        sig = self.sig = self.centre.sig
        self.mass = self.centre.mass
        self.R = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"r_{i + 1}{j + 1}", real=True))
        self.Omega = sp.Matrix(sp.symbols("Omega_1:4", real=True))
        self.Pi = sp.Matrix(sp.symbols("Pi_1:4", real=True))
        self.p = sp.Matrix(sp.symbols("p_x p_y p_z", real=True))
        self.dims = {**{s: DIMENSIONLESS for s in self.R}, **{s: TIME**-1 for s in self.Omega},
                     **{s: INERTIA / TIME for s in self.Pi}}
        value = self.body.second_moment
        if (value - np.diag(np.diag(value))).any():
            Body._not_too_thin(self.body._principal_second[0])
        # Second moments, not moments of inertia: in a thin body I₁ − I₂ = S₂ − S₁ would be lost in the rounding of I.
        S = {(i, j): sig.declare(f"S_{i + 1}{j + 1}", Quantity(value[i, j], INERTIA), positive=i == j)
             if value[i, j] else sp.Integer(0) for i in range(3) for j in range(i, 3)}
        self.second_moment = sp.Matrix(3, 3, lambda i, j: S[min(i, j), max(i, j)])
        self.inertia = sp.Matrix(3, 3, lambda i, j: -self.second_moment[i, j] if i != j else
                                 sum((S[k, k] for k in range(3) if k != i), sp.Integer(0)))

    # -- the field over the body -----------------------------------------

    @cached_property
    def potential(self) -> sp.Expr:
        """Φ_g at the centre, an energy per mass."""
        return sum((-c.lagrangian for c in self.centre.contributions), sp.Integer(0)) / self.mass

    @cached_property
    def tide(self) -> sp.Matrix:
        """The traceless part of ∂²Φ_g/∂x∂x: what turns a body. A function of time alone."""
        x = self.sig.q
        for c in self.centre.contributions:
            phi = self._expanded(c.lagrangian / self.mass)
            degree = sp.Poly(phi, *x).total_degree() if phi.is_polynomial(*x) else None
            if degree is None or degree > 2:
                raise refuse("unsupported", c.name, "the force on a body is exact only for a potential at most quadratic in "
                             "position; others depend on more than mass and inertia", expected="degree <= 2",
                             found=degree if degree is not None else "not a polynomial")
        H = sp.hessian(self._expanded(self.potential), list(x))
        return (H - H.trace() / 3 * sp.eye(3)).applyfunc(tidy)

    def _expanded(self, f: sp.Expr) -> sp.Expr:
        """f as a polynomial in the position. Powers like e^(a + b) stay whole: apart they may overflow."""
        f = sp.expand(f, power_exp=False)
        return f if f.is_polynomial(*self.sig.q) else sp.expand(sp.cancel(sp.together(f)), power_exp=False)

    # -- descriptors -----------------------------------------------------

    @cached_property
    def turning_potential(self) -> sp.Expr:
        """The part of V that depends on the orientation, −½ tr(h R I Rᵀ) = ½ tr(h R S Rᵀ)."""
        if self.round:
            return sp.Integer(0)  # R I Rᵀ = I, and h has no trace
        return sp.Rational(1, 2) * (self.tide * self.R * self.second_moment * self.R.T).trace()

    @property
    def round(self) -> bool:
        """Whether the three moments of inertia are equal: no tide turns such a body."""
        return len(self.body.free_axes) == 3

    @property
    def lagrangian(self) -> sp.Expr:
        return self.centre.lagrangian + self.turning_lagrangian

    @cached_property
    def turning_lagrangian(self) -> sp.Expr:
        return sp.Rational(1, 2) * self.Omega.dot(self.inertia * self.Omega) - self.turning_potential

    @cached_property
    def turning_energy(self) -> sp.Expr:
        """½ Ω·IΩ plus the potential of the orientation, in (R, Ω)."""
        return sp.Rational(1, 2) * self.Omega.dot(self.inertia * self.Omega) + self.turning_potential

    @cached_property
    def spin(self) -> sp.Matrix:
        """Angular momentum about the centre, in space: R I Ω."""
        return self.R * self.inertia * self.Omega

    def to_phase_space(self, f: Any) -> Any:
        """v → p/M, Ω → I⁻¹ Π."""
        swap = {**dict(zip(self.sig.v, self.p / self.mass)), **dict(zip(self.Omega, self.inertia.inv() * self.Pi))}
        return f.subs(swap, simultaneous=True)

    @cached_property
    def hamiltonian(self) -> sp.Expr:
        return self.to_phase_space(self.centre.energy_function + self.turning_energy)

    def turned(self, f: sp.Expr) -> sp.Matrix:
        """D f: the change of f when the body turns about its own axes, d/dε f(R exp(ε eᵢ×))."""
        out = []
        for i in range(3):
            step = self.R * hat(sp.eye(3)[:, i])
            out.append(sum((sp.diff(f, r) * d for r, d in zip(self.R, step)), sp.Integer(0)))
        return sp.Matrix(out)

    def bracket(self, f: sp.Expr, h: sp.Expr) -> sp.Expr:
        """The Poisson bracket on T*(E³ × SO(3)), in (x, p, R, Π)."""
        def by(g: sp.Expr, xs: sp.Matrix) -> sp.Matrix:
            return sp.Matrix([sp.diff(g, x) for x in xs])

        fP, hP = by(f, self.Pi), by(h, self.Pi)
        return (by(f, self.sig.q).dot(by(h, self.p)) - by(f, self.p).dot(by(h, self.sig.q))
                + self.turned(f).dot(hP) - fP.dot(self.turned(h)) - self.Pi.dot(fP.cross(hP)))

    # -- equations of motion ---------------------------------------------

    @cached_property
    def torque(self) -> sp.Matrix:
        """The torque of the fields about the centre, in the frame of the body."""
        return (-self.turned(self.turning_potential)).applyfunc(lambda x: sp.expand(x, power_exp=False))

    @property
    def torque_in_space(self) -> sp.Matrix:
        return self.R * self.torque

    @cached_property
    def angular_acceleration(self) -> sp.Matrix:
        """Ω̇ from the Euler–Poincaré equations of the Lagrangian."""
        L = self.turning_lagrangian
        momentum = sp.Matrix([sp.diff(L, w) for w in self.Omega])
        metric = momentum.jacobian(self.Omega)
        # Expanded, so that S₃ − S₃ cancels as a formula and not as rounded numbers.
        return metric.inv() * (momentum.cross(self.Omega) + self.turned(L)).applyfunc(lambda x: sp.expand(x, power_exp=False))

    def time_derivative(self, f: sp.Expr) -> sp.Expr:
        """d/dt along the motion, of a function of (t, x, v, R, Ω)."""
        turning = self.R * hat(self.Omega)
        return (self.centre.time_derivative(f) + sum((sp.diff(f, r) * d for r, d in zip(self.R, turning)), sp.Integer(0))
                + sum((sp.diff(f, w) * a for w, a in zip(self.Omega, self.angular_acceleration)), sp.Integer(0)))

    def check_units(self) -> dict[str, str]:
        """Every term of the energy has the dimension of energy. Raises `DimensionError` otherwise."""
        self.centre.check_units()
        dims = {**self.sig.dims, **self.dims}
        out = {}
        for name, f in (("centre", self.centre.energy_function), ("turning", self.turning_energy)):
            d = dimension_of(f, dims)
            if d != ENERGY:
                raise DimensionError(f"The energy of the {name} has dimension [{d}], expected [{ENERGY}].")
            out[name] = str(d)
        return out

    def numeric(self, expr: Any) -> Any:
        """Compile an expression into f(t, x, v, R, Ω)."""
        args = (self.sig.t, *self.sig.q, *self.sig.v, *self.R, *self.Omega)
        f = sp.lambdify(args, self.sig.substitute(sp.sympify(expr)), "numpy")
        return lambda t, x, v, R, W: np.asarray(f(t, *x, *v, *np.asarray(R).reshape(-1), *W), dtype=float)
