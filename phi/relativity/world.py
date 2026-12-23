"""A charged particle in an electromagnetic field, in flat spacetime.

The potential is a 1-form, A_μ = (−φ/c, A), and the action of a world line is

    S = −m c ∫ √(−dx·dx) + e ∫ A_μ dx^μ.

It does not mention a parameter along the line: how a world line is
parametrized is a choice of description, like a gauge. In phase space this
shows as a constraint instead of an energy that drives the motion,

    (p − eA)² + m²c² = 0,

and each parametrization is one way of following it. Two are offered. With
proper time, m dU^μ/dτ = e F^μ_ν U^ν with F = dA. With the time of a frame, a
Lagrangian L(t, x, v) = −m c² √(1 − v²/c²) − eφ + e v·A for the manifold
formulation of `phi.mechanics`. Both give the same world line.
"""

from __future__ import annotations

from functools import cached_property
from types import SimpleNamespace
from typing import Any

import numpy as np
import sympy as sp

from phi.core.description import Description
from phi.core.euclidean import frame as make_frame
from phi.core.refusal import refuse
from phi.core.units import ACTION, CHARGE, ENERGY, LENGTH, MASS, TIME, VELOCITY, DimensionError, Quantity, dimension_of
from phi.mechanics.branches import tidy
from phi.mechanics.core import Lagrangian, PhaseSpace
from phi.particle.fields import Field
from phi.particle.signature import Signature
from phi.particle.world import Particle
from phi.relativity.spacetime import SPEED_OF_LIGHT, Spacetime

#: Why a coupling of the Newtonian layer has no place here.
NO_PARENT = {
    "gravitational": "a Newtonian gravitational field acts at once everywhere and is not a field on flat spacetime; "
                     "relativistic gravity curves spacetime",
    "potential": "a potential energy U(x) is not covariant: nothing says how it looks from another frame",
    "drag": "a drag force needs the relativistic state of the medium, which is not described yet",
}


class RelativisticWorld:
    """Flat spacetime with electromagnetic fields and one particle without spin.

    A particle with spin moves in a field according to its magnetic moment,
    which is not described yet; free, it is a point of its orbit (`Orbit`).
    """

    def __init__(self, dim: int = 3, c: Quantity = SPEED_OF_LIGHT, frame: Description | None = None) -> None:
        self.spacetime = Spacetime(dim, c)
        self.frame = frame or make_frame("inertial")
        self.fields: list[Field] = []
        self._particle: Particle | None = None

    @property
    def dim(self) -> int:
        return self.spacetime.dim

    def particle(self, mass: Quantity, charge: Quantity | None = None) -> Particle:
        """Place the particle. This world holds exactly one, and it must have mass."""
        if self._particle is not None:
            raise ValueError("This world already has its particle.")
        self._particle = Particle(mass, charge)
        return self._particle

    def add(self, field: Field) -> RelativisticWorld:
        """Add an electromagnetic field. Returns the world, so calls can be chained."""
        if not isinstance(field, Field):
            raise refuse("unsupported", type(field).__name__, "relativistic particles cannot act on each other at a distance: "
                         "a field with its own dynamics must carry the action (no-interaction theorem)")
        if field.coupling != "electromagnetic":
            raise refuse("unsupported", field.name, NO_PARENT[field.coupling], expected="electromagnetic", found=field.coupling)
        self.fields.append(field)
        return self

    def theory(self) -> RelativisticTheory:
        if self._particle is None:
            raise ValueError("Place the particle with RelativisticWorld.particle(...) first.")
        if self.fields and self._particle.charge is None:
            raise ValueError("An electromagnetic field acts on a charge; give the particle one (0 C is allowed).")
        return RelativisticTheory(self)


class RelativisticTheory:
    """The symbolic dynamics of a charged particle in spacetime.

    Attributes:
        sig: Symbols, with time t and position q of a frame. Events are x^μ = (ct, q).
        U: Symbols of the four-velocity U^μ = dx^μ/dτ, with U² = −c².
        A: The potential 1-form A_μ, as functions of (t, q).
    """

    def __init__(self, world: RelativisticWorld) -> None:
        self.world = world
        self.spacetime = world.spacetime
        sig = self.sig = Signature(world.dim, world.frame)
        self.mass = sig.declare("m", world._particle.mass, MASS, positive=True)
        charge = world._particle.charge
        self.charge = sp.Integer(0) if charge is None else sig.declare("q", charge, CHARGE)
        phi, A = sp.Integer(0), sp.zeros(world.dim, 1)
        self.contributions = []
        for field in world.fields:
            part = field.contribute(sig, {"mass": self.mass, "charge": self.charge})
            self.contributions.append(part)
            phi, A = phi + part.potentials[0], A + part.potentials[1]
        if sp.Matrix([phi, *A]).has(sp.Abs, sp.sign, sp.Heaviside):
            raise refuse("unsupported", "electromagnetic field", "fields that switch or jump are not supported in spacetime yet")
        # Last, so that all other names are those of the Newtonian world this one tends to.
        self.c = sig.declare("c", world.spacetime.c, VELOCITY, positive=True)
        self.phi, self.vector_potential = phi, A
        self.A = sp.Matrix([-phi / self.c, *A])
        self.U = sp.Matrix(sp.symbols(f"U_0:{world.dim + 1}", real=True))
        self.metric = self.spacetime.metric
        self.dims = {**sig.dims, **{u: VELOCITY for u in self.U}}

    @property
    def event(self) -> sp.Matrix:
        return sp.Matrix([self.c * self.sig.t, *self.sig.q])

    def partial(self, f: sp.Expr, mu: int) -> sp.Expr:
        """∂f/∂x^μ of a function on spacetime."""
        return sp.diff(f, self.sig.t) / self.c if mu == 0 else sp.diff(f, self.sig.q[mu - 1])

    @cached_property
    def F(self) -> sp.Matrix:
        """The field 2-form F = dA, F_μν = ∂_μ A_ν − ∂_ν A_μ. It does not depend on the gauge."""
        return self.exterior_derivative(self.A)

    def field_of(self, k: int) -> sp.Matrix:
        """The 2-form of the k-th field alone."""
        phi, A = self.contributions[k].potentials
        return self.exterior_derivative(sp.Matrix([-phi / self.c, *A]))

    def exterior_derivative(self, A: sp.Matrix) -> sp.Matrix:
        n = self.sig.dim + 1
        out = sp.zeros(n, n)
        for i in range(n):
            for j in range(i + 1, n):
                out[i, j] = tidy(self.partial(A[j], i) - self.partial(A[i], j))
                out[j, i] = -out[i, j]
        return out

    @property
    def electric_field(self) -> sp.Matrix:
        """E of this frame, E_i = c F_i0."""
        return sp.Matrix([tidy(self.c * self.F[i, 0]) for i in range(1, self.sig.dim + 1)])

    @property
    def magnetic_field(self) -> sp.Matrix:
        """B of this frame: a vector in 3D, one component in 2D."""
        F = self.F
        if self.sig.dim == 3:
            return sp.Matrix([F[2, 3], F[3, 1], F[1, 2]])
        return sp.Matrix([F[1, 2]]) if self.sig.dim == 2 else sp.zeros(0, 1)

    @property
    def field_invariants(self) -> dict[str, sp.Expr]:
        """What all frames agree on: ½F_μνF^μν = B² − E²/c², and in 3D also E·B."""
        g, F = self.metric, self.F
        out = {"B^2 - E^2/c^2": tidy(-(F * g * F * g).trace() / 2)}
        if self.sig.dim == 3:
            out["E.B"] = tidy(self.electric_field.dot(self.magnetic_field))
        return out

    # -- proper time -----------------------------------------------------

    @cached_property
    def acceleration(self) -> sp.Matrix:
        """dU^μ/dτ = (e/m) F^μ_ν U^ν."""
        return self.charge / self.mass * self.metric * self.F * self.U

    def time_derivative(self, f: sp.Expr) -> sp.Expr:
        """d/dτ of a function of (t, q, U)."""
        n = self.sig.dim + 1
        return (sum((self.partial(f, k) * self.U[k] for k in range(n)), sp.Integer(0))
                + sum((sp.diff(f, u) * a for u, a in zip(self.U, self.acceleration)), sp.Integer(0)))

    @property
    def momentum(self) -> sp.Matrix:
        """The canonical momentum p_μ = m U_μ + e A_μ, a covector. It depends on the gauge; m U_μ does not."""
        return self.mass * self.metric * self.U + self.charge * self.A

    @cached_property
    def hamiltonian_constraint(self) -> tuple[sp.Expr, sp.Matrix]:
        """((p − eA)² + m²c²)/2m, zero on every motion, with its momenta. Its flow is the motion in proper time."""
        p = sp.Matrix(sp.symbols(f"p_0:{self.sig.dim + 1}", real=True))
        k = p - self.charge * self.A
        return ((k.T * self.metric * k)[0] + self.mass**2 * self.c**2) / (2 * self.mass), p

    # -- the time of a frame ---------------------------------------------

    @cached_property
    def lagrangian(self) -> sp.Expr:
        """L(t, q, v), with the time of the frame as parameter."""
        v = self.sig.v
        return (-self.mass * self.c**2 * sp.sqrt(1 - v.dot(v) / self.c**2) - self.charge * self.phi
                + self.charge * v.dot(self.vector_potential))

    @cached_property
    def acceleration_in_frame(self) -> sp.Matrix:
        """d²q/dt² = √(1 − v²/c²) (f − v (v·f)/c²)/m, with the Lorentz force f."""
        v, F = self.sig.v, self.F
        W = sp.Matrix([self.c, *v])  # dx^μ/dt
        force = self.charge * (F * W)[1:, :]
        return sp.sqrt(1 - v.dot(v) / self.c**2) * (force - v * v.dot(force) / self.c**2) / self.mass

    def in_frame(self) -> Lagrangian:
        """The Lagrangian descriptor of `phi.mechanics` for this frame's time."""
        space = PhaseSpace.from_coordinates(self.sig.t, self.sig.q, self.sig.v)
        return Lagrangian(space, self.lagrangian, acceleration=self.acceleration_in_frame)

    # -- checks and numbers ----------------------------------------------

    def check_units(self) -> dict[str, str]:
        d = dimension_of(self.lagrangian, self.dims)
        if d != ENERGY:
            raise DimensionError(f"The Lagrangian has dimension [{d}], expected [{ENERGY}].")
        action = dimension_of(sp.Matrix([p * x for p, x in zip(self.momentum, self.event)]), self.dims)
        if action != ACTION:
            raise DimensionError(f"p_μ x^μ has dimension [{action}], expected [{ACTION}].")
        return {"lagrangian": str(d), "p_mu x^mu": str(action)}

    def numeric(self, expr: Any) -> Any:
        """Compile an expression into f(event, U)."""
        args = (self.sig.t, *self.sig.q, *self.U)
        f = sp.lambdify(args, self.sig.substitute(sp.sympify(expr)), "numpy")
        c = float(self.spacetime.c.value)
        return lambda x, U: np.asarray(f(x[0] / c, *x[1:], *U), dtype=float)

    def along(self, parameter: str) -> Any:
        """The motion in the form the solver of `phi.particle` reads, along "proper time" or the "frame time".

        The variables are the position and u = dx/dτ in space. U⁰ = √(c² + u²)
        carries no information, and next to it everyday speeds would be lost in
        rounding. The other clock comes along as a last coordinate, as a length:
        ct along proper time, cτ along the time of the frame. Its errors are
        judged apart.
        """
        d, c, sig0 = self.sig.dim, self.c, self.sig
        x = sp.Matrix([*sig0.q, sp.Symbol("other_clock", real=True)])
        u = sp.Matrix([*self.U[1:, :], sp.Symbol("_rest", real=True)])
        clock = sp.Symbol("parameter", real=True)
        gamma = sp.sqrt(1 + (self.U[1:, :].T * self.U[1:, :])[0] / c**2)
        proper = {"proper time": True, "frame time": False}[parameter]
        time = x[d] / c if proper else clock
        per = sp.Integer(1) if proper else 1 / gamma  # dτ / d(parameter)
        push = (self.charge / self.mass * self.F * sp.Matrix([gamma * c, *self.U[1:, :]]))[1:, :]
        a = sp.Matrix([*(per * push), 0]).subs(sig0.t, time)
        flow = sp.Matrix([*(per * self.U[1:, :]), c * gamma if proper else c / gamma])
        sig = SimpleNamespace(t=clock, q=x, v=u, dim=d + 1, domain=None, frame=sig0.frame, values=sig0.values,
                              substitute=sig0.substitute,
                              dims={**sig0.dims, clock: TIME, **{s: LENGTH for s in x}, **{s: VELOCITY for s in u}})

        def compiled(m: sp.Matrix) -> Any:
            f = sp.lambdify((clock, *x, *u), list(sig.substitute(m)), "numpy", cse=True)

            def call(t: Any, q: Any, v: Any) -> np.ndarray:
                out = f(t, *q, *v)
                if np.ndim(t) == 0:
                    return np.array(out, dtype=float)
                return np.array(np.broadcast_arrays(*out, np.asarray(t, dtype=float))[:-1], dtype=float)
            return call

        return SimpleNamespace(sig=sig, acceleration=a, flow=flow, flow_function=compiled(flow), acceleration_function=compiled(a),
                               lagrangian=sp.Integer(0), kinetic_metric=sp.eye(d + 1), groups=(slice(0, d), slice(d, d + 1)))
