"""Classical mechanics on a configuration manifold, in Lagrangian and Hamiltonian form.

A mechanical system has a configuration manifold Q with coordinates q, the
tangent bundle TQ (positions and velocities), and the cotangent bundle T*Q
(positions and momenta, phase space). Two descriptors live on these spaces:

- a Lagrangian L(t, q, v) on TQ, possibly with a generalized force Q(t, q, v);
- a Hamiltonian H(t, q, p) on T*Q.

They are related by the **Legendre map**, the fibre derivative p = ∂L/∂v,
which is one more transition map between descriptions. In the classical layer
neither function is the physics; the flow, equivalently the equations of
motion, is (`docs/design/language.md` §6.4).

For a natural system the kinetic metric g is the Hessian ∂²L/∂v∂v. It is kept
explicit, so momenta are covectors and are lowered from velocities by g.

Phase space carries the canonical Poisson bracket

    {f, h} = Σₐ (∂f/∂qₐ ∂h/∂pₐ − ∂f/∂pₐ ∂h/∂qₐ),

so that a quantity C is conserved by the Hamiltonian flow iff
∂C/∂t + {C, H} = 0, and C generates the flow δq = ∂C/∂p, δp = −∂C/∂q.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import sympy as sp

from phi.mechanics.branches import per_branch, simplify, tidy


@dataclass(frozen=True, eq=False)
class PhaseSpace:
    """Coordinates of TQ and T*Q for a configuration manifold of dimension n.

    Attributes:
        t: Time.
        q: Coordinates, column of n symbols.
        v: Velocities (fibre coordinates of TQ).
        p: Momenta (fibre coordinates of T*Q).
    """

    t: sp.Symbol
    q: sp.Matrix
    v: sp.Matrix
    p: sp.Matrix

    @property
    def n(self) -> int:
        return self.q.shape[0]

    @classmethod
    def from_coordinates(cls, t: sp.Symbol, q: sp.Matrix, v: sp.Matrix) -> PhaseSpace:
        """Momentum symbols p_<name> are created to match the velocity symbols v_<name>."""
        names = [str(s).removeprefix("v_") for s in v]
        p = sp.Matrix([sp.Symbol(f"p_{n}", real=True) for n in names])
        return cls(t, q, v, p)


def grad(f: sp.Expr, xs: sp.Matrix) -> sp.Matrix:
    return sp.Matrix([sp.diff(f, x) for x in xs])


class Lagrangian:
    """A Lagrangian descriptor L(t, q, v) with an optional generalized force Q(t, q, v)."""

    def __init__(self, space: PhaseSpace, L: sp.Expr, force: sp.Matrix | None = None,
                 acceleration: sp.Matrix | None = None) -> None:
        """`acceleration` may be given when q̈ is already known; otherwise it is derived from L."""
        self.space = space
        self.L = sp.sympify(L)
        if acceleration is not None:
            self.__dict__["acceleration"] = acceleration  # fills the cached property
        self.force = force if force is not None else sp.zeros(space.n, 1)

    @cached_property
    def momentum(self) -> sp.Matrix:
        """p = ∂L/∂v, the fibre derivative (as functions on TQ)."""
        return grad(self.L, self.space.v)

    @cached_property
    def metric(self) -> sp.Matrix:
        """The kinetic metric g = ∂²L/∂v∂v."""
        return tidy(self.momentum.jacobian(self.space.v))

    @cached_property
    def energy(self) -> sp.Expr:
        """The energy function h = v·∂L/∂v − L on TQ."""
        return tidy(self.space.v.dot(self.momentum) - self.L)

    @cached_property
    def acceleration(self) -> sp.Matrix:
        """q̈ from d/dt(∂L/∂v) − ∂L/∂q = Q."""
        s = self.space
        g = self.metric
        if g.det() == 0:
            raise ValueError("The Lagrangian is degenerate: its kinetic metric is singular.")

        def solve(L: sp.Expr, force: sp.Matrix) -> sp.Matrix:
            p = grad(L, s.v)
            return simplify(g.LUsolve(force + grad(L, s.q) - p.jacobian(s.q) * s.v - sp.diff(p, s.t)))

        return per_branch(solve, self.L, self.force)

    def time_derivative(self, f: sp.Expr) -> sp.Expr:
        """d/dt along the motion on TQ."""
        s = self.space
        return sp.diff(f, s.t) + grad(f, s.q).dot(s.v) + grad(f, s.v).dot(self.acceleration)

    @cached_property
    def legendre(self) -> tuple[sp.Matrix, sp.Matrix]:
        """The Legendre map and its inverse: (p as a function of v, v as a function of p)."""
        s = self.space
        sol = sp.solve(list(self.momentum - s.p), list(s.v), dict=True)
        if len(sol) != 1:
            raise ValueError("The Legendre map is not invertible for this Lagrangian.")
        v_of_p = sp.Matrix([tidy(sol[0][vi]) for vi in s.v])
        return self.momentum, v_of_p

    def to_phase_space(self, f: sp.Expr) -> sp.Expr:
        """Express a function on TQ as a function on T*Q (substitute v = v(p))."""
        _, v_of_p = self.legendre
        return tidy(sp.sympify(f).subs(dict(zip(self.space.v, v_of_p)), simultaneous=True))

    def hamiltonian(self) -> Hamiltonian:
        """The Hamiltonian descriptor obtained by the Legendre transform. The generalized force is carried along."""
        return Hamiltonian(self.space, self.to_phase_space(self.energy),
                           self.force.applyfunc(self.to_phase_space))


class Hamiltonian:
    """A Hamiltonian descriptor H(t, q, p), with an optional generalized force (non-symplectic part)."""

    def __init__(self, space: PhaseSpace, H: sp.Expr, force: sp.Matrix | None = None) -> None:
        self.space = space
        self.H = sp.sympify(H)
        self.force = force if force is not None else sp.zeros(space.n, 1)

    def poisson(self, f: sp.Expr, h: sp.Expr) -> sp.Expr:
        return poisson(f, h, self.space)

    @cached_property
    def flow(self) -> tuple[sp.Matrix, sp.Matrix]:
        """Hamilton's equations: q̇ = ∂H/∂p, ṗ = −∂H/∂q + Q."""
        s = self.space
        return grad(self.H, s.p), -grad(self.H, s.q) + self.force

    def time_derivative(self, f: sp.Expr) -> sp.Expr:
        """d/dt along the flow on T*Q: ∂f/∂t + {f, H} + Q·∂f/∂p."""
        s = self.space
        return sp.diff(f, s.t) + self.poisson(f, self.H) + grad(f, s.p).dot(self.force)

    def generated_flow(self, C: sp.Expr) -> tuple[sp.Matrix, sp.Matrix]:
        """The infinitesimal canonical transformation generated by C: δq = ∂C/∂p, δp = −∂C/∂q."""
        s = self.space
        return grad(C, s.p), -grad(C, s.q)


def poisson(f: sp.Expr, h: sp.Expr, space: PhaseSpace) -> sp.Expr:
    """The canonical Poisson bracket {f, h}."""
    return sum(
        (sp.diff(f, qa) * sp.diff(h, pa) - sp.diff(f, pa) * sp.diff(h, qa) for qa, pa in zip(space.q, space.p)),
        sp.Integer(0),
    )
