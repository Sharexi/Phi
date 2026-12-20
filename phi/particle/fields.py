"""Fields: the primitive objects of a point-particle world.

Fields exist independently of the particle. The particle carries couplings
(mass, charge), and each field contributes to the dynamics through one of them:

- a conservative or gauge field adds a term to the Lagrangian;
- a dissipative field (a medium) adds a generalized force.

Forces are never declared. They follow from the Euler–Lagrange equations.

Electromagnetism is written in terms of the potentials (φ, A), which are the
primitive. They are expressed in a gauge, handled like any other choice of
description: `ElectromagneticPotential.gauge_transform` moves to another gauge,
and the dynamics do not change.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import sympy as sp

from phi.core.description import Description, DescriptionKind
from phi.core.units import (
    ACCELERATION,
    LENGTH,
    MASS,
    TIME,
    VELOCITY,
    Dimension,
    Quantity,
)
from phi.particle.signature import Signature

GAUGE = DescriptionKind("gauge")

#: Builds a scalar expression from (position, time, parameters).
ScalarBuilder = Callable[[sp.Matrix, sp.Symbol, Mapping[str, sp.Expr]], sp.Expr]
#: Builds a vector expression from (position, time, parameters).
VectorBuilder = Callable[[sp.Matrix, sp.Symbol, Mapping[str, sp.Expr]], sp.Matrix]


@dataclass(frozen=True)
class Contribution:
    """What one field adds to the dynamics."""

    name: str
    lagrangian: sp.Expr
    force: sp.Matrix
    potentials: tuple[sp.Expr, sp.Matrix] | None = None


class Field(ABC):
    """A field in the world.

    Attributes:
        coupling: The particle coupling the field acts through ("mass",
            "charge"), or None for a field that couples directly.
    """

    coupling: str | None = None
    name: str = "field"

    @abstractmethod
    def contribute(self, sig: Signature, couplings: Mapping[str, sp.Symbol]) -> Contribution:
        """Declare parameters in `sig` and return this field's contribution."""

    def _zero_force(self, sig: Signature) -> sp.Matrix:
        return sp.zeros(sig.dim, 1)


def _declare_all(
    sig: Signature, params: Mapping[str, Quantity], dims: Mapping[str, Dimension] | None = None
) -> dict[str, sp.Expr]:
    dims = dims or {}
    return {name: sig.declare(name, qty, dims.get(name)) for name, qty in params.items()}


class UniformGravity(Field):
    """A uniform gravitational field g. Couples through the mass: L = m g·q."""

    coupling = "mass"
    name = "uniform gravity"

    def __init__(self, g: Quantity) -> None:
        self.g = g

    def contribute(self, sig: Signature, couplings: Mapping[str, sp.Symbol]) -> Contribution:
        g = sig.declare("g", self.g, ACCELERATION)
        return Contribution(self.name, couplings["mass"] * g.dot(sig.q), self._zero_force(sig))


class NewtonianGravity(Field):
    """The field of a point mass M at `center`: φ = −GM / |q − center|.

    Couples through the mass: L = −m φ.
    """

    coupling = "mass"
    name = "Newtonian gravity"

    def __init__(self, GM: Quantity, center: Quantity) -> None:
        self.GM = GM
        self.center = center

    def contribute(self, sig: Signature, couplings: Mapping[str, sp.Symbol]) -> Contribution:
        GM = sig.declare("GM", self.GM, LENGTH**3 / TIME**2, positive=True)
        c = sig.declare("c", self.center, LENGTH)
        r = sp.sqrt(sum((sig.q - c).applyfunc(lambda e: e**2)))
        return Contribution(self.name, couplings["mass"] * GM / r, self._zero_force(sig))


class ExternalPotential(Field):
    """A potential energy U(q, t) acting directly on the particle: L = −U.

    Args:
        U: Builder returning U from (position, time, parameters).
        params: Parameters used by `U`, by name.
        name: Label for reports.
    """

    coupling = None

    def __init__(
        self,
        U: ScalarBuilder,
        params: Mapping[str, Quantity] | None = None,
        name: str = "external potential",
    ) -> None:
        self.U = U
        self.params = dict(params or {})
        self.name = name

    def contribute(self, sig: Signature, couplings: Mapping[str, sp.Symbol]) -> Contribution:
        p = _declare_all(sig, self.params)
        return Contribution(self.name, -self.U(sig.q, sig.t, p), self._zero_force(sig))


def HarmonicTrap(k: Quantity, center: Quantity) -> ExternalPotential:
    """An isotropic harmonic trap: U = ½ k |q − center|²."""

    def U(q: sp.Matrix, t: sp.Symbol, p: Mapping[str, sp.Expr]) -> sp.Expr:
        d = q - p["x0"]
        return sp.Rational(1, 2) * p["k"] * d.dot(d)

    return ExternalPotential(U, {"k": k, "x0": center}, name="harmonic trap")


class ElectromagneticPotential(Field):
    """Electromagnetic potentials (φ, A) in a given gauge.

    Couples through the charge: L = −q φ + q v·A. E and B are derived.

    Args:
        phi: Builder for the scalar potential φ.
        A: Builder for the vector potential A.
        params: Parameters used by the builders.
        gauge: The gauge the potentials are written in.
        name: Label for reports.
    """

    coupling = "charge"

    def __init__(
        self,
        phi: ScalarBuilder,
        A: VectorBuilder,
        params: Mapping[str, Quantity] | None = None,
        gauge: Description | None = None,
        name: str = "electromagnetic potential",
    ) -> None:
        self.phi = phi
        self.A = A
        self.params = dict(params or {})
        self.gauge = gauge or Description(GAUGE, "given")
        self.name = name

    def potentials(
        self, sig: Signature, p: Mapping[str, sp.Expr]
    ) -> tuple[sp.Expr, sp.Matrix]:
        phi = sp.sympify(self.phi(sig.q, sig.t, p))
        A = sp.Matrix(self.A(sig.q, sig.t, p))
        if A.shape != (sig.dim, 1):
            raise ValueError(f"A must be a {sig.dim}-vector, got shape {A.shape}.")
        return phi, A

    def contribute(self, sig: Signature, couplings: Mapping[str, sp.Symbol]) -> Contribution:
        p = _declare_all(sig, self.params)
        phi, A = self.potentials(sig, p)
        q = couplings["charge"]
        return Contribution(
            f"{self.name} [{self.gauge.name} gauge]",
            -q * phi + q * sig.v.dot(A),
            self._zero_force(sig),
            potentials=(phi, A),
        )

    def gauge_transform(
        self,
        lam: ScalarBuilder,
        gauge: Description,
        params: Mapping[str, Quantity] | None = None,
    ) -> ElectromagneticPotential:
        """The same field in another gauge: φ → φ − ∂ₜλ, A → A + ∇λ."""
        if gauge.kind != GAUGE:
            raise ValueError(f"{gauge} is not a gauge description.")

        def phi(q: sp.Matrix, t: sp.Symbol, p: Mapping[str, sp.Expr]) -> sp.Expr:
            return self.phi(q, t, p) - sp.diff(lam(q, t, p), t)

        def A(q: sp.Matrix, t: sp.Symbol, p: Mapping[str, sp.Expr]) -> sp.Matrix:
            L = lam(q, t, p)
            return sp.Matrix(self.A(q, t, p)) + sp.Matrix([sp.diff(L, s) for s in q])

        merged = {**self.params, **dict(params or {})}
        return ElectromagneticPotential(phi, A, merged, gauge, self.name)


def UniformElectric(E: Quantity) -> ElectromagneticPotential:
    """A uniform electric field, written as φ = −E·q, A = 0."""

    def phi(q: sp.Matrix, t: sp.Symbol, p: Mapping[str, sp.Expr]) -> sp.Expr:
        return -p["E"].dot(q)

    def A(q: sp.Matrix, t: sp.Symbol, p: Mapping[str, sp.Expr]) -> sp.Matrix:
        return sp.zeros(q.shape[0], 1)

    return ElectromagneticPotential(
        phi, A, {"E": E}, Description(GAUGE, "standard"), "uniform electric field"
    )


def UniformMagnetic(B: Quantity) -> ElectromagneticPotential:
    """A uniform magnetic field in the symmetric gauge.

    In 3D, B is a vector and A = ½ B × q. In 2D, B is a scalar (the component
    out of the plane) and A = ½ B (−y, x).
    """

    def phi(q: sp.Matrix, t: sp.Symbol, p: Mapping[str, sp.Expr]) -> sp.Expr:
        return sp.Integer(0)

    def A(q: sp.Matrix, t: sp.Symbol, p: Mapping[str, sp.Expr]) -> sp.Matrix:
        if q.shape[0] == 3:
            return sp.Rational(1, 2) * p["B"].cross(q)
        if q.shape[0] == 2:
            return sp.Rational(1, 2) * p["B"] * sp.Matrix([-q[1], q[0]])
        raise ValueError("A magnetic field needs a 2D or 3D world.")

    return ElectromagneticPotential(
        phi, A, {"B": B}, Description(GAUGE, "symmetric"), "uniform magnetic field"
    )


def FluxTube(flux: Quantity, center: Quantity) -> ElectromagneticPotential:
    """An infinitely thin solenoid carrying magnetic flux Φ, through `center`.

    In 2D the tube is a point; in 3D it is the line through `center` parallel
    to z. Outside it, B = 0 but A = Φ/(2π) dθ is not exact: its holonomy around
    the tube is Φ. This is the Aharonov–Bohm configuration. The tube itself
    must lie outside the particle's domain (e.g. inside a hole carved out of it).
    """

    def phi(q: sp.Matrix, t: sp.Symbol, p: Mapping[str, sp.Expr]) -> sp.Expr:
        return sp.Integer(0)

    def A(q: sp.Matrix, t: sp.Symbol, p: Mapping[str, sp.Expr]) -> sp.Matrix:
        if q.shape[0] not in (2, 3):
            raise ValueError("A flux tube needs a 2D or 3D world.")
        c = p["x0"]
        dx, dy = q[0] - c[0], q[1] - c[1]
        rho2 = dx**2 + dy**2
        k = p["Phi"] / (2 * sp.pi * rho2)
        comps = [-k * dy, k * dx] + ([sp.Integer(0)] if q.shape[0] == 3 else [])
        return sp.Matrix(comps)

    return ElectromagneticPotential(
        phi, A, {"Phi": flux, "x0": center}, Description(GAUGE, "azimuthal"), "flux tube"
    )


class Medium(Field):
    """A medium moving with uniform velocity u, producing linear drag.

    Dissipative, so it contributes a generalized force: Q = −γ (v − u).
    The medium's velocity picks out a rest frame, which is why it breaks boosts.
    """

    coupling = None
    name = "medium"

    def __init__(self, gamma: Quantity, velocity: Quantity | None = None) -> None:
        self.gamma = gamma
        self.velocity = velocity

    def contribute(self, sig: Signature, couplings: Mapping[str, sp.Symbol]) -> Contribution:
        gamma = sig.declare("gamma", self.gamma, MASS / TIME, positive=True)
        if self.velocity is None:
            u = sp.zeros(sig.dim, 1)
        else:
            u = sig.declare("u", self.velocity, VELOCITY)
        return Contribution(self.name, sp.Integer(0), -gamma * (sig.v - u))


__all__ = [
    "GAUGE",
    "Contribution",
    "ElectromagneticPotential",
    "ExternalPotential",
    "Field",
    "HarmonicTrap",
    "Medium",
    "NewtonianGravity",
    "UniformElectric",
    "UniformGravity",
    "UniformMagnetic",
    "FluxTube",
]
