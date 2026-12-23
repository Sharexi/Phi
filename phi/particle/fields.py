"""Fields and couplings: how a point particle meets the world.

The world contains **fields**: objects defined on space and time, written as
expressions of Phi's IR in the field point X and time T. They exist whether or
not a particle is there. A particle meets them through a **coupling**, and the
kernel has exactly four:

=================  ====================  ==========================================
coupling           fields                contribution
=================  ====================  ==========================================
gravitational      Φ_g  (energy / mass)  L = −m Φ_g(q)
potential          U    (energy)         L = −U(q)
electromagnetic    φ, A                  L = −e φ(q) + e v·A(q)
drag               u    (velocity), γ    Q = −γ (v − u(q))   (generalized force)
=================  ====================  ==========================================

Each coupling evaluates its fields at the particle (X ↦ q). Forces are never
declared: they follow from the Euler–Lagrange equations with generalized forces.

Every named field (`UniformGravity`, `FluxTube`, ...) is a **definition** in
`phi.particle.library`: data, carried by IR documents so that a model can
unfold any name into kernel terms. Potentials are descriptors (§6.4 of
`docs/design/language.md`): Φ_g is defined up to a constant and (φ, A) up to a
gauge transformation, which `gauge_transform` performs with the kernel's own
operators, A → A + grad λ, φ → φ − ∂ₜλ.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from functools import cached_property

import sympy as sp

from phi.core.description import Description, DescriptionKind
from phi.core.refusal import refuse
from phi.core.units import (
    ENERGY,
    LENGTH,
    MASS as MASS_DIM,
    TIME,
    VELOCITY,
    ELECTRIC_POTENTIAL,
    MAGNETIC_FIELD,
    Dimension,
    Quantity,
)
from phi.ir import expr as E
from phi.ir.definitions import COUPLINGS
from phi.ir.expr import CHARGE, MASS, Q, T, V, X, Node, Type, infer
from phi.particle.signature import Signature

GAUGE = DescriptionKind("gauge")

#: A builder receives (field point, time, parameters) as IR nodes and returns an IR node.
Builder = Callable[[Node, Node, Mapping[str, Node]], Node]

#: Which fields each coupling reads, with their kind and dimension.
FIELD_SLOTS: dict[str, dict[str, tuple[str, Dimension]]] = {
    "gravitational": {"Phi_g": ("scalar", ENERGY / MASS_DIM)},
    "potential": {"U": ("scalar", ENERGY)},
    "electromagnetic": {"phi": ("scalar", ELECTRIC_POTENTIAL), "A": ("vector", MAGNETIC_FIELD * LENGTH)},
    "drag": {"u": ("vector", VELOCITY)},
}
#: Which particle coupling constant each coupling needs.
NEEDS = {"gravitational": "mass", "potential": None, "electromagnetic": "charge", "drag": None}


@dataclass(frozen=True)
class Contribution:
    """What one field adds to the dynamics, expanded in Cartesian components."""

    name: str
    lagrangian: sp.Expr
    force: sp.Matrix
    potentials: tuple[sp.Expr, sp.Matrix] | None = None
    params: Mapping[str, object] | None = None  # parameter name -> declared symbol (or column of symbols)


def distinct_names(names: Iterable[str]) -> list[str]:
    """Names made unique by numbering repeats: g, g → g, g (2). Two fields may be of the same kind."""
    out: list[str] = []
    for name in names:
        candidate, k = name, 2
        while candidate in out:
            candidate, k = f"{name} ({k})", k + 1
        out.append(candidate)
    return out


@dataclass(frozen=True, eq=False)
class Field:
    """Fields in the world, and the kernel coupling through which the particle feels them.

    Attributes:
        name: Label for reports.
        definition: The definition it instantiates (see `phi.particle.library`), or "inline".
        coupling: One of the kernel couplings: "gravitational", "potential",
            "electromagnetic", "drag".
        params: Parameter values by name.
        fields: World fields by slot name, as expressions in X (field point) and T.
        points: Names of parameters that are positions (points).
        positive: Names of scalar parameters known to be positive.
        gauge: For potentials, the gauge they are written in.
    """

    name: str
    definition: str
    coupling: str
    params: Mapping[str, Quantity]
    fields: Mapping[str, Node]
    points: frozenset[str] = frozenset()
    positive: frozenset[str] = frozenset()
    gauge: Description | None = None

    def __post_init__(self) -> None:
        if self.coupling not in COUPLINGS:
            raise ValueError(f"Unknown coupling {self.coupling!r}; the kernel has {COUPLINGS}.")
        object.__setattr__(self, "params", dict(self.params))
        object.__setattr__(self, "fields", dict(self.fields))
        object.__setattr__(self, "points", frozenset(self.points))
        object.__setattr__(self, "positive", frozenset(self.positive))
        reserved = sorted(set(self.params) & set(E.BASE_TYPES))
        if reserved:
            raise refuse("malformed", self.name, "a parameter cannot have the name of a symbol of the language", found=reserved,
                         remedy="rename it")
        slots = FIELD_SLOTS[self.coupling]
        unknown = set(self.fields) - set(slots)
        if unknown:
            raise ValueError(f"{self.name}: the {self.coupling} coupling has no fields {sorted(unknown)}.")
        if self.coupling == "drag" and "gamma" not in self.params:
            raise ValueError("The drag coupling needs a parameter 'gamma'.")
        types = self.types()
        for slot, node in self.fields.items():
            if E.symbols(node) & {"q", "v"}:
                raise E.IRTypeError(f"{self.name}: a field lives on space; write it in X and T, not in q or v.")
            ty = infer(node, types, check_dimensions=False)  # kinds now; dimensions in check_types / check_units
            if ty.kind != slots[slot][0]:
                raise E.IRTypeError(f"{self.name}: field {slot} must be a {slots[slot][0]}, got a {ty.kind}.")

    # -- types -----------------------------------------------------------

    def types(self) -> dict[str, Type]:
        out = dict(E.BASE_TYPES)
        for name, qty in self.params.items():
            kind = "scalar" if qty.shape == () else ("point" if name in self.points else "vector")
            out[name] = Type(kind, qty.dimension)
        return out

    def check_types(self) -> None:
        """Full type check of every field, dimensions included."""
        for slot, node in self.fields.items():
            ty = infer(node, self.types(), check_dimensions=True)
            want = FIELD_SLOTS[self.coupling][slot][1]
            if ty.dimension != want:
                raise E.DimensionError(f"{self.name}: field {slot} has dimension [{ty.dimension}], expected [{want}].")

    @property
    def couples_through(self) -> str | None:
        """The particle coupling constant this field needs ("mass", "charge" or None)."""
        return NEEDS[self.coupling]

    # -- the coupling, as IR -------------------------------------------

    def at_particle(self, slot: str) -> Node | None:
        """A field evaluated at the particle: X ↦ q."""
        node = self.fields.get(slot)
        return None if node is None else E.substitute(node, {"x": Q})

    @cached_property
    def lagrangian(self) -> Node | None:
        c = self.coupling
        if c == "gravitational":
            return -MASS * self.at_particle("Phi_g")
        if c == "potential":
            return -self.at_particle("U")
        if c == "electromagnetic":
            terms = []
            if "phi" in self.fields:
                terms.append(-CHARGE * self.at_particle("phi"))
            if "A" in self.fields:
                terms.append(CHARGE * V.dot(self.at_particle("A")))
            return E.add(*terms) if len(terms) > 1 else (terms[0] if terms else None)
        return None

    @cached_property
    def force(self) -> Node | None:
        if self.coupling != "drag":
            return None
        gamma = E.param("gamma")
        return -gamma * (V - self.at_particle("u")) if "u" in self.fields else -gamma * V

    @property
    def phi(self) -> Node | None:
        return self.fields.get("phi")

    @property
    def A(self) -> Node | None:
        return self.fields.get("A")

    # -- contribution ----------------------------------------------------

    def declare(self, sig: Signature) -> dict[str, object]:
        """Declare this field's parameters in `sig`, once; returns name -> symbol (or column)."""
        return {name: sig.declare(name, qty, positive=name in self.positive) for name, qty in self.params.items()}

    def expand(
        self,
        declared: Mapping[str, object],
        dim: int,
        q: sp.Matrix,
        v: sp.Matrix,
        t: sp.Symbol,
        couplings: Mapping[str, sp.Symbol | None],
    ) -> Contribution:
        """Expand the coupling for one particle at position q with velocity v, in Cartesian components."""
        env: dict[str, object] = {"q": q, "x": q, "v": v, "t": t,
                                  "m": couplings.get("mass"), "charge": couplings.get("charge"), **declared}

        def ex(node: Node | None, vector: bool = False):
            if node is None:
                return sp.zeros(dim, 1) if vector else sp.Integer(0)
            return E.to_sympy(node, env, dim, q, t)

        potentials = None
        if self.coupling == "electromagnetic":
            potentials = (sp.sympify(ex(self.at_particle("phi"))), sp.Matrix(ex(self.at_particle("A"), True)))
        label = self.name if self.gauge is None else f"{self.name} [{self.gauge.name} gauge]"
        return Contribution(label, sp.sympify(ex(self.lagrangian)), sp.Matrix(ex(self.force, True)),
                            potentials, dict(declared))

    def contribute(self, sig: Signature, couplings: Mapping[str, sp.Symbol]) -> Contribution:
        """Declare parameters in `sig` and expand the coupling for its single particle."""
        return self.expand(self.declare(sig), sig.dim, sig.q, sig.v, sig.t, couplings)

    # -- gauge -----------------------------------------------------------

    def gauge_transform(
        self,
        lam: Builder,
        gauge: Description,
        params: Mapping[str, Quantity] | None = None,
        points: Iterable[str] = (),
    ) -> Field:
        """The same field in another gauge: φ → φ − ∂ₜλ, A → A + grad λ.

        `lam` receives (field point, time, parameters) as IR nodes.
        """
        if self.coupling != "electromagnetic":
            raise ValueError("Only electromagnetic potentials have a gauge.")
        if gauge.kind != GAUGE:
            raise ValueError(f"{gauge} is not a gauge description.")
        merged = {**self.params, **dict(params or {})}
        L = lam(X, T, {n: E.param(n) for n in merged})
        phi = -E.ddt(L) if self.phi is None else self.phi - E.ddt(L)
        A = E.grad(L) if self.A is None else self.A + E.grad(L)
        return Field(self.name, self.definition, "electromagnetic", merged, {"phi": phi, "A": A},
                     self.points | set(points), self.positive, gauge)


# ----------------------------------------------------------------------
# Inline (user-written) fields
# ----------------------------------------------------------------------


def ExternalPotential(
    U: Builder,
    params: Mapping[str, Quantity] | None = None,
    name: str = "external potential",
    points: Iterable[str] = (),
) -> Field:
    """A potential energy U(X, T) felt directly by the particle: L = −U(q).

    `U` receives (field point, time, parameters) as IR nodes and returns a scalar node.
    """
    params = dict(params or {})
    return Field(name, "inline", "potential", params, {"U": U(X, T, {n: E.param(n) for n in params})},
                 frozenset(points))


def GravitationalPotential(
    Phi_g: Builder,
    params: Mapping[str, Quantity] | None = None,
    name: str = "gravitational potential",
    points: Iterable[str] = (),
) -> Field:
    """A gravitational field given by its potential Φ_g(X, T), an energy per mass: L = −m Φ_g(q).

    `Phi_g` receives (field point, time, parameters) as IR nodes and returns a scalar node.
    """
    params = dict(params or {})
    return Field(name, "inline", "gravitational", params, {"Phi_g": Phi_g(X, T, {n: E.param(n) for n in params})},
                 frozenset(points))


def ElectromagneticPotential(
    phi: Builder | None,
    A: Builder | None,
    params: Mapping[str, Quantity] | None = None,
    gauge: Description | None = None,
    name: str = "electromagnetic potential",
    points: Iterable[str] = (),
) -> Field:
    """Electromagnetic potentials (φ, A) in a given gauge, from builders of IR nodes in (X, T)."""
    params = dict(params or {})
    p = {n: E.param(n) for n in params}
    fields = {}
    if phi is not None:
        fields["phi"] = phi(X, T, p)
    if A is not None:
        fields["A"] = A(X, T, p)
    return Field(name, "inline", "electromagnetic", params, fields, frozenset(points),
                 gauge=gauge or Description(GAUGE, "given"))


# Named definitions live in the library; re-exported here for convenience.
from phi.particle.library import (  # noqa: E402
    FluxTube,
    HarmonicTrap,
    Medium,
    NewtonianGravity,
    UniformElectric,
    UniformGravity,
    UniformMagnetic,
)

__all__ = [
    "FIELD_SLOTS",
    "GAUGE",
    "Contribution",
    "ElectromagneticPotential",
    "ExternalPotential",
    "Field",
    "FluxTube",
    "GravitationalPotential",
    "HarmonicTrap",
    "Medium",
    "NewtonianGravity",
    "UniformElectric",
    "UniformGravity",
    "UniformMagnetic",
]
