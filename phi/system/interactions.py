"""Interactions between particles.

Two kinds, both declared as data:

- **Sourced** ("sourced_mass", "sourced_charge"): the particles produce a field
  that has no dynamics of its own, fixed at every instant by

      (−∇² + mu²) u = kappa Σⱼ cⱼ δ(x − qⱼ),        c = mass or charge.

  The field is integrated out: with the Green's function G of the operator,
  each particle i has energy cᵢ u(qᵢ), and the system the pair potential
  U = kappa cᵢ cⱼ G(|qᵢ − qⱼ|). The pair force is therefore derived, and the
  same constant makes a particle a source and a test body. The self-energy
  (i = j) diverges and is dropped, which the provenance records.

- **Pair** ("pair"): a potential U(X, Y) between two particles, such as a
  spring. It comes from no field equation and is marked as declared.

The Green's function is itself derived, from the flux through a sphere (Gauss),
and checked against its defining equation.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from functools import lru_cache

import mpmath
import numpy as np
import sympy as sp

from phi.core.refusal import refuse
from phi.core.units import LENGTH, Quantity
from phi.ir import expr as E
from phi.ir.definitions import INTERACTIONS
from phi.ir.expr import Node, Type, infer
from phi.mechanics.branches import per_branch
from phi.mechanics.exact import DIGITS, Generic, is_zero, size
from phi.particle.signature import Signature

#: The slots each kind reads. All are scalars; "U" is a function of X and Y, the others are constants.
SLOTS: dict[str, tuple[str, ...]] = {
    "sourced_mass": ("kappa", "mu", "ref"),
    "sourced_charge": ("kappa", "mu", "ref"),
    "pair": ("U",),
}
NEEDS = {"sourced_mass": "mass", "sourced_charge": "charge", "pair": None}


@lru_cache(maxsize=None)
def _green(dim: int, screened: bool) -> tuple[sp.Expr, sp.Symbol, sp.Symbol, sp.Symbol]:
    """G(r) with (−∇² + mu²) G = δ in dimension `dim`, as (G, r, mu, ref). Derived, then checked."""
    r, s, mu, ref = sp.symbols("r s mu ref", positive=True)
    sphere = {1: sp.Integer(2), 2: 2 * sp.pi * r, 3: 4 * sp.pi * r**2}[dim]  # "area" of the sphere of radius r
    if not screened:
        slope = -1 / sphere  # Gauss: the flux of −∇G through every sphere is 1
        start = sp.oo if dim == 3 else ref  # vanishes at infinity in 3D; there is no such choice in 1D and 2D
        G = sp.integrate(slope.subs(r, s), (s, start, r))
    elif dim == 2:
        raise refuse("unsupported", "interaction", "the screened Green's function in 2D is a Bessel function, "
                     "which the kernel does not have", expected="dimension 1 or 3", found=2)
    else:
        G = {1: sp.exp(-mu * r) / (2 * mu), 3: sp.exp(-mu * r) / (4 * sp.pi * r)}[dim]
    mass = mu if screened else sp.Integer(0)
    away = sp.simplify(sp.diff(G, r, 2) + (dim - 1) / r * sp.diff(G, r) - mass**2 * G)
    flux = sp.limit(-sphere * sp.diff(G, r), r, 0)
    if away != 0 or sp.simplify(flux - 1) != 0:
        raise RuntimeError(f"The Green's function in dimension {dim} fails its defining equation.")
    if dim == 2:  # write it as one logarithm of a ratio, so that units stay sound
        G = sp.logcombine(sp.expand(2 * sp.pi * G), force=True) / (2 * sp.pi)
    return G, r, mu, ref


def green_function(dim: int, r: sp.Expr, mu: sp.Expr | None = None, ref: sp.Expr | None = None) -> sp.Expr:
    """The Green's function of −∇² + mu² at distance r. In 1D and 2D without screening it vanishes at r = ref."""
    G, r_, mu_, ref_ = _green(dim, mu is not None)
    if ref_ in G.free_symbols and ref is None:
        raise refuse("undetermined", "interaction",
                     f"in {dim}D the potential has no natural zero, so a reference distance is needed",
                     remedy="give the slot 'ref'")
    return G.subs({r_: r, mu_: mu if mu is not None else mu_, ref_: ref if ref is not None else ref_}, simultaneous=True)


@dataclass(frozen=True, eq=False)
class Interaction:
    """An interaction between the particles of a system: every two, or chosen pairs.

    Attributes:
        name: Label for reports.
        definition: The definition it instantiates, or "inline".
        coupling: "sourced_mass", "sourced_charge" or "pair".
        params: Parameter values by name (scalars).
        fields: IR expressions by slot (see `SLOTS`).
        positive: Names of parameters known to be positive.
        edges: The pairs (i, j), i < j, it acts between; None for every two particles,
            including any added later.
    """

    name: str
    definition: str
    coupling: str
    params: Mapping[str, Quantity]
    fields: Mapping[str, Node]
    positive: frozenset[str] = frozenset()
    edges: frozenset[tuple[int, int]] | None = None

    def __post_init__(self) -> None:
        if self.coupling not in INTERACTIONS:
            raise refuse("malformed", self.name, "unknown kind of interaction", expected=list(INTERACTIONS),
                         found=self.coupling)
        object.__setattr__(self, "params", dict(self.params))
        object.__setattr__(self, "fields", dict(self.fields))
        object.__setattr__(self, "positive", frozenset(self.positive))
        needed = "U" if self.coupling == "pair" else "kappa"
        if needed not in self.fields or set(self.fields) - set(SLOTS[self.coupling]):
            raise refuse("malformed", self.name, f"a {self.coupling} interaction needs the slot {needed!r}",
                         expected=list(SLOTS[self.coupling]), found=sorted(self.fields))
        types = dict(E.BASE_TYPES)
        types.update({n: Type("scalar" if q.shape == () else "vector", q.dimension) for n, q in self.params.items()})
        allowed = set(self.params) | ({"x", "y"} if self.coupling == "pair" else set())
        for slot, node in self.fields.items():
            extra = E.symbols(node) - allowed
            if extra:
                raise refuse("malformed", f"{self.name}.{slot}", "only the parameters"
                             + (" and the two positions X, Y" if self.coupling == "pair" else "") + " may appear",
                             expected=sorted(allowed), found=sorted(extra))
            if infer(node, types, check_dimensions=False).kind != "scalar":
                raise refuse("malformed", f"{self.name}.{slot}", "must be a scalar")

    def between(self, *pairs: tuple[int, int]) -> Interaction:
        """The same interaction, acting only between the given pairs of particles."""
        from phi.system.graph import pairs_of

        return replace(self, edges=pairs_of(pairs))

    def between_all(self) -> Interaction:
        return replace(self, edges=None)

    def joins(self, i: int, j: int) -> bool:
        return self.edges is None or (min(i, j), max(i, j)) in self.edges

    @property
    def couples_through(self) -> str | None:
        return NEEDS[self.coupling]

    @property
    def method(self) -> str:
        """How the pair potential is obtained."""
        return "declared_pair_potential" if self.coupling == "pair" else "field_integrated_out_with_green_function"

    def declare(self, sig: Signature) -> dict[str, object]:
        return {n: sig.declare(n, qty, positive=n in self.positive) for n, qty in self.params.items()}

    def potential(self, declared: Mapping[str, object], sig: Signature, qi: sp.Matrix, qj: sp.Matrix,
                  ci: Mapping[str, sp.Symbol | None], cj: Mapping[str, sp.Symbol | None]) -> sp.Expr:
        """The potential energy U of one pair."""
        env: dict[str, object] = {"x": qi, "y": qj, **declared}
        slot = {k: sp.sympify(E.to_sympy(n, env, sig.dim, qi, sig.t)) for k, n in self.fields.items()}
        if self.coupling == "pair":
            return slot["U"]
        c = NEEDS[self.coupling]
        r = sp.sqrt((qi - qj).dot(qi - qj))
        return slot["kappa"] * ci[c] * cj[c] * green_function(sig.dim, r, slot.get("mu"), slot.get("ref"))


#: |Δr|, the distance between two particles.
DISTANCE = sp.Symbol("r", positive=True)


def in_distance(U: sp.Expr, *separations: sp.Matrix) -> sp.Expr | None:
    """A pair potential as a function of the distance alone, or None if it is not one."""
    squares = {d.dot(d) for d in separations}
    U = sp.sympify(U)
    U = U.replace(lambda x: x.is_Pow and x.base in squares, lambda x: DISTANCE ** (2 * x.exp))
    U = U.xreplace({s: DISTANCE**2 for s in squares} | {sp.Abs(d[0]): DISTANCE for d in separations if len(d) == 1})
    return None if U.free_symbols & {x for d in separations for x in d.free_symbols} else U


def along_separation(U: sp.Expr, *separations: sp.Matrix) -> sp.Expr | None:
    """g(r) such that the force is g(|Δr|) Δr, for a potential that depends on the distance alone; else None."""
    u = in_distance(U, *separations)
    return None if u is None else per_branch(lambda x: sp.expand_mul(-sp.diff(x, DISTANCE) / DISTANCE), u)


def vanishes(expr: sp.Expr | sp.Matrix, sig: Signature, against: sp.Expr | sp.Matrix, samples: int = 4) -> bool:
    """Whether an expression is zero at the declared parameter values, for every state.

    Decided with 100 digits, against the size of `against` (`phi.mechanics.exact`).
    """
    expr, against = sp.Matrix([expr]), sp.Matrix([against])
    lengths = {1.0} | {abs(float(sig.values[s])) for s in expr.free_symbols | against.free_symbols
                       if s in sig.values and sig.dims[s] == LENGTH}
    rng = np.random.default_rng(0)
    n = sig.q.shape[0]
    with mpmath.workdps(DIGITS):
        both = Generic(sig, sp.Matrix.vstack(expr.reshape(len(expr), 1), against.reshape(len(against), 1)), rng)
        for length in sorted(x for x in lengths if x):
            for branch in both.branches * samples:
                q, v = ([mpmath.mpf(float(x)) for x in scale * rng.normal(size=n)] for scale in (length, 1.0))
                values = [row[0] for row in both(mpmath.mpf(0), q, v, branch=branch)]
                scale = size(values[len(expr):])
                if not all(is_zero(x, scale) for x in values[:len(expr)]):
                    return False
    return True


# ----------------------------------------------------------------------
# Constructors
# ----------------------------------------------------------------------


def _make(name: str, **args: Quantity) -> Interaction:
    from phi.particle.library import instantiate

    return instantiate(name, **args)


def MutualGravity(G: Quantity, r0: Quantity | None = None) -> Interaction:
    """Newtonian gravity between the particles. In 2D give r0, where the potential is zero."""
    return _make("NewtonianInteraction", G=G) if r0 is None else _make("NewtonianInteraction2D", G=G, r0=r0)


def Coulomb(eps0: Quantity, r0: Quantity | None = None, screening: Quantity | None = None) -> Interaction:
    """The electrostatic interaction, optionally screened over a length (3D). In 2D give r0."""
    if r0 is not None and screening is not None:
        raise refuse("unsupported", "Coulomb", "screening is available in 3D only, where r0 is not needed")
    if screening is not None:
        return _make("ScreenedCoulombInteraction", eps0=eps0, lam=screening)
    return _make("CoulombInteraction", eps0=eps0) if r0 is None else _make("CoulombInteraction2D", eps0=eps0, r0=r0)


def Spring(k: Quantity, length: Quantity) -> Interaction:
    """A spring between every two particles."""
    return _make("SpringInteraction", k=k, L0=length)


def LennardJones(eps: Quantity, sigma: Quantity) -> Interaction:
    return _make("LennardJonesInteraction", eps=eps, sigma=sigma)


def PairPotential(U, params: Mapping[str, Quantity] | None = None, name: str = "pair potential",
                  positive: Iterable[str] = ()) -> Interaction:
    """An inline pair potential from a builder U(X, Y, params) of IR nodes."""
    params = dict(params or {})
    return Interaction(name, "inline", "pair", params, {"U": U(E.X, E.Y, {n: E.param(n) for n in params})},
                       frozenset(positive))
