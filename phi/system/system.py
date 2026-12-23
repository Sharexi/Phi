"""Systems of point particles, on a configuration manifold.

The configuration manifold of N particles in d-dimensional space is
Q = (E^d)^N, with coordinates q = (q₁, …, q_N) stacked into one column of N·d
symbols x_1, y_1, …, x_N, y_N. Its kinetic metric is block-diagonal, mᵢ times
the identity on particle i's block; it is computed from the Lagrangian, not
assumed (see `phi.mechanics`).

Fields are shared by all particles; each particle couples to them through its
own couplings (mass, charge). Particle labels are a choice of description:
particles with the same couplings form a **species**, inferred rather than
declared, and nothing physical may depend on how members of a species are
numbered (`docs/design/particle_systems.md` §2.3).

Particles may also interact (`phi.system.interactions`): through fields they
produce, integrated out with Green's functions, or through declared pair
potentials. Newton's third law is then a derived property (`third_law`), and
`split_centre_of_mass` separates the motion of the whole from the internal one.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np
import sympy as sp

from phi.core.description import Description
from phi.core.euclidean import frame as make_frame
from phi.core.units import (
    ACCELERATION,
    CHARGE,
    ENERGY,
    FORCE,
    LENGTH,
    MASS,
    TIME,
    VELOCITY,
    DimensionError,
    Quantity,
    dimension_of,
)
from phi.geometry.base import Domain
from phi.core.refusal import refuse
from phi.mechanics.branches import per_branch, tidy
from phi.mechanics.core import Hamiltonian, Lagrangian, PhaseSpace
from phi.particle.fields import Contribution, Field, distinct_names
from phi.particle.signature import AXES, Signature
from phi.particle.world import Particle
from phi.system.graph import InteractionGraph, interaction_graph
from phi.system.interactions import DISTANCE, Interaction, along_separation, in_distance, vanishes


class SystemSignature(Signature):
    """Symbols of an N-particle system: stacked coordinates and velocities, plus declared parameters."""

    def __init__(self, n_particles: int, dim: int, frame: Description, domain: Domain | None = None) -> None:
        super().__init__(dim, frame, domain)
        if n_particles < 1:
            raise ValueError("A system needs at least one particle.")
        self.N = n_particles
        q, v = [], []
        for i in range(1, n_particles + 1):
            q += [sp.Symbol(f"{a}_{i}", real=True) for a in AXES[:dim]]
            v += [sp.Symbol(f"v_{a}_{i}", real=True) for a in AXES[:dim]]
        self.q, self.v = sp.Matrix(q), sp.Matrix(v)
        self.dims = {self.t: TIME, **{s: LENGTH for s in self.q}, **{s: VELOCITY for s in self.v}}
        self._names = {str(s) for s in self.dims}

    def block(self, column: sp.Matrix, i: int) -> sp.Matrix:
        """Particle i's block (0-based) of a stacked column."""
        d = self.dim
        return column[i * d : (i + 1) * d, :]

    def position(self, i: int) -> sp.Matrix:
        return self.block(self.q, i)

    def velocity(self, i: int) -> sp.Matrix:
        return self.block(self.v, i)


class System:
    """Point particles in Euclidean space, sharing external fields.

    Args:
        dim: Dimension of space (1, 2 or 3).
        frame: The inertial frame coordinates are expressed in.
        domain: The region every particle lives in, or None for all of space.
    """

    def __init__(self, dim: int = 3, frame: Description | None = None, domain: Domain | None = None) -> None:
        if dim not in (1, 2, 3):
            raise ValueError(f"Space must have dimension 1, 2 or 3, got {dim}.")
        if domain is not None and domain.dim != dim:
            raise ValueError(f"A {domain.dim}D domain cannot hold a {dim}D system.")
        self.dim = dim
        self.frame = frame or make_frame("inertial")
        self.domain = domain
        self.particles: list[Particle] = []
        self.fields: list[Field] = []
        self.interactions: list[Interaction] = []

    def particle(self, mass: Quantity, charge: Quantity | None = None) -> int:
        """Add a particle; returns its label (an index, which is a descriptor, not physics)."""
        self.particles.append(Particle(mass, charge))
        return len(self.particles) - 1

    def add(self, field: Field | Interaction) -> System:
        """Add an external field, or an interaction: between every two particles, or as in `Spring(...).between((0, 1))`."""
        if isinstance(field, Interaction):
            self.interactions.append(field)
        elif isinstance(field, Field):
            self.fields.append(field)
        else:
            raise TypeError(f"Expected a Field or an Interaction, got {type(field).__name__}.")
        return self

    def species(self) -> list[tuple[int, ...]]:
        """Groups of identical particles: equal couplings (all fields are shared). Inferred, not declared."""
        groups: dict[tuple, list[int]] = {}
        for i, p in enumerate(self.particles):
            key = (float(p.mass.value), None if p.charge is None else float(p.charge.value))
            groups.setdefault(key, []).append(i)
        return [tuple(g) for g in groups.values()]

    def graph(self) -> InteractionGraph:
        """Who interacts with whom, in a form that does not depend on how it was written or numbered."""
        return interaction_graph(self)

    def roles(self) -> list[tuple[int, ...]]:
        """Particles that can be exchanged in this system: same kind, and same place among the interactions."""
        return self.graph().roles

    def theory(self) -> SystemTheory:
        if not self.particles:
            raise ValueError("Add particles with System.particle(...) first.")
        sig = SystemSignature(len(self.particles), self.dim, self.frame, self.domain)
        masses, charges = [], []
        for i, p in enumerate(self.particles, 1):
            masses.append(sig.declare(f"m_{i}", p.mass, MASS, positive=True))
            charges.append(None if p.charge is None else sig.declare(f"q_{i}", p.charge, CHARGE))
        contributions: list[list[Contribution]] = []
        for field, name in zip(self.fields, distinct_names(f.name for f in self.fields)):
            need = field.couples_through
            if need == "charge" and any(c is None for c in charges):
                raise ValueError(f"{field.name} couples through charge; give every particle a charge (0 C is allowed).")
            declared = field.declare(sig)
            row = []
            for i in range(sig.N):
                couplings = {"mass": masses[i], "charge": charges[i]}
                expanded = field.expand(declared, sig.dim, sig.position(i), sig.velocity(i), sig.t, couplings)
                row.append(replace(expanded, name=name))
            contributions.append(row)
        terms = []
        for term, name in zip(self.interactions, distinct_names(x.name for x in self.interactions)):
            unknown = sorted({i for e in term.edges or () for i in e if not 0 <= i < sig.N})
            if unknown:
                raise refuse("malformed", name, "its edges name particles that do not exist",
                             expected=f"0 to {sig.N - 1}", found=unknown)
            reached = range(sig.N) if term.edges is None else sorted({i for e in term.edges for i in e})
            missing = [i for i in reached if charges[i] is None]
            if term.couples_through == "charge" and missing:
                raise refuse("undetermined", name, "it couples through charge, so every particle it acts on needs one",
                             found=missing, remedy="0 C is allowed")
            terms.append(self._pairs(term, name, sig, masses, charges))
        return SystemTheory(sig, masses, charges, contributions, self.species(), terms,
                            self.graph)

    @staticmethod
    def _pairs(term: Interaction, name: str, sig: SystemSignature, masses: list, charges: list) -> PairTerm:
        declared = term.declare(sig)
        c = [{"mass": m, "charge": q} for m, q in zip(masses, charges)]
        potentials = {}
        for i in range(sig.N):
            for j in range(i + 1, sig.N):
                if not term.joins(i, j):
                    continue
                U = term.potential(declared, sig, sig.position(i), sig.position(j), c[i], c[j])
                if not potentials:  # which of the two is called X is a label, so it must not matter
                    swapped = term.potential(declared, sig, sig.position(j), sig.position(i), c[j], c[i])
                    if not vanishes(U - swapped, sig, sp.Matrix([U, swapped])):
                        raise refuse("inconsistent", name, "a pair potential must be symmetric: U(X, Y) = U(Y, X)")
                potentials[i, j] = U
        return PairTerm(name, term.method, declared, potentials)


@dataclass(frozen=True, eq=False)
class PairTerm:
    """One interaction, expanded: potentials[i, j] is the energy of the pair i < j."""

    name: str
    method: str
    params: dict[str, object]
    potentials: dict[tuple[int, int], sp.Expr]


class SystemTheory:
    """The symbolic dynamics of a particle system, through the mechanics core.

    Attributes:
        sig: The system signature.
        masses, charges: Coupling symbols, one per particle.
        contributions: contributions[f][i] is field f acting on particle i.
        species: Groups of identical particles.
        interactions: The interactions between particles, pair by pair.
    """

    def __init__(
        self,
        sig: SystemSignature,
        masses: list[sp.Symbol],
        charges: list[sp.Symbol | None],
        contributions: list[list[Contribution]],
        species: list[tuple[int, ...]],
        interactions: Sequence[PairTerm] = (),
        graph: Callable[[], InteractionGraph] | None = None,
    ) -> None:
        self.sig = sig
        self.masses = masses
        self.charges = charges
        self.contributions = contributions
        self.species = species
        self.interactions = list(interactions)
        self._graph = graph

    @property
    def N(self) -> int:
        return self.sig.N

    # -- descriptors -----------------------------------------------------

    @property
    def kinetic(self) -> sp.Expr:
        return sum((sp.Rational(1, 2) * m * self.sig.velocity(i).dot(self.sig.velocity(i))
                    for i, m in enumerate(self.masses)), sp.Integer(0))

    @property
    def lagrangian(self) -> sp.Expr:
        external = sum((c.lagrangian for row in self.contributions for c in row), sp.Integer(0))
        return self.kinetic + external - self.interaction_energy

    @property
    def interaction_energy(self) -> sp.Expr:
        """U, summed over every pair once."""
        return sum((U for term in self.interactions for U in term.potentials.values()), sp.Integer(0))

    @property
    def generalized_force(self) -> sp.Matrix:
        blocks = []
        for i in range(self.N):
            total = sp.zeros(self.sig.dim, 1)
            for row in self.contributions:
                total += row[i].force
            blocks.append(total)
        return sp.Matrix.vstack(*blocks)

    @cached_property
    def phase_space(self) -> PhaseSpace:
        return PhaseSpace.from_coordinates(self.sig.t, self.sig.q, self.sig.v)

    @cached_property
    def lagrangian_descriptor(self) -> Lagrangian:
        return Lagrangian(self.phase_space, self.lagrangian, self.generalized_force)

    @cached_property
    def hamiltonian_descriptor(self) -> Hamiltonian:
        return self.lagrangian_descriptor.hamiltonian()

    @property
    def hamiltonian(self) -> sp.Expr:
        return self.hamiltonian_descriptor.H

    @property
    def kinetic_metric(self) -> sp.Matrix:
        return self.lagrangian_descriptor.metric

    @property
    def momentum(self) -> sp.Matrix:
        """Canonical momentum p = ∂L/∂v, stacked over particles."""
        return self.lagrangian_descriptor.momentum

    @property
    def energy_function(self) -> sp.Expr:
        return self.lagrangian_descriptor.energy

    def poisson(self, f: sp.Expr, h: sp.Expr) -> sp.Expr:
        return self.hamiltonian_descriptor.poisson(f, h)

    @cached_property
    def acceleration(self) -> sp.Matrix:
        """q̈, stacked. The equation is linear in the potentials, so each pair adds its own force."""
        external = Lagrangian(self.phase_space, self.lagrangian + self.interaction_energy, self.generalized_force)
        out = external.acceleration.as_mutable()
        for term in self.interactions:
            for (i, j) in term.potentials:
                for a, b in ((i, j), (j, i)):
                    block = slice(a * self.sig.dim, (a + 1) * self.sig.dim)
                    force = self.pair_force(a, b, term.name) / self.masses[a]
                    out[block, 0] = out[block, 0] + force
        return out

    def acceleration_of(self, i: int) -> sp.Matrix:
        return self.sig.block(self.acceleration, i)

    def time_derivative(self, f: sp.Expr | sp.Matrix) -> sp.Expr | sp.Matrix:
        if isinstance(f, sp.MatrixBase):
            return f.applyfunc(self.time_derivative)
        s = self.sig
        return (sp.diff(f, s.t) + sum((sp.diff(f, a) * b for a, b in zip(s.q, s.v)), sp.Integer(0))
                + sum((sp.diff(f, a) * b for a, b in zip(s.v, self.acceleration)), sp.Integer(0)))

    # -- mechanics of the whole system -----------------------------------

    @property
    def total_mass(self) -> sp.Expr:
        return sum(self.masses, sp.Integer(0))

    @property
    def total_momentum(self) -> sp.Matrix:
        """P = Σ mᵢ vᵢ (kinetic, gauge invariant)."""
        return sum((m * self.sig.velocity(i) for i, m in enumerate(self.masses)), sp.zeros(self.sig.dim, 1))

    @property
    def centre_of_mass(self) -> sp.Matrix:
        return sum((m * self.sig.position(i) for i, m in enumerate(self.masses)), sp.zeros(self.sig.dim, 1)) / self.total_mass

    def _cross(self, r: sp.Matrix, w: sp.Matrix) -> sp.Matrix:
        if self.sig.dim == 3:
            return r.cross(w)
        if self.sig.dim == 2:
            return sp.Matrix([r[0] * w[1] - r[1] * w[0]])
        raise ValueError("Angular momentum and torque need a 2D or 3D world.")

    def total_angular_momentum(self, about: sp.Matrix | None = None) -> sp.Matrix:
        """L = Σ mᵢ (qᵢ − c) × vᵢ about a point c (default: origin)."""
        c = about if about is not None else sp.zeros(self.sig.dim, 1)
        return sum((self._cross(self.sig.position(i) - c, m * self.sig.velocity(i)) for i, m in enumerate(self.masses)),
                   sp.zeros(1 if self.sig.dim == 2 else 3, 1))

    def force_on(self, i: int) -> sp.Matrix:
        """Total force on particle i, mᵢ q̈ᵢ."""
        return self.masses[i] * self.acceleration_of(i)

    @cached_property
    def central_bonds(self) -> list[tuple[int, int, sp.Expr]]:
        """(i, j, U) for the pair potentials that depend on the distance alone."""
        return [(i, j, U) for term in self.interactions for (i, j), U in term.potentials.items()
                if in_distance(U, self.sig.position(i) - self.sig.position(j), self.sig.position(j) - self.sig.position(i))
                is not None]

    def pair_force(self, i: int, j: int, interaction: str | None = None) -> sp.Matrix:
        """The force on particle i due to particle j, −∂U/∂qᵢ, from one interaction or from all."""
        U = sum((term.potentials.get((min(i, j), max(i, j)), 0) for term in self.interactions
                 if interaction in (None, term.name)), sp.Integer(0))
        apart = self.sig.position(i) - self.sig.position(j)
        central = along_separation(U, apart, self.sig.position(j) - self.sig.position(i))
        if central is None:
            return per_branch(lambda u: -sp.Matrix([sp.diff(u, s) for s in self.sig.position(i)]), U)
        return central.subs(DISTANCE, sp.sqrt(apart.dot(apart))) * apart

    def internal_force_on(self, i: int) -> sp.Matrix:
        """The force on particle i from all the others."""
        return sum((self.pair_force(i, j) for j in range(self.N) if j != i), sp.zeros(self.sig.dim, 1))

    def external_force_on(self, i: int) -> sp.Matrix:
        """The force on particle i from the external fields."""
        return tidy(self.force_on(i) - self.internal_force_on(i))

    @property
    def total_external_force(self) -> sp.Matrix:
        return sum((self.external_force_on(i) for i in range(self.N)), sp.zeros(self.sig.dim, 1))

    def third_law(self) -> dict[str, dict[str, bool]]:
        """Newton's third law for each interaction, derived from its potential.

        weak: the forces of a pair are opposite (translation invariance).
        strong: they also point along the line between the two (rotation invariance).
        """
        out = {}
        for term in self.interactions:
            weak = strong = True
            for i, j, U in ((i, j, U) for (i, j), U in term.potentials.items()):
                here, there = self.sig.position(i), self.sig.position(j)
                if in_distance(U, here - there, there - here) is not None:
                    continue  # a function of |Δr| is unchanged by translations and rotations
                if self.sig.substitute(U).has(sp.Abs, sp.sign):
                    raise refuse("unsupported", term.name, "the third law across a surface is decided only for bonds "
                                 "that depend on |Δr| alone")
                on_i, on_j = self.pair_force(i, j, term.name), self.pair_force(j, i, term.name)
                weak &= vanishes(on_i + on_j, self.sig, on_i)
                if self.sig.dim > 1:
                    r = self.sig.position(i) - self.sig.position(j)
                    size = sp.sqrt(r.dot(r) * on_i.dot(on_i))
                    strong &= vanishes(self._cross(r, on_i), self.sig, size)
            out[term.name] = {"weak": bool(weak), "strong": bool(weak and strong)}
        return out

    def total_third_law(self) -> dict[str, bool]:
        """The third law for the total force of every pair. It can hold in the strong form when no part does."""
        everything = PairTerm("total", "sum", {}, {
            e: sum((term.potentials.get(e, 0) for term in self.interactions), sp.Integer(0))
            for e in sorted({e for term in self.interactions for e in term.potentials})
        })
        whole = SystemTheory(self.sig, self.masses, self.charges, [], self.species, [everything])
        return whole.third_law()["total"]

    def total_torque(self, about: sp.Matrix | None = None) -> sp.Matrix:
        c = about if about is not None else sp.zeros(self.sig.dim, 1)
        return sum((self._cross(self.sig.position(i) - c, self.force_on(i)) for i in range(self.N)),
                   sp.zeros(1 if self.sig.dim == 2 else 3, 1))

    # -- checks ----------------------------------------------------------

    def check_units(self) -> dict[str, str]:
        dims = self.sig.dims
        out = {"kinetic": str(dimension_of(self.kinetic, dims))}
        for row in self.contributions:
            for i, c in enumerate(row):
                if c.lagrangian != 0:
                    d = dimension_of(c.lagrangian, dims)
                    if d != ENERGY:
                        raise DimensionError(f"{c.name} on particle {i + 1}: [{d}], expected [{ENERGY}].")
                    out[c.name] = str(d)
                if any(e != 0 for e in c.force):
                    d = dimension_of(c.force, dims)
                    if d != FORCE:
                        raise DimensionError(f"{c.name} on particle {i + 1}: [{d}], expected [{FORCE}].")
                    out[c.name] = str(d)
        for term in self.interactions:
            for (i, j), U in term.potentials.items():
                d = dimension_of(U, dims)
                if d != ENERGY:
                    raise DimensionError(f"{term.name} between particles {i + 1} and {j + 1}: [{d}], expected [{ENERGY}].")
                out[term.name] = str(d)
        acc = dimension_of(self.acceleration, dims)
        if any(e != 0 for e in self.acceleration) and acc != ACCELERATION:
            raise DimensionError(f"q̈ has dimension [{acc}].")
        return out

    def permutation_symmetric(self, seed: int = 0) -> bool:
        """Every renumbering that preserves the interaction graph commutes with the dynamics (checked numerically)."""
        rng = np.random.default_rng(seed)
        a = self.acceleration_function
        d, n = self.sig.dim, self.sig.q.shape[0]
        for p in self._graph().renumberings() if self._graph else []:
            perm = np.concatenate([np.arange(j * d, (j + 1) * d) for j in p])
            for _ in range(5):
                t, q, v = float(rng.uniform(-2, 2)), rng.normal(size=n) + 0.3, rng.normal(size=n)
                direct, relabelled = a(t, q, v)[perm], a(t, q[perm], v[perm])
                if np.abs(direct - relabelled).max() > 1e-9 * max(np.abs(direct).max(), np.abs(relabelled).max()):
                    return False
        return True

    # -- numerics --------------------------------------------------------

    def numeric(self, expr: sp.Expr | sp.Matrix) -> Callable[[float, np.ndarray, np.ndarray], np.ndarray]:
        sig = self.sig
        compiled = sp.lambdify((sig.t, *sig.q, *sig.v), sig.substitute(sp.sympify(expr)), modules="numpy", cse=True)
        is_matrix = isinstance(expr, sp.MatrixBase)

        def f(t: float, q: np.ndarray, v: np.ndarray) -> np.ndarray:
            out = compiled(t, *np.asarray(q, dtype=float).ravel(), *np.asarray(v, dtype=float).ravel())
            return np.asarray(out, dtype=float).reshape(-1) if is_matrix else np.asarray(out, dtype=float)

        return f

    @cached_property
    def acceleration_function(self) -> Callable[[float, np.ndarray, np.ndarray], np.ndarray]:
        return self.numeric(self.acceleration)

    def __repr__(self) -> str:
        return f"SystemTheory({self.N} particles in {self.sig.dim}D, {len(self.contributions)} fields, species {self.species})"
