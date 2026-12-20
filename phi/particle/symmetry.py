"""Symmetries and conserved quantities, computed from the dynamics.

Nothing here is declared. The symmetry algebra of a world is found as the
subalgebra of the Galilei algebra that leaves its equation of motion invariant,
and conserved quantities are built from it with Noether's theorem and then
verified along the equation of motion.

Infinitesimal Galilei generators act as

    δt = τ,   δq = ω×q + u t + c,   δv = ω×v + u,   δq̈ = ω×q̈

with τ a time shift, ω a rotation, u a boost and c a translation. The equation
of motion q̈ = a(t, q, v) is invariant under such a generator iff

    τ ∂ₜa + δq·∇_q a + δv·∇_v a − ω×a = 0   for all (t, q, v).

The condition is linear in (τ, ω, u, c), so the symmetry algebra is the null
space of a linear map. It is found numerically by sampling and every resulting
generator is then checked again.

If the world has a domain, a symmetry must also map the domain to itself. On
its boundary, with outward normal n (from the signed distance function), that
means n·(ω×q + c) = 0 and n·u = 0: a domain at rest breaks every boost that
is not parallel to its boundary everywhere, and its shape breaks the
translations and rotations it does not share.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import sympy as sp

from phi.particle.theory import Theory

_TOL = 1e-9


def _rotation_count(dim: int) -> int:
    return {1: 0, 2: 1, 3: 3}[dim]


def _cross(omega: sp.Matrix, x: sp.Matrix, dim: int) -> sp.Matrix:
    """ω × x for the rotation parameters of a `dim`-dimensional space."""
    if dim == 3:
        return omega.cross(x)
    if dim == 2:
        return omega[0] * sp.Matrix([-x[1], x[0]])
    return sp.zeros(1, 1)


@dataclass(frozen=True)
class Generator:
    """One generator of the symmetry algebra, as a Galilei algebra element."""

    tau: float
    omega: tuple[float, ...]
    u: tuple[float, ...]
    c: tuple[float, ...]

    @property
    def vector(self) -> np.ndarray:
        return np.array([self.tau, *self.omega, *self.u, *self.c], dtype=float)

    def describe(self) -> str:
        """A readable name, such as 'rotation about axis (0, 0, 1) through (0, 0, 0)'."""
        fmt = lambda v: "(" + ", ".join(f"{x + 0.0:g}" for x in v) + ")"
        w, u, c = np.array(self.omega), np.array(self.u), np.array(self.c)
        has_w, has_u, has_c = (np.linalg.norm(x) > _TOL for x in (w, u, c))
        has_t = abs(self.tau) > _TOL
        if has_t and not (has_w or has_u or has_c):
            return "time translation"
        if has_c and not (has_t or has_w or has_u):
            return f"translation along {fmt(c)}"
        if has_u and not (has_t or has_w or has_c):
            return f"boost along {fmt(u)}"
        if has_w and not (has_t or has_u):
            if len(w) == 1:  # 2D: c = ω (y0, −x0)
                x0 = np.array([-c[1], c[0]]) / w[0] if has_c else np.zeros(2)
                return f"rotation about {fmt(x0)}"
            n2 = float(w @ w)
            x0 = np.cross(w, c) / n2
            pitch = float(c @ w) / n2
            name = f"rotation about axis {fmt(w)} through {fmt(x0)}"
            return name if abs(pitch) < _TOL else f"screw motion: {name}, pitch {pitch:g}"
        parts = []
        if has_t:
            parts.append(f"time shift {self.tau:g}")
        if has_w:
            parts.append(f"rotation {fmt(w)}")
        if has_u:
            parts.append(f"boost {fmt(u)}")
        if has_c:
            parts.append(f"translation {fmt(c)}")
        return "combined: " + " + ".join(parts)


@dataclass(frozen=True)
class ConservedQuantity:
    """A quantity conserved along every solution of the equation of motion."""

    name: str
    expression: sp.Expr
    generator: Generator


@dataclass(frozen=True)
class SymmetryReport:
    """The computed symmetries of a theory."""

    generators: tuple[Generator, ...]
    parity: bool
    time_reversal: bool
    conserved: tuple[ConservedQuantity, ...] = field(default=())
    without_charge: tuple[Generator, ...] = field(default=())

    @property
    def dimension(self) -> int:
        """Dimension of the continuous symmetry algebra."""
        return len(self.generators)

    def __str__(self) -> str:
        lines = [f"Continuous symmetries ({self.dimension} generators):"]
        lines += [f"  - {g.describe()}" for g in self.generators] or ["  (none)"]
        lines.append(f"Parity: {'yes' if self.parity else 'broken'}")
        lines.append(
            "Time reversal (fields held fixed): "
            + ("yes" if self.time_reversal else "broken")
        )
        lines.append("Conserved quantities:")
        lines += [f"  - {c.name}: {c.expression}" for c in self.conserved] or ["  (none)"]
        if self.without_charge:
            lines.append("Symmetries of the dynamics without a conserved charge:")
            lines += [f"  - {g.describe()}" for g in self.without_charge]
        return "\n".join(lines)


class _Galilei:
    """Symbolic Galilei parameters and actions for one theory."""

    def __init__(self, theory: Theory) -> None:
        sig = theory.sig
        self.theory = theory
        self.dim = sig.dim
        nw = _rotation_count(sig.dim)
        self.tau = sp.Symbol("tau")
        self.omega = sp.Matrix(sp.symbols(f"omega0:{nw}")) if nw else sp.zeros(0, 1)
        self.u = sp.Matrix(sp.symbols(f"u0:{sig.dim}"))
        self.c = sp.Matrix(sp.symbols(f"c0:{sig.dim}"))
        self.params = [self.tau, *self.omega, *self.u, *self.c]

    def dq(self, q: sp.Matrix, t: sp.Symbol) -> sp.Matrix:
        return _cross(self.omega, q, self.dim) + self.u * t + self.c

    def dv(self, v: sp.Matrix) -> sp.Matrix:
        return _cross(self.omega, v, self.dim) + self.u

    def condition(self, a: sp.Matrix) -> sp.Matrix:
        sig = self.theory.sig
        q, v, t = sig.q, sig.v, sig.t
        return (
            self.tau * sp.diff(a, t)
            + a.jacobian(q) * self.dq(q, t)
            + a.jacobian(v) * self.dv(v)
            - _cross(self.omega, a, self.dim)
        )

    def generator(self, vec: np.ndarray) -> Generator:
        nw = _rotation_count(self.dim)
        d = self.dim
        return Generator(
            float(vec[0]),
            tuple(float(x) for x in vec[1 : 1 + nw]),
            tuple(float(x) for x in vec[1 + nw : 1 + nw + d]),
            tuple(float(x) for x in vec[1 + nw + d :]),
        )

    def substitution(self, gen: Generator) -> dict[sp.Symbol, float]:
        return dict(zip(self.params, gen.vector))


def _sample_states(theory: Theory, n: int, rng: np.random.Generator) -> list[tuple[float, np.ndarray, np.ndarray]]:
    d = theory.sig.dim
    return [(float(rng.uniform(-2, 2)), rng.normal(scale=1.5, size=d) + 0.37, rng.normal(size=d)) for _ in range(n)]


def _rref(rows: np.ndarray) -> np.ndarray:
    """Reduced row echelon form, with small entries cleaned up."""
    A = rows.astype(float).copy()
    r = 0
    for col in range(A.shape[1]):
        if r == A.shape[0]:
            break
        pivot = r + int(np.argmax(np.abs(A[r:, col])))
        if abs(A[pivot, col]) < 1e-8:
            continue
        A[[r, pivot]] = A[[pivot, r]]
        A[r] /= A[r, col]
        for i in range(A.shape[0]):
            if i != r:
                A[i] -= A[i, col] * A[r]
        r += 1
    A[np.abs(A) < 1e-9] = 0.0
    return np.round(A[:r], 9)


def _close_to_zero(values: np.ndarray, scale: np.ndarray) -> bool:
    return bool(np.all(np.abs(values) <= 1e-7 * (1.0 + scale)))


def _domain_rows(theory: Theory, gal: _Galilei, points: np.ndarray) -> np.ndarray:
    """Linear conditions for a generator to preserve the domain, at boundary points."""
    domain = theory.sig.domain
    d, nw = gal.dim, _rotation_count(gal.dim)
    normals = domain.normal(points)
    rows = []
    for p, n in zip(points, normals):
        rot = np.zeros(nw)
        if d == 3:
            for k in range(3):
                rot[k] = n @ np.cross(np.eye(3)[k], p)
        elif d == 2:
            rot[0] = n @ np.array([-p[1], p[0]])
        rows.append(np.concatenate([[0.0], rot, np.zeros(d), n]))  # n·(ω×p + c) = 0
        rows.append(np.concatenate([[0.0], np.zeros(nw), n, np.zeros(d)]))  # n·u = 0
    return np.array(rows)


def _symmetry_generators(theory: Theory, gal: _Galilei, rng: np.random.Generator) -> list[Generator]:
    cond = gal.condition(theory.sig.substitute(theory.acceleration))
    columns = [theory.numeric(sp.diff(cond, p)) for p in gal.params]
    states = _sample_states(theory, 40, rng)
    M = np.vstack(
        [np.column_stack([col(t, q, v) for col in columns]) for t, q, v in states]
    )
    if theory.sig.domain is not None:
        boundary = theory.sig.domain.sample_boundary(80, rng=rng)
        D = _domain_rows(theory, gal, boundary)
        dyn_scale = max(1.0, float(np.abs(M).max()) if M.size else 1.0)
        M = np.vstack([M, D * dyn_scale])
    norms = np.linalg.norm(M, axis=0)
    # Columns that are zero up to round-off (or up to the ~1e-10 error of SDF normals)
    # are exactly zero: normalizing them would amplify noise into a fake constraint.
    negligible = norms <= 1e-8 * max(1.0, float(norms.max()) if norms.size else 1.0)
    M[:, negligible] = 0.0
    scale = np.where(negligible, 1.0, norms)
    _, s, vt = np.linalg.svd(M / scale, full_matrices=True)
    # Domain normals come from finite differences of the SDF (error ~1e-10), so the
    # threshold sits well above that and far below any genuine constraint.
    rank = int(np.sum(s > 1e-7 * max(1.0, s.max() if s.size else 1.0)))
    null = vt[rank:] / scale
    if null.shape[0] == 0:
        return []
    basis = _rref(null)

    # Check every generator again on fresh samples.
    fresh = _sample_states(theory, 20, rng)
    fresh_boundary = (
        _domain_rows(theory, gal, theory.sig.domain.sample_boundary(40, rng=rng))
        if theory.sig.domain is not None
        else None
    )
    gens = []
    for row in basis:
        gen = gal.generator(row)
        sub = gal.substitution(gen)
        f = theory.numeric(cond.subs(sub))
        if not all(_close_to_zero(f(t, q, v), np.zeros(1)) for t, q, v in fresh):
            continue
        if fresh_boundary is not None and not _close_to_zero(fresh_boundary @ gen.vector, np.zeros(1)):
            continue
        gens.append(gen)
    return gens


def _discrete(theory: Theory, rng: np.random.Generator) -> tuple[bool, bool]:
    a = theory.acceleration_function
    states = _sample_states(theory, 20, rng)
    parity = all(
        _close_to_zero(a(t, -q, -v) + a(t, q, v), np.abs(a(t, q, v))) for t, q, v in states
    )
    time_rev = all(
        _close_to_zero(a(-t, q, -v) - a(t, q, v), np.abs(a(t, q, v))) for t, q, v in states
    )
    return parity, time_rev


def _total_derivative_potential(theory: Theory, dL: sp.Expr) -> sp.Expr | None:
    """Find F(t, q) with dL = dF/dt, or None if there is none of this form."""
    sig = theory.sig
    q, v, t = sig.q, sig.v, sig.t
    dL = sp.expand(dL)
    if dL == 0:
        return sp.Integer(0)
    g = sp.Matrix([sp.diff(dL, s) for s in v])
    if any(sp.simplify(e) != 0 for e in g.jacobian(v)):
        return None  # not linear in the velocities
    h = sp.simplify(dL - g.dot(v))
    if any(e.has(*v) for e in g) or h.has(*v):
        return None
    s = sp.Symbol("s_line")
    integrand = g.subs({qi: s * qi for qi in q}, simultaneous=True).dot(q)
    F = sp.integrate(integrand, (s, 0, 1))
    rest = sp.simplify(h - sp.diff(F, t))
    if rest.has(*q):
        return None
    F = F + sp.integrate(rest, t)
    return sp.simplify(F)


def _verify_conserved(theory: Theory, C: sp.Expr, rng: np.random.Generator) -> bool:
    sig = theory.sig
    a = sig.substitute(theory.acceleration)
    terms = [sp.diff(C, sig.t), sp.Matrix([sp.diff(C, s) for s in sig.q]).dot(sig.v), sp.Matrix([sp.diff(C, s) for s in sig.v]).dot(a)]
    fs = [theory.numeric(term) for term in terms]
    for t, q, v in _sample_states(theory, 25, rng):
        vals = np.array([float(f(t, q, v)) for f in fs])
        if abs(vals.sum()) > 1e-7 * (1.0 + np.abs(vals).sum()):
            return False
    return True


def _charge_name(gen: Generator) -> str:
    name = gen.describe()
    if name == "time translation":
        return "energy"
    if name.startswith("translation"):
        return "momentum " + name.removeprefix("translation ")
    if name.startswith("rotation") or name.startswith("screw"):
        return "angular momentum, " + name
    if name.startswith("boost"):
        return "centre-of-mass motion, " + name
    return "charge of " + name


def _conserved(theory: Theory, gal: _Galilei, gens: list[Generator], rng: np.random.Generator) -> tuple[list[ConservedQuantity], list[Generator]]:
    sig = theory.sig
    q, v, t = sig.q, sig.v, sig.t
    L = sig.substitute(theory.lagrangian)
    p = sp.Matrix([sp.diff(L, s) for s in v])
    h = sp.expand(v.dot(p) - L)
    found, missing = [], []
    for gen in gens:
        sub = gal.substitution(gen)
        sub = {k: sp.nsimplify(val, rational=True) for k, val in sub.items()}
        tau = sub[gal.tau]
        dq = gal.dq(q, t).subs(sub)
        dv = gal.dv(v).subs(sub)
        dL = tau * sp.diff(L, t) + sp.Matrix([sp.diff(L, s) for s in q]).dot(dq) + p.dot(dv)
        F = _total_derivative_potential(theory, dL)
        if F is None:
            missing.append(gen)
            continue
        C = sp.simplify(p.dot(dq) - tau * h - F)
        name = _charge_name(gen)
        if name == "energy" or name.startswith("centre-of-mass"):
            C = -C  # conventional signs: h = v·p − L and K = m q − t p
        if C.is_constant() or not _verify_conserved(theory, C, rng):
            missing.append(gen)
            continue
        found.append(ConservedQuantity(name, C, gen))
    return found, missing


def symmetries(theory: Theory, seed: int = 0) -> SymmetryReport:
    """Compute the symmetries and conserved quantities of a theory.

    Uses the parameter values of the theory, so the result describes this
    problem; conserved quantities are reported with those values substituted. Generators are returned in reduced
    row-echelon form over (τ, ω, u, c), so rotations come first and each one
    is written about its own centre.
    """
    rng = np.random.default_rng(seed)
    gal = _Galilei(theory)
    gens = _symmetry_generators(theory, gal, rng)
    parity, time_rev = _discrete(theory, rng)
    conserved, missing = _conserved(theory, gal, gens, rng)
    return SymmetryReport(tuple(gens), parity, time_rev, tuple(conserved), tuple(missing))
