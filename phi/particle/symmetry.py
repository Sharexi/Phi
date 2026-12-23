"""Symmetries and conserved quantities, computed from the dynamics.

Nothing here is declared. The symmetry algebra of a world is found as the
subalgebra of the Galilei algebra that leaves its equation of motion invariant,
and conserved quantities are built from it with Noether's theorem and then
verified along the equation of motion.

Infinitesimal Galilei generators act on every particle at once,

    δt = τ,   δqᵢ = ω×qᵢ + u t + c,   δvᵢ = ω×vᵢ + u,   δq̈ᵢ = ω×q̈ᵢ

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

import mpmath
import numpy as np
import sympy as sp

from phi.mechanics.branches import put_back, simplify, take_signs
from phi.mechanics.exact import DIGITS, ExactMotion, Generic, is_zero, null_space, rational, size
from phi.mechanics.surfaces import Surfaces, preserved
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
    exact: tuple[sp.Rational, ...] | None = field(default=None, compare=False, repr=False)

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
    #: For each conserved quantity: does its Poisson flow reproduce its generator? (None: not checked)
    poisson: tuple[bool | None, ...] = field(default=())
    variational: bool = True

    @property
    def unexplained(self) -> tuple[Generator, ...]:
        """Symmetries without a conserved charge although every force comes from a Lagrangian.

        Noether's theorem says there should be none, so anything here is a sign
        that Phi got something wrong or could not integrate a charge.
        """
        return self.without_charge if self.variational else ()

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
        marks = {True: "  [generates its symmetry]", False: "  [Poisson flow does NOT match]", None: ""}
        checks = self.poisson or (None,) * len(self.conserved)
        lines += [f"  - {c.name}: {c.expression}{marks[ok]}" for c, ok in zip(self.conserved, checks)] or ["  (none)"]
        if self.without_charge:
            lines.append("Symmetries of the dynamics without a conserved charge:")
            lines += [f"  - {g.describe()}" for g in self.without_charge]
        if self.unexplained:
            lines.append("WARNING: every force here comes from a Lagrangian, so each symmetry should have a charge.")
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

    def _blocks(self, x: sp.Matrix) -> list[sp.Matrix]:
        """Split a stacked column (one block of `dim` rows per particle)."""
        d = self.dim
        return [x[i : i + d, :] for i in range(0, x.shape[0], d)]

    def rotate(self, x: sp.Matrix) -> sp.Matrix:
        """ω × x applied to every particle's block."""
        return sp.Matrix.vstack(*(_cross(self.omega, b, self.dim) for b in self._blocks(x)))

    def dq(self, q: sp.Matrix, t: sp.Symbol) -> sp.Matrix:
        """δqᵢ = ω×qᵢ + u t + c for every particle i (the same generator moves them all)."""
        return sp.Matrix.vstack(*(_cross(self.omega, b, self.dim) + self.u * t + self.c for b in self._blocks(q)))

    def dv(self, v: sp.Matrix) -> sp.Matrix:
        """δvᵢ = ω×vᵢ + u for every particle i."""
        return sp.Matrix.vstack(*(_cross(self.omega, b, self.dim) + self.u for b in self._blocks(v)))

    def turn(self, k: int) -> list[list[int]]:
        """The matrix R of the k-th unit rotation, ω×x = R x."""
        if self.dim == 2:
            return [[0, -1], [1, 0]]
        e = np.eye(3, dtype=int)
        return np.array([np.cross(e[k], e[j]) for j in range(3)]).T.tolist()

    def generator(self, vec: np.ndarray, exact: tuple | None = None) -> Generator:
        nw = _rotation_count(self.dim)
        d = self.dim
        return Generator(
            float(vec[0]),
            tuple(float(x) for x in vec[1 : 1 + nw]),
            tuple(float(x) for x in vec[1 + nw : 1 + nw + d]),
            tuple(float(x) for x in vec[1 + nw + d :]),
            exact,
        )

    def substitution(self, gen: Generator) -> dict[sp.Symbol, float]:
        return dict(zip(self.params, gen.vector if gen.exact is None else gen.exact))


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


def _condition_rows(D: list[list], gal: _Galilei, state: tuple) -> list[list]:
    """The conditions τ∂ₜa + ∂a/∂q·δq + ∂a/∂v·δv − ω×a = 0 on (τ, ω, u, c) at one state, with exact zeros.

    Each entry is a sum that may cancel; it is compared with its own terms, so
    a weak field survives next to a strong bond.
    """
    t, q, v = state
    d, n = gal.dim, len(q)
    turns = [gal.turn(k) for k in range(_rotation_count(d))]
    rows = []
    for i, row in enumerate(D):
        aq, av, at, a = row[:n], row[n:2 * n], row[2 * n], [x[2 * n + 1] for x in D]
        block, axis = i - i % d, i % d

        def total(terms: list) -> object:
            out = mpmath.fsum(terms)
            return mpmath.mpf(0) if is_zero(out, size(terms)) else out

        rotation = [
            total([aq[j] * R[j % d][m] * q[j - j % d + m] for j in range(n) for m in range(d) if R[j % d][m]]
                  + [av[j] * R[j % d][m] * v[j - j % d + m] for j in range(n) for m in range(d) if R[j % d][m]]
                  + [-R[axis][m] * a[block + m] for m in range(d) if R[axis][m]])
            for R in turns
        ]
        boost = [total([aq[j] * t for j in range(k, n, d)] + [av[j] for j in range(k, n, d)]) for k in range(d)]
        shift = [total([aq[j] for j in range(k, n, d)]) for k in range(d)]
        rows.append([at, *rotation, *boost, *shift])
    return rows


def _surface_rows(surfaces: Surfaces, gal: _Galilei) -> list[list]:
    """Conditions for a generator to carry every surface, and the jump across it, onto itself.

    At points of s = 0: τ ∂ₜs + ∂s/∂q·δq = 0, and the same for ΔU. The force on
    either side is dealt with by the ordinary conditions.
    """
    d, rows = gal.dim, []
    turns = [gal.turn(k) for k in range(_rotation_count(d))]
    for _, t, q, x in surfaces.data:
        for rate, slope in (("s_t", "s_q"), ("jump_t", "jump_q")):
            g, n = x[slope], len(q)

            def total(terms: list) -> object:
                out = mpmath.fsum(terms)
                return mpmath.mpf(0) if abs(out) <= mpmath.mpf(10) ** -50 * size(terms) else out

            shift = [total([g[j] for j in range(k, n, d)]) for k in range(d)]
            rotation = [total([g[j] * R[j % d][m] * q[j - j % d + m] for j in range(n) for m in range(d) if R[j % d][m]])
                        for R in turns]
            rows.append([x[rate], *rotation, *(t * c for c in shift), *shift])
    return rows


def _symmetry_generators(theory: Theory, gal: _Galilei, motion: ExactMotion, rng: np.random.Generator) -> list[Generator]:
    columns = len(gal.params)
    n = theory.sig.q.shape[0]
    rows: list[list] = []
    # Twice as many states as needed to fix the generators: the surplus tests them.
    for state, D in motion.samples(at_least=2 * (columns // n + 2)):
        rows += _condition_rows(D, gal, state)
    rows += _surface_rows(motion.surfaces, gal)
    basis = sp.Matrix([[rational(x) for x in b] for b in null_space(rows, columns)])
    domain = theory.sig.domain
    if domain is not None and basis.shape[0]:
        # The boundary is known through finite differences of the SDF (error ~1e-10), so this part is approximate.
        D = _domain_rows(theory, gal, domain.sample_boundary(120, rng=rng)) @ np.array(basis, dtype=float).T
        norms = np.linalg.norm(D, axis=0)
        unit = np.where(norms <= 1e-8 * max(1.0, norms.max()), 1.0, norms)
        D = np.where(norms <= 1e-8 * max(1.0, norms.max()), 0.0, D)
        _, sv, vt = np.linalg.svd(D / unit, full_matrices=True)
        keep = _rref(vt[int(np.sum(sv > 1e-7 * max(1.0, sv.max()))):] / unit)
        if keep.shape[0] == 0:
            return []
        basis = sp.Matrix([[sp.nsimplify(x, rational=True, tolerance=1e-8) for x in row] for row in keep]) * basis
    return [gal.generator([float(x) for x in basis.row(i)], tuple(basis.row(i))) for i in range(basis.shape[0])]


def _discrete(motion: ExactMotion) -> tuple[bool, bool]:
    sig, a = motion.sig, motion.theory.acceleration
    flip = {x: -x for x in (*sig.q, *sig.v)}
    back = {x: -x for x in (sig.t, *sig.v)}
    three = sp.Matrix.hstack(sp.Matrix(a), sp.Matrix(a.subs(flip, simultaneous=True)), sp.Matrix(a.subs(back, simultaneous=True)))
    parity = time_rev = True
    for _, rows in motion.evaluate(Generic(sig, three, motion.rng), at_least=6):
        scale = size(x for row in rows for x in row)
        parity &= all(is_zero(here + mirrored, scale) for here, mirrored, _ in rows)
        time_rev &= all(is_zero(here - reversed_, scale) for here, _, reversed_ in rows)
    parity = parity and preserved(motion.surfaces, lambda t, q: (t, [-x for x in q]))
    time_rev = time_rev and preserved(motion.surfaces, lambda t, q: (-t, list(q)))
    return parity, time_rev


def _total_derivative_potential(theory: Theory, dL: sp.Expr) -> sp.Expr | None:
    """Find F(t, q) with dL = dF/dt, or None if there is none of this form."""
    sig = theory.sig
    q, v, t = sig.q, sig.v, sig.t
    dL = sp.expand(dL)
    if dL == 0:
        return sp.Integer(0)
    g = sp.Matrix([sp.diff(dL, s) for s in v])
    if any(simplify(e) != 0 for e in g.jacobian(v)):
        return None  # not linear in the velocities
    h = simplify(dL - g.dot(v))
    if any(e.has(*v) for e in g) or h.has(*v):
        return None
    s = sp.Symbol("s_line")
    integrand = g.subs({qi: s * qi for qi in q}, simultaneous=True).dot(q)
    F = sp.integrate(integrand, (s, 0, 1))
    rest = simplify(h - sp.diff(F, t))
    if rest.has(*q):
        return None
    F = F + sp.integrate(rest, t)
    return simplify(F)


def _verify_conserved(theory: Theory, C: sp.Expr, motion: ExactMotion) -> bool:
    """dC/dt = 0 along the motion, compared with the terms that must cancel."""
    sig = theory.sig
    rates = [sp.diff(C, x) for x in (sig.t, *sig.q, *sig.v)]
    pairs = Generic(sig, sp.Matrix([rates, [1, *sig.v, *theory.acceleration]]).T, motion.rng)
    for _, rows in motion.evaluate(pairs, at_least=6):
        terms = [g * w for g, w in rows]
        if abs(mpmath.fsum(terms)) > mpmath.mpf(10) ** -45 * size(terms):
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


def _conserved(theory: Theory, gal: _Galilei, gens: list[Generator],
               motion: ExactMotion) -> tuple[list[ConservedQuantity], list[Generator]]:
    sig = theory.sig
    q, v, t = sig.q, sig.v, sig.t
    # A bond that depends on |Δr| alone varies by g Δr·δ(Δr). With g left as a symbol, whether that
    # vanishes is a matter of polynomials, where differentiating powers of |Δr| would be slow.
    bonds = getattr(theory, "central_bonds", [])
    bound = sig.substitute(sum((U for _, _, U in bonds), sp.Integer(0)))
    loose = theory.lagrangian + sum((U for _, _, U in bonds), sp.Integer(0))
    signs, only = take_signs(sp.Matrix([sig.substitute(loose)]))
    L = only[0]  # signs held constant while differentiating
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
        for k, (i, j, _) in enumerate(bonds):
            d = gal.dim
            apart, shift = (x[i * d:(i + 1) * d, :] - x[j * d:(j + 1) * d, :] for x in (q, dq))
            dL += sp.Symbol(f"_g{k}") * sp.expand(apart.dot(shift))
        F = _total_derivative_potential(theory, dL)
        if F is None:
            missing.append(gen)
            continue
        C = put_back(simplify(p.dot(dq) - tau * h - F), signs) - tau * bound
        name = _charge_name(gen)
        if name == "energy" or name.startswith("centre-of-mass"):
            C = -C  # conventional signs: h = v·p − L and K = m q − t p
        if not C.free_symbols or not _verify_conserved(theory, C, motion):
            missing.append(gen)
            continue
        found.append(ConservedQuantity(name, C, gen))
    return found, missing


def _poisson_checks(theory: Theory, gal: _Galilei, conserved: list[ConservedQuantity],
                    rng: np.random.Generator) -> list[bool | None]:
    """The other direction of Noether: the Poisson flow of each charge must reproduce its generator.

    On phase space a charge C generates δq = ∂C/∂p. For a spatial generator this
    must equal δqᵢ = ω×qᵢ + u t + c; for time translation it must equal q̇.
    Signs are conventions, so a match up to an overall ±1 counts.
    """
    from phi.mechanics.core import Lagrangian, grad

    sig = theory.sig
    space = theory.phase_space
    lag = Lagrangian(space, sig.substitute(theory.lagrangian), sig.substitute(theory.generalized_force))
    try:
        _, v_of_p = lag.legendre
    except ValueError:
        return [None] * len(conserved)
    args = (space.t, *space.q, *space.p)
    masses = np.abs(np.array(lag.metric.diagonal(), dtype=float)).ravel()  # momenta of ordinary velocities
    out: list[bool | None] = []
    for c in conserved:
        g = c.generator
        if abs(g.tau) > _TOL and (np.linalg.norm(g.vector[1:]) > _TOL):
            out.append(None)  # combined time shift and spatial motion: not checked
            continue
        on_momenta = sp.sympify(c.expression).subs(dict(zip(space.v, v_of_p)), simultaneous=True)
        flow = grad(on_momenta, space.p)
        if abs(g.tau) > _TOL:
            target = v_of_p
        else:
            sub = {k: sp.nsimplify(val, rational=True) for k, val in gal.substitution(g).items()}
            target = gal.dq(space.q, space.t).subs(sub)
        f = sp.lambdify(args, list(flow), "numpy")
        h = sp.lambdify(args, list(target), "numpy")
        k = space.q.shape[0]
        ok, sign = True, None
        for _ in range(12):
            point = (float(rng.uniform(-2, 2)), *(rng.normal(scale=1.5, size=k) + 0.37), *(masses * rng.normal(size=k)))
            a = np.array(np.broadcast_arrays(*f(*point)), dtype=float).ravel()
            b = np.array(np.broadcast_arrays(*h(*point)), dtype=float).ravel()
            scale = 1.0 + np.abs(b).max()
            if sign is None:
                sign = 1.0 if np.abs(a - b).max() <= np.abs(a + b).max() else -1.0
            if np.abs(a - sign * b).max() > 1e-7 * scale:
                ok = False
                break
        out.append(ok)
    return out


def symmetries(theory: Theory, seed: int = 0, poisson_check: bool = True) -> SymmetryReport:
    """Compute the symmetries and conserved quantities of a theory.

    Uses the parameter values of the theory, so the result describes this
    problem; conserved quantities are reported with those values substituted. Generators are returned in reduced
    row-echelon form over (τ, ω, u, c), so rotations come first and each one
    is written about its own centre.
    """
    rng = np.random.default_rng(seed)
    gal = _Galilei(theory)
    motion = ExactMotion(theory, seed)
    with mpmath.workdps(DIGITS):
        gens = _symmetry_generators(theory, gal, motion, rng)
        parity, time_rev = _discrete(motion)
        conserved, missing = _conserved(theory, gal, gens, motion)
    checks = _poisson_checks(theory, gal, conserved, rng) if poisson_check and conserved else []
    variational = all(x == 0 for x in theory.generalized_force)
    return SymmetryReport(tuple(gens), parity, time_rev, tuple(conserved), tuple(missing), tuple(checks), variational)
