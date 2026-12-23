"""Coarse descriptions of a system, and whether they close.

A coarse map takes the coordinates q to y = C q. It loses information, so it
is not a change of description. It **closes** when the acceleration of y
depends on (t, y, ẏ) alone: evolving and then coarse-graining agrees with
coarse-graining and then evolving. `closure` tests this on the equation of
motion by moving along the directions the map forgets. Whether it closes
exactly and how well it closes approximately are two questions, answered
separately: `closed` needs no tolerance, `defect` is measured against ÿ.

Exact closure of dynamical systems under linear maps is well known (lumping,
semiconjugacy); Phi reports it as a derived property of a given map.

`split_centre_of_mass` applies it to the split that the kinetic metric itself
defines: the mean position weighted by the metric, and its metric-orthogonal
complement, the relative positions. The reduced mass comes out as the metric
induced on the complement.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import mpmath
import numpy as np
import sympy as sp

from phi.core.refusal import refuse
from phi.mechanics.core import Lagrangian, PhaseSpace
from phi.mechanics.exact import DIGITS, ExactMotion, is_zero, size
from phi.particle.signature import AXES
from phi.system.system import SystemTheory

@dataclass(frozen=True)
class Closure:
    """Whether a coarse map y = C q closes.

    Attributes:
        closed: The exact verdict: ÿ does not depend on what the map forgets, as a
            formula (`phi.mechanics.exact`), so no feature is too weak or too far away.
        defect: How much ÿ was seen to change along the forgotten directions, relative
            to ÿ itself, on the states sampled. 0 when closed. When not closed, a small
            defect means the coarse description is a good approximation there, and only
            there; 0 means that what spoils it lies outside the range sampled.
        sizes, times: The range of lengths (m) and times (s) the states were drawn from.
    """

    closed: bool
    defect: float
    sizes: tuple[float, float] = (0.0, 0.0)
    times: tuple[float, float] = (0.0, 0.0)


def _exact_map(C: sp.Matrix | np.ndarray, sig) -> sp.Matrix:
    """C with its parameters replaced and floats read as the simplest rational within 1e-14."""
    m = sig.substitute(sp.Matrix(C))
    return m.applyfunc(lambda x: sp.nsimplify(x, rational=True, tolerance=1e-14) if x.has(sp.Float) else x)


def closure(theory: SystemTheory, C: sp.Matrix | np.ndarray, seed: int = 0) -> Closure:
    """Test whether y = C q has its own dynamics, at the declared parameter values.

    It does when C ∂a/∂q N = 0 and C ∂a/∂v N = 0, with N spanning the directions
    C forgets. Give C as a SymPy matrix for an exact map.
    """
    motion = ExactMotion(theory, seed)
    exact = _exact_map(C, theory.sig)
    forgotten = exact.nullspace()
    if not forgotten:
        return Closure(True, 0.0)
    n = exact.shape[1]
    with mpmath.workdps(DIGITS):
        rows = [[_number(x) for x in exact.row(i)] for i in range(exact.shape[0])]
        kernel = [[_number(x) for x in k] for k in forgotten]
        norm = size(x for c in rows for x in c)
        closed = True
        for _, D in motion.samples(at_least=4):
            for part in (0, n):
                for c in rows:
                    for k in kernel:
                        terms = [c[i] * D[i][part + j] * k[j] for i in range(n) if c[i] for j in range(n) if k[j]]
                        closed &= is_zero(mpmath.fsum(terms), size(terms))
        inverse = sp.Matrix(theory.sig.substitute(theory.kinetic_metric)).inv()
        for _, _, _, x in motion.surfaces.data:
            # Across a surface the impulse is along g⁻¹∂s. Either y does not feel it, or s and ΔU are functions of y.
            normal = x["s_q"]
            push = [mpmath.fsum(_number(inverse[i, j]) * normal[j] for j in range(n) if inverse[i, j] != 0) for i in range(n)]
            felt = any(abs(mpmath.fsum(c[i] * push[i] for i in range(n))) > mpmath.mpf(10) ** -50 * size(push) * norm for c in rows)
            known = all(abs(mpmath.fsum(g[j] * k[j] for j in range(n))) <= mpmath.mpf(10) ** -50 * size(g)
                        for g in (normal, x["jump_q"]) for k in kernel)
            closed &= known or not felt
        if closed:
            return Closure(True, 0.0)
        worst, times = 0.0, []

        def shift(x: list, length: float) -> list:
            w = [mpmath.mpf(float(c)) * length for c in motion.rng.normal(size=len(kernel))]
            return [xi + mpmath.fsum(wk * k[i] for wk, k in zip(w, kernel)) for i, xi in enumerate(x)]

        for length in motion.sizes * 10:
            t, q, v = motion.state(length)
            try:
                pair = motion.acceleration(t, q, v), motion.acceleration(t, shift(q, length), shift(v, 1.0))
            except (ZeroDivisionError, TypeError):
                continue
            y0, y1 = ([mpmath.fsum(c[i] * a[i] for i in range(n)) for c in rows] for a in pair)
            total = size([*y0, *y1])
            change = size(x - y for x, y in zip(y0, y1))
            if total and not is_zero(change, size([*pair[0], *pair[1]]) * size(x for c in rows for x in c)):
                worst = max(worst, float(change / total))
            times.append(float(t))
    return Closure(False, worst, (min(motion.sizes), max(motion.sizes)), (min(times, default=0.0), max(times, default=0.0)))


def _number(x: sp.Expr) -> mpmath.mpf:
    return mpmath.mpf(x.p) / x.q if x.is_Rational else mpmath.mpf(str(sp.N(x, DIGITS)))


@dataclass(frozen=True, eq=False)
class CentreOfMassSplit:
    """q ↔ (X, r): the centre of mass, and positions relative to the last particle.

    Attributes:
        total_mass: The metric of the centre of mass.
        to_centre, to_relative: The coarse maps q → X and q → r.
        from_centre, from_relative: Their lifts, q = from_centre·X + from_relative·r.
        reduced_metric: The kinetic metric induced on r. For two particles it is the reduced mass times the identity.
        centre, internal: Whether each part closes.
    """

    theory: SystemTheory
    total_mass: sp.Expr
    to_centre: sp.Matrix
    to_relative: sp.Matrix
    from_centre: sp.Matrix
    from_relative: sp.Matrix
    reduced_metric: sp.Matrix
    centre: Closure
    internal: Closure

    @property
    def reduced_mass(self) -> sp.Expr:
        if self.theory.N != 2:
            raise refuse("undetermined", "reduced mass", "a single reduced mass exists for two particles only",
                         found=self.theory.N, remedy="use reduced_metric")
        return self.reduced_metric[0, 0]

    @cached_property
    def relative_space(self) -> PhaseSpace:
        """Coordinates r_x_1, r_y_1, ... of particle i relative to the last one."""
        axes = AXES[: self.theory.sig.dim]
        names = [f"r_{a}_{i}" for i in range(1, self.theory.N) for a in axes]
        return PhaseSpace.from_coordinates(self.theory.sig.t, sp.Matrix([sp.Symbol(n, real=True) for n in names]),
                                           sp.Matrix([sp.Symbol(f"v_{n}", real=True) for n in names]))

    @cached_property
    def internal_dynamics(self) -> Lagrangian:
        """The internal motion as a mechanical system of its own. Refused when it does not close."""
        if not self.internal.closed:
            raise refuse("inconsistent", "internal motion", "it depends on the centre of mass, so it has no dynamics "
                         "of its own", found={"defect": self.internal.defect})
        th, s = self.theory, self.relative_space
        on_section = dict(zip([*th.sig.q, *th.sig.v], [*(self.from_relative * s.q), *(self.from_relative * s.v)]))
        L = sp.sympify(th.lagrangian).subs(on_section, simultaneous=True)
        force = self.from_relative.T * th.generalized_force.subs(on_section, simultaneous=True)
        # The acceleration is known already, pair by pair; solving for it again would be slow for many bodies.
        relative = self.to_relative * th.acceleration.subs(on_section, simultaneous=True)
        if th.N == 2:  # short enough to tidy up; for more bodies simplification can take minutes
            L, force, relative = sp.simplify(L), sp.simplify(force), relative.applyfunc(sp.simplify)
        return Lagrangian(s, L, force, acceleration=relative)

    def __str__(self) -> str:
        def verdict(c: Closure) -> str:
            return "closes" if c.closed else f"does not close (defect {c.defect:.1e})"

        return f"centre of mass {verdict(self.centre)}; internal motion {verdict(self.internal)}"


def split_centre_of_mass(theory: SystemTheory) -> CentreOfMassSplit:
    """Split a system by its kinetic metric into centre of mass and internal motion, and test both."""
    N, d = theory.N, theory.sig.dim
    if N < 2:
        raise refuse("undetermined", "system", "a single particle has no internal motion", expected=">= 2", found=N)
    g = theory.kinetic_metric
    one = sp.eye(d)
    shift = sp.Matrix.vstack(*[one] * N)  # moving everything together
    relative = sp.Matrix.hstack(sp.Matrix.vstack(*[sp.kronecker_product(sp.eye(N - 1)[i, :], one) for i in range(N - 1)]),
                                sp.Matrix.vstack(*[-one] * (N - 1)))
    total = sp.simplify(shift.T * g * shift)
    to_centre = sp.simplify(total.inv() * shift.T * g)
    inverse = g.inv()
    reduced = sp.simplify((relative * inverse * relative.T).inv())
    return CentreOfMassSplit(
        theory, total[0, 0], to_centre, relative, shift, sp.simplify(inverse * relative.T * reduced), reduced,
        closure(theory, to_centre), closure(theory, relative),
    )
