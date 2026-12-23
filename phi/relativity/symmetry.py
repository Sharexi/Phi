"""Symmetries and conserved quantities of a charge in a field: the part of the Poincaré algebra that keeps F.

A symmetry ξ of spacetime is one of the motion iff the Lie derivative of the
field vanishes, L_ξ F = 0. The potential need not be invariant: since dF = 0,
the 1-form i_ξF is then closed, −i_ξF = dψ, and the charge

    Q = m U·ξ + e ψ

is conserved and does not depend on the gauge of A.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import mpmath
import numpy as np
import sympy as sp

from phi.ir import expr as E
from phi.mechanics.branches import tidy
from phi.mechanics.exact import DIGITS, Generic, is_zero, null_space, rational, size
from phi.particle.symmetry import Generator
from phi.relativity.spacetime import Symmetry
from phi.relativity.world import RelativisticTheory


@dataclass(frozen=True)
class RelativisticCharge:
    name: str
    expression: sp.Expr
    generator: Generator


@dataclass(frozen=True)
class RelativisticSymmetries:
    """The symmetries found, with their charges; `without_charge` lists those whose charge could not be integrated."""

    generators: tuple[Generator, ...]
    conserved: tuple[RelativisticCharge, ...]
    without_charge: tuple[Generator, ...]

    def __str__(self) -> str:
        lines = [f"Continuous symmetries ({len(self.generators)} generators):"]
        lines += [f"  - {g.describe()}" for g in self.generators] or ["  (none)"]
        lines += ["Conserved quantities:", *(f"  - {c.name}: {c.expression}" for c in self.conserved)]
        if self.without_charge:
            lines += ["Charge not found for:", *(f"  - {g.describe()}" for g in self.without_charge)]
        return "\n".join(lines)


def _basis(theory: RelativisticTheory, c: sp.Expr | None = None) -> list[Symmetry]:
    """In the order of `Generator`: time, rotations, boosts, translations. `c` is its value unless given."""
    d = theory.sig.dim
    named = theory.spacetime.named(c)
    if d == 3:
        turns = [named["R23"], Symmetry(-named["R13"].M, named["R13"].a), named["R12"]]
    else:
        turns = [named["R12"]] if d == 2 else []
    return [named["H"], *turns, *(named[f"K{i + 1}"] for i in range(d)), *(named[f"P{i + 1}"] for i in range(d))]


def _generators(theory: RelativisticTheory, basis: list[Symmetry], seed: int) -> list[tuple[sp.Rational, ...]]:
    n = theory.sig.dim + 1
    F = theory.F
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    table = sp.Matrix([[F[p], *(theory.partial(F[p], k) for k in range(n))] for p in pairs])
    if table == sp.zeros(*table.shape):
        return [tuple(sp.Integer(int(i == k)) for k in range(len(basis))) for i in range(len(basis))]
    rng = np.random.default_rng(seed)
    c = theory.sig.values[theory.c]
    with mpmath.workdps(DIGITS):
        f = Generic(theory.sig, table, rng)
        c = mpmath.mpf(c.p) / c.q
        fields = [([[mpmath.mpf(x.p) / x.q for x in s.M.row(i)] for i in range(n)], [mpmath.mpf(x.p) / x.q for x in s.a])
                  for s in basis]
        lengths = sorted(f.lengths)
        rows, got = [], 0
        for k in range(400):
            t, q = mpmath.mpf(float(rng.normal())), [mpmath.mpf(float(x)) for x in lengths[k % len(lengths)] * rng.normal(size=n - 1)]
            try:
                values = f(t, q, [mpmath.mpf(0)] * (n - 1))
            except (ZeroDivisionError, TypeError):
                continue
            here = [c * t, *q]
            at = {}
            for (i, j), row in zip(pairs, values):
                at[i, j], at[j, i] = row, [-x for x in row]
            for i, j in pairs:
                out = []
                for M, a in fields:
                    terms = [M[r][s] * here[s] * at[i, j][1 + r] for r in range(n) for s in range(n) if M[r][s]]
                    terms += [a[r] * at[i, j][1 + r] for r in range(n)]
                    terms += [at[r, j][0] * M[r][i] for r in range(n) if r != j] + [at[i, r][0] * M[r][j] for r in range(n) if r != i]
                    total = mpmath.fsum(terms)
                    out.append(mpmath.mpf(0) if is_zero(total, size(terms)) else total)
                rows.append(out)
            got += 1
            if got >= 2 * len(basis):
                break
        return [tuple(rational(x) for x in v) for v in null_space(rows, len(basis))]


def _potential(theory: RelativisticTheory, M: sp.Matrix, a: sp.Matrix) -> sp.Expr | None:
    """ψ with dψ = −i_ξF, or None if it could not be found with limited effort, or not written in the language of Phi."""
    x, F, n = theory.event, theory.F, theory.sig.dim + 1
    xi = M * x + a
    form = -(xi.T * F).T  # −ξ^μ F_μν
    if form == sp.zeros(n, 1):
        return sp.Integer(0)

    def works(psi: sp.Expr) -> bool:
        gap = sp.Matrix([theory.partial(psi, k) - form[k] for k in range(n)])
        return all(sp.simplify(theory.sig.substitute(g)) == 0 for g in gap)

    # With an invariant potential, L_ξA = 0, Cartan's formula gives ψ = A·ξ.
    psi = (theory.A.T * xi)[0]
    if works(psi):
        return psi
    s = sp.Symbol("_s", positive=True)
    ray = {theory.sig.t: s * theory.sig.t, **{q: s * q for q in theory.sig.q}}

    def along_a_ray(f: sp.Matrix) -> sp.Expr:
        whole = sum((f[k].subs(ray, simultaneous=True) * x[k] for k in range(n)), sp.Integer(0))
        return sp.integrate(sp.expand(whole, power_exp=False), (s, 0, 1))

    def one_by_one(f: sp.Matrix) -> sp.Expr:
        psi = sp.Integer(0)
        for k, y in enumerate((theory.sig.t, *theory.sig.q)):
            rest = sp.simplify(f[k] * (theory.sig.substitute(theory.c) if k == 0 else 1) - sp.diff(psi, y))
            psi += sp.integrate(rest, y)
        return psi

    # Again with the values of the parameters: a symmetry may exist only because two of them are equal.
    values = theory.sig.substitute(form).applyfunc(sp.simplify)
    for way, f in ((along_a_ray, form), (one_by_one, values)):
        try:
            psi = _limited(lambda way=way, f=f: way(f))
            if psi.has(sp.Integral) or not _limited(lambda psi=psi: works(psi)):
                continue
            E.from_sympy(psi)  # it must be sayable in the language of Phi
        except (_TooMuchWork, NotImplementedError, ValueError, TypeError):
            continue
        return psi
    return None


class _TooMuchWork(BaseException):
    """Not an Exception, so that nothing on the way swallows it."""


def _limited(work: Callable[[], Any], calls: int = 1_500_000) -> Any:
    """work(), given up after a fixed number of function calls: the same on every machine, unlike a time."""
    count = 0
    before = sys.getprofile()

    def step(*_: Any) -> None:
        nonlocal count
        count += 1
        if count > calls:
            sys.setprofile(before)
            raise _TooMuchWork

    sys.setprofile(step)
    try:
        return work()
    finally:
        sys.setprofile(before)


def relativistic_symmetries(theory: RelativisticTheory, seed: int = 0) -> RelativisticSymmetries:
    """The subalgebra of the Poincaré algebra that preserves the field, with the charge of each generator."""
    d, basis = theory.sig.dim, _basis(theory)
    nw = {1: 0, 2: 1, 3: 3}[d]
    symbolic = _basis(theory, theory.c)
    generators, charges, missing = [], [], []
    for v in _generators(theory, basis, seed):
        g = Generator(float(v[0]), tuple(map(float, v[1:1 + nw])), tuple(map(float, v[1 + nw:1 + nw + d])),
                      tuple(map(float, v[1 + nw + d:])), v)
        generators.append(g)
        M = sum((x * s.M for x, s in zip(v, symbolic)), sp.zeros(d + 1, d + 1))
        a = sum((x * s.a for x, s in zip(v, symbolic)), sp.zeros(d + 1, 1))
        psi = _potential(theory, M, a)
        if psi is None:
            missing.append(g)
            continue
        # A charge is defined up to a constant, and a constant may carry the gauge.
        moving = {theory.sig.t, *theory.sig.q}
        psi = sum((x for x in sp.Add.make_args(sp.expand(psi)) if x.free_symbols & moving), sp.Integer(0))
        Q = theory.mass * ((theory.metric * theory.U).T * (M * theory.event + a))[0] + theory.charge * psi
        kinds = [k for k, part in (("energy", v[:1]), ("angular momentum", v[1:1 + nw]), ("centre of energy", v[1 + nw:1 + nw + d]),
                                   ("momentum", v[1 + nw + d:])) if any(part)]
        where = g.describe()
        if kinds == ["energy"]:
            label = "energy"
        elif where.startswith("combined") or where.startswith("screw"):
            label = "charge of " + where
        elif "rotation" in where:
            label = "angular momentum" + where.removeprefix("rotation")
        else:
            label = f"{kinds[0]} along{where.split(' along')[-1]}"
        charges.append(RelativisticCharge(label, tidy(sp.expand(-Q if kinds == ["energy"] else Q)), g))
    return RelativisticSymmetries(tuple(generators), tuple(charges), tuple(missing))

