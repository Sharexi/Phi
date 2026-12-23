"""The law of a bond: a statement about the vector Δr between two particles.

What two particles have between them, independently of any frame, is the
vector Δr. A bond that depends on nothing else has the law

    F = g(|Δr|) Δr,

with F the force on the first particle and Δr running from the second to the
first. No component appears. A bond with a preferred direction names it, as a
constant vector of its own.

g is written in a normal form, so that one law has one spelling: hyperbolic
functions become exponentials, commensurate exponentials become powers of one,
sines and cosines become rational in the tangent of one half-angle, and the
result is a single cancelled fraction. Where absolute values divide the range
of |Δr| into parts, each part has its own fraction, and the potential may jump
between them. Outside these cases (several radicals or logarithms) no normal
form is claimed, and the law says so: `canonical` is then False, and two
spellings may stand for one law. No general algorithm exists there (Richardson).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import reduce

import sympy as sp

from phi.core.refusal import refuse
from phi.ir import expr as E
from phi.ir.expr import Node
from phi.mechanics.branches import per_branch, take_signs
from phi.system.interactions import DISTANCE

DR = E.sym("dr")
r = DISTANCE


@dataclass(frozen=True)
class Piece:
    """The law from |Δr| = start up to the next piece. `jump` is the rise of the potential on entering it from below."""

    start: sp.Expr
    jump: sp.Expr
    force: Node


@dataclass(frozen=True)
class Law:
    """The force on the first particle, as IR in the vector `dr`. `canonical`: whether equal laws are spelled equally."""

    pieces: tuple[Piece, ...]
    canonical: bool

    @property
    def key(self) -> str:
        return json.dumps([[str(p.start), str(p.jump), E.to_data(p.force)] for p in self.pieces], sort_keys=True)

    @property
    def nothing(self) -> bool:
        return all(p.jump == 0 and p.force == E.num(0) for p in self.pieces)


def _monomials(u: sp.Expr) -> list[tuple[sp.Expr, sp.Expr]]:
    """u = Σ c·m with rational c and m free of rational factors."""
    return [term.as_coeff_Mul() for term in sp.Add.make_args(sp.expand(u)) if term != 0]


def _common(ratios: list[sp.Rational]) -> sp.Rational:
    """The largest rational of which all are integer multiples."""
    return reduce(lambda a, b: sp.Rational(sp.gcd(a.p * b.q, b.p * a.q), a.q * b.q), (abs(x) for x in ratios))


def normal_form(g: sp.Expr) -> tuple[sp.Expr, bool]:
    """A function of r in normal form, and whether that form is canonical."""
    g = sp.sympify(g)
    if g.has(sp.sinh, sp.cosh, sp.tanh, sp.coth):
        g = g.rewrite(sp.exp)
    canonical = not g.has(sp.log, sp.Abs, sp.sign)
    # Arguments first: they are functions of r too, and equal ones must look equal before anything is compared.
    inner = {}
    for f in g.atoms(sp.exp, sp.sin, sp.cos):
        if not f.args[0].is_polynomial(r):
            u, fine = normal_form(f.args[0])
            canonical &= fine
            inner[f] = f.func(_apart(u))
    g = g.xreplace(inner)
    exps = sorted(g.atoms(sp.exp), key=sp.default_sort_key)
    waves = sorted(g.atoms(sp.sin, sp.cos), key=sp.default_sort_key)

    def basis(args: list[sp.Expr], letter: str) -> dict[sp.Expr, tuple[sp.Symbol, sp.Rational]]:
        parts: dict[sp.Expr, list[sp.Rational]] = {}
        for u in args:
            for c, m in _monomials(u):
                parts.setdefault(m, []).append(sp.Rational(c))
        return {m: (sp.Symbol(f"{letter}{k}", positive=True), _common(cs))
                for k, (m, cs) in enumerate(sorted(parts.items(), key=lambda x: sp.default_sort_key(x[0])))}

    powers, angles = basis([f.args[0] for f in exps], "_z"), basis([f.args[0] for f in waves], "_h")
    swap, back = {}, {}
    for f in exps:
        swap[f] = sp.Mul(*(powers[m][0] ** (c / powers[m][1]) for c, m in _monomials(f.args[0])))
    for m, (z, unit) in powers.items():
        back[z] = sp.exp(unit * m)
    for f in waves:  # through w = exp(i·unit·m)
        w = sp.Mul(*(angles[m][0] ** (c / angles[m][1]) for c, m in _monomials(f.args[0])))
        swap[f] = (w - 1 / w) / (2 * sp.I) if f.func is sp.sin else (w + 1 / w) / 2
    g = g.xreplace(swap)
    simple = not any(p.exp.is_Rational and not p.exp.is_Integer for p in g.atoms(sp.Pow))
    if (powers or angles) and simple:
        g, times = _largest_steps(g, [z for z, _ in [*powers.values(), *angles.values()]])
        for m, (z, unit) in powers.items():
            back[z] = sp.exp(unit * times[z] * m)
        angles = {m: (h, unit * times[h]) for m, (h, unit) in angles.items()}
    for m, (h, unit) in angles.items():  # to the tangent of half the angle, which is real
        g = g.xreplace({h: (1 + sp.I * h) / (1 - sp.I * h)})
        back[h] = sp.sin(unit * m) / (1 + sp.cos(unit * m))
    if angles:
        g = sp.cancel(sp.together(g), gaussian=True)

    # Fractional powers of r, then at most one other square root.
    roots = [p.exp.q for p in g.atoms(sp.Pow) if p.base == r and p.exp.is_Rational]
    q = reduce(sp.ilcm, roots, sp.Integer(1))
    base = sp.Symbol("_s", positive=True)
    g = g.replace(lambda x: x.is_Pow and x.base == r and x.exp.is_Rational, lambda x: base ** (x.exp * q)).xreplace({r: base**q})
    back[base] = r ** sp.Rational(1, q)
    radicals = {p.base for p in g.atoms(sp.Pow) if p.exp.is_Rational and not p.exp.is_Integer}
    others = [p for p in g.atoms(sp.Pow) if not p.exp.is_Rational]
    gens = sorted(g.free_symbols, key=str)
    if others or any(b.is_number for b in radicals) or len(radicals) > 1:
        return (sp.cancel(sp.together(g)) if not radicals and not others else g).subs(back, simultaneous=True), False
    if not radicals:
        return _fraction(g, gens).subs(back, simultaneous=True), canonical

    inside = radicals.pop()  # g = A + B √P with rational A, B: unique once P is squarefree
    try:
        content, factors = sp.factor_list(sp.numer(sp.together(inside)) * sp.denom(sp.together(inside)), *gens)
    except sp.PolynomialError:
        return g.subs(back, simultaneous=True), False
    outside = 1 / sp.denom(sp.together(inside))
    free, content = sp.Integer(1), sp.Rational(content)
    for f, n in factors:
        outside *= f ** (n // 2)
        free *= f ** (n % 2)
    whole = content.p * content.q
    square = sp.Mul(*(p ** (n // 2) for p, n in sp.factorint(abs(whole)).items()))
    free, outside = sp.expand(free * sp.Rational(whole, square**2)), outside * square / content.q
    w = sp.Symbol("_w", positive=True)
    top, bottom = sp.fraction(sp.together(g.replace(
        lambda x: x.is_Pow and x.base == inside and not x.exp.is_Integer,
        lambda x: inside ** sp.floor(x.exp) * outside * w if x.exp.q == 2 else x)))
    if top.has(inside ** sp.Rational(1, 3)) or bottom.has(sp.Pow(inside, sp.Rational(1, 3))):
        return g.subs(back, simultaneous=True), False

    def split(f: sp.Expr) -> tuple[sp.Expr, sp.Expr]:
        poly = sp.Poly(f, w)
        even = sum((c * free ** (n // 2) for (n,), c in poly.terms() if n % 2 == 0), sp.Integer(0))
        odd = sum((c * free ** (n // 2) for (n,), c in poly.terms() if n % 2), sp.Integer(0))
        return even, odd

    (a, b), (c, d) = split(top), split(bottom)
    scale = c**2 - d**2 * free
    A, B = _fraction((a * c - b * d * free) / scale, gens), _fraction((b * c - a * d) / scale, gens)
    return (A + B * sp.sqrt(free)).subs(back, simultaneous=True), canonical


def _apart(u: sp.Expr) -> sp.Expr:
    """An argument as a sum of independent terms: partial fractions, separately for what multiplies a radical."""
    roots = [p for p in u.atoms(sp.Pow) if p.exp.is_Rational and not p.exp.is_Integer and p.base != r]
    if not roots:
        return sp.expand(sp.apart(sp.together(u), r)) if u.is_rational_function(r) else sp.expand(u)
    w = sp.Symbol("_w", positive=True)
    poly = sp.Poly(sp.expand(u.xreplace({roots[0]: w})), w) if len(roots) == 1 else None
    if poly is None or poly.degree() > 1:
        return sp.expand(u)
    free, by = poly.coeff_monomial(1), poly.coeff_monomial(w)
    parts = [sp.expand(sp.apart(sp.together(x), r)) if x.is_rational_function(r) else sp.expand(x) for x in (free, by)]
    return parts[0] + sum((x * roots[0] for x in sp.Add.make_args(parts[1])), sp.Integer(0))


def _largest_steps(g: sp.Expr, symbols: list[sp.Symbol]) -> tuple[sp.Expr, dict[sp.Symbol, int]]:
    """Replace each z by zⁿ → z with the largest n possible: cos 2θ is written in 2θ, however it was built."""
    gens = sorted(g.free_symbols, key=str)
    top, bottom = sp.fraction(sp.cancel(sp.together(g), gaussian=True) if g.has(sp.I) else sp.cancel(sp.together(g)))
    times = {}
    for z in symbols:
        if z not in gens:
            times[z] = 1
            continue
        powers = [n for f in (top, bottom) for (n,) in sp.Poly(f, z).monoms()]
        n = reduce(sp.igcd, powers, 0) or 1
        times[z] = int(n)
        top, bottom = (sum((c * z ** (k // n) for (k,), c in sp.Poly(f, z).terms()), sp.Integer(0)) for f in (top, bottom))
    return top / bottom, times


def _fraction(g: sp.Expr, gens: list[sp.Symbol]) -> sp.Expr:
    if not gens:
        return g
    top, bottom = sp.fraction(sp.cancel(sp.together(g), *gens))
    if bottom.free_symbols and sp.Poly(bottom, *gens).LC().could_extract_minus_sign():
        top, bottom = -top, -bottom
    return sp.expand(top) / sp.expand(bottom)


def central_law(u: sp.Expr) -> Law:
    """The law of a bond with potential u(r), all parameters replaced by their values."""
    signs, only = take_signs(sp.Matrix([u]))
    starts, canonical = {sp.Integer(0)}, True
    for _, s in signs:
        if s.has(sp.Symbol("_B0")) or not s.is_polynomial(r):
            raise refuse("unsupported", "bond", "its absolute values must switch where a polynomial in |Δr| vanishes", found=str(s))
        starts |= {x for x in sp.real_roots(sp.Poly(s, r)) if x > 0}
        canonical &= all(x.is_Rational for x in starts)
    edges = sorted(starts)
    pieces: list[Piece] = []
    before: sp.Expr | None = None
    for k, start in enumerate(edges):
        middle = (start + edges[k + 1]) / 2 if k + 1 < len(edges) else start + 1
        here = only[0].subs([(b, sp.sign(s.subs(r, middle))) for b, s in signs])
        jump = sp.Integer(0)
        if before is not None:
            jump, fine = normal_form(here.subs(r, start) - before.subs(r, start))
            canonical &= fine
        g, fine = normal_form(-sp.diff(here, r) / r)
        canonical &= fine
        force = E.num(0) if g == 0 else E.substitute(E.from_sympy(g), {str(r): DR.norm()}) * DR
        before = here
        if pieces and jump == 0 and force == pieces[-1].force:
            continue  # nothing changes here
        pieces.append(Piece(start, jump, force))
    return Law(tuple(pieces), canonical)


def directed_law(force: sp.Matrix, vectors: dict[sp.Symbol, Node]) -> Law:
    """A law with preferred directions, named as constant unit vectors.

    `vectors` says which vector each symbol of `force` belongs to; symbols of
    one vector come in the order of the axes.
    """
    dim = len(force)
    apart = list(vectors)
    axes = [E.vec(*(1 if i == k else 0 for i in range(dim))) for k in range(dim)]
    into = {str(x): axes[k % dim].dot(vectors[x]) for k, x in enumerate(apart)}
    canonical, total = True, None
    for k, f in enumerate(force):
        if f == 0:
            continue
        if f.is_rational_function(*apart):
            f = _fraction(f, sorted(f.free_symbols, key=str))
        else:
            f, canonical = per_branch(sp.simplify, f), False
        term = E.substitute(E.from_sympy(f), into) * axes[k]
        total = term if total is None else total + term
    return Law((Piece(sp.Integer(0), sp.Integer(0), E.num(0) if total is None else total),), canonical)
