"""Working with formulas that contain signs and absolute values, one branch at a time.

SymPy turns |x| and sign(x) into piecewise functions and delta functions when
it simplifies or differentiates. Away from the surfaces s = 0 a sign is a
constant, so here it is replaced by a symbol b with b² = 1, the work is done,
and the sign is put back. What happens *on* the surfaces is the subject of
`phi.mechanics.surfaces`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import sympy as sp

Signs = list[tuple[sp.Symbol, sp.Expr]]
_KINDS = (sp.Abs, sp.sign, sp.Heaviside)


def take_signs(m: sp.Matrix) -> tuple[Signs, sp.Matrix]:
    """Replace |s| by b·s and sign(s) by b, innermost first, with one branch b for ±s."""
    signs: Signs = []
    while True:
        found = [f for f in m.atoms(*_KINDS) if not f.args[0].has(*_KINDS)]
        if not found:
            return signs, m
        swap = {}
        for f in sorted(found, key=sp.default_sort_key):
            s = sp.expand(f.args[0])
            lead = s.as_ordered_terms()[0].as_coeff_Mul()[0]
            s1, flip = sp.expand(s / lead), sp.sign(lead)
            b = next((sym for sym, other in signs if other == s1), None)
            if b is None:
                b = sp.Symbol(f"_B{len(signs)}", real=True, nonzero=True)
                signs.append((b, s1))
            value = flip * b
            swap[f] = {sp.Abs: value * f.args[0], sp.sign: value}.get(f.func, (1 + value) / 2)
        m = m.xreplace(swap).replace(lambda x: x.is_Mul, _cancel_equal)


def as_written(*exprs: Any) -> dict[sp.Expr, sp.Expr]:
    """For each surface of `take_signs`, the same function in the form it was given.

    An expanded polynomial loses its value to cancellation far from the origin;
    a form such as (x − c)² − R² does not.
    """
    out: dict[sp.Expr, sp.Expr] = {}
    for x in exprs:
        for f in sp.sympify(x).atoms(*_KINDS):
            s = f.args[0]
            if not s.has(*_KINDS):
                expanded = sp.expand(s)
                lead = expanded.as_ordered_terms()[0].as_coeff_Mul()[0]
                out.setdefault(sp.expand(expanded / lead), s / lead)
    return out


def _cancel_equal(product: sp.Expr) -> sp.Expr:
    """Cancel s against 1/s when the two are written differently, as happens in s/|s|."""
    above = [f for f in product.args if f.is_Add]
    below = [f for f in product.args if f.is_Pow and f.exp == -1 and f.base.is_Add]
    for bottom in below:
        base = sp.expand(bottom.base)
        for top in above:
            ratio = sp.expand(top).as_ordered_terms()[0] / base.as_ordered_terms()[0]
            if ratio.is_number and sp.expand(top - ratio * bottom.base) == 0:
                rest = list(product.args)
                rest.remove(top)
                rest.remove(bottom)
                return _cancel_equal(sp.Mul(ratio, *rest))
    return product


def put_back(expr: Any, signs: Signs) -> Any:
    """Undo `take_signs`, using b² = 1."""
    if not signs:
        return expr
    symbols = {b for b, _ in signs}
    expr = expr.replace(lambda x: x.is_Pow and x.base in symbols and x.exp.is_Integer,
                        lambda x: x.base if int(x.exp) % 2 else sp.Integer(1))
    for b, s in reversed(signs):
        expr = expr.subs(b, sp.sign(s))
    return expr


def per_branch(work: Callable[..., Any], *exprs: Any) -> Any:
    """work(*exprs), done with every sign held constant."""
    if not any(sp.sympify(x).has(*_KINDS) for x in exprs):
        return work(*exprs)
    shapes = [x.shape if isinstance(x, sp.MatrixBase) else None for x in exprs]
    flat = [e for x in exprs for e in (x if isinstance(x, sp.MatrixBase) else [sp.sympify(x)])]
    signs, column = take_signs(sp.Matrix(flat))
    args, k = [], 0
    for shape in shapes:
        count = 1 if shape is None else shape[0] * shape[1]
        part = list(column[k:k + count, 0])
        args.append(part[0] if shape is None else sp.Matrix(*shape, part))
        k += count
    out = work(*args)
    return put_back(sp.sympify(out), signs)


def simplify(expr: Any) -> Any:
    """`sp.simplify`, except for very high powers, which SymPy may try to expand."""
    if any(p.exp.is_number and abs(p.exp) > 60 for p in sp.sympify(expr).atoms(sp.Pow)):
        return expr
    return sp.simplify(expr)


def no_impulse(expr: Any) -> Any:
    """Drop delta functions: the value of a derivative off the surfaces."""
    return expr.replace(sp.DiracDelta, lambda *_: sp.Integer(0)) if expr.has(sp.DiracDelta) else expr


def tidy(expr: Any) -> Any:
    """`simplify` that leaves signs alone."""
    return per_branch(simplify, expr)
