"""Bounds of a formula over boxes of its variables (interval arithmetic, many boxes at once).

Rounding is not directed outward: bounds are good to about 1e-15, which is
enough for deciding where to look, the only use they have here.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import sympy as sp

Box = tuple[np.ndarray, np.ndarray]


def _times(a: Box, b: Box) -> Box:
    p = np.array([a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]])
    p = np.where(np.isnan(p), 0.0, p)  # 0·∞
    return p.min(axis=0), p.max(axis=0)


def _power(a: Box, n: float) -> Box:
    lo, hi = a
    if n < 0:
        lo, hi = _power(a, -n)
        inside = (lo <= 0) & (hi >= 0)
        x, y = 1 / hi, 1 / lo
        return np.where(inside, np.where(lo == 0, x, -np.inf), x), np.where(inside, np.inf, y)
    if n == int(n):
        x, y = lo**n, hi**n
        if int(n) % 2:
            return x, y
        return np.where((lo <= 0) & (hi >= 0), 0.0, np.minimum(x, y)), np.maximum(x, y)
    return np.maximum(lo, 0.0) ** n, np.maximum(hi, 0.0) ** n


def _wave(a: Box, shift: float) -> Box:
    """cos(x − shift)."""
    lo, hi = a[0] - shift, a[1] - shift
    x, y = np.cos(lo), np.cos(hi)
    turn = 2 * np.pi
    top = np.floor(hi / turn) * turn >= lo
    bottom = np.floor((hi - np.pi) / turn) * turn + np.pi >= lo
    return np.where(bottom, -1.0, np.minimum(x, y)), np.where(top, 1.0, np.maximum(x, y))


def compile_bounds(expr: sp.Expr, symbols: list[sp.Symbol]) -> Callable[[list[Box]], Box]:
    """A function from boxes of the symbols to bounds of the expression."""
    index = {s: k for k, s in enumerate(symbols)}

    def build(e: sp.Expr) -> Callable[[list[Box]], Box]:
        if not e.free_symbols:
            c = float(e)
            return lambda env: (np.full_like(env[0][0], c), np.full_like(env[0][0], c))
        if e.is_Symbol:
            k = index[e]
            return lambda env: env[k]
        parts = [build(x) for x in e.args]
        if e.is_Add:
            def total(env: list[Box]) -> Box:
                boxes = [p(env) for p in parts]
                return sum(b[0] for b in boxes), sum(b[1] for b in boxes)
            return total
        if e.is_Mul:
            def product(env: list[Box]) -> Box:
                out = parts[0](env)
                for p in parts[1:]:
                    out = _times(out, p(env))
                return out
            return product
        if e.is_Pow and e.exp.is_number:
            n = float(e.exp)
            return lambda env: _power(parts[0](env), n)
        if isinstance(e, sp.exp):
            return lambda env: tuple(np.exp(x) for x in parts[0](env))
        if isinstance(e, sp.log):
            return lambda env: tuple(np.log(np.maximum(x, 0.0)) for x in parts[0](env))
        if isinstance(e, sp.cos):
            return lambda env: _wave(parts[0](env), 0.0)
        if isinstance(e, sp.sin):
            return lambda env: _wave(parts[0](env), np.pi / 2)
        if isinstance(e, sp.Abs):
            def size(env: list[Box]) -> Box:
                lo, hi = parts[0](env)
                return np.where((lo <= 0) & (hi >= 0), 0.0, np.minimum(abs(lo), abs(hi))), np.maximum(abs(lo), abs(hi))
            return size
        if isinstance(e, sp.sign):
            return lambda env: tuple(np.sign(x) for x in parts[0](env))
        return lambda env: (np.full_like(env[0][0], -np.inf), np.full_like(env[0][0], np.inf))  # unknown: no information

    return build(sp.sympify(expr))
