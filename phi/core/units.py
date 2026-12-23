"""Physical dimensions, quantities and dimensional analysis of symbolic expressions.

Units are declared once, on the symbols of a signature. The dimension of every
expression built from them is then inferred, never stored:

    >>> import sympy as sp
    >>> x, t = sp.symbols("x t")
    >>> dimension_of(x / t**2, {x: LENGTH, t: TIME}) == LENGTH / TIME**2
    True

Adding quantities of different dimension, or passing a dimensionful argument to
a transcendental function, raises `DimensionError` and names the offending term.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np
import sympy as sp

SI_BASES: tuple[str, ...] = ("L", "M", "T", "I", "Theta", "N", "J")


class DimensionError(ValueError):
    """Raised when an expression is dimensionally inconsistent."""


def _frac(x: Any) -> Fraction:
    return Fraction(x).limit_denominator(1000) if not isinstance(x, Fraction) else x


@dataclass(frozen=True)
class Dimension:
    """Exponents of the seven SI base dimensions [L, M, T, I, Theta, N, J].

    Exponents are exact fractions, so L^(-3/2) is represented exactly.
    """

    exponents: tuple[Fraction, ...] = (Fraction(0),) * 7

    def __post_init__(self) -> None:
        exps = tuple(_frac(e) for e in self.exponents)
        if len(exps) != 7:
            raise ValueError(f"A dimension has 7 exponents, got {len(exps)}.")
        object.__setattr__(self, "exponents", exps)

    @classmethod
    def of(cls, **powers: Any) -> Dimension:
        """Build from keyword exponents, e.g. `Dimension.of(L=1, T=-2)`."""
        unknown = set(powers) - set(SI_BASES)
        if unknown:
            raise ValueError(f"Unknown base dimensions {sorted(unknown)}; use {SI_BASES}.")
        return cls(tuple(powers.get(b, 0) for b in SI_BASES))

    @property
    def is_dimensionless(self) -> bool:
        return all(e == 0 for e in self.exponents)

    def __mul__(self, other: Dimension) -> Dimension:
        return Dimension(tuple(a + b for a, b in zip(self.exponents, other.exponents)))

    def __truediv__(self, other: Dimension) -> Dimension:
        return Dimension(tuple(a - b for a, b in zip(self.exponents, other.exponents)))

    def __pow__(self, power: Any) -> Dimension:
        p = _frac(power)
        return Dimension(tuple(a * p for a in self.exponents))

    def __str__(self) -> str:
        if self.is_dimensionless:
            return "1"
        parts = []
        for base, e in zip(SI_BASES, self.exponents):
            if e == 0:
                continue
            parts.append(base if e == 1 else f"{base}^{e}")
        return " ".join(parts)

    def __repr__(self) -> str:
        return f"Dimension({self})"


DIMENSIONLESS = Dimension()
LENGTH = Dimension.of(L=1)
MASS = Dimension.of(M=1)
TIME = Dimension.of(T=1)
CURRENT = Dimension.of(I=1)
TEMPERATURE = Dimension.of(Theta=1)
AMOUNT = Dimension.of(N=1)
LUMINOSITY = Dimension.of(J=1)

VELOCITY = LENGTH / TIME
ACCELERATION = LENGTH / TIME**2
FORCE = MASS * ACCELERATION
ENERGY = FORCE * LENGTH
ACTION = ENERGY * TIME
CHARGE = CURRENT * TIME
ELECTRIC_POTENTIAL = ENERGY / CHARGE
MAGNETIC_FIELD = FORCE / (CHARGE * VELOCITY)
MAGNETIC_FLUX = MAGNETIC_FIELD * LENGTH**2

#: Coherent SI units (no prefixes): name -> dimension.
UNITS: dict[str, Dimension] = {
    "1": DIMENSIONLESS,
    "rad": DIMENSIONLESS,
    "m": LENGTH,
    "kg": MASS,
    "s": TIME,
    "A": CURRENT,
    "K": TEMPERATURE,
    "mol": AMOUNT,
    "cd": LUMINOSITY,
    "Hz": TIME**-1,
    "N": FORCE,
    "J": ENERGY,
    "W": ENERGY / TIME,
    "Pa": FORCE / LENGTH**2,
    "C": CHARGE,
    "V": ELECTRIC_POTENTIAL,
    "T": MAGNETIC_FIELD,
    "Wb": MAGNETIC_FIELD * LENGTH**2,
}

_FACTOR = re.compile(r"^([A-Za-z]+|1)(?:\^\(?(-?\d+(?:/\d+)?)\)?)?$")


def _parse_product(text: str) -> Dimension:
    text = text.strip()
    if text.startswith("(") and text.endswith(")"):
        text = text[1:-1]
    dim = DIMENSIONLESS
    for factor in re.split(r"[*\s]+", text.strip()):
        if not factor:
            continue
        match = _FACTOR.match(factor)
        if not match or match.group(1) not in UNITS:
            raise ValueError(
                f"Cannot read unit factor {factor!r}. Known units: {sorted(UNITS)}."
            )
        exponent = Fraction(match.group(2)) if match.group(2) else Fraction(1)
        dim = dim * UNITS[match.group(1)] ** exponent
    return dim


def parse_unit(text: str) -> Dimension:
    """Read a unit string such as "kg*m/s^2", "m^3/(kg*s^2)" or "C".

    One "/" is allowed; everything after it is the denominator.
    """
    if text.count("/") > 1 and "(" not in text:
        raise ValueError(f"Use parentheses for a compound denominator: {text!r}.")
    num, _, den = text.partition("/")
    dim = _parse_product(num) if num.strip() else DIMENSIONLESS
    if den:
        dim = dim / _parse_product(den)
    return dim


@dataclass(frozen=True, eq=False)
class Quantity:
    """A value in coherent SI units together with its dimension."""

    value: Any
    dimension: Dimension

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", np.asarray(self.value, dtype=np.float64))

    @property
    def shape(self) -> tuple[int, ...]:
        return self.value.shape

    def __repr__(self) -> str:
        return f"Quantity({self.value.tolist()}, [{self.dimension}])"


def Q(value: Any, unit: str | Dimension = "1") -> Quantity:
    """Shorthand constructor: `Q(9.81, "m/s^2")`, `Q([0, 0, 0.5], "T")`."""
    dim = unit if isinstance(unit, Dimension) else parse_unit(unit)
    return Quantity(value, dim)


def dimension_of(expr: Any, dims: dict[sp.Symbol, Dimension]) -> Dimension:
    """Infer the dimension of a SymPy expression from the dimensions of its symbols.

    Args:
        expr: A SymPy expression, or a SymPy matrix whose entries share one dimension.
        dims: Dimension of every free symbol in `expr`.

    Raises:
        DimensionError: If the expression is inconsistent, or a symbol has no
            declared dimension.
    """
    if isinstance(expr, sp.MatrixBase):
        found = {dimension_of(e, dims) for e in expr if e != 0}
        if len(found) > 1:
            raise DimensionError(
                f"Components of {expr} have different dimensions: "
                f"{sorted(str(d) for d in found)}."
            )
        return found.pop() if found else DIMENSIONLESS

    expr = sp.sympify(expr)
    if expr.is_Number or expr.is_NumberSymbol:
        return DIMENSIONLESS
    if expr.is_Symbol:
        try:
            return dims[expr]
        except KeyError:
            raise DimensionError(f"Symbol {expr} has no declared dimension.") from None
    if expr.is_Add:
        terms = [(term, dimension_of(term, dims)) for term in expr.args]
        first_term, first_dim = terms[0]
        for term, dim in terms[1:]:
            if dim != first_dim:
                raise DimensionError(
                    f"Cannot add {first_term} [{first_dim}] and {term} [{dim}] "
                    f"in {expr}."
                )
        return first_dim
    if expr.is_Mul:
        result = DIMENSIONLESS
        for factor in expr.args:
            result = result * dimension_of(factor, dims)
        return result
    if expr.is_Pow:
        base, exponent = expr.args
        base_dim = dimension_of(base, dims)
        if not dimension_of(exponent, dims).is_dimensionless:
            raise DimensionError(f"Exponent of {expr} must be dimensionless.")
        if base_dim.is_dimensionless:
            return DIMENSIONLESS
        if not exponent.is_Rational:
            raise DimensionError(
                f"A dimensionful base needs a rational exponent: {expr}."
            )
        return base_dim ** Fraction(int(exponent.p), int(exponent.q))
    if isinstance(expr, sp.Abs):
        return dimension_of(expr.args[0], dims)
    if isinstance(expr, sp.Derivative):
        result = dimension_of(expr.expr, dims)
        for var, count in expr.variable_count:
            result = result / dimension_of(var, dims) ** int(count)
        return result
    if isinstance(expr, sp.Function):
        for arg in expr.args:
            if not dimension_of(arg, dims).is_dimensionless:
                raise DimensionError(
                    f"{expr.func.__name__} needs a dimensionless argument, got "
                    f"{arg} [{dimension_of(arg, dims)}]."
                )
        return DIMENSIONLESS
    raise DimensionError(f"Cannot infer the dimension of {expr!r}.")
