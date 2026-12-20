"""The signature of a point-particle world: symbols, their dimensions and values.

Every symbol that can appear in a law is declared here exactly once, together
with its dimension. Dimensions of all expressions are inferred from these
declarations (see `phi.core.units.dimension_of`).
"""

from __future__ import annotations

import sympy as sp

from phi.core.description import Description
from phi.core.units import LENGTH, TIME, VELOCITY, Dimension, Quantity
from phi.geometry.base import Domain

AXES = "xyz"


class Signature:
    """Symbols of one point-particle world.

    Attributes:
        dim: Dimension of space (1, 2 or 3).
        frame: The frame description the coordinates are expressed in.
        domain: The region of space the particle lives in, or None for all of
            space. Its topology belongs to the signature: it decides which
            loops cannot be contracted, and so which holonomies are physical.
        t: Time.
        q: Position coordinates, a column matrix.
        v: Velocity coordinates, a column matrix.
        dims: Dimension of every declared symbol.
        values: Exact numerical value of every declared parameter symbol.
    """

    def __init__(self, dim: int, frame: Description, domain: Domain | None = None) -> None:
        if dim not in (1, 2, 3):
            raise ValueError(f"Space must have dimension 1, 2 or 3, got {dim}.")
        if domain is not None and domain.dim != dim:
            raise ValueError(f"A {domain.dim}D domain cannot hold a {dim}D world.")
        self.dim = dim
        self.frame = frame
        self.domain = domain
        self.t = sp.Symbol("t", real=True)
        self.q = sp.Matrix([sp.Symbol(a, real=True) for a in AXES[:dim]])
        self.v = sp.Matrix([sp.Symbol(f"v_{a}", real=True) for a in AXES[:dim]])
        self.dims: dict[sp.Symbol, Dimension] = {self.t: TIME}
        self.dims.update({s: LENGTH for s in self.q})
        self.dims.update({s: VELOCITY for s in self.v})
        self.values: dict[sp.Symbol, sp.Expr] = {}
        self._names: set[str] = {str(s) for s in self.dims}

    def _unique(self, name: str) -> str:
        if name not in self._names:
            return name
        i = 2
        while f"{name}{i}" in self._names:
            i += 1
        return f"{name}{i}"

    def declare(
        self,
        name: str,
        quantity: Quantity,
        expected: Dimension | None = None,
        positive: bool = False,
    ) -> sp.Symbol | sp.Matrix:
        """Declare a parameter and return its symbol (or a column of symbols for a vector).

        Args:
            name: Base name. A numeric suffix is added if the name is taken.
            quantity: Value and dimension.
            expected: If given, the dimension the quantity must have.
            positive: Mark scalar symbols as positive (e.g. a mass).
        """
        if expected is not None and quantity.dimension != expected:
            raise ValueError(
                f"Parameter {name!r} must have dimension [{expected}], "
                f"got [{quantity.dimension}]."
            )
        name = self._unique(name)
        value = quantity.value
        if value.shape == ():
            sym = sp.Symbol(name, real=True, positive=positive or None)
            self._register(sym, quantity.dimension, float(value))
            return sym
        if value.shape == (self.dim,):
            syms = [sp.Symbol(f"{name}_{a}", real=True) for a in AXES[: self.dim]]
            for s, val in zip(syms, value):
                self._register(s, quantity.dimension, float(val))
            self._names.add(name)
            return sp.Matrix(syms)
        raise ValueError(
            f"Parameter {name!r} must be a scalar or a {self.dim}-vector, "
            f"got shape {value.shape}."
        )

    def _register(self, sym: sp.Symbol, dim: Dimension, value: float) -> None:
        self._names.add(str(sym))
        self.dims[sym] = dim
        self.values[sym] = sp.nsimplify(value, rational=True)

    def substitute(self, expr: sp.Expr | sp.Matrix) -> sp.Expr | sp.Matrix:
        """Replace every parameter by its exact value."""
        return expr.subs(self.values)
