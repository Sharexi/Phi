"""A small typed expression language: the kernel of Phi's IR.

Expressions are trees of `Node`s. They are data (serializable to JSON), they
are typed, and they map one-to-one onto SymPy for derivations.

Types
-----
Every node has a *kind* and a *dimension*:

- ``scalar``: a number with a dimension;
- ``vector``: an element of the tangent space (displacement, velocity, a field
  value), with a dimension;
- ``point``: a position in the affine space. Points can be subtracted (giving
  a vector) and moved by a vector (giving a point); nothing else.

Positions are points, so an expression that needs a vector from a position has
to say from where: ``q - ORIGIN``. The frame origin is a choice of description,
so anything that depends on it is visibly a descriptor (a Lagrangian with a
uniform field, a potential in the symmetric gauge).

Taking a component (``v[0]``) or writing a vector by components (``vec``)
depends on the chart, and is recorded as such (`description_dependence`).

Kernel operations
-----------------
num, sym, pi, origin · add, sub, mul, pow · sin, cos, exp, log, sqrt, abs ·
dot, cross, perp, norm, comp, vec · ddt (explicit time derivative), grad
(gradient with respect to position).

Build expressions with ordinary operators on the placeholders `X` (a point of
space, where fields are evaluated), `Q` (the particle's position), `V` (its
velocity), `T` (time), `ORIGIN`, the couplings `MASS` and `CHARGE`, and
parameters `param(name)`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import sympy as sp

from phi.core.units import (
    CHARGE as CHARGE_DIM,
    DIMENSIONLESS,
    LENGTH,
    MASS as MASS_DIM,
    TIME,
    VELOCITY,
    Dimension,
    DimensionError,
)

SCALAR, VECTOR, POINT = "scalar", "vector", "point"
FUNCTIONS = ("sin", "cos", "exp", "log")


class IRTypeError(TypeError):
    """Raised when an expression combines kinds in a way that has no meaning."""


@dataclass(frozen=True)
class Type:
    """The type of an expression: its kind and dimension."""

    kind: str
    dimension: Dimension

    def __str__(self) -> str:
        return f"{self.kind}[{self.dimension}]"


def _frac(x: Any) -> Fraction:
    if isinstance(x, Fraction):
        return x
    if isinstance(x, float):
        return Fraction(repr(x))
    return Fraction(x)


@dataclass(frozen=True)
class Node:
    """An expression node.

    Attributes:
        op: The operation (see the module docstring).
        args: Child nodes.
        attrs: Leaf data, as a sorted tuple of (key, value): a number's value
            as a fraction string, a symbol's name, a component's index.
    """

    op: str
    args: tuple[Node, ...] = ()
    attrs: tuple[tuple[str, Any], ...] = ()

    def attr(self, key: str) -> Any:
        return dict(self.attrs)[key]

    # -- operators -------------------------------------------------------

    def __add__(self, other: Any) -> Node:
        return add(self, other)

    def __radd__(self, other: Any) -> Node:
        return add(other, self)

    def __sub__(self, other: Any) -> Node:
        return sub(self, other)

    def __rsub__(self, other: Any) -> Node:
        return sub(other, self)

    def __mul__(self, other: Any) -> Node:
        return mul(self, other)

    def __rmul__(self, other: Any) -> Node:
        return mul(other, self)

    def __truediv__(self, other: Any) -> Node:
        return mul(self, pow_(other, -1))

    def __rtruediv__(self, other: Any) -> Node:
        return mul(other, pow_(self, -1))

    def __pow__(self, exponent: Any) -> Node:
        return pow_(self, exponent)

    def __neg__(self) -> Node:
        return mul(num(-1), self)

    def __getitem__(self, index: int) -> Node:
        return Node("comp", (self,), (("index", int(index)),))

    def dot(self, other: Any) -> Node:
        return Node("dot", (self, as_node(other)))

    def cross(self, other: Any) -> Node:
        return Node("cross", (self, as_node(other)))

    def norm(self) -> Node:
        return Node("norm", (self,))

    def _sympy_(self) -> Any:
        raise IRTypeError(
            "An IR expression was passed to SymPy. Build expressions with phi.ir functions "
            "(phi.ir.sin, phi.ir.cos, phi.ir.exp, ...) instead of sympy ones."
        )

    def __repr__(self) -> str:
        return to_text(self)


# ----------------------------------------------------------------------
# Constructors
# ----------------------------------------------------------------------


def num(value: Any) -> Node:
    return Node("num", (), (("value", str(_frac(value))),))


def sym(name: str) -> Node:
    return Node("sym", (), (("name", name),))


def param(name: str) -> Node:
    """A parameter of a field, by name."""
    return sym(name)


def as_node(x: Any) -> Node:
    if isinstance(x, Node):
        return x
    if isinstance(x, (int, float, Fraction)):
        return num(x)
    raise IRTypeError(f"Cannot use {x!r} in an expression; use phi.ir functions (sin, cos, ...) on Nodes.")


def add(*terms: Any) -> Node:
    return Node("add", tuple(as_node(t) for t in terms))


def sub(a: Any, b: Any) -> Node:
    return Node("sub", (as_node(a), as_node(b)))


def mul(*factors: Any) -> Node:
    return Node("mul", tuple(as_node(f) for f in factors))


def pow_(base: Any, exponent: Any) -> Node:
    return Node("pow", (as_node(base), as_node(exponent)))


def _fn(name: str):
    def f(x: Any) -> Node:
        return Node(name, (as_node(x),))

    f.__name__ = name
    return f


sin, cos, exp, log = (_fn(n) for n in FUNCTIONS)


def sqrt(x: Any) -> Node:
    return pow_(x, Fraction(1, 2))


def abs_(x: Any) -> Node:
    return Node("abs", (as_node(x),))


def perp(v: Any) -> Node:
    """In 2D, the vector rotated by +90°: (x, y) ↦ (−y, x)."""
    return Node("perp", (as_node(v),))


def vec(*components: Any) -> Node:
    """A vector written by components (chart-dependent)."""
    return Node("vec", tuple(as_node(c) for c in components))


def ddt(x: Any) -> Node:
    """Explicit partial derivative with respect to time."""
    return Node("ddt", (as_node(x),))


def grad(x: Any) -> Node:
    """Gradient of a scalar with respect to position."""
    return Node("grad", (as_node(x),))


PI = Node("pi")
ORIGIN = Node("origin")
Q, V, T = sym("q"), sym("v"), sym("t")
#: A point of space at which a field is evaluated (fields are defined on space, not on the particle).
X = sym("x")
#: The position of the other particle, in a pair interaction.
Y = sym("y")
MASS, CHARGE = sym("m"), sym("charge")

#: Types of the placeholders every particle expression may use.
BASE_TYPES: dict[str, Type] = {
    "q": Type(POINT, LENGTH),
    "x": Type(POINT, LENGTH),
    "y": Type(POINT, LENGTH),
    "v": Type(VECTOR, VELOCITY),
    "t": Type(SCALAR, TIME),
    "m": Type(SCALAR, MASS_DIM),
    "charge": Type(SCALAR, CHARGE_DIM),
}


# ----------------------------------------------------------------------
# Type inference
# ----------------------------------------------------------------------


def infer(node: Node, types: dict[str, Type], check_dimensions: bool = True) -> Type:
    """Infer the type of an expression.

    Args:
        types: Type of every symbol by name.
        check_dimensions: If False, only kinds are checked (dimensions are
            still propagated where possible).

    Raises:
        IRTypeError: a kind error (adding a point to a point, dotting a point, ...).
        DimensionError: a dimension error, when `check_dimensions` is True.
    """
    op, a = node.op, node.args

    def dim_mismatch(msg: str) -> None:
        if check_dimensions:
            raise DimensionError(msg)

    if op == "num" or op == "pi":
        return Type(SCALAR, DIMENSIONLESS)
    if op == "origin":
        return Type(POINT, LENGTH)
    if op == "sym":
        name = node.attr("name")
        if name not in types:
            raise IRTypeError(f"Symbol {name!r} has no declared type.")
        return types[name]
    ts = [infer(x, types, check_dimensions) for x in a]
    if op == "add":
        kinds = {t.kind for t in ts}
        points = sum(t.kind == POINT for t in ts)
        if points > 1:
            raise IRTypeError("Points cannot be added to points; subtract them instead.")
        if points == 1 and kinds - {POINT, VECTOR}:
            raise IRTypeError("A point can only be moved by vectors.")
        if points == 0 and len(kinds) > 1:
            raise IRTypeError(f"Cannot add {' and '.join(sorted(kinds))}.")
        dims = {t.dimension for t in ts}
        if len(dims) > 1:
            dim_mismatch(f"Cannot add terms of dimensions {sorted(str(d) for d in dims)} in {to_text(node)}.")
        return Type(POINT if points else ts[0].kind, ts[0].dimension)
    if op == "sub":
        x, y = ts
        if x.dimension != y.dimension:
            dim_mismatch(f"Cannot subtract [{y.dimension}] from [{x.dimension}] in {to_text(node)}.")
        if x.kind == POINT and y.kind == POINT:
            return Type(VECTOR, x.dimension)
        if x.kind == POINT and y.kind == VECTOR:
            return Type(POINT, x.dimension)
        if x.kind != y.kind or POINT in (x.kind, y.kind):
            raise IRTypeError(f"Cannot subtract a {y.kind} from a {x.kind}.")
        return Type(x.kind, x.dimension)
    if op == "mul":
        if any(t.kind == POINT for t in ts):
            raise IRTypeError("Points cannot be multiplied; subtract a reference point first.")
        if sum(t.kind == VECTOR for t in ts) > 1:
            raise IRTypeError("Use dot or cross to multiply vectors.")
        d = DIMENSIONLESS
        for t in ts:
            d = d * t.dimension
        return Type(VECTOR if any(t.kind == VECTOR for t in ts) else SCALAR, d)
    if op == "pow":
        base, ex = ts
        if base.kind != SCALAR or ex.kind != SCALAR:
            raise IRTypeError("Powers take scalars.")
        if not ex.dimension.is_dimensionless:
            dim_mismatch("An exponent must be dimensionless.")
        if base.dimension.is_dimensionless:
            return Type(SCALAR, DIMENSIONLESS)
        if a[1].op != "num":
            dim_mismatch("A dimensionful base needs a numeric exponent.")
            return Type(SCALAR, base.dimension)
        return Type(SCALAR, base.dimension ** Fraction(a[1].attr("value")))
    if op in FUNCTIONS:
        if ts[0].kind != SCALAR:
            raise IRTypeError(f"{op} takes a scalar.")
        if not ts[0].dimension.is_dimensionless:
            dim_mismatch(f"{op} needs a dimensionless argument, got [{ts[0].dimension}].")
        return Type(SCALAR, DIMENSIONLESS)
    if op == "abs":
        if ts[0].kind != SCALAR:
            raise IRTypeError("abs takes a scalar; use norm for vectors.")
        return ts[0]
    if op in ("dot", "cross"):
        x, y = ts
        if x.kind != VECTOR or y.kind != VECTOR:
            raise IRTypeError(f"{op} takes two vectors (subtract a reference point from positions).")
        return Type(SCALAR if op == "dot" else VECTOR, x.dimension * y.dimension)
    if op in ("perp", "norm"):
        if ts[0].kind != VECTOR:
            raise IRTypeError(f"{op} takes a vector.")
        return Type(VECTOR if op == "perp" else SCALAR, ts[0].dimension)
    if op == "comp":
        if ts[0].kind == SCALAR:
            raise IRTypeError("Only vectors and points have components.")
        return Type(SCALAR, ts[0].dimension)
    if op == "vec":
        if any(t.kind != SCALAR for t in ts):
            raise IRTypeError("Vector components must be scalars.")
        dims = {t.dimension for t in ts}
        if len(dims) > 1:
            dim_mismatch("Vector components must share one dimension.")
        return Type(VECTOR, ts[0].dimension)
    if op == "ddt":
        if ts[0].kind == POINT:
            raise IRTypeError("Take the time derivative of scalars or vectors.")
        return Type(ts[0].kind, ts[0].dimension / TIME)
    if op == "grad":
        if ts[0].kind != SCALAR:
            raise IRTypeError("grad takes a scalar.")
        return Type(VECTOR, ts[0].dimension / LENGTH)
    raise IRTypeError(f"Unknown operation {op!r}.")


def description_dependence(node: Node) -> set[str]:
    """Which choices of description an expression depends on: 'origin' and/or 'chart'."""
    out: set[str] = set()
    if node.op == "origin":
        out.add("origin")
    if node.op in ("comp", "vec"):
        out.add("chart")
    for x in node.args:
        out |= description_dependence(x)
    return out


def substitute(node: Node, mapping: dict[str, Node]) -> Node:
    """Replace symbols by expressions, e.g. the field point x by the particle position q."""
    if node.op == "sym" and node.attr("name") in mapping:
        return mapping[node.attr("name")]
    if not node.args:
        return node
    return Node(node.op, tuple(substitute(a, mapping) for a in node.args), node.attrs)


def symbols(node: Node) -> set[str]:
    """Names of all symbols in an expression."""
    out = {node.attr("name")} if node.op == "sym" else set()
    for x in node.args:
        out |= symbols(x)
    return out


# ----------------------------------------------------------------------
# To SymPy (in a Cartesian chart)
# ----------------------------------------------------------------------


def to_sympy(node: Node, env: dict[str, Any], dim: int, q: sp.Matrix, t: sp.Symbol) -> Any:
    """Expand an expression in Cartesian components.

    Args:
        env: Value of every symbol: a SymPy scalar, or a column Matrix for
            vectors and points.
        dim: Spatial dimension.
        q, t: The coordinate symbols (for grad and ddt).
    """
    op, a = node.op, node.args
    rec = lambda x: to_sympy(x, env, dim, q, t)
    if op == "num":
        return sp.Rational(Fraction(node.attr("value")).numerator, Fraction(node.attr("value")).denominator)
    if op == "pi":
        return sp.pi
    if op == "origin":
        return sp.zeros(dim, 1)
    if op == "sym":
        return env[node.attr("name")]
    vals = [rec(x) for x in a]
    if op == "add":
        out = vals[0]
        for v in vals[1:]:
            out = out + v
        return out
    if op == "sub":
        return vals[0] - vals[1]
    if op == "mul":
        scal = [v for v in vals if not isinstance(v, sp.MatrixBase)]
        vecs = [v for v in vals if isinstance(v, sp.MatrixBase)]
        s = sp.Mul(*scal) if scal else sp.Integer(1)
        return s * vecs[0] if vecs else s
    if op == "pow":
        return vals[0] ** vals[1]
    if op in FUNCTIONS:
        return getattr(sp, op)(vals[0])
    if op == "abs":
        return sp.Abs(vals[0])
    if op == "dot":
        return vals[0].dot(vals[1])
    if op == "cross":
        if dim != 3:
            raise IRTypeError("cross needs 3D; use perp in 2D.")
        return vals[0].cross(vals[1])
    if op == "perp":
        if dim != 2:
            raise IRTypeError("perp is defined in 2D.")
        return sp.Matrix([-vals[0][1], vals[0][0]])
    if op == "norm":
        return sp.sqrt(vals[0].dot(vals[0]))
    if op == "comp":
        return vals[0][node.attr("index")]
    if op == "vec":
        return sp.Matrix(vals)
    if op == "ddt":
        return sp.diff(vals[0], t)
    if op == "grad":
        return sp.Matrix([sp.diff(vals[0], s) for s in q])
    raise IRTypeError(f"Unknown operation {op!r}.")


def from_sympy(expr: Any, names: dict[sp.Symbol, str] | None = None) -> Node:
    """Convert a scalar SymPy expression (or a column Matrix, as `vec`) into a Node.

    Symbols become `sym` nodes named by `names` (default: their own names).
    """
    names = names or {}
    if isinstance(expr, sp.MatrixBase):
        return vec(*(from_sympy(e, names) for e in expr))
    expr = sp.sympify(expr)
    if expr is sp.pi:
        return PI
    if expr is sp.E:
        return Node("exp", (num(1),))
    if expr.is_Rational:
        return num(Fraction(int(expr.p), int(expr.q)))
    if expr.is_Float:
        return num(Fraction(str(expr)))
    if expr.is_Symbol:
        return sym(names.get(expr, str(expr)))
    if expr.is_Add:
        return add(*(from_sympy(x, names) for x in expr.args))
    if expr.is_Mul:
        return mul(*(from_sympy(x, names) for x in expr.args))
    if expr.is_Pow:
        return pow_(from_sympy(expr.args[0], names), from_sympy(expr.args[1], names))
    if isinstance(expr, sp.Abs):
        return abs_(from_sympy(expr.args[0], names))
    for name in FUNCTIONS:
        if isinstance(expr, getattr(sp, name)):
            return Node(name, (from_sympy(expr.args[0], names),))
    raise IRTypeError(f"Cannot convert {expr!r} to the IR.")


# ----------------------------------------------------------------------
# Serialization and text
# ----------------------------------------------------------------------


def to_data(node: Node) -> dict[str, Any]:
    """A JSON-ready dict."""
    out: dict[str, Any] = {"op": node.op}
    if node.attrs:
        out.update(dict(node.attrs))
    if node.args:
        out["args"] = [to_data(x) for x in node.args]
    return out


def from_data(data: dict[str, Any]) -> Node:
    attrs = tuple(sorted((k, v) for k, v in data.items() if k not in ("op", "args")))
    return Node(data["op"], tuple(from_data(x) for x in data.get("args", ())), attrs)


def dumps(node: Node) -> str:
    return json.dumps(to_data(node), separators=(",", ":"))


def loads(text: str) -> Node:
    return from_data(json.loads(text))


_INFIX = {"add": " + ", "mul": "·"}


def to_text(node: Node) -> str:
    """A compact human-readable form (not used for parsing)."""
    op, a = node.op, node.args
    if op == "num":
        return node.attr("value")
    if op == "sym":
        return node.attr("name")
    if op == "pi":
        return "π"
    if op == "origin":
        return "O"
    if op in _INFIX:
        return "(" + _INFIX[op].join(to_text(x) for x in a) + ")"
    if op == "sub":
        return f"({to_text(a[0])} − {to_text(a[1])})"
    if op == "pow":
        return f"{to_text(a[0])}^{to_text(a[1])}"
    if op == "comp":
        return f"{to_text(a[0])}[{node.attr('index')}]"
    return f"{op}(" + ", ".join(to_text(x) for x in a) + ")"
