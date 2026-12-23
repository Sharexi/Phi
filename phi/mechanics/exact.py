"""Deciding exact questions about an equation of motion.

"Is this conserved?", "is this a symmetry?", "does this description close?"
have yes-or-no answers that no tolerance in floating point can give: a bond of
10³⁰ N/m would hide a field of 1 N/m. Nor can they be found by looking around:
a bump of potential 0.1 m wide may sit anywhere.

Both problems are avoided by asking whether a *formula* vanishes, not whether
its values are small (`compile_generic`):

- Parameters are exact rationals and arithmetic has 100 digits. What should
  vanish then vanishes to about 10⁻¹⁰⁰ of the terms that cancel; a quantity is
  zero below 10⁻⁶⁰ of those terms and genuine above.
- Derivatives are taken symbolically, and then every independent exponential,
  sine and cosine is replaced by an independent random number. A distant bump
  counts as much as a near one. Exponents that are linearly related stay
  related. By a theorem of Ax, exponentials of independent algebraic functions
  satisfy no other algebraic relation, so a formula that vanishes this way
  vanishes, and one that does not, does not.
- Signs and absolute values take every combination of branches that is reached
  somewhere, found by following lines through the configuration space.

What remains is the chance of a random coincidence, and combinations of
branches that no line happened to cross. It is a test, not a proof.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from functools import cached_property
from typing import Any

import mpmath
import numpy as np
import sympy as sp

from phi.core.refusal import refuse
from phi.core.units import LENGTH
from phi.mechanics.branches import no_impulse, take_signs

DIGITS = 100
#: Below this fraction of the terms that cancel, a sum is zero.
NEGLIGIBLE = mpmath.mpf(10) ** -60

State = tuple[Any, list[Any], list[Any]]


def compile_exact(sig: Any, expr: sp.Matrix):
    """f(t, q, v) evaluating a matrix with 100 digits, as a list of rows. Parameters take their exact values."""
    m = sp.Matrix(sig.substitute(sp.Matrix(expr)))
    rows, cols = m.shape
    f = sp.lambdify((sig.t, *sig.q, *sig.v), list(m), modules="mpmath", cse=True)

    def evaluate(t: Any, q: Sequence[Any], v: Sequence[Any]) -> list[list[Any]]:
        flat = [mpmath.mpf(x) for x in f(t, *q, *v)]
        return [flat[r * cols:(r + 1) * cols] for r in range(rows)]

    return evaluate


class _Relations:
    """Writes given functions as linear combinations of independent ones, plus constants."""

    def __init__(self, table: list[list[Any]]) -> None:
        """table[i][k] is function i at sample k. There are more samples than functions."""
        self.basis: list[int] = []
        self.rows: list[tuple[list[Any], Any]] = []  # (coefficients on the basis, constant)
        for i, values in enumerate(table):
            m = len(self.basis) + 1
            A = mpmath.matrix([[1, *(table[j][k] for j in self.basis)] for k in range(m)])
            try:
                x = mpmath.lu_solve(A, mpmath.matrix(values[:m]))
                gap = [values[k] - x[0] - mpmath.fsum(x[1 + n] * table[j][k] for n, j in enumerate(self.basis))
                       for k in range(m, len(values))]
                related = all(abs(g) <= mpmath.mpf(10) ** -40 * size(values) for g in gap)
            except ZeroDivisionError:
                related = False
            if related:
                self.rows.append(([x[1 + n] for n in range(m - 1)], x[0]))
            else:
                self.rows.append(([mpmath.mpf(0)] * (m - 1) + [mpmath.mpf(1)], mpmath.mpf(0)))
                self.basis.append(i)

    def draw(self, rng: np.random.Generator) -> list[Any]:
        """Random values for all the functions, respecting their relations."""
        free = [mpmath.mpf(float(rng.uniform(-2, 2))) for _ in self.basis]
        return [mpmath.fsum(c * f for c, f in zip(row, free)) + const for row, const in self.rows]


class Generic:
    """A matrix of formulas, evaluated so that it vanishes only if it vanishes as formulas.

    Calling it with a state gives a list of rows. Algebraic parts (and
    logarithms) take their value at that state; exponentials, sines and
    cosines take independent random values, and signs a reachable branch.
    """

    def __init__(self, sig: Any, expr: sp.Matrix, rng: np.random.Generator) -> None:
        self.rng = rng
        m = sp.Matrix(sig.substitute(sp.Matrix(expr))).applyfunc(
            lambda x: x.rewrite(sp.exp) if x.has(sp.sinh, sp.cosh, sp.tanh, sp.coth) else x)
        m = m.replace(lambda x: isinstance(x, (sp.DiracDelta, sp.Derivative)) and x.has(sp.DiracDelta), lambda x: sp.Integer(0))
        self.shape = m.shape
        self.state = (sig.t, *sig.q, *sig.v)
        self.n = len(sig.q)

        self.signs, m = take_signs(m)
        branch = [b for b, _ in self.signs]
        self.sign_of = sp.lambdify(self.state, [self._plain(s, self.signs) for _, s in self.signs], "mpmath")
        exps = sorted(m.atoms(sp.exp), key=sp.default_sort_key)
        waves = sorted({f.args[0] for f in m.atoms(sp.sin, sp.cos)}, key=sp.default_sort_key)
        powers, angles = sp.symbols(f"_E:{len(exps)}"), sp.symbols(f"_W:{len(waves)}")
        swap = {f: sp.exp(p) for f, p in zip(exps, powers)}
        swap.update({fn(w): fn(a) for w, a in zip(waves, angles) for fn in (sp.sin, sp.cos)})
        self.f = sp.lambdify((*self.state, *branch, *powers, *angles), list(m.xreplace(swap)), "mpmath", cse=True)

        self.lengths = {1.0} | {abs(float(sig.values[x])) for x, d in sig.dims.items()
                                if d == LENGTH and x in sig.values and sig.values[x] != 0}
        self.branches = self._reachable()
        inside = sp.lambdify((*self.state, *branch), [f.args[0] for f in exps] + waves, "mpmath")
        count = len(exps) + len(waves)
        samples = [[*self._somewhere(), *self._branch()] for _ in range(count + 4)] if count else []
        columns = [[mpmath.mpf(x) for x in inside(*args)] for args in samples]
        table = [[c[i] for c in columns] for i in range(count)]
        self.powers, self.angles = _Relations(table[:len(exps)]), _Relations(table[len(exps):])

    @staticmethod
    def _plain(s: sp.Expr, signs: list) -> sp.Expr:
        """Undo the replacement inside a nested argument."""
        for b, other in reversed(signs):
            s = s.subs(b, sp.sign(other))
        return s

    def _somewhere(self, scale: float | None = None) -> list[Any]:
        length = scale if scale is not None else float(self.rng.choice(sorted(self.lengths)))
        x = self.rng.normal(size=2 * self.n + 1)
        x[1:1 + self.n] *= length
        return [mpmath.mpf(float(y)) for y in x]

    def _reachable(self) -> list[tuple[int, ...]]:
        """Combinations of signs met along random lines, at every scale."""
        if not self.signs:
            return [()]
        found: set[tuple[int, ...]] = set()

        def at(line: tuple, x: Any) -> list[int]:
            return [int(mpmath.sign(mpmath.re(y))) for y in self.sign_of(*(a + x * b for a, b in zip(*line)))]

        reach = [mpmath.mpf(0)] + [mpmath.mpf(2) ** k for k in range(-20, 41, 2)]
        stops = sorted({s * r for r in reach for s in (-1, 1)})
        for scale in [*sorted(self.lengths), *sorted(self.lengths)]:
            line = (self._somewhere(scale), self._somewhere(scale))
            values, crossings = [at(line, x) for x in stops], []
            for lo, hi, a, b in zip(stops, stops[1:], values, values[1:]):
                for k in range(len(a)):
                    if a[k] * b[k] < 0:
                        left, right = lo, hi
                        for _ in range(160):
                            mid = (left + right) / 2
                            left, right = (mid, right) if at(line, mid)[k] == a[k] else (left, mid)
                        crossings.append((left + right) / 2)
            crossings.sort()
            # One point in every interval between crossings: thin slabs are not missed.
            points = [*stops, *((x + y) / 2 for x, y in zip(crossings, crossings[1:]))]
            found |= {tuple(c) for c in (at(line, x) for x in points) if all(c)}
        # Lines rarely meet a small region, so each surface is also approached directly and looked at from both sides.
        state = list(self.state)
        for _, s in self.signs:
            s = self._plain(s, self.signs)
            slope = [sp.diff(s, x) for x in state[1:1 + self.n]]
            if all(g == 0 for g in slope):
                continue
            f, g = sp.lambdify(state, s, "mpmath"), sp.lambdify(state, [no_impulse(x) for x in slope], "mpmath")
            for scale in [*sorted(self.lengths)] * 4:
                here = self._somewhere(scale)

                def whole(q: list, here: list = here) -> list:
                    return [here[0], *q, *here[1 + self.n:]]

                q = descend(lambda q: f(*whole(q)), lambda q: g(*whole(q)), here[1:1 + self.n])
                if q is None:
                    continue
                normal = g(*whole(q))
                aside = mpmath.mpf(10) ** -30 * (size(q) or 1) / (size(normal) or 1)
                for way in (-1, 1):
                    try:
                        c = [int(mpmath.sign(mpmath.re(y))) for y in self.sign_of(*whole([a + way * aside * b for a, b in zip(q, normal)]))]
                    except ZeroDivisionError:
                        continue
                    if all(c):
                        found.add(tuple(c))
        return sorted(found) or [(1,) * len(self.signs)]

    def _branch(self) -> tuple[int, ...]:
        return self.branches[int(self.rng.integers(len(self.branches)))]

    def __call__(self, t: Any, q: Sequence[Any], v: Sequence[Any], branch: tuple[int, ...] | None = None) -> list[list[Any]]:
        b = self._branch() if branch is None else branch
        flat = [mpmath.mpf(x) for x in self.f(t, *q, *v, *b, *self.powers.draw(self.rng), *self.angles.draw(self.rng))]
        cols = self.shape[1]
        return [flat[r * cols:(r + 1) * cols] for r in range(self.shape[0])]


def size(values: Iterable[Any]) -> Any:
    """The largest absolute value (0 for none)."""
    return max((abs(x) for x in values), default=mpmath.mpf(0))


def descend(value: Any, slope: Any, start: list[Any], steps: int = 400) -> list[Any] | None:
    """A zero of a function reached from any start by x → x − s∇s/|∇s|², to working precision; None if there is none.

    A small surface far away is found as easily as a large one nearby.
    """
    x = list(start)
    last = None
    for _ in range(steps):
        try:
            s = value(x)
            g = slope(x)
        except (ZeroDivisionError, TypeError):
            return None
        square = mpmath.fsum(c * c for c in g)
        if s == 0:
            return x
        if not square:
            return None
        move = [s * c / square for c in g]
        x = [a - b for a, b in zip(x, move)]
        length = size(move)
        if length <= mpmath.mpf(10) ** (8 - mpmath.mp.dps) * max(size(x), mpmath.mpf(10) ** -40) or (
                last is not None and length >= last and length <= mpmath.mpf(10) ** (12 - mpmath.mp.dps) * size(x)):
            return x
        last = length
    return None


def is_zero(value: Any, terms: Any) -> bool:
    """Whether a sum vanishes, given the size of the terms it is made of."""
    return abs(value) <= NEGLIGIBLE * abs(terms)


def rational(x: Any) -> sp.Rational:
    """The simplest rational equal to x up to the working precision."""
    return sp.nsimplify(sp.Float(str(x), DIGITS), rational=True, tolerance=sp.Float(10) ** -60) if x else sp.Integer(0)


def null_space(rows: list[list[Any]], columns: int) -> list[list[Any]]:
    """The null space of a matrix, in reduced row-echelon form. Entries that are zero must be exactly 0."""
    tiny = mpmath.mpf(10) ** -45
    A = []
    for row in rows:
        top = size(row)
        if top:
            A.append([x / top for x in row])
    scale = [size(r[c] for r in A) or mpmath.mpf(1) for c in range(columns)]
    A = [[x / s for x, s in zip(r, scale)] for r in A]

    def reduce(M: list[list[Any]], order: Sequence[int]) -> list[int]:
        pivots: list[int] = []
        for col in order:
            k = len(pivots)
            if k == len(M):
                break
            best = max(range(k, len(M)), key=lambda i: abs(M[i][col]))
            if abs(M[best][col]) <= tiny:
                continue
            M[k], M[best] = M[best], M[k]
            lead = M[k][col]
            M[k] = [x / lead for x in M[k]]
            for i in range(len(M)):
                if i != k and M[i][col]:
                    f = M[i][col]
                    M[i] = [x - f * y for x, y in zip(M[i], M[k])]
            pivots.append(col)
        return pivots

    pivots = reduce(A, range(columns))
    basis = []
    for free in (c for c in range(columns) if c not in pivots):
        vec = [mpmath.mpf(0)] * columns
        vec[free] = mpmath.mpf(1)
        for k, p in enumerate(pivots):
            vec[p] = -A[k][free]
        basis.append([x / s for x, s in zip(vec, scale)])
    reduce(basis, range(columns))
    return [[x if abs(x) > tiny else mpmath.mpf(0) for x in b] for b in basis]


class ExactMotion:
    """The equation of motion of a theory, for exact decisions. Use inside `mpmath.workdps(DIGITS)`."""

    def __init__(self, theory: Any, seed: int = 0) -> None:
        self.theory = theory
        self.sig = theory.sig
        self.rng = np.random.default_rng(seed)
        used = theory.acceleration.free_symbols
        self.sizes = self._scales(LENGTH, used)

    def _scales(self, unit: Any, used: set) -> list[float]:
        """1, and every scale of this dimension among the parameters the motion depends on."""
        out = {1.0}
        for s, d in self.sig.dims.items():
            if s in used and s in self.sig.values and self.sig.values[s] != 0 and d in (unit, unit**-1):
                x = abs(float(self.sig.values[s]))
                out.add(x if d == unit else 1.0 / x)
        return sorted(out)

    def state(self, length: float) -> State:
        n = self.sig.q.shape[0]
        q = length * (self.rng.normal(scale=1.5, size=n) + 0.37)
        return (mpmath.mpf(float(self.rng.normal())), [mpmath.mpf(float(x)) for x in q],
                [mpmath.mpf(float(x)) for x in self.rng.normal(size=n)])

    def evaluate(self, f: Generic, at_least: int) -> list[tuple[State, list[list[Any]]]]:
        """f on states of every size and on every branch, leaving out states where it is singular or not real."""
        wanted = max(at_least, 2 * len(self.sizes), 2 * len(f.branches))
        out: list[tuple[State, list[list[Any]]]] = []
        for k in range(20 * wanted):
            state = self.state(self.sizes[k % len(self.sizes)])
            try:
                out.append((state, f(*state, branch=f.branches[(k // len(self.sizes)) % len(f.branches)])))
            except (ZeroDivisionError, TypeError):
                continue
            if len(out) == wanted:
                return out
        raise refuse("unsupported", "equation of motion", "it must be defined on enough states to be tested",
                     expected=wanted, found=len(out))

    @cached_property
    def surfaces(self):
        """Where the force switches or the potential jumps (`phi.mechanics.surfaces`)."""
        from phi.mechanics.surfaces import Surfaces

        return Surfaces(self.theory)

    @cached_property
    def acceleration(self):
        """The true q̈, with nothing replaced."""
        f = compile_exact(self.sig, self.theory.acceleration)
        return lambda t, q, v: [r[0] for r in f(t, q, v)]

    @cached_property
    def derivatives(self) -> Generic:
        """Rows [∂a/∂q | ∂a/∂v | ∂a/∂t | a]."""
        a, s = self.theory.acceleration, self.sig
        return Generic(s, sp.Matrix.hstack(sp.Matrix(a.jacobian(s.q)), sp.Matrix(a.jacobian(s.v)),
                                           sp.Matrix(sp.diff(a, s.t)), sp.Matrix(a)), self.rng)

    def samples(self, at_least: int) -> list[tuple[State, list[list[Any]]]]:
        """The derivatives on random states, with entries that are only rounding noise set to exactly 0."""
        n = self.sig.q.shape[0]
        out = self.evaluate(self.derivatives, at_least)
        for _, D in out:
            for row in D:
                for part in (slice(0, n), slice(n, 2 * n)):
                    scale = size(row[part])
                    row[part] = [mpmath.mpf(0) if is_zero(x, scale) else x for x in row[part]]
        return out
