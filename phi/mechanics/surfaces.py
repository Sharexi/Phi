"""Surfaces where a force switches or a potential jumps, and what they do to a motion.

A sign or an absolute value in a potential, |s(t, q)|, marks the surface s = 0.
Two things can happen there:

- the force changes abruptly (a kink of the potential): the motion is
  continuous and so is its velocity;
- the potential itself jumps by ΔU: the force is an impulse. In the classical
  layer its effect follows from the action: across the surface the momentum
  changes only along the normal, and the energy only by the work of a moving
  surface (the Weierstrass-Erdmann conditions). The particle passes, faster or
  slower, if its normal motion carries enough energy, and is reflected if not.
  A solid wall is the limit ΔU → ∞.

This law belongs to the classical layer. In the quantum layer the same jump is
a different thing: it is crossed with some amplitude, whatever the energy.
"""

from __future__ import annotations

from functools import cached_property
from typing import Any

import mpmath
import numpy as np
import sympy as sp

from phi.core.refusal import refuse
from phi.mechanics.branches import as_written, no_impulse, take_signs
from phi.mechanics.exact import DIGITS, Generic, descend, is_zero, size

_ROOT_BISECTIONS = 360  # to 100 digits
_DIGITS_ON_THE_WAY = 40  # for a surface met along a motion


class Surface:
    """One surface s(t, q) = 0. `jump` is the change of U from the side s < 0 to the side s > 0 (0 for a kink)."""

    def __init__(self, sig: Any, s: sp.Expr, jump: sp.Expr, kinks: bool, written: sp.Expr | None = None) -> None:
        self.s, self.jump, self.kinks = s, jump, kinks
        #: The same function in a form that keeps its accuracy far from the origin.
        self.written = s if written is None else written
        args = (sig.t, *sig.q)
        dq = [sp.diff(s, x) for x in sig.q]
        parts = [s, sp.diff(s, sig.t), jump, sp.diff(jump, sig.t), *dq, *(sp.diff(jump, x) for x in sig.q)]
        parts = [no_impulse(sp.sympify(x)) for x in parts]
        self._exact = sp.lambdify(args, parts, "mpmath", cse=True)
        self._value = sp.lambdify(args, self.written, "mpmath", cse=True)
        self.n = len(sig.q)

    def __call__(self, t: float, q: np.ndarray) -> float:
        with mpmath.workdps(_DIGITS_ON_THE_WAY):  # doubles would lose s where it is small
            return float(self._value(t, *(mpmath.mpf(float(x)) for x in q)))

    def at(self, t: float, q: np.ndarray) -> tuple[float, float, np.ndarray]:
        """(∂s/∂t, ΔU, ∂s/∂q)."""
        with mpmath.workdps(_DIGITS_ON_THE_WAY):
            v = [float(x) for x in self._exact(t, *(mpmath.mpf(float(x)) for x in q))]
        return v[1], v[2], np.array(v[4:4 + self.n])

    def exact(self, t: Any, q: list) -> dict[str, Any]:
        v = [mpmath.mpf(x) for x in self._exact(t, *q)]
        return {"s": v[0], "s_t": v[1], "jump": v[2], "jump_t": v[3], "s_q": v[4:4 + self.n], "jump_q": v[4 + self.n:]}


class Surfaces:
    """The surfaces of a theory, with points on them."""

    def __init__(self, theory: Any, seed: int = 0) -> None:
        sig = self.sig = theory.sig
        self.rng = np.random.default_rng(seed)
        self.theory = theory
        L = sig.substitute(sp.sympify(theory.lagrangian))
        a = sp.Matrix(sig.substitute(sp.Matrix(theory.acceleration)))
        self.items: list[Surface] = []
        self.points: list[list[tuple[Any, list, list]]] = []
        if not (L.has(sp.Abs, sp.sign, sp.Heaviside) or a.has(sp.Abs, sp.sign, sp.Heaviside)):
            return
        signs, both = take_signs(sp.Matrix([L, *a]))
        forms = as_written(L, *a)
        self.lengths = {1.0} | {abs(float(v)) for x, v in sig.values.items() if v != 0 and str(sig.dims[x]) == "L"}
        with mpmath.workdps(DIGITS + 10):
            for b, s in signs:
                s = Generic._plain(s, signs)
                if not s.free_symbols & {sig.t, *sig.q}:
                    continue
                if s.free_symbols & set(sig.v):
                    raise refuse("unsupported", "force", "it switches with the velocity, which is not supported yet", found=str(s))
                step = Generic._plain((both.subs(b, 1) - both.subs(b, -1)), signs)
                where = self._find(s)
                if not where:
                    # None found. That proves nothing, so the motion must still be able to meet it.
                    jump = -step[0].subs({x: 0 for x in sig.v})
                    self.items.append(Surface(sig, s, jump, True, forms.get(s)))
                    self.points.append([])
                    continue
                sides = Generic._plain(both.subs(b, 1), signs)
                f = sp.lambdify((sig.t, *sig.q, *sig.v), list(step) + list(sides), "mpmath")
                jumps = kinks = sheet = False
                examined = 0
                rest = [mpmath.mpf(0)] * len(sig.v)
                for t, q, v in where:
                    try:
                        still, moving = f(t, *q, *rest), f(t, *q, *v)
                    except ZeroDivisionError:
                        continue
                    examined += 1
                    k = len(step)
                    near = [abs(x) <= mpmath.mpf(10) ** -60 * (abs(y) + abs(x) + abs(z)) or x == 0
                            for x, y, z in zip(still[:k], still[k:], self._sizes(still[k:]))]
                    jumps |= not near[0]
                    sheet |= not is_zero(moving[0] - still[0], size([moving[k], still[k], moving[0]]) * mpmath.mpf(10) ** 5)
                    kinks |= any(abs(x) > mpmath.mpf(10) ** -60 * (abs(x) + abs(y)) for x, y in zip(moving[1:k], moving[k + 1:]) if x != 0)
                if sheet:
                    raise refuse("unsupported", "force", "a vector potential that jumps is a sheet of infinite field, "
                                 "which is not supported yet", found=str(s))
                if not examined:
                    raise refuse("unsupported", "force", "it is singular all along a surface where it switches", found=str(s))
                if jumps or kinks:
                    zero = {x: 0 for x in sig.v}
                    self.items.append(Surface(sig, s, -step[0].subs(zero) if jumps else sp.Integer(0), kinks,
                                              forms.get(s)))
                    self.points.append(where)

    @staticmethod
    def _sizes(values: list) -> list:
        return [abs(x) for x in values]

    def __bool__(self) -> bool:
        return bool(self.items)

    def _find(self, s: sp.Expr, wanted: int = 28) -> list[tuple[Any, list, list]]:
        """States (t, q, v) with (t, q) on the surface, to 100 digits: more of them than there are generators to test.

        Each start descends to the surface along its gradient. Random lines are the fallback, and the only way for a
        surface in time alone.
        """
        sig = self.sig
        f = sp.lambdify((sig.t, *sig.q), s, "mpmath")
        n = len(sig.q)
        out: list[tuple[Any, list, list]] = []
        scales = sorted(self.lengths)
        slope = [no_impulse(sp.diff(s, x)) for x in sig.q]
        if any(x != 0 for x in slope):
            g = sp.lambdify((sig.t, *sig.q), slope, "mpmath")
            for attempt in range(3 * wanted):
                if attempt >= 12 and not out:
                    break
                t = mpmath.mpf(float(self.rng.normal()))
                q = [mpmath.mpf(float(x)) for x in scales[attempt % len(scales)] * self.rng.normal(size=n)]
                found = descend(lambda q, t=t: f(t, *q), lambda q, t=t: g(t, *q), q)
                if found is not None:
                    out.append((t, found, [mpmath.mpf(float(x)) for x in self.rng.normal(size=n)]))
                if len(out) >= wanted:
                    return out
        reach = [mpmath.mpf(0)] + [mpmath.mpf(2) ** k for k in range(-16, 41, 2)]
        stops = sorted({x * r for r in reach for x in (-1, 1)})
        scales = sorted(self.lengths)
        for attempt in range(4 * wanted):
            scale = scales[attempt % len(scales)]
            a, b = ([mpmath.mpf(float(x)) for x in [self.rng.normal(), *(scale * self.rng.normal(size=n))]] for _ in range(2))

            def g(x: Any, a: list = a, b: list = b) -> Any:
                return mpmath.re(f(*(p + x * d for p, d in zip(a, b))))

            try:
                values = [g(x) for x in stops]
            except ZeroDivisionError:
                continue
            spans = [(lo, hi, u) for lo, hi, u, w in zip(stops, stops[1:], values, values[1:]) if u * w < 0]
            # The crossing nearest to the ordinary region, where numbers are of ordinary size.
            for lo, hi, u in sorted(spans, key=lambda z: abs(z[0] + z[1]))[:2]:
                for _ in range(_ROOT_BISECTIONS):
                    mid = (lo + hi) / 2
                    lo, hi = (mid, hi) if g(mid) * u > 0 else (lo, mid)
                p = [x + lo * d for x, d in zip(a, b)]
                out.append((p[0], p[1:], [mpmath.mpf(float(x)) for x in self.rng.normal(size=n)]))
            if len(out) >= wanted:
                break
        return out

    @cached_property
    def data(self) -> list[tuple[int, Any, list, dict[str, Any]]]:
        """(surface, t, q, exact values there) for every point found."""
        out = []
        for k, item in enumerate(self.items):
            for t, q, _ in self.points[k]:
                try:
                    out.append((k, t, q, item.exact(t, q)))
                except ZeroDivisionError:
                    continue  # the law is singular there, as where two particles coincide
        return out

    # -- the classical law -------------------------------------------------

    @cached_property
    def inverse_metric(self) -> np.ndarray:
        return np.linalg.inv(np.array(self.sig.substitute(self.theory.kinetic_metric), dtype=float))

    def settle(self, t: float, q: np.ndarray, sides: dict[int, float]) -> np.ndarray:
        """q moved by about 1e-15 of its size, so that it lies on the given side of each given surface."""
        q = q.copy()
        for _ in range(4):
            for k, side in sides.items():
                _, _, slope = self.items[k].at(t, q)
                steep = float(np.linalg.norm(slope))
                shift = 1e-15 * (float(np.abs(q).max()) or 1.0)
                while steep > 0 and self.items[k](t, q) * side <= 0 and shift < np.inf:
                    q = q + side * shift * slope / steep
                    shift *= 2
        return q

    def rate(self, k: int, t: float, q: np.ndarray, v: np.ndarray) -> float:
        """ds/dt: the normal motion, seen from the surface."""
        s_t, _, normal = self.items[k].at(t, q)
        return float(normal @ v) + s_t

    def cross(self, k: int, t: float, q: np.ndarray, v: np.ndarray, side: float) -> tuple[np.ndarray, float]:
        """The velocity after meeting surface k from the given side (sign of s), and the side it goes to.

        q must be settled on its side of any other surface at the same place, since ΔU may depend on it.
        """
        s_t, jump, normal = self.items[k].at(t, q)
        along = self.inverse_metric @ normal
        a = float(normal @ along)
        if a == 0 or self.items[k].jump == 0:
            return v, -side
        w = float(normal @ v) + s_t
        cost = -side * jump  # from side to −side
        room = w * w - 2 * a * cost
        after = np.sign(w) * np.sqrt(room) if room > 0 else -w
        return v + along * (after - w) / a, -side if room > 0 else side


def preserved(surfaces: Surfaces, move: Any, reverse_time: bool = False) -> bool:
    """Whether a discrete map of (t, q) takes every jump onto an equal jump."""
    for k, t, q, here in surfaces.data:
        if surfaces.items[k].jump == 0:
            continue
        t2, q2 = move(t, q)
        found = False
        for other in surfaces.items:
            if other.jump == 0:
                continue
            there = other.exact(t2, q2)
            scale = size([x * y for x, y in zip(there["s_q"], q2)] + [there["s_t"] * t2, there["s"]]) or mpmath.mpf(1)
            if abs(there["s"]) > mpmath.mpf(10) ** -50 * max(scale, mpmath.mpf(10) ** -50):
                continue
            _, image = move(mpmath.mpf(0), here["s_q"])  # the normal, carried along
            facing = mpmath.sign(mpmath.fsum(x * y for x, y in zip(image, there["s_q"])))
            found |= abs(here["jump"] - facing * there["jump"]) <= mpmath.mpf(10) ** -50 * abs(here["jump"])
        if not found:
            return False
    return True
