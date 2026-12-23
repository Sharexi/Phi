"""Symmetries and conserved quantities of a rigid body.

The centre of mass moves as a particle, and its symmetries are those of that
particle. The orientation has symmetries of its own, in two kinds: turning the
body in space, R → exp(ε κ×) R, and turning it about its own axes,
R → R exp(−ε β×). With a time shift τ, the change of the motion vanishes iff

- β commutes with the inertia, [β×, I] = 0, and
- [κ×, h] = τ ḣ for the tide h, unless the three moments are equal: such a
  body feels no tide at all.

These are symmetries of the *motion*. They follow from the inertia, so a cube
has every one of them although its shape has 24 rotations; the shape's own
symmetries are `Body.symmetry`.

The charge is Q = κ·RΠ − β·Π − τ E. Each one is checked twice: it is constant
along the motion, and its Poisson flow is the symmetry it came from.
"""

from __future__ import annotations

from dataclasses import dataclass

import mpmath
import numpy as np
import sympy as sp

from phi.body.orientation import from_quaternion
from phi.body.theory import BodyTheory, hat
from phi.mechanics.branches import per_branch, take_signs, tidy
from phi.mechanics.exact import DIGITS, Generic, null_space, size
from phi.particle.symmetry import SymmetryReport, symmetries


@dataclass(frozen=True)
class Turning:
    """A symmetry of the motion of the orientation: a time shift, a rotation in space, a rotation about body axes."""

    tau: float
    space: tuple[float, float, float]
    body: tuple[float, float, float]

    def describe(self) -> str:
        def fmt(v: tuple[float, ...]) -> str:
            return "(" + ", ".join(f"{x + 0.0:g}" for x in v) + ")"

        parts = []
        if self.tau:
            parts.append("time translation" if not (any(self.space) or any(self.body)) else f"time shift {self.tau:g}")
        if any(self.space):
            parts.append(f"turning about {fmt(self.space)} in space")
        if any(self.body):
            parts.append(f"turning about {fmt(self.body)} in the body")
        return " + ".join(parts)


@dataclass(frozen=True)
class TurningCharge:
    """A conserved quantity of the orientation, as a function of (t, R, Ω)."""

    name: str
    expression: sp.Expr
    generator: Turning
    conserved: bool
    generates: bool


@dataclass(frozen=True)
class BodySymmetryReport:
    """Symmetries of the centre and of the orientation, which move independently."""

    centre: SymmetryReport
    turning: tuple[Turning, ...]
    conserved: tuple[TurningCharge, ...]

    def __str__(self) -> str:
        lines = ["Centre of mass:", *("  " + x for x in str(self.centre).splitlines()), "Orientation:"]
        lines += [f"  - {g.describe()}" for g in self.turning] or ["  (none)"]
        lines.append("Conserved quantities of the orientation:")
        lines += [f"  - {c.name}: {c.expression}" for c in self.conserved] or ["  (none)"]
        return "\n".join(lines)


def _turning_algebra(theory: BodyTheory, seed: int) -> list[Turning]:
    axes = theory.body.free_axes
    zero = (0.0, 0.0, 0.0)
    own = [Turning(0.0, zero, tuple(float(x) for x in a)) for a in axes]
    if len(axes) == 3:  # equal moments: no tide turns it
        free = [Turning(1.0, zero, zero), *(Turning(0.0, tuple(map(float, e)), zero) for e in np.eye(3))]
        return free + own
    h, t = theory.tide, theory.sig.t
    rate = per_branch(lambda m: sp.diff(m, t), h)
    columns = [-rate, *(hat(sp.eye(3)[:, k]) * h - h * hat(sp.eye(3)[:, k]) for k in range(3))]
    A = sp.Matrix([[c[i, j] for c in columns] for i in range(3) for j in range(i, 3)])
    with mpmath.workdps(DIGITS):
        f = Generic(theory.sig, A, np.random.default_rng(seed))
        rng = np.random.default_rng(seed + 1)
        rows = []
        for branch in f.branches:
            for _ in range(8):
                here = [mpmath.mpf(float(x)) for x in rng.normal(size=7)]
                for row in f(here[0], here[1:4], here[4:7], branch=branch):
                    top = size(x for r in [row] for x in r)
                    rows.append([x if abs(x) > mpmath.mpf(10) ** -60 * top else mpmath.mpf(0) for x in row])
        if _switches(theory, h):  # at a fixed time, which a time shift would move
            rows.append([mpmath.mpf(1)] + [mpmath.mpf(0)] * 3)
        found = null_space(rows, 4)
    return [Turning(float(g[0]), tuple(float(x) for x in g[1:]), zero) for g in found] + own


def _switches(theory: BodyTheory, h: sp.Matrix) -> bool:
    """Whether the tide changes its formula at some instant: a sign of t on which it really depends."""
    signs, m = take_signs(sp.Matrix(theory.sig.substitute(h)))
    return any(s.has(theory.sig.t) and any(sp.simplify(x) != 0 for x in m.subs(b, 1) - m.subs(b, -1)) for b, s in signs)


def _charge(theory: BodyTheory, g: Turning) -> sp.Expr:
    """κ·RIΩ − β·IΩ − τE, with the sign that makes a pure energy positive."""
    k, b = (sp.Matrix([sp.nsimplify(x, rational=True) for x in v]) for v in (g.space, g.body))
    tau = sp.nsimplify(g.tau, rational=True)
    pure = tau != 0 and not any(g.space) and not any(g.body)
    Q = k.dot(theory.spin) + b.dot(theory.inertia * theory.Omega) - tau * theory.turning_energy
    return tidy(sp.expand(-Q if pure else Q))


def _checks(theory: BodyTheory, g: Turning, C: sp.Expr, seed: int) -> tuple[bool, bool]:
    """Constant along the motion, and generating the symmetry: at random states, relative to the size of the terms."""
    rng = np.random.default_rng(seed)
    sig = theory.sig
    args = (sig.t, *sig.q, *sig.v, *theory.R, *theory.Omega)
    parts = [sp.diff(C, sig.t), *(sp.diff(C, r) for r in theory.R), *(sp.diff(C, w) for w in theory.Omega)]
    rates = [sp.Integer(1), *(theory.R * hat(theory.Omega)), *theory.angular_acceleration]
    drift = sp.lambdify(args, [sig.substitute(a * b) for a, b in zip(parts, rates)], "numpy")

    # The flow of C on (R, Π), against δR = κ×R + R(β×) − τṘ-part, δΠ likewise.
    Cp = theory.to_phase_space(C)
    H = theory.to_phase_space(theory.turning_energy)
    k, b = sp.Matrix(g.space), sp.Matrix(g.body)
    tau = sp.Float(g.tau)
    flip = -1 if g.tau and not any(g.space) and not any(g.body) else 1
    want_R = hat(k) * theory.R + theory.R * hat(b)
    want_Pi = theory.Pi.cross(b)
    gap: list[sp.Expr] = []
    back = dict(zip(theory.Pi, theory.inertia * theory.Omega))
    for x, w in [*zip(theory.R, want_R), *zip(theory.Pi, want_Pi)]:
        gap.append((theory.bracket(x, Cp) - flip * (w - tau * theory.bracket(x, H))).subs(back, simultaneous=True))
    flow = sp.lambdify(args, [sig.substitute(x) for x in gap], "numpy")
    known = sp.lambdify(args, [sig.substitute(theory.bracket(x, Cp).subs(back, simultaneous=True))
                               for x in [*theory.R, *theory.Pi]], "numpy")
    still = generates = True
    moments = theory.body.principal[0]
    for _ in range(6):
        state = [rng.normal(), *rng.normal(size=6), *from_quaternion(rng.normal(size=4)).reshape(-1), *rng.normal(size=3)]
        terms = np.asarray(drift(*state), dtype=float)
        still &= abs(terms.sum()) <= 1e-10 * np.abs(terms).max()
        off, whole = (np.asarray(f(*state), dtype=float) for f in (flow, known))
        for part in (slice(0, 9), slice(9, 12)):
            unit = 1.0 if part.start == 0 else float(moments[-1])
            generates &= np.abs(off[part]).max() <= 1e-10 * max(np.abs(whole[part]).max(), unit)
    return bool(still), bool(generates)


def body_symmetries(theory: BodyTheory, seed: int = 0) -> BodySymmetryReport:
    """The symmetries of the motion of a rigid body, with their conserved quantities."""
    found = _turning_algebra(theory, seed)
    charges = []
    for g in found:
        C = _charge(theory, g)
        if g.tau and not (any(g.space) or any(g.body)):
            name = "energy of turning"
        elif g.tau:
            name = "charge of " + g.describe()
        elif any(g.space):
            name = "spin along ({:g}, {:g}, {:g}) in space".format(*g.space)
        else:
            name = "spin along ({:g}, {:g}, {:g}) in the body".format(*g.body)
        charges.append(TurningCharge(name, C, g, *_checks(theory, g, C, seed)))
    return BodySymmetryReport(symmetries(theory.centre), tuple(found), tuple(charges))
