"""Problems and states: initial conditions and the trajectories they produce.

The three levels of the design are:

- a `Theory` (fields and laws, from `World.theory()`),
- a `Problem`: a theory together with initial conditions,
- a `Trajectory`: a state history solving one problem, tagged with its frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np
import sympy as sp
from scipy.integrate import DOP853
from scipy.optimize import brentq

from phi.core.description import Described, Description
from phi.core.euclidean import FRAME, POINT, VECTOR
from phi.core.refusal import Finding, Refusal, refuse
from phi.particle.theory import Theory

_FINEST = 1e-13  # the tightest tolerance worth asking of double precision
_MAX_EVALUATIONS = 2_000_000  # of the acceleration, per run


_MARGIN = 7  # a feature is followed for this many of its own durations on each side


class _TooManySteps(Exception):
    pass


_MAX_HALVINGS = 6  # a step is examined on at most 2**6 pieces


class _Features:
    """Places along a motion where the force may change abruptly, read off its formula.

    Three kinds: a sign or absolute value that switches; an exponential whose
    exponent peaks or crosses zero (a pulse, a barrier, a step); a denominator
    that passes through a minimum (a narrow attractor). Between two states of
    a step each is found from its value and rate of change at both ends.
    """

    def __init__(self, theory: Theory) -> None:
        sig = theory.sig
        a = sp.Matrix(sig.substitute(theory.acceleration))
        switches = {f.args[0] for f in a.atoms(sp.Abs, sp.sign)}
        exponents = {f.args[0] for f in a.atoms(sp.exp)}
        exponents |= {2 * x for f in a.atoms(sp.tanh, sp.sinh, sp.cosh) for x in f.args}
        bases = {f.base for f in a.atoms(sp.Pow) if f.exp.is_number and f.exp.is_negative and f.base.free_symbols}
        self.kinds = ["switch"] * len(switches) + ["exponent"] * len(exponents) + ["base"] * len(bases)
        values = [*switches, *exponents, *bases]
        rates = [sp.diff(u, sig.t) + sum((sp.diff(u, x) * w for x, w in zip(sig.q, sig.v)), sp.Integer(0)) for u in values]
        args = (sig.t, *sig.q, *sig.v)
        self._f = sp.lambdify(args, [*values, *rates], "numpy", cse=True) if values else None

    def __bool__(self) -> bool:
        return bool(self.kinds)

    def at(self, t: float, y: np.ndarray) -> np.ndarray:
        """Values and rates, as a 2 × (number of features) array."""
        return np.array(self._f(t, *y), dtype=float).reshape(2, -1)

    def skipped(self, t0: float, t1: float, u0: np.ndarray, u1: np.ndarray, path: Any) -> tuple[float, float] | None:
        """The first feature inside a step that the step is too long to resolve: its time and duration."""
        h = abs(t1 - t0)
        way = np.sign(t1 - t0)
        found = []
        for k, kind in enumerate(self.kinds):
            def value(t: float, k: int = k) -> float:
                return self.at(t, path(t))[0, k]

            def rate(t: float, k: int = k) -> float:
                return self.at(t, path(t))[1, k]

            if kind != "base" and u0[0, k] * u1[0, k] < 0:
                t = brentq(value, t0, t1, xtol=1e-15 * max(abs(t0), abs(t1), h))
                found.append((t, 0.0 if kind == "switch" else 1 / max(abs(rate(t)), 1e-300)))
            turning = (u0[1, k] * way, u1[1, k] * way)
            if kind != "switch" and turning[0] * turning[1] < 0 and (turning[0] > 0) == (kind == "exponent"):
                t = brentq(rate, t0, t1, xtol=1e-15 * max(abs(t0), abs(t1), h))
                d = 1e-4 * h
                bend = abs(rate(t + d) - rate(t - d)) / (2 * d)
                if kind == "base":
                    bend /= max(abs(value(t)), 1e-300)
                elif value(t) < -700:  # the exponential is below 10⁻³⁰⁰ even at its largest
                    continue
                found.append((t, 1 / np.sqrt(max(bend, 1e-300))))
        found = [(t, max(d, 1e-12 * max(abs(t), h))) for t, d in found if h > 2 * d]
        return min(found, key=lambda x: way * x[0]) if found else None


def _leaves(domain: Any, a: np.ndarray, b: np.ndarray, va: np.ndarray, vb: np.ndarray, h: float) -> bool:
    """Whether the path of one particle over one step leaves the domain.

    The signed distance bounds how far a point is from the wall, so a piece of
    path shorter than the sum of the distances at its ends cannot reach it.
    Longer pieces are halved along the cubic through both states, so a thin
    obstacle is not jumped over.
    """
    tol = 1e-9 * max(1.0, float(np.abs(np.asarray(domain.bounds(), dtype=float)).max()))

    def point(s: float) -> np.ndarray:
        return ((2 * s**3 - 3 * s**2 + 1) * a + (s**3 - 2 * s**2 + s) * h * va
                + (-2 * s**3 + 3 * s**2) * b + (s**3 - s**2) * h * vb)

    def depth(x: np.ndarray) -> float:
        return -float(domain.sdf(x.reshape(1, -1))[0])

    # The cubic is no longer than this between two parameters, so the test is safe for curved pieces.
    speed = float(np.linalg.norm(b - a) * 1.5 + abs(h) * max(np.linalg.norm(va), np.linalg.norm(vb)))
    pieces = [(0.0, 1.0, depth(a), depth(b), 0)]
    while pieces:
        s0, s1, d0, d1, level = pieces.pop()
        if d0 < -tol or d1 < -tol:
            return True
        if speed * (s1 - s0) <= d0 + d1 or level == _MAX_HALVINGS:
            continue
        sm = 0.5 * (s0 + s1)
        dm = depth(point(sm))
        pieces += [(sm, s1, dm, d1, level + 1), (s0, sm, d0, dm, level + 1)]
    return False


@dataclass(frozen=True, eq=False)
class Trajectory:
    """Sampled phase-space history (t, q, v) of the particle.

    Attributes:
        t: Times, shape (T,).
        q: Positions, shape (T, n): every particle's coordinates, stacked.
        v: Velocities, shape (T, n).
        frame: The frame positions and velocities are expressed in.
        error: Estimated largest error of q and v, relative to the size of the motion.
    """

    t: np.ndarray
    q: np.ndarray
    v: np.ndarray
    frame: Description
    theory: Theory
    error: float = 0.0

    def __len__(self) -> int:
        return len(self.t)

    def particle(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """Positions and velocities of particle i (0-based) in a system, each of shape (N_samples, dim)."""
        d = self.theory.sig.dim
        return self.q[:, i * d:(i + 1) * d], self.v[:, i * d:(i + 1) * d]

    def positions(self) -> Described:
        """Positions as frame-tagged points."""
        return Described(self.q, POINT, {FRAME: self.frame})

    def velocities(self) -> Described:
        """Velocities as frame-tagged vectors."""
        return Described(self.v, VECTOR, {FRAME: self.frame})

    def evaluate(self, expr: sp.Expr) -> np.ndarray:
        """Evaluate an expression of (t, q, v) at every sample, e.g. a conserved quantity."""
        f = self.theory.numeric(expr)
        return np.array([float(f(t, q, v)) for t, q, v in zip(self.t, self.q, self.v)])


@dataclass(frozen=True, eq=False)
class Problem:
    """A theory with initial conditions at time t0."""

    theory: Theory
    q0: Any
    v0: Any
    t0: float = 0.0

    def __post_init__(self) -> None:
        n = self.theory.sig.q.shape[0]  # all configuration coordinates (every particle)
        q0 = np.asarray(self.q0, dtype=float).reshape(-1)
        v0 = np.asarray(self.v0, dtype=float).reshape(-1)
        if q0.shape != (n,) or v0.shape != (n,):
            raise ValueError(f"Initial positions and velocities must have {n} components in total.")
        domain, d = self.theory.sig.domain, self.theory.sig.dim
        if domain is not None:
            tol = 1e-9 * max(1.0, float(np.abs(np.asarray(domain.bounds(), dtype=float)).max()))
            outside = [i for i, s in enumerate(domain.sdf(q0.reshape(-1, d))) if s > tol]
            if outside:
                raise Refusal(
                    Finding("impossible_state", f"initial position of particle {i}", "a particle must start inside the domain",
                            expected="signed distance <= 0", found=float(domain.sdf(q0.reshape(-1, d))[i]))
                    for i in outside
                )
        object.__setattr__(self, "q0", q0)
        object.__setattr__(self, "v0", v0)

    def solve(self, t1: float, steps: int = 1000, precision: float = 1e-6) -> Trajectory:
        """Solve up to time t1 and report the motion at `steps` equal intervals.

        The integrator (Dormand–Prince of order 8) chooses its own steps, so
        `steps` sets where the motion is reported, not how well it is resolved.

        Args:
            precision: The error allowed, relative to the size of the motion. The
                error is estimated by solving again with tighter tolerances, until
                two runs agree; a motion that cannot be resolved this well is refused.

        Agreement between two runs proves nothing if both stepped over the same
        thing, so pulses, barriers, switches and narrow attractors are looked
        for in the formula of the force, and passed through in small steps.

        A motion that runs into a singularity, or would leave its domain (walls
        have no dynamics yet), is refused with the last time that is valid.
        """
        if steps < 1:
            raise ValueError("steps must be >= 1.")
        if not 1e-10 <= precision < 1:
            raise refuse("malformed", "precision", "must lie between 1e-10 and 1", found=precision)
        ts = np.linspace(self.t0, t1, steps + 1)
        n = self.theory.sig.q.shape[0]
        tolerance = max(precision * 1e-3, 1e-11)
        fine, stopped_fine = self._integrate(ts, tolerance)
        while True:  # tighten until two runs agree, or double precision is exhausted
            tolerance = max(tolerance * 1e-2, _FINEST)
            (coarse, stopped), (fine, stopped_fine) = (fine, stopped_fine), self._integrate(ts, tolerance)
            k = min(len(coarse), len(fine))  # samples reached by both
            error, resolved = self._error(coarse[:k], fine[:k], n, precision)
            if resolved is None or tolerance == _FINEST:
                break

        whole = k == len(ts) and not (stopped or stopped_fine)
        good = k if resolved is None else resolved
        qs, vs = fine[:good, :n], fine[:good, n:]
        self._check_domain(ts[:good], qs, vs)
        if not whole or resolved is not None:
            raise refuse("unsupported", "trajectory", "the motion must be resolved to the precision asked for",
                         expected={"relative_error": precision},
                         found="the motion cannot be followed further: it reaches a singularity, or becomes too fast" if not whole else {"relative_error": error},
                         remedy={"solve_until": float(ts[max(good - 1, 0)])})
        return Trajectory(ts, fine[:, :n], fine[:, n:], self.theory.sig.frame, self.theory, error)

    @cached_property
    def _features(self) -> _Features:
        return _Features(self.theory)

    def _scales(self, duration: float) -> tuple[float, float]:
        """Typical position and velocity, for absolute tolerances: from the initial state and forces."""
        a = float(np.abs(self.theory.acceleration_function(self.t0, self.q0, self.v0)).max())
        T = abs(duration) or 1.0
        speed = float(np.abs(self.v0).max()) or a * T
        length = float(np.ptp(self.q0)) or float(np.abs(self.q0).max()) or speed * T
        return length or 1.0, speed or length / T or 1.0

    def _integrate(self, ts: np.ndarray, tolerance: float) -> tuple[np.ndarray, bool]:
        """The states at `ts` as far as the integrator gets, and whether it stopped early."""
        accelerate = self.theory.acceleration_function
        n = self.theory.sig.q.shape[0]
        length, speed = self._scales(ts[-1] - ts[0])
        span = abs(ts[-1] - ts[0])
        step = span / (len(ts) - 1)
        evaluations = 0

        def rate(t: float, y: np.ndarray) -> np.ndarray:
            nonlocal evaluations
            evaluations += 1
            if evaluations > _MAX_EVALUATIONS:
                raise _TooManySteps
            return np.concatenate([y[n:], accelerate(t, y[:n], y[n:])])

        ordinary = min(max(step, span / 1000), span / 100) or np.inf
        scale = tolerance * np.repeat([length, speed], n)

        def start(t: float, y: np.ndarray, end: float, longest: float) -> DOP853:
            return DOP853(rate, t, y, end, rtol=tolerance, atol=scale, max_step=longest)

        out = [np.concatenate([self.q0, self.v0])]
        direction = np.sign(ts[-1] - ts[0]) or 1.0
        t, y = float(ts[0]), out[0]
        plan: list[tuple[float, float]] = []  # (until, longest step) while passing through a feature
        try:
            with np.errstate(all="ignore"):
                look = self._features.at(t, y) if self._features else None
                solver = start(t, y, float(ts[-1]), ordinary)
                while direction * (ts[-1] - t) > 0:
                    solver.step()
                    if solver.status == "failed" or not np.isfinite(solver.y).all():
                        return np.array(out), True
                    path = solver.dense_output()
                    if self._features:
                        seen = self._features.at(solver.t, solver.y)
                        jumped = None if plan else self._features.skipped(t, solver.t, look, seen, path)
                        if jumped is not None:  # go back, stop just before it, and pass through slowly
                            when, lasting = jumped
                            before = max(direction * (when - _MARGIN * direction * lasting), direction * t) * direction
                            after = min(direction * (when + _MARGIN * direction * lasting), direction * ts[-1]) * direction
                            plan = [(before, ordinary), (after, lasting / 3)]
                            if before == t:
                                plan.pop(0)
                            solver = start(t, y, *plan[0])
                            continue
                        look = seen
                    t, y = float(solver.t), solver.y
                    reached = len(out)
                    while reached < len(ts) and direction * (t - ts[reached]) >= 0:
                        reached += 1
                    if reached > len(out):
                        out.extend(path(ts[len(out):reached]).T)
                    if solver.status == "finished" and direction * (ts[-1] - t) > 0:
                        plan.pop(0)
                        solver = start(t, y, *(plan[0] if plan else (float(ts[-1]), ordinary)))
        except (_TooManySteps, ValueError, ZeroDivisionError):
            return np.array(out), True
        return np.array(out), False

    @staticmethod
    def _error(coarse: np.ndarray, fine: np.ndarray, n: int, precision: float) -> tuple[float, int | None]:
        """The largest relative difference, and the first sample where it exceeds the precision (or None)."""
        worst = np.zeros(len(fine))
        for part in (slice(0, n), slice(n, 2 * n)):
            extent = np.maximum.accumulate(np.abs(fine[:, part] - fine[0, part]).max(axis=1))
            extent = np.maximum(extent, max(np.ptp(fine[0, part]), np.abs(fine[0, part]).max()))
            gap = np.abs(coarse[:, part] - fine[:, part]).max(axis=1)
            worst = np.maximum(worst, np.divide(gap, extent, out=np.zeros_like(gap), where=extent > 0))
        bad = np.flatnonzero(worst > precision)
        return float(worst.max()), int(bad[0]) if bad.size else None

    def _check_domain(self, ts: np.ndarray, qs: np.ndarray, vs: np.ndarray) -> None:
        """Refuse a motion that leaves the domain."""
        domain, d = self.theory.sig.domain, self.theory.sig.dim
        if domain is None or len(ts) < 2:
            return
        h = float(ts[1] - ts[0])
        findings = []
        for i in range(qs.shape[1] // d):
            q, v = qs[:, i * d:(i + 1) * d], vs[:, i * d:(i + 1) * d]
            for k in range(len(ts) - 1):
                if _leaves(domain, q[k], q[k + 1], v[k], v[k + 1], h):
                    findings.append(Finding(
                        "unsupported", f"trajectory of particle {i}",
                        "walls have no dynamics yet, so a motion must stay inside the domain",
                        found={"leaves_after": float(ts[k])}, remedy={"solve_until": float(ts[k])}))
                    break
        if findings:
            raise Refusal(findings)
