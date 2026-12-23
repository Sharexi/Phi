"""Problems and states: initial conditions and the trajectories they produce.

The three levels of the design are:

- a `Theory` (fields and laws, from `World.theory()`),
- a `Problem`: a theory together with initial conditions,
- a `Trajectory`: a state history solving one problem, tagged with its frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from itertools import permutations
from typing import Any

import numpy as np
import sympy as sp
from scipy.integrate import DOP853

from phi.core.description import Described, Description
from phi.core.euclidean import FRAME, POINT, VECTOR
from phi.core.refusal import Finding, Refusal, refuse
from phi.mechanics.intervals import compile_bounds
from phi.mechanics.surfaces import Surfaces
from phi.particle.theory import Theory

_FINEST = 1e-13  # the tightest tolerance worth asking of double precision
_MAX_EVALUATIONS = 5_000_000  # of the acceleration, per run
_MAX_EVENTS = 20_000  # reflections and crossings, per run
_MAX_PIECES = 20_000  # into which one step is divided when looking for features


class _TooManySteps(Exception):
    pass


@dataclass
class _Slow:
    """An interval of time to be passed through in steps no longer than `step`, because of one feature."""

    start: float
    end: float
    step: float
    feature: int


class _Features:
    """Finds what a step would jump over, from bounds of the force formula along the whole step.

    Two kinds of term can be large somewhere inside a step and invisible at its
    ends: an exponential, and a power that is negative or high. For each, the
    logarithm u of the term is bounded on pieces of the path (interval
    arithmetic), and pieces are halved until u varies by at most 1 on each or
    is negligible. A term resolved only on pieces much shorter than the step
    needs shorter steps there. Nothing is assumed about the number of peaks.
    """

    def __init__(self, theory: Theory) -> None:
        sig = theory.sig
        a = sp.Matrix(sig.substitute(theory.acceleration))
        a = a.applyfunc(lambda x: x.rewrite(sp.exp) if x.has(sp.sinh, sp.cosh, sp.tanh, sp.coth) else x)
        exponents = sorted({f.args[0] for f in a.atoms(sp.exp) if f.free_symbols}, key=sp.default_sort_key)
        powers = sorted({f for f in a.atoms(sp.Pow) if f.exp.is_number and f.base.free_symbols and f.base is not sp.E
                         and (f.exp < 0 or f.exp > 4)}, key=sp.default_sort_key)
        steepest: dict[sp.Expr, sp.Expr] = {}
        for f in powers:
            if abs(f.exp) >= abs(steepest.get(f.base, sp.Integer(0))):
                steepest[f.base] = f.exp
        self.logs = [*exponents, *(n * sp.log(sp.Abs(x)) for x, n in steepest.items())]
        self.exponential = [True] * len(exponents) + [False] * len(steepest)
        args = [sig.t, *sig.q, *sig.v]
        rates = []
        # q̇, which is v unless the theory uses other variables for the velocity.
        flow = getattr(theory, "flow", None)
        flow = sig.v if flow is None else sig.substitute(flow)
        self.speed = getattr(theory, "flow_function", None)
        for u in self.logs:
            inner, factor = (u, 1) if not u.has(sp.log) or u in exponents else (u.args[-1].args[0].args[0], u.args[0])
            du = sp.diff(inner, sig.t) + sum((sp.diff(inner, x) * w for x, w in zip(sig.q, flow)), sp.Integer(0))
            rates.append(du if factor == 1 and u in exponents else factor * du / inner)
        self.bounds = [compile_bounds(u, args) for u in self.logs]
        self.rates = [compile_bounds(du, args) for du in rates]
        self.n = sig.q.shape[0]

    def __bool__(self) -> bool:
        return bool(self.logs)

    def _boxes(self, t0: float, h: float, a: np.ndarray, b: np.ndarray, path: Any) -> tuple[list, list]:
        """Boxes around the path on the pieces [a, b] (fractions of the step), and points at their middles."""
        n = self.n
        ta, tb = t0 + h * a, t0 + h * b
        ya, yb, ym = path(ta), path(tb), path((ta + tb) / 2)
        third = (tb - ta) / 3
        qa, qb, va, vb = ya[:n], yb[:n], ya[n:], yb[n:]
        da, db = (va, vb) if self.speed is None else (self.speed(ta, qa, va), self.speed(tb, qb, vb))
        q = np.stack([qa, qa + da * third, qb - db * third, qb, ym[:n]])
        v = np.stack([va, vb, ym[n:]])
        spread = 0.5 * (v.max(axis=0) - v.min(axis=0))
        box = [(np.minimum(ta, tb), np.maximum(ta, tb)), *zip(q.min(axis=0), q.max(axis=0)),
               *zip(v.min(axis=0) - spread, v.max(axis=0) + spread)]
        middle = [((ta + tb) / 2,) * 2, *((x, x) for x in ym)]
        return box, middle

    def _range(self, k: int, t0: float, h: float, a: np.ndarray, b: np.ndarray, path: Any) -> tuple[np.ndarray, np.ndarray]:
        box, middle = self._boxes(t0, h, a, b, path)
        lo, hi = self.bounds[k](box)
        at = self.bounds[k](middle)
        r = self.rates[k](box)
        swing = np.maximum(np.abs(r[0]), np.abs(r[1])) * np.abs(h) * (b - a) / 2
        lo2, hi2 = at[0] - swing, at[1] + swing
        return np.fmax(lo, np.where(np.isnan(lo2), -np.inf, lo2)), np.fmin(hi, np.where(np.isnan(hi2), np.inf, hi2))

    def hidden(self, t0: float, t1: float, path: Any, covered: set[int]) -> _Slow | None:
        """The first feature inside a step that the step is too long to resolve."""
        h = t1 - t0
        first: _Slow | None = None
        quarters = np.arange(4) / 4
        for k in range(len(self.logs)):
            if k in covered:
                continue
            a, b = quarters, quarters + 0.25
            exponential = self.exponential[k]
            ends = self._range(k, t0, h, np.array([0.0, 1.0]), np.array([0.0, 1.0]), path)[1]
            visible = float(np.max(ends))  # what the integrator sees at the ends of the step
            crosses = exponential and ends[0] * ends[1] < 0 and np.abs(ends).min() > 4.0  # a switch, as in 1/(1 + eᵘ)
            # A power has no absolute scale: only what rises above its size at the ends can be hidden.
            floor = -60.0 if exponential else visible + 1.0
            done_a, done_b, done_hi, done_near = [], [], [], []
            for _ in range(48):
                lo, hi = self._range(k, t0, h, a, b, path)
                floor = max(floor, float(np.max(lo)) - 60.0)  # next to the largest, the rest is negligible
                alive = hi > floor
                if exponential:
                    alive &= lo < 60.0
                fine = alive & (hi - lo <= 1.0)
                done_a.append(a[fine])
                done_b.append(b[fine])
                done_hi.append(hi[fine])
                done_near.append(np.abs(hi[fine]) <= 4.0)
                a, b = a[alive & ~fine], b[alive & ~fine]
                if not a.size:
                    break
                if a.size > _MAX_PIECES:
                    return _Slow(t0, t1, abs(h) / 16, -1)  # too much is happening: look again in shorter steps
                m = (a + b) / 2
                a, b = np.concatenate([a, m]), np.concatenate([m, b])
            else:  # never resolved: a singularity on the path
                done_a.append(a)
                done_b.append(b)
                done_hi.append(np.full_like(a, np.inf))
                done_near.append(np.full(a.shape, True))
            starts, stops, tops, near = (np.concatenate(x) for x in (done_a, done_b, done_hi, done_near))
            if not starts.size:
                continue
            order = np.argsort(starts)
            starts, stops, tops, near = starts[order], stops[order], tops[order], near[order]
            breaks = np.flatnonzero(starts[1:] > stops[:-1] + 1e-15) + 1
            for part in np.split(np.arange(starts.size), breaks):
                if tops[part].max() <= visible + 1.0 and not (crosses and near[part].any()):
                    continue  # nothing here that the ends of the step do not show
                core = tops[part] >= tops[part].max() - 2.0
                if crosses:
                    core |= near[part]
                width = float((stops[part] - starts[part])[core].min())
                step = 2 * width * abs(h)
                if step >= abs(h):
                    continue
                found = _Slow(t0 + h * float(starts[part[0]]), t0 + h * float(stops[part[-1]]), step, k)
                if first is None or (found.start - first.start) * h < 0:
                    first = found
                break
        return first


class _Meetings:
    """Where a motion meets a wall of the domain, a jump of the potential or a switch of the force."""

    def __init__(self, theory: Theory) -> None:
        sig = theory.sig
        self.domain, self.dim, self.n = sig.domain, sig.dim, sig.q.shape[0]
        self.surfaces = Surfaces(theory)
        self.accelerate = theory.acceleration_function
        args = [sig.t, *sig.q]
        self.bounds = [compile_bounds(x.written, args) for x in self.surfaces.items]
        self.size = 1.0
        self.reach = 0.0  # the largest distance from the origin in this run: the scale on which places are told apart
        if self.domain is not None:
            self.size = max(1e-300, float(np.abs(np.asarray(self.domain.bounds(), dtype=float)).max()))

    def __bool__(self) -> bool:
        return self.domain is not None or bool(self.surfaces)

    def sides(self, t: float, q: np.ndarray) -> np.ndarray:
        return np.array([1.0 if x(t, q) >= 0 else -1.0 for x in self.surfaces.items])

    def _outside(self, y: np.ndarray, i: int) -> np.ndarray:
        """Signed distance of particle i, for one or many states given as columns."""
        q = y[i * self.dim:(i + 1) * self.dim]
        return self.domain.sdf(np.atleast_2d(q.T if q.ndim > 1 else q))

    def first(self, t0: float, t1: float, path: Any, side: np.ndarray) -> tuple[float, str, int] | None:
        """The earliest meeting inside a step: (time, "wall" or "surface", which one)."""
        found: list[tuple[float, str, int]] = []
        h = t1 - t0
        self.reach = max(self.reach, *(float(np.abs(path(t)[:self.n]).max()) for t in (t0, t1)))
        if self.domain is not None:
            for i in range(self.n // self.dim):
                t = self._first_exit(t0, h, path, i)
                if t is not None:
                    found.append((t, "wall", i))
        for k, item in enumerate(self.surfaces.items):
            t = self._first_crossing(t0, h, path, k, item, side[k])
            if t is not None:
                found.append((t, "surface", k))
        return min(found, key=lambda x: x[0] * np.sign(h)) if found else None

    def _bisect(self, t0: float, h: float, lo: float, hi: float, beyond: Any) -> float:
        for _ in range(80):
            mid = (lo + hi) / 2
            if mid in (lo, hi):
                break
            lo, hi = (lo, mid) if beyond(t0 + h * mid) else (mid, hi)
        return t0 + h * lo

    def _first_exit(self, t0: float, h: float, path: Any, i: int) -> float | None:
        """The signed distance bounds how far a point is from the wall, so short pieces far from it are safe."""
        d, n = self.dim, self.n
        tol = 1e-13 * self.size
        stack = [(0.0, 1.0)]
        depth = {0.0: 0.0, 1.0: 0.0}

        def look(points: np.ndarray) -> None:
            for x, s in zip(points, self._outside(path(t0 + h * points), i)):
                depth[float(x)] = -float(s)

        grid = np.linspace(0, 1, 9)
        look(grid)
        speeds = path(t0 + h * grid)[n + i * d:n + (i + 1) * d]
        speed = 1.2 * float(np.linalg.norm(speeds, axis=0).max()) * abs(h)
        stack = [(float(x), float(y)) for x, y in zip(grid, grid[1:])][::-1]
        while stack:
            x, y = stack.pop()
            if depth[x] < -tol:
                return t0 + h * x
            if depth[y] < -tol and (y - x) * speed < 1e-3 * self.size:
                return self._bisect(t0, h, x, y, lambda t: float(self._outside(path(t), i)[0]) > tol)
            if (y - x) * speed <= depth[x] + depth[y]:
                continue
            if y - x < 2.0**-12:
                if depth[y] < -tol:
                    return self._bisect(t0, h, x, y, lambda t: float(self._outside(path(t), i)[0]) > tol)
                continue
            m = (x + y) / 2
            look(np.array([m]))
            stack += [(m, y), (x, m)]
        return None

    def _first_crossing(self, t0: float, h: float, path: Any, k: int, item: Any, side: float) -> float | None:
        def beyond(t: float) -> bool:
            return item(t, path(t)[:self.n]) * side < 0

        a, b = np.arange(4) / 4, np.arange(1, 5) / 4
        for _ in range(13):
            ta, tb = t0 + h * a, t0 + h * b
            ya, yb = path(ta), path(tb)
            third = (tb - ta) / 3
            q = np.stack([ya[:self.n], ya[:self.n] + ya[self.n:] * third, yb[:self.n] - yb[self.n:] * third, yb[:self.n]])
            lo, hi = self.bounds[k]([(np.minimum(ta, tb), np.maximum(ta, tb)), *zip(q.min(axis=0), q.max(axis=0))])
            near = (lo <= 0) & (hi >= 0) if side > 0 else (hi >= 0) & (lo <= 0)
            a, b = a[near], b[near]
            if not a.size:
                return None
            if a.size > 64:
                break
            m = (a + b) / 2
            a, b = np.concatenate([a, m]), np.concatenate([m, b])
            order = np.argsort(a)
            a, b = a[order], b[order]
        for x, y in zip(a, b):
            if beyond(t0 + h * y):
                return self._bisect(t0, h, float(x), float(y), beyond) if not beyond(t0 + h * x) else t0 + h * float(x)
        return None

    def respond(self, kind: str, which: int, t: float, y: np.ndarray, side: np.ndarray, way: float) -> np.ndarray:
        """The state just after a meeting, on the side it goes to.

        When several contacts happen at one instant, they are resolved in every
        order. Classical mechanics decides the outcome only if all orders agree;
        otherwise the motion is refused as undetermined. `way` is −1 when time is
        followed backwards.
        """
        q, v = y[:self.n].copy(), y[self.n:].copy()
        d = self.dim
        tol = 1e-12 * self.size
        walls: list[tuple[int, np.ndarray]] = []
        if self.domain is not None:
            for i in range(self.n // d):
                part = q[i * d:(i + 1) * d]
                if (kind == "wall" and i == which) or abs(float(self.domain.sdf(part.reshape(1, -1))[0])) <= tol:
                    walls += [(i, n) for n in self.domain.faces(part, tol)]
        span = max(self.reach, float(np.abs(q).max())) or 1.0
        met = [which] if kind == "surface" else []
        for k, item in enumerate(self.surfaces.items):
            if k not in met:
                _, _, slope = item.at(t, q)
                if abs(item(t, q)) <= 1e-12 * span * float(np.linalg.norm(slope)):
                    met.append(k)

        force = self.accelerate(t, y[:self.n], y[self.n:]) if walls else None
        for i, n in walls:
            part = slice(i * d, (i + 1) * d)
            out, press = float(n @ v[part]), float(n @ force[part])
            if press > 0 and out * out < 2e-9 * self.size * press:  # it would not leave the wall by a billionth of the domain
                raise refuse("unsupported", f"trajectory of particle {i}", "resting against a wall needs a contact force, "
                             "which is a constraint and is not supported yet", remedy={"solve_until": t})

        contacts: list[Any] = [("wall", *w) for w in walls] + [("surface", k) for k in met]
        if len(contacts) > 5:
            raise refuse("unsupported", "trajectory", "too many contacts at one instant", found=len(contacts), remedy={"solve_until": t})
        outcomes = [self._resolve(order, t, q, v, side, met, tol, way) for order in permutations(contacts)]
        after, sides = outcomes[0]
        size = float(np.abs(v).max()) or 1.0
        if any(np.abs(w - after).max() > 1e-9 * size or not np.array_equal(s, sides) for w, s in outcomes[1:]):
            raise refuse("undetermined", "trajectory", "several impacts at one instant, whose order classical mechanics does not fix",
                         found={"possible_velocities": sorted({tuple(np.round(w, 9).tolist()) for w, _ in outcomes})},
                         remedy={"solve_until": t})
        side[:] = sides
        q = self.surfaces.settle(t, q, {k: side[k] for k in met})
        for i in {i for i, _ in walls}:
            part = slice(i * d, (i + 1) * d)
            inward = -sum(n for j, n in walls if j == i)
            inward = inward / (float(np.linalg.norm(inward)) or 1.0)
            shift = 1e-13 * self.size
            while float(self.domain.sdf(q[part].reshape(1, -1))[0]) > -shift / 4 and shift < 1e-6 * self.size:
                q[part] += shift * inward
                shift *= 2
        return np.concatenate([q, after])

    def _resolve(self, order: tuple, t: float, q: np.ndarray, v: np.ndarray, side: np.ndarray, met: list[int],
                 tol: float, way: float) -> tuple[np.ndarray, np.ndarray]:
        """Treat contacts one at a time, the first in `order` that is still approaching, until none is."""
        v, side, d = v.copy(), side.copy(), self.dim
        for _ in range(200):
            for contact in order:
                if contact[0] == "wall":
                    _, i, n = contact
                    part = slice(i * d, (i + 1) * d)
                    out = float(n @ v[part])
                    if way * out > 0 and self.domain.leaving(q[part], way * v[part], tol) > 0:
                        v[part] -= 2 * out * n  # the limit of an infinite jump of the potential
                        break
                else:
                    k = contact[1]
                    at = self.surfaces.settle(t, q, {j: side[j] for j in met if j != k})
                    if way * self.surfaces.rate(k, t, at, v) * side[k] < 0:
                        v, side[k] = self.surfaces.cross(k, t, at, v, side[k])
                        break
            else:
                return v, side
        raise refuse("unsupported", "trajectory", "the impacts at one instant do not come to an end", remedy={"solve_until": t})


@dataclass(frozen=True, eq=False)
class Trajectory:
    """Sampled phase-space history (t, q, v) of the particle.

    Attributes:
        t: Times, shape (T,).
        q: Positions, shape (T, n): every particle's coordinates, stacked.
        v: Velocities, shape (T, n).
        frame: The frame positions and velocities are expressed in.
        reflections: Times at which it met a wall or a jump of a potential.
        error: Estimated largest error of q and v, relative to the size of the motion.
    """

    t: np.ndarray
    q: np.ndarray
    v: np.ndarray
    frame: Description
    theory: Theory
    error: float = 0.0
    reflections: tuple[float, ...] = ()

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
        thing, so the formula of the force is bounded along every step, and
        whatever is short is passed through in short steps.

        Walls of the domain are solid: a particle is reflected elastically. A
        jump of a potential is passed if the normal motion has the energy for
        it, and reflects otherwise (`phi.mechanics.surfaces`).

        A motion that runs into a singularity is refused with the last time
        that is valid.
        """
        if steps < 1:
            raise ValueError("steps must be >= 1.")
        if not 1e-10 <= precision < 1:
            raise refuse("malformed", "precision", "must lie between 1e-10 and 1", found=precision)
        ts = np.linspace(self.t0, t1, steps + 1)
        n = self.theory.sig.q.shape[0]
        tolerance = max(precision * 1e-3, 1e-11)
        fine, stopped_fine, met_fine = self._integrate(ts, tolerance)
        while True:  # tighten until two runs agree, or double precision is exhausted
            tolerance = tolerance * 1e-2
            if tolerance <= _FINEST * (1 + 1e-9):  # 1e-9·1e-2·1e-2 is not 1e-13
                tolerance = _FINEST
            coarse, stopped, met = fine, stopped_fine, met_fine
            fine, stopped_fine, met_fine = self._integrate(ts, tolerance)
            k = min(len(coarse), len(fine))  # samples reached by both
            error, resolved = self._error(coarse[:k], fine[:k], n, precision, self._during(ts[:k], met, met_fine))
            if resolved is None or tolerance == _FINEST:
                break

        whole = k == len(ts) and not (stopped or stopped_fine)
        good = k if resolved is None else resolved
        if not whole or resolved is not None:
            raise refuse("unsupported", "trajectory", "the motion must be resolved to the precision asked for",
                         expected={"relative_error": precision},
                         found="the motion cannot be followed further: it reaches a singularity, or becomes too fast" if not whole else {"relative_error": error},
                         remedy={"solve_until": float(ts[max(good - 1, 0)])})
        return Trajectory(ts, fine[:, :n], fine[:, n:], self.theory.sig.frame, self.theory, error,
                          tuple(t for t, kind in met_fine if kind != "switch"))

    @cached_property
    def _features(self) -> _Features:
        return _Features(self.theory)

    @cached_property
    def _meetings(self) -> _Meetings:
        return _Meetings(self.theory)

    @staticmethod
    def _during(ts: np.ndarray, one: list, two: list) -> np.ndarray:
        """Samples that fall between the times two runs give for one reflection, where velocities cannot be compared."""
        out = np.zeros(len(ts), dtype=bool)
        span = float(np.ptp(ts)) or 1.0
        for (a, _), (b, _) in zip(one, two):
            out |= (ts >= min(a, b) - 1e-12 * span) & (ts <= max(a, b) + 1e-12 * span)
        return out

    def _scales(self, duration: float) -> tuple[np.ndarray, np.ndarray]:
        """Typical positions and velocities, for absolute tolerances: from the initial state and forces."""
        a = np.abs(self.theory.acceleration_function(self.t0, self.q0, self.v0))
        drift = getattr(self.theory, "flow_function", None)
        moving = np.abs(self.v0 if drift is None else drift(self.t0, self.q0, self.v0))
        T = abs(duration) or 1.0
        lengths, speeds = np.ones(len(self.q0)), np.ones(len(self.q0))
        for part in self._groups:
            q0, v0 = self.q0[part], np.abs(self.v0[part])
            speed = float(v0.max()) or float(a[part].max()) * T
            length = float(np.ptp(q0)) or float(np.abs(q0).max()) or (float(moving[part].max()) or speed) * T
            lengths[part], speeds[part] = length or 1.0, speed or length / T or 1.0
        return lengths, speeds

    @property
    def _groups(self) -> tuple[slice, ...]:
        """Coordinates whose errors are judged together: all of them, unless the theory mixes different quantities."""
        return getattr(self.theory, "groups", None) or (slice(0, self.theory.sig.q.shape[0]),)

    def _integrate(self, ts: np.ndarray, tolerance: float) -> tuple[np.ndarray, bool, list[tuple[float, str]]]:
        """The states at `ts` as far as the integrator gets, whether it stopped early, and what it met."""
        accelerate = self.theory.acceleration_function
        drift = getattr(self.theory, "flow_function", None)
        n = self.theory.sig.q.shape[0]
        length, speed = self._scales(ts[-1] - ts[0])
        span = abs(ts[-1] - ts[0])
        step = span / (len(ts) - 1)
        way = float(np.sign(ts[-1] - ts[0])) or 1.0
        end = float(ts[-1])
        evaluations = 0

        def rate(t: float, y: np.ndarray) -> np.ndarray:
            nonlocal evaluations
            evaluations += 1
            if evaluations > _MAX_EVALUATIONS:
                raise _TooManySteps
            return np.concatenate([y[n:] if drift is None else drift(t, y[:n], y[n:]), accelerate(t, y[:n], y[n:])])

        ordinary = min(max(step, span / 1000), span / 100) or np.inf
        scale = tolerance * np.concatenate([length, speed])
        slow: list[_Slow] = []

        def start(t: float, y: np.ndarray) -> DOP853:
            """Continue from here to the next place where the longest step allowed changes."""
            slow[:] = [x for x in slow if (x.end - t) * way > 0]
            longest = min([ordinary, *(x.step for x in slow if (t - x.start) * way >= 0)])
            stop = min([end, *(x.start for x in slow if (x.start - t) * way > 0), *(x.end for x in slow)], key=lambda x: x * way)
            return DOP853(rate, t, y, stop, rtol=tolerance, atol=scale,
                          max_step=max(longest, 32 * np.finfo(float).eps * max(abs(t), span)))

        t, y = float(ts[0]), np.concatenate([self.q0, self.v0])
        out = [y]
        met: list[tuple[float, str]] = []
        meetings, features = self._meetings, self._features
        meetings.reach = 0.0
        side = meetings.sides(t, y[:n]) if meetings else np.zeros(0)
        try:
            with np.errstate(all="ignore"):
                solver = start(t, y)
                while (end - t) * way > 0:
                    solver.step()
                    if solver.status == "failed" or not np.isfinite(solver.y).all():
                        return np.array(out), True, met
                    path = solver.dense_output()
                    until, state = float(solver.t), solver.y
                    if features:
                        covered = {x.feature for x in slow if (t - x.start) * way >= 0}
                        hidden = features.hidden(t, until, path, covered)
                        if hidden is not None:  # go back and approach it properly
                            slow.append(hidden)
                            solver = start(t, y)
                            continue
                    meeting = meetings.first(t, until, path, side) if meetings else None
                    if meeting is not None:
                        until, kind, which = meeting
                        state = path(until) if until != t else y
                    reached = len(out)
                    while reached < len(ts) and way * (until - ts[reached]) >= 0:
                        reached += 1
                    if reached > len(out):
                        out.extend(path(ts[len(out):reached]).T)
                    t, y = until, state
                    if meeting is not None:
                        y = meetings.respond(kind, which, t, y, side, way)
                        real = kind == "wall" or meetings.surfaces.items[which].jump != 0
                        met.append((t, kind if real else "switch"))
                        if len(met) > _MAX_EVENTS:
                            raise refuse("unsupported", "trajectory", f"more than {_MAX_EVENTS} reflections",
                                         remedy={"solve_until": t})
                        solver = start(t, y)
                    elif solver.status == "finished" and (end - t) * way > 0:
                        solver = start(t, y)
        except (_TooManySteps, ZeroDivisionError):
            return np.array(out), True, met
        except ValueError as e:
            if isinstance(e, Refusal):
                raise
            return np.array(out), True, met
        return np.array(out), False, met

    def _error(self, coarse: np.ndarray, fine: np.ndarray, n: int, precision: float,
               skip: np.ndarray) -> tuple[float, int | None]:
        """The largest relative difference, and the first sample where it exceeds the precision (or None)."""
        worst = np.zeros(len(fine))
        for part in (*self._groups, *(slice(g.start + n, g.stop + n) for g in self._groups)):
            extent = np.maximum.accumulate(np.abs(fine[:, part] - fine[0, part]).max(axis=1))
            extent = np.maximum(extent, max(np.ptp(fine[0, part]), np.abs(fine[0, part]).max()))
            # Before anything has happened there is no size to compare with; what is negligible in the whole motion counts as such.
            extent = np.maximum(extent, precision * extent.max())
            gap = np.where(skip, 0.0, np.abs(coarse[:, part] - fine[:, part]).max(axis=1))
            worst = np.maximum(worst, np.divide(gap, extent, out=np.zeros_like(gap), where=extent > 0))
        bad = np.flatnonzero(worst > precision)
        return float(worst.max()), int(bad[0]) if bad.size else None
