"""States and motions of a rigid body.

A state is a position and a velocity of the centre, an orientation and an
angular velocity. Two states are the same state when they differ only by a
rotation that leaves the body as it is: nobody can tell how far a ball is
turned, although its spin is physical.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from types import SimpleNamespace
from typing import Any

import numpy as np
import sympy as sp

from phi.body.body import Body
from phi.body.orientation import IDENTITY, as_rotation, from_quaternion, to_quaternion
from phi.body.theory import BodyTheory
from phi.core.refusal import refuse
from phi.core.units import DIMENSIONLESS, TIME
from phi.particle.trajectory import Problem, Trajectory


@dataclass(frozen=True, eq=False)
class BodyState:
    """Where a body is, how it is turned and how it moves.

    Attributes:
        x, v: Position and velocity of the centre of mass, in space.
        R: Orientation: turns directions of the body into directions of space.
        omega: Angular velocity, in space.
    """

    x: Any = (0.0, 0.0, 0.0)
    v: Any = (0.0, 0.0, 0.0)
    R: Any = None
    omega: Any = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        for name in ("x", "v", "omega"):
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape != (3,) or not np.isfinite(value).all():
                raise refuse("malformed", name, "must have 3 finite components", found=value.tolist())
            object.__setattr__(self, name, value)
        object.__setattr__(self, "R", IDENTITY if self.R is None else as_rotation(self.R))

    @property
    def omega_body(self) -> np.ndarray:
        """Angular velocity in the frame of the body."""
        return self.R.T @ self.omega

    def same_as(self, other: BodyState, body: Body, tol: float = 1e-9) -> bool:
        """Whether both are the same state of this body (`tol` relative to the size of each vector)."""
        def near(a: np.ndarray, b: np.ndarray) -> bool:
            return bool(np.abs(a - b).max() <= tol * max(np.abs(a).max(), np.abs(b).max()))

        return (near(self.x, other.x) and near(self.v, other.v) and near(self.omega, other.omega)
                and body.symmetry.contains(self.R.T @ other.R, tol))


class _Turning:
    """The motion of the orientation, as the motion of a unit quaternion q in four dimensions.

    With q̇ = ½ q Ω it is a second-order equation like any other, so it is solved,
    and its error judged, by the same machinery as the motion of particles.
    """

    def __init__(self, theory: BodyTheory) -> None:
        q, v = sp.Matrix(sp.symbols("q_0:4", real=True)), sp.Matrix(sp.symbols("w_0:4", real=True))
        sig = theory.sig
        dims = {**sig.dims, **{s: DIMENSIONLESS for s in q}, **{s: TIME**-1 for s in v}}
        self.sig = SimpleNamespace(t=sig.t, q=q, v=v, dim=4, domain=None, frame=sig.frame, values=sig.values,
                                   dims=dims, substitute=sig.substitute)
        n = q.dot(q)
        conjugate = sp.Matrix([q[0], -q[1], -q[2], -q[3]])
        Omega = 2 * self._times(conjugate, v)[1:, :] / n
        w, u = q[0], q[1:, :]
        cross = sp.Matrix([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
        R = ((w**2 - u.dot(u)) * sp.eye(3) + 2 * u * u.T + 2 * w * cross) / n
        swap = {**dict(zip(theory.R, R)), **dict(zip(theory.Omega, Omega))}
        faster = theory.angular_acceleration.subs(swap, simultaneous=True)
        zero = sp.zeros(1, 1)
        self.acceleration = (self._times(v, zero.col_join(Omega)) + self._times(q, zero.col_join(faster))) / 2
        self.lagrangian = theory.turning_lagrangian.subs(swap, simultaneous=True)
        self.kinetic_metric = sp.eye(4)  # used only where a potential jumps in space, which no such field does

    @staticmethod
    def _times(a: sp.Matrix, b: sp.Matrix) -> sp.Matrix:
        u, w = sp.Matrix(a[1:, :]), sp.Matrix(b[1:, :])
        return sp.Matrix([a[0] * b[0] - u.dot(w)]).col_join(a[0] * w + b[0] * u + u.cross(w))

    @cached_property
    def acceleration_function(self) -> Callable[[float, np.ndarray, np.ndarray], np.ndarray]:
        f = sp.lambdify((self.sig.t, *self.sig.q, *self.sig.v), list(self.sig.substitute(self.acceleration)), "numpy", cse=True)
        return lambda t, q, v: np.asarray(f(t, *q, *v), dtype=float)


@dataclass(frozen=True, eq=False)
class BodyTrajectory:
    """Sampled motion of a rigid body.

    Attributes:
        t: Times, shape (T,).
        x, v: Position and velocity of the centre, shape (T, 3).
        R: Orientations, shape (T, 3, 3).
        omega: Angular velocities in space, shape (T, 3).
        error: Estimated largest relative error.
    """

    t: np.ndarray
    x: np.ndarray
    v: np.ndarray
    R: np.ndarray
    omega: np.ndarray
    theory: BodyTheory
    error: float
    centre: Trajectory

    def __len__(self) -> int:
        return len(self.t)

    @property
    def omega_body(self) -> np.ndarray:
        """Angular velocities in the frame of the body, shape (T, 3)."""
        return np.einsum("tji,tj->ti", self.R, self.omega)

    def state(self, k: int = -1) -> BodyState:
        return BodyState(self.x[k], self.v[k], self.R[k], self.omega[k])

    def evaluate(self, expr: Any) -> np.ndarray:
        """An expression of (t, x, v, R, Ω) at every sample, e.g. a conserved quantity."""
        f = self.theory.numeric(expr)
        return np.array([f(*state) for state in zip(self.t, self.x, self.v, self.R, self.omega_body)])


@dataclass(frozen=True, eq=False)
class BodyProblem:
    """A theory of a rigid body with its state at time t0."""

    theory: BodyTheory
    state: BodyState
    t0: float = 0.0

    def solve(self, t1: float, steps: int = 1000, precision: float = 1e-6) -> BodyTrajectory:
        """The motion up to t1, reported at `steps` equal intervals; see `phi.particle.Problem.solve`."""
        s = self.state
        centre = Problem(self.theory.centre, s.x, s.v, self.t0).solve(t1, steps, precision)
        q0 = to_quaternion(s.R)
        half = 0.5 * np.array([0.0, *s.omega_body])
        u, w = q0[1:], half[1:]
        rate = np.array([-u @ w, *(q0[0] * w + np.cross(u, w))])
        turning = Problem(_Turning(self.theory), q0, rate, self.t0).solve(t1, steps, precision)
        q, dq = turning.q, turning.v
        size = np.einsum("ti,ti->t", q, q)[:, None]
        R = np.array([from_quaternion(x) for x in q])
        # Angular velocity in space: 2 q̇ q̄.
        u, w = q[:, 1:], dq[:, 1:]
        omega = 2 * (-dq[:, :1] * u + q[:, :1] * w - np.cross(w, u)) / size
        return BodyTrajectory(centre.t, centre.q, centre.v, R, omega, self.theory, max(centre.error, turning.error), centre)
