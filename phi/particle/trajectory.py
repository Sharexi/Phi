"""Problems and states: initial conditions and the trajectories they produce.

The three levels of the design are:

- a `Theory` (fields and laws, from `World.theory()`),
- a `Problem`: a theory together with initial conditions,
- a `Trajectory`: a state history solving one problem, tagged with its frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import sympy as sp

from phi.core.description import Described, Description
from phi.core.euclidean import FRAME, POINT, VECTOR
from phi.particle.theory import Theory


@dataclass(frozen=True, eq=False)
class Trajectory:
    """Sampled phase-space history (t, q, v) of the particle.

    Attributes:
        t: Times, shape (N,).
        q: Positions, shape (N, dim).
        v: Velocities, shape (N, dim).
        frame: The frame positions and velocities are expressed in.
    """

    t: np.ndarray
    q: np.ndarray
    v: np.ndarray
    frame: Description
    theory: Theory

    def __len__(self) -> int:
        return len(self.t)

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
        d = self.theory.sig.dim
        q0 = np.asarray(self.q0, dtype=float).reshape(-1)
        v0 = np.asarray(self.v0, dtype=float).reshape(-1)
        if q0.shape != (d,) or v0.shape != (d,):
            raise ValueError(f"Initial position and velocity must be {d}-vectors.")
        object.__setattr__(self, "q0", q0)
        object.__setattr__(self, "v0", v0)

    def solve(self, t1: float, steps: int = 1000) -> Trajectory:
        """Integrate to time t1 with the classical fourth-order Runge–Kutta method."""
        if steps < 1:
            raise ValueError("steps must be >= 1.")
        a = self.theory.acceleration_function
        ts = np.linspace(self.t0, t1, steps + 1)
        h = (t1 - self.t0) / steps
        d = self.theory.sig.dim
        qs = np.empty((steps + 1, d))
        vs = np.empty((steps + 1, d))
        q, v = self.q0.copy(), self.v0.copy()
        qs[0], vs[0] = q, v
        for i in range(steps):
            t = ts[i]
            k1q, k1v = v, a(t, q, v)
            k2q, k2v = v + 0.5 * h * k1v, a(t + 0.5 * h, q + 0.5 * h * k1q, v + 0.5 * h * k1v)
            k3q, k3v = v + 0.5 * h * k2v, a(t + 0.5 * h, q + 0.5 * h * k2q, v + 0.5 * h * k2v)
            k4q, k4v = v + h * k3v, a(t + h, q + h * k3q, v + h * k3v)
            q = q + h / 6.0 * (k1q + 2 * k2q + 2 * k3q + k4q)
            v = v + h / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
            qs[i + 1], vs[i + 1] = q, v
        return Trajectory(ts, qs, vs, self.theory.sig.frame, self.theory)
