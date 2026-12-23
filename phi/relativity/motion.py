"""World lines in electromagnetic fields."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from phi.core.refusal import refuse
from phi.particle.trajectory import Problem
from phi.relativity.spacetime import Motion
from phi.relativity.world import RelativisticTheory


@dataclass(frozen=True, eq=False)
class WorldLine:
    """A world line, sampled at equal steps of the parameter it was followed with.

    Attributes:
        tau: Proper times, shape (T,).
        x: Events (ct, x), shape (T, d + 1).
        U: Four-velocities, shape (T, d + 1).
        error: Estimated largest error: of the position relative to its extent, of the space part of U relative to its
            size, and of the other clock.
    """

    tau: np.ndarray
    x: np.ndarray
    U: np.ndarray
    theory: RelativisticTheory
    error: float

    @property
    def c(self) -> float:
        return float(self.theory.spacetime.c.value)

    @property
    def t(self) -> np.ndarray:
        """Times in the frame."""
        return self.x[:, 0] / self.c

    @property
    def positions(self) -> np.ndarray:
        return self.x[:, 1:]

    @property
    def velocities(self) -> np.ndarray:
        """Velocities in the frame, shape (T, d)."""
        return self.U[:, 1:] / self.U[:, :1] * self.c

    @property
    def gamma(self) -> np.ndarray:
        return self.U[:, 0] / self.c

    def seen_from(self, frame: Motion) -> tuple[np.ndarray, np.ndarray]:
        """Events and four-velocities after a change of frame."""
        return frame(self.x), frame.turn(self.U)

    def evaluate(self, expr: Any) -> np.ndarray:
        """An expression of (t, q, U) at every sample, e.g. a conserved quantity."""
        f = self.theory.numeric(expr)
        return np.array([f(x, U) for x, U in zip(self.x, self.U)])


@dataclass(frozen=True, eq=False)
class RelativisticProblem:
    """A theory with an event on the world line and the momentum there.

    Args:
        event: (ct, x).
        momentum: m times the space part of the four-velocity, so any value is
            possible; velocities near c could not be told apart.
    """

    theory: RelativisticTheory
    event: Any
    momentum: Any

    def __post_init__(self) -> None:
        d = self.theory.sig.dim
        x, p = np.asarray(self.event, dtype=float).reshape(-1), np.asarray(self.momentum, dtype=float).reshape(-1)
        if x.shape != (d + 1,) or p.shape != (d,):
            raise refuse("malformed", "initial state", f"needs an event with {d + 1} components and a momentum with {d}")
        object.__setattr__(self, "event", x)
        object.__setattr__(self, "momentum", p)

    @classmethod
    def with_velocity(cls, theory: RelativisticTheory, event: Any, velocity: Any) -> RelativisticProblem:
        c = float(theory.spacetime.c.value)
        v = np.asarray(velocity, dtype=float).reshape(-1)
        b2 = float(v @ v) / c**2
        if not b2 < 1:
            raise refuse("impossible_state", "velocity", "must be below the speed of light", expected=f"< {c}", found=float(np.sqrt(v @ v)))
        return cls(theory, event, float(theory.world._particle.mass.value) * v / np.sqrt(1 - b2))

    @property
    def U0(self) -> np.ndarray:
        c = float(self.theory.spacetime.c.value)
        u = self.momentum / float(self.theory.world._particle.mass.value)
        return np.array([np.sqrt(c**2 + u @ u), *u])

    def solve(self, tau: float, steps: int = 1000, precision: float = 1e-6) -> WorldLine:
        """The world line up to proper time `tau` (from 0 at the initial event); see `phi.particle.Problem.solve`."""
        c = float(self.theory.spacetime.c.value)
        path = self._follow("proper time", self.event[0], 0.0, tau, steps, precision)
        return self._line(path.t, path.q[:, -1] / c, path)

    def solve_until(self, t: float, steps: int = 1000, precision: float = 1e-6) -> WorldLine:
        """The world line up to time t of the frame, sampled at equal steps of that time."""
        c = float(self.theory.spacetime.c.value)
        path = self._follow("frame time", 0.0, self.event[0] / c, t, steps, precision)
        return self._line(path.q[:, -1] / c, path.t, path)

    def _follow(self, parameter: str, other: float, start: float, end: float, steps: int, precision: float) -> Any:
        u = self.momentum / float(self.theory.world._particle.mass.value)
        problem = Problem(self.theory.along(parameter), [*self.event[1:], other], [*u, 0.0], start)
        return problem.solve(end, steps, precision)

    def _line(self, tau: np.ndarray, t: np.ndarray, path: Any) -> WorldLine:
        c = float(self.theory.spacetime.c.value)
        u = path.v[:, :-1]
        U0 = np.sqrt(c**2 + np.einsum("ti,ti->t", u, u))
        return WorldLine(tau, np.column_stack([c * t, path.q[:, :-1]]), np.column_stack([U0, u]), self.theory, path.error)
