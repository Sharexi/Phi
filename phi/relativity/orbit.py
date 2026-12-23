"""What a free particle is: a coadjoint orbit of the Poincaré group.

The conserved quantities of anything that is alone in spacetime are its
momentum P^μ = (E/c, p) and its angular momentum J^{μν}, and the group acts on
them, P → ΛP, J → ΛJΛᵀ + a∧ΛP. Whatever can be turned into something else by
moving it is the same kind of thing; so a kind of particle is an orbit, and the
orbits are labelled by the two invariants

    P² = −m²c²,      W² = m²c²s²,      W^μ = ½ ε^{μνρσ} P_ν J_ρσ :

mass and spin, or, without mass, W = λP with the helicity λ. These are the
classical counterparts of the unitary irreducible representations, which
belong to the quantum layer.

**A point of the orbit is a whole motion**, not a state at one instant: P and J
do not change with time. "Position and velocity at time t" is derived from it,
and depends on the frame that says what t is. The world line of a particle with
mass is the line where S = J − x∧P is a rotation in its rest frame, S·P = 0. A
massless particle with helicity has no such line: the condition holds on a
whole plane of light, and any position one gives to it depends on the frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from typing import Any

import numpy as np

from phi.core.refusal import refuse
from phi.core.units import LENGTH, MASS, TIME, Quantity
from phi.relativity.spacetime import SPEED_OF_LIGHT, Motion, Spacetime, boost_by

SPIN = MASS * LENGTH**2 / TIME
G = np.diag([-1.0, 1.0, 1.0, 1.0])

EPSILON = np.zeros((4, 4, 4, 4))  # ε^{0123} = 1
for _p in permutations(range(4)):
    EPSILON[_p] = np.linalg.det(np.eye(4)[list(_p)])

#: |P²| below this fraction of (E/c)² is rounding.
ROUNDING = 1e-14


def wedge(x: np.ndarray, p: np.ndarray) -> np.ndarray:
    return np.outer(x, p) - np.outer(p, x)


@dataclass(frozen=True)
class Orbit:
    """A kind of free particle.

    Attributes:
        mass: In kg, ≥ 0.
        spin: |s| in J·s for a particle with mass, the helicity (with its sign) for one without.
    """

    mass: float
    spin: float = 0.0
    c: float = float(SPEED_OF_LIGHT.value)

    def __post_init__(self) -> None:
        if not (0 <= self.mass < np.inf and np.isfinite(self.spin) and (self.spin >= 0 or self.mass == 0)):
            raise refuse("malformed", "particle", "needs a mass >= 0 and a spin >= 0 (or a helicity, if massless)",
                         found={"mass": self.mass, "spin": self.spin})

    @classmethod
    def of(cls, mass: Quantity, spin: Quantity | None = None, spacetime: Spacetime | None = None) -> Orbit:
        if mass.dimension != MASS or (spin is not None and spin.dimension != SPIN):
            raise refuse("malformed", "particle", "mass must be in kg and spin in J s", found=[str(mass), str(spin)])
        c = SPEED_OF_LIGHT if spacetime is None else spacetime.c
        return cls(float(mass.value), 0.0 if spin is None else float(spin.value), float(c.value))

    def motion(self, momentum: Any, through: Any = (0.0, 0.0, 0.0, 0.0), spin: Any = None) -> FreeMotion:
        """The free motion with this momentum through the event (ct, x).

        Args:
            momentum: Three components, kg m/s.
            through: An event on the world line. For a massless particle with
                helicity it is a position in the present frame only.
            spin: Direction of the spin in the rest frame (with mass and spin only).
        """
        p, x = np.asarray(momentum, dtype=float), np.asarray(through, dtype=float)
        if p.shape != (3,) or x.shape != (4,):
            raise refuse("malformed", "motion", "needs 3 components of momentum and an event (ct, x)")
        if self.mass == 0 and not p.any():
            raise refuse("impossible_state", "momentum", "a massless particle must have momentum")
        s = np.zeros(3)
        if self.mass and self.spin:
            n = np.asarray(spin if spin is not None else (0, 0, 0), dtype=float)
            if n.shape != (3,) or not np.linalg.norm(n) > 0:
                raise refuse("undetermined", "motion", "a particle with spin needs the direction of its spin")
            s = self.spin * n / np.linalg.norm(n)
        return FreeMotion(self, x, p, s)


def spin_matrix(s: np.ndarray) -> np.ndarray:
    return np.array([[0, s[2], -s[1]], [-s[2], 0, s[0]], [s[1], -s[0], 0]])


@dataclass(frozen=True, eq=False)
class FreeMotion:
    """A free motion as a whole: a point of the orbit of its particle.

    It is kept as a line and a spin, and (P, J) are derived. The other way round
    a slow particle would lose its velocity next to m c, and its spin next to
    the angular momentum of its place, to rounding.

    Attributes:
        orbit: The kind of particle.
        event: An event of the world line, (ct, x). Which one is a choice.
        p: Momentum in this frame.
        spin: Spin vector in the rest frame, reached without turning (zero without mass).
    """

    orbit: Orbit
    event: np.ndarray
    p: np.ndarray
    spin: np.ndarray

    @property
    def _mc(self) -> float:
        return self.orbit.mass * self.orbit.c

    @property
    def P(self) -> np.ndarray:
        """The momentum P^μ."""
        return np.array([np.sqrt(self._mc**2 + self.p @ self.p), *self.p])

    @property
    def J(self) -> np.ndarray:
        """The angular momentum J^{μν} = x^μP^ν − x^νP^μ + S^{μν}."""
        S = np.zeros((4, 4))
        if self.orbit.mass:
            S[1:, 1:] = spin_matrix(self.spin)
            L = boost_by(self.p / self._mc).Lambda
            S = L @ S @ L.T
        else:
            S[1:, 1:] = spin_matrix(self.orbit.spin * self.p / np.linalg.norm(self.p))
        return wedge(self.event, self.P) + S

    @property
    def W(self) -> np.ndarray:
        """The Pauli–Lubanski vector: (p·s, m c s + p (p·s)/(P⁰ + m c)), or λP without mass."""
        if not self.orbit.mass:
            return self.orbit.spin * self.P
        along = float(self.p @ self.spin)
        return np.array([along, *(self._mc * self.spin + self.p * along / (self.P[0] + self._mc))])

    def moved(self, by: Motion) -> FreeMotion:
        """The same particle after a motion of spacetime, or the same motion seen from another frame."""
        p = by.turn(self.P)[1:]
        if self.orbit.mass:
            # What the change of frame does to directions at rest: Wigner's rotation.
            turn = (boost_by(-p / self._mc).Lambda @ by.Lambda @ boost_by(self.p / self._mc).Lambda)[1:, 1:]
            off = float(np.abs(turn.T @ turn - np.eye(3)).max())
            if self.orbit.spin and off > 1e-6:
                raise refuse("unsupported", "spin", "is lost in rounding: the particle is too fast for double precision", found=off)
            return FreeMotion(self.orbit, by(self.event), p, turn @ self.spin if self.orbit.spin else self.spin)
        if not self.orbit.spin:
            return FreeMotion(self.orbit, by(self.event), p, self.spin)
        # Without a world line, the position is the one of the new frame at t = 0.
        P = by.turn(self.P)
        J = by.Lambda @ self.J @ by.Lambda.T + wedge(by.a, P)
        return FreeMotion(self.orbit, np.array([0.0, *(J[1:, 0] / P[0])]), p, self.spin)

    def same_as(self, other: FreeMotion, tol: float = 1e-9) -> bool:
        """Whether both are the same motion of the same kind of particle.

        Momentum, place and spin are compared each with its own size.
        """
        def near(gap: np.ndarray, *sizes: np.ndarray) -> bool:
            return float(np.abs(gap).max()) <= tol * max(float(np.abs(x).max()) for x in sizes)

        if self.orbit != other.orbit or not near(self.p - other.p, self.p, other.p):
            return False
        if self.orbit.spin and self.orbit.mass and not near(self.spin - other.spin, self.spin):
            return False
        apart = other.event - self.event
        step = self.p / self.P[0]  # dx/d(ct)
        line = apart[1:] - step * apart[0]
        return near(line, self.event[1:], other.event[1:], step * self.event[0], step * other.event[0])

    @property
    def energy(self) -> float:
        return float(self.P[0]) * self.orbit.c

    @property
    def velocity(self) -> np.ndarray:
        return self.p / self.P[0] * self.orbit.c

    @property
    def angular_momentum(self) -> np.ndarray:
        """About the origin."""
        J = self.J
        return np.array([J[2, 3], J[3, 1], J[1, 2]])

    @property
    def mass_moment(self) -> np.ndarray:
        """x E/c² − p t: the charge of boosts, m x − p t in the Newtonian limit."""
        return self.J[1:, 0] / self.orbit.c

    @property
    def rest_spin(self) -> np.ndarray:
        """The spin vector in the rest frame."""
        if not self.orbit.mass:
            raise refuse("undetermined", "rest frame", "a massless particle has none")
        return self.spin

    def position(self, t: float) -> np.ndarray:
        """Where the world line is at time t of this frame."""
        if self.orbit.spin and not self.orbit.mass:
            raise refuse("undetermined", "world line", "a massless particle with helicity has no world line that all frames agree on")
        return self.event[1:] + self.p / self.P[0] * (self.orbit.c * t - self.event[0])


@dataclass(frozen=True)
class Recognised:
    """What P and J say about a particle, and how well: values in double precision have a resolution.

    Attributes:
        orbit: The kind of particle.
        mass_error: Uncertainty of its mass from rounding.
        spin_error: Uncertainty of its spin. A spin of 0 means none larger than this.
    """

    orbit: Orbit
    mass_error: float
    spin_error: float

    @property
    def mass(self) -> float:
        return self.orbit.mass

    @property
    def spin(self) -> float:
        return self.orbit.spin


def classify(P: Any, J: Any, c: float = float(SPEED_OF_LIGHT.value), massless: bool = False) -> Recognised:
    """The kind of particle, or of isolated system, that has this momentum and angular momentum.

    A small mass and no mass cannot be told apart in P when the energy is
    large. Then the answer is refused, unless `massless` says that it is known.
    """
    P, J = np.asarray(P, dtype=float), np.asarray(J, dtype=float)
    if P.shape != (4,) or J.shape != (4, 4) or np.abs(J + J.T).max() > 1e-12 * np.abs(J).max(initial=1e-300):
        raise refuse("malformed", "conserved quantities", "need 4 components of P and an antisymmetric 4×4 J")
    size = float(np.linalg.norm(P[1:]))
    if not P[0] > 0:
        raise refuse("impossible_state", "energy", "must be positive", found=float(P[0]) * c)
    square = (P[0] - size) * (P[0] + size)  # m²c²
    W = np.einsum("mnrs,n,rs->m", EPSILON, G @ P, G @ J @ G) / 2
    if square < -ROUNDING * P[0] ** 2:
        raise refuse("impossible_state", "momentum", "is spacelike: it would move faster than light", found=float(square))
    if massless:
        if square > ROUNDING * P[0] ** 2:
            raise refuse("inconsistent", "momentum", "is that of a particle with mass", found=float(np.sqrt(square)) / c)
        helicity, noise = float(W[0] / P[0]), 1e-15 * np.abs(J).max()
        if np.abs(W - helicity * P).max() > 100 * noise * P[0]:
            raise refuse("unsupported", "particle", "massless with a continuous spin: an orbit that no known particle uses",
                         found={"W": W.tolist()})
        return Recognised(Orbit(0.0, helicity if abs(helicity) > 10 * noise else 0.0, c), 0.0, 10 * noise)
    if square < 1e-10 * P[0] ** 2:
        raise refuse("unsupported", "particle", "its mass is lost in the rounding of P: it may be massless or not",
                     expected="E < 1e5 m c²", remedy="say massless=True if that is known, or build the motion from an Orbit")
    mc = float(np.sqrt(square))
    # W⁰ and the part of W along p carry the spin with a factor; the rest frame undoes it.
    spin = boost_by(-P[1:] / mc).turn(W)[1:] / mc
    noise = 1e-15 * np.abs(J).max() * (P[0] / mc) ** 2
    s = float(np.linalg.norm(spin))
    return Recognised(Orbit(mc / c, s if s > 10 * noise else 0.0, c), 1e-15 * (P[0] / mc) ** 2 * mc / c, 10 * noise)


def symplectic(m: FreeMotion) -> np.ndarray:
    """The Kirillov–Kostant–Souriau form at a point: ⟨(P, J), [A, B]⟩ in the usual basis of the algebra.

    Its rank is the dimension of the orbit, the phase space of the particle.
    """
    basis = list(Spacetime(3, Quantity(1.0, SPEED_OF_LIGHT.dimension)).named().values())

    def value(s: Any) -> float:
        M, a = np.array(s.M, dtype=float), np.array(s.a, dtype=float).reshape(-1)
        return float(a @ G @ P) - float(np.sum((G @ M) * J)) / 2

    # Units in which P and J are of order one do not change a rank.
    P = m.P / np.abs(m.P).max()
    J = m.J / (np.abs(m.J).max() or 1.0)
    return np.array([[value(a.bracket(b)) for b in basis] for a in basis])


def orbit_dimension(m: FreeMotion) -> int:
    s = np.linalg.svd(symplectic(m), compute_uv=False)
    return int((s > 1e-9 * s[0]).sum())
