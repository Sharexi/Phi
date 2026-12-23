"""The Newtonian limit, a one-way map from worlds in spacetime to worlds in space and time.

Newtonian mechanics is the limit c → ∞ of the relativistic theory. The map is
shown for each world, not assumed: with w = 1/c²,

- the equation of motion in a frame is a function of w that is regular at
  w = 0, where it is the Newtonian one;
- L + m c² tends to the Newtonian Lagrangian. The rest energy m c² is a
  constant and does not affect the motion, but it diverges; it has to be
  taken off by hand, and that is where mass becomes a central charge.

Not every Newtonian world is such a limit yet: `relativistic_parent` builds the
parent or says why there is none. And a limit is only as good as v²/c² is
small, and what it leaves out adds up with time: `slowness` measures both.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import sympy as sp

from phi.core.refusal import refuse
from phi.core.units import Quantity
from phi.particle.trajectory import Trajectory
from phi.particle.world import World
from phi.relativity.orbit import FreeMotion
from phi.relativity.spacetime import SPEED_OF_LIGHT
from phi.relativity.world import NO_PARENT, RelativisticWorld


@dataclass(frozen=True)
class NewtonianLimit:
    """The limit of a relativistic world.

    Attributes:
        world: The Newtonian world.
        equation_of_motion: Whether q̈ tends to the Newtonian one, as a formula.
        lagrangian: Whether L + m c² tends to the Newtonian Lagrangian.
    """

    world: World
    equation_of_motion: bool
    lagrangian: bool


def newtonian_limit(world: RelativisticWorld) -> NewtonianLimit:
    """The Newtonian world this one tends to as c → ∞, with the proof for this world."""
    out = World(world.dim, frame=world.frame)
    out.particle(world._particle.mass, world._particle.charge)
    for f in world.fields:
        out.add(f)
    here, there = world.theory(), out.theory()
    w = sp.Symbol("_w", positive=True)
    slow = {here.c: 1 / sp.sqrt(w)}
    # Both signatures name mass, charge and fields in the same order, so their symbols are the same.
    a = here.acceleration_in_frame.applyfunc(lambda x: sp.powdenest(sp.expand(x.subs(slow)), force=True).subs(w, 0))
    motion = all(sp.simplify(x - y) == 0 for x, y in zip(a, there.acceleration))
    # L + m c² = m (1 − √(1 − w v²))/w + (fields, without c): its value at w = 0 is a derivative.
    v2 = here.sig.v.dot(here.sig.v)
    kinetic = sp.diff(here.mass * (1 - sp.sqrt(1 - w * v2)), w).subs(w, 0)
    fields = here.lagrangian + here.mass * here.c**2 * sp.sqrt(1 - v2 / here.c**2)
    lagrangian = sp.simplify(kinetic + fields - there.lagrangian) == 0
    return NewtonianLimit(out, bool(motion), bool(lagrangian))


def relativistic_parent(world: Any, c: Quantity = SPEED_OF_LIGHT) -> RelativisticWorld:
    """The relativistic world that a Newtonian world is the limit of, or a refusal that says why there is none."""
    from phi.body.theory import BodyWorld
    from phi.system.system import System

    if isinstance(world, BodyWorld):
        raise refuse("unsupported", "rigid body", "rigidity exists only in the limit: a relativistic body cannot pass on a push at once. "
                     "Alone and seen from afar, it is a particle with mass and spin (`Orbit`)")
    if isinstance(world, System):
        raise refuse("unsupported", "particle system", "relativistic particles cannot act on each other at a distance: "
                     "a field with its own dynamics must carry the action (no-interaction theorem)" if world.interactions
                     else "several particles in one spacetime are not supported yet")
    if world.domain is not None:
        raise refuse("unsupported", "domain", "walls at rest pick out a frame, and are not described in spacetime yet")
    for f in world.fields:
        if f.coupling != "electromagnetic":
            raise refuse("unsupported", f.name, NO_PARENT[f.coupling], expected="electromagnetic", found=f.coupling)
    out = RelativisticWorld(world.dim, c, world.frame)
    out.particle(world._particle.mass, world._particle.charge)
    for f in world.fields:
        out.add(f)
    return out


@dataclass(frozen=True)
class Slowness:
    """What the limit leaves out of a motion.

    Attributes:
        instant: The largest v²/c²: its relative size at each instant.
        accumulated: v²/c² times the angle through which the velocity has turned, in radians: the shift in phase it adds up to.
    """

    instant: float
    accumulated: float


def slowness(motion: Trajectory, c: Quantity = SPEED_OF_LIGHT) -> Slowness:
    """How good the limit is along a Newtonian motion. The angle is read from the samples, so they must follow each turn."""
    d = motion.theory.sig.dim
    v = motion.v.reshape(len(motion.v), -1, d)
    square = (v**2).sum(axis=2) / float(c.value) ** 2
    size = np.linalg.norm(v, axis=2)
    both = size[1:] * size[:-1]
    cosine = np.divide((v[1:] * v[:-1]).sum(axis=2), both, out=np.ones_like(both), where=both > 0)
    angle = np.arccos(np.clip(cosine, -1, 1))
    return Slowness(float(square.max()), float((angle * (square[1:] + square[:-1]) / 2).sum(axis=0).max()))


def newtonian_content(m: FreeMotion) -> dict[str, Any]:
    """Mass, momentum, centre at t = 0 and spin of a free motion, to leading order in v/c. Needs mass."""
    if not m.orbit.mass:
        raise refuse("outside_validity", "Newtonian limit", "a massless particle always moves at the speed of light")
    v = m.velocity
    return {"mass": m.orbit.mass, "momentum": m.P[1:], "centre": m.position(0.0), "spin": m.rest_spin,
            "left_out": float(v @ v) / m.orbit.c**2, "angular_momentum": np.cross(m.position(0.0), m.P[1:]) + m.rest_spin}
