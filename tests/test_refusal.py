"""Tests for structured refusals."""

from __future__ import annotations

import json

import numpy as np
import pytest

from phi.core.refusal import Finding, Refusal
from phi.core.units import Q
from phi.geometry import Box2D, Disk
from phi.particle import HarmonicTrap, Problem, World
from phi.system import System


def free(domain, field=None):
    w = World(2, domain=domain)
    w.particle(Q(1.0, "kg"))
    if field is not None:
        w.add(field)
    return w.theory()


ANNULUS = Disk((0, 0), 2.0) - Disk((0, 0), 0.5)


def test_a_refusal_is_data_and_still_a_value_error() -> None:
    with pytest.raises(ValueError) as e:
        raise Refusal([Finding("undetermined", "a", "r"), Finding("unsupported", "b", "s", remedy={"x": 1})])
    assert [f["kind"] for f in json.loads(json.dumps(e.value.to_data()))] == ["undetermined", "unsupported"]


def test_unknown_kinds_are_not_allowed() -> None:
    with pytest.raises(ValueError):
        Finding("because", "a", "r")


def test_starting_in_the_hole_is_refused() -> None:
    with pytest.raises(Refusal) as e:
        Problem(free(ANNULUS), [0, 0], [1, 0])
    assert e.value.findings[0].kind == "impossible_state"


def test_a_remedy_can_be_followed() -> None:
    from phi.particle import NewtonianGravity

    w = World(2)
    w.particle(Q(1.0, "kg"))
    w.add(NewtonianGravity(Q(1.0, "m^3/s^2"), Q([0, 0], "m")))
    problem = Problem(w.theory(), [1, 0], [0, 0])  # falls into the centre
    with pytest.raises(Refusal) as e:
        problem.solve(5, 50)
    until = e.value.findings[0].remedy["solve_until"]
    assert 0.9 < until < np.pi / 2 / np.sqrt(2)
    assert len(problem.solve(until, 50)) == 51


def test_resting_against_a_wall_is_refused() -> None:
    """Contact is a constraint, and constraints are not there yet."""
    from phi.particle import UniformGravity

    w = World(2, domain=Box2D((-5, 5), (0, 10)))
    w.particle(Q(1.0, "kg"))
    w.add(UniformGravity(Q([0, -9.81], "m/s^2")))
    with pytest.raises(Refusal) as e:
        Problem(w.theory(), [0, 0], [1, 0]).solve(1)
    assert e.value.findings[0].kind == "unsupported"


def test_motion_inside_the_domain_is_accepted() -> None:
    traj = Problem(free(Disk((0, 0), 2.0), HarmonicTrap(Q(1.0, "N/m"), Q([0, 0], "m"))), [1, 0], [0, 1]).solve(20, 400)
    assert np.linalg.norm(traj.q, axis=1).max() < 1.01


def test_every_particle_is_reported() -> None:
    s = System(2, domain=ANNULUS)
    for _ in range(3):
        s.particle(Q(1.0, "kg"))
    with pytest.raises(Refusal) as e:
        Problem(s.theory(), [[0, 0], [1, 0], [3, 0]], np.zeros((3, 2)))
    assert [f.where for f in e.value.findings] == ["initial position of particle 0", "initial position of particle 2"]


def test_a_parameter_cannot_take_a_name_of_the_language() -> None:
    from phi.ir import ORIGIN
    from phi.particle import ExternalPotential

    with pytest.raises(Refusal, match="name of a symbol"):
        ExternalPotential(lambda x, t, p: p["v"] * (x - ORIGIN)[0], {"v": Q(1.0, "N")})
