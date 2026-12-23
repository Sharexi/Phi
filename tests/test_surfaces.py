"""Surfaces: solid walls, potentials that jump, forces that switch. Their law, and what they do to symmetries."""

from __future__ import annotations

import numpy as np
import pytest

from phi.core.refusal import Refusal
from phi.core.units import Q
from phi.geometry import Box2D, Disk
from phi.ir import ORIGIN
from phi.ir import expr as E
from phi.particle import ElectromagneticPotential, ExternalPotential, NewtonianGravity, Problem, UniformGravity, World, symmetries
from phi.system import PairPotential, System, split_centre_of_mass

ONE = {"V": Q(1.0, "J"), "a": Q(5.0, "m")}


def world(U=None, params=ONE, dim=2, domain=None):
    w = World(dim, domain=domain)
    w.particle(Q(1.0, "kg"))
    if U is not None:
        w.add(ExternalPotential(U, params))
    return w.theory()


def step(x, t, p):  # from −V to +V at x = a
    s = (x - ORIGIN)[0] - p["a"]
    return p["V"] * s / E.abs_(s)


def disk(x, t, p):
    r = x - ORIGIN
    s = r.dot(r) - p["a"] ** 2
    return p["V"] * s / E.abs_(s)


def names(theory):
    return [g.describe() for g in symmetries(theory).generators]


ALONG_Y = ["time translation", "boost along (0, 1)", "translation along (0, 1)"]


class TestJumps:
    @pytest.mark.parametrize("speed, after", [(1.0, -1.0), (1.9, -1.9), (2.1, np.sqrt(0.41)), (3.0, np.sqrt(5.0))])
    def test_passes_only_with_enough_energy(self, speed, after) -> None:
        """A rise of 2 J: a 1 kg particle needs 2 m/s."""
        th = world(step, dim=1)
        traj = Problem(th, [0.0], [speed]).solve(10)
        assert traj.v[-1, 0] == pytest.approx(after, rel=1e-12)
        assert np.ptp(traj.evaluate(th.energy_function)) < 1e-12
        assert len(traj.reflections) == 1

    def test_down_the_step_and_backwards_in_time(self) -> None:
        th = world(step, dim=1)
        assert Problem(th, [10.0], [-1.0]).solve(10).v[-1, 0] == pytest.approx(-np.sqrt(5.0))
        there = Problem(th, [0.0], [3.0]).solve(4)
        back = Problem(th, there.q[-1], there.v[-1]).solve(-4)
        assert np.allclose([back.q[-1, 0], back.v[-1, 0]], [0.0, 3.0], atol=1e-10)

    def test_refraction_keeps_the_tangential_velocity(self) -> None:
        traj = Problem(world(step), [0.0, 0.0], [3.0, 1.0]).solve(5)
        assert np.allclose(traj.v[-1], [np.sqrt(5.0), 1.0])

    def test_a_moving_step_does_work(self) -> None:
        """A wall coming at 1 m/s returns a particle at rest with 2 m/s."""
        def U(x, t, p):
            s = (x - ORIGIN)[0] - p["a"] + p["u"] * t
            return p["V"] * s / E.abs_(s)
        th = world(U, {**ONE, "u": Q(1.0, "m/s"), "V": Q(100.0, "J")}, dim=1)
        assert Problem(th, [0.0], [0.0]).solve(10).v[-1, 0] == pytest.approx(-2.0)

    def test_two_particles_exchange_an_impulse(self) -> None:
        """Hard spheres: a high jump at |Δr| = a exchanges the velocities of equal masses, and conserves momentum."""
        def U(x, y, p):
            s = p["a"] - (x - y).norm()
            return p["V"] * (1 + s / E.abs_(s)) / 2
        s = System(1)
        for m in (1.0, 1.0):
            s.particle(Q(m, "kg"))
        s.add(PairPotential(U, {"V": Q(100.0, "J"), "a": Q(1.0, "m")}))
        th = s.theory()
        traj = Problem(th, [0.0, 5.0], [2.0, 0.0]).solve(5)
        assert np.allclose(traj.v[-1], [0.0, 2.0])
        split = split_centre_of_mass(th)
        assert split.centre.closed and split.internal.closed
        assert th.third_law() == {"pair potential": {"weak": True, "strong": True}}

    def test_a_jump_of_the_vector_potential_is_refused(self) -> None:
        w = World(2)
        w.particle(Q(1.0, "kg"), Q(1.0, "C"))

        def A(x, t, p):
            s = (x - ORIGIN)[0]
            return E.vec(0, 1) * (p["A0"] * s / E.abs_(s))
        w.add(ElectromagneticPotential(None, A, params={"A0": Q(1.0, "T m")}))
        with pytest.raises(Refusal) as e:
            symmetries(w.theory())
        assert e.value.findings[0].kind == "unsupported"


class TestWalls:
    def test_an_annulus_is_a_billiard(self) -> None:
        domain = Disk((0, 0), 2.0) - Disk((0, 0), 0.5)
        th = world(domain=domain)
        traj = Problem(th, [1, 0], [0.3, 1]).solve(50)
        assert len(traj.reflections) > 5
        assert domain.sdf(traj.q).max() < 1e-9
        assert np.ptp(traj.evaluate(th.energy_function)) < 1e-12
        q, v = traj.q, traj.v
        L = q[:, 0] * v[:, 1] - q[:, 1] * v[:, 0]  # both walls are circles about the origin
        assert np.ptp(L) < 1e-6

    def test_a_thin_obstacle_is_not_jumped_over(self) -> None:
        thin = Box2D((-2, 2), (-2, 2)) - Disk((0.03, 0), 0.05)
        traj = Problem(world(domain=thin), [-1, 0], [1, 0]).solve(1.9, 2)
        assert traj.v[-1, 0] == pytest.approx(-1.0)
        assert traj.reflections[0] == pytest.approx(0.98)

    def test_a_bouncing_ball(self) -> None:
        w = World(2, domain=Box2D((-50, 50), (0, 10)))
        w.particle(Q(1.0, "kg"))
        w.add(UniformGravity(Q([0, -9.81], "m/s^2")))
        th = w.theory()
        traj = Problem(th, [0, 1], [1, 0]).solve(20)
        first = np.sqrt(2 / 9.81)
        assert np.allclose(traj.reflections, first * (1 + 2 * np.arange(len(traj.reflections))), atol=1e-7)
        assert np.ptp(traj.evaluate(th.energy_function)) < 1e-6


class TestSymmetries:
    def test_a_step_keeps_only_what_moves_along_it(self) -> None:
        r = symmetries(world(step))
        assert [g.describe() for g in r.generators] == ALONG_Y
        assert not r.parity and r.time_reversal and not r.unexplained

    def test_a_round_step_keeps_rotations(self) -> None:
        r = symmetries(world(disk))
        assert [g.describe() for g in r.generators] == ["time translation", "rotation about (0, 0)"]
        assert r.parity

    def test_a_force_that_only_switches_sides_is_not_uniform(self) -> None:
        """V = F|x|: constant on each side, and still not translation invariant."""
        assert names(world(lambda x, t, p: p["F"] * E.abs_((x - ORIGIN)[0]), {"F": Q(1.0, "N")})) == ALONG_Y

    def test_a_force_switched_on_is_not_stationary(self) -> None:
        def U(x, t, p):
            return p["F"] * (x - ORIGIN)[1] * (1 + E.abs_(t - p["t0"]) / (t - p["t0"]))
        assert "time translation" not in names(world(U, {"F": Q(1.0, "N"), "t0": Q(100.0, "s")}))

    def test_a_step_outside_spoils_the_centre_of_mass(self) -> None:
        s = System(1)
        for _ in range(2):
            s.particle(Q(1.0, "kg"))
        s.add(ExternalPotential(step, ONE))
        split = split_centre_of_mass(s.theory())
        assert not split.centre.closed and not split.internal.closed


class TestSmallAndFar:
    """A surface is found wherever it is, however small."""

    @staticmethod
    def region(cx, cy, radius):
        def U(x, t, p):
            r = x - ORIGIN - p["c"]
            s = p["R"] ** 2 - r.dot(r)
            return p["V"] * (1 + s / E.abs_(s)) / 2

        return world(U, {"V": Q(2.0, "J"), "c": Q([cx, cy], "m"), "R": Q(radius, "m")})

    @pytest.mark.parametrize("at", [(5.0, 0.0, 1.0), (500.0, 300.0, 1.0), (500.0, 300.0, 1e-3)])
    def test_its_symmetries(self, at) -> None:
        assert names(self.region(*at)) == ["time translation", f"rotation about ({at[0]:g}, {at[1]:g})"]

    def test_it_reflects(self) -> None:
        u = np.array([500.0, 300.0]) / np.hypot(500.0, 300.0)
        path = Problem(self.region(500.0, 300.0, 1.0), [0.0, 0.0], u).solve(700.0)
        assert len(path.reflections) == 1
        assert np.allclose(path.v[-1], -u, atol=1e-9)


class TestHonestErrors:
    """An estimate of 0 must mean that two different runs agree."""

    def test_a_small_disk_far_away_written_as_a_product(self) -> None:
        def U(x, t, p):
            a, b = x - ORIGIN - p["c"], x - ORIGIN - p["d"]
            s = (a.dot(a) - p["R"] ** 2) * (b.dot(b) - p["R"] ** 2)
            return p["V"] * (1 - s / E.abs_(s)) / 2

        far = world(U, {"V": Q(2.0, "J"), "c": Q([500.0, 300.0], "m"), "d": Q([503.0, 300.0], "m"), "R": Q(1e-2, "m")})
        u = np.array([500.0, 300.0]) / np.hypot(500.0, 300.0)
        path = Problem(far, [0.0, 0.0], u).solve(700.0)
        assert np.isclose(path.reflections[0], np.hypot(500.0, 300.0) - 1e-2, atol=1e-9)
        assert np.allclose(path.v[-1], -u, atol=1e-9)

    def test_what_double_precision_cannot_resolve_is_refused(self) -> None:
        w = World(2)
        w.particle(Q(1.0, "kg"))
        w.add(NewtonianGravity(Q(1.0, "m^3/s^2"), Q([0.0, 0.0], "m")))
        e = 0.99
        orbit = Problem(w.theory(), [1 - e, 0.0], [0.0, np.sqrt((1 + e) / (1 - e))])
        with pytest.raises(Refusal, match="precision"):
            orbit.solve(60 * np.pi)
        assert orbit.solve(60 * np.pi, precision=1e-3).error > 0


class TestSeveralAtOnce:
    """Impacts at one instant: the answer if every order gives it, and a refusal otherwise."""

    @staticmethod
    def spheres(masses, last=3.0):
        s = System(1)
        for m in masses:
            s.particle(Q(m, "kg"))

        def U(x, y, p):
            s = p["a"] - (x - y).norm()
            return p["V"] * (1 + s / E.abs_(s)) / 2

        s.add(PairPotential(U, {"V": Q(100.0, "J"), "a": Q(1.0, "m")}))
        return Problem(s.theory(), [-3.0, 0.0, last], [1.0, 0.0, -1.0])

    @pytest.mark.parametrize("off", [1e-4, 1e-8, 1e-9, 1e-11, 0.0])
    @pytest.mark.parametrize("way", [1, -1])
    def test_near_a_corner_of_a_box(self, off, way) -> None:
        box = world(domain=Box2D((0, 1), (0, 1)))
        path = Problem(box, [0.5, 0.5 + off], [way, way]).solve(way * 1.0)
        assert np.allclose(path.v[-1], [-way, -way], atol=1e-12)
        assert np.allclose(path.q[-1], [0.5, 0.5 - off], atol=1e-9)

    def test_a_corner_that_points_inwards(self) -> None:
        room = world(domain=Box2D((-2, 2), (-2, 2)) - Box2D((0, 2.5), (0, 2.5)))
        assert np.allclose(Problem(room, [-1.0, -1.0 + 1e-4], [1.0, 1.0]).solve(1.5).v[-1], [-1, 1])
        assert np.allclose(Problem(room, [-1.0, -1.0 - 1e-4], [1.0, 1.0]).solve(1.5).v[-1], [1, -1])
        with pytest.raises(Refusal) as refused:
            Problem(room, [-1.0, -1.0], [1.0, 1.0]).solve(1.5)
        assert refused.value.findings[0].kind == "undetermined"

    @pytest.mark.parametrize("start, velocity", [(-1.0, 1.0), (1.0, -1.0)])
    def test_the_corner_of_a_quadrant(self, start, velocity) -> None:
        def U(x, t, p):
            a, b = (x - ORIGIN)[0], (x - ORIGIN)[1]
            return p["V"] * (1 + a / E.abs_(a)) * (1 + b / E.abs_(b)) / 4

        quadrant = world(U, {"V": Q(5.0, "J")})
        with pytest.raises(Refusal) as refused:
            Problem(quadrant, [start, start], [velocity, velocity]).solve(1.5)
        assert refused.value.findings[0].kind == "undetermined"

    def test_a_body_hit_from_both_sides(self) -> None:
        with pytest.raises(Refusal) as refused:
            self.spheres([1.0, 2.0, 1.0]).solve(3.0)
        assert refused.value.findings[0].kind == "undetermined"

    def test_equal_bodies_agree_in_every_order(self) -> None:
        assert np.allclose(self.spheres([1.0, 1.0, 1.0]).solve(3.0).v[-1], [-1, 0, 1], atol=1e-9)

    def test_one_after_the_other_is_determined(self) -> None:
        path = self.spheres([1.0, 2.0, 1.0], last=3.001).solve(3.0)
        assert len(path.reflections) == 3
        assert np.isclose(path.v[-1] @ [1.0, 2.0, 1.0], 0.0, atol=1e-9)
