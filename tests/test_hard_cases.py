"""Worlds chosen to break Phi: stiff bonds, distant times, tiny fields, collisions.

Each one gave a wrong answer once (`docs/design/notes_2026-12-22.md`, fourth
round, A to H). The common cause was deciding exact questions with
floating-point tolerances, or looking only at ordinary sizes and times.
"""

from __future__ import annotations

import numpy as np
import pytest

from phi.core.refusal import Refusal
from phi.core.units import Q
from phi.ir import ORIGIN
from phi.ir import expr as E
from phi.particle import ExternalPotential, HarmonicTrap, NewtonianGravity, Problem, UniformGravity, World, symmetries
from phi.system import MutualGravity, PairPotential, Spring, System, split_centre_of_mass

ZERO = Q([0, 0], "m")


def pair(*terms, masses=(1.0, 1.0), dim=2):
    s = System(dim)
    for m in masses:
        s.particle(Q(m, "kg"))
    for t in terms:
        s.add(t)
    return s.theory()


def quartic(k: float):
    def U(x, t, p):
        r = x - ORIGIN
        return p["k4"] * r.dot(r) ** 2
    return ExternalPotential(U, {"k4": Q(k, "J/m^4")})


def pulsed(power: int, k, unit: str):
    def U(x, t, p):
        r = x - ORIGIN
        return p["k4"] * r.dot(r) ** power * E.exp(-(((t - p["t0"]) / p["tau"]) ** 2))
    return ExternalPotential(U, {"k4": Q(k, unit), "t0": Q(100.0, "s"), "tau": Q(1.0, "s")})


class TestClosure:
    @pytest.mark.parametrize("stiffness", [1e12, 1e30])
    def test_a_stiff_bond_does_not_hide_an_external_field(self, stiffness) -> None:  # A
        split = split_centre_of_mass(pair(quartic(1.0), Spring(Q(stiffness, "N/m"), Q(0.0, "m"))))
        assert not split.centre.closed and not split.internal.closed
        assert split.centre.defect > 0.1  # and it is a large effect on the centre, not a marginal one
        with pytest.raises(Refusal):
            split.internal_dynamics  # noqa: B018

    def test_a_stiff_bond_alone_closes(self) -> None:
        split = split_centre_of_mass(pair(Spring(Q(1e30, "N/m"), Q(1.0, "m")), UniformGravity(Q([0, -9.81], "m/s^2"))))
        assert split.centre.closed and split.internal.closed

    def test_a_distant_pulse_is_seen(self) -> None:  # B
        split = split_centre_of_mass(pair(pulsed(2, 1.0, "J/m^4"), Spring(Q(1.0, "N/m"), Q(0.0, "m"))))
        assert not split.centre.closed

    @pytest.mark.parametrize("r0", [1.0, 1e4])
    def test_the_verdict_does_not_depend_on_a_descriptor(self, r0) -> None:  # C
        th = pair(HarmonicTrap(Q(1.0, "N/m"), ZERO), quartic(1e-11), MutualGravity(Q(1.0, "m^2/(kg s^2)"), Q(r0, "m")))
        assert not split_centre_of_mass(th).centre.closed


class TestSymmetries:
    @pytest.mark.parametrize("trap", [1e-9, 1e-25])
    def test_a_weak_trap_under_a_strong_bond(self, trap) -> None:  # D
        r = symmetries(pair(HarmonicTrap(Q(trap, "N/m"), ZERO), Spring(Q(1.0, "N/m"), Q(1.0, "m"))))
        assert len(r.generators) == len(r.conserved) == 2

    def test_a_distant_pulse_breaks_time_translation(self) -> None:  # E
        w = World(2)
        w.particle(Q(1.0, "kg"))
        w.add(UniformGravity(Q([0, -9.81], "m/s^2"))).add(pulsed(1, 1.0, "J/m^2"))
        names = [g.describe() for g in symmetries(w.theory()).generators]
        assert "time translation" not in names
        assert not any(n.startswith(("translation", "boost")) for n in names)

    def test_symmetries_that_only_the_sum_has(self) -> None:
        w = World(2)
        w.particle(Q(1.0, "kg"))
        w.add(HarmonicTrap(Q(1.0, "N/m"), Q([1, 0], "m"))).add(HarmonicTrap(Q(1.0, "N/m"), Q([-1, 0], "m")))
        assert "rotation about (0, 0)" in [g.describe() for g in symmetries(w.theory()).generators]


def test_the_third_law_is_judged_for_the_declared_world() -> None:  # F
    def with_e(e: float):
        return PairPotential(lambda x, y, p: p["k"] * (x - y).dot(x - y) + p["e"] * (x - ORIGIN).dot(y - ORIGIN),
                             {"k": Q(1.0, "N/m"), "e": Q(e, "N/m")})
    assert pair(with_e(0.0)).third_law()["pair potential"] == {"weak": True, "strong": True}
    assert not pair(with_e(1e-20)).third_law()["pair potential"]["weak"]


class TestTrajectories:
    G = Q(1.0, "m^3/(kg s^2)")

    @pytest.mark.parametrize("steps", [1000, 1001, 4000])
    def test_a_collision_is_refused(self, steps) -> None:  # G
        problem = Problem(pair(MutualGravity(self.G), dim=3), [[-0.5, 0, 0], [0.5, 0, 0]], np.zeros((2, 3)))
        with pytest.raises(Refusal) as e:
            problem.solve(2.0, steps)
        until = e.value.findings[0].remedy["solve_until"]
        assert until == pytest.approx(np.pi / 4, abs=0.01)  # t = π/2 · √(d³ / 2GM), with GM = 2
        problem.solve(until, steps)

    def test_a_close_passage_is_solved(self) -> None:  # H
        th = pair(MutualGravity(self.G), dim=3)
        traj = Problem(th, [[-0.5, 0, 0], [0.5, 0, 0]], [[0, 0.05, 0], [0, -0.05, 0]]).solve(3.0)
        assert np.ptp(traj.evaluate(th.energy_function)) < 1e-5


# Fifth round, I to M: features that sampling and agreement between runs both miss.


def lump(center, offset=None, width=0.1, height=1.0):
    """A Gaussian bump of potential energy at center (+ offset)."""
    def U(x, t, p):
        r = x - ORIGIN - p["c"] - p["b"]
        return p["h"] * E.exp(-r.dot(r) / p["w"] ** 2)
    offset = [0.0] * len(center) if offset is None else offset
    return ExternalPotential(U, {"c": Q(center, "m"), "b": Q(offset, "m"), "w": Q(width, "m"), "h": Q(height, "J")})


def single(*terms, dim=2):
    w = World(dim)
    w.particle(Q(1.0, "kg"))
    for t in terms:
        w.add(t)
    return w.theory()


def soft_wall(multiple: float):
    def U(x, t, p):
        s = (x - ORIGIN)[0] - multiple * p["L"]
        return p["k"] * (s + E.abs_(s)) ** 2
    return ExternalPotential(U, {"k": Q(1.0, "N/m"), "L": Q(1.0, "m")})


class TestFeaturesInUnexpectedPlaces:
    def names(self, theory) -> list[str]:
        return [g.describe() for g in symmetries(theory).generators]

    def test_a_lump_at_a_combination_of_parameters(self) -> None:  # I
        assert self.names(single(HarmonicTrap(Q(1.0, "N/m"), ZERO), lump([100.0, 0], [0, 100.0]))) == ["time translation"]

    def test_a_distant_soft_wall(self) -> None:  # J
        assert self.names(single(HarmonicTrap(Q(1.0, "N/m"), ZERO), soft_wall(50.0))) == ["time translation"]

    def test_a_thin_slab_between_two_walls(self) -> None:
        def U(x, t, p):  # |s| + |s − d| − |2s − d| is zero except for 0 < s < d
            s = (x - ORIGIN)[0] - 500 * p["d0"]
            return p["f"] * (E.abs_(s) + E.abs_(s - p["d"]) - E.abs_(2 * s - p["d"]))
        thin = ExternalPotential(U, {"f": Q(1.0, "N"), "d": Q(1e-3, "m"), "d0": Q(1.0, "m")})
        assert "translation along (1, 0)" not in self.names(single(thin))

    @pytest.mark.parametrize("seed", [0, 1])
    def test_a_lump_in_a_crowded_world(self, seed) -> None:  # K
        traps = [HarmonicTrap(Q(1.0, "N/m"), Q([float(i % 4), float(i // 4)], "m")) for i in range(12)]
        report = symmetries(single(*traps, lump([500.0, 500.0])), seed=seed)
        assert [g.describe() for g in report.generators] == ["time translation"]

    def test_related_functions_are_recognised(self) -> None:
        """Rotation about a lump, and exponentials that are powers or products of one another."""
        def U(x, t, p):
            r = x - ORIGIN
            u = r.dot(r) / p["w"] ** 2
            return p["h"] * (E.exp(-u) * E.exp(-u) - E.exp(-2 * u) + E.exp(-3 * u))
        related = ExternalPotential(U, {"w": Q(0.1, "m"), "h": Q(1.0, "J")})
        assert self.names(single(related)) == ["time translation", "rotation about (0, 0)"]
        assert self.names(single(lump([500.0, 500.0]))) == ["time translation", "rotation about (500, 500)"]

    def test_closure_sees_a_distant_lump(self) -> None:
        split = split_centre_of_mass(pair(lump([300.0, 0], [0, 400.0]), Spring(Q(1.0, "N/m"), Q(1.0, "m"))))
        assert not split.centre.closed and not split.internal.closed


class TestFeaturesInTheWay:
    @pytest.mark.parametrize("width", [1.0, 1e-2, 1e-3, 1e-6])
    def test_a_short_pulse_is_not_stepped_over(self, width) -> None:  # L
        def U(x, t, p):
            return -p["F"] * (x - ORIGIN)[0] * E.exp(-(((t - p["t0"]) / p["tau"]) ** 2))
        pulse = ExternalPotential(U, {"F": Q(1.0 / width, "N"), "t0": Q(50.03, "s"), "tau": Q(width, "s")})
        traj = Problem(single(pulse, dim=1), [0.0], [0.0]).solve(100.0)
        assert traj.v[-1, 0] == pytest.approx(np.sqrt(np.pi), rel=1e-6)

    @pytest.mark.parametrize("height, end", [(10.0, None), (0.1, 100.0)])
    def test_a_thin_barrier_is_met(self, height, end) -> None:  # M
        traj = Problem(single(lump([50.03], width=1e-3, height=height), dim=1), [0.0], [1.0]).solve(100.0)
        if end is None:
            assert traj.v[-1, 0] == pytest.approx(-1.0, rel=1e-6) and abs(traj.q[-1, 0]) < 0.1
        else:
            assert traj.v[-1, 0] == pytest.approx(1.0, rel=1e-6) and traj.q[-1, 0] == pytest.approx(end, abs=0.01)

    def test_backwards_in_time(self) -> None:
        def U(x, t, p):
            return -p["F"] * (x - ORIGIN)[0] * E.exp(-(((t - p["t0"]) / p["tau"]) ** 2))
        pulse = ExternalPotential(U, {"F": Q(1e3, "N"), "t0": Q(-50.03, "s"), "tau": Q(1e-3, "s")})
        traj = Problem(single(pulse, dim=1), [0.0], [0.0]).solve(-100.0)
        assert traj.v[-1, 0] == pytest.approx(-np.sqrt(np.pi), rel=1e-6)

    def test_two_pulses_within_one_step(self) -> None:
        def pulse(t0):
            def U(x, t, p):
                return -p["F"] * (x - ORIGIN)[0] * E.exp(-(((t - p["t0"]) / p["tau"]) ** 2))
            return ExternalPotential(U, {"F": Q(1e4, "N"), "t0": Q(t0, "s"), "tau": Q(1e-4, "s")})
        traj = Problem(single(pulse(50.03), pulse(50.05), dim=1), [0.0], [0.0]).solve(100.0)
        assert traj.v[-1, 0] == pytest.approx(2 * np.sqrt(np.pi), rel=1e-6)

    def test_a_narrow_attractor_without_exponentials(self) -> None:
        """A small deep centre passed at speed: the kick must equal the one resolved with short spans."""
        attractor = NewtonianGravity(Q(1e-3, "m^3/s^2"), Q([50.03, 0], "m"))
        theory = single(attractor)
        whole = Problem(theory, [0.0, 1e-3], [1.0, 0.0]).solve(100.0)
        half = Problem(theory, [0.0, 1e-3], [1.0, 0.0]).solve(50.0)
        rest = Problem(theory, half.q[-1], half.v[-1]).solve(50.0, 20000)
        assert np.allclose(whole.v[-1], rest.v[-1], atol=1e-5)
        assert abs(whole.v[-1, 1]) > 0.1


class TestManyPeaks:
    """Sixth round, S and T: several peaks between the two ends of a step."""

    def final_speed(self, shape, params, T=100.0) -> float:
        def U(x, t, p):
            return -p["F"] * (x - ORIGIN)[0] * shape(t, p)
        return Problem(single(ExternalPotential(U, {"F": Q(1.0, "N"), **params}), dim=1), [0.0], [0.0]).solve(T).v[-1, 0]

    def test_a_train_of_pulses(self) -> None:
        v = self.final_speed(lambda t, p: E.exp(p["k"] * (E.cos(2 * E.PI * t / p["P"]) - 1)),
                             {"k": Q(1e6, "1"), "P": Q(0.05, "s")}, T=5.0)
        assert v == pytest.approx(100 * 0.05 / np.sqrt(2 * np.pi * 1e6), rel=1e-5)

    def test_one_exponent_with_two_peaks(self) -> None:
        v = self.final_speed(lambda t, p: E.exp(-(((t - p["a"]) * (t - p["b"]) / p["w2"]) ** 2)),
                             {"a": Q(50.02, "s"), "b": Q(50.07, "s"), "w2": Q(1e-6, "s^2")})
        assert v == pytest.approx(2 * np.sqrt(np.pi) * 1e-6 / 0.05, rel=1e-6)

    def test_a_very_high_power(self) -> None:
        v = self.final_speed(lambda t, p: E.cos(t / p["s"]) ** 1000000, {"s": Q(1.0, "s")})
        assert v == pytest.approx(31.5 * np.sqrt(2 * np.pi / 1e6), rel=1e-5)
