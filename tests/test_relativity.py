"""Special relativity: the group from the metric, particles as orbits, world lines, symmetries, the Newtonian limit."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import sympy as sp

from phi.body import Body, BodyState, BodyWorld, Box, Part, from_euler, from_quaternion
from phi.core.description import Description
from phi.core.refusal import Refusal
from phi.core.units import Q
from phi.ir import ORIGIN
from phi.ir import expr as E
from phi.ir.document import dumps, loads, verify
from phi.mechanics.core import Lagrangian
from phi.particle import (
    ElectromagneticPotential, HarmonicTrap, Medium, Problem, UniformElectric, UniformGravity, UniformMagnetic, World, symmetries,
)
from phi.particle.fields import GAUGE
from phi.relativity import (
    SPEED_OF_LIGHT, Orbit, RelativisticProblem, RelativisticWorld, Spacetime, boost, classify, displacement, newtonian_content,
    newtonian_limit, orbit_dimension, relativistic_parent, relativistic_symmetries, rotation, slowness,
)
from phi.relativity.document import from_document, to_document
from phi.system import MutualGravity, System
from phi.tokens import VOCAB, decode, encode

ONE = Q(1.0, "m/s")
G = np.diag([-1.0, 1.0, 1.0, 1.0])


def world(*fields, dim=3, c=ONE, mass=1.0, charge=1.0):
    w = RelativisticWorld(dim, c)
    w.particle(Q(mass, "kg"), Q(charge, "C"))
    for f in fields:
        w.add(f)
    return w


def electric(*x):
    return UniformElectric(Q(list(x), "V/m"))


def magnetic(*x):
    return UniformMagnetic(Q(list(x), "T"))


def coulomb(k):
    return ElectromagneticPotential(lambda x, t, p: p["k"] / (x - ORIGIN).norm(), None, {"k": Q(k, "V m")})


def wave():
    return ElectromagneticPotential(None, lambda x, t, p: p["a"] * E.sin(p["w"] * (t - (x - ORIGIN)[2] / p["c"])),
                                    {"a": Q([0.5, 0, 0], "T m"), "w": Q(2.0, "1/s"), "c": ONE})


def some_motion(seed=0):
    rng = np.random.default_rng(seed)
    return boost(rng.normal(size=3) * 0.3, 1.0) @ rotation(from_quaternion(rng.normal(size=4))) @ displacement(rng.normal(size=4))


class TestSpacetime:
    @pytest.mark.parametrize("dim, count", [(1, 3), (2, 6), (3, 10)])
    def test_the_group_follows_from_the_metric(self, dim, count) -> None:
        s = Spacetime(dim)
        named = s.named().values()
        assert len(s.symmetries) == len(named) == count
        assert all(s.preserved_by(x) for x in [*s.symmetries, *named])
        assert sp.Matrix.hstack(*(x.entries for x in [*s.symmetries, *named])).rank() == count

    def test_it_contracts_to_the_galilei_algebra(self) -> None:
        s, w = Spacetime(3), sp.Symbol("w", positive=True)
        exact = {k: v for k, v in s.brackets(w).items() if any(x.has(w) for x in v.values())}
        assert exact == {("P1", "K1"): {"H": -w}, ("P2", "K2"): {"H": -w}, ("P3", "K3"): {"H": -w},
                         ("K1", "K2"): {"R12": -w}, ("K1", "K3"): {"R13": -w}, ("K2", "K3"): {"R23": -w}}
        limit = s.galilei_limit()
        assert all(limit[k] == {} for k in exact)
        assert limit["H", "K1"] == {"P1": -1}

    def test_intervals_are_what_all_frames_share(self) -> None:
        s, m = Spacetime(3, ONE), some_motion()
        x, y = np.random.default_rng(1).normal(size=(2, 4))
        assert np.isclose(s.interval(x, y), s.interval(m(x), m(y)))
        assert np.allclose((m @ m.inverse())(x), x)


class TestOrbits:
    KINDS = [(Orbit(1.0, 0.0, 1.0), None, 6), (Orbit(1.0, 0.7, 1.0), (1, 2, 3), 8), (Orbit(0.0, 0.0, 1.0), None, 6),
             (Orbit(0.0, -0.4, 1.0), None, 6)]

    @pytest.mark.parametrize("kind, spin, dimension", KINDS)
    def test_a_particle_is_an_orbit(self, kind, spin, dimension) -> None:
        rng = np.random.default_rng(0)
        motion = kind.motion(rng.normal(size=3), rng.normal(size=4), spin)
        moved = motion.moved(some_motion())
        for m in (motion, moved):
            found = classify(m.P, m.J, 1.0, massless=kind.mass == 0)
            assert np.isclose(found.mass, kind.mass) and np.isclose(found.spin, kind.spin)
            assert orbit_dimension(m) == dimension  # the phase space of the particle
        assert not motion.same_as(moved) and moved.moved(some_motion().inverse()).same_as(motion)

    def test_the_whole_line_is_one_point(self) -> None:
        kind = Orbit(1.0, 0.7, 1.0)
        a = kind.motion([0.3, 0.1, -0.2], [0, 1, 2, 3], [0, 0, 1])
        later = [5.0, *a.position(5.0)]
        assert a.same_as(kind.motion([0.3, 0.1, -0.2], later, [0, 0, 1]))

    @pytest.mark.parametrize("kind, spin", [(k, s) for k, s, _ in KINDS[:3]])
    def test_all_frames_agree_on_the_line(self, kind, spin) -> None:
        a, m = kind.motion([0.3, 0.1, -0.2], [0, 1, 2, 3], spin), some_motion()
        for event in m(np.array([[t, *a.position(t)] for t in (-1.0, 0.0, 2.0)])):
            assert np.allclose(a.moved(m).position(event[0]), event[1:], atol=1e-12)

    def test_light_with_helicity_has_no_line(self) -> None:
        with pytest.raises(Refusal) as refused:
            Orbit(0.0, 1.0, 1.0).motion([1.0, 0, 0]).position(0.0)
        assert refused.value.findings[0].kind == "undetermined"

    def test_what_is_alone_is_a_particle(self) -> None:
        light = Orbit(0.0, 0.0, 1.0)
        a, b = light.motion([1.0, 0, 0], [0, 0, 1, 0]), light.motion([-1.0, 0, 0], [0, 0, -1, 0])
        pair = classify(a.P + b.P, a.J + b.J, 1.0)
        assert np.isclose(pair.mass, 2.0) and np.isclose(pair.spin, 2.0)

    def test_slow_motions_are_told_apart(self) -> None:
        c = float(SPEED_OF_LIGHT.value)
        stone = Orbit(1.0)
        assert not stone.motion([0, 0, 0]).same_as(stone.motion([0.25, 0, 0]))
        assert stone.motion([0.25, 0, 0]).same_as(stone.motion([0.25, 0, 0], [4 * c, 1, 0, 0]))
        electron = Orbit(9.109e-31, 0.527e-34)
        up, down = (electron.motion([9.109e-25, 0, 0], [0, 1e-3, 2, 0], [0, 0, s]) for s in (1, -1))
        assert not up.same_as(down)
        there = boost([1e5, 0, 2e8], c)
        assert up.same_as(up.moved(there).moved(there.inverse()))

    def test_what_p_and_j_cannot_say(self) -> None:
        c = float(SPEED_OF_LIGHT.value)
        electron = Orbit(9.109e-31, 0.527e-34)
        slow = electron.motion([100 * electron.mass * c, 0, 0], [0, 0, 1e-12, 0], [0, 1, 1])
        found = classify(slow.P, slow.J)
        assert abs(found.mass - electron.mass) <= found.mass_error < 1e-10 * electron.mass
        assert abs(found.spin - electron.spin) <= found.spin_error < 1e-6 * electron.spin
        fast = electron.motion([2e7 * electron.mass * c, 0, 0], [0, 0, 1e-12, 0], [0, 1, 1])
        with pytest.raises(Refusal) as refused:
            classify(fast.P, fast.J)
        assert refused.value.findings[0].kind == "unsupported"

    def test_impossible_momenta(self) -> None:
        with pytest.raises(Refusal, match="faster than light"):
            classify([1.0, 2.0, 0, 0], np.zeros((4, 4)), 1.0)

    def test_a_body_seen_from_afar(self) -> None:
        body = Body(Part(Box(Q([0.1, 0.2, 0.3], "m")), Q(1000.0, "kg/m^3")))
        state = BodyState([1.0, 0.5, 0.2], [3.0, 0, 1.0], from_euler(0.3, 0.8, 0.2), [1.0, 2.0, 3.0])
        spin = state.R @ body.inertia @ state.omega_body
        s = float(np.linalg.norm(spin))
        particle = Orbit(body.mass, s).motion(body.mass * state.v, [0, *state.x], spin)
        seen = newtonian_content(particle)
        assert seen["left_out"] < 1e-15
        for name, value in (("momentum", body.mass * state.v), ("centre", state.x), ("spin", spin)):
            assert np.allclose(seen[name], value, rtol=1e-12)
        assert np.allclose(particle.angular_momentum, np.cross(state.x, body.mass * state.v) + spin, rtol=1e-9)
        assert np.allclose(particle.mass_moment, body.mass * state.x, rtol=1e-9)


class TestWorldLines:
    def test_constant_push(self) -> None:
        line = RelativisticProblem(world(electric(1.0, 0, 0)).theory(), np.zeros(4), np.zeros(3)).solve(5.0)
        assert np.allclose(line.x[:, 0], np.sinh(line.tau), rtol=1e-9)
        assert np.allclose(line.x[:, 1], np.cosh(line.tau) - 1, atol=1e-8 * np.cosh(5))

    def test_circles_slow_down_with_gamma(self) -> None:
        start = RelativisticProblem.with_velocity(world(magnetic(0, 0, 1.0)).theory(), np.zeros(4), [0.99, 0, 0])
        gamma = 1 / np.sqrt(1 - 0.99**2)
        line = start.solve_until(2 * np.pi * gamma)
        assert np.allclose(line.positions[-1], 0, atol=1e-8) and np.isclose(line.tau[-1], 2 * np.pi)

    def test_precession_of_sommerfeld(self) -> None:
        k, r = 0.05, 1.0
        line = RelativisticProblem(world(coulomb(-k)).theory(), [0, r, 0, 0], [0, 0.18, 0]).solve(200.0, steps=20000)
        x, y = line.positions[:, 0], line.positions[:, 1]
        radius, angle = np.hypot(x, y), np.unwrap(np.arctan2(y, x))
        i = np.flatnonzero((radius[1:-1] < radius[:-2]) & (radius[1:-1] <= radius[2:])) + 1
        turns = []
        for j in i[:2]:  # the vertex of the parabola through three samples
            a, b, _ = np.polyfit(line.tau[j - 1:j + 2] - line.tau[j], radius[j - 1:j + 2], 2)
            turns.append(np.interp(line.tau[j] - b / (2 * a), line.tau, angle))
        L = 0.18 * r
        assert np.isclose(turns[1] - turns[0], 2 * np.pi / np.sqrt(1 - (k / L) ** 2), rtol=1e-5)

    def test_another_frame_sees_the_same_physics(self) -> None:
        m = boost([0.4, -0.3, 0.5], 1.0) @ rotation(from_euler(0.3, 1.1, 2.0))
        fields = np.array([0.3, 0.1, -0.2]), np.array([0.5, -0.4, 1.0])
        th = world(electric(*fields[0]), magnetic(*fields[1])).theory()
        F = np.array(th.sig.substitute(th.F), dtype=float)
        back = m.inverse().Lambda
        seen = back.T @ F @ back
        E1, B1 = seen[1:, 0], np.array([seen[2, 3], seen[3, 1], seen[1, 2]])
        other = world(electric(*E1), magnetic(*B1)).theory()
        start = RelativisticProblem(th, [0.1, 0.2, 0.3, 0.4], [0.5, 0.6, -0.7])
        line = start.solve(4.0, steps=20)
        x, U = line.seen_from(m)
        there = RelativisticProblem(other, x[0], U[0, 1:]).solve(4.0, steps=20)
        assert np.allclose(there.x, x, rtol=1e-8, atol=1e-8) and np.allclose(there.U, U, rtol=1e-8, atol=1e-8)
        for name in th.field_invariants:
            assert np.isclose(float(th.sig.substitute(th.field_invariants[name])), float(other.sig.substitute(other.field_invariants[name])))

    @pytest.mark.parametrize("field", [coulomb(-0.1), wave(), magnetic(0.2, 0.5, 1.0)])
    def test_the_parameter_is_a_choice(self, field) -> None:
        """The Lagrangian in the time of a frame, through the general formulation, gives the flow in proper time."""
        th = world(field).theory()
        derived = Lagrangian(th.in_frame().space, th.lagrangian)
        rng = np.random.default_rng(0)
        t, q, v = 0.3, rng.normal(size=3), rng.normal(size=3) * 0.3
        here = {th.sig.t: t, **dict(zip(th.sig.q, q)), **dict(zip(th.sig.v, v))}
        s, L = th.sig, th.sig.substitute(derived.L)
        p = sp.Matrix([sp.diff(L, x) for x in s.v])
        right = sp.Matrix([sp.diff(L, x) for x in s.q]) - p.jacobian(s.q) * s.v - sp.diff(p, s.t)
        direct = np.linalg.solve(np.array(p.jacobian(s.v).subs(here), dtype=float), np.array(right.subs(here), dtype=float)).ravel()
        given = np.array(s.substitute(th.acceleration_in_frame).subs(here), dtype=float).ravel()
        assert np.allclose(direct, given, rtol=1e-10)
        gamma = 1 / np.sqrt(1 - v @ v)
        a = np.array(s.substitute(th.acceleration).subs({**here, **dict(zip(th.U, gamma * np.array([1, *v])))}), dtype=float).ravel()
        assert np.allclose((a[1:] - v * a[0]) / gamma**2, given, rtol=1e-10)

    def test_the_constraint_generates_the_motion(self) -> None:
        th = world(magnetic(0.2, 0.5, 1.0), electric(0.3, 0, 0)).theory()
        H, p = th.hamiltonian_constraint
        U = sp.Matrix([sp.diff(H, x) for x in p])
        on_shell = dict(zip(p, th.momentum))
        assert sp.simplify(U.subs(on_shell, simultaneous=True) - th.U) == sp.zeros(4, 1)
        force = sp.Matrix([-th.partial(H, k) for k in range(4)]).subs(on_shell, simultaneous=True)
        flow = sp.Matrix([th.time_derivative(x) for x in th.momentum])
        assert (force - flow).applyfunc(sp.simplify) == sp.zeros(4, 1)

    @pytest.mark.parametrize("push, end", [(1.0, 500.0), (1.0, 5000.0)])
    def test_until_a_time_far_beyond_its_own(self, push, end) -> None:
        line = RelativisticProblem(world(electric(push, 0, 0)).theory(), np.zeros(4), np.zeros(3)).solve_until(end)
        assert np.isclose(line.positions[-1, 0], np.sqrt(1 + end**2) - 1, rtol=1e-9)
        assert np.isclose(line.tau[-1], np.arcsinh(end), rtol=1e-6)

    def test_very_fast(self) -> None:
        proton = world(magnetic(0, 0, 8.0), c=SPEED_OF_LIGHT, mass=1.67262192e-27, charge=1.602176634e-19)
        p = 7e12 * 1.602176634e-19 / float(SPEED_OF_LIGHT.value)
        radius = p / (1.602176634e-19 * 8.0)
        c = float(SPEED_OF_LIGHT.value)
        line = RelativisticProblem(proton.theory(), np.zeros(4), [p, 0, 0]).solve_until(2 * np.pi * radius / c)
        assert np.isclose(np.ptp(line.positions[:, 1]) / 2, radius, rtol=1e-5)
        assert 7000 < line.gamma[0] < 8000

    def test_faster_than_light_is_refused(self) -> None:
        with pytest.raises(Refusal, match="speed of light"):
            RelativisticProblem.with_velocity(world().theory(), np.zeros(4), [1.0, 0, 0])


class TestSymmetries:
    @pytest.mark.parametrize("fields, count", [
        ([], 10), ([electric(1.0, 0, 0)], 6), ([magnetic(0, 0, 1.0)], 6), ([electric(1.0, 0, 0), magnetic(0, 1.0, 0)], 6),
        ([electric(0.3, 0.1, 0), magnetic(0.2, 0, 1.0)], 6), ([coulomb(-0.1)], 4), ([wave()], 5),
    ])
    def test_what_keeps_the_field_keeps_a_charge(self, fields, count) -> None:
        th = world(*fields).theory()
        report = relativistic_symmetries(th)
        assert len(report.generators) == len(report.conserved) == count and not report.without_charge
        line = RelativisticProblem(th, [0, 1.0, 0.5, 0.2], [0.1, 0.4, 0.3]).solve(4.0, steps=50)
        for q in report.conserved:
            values = line.evaluate(q.expression)
            assert np.ptp(values) <= 1e-9 * max(np.abs(values).max(), np.abs(line.U).max())

    def test_charges_do_not_see_the_gauge(self) -> None:
        plain = magnetic(0, 0, 1.0)
        other = plain.gauge_transform(lambda x, t, p: p["k"] * (x - ORIGIN)[0] ** 2 * t, Description(GAUGE, "odd"), {"k": Q(0.7, "Wb/(m^2 s)")})
        a, b = (relativistic_symmetries(world(f).theory()) for f in (plain, other))
        assert [q.name for q in a.conserved] == [q.name for q in b.conserved]
        rng = np.random.default_rng(0)
        states = [(rng.normal(size=4), rng.normal(size=4)) for _ in range(4)]
        ta, tb = world(plain).theory(), world(other).theory()
        for x, y in zip(a.conserved, b.conserved):
            gap = [float(ta.numeric(x.expression)(*s) - tb.numeric(y.expression)(*s)) for s in states]
            assert np.ptp(gap) < 1e-10  # a charge is defined up to a constant

    def test_a_pulse_of_light(self) -> None:
        pulse = ElectromagneticPotential(None, lambda x, t, p: p["a"] * E.exp(-(((t - (x - ORIGIN)[2] / p["c"]) / p["w"]) ** 2)),
                                         {"a": Q([0.5, 0, 0], "T m"), "w": Q(2.0, "s"), "c": ONE})
        report = relativistic_symmetries(world(pulse).theory())
        assert len(report.generators) == 5
        # The charge of one null rotation holds an error function, for which Phi has no word: listed without it.
        assert len(report.conserved) == 4 and len(report.without_charge) == 1

    def test_a_weak_field_next_to_a_huge_c(self) -> None:
        th = world(electric(1e-6, 0, 0), c=SPEED_OF_LIGHT).theory()
        assert len(relativistic_symmetries(th).generators) == 6


class TestNewtonianLimit:
    @pytest.mark.parametrize("fields", [[], [electric(0.3, 0.1, 0), magnetic(0.2, 0, 1.0)], [coulomb(-0.1)], [wave()]])
    def test_it_is_shown_for_each_world(self, fields) -> None:
        limit = newtonian_limit(world(*fields))
        assert limit.equation_of_motion and limit.lagrangian

    def test_motions_approach_as_one_over_c_squared(self) -> None:
        gaps = []
        fields = [electric(0.3, 0.1, 0), magnetic(0.2, 0, 1.0)]
        for c in (10.0, 20.0, 40.0):
            w = world(*fields, c=Q(c, "m/s"))
            line = RelativisticProblem.with_velocity(w.theory(), np.zeros(4), [0.5, 0.2, 0]).solve_until(5.0)
            newton = Problem(newtonian_limit(w).world.theory(), np.zeros(3), [0.5, 0.2, 0]).solve(5.0)
            gaps.append(np.abs(line.positions[-1] - newton.q[-1]).max())
            assert gaps[-1] < 20 * slowness(newton, w.spacetime.c).instant
        assert np.allclose([gaps[0] / gaps[1], gaps[1] / gaps[2]], 4, rtol=0.05)

    @pytest.mark.parametrize("turns", [100.25, 300.25])
    def test_newton_at_everyday_speeds(self, turns) -> None:
        start = RelativisticProblem.with_velocity(world(magnetic(0, 0, 1.0), c=SPEED_OF_LIGHT).theory(), np.zeros(4), [1.0, 0, 0])
        for line in (start.solve_until(2 * np.pi * turns), start.solve(2 * np.pi * turns)):
            assert np.allclose(line.positions[-1], [1, -1, 0], atol=1e-6)

    @pytest.mark.parametrize("v", [1.0, 1e3, 1e6])
    def test_newton_at_the_real_speed_of_light(self, v) -> None:
        w = world(coulomb(-1.0), c=SPEED_OF_LIGHT)
        r = 1 / v**2
        end = 12 * r / v
        line = RelativisticProblem.with_velocity(w.theory(), [0, r, 0, 0], [0, 0.6 * v, 0]).solve_until(end)
        newton = Problem(newtonian_limit(w).world.theory(), [r, 0, 0], [0, 0.6 * v, 0]).solve(end)
        out = slowness(newton)
        assert np.abs(line.positions - newton.q).max() / r < 1e-9 + 30 * out.accumulated
        assert out.accumulated > out.instant

    def test_there_and_back(self) -> None:
        w = World(3)
        w.particle(Q(1.0, "kg"), Q(1.0, "C"))
        w.add(magnetic(0, 0, 1.0))
        back = newtonian_limit(relativistic_parent(w)).world
        assert [g.describe() for g in symmetries(back.theory()).generators] == [g.describe() for g in symmetries(w.theory()).generators]

    @pytest.mark.parametrize("field, reason", [
        (UniformGravity(Q([0, 0, -9.8], "m/s^2")), "curves spacetime"), (HarmonicTrap(Q(1.0, "N/m"), Q([0, 0, 0], "m")), "covariant"),
        (Medium(Q(1.0, "kg/s")), "medium"),
    ])
    def test_what_has_no_parent_says_why(self, field, reason) -> None:
        w = World(3)
        w.particle(Q(1.0, "kg"))
        w.add(field)
        with pytest.raises(Refusal, match=reason):
            relativistic_parent(w)
        with pytest.raises(Refusal, match=reason):
            world(field)

    def test_nor_bodies_nor_action_at_a_distance(self) -> None:
        with pytest.raises(Refusal, match="rigidity"):
            relativistic_parent(BodyWorld(Body(Part(Box(Q([0.1, 0.2, 0.3], "m")), Q(1000.0, "kg/m^3")))))
        s = System(3)
        s.particle(Q(1.0, "kg"))
        s.particle(Q(1.0, "kg"))
        s.add(MutualGravity(Q(1.0, "m^3/(kg s^2)")))
        with pytest.raises(Refusal, match="no-interaction"):
            relativistic_parent(s)


class TestDocuments:
    def test_round_trip(self) -> None:
        w = world(electric(0.3, 0.1, 0), magnetic(0.2, 0, 1.0), c=SPEED_OF_LIGHT)
        doc = loads(dumps(to_document(w, derive=True)))
        assert from_document(doc).theory().F == w.theory().F
        assert set(verify(doc).values()) == {True}

    def test_a_wrong_claim_is_found(self) -> None:
        doc = loads(dumps(to_document(world(magnetic(0, 0, 1.0)), derive=True)))
        for block, change in (("field", lambda b: b["F"].update({"12": b["F"]["01"]})), ("symmetries", lambda b: b["generators"].pop()),
                              ("conserved", lambda b: b.reverse()), ("newtonian_limit", lambda b: b.update(lagrangian=False))):
            wrong = copy.deepcopy(doc)
            change(wrong["derived"][block])
            assert [k for k, ok in verify(wrong).items() if not ok] == [block]


class TestTokens:
    def test_the_declared_view_is_lossless(self) -> None:
        for w in (world(electric(0.3, 0.1, 0), magnetic(0.2, 0, 1.0), c=SPEED_OF_LIGHT), world(wave()), world()):
            stream = encode(to_document(w))
            back = from_document(decode(stream)).theory()
            here = w.theory()
            VOCAB.encode(stream.tokens)
            assert back.spacetime.c.value == here.spacetime.c.value
            rng = np.random.default_rng(0)
            x, U = rng.normal(size=4) * np.array([float(here.spacetime.c.value), 1, 1, 1]), rng.normal(size=4)
            assert np.allclose(back.numeric(back.acceleration)(x, U), here.numeric(here.acceleration)(x, U), rtol=1e-12)

    def test_models_see_the_field_and_never_the_potential(self) -> None:
        stream = encode(to_document(world(magnetic(0, 0, 1.0), coulomb(-0.1))), "invariant")
        assert not {t for t in stream.tokens if t.startswith(("SLOT_", "GAUGE_", "DEPENDS_"))}
        assert stream.tokens.count("FORCE") == 2 and "SYM_c" in stream.tokens
        VOCAB.encode(stream.tokens)

    def test_the_gauge_does_not_reach_them(self) -> None:
        plain = magnetic(0, 0, 1.0)
        other = plain.gauge_transform(lambda x, t, p: p["k"] * (x - ORIGIN)[0] ** 2 * t, Description(GAUGE, "odd"), {"k": Q(0.7, "Wb/(m^2 s)")})
        a, b = (encode(to_document(world(f)), "invariant") for f in (plain, other))
        assert a.tokens == b.tokens
        assert all(np.allclose(x.value, y.value) for x, y in zip(a.decorations, b.decorations))

    def test_old_ids_did_not_move(self) -> None:
        assert VOCAB.tokens[-2:] == ("CONSTRUCTION_relativistic_particle", "SYM_c")

    def test_bodies_have_no_words_yet(self) -> None:
        from phi.body.document import to_document as body_document

        doc = body_document(BodyWorld(Body(Part(Box(Q([0.1, 0.2, 0.3], "m")), Q(1000.0, "kg/m^3")))))
        for view in ("declared", "invariant"):
            with pytest.raises(Refusal, match="vocabulary"):
                encode(doc, view)
