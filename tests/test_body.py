"""Rigid bodies: distributions of mass, orientation, dynamics, symmetries, documents."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.special import ellipj

from phi.body import (
    Ball, Body, BodyProblem, BodyState, BodyWorld, Box, Cylinder, Part, body_symmetries, from_axis_angle, from_euler,
    from_quaternion, to_euler, to_quaternion,
)
from phi.body.document import from_document, to_document
from phi.core.refusal import Refusal
from phi.core.units import Q
from phi.ir import ORIGIN
from phi.ir import expr as E
from phi.ir.document import dumps, loads, verify
from phi.mechanics.core import Lagrangian, PhaseSpace
from phi.particle import GravitationalPotential, HarmonicTrap, NewtonianGravity, UniformGravity

RHO = Q(1000.0, "kg/m^3")
START = BodyState([1.0, 0.5, 0.2], [0.1, 0.2, 0.3], from_euler(0.3, 0.8, 0.2), [1.0, 2.0, 3.0])


def m(x):
    return Q(x, "m")


def box(a, b, c, rho=RHO):
    return Body(Part(Box(m([a, b, c])), rho))


BRICK = box(0.1, 0.2, 0.3)
CUBE = box(0.1, 0.1, 0.1)
ROD = Body(Part(Cylinder(m(0.1), m(0.3)), RHO))
BALL = Body(Part(Ball(m(0.1)), RHO))
ODD = Body(Part(Box(m([0.1, 0.2, 0.3])), RHO), Part(Cylinder(m(0.05), m(0.1)), Q(3000.0, "kg/m^3"), m([0.02, 0.05, 0.2])),
           Part(Ball(m(0.04)), Q(8000.0, "kg/m^3"), m([0.09, 0.0, 0.0])))


def tide(a, b, c, w=0.0):
    def phi(x, t, p):
        r = x - ORIGIN
        s = p["a"] * r[0] ** 2 + p["b"] * r[1] ** 2 + p["c"] * r[2] ** 2
        return s * E.cos(p["w"] * t) if w else s

    params = {"a": Q(a, "1/s^2"), "b": Q(b, "1/s^2"), "c": Q(c, "1/s^2")}
    return GravitationalPotential(phi, params | ({"w": Q(w, "1/s")} if w else {}), name="tide")


def theory(body, *fields):
    world = BodyWorld(body)
    for f in fields:
        world.add(f)
    return world.theory()


def points_in(body, n, seed=0):
    """Random points of a body with the mass each stands for."""
    rng = np.random.default_rng(seed)
    points, masses = [], []
    for p in body.parts:
        y = rng.uniform(-1, 1, (n, 3)) * p.shape.reach
        inside = y[np.array([p.shape.outside(x).max() for x in y]) <= 0]
        points.append(inside @ p.turned.T + p.at.value)
        masses.append(np.full(len(inside), p.mass / len(inside)))
    return np.concatenate(points) - body.centre, np.concatenate(masses)


class TestMass:
    def test_the_moments_are_those_of_its_points(self) -> None:
        y, w = points_in(ODD, 400000)
        inertia = np.einsum("i,ijk->jk", w, np.einsum("ij,ij->i", y, y)[:, None, None] * np.eye(3) - y[:, :, None] * y[:, None, :])
        assert np.isclose(w.sum(), ODD.mass)
        assert np.abs(w @ y / ODD.mass).max() < 2e-3 * ODD.reach
        assert np.abs(inertia - ODD.inertia).max() < 0.01 * ODD.inertia.max()

    def test_the_transform_is_that_of_its_points(self) -> None:
        y, w = points_in(ODD, 60000)
        for k in np.random.default_rng(1).normal(size=(5, 3)) * 5:
            assert abs((w * np.exp(-1j * y @ k)).sum() - ODD.transform(k)) < 0.01 * ODD.mass

    def test_parts_may_touch_but_not_overlap(self) -> None:
        with pytest.raises(Refusal, match="overlap"):
            Body(Part(Ball(m(0.1)), RHO), Part(Ball(m(0.1)), RHO, m([0.1, 0, 0])))
        with pytest.raises(Refusal, match="must touch"):
            Body(Part(Ball(m(0.1)), RHO), Part(Ball(m(0.1)), RHO, m([0.3, 0, 0])))
        with pytest.raises(Refusal, match="overlap"):  # one inside the other
            Body(Part(Box(m([1.0, 1.0, 1.0])), RHO), Part(Ball(m(0.1)), RHO, m([0.2, 0, 0])))
        Body(Part(Ball(m(0.1)), RHO), Part(Ball(m(0.1)), RHO, m([0.2, 0, 0])))


class TestIdentity:
    """Two things are different when some physics can distinguish them."""

    def halves(self, turn=np.eye(3), shift=(0.0, 0.0, 0.0)):
        return Body(*(Part(Box(m([0.1, 0.1, 0.3])), RHO, m(turn @ [0, s * 0.05, 0] + np.array(shift)), turn) for s in (1, -1)))

    def test_how_it_was_put_together_does_not_matter(self) -> None:
        assert BRICK.same_as(self.halves())
        assert BRICK.same_as(self.halves(from_euler(0.3, 1.1, 2.0), (3, 1, 2)))
        pieces = Body(Part(Cylinder(m(0.1), m(0.1)), RHO, m([0, 0, 0.1])), Part(Cylinder(m(0.1), m(0.2)), RHO, m([0, 0, -0.05])))
        assert ROD.same_as(pieces)

    @pytest.mark.parametrize("edges, order", [((2e-3, 2e-3, 2e-3), 4), ((1e-3, 4e-3, 2e-3), 2)])
    def test_a_crumb_is_not_lost(self, edges, order) -> None:
        cube = box(1.0, 1.0, 1.0)
        crumbed = Body(*cube.parts, Part(Box(m(edges)), RHO, m([0, 0, 0.5 + edges[2] / 2])))
        assert not cube.same_as(crumbed)
        assert crumbed.symmetry.order == order

    def test_grids_cut_in_two_ways(self) -> None:
        rng = np.random.default_rng(3)
        for _ in range(12):
            x, y, z = (np.concatenate([[0], np.cumsum(rng.uniform(0.05, 1, 2))]) for _ in range(3))
            rho = rng.choice([1000.0, 2000.0], (2, 2))
            T, shift = from_quaternion(rng.normal(size=4)), rng.normal(size=3)

            def block(i, j, low, high, T=np.eye(3), shift=np.zeros(3), wider=0.0):
                a = np.array([x[i], y[j], low])
                b = np.array([x[i + 1] + wider * i, y[j + 1], high])
                return Part(Box(m(b - a)), Q(rho[i, j], "kg/m^3"), m(T @ (a + b) / 2 + shift), T)

            pairs = [(i, j) for i in range(2) for j in range(2)]
            fine = Body(*(block(i, j, *z[k:k + 2]) for i, j in pairs for k in range(2)))
            assert fine.same_as(Body(*(block(i, j, 0, z[2], T, shift) for i, j in pairs)))
            assert not fine.same_as(Body(*(block(i, j, 0, z[2], T, shift, 1e-6) for i, j in pairs)))

    def test_same_motion_in_a_simple_field_is_not_the_same_body(self) -> None:
        a = np.sqrt(12 / 5) * 0.1
        cube = box(a, a, a, Q(BALL.mass / a**3, "kg/m^3"))
        assert np.isclose(cube.mass, BALL.mass) and np.allclose(cube.inertia, BALL.inertia, atol=1e-12)
        assert not BALL.same_as(cube)
        assert BALL.distinguished_by(cube).startswith("higher moments")
        assert BRICK.distinguished_by(CUBE).startswith("mass")

    def test_a_non_uniform_field_does_tell_them_apart(self) -> None:
        a = np.sqrt(12 / 5) * 0.1
        cube = box(a, a, a, Q(BALL.mass / a**3, "kg/m^3"))
        node, weight = np.polynomial.legendre.leggauss(24)
        y = np.stack(np.meshgrid(node, node, node, indexing="ij"), axis=-1).reshape(-1, 3) * a / 2
        w = np.einsum("i,j,k->ijk", weight, weight, weight).reshape(-1) / 8
        distance = 0.3
        r = y + [distance, 0.0, 0.0]
        pull = (w * r[:, 0] / np.linalg.norm(r, axis=1) ** 3).sum()  # per unit of GM; a ball is pulled as a point
        assert abs(pull * distance**2 - 1) > 3e-3

    def test_mirror_images_are_different_bodies(self) -> None:
        def hand(s):
            return Body(Part(Box(m([0.1, 0.1, 0.1])), RHO), Part(Ball(m(0.02)), RHO, m([0.07, 0.01, 0])),
                        Part(Ball(m(0.03)), RHO, m([0, 0.08, 0.02 * s])))

        assert hand(1).same_as(hand(1)) and not hand(1).same_as(hand(-1))

    @pytest.mark.parametrize("body, kind, count", [(BRICK, "finite", 4), (box(0.1, 0.1, 0.2), "finite", 8), (CUBE, "finite", 24),
                                                   (ROD, "axial", 2), (BALL, "spherical", 1), (ODD, "finite", 1)])
    def test_symmetry_of_the_shape(self, body, kind, count) -> None:
        assert (body.symmetry.kind, len(body.symmetry.rotations)) == (kind, count)


class TestOrientation:
    def test_charts_agree(self) -> None:
        rng = np.random.default_rng(0)
        for _ in range(200):
            R = from_quaternion(rng.normal(size=4))
            assert np.allclose(from_quaternion(to_quaternion(R)), R, atol=1e-13)
            assert np.allclose(from_quaternion(-to_quaternion(R)), R, atol=1e-13)
            assert np.allclose(from_euler(*to_euler(R)), R, atol=1e-11)

    def test_euler_angles_do_not_cover_everything(self) -> None:
        with pytest.raises(Refusal) as refused:
            to_euler(from_axis_angle([0, 0, 1], 0.4))
        assert refused.value.findings[0].kind == "outside_validity"

    def test_states_that_nobody_can_tell_apart(self) -> None:
        w = [0.0, 0.0, 1.0]
        turned = from_axis_angle([0, 0, 1], 0.4)
        a, b = BodyState(omega=w), BodyState(omega=w, R=turned)
        assert a.same_as(b, BALL) and a.same_as(b, ROD) and not a.same_as(b, BRICK)
        assert not a.same_as(BodyState(omega=[0, 0, 2.0]), BALL)  # its spin is physical
        assert a.same_as(BodyState(omega=w, R=from_axis_angle([0, 0, 1], np.pi)), BRICK)
        assert not a.same_as(BodyState(omega=w, R=from_axis_angle([1, 0, 0], 0.4)), ROD)


class TestDynamics:
    def test_force_and_torque_are_the_sum_over_its_points(self) -> None:
        th = theory(ODD, tide(1.0, 2.0, 5.0), UniformGravity(Q([0.0, 0.0, -9.8], "m/s^2")))
        y, w = points_in(ODD, 40000)
        x, R = np.array([0.4, -0.3, 0.7]), from_euler(0.3, 0.8, 0.2)
        # The points stand for a body of slightly different moments, so compare with the inertia of the points.
        S = np.einsum("i,ij,ik->jk", w, y, y)
        r = x + y @ R.T
        pull = -2 * np.array([1.0, 2.0, 5.0]) * r + np.array([0, 0, -9.8])
        offset = (w @ y) @ R.T
        torque = np.cross(y @ R.T, w[:, None] * pull).sum(axis=0) - np.cross(offset, -2 * np.array([1.0, 2.0, 5.0]) * x + np.array([0, 0, -9.8]))
        points = dict(zip(th.second_moment, S.reshape(-1)))
        found = th.numeric(th.torque_in_space.subs({s: v for s, v in points.items() if s != 0}))
        assert np.allclose(found(0.0, x, np.zeros(3), R, np.zeros(3)).reshape(-1), torque, rtol=1e-9)
        assert np.allclose(th.centre.acceleration_function(0.0, x, np.zeros(3)), [-0.8, 1.2, -7.0 - 9.8], atol=1e-12)

    def test_the_lagrangian_in_euler_angles_gives_the_same_motion(self) -> None:
        th = theory(BRICK, tide(1.0, 2.0, -3.0))
        t = th.sig.t
        q = sp.Matrix(sp.symbols("alpha beta gamma", real=True))
        v = sp.Matrix(sp.symbols("v_alpha v_beta v_gamma", real=True))

        def about(k, a):
            c, s = sp.cos(a), sp.sin(a)
            return sp.Matrix([[c, -s, 0], [s, c, 0], [0, 0, 1]]) if k == 2 else sp.Matrix([[1, 0, 0], [0, c, -s], [0, s, c]])

        R = about(2, q[0]) * about(0, q[1]) * about(2, q[2])
        Rdot = sum((sp.diff(R, a) * b for a, b in zip(q, v)), sp.zeros(3, 3))
        W = R.T * Rdot
        swap = {**dict(zip(th.R, R)), **dict(zip(th.Omega, [W[2, 1], W[0, 2], W[1, 0]]))}
        Omega = sp.Matrix([W[2, 1], W[0, 2], W[1, 0]])
        L = th.sig.substitute(th.turning_lagrangian).subs(swap, simultaneous=True)
        chart = Lagrangian(PhaseSpace.from_coordinates(t, q, v), L)
        here = dict(zip([*q, *v], [0.3, 0.8, 0.2, 0.5, -0.7, 1.1]))
        p = chart.momentum
        a = np.linalg.solve(np.array(p.jacobian(v).subs(here), dtype=float),
                            np.array((sp.Matrix([sp.diff(L, x) for x in q]) - p.jacobian(q) * v).subs(here), dtype=float))
        change = Omega.jacobian(q) * v + Omega.jacobian(v) * sp.Matrix(a)
        direct = th.sig.substitute(th.angular_acceleration).subs(swap, simultaneous=True)
        assert np.allclose(np.array(change.subs(here), dtype=float), np.array(direct.subs(here), dtype=float), atol=1e-10)

    def test_a_free_brick_follows_jacobi(self) -> None:
        body = box(0.3, 0.2, 0.1)  # moments increase along x, y, z
        I1, I2, I3 = np.diag(body.inertia)
        w1, w3 = 1.0, 2.0  # Ω₂ = 0 at t = 0, with L² > 2 E I₂
        path = BodyProblem(theory(body), BodyState(omega=[w1, 0.0, w3])).solve(20.0, steps=200)
        rate = np.sqrt((I3 - I2) * (I3 - I1) / (I1 * I2)) * w3
        k2 = (I2 - I1) * I1 * w1**2 / ((I3 - I2) * I3 * w3**2)
        sn, cn, dn, _ = ellipj(rate * path.t, k2)
        amplitude = w1 * np.sqrt(I1 * (I3 - I1) / (I2 * (I3 - I2)))
        assert np.allclose(path.omega_body, np.column_stack([w1 * cn, amplitude * sn, w3 * dn]), atol=1e-8)

    @pytest.mark.parametrize("a, b", [(1e-5, 2e-5), (3e-7, 6e-7), (1e-8, 2e-8)])
    def test_a_thin_body_turns_like_a_thin_body(self, a, b) -> None:
        th = theory(box(a, b, 1.0))
        report = body_symmetries(th)
        assert len(report.conserved) == 4 and all(c.conserved and c.generates for c in report.conserved)
        start = np.array([1.0, 0.5, 0.7])
        k = [(1 - b**2) / (1 + b**2), -(1 - a**2) / (1 + a**2), (b**2 - a**2) / (b**2 + a**2)]
        exact = solve_ivp(lambda t, w: [k[0] * w[1] * w[2], k[1] * w[2] * w[0], k[2] * w[0] * w[1]], (0, 3), start,
                          method="DOP853", rtol=1e-12, atol=1e-14).y[:, -1]
        assert np.allclose(BodyProblem(th, BodyState(omega=start)).solve(3.0).omega_body[-1], exact, atol=1e-9)

    def test_a_thin_body_at_an_angle(self) -> None:
        G = from_euler(0.3, 1.1, 2.0)

        def rod(a, b):
            return Body(Part(Box(m([a, b, 1.0])), RHO, m([0, 0, 0]), G))

        assert len(rod(1e-3, 1e-3).free_axes) == 1 and len(rod(1e-3, 1.1e-3).free_axes) == 0
        assert np.allclose(rod(1e-3, 2e-3).principal[0], box(1e-3, 2e-3, 1.0).principal[0], rtol=1e-12)
        with pytest.raises(Refusal, match="thin"):
            theory(rod(1e-5, 2e-5))

    @pytest.mark.parametrize("width", [0.1, 0.01])
    def test_a_pulsed_tide(self, width) -> None:
        def phi(x, t, p):
            r = x - ORIGIN
            return (p["a"] * r[0] ** 2 - p["b"] * r[1] ** 2) * E.exp(-(((t - p["s"]) / p["w"]) ** 2))

        params = {"a": Q(30.0, "1/s^2"), "b": Q(20.0, "1/s^2"), "s": Q(3.0, "s"), "w": Q(width, "s")}
        path = BodyProblem(theory(BRICK, GravitationalPotential(phi, params)), START).solve(6.0)
        R, w = self.independent(lambda t: np.diag([60.0, -40.0, 0.0]) * np.exp(-(((t - 3) / width) ** 2)), 6.0)
        assert np.allclose(path.R[-1], R, atol=1e-7) and np.allclose(path.omega_body[-1], w, atol=1e-7)

    def test_a_tide_switched_on(self) -> None:
        def phi(x, t, p):
            r, s = x - ORIGIN, t - p["s"]
            return (p["a"] * r[0] ** 2 - p["b"] * r[1] ** 2) * (1 + s / E.abs_(s)) / 2

        field = GravitationalPotential(phi, {"a": Q(3.0, "1/s^2"), "b": Q(2.0, "1/s^2"), "s": Q(3.0, "s")})
        assert body_symmetries(theory(BRICK, field)).conserved == ()
        assert [c.name for c in body_symmetries(theory(ROD, field)).conserved] == ["spin along (0, 0, 1) in the body"]
        path = BodyProblem(theory(BRICK, field), START).solve(6.0)
        R, w = self.independent(lambda t: np.diag([6.0, -4.0, 0.0]) * (t > 3), 6.0, stop=3.0)
        assert np.allclose(path.R[-1], R, atol=1e-6) and np.allclose(path.omega_body[-1], w, atol=1e-6)

    @staticmethod
    def independent(tide, end, stop=None):
        """The motion of BRICK from START, integrating the rotation matrix directly."""
        S, inertia = BRICK.second_moment, BRICK.inertia

        def rate(t, y):
            R, w = y[:9].reshape(3, 3), y[9:]
            M = R.T @ tide(t) @ R
            C = M @ S - S @ M
            spin = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
            torque = np.array([C[1, 2], C[2, 0], C[0, 1]])
            return np.concatenate([(R @ spin).ravel(), np.linalg.solve(inertia, np.cross(inertia @ w, w) + torque)])

        y, t0 = np.concatenate([START.R.ravel(), START.omega_body]), 0.0
        for t1 in ([stop] if stop else []) + [end]:
            y = solve_ivp(rate, (t0, t1), y, method="DOP853", rtol=1e-12, atol=1e-13, max_step=0.01).y[:, -1]
            t0 = t1
        return y[:9].reshape(3, 3), y[9:]

    def test_the_middle_axis_is_unstable(self) -> None:
        for spin, flips in (([5.0, 1e-4, 0], False), ([1e-4, 5.0, 0], True), ([0, 1e-4, 5.0], False)):
            path = BodyProblem(theory(BRICK), BodyState(omega=spin)).solve(20.0)
            k = int(np.argmax(spin))
            assert (path.omega_body[:, k].min() < -4.9) == flips

    def test_the_frame_of_the_body_is_a_choice(self) -> None:
        G = from_euler(0.3, 1.1, 2.0)
        other = Body(*(Part(p.shape, p.density, m(G @ p.at.value + [3, 1, 2]), G @ p.turned) for p in ODD.parts))
        field = tide(1.0, 2.0, -3.0, w=2.0)
        one = BodyProblem(theory(ODD, field), START).solve(5.0)
        two = BodyProblem(theory(other, field), BodyState(START.x, START.v, START.R @ G.T, START.omega)).solve(5.0)
        assert np.allclose(one.R, two.R @ G, atol=1e-8) and np.allclose(one.omega, two.omega, atol=1e-7)

    def test_and_back_in_time(self) -> None:
        th = theory(BRICK, tide(1.0, 2.0, -3.0))
        there = BodyProblem(th, START).solve(1.0).state()  # short: along z this tide drives the centre apart
        back = BodyProblem(th, there, t0=1.0).solve(0.0).state()
        assert back.same_as(START, BRICK, tol=1e-6)

    def test_what_is_not_exact_is_refused(self) -> None:
        with pytest.raises(Refusal, match="quadratic"):
            BodyProblem(theory(BRICK, NewtonianGravity(Q(1.0, "m^3/s^2"), m([5.0, 0, 0]))), START).solve(1.0)
        with pytest.raises(Refusal, match="every element"):
            BodyWorld(BRICK).add(HarmonicTrap(Q(1.0, "N/m"), m([0.0, 0, 0])))


class TestSymmetries:
    @pytest.mark.parametrize("body, fields, names", [
        (BRICK, [], ["energy of turning"] + [f"spin along {a} in space" for a in ("(1, 0, 0)", "(0, 1, 0)", "(0, 0, 1)")]),
        (BRICK, [tide(1.0, 2.0, -3.0)], ["energy of turning"]),
        (BRICK, [tide(1.0, 1.0, -2.0, w=3.0)], ["spin along (0, 0, 1) in space"]),
        (ROD, [tide(1.0, 1.0, -2.0)], ["energy of turning", "spin along (0, 0, 1) in space", "spin along (0, 0, 1) in the body"]),
        (CUBE, [tide(1.0, 2.0, -3.0, w=3.0)], None),
    ])
    def test_charges_are_conserved_and_generate(self, body, fields, names) -> None:
        th = theory(body, *fields)
        report = body_symmetries(th)
        assert all(c.conserved and c.generates for c in report.conserved)
        if names is None:  # equal moments: no tide can turn it
            assert len(report.conserved) == 7
        else:
            assert [c.name for c in report.conserved] == names
        path = BodyProblem(th, START).solve(5.0, steps=50)
        for c in report.conserved:
            values = path.evaluate(c.expression)
            assert np.ptp(values) <= 1e-9 * max(np.abs(values).max(), 1e-3 * body.inertia.max())

    def test_a_turning_saddle_keeps_one_combination(self) -> None:
        def phi(x, t, p):
            r, a = x - ORIGIN, 2 * p["w"] * t
            return p["a"] * ((r[0] ** 2 - r[1] ** 2) * E.cos(a) + 2 * r[0] * r[1] * E.sin(a))

        th = theory(BRICK, GravitationalPotential(phi, {"a": Q(1.0, "1/s^2"), "w": Q(0.7, "1/s")}))
        (g,) = body_symmetries(th).turning
        assert g.tau == 1.0 and np.allclose(g.space, (0, 0, 0.7))

    def test_the_whole_angular_momentum_changes_by_the_torque(self) -> None:
        th = theory(BRICK, tide(1.0, 2.0, -3.0))
        L = th.centre.angular_momentum() + th.spin
        whole = th.centre.torque() + th.torque_in_space
        rng = np.random.default_rng(0)
        state = (0.0, rng.normal(size=3), rng.normal(size=3), from_quaternion(rng.normal(size=4)), rng.normal(size=3))
        rate = sp.Matrix([th.time_derivative(x) for x in L])
        assert np.allclose(th.numeric(rate)(*state), th.numeric(whole)(*state), atol=1e-12)


class TestDocuments:
    def world(self):
        return BodyWorld(ODD).add(tide(1.0, 2.0, -3.0, w=2.0)).add(UniformGravity(Q([0.0, 0.0, -9.8], "m/s^2")))

    def test_round_trip(self) -> None:
        doc = loads(dumps(to_document(self.world(), derive=True)))
        assert from_document(doc).body.same_as(ODD)
        assert set(verify(doc).values()) == {True}

    def test_a_wrong_claim_is_found(self) -> None:
        doc = loads(dumps(to_document(BodyWorld(BRICK), derive=True)))
        for block, change in (("mass_distribution", lambda b: b.update(mass=b["mass"] * 1.001)),
                              ("symmetries", lambda b: b["orientation"].pop()),
                              ("conserved", lambda b: b.pop()),
                              ("equation_of_motion", lambda b: b.pop("torque_in_body"))):
            wrong = copy.deepcopy(doc)
            change(wrong["derived"][block])
            assert [k for k, ok in verify(wrong).items() if not ok] == [block]
