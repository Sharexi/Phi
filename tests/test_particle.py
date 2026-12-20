"""Tests for the point-particle construction: theory, gauge, units, symmetries."""

from __future__ import annotations

import numpy as np
import pytest
import sympy as sp

from phi import ir
from phi.core.description import Description
from phi.core.units import DimensionError, Q
from phi.particle import (
    GAUGE,
    ExternalPotential,
    HarmonicTrap,
    Medium,
    NewtonianGravity,
    UniformElectric,
    UniformGravity,
    UniformMagnetic,
    World,
    symmetries,
)


def world(dim: int, *fields, mass: float = 1.0, charge: float | None = None) -> World:
    w = World(dim)
    w.particle(Q(mass, "kg"), None if charge is None else Q(charge, "C"))
    for f in fields:
        w.add(f)
    return w


def names(report) -> set[str]:
    return {g.describe() for g in report.generators}


class TestWorld:
    def test_one_particle_only(self) -> None:
        w = World(3)
        w.particle(Q(1.0, "kg"))
        with pytest.raises(ValueError):
            w.particle(Q(1.0, "kg"))

    def test_charge_coupled_field_needs_a_charge(self) -> None:
        with pytest.raises(ValueError, match="charge"):
            world(3, UniformElectric(Q([1, 0, 0], "V/m"))).theory()

    def test_wrong_parameter_dimension_is_refused(self) -> None:
        with pytest.raises(ValueError, match="dimension"):
            world(3, UniformGravity(Q([0, 0, -9.81], "m/s"))).theory()

    def test_repeated_fields_get_distinct_symbols(self) -> None:
        th = world(3, HarmonicTrap(Q(1, "kg/s^2"), Q([0, 0, 0], "m")),
                   HarmonicTrap(Q(2, "kg/s^2"), Q([1, 0, 0], "m"))).theory()
        assert {"k", "k2"} <= {str(s) for s in th.sig.values}


class TestEquationOfMotion:
    def test_free_fall(self) -> None:
        th = world(3, UniformGravity(Q([0, 0, -9.81], "m/s^2"))).theory()
        a = th.acceleration_function(0.0, np.zeros(3), np.zeros(3))
        assert np.allclose(a, [0, 0, -9.81])

    def test_lorentz_force_is_derived(self) -> None:
        th = world(3, UniformElectric(Q([1, 0, 0], "V/m")),
                   UniformMagnetic(Q([0, 0, 2], "T")), mass=2.0, charge=3.0).theory()
        v = np.array([0.5, -1.0, 0.2])
        expected = 3.0 * (np.array([1, 0, 0]) + np.cross(v, [0, 0, 2])) / 2.0
        assert np.allclose(th.acceleration_function(0.0, np.ones(3), v), expected)

    def test_drag(self) -> None:
        th = world(2, Medium(Q(0.5, "kg/s"), Q([1, 0], "m/s")), mass=2.0).theory()
        a = th.acceleration_function(0.0, np.zeros(2), np.array([3.0, 0.0]))
        assert np.allclose(a, [-0.5, 0.0])

    def test_kepler(self) -> None:
        th = world(3, NewtonianGravity(Q(4.0, "m^3/s^2"), Q([0, 0, 0], "m"))).theory()
        a = th.acceleration_function(0.0, np.array([2.0, 0, 0]), np.zeros(3))
        assert np.allclose(a, [-1.0, 0, 0])


class TestGauge:
    def test_dynamics_do_not_depend_on_the_gauge(self) -> None:
        B = UniformMagnetic(Q([0, 0, 0.5], "T"))
        landau = B.gauge_transform(
            lambda q, t, p: p["B"][2] * q[0] * q[1] / 2, Description(GAUGE, "landau")
        )
        wild = B.gauge_transform(
            lambda q, t, p: ir.sin(q[0] / p["ell"]) * p["Phi"] + p["V"] * t,
            Description(GAUGE, "wild"),
            {"ell": Q(1.0, "m"), "Phi": Q(0.3, "T*m^2"), "V": Q(2.0, "V")},
        )
        theories = [world(3, f, charge=1.0).theory() for f in (B, landau, wild)]
        reference = theories[0].acceleration
        for th in theories[1:]:
            assert sp.simplify(th.acceleration - reference) == sp.zeros(3, 1)
            assert sp.simplify(th.magnetic_field - theories[0].magnetic_field) == sp.zeros(3, 1)
            assert sp.simplify(th.electric_field - theories[0].electric_field) == sp.zeros(3, 1)
        # The potentials themselves differ.
        A0 = theories[0].contributions[0].potentials[1]
        A1 = theories[1].contributions[0].potentials[1]
        assert sp.simplify(A1 - A0) != sp.zeros(3, 1)

    def test_derived_fields(self) -> None:
        th = world(3, UniformElectric(Q([1, 2, 3], "V/m")),
                   UniformMagnetic(Q([0, 0, 0.5], "T")), charge=1.0).theory()
        E, B = th.electric_field, th.magnetic_field
        assert [str(e) for e in E] == ["E_x", "E_y", "E_z"]
        assert [str(b) for b in B] == ["B_x", "B_y", "B_z"]


class TestUnits:
    def test_consistent_world(self) -> None:
        report = world(3, UniformGravity(Q([0, 0, -9.81], "m/s^2")),
                       UniformMagnetic(Q([0, 0, 1], "T")), Medium(Q(0.1, "kg/s")),
                       charge=1.0).theory().check_units()
        assert "uniform gravity" in report.lagrangian_terms
        assert "medium" in report.forces

    def test_inconsistent_potential_is_caught(self) -> None:
        r = lambda q: q - ir.ORIGIN
        bad = ExternalPotential(lambda q, t, p: p["k"] * r(q).dot(r(q)), {"k": Q(1.0, "kg/s")}, "bad")
        with pytest.raises(DimensionError, match="bad"):
            world(3, bad).theory().check_units()

    def test_positions_are_points(self) -> None:
        """Dotting a position needs a reference point: the type system refuses q·q."""
        with pytest.raises(ir.IRTypeError):
            ExternalPotential(lambda q, t, p: p["k"] * q.dot(q), {"k": Q(1.0, "kg/s^2")}, "origin-free?")

    def test_sympy_functions_on_ir_nodes_give_a_clear_error(self) -> None:
        B = UniformMagnetic(Q([0, 0, 0.5], "T"))
        with pytest.raises(ir.IRTypeError, match="phi.ir"):
            B.gauge_transform(lambda q, t, p: sp.sin(q[0]), Description(GAUGE, "x"))


class TestSymmetries:
    def test_free_particle_has_the_full_galilei_algebra(self) -> None:
        report = symmetries(world(3).theory())
        assert report.dimension == 10
        assert report.parity and report.time_reversal
        assert len(report.conserved) == 10

    def test_uniform_gravity_keeps_rotations_about_g_only(self) -> None:
        report = symmetries(world(3, UniformGravity(Q([0, 0, -9.81], "m/s^2"))).theory())
        assert report.dimension == 8
        assert "rotation about axis (0, 0, 1) through (0, 0, 0)" in names(report)
        assert not report.parity

    def test_central_force_rotations_are_about_its_centre(self) -> None:
        report = symmetries(world(3, NewtonianGravity(Q(1, "m^3/s^2"), Q([1, 2, 0], "m"))).theory())
        assert report.dimension == 4
        assert "rotation about axis (0, 0, 1) through (1, 2, 0)" in names(report)
        assert not any(n.startswith("translation") or n.startswith("boost") for n in names(report))
        energy = next(c for c in report.conserved if c.name == "energy")
        assert energy.expression.has(sp.Symbol("x", real=True))

    def test_magnetic_field_breaks_time_reversal_and_transverse_boosts(self) -> None:
        report = symmetries(world(3, UniformMagnetic(Q([0, 0, 0.5], "T")), charge=1.0).theory())
        assert not report.time_reversal
        assert "boost along (0, 0, 1)" in names(report)
        assert "boost along (1, 0, 0)" not in names(report)
        # Translations are symmetries; their charges include the gauge term.
        assert any(c.name.startswith("momentum along (1, 0, 0)") for c in report.conserved)

    def test_drag_keeps_symmetries_but_conserves_nothing(self) -> None:
        report = symmetries(world(3, Medium(Q(0.1, "kg/s"))).theory())
        assert report.dimension == 7  # boosts broken by the medium's rest frame
        assert not report.time_reversal
        assert report.conserved == ()
        assert len(report.without_charge) == 7

    def test_2d_trap(self) -> None:
        report = symmetries(world(2, HarmonicTrap(Q(2, "kg/s^2"), Q([1, 0], "m"))).theory())
        assert names(report) == {"time translation", "rotation about (1, 0)"}


class TestTrajectories:
    def test_free_fall_matches_the_exact_solution(self) -> None:
        from phi.particle import Problem

        th = world(3, UniformGravity(Q([0, 0, -9.81], "m/s^2"))).theory()
        traj = Problem(th, [0, 0, 10], [1, 0, 0]).solve(1.0, steps=100)
        assert np.allclose(traj.q[-1], [1.0, 0.0, 10 - 9.81 / 2], atol=1e-10)

    def test_conserved_quantities_are_conserved_along_kepler_orbits(self) -> None:
        from phi.particle import Problem

        th = world(3, NewtonianGravity(Q(1.0, "m^3/s^2"), Q([0, 0, 0], "m"))).theory()
        report = symmetries(th)
        traj = Problem(th, [1, 0, 0], [0, 1.2, 0.1]).solve(10.0, steps=4000)
        for c in report.conserved:
            values = traj.evaluate(c.expression)
            assert np.ptp(values) < 1e-6, c.name

    def test_drag_dissipates_energy(self) -> None:
        from phi.particle import Problem

        th = world(2, HarmonicTrap(Q(1, "kg/s^2"), Q([0, 0], "m")), Medium(Q(0.2, "kg/s"))).theory()
        traj = Problem(th, [1, 0], [0, 1]).solve(10.0, steps=2000)
        energy = traj.evaluate(th.energy_function)
        assert np.all(np.diff(energy) <= 1e-12)
        assert energy[-1] < 0.5 * energy[0]

    def test_trajectory_is_frame_tagged_and_can_change_frame(self) -> None:
        from phi.core import Atlas, FRAME, check_invariance, frame, rigid_transition, rotation_2d
        from phi.particle import Problem

        th = world(2, HarmonicTrap(Q(1, "kg/s^2"), Q([0, 0], "m"))).theory()
        traj = Problem(th, [1, 0], [0, 1]).solve(1.0, steps=50)
        atlas = Atlas(FRAME)
        atlas.add(rigid_transition(th.sig.frame, frame("rotated"), rotation_2d(0.7), [1.0, -2.0]))
        pos = traj.positions()
        assert pos.description(FRAME) == th.sig.frame
        step_lengths = lambda q: np.linalg.norm(np.diff(q, axis=0), axis=1)
        assert check_invariance(step_lengths, pos, atlas)


class TestSymmetryRegressions:
    def test_2d_central_force_keeps_its_rotation(self) -> None:
        """Round-off in an exactly-zero condition must not hide a symmetry."""
        report = symmetries(world(2, NewtonianGravity(Q(1.0, "m^3/s^2"), Q([0, 0], "m"))).theory())
        assert names(report) == {"time translation", "rotation about (0, 0)"}
        assert {c.name.split(",")[0] for c in report.conserved} == {"energy", "angular momentum"}


class TestDomains:
    def test_domain_dimension_must_match(self) -> None:
        from phi.geometry import Box2D

        with pytest.raises(ValueError):
            World(3, domain=Box2D((0, 1), (0, 1)))

    @pytest.mark.parametrize(
        "domain, expected",
        [
            (None, {"time translation", "rotation about (0, 0)", "translation along (1, 0)",
                    "translation along (0, 1)", "boost along (1, 0)", "boost along (0, 1)"}),
            ("box", {"time translation"}),
            ("disk_at_1_0", {"time translation", "rotation about (1, 0)"}),
            ("annulus", {"time translation", "rotation about (0, 0)"}),
            ("box_with_off_centre_hole", {"time translation"}),
        ],
    )
    def test_the_domain_breaks_symmetries(self, domain, expected) -> None:
        from phi.geometry import Box2D, Disk

        shapes = {
            None: None,
            "box": Box2D((-1, 1), (-1, 1)),
            "disk_at_1_0": Disk((1, 0), 2.0),
            "annulus": Disk((0, 0), 2.0) - Disk((0, 0), 0.5),
            "box_with_off_centre_hole": Box2D((-2, 2), (-1, 1)) - Disk((0.5, 0), 0.3),
        }
        w = World(2, domain=shapes[domain])
        w.particle(Q(1.0, "kg"))
        assert names(symmetries(w.theory())) == expected


class TestGaugeInvariantContent:
    def _two_holes(self):
        from phi.geometry import Box2D, Disk

        return Box2D((-3, 3), (-2, 2)) - Disk((-1.2, 0), 0.5) - Disk((1.2, 0), 0.5)

    def test_flux_tubes_exert_no_force_but_have_holonomy(self) -> None:
        from phi.particle import FluxTube, gauge_invariant_content

        w = World(2, domain=self._two_holes())
        w.particle(Q(1.0, "kg"), Q(1.0, "C"))
        w.add(FluxTube(Q(2.0, "Wb"), Q([-1.2, 0], "m"))).add(FluxTube(Q(-0.5, "Wb"), Q([1.2, 0], "m")))
        th = w.theory()
        assert th.acceleration == sp.zeros(2, 1)
        content = gauge_invariant_content(th, resolution=40)
        assert content.betti == (1, 2, 0)
        assert list(content.magnetic_field) == [0]
        assert sorted(np.round(np.abs(content.holonomies), 9)) == [0.5, 2.0]

    def test_holonomies_are_gauge_invariant(self) -> None:
        from phi.particle import FluxTube, gauge_invariant_content

        tube = FluxTube(Q(2.0, "Wb"), Q([-1.2, 0], "m"))
        other = tube.gauge_transform(
            lambda q, t, p: p["Phi"] * (q[0] ** 2 / p["L"] ** 2 - ir.sin(q[1] / p["L"])),
            Description(GAUGE, "other"),
            {"L": Q(1.0, "m")},
        )
        values = []
        for f in (tube, other):
            w = World(2, domain=self._two_holes())
            w.particle(Q(1.0, "kg"), Q(1.0, "C"))
            w.add(f).add(UniformMagnetic(Q(0.3, "T")))
            values.append(gauge_invariant_content(w.theory(), resolution=40).holonomies)
        assert np.allclose(values[0], values[1], atol=1e-9)

    def test_uniform_field_holonomy_is_the_enclosed_flux(self) -> None:
        """Stokes: ∮A = B × (signed area enclosed by the loop)."""
        from phi.geometry import Disk
        from phi.particle import gauge_invariant_content

        w = World(2, domain=Disk((0, 0), 2.0) - Disk((0, 0), 0.6))
        w.particle(Q(1.0, "kg"), Q(1.0, "C"))
        w.add(UniformMagnetic(Q(0.7, "T")))
        content = gauge_invariant_content(w.theory(), resolution=50)
        (z,) = content.cycles
        pts = content.mesh.world_vertices
        area = 0.0
        for c, (a, b) in zip(z.coefficients, content.mesh.complex.simplices(1)):
            area += 0.5 * c * (pts[a, 0] * pts[b, 1] - pts[b, 0] * pts[a, 1])
        assert content.holonomies[0] == pytest.approx(0.7 * area, rel=1e-9)

    def test_no_domain_means_no_holonomies(self) -> None:
        from phi.particle import gauge_invariant_content

        content = gauge_invariant_content(world(2, UniformMagnetic(Q(0.5, "T")), charge=1.0).theory())
        assert content.betti is None and content.holonomies.size == 0

    def test_quantum_phase(self) -> None:
        from phi.particle import FluxTube, gauge_invariant_content
        from phi.particle.gauge import HBAR

        w = World(2, domain=self._two_holes())
        w.particle(Q(1.0, "kg"), Q(1.0, "C"))
        w.add(FluxTube(Q(np.pi * HBAR, "Wb"), Q([-1.2, 0], "m")))  # half a flux quantum for unit charge
        content = gauge_invariant_content(w.theory(), resolution=40)
        assert sorted(np.round(content.phases(1.0), 9)) == [0.0, round(np.pi, 9)]


class TestMechanics:
    def _theory(self):
        return world(3, UniformMagnetic(Q([0, 0, 0.5], "T")), UniformElectric(Q([1, 0, 0], "V/m")),
                     NewtonianGravity(Q(3.0, "m^3/s^2"), Q([1, 0, 0], "m")), Medium(Q(0.2, "kg/s")),
                     mass=2.0, charge=1.5).theory()

    def test_field_forces_add_up_to_m_a(self) -> None:
        th = self._theory()
        total = sum(th.forces.values(), sp.zeros(3, 1))
        assert sp.simplify(total - th.force) == sp.zeros(3, 1)

    def test_lorentz_force_is_gauge_free(self) -> None:
        B = UniformMagnetic(Q([0, 0, 0.5], "T"))
        landau = B.gauge_transform(lambda q, t, p: p["B"][2] * q[0] * q[1] / 2, Description(GAUGE, "landau"))
        f1 = list(world(3, B, charge=1.0).theory().forces.values())[0]
        f2 = list(world(3, landau, charge=1.0).theory().forces.values())[0]
        assert sp.simplify(f1 - f2) == sp.zeros(3, 1)

    @pytest.mark.slow
    def test_balance_laws(self) -> None:
        th = self._theory()
        c = sp.Matrix([1, 0, 0])
        assert sp.simplify(th.time_derivative(th.angular_momentum(c)) - th.torque(c)) == sp.zeros(3, 1)
        assert sp.simplify(th.time_derivative(th.kinetic) - th.power()) == 0

    def test_magnetic_force_does_no_work(self) -> None:
        th = self._theory()
        name = next(n for n in th.forces if n.startswith("uniform magnetic"))
        assert th.power(name) == 0

    def test_central_force_has_no_torque_about_its_centre(self) -> None:
        th = self._theory()
        centre = sp.Matrix([s for s in th.sig.values if str(s).startswith("c_")])
        tau = th.torque(centre, field="Newtonian gravity")
        assert sp.simplify(th.sig.substitute(tau)) == sp.zeros(3, 1)
        assert sp.simplify(tau) == sp.zeros(3, 1)

    def test_canonical_and_kinetic_angular_momentum_differ_by_the_gauge_term(self) -> None:
        th = world(3, UniformMagnetic(Q([0, 0, 0.5], "T")), charge=1.0).theory()
        diff = sp.simplify(th.canonical_angular_momentum() - th.angular_momentum())
        assert diff != sp.zeros(3, 1)
        assert th.angular_momentum().free_symbols.isdisjoint({sp.Symbol("B_z", real=True)})

    def test_angular_momentum_needs_two_dimensions(self) -> None:
        with pytest.raises(ValueError):
            world(1).theory().angular_momentum()

    def test_angular_momentum_change_equals_integrated_torque(self) -> None:
        from phi.particle import Problem

        th = world(2, NewtonianGravity(Q(1.0, "m^3/s^2"), Q([0, 0], "m")), Medium(Q(0.05, "kg/s"))).theory()
        traj = Problem(th, [1.0, 0.0], [0.0, 1.0]).solve(6.0, steps=6000)
        L = traj.evaluate(th.angular_momentum()[0])
        tau = traj.evaluate(th.torque()[0])
        integral = np.concatenate([[0.0], np.cumsum(0.5 * (tau[1:] + tau[:-1]) * np.diff(traj.t))])
        assert np.allclose(L - L[0], integral, atol=1e-6)
        assert L[-1] < L[0]
