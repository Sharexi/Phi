"""Tests for particle systems (stage 1: external fields) and the mechanics core under them."""

from __future__ import annotations

import json

import numpy as np
import pytest
import sympy as sp

from phi.core.units import Q
from phi.geometry.primitives import Disk
from phi.ir.document import verify
from phi.particle import (
    HarmonicTrap,
    NewtonianGravity,
    Problem,
    UniformGravity,
    UniformMagnetic,
    World,
    symmetries,
)
from phi.system import System
from phi.system.document import from_document, to_document
from phi.tokens.structure import decode, encode


def charged(n_light: int = 2, heavy: bool = True, dim: int = 3) -> System:
    s = System(dim)
    for _ in range(n_light):
        s.particle(Q(1.0, "kg"), Q(1.0, "C"))
    if heavy:
        s.particle(Q(2.0, "kg"), Q(-1.0, "C"))
    return s


class TestConstruction:
    def test_species_are_inferred_from_couplings(self) -> None:
        assert charged().species() == [(0, 1), (2,)]

    def test_kinetic_metric_is_block_diagonal_mass(self) -> None:
        th = charged().add(UniformGravity(Q([0, 0, -9.81], "m/s^2"))).theory()
        g = th.kinetic_metric
        expected = sp.diag(*[m for m in th.masses for _ in range(3)])
        assert sp.simplify(g - expected) == sp.zeros(9, 9)

    def test_charge_coupling_needs_every_charge(self) -> None:
        s = System(3)
        s.particle(Q(1.0, "kg"), Q(1.0, "C"))
        s.particle(Q(1.0, "kg"))
        s.add(UniformMagnetic(Q([0, 0, 1.0], "T")))
        with pytest.raises(ValueError, match="charge"):
            s.theory()

    def test_units(self) -> None:
        th = charged().add(UniformMagnetic(Q([0, 0, 0.5], "T"))).theory()
        assert set(th.check_units().values()) == {"L^2 M T^-2"}


class TestSingleParticleCrossCheck:
    """A one-particle system must be the single-particle theory, under a renaming of symbols."""

    @pytest.mark.parametrize("field", [
        UniformMagnetic(Q([0, 0, 0.7], "T")),
        NewtonianGravity(Q(2.0, "m^3/s^2"), Q([0.5, 0, 0], "m")),
        HarmonicTrap(Q(3.0, "N/m"), Q([0, 1, 0], "m")),
    ])
    def test_same_dynamics(self, field) -> None:
        w = World(3)
        w.particle(Q(1.5, "kg"), Q(0.4, "C"))
        w.add(field)
        s = System(3)
        s.particle(Q(1.5, "kg"), Q(0.4, "C"))
        s.add(field)
        a1, a2 = w.theory().acceleration_function, s.theory().acceleration_function
        rng = np.random.default_rng(1)
        for _ in range(5):
            t, q, v = 0.3, rng.normal(size=3) + 1.0, rng.normal(size=3)
            assert np.allclose(a1(t, q, v), a2(t, q, v), atol=1e-12)

    def test_same_symmetries(self) -> None:
        field = UniformMagnetic(Q([0, 0, 0.7], "T"))
        w = World(3)
        w.particle(Q(1.0, "kg"), Q(1.0, "C"))
        w.add(field)
        s = System(3)
        s.particle(Q(1.0, "kg"), Q(1.0, "C"))
        s.add(field)
        r1 = symmetries(w.theory(), poisson_check=False)
        r2 = symmetries(s.theory(), poisson_check=False)
        assert [g.describe() for g in r1.generators] == [g.describe() for g in r2.generators]


class TestSymmetries:
    def test_central_field_keeps_rotations_and_poisson_generates(self) -> None:
        th = charged().add(NewtonianGravity(Q(3.0, "m^3/s^2"), Q([0, 0, 0], "m"))).theory()
        r = symmetries(th)
        names = [g.describe() for g in r.generators]
        assert sum(n.startswith("rotation") for n in names) == 3
        assert r.poisson and all(r.poisson)

    def test_magnetic_field_with_opposite_charges(self) -> None:
        th = charged().add(UniformMagnetic(Q([0, 0, 0.5], "T"))).theory()
        r = symmetries(th)
        names = [g.describe() for g in r.generators]
        assert "time translation" in names
        assert any(n.startswith("rotation about axis (0, 0, 1)") for n in names)
        assert not r.time_reversal
        assert all(r.poisson)

    def test_annulus_domain_keeps_rotation_for_all_particles(self) -> None:
        domain = Disk((0, 0), 2.0) - Disk((0, 0), 0.5)
        s = System(2, domain=domain)
        s.particle(Q(1.0, "kg"))
        s.particle(Q(1.0, "kg"))
        names = [g.describe() for g in symmetries(s.theory(), poisson_check=False).generators]
        assert any(n.startswith("rotation") for n in names)
        assert not any(n.startswith("translation") for n in names)

    def test_permutation_within_species(self) -> None:
        th = charged().add(UniformMagnetic(Q([0, 0, 0.5], "T"))).theory()
        assert th.permutation_symmetric()


class TestTotals:
    def test_free_system_conserves_total_momentum(self) -> None:
        th = charged().theory()
        assert th.time_derivative(th.total_momentum) == sp.zeros(3, 1)

    def test_total_force_balances_momentum_change(self) -> None:
        th = charged().add(UniformGravity(Q([0, 0, -9.81], "m/s^2"))).theory()
        diff = th.time_derivative(th.total_momentum) - th.total_external_force
        assert sp.simplify(diff) == sp.zeros(3, 1)

    def test_torque_equals_change_of_angular_momentum(self) -> None:
        th = charged().add(UniformMagnetic(Q([0, 0, 0.5], "T"))).theory()
        diff = th.time_derivative(th.total_angular_momentum()) - th.total_torque()
        assert sp.simplify(diff) == sp.zeros(3, 1)


class TestTrajectories:
    def test_three_orbits_conserve_energy_and_angular_momentum(self) -> None:
        s = System(2)
        s.particle(Q(1.0, "kg"))
        s.particle(Q(1.0, "kg"))
        s.particle(Q(3.0, "kg"))
        s.add(NewtonianGravity(Q(1.0, "m^3/s^2"), Q([0, 0], "m")))
        th = s.theory()
        traj = Problem(th, [[1, 0], [0, 1.5], [-2, 0]], [[0, 1], [-0.8, 0], [0, 0.7]]).solve(10, 4000)
        assert np.ptp(traj.evaluate(th.energy_function)) < 1e-9
        assert np.ptp(traj.evaluate(th.total_angular_momentum()[0])) < 1e-9
        assert traj.particle(2)[0].shape == (4001, 2)

    def test_initial_state_size_is_checked(self) -> None:
        th = charged().theory()
        with pytest.raises(ValueError, match="9 components"):
            Problem(th, [0, 0, 0], [0, 0, 0])


class TestDocumentsAndTokens:
    def test_document_round_trip(self) -> None:
        s = charged().add(UniformMagnetic(Q([0, 0, 0.5], "T")))
        doc = json.loads(json.dumps(to_document(s)))
        assert to_document(from_document(doc))["declared"] == doc["declared"]

    def test_derived_blocks_verify_and_tampering_fails(self) -> None:
        s = charged().add(UniformMagnetic(Q([0, 0, 0.5], "T"))).add(UniformGravity(Q([0, 0, -9.81], "m/s^2")))
        text = json.dumps(to_document(s, derive=True))
        verdict = verify(json.loads(text))
        assert verdict and all(verdict.values())
        doc = json.loads(text)
        acc = doc["derived"]["equation_of_motion"]["acceleration"]
        acc[0], acc[2] = acc[2], acc[0]
        doc["derived"]["conserved"][0]["expression"] = doc["derived"]["conserved"][1]["expression"]
        doc["derived"]["species"] = [[0, 1, 2]]
        assert {k for k, ok in verify(doc).items() if not ok} == {"equation_of_motion", "conserved", "species"}

    def test_declared_tokens_are_lossless(self) -> None:
        s = charged().add(UniformGravity(Q([0, 0, -9.81], "m/s^2")))
        back = from_document(decode(encode(to_document(s))))
        assert [(p.mass.value, p.charge.value) for p in back.particles] == [(1.0, 1.0), (1.0, 1.0), (2.0, -1.0)]
        assert np.allclose(back.theory().acceleration_function(0, np.ones(9), np.zeros(9)),
                           s.theory().acceleration_function(0, np.ones(9), np.zeros(9)))

    def test_invariant_view_ignores_labels(self) -> None:
        def build(order):
            s = System(3)
            for m, c in order:
                s.particle(Q(m, "kg"), Q(c, "C"))
            return s.add(UniformMagnetic(Q([0, 0, 0.5], "T")))

        a = encode(to_document(build([(1, 1), (1, 1), (2, -1)])), "invariant")
        b = encode(to_document(build([(2, -1), (1, 1), (1, 1)])), "invariant")
        assert a.tokens == b.tokens
        assert all(np.array_equal(x.value, y.value) for x, y in zip(a.decorations, b.decorations))
        assert a.tokens.count("SPECIES") == 2
