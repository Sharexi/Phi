"""Tests for interactions between particles (stage 2): derived pair forces, third law, reduction, closure."""

from __future__ import annotations

import json

import numpy as np
import pytest
import sympy as sp

from phi.core.refusal import Refusal
from phi.core.units import ENERGY, Q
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
from phi.system import (
    Coulomb,
    Interaction,
    LennardJones,
    MutualGravity,
    PairPotential,
    Spring,
    System,
    closure,
    split_centre_of_mass,
)
from phi.system.document import from_document, to_document
from phi.system.interactions import green_function
from phi.tokens import decode, encode, pack

G3 = Q(1.0, "m^3/(kg s^2)")
G2 = Q(1.0, "m^2/(kg s^2)")


def system(dim: int, *particles, terms=()) -> System:
    s = System(dim)
    for m, *c in particles:
        s.particle(Q(float(m), "kg"), Q(float(c[0]), "C") if c else None)
    for t in terms:
        s.add(t)
    return s


class TestDerivedPairPotential:
    def test_newton_and_coulomb_come_out_of_the_field_equation(self) -> None:
        th = system(3, (1, 2), (3, -1), terms=[MutualGravity(G3), Coulomb(Q(1.0, "A^2 s^4/(kg m^3)"))]).theory()
        r = sp.sqrt(sum((a - b) ** 2 for a, b in zip(th.sig.position(0), th.sig.position(1))))
        s = {str(x): x for x in th.sig.dims}
        gravity, coulomb = (t.potentials[0, 1] for t in th.interactions)
        assert sp.simplify(gravity + s["G"] * s["m_1"] * s["m_2"] / r) == 0
        assert sp.simplify(coulomb - s["q_1"] * s["q_2"] / (4 * sp.pi * s["eps0"] * r)) == 0
        assert set(th.check_units()) == {"kinetic", "mutual gravity", "Coulomb interaction"}

    @pytest.mark.parametrize("dim, screened", [(1, False), (2, False), (3, False), (1, True), (3, True)])
    def test_green_functions_solve_their_equation(self, dim, screened) -> None:
        r, mu, ref = sp.symbols("r mu ref", positive=True)
        G = green_function(dim, r, mu if screened else None, ref)
        operator = -sp.diff(r ** (dim - 1) * sp.diff(G, r), r) / r ** (dim - 1) + (mu**2 * G if screened else 0)
        assert sp.simplify(operator) == 0

    def test_the_zero_of_a_logarithmic_potential_does_not_matter(self) -> None:
        q, v = np.array([1.0, 0, -1, 0.5]), np.zeros(4)
        a = [system(2, (1,), (2,), terms=[MutualGravity(G2, Q(r0, "m"))]).theory().acceleration_function(0, q, v)
             for r0 in (1.0, 7.0)]
        assert np.allclose(*a, rtol=1e-12)

    def test_screening_disappears_at_large_length(self) -> None:
        eps = Q(1.0, "A^2 s^4/(kg m^3)")
        q, v = np.array([1.0, 0, 0, -1, 0.5, 0]), np.zeros(6)
        a = [system(3, (1, 1), (1, 1), terms=[c]).theory().acceleration_function(0, q, v)
             for c in (Coulomb(eps), Coulomb(eps, screening=Q(1e6, "m")))]
        assert np.allclose(*a, rtol=1e-9)

    def test_refusals_say_what_is_missing(self) -> None:
        with pytest.raises(Refusal) as e:
            green_function(2, sp.Symbol("r", positive=True))
        assert e.value.findings[0].kind == "undetermined"
        with pytest.raises(Refusal) as e:
            green_function(2, sp.Symbol("r", positive=True), mu=sp.Integer(1))
        assert e.value.findings[0].kind == "unsupported"
        with pytest.raises(Refusal) as e:
            system(3, (1, 1), (1,), terms=[Coulomb(Q(1.0, "A^2 s^4/(kg m^3)"))]).theory()
        assert e.value.findings[0].kind == "undetermined" and e.value.findings[0].found == [1]


class TestThirdLaw:
    @pytest.mark.parametrize("term", [
        MutualGravity(G3), Spring(Q(2.0, "N/m"), Q(1.0, "m")), LennardJones(Q(1.0, "J"), Q(1.0, "m")),
    ])
    def test_central_interactions_obey_the_strong_law(self, term) -> None:
        law = system(3, (1,), (2,), (3,), terms=[term]).theory().third_law()
        assert list(law.values()) == [{"weak": True, "strong": True}]

    def test_an_anisotropic_interaction_obeys_only_the_weak_law(self) -> None:
        U = PairPotential(lambda x, y, p: p["k"] * (x - y)[0] ** 2, {"k": Q(1.0, "N/m")})
        assert system(2, (1,), (2,), terms=[U]).theory().third_law() == {"pair potential": {"weak": True, "strong": False}}

    def test_without_translation_invariance_there_is_no_third_law(self) -> None:
        from phi.ir import ORIGIN

        U = PairPotential(lambda x, y, p: p["k"] * (x - ORIGIN).dot(y - ORIGIN), {"k": Q(1.0, "N/m")})
        th = system(2, (1,), (2,), terms=[U]).theory()
        assert not th.third_law()["pair potential"]["weak"]
        assert not any("momentum along" in c.name for c in symmetries(th).conserved)

    def test_an_asymmetric_pair_potential_is_refused(self) -> None:
        U = PairPotential(lambda x, y, p: p["k"] * (x - y)[0] * p["l"], {"k": Q(1.0, "N/m"), "l": Q(1.0, "m")})
        with pytest.raises(Refusal) as e:
            system(2, (1,), (1,), terms=[U]).theory()
        assert e.value.findings[0].kind == "inconsistent"

    def test_internal_forces_cancel_in_the_total(self) -> None:
        th = system(3, (1,), (2,), terms=[MutualGravity(G3), UniformGravity(Q([0, 0, -9.0], "m/s^2"))]).theory()
        g = sp.Matrix([s for s in th.sig.dims if str(s).startswith("g_")])
        assert sp.simplify(th.total_external_force - th.total_mass * g) == sp.zeros(3, 1)


class TestSymmetries:
    def test_two_bodies_have_the_ten_galilei_charges(self) -> None:
        r = symmetries(system(3, (1,), (3,), terms=[MutualGravity(G3)]).theory())
        assert len(r.generators) == len(r.conserved) == 10
        assert all(r.poisson)

    def test_real_magnitudes(self) -> None:
        """Earth, Moon and the real constant of gravity: tolerances must be relative."""
        r = symmetries(system(2, (5.97e24,), (7.35e22,), terms=[MutualGravity(Q(6.674e-11, "m^2/(kg s^2)"), Q(1.0, "m"))]).theory())
        assert len(r.generators) == len(r.conserved) == 6 and all(r.poisson)

    def test_a_very_weak_trap_still_breaks_translations(self) -> None:
        w = World(2)
        w.particle(Q(1.0, "kg"))
        w.add(HarmonicTrap(Q(1e-11, "N/m"), Q([0, 0], "m")))
        assert [g.describe() for g in symmetries(w.theory()).generators] == ["time translation", "rotation about (0, 0)"]

    def test_relabelling_identical_particles_changes_nothing(self) -> None:
        assert system(2, (1,), (1,), (2,), terms=[MutualGravity(G2, Q(1.0, "m"))]).theory().permutation_symmetric()


class TestReduction:
    def test_kepler_two_body_reduces_to_one_particle(self) -> None:
        split = split_centre_of_mass(system(3, (1,), (3,), terms=[MutualGravity(G3)]).theory())
        assert split.centre.closed and split.internal.closed
        m1, m2 = split.theory.masses
        assert sp.simplify(split.reduced_mass - m1 * m2 / (m1 + m2)) == 0

        w = World(3)  # one particle of the reduced mass, around a fixed centre of the total mass
        w.particle(Q(0.75, "kg"))
        w.add(NewtonianGravity(Q(4.0, "m^3/s^2"), Q([0, 0, 0], "m")))
        inner = split.internal_dynamics
        a = sp.lambdify(list(inner.space.q), split.theory.sig.substitute(inner.acceleration), "numpy")
        r = np.array([0.7, -0.4, 1.1])
        assert np.allclose(np.ravel(a(*r)), w.theory().acceleration_function(0.0, r, np.zeros(3)), rtol=1e-12)

    def test_the_reduced_motion_is_the_motion_of_the_pair(self) -> None:
        """A circular orbit of two unequal masses closes after T = 2π √(a³ / G(m₁ + m₂))."""
        th = system(2, (1,), (3,), terms=[PairPotential(lambda x, y, p: -p["g"] / (x - y).norm(), {"g": Q(3.0, "J m")})]).theory()
        speed = 2.0  # √(G M / a) with G M = 4, a = 1
        q0, v0 = [[0.75, 0], [-0.25, 0]], [[0, 0.75 * speed], [0, -0.25 * speed]]
        traj = Problem(th, q0, v0).solve(np.pi, 4000)
        assert np.allclose(traj.q[-1], traj.q[0], atol=1e-8)
        assert np.ptp(traj.evaluate(th.energy_function)) < 1e-9

    def test_equal_traps_keep_both_parts_separate_and_unequal_ones_do_not(self) -> None:
        trap = HarmonicTrap(Q(2.0, "N/m"), Q([1, 0], "m"))
        spring = Spring(Q(5.0, "N/m"), Q(0.5, "m"))
        equal = split_centre_of_mass(system(2, (1,), (1,), terms=[trap, spring]).theory())
        unequal = split_centre_of_mass(system(2, (1,), (2,), terms=[trap, spring]).theory())
        assert equal.centre.closed and equal.internal.closed
        assert not unequal.centre.closed

    @pytest.mark.parametrize("second, closes", [((2, 2), True), ((2, 1), False)])
    def test_kohn(self, second, closes) -> None:
        """In a uniform magnetic field the centre of mass is blind to the interaction iff q/m is common."""
        terms = [UniformMagnetic(Q(1.5, "T")), Coulomb(Q(1.0, "A^2 s^4/(kg m^2)"), r0=Q(1.0, "m"))]
        assert split_centre_of_mass(system(2, (1, 1), second, terms=terms).theory()).centre.closed is closes

    def test_an_external_attractor_does_not_close(self) -> None:
        th = system(3, (1,), (1,), terms=[NewtonianGravity(Q(1.0, "m^3/s^2"), Q([5.0, 0, 0], "m"))]).theory()
        split = split_centre_of_mass(th)
        assert not split.centre.closed
        with pytest.raises(Refusal):
            split.internal_dynamics  # noqa: B018

    def test_closure_of_any_linear_map(self) -> None:
        th = system(2, (1,), (1,), (1,), terms=[Spring(Q(1.0, "N/m"), Q(0.0, "m"))]).theory()
        first = np.eye(6)[:2]
        first_from_centre = first - np.tile(np.eye(2), 3) / 3
        assert not closure(th, first).closed  # one particle alone feels the others
        assert closure(th, first_from_centre).closed  # but harmonic springs give each deviation its own motion

    def test_three_bodies_have_a_reduced_metric_but_no_reduced_mass(self) -> None:
        split = split_centre_of_mass(system(2, (1,), (1,), (2,), terms=[MutualGravity(G2, Q(1.0, "m"))]).theory())
        assert split.reduced_metric.shape == (4, 4)
        with pytest.raises(Refusal) as e:
            split.reduced_mass  # noqa: B018
        assert e.value.findings[0].kind == "undetermined"


def mixed(order) -> System:
    return system(2, *order, terms=[UniformMagnetic(Q(0.5, "T")), MutualGravity(G2, Q(1.0, "m")),
                                    Spring(Q(2.0, "N/m"), Q(0.3, "m"))])


class TestDocumentsAndTokens:
    def test_documents_verify_and_tampering_fails(self) -> None:
        doc = json.loads(json.dumps(to_document(mixed([(1, 1), (2, -1)]), derive=True)))
        assert all(verify(doc).values())
        doc["derived"]["interactions"][0]["third_law"]["weak"] = False
        doc["derived"]["closure"]["internal"] = not doc["derived"]["closure"]["internal"]
        assert {k for k, ok in verify(doc).items() if not ok} == {"interactions", "closure"}

    def test_declared_tokens_are_lossless(self) -> None:
        s = mixed([(1, 1), (2, -1)])
        stream = encode(to_document(s))
        stream.ids()
        back = from_document(decode(stream))
        assert len(back.interactions) == 2 and len(back.fields) == 1
        x = np.random.default_rng(0).normal(size=4)
        assert np.allclose(back.theory().acceleration_function(0, x, x), s.theory().acceleration_function(0, x, x))

    def test_invariant_tokens_ignore_labels_and_the_zero_of_the_potential(self) -> None:
        a = encode(to_document(mixed([(1, 1), (1, 1), (2, -1)])), "invariant")
        b = encode(to_document(mixed([(2, -1), (1, 1), (1, 1)])), "invariant")
        assert a.tokens == b.tokens
        assert all(np.array_equal(x.value, y.value) for x, y in zip(a.decorations, b.decorations))
        assert a.tokens.count("PAIR_LAW") == 2  # light–light and light–heavy; one heavy particle has no partner
        a.ids()
        pack(a.decorations)
        streams = [encode(to_document(system(2, (1,), (2,), terms=[MutualGravity(G2, Q(r0, "m"))])), "invariant")
                   for r0 in (1.0, 5.0)]
        assert streams[0].tokens == streams[1].tokens
        assert all(np.array_equal(x.value, y.value) for x, y in zip(*(s.decorations for s in streams)))

    def test_inline_interactions_travel_too(self) -> None:
        s = system(2, (1,), (1,), terms=[Interaction("mine", "inline", "pair", {"k": Q(1.0, "J/m^2")},
                   PairPotential(lambda x, y, p: p["k"] * (x - y).dot(x - y), {"k": Q(1.0, "J/m^2")}).fields)])
        assert from_document(json.loads(json.dumps(to_document(s)))).theory().check_units()["mine"] == str(ENERGY)
