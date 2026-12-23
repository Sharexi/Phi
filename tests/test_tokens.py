"""Tests for tokenization: closed vocabulary, lossless declared view, gauge-blind invariant view."""

from __future__ import annotations

import numpy as np
import pytest
import sympy as sp

from phi import ir
from phi.core.description import Description
from phi.core.units import Q
from phi.geometry import Box2D, Disk
from phi.ir.document import from_document, to_document
from phi.particle import (
    GAUGE,
    ExternalPotential,
    FluxTube,
    HarmonicTrap,
    Medium,
    NewtonianGravity,
    Problem,
    UniformElectric,
    UniformGravity,
    UniformMagnetic,
    World,
)
from phi.particle.library import LIBRARY
from phi.tokens import VOCAB, decode, encode, pack, trajectory_decorations
from phi.tokens.structure import _Writer

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


def worlds():
    out = []
    w = World(3)
    w.particle(Q(2.0, "kg"), Q(1.5, "C"))
    w.add(UniformGravity(Q([0, 0, -9.81], "m/s^2"))).add(UniformMagnetic(Q([0, 0, 0.5], "T")))
    w.add(UniformElectric(Q([1, 0, 0], "V/m"))).add(NewtonianGravity(Q(3.0, "m^3/s^2"), Q([1, 0, 0], "m")))
    w.add(Medium(Q(0.2, "kg/s"), Q([0.1, 0, 0], "m/s")))
    out.append(("3D many fields", w))

    w = World(2, domain=Box2D((-3, 3), (-2, 2)) - Disk((-1.2, 0), 0.5))
    w.particle(Q(1.0, "kg"), Q(1.0, "C"))
    tube = FluxTube(Q(2.0, "Wb"), Q([-1.2, 0], "m"))
    w.add(tube.gauge_transform(lambda x, t, p: p["Phi"] * ir.sin(x[0] / p["L"]), Description(GAUGE, "other"),
                               {"L": Q(1.0, "m")}))
    w.add(UniformMagnetic(Q(0.3, "T"))).add(HarmonicTrap(Q(1.0, "kg/s^2"), Q([0, 1], "m"))).add(Medium(Q(0.1, "kg/s")))
    out.append(("2D domain gauge-transformed", w))

    w = World(1)
    w.particle(Q(1.0, "kg"))
    w.add(ExternalPotential(lambda x, t, p: p["k"] * (x - ir.ORIGIN)[0] ** 4, {"k": Q(1.0, "kg/(m^2*s^2)")}, "quartic"))
    out.append(("1D inline quartic", w))
    return out


WORLDS = worlds()


class TestVocabulary:
    def test_it_is_closed_and_has_no_physics_names(self) -> None:
        physics = set(LIBRARY) | {"gravity", "Lorentz", "Kepler", "flux", "trap", "medium"}
        assert not any(name.lower() in tok.lower() for tok in VOCAB.tokens for name in physics)

    def test_ids_round_trip(self) -> None:
        toks = ["BOS", "OP_add", "ARITY_2", "INT_1", "PARAM_3", "EOS"]
        assert VOCAB.decode(VOCAB.encode(toks)) == toks
        with pytest.raises(KeyError):
            VOCAB.encode(["Lorentz_force"])

    def test_numbers(self) -> None:
        w = _Writer()
        from fractions import Fraction

        w.number(Fraction(3))
        w.number(Fraction(-1, 2))
        w.number(Fraction(981, 100))
        assert w.tokens == ["INT_3", "RAT", "INT_-1", "INT_2", "NUM", "REF_0"]
        assert w.decorations[0].exact == "981/100"


@pytest.mark.slow
@pytest.mark.parametrize("label, world", WORLDS, ids=[w[0] for w in WORLDS])
class TestDeclaredView:
    def test_it_is_lossless(self, label, world) -> None:
        stream = encode(to_document(world), "declared")
        again = from_document(decode(stream))
        a, b = world.theory(), again.theory()
        assert sp.simplify(a.sig.substitute(a.acceleration) - b.sig.substitute(b.acceleration)).is_zero_matrix

    def test_every_token_is_in_the_vocabulary(self, label, world) -> None:
        stream = encode(to_document(world), "declared")
        assert len(stream.ids()) == len(stream)

    def test_every_reference_has_a_decoration(self, label, world) -> None:
        stream = encode(to_document(world), "declared")
        refs = {int(t[4:]) for t in stream.tokens if t.startswith("REF_")}
        assert refs == {d.key for d in stream.decorations}


class TestInvariantView:
    @pytest.mark.slow
    def test_no_potential_ever_appears(self) -> None:
        for _, world in WORLDS[:2]:
            toks = encode(to_document(world), "invariant").tokens
            assert not any(t.startswith("SLOT_") or t.startswith("GAUGE_") for t in toks)
            assert "OP_origin" not in toks

    def test_gauge_equivalent_worlds_give_identical_invariant_tokens(self) -> None:
        def make(gauge_change: bool) -> World:
            w = World(2, domain=Box2D((-3, 3), (-2, 2)) - Disk((-1.2, 0), 0.5))
            w.particle(Q(1.0, "kg"), Q(1.0, "C"))
            B = UniformMagnetic(Q(0.3, "T"))
            if gauge_change:
                B = B.gauge_transform(lambda x, t, p: p["B"] * (x - ir.ORIGIN)[0] * (x - ir.ORIGIN)[1] / 2,
                                      Description(GAUGE, "landau"))
            return w.add(B).add(FluxTube(Q(2.0, "Wb"), Q([-1.2, 0], "m")))

        a = encode(to_document(make(False)), "invariant")
        b = encode(to_document(make(True)), "invariant")
        assert a.tokens == b.tokens
        for da, db in zip(a.decorations, b.decorations):
            assert np.allclose(da.value, db.value, atol=1e-9)
        # ... while the declared views differ: the descriptors are different.
        assert encode(to_document(make(False))).tokens != encode(to_document(make(True))).tokens

    def test_a_parameter_of_the_gauge_does_not_reach_them(self) -> None:
        def make(change: bool) -> World:
            w = World(3)
            w.particle(Q(1.0, "kg"), Q(1.0, "C"))
            B = UniformMagnetic(Q([0, 0, 1.0], "T"))
            return w.add(B.gauge_transform(lambda x, t, p: p["k"] * (x - ir.ORIGIN)[0] ** 2 * t, Description(GAUGE, "odd"),
                                           {"k": Q(0.7, "Wb/(m^2 s)")}) if change else B)

        a, b = (encode(to_document(make(change)), "invariant") for change in (False, True))
        assert a.tokens == b.tokens

    def test_the_flux_tube_pushes_on_nothing_but_its_holonomy_is_there(self) -> None:
        w = World(2, domain=Box2D((-3, 3), (-2, 2)) - Disk((-1.2, 0), 0.5))
        w.particle(Q(1.0, "kg"), Q(1.0, "C"))
        w.add(FluxTube(Q(2.0, "Wb"), Q([-1.2, 0], "m")))
        s = encode(to_document(w), "invariant")
        i = s.tokens.index("FORCE")
        assert s.tokens[i + 1 : i + 5] == ["OP_vec", "ARITY_2", "INT_0", "INT_0"]
        hol = [d for d in s.decorations if d.role == "holonomy"]
        assert len(hol) == 1 and abs(abs(hol[0].value[0]) - 2.0) < 1e-9

    def test_symmetries_and_conserved_quantities_are_listed(self) -> None:
        w = World(3)
        w.particle(Q(1.0, "kg"))
        w.add(NewtonianGravity(Q(1.0, "m^3/s^2"), Q([0, 0, 0], "m")))
        toks = encode(to_document(w), "invariant").tokens
        assert toks.count("GEN_rotation") == 3 and toks.count("GEN_time_translation") == 1
        assert "CONS_energy" in toks and toks.count("CONS_angular_momentum") == 3


class TestDecorations:
    def test_scale_split_and_packing(self) -> None:
        w = World(3)
        w.particle(Q(9.109e-31, "kg"), Q(-1.602e-19, "C"))
        w.add(UniformMagnetic(Q([0, 0, 1e-4], "T")))
        s = encode(to_document(w), "declared")
        mass = s.decorations[0]
        assert mass.log10_scale == -31 and 1 <= abs(mass.mantissa[0]) < 10
        arrays = pack(s.decorations)
        assert arrays["mantissa"].shape[0] == len(s.decorations)
        assert np.all(np.abs(arrays["mantissa"][arrays["mask"]]) < 10)

    def test_trajectories_become_state_decorations(self) -> None:
        w = World(2)
        w.particle(Q(1.0, "kg"))
        w.add(HarmonicTrap(Q(1.0, "kg/s^2"), Q([0, 0], "m")))
        traj = Problem(w.theory(), [1, 0], [0, 1]).solve(1.0, steps=10)
        decs = trajectory_decorations(traj, start_key=100)
        assert len(decs) == 11 and decs[0].role == "state" and decs[0].value.size == 5


class TestFieldsOfTheSameKind:
    """Two fields with the same name must both keep their force, everywhere."""

    def world(self):
        from phi.core.units import Q
        from phi.particle import UniformGravity, World

        w = World(3)
        w.particle(Q(2.0, "kg"))
        return w.add(UniformGravity(Q([0, 0, -4.0], "m/s^2"))).add(UniformGravity(Q([0, 0, -5.0], "m/s^2")))

    def test_every_force_is_kept(self) -> None:
        import sympy as sp

        th = self.world().theory()
        assert len(th.forces) == 2
        total = sum(th.forces.values(), sp.zeros(3, 1))
        assert sp.simplify(total - th.mass * th.acceleration) == sp.zeros(3, 1)

    def test_documents_and_invariant_tokens(self) -> None:
        from phi.ir.document import to_document, verify
        from phi.tokens import encode

        doc = to_document(self.world(), derive=True)
        assert len(doc["derived"]["forces"]["by_field"]) == 2
        assert all(verify(doc).values())
        assert encode(doc, "invariant").tokens.count("FORCE") == 2

    def test_systems_report_both(self) -> None:
        from phi.core.units import Q
        from phi.system import System

        s = System(3)
        s.particle(Q(2.0, "kg"))
        for f in self.world().fields:
            s.add(f)
        assert {"uniform gravity", "uniform gravity (2)"} <= set(s.theory().check_units())

