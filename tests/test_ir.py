"""Tests for Phi's IR: typed expressions and IR documents."""

from __future__ import annotations

import json

import numpy as np
import pytest
import sympy as sp

from phi import ir
from phi.core.description import Description
from phi.core.units import ACCELERATION, ENERGY, LENGTH, DimensionError, Q
from phi.geometry import Box2D, Disk
from phi.ir import expr as E
from phi.ir.document import dumps, from_document, loads, to_document, verify
from phi.particle import (
    GAUGE,
    ExternalPotential,
    FluxTube,
    HarmonicTrap,
    Medium,
    NewtonianGravity,
    UniformElectric,
    UniformGravity,
    UniformMagnetic,
    World,
)


class TestTypes:
    types = {**E.BASE_TYPES, "g": E.Type("vector", ACCELERATION), "c": E.Type("point", LENGTH)}

    def test_points_and_vectors(self) -> None:
        assert E.infer(ir.Q - ir.Q, self.types).kind == "vector"
        assert E.infer(ir.Q - E.param("c"), self.types).kind == "vector"
        assert E.infer(ir.Q + ir.V * ir.T, self.types).kind == "point"
        for bad in (lambda: ir.Q + ir.Q, lambda: ir.Q.dot(ir.Q), lambda: ir.MASS * ir.Q):
            with pytest.raises(ir.IRTypeError):
                E.infer(bad(), self.types)

    def test_dimensions(self) -> None:
        L = ir.MASS * E.param("g").dot(ir.Q - ir.ORIGIN)
        assert E.infer(L, self.types).dimension == ENERGY
        with pytest.raises(DimensionError):
            E.infer(ir.MASS + ir.T, self.types)
        with pytest.raises(DimensionError):
            E.infer(ir.sin(ir.T), self.types)

    def test_description_dependence(self) -> None:
        assert E.description_dependence(ir.Q - ir.ORIGIN) == {"origin"}
        assert E.description_dependence(ir.Q[0] * ir.Q[1]) == {"chart"}
        assert E.description_dependence((ir.Q - E.param("c")).norm()) == set()


class TestSerialization:
    def test_node_round_trip(self) -> None:
        n = ir.MASS * E.param("GM") / (ir.Q - E.param("c")).norm() + ir.sin(ir.T * E.num(0.5))
        assert E.loads(E.dumps(n)) == n

    def test_sympy_round_trip(self) -> None:
        x, y = sp.symbols("x y")
        expr = sp.Rational(3, 7) * x**2 * sp.sin(y) / sp.sqrt(x**2 + y**2) - sp.pi
        assert sp.simplify(E.to_sympy(E.from_sympy(expr), {"x": x, "y": y}, 2, sp.Matrix([x, y]), sp.Symbol("t")) - expr) == 0

    def test_exact_numbers(self) -> None:
        assert E.num(0.1).attr("value") == "1/10"


def worlds():
    out = []
    w = World(3)
    w.particle(Q(2.0, "kg"), Q(1.5, "C"))
    w.add(UniformGravity(Q([0, 0, -9.81], "m/s^2"))).add(UniformMagnetic(Q([0, 0, 0.5], "T")))
    w.add(UniformElectric(Q([1, 0, 0], "V/m"))).add(NewtonianGravity(Q(3.0, "m^3/s^2"), Q([1, 0, 0], "m")))
    w.add(Medium(Q(0.2, "kg/s"), Q([0.1, 0, 0], "m/s")))
    out.append(("3D, many fields", w))

    w = World(2, domain=Box2D((-3, 3), (-2, 2)) - Disk((-1.2, 0), 0.5))
    w.particle(Q(1.0, "kg"), Q(1.0, "C"))
    tube = FluxTube(Q(2.0, "Wb"), Q([-1.2, 0], "m"))
    w.add(tube.gauge_transform(lambda q, t, p: p["Phi"] * ir.sin(q[0] / p["L"]), Description(GAUGE, "other"),
                               {"L": Q(1.0, "m")}))
    w.add(UniformMagnetic(Q(0.3, "T"))).add(HarmonicTrap(Q(1.0, "kg/s^2"), Q([0, 1], "m")))
    out.append(("2D domain, gauge-transformed flux tube", w))

    w = World(1)
    w.particle(Q(1.0, "kg"))
    w.add(ExternalPotential(lambda q, t, p: p["k"] * (q - ir.ORIGIN)[0] ** 4, {"k": Q(1.0, "kg/(m^2*s^2)")}, "quartic"))
    out.append(("1D quartic", w))
    return out


@pytest.mark.slow
@pytest.mark.parametrize("label, world", worlds(), ids=[w[0] for w in worlds()])
class TestDocuments:
    def test_round_trip_preserves_the_dynamics(self, label, world) -> None:
        doc = loads(dumps(to_document(world)))
        again = from_document(doc)
        a, b = world.theory(), again.theory()
        assert sp.simplify(a.lagrangian - b.lagrangian) == 0
        assert sp.simplify(a.acceleration - b.acceleration).is_zero_matrix

    def test_serialization_is_stable(self, label, world) -> None:
        doc = to_document(world)
        assert dumps(to_document(from_document(doc))) == dumps(doc)

    def test_derived_blocks_verify(self, label, world) -> None:
        doc = loads(dumps(to_document(world, derive=True)))
        assert all(verify(doc).values())

    def test_it_is_plain_json(self, label, world) -> None:
        json.loads(dumps(to_document(world, derive=True)))


class TestProvenanceAndDependence:
    @pytest.mark.slow
    def test_declared_and_derived_are_separate(self) -> None:
        doc = to_document(worlds()[0][1], derive=True)
        assert set(doc) >= {"declared", "derived", "layer"}
        assert doc["layer"] == "classical"
        for block in ("equation_of_motion", "forces", "symmetries"):
            assert "provenance" in doc["derived"][block]

    def test_description_dependence_is_recorded(self) -> None:
        fields = {f["definition"]: f for f in to_document(worlds()[0][1])["declared"]["fields"]}
        assert fields["UniformGravity"]["description_dependence"] == ["origin"]
        assert fields["NewtonianGravity"]["description_dependence"] == []
        assert "gauge" in fields["UniformMagnetic"]["description_dependence"]

    def test_holonomies_travel_with_the_document(self) -> None:
        doc = loads(dumps(to_document(worlds()[1][1], derive=True)))
        hol = doc["derived"]["gauge_invariant_content"]["holonomies_Wb"]
        assert len(hol) == 1
        assert verify(doc)["holonomies"]

    @pytest.mark.slow
    def test_tampered_derived_blocks_fail_verification(self) -> None:
        doc = to_document(worlds()[0][1], derive=True)
        doc["derived"]["symmetries"]["generators"].append({"name": "boost along (1, 0, 0)"})
        assert not verify(doc)["symmetries"]


def _swap_energy(d) -> None:
    d["conserved"][0]["expression"] = d["conserved"][1]["expression"]


def _swap_force(d) -> None:
    names = list(d["forces"]["by_field"])
    d["forces"]["by_field"][names[0]] = d["forces"]["by_field"][names[1]]


def _turn_generator(d) -> None:
    d["symmetries"]["generators"][0]["tau"] *= 2


@pytest.fixture(scope="module")
def text() -> str:
    w = World(3)
    w.particle(Q(2.0, "kg"), Q(2.0, "C"))  # equal numbers on purpose: m and q must still be told apart
    w.add(UniformGravity(Q([0, 0, -9.81], "m/s^2"))).add(UniformMagnetic(Q([0, 0, 0.5], "T")))
    return dumps(to_document(w, derive=True))


class TestVerifyChecksContent:
    """Each derived block is compared by what it says, not only by its name."""

    def test_untouched_document_passes(self, text) -> None:
        verdict = verify(loads(text))
        assert set(verdict) == {"equation_of_motion", "forces", "symmetries", "conserved", "units"}
        assert all(verdict.values())

    @pytest.mark.parametrize("block, tamper", [
        ("conserved", _swap_energy),
        ("forces", _swap_force),
        ("symmetries", _turn_generator),
        ("units", lambda d: d["units"].update(lagrangian_terms={})),
        ("forces", lambda d: d.pop("forces")),
        ("invented", lambda d: d.update(invented={"claim": 1})),
        ("equation_of_motion", lambda d: d.update(equation_of_motion="nonsense")),
    ])
    def test_tampering_fails_that_block_only(self, text, block, tamper) -> None:
        doc = loads(text)
        tamper(doc["derived"])
        assert [k for k, ok in verify(doc).items() if not ok] == [block]

    def test_symbols_with_equal_values_are_told_apart(self, text) -> None:
        doc = loads(text)
        force = json.dumps(doc["derived"]["forces"]["by_field"])
        assert '"m"' in force and '"q"' in force
        doc["derived"]["forces"]["by_field"] = json.loads(force.replace('"m"', '"q"'))
        assert not verify(doc)["forces"]

    def test_small_holonomies_are_compared_relatively(self) -> None:
        from phi.ir.checks import close

        assert close([2.0e-15], [2.0e-15]) and not close([2.0e-15], [1.0e-15])
