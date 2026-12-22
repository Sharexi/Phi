"""The flexibility test (docs/design/language.md §2, §8 step 3).

New physics must enter as definitions, written as data in the language, and
must never require a kernel change.
"""

from __future__ import annotations

import pytest
import sympy as sp

from phi import ir
from phi.core.units import LENGTH, MASS, TIME, Q
from phi.ir import expr as E
from phi.ir.definitions import COUPLINGS, INTERACTIONS, Definition, ParamSpec
from phi.ir.document import dumps, from_document, loads, to_document, verify
from phi.particle import World, symmetries
from phi.particle.fields import FIELD_SLOTS, Field
from phi.particle.library import LIBRARY, instantiate

KERNEL_OPS = {"num", "sym", "pi", "origin", "add", "sub", "mul", "pow", "sin", "cos", "exp", "log",
              "abs", "dot", "cross", "perp", "norm", "comp", "vec", "ddt", "grad"}

SAMPLE_ARGS = {
    "g": Q([0, 0, -9.81], "m/s^2"), "GM": Q(1.0, "m^3/s^2"), "c": Q([0, 0, 0], "m"), "k": Q(1.0, "kg/s^2"),
    "x0": Q([1, 0, 0], "m"), "E": Q([1, 0, 0], "V/m"), "Phi": Q(1.0, "Wb"), "gamma": Q(0.1, "kg/s"),
    "u": Q([0.5, 0, 0], "m/s"),
}


def ops(node: E.Node) -> set[str]:
    out = {node.op}
    for a in node.args:
        out |= ops(a)
    return out


def args_for(d: Definition) -> dict:
    args = {}
    for p in d.params:
        if p.name == "B":
            args["B"] = Q(0.5, "T") if p.kind == "scalar" else Q([0, 0, 0.5], "T")
        elif p.name == "x0" and d.name.endswith("2D"):
            args["x0"] = Q([1, 0], "m")
        else:
            args[p.name] = SAMPLE_ARGS[p.name]
    return args


FIELD_DEFINITIONS = sorted(n for n, d in LIBRARY.items() if d.coupling in COUPLINGS)


class TestLibraryIsData:
    @pytest.mark.parametrize("name", FIELD_DEFINITIONS)
    def test_every_definition_is_well_typed_with_dimensions(self, name: str) -> None:
        f = instantiate(name, **args_for(LIBRARY[name]))
        f.check_types()

    @pytest.mark.parametrize("name", sorted(LIBRARY))
    def test_definitions_use_only_kernel_operations_and_couplings(self, name: str) -> None:
        d = LIBRARY[name]
        assert d.coupling in COUPLINGS + INTERACTIONS
        for _, node in d.fields:
            assert ops(node) <= KERNEL_OPS

    @pytest.mark.parametrize("name", sorted(LIBRARY))
    def test_definitions_round_trip_as_data(self, name: str) -> None:
        d = LIBRARY[name]
        assert Definition.from_data(loads(dumps(d.to_data()))) == d

    def test_documents_carry_the_definitions_they_use(self) -> None:
        from phi.particle import NewtonianGravity, UniformMagnetic

        w = World(3)
        w.particle(Q(1.0, "kg"), Q(1.0, "C"))
        w.add(NewtonianGravity(Q(1.0, "m^3/s^2"), Q([0, 0, 0], "m"))).add(UniformMagnetic(Q([0, 0, 1], "T")))
        doc = to_document(w)
        assert set(doc["library"]) == {"NewtonianGravity", "UniformMagnetic"}
        assert doc["kernel"]["couplings"] == list(COUPLINGS)

    def test_a_document_field_unfolds_from_its_library_entry(self) -> None:
        from phi.particle import HarmonicTrap

        w = World(2)
        w.particle(Q(1.0, "kg"))
        w.add(HarmonicTrap(Q(2.0, "kg/s^2"), Q([1, 0], "m")))
        doc = loads(dumps(to_document(w)))
        entry = Definition.from_data(doc["library"]["HarmonicTrap"])
        field = doc["declared"]["fields"][0]
        assert {k: E.from_data(v) for k, v in field["fields"].items()} == entry.field_map()


class TestFieldsLiveOnSpace:
    def test_a_field_cannot_depend_on_the_particle(self) -> None:
        with pytest.raises(ir.IRTypeError, match="lives on space"):
            Field("bad", "inline", "potential", {}, {"U": E.num(1) * (ir.Q - ir.ORIGIN).dot(ir.V)})

    def test_couplings_are_the_kernel_list(self) -> None:
        assert set(FIELD_SLOTS) == set(COUPLINGS)
        with pytest.raises(ValueError):
            Field("x", "inline", "telepathic", {}, {})


YUKAWA = Definition(
    "Yukawa",
    "A screened gravitational potential: Φ_g = −GM exp(−|X − c| / λ) / |X − c|.",
    (ParamSpec("GM", "scalar", LENGTH**3 / TIME**2, positive=True), ParamSpec("c", "point", LENGTH),
     ParamSpec("lam", "scalar", LENGTH, positive=True)),
    (("Phi_g", -E.param("GM") * ir.exp(-(ir.X - E.param("c")).norm() / E.param("lam"))
      / (ir.X - E.param("c")).norm()),),
    "gravitational",
    label="Yukawa potential",
)


class TestNewPhysicsNeedsNoKernelChange:
    def _world(self) -> World:
        w = World(3)
        w.particle(Q(1.0, "kg"))
        w.add(instantiate(YUKAWA, GM=Q(2.0, "m^3/s^2"), c=Q([1, 2, 0], "m"), lam=Q(0.5, "m")))
        return w

    def test_a_user_definition_runs_through_every_layer(self) -> None:
        th = self._world().theory()
        th.check_units()
        report = symmetries(th)
        assert {g.describe() for g in report.generators} == {
            "time translation",
            "rotation about axis (1, 0, 0) through (0, 2, 0)",
            "rotation about axis (0, 1, 0) through (1, 0, 0)",
            "rotation about axis (0, 0, 1) through (1, 2, 0)",
        }
        assert {c.name.split(",")[0] for c in report.conserved} == {"energy", "angular momentum"}

    def test_its_force_is_the_screened_one(self) -> None:
        th = self._world().theory()
        F = th.sig.substitute(list(th.forces.values())[0])
        x, y, z = th.sig.q
        r = sp.sqrt((x - 1) ** 2 + (y - 2) ** 2 + z**2)
        expected = -2 * (1 / r**2 + 1 / (sp.Rational(1, 2) * r)) * sp.exp(-2 * r) * sp.Matrix([x - 1, y - 2, z]) / r
        assert sp.simplify(F - expected) == sp.zeros(3, 1)

    @pytest.mark.slow
    def test_it_travels_in_documents_with_its_definition(self) -> None:
        doc = loads(dumps(to_document(self._world(), derive=True, definitions=[YUKAWA])))
        assert "Yukawa" in doc["library"]
        assert Definition.from_data(doc["library"]["Yukawa"]) == YUKAWA
        assert all(verify(doc).values())
        again = from_document(doc)
        assert again.fields[0].definition == "Yukawa"

    def test_a_wrongly_typed_definition_is_caught(self) -> None:
        bad = Definition("Bad", "Φ_g with the wrong dimension.", (ParamSpec("GM", "scalar", LENGTH**3 / TIME**2),),
                         (("Phi_g", E.param("GM")),), "gravitational")
        f = instantiate(bad, GM=Q(1.0, "m^3/s^2"))
        with pytest.raises(E.DimensionError):
            f.check_types()
