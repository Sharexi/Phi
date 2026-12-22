"""Tests for the interaction graph: one world, one normal form, however it is written or numbered."""

from __future__ import annotations

import itertools
import json

import numpy as np
import pytest

from phi.core.refusal import Refusal
from phi.core.units import Q
from phi.ir.document import verify
from phi.particle import Problem, UniformGravity, symmetries
from phi.system import Coulomb, MutualGravity, PairPotential, Spring, System, split_centre_of_mass
from phi.system.document import from_document, to_document
from phi.tokens import decode, encode, pack

HEXAGON = [(i, (i + 1) % 6) for i in range(6)]
TRIANGLES = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)]


def spring(k=1.0, L=1.0):
    return Spring(Q(k, "N/m"), Q(L, "m"))


def masses(*ms, terms=(), charges=None) -> System:
    s = System(2)
    for i, m in enumerate(ms):
        s.particle(Q(float(m), "kg"), Q(float(charges[i]), "C") if charges else None)
    for t in terms:
        s.add(t)
    return s


def view(system):
    stream = encode(to_document(system), "invariant")
    return stream.tokens, [tuple(d.value.tolist()) for d in stream.decorations if d.role != "generator"]


def renumber(ms, edges, p, terms=lambda e: [spring().between(*e)]):
    out = [0.0] * len(ms)
    for i, m in enumerate(ms):
        out[p[i]] = m
    return masses(*out, terms=terms([(p[i], p[j]) for i, j in edges]))


class TestEdges:
    def test_only_the_chosen_pairs_interact(self) -> None:
        th = masses(1, 1, 1, terms=[spring().between((0, 1))]).theory()
        a = th.acceleration_function(0.0, np.array([0, 0, 3.0, 0, 9.0, 0]), np.zeros(6))
        assert np.allclose(a, [2, 0, -2, 0, 0, 0])

    def test_bad_edges_are_refused(self) -> None:
        kinds = []
        for bad in ([(0, 0)], [(0, 1), (1, 0)]):
            with pytest.raises(Refusal) as e:
                spring().between(*bad)
            kinds.append(e.value.findings[0].kind)
        assert kinds == ["malformed", "undetermined"]
        with pytest.raises(Refusal):
            masses(1, 1, terms=[spring().between((0, 2))]).theory()

    def test_charges_are_needed_only_where_the_interaction_acts(self) -> None:
        s = System(3)
        s.particle(Q(1.0, "kg"), Q(1.0, "C"))
        s.particle(Q(1.0, "kg"), Q(1.0, "C"))
        s.particle(Q(1.0, "kg"))
        s.add(Coulomb(Q(1.0, "A^2 s^4/(kg m^3)")).between((0, 1)))
        s.theory()


class TestKindsAndRoles:
    def test_a_chain_has_one_kind_and_two_roles(self) -> None:
        s = masses(1, 1, 1, terms=[spring().between((0, 1), (1, 2))])
        assert s.species() == [(0, 1, 2)]
        assert s.roles() == [(0, 2), (1,)]
        assert s.theory().permutation_symmetric()

    def test_free_dimers_can_be_exchanged(self) -> None:
        s = masses(1, 2, 1, 2, terms=[spring().between((0, 1), (2, 3))])
        assert s.roles() == [(0, 2), (1, 3)]
        assert s.theory().permutation_symmetric()

    def test_hexagon_and_two_triangles(self) -> None:
        a, b = (masses(*[1] * 6, terms=[spring().between(*e)]) for e in (HEXAGON, TRIANGLES))
        assert a.roles() == b.roles() == [(0, 1, 2, 3, 4, 5)]
        assert a.graph().canonical[0] != b.graph().canonical[0]

    def test_too_much_symmetry_is_refused_and_ordinary_symmetry_is_not(self, monkeypatch) -> None:
        import phi.system.graph as graph

        masses(*[1] * 12, terms=[spring()]).graph().canonical  # noqa: B018 - a complete graph is easy
        monkeypatch.setattr(graph, "MAX_ORDERINGS", 3)
        with pytest.raises(Refusal) as e:
            masses(*[1] * 6, terms=[spring().between(*HEXAGON)]).graph().canonical  # noqa: B018
        assert e.value.findings[0].kind == "unsupported"


class TestOneWorldOneForm:
    def same(self, *systems) -> None:
        views = [view(s) for s in systems]
        assert all(v == views[0] for v in views[1:])

    def test_every_numbering(self) -> None:
        ms, edges = [1, 1, 2, 1], [(0, 1), (1, 2), (2, 3)]
        self.same(*(renumber(ms, edges, p) for p in list(itertools.permutations(range(4)))[::5]))

    def test_all_pairs_or_edge_by_edge(self) -> None:
        self.same(masses(1, 1, 2, terms=[spring()]), masses(1, 1, 2, terms=[spring().between((0, 1), (0, 2), (1, 2))]),
                  masses(1, 1, 2, terms=[spring().between((0, 1)), spring().between((0, 2), (1, 2))]))

    def test_bonds_add_up(self) -> None:
        self.same(masses(1, 1, terms=[spring(2.0)]), masses(1, 1, terms=[spring(), spring()]))
        self.same(masses(1, 1, terms=[spring(4.0, 1.75)]), masses(1, 1, terms=[spring(1.0, 1.0), spring(3.0, 2.0)]))

    def test_a_split_bond_does_not_hide_a_symmetry(self) -> None:
        split = masses(1, 1, 1, terms=[spring(2.0).between((0, 1)), spring().between((1, 2)), spring().between((1, 2))])
        assert split.roles() == [(0, 2), (1,)]
        self.same(split, masses(1, 1, 1, terms=[spring(2.0).between((0, 1), (1, 2))]))

    def test_bonds_that_carry_nothing_are_not_there(self) -> None:
        self.same(masses(1, 1), masses(1, 1, terms=[spring(0.0)]), masses(1, 1, terms=[spring().between()]),
                  masses(1, 1, terms=[spring(1.0), spring(-1.0)]))
        coulomb = Coulomb(Q(1.0, "A^2 s^4/(kg m^2)"), r0=Q(1.0, "m"))
        self.same(masses(1, 1, 1, charges=[1, 1, 0], terms=[coulomb]),
                  masses(1, 1, 1, charges=[1, 1, 0], terms=[coulomb.between((0, 1))]))

    def test_different_worlds_stay_different(self) -> None:
        views = [view(s) for s in (
            masses(1, 1, 1), masses(1, 1, 1, terms=[spring()]), masses(1, 1, 1, terms=[spring().between((0, 1), (1, 2))]),
            masses(1, 1, 1, terms=[spring().between((0, 1))]), masses(1, 1, 1, terms=[spring(2.0)]),
        )]
        assert all(a != b for a, b in itertools.combinations(views, 2))


class TestDerived:
    def test_the_total_can_obey_a_law_its_parts_do_not(self) -> None:
        along = [PairPotential(lambda x, y, p, k=k: p["k"] * (x - y)[k] ** 2, {"k": Q(1.0, "N/m")}, name=f"axis {k}")
                 for k in (0, 1)]
        th = masses(1, 1, terms=along).theory()
        assert not any(law["strong"] for law in th.third_law().values())
        assert th.total_third_law() == {"weak": True, "strong": True}

    def test_a_molecule_falls_and_vibrates(self) -> None:
        s = masses(1, 1, 1, terms=[spring().between((0, 1), (1, 2)), UniformGravity(Q([0, -9.81], "m/s^2"))])
        th = s.theory()
        split = split_centre_of_mass(th)
        assert split.centre.closed and split.internal.closed
        assert all(symmetries(th).poisson)
        traj = Problem(th, [[0, 0], [1.2, 0], [2.4, 0]], np.zeros((3, 2))).solve(5)
        assert np.ptp(traj.evaluate(th.energy_function)) < 1e-5

    @pytest.mark.slow
    def test_documents_and_declared_tokens(self) -> None:
        s = masses(1, 1, 2, terms=[spring().between((0, 1), (1, 2)), MutualGravity(Q(1.0, "m^2/(kg s^2)"), Q(1.0, "m"))])
        doc = json.loads(json.dumps(to_document(s, derive=True)))
        assert all(verify(doc).values())
        for back in (from_document(doc), from_document(decode(encode(doc)))):
            assert [x.edges for x in back.interactions] == [frozenset({(0, 1), (1, 2)}), None]
            assert view(back) == view(s)
        doc["derived"]["roles"] = [[0, 1, 2]]
        assert [k for k, ok in verify(doc).items() if not ok] == ["roles"]

    def test_the_invariant_view_is_well_formed(self) -> None:
        stream = encode(to_document(masses(*[1] * 6, terms=[spring().between(*HEXAGON)])), "invariant")
        stream.ids()
        pack(stream.decorations)
        assert stream.tokens.count("EDGE") == 6 and stream.tokens.count("PAIR_LAW") == 1
