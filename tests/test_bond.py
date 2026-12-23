"""The law of a bond: F = g(|Δr|) Δr, one spelling for one law, and no components."""

from __future__ import annotations

import pytest
import sympy as sp

from phi.core.units import Q
from phi.ir import ORIGIN
from phi.ir import expr as E
from phi.system import LennardJones, MutualGravity, PairPotential, System
from phi.system.bond import central_law
from phi.system.document import to_document
from phi.system.interactions import DISTANCE as r
from phi.tokens import encode

exp, cos, sin, sqrt = sp.exp, sp.cos, sp.sin, sp.sqrt
EQUAL = {
    "partial fractions": (1 / (r * (r + 1)), 1 / r - 1 / (r + 1)),
    "double angle": (cos(2 * r), 2 * cos(r) ** 2 - 1),
    "product of waves": (sin(r) * cos(r), sin(2 * r) / 2),
    "Morse": ((1 - exp(1 - r)) ** 2, 1 - 2 * exp(1 - r) + exp(2 - 2 * r)),
    "Fermi": (1 / (1 + exp(r)), exp(-r) / (1 + exp(-r))),
    "hyperbolic": (sp.tanh(r), 1 - 2 / (exp(2 * r) + 1)),
    "Lennard-Jones": (4 * (r**-12 - r**-6), 4 * (r**-6 - 1) / r**6),
    "two springs": ((r - 1) ** 2 / 2 + 3 * (r - 2) ** 2 / 2, 2 * (r - sp.Rational(7, 4)) ** 2),
    "softened gravity": (-1 / sqrt(r**2 + 1), -sqrt(4 * r**2 + 4) / (2 * r**2 + 2)),
}


@pytest.mark.parametrize("name", EQUAL)
def test_equal_laws_are_spelled_equally(name) -> None:
    a, b = (central_law(u) for u in EQUAL[name])
    assert a.canonical and b.canonical and a.key == b.key


def test_different_laws_are_not() -> None:
    keys = [central_law(a).key for a, _ in EQUAL.values()]
    assert len(set(keys)) == len(keys)


def test_a_law_with_parts_and_a_jump() -> None:
    law = central_law((r - 2) / sp.Abs(r - 2) + 1 / r)
    assert [(p.start, p.jump) for p in law.pieces] == [(0, 0), (2, 2)]
    kink = central_law((r - 2 + sp.Abs(r - 2)) ** 2)
    assert [p.start for p in kink.pieces] == [0, 2] and kink.pieces[0].force == E.num(0)


def test_what_has_no_normal_form_says_so() -> None:
    assert not central_law(sqrt(r + 1) + sqrt(r + 2)).canonical


def pair(term, dim=2):
    s = System(dim)
    for _ in range(2):
        s.particle(Q(1.0, "kg"))
    return s.add(term)


def bond_tokens(system):
    t = encode(to_document(system), "invariant").tokens
    return t[t.index("PAIR_LAW"): t.index("END_PAIR_LAW")]


def test_tokens_hold_the_vector_and_no_component() -> None:
    for system in (pair(MutualGravity(Q(1.0, "m^3/(kg s^2)")), 3), pair(LennardJones(Q(1.0, "J"), Q(1.0, "m")))):
        tokens = bond_tokens(system)
        assert "SYM_dr" in tokens
        assert not any(t.startswith(("COORD_", "CHART_")) or t in ("SYM_x", "SYM_y", "NOT_CANONICAL") for t in tokens)


def test_the_law_is_the_same_in_every_dimension() -> None:
    spring = PairPotential(lambda x, y, p: p["k"] * (x - y).dot(x - y), {"k": Q(1.0, "N/m")})
    assert bond_tokens(pair(spring, 2)) == bond_tokens(pair(spring, 3))


def test_a_preferred_direction_is_a_vector_of_its_own() -> None:
    U = PairPotential(lambda x, y, p: p["k"] * (x - y)[0] ** 2, {"k": Q(1.0, "N/m")})
    tokens = bond_tokens(pair(U))
    assert "SYM_dr" in tokens and "OP_vec" in tokens


def test_a_bond_that_depends_on_the_place_names_the_places() -> None:
    U = PairPotential(lambda x, y, p: p["k"] * (x - ORIGIN).dot(y - ORIGIN), {"k": Q(1.0, "N/m")})
    tokens = bond_tokens(pair(U))
    assert "SYM_dr" not in tokens and "SYM_y" in tokens


@pytest.mark.parametrize("one, other", [
    (sp.exp(1 / (r * (r + 1))), sp.exp(1 / r - 1 / (r + 1))),
    (sp.exp(-sp.sqrt(4 * r**2 + 4)), sp.exp(-2 * sp.sqrt(r**2 + 1))),
    (sp.exp(-(r**2 - 1) / (r - 1)), sp.exp(-r - 1)),
])
def test_arguments_are_put_in_normal_form_too(one, other) -> None:
    a, b = central_law(one), central_law(other)
    assert a.canonical and b.canonical and a.key == b.key


def test_jumps_are_exact() -> None:
    side = (1 + (r - 1) / sp.Abs(r - 1)) / 2
    assert central_law(side).key != central_law((1 + sp.Rational(1, 10**20)) * side).key
    far = (r - 100) / sp.Abs(r - 100)
    assert central_law(sp.exp(-r) * (1 - far) / 2).pieces[-1].jump == -sp.exp(-100)
