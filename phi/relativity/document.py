"""IR documents for a charge in spacetime.

Declared: the dimension of space, c, the particle and the fields (written in
X and T as everywhere). Derived, with provenance: the 2-form F and its
invariants, the equation of motion, the part of the Poincaré algebra that is a
symmetry with its charges, and the proof of the Newtonian limit. The potential
A is a descriptor and appears only through the declared fields.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import sympy as sp

from phi.ir import expr as E
from phi.ir.checks import close, same_expression
from phi.ir.document import (
    IR_VERSION, description_from_data, description_to_data, field_from_data, field_to_data, quantity_from_data, quantity_to_data,
)
from phi.particle.library import LIBRARY
from phi.relativity.limit import newtonian_limit
from phi.relativity.symmetry import relativistic_symmetries
from phi.relativity.world import RelativisticTheory, RelativisticWorld

CONSTRUCTION = "relativistic_particle"


def to_document(world: RelativisticWorld, derive: bool = False, layer: str = "classical") -> dict[str, Any]:
    """Serialize a `RelativisticWorld` as an IR document."""
    used = sorted({f.definition for f in world.fields if f.definition in LIBRARY})
    doc: dict[str, Any] = {
        "phi_ir": IR_VERSION,
        "construction": CONSTRUCTION,
        "layer": layer,
        "declared": {
            "signature": {"dim": world.dim, "c": quantity_to_data(world.spacetime.c), "frame": description_to_data(world.frame),
                          "metric": "flat, signature (-, +, ..., +)", "domain": None},
            "particle": {"mass": quantity_to_data(world._particle.mass), "charge": quantity_to_data(world._particle.charge)},
            "fields": [field_to_data(f) for f in world.fields],
        },
        "library": {n: LIBRARY[n].to_data() for n in used},
    }
    if derive:
        doc["derived"] = derive_blocks(world.theory())
    return doc


def from_document(doc: dict[str, Any]) -> RelativisticWorld:
    """Rebuild the world. Derived blocks are not trusted: re-derive them."""
    if doc.get("construction") != CONSTRUCTION:
        raise ValueError(f"Expected a {CONSTRUCTION} document.")
    dec = doc["declared"]
    sig = dec["signature"]
    world = RelativisticWorld(sig["dim"], quantity_from_data(sig["c"]), description_from_data(sig["frame"]))
    world.particle(quantity_from_data(dec["particle"]["mass"]), quantity_from_data(dec["particle"]["charge"]))
    for f in dec["fields"]:
        world.add(field_from_data(f))
    return world


def _data(expr: Any) -> dict[str, Any]:
    return E.to_data(E.from_sympy(expr))


def derive_blocks(th: RelativisticTheory) -> dict[str, Any]:
    units = th.check_units()  # raises if inconsistent
    report, limit = relativistic_symmetries(th), newtonian_limit(th.world)
    n = th.sig.dim + 1
    return {
        "field": {
            "F": {f"{i}{j}": _data(th.F[i, j]) for i in range(n) for j in range(i + 1, n)},
            "invariants": {k: _data(v) for k, v in th.field_invariants.items()},
            "provenance": {"method": "exterior_derivative", "from": ["fields"], "gauge_invariant": True},
        },
        "equation_of_motion": {
            "four_acceleration": [_data(a) for a in th.acceleration], "parameter": "proper_time",
            "provenance": {"method": "flow_of_the_mass_shell_constraint", "from": ["field"], "verified": {"units": True}},
        },
        "symmetries": {
            "generators": [{"name": g.describe(), "tau": g.tau, "omega": list(g.omega), "u": list(g.u), "c": list(g.c)}
                           for g in report.generators],
            "provenance": {"method": "poincare_subalgebra_preserving_the_field", "from": ["field"]},
        },
        "conserved": [{"name": q.name, "expression": _data(q.expression),
                       "provenance": {"method": "noether_with_field_two_form", "from": ["field", "symmetries"]}}
                      for q in report.conserved],
        "newtonian_limit": {"equation_of_motion": limit.equation_of_motion, "lagrangian": limit.lagrangian,
                            "provenance": {"method": "one_over_c_squared_to_zero", "from": ["equation_of_motion"]}},
        "units": units,
    }


def verify(doc: dict[str, Any]) -> dict[str, bool]:
    """Rebuild the world, derive everything again and compare every derived block by content."""
    th = from_document(doc).theory()
    old, new = doc["derived"], derive_blocks(th)
    sig = SimpleNamespace(dims=th.dims, dim=th.sig.dim, q=th.sig.q, t=th.sig.t)

    def same(a: Any, b: Any) -> bool:
        return same_expression(a, b, sig)

    def generators(a: Any, b: Any) -> bool:
        keys = ("tau", "omega", "u", "c")
        return len(a["generators"]) == len(b["generators"]) and all(
            x["name"] == y["name"] and all(close(x[k], y[k]) for k in keys) for x, y in zip(a["generators"], b["generators"]))

    checks = {
        "field": lambda a, b: all(set(a[k]) == set(b[k]) and all(same(a[k][i], b[k][i]) for i in b[k]) for k in ("F", "invariants")),
        "equation_of_motion": lambda a, b: a["parameter"] == b["parameter"] and len(a["four_acceleration"]) == len(b["four_acceleration"])
        and all(same(x, y) for x, y in zip(a["four_acceleration"], b["four_acceleration"])),
        "symmetries": generators,
        "conserved": lambda a, b: len(a) == len(b) and all(x["name"] == y["name"] and same(x["expression"], y["expression"]) for x, y in zip(a, b)),
        "newtonian_limit": lambda a, b: all(a[k] is b[k] for k in ("equation_of_motion", "lagrangian")),
        "units": lambda a, b: a == b,
    }
    out = {}
    for block in [*new, *(k for k in old if k not in new)]:
        try:
            out[block] = block in checks and bool(checks[block](old[block], new[block]))
        except (KeyError, TypeError, ValueError, AttributeError, IndexError, sp.SympifyError):
            out[block] = False  # missing or malformed content cannot be verified
    return out
