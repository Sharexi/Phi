"""IR documents: a whole point-particle world as data.

A document records what was **declared** (signature, particle, fields with
their kernel couplings), the **library** of definitions those fields
instantiate (so every name can be unfolded), and, optionally, what was
**derived** (equation of motion,
forces, symmetries, conserved quantities, gauge-invariant content), each with
its provenance: how it was obtained and whether it was verified.

    doc = to_document(world, derive=True)
    text = dumps(doc)                 # JSON
    world2 = from_document(loads(text))
    verify(loads(text))               # re-derive and compare

Declared content is the input a model would be given; derived content is what
it would be asked to produce (`docs/design/language.md` §6.1).
"""

from __future__ import annotations

import json
from fractions import Fraction
from typing import Any

import numpy as np
import sympy as sp

from phi.core.description import Description, DescriptionKind
from phi.core.units import Dimension, Quantity
from phi.geometry import Box2D, Difference, Disk, Domain, Intersection, Interval, Union
from phi.ir import expr as E
from phi.ir.checks import compare_derived, same_expression
from phi.ir.definitions import COUPLINGS
from phi.particle.library import LIBRARY

IR_VERSION = "0.2"
CONSTRUCTION = "point_particle"


# ----------------------------------------------------------------------
# Small pieces
# ----------------------------------------------------------------------


def quantity_to_data(q: Quantity | None) -> dict[str, Any] | None:
    if q is None:
        return None
    return {"value": q.value.tolist(), "dimension": [str(e) for e in q.dimension.exponents]}


def quantity_from_data(d: dict[str, Any] | None) -> Quantity | None:
    if d is None:
        return None
    return Quantity(np.asarray(d["value"], dtype=float), Dimension(tuple(Fraction(e) for e in d["dimension"])))


def description_to_data(d: Description | None) -> dict[str, str] | None:
    return None if d is None else {"kind": d.kind.name, "name": d.name}


def description_from_data(d: dict[str, str] | None) -> Description | None:
    return None if d is None else Description(DescriptionKind(d["kind"]), d["name"])


def domain_to_data(domain: Domain | None) -> dict[str, Any] | None:
    return None if domain is None else domain.to_ir_dict()


def domain_from_data(d: dict[str, Any] | None) -> Domain | None:
    """Rebuild a domain from its IR dictionary."""
    if d is None:
        return None
    kind = d["type"]
    if kind == "Interval":
        return Interval(d["a"], d["b"])
    if kind == "Box2D":
        return Box2D(tuple(d["x_range"]), tuple(d["y_range"]))
    if kind == "Disk":
        return Disk(tuple(d["center"]), d["radius"])
    combine = {"Difference": Difference, "Union": Union, "Intersection": Intersection}
    if kind in combine:
        return combine[kind](domain_from_data(d["left"]), domain_from_data(d["right"]))
    raise ValueError(f"Unknown domain type {kind!r}.")


def _node(n: E.Node | None) -> dict[str, Any] | None:
    return None if n is None else E.to_data(n)


def _unnode(d: dict[str, Any] | None) -> E.Node | None:
    return None if d is None else E.from_data(d)


# ----------------------------------------------------------------------
# Fields
# ----------------------------------------------------------------------


def field_to_data(f: Any) -> dict[str, Any]:
    dependence: set[str] = set()
    for node in f.fields.values():
        dependence |= E.description_dependence(node)
    if f.gauge is not None:
        dependence.add("gauge")
    return {
        "name": f.name,
        "definition": f.definition,
        "coupling": f.coupling,
        "params": {k: quantity_to_data(v) for k, v in f.params.items()},
        "points": sorted(f.points),
        "positive": sorted(f.positive),
        "fields": {k: E.to_data(v) for k, v in f.fields.items()},
        "gauge": description_to_data(f.gauge),
        "description_dependence": sorted(dependence),
    }


def field_from_data(d: dict[str, Any]) -> Any:
    from phi.particle.fields import Field

    return Field(
        name=d["name"],
        definition=d["definition"],
        coupling=d["coupling"],
        params={k: quantity_from_data(v) for k, v in d["params"].items()},
        fields={k: E.from_data(v) for k, v in d.get("fields", {}).items()},
        points=frozenset(d.get("points", ())),
        positive=frozenset(d.get("positive", ())),
        gauge=description_from_data(d.get("gauge")),
    )


# ----------------------------------------------------------------------
# Documents
# ----------------------------------------------------------------------


def _derived(world: Any, holonomy_resolution: int) -> dict[str, Any]:
    from phi.particle.gauge import gauge_invariant_content
    from phi.particle.symmetry import symmetries

    th = world.theory()
    units = th.check_units()  # raises if inconsistent
    report = symmetries(th)
    total = sum(th.forces.values(), sp.zeros(th.sig.dim, 1))
    m_a = th.mass * th.acceleration
    if not same_expression(E.to_data(E.from_sympy(total)), E.to_data(E.from_sympy(m_a)), th.sig):
        raise RuntimeError("The forces of the fields do not add up to m q̈; the derivation is inconsistent.")
    out: dict[str, Any] = {
        "equation_of_motion": {
            "acceleration": E.to_data(E.from_sympy(th.acceleration)),
            "chart": "cartesian",
            "provenance": {
                "method": "euler_lagrange_with_generalized_forces",
                "from": ["fields"],
                "verified": {"units": True},
            },
        },
        "forces": {
            "by_field": {name: E.to_data(E.from_sympy(F)) for name, F in th.forces.items()},
            "chart": "cartesian",
            "provenance": {"method": "dL_dq_minus_ddt_dL_dv_plus_Q", "from": ["fields"],
                           "verified": {"sum_equals_m_a": True}},
        },
        "symmetries": {
            "generators": [
                {"name": g.describe(), "tau": g.tau, "omega": list(g.omega), "u": list(g.u), "c": list(g.c)}
                for g in report.generators
            ],
            "parity": report.parity,
            "time_reversal": report.time_reversal,
            "provenance": {
                "method": "galilei_subalgebra_preserving_equation_of_motion_and_domain",
                "from": ["equation_of_motion", "signature.domain"],
                "verified": {"resampled": True},
            },
        },
        "conserved": [
            {"name": c.name, "expression": E.to_data(E.from_sympy(c.expression)),
             "provenance": {"method": "noether", "from": ["fields", "symmetries"],
                            "verified": {"along_equation_of_motion": True}}}
            for c in report.conserved
        ],
        "units": {"lagrangian_terms": units.lagrangian_terms, "forces": units.forces},
    }
    if world.domain is not None and world.dim == 2 and any(f.coupling == "electromagnetic" for f in world.fields):
        content = gauge_invariant_content(th, resolution=holonomy_resolution)
        out["gauge_invariant_content"] = {
            "betti": list(content.betti),
            "holonomies_Wb": content.holonomies.tolist(),
            "resolution": holonomy_resolution,
            "provenance": {"method": "line_integrals_of_A_on_H1_basis", "from": ["fields", "signature.domain"],
                           "verified": {"gauge_invariant": True}},
        }
    return out


def to_document(
    world: Any,
    derive: bool = False,
    layer: str = "classical",
    holonomy_resolution: int = 40,
    definitions: Any = (),
) -> dict[str, Any]:
    """Serialize a world as an IR document. With `derive`, add derived blocks with provenance.

    `definitions`: user-written `Definition`s used by the world's fields, to
    include in the document's library next to the built-in ones.
    """
    extra = {d.name: d for d in definitions}
    if world._particle is None:
        raise ValueError("The world has no particle.")
    doc: dict[str, Any] = {
        "phi_ir": IR_VERSION,
        "construction": CONSTRUCTION,
        "layer": layer,
        "declared": {
            "signature": {
                "dim": world.dim,
                "frame": description_to_data(world.frame),
                "domain": domain_to_data(world.domain),
            },
            "particle": {
                "mass": quantity_to_data(world._particle.mass),
                "charge": quantity_to_data(world._particle.charge),
            },
            "fields": [field_to_data(f) for f in world.fields],
        },
        "library": {
            name: (LIBRARY[name] if name in LIBRARY else extra[name]).to_data()
            for name in sorted({f.definition for f in world.fields if f.definition in LIBRARY or f.definition in extra})
        },
        "kernel": {"couplings": list(COUPLINGS)},
    }
    if derive:
        doc["derived"] = _derived(world, holonomy_resolution)
    return doc


def from_document(doc: dict[str, Any]) -> Any:
    """Rebuild the world from an IR document. Derived blocks are not trusted: re-derive them."""
    from phi.particle.world import World

    if doc.get("phi_ir") != IR_VERSION or doc.get("construction") != CONSTRUCTION:
        raise ValueError(f"Expected a phi_ir {IR_VERSION} {CONSTRUCTION} document.")
    dec = doc["declared"]
    sig = dec["signature"]
    world = World(sig["dim"], frame=description_from_data(sig["frame"]), domain=domain_from_data(sig["domain"]))
    world.particle(quantity_from_data(dec["particle"]["mass"]), quantity_from_data(dec["particle"]["charge"]))
    for f in dec["fields"]:
        world.add(field_from_data(f))
    return world


def verify(doc: dict[str, Any]) -> dict[str, bool]:
    """Rebuild the world, re-derive everything, and compare every derived block by content.

    Works for single particles, particle systems, rigid bodies and particles in
    spacetime. Returns one verdict per block (`phi.ir.checks`): missing, unknown or malformed blocks are False.
    """
    if "derived" not in doc:
        raise ValueError("The document has no derived blocks to verify.")
    old = doc["derived"]
    if doc.get("construction") == "rigid_body":
        from phi.body import document as body_document

        return body_document.verify(doc)
    if doc.get("construction") == "relativistic_particle":
        from phi.relativity import document as relativistic_document

        return relativistic_document.verify(doc)
    if doc.get("construction") == "particle_system":
        from phi.system import document as system_document

        system = system_document.from_document(doc)
        th = system.theory()
        return compare_derived(old, system_document.derive_blocks(th, system.roles()), th.sig)
    world = from_document(doc)
    content = old.get("gauge_invariant_content")
    resolution = content.get("resolution", 40) if isinstance(content, dict) else 40
    return compare_derived(old, _derived(world, resolution), world.theory().sig)


def dumps(doc: dict[str, Any], indent: int | None = 2) -> str:
    return json.dumps(doc, indent=indent, ensure_ascii=False)


def loads(text: str) -> dict[str, Any]:
    return json.loads(text)
