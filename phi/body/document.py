"""IR documents for rigid bodies.

Declared: the parts of the body (shape, density, place, orientation) and the
fields. Derived, with provenance: mass, centre, principal moments, the
symmetry of the shape, the torque, and the symmetries and conserved quantities
of the centre and of the orientation. Orientations appear as the nine
components r_ij of the rotation R, angular velocities as Omega_i in the frame
of the body.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np

from phi.body.body import DENSITY, Body, Part
from phi.body.shapes import shape_from_data
from phi.body.symmetry import body_symmetries
from phi.body.theory import BodyTheory, BodyWorld
from phi.core.units import LENGTH, Quantity
from phi.ir import expr as E
from phi.ir.checks import close, same_expression
from phi.ir.document import IR_VERSION, description_from_data, description_to_data, field_from_data, field_to_data
from phi.particle.library import LIBRARY

CONSTRUCTION = "rigid_body"


def to_document(world: BodyWorld, derive: bool = False, layer: str = "classical") -> dict[str, Any]:
    """Serialize a `BodyWorld` as an IR document."""
    used = sorted({f.definition for f in world.fields if f.definition in LIBRARY})
    doc: dict[str, Any] = {
        "phi_ir": IR_VERSION,
        "construction": CONSTRUCTION,
        "layer": layer,
        "declared": {
            "signature": {"dim": 3, "frame": description_to_data(world.frame), "domain": None},
            "body": [{"shape": p.shape.to_data(), "density": float(p.density.value), "at": p.at.value.tolist(),
                      "turned": p.turned.tolist()} for p in world.body.parts],
            "fields": [field_to_data(f) for f in world.fields],
        },
        "library": {n: LIBRARY[n].to_data() for n in used},
    }
    if derive:
        doc["derived"] = derive_blocks(world.theory())
    return doc


def from_document(doc: dict[str, Any]) -> BodyWorld:
    """Rebuild the world. Derived blocks are not trusted: re-derive them."""
    if doc.get("construction") != CONSTRUCTION:
        raise ValueError(f"Expected a {CONSTRUCTION} document.")
    dec = doc["declared"]
    parts = [Part(shape_from_data(p["shape"]), Quantity(p["density"], DENSITY), Quantity(p["at"], LENGTH), np.array(p["turned"]))
             for p in dec["body"]]
    world = BodyWorld(Body(*parts), frame=description_from_data(dec["signature"]["frame"]))
    for f in dec["fields"]:
        world.add(field_from_data(f))
    return world


def _data(expr: Any) -> dict[str, Any]:
    return E.to_data(E.from_sympy(expr))


def derive_blocks(th: BodyTheory) -> dict[str, Any]:
    th.check_units()  # raises if inconsistent
    report, body = body_symmetries(th), th.body
    return {
        "mass_distribution": {
            "mass": body.mass, "centre": body.centre.tolist(), "principal_moments": body.principal[0].tolist(),
            "symmetry": {"kind": body.symmetry.kind, "rotations": len(body.symmetry.rotations)},
            "provenance": {"method": "integrals_over_the_parts", "from": ["body"]},
        },
        "equation_of_motion": {
            "centre": _data(th.centre.acceleration), "torque_in_body": _data(th.torque), "chart": "cartesian",
            "provenance": {"method": "euler_lagrange_and_euler_poincare", "from": ["body", "fields"], "verified": {"units": True}},
        },
        "symmetries": {
            "centre": [[g.tau, *g.omega, *g.u, *g.c] for g in report.centre.generators],
            "orientation": [[g.tau, *g.space, *g.body] for g in report.turning],
            "provenance": {"method": "invariance_of_the_equations_of_motion", "from": ["equation_of_motion"]},
        },
        "conserved": [
            {"name": c.name, "of": of, "expression": _data(c.expression),
             "provenance": {"method": "noether", "verified": verified}}
            for of, cs, verified in (
                ("centre", report.centre.conserved, {"along_equation_of_motion": True}),
                ("orientation", [c for c in report.conserved if c.conserved],
                 {"along_equation_of_motion": True, "poisson_generates_symmetry": all(c.generates for c in report.conserved)}))
            for c in cs
        ],
    }


def verify(doc: dict[str, Any]) -> dict[str, bool]:
    """Rebuild the world, derive everything again and compare every derived block by content."""
    th = from_document(doc).theory()
    old, new = doc["derived"], derive_blocks(th)
    sig = SimpleNamespace(dims={**th.sig.dims, **th.dims}, dim=3, q=th.sig.q, t=th.sig.t)

    def mass(a: Any, b: Any) -> bool:
        return all(close(a[k], b[k]) for k in ("mass", "principal_moments")) and a["symmetry"] == b["symmetry"] \
            and bool(np.abs(np.subtract(a["centre"], b["centre"])).max() <= 1e-9 * th.body.reach)

    def motion(a: Any, b: Any) -> bool:
        return a["chart"] == b["chart"] and all(same_expression(a[k], b[k], sig) for k in ("centre", "torque_in_body"))

    def symmetries(a: Any, b: Any) -> bool:
        return all(len(a[k]) == len(b[k]) and all(close(x, y) for x, y in zip(a[k], b[k])) for k in ("centre", "orientation"))

    def conserved(a: Any, b: Any) -> bool:
        return len(a) == len(b) and all(x["name"] == y["name"] and x["of"] == y["of"]
                                        and same_expression(x["expression"], y["expression"], sig) for x, y in zip(a, b))

    checks = {"mass_distribution": mass, "equation_of_motion": motion, "symmetries": symmetries, "conserved": conserved}
    out = {}
    for block in [*new, *(k for k in old if k not in new)]:
        try:
            out[block] = block in checks and bool(checks[block](old[block], new[block]))
        except (KeyError, TypeError, ValueError, AttributeError, IndexError):
            out[block] = False  # missing or malformed content cannot be verified
    return out
