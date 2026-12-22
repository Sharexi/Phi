"""IR documents for particle systems.

Same layout as the single-particle documents (`phi.ir.document`): a
`declared` part (signature, particles, fields), the `library` of definitions
the fields instantiate, and optionally a `derived` part with provenance. The
particle list is in label order; labels are descriptors, and the derived part
records the species (groups of identical particles) that make the labels
irrelevant.
"""

from __future__ import annotations

from typing import Any

from phi.ir import expr as E
from phi.ir.definitions import COUPLINGS, INTERACTIONS
from phi.ir.document import (
    IR_VERSION,
    description_from_data,
    description_to_data,
    domain_from_data,
    domain_to_data,
    field_from_data,
    field_to_data,
    quantity_from_data,
    quantity_to_data,
)
from phi.particle.library import LIBRARY

CONSTRUCTION = "particle_system"


def to_document(system: Any, derive: bool = False, layer: str = "classical", definitions: Any = ()) -> dict[str, Any]:
    """Serialize a `System` as an IR document."""
    extra = {d.name: d for d in definitions}
    used = {f.definition for f in [*system.fields, *system.interactions] if f.definition in LIBRARY or f.definition in extra}
    doc: dict[str, Any] = {
        "phi_ir": IR_VERSION,
        "construction": CONSTRUCTION,
        "layer": layer,
        "declared": {
            "signature": {"dim": system.dim, "frame": description_to_data(system.frame),
                          "domain": domain_to_data(system.domain)},
            "particles": [{"mass": quantity_to_data(p.mass), "charge": quantity_to_data(p.charge)}
                          for p in system.particles],
            "fields": [field_to_data(f) for f in system.fields],
            "interactions": [interaction_to_data(x) for x in system.interactions],
        },
        "library": {n: (LIBRARY[n] if n in LIBRARY else extra[n]).to_data() for n in sorted(used)},
        "kernel": {"couplings": list(COUPLINGS), "interactions": list(INTERACTIONS)},
    }
    if derive:
        doc["derived"] = derive_blocks(system.theory(), system.roles())
    return doc


def interaction_to_data(x: Any) -> dict[str, Any]:
    """An interaction as data, in the same layout as a field."""
    return {
        "name": x.name,
        "definition": x.definition,
        "coupling": x.coupling,
        "params": {k: quantity_to_data(v) for k, v in x.params.items()},
        "points": [],
        "positive": sorted(x.positive),
        "fields": {k: E.to_data(v) for k, v in x.fields.items()},
        "gauge": None,
        "description_dependence": [],
        "edges": None if x.edges is None else [list(e) for e in sorted(x.edges)],
    }


def interaction_from_data(d: dict[str, Any]) -> Any:
    from phi.system.graph import pairs_of
    from phi.system.interactions import Interaction

    return Interaction(d["name"], d["definition"], d["coupling"],
                       {k: quantity_from_data(v) for k, v in d["params"].items()},
                       {k: E.from_data(v) for k, v in d["fields"].items()}, frozenset(d.get("positive", ())),
                       None if d.get("edges") is None else pairs_of(d["edges"]))


def _interaction_blocks(th: Any) -> dict[str, Any]:
    """The third law of each interaction, and the split into centre of mass and internal motion."""
    from phi.system.reduction import split_centre_of_mass

    out: dict[str, Any] = {}
    if th.interactions:
        law = th.third_law()
        out["interactions"] = [
            {"name": x.name, "third_law": law[x.name],
             "provenance": {"method": x.method, "from": ["interactions"],
                            "self_interaction": "none" if x.method.startswith("declared") else "dropped (divergent)"}}
            for x in th.interactions
        ]
        out["total_third_law"] = th.total_third_law()
    if th.N > 1:
        split = split_centre_of_mass(th)
        out["closure"] = {
            "centre_of_mass": split.centre.closed,
            "internal": split.internal.closed,
            "provenance": {"method": "coarse_acceleration_constant_along_forgotten_directions",
                           "from": ["equation_of_motion"], "digits": 100},
        }
    return out


def derive_blocks(th: Any, roles: Any) -> dict[str, Any]:
    """Everything derived from a `SystemTheory`, each block with its provenance."""
    from phi.particle.symmetry import symmetries

    units = th.check_units()  # raises if inconsistent
    report = symmetries(th)
    return {
        "equation_of_motion": {
            "acceleration": [E.to_data(E.from_sympy(th.acceleration_of(i))) for i in range(th.N)],
            "chart": "cartesian",
            "provenance": {"method": "euler_lagrange_with_generalized_forces", "from": ["fields", "interactions"],
                           "verified": {"units": True}},
        },
        "species": [list(g) for g in th.species],
        "roles": [list(g) for g in roles],
        "permutation_symmetric": th.permutation_symmetric(),
        "symmetries": {
            "generators": [{"name": g.describe(), "tau": g.tau, "omega": list(g.omega), "u": list(g.u),
                            "c": list(g.c)} for g in report.generators],
            "parity": report.parity,
            "time_reversal": report.time_reversal,
            "provenance": {"method": "galilei_subalgebra_acting_on_all_particles",
                           "from": ["equation_of_motion", "signature.domain"], "verified": {"resampled": True}},
        },
        "conserved": [
            {"name": c.name, "expression": E.to_data(E.from_sympy(c.expression)), "poisson_generates_symmetry": ok,
             "provenance": {"method": "noether", "from": ["fields", "interactions", "symmetries"],
                            "verified": {"along_equation_of_motion": True}}}
            for c, ok in zip(report.conserved, report.poisson or (None,) * len(report.conserved))
        ],
        "units": units,
        **_interaction_blocks(th),
    }


def from_document(doc: dict[str, Any]) -> Any:
    """Rebuild the `System` from an IR document."""
    from phi.system.system import System

    if doc.get("construction") != CONSTRUCTION:
        raise ValueError(f"Expected a {CONSTRUCTION} document.")
    dec = doc["declared"]
    sig = dec["signature"]
    system = System(sig["dim"], frame=description_from_data(sig["frame"]), domain=domain_from_data(sig["domain"]))
    for p in dec["particles"]:
        system.particle(quantity_from_data(p["mass"]), quantity_from_data(p["charge"]))
    for f in dec["fields"]:
        system.add(field_from_data(f))
    for x in dec.get("interactions", ()):
        system.add(interaction_from_data(x))
    return system
