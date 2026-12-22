"""Definitions: the open vocabulary of the language, written in the language.

A definition is data: a name, a short description, typed parameters, the
fields it places in the world (expressions on space, in the field point X and
time T), and the kernel coupling through which a particle feels them.

"Lorentz force", "Kepler potential" or "flux tube" are therefore never tokens
of their own: they are definitions that a model can always unfold into kernel
terms (`docs/design/language.md` §2). IR documents carry the definitions they
use.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from phi.core.units import Dimension, Quantity
from phi.ir import expr as E

#: The kernel couplings between a particle and fields (see `phi.particle.fields`).
COUPLINGS = ("gravitational", "potential", "electromagnetic", "drag")

#: How particles interact with each other (see `phi.system.interactions`). Sourced
#: interactions declare a field equation; "pair" declares a potential directly.
INTERACTIONS = ("sourced_mass", "sourced_charge", "pair")


@dataclass(frozen=True)
class ParamSpec:
    """A typed parameter of a definition."""

    name: str
    kind: str  # "scalar", "vector" or "point"
    dimension: Dimension
    positive: bool = False
    optional: bool = False

    def check(self, value: Quantity) -> None:
        if value.dimension != self.dimension:
            raise ValueError(f"Parameter {self.name!r} must have dimension [{self.dimension}], got [{value.dimension}].")
        if (self.kind == "scalar") != (value.shape == ()):
            raise ValueError(f"Parameter {self.name!r} must be a {self.kind}.")
        if self.positive and float(value.value) <= 0:
            raise ValueError(f"Parameter {self.name!r} must be positive.")


@dataclass(frozen=True)
class Definition:
    """A named definition: parameters, world fields, and a kernel coupling."""

    name: str
    doc: str
    params: tuple[ParamSpec, ...]
    fields: tuple[tuple[str, E.Node], ...]
    coupling: str
    gauge: str | None = None
    label: str = ""

    def __post_init__(self) -> None:
        if self.coupling not in COUPLINGS + INTERACTIONS:
            raise ValueError(f"Unknown coupling {self.coupling!r}; the kernel has {COUPLINGS + INTERACTIONS}.")

    def field_map(self) -> dict[str, E.Node]:
        return dict(self.fields)

    def to_data(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "doc": self.doc,
            "label": self.label,
            "params": [
                {"name": p.name, "kind": p.kind, "dimension": [str(e) for e in p.dimension.exponents],
                 "positive": p.positive, "optional": p.optional}
                for p in self.params
            ],
            "fields": {k: E.to_data(v) for k, v in self.fields},
            "coupling": self.coupling,
            "gauge": self.gauge,
        }

    @classmethod
    def from_data(cls, d: dict[str, Any]) -> Definition:
        params = tuple(
            ParamSpec(p["name"], p["kind"], Dimension(tuple(Fraction(e) for e in p["dimension"])),
                      p.get("positive", False), p.get("optional", False))
            for p in d["params"]
        )
        fields = tuple((k, E.from_data(v)) for k, v in d["fields"].items())
        return cls(d["name"], d["doc"], params, fields, d["coupling"], d.get("gauge"), d.get("label", ""))
