"""Categorical structure in Phi: categories, functors, natural transformations.

See `docs/design/language.md` §5. Every structure here comes with a law check.

- `core`: categories, functors, natural transformations; law checks; Vect and
  one-object (delooped) groups such as (ℝ, +) and U(1).
- `descriptions`: the groupoid of an atlas; invariants as natural transformations.
- `homology`: simplicial maps, chain maps, and H₁ as a functor Simp → Vect.
- `transport`: the path groupoid, parallel transport as a functor, gauge
  transformations as natural isomorphisms.
"""

from phi.cat.core import (
    Category,
    Delooping,
    Functor,
    LawReport,
    Morphism,
    NaturalTransformation,
    Vect,
    check_category,
    check_functor,
    check_naturality,
    circle_group,
    real_line,
)
from phi.cat.descriptions import DescriptionGroupoid, invariance_as_naturality
from phi.cat.homology import H1Functor, Simp, SimplicialMap, identity_map
from phi.cat.transport import Path, PathGroupoid, factors_through_homotopy, gauge_transformation, transport_functor

__all__ = [
    "Category",
    "Delooping",
    "DescriptionGroupoid",
    "Functor",
    "H1Functor",
    "LawReport",
    "Morphism",
    "NaturalTransformation",
    "Path",
    "PathGroupoid",
    "Simp",
    "SimplicialMap",
    "Vect",
    "check_category",
    "check_functor",
    "check_naturality",
    "circle_group",
    "factors_through_homotopy",
    "gauge_transformation",
    "identity_map",
    "invariance_as_naturality",
    "real_line",
    "transport_functor",
]
