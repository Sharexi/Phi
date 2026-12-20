"""The groupoid of descriptions, and invariants as natural transformations.

An `Atlas` of one kind (frames, gauges, ...) is a groupoid: its descriptions are
objects, and the transitions between them are invertible morphisms. Values of
one representation form a functor out of it: a description d goes to "values
expressed in d", a transition goes to its action on those values.

A quantity is invariant exactly when it is a natural transformation from that
functor to the constant functor: every naturality square commutes. This is the
categorical content of `phi.core.check_invariance`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from phi.cat.core import Category, Functor, LawReport, Morphism, NaturalTransformation, check_naturality
from phi.core.description import Atlas, Description, Transition, identity


class DescriptionGroupoid(Category):
    """The groupoid of an atlas. Morphisms carry `Transition`s; equality is tested on sample values."""

    def __init__(self, atlas: Atlas, representation: str, samples: Sequence[Any]) -> None:
        self.atlas = atlas
        self.representation = representation
        self.samples = list(samples)
        self.name = f"Desc({atlas.kind.name})"

    def hom(self, source: Description, target: Description) -> Morphism:
        """The (composed) transition source → target, as a morphism."""
        return Morphism(source, target, self.atlas.transition(source, target))

    def identity(self, obj: Description) -> Morphism:
        return Morphism(obj, obj, identity(obj, [self.representation]))

    def compose(self, g: Morphism, f: Morphism) -> Morphism:
        self._check_composable(g, f)
        t: Transition = f.data
        return Morphism(f.source, g.target, t.then(g.data))

    def inverse(self, f: Morphism) -> Morphism:
        return Morphism(f.target, f.source, f.data.inverse())

    def equal(self, f: Morphism, g: Morphism) -> bool:
        if f.source != g.source or f.target != g.target:
            return False
        rep = self.representation
        return all(
            np.allclose(f.data.apply(rep, x), g.data.apply(rep, x), atol=1e-9) for x in self.samples
        )


class _Values(Category):
    """Functions between value sets, compared on samples (a stand-in for Set)."""

    name = "Values"

    def __init__(self, samples: Sequence[Any]) -> None:
        self.samples = list(samples)

    def identity(self, obj: Any) -> Morphism:
        return Morphism(obj, obj, lambda x: x)

    def compose(self, g: Morphism, f: Morphism) -> Morphism:
        return Morphism(f.source, g.target, lambda x, f=f.data, g=g.data: g(f(x)))

    def equal(self, f: Morphism, g: Morphism) -> bool:
        return all(np.allclose(np.asarray(f.data(x), float), np.asarray(g.data(x), float), atol=1e-9)
                   for x in self.samples)


def values_functor(G: DescriptionGroupoid, values: _Values) -> Functor:
    """d ↦ values in d;  transition ↦ its action on values of G's representation."""
    rep = G.representation
    return Functor(
        G,
        values,
        on_object=lambda d: ("values", d),
        on_morphism=lambda f: Morphism(("values", f.source), ("values", f.target),
                                       lambda x, t=f.data: t.apply(rep, x)),
        name=f"Val[{rep}]",
    )


def invariance_as_naturality(
    atlas: Atlas,
    representation: str,
    quantity: Callable[[Any], Any],
    samples: Sequence[Any],
) -> LawReport:
    """Check that `quantity` is a natural transformation Val ⇒ constant, on every transition of the atlas.

    Equivalent to `phi.core.check_invariance`, stated categorically.
    """
    G = DescriptionGroupoid(atlas, representation, samples)
    values = _Values(samples)
    F = values_functor(G, values)
    const = Functor(G, values, on_object=lambda d: "scalars",
                    on_morphism=lambda f: Morphism("scalars", "scalars", lambda x: x), name="Const")
    eta = NaturalTransformation(F, const, lambda d: Morphism(("values", d), "scalars", quantity), name="quantity")
    morphisms = [
        G.hom(a, b) for a in atlas.descriptions for b in atlas.reachable(a) if a != b
    ]
    return check_naturality(eta, morphisms)
