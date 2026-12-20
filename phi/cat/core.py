"""Categories, functors and natural transformations, with testable laws.

Phi implements only categorical structure whose laws can be checked
(`docs/design/language.md` §5.4). Each structure here comes with a law check:

- a category: identities are neutral, composition is associative;
- a functor: it preserves identities and composition;
- a natural transformation: every naturality square commutes.

Checks run on samples of objects and composable morphisms supplied by the
caller, and compare morphisms with the target category's own equality.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Morphism:
    """A morphism `source → target` carrying category-specific `data`."""

    source: Any
    target: Any
    data: Any

    def __repr__(self) -> str:
        return f"Morphism({self.source!r} → {self.target!r})"


class Category(ABC):
    """A category: objects, morphisms, identities and composition."""

    name: str = "category"

    @abstractmethod
    def identity(self, obj: Any) -> Morphism:
        """The identity morphism of `obj`."""

    @abstractmethod
    def compose(self, g: Morphism, f: Morphism) -> Morphism:
        """g ∘ f (first f, then g). Requires f.target == g.source."""

    @abstractmethod
    def equal(self, f: Morphism, g: Morphism) -> bool:
        """Whether two parallel morphisms are equal."""

    def _check_composable(self, g: Morphism, f: Morphism) -> None:
        if f.target != g.source:
            raise ValueError(f"Cannot compose {g!r} after {f!r}: {f.target!r} ≠ {g.source!r}.")


class Functor:
    """A functor F: C → D given by its action on objects and morphisms."""

    def __init__(
        self,
        source: Category,
        target: Category,
        on_object: Callable[[Any], Any],
        on_morphism: Callable[[Morphism], Morphism],
        name: str = "F",
    ) -> None:
        self.source = source
        self.target = target
        self.on_object = on_object
        self.on_morphism = on_morphism
        self.name = name

    def __call__(self, x: Any) -> Any:
        return self.on_morphism(x) if isinstance(x, Morphism) else self.on_object(x)


class NaturalTransformation:
    """A natural transformation η: F ⇒ G, given by its components η_X: F(X) → G(X)."""

    def __init__(self, F: Functor, G: Functor, component: Callable[[Any], Morphism], name: str = "η") -> None:
        if F.source is not G.source or F.target is not G.target:
            raise ValueError("A natural transformation needs two functors between the same categories.")
        self.F, self.G = F, G
        self.component = component
        self.name = name

    def __getitem__(self, obj: Any) -> Morphism:
        return self.component(obj)


# ----------------------------------------------------------------------
# Law checks
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class LawReport:
    """Outcome of a law check: which laws were tested and which failed."""

    checked: int
    failures: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.failures

    def __bool__(self) -> bool:
        return self.ok


def check_category(cat: Category, objects: Iterable[Any], chains: Iterable[Sequence[Morphism]]) -> LawReport:
    """Identity and associativity laws on the given objects and composable chains (f, g, h)."""
    failures, checked = [], 0
    for x in objects:
        checked += 1
        i = cat.identity(x)
        if i.source != x or i.target != x:
            failures.append(f"identity of {x!r} is not an endomorphism")
    for chain in chains:
        f = chain[0]
        checked += 2
        if not cat.equal(cat.compose(cat.identity(f.target), f), f) or not cat.equal(
            cat.compose(f, cat.identity(f.source)), f
        ):
            failures.append(f"identity is not neutral for {f!r}")
        if len(chain) >= 3:
            g, h = chain[1], chain[2]
            checked += 1
            left = cat.compose(h, cat.compose(g, f))
            right = cat.compose(cat.compose(h, g), f)
            if not cat.equal(left, right):
                failures.append(f"composition is not associative on {f!r}, {g!r}, {h!r}")
    return LawReport(checked, tuple(failures))


def check_functor(F: Functor, objects: Iterable[Any], pairs: Iterable[tuple[Morphism, Morphism]]) -> LawReport:
    """F(id) = id and F(g ∘ f) = F(g) ∘ F(f) on the given objects and composable pairs (f, g)."""
    C, D = F.source, F.target
    failures, checked = [], 0
    for x in objects:
        checked += 1
        if not D.equal(F(C.identity(x)), D.identity(F(x))):
            failures.append(f"{F.name} does not preserve the identity of {x!r}")
    for f, g in pairs:
        checked += 1
        if not D.equal(F(C.compose(g, f)), D.compose(F(g), F(f))):
            failures.append(f"{F.name} does not preserve the composite of {f!r} and {g!r}")
    return LawReport(checked, tuple(failures))


def check_naturality(eta: NaturalTransformation, morphisms: Iterable[Morphism]) -> LawReport:
    """η_Y ∘ F(f) = G(f) ∘ η_X for every f: X → Y given."""
    D = eta.F.target
    failures, checked = [], 0
    for f in morphisms:
        checked += 1
        left = D.compose(eta[f.target], eta.F(f))
        right = D.compose(eta.G(f), eta[f.source])
        if not D.equal(left, right):
            failures.append(f"naturality square of {eta.name} fails at {f!r}")
    return LawReport(checked, tuple(failures))


# ----------------------------------------------------------------------
# Two concrete target categories
# ----------------------------------------------------------------------


class Vect(Category):
    """Finite-dimensional real vector spaces: objects are dimensions, morphisms matrices."""

    name = "Vect"

    def __init__(self, atol: float = 1e-9) -> None:
        self.atol = atol

    def identity(self, obj: int) -> Morphism:
        return Morphism(obj, obj, np.eye(int(obj)))

    def compose(self, g: Morphism, f: Morphism) -> Morphism:
        self._check_composable(g, f)
        return Morphism(f.source, g.target, np.asarray(g.data) @ np.asarray(f.data))

    def equal(self, f: Morphism, g: Morphism) -> bool:
        return (
            f.source == g.source
            and f.target == g.target
            and np.allclose(np.asarray(f.data, float), np.asarray(g.data, float), atol=self.atol)
        )

    @staticmethod
    def morphism(matrix: Any) -> Morphism:
        M = np.atleast_2d(np.asarray(matrix, dtype=float))
        return Morphism(M.shape[1], M.shape[0], M)


class Delooping(Category):
    """An abelian group seen as a category with one object, `*`.

    Morphisms are group elements; composition is the group operation. Used for
    U(1) (phases, multiplicative) and for (ℝ, +) (holonomies before
    exponentiation). With `modulus`, values are compared modulo it.
    """

    def __init__(self, name: str, unit: Any, op: Callable[[Any, Any], Any], close: Callable[[Any, Any], bool]) -> None:
        self.name = name
        self._unit, self._op, self._close = unit, op, close

    def identity(self, obj: Hashable = "*") -> Morphism:
        return Morphism("*", "*", self._unit)

    def compose(self, g: Morphism, f: Morphism) -> Morphism:
        return Morphism("*", "*", self._op(g.data, f.data))

    def equal(self, f: Morphism, g: Morphism) -> bool:
        return self._close(f.data, g.data)

    def element(self, value: Any) -> Morphism:
        return Morphism("*", "*", value)


def real_line(atol: float = 1e-9) -> Delooping:
    """(ℝ, +) as a one-object category."""
    return Delooping("(R,+)", 0.0, lambda a, b: a + b, lambda a, b: abs(a - b) <= atol)


def circle_group(atol: float = 1e-9) -> Delooping:
    """U(1) as a one-object category; elements are unit complex numbers."""
    return Delooping("U(1)", 1.0 + 0j, lambda a, b: a * b, lambda a, b: abs(a - b) <= atol)
