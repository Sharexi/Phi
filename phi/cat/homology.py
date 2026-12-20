"""Homology as a functor from simplicial complexes to vector spaces.

A simplicial map f: X → Y (a vertex map sending every simplex to a simplex,
possibly of lower dimension) induces a chain map f♯: Cₖ(X) → Cₖ(Y). A chain
map commutes with the boundary, ∂ f♯ = f♯ ∂ (naturality of ∂), so it sends
cycles to cycles and boundaries to boundaries, and induces Hₖ(f) on homology.

In the H₁ bases computed by `phi.topology.homology`, Hₖ(f) is the matrix
H₁(f)ᵢⱼ = ⟨ωᵢ^Y, f♯ zⱼ^X⟩, read off with the dual cohomology basis of Y (the
de Rham pairing). The functor laws H(g ∘ f) = H(g) H(f) and H(id) = I are
tested.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from phi.cat.core import Category, Functor, Morphism, Vect
from phi.topology.chains import Chain, _permutation_sign
from phi.topology.complex import SimplicialComplex
from phi.topology.homology import Homology, homology


@dataclass(frozen=True, eq=False)
class SimplicialMap:
    """A simplicial map between complexes, given by its vertex map."""

    source: SimplicialComplex
    target: SimplicialComplex
    vertex_map: Mapping[int, int]

    def __post_init__(self) -> None:
        vm = {int(k): int(v) for k, v in self.vertex_map.items()}
        missing = set(self.source.vertices) - set(vm)
        if missing:
            raise ValueError(f"The vertex map misses vertices {sorted(missing)[:5]}.")
        for k in range(self.source.dim + 1):
            for s in self.source.simplices(k):
                image = tuple(sorted({vm[v] for v in s}))
                try:
                    self.target.index(image)
                except KeyError:
                    raise ValueError(f"Simplex {s} maps to {image}, which is not a simplex of the target.") from None
        object.__setattr__(self, "vertex_map", vm)

    def chain_map(self, k: int) -> np.ndarray:
        """The matrix of f♯: Cₖ(source) → Cₖ(target). Degenerate images map to 0."""
        X, Y = self.source, self.target
        M = np.zeros((Y.count(k), X.count(k)))
        for j, s in enumerate(X.simplices(k)):
            image = [self.vertex_map[v] for v in s]
            if len(set(image)) < len(image):
                continue  # collapsed: degenerate simplex
            _, i = Y.index(image)
            M[i, j] = _permutation_sign(image)
        return M

    def push(self, chain: Chain) -> Chain:
        """f♯ applied to a chain."""
        return Chain(self.target, chain.k, self.chain_map(chain.k) @ chain.coefficients)

    def then(self, other: SimplicialMap) -> SimplicialMap:
        """First self, then other."""
        if other.source is not self.target:
            raise ValueError("Maps are not composable.")
        return SimplicialMap(self.source, other.target, {v: other.vertex_map[w] for v, w in self.vertex_map.items()})


def identity_map(X: SimplicialComplex) -> SimplicialMap:
    return SimplicialMap(X, X, {v: v for v in X.vertices})


class Simp(Category):
    """Simplicial complexes and simplicial maps."""

    name = "Simp"

    def identity(self, obj: SimplicialComplex) -> Morphism:
        return Morphism(obj, obj, identity_map(obj))

    def compose(self, g: Morphism, f: Morphism) -> Morphism:
        if f.target is not g.source:
            raise ValueError("Morphisms are not composable.")
        return Morphism(f.source, g.target, f.data.then(g.data))

    def equal(self, f: Morphism, g: Morphism) -> bool:
        return f.source is g.source and f.target is g.target and f.data.vertex_map == g.data.vertex_map

    @staticmethod
    def morphism(f: SimplicialMap) -> Morphism:
        return Morphism(f.source, f.target, f)


class H1Functor(Functor):
    """H₁: Simp → Vect, in the integer-cycle bases computed by `phi.topology.homology`.

    Homologies are cached per complex, so the same basis is used for every map.
    """

    def __init__(self) -> None:
        self._cache: dict[int, Homology] = {}
        super().__init__(Simp(), Vect(), self._object, self._morphism, name="H₁")

    def homology(self, X: SimplicialComplex) -> Homology:
        key = id(X)
        if key not in self._cache:
            self._cache[key] = homology(X)
        return self._cache[key]

    def _object(self, X: SimplicialComplex) -> int:
        return len(self.homology(X).h1)

    def _morphism(self, f: Morphism) -> Morphism:
        hx, hy = self.homology(f.source), self.homology(f.target)
        smap: SimplicialMap = f.data
        M = np.zeros((len(hy.h1), len(hx.h1)))
        for j, z in enumerate(hx.h1):
            pushed = smap.push(z)
            for i, w in enumerate(hy.h1_dual):
                M[i, j] = w(pushed)
        return Morphism(len(hx.h1), len(hy.h1), np.round(M, 9))
