"""Parallel transport as a functor, and gauge transformations as natural isomorphisms.

On a complex, the **path groupoid** has the vertices as objects and edge paths
as morphisms (composition is concatenation). A discrete U(1) connection, i.e.
a 1-cochain A, defines the **parallel-transport functor**

    T_A: Paths → (ℝ, +),   path ↦ ∫_path A

(exponentiate with the charge and ħ to land in U(1)). Then:

- T_A preserves composition: integrals add along concatenated paths.
- A is **flat** (dA = 0) exactly when T_A gives the same value on paths that
  differ by boundaries of 2-simplices: it then factors through the
  fundamental groupoid, and only homotopy classes of loops remain. Those
  values on loops are the holonomies.
- A **gauge transformation** A' = A + dλ is a natural isomorphism T_A ⇒ T_{A'}
  with components λ at each vertex: T_{A'}(path) = λ(end) + T_A(path) − λ(start).
  On closed loops the components cancel, which is why holonomies are
  gauge-invariant.

This is the precise categorical sense in which a gauge is a choice of
description.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from phi.cat.core import Category, Functor, Morphism, NaturalTransformation, real_line
from phi.topology.chains import Chain, Cochain
from phi.topology.complex import SimplicialComplex


@dataclass(frozen=True)
class Path:
    """An edge path v₀ → v₁ → ... → vₙ in the 1-skeleton of a complex."""

    vertices: tuple[int, ...]

    @property
    def start(self) -> int:
        return self.vertices[0]

    @property
    def end(self) -> int:
        return self.vertices[-1]

    @property
    def is_loop(self) -> bool:
        return self.start == self.end and len(self.vertices) > 1


class PathGroupoid(Category):
    """Vertices and edge paths of a complex. Paths are compared as reduced words.

    A path and its backtracking (u → w → u) reduce to the same morphism, which
    makes every morphism invertible.
    """

    def __init__(self, complex_: SimplicialComplex) -> None:
        self.complex = complex_
        self.name = "Paths"

    def path(self, vertices: Sequence[int]) -> Morphism:
        vs = tuple(int(v) for v in vertices)
        for a, b in zip(vs, vs[1:]):
            self.complex.index((a, b))  # raises if not an edge
        return Morphism(vs[0], vs[-1], Path(vs))

    def identity(self, obj: int) -> Morphism:
        return Morphism(obj, obj, Path((obj,)))

    def compose(self, g: Morphism, f: Morphism) -> Morphism:
        self._check_composable(g, f)
        return Morphism(f.source, g.target, Path(f.data.vertices + g.data.vertices[1:]))

    def inverse(self, f: Morphism) -> Morphism:
        return Morphism(f.target, f.source, Path(tuple(reversed(f.data.vertices))))

    @staticmethod
    def _reduce(vs: tuple[int, ...]) -> tuple[int, ...]:
        out: list[int] = []
        for v in vs:
            if len(out) >= 2 and out[-2] == v:
                out.pop()
            elif not out or out[-1] != v:
                out.append(v)
        return tuple(out)

    def equal(self, f: Morphism, g: Morphism) -> bool:
        return f.source == g.source and f.target == g.target and self._reduce(f.data.vertices) == self._reduce(
            g.data.vertices
        )

    def chain(self, f: Morphism) -> Chain:
        """The 1-chain traversed by a path."""
        X = self.complex
        coeffs = np.zeros(X.count(1))
        vs = f.data.vertices
        for a, b in zip(vs, vs[1:]):
            _, i = X.index((a, b))
            coeffs[i] += 1.0 if a < b else -1.0
        return Chain(X, 1, coeffs)


_R = real_line()


def transport_functor(paths: PathGroupoid, A: Cochain) -> Functor:
    """T_A: Paths → (ℝ, +), path ↦ ∫ A along it. All transport functors share one (ℝ, +)."""
    if A.k != 1 or A.complex is not paths.complex:
        raise ValueError("A connection is a 1-cochain on the same complex.")
    R = _R
    return Functor(
        paths,
        R,
        on_object=lambda v: "*",
        on_morphism=lambda f: R.element(A(paths.chain(f))),
        name="T_A",
    )


def gauge_transformation(
    paths: PathGroupoid, A: Cochain, lam: Cochain
) -> tuple[Functor, NaturalTransformation]:
    """The gauge-transformed connection A + dλ and the natural isomorphism T_A ⇒ T_{A+dλ}.

    Returns (T_{A+dλ}, η) with components η_v = λ(v).
    """
    if lam.k != 0:
        raise ValueError("A gauge function is a 0-cochain.")
    T = transport_functor(paths, A)
    T2 = transport_functor(paths, A + lam.d())
    R = T.target
    eta = NaturalTransformation(T, T2, lambda v: R.element(float(lam.values[v])), name="λ")
    return T2, eta


def factors_through_homotopy(paths: PathGroupoid, A: Cochain, atol: float = 1e-9) -> bool:
    """Whether T_A is constant on paths differing by a 2-simplex boundary, i.e. A is flat."""
    return A.is_closed(atol=atol)
