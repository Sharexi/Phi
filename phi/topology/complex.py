"""Abstract simplicial complexes and their boundary operators.

A `SimplicialComplex` is purely combinatorial: vertices are integers and a
k-simplex is a sorted tuple of k+1 vertex indices. Positions in space are not
part of it (see `phi.topology.mesh.Mesh`), so everything here is topological
and metric-free.

Orientation: a simplex (v0, v1, ..., vk) with v0 < v1 < ... < vk carries the
orientation of that ordering. The boundary operator is

    ∂ (v0, ..., vk) = Σᵢ (−1)ⁱ (v0, ..., v̂ᵢ, ..., vk)

and ∂ₖ₋₁ ∘ ∂ₖ = 0 holds exactly.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from functools import cached_property
from itertools import combinations

import numpy as np
import scipy.sparse as sps

Simplex = tuple[int, ...]


class SimplicialComplex:
    """A finite abstract simplicial complex, closed under taking faces.

    Args:
        simplices: Any collection of simplices (vertex-index sequences). All
            their faces are added automatically, so it is enough to pass the
            top-dimensional ones (e.g. the triangles of a surface).

    Attributes:
        dim: The largest simplex dimension.
    """

    def __init__(self, simplices: Iterable[Sequence[int]]) -> None:
        tops = [tuple(sorted(int(v) for v in s)) for s in simplices]
        if not tops:
            raise ValueError("A simplicial complex needs at least one simplex.")
        for s in tops:
            if len(set(s)) != len(s):
                raise ValueError(f"A simplex cannot repeat a vertex: {s}.")
            if s[0] < 0:
                raise ValueError(f"Vertex indices must be non-negative: {s}.")
        self.dim = max(len(s) for s in tops) - 1
        by_dim: list[set[Simplex]] = [set() for _ in range(self.dim + 1)]
        for s in tops:
            for k in range(len(s)):
                by_dim[k].update(combinations(s, k + 1))
        self._simplices: list[list[Simplex]] = [sorted(level) for level in by_dim]
        self._index: list[dict[Simplex, int]] = [
            {s: i for i, s in enumerate(level)} for level in self._simplices
        ]

    # ------------------------------------------------------------------
    # Basic structure
    # ------------------------------------------------------------------

    def simplices(self, k: int) -> list[Simplex]:
        """The k-simplices, in a fixed (sorted) order."""
        if 0 <= k <= self.dim:
            return list(self._simplices[k])
        return []

    def count(self, k: int) -> int:
        """Number of k-simplices."""
        return len(self._simplices[k]) if 0 <= k <= self.dim else 0

    def index(self, simplex: Sequence[int]) -> tuple[int, int]:
        """Return (k, position) of a simplex, whatever the order of its vertices."""
        s = tuple(sorted(simplex))
        k = len(s) - 1
        try:
            return k, self._index[k][s]
        except (IndexError, KeyError):
            raise KeyError(f"{tuple(simplex)} is not a simplex of this complex.") from None

    @property
    def vertices(self) -> list[int]:
        return [s[0] for s in self._simplices[0]]

    @property
    def euler_characteristic(self) -> int:
        """χ = Σ (−1)ᵏ (number of k-simplices)."""
        return sum((-1) ** k * self.count(k) for k in range(self.dim + 1))

    # ------------------------------------------------------------------
    # Boundary operators
    # ------------------------------------------------------------------

    def boundary(self, k: int) -> sps.csc_matrix:
        """The boundary matrix ∂ₖ from k-chains to (k−1)-chains, as a sparse integer matrix.

        Shape (count(k−1), count(k)). ∂₀ and ∂ₖ for k > dim are zero maps.
        """
        if 0 < k <= self.dim:
            return self._boundaries[k]
        return sps.csc_matrix((self.count(k - 1), self.count(k)), dtype=np.int64)

    @cached_property
    def _boundaries(self) -> dict[int, sps.csc_matrix]:
        out = {}
        for k in range(1, self.dim + 1):
            rows, cols, vals = [], [], []
            faces = self._index[k - 1]
            for j, s in enumerate(self._simplices[k]):
                for i in range(len(s)):
                    rows.append(faces[s[:i] + s[i + 1 :]])
                    cols.append(j)
                    vals.append((-1) ** i)
            out[k] = sps.csc_matrix(
                (vals, (rows, cols)), shape=(self.count(k - 1), self.count(k)), dtype=np.int64
            )
        return out

    def coboundary(self, k: int) -> sps.csr_matrix:
        """The coboundary matrix dₖ from k-cochains to (k+1)-cochains: dₖ = ∂ₖ₊₁ᵀ."""
        return self.boundary(k + 1).T.tocsr()

    # ------------------------------------------------------------------
    # Structure helpers
    # ------------------------------------------------------------------

    @cached_property
    def boundary_complex(self) -> SimplicialComplex | None:
        """The topological boundary of a pure complex: (dim−1)-faces with exactly one coface.

        Returns None if the complex has no boundary (e.g. a closed surface).
        """
        if self.dim == 0:
            return None
        cofaces = np.asarray(abs(self.boundary(self.dim)).sum(axis=1)).ravel()
        faces = [s for s, n in zip(self._simplices[self.dim - 1], cofaces) if n == 1]
        return SimplicialComplex(faces) if faces else None

    def is_pure(self) -> bool:
        """True if every simplex is a face of a top-dimensional simplex."""
        top = self._simplices[self.dim]
        covered: set[Simplex] = set()
        for s in top:
            for k in range(len(s)):
                covered.update(combinations(s, k + 1))
        return all(s in covered for level in self._simplices for s in level)

    def __repr__(self) -> str:
        counts = ", ".join(str(self.count(k)) for k in range(self.dim + 1))
        return f"SimplicialComplex(dim={self.dim}, counts=[{counts}])"
