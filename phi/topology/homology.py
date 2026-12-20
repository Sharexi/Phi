"""Homology and cohomology of simplicial complexes, over a field.

Computed, never declared:

- Betti numbers βₖ = dim ker ∂ₖ − rank ∂ₖ₊₁ in every degree.
- An explicit basis of H₀ (one vertex list per connected component).
- An explicit basis of H₁ made of integer cycles: fundamental cycles of a
  spanning forest, shortest first, kept only when they are independent of the
  boundaries and of each other.
- A dual basis of H¹: closed 1-cochains ωᵢ with periods ⟨ωᵢ, zⱼ⟩ = δᵢⱼ. Each
  ωᵢ is the minimum-norm such cochain, which makes it orthogonal to every exact
  cochain (the combinatorial harmonic representative).
- The de Rham pairing: the periods of a closed 1-cochain on the H₁ basis.

Ranks and independence are decided exactly, by sparse column reduction modulo
the prime p = 2³¹ − 1. This agrees with real (rational) coefficients unless a
torsion order is divisible by p, so in practice it is homology over ℚ. Torsion
itself (as in the Klein bottle's ℤ/2) is not seen; integer homology via the
Smith normal form is a later step.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import scipy.sparse as sps
from scipy.sparse.linalg import lsqr, spsolve

from phi.topology.chains import Chain, Cochain
from phi.topology.complex import SimplicialComplex

P = 2_147_483_647  # prime modulus for exact reduction

Column = dict[int, int]


class _Reducer:
    """Incremental column reduction mod P (the standard 'low pivot' algorithm).

    Each added column is reduced against the stored ones. A column that reduces
    to zero is linearly dependent on what was added before.
    """

    def __init__(self) -> None:
        self._pivots: dict[int, Column] = {}

    def add(self, column: Column) -> bool:
        """Reduce and store `column`. Returns True if it was independent."""
        col = {r: c % P for r, c in column.items() if c % P}
        while col:
            low = max(col)
            pivot = self._pivots.get(low)
            if pivot is None:
                self._pivots[low] = col
                return True
            factor = col[low] * pow(pivot[low], P - 2, P) % P
            for r, c in pivot.items():
                v = (col.get(r, 0) - factor * c) % P
                if v:
                    col[r] = v
                else:
                    col.pop(r, None)
        return False

    @property
    def rank(self) -> int:
        return len(self._pivots)


def _columns(M: sps.csc_matrix) -> list[Column]:
    M = sps.csc_matrix(M)
    return [
        dict(zip(M.indices[M.indptr[j] : M.indptr[j + 1]].tolist(), M.data[M.indptr[j] : M.indptr[j + 1]].tolist()))
        for j in range(M.shape[1])
    ]


def _rank(M: sps.csc_matrix) -> int:
    reducer = _Reducer()
    for col in _columns(M):
        reducer.add(col)
    return reducer.rank


def betti_numbers(complex_: SimplicialComplex) -> tuple[int, ...]:
    """(β₀, β₁, ..., β_dim)."""
    ranks = [0] + [_rank(complex_.boundary(k)) for k in range(1, complex_.dim + 1)] + [0]
    return tuple(complex_.count(k) - ranks[k] - ranks[k + 1] for k in range(complex_.dim + 1))


def _spanning_forest(complex_: SimplicialComplex) -> tuple[dict[int, int | None], dict[int, int], list[int]]:
    """BFS spanning forest of the 1-skeleton: (parent, depth, roots)."""
    adjacency: dict[int, list[int]] = {v: [] for v in complex_.vertices}
    for a, b in complex_.simplices(1):
        adjacency[a].append(b)
        adjacency[b].append(a)
    parent: dict[int, int | None] = {}
    depth: dict[int, int] = {}
    roots = []
    for start in complex_.vertices:
        if start in parent:
            continue
        roots.append(start)
        parent[start], depth[start] = None, 0
        queue = deque([start])
        while queue:
            v = queue.popleft()
            for w in adjacency[v]:
                if w not in parent:
                    parent[w], depth[w] = v, depth[v] + 1
                    queue.append(w)
    return parent, depth, roots


def _fundamental_cycle(
    complex_: SimplicialComplex,
    edge: tuple[int, int],
    parent: dict[int, int | None],
    depth: dict[int, int],
) -> Column:
    """The integer cycle: edge a→b, then the tree path from b back to a."""
    a, b = edge
    col: Column = {}

    def walk(u: int, w: int) -> None:
        _, i = complex_.index((u, w))
        col[i] = col.get(i, 0) + (1 if u < w else -1)

    walk(a, b)
    up_b, up_a = [b], [a]
    x, y = b, a
    while depth[x] > depth[y]:
        x = parent[x]
        up_b.append(x)
    while depth[y] > depth[x]:
        y = parent[y]
        up_a.append(y)
    while x != y:
        x, y = parent[x], parent[y]
        up_b.append(x)
        up_a.append(y)
    path = up_b + up_a[-2::-1]  # b → ... → lca → ... → a
    for u, w in zip(path, path[1:]):
        walk(u, w)
    return {i: c for i, c in col.items() if c}


@dataclass(frozen=True, eq=False)
class Homology:
    """Computed homology of a complex.

    Attributes:
        complex: The complex.
        betti: Betti numbers (β₀, ..., β_dim).
        components: One vertex list per connected component (a basis of H₀).
        h1: A basis of H₁ as integer 1-cycles.
    """

    complex: SimplicialComplex
    betti: tuple[int, ...]
    components: tuple[tuple[int, ...], ...]
    h1: tuple[Chain, ...]

    @cached_property
    def h1_dual(self) -> tuple[Cochain, ...]:
        """Closed 1-cochains ωᵢ with ⟨ωᵢ, zⱼ⟩ = δᵢⱼ, minimum-norm for the combinatorial inner product.

        Every edge counts equally, so this representative is harmonic for the
        complex alone. For the harmonic representative of a mesh's geometry use
        `harmonic_dual(inner)` with a metric inner product, such as
        `whitney_mass_1(mesh)`.
        """
        if not self.h1:
            return ()
        X = self.complex
        d1 = X.coboundary(1).astype(np.float64)
        Zt = sps.csr_matrix(np.vstack([z.coefficients for z in self.h1]))
        A = sps.vstack([d1, Zt]).tocsr()
        out = []
        for i in range(len(self.h1)):
            rhs = np.zeros(A.shape[0])
            rhs[d1.shape[0] + i] = 1.0
            w = lsqr(A, rhs, atol=1e-14, btol=1e-14, iter_lim=50 * A.shape[1])[0]
            out.append(Cochain(X, 1, w))
        return tuple(out)

    def harmonic_dual(self, inner: np.ndarray | sps.spmatrix) -> tuple[Cochain, ...]:
        """The harmonic representatives of the dual basis for a metric inner product.

        Args:
            inner: The inner product on 1-cochains: a positive vector (a diagonal
                Hodge star) or a symmetric positive definite matrix (e.g.
                `whitney_mass_1(mesh)`).

        Each ωᵢ keeps its periods ⟨ωᵢ, zⱼ⟩ = δᵢⱼ and has its exact part removed:
        ωᵢ = ω⁰ᵢ − d₀fᵢ with (d₀ᵀ M d₀) fᵢ = d₀ᵀ M ω⁰ᵢ, so it is closed and
        M-orthogonal to every exact cochain.
        """
        if not self.h1:
            return ()
        X = self.complex
        n = X.count(1)
        M = sps.diags(np.asarray(inner, dtype=float)) if np.ndim(inner) == 1 else sps.csr_matrix(inner)
        if M.shape != (n, n):
            raise ValueError(f"The inner product must act on {n} edges.")
        d0 = X.coboundary(0).astype(np.float64)
        L = (d0.T @ M @ d0).tocsr()
        keep = np.ones(X.count(0), dtype=bool)
        keep[[c[0] for c in self.components]] = False  # fix f = 0 at one vertex per component
        L_red = L[keep][:, keep].tocsc()
        out = []
        for w0 in self.h1_dual:
            rhs = d0.T @ (M @ w0.values)
            f = np.zeros(X.count(0))
            f[keep] = spsolve(L_red, rhs[keep])
            out.append(Cochain(X, 1, w0.values - d0 @ f))
        return tuple(out)

    def periods(self, omega: Cochain) -> np.ndarray:
        """The de Rham pairing: ⟨ω, zⱼ⟩ for each H₁ generator zⱼ.

        ω must be closed; its periods then depend only on its cohomology class.
        """
        if omega.k != 1 or omega.complex is not self.complex:
            raise ValueError("periods needs a 1-cochain on the same complex.")
        if not omega.is_closed(atol=1e-9):
            raise ValueError("Periods are defined for closed cochains (dω = 0).")
        return np.array([omega(z) for z in self.h1])


def homology(complex_: SimplicialComplex) -> Homology:
    """Compute Betti numbers and explicit bases of H₀ and H₁ (H¹ on demand)."""
    betti = betti_numbers(complex_)
    parent, depth, roots = _spanning_forest(complex_)

    members: dict[int, list[int]] = {r: [] for r in roots}
    for v in complex_.vertices:
        r = v
        while parent[r] is not None:
            r = parent[r]
        members[r].append(v)
    components = tuple(tuple(sorted(members[r])) for r in roots)

    h1: list[Chain] = []
    if complex_.dim >= 1 and betti[1] > 0:
        reducer = _Reducer()
        for col in _columns(complex_.boundary(2)):
            reducer.add(col)
        tree = {tuple(sorted((v, p))) for v, p in parent.items() if p is not None}
        candidates = [
            _fundamental_cycle(complex_, e, parent, depth)
            for e in complex_.simplices(1)
            if e not in tree
        ]
        candidates.sort(key=lambda z: (sum(abs(c) for c in z.values()), sorted(z)))
        n1 = complex_.count(1)
        for z in candidates:
            if reducer.add(z):
                coeffs = np.zeros(n1)
                for i, c in z.items():
                    coeffs[i] = c
                h1.append(Chain(complex_, 1, coeffs))
                if len(h1) == betti[1]:
                    break

    return Homology(complex_, betti, components, tuple(h1))
