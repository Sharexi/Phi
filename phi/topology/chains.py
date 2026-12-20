"""Chains, cochains (discrete forms), and the pairing between them.

A k-chain is a formal combination of oriented k-simplices; a k-cochain assigns
a number to each k-simplex and is the discrete counterpart of a k-form (its
integrals over the simplices).

    ∂ acts on chains:      ∂: Cₖ → Cₖ₋₁
    d acts on cochains:    d: Cᵏ → Cᵏ⁺¹,  with dₖ = ∂ₖ₊₁ᵀ

The pairing ⟨ω, c⟩ is integration of ω over c. Because d is the transpose of ∂,
Stokes' theorem ⟨dω, c⟩ = ⟨ω, ∂c⟩ holds exactly, by construction.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from phi.topology.complex import SimplicialComplex


def _vector(complex_: SimplicialComplex, k: int, values: Any) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.shape != (complex_.count(k),):
        raise ValueError(
            f"A {k}-(co)chain on this complex has {complex_.count(k)} entries, got {arr.shape[0]}."
        )
    return arr


@dataclass(frozen=True, eq=False)
class Chain:
    """A k-chain: coefficients on the k-simplices of a complex."""

    complex: SimplicialComplex
    k: int
    coefficients: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "coefficients", _vector(self.complex, self.k, self.coefficients))

    @classmethod
    def from_simplices(
        cls,
        complex_: SimplicialComplex,
        terms: Mapping[Sequence[int], float] | Sequence[Sequence[int]],
    ) -> Chain:
        """Build a chain from simplices given as vertex sequences.

        The order of the vertices fixes the sign: (2, 1) is −1 times (1, 2).
        A plain list of simplices gives each coefficient 1 (with that sign).
        """
        items = terms.items() if isinstance(terms, Mapping) else ((s, 1.0) for s in terms)
        coeffs: np.ndarray | None = None
        k_found = None
        for simplex, c in items:
            k, i = complex_.index(simplex)
            if k_found is None:
                k_found = k
                coeffs = np.zeros(complex_.count(k))
            elif k != k_found:
                raise ValueError("All simplices of a chain must have the same dimension.")
            coeffs[i] += c * _permutation_sign(simplex)
        if coeffs is None:
            raise ValueError("A chain needs at least one simplex.")
        return cls(complex_, k_found, coeffs)

    def boundary(self) -> Chain:
        """∂c."""
        if self.k == 0:
            raise ValueError("A 0-chain has no boundary in this complex (∂₀ = 0).")
        return Chain(self.complex, self.k - 1, self.complex.boundary(self.k) @ self.coefficients)

    def is_cycle(self, atol: float = 1e-12) -> bool:
        return self.k == 0 or bool(np.allclose(self.boundary().coefficients, 0.0, atol=atol))

    def __add__(self, other: Chain) -> Chain:
        _same(self, other)
        return Chain(self.complex, self.k, self.coefficients + other.coefficients)

    def __sub__(self, other: Chain) -> Chain:
        _same(self, other)
        return Chain(self.complex, self.k, self.coefficients - other.coefficients)

    def __mul__(self, scalar: float) -> Chain:
        return Chain(self.complex, self.k, scalar * self.coefficients)

    __rmul__ = __mul__

    def __neg__(self) -> Chain:
        return Chain(self.complex, self.k, -self.coefficients)

    def support(self) -> list[tuple[int, ...]]:
        """Simplices with non-zero coefficient."""
        simplices = self.complex.simplices(self.k)
        return [simplices[i] for i in np.flatnonzero(np.abs(self.coefficients) > 1e-12)]

    def __repr__(self) -> str:
        return f"Chain(k={self.k}, support={len(self.support())} simplices)"


@dataclass(frozen=True, eq=False)
class Cochain:
    """A k-cochain (discrete k-form): one value per k-simplex."""

    complex: SimplicialComplex
    k: int
    values: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", _vector(self.complex, self.k, self.values))

    @classmethod
    def zero(cls, complex_: SimplicialComplex, k: int) -> Cochain:
        return cls(complex_, k, np.zeros(complex_.count(k)))

    def d(self) -> Cochain:
        """The exterior derivative dω, with dₖ = ∂ₖ₊₁ᵀ."""
        return Cochain(self.complex, self.k + 1, self.complex.coboundary(self.k) @ self.values)

    def is_closed(self, atol: float = 1e-12) -> bool:
        """dω = 0."""
        return self.k == self.complex.dim or bool(np.allclose(self.d().values, 0.0, atol=atol))

    def __call__(self, chain: Chain) -> float:
        """⟨ω, c⟩: integrate ω over the chain c."""
        if chain.complex is not self.complex or chain.k != self.k:
            raise ValueError(
                f"Cannot pair a {self.k}-cochain with a {chain.k}-chain of another complex or degree."
            )
        return float(self.values @ chain.coefficients)

    def __add__(self, other: Cochain) -> Cochain:
        _same(self, other)
        return Cochain(self.complex, self.k, self.values + other.values)

    def __sub__(self, other: Cochain) -> Cochain:
        _same(self, other)
        return Cochain(self.complex, self.k, self.values - other.values)

    def __mul__(self, scalar: float) -> Cochain:
        return Cochain(self.complex, self.k, scalar * self.values)

    __rmul__ = __mul__

    def __neg__(self) -> Cochain:
        return Cochain(self.complex, self.k, -self.values)

    def __repr__(self) -> str:
        return f"Cochain(k={self.k}, n={len(self.values)})"


def _same(a: Chain | Cochain, b: Chain | Cochain) -> None:
    if a.complex is not b.complex or a.k != b.k:
        raise ValueError("Both operands must live on the same complex, in the same degree.")


def _permutation_sign(seq: Sequence[int]) -> int:
    """Sign of the permutation that sorts `seq`."""
    seq = list(seq)
    sign = 1
    for i in range(len(seq)):
        for j in range(i + 1, len(seq)):
            if seq[i] > seq[j]:
                sign = -sign
    return sign
