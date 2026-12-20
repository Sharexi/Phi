"""The complete gauge-invariant content of the electromagnetic potential.

The potentials (φ, A) are the primitive, but they are written in a gauge, a
choice of description. What a model may be shown is what survives every gauge
change. For an abelian potential that is:

- the field strength F, i.e. E = −∇φ − ∂ₜA and B = ∇ × A, and
- the holonomies ∮_γ A around a basis γ₁, ..., γₙ of the first homology of
  the particle's domain.

Field strengths alone are not enough. Around a thin solenoid (`FluxTube`) the
domain has a hole, B vanishes everywhere the particle can go, and yet ∮A = Φ.
Classically the particle feels nothing; quantum mechanically the phase
qΦ/ħ is observable (the Aharonov–Bohm effect). The invariant representation
keeps that information, and it can only do so because the domain's topology
is part of the signature.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import sympy as sp

from phi.particle.theory import Theory
from phi.topology.builders import grid_mesh
from phi.topology.chains import Chain
from phi.topology.homology import homology
from phi.topology.mesh import Mesh

HBAR = 1.054571817e-34  # J·s


@dataclass(frozen=True, eq=False)
class GaugeInvariantContent:
    """Field strengths and holonomies of a theory's electromagnetic potential.

    Attributes:
        electric_field: E, symbolic.
        magnetic_field: B, symbolic (one component in 2D).
        betti: Betti numbers of the meshed domain, or None for all of space.
        mesh: The mesh of the domain used for the cycles, or None.
        cycles: A basis of H₁ of the domain, as integer 1-cycles on `mesh`.
        holonomies: ∮ A · dl around each cycle, in Wb (T·m²), at time `t`.
        t: The time the potential was evaluated at.
    """

    electric_field: sp.Matrix
    magnetic_field: sp.Matrix
    betti: tuple[int, ...] | None
    mesh: Mesh | None
    cycles: tuple[Chain, ...]
    holonomies: np.ndarray
    t: float

    @property
    def h1(self) -> tuple[Chain, ...]:
        """The H₁ cycles (same as `cycles`), so the content can be drawn like a homology."""
        return self.cycles

    def phases(self, charge: float) -> np.ndarray:
        """Quantum phases q ∮A / ħ (mod 2π) seen by a particle of the given charge in C."""
        return np.mod(charge * self.holonomies / HBAR, 2 * np.pi)

    def __str__(self) -> str:
        lines = [
            f"E = {list(self.electric_field)}",
            f"B = {list(self.magnetic_field)}",
        ]
        if self.betti is None:
            lines.append("Domain: all of space (no non-contractible loops, no holonomies).")
        else:
            lines.append(f"Domain Betti numbers: {self.betti}")
            for i, h in enumerate(self.holonomies, 1):
                lines.append(f"  holonomy around generator {i}: ∮A·dl = {h:.6g} Wb")
        return "\n".join(lines)


def _vector_field(theory: Theory, expr: sp.Matrix, t: float) -> Any:
    """Compile a vector expression of (t, q) into f(points) -> vectors, shape (m, dim)."""
    sig = theory.sig
    compiled = sp.lambdify((sig.t, *sig.q), list(sig.substitute(expr)), modules="numpy")

    def f(points: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(points, dtype=float))
        comps = compiled(t, *pts.T)
        return np.column_stack([np.broadcast_to(np.asarray(c, dtype=float), pts.shape[:1]) for c in comps])

    return f


def line_integral(mesh: Mesh, chain: Chain, field: Any, samples: int = 8) -> float:
    """∫_c field · dl along a 1-chain, with Gauss–Legendre quadrature on each edge."""
    if chain.k != 1:
        raise ValueError("line_integral needs a 1-chain.")
    s, w = np.polynomial.legendre.leggauss(samples)
    s, w = 0.5 * (s + 1.0), 0.5 * w
    pts = mesh.world_vertices
    edges = mesh.complex.simplices(1)
    total = 0.0
    for i in np.flatnonzero(np.abs(chain.coefficients) > 1e-12):
        a, b = edges[i]
        p, q = pts[a], pts[b]
        xs = p + np.outer(s, q - p)
        total += chain.coefficients[i] * float(w @ (field(xs) @ (q - p)))
    return total


def gauge_invariant_content(theory: Theory, resolution: int = 60, t: float = 0.0) -> GaugeInvariantContent:
    """Compute E, B and the holonomies of A on a basis of H₁ of the domain.

    Args:
        theory: The theory. Its signature's domain decides the loops.
        resolution: Grid resolution for meshing the domain (2D domains).
        t: Time at which A is evaluated for the holonomies.
    """
    E, B = theory.electric_field, theory.magnetic_field
    domain = theory.sig.domain
    if domain is None:
        return GaugeInvariantContent(E, B, None, None, (), np.zeros(0), t)
    if domain.dim != 2:
        raise NotImplementedError("Holonomies are computed on 2D domains for now.")
    mesh = grid_mesh(domain, resolution)
    H = homology(mesh.complex)
    _, A = theory._potentials()
    field = _vector_field(theory, A, t)
    hol = np.array([line_integral(mesh, z, field) for z in H.h1])
    return GaugeInvariantContent(E, B, H.betti, mesh, H.h1, hol, t)
