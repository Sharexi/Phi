"""Classical mechanics on configuration manifolds: Lagrangian and Hamiltonian descriptors.

See `docs/design/particle_systems.md` §2.4.
"""

from phi.mechanics.core import Hamiltonian, Lagrangian, PhaseSpace, grad, poisson

__all__ = ["Hamiltonian", "Lagrangian", "PhaseSpace", "grad", "poisson"]
