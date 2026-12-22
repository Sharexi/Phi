"""Systems of point particles: stages 1 and 2 of `docs/design/particle_systems.md`.

    >>> from phi.core.units import Q
    >>> from phi.system import System
    >>> from phi.particle import UniformGravity
    >>> s = System(3)
    >>> _ = s.particle(Q(1.0, "kg")); _ = s.particle(Q(1.0, "kg")); _ = s.particle(Q(2.0, "kg"))
    >>> _ = s.add(UniformGravity(Q([0, 0, -9.81], "m/s^2")))
    >>> s.species()
    [(0, 1), (2,)]
"""

from phi.system.graph import InteractionGraph, interaction_graph
from phi.system.interactions import Coulomb, Interaction, LennardJones, MutualGravity, PairPotential, Spring
from phi.system.reduction import CentreOfMassSplit, Closure, closure, split_centre_of_mass
from phi.system.system import System, SystemSignature, SystemTheory

__all__ = [
    "CentreOfMassSplit",
    "Closure",
    "Coulomb",
    "Interaction",
    "InteractionGraph",
    "LennardJones",
    "MutualGravity",
    "PairPotential",
    "Spring",
    "System",
    "SystemSignature",
    "SystemTheory",
    "closure",
    "interaction_graph",
    "split_centre_of_mass",
]
