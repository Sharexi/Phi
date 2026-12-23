"""The Newtonian point particle: one particle in external fields.

See `docs/design/point_particle.md`.

    >>> from phi.core.units import Q
    >>> from phi.particle import World, UniformGravity, symmetries
    >>> world = World(3)
    >>> _ = world.particle(Q(1.0, "kg"))
    >>> _ = world.add(UniformGravity(Q([0, 0, -9.81], "m/s^2")))
    >>> symmetries(world.theory()).dimension
    8
"""

from phi.particle.fields import (
    GAUGE,
    Contribution,
    ElectromagneticPotential,
    ExternalPotential,
    GravitationalPotential,
    Field,
    FluxTube,
    HarmonicTrap,
    Medium,
    NewtonianGravity,
    UniformElectric,
    UniformGravity,
    UniformMagnetic,
)
from phi.particle.gauge import GaugeInvariantContent, gauge_invariant_content, line_integral
from phi.particle.signature import Signature
from phi.particle.symmetry import ConservedQuantity, Generator, SymmetryReport, symmetries
from phi.particle.theory import Theory, UnitReport
from phi.particle.trajectory import Problem, Trajectory
from phi.particle.world import Particle, World

__all__ = [
    "GAUGE",
    "ConservedQuantity",
    "Contribution",
    "ElectromagneticPotential",
    "ExternalPotential",
    "GravitationalPotential",
    "Field",
    "FluxTube",
    "GaugeInvariantContent",
    "Generator",
    "HarmonicTrap",
    "Medium",
    "NewtonianGravity",
    "Particle",
    "Problem",
    "Signature",
    "SymmetryReport",
    "Theory",
    "Trajectory",
    "UniformElectric",
    "UniformGravity",
    "UniformMagnetic",
    "UnitReport",
    "World",
    "gauge_invariant_content",
    "line_integral",
    "symmetries",
]
