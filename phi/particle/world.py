"""A Newtonian world with one point particle and external fields."""

from __future__ import annotations

from dataclasses import dataclass, replace

from phi.core.description import Description
from phi.core.euclidean import frame as make_frame
from phi.core.units import CHARGE, MASS, Quantity
from phi.geometry.base import Domain
from phi.particle.fields import Field, distinct_names
from phi.particle.signature import Signature
from phi.particle.theory import Theory


@dataclass(frozen=True)
class Particle:
    """A point particle and its couplings."""

    mass: Quantity
    charge: Quantity | None = None

    def __post_init__(self) -> None:
        if self.mass.dimension != MASS or self.mass.shape != ():
            raise ValueError("mass must be a scalar quantity in kg.")
        if float(self.mass.value) <= 0:
            raise ValueError("mass must be positive.")
        if self.charge is not None and (
            self.charge.dimension != CHARGE or self.charge.shape != ()
        ):
            raise ValueError("charge must be a scalar quantity in C.")


class World:
    """One point particle in Euclidean space, acted on by external fields.

    Args:
        dim: Dimension of space (1, 2 or 3).
        frame: The (inertial) frame coordinates are expressed in.
        domain: The region the particle lives in (a `phi.geometry.Domain`), or
            None for all of space. The domain's topology decides which
            holonomies are physical, and its shape can break symmetries.
            Walls are not yet dynamical: trajectories are not reflected.
    """

    def __init__(
        self, dim: int = 3, frame: Description | None = None, domain: Domain | None = None
    ) -> None:
        if dim not in (1, 2, 3):
            raise ValueError(f"Space must have dimension 1, 2 or 3, got {dim}.")
        if domain is not None and domain.dim != dim:
            raise ValueError(f"A {domain.dim}D domain cannot hold a {dim}D world.")
        self.dim = dim
        self.frame = frame or make_frame("inertial")
        self.domain = domain
        self.fields: list[Field] = []
        self._particle: Particle | None = None

    def particle(self, mass: Quantity, charge: Quantity | None = None) -> Particle:
        """Place the particle. This world holds exactly one."""
        if self._particle is not None:
            raise ValueError("This world already has its particle.")
        self._particle = Particle(mass, charge)
        return self._particle

    def add(self, field: Field) -> World:
        """Add a field. Returns the world, so calls can be chained."""
        if not isinstance(field, Field):
            raise TypeError(f"Expected a Field, got {type(field).__name__}.")
        self.fields.append(field)
        return self

    def theory(self) -> Theory:
        """Build the symbolic theory of this world."""
        if self._particle is None:
            raise ValueError("Place the particle with World.particle(...) first.")
        sig = Signature(self.dim, self.frame, self.domain)
        m = sig.declare("m", self._particle.mass, MASS, positive=True)
        couplings = {"mass": m}
        charge = None
        if self._particle.charge is not None:
            charge = sig.declare("q", self._particle.charge, CHARGE)
            couplings["charge"] = charge
        contributions = []
        for field, name in zip(self.fields, distinct_names(f.name for f in self.fields)):
            need = field.couples_through
            if need is not None and need not in couplings:
                raise ValueError(
                    f"{field.name} couples through the particle's {need}, "
                    f"which was not given."
                )
            contributions.append(replace(field.contribute(sig, couplings), name=name))
        return Theory(sig, m, charge, contributions)
