"""Phi: machine-readable physics.

Subpackages:
    phi.core      Choices of description (frames, gauges, ...), units, invariance.
    phi.particle  The Newtonian point particle: fields, theory, symmetries, trajectories.
    phi.geometry  Domains as signed distance functions, with CSG.
    phi.tokenizer PhiTok v0.1, superseded and kept for reference.
"""

from phi.geometry import (
    Box2D,
    Difference,
    Disk,
    Domain,
    Intersection,
    Interval,
    Union,
)

__all__ = [
    "Box2D",
    "Difference",
    "Disk",
    "Domain",
    "Intersection",
    "Interval",
    "Union",
]

__version__ = "0.1.2"
