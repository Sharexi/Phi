"""Geometric domains, Signed Distance Functions (SDFs), and CSG operations."""

from phi.geometry.base import Domain, ensure_points
from phi.geometry.csg import Difference, Intersection, Union
from phi.geometry.primitives import Box2D, Disk, Interval
from phi.geometry.viz import render_ascii

__all__ = [
    "Box2D",
    "Difference",
    "Disk",
    "Domain",
    "Intersection",
    "Interval",
    "Union",
    "ensure_points",
    "render_ascii",
]
