"""Basic shapes of rigid bodies: ball, box, cylinder.

A shape knows its volume, its second moments, its form factor (the Fourier
transform of its indicator function, which determines it completely) and the
inequalities that say when a point is inside. Each is written in the shape's
own frame: centred on its centre, a cylinder along z.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import j1

from phi.core.refusal import refuse
from phi.core.units import LENGTH, Quantity


def _length(name: str, q: Quantity, shape: tuple[int, ...] = ()) -> np.ndarray:
    if not isinstance(q, Quantity) or q.dimension != LENGTH or q.shape != shape:
        raise refuse("malformed", name, "must be a length" + (f" with {shape[0]} components" if shape else ""), found=str(q))
    if not (np.isfinite(q.value).all() and (q.value > 0).all()):
        raise refuse("malformed", name, "must be positive and finite", found=q.value.tolist())
    return q.value


def _sinc(x: float) -> float:
    return float(np.sinc(x / np.pi))


class Shape:
    """A solid, convex shape in its own frame."""

    volume: float
    #: ∫ y yᵀ over the volume, a diagonal matrix in this frame.
    second_moment: np.ndarray
    #: Radius of the smallest ball about the centre that holds the shape.
    reach: float
    #: Its smallest length.
    fineness: float
    #: Directions that belong to the shape itself.
    axes: tuple[tuple[float, float, float], ...] = ()

    def form(self, k: np.ndarray) -> float:
        """∫ e^{−ik·y} over the volume (real, since the shape is symmetric about its centre)."""
        raise NotImplementedError

    def outside(self, y: np.ndarray) -> np.ndarray:
        """Convex functions, all ≤ 0 inside and all < 0 in the interior."""
        raise NotImplementedError

    def to_data(self) -> dict[str, Any]:
        raise NotImplementedError


@dataclass(frozen=True, eq=False)
class Ball(Shape):
    """A solid ball."""

    radius: Quantity

    def __post_init__(self) -> None:
        r = float(_length("radius", self.radius))
        volume = 4 / 3 * np.pi * r**3
        self.__dict__.update(r=r, volume=volume, second_moment=np.eye(3) * volume * r**2 / 5, reach=r, fineness=r)

    def form(self, k: np.ndarray) -> float:
        s = float(np.linalg.norm(k)) * self.r
        f = 1 - s**2 / 10 + s**4 / 280 if s < 1e-2 else 3 * (np.sin(s) - s * np.cos(s)) / s**3
        return self.volume * f

    def outside(self, y: np.ndarray) -> np.ndarray:
        return np.array([np.linalg.norm(y) - self.r])

    def to_data(self) -> dict[str, Any]:
        return {"type": "Ball", "radius": self.r}


@dataclass(frozen=True, eq=False)
class Box(Shape):
    """A solid box with the given edges along its axes."""

    edges: Quantity
    axes = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

    def __post_init__(self) -> None:
        a = _length("edges", self.edges, (3,))
        volume = float(np.prod(a))
        self.__dict__.update(a=a, volume=volume, second_moment=np.diag(volume * a**2 / 12),
                             reach=float(np.linalg.norm(a)) / 2, fineness=float(a.min()))

    def form(self, k: np.ndarray) -> float:
        return self.volume * float(np.prod([_sinc(x) for x in k * self.a / 2]))

    def outside(self, y: np.ndarray) -> np.ndarray:
        return np.concatenate([y - self.a / 2, -y - self.a / 2])

    def to_data(self) -> dict[str, Any]:
        return {"type": "Box", "edges": self.a.tolist()}


@dataclass(frozen=True, eq=False)
class Cylinder(Shape):
    """A solid cylinder along its z axis."""

    radius: Quantity
    height: Quantity
    axes = ((0.0, 0.0, 1.0),)

    def __post_init__(self) -> None:
        r, h = float(_length("radius", self.radius)), float(_length("height", self.height))
        volume = np.pi * r**2 * h
        self.__dict__.update(r=r, h=h, volume=volume, reach=float(np.hypot(r, h / 2)), fineness=min(r, h),
                             second_moment=np.diag(volume * np.array([r**2 / 4, r**2 / 4, h**2 / 12])))

    def form(self, k: np.ndarray) -> float:
        s = float(np.hypot(k[0], k[1])) * self.r
        round_part = 1 - s**2 / 8 if s < 1e-4 else 2 * float(j1(s)) / s
        return self.volume * round_part * _sinc(float(k[2]) * self.h / 2)

    def outside(self, y: np.ndarray) -> np.ndarray:
        return np.array([np.hypot(y[0], y[1]) - self.r, y[2] - self.h / 2, -y[2] - self.h / 2])

    def to_data(self) -> dict[str, Any]:
        return {"type": "Cylinder", "radius": self.r, "height": self.h}


def shape_from_data(d: dict[str, Any]) -> Shape:
    def m(x: float | Sequence[float]) -> Quantity:
        return Quantity(np.asarray(x, dtype=float), LENGTH)

    kinds = {"Ball": lambda: Ball(m(d["radius"])), "Box": lambda: Box(m(d["edges"])),
             "Cylinder": lambda: Cylinder(m(d["radius"]), m(d["height"]))}
    if d.get("type") not in kinds:
        raise refuse("unsupported", "shape", "must be a known shape", expected=sorted(kinds), found=d.get("type"))
    return kinds[d["type"]]()
