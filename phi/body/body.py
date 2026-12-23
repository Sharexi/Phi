"""Rigid bodies: basic shapes with their densities, joined rigidly.

What is declared is a distribution of mass: parts, each a shape with a uniform
density, a place and an orientation. Mass, centre and inertia follow from it.

**When two bodies are the same.** Two things are different when some physics
can distinguish them. A ball and a box may share mass and inertia, and then
move alike in a uniform field or a linear tide, but a less uniform field pulls
them differently. So bodies are compared by their whole distribution of mass,
not by the few moments a given world happens to use. The way a body was put
together is not physics: a box, and two half boxes joined, are one body.

The comparison is exact, up to the rounding of lengths and angles. Two bodies
have the same density iff, once turned to match, their balls agree one by one,
their cylinders agree along each line as functions of the height, and their
boxes agree, for each orientation, on the grid of all their faces. The reason
is that the difference of the two densities is a sum over these groups, and no
group can cancel another:

- only the balls of one centre and radius jump across that sphere, and only the
  cylinders of one line and radius across that curved surface;
- what is left are boxes. Near an edge of its grid, a group of boxes is a
  function on four quadrants, whose mixed difference (++) − (+−) − (−+) + (−−)
  the other orientations cannot change: they add at most a step across one of
  the two planes. So every mixed difference vanishes, the group is a sum of
  functions of one coordinate each, and since it is bounded it is zero.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cached_property
from itertools import combinations
from typing import Any

import numpy as np
from scipy.optimize import minimize

from phi.body.orientation import IDENTITY, as_rotation
from phi.body.shapes import Ball, Cylinder, Shape
from phi.core.refusal import refuse
from phi.core.units import LENGTH, MASS, Quantity

DENSITY = MASS / LENGTH**3
INERTIA = MASS * LENGTH**2

#: Overlaps, gaps and lengths below this fraction of the body are rounding.
TOUCH = 1e-8
#: Lengths of two bodies that differ by less than this fraction of the body, and densities by less than this, are equal.
SAME = 1e-11
#: Second moments are equal below this fraction of the smallest moment of inertia: they are products of rounded lengths.
EQUAL = 1e-12


@dataclass(frozen=True, eq=False)
class Part:
    """A shape of uniform density, placed in the frame of the body."""

    shape: Shape
    density: Quantity
    at: Quantity = field(default_factory=lambda: Quantity(np.zeros(3), LENGTH))
    turned: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self.shape, Shape):
            raise refuse("malformed", "part", "must be a Ball, a Box or a Cylinder", found=type(self.shape).__name__)
        rho = self.density
        if not isinstance(rho, Quantity) or rho.dimension != DENSITY or rho.shape != () or not 0 < float(rho.value) < np.inf:
            raise refuse("malformed", "density", "must be a positive mass per volume", found=str(rho))
        if self.at.dimension != LENGTH or self.at.shape != (3,) or not np.isfinite(self.at.value).all():
            raise refuse("malformed", "place of a part", "must be a point with 3 coordinates", found=str(self.at))
        object.__setattr__(self, "turned", IDENTITY if self.turned is None else as_rotation(self.turned, "orientation of a part"))

    @property
    def mass(self) -> float:
        return float(self.density.value) * self.shape.volume

    def outside(self, x: np.ndarray) -> np.ndarray:
        return self.shape.outside(self.turned.T @ (x - self.at.value))


def _depth(a: Part, b: Part) -> float:
    """How far the nearest point to both is outside the worse of them: < 0 if they overlap, 0 if they touch."""
    unit = max(a.shape.reach, b.shape.reach)
    start = np.array([*((a.at.value + b.at.value) / 2), 0.0])
    best = np.inf

    def both(x: np.ndarray) -> np.ndarray:
        return np.concatenate([a.outside(x), b.outside(x)]) / unit

    middle = start[:3]
    for place in (middle, a.at.value, b.at.value, middle + 0.1 * unit * np.array([0.3, -0.5, 0.7])):
        y0 = (place - middle) / unit
        top = float(both(place).max())
        # A convex problem: every local minimum is the minimum.
        found = minimize(lambda y: y[3], np.array([*y0, top]), jac=lambda y: np.array([0, 0, 0, 1.0]), method="SLSQP",
                         constraints={"type": "ineq", "fun": lambda y: y[3] - both(middle + unit * y[:3])},
                         options={"ftol": 1e-14, "maxiter": 300})
        best = min(best, top, float(both(middle + unit * found.x[:3]).max()))
    return best * unit


@dataclass(frozen=True, eq=False)
class ShapeSymmetry:
    """The rotations about its centre that leave a body exactly as it is.

    Attributes:
        kind: "spherical" (every rotation), "axial" (every rotation about
            `axis`, and perhaps half turns that reverse it) or "finite".
        rotations: All of them if finite; if axial, one for each way to map the axis.
        axis: The axis, if axial, in the frame of the body.
    """

    kind: str
    rotations: tuple[np.ndarray, ...]
    axis: np.ndarray | None = None

    @property
    def order(self) -> float:
        return len(self.rotations) if self.kind == "finite" else np.inf

    def contains(self, R: np.ndarray, tol: float = 1e-9) -> bool:
        if self.kind == "spherical":
            return True
        if self.kind == "axial":
            return any(np.abs(R @ self.axis - S @ self.axis).max() <= tol for S in self.rotations)
        return any(np.abs(R - S).max() <= tol for S in self.rotations)


def _cancel(boxes: list[tuple[np.ndarray, float]], tol: float, small: float) -> bool:
    """Whether a sum of boxes with signed densities is zero. A box is an array of (low, high), one row per direction."""
    if not boxes:
        return True
    grid = []
    for k in range(len(boxes[0][0])):
        faces = np.sort(np.concatenate([b[k] for b, _ in boxes]))
        grid.append(faces[np.concatenate([[True], np.diff(faces) > tol])])  # faces nearer than tol are one face
    total = np.zeros([len(g) for g in grid])
    for b, rho in boxes:
        spans = [slice(*(int(np.argmin(np.abs(g - x))) for x in row)) for g, row in zip(grid, b)]
        total[tuple(spans)] += rho
    return bool(np.abs(total).max() <= small)


class Body:
    """A rigid body made of parts joined rigidly.

    Parts may touch but not overlap, since the common region would count its
    mass twice, and must hang together. The frame parts are placed in is a
    choice of description.
    """

    def __init__(self, *parts: Part) -> None:
        if not parts or not all(isinstance(p, Part) for p in parts):
            raise refuse("malformed", "body", "needs at least one part", found=[type(p).__name__ for p in parts])
        self.parts = tuple(parts)
        self.mass = sum(p.mass for p in parts)
        self.centre = sum(p.mass * p.at.value for p in parts) / self.mass
        self.reach = max(float(np.linalg.norm(p.at.value - self.centre)) + p.shape.reach for p in parts)
        fine = min(p.shape.fineness for p in parts) / self.reach
        if fine < (1e-9 if len(parts) == 1 else 1e-7):
            raise refuse("unsupported", "body", "its smallest length is lost in the rounding of the others", found=fine,
                         expected=">= 1e-9 of its size, or 1e-7 for a body with several parts")
        if min(p.mass for p in parts) < 1e-9 * self.mass:
            raise refuse("unsupported", "body", "a part this light is lost in the rounding of the others",
                         expected=">= 1e-9 of the mass", found=min(p.mass for p in parts) / self.mass)
        self._joined()

    def _joined(self) -> None:
        groups = [{i} for i in range(len(self.parts))]
        for i, j in combinations(range(len(self.parts)), 2):
            a, b = self.parts[i], self.parts[j]
            if np.linalg.norm(a.at.value - b.at.value) > a.shape.reach + b.shape.reach + TOUCH * self.reach:
                continue
            depth = _depth(a, b)
            if depth < -TOUCH * self.reach:
                raise refuse("unsupported", f"parts {i} and {j}", "parts of a body may touch but not overlap: "
                             "the common region would count its mass twice", found={"overlap_m": -depth})
            if depth <= TOUCH * self.reach:
                one, two = (next(g for g in groups if k in g) for k in (i, j))
                if one is not two:
                    groups.remove(two)
                    one |= two
        if len(groups) > 1:
            raise refuse("inconsistent", "body", "its parts must touch: nothing holds these groups together",
                         found=[sorted(g) for g in groups])

    # -- moments ---------------------------------------------------------

    def _second(self, T: np.ndarray) -> np.ndarray:
        """∫ρ y yᵀ about the centre of mass, in the frame whose axes are the columns of T."""
        S = np.zeros((3, 3))
        for p in self.parts:
            d, A = T.T @ (p.at.value - self.centre), T.T @ p.turned
            A = np.where(np.abs(A) < 1e-15, 0.0, A)
            S += float(p.density.value) * A @ p.shape.second_moment @ A.T + p.mass * np.outer(d, d)
        size = float(np.abs(S).max())
        S[(np.abs(S) < 1e-15 * size) & ~np.eye(3, dtype=bool)] = 0.0  # rounding of products that cancel
        return (S + S.T) / 2

    @cached_property
    def second_moment(self) -> np.ndarray:
        """S = ∫ρ y yᵀ about the centre of mass, in the frame of the body."""
        return self._second(IDENTITY)

    @cached_property
    def inertia(self) -> np.ndarray:
        """I = ∫ρ (y² 1 − y yᵀ) about the centre of mass, in the frame of the body."""
        S = self.second_moment
        return np.diag([S[1, 1] + S[2, 2], S[0, 0] + S[2, 2], S[0, 0] + S[1, 1]]) - (S - np.diag(np.diag(S)))

    @cached_property
    def principal(self) -> tuple[np.ndarray, np.ndarray]:
        """Principal moments in increasing order, and their axes as columns. Axes of equal moments are a choice."""
        S, axes = self._principal_second
        return np.array([S[1] + S[2], S[0] + S[2], S[0] + S[1]]), axes

    @cached_property
    def _principal_second(self) -> tuple[np.ndarray, np.ndarray]:
        """Principal second moments in decreasing order, and their axes as columns."""
        for T in (IDENTITY, *(p.turned for p in self.parts)):  # small moments survive only along the axes of the parts
            S = self._second(T)
            if not (S - np.diag(np.diag(S))).any():
                order = np.argsort(-np.diag(S), kind="stable")
                values, axes = np.diag(S)[order], T[:, order].copy()
                break
        else:
            values, axes = np.linalg.eigh(self.second_moment)
            values, axes = values[::-1], axes[:, ::-1].copy()
            self._not_too_thin(values)
        if np.linalg.det(axes) < 0:
            axes[:, 2] *= -1
        return values, axes

    @staticmethod
    def _not_too_thin(values: np.ndarray) -> None:
        if values[1] + values[2] < 1e-6 * values[0]:
            raise refuse("unsupported", "body", "it is so thin that its smallest moment of inertia is lost in rounding "
                         "in this frame", remedy="place its parts with their long side along an axis")

    @cached_property
    def free_axes(self) -> tuple[np.ndarray, ...]:
        """Axes about which turning the body does not change its inertia: none, one, or a basis of all."""
        S, axes = self._principal_second
        # What enters the motion is (S₁ − S₂)/(S₁ + S₂) and the like.
        near = [abs(S[i] - S[j]) <= EQUAL * (S[1] + S[2]) for i, j in ((0, 1), (1, 2))]
        if all(near):
            return tuple(IDENTITY)
        for close, k in zip(near, (2, 0)):
            if close:
                a = np.where(np.abs(axes[:, k]) < 1e-15, 0.0, axes[:, k])
                return (a / a[int(np.argmax(np.abs(a)))],)
        return ()

    # -- identity --------------------------------------------------------

    def transform(self, k: np.ndarray) -> complex:
        """ρ̂(k) = ∫ρ e^{−ik·y}, about the centre of mass."""
        return sum(float(p.density.value) * p.shape.form(p.turned.T @ k) * np.exp(-1j * float(k @ (p.at.value - self.centre)))
                   for p in self.parts)

    def _marks(self, size: float) -> list[tuple[str, np.ndarray]]:
        """Vectors that belong to the distribution of mass, however the body was put together.

        A ball cannot be made of other shapes, so its centre is one; boxes that
        make up a box, and cylinders that make up a cylinder, share its axes. Directions are given the length `size`.
        """
        out: list[tuple[str, np.ndarray]] = []

        def add(kind: str, v: np.ndarray) -> None:
            if np.linalg.norm(v) > SAME * size and not any(
                    k == kind and np.abs(v - w).max() <= 1e-13 * size for k, w in out):
                out.append((kind, v))

        for p in self.parts:
            d = p.at.value - self.centre
            name = type(p.shape).__name__
            if name == "Ball":
                add("Ball", d)
            for axis in p.shape.axes:
                a = p.turned @ np.array(axis)
                for s in (1, -1):
                    add(name + " axis", s * a * size)
                if name == "Cylinder":
                    add("Cylinder line", d - (d @ a) * a)
        return out

    def _equal(self, other: Body, R: np.ndarray, tol: float) -> bool:
        """Whether this body, turned by R about its centre, has the density of the other (`tol` is a length)."""
        balls: list[list] = []  # centre, radius, density
        lines: list[list] = []  # axis, foot, radius, pieces
        grids: list[list] = []  # directions, boxes
        for body, turn, sign in ((self, R, 1.0), (other, IDENTITY, -1.0)):
            for p in body.parts:
                rho = sign * float(p.density.value)
                c, T = turn @ (p.at.value - body.centre), turn @ p.turned
                if isinstance(p.shape, Ball):
                    for b in balls:
                        if np.abs(b[0] - c).max() <= tol and abs(b[1] - p.shape.r) <= tol:
                            b[2] += rho
                            break
                    else:
                        balls.append([c, p.shape.r, rho])
                elif isinstance(p.shape, Cylinder):
                    a = T[:, 2]
                    for g in lines:
                        if min(np.abs(a - g[0]).max(), np.abs(a + g[0]).max()) <= SAME and abs(g[2] - p.shape.r) <= tol \
                                and np.abs(c - (c @ g[0]) * g[0] - g[1]).max() <= tol:
                            break
                    else:
                        g = [a, c - (c @ a) * a, p.shape.r, []]
                        lines.append(g)
                    z = float(c @ g[0])
                    g[3].append((np.array([[z - p.shape.h / 2, z + p.shape.h / 2]]), rho))
                else:
                    for g in grids:
                        M = g[0].T @ T
                        order = np.argmax(np.abs(M), axis=1)
                        if sorted(order) == [0, 1, 2] and np.abs(np.abs(M) - IDENTITY[order]).max() <= SAME:
                            break
                    else:
                        g, order = [T, []], np.arange(3)
                        grids.append(g)
                    middle, half = g[0].T @ c, p.shape.a[order] / 2
                    g[1].append((np.column_stack([middle - half, middle + half]), rho))
        top = max(float(p.density.value) for b in (self, other) for p in b.parts)
        return (all(abs(b[2]) <= SAME * top for b in balls) and all(_cancel(g[3], tol, SAME * top) for g in lines)
                and all(_cancel(g[1], tol, SAME * top) for g in grids))

    def alignments(self, other: Body) -> ShapeSymmetry | None:
        """The rotations R about the centre that turn this body into the other one, or None if there are none."""
        size = max(self.reach, other.reach)
        if abs(self.mass - other.mass) > 1e-10 * self.mass:
            return None

        def fits(R: np.ndarray) -> bool:
            return self._equal(other, R, SAME * size)

        mine, theirs = self._marks(size), other._marks(size)
        if not mine:  # a ball
            return ShapeSymmetry("spherical", (IDENTITY,)) if not theirs and fits(IDENTITY) else None
        unit = [v / np.linalg.norm(v) for _, v in mine]
        spread, a, b = max(((float(np.linalg.norm(np.cross(unit[i], unit[j]))), i, j)
                            for i, j in combinations(range(len(mine)), 2)), default=(0.0, 0, 0))

        def frame(u: np.ndarray, w: np.ndarray) -> np.ndarray:
            e1 = u / np.linalg.norm(u)
            e2 = w - (w @ e1) * e1
            e2 = e2 / np.linalg.norm(e2)
            return np.column_stack([e1, e2, np.cross(e1, e2)])

        if spread < SAME:  # everything lies on one line: the body is round about it
            u = unit[0]
            side = np.eye(3)[int(np.argmin(np.abs(u)))]
            found = []
            for kind, w in theirs:
                if kind == mine[0][0] and abs(np.linalg.norm(w) - np.linalg.norm(mine[0][1])) <= 1e-8 * size:
                    other_side = np.eye(3)[int(np.argmin(np.abs(w)))]
                    R = frame(w, other_side) @ frame(u, side).T
                    if fits(R) and not any(np.abs((R - S) @ u).max() < 1e-7 for S in found):
                        found.append(R)
            return ShapeSymmetry("axial", tuple(found), u) if found else None

        (ka, va), (kb, vb) = mine[a], mine[b]
        found = []
        for kc, vc in theirs:
            if kc != ka or abs(np.linalg.norm(vc) - np.linalg.norm(va)) > 1e-8 * size:
                continue
            for kd, vd in theirs:
                if kd == kb and abs(np.linalg.norm(vd) - np.linalg.norm(vb)) <= 1e-8 * size \
                        and abs(vc @ vd - va @ vb) <= 1e-8 * size**2:
                    R = frame(vc, vd) @ frame(va, vb).T
                    if fits(R) and not any(np.abs(R - S).max() < 1e-7 for S in found):
                        found.append(R)
        return ShapeSymmetry("finite", tuple(found)) if found else None

    @cached_property
    def symmetry(self) -> ShapeSymmetry:
        """The rotations that leave the body as it is."""
        found = self.alignments(self)
        assert found is not None, "a body must be equal to itself"
        return found

    def same_as(self, other: Body) -> bool:
        """Whether both are the same body, up to where they are and how they were put together."""
        return self.alignments(other) is not None

    def distinguished_by(self, other: Body) -> str | None:
        """The simplest physics that tells two bodies apart, or None if nothing does."""
        if self.same_as(other):
            return None
        if abs(self.mass - other.mass) > 1e-10 * self.mass:
            return "mass: any force that does not act through gravity"
        mine, theirs = self.principal[0], other.principal[0]
        if (np.abs(mine - theirs) > 1e-10 * mine).any():
            return "moments of inertia: how it turns"
        return "higher moments of the mass: a gravitational field that varies more than linearly in space"

    def __repr__(self) -> str:
        return f"Body({', '.join(type(p.shape).__name__ for p in self.parts)}; {self.mass:g} kg)"


def same_bodies(bodies: Iterable[Body]) -> list[tuple[int, ...]]:
    """Groups of equal bodies."""
    groups: list[list[int]] = []
    items = list(bodies)
    for i, b in enumerate(items):
        for g in groups:
            if items[g[0]].same_as(b):
                g.append(i)
                break
        else:
            groups.append([i])
    return [tuple(g) for g in groups]
