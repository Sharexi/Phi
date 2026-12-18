"""Progressive test suite for Phi's geometric domains.

Run one challenge at a time:
    pytest -k TestDomainBase
    pytest -k TestInterval
    pytest -k TestBox2D
    pytest -k TestDisk
    pytest -k TestCSGDifference
    pytest -k TestCSGUnionIntersection
"""

from __future__ import annotations

import numpy as np
import pytest

from phi.geometry import Box2D, Difference, Disk, Domain, Intersection, Interval, Union, ensure_points


# ----------------------------------------------------------------------
# Sanity tests for the pre-built base utilities (passes immediately!)
# ----------------------------------------------------------------------


class TestDomainBase:
    def test_ensure_points_1d(self) -> None:
        assert ensure_points([0.1, 0.5, 0.9], dim=1).shape == (3, 1)
        assert ensure_points(0.5, dim=1).shape == (1, 1)

    def test_ensure_points_2d(self) -> None:
        assert ensure_points([1.0, 2.0], dim=2).shape == (1, 2)
        assert ensure_points([[0.0, 0.0], [1.0, 1.0]], dim=2).shape == (2, 2)

    def test_ensure_points_rejects_wrong_dim(self) -> None:
        with pytest.raises(ValueError):
            ensure_points([[0.0, 0.0, 0.0]], dim=2)


# ----------------------------------------------------------------------
# Challenge 1: Interval (1D)
# ----------------------------------------------------------------------


class TestInterval:
    def test_validation_and_bounds(self) -> None:
        seg = Interval(-1.0, 3.0)
        assert seg.dim == 1
        assert seg.bounds() == ((-1.0, 3.0),)
        assert seg.boundary_names() == ("left", "right")

        with pytest.raises(ValueError):
            Interval(2.0, 2.0)
        with pytest.raises(ValueError):
            Interval(5.0, 1.0)

    def test_sdf_and_contains(self) -> None:
        seg = Interval(0.0, 4.0)
        pts = np.array([[-1.0], [0.0], [2.0], [4.0], [6.5]])
        expected = np.array([1.0, 0.0, -2.0, 0.0, 2.5])
        np.testing.assert_allclose(seg.sdf(pts), expected)
        np.testing.assert_array_equal(seg.contains(pts), [False, True, True, True, False])

    def test_sampling_and_ir(self) -> None:
        rng = np.random.default_rng(42)
        seg = Interval(1.0, 5.0)

        interior = seg.sample_interior(200, rng=rng)
        assert interior.shape == (200, 1)
        assert np.all((interior > 1.0) & (interior < 5.0))

        left = seg.sample_boundary(10, name="left", rng=rng)
        right = seg.sample_boundary(10, name="right", rng=rng)
        both = seg.sample_boundary(50, name=None, rng=rng)
        assert left.shape == (10, 1) and np.allclose(left, 1.0)
        assert right.shape == (10, 1) and np.allclose(right, 5.0)
        assert both.shape == (50, 1)
        assert np.all(np.isclose(both, 1.0) | np.isclose(both, 5.0))

        with pytest.raises(ValueError):
            seg.sample_boundary(5, name="middle")

        assert seg.to_ir_dict() == {"type": "Interval", "dim": 1, "a": 1.0, "b": 5.0}


# ----------------------------------------------------------------------
# Challenge 2: Box2D
# ----------------------------------------------------------------------


class TestBox2D:
    def test_validation_and_bounds(self) -> None:
        box = Box2D((0.0, 2.0), (-1.0, 3.0))
        assert box.dim == 2
        assert box.bounds() == ((0.0, 2.0), (-1.0, 3.0))
        assert box.boundary_names() == ("left", "right", "bottom", "top")

        with pytest.raises(ValueError):
            Box2D((2.0, 1.0), (0.0, 1.0))
        with pytest.raises(ValueError):
            Box2D((0.0, 1.0), (1.0, 1.0))

    def test_sdf_interior_edge_and_corner(self) -> None:
        box = Box2D((0.0, 2.0), (0.0, 4.0))
        pts = np.array([
            [1.0, 2.0],   # center -> nearest wall is 1.0 away -> -1.0
            [0.0, 2.0],   # on left wall -> 0.0
            [3.0, 2.0],   # outside right wall by 1.0 -> +1.0
            [5.0, 8.0],   # outside top-right corner by (3, 4) -> +5.0!
        ])
        expected = np.array([-1.0, 0.0, 1.0, 5.0])
        np.testing.assert_allclose(box.sdf(pts), expected)

    def test_normals_via_sdf(self) -> None:
        box = Box2D((0.0, 2.0), (0.0, 2.0))
        pts = np.array([[0.0, 1.0], [2.0, 1.0], [1.0, 0.0], [1.0, 2.0]])
        expected = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]])
        np.testing.assert_allclose(box.normal(pts), expected, atol=1e-5)

    def test_sampling_and_ir(self) -> None:
        rng = np.random.default_rng(42)
        box = Box2D((0.0, 4.0), (0.0, 1.0))

        interior = box.sample_interior(500, rng=rng)
        assert interior.shape == (500, 2)
        assert np.all(box.sdf(interior) < 0.0)

        top = box.sample_boundary(40, name="top", rng=rng)
        assert top.shape == (40, 2)
        np.testing.assert_allclose(top[:, 1], 1.0)
        assert np.all((top[:, 0] >= 0.0) & (top[:, 0] <= 4.0))

        # Full boundary sampling should put ~80% of points on top/bottom (len 4+4=8 vs 1+1=2)
        all_b = box.sample_boundary(2000, name=None, rng=rng)
        assert all_b.shape == (2000, 2)
        np.testing.assert_allclose(box.sdf(all_b), 0.0, atol=1e-12)
        on_horiz = np.isclose(all_b[:, 1], 0.0) | np.isclose(all_b[:, 1], 1.0)
        assert 0.74 < np.mean(on_horiz) < 0.86, "Boundary sampling should be proportional to edge length"

        with pytest.raises(ValueError):
            box.sample_boundary(10, name="diagonal")

        assert box.to_ir_dict() == {
            "type": "Box2D",
            "dim": 2,
            "x_range": [0.0, 4.0],
            "y_range": [0.0, 1.0],
        }


# ----------------------------------------------------------------------
# Challenge 3: Disk (2D)
# ----------------------------------------------------------------------


class TestDisk:
    def test_validation_and_bounds(self) -> None:
        disk = Disk((1.0, -2.0), radius=0.5)
        assert disk.dim == 2
        assert disk.bounds() == ((0.5, 1.5), (-2.5, -1.5))
        assert disk.boundary_names() == ("circle",)

        with pytest.raises(ValueError):
            Disk((0.0, 0.0), radius=0.0)
        with pytest.raises(ValueError):
            Disk((0.0, 0.0), radius=-1.0)

    def test_sdf_and_normals(self) -> None:
        disk = Disk((1.0, 1.0), radius=2.0)
        pts = np.array([
            [1.0, 1.0],   # center -> -2.0
            [3.0, 1.0],   # on boundary -> 0.0
            [4.0, 5.0],   # distance 5 from center -> +3.0
        ])
        np.testing.assert_allclose(disk.sdf(pts), [-2.0, 0.0, 3.0])
        np.testing.assert_allclose(disk.normal([[3.0, 1.0]]), [[1.0, 0.0]], atol=1e-5)

    def test_area_uniform_sampling_and_ir(self) -> None:
        rng = np.random.default_rng(123)
        disk = Disk((0.0, 0.0), radius=2.0)

        interior = disk.sample_interior(4000, rng=rng)
        assert interior.shape == (4000, 2)
        radii = np.linalg.norm(interior, axis=1)
        assert np.all(radii <= 2.0)
        # For area-uniform disk sampling, fraction inside r < R/2 is (1/2)^2 = 0.25!
        # (Linear r sampling would wrongly give ~0.50.)
        frac_inner = np.mean(radii < 1.0)
        assert 0.21 < frac_inner < 0.29, (
            f"Expected ~0.25 of points inside half-radius (area-uniform), got {frac_inner:.3f}. "
            "Hint: use r = radius * np.sqrt(u)!"
        )

        boundary = disk.sample_boundary(200, name="circle", rng=rng)
        assert boundary.shape == (200, 2)
        np.testing.assert_allclose(disk.sdf(boundary), 0.0, atol=1e-12)

        with pytest.raises(ValueError):
            disk.sample_boundary(10, name="top")

        assert disk.to_ir_dict() == {
            "type": "Disk",
            "dim": 2,
            "center": [0.0, 0.0],
            "radius": 2.0,
        }


# ----------------------------------------------------------------------
# Challenge 4: CSG Difference (Flow Past a Cylinder!)
# ----------------------------------------------------------------------


class TestCSGDifference:
    def test_operator_and_sdf(self) -> None:
        box = Box2D((0.0, 4.0), (0.0, 1.0))
        cyl = Disk((1.0, 0.5), radius=0.2)
        channel = box - cyl

        assert isinstance(channel, Difference)
        assert channel.dim == 2
        assert channel.bounds() == box.bounds()
        assert channel.boundary_names() == (
            "left:left",
            "left:right",
            "left:bottom",
            "left:top",
            "right:circle",
        )

        # Center of cylinder is now OUTSIDE the channel!
        assert channel.sdf([[1.0, 0.5]])[0] > 0.0
        # Open channel downstream is INSIDE
        assert channel.sdf([[3.0, 0.5]])[0] < 0.0
        # Cylinder wall is ON the boundary
        np.testing.assert_allclose(channel.sdf([[1.2, 0.5]]), [0.0], atol=1e-12)

    def test_dim_mismatch_raises(self) -> None:
        with pytest.raises(ValueError):
            _ = Box2D((0, 1), (0, 1)) - Interval(0, 1)

    def test_interior_and_boundary_sampling(self) -> None:
        rng = np.random.default_rng(7)
        channel = Box2D((0.0, 4.0), (0.0, 1.0)) - Disk((1.0, 0.5), radius=0.2)

        # Interior comes for FREE from Domain.sample_interior!
        interior = channel.sample_interior(500, rng=rng)
        assert interior.shape == (500, 2)
        assert np.all(channel.sdf(interior) < 0.0)

        # Cylinder wall boundary
        wall = channel.sample_boundary(100, name="right:circle", rng=rng)
        assert wall.shape == (100, 2)
        np.testing.assert_allclose(channel.sdf(wall), 0.0, atol=1e-9)

        # Partial cut test: notch cut out of the top edge
        notched = Box2D((0.0, 2.0), (0.0, 1.0)) - Disk((1.0, 1.0), radius=0.3)
        top_edge = notched.sample_boundary(100, name="left:top", rng=rng)
        assert top_edge.shape == (100, 2)
        # No point on the surviving top edge may lie inside the cut-out notch!
        assert np.all(np.abs(top_edge[:, 0] - 1.0) >= 0.3 - 1e-9)

        ir = channel.to_ir_dict()
        assert ir["type"] == "Difference"
        assert ir["left"]["type"] == "Box2D"
        assert ir["right"]["type"] == "Disk"


# ----------------------------------------------------------------------
# Bonus Challenge 5: CSG Union & Intersection
# ----------------------------------------------------------------------


class TestCSGUnionIntersection:
    def test_union_l_shape(self) -> None:
        a = Box2D((0.0, 2.0), (0.0, 1.0))
        b = Box2D((0.0, 1.0), (0.0, 2.0))
        l_shape = a | b

        assert isinstance(l_shape, Union)
        assert l_shape.bounds() == ((0.0, 2.0), (0.0, 2.0))
        assert l_shape.contains([[1.5, 0.5]])[0]
        assert l_shape.contains([[0.5, 1.5]])[0]
        assert not l_shape.contains([[1.5, 1.5]])[0]

    def test_intersection_lens(self) -> None:
        d1 = Disk((-0.5, 0.0), radius=1.0)
        d2 = Disk((0.5, 0.0), radius=1.0)
        lens = d1 & d2

        assert isinstance(lens, Intersection)
        assert lens.contains([[0.0, 0.0]])[0]
        assert not lens.contains([[-1.0, 0.0]])[0]
        assert not lens.contains([[1.0, 0.0]])[0]
