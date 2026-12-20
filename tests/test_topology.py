"""Tests for simplicial complexes, chains, cochains and homology."""

from __future__ import annotations

import numpy as np
import pytest

from phi.geometry import Box2D, Disk
from phi.topology import (
    Chain,
    Cochain,
    Pose,
    SimplicialComplex,
    annulus,
    betti_numbers,
    circle,
    disk,
    grid_mesh,
    homology,
    rectangle,
    sphere,
    torus,
)

STANDARD = {
    "circle": (circle(), (1, 1)),
    "disk": (disk(), (1, 0, 0)),
    "rectangle": (rectangle(), (1, 0, 0)),
    "annulus": (annulus(), (1, 1, 0)),
    "sphere": (sphere(), (1, 0, 1)),
    "torus": (torus(), (1, 2, 1)),
}


class TestComplex:
    def test_faces_are_added(self) -> None:
        X = SimplicialComplex([(0, 1, 2)])
        assert [X.count(k) for k in range(3)] == [3, 3, 1]
        assert X.simplices(1) == [(0, 1), (0, 2), (1, 2)]

    def test_boundary_of_a_triangle(self) -> None:
        X = SimplicialComplex([(0, 1, 2)])
        # ∂(0,1,2) = (1,2) − (0,2) + (0,1)
        assert X.boundary(2).toarray().ravel().tolist() == [1, -1, 1]

    @pytest.mark.parametrize("name", list(STANDARD))
    def test_boundary_of_boundary_is_zero(self, name: str) -> None:
        X = STANDARD[name][0].complex
        for k in range(1, X.dim):
            assert abs(X.boundary(k) @ X.boundary(k + 1)).max() == 0

    def test_invalid_simplices(self) -> None:
        with pytest.raises(ValueError):
            SimplicialComplex([(0, 0, 1)])
        with pytest.raises(ValueError):
            SimplicialComplex([])

    def test_boundary_complex(self) -> None:
        assert disk().complex.boundary_complex is not None
        assert sphere().complex.boundary_complex is None
        b = annulus(n_theta=16).complex.boundary_complex
        assert betti_numbers(b) == (2, 2)  # two circles


class TestChainsAndStokes:
    def test_chain_from_simplices_respects_orientation(self) -> None:
        X = SimplicialComplex([(0, 1, 2)])
        c = Chain.from_simplices(X, [(1, 0)])
        assert c.coefficients.tolist() == [-1.0, 0.0, 0.0]

    def test_boundary_of_a_boundary_chain(self) -> None:
        X = disk().complex
        c = Chain(X, 2, np.ones(X.count(2)))
        assert c.boundary().is_cycle()

    @pytest.mark.parametrize("name", ["disk", "annulus", "torus"])
    def test_stokes_holds_exactly(self, name: str) -> None:
        X = STANDARD[name][0].complex
        rng = np.random.default_rng(0)
        for k in range(X.dim):
            omega = Cochain(X, k, rng.normal(size=X.count(k)))
            c = Chain(X, k + 1, rng.integers(-3, 4, size=X.count(k + 1)))
            assert omega.d()(c) == pytest.approx(omega(c.boundary()), abs=1e-9)

    def test_d_squared_is_zero(self) -> None:
        X = torus().complex
        f = Cochain(X, 0, np.random.default_rng(1).normal(size=X.count(0)))
        assert np.allclose(f.d().d().values, 0.0)

    def test_degree_mismatch(self) -> None:
        X = disk().complex
        with pytest.raises(ValueError):
            Cochain.zero(X, 1)(Chain(X, 2, np.ones(X.count(2))))


class TestHomology:
    @pytest.mark.parametrize("name", list(STANDARD))
    def test_betti_numbers_of_standard_spaces(self, name: str) -> None:
        mesh, expected = STANDARD[name]
        H = homology(mesh.complex)
        assert H.betti == expected
        assert sum((-1) ** k * b for k, b in enumerate(H.betti)) == mesh.complex.euler_characteristic

    @pytest.mark.parametrize("name", list(STANDARD))
    def test_h1_basis_is_made_of_integer_cycles(self, name: str) -> None:
        H = homology(STANDARD[name][0].complex)
        assert len(H.h1) == H.betti[1]
        for z in H.h1:
            assert z.is_cycle()
            assert np.allclose(z.coefficients, np.round(z.coefficients))

    def test_disconnected_complex(self) -> None:
        X = SimplicialComplex([(0, 1), (1, 2), (2, 0), (3, 4)])
        H = homology(X)
        assert H.betti == (2, 1)
        assert H.components == ((0, 1, 2), (3, 4))

    def test_carving_holes_creates_h1_generators(self) -> None:
        box = Box2D((0, 4), (0, 2))
        assert homology(grid_mesh(box, 20).complex).betti == (1, 0, 0)
        one = box - Disk((1, 1), 0.4)
        assert homology(grid_mesh(one, 40).complex).betti == (1, 1, 0)
        two = one - Disk((3, 1), 0.4)
        assert homology(grid_mesh(two, 40).complex).betti == (1, 2, 0)


class TestCohomology:
    def test_dual_basis_has_unit_periods_and_is_closed(self) -> None:
        H = homology(grid_mesh(Box2D((0, 4), (0, 2)) - Disk((1, 1), 0.4) - Disk((3, 1), 0.4), 40).complex)
        P = np.array([H.periods(w) for w in H.h1_dual])
        assert np.allclose(P, np.eye(2), atol=1e-8)

    def test_dual_basis_is_orthogonal_to_exact_cochains(self) -> None:
        X = annulus().complex
        H = homology(X)
        (w,) = H.h1_dual
        d0 = X.coboundary(0)
        assert np.allclose(d0.T @ w.values, 0.0, atol=1e-8)  # co-closed: harmonic

    def test_periods_ignore_exact_parts(self) -> None:
        X = torus().complex
        H = homology(X)
        f = Cochain(X, 0, np.random.default_rng(2).normal(size=X.count(0)))
        omega = 2.0 * H.h1_dual[0] - 0.5 * H.h1_dual[1] + f.d()
        assert np.allclose(H.periods(omega), [2.0, -0.5], atol=1e-8)

    def test_periods_need_a_closed_cochain(self) -> None:
        X = annulus().complex
        H = homology(X)
        with pytest.raises(ValueError):
            H.periods(Cochain(X, 1, np.random.default_rng(3).normal(size=X.count(1))))


class TestMeshPose:
    def test_rigid_motion_changes_only_the_pose(self) -> None:
        m = annulus()
        c, s = np.cos(0.8), np.sin(0.8)
        moved = m.moved(Pose(np.array([[c, -s], [s, c]]), np.array([3.0, -1.0])))
        assert moved.complex is m.complex
        assert np.allclose(moved.vertices, m.vertices)
        assert not np.allclose(moved.world_vertices, m.world_vertices)
        assert np.allclose(moved.volumes(1), m.volumes(1))
        assert np.allclose(moved.volumes(2), m.volumes(2))

    def test_areas_add_up(self) -> None:
        assert rectangle(5, 3, (0, 2), (0, 1)).volumes(2).sum() == pytest.approx(2.0)


class TestHarmonicForms:
    def test_harmonic_dual_keeps_periods_and_is_m_orthogonal_to_exact_forms(self) -> None:
        from phi.topology import whitney_mass_1

        m = grid_mesh(Box2D((0, 4), (0, 2)) - Disk((1, 1), 0.4) - Disk((3, 1), 0.4), 30)
        H = homology(m.complex)
        M = whitney_mass_1(m)
        d0 = m.complex.coboundary(0)
        for i, w in enumerate(H.harmonic_dual(M)):
            assert w.is_closed(atol=1e-9)
            assert np.allclose(H.periods(w), np.eye(2)[i], atol=1e-9)
            assert np.allclose(d0.T @ (M @ w.values), 0.0, atol=1e-9)

    def test_whitney_mass_matrix_is_symmetric_positive_definite(self) -> None:
        from phi.topology import whitney_mass_1

        M = whitney_mass_1(annulus(n_r=3, n_theta=12)).toarray()
        assert np.allclose(M, M.T)
        assert np.linalg.eigvalsh(M).min() > 0

    def test_whitney_mass_integrates_constant_fields_exactly(self) -> None:
        from phi.topology import de_rham_1, whitney_mass_1

        m = rectangle(6, 4, (0, 3), (0, 2))
        a, b = np.array([1.0, 2.0]), np.array([-0.5, 0.25])
        wa = de_rham_1(m, lambda x: np.tile(a, (len(x), 1)))
        wb = de_rham_1(m, lambda x: np.tile(b, (len(x), 1)))
        assert wa.values @ (whitney_mass_1(m) @ wb.values) == pytest.approx(6.0 * a @ b)
