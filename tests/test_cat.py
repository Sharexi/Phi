"""Law tests for the categorical layer: categories, functors, naturality."""

from __future__ import annotations

import numpy as np
import pytest

from phi.cat import (
    DescriptionGroupoid,
    H1Functor,
    Morphism,
    PathGroupoid,
    Simp,
    SimplicialMap,
    Vect,
    check_category,
    check_functor,
    check_naturality,
    factors_through_homotopy,
    gauge_transformation,
    identity_map,
    invariance_as_naturality,
    transport_functor,
)
from phi.core import FRAME, POINT, Atlas, frame, rigid_transition, rotation_2d
from phi.topology import Cochain, SimplicialComplex, annulus, circle, homology, rectangle


class TestVect:
    def test_category_laws(self) -> None:
        V = Vect()
        rng = np.random.default_rng(0)
        f, g, h = (Vect.morphism(rng.normal(size=s)) for s in [(3, 2), (4, 3), (2, 4)])
        assert check_category(V, [2, 3, 4], [(f, g, h)])

    def test_composition_must_match(self) -> None:
        with pytest.raises(ValueError):
            Vect().compose(Vect.morphism(np.eye(2)), Vect.morphism(np.eye(3)))


class TestDescriptionGroupoid:
    def _atlas(self) -> Atlas:
        a = Atlas(FRAME)
        a.add(rigid_transition(frame("lab"), frame("b"), rotation_2d(0.4), [1.0, -2.0]))
        a.add(rigid_transition(frame("b"), frame("c"), rotation_2d(-1.1), [0.5, 0.3]))
        return a

    def test_it_is_a_groupoid(self) -> None:
        atlas = self._atlas()
        samples = [np.array([0.3, 1.2]), np.array([-2.0, 0.5])]
        G = DescriptionGroupoid(atlas, POINT, samples)
        f = G.hom(frame("lab"), frame("b"))
        g = G.hom(frame("b"), frame("c"))
        h = G.hom(frame("c"), frame("lab"))
        assert check_category(G, [frame("lab"), frame("b")], [(f, g, h)])
        assert G.equal(G.compose(G.inverse(f), f), G.identity(frame("lab")))
        assert G.equal(G.compose(g, f), G.hom(frame("lab"), frame("c")))

    def test_invariants_are_natural_transformations(self) -> None:
        atlas = self._atlas()
        pairs = [np.array([[0.0, 0.0], [3.0, 4.0]]), np.array([[1.0, -1.0], [2.0, 5.0]])]
        distance = lambda p: np.linalg.norm(p[1] - p[0])
        first_coordinate = lambda p: p[0, 0]
        assert invariance_as_naturality(atlas, POINT, distance, pairs)
        assert not invariance_as_naturality(atlas, POINT, first_coordinate, pairs)


def wrap(n_source: int, n_target: int):
    """A circle of n_source vertices wrapping n_source / n_target times around one of n_target."""
    src, tgt = circle(n_source).complex, circle(n_target).complex
    return src, tgt, SimplicialMap(src, tgt, {i: i % n_target for i in range(n_source)})


class TestHomologyFunctor:
    def test_chain_maps_commute_with_the_boundary(self) -> None:
        X = annulus(n_r=2, n_theta=12).complex
        Y = annulus(n_r=1, n_theta=12).complex  # radial collapse onto the inner/outer rings
        n = 12
        f = SimplicialMap(X, Y, {v: (min(v // n, 1)) * n + v % n for v in X.vertices})
        for k in (1, 2):
            assert np.allclose(Y.boundary(k) @ f.chain_map(k), f.chain_map(k - 1) @ X.boundary(k))

    def test_wrapping_degree_is_read_off(self) -> None:
        H = H1Functor()
        _, _, f = wrap(12, 4)
        assert abs(H(Simp.morphism(f)).data[0, 0]) == pytest.approx(3.0)

    def test_functor_laws(self) -> None:
        H = H1Functor()
        a, b, f = wrap(12, 6)  # degree 2
        _, c, g = (b, circle(3).complex, SimplicialMap(b, circle(3).complex, {i: i % 3 for i in range(6)}))
        F, G = Simp.morphism(f), Simp.morphism(g)
        assert check_functor(H, [a, b, c], [(F, G)])
        assert abs(H(Simp().compose(G, F)).data[0, 0]) == pytest.approx(4.0)

    def test_inclusion_of_the_core_circle_is_an_isomorphism(self) -> None:
        A = annulus(n_r=3, n_theta=10)
        X = A.complex
        ring = SimplicialComplex([(i, (i + 1) % 10) for i in range(10)])  # the inner ring, vertices 0..9
        inc = SimplicialMap(ring, X, {i: i for i in range(10)})
        M = H1Functor()(Simp.morphism(inc)).data
        assert abs(M[0, 0]) == pytest.approx(1.0)

    def test_a_contractible_target_kills_h1(self) -> None:
        R = rectangle(3, 3).complex
        ring = SimplicialComplex([(0, 1), (1, 5), (5, 4), (4, 0)])  # boundary of one grid cell
        inc = SimplicialMap(ring, R, {v: v for v in ring.vertices})
        assert H1Functor()(Simp.morphism(inc)).data.shape == (0, 1)

    def test_identity(self) -> None:
        X = annulus(n_r=2, n_theta=8).complex
        H = H1Functor()
        assert Vect().equal(H(Simp.morphism(identity_map(X))), Vect().identity(1))


class TestTransport:
    def _setup(self):
        mesh = annulus(n_r=2, n_theta=12)
        X = mesh.complex
        (w,) = homology(X).h1_dual
        paths = PathGroupoid(X)
        return mesh, X, w, paths

    def test_transport_is_a_functor(self) -> None:
        _, X, w, paths = self._setup()
        T = transport_functor(paths, 0.7 * w)
        f = paths.path([0, 1, 2, 14])
        g = paths.path([14, 15, 3])
        assert check_functor(T, [0, 14], [(f, g)])

    def test_backtracking_cancels(self) -> None:
        _, X, w, paths = self._setup()
        T = transport_functor(paths, w)
        assert T(paths.path([0, 1, 0])).data == pytest.approx(0.0)
        assert paths.equal(paths.path([0, 1, 0]), paths.identity(0))

    def test_flat_connection_sees_only_homotopy_classes(self) -> None:
        _, X, w, paths = self._setup()
        assert factors_through_homotopy(paths, w)
        T = transport_functor(paths, w)
        around = paths.path(list(range(12)) + [0])  # once around the hole along the inner ring
        outer = paths.path([0, 12] + list(range(13, 24)) + [12, 0])  # around along the next ring
        assert T(around).data == pytest.approx(T(outer).data, abs=1e-9)
        assert abs(T(around).data) == pytest.approx(1.0, abs=1e-9)

    def test_gauge_transformation_is_a_natural_isomorphism(self) -> None:
        _, X, w, paths = self._setup()
        lam = Cochain(X, 0, np.random.default_rng(4).normal(size=X.count(0)))
        T2, eta = gauge_transformation(paths, w, lam)
        open_paths = [paths.path([0, 1, 13, 14]), paths.path([5, 17, 18, 6]), paths.path([3, 4])]
        assert check_naturality(eta, open_paths)
        loop = paths.path(list(range(12)) + [0])
        T = transport_functor(paths, w)
        assert T2(loop).data == pytest.approx(T(loop).data, abs=1e-9)  # holonomy is invariant
        assert T2(open_paths[0]).data != pytest.approx(T(open_paths[0]).data)  # open paths are not
