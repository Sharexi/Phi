"""Smoke tests for the visualization module (headless)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from phi.core.units import Q  # noqa: E402
from phi.geometry import Box2D, Disk  # noqa: E402
from phi.particle import NewtonianGravity, Problem, World, symmetries  # noqa: E402
from phi.topology import Cochain, annulus, circle, grid_mesh, homology, torus  # noqa: E402
from phi.topology.whitney import de_rham_1, whitney_field, whitney_mass_1  # noqa: E402
from phi.viz import (  # noqa: E402
    plot_chain,
    plot_cochain,
    plot_conserved,
    plot_domain,
    plot_field,
    plot_homology,
    plot_mesh,
    plot_trajectory,
    series_style,
)
from phi.viz.style import CATEGORICAL, DIVERGING, MAX_COLORED, norm_for  # noqa: E402


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


class TestStyle:
    def test_series_colours_are_fixed_and_capped(self) -> None:
        assert series_style(0)["color"] == CATEGORICAL[0]
        assert series_style(MAX_COLORED)["color"] == CATEGORICAL[0]
        assert series_style(MAX_COLORED)["linestyle"] != series_style(0)["linestyle"]

    def test_signed_values_get_a_centred_diverging_map(self) -> None:
        cmap, norm = norm_for(np.array([-1.0, 3.0]))
        assert cmap is DIVERGING
        assert norm(0.0) == pytest.approx(0.5)


class TestTopologyFigures:
    def test_mesh_2d_and_3d(self) -> None:
        assert plot_mesh(annulus()).figure is not None
        assert plot_mesh(torus()).name == "3d"
        assert plot_mesh(circle()).figure is not None

    def test_homology_figure_draws_every_generator(self) -> None:
        m = grid_mesh(Box2D((0, 4), (0, 2)) - Disk((1, 1), 0.4) - Disk((3, 1), 0.4), 30)
        ax = plot_homology(m, homology(m.complex))
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert labels == ["z₁", "z₂"]

    def test_cochains_in_every_degree(self) -> None:
        m = annulus()
        X = m.complex
        rng = np.random.default_rng(0)
        for k in range(3):
            plot_cochain(m, Cochain(X, k, rng.normal(size=X.count(k))))
        plot_cochain(m, Cochain(X, 1, rng.normal(size=X.count(1))), as_field=False)
        plot_cochain(torus(), Cochain(torus().complex, 2, np.ones(torus().complex.count(2))))

    def test_field_needs_a_2d_triangle_mesh(self) -> None:
        with pytest.raises(ValueError):
            plot_field(circle(), Cochain(circle().complex, 1, np.ones(32)))

    def test_chain(self) -> None:
        m = annulus()
        z = homology(m.complex).h1[0]
        ax = plot_chain(m, z, label="z")
        assert ax.collections


class TestWhitney:
    def test_whitney_reproduces_constant_gradients(self) -> None:
        m = annulus()
        f = Cochain(m.complex, 0, m.vertices @ np.array([2.0, -1.0]))
        _, v = whitney_field(m, f.d())
        assert np.allclose(v, [2.0, -1.0])

    def test_de_rham_then_whitney_is_identity_on_constant_fields(self) -> None:
        m = annulus()
        w = de_rham_1(m, lambda x: np.tile([0.3, 0.7], (len(x), 1)))
        _, v = whitney_field(m, w)
        assert np.allclose(v, [0.3, 0.7])

    @pytest.mark.parametrize("n_r, n_theta, tol", [(8, 64, 0.07), (16, 128, 0.04)])
    def test_harmonic_annulus_field_is_the_aharonov_bohm_potential(self, n_r, n_theta, tol) -> None:
        """With the Whitney mass matrix, the harmonic form converges to dθ / 2π, i.e. |A| = 1/(2πr)."""
        m = annulus(r_inner=0.4, r_outer=1.0, n_r=n_r, n_theta=n_theta)
        (w,) = homology(m.complex).harmonic_dual(whitney_mass_1(m))
        c, v = whitney_field(m, w)
        r = np.linalg.norm(c, axis=1)
        speed = np.linalg.norm(v, axis=1)
        assert np.max(np.abs(np.sum(v * c, axis=1)) / r / speed) < tol
        assert np.allclose(speed * 2 * np.pi * r, 1.0, atol=tol)


class TestPhysicsFigures:
    def test_domain_trajectory_and_conserved(self) -> None:
        plot_domain(Box2D((0, 2), (0, 1)) - Disk((1, 0.5), 0.2))
        w = World(2)
        w.particle(Q(1.0, "kg"))
        w.add(NewtonianGravity(Q(1.0, "m^3/s^2"), Q([0, 0], "m")))
        th = w.theory()
        traj = Problem(th, [1, 0], [0, 1.1]).solve(2.0, steps=200)
        plot_trajectory(traj)
        fig = plot_conserved(traj, symmetries(th).conserved)
        assert len([a for a in fig.axes if a.get_visible()]) == 2


class TestNewFigures:
    def test_balance_plot_and_holonomy_notes(self) -> None:
        from phi.particle import FluxTube, Medium, gauge_invariant_content
        from phi.viz import plot_balance

        w = World(2)
        w.particle(Q(1.0, "kg"))
        w.add(NewtonianGravity(Q(1.0, "m^3/s^2"), Q([0, 0], "m"))).add(Medium(Q(0.05, "kg/s")))
        th = w.theory()
        traj = Problem(th, [1, 0], [0, 1]).solve(1.0, steps=200)
        ax = plot_balance(traj, th.angular_momentum()[0], th.torque()[0], "L", "τ", unit="kg·m²/s")
        assert len(ax.get_lines()) == 3  # zero line, L, ∫τ

        ab = World(2, domain=Box2D((-3, 3), (-2, 2)) - Disk((-1.2, 0), 0.5))
        ab.particle(Q(1.0, "kg"), Q(1.0, "C"))
        ab.add(FluxTube(Q(2.0, "Wb"), Q([-1.2, 0], "m")))
        content = gauge_invariant_content(ab.theory(), resolution=30)
        ax = plot_homology(content.mesh, content, notes=[f"{h:+.1f} Wb" for h in content.holonomies])
        assert ax.get_legend() is None
        assert any("Wb" in t.get_text() for t in ax.texts)
