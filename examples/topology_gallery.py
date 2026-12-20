"""Render the topology and dynamics figures into docs/figures/.

Run:
    python examples/topology_gallery.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from phi.core.units import Q  # noqa: E402
from phi.geometry import Box2D, Disk  # noqa: E402
from phi.particle import FluxTube, Medium, NewtonianGravity, Problem, World, gauge_invariant_content, symmetries  # noqa: E402
from phi.topology import annulus, de_rham_1, grid_mesh, homology, torus, whitney_mass_1  # noqa: E402
from phi.particle.gauge import _vector_field  # noqa: E402
from phi.viz import plot_balance, plot_cochain, plot_conserved, plot_domain, plot_homology, plot_trajectory, title  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "docs" / "figures"


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def main() -> None:
    # 1. A domain with two holes, built by CSG, and its computed homology.
    domain = Box2D((0, 4), (0, 2)) - Disk((1, 1), 0.45) - Disk((3, 1), 0.45)
    mesh = grid_mesh(domain, 48)
    H = homology(mesh.complex)
    ax = plot_homology(mesh, H)
    save(ax.figure, "homology_two_holes.png")

    # 2. The harmonic representative of a cohomology class: the cochain dual to z₁.
    omega = H.harmonic_dual(whitney_mass_1(mesh))
    ax = plot_cochain(mesh, omega[0], label="|ω₁♯|")
    title(ax, "Harmonic 1-form dual to z₁", "closed, co-closed, period 1 around the first hole, 0 around the second")
    save(ax.figure, "harmonic_cochain.png")

    # 3. The torus: two independent loops.
    T = torus(n_u=36, n_v=16)
    ax = plot_homology(T, homology(T.complex))
    ax.view_init(elev=38, azim=-60)
    save(ax.figure, "homology_torus.png")

    # 4. The annulus: the flat potential of an Aharonov–Bohm configuration.
    A = annulus(r_inner=0.4, r_outer=1.0, n_r=6, n_theta=48)
    HA = homology(A.complex)
    ax = plot_cochain(A, HA.harmonic_dual(whitney_mass_1(A))[0], label="|A♯|")
    title(ax, "A flat U(1) potential on an annulus", "dA = 0 everywhere, holonomy 1 around the hole. Result: A = dθ / 2π, found from topology alone")
    save(ax.figure, "aharonov_bohm_annulus.png")

    # 5. Dynamics: a Kepler orbit and the drift of its conserved quantities.
    world = World(2)
    world.particle(Q(1.0, "kg"))
    world.add(NewtonianGravity(Q(1.0, "m^3/s^2"), Q([0, 0], "m")))
    theory = world.theory()
    traj = Problem(theory, [1, 0], [0, 1.2]).solve(15.0, steps=3000)  # one period
    ax = plot_trajectory(traj)
    ax.scatter([0], [0], marker="+", s=80, color="#191919", zorder=6)
    title(ax, "Kepler orbit", "RK4, 3000 steps")
    save(ax.figure, "kepler_orbit.png")
    save(plot_conserved(traj, symmetries(theory).conserved), "kepler_conserved.png")

    # 6. The domain itself, from its signed distance function.
    ax = plot_domain(domain)
    title(ax, "Box − Disk − Disk", "from its signed distance function")
    save(ax.figure, "domain_two_holes.png")


    # 7. A charged particle beside two flux tubes: no field where it can go, yet holonomy.
    holes = Box2D((-3, 3), (-2, 2)) - Disk((-1.2, 0), 0.5) - Disk((1.2, 0), 0.5)
    ab = World(2, domain=holes)
    ab.particle(Q(1.0, "kg"), Q(1.0, "C"))
    ab.add(FluxTube(Q(2.0, "Wb"), Q([-1.2, 0], "m"))).add(FluxTube(Q(-0.5, "Wb"), Q([1.2, 0], "m")))
    ab_theory = ab.theory()
    content = gauge_invariant_content(ab_theory, resolution=48)
    notes = [f"∮A = {h:+.2f} Wb" for h in content.holonomies]
    ax = plot_homology(content.mesh, content, notes=notes, heading="Aharonov–Bohm data of two flux tubes",
                       subtitle="E = 0 and B = 0 in the domain; the holonomies are the only gauge-invariant trace")
    save(ax.figure, "flux_tubes_holonomy.png")

    _, A_expr = ab_theory._potentials()
    A_cochain = de_rham_1(content.mesh, _vector_field(ab_theory, A_expr, 0.0))
    ax = plot_cochain(content.mesh, A_cochain, label="|A|  [T·m]")
    title(ax, "The potential A of the two tubes (azimuthal gauge)", "curl-free in the domain, so it exerts no force")
    save(ax.figure, "flux_tubes_potential.png")

    # 8. Angular momentum balance: a Kepler orbit decaying in a medium.
    decay = World(2)
    decay.particle(Q(1.0, "kg"))
    decay.add(NewtonianGravity(Q(1.0, "m^3/s^2"), Q([0, 0], "m"))).add(Medium(Q(0.05, "kg/s")))
    dt = decay.theory()
    spiral = Problem(dt, [1.0, 0.0], [0.0, 1.0]).solve(12.0, steps=6000)
    ax = plot_trajectory(spiral)
    ax.scatter([0], [0], marker="+", s=80, color="#191919", zorder=6)
    title(ax, "Orbit decaying in a medium", "gravity + linear drag")
    save(ax.figure, "decaying_orbit.png")
    ax = plot_balance(spiral, dt.angular_momentum()[0], dt.torque()[0], "L", "τ", unit="kg·m²/s")
    title(ax, "Angular momentum balance: dL/dt = τ", "torque from the medium; gravity exerts none about the centre")
    save(ax.figure, "angular_momentum_balance.png")


if __name__ == "__main__":
    main()
