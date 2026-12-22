"""Two-body reduction: render docs/figures/two_body_reduction.png.

Two masses attract each other through the gravitational field they produce.
Phi derives the pair force, splits the motion by the kinetic metric, and
finds that the relative motion is that of one particle with the reduced mass.
The figure compares the two, integrated independently.

Run:
    python examples/two_body_tour.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from phi.core.units import Q  # noqa: E402
from phi.particle import NewtonianGravity, Problem, World  # noqa: E402
from phi.system import MutualGravity, System, split_centre_of_mass  # noqa: E402
from phi.viz import style as S  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "docs" / "figures"


def main() -> None:
    s = System(3)
    s.particle(Q(1.0, "kg"))
    s.particle(Q(3.0, "kg"))
    s.add(MutualGravity(Q(1.0, "m^3/(kg s^2)")))
    th = s.theory()
    split = split_centre_of_mass(th)
    print(split)
    print("third law:", th.third_law())
    print("reduced mass:", split.reduced_mass)

    r0, u0 = np.array([1.5, 0, 0]), np.array([0, 1.2, 0])  # relative position and velocity
    drift = np.array([0.12, 0.05, 0])
    pair = Problem(th, [0.75 * r0, -0.25 * r0], [drift + 0.75 * u0, drift - 0.25 * u0]).solve(12, 12000)
    a, b = pair.particle(0)[0], pair.particle(1)[0]
    centre = (a + 3 * b) / 4

    w = World(3)
    w.particle(Q(0.75, "kg"))
    w.add(NewtonianGravity(Q(4.0, "m^3/s^2"), Q([0, 0, 0], "m")))
    single = Problem(w.theory(), r0, u0).solve(12, 12000).q
    print("largest difference:", np.abs((a - b) - single).max(), "m")

    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.6), facecolor=S.SURFACE)
    for ax in (left, right):
        ax.set_facecolor(S.SURFACE)
        ax.set_aspect("equal", adjustable="datalim")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("x  [m]")
        ax.set_ylabel("y  [m]")
    for q, color, label in ((a, S.CATEGORICAL[0], "m = 1 kg"), (b, S.CATEGORICAL[1], "m = 3 kg")):
        left.plot(q[:, 0], q[:, 1], lw=1.6, color=color, label=label)
        left.scatter(*q[-1, :2], s=40, color=color, edgecolor=S.SURFACE, linewidth=1.5, zorder=5)
    left.plot(centre[:, 0], centre[:, 1], lw=1.4, ls="--", color=S.TEXT_PRIMARY, label="centre of mass")
    left.set_title("Two bodies", loc="left", fontsize=11, color=S.TEXT_PRIMARY)
    rel = a - b
    right.plot(rel[:, 0], rel[:, 1], lw=1.8, color=S.CATEGORICAL[0], label="relative position of the pair")
    right.scatter(single[::400, 0], single[::400, 1], s=26, facecolor=S.SURFACE, edgecolor=S.CATEGORICAL[1],
                  linewidth=1.6, zorder=5, label="one particle, reduced mass 0.75 kg")
    right.scatter(0, 0, marker="+", s=60, color=S.TEXT_PRIMARY, linewidth=1.5, label="centre of force")
    right.set_title("The internal motion", loc="left", fontsize=11, color=S.TEXT_PRIMARY)
    for ax in (left, right):
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=3 if ax is left else 1,
                  fontsize=8.5, labelcolor=S.TEXT_PRIMARY)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "two_body_reduction.png", dpi=160, bbox_inches="tight", facecolor=S.SURFACE)
    plt.close(fig)
    print("wrote", OUT / "two_body_reduction.png")


if __name__ == "__main__":
    main()
