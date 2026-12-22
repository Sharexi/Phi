"""Particle systems in external fields: render docs/figures/system_penning.png.

Three charges in a planar Penning-like trap (uniform magnetic field plus a
harmonic trap): two identical light positive charges and one heavy negative
charge. Species are inferred; the symmetries are computed on the whole
configuration manifold.

Run:
    python examples/system_tour.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from phi.core.units import Q  # noqa: E402
from phi.particle import HarmonicTrap, Problem, UniformMagnetic, symmetries  # noqa: E402
from phi.system import System  # noqa: E402
from phi.viz import plot_system, title  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "docs" / "figures"


def main() -> None:
    s = System(2)
    s.particle(Q(1.0, "kg"), Q(1.0, "C"))
    s.particle(Q(1.0, "kg"), Q(1.0, "C"))
    s.particle(Q(4.0, "kg"), Q(-1.0, "C"))
    s.add(UniformMagnetic(Q(3.0, "T"))).add(HarmonicTrap(Q(1.0, "N/m"), Q([0, 0], "m")))
    th = s.theory()
    report = symmetries(th)
    print(report)

    traj = Problem(th, [[1.0, 0], [-0.4, 0.6], [0, -1.2]], [[0, 0.8], [0.5, 0], [0.3, 0]]).solve(40, 16000)
    drift = np.ptp(traj.evaluate(th.energy_function))
    print("energy drift", drift)

    ax = plot_system(traj, s.species(), ["m = 1 kg, q = +1 C  (×2)", "m = 4 kg, q = −1 C"])
    title(ax, "Three charges in a planar Penning-like trap",
          "Species inferred from couplings; conserved: energy, canonical angular momentum")
    OUT.mkdir(parents=True, exist_ok=True)
    ax.figure.savefig(OUT / "system_penning.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(ax.figure)
    print("wrote", OUT / "system_penning.png")


if __name__ == "__main__":
    main()
