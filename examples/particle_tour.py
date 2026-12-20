"""A tour of the point-particle construction.

Run:
    python examples/particle_tour.py

A charged particle in uniform gravity and a uniform magnetic field. Nothing
below is declared by hand: the equation of motion, the units check, the
symmetries and the conserved quantities are all derived.
"""

import numpy as np
import sympy as sp

from phi.core import Description
from phi.core.units import Q
from phi.particle import GAUGE, Problem, UniformGravity, UniformMagnetic, World, symmetries


def main() -> None:
    world = World(3)
    world.particle(mass=Q(1.0, "kg"), charge=Q(2.0, "C"))
    world.add(UniformGravity(Q([0, 0, -9.81], "m/s^2")))
    world.add(UniformMagnetic(Q([0, 0, 0.5], "T")))
    theory = world.theory()

    print("Lagrangian:")
    print("  L =", theory.lagrangian)
    print("\nDerived equation of motion:")
    for axis, a in zip("xyz", theory.acceleration):
        print(f"  {axis}'' = {a}")

    print("\n" + str(theory.check_units()))

    print("\nForce of each field (derived, gauge-free):")
    for name, F in theory.forces.items():
        print(f"  {name}: {list(F)}")
    print("Angular momentum about the origin: L =", list(theory.angular_momentum()))
    print("Torque about the origin:           τ =", list(theory.torque()))
    print("Power of the magnetic force:", theory.power(next(n for n in theory.forces if "magnetic" in n)))

    print("\n" + str(symmetries(theory)))

    # The same field in another gauge gives the same dynamics.
    landau = UniformMagnetic(Q([0, 0, 0.5], "T")).gauge_transform(
        lambda q, t, p: p["B"][2] * q[0] * q[1] / 2, Description(GAUGE, "landau")
    )
    other = World(3)
    other.particle(mass=Q(1.0, "kg"), charge=Q(2.0, "C"))
    other.add(UniformGravity(Q([0, 0, -9.81], "m/s^2"))).add(landau)
    same = sp.simplify(other.theory().acceleration - theory.acceleration) == sp.zeros(3, 1)
    print(f"\nSymmetric gauge and Landau gauge give the same dynamics: {same}")

    # A trajectory, and the energy along it.
    traj = Problem(theory, q0=[0, 0, 0], v0=[1, 0, 5]).solve(t1=2.0, steps=2000)
    energy = traj.evaluate(theory.energy_function)
    print(f"Final position after 2 s: {np.round(traj.q[-1], 4)}")
    print(f"Energy drift along the trajectory: {np.ptp(energy):.2e} J")


if __name__ == "__main__":
    main()
