# Phi

**Phi makes physics machine-readable.** A physical system is described by its fields, and everything else (the equation of motion, the units check, the symmetries, the conserved quantities) is derived and verified, not declared.

The long-term goal is a representation of physics that a model can work with directly: laws, symmetries and states as structured objects, with the parts that depend on a choice of description (coordinates, frame, gauge, mesh) kept explicit and separate from the physics itself.

Version 0.1 builds the first construction end to end: **one Newtonian point particle in external fields**.

## Example

```python
from phi.core.units import Q
from phi.particle import World, UniformGravity, UniformMagnetic, Problem, symmetries

world = World(3)
world.particle(mass=Q(1.0, "kg"), charge=Q(2.0, "C"))
world.add(UniformGravity(Q([0, 0, -9.81], "m/s^2")))
world.add(UniformMagnetic(Q([0, 0, 0.5], "T")))

theory = world.theory()
theory.acceleration      # derived from the Lagrangian: gravity + Lorentz force
theory.check_units()     # every term checked dimensionally
print(symmetries(theory))
```

```text
Continuous symmetries (6 generators):
  - time translation
  - rotation about axis (0, 0, 1) through (0, 0, 0)
  - boost along (0, 0, 1)
  - translation along (1, 0, 0)
  - translation along (0, 1, 0)
  - translation along (0, 0, 1)
Parity: broken
Time reversal (fields held fixed): broken
Conserved quantities:
  - energy: v_x**2/2 + v_y**2/2 + v_z**2/2 + 981*z/100
  - momentum along (1, 0, 0): v_x - y
  ...
```

Nothing in that report was written by hand. The symmetry algebra is computed as the subalgebra of the Galilei algebra that leaves the equation of motion invariant, and each conserved quantity is built with Noether's theorem and then checked along the dynamics. See `examples/particle_tour.py` for the full run, including a gauge change that leaves the dynamics unchanged.

## Design principles

1. **Fields are the primitive; forces are derived.** Conservative and gauge fields contribute to the Lagrangian, dissipative ones (a medium) contribute a generalized force, and the equation of motion follows from the Euler–Lagrange equations.
2. **Potentials, not field strengths.** Electromagnetism is written with (φ, A), as the Aharonov–Bohm effect requires. E and B are derived.
3. **One mechanism for every choice of description.** A chart, a frame, a gauge and a mesh are all descriptions with transition maps between them. Physical content is what survives every such change, and `check_invariance` tests exactly that.
4. **Derive, don't declare.** Units are declared once on symbols and inferred everywhere else. Symmetries and conserved quantities are computed.

The full reasoning is in [`docs/design/point_particle.md`](docs/design/point_particle.md) and [`docs/design/geometry_topology.md`](docs/design/geometry_topology.md).

## What is in 0.1

| Package | Contents |
| :--- | :--- |
| `phi.core` | Descriptions, transitions and atlases (frames, gauges, ...); rigid motions; dimensions, quantities and dimensional analysis of symbolic expressions |
| `phi.particle` | World, particle and fields (uniform and Newtonian gravity, EM potentials with gauge transformations, harmonic traps, media); derived equation of motion; computed symmetries and conserved quantities; trajectories |
| `phi.geometry` | Domains as signed distance functions (interval, box, disk) and CSG (union, intersection, difference) |
| `phi.tokenizer` | PhiTok v0.1, **superseded**: it merges theory and state into one token schema. Kept for reference until tokenization is redesigned on the new IR |

## Roadmap

- Geometry and topology: simplicial complexes alongside SDFs, forms and chains, homology, with Stokes, de Rham, Whitney and Mayer–Vietoris as explicit maps.
- Holonomies and the full gauge-invariant content of A on domains with holes.
- Non-inertial frames and curvilinear charts, with fictitious forces derived from the change of description.
- Tokenization as two projections of the IR: theory tokens and state tokens.

## Development

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
python examples/particle_tour.py
python examples/preview_geometry.py
```
