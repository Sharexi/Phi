# Phi

**Phi is a physics framework, as universal as possible, for machines to interact with.**

It makes physics machine-readable. A physical system is described by its fields, and everything else (the equation of motion, the units check, the symmetries, the conserved quantities) is derived and verified, not declared.

The long-term goal is a representation of physics that a model can work with directly: laws, symmetries and states as structured objects, with the parts that depend on a choice of description (coordinates, frame, gauge, mesh) kept explicit and separate from the physics itself.

Version 0.1 built the first construction end to end: **one Newtonian point particle in external fields**. Work since then adds the **topology layer** (simplicial complexes, chains, cochains, homology, harmonic forms), a **visualization module**, worlds as data and as tokens, and **systems of interacting particles**.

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

## Topology from the geometry

Domains built by CSG get a combinatorial face, and their topology is computed, never declared. Carving two disks out of a box produces two independent loops:

![Homology of a box with two holes](docs/figures/homology_two_holes.png)

From the homology, the dual cohomology basis follows, and with the metric inner product of Whitney forms each class gets its harmonic representative. On an annulus, asking only for a flat potential with holonomy 1 around the hole returns the Aharonov–Bohm potential A = dθ/2π, |A| = 1/(2πr), converging at first order as the mesh is refined:

![A flat U(1) potential on an annulus](docs/figures/aharonov_bohm_annulus.png)

```python
from phi.geometry import Box2D, Disk
from phi.topology import grid_mesh, homology, whitney_mass_1
from phi.viz import plot_homology, plot_cochain

mesh = grid_mesh(Box2D((0, 4), (0, 2)) - Disk((1, 1), 0.45) - Disk((3, 1), 0.45), 48)
H = homology(mesh.complex)            # Betti numbers (1, 2, 0), explicit integer cycles
omega = H.harmonic_dual(whitney_mass_1(mesh))
plot_homology(mesh, H)
plot_cochain(mesh, omega[0])           # drawn as the vector field of its Whitney form
```

All figures are produced by `examples/topology_gallery.py`.

## The particle meets the topology

The region a particle lives in is part of its world's signature. Its topology decides which loops cannot be contracted, and so what the gauge-invariant content of the electromagnetic potential is: the field strengths **and** the holonomies ∮A around the domain's loops. Next to two thin solenoids, E and B vanish everywhere the particle can go, the particle feels no force, and yet the holonomies carry the enclosed fluxes, unchanged by any gauge transformation:

![Aharonov–Bohm data of two flux tubes](docs/figures/flux_tubes_holonomy.png)

```python
from phi.particle import World, FluxTube, gauge_invariant_content

world = World(2, domain=Box2D((-3, 3), (-2, 2)) - Disk((-1.2, 0), 0.5) - Disk((1.2, 0), 0.5))
world.particle(Q(1.0, "kg"), Q(1.0, "C"))
world.add(FluxTube(Q(2.0, "Wb"), Q([-1.2, 0], "m"))).add(FluxTube(Q(-0.5, "Wb"), Q([1.2, 0], "m")))
print(gauge_invariant_content(world.theory()))   # E = 0, B = 0, holonomies ±2 Wb and ±0.5 Wb
```

The domain also breaks symmetries: a free particle in a box keeps only time translation, in an annulus it keeps the rotation about the annulus' centre. And the mechanics of the point particle is complete: the force of each field (derived, e.g. the Lorentz force from the potentials), power, angular momentum about any point and torque, with dL/dt = τ and dT/dt = P verified symbolically and along trajectories:

![Angular momentum balance](docs/figures/angular_momentum_balance.png)

## The world as data

A world is made of **fields** (objects on space, such as a gravitational potential Φ_g or the electromagnetic potentials φ and A) and a particle that meets them through one of four **kernel couplings** (gravitational, potential, electromagnetic, drag). Every named field is a **definition** written as data in Phi's own typed expression language, so new physics enters without changing the code: a Yukawa potential defined in a few lines of data runs through units, forces, symmetries and documents like any built-in. A whole world is data too: a JSON document with what was **declared** (signature and domain, particle, fields) and what was **derived** (equation of motion, forces, symmetries, conserved quantities, holonomies), each with its provenance. Loading a document rebuilds the world; `verify` re-derives everything and checks the derived blocks.

```python
from phi.ir.document import to_document, from_document, verify, dumps, loads

doc = to_document(world, derive=True)
text = dumps(doc)                    # plain JSON
assert all(verify(loads(text)).values())
world_again = from_document(loads(text))
```

## Tokens for models

A document becomes **structure tokens** over a closed kernel vocabulary (no physics names: definitions, parameters and numbers are referenced by position) plus **decorations** (every number that is data, with its dimension and scale). There are two views. The **declared** view is lossless and includes descriptors such as potentials with their gauge tags. The **invariant** view, meant for models, carries only gauge-free content: forces, symmetries, conserved quantities and holonomies. The same world written in two different gauges gives identical invariant tokens.

```python
from phi.tokens import encode, decode

stream = encode(doc, "invariant")      # stream.tokens, stream.decorations
ids = stream.ids()                      # integer ids in the kernel vocabulary
world_again = from_document(decode(encode(doc, "declared")))
```

## Many particles

A `System` holds any number of particles in shared external fields, formulated on the configuration manifold from the start: the kinetic metric is read off the Lagrangian, the Hamiltonian follows by the Legendre map, and Poisson brackets are available on phase space. The symmetry engine acts on the whole system, and every conserved charge it finds is checked twice: along the equation of motion, and by confirming that its Poisson flow reproduces the symmetry it came from. Particle labels are descriptors: **species** (particles with equal couplings) are inferred, the dynamics is checked to commute with relabeling inside a species, and the invariant tokens describe species as sets, so renumbering identical particles leaves them unchanged.

```python
from phi.system import System
from phi.particle import HarmonicTrap, UniformMagnetic, Problem, symmetries

s = System(2)
s.particle(Q(1.0, "kg"), Q(1.0, "C")); s.particle(Q(1.0, "kg"), Q(1.0, "C")); s.particle(Q(4.0, "kg"), Q(-1.0, "C"))
s.add(UniformMagnetic(Q(3.0, "T"))).add(HarmonicTrap(Q(1.0, "N/m"), Q([0, 0], "m")))
th = s.theory()
s.species()            # [(0, 1), (2,)]
symmetries(th)         # time translation, rotation; energy and canonical angular momentum
th.hamiltonian         # Σ (pᵢ − qᵢAᵢ)²/2mᵢ + Σ ½k|xᵢ − x₀|²
```

![Three charges in a planar Penning-like trap](docs/figures/system_penning.png)

### Interactions

Particles act on each other through the fields they produce. For gravity and electrostatics only the field equation is declared, −∇²u = κρ; Phi derives its Green's function, integrates the field out, and obtains the pair force. Declared pair potentials (springs, Lennard-Jones, your own) are admitted too, and marked as such. What follows is derived: Newton's third law, the ten Galilei charges of an isolated system, and the split into the motion of the whole and the internal motion, with the reduced mass read off the kinetic metric.

```python
from phi.system import MutualGravity, System, split_centre_of_mass

s = System(3)
s.particle(Q(1.0, "kg")); s.particle(Q(3.0, "kg"))
s.add(MutualGravity(Q(1.0, "m^3/(kg s^2)")))
th = s.theory()
th.third_law()                     # {'mutual gravity': {'weak': True, 'strong': True}}
split = split_centre_of_mass(th)   # both parts close: each has its own dynamics
split.reduced_mass                 # m_1*m_2/(m_1 + m_2)
```

![Two bodies, and the reduced particle that reproduces their relative motion](docs/figures/two_body_reduction.png)

Interactions act between every two particles, or between chosen pairs, as in `Spring(k, L).between((0, 1), (1, 2))`. Phi reads who interacts with whom in a normal form, so the same world written or numbered differently gives the same invariant tokens (the law of each bond is written in the vector Δr between the two particles, never in its components), while a ring of six equal masses and two separate triangles, alike particle by particle, do not.

The split is not always possible, and Phi says when it is not. In a uniform magnetic field, for instance, the centre of mass has its own dynamics only if all particles share the same q/m (Kohn's theorem).

### Rigid bodies

A body is a distribution of mass: balls, boxes and cylinders, each with its density, joined rigidly. Mass, centre, inertia and the symmetry of the shape are derived, and so are Euler's equations, directly on the rotations rather than on angles.

```python
from phi.body import *

brick = Body(Part(Box(Q([0.1, 0.2, 0.3], "m")), Q(1000.0, "kg/m^3")))
th = BodyWorld(brick).theory()
th.angular_acceleration            # Euler's equations
print(body_symmetries(th))         # each charge checked along the motion and by its Poisson flow
BodyProblem(th, BodyState(omega=[1e-4, 5.0, 0.0])).solve(20.0)   # the middle axis is unstable
```

Two bodies are the same if no physics can tell them apart: a box equals its two halves joined, while a ball and a cube of equal mass and inertia, which move alike in a uniform field, are different. A field acts on every element of the body, exactly for potentials at most quadratic in position. Bodies do not touch anything yet: contact, friction and rods come later.

### Special relativity

Spacetime with its metric is the primitive; the Poincaré group is derived from it. A free particle is an orbit of that group, labelled by mass and spin, and a point of the orbit is a whole motion.

```python
from phi.relativity import *

w = RelativisticWorld(3)                               # c is the speed of light unless given
w.particle(Q(9.109e-31, "kg"), Q(-1.602e-19, "C"))
w.add(UniformMagnetic(Q([0, 0, 1.0], "T")))
th = w.theory()
th.F, th.field_invariants                              # F = dA, and what all frames agree on
print(relativistic_symmetries(th))                     # the part of the Poincaré algebra that keeps F, with its charges
newtonian_limit(w)                                     # the world it tends to, with the proof
```

Newtonian mechanics is the limit c → ∞, a one-way map shown for each world. Newtonian worlds without a relativistic parent yet (gravity, action at a distance, rigid bodies) say why. See [`docs/design/relativity.md`](docs/design/relativity.md).

### Refusals

A request that cannot be honoured is refused with its reason as data: the kind of problem, where it is, the rule, what was found, and what would make it valid. A motion that runs into a singularity, or cannot reach the precision asked for, is refused with the last time that is valid. Every trajectory carries an estimate of its error.

### Walls and jumps

Walls of a domain are solid, and a potential may jump. In the classical layer a particle passes a jump if its normal motion has the energy for it, faster or slower, and is reflected if not; the law follows from the action. Symmetries take the surfaces into account.

## Design principles

1. **Fields are the primitive; forces are derived.** Conservative and gauge fields contribute to the Lagrangian, dissipative ones (a medium) contribute a generalized force, and the equation of motion follows from the Euler–Lagrange equations.
2. **Potentials, not field strengths.** Electromagnetism is written with (φ, A), as the Aharonov–Bohm effect requires. E and B are derived.
3. **One mechanism for every choice of description.** A chart, a frame, a gauge and a mesh are all descriptions with transition maps between them. Physical content is what survives every such change, and `check_invariance` tests exactly that.
4. **Derive, don't declare.** Units are declared once on symbols and inferred everywhere else. Symmetries and conserved quantities are computed.

The full reasoning is in [`docs/design/point_particle.md`](docs/design/point_particle.md) and [`docs/design/geometry_topology.md`](docs/design/geometry_topology.md). The design of the language itself (intermediate representation, categorical foundation, tokenization) is in [`docs/design/language.md`](docs/design/language.md).

## What is in the package

| Package | Contents |
| :--- | :--- |
| `phi.core` | Descriptions, transitions and atlases (frames, gauges, ...); rigid motions; dimensions, quantities and dimensional analysis of symbolic expressions |
| `phi.particle` | World (with an optional domain), particle and fields (uniform and Newtonian gravity, EM potentials with gauge transformations, flux tubes, harmonic traps, media); derived equation of motion; forces per field, power, angular momentum and torque; gauge-invariant content with holonomies; symmetries computed from dynamics and domain; conserved quantities; trajectories |
| `phi.mechanics` | The manifold formulation: phase space, Lagrangian descriptor (momentum, kinetic metric, energy function, acceleration, Legendre map), Hamiltonian descriptor (Poisson bracket, flows, generated symmetries) |
| `phi.system` | Particle systems in external fields and in interaction: pair forces derived from field equations, third law, closure of coarse descriptions, two-body reduction; per-particle couplings, inferred species, totals (momentum, centre of mass, angular momentum, force, torque), permutation check, IR documents |
| `phi.body` | Rigid bodies: shapes and their joining, derived mass distribution, identity and symmetry of bodies, orientations and their charts, dynamics on E³ × SO(3), symmetries and conserved quantities, trajectories, IR documents |
| `phi.relativity` | Flat spacetime and its derived group; free particles as coadjoint orbits; charges in electromagnetic fields, in proper time or the time of a frame; symmetries with gauge-independent charges; the Newtonian limit; IR documents |
| `phi.geometry` | Domains as signed distance functions (interval, box, disk) and CSG (union, intersection, difference) |
| `phi.topology` | Simplicial complexes with sparse boundary operators; chains and cochains with d = ∂ᵀ (Stokes exact); homology with explicit integer H₁ cycles (exact sparse reduction); dual cohomology and periods (de Rham pairing); meshes with pose; Whitney map, Hodge star, Whitney mass matrix and harmonic forms; standard meshes and a grid mesher for SDF domains |
| `phi.ir` | The intermediate representation: a typed expression language (scalars, vectors, points; dimensions; recorded dependence on origin and chart) in which every field is a definition, and JSON documents of whole worlds with declared and derived parts, provenance, and re-derivation checks |
| `phi.tokens` | Closed kernel vocabulary; structure tokens and decorations; lossless declared view and gauge-blind invariant view; structure-of-arrays packing |
| `phi.cat` | Categories, functors and natural transformations with law checks: the groupoid of descriptions (invariants as natural transformations), H₁ as a functor on simplicial maps, parallel transport as a functor on the path groupoid with gauge transformations as natural isomorphisms |
| `phi.viz` | Figures of meshes, chains, cochains (1-forms as Whitney vector fields), homology, domains, trajectories and conserved quantities, in one consistent style (needs the `viz` extra) |
| `phi.tokenizer` | PhiTok v0.1, **superseded**: it merges theory and state into one token schema. Kept for reference until tokenization is redesigned on the new IR |

## Roadmap

New layers of physics, in this order:

1. Free rigid bodies (done; tokens later).
2. Special relativity (done, version 0.1.3).
3. Statistical mechanics, and thermodynamics derived from it.
4. Electromagnetism with its own dynamics; with it, Lagrangian and Hamiltonian formulations of classical fields.
5. Fluid dynamics.

Within the existing layers (more in [`docs/design/backlog.md`](docs/design/backlog.md)):

- A boundary-fitted mesher in place of the grid mesher.
- Mayer–Vietoris attached to the CSG operations.
- Walls as dynamics (reflection at the domain boundary), and 3D domains with their holonomies.
- Non-inertial frames and curvilinear charts, with fictitious forces derived from the change of description.
- Coordinate-free forms in the invariant view; unit-blind tokens through dimensionless groups.

## For AI agents

[`AGENTS.md`](AGENTS.md) describes the layout, commands and conventions for working in the code; [`llms.txt`](llms.txt) is a short map of the repository for language models.

## Development

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest -m "not slow"     # quick run
pytest                   # full run
python examples/particle_tour.py
python examples/topology_gallery.py
python examples/preview_geometry.py
```
