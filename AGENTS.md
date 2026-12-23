# AGENTS.md

Guidance for AI coding agents working in this repository.

## What Phi is

Phi is a Python library that makes physics machine-readable. A physical system is declared through its **fields**; the equation of motion, units, forces, symmetries, conserved quantities and gauge-invariant content are **derived and verified**, never declared. Everything that depends on a choice of description (chart, frame, gauge, units, mesh) is tagged and kept apart from the physics. Worlds serialize to an intermediate representation (IR) and to tokens for machine-learning models.

The design documents are the source of truth for intent:
- `docs/design/point_particle.md`: the first construction (one particle in external fields).
- `docs/design/geometry_topology.md`: domains, simplicial complexes, homology, Whitney forms.
- `docs/design/particle_systems.md`: many particles, interactions, constraints, rigid bodies, in stages.
- `docs/design/language.md`: the language itself: kernel and definitions, types, categorical foundation, IR, descriptors and layers, tokenization.

## Layout

| Path | Contents |
| :--- | :--- |
| `phi/core` | Choices of description (descriptions, transitions, atlases), rigid motions, units and dimensional analysis, structured refusals |
| `phi/geometry` | Domains as signed distance functions; CSG |
| `phi/topology` | Simplicial complexes, chains/cochains, homology, Whitney map, Hodge star, mass matrices, harmonic forms, meshes |
| `phi/particle` | The point-particle construction: world, fields and kernel couplings, library of definitions, theory, symmetries, gauge-invariant content, trajectories |
| `phi/mechanics` | Manifold formulation: phase space, Lagrangian and Hamiltonian descriptors, Legendre map, Poisson brackets; exact decisions (`exact`), jumps and switches (`surfaces`, `branches`) |
| `phi/system` | Particle systems in external fields and in interaction (`interactions`), centre-of-mass split and closure (`reduction`), who interacts with whom (`graph`), the law of a bond (`bond`): couplings per particle, inferred species, totals, permutation check, documents |
| `phi/body` | Rigid bodies: `shapes`, `body` (joining, identity, symmetry), `orientation` (charts of SO(3)), `theory`, `motion`, `symmetry`, `document` |
| `phi/relativity` | `spacetime` (metric, group, contraction), `orbit` (free particles), `world` (charge in a field), `motion`, `symmetry`, `limit`, `document` |
| `phi/ir` | Typed expression language (`expr`), definitions as data (`definitions`), IR documents (`document`) |
| `phi/tokens` | Structure tokens (closed kernel vocabulary) and decoration tokens; declared and invariant views |
| `phi/cat` | Categories, functors, natural transformations with law checks |
| `phi/viz` | Figures (matplotlib) in one consistent style |
| `phi/tokenizer` | PhiTok v0.1, superseded, kept for reference only |
| `examples/` | Runnable tours: `particle_tour.py`, `system_tour.py`, `two_body_tour.py`, `topology_gallery.py`, `preview_geometry.py` |
| `tests/` | pytest suite |

## Commands

```bash
pip install -e ".[dev]"
pytest -m "not slow"     # quick run, ~30 s
pytest                   # full run, includes symbolic re-derivation of whole worlds
python examples/particle_tour.py
python examples/topology_gallery.py   # regenerates docs/figures/
```

## Conventions

- **Derive, don't declare.** New features should compute what they report (symmetries, conserved quantities, units) and test it, not accept it as input.
- **New physics enters as definitions.** Add a `phi.ir.definitions.Definition` (data: typed parameters, fields as IR expressions in X and T, one of the kernel couplings) to `phi/particle/library.py`. Changing the kernel (expression operations, the four couplings, the vocabulary) needs a design reason recorded in `docs/design/language.md`.
- **Fields live on space.** Field expressions use the field point `X` and time `T`, never the particle's `q` or `v`. Positions are points: write `X - ORIGIN` or `X - center`, never dot a point.
- **Descriptors are tagged.** Anything that depends on the frame origin, the chart, the gauge or the mesh must carry that dependence; models see invariants (`encode(doc, "invariant")`).
- **Design decisions belong to the author.** Propose, argue and show consequences, but ask before adopting a high-level choice. Repairs that change no concept can go ahead.
- **Two things are different when some physics can distinguish them**, also physics that the world at hand does not contain. Things that no physics can tell apart are the same, however they were described.
- **The vector, not its components.** Invariant statements about two particles are statements about Δr.
- **Refuse with a reason.** New code raises `phi.core.refusal.Refusal` with a kind, a place, a rule and, when possible, a remedy. A refusal is never a negative answer.
- **No tolerance, and no sampling, on exact questions.** Conserved, symmetric, closed, equal: ask whether the formula vanishes with `phi.mechanics.exact.Generic`, never whether values are small. For genuinely approximate answers, compare with the size of the data, never with 1, and report the error.
- **Test a limit where it should be good**, not only where the difference is easy to see: with the real c, everyday speeds, ordinary sizes.
- **Every claimed identity is tested.** Stokes, functor laws, naturality, gauge invariance, balance laws and lossless round trips all have tests; keep it that way.
- **Figures** use `phi.viz.style` (fixed categorical order, diverging map for signed data, recessive axes). Render and inspect a figure before committing it.
- **Numerical tolerances** that guard symbolic or SDF-based computations are documented next to where they are set; do not tighten or loosen them without measuring.
- **Labels are descriptors.** Particle indices must not leak into the invariant view; group by species and use the normal form of the interaction graph.
- **Public repository.** Keep personal information out of tracked files.
