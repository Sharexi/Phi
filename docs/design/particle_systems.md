# Design: Particle Systems and Rigid Bodies

**Status:** Draft. Second construction of Phi.
**Scope:** Many point particles in a Galilean world, interacting with each other and with external fields; then constrained systems; then rigid bodies. Together these close classical mechanics, roughly.

---

## 1. What carries over

Everything decided for the single particle (`point_particle.md`, `language.md`) still holds:

- Fields are the primitive; forces are derived.
- Choices of description (chart, frame, gauge, mesh, units) are tagged; physics is what survives every change of description.
- Derive, don't declare: equations of motion, units, symmetries, conserved quantities.
- New physics enters as definitions, never as kernel changes (the flexibility test).
- Descriptors and layers: in the classical layer the equations of motion are physical and the Lagrangian is a descriptor.

---

## 2. Decisions

### 2.1 External and sourced fields

A system of particles meets two kinds of field, and both are admitted:

- **External fields**, as in the single-particle construction: given functions on space and time (a uniform gravitational field, an applied magnetic field, a medium).
- **Sourced fields**, produced by the particles themselves: the gravitational potential of the masses, the electrostatic potential of the charges.

A particle couples to the total field. The external part is declared; the sourced part follows from the field equations.

### 2.2 Sourced fields are integrated out, not declared as pair forces

In a Galilean world the Newtonian gravitational and Coulomb fields have no dynamics of their own. They are constraint fields, fixed instantaneously by the sources through an elliptic equation:

    ∇²Φ_g = 4πG ρ_m,      ∇²φ = −ρ_e / ε₀,      ρ = Σᵢ (coupling)ᵢ δ(x − qᵢ)

Solving them with the Green's function of the Laplacian and substituting back gives the familiar pair interactions,

    L_int = −½ Σ_{i≠j} cᵢ cⱼ G(qᵢ, qⱼ),

with G the Green's function (∝ 1/|x − y| in 3D, ∝ log|x − y| in 2D) and c the coupling (mass or charge). So the pair interaction is **derived** from the field equation, which keeps "fields are the primitive" honest:

- **One term, two roles.** The same coupling constant makes a particle a source and a test body, so action equals reaction by construction.
- **Self-interaction** (i = j) is the familiar divergence of a point source in its own field. It is dropped explicitly and recorded in the derivation's provenance, not hidden.
- **Generic pair potentials** (a spring between two particles, a Lennard-Jones potential) are still admitted, as definitions of a pair coupling. They are not derived from a field and are marked as such.
- **Beyond the Galilean layer.** Velocity-dependent interactions between moving charges (magnetic forces, the Darwin Lagrangian) are of order v²/c² and belong to a relativistic construction. They are out of scope here, and the documentation says so.

### 2.3 Particle labels are a choice of description

For identical particles the numbering 1, 2, …, N is exactly like a gauge: no physical quantity may depend on it.

- **Species.** Two particles are identical when they have the same couplings (mass, charge, ...) and meet the same definitions. The system is a collection of species, each a multiset of particles.
- **Relabelings** are transition maps: permutations within each species. They form a groupoid of descriptions like charts and gauges, and invariants are functors out of it.
- **Models see sets.** The invariant view is permutation-invariant by construction: particles of a species are a set, not a list. The declared view may keep labels, tagged as descriptors.
- **First discrete redundancy.** This is the first place where a discrete group, rather than a continuous one, is a redundancy of the description. It is handled by the same mechanism.

### 2.4 Mechanics on manifolds, from the start

Classical mechanics is formulated on a configuration manifold from stage 1, not only when constraints make it unavoidable:

- **Configuration manifold Q with a kinetic metric g.** For N free particles, Q = ℝ³ᴺ (or a product of domains) and g is given by the masses; later Q is a constraint surface or SE(3). Positions are points of Q, velocities live in the tangent bundle TQ, momenta in the cotangent bundle T*Q. The metric is explicit, so 1-forms (∂L/∂q̇, dV, the potential A) are no longer identified with vectors behind the scenes. This resolves strain 1 of the flexibility test (`language.md` §8.1).
- **Lagrange and Hamilton are two descriptors of one physics.** L on TQ and H on T*Q are related by the Legendre transform (a fibre derivative), which is one more transition map between descriptions. In the classical layer neither function is the physics; the flow on phase space, equivalently the equations of motion, is.
- **Symmetries and charges are one object.** With the symplectic structure, a quantity C is conserved iff {C, H} = 0, and then C generates a symmetry through the Poisson bracket. The symmetry engine checks both directions: generators found from the equations of motion must have charges whose Poisson flows reproduce them.
- **Gauge on phase space.** Canonical momentum p and kinetic momentum p − eA have different types; minimal coupling is a shift on T*Q, and a gauge transformation is a canonical transformation.
- **Dissipation stays explicit.** Linear drag is not Hamiltonian. It remains a generalized force, recorded as the non-symplectic part of the vector field.

### 2.5 Constraints, handedness, jumps, bonds

Decided on 23 December 2026.

- **A rod is a primitive at this scale.** It restricts the configuration space, and its tension is derived. It is an edge of the interaction graph, of its own colour. That it is a stiff bond at a finer scale is a statement about the relation between two scales, not about this one.
- **Handedness lives in the state.** Constraints can leave a configuration space in several disconnected parts, such as the two mirror assemblies of four joined points. Which part a system is in is a discrete quantity, conserved because no motion connects them.
- **Jumps are physical, and each layer treats them by its own law.** In the classical layer a jump of a potential is solid: a particle passes if its normal motion has the energy, changing speed, and is reflected if not. Walls of a domain are the infinite case. In the quantum layer the same jump will allow tunnelling. When several contacts happen at one instant, they are resolved in every order: if all orders agree that is the answer, otherwise the motion is refused as undetermined, since classical mechanics does not fix it.
- **A bond is a statement about Δr.** What is frame independent between two particles is the vector Δr, itself and not its components. The law of a bond is F = g(|Δr|) Δr; a bond with a preferred direction names that direction as a vector of its own.

---

## 3. What should come out derived

- **Newton's third law**, from the translation invariance of the interactions.
- **Total momentum and the centre of mass**: the symmetry engine acts on all particles at once (δqᵢ = ω×qᵢ + u t + c for every i), and the boost charge is the centre-of-mass motion.
- **Total angular momentum** about any fixed point, conserved when the interactions and external fields allow.
- **The separation into centre-of-mass and internal motion**, and the two-body reduction to a single particle with the reduced mass. The system should find it, not be told.
- **Permutation symmetry** of the dynamics, checked as a discrete symmetry.

---

## 4. Constraints and configuration manifolds

Holonomic constraints (a fixed distance, a particle on a surface) restrict the configuration space. Two equivalent treatments are both descriptions:

- **Lagrange multipliers**: keep all coordinates and add the constraint forces;
- **Reduced coordinates**: describe the constrained configuration space directly.

Their agreement is a test, not an assumption.

The natural language for all of classical mechanics is a **configuration manifold Q with a kinetic metric and a potential**: L = ½ g(q̇, q̇) − V(q), plus generalized forces. A system of free particles has Q = ℝ³ᴺ with g given by the masses. This is where strain 1 of the flexibility test (`language.md` §8.1: vectors used for 1-forms, metric implicit) is resolved: the metric becomes explicit, and momenta become covectors.

---

## 5. Rigid bodies

A rigid body is a primitive at this scale. What is declared is a distribution of mass: basic shapes (ball, box, cylinder), each with a uniform density, a place and an orientation, joined rigidly. Its configuration space is E³ × SO(3), a curved manifold.

- **Mass, centre and inertia are derived** from the parts. The inertia is the kinetic metric that the mass induces on SO(3).
- **Two bodies are different when some physics can distinguish them** (`language.md` §4). A ball and a cube may share mass and inertia and move alike in a uniform field or a linear tide, but a less uniform field pulls them differently. So bodies are compared by their whole distribution of mass, not by the moments a given world uses. How a body was put together is not physics: a box and two half boxes joined are the same body. Mirror images are different bodies.
- **The orientation is a rotation.** Quaternions, Euler angles and axis with angle are charts or coverings, with their flaws (a double cover, gimbal lock). The dynamics is written without any of them, with the Euler–Poincaré equations.
- **States that differ by a symmetry of the body are the same state.** How far a ball is turned cannot be told; its spin is physical and stays in the state.
- **A field acts on every element of the body.** Force and torque are integrals, exact when the potential is at most quadratic in position. They then need only mass and inertia. Other fields are refused for now, as are couplings that are not spread over the body.
- **The centre and the orientation move independently** in every such field, so each has its own symmetries and conserved quantities. These are symmetries of the motion and follow from the inertia: a cube, free or in a tide, keeps the same quantities as a ball, although its shape has only 24 rotations.
- **Parts may touch but not overlap**, and must hang together: a gap would need something rigid that was not declared.

---

## 6. Stages

| Stage | Content | Acceptance |
| :--- | :--- | :--- |
| 1 (**done**) | N particles in external fields, on manifolds | Configuration manifold with explicit kinetic metric; Lagrangian and Hamiltonian descriptors related by the Legendre map; Poisson brackets; per-particle couplings; the symmetry engine acts on the whole system and checks generators against the Poisson flows of their charges; total momentum, centre of mass and angular momentum derived; documents and tokens for N particles |
| 2 (**done**) | Interactions | Sourced fields integrated out with Green's functions (2D and 3D); generic pair potentials as definitions; third law derived; Kepler two-body reduction found; permutation invariance checked |
| 3 (later, with contact: `backlog.md`) | Constraints | Holonomic constraints by multipliers and by reduced coordinates, shown to agree; configuration manifold with an explicit kinetic metric |
| 4 (**free bodies done**) | Rigid bodies | Bodies as distributions of mass; E³ × SO(3) with charts on SO(3); inertia derived; Euler's equations from the Lagrangian; conservation laws; stability about the principal axes. Contact and friction: `backlog.md` |

Stage 1 status. `phi.mechanics` carries the manifold formulation; the single particle (`phi.particle.Theory`) and the system (`phi.system.SystemTheory`) both delegate to it, and a one-particle system reproduces the single-particle dynamics and symmetries exactly (tested). Fields are declared once and expanded per particle (`Field.declare`, `Field.expand`), so no field definition changed. The symmetry engine is generic in N, and its report adds the Poisson two-way check for each conserved charge. Documents use the construction `particle_system`; the declared token view lists particles in label order (lossless), the invariant view lists species in a canonical order (by mass, then charge) with multiplicity, laws and conserved one-body densities for a generic member, then the system's symmetry algebra (open question 3: canonical order chosen for now). No kernel change was needed beyond five structural tokens (`PARTICLES`, `END_PARTICLES`, `SPECIES`, `END_SPECIES`, `MULTIPLICITY`) and the construction name.

Stage 2 status. `phi.system.interactions` holds two kinds of interaction, both data. A *sourced* one declares the static field equation (−∇² + μ²)u = κρ; the Green's function is derived from the flux condition (1D, 2D, 3D; in the screened case a known form is checked against the equation, 1D and 3D only, since 2D needs Bessel functions) and the self-energy is dropped, which the provenance records. In 1D and 2D the unscreened potential needs a reference distance; it is a descriptor, and never reaches the invariant view. A *pair* interaction declares U(X, Y), which must be symmetric. The third law is derived for each interaction, in its weak (opposite) and strong (central) form. `phi.system.reduction` tests whether any linear coarse map closes, and splits a system by its kinetic metric into centre of mass and relative motion; the reduced mass is the metric induced on the relative coordinate. The two-body Kepler problem, equal and unequal traps, and Kohn's theorem are tests.

Kernel changes in stage 2, with their reasons (also in `language.md` §8.2): the symbol Y (a pair needs a second point), the three kinds of interaction, and the slots κ, μ and ref of a static field equation. Conserved quantities of interacting systems appear in the invariant view by kind only: they are no longer sums over single particles, and writing them out would need labels.

Whether a map closes, and whether the third law holds, are decided on formulas, at the declared parameter values (`language.md` §8.2), so neither a stiff bond nor a great distance hides an external field.

**The interaction graph.** An interaction acts between every two particles, or between chosen pairs (`Spring(...).between((0, 1), (1, 2))`). `phi.system.graph` reads who interacts with whom in a normal form: the interactions on a pair are added and compared as functions, pairs without any force are dropped, equal bonds share a colour, and the vertices are put in canonical order. One world then has one graph, however it is written or numbered. Two notions stay apart:

- **Kind** (`species`): same couplings. This is what *identical particles* means.
- **Role** (`roles`): exchangeable within this system, that is, related by a symmetry of the coloured graph. It assumes that external fields are shared by all particles, which holds today.

The invariant view gives multiplicities and external laws by kind, the total force of every kind of bond, and the graph itself unless kinds alone determine it. The declared view keeps what was written: *all pairs* is a rule that would also bind a particle added later, a list of pairs is not.

**Bonds and surfaces.** `phi.system.bond` writes g in a normal form, so that one law has one spelling: exponentials, sines and cosines with commensurate arguments, powers and one radical are covered, and a law in several parts gives each part and the jumps between them. Elsewhere the law is marked as not canonical, since no general algorithm exists. `phi.mechanics.surfaces` finds the surfaces where a force switches or a potential jumps, and applies the classical law, which follows from the action (the momentum changes along the normal only; the energy only by the work of a moving surface). A symmetry must carry every surface onto itself: V = F|x| is uniform on each side and still not translation invariant.

Limits. Resting contact with a wall needs a constraint force and is refused until stage 3. A vector potential that jumps, a force that switches with the velocity, and a pair potential that jumps in anything but |Δr| are refused. Very symmetric graphs may exceed the search for a canonical form and are refused as unsupported. External fields are not yet merged the way bonds are: one uniform field and the same field split in two still give different invariant tokens. Distances do not fix handedness, so stages 3 and 4 must record orientation with the state.

Each stage passes the flexibility test of `language.md` §2: whatever it adds is definitions, unless a kernel change is argued and recorded.

---

## 7. Out of scope

- Velocity-dependent interactions between charges (Darwin Lagrangian), radiation, retardation: relativistic.
- Collisions of extended bodies, contact forces and friction between them. (Point particles bounce off walls and off each other when a potential jumps.)
- Continuum mechanics and fields with their own dynamics.
- Quantum statistics of identical particles (bosons, fermions): the quantum layer.

---

## 8. Open questions

1. **Self-interaction.** Dropping i = j is standard for point particles. Should extended bodies (with a finite self-energy) be admitted as definitions now, or only with continua?
2. *(Decided.)* **Species** are inferred, not declared: two particles are identical exactly when their couplings and definitions match.
3. **Tokens for sets.** *(Canonical order in use since stage 1; set-structured tokens still open.)* A permutation-invariant invariant view can use a canonical order (sorted by a physical invariant) or set-structured tokens (no order at all). The second is cleaner for models; the first works with plain sequence models.
4. *(Decided, see §2.4.)* The kinetic metric enters at stage 1, with the whole formulation on manifolds, in both Lagrangian and Hamiltonian form.
