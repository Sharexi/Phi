# Design: The Newtonian Point Particle

**Status:** First construction of Phi; implemented in `phi/particle` (see §7)
**Scope:** One point particle in a Newtonian world, acted on by external fields. Nothing else.

---

## 1. Principles

These hold for this construction and every later one.

1. **Explicit, even when there is only one option.** Space, frame and chart are always present as objects, even though this construction only uses one of each (Euclidean space, an inertial frame, Cartesian coordinates). Positions are points of an affine space; displacements and velocities are vectors. Defaults are allowed, implicit assumptions are not.
2. **One mechanism for every choice of description.** A chart (coordinates on space), a frame (the observer) and a gauge (the trivialization in which potentials are written) are the same kind of thing: a choice of description, not physics. Each is an explicit tag on the quantities expressed in it, each comes with transition maps to other choices of the same kind, and the physical content is what survives every such change. Gauge is treated exactly like a choice of coordinates: a potential A is a connection, a gauge is a choice of local coordinates on its fibre.
3. **Fields are the primitive. Forces are derived.** The world contains fields. A particle carries couplings (charges). The force on the particle is never declared: it follows from the coupling of the particle to the fields.
4. **Derive, don't declare.** Units of expressions, the symmetry group of a system and its conserved quantities are computed, never asserted by the user.
5. **Symbolic expressions are the ground truth.** Named fields and couplings are constructors that expand to symbolic expressions. Any property claimed for a named object (units, symmetry) is verified on its expansion.
6. **The IR is the source; tokens are views.** Tokens are generated from a validated IR and never written by hand. Theory and state are separate projections with their own native tokenization.

---

## 2. Layers

The construction is described in three levels, each built on the previous one.

| Level | Contents | Varies across |
| :--- | :--- | :--- |
| **Theory** | Signature, fields (as symbolic expressions with free parameters), couplings, equation of motion, derived symmetries | — |
| **Problem** | Theory + parameter values + initial conditions | Many problems per theory |
| **State** | Phase-space samples (t, q, q̇), trajectories | Many states per problem |

### 2.1 Signature

- `Space`: `EuclideanSpace(n)`, n ∈ {1, 2, 3}. An affine space with a Euclidean metric.
- `Frame`: `Inertial()`. Only one frame in this construction; the attribute exists so that non-inertial frames can be added without changing the core.
- `Chart`: `Cartesian()`. Same reasoning.
- `Time`: absolute Newtonian time t.
- `Particle`: one particle with couplings, e.g. mass m (gravitational and inertial; their equality is an explicit axiom, not an accident of the code), electric charge q.
- Every quantity has a **geometric kind** (scalar, point, vector, covector) and **units**, declared once in the signature and inferred everywhere else.

### 2.2 Fields

Fields are world objects defined on space and time, independent of the particle.

| Field | Form | Couples via |
| :--- | :--- | :--- |
| Uniform gravity | g (constant vector) | m |
| Newtonian gravity | potential φ(x) = −GM / ‖x − x₀‖ | m |
| Electromagnetic | potentials φ(x, t), A(x, t); E and B derived | q |
| Medium | velocity field u(x, t) | drag coefficient γ |
| Generic | arbitrary symbolic expression | declared coupling |

**Potentials are the primitive for electromagnetism.** E = −∇φ − ∂ₜA and B = ∇ × A are derived quantities. The Aharonov–Bohm effect shows that the potentials carry physical information (the holonomy of A around a loop) that E and B do not capture locally. Classical dynamics of a point particle only sees E and B, but the format is built for every later construction, quantum ones included, so it starts from the right primitive.

Potentials are written in a gauge, and the gauge is handled exactly like a chart (Principle 2): every potential carries an explicit gauge tag, gauge transformations φ → φ − ∂ₜλ, A → A + ∇λ are the transition maps, and the physical content of a configuration is what is independent of the tag. Consequences:
- Gauge transformations are a **change of description**, like a change of coordinates, not a physical symmetry, and are kept separate from the Galilei group in the symmetry layer.
- Two theories that differ only by a gauge transformation must be recognized as the same theory. Gauge equivalence is part of the canonical form.
- Gauge-invariant quantities (E, B, holonomies) are what the system reports as observables.

**Gauge invariance is built into the model-facing representation, not imposed or derived.** The user may write φ and A in any gauge; the IR keeps them as given. What is fed to a model is computed from them and is gauge-invariant by construction, so no model can ever learn a dependence on the gauge. Comparisons between configurations are made only on this invariant content.

The complete gauge-invariant content of an abelian potential is:
- the field strength F (equivalently E and B), and
- the holonomies exp(i q ∮ A) around a basis of non-contractible loops of the domain.

Field strengths alone are not enough: on a domain with holes (e.g. a region excluding a solenoid), two configurations with identical E and B can differ in their holonomy. This is exactly the Aharonov–Bohm information that made potentials the primitive, and the invariant representation keeps it. It follows that **the topology of the domain belongs to the signature**: at minimum, a basis of its non-contractible loops (its first homology).

**Relation to relativity.** The same mechanism will carry relativity. Inertial frames, Galilean now and Lorentzian later, are choices of description like charts and gauges: quantities carry a frame tag and transform by the group's transition maps. Relativity is then the statement that the law has the same form in every frame of the class, and it holds by construction because the model-facing representation of a law is built from objects with definite transformation behaviour. The one difference from gauge: two states related by a boost are seen by different observers, so a state keeps its frame tag (covariance), while gauge-equivalent descriptions of the same configuration become identical (invariance).

The medium is a field like the others. Its velocity field picks out a rest frame, which is why drag breaks Galilean boosts.

### 2.3 Couplings and the equation of motion

Each coupling contributes to the dynamics in one of two ways:

- **Conservative or gauge couplings** contribute an interaction term to the Lagrangian:
  L = ½ m ‖q̇‖² − m φ_grav(q) − q φ(q, t) + q q̇ · A(q, t)
- **Dissipative couplings** contribute a generalized force Q directly, e.g. Q = −γ (q̇ − u(q, t)).

The equation of motion is derived from the Euler–Lagrange equations with generalized forces (Lagrange–d'Alembert):

d/dt (∂L/∂q̇) − ∂L/∂q = Q

For this construction it reduces to m q̈ = Σ Fᵢ, but deriving it, instead of declaring it, keeps the door open to constraints, generalized coordinates and non-inertial frames.

### 2.4 Symmetries

- The ambient group is the Galilei group: time translations, spatial translations, rotations, boosts, and the discrete operations P and T.
- Each field configuration is tested against each generator by applying the transformation symbolically and checking invariance of its contribution to the dynamics.
- The symmetry group of the system is the intersection of the groups preserved by each contribution.
- Examples:
  - Uniform gravity: translations, time translations, boosts; rotations only about the axis of g.
  - Central potential: rotations about x₀; translations broken.
  - Medium with u = 0: boosts and time reversal broken.
  - Uniform B: rotations about B; T is preserved only if B flips sign under it.

### 2.5 Conserved quantities

Derived, never declared:
- Continuous symmetries of the Lagrangian part give conserved quantities by Noether's theorem (energy from time translations, momentum components from translations, angular momentum components from rotations).
- Any dissipative contribution that does not vanish breaks the corresponding conservation law. The derivation states which contribution breaks it.

### 2.6 State

- A phase-space point: (t, q, q̇), each tagged with frame and chart.
- A trajectory: an ordered sequence of phase-space points belonging to one problem.

---

## 3. Tokenization (deferred)

Tokens are designed only after the IR is stable. The intended direction:
- **Theory tokens**: discrete and grammar-based, encoding signature, fields, couplings and derived symmetries. Laws in a canonical symbolic form.
- **State tokens**: continuous, coordinates plus values, natively a sequence for trajectories.
- **Binding keys** point from both streams into the signature, so a model can align a field with the data it produces.

The current `PhiTok v0.1` contract merges these layers into one schema. It is kept for reference and will be replaced.

---

## 4. Extension points

Designed for, not implemented:
- Non-inertial frames: fictitious forces must appear from the frame change, not be added by hand.
- Curvilinear charts (polar, spherical) and generalized coordinates.
- Holonomic constraints (particle on a curve or surface).
- A second particle: particles become field sources; internal forces and the third law appear.

## 5. Out of scope

- More than one particle.
- Continuous media, rigid bodies, relativistic or quantum dynamics.
- Tokenization and any learned model.

---

## 6. Open questions

1. Domain topology: how is it declared in the signature (explicit excluded regions, a list of loop generators, or computed from the domain's geometry)?
2. Should Newtonian gravity be a fixed external potential only, or already a field with a source (M at x₀), anticipating the second particle?
3. How should a problem specify which symmetries are tested: the full Galilei group always, or a declared subgroup?

---

## 7. Implementation status

Implemented in `phi/particle`:
- World, particle and fields as in §2: uniform and Newtonian gravity, external potentials, electromagnetic potentials (φ, A) with gauge transformations, uniform electric and magnetic fields (2D and 3D), thin flux tubes, and a uniform medium.
- The equation of motion derived from the Lagrangian plus generalized forces; units checked term by term.
- The domain as part of the signature (`World(domain=...)`). Its topology decides the holonomies; its shape breaks symmetries.
- **Gauge-invariant content** (`gauge_invariant_content`): E, B and the holonomies ∮A around a basis of H₁ of the domain, computed with the topology layer. For flux tubes in a domain with holes, E = B = 0 in the domain while the holonomies equal the enclosed fluxes; they are unchanged by any gauge transformation and give the quantum phases qΦ/ħ. With B ≠ 0 the holonomies depend on the representative loops (by Stokes, the difference is the B flux in between); the field strength together with the holonomies on fixed loops is complete.
- **Symmetries** computed from the dynamics and the domain: a generator must leave the equation of motion invariant and map the domain to itself (n·(ω×q + c) = 0 and n·u = 0 on the boundary, with n from the SDF). A free particle in a box keeps only time translation; in an annulus centred at the origin it keeps the rotation about the origin.
- **Mechanics**: the force of each field (∂Lᵢ/∂q − d/dt ∂Lᵢ/∂v + Qᵢ, e.g. the Lorentz force from the potentials, with no gauge dependence left), the total force m q̈, power, kinetic and canonical angular momentum about any point, and torque. The balance laws dL/dt = τ and dT/dt = P are verified symbolically, and along trajectories numerically.
- Conserved quantities from Noether's theorem, verified along the equation of motion.
- Problems and trajectories (RK4), tagged with their frame.

Not yet implemented:
- Walls as dynamics: the domain constrains topology and symmetry, but trajectories are not reflected at its boundary.
- Holonomies on 3D domains (3D domains and their meshing come first).
- Non-uniform media, non-inertial frames, curvilinear charts, constraints.
