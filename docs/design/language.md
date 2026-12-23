# Design: The Language of Phi — IR and Tokenization

**Status:** Draft. Decisions in §2–§6; open questions in §9.
**Scope:** The intermediate representation (IR) that every Phi construction writes into, its categorical foundation, and how it is turned into tokens for models.

IR stands for *intermediate representation*: as in a compiler, a structured middle form between what is written (a `World` in Python) and what consumes it (solvers, symbolic checks, tokenizers, models).

---

## 1. Purpose

Phi's driving idea is that models should speak a universal language that reproduces physics: a language in which a model can state a physical system, its laws and symmetries, its states, and the relations between theories, and in which a well-formed statement is physically meaningful.

The language is designed for what machine models benefit from, which need not be how humans usually write physics. Human-readable views (symbolic expressions, figures) are projections of it, not its foundation.

---

## 2. Small kernel, open vocabulary

A universal language cannot have a fixed vocabulary of physics words. The superseded PhiTok v0.1 reserved 256 token IDs (GRAD, CURL, BC_DIRICHLET, ...): every new idea needs a new reserved word, so it can never be universal.

Phi follows the design of languages that scale to a whole field (natural language, mathematics, proof-assistant libraries):

- **A small kernel** of mathematical primitives.
- **Physics as definitions** written in the kernel. "Lorentz force", "Kepler potential", "flux tube" are named definitions, not tokens. A model can always unfold a name into kernel terms, so it never meets a word it cannot interpret.

**Flexibility test.** A new construction (rigid body, field theory, quantum particle) may add definitions; it must not change the kernel. A construction that forces a kernel change shows that the kernel was wrong.

---

## 3. Types carry the physics

Every expression is typed by:

- its **geometric kind**: form degree, tensor type, representation of a group, object of a category;
- its **dimension** (SI exponents, see `phi.core.units`);
- its **description dependence**: which choices of description (chart, frame, gauge, units, mesh) it is expressed in.

A well-typed expression is a physically meaningful one: dimensionally consistent, covariant, gauge-respecting. This is how proof assistants make a language both flexible and trustworthy. Phi already enforces fragments of it (`dimension_of`, description tags); the language makes it total.

---

## 4. Meaning is invariance

Two expressions mean the same thing if a chain of transition maps (coordinates, frame, gauge, units, mesh) connects them. A model may speak in any description provided its tags are present; comparisons are made only on invariants. This is the rule already followed for gauge (`docs/design/point_particle.md`, Principle 2), turned into the semantics of the language.

The same rule says when two *things* are the same: **two things are different when some physics can distinguish them.** The physics need not be present in the world at hand. A ball and a cube of equal mass and inertia move alike in a uniform field, yet they are different, because a less uniform field pulls them differently. Conversely, what no physics can tell apart is one thing, however it was described or put together.

---

## 5. Categorical foundation

The kernel's foundation is categorical. Categories treat classical and quantum theories on an equal footing (entire QFTs are functors), and they make composition and invariance native.

### 5.1 Functorial semantics

Following Lawvere, a **theory is a category** (or a type theory with categorical semantics), and a **model of it is a functor** into a concrete category. The connection between the abstract layer and an actual physical system is therefore not an add-on: it is a chain of functors, each explicit and checkable.

Specific frameworks are **definitions within this layer**, not the kernel:
- functorial field theory (Atiyah–Segal): bordisms → vector spaces, natural for composing processes in time;
- locally covariant algebraic QFT: spacetimes → algebras of observables, natural for observables on curved backgrounds;
- compositional open systems (decorated cospans), natural for coupling subsystems.

### 5.2 The bridge, layer by layer

| Layer | Contents | Role |
| :--- | :--- | :--- |
| 1. Abstract | Theories as categories; objects, morphisms, composition | What a model speaks |
| 2. Geometric semantics | Functors into manifolds, bundles, cochain complexes, groups | The physicist's picture |
| 3. Discretization | Functors into simplicial complexes, cochains, arrays | Computation; naturality makes computing commute with structure |
| 4. Data | Concrete states, trajectories, field samples | What a model sees or produces |

### 5.3 What Phi already has, named

| Existing structure | Categorical reading |
| :--- | :--- |
| `Atlas` of descriptions (charts, frames, gauges) | A groupoid: descriptions are objects, transitions invertible morphisms |
| Invariant quantities, `check_invariance` | Functors out of that groupoid; the check is a naturality test |
| Homology of a complex | A functor from spaces to vector spaces |
| CSG union, Mayer–Vietoris | A pushout, and the functor's exactness on it |
| Whitney and de Rham maps commuting with d | Natural transformations between cochain functors |
| A connection, its holonomies | A functor from the path groupoid to U(1) (parallel transport); a flat connection factors through the fundamental groupoid |
| A mesh as a choice of description | Discretization as a functor; refinements as morphisms between meshes |

Implemented and law-tested in `phi/cat` (step 1 of §8):
- the description groupoid of an atlas, with invariants checked as natural transformations to the constant functor;
- simplicial maps and their chain maps (∂ f♯ = f♯ ∂), and H₁ as a functor Simp → Vect, read off with the dual cohomology basis: degree-k wrappings of a circle give k, composites multiply, the core circle of an annulus maps isomorphically;
- the path groupoid of a complex, parallel transport of a discrete connection as a functor to (ℝ, +), flatness as factoring through homotopy classes, and a gauge transformation A → A + dλ as a natural isomorphism with components λ(v), whose components cancel on loops (holonomy invariance).

### 5.4 Scope discipline

Full higher-categorical machinery is enormous. Phi implements only categories, functors and natural transformations whose laws (identity, composition, naturality) can be **tested**, exactly as Stokes' theorem is tested today. Prior art to learn from: AlgebraicJulia's Catlab, which applies category theory to scientific modelling.

---

## 6. The IR

### 6.1 Requirements

- **Serializable**: the IR is data, never code. (Today's field builders are Python callables; they must become expression trees.)
- **Canonical**: equivalent descriptions normalize to one form, or carry the tags and transitions that relate them.
- **Validated**: types, dimensions and references are checked on construction.
- **Provenance**: every block records whether it was declared or derived, how it was derived, and whether it was verified. For a model, declared content is input and derived content is a target.

### 6.2 Levels

The three levels of the point-particle design are kept: **theory** (signature, fields, laws, derived symmetries), **problem** (theory + parameter values + initial and boundary data), **state** (samples and histories, tagged with their descriptions).

### 6.3 Expressions

A small typed expression language replaces Python builders: coordinate-free where possible (forms, d, ⋆, contraction with a vector field, wedge), with every node carrying its type (§3). It maps one-to-one onto the symbolic backend (SymPy today) for derivations.

### 6.4 Descriptors and layers

Some objects in the IR are **descriptors**: they describe the physics without being it. A chart, a frame, a gauge and a mesh are descriptors (§4). So is a Lagrangian.

What counts as physical depends on the **layer** a construction lives in, and each layer fixes its own equivalence relation on descriptors:

| Layer | Physical content | Lagrangians are equivalent when |
| :--- | :--- | :--- |
| Classical | The equations of motion and their invariants | they give the same equations of motion |
| Quantum | The weight e^{iS/ħ}, hence the action modulo 2πħ and boundary terms | they give the same e^{iS/ħ} |

- **Classically, the action is a descriptor.** Every equation of motion has infinitely many Lagrangians: total derivatives can be added, and genuinely inequivalent Lagrangians exist (the inverse problem of the calculus of variations). The model is shown the equations of motion or their invariants, never one particular Lagrangian.
- **The exception is when the action becomes physical.** In the quantum layer e^{iS/ħ} is observable, the equivalence class shrinks to total derivatives, and even those are constrained once topology enters (topological terms, quantized couplings).
- **Jumps of a potential change meaning with the layer.** Classically a jump is solid: it is passed or not, according to the energy of the normal motion. In the quantum layer it is crossed with an amplitude, whatever the energy. The declared potential is the same; the law belongs to the layer.
- **Holonomies sit exactly at this boundary.** The part of the electromagnetic action that survives as physics is the phase e^{iq∮A/ħ} (`GaugeInvariantContent.phases`). Classically, the A-Lagrangian is a descriptor and F carries the physics; in the quantum layer the holonomy phases join the physical content. They are precisely the piece of the action that becomes physical.

Rule for the IR:
1. Every construction declares its layer.
2. Every descriptor carries a tag naming its equivalence class, like charts and gauges.
3. Models see the invariants of the declared layer.

Consequences for existing code: symmetries are computed from the equations of motion, the classical physical content, so they are descriptor-independent. Noether charges are built from one Lagrangian; equivalent Lagrangians give the same charges (the total-derivative term compensates), while inequivalent Lagrangians can reveal additional constants of motion.

### 6.5 Implementation (`phi/ir`)

- `phi.ir.expr`: the typed expression language. Kinds are scalar, vector and point; positions are points, so an expression that needs a vector from a position must name a reference point (`q − ORIGIN`, `q − center`). Dependence on the frame origin, or on the chart (components), is computed and recorded. Kernel operations: arithmetic, sin/cos/exp/log, dot, cross, perp, norm, components, vectors by components, ∂ₜ and grad. Every node serializes to JSON and expands to SymPy in a Cartesian chart; derived SymPy results convert back.
- Fields are definitions in this language (`phi.particle.fields.Field`). Named constructors (`UniformGravity`, `FluxTube`, ...) produce the same kind of object a user builds; a gauge change is written with the kernel itself, A → A + grad λ, φ → φ − ∂ₜλ.
- `phi.ir.document`: a world as a JSON document with a `declared` part (signature with domain, particle, fields) and an optional `derived` part (equation of motion, forces per field, symmetries, conserved quantities, units, holonomies), each block carrying its provenance. `from_document` rebuilds the world; `verify` re-derives everything and compares every block by content (`phi.ir.checks`): expressions as functions of all their symbols, numbers relative to their size. A missing, unknown or malformed block fails. It covers single particles and particle systems. Provenance is not compared.
- Each field records its description dependence. Uniform gravity, written as m g·(q − O), depends on the frame origin: the type system shows that its Lagrangian is a descriptor. Newtonian gravity about a centre does not.

---

## 7. Tokenization

Tokens are **views of a validated IR**, never written by hand. There are two projections, matching the two kinds of content:

- **Structure tokens**: a discrete grammar of objects, morphisms and composition, plus the kernel's operators and references to definitions. Small vocabulary, open through definitions.
- **Decoration tokens**: continuous payloads attached to structure: parameter values, field samples, states. Values are carried with an explicit scale (the scale split of PhiTok v0.1 is kept), so magnitudes across many orders of magnitude stay well-conditioned.

**Binding keys** connect decorations to the structure they decorate, so a model can align a field with the data it produces.

### 7.1 Implementation (`phi/tokens`)

- **A closed kernel vocabulary** (`VOCAB`, under 800 tokens): framing and sections, the expression language's operations with arity tokens, kinds, dimensions as base/exponent pairs, the four kernel couplings and their field slots, description tags, small integers and rationals, symmetry generator and conserved-quantity classes, and positional references (PARAM_i, DEF_i, REF_k). It contains no physics names; a test enforces it. The one named kernel constant is the drag coupling's γ, which belongs to the coupling itself.
- **Declared view** (`encode(doc, "declared")`): signature and domain, particle, fields with their coupling, gauge and dependence tags, parameters with kind and dimension, field expressions in prefix notation (or AS_DEFINED when a field matches its definition), and the library of definitions. It is **lossless**: `decode` rebuilds a document whose world has identical dynamics. Names are descriptors and do not survive (parameters come back as p0, p1, …).
- **Invariant view** (`encode(doc, "invariant")`): the classical layer's gauge-free content: the force of each field (in a Cartesian chart, tagged), the symmetry generators, parity and time reversal, the conserved quantities, and the holonomies. No potential, gauge tag or origin ever appears, and **two gauge-equivalent worlds produce identical invariant tokens and decorations** (tested with the symmetric and Landau gauges). Next to a flux tube the force reads `vec(0, 0)` while the holonomy decoration carries the flux.
- **Decorations**: every number that is data (parameter values, geometry, non-small constants with their exact rational form, holonomies, generator components, trajectory samples), with binding key, role, dimension and a scale split into mantissa and base-10 exponent; `pack` gives structure-of-arrays tensors.

Limitations: the invariant view still writes forces in Cartesian components (covariant, chart-tagged), not in coordinate-free form; frame names, definition names and gauge names are not carried.

---

## 8. First steps

1. *(Done.)* Make the categorical structures Phi already has explicit and law-tested: the description groupoid, homology as a functor, holonomy as a functor from the path groupoid.
2. *(Done.)* Define the expression language and a serializable IR for the point particle; round-trip `World` → IR → `World` with identical derived results.
3. *(Done, see §8.1.)* Re-express the point particle in kernel terms plus definitions, and check that it fits without strain (the flexibility test of §2).
4. *(Done, see §7.1.)* Only then: the two tokenizers, as projections of the IR.

### 8.1 The flexibility test: results

The point particle was re-expressed as **fields + kernel couplings + definitions**:

- **Fields** are world objects on space, IR expressions in the field point X and time T. A field may not depend on the particle's q or v; the type system refuses it.
- **Couplings** are a fixed kernel list of four: gravitational (L = −m Φ_g(q)), potential (L = −U(q)), electromagnetic (L = −e φ(q) + e v·A(q)), drag (Q = −γ(v − u(q)), a generalized force). Each evaluates its fields at the particle, X ↦ q.
- **Definitions** are data (`phi.ir.definitions.Definition`): typed parameters, fields, coupling. Every named field is one (`phi.particle.library`); IR documents carry the definitions they use, so every name can be unfolded.

Results:
- Every library definition is well typed with dimensions, uses only kernel operations and couplings, and round-trips as data.
- **New physics without kernel change.** A Yukawa potential, Φ_g = −GM e^{−|X−c|/λ}/|X−c|, written only as a `Definition`, runs through every layer: units, derived force (exactly the screened force), symmetries (rotations about its own centre), conserved quantities, documents with its definition, verification. No code was changed to add it.
- Separating fields from couplings changed no result: the whole earlier test suite passed unchanged.

Strains that remain, to resolve as constructions demand:
1. **A is a vector, not a 1-form.** *(Resolved in spacetime, `relativity.md` §4: there A_μ is a 1-form and the metric is explicit. Definitions still write φ and A of a frame.)* The Euclidean metric is used implicitly to identify them. When curved space or relativity enters, A must become a 1-form, grad must become d, and the metric must appear explicitly (as in the topology layer, where ⋆ is the only metric-dependent operator).
2. **Time is absolute.** *(Resolved in spacetime: events are the primitive, T and X their coordinates in a frame.)* T is a separate scalar, which is exact for Galilean physics; spacetime will have to become one object for relativity.
3. **The couplings list belongs to this construction.** It is a kernel for particles in external fields; field theories will need couplings between fields, which should themselves be expressible as definitions over a smaller set of primitives (actions as integrals of forms).
4. **The drag coupling is not variational.** It needs the Lagrange–d'Alembert slot for generalized forces; that slot is part of the kernel, and in the layers of §6.4 it has no quantum counterpart without an environment.
5. **Some definitions are chart-dependent** (the 3D flux tube is written by components). This is recorded, but a chart-free form needs a declared axis.

### 8.2 Kernel changes since

- **Interactions between particles** (`particle_systems.md` §2.2). A pair needs two points, so the expression language gains `Y`, the position of the other particle. Three kinds of interaction join the four couplings: `sourced_mass`, `sourced_charge` (a static field equation, with slots κ, μ and a reference distance) and `pair` (a potential U(X, Y)). Particular interactions, including gravity and Coulomb, are definitions.
- **Exact questions are decided on formulas.** Whether something is conserved, is a symmetry, or closes has a yes-or-no answer. A floating-point tolerance cannot give it (it depends on the ratio of the strongest force to the weakest), and sampling cannot either (a feature may sit anywhere). `phi.mechanics.exact` differentiates symbolically, then replaces every independent exponential, sine and cosine by an independent random number and evaluates with 100 digits. Exponents that are linearly related stay related; by a theorem of Ax there are no other algebraic relations, so the answer is conclusive both ways. Signs and absolute values take the combinations of branches that are actually reached. What remains is chance coincidence and unreached branches: it is a test, not a proof. Conditions on a domain use its signed distance function and stay approximate.
- **Approximate answers carry their error.** A trajectory is solved with tightening tolerances until two runs agree to the precision asked for. Since two runs can agree by missing the same thing, the formula of the force is bounded along every step with interval arithmetic, and whatever is hidden between its ends is passed through in short steps. How well a coarse description closes (`Closure.defect`) is reported apart from whether it closes.
- **Surfaces and branches.** Signs and absolute values are held constant while differentiating (`phi.mechanics.branches`), and what happens where they switch is treated on its own (`phi.mechanics.surfaces`).
- **Δr.** The invariant view gains `SYM_dr`, the vector from the second particle of a pair to the first, with `PIECE`, `JUMP` and `NOT_CANONICAL` for laws in parts and laws without a normal form.
- **The interaction graph** (`phi.system.graph`). An interaction may name the pairs it acts between. Tokens gain `EDGES` in the declared view and `GRAPH`, `ROLES`, `EDGE` in the invariant one.

---

## 9. Open questions

1. *(Decided, see §6.4.)* What a model sees of a gauge field, and of the action: descriptors and layers.
2. **Units as a choice of description.** Rescaling of units is a transition map, so the invariant content is the dimensionless groups (Buckingham Π) plus one overall scale. Feeding these would make models unit-blind by construction.
3. **Sequences or graphs** for structure tokens: prefix sequences suit standard transformers; graphs keep sharing and structure but need graph-aware models. The IR can keep the graph and offer both.
4. **States: covariant or intrinsic.** A state either keeps its frame tag, or is expressed relative to the declared structures (distance to a centre of force, angle to B).
5. **The abstract layer's concrete form**: a category presented by generators and relations, a type theory, or both.
