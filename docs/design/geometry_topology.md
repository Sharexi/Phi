# Design: Geometry and Topology

**Status:** Draft; first scope partly implemented in `phi/topology` (see §10)
**Scope:** The geometric and topological layer that every Phi construction stands on. First consumer: the Newtonian point particle (`point_particle.md`).

---

## 1. Purpose

Physics in Phi is written in the language of differential forms on domains with explicit topology. This layer provides:
- **Domains** with two faces: analytic (signed distance function) and combinatorial (cell complex).
- **Forms and chains** on those domains, with the exterior derivative d and the boundary ∂.
- **Homology and cohomology**, computed, not declared.
- **The theorems that link these areas as explicit maps in the code**, not as comments. A user, or a model, should be able to see and use the shortcut from one area to another.

---

## 2. Principles

1. **Topology and metric are separate.** Everything topological (d, ∂, homology, cohomology, holonomy pairings) works without a metric. The metric enters in exactly one place: the Hodge star ⋆. Anything that depends on the metric must go through ⋆, so it is always visible which statements are topological and which are geometric.
2. **Coordinate-free by default.** Forms, chains and the operators on them are geometric objects. Coordinates are a choice of description (see `point_particle.md`, Principle 2) and appear only as an explicit tag.
3. **Theorems are maps.** Stokes, de Rham, Hodge and Mayer–Vietoris are implemented as functions between structures, with tests that check them. They are the "shortcuts" between areas, and they must be manifest.
4. **Computed, not declared.** The homology of a domain is computed from its construction. A user never writes "this domain has one hole".

---

## 3. Domains: two faces

| Face | Representation | Used for |
| :--- | :--- | :--- |
| Analytic | Signed distance function (existing `Domain` classes) | Containment, distance, sampling, boundary normals |
| Combinatorial | Simplicial complex with incidence matrices | Chains, cochains, ∂, d, homology, cohomology, integration |

- Every primitive (`Interval`, `Box2D`, `Disk`, and later 3D primitives) provides both faces.
- CSG operations (`Union`, `Intersection`, `Difference`) build both faces in parallel.
### 3.1 Shape, placement and mesh

A geometric object is described by three separate pieces of data:

| Piece | Contents | Changed by |
| :--- | :--- | :--- |
| **Complex** | Simplices and incidence matrices ∂ₖ | Nothing physical. Only a change of mesh |
| **Body-frame embedding** | Vertex positions in the object's own frame | Nothing physical. Only a change of mesh |
| **Pose** | An element of the Euclidean group (rotation R, translation a), possibly time-dependent | Rigid motions |

- The world position of a vertex is x = R·x_body + a. A rigid motion acts on the pose only; the complex and the body-frame embedding are untouched, and the SDF transforms as sdf′(x) = sdf(g⁻¹x). Nothing is remeshed.
- Because rigid motions are isometries, all metric data (lengths, areas, volumes, the Hodge star) is identical before and after. Topology (∂, d, homology) never depends on the pose at all.
- **A mesh is a choice of description**, like a chart or a gauge (`point_particle.md`, Principle 2). Two meshers, or two resolutions, are two descriptions of the same object. Physical content is what does not depend on that choice: topology exactly, integrals and other metric quantities in the limit of refinement. This is what the tests check, so the choice of mesher is an implementation detail.
- Objects are meshed once, in their own frame. A CSG composite is meshed as one object, so shared boundaries cannot disagree.
- A moving object has a time-dependent pose and a fixed complex (a Lagrangian description).
- Re-generating a mesh from a moved SDF is forbidden: it would make the discrete description depend on where the object sits.

### 3.2 From analytic to combinatorial

- The combinatorial face is generated from the analytic one at a chosen resolution, and the topology it yields must not depend on the resolution once that is fine enough. This is tested.

---

## 4. Forms and chains

### 4.1 Objects

- **k-chains**: formal combinations of oriented k-cells. Points (0), curves (1), surfaces (2), volumes (3).
- **k-cochains / discrete k-forms**: values on k-cells. A smooth k-form is represented by its integrals over cells (the de Rham map, §5.2).
- **Smooth forms**: symbolic, in the IR, for laws and fields. Discretized on demand.

### 4.2 Operators

| Operator | Acts on | Metric needed | Discrete form |
| :--- | :--- | :-: | :--- |
| ∂ (boundary) | chains, k → k−1 | No | Incidence matrix ∂ₖ |
| d (exterior derivative) | forms, k → k+1 | No | dₖ = ∂ₖ₊₁ᵀ |
| ∧ (wedge) | forms | No | Cup product on cochains |
| ⋆ (Hodge star) | forms, k → n−k | **Yes** | Diagonal or mass matrix on the dual complex |
| δ = ±⋆d⋆ (codifferential) | forms, k → k−1 | Yes | Composite |
| Δ = dδ + δd (Hodge Laplacian) | forms | Yes | Composite |

### 4.3 Vector calculus as a special case

On domains in ℝ³, vector calculus is not a separate vocabulary:

| Classical | In forms |
| :--- | :--- |
| grad f | d on 0-forms |
| curl v | ⋆d on 1-forms |
| div v | ⋆d⋆ on 1-forms |
| ∇² f | Δ on 0-forms |

The old token vocabulary (`GRAD`, `CURL`, `DIV_OP`, `LAPLACIAN`) is replaced by d, ⋆ and their composites. The identities curl ∘ grad = 0 and div ∘ curl = 0 become d ∘ d = 0, which holds exactly in the discrete setting because ∂ ∘ ∂ = 0.

---

## 5. Theorems as explicit maps

### 5.1 Stokes

∫_c dω = ∫_∂c ω

Implemented as the duality between d on cochains and ∂ on chains. In the discrete setting it holds exactly by construction (dₖ = ∂ₖ₊₁ᵀ). A test checks it for random chains and cochains on every primitive and CSG domain.

### 5.2 de Rham

H^k_dR(M) ≅ Hom(H_k(M), ℝ)

Implemented as an explicit map: a closed form is sent to its periods, the integrals over a basis of k-cycles. This is how a holonomy becomes an invariant number, and how an Aharonov–Bohm configuration is recognized: a closed 1-form whose period around some cycle is non-zero.

### 5.3 Whitney map

The inverse direction of de Rham at the discrete level: Whitney forms interpolate a cochain on a simplicial complex into a piecewise-smooth form. The de Rham map followed by the Whitney map is the identity on cochains, and the Whitney map commutes with d. This is the bridge from the discrete to the smooth, and the reason the combinatorial face is simplicial. Higher-order versions (finite element exterior calculus) give better approximation of smooth fields without changing the structure.

### 5.4 Hodge decomposition

ω = dα + δβ + h, with h harmonic

Splits a form into exact, co-exact and harmonic parts. Harmonic forms represent cohomology classes. Needs the metric (through ⋆), and is the bridge between topology (cohomology) and analysis (Laplacian).

### 5.5 Mayer–Vietoris

… → Hₖ(A ∩ B) → Hₖ(A) ⊕ Hₖ(B) → Hₖ(A ∪ B) → Hₖ₋₁(A ∩ B) → …

Attached to the CSG operations. The homology of a union is computed from the homology of the parts and of their intersection, and checked against the homology computed directly on the complex. This is where the existing geometry primitives meet topology: carving a cylinder out of a box creates a new generator of H₁, and the system knows it from the construction.

### 5.6 Later

- Hurewicz, π₁ → H₁: when non-abelian holonomy appears.
- Poincaré and Lefschetz duality: for domains with boundary and for relative homology.
- Cohomology with coefficients other than ℝ (ℤ, U(1)): for quantized fluxes and charges.

---

## 6. Connection to physics

How the point-particle construction uses this layer:

| Physics | Geometry / topology |
| :--- | :--- |
| Potential A | 1-form |
| Scalar potential φ | 0-form (with time, part of a 1-form on space-time) |
| Field strength F = dA | 2-form; E and B are its components in a frame |
| Gauge transformation A → A + dλ | Adding an exact form |
| Holonomy ∮_γ A | Pairing of A with a 1-cycle γ |
| Aharonov–Bohm configuration | Flat (F = 0) but cohomologically non-trivial A |
| Invariant content of A | F together with the periods of A on a basis of H₁ |
| Conservative force F = −dU | Exact 1-form. A force is conservative ⇔ it is closed and all its periods on H₁ vanish (automatic when H¹ is trivial) |
| Work along a path | Pairing of a 1-form with a 1-chain |

The last two rows matter for the point particle even without electromagnetism: whether a curl-free force is conservative depends on the topology of the domain, and the system can decide it.

---

## 7. First scope

- Dimension n ∈ {1, 2, 3}.
- 0-, 1-, 2-forms (and 3-forms where n = 3).
- H₀ and H₁, with explicit cycle bases.
- d, ∂, ⋆ (Euclidean metric only), and their composites.
- Stokes, de Rham and the lowest-order Whitney map as tested maps. Mayer–Vietoris for `Union` and `Difference`.
- Simplicial complexes generated from the analytic face (SDF → triangle or tetrahedral mesh).

## 8. Out of scope for now

- Higher homology groups beyond what n ≤ 3 needs, cohomology rings, cup product structure beyond ∧.
- Non-Euclidean metrics, curved spaces.
- Non-abelian groups, fibre bundles beyond the trivial U(1) case.
- Persistent homology.

---

## 9. Open questions

1. Which established mesher to wrap first (settled in principle by §3.1: the mesher is a description choice, so any reliable one will do)?
2. Resolution: how does a user choose it, and how is the invariance of the computed topology under refinement guaranteed and reported?
3. Library: build homology computation from scratch (Smith normal form over ℤ, rank over ℝ) for clarity, or depend on an existing package?
4. Should 3D primitives (box, ball, cylinder, torus) be added now, since a solenoid-in-a-box needs a 3D domain, or should the first AB-style example be the 2D analogue (a disk removed from a box)?

---

## 10. Implementation status

Implemented in `phi/topology`:
- `SimplicialComplex` with sparse boundary operators ∂ₖ; ∂ ∘ ∂ = 0 tested.
- `Chain`, `Cochain` with d = ∂ᵀ, so Stokes holds exactly; tested on random chains and cochains.
- `homology`: Betti numbers in every degree, a basis of H₀, a basis of H₁ by integer fundamental cycles, all by exact sparse column reduction modulo the prime 2³¹ − 1 (equivalent to rational coefficients; torsion not yet seen).
- The de Rham pairing (`Homology.periods`) and a dual basis of H¹.
- `Mesh` and `Pose` as in §3.1: rigid motions change only the pose.
- The Whitney map (`whitney_field`) and the de Rham map for 1-forms (`de_rham_1`); their composition is the identity on constant fields, and Whitney reproduces exact gradients.
- Two metric inner products on 1-cochains: a diagonal Hodge star (`hodge_star_1`, barycentric dual) and the Galerkin Whitney mass matrix (`whitney_mass_1`).
- Harmonic representatives (`Homology.harmonic_dual`): closed, M-orthogonal to exact cochains, unit periods.
- Structured meshes of standard spaces, and `grid_mesh` for 2D SDF domains (staircase boundary, correct topology once holes are resolved).

Findings:
- Diagonal Hodge stars are not enough. On a mesh whose cells are all cut along the same diagonal, the harmonic form from a diagonal star keeps a spurious radial component of about 30% that does not shrink under refinement. The Whitney mass matrix converges at first order (radial error 3.4% → 1.7% → 0.8% per refinement on the annulus) to the exact Aharonov–Bohm potential dθ/2π. The mass matrix is therefore the default metric inner product. The cotangent (circumcentric) star was also rejected, because it vanishes on the diagonal of any cyclic quadrilateral.

Not yet implemented: Mayer–Vietoris on CSG, a boundary-fitted mesher, simplicial meshes of 3D volumes, integer homology, Hodge decomposition beyond the harmonic projection.
