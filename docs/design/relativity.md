# Design: Special Relativity

**Status:** Built in `phi/relativity` (0.1.3). Decisions in §1; limits in §7.

---

## 1. Decisions

1. **Spacetime with its metric is the primitive.** The Poincaré group is derived as its symmetries. Curved spacetimes can enter later without changing the foundation.
2. **A free particle is a coadjoint orbit** of the group, labelled by mass and spin. Its world line is derived.
3. **A state is a whole motion.** The parametrization of a world line is a choice of description, like a gauge; so is "position and velocity at time t", which needs a frame.
4. **Newtonian mechanics is the limit** c → ∞ of this theory, not a layer beside it. The limit is a one-way map and is shown, world by world.
5. **Rigidity exists only in that limit.** No relativistic version of it is sought.
6. **Fields with their own dynamics come with electromagnetism.** Until then particles do not act on each other: by the no-interaction theorem (Currie, Jordan, Sudarshan 1963) nothing else could carry the action.

---

## 2. Spacetime

Events have coordinates x^μ = (ct, x), all lengths, with g = diag(−1, 1, …, 1). The sign convention is a choice of description. The Killing equation is solved, not quoted: 3, 6 and 10 generators in 1, 2 and 3 dimensions of space.

With times and velocities as units, the brackets contain c only as 1/c², in [P_i, K_i] and [K_i, K_j]. At 1/c² = 0 they are the Galilei algebra. On the charges {K_i, p_j} = δ_ij E/c², which tends to δ_ij m: the mass becomes central because the rest energy survives the division by c².

---

## 3. Particles

The conserved quantities of anything alone in spacetime are P^μ and J^{μν}. What a motion can turn into something else is the same kind of thing, so a kind is an orbit.

| Orbit | Label | Phase space |
| :--- | :--- | :--- |
| with mass | m > 0, s = 0 | 6 |
| with mass and spin | m > 0, s > 0 | 8 |
| massless | helicity λ, with its sign | 6 |

The dimensions are computed, as the rank of the Kirillov–Kostant–Souriau form. A point of an orbit does not change with time: it is a motion, and two descriptions are the same motion iff they are the same point.

The world line of a particle with mass is where J − x∧P is a rotation in its rest frame. **Light with helicity has no world line that all frames agree on**; asking for one is refused as undetermined, because it is. Any isolated system is a point of some orbit: two photons flying apart have a mass, and a rigid body seen from afar is a particle with mass and spin.

Orbits are the classical counterpart of the unitary irreducible representations, which belong to the quantum layer.

---

## 4. A charge in a field

The potential is a 1-form A_μ = (−φ/c, A), and F = dA. Fields are written as everywhere in Phi, in X and T, so no definition changed. The action does not mention a parameter; in phase space the motion is the flow of a constraint, (p − eA)² + m²c² = 0. Two parametrizations are offered, proper time and the time of a frame. The second is an ordinary Lagrangian for `phi.mechanics`. Their agreement is a test. Whichever is used, the solver follows the position and the space part u of the four-velocity, each on its own scale: U⁰ = √(c² + u²) carries no information, and next to it everyday speeds would be lost.

**Symmetries** are the generators ξ of the group with L_ξF = 0. The potential need not be invariant: since i_ξF is closed, −i_ξF = dψ, and Q = m U·ξ + eψ is conserved and independent of the gauge. Every constant field keeps 6 generators, the translations and two Lorentz transformations; a plane wave keeps 5, two of them null rotations.

---

## 5. The limit

`newtonian_limit(world)` returns the Newtonian world and proves two statements about it: the equation of motion is regular in 1/c² and is the Newtonian one at 0, and L + mc² tends to the Newtonian Lagrangian. `relativistic_parent(world)` goes back where a parent exists and otherwise says why not: gravity curves spacetime, a potential energy is not covariant, a medium needs a relativistic state, pairs act at a distance, bodies are rigid. `slowness(motion)` says what the limit leaves out: v²/c² at each instant, and the shift in phase this adds up to.

---

## 6. Tokens and checks

Two words were added to the kernel vocabulary, decided by the author: `CONSTRUCTION_relativistic_particle`, and `SYM_c`, which follows the domain in the signature. They stand at the end, so no earlier id moved. In the invariant view the law of each field is its 2-form, the components F_μν with μ < ν in order, and the potential never appears. Charges are written with the velocity of the frame, so that they can be compared with the Newtonian ones.

Checks: hyperbolic motion; the cyclotron period in proper time; Sommerfeld's precession 2π/√(1 − (k/Lc)²); the same physics from a boosted and rotated frame, with transformed fields; a proton of 7 TeV; convergence to Newton as 1/c², and agreement with it at the real c for speeds of 1, 10³ and 10⁶ m/s; gauge independence of the charges.

---

## 7. Limits

- One particle, without spin when in a field. Spin in a field needs the magnetic moment, which is one more property of the particle.
- No charged massless particles, no domains with walls, no fields that switch or jump.
- Recognising an orbit from P and J (`classify`) has the resolution of double precision, which is reported. When a mass may be lost in rounding (E above 10⁵ mc²) the answer is refused. Motions built from an `Orbit` keep a line and a spin, and lose nothing.
- A symmetry is listed without its charge when the charge cannot be found with limited effort, or not written in the language of Phi (for instance with an error function).
