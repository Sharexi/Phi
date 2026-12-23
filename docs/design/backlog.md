# Backlog

Work that is agreed to be worth doing but not now. The current priority is **vertical**: new layers of physics (statistical mechanics, thermodynamics, fluid dynamics, electromagnetism, special relativity, and further) before more cases inside a layer that already works. An item here is not a decision on how to do it.

## Constraints

- **Any condition on positions** (a bead on a wire, a particle on a sphere). Only rods exist for now. The mathematics is the same; the vocabulary is larger, and equality of two constraints is harder to decide.

## Rigid bodies

- **Rods** between bodies or particles, together with contact: both need constraint forces.
- **Tokens for bodies.** Documents exist; the vocabulary has no words yet for shapes and orientations, which is a change to the kernel.
- **Fields that vary more than quadratically** over a body: higher moments of the mass, or integration with an error estimate. The same for charge spread over a body.
- **Bodies in the plane**, and several bodies in one world (they need contact).
- **Contact**, without friction first (including rest), then friction. Until then, worlds that need it are refused.
- **Overlapping parts in a compound body.** Refused for now, because the common region would count its mass twice. Possible rules: a priority among parts, or union of shapes with one density.

## Special relativity

- Spin in an electromagnetic field: needs the magnetic moment of the particle.
- Several particles in one spacetime, walls, and fields that switch or jump.

## Particle systems

- External fields that are written as several terms are not merged in the invariant view.
- Typed state tokens, and hiding blocks of a document before encoding.
- Operations "is this the same world, and up to what?" and "is this state possible?".
- More than five contacts at one instant.
