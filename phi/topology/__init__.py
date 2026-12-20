"""Combinatorial topology: simplicial complexes, chains, cochains, homology.

See `docs/design/geometry_topology.md`. Everything is metric-free except
`Mesh` (a body-frame embedding and a pose) and `whitney` (the Whitney map,
Hodge stars and mass matrices), which use the embedding's geometry.
"""

from phi.topology.builders import annulus, circle, disk, grid_mesh, rectangle, sphere, torus
from phi.topology.chains import Chain, Cochain
from phi.topology.complex import SimplicialComplex
from phi.topology.homology import Homology, betti_numbers, homology
from phi.topology.mesh import Mesh, Pose
from phi.topology.whitney import barycentric_gradients, de_rham_1, hodge_star_1, whitney_field, whitney_mass_1

__all__ = [
    "Chain",
    "Cochain",
    "Homology",
    "Mesh",
    "Pose",
    "SimplicialComplex",
    "annulus",
    "barycentric_gradients",
    "betti_numbers",
    "circle",
    "de_rham_1",
    "disk",
    "grid_mesh",
    "hodge_star_1",
    "homology",
    "rectangle",
    "sphere",
    "torus",
    "whitney_field",
    "whitney_mass_1",
]
