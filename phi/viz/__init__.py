"""Visualization for Phi: meshes, chains, cochains, homology, domains, dynamics.

Needs matplotlib (`pip install -e ".[viz]"`). Every function takes an optional
`ax` and returns it (or a figure), so figures can be composed.
"""

from phi.viz.physics import plot_balance, plot_conserved, plot_domain, plot_system, plot_trajectory
from phi.viz.style import CATEGORICAL, DIVERGING, SEQUENTIAL, new_axes, series_style, style_axes, title
from phi.viz.topology import plot_chain, plot_cochain, plot_field, plot_homology, plot_mesh

__all__ = [
    "CATEGORICAL",
    "DIVERGING",
    "SEQUENTIAL",
    "new_axes",
    "plot_balance",
    "plot_chain",
    "plot_cochain",
    "plot_conserved",
    "plot_domain",
    "plot_field",
    "plot_homology",
    "plot_mesh",
    "plot_system",
    "plot_trajectory",
    "series_style",
    "style_axes",
    "title",
]
