"""Who interacts with whom: the graph of a system, up to renumbering.

Vertices are particles, coloured by **kind** (their couplings). Edges are the
pairs that act on each other, coloured by the total force between them. The
graph is read in a normal form, so that one world has one graph however it was
written:

1. all interactions on a pair are added up, and compared as functions: two
   springs of 1 N/m side by side are one of 2 N/m;
2. pairs whose total force vanishes are dropped;
3. pairs with the same force between the same kinds share a colour;
4. the vertices are put in a canonical order.

Two notions of sameness follow. Particles of one kind are identical in
themselves. Particles in one **role** can also be exchanged within this
system: some renumbering that preserves the graph takes one to the other. The
middle and the end of a chain of equal masses are one kind and two roles.
Exchanging within a role is a symmetry of the motion because external fields
are shared by all particles.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np
import sympy as sp

from phi.core.refusal import refuse
from phi.ir import expr as E
from phi.system.bond import DR, Law, Piece, central_law, directed_law

if TYPE_CHECKING:
    from phi.system.system import System

#: Orderings examined before a graph is declared too symmetric to put in canonical form.
MAX_ORDERINGS = 20_000


@dataclass(frozen=True, eq=False)
class Bond:
    """One edge colour: the kinds it joins (a ≤ b) and the law of the force on the first, in the vector Δr."""

    kinds: tuple[int, int]
    law: Law


@dataclass(frozen=True, eq=False)
class InteractionGraph:
    """The normal form of who interacts with whom.

    Attributes:
        kind: For each particle, the index of its kind (kinds sorted by mass, then charge).
        bonds: The edge colours, in canonical order.
        edge: edge[i][j] is 0 for no interaction, else 1 + the index of its bond.
    """

    kind: tuple[int, ...]
    bonds: tuple[Bond, ...]
    edge: tuple[tuple[int, ...], ...]

    @property
    def uniform(self) -> bool:
        """Whether every two particles interact in a way fixed by their kinds alone, so that no graph is needed."""
        seen: dict[tuple[int, int], int] = {}
        N = len(self.kind)
        return all(seen.setdefault(tuple(sorted((self.kind[i], self.kind[j]))), self.edge[i][j]) == self.edge[i][j]
                   for i in range(N) for j in range(i + 1, N))

    @cached_property
    def components(self) -> list[tuple[int, ...]]:
        """The parts of the system that do not act on each other."""
        left, out = set(range(len(self.kind))), []
        while left:
            stack = [min(left)]
            part = set(stack)
            while stack:
                i = stack.pop()
                new = {j for j in left if self.edge[i][j] and j not in part}
                part |= new
                stack += new
            left -= part
            out.append(tuple(sorted(part)))
        return out

    @cached_property
    def _marked(self) -> list[tuple[tuple, list[int]]]:
        """For each particle: the canonical form of its component with that particle singled out, and the order."""
        out: list[Any] = [None] * len(self.kind)
        for part in self.components:
            for i in part:
                out[i] = self._canonical(part, i)
        return out

    @cached_property
    def roles(self) -> list[tuple[int, ...]]:
        """Particles that a renumbering preserving the graph can exchange."""
        groups: dict[tuple, list[int]] = {}
        for i, (form, _) in enumerate(self._marked):
            groups.setdefault(form, []).append(i)
        return [tuple(g) for g in groups.values()]

    def renumberings(self) -> list[list[int]]:
        """Renumberings p (i → p[i]) that preserve the graph, enough to connect every two particles of a role."""
        out = []
        home = {i: part for part in self.components for i in part}
        for role in self.roles:
            for other in role[1:]:
                here, there = self._marked[role[0]][1], self._marked[other][1]
                p = list(range(len(self.kind)))
                for a, b in zip(here, there):
                    p[a] = b
                if home[role[0]] != home[other]:  # exchange the two components
                    for a, b in zip(here, there):
                        p[b] = a
                out.append(p)
        return out

    @cached_property
    def canonical(self) -> tuple[tuple, list[int]]:
        """(form, order): the same form for every numbering, and the particles in canonical order."""
        parts = sorted((self._canonical(part, None) for part in self.components), key=lambda x: x[0])
        return tuple(form for form, _ in parts), [i for _, order in parts for i in order]

    def _canonical(self, part: tuple[int, ...], marked: int | None) -> tuple[tuple, list[int]]:
        """Refine by neighbours; when that stops, single out each candidate in turn and keep the smallest form."""
        edge = self.edge
        best: list[Any] = [None, None]
        tried = 0

        def refine(color: dict[int, int]) -> dict[int, int]:
            while True:
                sign = {i: (color[i], tuple(sorted((edge[i][j], color[j]) for j in part if edge[i][j]))) for i in part}
                rank = {s: k for k, s in enumerate(sorted(set(sign.values())))}
                new = {i: rank[sign[i]] for i in part}
                if len(rank) == len(set(color.values())):
                    return new
                color = new

        def twins(i: int, j: int) -> bool:
            return all(edge[i][k] == edge[j][k] for k in part if k not in (i, j))

        def search(color: dict[int, int]) -> None:
            nonlocal tried
            color = refine(color)
            cells: dict[int, list[int]] = {}
            for i in part:
                cells.setdefault(color[i], []).append(i)
            open_cells = [c for c in sorted(cells) if len(cells[c]) > 1]
            if not open_cells:
                tried += 1
                if tried > MAX_ORDERINGS:
                    raise refuse("unsupported", "interaction graph", "it has too many symmetries to be put in canonical form",
                                 expected=f"at most {MAX_ORDERINGS} orderings", found=f"{len(part)} connected particles")
                order = sorted(part, key=lambda i: color[i])
                form = (tuple(self.kind[i] for i in order),
                        tuple((a, b, edge[i][j]) for a, i in enumerate(order) for b, j in enumerate(order)
                              if a < b and edge[i][j]),
                        -1 if marked is None else order.index(marked))
                if best[0] is None or form < best[0]:
                    best[:] = [form, order]
                return
            cell = cells[open_cells[0]]
            tried_here: list[int] = []
            for i in cell:
                if any(twins(i, j) for j in tried_here):
                    continue  # exchanging the two changes nothing, so one is enough
                tried_here.append(i)
                search({k: 2 * c + (1 if k in cell and k != i else 0) for k, c in color.items()})

        search({i: 2 * self.kind[i] + (1 if i == marked else 0) for i in part})
        return best[0], best[1]


def interaction_graph(system: System) -> InteractionGraph:
    """The normal form of the interactions of a system."""
    from phi.system.interactions import vanishes
    from phi.system.system import System

    N = len(system.particles)
    couplings = [(float(p.mass.value), None if p.charge is None else float(p.charge.value)) for p in system.particles]
    kinds = sorted(set(couplings), key=lambda c: (c[0], float("-inf") if c[1] is None else c[1]))
    kind = tuple(kinds.index(c) for c in couplings)
    member = {k: system.particles[kind.index(k)] for k in range(len(kinds))}

    # Which interactions act on which pair. Pairs treated alike are examined once.
    alike: dict[tuple, list[tuple[int, int]]] = {}
    for i in range(N):
        for j in range(i + 1, N):
            on = tuple(k for k, x in enumerate(system.interactions) if x.joins(i, j))
            if on:
                alike.setdefault((*sorted((kind[i], kind[j])), on), []).append((i, j))

    found: list[tuple[tuple[int, int], Law, sp.Matrix, Any, list[tuple[int, int]]]] = []
    for (a, b, on), pairs in alike.items():
        two = System(system.dim, frame=system.frame)
        for k in (a, b):
            two.particle(member[k].mass, member[k].charge)
        for k in on:
            two.add(system.interactions[k].between_all())
        th = two.theory()
        law, force = _law(th)
        if law.nothing:
            continue  # nothing acts between these two after all
        for kinds_, other, there, sig, same in found:
            if kinds_ != (a, b):
                continue
            equal = law.key == other.key
            if not equal and not (law.canonical and other.canonical):
                jumps = [[(p.start, p.jump) for p in x.pieces if p.jump != 0] for x in (law, other)]
                equal = jumps[0] == jumps[1] and vanishes(force - there, sig, sp.Matrix.vstack(force, there))
            if equal:
                same += pairs
                break
        else:
            found.append(((a, b), law, force, th.sig, list(pairs)))

    bonds = sorted(((k, law, pairs) for k, law, _, _, pairs in found), key=lambda x: (x[0], x[1].key))
    edge = np.zeros((N, N), dtype=int)
    for c, (_, _, pairs) in enumerate(bonds, 1):
        for i, j in pairs:
            edge[i, j] = edge[j, i] = c
    return InteractionGraph(kind, tuple(Bond(k, law) for k, law, _ in bonds), tuple(map(tuple, edge.tolist())))


def _law(two: Any) -> tuple[Law, sp.Matrix]:
    """The total law between the two particles of a pair, and the force on the first as components."""
    from phi.mechanics.surfaces import Surfaces
    from phi.system.interactions import in_distance, vanishes

    sig = two.sig
    first, second = sig.position(0), sig.position(1)
    force = sp.Matrix(sig.substitute(two.pair_force(0, 1)))
    whole = [in_distance(term.potentials[0, 1], first - second, second - first) for term in two.interactions]
    if None not in whole:
        return central_law(sig.substitute(sum(whole, sp.Integer(0)))), force
    if any(x.jump != 0 for x in Surfaces(two).items):
        raise refuse("unsupported", "bond", "a jump of the potential must depend on |Δr| alone to be written as a law of the bond")
    parts = sp.Matrix.vstack(*(two.pair_force(0, 1, t.name) for t in two.interactions))
    if vanishes(force, sig, parts):
        return Law((Piece(sp.Integer(0), sp.Integer(0), E.num(0)),), True), force
    apart = sp.symbols(f"d_:{sig.dim}", real=True)
    moved = force.subs({x: y + d for x, y, d in zip(first, second, apart)}, simultaneous=True).applyfunc(sp.expand)
    if not moved.free_symbols & set(second):
        return directed_law(moved, {d: DR for d in apart}), force
    # It depends on where the pair is, not only on Δr: the positions have to be named.
    places = {x: E.X - E.ORIGIN for x in first} | {x: E.Y - E.ORIGIN for x in second}
    return directed_law(force, places), force


def pairs_of(edges: Sequence[tuple[int, int]]) -> frozenset[tuple[int, int]]:
    """Edges as a set of pairs i < j. Repeats and self-interaction are refused."""
    out = [tuple(sorted((int(i), int(j)))) for i, j in edges]
    loops = [e for e in out if e[0] == e[1]]
    if loops:
        raise refuse("malformed", "edges", "a particle does not interact with itself", found=loops)
    twice = sorted({e for e in out if out.count(e) > 1})
    if twice:
        raise refuse("undetermined", "edges", "an edge is listed twice: is it one bond or two?", found=twice,
                     remedy="list it once, or add the interaction twice")
    return frozenset(out)
