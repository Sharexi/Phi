"""Choices of description and the transitions between them.

A chart (coordinates on space), a frame (the observer), a gauge (how potentials
are written) and a mesh (how an object is discretized) are all the same kind of
thing in Phi: a *choice of description*, not physics.

This module provides one mechanism for all of them:

- `DescriptionKind`: a family of choices, e.g. "frame" or "gauge".
- `Description`: one choice within a family, e.g. the lab frame.
- `Transition`: the map from one description to another of the same kind. It
  acts on quantities according to their *representation* (a point and a vector
  transform differently under a translation).
- `Atlas`: the registered transitions of one kind. It finds and composes the
  transition between any two connected descriptions.
- `Described`: a value tagged with the descriptions it is expressed in.
  Quantities in different descriptions are never combined silently.
- `check_invariance`: tests whether a quantity is independent of the choice of
  description, i.e. whether it is physical content.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

Action = Callable[[Any], Any]

#: Representation that every transition leaves unchanged, by definition.
SCALAR = "scalar"


class DescriptionError(Exception):
    """Base class for errors about choices of description."""


class DescriptionMismatchError(DescriptionError):
    """Raised when quantities expressed in different descriptions are combined."""


class NoTransitionError(DescriptionError):
    """Raised when no chain of transitions connects two descriptions."""


class UnknownRepresentationError(DescriptionError):
    """Raised when a transition does not know how to act on a representation."""


@dataclass(frozen=True)
class DescriptionKind:
    """A family of description choices, such as "chart", "frame" or "gauge"."""

    name: str

    def __repr__(self) -> str:
        return f"DescriptionKind({self.name!r})"


@dataclass(frozen=True)
class Description:
    """One choice of description within a family, such as the lab frame."""

    kind: DescriptionKind
    name: str

    def __repr__(self) -> str:
        return f"Description({self.kind.name}:{self.name})"


def _frozen(mapping: Mapping[str, Action] | None) -> Mapping[str, Action] | None:
    return None if mapping is None else MappingProxyType(dict(mapping))


@dataclass(frozen=True, eq=False)
class Transition:
    """The map from one description to another of the same kind.

    Args:
        source: Description the transition starts from.
        target: Description the transition arrives at.
        actions: How the transition acts on each representation it knows,
            e.g. ``{"point": f, "vector": g}``. Scalars are always left
            unchanged and need no entry.
        inverse_actions: The actions of the inverse transition, if known.
            When given, the inverse is available through `inverse()` and an
            `Atlas` registers it automatically.
    """

    source: Description
    target: Description
    actions: Mapping[str, Action]
    inverse_actions: Mapping[str, Action] | None = None

    def __post_init__(self) -> None:
        if self.source.kind != self.target.kind:
            raise DescriptionError(
                f"A transition connects descriptions of one kind, got "
                f"{self.source.kind.name} -> {self.target.kind.name}."
            )
        object.__setattr__(self, "actions", _frozen(self.actions))
        object.__setattr__(self, "inverse_actions", _frozen(self.inverse_actions))
        if self.inverse_actions is not None and set(self.inverse_actions) != set(
            self.actions
        ):
            raise DescriptionError(
                "inverse_actions must cover exactly the same representations as actions."
            )

    @property
    def kind(self) -> DescriptionKind:
        return self.source.kind

    @property
    def representations(self) -> frozenset[str]:
        """Representations this transition acts on (scalars are implicit)."""
        return frozenset(self.actions) | {SCALAR}

    @property
    def invertible(self) -> bool:
        return self.inverse_actions is not None

    def apply(self, representation: str, payload: Any) -> Any:
        """Transform a payload of the given representation."""
        if representation == SCALAR:
            return payload
        try:
            action = self.actions[representation]
        except KeyError:
            raise UnknownRepresentationError(
                f"Transition {self.source} -> {self.target} does not act on "
                f"representation {representation!r}; it knows "
                f"{sorted(self.representations)}."
            ) from None
        return action(payload)

    def inverse(self) -> Transition:
        """The transition back from `target` to `source`."""
        if self.inverse_actions is None:
            raise DescriptionError(
                f"Transition {self.source} -> {self.target} has no known inverse."
            )
        return Transition(
            source=self.target,
            target=self.source,
            actions=self.inverse_actions,
            inverse_actions=self.actions,
        )

    def then(self, other: Transition) -> Transition:
        """Compose: first `self`, then `other`.

        The composite acts on the representations both transitions know.
        """
        if self.target != other.source:
            raise DescriptionError(
                f"Cannot compose {self.source} -> {self.target} with "
                f"{other.source} -> {other.target}."
            )
        common = set(self.actions) & set(other.actions)
        actions = {
            rep: (lambda p, f=self.actions[rep], g=other.actions[rep]: g(f(p)))
            for rep in common
        }
        inverse_actions = None
        if self.inverse_actions is not None and other.inverse_actions is not None:
            inverse_actions = {
                rep: (
                    lambda p, f=self.inverse_actions[rep], g=other.inverse_actions[rep]: f(
                        g(p)
                    )
                )
                for rep in common
            }
        return Transition(self.source, other.target, actions, inverse_actions)

    def __repr__(self) -> str:
        return f"Transition({self.source} -> {self.target})"


def identity(description: Description, representations: Iterable[str] = ()) -> Transition:
    """The transition from a description to itself."""
    same = {rep: (lambda p: p) for rep in representations if rep != SCALAR}
    return Transition(description, description, same, same)


class Atlas:
    """The registered transitions between descriptions of one kind.

    The atlas is a groupoid: `transition(a, b)` finds a chain of registered
    transitions from `a` to `b` and composes it.
    """

    def __init__(self, kind: DescriptionKind) -> None:
        self.kind = kind
        self._edges: dict[Description, dict[Description, Transition]] = {}

    def add(self, transition: Transition) -> None:
        """Register a transition (and its inverse, when it is known)."""
        if transition.kind != self.kind:
            raise DescriptionError(
                f"Atlas of kind {self.kind.name} cannot hold a "
                f"{transition.kind.name} transition."
            )
        self._register(transition)
        if transition.invertible:
            self._register(transition.inverse())

    def _register(self, transition: Transition) -> None:
        self._edges.setdefault(transition.source, {})[transition.target] = transition
        self._edges.setdefault(transition.target, {})

    @property
    def descriptions(self) -> frozenset[Description]:
        return frozenset(self._edges)

    def reachable(self, source: Description) -> frozenset[Description]:
        """All descriptions that can be reached from `source`."""
        seen = {source}
        queue = deque([source])
        while queue:
            current = queue.popleft()
            for nxt in self._edges.get(current, {}):
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        return frozenset(seen)

    def transition(self, source: Description, target: Description) -> Transition:
        """The transition from `source` to `target`, composed along a shortest chain."""
        for d in (source, target):
            if d.kind != self.kind:
                raise DescriptionError(
                    f"{d} is not a {self.kind.name} description."
                )
        if source == target:
            return identity(source, self._known_representations(source))

        parents: dict[Description, tuple[Description, Transition]] = {}
        queue = deque([source])
        seen = {source}
        while queue:
            current = queue.popleft()
            if current == target:
                break
            for nxt, edge in self._edges.get(current, {}).items():
                if nxt not in seen:
                    seen.add(nxt)
                    parents[nxt] = (current, edge)
                    queue.append(nxt)
        if target not in parents:
            raise NoTransitionError(f"No chain of transitions from {source} to {target}.")

        chain: list[Transition] = []
        node = target
        while node != source:
            node, edge = parents[node]
            chain.append(edge)
        chain.reverse()
        result = chain[0]
        for edge in chain[1:]:
            result = result.then(edge)
        return result

    def _known_representations(self, description: Description) -> set[str]:
        reps: set[str] = set()
        for edge in self._edges.get(description, {}).values():
            reps |= set(edge.actions)
        return reps


@dataclass(frozen=True, eq=False)
class Described:
    """A value tagged with the descriptions it is expressed in.

    Args:
        payload: The raw value (a number, an array, ...).
        representation: How the value transforms, e.g. "point", "vector",
            "scalar", "potential".
        descriptions: The description chosen for each relevant kind.
    """

    payload: Any
    representation: str
    descriptions: Mapping[DescriptionKind, Description] = field(default_factory=dict)

    def __post_init__(self) -> None:
        tags = dict(self.descriptions)
        for kind, desc in tags.items():
            if desc.kind != kind:
                raise DescriptionError(f"{desc} is filed under kind {kind.name}.")
        object.__setattr__(self, "descriptions", MappingProxyType(tags))

    def description(self, kind: DescriptionKind) -> Description:
        try:
            return self.descriptions[kind]
        except KeyError:
            raise DescriptionError(
                f"This {self.representation} has no {kind.name} description."
            ) from None

    def to(self, target: Description, atlas: Atlas) -> Described:
        """Express the same quantity in another description of one kind."""
        current = self.description(target.kind)
        transition = atlas.transition(current, target)
        new_tags = dict(self.descriptions)
        new_tags[target.kind] = target
        return Described(
            transition.apply(self.representation, self.payload),
            self.representation,
            new_tags,
        )

    def require_same_description(self, other: Described) -> None:
        """Raise unless both values are expressed in exactly the same descriptions."""
        if dict(self.descriptions) != dict(other.descriptions):
            raise DescriptionMismatchError(
                f"Values are expressed in different descriptions: "
                f"{dict(self.descriptions)} vs {dict(other.descriptions)}. "
                f"Convert one with `.to(...)` first."
            )

    def __repr__(self) -> str:
        tags = ", ".join(str(d) for d in self.descriptions.values())
        return f"Described({self.representation}, {self.payload!r}, [{tags}])"


def _close(a: Any, b: Any, atol: float) -> bool:
    try:
        return bool(np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), atol=atol))
    except (TypeError, ValueError):
        return a == b


def check_invariance(
    quantity: Callable[..., Any],
    values: Described | Iterable[Described],
    atlas: Atlas,
    atol: float = 1e-9,
) -> bool:
    """Test whether `quantity` is independent of the choice of description.

    `quantity` is evaluated on `values` (one or several `Described` values,
    all in the same description) and again after re-expressing all of them in
    every description reachable in `atlas`. It is invariant if every result
    agrees within `atol`.
    """
    vals = [values] if isinstance(values, Described) else list(values)
    if not vals:
        raise DescriptionError("check_invariance needs at least one value.")
    for v in vals[1:]:
        vals[0].require_same_description(v)

    start = vals[0].description(atlas.kind)
    reference = quantity(*(v.payload for v in vals))
    for target in atlas.reachable(start):
        moved = [v.to(target, atlas) for v in vals]
        if not _close(quantity(*(m.payload for m in moved)), reference, atol):
            return False
    return True
