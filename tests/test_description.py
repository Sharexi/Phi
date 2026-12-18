"""Tests for choices of description (phi.core).

The same mechanism must handle frames (rigid motions) and gauges. The gauge
test uses a discrete U(1) potential on the edges of a loop: a gauge change adds
the differences of a vertex function, and the holonomy around the loop is the
invariant content.
"""

from __future__ import annotations

import numpy as np
import pytest

from phi.core import (
    FRAME,
    POINT,
    SCALAR,
    VECTOR,
    Atlas,
    Described,
    Description,
    DescriptionError,
    DescriptionKind,
    DescriptionMismatchError,
    NoTransitionError,
    Transition,
    UnknownRepresentationError,
    check_invariance,
    frame,
    rigid_transition,
    rotation_2d,
)

LAB = frame("lab")
SHIFTED = frame("shifted")
ROTATED = frame("rotated")


@pytest.fixture
def atlas() -> Atlas:
    a = Atlas(FRAME)
    a.add(rigid_transition(LAB, SHIFTED, np.eye(2), [3.0, -1.0]))
    a.add(rigid_transition(SHIFTED, ROTATED, rotation_2d(np.pi / 3), [0.5, 2.0]))
    return a


class TestTransitions:
    def test_points_feel_translations_vectors_do_not(self, atlas: Atlas) -> None:
        p = Described(np.array([1.0, 1.0]), POINT, {FRAME: LAB})
        v = Described(np.array([1.0, 1.0]), VECTOR, {FRAME: LAB})
        assert np.allclose(p.to(SHIFTED, atlas).payload, [4.0, 0.0])
        assert np.allclose(v.to(SHIFTED, atlas).payload, [1.0, 1.0])

    def test_scalars_never_change(self, atlas: Atlas) -> None:
        m = Described(2.5, SCALAR, {FRAME: LAB})
        assert m.to(ROTATED, atlas).payload == 2.5

    def test_round_trip_through_composed_chain(self, atlas: Atlas) -> None:
        rng = np.random.default_rng(0)
        pts = Described(rng.normal(size=(10, 2)), POINT, {FRAME: LAB})
        back = pts.to(ROTATED, atlas).to(LAB, atlas)
        assert np.allclose(back.payload, pts.payload)
        assert back.description(FRAME) == LAB

    def test_composition_matches_step_by_step(self, atlas: Atlas) -> None:
        p = Described(np.array([0.3, -2.0]), POINT, {FRAME: LAB})
        direct = p.to(ROTATED, atlas).payload
        stepwise = p.to(SHIFTED, atlas).to(ROTATED, atlas).payload
        assert np.allclose(direct, stepwise)

    def test_unknown_representation_is_refused(self, atlas: Atlas) -> None:
        q = Described(np.zeros(2), "potential", {FRAME: LAB})
        with pytest.raises(UnknownRepresentationError):
            q.to(SHIFTED, atlas)

    def test_kinds_cannot_be_mixed(self) -> None:
        gauge = Description(DescriptionKind("gauge"), "coulomb")
        with pytest.raises(DescriptionError):
            Transition(LAB, gauge, {})
        with pytest.raises(DescriptionError):
            Atlas(FRAME).add(Transition(gauge, gauge, {}))

    def test_disconnected_descriptions_have_no_transition(self, atlas: Atlas) -> None:
        elsewhere = frame("elsewhere")
        atlas.add(rigid_transition(elsewhere, frame("far"), np.eye(2), [1.0, 0.0]))
        with pytest.raises(NoTransitionError):
            atlas.transition(LAB, elsewhere)

    def test_rigid_transition_rejects_non_rotations(self) -> None:
        with pytest.raises(ValueError):
            rigid_transition(LAB, SHIFTED, [[1.0, 0.0], [0.0, -1.0]], [0.0, 0.0])


class TestNoSilentMixing:
    def test_values_in_different_frames_cannot_be_combined(self, atlas: Atlas) -> None:
        p = Described(np.zeros(2), POINT, {FRAME: LAB})
        q = Described(np.zeros(2), POINT, {FRAME: SHIFTED})
        with pytest.raises(DescriptionMismatchError):
            p.require_same_description(q)
        p.to(SHIFTED, atlas).require_same_description(q)


class TestInvariance:
    def test_distance_between_points_is_physical(self, atlas: Atlas) -> None:
        p = Described(np.array([0.0, 0.0]), POINT, {FRAME: LAB})
        q = Described(np.array([3.0, 4.0]), POINT, {FRAME: LAB})
        assert check_invariance(lambda a, b: np.linalg.norm(a - b), [p, q], atlas)

    def test_a_coordinate_is_not_physical(self, atlas: Atlas) -> None:
        p = Described(np.array([1.0, 2.0]), POINT, {FRAME: LAB})
        assert not check_invariance(lambda a: a[0], p, atlas)

    def test_length_of_a_vector_is_physical(self, atlas: Atlas) -> None:
        v = Described(np.array([1.0, -2.0]), VECTOR, {FRAME: LAB})
        assert check_invariance(np.linalg.norm, v, atlas)


GAUGE = DescriptionKind("gauge")
POTENTIAL = "potential"


def gauge_transition(source: Description, target: Description, lam: np.ndarray) -> Transition:
    """Discrete U(1) gauge change on a loop of n vertices: A_e -> A_e + λ_head - λ_tail.

    Edge e goes from vertex e to vertex e+1 (mod n), so this adds dλ, an exact
    1-cochain.
    """
    d_lam = np.roll(lam, -1) - lam
    return Transition(
        source,
        target,
        actions={POTENTIAL: lambda A: np.asarray(A) + d_lam},
        inverse_actions={POTENTIAL: lambda A: np.asarray(A) - d_lam},
    )


class TestGaugeUsesTheSameMechanism:
    def test_holonomy_is_invariant_but_edge_values_are_not(self) -> None:
        rng = np.random.default_rng(1)
        g0, g1, g2 = (Description(GAUGE, name) for name in ("g0", "g1", "g2"))
        atlas = Atlas(GAUGE)
        atlas.add(gauge_transition(g0, g1, rng.normal(size=6)))
        atlas.add(gauge_transition(g1, g2, rng.normal(size=6)))

        A = Described(rng.normal(size=6), POTENTIAL, {GAUGE: g0})
        assert check_invariance(np.sum, A, atlas)  # holonomy around the loop
        assert not check_invariance(lambda a: a[0], A, atlas)  # one edge value

    def test_frame_and_gauge_tags_coexist(self, atlas: Atlas) -> None:
        g0 = Description(GAUGE, "g0")
        p = Described(np.array([1.0, 0.0]), POINT, {FRAME: LAB, GAUGE: g0})
        moved = p.to(SHIFTED, atlas)
        assert moved.description(GAUGE) == g0
        assert moved.description(FRAME) == SHIFTED
