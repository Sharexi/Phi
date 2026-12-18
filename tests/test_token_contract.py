"""Compliance, round-trip, and heterogeneous batching tests for PhiTok v0.1."""

from __future__ import annotations

import math

import numpy as np
import pytest

from phi.tokenizer import (
    DIMENSIONLESS,
    EXTENSION_ID_START,
    PHITOK_VERSION,
    ContractViolationError,
    Dimension,
    PhiToken,
    PhiTokenStream,
    PhiVocab,
    TokenModality,
    collate_streams,
    scale_split,
)


def _build_1d_heat_stream() -> PhiTokenStream:
    """Build a valid 1D heat equation multimodal stream (scalar field u, param alpha)."""
    temp_dim = Dimension(Theta=1.0).to_tuple()
    diff_dim = Dimension(L=2.0, T=-1.0).to_tuple()
    dt_dim = Dimension(T=-1.0).to_tuple()
    lap_dim = Dimension(L=-2.0).to_tuple()
    rate_dim = Dimension(T=-1.0, Theta=1.0).to_tuple()

    tokens = (
        PhiToken.special(PhiVocab.SYS_START),
        PhiToken.special(PhiVocab.DECL_START),
        PhiToken(
            modality=TokenModality.SYMBOLIC,
            vocab_id=PhiVocab.FIELD_DECL,
            entity_id=0,
            tensor_rank=0,
            dim_vec=temp_dim,
            log10_scale=2.0,
        ),
        PhiToken(
            modality=TokenModality.SYMBOLIC,
            vocab_id=PhiVocab.PARAM_DECL,
            entity_id=1,
            dim_vec=diff_dim,
            log10_scale=-4.0,
            payload=(1.0,),
        ),
        PhiToken(
            modality=TokenModality.BOUNDARY,
            vocab_id=PhiVocab.BC_DECL,
            bc_id=0,
        ),
        # Governing law: dt(u) - alpha * laplacian(u) = 0
        PhiToken.special(PhiVocab.LAW_START),
        PhiToken(modality=TokenModality.SYMBOLIC, vocab_id=PhiVocab.SUB, dim_vec=rate_dim),
        PhiToken(modality=TokenModality.SYMBOLIC, vocab_id=PhiVocab.DT, dim_vec=dt_dim),
        PhiToken(modality=TokenModality.SYMBOLIC, vocab_id=PhiVocab.FIELD_REF, entity_id=0, dim_vec=temp_dim, log10_scale=2.0),
        PhiToken(modality=TokenModality.SYMBOLIC, vocab_id=PhiVocab.MUL, dim_vec=rate_dim),
        PhiToken(modality=TokenModality.SYMBOLIC, vocab_id=PhiVocab.PARAM_REF, entity_id=1, dim_vec=diff_dim, log10_scale=-4.0),
        PhiToken(modality=TokenModality.SYMBOLIC, vocab_id=PhiVocab.LAPLACIAN, dim_vec=lap_dim),
        PhiToken(modality=TokenModality.SYMBOLIC, vocab_id=PhiVocab.FIELD_REF, entity_id=0, dim_vec=temp_dim, log10_scale=2.0),
        # Boundary condition
        PhiToken.special(PhiVocab.BC_START),
        PhiToken(
            modality=TokenModality.BOUNDARY,
            vocab_id=PhiVocab.BC_DIRICHLET,
            entity_id=0,
            bc_id=0,
            dim_vec=temp_dim,
            payload=(0.0,),
        ),
        # Field state sample
        PhiToken.special(PhiVocab.FIELD_START),
        PhiToken(
            modality=TokenModality.FIELD,
            vocab_id=PhiVocab.FIELD_POINT,
            entity_id=0,
            dim_vec=temp_dim,
            log10_scale=2.0,
            coords=(0.5, 0.0, 0.0, 0.1),
            coord_mask=(True, False, False, True),
            payload=(0.73,),
        ),
        PhiToken.special(PhiVocab.SYS_END),
    )
    return PhiTokenStream(tokens=tokens, metadata={"system": "heat_1d"})


def _build_2d_vector_stream() -> PhiTokenStream:
    """Build a valid 2D vector field stream (2-component payload + SDF geometry)."""
    vel_dim = Dimension(L=1.0, T=-1.0).to_tuple()
    len_dim = Dimension(L=1.0).to_tuple()

    tokens = (
        PhiToken.special(PhiVocab.SYS_START),
        PhiToken.special(PhiVocab.DECL_START),
        PhiToken(
            modality=TokenModality.SYMBOLIC,
            vocab_id=PhiVocab.FIELD_DECL,
            entity_id=0,
            tensor_rank=1,
            dim_vec=vel_dim,
        ),
        PhiToken(
            modality=TokenModality.BOUNDARY,
            vocab_id=PhiVocab.BC_DECL,
            bc_id=0,
        ),
        PhiToken.special(PhiVocab.GEOM_START),
        PhiToken(
            modality=TokenModality.GEOMETRY,
            vocab_id=PhiVocab.DOM_SDF_SAMPLE,
            dim_vec=len_dim,
            coords=(1.2, 0.5, 0.0, 0.0),
            coord_mask=(True, True, False, False),
            payload=(-0.15,),
        ),
        PhiToken(
            modality=TokenModality.BOUNDARY,
            vocab_id=PhiVocab.DOM_BOUNDARY_SAMPLE,
            bc_id=0,
            coords=(1.0, 0.7, 0.0, 0.0),
            coord_mask=(True, True, False, False),
            payload=(0.0, 1.0),  # outward normal
        ),
        PhiToken.special(PhiVocab.FIELD_START),
        PhiToken(
            modality=TokenModality.FIELD,
            vocab_id=PhiVocab.FIELD_POINT,
            entity_id=0,
            tensor_rank=1,
            dim_vec=vel_dim,
            coords=(2.5, 0.5, 0.0, 1.0),
            coord_mask=(True, True, False, True),
            payload=(0.82, -0.04),
        ),
        PhiToken.special(PhiVocab.SYS_END),
    )
    return PhiTokenStream(tokens=tokens, metadata={"system": "channel_2d"})


class TestDimensionAndScaling:
    def test_dimension_algebra_and_fractional_powers(self) -> None:
        length = Dimension(L=1.0)
        time = Dimension(T=1.0)
        vel = length / time
        assert vel == Dimension(L=1.0, T=-1.0)
        # Quantum 3D wavefunction has dimension L^(-3/2)
        psi_dim = length ** -1.5
        assert psi_dim == Dimension(L=-1.5)
        assert DIMENSIONLESS.to_array().dtype == np.float32

    def test_scale_split_reconstructs_extreme_scales(self) -> None:
        hbar = 1.054571817e-34
        payload, log10_s = scale_split([hbar])
        assert abs(payload[0] - 1.0) < 1e-6
        assert math.isclose(payload[0] * (10.0**log10_s), hbar, rel_tol=1e-6)

        zeros, zero_scale = scale_split([0.0, 0.0])
        assert zeros == (0.0, 0.0) and zero_scale == 0.0


class TestPhiTokenValidation:
    def test_valid_streams_pass(self) -> None:
        _build_1d_heat_stream().validate()
        _build_2d_vector_stream().validate()

    def test_rejects_missing_framing(self) -> None:
        bad = PhiTokenStream(tokens=(PhiToken.special(PhiVocab.SYS_START),))
        with pytest.raises(ContractViolationError, match="SYS_END"):
            bad.validate()

    def test_rejects_undeclared_entity_ref(self) -> None:
        bad = PhiTokenStream(
            tokens=(
                PhiToken.special(PhiVocab.SYS_START),
                PhiToken(modality=TokenModality.SYMBOLIC, vocab_id=PhiVocab.FIELD_REF, entity_id=99),
                PhiToken.special(PhiVocab.SYS_END),
            )
        )
        with pytest.raises(ContractViolationError, match="undeclared entity_id=99"):
            bad.validate()

    def test_rejects_undeclared_bc_id(self) -> None:
        bad = PhiTokenStream(
            tokens=(
                PhiToken.special(PhiVocab.SYS_START),
                PhiToken(modality=TokenModality.BOUNDARY, vocab_id=PhiVocab.BC_DIRICHLET, bc_id=3),
                PhiToken.special(PhiVocab.SYS_END),
            )
        )
        with pytest.raises(ContractViolationError, match="undeclared bc_id=3"):
            bad.validate()

    def test_rejects_pad_inside_canonical_stream(self) -> None:
        bad = PhiTokenStream(
            tokens=(
                PhiToken.special(PhiVocab.SYS_START),
                PhiToken.special(PhiVocab.PAD),
                PhiToken.special(PhiVocab.SYS_END),
            )
        )
        with pytest.raises(ContractViolationError, match="PAD"):
            bad.validate()

    def test_rejects_non_finite_payload(self) -> None:
        bad = PhiTokenStream(
            tokens=(
                PhiToken.special(PhiVocab.SYS_START),
                PhiToken(modality=TokenModality.SYMBOLIC, vocab_id=PhiVocab.CONST_NUM, payload=(float("nan"),)),
                PhiToken.special(PhiVocab.SYS_END),
            )
        )
        with pytest.raises(ContractViolationError, match="non-finite"):
            bad.validate()

    def test_allows_registered_extension_ids(self) -> None:
        custom_id = EXTENSION_ID_START + 1
        stream = PhiTokenStream(
            tokens=(
                PhiToken.special(PhiVocab.SYS_START),
                PhiToken(modality=TokenModality.SYMBOLIC, vocab_id=custom_id),
                PhiToken.special(PhiVocab.SYS_END),
            ),
            metadata={"extensions": {"CUSTOM_QUANTUM_GATE": custom_id}},
        )
        stream.validate()

        unregistered = PhiTokenStream(tokens=stream.tokens)
        with pytest.raises(ContractViolationError, match="unknown vocab_id"):
            unregistered.validate()


class TestSerializationAndBatching:
    def test_tensor_round_trip_is_lossless(self) -> None:
        original = _build_2d_vector_stream()
        tensors = original.to_tensors()

        assert tensors["modality"].dtype == np.uint8
        assert tensors["vocab_id"].dtype == np.int32
        assert tensors["dim_vec"].shape == (len(original), 7)
        assert tensors["coords"].shape == (len(original), 4)
        assert tensors["payload"].shape == (len(original), 2)

        reconstructed = PhiTokenStream.from_tensors(
            tensors, metadata=original.metadata, version=PHITOK_VERSION
        )
        assert len(reconstructed) == len(original)
        for a, b in zip(original.tokens, reconstructed.tokens):
            assert a.modality == b.modality
            assert a.vocab_id == b.vocab_id
            assert a.entity_id == b.entity_id
            assert a.bc_id == b.bc_id
            assert a.tensor_rank == b.tensor_rank
            np.testing.assert_allclose(a.dim_vec, b.dim_vec, rtol=1e-6)
            np.testing.assert_allclose(a.coords, b.coords, rtol=1e-6)
            assert a.coord_mask == b.coord_mask
            np.testing.assert_allclose(a.payload, b.payload, rtol=1e-6)

    def test_json_round_trip(self) -> None:
        original = _build_1d_heat_stream()
        restored = PhiTokenStream.from_json(original.to_json())
        assert restored == original

    def test_heterogeneous_batch_collation(self) -> None:
        s1 = _build_1d_heat_stream()      # length 18, max payload width 1
        s2 = _build_2d_vector_stream()    # length 10, max payload width 2

        batch = collate_streams([s1, s2])
        assert batch["vocab_id"].shape == (2, len(s1))
        assert batch["payload"].shape == (2, len(s1), 2)
        assert batch["attention_mask"][0].all()
        assert batch["attention_mask"][1, : len(s2)].all()
        assert not batch["attention_mask"][1, len(s2) :].any()
        assert np.all(batch["vocab_id"][1, len(s2) :] == int(PhiVocab.PAD))
        assert np.all(batch["entity_id"][1, len(s2) :] == -1)

        # Unbatch item 1 back to exact original stream
        unbatched_s2 = PhiTokenStream.from_tensors(
            {k: v[1] for k, v in batch.items()}, metadata=s2.metadata
        )
        assert len(unbatched_s2) == len(s2)
        unbatched_s2.validate()
