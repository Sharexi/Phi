"""Reference implementation of the PhiTok v0.1 Open Physics Tokenization Contract.

Superseded: kept for reference until tokenization is redesigned on top of the
new IR (see `docs/design/`). See `docs/token_contract.md` for the original RFC.

This module provides:
- `TokenModality` and `PhiVocab`: canonical reserved token taxonomy.
- `Dimension`: 7-vector SI dimensional exponents [L, M, T, I, Theta, N, J].
- `PhiToken`: single physically grounded multimodal token.
- `PhiTokenStream`: validated sequence of `PhiToken`s with lossless SoA tensor
  packing (`to_tensors` / `from_tensors`) and JSON serialization.
- `collate_streams`: heterogeneous multi-system batching for PyTorch / JAX /
  Hugging Face / Safetensors workflows.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

import numpy as np

PHITOK_VERSION = "0.1.0"
SI_BASES: tuple[str, ...] = ("L", "M", "T", "I", "Theta", "N", "J")
EXTENSION_ID_START = 256


class ContractViolationError(ValueError):
    """Raised when a PhiToken or PhiTokenStream violates PhiTok v0.1 rules."""


class TokenModality(IntEnum):
    """High-level modality tag carried by every PhiToken."""

    SPECIAL = 0
    SYMBOLIC = 1
    GEOMETRY = 2
    BOUNDARY = 3
    FIELD = 4


class PhiVocab(IntEnum):
    """Canonical PhiTok v0.1 vocabulary (IDs 0..255 reserved; >=256 extensions)."""

    # 0..15: Framing & Structure
    PAD = 0
    SYS_START = 1
    SYS_END = 2
    DECL_START = 3
    LAW_START = 4
    BC_START = 5
    IC_START = 6
    SYM_START = 7
    GEOM_START = 8
    FIELD_START = 9
    SEP = 10

    # 16..47: Declarations & References
    DOM_DECL = 16
    FIELD_DECL = 17
    PARAM_DECL = 18
    BC_DECL = 19
    FIELD_REF = 24
    PARAM_REF = 25
    COORD_REF = 26
    BC_REF = 27
    CONST_NUM = 28

    # 48..95: Algebraic & Tensor Operators
    EQ = 48
    ADD = 49
    SUB = 50
    MUL = 51
    DIV = 52
    POW = 53
    NEG = 54
    DOT = 56
    CROSS = 57
    OUTER = 58
    NORM = 59
    SIN = 64
    COS = 65
    EXP = 66
    LOG = 67

    # 96..127: Differential & Integral Operators
    DT = 96
    DTT = 97
    DX = 98
    DY = 99
    DZ = 100
    GRAD = 104
    DIV_OP = 105
    CURL = 106
    LAPLACIAN = 107
    ADVECT = 108
    INTEGRAL = 112

    # 128..159: Boundary & Initial Conditions
    BC_DIRICHLET = 128
    BC_NEUMANN = 129
    BC_ROBIN = 130
    BC_PERIODIC = 131
    IC_VALUE = 136
    IC_DERIV = 137

    # 160..191: Symmetries & Conservation Laws
    SYM_TRANSLATION = 160
    SYM_ROTATION = 161
    SYM_SE2 = 162
    SYM_SE3 = 163
    SYM_GALILEAN = 164
    SYM_SCALE = 165
    SYM_TIME_SHIFT = 166
    SYM_LORENTZ = 167
    CONS_MASS = 176
    CONS_MOMENTUM = 177
    CONS_ENERGY = 178
    CONS_CHARGE = 179

    # 192..223: Continuous Geometry & Field Samples
    DOM_SDF_SAMPLE = 192
    DOM_BOUNDARY_SAMPLE = 193
    FIELD_POINT = 200
    FIELD_PATCH = 201
    MESH_NODE = 202
    SPECTRAL_MODE = 203


_CORE_VOCAB_IDS: frozenset[int] = frozenset(int(v) for v in PhiVocab)

_ENTITY_DECL_IDS: frozenset[int] = frozenset(
    {int(PhiVocab.FIELD_DECL), int(PhiVocab.PARAM_DECL)}
)
_ENTITY_REF_IDS: frozenset[int] = frozenset(
    {
        int(PhiVocab.FIELD_REF),
        int(PhiVocab.PARAM_REF),
        int(PhiVocab.FIELD_POINT),
        int(PhiVocab.FIELD_PATCH),
        int(PhiVocab.MESH_NODE),
        int(PhiVocab.SPECTRAL_MODE),
    }
)
_BC_USE_IDS: frozenset[int] = frozenset(
    {
        int(PhiVocab.BC_REF),
        int(PhiVocab.BC_DIRICHLET),
        int(PhiVocab.BC_NEUMANN),
        int(PhiVocab.BC_ROBIN),
        int(PhiVocab.BC_PERIODIC),
        int(PhiVocab.DOM_BOUNDARY_SAMPLE),
    }
)


@dataclass(frozen=True)
class Dimension:
    """SI base dimensional exponents [L, M, T, I, Theta, N, J].

    Stored as floats to naturally support fractional exponents (e.g., quantum
    wavefunctions with dimension L^(-3/2)).
    """

    L: float = 0.0
    M: float = 0.0
    T: float = 0.0
    I: float = 0.0
    Theta: float = 0.0
    N: float = 0.0
    J: float = 0.0

    def to_tuple(self) -> tuple[float, float, float, float, float, float, float]:
        return (self.L, self.M, self.T, self.I, self.Theta, self.N, self.J)

    def to_array(self) -> np.ndarray:
        return np.array(self.to_tuple(), dtype=np.float32)

    @classmethod
    def from_sequence(cls, values: Sequence[float] | np.ndarray) -> Dimension:
        arr = [float(v) for v in values]
        if len(arr) != 7:
            raise ContractViolationError(
                f"Dimension vector must have length 7 [L, M, T, I, Theta, N, J], got {len(arr)}."
            )
        return cls(*arr)

    def __mul__(self, other: Dimension) -> Dimension:
        if not isinstance(other, Dimension):
            return NotImplemented
        return Dimension(*(a + b for a, b in zip(self.to_tuple(), other.to_tuple())))

    def __truediv__(self, other: Dimension) -> Dimension:
        if not isinstance(other, Dimension):
            return NotImplemented
        return Dimension(*(a - b for a, b in zip(self.to_tuple(), other.to_tuple())))

    def __pow__(self, exponent: float) -> Dimension:
        exp = float(exponent)
        return Dimension(*(a * exp for a in self.to_tuple()))


DIMENSIONLESS = Dimension()


def scale_split(values: Sequence[float] | np.ndarray) -> tuple[tuple[float, ...], float]:
    """Split physical values into (O(1) normalized payload, log10_scale).

    Guarantees `v_phys ≈ payload * 10**log10_scale`. If all values are zero,
    returns `(zeros, 0.0)`.
    """
    arr = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ContractViolationError("scale_split received non-finite values.")
    max_abs = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    if max_abs == 0.0:
        return tuple(0.0 for _ in arr.ravel()), 0.0
    log10_scale = math.log10(max_abs)
    scale = 10.0**log10_scale
    normalized = (arr / scale).ravel()
    return tuple(float(v) for v in normalized), float(log10_scale)


@dataclass(frozen=True)
class PhiToken:
    """A single physically grounded token conforming to PhiTok v0.1."""

    modality: TokenModality
    vocab_id: int
    entity_id: int = -1
    bc_id: int = -1
    tensor_rank: int = 0
    dim_vec: tuple[float, float, float, float, float, float, float] = (
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    log10_scale: float = 0.0
    coords: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    coord_mask: tuple[bool, bool, bool, bool] = (False, False, False, False)
    payload: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "modality", TokenModality(int(self.modality)))
        object.__setattr__(self, "vocab_id", int(self.vocab_id))
        object.__setattr__(self, "entity_id", int(self.entity_id))
        object.__setattr__(self, "bc_id", int(self.bc_id))
        object.__setattr__(self, "tensor_rank", int(self.tensor_rank))
        object.__setattr__(self, "log10_scale", float(self.log10_scale))

        if isinstance(self.dim_vec, Dimension):
            dim_tuple = self.dim_vec.to_tuple()
        else:
            dim_tuple = tuple(float(v) for v in self.dim_vec)
        if len(dim_tuple) != 7:
            raise ContractViolationError(
                f"dim_vec must have length 7, got {len(dim_tuple)}."
            )
        object.__setattr__(self, "dim_vec", dim_tuple)

        coords_tuple = tuple(float(v) for v in self.coords)
        if len(coords_tuple) != 4:
            raise ContractViolationError(
                f"coords must have length 4 (x, y, z, t), got {len(coords_tuple)}."
            )
        object.__setattr__(self, "coords", coords_tuple)

        mask_tuple = tuple(bool(v) for v in self.coord_mask)
        if len(mask_tuple) != 4:
            raise ContractViolationError(
                f"coord_mask must have length 4, got {len(mask_tuple)}."
            )
        object.__setattr__(self, "coord_mask", mask_tuple)

        payload_tuple = tuple(float(v) for v in self.payload)
        object.__setattr__(self, "payload", payload_tuple)

        if self.tensor_rank < 0 or self.tensor_rank > 255:
            raise ContractViolationError(
                f"tensor_rank must be in [0, 255], got {self.tensor_rank}."
            )

    @classmethod
    def special(cls, vocab: PhiVocab) -> PhiToken:
        """Create a framing/structural special token."""
        return cls(modality=TokenModality.SPECIAL, vocab_id=int(vocab))

    def to_dict(self) -> dict[str, Any]:
        return {
            "modality": int(self.modality),
            "vocab_id": self.vocab_id,
            "entity_id": self.entity_id,
            "bc_id": self.bc_id,
            "tensor_rank": self.tensor_rank,
            "dim_vec": list(self.dim_vec),
            "log10_scale": self.log10_scale,
            "coords": list(self.coords),
            "coord_mask": list(self.coord_mask),
            "payload": list(self.payload),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PhiToken:
        return cls(
            modality=TokenModality(data["modality"]),
            vocab_id=int(data["vocab_id"]),
            entity_id=int(data.get("entity_id", -1)),
            bc_id=int(data.get("bc_id", -1)),
            tensor_rank=int(data.get("tensor_rank", 0)),
            dim_vec=tuple(float(v) for v in data.get("dim_vec", (0.0,) * 7)),
            log10_scale=float(data.get("log10_scale", 0.0)),
            coords=tuple(float(v) for v in data.get("coords", (0.0,) * 4)),
            coord_mask=tuple(bool(v) for v in data.get("coord_mask", (False,) * 4)),
            payload=tuple(float(v) for v in data.get("payload", ())),
        )


@dataclass(frozen=True)
class PhiTokenStream:
    """Validated multimodal sequence of PhiTokens for one physical system."""

    tokens: tuple[PhiToken, ...]
    version: str = PHITOK_VERSION
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "tokens", tuple(self.tokens))

    def __len__(self) -> int:
        return len(self.tokens)

    def validate(self) -> None:
        """Enforce all PhiTok v0.1 compliance invariants.

        Raises:
            ContractViolationError: describing the first contract violation found.
        """
        if not isinstance(self.version, str) or not self.version.startswith("0.1."):
            raise ContractViolationError(
                f"Unsupported PhiTok version '{self.version}'; expected '0.1.x'."
            )

        if len(self.tokens) == 0:
            raise ContractViolationError("PhiTokenStream cannot be empty.")

        if self.tokens[0].vocab_id != int(PhiVocab.SYS_START):
            raise ContractViolationError(
                "PhiTokenStream must begin with PhiVocab.SYS_START."
            )
        if self.tokens[-1].vocab_id != int(PhiVocab.SYS_END):
            raise ContractViolationError(
                "PhiTokenStream must end with PhiVocab.SYS_END."
            )

        extensions: Mapping[str, int] = self.metadata.get("extensions", {})
        allowed_ext_ids: set[int] = set()
        for ext_name, ext_id in extensions.items():
            if not isinstance(ext_id, int) or ext_id < EXTENSION_ID_START:
                raise ContractViolationError(
                    f"Extension '{ext_name}' has invalid ID {ext_id}; "
                    f"extension IDs must be integers >= {EXTENSION_ID_START}."
                )
            allowed_ext_ids.add(ext_id)

        declared_entities: set[int] = set()
        declared_bcs: set[int] = set()

        for idx, tok in enumerate(self.tokens):
            vid = tok.vocab_id

            if vid == int(PhiVocab.PAD):
                raise ContractViolationError(
                    f"Token {idx}: PAD (0) is forbidden inside an unbatched canonical stream."
                )

            if vid not in _CORE_VOCAB_IDS and vid not in allowed_ext_ids:
                raise ContractViolationError(
                    f"Token {idx}: unknown vocab_id={vid}. Core IDs are in PhiVocab; "
                    f"custom IDs (>= {EXTENSION_ID_START}) must be registered in metadata['extensions']."
                )

            # Numerical finiteness checks
            if not math.isfinite(tok.log10_scale):
                raise ContractViolationError(
                    f"Token {idx}: non-finite log10_scale={tok.log10_scale}."
                )
            if not all(math.isfinite(v) for v in tok.dim_vec):
                raise ContractViolationError(f"Token {idx}: non-finite value in dim_vec.")
            if not all(math.isfinite(v) for v in tok.coords):
                raise ContractViolationError(f"Token {idx}: non-finite value in coords.")
            if not all(math.isfinite(v) for v in tok.payload):
                raise ContractViolationError(f"Token {idx}: non-finite value in payload.")

            # Entity declaration & reference checks
            if vid in _ENTITY_DECL_IDS:
                if tok.entity_id < 0:
                    raise ContractViolationError(
                        f"Token {idx}: declaration vocab_id={vid} requires entity_id >= 0."
                    )
                if tok.entity_id in declared_entities:
                    raise ContractViolationError(
                        f"Token {idx}: duplicate declaration for entity_id={tok.entity_id}."
                    )
                declared_entities.add(tok.entity_id)

            if vid == int(PhiVocab.BC_DECL):
                if tok.bc_id < 0:
                    raise ContractViolationError(
                        f"Token {idx}: BC_DECL requires bc_id >= 0."
                    )
                if tok.bc_id in declared_bcs:
                    raise ContractViolationError(
                        f"Token {idx}: duplicate declaration for bc_id={tok.bc_id}."
                    )
                declared_bcs.add(tok.bc_id)

        # Second pass: verify all references point to declared entities / BCs
        for idx, tok in enumerate(self.tokens):
            vid = tok.vocab_id
            if vid in _ENTITY_REF_IDS:
                if tok.entity_id not in declared_entities:
                    raise ContractViolationError(
                        f"Token {idx}: vocab_id={vid} references undeclared entity_id={tok.entity_id}."
                    )
            if vid in _BC_USE_IDS and tok.bc_id >= 0:
                if tok.bc_id not in declared_bcs:
                    raise ContractViolationError(
                        f"Token {idx}: vocab_id={vid} references undeclared bc_id={tok.bc_id}."
                    )

    def to_tensors(
        self,
        max_payload_dim: int | None = None,
        validate: bool = True,
    ) -> dict[str, np.ndarray]:
        """Pack this stream into contiguous Structure-of-Arrays (SoA) NumPy arrays."""
        if validate:
            self.validate()

        n = len(self.tokens)
        observed_p = max((len(t.payload) for t in self.tokens), default=0)
        p_dim = max(observed_p, 1) if max_payload_dim is None else max_payload_dim
        if p_dim < observed_p:
            raise ContractViolationError(
                f"max_payload_dim={p_dim} is smaller than token payload width {observed_p}."
            )

        modality = np.empty((n,), dtype=np.uint8)
        vocab_id = np.empty((n,), dtype=np.int32)
        entity_id = np.empty((n,), dtype=np.int32)
        bc_id = np.empty((n,), dtype=np.int32)
        tensor_rank = np.empty((n,), dtype=np.uint8)
        dim_vec = np.empty((n, 7), dtype=np.float32)
        log10_scale = np.empty((n,), dtype=np.float32)
        coords = np.empty((n, 4), dtype=np.float32)
        coord_mask = np.empty((n, 4), dtype=np.bool_)
        payload = np.zeros((n, p_dim), dtype=np.float32)
        payload_mask = np.zeros((n, p_dim), dtype=np.bool_)
        attention_mask = np.ones((n,), dtype=np.bool_)

        for i, tok in enumerate(self.tokens):
            modality[i] = int(tok.modality)
            vocab_id[i] = tok.vocab_id
            entity_id[i] = tok.entity_id
            bc_id[i] = tok.bc_id
            tensor_rank[i] = tok.tensor_rank
            dim_vec[i] = tok.dim_vec
            log10_scale[i] = tok.log10_scale
            coords[i] = tok.coords
            coord_mask[i] = tok.coord_mask
            k = len(tok.payload)
            if k > 0:
                payload[i, :k] = tok.payload
                payload_mask[i, :k] = True

        return {
            "modality": modality,
            "vocab_id": vocab_id,
            "entity_id": entity_id,
            "bc_id": bc_id,
            "tensor_rank": tensor_rank,
            "dim_vec": dim_vec,
            "log10_scale": log10_scale,
            "coords": coords,
            "coord_mask": coord_mask,
            "payload": payload,
            "payload_mask": payload_mask,
            "attention_mask": attention_mask,
        }

    @classmethod
    def from_tensors(
        cls,
        tensors: Mapping[str, np.ndarray],
        metadata: dict[str, Any] | None = None,
        version: str = PHITOK_VERSION,
    ) -> PhiTokenStream:
        """Reconstruct a PhiTokenStream losslessly from SoA tensors (unbatched)."""
        attn = np.asarray(tensors["attention_mask"], dtype=np.bool_)
        if attn.ndim != 1:
            raise ContractViolationError(
                f"from_tensors expects unbatched 1D attention_mask, got shape {attn.shape}."
            )

        tokens: list[PhiToken] = []
        n = attn.shape[0]
        for i in range(n):
            if not bool(attn[i]):
                continue
            p_mask = np.asarray(tensors["payload_mask"][i], dtype=np.bool_)
            p_vals = np.asarray(tensors["payload"][i], dtype=np.float32)[p_mask]
            tokens.append(
                PhiToken(
                    modality=TokenModality(int(tensors["modality"][i])),
                    vocab_id=int(tensors["vocab_id"][i]),
                    entity_id=int(tensors["entity_id"][i]),
                    bc_id=int(tensors["bc_id"][i]),
                    tensor_rank=int(tensors["tensor_rank"][i]),
                    dim_vec=tuple(float(v) for v in tensors["dim_vec"][i]),
                    log10_scale=float(tensors["log10_scale"][i]),
                    coords=tuple(float(v) for v in tensors["coords"][i]),
                    coord_mask=tuple(bool(v) for v in tensors["coord_mask"][i]),
                    payload=tuple(float(v) for v in p_vals),
                )
            )
        return cls(tokens=tuple(tokens), version=version, metadata=dict(metadata or {}))

    def to_json(self, indent: int | None = None) -> str:
        """Serialize stream to canonical portable JSON."""
        return json.dumps(
            {
                "version": self.version,
                "metadata": self.metadata,
                "tokens": [t.to_dict() for t in self.tokens],
            },
            indent=indent,
        )

    @classmethod
    def from_json(cls, raw: str) -> PhiTokenStream:
        """Deserialize stream from portable JSON."""
        obj = json.loads(raw)
        return cls(
            tokens=tuple(PhiToken.from_dict(item) for item in obj["tokens"]),
            version=obj["version"],
            metadata=obj.get("metadata", {}),
        )


def collate_streams(
    streams: Sequence[PhiTokenStream],
    max_len: int | None = None,
    max_payload_dim: int | None = None,
    validate: bool = True,
) -> dict[str, np.ndarray]:
    """Batch heterogeneous PhiTokenStreams into padded SoA arrays `(B, L_max, ...)`.

    Different physical systems (e.g., 1D Heat + 2D Navier-Stokes) can be mixed
    in the exact same batch; padded positions have `vocab_id=0 (PAD)`,
    `entity_id=-1`, `bc_id=-1`, and `attention_mask=False`.
    """
    if len(streams) == 0:
        raise ContractViolationError("collate_streams requires at least one stream.")

    observed_l = max(len(s) for s in streams)
    observed_p = max(
        (len(t.payload) for s in streams for t in s.tokens),
        default=0,
    )

    l_max = observed_l if max_len is None else max_len
    p_max = max(observed_p, 1) if max_payload_dim is None else max_payload_dim

    if l_max < observed_l:
        raise ContractViolationError(
            f"max_len={l_max} is smaller than longest stream length {observed_l}."
        )
    if p_max < observed_p:
        raise ContractViolationError(
            f"max_payload_dim={p_max} is smaller than max token payload width {observed_p}."
        )

    b = len(streams)
    batch = {
        "modality": np.zeros((b, l_max), dtype=np.uint8),
        "vocab_id": np.zeros((b, l_max), dtype=np.int32),
        "entity_id": np.full((b, l_max), -1, dtype=np.int32),
        "bc_id": np.full((b, l_max), -1, dtype=np.int32),
        "tensor_rank": np.zeros((b, l_max), dtype=np.uint8),
        "dim_vec": np.zeros((b, l_max, 7), dtype=np.float32),
        "log10_scale": np.zeros((b, l_max), dtype=np.float32),
        "coords": np.zeros((b, l_max, 4), dtype=np.float32),
        "coord_mask": np.zeros((b, l_max, 4), dtype=np.bool_),
        "payload": np.zeros((b, l_max, p_max), dtype=np.float32),
        "payload_mask": np.zeros((b, l_max, p_max), dtype=np.bool_),
        "attention_mask": np.zeros((b, l_max), dtype=np.bool_),
    }

    for i, stream in enumerate(streams):
        packed = stream.to_tensors(max_payload_dim=p_max, validate=validate)
        length = len(stream)
        for key, arr in packed.items():
            batch[key][i, :length] = arr

    return batch
