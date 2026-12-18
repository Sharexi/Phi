# PhiTok v0.1 — Open Physics Tokenization Contract (RFC)

**Status:** Superseded. Kept for reference. This contract merges theory, boundary and state data into one token schema; the design documents in `docs/design/` separate them, and tokenization will be redesigned on top of the new IR.  
**Scope:** Model-agnostic, physically grounded multimodal tokenization for Physics-Informed AI, Neural Operators, and Physics Foundation Models.

---

## 1. Motivation & Design Axioms

Modern AI-for-Physics suffers from **representation fragmentation**:
- Grid/operator models pass raw untyped tensors `(B, T, H, W, C)` with no equations, units, or boundary conditions.
- Mesh models invent per-paper node/edge arrays with incompatible feature layouts.
- Symbolic/LLM models tokenize LaTeX strings with zero grounding in physical dimensions or numerical field states.

**PhiTok** defines a single open token contract built on **five design axioms**:

1. **Physical Grounding is First-Class:** Every token explicitly carries its SI dimensional vector, physical scale, tensor rank, and spacetime coordinates where applicable — never hidden inside undocumented float channels.
2. **Unified Multimodal Cross-Referencing:** Symbolic law tokens (`[LAW]`), boundary condition tokens (`[BC]`), geometric tokens (`[GEOM]`), and numerical field tokens (`[FIELD]`) live in one ordered stream and share explicit `entity_id` and `bc_id` binding keys.
3. **Scale-Separated Representation:** Continuous quantities are decoupled into $O(1)$ dimensionless/normalized payloads and an explicit `log10_scale` exponent (compatible with Buckingham-$\Pi$ nondimensionalization), preventing `float16`/`bfloat16` underflow/overflow across 40+ orders of magnitude ($\hbar \sim 10^{-34}$ to $c \sim 10^{8}$).
4. **Backbone-Agnostic Structure-of-Arrays (SoA):** Every `PhiTokenStream` packs losslessly into fixed-dtype parallel NumPy/PyTorch/JAX/Safetensors arrays — ready for Transformers, Neural Operators, GNNs, and heterogeneous multi-PDE batching.
5. **Deterministic Canonical Form & Strict Validation:** Equivalent representations normalize to one canonical sequence, and a reference validator rejects malformed physics streams before they ever reach a GPU.

---

## 2. Token Schema (`PhiToken`)

Every token in a `PhiTokenStream` has the exact same typed fields:

| Field | Dtype (SoA) | Shape per token | Sentinel / Default | Meaning |
| :--- | :--- | :--- | :--- | :--- |
| `modality` | `uint8` | `()` | — | High-level modality (`0=SPECIAL`, `1=SYMBOLIC`, `2=GEOMETRY`, `3=BOUNDARY`, `4=FIELD`). |
| `vocab_id` | `int32` | `()` | `0` (`PAD`) | Discrete semantic token ID from `PhiVocab` (or extension ID `>= 256`). |
| `entity_id` | `int32` | `()` | `-1` (none) | Binds a field or parameter across `[DECL]`, `[LAW]`, `[BC]`, and `[FIELD]` tokens. |
| `bc_id` | `int32` | `()` | `-1` (none) | Binds a named boundary segment (e.g., `"left:top"`, `"right:circle"`) across `[DOM]`, `[BC]`, and `[GEOM]` tokens. |
| `tensor_rank` | `uint8` | `()` | `0` (scalar) | Tensor rank of the quantity (`0`=scalar, `1`=vector, `2`=2-tensor, ...). |
| `dim_vec` | `float32` | `(7,)` | `[0,0,0,0,0,0,0]` | SI base dimensional exponents $[L, M, T, I, \Theta, N, J]$. Stored as `float32` to support fractional powers (e.g., quantum wavefunction $\psi \sim L^{-3/2}$). |
| `log10_scale` | `float32` | `()` | `0.0` | Base-10 log of the physical scale factor $S$ such that $v_{\text{phys}} = v_{\text{payload}} \cdot 10^{\text{log10\_scale}}$. |
| `coords` | `float32` | `(4,)` | `[0,0,0,0]` | Spacetime coordinates $(x, y, z, t)$ in nondimensionalized domain coordinates. |
| `coord_mask` | `bool` | `(4,)` | `[F,F,F,F]` | Which coordinate axes in `coords` are active (e.g. `[T,T,F,T]` for 2D+time). |
| `payload` | `float32` | `(P,)` | `[]` (padded `0.0`) | Continuous payload: scalar constant, vector field value, SDF value, patch vector, or spectral coefficient. |
| `payload_mask` | `bool` | `(P,)` | `[F,...]` | Which entries of `payload` contain valid data (allows heterogeneous payload widths in one stream/batch). |

### Why `entity_id` and `bc_id` are the Key Innovation
When a model reads:
1. `FIELD_DECL(entity_id=0, tensor_rank=1, dim_vec=[1, 0, -1, 0, 0, 0, 0])` *(velocity $v$, m/s)*
2. `LAW: [DT, FIELD_REF(entity_id=0), ...]` *(momentum equation)*
3. `BC_DIRICHLET(bc_id=4, entity_id=0, payload=[0.0, 0.0])` *(no-slip on cylinder wall `bc_id=4`)*
4. `DOM_BOUNDARY_SAMPLE(bc_id=4, coords=[1.2, 0.5, 0, 0], payload=[1.0, 0.0])` *(point & normal on cylinder wall)*
5. `FIELD_POINT(entity_id=0, coords=[2.5, 0.5, 0, 1.0], payload=[0.82, -0.04])` *(observed velocity state)*

The attention mechanism can directly align **equations $\leftrightarrow$ boundaries $\leftrightarrow$ geometry $\leftrightarrow$ field values** across *arbitrary, unseen* PDEs and shapes.

---

## 3. Core Vocabulary Partitioning (`PhiVocab`)

IDs `0..255` are reserved by the `PhiTok` standard. IDs `>= 256` are open for domain-specific extensions (registered via `metadata["extensions"]`).

| ID Range | Block | Core Tokens |
| :--- | :--- | :--- |
| `0..15` | **Framing & Structure** | `PAD (0)`, `SYS_START (1)`, `SYS_END (2)`, `DECL_START (3)`, `LAW_START (4)`, `BC_START (5)`, `IC_START (6)`, `SYM_START (7)`, `GEOM_START (8)`, `FIELD_START (9)`, `SEP (10)` |
| `16..47` | **Declarations & References** | `DOM_DECL (16)`, `FIELD_DECL (17)`, `PARAM_DECL (18)`, `BC_DECL (19)`, `FIELD_REF (24)`, `PARAM_REF (25)`, `COORD_REF (26)`, `BC_REF (27)`, `CONST_NUM (28)` |
| `48..95` | **Algebraic & Tensor Ops** | `EQ (48)`, `ADD (49)`, `SUB (50)`, `MUL (51)`, `DIV (52)`, `POW (53)`, `NEG (54)`, `DOT (56)`, `CROSS (57)`, `OUTER (58)`, `NORM (59)`, `SIN (64)`, `COS (65)`, `EXP (66)`, `LOG (67)` |
| `96..127` | **Differential & Integral Ops** | `DT (96)`, `DTT (97)`, `DX (98)`, `DY (99)`, `DZ (100)`, `GRAD (104)`, `DIV_OP (105)`, `CURL (106)`, `LAPLACIAN (107)`, `ADVECT (108)`, `INTEGRAL (112)` |
| `128..159` | **Boundary & Initial Conditions** | `BC_DIRICHLET (128)`, `BC_NEUMANN (129)`, `BC_ROBIN (130)`, `BC_PERIODIC (131)`, `IC_VALUE (136)`, `IC_DERIV (137)` |
| `160..191` | **Symmetries & Conservation** | `SYM_TRANSLATION (160)`, `SYM_ROTATION (161)`, `SYM_SE2 (162)`, `SYM_SE3 (163)`, `SYM_GALILEAN (164)`, `SYM_SCALE (165)`, `SYM_TIME_SHIFT (166)`, `SYM_LORENTZ (167)`, `CONS_MASS (176)`, `CONS_MOMENTUM (177)`, `CONS_ENERGY (178)`, `CONS_CHARGE (179)` |
| `192..223` | **Geometry & Field Samples** | `DOM_SDF_SAMPLE (192)`, `DOM_BOUNDARY_SAMPLE (193)`, `FIELD_POINT (200)`, `FIELD_PATCH (201)`, `MESH_NODE (202)`, `SPECTRAL_MODE (203)` |
| `224..255` | **Reserved** | Reserved for future `PhiTok` minor versions. |
| `256+` | **Extensions** | Open namespace for custom domain tokens (must be declared in stream `metadata`). |

---

## 4. Canonical Stream Grammar

A compliant `PhiTokenStream` follows a deterministic section ordering:

```text
[SYS_START]
  [DECL_START]   DOM_DECL, FIELD_DECL*, PARAM_DECL*, BC_DECL*
  [LAW_START]    (canonical prefix AST of each PDE residual, separated by SEP)
  [BC_START]     (BC_* tokens + canonical RHS AST, separated by SEP)
  [IC_START]     (optional IC_* tokens)
  [SYM_START]    (optional SYM_* and CONS_* tags)
  [GEOM_START]   (DOM_SDF_SAMPLE* and DOM_BOUNDARY_SAMPLE* tokens)
  [FIELD_START]  (FIELD_POINT* / FIELD_PATCH* / MESH_NODE* / SPECTRAL_MODE* tokens)
[SYS_END]
```

Symbolic expressions use **canonical prefix (Polish) notation** (unambiguous without parentheses!):
- Example: $\partial_t u - \alpha \Delta u = 0$ becomes:
  `[EQ, SUB, DT, FIELD_REF(0), MUL, PARAM_REF(1), LAPLACIAN, FIELD_REF(0), CONST_NUM(0.0)]`

---

## 5. Worked Example: 1D Heat Equation

System: $\partial_t u - \alpha \partial_{xx} u = 0$ on $x \in [0, 1]\,\text{m}$, $u(0, t) = 0\,\text{K}$, $\alpha = 10^{-4}\,\text{m}^2/\text{s}$.

| Pos | Modality | Vocab Token | `entity_id` | `bc_id` | `dim_vec` $[L,M,T,I,\Theta,N,J]$ | `log10_scale` | `coords` | `payload` |
| :-: | :--- | :--- | :-: | :-: | :--- | :-: | :--- | :--- |
| 0 | `SPECIAL` | `SYS_START` | -1 | -1 | `[0..0]` | 0 | — | — |
| 1 | `SPECIAL` | `DECL_START` | -1 | -1 | `[0..0]` | 0 | — | — |
| 2 | `SYMBOLIC` | `FIELD_DECL` | **0** | -1 | `[0,0,0,0,1,0,0]` (K) | 2.0 | — | — |
| 3 | `SYMBOLIC` | `PARAM_DECL` | **1** | -1 | `[2,0,-1,0,0,0,0]` ($\text{m}^2/\text{s}$) | -4.0 | — | `[1.0]` |
| 4 | `BOUNDARY` | `BC_DECL` | -1 | **0** | `[0..0]` | 0 | — | — |
| 5 | `SPECIAL` | `LAW_START` | -1 | -1 | `[0..0]` | 0 | — | — |
| 6 | `SYMBOLIC` | `SUB` | -1 | -1 | `[0,0,-1,0,1,0,0]` (K/s) | 0 | — | — |
| 7 | `SYMBOLIC` | `DT` | -1 | -1 | `[0,0,-1,0,0,0,0]` | 0 | — | — |
| 8 | `SYMBOLIC` | `FIELD_REF` | **0** | -1 | `[0,0,0,0,1,0,0]` | 2.0 | — | — |
| 9 | `SYMBOLIC` | `MUL` | -1 | -1 | `[0,0,-1,0,1,0,0]` | 0 | — | — |
| 10 | `SYMBOLIC` | `PARAM_REF` | **1** | -1 | `[2,0,-1,0,0,0,0]` | -4.0 | — | — |
| 11 | `SYMBOLIC` | `LAPLACIAN` | -1 | -1 | `[-2,0,0,0,0,0,0]` | 0 | — | — |
| 12 | `SYMBOLIC` | `FIELD_REF` | **0** | -1 | `[0,0,0,0,1,0,0]` | 2.0 | — | — |
| 13 | `SPECIAL` | `BC_START` | -1 | -1 | `[0..0]` | 0 | — | — |
| 14 | `BOUNDARY` | `BC_DIRICHLET` | **0** | **0** | `[0,0,0,0,1,0,0]` | 0 | — | `[0.0]` |
| 15 | `SPECIAL` | `FIELD_START` | -1 | -1 | `[0..0]` | 0 | — | — |
| 16 | `FIELD` | `FIELD_POINT` | **0** | -1 | `[0,0,0,0,1,0,0]` | 2.0 | `(0.5, 0, 0, 0.1)` | `[0.73]` |
| 17 | `SPECIAL` | `SYS_END` | -1 | -1 | `[0..0]` | 0 | — | — |

---

## 6. Structure-of-Arrays (SoA) Tensor Packing & Batching

Packing a `PhiTokenStream` of length $L$ with max payload width $P$ yields a dictionary of contiguous arrays:

```python
{
    "modality":       uint8[L],
    "vocab_id":       int32[L],
    "entity_id":      int32[L],
    "bc_id":          int32[L],
    "tensor_rank":    uint8[L],
    "dim_vec":        float32[L, 7],
    "log10_scale":    float32[L],
    "coords":         float32[L, 4],
    "coord_mask":     bool[L, 4],
    "payload":        float32[L, P],
    "payload_mask":   bool[L, P],
    "attention_mask": bool[L],
}
```

Batching $B$ **heterogeneous** physical systems (e.g., 1D Heat + 2D Navier-Stokes + 3D Wave) via `collate_streams(...)` simply pads along $L_{\max}$ and $P_{\max}$ with `vocab_id=0 (PAD)` and `attention_mask=False` — yielding identical keys with leading batch dimension `B`.

---

## 7. Compliance Rules (Enforced by `stream.validate()`)

A stream is **PhiTok v0.1 Compliant** if and only if:
1. `version` starts with `"0.1."`.
2. Non-empty stream starts with `SYS_START` and ends with `SYS_END`.
3. Every `vocab_id` is either a valid core `PhiVocab` ID (`0..223`) or declared in `metadata["extensions"]` (`>= 256`).
4. Every `FIELD_DECL` / `PARAM_DECL` has `entity_id >= 0` and unique declaration IDs.
5. Every `FIELD_REF`, `PARAM_REF`, `FIELD_POINT`, `FIELD_PATCH`, `MESH_NODE`, `SPECTRAL_MODE` references an `entity_id` that was declared in the stream.
6. Every `BC_DECL` has `bc_id >= 0`, and every `bc_id >= 0` used on a `BC_*` or `DOM_BOUNDARY_SAMPLE` token was declared by a `BC_DECL`.
7. `dim_vec` has length 7, `coords` has length 4, and all numerical values (`dim_vec`, `log10_scale`, `coords`, `payload`) are finite (no `NaN` or `Inf`).
8. Every `PAD` token is forbidden inside an unbatched canonical stream (padding exists only in collated tensors).
