"""The closed kernel vocabulary of structure tokens.

The vocabulary contains only kernel words: framing, sections, the operations of
the expression language, kinds, dimensions, the kernel couplings and their
field slots, description tags, and positional references. It contains **no
physics names**: definitions, parameters and decorations are referred to by
position (DEF_i, PARAM_i, REF_i), so the language stays open while the
vocabulary stays closed (`docs/design/language.md` §2, §7).
"""

from __future__ import annotations

from fractions import Fraction

from phi.ir.definitions import COUPLINGS, INTERACTIONS
from phi.particle.fields import FIELD_SLOTS

KERNEL_OPS = ("pi", "origin", "add", "sub", "mul", "pow", "sin", "cos", "exp", "log", "abs",
              "dot", "cross", "perp", "norm", "comp", "vec", "ddt", "grad")
BASES = ("L", "M", "T", "I", "Theta", "N", "J")
MAX_PARAMS, MAX_DEFS, MAX_REFS, MAX_GAUGES, MAX_ARITY, INT_RANGE = 64, 32, 512, 8, 16, 10
EXPONENTS = tuple(Fraction(k, 2) for k in range(-8, 9) if k != 0)


def _exp_token(e: Fraction) -> str:
    return f"EXP_{e.numerator}" if e.denominator == 1 else f"EXP_{e.numerator}/{e.denominator}"


def _build() -> list[str]:
    toks = ["PAD", "BOS", "EOS", "SEP", "NONE", "END"]
    toks += ["CONSTRUCTION_point_particle", "CONSTRUCTION_particle_system", "LAYER_classical", "LAYER_quantum", "VIEW_declared", "VIEW_invariant"]
    toks += ["SIGNATURE", "PARTICLE", "FIELDS", "FIELD", "END_FIELD", "LIBRARY", "DEF", "END_DEF", "PARAMS",
             "AS_DEFINED", "LAW", "FORCE", "SYMMETRIES", "CONSERVED", "HOLONOMIES", "BETTI", "CHART_cartesian"]
    toks += [f"DIM_{d}" for d in (1, 2, 3)] + ["FRAME", "DOMAIN", "ALL_SPACE"]
    toks += ["G_Interval", "G_Box2D", "G_Disk", "G_Difference", "G_Union", "G_Intersection"]
    toks += ["MASS", "CHARGE", "INLINE"]
    toks += ["PARTICLES", "END_PARTICLES", "SPECIES", "END_SPECIES", "MULTIPLICITY"]
    toks += [f"COUPLING_{c}" for c in COUPLINGS + INTERACTIONS]
    toks += [f"SLOT_{s}" for c in COUPLINGS for s in FIELD_SLOTS[c]]
    toks += [f"SLOT_{s}" for s in ("kappa", "mu", "ref")]  # of a static field equation
    toks += ["INTERACTIONS", "PAIR_LAW", "END_PAIR_LAW", "SYM_y", "SYM_dr", "PIECE", "JUMP", "NOT_CANONICAL", "EDGES", "GRAPH", "EDGE", "ROLES", "END_GRAPH"]
    toks += [f"GAUGE_{i}" for i in range(MAX_GAUGES)]
    toks += ["DEPENDS_origin", "DEPENDS_chart", "DEPENDS_gauge"]
    toks += ["KIND_scalar", "KIND_vector", "KIND_point", "POSITIVE", "DIMENSION", "END_DIM"]
    toks += ["CONST_gamma"]  # the drag coupling's constant: a kernel name, not a descriptor
    toks += [f"BASE_{b}" for b in BASES] + [_exp_token(e) for e in EXPONENTS]
    toks += [f"OP_{op}" for op in KERNEL_OPS] + [f"ARITY_{n}" for n in range(1, MAX_ARITY + 1)]
    toks += [f"INT_{k}" for k in range(-INT_RANGE, INT_RANGE + 1)] + ["RAT", "NUM"]
    toks += ["SYM_q", "SYM_v", "SYM_t", "SYM_x", "SYM_m", "SYM_charge"]
    toks += [f"COMP_{k}" for k in range(3)] + [f"COORD_{k}" for k in range(3)] + [f"VEL_{k}" for k in range(3)]
    toks += ["TIME"]
    toks += ["GEN_time_translation", "GEN_rotation", "GEN_boost", "GEN_translation", "GEN_screw", "GEN_combined"]
    toks += ["PARITY_yes", "PARITY_no", "TREV_yes", "TREV_no"]
    toks += ["CONS_energy", "CONS_momentum", "CONS_angular_momentum", "CONS_centre_of_mass", "CONS_other"]
    toks += [f"PARAM_{i}" for i in range(MAX_PARAMS)]
    toks += [f"DEF_{i}" for i in range(MAX_DEFS)]
    toks += [f"REF_{i}" for i in range(MAX_REFS)]
    # Added in 0.1.3, at the end so that earlier ids stay: the construction in spacetime, and the speed of light.
    toks += ["CONSTRUCTION_relativistic_particle", "SYM_c"]
    return toks


class Vocab:
    """The fixed token ↔ id mapping."""

    def __init__(self) -> None:
        self.tokens: tuple[str, ...] = tuple(_build())
        self.ids: dict[str, int] = {t: i for i, t in enumerate(self.tokens)}
        assert len(self.ids) == len(self.tokens), "duplicate tokens in the vocabulary"

    def __len__(self) -> int:
        return len(self.tokens)

    def __contains__(self, token: str) -> bool:
        return token in self.ids

    def encode(self, tokens: list[str]) -> list[int]:
        try:
            return [self.ids[t] for t in tokens]
        except KeyError as e:
            raise KeyError(f"Token {e.args[0]!r} is not in the kernel vocabulary.") from None

    def decode(self, ids: list[int]) -> list[str]:
        return [self.tokens[i] for i in ids]


VOCAB = Vocab()
exp_token = _exp_token
