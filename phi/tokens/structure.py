"""Structure tokens: IR documents as sequences over the kernel vocabulary.

Two views of one document (`docs/design/language.md` §6.4, §7):

- **declared**: what was declared, descriptors included (potentials with their
  gauge and origin tags), plus the library of definitions they instantiate.
  Lossless: `decode` rebuilds a document whose world has the same dynamics.
- **invariant**: the gauge-free content of the classical layer, for models:
  the force of each field, the symmetries, the conserved quantities and the
  holonomies. Potentials never appear.

Expressions are written in prefix notation; n-ary operations carry an ARITY
token. Parameters are PARAM_i, positional within their field or definition.
Every number that is data is a decoration, referenced by REF_k.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import numpy as np
import sympy as sp

from phi.core.units import Dimension
from phi.ir import expr as E
from phi.tokens.decorations import Decoration
from phi.tokens.vocab import BASES, INT_RANGE, VOCAB, exp_token

NARY = ("add", "mul", "vec")
BASE_SYMBOLS = {"q": "SYM_q", "v": "SYM_v", "t": "SYM_t", "x": "SYM_x", "m": "SYM_m", "charge": "SYM_charge"}
GEOMETRY = {"Interval": ("a_b",), "Box2D": ("x_range", "y_range"), "Disk": ("center", "radius")}


@dataclass
class TokenStream:
    """Structure tokens and their decorations."""

    tokens: list[str]
    decorations: list[Decoration] = field(default_factory=list)
    view: str = "declared"

    def ids(self) -> list[int]:
        return VOCAB.encode(self.tokens)

    def __len__(self) -> int:
        return len(self.tokens)


class _Writer:
    def __init__(self) -> None:
        self.tokens: list[str] = []
        self.decorations: list[Decoration] = []

    def emit(self, *toks: str) -> None:
        self.tokens.extend(toks)

    def ref(self, role: str, value: Any, dimension: Any = None, exact: str | None = None) -> None:
        k = len(self.decorations)
        dim = tuple(dimension) if dimension is not None else ("0",) * 7
        self.decorations.append(Decoration(k, role, np.asarray(value, dtype=float), tuple(str(x) for x in dim), exact))
        self.emit(f"REF_{k}")

    def dimension(self, dim: Dimension) -> None:
        self.emit("DIMENSION")
        for base, e in zip(BASES, dim.exponents):
            if e != 0:
                self.emit(f"BASE_{base}", exp_token(Fraction(e)))
        self.emit("END_DIM")

    def number(self, value: Fraction) -> None:
        if value.denominator == 1 and abs(value.numerator) <= INT_RANGE:
            self.emit(f"INT_{value.numerator}")
        elif abs(value.numerator) <= INT_RANGE and value.denominator <= INT_RANGE:
            self.emit("RAT", f"INT_{value.numerator}", f"INT_{value.denominator}")
        else:
            self.emit("NUM")
            self.ref("number", float(value), exact=str(value))

    def expr(self, node: E.Node, names: dict[str, str]) -> None:
        op = node.op
        if op == "num":
            self.number(Fraction(node.attr("value")))
        elif op == "sym":
            name = node.attr("name")
            if name not in names:
                raise KeyError(f"Symbol {name!r} has no token.")
            tok = names[name]
            self.emit(*tok) if isinstance(tok, tuple) else self.emit(tok)
        elif op in ("pi", "origin"):
            self.emit(f"OP_{op}")
        else:
            self.emit(f"OP_{op}")
            if op in NARY:
                self.emit(f"ARITY_{len(node.args)}")
            if op == "comp":
                self.emit(f"COMP_{node.attr('index')}")
            for a in node.args:
                self.expr(a, names)


# ----------------------------------------------------------------------
# Encoding
# ----------------------------------------------------------------------


def _quantity_dim(d: dict[str, Any]) -> Dimension:
    return Dimension(tuple(Fraction(e) for e in d["dimension"]))


def _geometry(w: _Writer, d: dict[str, Any] | None) -> None:
    if d is None:
        w.emit("ALL_SPACE")
        return
    kind = d["type"]
    w.emit(f"G_{kind}")
    if kind in ("Difference", "Union", "Intersection"):
        _geometry(w, d["left"])
        _geometry(w, d["right"])
    elif kind == "Interval":
        w.ref("geometry", [d["a"], d["b"]], ["1"] + ["0"] * 6)
    elif kind == "Box2D":
        w.ref("geometry", d["x_range"], ["1"] + ["0"] * 6)
        w.ref("geometry", d["y_range"], ["1"] + ["0"] * 6)
    elif kind == "Disk":
        w.ref("geometry", d["center"], ["1"] + ["0"] * 6)
        w.ref("geometry", d["radius"], ["1"] + ["0"] * 6)


def _header(w: _Writer, doc: dict[str, Any], view: str) -> None:
    dec = doc["declared"]
    w.emit("BOS", f"CONSTRUCTION_{doc['construction']}", f"LAYER_{doc['layer']}", f"VIEW_{view}")
    sig = dec["signature"]
    w.emit("SIGNATURE", f"DIM_{sig['dim']}", "FRAME", "DOMAIN")
    _geometry(w, sig["domain"])
    w.emit("PARTICLE", "MASS")
    m = dec["particle"]["mass"]
    w.ref("param", m["value"], m["dimension"])
    w.emit("CHARGE")
    c = dec["particle"]["charge"]
    if c is None:
        w.emit("NONE")
    else:
        w.ref("param", c["value"], c["dimension"])


def _param_order(field_data: dict[str, Any], library: dict[str, Any]) -> list[str]:
    defn = library.get(field_data["definition"])
    first = [p["name"] for p in defn["params"]] if defn is not None else []
    return first + sorted(set(field_data["params"]) - set(first))


def _kind(name: str, field_data: dict[str, Any]) -> str:
    value = np.asarray(field_data["params"][name]["value"])
    if value.shape == ():
        return "scalar"
    return "point" if name in field_data.get("points", ()) else "vector"


def encode(doc: dict[str, Any], view: str = "declared") -> TokenStream:
    """Turn an IR document into structure tokens and decorations."""
    if view == "declared":
        return _encode_declared(doc)
    if view == "invariant":
        return _encode_invariant(doc)
    raise ValueError("view must be 'declared' or 'invariant'.")


def _encode_declared(doc: dict[str, Any]) -> TokenStream:
    w = _Writer()
    _header(w, doc, "declared")
    library = doc.get("library", {})
    def_index = {name: i for i, name in enumerate(sorted(library))}
    gauges: dict[tuple[str, str], int] = {}

    w.emit("FIELDS")
    for f in doc["declared"]["fields"]:
        w.emit("FIELD")
        w.emit(f"DEF_{def_index[f['definition']]}" if f["definition"] in def_index else "INLINE")
        w.emit(f"COUPLING_{f['coupling']}")
        if f["gauge"] is not None:
            key = (f["gauge"]["kind"], f["gauge"]["name"])
            gauges.setdefault(key, len(gauges))
            w.emit(f"GAUGE_{gauges[key]}")
        for dep in f["description_dependence"]:
            w.emit(f"DEPENDS_{dep}")
        order = _param_order(f, library)
        names = dict(BASE_SYMBOLS)
        w.emit("PARAMS")
        for i, pname in enumerate(order):
            names[pname] = f"PARAM_{i}"
            w.emit(f"PARAM_{i}", f"KIND_{_kind(pname, f)}")
            w.dimension(_quantity_dim(f["params"][pname]))
            if pname in f.get("positive", ()):
                w.emit("POSITIVE")
            if f["coupling"] == "drag" and pname == "gamma":
                w.emit("CONST_gamma")
            w.ref("param", f["params"][pname]["value"], f["params"][pname]["dimension"])
        defn = library.get(f["definition"])
        nodes = {k: E.from_data(v) for k, v in f["fields"].items()}
        if defn is not None and nodes == {k: E.from_data(v) for k, v in defn["fields"].items()}:
            w.emit("AS_DEFINED")
        else:
            for slot, node in sorted(nodes.items()):
                w.emit(f"SLOT_{slot}")
                w.expr(node, names)
        w.emit("END_FIELD")

    w.emit("LIBRARY")
    for name in sorted(library):
        d = library[name]
        w.emit("DEF", f"DEF_{def_index[name]}", f"COUPLING_{d['coupling']}")
        names = dict(BASE_SYMBOLS)
        w.emit("PARAMS")
        for i, p in enumerate(d["params"]):
            names[p["name"]] = f"PARAM_{i}"
            w.emit(f"PARAM_{i}", f"KIND_{p['kind']}")
            w.dimension(Dimension(tuple(Fraction(e) for e in p["dimension"])))
            if p.get("positive"):
                w.emit("POSITIVE")
        for slot, data in sorted(d["fields"].items()):
            w.emit(f"SLOT_{slot}")
            w.expr(E.from_data(data), names)
        w.emit("END_DEF")
    w.emit("EOS")
    return TokenStream(w.tokens, w.decorations, "declared")


def _sympy_names(th: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Token names for the coordinate symbols, and per-field maps for parameter symbols."""
    sig = th.sig
    base: dict[str, Any] = {"t": "TIME", str(th.mass): "SYM_m"}
    if th.charge is not None:
        base[str(th.charge)] = "SYM_charge"
    for k, s in enumerate(sig.q):
        base[str(s)] = f"COORD_{k}"
    for k, s in enumerate(sig.v):
        base[str(s)] = f"VEL_{k}"
    per_field = []
    for c in th.contributions:
        names = {}
        for i, (pname, sym_) in enumerate((c.params or {}).items()):
            if isinstance(sym_, sp.MatrixBase):
                for k, s in enumerate(sym_):
                    names[str(s)] = (f"PARAM_{i}", f"COMP_{k}")
            else:
                names[str(sym_)] = f"PARAM_{i}"
        per_field.append(names)
    return base, per_field


def _generator_token(name: str) -> str:
    for prefix, tok in (("time translation", "GEN_time_translation"), ("rotation", "GEN_rotation"),
                        ("boost", "GEN_boost"), ("translation", "GEN_translation"), ("screw", "GEN_screw")):
        if name.startswith(prefix):
            return tok
    return "GEN_combined"


def _conserved_token(name: str) -> str:
    for prefix, tok in (("energy", "CONS_energy"), ("momentum", "CONS_momentum"),
                        ("angular momentum", "CONS_angular_momentum"), ("centre-of-mass", "CONS_centre_of_mass")):
        if name.startswith(prefix):
            return tok
    return "CONS_other"


def _encode_invariant(doc: dict[str, Any]) -> TokenStream:
    from phi.ir.document import from_document
    from phi.particle.gauge import gauge_invariant_content
    from phi.particle.symmetry import symmetries

    world = from_document(doc)
    th = world.theory()
    w = _Writer()
    _header(w, doc, "invariant")
    base, per_field = _sympy_names(th)

    w.emit("LAW", "CHART_cartesian")
    fields = doc["declared"]["fields"]
    for j, ((name, F), f, local) in enumerate(zip(th.forces.items(), fields, per_field)):
        w.emit("FIELD", f"COUPLING_{f['coupling']}", "PARAMS")
        for i, pname in enumerate((th.contributions[j].params or {}).keys()):
            w.emit(f"PARAM_{i}")
            w.dimension(_quantity_dim(f["params"][pname]))
            w.ref("param", f["params"][pname]["value"], f["params"][pname]["dimension"])
        w.emit("FORCE")
        w.expr(E.from_sympy(F), {**base, **local})
        w.emit("END_FIELD")

    report = symmetries(th)
    w.emit("SYMMETRIES")
    for g in report.generators:
        w.emit(_generator_token(g.describe()))
        w.ref("generator", g.vector)
    w.emit("PARITY_yes" if report.parity else "PARITY_no", "TREV_yes" if report.time_reversal else "TREV_no")

    w.emit("CONSERVED")
    for c in report.conserved:
        w.emit(_conserved_token(c.name))
        w.expr(E.from_sympy(c.expression), base)

    if world.domain is not None and world.dim == 2 and any(f["coupling"] == "electromagnetic" for f in fields):
        content = gauge_invariant_content(th, resolution=40)
        w.emit("HOLONOMIES", "BETTI", *(f"INT_{b}" for b in content.betti))
        w.ref("holonomy", content.holonomies, ["2", "1", "-2", "-1", "0", "0", "0"])
    w.emit("EOS")
    return TokenStream(w.tokens, w.decorations, "invariant")


# ----------------------------------------------------------------------
# Decoding (declared view)
# ----------------------------------------------------------------------


class _Reader:
    def __init__(self, stream: TokenStream) -> None:
        self.toks = stream.tokens
        self.decs = {d.key: d for d in stream.decorations}
        self.i = 0

    def peek(self) -> str:
        return self.toks[self.i]

    def next(self, expect: str | None = None) -> str:
        tok = self.toks[self.i]
        self.i += 1
        if expect is not None and tok != expect:
            raise ValueError(f"Expected {expect} at position {self.i - 1}, got {tok}.")
        return tok

    def suffix(self, prefix: str) -> str:
        tok = self.next()
        if not tok.startswith(prefix):
            raise ValueError(f"Expected {prefix}… at position {self.i - 1}, got {tok}.")
        return tok[len(prefix):]

    def ref(self) -> Decoration:
        return self.decs[int(self.suffix("REF_"))]

    def dimension(self) -> list[str]:
        self.next("DIMENSION")
        exps = {b: "0" for b in BASES}
        while self.peek() != "END_DIM":
            base = self.suffix("BASE_")
            exps[base] = self.suffix("EXP_")
        self.next("END_DIM")
        return [exps[b] for b in BASES]

    def number(self) -> E.Node:
        tok = self.next()
        if tok.startswith("INT_"):
            return E.num(int(tok[4:]))
        if tok == "RAT":
            p, q = int(self.suffix("INT_")), int(self.suffix("INT_"))
            return E.num(Fraction(p, q))
        if tok == "NUM":
            return E.num(Fraction(self.ref().exact))
        raise ValueError(f"Not a number token: {tok}.")

    def expr(self, names: dict[str, str]) -> E.Node:
        tok = self.peek()
        if tok.startswith("INT_") or tok in ("RAT", "NUM"):
            return self.number()
        self.next()
        if tok in names:
            return E.sym(names[tok])
        if tok == "OP_pi":
            return E.PI
        if tok == "OP_origin":
            return E.ORIGIN
        op = tok[3:]
        n = int(self.suffix("ARITY_")) if op in NARY else None
        attrs: tuple = ()
        if op == "comp":
            attrs = (("index", int(self.suffix("COMP_"))),)
        if n is None:
            n = 1 if op in ("sin", "cos", "exp", "log", "abs", "perp", "norm", "comp", "ddt", "grad") else 2
        return E.Node(op, tuple(self.expr(names) for _ in range(n)), attrs)


def _geometry_from(r: _Reader) -> dict[str, Any] | None:
    tok = r.next()
    if tok == "ALL_SPACE":
        return None
    kind = tok[2:]
    if kind in ("Difference", "Union", "Intersection"):
        left = _geometry_from(r)
        right = _geometry_from(r)
        return {"type": kind, "dim": left["dim"], "left": left, "right": right}
    if kind == "Interval":
        a, b = r.ref().value
        return {"type": "Interval", "dim": 1, "a": float(a), "b": float(b)}
    if kind == "Box2D":
        return {"type": "Box2D", "dim": 2, "x_range": r.ref().value.tolist(), "y_range": r.ref().value.tolist()}
    if kind == "Disk":
        return {"type": "Disk", "dim": 2, "center": r.ref().value.tolist(), "radius": float(r.ref().value[0])}
    raise ValueError(f"Unknown geometry token {tok}.")


def _quantity(dec: Decoration, scalar: bool) -> dict[str, Any]:
    value = float(dec.value[0]) if scalar else dec.value.tolist()
    return {"value": value, "dimension": list(dec.dimension)}


def decode(stream: TokenStream) -> dict[str, Any]:
    """Rebuild an IR document from a declared-view token stream.

    Names are descriptors, so they are not in the tokens: parameters come back
    as p0, p1, ...; definitions as D0, D1, ...; gauges as g0, g1, .... The
    world they describe has the same dynamics.
    """
    if stream.view != "declared":
        raise ValueError("Only the declared view is lossless and can be decoded.")
    r = _Reader(stream)
    r.next("BOS")
    construction = r.suffix("CONSTRUCTION_")
    layer = r.suffix("LAYER_")
    r.next("VIEW_declared")
    r.next("SIGNATURE")
    dim = int(r.suffix("DIM_"))
    r.next("FRAME")
    r.next("DOMAIN")
    domain = _geometry_from(r)
    r.next("PARTICLE")
    r.next("MASS")
    mass = _quantity(r.ref(), True)
    r.next("CHARGE")
    if r.peek() == "NONE":
        r.next()
        charge = None
    else:
        charge = _quantity(r.ref(), True)

    pending_fields = []
    r.next("FIELDS")
    while r.peek() == "FIELD":
        r.next()
        defref = r.next()
        coupling = r.suffix("COUPLING_")
        gauge = None
        if r.peek().startswith("GAUGE_"):
            gauge = {"kind": "gauge", "name": f"g{r.suffix('GAUGE_')}"}
        while r.peek().startswith("DEPENDS_"):
            r.next()
        r.next("PARAMS")
        params, points, positive, names = {}, [], [], dict(_inverse_base())
        while r.peek().startswith("PARAM_"):
            idx = r.suffix("PARAM_")
            kind = r.suffix("KIND_")
            dimension = r.dimension()
            pname = f"p{idx}"
            names[f"PARAM_{idx}"] = pname
            if r.peek() == "POSITIVE":
                r.next()
                positive.append(pname)
            if r.peek() == "CONST_gamma":
                r.next()
                del names[f"PARAM_{idx}"]
                pname = "gamma"
                names[f"PARAM_{idx}"] = pname
                positive = [pname if x == f"p{idx}" else x for x in positive]
            dec = r.ref()
            params[pname] = {"value": float(dec.value[0]) if kind == "scalar" else dec.value.tolist(),
                             "dimension": dimension}
            if kind == "point":
                points.append(pname)
        slots = None
        if r.peek() == "AS_DEFINED":
            r.next()
        else:
            slots = {}
            while r.peek().startswith("SLOT_"):
                slot = r.suffix("SLOT_")
                slots[slot] = E.to_data(r.expr(names))
        r.next("END_FIELD")
        pending_fields.append((defref, coupling, gauge, params, points, positive, slots))

    library = {}
    r.next("LIBRARY")
    while r.peek() == "DEF":
        r.next()
        idx = r.suffix("DEF_")
        coupling = r.suffix("COUPLING_")
        r.next("PARAMS")
        specs, names = [], dict(_inverse_base())
        while r.peek().startswith("PARAM_"):
            pidx = r.suffix("PARAM_")
            kind = r.suffix("KIND_")
            dimension = r.dimension()
            positive = r.peek() == "POSITIVE"
            if positive:
                r.next()
            names[f"PARAM_{pidx}"] = f"p{pidx}"
            specs.append({"name": f"p{pidx}", "kind": kind, "dimension": dimension, "positive": positive,
                          "optional": False})
        slots = {}
        while r.peek().startswith("SLOT_"):
            slot = r.suffix("SLOT_")
            slots[slot] = E.to_data(r.expr(names))
        r.next("END_DEF")
        library[f"D{idx}"] = {"name": f"D{idx}", "doc": "", "label": "", "params": specs, "fields": slots,
                              "coupling": coupling, "gauge": None}
    r.next("EOS")

    fields = []
    for defref, coupling, gauge, params, points, positive, slots in pending_fields:
        definition = "inline" if defref == "INLINE" else f"D{defref[4:]}"
        if slots is None:
            slots = library[definition]["fields"]
        fields.append({"name": definition, "definition": definition, "coupling": coupling, "params": params,
                       "points": points, "positive": positive, "fields": slots, "gauge": gauge,
                       "description_dependence": []})
    from phi.ir.document import IR_VERSION

    return {
        "phi_ir": IR_VERSION,
        "construction": construction,
        "layer": layer,
        "declared": {"signature": {"dim": dim, "frame": {"kind": "frame", "name": "inertial"}, "domain": domain},
                     "particle": {"mass": mass, "charge": charge}, "fields": fields},
        "library": library,
    }


def _inverse_base() -> dict[str, str]:
    return {tok: name for name, tok in BASE_SYMBOLS.items()}
