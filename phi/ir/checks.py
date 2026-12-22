"""Comparing derived blocks with freshly derived ones, by content.

Used by `phi.ir.document.verify`. Every block present on either side is
checked, and anything missing, unknown or malformed counts as a failure.
Provenance records how a block was obtained; it is not compared.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import numpy as np
import sympy as sp

from phi.ir import expr as E

_REL_TOL = 1e-9  # relative; well above round-off (1e-16), far below any physical difference we declare


def close(a: Any, b: Any) -> bool:
    """Numerical equality relative to the size of the data, so small SI values are not waved through."""
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.shape != y.shape or not (np.isfinite(x).all() and np.isfinite(y).all()):
        return False
    scale = max(np.abs(x).max(initial=0.0), np.abs(y).max(initial=0.0))
    return bool((np.abs(x - y) <= _REL_TOL * scale).all())


def same_expression(a: dict[str, Any], b: dict[str, Any], sig: Any, samples: int = 5) -> bool:
    """Whether two IR expressions agree as functions of every symbol of the signature.

    Coordinates, velocities and parameters are all sampled at random, so two
    parameters that happen to have equal declared values are still told apart.
    """
    if a == b:
        return True
    symbols = list(sig.dims)
    env = {str(s): s for s in symbols}
    fa, fb = (sp.lambdify(symbols, sp.Matrix([E.to_sympy(E.from_data(d), env, sig.dim, sig.q, sig.t)]), "numpy")
              for d in (a, b))
    rng = np.random.default_rng(0)
    compared = 0
    for _ in range(10 * samples):
        point = rng.uniform(0.5, 2.0, size=len(symbols))
        with np.errstate(all="ignore"):
            va, vb = np.asarray(fa(*point), dtype=float), np.asarray(fb(*point), dtype=float)
        if va.shape != vb.shape:
            return False
        if not (np.isfinite(va).all() and np.isfinite(vb).all()):
            continue
        if not close(va, vb):
            return False
        compared += 1
        if compared == samples:
            return True
    return False


def _equation_of_motion(old: Any, new: Any, sig: Any) -> bool:
    if old["chart"] != new["chart"]:
        return False
    a, b = old["acceleration"], new["acceleration"]
    if isinstance(b, list):  # one entry per particle
        return len(a) == len(b) and all(same_expression(x, y, sig) for x, y in zip(a, b))
    return same_expression(a, b, sig)


def _forces(old: Any, new: Any, sig: Any) -> bool:
    a, b = old["by_field"], new["by_field"]
    return old["chart"] == new["chart"] and set(a) == set(b) and all(same_expression(a[k], b[k], sig) for k in b)


def _symmetries(old: Any, new: Any, sig: Any) -> bool:
    a, b = old["generators"], new["generators"]
    return (
        old["parity"] == new["parity"]
        and old["time_reversal"] == new["time_reversal"]
        and len(a) == len(b)
        and all(x["name"] == y["name"]
                and close([x["tau"], *x["omega"], *x["u"], *x["c"]], [y["tau"], *y["omega"], *y["u"], *y["c"]])
                for x, y in zip(a, b))
    )


def _conserved(old: Any, new: Any, sig: Any) -> bool:
    return len(old) == len(new) and all(
        x["name"] == y["name"]
        and x.get("poisson_generates_symmetry") == y.get("poisson_generates_symmetry")
        and same_expression(x["expression"], y["expression"], sig)
        for x, y in zip(old, new)
    )


def _holonomies(old: Any, new: Any, sig: Any) -> bool:
    return old["betti"] == new["betti"] and close(old["holonomies_Wb"], new["holonomies_Wb"])


def _plain(old: Any, new: Any, sig: Any) -> bool:
    return json.loads(json.dumps(old)) == json.loads(json.dumps(new))


_CHECKS: dict[str, Callable[[Any, Any, Any], bool]] = {
    "equation_of_motion": _equation_of_motion,
    "forces": _forces,
    "symmetries": _symmetries,
    "conserved": _conserved,
    "gauge_invariant_content": _holonomies,
    "units": _plain,
    "species": _plain,
    "roles": _plain,
    "total_third_law": _plain,
    "permutation_symmetric": _plain,
    "interactions": lambda old, new, sig: _plain([(x["name"], x["third_law"]) for x in old],
                                                 [(x["name"], x["third_law"]) for x in new], sig),
    "closure": lambda old, new, sig: all(old[k] is new[k] for k in ("centre_of_mass", "internal")),
}


def compare_derived(old: dict[str, Any], new: dict[str, Any], sig: Any) -> dict[str, bool]:
    """One verdict per block. A block that is missing, unknown or malformed is False."""
    out = {}
    for block in [*new, *(k for k in old if k not in new)]:
        ok = False
        if block in old and block in new:
            try:
                ok = bool(_CHECKS[block](old[block], new[block], sig))
            except (KeyError, TypeError, ValueError, AttributeError, IndexError):
                ok = False  # malformed content cannot be verified
        out["holonomies" if block == "gauge_invariant_content" else block] = ok
    return out
