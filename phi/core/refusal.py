"""Refusals: structured answers to requests that cannot be honoured.

A refusal says what kind of problem it is, where it is, which rule failed,
what was expected and found, and, when it can be computed, what would make
the request valid. A machine can read it and correct itself. All problems
found together are reported together.

A refusal is not a negative answer: "this quantity is not conserved" is an
answer, "this question lacks information" is a refusal.

`Refusal` is a `ValueError`, so code that catches ordinary errors still works.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any

#: The kinds of refusal.
KINDS = {
    "malformed": "the request cannot be read as a statement about a physical system",
    "inconsistent": "its parts contradict each other or a law of the framework",
    "impossible_state": "the state cannot occur in this world",
    "outside_validity": "the request leaves the range where the theory is declared to hold",
    "undetermined": "the request lacks information needed to fix the answer",
    "unsupported": "the physics is meaningful, but Phi cannot handle it yet",
}


@dataclass(frozen=True)
class Finding:
    """One problem. `expected`, `found` and `remedy` are plain data, or None when they do not apply."""

    kind: str
    where: str
    rule: str
    expected: Any = None
    found: Any = None
    remedy: Any = None

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"Unknown refusal kind {self.kind!r}; use one of {tuple(KINDS)}.")

    def __str__(self) -> str:
        text = f"[{self.kind}] {self.where}: {self.rule}"
        for label in ("expected", "found", "remedy"):
            value = getattr(self, label)
            if value is not None:
                text += f"; {label}: {value}"
        return text


class Refusal(ValueError):
    """Raised with every problem found, as `Finding`s."""

    def __init__(self, findings: Finding | Iterable[Finding]) -> None:
        self.findings: tuple[Finding, ...] = (findings,) if isinstance(findings, Finding) else tuple(findings)
        if not self.findings:
            raise ValueError("A refusal needs at least one finding.")
        super().__init__("\n".join(str(f) for f in self.findings))

    def to_data(self) -> list[dict[str, Any]]:
        return [asdict(f) for f in self.findings]


def refuse(kind: str, where: str, rule: str, **details: Any) -> Refusal:
    """Shorthand for a refusal with a single finding."""
    return Refusal(Finding(kind, where, rule, **details))
