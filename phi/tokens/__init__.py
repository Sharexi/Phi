"""Tokenization: IR documents as structure tokens plus decorations.

See `docs/design/language.md` §7. Two views of a document:

- `encode(doc, "declared")`: descriptors included, lossless (`decode` inverts it);
- `encode(doc, "invariant")`: the gauge-free classical content, for models.

The vocabulary (`VOCAB`) is closed and contains no physics names.
"""

from phi.tokens.decorations import ROLES, Decoration, pack, trajectory_decorations
from phi.tokens.structure import TokenStream, decode, encode
from phi.tokens.vocab import VOCAB, Vocab

__all__ = ["ROLES", "VOCAB", "Decoration", "TokenStream", "Vocab", "decode", "encode", "pack",
           "trajectory_decorations"]
