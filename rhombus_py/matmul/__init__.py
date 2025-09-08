"""Matrix–matrix multiplication strategies.

This subpackage defines two packing strategies for matrix–matrix
multiplication used in the Rhombus protocol.  Both strategies take a
homomorphic context, a left‑hand matrix ``A`` of shape ``(m, k)`` and a
right‑hand matrix ``B`` of shape ``(k, n)`` and return a list of
ciphertexts, each encoding one column of the product ``A @ B``.  The
functions ``expand_v1`` and ``expand_v2`` are aliases for ``pack_v1`` and
``pack_v2``, respectively, so that callers can choose between the
vertical/contiguous and block‑wise packing schemes via names that
match the terminology used in the paper.
"""

from .pack_v1 import pack_v1
from .pack_v2 import pack_v2

# Column‑major expansions are equivalent to the corresponding pack
# strategies in this simplified implementation.  They are exposed here
# to mirror the API in the paper.
def expand_v1(ctx, A, B):
    return pack_v1(ctx, A, B)


def expand_v2(ctx, A, B):
    return pack_v2(ctx, A, B)


__all__ = ["pack_v1", "pack_v2", "expand_v1", "expand_v2"]