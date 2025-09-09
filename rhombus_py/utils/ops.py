"""Operation counter for tracking homomorphic primitive calls.

This class provides a simple container for counting how many times
various homomorphic primitives are invoked.  It is intended to be
passed as the ``op_counter`` parameter when constructing an
``HEContext``.  When present the context will increment the
corresponding counter attribute whenever a rotation, multiplication or
addition is performed.  Users can inspect these counters to gauge the
relative cost of different algorithms without performing any cryptographic
work.
"""

from __future__ import annotations


class OpCounter:
    """Count homomorphic operations.

    Instances of this class hold integer counters for the number of
    rotations (automorphisms), multiplication by plaintext, multiplication
    by ciphertext and additions performed by a context.  The counters are
    initialised to zero and incremented automatically by ``HEContext``
    when attached to it via the ``op_counter`` argument.
    """

    def __init__(self) -> None:
        self.rotations = 0
        self.mul_pt = 0
        self.mul_ct = 0
        self.adds = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "rotations": self.rotations,
            "mul_pt": self.mul_pt,
            "mul_ct": self.mul_ct,
            "adds": self.adds,
        }

__all__ = ["OpCounter"]
