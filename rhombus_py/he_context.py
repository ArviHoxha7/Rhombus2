"""Simplified homomorphic context and ciphertext representation.

This module provides a lightweight abstraction over the homomorphic
encryption primitives described in the Rhombus paper.  In the real
scheme each message is embedded in a polynomial ring and encrypted
under the Ring Learning With Errors (RLWE) assumption.  Here we avoid
all cryptographic complexity by representing plaintexts and ciphertexts
as Python lists.  The purpose of the context is to supply a common
interface for encoding, (pseudo‑)encrypting, decoding and performing
basic homomorphic operations such as rotation, multiplication and
addition.  An optional operation counter can be attached to monitor
the number of primitive calls executed by a given algorithm.

The ``HEContext`` class exposes:

* ``encode``: pad a list of scalars up to ``nslots`` and return a
  plaintext list.  Coefficient encoding is used, so the input data
  appears in the lower coefficients and the remaining coefficients are
  filled with zeros.
* ``encrypt``: wrap a plaintext list in a ``Ciphertext`` object.
  Encryption does not change the data in this simplified model.
* ``decrypt``: extract the underlying list from a ciphertext and
  truncate it to a given length.  Decryption is the inverse of
  ``encrypt`` in this model.
* ``rotate``: perform a cyclic rotation of a ciphertext’s coefficients.
  Positive shifts rotate to the left; negative shifts rotate to the
  right.  A new ciphertext object is returned.
* ``mul_pt``: multiply a ciphertext by a plaintext componentwise.
* ``mul_ct``: multiply two ciphertexts componentwise.
* ``add``: add two ciphertexts componentwise.

An ``HEContext`` has a fixed number of slots ``nslots`` which
determines the degree of the underlying polynomial modulus.  The
``preset`` parameter controls the default slot count: fast, balanced
and precise choose increasing values.  When a custom ``nslots`` is
supplied it overrides the preset selection.  The context may hold a
reference to an ``OpCounter`` (see ``rhombus_py.utils.ops``) used to
increment operation counts whenever the primitive methods are called.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional

# Optional op counter (safe to run without it)
try:
    from .utils.ops import OpCounter  # noqa: F401
except Exception:  # pragma: no cover
    OpCounter = object  # type: ignore


@dataclass
class Plaintext:
    """Wrapper for a plaintext vector (toy model)."""
    data: List[float]


@dataclass
class Ciphertext:
    """Wrapper for a ciphertext vector (toy model)."""
    data: List[float]
    length: Optional[int] = None


class HEContext:
    """
    Simplified HE context (toy).

    Conventions:
      • Positive rotation = LEFT.
      • If an op-counter is supplied, it should expose attributes:
        rotations, mul_pt, mul_ct, adds
      • We expose the counter as both `op_counter` and `ops` for compatibility.
    """

    def __init__(
        self,
        preset: str = "balanced",
        nslots: Optional[int] = None,
        op_counter: Optional[object] = None,
    ):
        preset_slots = {"fast": 1024, "balanced": 2048, "precise": 4096}
        if nslots is not None:
            if nslots <= 0 or (nslots & (nslots - 1)) != 0:
                raise ValueError("nslots must be a positive power of two")
            self.nslots = nslots
        else:
            if preset not in preset_slots:
                raise ValueError(f"Unknown preset '{preset}'. Choose from fast, balanced, precise.")
            self.nslots = preset_slots[preset]

        # Operation counter (optional). Expose under two names.
        self.op_counter = op_counter
        self.ops = op_counter

    # -------------------- Encoding/Decoding --------------------

    def encode(self, values: Iterable[float]) -> Plaintext:
        """Pad/truncate to exactly nslots (toy CKKS-style layout)."""
        data_list = [float(x) for x in values]
        if len(data_list) > self.nslots:
            encoded = data_list[: self.nslots]
        else:
            encoded = data_list + [0.0] * (self.nslots - len(data_list))
        return Plaintext(encoded)

    def decode(self, pt: Plaintext) -> List[float]:
        return list(pt.data)

    # -------------------- Encrypt/Decrypt --------------------

    def encrypt(self, pt: Plaintext) -> Ciphertext:
        # No noise model here; just copy the data.
        return Ciphertext(data=list(pt.data), length=None)

    def decrypt(self, ct: Ciphertext, length: Optional[int] = None) -> List[float]:
        data = list(ct.data)
        return data[:length] if length is not None else data

    # -------------------- Op counting helper --------------------

    def _bump(self, name: str) -> None:
        """Increment the named counter on any attached op counter(s)."""
        for counter in (self.op_counter, getattr(self, "ops", None)):
            if counter is None:
                continue
            if hasattr(counter, name):
                setattr(counter, name, getattr(counter, name) + 1)

    # -------------------- Homomorphic primitives --------------------

    def rotate(self, ct: Ciphertext, shift: int) -> Ciphertext:
        """
        Cyclic rotation. Positive `shift` rotates LEFT by `shift` slots.
        Use `rotate_right(ct, k)` for a right-rotation by k.
        """
        n = self.nslots
        s = shift % n
        rotated = ct.data[s:] + ct.data[:s]
        self._bump("rotations")
        return Ciphertext(rotated, length=ct.length)

    # Convenience: explicit direction helpers to avoid sign confusion.
    def rotate_left(self, ct: Ciphertext, shift: int) -> Ciphertext:
        return self.rotate(ct, shift)

    def rotate_right(self, ct: Ciphertext, shift: int) -> Ciphertext:
        return self.rotate(ct, -shift)

    def mul_pt(self, ct: Ciphertext, pt: Plaintext) -> Ciphertext:
        """Componentwise multiply with a plaintext (padded/truncated to nslots)."""
        pt_data = pt.data
        if len(pt_data) < self.nslots:
            pt_data = pt_data + [0.0] * (self.nslots - len(pt_data))
        elif len(pt_data) > self.nslots:
            pt_data = pt_data[: self.nslots]
        result = [a * b for a, b in zip(ct.data, pt_data)]
        self._bump("mul_pt")
        return Ciphertext(result, length=ct.length)

    def mul_ct(self, ct1: Ciphertext, ct2: Ciphertext) -> Ciphertext:
        """Componentwise multiply two ciphertexts (toy model)."""
        if len(ct1.data) != len(ct2.data):
            raise ValueError("Ciphertexts must have the same dimension for mul_ct")
        result = [a * b for a, b in zip(ct1.data, ct2.data)]
        self._bump("mul_ct")
        return Ciphertext(result, length=ct1.length)

    def add(self, ct1: Ciphertext, ct2: Ciphertext) -> Ciphertext:
        """Componentwise add two ciphertexts."""
        if len(ct1.data) != len(ct2.data):
            raise ValueError("Ciphertexts must have the same dimension for add")
        result = [a + b for a, b in zip(ct1.data, ct2.data)]
        self._bump("adds")  # note: plural 'adds'
        return Ciphertext(result, length=ct1.length)

    # Optional convenience
    def add_plain(self, ct: Ciphertext, pt: Plaintext) -> Ciphertext:
        """Add a plaintext to a ciphertext (toy model)."""
        return self.add(ct, Ciphertext(pt.data))


__all__ = ["HEContext", "Plaintext", "Ciphertext"]

