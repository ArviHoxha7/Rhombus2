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

import math
import copy


@dataclass
class Plaintext:
    """Container for a plaintext vector.

    A ``Plaintext`` simply wraps a Python list.  No additional
    functionality is provided beyond storing the data.  The class is
    defined for completeness and to mirror the structure of a typical
    HE API which distinguishes between plaintexts and ciphertexts.
    """

    data: List[float]


@dataclass
class Ciphertext:
    """Container for an encrypted vector.

    In this simplified model a ``Ciphertext`` holds the same list of
    scalars as the corresponding plaintext.  The distinction between
    plaintext and ciphertext is maintained only to allow the interface
    to check whether operations are valid.  A ciphertext optionally
    records whether it came from an encoding of a vector of a given
    length to aid in decryption.
    """

    data: List[float]
    length: Optional[int] = None


class HEContext:
    """Context for simplified homomorphic operations.

    Parameters
    ----------
    preset : str, optional
        One of ``'fast'``, ``'balanced'`` or ``'precise'``.  The preset
        determines the default number of slots (polynomial degree) used
        in encoding.  Larger presets provide more slots.  The default
        is ``'balanced'``.
    nslots : int, optional
        Override the number of slots.  If provided it supersedes the
        value derived from the preset.  ``nslots`` must be a power of
        two.
    op_counter : object, optional
        An optional object with attributes ``rotations``, ``mul_pt``,
        ``mul_ct`` and ``add``.  If supplied these counters will be
        incremented when the corresponding operation is called.
    """

    def __init__(self, preset: str = "balanced", nslots: Optional[int] = None, op_counter: Optional[object] = None):
        # Define default slot counts for presets.  These values are
        # deliberately small for demonstration purposes.  In real
        # schemes one would choose much larger dimensions (e.g. 2048,
        # 4096 or higher) depending on security and noise budgets.
        preset_slots = {
            "fast": 1024,
            "balanced": 2048,
            "precise": 4096,
        }
        if nslots is not None:
            # Use the explicit slot count provided by the caller.  Sanity
            # check that it is a power of two.
            if nslots <= 0 or (nslots & (nslots - 1)) != 0:
                raise ValueError("nslots must be a positive power of two")
            self.nslots = nslots
        else:
            if preset not in preset_slots:
                raise ValueError(f"Unknown preset '{preset}'. Choose from fast, balanced, precise.")
            self.nslots = preset_slots[preset]
        # Operation counter is optional.  If provided the primitive methods
        # will update the corresponding counters.
        self.op_counter = op_counter

    # ------------------------------------------------------------------
    # Encoding/decoding
    # ------------------------------------------------------------------
    def encode(self, values: Iterable[float]) -> Plaintext:
        """Encode a sequence of scalars into a plaintext vector.

        The input sequence is converted to a list of floats and padded
        with zeros until it reaches ``self.nslots`` elements.  If the
        sequence is longer than ``nslots`` it will be truncated.

        Parameters
        ----------
        values : iterable of float
            The data to encode.

        Returns
        -------
        Plaintext
            A plaintext containing the padded list.
        """
        data_list = [float(x) for x in values]
        if len(data_list) > self.nslots:
            # Truncate if the data exceeds the slot count.
            encoded = data_list[: self.nslots]
        else:
            # Pad with zeros up to nslots.
            encoded = data_list + [0.0] * (self.nslots - len(data_list))
        return Plaintext(encoded)

    def decode(self, pt: Plaintext) -> List[float]:
        """Decode a plaintext into a list of scalars.

        This method simply returns a copy of the underlying data list.
        No additional processing is performed in this simplified model.

        Parameters
        ----------
        pt : Plaintext
            The plaintext to decode.

        Returns
        -------
        list of float
            The decoded data.
        """
        return list(pt.data)

    # ------------------------------------------------------------------
    # Encryption/decryption
    # ------------------------------------------------------------------
    def encrypt(self, pt: Plaintext) -> Ciphertext:
        """Encrypt a plaintext into a ciphertext.

        In this simplified model encryption is a no‑op that simply wraps
        the plaintext data in a ``Ciphertext`` object.  A copy of the
        data list is stored to avoid accidental mutation.

        Parameters
        ----------
        pt : Plaintext
            The plaintext to encrypt.

        Returns
        -------
        Ciphertext
            A ciphertext containing a copy of the plaintext data.
        """
        return Ciphertext(data=list(pt.data), length=None)

    def decrypt(self, ct: Ciphertext, length: Optional[int] = None) -> List[float]:
        """Decrypt a ciphertext into a list of scalars.

        Decryption returns a copy of the underlying data and optionally
        truncates it to ``length`` elements.  In a real scheme this
        method would also remove noise and apply modulus switching; here
        it simply slices the list.

        Parameters
        ----------
        ct : Ciphertext
            The ciphertext to decrypt.
        length : int, optional
            If provided the returned list is truncated to this
            length.  Otherwise the full list of length ``nslots`` is
            returned.

        Returns
        -------
        list of float
            The decrypted (and possibly truncated) data.
        """
        data = list(ct.data)
        if length is not None:
            return data[:length]
        return data

    # ------------------------------------------------------------------
    # Homomorphic primitives
    # ------------------------------------------------------------------
    def _update_counter(self, name: str) -> None:
        """Increment a counter on the attached operation counter if present."""
        if self.op_counter is not None and hasattr(self.op_counter, name):
            current = getattr(self.op_counter, name, 0)
            setattr(self.op_counter, name, current + 1)

    def rotate(self, ct: Ciphertext, shift: int) -> Ciphertext:
        """Cyclically rotate a ciphertext’s coefficients.

        A positive ``shift`` rotates the list to the left by that
        amount; a negative ``shift`` rotates to the right.  The result
        wraps around the ends.  A new ciphertext is returned.

        Parameters
        ----------
        ct : Ciphertext
            The ciphertext to rotate.
        shift : int
            The amount to rotate.  Positive values rotate left.

        Returns
        -------
        Ciphertext
            A new ciphertext containing the rotated data.
        """
        # Normalise the shift into the range [0, nslots).
        n = self.nslots
        s = shift % n
        rotated = ct.data[s:] + ct.data[:s]
        self._update_counter("rotations")
        return Ciphertext(rotated, length=ct.length)

    def mul_pt(self, ct: Ciphertext, pt: Plaintext) -> Ciphertext:
        """Multiply a ciphertext by a plaintext componentwise.

        The plaintext is first padded to ``nslots``.  The two lists are
        then multiplied elementwise and a new ciphertext is returned.

        Parameters
        ----------
        ct : Ciphertext
            The ciphertext operand.
        pt : Plaintext
            The plaintext operand.

        Returns
        -------
        Ciphertext
            The componentwise product of the inputs.
        """
        # Ensure the plaintext has exactly nslots coefficients.
        pt_data = pt.data
        if len(pt_data) < self.nslots:
            pt_data = pt_data + [0.0] * (self.nslots - len(pt_data))
        elif len(pt_data) > self.nslots:
            pt_data = pt_data[: self.nslots]
        result = [a * b for a, b in zip(ct.data, pt_data)]
        self._update_counter("mul_pt")
        return Ciphertext(result, length=ct.length)

    def mul_ct(self, ct1: Ciphertext, ct2: Ciphertext) -> Ciphertext:
        """Multiply two ciphertexts componentwise.

        Parameters
        ----------
        ct1, ct2 : Ciphertext
            The ciphertexts to multiply.  They must have the same
            number of slots.

        Returns
        -------
        Ciphertext
            The componentwise product.
        """
        if len(ct1.data) != len(ct2.data):
            raise ValueError("Ciphertexts must have the same dimension for mul_ct")
        result = [a * b for a, b in zip(ct1.data, ct2.data)]
        self._update_counter("mul_ct")
        return Ciphertext(result, length=ct1.length)

    def add(self, ct1: Ciphertext, ct2: Ciphertext) -> Ciphertext:
        """Add two ciphertexts componentwise.

        Parameters
        ----------
        ct1, ct2 : Ciphertext
            The ciphertexts to add.  They must have the same number of
            slots.

        Returns
        -------
        Ciphertext
            The componentwise sum.
        """
        if len(ct1.data) != len(ct2.data):
            raise ValueError("Ciphertexts must have the same dimension for add")
        result = [a + b for a, b in zip(ct1.data, ct2.data)]
        self._update_counter("add")
        return Ciphertext(result, length=ct1.length)

    # Convenience wrappers that hide plaintext encoding from the user
    def add_plain(self, ct: Ciphertext, pt: Plaintext) -> Ciphertext:
        """Add a plaintext to a ciphertext componentwise."""
        pt_ct = Ciphertext(pt.data)
        return self.add(ct, pt_ct)
