"""Packing and reduction helpers.

This module provides two core utilities used by the Rhombus routines:

* ``reduce_sum_rotations`` computes the list of rotation offsets
  required to perform a binary tree reduction over all slots in a
  ciphertext.  Although our simplified algorithms do not perform the
  reduction directly, the benchmark harness uses the length of this
  list to estimate the number of rotations that a real homomorphic
  implementation would incur.
* ``pack_rlwes`` implements the mapping described in Algorithm 1 of
  the Rhombus paper.  Given a list of ciphertexts and a parameter
  ``h``, it interleaves their lower ``2**h`` coefficients into a
  single ciphertext.  In the full RLWE setting this is achieved via
  a binary tree of automorphisms.  Here we compute the target
  positions directly on the plaintext arrays.
"""

from __future__ import annotations

from typing import List, Sequence

from math import log2

from .he_context import Ciphertext, HEContext


def reduce_sum_rotations(nslots: int) -> List[int]:
    """Return the list of rotation offsets for a full slot reduction.

    The classical approach for summing all slots of an N‑slot vector
    uses a binary tree pattern: rotate by 1 and add, rotate by 2 and
    add, rotate by 4 and add, and so on until half of the vector has
    been covered.  The number of rotations is therefore ``log2(nslots)``.

    Parameters
    ----------
    nslots : int
        The number of slots in the ciphertext.  Must be a power of two.

    Returns
    -------
    list of int
        The positive rotation offsets required to sum all slots.
    """
    if nslots <= 1:
        return []
    shifts = []
    shift = 1
    while shift < nslots:
        shifts.append(shift)
        shift *= 2
    return shifts


def pack_rlwes(ctx: HEContext, cts: Sequence[Ciphertext], h: int) -> Ciphertext:
    """Pack multiple ciphertexts into one according to the PackRLWEs mapping.

    Given ``m = len(cts)`` input ciphertexts, where ``m`` is a power of
    two, this function interleaves the first ``2**h`` coefficients of
    each ciphertext into a single output ciphertext of dimension
    ``ctx.nslots``.  The mapping is taken from Proposition 1 of the
    Rhombus paper:
    where (N =) ``ctx.nslots`` and (m = 2^ell).  Coefficients outside of
    these positions are set to zero.

    Parameters
    ----------
    ctx : HEContext
        The homomorphic context, which provides the slot count.
    cts : sequence of Ciphertext
        The ciphertexts to pack.  The number of ciphertexts must be a
        power of two and satisfy (m * 2^h le N).
    h : int
        The exponent controlling how many coefficients from each input
        ciphertext are retained.  ``2**h`` coefficients are kept.

    Returns
    -------
    Ciphertext
        The packed ciphertext.  Its length is ``ctx.nslots``.
    """
    m = len(cts)
    if m == 0:
        raise ValueError("At least one ciphertext is required for packing")
    # m must be a power of two.
    if m & (m - 1) != 0:
        raise ValueError("Number of ciphertexts must be a power of two")
    nslots = ctx.nslots
    # Compute ell such that m = 2**ell.
    ell = int(log2(m))
    # Number of coefficients to copy from each ciphertext.
    num_coeffs = 1 << h  # 2**h
    # Sanity check that the mapping fits within the available slots.
    if (m << h) > nslots:
        raise ValueError("Not enough slots to pack the given ciphertexts with h={h}")
    # Prepare an output array initialised to zeros.
    out = [0.0] * nslots
    # Precompute scaling factor m = 2**ell.
    scale = m
    # Map the selected coefficients from each input to the output.
    # For each input j and for each k in [0, 2**h), take the coefficient at
    # position (N/2**h) * k in the input and place scale * value at
    # position (N/2**h) * k + (N/2**(h+ell)) * j in the output.
    step_k = nslots // (1 << h)
    step_j = nslots // (1 << (h + ell))
    for j, ct in enumerate(cts):
        data = ct.data
        for k in range(num_coeffs):
            src_idx = step_k * k
            dst_idx = step_k * k + step_j * j
            out[dst_idx] = scale * data[src_idx]
    return Ciphertext(out, length=None)


__all__ = ["reduce_sum_rotations", "pack_rlwes"]
