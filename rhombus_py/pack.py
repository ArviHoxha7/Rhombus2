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

# ----------------------------------------------------------------------
# Helper: rotation offsets used by classical reduce-sum (for benchmarks)
# ----------------------------------------------------------------------
def reduce_sum_rotations(nslots: int) -> List[int]:
    if nslots <= 1:
        return []
    shifts = []
    shift = 1
    while shift < nslots:
        shifts.append(shift)
        shift *= 2
    return shifts


# ----------------------------------------------------------------------
# Reference (direct) mapping: compute target indices in one shot.
# Useful for tests/debug. Not used by op-count benchmarks.
# ----------------------------------------------------------------------
def pack_rlwes_direct(ctx: HEContext, cts: Sequence[Ciphertext], h: int) -> Ciphertext:
    m = len(cts)
    if m == 0:
        raise ValueError("At least one ciphertext is required for packing")
    if m & (m - 1) != 0:
        raise ValueError("Number of ciphertexts must be a power of two")

    nslots = ctx.nslots
    ell = int(log2(m))
    num_coeffs = 1 << h
    if (m << h) > nslots:
        # BUGFIX: add f-string so {h} prints.
        raise ValueError(f"Not enough slots to pack the given ciphertexts with h={h}")

    out = [0.0] * nslots
    scale = m  # 2**ell
    step_k = nslots // (1 << h)
    step_j = nslots // (1 << (h + ell))
    for j, ct in enumerate(cts):
        data = ct.data
        for k in range(num_coeffs):
            src_idx = step_k * k
            dst_idx = step_k * k + step_j * j
            out[dst_idx] = scale * data[src_idx]
    return Ciphertext(out, length=None)


# ----------------------------------------------------------------------
# Algorithm 1 (PackRLWEs) via automorphisms (rotations) + adds.
# This mirrors the binary tree packing so op counters reflect reality.
# ----------------------------------------------------------------------
def pack_rlwes(ctx: HEContext, cts: Sequence[Ciphertext], h: int) -> Ciphertext:
    """
    Algorithm 1: PackRLWEs using rotate + add.

    For m = len(cts) = 2**ell and h >= 0:
      - Keep only coeffs at indices k * (N/2**h) from each input,
      - rotate the j-th input LEFT by j * (N/2**(h+ell)),
      - add all together,
      - scale by m.
    """
    m = len(cts)
    if m == 0:
        raise ValueError("At least one ciphertext is required for packing")
    if m & (m - 1) != 0:
        raise ValueError("Number of ciphertexts must be a power of two")

    n = ctx.nslots
    ell = (m.bit_length() - 1)
    num_coeffs = 1 << h
    if (m << h) > n:
        raise ValueError(f"Not enough slots to pack the given ciphertexts with h={h}")

    # Live coefficient stride and interleave stride
    step_k = n // (1 << h)           # positions we keep: 0, step_k, 2*step_k, ...
    step_j = n // (1 << (h + ell))   # per-input offset in the final layout

    # Build plaintext mask that keeps only multiples of step_k
    mask = [0.0] * n
    for k in range(num_coeffs):
        mask[step_k * k] = 1.0
    mask_pt = ctx.encode(mask)

    # Helper: rotate LEFT by s (i -> i + s mod n) using the context's rotate()
    # which usually rotates RIGHT by the given amount.
    def rot_left(ct: Ciphertext, s: int) -> Ciphertext:
        s = s % n
        if s == 0:
            return ct
        # right-rotate by n - s == left-rotate by s
        return ctx.rotate(ct, (n - s) % n)

    # Mask, rotate-left by j*step_j, and add
    acc: Ciphertext | None = None
    for j, ct in enumerate(cts):
        masked = ctx.mul_pt(ct, mask_pt)
        rotated = rot_left(masked, j * step_j)
        acc = rotated if acc is None else ctx.add(acc, rotated)

    # Scale by m (2**ell) as per Algorithm 1's effect
    scale_all = ctx.encode([float(m)] * n)
    out = ctx.mul_pt(acc, scale_all)
    return out

