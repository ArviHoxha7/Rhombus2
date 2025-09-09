"""Matrix–vector multiplication routines.

This module implements a simplified version of the Rhombus matrix–vector
multiplication routines.  Only the row‑major variant is provided
explicitly here.  The column‑major variant lives in
``mvm_expand.py``.  In the original paper these functions use input
packing, split‑point picking (SPP) and output packing to minimise the
number of homomorphic operations.  Our implementation computes the
dot products directly in the clear and then re‑encrypts the result.

The exposed function ``mvm_row_major`` takes a context, a dense
matrix and a vector, performs the matrix–vector product and returns a
single ciphertext encoding the result.  It optionally accepts a
``spp`` flag and a ``split_point`` parameter for compatibility with
the API, though these parameters are ignored in this simplified
version.
"""

from __future__ import annotations

import math
import numpy as np
from typing import List

from .he_context import HEContext, Ciphertext
from .pack import pack_rlwes
from .common.spp import plan_spp

def _tile_vector_to_nslots(v: np.ndarray, nslots: int) -> list[float]:
    """Repeat v (length c) across N slots with period c."""
    c = v.shape[0]
    return [float(v[i % c]) for i in range(nslots)]

def _next_pow2(x: int) -> int:
    return 1 if x <= 1 else 1 << (x - 1).bit_length()

def _assert_pow2(x: int, name: str) -> None:
    if x & (x - 1) != 0:
        raise ValueError(f"{name} must be a power of two (got {x})")

def _build_row_input_plaintexts(
    ctx: HEContext, A: np.ndarray
) -> tuple[List[any], int, int]:
    """
    Input packing (row-major):
    - Pack R = N / C rows per plaintext (R must be a power of two).
    - Live coefficients are at indices t * step_k, where step_k = N / C.
    - Within one packed plaintext, we place row-sums for each 'row slot' t.

    Returns: (list of plaintexts, rows_per_pt (R), h)
    """
    r, c = A.shape
    N = ctx.nslots
    if c > N:
        raise ValueError(f"Columns {c} must be <= nslots {N}")

    # rows_per_pt = N / c (must be integer). If not, pad columns (rare in row-major).
    if N % c != 0:
        raise ValueError(f"N={N} must be divisible by cols={c} for row-major input packing")
    rows_per_pt = N // c
    _assert_pow2(rows_per_pt, "rows_per_pt")

    # h is defined so that number of live coeffs per input is 2**h = rows_per_pt
    h = rows_per_pt.bit_length() - 1
    step_k = N // (1 << h)  # == N / rows_per_pt == c

    pts = []
    # We will group rows_per_pt rows per plaintext; last group may be partial (pad with zeros).
    for base in range(0, r, rows_per_pt):
        coeffs = [0.0] * N
        for t in range(rows_per_pt):
            row_idx = base + t
            if row_idx >= r:
                break  # zero-padding for missing rows
            # Place the dot-product template for row 'row_idx' at coeff index t*step_k
            # With coefficient encoding, multiplying Enc(v) by a plaintext that has
            # the row entries aligned at multiples of 'step_k' accumulates the row·v
            # into the live position (t*step_k).
            # We inject the row entries across C consecutive coefficients offset by +0..(c-1)
            # starting at base index t*step_k.
            base_idx = t * step_k
            row = A[row_idx, :]
            for j in range(c):
                # Place row[j] at position base_idx + j
                coeffs[base_idx + j] = row[j]
        pts.append(ctx.encode(coeffs))
    return pts, rows_per_pt, h

def _mul_inputs(ctx: HEContext, enc_v: Ciphertext, pts: List[any]) -> List[Ciphertext]:
    """Multiply shared ciphertext enc(v) by each input-packed plaintext."""
    return [ctx.mul_pt(enc_v, pt) for pt in pts]

def _pad_to_pow2(cts: List[Ciphertext]) -> List[Ciphertext]:
    """Pad list of ciphertexts with zeros up to next power of two (required by pack_rlwes)."""
    m = len(cts)
    m2 = _next_pow2(m)
    if m2 == m:
        return cts
    if m == 0:
        return cts
    N = len(cts[0].data)
    zero_ct = Ciphertext([0.0] * N)
    return cts + [zero_ct] * (m2 - m)

def _reduce_sum_by_chunks(ctx: HEContext, prod: Ciphertext, chunk: int) -> Ciphertext:
    """
    Segment-wise sum over chunks of length `chunk` across the N slots.
    After this, only indices that are multiples of `chunk` hold the sum of
    their chunk; all other indices are zeroed (via masking each step).
    """
    n = ctx.nslots
    if chunk <= 1:
        return prod

    # Mask that keeps only base indices (0, chunk, 2*chunk, ...)
    base_mask = [0.0] * n
    for i in range(0, n, chunk):
        base_mask[i] = 1.0
    base_pt = ctx.encode(base_mask)

    # Start with the base positions of prod
    acc = ctx.mul_pt(prod, base_pt)

    # Add rotated copies, masked back onto base positions
    # This performs: sum_{i=1..chunk-1} prod rotated by i, sampled at bases
    for i in range(1, chunk):
        tmp = ctx.rotate(prod, i)      # cyclic right-rotate by i
        tmp = ctx.mul_pt(tmp, base_pt) # keep only base indices
        acc = ctx.add(acc, tmp)

    return acc

def _mul_inputs(ctx: HEContext, enc_v: Ciphertext, pts: List[any], c: int) -> List[Ciphertext]:
    """Multiply Enc(v) by each input-packed plaintext, then reduce-sum within each chunk of size c."""
    out = []
    for pt in pts:
        prod = ctx.mul_pt(enc_v, pt)
        reduced = _reduce_sum_by_chunks(ctx, prod, c)
        out.append(reduced)
    return out

def _gather_outputs_to_prefix(
    ctx: HEContext,
    ct: Ciphertext,
    r: int,
    *,
    rows_per_pt: int,
    h: int,
    m: int
) -> Ciphertext:
    """
    Gather the r outputs from their sparse, interleaved positions into slots 0..r-1.

    Output positions after PackRLWEs are:
        pos(i) = step_k * k + step_j * j
      with:
        i in [0..r-1],
        k = i % rows_per_pt,
        j = i // rows_per_pt,
        step_k = N / 2^h,
        step_j = N / 2^(h + ell),
        m = 2^ell  (power-of-two padded count of intermediate ciphertexts).

    We rotate each pos(i) to slot 0, mask, then rotate left by i to place it at slot i.
    """
    n = ctx.nslots
    if r <= 0:
        return ct

    # steps derived from (h, m)
    ell = (m.bit_length() - 1) if m > 0 else 0
    step_k = n // (1 << h)
    step_j = n // (1 << (h + ell))

    # mask that keeps only index 0
    mask0 = [0.0] * n
    mask0[0] = 1.0
    mask0_pt = ctx.encode(mask0)

    acc = Ciphertext([0.0] * n)

    for i in range(r):
        k = i % rows_per_pt
        j = i // rows_per_pt
        pos = (step_k * k + step_j * j) % n

        # bring pos -> slot 0 (right-rotate by pos)
        tmp = ctx.rotate(ct, pos)
        # keep only slot 0
        tmp = ctx.mul_pt(tmp, mask0_pt)
        # place at slot i: left-rotate by i  == right-rotate by n - i
        if i != 0:
            tmp = ctx.rotate(tmp, (n - i) % n)
        acc = ctx.add(acc, tmp)

    return acc


def mvm_row(
    ctx: HEContext,
    A: np.ndarray,
    v: np.ndarray,
    *,
    use_spp: bool = True,   # hook present; real SPP reuse comes next step
) -> Ciphertext:
    """
    Row-major MVM (Algorithm 2 skeleton):
      1) enc(v)
      2) input-pack rows: R=N/C rows per plaintext (R must be power of two)
      3) ct_j = Enc(v) * pt_j
      4) output-pack: PackRLWEs(ct_list, h=log2(R))
      5) (Optional) bandwidth trim can be applied by the caller.
    """
    if not isinstance(A, np.ndarray):
        A = np.asarray(A, dtype=float)
    if not isinstance(v, np.ndarray):
        v = np.asarray(v, dtype=float)

    r, c = A.shape
    if v.shape[0] != c:
        raise ValueError(f"Vector length {v.shape[0]} must equal number of columns {c}")
    if ctx.nslots & (ctx.nslots - 1) != 0:
        raise ValueError("nslots must be a power of two")

    # 1) enc(v)
    # coefficient encoding + row-major input packing
    v_rep = _tile_vector_to_nslots(v, ctx.nslots)
    enc_v = ctx.encrypt(ctx.encode(v_rep))

    # 2) input-pack rows
    pts, rows_per_pt, h = _build_row_input_plaintexts(ctx, A)

    # 3) multiply shared ciphertext with each plaintext
    # (SPP hook: in the optimized variant we would pre-rotate enc_v and use
    # the cache to reduce rotations inside PackRLWEs; left for next step)
    intermed = _mul_inputs(ctx, enc_v, pts, c)

    # 4) output-pack via Algorithm 1
    intermed = _pad_to_pow2(intermed)
    m = len(intermed)
    # SPP plan computed here; currently unused but kept for future optimization.
    _ = plan_spp(m)
    out = pack_rlwes(ctx, intermed, h=h)

# Gather r outputs into prefix using the general position formula
    r = A.shape[0]
    m = len(intermed)  # this is power-of-two padded length used above
    out = _gather_outputs_to_prefix(ctx, out, r, rows_per_pt=rows_per_pt, h=h, m=m)

    return out


__all__ = ["mvm_row"]
