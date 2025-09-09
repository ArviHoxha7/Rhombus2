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

def _rot_left_list(x: list[float], s: int) -> list[float]:
    n = len(x); s %= n
    if s == 0: return x
    return x[s:] + x[:s]

def _tile_vector_to_nslots(v: np.ndarray, nslots: int) -> list[float]:
    """Repeat v (length c) across N slots with period c."""
    c = v.shape[0]
    return [float(v[i % c]) for i in range(nslots)]

def _next_pow2(x: int) -> int:
    return 1 if x <= 1 else 1 << (x - 1).bit_length()

def _assert_pow2(x: int, name: str) -> None:
    if x & (x - 1) != 0:
        raise ValueError(f"{name} must be a power of two (got {x})")

def _build_row_input_plaintexts(ctx: HEContext, A: np.ndarray) -> tuple[list[any], int, int]:
    r, c = A.shape
    N = ctx.nslots
    if c > N:
        raise ValueError(f"Columns {c} must be <= nslots {N}")

    # rows_per_pt = floor(N / c), rounded down to power of two (>=1)
    rows_fit = max(1, N // c)
    rows_per_pt = 1 << ((rows_fit).bit_length() - 1)  # pow2 <= rows_fit

    # h with 2**h = rows_per_pt
    h = rows_per_pt.bit_length() - 1
    step_k = c  # contiguous row entries length

    pts = []
    for base in range(0, r, rows_per_pt):
        coeffs = [0.0] * N
        for t in range(rows_per_pt):
            row_idx = base + t
            if row_idx >= r:
                break
            base_idx = t * step_k
            row = A[row_idx, :]
            for j in range(c):
                pos = base_idx + j
                if pos < N:                      # guard tail if N < base_idx + c
                    coeffs[pos] = float(row[j])
        pts.append(ctx.encode(coeffs))
    return pts, rows_per_pt, h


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
        tmp = ctx.rotate(prod, i)      # cyclic left-rotate by i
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
    # coefficient encoding + row-major input packing:
    v_rep = _tile_vector_to_nslots(v, ctx.nslots)
    enc_v = ctx.encrypt(ctx.encode(v_rep))

    # 2) input-pack rows
    pts, rows_per_pt, h = _build_row_input_plaintexts(ctx, A)
    N = ctx.nslots

    # 3) multiply shared ciphertext with each plaintext
    m_plain = len(pts)
    m = 1 << (m_plain - 1).bit_length()
    ell = (m.bit_length() - 1) if m > 0 else 0
    step_j = N // (1 << (h + ell))

    if use_spp:
        # Pre-align groups in plaintext (free), then mul+reduce and SUM cts
        intermed_spp: List[Ciphertext] = []
        for j, pt in enumerate(pts):
            pt_data = pt.data  # Plaintext holds list
            shifted = _rot_left_list(pt_data, (j * step_j) % N)
            pt_shifted = ctx.encode(shifted)
            prod = ctx.mul_pt(enc_v, pt_shifted)
            reduced = _reduce_sum_by_chunks(ctx, prod, c)
            intermed_spp.append(reduced)

        # Sum to a single ciphertext (pad with zeros if needed)
        if len(intermed_spp) < m:
            intermed_spp += [Ciphertext([0.0] * N)] * (m - len(intermed_spp))
        acc = intermed_spp[0] if intermed_spp else Ciphertext([0.0] * N)
        for k in range(1, len(intermed_spp)):
            acc = ctx.add(acc, intermed_spp[k])
        out = acc
    else:
        print("Warning: mvm_row called with use_spp=False; this is less efficient") 
        # Fallback: your existing pack path (kept as-is)
        intermed = _mul_inputs(ctx, enc_v, pts, c)
        intermed = _pad_to_pow2(intermed)
        m = len(intermed)
        _ = plan_spp(m)
        out = pack_rlwes(ctx, intermed, h=h)

# Gather r outputs into prefix using the general position formula
    r = A.shape[0]
    out = _gather_outputs_to_prefix(ctx, out, r, rows_per_pt=rows_per_pt, h=h, m=m)

    return out


__all__ = ["mvm_row"]
