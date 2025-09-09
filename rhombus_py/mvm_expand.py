"""Column‑major matrix–vector multiplication.

This module provides a simplified column‑major variant of the
matrix–vector multiplication described in the Rhombus paper.  In the
full scheme this variant packs the columns of the matrix and applies
split‑point picking differently to the row‑major version.  The code
below computes the product directly on plaintext data and then
re‑encrypts it.  The function signature mirrors that of
``mvm_row_major`` for API compatibility.
"""

# rhombus_py/mvm_expand.py
from __future__ import annotations

import numpy as np
from typing import List, Tuple
from .he_context import HEContext, Ciphertext
from .pack import pack_rlwes

def _next_pow2(x: int) -> int:
    return 1 if x <= 1 else 1 << (x - 1).bit_length()

def _pad_to_pow2(cts: List[Ciphertext]) -> List[Ciphertext]:
    m = len(cts)
    m2 = _next_pow2(m)
    if m2 == m:
        return cts
    if m == 0:
        return cts
    N = len(cts[0].data)
    zero_ct = Ciphertext([0.0] * N)
    return cts + [zero_ct] * (m2 - m)

def _groups_and_steps(ctx: HEContext, r: int, c: int) -> Tuple[int, int, int]:
    """
    Returns (rows_per_pt, step_k, h)
    rows_per_pt = N / c must be a power of two (matching your row-major path).
    step_k = N / rows_per_pt = c
    h = log2(rows_per_pt)
    """
    N = ctx.nslots
    if c > N or N % c != 0:
        raise ValueError(f"N={N} must be divisible by cols={c} (and c<=N)")
    rows_per_pt = N // c
    if rows_per_pt & (rows_per_pt - 1) != 0:
        raise ValueError("rows_per_pt must be a power of two")
    h = rows_per_pt.bit_length() - 1
    step_k = N // (1 << h)  # == c
    return rows_per_pt, step_k, h

def _make_const_ct(ctx: HEContext, scalar: float) -> Ciphertext:
    N = ctx.nslots
    pt = ctx.encode([float(scalar)] * N)
    return ctx.encrypt(pt)

def _build_column_group_plaintexts(ctx: HEContext, col: np.ndarray, r: int, rows_per_pt: int, step_k: int) -> List[any]:
    """
    For one column vector of length r, build m=ceil(r/rows_per_pt) plaintexts.
    Each plaintext has non-zeros ONLY at base positions t*step_k, carrying col[base+t].
    """
    N = ctx.nslots
    pts: List[any] = []
    for base in range(0, r, rows_per_pt):
        coeffs = [0.0] * N
        take = min(rows_per_pt, r - base)
        for t in range(take):
            coeffs[t * step_k] = float(col[base + t])
        pts.append(ctx.encode(coeffs))
    return pts

def _gather_outputs_to_prefix(ctx: HEContext, ct: Ciphertext, r: int, *, rows_per_pt: int, h: int, m: int) -> Ciphertext:
    """
    Same 'general gather' you used for row-major: move outputs sitting at
    pos(i) = step_k*(i % rows_per_pt) + step_j*(i // rows_per_pt)
    into slots 0..r-1.
    """
    n = ctx.nslots
    if r <= 0:
        return ct
    ell = (m.bit_length() - 1) if m > 0 else 0
    step_k = n // (1 << h)
    step_j = n // (1 << (h + ell))

    mask0 = [0.0] * n
    mask0[0] = 1.0
    mask0_pt = ctx.encode(mask0)

    acc = Ciphertext([0.0] * n)
    for i in range(r):
        k = i % rows_per_pt
        j = i // rows_per_pt
        pos = (step_k * k + step_j * j) % n
        tmp = ctx.rotate(ct, pos)
        tmp = ctx.mul_pt(tmp, mask0_pt)
        if i != 0:
            tmp = ctx.rotate(tmp, (n - i) % n)
        acc = ctx.add(acc, tmp)
    return acc

def mvm_col(ctx: HEContext, A: np.ndarray, v: np.ndarray) -> Ciphertext:
    """
    Column-major MVM (Algorithm 4 skeleton, correctness-first):
      - Build per-group accumulators (one per rows_per_pt group).
      - For each column j:
          * const-ct = Enc(all-slots = v[j])
          * per-group plaintexts (non-zeros at base indices t*step_k) from A[:, j]
          * multiply and add into group accumulators
      - Pack groups via PackRLWEs (h=log2(rows_per_pt))
      - Gather r outputs into the prefix (0..r-1)
    """
    if not isinstance(A, np.ndarray):
        A = np.asarray(A, dtype=float)
    if not isinstance(v, np.ndarray):
        v = np.asarray(v, dtype=float)

    r, c = A.shape
    if v.shape[0] != c:
        raise ValueError(f"Vector length {v.shape[0]} must equal columns {c}")

    rows_per_pt, step_k, h = _groups_and_steps(ctx, r, c)
    m_groups = (r + rows_per_pt - 1) // rows_per_pt

    # Initialize per-group accumulators
    N = ctx.nslots
    accum: List[Ciphertext] = [Ciphertext([0.0] * N) for _ in range(m_groups)]

    # Iterate columns: expand v[j] to a constant-ct, then multiply/add into groups
    for j in range(c):
        const_ct = _make_const_ct(ctx, float(v[j]))
        col = A[:, j]
        pts = _build_column_group_plaintexts(ctx, col, r, rows_per_pt, step_k)
        for g, pt in enumerate(pts):
            prod = ctx.mul_pt(const_ct, pt)
            accum[g] = ctx.add(accum[g], prod)

    # Pack the m_groups accumulators and gather
    accum = _pad_to_pow2(accum)
    m = len(accum)
    out = pack_rlwes(ctx, accum, h=h)
    out = _gather_outputs_to_prefix(ctx, out, r, rows_per_pt=rows_per_pt, h=h, m=m)
    return out

__all__ = ["mvm_column_major"]
