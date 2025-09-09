"""Column‑major matrix–vector multiplication.

This module provides a simplified column‑major variant of the
matrix–vector multiplication described in the Rhombus paper.  In the
full scheme this variant packs the columns of the matrix and applies
split‑point picking differently to the row‑major version.  The code
below computes the product directly on plaintext data and then
re‑encrypts it.  The function signature mirrors that of
``mvm_row_major`` for API compatibility.
"""

from __future__ import annotations

import numpy as np
from typing import List, Tuple

from .he_context import HEContext, Ciphertext
from .pack import pack_rlwes


# ---------- small helpers -----------------------------------------------------

def _next_pow2(x: int) -> int:
    return 1 if x <= 1 else 1 << (x - 1).bit_length()

def _pad_cts_to_pow2(cts: List[Ciphertext]) -> List[Ciphertext]:
    if not cts:
        return cts
    m = len(cts)
    m2 = _next_pow2(m)
    if m2 == m:
        return cts
    N = len(cts[0].data)
    zero = Ciphertext([0.0] * N)
    return cts + [zero] * (m2 - m)

def _rot_left_list(x: List[float], s: int) -> List[float]:
    n = len(x)
    s %= n
    if s == 0:
        return x
    return x[s:] + x[:s]

def _groups_and_steps(ctx: HEContext, r: int, c: int) -> Tuple[int, int, int]:
    """
    rows_per_pt = N / c  (must divide N and be a power of two)
    step_k = N / rows_per_pt = c
    h where 2**h = rows_per_pt
    """
    N = ctx.nslots
    if c > N:
        raise ValueError(f"cols {c} must be <= nslots {N}")
    # rows_per_pt = floor(N / c), then round DOWN to a power of two (at least 1)
    rows_fit = max(1, N // c)
    rows_per_pt = 1 << (rows_fit.bit_length() - 1)
    h = rows_per_pt.bit_length() - 1
    # IMPORTANT: step_k must match gather's layout = N / 2**h
    step_k = N // (1 << h)
    return rows_per_pt, step_k, h

def _make_const_ct(ctx: HEContext, scalar: float) -> Ciphertext:
    N = ctx.nslots
    pt = ctx.encode([float(scalar)] * N)
    return ctx.encrypt(pt)

def _build_column_group_plaintexts(
    ctx: HEContext,
    col: np.ndarray,
    r: int,
    rows_per_pt: int,
    step_k: int,
) -> List[any]:
    """
    For a single column vector `col` (length r), produce plaintexts per group.
    In group g (rows base..base+rows_per_pt-1), place nonzeros ONLY at base indices
    t*step_k (t=0..rows_per_pt-1) with values col[base+t].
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


# ---------- gather: make outputs contiguous in slots 0..r-1 ------------------

def _gather_outputs_to_prefix(
    ctx: HEContext,
    ct: Ciphertext,
    r: int,
    *,
    rows_per_pt: int,
    h: int,
    m: int,
) -> Ciphertext:
    """
    After packing m=2**ell groups, the i-th output is at:
        pos(i) = step_k * (i % rows_per_pt) + step_j * (i // rows_per_pt)
      where step_k = N/2**h, step_j = N/2**(h+ell).
    Bring pos(i) -> slot 0 (RIGHT rotate by pos == LEFT by N-pos), mask,
    then LEFT rotate by i to place at index i.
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

        tmp = ctx.rotate(ct, (n - pos) % n)  # RIGHT by pos
        tmp = ctx.mul_pt(tmp, mask0_pt)      # keep slot 0 only
        if i != 0:
            tmp = ctx.rotate(tmp, i)         # LEFT by i -> slot i
        acc = ctx.add(acc, tmp)
    return acc


# ---------- public API: column-major MVM (Alg. 4) ----------------------------

def mvm_col(
    ctx: HEContext,
    A: np.ndarray,
    v: np.ndarray,
    *,
    use_spp: bool = True,
) -> Ciphertext:
    """
    Column-major MVM (Algorithm 4):

      For each column j of A:
        - const_ct = Enc(all-slots = v[j])
        - build per-group plaintexts for A[:, j] with nonzeros at t*step_k
        - (SPP) shift each group's plaintext LEFT by g*step_j (free), mul, and SUM groups
          (fallback) mul all groups and PackRLWEs them
      Finally, gather the r outputs into the prefix (slots 0..r-1).

    Note: Positive rotation is LEFT in this toy context.
    """
    if not isinstance(A, np.ndarray):
        A = np.asarray(A, dtype=float)
    if not isinstance(v, np.ndarray):
        v = np.asarray(v, dtype=float)

    r, c = A.shape
    if v.shape[0] != c:
        raise ValueError(f"Vector length {v.shape[0]} must equal columns {c}")

    rows_per_pt, step_k, h = _groups_and_steps(ctx, r, c)
    N = ctx.nslots

    # Number of groups (plaintexts) needed to cover r rows
    m_groups = (r + rows_per_pt - 1) // rows_per_pt
    m_pow2 = _next_pow2(m_groups)
    ell = (m_pow2.bit_length() - 1) if m_pow2 > 0 else 0
    step_j = N // (1 << (h + ell))

    # Accumulate contributions across columns
    # We'll build either:
    #   - SPP path: per-group accumulators, then sum groups to a single ct
    #   - Fallback: a list of group ciphertexts to pack
    if use_spp:
        group_accum: List[Ciphertext] = [Ciphertext([0.0] * N) for _ in range(m_groups)]
        for j in range(c):
            const_ct = _make_const_ct(ctx, float(v[j]))
            pts = _build_column_group_plaintexts(ctx, A[:, j], r, rows_per_pt, step_k)
            # Align each group's plaintext by g*step_j (free), then multiply and add
            for g, pt in enumerate(pts):
                shifted = _rot_left_list(pt.data, (g * step_j) % N)  # pre-align for packing
                prod = ctx.mul_pt(const_ct, ctx.encode(shifted))
                group_accum[g] = ctx.add(group_accum[g], prod)

        # Sum aligned groups (pad to pow2 length for consistent 'm' in gather)
        if len(group_accum) < m_pow2:
            group_accum += [Ciphertext([0.0] * N)] * (m_pow2 - len(group_accum))
        acc = group_accum[0] if group_accum else Ciphertext([0.0] * N)
        for k in range(1, len(group_accum)):
            acc = ctx.add(acc, group_accum[k])
        out = acc
        m_used = m_pow2
    else:
        # Fallback: multiply per group and pack them via PackRLWEs
        to_pack: List[Ciphertext] = []
        for j in range(c):
            const_ct = _make_const_ct(ctx, float(v[j]))
            pts = _build_column_group_plaintexts(ctx, A[:, j], r, rows_per_pt, step_k)
            for pt in pts:
                to_pack.append(ctx.mul_pt(const_ct, pt))
        to_pack = _pad_cts_to_pow2(to_pack)
        out = pack_rlwes(ctx, to_pack, h=h)
        m_used = len(to_pack)

    # Gather r outputs into slots 0..r-1
    out = _gather_outputs_to_prefix(ctx, out, r, rows_per_pt=rows_per_pt, h=h, m=m_used)
    return out


__all__ = ["mvm_col"]

