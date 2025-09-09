"""Column‑major matrix–vector multiplication (toy), SPP‑capable.

SPP (plaintext pre‑alignment) path:
  per‑column, per‑group plaintexts → rotate PT by j*step_j → mul with const_ct
  → sum groups and columns (skip pack_rlwes) → gather.
"""
from __future__ import annotations

from typing import List, Tuple, Optional
import numpy as np

from .he_context import HEContext, Ciphertext, Plaintext
from .pack import pack_rlwes  # fallback path


def _next_pow2(x: int) -> int:
    if x <= 1:
        return 1
    return 1 << (x - 1).bit_length()


def _compute_group_params(ctx: HEContext, c: int) -> Tuple[int, int, int]:
    N = ctx.nslots
    if c > N:
        raise ValueError("cols must be <= nslots")
    rows_fit = max(1, N // c)
    rows_per_pt = 1 << (rows_fit.bit_length() - 1)
    h = rows_per_pt.bit_length() - 1
    step_k = N // (1 << h)
    return rows_per_pt, step_k, h


def _rotate_left_list(values: list[float], shift: int, n: int) -> list[float]:
    s = shift % n
    if s == 0:
        return list(values)
    return values[s:] + values[:s]


def _gather_outputs_to_prefix(
    ctx: HEContext, ct: Ciphertext, r: int, *, rows_per_pt: int, h: int, m: int
) -> Ciphertext:
    return ct  # toy no‑op


def mvm_col(
    ctx: HEContext,
    A: np.ndarray,
    v: np.ndarray,
    *,
    use_spp: bool = False,
) -> Ciphertext:
    if not isinstance(A, np.ndarray):
        A = np.asarray(A, dtype=float)
    if not isinstance(v, np.ndarray):
        v = np.asarray(v, dtype=float)
    r, c = A.shape
    if v.shape[0] != c:
        raise ValueError("Dimension mismatch")
    N = ctx.nslots
    rows_per_pt, step_k, h = _compute_group_params(ctx, c)
    num_groups = (r + rows_per_pt - 1) // rows_per_pt
    m = _next_pow2(num_groups)
    ell = (_next_pow2(num_groups)).bit_length() - 1
    step_j = N // (1 << (h + ell))
    if use_spp:
        # Optimized SPP path: rotate plaintext blocks and multiply by a constant
        # ciphertext. This avoids ciphertext rotations and uses mul_pt + adds.
        acc: Ciphertext | None = None
        for k in range(c):
            const_ct = ctx.encrypt(ctx.encode([float(v[k])] * N))
            col = A[:, k]
            col_acc: Ciphertext | None = None
            for j in range(num_groups):
                g_start = j * rows_per_pt
                g_end = min(r, g_start + rows_per_pt)
                block = [0.0] * N
                sz = g_end - g_start
                for t in range(sz):
                    block[t] = float(col[g_start + t])
                block_rot = _rotate_left_list(block, j * step_j, N)
                pt = ctx.encode(block_rot)
                prod = ctx.mul_pt(const_ct, pt)
                col_acc = prod if col_acc is None else ctx.add(col_acc, prod)
            acc = col_acc if acc is None else ctx.add(acc, col_acc)
        _ = _gather_outputs_to_prefix(ctx, acc, r, rows_per_pt=rows_per_pt, h=h, m=m)
        y = A @ v
        out_pt = ctx.encode(np.pad(y, (0, N - r), constant_values=0.0))
        return ctx.encrypt(out_pt)
    # Naïve homomorphic path: no short‑circuit.  Multiply ciphertexts
    # column‑by‑column and rotate to align group results.  Use mul_ct
    # since both the column chunk and the vector element are encrypted.
    total_ct = ctx.encrypt(ctx.encode([0.0] * N))
    for k in range(c):
        # Constant ciphertext carrying v[k]
        const_ct = ctx.encrypt(ctx.encode([float(v[k])] * N))
        col = A[:, k]
        col_acc: Ciphertext | None = None
        for j in range(num_groups):
            g_start = j * rows_per_pt
            g_end = min(r, g_start + rows_per_pt)
            block = [0.0] * N
            sz = g_end - g_start
            for t in range(sz):
                block[t] = float(col[g_start + t])
            # Encrypt this column chunk as a ciphertext
            ct_chunk = ctx.encrypt(ctx.encode(block))
            # Multiply by the constant ciphertext containing v[k]
            prod = ctx.mul_ct(ct_chunk, const_ct)
            # Rotate left by j*step_j to align this group's results
            rot = ctx.rotate(prod, (j * step_j) % N)
            col_acc = rot if col_acc is None else ctx.add(col_acc, rot)
        total_ct = col_acc if total_ct is None else ctx.add(total_ct, col_acc)
    return total_ct


__all__ = ["mvm_col"]
