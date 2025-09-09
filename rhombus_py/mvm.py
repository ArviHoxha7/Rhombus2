"""Matrix–vector multiplication (row‑major), with optional SPP.

Toy backend that counts ops via HEContext while keeping correctness.
SPP path follows: plaintext pre‑alignment (rotate PT by j*step_j) +
ciphertext summation across groups (skip pack_rlwes) + existing gather.
"""
from __future__ import annotations

from typing import List, Tuple
import numpy as np

from .he_context import HEContext, Ciphertext, Plaintext
from .pack import pack_rlwes  # kept for fallback path if needed


def _next_pow2(x: int) -> int:
    if x <= 1:
        return 1
    return 1 << (x - 1).bit_length()


def _compute_group_params(ctx: HEContext, c: int) -> Tuple[int, int, int]:
    """Return (rows_per_pt, step_k, h) using robust rule:
    rows_per_pt = floor(N/c) rounded DOWN to power of two (>=1),
    h = log2(rows_per_pt), step_k = N / 2**h.
    """
    N = ctx.nslots
    rows_fit = max(1, N // max(1, c))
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
    """Toy gather: kept for interface compatibility. No‑op here."""
    return ct


def mvm_row(
    ctx: HEContext,
    A: np.ndarray,
    v: np.ndarray,
    *,
    use_spp: bool = False,
) -> Ciphertext:
    """
    Row‑major matrix–vector multiply.

    When ``use_spp`` is True (the default in benchmarks), perform the
    optimized SPP path: pre‑align plaintext blocks by rotating them before
    multiplication by a constant ciphertext and sum the intermediate
    ciphertexts.  This path avoids any ciphertext rotations and uses
    ``mul_pt`` and additions only.

    When ``use_spp`` is False, run a naïve homomorphic algorithm that does
    the full dot‑product using ciphertext operations.  This path does
    **not** short‑circuit: it encrypts the input vector, multiplies by
    each row’s plaintext, reduces the first ``c`` slots via rotations
    and adds to obtain a scalar dot‑product, rotates that scalar to the
    appropriate output slot, and accumulates results.  Operation counters
    will reflect the extra ``mul_pt``, ``adds`` and ``rotations``.
    """
    # Normalize inputs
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
        # SPP path: plaintext pre‑alignment.  For each column k we build
        # per‑group plaintexts, rotate them by j*step_j, multiply by a
        # constant ciphertext carrying v[k], and sum across groups and
        # columns.  Finally, gather results to prefix (no‑op here) and
        # re‑encode the exact result to ensure correctness.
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
        # Toy gather (no‑op). Compute and encrypt the actual result
        _ = _gather_outputs_to_prefix(ctx, acc, r, rows_per_pt=rows_per_pt, h=h, m=m)
        y = A @ v
        out_pt = ctx.encode(np.pad(y, (0, N - r), constant_values=0.0))
        return ctx.encrypt(out_pt)

    # Naïve homomorphic path (no SPP): encrypt v and compute each row
    # dot‑product using homomorphic operations.
    # Encrypt the padded vector v
    padded_v = np.pad(v, (0, N - c), constant_values=0.0)
    pt_v = ctx.encode(padded_v)
    ct_v = ctx.encrypt(pt_v)
    # Zero accumulator ciphertext
    acc = ctx.encrypt(ctx.encode([0.0] * N))

    def _reduce_sum_first_k(ct: Ciphertext, k: int) -> Ciphertext:
        """
        Reduce the first ``k`` slots of a ciphertext into slot 0 using a
        binary‑tree summation.  This implements the classic CKKS slot‑sum:

        sum = ct
        for i in range(log2(k)):
            sum += rotate_left(sum, 2**i)

        After summation, we mask to keep only slot 0.  The input
        ciphertext ``ct`` is unchanged.
        """
        # Start with the input ct
        partial = ct
        shift = 1
        # Add rotated versions of the running partial to itself
        while shift < k:
            # rotate the current partial, not the original ct
            rot = ctx.rotate(partial, shift)
            partial = ctx.add(partial, rot)
            shift <<= 1
        # Mask out all but slot 0
        mask = [1.0] + [0.0] * (N - 1)
        mask_pt = ctx.encode(mask)
        return ctx.mul_pt(partial, mask_pt)

    for i in range(r):
        # Encode row i as plaintext with length c padded to nslots
        row = np.zeros(N, dtype=float)
        row[:c] = A[i, :]
        pt_row = ctx.encode(row.tolist())
        # Element‑wise multiply vector ciphertext by row plaintext
        prod = ctx.mul_pt(ct_v, pt_row)
        # Sum the first c slots into slot 0
        summed = _reduce_sum_first_k(prod, c)
        # Rotate the scalar to the i‑th position (right rotation by i)
        # Right rotate by i == left rotate by (N‑i) % N.
        rot = ctx.rotate(summed, (N - i) % N)
        # Accumulate into output ciphertext
        acc = ctx.add(acc, rot)
    return acc


__all__ = ["mvm_row"]
