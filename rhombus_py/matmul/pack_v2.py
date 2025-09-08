"""Block‑wise packing strategy for matrix multiplication.

This strategy mirrors the second matrix packing approach in the
Rhombus paper.  It groups the matrix into blocks that better utilise
the available slots.  In this simplified implementation we perform
the full matrix multiplication directly and return the encrypted
columns, as in ``pack_v1``.  The difference between ``pack_v1`` and
``pack_v2`` is purely notional here; real implementations would
construct the blocks differently.
"""

from __future__ import annotations

from typing import Sequence, List

import numpy as np

from ..he_context import HEContext, Plaintext, Ciphertext


def pack_v2(ctx: HEContext, A: Sequence[Sequence[float]] | np.ndarray, B: Sequence[Sequence[float]] | np.ndarray) -> List[Ciphertext]:
    """Compute ``A @ B`` and return encrypted columns (block‑wise strategy).

    Parameters
    ----------
    ctx : HEContext
        The homomorphic context.
    A : array‑like of shape (m, k)
        The left‑hand matrix.
    B : array‑like of shape (k, n)
        The right‑hand matrix.

    Returns
    -------
    list of Ciphertext
        A list of ``n`` ciphertexts, each encoding one column of the
        matrix product.  Each ciphertext contains ``ctx.nslots``
        coefficients; only the first ``m`` are meaningful.
    """
    # For this simplified implementation the result is the same as in
    # pack_v1: compute the full product and return encrypted columns.
    A_arr = np.asarray(A, dtype=float)
    B_arr = np.asarray(B, dtype=float)
    C_arr = A_arr.dot(B_arr)
    m, n = C_arr.shape
    result: List[Ciphertext] = []
    for j in range(n):
        col = C_arr[:, j]
        pt = ctx.encode(col.tolist())
        ct = ctx.encrypt(pt)
        ct.length = m
        result.append(ct)
    return result


__all__ = ["pack_v2"]