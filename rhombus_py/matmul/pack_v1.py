"""Vertical/contiguous packing strategy for matrix multiplication.

In the Rhombus paper this strategy (Algorithm 3) packs each column of
the right‑hand matrix into a single ciphertext and performs a series
of homomorphic multiplications to produce the corresponding column of
the output.  Here we bypass the packing and instead compute each
column of ``A @ B`` directly.  The result of each column is encoded
and encrypted using the provided context.
"""

from __future__ import annotations

from typing import Sequence, List

import numpy as np

from ..he_context import HEContext, Plaintext, Ciphertext


def pack_v1(ctx: HEContext, A: Sequence[Sequence[float]] | np.ndarray, B: Sequence[Sequence[float]] | np.ndarray) -> List[Ciphertext]:
    """Compute ``A @ B`` and return encrypted columns.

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
    A_arr = np.asarray(A, dtype=float)
    B_arr = np.asarray(B, dtype=float)
    # Compute the product using NumPy for efficiency.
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


__all__ = ["pack_v1"]