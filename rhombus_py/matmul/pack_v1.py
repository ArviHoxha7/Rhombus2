"""Vertical/contiguous packing strategy for matrix multiplication.

In the Rhombus paper this strategy (Algorithm 3) packs each column of
the right‑hand matrix into a single ciphertext and performs a series
of homomorphic multiplications to produce the corresponding column of
the output.  Here we bypass the packing and instead compute each
column of ``A @ B`` directly.  The result of each column is encoded
and encrypted using the provided context.
"""

# rhombus_py/matmul/pack_v1.py
from __future__ import annotations

import numpy as np
from typing import List
from ..he_context import HEContext, Ciphertext
from ..mvm import mvm_row

def pack_v1(ctx: HEContext, A: np.ndarray, B: np.ndarray) -> List[Ciphertext]:
    """
    Algorithm 3, V1 (row-major driven):
      - For each column j of B, compute A @ B[:, j] using row-major MVM.
      - Return a list of ciphertexts, each decryptable with length=m (rows of A).
    """
    if not isinstance(A, np.ndarray):
        A = np.asarray(A, dtype=float)
    if not isinstance(B, np.ndarray):
        B = np.asarray(B, dtype=float)

    m, kA = A.shape
    kB, n = B.shape
    if kA != kB:
        raise ValueError(f"Inner dimensions mismatch: A is {A.shape}, B is {B.shape}")

    cols: List[Ciphertext] = []
    for j in range(n):
        v = B[:, j]
        ct = mvm_row(ctx, A, v, use_spp=True)
        cols.append(ct)
    return cols


__all__ = ["pack_v1"]
