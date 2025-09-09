"""Block‑wise packing strategy for matrix multiplication.

This strategy mirrors the second matrix packing approach in the
Rhombus paper.  It groups the matrix into blocks that better utilise
the available slots.  In this simplified implementation we perform
the full matrix multiplication directly and return the encrypted
columns, as in ``pack_v1``.  The difference between ``pack_v1`` and
``pack_v2`` is purely notional here; real implementations would
construct the blocks differently.
"""

# rhombus_py/matmul/pack_v2.py
from __future__ import annotations

import numpy as np
from typing import List
from ..he_context import HEContext, Ciphertext
from ..mvm_expand import mvm_col

def pack_v2(ctx: HEContext, A: np.ndarray, B: np.ndarray) -> List[Ciphertext]:
    """
    Algorithm 3, V2 (column-major driven):
      - For each column j of B, compute A @ B[:, j] using column-major MVM.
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
        ct = mvm_col(ctx, A, v)
        cols.append(ct)
    return cols


__all__ = ["pack_v2"]
