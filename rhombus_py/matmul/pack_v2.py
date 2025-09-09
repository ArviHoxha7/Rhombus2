"""Block‑wise packing strategy for matrix multiplication (toy)."""
from __future__ import annotations
import numpy as np
from typing import List
from ..he_context import HEContext, Ciphertext
from ..mvm_expand import mvm_col

def pack_v2(ctx: HEContext, A: np.ndarray, B: np.ndarray, *, use_spp: bool = True) -> List[Ciphertext]:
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
        cols.append(mvm_col(ctx, A, B[:, j], use_spp=use_spp))
    return cols

__all__ = ["pack_v2"]
