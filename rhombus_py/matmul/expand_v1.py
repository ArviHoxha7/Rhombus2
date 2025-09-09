# rhombus_py/matmul/expand_v1.py
from __future__ import annotations
import numpy as np
from typing import List
from ..he_context import HEContext, Ciphertext
from ..mvm_expand import mvm_col

def expand_v1(ctx: HEContext, A: np.ndarray, B: np.ndarray, *, use_spp: bool = True) -> List[Ciphertext]:
    if not isinstance(A, np.ndarray):
        A = np.asarray(A, dtype=float)
    if not isinstance(B, np.ndarray):
        B = np.asarray(B, dtype=float)
    m, kA = A.shape
    kB, n = B.shape
    if kA != kB:
        raise ValueError(f"Inner dimensions mismatch: A is {A.shape}, B is {B.shape}")
    outputs: List[Ciphertext] = []
    for j in range(n):
        v = B[:, j]
        outputs.append(mvm_col(ctx, A, v, use_spp=use_spp))
    return outputs

__all__ = ["expand_v1"]
