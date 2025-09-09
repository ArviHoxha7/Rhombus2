"""Split‑Point Picking (SPP) helpers.

In the Rhombus protocol the SPP technique reduces the number of
rotations required when packing the results of multiple homomorphic
multiplications.  The core idea is to choose a split point ``u``
such that only rotations on the common ciphertext are required.  This
module exposes minimal stubs so that callers can import ``plan_spp``
without error.  A real implementation would compute the rotation
indices based on the matrix dimensions and the available slots.
"""

from __future__ import annotations

from dataclasses import dataclass

@dataclass
class SPPPlan:
    ell: int    # tree depth where m = 2**ell
    split: int  # split level (0..ell); near ell//2

def plan_spp(m: int) -> SPPPlan:
    # m must be a power of two
    if m <= 0 or (m & (m - 1)) != 0:
        raise ValueError("SPP requires m to be a power of two")
    ell = m.bit_length() - 1
    split = ell // 2
    return SPPPlan(ell=ell, split=split)

def rotate_cache(ctx, ct, offsets: set[int]) -> dict[int, any]:
    """Precompute and cache ctx.rotate(ct, off) for given offsets."""
    cache = {}
    n = ctx.nslots
    for off in offsets:
        cache[off] = ctx.rotate(ct, off % n)
    return cache


__all__ = ["plan_spp"]
