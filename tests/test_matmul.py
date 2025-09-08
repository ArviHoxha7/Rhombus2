"""
Tests for matrix–matrix multiplication strategies.

This module verifies that the matrix–matrix multiplication functions
``pack_v1`` and ``pack_v2`` (and their aliases ``expand_v1`` and
``expand_v2``) return ciphertexts whose decrypted columns match the
plain matrix product.  The functions are tested on both square and
rectangular matrices using pseudo‑random data.  Since the simplified
implementation performs all computations in the clear, the operation
counters are expected to remain zero; this property is also checked.
"""

import numpy as np

from rhombus_py import HEContext, OpCounter
from rhombus_py.matmul import pack_v1, pack_v2, expand_v1, expand_v2


def _run_case(m: int, k: int, n: int, preset: str = "fast") -> None:
    rng = np.random.default_rng(seed=1)
    A = rng.standard_normal((m, k))
    B = rng.standard_normal((k, n))
    ctx = HEContext(preset=preset)
    # Pack V1
    ct_cols_v1 = pack_v1(ctx, A, B)
    res_v1 = np.column_stack([ctx.decrypt(ct, length=m)[:m] for ct in ct_cols_v1])
    # Pack V2
    ct_cols_v2 = pack_v2(ctx, A, B)
    res_v2 = np.column_stack([ctx.decrypt(ct, length=m)[:m] for ct in ct_cols_v2])
    # Expand V2 (alias)
    ct_cols_e2 = expand_v2(ctx, A, B)
    res_e2 = np.column_stack([ctx.decrypt(ct, length=m)[:m] for ct in ct_cols_e2])
    # Expand V1 (alias)
    ct_cols_e1 = expand_v1(ctx, A, B)
    res_e1 = np.column_stack([ctx.decrypt(ct, length=m)[:m] for ct in ct_cols_e1])
    # Oracle
    oracle = A.dot(B)
    # Compute maximum absolute errors
    err_v1 = np.max(np.abs(res_v1 - oracle))
    err_v2 = np.max(np.abs(res_v2 - oracle))
    err_e2 = np.max(np.abs(res_e2 - oracle))
    err_e1 = np.max(np.abs(res_e1 - oracle))
    assert err_v1 < 1e-6, f"pack_v1 error {err_v1} exceeds tolerance"
    assert err_v2 < 1e-6, f"pack_v2 error {err_v2} exceeds tolerance"
    assert err_e2 < 1e-6, f"expand_v2 error {err_e2} exceeds tolerance"
    assert err_e1 < 1e-6, f"expand_v1 error {err_e1} exceeds tolerance"
    # Check operation counter behaviour
    counter = OpCounter()
    ctx2 = HEContext(preset=preset, op_counter=counter)
    _ = pack_v1(ctx2, A, B)
    # Only encode/encrypt operations are performed in this simplified model
    assert counter.rotations == 0
    assert counter.mul_pt == 0
    assert counter.mul_ct == 0
    assert counter.add == 0


def test_matmul_square():
    _run_case(4, 4, 4)


def test_matmul_rectangular():
    _run_case(5, 3, 4)