"""
Tests for the column‑major matrix–vector multiplication.

The ``mvm_column_major`` function mirrors the row‑major implementation
in this simplified package: it computes a plaintext matrix–vector
product and returns the encrypted result.  These tests exercise
several shapes and confirm that the results match those of the
row‑major variant.  Operation counters are also checked to remain
unchanged.
"""

import numpy as np

from rhombus_py import HEContext, mvm_column_major, mvm_row_major, OpCounter


def _run_case(m: int, n: int) -> None:
    rng = np.random.default_rng(seed=123)
    A = rng.standard_normal((m, n))
    v = rng.standard_normal(n)
    ctx = HEContext(preset="balanced")
    ct_col = mvm_column_major(ctx, A, v)
    res_col = ctx.decrypt(ct_col, length=m)
    # Reference using row‑major routine
    ct_row = mvm_row_major(ctx, A, v)
    res_row = ctx.decrypt(ct_row, length=m)
    assert np.allclose(res_col[:m], res_row[:m], atol=1e-6)
    # Check against direct oracle
    oracle = A.dot(v)
    assert np.allclose(res_col[:m], oracle, atol=1e-6)
    # Operation counter remains zero
    counter = OpCounter()
    ctx2 = HEContext(preset="balanced", op_counter=counter)
    _ = ctx2.decrypt(mvm_column_major(ctx2, A, v), length=m)
    assert counter.rotations == 0
    assert counter.mul_pt == 0
    assert counter.mul_ct == 0
    assert counter.add == 0


def test_col_tall():
    # Tall matrix (m > n)
    _run_case(6, 2)


def test_col_wide():
    # Wide matrix (m < n)
    _run_case(3, 5)


def test_col_square():
    _run_case(5, 5)