"""
End‑to‑end tests for matrix–vector multiplication.

This module combines the row‑major and column‑major matrix–vector
routines in realistic scenarios.  Random matrices and vectors are
generated and both implementations are exercised.  The decoded
ciphertext is compared against a plaintext oracle to ensure
correctness to within a tight tolerance.  Tests run with the fast
parameter preset to keep execution time reasonable.
"""

import numpy as np

from rhombus_py import HEContext, mvm_row_major, mvm_column_major


def _run_case(m: int, n: int, preset: str = "fast") -> None:
    np.random.seed(0)
    A = np.random.randn(m, n)
    v = np.random.randn(n)
    ctx = HEContext(preset=preset)
    # Row‑major
    ct_row = mvm_row_major(ctx, A, v)
    res_row = ctx.decrypt(ct_row, length=m)
    # Column‑major
    ct_col = mvm_column_major(ctx, A, v)
    res_col = ctx.decrypt(ct_col, length=m)
    # Oracle
    oracle = A.dot(v)
    # Compute maximum absolute differences
    err_row = np.max(np.abs(np.array(res_row[:m]) - oracle))
    err_col = np.max(np.abs(np.array(res_col[:m]) - oracle))
    assert err_row < 1e-6, f"row‑major error {err_row} exceeds tolerance"
    assert err_col < 1e-6, f"column‑major error {err_col} exceeds tolerance"


def test_small_square():
    _run_case(4, 4)


def test_rectangular():
    _run_case(5, 3)


def test_medium():
    _run_case(8, 8)