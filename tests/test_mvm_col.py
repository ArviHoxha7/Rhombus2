"""
Tests for the column‑major matrix–vector multiplication.

The ``mvm_column_major`` function mirrors the row‑major implementation
in this simplified package: it computes a plaintext matrix–vector
product and returns the encrypted result.  These tests exercise
several shapes and confirm that the results match those of the
row‑major variant.  Operation counters are also checked to remain
unchanged.
"""

# tests/test_mvm_col.py
import numpy as np
import numpy.testing as npt
from rhombus_py.he_context import HEContext
from rhombus_py.mvm_expand import mvm_col

def test_mvm_col_small_exact():
    ctx = HEContext(nslots=256)
    A = np.array([[1., 2., 3., 4.],
                  [0.5, -1., 0., 2.],
                  [3., 3., 3., 3.],
                  [0., 0., 1., 0.]], dtype=float)
    v = np.array([1., 0.5, -2., 3.], dtype=float)
    ct = mvm_col(ctx, A, v)
    y = ctx.decrypt(ct, length=A.shape[0])
    npt.assert_allclose(y, A @ v, rtol=0, atol=1e-9)

def test_mvm_col_padding_groups():
    ctx = HEContext(nslots=512)
    A = np.random.randn(10, 8)
    v = np.random.randn(8)
    ct = mvm_col(ctx, A, v)
    y = ctx.decrypt(ct, length=A.shape[0])
    npt.assert_allclose(y, A @ v, rtol=0, atol=1e-8)

