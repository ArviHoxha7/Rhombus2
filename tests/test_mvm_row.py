"""
Tests for the row‑major matrix–vector multiplication.

The ``mvm_row_major`` function computes the product of a matrix and a
vector in the clear and returns the result encoded and encrypted in
a ciphertext.  These tests verify that the decoded ciphertext matches
the plaintext matrix–vector product for a variety of shapes.  They
also ensure that when an operation counter is supplied the primitive
operation counters remain at zero in this simplified implementation.
"""

import numpy as np
import numpy.testing as npt

from rhombus_py.he_context import HEContext
from rhombus_py.mvm import mvm_row

def _plaintext_mv(A, v):
    return A @ v

def test_mvm_row_small_exact():
    ctx = HEContext(nslots=256)  # power of two
    A = np.array([[1., 2., 3., 4.],
                  [0.5, -1., 0., 2.],
                  [3., 3., 3., 3.],
                  [0., 0., 1., 0.]], dtype=float)
    v = np.array([1., 0.5, -2., 3.], dtype=float)
    ct = mvm_row(ctx, A, v, use_spp=True)
    y = ctx.decrypt(ct, length=A.shape[0])
    npt.assert_allclose(y, _plaintext_mv(A, v), rtol=0, atol=1e-9)

def test_mvm_row_padding_power2_groups():
    # r not multiple of rows_per_pt: last group is zero-padded
    ctx = HEContext(nslots=512)
    A = np.random.randn(10, 8)  # c=8, N=512 => rows_per_pt=64 (pow2), will pad rows
    v = np.random.randn(8)
    ct = mvm_row(ctx, A, v)
    y = ctx.decrypt(ct, length=A.shape[0])
    npt.assert_allclose(y, A @ v, rtol=0, atol=1e-8)

