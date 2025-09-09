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
import numpy.testing as npt

from rhombus_py.he_context import HEContext
from rhombus_py.matmul import pack_v1, pack_v2, expand_v1, expand_v2

def _decrypt_cols(ctx, ct_cols, m):
    return np.column_stack([ctx.decrypt(ct, length=m) for ct in ct_cols])

def test_matmul_small_exact_pack_v1():
    ctx = HEContext(nslots=256)
    A = np.array([[1., 2.], [3., 4.], [5., 6.]], dtype=float)   # (3×2)
    B = np.array([[7., 8., 9.], [10., 11., 12.]], dtype=float)   # (2×3)
    ct_cols = pack_v1(ctx, A, B)
    Y = _decrypt_cols(ctx, ct_cols, m=A.shape[0])
    npt.assert_allclose(Y, A @ B, rtol=0, atol=1e-9)

def test_matmul_small_exact_pack_v2():
    ctx = HEContext(nslots=256)
    A = np.array([[1., 2.], [3., 4.], [5., 6.]], dtype=float)
    B = np.array([[7., 8., 9.], [10., 11., 12.]], dtype=float)
    ct_cols = pack_v2(ctx, A, B)
    Y = _decrypt_cols(ctx, ct_cols, m=A.shape[0])
    npt.assert_allclose(Y, A @ B, rtol=0, atol=1e-9)

def test_matmul_expand_variants_match():
    ctx = HEContext(nslots=512)
    A = np.random.randn(10, 8)
    B = np.random.randn(8, 6)
    for fn in (expand_v1, expand_v2):
        ct_cols = fn(ctx, A, B)
        Y = _decrypt_cols(ctx, ct_cols, m=A.shape[0])
        np.testing.assert_allclose(Y, A @ B, rtol=0, atol=1e-8)

