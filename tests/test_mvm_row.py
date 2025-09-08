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

from rhombus_py import HEContext, mvm_row_major, OpCounter


def _run_case(m: int, n: int) -> None:
    # Deterministic pseudo‑random data
    rng = np.random.default_rng(seed=42)
    A = rng.standard_normal((m, n))
    v = rng.standard_normal(n)
    ctx = HEContext(preset="fast")
    ct = mvm_row_major(ctx, A, v)
    res = ctx.decrypt(ct, length=m)
    # Compare against NumPy oracle
    oracle = A.dot(v)
    assert np.allclose(res[:m], oracle, atol=1e-6)
    # Check that operation counts remain zero when an OpCounter is used
    counter = OpCounter()
    ctx2 = HEContext(preset="fast", op_counter=counter)
    ct2 = mvm_row_major(ctx2, A, v)
    _ = ctx2.decrypt(ct2, length=m)
    assert counter.rotations == 0
    assert counter.mul_pt == 0
    assert counter.mul_ct == 0
    assert counter.add == 0


def test_row_small():
    _run_case(3, 2)


def test_row_medium():
    _run_case(6, 4)


def test_row_square():
    _run_case(8, 8)