"""
Tests for the PackRLWEs routine.

This test module exercises the ``pack_rlwes`` function implemented in
``rhombus_py.pack``.  The packing routine is responsible for
interleaving the leading coefficients of a list of ciphertexts into
a single ciphertext.  The mapping is described in Algorithm 1 of
the Rhombus paper.  Here we validate that the function correctly
implements the mapping for small toy instances where the result can
be computed by hand.
"""

from rhombus_py import HEContext, pack_rlwes
import numpy as np

def _manual_pack(inputs, h, nslots):
    m = len(inputs)
    # guard (same as production): require m * 2**h <= nslots and m power of two
    assert m & (m - 1) == 0, "m must be a power of two"
    assert (m << h) <= nslots, "not enough slots"

    ell = m.bit_length() - 1      # FIXED
    scale = m
    out = [0.0] * nslots
    step_k = nslots // (1 << h)
    step_j = nslots // (1 << (h + ell))
    for j, data in enumerate(inputs):
        for k in range(1 << h):
            src_idx = step_k * k
            dst_idx = step_k * k + step_j * j
            out[dst_idx] = scale * data[src_idx]
    return out

def test_pack_small():
    ctx = HEContext(nslots=8)
    pt1 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    pt2 = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    ct1 = ctx.encrypt(ctx.encode(pt1))
    ct2 = ctx.encrypt(ctx.encode(pt2))
    h = 2
    packed = pack_rlwes(ctx, [ct1, ct2], h)
    expected = _manual_pack([pt1, pt2], h, ctx.nslots)
    assert np.allclose(packed.data, expected, atol=1e-9)   # FIXED

def test_pack_medium():
    ctx = HEContext(nslots=16)
    pts = [
        [float(i) for i in range(16)],
        [float(i + 1) for i in range(16)],
        [float(i + 2) for i in range(16)],
        [float(i + 3) for i in range(16)],
    ]
    cts = [ctx.encrypt(ctx.encode(pt)) for pt in pts]
    h = 1
    packed = pack_rlwes(ctx, cts, h)
    expected = _manual_pack(pts, h, ctx.nslots)
    assert np.allclose(packed.data, expected, atol=1e-9)   # FIXED

