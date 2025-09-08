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


def _manual_pack(inputs, h, nslots):
    """Reference implementation of the PackRLWEs mapping.

    Given a list of plaintext vectors ``inputs`` of length ``m`` and
    parameter ``h`` the function returns a new list of length
    ``nslots`` whose elements are positioned according to the formula
    presented in the paper.  The scale factor ``m`` (equal to
    ``2**ell``) multiplies each copied coefficient.
    """
    m = len(inputs)
    # m must be a power of two
    ell = (m - 1).bit_length() - 1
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
    """Pack two ciphertexts with N=8 slots and h=2."""
    # Use an explicit slot count to keep the example small.
    ctx = HEContext(nslots=8)
    # Define two plaintext lists of length 8
    pt1 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    pt2 = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    ct1 = ctx.encrypt(ctx.encode(pt1))
    ct2 = ctx.encrypt(ctx.encode(pt2))
    h = 2
    packed = pack_rlwes(ctx, [ct1, ct2], h)
    # Compute expected result with manual reference
    expected = _manual_pack([pt1, pt2], h, ctx.nslots)
    assert packed.data == expected


def test_pack_medium():
    """Pack four ciphertexts with N=16 slots and h=1."""
    ctx = HEContext(nslots=16)
    # Four plaintexts with simple patterns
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
    assert packed.data == expected