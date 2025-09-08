"""Matrix–vector multiplication routines.

This module implements a simplified version of the Rhombus matrix–vector
multiplication routines.  Only the row‑major variant is provided
explicitly here.  The column‑major variant lives in
``mvm_expand.py``.  In the original paper these functions use input
packing, split‑point picking (SPP) and output packing to minimise the
number of homomorphic operations.  Our implementation computes the
dot products directly in the clear and then re‑encrypts the result.

The exposed function ``mvm_row_major`` takes a context, a dense
matrix and a vector, performs the matrix–vector product and returns a
single ciphertext encoding the result.  It optionally accepts a
``spp`` flag and a ``split_point`` parameter for compatibility with
the API, though these parameters are ignored in this simplified
version.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np

from .he_context import HEContext, Plaintext, Ciphertext


def mvm_row_major(
    ctx: HEContext,
    A: Sequence[Sequence[float]] | np.ndarray,
    v: Sequence[float] | np.ndarray,
    *,
    spp: bool = False,
    split_point: Optional[int] = None,
) -> Ciphertext:
    """Compute a matrix–vector product in row‑major fashion.

    Parameters
    ----------
    ctx : HEContext
        The homomorphic context used for encoding and encryption.
    A : array‑like of shape (r, c)
        The left‑hand matrix.  It will be converted to a NumPy array
        internally.
    v : array‑like of shape (c,)
        The right‑hand vector.
    spp : bool, optional
        Whether to apply split‑point picking.  Ignored in this
        simplified implementation but kept for API compatibility.
    split_point : int, optional
        The split point parameter controlling SPP.  Ignored here.

    Returns
    -------
    Ciphertext
        A ciphertext encoding the result of ``A @ v``.  The result
        vector is encoded into a plaintext of length ``r`` and then
        encrypted.  The ciphertext contains ``ctx.nslots`` coefficients
        although only the first ``r`` hold meaningful data.
    """
    # Convert inputs to NumPy arrays for convenience.
    A_arr = np.asarray(A, dtype=float)
    v_arr = np.asarray(v, dtype=float)
    # Compute the matrix–vector product in the clear.
    res = A_arr.dot(v_arr)
    # Encode the result.  Only the first len(res) entries are meaningful.
    pt = ctx.encode(res.tolist())
    # Encrypt and return the ciphertext.
    ct = ctx.encrypt(pt)
    # Annotate the ciphertext with the logical length to aid decoding.
    ct.length = len(res)
    return ct


__all__ = ["mvm_row_major"]