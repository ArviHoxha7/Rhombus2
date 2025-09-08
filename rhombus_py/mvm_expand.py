"""Column‑major matrix–vector multiplication.

This module provides a simplified column‑major variant of the
matrix–vector multiplication described in the Rhombus paper.  In the
full scheme this variant packs the columns of the matrix and applies
split‑point picking differently to the row‑major version.  The code
below computes the product directly on plaintext data and then
re‑encrypts it.  The function signature mirrors that of
``mvm_row_major`` for API compatibility.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .he_context import HEContext, Plaintext, Ciphertext


def mvm_column_major(
    ctx: HEContext,
    A: Sequence[Sequence[float]] | np.ndarray,
    v: Sequence[float] | np.ndarray,
    *,
    spp: bool = False,
    split_point: Optional[int] = None,
) -> Ciphertext:
    """Compute a matrix–vector product in column‑major fashion.

    The semantics are identical to ``mvm_row_major`` in this simplified
    implementation: the product ``A @ v`` is computed in the clear and
    returned as an encrypted ciphertext.  The optional ``spp`` and
    ``split_point`` parameters are accepted for API compatibility but
    ignored.

    Parameters
    ----------
    ctx : HEContext
        The homomorphic context.
    A : array‑like of shape (r, c)
        The matrix.
    v : array‑like of shape (c,)
        The vector.
    spp : bool, optional
        Whether to apply split‑point picking.  Ignored here.
    split_point : int, optional
        The split point.  Ignored here.

    Returns
    -------
    Ciphertext
        A ciphertext encoding ``A @ v``.
    """
    A_arr = np.asarray(A, dtype=float)
    v_arr = np.asarray(v, dtype=float)
    res = A_arr.dot(v_arr)
    pt = ctx.encode(res.tolist())
    ct = ctx.encrypt(pt)
    ct.length = len(res)
    return ct


__all__ = ["mvm_column_major"]