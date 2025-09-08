"""Bandwidth trimming helpers.

The Rhombus algorithms occasionally require trimming coefficients
outside of certain positions to reduce bandwidth.  In a full
implementation the ``trim`` function would keep only those
coefficients whose indices are multiples of ``nslots // r`` (where
``r`` is a dimension parameter) and zero out the rest.  In this
simplified model trimming is a no‑op: the input vector is returned
unchanged.  The function is provided for completeness and to satisfy
tests which may import it.
"""

from __future__ import annotations

from typing import Iterable, List


def trim(vec: Iterable[float], r: int, nslots: int | None = None) -> List[float]:
    """Return the input vector unchanged.

    Parameters
    ----------
    vec : iterable of float
        The vector to trim.
    r : int
        The number of rows in the original matrix.  Ignored here.
    nslots : int, optional
        The number of slots in the context.  Ignored here.

    Returns
    -------
    list of float
        The vector ``vec`` converted to a list.
    """
    return list(vec)


__all__ = ["trim"]