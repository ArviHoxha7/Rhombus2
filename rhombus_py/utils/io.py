"""I/O utilities for Rhombus.

Currently this module exposes a single helper for writing CSV files
containing benchmark results.  Additional logging functionality may be
added in the future.
"""

from __future__ import annotations

import csv
from typing import Iterable, Sequence, Any


def write_csv(path: str, header: Sequence[str], rows: Iterable[Sequence[Any]]) -> None:
    """Write rows of data to a CSV file with a header.

    Parameters
    ----------
    path : str
        The file to write.
    header : sequence of str
        The header row.  Will be written as the first row of the CSV.
    rows : iterable of sequence
        The data rows.  Each row must have the same length as the header.

    The file is written using UTF‑8 encoding with newline='' to
    maintain cross‑platform consistency.
    """
    with open(path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for row in rows:
            writer.writerow(row)


__all__ = ["write_csv"]