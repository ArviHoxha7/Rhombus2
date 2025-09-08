"""Metrics and timing utilities.

This module defines classes and context managers for collecting timing
information and computing simple error metrics.  The benchmark harness
uses ``TimingRecord`` and ``timer`` to record the wall‑clock time spent
in various phases of the computation.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, Iterator, Optional, Tuple


@dataclass
class TimingRecord:
    """Container for named timing measurements.

    The ``durations`` dictionary stores the cumulative time spent in
    each phase.  The keys are arbitrary strings chosen by the caller.
    """

    durations: Dict[str, float] = field(default_factory=dict)

    def add(self, name: str, delta: float) -> None:
        """Add ``delta`` seconds to the named duration."""
        self.durations[name] = self.durations.get(name, 0.0) + delta


@contextmanager
def timer(timing: TimingRecord, name: str) -> Iterator[None]:
    """Context manager for timing a block of code.

    Parameters
    ----------
    timing : TimingRecord
        The record into which the elapsed time will be accumulated.
    name : str
        The name of the timing bucket.

    Example
    -------

    ```python
    timings = TimingRecord()
    with timer(timings, "setup"):
        do_setup()
    # ``timings.durations['setup']`` now contains the number of seconds
    # spent inside the block.
    ```
    """
    start = time.perf_counter()
    try:
        yield
    finally:
        end = time.perf_counter()
        timing.add(name, end - start)


def mse(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute the mean squared error between two sequences.

    Parameters
    ----------
    a, b : sequence of float
        Input sequences.  Must have the same length.

    Returns
    -------
    float
        The mean squared error.
    """
    if len(a) != len(b):
        raise ValueError("Sequences must have the same length for mse")
    err = 0.0
    for x, y in zip(a, b):
        diff = x - y
        err += diff * diff
    return err / len(a)


def mod_distance(a: Sequence[int], b: Sequence[int], t: int) -> int:
    """Compute the maximum modular distance between two sequences modulo ``t``.

    The distance between two integers ``x`` and ``y`` modulo ``t`` is
    ``min((x - y) % t, (y - x) % t)``.  This helper returns the
    maximum such distance over all positions.

    Parameters
    ----------
    a, b : sequence of int
        Input sequences.
    t : int
        Modulus.

    Returns
    -------
    int
        The maximum modular distance.
    """
    if len(a) != len(b):
        raise ValueError("Sequences must have the same length for mod_distance")
    maxd = 0
    for x, y in zip(a, b):
        d1 = (x - y) % t
        d2 = (y - x) % t
        maxd = max(maxd, min(d1, d2))
    return maxd


__all__ = ["TimingRecord", "timer", "mse", "mod_distance"]