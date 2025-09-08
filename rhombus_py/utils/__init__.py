"""Utility functions and classes for Rhombus.

This package exposes helper modules for CSV writing, timing and
operation counting.  See the individual modules for details.
"""

from .io import write_csv  # noqa: F401
from .metrics import TimingRecord, timer  # noqa: F401
from .ops import OpCounter  # noqa: F401
from .trim import trim  # noqa: F401

__all__ = ["write_csv", "TimingRecord", "timer", "OpCounter", "trim"]