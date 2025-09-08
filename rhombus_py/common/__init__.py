"""Common utilities for Rhombus.

This package holds auxiliary helpers such as split‑point picking (SPP)
and hoisting.  In this simplified implementation the modules are
provided as stubs so that unit tests expecting their presence can
import them without error.  Real implementations should fill these
modules with algorithms for selecting rotation points and caching
keyswitch components.
"""

from . import spp  # noqa: F401
from . import hoist  # noqa: F401

__all__ = ["spp", "hoist"]