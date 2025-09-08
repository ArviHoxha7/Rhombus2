"""Top‑level package for simplified Rhombus algorithms.

Importing this package makes the key classes and functions available
directly from the ``rhombus_py`` namespace.  For example::

    from rhombus_py import HEContext, mvm_row_major, pack_v1

The package also exposes utility helpers such as ``OpCounter`` and
``TimingRecord``.  See the submodules for detailed documentation.
"""

from .he_context import HEContext, Plaintext, Ciphertext  # noqa: F401
from .mvm import mvm_row_major  # noqa: F401
from .mvm_expand import mvm_column_major  # noqa: F401
from .pack import reduce_sum_rotations, pack_rlwes  # noqa: F401
from .matmul import pack_v1, pack_v2, expand_v1, expand_v2  # noqa: F401
from .utils.ops import OpCounter  # noqa: F401
from .utils.metrics import TimingRecord, timer  # noqa: F401

__all__ = [
    "HEContext",
    "Plaintext",
    "Ciphertext",
    "mvm_row_major",
    "mvm_column_major",
    "reduce_sum_rotations",
    "pack_rlwes",
    "pack_v1",
    "pack_v2",
    "expand_v1",
    "expand_v2",
    "OpCounter",
    "TimingRecord",
    "timer",
]