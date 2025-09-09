"""Top‑level package for simplified Rhombus algorithms.

Importing this package makes the key classes and functions available
directly from the ``rhombus_py`` namespace.  For example::

    from rhombus_py import HEContext, mvm_row_major, pack_v1

The package also exposes utility helpers such as ``OpCounter`` and
``TimingRecord``.  See the submodules for detailed documentation.
"""

# rhombus_py/__init__.py

from .he_context import HEContext, Plaintext, Ciphertext  # noqa: F401
from .pack import reduce_sum_rotations, pack_rlwes        # noqa: F401

# Row-major (Alg. 2)
from .mvm import mvm_row, mvm_row as mvm_row_major        # noqa: F401

# Column-major (Alg. 4) — export both names for convenience
from .mvm_expand import mvm_col, mvm_col as mvm_column_major  # noqa: F401

# Matrix–matrix strategies (Alg. 3)
from .matmul import pack_v1, pack_v2, expand_v1, expand_v2  # noqa: F401

from .utils.ops import OpCounter                           # noqa: F401
from .utils.metrics import TimingRecord, timer             # noqa: F401

__all__ = [
    "HEContext",
    "Plaintext",
    "Ciphertext",
    "reduce_sum_rotations",
    "pack_rlwes",
    "mvm_row",
    "mvm_row_major",
    "mvm_col",
    "mvm_column_major",
    "pack_v1",
    "pack_v2",
    "expand_v1",
    "expand_v2",
    "OpCounter",
    "TimingRecord",
    "timer",
]

