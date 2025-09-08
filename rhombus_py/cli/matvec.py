"""Command line interface for matrix–vector multiplication.

This script allows users to invoke the row‑major or column‑major
matrix–vector multiplication routines provided by ``rhombus_py`` from
the command line.  It generates random input matrices and vectors of
the specified dimensions, runs the chosen algorithm and prints the
result along with basic timing information.

Usage
-----

Run a 16×32 matrix–vector product using the row‑major algorithm:

```bash
python -m rhombus_py.cli.matvec --rows 16 --cols 32 --preset fast --algo row
```

Run the same multiplication using the column‑major algorithm:

```bash
python -m rhombus_py.cli.matvec --rows 16 --cols 32 --preset balanced --algo col
```
"""

from __future__ import annotations

import argparse
import numpy as np

from ..he_context import HEContext
from ..mvm import mvm_row_major
from ..mvm_expand import mvm_column_major
from ..utils.metrics import TimingRecord, timer


def parse_args(args: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rhombus matrix–vector CLI")
    parser.add_argument("--rows", type=int, required=True, help="Number of rows in the matrix")
    parser.add_argument("--cols", type=int, required=True, help="Number of columns in the matrix")
    parser.add_argument("--preset", choices=["fast", "balanced", "precise"], default="balanced", help="Context preset")
    parser.add_argument("--algo", choices=["row", "col"], default="row", help="MVM algorithm variant")
    return parser.parse_args(args)


def main(argv: list[str] | None = None) -> None:
    ns = parse_args(argv or [])
    A = np.random.randn(ns.rows, ns.cols)
    v = np.random.randn(ns.cols)
    ctx = HEContext(preset=ns.preset)
    timings = TimingRecord()
    if ns.algo == "row":
        with timer(timings, "execute"):
            ct = mvm_row_major(ctx, A, v)
    else:
        with timer(timings, "execute"):
            ct = mvm_column_major(ctx, A, v)
    res = ctx.decrypt(ct, length=ns.rows)
    print(f"Result (first {min(5, len(res))} values):", res[: min(5, len(res))])
    print("Elapsed time (s):", timings.durations.get("execute", 0.0))


if __name__ == "__main__":
    main()
