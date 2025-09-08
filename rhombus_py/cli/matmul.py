"""Command line interface for matrix–matrix multiplication.

This script allows users to run one of the supported matrix–matrix
multiplication strategies from the command line.  It generates random
matrices of the specified shapes, invokes the chosen routine and
prints the first few entries of each resulting column along with
timing information.
"""

from __future__ import annotations

import argparse
import numpy as np

from ..he_context import HEContext
from ..matmul import pack_v1, pack_v2, expand_v1, expand_v2
from ..utils.metrics import TimingRecord, timer


def parse_args(args: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rhombus matrix–matrix CLI")
    parser.add_argument("--m", type=int, required=True, help="Number of rows of A and C")
    parser.add_argument("--k", type=int, required=True, help="Number of columns of A / rows of B")
    parser.add_argument("--n", type=int, required=True, help="Number of columns of B and C")
    parser.add_argument("--preset", choices=["fast", "balanced", "precise"], default="balanced", help="Context preset")
    parser.add_argument("--algo", choices=["pack_v1", "pack_v2", "expand_v1", "expand_v2"], default="pack_v1", help="Matrix multiplication algorithm")
    return parser.parse_args(args)


def main(argv: list[str] | None = None) -> None:
    ns = parse_args(argv or [])
    A = np.random.randn(ns.m, ns.k)
    B = np.random.randn(ns.k, ns.n)
    ctx = HEContext(preset=ns.preset)
    timings = TimingRecord()
    with timer(timings, "execute"):
        if ns.algo == "pack_v1":
            ct_cols = pack_v1(ctx, A, B)
        elif ns.algo == "pack_v2":
            ct_cols = pack_v2(ctx, A, B)
        elif ns.algo == "expand_v1":
            ct_cols = expand_v1(ctx, A, B)
        else:
            ct_cols = expand_v2(ctx, A, B)
    # Decrypt and display a small part of the result
    for idx, ct in enumerate(ct_cols[: min(3, len(ct_cols))]):
        col = ctx.decrypt(ct, length=ns.m)
        print(f"Column {idx} (first {min(5, ns.m)} values):", col[: min(5, ns.m)])
    print("Elapsed time (s):", timings.durations.get("execute", 0.0))


if __name__ == "__main__":
    main()
