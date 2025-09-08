"""
Benchmark driver for Rhombus homomorphic linear algebra routines.

This script provides a simple harness for timing the matrix–vector and
matrix–matrix routines implemented in this package.  It records the wall
clock times for key phases of the computation and writes the results to a
CSV file.  For a more comprehensive benchmarking environment you can
extend this script or integrate it with external profiling tools.

Example
-------

Run a single MVM benchmark with a 32×64 matrix and the row‑major
algorithm:

```
python bench/run_bench.py mvm --rows 32 --cols 64 --preset fast --csv mvm.csv
```

Run a single MatMul benchmark with dimensions 16×32 × 32×16 using the
pack_v1 algorithm:

```
python bench/run_bench.py matmul --m 16 --k 32 --n 16 --algo pack_v1 --preset fast --csv mm.csv
```

Multiple repetitions can be requested via ``--reps``.
"""

from __future__ import annotations

import argparse
import sys
import numpy as np

from rhombus_py.he_context import HEContext
from rhombus_py.mvm import mvm_row_major
from rhombus_py.matmul import pack_v1, pack_v2, expand_v2, expand_v1
from rhombus_py.utils.metrics import TimingRecord, timer
from rhombus_py.pack import reduce_sum_rotations
from rhombus_py.utils.io import write_csv


def parse_args(args: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Rhombus homomorphic routines")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    # MVM benchmark
    mvm_parser = subparsers.add_parser("mvm", help="Benchmark matrix–vector multiplication")
    mvm_parser.add_argument("--rows", type=int, required=True)
    mvm_parser.add_argument("--cols", type=int, required=True)
    mvm_parser.add_argument("--preset", choices=["fast", "balanced", "precise"], default="balanced")
    mvm_parser.add_argument("--reps", type=int, default=1, help="Number of repetitions")
    mvm_parser.add_argument("--csv", type=str, required=True, help="Output CSV file path")

    # MatMul benchmark
    mm_parser = subparsers.add_parser("matmul", help="Benchmark matrix–matrix multiplication")
    mm_parser.add_argument("--m", type=int, required=True)
    mm_parser.add_argument("--k", type=int, required=True)
    mm_parser.add_argument("--n", type=int, required=True)
    mm_parser.add_argument("--algo", choices=["pack_v1", "pack_v2", "expand_v2", "expand_v1"], default="pack_v1")
    mm_parser.add_argument("--preset", choices=["fast", "balanced", "precise"], default="balanced")
    mm_parser.add_argument("--reps", type=int, default=1)
    mm_parser.add_argument("--csv", type=str, required=True)

    return parser.parse_args(args)


def run_mvm_bench(rows: int, cols: int, preset: str, reps: int) -> list:
    results = []
    for _ in range(reps):
        A = np.random.randn(rows, cols)
        v = np.random.randn(cols)
        timings = TimingRecord()
        ctx = None
        with timer(timings, "setup"):
            ctx = HEContext(preset=preset)
        with timer(timings, "encode_encrypt"):
            v_ct = ctx.encrypt(ctx.encode(v.tolist()))
        with timer(timings, "execute"):
            ct_res = mvm_row_major(ctx, A, v)
        with timer(timings, "decrypt"):
            _ = ctx.decrypt(ct_res, length=rows)
        # Compute approximate operation counts
        nslots = ctx.nslots
        # Number of shifts used in reduce_sum
        shifts = reduce_sum_rotations(nslots)
        rot_count = rows * len(shifts)
        # Each row performs two multiplications (row*vec and mask)
        mult_count = rows * 2
        results.append({
            "rows": rows,
            "cols": cols,
            "mults": mult_count,
            "rots": rot_count,
            "ciphertexts": 1 + rows,  # input + one result per row before masking (approx)
            "setup": timings.durations.get("setup", 0.0),
            "encode_encrypt": timings.durations.get("encode_encrypt", 0.0),
            "execute": timings.durations.get("execute", 0.0),
            "decrypt": timings.durations.get("decrypt", 0.0),
        })
    return results


def run_matmul_bench(m: int, k: int, n: int, algo: str, preset: str, reps: int) -> list:
    results = []
    for _ in range(reps):
        A = np.random.randn(m, k)
        B = np.random.randn(k, n)
        timings = TimingRecord()
        with timer(timings, "setup"):
            ctx = HEContext(preset=preset)
        with timer(timings, "execute"):
            if algo == "pack_v1":
                ct_cols = pack_v1(ctx, A, B)
            elif algo == "pack_v2":
                ct_cols = pack_v2(ctx, A, B)
            elif algo == "expand_v1":
                ct_cols = expand_v1(ctx, A, B)
            else:
                ct_cols = expand_v2(ctx, A, B)
        with timer(timings, "decrypt"):
            for ct in ct_cols:
                _ = ctx.decrypt(ct, length=m)
        # Approximate operation counts
        nslots = ctx.nslots
        shifts = reduce_sum_rotations(nslots)
        # Per column: mult_count = m * 2 (row*vec + mask) and rot_count = m * len(shifts)
        mult_count = n * m * 2
        rot_count = n * m * len(shifts)
        results.append({
            "m": m,
            "k": k,
            "n": n,
            "algo": algo,
            "mults": mult_count,
            "rots": rot_count,
            "ciphertexts": n * (1 + m),
            "setup": timings.durations.get("setup", 0.0),
            "execute": timings.durations.get("execute", 0.0),
            "decrypt": timings.durations.get("decrypt", 0.0),
        })
    return results


def main(argv: list[str] | None = None) -> None:
    ns = parse_args(argv or sys.argv[1:])
    if ns.mode == "mvm":
        results = run_mvm_bench(ns.rows, ns.cols, ns.preset, ns.reps)
        header = ["rows", "cols", "mults", "rots", "ciphertexts", "setup", "encode_encrypt", "execute", "decrypt"]
        rows_data = [
            [
                r["rows"],
                r["cols"],
                r["mults"],
                r["rots"],
                r["ciphertexts"],
                r["setup"],
                r["encode_encrypt"],
                r["execute"],
                r["decrypt"],
            ]
            for r in results
        ]
        write_csv(ns.csv, header, rows_data)
    else:
        results = run_matmul_bench(ns.m, ns.k, ns.n, ns.algo, ns.preset, ns.reps)
        header = ["m", "k", "n", "algo", "mults", "rots", "ciphertexts", "setup", "execute", "decrypt"]
        rows_data = [
            [
                r["m"],
                r["k"],
                r["n"],
                r["algo"],
                r["mults"],
                r["rots"],
                r["ciphertexts"],
                r["setup"],
                r["execute"],
                r["decrypt"],
            ]
            for r in results
        ]
        write_csv(ns.csv, header, rows_data)


if __name__ == "__main__":
    main()