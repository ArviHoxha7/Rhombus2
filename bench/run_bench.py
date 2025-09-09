"""Benchmark driver for Rhombus toy homomorphic routines (with op counts)."""
from __future__ import annotations
import argparse
import csv
import time
import numpy as np
from rhombus_py.he_context import HEContext
from rhombus_py.utils.ops import OpCounter
from rhombus_py.mvm import mvm_row
from rhombus_py.mvm_expand import mvm_col
from rhombus_py.matmul.pack_v2 import pack_v2
from rhombus_py.matmul.expand_v1 import expand_v1
from rhombus_py.matmul.expand_v2 import expand_v2

def write_csv(path: str, header: list[str], rows: list[list]):
    """
    Write results to a CSV file, creating the parent directory if needed.
    Without ensuring the directory exists, writing to a nested path would
    raise FileNotFoundError.  This helper mirrors the behaviour in other
    scripts by always creating the directory.
    """
    import os
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

def main():
    parser = argparse.ArgumentParser(description="Benchmark Rhombus toy routines")
    sub = parser.add_subparsers(dest="mode", required=True)
    p_mvm = sub.add_parser("mvm", help="Matrix–vector multiply")
    p_mvm.add_argument("--rows", type=int, required=True)
    p_mvm.add_argument("--cols", type=int, required=True)
    p_mvm.add_argument("--preset", choices=["fast", "balanced", "precise"], default="balanced")
    spp = p_mvm.add_mutually_exclusive_group()
    spp.add_argument("--spp", dest="use_spp", action="store_true", help="Enable SPP (default)")
    spp.add_argument("--no-spp", dest="use_spp", action="store_false", help="Disable SPP")
    p_mvm.set_defaults(use_spp=True)
    p_mvm.add_argument("--algo", choices=["row", "col"], default="row")
    p_mvm.add_argument("--csv", required=True)
    p_mm = sub.add_parser("matmul", help="Matrix–matrix multiply")
    p_mm.add_argument("--m", type=int, required=True)
    p_mm.add_argument("--k", type=int, required=True)
    p_mm.add_argument("--n", type=int, required=True)
    p_mm.add_argument("--preset", choices=["fast", "balanced", "precise"], default="balanced")
    spp2 = p_mm.add_mutually_exclusive_group()
    spp2.add_argument("--spp", dest="use_spp", action="store_true", help="Enable SPP (default)")
    spp2.add_argument("--no-spp", dest="use_spp", action="store_false", help="Disable SPP")
    p_mm.set_defaults(use_spp=True)
    p_mm.add_argument("--variant", choices=["pack_v2", "expand_v1", "expand_v2"], default="pack_v2")
    p_mm.add_argument("--csv", required=True)
    ns = parser.parse_args()
    if ns.mode == "mvm":
        rng = np.random.default_rng(0)
        A = rng.standard_normal((ns.rows, ns.cols))
        v = rng.standard_normal(ns.cols)
        ops = OpCounter()
        ctx = HEContext(preset=ns.preset, op_counter=ops)
        t0 = time.time()
        if ns.algo == "row":
            ct = mvm_row(ctx, A, v, use_spp=ns.use_spp)
        else:
            ct = mvm_col(ctx, A, v, use_spp=ns.use_spp)
        exec_t = time.time() - t0
        header = ["mode", "algo", "rows", "cols", "rotations", "mul_pt", "mul_ct", "adds", "time_s"]
        rows = [["mvm", ns.algo, ns.rows, ns.cols, ops.rotations, ops.mul_pt, ops.mul_ct, ops.adds, exec_t]]
        write_csv(ns.csv, header, rows)
        return
    if ns.mode == "matmul":
        rng = np.random.default_rng(0)
        A = rng.standard_normal((ns.m, ns.k))
        B = rng.standard_normal((ns.k, ns.n))
        ops = OpCounter()
        ctx = HEContext(preset=ns.preset, op_counter=ops)
        t0 = time.time()
        if ns.variant == "pack_v2":
            cols = pack_v2(ctx, A, B, use_spp=ns.use_spp)
        elif ns.variant == "expand_v1":
            cols = expand_v1(ctx, A, B, use_spp=ns.use_spp)
        else:
            cols = expand_v2(ctx, A, B, use_spp=ns.use_spp)
        exec_t = time.time() - t0
        header = ["mode", "variant", "m", "k", "n", "rotations", "mul_pt", "mul_ct", "adds", "time_s"]
        rows = [["matmul", ns.variant, ns.m, ns.k, ns.n, ops.rotations, ops.mul_pt, ops.mul_ct, ops.adds, exec_t]]
        write_csv(ns.csv, header, rows)
        return


if __name__ == "__main__":
    main()
