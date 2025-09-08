# Rhombus Py Project

This repository provides a lightweight, educational implementation of the
algorithms described in the Rhombus paper for homomorphic matrix–vector and
matrix–matrix multiplication.  The goal of the project is to expose the high
level ideas behind the input/output packing, split‑point picking (SPP) and
matrix encoding techniques without the heavy dependence on a full
homomorphic encryption library.  Instead of relying on a real FHE stack,
the code in this project represents ciphertexts as plain Python data
structures and focuses on producing the correct plaintext result and
recording an approximate count of cryptographic operations.  This allows
the algorithms to be run quickly on commodity hardware for testing and
benchmarking purposes.

The overall layout of the project mirrors the descriptions in the paper:

```
rhombus_py_project/
├── README.md             # This file
├── ALGO_NOTES.md         # Detailed notes on the encoding and algorithm sketches
├── pyproject.toml        # Optional package metadata (not used for now)
├── bench/
│   └── run_bench.py      # Benchmark harness for matrix–vector and matrix–matrix
├── rhombus_py/
│   ├── he_context.py     # High‑level context for encoding, (pseudo)‑encryption and operations
│   ├── pack.py           # Reduce‑sum helpers and packing routines
│   ├── mvm.py            # Row‑major matrix–vector multiplication
│   ├── mvm_expand.py     # Column‑major matrix–vector multiplication
│   ├── matmul/
│   │   ├── __init__.py
│   │   ├── pack_v1.py    # Matrix–matrix multiplication strategy V1
│   │   └── pack_v2.py    # Matrix–matrix multiplication strategy V2
│   ├── common/
│   │   ├── spp.py        # Split‑point picking helpers (stubbed)
│   │   └── hoist.py      # Hoisting utilities (stubbed)
│   ├── shares.py         # Stubs for additive/homomorphic share conversion
│   └── utils/
│       ├── io.py         # CSV writing and basic logging
│       ├── metrics.py    # Timing utilities and error metrics
│       ├── ops.py        # Operation counter for tracking primitive calls
│       └── trim.py       # Bandwidth trimming (no‑op in this simplified model)
└── tests/                # Not included in this repository but expected by the harness
```

## Running Benchmarks

The `bench/run_bench.py` script provides a simple interface for timing the
matrix–vector and matrix–matrix routines.  It generates random inputs,
runs the selected algorithm and writes basic timing and operation count
statistics to a CSV file.  For example, to benchmark a 32×64 matrix–vector
product in the row‑major formulation you can run:

```bash
python bench/run_bench.py mvm --rows 32 --cols 64 --preset fast --csv mvm.csv
```

To benchmark a 16×32 by 32×16 matrix multiplication using the first
packing strategy:

```bash
python bench/run_bench.py matmul --m 16 --k 32 --n 16 --algo pack_v1 --preset fast --csv mm.csv
```

These benchmarks make no claims about cryptographic security – they are
intended solely for comparing the relative cost of different packing and
splitting strategies in a controlled environment.

## Limitations

The implementation in this repository is deliberately simple.  It does not
perform any real encryption and should **not** be used to protect
sensitive data.  Instead, ciphertexts are represented as Python lists
whose contents are manipulated in a way that mirrors the homomorphic
operations described in the Rhombus paper.  While the reduction and
packing patterns follow the structure of the algorithms, they do so at the
level of plain arrays and do not rely on number theoretic transforms or
true RLWE semantics.
