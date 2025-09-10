# RhombusPy: Fast Homomorphic Matrix–Vector and Matrix–Matrix Multiplication

RhombusPy is a Python library that implements the **Rhombus** protocol for efficient matrix–vector (MVM) and matrix–matrix (matmul) operations using fully homomorphic encryption (FHE).  The protocol uses RLWE‑based FHE with **coefficient encoding**, so that vectors and matrices are packed into the coefficients of plaintext polynomials.  Homomorphic operations are limited to element‑wise plaintext–ciphertext multiplication and automorphisms (cyclic rotations); automorphisms introduce additive noise and are more expensive than additions【24297980198819†L620-L637】.

## Motivation

When computing an encrypted product `W·v`, a straightforward MVM packs each matrix row in its own ciphertext and computes a dot product with an encrypted vector.  This naive approach requires **O(r)** homomorphic plaintext‑ciphertext multiplications (`HomMulPt`) and automorphisms per row.  However, if the number of columns `c` is smaller than the ciphertext size `N`, the unused slots can be exploited by packing `N/c` rows of `W` into one plaintext and computing `N/c` inner products at once.  This **input‑packing** technique reduces the number of `HomMulPt` calls from `r` to `r·c/N`【24297980198819†L737-L744】.  RhombusPy implements this packing as well as an advanced **split‑point picking** (SPP) technique that further reduces the number of rotations.

### Input–Output Packing

In Rhombus, the rows of a matrix are divided into groups of size

\[\text{rows\_per\_pt} = 2^h,\]

where `h` is chosen so that `rows_per_pt ≤ floor(N / c)` but is still a power of two.  Packing `N/c` rows together means that only `r·c/N` `HomMulPt` calls are required【24297980198819†L737-L744】.  The output of these partial products is then packed into a single ciphertext using the PackRLWEs algorithm.  Proposition 1 of the paper shows that the result coefficient at index

\[\left(\frac{N}{2^h}\cdot k + \frac{N}{2^{h+\ell}}\cdot j\right)\]

contains the sum of the `k`‑th row within group `j`, where `m = 2^\ell` is the next power of two greater than or equal to the number of groups【24297980198819†L784-L787】.  In RhombusPy this mapping is implemented using `step_k = N/2^h` and `step_j = N/2^{h+\ell}`.

### Split‑Point Picking (SPP)

Although input‑output packing reduces the number of `HomMulPt` calls, rotating each ciphertext after multiplication still dominates the running time.  **Split‑point picking** observes that the packed ciphertexts are products of different plaintexts with the *same* encrypted vector.  By separating the plaintext factors from the ciphertext, the rotations (`HomAut` operations) can be applied only once on the common ciphertext rather than on each product【24297980198819†L813-L819】.  As a result, SPP reduces the number of rotations from `O(m)` to `O(\sqrt{m})`, where `m` is the number of packed groups【24297980198819†L813-L819】.  RhombusPy supports two execution modes:

- **Optimised SPP pipeline (`--spp`)** – plaintext groups are pre‑rotated by `j × step_j` before multiplication.  This eliminates ciphertext rotations during accumulation and dramatically reduces the total number of `HomAut` calls.
- **Naive homomorphic pipeline (`--no-spp`)** – computes each `HomMulPt` result and then uses rotations to align the partial sums before adding them.  This pipeline is provided for benchmarking and uses more `HomAut` operations.

## Installation

RhombusPy is distributed as a standard Python package.  To install it in editable (development) mode, run:

```bash
pip install -e .
```

You must install the [OpenFHE](https://github.com/openfheorg/openfhe-development) library separately.  RhombusPy uses OpenFHE’s CKKS implementation internally for encryption, plaintext encoding and homomorphic operations.

## Running Tests

The repository contains a suite of unit tests covering matrix–vector and matrix–matrix operations.  To execute the tests quietly, run:

```bash
pytest -q
```

The tests generate random matrices and vectors, perform homomorphic MVM and matmul operations, decrypt the results, and compare them against NumPy.  They also validate the operation counters for both SPP and non‑SPP modes.

## Running Benchmarks

Benchmarks are executed via `bench/run_bench.py`.  The script accepts two subcommands: `mvm` for matrix–vector multiplication and `matmul` for matrix–matrix multiplication.  It generates random inputs of the requested dimensions, selects a CKKS parameter preset (`fast`, `balanced`, `precise`), runs the selected algorithm and writes a CSV file containing execution time and primitive operation counts.

### Matrix–Vector Benchmarks

Perform a row‑major 256×256 MVM using the *fast* preset with SPP:

```bash
python3 -m bench.run_bench mvm --rows 256 --cols 256 \
    --preset fast --spp --algo row \
    --csv results/mvm_row_fast_spp.csv
```

Perform the same computation without SPP (naive pipeline):

```bash
python3 -m bench.run_bench mvm --rows 256 --cols 256 \
    --preset fast --no-spp --algo row \
    --csv results/mvm_row_fast_nospp.csv
```

Column‑major benchmarks use `--algo col`.  See `python3 -m bench.run_bench mvm --help` for more options.

### Matrix–Matrix Benchmarks

Multiply two 8×8 matrices using the `pack_v2` algorithm under the *balanced* preset with SPP enabled:

```bash
python3 -m bench.run_bench matmul --m 8 --k 8 --n 8 \
    --preset balanced --spp --variant pack_v2 \
    --csv results/mm_packv2_balanced_spp.csv
```

Multiply two 8×8 matrices using the `expand_v1` (column‑major expansion) algorithm in naive mode:

```bash
python3 -m bench.run_bench matmul --m 8 --k 8 --n 8 \
    --preset balanced --no-spp --variant expand_v1 \
    --csv results/mm_expandv1_balanced_nospp.csv
```

Other variants (`pack_v1`, `expand_v2`) are available; use `--variant` to select the algorithm.

## SPP vs. Naive: Runtime Comparison

Split‑point picking reduces the number of rotations dramatically.  For example, in a 256×256 row‑major MVM using the *fast* preset, our benchmark shows that SPP executes zero ciphertext rotations while the naive pipeline performs over two thousand rotations and is noticeably slower.  The table below summarises typical results for a 256×256 MVM on a single machine using OpenFHE.  Times are in seconds and count only the homomorphic computation.

| Algorithm        | SPP time | Naive time | Rotations (SPP / Naive) |
|------------------|--------:|-----------:|------------------------:|
| Row‑major MVM    | 94.3    | 104.9      | 0 / 2 303               |
| Column‑major MVM | 94.7    | 740.5      | 0 / 7 936               |

The naive path must rotate each partial product into alignment before summing them, whereas SPP pre‑rotates the plaintexts and avoids ciphertext rotations altogether.  The runtime difference grows with matrix dimensions.  The following plot visualises the runtime gap for a 256×256 MVM:

![Runtime comparison for 256×256 MVM (SPP vs. Naive)]({{file:file-ToruUhuPW6obn6tJYsNdjM}})

## Repository Structure

```
rhombus_py/
├── he_context.py     # Wrapper around OpenFHE CKKS context (encoding, encryption and homomorphic ops)
├── mvm.py            # Row‑major matrix–vector multiplication (naive and SPP modes)
├── mvm_expand.py     # Column‑major matrix–vector multiplication (naive and SPP modes)
├── matmul/
│   ├── pack_v1.py    # Matrix–matrix multiplication via block packing
│   ├── pack_v2.py    # Matrix–matrix multiplication via column packing
│   ├── expand_v1.py  # Column‑major matrix expansion
│   └── expand_v2.py  # Row‑major matrix expansion
├── common/           # Shared helpers (SPP routines, hoisting utilities, etc.)
└── utils/            # Utilities for I/O, timing, operation counting and bandwidth trimming
```

For detailed explanations of the packing formulas, step sizes and SPP algorithm, see [`ALGO_NOTES.md`](ALGO_NOTES.md).