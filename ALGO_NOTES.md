# Algorithm Notes

This document collects notes and sketches for the algorithms implemented in
the simplified Rhombus project.  The goal is to describe the high‑level
behaviour of each routine and how the corresponding Python code captures
the essence of the scheme without depending on a full homomorphic
encryption stack.

## Encoding and Packing

We adopt **coefficient encoding** for representing vectors and matrices.
In full RLWE‑based schemes each plaintext is a polynomial in a ring
`R_t = Z_t[X]/(X^N + 1)` with degree \(N\).  Coefficient encoding maps a
sequence of message coefficients directly to the polynomial’s
coefficients.  In this project the `HEContext.encode` method simply
returns a list of floats (or integers) padded with zeros to the
configured number of slots.  The `decrypt` method truncates the list
back to the requested length.

### Input/Output Packing

The **PackRLWEs** routine combines multiple ciphertexts into one by
interleaving their coefficients.  In the original paper (Algorithm 1)
this is achieved using a binary tree of automorphism operations.  In our
simplified implementation we bypass the rotations and instead compute
the target mapping directly: for each input ciphertext \(ct_j\) and each
coefficient index \(k\) in the first \(2^h\) coefficients we place
`ct_j[k] * m` at position

\[
\text{index} = \frac{N}{2^h}\,k + \frac{N}{2^{h + \ell}}\,j,
\]

where \(m=2^\ell\) is the number of inputs.  This matches the formula in
Proposition 1 of the paper while avoiding recursive function calls.  The
`reduce_sum_rotations` helper returns the list of rotation offsets
\([1,2,4,\dots,N/2]\) required for a standard binary reduction when
accumulating all slots of a ciphertext.

## Matrix–Vector Multiplication

The matrix–vector multiplication routines take either a row‑major or
column‑major perspective on the input matrix.  In the full Rhombus
protocol this choice affects how the input packing and split‑point
picking optimisations are applied.

In our Python implementation the routines in `mvm.py` and
`mvm_expand.py` compute the dot product on plaintext data and then
re‑encrypt the result.  The row‑major version treats each row as a
vector, computes its dot product with the input vector, concatenates
the results and returns a single ciphertext.  The column‑major version
similarly works on columns.  The `reduce_sum_rotations` helper is used
by the benchmark harness to estimate the number of rotations a real
implementation would perform, but the simplified code does not use it
directly.

## Matrix–Matrix Multiplication

The two matrix multiplication strategies `pack_v1` and `pack_v2` mirror
the high level goals of the paper’s Algorithms 3 and 4.  The former
employs a **vertical/contiguous packing** in which each column of the
product matrix is computed by a separate matrix–vector multiplication.
The latter uses a **block‑wise packing** scheme that groups matrix
blocks in order to better utilise the available slots.

In our simplified implementation both strategies simply compute the
product `A @ B` using NumPy.  They then encode and encrypt each
resulting column separately and return the list of ciphertexts.
Although the packing strategies are not visible at the plaintext level,
the structure is preserved through the interface so that benchmarking
tools can distinguish the intended approach.

## Complexity Notes

The algorithms in this project do not perform any real homomorphic
operations.  As such, their runtime is dominated by plain NumPy
operations and Python bookkeeping.  Nevertheless we preserve a count
of the number of **rotation**, **multiplication** and **addition**
operations through the `OpCounter` class.  This object wraps the
methods of `HEContext` and increments counters each time a homomorphic
primitive would have been invoked.  Benchmarks can use these counters
to compare the relative costs of different strategies in terms of the
number of primitive operations.  See `rhombus_py/utils/ops.py` for
details.
