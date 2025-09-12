# Algorithm Notes: Packing and Split-Point Picking

This document summarises the formulas and techniques implemented in RhombusPy for packing matrices and vectors into homomorphic ciphertexts and for reducing the number of costly rotations. The descriptions are based on the *Rhombus* MVM protocol.

## Background: Homomorphic Operations

RhombusPy uses the CKKS scheme, where plaintexts and ciphertexts are polynomials of degree $N$. The only non-trivial homomorphic operations are:

- **HomMulPt (plaintext–ciphertext multiplication):** Given a plaintext polynomial $\bar{a}$ and a ciphertext $ct$, `HomMulPt` returns a ciphertext decrypting to $\bar{m} \cdot \bar{a}$. This operation amplifies the noise and is therefore more expensive than addition.
- **HomAut (automorphism / rotation):** Given a ciphertext on $\bar{m}$, `HomAut` applies a cyclotomic automorphism $\tau$ to produce a ciphertext decrypting to $\tau(\bar{m})$. In the coefficient encoding used here, automorphisms correspond to cyclic rotations of the coefficient vector. Rotations introduce additive noise and are moderately expensive.

Because ciphertexts cannot be arbitrarily shuffled, naive MVM requires rotating each product into place and summing it. By carefully *packing* several rows into one plaintext and pre-rotating plaintexts, the number of rotations and multiplications can be drastically reduced.

## Grouping and Position Formulas

Let $N$ be the ciphertext slot count (degree of the polynomial), and let $r \times c$ be the dimensions of the matrix. Define the following parameters:

### Rows per Plaintext

$$
\mathrm{rows_{pt}} = 2^h
$$

where $h$ is chosen so that $\mathrm{rows_{pt}} \le \lfloor N / c \rfloor$ but is still a power of two. Grouping $\mathrm{rows_{pt}}$ rows together allows us to compute $N/c$ inner products with a single `HomMulPt`.

### Number of Groups and $m$

The number of groups is $\lceil r / \mathrm{rows_{pt}} \rceil$. We round this count up to the next power of two:

$$
m = 2^\ell \quad \text{for} \quad \ell = \lceil \log_2(\lceil r / \mathrm{rows_{pt}} \rceil) \rceil.
$$

### Step Sizes

Two step sizes determine the spacing of coefficients inside the packed ciphertext:

$$
\mathrm{step_k} = \frac{N}{2^h}, \qquad \mathrm{step_j} = \frac{N}{2^{h + \ell}}.
$$

### Slot Position Mapping

For a logical row index $i$ (0-based), define the group index $j = i \, // \, \mathrm{rows_{pt}}$ and the row index within a group $k = i \bmod \mathrm{rows_{pt}}$. The slot position in the packed ciphertext is

$$
\mathrm{pos}(i) = \mathrm{step_k} \cdot k + \mathrm{step_j} \cdot j.
$$

Proposition 1 in the Rhombus paper proves that, after PackRLWEs, the coefficient at index

$$
\frac{N}{2^h} \cdot k + \frac{N}{2^{h+\ell}} \cdot j
$$

equals $2^\ell$ times the sum of the corresponding input blocks. This mapping is exactly the formula above, and it ensures that rows within each group are spaced by $\mathrm{step_k}$ and groups themselves are spaced by $\mathrm{step_j}$.

## Split-Point Picking (SPP)

The input–output packing described above reduces the number of `HomMulPt` and `HomAut` calls to $O(r \cdot c / N)$ by computing many inner products at once. However, in the naive approach one still needs to rotate each ciphertext after multiplication to align the partial sums, which dominates the complexity for large $m$. **Split-point picking (SPP)** eliminates most of these rotations. The key insight is that all input ciphertexts used in PackRLWEs are products of different plaintexts with the same encrypted vector. By multiplying the plaintexts first and applying `HomAut` only once on the common ciphertext, SPP reduces the number of rotations from $O(m)$ to $O(\sqrt{m})$.

In RhombusPy, SPP is implemented by **pre-rotating** each plaintext block for group $j$ by $j \times \mathrm{step_j}$ before multiplication. After multiplication by the common encrypted vector and summing across all groups, the partial products are already aligned and no additional ciphertext rotations are needed.

## Worked Example

Consider an example with $N = 16$ slots, $c = 4$ columns and $r = 8$ rows. We compute the grouping parameters:

1. **Rows per plaintext:** $\lfloor 16/4 \rfloor = 4$; the largest power of two $\le 4$ is $\mathrm{rows_{pt}} = 4$, so $h = 2$.
2. **Number of groups:** $\lceil 8 / 4 \rceil = 2$; the next power of two $\ge 2$ is $m = 2^1$, so $\ell = 1$.
3. **Step sizes:** $\mathrm{step_k} = 16 / 2^2 = 4$ and $\mathrm{step_j} = 16 / 2^{2+1} = 2$.
4. **Slot positions:** For each row index $i$ from 0 to 7, define $j = i // 4$ and $k = i \bmod 4$. Then

   $$
   \mathrm{pos}(i) = 4 \cdot k + 2 \cdot j.
   $$

   This yields the mapping:

   | `i`      | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
   |----------|---|---|---|---|---|---|---|---|
   | `k`      | 0 | 1 | 2 | 3 | 0 | 1 | 2 | 3 |
   | `j`      | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 1 |
   | `pos(i)` | 0 | 4 | 8 | 12| 2 | 6 | 10| 14|

Rows 0–3 (group 0) are placed at slots 0, 4, 8 and 12. Rows 4–7 (group 1) are pre-rotated by $1 \times \mathrm{step_j} = 2$ slots, so they occupy positions 2, 6, 10 and 14. After multiplication, the two sets of partial sums can be added directly without any ciphertext rotations.

## Expansion Strategies

RhombusPy provides two families of matmul algorithms that build on the MVM routines:

### Column-Major Expansion (`expand_v1`)

The column-major method treats the right-hand matrix $B$ as a sequence of column vectors and computes each column of the product via a column-major MVM. According to the Rhombus paper, this approach requires $c$ plaintext–ciphertext multiplications (`HomMulPt`) and $c-1$ automorphisms to expand the encrypted vector. When SPP is enabled, the number of rotations can be reduced to $O(\sqrt{c})$.

### Row-Major Expansion (`expand_v2`)

The row-major method groups rows of $A$ and processes them using the row-major MVM. Because multiple rows of $A$ can be packed into a single plaintext, input packing is beneficial when $c$ is small relative to $N$. For matrices with both $r$ and $c$ smaller than $N$, the row-major approach outperforms the column-major one because it can pack multiple rows per ciphertext. For very large matrices, both approaches must partition the matrix into $N \times N$ blocks, and SPP is applied within each block; the optimal split point depends on the balance between matrix dimensions.

### Summary

Both expansion strategies use the same grouping and position formulas but differ in which dimension (rows vs. columns) they pack and how they accumulate partial products. The SPP technique applies equally to both strategies, reducing rotations from linear to sublinear in the number of packed groups.
