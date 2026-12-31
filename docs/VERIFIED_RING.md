# Ring all-reduce

When many GPUs train one model, each GPU calculates its own numbers. Then all the GPUs must get the sum. Ring all-reduce is the usual method. The GPUs form a ring, and each one sends parts of its buffer to the next.

An error here is difficult to find. If the code adds one GPU two times, or not at all, the training continues with incorrect numbers. This module has a proof that each GPU gets the correct sum, for each number of GPUs from 1 to 1,000,000.

The source is [`examples/verified_ring_allreduce.fl`](../examples/verified_ring_allreduce.fl). It contains the schedule and the arithmetic. It does not send data between computers.

<!-- figure: ring -->

## What is proven

There are 134 theorems and 114 functions. Most of them are small steps of the ring arithmetic. The tables show the results. The buffer has `M` numbers, and there are `N` GPUs.

### The sum

| Theorem or function | What it means |
|---|---|
| `ring_allreduce_interleaved` | **In each step, all GPUs send and receive a chunk at the same time. At the end, each GPU has the sum of all the inputs, for each number in the buffer.** |
| `ring_allreduce_interleaved_checked` | The same, for code that has no proofs. It examines the input first. If the input is not correct, it returns 0. |
| `ring_canon_grid_equals_col_sum` | "The sum" is the usual sum: start with 0 and add the input of each GPU. |
| `ring_interleaved_equals_full_buf` | The result is the same as a simple program that does one position after the other. |
| `ring_allreduce_full_buf`, `ring_allreduce_full_buf_checked`, `ring_allreduce_for_elem_idx` | The simple program: for each position, each GPU gets the sum of all the inputs. |
| `ring_psum_equals_canonical_sum`, `ring_psum_equals_slice_sum` | The sum is the same if you start at a different GPU. |

This is the condition. `r` is a GPU, `p` is a position in the buffer, and `ring_col_sum` is the sum of the inputs at that position:

```text
ensures forall r in 0..n: forall p in 0..m:
  buf[r * m + p] == ring_col_sum(inputs_rm, n, m, p, n)
```

### The two phases

The first phase adds the numbers. The second phase copies the sums to all GPUs.

| Theorem or function | What it means |
|---|---|
| `ring_interleaved_rs_step`, `ring_interleaved_rs_phase` | After each step of the first phase, each chunk has the sum of one more GPU. At the end, each chunk is complete on one GPU. |
| `ring_interleaved_ag_step`, `ring_interleaved_ag_phase` | After each step of the second phase, each GPU has one more complete chunk. At the end, it has them all. |
| `ring_verify_rs_step_safety`, `ring_verify_ag_step_safety` | Each GPU receives the chunk that its neighbor sends. It does not send and receive the same chunk in one step. |
| `ring_verify_rs_bijection`, `ring_verify_ag_bijection` | At each step, each chunk has one sender. |
| `ring_verify_phase_handoff` | The second phase starts with the chunks that the first phase completed. |
| `ring_prove_reduce_scatter_exact_once`, `ring_prove_all_gather_full_coverage` | Each sum includes each GPU one time, and each GPU gets all the sums. |

### Divide the buffer

| Theorem or function | What it means |
|---|---|
| `ring_build_partition` | The chunks cover the full buffer. Their sizes differ by one number or less. |
| `ring_verify_partition` | This check accepts only such chunks, and all such chunks. |
| `ring_partition_inbounds`, `ring_partition_disjoint` | Each chunk is in the buffer. No two chunks overlap. |
| `ring_find_element_chunk` | Each number is in one chunk only. |
| `ring_reduce_chunk_slice`, `ring_copy_chunk_slice` | The functions that add and copy a chunk are correct, and change only that chunk. |

## Limits of the proof

| | GPUs | Numbers in the buffer | Each input |
|---|---:|---:|---:|
| Chunks and schedule | 10¹² | 10¹² | |
| Sum, for the full buffer | 10⁶ | 10⁶ | 10¹² |

With these limits, a sum cannot become larger than 64 bits.

## Test with random inputs

We wrote the method again in Python and compared the two programs for 4,000 random rings. The numbers in all the buffers were the same.

## What the proofs do not cover

- **Decimal numbers.** The proof is for integers. With `f32`, the order of the additions can change the last digits.
- **GPUs with different speeds.** In the proof, all the GPUs complete a step before the next step starts.
- **The network.** The proof does not include lost data, a GPU that stops, or a send that waits for a receive.
- **Speed.** This is an example of the algorithm. It is not a replacement for NCCL.

## Do the proofs on your computer

```bash
flint explain --proof examples/verified_ring_allreduce.fl
flint build examples/verified_ring_allreduce.fl -o ring && ./ring
```

The program does 15 tests. It prints `1` for each of 11 correct cases, and `0` for each of 4 cases that it must reject.
