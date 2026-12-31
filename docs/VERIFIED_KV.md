# KV-cache blocks

A language model server keeps the keys and values of earlier tokens in a cache. The cache has blocks. Users with the same first tokens can share blocks, so the server uses less memory. This is the method that vLLM calls PagedAttention.

An error in this code is serious. If the server releases a block too early, one user can get the data of a different user. This module has a proof that this does not occur: for any number of users, and for any sequence of operations, in the [limits](#limits-of-the-proof).

The source is [`examples/verified_paged_kv.fl`](../examples/verified_paged_kv.fl). It is the block calculations of a cache. It is not a complete cache.

<!-- figure: kv-blocks -->

## What is proven

There are 16 theorems and 61 functions. Each block has a count of the table positions that hold it. A block with a count of 0 is free. A block is private if one user holds it, at one position.

### Many users, many operations

| Theorem or function | What it means |
|---|---|
| `kv_multi_init_and_exec_sequence` | **Start with an empty cache and do any list of operations. At the end, no user has a private block of a different user, and each count is exact.** |
| `kv_multi_exec_sequence` | The same, from any correct state of the cache. |
| `kv_multi_init_and_exec_checked` | The same, for code that has no proofs. The function examines the sizes of the buffers first. |
| `kv_multi_inv_implies_isolation` | If the state is correct, a private block is at one position only and has a count of 1. A free block is in no table. |
| `kv_multi_init` | The empty cache is a correct state. |

An operation is one of these. The proof is for each order, and for each pair of users:

| Function | What it means |
|---|---|
| `kv_multi_alloc` | The user gets one more block. The block was free, and its count is now 1. If the user has space and gets no block, then no block is free. |
| `kv_multi_find_free` | The function finds a free block, or proves that there is none. |
| `kv_multi_fork_prefix` | A user shares the first blocks of a different user. The two tables start with the same blocks. No other position changes. |
| `kv_multi_cow`, `kv_multi_cow_boundary` | Before a write to a shared block, the user gets a private block with a count of 1. The other users keep their shared blocks. |
| `kv_multi_release_last` | The user releases the last block. The block becomes free only when no user holds it. |

This is the end of the condition for two different users. `s1` is a position with a private block, and `s2` is a position of a different user:

```text
=> (tables[s1] != tables[s2])
```

The functions with `kv_layout_`, `kv_pool_`, `kv_d1_` and `kv_count_` in their names are the steps of these proofs.

### One operation

These functions use a list of free blocks, so they do not search for one.

| Theorem or function | What it means |
|---|---|
| `kv_alloc_block` | The block was free, and its count changes from 0 to 1. No other count changes. |
| `kv_fork_prefix_block` | When a user shares a block, its count increases by 1. No other count changes. |
| `kv_cow_block` | Before a write to a shared block, the user gets a different block with a count of 1. If the block is not shared, the user keeps it. |
| `kv_release_block`, `kv_dec_shared_ref` | The count decreases by 1. The block becomes free only when its count changes from 1 to 0. |
| `kv_translate_slot` | A token position gives the correct place in the correct block. |
| `kv_verify_block_table` | This check accepts only tables whose blocks are in the cache and in use. |
| `kv_verify_free_stack`, `kv_find_dup_after` | The list contains only free blocks, and no block two times. |
| `kv_active_not_in_free_stack`, `kv_free_stack_shrink_distinct` | A block in use is not in the list. A shorter list still has no block two times. |

### Two users

| Theorem or function | What it means |
|---|---|
| `kv_release_preserves_tenant_a` | When one user releases a block, all the blocks of the other user stay in use. |
| `kv_verify_tenant_isolation`, `kv_verify_priv_disjoint`, `kv_find_block_in_table` | The check returns 1 only if the private blocks of each user are not in the table of the other user. |
| `kv_verify_refcounts_match_tables`, `kv_count_table_refs` | Each count is the number of times that the block is in the two tables. |
| `kv_alloc_preserves_isolation`, `kv_fork_preserves_isolation`, `kv_cow_preserves_isolation` | When a user gets, shares or changes a block, the private blocks stay separate. |

`alloc_checked`, `release_checked` and `cow_checked` examine the free list before they change it. If the list is not correct, they change nothing. This check compares each pair of blocks in the list, so it is slow for a large cache.

## Limits of the proof

| Quantity | Limit |
|---|---:|
| Users | 10,000 |
| Blocks for each user | 10,000 |
| Blocks in the cache | 1,000,000 |
| Operations in one list | 100,000,000 |

## Test with random operations

We wrote the same rules again in Python. Then we did 20,000 random lists of operations with the two programs. The tables, the counts and the results were the same each time.

## What the proofs do not cover

- **The data in the blocks.** The module calculates block numbers. It does not copy the keys and values, and it does not use a GPU. The server must copy the data when a user gets a private block.
- **Threads.** The proofs are for one operation at a time.
- **Operations that are not possible.** If the cache is full, the operation is not done, and the state stays correct. The theorem about the full list does not tell you which operations were done.
- **Speed.** `kv_multi_alloc` searches the cache for a free block. A server with a large cache must use a list of free blocks.

## Do the proofs on your computer

```bash
flint explain --proof examples/verified_paged_kv.fl
flint build examples/verified_paged_kv.fl -o kv && ./kv
```

The program does lists of operations for 1, 3, 5 and 16 users, examines the state after each operation, and prints `10355343251`. The result is the same on ARM64 and x86-64.
