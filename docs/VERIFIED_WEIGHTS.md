# Safetensors and GGUF

`packages/verified_weights` opens Safetensors and GGUF model files. It does not copy the tensors. Before it gives you a tensor, proven code examines the layout of the full file.

<!-- figure: weights-speed -->

These are real files from Hugging Face. All programs parse the header and examine the layout. The times do not include reading the weights from the disk.

## Use it from Python

Build the module, and put `loader.py` in the same directory:

```bash
flint build --emit py packages/verified_weights/py_api.fl -o weights.py
cp packages/verified_weights/loader.py .
```

```python
import weights
from loader import open_safetensors, open_gguf

with open_safetensors(weights, "model.safetensors") as f:
    print(f.count)
    print(f.get_info("h.0.attn.c_attn.weight"))
    data = f.get_view("h.0.attn.c_attn.weight")
    del data
```

`get_info` gives the type, the shape and the position. `get_view` gives a `memoryview` and does not copy the data. Release the view before the file closes.

If a check fails, `open_safetensors` raises a `ValueError`. To accept only files in which each tensor is aligned for its type, use `require_align=True`.

`get_info` gives a maximum of 4 dimensions. If a tensor has more, get each one with `weights.vw_st_shape_dim`.

## What is proven for Safetensors

<!-- figure: proof-map -->

If the checks accept a file, all of these statements are true. There are 10 theorems and 58 functions for the two file types.

### The layout

| Theorem or function | What it means |
|---|---|
| `st_verify_raw_frame` | The header is in the file. Its length is between 2 and 100,000,000 bytes. |
| `st_verify_tensor_entry`, `st_verify_table_entries` | Each tensor is in the file. Its number of bytes is correct for its type. This includes the types with 4 and 6 bits. |
| `st_verify_shape_product`, `st_verify_table_shapes` | The number of elements is the product of the shape. The multiplication does not overflow. |
| `st_verify_table_aligned` | Each tensor starts and ends at a multiple of its type size. This check is optional. |
| `st_verify_table_contiguous_disjoint` | **The tensors fill the data part. There are no gaps, and no two tensors share a byte.** |
| `st_verify_end_to_end` | The checks of the header, the positions and the sizes are true together for one file. |
| `vw_verify_order_bijection`, `vw_verify_ranges_permutation` | If the file is not in order, the sorted list has the same tensors with the same positions. |
| `vw_verify_unique_sorted_keys`, `vw_sorted_keys_pairwise_unique` | No two keys are the same. |
| `vw_spans_pairwise_disjoint` | If adjacent tensors do not overlap, no two tensors overlap. |
| `vw_zero_sized_tensor_tiling` | An empty tensor does not make a gap. |
| `vw_mul_div_bound_no_overflow` | The arithmetic stays in its limits. |
| `vw_read_u32_le`, `vw_read_u64_le`, `vw_u32_le_roundtrip`, `vw_u64_le_roundtrip` | A 32-bit or 64-bit number is exactly its 4 or 8 bytes in the file. |
| `vw_span_adj_step`, `vw_strict_sorted_step` | Induction steps for the theorems above. |

For most of the checks, there is also a proof in the other direction: if the numbers are correct, the check accepts them. The two functions that apply the shape check to all tensors in a file do not have this second proof. They have tests.

### The numbers in the header

A layout check is only as good as the numbers that it gets. These functions go back to the bytes of the file. If they accept a tensor, the numbers from the JSON parser are the numbers in the file.

| Function | What it means |
|---|---|
| `st_parse_header_frame` | The length of the header is the value of the first 8 bytes. |
| `st_parse_dec_u64_ok`, `st_parse_dec_u64_val` | A number is the exact value of its digits. If it has a bad digit, or is larger than 64 bits, the function rejects it. |
| `st_verify_data_offsets_bytes` | **The start and the end of a tensor are the exact values of the digits after `data_offsets`.** |
| `st_verify_shape_bytes` and its parts | **Each dimension is the exact value of its digits after `shape`.** This is for each number of dimensions. |
| `st_verify_header_open_close`, `st_verify_key_colon_span` | The header starts with `{` and ends with `}`. Each value comes after its key and a colon. |

| `st_parse_dec_single_pass`, `st_parse_compact_u64_pair` | The same as the two rows above, for text without spaces. They read and prove the number at the same time, thus they read each digit one time only. |
| `st_scan_plain_key_colon` | A key without escapes starts and ends with `"`, and a colon comes immediately after it. |

The other functions find the end of a number and examine the commas.

## GGUF

| Theorem or function | What it means |
|---|---|
| `gguf_verify_header_frame` | The file starts with `GGUF`, and its version is 2 or 3. It has a maximum of 1,048,576 tensors, and the same maximum of metadata entries. |
| `gguf_verify_outer_product`, `gguf_verify_table_outer_products` | The product of the dimensions is correct. The multiplication does not overflow. |
| `gguf_verify_quant_row_bytes`, `gguf_verify_table_quant_rows` | Each row of a quantized tensor has a full number of blocks, and its number of bytes is correct. |
| `gguf_align_offset`, `gguf_align_idempotent_check` | The result is the first aligned position. If you align it again, it does not change. |
| `gguf_verify_table_packed_aligned` | Each tensor starts at the first aligned position after the one before it, and ends in the file. |
| `gguf_verify_layout_end_to_end` | The checks of the header and the positions are true together for one file. |
| `vw_gguf_pairwise_disjoint`, `vw_gguf_adj_step` | **No two tensors share a byte.** |
| `gguf_quant_block_elems`, `gguf_quant_block_bytes` | The block size is the exact value in the table for each of the 37 types. For each other type, the result is 0. |
| `gguf_verify_tensor_info_bytes` and its parts | **The dimensions, the type and the position of each tensor are the exact values of the bytes in the file.** The next descriptor starts where this one ends. |

A person wrote the table of block sizes. We compared all 37 types with llama.cpp, and there was no difference.

To open Qwen3-8B Q4_K_M, with 399 tensors, Flint uses 0.66 ms and llama.cpp uses 8.9 ms. This is not an equal comparison: llama.cpp also keeps the metadata, which includes the vocabulary. Flint goes past the metadata and keeps only the alignment and the model type.

## What is only tested

- The names of the tensors, and the search for a name.
- The JSON text that is not a number of a tensor, for example the metadata.
- The GGUF metadata. An incorrect or repeated alignment is an error.
- The code that calls the checks.

To test these parts, we made files with errors, and gave each file to Flint and to the usual library:

| | Safetensors | GGUF |
|---|---:|---:|
| Compared with | `safetensors` 0.8.0 | llama.cpp |
| Files | 1,000,000 | 1,000,000 |
| Accepted by the two programs, same tensors | 379,034 | 451,547 |
| Accepted by the two programs, **different** tensors | **0** | **0** |
| Accepted only by Flint | 0 | 0 |
| Accepted only by the usual library | 7,342 | 70,589 |

Flint is stricter in these conditions:

- Safetensors: two tensors have the same name. The official library keeps the last one. Flint rejects the file.
- GGUF: the data continues after the end of the file. llama.cpp accepts the header, and finds the problem later, when it reads the data. This is the cause of 70,304 of the 70,589 files. Most of the others have very large dimensions.

## Do the tests on your computer

```bash
cargo build --release
python3 benchmarks/verified/run.py loaders
python3 benchmarks/verified/run.py loaders --host USER@HOST
```

The script downloads only the headers of the models. Then it makes files of the correct size with empty data. For the comparison with the official libraries, refer to `benchmarks/verified/checks`.

## Data

For native code, each time is the median of 11 or 15 runs, and each run opens the file 1,000 times or more. For Python and llama.cpp, it is the median of 5 or more calls. For the Python times, the computer also did other work. "Parser only" is Flint without the checks of the layout.

### Safetensors, native code

Times in microseconds.

| File | Tensors | Computer | Flint | Parser only | Rust crate |
|---|---:|---|---:|---:|---:|
| Qwen3-8B, part 1 | 81 | M3 Ultra | 13.7 | 10.4 | 30.0 |
| | | EPYC | 17.6 | 13.8 | 48.1 |
| GPT-2 | 160 | M3 Ultra | 37.7 | 24.7 | 60.7 |
| | | EPYC | 46.7 | 31.5 | 95.1 |
| BGE large | 392 | M3 Ultra | 66.1 | 53.8 | 148.8 |
| | | EPYC | 82.9 | 66.9 | 229.7 |
| Qwen3-30B-A3B, part 1 | 1,063 | M3 Ultra | 183.2 | 146.7 | 415.1 |
| | | EPYC | 238.6 | 193.9 | 685.2 |
| SDXL UNet | 1,680 | M3 Ultra | 329.4 | 288.2 | 670.5 |
| | | EPYC | 428.9 | 362.7 | 1,019.3 |

### Safetensors from Python

Apple M3 Ultra. Times in microseconds. The time includes the call to open the file.

| File | Flint | `safe_open` |
|---|---:|---:|
| Qwen3-8B, part 1 | 51.5 | 65.2 |
| GPT-2 | 63.5 | 86.5 |
| BGE large | 106.7 | 202.9 |
| Qwen3-30B-A3B, part 1 | 219.8 | 497.4 |
| SDXL UNet | 388.9 | 789.6 |

### GGUF

Qwen3-8B Q4_K_M, 399 tensors.

| Program | M3 Ultra | EPYC |
|---|---:|---:|
| Flint | 0.66 ms | 0.65 ms |
| Flint, from Python | 0.84 ms | |
| llama.cpp, keeps the metadata | 8.88 ms | 12.8 ms |
| Python `gguf` package, keeps the metadata | 2,730 ms | |

"EPYC" is an AMD EPYC (Genoa, Zen 4) computer with Linux.
