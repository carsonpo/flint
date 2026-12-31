# Search, varints and UTF-8

These are small functions that many programs need. Their proofs are also short, so this is a good place to learn how a proof looks.

## Binary search

A binary search is easy to write and easy to get wrong. The usual error is the middle position: `(lo + hi) / 2` can be larger than the largest number.

| Function | What it means |
|---|---|
| `binary_search` | **If the list is sorted, the result is a position with the value. If the result is the length, the value is not in the list.** |
| `lower_bound_u64_verified`, `upper_bound_u64_verified` | All values before the result are smaller than the target, and all others are not. For the second function, all values before the result are not larger, and all others are larger. |
| `is_sorted_u64_verified` | The result is 1 if the list is sorted. If not, it is 0. |
| `binary_search_u64_checked` | For a list that is possibly not sorted. If it returns a position, the value is there. |
| `sorted_adj_to_mono` | If each value is not larger than the next one, the full list is sorted. |

The functions with `u64` in their names are in `std/sort.fl`. This is the condition of the search:

```text
ensures (result < xs.len && xs[result] == target)
  || (result == xs.len && (forall i in 0..xs.len: xs[i] != target))
```

## Varints

A varint keeps a small number in a small number of bytes. Protocol Buffers and WebAssembly use this format, which is LEB128. Each byte has 7 bits of the number. The highest bit tells if there is one more byte.

| Theorem or function | What it means |
|---|---|
| `leb128_decode_u32`, `leb128_decode_u64` | **The result is the exact value of the bytes, for each length.** This includes input that stops too early, and no input. |
| `leb128_encode_u32`, `leb128_encode_u64` | The result has 1 to 5 bytes, or 1 to 10 bytes. For a number less than 16,384, the bytes are exact. |
| `leb128_roundtrip_1byte` to `leb128_roundtrip_4byte` | For numbers less than 268,435,456, if you divide the number into its bytes and add them again, you get the same number. |

The source of these two parts is [`examples/verified_binary_search_varint.fl`](../examples/verified_binary_search_varint.fl).

## UTF-8

These are in `std/utf8.fl`.

| Theorem or function | What it means |
|---|---|
| `utf8_lead_len`, `utf8_encoded_len` | The number of bytes of a character is exact, from its first byte or from its number. |
| `utf8_2byte_non_overlong` and the theorems for 3 and 4 bytes | If the bytes agree with the rules, the character is in the permitted range. |
| `utf8_roundtrip_2byte`, `_3byte`, `_4byte` | If you divide a character into its bytes and join them again, you get the same character. |
| `utf8_is_valid`, `utf8_count_chars` | These functions stay in the text and always end. Tests examine their results. |

If you need a proof that the check itself is exact, use `simd_utf8_ascii_skip_validate` from the [SIMD text functions](VERIFIED_SIMD.md).

## Arithmetic for your proofs

The compiler can prove each of these statements itself. In a large proof, with many facts about products, it can fail to find the one that it needs. A lemma from `std/arith_lemmas.fl` gives it the fact:

| Lemma | What it means | Limit for `u64` |
|---|---|---:|
| `mul_comm_u64` | `a * b == b * a` | 10⁹ |
| `mul_add_distrib_u64`, `_i64` | `(a + c) * b == a * b + c * b` | 10⁹ |
| `mul_sub_distrib_u64` | `(a - c) * b == a * b - c * b` | 10⁹ |
| `mul_assoc_u64`, `_i64` | `(a * b) * c == a * (b * c)` | 10⁶ |
| `mul_mod_zero_u64`, `_i64` | `(a * b) % b == 0` | 10⁹ |
| `mul_div_exact_u64`, `_i64` | `(a * b) / b == a` | 10⁹ |

For `i64`, the limits are 10⁶ for addition, 10⁵ for `mul_assoc_i64`, and 10⁹ for the last two.

```flint
use "std/arith_lemmas.fl"

theorem same_volume(rows: u64, cols: u64, depth: u64)
  requires rows <= 1000 && cols <= 1000 && depth <= 1000
  ensures (rows * cols) * depth == rows * (cols * depth)
{
  use_lemma mul_assoc_u64(rows, cols, depth)
  omega
}
```

## What the proofs do not cover

- **The bytes of a large varint.** For a number of 16,384 or more, the proof of the encoder tells you the number of bytes, but not each byte. Tests examine the bytes.
- **Other types.** The binary search is for `u64`. The generic `sort` in the standard library has no complete proof.

## Do the proofs on your computer

```bash
flint explain --proof examples/verified_binary_search_varint.fl
flint explain --proof std/arith_lemmas.fl
```
