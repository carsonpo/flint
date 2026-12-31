# SIMD text functions

SIMD code reads 16, 32 or 64 bytes at a time. It is fast, but errors are easy to make at the end of the text or when the vector width changes. These functions have a proof that the fast code gives the same result as a simple loop, for each input and each vector width.

The source is [`examples/verified_simd_kernels.fl`](../examples/verified_simd_kernels.fl). There is one source and one proof for ARM64, x86-64 and WebAssembly.

## What is proven

There are 37 theorems and 27 functions: 10 and 10 for the text functions, and 27 and 17 for the [vector instructions](#the-vector-instructions).

| Theorem or function | What it means |
|---|---|
| `simd_is_ascii`, `simd_is_ascii_movemask` | The result is 1 if all bytes are less than 128. If not, it is 0. |
| `simd_find_byte` | **The result is the first position of the byte.** If the byte is not there, it is the length. |
| `simd_find_any2` | The same, for the first of two bytes. A JSON parser uses this to find `"` or `\`. |
| `simd_count_byte` | The result is the number of times that the byte occurs. |
| `simd_utf8_first_non_ascii`, `simd_utf8_first_non_ascii_from` | The result is the position of the first byte that is not ASCII. |
| `simd_utf8_ascii_skip_validate` | The bytes before the result are valid UTF-8. If the result is less than the length, there is an error at that position. |
| `utf8_step_multibyte`, `utf8_valid_step` | Each step accepts only valid UTF-8. |
| `utf8_no_valid_prefix_past_error` | If there is an error at a position, no longer start of the text is valid. |
| `is_ascii_spec_unique`, `find_byte_spec_unique`, `find_any2_spec_unique`, `first_non_ascii_spec_unique` | Only one answer agrees with each condition, so the condition is complete. |
| `ascii_or4_at`, `ascii_extend4`, `utf8_chunk_ascii`, `utf8_chunk_multibyte`, `utf8_concat` | Helper steps that join the parts of the text. |

The functions also end for each input, and they do not read past the end of the text.

The condition for `simd_find_byte` is short. This is all of it:

```text
ensures result <= xs.len
ensures forall k in 0..result: xs[k] != needle
ensures (result < xs.len) => (xs[result] == needle)
```

## Is the condition for UTF-8 correct?

The rules for UTF-8 are long, so an error in the condition is possible. A proof does not find that error. We did two more tests:

- We compared the **condition** with the Rust standard library for 254 million strings. The strings have 1 to 6 bytes, and use the values at the limits of the rules. There was no difference.
- We compared the **program** with the Rust standard library for all 4.3 billion strings of 1 to 4 bytes, on ARM64. There was no difference.

## Speed

A proof does not make code fast. The best Rust libraries are not proven, and most of them are faster than these functions.

<!-- figure: rates -->

- **ASCII:** Flint is a little faster than Rust for long text.
- **UTF-8 with only ASCII:** Flint is equal to `simdutf8` on the EPYC, and 4 times slower on the M3.
- **Find and count:** Flint is 1.2 to 5.3 times slower. The Rust libraries do more work in each step of the loop.
- **UTF-8 with other characters:** Flint is 34 to 50 times slower. It uses vectors only for ASCII. It examines the other characters one at a time.

For short text, the Rust functions are faster on the two computers. If you must have the fastest search or UTF-8 check, use a specialized library.

## The vector instructions

The proofs of the text functions use 11 rules that tell what each vector instruction does. An error in a rule is an error in each proof that uses it. For this reason, a second module starts from the arithmetic of one byte and proves the rules: [`examples/verified_simd_rules.fl`](../examples/verified_simd_rules.fl).

| Theorem or function | What it means |
|---|---|
| `simd_rule01_lanes_bounds`, `simd_rule02_…` | A vector has a fixed number of lanes, and a load reads the correct byte into each lane. |
| `simd_rule03_…` | `splat` puts the same byte in all lanes. |
| `simd_rule04_…` | The equality mask has a 1 for each lane that is equal, and a 0 for each other lane. |
| `simd_rule05_…` | `and` with the masks that the functions use gives the correct bits in each lane. |
| `simd_rule06_…`, `simd_rule07_…` | `or` and `xor` are correct for all pairs of bytes. |
| `simd_rule08_…` | `movemask` collects the highest bit of each lane. |
| `simd_rule09_…` | The number of zeros at the end of the mask is the position of the first lane that agrees. |
| `simd_rule10_…` | The number of ones in the mask is the number of lanes that agree. |
| `simd_rule11_…` | The test for "a lane is not zero" is correct. |

The rules are for vectors with a maximum of 64 lanes. This is the size of an AVX-512 vector of bytes.

One thing stays outside the proofs: that the processor does what the rule tells. Tests compare each rule with simple code on NEON, SSE2, AVX2, AVX-512 and WebAssembly.

## Do the tests on your computer

```bash
cargo build --release
flint explain --proof examples/verified_simd_kernels.fl
flint explain --proof examples/verified_simd_rules.fl
python3 benchmarks/verified/run.py simd
python3 benchmarks/verified/run.py simd --host USER@HOST
```

## Data

Each time is the median of 11 runs, in nanoseconds for one call. A smaller number is better. The text has no match, so each function reads all of it. "Mixed text" has characters of 1, 2 and 3 bytes.

### Apple M3 Ultra

| Function, and Rust library | Bytes | Flint | Rust |
|---|---:|---:|---:|
| ASCII, Rust `std` | 31 | 8.6 | 1.4 |
| | 256 | 13.4 | 9.8 |
| | 4,096 | 114.0 | 149.2 |
| | 65,536 | 1,663 | 2,209 |
| Find a byte, `memchr` | 31 | 4.7 | 1.6 |
| | 256 | 18.1 | 4.3 |
| | 4,096 | 214.1 | 39.6 |
| | 65,536 | 3,306 | 626.6 |
| Find 1 of 2 bytes, `memchr` | 31 | 5.1 | 1.9 |
| | 256 | 19.2 | 5.4 |
| | 4,096 | 259.4 | 83.2 |
| | 65,536 | 4,066 | 1,259 |
| Count a byte, `bytecount` | 31 | 12.8 | 2.1 |
| | 256 | 8.6 | 3.8 |
| | 4,096 | 95.4 | 38.3 |
| | 65,536 | 1,357 | 584.2 |
| UTF-8, ASCII text, `simdutf8` | 31 | 8.7 | 6.8 |
| | 256 | 13.7 | 4.3 |
| | 4,096 | 113.8 | 26.8 |
| | 65,536 | 1,661 | 405.1 |
| UTF-8, mixed text, `simdutf8` | 31 | 74.4 | 18.8 |
| | 256 | 701.2 | 21.0 |
| | 4,096 | 11,009 | 321.3 |
| | 65,536 | 172,711 | 5,151 |
| UTF-8, ASCII text, Rust `std` | 65,536 | 1,661 | 1,227 |
| UTF-8, mixed text, Rust `std` | 65,536 | 172,711 | 38,333 |

### AMD EPYC (Genoa, Zen 4)

| Function, and Rust library | Bytes | SSE2 | AVX2 | AVX-512 | Rust |
|---|---:|---:|---:|---:|---:|
| ASCII, Rust `std` | 31 | 10.2 | 18.1 | 25.9 | 6.9 |
| | 256 | 16.9 | 13.5 | 12.1 | 9.1 |
| | 4,096 | 133.2 | 71.1 | 44.8 | 40.0 |
| | 65,536 | 1,991 | 1,005 | 591.8 | 647.5 |
| Find a byte, `memchr` | 31 | 8.5 | 23.1 | 14.1 | 8.0 |
| | 256 | 22.8 | 11.5 | 10.8 | 9.3 |
| | 4,096 | 287.2 | 110.4 | 57.5 | 23.9 |
| | 65,536 | 4,511 | 1,698 | 853.7 | 569.5 |
| Find 1 of 2 bytes, `memchr` | 31 | 9.6 | 22.5 | 22.5 | 8.2 |
| | 256 | 18.6 | 12.5 | 12.2 | 10.4 |
| | 4,096 | 263.4 | 129.2 | 70.9 | 44.1 |
| | 65,536 | 4,199 | 2,055 | 1,135 | 644.5 |
| Count a byte, `bytecount` | 31 | 17.3 | 22.7 | 29.9 | 9.6 |
| | 256 | 13.9 | 11.8 | 11.4 | 12.4 |
| | 4,096 | 153.3 | 74.7 | 40.2 | 46.1 |
| | 65,536 | 2,504 | 1,165 | 699.2 | 570.8 |
| UTF-8, ASCII text, `simdutf8` | 31 | 10.5 | 18.4 | 26.1 | 8.7 |
| | 256 | 17.0 | 13.7 | 12.1 | 9.1 |
| | 4,096 | 132.9 | 71.4 | 44.8 | 38.5 |
| | 65,536 | 1,986 | 999.8 | 587.5 | 585.8 |
| UTF-8, mixed text, `simdutf8` | 31 | 85.7 | 89.9 | 82.7 | 21.6 |
| | 256 | 726.7 | 747.6 | 705.0 | 20.9 |
| | 4,096 | 11,546 | 11,835 | 11,259 | 231.0 |
| | 65,536 | 180,772 | 189,186 | 180,175 | 3,588 |
| UTF-8, ASCII text, Rust `std` | 65,536 | 1,986 | 999.8 | 587.5 | 2,261 |
| UTF-8, mixed text, Rust `std` | 65,536 | 180,772 | 189,186 | 180,175 | 43,690 |
