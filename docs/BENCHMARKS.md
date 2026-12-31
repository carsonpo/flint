# Benchmarks

This page compares Flint with C, Rust and [Blood](https://github.com/anomalyco/blood-benchmarks) 0.0.26. It includes the results that Flint loses. The numbers for each chart are in [Data](#data).

Each time is the median for the whole process, which includes the start of the program. Before we compare times, we make sure that the outputs are equal. JPEG is the exception.

## Build time

### A large program

If you change one function in a program with 100,014 lines, Flint builds it again in 40 ms. A full build takes 498 ms.

<!-- figure: scale -->

The fast build has conditions. You change only one file, that file is imported with `as`, and the change is in the body of a function. If you change something that other files can use, such as a `pub const`, Flint does a full build. That takes 579 ms.

A script makes this program. It has 100 modules that are almost the same, with enums, generics, `Result`, text, hash maps and trees. A program that people write can give a different result.

### More code

<!-- figure: growth -->

### Small programs

<!-- figure: build -->

"Same program" is one C or Rust file that does the same work as the Flint program. The public crates have more features than the Flint programs.

### Build a small program again

<!-- figure: rebuild -->

## Run time

<!-- figure: run -->

Flint is slower than C for JPEG and LZ4. The Zstandard, Brotli and JPEG numbers are for the decoders in `std/`.

### Rust crates

<!-- figure: crates -->

Most of this difference comes from the algorithm. One Rust file with the same algorithm is nearer to Flint, and its tokenizer is faster. Refer to [Data](#rust-programs).

The tokenizer uses `cl100k_base`, the vocabulary of GPT-4, which has 100,256 tokens. Flint and `tiktoken-rs` give the same tokens. These times include the time to load the vocabulary. If a program loads the vocabulary one time and then encodes much text, compare the [encode times](#tokenizer).

An earlier version of this page showed a larger difference for the tokenizer. That test used a vocabulary that a script made, and the crate loaded it slowly.

## x86-64

These numbers are from an earlier version of Flint. We did not measure them again for this page. The Zstandard, Brotli and JPEG programs are not the decoders in `std/`.

<!-- figure: epyc -->

### Vector width

<!-- figure: width -->

## Do the tests on your computer

```bash
cargo build --release
python3 benchmarks/blood_suite/run_head_to_head.py
python3 tools/bench_realworld.py
python3 tools/bench_tokenizer.py
cargo test --release --test e2e_scale_100k -- --nocapture
```

The first script needs `clang` and the C libraries from the charts. The third script downloads the vocabulary and a book. The last command makes and builds the large program.

## Read the results correctly

- We ran one test at a time, on a computer that did no other large work.
- The whole-process time includes 3 to 4 ms to start a process. This has a large effect on short programs.
- One computer and one compiler version are not sufficient for a general rule. Test your own program.

## Data

### Build time, large program

Apple M3 Ultra. 100,014 lines in 101 files. 95,213 of the lines are not empty and are not comments. Each time is the median of 15 or more builds.

| Build | Time | Range |
|---|---:|---:|
| Full build, no cache | 498 ms | 491 to 515 ms |
| Full build that also writes the cache | 522 ms | 501 to 554 ms |
| One function changed | 39.2 ms | 34.5 to 43.4 ms |
| No change | 6.9 ms | 6.5 to 9.2 ms |
| A `pub const` changed | 519 ms | 506 to 536 ms |
| Full build for x86-64 Linux, on the same Mac | 505 ms | 498 to 527 ms |
| Full build, 50,014 lines | 261 ms | 255 to 269 ms |
| Full build, 25,014 lines | 138 ms | 134 to 147 ms |

### Build time, C programs

Apple M3 Ultra, empty cache.

| Program | Flint | C, `clang -O3` | Blood |
|---|---:|---:|---:|
| Fannkuch | 4.1 ms | 58.8 ms | 284 ms |
| Binary trees | 4.0 ms | 57.4 ms | 286 ms |
| LZ4 decoder | 5.9 ms | 77.0 ms | 400 ms |
| DEFLATE decoder | 17.2 ms | 72.0 ms | 383 ms |
| PNG decoder | 20.6 ms | 102.9 ms | 909 ms |

### Build time, Rust programs

Apple M3 Ultra, empty cache. The last column is `cargo build --release` for the crate and all its dependencies.

| Program | Flint | One file, `rustc -O3` | Public crate |
|---|---:|---:|---:|
| Safetensors reader | 34.5 ms | 219 ms | 8.59 s (`safetensors`) |
| Tokenizer | 41.8 ms | 207 to 230 ms | 8.59 s (`tiktoken-rs`) |
| Grammar masks | 46.5 ms | 215 ms | 9.21 s (`llguidance`) |

These Flint programs now import more library code than in the earlier version of this page. Their build time increased by 13 to 20 ms.

### Build again, Fannkuch

Apple M3 Ultra.

| Step | Flint | Blood |
|---|---:|---:|
| Build again with no change | 3.5 ms | 14.7 ms |
| Check with an empty cache | 4.2 ms | 84.8 ms |
| Change one line, then build | 4.6 ms | 152 ms |

### Run time, C programs

Apple M3 Ultra.

| Program | Flint | C | Blood | C library |
|---|---:|---:|---:|---|
| Fannkuch, N = 10 | 78.6 ms | 151.3 ms | 148.4 ms | |
| Binary trees, with an arena | 23.3 ms | 44.6 ms | 47.9 ms | |
| PNG decode, 4K screen image | 56.0 ms | 95.8 ms | 68.4 ms | libpng |
| PNG decode, 4K photo | 186.9 ms | 320.1 ms | 150.9 ms | libpng |
| DEFLATE decode, 62 MB | 35.1 ms | 48.4 ms | 36.0 ms | libdeflate |
| Brotli decode, 62 MB | 33.3 ms | 45.7 ms | | libbrotlidec |
| Zstandard decode, 62 MB | 24.3 ms | 24.2 ms | | libzstd |
| LZ4 decode, 123 MB | 28.1 ms | 26.5 ms | 29.6 ms | liblz4 |
| JPEG decode, 4K, 4:2:0 | 306.6 ms | 164.9 ms | | libjpeg-turbo |

The JPEG test decodes one image 10 times. The two JPEG decoders do not give the same pixel values. For all other tests, the outputs are equal.

### Rust programs

Apple M3 Ultra.

| Program | Flint | Public crate | Flint compared with one Rust file |
|---|---:|---:|---|
| Safetensors, read a header | 11.3 ms | 56.9 ms | 1.38 times as fast |
| Tokenizer, a book | 54.6 ms | 317 ms | 0.70 times as fast |
| Tokenizer, source code | 49.3 ms | 427 ms | 0.77 times as fast |
| Grammar masks | 4.3 ms | 22.8 ms | 2.14 times as fast |

### Tokenizer

Apple M3 Ultra, one thread, `cl100k_base`. Each time is the median of 20 runs. "Encode" does not include the time to load the vocabulary.

| Text | Time | Flint | `tiktoken-rs` | One Rust file |
|---|---|---:|---:|---:|
| Book, 3.2 MiB | Whole process | 54.6 ms | 317 ms | 38.0 ms |
| | Encode | 28.8 ms | 282 ms | 24.3 ms |
| Source code, 3.5 MiB | Whole process | 49.3 ms | 427 ms | 37.9 ms |
| | Encode | 23.8 ms | 391 ms | 24.0 ms |
| Words of 1,000 letters, 0.2 MiB | Whole process | 104.8 ms | 75.0 ms | 61.5 ms |
| | Encode | 78.8 ms | 41.3 ms | 47.7 ms |

- The book is "War and Peace" in English. The source code is the Rust code of the Flint compiler.
- **Flint is slower than the crate for very long words.** In all three programs, the time for one word increases with the square of its length. Text that people write does not usually have such words. Encoded data can have them.
- Flint uses more time than the Rust file to load the vocabulary: approximately 26 ms, compared with 14 ms.
- The Rust file divides text into words with simpler rules. For the book, it gives 793,998 tokens, and the other two programs give 780,489. Thus its times are only an approximate comparison.

### Run time on x86-64

AMD EPYC (Genoa, Zen 4) with Linux.

| Program | Flint | C or Rust | Blood |
|---|---:|---:|---:|
| Search 105 MB of text | 9.4 ms | 18.2 ms (ripgrep) | |
| DEFLATE decode, Canterbury files | 108.8 ms | 149.5 ms (libdeflate) | 99.6 ms |
| PNG decode, Kodak photos | 841 ms | 1,779 ms (libpng) | 1,139 ms |
| LZ4 decode, Silesia files | 578 ms | 586 ms (liblz4) | 592 ms |
| Brotli decode | 55.2 ms | 64.6 ms (libbrotlidec) | 48.1 ms |
| Zstandard decode | 47.4 ms | 37.5 ms (libzstd) | 36.8 ms |
| JPEG decode | 409 ms | 180 ms (libjpeg-turbo) | 151 ms |

### Vector width on x86-64

AMD EPYC (Genoa, Zen 4) with Linux.

| Build | Time | Compared with one element at a time |
|---|---:|---:|
| One element at a time | 31.24 ms | 1.0 |
| `--simd sse2` | 4.03 ms | 7.8 times as fast |
| `--simd avx2` | 1.85 ms | 16.9 times as fast |
| `--simd avx512` | 1.33 ms | 23.5 times as fast |
