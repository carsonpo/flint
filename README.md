# Flint

Flint is a direct-to-native and WebAssembly systems language built for **instant compile times**, **agent-friendly syntax**, **memory safety without borrow-checker lifetimes** (Mutable Value Semantics + linear struct-owned `Buf<T>`), **explicit effects**, and **optional Tier-2 formal verification** (`requires`/`ensures`/`invariant`/`decreases` checked by an embedded WP + Presburger/Omega kernel).

The compiler is written in zero-dependency Rust (`edition = "2024"`, `#![forbid(unsafe_code)]`) with direct binary emitters — no LLVM, no `clang`, no `ld`, and no `codesign`:
- **macOS ARM64 (`--target arm64`)**: direct ARM64 + scalar FP (`f32`/`f64`) + NEON (`u8x16`/`f32x4`) Mach-O emitter with embedded SHA-256 ad-hoc code signing.
- **WebAssembly (`--target wasm32`)**: direct WASM 1.0 + FP (`f32`/`f64`) + SIMD128 (`u8x16`/`f32x4`) binary emitter + `.mjs`/`.d.ts` glue.
- **Linux x86-64 (`--target x86_64-linux`)**: direct ELF64 emitter with graph-coloring regalloc, SSE2, VEX AVX2 + FMA3 (`f32x8`/`f64x4`/`u8x32`), EVEX AVX-512 (`f32x16`/`f64x8`/`u8x64`), and `DT_NEEDED` dynamic imports *(verified via `objdump`; see live Linux execution caveat in [docs/BENCHMARKS.md](docs/BENCHMARKS.md))*.
- **Linux ARM64 (`--target arm64-linux`)**: the ARM64 code generator with an ELF64 writer and dynamic imports from the C library (programs only).
- **Windows x86-64 (`--target x86_64-windows`)**: direct PE32+ emitter with the Microsoft x64 convention at each call to C, import tables by DLL, and unwind tables *(run under Wine; see [docs/LIMITS.md](docs/LIMITS.md#windows))*.

---

## Quickstart

Build the compiler once:

```bash
cargo build --release
export PATH="$PWD/target/release:$PATH"
```

Compile, check, test, and audit Flint programs:

```bash
# Typecheck + effect check + Tier-1 bounds + Tier-2 formal proofs
flint check examples/fscan.fl
flint check --json examples/bad_bounds.fl

# Run built-in `test "..."` blocks on ARM64 or WASM32 (Node.js)
flint test examples/std_test.fl --target arm64
flint test packages/tokenizer/tests.fl --target arm64
flint test packages/tokenizer/tests.fl --target wasm32

# Build native ARM64 Mach-O or WASM32 binary with per-phase timings
flint build examples/bench_tokenizer.fl --timings -o /tmp/bench_tok
flint build examples/mote_kernel.fl --target wasm32 -o /tmp/mote.wasm

# Profile live binaries (auto-looping short CLIs + ASCII flamegraph + causal compiler diagnostics)
flint profile examples/bench_safetensors.fl -- /tmp/model.safetensors
flint profile --folded examples/bench_tokenizer.fl -- /tmp/bundle.bin > /tmp/tok.folded

# Inspect 3-way bounds & safety audit, per-fn perf diagnostics, ARM64 asm, or formal proof VCs
flint explain --assumptions examples/bench_tokenizer.fl
flint explain --perf examples/bench_tokenizer.fl
flint explain --asm examples/fscan.fl
flint explain --proof examples/verified_algorithms.fl
```

Run all the compiler tests:

```bash
cargo clippy --all-targets -- -D warnings
cargo test --release --workspace
```

---

## Documentation

The documentation is at **[flintlang.sh](https://flintlang.sh)**. Its source is in [`docs/`](docs/).

- **[docs/LANGUAGE.md](docs/LANGUAGE.md)** — Complete language & CLI reference designed so engineers and LLM agents can write idiomatic, zero-`Unsafe` Flint code out of the box (types, `linear struct`, `Buf<T>`, `Borrow`/`inout`/`move`, effects, Tier-1 bounds rules, Tier-2 `omega` proofs, SIMD, `scope`/`spawn`, and diagnostic codes).
- **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** — Full measured compile-time and safe-vs-safe runtime comparison against official C/C++/Rust/Blood baselines, 3-way safety audit (`statically eliminated` / `runtime-guarded` / `Unsafe`), verification posture, and honest limitations.

---

## Snapshot of Real-World Benchmarks (Apple Silicon ARM64, `rustc 1.89.0`)

All numbers below are idle-CPU, whole-process wall & in-process kernel measurements on the same machine, same datasets, with **100% bit-for-bit exact token/bitmask/checksum parity** across **Official Rust Crates (`cargo --release`)**, **Hand-Written Rust (`rustc -O3`)**, and **Flint** (with the predictable, heuristic-free compiler floor):

| Workload | Official Crate Cold Build (`cargo --release --offline`) | Hand-Written `rustc -O3` Build | **Flint Cold Build (`--no-cache`)** | Official Crate Kernel | Hand-Written Rust `-O3` Kernel | **Flint Kernel** | Audit (`static / rt / unsafe`) |
|---|---:|---:|---:|---:|---:|---:|:---:|
| **Safetensors** *(640 tensors × 200 parses + 100k lookups)* | **`safetensors 0.4.5`**: 4,887 ms *(13 crates)* | 215.7 ms | **11.1 ms** *(440× / 19×)* | 50.91 ms | 12.68 ms | **8.54 ms** *(6.0× / 1.49× faster)* | `44 / 174 / 0` |
| **Tokenizer 2k** *(`cl100k_base`, 3.98 MiB)* | **`tiktoken-rs 0.6.0`**: 4,832 ms *(23 crates)* | 199.6–232.9 ms | **17.1 ms** *(282× / 12–14×)* | 459.37 ms | 64.75 ms `HashMap` / 24.55 ms `FastBpe` | **21.41 ms** *(21.5× / 1.15× faster)* | `125 / 173 / 0` |
| **Tokenizer 100k** *(real `cl100k_base`, 3.5 MiB of Rust source, `tools/bench_tokenizer.py`)* | *(same bin)* | *(same bin)* | **16.5 ms** | 391.1 ms | 24.0 ms `FastBpe` | **23.8 ms** *(16.5× / 1.01× faster)* | `125 / 173 / 0` |
| **Grammar Mask Gen** *(11,200 masks, 2,049 tok)* | **`llguidance 1.11.0`**: 8,707 ms *(35 crates)* | 225.3 ms | **22.0 ms** *(396× / 10×)* | 15.78 ms | 4.84 ms | **0.79 ms** *(20.0× / 6.1× faster)* | `50 / 187 / 2` |
| **FP32 + NEON `f32x4` ML** *(RMSNorm + 512×4096 MatVec)* | *(standalone kernel)* | 128.8 ms | **4.74 ms** *(27.2×)* | — | 16.32 ms scalar / 0.99 ms 16-acc SIMD | **23.88 ms** scalar *(0-ULP exact)* / **2.05 ms** `f32x4` *(11.7× over scalar)* | `19 / 2 / 0` |

Warm incremental `flint check` / `flint build` hits return in **~3.45 ms** whole-process (**0.59–0.71 ms** in-process, byte-identical to `--no-cache`). See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for full algorithmic & scope comparisons.

Reproduce anytime with:

```bash
python3 tools/bench_realworld.py
(cd benchmarks/rust_crates && cargo build --release)
```

---

## Repository Layout

| Path | Contents |
|---|---|
| `crates/flint-core` | Spans, structured diagnostics (`F101..F401`), JSON output, embedded SHA-256 |
| `crates/flint-syntax` | Lexer, parser, AST, `use` module & package loader (`flint.toml`) |
| `crates/flint-check` | Type checker, Mutable Value Semantics (`Borrow`/`inout`/`move`), linear checker, effect checker, Tier-1 range/bounds prover & 3-way audit |
| `crates/flint-proof` | Tier-2 WP verification-condition generator + bounded integer overflow/underflow + `omega` LIA/Presburger solver + proof cache |
| `crates/flint-ir` | Typed SSA IR, dead-function pruner, predictable bottom-up inliner (`@inline`/`@noinline` + tiny leaves), SROA, slot copy-prop, constant folding, DCE, unboxed 3-word `Buf<T>` lowering |
| `crates/flint-arm64` | Direct ARM64 + FP (`f32`/`f64`) + NEON (`u8x16`/`f32x4`) encoder, flat `u64`-bitset liveness & interference-coloring GPR/FP regalloc, per-function codegen diagnostics, Mach-O + `LC_SYMTAB` + ad-hoc SHA-256 signer |
| `crates/flint-wasm` | Direct WASM 1.0 + FP (`f32`/`f64`) + SIMD128 (`u8x16`/`f32x4`) encoder + `.mjs`/`.d.ts` glue |
| `crates/flint-x86_64` | Direct Linux x86-64 ELF64 encoder with interference-coloring GPR/SIMD regalloc, SSE2, VEX AVX2 + FMA3 (`ymm0..15`), and EVEX AVX-512 (`zmm0..31`, `k1..7`) |
| `crates/flint` | CLI (`check`, `test`, `build`, `profile`, `explain`, `bench`) + integration, differential fuzzing, and mechanical prover mutation tests |
| `std/` | Standard library (`vec.fl`, `bytes.fl`, `map.fl`, `json.fl`, `utf8.fl`, `base64.fl`, `hash.fl`, `mem.fl`) — 0 `provide { Unsafe }` blocks across `vec`/`bytes`/`map` |
| `packages/` | Standalone first-party packages: `tokenizer/` (CoreBPE + Unicode 15.1 regex), `grammar/` (TokTrie + PDA/FSM + JSON Schema), `safetensors/` |
| `examples/` | Verified algorithms, `fscan`, `mote_kernel`, `cubin_server`, `bench_fp_simd`, `avx_kernels`, benchmarks, and negative-control test cases |
| `benchmarks/` | Official crates.io Rust baselines (`rust_crates/`) and 7 zero-`Unsafe` Blood-suite benchmarks (`blood_suite/`: `clbg`, `json`, `lz4`, `zlib`, `png`, `grep`) |
| `tools/` | Reproducible benchmark harnesses (`bench_realworld.py`, `bench_all.py`) |

## License

[MIT](LICENSE)
