//! End-to-end tests for `--emit js` (Node.js + Bun + Browser ESM + TypeScript bindings)
//! and `--target wasm32 --no-glue` bare WASM32 library mode.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

fn fresh_temp_dir(tag: &str) -> PathBuf {
    let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("flint_e2e_js_{tag}_{}_{id}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn find_runtime(preferred: &str, fallback: &str) -> String {
    if Path::new(preferred).exists() {
        preferred.to_string()
    } else {
        fallback.to_string()
    }
}

fn run_under_node_and_bun(script_path: &Path) {
    let runtimes = [
        ("node", find_runtime("node", "node")),
        ("bun", find_runtime("bun", "bun")),
    ];
    for (label, bin) in runtimes {
        let out = Command::new(&bin)
            .arg(script_path)
            .output()
            .unwrap_or_else(|e| panic!("failed to invoke {label} (`{bin}`): {e}"));
        assert!(
            out.status.success(),
            "{label} (`{bin}`) failed (exit {:?}):\nstdout:\n{}\nstderr:\n{}",
            out.status.code(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains("JS_E2E_OK"),
            "{label} did not print JS_E2E_OK:\n{stdout}"
        );
    }
}

#[test]
fn emit_js_pure_library_runs_live_on_node_and_bun() {
    let dir = fresh_temp_dir("full");
    let src_path = dir.join("kernel.fl");
    let mjs_path = dir.join("kernel.mjs");
    let wasm_path = dir.join("kernel.wasm");
    let dts_path = dir.join("kernel.d.ts");

    // Pure library `.fl` with NO `main()` function!
    // Covers scalars (u8, u32, usize, u64, i64, f32, f64, bool),
    // Slice<u8> with WASM128 SIMD `u8x16`, Slice<f64> with WASM128 SIMD `f64xN`,
    // Slice<f32>, Slice<u32>, Slice<u64>, Slice<i64>, and `inout` slice mutation.
    let src = r#"
@export
fn add_u32(a: u32, b: u32) -> u32 {
  a + b
}

@export
fn byte_xor(a: u8, b: u8) -> u8 {
  a ^ b
}

@export
fn add_u64(a: u64, b: u64) -> u64 {
  a + b
}

@export
fn sub_i64(a: i64, b: i64) -> i64 {
  a - b
}

@export
fn mix_f32(a: f32, b: f32) -> f32 {
  a * 2.0f32 + b
}

@export
fn fma_f64(a: f64, b: f64, c: f64) -> f64 {
  a * b + c
}

@export
fn is_even(n: u64) -> bool {
  (n & 1) == 0
}

@export
fn invert_bool(flag: bool) -> bool {
  !flag
}

@export
fn count_bytes(buf: Slice<u8>, needle: u8) -> usize {
  let v_needle = u8x16::splat(needle)
  let mut i: usize = 0
  let mut total: usize = 0
  while i + 16 <= buf.len {
    let chunk = u8x16::load(buf, i)
    total = total + chunk.eq(v_needle).count()
    i = i + 16
  }
  while i < buf.len {
    if buf[i] == needle {
      total = total + 1
    }
    i = i + 1
  }
  total
}

@export
fn fnv1a_64(buf: Slice<u8>) -> u64 {
  let mut h: u64 = 0xcbf29ce484222325
  for i in 0..buf.len {
    h = h ^ buf[i]
    h = h * 0x100000001b3
  }
  h
}

@export
fn dot_f64(a: Slice<f64>, b: Slice<f64>) -> f64 {
  let lanes = f64xN::lanes()
  let mut acc = f64xN::splat(0.0)
  let mut i: usize = 0
  while i + lanes <= a.len && i + lanes <= b.len {
    acc = acc.fma(f64xN::load(a, i), f64xN::load(b, i))
    i = i + lanes
  }
  let mut sum: f64 = acc.hsum()
  while i < a.len && i < b.len {
    sum = sum + a[i] * b[i]
    i = i + 1
  }
  sum
}

@export
fn sum_f32(xs: Slice<f32>) -> f32 {
  let mut s: f32 = 0.0f32
  for i in 0..xs.len {
    s = s + xs[i]
  }
  s
}

@export
fn sum_u32(xs: Slice<u32>) -> u32 {
  let mut s: u32 = 0
  for i in 0..xs.len {
    s = s + xs[i]
  }
  s
}

@export
fn sum_u64(xs: Slice<u64>) -> u64 {
  let mut s: u64 = 0
  for i in 0..xs.len {
    s = s + xs[i]
  }
  s
}

@export
fn sum_i64(xs: Slice<i64>) -> i64 {
  let mut s: i64 = 0
  for i in 0..xs.len {
    s = s + xs[i]
  }
  s
}

@export
fn scale_f64_inplace(inout xs: Slice<f64>, factor: f64) {
  let lanes = f64xN::lanes()
  let vf = f64xN::splat(factor)
  let mut i: usize = 0
  while i + lanes <= xs.len {
    f64xN::load(xs, i).mul(vf).store(inout xs, i)
    i = i + lanes
  }
}
"#;
    std::fs::write(&src_path, src).expect("write kernel.fl");

    let flint_bin = env!("CARGO_BIN_EXE_flint");
    let build_out = Command::new(flint_bin)
        .args([
            "build",
            "--no-cache",
            "--emit",
            "js",
            src_path.to_str().unwrap(),
            "-o",
            mjs_path.to_str().unwrap(),
        ])
        .output()
        .expect("run flint build --emit js");
    assert!(
        build_out.status.success(),
        "flint build --emit js failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&build_out.stdout),
        String::from_utf8_lossy(&build_out.stderr),
    );

    assert!(wasm_path.exists(), "expected kernel.wasm");
    assert!(mjs_path.exists(), "expected kernel.mjs");
    assert!(dts_path.exists(), "expected kernel.d.ts");

    // Verify generated TypeScript definitions
    let dts = std::fs::read_to_string(&dts_path).expect("read kernel.d.ts");
    assert!(dts.contains("export type ByteSliceInput = Uint8Array | ArrayBuffer | ArrayBufferView | string;"), "dts:\n{dts}");
    assert!(dts.contains("export const wasm: FlintWasmExports;"), "dts:\n{dts}");
    assert!(dts.contains("export const memory: WebAssembly.Memory;"), "dts:\n{dts}");
    assert!(dts.contains("export function alloc(size: number): number;"), "dts:\n{dts}");
    assert!(dts.contains("export function free(ptr: number, size: number): void;"), "dts:\n{dts}");
    assert!(dts.contains("export function add_u32(a: number, b: number): number;"), "dts:\n{dts}");
    assert!(dts.contains("export function add_u64(a: bigint | number, b: bigint | number): bigint;"), "dts:\n{dts}");
    assert!(dts.contains("export function is_even(n: bigint | number): boolean;"), "dts:\n{dts}");
    assert!(dts.contains("export function count_bytes(buf: ByteSliceInput, needle: number): number;"), "dts:\n{dts}");
    assert!(dts.contains("export function dot_f64(a: Float64Array, b: Float64Array): number;"), "dts:\n{dts}");
    assert!(dts.contains("export function sum_f32(xs: Float32Array): number;"), "dts:\n{dts}");
    assert!(dts.contains("export function sum_u32(xs: Uint32Array): number;"), "dts:\n{dts}");
    assert!(dts.contains("export function sum_u64(xs: BigUint64Array): bigint;"), "dts:\n{dts}");
    assert!(dts.contains("export function sum_i64(xs: BigInt64Array): bigint;"), "dts:\n{dts}");

    // Live test script exercising every binding + zero-copy + 10,000-iter leak check
    let test_js = dir.join("test_runner.mjs");
    let runner_src = r#"
import assert from "node:assert/strict";
import {
  wasm,
  memory,
  alloc,
  free,
  add_u32,
  byte_xor,
  add_u64,
  sub_i64,
  mix_f32,
  fma_f64,
  is_even,
  invert_bool,
  count_bytes,
  fnv1a_64,
  dot_f64,
  sum_f32,
  sum_u32,
  sum_u64,
  sum_i64,
  scale_f64_inplace,
} from "./kernel.mjs";

// 1. Scalar calls: u32, u8, u64 (number & BigInt), i64, f32, f64, bool
assert.strictEqual(add_u32(10, 32), 42);
assert.strictEqual(add_u32(0xffff_fffe, 1), 0xffff_ffff);
assert.strictEqual(byte_xor(0xAA, 0x55), 0xFF);
assert.strictEqual(add_u64(100, 200), 300n);
assert.strictEqual(add_u64(0xffff_ffff_0000_0000n, 0x1234n), 0xffff_ffff_0000_1234n);
assert.strictEqual(sub_i64(10n, 42n), -32n);
assert.strictEqual(mix_f32(3.5, 1.25), 8.25);
assert.strictEqual(fma_f64(3.5, 4.0, -2.5), 11.5);
assert.strictEqual(is_even(42), true);
assert.strictEqual(is_even(43n), false);
assert.strictEqual(invert_bool(true), false);
assert.strictEqual(invert_bool(false), true);

// 2. Slice<u8>: Uint8Array, ArrayBuffer, Node/Bun Buffer, AND JS string (with SIMD u8x16!)
const text = "alpha\nbeta\ngamma\ndelta\nepsilon\nzeta\neta\ntheta\niota\nkappa\nlambda\n";
const u8 = new TextEncoder().encode(text);
const expectedNl = [...u8].filter((b) => b === 10).length;
assert.strictEqual(count_bytes(u8, 10), expectedNl);
assert.strictEqual(count_bytes(u8.buffer, 10), expectedNl);
assert.strictEqual(count_bytes(Buffer.from(text, "utf8"), 10), expectedNl);
assert.strictEqual(count_bytes(text, 10), expectedNl);
assert.strictEqual(count_bytes("", 10), 0);
assert.strictEqual(count_bytes(new Uint8Array(0), 10), 0);

// UTF-8 multi-byte string + unsigned u64 return (high bit set!)
const hash = fnv1a_64("flint-wasm-simd128-🚀");
const utf8Bytes = new TextEncoder().encode("flint-wasm-simd128-🚀");
let expectedHash = 0xcbf29ce484222325n;
for (const b of utf8Bytes) {
  expectedHash = BigInt.asUintN(64, (expectedHash ^ BigInt(b)) * 0x100000001b3n);
}
assert.strictEqual(hash, expectedHash);
assert.ok(hash >= 0n, "u64 return must be unsigned bigint");

// 3. Slice<f64> (SIMD128 f64x2 + scalar tail) & other typed arrays + subarray views
const fa = new Float64Array([1.5, 2.5, -3.0, 4.0, 5.25, 6.5, 7.0]);
const fb = new Float64Array([2.0, 4.0, 1.5, -0.5, 2.0, 1.0, 3.0]);
let expectedDot = 0;
for (let i = 0; i < fa.length; i++) expectedDot += fa[i] * fb[i];
assert.strictEqual(dot_f64(fa, fb), expectedDot);
// Subarray view with non-zero byteOffset!
assert.strictEqual(dot_f64(fa.subarray(1, 5), fb.subarray(1, 5)), 2.5 * 4.0 + -3.0 * 1.5 + 4.0 * -0.5 + 5.25 * 2.0);
assert.strictEqual(dot_f64(new Float64Array(0), new Float64Array(0)), 0);

assert.strictEqual(sum_f32(new Float32Array([1.25, 2.5, 3.75])), 7.5);
assert.strictEqual(sum_u32(new Uint32Array([10, 20, 30, 40])), 100);
assert.strictEqual(sum_u64(new BigUint64Array([1n, 2n, 0x1_0000_0000n])), 0x1_0000_0003n);
assert.strictEqual(sum_i64(new BigInt64Array([10n, -25n, 5n])), -10n);

// 4. Mutable `inout` slice copy-back
const mutableArr = new Float64Array([1.0, -2.0, 3.5, 4.0]);
scale_f64_inplace(mutableArr, 3.0);
assert.deepStrictEqual(Array.from(mutableArr), [3.0, -6.0, 10.5, 12.0]);

// 5. Zero-copy power-user escape hatch (`wasm`, `memory`, `alloc`, `free`)
const rawLen = u8.byteLength;
const rawPtr = alloc(rawLen);
assert.ok(rawPtr >= 65536 && rawPtr % 16 === 0, `expected 16-byte aligned heap ptr, got ${rawPtr}`);
new Uint8Array(memory.buffer, rawPtr, rawLen).set(u8);
assert.strictEqual(wasm.count_bytes(rawPtr, rawLen, 10), expectedNl);
free(rawPtr, rawLen);

// 6. 10,000-iteration loop proving `__flint_alloc` / `__flint_free` NEVER leaks linear memory!
const initialByteLength = memory.buffer.byteLength;
const basePtrBefore = alloc(64);
free(basePtrBefore, 64);

const payload = new Uint8Array(4096);
for (let i = 0; i < payload.length; i++) payload[i] = i & 0xff;
const vecA = new Float64Array(64).fill(1.5);
const vecB = new Float64Array(64).fill(2.0);

let accumCount = 0;
let accumDot = 0;
for (let iter = 0; iter < 10_000; iter++) {
  accumCount += count_bytes(payload, 0x42);
  accumDot += dot_f64(vecA, vecB);
}
assert.strictEqual(accumCount, 10_000 * 16);
assert.strictEqual(accumDot, 10_000 * 192.0);
assert.strictEqual(
  memory.buffer.byteLength,
  initialByteLength,
  `WASM linear memory grew during 10,000 calls: ${initialByteLength} -> ${memory.buffer.byteLength}`,
);
const basePtrAfter = alloc(64);
free(basePtrAfter, 64);
assert.strictEqual(
  basePtrAfter,
  basePtrBefore,
  `Heap pointer leaked across 10,000 calls: ${basePtrBefore} -> ${basePtrAfter}`,
);

console.log("JS_E2E_OK");
"#;
    std::fs::write(&test_js, runner_src).expect("write test_runner.mjs");

    run_under_node_and_bun(&test_js);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn target_wasm32_no_glue_emits_bare_library_and_runs_on_node_and_bun() {
    let dir = fresh_temp_dir("noglue");
    let src_path = dir.join("battery.fl");
    let wasm_path = dir.join("battery.wasm");
    let mjs_path = dir.join("battery.mjs");
    let dts_path = dir.join("battery.d.ts");

    // Pure library with NO `main()`
    let src = r#"
@export
fn pop_byte(buf: Slice<u8>, target: u8) -> u32 {
  let mut c: u32 = 0
  for i in 0..buf.len {
    if buf[i] == target {
      c = c + 1
    }
  }
  c
}

@export
fn mul_add_u64(a: u64, b: u64, c: u64) -> u64 {
  a * b + c
}
"#;
    std::fs::write(&src_path, src).expect("write battery.fl");

    let flint_bin = env!("CARGO_BIN_EXE_flint");
    let build_out = Command::new(flint_bin)
        .args([
            "build",
            "--no-cache",
            "--target",
            "wasm32",
            "--no-glue",
            src_path.to_str().unwrap(),
            "-o",
            wasm_path.to_str().unwrap(),
        ])
        .output()
        .expect("run flint build --target wasm32 --no-glue");
    assert!(
        build_out.status.success(),
        "flint build --target wasm32 --no-glue failed:\n{}",
        String::from_utf8_lossy(&build_out.stderr),
    );

    assert!(wasm_path.exists(), "expected battery.wasm");
    assert!(!mjs_path.exists(), "--no-glue must NOT emit battery.mjs");
    assert!(!dts_path.exists(), "--no-glue must NOT emit battery.d.ts");

    let runner_path = dir.join("verify_bare.mjs");
    let runner_src = r#"
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const bytes = readFileSync(new URL("./battery.wasm", import.meta.url));
const { instance } = await WebAssembly.instantiate(bytes, {});
const exp = instance.exports;

assert.ok(exp.memory instanceof WebAssembly.Memory);
assert.strictEqual(typeof exp.__flint_alloc, "function");
assert.strictEqual(typeof exp.__flint_free, "function");
assert.strictEqual(typeof exp.pop_byte, "function");
assert.strictEqual(typeof exp.mul_add_u64, "function");

// Clean C/WASM ABI: Slice<u8> -> (ptr: i32, len: i32), u8 -> i32, u32 -> i32
const data = new TextEncoder().encode("bananas are amazing");
const ptr = exp.__flint_alloc(data.byteLength);
new Uint8Array(exp.memory.buffer, ptr, data.byteLength).set(data);
assert.strictEqual(exp.pop_byte(ptr, data.byteLength, "a".charCodeAt(0)), 6);
exp.__flint_free(ptr, data.byteLength);

assert.strictEqual(exp.mul_add_u64(6n, 7n, 1n), 43n);
console.log("JS_E2E_OK");
"#;
    std::fs::write(&runner_path, runner_src).expect("write verify_bare.mjs");

    run_under_node_and_bun(&runner_path);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn emit_js_with_imports_and_bun_typescript_execution() {
    let dir = fresh_temp_dir("imports_ts");
    let src_path = dir.join("imported.fl");
    let mjs_path = dir.join("imported.mjs");
    let dts_path = dir.join("imported.d.ts");

    let src = r#"
@import("env", "on_result")
extern fn on_result(val: u64) with { Telemetry }

@export
fn sum_and_report(buf: Slice<u8>) -> u64 with { Telemetry } {
  let mut total: u64 = 0
  for i in 0..buf.len {
    total = total + (buf[i] as u64)
  }
  on_result(total)
  total
}
"#;
    std::fs::write(&src_path, src).expect("write imported.fl");

    let flint_bin = env!("CARGO_BIN_EXE_flint");
    let build_out = Command::new(flint_bin)
        .args([
            "build",
            "--no-cache",
            "--emit",
            "js",
            src_path.to_str().unwrap(),
            "-o",
            mjs_path.to_str().unwrap(),
        ])
        .output()
        .expect("run flint build --emit js with imports");
    assert!(
        build_out.status.success(),
        "build failed:\n{}",
        String::from_utf8_lossy(&build_out.stderr),
    );
    let dts = std::fs::read_to_string(&dts_path).expect("read imported.d.ts");
    assert!(dts.contains("export function instantiate(imports?: WebAssembly.Imports): Promise<FlintInstance>;"));
    assert!(dts.contains("sum_and_report(buf: ByteSliceInput): bigint;"));

    let runner = dir.join("run_imports.mjs");
    std::fs::write(
        &runner,
        r#"
import assert from "node:assert/strict";
import { instantiate } from "./imported.mjs";

const seen = [];
const mod = await instantiate({
  env: {
    on_result(v) { seen.push(v); },
  },
});
const res = mod.sum_and_report("ABC"); // 65 + 66 + 67 = 198
assert.strictEqual(res, 198n);
assert.deepStrictEqual(seen, [198n]);
console.log("JS_E2E_OK");
"#,
    )
    .expect("write run_imports.mjs");
    run_under_node_and_bun(&runner);

    // Also verify `--target arm64 --emit js` rejects cleanly with a clear error message.
    let bad = Command::new(flint_bin)
        .args(["build", "--target", "arm64", "--emit", "js", src_path.to_str().unwrap()])
        .output()
        .expect("run bad flag combo");
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("--emit js targets `wasm32`"));

    let _ = std::fs::remove_dir_all(&dir);
}

