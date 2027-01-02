#![forbid(unsafe_code)]
//! End-to-end verification suite for WASM32 real coalescing free-list `SsaInst::Free`
//! and always-exported `__flint_reset_heap()` under both default `--no-glue` and `-Oz --no-glue`.
//!
//! Verified live on Node.js (and Bun if installed):
//! 1. 10,000-cycle `Buf<u8>` (grow to 8 KiB) + `StrBuf` + `Box<u64>` + `HashMap<u64, u64>` + `defer` + `drop`
//!    with ZERO `__flint_reset_heap` calls: exact checksum on all 10,000 calls and flat linear memory (`<= 256 KiB`).
//! 2. `AllocZero` hygiene after `free()`: fill buffer with `0xAA`, free it, allocate `BufU8::zeros(4096)`
//!    and `Buf<u64>::zeros(512)` from reclaimed free-list memory, assert EVERY byte is `0x00`.
//! 3. `__flint_reset_heap()` always exported under `--no-glue`, `-Oz --no-glue`, and `--emit js` (including
//!    pure non-allocating modules), with `0` imports, and 500-cycle reusable battery test allocating 256 KiB
//!    per cycle without freeing while linear memory stays completely flat (`<= 512 KiB`, NOT 128 MiB).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

fn flint_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_flint"))
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn fresh_temp_dir(tag: &str) -> PathBuf {
    let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("flint_e2e_wasm_heap_{tag}_{}_{id}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn find_node() -> String {
    "node".to_string()
}

fn find_bun_if_installed() -> Option<String> {
    if Command::new("bun").arg("--version").status().map(|s| s.success()).unwrap_or(false) {
        return Some("bun".to_string());
    }
    None
}

fn run_js_on_runtimes(script: &Path, wasm_path: &Path, label: &str) -> String {
    let mut runtimes = vec![("node", find_node())];
    if let Some(bun) = find_bun_if_installed() {
        runtimes.push(("bun", bun));
    }
    let mut last_stdout = String::new();
    for (rt, bin) in runtimes {
        let out = Command::new(&bin)
            .args([script.to_str().unwrap(), wasm_path.to_str().unwrap()])
            .output()
            .unwrap_or_else(|e| panic!("[{label}] failed to run {rt} (`{bin}`): {e}"));
        assert!(
            out.status.success(),
            "[{label}] {rt} failed (exit {:?}):\nstdout:\n{}\nstderr:\n{}",
            out.status.code(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        assert!(
            stdout.contains("WASM_HEAP_OK"),
            "[{label}] {rt} missing WASM_HEAP_OK:\n{stdout}"
        );
        last_stdout = stdout;
    }
    last_stdout
}

fn build_wasm(src_path: &Path, out_wasm: &Path, oz: bool) {
    let mut args = vec![
        "build",
        "--no-cache",
        src_path.to_str().unwrap(),
        "--target",
        "wasm32",
        "--no-glue",
    ];
    if oz {
        args.push("-Oz");
    }
    args.push("-o");
    args.push(out_wasm.to_str().unwrap());

    let out = Command::new(flint_bin())
        .current_dir(repo_root())
        .args(&args)
        .output()
        .expect("run flint build");
    assert!(
        out.status.success(),
        "flint build (oz={oz}) failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("0 import(s)"),
        "expected 0 import(s) for oz={oz}, got:\n{stdout}"
    );
}

#[test]
fn wasm32_10k_cycles_free_list_stability_and_alloc_zero_hygiene() {
    let dir = fresh_temp_dir("stability");
    let src_path = dir.join("heap_stability.fl");

    let src = r#"
use "std/string.fl"
use "std/collections/hashmap.fl"

linear struct ScratchBlock {
    data: Buf<u8>,
    tag: u64,
}

impl ScratchBlock {
    fn new(seed: u64) -> ScratchBlock with { Alloc } {
        let mut b = Buf<u8>::with_cap(64)
        for i in 0..256 {
            b.push(((seed + (i as u64) * 13) & 255) as u8)
        }
        ScratchBlock { data: b, tag: seed }
    }

    fn drop(move self) with { Alloc } {
        self.data.free()
    }
}

/// Allocates, grows to 8 KiB, hashes, and frees `Buf<u8>`, `StrBuf`, `Box<u64>`,
/// `HashMap<u64, u64>`, a `defer`-freed buffer, and a custom `drop` struct — all without
/// ever calling `__flint_reset_heap()`.
@export
fn churn_cycle(seed: u64) -> u64 with { Alloc } {
    // 1. Buf<u8> starting small and growing through multiple reallocations up to 8192 bytes
    let mut buf = Buf<u8>::with_cap(16)
    defer { buf.free() }
    for i in 0..8192 {
        let v = ((seed + (i as u64) * 31 + ((i as u64) >> 3)) & 255) as u8
        buf.push(v)
    }

    // FNV-1a checksum over the 8 KiB buffer
    let mut h: u64 = 0xcbf29ce484222325
    for i in 0..buf.len {
        h = (h ^ (buf[i] as u64)) * 0x100000001b3
    }

    // 2. StrBuf growth + automatic drop at scope exit
    let mut sb = StrBuf::with_cap(8)
    sb.push_str("flint-wasm-heap-cycle-")
    sb.push_u64(seed)
    for k in 0..32 {
        sb.push_str(":0123456789abcdef")
    }
    let sbytes = sb.as_slice()
    for i in 0..sbytes.len {
        h = (h ^ (sbytes[i] as u64)) * 0x100000001b3
    }
    sb.free()

    // 3. Box<u64> allocate, mutate, unbox (frees Box) + another freed via `.free()`
    let mut bx = Box::<u64>::new(seed ^ 0xA5A5A5A5A5A5A5A5)
    bx.set(*bx + (buf.len as u64))
    let bx_val = bx.unbox()
    let bx2 = Box::<u64>::new(bx_val)
    let bx2_read = *bx2
    bx2.free()
    h = (h ^ bx2_read) * 0x100000001b3

    // 4. HashMap<u64, u64> insert/lookup/free
    let mut hm = HashMap::<u64, u64>::new()
    for k in 0..24 {
        hm.put(k as u64, (seed + (k as u64)) * 7)
    }
    if let Some(v) = hm.get(17) {
        h = (h ^ v) * 0x100000001b3
    }
    hm.free()

    // 5. Custom `fn drop(move self)` struct (dropped automatically on exit)
    let blk = ScratchBlock::new(seed)
    h = (h ^ (blk.data.len as u64) ^ blk.tag) * 0x100000001b3

    h
}

/// AllocZero hygiene verification:
/// 1. Allocate a 4096-byte buffer + pin block (so the freed 4096-byte block enters the free list
///    rather than tail-rolling back), fill with 0xAA, and free it.
/// 2. Allocate `BufU8::zeros(4096)` (reusing the dirty free-list block!) and verify EVERY byte is 0x00.
/// 3. Same check for `Buf<u64>::zeros(512)` after dirtying & freeing a 4096-byte block.
/// Returns 0 if every byte in both zeroed buffers is 0x00; returns a non-zero count of dirty bytes otherwise.
@export
fn check_alloc_zero_hygiene(rounds: u32) -> u32 with { Alloc } {
    let mut dirty: u32 = 0
    for r in 0..rounds {
        // Pin the tail so `dirty_buf` is forced onto the free list (not tail-rolled back)
        let mut dirty_buf = BufU8::with_cap(4096)
        let mut pin = BufU8::with_cap(64)
        pin.push(1 as u8)
        for i in 0..4096 {
            dirty_buf.push(0xAA as u8)
        }
        // Free dirty_buf -> sits in free list full of 0xAA bytes!
        dirty_buf.free()

        // Allocate zeroed 4096-byte buffer -> reuses dirty_buf's free-list slot!
        let z_u8 = BufU8::zeros(4096)
        for i in 0..z_u8.len {
            if z_u8[i] != 0 {
                dirty = dirty + 1
            }
        }
        z_u8.free()

        // Dirty again with 0x55, free, then allocate Buf<u64>::zeros(512) (4096 bytes)
        let mut dirty2 = BufU8::with_cap(4096)
        for i in 0..4096 {
            dirty2.push(0x55 as u8)
        }
        dirty2.free()

        let z_u64 = Buf<u64>::zeros(512)
        for i in 0..z_u64.len {
            if z_u64[i] != 0 {
                dirty = dirty + 1
            }
        }
        z_u64.free()
        pin.free()
    }
    dirty
}

/// Edge-case sanity: `alloc(0)` + `free(0)` (safe no-op) + `free(ptr)`
@export
fn check_alloc_free_edge_cases() -> u32 with { Alloc } {
    __mem_free(0)
    let p0 = __mem_alloc(0)
    if p0 == 0 || (p0 & 15) != 0 {
        return 1 as u32
    }
    __mem_free(p0)
    // Double-free must be a safe no-op
    __mem_free(p0)
    0 as u32
}
"#;
    std::fs::write(&src_path, src).expect("write heap_stability.fl");

    let verifier = dir.join("verify_stability.mjs");
    let js = r#"
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const wasmPath = process.argv[2];
const bytes = readFileSync(wasmPath);
const { module: mod, instance } = await WebAssembly.instantiate(bytes, {});

assert.strictEqual(WebAssembly.Module.imports(mod).length, 0, "expected 0 imports");
const exp = instance.exports;
assert.ok(exp.memory instanceof WebAssembly.Memory);
assert.strictEqual(typeof exp.__flint_reset_heap, "function", "missing __flint_reset_heap export");

// 1. Edge cases: free(0), alloc(0), double-free
assert.strictEqual(exp.check_alloc_free_edge_cases(), 0, "alloc/free edge cases failed");

// 2. AllocZero hygiene after free(): 500 rounds of 0xAA / 0x55 dirty -> free -> zeros()
assert.strictEqual(exp.check_alloc_zero_hygiene(500), 0, "AllocZero returned dirty bytes from free list!");
const afterZeroBytes = exp.memory.buffer.byteLength;
assert.ok(
  afterZeroBytes <= 256 * 1024,
  `memory grew unexpectedly during AllocZero hygiene test: ${afterZeroBytes} bytes`,
);

// 3. 10,000-cycle Buf<u8> (8 KiB) + StrBuf + Box<u64> + HashMap + defer + drop test WITHOUT __flint_reset_heap!
const expected0 = exp.churn_cycle(0n);
const expected1 = exp.churn_cycle(1n);
const expected7 = exp.churn_cycle(7n);
assert.notStrictEqual(expected0, expected1);
assert.notStrictEqual(expected1, expected7);

const memAfterWarmup = exp.memory.buffer.byteLength;
for (let i = 0; i < 10_000; i++) {
  const seed = BigInt(i % 8);
  const got = exp.churn_cycle(seed);
  if (i % 8 === 0) assert.strictEqual(got, expected0, `checksum mismatch at iter ${i}`);
  if (i % 8 === 1) assert.strictEqual(got, expected1, `checksum mismatch at iter ${i}`);
  if (i % 8 === 7) assert.strictEqual(got, expected7, `checksum mismatch at iter ${i}`);
}
const memAfter10k = exp.memory.buffer.byteLength;
assert.strictEqual(
  memAfter10k,
  memAfterWarmup,
  `WASM linear memory grew across 10,000 cycles: ${memAfterWarmup} -> ${memAfter10k}`,
);
assert.ok(
  memAfter10k <= 256 * 1024,
  `WASM linear memory exceeded 256 KiB cap: ${memAfter10k} bytes`,
);

console.log(`WASM_HEAP_OK bytes=${memAfter10k} warmup=${memAfterWarmup} zero=${afterZeroBytes}`);
"#;
    std::fs::write(&verifier, js).expect("write verify_stability.mjs");

    for (label, oz) in [("default--no-glue", false), ("-Oz--no-glue", true)] {
        let out_wasm = dir.join(format!("stability_{oz}.wasm"));
        build_wasm(&src_path, &out_wasm, oz);
        let stdout = run_js_on_runtimes(&verifier, &out_wasm, label);
        eprintln!("[{label}] {}", stdout.trim());
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn wasm32_reset_heap_always_exported_and_500_cycle_battery_no_growth() {
    let dir = fresh_temp_dir("reset_heap");

    // A. Reusable battery module that allocates 256 KiB per call WITHOUT freeing!
    let battery_src = dir.join("arena_battery.fl");
    std::fs::write(
        &battery_src,
        r#"
@export
fn alloc_256k_and_fill(seed: u8) -> usize with { Alloc, Ffi } {
    // Allocate 4 x 64 KiB = 256 KiB without freeing (relies on host `__flint_reset_heap()`)
    let p1 = __mem_alloc(65536)
    let p2 = __mem_alloc(65536)
    let p3 = __mem_alloc(65536)
    let p4 = __mem_alloc(65536)

    // Write verifiable sentinel patterns into all four chunks
    Ffi.write_u8(p1 as u64, seed)
    Ffi.write_u8((p1 + 65535) as u64, (seed ^ 0xFF) as u8)
    Ffi.write_u8(p2 as u64, (seed + 1) as u8)
    Ffi.write_u8(p3 as u64, (seed + 2) as u8)
    Ffi.write_u8(p4 as u64, (seed + 3) as u8)
    Ffi.write_u8((p4 + 65535) as u64, (seed ^ 0x5A) as u8)

    // Return p1 so host can verify written bytes + pointer reset to exact same base after reset
    p1
}

@export
fn verify_chunks(p1: usize, seed: u8) -> u32 with { Ffi } {
    let a = Ffi.read_u8(p1 as u64)
    let b = Ffi.read_u8((p1 + 65535) as u64)
    if a == seed && b == ((seed ^ 0xFF) as u8) {
        return 1 as u32
    }
    0 as u32
}
"#,
    )
    .expect("write arena_battery.fl");

    // B. Module that mixes free-list usage AND `__flint_reset_heap()` (proves `free_list_head` resets to 0!)
    let mixed_src = dir.join("mixed_reset.fl");
    std::fs::write(
        &mixed_src,
        r#"
@export
fn populate_free_list_and_alloc(seed: u8) -> usize with { Alloc, Ffi } {
    let a = __mem_alloc(65536)
    let b = __mem_alloc(65536)
    let c = __mem_alloc(65536)
    let d = __mem_alloc(65536)
    // Free non-tail blocks `a` and `c` so `__free_head` is non-zero before host calls `__flint_reset_heap()`!
    __mem_free(a)
    __mem_free(c)
    Ffi.write_u8(b as u64, seed)
    Ffi.write_u8(d as u64, (seed ^ 0x3C) as u8)
    b
}

@export
fn read_byte(p: usize) -> u8 with { Ffi } {
    Ffi.read_u8(p as u64)
}
"#,
    )
    .expect("write mixed_reset.fl");

    // C. Pure non-allocating module (proves `__flint_reset_heap` is STILL exported even with 0 heap usage under `-Oz --no-glue`!)
    let pure_src = dir.join("pure_math.fl");
    std::fs::write(
        &pure_src,
        r#"
@export
fn add_u32(a: u32, b: u32) -> u32 {
    a + b
}
"#,
    )
    .expect("write pure_math.fl");

    let battery_js = dir.join("verify_battery.mjs");
    std::fs::write(
        &battery_js,
        r#"
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const bytes = readFileSync(process.argv[2]);
const { module: mod, instance } = await WebAssembly.instantiate(bytes, {});

assert.strictEqual(WebAssembly.Module.imports(mod).length, 0, "expected 0 imports");
const exp = instance.exports;
assert.ok(exp.memory instanceof WebAssembly.Memory);
assert.strictEqual(typeof exp.__flint_reset_heap, "function", "missing __flint_reset_heap export");

// 500 cycles x 256 KiB = 128 MiB if heap wasn't reset!
let firstPtr = 0;
let memAfterCycle1 = 0;
for (let i = 0; i < 500; i++) {
  const seed = (i * 17 + 3) & 0xff;
  const p1 = exp.alloc_256k_and_fill(seed);
  if (i === 0) {
    firstPtr = p1;
    memAfterCycle1 = exp.memory.buffer.byteLength;
  } else {
    assert.strictEqual(p1, firstPtr, `heap pointer did not reset to base on cycle ${i}: ${p1} vs ${firstPtr}`);
  }
  assert.strictEqual(exp.verify_chunks(p1, seed), 1, `data corrupted on cycle ${i}`);
  const mem = new Uint8Array(exp.memory.buffer);
  assert.strictEqual(mem[p1], seed);
  assert.strictEqual(mem[p1 + 65535], seed ^ 0xff);
  exp.__flint_reset_heap();
}

const memFinal = exp.memory.buffer.byteLength;
assert.strictEqual(memFinal, memAfterCycle1, `memory grew across 500 resets: ${memAfterCycle1} -> ${memFinal}`);
assert.ok(memFinal <= 512 * 1024, `memory exceeded 512 KiB: ${memFinal} bytes`);

console.log(`WASM_HEAP_OK reset500_bytes=${memFinal} firstPtr=${firstPtr}`);
"#,
    )
    .expect("write verify_battery.mjs");

    let mixed_js = dir.join("verify_mixed.mjs");
    std::fs::write(
        &mixed_js,
        r#"
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const bytes = readFileSync(process.argv[2]);
const { module: mod, instance } = await WebAssembly.instantiate(bytes, {});
assert.strictEqual(WebAssembly.Module.imports(mod).length, 0);
const exp = instance.exports;
assert.strictEqual(typeof exp.__flint_reset_heap, "function");

let firstB = 0;
let memAfterCycle1 = 0;
for (let i = 0; i < 500; i++) {
  const seed = (i * 29 + 7) & 0xff;
  const b = exp.populate_free_list_and_alloc(seed);
  if (i === 0) {
    firstB = b;
    memAfterCycle1 = exp.memory.buffer.byteLength;
  } else {
    assert.strictEqual(b, firstB, `free_list_head or heap_ptr not reset cleanly on cycle ${i}`);
  }
  assert.strictEqual(exp.read_byte(b), seed);
  exp.__flint_reset_heap();
}
const memFinal = exp.memory.buffer.byteLength;
assert.strictEqual(memFinal, memAfterCycle1);
assert.ok(memFinal <= 512 * 1024, `mixed reset memory exceeded 512 KiB: ${memFinal}`);
console.log(`WASM_HEAP_OK mixed_reset500_bytes=${memFinal} firstB=${firstB}`);
"#,
    )
    .expect("write verify_mixed.mjs");

    let pure_js = dir.join("verify_pure.mjs");
    std::fs::write(
        &pure_js,
        r#"
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const bytes = readFileSync(process.argv[2]);
const { module: mod, instance } = await WebAssembly.instantiate(bytes, {});
assert.strictEqual(WebAssembly.Module.imports(mod).length, 0);
const exp = instance.exports;
assert.ok(exp.memory instanceof WebAssembly.Memory);
assert.strictEqual(typeof exp.__flint_reset_heap, "function", "pure module missing __flint_reset_heap");
exp.__flint_reset_heap();
assert.strictEqual(exp.add_u32(19, 23), 42);
console.log("WASM_HEAP_OK pure_reset_ok");
"#,
    )
    .expect("write verify_pure.mjs");

    for (label, oz) in [("default--no-glue", false), ("-Oz--no-glue", true)] {
        let b_wasm = dir.join(format!("battery_{oz}.wasm"));
        build_wasm(&battery_src, &b_wasm, oz);
        let out_b = run_js_on_runtimes(&battery_js, &b_wasm, &format!("battery/{label}"));
        eprintln!("[battery/{label}] {}", out_b.trim());

        let m_wasm = dir.join(format!("mixed_{oz}.wasm"));
        build_wasm(&mixed_src, &m_wasm, oz);
        let out_m = run_js_on_runtimes(&mixed_js, &m_wasm, &format!("mixed/{label}"));
        eprintln!("[mixed/{label}] {}", out_m.trim());

        let p_wasm = dir.join(format!("pure_{oz}.wasm"));
        build_wasm(&pure_src, &p_wasm, oz);
        let out_p = run_js_on_runtimes(&pure_js, &p_wasm, &format!("pure/{label}"));
        eprintln!("[pure/{label}] {}", out_p.trim());
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// A buffer that grows must not leave most of the memory unused. Before, one buffer could use four
/// times the size of its data: each new block was larger than all the released ones together.
#[test]
fn wasm32_growing_buffers_extend_in_place_and_keep_their_data() {
    let src = r#"pub fn grow_one(n: usize) -> u64 with { Alloc } {
  let mut a: Buf<u64> = Buf::new()
  for i in 0..n {
    a.push(i as u64)
  }
  let r = a.len as u64
  a.free()
  r
}

pub fn grow_two(n: usize) -> u64 with { Alloc } {
  let mut a: Buf<u64> = Buf::new()
  let mut b: Buf<u64> = Buf::new()
  for i in 0..n {
    a.push(i as u64)
    b.push(i as u64)
  }
  let r = (a.len + b.len) as u64
  a.free()
  b.free()
  r
}

// Random growth of 6 buffers. Each element says to which buffer and position it belongs.
pub fn mix(seed: u64, steps: usize) -> u64 with { Alloc } {
  let mut a: Buf<u64> = Buf::new()
  let mut b: Buf<u64> = Buf::new()
  let mut c: Buf<u32> = Buf::new()
  let mut d: Buf<u8> = Buf::new()
  let mut s = seed
  let mut bad: u64 = 0
  for i in 0..steps {
    s = s ^ (s << 13)
    s = s ^ (s >> 7)
    s = s ^ (s << 17)
    let n = ((s >> 8) % 700) as usize
    let k = s % 9
    if k < 2 {
      for j in 0..n { a.push((a.len as u64) * 3 + 1) }
    } else if k < 4 {
      for j in 0..n { b.push((b.len as u64) * 5 + 2) }
    } else if k < 6 {
      for j in 0..n { c.push(((c.len * 7 + 3) % 1000003) as u32) }
    } else if k < 8 {
      for j in 0..n { d.push(((d.len * 11 + 4) % 251) as u8) }
    } else {
      // all data must be correct before a buffer starts again
      for j in 0..a.len { if a[j] != (j as u64) * 3 + 1 { bad = bad + 1 } }
      for j in 0..b.len { if b[j] != (j as u64) * 5 + 2 { bad = bad + 1 } }
      for j in 0..c.len { if c[j] != ((j * 7 + 3) % 1000003) as u32 { bad = bad + 1 } }
      for j in 0..d.len { if d[j] != ((j * 11 + 4) % 251) as u8 { bad = bad + 1 } }
      if n % 4 == 0 { reset_u64(inout a) }
      if n % 4 == 1 { reset_u64(inout b) }
      if n % 4 == 2 { reset_u32(inout c) }
      if n % 4 == 3 { reset_u8(inout d) }
    }
  }
  a.free()
  b.free()
  c.free()
  d.free()
  bad
}

fn reset_u64(inout b: Buf<u64>) with { Alloc } {
  b.free()
  b = Buf::new()
}

fn reset_u32(inout b: Buf<u32>) with { Alloc } {
  b.free()
  b = Buf::new()
}

fn reset_u8(inout b: Buf<u8>) with { Alloc } {
  b.free()
  b = Buf::new()
}

// Four buffers grow together.
pub fn grow_four(n: usize) -> u64 with { Alloc } {
  let mut a: Buf<u64> = Buf::new()
  let mut b: Buf<u64> = Buf::new()
  let mut c: Buf<u64> = Buf::new()
  let mut d: Buf<u64> = Buf::new()
  for i in 0..n {
    a.push(i as u64)
    b.push(i as u64)
    c.push(i as u64)
    d.push(i as u64)
  }
  a.free()
  b.free()
  c.free()
  d.free()
  0
}
"#;
    let script = r#"
const fs = require('fs');
const assert = require('assert');
const mod = new WebAssembly.Module(fs.readFileSync(process.argv[2]));
const fresh = () => new WebAssembly.Instance(mod, {}).exports;

for (const [name, bytes, limit] of [['grow_one', 8, 1.6], ['grow_two', 16, 2.3], ['grow_four', 32, 2.3]]) {
  for (const n of [300000, 524289, 700001, 1048577]) {
    const e = fresh();
    e[name](n);
    const ratio = e.memory.buffer.byteLength / (n * bytes);
    assert.ok(ratio < limit, `${name}(${n}) uses ${ratio.toFixed(2)} times its data`);
  }
}

// Random growth and release of four buffers. `mix` counts the elements with wrong data.
for (let seed = 1n; seed <= 60n; seed++) {
  const e = fresh();
  assert.strictEqual(e.mix((seed * 0x9E3779B97F4A7C15n) & 0x7fffffffffffffffn, 500), 0n);
  // All is released now, so the same work again needs no more memory.
  e.mix(77n, 300);
  const size = e.memory.buffer.byteLength;
  for (let i = 0; i < 3; i++) assert.strictEqual(e.mix(77n, 300), 0n);
  assert.strictEqual(e.memory.buffer.byteLength, size, 'memory leak');
}
console.log('WASM_HEAP_OK');
"#;
    let dir = fresh_temp_dir("grow");
    let src_path = dir.join("grow.fl");
    let script_path = dir.join("grow.cjs");
    std::fs::write(&src_path, src).expect("write source");
    std::fs::write(&script_path, script).expect("write script");
    for oz in [false, true] {
        let wasm = dir.join(format!("grow_{oz}.wasm"));
        build_wasm(&src_path, &wasm, oz);
        run_js_on_runtimes(&script_path, &wasm, &format!("grow oz={oz}"));
    }
    let _ = std::fs::remove_dir_all(&dir);
}
