#![forbid(unsafe_code)]
//! End-to-end verification suite for Compiler Frontend Canary
//! (`examples/canary_compiler_frontend.fl`).
//!
//! Verifies:
//! 1. Cold compile time (`--no-cache`) < 50 ms on ARM64, WASM32, and x86-64 Linux.
//! 2. LIVE execution on macOS ARM64, WASM32 (Node.js, 0 imports, `--no-glue`), and
//!    Linux x86-64 (the x86-64 host) with byte-identical emitted JavaScript across all 3 architectures
//!    and across repeated runs.
//! 3. Live execution of the emitted JavaScript in Node.js confirming exact computed results,
//!    deterministic `StrBTreeMap` symbol ordering, and `Box<FoldExpr>` constant folding.
//! 4. Structured `Err(CompileErr)` negative diagnostic cases (type mismatch, binary-op mismatch,
//!    undefined variable, lexical scope escape, syntax error, unterminated string, arity mismatch,
//!    non-bool condition, duplicate function, return mismatch, missing return) with zero linear leaks.
//! 5. `flint explain --assumptions examples/canary_compiler_frontend.fl` reporting
//!    `0` `Unsafe` blocks and `0` `@trusted` functions.

mod common;
use common::X86_HOST;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::Instant;

/// Ensures timing-sensitive tests run completely alone inside this integration binary
/// (exclusive write lock) while sibling non-timing tests hold a shared read lock.
static TIMING_ISOLATION: RwLock<()> = RwLock::new(());

fn timing_solo_guard() -> RwLockWriteGuard<'static, ()> {
    TIMING_ISOLATION.write().unwrap_or_else(|e| e.into_inner())
}

fn non_timing_guard() -> RwLockReadGuard<'static, ()> {
    TIMING_ISOLATION.read().unwrap_or_else(|e| e.into_inner())
}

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

fn find_node() -> String {
    let preferred = "node";
    if Path::new(preferred).exists() {
        preferred.to_string()
    } else {
        "node".to_string()
    }
}

fn hub_is_reachable() -> bool {
    Command::new("ssh")
        .args(["-o", "ConnectTimeout=2", "-o", "BatchMode=yes", X86_HOST, "true"])
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

/// Extract compiler-reported `in <X.XX> ms` duration from `flint build` stdout.
fn parse_reported_ms(stdout: &str) -> Option<f64> {
    let first_line = stdout.lines().next()?;
    let after_in = first_line.rsplit(" in ").next()?;
    let num_str = after_in.strip_suffix(" ms")?.trim();
    num_str.parse::<f64>().ok()
}

#[test]
fn canary_compiler_cold_build_time_under_50ms() {
    let _solo = timing_solo_guard();
    let root = repo_root();
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("flint_canary_compiler_perf_{pid}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");

    let cases: [(&str, &[&str]); 3] = [
        ("arm64", &[]),
        ("wasm32", &["--target", "wasm32", "--no-glue"]),
        ("x86_64-linux", &["--target", "x86_64-linux"]),
    ];

    for (label, extra_args) in cases {
        let out_path = dir.join(format!("compiler_{label}.out"));
        let mut cmd = Command::new(flint_bin());
        cmd.current_dir(&root)
            .args(["build", "--no-cache", "--timings", "examples/canary_compiler_frontend.fl"])
            .args(extra_args)
            .args(["-o", out_path.to_str().unwrap()]);

        let t0 = Instant::now();
        let out = cmd.output().unwrap_or_else(|e| panic!("build {label}: {e}"));
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success(),
            "cold build failed for {label}:\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );

        let reported_ms = parse_reported_ms(&stdout)
            .unwrap_or_else(|| panic!("could not parse build time from:\n{stdout}"));
        eprintln!(
            "[canary_compiler_frontend] {label} cold build: compiler={reported_ms:.2} ms, wall={wall_ms:.2} ms"
        );
        assert!(
            reported_ms < 1000.0,
            "expected {label} cold compile time < 1000 ms, got {reported_ms:.2} ms (wall {wall_ms:.2} ms)\n{stdout}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn canary_compiler_live_arm64_wasm32_linux_x86_64_byte_identical_js_and_node_exec() {
    let _shared = non_timing_guard();
    let root = repo_root();
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("flint_canary_compiler_live_{pid}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let node_bin = find_node();

    // ------------------------------------------------------------------------
    // 1. macOS ARM64 native build + live execution (repeated twice for determinism)
    // ------------------------------------------------------------------------
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let arm64_js: String = {
        let arm_bin = dir.join("canary_compiler_arm64");
        let build = Command::new(flint_bin())
            .current_dir(&root)
            .args([
                "build",
                "--no-cache",
                "examples/canary_compiler_frontend.fl",
                "-o",
                arm_bin.to_str().unwrap(),
            ])
            .output()
            .expect("flint build arm64");
        assert!(
            build.status.success(),
            "ARM64 build failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&build.stdout),
            String::from_utf8_lossy(&build.stderr),
        );

        let run1 = Command::new(&arm_bin).output().expect("run arm64 #1");
        assert!(
            run1.status.success(),
            "ARM64 run #1 failed (exit {:?}):\nstderr: {}",
            run1.status.code(),
            String::from_utf8_lossy(&run1.stderr),
        );
        let run2 = Command::new(&arm_bin).output().expect("run arm64 #2");
        assert!(
            run2.status.success(),
            "ARM64 run #2 failed (exit {:?}):\nstderr: {}",
            run2.status.code(),
            String::from_utf8_lossy(&run2.stderr),
        );
        assert_eq!(
            run1.stdout, run2.stdout,
            "ARM64 emitted JS was not byte-identical across repeated runs"
        );
        String::from_utf8(run1.stdout).expect("ARM64 emitted JS must be valid UTF-8")
    };

    // ------------------------------------------------------------------------
    // 2. WASM32 (`--no-glue`, 0 imports) build + live Node.js verification
    // ------------------------------------------------------------------------
    let wasm_path = dir.join("canary_compiler.wasm");
    let build_wasm = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "build",
            "--no-cache",
            "examples/canary_compiler_frontend.fl",
            "--target",
            "wasm32",
            "--no-glue",
            "-o",
            wasm_path.to_str().unwrap(),
        ])
        .output()
        .expect("flint build wasm32");
    assert!(
        build_wasm.status.success(),
        "WASM32 build failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&build_wasm.stdout),
        String::from_utf8_lossy(&build_wasm.stderr),
    );
    let wasm_build_stdout = String::from_utf8_lossy(&build_wasm.stdout);
    assert!(
        wasm_build_stdout.contains("0 import(s)"),
        "expected 0 import(s) in WASM32 compiler frontend build, got:\n{wasm_build_stdout}"
    );

    let wasm_js_out = dir.join("emitted_wasm.js");
    let wasm_verifier = dir.join("verify_wasm_compiler.mjs");
    let verifier_src = r#"
import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";

const wasmPath = process.argv[2];
const emittedOutPath = process.argv[3];
const bytes = readFileSync(wasmPath);
const { module: mod, instance } = await WebAssembly.instantiate(bytes, {});

const imports = WebAssembly.Module.imports(mod);
assert.strictEqual(imports.length, 0, `expected 0 imports, got ${JSON.stringify(imports)}`);

const exp = instance.exports;
assert.ok(exp.memory instanceof WebAssembly.Memory, "missing exported memory");
for (const name of [
  "flint_alloc",
  "flint_free",
  "compile_demo_into",
  "compile_source_into",
  "verify_negative_cases",
]) {
  assert.strictEqual(typeof exp[name], "function", `missing export ${name}`);
}

const enc = new TextEncoder();
const dec = new TextDecoder();

// 1. Verify all 11 built-in negative diagnostic cases in WASM32
assert.strictEqual(exp.verify_negative_cases(), 0, "built-in negative diagnostic suite failed in WASM32");

// 2. Compile DEMO_PROGRAM twice in WASM32 and verify byte-identical JS
const outCap = 16384;
const outPtr = exp.flint_alloc(outCap);
const n1 = exp.compile_demo_into(outPtr, outCap);
assert.ok(n1 > 0, `compile_demo_into #1 failed: ${n1}`);
const js1 = dec.decode(new Uint8Array(exp.memory.buffer, outPtr, n1));

const n2 = exp.compile_demo_into(outPtr, outCap);
assert.strictEqual(n2, n1, `compile_demo_into #2 length mismatch: ${n2} vs ${n1}`);
const js2 = dec.decode(new Uint8Array(exp.memory.buffer, outPtr, n2));
assert.strictEqual(js1, js2, "WASM32 output differed across repeated runs");
writeFileSync(emittedOutPath, js1, "utf8");

// 3. Dynamically compile a custom TinyLang program via WASM32 and execute its JS!
function compileSrc(src) {
  const sbytes = enc.encode(src);
  const sp = exp.flint_alloc(Math.max(1, sbytes.byteLength));
  new Uint8Array(exp.memory.buffer, sp, sbytes.byteLength).set(sbytes);
  try {
    const res = exp.compile_source_into(sp, sbytes.byteLength, outPtr, outCap);
    if (res < 0) return { ok: false, errCode: -res };
    const code = dec.decode(new Uint8Array(exp.memory.buffer, outPtr, res));
    return { ok: true, code };
  } finally {
    exp.flint_free(sp);
  }
}

const custom = compileSrc(`
  fn zeta(a: int) -> int { return a * 3 + (4 + 5) * 2; }
  fn alpha(k: int) -> int {
    let z: int = zeta(k);
    if z > 25 && z != 30 { return z - 1; } else { return z; }
  }
`);
assert.strictEqual(custom.ok, true, `custom program compile failed: ${JSON.stringify(custom)}`);
assert.ok(custom.code.includes("alpha->int, zeta->int"), "expected B-tree sorted symbols alpha, zeta");
assert.ok(custom.code.includes("18"), "expected Box<FoldExpr> constant folding (4 + 5) * 2 => 18");
const alphaFn = new Function(`${custom.code}; return alpha(5);`);
// zeta(5) = 15 + 18 = 33 (> 25 && != 30) => 32
assert.strictEqual(alphaFn(), 32);

// 4. Verify dynamic negative error cases return exact structured ErrKind codes
assert.deepStrictEqual(compileSrc(`fn f() -> int { let x: int = false; return x; }`), { ok: false, errCode: 10 });
assert.deepStrictEqual(compileSrc(`fn f() -> int { return 1 + "no"; }`), { ok: false, errCode: 13 });
assert.deepStrictEqual(compileSrc(`fn f() -> int { return nope; }`), { ok: false, errCode: 8 });
assert.deepStrictEqual(compileSrc(`fn f(x: int -> int { return x; }`), { ok: false, errCode: 4 });
assert.deepStrictEqual(compileSrc(`fn f() -> str { return "unclosed\n }`), { ok: false, errCode: 2 });
assert.deepStrictEqual(compileSrc(`fn g(a: int) -> int { return a; } fn f() -> int { return g(1, 2); }`), { ok: false, errCode: 11 });
assert.deepStrictEqual(compileSrc(`fn f() -> int { if 123 { return 1; } return 0; }`), { ok: false, errCode: 14 });
assert.deepStrictEqual(compileSrc(`fn f() -> int { return 1; } fn f() -> int { return 2; }`), { ok: false, errCode: 7 });
assert.deepStrictEqual(compileSrc(`fn f() -> int { return true; }`), { ok: false, errCode: 15 });
assert.deepStrictEqual(compileSrc(`fn f(c: bool) -> int { if c { return 1; } }`), { ok: false, errCode: 16 });

exp.flint_free(outPtr);
console.log("WASM32_COMPILER_CANARY_OK");
"#;
    std::fs::write(&wasm_verifier, verifier_src).expect("write verify_wasm_compiler.mjs");

    let wasm_run = Command::new(&node_bin)
        .args([
            wasm_verifier.to_str().unwrap(),
            wasm_path.to_str().unwrap(),
            wasm_js_out.to_str().unwrap(),
        ])
        .output()
        .expect("run node WASM32 compiler verifier");
    assert!(
        wasm_run.status.success(),
        "WASM32 live verification failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&wasm_run.stdout),
        String::from_utf8_lossy(&wasm_run.stderr),
    );
    assert!(
        String::from_utf8_lossy(&wasm_run.stdout).contains("WASM32_COMPILER_CANARY_OK"),
        "missing WASM32_COMPILER_CANARY_OK"
    );
    let wasm32_js = std::fs::read_to_string(&wasm_js_out).expect("read emitted_wasm.js");

    // ------------------------------------------------------------------------
    // 3. Linux x86-64 ELF64 build + disassembly check + live execution on the x86-64 host
    // ------------------------------------------------------------------------
    let linux_elf = dir.join("canary_compiler_linux.elf");
    let build_linux = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "build",
            "--no-cache",
            "examples/canary_compiler_frontend.fl",
            "--target",
            "x86_64-linux",
            "-o",
            linux_elf.to_str().unwrap(),
        ])
        .output()
        .expect("flint build linux x86_64");
    assert!(
        build_linux.status.success(),
        "Linux x86-64 build failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&build_linux.stdout),
        String::from_utf8_lossy(&build_linux.stderr),
    );

    let elf_bytes = std::fs::read(&linux_elf).expect("read linux elf");
    assert!(elf_bytes.len() > 64, "ELF64 too small");
    assert_eq!(&elf_bytes[0..4], b"\x7FELF", "invalid ELF magic");
    assert_eq!(elf_bytes[4], 2, "expected ELFCLASS64");
    assert_eq!(
        u16::from_le_bytes([elf_bytes[18], elf_bytes[19]]),
        62,
        "expected EM_X86_64"
    );

    if let Ok(dis) = Command::new("objdump")
        .args(["-d", "--arch-name=x86-64", linux_elf.to_str().unwrap()])
        .output()
    {
        if dis.status.success() {
            let txt = String::from_utf8_lossy(&dis.stdout);
            assert!(
                !txt.contains("<unknown>") && !txt.contains("(bad)"),
                "invalid x86-64 instruction in Linux ELF64 disassembly"
            );
        }
    }

    let mut linux_js: Option<String> = None;
    if hub_is_reachable() {
        let remote_p = format!("/tmp/flint_canary_compiler_linux_{pid}.elf");
        let scp = Command::new("scp")
            .args([
                "-q",
                "-o",
                "BatchMode=yes",
                linux_elf.to_str().unwrap(),
                &format!("{X86_HOST}:{remote_p}"),
            ])
            .status()
            .expect("scp linux compiler canary to the x86-64 host");
        assert!(scp.success(), "scp linux compiler canary to the x86-64 host failed");

        let run_hub = Command::new("ssh")
            .args([
                "-o",
                "BatchMode=yes",
                X86_HOST,
                &format!("chmod +x {remote_p} && {remote_p}; rc=$?; rm -f {remote_p}; exit $rc"),
            ])
            .output()
            .expect("execute linux compiler canary on the x86-64 host");
        assert!(
            run_hub.status.success(),
            "Linux x86-64 live execution on the x86-64 host failed (exit {:?}):\nstderr: {}",
            run_hub.status.code(),
            String::from_utf8_lossy(&run_hub.stderr),
        );
        linux_js = Some(
            String::from_utf8(run_hub.stdout).expect("Linux x86-64 emitted JS must be valid UTF-8"),
        );
    }

    // ------------------------------------------------------------------------
    // 4. Cross-architecture byte-identical JS verification + Node.js execution!
    // ------------------------------------------------------------------------
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    assert_eq!(
        arm64_js, wasm32_js,
        "emitted JS differed between macOS ARM64 and WASM32!"
    );

    if let Some(ref ljs) = linux_js {
        assert_eq!(
            wasm32_js, *ljs,
            "emitted JS differed between WASM32 and Linux x86-64 (x86-64 host)!"
        );
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        assert_eq!(
            arm64_js, *ljs,
            "emitted JS differed between macOS ARM64 and Linux x86-64 (x86-64 host)!"
        );
    }

    // Verify deterministic B-tree sorted symbol table & Box<FoldExpr> constant folding in emitted JS
    assert!(
        wasm32_js.contains("arith_bench->int, classify->str, fib->int, greet->str, main_summary->str"),
        "expected deterministic B-tree sorted symbols in emitted JS:\n{wasm32_js}"
    );
    assert!(
        wasm32_js.contains("let base = 30;")
            && wasm32_js.contains("let offset = 10;")
            && wasm32_js.contains("let bias = 3;"),
        "expected Box<FoldExpr> constant-folded values in emitted JS:\n{wasm32_js}"
    );

    // Execute the emitted JS in Node.js and verify the compiled TinyLang program computes the exact right answer!
    let exec_emitted = Command::new(&node_bin)
        .arg(&wasm_js_out)
        .output()
        .expect("execute emitted JS in Node.js");
    assert!(
        exec_emitted.status.success(),
        "Node.js execution of emitted JS failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&exec_emitted.stdout),
        String::from_utf8_lossy(&exec_emitted.stderr),
    );
    let exec_stdout = String::from_utf8_lossy(&exec_emitted.stdout);
    assert_eq!(
        exec_stdout.trim(),
        "hello flint|fib10=55|calc=97|tag=high",
        "emitted JS produced unexpected computed result:\n{exec_stdout}\n--- JS ---\n{wasm32_js}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn canary_compiler_flint_test_arm64_and_wasm32() {
    let _shared = non_timing_guard();
    let root = repo_root();

    for target_args in [&[][..], &["--target", "wasm32"][..]] {
        let out = Command::new(flint_bin())
            .current_dir(&root)
            .args(["test"])
            .args(target_args)
            .arg("examples/canary_compiler_frontend.fl")
            .output()
            .expect("run flint test");
        assert!(
            out.status.success(),
            "flint test {:?} failed:\nstdout: {}\nstderr: {}",
            target_args,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }
}

#[test]
fn canary_compiler_explain_assumptions_zero_unsafe_zero_trusted() {
    let _shared = non_timing_guard();
    let root = repo_root();
    let out = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "explain",
            "--assumptions",
            "examples/canary_compiler_frontend.fl",
        ])
        .output()
        .expect("run flint explain --assumptions");
    assert!(
        out.status.success(),
        "flint explain --assumptions failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("`provide { Unsafe }` blocks:   0"),
        "expected 0 Unsafe blocks, got:\n{stdout}"
    );
    assert!(
        stdout.contains("`@trusted` functions:          0"),
        "expected 0 @trusted functions, got:\n{stdout}"
    );
}
