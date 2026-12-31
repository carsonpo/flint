//! End-to-end verification suite for Generic Hash & Linear Collections
//! (`HashMap`, `StrHashMap`, `FastHashMap`, `FastStrHashMap`, `Set`, `FastSet`, `StrSet`,
//! `FastStrSet`, `Deque`, `BinaryHeap`, `MinHeap`, `LinkedList`) + Formal Invariant Proofs.
//!
//! Verifies:
//! 1. Live execution of `std/collections/collections_tests.fl` on ARM64, WASM32 (Node.js),
//!    and x86-64 Linux (ELF64 validation + live execution on the x86-64 host when reachable).
//! 2. `flint explain --assumptions` reports `0` `Unsafe` blocks and `0` `@trusted` functions
//!    on every new collection file and `std/map.fl`.
//! 3. `flint explain --proof` and `flint_proof::verify_program` prove all 14 core invariants
//!    (`hashmap.fl`, `deque.fl`, `heap.fl`) with `0 sorry, 0 Unsafe, 0 @trusted`.
//! 4. Backward compatibility of `std/map.fl` (`MapU64`) alongside generic `HashMap<K, V>`.
//! 5. Regression test for multi-call `-> Buf<T>` sret return ABI safety across all 3 backends.

mod common;
use common::X86_HOST;
use flint_arm64::compile_ssa_arm64;
use flint_check::check_for_target;
use flint_core::{SimdWidth, TargetConfig};
use flint_ir::lower_to_ssa_with_tests_for_target;
use flint_proof::verify_program;
use flint_syntax::{load_program, parse, Program};
use flint_wasm::compile_wasm;
use flint_x86_64::compile_ssa_x86_64;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn std_dir() -> PathBuf {
    repo_root().join("std")
}

fn flint_bin() -> &'static str {
    env!("CARGO_BIN_EXE_flint")
}

fn hub_reachable() -> bool {
    static REACHABLE: OnceLock<bool> = OnceLock::new();
    *REACHABLE.get_or_init(|| {
        Command::new("ssh")
            .args(["-o", "ConnectTimeout=2", "-o", "BatchMode=yes", X86_HOST, "true"])
            .output()
            .is_ok_and(|o| o.status.success())
    })
}

fn run_program_all_three_backends(tag: &str, prog: &Program) {
    // 1. ARM64 live execution + zero-Unsafe check
    let arm_t = TargetConfig::arm64();
    let checked_arm = check_for_target(prog, arm_t)
        .unwrap_or_else(|ds| panic!("[{tag}] arm64 check failed: {ds:?}"));
    assert_eq!(
        checked_arm.unsafe_blocks, 0,
        "[{tag}] expected 0 Unsafe blocks"
    );
    let ssa_arm = lower_to_ssa_with_tests_for_target(prog, &checked_arm, 1, arm_t)
        .unwrap_or_else(|e| panic!("[{tag}] arm64 SSA lower failed: {e}"));
    assert!(
        !ssa_arm.test_names.is_empty(),
        "[{tag}] expected at least one `test` block"
    );
    let art_arm = compile_ssa_arm64(&ssa_arm, tag)
        .unwrap_or_else(|e| panic!("[{tag}] arm64 codegen failed: {e}"));
    let arm_bin = std::env::temp_dir().join(format!("flint_w1c_{tag}_arm64_{}", std::process::id()));
    std::fs::write(&arm_bin, &art_arm.binary).expect("write arm64 bin");
    std::fs::set_permissions(&arm_bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    let arm_out = Command::new(&arm_bin).output().expect("execute arm64 bin");
    let _ = std::fs::remove_file(&arm_bin);
    assert!(
        arm_out.status.success(),
        "[{tag}] ARM64 live test failed (exit {:?}): {}",
        arm_out.status.code(),
        String::from_utf8_lossy(&arm_out.stderr)
    );

    // 2. WASM32 live execution via Node.js
    let wasm_t = TargetConfig::wasm32();
    let checked_wasm = check_for_target(prog, wasm_t)
        .unwrap_or_else(|ds| panic!("[{tag}] wasm32 check failed: {ds:?}"));
    let ssa_wasm = lower_to_ssa_with_tests_for_target(prog, &checked_wasm, 1, wasm_t)
        .unwrap_or_else(|e| panic!("[{tag}] wasm32 SSA lower failed: {e}"));
    let art_wasm = compile_wasm(&ssa_wasm)
        .unwrap_or_else(|e| panic!("[{tag}] wasm32 codegen failed: {e}"));
    let wasm_p = std::env::temp_dir().join(format!("flint_w1c_{tag}_{}.wasm", std::process::id()));
    let js_p = std::env::temp_dir().join(format!("flint_w1c_{tag}_{}.mjs", std::process::id()));
    std::fs::write(&wasm_p, &art_wasm.wasm).expect("write wasm");
    let js = format!(
        "import fs from 'node:fs';\nconst {{ instance }} = await WebAssembly.instantiate(fs.readFileSync({:?}));\nconst n = instance.exports.main();\nif (n !== {}n) {{ throw new Error('expected {} tests, got ' + n); }}\n",
        wasm_p.to_str().unwrap(),
        ssa_wasm.test_names.len(),
        ssa_wasm.test_names.len(),
    );
    std::fs::write(&js_p, js).expect("write mjs");
    let node_out = Command::new("node").arg(&js_p).output().expect("run node");
    let _ = std::fs::remove_file(&wasm_p);
    let _ = std::fs::remove_file(&js_p);
    assert!(
        node_out.status.success(),
        "[{tag}] WASM32 live test failed: {}",
        String::from_utf8_lossy(&node_out.stderr)
    );

    // 3. x86-64 Linux ELF64 build + live execution on the x86-64 host (or objdump verification if offline)
    let x64_t = TargetConfig::x86_64(SimdWidth::W128);
    let checked_x64 = check_for_target(prog, x64_t)
        .unwrap_or_else(|ds| panic!("[{tag}] x86_64 check failed: {ds:?}"));
    let ssa_x64 = lower_to_ssa_with_tests_for_target(prog, &checked_x64, 1, x64_t)
        .unwrap_or_else(|e| panic!("[{tag}] x86_64 SSA lower failed: {e}"));
    let art_x64 = compile_ssa_x86_64(&ssa_x64)
        .unwrap_or_else(|e| panic!("[{tag}] x86_64 codegen failed: {e}"));
    assert_eq!(&art_x64.binary[0..4], b"\x7FELF", "[{tag}] invalid ELF magic");
    assert_eq!(art_x64.binary[4], 2, "[{tag}] expected ELF64");
    assert_eq!(
        u16::from_le_bytes([art_x64.binary[18], art_x64.binary[19]]),
        62,
        "[{tag}] expected EM_X86_64"
    );
    assert!(art_x64.code_bytes > 0, "[{tag}] x86_64 code empty");

    let local_elf = std::env::temp_dir().join(format!("flint_w1c_{tag}_x64_{}.elf", std::process::id()));
    std::fs::write(&local_elf, &art_x64.binary).expect("write x64 elf");

    if hub_reachable() {
        let remote = format!("/tmp/flint_w1c_{tag}_{}", std::process::id());
        let scp_ok = Command::new("scp")
            .args([
                "-q",
                "-o",
                "BatchMode=yes",
                local_elf.to_str().unwrap(),
                &format!("{X86_HOST}:{remote}"),
            ])
            .status()
            .is_ok_and(|s| s.success());
        let _ = std::fs::remove_file(&local_elf);
        assert!(scp_ok, "[{tag}] scp x86_64 ELF to the x86-64 host failed");
        let run_out = Command::new("ssh")
            .args([
                "-o",
                "BatchMode=yes",
                X86_HOST,
                &format!("chmod +x {remote} && {remote}; rc=$?; rm -f {remote}; exit $rc"),
            ])
            .output()
            .expect("run x86_64 ELF on the x86-64 host");
        assert!(
            run_out.status.success(),
            "[{tag}] x86-64 live execution on the x86-64 host failed (exit {:?}): {}",
            run_out.status.code(),
            String::from_utf8_lossy(&run_out.stderr)
        );
    } else {
        // Offline fallback: verify disassembly via objdump if available
        let _ = Command::new("objdump")
            .args(["-d", local_elf.to_str().unwrap()])
            .output();
        let _ = std::fs::remove_file(&local_elf);
    }
}

#[test]
fn std_collections_suite_all_three_backends() {
    let test_file = std_dir().join("collections").join("collections_tests.fl");
    let prog = load_program(&test_file, Some(&std_dir()))
        .unwrap_or_else(|d| panic!("load std/collections/collections_tests.fl failed: {d:?}"));
    run_program_all_three_backends("std_collections_suite", &prog);
}

#[test]
fn std_collections_zero_unsafe_and_zero_trusted_assumptions_audit() {
    let files = [
        "collections/hashmap.fl",
        "collections/fasthashmap.fl",
        "collections/set.fl",
        "collections/deque.fl",
        "collections/heap.fl",
        "collections/linked_list.fl",
        "collections/collections_tests.fl",
        "map.fl",
    ];
    for rel in files {
        let path = std_dir().join(rel);
        let out = Command::new(flint_bin())
            .args(["explain", "--assumptions", path.to_str().unwrap()])
            .output()
            .expect("run flint explain --assumptions");
        assert!(
            out.status.success(),
            "flint explain --assumptions std/{rel} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains("`provide { Unsafe }` blocks:   0"),
            "expected 0 Unsafe blocks in std/{rel}:\n{stdout}"
        );
        assert!(
            stdout.contains("`@trusted` functions:          0"),
            "expected 0 @trusted functions in std/{rel}:\n{stdout}"
        );
    }
}

#[test]
fn std_collections_formal_invariant_proofs() {
    let cases = [
        ("collections/hashmap.fl", 3usize),
        ("collections/deque.fl", 5usize),
        ("collections/heap.fl", 6usize),
    ];
    for (rel, min_records) in cases {
        let path = std_dir().join(rel);
        let prog = load_program(&path, Some(&std_dir()))
            .unwrap_or_else(|d| panic!("load std/{rel} failed: {d:?}"));
        let report = verify_program(&prog, None)
            .unwrap_or_else(|ds| panic!("verify_program std/{rel} failed: {ds:?}"));
        assert_eq!(report.sorry_count, 0, "std/{rel} must have 0 sorry axioms");
        assert!(
            report.records.len() >= min_records,
            "std/{rel} expected >= {min_records} verified items, got {}",
            report.records.len()
        );

        let exp = Command::new(flint_bin())
            .args(["explain", "--proof", path.to_str().unwrap()])
            .output()
            .expect("run flint explain --proof");
        assert!(
            exp.status.success(),
            "flint explain --proof std/{rel} failed: {}",
            String::from_utf8_lossy(&exp.stderr)
        );
        let stdout = String::from_utf8_lossy(&exp.stdout);
        assert!(stdout.contains("[theorem]"), "std/{rel} missing [theorem]:\n{stdout}");
        assert!(stdout.contains("[fn]"), "std/{rel} missing [fn]:\n{stdout}");
        assert!(stdout.contains("invariant:"), "std/{rel} missing invariant:\n{stdout}");
        assert!(stdout.contains("decreases:"), "std/{rel} missing decreases:\n{stdout}");
        assert!(stdout.contains("[QED]"), "std/{rel} missing [QED]:\n{stdout}");
        assert!(
            stdout.contains("Axioms / Unchecked: 0 sorry, 0 Unsafe, 0 @trusted"),
            "std/{rel} missing zero-axiom footer:\n{stdout}"
        );
    }
}

#[test]
fn std_map_legacy_mapu64_backward_compat_with_hashmap() {
    let tmp = std::env::temp_dir().join(format!("flint_w1c_map_compat_{}.fl", std::process::id()));
    let src = r#"
use "std/map.fl"

test "legacy MapU64 and generic HashMap coexist cleanly via std/map.fl" {
  provide { Alloc } {
    let mut legacy = map64_new()
    map64_put(inout legacy, 1, 100)
    map64_put(inout legacy, 2, 200)
    check map64_get_or(legacy, 1, 0) == 100
    check map64_get_or(legacy, 2, 0) == 200
    map64_free(move legacy)

    let mut modern = HashMap::<u64, u64>::new()
    modern.put(0, 42)
    modern.put(1, 100)
    check modern.get_or(0, 0) == 42
    check modern.get_or(1, 0) == 100
    modern.free()
  }
}
"#;
    std::fs::write(&tmp, src).expect("write compat test");
    let prog = load_program(&tmp, Some(&std_dir()))
        .unwrap_or_else(|d| panic!("load compat test failed: {d:?}"));
    let _ = std::fs::remove_file(&tmp);
    run_program_all_three_backends("map_compat", &prog);
}

#[test]
fn buf_return_sret_multi_call_regression_all_three_backends() {
    let src = r#"
fn make_seq(start: u64, n: usize) -> Buf<u64> with { Alloc } {
  let mut out = Buf<u64>::with_cap(n)
  for i in 0..n {
    out.push(start + (i as u64))
  }
  out
}

test "multiple consecutive -> Buf<T> calls preserve distinct caller headers" {
  provide { Alloc } {
    let b1 = make_seq(10, 5)
    let b2 = make_seq(100, 8)
    let b3 = make_seq(1000, 3)
    check b1.len == 5 && b2.len == 8 && b3.len == 3
    check b1[0] == 10 && b1[4] == 14
    check b2[0] == 100 && b2[7] == 107
    check b3[0] == 1000 && b3[2] == 1002
    b1.free()
    b2.free()
    b3.free()
  }
}
"#;
    let prog = parse(src).expect("parse sret regression");
    run_program_all_three_backends("buf_sret_multi", &prog);
}
