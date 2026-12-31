//! End-to-end verification suite:
//! - `std/sort.fl` (generic hybrid introsort, heapsort fallback, verified binary_search/lower_bound/upper_bound, dedup, reverse)
//! - `std/collections/btree.fl` (`BTreeMap<K, V>`, `BTreeSet<K>`, `StrBTreeMap<V>`, `StrBTreeSet`)
//! - `std/collections/bplustree.fl` (`BPlusTree<K, V>` with doubly-linked leaves & O(log n + k) range scans)
//!
//! Verifies:
//! 1. Live ARM64 Mach-O execution
//! 2. Live WASM32 execution via Node.js
//! 3. Valid x86-64 Linux ELF64 generation (+ clean disassembly + live execution on the x86-64 host when reachable)
//! 4. `0` `Unsafe` blocks and `0` `@trusted` functions via `flint explain --assumptions`
//! 5. Formal Tier-2 verification via `flint explain --proof` with `0` `sorry`

mod common;
use common::X86_HOST;
use flint_arm64::compile_ssa_arm64;
use flint_check::check_for_target;
use flint_core::{SimdWidth, TargetConfig};
use flint_ir::lower_to_ssa_with_tests_for_target;
use flint_syntax::{load_program, Program};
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

fn flint_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_flint"))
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

fn run_program_all_backends(tag: &str, prog: &Program) {
    // 1. ARM64 live execution + zero-Unsafe verification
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
    let arm_bin = std::env::temp_dir().join(format!(
        "flint_trees_{tag}_arm64_{}",
        std::process::id()
    ));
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
    let wasm_p = std::env::temp_dir().join(format!(
        "flint_trees_{tag}_{}.wasm",
        std::process::id()
    ));
    let js_p = std::env::temp_dir().join(format!(
        "flint_trees_{tag}_{}.mjs",
        std::process::id()
    ));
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

    // 3. x86-64 Linux ELF64 build + disassembly check + live execution on the x86-64 host (if reachable)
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

    let local_elf = std::env::temp_dir().join(format!(
        "flint_trees_{tag}_x64_{}.elf",
        std::process::id()
    ));
    std::fs::write(&local_elf, &art_x64.binary).expect("write x64 elf");

    if let Ok(dis) = Command::new("objdump")
        .args(["-d", local_elf.to_str().unwrap()])
        .output()
    {
        if dis.status.success() {
            let txt = String::from_utf8_lossy(&dis.stdout);
            assert!(
                !txt.contains("<unknown>") && !txt.contains("(bad)"),
                "[{tag}] x86_64 disassembly contained invalid instruction"
            );
        }
    }

    if hub_reachable() {
        let remote = format!("/tmp/flint_trees_{tag}_{}", std::process::id());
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
    }
    let _ = std::fs::remove_file(&local_elf);
}

#[test]
fn std_trees_and_sort_suite_all_backends() {
    let test_file = std_dir().join("collections").join("trees_tests.fl");
    let prog = load_program(&test_file, Some(&std_dir()))
        .unwrap_or_else(|d| panic!("load std/collections/trees_tests.fl failed: {d:?}"));
    run_program_all_backends("std_trees_suite", &prog);
}

#[test]
fn std_trees_and_sort_zero_unsafe_and_zero_trusted_assumptions() {
    let files = [
        std_dir().join("sort.fl"),
        std_dir().join("collections").join("btree.fl"),
        std_dir().join("collections").join("bplustree.fl"),
        std_dir().join("collections").join("trees_tests.fl"),
    ];
    for file in &files {
        let out = Command::new(flint_bin())
            .args(["explain", "--assumptions", file.to_str().unwrap()])
            .current_dir(repo_root())
            .output()
            .expect("run flint explain --assumptions");
        assert!(
            out.status.success(),
            "flint explain --assumptions failed on {}: {}",
            file.display(),
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains("`provide { Unsafe }` blocks:   0"),
            "expected 0 Unsafe blocks in {}:\n{stdout}",
            file.display()
        );
        assert!(
            stdout.contains("`@trusted` functions:          0"),
            "expected 0 @trusted functions in {}:\n{stdout}",
            file.display()
        );
    }
}

#[test]
fn std_trees_and_sort_formal_proofs_verified() {
    let proof_checks: &[(&str, &[&str])] = &[
        (
            "std/sort.fl",
            &[
                "midpoint_bounds",
                "midpoint_div_bounds",
                "partition_split_progress",
                "swap_indices_in_bounds",
                "heap_child_in_bounds",
                "binary_search_u64_verified",
                "lower_bound_u64_verified",
                "upper_bound_u64_verified",
                "fn lower_bound",
                "fn upper_bound",
                "0 sorry, 0 Unsafe, 0 @trusted",
            ],
        ),
        (
            "std/collections/btree.fl",
            &[
                "btree_split_mid_bounds",
                "btree_merge_bounds",
                "btree_arena_slot_bounds",
                "btree_node_search_mid_bound",
                "fn btree_split_mid",
                "0 sorry, 0 Unsafe, 0 @trusted",
            ],
        ),
        (
            "std/collections/bplustree.fl",
            &[
                "bplus_leaf_split_bounds",
                "bplus_leaf_merge_bounds",
                "bplus_int_split_bounds",
                "bplus_int_merge_bounds",
                "bplus_arena_slot_bounds",
                "fn bplus_leaf_split_left",
                "fn bplus_int_split_mid",
                "0 sorry, 0 Unsafe, 0 @trusted",
            ],
        ),
    ];

    for (rel, needles) in proof_checks {
        let out = Command::new(flint_bin())
            .args(["explain", "--proof", rel])
            .current_dir(repo_root())
            .output()
            .expect("run flint explain --proof");
        assert!(
            out.status.success(),
            "flint explain --proof failed on {rel}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        for needle in *needles {
            assert!(
                stdout.contains(needle),
                "expected `{needle}` in proof output of {rel}:\n{stdout}"
            );
        }
    }
}
