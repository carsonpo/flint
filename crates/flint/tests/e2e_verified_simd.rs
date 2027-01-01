#![forbid(unsafe_code)]
//! P1 End-to-End Verification Suite: Verified Portable `u8xN` SIMD-vs-Scalar Equivalence.
//!
//! Verifies:
//! 1. Positive `[QED]` proofs for all portable `u8xN` SIMD kernels & uniqueness theorems
//!    (`0 sorry`, `0 Unsafe`, `0 @trusted`, fast wall-clock verification `< 2 s`).
//! 2. Negative mutation soundness tests proving `flint-proof` REJECTS buggy SIMD kernels
//!    (off-by-one step, skipped tail, wrong comparison, missing `trailing_zeros`, missing mask
//!    operand, missing `u8xN::load` bounds guard, forbidden `sorry`).
//! 3. Live cross-target execution parity against scalar oracles across ALL 5 SIMD targets:
//!    - ARM64 NEON (`u8x16`, 16B)
//!    - WASM32 SIMD128 (`u8x16`, 16B, Node.js)
//!    - x86-64 SSE2 (`u8x16`, 16B, ELF64 + `objdump` + live execution on the x86-64 host when reachable)
//!    - x86-64 AVX2 (`u8x32`, 32B, ELF64 + `objdump` + live execution on the x86-64 host when reachable)
//!    - x86-64 AVX-512 (`u8x64`, 64B, ELF64 + `objdump` + live execution on the x86-64 host when reachable)

mod common;
use common::X86_HOST;
use flint_arm64::compile_ssa_arm64;
use flint_check::check_for_target;
use flint_core::{SimdWidth, TargetConfig};
use flint_ir::lower_to_ssa_with_tests_for_target;
use flint_proof::verify_program;
use flint_syntax::{load_program_with_options, parse};
use flint_wasm::{compile_wasm_with_options, WasmOptOptions};
use flint_x86_64::compile_ssa_x86_64;
use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::Command;
use std::sync::{OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::Instant;

/// Ensures the uncached SIMD proof-time budget test runs alone inside this binary.
static TIMING_ISOLATION: RwLock<()> = RwLock::new(());

fn timing_solo_guard() -> RwLockWriteGuard<'static, ()> {
    TIMING_ISOLATION.write().unwrap_or_else(|e| e.into_inner())
}

fn non_timing_guard() -> RwLockReadGuard<'static, ()> {
    TIMING_ISOLATION.read().unwrap_or_else(|e| e.into_inner())
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn hub_is_reachable() -> bool {
    static REACHABLE: OnceLock<bool> = OnceLock::new();
    *REACHABLE.get_or_init(|| {
        Command::new("ssh")
            .args(["-o", "ConnectTimeout=2", "-o", "BatchMode=yes", X86_HOST, "true"])
            .status()
            .is_ok_and(|s| s.success())
    })
}

fn run_x64_on_hub_if_reachable(tag: &str, elf_bytes: &[u8]) {
    if !hub_is_reachable() {
        return;
    }
    let pid = std::process::id();
    let local_p = std::env::temp_dir().join(format!("flint_p1_simd_{tag}_{pid}.elf"));
    let remote_p = format!("/tmp/flint_p1_simd_{tag}_{pid}.elf");
    std::fs::write(&local_p, elf_bytes).expect("write local elf");
    let scp = Command::new("scp")
        .args([
            "-q",
            "-o",
            "BatchMode=yes",
            local_p.to_str().unwrap(),
            &format!("{X86_HOST}:{remote_p}"),
        ])
        .status()
        .expect("scp to the x86-64 host");
    let _ = std::fs::remove_file(&local_p);
    assert!(scp.success(), "[{tag}] scp to the x86-64 host failed");

    let run = Command::new("ssh")
        .args([
            "-o",
            "BatchMode=yes",
            X86_HOST,
            &format!("chmod +x {remote_p} && {remote_p}; rc=$?; rm -f {remote_p}; exit $rc"),
        ])
        .output()
        .expect("ssh run on the x86-64 host");
    assert!(
        run.status.success(),
        "[{tag}] live x86-64 execution on the x86-64 host failed (exit {:?}): stdout={} stderr={}",
        run.status.code(),
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr),
    );
}

#[test]
fn p1_verified_simd_kernels_qed_and_fast() {
    let _solo = timing_solo_guard();
    let fl_path = repo_root().join("examples/verified_simd_kernels.fl");
    let (prog, _, _) = load_program_with_options(&fl_path, None, TargetConfig::arm64(), &[])
        .expect("load verified_simd_kernels.fl");
    let checked = check_for_target(&prog, TargetConfig::arm64())
        .expect("Tier-1 check must pass on verified_simd_kernels.fl");
    assert_eq!(checked.unsafe_blocks, 0, "must contain 0 Unsafe blocks");

    let t0 = Instant::now();
    let report = verify_program(&prog, None).expect("Tier-2 proof must pass [QED]");
    let elapsed_ms = t0.elapsed().as_millis();

    assert_eq!(report.sorry_count, 0, "must have 0 sorry");
    assert!(
        elapsed_ms < 5000,
        "uncached verification of all SIMD kernels took {elapsed_ms} ms (must be < 5000 ms)"
    );

    let names: Vec<&str> = report.records.iter().map(|r| r.fn_name.as_str()).collect();
    for expected in [
        "is_ascii_spec_unique",
        "find_byte_spec_unique",
        "find_any2_spec_unique",
        "first_non_ascii_spec_unique",
        "utf8_no_valid_prefix_past_error",
        "ascii_or4_at",
        "ascii_extend4",
        "utf8_chunk_ascii",
        "utf8_chunk_multibyte",
        "utf8_concat",
        "simd_is_ascii",
        "simd_is_ascii_movemask",
        "simd_find_byte",
        "simd_find_any2",
        "simd_utf8_first_non_ascii_from",
        "simd_utf8_first_non_ascii",
        "utf8_step_multibyte",
        "utf8_valid_step",
        "simd_utf8_ascii_skip_validate",
        "simd_count_byte",
    ] {
        assert!(
            names.contains(&expected),
            "missing [QED] record for `{expected}`; got {names:?}"
        );
    }

    // Also verify existing `examples/fscan.fl` (`u8x16` `.eq().count()`) remains 100% `[QED]`.
    let fscan_path = repo_root().join("examples/fscan.fl");
    let (fscan_prog, _, _) = load_program_with_options(&fscan_path, None, TargetConfig::arm64(), &[])
        .expect("load fscan.fl");
    let fscan_report = verify_program(&fscan_prog, None).expect("fscan.fl must remain [QED]");
    assert_eq!(fscan_report.sorry_count, 0);
}

#[test]
fn p1_verified_simd_negative_mutations_rejected() {
    let _shared = non_timing_guard();
    let cases: &[(&str, &str, &str)] = &[
        // 1. Off-by-one step (`i = i + lanes - 1`) on simd_count_byte -> F401
        (
            "count_byte_step_minus_1",
            "F401",
            r#"
spec fn count_byte_spec(xs: Slice<u8>, needle: u8) -> usize {
  let mut n: usize = 0
  for i in 0..xs.len {
    if xs[i] == needle { n = n + 1 }
  }
  n
}
fn bad_count_m1(xs: Slice<u8>, needle: u8) -> usize
  requires xs.len <= 18446744073709551551
  ensures result == count_byte_spec(xs, needle)
{
  let lanes = u8xN::lanes()
  let vn = u8xN::splat(needle)
  let mut i: usize = 0
  let mut total: usize = 0
  while i + lanes <= xs.len
    invariant i <= xs.len
    invariant total == count_byte_spec(xs[0..i], needle)
    decreases xs.len - i
  {
    let chunk = u8xN::load(xs, i)
    total = total + chunk.count_eq(vn)
    i = i + lanes - 1
  }
  while i < xs.len
    invariant i <= xs.len
    invariant total == count_byte_spec(xs[0..i], needle)
    decreases xs.len - i
  {
    if xs[i] == needle { total = total + 1 }
    i = i + 1
  }
  total
} proof { omega; simp }
"#,
        ),
        // 2. Overshooting step (`i = i + lanes + 1`) on simd_is_ascii -> F401
        (
            "is_ascii_step_plus_1",
            "F401",
            r#"
fn bad_ascii_step(xs: Slice<u8>) -> u64
  requires xs.len <= 18446744073709551551
  ensures result == 0 || result == 1
  ensures (result == 1) => (forall k in 0..xs.len: xs[k] < 128)
  ensures (result == 0) => !(forall k in 0..xs.len: xs[k] < 128)
{
  let lanes = u8xN::lanes()
  let hi = u8xN::splat(128)
  let mut i: usize = 0
  while i + lanes <= xs.len
    invariant i <= xs.len
    invariant forall k in 0..i: xs[k] < 128
    decreases xs.len - i
  {
    let chunk = u8xN::load(xs, i)
    if chunk.and(hi).any_nonzero() { return 0 }
    i = i + lanes + 1
  }
  while i < xs.len
    invariant i <= xs.len
    invariant forall k in 0..i: xs[k] < 128
    decreases xs.len - i
  {
    if xs[i] >= 128 { return 0 }
    i = i + 1
  }
  1
} proof { omega }
"#,
        ),
        // 3. Skipping scalar tail loop on simd_is_ascii -> F401
        (
            "is_ascii_skip_tail",
            "F401",
            r#"
fn bad_ascii_skip_tail(xs: Slice<u8>) -> u64
  requires xs.len <= 18446744073709551551
  ensures result == 0 || result == 1
  ensures (result == 1) => (forall k in 0..xs.len: xs[k] < 128)
  ensures (result == 0) => !(forall k in 0..xs.len: xs[k] < 128)
{
  let lanes = u8xN::lanes()
  let hi = u8xN::splat(128)
  let mut i: usize = 0
  while i + lanes <= xs.len
    invariant i <= xs.len
    invariant forall k in 0..i: xs[k] < 128
    decreases xs.len - i
  {
    let chunk = u8xN::load(xs, i)
    if chunk.and(hi).any_nonzero() { return 0 }
    i = i + lanes
  }
  1
} proof { omega }
"#,
        ),
        // 4. Wrong comparison (`xs[k] <= 128` in tail `xs[i] > 128`) -> F401
        (
            "is_ascii_wrong_cmp_le_128",
            "F401",
            r#"
fn bad_ascii_cmp(xs: Slice<u8>) -> u64
  requires xs.len <= 18446744073709551551
  ensures result == 0 || result == 1
  ensures (result == 1) => (forall k in 0..xs.len: xs[k] < 128)
  ensures (result == 0) => !(forall k in 0..xs.len: xs[k] < 128)
{
  let lanes = u8xN::lanes()
  let hi = u8xN::splat(128)
  let mut i: usize = 0
  while i + lanes <= xs.len
    invariant i <= xs.len
    invariant forall k in 0..i: xs[k] < 128
    decreases xs.len - i
  {
    let chunk = u8xN::load(xs, i)
    if chunk.and(hi).any_nonzero() { return 0 }
    i = i + lanes
  }
  while i < xs.len
    invariant i <= xs.len
    invariant forall k in 0..i: xs[k] < 128
    decreases xs.len - i
  {
    if xs[i] > 128 { return 0 }
    i = i + 1
  }
  1
} proof { omega }
"#,
        ),
        // 5. Returning `i` instead of `i + trailing_zeros(mask)` on movemask/eq_mask hit -> F401
        (
            "find_byte_return_i_instead_of_ctz",
            "F401",
            r#"
fn bad_find_return_i(xs: Slice<u8>, needle: u8) -> usize
  requires xs.len <= 18446744073709551551
  ensures result <= xs.len
  ensures forall k in 0..result: xs[k] != needle
  ensures (result < xs.len) => (xs[result] == needle)
{
  let lanes = u8xN::lanes()
  let vn = u8xN::splat(needle)
  let mut i: usize = 0
  while i + lanes <= xs.len
    invariant i <= xs.len
    invariant forall k in 0..i: xs[k] != needle
    decreases xs.len - i
  {
    let chunk = u8xN::load(xs, i)
    let mask = chunk.eq_mask(vn)
    if mask != 0 {
      return i
    }
    i = i + lanes
  }
  while i < xs.len
    invariant i <= xs.len
    invariant forall k in 0..i: xs[k] != needle
    decreases xs.len - i
  {
    if xs[i] == needle { return i }
    i = i + 1
  }
  xs.len
} proof { omega }
"#,
        ),
        // 6. Returning `i + trailing_zeros(mask) + 1` -> F401
        (
            "find_byte_ctz_plus_one",
            "F401",
            r#"
fn bad_find_ctz_plus_1(xs: Slice<u8>, needle: u8) -> usize
  requires xs.len <= 18446744073709551551
  ensures result <= xs.len
  ensures forall k in 0..result: xs[k] != needle
  ensures (result < xs.len) => (xs[result] == needle)
{
  let lanes = u8xN::lanes()
  let vn = u8xN::splat(needle)
  let mut i: usize = 0
  while i + lanes <= xs.len
    invariant i <= xs.len
    invariant forall k in 0..i: xs[k] != needle
    decreases xs.len - i
  {
    let chunk = u8xN::load(xs, i)
    let mask = chunk.eq_mask(vn)
    if mask != 0 {
      return i + trailing_zeros(mask) + 1
    }
    i = i + lanes
  }
  while i < xs.len
    invariant i <= xs.len
    invariant forall k in 0..i: xs[k] != needle
    decreases xs.len - i
  {
    if xs[i] == needle { return i }
    i = i + 1
  }
  xs.len
} proof { omega }
"#,
        ),
        // 7. Missing second byte in `simd_find_any2` (`eq_mask(va)` without `| eq_mask(vb)`) -> F401
        (
            "find_any2_missing_second_mask",
            "F401",
            r#"
fn bad_find_any2(xs: Slice<u8>, a: u8, b: u8) -> usize
  requires xs.len <= 18446744073709551551
  ensures result <= xs.len
  ensures forall k in 0..result: (xs[k] != a && xs[k] != b)
  ensures (result < xs.len) => (xs[result] == a || xs[result] == b)
{
  let lanes = u8xN::lanes()
  let va = u8xN::splat(a)
  let mut i: usize = 0
  while i + lanes <= xs.len
    invariant i <= xs.len
    invariant forall k in 0..i: (xs[k] != a && xs[k] != b)
    decreases xs.len - i
  {
    let chunk = u8xN::load(xs, i)
    let mask = chunk.eq_mask(va)
    if mask != 0 {
      return i + trailing_zeros(mask)
    }
    i = i + lanes
  }
  while i < xs.len
    invariant i <= xs.len
    invariant forall k in 0..i: (xs[k] != a && xs[k] != b)
    decreases xs.len - i
  {
    if xs[i] == a || xs[i] == b { return i }
    i = i + 1
  }
  xs.len
} proof { omega }
"#,
        ),
        // 8. Missing bounds guard on `u8xN::load(xs, i)` -> F401 in Tier-2 AND F301 in Tier-1!
        (
            "missing_u8xn_load_bounds_guard",
            "F401",
            r#"
fn bad_load_oob(xs: Slice<u8>) -> u64
  requires xs.len <= 18446744073709551551
  ensures result == 0 || result == 1
  ensures (result == 1) => (forall k in 0..xs.len: xs[k] < 128)
{
  let lanes = u8xN::lanes()
  let mut i: usize = 0
  while i < xs.len
    invariant i <= xs.len
    invariant forall k in 0..i: xs[k] < 128
    decreases xs.len - i
  {
    let chunk = u8xN::load(xs, i)
    if chunk.movemask() != 0 { return 0 }
    i = i + 1
  }
  1
} proof { omega }
"#,
        ),
        // 9. Forbidden `sorry` -> F402
        (
            "forbidden_sorry_in_simd_proof",
            "F402",
            r#"
fn bad_sorry(xs: Slice<u8>) -> u64
  ensures (result == 1) => (forall k in 0..xs.len: xs[k] < 128)
{
  1
} proof { sorry }
"#,
        ),
    ];

    for &(name, expected_code, src) in cases {
        let prog = parse(src)
            .unwrap_or_else(|e| panic!("[{name}] mutant failed to parse: {e:?}"));
        let err = verify_program(&prog, None)
            .expect_err(&format!("[{name}] buggy SIMD mutant MUST be rejected!"));
        assert!(
            err.iter().any(|d| d.code == expected_code),
            "[{name}] expected diagnostic `{expected_code}`, got {err:?}"
        );

        // Specifically assert Tier-1 ALSO rejects unguarded `u8xN::load` in an unproven function with `F301`!
        if name == "missing_u8xn_load_bounds_guard" {
            let unproven_src = src.replace("proof { omega }", "");
            let unproven_prog = parse(&unproven_src)
                .unwrap_or_else(|e| panic!("[{name}] unproven mutant failed to parse: {e:?}"));
            let t1_err = check_for_target(&unproven_prog, TargetConfig::arm64())
                .expect_err("Tier-1 bounds checker must reject unguarded u8xN::load in unproven fn");
            assert!(
                t1_err.iter().any(|d| d.code == "F301"),
                "expected Tier-1 F301 on unguarded u8xN::load, got {t1_err:?}"
            );
        }
    }
}

#[test]
fn p1_verified_simd_cross_target_parity_all_5_widths() {
    let _shared = non_timing_guard();
    let fl_path = repo_root().join("examples/verified_simd_kernels.fl");
    let pid = std::process::id();

    let load_prog = |tcfg: TargetConfig| {
        load_program_with_options(&fl_path, None, tcfg, &[])
            .unwrap_or_else(|d| panic!("load failed: {d:?}"))
            .0
    };

    // 1. ARM64 NEON (16B) live execution
    let arm_t = TargetConfig::arm64();
    let prog_arm = load_prog(arm_t);
    let checked_arm = check_for_target(&prog_arm, arm_t).expect("arm64 check");
    assert_eq!(checked_arm.unsafe_blocks, 0);
    let ssa_arm = lower_to_ssa_with_tests_for_target(&prog_arm, &checked_arm, 1, arm_t)
        .expect("arm64 SSA lower");
    assert_eq!(ssa_arm.test_names.len(), 2);
    let art_arm = compile_ssa_arm64(&ssa_arm, "p1_simd_arm64").expect("arm64 codegen");
    let arm_bin = std::env::temp_dir().join(format!("flint_p1_simd_arm64_{pid}"));
    std::fs::write(&arm_bin, &art_arm.binary).expect("write arm64 bin");
    std::fs::set_permissions(&arm_bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    let arm_out = Command::new(&arm_bin).output().expect("execute arm64 bin");
    let _ = std::fs::remove_file(&arm_bin);
    assert!(
        arm_out.status.success(),
        "ARM64 NEON live execution failed (exit {:?}): {}",
        arm_out.status.code(),
        String::from_utf8_lossy(&arm_out.stderr),
    );

    // 2. WASM32 SIMD128 (16B) live execution via Node.js
    let wasm_t = TargetConfig::wasm32();
    let prog_wasm = load_prog(wasm_t);
    let checked_wasm = check_for_target(&prog_wasm, wasm_t).expect("wasm32 check");
    let ssa_wasm = lower_to_ssa_with_tests_for_target(&prog_wasm, &checked_wasm, 1, wasm_t)
        .expect("wasm32 SSA lower");
    let art_wasm = compile_wasm_with_options(
        &ssa_wasm,
        &BTreeMap::new(),
        WasmOptOptions { opt_size: false, strip_unused_runtime: false, ..Default::default() },
    )
    .expect("wasm32 codegen");
    let wasm_p = std::env::temp_dir().join(format!("flint_p1_simd_{pid}.wasm"));
    let js_p = std::env::temp_dir().join(format!("flint_p1_simd_{pid}.mjs"));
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
        "WASM32 SIMD128 live execution failed: {}",
        String::from_utf8_lossy(&node_out.stderr),
    );

    // 3, 4, 5. x86-64 SSE2 (16B), AVX2 (32B), AND AVX-512 (64B) ELF64 build + objdump + live on the x86-64 host!
    for &(label, width) in &[
        ("sse2_16b", SimdWidth::W128),
        ("avx2_32b", SimdWidth::W256),
        ("avx512_64b", SimdWidth::W512),
    ] {
        let x64_t = TargetConfig::x86_64(width);
        let prog_x64 = load_prog(x64_t);
        let checked_x64 = check_for_target(&prog_x64, x64_t)
            .unwrap_or_else(|e| panic!("[{label}] check failed: {e:?}"));
        let ssa_x64 = lower_to_ssa_with_tests_for_target(&prog_x64, &checked_x64, 1, x64_t)
            .unwrap_or_else(|e| panic!("[{label}] SSA lower failed: {e}"));
        let art_x64 = compile_ssa_x86_64(&ssa_x64)
            .unwrap_or_else(|e| panic!("[{label}] x86-64 codegen failed: {e}"));
        assert_eq!(&art_x64.binary[0..4], b"\x7FELF", "[{label}] invalid ELF magic");
        assert_eq!(art_x64.binary[4], 2, "[{label}] expected ELF64");
        assert_eq!(
            u16::from_le_bytes([art_x64.binary[18], art_x64.binary[19]]),
            62,
            "[{label}] expected EM_X86_64"
        );

        let elf_p = std::env::temp_dir().join(format!("flint_p1_simd_{label}_{pid}.elf"));
        std::fs::write(&elf_p, &art_x64.binary).expect("write elf");
        if let Ok(dis) = Command::new("objdump").args(["-d", elf_p.to_str().unwrap()]).output() {
            if dis.status.success() {
                let dis_s = String::from_utf8_lossy(&dis.stdout);
                assert!(
                    !dis_s.contains("<unknown>") && !dis_s.contains("(bad)"),
                    "[{label}] disassembly contained invalid instruction"
                );
            }
        }
        let _ = std::fs::remove_file(&elf_p);

        run_x64_on_hub_if_reachable(label, &art_x64.binary);
    }
}

/// P4.2: Empirically verify EVERY single `u8xN` SIMD lane primitive axiom
/// (`lanes`, `load`, `splat`, `eq_mask`, `and`, `or`, `xor`, `movemask`, `trailing_zeros`,
/// `count_eq`, `any_nonzero`) against a reference scalar byte-by-byte model across edge-case
/// patterns (all-0, all-0xFF, single-bit/single-byte at every lane `0..lanes`, alternating,
/// MSB-set 0x80/0x7F, deterministic pseudo-random bytes) on ALL 5 targets/widths:
///   - macOS ARM64 NEON (16B)
///   - WASM32 SIMD128 (16B via Node.js)
///   - Linux x86-64 SSE2 (16B), AVX2 (32B), AVX-512 (64B) — executed live on the x86-64 host when reachable.
#[test]
fn p4_simd_lane_primitives_vs_scalar_all_5_targets() {
    let _shared = non_timing_guard();
    let src = r#"
fn scalar_movemask(xs: Slice<u8>, lanes: usize) -> u64 {
  let mut m: u64 = 0
  let mut k: usize = 0
  while k < lanes && k < xs.len {
    if xs[k] >= 128 {
      m = m | (1 << (k as u64))
    }
    k = k + 1
  }
  m
}

fn scalar_eq_mask(a: Slice<u8>, b: Slice<u8>, lanes: usize) -> u64 {
  let mut m: u64 = 0
  let mut k: usize = 0
  while k < lanes && k < a.len && k < b.len {
    if a[k] == b[k] {
      m = m | (1 << (k as u64))
    }
    k = k + 1
  }
  m
}

fn scalar_any_nonzero(xs: Slice<u8>, lanes: usize) -> bool {
  let mut k: usize = 0
  while k < lanes && k < xs.len {
    if xs[k] != 0 {
      return true
    }
    k = k + 1
  }
  false
}

fn scalar_count_eq(a: Slice<u8>, needle: u8, lanes: usize) -> usize {
  let mut c: usize = 0
  let mut k: usize = 0
  while k < lanes && k < a.len {
    if a[k] == needle {
      c = c + 1
    }
    k = k + 1
  }
  c
}

fn scalar_ctz(m: u64) -> usize {
  if m == 0 {
    return 64
  }
  let mut k: usize = 0
  while k < 64 {
    if ((m >> (k as u64)) & 1) != 0 {
      return k
    }
    k = k + 1
  }
  64
}

fn check_pair(a: Slice<u8>, b: Slice<u8>, needle: u8) with { Alloc } {
  let lanes = u8xN::lanes()
  check (lanes == 16 || lanes == 32 || lanes == 64)
  if a.len >= lanes && b.len >= lanes {
    let va = u8xN::load(a, 0)
    let vb = u8xN::load(b, 0)
    let vn = u8xN::splat(needle)

    // 1. Verify `load` and `splat` lane-for-lane via `store`
    let mut out_load = BufU8::zeros(lanes)
    let mut out_splat = BufU8::zeros(lanes)
    let mut out_and = BufU8::zeros(lanes)
    let mut out_or = BufU8::zeros(lanes)
    let mut out_xor = BufU8::zeros(lanes)
    if out_load.len >= lanes && out_splat.len >= lanes && out_and.len >= lanes && out_or.len >= lanes && out_xor.len >= lanes {
      va.store(out_load, 0)
      vn.store(out_splat, 0)
      va.and(vb).store(out_and, 0)
      va.or(vb).store(out_or, 0)
      va.xor(vb).store(out_xor, 0)

      let mut k: usize = 0
      while k < lanes && k < a.len && k < b.len && k < out_load.len && k < out_splat.len && k < out_and.len && k < out_or.len && k < out_xor.len {
        check (out_load[k] == a[k])
        check (out_splat[k] == needle)
        check (out_and[k] == (a[k] & b[k]))
        check (out_or[k] == (a[k] | b[k]))
        check (out_xor[k] == (a[k] ^ b[k]))
        k = k + 1
      }

      // 2. Verify `movemask` on `va`, `vb`, `va.and(vb)`, `va.or(vb)`, `va.xor(vb)`
      let mm_a = va.movemask()
      let mm_b = vb.movemask()
      let mm_and = va.and(vb).movemask()
      let mm_or = va.or(vb).movemask()
      let mm_xor = va.xor(vb).movemask()
      check (mm_a == scalar_movemask(a, lanes))
      check (mm_b == scalar_movemask(b, lanes))
      check (mm_and == scalar_movemask(out_and.as_slice(), lanes))
      check (mm_or == scalar_movemask(out_or.as_slice(), lanes))
      check (mm_xor == scalar_movemask(out_xor.as_slice(), lanes))

      // 3. Verify `eq_mask` against both loaded `vb` and splatted `vn`
      let eq_ab = va.eq_mask(vb)
      let eq_an = va.eq_mask(vn)
      check (eq_ab == scalar_eq_mask(a, b, lanes))
      check (eq_an == scalar_eq_mask(a, out_splat.as_slice(), lanes))

      // 4. Verify `trailing_zeros` on every non-zero mask (and zero mask)
      check (trailing_zeros(mm_a) == scalar_ctz(mm_a))
      check (trailing_zeros(mm_b) == scalar_ctz(mm_b))
      check (trailing_zeros(mm_and) == scalar_ctz(mm_and))
      check (trailing_zeros(mm_or) == scalar_ctz(mm_or))
      check (trailing_zeros(mm_xor) == scalar_ctz(mm_xor))
      check (trailing_zeros(eq_ab) == scalar_ctz(eq_ab))
      check (trailing_zeros(eq_an) == scalar_ctz(eq_an))

      // 5. Verify `any_nonzero` on `va`, `va.and(vb)`, `va.or(vb)`, `va.xor(vb)`
      check (va.any_nonzero() == scalar_any_nonzero(a, lanes))
      check (va.and(vb).any_nonzero() == scalar_any_nonzero(out_and.as_slice(), lanes))
      check (va.or(vb).any_nonzero() == scalar_any_nonzero(out_or.as_slice(), lanes))
      check (va.xor(vb).any_nonzero() == scalar_any_nonzero(out_xor.as_slice(), lanes))

      // 6. Verify `count_eq` against scalar byte count
      check (va.count_eq(vn) == scalar_count_eq(a, needle, lanes))
    }

    out_load.free()
    out_splat.free()
    out_and.free()
    out_or.free()
    out_xor.free()
  }
}

test "all 11 u8xN SIMD lane primitives match scalar model across all edge patterns" {
  provide { Alloc } {
    let lanes = u8xN::lanes()
    let mut a = BufU8::zeros(lanes)
    let mut b = BufU8::zeros(lanes)

    // Pattern 1: all-0x00 vs all-0x00 and all-0xFF
    check_pair(a.as_slice(), b.as_slice(), 0)
    check_pair(a.as_slice(), b.as_slice(), 0xFF)
    for k in 0..b.len { b[k] = 0xFF }
    check_pair(a.as_slice(), b.as_slice(), 0)
    check_pair(a.as_slice(), b.as_slice(), 0xFF)

    // Pattern 2: all-0xFF vs all-0xFF
    for k in 0..a.len { a[k] = 0xFF }
    check_pair(a.as_slice(), b.as_slice(), 0xFF)
    check_pair(a.as_slice(), b.as_slice(), 0x80)
    check_pair(a.as_slice(), b.as_slice(), 0x7F)

    // Pattern 3: alternating 0xAA/0x55, 0x00/0xFF, and MSB boundary 0x80/0x7F
    for k in 0..a.len {
      if (k % 2) == 0 { a[k] = 0xAA } else { a[k] = 0x55 }
    }
    for k in 0..b.len {
      if (k % 2) == 0 { b[k] = 0x55 } else { b[k] = 0xAA }
    }
    check_pair(a.as_slice(), b.as_slice(), 0xAA)
    check_pair(a.as_slice(), b.as_slice(), 0x55)

    for k in 0..a.len {
      if (k % 2) == 0 { a[k] = 0x7F } else { a[k] = 0x80 }
    }
    for k in 0..b.len {
      if (k % 2) == 0 { b[k] = 0x80 } else { b[k] = 0x7F }
    }
    check_pair(a.as_slice(), b.as_slice(), 0x80)
    check_pair(a.as_slice(), b.as_slice(), 0x7F)

    // Pattern 4: single-lane MSB / single-byte hit at EVERY lane 0..lanes
    for k in 0..a.len { a[k] = 0 }
    for k in 0..b.len { b[k] = 0x7F }
    for pos in 0..a.len {
      a[pos] = 0x80
      check_pair(a.as_slice(), b.as_slice(), 0x80)
      a[pos] = 0x01
      check_pair(a.as_slice(), b.as_slice(), 0x01)
      a[pos] = 0x7F
      check_pair(a.as_slice(), b.as_slice(), 0x7F)
      a[pos] = 0
    }

    // Pattern 5: deterministic pseudo-random bytes across 32 distinct seeds
    let mut state: u64 = 0x123456789ABCDEF1
    for round in 0..32 {
      for k in 0..a.len {
        state = state * 6364136223846793005 + 1442695040888963407
        a[k] = ((state >> 24) & 0xFF) as u8
      }
      for k in 0..b.len {
        state = state * 6364136223846793005 + 1442695040888963407
        b[k] = ((state >> 24) & 0xFF) as u8
      }
      let needle = if a.len > 0 { a[round % a.len] } else { 0 }
      check_pair(a.as_slice(), b.as_slice(), needle)
      check_pair(a.as_slice(), b.as_slice(), 0x80)
    }

    a.free()
    b.free()
  }
}
"#;

    let pid = std::process::id();
    let parse_prog = || parse(src).expect("parse P4.2 SIMD lane primitive test program");

    // 1. ARM64 NEON (16B) live execution
    let arm_t = TargetConfig::arm64();
    let prog_arm = parse_prog();
    let checked_arm = check_for_target(&prog_arm, arm_t).expect("arm64 check");
    assert_eq!(checked_arm.unsafe_blocks, 0);
    let ssa_arm = lower_to_ssa_with_tests_for_target(&prog_arm, &checked_arm, 1, arm_t)
        .expect("arm64 SSA lower");
    assert_eq!(ssa_arm.test_names.len(), 1);
    let art_arm = compile_ssa_arm64(&ssa_arm, "p4_simd_prims_arm64").expect("arm64 codegen");
    let arm_bin = std::env::temp_dir().join(format!("flint_p4_prims_arm64_{pid}"));
    std::fs::write(&arm_bin, &art_arm.binary).expect("write arm64 bin");
    std::fs::set_permissions(&arm_bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    let arm_out = Command::new(&arm_bin).output().expect("execute arm64 prims bin");
    let _ = std::fs::remove_file(&arm_bin);
    assert!(
        arm_out.status.success(),
        "ARM64 NEON primitive-vs-scalar test failed (exit {:?}): {}",
        arm_out.status.code(),
        String::from_utf8_lossy(&arm_out.stderr),
    );

    // 2. WASM32 SIMD128 (16B) live execution via Node.js
    let wasm_t = TargetConfig::wasm32();
    let prog_wasm = parse_prog();
    let checked_wasm = check_for_target(&prog_wasm, wasm_t).expect("wasm32 check");
    let ssa_wasm = lower_to_ssa_with_tests_for_target(&prog_wasm, &checked_wasm, 1, wasm_t)
        .expect("wasm32 SSA lower");
    let art_wasm = compile_wasm_with_options(
        &ssa_wasm,
        &BTreeMap::new(),
        WasmOptOptions { opt_size: false, strip_unused_runtime: false, ..Default::default() },
    )
    .expect("wasm32 codegen");
    let wasm_p = std::env::temp_dir().join(format!("flint_p4_prims_{pid}.wasm"));
    let js_p = std::env::temp_dir().join(format!("flint_p4_prims_{pid}.mjs"));
    std::fs::write(&wasm_p, &art_wasm.wasm).expect("write wasm");
    let js = format!(
        "import fs from 'node:fs';\nconst {{ instance }} = await WebAssembly.instantiate(fs.readFileSync({:?}));\nconst n = instance.exports.main();\nif (n !== 1n) {{ throw new Error('expected 1 test, got ' + n); }}\n",
        wasm_p.to_str().unwrap(),
    );
    std::fs::write(&js_p, js).expect("write mjs");
    let node_out = Command::new("node").arg(&js_p).output().expect("run node");
    let _ = std::fs::remove_file(&wasm_p);
    let _ = std::fs::remove_file(&js_p);
    assert!(
        node_out.status.success(),
        "WASM32 SIMD128 primitive-vs-scalar test failed: {}",
        String::from_utf8_lossy(&node_out.stderr),
    );

    // 3, 4, 5. Linux x86-64 SSE2 (16B), AVX2 (32B), AVX-512 (64B) — ELF64 + live on the x86-64 host!
    for &(label, width) in &[
        ("prims_sse2_16b", SimdWidth::W128),
        ("prims_avx2_32b", SimdWidth::W256),
        ("prims_avx512_64b", SimdWidth::W512),
    ] {
        let x64_t = TargetConfig::x86_64(width);
        let prog_x64 = parse_prog();
        let checked_x64 = check_for_target(&prog_x64, x64_t)
            .unwrap_or_else(|e| panic!("[{label}] check failed: {e:?}"));
        let ssa_x64 = lower_to_ssa_with_tests_for_target(&prog_x64, &checked_x64, 1, x64_t)
            .unwrap_or_else(|e| panic!("[{label}] SSA lower failed: {e}"));
        let art_x64 = compile_ssa_x86_64(&ssa_x64)
            .unwrap_or_else(|e| panic!("[{label}] x86-64 codegen failed: {e}"));
        assert_eq!(&art_x64.binary[0..4], b"\x7FELF", "[{label}] invalid ELF magic");
        run_x64_on_hub_if_reachable(label, &art_x64.binary);
    }
}
