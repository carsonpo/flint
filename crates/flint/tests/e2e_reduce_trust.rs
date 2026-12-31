#![forbid(unsafe_code)]
//! End-to-end tests for Reduce Trust
//!   Part A: Machine-checked proofs of all 11 SIMD symbolic rules directly from exact
//!           byte-level (`0..=255`) arithmetic & bitwise semantics (`examples/verified_simd_rules.fl`).
//!   Part B: Machine-checked core integer arithmetic, base-2^32 multi-limb `BigInt`,
//!           signed `BigInt`, Euclidean GCD, Farkas linear-combination checker & soundness,
//!           and Chvatal-Gomory GCD-cut checker & soundness (`examples/verified_checker_arith.fl`).
//!   Part C: Cross-target live execution (ARM64 + WASM32 + x86-64 ELF64) and parallel
//!           negative mutation tests verifying BOTH `flint` (`F401`) AND standalone
//!           `flint-check-proof --source --strict-termination` reject broken SIMD rules
//!           and broken checker arithmetic.

mod common;
use common::X86_HOST;
use flint_check::check_for_target;
use flint_core::{SimdWidth, TargetConfig};
use flint_ir::lower_to_ssa_with_tests_for_target;
use flint_syntax::load_program_with_options;
use flint_x86_64::compile_ssa_x86_64;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

static TMP_ID: AtomicUsize = AtomicUsize::new(0);

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn flint_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_flint"))
}

fn check_proof_bin() -> PathBuf {
    let mut p = flint_bin();
    p.set_file_name("flint-check-proof");
    assert!(
        p.exists(),
        "flint-check-proof binary missing at `{}` (build with `cargo build --release --bin flint-check-proof`)",
        p.display()
    );
    p
}

fn tmp_dir(tag: &str) -> PathBuf {
    let id = TMP_ID.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!(
        "flint_item21_{tag}_{}_{id}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&d);
    d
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
    let local_p = std::env::temp_dir().join(format!("flint_item21_{tag}_{pid}.elf"));
    let remote_p = format!("/tmp/flint_item21_{tag}_{pid}.elf");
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

fn verify_example_strict(tag: &str, rel_path: &str, expected_items: &[&str]) {
    let root = workspace_root();
    let fl_path = root.join(rel_path);
    let d = tmp_dir(tag);
    let trace_path = d.join(format!("{tag}_trace.json"));

    // 1. `flint check --no-cache --strict-termination`
    let t_chk = Instant::now();
    let chk_cmd = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "check",
            "--no-cache",
            "--strict-termination",
            fl_path.to_str().unwrap(),
        ])
        .output()
        .expect("spawn flint check");
    let chk_stdout = String::from_utf8_lossy(&chk_cmd.stdout);
    let chk_stderr = String::from_utf8_lossy(&chk_cmd.stderr);
    assert!(
        chk_cmd.status.success(),
        "[{tag}] flint check --no-cache --strict-termination failed:\nstdout:\n{chk_stdout}\nstderr:\n{chk_stderr}"
    );
    assert!(
        chk_stdout.contains("unsafe blocks: 0"),
        "[{tag}] expected 0 unsafe blocks:\n{chk_stdout}"
    );
    let check_ms = t_chk.elapsed().as_millis();

    // 2. `flint explain --proof --strict-termination --emit-proof-trace`
    let t_exp = Instant::now();
    let exp_cmd = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "explain",
            "--proof",
            "--strict-termination",
            "--emit-proof-trace",
            trace_path.to_str().unwrap(),
            fl_path.to_str().unwrap(),
        ])
        .output()
        .expect("spawn flint explain --proof");
    let exp_stdout = String::from_utf8_lossy(&exp_cmd.stdout);
    let exp_stderr = String::from_utf8_lossy(&exp_cmd.stderr);
    assert!(
        exp_cmd.status.success(),
        "[{tag}] flint explain --proof failed:\nstdout:\n{exp_stdout}\nstderr:\n{exp_stderr}"
    );
    assert!(
        exp_stdout.contains("0 sorry, 0 Unsafe, 0 @trusted"),
        "[{tag}] expected 0 sorry/Unsafe/@trusted:\n{exp_stdout}"
    );
    for item in expected_items {
        assert!(
            exp_stdout.contains(item),
            "[{tag}] missing verified item `{item}` in explain output"
        );
    }
    let explain_ms = t_exp.elapsed().as_millis();

    // 3. Standalone `flint-check-proof --source --strict-termination` (0 unbound fns!)
    let t_pf = Instant::now();
    let pf_cmd = Command::new(check_proof_bin())
        .args([
            "--source",
            fl_path.to_str().unwrap(),
            "--strict-termination",
            trace_path.to_str().unwrap(),
        ])
        .output()
        .expect("spawn flint-check-proof");
    let pf_stdout = String::from_utf8_lossy(&pf_cmd.stdout);
    let pf_stderr = String::from_utf8_lossy(&pf_cmd.stderr);
    let _ = std::fs::remove_dir_all(&d);
    assert!(
        pf_cmd.status.success(),
        "[{tag}] flint-check-proof --source --strict-termination FAILED:\nstdout:\n{pf_stdout}\nstderr:\n{pf_stderr}"
    );
    assert!(
        pf_stdout.starts_with("OK (source-bound): verified "),
        "[{tag}] expected strict source-bound OK (0 unbound fns), got:\n{pf_stdout}"
    );
    let pf_ms = t_pf.elapsed().as_millis();
    eprintln!(
        "[{tag}] strict verification OK: check={check_ms}ms, explain={explain_ms}ms, check-proof={pf_ms}ms ({})",
        pf_stdout.lines().next().unwrap_or("")
    );
}

fn run_live_cross_target(tag: &str, rel_path: &str, expected_test_count: usize) {
    let root = workspace_root();
    let fl_path = root.join(rel_path);

    // 1. Live ARM64 execution via `flint test`
    let arm_out = Command::new(flint_bin())
        .current_dir(&root)
        .args(["test", fl_path.to_str().unwrap()])
        .output()
        .expect("spawn flint test arm64");
    let arm_stdout = String::from_utf8_lossy(&arm_out.stdout);
    let arm_stderr = String::from_utf8_lossy(&arm_out.stderr);
    assert!(
        arm_out.status.success(),
        "[{tag}] ARM64 flint test failed:\nstdout:\n{arm_stdout}\nstderr:\n{arm_stderr}"
    );
    assert!(
        arm_stdout.contains(&format!("OK: {expected_test_count} test(s) passed; 0 failed")),
        "[{tag}] unexpected ARM64 test summary:\n{arm_stdout}"
    );

    // 2. Live WASM32 execution via `flint test --target wasm32`
    let wasm_out = Command::new(flint_bin())
        .current_dir(&root)
        .args(["test", "--target", "wasm32", fl_path.to_str().unwrap()])
        .output()
        .expect("spawn flint test wasm32");
    let wasm_stdout = String::from_utf8_lossy(&wasm_out.stdout);
    let wasm_stderr = String::from_utf8_lossy(&wasm_out.stderr);
    assert!(
        wasm_out.status.success(),
        "[{tag}] WASM32 flint test failed:\nstdout:\n{wasm_stdout}\nstderr:\n{wasm_stderr}"
    );
    assert!(
        wasm_stdout.contains(&format!("OK: {expected_test_count} test(s) passed; 0 failed")),
        "[{tag}] unexpected WASM32 test summary:\n{wasm_stdout}"
    );

    // 3. x86-64 Linux ELF64 codegen (+ live execution on the x86-64 host when reachable)
    let x64_t = TargetConfig::x86_64(SimdWidth::W128);
    let (prog, _, _) = load_program_with_options(&fl_path, None, x64_t, &[])
        .unwrap_or_else(|e| panic!("[{tag}] load x86-64 program failed: {e:?}"));
    let checked = check_for_target(&prog, x64_t)
        .unwrap_or_else(|e| panic!("[{tag}] x86-64 Tier-1 check failed: {e:?}"));
    assert_eq!(checked.unsafe_blocks, 0);
    let ssa = lower_to_ssa_with_tests_for_target(&prog, &checked, 1, x64_t)
        .unwrap_or_else(|e| panic!("[{tag}] x86-64 SSA lower failed: {e}"));
    assert_eq!(ssa.test_names.len(), expected_test_count);
    let art = compile_ssa_x86_64(&ssa)
        .unwrap_or_else(|e| panic!("[{tag}] x86-64 codegen failed: {e}"));
    assert_eq!(&art.binary[0..4], b"\x7FELF", "[{tag}] invalid ELF64 magic");
    run_x64_on_hub_if_reachable(tag, &art.binary);
}

fn assert_rejected_both(tag: &str, src: &str, kind: &str, item: &str) {
    let root = workspace_root();
    let d = tmp_dir(tag);
    let fl_path = d.join(format!("{tag}.fl"));
    let trace_path = d.join(format!("{tag}_forged.json"));
    std::fs::write(&fl_path, src).expect("write mutant source");

    // 1. `flint check --no-cache --strict-termination` MUST reject with F401
    let out = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "check",
            "--no-cache",
            "--strict-termination",
            fl_path.to_str().unwrap(),
        ])
        .output()
        .expect("spawn flint check");
    let comb = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        !out.status.success(),
        "[{tag}] UNSOUND: flint accepted broken/false mutant!\n{comb}"
    );
    assert!(
        comb.contains("F401"),
        "[{tag}] expected F401 rejection from flint, got:\n{comb}"
    );

    // 2. Standalone `flint-check-proof --source --strict-termination` MUST reject forged stub trace
    let ob = if kind == "fn" { "entry_and_postcondition" } else { "goal" };
    let forged = format!(
        r#"{{"format":"flint-proof-trace-v1","source":"{tag}.fl","vcs":[{{"kind":"{kind}","item":"{item}","obligation":"{ob}","arr_bounds":{{}},"hyps":[],"goal":{{"k":"T"}},"proof":{{"k":"true"}}}}]}}"#
    );
    std::fs::write(&trace_path, forged).expect("write forged trace");
    let chk = Command::new(check_proof_bin())
        .args([
            "--source",
            fl_path.to_str().unwrap(),
            "--strict-termination",
            trace_path.to_str().unwrap(),
        ])
        .output()
        .expect("spawn flint-check-proof");
    let _ = std::fs::remove_dir_all(&d);
    assert!(
        !chk.status.success(),
        "[{tag}] UNSOUND: flint-check-proof accepted forged trace for broken mutant!"
    );
}

#[test]
fn item21_part_a_simd_rules_strict_proof_and_live_execution() {
    verify_example_strict(
        "simd_rules",
        "examples/verified_simd_rules.fl",
        &[
            "simd_rule01_lanes_bounds",
            "simd_rule02_load_bounds",
            "simd_rule02_load_model",
            "simd_rule03_splat_semantics",
            "simd_rule03_splat_model",
            "simd_rule04_eq_byte_all_bytes",
            "simd_rule04_eq_mask_u32",
            "simd_rule04_eq_mask_vec_u32",
            "simd_rule04_eq_mask_64",
            "simd_rule05_and_mask0_and_255",
            "simd_rule05_and_high_mask_all_bytes",
            "simd_rule05_and_low_mask_all_bytes",
            "simd_rule05_and_msb_all_bytes",
            "simd_rule05_and_slice_lanes",
            "simd_rule05_noncontiguous_mask_counterexample",
            "simd_rule06_or_all_bytes",
            "simd_rule06_or4_all_bytes",
            "simd_rule06_or_slice_lanes",
            "simd_rule07_xor_all_bytes",
            "simd_rule07_xor_slice_lanes",
            "simd_rule08_msb_equiv_all_bytes",
            "simd_rule08_mask_or_and_bits",
            "simd_rule08_movemask_u32",
            "simd_rule09_ctz_u32",
            "simd_rule09_ctz_64",
            "simd_rule09_eq_mask_first_hit",
            "simd_rule09_eq_mask_first_hit_64",
            "simd_rule09_movemask_first_non_ascii",
            "simd_rule10_count_eq_lanes",
            "simd_rule10_popcount_eq_mask",
            "simd_rule10_eq_mask_popcount",
            "simd_rule11_any_nonzero_lanes",
            "simd_rule11_any_nonzero_and_high_mask",
            "simd_rule11_any_nonzero_xor",
        ],
    );
    run_live_cross_target("simd_rules", "examples/verified_simd_rules.fl", 2);
}

#[test]
fn item21_part_b_checker_arith_strict_proof_and_live_execution() {
    verify_example_strict(
        "checker_arith",
        "examples/verified_checker_arith.fl",
        &[
            "bigint_norm_len",
            "bigint_norm_len4",
            "norm_trailing_zeros_preserve_val4",
            "bigint_cmp_mag_slice",
            "bigint_cmp_mag4",
            "bigint_add_limb_step",
            "bigint_add_mag_slice",
            "bigint_add_mag3",
            "bigint_sub_limb_step",
            "bigint_sub_mag_slice",
            "bigint_sub_mag4",
            "bigint_sub_mag4_checked",
            "bigint_mul_by_limb_slice",
            "bigint_mul_add_step",
            "bigint_mul_mag_2x2",
            "checker_div_rem_u64",
            "checker_div_rem_bit_step",
            "checker_div_ceil_pos_i64",
            "checker_div_floor_pos_i64",
            "checker_gcd_u64",
            "bigint_signed_neg",
            "bigint_signed_cmp",
            "bigint_signed_add",
            "bigint_signed_sub",
            "bigint_signed_mul",
            "farkas_double_sum_swap",
            "farkas_soundness",
            "check_farkas_i64",
            "farkas_checker_refutes_feasible",
            "eq_gcd_soundness",
            "cg_cut_floor_soundness",
            "cg_cut_ceil_soundness",
            "check_eq_gcd_i64",
            "check_cg_cut_i64",
        ],
    );
    run_live_cross_target("checker_arith", "examples/verified_checker_arith.fl", 3);
}

#[test]
fn item21_part_c_negative_mutations_rejected_by_both_tools() {
    let cases: &[(&str, &str, &str, &str)] = &[
        // 1. Broken SIMD Rule 5: off-by-one threshold `t >= 127` for high mask `0x80`
        (
            "bad_simd_rule05_high_mask_off_by_one",
            "theorem",
            "bad_and_hi",
            r#"
theorem bad_and_hi(t: u8)
  ensures ((t & 128) != 0) => (t >= 127)
  ensures (t >= 127) => ((t & 128) != 0)
{
  omega
}
"#,
        ),
        // 2. Broken SIMD Rule 5: false threshold claim on non-contiguous mask `0x55 = 85`
        (
            "bad_simd_rule05_noncontiguous_mask",
            "theorem",
            "bad_noncontig",
            r#"
theorem bad_noncontig(t: u8)
  ensures (t >= 1) => ((t & 85) != 0)
{
  omega
}
"#,
        ),
        // 3. Broken SIMD Rule 6: OR MSB conflated with AND MSB
        (
            "bad_simd_rule06_or_wrong_msb",
            "theorem",
            "bad_or_msb",
            r#"
theorem bad_or_msb(a: u8, b: u8)
  ensures ((a | b) >= 128) => (a >= 128 && b >= 128)
{
  omega
}
"#,
        ),
        // 4. Broken SIMD Rule 7: inverted XOR nonzero rule (`(a ^ b) != 0 => a == b`)
        (
            "bad_simd_rule07_xor_wrong_nonzero",
            "theorem",
            "bad_xor_nz",
            r#"
theorem bad_xor_nz(a: u8, b: u8)
  ensures ((a ^ b) != 0) => (a == b)
{
  omega
}
"#,
        ),
        // 5. Broken SIMD Rule 8: mask AND combinator claimed to satisfy OR semantics
        (
            "bad_simd_rule08_mask_and_as_or",
            "theorem",
            "bad_mask_and",
            r#"
theorem bad_mask_and(m1: u32, m2: u32, k: usize)
  requires k < 32
  ensures ((((m1 >> k) % 2) == 1) || (((m2 >> k) % 2) == 1)) => ((((m1 & m2) >> k) % 2) == 1)
{
  omega
}
"#,
        ),
        // 6. Broken SIMD Rule 11: `any_nonzero` loop misses final lane (`i < lanes - 1`)
        (
            "bad_simd_rule11_any_nonzero_skip_lane",
            "fn",
            "bad_any_nz",
            r#"
fn bad_any_nz(xs: Slice<u8>, base: usize, lanes: usize) -> u64
  requires lanes >= 1 && lanes <= 64
  requires base + lanes <= xs.len
  ensures result == 0 || result == 1
  ensures (result == 0) => (forall k in 0..lanes: xs[base + k] == 0)
{
  let mut i: usize = 0
  while i + 1 < lanes
    invariant i <= lanes && lanes <= 64
    invariant forall k in 0..i: xs[base + k] == 0
    decreases lanes - i
  {
    if xs[base + i] != 0 { return 1 }
    i = i + 1
  }
  0
} proof {
  omega
}
"#,
        ),
        // 7. Broken Checker Arithmetic: dropped carry in base-2^32 limb addition
        (
            "bad_checker_dropped_carry",
            "fn",
            "bad_add_step",
            r#"
fn bad_add_step(av: u32, bv: u32, c: u64, inout out_c: [1]u64) -> u32
  requires c == 0 || c == 1
  ensures out_c[0] == 0 || out_c[0] == 1
  ensures (result as u64) + out_c[0] * 4294967296 == (av as u64) + (bv as u64) + c
{
  let s: u64 = (av as u64) + (bv as u64) + c
  out_c[0] = 0
  let r: u32 = (s % 4294967296) as u32
  r
} proof {
  omega
}
"#,
        ),
        // 8. Broken Checker Arithmetic: wrong borrow flag in base-2^32 limb subtraction
        (
            "bad_checker_wrong_borrow",
            "fn",
            "bad_sub_step",
            r#"
fn bad_sub_step(av: u32, bv: u32, br: u64, inout out_br: [1]u64) -> u32
  requires br == 0 || br == 1
  ensures out_br[0] == 0 || out_br[0] == 1
  ensures (result as u64) + (bv as u64) + br == (av as u64) + out_br[0] * 4294967296
{
  let d: i64 = (av as i64) - (bv as i64) - (br as i64)
  if d < 0 {
    let w: u64 = (d + 4294967296) as u64
    out_br[0] = 0
    let r: u32 = (w % 4294967296) as u32
    return r
  }
  let w: u64 = d as u64
  out_br[0] = 0
  let r: u32 = (w % 4294967296) as u32
  r
} proof {
  omega
}
"#,
        ),
        // 9. Broken Checker Arithmetic: wrong sign on negative + negative signed BigInt add
        (
            "bad_checker_signed_add_wrong_sign",
            "fn",
            "bad_signed_add",
            r#"
spec fn signed_val(neg: u64, mag: u64) -> i128 {
  if neg == 1 { 0 - (mag as i128) } else { mag as i128 }
}
fn bad_signed_add(an: u64, am: u64, bn: u64, bm: u64, inout out: [2]u64) -> i128
  requires (an == 0 || an == 1) && (bn == 0 || bn == 1)
  requires am != 0 || an == 0
  requires bm != 0 || bn == 0
  requires am <= 9000000000000000000 && bm <= 9000000000000000000
  ensures (out[0] == 0) => (result == (out[1] as i128))
  ensures (out[0] == 1) => (result == 0 - (out[1] as i128))
  ensures result == signed_val(an, am) + signed_val(bn, bm)
{
  if an == bn {
    let sm: u64 = am + bm
    out[0] = 0
    out[1] = sm
    return sm as i128
  }
  if am >= bm {
    let dm: u64 = am - bm
    out[0] = if dm == 0 { 0 } else { an }
    out[1] = dm
    if out[0] == 1 { return 0 - (dm as i128) }
    return dm as i128
  }
  let dm: u64 = bm - am
  out[0] = bn
  out[1] = dm
  if bn == 1 { return 0 - (dm as i128) }
  dm as i128
} proof {
  omega
}
"#,
        ),
        // 10. Broken Checker Arithmetic: `div_ceil_pos` truncates positive non-multiple dividend
        (
            "bad_checker_div_ceil_truncates",
            "fn",
            "bad_div_ceil",
            r#"
fn bad_div_ceil(a: i64, d: i64) -> i64
  requires d >= 1 && d <= 1000000
  requires a >= -1000000000 && a <= 1000000000
  ensures (result - 1) * d < a && a <= result * d
{
  if a >= 0 {
    return a / d
  }
  let pos_a: i64 = 0 - a
  let q: i64 = pos_a / d
  let res: i64 = 0 - q
  res
} proof {
  omega
}
"#,
        ),
        // 11. Broken Farkas Checker: accepts negative multiplier `lam[i] == -1`
        (
            "bad_checker_farkas_negative_lambda",
            "fn",
            "bad_farkas_lam",
            r#"
fn bad_farkas_lam(lam: Slice<i64>) -> u64
  ensures result == 0 || result == 1
  ensures (result == 1) => (forall r in 0..lam.len: (lam[r] >= 0 && lam[r] <= 10000))
{
  let mut i: usize = 0
  while i < lam.len
    invariant i <= lam.len
    invariant forall r in 0..i: (lam[r] >= -1 && lam[r] <= 10000)
    decreases lam.len - i
  {
    if lam[i] < -1 || lam[i] > 10000 { return 0 }
    i = i + 1
  }
  1
} proof {
  omega
}
"#,
        ),
        // 12. Broken GCD-Cut Checker: accepts non-dividing coefficient in `eq_gcd`
        (
            "bad_checker_eq_gcd_non_dividing",
            "fn",
            "bad_eq_gcd",
            r#"
fn bad_eq_gcd(a: Slice<i64>, g: i64, n: usize, inout a_div: [64]i64) -> u64
  requires n <= 64 && n <= a.len && g >= 2 && g <= 10000
  ensures result == 0 || result == 1
  ensures (result == 1) => (forall j in 0..n: (a[j] == a_div[j] * g))
{
  let mut j: usize = 0
  while j < n
    invariant j <= n && n <= 64
    invariant forall k in 0..j: (a[k] == a_div[k] * g)
    decreases n - j
  {
    let v: i64 = a[j]
    if v < 0 || v > 10000 { return 0 }
    // Bug: skips `if v % g != 0 { return 0 }`!
    a_div[j] = v / g
    j = j + 1
  }
  1
} proof {
  omega
}
"#,
        ),
    ];

    std::thread::scope(|s| {
        for &(tag, kind, item, src) in cases {
            s.spawn(move || {
                assert_rejected_both(tag, src, kind, item);
            });
        }
    });
}
