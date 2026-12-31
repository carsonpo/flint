//! End-to-end tests for General Bitwise (`&`, `|`, `^`) and Variable Shifts (`<<`, `>>`).
//!
//! Verifies:
//! 1. Sound range facts across `u8`, `u16`, `u32`, `u64`, `usize`.
//! 2. Exact bit-level identities for `u8`, `u16`, and `u32` (discharged via checked RUP certificates
//!    or checked LIA theory axioms, verified independently by `flint-check-proof --source --strict-termination`).
//! 3. Practical verified bitwise/shift functions (bitset set/test/clear, variable-width bitfield
//!    extract, byte-packing round-trip, `spec fn` with general bitwise/shifts) compiled and run natively.
//! 4. Comprehensive negative soundness tests (out-of-range shift counts, left-shift overflow,
//!    false range claims, false bit-level claims, signed negative bitwise range attacks) rejected
//!    with `F401` by BOTH `flint` AND standalone `flint-check-proof --source --strict-termination`.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static TMP_ID: AtomicUsize = AtomicUsize::new(0);

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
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
        "flint-check-proof binary missing at `{}`",
        p.display()
    );
    p
}

fn tmp_dir(tag: &str) -> PathBuf {
    let id = TMP_ID.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!(
        "flint_item8_{tag}_{}_{id}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&d);
    d
}

fn verify_and_check_strict(tag: &str, src: &str) -> (String, String) {
    let d = tmp_dir(tag);
    let fl_path = d.join(format!("{tag}.fl"));
    let trace_path = d.join(format!("{tag}.json"));
    std::fs::write(&fl_path, src).unwrap();

    let out = Command::new(flint_bin())
        .current_dir(workspace_root())
        .args([
            "explain",
            "--proof",
            "--emit-proof-trace",
            trace_path.to_str().unwrap(),
            fl_path.to_str().unwrap(),
        ])
        .output()
        .expect("spawn flint explain --proof");
    assert!(
        out.status.success(),
        "[{tag}] flint explain --proof failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let trace_json = std::fs::read_to_string(&trace_path).expect("read trace");
    let chk = Command::new(check_proof_bin())
        .args([
            trace_path.to_str().unwrap(),
            "--source",
            fl_path.to_str().unwrap(),
            "--strict-termination",
        ])
        .output()
        .expect("spawn flint-check-proof");
    let chk_out = String::from_utf8_lossy(&chk.stdout).to_string();
    let chk_err = String::from_utf8_lossy(&chk.stderr).to_string();
    let _ = std::fs::remove_dir_all(&d);
    assert!(
        chk.status.success(),
        "[{tag}] flint-check-proof --source --strict-termination REJECTED valid trace:\nstdout:\n{chk_out}\nstderr:\n{chk_err}"
    );
    assert!(
        chk_out.starts_with("OK (source-bound): verified "),
        "[{tag}] expected strict source-bound OK, got:\n{chk_out}"
    );
    (trace_json, chk_out)
}

fn assert_rejected_both(tag: &str, src: &str, kind: &str, item: &str) {
    let d = tmp_dir(tag);
    let fl_path = d.join(format!("{tag}.fl"));
    let trace_path = d.join(format!("{tag}_forged.json"));
    std::fs::write(&fl_path, src).unwrap();

    // 1. `flint check --no-cache` MUST reject with F401
    let out = Command::new(flint_bin())
        .current_dir(workspace_root())
        .args(["check", "--no-cache", fl_path.to_str().unwrap()])
        .output()
        .expect("spawn flint check");
    let comb = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        !out.status.success(),
        "[{tag}] UNSOUND: flint accepted false/unsafe statement!\n{comb}"
    );
    assert!(
        comb.contains("F401"),
        "[{tag}] expected F401 rejection in flint, got:\n{comb}"
    );

    // 2. Standalone `flint-check-proof --source --strict-termination` MUST also reject a forged trace
    let ob = if kind == "fn" { "entry_and_postcondition" } else { "goal" };
    let forged = format!(
        r#"{{"format":"flint-proof-trace-v1","source":"{tag}.fl","vcs":[{{"kind":"{kind}","item":"{item}","obligation":"{ob}","arr_bounds":{{}},"hyps":[],"goal":{{"k":"T"}},"proof":{{"k":"true"}}}}]}}"#
    );
    std::fs::write(&trace_path, forged).unwrap();
    let chk = Command::new(check_proof_bin())
        .args([
            trace_path.to_str().unwrap(),
            "--source",
            fl_path.to_str().unwrap(),
            "--strict-termination",
        ])
        .output()
        .expect("spawn flint-check-proof");
    let _ = std::fs::remove_dir_all(&d);
    assert!(
        !chk.status.success(),
        "[{tag}] UNSOUND: flint-check-proof accepted forged trace for false/unsafe source!"
    );
}

#[test]
fn item8_range_facts_all_unsigned_widths() {
    let src = r#"
theorem range_u8(x: u8, y: u8, s: u8)
  requires s < 8
  ensures (x & y) <= x
  ensures (x & y) <= y
  ensures (x | y) >= x
  ensures (x | y) >= y
  ensures (x | y) <= x + y
  ensures (x | y) <= 255
  ensures (x ^ y) <= x + y
  ensures (x ^ y) <= 255
  ensures (x >> s) <= x
{ omega }

theorem range_u16(x: u16, y: u16, s: u16)
  requires s < 16
  ensures (x & y) <= x
  ensures (x & y) <= y
  ensures (x | y) >= x
  ensures (x | y) >= y
  ensures (x | y) <= x + y
  ensures (x | y) <= 65535
  ensures (x ^ y) <= x + y
  ensures (x ^ y) <= 65535
  ensures (x >> s) <= x
{ omega }

theorem range_u32(x: u32, y: u32, s: u32)
  requires s < 32
  ensures (x & y) <= x
  ensures (x & y) <= y
  ensures (x | y) >= x
  ensures (x | y) >= y
  ensures (x | y) <= x + y
  ensures (x | y) <= 4294967295
  ensures (x ^ y) <= x + y
  ensures (x ^ y) <= 4294967295
  ensures (x >> s) <= x
{ omega }

theorem range_u64(x: u64, y: u64, s: u64)
  requires s < 64
  ensures (x & y) <= x
  ensures (x & y) <= y
  ensures (x | y) >= x
  ensures (x | y) >= y
  ensures (x | y) <= x + y
  ensures (x ^ y) <= x + y
  ensures (x >> s) <= x
{ omega }

theorem tight_pow2_bounds(x: u64, y: u64)
  requires x < 16 && y < 16
  ensures (x | y) <= 15
  ensures (x ^ y) <= 15
{ omega }

theorem shl_range_u32(x: u32, s: u32)
  requires s < 16 && x < 65536
  ensures (x << s) >= x
{ omega }

theorem shl_range_u64(x: u64, s: u64)
  requires s < 32 && x < 4294967296
  ensures (x << s) >= x
{ omega }

theorem shl_strict_u32(x: u32, s: u32)
  requires s >= 1 && s < 16 && x >= 1 && x < 65536
  ensures (x << s) >= 2 * x
{ omega }

theorem shr_half_u64(x: u64, s: u64)
  requires s >= 1 && s < 64
  ensures (x >> s) <= x / 2
{ omega }

theorem bit_identities_u64(x: u64, y: u64)
  ensures (x & x) == x
  ensures (x & 0) == 0
  ensures (x | x) == x
  ensures (x | 0) == x
  ensures (x ^ x) == 0
  ensures (x ^ 0) == x
  ensures (x & y) == (y & x)
  ensures (x | y) == (y | x)
  ensures (x ^ y) == (y ^ x)
  ensures (x << 0) == x
  ensures (x >> 0) == x
{ omega }
"#;
    verify_and_check_strict("range_facts", src);
}

#[test]
fn item8_exact_bit_level_u8_u16_u32_with_rup_certs() {
    let src = r#"
theorem xor_cancel_u8(x: u8, y: u8)
  ensures ((x ^ y) ^ y) == x
{ omega }

theorem xor_cancel_u16(x: u16, y: u16)
  ensures ((x ^ y) ^ y) == x
{ omega }

theorem xor_cancel_u32(x: u32, y: u32)
  ensures ((x ^ y) ^ y) == x
{ omega }

theorem add_identities_u8(x: u8, y: u8)
  ensures (x & y) + (x | y) == x + y
  ensures (x ^ y) + 2 * (x & y) == x + y
{ omega }

theorem add_identities_u16(x: u16, y: u16)
  ensures (x & y) + (x | y) == x + y
  ensures (x ^ y) + 2 * (x & y) == x + y
{ omega }

theorem add_identities_u32(x: u32, y: u32)
  ensures (x & y) + (x | y) == x + y
  ensures (x ^ y) + 2 * (x & y) == x + y
{ omega }

theorem mask_partition_u8(x: u8, m: u8)
  ensures ((x & m) | (x & (255 ^ m))) == x
  ensures ((x & 15) | (x & 240)) == x
{ omega }

theorem mask_partition_u16(x: u16, m: u16)
  ensures ((x & m) | (x & (65535 ^ m))) == x
{ omega }

theorem mask_partition_u32(x: u32, m: u32)
  ensures ((x & m) | (x & (4294967295 ^ m))) == x
{ omega }

theorem absorption_u32(x: u32, y: u32)
  ensures ((x | y) & x) == x
  ensures ((x & y) | x) == x
{ omega }

theorem variable_shifts_u32(x: u32, m: u32, s: u32)
  requires s < 32
  ensures ((x >> s) & 1) <= 1
  ensures ((x >> s) << s) <= x
  ensures (x >> s) == x / (1 << s)
  ensures ((x >> s) & 1) == ((x / (1 << s)) % 2)
  ensures ((x & m) >> s) == ((x >> s) & (m >> s))
{ omega }

theorem pack_unpack_u16(hi: u8, lo: u8)
  ensures ((((hi as u16) << 8) | (lo as u16)) >> 8) == (hi as u16)
  ensures ((((hi as u16) << 8) | (lo as u16)) & 255) == (lo as u16)
{ omega }
"#;
    let (trace_json, _chk_out) = verify_and_check_strict("exact_bits_u8_u16_u32", src);
    // Confirm the RUP bit-blasting engine was actually exercised and verified!
    assert!(
        trace_json.contains("\"k\":\"bv_rup\""),
        "expected exact bit-level proofs to emit checked `bv_rup` RUP certificates"
    );
}

#[test]
fn item8_practical_verified_functions_prove_check_and_run_natively() {
    let src = r#"
spec fn bit_at(b: u32, i: u32) -> u32 { (b >> i) & 1 }

fn bitset_test(b: u32, i: u32) -> u32
  requires i < 32
  ensures result <= 1
  ensures result == bit_at(b, i)
{
  (b >> i) & 1
} proof { omega }

fn bitset_set(b: u32, i: u32) -> u32
  requires i < 32
  ensures result >= b
  ensures ((result >> i) & 1) == 1
{
  let mask: u32 = (1 as u32) << i
  b | mask
} proof { omega }

fn bitset_clear(b: u32, i: u32) -> u32
  requires i < 32
  ensures result <= b
  ensures ((result >> i) & 1) == 0
{
  let mask: u32 = (1 as u32) << i
  let inv: u32 = 4294967295 ^ mask
  b & inv
} proof { omega }

fn bitset_toggle_roundtrip(b: u32, i: u32) -> u32
  requires i < 32
  ensures result == b
{
  let mask: u32 = (1 as u32) << i
  let toggled: u32 = b ^ mask
  toggled ^ mask
} proof { omega }

fn pack_u16(hi: u8, lo: u8) -> u16
  ensures (result >> 8) == (hi as u16)
  ensures (result & 255) == (lo as u16)
{
  ((hi as u16) << 8) | (lo as u16)
} proof { omega }

fn extract_field(x: u32, off: u32, width: u32) -> u32
  requires off < 32 && width >= 1 && width <= 16 && off + width <= 32
  ensures result <= (x >> off)
  ensures result < ((1 as u32) << width)
{
  let shifted: u32 = x >> off
  let mask: u32 = ((1 as u32) << width) - 1
  shifted & mask
} proof { omega }

fn main() with { Fs } {
  let b0: u32 = bitset_set(0, 5)
  let t1: u32 = bitset_test(b0, 5)
  let b1: u32 = bitset_clear(b0, 5)
  let t2: u32 = bitset_test(b1, 5)
  let b2: u32 = bitset_toggle_roundtrip(0x12345678, 17)
  let pk: u16 = pack_u16(0xAB, 0xCD)
  let fld: u32 = extract_field(0x00F0_A500, 8, 8)
  Fs.print_u64(t1 as u64)
  Fs.print_u64(t2 as u64)
  Fs.print_u64(b2 as u64)
  Fs.print_u64(pk as u64)
  Fs.print_u64(fld as u64)
}
"#;
    // Note: `spec fn bit_at` has `b >> i` where `i` is unconstrained inside `spec fn` body safety,
    // so let's test `spec fn` with an overflow-free bitwise op (like `(a ^ b) ^ b` or `a & b`),
    // while `bitset_test` checks `i < 32` via its `requires`!
    let src = src.replace(
        "spec fn bit_at(b: u32, i: u32) -> u32 { (b >> i) & 1 }\n\nfn bitset_test(b: u32, i: u32) -> u32\n  requires i < 32\n  ensures result <= 1\n  ensures result == bit_at(b, i)",
        "spec fn mask_both(a: u32, b: u32) -> u32 { a & b }\n\nfn bitset_test(b: u32, i: u32) -> u32\n  requires i < 32\n  ensures result <= 1\n  ensures result == mask_both(b >> i, 1)",
    );

    verify_and_check_strict("practical_bitset", &src);

    // Compile and run natively!
    let d = tmp_dir("practical_run");
    let fl_path = d.join("practical.fl");
    let bin_path = d.join("practical_bin");
    std::fs::write(&fl_path, &src).unwrap();
    let build = Command::new(flint_bin())
        .current_dir(workspace_root())
        .args([
            "build",
            "--no-cache",
            fl_path.to_str().unwrap(),
            "-o",
            bin_path.to_str().unwrap(),
        ])
        .output()
        .expect("build practical_bitset");
    assert!(
        build.status.success(),
        "flint build failed:\n{}\n{}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );
    let run = Command::new(&bin_path).output().expect("run practical_bin");
    let _ = std::fs::remove_dir_all(&d);
    assert!(run.status.success(), "native binary exited non-zero");
    let stdout = String::from_utf8_lossy(&run.stdout);
    let expected = format!(
        "1\n0\n{}\n{}\n{}",
        0x12345678u64, 0xABCDu64, 0xA5u64
    );
    assert_eq!(stdout.trim(), expected, "unexpected native runtime output");
}

#[test]
fn item8_negative_soundness_rejects_in_flint_and_checker() {
    let cases: &[(&str, &str, &str, &str)] = &[
        // 1. Shift count out of range
        (
            "shr_oob_u32_fn",
            "fn bad(x: u32, s: u32) -> u32 requires s <= 32 ensures result <= x { x >> s } proof { omega }\n",
            "fn",
            "bad",
        ),
        (
            "shr_oob_u64_fn",
            "fn bad(x: u64, s: u64) -> u64 requires s <= 64 ensures result <= x { x >> s } proof { omega }\n",
            "fn",
            "bad",
        ),
        (
            "shl_oob_u32_fn",
            "fn bad(x: u32, s: u32) -> u32 requires x == 0 && s <= 32 ensures result == 0 { x << s } proof { omega }\n",
            "fn",
            "bad",
        ),
        (
            "shr_oob_u32_thm",
            "theorem bad(x: u32, s: u32) requires s <= 32 ensures (x >> s) <= x { omega }\n",
            "theorem",
            "bad",
        ),
        (
            "shr_neg_shift_fn",
            "fn bad(x: u32, s: i32) -> u32 requires s < 32 ensures result <= x { x >> s } proof { omega }\n",
            "fn",
            "bad",
        ),
        // 2. Left-shift overflow
        (
            "shl_overflow_u32_fn",
            "fn bad(x: u32, s: u32) -> u32 requires s < 32 ensures result >= x { x << s } proof { omega }\n",
            "fn",
            "bad",
        ),
        (
            "shl_overflow_u8_fn",
            "fn bad(x: u8, s: u8) -> u8 requires s < 8 && x < 200 ensures result >= x { x << s } proof { omega }\n",
            "fn",
            "bad",
        ),
        (
            "shl_overflow_u32_thm",
            "theorem bad(x: u32, s: u32) requires s < 32 ensures (x << s) >= x { omega }\n",
            "theorem",
            "bad",
        ),
        // 3. False range claims
        (
            "false_and_ge_x",
            "theorem bad(x: u32, y: u32) ensures (x & y) >= x { omega }\n",
            "theorem",
            "bad",
        ),
        (
            "false_or_le_x",
            "theorem bad(x: u32, y: u32) ensures (x | y) <= x { omega }\n",
            "theorem",
            "bad",
        ),
        (
            "false_xor_ge_x",
            "theorem bad(x: u32, y: u32) ensures (x ^ y) >= x { omega }\n",
            "theorem",
            "bad",
        ),
        (
            "false_shr_ge_x",
            "theorem bad(x: u32, s: u32) requires s < 32 ensures (x >> s) >= x { omega }\n",
            "theorem",
            "bad",
        ),
        (
            "false_and_ge_x_u64",
            "theorem bad(x: u64, y: u64) ensures (x & y) >= x { omega }\n",
            "theorem",
            "bad",
        ),
        // 4. False bit-level claims
        (
            "false_and_eq_or_u8",
            "theorem bad(x: u8, y: u8) ensures (x & y) == (x | y) { omega }\n",
            "theorem",
            "bad",
        ),
        (
            "false_xor_eq_add_u8",
            "theorem bad(x: u8, y: u8) requires x < 128 && y < 128 ensures (x ^ y) == x + y { omega }\n",
            "theorem",
            "bad",
        ),
        (
            "false_shr_shl_eq_x_u32",
            "theorem bad(x: u32, s: u32) requires s < 32 ensures ((x >> s) << s) == x { omega }\n",
            "theorem",
            "bad",
        ),
        (
            "false_mask_partition_off_by_one_u8",
            "theorem bad(x: u8, m: u8) ensures ((x & m) | (x & (254 ^ m))) == x { omega }\n",
            "theorem",
            "bad",
        ),
        // 5. Signed negative value with unsigned range claims
        (
            "signed_and_nonneg_fn",
            "fn bad(x: i32, y: i32) -> i32 ensures result >= 0 { x & y } proof { omega }\n",
            "fn",
            "bad",
        ),
        (
            "signed_and_nonneg_thm",
            "theorem bad(x: i32, y: i32) ensures (x & y) >= 0 { omega }\n",
            "theorem",
            "bad",
        ),
        (
            "signed_or_ge_x_thm",
            "theorem bad(x: i32, y: i32) ensures (x | y) >= x { omega }\n",
            "theorem",
            "bad",
        ),
        (
            "signed_xor_nonneg_thm",
            "theorem bad(x: i32, y: i32) ensures (x ^ y) >= 0 { omega }\n",
            "theorem",
            "bad",
        ),
    ];

    for &(tag, src, kind, item) in cases {
        assert_rejected_both(tag, src, kind, item);
    }
}
