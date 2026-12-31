#![forbid(unsafe_code)]
//! Regression tests: contradictory `requires` rejection (`F401`) and undecidable `requires`
//! warning (`W401`) in both the Flint compiler (`flint-proof`) and the independent zero-dependency
//! proof checker (`flint-check-proof --source`).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static TMP_ID: AtomicUsize = AtomicUsize::new(0);

fn flint_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_flint"))
}

fn checker_bin() -> PathBuf {
    let flint = flint_bin();
    flint
        .parent()
        .expect("flint bin dir")
        .join("flint-check-proof")
}

fn tmp_dir(tag: &str) -> PathBuf {
    let id = TMP_ID.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("flint_item2_{tag}_{}_{id}", std::process::id()));
    let _ = std::fs::create_dir_all(&d);
    d
}

fn run_flint(args: &[&str]) -> std::process::Output {
    Command::new(flint_bin()).args(args).output().unwrap()
}

fn assert_contradictory_f401(dir: &Path, tag: &str, src: &str) {
    let fl = dir.join(format!("{tag}.fl"));
    std::fs::write(&fl, src).unwrap();

    // 1. `flint check --no-cache` must reject with F401 + contradictory message.
    let chk = run_flint(&["check", "--no-cache", fl.to_str().unwrap()]);
    let chk_err = String::from_utf8_lossy(&chk.stderr);
    assert!(
        !chk.status.success() && chk_err.contains("F401") && chk_err.contains("contradictory"),
        "[{tag}] expected `flint check` to fail with F401 contradictory requires, got rc={:?}:\nstdout:\n{}\nstderr:\n{}",
        chk.status.code(),
        String::from_utf8_lossy(&chk.stdout),
        chk_err
    );

    // 2. `flint explain --proof` must also reject with F401 + contradictory message.
    let exp = run_flint(&["explain", "--proof", fl.to_str().unwrap()]);
    let exp_err = String::from_utf8_lossy(&exp.stderr);
    assert!(
        !exp.status.success() && exp_err.contains("F401") && exp_err.contains("contradictory"),
        "[{tag}] expected `flint explain --proof` to fail with F401 contradictory requires, got rc={:?}:\nstdout:\n{}\nstderr:\n{}",
        exp.status.code(),
        String::from_utf8_lossy(&exp.stdout),
        exp_err
    );
}

#[test]
fn item2_positive_satisfiable_requires_pass_without_warnings() {
    let d = tmp_dir("pos_sat");
    let src = r#"
struct Counter {
  val: u64,
}

impl Counter {
  fn bumped(self) -> u64
    requires self.val < 100
    ensures result == self.val + 1
  { self.val + 1 } proof { omega }
}

fn bounded_add(a: u64, b: u64) -> u64
  requires a < b
  requires b < 1000
  ensures result == a + b
{ a + b } proof { omega }

fn u8_ok(x: u8) -> u8
  requires x >= 100 && x <= 200
  ensures result == x
{ x } proof { omega }

fn slice_forall_ok(xs: Slice<u8>) -> usize
  requires xs.len >= 2
  requires forall k in 0..xs.len: xs[k] < 128
  ensures result == xs.len
{ xs.len } proof { omega }

theorem thm_ok(a: u64, b: u64, c: u64)
  requires a < b
  requires b < c
  ensures a < c
{ omega }

lemma lem_ok(xs: Slice<u64>, n: usize)
  requires n >= 2 && xs.len == n
  requires forall k in 0..n - 1: xs[k] <= xs[k + 1]
  ensures xs[0] <= xs[1]
{ omega }

fn select_in_range_sat(a: Slice<u64>, n: usize, i: usize) -> u64
  requires n <= a.len
  requires forall k in 0..n: a[k] > 0
  requires i < n && a[i] > 5
  ensures result > 5
{ a[i] } proof { omega }

fn select_out_of_range_sat(a: Slice<u64>, n: usize, i: usize) -> u64
  requires n <= a.len && i < a.len
  requires forall k in 0..n: a[k] > 0
  requires i >= n && a[i] == 0
  ensures result == 0
{ a[i] } proof { omega }

fn select_shifted_out_of_range_sat(a: Slice<u64>, base: usize, n: usize, j: usize) -> u64
  requires base + n <= a.len && j < a.len
  requires forall k in 0..n: a[base + k] == 1
  requires j >= base + n && a[j] == 2
  ensures result == 2
{ a[j] } proof { omega }
"#;
    let fl = d.join("pos.fl");
    let tr = d.join("pos.trace.json");
    std::fs::write(&fl, src).unwrap();

    let exp = run_flint(&[
        "explain",
        "--proof",
        "--emit-proof-trace",
        tr.to_str().unwrap(),
        fl.to_str().unwrap(),
    ]);
    let exp_err = String::from_utf8_lossy(&exp.stderr);
    assert!(
        exp.status.success(),
        "expected positive satisfiable file to prove:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&exp.stdout),
        exp_err
    );
    assert!(
        !exp_err.contains("W401") && !exp_err.contains("warning"),
        "expected ZERO warnings on satisfiable requires in flint, got stderr:\n{exp_err}"
    );

    let chk = Command::new(checker_bin())
        .args(["--source", fl.to_str().unwrap(), tr.to_str().unwrap()])
        .output()
        .unwrap();
    let chk_err = String::from_utf8_lossy(&chk.stderr);
    assert!(
        chk.status.success(),
        "expected strict flint-check-proof to accept positive satisfiable file:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&chk.stdout),
        chk_err
    );
    assert!(
        !chk_err.contains("warning"),
        "expected ZERO warnings on satisfiable requires in flint-check-proof, got stderr:\n{chk_err}"
    );

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn item2_undecidable_requires_emits_warning_in_both_tools() {
    let d = tmp_dir("undecidable");
    let src = r#"
fn nonlinear_fn(x: u64) -> u64
  requires x * x == 2
  ensures result == x
{ x } proof { omega }

theorem nonlinear_thm(a: u64, b: u64)
  requires a * a + b * b == 123456789
  ensures a <= 18446744073709551615
{ omega }
"#;
    let fl = d.join("undec.fl");
    let tr = d.join("undec.trace.json");
    std::fs::write(&fl, src).unwrap();

    // 1. `flint explain --proof` must succeed AND emit `warning[W401]` for both items.
    let exp = run_flint(&[
        "explain",
        "--proof",
        "--emit-proof-trace",
        tr.to_str().unwrap(),
        fl.to_str().unwrap(),
    ]);
    let exp_err = String::from_utf8_lossy(&exp.stderr);
    assert!(
        exp.status.success(),
        "expected undecidable requires to still verify with warning:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&exp.stdout),
        exp_err
    );
    assert!(
        exp_err.contains("warning[W401]")
            && exp_err.contains("nonlinear_fn")
            && exp_err.contains("nonlinear_thm"),
        "expected W401 warnings for both `nonlinear_fn` and `nonlinear_thm`, got stderr:\n{exp_err}"
    );

    // 2. `flint check --no-cache` must also emit `warning[W401]`.
    let chk_cmd = run_flint(&["check", "--no-cache", fl.to_str().unwrap()]);
    let chk_cmd_err = String::from_utf8_lossy(&chk_cmd.stderr);
    assert!(
        chk_cmd.status.success() && chk_cmd_err.contains("warning[W401]"),
        "expected `flint check` to emit W401 warning, got rc={:?}:\n{chk_cmd_err}",
        chk_cmd.status.code()
    );

    // 3. Standalone `flint-check-proof --source` must succeed AND emit clear warnings for both.
    let cp = Command::new(checker_bin())
        .args(["--source", fl.to_str().unwrap(), tr.to_str().unwrap()])
        .output()
        .unwrap();
    let cp_err = String::from_utf8_lossy(&cp.stderr);
    assert!(
        cp.status.success(),
        "expected flint-check-proof to accept undecidable requires with warning:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&cp.stdout),
        cp_err
    );
    assert!(
        cp_err.contains("warning:")
            && cp_err.contains("nonlinear_fn")
            && cp_err.contains("nonlinear_thm"),
        "expected standalone checker warnings for both items, got stderr:\n{cp_err}"
    );

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn item2_contradictory_requires_rejected_f401_across_all_item_kinds() {
    let d = tmp_dir("contradictions");

    let cases: &[(&str, &str)] = &[
        (
            "fn_direct_gt5_lt3",
            r#"
fn f(n: u64) -> u64
  requires n > 5
  requires n < 3
  ensures result == 77
{ n } proof { omega }
"#,
        ),
        (
            "fn_multi_clause_cycle",
            r#"
fn cyc(a: u64, b: u64, c: u64) -> u64
  requires a < b
  requires b < c
  requires c < a
  ensures result == 77
{ a } proof { omega }
"#,
        ),
        (
            "fn_u8_gt200_lt100",
            r#"
fn u8_bad(x: u8) -> u8
  requires x > 200 && x < 100
  ensures result == 0
{ x } proof { omega }
"#,
        ),
        (
            "fn_u8_eq300",
            r#"
fn u8_over(x: u8) -> u8
  requires x == 300
  ensures result == 0
{ x } proof { omega }
"#,
        ),
        (
            "fn_i8_underflow",
            r#"
fn i8_under(x: i8) -> i8
  requires x < -128
  ensures result == 0
{ x } proof { omega }
"#,
        ),
        (
            "fn_slice_len_plus_1_eq_0",
            r#"
fn len_neg(a: Slice<u64>) -> u64
  requires a.len + 1 == 0
  ensures result == 77
{ 0 } proof { omega }
"#,
        ),
        (
            "fn_fixed_array_len_mismatch",
            r#"
fn arr_len_bad(a: [4]u8) -> u64
  requires a.len == 5
  ensures result == 77
{ 0 } proof { omega }
"#,
        ),
        (
            "fn_slice_elem_u8_gt_255",
            r#"
fn elem_over(a: Slice<u8>) -> u64
  requires a.len > 0 && a[0] > 255
  ensures result == 77
{ 0 } proof { omega }
"#,
        ),
        (
            "fn_parity_2x_eq_1",
            r#"
fn parity(x: u64) -> u64
  requires 2 * x == 1
  ensures result == 77
{ x } proof { omega }
"#,
        ),
        (
            "fn_forall_nonempty_contradiction",
            r#"
fn fa_bad(n: u64) -> u64
  requires forall k in 0..2: k > 5
  ensures result == 77
{ n } proof { omega }
"#,
        ),
        (
            "fn_forall_select_xs_len_contradiction",
            r#"
fn fa_sel_len(xs: Slice<u64>, i: usize) -> u64
  requires forall k in 0..xs.len: xs[k] > 0
  requires i < xs.len && xs[i] == 0
  ensures result == 77
{ 0 } proof { omega }
"#,
        ),
        (
            "fn_forall_select_bounded_j_contradiction",
            r#"
fn fa_sel_j(a: Slice<u64>, n: usize, j: usize) -> u64
  requires n <= a.len
  requires forall k in 0..n: a[k] < 10
  requires 0 <= j && j < n && a[j] >= 10
  ensures result == 77
{ 0 } proof { omega }
"#,
        ),
        (
            "fn_forall_select_shifted_j_contradiction",
            r#"
fn fa_sel_shift_j(a: Slice<u64>, base: usize, n: usize, j: usize) -> u64
  requires base + n <= a.len
  requires forall k in 0..n: a[base + k] == 1
  requires base <= j && j < base + n && a[j] == 2
  ensures result == 77
{ 0 } proof { omega }
"#,
        ),
        (
            "fn_forall_select_shifted_base_plus_i_contradiction",
            r#"
fn fa_sel_shift_i(a: Slice<u64>, base: usize, n: usize, i: usize) -> u64
  requires base + n <= a.len
  requires forall k in 0..n: a[base + k] > 0
  requires i < n && a[base + i] == 0
  ensures result == 77
{ 0 } proof { omega }
"#,
        ),
        (
            "method_direct_contradiction",
            r#"
struct Box64 { v: u64 }
impl Box64 {
  fn bad_m(self) -> u64
    requires self.v > 10
    requires self.v < 5
    ensures result == 77
  { self.v } proof { omega }
}
"#,
        ),
        (
            "method_u8_field_width_contradiction",
            r#"
struct Box8 { x: u8 }
impl Box8 {
  fn bad_m8(self) -> u64
    requires self.x == 300
    ensures result == 77
  { 0 } proof { omega }
}
"#,
        ),
        (
            "theorem_direct_contradiction",
            r#"
theorem bad_thm(n: u64)
  requires n > 5
  requires n < 3
  ensures n == 77
{ omega }
"#,
        ),
        (
            "lemma_cycle_contradiction",
            r#"
lemma bad_lem(a: u64, b: u64, c: u64)
  requires a < b
  requires b < c
  requires c < a
  ensures a == 77
{ omega }
"#,
        ),
        (
            "unverified_fn_contradictory_requires",
            r#"
fn unv_bad(n: u64) -> u64
  requires n > 5
  requires n < 3
{ n }
"#,
        ),
    ];

    for (tag, src) in cases {
        assert_contradictory_f401(&d, tag, src);
    }

    let _ = std::fs::remove_dir_all(&d);
}
