#![forbid(unsafe_code)]
//! E2E tests: `exists` in `requires`, `ensures`, `assert`, `invariant`, and
//! `theorem`/`lemma`, with explicit witness (`witness <expr>`, `assert ... by witness <expr>`).
//!
//! Verifies BOTH the Flint compiler (`flint-proof`) AND the independent zero-dependency
//! proof checker (`flint-check-proof --source --strict-termination`), plus native codegen/execution.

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
    let d = std::env::temp_dir().join(format!("flint_item7_{tag}_{}_{id}", std::process::id()));
    let _ = std::fs::create_dir_all(&d);
    d
}

fn run_flint(args: &[&str]) -> std::process::Output {
    Command::new(flint_bin()).args(args).output().unwrap()
}

fn verify_and_check_strict(dir: &Path, tag: &str, src: &str) -> String {
    let fl = dir.join(format!("{tag}.fl"));
    let tr = dir.join(format!("{tag}.trace.json"));
    std::fs::write(&fl, src).unwrap();

    let exp = run_flint(&[
        "explain",
        "--proof",
        "--emit-proof-trace",
        tr.to_str().unwrap(),
        fl.to_str().unwrap(),
    ]);
    let exp_out = String::from_utf8_lossy(&exp.stdout);
    let exp_err = String::from_utf8_lossy(&exp.stderr);
    assert!(
        exp.status.success(),
        "[{tag}] expected `flint explain --proof` to succeed:\nstdout:\n{exp_out}\nstderr:\n{exp_err}"
    );
    assert!(
        !exp_err.contains("W401"),
        "[{tag}] unexpected W401 warning on satisfiable exists contract:\n{exp_err}"
    );

    let chk = Command::new(checker_bin())
        .args([
            "--source",
            fl.to_str().unwrap(),
            "--strict-termination",
            tr.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    let chk_out = String::from_utf8_lossy(&chk.stdout);
    let chk_err = String::from_utf8_lossy(&chk.stderr);
    assert!(
        chk.status.success(),
        "[{tag}] expected `flint-check-proof --source --strict-termination` to PASS:\nstdout:\n{chk_out}\nstderr:\n{chk_err}"
    );

    std::fs::read_to_string(&tr).unwrap()
}

fn assert_fails_f401(dir: &Path, tag: &str, src: &str) {
    let fl = dir.join(format!("{tag}.fl"));
    std::fs::write(&fl, src).unwrap();

    let chk = run_flint(&["check", "--no-cache", fl.to_str().unwrap()]);
    let chk_err = String::from_utf8_lossy(&chk.stderr);
    assert!(
        !chk.status.success() && chk_err.contains("F401"),
        "[{tag}] expected `flint check` to fail with F401, got rc={:?}:\nstdout:\n{}\nstderr:\n{chk_err}",
        chk.status.code(),
        String::from_utf8_lossy(&chk.stdout),
    );

    let exp = run_flint(&["explain", "--proof", fl.to_str().unwrap()]);
    let exp_err = String::from_utf8_lossy(&exp.stderr);
    assert!(
        !exp.status.success() && exp_err.contains("F401"),
        "[{tag}] expected `flint explain --proof` to fail with F401, got rc={:?}:\nstdout:\n{}\nstderr:\n{exp_err}",
        exp.status.code(),
        String::from_utf8_lossy(&exp.stdout),
    );
}

#[test]
fn item7_positive_exists_ensures_requires_assert_theorems_and_loops() {
    let d = tmp_dir("pos_all");
    let src = r#"
// 1. `exists` in `ensures` with `proof { witness ...; omega }`
fn first_matches(a: Slice<u64>, target: u64) -> usize
  requires a.len > 0 && a[0] == target
  ensures result < a.len && a[result] == target
  ensures exists k in 0..a.len: a[k] == target
{
  0
} proof {
  witness 0
  omega
}

// 2. `exists` in `ensures` with loop + ghost `witness i` statement
fn find_with_witness_stmt(a: Slice<u64>, target: u64) -> u64
  ensures result == 1 => exists k in 0..a.len: a[k] == target
{
  let mut i: usize = 0
  while i < a.len
    invariant 0 <= i && i <= a.len
    decreases a.len - i
  {
    if a[i] == target {
      witness i
      return 1
    }
    i = i + 1
  }
  return 0
} proof {
  omega
}

// 3. `exists` in `assert ... by witness i` mid-function, then used to discharge `ensures`
fn find_with_assert_by_witness(a: Slice<u64>, target: u64) -> u64
  ensures result == 1 => exists k in 0..a.len: a[k] == target
{
  let mut i: usize = 0
  while i < a.len
    invariant 0 <= i && i <= a.len
    decreases a.len - i
  {
    if a[i] == target {
      assert exists k in 0..a.len: a[k] == target by witness i
      return 1
    }
    i = i + 1
  }
  return 0
} proof {
  omega
}

// 4. `exists` in `requires` (Skolem elimination: proves `a.len > 0` and element properties)
fn exists_requires_nonempty(a: Slice<u64>) -> usize
  requires exists k in 0..a.len: a[k] == 42
  ensures result > 0
{
  a.len
} proof {
  omega
}

fn exists_requires_bound(a: Slice<u64>, hi: u64) -> usize
  requires forall k in 0..a.len: a[k] <= hi
  requires exists k in 0..a.len: a[k] >= 100
  ensures result > 0 && hi >= 100
{
  a.len
} proof {
  omega
}

// 5. Verified caller passing `exists` precondition to callee
fn caller_passes_exists(a: Slice<u64>) -> usize
  requires a.len > 1 && a[1] == 42
  ensures result > 0
{
  assert exists k in 0..a.len: a[k] == 42 by witness 1
  exists_requires_nonempty(a)
} proof {
  omega
}

// 6. `exists` in `theorem` / `lemma` with explicit witness & interaction with `forall`
lemma forall_nonempty_implies_exists(a: Slice<u64>, n: usize)
  requires n > 0 && a.len == n
  requires forall k in 0..n: a[k] >= 10
  ensures exists k in 0..n: a[k] >= 10
{
  witness 0
  omega
}

theorem exists_contradicts_forall(a: Slice<u64>, n: usize)
  requires a.len == n
  requires exists k in 0..n: a[k] == 0
  ensures !(forall k in 0..n: a[k] > 0)
{
  omega
}

theorem not_exists_implies_forall(a: Slice<u64>, n: usize)
  requires a.len == n
  requires !(exists k in 0..n: a[k] == 0)
  ensures forall k in 0..n: a[k] != 0
{
  omega
}

// 7. Nested `exists` in `theorem`, `fn` (`witness x; witness y`), and `assert ... by witness`
theorem nested_exists_thm(n: u64, m: u64)
  requires n > 2 && m > 3
  ensures exists i in 0..n: exists j in 0..m: i + j == 5
{
  witness 2
  witness 3
  omega
}

theorem proof_assert_exists_thm(a: Slice<u64>)
  requires a.len > 2 && a[2] == 77
  ensures a.len > 0
{
  assert exists k in 0..a.len: a[k] == 77 by witness 2
  omega
}

fn nested_exists_fn(n: u64, m: u64) -> u64
  requires n > 2 && m > 3
  ensures exists i in 0..n: exists j in 0..m: i + j == 5
{
  let x: u64 = 2
  let y: u64 = 3
  assert exists i in 0..n: exists j in 0..m: i + j == 5 by witness x, y
  witness x
  witness y
  return 0
} proof {
  omega
}

// 8. `exists` preserved in `while` loop `invariant` (when array is unmodified)
fn loop_preserves_exists(a: Slice<u64>, target: u64) -> usize
  requires exists k in 0..a.len: a[k] == target
  ensures exists k in 0..a.len: a[k] == target
{
  let mut i: usize = 0
  while i < a.len
    invariant 0 <= i && i <= a.len
    invariant exists k in 0..a.len: a[k] == target
    decreases a.len - i
  {
    i = i + 1
  }
  i
} proof {
  omega
}

// 9. Inclusive range `..=` in `exists`
theorem inclusive_exists_thm(n: u64)
  requires n >= 5 && n < 100
  ensures exists k in 0..=n: k == n
{
  witness n
  omega
}
"#;

    let trace_json = verify_and_check_strict(&d, "pos_all", src);
    assert!(
        trace_json.contains("\"k\":\"intro_exists\""),
        "expected proof trace to contain explicit `intro_exists` node"
    );
    assert!(
        trace_json.contains("\"k\":\"exists_elim\""),
        "expected proof trace to contain explicit `exists_elim` Skolemization node"
    );

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn item7_positive_native_build_and_run() {
    let d = tmp_dir("native_run");
    let fl = d.join("run.fl");
    let bin = d.join("run_bin");
    let src = r#"
fn find_target(a: Slice<u64>, target: u64) -> u64
  ensures result == 1 => exists k in 0..a.len: a[k] == target
{
  let mut i: usize = 0
  while i < a.len
    invariant 0 <= i && i <= a.len
    decreases a.len - i
  {
    if a[i] == target {
      assert exists k in 0..a.len: a[k] == target by witness i
      witness i
      return 1
    }
    i = i + 1
  }
  return 0
} proof {
  omega
}

fn main() -> i32 {
  let arr: [4]u64 = [10, 20, 42, 99]
  let hit = find_target(arr[0..4], 42)
  let miss = find_target(arr[0..4], 7)
  if hit == 1 && miss == 0 {
    return 0
  }
  return 1
}
"#;
    std::fs::write(&fl, src).unwrap();

    let bld = run_flint(&[
        "build",
        "--no-cache",
        "-o",
        bin.to_str().unwrap(),
        fl.to_str().unwrap(),
    ]);
    assert!(
        bld.status.success(),
        "expected native build to succeed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&bld.stdout),
        String::from_utf8_lossy(&bld.stderr)
    );

    let run = Command::new(&bin).output().unwrap();
    assert!(
        run.status.success(),
        "expected compiled binary to exit 0, got {:?}",
        run.status.code()
    );

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn item7_negative_empty_ranges_oob_wrong_witness_unsat_and_soundness() {
    let d = tmp_dir("neg_all");

    let neg_cases: &[(&str, &str)] = &[
        // 1a. Empty range `5..5` in theorem ensures
        (
            "empty_range_5_5_ensures",
            r#"
theorem bad_empty_5_5()
  ensures exists k in 5..5: true
{
  witness 5
  omega
}
"#,
        ),
        // 1b. Empty range `5..3` in theorem ensures
        (
            "empty_range_5_3_ensures",
            r#"
theorem bad_empty_5_3()
  ensures exists k in 5..3: k == 4
{
  witness 4
  omega
}
"#,
        ),
        // 1c. Empty range `5..3` in requires (contradictory requires -> F401)
        (
            "empty_range_5_3_requires",
            r#"
fn bad_req_empty() -> u64
  requires exists k in 5..3: k == 4
  ensures result == 0
{
  0
} proof {
  omega
}
"#,
        ),
        // 1d. Empty range `5..5` in requires (contradictory requires -> F401)
        (
            "empty_range_5_5_requires",
            r#"
fn bad_req_empty_eq() -> u64
  requires exists k in 5..5: true
  ensures result == 0
{
  0
} proof {
  omega
}
"#,
        ),
        // 1e. Unsatisfiable body in requires (`0..5` with `k > 10`)
        (
            "unsat_exists_requires",
            r#"
fn bad_req_unsat() -> u64
  requires exists k in 0..5: k > 10
  ensures result == 0
{
  0
} proof {
  omega
}
"#,
        ),
        // 2a. Out-of-bounds witness `n` for `0..n`
        (
            "oob_witness_hi",
            r#"
theorem bad_oob_hi(n: u64)
  requires n > 0 && n < 100
  ensures exists k in 0..n: k == n
{
  witness n
  omega
}
"#,
        ),
        // 2b. Out-of-bounds witness `-1` for `0..n`
        (
            "oob_witness_neg",
            r#"
theorem bad_oob_neg(n: u64)
  requires n > 0 && n < 100
  ensures exists k in 0..n: true
{
  witness -1
  omega
}
"#,
        ),
        // 3a. Wrong witness `6` for `exists k in 0..10: k == 7` in theorem
        (
            "wrong_witness_thm",
            r#"
theorem bad_wrong_witness()
  ensures exists k in 0..10: k == 7
{
  witness 6
  omega
}
"#,
        ),
        // 3b. Wrong witness `6` in `assert ... by witness 6`
        (
            "wrong_witness_assert",
            r#"
fn bad_assert_witness() -> u64
  ensures result == 0
{
  assert exists k in 0..10: k == 7 by witness 6
  0
} proof {
  omega
}
"#,
        ),
        // 3c. Wrong witness `6` in `witness 6` statement in fn body
        (
            "wrong_witness_stmt",
            r#"
fn bad_stmt_witness() -> u64
  ensures exists k in 0..10: k == 7
{
  witness 6
  0
} proof {
  omega
}
"#,
        ),
        // 4. Unsatisfiable `exists` (`a[0] == 1` cannot prove `exists k in 0..1: a[k] == 2`)
        (
            "unsat_exists_ensures",
            r#"
fn bad_unsat_arr(a: Slice<u64>) -> u64
  requires a.len == 1 && a[0] == 1
  ensures exists k in 0..1: a[k] == 2
{
  witness 0
  0
} proof {
  omega
}
"#,
        ),
        // 5. Unproven caller calling fn with `requires exists ...` (non-executable requires -> F401!)
        (
            "unproven_caller_exists_requires",
            r#"
fn needs_exists(a: Slice<u64>) -> usize
  requires exists k in 0..a.len: a[k] == 42
  ensures result > 0
{
  a.len
} proof {
  omega
}

fn unproven_caller(a: Slice<u64>) -> usize {
  needs_exists(a)
}
"#,
        ),
        // 5b. `@export` fn with `requires exists ...` (non-executable requires -> F401!)
        (
            "export_exists_requires",
            r#"
@export
pub fn exported_exists(a: Slice<u64>) -> usize
  requires exists k in 0..a.len: a[k] == 42
  ensures result > 0
{
  a.len
} proof {
  omega
}
"#,
        ),
        // 6. Contradictory `forall` + `exists` in `requires`
        (
            "contradictory_forall_exists_requires",
            r#"
fn bad_contra(a: Slice<u64>, n: usize) -> u64
  requires a.len == n
  requires forall k in 0..n: a[k] > 0
  requires exists k in 0..n: a[k] == 0
  ensures result == 0
{
  0
} proof {
  omega
}
"#,
        ),
        // 7. Loop havoc soundness: mutating `a` inside loop must NOT preserve stale `exists`
        (
            "loop_havoc_stale_exists",
            r#"
fn bad_loop_mutate(inout a: [4]u64) -> u64
  requires exists k in 0..4: a[k] == 42
  ensures exists k in 0..4: a[k] == 42
{
  let mut i: usize = 0
  while i < 4
    invariant 0 <= i && i <= 4
    decreases 4 - i
  {
    a[i] = 0
    i = i + 1
  }
  0
} proof {
  omega
}
"#,
        ),
        // 8. Sneaky Skolem variable name collision (`k__sk_1` in user source)
        (
            "skolem_name_collision_source",
            r#"
theorem sneaky_skolem(k__sk_1: u64)
  requires exists k in 0..10: k == 5
  ensures k__sk_1 == 5
{
  omega
}
"#,
        ),
        // 9. Variable capture attack in `exists` substitution
        (
            "exists_capture_attack",
            r#"
theorem bad_capture(y: u64)
  requires y < 10
  ensures exists x in 0..10: exists y in 0..2: x == y && x == 9
{
  witness y
  witness 0
  omega
}
"#,
        ),
    ];

    for (tag, src) in neg_cases {
        assert_fails_f401(&d, tag, src);
    }

    let _ = std::fs::remove_dir_all(&d);
}
