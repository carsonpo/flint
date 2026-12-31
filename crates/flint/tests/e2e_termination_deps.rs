#![forbid(unsafe_code)]
//! Regression tests: termination dependency on unproven functions.
//!
//! Verifies both the compiler (`flint check`, `flint explain --proof`, `flint build`)
//! and the independent zero-dependency standalone checker (`flint-check-proof --source`) on:
//! - Positive fully-proven call chains (free fns, methods, pure built-ins, `spec fn`s)
//! - Non-strict reporting of direct, transitive, multi-hop unproven, method, and `sorry` deps
//! - Strict `--strict-termination` rejection (`F401` in `flint`, non-zero exit in `flint-check-proof`)
//! - Cache soundness (warm non-strict `.flint/` cache never bypasses `--strict-termination`)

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
    let d = std::env::temp_dir().join(format!("flint_item4_{tag}_{}_{id}", std::process::id()));
    let _ = std::fs::create_dir_all(&d);
    d
}

fn run_flint(args: &[&str]) -> std::process::Output {
    Command::new(flint_bin()).args(args).output().unwrap()
}

fn run_checker(args: &[&str]) -> std::process::Output {
    Command::new(checker_bin()).args(args).output().unwrap()
}

fn combined_output(out: &std::process::Output) -> String {
    format!(
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

fn write_src(dir: &Path, name: &str, src: &str) -> PathBuf {
    let fl = dir.join(format!("{name}.fl"));
    std::fs::write(&fl, src).unwrap();
    fl
}

#[test]
fn item4_positive_fully_proven_chain_passes_strict_termination() {
    let d = tmp_dir("pos_proven");
    let src = r#"
spec fn id_spec(x: u64) -> u64 { x }

struct Counter {
  val: u64,
}

impl Counter {
  fn get_plus_one(self) -> u64
    requires self.val < 100
    ensures result == self.val + 1
  {
    self.val + 1
  } proof { omega }
}

fn g(x: u64) -> u64
  requires x < 100
  ensures result == x + 1
{
  let c = Counter { val: x }
  let r = c.get_plus_one()
  let m = min(r, 200)
  m
} proof { omega }

fn f(x: u64) -> u64
  requires x < 50
  ensures result == id_spec(x) + 1
{
  let a = g(x)
  a
} proof { omega }

fn main() {
  let _ = f(10)
}
"#;
    let fl = write_src(&d, "proven_chain", src);
    let tr = d.join("proven_chain.trace.json");
    let exe = d.join("proven_chain.out");

    // 1. flint explain --proof --strict-termination --emit-proof-trace
    let exp = run_flint(&[
        "explain",
        "--proof",
        "--strict-termination",
        "--emit-proof-trace",
        tr.to_str().unwrap(),
        fl.to_str().unwrap(),
    ]);
    assert!(
        exp.status.success(),
        "fully proven chain must pass `flint explain --proof --strict-termination`:\n{}",
        combined_output(&exp)
    );
    let exp_out = String::from_utf8_lossy(&exp.stdout);
    assert!(
        !exp_out.contains("ends only if"),
        "fully proven chain must NOT print `ends only if`, got:\n{exp_out}"
    );

    // 2. flint check --strict-termination
    let chk = run_flint(&["check", "--strict-termination", fl.to_str().unwrap()]);
    assert!(
        chk.status.success(),
        "fully proven chain must pass `flint check --strict-termination`:\n{}",
        combined_output(&chk)
    );

    // 3. flint build --strict-termination
    let bld = run_flint(&[
        "build",
        "--strict-termination",
        "-o",
        exe.to_str().unwrap(),
        fl.to_str().unwrap(),
    ]);
    assert!(
        bld.status.success(),
        "fully proven chain must pass `flint build --strict-termination`:\n{}",
        combined_output(&bld)
    );

    // 4. standalone flint-check-proof --source --strict-termination
    let cp = run_checker(&[
        "--source",
        fl.to_str().unwrap(),
        "--strict-termination",
        tr.to_str().unwrap(),
    ]);
    assert!(
        cp.status.success(),
        "fully proven chain must pass `flint-check-proof --source --strict-termination`:\n{}",
        combined_output(&cp)
    );
    let cp_out = String::from_utf8_lossy(&cp.stdout);
    assert!(
        !cp_out.contains("ends only if"),
        "fully proven chain must NOT print `ends only if` in flint-check-proof, got:\n{cp_out}"
    );

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn item4_direct_unproven_callee_reported_and_rejected_under_strict() {
    let d = tmp_dir("direct_unproven");
    let src = r#"
fn h(x: u64) -> u64 {
  while true {}
  x
}

fn f(x: u64) -> u64
  ensures result == x
{
  let _ = h(x)
  x
} proof { omega }

fn main() {
  let _ = 0
}
"#;
    let fl = write_src(&d, "direct_unproven", src);
    let tr = d.join("direct_unproven.trace.json");
    let exe = d.join("direct_unproven.out");

    // Non-strict `flint explain --proof` succeeds and reports exact line + summary.
    let exp = run_flint(&[
        "explain",
        "--proof",
        "--emit-proof-trace",
        tr.to_str().unwrap(),
        fl.to_str().unwrap(),
    ]);
    assert!(
        exp.status.success(),
        "non-strict explain should succeed:\n{}",
        combined_output(&exp)
    );
    let exp_out = String::from_utf8_lossy(&exp.stdout);
    assert!(
        exp_out.contains("  ends only if these unproven functions end: h\n"),
        "expected exact unproven termination line in explain output:\n{exp_out}"
    );
    assert!(
        exp_out.contains("Termination dependencies:"),
        "expected summary line in explain output:\n{exp_out}"
    );

    // Non-strict standalone checker succeeds and prints the unproven termination note.
    let cp_ok = run_checker(&["--source", fl.to_str().unwrap(), tr.to_str().unwrap()]);
    assert!(
        cp_ok.status.success(),
        "non-strict flint-check-proof should succeed:\n{}",
        combined_output(&cp_ok)
    );
    let cp_ok_out = String::from_utf8_lossy(&cp_ok.stdout);
    assert!(
        cp_ok_out.contains("ends only if these unproven functions end: h"),
        "expected unproven termination note in flint-check-proof:\n{cp_ok_out}"
    );

    // Warm non-strict `flint check` and `flint build` caches first to verify `--strict-termination`
    // can NEVER be bypassed by a stale non-strict cache entry.
    let warm_chk = run_flint(&["check", fl.to_str().unwrap()]);
    assert!(warm_chk.status.success(), "warm check failed:\n{}", combined_output(&warm_chk));
    let warm_bld = run_flint(&["build", "-o", exe.to_str().unwrap(), fl.to_str().unwrap()]);
    assert!(warm_bld.status.success(), "warm build failed:\n{}", combined_output(&warm_bld));

    // Strict `flint check --strict-termination` -> REJECTED with F401
    let s_chk = run_flint(&["check", "--strict-termination", fl.to_str().unwrap()]);
    let s_chk_all = combined_output(&s_chk);
    assert!(
        !s_chk.status.success() && s_chk_all.contains("F401") && s_chk_all.contains("h"),
        "expected F401 rejection from `flint check --strict-termination`:\n{s_chk_all}"
    );

    // Strict `flint explain --proof --strict-termination` -> REJECTED with F401
    let s_exp = run_flint(&["explain", "--proof", "--strict-termination", fl.to_str().unwrap()]);
    let s_exp_all = combined_output(&s_exp);
    assert!(
        !s_exp.status.success() && s_exp_all.contains("F401") && s_exp_all.contains("h"),
        "expected F401 rejection from `flint explain --proof --strict-termination`:\n{s_exp_all}"
    );

    // Strict `flint build --strict-termination` -> REJECTED with F401
    let s_bld = run_flint(&[
        "build",
        "--strict-termination",
        "-o",
        exe.to_str().unwrap(),
        fl.to_str().unwrap(),
    ]);
    let s_bld_all = combined_output(&s_bld);
    assert!(
        !s_bld.status.success() && s_bld_all.contains("F401") && s_bld_all.contains("h"),
        "expected F401 rejection from `flint build --strict-termination`:\n{s_bld_all}"
    );

    // Strict standalone `flint-check-proof --source --strict-termination` -> REJECTED
    let s_cp = run_checker(&[
        "--source",
        fl.to_str().unwrap(),
        "--strict-termination",
        tr.to_str().unwrap(),
    ]);
    let s_cp_all = combined_output(&s_cp);
    assert!(
        !s_cp.status.success() && s_cp_all.contains("unproven") && s_cp_all.contains("h"),
        "expected rejection from `flint-check-proof --source --strict-termination`:\n{s_cp_all}"
    );

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn item4_transitive_and_multihop_unproven_chains_reported_and_rejected() {
    let d = tmp_dir("transitive");
    let src = r#"
fn h2(x: u64) -> u64 {
  while true {}
  x
}

fn h1(x: u64) -> u64 {
  h2(x)
}

fn g(x: u64) -> u64
  ensures result == x
{
  let _ = h1(x)
  x
} proof { omega }

fn f(x: u64) -> u64
  ensures result == x
{
  g(x)
} proof { omega }

fn main() {
  let _ = 0
}
"#;
    let fl = write_src(&d, "transitive", src);
    let tr = d.join("transitive.trace.json");

    // Non-strict explain: both `g` and `f` depend on sorted `h1, h2` (NOT `g` since `g` is proven).
    let exp = run_flint(&[
        "explain",
        "--proof",
        "--emit-proof-trace",
        tr.to_str().unwrap(),
        fl.to_str().unwrap(),
    ]);
    assert!(exp.status.success(), "non-strict explain failed:\n{}", combined_output(&exp));
    let exp_out = String::from_utf8_lossy(&exp.stdout);
    let count = exp_out
        .matches("  ends only if these unproven functions end: h1, h2\n")
        .count();
    assert_eq!(
        count, 2,
        "expected both `g` and `f` to report sorted transitive unproven deps `h1, h2`:\n{exp_out}"
    );

    // Non-strict standalone checker reports sorted `h1, h2` as well.
    let cp_ok = run_checker(&["--source", fl.to_str().unwrap(), tr.to_str().unwrap()]);
    assert!(cp_ok.status.success(), "non-strict checker failed:\n{}", combined_output(&cp_ok));
    let cp_ok_out = String::from_utf8_lossy(&cp_ok.stdout);
    assert_eq!(
        cp_ok_out
            .matches("ends only if these unproven functions end: h1, h2")
            .count(),
        2,
        "expected standalone checker to report sorted `h1, h2` for both `f` and `g`:\n{cp_ok_out}"
    );

    // Strict rejection in `flint check`, `flint explain --proof`, `flint build`, and `flint-check-proof`.
    for cmd_args in [
        vec!["check", "--strict-termination", fl.to_str().unwrap()],
        vec!["explain", "--proof", "--strict-termination", fl.to_str().unwrap()],
        vec!["build", "--strict-termination", "-o", d.join("t.out").to_str().unwrap(), fl.to_str().unwrap()],
    ] {
        let out = run_flint(&cmd_args);
        let comb = combined_output(&out);
        assert!(
            !out.status.success() && comb.contains("F401") && comb.contains("h1, h2"),
            "expected F401 for `{cmd_args:?}`:\n{comb}"
        );
    }

    let s_cp = run_checker(&[
        "--source",
        fl.to_str().unwrap(),
        "--strict-termination",
        tr.to_str().unwrap(),
    ]);
    let s_cp_all = combined_output(&s_cp);
    assert!(
        !s_cp.status.success() && s_cp_all.contains("h1, h2"),
        "expected strict rejection from standalone checker on transitive chain:\n{s_cp_all}"
    );

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn item4_unproven_method_call_reported_and_rejected() {
    let d = tmp_dir("method_unproven");
    let src = r#"
struct Boxed {
  x: u64,
}

impl Boxed {
  fn unproven_m(self) -> u64 {
    while true {}
    self.x
  }
}

fn f(b: Boxed) -> u64
  ensures result == b.x
{
  let _ = b.unproven_m()
  b.x
} proof { omega }

fn main() {
  let _ = 0
}
"#;
    let fl = write_src(&d, "method_unproven", src);
    let tr = d.join("method_unproven.trace.json");

    // Non-strict explain prints `Boxed::unproven_m`.
    let exp = run_flint(&[
        "explain",
        "--proof",
        "--emit-proof-trace",
        tr.to_str().unwrap(),
        fl.to_str().unwrap(),
    ]);
    assert!(exp.status.success(), "non-strict explain failed:\n{}", combined_output(&exp));
    let exp_out = String::from_utf8_lossy(&exp.stdout);
    assert!(
        exp_out.contains("  ends only if these unproven functions end: Boxed::unproven_m\n"),
        "expected `Boxed::unproven_m` in explain output:\n{exp_out}"
    );

    // Non-strict standalone checker also reports `Boxed::unproven_m`.
    let cp_ok = run_checker(&["--source", fl.to_str().unwrap(), tr.to_str().unwrap()]);
    assert!(cp_ok.status.success(), "non-strict checker failed:\n{}", combined_output(&cp_ok));
    let cp_ok_out = String::from_utf8_lossy(&cp_ok.stdout);
    assert!(
        cp_ok_out.contains("ends only if these unproven functions end: Boxed::unproven_m"),
        "expected `Boxed::unproven_m` in standalone checker output:\n{cp_ok_out}"
    );

    // Strict rejection in `flint check`, `flint explain --proof`, `flint build`, and `flint-check-proof`.
    for cmd_args in [
        vec!["check", "--strict-termination", fl.to_str().unwrap()],
        vec!["explain", "--proof", "--strict-termination", fl.to_str().unwrap()],
        vec!["build", "--strict-termination", "-o", d.join("m.out").to_str().unwrap(), fl.to_str().unwrap()],
    ] {
        let out = run_flint(&cmd_args);
        let comb = combined_output(&out);
        assert!(
            !out.status.success() && comb.contains("F401") && comb.contains("Boxed::unproven_m"),
            "expected F401 for method call `{cmd_args:?}`:\n{comb}"
        );
    }

    let s_cp = run_checker(&[
        "--source",
        fl.to_str().unwrap(),
        "--strict-termination",
        tr.to_str().unwrap(),
    ]);
    let s_cp_all = combined_output(&s_cp);
    assert!(
        !s_cp.status.success() && s_cp_all.contains("Boxed::unproven_m"),
        "expected strict rejection from standalone checker on unproven method call:\n{s_cp_all}"
    );

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn item4_sorry_bearing_callee_reported_and_rejected_under_strict() {
    let d = tmp_dir("sorry_callee");
    let src = r#"
fn g(x: u64) -> u64
  ensures result == x
{
  while true
    invariant 1 == 1
    decreases 0
  {}
  x
} proof { sorry }

fn f(x: u64) -> u64
  ensures result == x
{
  g(x)
} proof { omega }
"#;
    let fl = write_src(&d, "sorry_callee", src);

    // Without `--strict-termination`, `--allow-sorry` succeeds and reports that `f` ends only if `g` ends.
    let exp = run_flint(&["explain", "--proof", "--allow-sorry", fl.to_str().unwrap()]);
    assert!(
        exp.status.success(),
        "explain --allow-sorry should succeed:\n{}",
        combined_output(&exp)
    );
    let exp_out = String::from_utf8_lossy(&exp.stdout);
    assert!(
        exp_out.contains("  ends only if these unproven functions end: g\n"),
        "expected sorry-bearing callee `g` to be reported under `f`:\n{exp_out}"
    );

    // With `--strict-termination`, `--allow-sorry` STILL rejects `f` with F401 because `g` is unproven!
    let s_exp = run_flint(&[
        "explain",
        "--proof",
        "--allow-sorry",
        "--strict-termination",
        fl.to_str().unwrap(),
    ]);
    let s_exp_all = combined_output(&s_exp);
    assert!(
        !s_exp.status.success() && s_exp_all.contains("F401") && s_exp_all.contains("g"),
        "expected F401 rejection for sorry-bearing callee under `--strict-termination`:\n{s_exp_all}"
    );

    let _ = std::fs::remove_dir_all(&d);
}
