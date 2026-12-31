#![forbid(unsafe_code)]
//! E2E tests: `enum`, `match`, `if let`, `Option<T>`, and `Result<T, E>` in proven functions.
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
    let d = std::env::temp_dir().join(format!("flint_item11_{tag}_{}_{id}", std::process::id()));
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
        "[{tag}] unexpected W401 warning on satisfiable enum contract:\n{exp_err}"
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

/// Assert that an invalid program fails with `F401` in BOTH `flint check` and `flint explain --proof`,
/// AND that `flint-check-proof --source` independently rejects a forged trivial trace for the same source!
fn assert_fails_f401_both_tools(dir: &Path, tag: &str, fn_name: &str, src: &str) {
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

    // Independently verify `flint-check-proof --source` rejects a forged trace claiming `True`!
    let forged = dir.join(format!("{tag}.forged.json"));
    let forged_json = format!(
        r#"{{
  "format": "flint-proof-trace-v1",
  "source": "{tag}.fl",
  "vcs": [{{
    "kind": "fn",
    "item": "{fn_name}",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {{}},
    "hyps": [],
    "goal": {{"k": "true"}},
    "proof": {{"k": "true"}}
  }}]
}}"#
    );
    std::fs::write(&forged, forged_json).unwrap();
    let cp = Command::new(checker_bin())
        .args(["--source", fl.to_str().unwrap(), forged.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        !cp.status.success(),
        "[{tag}] expected `flint-check-proof --source` to reject forged trace:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&cp.stdout),
        String::from_utf8_lossy(&cp.stderr),
    );
}

#[test]
fn item11_positive_all_enum_match_option_result_and_native_run() {
    let d = tmp_dir("pos_all");
    let src = r#"
// 1. User unit enum with `match` returning bounded codes + exact mapping
enum Mode {
  Fast,
  Safe,
  Exact,
}

fn mode_code(m: Mode) -> u64
  ensures result >= 1 && result <= 3
  ensures m == Mode::Fast => result == 1
  ensures m == Mode::Safe => result == 2
  ensures m == Mode::Exact => result == 3
  ensures result == match m {
    Mode::Fast => 1,
    Mode::Safe => 2,
    Mode::Exact => 3,
  }
{
  match m {
    Mode::Fast => 1,
    Mode::Safe => 2,
    Mode::Exact => 3,
  }
} proof {
  omega
}

fn flip_mode(m: Mode) -> Mode
  ensures m == Mode::Fast => result == Mode::Safe
  ensures m != Mode::Fast => result == Mode::Fast
{
  match m {
    Mode::Fast => Mode::Safe,
    _ => Mode::Fast,
  }
} proof {
  omega
}

// 2. User payload enum (multi-field payloads, guards, wildcard, overflow-checked arithmetic)
enum Op {
  Zero,
  Add(u64, u64),
  Scale(u32),
}

fn eval_op(op: Op, base: u64) -> u64
  requires base <= 1000
  requires match op {
    Op::Zero => true,
    Op::Add(a, b) => a <= 1000000 && b <= 1000000,
    Op::Scale(s) => s <= 1000,
  }
  ensures result <= 2000000
  ensures match op {
    Op::Zero => result == 0,
    Op::Add(a, b) => result == a + b,
    Op::Scale(s) => (s > 100 => result == 100000) && (s <= 100 => result == base + s as u64),
  }
{
  match op {
    Op::Add(a, b) => a + b,
    Op::Scale(s) if s > 100 => 100000,
    Op::Scale(s) => base + (s as u64),
    _ => 0,
  }
} proof {
  omega
}

fn eval_op_safe(op: Op, base: u64) -> u64
  ensures result <= 2000000
{
  if base > 1000 {
    return 0;
  }
  match op {
    Op::Zero => eval_op(Op::Zero, base),
    Op::Add(a, b) => {
      if a <= 1000000 && b <= 1000000 {
        return eval_op(Op::Add(a, b), base);
      }
      0
    }
    Op::Scale(s) => {
      if s <= 1000 {
        return eval_op(Op::Scale(s), base);
      }
      0
    }
  }
} proof {
  omega
}

// 3. `Option<usize>` checked lookup + callers using `match` and `if let` discharging `a[idx]` bounds!
fn find_checked(a: Slice<u64>, target: u64) -> Option<usize>
  ensures match result {
    Some(i) => i < a.len && a[i] == target,
    None => forall k in 0..a.len: a[k] != target,
  }
{
  let mut i: usize = 0;
  while i < a.len
    invariant i <= a.len
    invariant forall k in 0..i: a[k] != target
    decreases a.len - i
  {
    if a[i] == target {
      return Some(i);
    }
    i = i + 1;
  }
  None
} proof {
  omega
}

fn fetch_with_if_let(a: Slice<u64>, target: u64) -> u64
  ensures result == 0 || result == target
{
  if let Some(idx) = find_checked(a, target) {
    return a[idx];
  } else {
    return 0;
  }
} proof {
  omega
}

fn fetch_with_match(a: Slice<u64>, target: u64) -> u64
  ensures result == 999 || result == target
{
  match find_checked(a, target) {
    Some(idx) => a[idx],
    None => 999,
  }
} proof {
  omega
}

fn has_target(a: Slice<u64>, target: u64) -> bool
  ensures result => exists k in 0..a.len: a[k] == target
{
  let r: Option<usize> = find_checked(a, target);
  if let Some(idx) = r {
    witness idx;
    return true;
  }
  false
} proof {
  omega
}

// 4. `Result<u64, u8>` checked division + callers matching `Ok(q)` / `Err(e)` & `.is_ok()` / `.is_err()`
fn checked_div(a: u64, b: u64) -> Result<u64, u8>
  ensures b > 0 => result == Ok(a / b)
  ensures b == 0 => result == Err(1)
  ensures b > 0 => result.is_ok()
  ensures b == 0 => result.is_err()
{
  if b == 0 {
    return Err(1);
  }
  Ok(a / b)
} proof {
  omega
}

fn div_or_code(a: u64, b: u64) -> u64
  ensures b > 0 => result == a / b
  ensures b == 0 => result == 1
{
  let res: Result<u64, u8> = checked_div(a, b);
  match res {
    Ok(q) => q,
    Err(e) => e as u64,
  }
} proof {
  omega
}

// 5. Sequential `match` with guard fallthrough + scalar int/bool match + loop-mutated enum + qualified Option/Result
fn classify_opt(x: Option<u64>) -> u64
  ensures match x {
    Some(v) => (v > 10 => result == 1) && (v <= 10 => result == 2),
    None => result == 0,
  }
{
  let code: u64 = match x {
    Some(v) if v > 10 => 1,
    Some(v) => 2,
    None => 0,
  };
  code
} proof {
  omega
}

fn match_scalar_and_bool(n: u64, flag: bool) -> u64
  ensures n == 0 => result == 10
  ensures n == 1 => result == 20
  ensures n > 1 && flag => result == 30
  ensures n > 1 && !flag => result == 40
{
  match n {
    0 => 10,
    1 => 20,
    _ => match flag {
      true => 30,
      false => 40,
    },
  }
} proof {
  omega
}

fn qualified_option_result(x: u64) -> Option<u64>
  requires x < 100
  ensures x == 0 => result == Option::None
  ensures x > 0 => result == Option::Some(x + 1)
  ensures x == 0 => result.is_none()
  ensures x > 0 => result.is_some()
{
  if x == 0 {
    return Option::None;
  }
  Option::Some(x + 1)
} proof {
  omega
}

fn first_even_loop(a: Slice<u64>) -> Option<usize>
  ensures match result {
    Some(i) => i < a.len,
    None => true,
  }
{
  let mut found: Option<usize> = None;
  let mut i: usize = 0;
  while i < a.len
    invariant i <= a.len
    invariant match found {
      Some(idx) => idx < a.len,
      None => true,
    }
    decreases a.len - i
  {
    if a[i] == 42 {
      found = Some(i);
    }
    i = i + 1;
  }
  found
} proof {
  omega
}

fn main() -> i32 with { Alloc } {
  let c1: u64 = mode_code(Mode::Fast);
  let c2: u64 = mode_code(Mode::Safe);
  let c3: u64 = mode_code(Mode::Exact);
  let fm: u64 = mode_code(flip_mode(Mode::Fast));
  let fm2: u64 = mode_code(flip_mode(Mode::Exact));
  if c1 != 1 || c2 != 2 || c3 != 3 || fm != 2 || fm2 != 1 { return 1; }

  let o0: u64 = eval_op_safe(Op::Zero, 50);
  let o1: u64 = eval_op_safe(Op::Add(12, 30), 50);
  let o2: u64 = eval_op_safe(Op::Scale(20), 50);
  let o3: u64 = eval_op_safe(Op::Scale(200), 50);
  if o0 != 0 || o1 != 42 || o2 != 70 || o3 != 100000 { return 2; }

  let mut buf: Buf<u64> = Buf<u64>::new();
  buf.push(10);
  buf.push(42);
  buf.push(77);
  let f1: u64 = fetch_with_if_let(buf.as_slice(), 42);
  let f2: u64 = fetch_with_if_let(buf.as_slice(), 13);
  let f3: u64 = fetch_with_match(buf.as_slice(), 77);
  let f4: u64 = fetch_with_match(buf.as_slice(), 5);
  let h1: bool = has_target(buf.as_slice(), 42);
  let h2: bool = has_target(buf.as_slice(), 99);
  buf.free();
  if f1 != 42 || f2 != 0 || f3 != 77 || f4 != 999 || !h1 || h2 { return 3; }

  let d1: u64 = div_or_code(84, 2);
  let d2: u64 = div_or_code(84, 0);
  if d1 != 42 || d2 != 1 { return 4; }

  let g1: u64 = classify_opt(Some(25));
  let g2: u64 = classify_opt(Some(7));
  let g3: u64 = classify_opt(None);
  if g1 != 1 || g2 != 2 || g3 != 0 { return 5; }

  let s0: u64 = match_scalar_and_bool(0, false);
  let s1: u64 = match_scalar_and_bool(1, true);
  let s2: u64 = match_scalar_and_bool(9, true);
  let s3: u64 = match_scalar_and_bool(9, false);
  if s0 != 10 || s1 != 20 || s2 != 30 || s3 != 40 { return 6; }

  let q0: Option<u64> = qualified_option_result(0);
  let q1: Option<u64> = qualified_option_result(5);
  if !q0.is_none() || !q1.is_some() { return 7; }

  let mut buf2: Buf<u64> = Buf<u64>::new();
  buf2.push(7);
  buf2.push(42);
  let fe: Option<usize> = first_even_loop(buf2.as_slice());
  buf2.free();
  let fe_ok: bool = match fe { Some(idx) => idx == 1, None => false };
  if !fe_ok { return 8; }

  0
}
"#;

    let _trace = verify_and_check_strict(&d, "item11_all", src);

    // 6. Native build & run verifying actual runtime results for every case!
    let fl = d.join("item11_all.fl");
    let bin = d.join("item11_all_bin");
    let bld = run_flint(&[
        "build",
        "--no-cache",
        fl.to_str().unwrap(),
        "-o",
        bin.to_str().unwrap(),
    ]);
    assert!(
        bld.status.success(),
        "flint build failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&bld.stdout),
        String::from_utf8_lossy(&bld.stderr),
    );
    let run = Command::new(&bin).output().unwrap();
    assert!(
        run.status.success(),
        "native binary failed: rc={:?}, stderr={}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr),
    );

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn item11_negative_all_false_statements_rejected() {
    let d = tmp_dir("neg_all");

    // 1a. Returning Some(v) when ensures claims None
    assert_fails_f401_both_tools(
        &d,
        "neg_some_as_none",
        "bad_some",
        r#"
fn bad_some(x: u64) -> Option<u64>
  ensures result == None
{
  Some(x)
} proof {
  omega
}
"#,
    );

    // 1b. Returning None when ensures claims Some(x)
    assert_fails_f401_both_tools(
        &d,
        "neg_none_as_some",
        "bad_none",
        r#"
fn bad_none(x: u64) -> Option<u64>
  ensures result == Some(x)
{
  None
} proof {
  omega
}
"#,
    );

    // 2. Returning Ok(v) when ensures claims Err(1)
    assert_fails_f401_both_tools(
        &d,
        "neg_ok_as_err",
        "bad_ok",
        r#"
fn bad_ok(x: u64) -> Result<u64, u8>
  ensures result == Err(1)
{
  Ok(x)
} proof {
  omega
}
"#,
    );

    // 3. Wrong payload claim (`ensures result == Some(x + 1)` when returning `Some(x)`)
    assert_fails_f401_both_tools(
        &d,
        "neg_wrong_payload",
        "bad_payload",
        r#"
fn bad_payload(x: u64) -> Option<u64>
  requires x < 100
  ensures result == Some(x + 1)
{
  Some(x)
} proof {
  omega
}
"#,
    );

    // 4. Missing guard fallthrough (claiming second `Some(x)` arm implies `x <= 5` when first guard was `x > 10`)
    assert_fails_f401_both_tools(
        &d,
        "neg_guard_fallthrough",
        "bad_guard",
        r#"
fn bad_guard(opt: Option<u64>) -> u64
  ensures result <= 5
{
  match opt {
    Some(x) if x > 10 => 0,
    Some(x) => x,
    None => 0,
  }
} proof {
  omega
}
"#,
    );

    // 5. Overflow inside a `match` arm (`Add(a, b) => a + b` without bounds on `a, b`)
    assert_fails_f401_both_tools(
        &d,
        "neg_arm_overflow",
        "bad_overflow",
        r#"
enum Op {
  Zero,
  Add(u64, u64),
}

fn bad_overflow(op: Op) -> u64
  ensures result >= 0
{
  match op {
    Op::Zero => 0,
    Op::Add(a, b) => a + b,
  }
} proof {
  omega
}
"#,
    );

    // 6. Reading `a[idx]` in `if let Some(idx) = ...` when callee only ensured `idx <= a.len` (off-by-one!)
    assert_fails_f401_both_tools(
        &d,
        "neg_off_by_one_bounds",
        "bad_read",
        r#"
fn leaky_idx(a: Slice<u64>) -> Option<usize>
  ensures match result {
    Some(i) => i <= a.len,
    None => true,
  }
{
  Some(a.len)
} proof {
  omega
}

fn bad_read(a: Slice<u64>) -> u64
  ensures result >= 0
{
  if let Some(idx) = leaky_idx(a) {
    return a[idx];
  }
  0
} proof {
  omega
}
"#,
    );

    // 7a. Confusing two different enum variants (returning Color::Red when ensures claims Color::Blue)
    assert_fails_f401_both_tools(
        &d,
        "neg_variant_confusion",
        "bad_color",
        r#"
enum Color {
  Red,
  Green,
  Blue,
}

fn bad_color() -> Color
  ensures result == Color::Blue
{
  Color::Red
} proof {
  omega
}
"#,
    );

    // 7b. Direct `Color::Red == Color::Blue` claim
    assert_fails_f401_both_tools(
        &d,
        "neg_variant_eq_direct",
        "bad_color_eq",
        r#"
enum Color {
  Red,
  Green,
  Blue,
}

fn bad_color_eq() -> u64
  ensures Color::Red == Color::Blue
{
  0
} proof {
  omega
}
"#,
    );

    let _ = std::fs::remove_dir_all(&d);
}
