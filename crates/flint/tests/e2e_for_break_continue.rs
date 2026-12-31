#![forbid(unsafe_code)]
//! Regression tests: `for`, `break`, and `continue` (including labeled jumps and
//! nested `for`/`while` combinations).
//!
//! Every positive program must:
//!   1. prove cleanly via `flint explain --proof --strict-termination --emit-proof-trace`
//!   2. pass strict `flint-check-proof --source --strict-termination` (1-to-1 VC matching, zero new trusted rules)
//!   3. compile and execute natively with exact expected output
//!
//! Every negative / false program must:
//!   1. fail with diagnostic `F401` in `flint check --no-cache`
//!   2. be independently rejected by standalone `flint-check-proof --source --strict-termination` on a forged trace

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
    let d = std::env::temp_dir().join(format!("flint_item9_{tag}_{}_{id}", std::process::id()));
    let _ = std::fs::create_dir_all(&d);
    d
}

fn run_flint(args: &[&str]) -> std::process::Output {
    Command::new(flint_bin()).args(args).output().unwrap()
}

fn assert_proves_and_strict_checks(dir: &Path, name: &str, src: &str) -> PathBuf {
    let fl = dir.join(format!("{name}.fl"));
    let tr = dir.join(format!("{name}.trace.json"));
    std::fs::write(&fl, src).unwrap();
    let out = run_flint(&[
        "explain",
        "--proof",
        "--strict-termination",
        "--emit-proof-trace",
        tr.to_str().unwrap(),
        fl.to_str().unwrap(),
    ]);
    assert!(
        out.status.success(),
        "expected `{name}` to prove:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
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
        chk.status.success() && chk_out.starts_with("OK (source-bound):"),
        "expected strict flint-check-proof --source --strict-termination to accept `{name}`:\nstdout:\n{chk_out}\nstderr:\n{chk_err}"
    );
    fl
}

fn build_and_run_native(dir: &Path, name: &str, fl: &Path) -> String {
    let bin = dir.join(format!("{name}_bin"));
    let bld = run_flint(&["build", fl.to_str().unwrap(), "-o", bin.to_str().unwrap()]);
    assert!(
        bld.status.success(),
        "expected `{name}` to build natively:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&bld.stdout),
        String::from_utf8_lossy(&bld.stderr)
    );
    let run = Command::new(&bin).output().unwrap();
    assert!(
        run.status.success(),
        "expected `{name}` native binary to exit 0:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    String::from_utf8_lossy(&run.stdout).to_string()
}

fn assert_rejected_in_both_tools(dir: &Path, tag: &str, fn_name: &str, src: &str) {
    let fl = dir.join(format!("{tag}.fl"));
    std::fs::write(&fl, src).unwrap();

    // 1. `flint check --no-cache` MUST fail with F401
    let out = run_flint(&["check", "--no-cache", fl.to_str().unwrap()]);
    let comb = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        !out.status.success() && comb.contains("F401"),
        "[{tag}] expected `flint check` to fail with F401:\n{comb}"
    );

    // 2. Standalone `flint-check-proof --source --strict-termination` MUST reject a forged trace
    let forged = format!(
        r#"{{
  "format": "flint-proof-trace-v1",
  "source": "{tag}.fl",
  "vcs": [{{
    "kind": "fn",
    "item": "{fn_name}",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {{}},
    "hyps": [],
    "goal": {{"k": "T"}},
    "proof": {{"k": "true"}}
  }}]
}}"#
    );
    let tr = dir.join(format!("{tag}.forged.json"));
    std::fs::write(&tr, forged).unwrap();
    let chk = Command::new(checker_bin())
        .args([
            "--source",
            fl.to_str().unwrap(),
            "--strict-termination",
            tr.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    let chk_comb = format!(
        "{}{}",
        String::from_utf8_lossy(&chk.stdout),
        String::from_utf8_lossy(&chk.stderr)
    );
    assert!(
        !chk.status.success(),
        "[{tag}] expected standalone flint-check-proof --source --strict-termination to reject:\n{chk_comb}"
    );
}

#[test]
fn item9_positive_for_break_continue_prove_strict_check_and_run_natively() {
    let d = tmp_dir("pos");
    let src = r#"
// 1a. `for i in 0..a.len` summing elements with automatic bounds discharge (zero redundant `if i < a.len`!)
fn sum_bytes(a: Slice<u8>) -> u64
  requires a.len <= 1000
  ensures result <= a.len * 255
{
  let mut sum: u64 = 0
  for i in 0..a.len
    invariant sum <= i * 255
  {
    sum = sum + (a[i] as u64)
  }
  sum
} proof { omega }

// 1b. `for i in 0..n` copying slice into `inout Buf<u8>` with bounds discharged
fn copy_prefix(src: Slice<u8>, inout dst: Buf<u8>, n: usize)
  requires n <= src.len
  requires n <= dst.len
  ensures dst.len == old(dst).len
  ensures forall k in 0..n: dst[k] == src[k]
{
  for i in 0..n
    invariant dst.len == old(dst).len
    invariant forall k in 0..i: dst[k] == src[k]
  {
    dst[i] = src[i]
  }
} proof { omega }

// 1c. `for i in 0..a.len` without explicit `invariant` (defaults to `true`, discharges `a[i]` bounds)
fn has_target_ret(a: Slice<u64>, target: u64) -> u64
  ensures result == 0 || result == 1
{
  for i in 0..a.len {
    if a[i] == target {
      return 1
    }
  }
  0
} proof { omega }

// 2. `for` with `break`: linear search proving exact found/not-found postcondition
fn linear_search_for(a: Slice<u64>, target: u64) -> usize
  ensures result <= a.len
  ensures result < a.len => a[result] == target
  ensures forall k in 0..result: a[k] != target
{
  let mut res: usize = a.len
  for i in 0..a.len
    invariant res == a.len
    invariant forall k in 0..i: a[k] != target
  {
    if a[i] == target {
      res = i
      break
    }
  }
  res
} proof { omega }

// 3. `while` with `break`: disjunctive postcondition covering BOTH normal `!cond` exit AND `break` exit
fn linear_search_while(a: Slice<u64>, target: u64) -> usize
  ensures result <= a.len
  ensures result < a.len => a[result] == target
  ensures forall k in 0..result: a[k] != target
{
  let mut i: usize = 0
  while i < a.len
    invariant i <= a.len
    invariant forall k in 0..i: a[k] != target
    decreases a.len - i
  {
    if a[i] == target {
      break
    }
    i = i + 1
  }
  i
} proof { omega }

// 4. `for` with `continue`: skipping zero elements while maintaining invariant
fn sum_nonzero_for(a: Slice<u8>) -> u64
  requires a.len <= 1000
  ensures result <= a.len * 255
{
  let mut sum: u64 = 0
  for i in 0..a.len
    invariant sum <= i * 255
  {
    if a[i] == 0 {
      continue
    }
    sum = sum + (a[i] as u64)
  }
  sum
} proof { omega }

// 5. `while` with `continue`: incrementing `i = i + 1; continue` (strictly decreasing!)
fn count_nonzero_while(a: Slice<u8>) -> usize
  ensures result <= a.len
{
  let mut i: usize = 0
  let mut cnt: usize = 0
  while i < a.len
    invariant i <= a.len
    invariant cnt <= i
    decreases a.len - i
  {
    if a[i] == 0 {
      i = i + 1
      continue
    }
    cnt = cnt + 1
    i = i + 1
  }
  cnt
} proof { omega }

// 6a. Nested `for` inside `for` with inner `break` and inner `continue`:
//     inner `break` exits ONLY inner loop and preserves outer loop invariant!
fn nested_for_break_continue(a: Slice<u8>, m: usize) -> usize
  requires a.len <= 100
  requires m <= 100
  ensures result <= a.len * 100
{
  let mut total: usize = 0
  for i in 0..a.len
    invariant total <= i * 100
  {
    let mut row: usize = 0
    for j in 0..m
      invariant row <= j
    {
      if j == 3 {
        continue
      }
      if a[i] == 0 {
        break
      }
      row = row + 1
    }
    total = total + row
  }
  total
} proof { omega }

// 6b. Nested `for` inside `while` with inner `break`: outer `while` still proves termination!
fn for_inside_while_with_break(n: usize, m: usize) -> usize
  requires n <= 100
  requires m <= 100
  ensures result == n
{
  let mut i: usize = 0
  while i < n
    invariant i <= n
    decreases n - i
  {
    let mut steps: usize = 0
    for j in 0..m
      invariant steps <= j
    {
      if j == 2 {
        break
      }
      steps = steps + 1
    }
    i = i + 1
  }
  i
} proof { omega }

// 6c. Labeled `'outer: for` with `break 'outer` and `continue 'outer`
fn labeled_nested_for(a: Slice<u64>, target: u64, cols: usize) -> usize
  requires cols <= 10
  ensures result <= a.len
  ensures result < a.len => a[result] == target
{
  let mut found: usize = a.len
  'outer: for i in 0..a.len
    invariant found == a.len
  {
    for j in 0..cols
      invariant found == a.len
    {
      if a[i] == target {
        found = i
        break 'outer
      }
      if j == 1 {
        continue 'outer
      }
    }
  }
  found
} proof { omega }

// 6d. Labeled `'outer: while` with `continue 'outer` (strictly decreasing outer metric before jumping!)
fn labeled_while_continue_outer(n: usize, m: usize) -> usize
  ensures result == n
{
  let mut i: usize = 0
  'outer: while i < n
    invariant i <= n
    decreases n - i
  {
    let i0: usize = i
    for j in 0..m
      invariant i == i0
    {
      if j == 0 {
        i = i + 1
        continue 'outer
      }
    }
    i = i + 1
  }
  i
} proof { omega }

// 7. `for i in lo..hi` with arbitrary `lo`/`hi` (including `lo > hi` -> 0 iterations)
//    and `for i in 0..k` where `k` is mutated inside body (snapshot semantics!)
fn for_range_empty_safe(lo: usize, hi: usize) -> usize
  ensures (lo >= hi => result == 0) && (lo < hi => result == hi - lo)
{
  let mut cnt: usize = 0
  for i in lo..hi
    invariant cnt == i - lo
  {
    cnt = cnt + 1
  }
  cnt
} proof { omega }

fn for_snapshot_hi_mutated(n: usize) -> usize
  requires n <= 1000
  ensures result == n
{
  let mut k: usize = n
  let mut cnt: usize = 0
  for i in 0..k
    invariant cnt == i
    invariant k == n + i
  {
    k = k + 1
    cnt = cnt + 1
  }
  cnt
} proof { omega }

fn main() with { Fs, Alloc } {
  let mut bytes = Buf<u8>::new()
  bytes.push(10 as u8)
  bytes.push(0 as u8)
  bytes.push(25 as u8)
  bytes.push(5 as u8)
  let s1 = sum_bytes(bytes.as_slice())
  let mut dst = Buf<u8>::new()
  dst.push(0 as u8)
  dst.push(0 as u8)
  dst.push(0 as u8)
  dst.push(0 as u8)
  copy_prefix(bytes.as_slice(), inout dst, 3)
  let mut d2: u64 = 0
  if dst.len == 4 {
    d2 = dst[2] as u64
  }

  let mut nums = Buf<u64>::new()
  nums.push(10)
  nums.push(20)
  nums.push(30)
  nums.push(20)
  let r_has = has_target_ret(nums.as_slice(), 30)
  let r_for = linear_search_for(nums.as_slice(), 20)
  let r_for_miss = linear_search_for(nums.as_slice(), 99)
  let r_while = linear_search_while(nums.as_slice(), 30)
  let r_snz = sum_nonzero_for(bytes.as_slice())
  let r_cnz = count_nonzero_while(bytes.as_slice())
  let r_nested = nested_for_break_continue(bytes.as_slice(), 5)
  let r_fw = for_inside_while_with_break(7, 5)
  let r_lbl = labeled_nested_for(nums.as_slice(), 20, 4)
  let r_lwc = labeled_while_continue_outer(6, 3)
  let r_empty = for_range_empty_safe(10, 4)
  let r_nonempty = for_range_empty_safe(3, 8)
  let r_snap = for_snapshot_hi_mutated(9)

  bytes.free()
  dst.free()
  nums.free()

  Fs.print_u64(s1)
  Fs.print_u64(d2)
  Fs.print_u64(r_has)
  Fs.print_u64(r_for as u64)
  Fs.print_u64(r_for_miss as u64)
  Fs.print_u64(r_while as u64)
  Fs.print_u64(r_snz)
  Fs.print_u64(r_cnz as u64)
  Fs.print_u64(r_nested as u64)
  Fs.print_u64(r_fw as u64)
  Fs.print_u64(r_lbl as u64)
  Fs.print_u64(r_lwc as u64)
  Fs.print_u64(r_empty as u64)
  Fs.print_u64(r_nonempty as u64)
  Fs.print_u64(r_snap as u64)
}
"#;
    let fl = assert_proves_and_strict_checks(&d, "item9_pos", src);
    let out = build_and_run_native(&d, "item9_pos", &fl);
    let lines: Vec<&str> = out.lines().map(str::trim).collect();
    assert_eq!(
        lines,
        vec!["40", "25", "1", "1", "4", "2", "40", "3", "12", "7", "1", "6", "0", "5", "9"],
        "unexpected native output:\n{out}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn item9_negative_false_statements_rejected_in_prover_and_checker() {
    let d = tmp_dir("neg");

    // 1. `while` with `break` claiming postcondition `!cond` (`i == n`) after breaking when `i < n`
    assert_rejected_in_both_tools(
        &d,
        "neg1_while_break_claims_not_cond",
        "bad_while_break",
        r#"
fn bad_while_break(a: Slice<u64>, target: u64) -> usize
  ensures result == a.len
{
  let mut i: usize = 0
  while i < a.len
    invariant i <= a.len
    decreases a.len - i
  {
    if a[i] == target {
      break
    }
    i = i + 1
  }
  i
} proof { omega }
"#,
    );

    // 2. `for` with `break` claiming full-range property when `break` exited early at `i < a.len`
    assert_rejected_in_both_tools(
        &d,
        "neg2_for_break_claims_full_range",
        "bad_for_break",
        r#"
fn bad_for_break(a: Slice<u64>, target: u64) -> usize
  ensures forall k in 0..a.len: a[k] != target
{
  let mut found: usize = a.len
  for i in 0..a.len
    invariant forall k in 0..i: a[k] != target
  {
    if a[i] == target {
      found = i
      break
    }
  }
  found
} proof { omega }
"#,
    );

    // 3. `while` with `continue` that does NOT decrement `decreases` (infinite loop!)
    assert_rejected_in_both_tools(
        &d,
        "neg3_while_continue_non_decreasing",
        "bad_while_cont_inf",
        r#"
fn bad_while_cont_inf(a: Slice<u64>) -> usize
  ensures result == a.len
{
  let mut i: usize = 0
  while i < a.len
    invariant i <= a.len
    decreases a.len - i
  {
    if a[i] == 0 {
      continue
    }
    i = i + 1
  }
  i
} proof { omega }
"#,
    );

    // 4. `while` with `continue` that breaks the loop `invariant`
    assert_rejected_in_both_tools(
        &d,
        "neg4_while_continue_breaks_invariant",
        "bad_while_cont_inv",
        r#"
fn bad_while_cont_inv(a: Slice<u8>) -> usize
  ensures result <= a.len
{
  let mut i: usize = 0
  let mut cnt: usize = 0
  while i < a.len
    invariant i <= a.len
    invariant cnt <= i
    decreases a.len - i
  {
    if a[i] == 0 {
      cnt = cnt + 2
      i = i + 1
      continue
    }
    i = i + 1
  }
  cnt
} proof { omega }
"#,
    );

    // 5. `for` with `continue` that breaks the loop `invariant`
    assert_rejected_in_both_tools(
        &d,
        "neg5_for_continue_breaks_invariant",
        "bad_for_cont_inv",
        r#"
fn bad_for_cont_inv(a: Slice<u8>) -> usize
  requires a.len <= 100
  ensures result <= a.len
{
  let mut cnt: usize = 0
  for i in 0..a.len
    invariant cnt <= i
  {
    if a[i] == 0 {
      cnt = cnt + 2
      continue
    }
    cnt = cnt + 1
  }
  cnt
} proof { omega }
"#,
    );

    // 6. `for` loop modifying an outer variable without keeping it in invariant (havoc test)
    assert_rejected_in_both_tools(
        &d,
        "neg6_for_havoc_outer_var",
        "bad_for_havoc",
        r#"
fn bad_for_havoc(n: usize) -> usize
  ensures result == 5
{
  let mut x: usize = 5
  for i in 0..n {
    x = 7
  }
  x
} proof { omega }
"#,
    );

    // 7. `for i in lo..hi` where `lo > hi` possible, claiming `hi >= lo` after loop
    assert_rejected_in_both_tools(
        &d,
        "neg7_for_empty_range_claims_hi_ge_lo",
        "bad_for_empty_range",
        r#"
fn bad_for_empty_range(lo: usize, hi: usize) -> usize
  ensures hi >= lo
{
  let mut x: usize = 0
  for i in lo..hi
    invariant lo <= i && i <= hi
  {
    x = 1
  }
  x
} proof { omega }
"#,
    );

    // 8. Soundness Trap A: inner `for` with `break` skips decrementing outer `while` `decreases`!
    assert_rejected_in_both_tools(
        &d,
        "neg8_inner_break_causes_outer_infinite",
        "bad_inner_break_outer_inf",
        r#"
fn bad_inner_break_outer_inf(n: usize, m: usize) -> usize
  ensures result == n
{
  let mut i: usize = 0
  while i < n
    invariant i <= n
    decreases n - i
  {
    let mut done: u64 = 1
    for j in 0..m
      invariant done == 1
    {
      if j == 0 {
        done = 0
        break
      }
    }
    if done == 1 {
      i = i + 1
    }
  }
  i
} proof { omega }
"#,
    );

    // 9. Soundness Trap B: inner `for` with `continue 'outer` skips decrementing outer `while` `decreases`!
    assert_rejected_in_both_tools(
        &d,
        "neg9_inner_continue_outer_infinite",
        "bad_cont_outer_inf",
        r#"
fn bad_cont_outer_inf(n: usize, m: usize) -> usize
  ensures result == n
{
  let mut i: usize = 0
  'outer: while i < n
    invariant i <= n
    decreases n - i
  {
    for j in 0..m
      invariant i < n
    {
      if j == 0 {
        continue 'outer
      }
    }
    i = i + 1
  }
  i
} proof { omega }
"#,
    );

    // 10. Labeled `break 'outer` exiting early claims full-completion postcondition
    assert_rejected_in_both_tools(
        &d,
        "neg10_labeled_break_outer_claims_full",
        "bad_break_outer",
        r#"
fn bad_break_outer(n: usize, m: usize) -> usize
  ensures result == n
{
  let mut cnt: usize = 0
  'outer: for i in 0..n
    invariant cnt == i
  {
    for j in 0..m {
      if j == 0 {
        break 'outer
      }
    }
    cnt = cnt + 1
  }
  cnt
} proof { omega }
"#,
    );

    // 11. Signed negative `lo: i64` in `for i in lo..hi` must fail unsigned-range safety!
    assert_rejected_in_both_tools(
        &d,
        "neg11_for_signed_negative_lo",
        "bad_signed_lo",
        r#"
fn bad_signed_lo(lo: i64, hi: usize) -> usize
  ensures result == 0
{
  for i in lo..hi {
  }
  0
} proof { omega }
"#,
    );

    // 12. Snapshot soundness: mutating `k` inside `for i in 0..k` does NOT extend loop bound to `k_final`!
    assert_rejected_in_both_tools(
        &d,
        "neg12_for_mutated_hi_claims_final_k",
        "bad_mut_hi",
        r#"
fn bad_mut_hi(n: usize) -> usize
  requires n <= 1000
  ensures result == 2 * n
{
  let mut k: usize = n
  let mut cnt: usize = 0
  for i in 0..k
    invariant cnt == i
    invariant k == n + i
  {
    k = k + 1
    cnt = cnt + 1
  }
  cnt
} proof { omega }
"#,
    );

    let _ = std::fs::remove_dir_all(&d);
}
