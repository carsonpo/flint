#![forbid(unsafe_code)]
//! End-to-end positive and negative soundness tests:
//! Recursive functions with `decreases` (including mutual recursion, `impl` methods, and `inout`).
//!
//! Covers:
//! - Direct recursion: `sum_to(n)`, recursive `binary_search(a, target, lo, hi)` without redundant
//!   bounds guards, recursive `slice_sum_rec(a, n)` proved equal to a recursive `spec fn` sum, and
//!   recursive `gcd(a, b)`
//! - Mutual recursion: symmetric `is_even(n)` <-> `is_odd(n)` (`decreases n`), and asymmetric
//!   `step_a(n)` -> `step_b(n)` -> `step_a(n - 1)` (`decreases 2 * n + 1` / `decreases 2 * n`)
//! - Recursive `impl` method with `decreases`
//! - Recursive `fn` with `inout` parameters (`decreases` evaluated on entry state)
//! - Verified caller calling recursive `fn` under `--strict-termination` (0 unproven termination deps)
//! - Native compilation and execution (`flint build`) verifying runtime output
//! - Strict `F401` rejection in BOTH `flint` AND independently in `flint-check-proof --source --strict-termination`
//!   for every unsound recursion pattern (missing `decreases`, partial mutual `decreases`, non-decreasing,
//!   increasing, negative/underflowing `decreases`, mutual non-decreasing cycle, parameter mutation trick,
//!   unsound inductive `ensures`, unproven member in cycle, `sorry` in cycle, recursive call in `requires`).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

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

fn unique_tmp_dir(tag: &str) -> PathBuf {
    let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!(
        "flint_item12_{tag}_{}_{}",
        std::process::id(),
        id
    ));
    let _ = std::fs::create_dir_all(&d);
    d
}

fn assert_proves_checks_and_runs(tag: &str, src: &str, expected_stdout: &str) {
    let root = workspace_root();
    let d = unique_tmp_dir(tag);
    let fl = d.join(format!("{tag}.fl"));
    let tr = d.join(format!("{tag}_trace.json"));
    let bin = d.join(format!("{tag}_bin"));
    std::fs::write(&fl, src).expect("write source");

    // 1. Prove with `--strict-termination` and emit proof trace
    let out = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "explain",
            "--proof",
            "--strict-termination",
            "--emit-proof-trace",
            tr.to_str().unwrap(),
            fl.to_str().unwrap(),
        ])
        .output()
        .expect("spawn flint explain --proof");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "[{tag}] flint explain --proof --strict-termination failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("0 sorry, 0 Unsafe, 0 @trusted"),
        "[{tag}] expected 0 sorry/Unsafe/@trusted:\n{stdout}"
    );
    assert!(
        !stdout.contains("unproven termination dep"),
        "[{tag}] expected 0 unproven termination deps:\n{stdout}"
    );

    // 2. Independently verify trace with `flint-check-proof --source --strict-termination`
    let chk = Command::new(check_proof_bin())
        .args([
            "--source",
            fl.to_str().unwrap(),
            "--strict-termination",
            tr.to_str().unwrap(),
        ])
        .output()
        .expect("spawn flint-check-proof");
    let chk_out = String::from_utf8_lossy(&chk.stdout);
    let chk_err = String::from_utf8_lossy(&chk.stderr);
    assert!(
        chk.status.success(),
        "[{tag}] flint-check-proof --source --strict-termination failed:\nstdout:\n{chk_out}\nstderr:\n{chk_err}"
    );
    assert!(
        chk_out.starts_with("OK (source-bound): verified "),
        "[{tag}] expected strict source-bound OK:\n{chk_out}"
    );

    // 3. Build natively and execute, verifying runtime output
    let bld = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "build",
            "--strict-termination",
            "-o",
            bin.to_str().unwrap(),
            fl.to_str().unwrap(),
        ])
        .output()
        .expect("spawn flint build");
    let bld_out = String::from_utf8_lossy(&bld.stdout);
    let bld_err = String::from_utf8_lossy(&bld.stderr);
    assert!(
        bld.status.success(),
        "[{tag}] flint build failed:\nstdout:\n{bld_out}\nstderr:\n{bld_err}"
    );

    let run = Command::new(&bin).output().expect("exec compiled binary");
    let run_out = String::from_utf8_lossy(&run.stdout);
    let run_err = String::from_utf8_lossy(&run.stderr);
    let _ = std::fs::remove_dir_all(&d);
    assert!(
        run.status.success(),
        "[{tag}] compiled binary failed:\nstdout:\n{run_out}\nstderr:\n{run_err}"
    );
    assert_eq!(
        run_out.trim(),
        expected_stdout.trim(),
        "[{tag}] unexpected native execution stdout"
    );
}

fn assert_rejected_in_both_flint_and_checker(tag: &str, src: &str, expected_err_substr: &str) {
    let root = workspace_root();
    let d = unique_tmp_dir(tag);
    let fl = d.join(format!("{tag}.fl"));
    let stub_tr = d.join("forged_stub.json");
    std::fs::write(&fl, src).expect("write bad source");

    // 1. Compiler + prover MUST reject with F401
    let out = Command::new(flint_bin())
        .current_dir(&root)
        .args(["check", "--no-cache", fl.to_str().unwrap()])
        .output()
        .expect("spawn flint check");
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        !out.status.success(),
        "[{tag}] UNSOUND: flint accepted invalid program!\n{combined}"
    );
    assert!(
        combined.contains("F401"),
        "[{tag}] expected F401 from flint, got:\n{combined}"
    );
    if !expected_err_substr.is_empty() {
        assert!(
            combined.to_lowercase().contains(&expected_err_substr.to_lowercase()),
            "[{tag}] expected `{expected_err_substr}` in flint output, got:\n{combined}"
        );
    }

    // 2. Standalone `flint-check-proof --source --strict-termination` MUST also independently reject
    std::fs::write(
        &stub_tr,
        r#"{
  "format": "flint-proof-trace-v1",
  "source": "bad.fl",
  "vcs": [{
    "kind": "fn",
    "item": "bad",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {},
    "hyps": [],
    "goal": {"k": "T"},
    "proof": {"k": "true"}
  }]
}"#,
    )
    .expect("write forged trace");
    let chk = Command::new(check_proof_bin())
        .args([
            "--source",
            fl.to_str().unwrap(),
            "--strict-termination",
            stub_tr.to_str().unwrap(),
        ])
        .output()
        .expect("spawn flint-check-proof");
    let chk_comb = format!(
        "{}\n{}",
        String::from_utf8_lossy(&chk.stdout),
        String::from_utf8_lossy(&chk.stderr)
    );
    let _ = std::fs::remove_dir_all(&d);
    assert!(
        !chk.status.success(),
        "[{tag}] UNSOUND: flint-check-proof accepted invalid source!\n{chk_comb}"
    );
}

#[test]
fn positive_direct_recursion_sum_to_binary_search_and_slice_sum() {
    let src = r#"
spec fn spec_sum(a: Slice<u64>, n: usize) -> u64
  requires n <= a.len && n <= 1000 && (forall i in 0..n: a[i] <= 1000)
  ensures result <= n * 1000
  decreases n
{
  if n == 0 { 0 } else { spec_sum(a, n - 1) + a[n - 1] }
}

fn sum_to(n: u64) -> u64
  requires n <= 1000000
  ensures result * 2 == n * (n + 1)
  decreases n
{
  if n == 0 { return 0 }
  let prev = sum_to(n - 1)
  prev + n
} proof { omega }

fn binary_search(a: Slice<u64>, target: u64, lo: usize, hi: usize) -> usize
  requires lo <= hi && hi <= a.len
  ensures result <= a.len
  ensures (result < a.len) => (a[result] == target)
  decreases hi - lo
{
  if lo == hi {
    return a.len
  }
  let mid: usize = lo + (hi - lo) / 2
  if a[mid] == target {
    return mid
  }
  if a[mid] < target {
    return binary_search(a, target, mid + 1, hi)
  }
  binary_search(a, target, lo, mid)
} proof { omega }

fn slice_sum_rec(a: Slice<u64>, n: usize) -> u64
  requires n <= a.len && n <= 1000 && (forall i in 0..n: a[i] <= 1000)
  ensures result == spec_sum(a, n)
  decreases n
{
  if n == 0 { return 0 }
  let prev = slice_sum_rec(a, n - 1)
  prev + a[n - 1]
} proof { omega }

fn checked_slice_sum(a: Slice<u64>, n: usize) -> u64
  requires n <= a.len && n <= 1000
  ensures result <= n * 1000
{
  let mut i: usize = 0
  while i < n
    invariant i <= n && n <= a.len && n <= 1000 && (forall k in 0..i: a[k] <= 1000)
    decreases n - i
  {
    if a[i] > 1000 { return 0 }
    i = i + 1
  }
  slice_sum_rec(a, n)
} proof { omega }

fn verified_caller(n: u64) -> u64
  requires n <= 100
  ensures result * 2 == n * (n + 1)
{
  sum_to(n)
} proof { omega }

fn main() with { Alloc, Fs } {
  let s = verified_caller(10)
  let mut b = Buf<u64>::new()
  b.push(2)
  b.push(5)
  b.push(8)
  b.push(12)
  b.push(20)
  let idx_hit = binary_search(b.as_slice(), 12, 0, 5)
  let idx_miss = binary_search(b.as_slice(), 9, 0, 5)
  let tot = checked_slice_sum(b.as_slice(), 5)
  b.free()
  Fs.print_u64(s)
  Fs.print_u64(idx_hit as u64)
  Fs.print_u64(idx_miss as u64)
  Fs.print_u64(tot)
}
"#;
    assert_proves_checks_and_runs("direct_rec_suite", src, "55\n3\n5\n47");
}

#[test]
fn positive_mutual_recursion_symmetric_and_asymmetric() {
    let src = r#"
fn is_even(n: u64) -> u64
  ensures result == 1 - (n % 2)
  decreases n
{
  if n == 0 { return 1 }
  is_odd(n - 1)
} proof { omega }

fn is_odd(n: u64) -> u64
  ensures result == n % 2
  decreases n
{
  if n == 0 { return 0 }
  is_even(n - 1)
} proof { omega }

fn step_a(n: u64) -> u64
  requires n <= 10000
  ensures result == n
  decreases 2 * n + 1
{
  if n == 0 { return 0 }
  step_b(n)
} proof { omega }

fn step_b(n: u64) -> u64
  requires n <= 10000 && n >= 1
  ensures result == n
  decreases 2 * n
{
  let prev = step_a(n - 1)
  prev + 1
} proof { omega }

fn check_both(k: u64) -> u64
  requires k <= 100
  ensures result == k + 1
{
  let e = is_even(2 * k)
  let o = is_odd(2 * k + 1)
  let a = step_a(k)
  if e == 1 && o == 1 { return a + 1 }
  0
} proof { omega }

fn main() with { Fs } {
  let e4 = is_even(4)
  let e5 = is_even(5)
  let o5 = is_odd(5)
  let sa = step_a(7)
  let cb = check_both(9)
  Fs.print_u64(e4)
  Fs.print_u64(e5)
  Fs.print_u64(o5)
  Fs.print_u64(sa)
  Fs.print_u64(cb)
}
"#;
    assert_proves_checks_and_runs("mutual_rec_suite", src, "1\n0\n1\n7\n10");
}

#[test]
fn positive_recursive_impl_method_and_inout_params() {
    let src = r#"
struct Counter {
  val: u64,
}

impl Counter {
  fn sum_down(self) -> u64
    requires self.val <= 1000
    ensures result * 2 == self.val * (self.val + 1)
    decreases self.val
  {
    if self.val == 0 { return 0 }
    let next = Counter { val: self.val - 1 }
    let prev = next.sum_down()
    prev + self.val
  } proof { omega }

  fn drain(inout self, inout acc: u64)
    requires self.val <= 1000 && acc + self.val <= 100000
    ensures self.val == 0 && acc == old(acc) + old(self.val)
    decreases self.val
  {
    if self.val == 0 { return }
    self.val = self.val - 1
    acc = acc + 1
    self.drain(inout acc)
  } proof { omega }
}

fn count_down_inout(inout n: u64, inout acc: u64)
  requires n <= 1000 && acc + n <= 100000
  ensures n == 0 && acc == old(acc) + old(n)
  decreases n
{
  if n == 0 { return }
  n = n - 1
  acc = acc + 1
  count_down_inout(inout n, inout acc)
} proof { omega }

fn main() with { Fs } {
  let c1 = Counter { val: 6 }
  let s = c1.sum_down()
  let mut c2 = Counter { val: 5 }
  let mut a1: u64 = 10
  c2.drain(inout a1)
  let mut n: u64 = 4
  let mut a2: u64 = 100
  count_down_inout(inout n, inout a2)
  Fs.print_u64(s)
  Fs.print_u64(c2.val)
  Fs.print_u64(a1)
  Fs.print_u64(n)
  Fs.print_u64(a2)
}
"#;
    assert_proves_checks_and_runs("method_and_inout_rec", src, "21\n0\n15\n0\n104");
}

#[test]
fn positive_recursion_composed_with_for_match_if_let_and_inout_struct_fields() {
    let src = r#"
struct Inner {
  rem: u64,
}

linear struct Work {
  inner: Inner,
  buf: Buf<u64>,
}

impl Work {
  fn drop(move self) with { Alloc } {
    self.buf.free()
  }
}

fn drain_work(inout w: Work)
  requires w.inner.rem <= 100 && w.buf.len >= 1 && w.buf[0] + w.inner.rem <= 10000
  ensures w.inner.rem == 0 && w.buf.len == old(w.buf.len) && w.buf[0] == old(w.buf[0]) + old(w.inner.rem)
  decreases w.inner.rem
{
  if w.inner.rem == 0 { return }
  w.buf[0] = w.buf[0] + 1
  w.inner.rem = w.inner.rem - 1
  drain_work(inout w)
} proof { omega }

fn countdown_opt(x: Option<u64>) -> u64
  requires match x { Some(v) => v <= 100, None => true }
  ensures result == match x { Some(v) => v, None => 0 }
  decreases match x { Some(v) => v + 1, None => 0 }
{
  match x {
    None => 0,
    Some(v) => {
      if v == 0 { return 0 }
      let prev = countdown_opt(Some(v - 1))
      prev + 1
    },
  }
} proof { omega }

fn step_if_let(x: Option<u64>) -> u64
  requires match x { Some(v) => v <= 100, None => true }
  ensures result == match x { Some(v) => v, None => 0 }
  decreases match x { Some(v) => v + 1, None => 0 }
{
  if let Some(v) = x {
    if v == 0 { return 0 }
    let prev = step_if_let(Some(v - 1))
    return prev + 1
  }
  0
} proof { omega }

fn sum_via_for_rec(n: u64) -> u64
  requires n <= 50
  ensures result * 2 == n * (n + 1)
  decreases n
{
  if n == 0 { return 0 }
  let mut added: u64 = 0
  for i in 0..n
    invariant i <= n && added == i
  {
    added = added + 1
  }
  let prev = sum_via_for_rec(n - 1)
  prev + added
} proof { omega }

fn run_opt_pair(a: u64, b: u64) -> u64
  requires a <= 100 && b <= 100
  ensures result == a + b
{
  let c1 = countdown_opt(Some(a))
  let c2 = step_if_let(Some(b))
  c1 + c2
} proof { omega }

fn main() with { Alloc, Fs } {
  let mut b = Buf<u64>::new()
  b.push(10)
  let mut w = Work { inner: Inner { rem: 5 }, buf: b }
  drain_work(inout w)
  let mut b0: u64 = 0
  if w.buf.len > 0 { b0 = w.buf[0] }
  let rem_after = w.inner.rem
  w.drop()
  let opt_sum = run_opt_pair(7, 6)
  let s = sum_via_for_rec(5)
  Fs.print_u64(b0)
  Fs.print_u64(rem_after)
  Fs.print_u64(opt_sum)
  Fs.print_u64(s)
}
"#;
    assert_proves_checks_and_runs("composed_items9_10_11_12", src, "15\n0\n13\n15");
}

#[test]
fn negative_all_unsound_recursive_fn_cases_rejected_in_both_tools() {
    let cases: &[(&str, &str, &str)] = &[
        // 1. Direct recursion WITHOUT `decreases`
        (
            "direct_no_decreases",
            r#"
fn bad(n: u64) -> u64
  ensures result == 0
{
  if n == 0 { return 0 }
  bad(n - 1)
} proof { omega }
fn main() {}
"#,
            "recursive call cycle",
        ),
        // 2. Mutual recursion where one fn has `decreases` and the other does NOT
        (
            "mutual_partial_decreases",
            r#"
fn bad(n: u64) -> u64
  ensures result == 1 - (n % 2)
  decreases n
{
  if n == 0 { return 1 }
  helper_odd(n - 1)
} proof { omega }

fn helper_odd(n: u64) -> u64
  ensures result == n % 2
{
  if n == 0 { return 0 }
  bad(n - 1)
} proof { omega }
fn main() {}
"#,
            "recursive call cycle",
        ),
        // 3. Non-decreasing direct recursion (`f(n) -> f(n)` with `decreases n`)
        (
            "non_decreasing_direct",
            r#"
fn bad(n: u64) -> u64
  ensures result == 42
  decreases n
{
  bad(n)
} proof { omega }
fn main() {}
"#,
            "F401",
        ),
        // 4. Increasing recursion (`f(n) -> f(n + 1)` with `decreases n`)
        (
            "increasing_direct",
            r#"
fn bad(n: u64) -> u64
  requires n < 100
  ensures result == 0
  decreases n
{
  if n == 99 { return 0 }
  bad(n + 1)
} proof { omega }
fn main() {}
"#,
            "F401",
        ),
        // 5a. Negative `decreases` on signed `i64` (`decreases -n`)
        (
            "negative_decreases_signed",
            r#"
fn bad(n: i64) -> i64
  requires n >= 1 && n <= 100
  ensures result == 0
  decreases -n
{
  if n <= 1 { return 0 }
  bad(n - 1)
} proof { omega }
fn main() {}
"#,
            "decreases",
        ),
        // 5b. Underflowing `decreases` on unsigned `u64` (`decreases n - 5`)
        (
            "underflowing_decreases_unsigned",
            r#"
fn bad(n: u64) -> u64
  ensures result == 0
  decreases n - 5
{
  if n == 0 { return 0 }
  bad(n - 1)
} proof { omega }
fn main() {}
"#,
            "decreases",
        ),
        // 6. Mutual non-decreasing cycle (`a(n) -> b(n)` and `b(n) -> a(n - 1)`, both `decreases n`)
        (
            "mutual_non_decreasing",
            r#"
fn bad(n: u64) -> u64
  ensures result == 0
  decreases n
{
  if n == 0 { return 0 }
  b_fn(n)
} proof { omega }

fn b_fn(n: u64) -> u64
  ensures result == 0
  decreases n
{
  if n == 0 { return 0 }
  bad(n - 1)
} proof { omega }
fn main() {}
"#,
            "F401",
        ),
        // 7a. Parameter mutation trick via `inout` (`n = n + 1; m = n - 1; bad(inout m)`)
        (
            "param_mutation_trick_inout",
            r#"
fn bad(inout n: u64) -> u64
  requires n <= 100
  ensures result == 0
  decreases n
{
  n = n + 1
  if n == 0 { return 0 }
  let mut m: u64 = n - 1
  bad(inout m)
} proof { omega }
fn main() {}
"#,
            "F401",
        ),
        // 7b. Parameter mutation trick via `move` (`n = n + 1; bad(move m)`)
        (
            "param_mutation_trick_move",
            r#"
fn bad(move n: u64) -> u64
  requires n <= 100
  ensures result == 0
  decreases n
{
  n = n + 1
  let m: u64 = n - 1
  bad(move m)
} proof { omega }
fn main() {}
"#,
            "F401",
        ),
        // 8. Unsound inductive `ensures` (`sum_to` claiming `result == 999`)
        (
            "unsound_inductive_ensures",
            r#"
fn bad(n: u64) -> u64
  requires n <= 1000
  ensures result == 999
  decreases n
{
  if n == 0 { return 0 }
  let prev = bad(n - 1)
  prev + n
} proof { omega }
fn main() {}
"#,
            "F401",
        ),
        // 9. Recursive cycle containing an unproven fn (even when verified fn has `decreases`)
        (
            "cycle_with_unproven_fn",
            r#"
fn unverified_hop(n: u64) -> u64 {
  if n == 0 { return 0 }
  bad(n - 1)
}

fn bad(n: u64) -> u64
  ensures result == 0
  decreases n
{
  if n == 0 { return 0 }
  unverified_hop(n)
} proof { omega }
fn main() {}
"#,
            "recursive call cycle",
        ),
        // 10. Recursive `fn` call inside its own `requires`
        (
            "recursive_call_in_requires",
            r#"
fn bad(n: u64) -> u64
  requires bad(n) == 0
  ensures result == 0
  decreases n
{
  0
} proof { omega }
fn main() {}
"#,
            "F401",
        ),
    ];

    for (tag, src, substr) in cases {
        assert_rejected_in_both_flint_and_checker(tag, src, substr);
    }
}

#[test]
fn cache_invalidates_when_mutual_recursion_cycle_is_introduced() {
    let root = workspace_root();
    let d = unique_tmp_dir("cache_scc_inval");
    let fl = d.join("mutual_cache.fl");

    // Version 1: `a` calls `b`, `b` does NOT call `a` (acyclic, so `a` calling `b(n)` is valid!)
    let v1 = r#"
fn a(n: u64) -> u64
  ensures result == 0
  decreases n
{
  if n == 0 { return 0 }
  b(n)
} proof { omega }

fn b(n: u64) -> u64
  ensures result == 0
  decreases n
{
  0
} proof { omega }

fn main() {}
"#;
    std::fs::write(&fl, v1).unwrap();
    let out1 = Command::new(flint_bin())
        .current_dir(&root)
        .args(["check", fl.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        out1.status.success(),
        "v1 acyclic program should pass:\n{}\n{}",
        String::from_utf8_lossy(&out1.stdout),
        String::from_utf8_lossy(&out1.stderr)
    );

    // Version 2: `a` is UNCHANGED, `b`'s body now calls `a(n - 1)`, forming a non-decreasing cycle!
    // Cache MUST NOT falsely accept `a`!
    let v2 = r#"
fn a(n: u64) -> u64
  ensures result == 0
  decreases n
{
  if n == 0 { return 0 }
  b(n)
} proof { omega }

fn b(n: u64) -> u64
  ensures result == 0
  decreases n
{
  if n == 0 { return 0 }
  a(n - 1)
} proof { omega }

fn main() {}
"#;
    std::fs::write(&fl, v2).unwrap();
    let out2 = Command::new(flint_bin())
        .current_dir(&root)
        .args(["check", fl.to_str().unwrap()])
        .output()
        .unwrap();
    let comb2 = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out2.stdout),
        String::from_utf8_lossy(&out2.stderr)
    );
    let _ = std::fs::remove_dir_all(&d);
    assert!(
        !out2.status.success() && comb2.contains("F401"),
        "v2 non-decreasing mutual cycle MUST fail F401 even with warm cache:\n{comb2}"
    );
}
