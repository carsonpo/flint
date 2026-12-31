#![forbid(unsafe_code)]
//! End-to-end positive and negative soundness tests for `spec fn`:
//! - `bool`-returning `spec fn` in `requires`, `ensures`, `invariant`, `assert`, `theorem`, `lemma`, and other `spec fn`s
//! - `spec fn` with `requires` (used inside its own body AND enforced at every call site)
//! - Recursive & mutually recursive `spec fn` with checked `decreases` (and optional inductive `ensures`)
//! - Slice sum written as one recursive `spec fn` (`total` / `slice_sum`), prefix-sum loop proved against it
//! - Strict rejection (`F401`) in BOTH `flint` AND independently in `flint-check-proof --source --strict-termination`
//!   for ill-founded recursion, missing/non-decreasing/negative `decreases`, mutual cycles, contradictory `requires`,
//!   unproved callee `requires`, overflow/OOB inside `spec fn`, unsound `ensures`, and stale array mutation.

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
        "flint_item5_{tag}_{}_{}",
        std::process::id(),
        id
    ));
    let _ = std::fs::create_dir_all(&d);
    d
}

fn assert_proves_and_checks_strict(tag: &str, src: &str) {
    let root = workspace_root();
    let d = unique_tmp_dir(tag);
    let fl = d.join(format!("{tag}.fl"));
    let tr = d.join(format!("{tag}_trace.json"));
    std::fs::write(&fl, src).expect("write source");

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
        "[{tag}] flint explain --proof failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("0 sorry, 0 Unsafe, 0 @trusted"),
        "[{tag}] expected 0 sorry/Unsafe/@trusted:\n{stdout}"
    );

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
    let _ = std::fs::remove_dir_all(&d);
    assert!(
        chk.status.success(),
        "[{tag}] flint-check-proof --source --strict-termination failed:\nstdout:\n{chk_out}\nstderr:\n{chk_err}"
    );
    assert!(
        chk_out.starts_with("OK (source-bound): verified "),
        "[{tag}] expected strict source-bound OK:\n{chk_out}"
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
    //    even against a forged stub trace!
    std::fs::write(
        &stub_tr,
        r#"{
  "format": "flint-proof-trace-v1",
  "source": "bad.fl",
  "vcs": [{
    "kind": "fn",
    "item": "claim",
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
        "[{tag}] UNSOUND: flint-check-proof accepted invalid source with forged trace!\n{chk_comb}"
    );
}

#[test]
fn positive_bool_spec_fn_predicates_and_composition() {
    let src = r#"
spec fn is_ok(n: u64) -> bool { n < 100 }
spec fn in_band(n: u64) -> bool { is_ok(n) && n >= 10 }
spec fn all_small(b: Slice<u64>, n: usize) -> bool
  requires n <= b.len
{
  forall i in 0..n: is_ok(b[i])
}

theorem ok_implies_le_99(n: u64)
  requires is_ok(n)
  ensures n <= 99
{ omega }

theorem band_step(n: u64)
  requires in_band(n)
  ensures is_ok(n) && n >= 10 && n <= 99
{ omega }

fn clamp_ok(x: u64) -> u64
  ensures is_ok(result)
{
  if x < 100 { x } else { 99 }
} proof { omega }

fn check_slice_ok(b: Slice<u64>, n: usize) -> u64
  requires n <= b.len && all_small(b, n)
  ensures result == 1
{
  let mut i: usize = 0
  while i < n
    invariant i <= n && n <= b.len && all_small(b, i)
    decreases n - i
  {
    assert is_ok(b[i])
    i = i + 1
  }
  assert all_small(b, n)
  1
} proof { omega }

fn main() {}
"#;
    assert_proves_and_checks_strict("bool_spec_fn", src);
}

#[test]
fn positive_spec_fn_with_requires_used_in_body_and_callers() {
    let src = r#"
spec fn twice(n: u64) -> u64
  requires n < 100
{
  n + n
}

spec fn safe_last(b: Slice<u64>, n: usize) -> u64
  requires n > 0 && n <= b.len
{
  b[n - 1]
}

spec fn twice_plus_one(n: u64) -> u64
  requires n < 100
{
  twice(n) + 1
}

theorem twice_bound(n: u64)
  requires n < 100
  ensures twice(n) < 200 && twice_plus_one(n) <= 199
{ omega }

fn compute_twice(n: u64) -> u64
  requires n < 100
  ensures result == twice(n)
{
  n + n
} proof { omega }

fn get_last(b: Slice<u64>, n: usize) -> u64
  requires n > 0 && n <= b.len
  ensures result == safe_last(b, n)
{
  b[n - 1]
} proof { omega }

fn main() {}
"#;
    assert_proves_and_checks_strict("requires_spec_fn", src);
}

#[test]
fn positive_recursive_slice_sum_loop_and_induction() {
    let src = r#"
spec fn total(b: Slice<u64>, n: usize) -> u64
  requires n <= b.len && n <= 1000000
  requires forall i in 0..n: b[i] <= 1000000000000
  ensures result <= n * 1000000000000
  decreases n
{
  if n == 0 { 0 } else { total(b, n - 1) + b[n - 1] }
}

theorem total_zero(b: Slice<u64>)
  ensures total(b, 0) == 0
{ omega }

theorem total_two(b: Slice<u64>)
  requires b.len >= 2 && (forall i in 0..2: b[i] <= 1000000000000)
  ensures total(b, 2) == b[0] + b[1]
{ omega }

theorem total_matches_prefix(b: Slice<u64>, p: Slice<u64>, n: usize, k: usize)
  requires n <= b.len && n <= 1000000 && k <= n && p.len == n + 1
  requires forall i in 0..n: b[i] <= 1000000000000
  requires p[0] == 0
  requires forall i in 0..n: p[i + 1] == p[i] + b[i]
  ensures p[k] == total(b, k)
{
  induction k { omega } step {
    assert p[k + 1] == p[k] + b[k]
    omega
  }
}

fn sum_prefix(b: Slice<u64>, n: usize) -> u64
  requires n <= b.len && n <= 1000000
  requires forall i in 0..n: b[i] <= 1000000000000
  ensures result == total(b, n)
{
  let mut acc: u64 = 0
  let mut i: usize = 0
  while i < n
    invariant i <= n && n <= b.len && n <= 1000000
    invariant forall k in 0..n: b[k] <= 1000000000000
    invariant acc == total(b, i)
    decreases n - i
  {
    acc = acc + b[i]
    i = i + 1
  }
  acc
} proof { omega }

fn main() {}
"#;
    assert_proves_and_checks_strict("recursive_total", src);
}

#[test]
fn positive_recursive_bool_and_mutual_spec_fn() {
    let src = r#"
spec fn all_le(b: Slice<u64>, n: usize, lim: u64) -> bool
  requires n <= b.len
  decreases n
{
  if n == 0 { true } else { b[n - 1] <= lim && all_le(b, n - 1, lim) }
}

spec fn is_even(n: u64) -> bool
  decreases n
{
  if n == 0 { true } else { is_odd(n - 1) }
}

spec fn is_odd(n: u64) -> bool
  decreases n
{
  if n == 0 { false } else { is_even(n - 1) }
}

theorem even_four()
  ensures is_even(4) && !is_odd(4) && is_odd(3)
{ omega }

theorem all_le_two(b: Slice<u64>, lim: u64)
  requires b.len >= 2 && b[0] <= lim && b[1] <= lim
  ensures all_le(b, 2, lim)
{ omega }

fn check_all_le(b: Slice<u64>, n: usize, lim: u64) -> u64
  requires n <= b.len
  ensures (result == 1) => all_le(b, n, lim)
{
  let mut i: usize = 0
  while i < n
    invariant i <= n && n <= b.len
    invariant all_le(b, i, lim)
    decreases n - i
  {
    if b[i] > lim { return 0 }
    i = i + 1
  }
  1
} proof { omega }

fn main() {}
"#;
    assert_proves_and_checks_strict("recursive_bool_mutual", src);
}

#[test]
fn negative_rejects_all_ill_founded_and_unsound_spec_fns_in_both_tools() {
    let cases: &[(&str, &str, &str)] = &[
        (
            "rec_no_decreases",
            "spec fn f(n: u64) -> u64 { f(n) + 1 }\nfn claim(n: u64) -> u64 ensures result == 0 { 0 } proof { omega }\nfn main() {}\n",
            "decreases",
        ),
        (
            "rec_non_decreasing_self",
            "spec fn f(n: u64) -> u64 decreases n { f(n) + 1 }\nfn claim(n: u64) -> u64 ensures result == 0 { 0 } proof { omega }\nfn main() {}\n",
            "termination",
        ),
        (
            "rec_increasing_call",
            "spec fn f(n: u64) -> u64 requires n < 100 decreases n { if n == 0 { 0 } else { f(n + 1) } }\nfn claim() -> u64 ensures result == 0 { 0 } proof { omega }\nfn main() {}\n",
            "termination",
        ),
        (
            "rec_negative_decreases",
            "spec fn f(n: i64) -> i64 requires n >= 1 decreases -n { if n <= 0 { 0 } else { f(n - 1) } }\nfn claim() -> u64 ensures result == 0 { 0 } proof { omega }\nfn main() {}\n",
            "termination",
        ),
        (
            "rec_underflowing_decreases",
            "spec fn f(n: usize) -> usize decreases n - 5 { if n == 0 { 0 } else { f(n - 1) } }\nfn claim() -> u64 ensures result == 0 { 0 } proof { omega }\nfn main() {}\n",
            "termination",
        ),
        (
            "mutual_no_decreases",
            "spec fn a(n: u64) -> u64 { if n == 0 { 0 } else { b(n - 1) } }\nspec fn b(n: u64) -> u64 { if n == 0 { 0 } else { a(n - 1) } }\nfn claim() -> u64 ensures result == 0 { 0 } proof { omega }\nfn main() {}\n",
            "decreases",
        ),
        (
            "mutual_non_decreasing",
            "spec fn a(n: u64) -> u64 decreases n { if n == 0 { 0 } else { b(n) } }\nspec fn b(n: u64) -> u64 decreases n { if n == 0 { 0 } else { a(n - 1) } }\nfn claim() -> u64 ensures result == 0 { 0 } proof { omega }\nfn main() {}\n",
            "termination",
        ),
        (
            "circular_requires",
            "spec fn evil(n: u64) -> u64 requires evil(n) == 0 decreases n { 0 }\nfn claim() -> u64 ensures result == 0 { 0 } proof { omega }\nfn main() {}\n",
            "recursively",
        ),
        (
            "contradictory_spec_requires",
            "spec fn vac(n: u64) -> u64 requires n < 5 && n > 10 { n + n }\nfn claim() -> u64 ensures result == 0 { 0 } proof { omega }\nfn main() {}\n",
            "contradictory",
        ),
        (
            "overflow_inside_spec_without_bounds",
            "spec fn bad_twice(n: u64) -> u64 { n + n }\nfn claim() -> u64 ensures result == 0 { 0 } proof { omega }\nfn main() {}\n",
            "safety",
        ),
        (
            "oob_inside_spec_without_bounds",
            "spec fn bad_idx(b: Slice<u64>, n: usize) -> u64 { b[n] }\nfn claim() -> u64 ensures result == 0 { 0 } proof { omega }\nfn main() {}\n",
            "safety",
        ),
        (
            "unsound_ensures_on_rec_spec",
            "spec fn bad_sum(b: Slice<u64>, n: usize) -> u64 requires n <= b.len && n <= 100 && (forall i in 0..n: b[i] <= 100) ensures result == 0 decreases n { if n == 0 { 0 } else { bad_sum(b, n - 1) + b[n - 1] } }\nfn claim() -> u64 ensures result == 0 { 0 } proof { omega }\nfn main() {}\n",
            "safety",
        ),
        (
            "caller_unproved_spec_requires_in_ensures",
            "spec fn twice(n: u64) -> u64 requires n < 100 { n + n }\nfn claim(n: u64) -> u64 requires n < 200 ensures result == twice(n) { n + n } proof { omega }\nfn main() {}\n",
            "",
        ),
        (
            "caller_unproved_spec_requires_in_requires",
            "spec fn twice(n: u64) -> u64 requires n < 100 { n + n }\nfn claim(n: u64) -> u64 requires twice(n) < 200 ensures result == n { n } proof { omega }\nfn main() {}\n",
            "precondition",
        ),
        (
            "theorem_unproved_spec_requires",
            "spec fn twice(n: u64) -> u64 requires n < 100 { n + n }\ntheorem bad_t(n: u64) requires n < 200 ensures twice(n) == n + n { omega }\nfn main() {}\n",
            "precondition",
        ),
        (
            "false_ensures_using_bool_spec",
            "spec fn is_ok(n: u64) -> bool { n < 100 }\nfn claim(n: u64) -> u64 requires n <= 100 ensures is_ok(result) { n } proof { omega }\nfn main() {}\n",
            "",
        ),
        (
            "false_ensures_using_rec_spec",
            "spec fn total(b: Slice<u64>, n: usize) -> u64 requires n <= b.len && n <= 1000 && (forall i in 0..n: b[i] <= 1000) ensures result <= n * 1000 decreases n { if n == 0 { 0 } else { total(b, n - 1) + b[n - 1] } }\nfn claim(b: Slice<u64>, n: usize) -> u64 requires n <= b.len && n <= 1000 && (forall i in 0..n: b[i] <= 1000) ensures result == total(b, n) + 1 { let mut acc: u64 = 0; let mut i: usize = 0; while i < n invariant i <= n && n <= b.len && n <= 1000 && (forall k in 0..n: b[k] <= 1000) && acc == total(b, i) decreases n - i { acc = acc + b[i]; i = i + 1 } acc } proof { omega }\nfn main() {}\n",
            "",
        ),
        (
            "stale_rec_spec_after_array_mutation",
            "spec fn total(b: Slice<u64>, n: usize) -> u64 requires n <= b.len && n <= 1000 && (forall i in 0..n: b[i] <= 1000) ensures result <= n * 1000 decreases n { if n == 0 { 0 } else { total(b, n - 1) + b[n - 1] } }\nfn claim(inout b: Buf<u64>) requires b.len == 2 && b[0] <= 100 && b[1] <= 100 ensures total(b, 2) == total(old(b), 2) { b[0] = 500 } proof { omega }\nfn main() {}\n",
            "",
        ),
    ];

    for &(tag, src, expected) in cases {
        assert_rejected_in_both_flint_and_checker(tag, src, expected);
    }
}

#[test]
fn positive_recursive_spec_fn_with_slice_len_and_all_term_variants() {
    let src = r#"
spec fn count_byte_spec(xs: Slice<u8>, needle: u8) -> usize {
  let mut acc: usize = 0
  for i in 0..xs.len {
    if xs[i] == needle {
      acc = acc + 1
    }
  }
  acc
}

spec fn slice_prod(xs: Slice<u64>, lo: usize, hi: usize) -> u64 {
  let mut acc: u64 = 1
  for i in lo..hi {
    if i < xs.len {
      acc = acc * xs[i]
    }
  }
  acc
}

spec fn total(xs: Slice<u64>, n: usize) -> u64
  requires n <= xs.len && n <= 1000
  requires forall i in 0..n: xs[i] <= 1000
  ensures result <= n * 1000
  decreases n
{
  if n == 0 { 0 } else { total(xs, n - 1) + xs[n - 1] }
}

spec fn total_u64(xs: Slice<u64>, n: u64) -> u64
  requires n <= xs.len && n <= 1000
  requires forall i in 0..n: xs[i] <= 1000
  ensures result <= n * 1000
  decreases n
{
  if n == 0 { 0 } else { total_u64(xs, n - 1) + xs[n - 1] }
}

spec fn id_rec(n: usize) -> usize
  requires n <= 1000
  ensures result == n
  decreases n
{
  if n == 0 { 0 } else { id_rec(n - 1) + 1 }
}

fn sum(xs: Slice<u64>) -> u64
  requires forall i in 0..xs.len: xs[i] <= 1000
  requires xs.len <= 1000
  ensures result == total(xs, xs.len)
{
  let mut acc: u64 = 0
  let mut i: usize = 0
  while i < xs.len
    invariant i <= xs.len
    invariant acc == total(xs, i)
    invariant acc <= i * 1000
    decreases xs.len - i
  {
    acc = acc + xs[i]
    i = i + 1
  }
  acc
} proof {
  omega
}

fn sum_u64(xs: Slice<u64>) -> u64
  requires forall i in 0..xs.len: xs[i] <= 1000
  requires xs.len <= 1000
  ensures result == total_u64(xs, xs.len as u64)
{
  let mut acc: u64 = 0
  let mut i: u64 = 0
  while i < (xs.len as u64)
    invariant i <= xs.len
    invariant acc == total_u64(xs, i)
    invariant acc <= i * 1000
    decreases (xs.len as u64) - i
  {
    acc = acc + xs[i as usize]
    i = i + 1
  }
  acc
} proof {
  omega
}

fn sum_with_req_and_inv_len(xs: Slice<u64>, expected: u64) -> u64
  requires forall i in 0..xs.len: xs[i] <= 1000
  requires xs.len <= 1000
  requires expected == total(xs, xs.len)
  ensures result == expected && result == total(xs, xs.len)
{
  let mut acc: u64 = 0
  let mut i: usize = 0
  while i < xs.len
    invariant i <= xs.len
    invariant acc == total(xs, i)
    invariant expected == total(xs, xs.len)
    invariant acc <= i * 1000
    decreases xs.len - i
  {
    acc = acc + xs[i]
    i = i + 1
  }
  acc
} proof {
  omega
}

theorem total_step_len(xs: Slice<u64>)
  requires xs.len >= 1 && xs.len <= 1000
  requires forall i in 0..xs.len: xs[i] <= 1000
  ensures total(xs, xs.len) == total(xs, xs.len - 1) + xs[xs.len - 1]
{
  omega
}

theorem all_term_variants_rec_spec_order(xs: Slice<u8>, ys: Slice<u64>, k: usize, b: bool)
  requires xs.len >= 1 && xs.len <= 10 && ys.len >= 1 && ys.len <= 10 && k <= 10
  requires slice_prod(ys, 0, 1) <= 100
  ensures id_rec(0) == 0
    && id_rec(k) == k
    && id_rec(k + 1) == k + 1
    && id_rec(xs[0] as usize) == (xs[0] as usize)
    && id_rec(xs.len) == xs.len
    && id_rec(if b { 1 } else { 2 }) == (if b { 1 } else { 2 })
    && id_rec(count_byte_spec(xs, 0)) == count_byte_spec(xs, 0)
    && id_rec(slice_prod(ys, 0, 1) as usize) == (slice_prod(ys, 0, 1) as usize)
    && id_rec(id_rec(0)) == 0
{
  omega
}

fn main() {}
"#;
    assert_proves_and_checks_strict("rec_spec_slice_len_and_term_order", src);
}

#[test]
fn negative_recursive_spec_fn_with_slice_len_rejected() {
    let good_src = r#"
spec fn total(xs: Slice<u64>, n: usize) -> u64
  requires n <= xs.len && n <= 1000
  requires forall i in 0..n: xs[i] <= 1000
  ensures result <= n * 1000
  decreases n
{
  if n == 0 { 0 } else { total(xs, n - 1) + xs[n - 1] }
}

fn sum(xs: Slice<u64>) -> u64
  requires forall i in 0..xs.len: xs[i] <= 1000
  requires xs.len <= 1000
  ensures result == total(xs, xs.len)
{
  let mut acc: u64 = 0
  let mut i: usize = 0
  while i < xs.len
    invariant i <= xs.len
    invariant acc == total(xs, i)
    invariant acc <= i * 1000
    decreases xs.len - i
  {
    acc = acc + xs[i]
    i = i + 1
  }
  acc
} proof {
  omega
}

fn main() {}
"#;
    let bad_src = good_src.replace(
        "ensures result == total(xs, xs.len)",
        "ensures result == total(xs, xs.len) + 1",
    );

    // 1. False postcondition fails with F401 in `flint` AND fails in standalone
    //    `flint-check-proof --source --strict-termination` against a forged stub trace.
    assert_rejected_in_both_flint_and_checker("false_ensures_total_xs_len", &bad_src, "");

    // 2. Even a genuine, cryptographically valid proof trace emitted for `good_src`
    //    MUST be rejected by `flint-check-proof --source --strict-termination` when paired
    //    with `bad_src`.
    let root = workspace_root();
    let d = unique_tmp_dir("mismatched_trace_total_xs_len");
    let good_fl = d.join("good.fl");
    let bad_fl = d.join("bad.fl");
    let good_tr = d.join("good_trace.json");
    std::fs::write(&good_fl, good_src).expect("write good source");
    std::fs::write(&bad_fl, &bad_src).expect("write bad source");

    let out = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "explain",
            "--proof",
            "--strict-termination",
            "--emit-proof-trace",
            good_tr.to_str().unwrap(),
            good_fl.to_str().unwrap(),
        ])
        .output()
        .expect("spawn flint explain on good_src");
    assert!(
        out.status.success(),
        "good_src should prove:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );

    let chk = Command::new(check_proof_bin())
        .args([
            "--source",
            bad_fl.to_str().unwrap(),
            "--strict-termination",
            good_tr.to_str().unwrap(),
        ])
        .output()
        .expect("spawn flint-check-proof on mismatched trace");
    let chk_comb = format!(
        "{}\n{}",
        String::from_utf8_lossy(&chk.stdout),
        String::from_utf8_lossy(&chk.stderr)
    );
    let _ = std::fs::remove_dir_all(&d);
    assert!(
        !chk.status.success(),
        "UNSOUND: flint-check-proof accepted good trace for false postcondition!\n{chk_comb}"
    );
    assert!(
        chk_comb.contains("source-binding FAIL"),
        "expected source-binding FAIL, got:\n{chk_comb}"
    );
}
