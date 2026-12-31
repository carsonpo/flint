#![forbid(unsafe_code)]
//! Regression tests: nested `while` loops (2+ levels deep, inside `if` branches,
//! and sequential inner loops) with full soundness framing across scalar assignments,
//! `inout` scalar calls, struct field writes, `inout` struct calls, `Buf` index writes,
//! and `inout Buf` calls.
//!
//! Every positive program must:
//!   1. prove cleanly via `flint explain --proof --emit-proof-trace`
//!   2. pass strict `flint-check-proof --source` (1-to-1 VC matching, zero new trusted rules)
//!   3. compile and execute natively with exact expected output
//!
//! Every negative / false program must:
//!   1. fail with diagnostic `F401` in `flint check --no-cache`
//!   2. be rejected by standalone `flint-check-proof --source` on a forged trace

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
    let d = std::env::temp_dir().join(format!("flint_item3_{tag}_{}_{id}", std::process::id()));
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
        .args(["--source", fl.to_str().unwrap(), tr.to_str().unwrap()])
        .output()
        .unwrap();
    let chk_out = String::from_utf8_lossy(&chk.stdout);
    let chk_err = String::from_utf8_lossy(&chk.stderr);
    assert!(
        chk.status.success() && chk_out.starts_with("OK (source-bound):"),
        "expected strict flint-check-proof --source to accept `{name}`:\nstdout:\n{chk_out}\nstderr:\n{chk_err}"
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

#[test]
fn item3_positive_nested_while_prove_strict_check_and_run_natively() {
    let d = tmp_dir("pos");
    let src = r#"
struct Pair { a: u64, b: u64 }

// 1. Exact roadmap example
fn f(n: usize, m: usize) -> usize
  ensures result == n
{
  let mut i: usize = 0
  while i < n
    invariant i <= n
    decreases n - i
  {
    let mut j: usize = 0
    while j < m
      invariant j <= m
      invariant i < n
      decreases m - j
    { j = j + 1 }
    i = i + 1
  }
  i
} proof { omega }

// 2. Preserves unmodified outer local, unmodified struct field, and `if`-narrowed facts across inner loops
fn preserve_outer_facts(x: u64, flag: bool, n: usize, m: usize) -> u64
  requires x < 100
  ensures result >= 11
{
  let k: u64 = x + 1
  let mut p: Pair = Pair { a: 1, b: 11 }
  let mut out: u64 = 11
  if x >= 10 {
    let mut i: usize = 0
    while i < n
      invariant i <= n
      decreases n - i
    {
      if flag {
        let mut j: usize = 0
        while j < m
          invariant j <= m
          decreases m - j
        {
          p.a = 9
          j = j + 1
        }
      }
      i = i + 1
    }
    // `k == x + 1 >= 11` and unmodified `p.b == 11` must both remain known!
    if k >= p.b {
      out = k
    } else {
      out = p.b
    }
  }
  out
} proof { omega }

// 3. 2-level nested loop writing a 2D/flat Buf<u64> with full `forall` postcondition
fn fill_2d(inout b: Buf<u64>, rows: usize, cols: usize)
  requires rows <= 64 && cols <= 64
  requires b.len == rows * cols
  ensures b.len == old(b).len
  ensures forall k in 0..(rows * cols): b[k] == 7
{
  let mut i: usize = 0
  while i < rows
    invariant i <= rows
    invariant b.len == rows * cols
    invariant forall k in 0..(i * cols): b[k] == 7
    decreases rows - i
  {
    let mut j: usize = 0
    while j < cols
      invariant j <= cols
      invariant b.len == rows * cols
      invariant forall k in 0..(i * cols + j): b[k] == 7
      decreases cols - j
    {
      b[i * cols + j] = 7
      j = j + 1
    }
    i = i + 1
  }
} proof { omega }

// 4. 3-level nested `while` loop
fn triple_nested(a: usize, b: usize, c: usize) -> usize
  requires a <= 10 && b <= 10 && c <= 10
  ensures result == a * (b * c)
{
  let bc: usize = b * c
  let mut total: usize = 0
  let mut i: usize = 0
  while i < a
    invariant i <= a
    invariant total == i * bc
    invariant total <= i * 100
    decreases a - i
  {
    let mut j: usize = 0
    while j < b
      invariant j <= b
      invariant total == i * bc + j * c
      invariant total <= i * 100 + j * 10
      decreases b - j
    {
      let mut k: usize = 0
      while k < c
        invariant k <= c
        invariant total == i * bc + j * c + k
        invariant total <= i * 100 + j * 10 + k
        decreases c - k
      {
        total = total + 1
        k = k + 1
      }
      j = j + 1
    }
    i = i + 1
  }
  total
} proof { omega }

// 5. Two sequential inner `while` loops inside an outer `while` loop
fn seq_inner_loops(n: usize, m1: usize, m2: usize) -> usize
  requires n <= 20 && m1 <= 20 && m2 <= 20
  ensures result == n * (m1 + m2)
{
  let step: usize = m1 + m2
  let mut acc: usize = 0
  let mut i: usize = 0
  while i < n
    invariant i <= n
    invariant acc == i * step
    invariant acc <= i * 40
    decreases n - i
  {
    let mut j: usize = 0
    while j < m1
      invariant j <= m1
      invariant acc == i * step + j
      invariant acc <= i * 40 + j
      decreases m1 - j
    {
      acc = acc + 1
      j = j + 1
    }
    let mut k: usize = 0
    while k < m2
      invariant k <= m2
      invariant acc == i * step + m1 + k
      invariant acc <= i * 40 + m1 + k
      decreases m2 - k
    {
      acc = acc + 1
      k = k + 1
    }
    i = i + 1
  }
  acc
} proof { omega }

fn main() with { Fs, Alloc } {
  let r1 = f(5, 3)
  let r2a = preserve_outer_facts(20, true, 3, 2)
  let r2b = preserve_outer_facts(4, false, 3, 2)
  let mut buf = Buf<u64>::new()
  let mut idx: usize = 0
  while idx < 12 {
    buf.push(0)
    idx = idx + 1
  }
  fill_2d(inout buf, 3, 4)
  let mut r3: u64 = 0
  if buf.len == 12 {
    r3 = buf[0] + buf[5] + buf[11]
  }
  buf.free()
  let r4 = triple_nested(2, 3, 4)
  let r5 = seq_inner_loops(4, 3, 5)
  Fs.print_u64(r1 as u64)
  Fs.print_u64(r2a)
  Fs.print_u64(r2b)
  Fs.print_u64(r3)
  Fs.print_u64(r4 as u64)
  Fs.print_u64(r5 as u64)
}
"#;

    let fl = assert_proves_and_strict_checks(&d, "item3_pos", src);
    let stdout = build_and_run_native(&d, "item3_pos", &fl);
    let lines: Vec<&str> = stdout.lines().map(str::trim).collect();
    assert_eq!(
        lines,
        vec!["5", "21", "11", "21", "24", "32"],
        "unexpected native output:\n{stdout}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn item3_negative_nested_while_rejected_by_flint_f401_and_standalone_checker() {
    let d = tmp_dir("neg");

    // Forged trace claiming every verified fn has trivial `goal: true`.
    let make_forged_trace = |item: &str| -> String {
        format!(
            r#"{{
  "format": "flint-proof-trace-v1",
  "source": "bad.fl",
  "vcs": [{{
    "kind": "fn",
    "item": "{item}",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {{}},
    "hyps": [],
    "goal": {{"k": "T"}},
    "proof": {{"k": "true"}}
  }}]
}}"#
        )
    };

    let cases: &[(&str, &str, &str)] = &[
        (
            "inner_modifies_scalar_assumes_old",
            "bad",
            r#"
fn bad(n: usize, m: usize) -> u64
  ensures result == 5
{
  let mut x: u64 = 5
  let mut i: usize = 0
  while i < n
    invariant i <= n
    decreases n - i
  {
    let mut j: usize = 0
    while j < m
      invariant j <= m
      decreases m - j
    {
      if x < 1000 { x = x + 1 }
      j = j + 1
    }
    i = i + 1
  }
  x
} proof { omega }
"#,
        ),
        (
            "inner_inout_scalar_call_assumes_old",
            "bad",
            r#"
fn bump(inout x: u64)
  ensures x >= 0
{
  if x < 1000 { x = x + 1 }
} proof { omega }

fn bad(n: usize, m: usize) -> u64
  ensures result == 5
{
  let mut x: u64 = 5
  let mut i: usize = 0
  while i < n
    invariant i <= n
    decreases n - i
  {
    let mut j: usize = 0
    while j < m
      invariant j <= m
      decreases m - j
    {
      bump(inout x)
      j = j + 1
    }
    i = i + 1
  }
  x
} proof { omega }
"#,
        ),
        (
            "inner_struct_field_write_assumes_old",
            "bad",
            r#"
struct Pair { a: u64, b: u64 }

fn bad(n: usize, m: usize) -> u64
  ensures result == 1
{
  let mut p: Pair = Pair { a: 1, b: 2 }
  let mut i: usize = 0
  while i < n
    invariant i <= n
    decreases n - i
  {
    let mut j: usize = 0
    while j < m
      invariant j <= m
      decreases m - j
    {
      p.a = 9
      j = j + 1
    }
    i = i + 1
  }
  p.a
} proof { omega }
"#,
        ),
        (
            "inner_inout_struct_call_assumes_old",
            "bad",
            r#"
struct Pair { a: u64, b: u64 }

fn touch_pair(inout p: Pair)
  ensures p.a == 9
{
  p.a = 9
} proof { omega }

fn bad(n: usize, m: usize) -> u64
  ensures result == 1
{
  let mut p: Pair = Pair { a: 1, b: 2 }
  let mut i: usize = 0
  while i < n
    invariant i <= n
    decreases n - i
  {
    let mut j: usize = 0
    while j < m
      invariant j <= m
      decreases m - j
    {
      touch_pair(inout p)
      j = j + 1
    }
    i = i + 1
  }
  p.a
} proof { omega }
"#,
        ),
        (
            "inner_buf_index_write_assumes_old_elem",
            "bad",
            r#"
fn bad(inout b: Buf<u64>, n: usize, m: usize)
  requires b.len == 4 && m <= 4 && b[0] == 1
  ensures b[0] == 1
{
  let mut i: usize = 0
  while i < n
    invariant i <= n
    invariant b.len == 4
    decreases n - i
  {
    let mut j: usize = 0
    while j < m
      invariant j <= m
      invariant b.len == 4
      decreases m - j
    {
      b[j] = 9
      j = j + 1
    }
    i = i + 1
  }
} proof { omega }
"#,
        ),
        (
            "inner_inout_buf_call_assumes_old_elem",
            "bad",
            r#"
fn mutate_buf(inout b: Buf<u64>)
  ensures b.len >= 0
{
  if b.len > 0 { b[0] = 9 }
} proof { omega }

fn bad(inout b: Buf<u64>, n: usize, m: usize)
  requires b.len == 4 && b[0] == 1
  ensures b.len >= 1 => b[0] == 1
{
  let mut i: usize = 0
  while i < n
    invariant i <= n
    decreases n - i
  {
    let mut j: usize = 0
    while j < m
      invariant j <= m
      decreases m - j
    {
      mutate_buf(inout b)
      j = j + 1
    }
    i = i + 1
  }
} proof { omega }
"#,
        ),
        (
            "inner_inout_buf_call_assumes_old_len",
            "bad",
            r#"
fn mutate_buf(inout b: Buf<u64>)
  ensures b.len >= 0
{
  if b.len > 0 { b[0] = 9 }
} proof { omega }

fn bad(inout b: Buf<u64>, n: usize, m: usize)
  requires b.len == 4
  ensures b.len == 4
{
  let mut i: usize = 0
  while i < n
    invariant i <= n
    decreases n - i
  {
    let mut j: usize = 0
    while j < m
      invariant j <= m
      decreases m - j
    {
      mutate_buf(inout b)
      j = j + 1
    }
    i = i + 1
  }
} proof { omega }
"#,
        ),
        (
            "inner_modifies_outer_counter_breaks_termination",
            "bad",
            r#"
fn bad(n: usize, m: usize) -> usize
  ensures result == n
{
  let mut i: usize = 0
  while i < n
    invariant i <= n
    decreases n - i
  {
    let mut j: usize = 0
    while j < m
      invariant j <= m
      invariant i <= n
      decreases m - j
    {
      i = 0
      j = j + 1
    }
    if i < n { i = i + 1 }
  }
  i
} proof { omega }
"#,
        ),
        (
            "inner_missing_decreases",
            "bad",
            r#"
fn bad(n: usize, m: usize) -> usize
  ensures result == n
{
  let mut i: usize = 0
  while i < n
    invariant i <= n
    decreases n - i
  {
    let mut j: usize = 0
    while j < m
      invariant j <= m
    { j = j + 1 }
    i = i + 1
  }
  i
} proof { omega }
"#,
        ),
        (
            "inner_non_decreasing_metric",
            "bad",
            r#"
fn bad(n: usize, m: usize) -> usize
  ensures result == n
{
  let mut i: usize = 0
  while i < n
    invariant i <= n
    decreases n - i
  {
    let mut j: usize = 0
    while j < m
      invariant j <= m
      decreases j
    { j = j + 1 }
    i = i + 1
  }
  i
} proof { omega }
"#,
        ),
        (
            "inner_guard_overflow",
            "bad",
            r#"
fn bad(n: usize, m: usize) -> usize
  ensures result == n
{
  let mut i: usize = 0
  while i < n
    invariant i <= n
    decreases n - i
  {
    let mut j: usize = 0
    while j + 1 <= m
      invariant j <= m
      decreases m - j
    { j = j + 1 }
    i = i + 1
  }
  i
} proof { omega }
"#,
        ),
    ];

    for (tag, item, src) in cases {
        let fl = d.join(format!("{tag}.fl"));
        std::fs::write(&fl, src).unwrap();

        // 1. Must fail in `flint check --no-cache` with F401
        let chk = run_flint(&["check", "--no-cache", fl.to_str().unwrap()]);
        let comb = format!(
            "{}{}",
            String::from_utf8_lossy(&chk.stdout),
            String::from_utf8_lossy(&chk.stderr)
        );
        assert!(
            !chk.status.success() && comb.contains("F401"),
            "[{tag}] expected F401 rejection from `flint check --no-cache`, got:\n{comb}"
        );

        // 2. Must also be rejected by standalone `flint-check-proof --source` on a forged trace
        let tr = d.join(format!("{tag}.forged.json"));
        std::fs::write(&tr, make_forged_trace(item)).unwrap();
        let cp = Command::new(checker_bin())
            .args(["--source", fl.to_str().unwrap(), tr.to_str().unwrap()])
            .output()
            .unwrap();
        let cp_comb = format!(
            "{}{}",
            String::from_utf8_lossy(&cp.stdout),
            String::from_utf8_lossy(&cp.stderr)
        );
        assert!(
            !cp.status.success(),
            "[{tag}] standalone `flint-check-proof --source` unexpectedly accepted forged trace:\n{cp_comb}"
        );
    }

    let _ = std::fs::remove_dir_all(&d);
}
