#![forbid(unsafe_code)]
//! Regression tests: bounds checker respects `requires` and `invariant` inside proven
//! functions, while strictly preserving memory safety across every entry boundary:
//!   - proven positive patterns + strict `flint-check-proof --source` + native execution
//!   - false OOB statements rejected with F401 (and unproven functions still fail Tier-1 F301)
//!   - DANGER entry points with bad indices MUST trap/raise and never read OOB memory:
//!     1. unproven caller (normal bad index + u64::MAX arithmetic wrap on `requires i + 2 <= b.len`)
//!     2. C `@export` cdylib
//!     3. Python `--emit py`
//!     4. JS/WASM32 `--target wasm32 --emit js`
//!     5. `extern "C" fn` function pointer callback + `spawn` thread + non-executable `requires` rejections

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
    let d = std::env::temp_dir().join(format!("flint_item1_{tag}_{}_{id}", std::process::id()));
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
    assert!(
        chk.status.success(),
        "expected strict flint-check-proof to accept `{name}`:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&chk.stdout),
        String::from_utf8_lossy(&chk.stderr)
    );
    fl
}

#[test]
fn item1_positive_patterns_prove_strict_check_and_run() {
    let d = tmp_dir("pos");
    let src = r#"
fn get_elem(b: Slice<u64>, i: usize) -> u64
  requires i < b.len
  ensures result == b[i]
{ b[i] } proof { omega }

fn first_elem(a: Slice<u64>) -> u64
  requires a.len > 0
  ensures result == a[0]
{ a[0] } proof { omega }

fn count_eq_n(b: Slice<u64>, n: usize) -> usize
  requires n == b.len
  ensures result == n
{
  let mut i: usize = 0
  let mut acc: u64 = 0
  while i < n
    invariant i <= n && n == b.len
    decreases n - i
  {
    let v = b[i]
    if v == 0 { acc = 0 }
    i = i + 1
  }
  i
} proof { omega }

fn same_len_index(a: Slice<u64>, b: Slice<u64>, i: usize) -> u64
  requires a.len == b.len && i < a.len
  ensures result == b[i]
{ b[i] } proof { omega }

fn plus_one_index(b: Slice<u64>, i: usize) -> u64
  requires i + 2 <= b.len
  ensures result == b[i + 1]
{ b[i + 1] } proof { omega }

fn set_elem(inout b: Buf<u64>, i: usize, v: u64)
  requires i < b.len
  ensures b.len == old(b).len && b[i] == v
{ b[i] = v } proof { omega }

fn main() with { Fs, Alloc } {
  let mut b = Buf<u64>::new()
  b.push(10); b.push(20); b.push(30)
  set_elem(inout b, 1, 99)
  Fs.print_u64(get_elem(b.as_slice(), 1))
  Fs.print_u64(first_elem(b.as_slice()))
  Fs.print_u64(count_eq_n(b.as_slice(), 3) as u64)
  Fs.print_u64(same_len_index(b.as_slice(), b.as_slice(), 2))
  Fs.print_u64(plus_one_index(b.as_slice(), 1))
  b.free()
}
"#;
    let fl = assert_proves_and_strict_checks(&d, "pos", src);
    let bin = d.join("pos_bin");
    let bld = run_flint(&[
        "build",
        "--no-cache",
        "-o",
        bin.to_str().unwrap(),
        fl.to_str().unwrap(),
    ]);
    assert!(
        bld.status.success(),
        "build failed:\n{}",
        String::from_utf8_lossy(&bld.stderr)
    );
    let run = Command::new(&bin).output().unwrap();
    assert!(run.status.success(), "binary crashed");
    let out = String::from_utf8_lossy(&run.stdout);
    assert_eq!(out.trim(), "99\n10\n3\n30\n30");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn item1_false_bounds_rejected_with_f401_and_unproven_still_f301() {
    let d = tmp_dir("neg");
    let f401_cases: &[(&str, &str)] = &[
        (
            "le_not_lt",
            "fn bad(b: Slice<u64>, i: usize) -> u64 requires i <= b.len ensures result == b[i] { b[i] } proof { omega }\n",
        ),
        (
            "plus1_oob",
            "fn bad(b: Slice<u64>, i: usize) -> u64 requires i + 1 <= b.len ensures result == b[i + 1] { b[i + 1] } proof { omega }\n",
        ),
        (
            "empty_idx0",
            "fn bad(a: Slice<u64>) -> u64 ensures result == a[0] { a[0] } proof { omega }\n",
        ),
        (
            "buf_write_le",
            "fn bad(inout b: Buf<u64>, i: usize, v: u64) requires i <= b.len ensures b.len == old(b).len { b[i] = v } proof { omega }\n",
        ),
        (
            "loop_wrong_len",
            "fn bad(a: Slice<u64>, b: Slice<u64>) -> u64 ensures result == 0 { let mut i: usize = 0\n while i < a.len invariant i <= a.len decreases a.len - i { let _ = b[i]\n i = i + 1 }\n 0 } proof { omega }\n",
        ),
    ];

    for (tag, src) in f401_cases {
        let fl = d.join(format!("{tag}.fl"));
        std::fs::write(&fl, src).unwrap();
        let out = run_flint(&["check", "--no-cache", fl.to_str().unwrap()]);
        let comb = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !out.status.success() && comb.contains("F401"),
            "expected F401 for `{tag}`, got:\n{comb}"
        );
    }

    // Without `proof { omega }`, Tier-1 must still reject with F301 (never defer unproven fns!).
    let unproven = d.join("unproven_f301.fl");
    std::fs::write(
        &unproven,
        "fn f(b: Slice<u64>, i: usize) -> u64 requires i < b.len { b[i] }\n",
    )
    .unwrap();
    let out_u = run_flint(&["check", "--no-cache", unproven.to_str().unwrap()]);
    let comb_u = format!(
        "{}{}",
        String::from_utf8_lossy(&out_u.stdout),
        String::from_utf8_lossy(&out_u.stderr)
    );
    assert!(
        !out_u.status.success() && comb_u.contains("F301"),
        "expected F301 for unproven fn with requires, got:\n{comb_u}"
    );

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn item1_danger_entry_boundaries_trap_on_bad_index_and_overflow() {
    let d = tmp_dir("danger");

    // 1a. Unproven caller passing OOB index must trap (never read memory).
    let oob_src = r#"
fn get_elem(b: Slice<u64>, i: usize) -> u64
  requires i < b.len
  ensures result == b[i]
{ b[i] } proof { omega }

fn main() with { Fs, Alloc } {
  let mut b = Buf<u64>::new()
  b.push(11); b.push(22)
  let mut bad: usize = 5
  if b.len == 999 { bad = 0 }
  Fs.print_u64(get_elem(b.as_slice(), bad))
  b.free()
}
"#;
    let fl_oob = d.join("oob_caller.fl");
    let bin_oob = d.join("oob_caller");
    std::fs::write(&fl_oob, oob_src).unwrap();
    let bld = run_flint(&["build", "--no-cache", "-o", bin_oob.to_str().unwrap(), fl_oob.to_str().unwrap()]);
    assert!(bld.status.success(), "{}", String::from_utf8_lossy(&bld.stderr));
    let run = Command::new(&bin_oob).output().unwrap();
    assert!(!run.status.success() && run.stdout.is_empty(), "OOB unproven caller must trap");

    // 1b. Unproven caller passing u64::MAX to `requires i + 2 <= b.len` MUST trap on overflow,
    // not wrap `u64::MAX + 2 == 1 <= b.len` and read OOB memory!
    let wrap_src = r#"
fn plus_one(b: Slice<u64>, i: usize) -> u64
  requires i + 2 <= b.len
  ensures result == b[i + 1]
{ b[i + 1] } proof { omega }

fn main() with { Fs, Alloc } {
  let mut b = Buf<u64>::new()
  b.push(10); b.push(20); b.push(30)
  let mut bad: usize = 18446744073709551615
  if b.len == 999 { bad = 0 }
  Fs.print_u64(plus_one(b.as_slice(), bad))
  b.free()
}
"#;
    let fl_wrap = d.join("wrap_caller.fl");
    let bin_wrap = d.join("wrap_caller");
    std::fs::write(&fl_wrap, wrap_src).unwrap();
    let bld = run_flint(&["build", "--no-cache", "-o", bin_wrap.to_str().unwrap(), fl_wrap.to_str().unwrap()]);
    assert!(bld.status.success(), "{}", String::from_utf8_lossy(&bld.stderr));
    let run = Command::new(&bin_wrap).output().unwrap();
    assert!(
        !run.status.success() && run.stdout.is_empty(),
        "u64::MAX wrap on `requires i + 2 <= b.len` must trap, stdout={}",
        String::from_utf8_lossy(&run.stdout)
    );

    // 2. Function value (`extern "C" fn` callback) with bad index / wrapping arg must trap.
    let fnptr_src = r#"
extern "C" fn cb_get(i: usize) -> u64
  requires i + 2 <= 4
  ensures result == i + 1
{
  (i + 1) as u64
} proof { omega }

fn call_cb(f: extern "C" fn(usize) -> u64, i: usize) -> u64 with { Ffi } {
  f(i)
}

fn main() with { Fs, Ffi } {
  let mut bad: usize = 9
  if bad == 999 { bad = 0 }
  Fs.print_u64(call_cb(cb_get, bad))
}
"#;
    let fl_fp = d.join("fnptr.fl");
    let bin_fp = d.join("fnptr");
    std::fs::write(&fl_fp, fnptr_src).unwrap();
    let bld = run_flint(&["build", "--no-cache", "-o", bin_fp.to_str().unwrap(), fl_fp.to_str().unwrap()]);
    assert!(bld.status.success(), "{}", String::from_utf8_lossy(&bld.stderr));
    let run = Command::new(&bin_fp).output().unwrap();
    assert!(!run.status.success() && run.stdout.is_empty(), "fn-ptr bad index must trap");

    // 3. Thread (`spawn`) calling proven fn with bad index must trap.
    let thr_src = r#"
fn get_elem(b: Slice<u64>, i: usize) -> u64
  requires i < b.len
  ensures result == b[i]
{ b[i] } proof { omega }

fn main() with { Fs, Alloc, Tasks } {
  let mut b = Buf<u64>::new()
  b.push(10); b.push(20)
  let mut out: [2]u64 = [0; 2]
  let mut bad: usize = 9
  if b.len == 999 { bad = 0 }
  let s = b.as_slice()
  scope {
    for t in 0..2 {
      spawn { out[t] = get_elem(s, bad) }
    }
  }
  Fs.print_u64(out[0])
  b.free()
}
"#;
    let fl_thr = d.join("thr.fl");
    let bin_thr = d.join("thr");
    std::fs::write(&fl_thr, thr_src).unwrap();
    let bld = run_flint(&["build", "--no-cache", "-o", bin_thr.to_str().unwrap(), fl_thr.to_str().unwrap()]);
    assert!(bld.status.success(), "{}", String::from_utf8_lossy(&bld.stderr));
    let run = Command::new(&bin_thr).output().unwrap();
    assert!(!run.status.success() && run.stdout.is_empty(), "spawn thread bad index must trap");

    // 4. Non-executable `requires` on `@export`, `extern "C"`, unverified method call, and fn value must be rejected with F401.
    let non_exec_cases: &[(&str, &str)] = &[
        (
            "extern_c_forall",
            "extern \"C\" fn g(b: Slice<u64>, i: usize) -> u64 requires i < b.len && (forall k in 0..b.len: b[k] < 10) ensures result < 10 { b[i] } proof { omega }\n",
        ),
        (
            "export_forall",
            "@export\npub fn g(b: Slice<u64>, i: usize) -> u64 requires i < b.len && (forall k in 0..b.len: b[k] < 10) ensures result < 10 { b[i] } proof { omega }\n",
        ),
        (
            "unverified_method_forall",
            "struct S { x: u64 }\nimpl S { fn m(self, b: Slice<u64>, i: usize) -> u64 requires i < b.len && (forall k in 0..b.len: b[k] < 10) ensures result < 10 { b[i] } proof { omega } }\nfn caller(b: Slice<u64>) -> u64 { let s = S { x: 0 }; s.m(b, 0) }\n",
        ),
    ];
    for (tag, src) in non_exec_cases {
        let fl = d.join(format!("{tag}.fl"));
        std::fs::write(&fl, src).unwrap();
        let out = run_flint(&["check", "--no-cache", fl.to_str().unwrap()]);
        let comb = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !out.status.success() && comb.contains("F401"),
            "expected F401 for non-exec requires `{tag}`, got:\n{comb}"
        );
    }

    // 5. C @export cdylib + Python `--emit py` + JS/WASM32 `--target wasm32 --emit js`
    let exp_src = r#"
@export
pub fn get_elem(b: Slice<u64>, i: usize) -> u64
  requires i < b.len
  ensures result == b[i]
{ b[i] } proof { omega }
"#;
    let fl_exp = d.join("exp.fl");
    std::fs::write(&fl_exp, exp_src).unwrap();

    // 5a. Python `--emit py`
    if Command::new("python3").arg("--version").output().is_ok_and(|o| o.status.success()) {
        let py_out = d.join("exp_py.py");
        let bld = run_flint(&[
            "build",
            "--no-cache",
            "--emit",
            "py",
            "-o",
            py_out.to_str().unwrap(),
            fl_exp.to_str().unwrap(),
        ]);
        assert!(bld.status.success(), "py emit failed:\n{}", String::from_utf8_lossy(&bld.stderr));
        let py_run = Command::new("python3")
            .args([
                "-c",
                &format!(
                    "import sys, array; sys.path.insert(0, {:?}); import exp_py; a = array.array('Q', [10,20,30]); assert exp_py.get_elem(a, 1) == 20\ntry:\n  exp_py.get_elem(a, 99)\n  sys.exit(2)\nexcept ValueError as e:\n  assert 'precondition' in str(e).lower() or 'requires' in str(e).lower()\n",
                    d.to_str().unwrap()
                ),
            ])
            .output()
            .unwrap();
        assert!(
            py_run.status.success(),
            "python @export boundary test failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&py_run.stdout),
            String::from_utf8_lossy(&py_run.stderr)
        );
    }

    // 5b. C `@export` cdylib (macOS / Linux with `cc`)
    if Command::new("cc").arg("--version").output().is_ok_and(|o| o.status.success()) {
        let ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
        let lib_p = d.join(format!("libexp.{ext}"));
        let bld = run_flint(&[
            "build",
            "--no-cache",
            "--emit",
            "cdylib",
            "-o",
            lib_p.to_str().unwrap(),
            fl_exp.to_str().unwrap(),
        ]);
        assert!(bld.status.success(), "cdylib failed:\n{}", String::from_utf8_lossy(&bld.stderr));
        let c_src = d.join("drv.c");
        let c_bin = d.join("drv");
        std::fs::write(
            &c_src,
            r#"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
extern uint64_t get_elem(const uint64_t* p, uint64_t n, uint64_t i);
int main(int argc, char** argv) {
  uint64_t a[3] = {10, 20, 30};
  uint64_t idx = (uint64_t)strtoull(argv[1], NULL, 10);
  printf("%llu\n", (unsigned long long)get_elem(a, 3, idx));
  return 0;
}
"#,
        )
        .unwrap();
        let cc = Command::new("cc")
            .args([
                c_src.to_str().unwrap(),
                lib_p.to_str().unwrap(),
                "-Wl,-rpath",
                d.to_str().unwrap(),
                "-o",
                c_bin.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(cc.status.success(), "cc failed:\n{}", String::from_utf8_lossy(&cc.stderr));
        let ok_c = Command::new(&c_bin).arg("1").output().unwrap();
        assert!(ok_c.status.success() && String::from_utf8_lossy(&ok_c.stdout).trim() == "20");
        let bad_c = Command::new(&c_bin).arg("99").output().unwrap();
        assert!(!bad_c.status.success() && bad_c.stdout.is_empty(), "C @export bad index must trap");
    }

    // 5c. JS/WASM32 `--target wasm32 --emit js`
    if Command::new("node").arg("--version").output().is_ok_and(|o| o.status.success()) {
        let js_base = d.join("exp_js");
        let bld = run_flint(&[
            "build",
            "--no-cache",
            "--target",
            "wasm32",
            "--emit",
            "js",
            "-o",
            js_base.to_str().unwrap(),
            fl_exp.to_str().unwrap(),
        ]);
        assert!(bld.status.success(), "wasm32 js emit failed:\n{}", String::from_utf8_lossy(&bld.stderr));
        let mjs_path = d.join("exp_js.mjs");
        let node_run = Command::new("node")
            .args([
                "--input-type=module",
                "-e",
                &format!(
                    "import * as m from {:?};\nconst ok = m.get_elem(new BigUint64Array([10n,20n,30n]), 1);\nif (ok !== 20n) process.exit(2);\ntry {{ m.get_elem(new BigUint64Array([10n,20n,30n]), 99); process.exit(3); }} catch (e) {{ if (!String(e).includes('unreachable')) process.exit(4); }}\n",
                    mjs_path.to_str().unwrap()
                ),
            ])
            .output()
            .unwrap();
        assert!(
            node_run.status.success(),
            "JS/WASM32 @export boundary test failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&node_run.stdout),
            String::from_utf8_lossy(&node_run.stderr)
        );
    }

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn item1_holes_1_to_4_regressions() {
    let d = tmp_dir("holes1_4");

    // Helper: compile & run a program expecting trap (non-zero exit, empty stdout — never returns 888/OOB!).
    let assert_traps = |tag: &str, src: &str| {
        let fl = d.join(format!("{tag}.fl"));
        let bin = d.join(format!("{tag}_bin"));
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
            "expected `{tag}` to build (and trap at runtime):\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&bld.stdout),
            String::from_utf8_lossy(&bld.stderr)
        );
        let run = Command::new(&bin).output().unwrap();
        assert!(
            !run.status.success() && run.stdout.is_empty(),
            "MEMORY SAFETY HOLE `{tag}` did not trap! status={:?}, stdout={:?}, stderr={:?}",
            run.status,
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr)
        );
    };

    // Helper: compile-time rejection (must fail `flint check --no-cache` with F401).
    let assert_rejected_f401 = |tag: &str, src: &str| {
        let fl = d.join(format!("{tag}.fl"));
        std::fs::write(&fl, src).unwrap();
        let chk = run_flint(&["check", "--no-cache", fl.to_str().unwrap()]);
        let comb = format!(
            "{}{}",
            String::from_utf8_lossy(&chk.stdout),
            String::from_utf8_lossy(&chk.stderr)
        );
        assert!(
            !chk.status.success() && comb.contains("F401"),
            "expected compile-time F401 for `{tag}`, got status={:?}:\n{comb}",
            chk.status
        );
    };

    // --- HOLE 1: arithmetic inside cast, min/max, shift, `!`, narrow u32, Buf write ---
    assert_traps(
        "h1_cast_sub_read",
        r#"
fn f(b: Slice<u64>, i: usize) -> u64
  requires (b.len - i) as usize >= 1
  ensures result == b[i]
{ b[i] } proof { omega }
fn main() with { Fs, Alloc } {
  let mut buf = Buf<u64>::new()
  buf.push(1); buf.push(2); buf.push(777); buf.push(888)
  let s = buf.slice(0, 2)
  let mut bad: usize = 3
  if buf.len == 999 { bad = 0 }
  Fs.print_u64(f(s, bad))
  buf.free()
}
"#,
    );

    assert_traps(
        "h1_cast_sub_buf_write",
        r#"
fn w(inout b: Buf<u64>, i: usize, v: u64)
  requires (b.len - i) as usize >= 1
  ensures b.len == old(b).len && b[i] == v
{ b[i] = v } proof { omega }
fn main() with { Fs, Alloc } {
  let mut buf = Buf<u64>::new()
  buf.push(1); buf.push(2)
  let mut bad: usize = 3
  if buf.len == 999 { bad = 0 }
  w(inout buf, bad, 999)
  Fs.print_u64(1)
  buf.free()
}
"#,
    );

    assert_traps(
        "h1_max_sub",
        r#"
fn f(b: Slice<u64>, i: usize) -> u64
  requires max(0, b.len - i) >= 1
  ensures result == b[i]
{ b[i] } proof { omega }
fn main() with { Fs, Alloc } {
  let mut buf = Buf<u64>::new()
  buf.push(1); buf.push(2); buf.push(777); buf.push(888)
  let s = buf.slice(0, 2)
  let mut bad: usize = 3
  if buf.len == 999 { bad = 0 }
  Fs.print_u64(f(s, bad))
  buf.free()
}
"#,
    );

    assert_traps(
        "h1_cast_u64_add_wrap",
        r#"
fn f(b: Slice<u64>, i: usize) -> u64
  requires (i + 1) as u64 <= b.len as u64
  ensures result == b[i]
{ b[i] } proof { omega }
fn main() with { Fs, Alloc } {
  let mut buf = Buf<u64>::new()
  buf.push(1); buf.push(2); buf.push(777); buf.push(888)
  let s = buf.slice(0, 2)
  let mut bad: usize = 18446744073709551615
  if buf.len == 999 { bad = 0 }
  Fs.print_u64(f(s, bad))
  buf.free()
}
"#,
    );

    assert_traps(
        "h1_cast_u32_add_wrap",
        r#"
fn f(b: Slice<u64>, i: u32) -> u64
  requires (i + 1) as u64 <= b.len as u64
  ensures result == b[i as usize]
{ b[i as usize] } proof { omega }
fn main() with { Fs, Alloc } {
  let mut buf = Buf<u64>::new()
  buf.push(1); buf.push(2); buf.push(777); buf.push(888)
  let s = buf.slice(0, 2)
  let mut bad: u32 = 4294967295
  if buf.len == 999 { bad = 0 }
  Fs.print_u64(f(s, bad))
  buf.free()
}
"#,
    );

    assert_traps(
        "h1_not_cast_gt",
        r#"
fn f(b: Slice<u64>, i: usize) -> u64
  requires !((i + 1) as usize > b.len)
  ensures result == b[i]
{ b[i] } proof { omega }
fn main() with { Fs, Alloc } {
  let mut buf = Buf<u64>::new()
  buf.push(1); buf.push(2); buf.push(777); buf.push(888)
  let s = buf.slice(0, 2)
  let mut bad: usize = 18446744073709551615
  if buf.len == 999 { bad = 0 }
  Fs.print_u64(f(s, bad))
  buf.free()
}
"#,
    );

    assert_traps(
        "h1_max_add_wrap",
        r#"
fn f(b: Slice<u64>, i: usize) -> u64
  requires max(i + 1, 1) <= b.len
  ensures result == b[i]
{ b[i] } proof { omega }
fn main() with { Fs, Alloc } {
  let mut buf = Buf<u64>::new()
  buf.push(1); buf.push(2); buf.push(777); buf.push(888)
  let s = buf.slice(0, 2)
  let mut bad: usize = 18446744073709551615
  if buf.len == 999 { bad = 0 }
  Fs.print_u64(f(s, bad))
  buf.free()
}
"#,
    );

    assert_traps(
        "h1_shift_add_wrap",
        r#"
fn f(b: Slice<u64>, i: usize) -> u64
  requires b.len == 4 && ((i + 4) >> 2) <= 1
  ensures result == b[i]
{ b[i] } proof { omega }
fn main() with { Fs, Alloc } {
  let mut buf = Buf<u64>::new()
  buf.push(1); buf.push(2); buf.push(3); buf.push(4)
  let s = buf.as_slice()
  let mut bad: usize = 18446744073709551615
  if buf.len == 999 { bad = 0 }
  Fs.print_u64(f(s, bad))
  buf.free()
}
"#,
    );

    assert_traps(
        "h1_narrow_cast_oob",
        r#"
fn f(i: u64) -> u64
  requires (i as u8) < 10
{ 1 }
fn main() with { Fs } {
  let mut bad: u64 = 256
  if bad == 999 { bad = 0 }
  Fs.print_u64(f(bad))
}
"#,
    );

    assert_traps(
        "h1_shift_overflow_and_oob",
        r#"
fn f(i: u64, s: u64) -> u64
  requires (i << s) <= 10
{ 1 }
fn main() with { Fs } {
  let mut bad: u64 = 9223372036854775808
  let mut sh: u64 = 1
  if bad == 999 { sh = 0 }
  Fs.print_u64(f(bad, sh))
}
"#,
    );

    // --- HOLE 2: trailing_zeros executes entry guard; unmodeled builtins rejected consistently ---
    assert_traps(
        "h2_trailing_zeros_enforced",
        r#"
fn f(b: Slice<u64>, i: usize) -> u64
  requires trailing_zeros(8) <= 64 && i < b.len
  ensures result == b[i]
{ b[i] } proof { omega }
fn main() with { Fs, Alloc } {
  let mut buf = Buf<u64>::new()
  buf.push(1); buf.push(2); buf.push(777); buf.push(888)
  let s = buf.slice(0, 2)
  let mut bad: usize = 3
  if buf.len == 999 { bad = 0 }
  Fs.print_u64(f(s, bad))
  buf.free()
}
"#,
    );

    assert_rejected_f401(
        "h2_u8xn_lanes_rejected_in_unverified_caller",
        r#"
fn f(b: Slice<u64>, i: usize) -> u64
  requires u8xN::lanes() >= 16 && i < b.len
  ensures result == b[i]
{ b[i] } proof { omega }
fn main() with { Fs, Alloc } {
  let mut buf = Buf<u64>::new()
  buf.push(1); buf.push(2)
  Fs.print_u64(f(buf.as_slice(), 0))
  buf.free()
}
"#,
    );

    assert_rejected_f401(
        "h2_popcount_rejected_in_unverified_caller",
        r#"
fn f(b: Slice<u64>, i: usize) -> u64
  requires popcount(8) <= 64 && i < b.len
  ensures result == b[i]
{ b[i] } proof { omega }
fn main() with { Fs, Alloc } {
  let mut buf = Buf<u64>::new()
  buf.push(1); buf.push(2)
  Fs.print_u64(f(buf.as_slice(), 0))
  buf.free()
}
"#,
    );

    assert_rejected_f401(
        "h2_abs_rejected_in_unverified_caller",
        r#"
fn f(b: Slice<u64>, i: usize) -> u64
  requires abs(-1) <= 10 && i < b.len
  ensures result == b[i]
{ b[i] } proof { omega }
fn main() with { Fs, Alloc } {
  let mut buf = Buf<u64>::new()
  buf.push(1); buf.push(2)
  Fs.print_u64(f(buf.as_slice(), 0))
  buf.free()
}
"#,
    );

    // --- HOLE 3: static method calls `S::st(...)` and `S::m(s, ...)` rejected for non-exec requires ---
    assert_rejected_f401(
        "h3_static_method_forall_rejected",
        r#"
struct S { v: u64 }
impl S {
  fn st(b: Slice<u64>, x: Slice<u64>) -> u64
    requires x.len > 0
    requires forall k in 0..x.len: x[k] < b.len
    ensures result == b[x[0] as usize]
  {
    let j = x[0]
    b[j as usize]
  } proof { omega }
}
fn main() with { Fs, Alloc } {
  let mut b = Buf<u64>::new(); b.push(1)
  let mut x = Buf<u64>::new(); x.push(1000000000000)
  Fs.print_u64(S::st(b.as_slice(), x.as_slice()))
  b.free(); x.free()
}
"#,
    );

    assert_rejected_f401(
        "h3_ufcs_self_method_forall_rejected",
        r#"
struct S { v: u64 }
impl S {
  fn m(self, b: Slice<u64>, x: Slice<u64>) -> u64
    requires x.len > 0
    requires forall k in 0..x.len: x[k] < b.len
    ensures result == b[x[0] as usize]
  {
    let j = x[0]
    b[j as usize]
  } proof { omega }
}
fn main() with { Fs, Alloc } {
  let s = S { v: 0 }
  let mut b = Buf<u64>::new(); b.push(1)
  let mut x = Buf<u64>::new(); x.push(1000000000000)
  Fs.print_u64(S::m(s, b.as_slice(), x.as_slice()))
  b.free(); x.free()
}
"#,
    );

    assert_rejected_f401(
        "h3_static_method_in_enum_and_tuple_rejected",
        r#"
struct S { v: u64 }
impl S {
  fn st(b: Slice<u64>, x: Slice<u64>) -> u64
    requires x.len > 0
    requires forall k in 0..x.len: x[k] < b.len
    ensures result == b[x[0] as usize]
  {
    let j = x[0]
    b[j as usize]
  } proof { omega }
}
fn main() with { Fs, Alloc } {
  let mut b = Buf<u64>::new(); b.push(1)
  let mut x = Buf<u64>::new(); x.push(1000000000000)
  let _ = Some(S::st(b.as_slice(), x.as_slice()))
  b.free(); x.free()
}
"#,
    );

    // --- HOLE 4a: unproven fn whose own `requires` calls a fn with non-executable `requires` ---
    assert_rejected_f401(
        "h4a_call_in_unproven_requires_rejected",
        r#"
fn g(b: Slice<u64>, x: Slice<u64>) -> u64
  requires x.len > 0
  requires forall k in 0..x.len: x[k] < b.len
  ensures result == b[x[0] as usize]
{
  let j = x[0]
  b[j as usize]
} proof { omega }

fn w(b: Slice<u64>, x: Slice<u64>) -> u64
  requires g(b, x) == 1
{ 0 }

fn main() with { Fs, Alloc } {
  let mut b = Buf<u64>::new(); b.push(1)
  let mut x = Buf<u64>::new(); x.push(1000000000000)
  Fs.print_u64(w(b.as_slice(), x.as_slice()))
  b.free(); x.free()
}
"#,
    );

    // --- HOLE 4b: OOB `load_u64_le` on left side of `||` in `requires` must trap, never segfault ---
    assert_traps(
        "h4b_load_u64_le_in_requires_traps",
        r#"
fn f(b: Slice<u8>, i: usize) -> u64
  requires b.load_u64_le(i) == 0 || i + 8 <= b.len
  ensures result == 0
{ 0 } proof { omega }

fn main() with { Fs, Alloc } {
  let mut buf = Buf<u8>::new()
  buf.push(0); buf.push(0)
  let mut bad: usize = 1000000000
  if buf.len == 999 { bad = 0 }
  Fs.print_u64(f(buf.as_slice(), bad))
  buf.free()
}
"#,
    );

    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn item1_holes_1_and_2_all_five_entry_boundaries() {
    let d = tmp_dir("h12_5entries");

    // 1. C cdylib, Python `--emit py`, JS/WASM32 `--emit js` with BOTH Hole 1 and Hole 2 exports!
    let exp_src = r#"
@export
pub fn f_h1(b: Slice<u64>, i: usize) -> u64
  requires (b.len - i) as usize >= 1
  ensures result == b[i]
{ b[i] } proof { omega }

@export
pub fn f_h2(b: Slice<u64>, i: usize) -> u64
  requires trailing_zeros(8) <= 64 && i < b.len
  ensures result == b[i]
{ b[i] } proof { omega }
"#;
    let fl_exp = d.join("exp12.fl");
    std::fs::write(&fl_exp, exp_src).unwrap();

    // 1a. C cdylib
    if Command::new("cc").arg("--version").output().is_ok_and(|o| o.status.success()) {
        let ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
        let lib_p = d.join(format!("libexp12.{ext}"));
        let bld = run_flint(&[
            "build",
            "--no-cache",
            "--emit",
            "cdylib",
            "-o",
            lib_p.to_str().unwrap(),
            fl_exp.to_str().unwrap(),
        ]);
        assert!(bld.status.success(), "cdylib failed:\n{}", String::from_utf8_lossy(&bld.stderr));
        let c_src = d.join("drv12.c");
        let c_bin = d.join("drv12");
        std::fs::write(
            &c_src,
            r#"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
extern uint64_t f_h1(const uint64_t* p, uint64_t n, uint64_t i);
extern uint64_t f_h2(const uint64_t* p, uint64_t n, uint64_t i);
int main(int argc, char** argv) {
  uint64_t a[4] = {1, 2, 777, 888};
  uint64_t idx = (uint64_t)strtoull(argv[2], NULL, 10);
  uint64_t r = strcmp(argv[1], "h1") == 0 ? f_h1(a, 2, idx) : f_h2(a, 2, idx);
  printf("%llu\n", (unsigned long long)r);
  return 0;
}
"#,
        )
        .unwrap();
        let cc = Command::new("cc")
            .args([
                c_src.to_str().unwrap(),
                lib_p.to_str().unwrap(),
                "-Wl,-rpath",
                d.to_str().unwrap(),
                "-o",
                c_bin.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(cc.status.success(), "cc failed:\n{}", String::from_utf8_lossy(&cc.stderr));
        for which in ["h1", "h2"] {
            let ok = Command::new(&c_bin).args([which, "1"]).output().unwrap();
            assert!(ok.status.success() && String::from_utf8_lossy(&ok.stdout).trim() == "2");
            let bad = Command::new(&c_bin).args([which, "3"]).output().unwrap();
            assert!(!bad.status.success() && bad.stdout.is_empty(), "C {which} bad index must trap");
        }
    }

    // 1b. Python `--emit py` (test BOTH wrapper AND direct raw cdylib call for both h1 and h2!)
    if Command::new("python3").arg("--version").output().is_ok_and(|o| o.status.success()) {
        let py_out = d.join("exp12_py.py");
        let bld = run_flint(&[
            "build",
            "--no-cache",
            "--emit",
            "py",
            "-o",
            py_out.to_str().unwrap(),
            fl_exp.to_str().unwrap(),
        ]);
        assert!(bld.status.success(), "py emit failed:\n{}", String::from_utf8_lossy(&bld.stderr));
        // Valid calls succeed
        let ok_py = Command::new("python3")
            .args([
                "-c",
                &format!(
                    "import sys, array; sys.path.insert(0, {:?}); import exp12_py; a = array.array('Q', [1, 2]); assert exp12_py.f_h1(a, 1) == 2; assert exp12_py.f_h2(a, 1) == 2",
                    d.to_str().unwrap()
                ),
            ])
            .output()
            .unwrap();
        assert!(ok_py.status.success(), "py valid failed:\n{}", String::from_utf8_lossy(&ok_py.stderr));
        // Bad calls MUST either raise ValueError OR trap (never return OOB!)
        for fn_name in ["f_h1", "f_h2"] {
            let bad_py = Command::new("python3")
                .args([
                    "-c",
                    &format!(
                        "import sys, array; sys.path.insert(0, {:?}); import exp12_py; a = array.array('Q', [1, 2])\ntry:\n  v = exp12_py.{fn_name}(a, 3)\n  print('LEAKED', v)\n  sys.exit(0)\nexcept ValueError:\n  sys.exit(42)\n",
                        d.to_str().unwrap()
                    ),
                ])
                .output()
                .unwrap();
            let out_s = String::from_utf8_lossy(&bad_py.stdout);
            assert!(
                !bad_py.status.success() && !out_s.contains("LEAKED"),
                "Python `{fn_name}` did not stop on bad index! status={:?}, stdout={out_s:?}",
                bad_py.status
            );
        }
    }

    // 1c. JS/WASM32 `--target wasm32 --emit js`
    if Command::new("node").arg("--version").output().is_ok_and(|o| o.status.success()) {
        let js_base = d.join("exp12_js");
        let bld = run_flint(&[
            "build",
            "--no-cache",
            "--target",
            "wasm32",
            "--emit",
            "js",
            "-o",
            js_base.to_str().unwrap(),
            fl_exp.to_str().unwrap(),
        ]);
        assert!(bld.status.success(), "wasm32 js failed:\n{}", String::from_utf8_lossy(&bld.stderr));
        let mjs = d.join("exp12_js.mjs");
        let node = Command::new("node")
            .args([
                "--input-type=module",
                "-e",
                &format!(
                    "import * as m from {:?};\nconst a = new BigUint64Array([1n, 2n]);\nif (m.f_h1(a, 1) !== 2n || m.f_h2(a, 1) !== 2n) process.exit(2);\nfor (const fn of [m.f_h1, m.f_h2]) {{\n  try {{ fn(a, 3); process.exit(3); }} catch (e) {{ if (!String(e).includes('unreachable')) process.exit(4); }}\n}}\n",
                    mjs.to_str().unwrap()
                ),
            ])
            .output()
            .unwrap();
        assert!(
            node.status.success(),
            "JS/WASM32 h1/h2 failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&node.stdout),
            String::from_utf8_lossy(&node.stderr)
        );
    }

    // 2. extern "C" callback + spawn thread for BOTH Hole 1 and Hole 2
    for (tag, src) in [
        (
            "cb_h1",
            r#"
extern "C" fn cb(i: usize) -> u64
  requires (4 - i) as usize >= 1
  ensures result == i + 1
{ (i + 1) as u64 } proof { omega }
fn call_cb(f: extern "C" fn(usize) -> u64, i: usize) -> u64 with { Ffi } { f(i) }
fn main() with { Fs, Ffi } {
  let mut bad: usize = 5
  if bad == 999 { bad = 0 }
  Fs.print_u64(call_cb(cb, bad))
}
"#,
        ),
        (
            "cb_h2",
            r#"
extern "C" fn cb(i: usize) -> u64
  requires trailing_zeros(8) <= 64 && i < 4
  ensures result == i + 1
{ (i + 1) as u64 } proof { omega }
fn call_cb(f: extern "C" fn(usize) -> u64, i: usize) -> u64 with { Ffi } { f(i) }
fn main() with { Fs, Ffi } {
  let mut bad: usize = 5
  if bad == 999 { bad = 0 }
  Fs.print_u64(call_cb(cb, bad))
}
"#,
        ),
        (
            "spawn_h1",
            r#"
fn f(b: Slice<u64>, i: usize) -> u64
  requires (b.len - i) as usize >= 1
  ensures result == b[i]
{ b[i] } proof { omega }
fn main() with { Fs, Alloc, Tasks } {
  let mut b = Buf<u64>::new()
  b.push(1); b.push(2); b.push(777); b.push(888)
  let s = b.slice(0, 2)
  let mut out: [2]u64 = [0; 2]
  let mut bad: usize = 3
  if b.len == 999 { bad = 0 }
  scope { for t in 0..2 { spawn { out[t] = f(s, bad) } } }
  Fs.print_u64(out[0])
  b.free()
}
"#,
        ),
        (
            "spawn_h2",
            r#"
fn f(b: Slice<u64>, i: usize) -> u64
  requires trailing_zeros(8) <= 64 && i < b.len
  ensures result == b[i]
{ b[i] } proof { omega }
fn main() with { Fs, Alloc, Tasks } {
  let mut b = Buf<u64>::new()
  b.push(1); b.push(2); b.push(777); b.push(888)
  let s = b.slice(0, 2)
  let mut out: [2]u64 = [0; 2]
  let mut bad: usize = 3
  if b.len == 999 { bad = 0 }
  scope { for t in 0..2 { spawn { out[t] = f(s, bad) } } }
  Fs.print_u64(out[0])
  b.free()
}
"#,
        ),
    ] {
        let fl = d.join(format!("{tag}.fl"));
        let bin = d.join(format!("{tag}_bin"));
        std::fs::write(&fl, src).unwrap();
        let bld = run_flint(&["build", "--no-cache", "-o", bin.to_str().unwrap(), fl.to_str().unwrap()]);
        assert!(bld.status.success(), "{tag} build failed:\n{}", String::from_utf8_lossy(&bld.stderr));
        let run = Command::new(&bin).output().unwrap();
        assert!(!run.status.success() && run.stdout.is_empty(), "{tag} must trap on bad index");
    }

    let _ = std::fs::remove_dir_all(&d);
}

// ============================================================================
// Generated Differential Test: Random `requires` Clauses vs Exact Integer Math
// Runs on Native ARM64, WASM32 (Node), and x86-64 Linux (Docker when running)
// ============================================================================

#[derive(Clone)]
enum ReqTerm {
    X,
    Y,
    BLen,
    Const(u64),
    Add(Box<ReqTerm>, Box<ReqTerm>),
    Sub(Box<ReqTerm>, Box<ReqTerm>),
    Mul(Box<ReqTerm>, Box<ReqTerm>),
    Div(Box<ReqTerm>, Box<ReqTerm>),
    Mod(Box<ReqTerm>, Box<ReqTerm>),
    Min(Box<ReqTerm>, Box<ReqTerm>),
    Max(Box<ReqTerm>, Box<ReqTerm>),
    Shl(Box<ReqTerm>, Box<ReqTerm>),
    Shr(Box<ReqTerm>, Box<ReqTerm>),
    BitAnd(Box<ReqTerm>, Box<ReqTerm>),
    CastU32ToU64(Box<ReqTerm>),
    CastU8ToU64(Box<ReqTerm>),
    CastI64ToU64(Box<ReqTerm>),
}

#[derive(Clone)]
enum ReqPred {
    Cmp(&'static str, ReqTerm, ReqTerm),
    Not(Box<ReqPred>),
    And(Box<ReqPred>, Box<ReqPred>),
    Or(Box<ReqPred>, Box<ReqPred>),
}

impl ReqTerm {
    fn render(&self) -> String {
        match self {
            ReqTerm::X => "x".to_string(),
            ReqTerm::Y => "y".to_string(),
            ReqTerm::BLen => "b.len".to_string(),
            ReqTerm::Const(c) => format!("{c}"),
            ReqTerm::Add(a, b) => format!("({} + {})", a.render(), b.render()),
            ReqTerm::Sub(a, b) => format!("({} - {})", a.render(), b.render()),
            ReqTerm::Mul(a, b) => format!("({} * {})", a.render(), b.render()),
            ReqTerm::Div(a, b) => format!("({} / {})", a.render(), b.render()),
            ReqTerm::Mod(a, b) => format!("({} % {})", a.render(), b.render()),
            ReqTerm::Min(a, b) => format!("min({}, {})", a.render(), b.render()),
            ReqTerm::Max(a, b) => format!("max({}, {})", a.render(), b.render()),
            ReqTerm::Shl(a, b) => format!("({} << {})", a.render(), b.render()),
            ReqTerm::Shr(a, b) => format!("({} >> {})", a.render(), b.render()),
            ReqTerm::BitAnd(a, b) => format!("({} & {})", a.render(), b.render()),
            ReqTerm::CastU32ToU64(a) => format!("(({} as u32) as u64)", a.render()),
            ReqTerm::CastU8ToU64(a) => format!("(({} as u8) as u64)", a.render()),
            ReqTerm::CastI64ToU64(a) => format!("(({} as i64) as u64)", a.render()),
        }
    }

    /// Exact unsigned-64 mathematical semantics: returns `None` iff ANY overflow, underflow,
    /// narrowing failure, div/mod-by-0, or shift overflow/OOB occurs.
    fn eval_exact(&self, b_len: u64, x: u64, y: u64) -> Option<u64> {
        match self {
            ReqTerm::X => Some(x),
            ReqTerm::Y => Some(y),
            ReqTerm::BLen => Some(b_len),
            ReqTerm::Const(c) => Some(*c),
            ReqTerm::Add(a, b) => a.eval_exact(b_len, x, y)?.checked_add(b.eval_exact(b_len, x, y)?),
            ReqTerm::Sub(a, b) => a.eval_exact(b_len, x, y)?.checked_sub(b.eval_exact(b_len, x, y)?),
            ReqTerm::Mul(a, b) => a.eval_exact(b_len, x, y)?.checked_mul(b.eval_exact(b_len, x, y)?),
            ReqTerm::Div(a, b) => {
                let av = a.eval_exact(b_len, x, y)?;
                let bv = b.eval_exact(b_len, x, y)?;
                if bv == 0 { None } else { Some(av / bv) }
            }
            ReqTerm::Mod(a, b) => {
                let av = a.eval_exact(b_len, x, y)?;
                let bv = b.eval_exact(b_len, x, y)?;
                if bv == 0 { None } else { Some(av % bv) }
            }
            ReqTerm::Min(a, b) => Some(a.eval_exact(b_len, x, y)?.min(b.eval_exact(b_len, x, y)?)),
            ReqTerm::Max(a, b) => Some(a.eval_exact(b_len, x, y)?.max(b.eval_exact(b_len, x, y)?)),
            ReqTerm::Shl(a, b) => {
                let av = a.eval_exact(b_len, x, y)?;
                let bv = b.eval_exact(b_len, x, y)?;
                if bv >= 64 {
                    return None;
                }
                let res = av << bv;
                if (res >> bv) != av { None } else { Some(res) }
            }
            ReqTerm::Shr(a, b) => {
                let av = a.eval_exact(b_len, x, y)?;
                let bv = b.eval_exact(b_len, x, y)?;
                if bv >= 64 { None } else { Some(av >> bv) }
            }
            ReqTerm::BitAnd(a, b) => Some(a.eval_exact(b_len, x, y)? & b.eval_exact(b_len, x, y)?),
            ReqTerm::CastU32ToU64(a) => {
                let av = a.eval_exact(b_len, x, y)?;
                if av <= u32::MAX as u64 { Some(av) } else { None }
            }
            ReqTerm::CastU8ToU64(a) => {
                let av = a.eval_exact(b_len, x, y)?;
                if av <= u8::MAX as u64 { Some(av) } else { None }
            }
            ReqTerm::CastI64ToU64(a) => {
                let av = a.eval_exact(b_len, x, y)?;
                if av <= i64::MAX as u64 { Some(av) } else { None }
            }
        }
    }
}

impl ReqPred {
    fn render(&self) -> String {
        match self {
            ReqPred::Cmp(op, a, b) => format!("({} {op} {})", a.render(), b.render()),
            ReqPred::Not(p) => format!("(!{})", p.render()),
            ReqPred::And(a, b) => format!("({} && {})", a.render(), b.render()),
            ReqPred::Or(a, b) => format!("({} || {})", a.render(), b.render()),
        }
    }

    fn eval_exact(&self, b_len: u64, x: u64, y: u64) -> Option<bool> {
        match self {
            ReqPred::Cmp(op, a, b) => {
                let av = a.eval_exact(b_len, x, y)?;
                let bv = b.eval_exact(b_len, x, y)?;
                Some(match *op {
                    "<" => av < bv,
                    "<=" => av <= bv,
                    ">" => av > bv,
                    ">=" => av >= bv,
                    "==" => av == bv,
                    "!=" => av != bv,
                    _ => unreachable!(),
                })
            }
            ReqPred::Not(p) => Some(!p.eval_exact(b_len, x, y)?),
            ReqPred::And(a, b) => {
                let av = a.eval_exact(b_len, x, y)?;
                if !av { Some(false) } else { b.eval_exact(b_len, x, y) }
            }
            ReqPred::Or(a, b) => {
                let av = a.eval_exact(b_len, x, y)?;
                if av { Some(true) } else { b.eval_exact(b_len, x, y) }
            }
        }
    }
}

struct DetRng(u64);
impl DetRng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn pick(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

fn gen_term(rng: &mut DetRng, depth: usize) -> ReqTerm {
    if depth == 0 {
        return match rng.pick(6) {
            0 => ReqTerm::X,
            1 => ReqTerm::Y,
            2 => ReqTerm::BLen,
            3 => ReqTerm::Const(0),
            4 => ReqTerm::Const(1),
            _ => ReqTerm::Const([2, 3, 4, 7, 15, 64][rng.pick(6)]),
        };
    }
    match rng.pick(13) {
        0 => ReqTerm::Add(Box::new(gen_term(rng, depth - 1)), Box::new(gen_term(rng, depth - 1))),
        1 => ReqTerm::Sub(Box::new(gen_term(rng, depth - 1)), Box::new(gen_term(rng, depth - 1))),
        2 => ReqTerm::Mul(Box::new(gen_term(rng, depth - 1)), Box::new(gen_term(rng, depth - 1))),
        3 => ReqTerm::Div(Box::new(gen_term(rng, depth - 1)), Box::new(gen_term(rng, depth - 1))),
        4 => ReqTerm::Mod(Box::new(gen_term(rng, depth - 1)), Box::new(gen_term(rng, depth - 1))),
        5 => ReqTerm::Min(Box::new(gen_term(rng, depth - 1)), Box::new(gen_term(rng, depth - 1))),
        6 => ReqTerm::Max(Box::new(gen_term(rng, depth - 1)), Box::new(gen_term(rng, depth - 1))),
        7 => ReqTerm::Shl(Box::new(gen_term(rng, depth - 1)), Box::new(gen_term(rng, 0))),
        8 => ReqTerm::Shr(Box::new(gen_term(rng, depth - 1)), Box::new(gen_term(rng, 0))),
        9 => ReqTerm::BitAnd(Box::new(gen_term(rng, depth - 1)), Box::new(gen_term(rng, depth - 1))),
        10 => ReqTerm::CastU32ToU64(Box::new(gen_term(rng, depth - 1))),
        11 => ReqTerm::CastU8ToU64(Box::new(gen_term(rng, depth - 1))),
        _ => ReqTerm::CastI64ToU64(Box::new(gen_term(rng, depth - 1))),
    }
}

fn gen_pred(rng: &mut DetRng, depth: usize) -> ReqPred {
    if depth == 0 {
        let ops = ["<", "<=", ">", ">=", "==", "!="];
        let op = ops[rng.pick(ops.len())];
        return ReqPred::Cmp(op, gen_term(rng, 2), gen_term(rng, 1));
    }
    match rng.pick(4) {
        0 => ReqPred::Not(Box::new(gen_pred(rng, depth - 1))),
        1 => ReqPred::And(Box::new(gen_pred(rng, depth - 1)), Box::new(gen_pred(rng, depth - 1))),
        2 => ReqPred::Or(Box::new(gen_pred(rng, depth - 1)), Box::new(gen_pred(rng, depth - 1))),
        _ => {
            let ops = ["<", "<=", ">", ">=", "==", "!="];
            ReqPred::Cmp(ops[rng.pick(ops.len())], gen_term(rng, 2), gen_term(rng, 1))
        }
    }
}

#[test]
fn item1_random_requires_differential_exact_arithmetic_all_targets() {
    let d = tmp_dir("rand_req");
    let mut rng = DetRng(0x517cc1b727220a95);

    // 20 generated random clauses covering +, -, *, /, %, casts, min, max, <<, >>, &, !, &&, ||
    // First 4 deterministic multi-operator stress clauses guaranteeing every single operator is hit:
    let mut preds: Vec<ReqPred> = vec![
        ReqPred::And(
            Box::new(ReqPred::Cmp(
                "<=",
                ReqTerm::Max(Box::new(ReqTerm::Add(Box::new(ReqTerm::X), Box::new(ReqTerm::Const(1)))), Box::new(ReqTerm::Const(1))),
                ReqTerm::BLen,
            )),
            Box::new(ReqPred::Cmp(
                ">=",
                ReqTerm::CastU32ToU64(Box::new(ReqTerm::Sub(Box::new(ReqTerm::BLen), Box::new(ReqTerm::X)))),
                ReqTerm::Const(1),
            )),
        ),
        ReqPred::Not(Box::new(ReqPred::Cmp(
            ">",
            ReqTerm::Shr(Box::new(ReqTerm::Add(Box::new(ReqTerm::X), Box::new(ReqTerm::Const(4)))), Box::new(ReqTerm::Const(2))),
            ReqTerm::BitAnd(Box::new(ReqTerm::Y), Box::new(ReqTerm::Const(7))),
        ))),
        ReqPred::Or(
            Box::new(ReqPred::Cmp(
                "==",
                ReqTerm::Mod(Box::new(ReqTerm::Mul(Box::new(ReqTerm::X), Box::new(ReqTerm::Const(3)))), Box::new(ReqTerm::Y)),
                ReqTerm::Const(0),
            )),
            Box::new(ReqPred::Cmp(
                "<=",
                ReqTerm::Shl(Box::new(ReqTerm::CastU8ToU64(Box::new(ReqTerm::X))), Box::new(ReqTerm::Const(1))),
                ReqTerm::Min(Box::new(ReqTerm::Y), Box::new(ReqTerm::BLen)),
            )),
        ),
        ReqPred::Cmp(
            "<=",
            ReqTerm::Div(Box::new(ReqTerm::CastI64ToU64(Box::new(ReqTerm::X))), Box::new(ReqTerm::Y)),
            ReqTerm::BLen,
        ),
    ];
    for _ in 0..16 {
        preds.push(gen_pred(&mut rng, 1));
    }

    let b_len: u64 = 4;
    let boundary_vals: &[u64] = &[
        0,
        1,
        2,
        4,
        5,
        255,
        256,
        (u32::MAX as u64) - 1,
        u32::MAX as u64,
        (u32::MAX as u64) + 1,
        i64::MAX as u64,
        (i64::MAX as u64) + 1,
        u64::MAX - 4,
        u64::MAX - 1,
        u64::MAX,
    ];

    // 1. WASM32 exhaustive test: ALL 20 functions x ALL 15*15 = 225 pairs = 4,500 exact checks in <0.5s!
    let mut wasm_src = String::new();
    for (fi, p) in preds.iter().enumerate() {
        wasm_src.push_str(&format!(
            "@export\npub fn f{fi}(b: Slice<u64>, x: u64, y: u64) -> u64\n  requires {}\n{{ 12345 }}\n\n",
            p.render()
        ));
    }
    let wasm_fl = d.join("rand_wasm.fl");
    std::fs::write(&wasm_fl, &wasm_src).unwrap();
    if Command::new("node").arg("--version").output().is_ok_and(|o| o.status.success()) {
        let js_base = d.join("rand_js");
        let bld = run_flint(&[
            "build",
            "--no-cache",
            "--target",
            "wasm32",
            "--emit",
            "js",
            "-o",
            js_base.to_str().unwrap(),
            wasm_fl.to_str().unwrap(),
        ]);
        assert!(
            bld.status.success(),
            "wasm32 build failed for generated requires:\n{}",
            String::from_utf8_lossy(&bld.stderr)
        );
        let mut cases_js = String::from("[\n");
        for (fi, p) in preds.iter().enumerate() {
            for &x in boundary_vals {
                for &y in boundary_vals {
                    let want_ok = p.eval_exact(b_len, x, y) == Some(true);
                    cases_js.push_str(&format!("[{fi}, {x}n, {y}n, {}],\n", if want_ok { "true" } else { "false" }));
                }
            }
        }
        cases_js.push(']');
        let mjs = d.join("rand_js.mjs");
        let runner = d.join("run_wasm.mjs");
        std::fs::write(
            &runner,
            format!(
                "import * as m from {:?};\nconst b = new BigUint64Array([10n, 20n, 30n, 40n]);\nconst cases = {cases_js};\nlet checked = 0;\nfor (const [fi, x, y, wantOk] of cases) {{\n  const fn = m['f' + fi];\n  let gotOk = false;\n  try {{ const r = fn(b, x, y); gotOk = (r === 12345n); }} catch (e) {{ gotOk = false; }}\n  if (gotOk !== wantOk) {{\n    console.error(`MISMATCH f${{fi}}(${{x}}, ${{y}}): gotOk=${{gotOk}} wantOk=${{wantOk}}`);\n    process.exit(1);\n  }}\n  checked++;\n}}\nconsole.log('WASM_OK', checked);\n",
                mjs.to_str().unwrap()
            ),
        )
        .unwrap();
        let out = Command::new("node").arg(&runner).output().unwrap();
        assert!(
            out.status.success(),
            "WASM32 differential check failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // 2. Native ARM64 + x86-64 Linux driver: selects `(fn_id, case_id)` via CLI arg index
    // Build a compact diverse set of 60 (fn_id, x, y) cases covering BOTH true and false/overflow on every fn!
    let mut native_cases: Vec<(usize, u64, u64, bool)> = Vec::new();
    for (fi, p) in preds.iter().enumerate() {
        let mut added_true = 0;
        let mut added_false = 0;
        for &x in boundary_vals {
            for &y in boundary_vals {
                let want = p.eval_exact(b_len, x, y) == Some(true);
                if want && added_true < 2 {
                    native_cases.push((fi, x, y, true));
                    added_true += 1;
                } else if !want && added_false < 2 && (x >= u32::MAX as u64 || y == 0 || x == 5) {
                    native_cases.push((fi, x, y, false));
                    added_false += 1;
                }
            }
        }
    }

    let mut nat_src = String::from("use \"std/env.fl\"\n\n");
    for (fi, p) in preds.iter().enumerate() {
        nat_src.push_str(&format!(
            "@noinline\nfn f{fi}(b: Slice<u64>, x: u64, y: u64) -> u64\n  requires {}\n{{ 12345 }}\n\n",
            p.render()
        ));
    }
    nat_src.push_str(
        r#"
fn parse_u64(s: Slice<u8>) -> u64 {
  let mut acc: u64 = 0
  let mut i: usize = 0
  while i < s.len {
    let c = s[i]
    if c >= 48 && c <= 57 { acc = acc * 10 + ((c - 48) as u64) }
    i = i + 1
  }
  acc
}

fn main() with { Fs, Alloc, Env, Ffi } {
  let mut b = Buf<u64>::new()
  b.push(10); b.push(20); b.push(30); b.push(40)
  let s = b.as_slice()
  let mut fi: u64 = 0
  let mut x: u64 = 0
  let mut y: u64 = 0
  if let Some(a1) = args_get(1) { fi = parse_u64(a1.as_slice()); a1.free() }
  if let Some(a2) = args_get(2) { x = parse_u64(a2.as_slice()); a2.free() }
  if let Some(a3) = args_get(3) { y = parse_u64(a3.as_slice()); a3.free() }
  let mut r: u64 = 0
"#,
    );
    for fi in 0..preds.len() {
        nat_src.push_str(&format!("  if fi == {fi} {{ r = f{fi}(s, x, y) }}\n"));
    }
    nat_src.push_str("  Fs.print_u64(r)\n  b.free()\n}\n");

    let nat_fl = d.join("rand_nat.fl");
    std::fs::write(&nat_fl, &nat_src).unwrap();

    // 2a. Native build & run every case
    let nat_bin = d.join("rand_nat_bin");
    let bld_nat = run_flint(&[
        "build",
        "--no-cache",
        "-o",
        nat_bin.to_str().unwrap(),
        nat_fl.to_str().unwrap(),
    ]);
    assert!(
        bld_nat.status.success(),
        "native build failed:\n{}",
        String::from_utf8_lossy(&bld_nat.stderr)
    );
    for (ci, &(fi, x, y, want_ok)) in native_cases.iter().enumerate() {
        let run = Command::new(&nat_bin)
            .args([fi.to_string(), x.to_string(), y.to_string()])
            .output()
            .unwrap();
        let got_ok = run.status.success() && String::from_utf8_lossy(&run.stdout).trim() == "12345";
        assert_eq!(
            got_ok, want_ok,
            "NATIVE MISMATCH case {ci} f{fi}({x}, {y}): got_ok={got_ok} want_ok={want_ok} status={:?} stdout={:?}",
            run.status,
            String::from_utf8_lossy(&run.stdout)
        );
    }

    // 2b. x86-64 Linux ELF build + live execution (via Docker if daemon is running)
    let x64_bin = d.join("rand_x64_bin");
    let bld_x64 = run_flint(&[
        "build",
        "--no-cache",
        "--target",
        "x86_64-linux",
        "-o",
        x64_bin.to_str().unwrap(),
        nat_fl.to_str().unwrap(),
    ]);
    assert!(
        bld_x64.status.success(),
        "x86-64 Linux build failed:\n{}",
        String::from_utf8_lossy(&bld_x64.stderr)
    );
    let elf_bytes = std::fs::read(&x64_bin).unwrap();
    assert!(elf_bytes.len() > 64 && &elf_bytes[0..4] == b"\x7fELF", "invalid x86-64 ELF");

    let docker_up = Command::new("docker")
        .arg("info")
        .output()
        .is_ok_and(|o| o.status.success());
    if docker_up {
        let mut sh = String::from("set -u\n");
        for (ci, &(fi, x, y, want_ok)) in native_cases.iter().enumerate() {
            if want_ok {
                sh.push_str(&format!(
                    "out=$(/work/rand_x64_bin {fi} {x} {y} 2>/dev/null); rc=$?; if [ $rc -ne 0 ] || [ \"$out\" != \"12345\" ]; then echo \"X64_MISMATCH_TRUE {ci} f{fi}({x},{y}) rc=$rc out=$out\"; exit 1; fi\n"
                ));
            } else {
                sh.push_str(&format!(
                    "out=$(/work/rand_x64_bin {fi} {x} {y} 2>/dev/null); rc=$?; if [ $rc -eq 0 ] || [ -n \"$out\" ]; then echo \"X64_MISMATCH_FALSE {ci} f{fi}({x},{y}) rc=$rc out=$out\"; exit 1; fi\n"
                ));
            }
        }
        sh.push_str("echo X64_OK\n");
        let sh_p = d.join("run_x64.sh");
        std::fs::write(&sh_p, sh).unwrap();
        let drun = Command::new("docker")
            .args([
                "run",
                "--rm",
                "--platform",
                "linux/amd64",
                "-v",
                &format!("{}:/work", d.to_str().unwrap()),
                "debian:bookworm-slim",
                "sh",
                "/work/run_x64.sh",
            ])
            .output()
            .unwrap();
        assert!(
            drun.status.success(),
            "x86-64 Linux live differential check failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&drun.stdout),
            String::from_utf8_lossy(&drun.stderr)
        );
    }

    let _ = std::fs::remove_dir_all(&d);
}
