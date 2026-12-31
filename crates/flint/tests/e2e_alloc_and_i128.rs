#![forbid(unsafe_code)]
//! End-to-end tests:
//!   Part A: `Alloc` effect (`with { Alloc }`): `Buf<T>::new()`, `Buf<T>::with_cap(cap)`,
//!           `b.push(x)`, `b.pop()`, `b.free()`, returning owned `Buf<T>`, `len` and `old(...)`
//!           contents in contracts/invariants, and linear structs holding `Buf<T>` pushing `s.buf.push(x)`.
//!   Part B: First-class exact 128-bit `u128` / `i128` verification (wide 64x64 -> 128 mul,
//!           `u128` addition past `u64::MAX`, `i128` across `i64::MIN`/`i64::MAX`, checked
//!           narrowing casts, `Buf<u128>` with `push`, and fail-closed runtime `requires`).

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
        "flint_item14_{tag}_{}_{id}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&d);
    d
}

fn verify_check_build_and_run(tag: &str, src: &str) {
    let d = tmp_dir(tag);
    let fl = d.join(format!("{tag}.fl"));
    let tr = d.join(format!("{tag}.json"));
    let bin = d.join(format!("{tag}_bin"));
    std::fs::write(&fl, src).unwrap();

    // 1. Verify + emit proof trace
    let exp = Command::new(flint_bin())
        .current_dir(workspace_root())
        .args([
            "explain",
            "--proof",
            "--emit-proof-trace",
            tr.to_str().unwrap(),
            fl.to_str().unwrap(),
        ])
        .output()
        .expect("spawn flint explain --proof");
    assert!(
        exp.status.success(),
        "[{tag}] flint explain --proof failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&exp.stdout),
        String::from_utf8_lossy(&exp.stderr)
    );

    // 2. Independently check trace with strict source-binding & termination
    let chk = Command::new(check_proof_bin())
        .args([
            tr.to_str().unwrap(),
            "--source",
            fl.to_str().unwrap(),
            "--strict-termination",
        ])
        .output()
        .expect("spawn flint-check-proof");
    let chk_out = String::from_utf8_lossy(&chk.stdout).to_string();
    let chk_err = String::from_utf8_lossy(&chk.stderr).to_string();
    assert!(
        chk.status.success(),
        "[{tag}] flint-check-proof --source --strict-termination REJECTED valid trace:\nstdout:\n{chk_out}\nstderr:\n{chk_err}"
    );
    assert!(
        chk_out.starts_with("OK (source-bound): verified "),
        "[{tag}] expected strict source-bound OK, got:\n{chk_out}"
    );

    // 3. Build native binary and execute it!
    let bld = Command::new(flint_bin())
        .current_dir(workspace_root())
        .args([
            "build",
            "--no-cache",
            "-o",
            bin.to_str().unwrap(),
            fl.to_str().unwrap(),
        ])
        .output()
        .expect("spawn flint build");
    assert!(
        bld.status.success(),
        "[{tag}] flint build failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&bld.stdout),
        String::from_utf8_lossy(&bld.stderr)
    );

    let run = Command::new(&bin).output().expect("run compiled binary");
    let _ = std::fs::remove_dir_all(&d);
    assert!(
        run.status.success(),
        "[{tag}] compiled binary failed (status {:?}):\nstdout:\n{}\nstderr:\n{}",
        run.status,
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
}

fn assert_rejected_both(tag: &str, src: &str, kind: &str, item: &str, obligation: &str) {
    let d = tmp_dir(tag);
    let fl = d.join(format!("{tag}.fl"));
    let tr = d.join(format!("{tag}_forged.json"));
    std::fs::write(&fl, src).unwrap();

    // 1. `flint check --no-cache` MUST fail with F401
    let out = Command::new(flint_bin())
        .current_dir(workspace_root())
        .args(["check", "--no-cache", fl.to_str().unwrap()])
        .output()
        .expect("spawn flint check");
    let comb = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        !out.status.success(),
        "[{tag}] UNSOUND: flint accepted false/unsafe program!\n{comb}"
    );
    assert!(
        comb.contains("F401"),
        "[{tag}] expected F401 from flint, got:\n{comb}"
    );

    // 2. Standalone `flint-check-proof --source --strict-termination` MUST reject forged trace
    let forged = format!(
        r#"{{"format":"flint-proof-trace-v1","source":"{tag}.fl","vcs":[{{"kind":"{kind}","item":"{item}","obligation":"{obligation}","arr_bounds":{{}},"hyps":[],"goal":{{"k":"T"}},"proof":{{"k":"true"}}}}]}}"#
    );
    std::fs::write(&tr, forged).unwrap();
    let chk = Command::new(check_proof_bin())
        .args([
            tr.to_str().unwrap(),
            "--source",
            fl.to_str().unwrap(),
            "--strict-termination",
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
        "[{tag}] UNSOUND: flint-check-proof accepted forged trace!\n{chk_comb}"
    );
}

#[test]
fn item14_positive_alloc_push_append_clone_caller_and_linear_struct() {
    let src = r#"
linear struct Log {
  buf: Buf<u64>,
  tag: u64,
}

impl Log {
  fn drop(move self) with { Alloc } {
    self.buf.free()
  }
}

fn push_one(inout b: Buf<u64>, x: u64) with { Alloc }
  requires b.len < 1000000
  ensures b.len == old(b.len) + 1
  ensures b[old(b.len)] == x
  ensures forall k in 0..old(b.len): b[k] == old(b[k])
{
  b.push(x)
}
proof { omega }

fn push_then_pop(inout b: Buf<u64>, x: u64) -> u64 with { Alloc }
  requires b.len < 1000000
  ensures result == x
  ensures b.len == old(b.len)
  ensures forall k in 0..old(b.len): b[k] == old(b[k])
{
  b.push(x)
  let v: u64 = b.pop()
  v
}
proof { omega }

fn append_slice(inout dst: Buf<u64>, src: Slice<u64>) with { Alloc }
  requires dst.len <= 1000000 && src.len <= 1000000
  ensures dst.len == old(dst.len) + src.len
  ensures forall k in 0..old(dst.len): dst[k] == old(dst[k])
  ensures forall k in 0..src.len: dst[old(dst.len) + k] == src[k]
{
  let mut i: usize = 0
  while i < src.len
    invariant i <= src.len
    invariant dst.len == old(dst.len) + i
    invariant forall k in 0..old(dst.len): dst[k] == old(dst[k])
    invariant forall k in 0..i: dst[old(dst.len) + k] == src[k]
    decreases src.len - i
  {
    dst.push(src[i])
    i = i + 1
  }
}
proof { omega }

fn clone_doubled(src: Slice<u64>) -> Buf<u64> with { Alloc }
  requires src.len <= 1000000
  requires forall k in 0..src.len: src[k] <= 1000000000
  ensures result.len == src.len
  ensures forall k in 0..src.len: result[k] == src[k] * 2
{
  let mut out: Buf<u64> = Buf<u64>::new()
  let mut i: usize = 0
  while i < src.len
    invariant i <= src.len
    invariant out.len == i
    invariant forall k in 0..i: out[k] == src[k] * 2
    decreases src.len - i
  {
    out.push(src[i] * 2)
    i = i + 1
  }
  out
}
proof { omega }

fn clone_doubled_with_cap(src: Slice<u64>) -> Buf<u64> with { Alloc }
  requires src.len <= 1000000
  requires forall k in 0..src.len: src[k] <= 1000000000
  ensures result.len == src.len
  ensures forall k in 0..src.len: result[k] == src[k] * 2
{
  let mut out: Buf<u64> = Buf<u64>::with_cap(src.len)
  let mut i: usize = 0
  while i < src.len
    invariant i <= src.len
    invariant out.len == i
    invariant forall k in 0..i: out[k] == src[k] * 2
    decreases src.len - i
  {
    out.push(src[i] * 2)
    i = i + 1
  }
  out
}
proof { omega }

fn doubled_first_and_len(src: Slice<u64>) -> u64 with { Alloc }
  requires src.len >= 1 && src.len <= 1000000
  requires forall k in 0..src.len: src[k] <= 1000000000
  ensures result == src[0] * 2 + (src.len as u64)
{
  let out: Buf<u64> = clone_doubled(src)
  let ans: u64 = out[0] + (out.len as u64)
  out.free()
  ans
}
proof { omega }

fn log_push(inout s: Log, x: u64) with { Alloc }
  requires s.buf.len < 1000000
  ensures s.buf.len == old(s.buf.len) + 1
  ensures s.buf[old(s.buf.len)] == x
  ensures forall k in 0..old(s.buf.len): s.buf[k] == old(s.buf[k])
  ensures s.tag == old(s.tag)
{
  s.buf.push(x)
}
proof { omega }

fn log_push_pair(inout s: Log, x: u64, y: u64) with { Alloc }
  requires s.buf.len < 999999
  ensures s.buf.len == old(s.buf.len) + 2
  ensures s.buf[old(s.buf.len)] == x
  ensures s.buf[old(s.buf.len) + 1] == y
  ensures forall k in 0..old(s.buf.len): s.buf[k] == old(s.buf[k])
  ensures s.tag == old(s.tag)
{
  log_push(inout s, x)
  log_push(inout s, y)
}
proof { omega }

fn run_alloc_suite() -> u64 with { Alloc }
  ensures result == 1
{
  let mut a: Buf<u64> = Buf<u64>::new()
  push_one(inout a, 10)
  push_one(inout a, 20)
  check a.len == 2
  check a[0] == 10
  check a[1] == 20

  let popped: u64 = push_then_pop(inout a, 77)
  check popped == 77
  check a.len == 2
  check a[0] == 10
  check a[1] == 20

  let mut src_buf: Buf<u64> = Buf<u64>::new()
  src_buf.push(30)
  src_buf.push(40)
  src_buf.push(50)

  append_slice(inout a, src_buf.as_slice())
  check a.len == 5
  check a[0] == 10
  check a[1] == 20
  check a[2] == 30
  check a[3] == 40
  check a[4] == 50

  let d1: Buf<u64> = clone_doubled(src_buf.as_slice())
  check d1.len == 3
  check d1[0] == 60
  check d1[1] == 80
  check d1[2] == 100
  d1.free()

  let d2: Buf<u64> = clone_doubled_with_cap(src_buf.as_slice())
  check d2.len == 3
  check d2[2] == 100
  d2.free()

  let first_plus_len: u64 = doubled_first_and_len(src_buf.as_slice())
  check first_plus_len == 63

  a.free()
  src_buf.free()
  1
}
proof { omega }

fn main() with { Alloc } {
  let ok = run_alloc_suite()
  check ok == 1

  let mut lg: Log = Log { buf: Buf<u64>::new(), tag: 999 }
  log_push_pair(inout lg, 123, 456)
  check lg.buf.len == 2
  if lg.buf.len >= 2 {
    check lg.buf[0] == 123
    check lg.buf[1] == 456
  }
  check lg.tag == 999
  lg.drop()
}
"#;
    verify_check_build_and_run("item14_positive_alloc", src);
}

#[test]
fn item14_positive_u128_i128_and_buf_u128() {
    let src = r#"
fn mul_wide(a: u64, b: u64) -> u128
  ensures result == (a as u128) * (b as u128)
{
  (a as u128) * (b as u128)
}
proof { omega }

fn add_u128_over_u64(a: u128, b: u128) -> u128
  requires a == 18446744073709551615 && b == 1
  ensures result == 18446744073709551616
  ensures result > 18446744073709551615
{
  a + b
}
proof { omega }

fn sub_i64_wide(a: i64, b: i64) -> i128
  ensures result == (a as i128) - (b as i128)
{
  (a as i128) - (b as i128)
}
proof { omega }

fn narrow_u128_to_u64(x: u128) -> u64
  requires x <= 18446744073709551615
  ensures (result as u128) == x
{
  x as u64
}
proof { omega }

fn push_u128(inout b: Buf<u128>, x: u128) with { Alloc }
  requires b.len < 1000000
  ensures b.len == old(b.len) + 1
  ensures b[old(b.len)] == x
  ensures forall k in 0..old(b.len): b[k] == old(b[k])
{
  b.push(x)
}
proof { omega }

fn run_128_suite() -> u64 with { Alloc }
  ensures result == 1
{
  let max64: u64 = 18446744073709551615
  let p: u128 = mul_wide(max64, max64)
  check p > (max64 as u128)

  let over: u128 = add_u128_over_u64(18446744073709551615, 1)
  check over == 18446744073709551616

  let diff_pos: i128 = sub_i64_wide(9223372036854775807, -9223372036854775807)
  check diff_pos > 9223372036854775807

  let narrowed: u64 = narrow_u128_to_u64(123456789012345)
  check narrowed == 123456789012345

  let mut b: Buf<u128> = Buf<u128>::new()
  push_u128(inout b, over)
  push_u128(inout b, p)
  check b.len == 2
  check b[0] == 18446744073709551616
  check b[1] == p
  b.free()
  1
}
proof { omega }

fn main() with { Alloc } {
  let ok = run_128_suite()
  check ok == 1
}
"#;
    verify_check_build_and_run("item14_positive_128", src);
}

#[test]
fn item14_negative_alloc_and_i128_rejected_in_both() {
    // 1. push_one falsely claiming b.len == old(b.len)
    assert_rejected_both(
        "neg_push_false_len",
        r#"
fn push_one(inout b: Buf<u64>, x: u64) with { Alloc }
  requires b.len < 1000000
  ensures b.len == old(b.len)
{
  b.push(x)
}
proof { omega }
"#,
        "fn",
        "push_one",
        "entry_and_postcondition",
    );

    // 2. push_one falsely claiming b[old(b.len)] == x + 1
    assert_rejected_both(
        "neg_push_false_val",
        r#"
fn push_one(inout b: Buf<u64>, x: u64) with { Alloc }
  requires b.len < 1000000 && x < 1000000
  ensures b[old(b.len)] == x + 1
{
  b.push(x)
}
proof { omega }
"#,
        "fn",
        "push_one",
        "entry_and_postcondition",
    );

    // 3. Loop pushing to b without tracking b.len/old contents, falsely claiming b.len == old(b.len)
    assert_rejected_both(
        "neg_loop_push_havoc",
        r#"
fn bad_loop(inout b: Buf<u64>, n: usize) with { Alloc }
  requires b.len < 1000 && n <= 10
  ensures b.len == old(b.len)
{
  let mut i: usize = 0
  while i < n
    invariant i <= n
    invariant b.len <= 1000 + i
    decreases n - i
  {
    b.push(i as u64)
    i = i + 1
  }
}
proof { omega }
"#,
        "fn",
        "bad_loop",
        "entry_and_postcondition",
    );

    // 4. Non-Alloc effect (`with { Fs }`) on verified proof fn
    assert_rejected_both(
        "neg_non_alloc_effect",
        r#"
fn bad_fs(x: u64) -> u64 with { Fs }
  ensures result == x
{
  x
}
proof { omega }
"#,
        "fn",
        "bad_fs",
        "entry_and_postcondition",
    );

    // 5a. theorem t(x: u128) ensures x <= u64::MAX
    assert_rejected_both(
        "neg_u128_le_u64_max",
        "theorem t(x: u128) ensures x <= 18446744073709551615 { omega }\n",
        "theorem",
        "t",
        "goal",
    );

    // 5b. theorem t(x: u128) ensures x <= i128::MAX
    assert_rejected_both(
        "neg_u128_le_i128_max",
        "theorem t(x: u128) ensures x <= 170141183460469231731687303715884105727 { omega }\n",
        "theorem",
        "t",
        "goal",
    );

    // 6. Unbounded u128 addition a + b
    assert_rejected_both(
        "neg_u128_add_overflow",
        r#"
fn bad_add(a: u128, b: u128) -> u128
  ensures result == a + b
{
  a + b
}
proof { omega }
"#,
        "fn",
        "bad_add",
        "entry_and_postcondition",
    );

    // 7. Unbounded i128 negation 0 - x
    assert_rejected_both(
        "neg_i128_neg_overflow",
        r#"
fn bad_neg(x: i128) -> i128
  ensures result == 0 - x
{
  0 - x
}
proof { omega }
"#,
        "fn",
        "bad_neg",
        "entry_and_postcondition",
    );

    // 8. Unbounded narrowing cast x as u64 on x: u128
    assert_rejected_both(
        "neg_u128_narrow_cast",
        r#"
fn bad_cast(x: u128) -> u64
  ensures (result as u128) == x
{
  x as u64
}
proof { omega }
"#,
        "fn",
        "bad_cast",
        "entry_and_postcondition",
    );
}

#[test]
fn item14_negative_unproven_caller_u128_requires_fails_closed() {
    let d = tmp_dir("neg_u128_req_unproven");
    let fl = d.join("neg_u128_req_unproven.fl");
    let src = r#"
fn f(x: u128) -> u128
  requires x < 100
  ensures result == x + 1
{
  x + 1
}
proof { omega }

fn main() {
  let y: u128 = f(500)
  check y == 501
}
"#;
    std::fs::write(&fl, src).unwrap();

    let out = Command::new(flint_bin())
        .current_dir(workspace_root())
        .args(["check", "--no-cache", fl.to_str().unwrap()])
        .output()
        .expect("spawn flint check");
    let comb = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let _ = std::fs::remove_dir_all(&d);
    assert!(
        !out.status.success() && comb.contains("F401"),
        "UNSOUND: unproven caller calling u128-requires fn MUST fail closed with F401!\n{comb}"
    );
}
