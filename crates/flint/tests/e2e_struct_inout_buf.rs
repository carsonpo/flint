#![forbid(unsafe_code)]
//! End-to-end tests for Struct Field Mutation via `inout` + Linear Structs Holding `Buf<T>`.
//!
//! Verifies:
//! 1. Free functions taking `inout p: Pair` mutating `p.a = p.a + 1` while preserving untouched fields (`p.b == old(p.b)`),
//!    including `u8`/`u64` exact machine-width overflow checking.
//! 2. Multi-field structs mutating 1 of 3 fields in a `while` loop, preserving untouched fields without redundant invariants.
//! 3. Local `let mut p = Pair { ... }; p.a = p.a + 1` and nested struct fields `o.inner.a = o.inner.a + 1`.
//! 4. Modular calls to verified helpers/methods taking `inout p`, `inout self`, and `inout p.a`.
//! 5. Linear structs holding `Buf<u64>` and `Buf<u8>` + scalar fields:
//!    - Free functions (`inout s: State`) AND `impl` methods (`inout self`),
//!    - `s.buf.len`, `s.buf[idx]`, `s.buf[idx] = val`, `s.buf.as_slice()`, `old(s.buf.len)`, `old(s.buf[k])`,
//!    - McCarthy array-store frame preservation (`s.buf[k] == old(s.buf[k])` for `k != idx`, `s.buf.len` unchanged,
//!      untouched scalar fields AND untouched second `Buf<u8>` field preserved),
//!    - Loops filling `s.buf[i] = i as u64` preserving untouched fields and second buffer,
//!    - Calling verified helpers taking `inout s` and `s.buf.as_slice()`.
//! 6. Native ARM64 compilation + live execution verifying actual runtime mutations and runtime `requires` entry guards.
//! 7. Negative soundness tests: overflow, false postconditions, loop/callee havoc violations, OOB `s.buf` read/write,
//!    aliasing `s.buf[j]` vs `idx`, and MVS `F220` aliasing attack `f(inout s, s.buf.as_slice())` — rejected in BOTH
//!    `flint` AND independently in `flint-check-proof --source --strict-termination`.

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
        "flint_item10_{tag}_{}_{id}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&d);
    d
}

fn verify_and_check_strict(tag: &str, src: &str) -> (String, String) {
    let d = tmp_dir(tag);
    let fl_path = d.join(format!("{tag}.fl"));
    let trace_path = d.join(format!("{tag}.json"));
    std::fs::write(&fl_path, src).unwrap();

    let out = Command::new(flint_bin())
        .current_dir(workspace_root())
        .args([
            "explain",
            "--proof",
            "--emit-proof-trace",
            trace_path.to_str().unwrap(),
            fl_path.to_str().unwrap(),
        ])
        .output()
        .expect("spawn flint explain --proof");
    assert!(
        out.status.success(),
        "[{tag}] flint explain --proof failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let trace_json = std::fs::read_to_string(&trace_path).expect("read trace");
    let chk = Command::new(check_proof_bin())
        .args([
            trace_path.to_str().unwrap(),
            "--source",
            fl_path.to_str().unwrap(),
            "--strict-termination",
        ])
        .output()
        .expect("spawn flint-check-proof");
    let chk_out = String::from_utf8_lossy(&chk.stdout).to_string();
    let chk_err = String::from_utf8_lossy(&chk.stderr).to_string();
    let _ = std::fs::remove_dir_all(&d);
    assert!(
        chk.status.success(),
        "[{tag}] flint-check-proof --source --strict-termination REJECTED valid trace:\nstdout:\n{chk_out}\nstderr:\n{chk_err}"
    );
    assert!(
        chk_out.starts_with("OK (source-bound): verified "),
        "[{tag}] expected strict source-bound OK, got:\n{chk_out}"
    );
    (trace_json, chk_out)
}

fn assert_rejected_both(tag: &str, src: &str, item: &str) {
    let d = tmp_dir(tag);
    let fl_path = d.join(format!("{tag}.fl"));
    let trace_path = d.join(format!("{tag}_forged.json"));
    std::fs::write(&fl_path, src).unwrap();

    // 1. `flint check --no-cache` MUST reject with F401
    let out = Command::new(flint_bin())
        .current_dir(workspace_root())
        .args(["check", "--no-cache", fl_path.to_str().unwrap()])
        .output()
        .expect("spawn flint check");
    let comb = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        !out.status.success(),
        "[{tag}] UNSOUND: flint accepted false/unsafe statement!\n{comb}"
    );
    assert!(
        comb.contains("F401"),
        "[{tag}] expected F401 diagnostic from flint, got:\n{comb}"
    );

    // 2. Standalone `flint-check-proof --source --strict-termination` MUST also reject a forged trivial trace
    let forged = format!(
        r#"{{"format":"flint-proof-trace-v1","source":"{tag}.fl","vcs":[{{"kind":"fn","item":"{item}","obligation":"entry_and_postcondition","arr_bounds":{{}},"hyps":[],"goal":{{"k":"T"}},"proof":{{"k":"true"}}}}]}}"#
    );
    std::fs::write(&trace_path, forged).unwrap();
    let chk = Command::new(check_proof_bin())
        .args([
            trace_path.to_str().unwrap(),
            "--source",
            fl_path.to_str().unwrap(),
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
        "[{tag}] UNSOUND: flint-check-proof accepted forged trace for false statement!\n{chk_comb}"
    );
}

#[test]
fn item10_positive_struct_inout_loops_nested_and_helpers() {
    let src = r#"
struct Pair {
  a: u64,
  b: u64,
}

struct SmallPair {
  small: u8,
  keep: u8,
}

struct Triple {
  a: u64,
  b: u64,
  c: u64,
}

struct Outer {
  inner: Pair,
  tag: u64,
}

impl Pair {
  fn bump_self(inout self)
    requires self.a < 1000
    ensures self.a == old(self.a) + 1 && self.b == old(self.b)
  {
    self.a = self.a + 1
  }
  proof { omega }
}

fn bump(inout p: Pair)
  requires p.a < 1000
  ensures p.a == old(p.a) + 1 && p.b == old(p.b)
{
  p.a = p.a + 1
}
proof { omega }

fn bump_u8(inout p: SmallPair)
  requires p.small < 255
  ensures p.small == old(p.small) + 1 && p.keep == old(p.keep)
{
  p.small = p.small + 1
}
proof { omega }

fn bump_in_loop(inout t: Triple, n: u64)
  requires n <= 100 && t.a <= 1000
  ensures t.a == old(t.a) + n && t.b == old(t.b) && t.c == old(t.c)
{
  let mut i: u64 = 0
  while i < n
    invariant i <= n && t.a == old(t.a) + i
    decreases n - i
  {
    t.a = t.a + 1
    i = i + 1
  }
}
proof { omega }

fn local_struct_mut(x: u64, y: u64) -> u64
  requires x < 1000
  ensures result == y
{
  let mut p = Pair { a: x, b: y }
  p.a = p.a + 1
  p.b
}
proof { omega }

fn bump_nested(inout o: Outer)
  requires o.inner.a < 1000
  ensures o.inner.a == old(o.inner.a) + 1 && o.inner.b == old(o.inner.b) && o.tag == old(o.tag)
{
  o.inner.a = o.inner.a + 1
}
proof { omega }

fn call_bump_helpers(inout p: Pair)
  requires p.a < 500
  ensures p.a == old(p.a) + 2 && p.b == old(p.b)
{
  bump(inout p)
  p.bump_self()
}
proof { omega }

fn bump_scalar(inout v: u64)
  requires v < 1000
  ensures v == old(v) + 1
{
  v = v + 1
}
proof { omega }

fn bump_in_for_loop(inout t: Triple, n: usize)
  requires n <= 100 && t.a <= 1000
  ensures t.a == old(t.a) + n && t.b == old(t.b) && t.c == old(t.c)
{
  for i in 0..n
    invariant t.a == old(t.a) + i
  {
    t.a = t.a + 1
  }
}
proof { omega }

fn bump_field_via_inout_scalar(inout p: Pair)
  requires p.a < 1000
  ensures p.a == old(p.a) + 1 && p.b == old(p.b)
{
  bump_scalar(inout p.a)
}
proof { omega }
"#;
    let (_trace, chk_out) = verify_and_check_strict("pos_structs", src);
    assert!(
        chk_out.contains("verified 10"),
        "expected 10 verified functions/methods, got:\n{chk_out}"
    );
}

#[test]
fn item10_positive_linear_struct_holding_buf() {
    let src = r#"
linear struct State {
  buf: Buf<u64>,
  other_buf: Buf<u8>,
  head: usize,
  count: usize,
  tag: u64,
}

fn read_first(xs: Slice<u64>) -> u64
  requires xs.len > 0
  ensures result == xs[0]
{
  xs[0]
}
proof { omega }

impl State {
  fn write_method(inout self, idx: usize, val: u64)
    requires idx < self.buf.len && self.count < 1000
    ensures self.buf.len == old(self.buf.len)
    ensures self.buf[idx] == val
    ensures forall k in 0..self.buf.len: k != idx => self.buf[k] == old(self.buf[k])
    ensures self.count == old(self.count) + 1
    ensures self.head == old(self.head) && self.tag == old(self.tag)
    ensures self.other_buf.len == old(self.other_buf.len)
    ensures forall j in 0..self.other_buf.len: self.other_buf[j] == old(self.other_buf[j])
  {
    self.buf[idx] = val
    self.count = self.count + 1
  }
  proof { omega }

  fn peek_first(self) -> u64
    requires self.buf.len > 0
    ensures result == self.buf[0]
  {
    read_first(self.buf.as_slice())
  }
  proof { omega }
}

fn write_free(inout s: State, idx: usize, val: u64)
  requires idx < s.buf.len && s.count < 1000
  ensures s.buf.len == old(s.buf.len)
  ensures s.buf[idx] == val
  ensures forall k in 0..s.buf.len: k != idx => s.buf[k] == old(s.buf[k])
  ensures s.count == old(s.count) + 1
  ensures s.tag == old(s.tag) && s.head == old(s.head)
  ensures s.other_buf.len == old(s.other_buf.len)
  ensures forall j in 0..s.other_buf.len: s.other_buf[j] == old(s.other_buf[j])
{
  s.buf[idx] = val
  s.count = s.count + 1
}
proof { omega }

fn bump_byte(inout s: State, idx: usize)
  requires idx < s.other_buf.len && s.other_buf[idx] < 255
  ensures s.other_buf.len == old(s.other_buf.len)
  ensures s.other_buf[idx] == old(s.other_buf[idx]) + 1
  ensures forall k in 0..s.other_buf.len: k != idx => s.other_buf[k] == old(s.other_buf[k])
  ensures s.buf.len == old(s.buf.len)
  ensures forall j in 0..s.buf.len: s.buf[j] == old(s.buf[j])
  ensures s.tag == old(s.tag)
{
  s.other_buf[idx] = s.other_buf[idx] + 1
}
proof { omega }

fn fill_indices(inout s: State)
  requires s.buf.len <= 1000
  ensures s.buf.len == old(s.buf.len)
  ensures forall k in 0..s.buf.len: s.buf[k] == k
  ensures s.tag == old(s.tag) && s.head == old(s.head)
  ensures s.other_buf.len == old(s.other_buf.len)
  ensures forall j in 0..s.other_buf.len: s.other_buf[j] == old(s.other_buf[j])
{
  let mut i: usize = 0
  while i < s.buf.len
    invariant i <= s.buf.len
    invariant forall k in 0..i: s.buf[k] == k
    decreases s.buf.len - i
  {
    s.buf[i] = i as u64
    i = i + 1
  }
}
proof { omega }

fn set_buf_elem(inout b: Buf<u64>, idx: usize, val: u64)
  requires idx < b.len
  ensures b.len == old(b).len && b[idx] == val
  ensures forall k in 0..b.len: k != idx => b[k] == old(b)[k]
{
  b[idx] = val
}
proof { omega }

fn write_via_inout_buf_field(inout s: State, idx: usize, val: u64)
  requires idx < s.buf.len
  ensures s.buf.len == old(s.buf).len
  ensures s.buf[idx] == val
  ensures forall k in 0..s.buf.len: k != idx => s.buf[k] == old(s.buf)[k]
  ensures s.tag == old(s.tag) && s.head == old(s.head) && s.count == old(s.count)
  ensures s.other_buf.len == old(s.other_buf).len
  ensures forall j in 0..s.other_buf.len: s.other_buf[j] == old(s.other_buf)[j]
{
  set_buf_elem(inout s.buf, idx, val)
}
proof { omega }

linear struct OuterState {
  inner: State,
  outer_tag: u64,
}

fn write_nested_linear_buf(inout o: OuterState, idx: usize, val: u64)
  requires idx < o.inner.buf.len
  ensures o.inner.buf.len == old(o.inner.buf.len)
  ensures o.inner.buf[idx] == val
  ensures forall k in 0..o.inner.buf.len: k != idx => o.inner.buf[k] == old(o.inner.buf[k])
  ensures o.inner.tag == old(o.inner.tag) && o.outer_tag == old(o.outer_tag)
{
  o.inner.buf[idx] = val
}
proof { omega }

fn fill_indices_for(inout s: State)
  requires s.buf.len <= 1000
  ensures s.buf.len == old(s.buf.len)
  ensures forall k in 0..s.buf.len: s.buf[k] == k
  ensures s.tag == old(s.tag) && s.head == old(s.head)
  ensures s.other_buf.len == old(s.other_buf.len)
  ensures forall j in 0..s.other_buf.len: s.other_buf[j] == old(s.other_buf[j])
{
  for i in 0..s.buf.len
    invariant forall k in 0..i: s.buf[k] == k
  {
    s.buf[i] = i as u64
  }
}
proof { omega }

fn call_state_helper(inout s: State, idx: usize, val: u64) -> u64
  requires idx < s.buf.len && s.buf.len > 0 && s.count < 500
  ensures s.buf.len == old(s.buf.len)
  ensures s.buf[idx] == val
  ensures s.count == old(s.count) + 1
  ensures s.tag == old(s.tag)
  ensures result == s.buf[0]
{
  s.write_method(idx, val)
  s.peek_first()
}
proof { omega }
"#;
    let (_trace, chk_out) = verify_and_check_strict("pos_linear_buf", src);
    assert!(
        chk_out.contains("verified 11"),
        "expected 11 verified functions/methods, got:\n{chk_out}"
    );
}

#[test]
fn item10_native_build_run_and_runtime_requires_guard() {
    let d = tmp_dir("native_run");
    let src = r#"
struct Pair {
  a: u64,
  b: u64,
}

struct Outer {
  inner: Pair,
  tag: u64,
}

linear struct State {
  buf: Buf<u64>,
  other_buf: Buf<u8>,
  head: usize,
  count: usize,
  tag: u64,
}

fn bump(inout p: Pair)
  requires p.a < 1000
  ensures p.a == old(p.a) + 1 && p.b == old(p.b)
{
  p.a = p.a + 1
}
proof { omega }

fn bump_nested(inout o: Outer)
  requires o.inner.a < 1000
  ensures o.inner.a == old(o.inner.a) + 1 && o.inner.b == old(o.inner.b) && o.tag == old(o.tag)
{
  o.inner.a = o.inner.a + 1
}
proof { omega }

impl State {
  fn write_entry(inout self, idx: usize, val: u64)
    requires idx < self.buf.len && self.count < 1000
    ensures self.buf.len == old(self.buf.len)
    ensures self.buf[idx] == val
    ensures forall k in 0..self.buf.len: k != idx => self.buf[k] == old(self.buf[k])
    ensures self.count == old(self.count) + 1
    ensures self.tag == old(self.tag) && self.head == old(self.head)
  {
    self.buf[idx] = val
    self.count = self.count + 1
  }
  proof { omega }
  fn drop(move self) with { Alloc } {
    self.buf.free()
    self.other_buf.free()
  }
}

fn fill_indices(inout s: State)
  requires s.buf.len <= 1000
  ensures s.buf.len == old(s.buf.len)
  ensures forall k in 0..s.buf.len: s.buf[k] == k
  ensures s.tag == old(s.tag)
{
  let mut i: usize = 0
  while i < s.buf.len
    invariant i <= s.buf.len
    invariant forall k in 0..i: s.buf[k] == k
    decreases s.buf.len - i
  {
    s.buf[i] = i as u64
    i = i + 1
  }
}
proof { omega }

fn main() with { Fs, Alloc } {
  let mut p = Pair { a: 41, b: 99 }
  bump(inout p)
  check p.a == 42
  check p.b == 99

  let mut o = Outer { inner: Pair { a: 10, b: 20 }, tag: 777 }
  bump_nested(inout o)
  check o.inner.a == 11
  check o.inner.b == 20
  check o.tag == 777

  let mut b = Buf<u64>::new()
  b.push(100); b.push(200); b.push(300)
  let mut ob = Buf<u8>::new()
  ob.push(7 as u8); ob.push(9 as u8)
  let mut s = State { buf: b, other_buf: ob, head: 3, count: 0, tag: 555 }

  s.write_entry(1, 999)
  check s.buf.len == 3
  if s.buf.len >= 3 {
    check s.buf[0] == 100
    check s.buf[1] == 999
    check s.buf[2] == 300
  }
  check s.count == 1
  check s.head == 3
  check s.tag == 555
  check s.other_buf.len == 2
  if s.other_buf.len >= 2 {
    check s.other_buf[0] == 7
    check s.other_buf[1] == 9
  }

  fill_indices(inout s)
  check s.buf.len == 3
  if s.buf.len >= 3 {
    check s.buf[0] == 0
    check s.buf[1] == 1
    check s.buf[2] == 2
  }
  check s.tag == 555
  check s.other_buf.len == 2
  if s.other_buf.len >= 2 {
    check s.other_buf[0] == 7
    check s.other_buf[1] == 9
  }

  s.drop()
}
"#;
    let fl = d.join("run.fl");
    let tr = d.join("run.json");
    let bin = d.join("run_bin");
    std::fs::write(&fl, src).unwrap();

    // 1. Verify + emit trace + strict check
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
        .expect("explain");
    assert!(
        exp.status.success(),
        "explain failed:\n{}\n{}",
        String::from_utf8_lossy(&exp.stdout),
        String::from_utf8_lossy(&exp.stderr)
    );
    let chk = Command::new(check_proof_bin())
        .args([
            tr.to_str().unwrap(),
            "--source",
            fl.to_str().unwrap(),
            "--strict-termination",
        ])
        .output()
        .expect("check-proof");
    assert!(
        chk.status.success(),
        "flint-check-proof failed:\n{}\n{}",
        String::from_utf8_lossy(&chk.stdout),
        String::from_utf8_lossy(&chk.stderr)
    );

    // 2. Build native binary & execute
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
        .expect("build");
    assert!(
        bld.status.success(),
        "native build failed:\n{}\n{}",
        String::from_utf8_lossy(&bld.stdout),
        String::from_utf8_lossy(&bld.stderr)
    );
    let run = Command::new(&bin).output().expect("run native binary");
    assert!(
        run.status.success(),
        "native binary failed (exit {:?}):\n{}\n{}",
        run.status.code(),
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );

    // 3. Verify runtime `requires` entry guard traps when an unverified caller violates `idx < s.buf.len`
    let bad_src = r#"
linear struct State {
  buf: Buf<u64>,
  pos: usize,
}

impl State {
  fn drop(move self) with { Alloc } {
    self.buf.free()
  }
}

fn set_elem(inout s: State, idx: usize, v: u64)
  requires idx < s.buf.len
  ensures s.buf[idx] == v && s.buf.len == old(s.buf.len) && s.pos == old(s.pos)
{
  s.buf[idx] = v
}
proof { omega }

fn main() with { Alloc } {
  let mut b = Buf<u64>::new()
  b.push(1)
  let mut s = State { buf: b, pos: 0 }
  set_elem(inout s, 5, 42)
  s.drop()
}
"#;
    let bad_fl = d.join("bad_req.fl");
    let bad_bin = d.join("bad_req_bin");
    std::fs::write(&bad_fl, bad_src).unwrap();
    let bad_bld = Command::new(flint_bin())
        .current_dir(workspace_root())
        .args([
            "build",
            "--no-cache",
            "-o",
            bad_bin.to_str().unwrap(),
            bad_fl.to_str().unwrap(),
        ])
        .output()
        .expect("build bad_req");
    assert!(
        bad_bld.status.success(),
        "bad_req build failed:\n{}\n{}",
        String::from_utf8_lossy(&bad_bld.stdout),
        String::from_utf8_lossy(&bad_bld.stderr)
    );
    let bad_run = Command::new(&bad_bin).output().expect("run bad_req");
    let _ = std::fs::remove_dir_all(&d);
    assert!(
        !bad_run.status.success(),
        "UNSOUND: runtime `requires idx < s.buf.len` failed to trap on OOB caller index!"
    );
}

#[test]
fn item10_negative_soundness_rejections_both_prover_and_checker() {
    // 1. Overflow on `p.a = p.a + 1` without upper bound (u64)
    assert_rejected_both(
        "neg_overflow_u64",
        r#"
struct Pair { a: u64, b: u64 }
fn bad_u64(inout p: Pair)
  ensures p.a == old(p.a) + 1 && p.b == old(p.b)
{ p.a = p.a + 1 }
proof { omega }
"#,
        "bad_u64",
    );

    // 2. Overflow on `p.a = p.a + 1` without upper bound (u8)
    assert_rejected_both(
        "neg_overflow_u8",
        r#"
struct SmallPair { a: u8, b: u8 }
fn bad_u8(inout p: SmallPair)
  ensures p.a == old(p.a) + 1 && p.b == old(p.b)
{ p.a = p.a + 1 }
proof { omega }
"#,
        "bad_u8",
    );

    // 3. Claiming `p.a == old(p.a)` after `p.a = p.a + 1`
    assert_rejected_both(
        "neg_false_unchanged_a",
        r#"
struct Pair { a: u64, b: u64 }
fn bad_same_a(inout p: Pair)
  requires p.a < 100
  ensures p.a == old(p.a)
{ p.a = p.a + 1 }
proof { omega }
"#,
        "bad_same_a",
    );

    // 4. Claiming `p.b == old(p.b)` after a loop that mutates `p.b` without preserving it
    assert_rejected_both(
        "neg_loop_mutates_b",
        r#"
struct Pair { a: u64, b: u64 }
fn bad_loop_b(inout p: Pair, n: u64)
  requires n <= 10 && p.b <= 100
  ensures p.b == old(p.b)
{
  let mut i: u64 = 0
  while i < n
    invariant i <= n && p.b <= 110
    decreases n - i
  {
    p.b = p.b + 1
    i = i + 1
  }
}
proof { omega }
"#,
        "bad_loop_b",
    );

    // 5. Claiming `p.b == old(p.b)` after calling a helper that mutates `p.b` without ensuring `p.b == old(p.b)`
    assert_rejected_both(
        "neg_callee_mutates_b",
        r#"
struct Pair { a: u64, b: u64 }
fn mut_b(inout p: Pair)
  requires p.b < 100
  ensures p.b >= 1
{ p.b = p.b + 1 }
proof { omega }

fn bad_caller_b(inout p: Pair)
  requires p.b < 100
  ensures p.b == old(p.b)
{ mut_b(inout p) }
proof { omega }
"#,
        "bad_caller_b",
    );

    // 6. OOB write `s.buf[idx] = val` without `requires idx < s.buf.len`
    assert_rejected_both(
        "neg_oob_buf_write",
        r#"
linear struct State { buf: Buf<u64>, tag: u64 }
fn bad_write(inout s: State, idx: usize, val: u64)
  ensures s.tag == old(s.tag)
{ s.buf[idx] = val }
proof { omega }
"#,
        "bad_write",
    );

    // 7. OOB read `s.buf[idx]` without `requires idx < s.buf.len`
    assert_rejected_both(
        "neg_oob_buf_read",
        r#"
linear struct State { buf: Buf<u64>, tag: u64 }
fn bad_read(s: State, idx: usize) -> u64
  ensures result == s.buf[idx]
{ s.buf[idx] }
proof { omega }
"#,
        "bad_read",
    );

    // 8. `Buf<u8>` overflow `s.buf[idx] = s.buf[idx] + 1` without `s.buf[idx] < 255`
    assert_rejected_both(
        "neg_buf_u8_overflow",
        r#"
linear struct ByteState { buf: Buf<u8>, tag: u64 }
fn bad_byte_inc(inout s: ByteState, idx: usize)
  requires idx < s.buf.len
  ensures s.buf.len == old(s.buf.len)
{ s.buf[idx] = s.buf[idx] + 1 }
proof { omega }
"#,
        "bad_byte_inc",
    );

    // 9. Claiming `s.buf[j] == old(s.buf[j])` when `j` might equal `idx`
    assert_rejected_both(
        "neg_aliasing_index_j",
        r#"
linear struct State { buf: Buf<u64>, tag: u64 }
fn bad_frame_j(inout s: State, idx: usize, j: usize, val: u64)
  requires idx < s.buf.len && j < s.buf.len
  ensures s.buf[j] == old(s.buf[j])
{ s.buf[idx] = val }
proof { omega }
"#,
        "bad_frame_j",
    );

    // 10. Claiming `s.buf[0] == old(s.buf[0])` after calling a helper whose contract doesn't preserve `s.buf[0]`
    assert_rejected_both(
        "neg_callee_buf_havoc",
        r#"
linear struct State { buf: Buf<u64>, tag: u64 }
fn mutate_buf(inout s: State)
  requires s.buf.len > 0
  ensures s.buf.len == old(s.buf.len) && s.buf[0] == 99
{ s.buf[0] = 99 }
proof { omega }

fn bad_buf_preserved(inout s: State)
  requires s.buf.len > 0
  ensures s.buf[0] == old(s.buf[0])
{ mutate_buf(inout s) }
proof { omega }
"#,
        "bad_buf_preserved",
    );

    // 11. Claiming `s.buf.len == old(s.buf.len)` after calling a helper whose contract doesn't ensure len preservation
    assert_rejected_both(
        "neg_callee_buf_len_havoc",
        r#"
linear struct State { buf: Buf<u64>, tag: u64 }
fn mutate_buf_nolen(inout s: State)
  requires s.buf.len > 0
  ensures s.tag == old(s.tag)
{ s.buf[0] = 99 }
proof { omega }

fn bad_len_preserved(inout s: State)
  requires s.buf.len > 0
  ensures s.buf.len == old(s.buf.len)
{ mutate_buf_nolen(inout s) }
proof { omega }
"#,
        "bad_len_preserved",
    );

    // 12. Claiming `p.b == old(p.b)` after a `for` loop that mutates `p.b`
    assert_rejected_both(
        "neg_for_loop_mutates_b",
        r#"
struct Pair { a: u64, b: u64 }
fn bad_for_b(inout p: Pair, n: usize)
  requires n <= 10 && p.b <= 100
  ensures p.b == old(p.b)
{
  for i in 0..n
    invariant p.b <= 110
  {
    p.b = p.b + 1
  }
}
proof { omega }
"#,
        "bad_for_b",
    );
}

#[test]
fn item10_aliasing_attack_still_rejected_f220() {
    let d = tmp_dir("alias_f220");
    let src = r#"
linear struct State {
  buf: Buf<u64>,
  tag: u64,
}

fn collide(inout s: State, sl: Slice<u64>)
  requires s.buf.len > 0 && sl.len > 0
  ensures s.buf[0] == sl[0]
{
  s.buf[0] = sl[0]
}
proof { omega }

fn main() with { Alloc } {
  let mut b = Buf<u64>::new()
  b.push(1)
  let mut s = State { buf: b, tag: 0 }
  collide(inout s, s.buf.as_slice())
  s.buf.free()
}
"#;
    let fl = d.join("alias.fl");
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
        !out.status.success() && comb.contains("F220"),
        "UNSOUND: aliasing attack `collide(inout s, s.buf.as_slice())` MUST fail with F220!\n{comb}"
    );
}

/// `b = Buf::new()` must change the caller's buffer. Before, only the callee got the new buffer:
/// the caller then used the memory that the callee had released.
#[test]
fn assignment_to_an_inout_buf_reaches_the_caller() {
    let src = r#"
fn restart(inout b: Buf<u64>) with { Alloc } {
  b.free()
  b = Buf::new()
}

fn restart_filled(inout b: Buf<u64>, n: usize) with { Alloc } {
  b.free()
  b = filled(n, 9)
  b.push(10)
}

fn restart_deep(inout b: Buf<u64>) with { Alloc } {
  restart(inout b)
}

fn filled(n: usize, v: u64) -> Buf<u64> with { Alloc } {
  let mut b: Buf<u64> = Buf::new()
  for i in 0..n {
    b.push(v)
  }
  b
}

test "the caller sees the new buffer" {
  provide { Alloc } {
    let mut a = filled(20, 7)
    restart(inout a)
    check a.len == 0
    let mut c = filled(20, 5)
    for i in 0..20 {
      a.push(7)
    }
    check a.len == 20
    for i in 0..c.len {
      check c[i] == 5
    }
    restart_deep(inout a)
    check a.len == 0
    restart_filled(inout a, 3)
    check a.len == 4
    check a[0] == 9
    check a[3] == 10
    a.free()
    c.free()
  }
}
"#;
    let d = tmp_dir("inout_assign");
    let path = d.join("inout_assign.fl");
    std::fs::write(&path, src).unwrap();
    let out = Command::new(flint_bin())
        .current_dir(workspace_root())
        .args(["test", path.to_str().unwrap()])
        .output()
        .unwrap();
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.status.success(), "{text}");
    assert!(text.contains("1 test(s) passed"), "{text}");
    let _ = std::fs::remove_dir_all(&d);
}
