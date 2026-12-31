//! End-to-end verification suite for:
//! 1. Safe in-place `b[i].method(...)`, `fn(inout b[i])`, `b[i].xs.push(...)`, and `self.entries[i].add(...)`
//!    on `Buf<Struct>` / `Buf<LinearStruct>` across reallocations (ZERO SIGSEGV, ZERO leaks).
//! 2. Compile-time MVS aliasing enforcement (`F220`) when indexed elements alias their root `Buf`
//!    (`b[0].bad(inout b)`, `b[0].read_and_mut(inout b)`, `two_mut(inout b[0], inout b)`, etc.).
//! 3. Arbitrary nested struct reads & writes (`a.b.c.d`, `prev.sp.file`, `self.entries[i].sp`,
//!    `self.entries[i].sp.line = 99`, `(*bx).sp.file`, `(*bx).sp.line = 55`).
//! 4. Indexed & nested enum fields (unit enums, multi-field payload enums, `Option<T>` with `if let`),
//!    plus `StrBuf` (`self.entries[i].msg.as_slice()`, `self.entries[i].msg.len()`) inside `Buf<Entry>`.
//!
//! Every positive test executes LIVE on ARM64 (macOS), LIVE on WASM32 (Node.js),
//! builds a Linux x86-64 ELF64 binary, and executes LIVE on the x86-64 host (x86-64 Linux) when reachable!

mod common;
use common::X86_HOST;
use flint_arm64::compile_ssa_arm64;
use flint_check::{check, check_for_target};
use flint_core::{SimdWidth, TargetConfig};
use flint_ir::lower_to_ssa_with_tests_for_target;
use flint_syntax::{load_program, parse, Program};
use flint_wasm::compile_wasm;
use flint_x86_64::compile_ssa_x86_64;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn hub_reachable() -> bool {
    static REACHABLE: OnceLock<bool> = OnceLock::new();
    *REACHABLE.get_or_init(|| {
        Command::new("ssh")
            .args(["-o", "ConnectTimeout=2", "-o", "BatchMode=yes", X86_HOST, "true"])
            .output()
            .is_ok_and(|o| o.status.success())
    })
}

fn run_program_all_backends(tag: &str, prog: &Program) {
    // 1. ARM64 live execution + zero-Unsafe verification
    let arm_t = TargetConfig::arm64();
    let checked_arm = check_for_target(prog, arm_t)
        .unwrap_or_else(|ds| panic!("[{tag}] arm64 check failed: {ds:?}"));
    assert_eq!(checked_arm.unsafe_blocks, 0, "[{tag}] expected 0 Unsafe blocks");
    let ssa_arm = lower_to_ssa_with_tests_for_target(prog, &checked_arm, 1, arm_t)
        .unwrap_or_else(|e| panic!("[{tag}] arm64 SSA lower failed: {e}"));
    assert!(!ssa_arm.test_names.is_empty(), "[{tag}] expected at least one `test` block");
    let art_arm = compile_ssa_arm64(&ssa_arm, tag)
        .unwrap_or_else(|e| panic!("[{tag}] arm64 codegen failed: {e}"));
    let arm_bin = std::env::temp_dir().join(format!("flint_nf_{tag}_arm64_{}", std::process::id()));
    std::fs::write(&arm_bin, &art_arm.binary).expect("write arm64 bin");
    std::fs::set_permissions(&arm_bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    let arm_out = Command::new(&arm_bin).output().expect("execute arm64 bin");
    let _ = std::fs::remove_file(&arm_bin);
    assert!(
        arm_out.status.success(),
        "[{tag}] ARM64 live test failed (exit {:?}): {}",
        arm_out.status.code(),
        String::from_utf8_lossy(&arm_out.stderr)
    );

    // 2. WASM32 live execution via Node.js
    let wasm_t = TargetConfig::wasm32();
    let checked_wasm = check_for_target(prog, wasm_t)
        .unwrap_or_else(|ds| panic!("[{tag}] wasm32 check failed: {ds:?}"));
    let ssa_wasm = lower_to_ssa_with_tests_for_target(prog, &checked_wasm, 1, wasm_t)
        .unwrap_or_else(|e| panic!("[{tag}] wasm32 SSA lower failed: {e}"));
    let art_wasm = compile_wasm(&ssa_wasm)
        .unwrap_or_else(|e| panic!("[{tag}] wasm32 codegen failed: {e}"));
    let wasm_p = std::env::temp_dir().join(format!("flint_nf_{tag}_{}.wasm", std::process::id()));
    let js_p = std::env::temp_dir().join(format!("flint_nf_{tag}_{}.mjs", std::process::id()));
    std::fs::write(&wasm_p, &art_wasm.wasm).expect("write wasm");
    let js = format!(
        "import fs from 'node:fs';\nconst {{ instance }} = await WebAssembly.instantiate(fs.readFileSync({:?}));\nconst n = instance.exports.main();\nif (n !== {}n) {{ throw new Error('expected {} tests, got ' + n); }}\n",
        wasm_p.to_str().unwrap(),
        ssa_wasm.test_names.len(),
        ssa_wasm.test_names.len(),
    );
    std::fs::write(&js_p, js).expect("write mjs");
    let node_out = Command::new("node").arg(&js_p).output().expect("run node");
    let _ = std::fs::remove_file(&wasm_p);
    let _ = std::fs::remove_file(&js_p);
    assert!(
        node_out.status.success(),
        "[{tag}] WASM32 live test failed: {}",
        String::from_utf8_lossy(&node_out.stderr)
    );

    // 3. x86-64 Linux ELF64 build + live execution on the x86-64 host when reachable
    let x64_t = TargetConfig::x86_64(SimdWidth::W128);
    let checked_x64 = check_for_target(prog, x64_t)
        .unwrap_or_else(|ds| panic!("[{tag}] x86_64 check failed: {ds:?}"));
    let ssa_x64 = lower_to_ssa_with_tests_for_target(prog, &checked_x64, 1, x64_t)
        .unwrap_or_else(|e| panic!("[{tag}] x86_64 SSA lower failed: {e}"));
    let art_x64 = compile_ssa_x86_64(&ssa_x64)
        .unwrap_or_else(|e| panic!("[{tag}] x86_64 codegen failed: {e}"));
    assert_eq!(&art_x64.binary[0..4], b"\x7FELF", "[{tag}] invalid ELF magic");
    assert_eq!(art_x64.binary[4], 2, "[{tag}] expected ELF64");
    assert_eq!(
        u16::from_le_bytes([art_x64.binary[18], art_x64.binary[19]]),
        62,
        "[{tag}] expected EM_X86_64"
    );

    if hub_reachable() {
        let remote = format!("/tmp/flint_nf_{tag}_{}", std::process::id());
        let local_elf = std::env::temp_dir().join(format!("flint_nf_{tag}_x64_{}.elf", std::process::id()));
        std::fs::write(&local_elf, &art_x64.binary).expect("write x64 elf");
        let scp_ok = Command::new("scp")
            .args([
                "-q",
                "-o",
                "BatchMode=yes",
                local_elf.to_str().unwrap(),
                &format!("{X86_HOST}:{remote}"),
            ])
            .status()
            .is_ok_and(|s| s.success());
        let _ = std::fs::remove_file(&local_elf);
        assert!(scp_ok, "[{tag}] scp x86_64 ELF to the x86-64 host failed");

        let run_out = Command::new("ssh")
            .args([
                "-o",
                "BatchMode=yes",
                X86_HOST,
                &format!("chmod +x {remote} && {remote}; rc=$?; rm -f {remote}; exit $rc"),
            ])
            .output()
            .expect("ssh run x86_64 on the x86-64 host");
        assert!(
            run_out.status.success(),
            "[{tag}] x86-64 LIVE on the x86-64 host failed (exit {:?}): {}",
            run_out.status.code(),
            String::from_utf8_lossy(&run_out.stderr)
        );
    }
}

fn run_tests_all_backends(tag: &str, src: &str) {
    let prog = parse(src).unwrap_or_else(|d| panic!("[{tag}] parse failed: {d:?}"));
    run_program_all_backends(tag, &prog);
}

fn expect_check_error(tag: &str, src: &str, expected_code: &str, expected_substr: &str) {
    let prog = parse(src).unwrap_or_else(|d| panic!("[{tag}] parse failed: {d:?}"));
    let err = check(&prog).expect_err(&format!("[{tag}] expected compile error `{expected_code}`"));
    assert!(
        err.iter()
            .any(|d| d.code == expected_code && d.message.contains(expected_substr)),
        "[{tag}] expected `{expected_code}` containing `{expected_substr}`, got: {err:?}"
    );
}

#[test]
fn buf_linear_struct_inplace_method_and_inout() {
    let src = r#"
linear struct Inner {
  xs: Buf<u64>,
}

impl Inner {
  fn new() -> Inner with { Alloc } {
    Inner { xs: Buf<u64>::new() }
  }

  fn add(inout self, v: u64) with { Alloc } {
    self.xs.push(v)
  }

  fn sum(self) -> u64 {
    let mut acc: u64 = 0
    for i in 0..self.xs.len {
      acc = acc + self.xs[i]
    }
    acc
  }

  fn drop(move self) with { Alloc } {
    self.xs.free()
  }
}

fn bump(inout x: Inner, v: u64) with { Alloc } {
  x.add(v)
}

fn read_sum(x: Inner) -> u64 {
  x.sum()
}

test "buf_linear_struct_inplace_repro_and_reallocs" {
  provide { Alloc } {
    let mut b = Buf<Inner>::new()
    b.push(move Inner::new())
    b[0].add(42)
    bump(inout b[0], 10)
    check b[0].sum() == 52
    check read_sum(b[0]) == 52

    // Direct method call on inline Buf field inside indexed Buf<LinearStruct>
    b[0].xs.push(100)
    check b[0].sum() == 152

    // Grow b across multiple reallocations (32 elements), mutating each element in-place
    // including causing each element's own inner `xs` buffer to grow past initial cap 8!
    for k in 1..32 {
      b.push(move Inner::new())
    }
    check b.len == 32

    for i in 0..b.len {
      let mut j: u64 = 0
      while j < 12 {
        b[i].add(i as u64 + j)
        j = j + 1
      }
      bump(inout b[i], 1000)
    }

    // b[0] had 42 + 10 + 100 = 152, plus sum(0..12)=66, plus 1000 => 1218
    check b[0].sum() == 1218
    // b[i] for i >= 1 has sum(i..i+12) + 1000 = 12*i + 66 + 1000
    for i in 1..b.len {
      check b[i].sum() == (12 * (i as u64)) + 1066
    }

    b.free()
  }
}

test "buf_of_buf_inplace_push" {
  provide { Alloc } {
    let mut bb = Buf<Buf<u64>>::new()
    bb.push(move Buf<u64>::new())
    bb.push(move Buf<u64>::new())
    let i0: usize = 0
    if i0 < bb.len {
      bb[i0].push(11)
      bb[i0].push(22)
      check bb[i0].len == 2
    }
    let i1: usize = 1
    if i1 < bb.len {
      bb[i1].push(99)
      check bb[i1].len == 1
    }
    bb.free()
  }
}
"#;
    run_tests_all_backends("buf_linear_inplace", src);
}

#[test]
fn container_field_buf_linear_struct_inplace() {
    let src = r#"
linear struct Inner {
  xs: Buf<u64>,
  tag: u64,
}

impl Inner {
  fn new(t: u64) -> Inner with { Alloc } {
    Inner { xs: Buf<u64>::new(), tag: t }
  }

  fn add(inout self, v: u64) with { Alloc } {
    self.xs.push(v)
  }

  fn sum(self) -> u64 {
    let mut acc: u64 = 0
    for i in 0..self.xs.len {
      acc = acc + self.xs[i]
    }
    acc + self.tag
  }

  fn drop(move self) with { Alloc } {
    self.xs.free()
  }
}

fn bump(inout x: Inner, v: u64) with { Alloc } {
  x.add(v)
}

linear struct Container {
  entries: Buf<Inner>,
}

impl Container {
  fn new() -> Container with { Alloc } {
    Container { entries: Buf<Inner>::new() }
  }

  fn push_entry(inout self, t: u64) with { Alloc } {
    self.entries.push(move Inner::new(t))
  }

  fn add_to(inout self, idx: usize, v: u64) with { Alloc } {
    if idx < self.entries.len {
      self.entries[idx].add(v)
      bump(inout self.entries[idx], v * 2)
      self.entries[idx].xs.push(1)
      self.entries[idx].tag = self.entries[idx].tag + 5
    }
  }

  fn total(self) -> u64 {
    let mut s: u64 = 0
    for i in 0..self.entries.len {
      s = s + self.entries[i].sum()
    }
    s
  }

  fn drop(move self) with { Alloc } {
    self.entries.free()
  }
}

test "container_entries_inplace_mutation" {
  provide { Alloc } {
    let mut c = Container::new()
    for k in 0..16 {
      c.push_entry(k as u64)
    }
    for k in 0..16 {
      c.add_to(k, 10)
    }
    // Each entry k has: tag = k + 5, xs = [10, 20, 1] -> sum = k + 36
    // Sum over k=0..16: (15*16/2) + 16*36 = 120 + 576 = 696
    check c.total() == 696
  }
}
"#;
    run_tests_all_backends("container_buf_inplace", src);
}

#[test]
fn mvs_aliasing_negative_controls() {
    // 1. `b[0].bad(inout b)` — `inout self` receiver aliases `inout b` argument
    expect_check_error(
        "mvs_method_inout_self_vs_inout_root",
        r#"
linear struct Inner { xs: Buf<u64> }
impl Inner {
  fn new() -> Inner with { Alloc } { Inner { xs: Buf<u64>::new() } }
  fn bad(inout self, inout parent: Buf<Inner>) with { Alloc } {
    parent.push(move Inner::new())
    self.xs.push(1)
  }
  fn drop(move self) with { Alloc } { self.xs.free() }
}
fn main() with { Alloc } {
  let mut b = Buf<Inner>::new()
  b.push(move Inner::new())
  b[0].bad(inout b)
  b.free()
}
"#,
        "F220",
        "aliasing violation",
    );

    // 2. `b[0].read_and_mut(inout b)` — borrowed `self` receiver aliases `inout b` argument
    expect_check_error(
        "mvs_method_borrow_self_vs_inout_root",
        r#"
linear struct Inner { xs: Buf<u64> }
impl Inner {
  fn new() -> Inner with { Alloc } { Inner { xs: Buf<u64>::new() } }
  fn read_and_mut(self, inout parent: Buf<Inner>) -> u64 with { Alloc } {
    parent.push(move Inner::new())
    self.xs.len as u64
  }
  fn drop(move self) with { Alloc } { self.xs.free() }
}
fn main() with { Alloc } {
  let mut b = Buf<Inner>::new()
  b.push(move Inner::new())
  let _ = b[0].read_and_mut(inout b)
  b.free()
}
"#,
        "F220",
        "aliasing violation",
    );

    // 3. `two_mut(inout b[0], inout b)` — overlapping `inout` arguments sharing root `b`
    expect_check_error(
        "mvs_call_two_mut_elem_and_root",
        r#"
linear struct Inner { xs: Buf<u64> }
impl Inner {
  fn new() -> Inner with { Alloc } { Inner { xs: Buf<u64>::new() } }
  fn drop(move self) with { Alloc } { self.xs.free() }
}
fn two_mut(inout a: Inner, inout parent: Buf<Inner>) with { Alloc } {
  parent.push(move Inner::new())
  a.xs.push(1)
}
fn main() with { Alloc } {
  let mut b = Buf<Inner>::new()
  b.push(move Inner::new())
  two_mut(inout b[0], inout b)
  b.free()
}
"#,
        "F220",
        "aliasing violation",
    );

    // 4. `two_mut_elems(inout b[0], inout b[1])` — overlapping `inout` elements of same `Buf`
    expect_check_error(
        "mvs_call_two_mut_same_buf_elems",
        r#"
struct Pair { x: u64 }
fn swap_x(inout a: Pair, inout b: Pair) {
  let t = a.x
  a.x = b.x
  b.x = t
}
fn main() with { Alloc } {
  let mut b = Buf<Pair>::new()
  b.push(Pair { x: 1 })
  b.push(Pair { x: 2 })
  if 1 < b.len {
    swap_x(inout b[0], inout b[1])
  }
  b.free()
}
"#,
        "F220",
        "aliasing violation",
    );

    // 5. `mut_and_borrow(inout b[0], b)` — `inout` element + borrowed root
    expect_check_error(
        "mvs_call_inout_elem_and_borrow_root",
        r#"
struct Pair { x: u64 }
fn mut_and_read(inout a: Pair, all: Buf<Pair>) -> u64 {
  a.x = 9
  all.len as u64
}
fn main() with { Alloc } {
  let mut b = Buf<Pair>::new()
  b.push(Pair { x: 1 })
  let _ = mut_and_read(inout b[0], b)
  b.free()
}
"#,
        "F220",
        "aliasing violation",
    );

    // 6. Pairwise aliasing inside method call arguments: `h.take_two(inout b[0], inout b)`
    expect_check_error(
        "mvs_method_args_pairwise_aliasing",
        r#"
struct Pair { x: u64 }
struct Helper { dummy: u64 }
impl Helper {
  fn take_two(self, inout a: Pair, inout all: Buf<Pair>) with { Alloc } {
    all.push(Pair { x: self.dummy })
    a.x = 7
  }
}
fn main() with { Alloc } {
  let h = Helper { dummy: 1 }
  let mut b = Buf<Pair>::new()
  b.push(Pair { x: 1 })
  h.take_two(inout b[0], inout b)
  b.free()
}
"#,
        "F220",
        "aliasing violation",
    );

    // 7. Cannot call `move self` (`drop`) on an indexed element `b[0].drop()`
    expect_check_error(
        "mvs_move_self_on_indexed_elem",
        r#"
linear struct Inner { xs: Buf<u64> }
impl Inner {
  fn new() -> Inner with { Alloc } { Inner { xs: Buf<u64>::new() } }
  fn drop(move self) with { Alloc } { self.xs.free() }
}
fn main() with { Alloc } {
  let mut b = Buf<Inner>::new()
  b.push(move Inner::new())
  b[0].drop()
  b.free()
}
"#,
        "F220",
        "cannot call `move self`",
    );
}

#[test]
fn deeply_nested_struct_reads_writes_and_box_deref() {
    let src = r#"
struct Level3 {
  d: u64,
  tag: i32,
}

struct Level2 {
  c: Level3,
}

struct Level1 {
  b: Level2,
}

struct Level0 {
  a: Level1,
}

struct Span {
  file: u32,
  start: u64,
  line: u64,
}

struct Entry {
  sp: Span,
  count: u64,
}

struct Outer {
  sp: Span,
  id: u64,
}

linear struct Bag {
  entries: Buf<Entry>,
}

impl Bag {
  fn new() -> Bag with { Alloc } {
    Bag { entries: Buf<Entry>::new() }
  }

  fn push(inout self, file: u32, start: u64, line: u64) with { Alloc } {
    self.entries.push(Entry {
      sp: Span { file: file, start: start, line: line },
      count: 1,
    })
  }

  fn bump_and_update(inout self, idx: usize, new_line: u64) {
    if idx < self.entries.len {
      self.entries[idx].count = self.entries[idx].count + 1
      self.entries[idx].sp.line = new_line
    }
  }

  fn check_entry(self, idx: usize) -> u64 {
    if idx < self.entries.len {
      let sp: Span = self.entries[idx].sp
      let from_fn = span_score(self.entries[idx].sp)
      let direct = (self.entries[idx].sp.file as u64) * 1000 + self.entries[idx].sp.start + self.entries[idx].sp.line
      if sp.file == self.entries[idx].sp.file && from_fn == direct {
        direct + self.entries[idx].count
      } else {
        0
      }
    } else {
      0
    }
  }

  fn drop(move self) with { Alloc } {
    self.entries.free()
  }
}

fn span_score(s: Span) -> u64 {
  (s.file as u64) * 1000 + s.start + s.line
}

test "deep_nested_struct_reads_and_writes" {
  let mut root = Level0 {
    a: Level1 {
      b: Level2 {
        c: Level3 { d: 10, tag: -5 },
      },
    },
  }
  check root.a.b.c.d == 10
  check root.a.b.c.tag == -5

  // Nested struct value copy from deep field
  let c_copy: Level3 = root.a.b.c
  check c_copy.d == 10

  // Deep nested field writes
  root.a.b.c.d = 777
  root.a.b.c.tag = 42
  check root.a.b.c.d == 777
  check root.a.b.c.tag == 42

  // Nested struct field read on local struct variable `prev.sp.file`
  let prev = Outer { sp: Span { file: 7, start: 12, line: 3 }, id: 1 }
  check prev.sp.file == 7
  check prev.sp.start == 12
  check span_score(prev.sp) == 7015
}

test "indexed_nested_struct_and_box_deref" {
  provide { Alloc } {
    let mut bag = Bag::new()
    bag.push(2, 50, 10)
    bag.push(4, 80, 20)
    bag.bump_and_update(1, 99)

    // entry 0: 2*1000 + 50 + 10 + count(1) = 2061
    check bag.check_entry(0) == 2061
    // entry 1: 4*1000 + 80 + 99 + count(2) = 4181
    check bag.check_entry(1) == 4181

    // Box<Outer> deref reads and writes: `(*bx).sp.file` and `(*bx).sp.line = 55`
    let mut bx: Box<Outer> = Box::new(Outer {
      sp: Span { file: 9, start: 30, line: 1 },
      id: 123,
    })
    check (*bx).sp.file == 9
    check (*bx).sp.start == 30
    check (*bx).sp.line == 1
    let sp_from_box: Span = (*bx).sp
    check sp_from_box.file == 9
    (*bx).sp.line = 55
    check (*bx).sp.line == 55
    check span_score((*bx).sp) == 9085
    bx.free()
  }
}
"#;
    run_tests_all_backends("deep_nested_structs", src);
}

#[test]
fn indexed_and_nested_enum_fields_and_strbuf() {
    // Load with `std/string.fl` so we also test `self.entries[i].msg.as_slice()` on real `StrBuf`!
    let src = r#"
use "std/string.fl"

enum Severity {
  Note,
  Warn,
  Error,
}

enum Payload {
  Empty,
  Pair(u64, u64),
  Triple(u64, i64, u64),
}

struct Span {
  file: u32,
  line: u64,
}

struct OptHolder {
  opt_val: Option<u64>,
  sp_opt: Option<Span>,
}

struct OuterWrap {
  b: OptHolder,
}

linear struct DiagEntry {
  severity: Severity,
  payload: Payload,
  sp_opt: Option<Span>,
  msg: StrBuf,
}

impl DiagEntry {
  fn drop(move self) with { Alloc } {
    self.msg.free()
  }
}

linear struct DiagBag {
  entries: Buf<DiagEntry>,
}

impl DiagBag {
  fn new() -> DiagBag with { Alloc } {
    DiagBag { entries: Buf<DiagEntry>::new() }
  }

  fn add(inout self, sev: Severity, pay: Payload, sp: Option<Span>, text: str) with { Alloc } {
    let mut sb = StrBuf::new()
    sb.push_str(text)
    self.entries.push(move DiagEntry {
      severity: sev,
      payload: pay,
      sp_opt: sp,
      msg: sb,
    })
  }

  fn score_entry(self, i: usize) -> u64 {
    if i < self.entries.len {
      let sev: Severity = self.entries[i].severity
      let s_code: u64 = match sev {
        Severity::Note => 1,
        Severity::Warn => 2,
        Severity::Error => 3,
      }
      let direct_code: u64 = match self.entries[i].severity {
        Severity::Note => 1,
        Severity::Warn => 2,
        Severity::Error => 3,
      }
      let pay_sum: u64 = match self.entries[i].payload {
        Payload::Empty => 0,
        Payload::Pair(x, y) => x + y,
        Payload::Triple(x, y, z) => x + (y as u64) + z,
      }
      let mut sp_val: u64 = 0
      if let Some(sp) = self.entries[i].sp_opt {
        sp_val = (sp.file as u64) * 100 + sp.line
      }
      let msg_sl: Slice<u8> = self.entries[i].msg.as_slice()
      let msg_len = self.entries[i].msg.len() as u64
      if s_code == direct_code && (msg_sl.len as u64) == msg_len {
        s_code * 10000 + pay_sum * 10 + sp_val + msg_len
      } else {
        0
      }
    } else {
      0
    }
  }

  fn first_byte_of_msg(self, i: usize) -> u8 {
    if i < self.entries.len {
      let sl = self.entries[i].msg.as_slice()
      if sl.len > 0 {
        sl[0]
      } else {
        0
      }
    } else {
      0
    }
  }

  fn drop(move self) with { Alloc } {
    self.entries.free()
  }
}

test "indexed_and_nested_enums_option_and_strbuf" {
  provide { Alloc } {
    // Nested `a.b.opt_val` with `if let Some(v) = a.b.opt_val`
    let w1 = OuterWrap {
      b: OptHolder {
        opt_val: Some(42),
        sp_opt: Some(Span { file: 3, line: 17 }),
      },
    }
    let mut got: u64 = 0
    if let Some(v) = w1.b.opt_val {
      got = v
    }
    check got == 42

    let mut got_sp: u64 = 0
    if let Some(sp) = w1.b.sp_opt {
      got_sp = (sp.file as u64) * 100 + sp.line
    }
    check got_sp == 317

    let w2 = OuterWrap {
      b: OptHolder {
        opt_val: Option::<u64>::None,
        sp_opt: Option::<Span>::None,
      },
    }
    let mut hit_none: u64 = 1
    if let Some(_) = w2.b.opt_val {
      hit_none = 0
    }
    check hit_none == 1

    // Indexed unit enum + multi-field payload enum + Option<Span> + StrBuf inside Buf<DiagEntry>
    let mut bag = DiagBag::new()
    bag.add(
      Severity::Note,
      Payload::Empty,
      Option::<Span>::None,
      "hello",
    )
    bag.add(
      Severity::Warn,
      Payload::Pair(10, 20),
      Some(Span { file: 2, line: 5 }),
      "warn!",
    )
    bag.add(
      Severity::Error,
      Payload::Triple(5, 6, 7),
      Some(Span { file: 4, line: 9 }),
      "boom123",
    )

    // entry 0: 1*10000 + 0*10 + 0 + 5 = 10005
    check bag.score_entry(0) == 10005
    check bag.first_byte_of_msg(0) == b'h'
    // entry 1: 2*10000 + 30*10 + 205 + 5 = 20510
    check bag.score_entry(1) == 20510
    check bag.first_byte_of_msg(1) == b'w'
    // entry 2: 3*10000 + 18*10 + 409 + 7 = 30596
    check bag.score_entry(2) == 30596
    check bag.first_byte_of_msg(2) == b'b'
  }
}
"#;
    let tmp_fl = std::env::temp_dir().join(format!(
        "flint_nf_enum_strbuf_{}.fl",
        std::process::id()
    ));
    std::fs::write(&tmp_fl, src).expect("write temp fl");
    let std_dir = repo_root().join("std");
    let loaded = load_program(&tmp_fl, Some(std_dir.as_path()))
        .unwrap_or_else(|ds| panic!("load_program failed: {ds:?}"));
    let _ = std::fs::remove_file(&tmp_fl);
    run_program_all_backends("indexed_nested_enums_strbuf", &loaded);
}
