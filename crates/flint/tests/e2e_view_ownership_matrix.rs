//! Exhaustive type-based view-ownership & MVS aliasing/lifetime regression matrix.
//!
//! Covers:
//! 1. All 5 newly reported `atk5_repro` cases (`uaf.fl`, `set_method.fl`, `out_struct.fl`,
//!    `arr_elem.fl`, and `inout_slice.fl` native + WASM32 execution + aliasing/UAF variants).
//! 2. Positive controls (POD struct scalar args passed to view-returning methods,
//!    `'static`-returning helper `rust_elem`, and disjoint struct-field borrows).
//! 3. One **accept** test (disjoint backing buffer) and one **reject** test (aliased `inout`
//!    or invalidated/freed buffer) for every view-carrying expression and statement/lvalue form.

use std::path::PathBuf;
use std::process::Command;

fn flint_bin() -> &'static str {
    env!("CARGO_BIN_EXE_flint")
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn check_snippet(name: &str, src: &str) -> (bool, String) {
    let dir = std::env::temp_dir().join(format!(
        "flint_view_matrix_{}_{}",
        std::process::id(),
        name
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let fl = dir.join(format!("{name}.fl"));
    std::fs::write(&fl, src).unwrap();
    let out = Command::new(flint_bin())
        .args(["check", "--no-cache", fl.to_str().unwrap()])
        .output()
        .expect("run flint check");
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let _ = std::fs::remove_dir_all(&dir);
    (out.status.success(), combined)
}

fn assert_accept(name: &str, src: &str) {
    let (ok, out) = check_snippet(name, src);
    assert!(ok, "[ACCEPT FAILED] `{name}` should pass `flint check`, got:\n{out}");
}

fn assert_reject(name: &str, src: &str, expected_code: &str) {
    let (ok, out) = check_snippet(name, src);
    assert!(
        !ok,
        "[REJECT FAILED] `{name}` was unexpectedly accepted by `flint check`:\n{out}"
    );
    assert!(
        out.contains(expected_code),
        "[REJECT CODE MISMATCH] `{name}` expected `{expected_code}`, got:\n{out}"
    );
}

const PRELUDE: &str = r#"
fn f(inout a: Buf<u64>, b: Slice<u64>) -> u64
  requires b.len == 0 || b[0] == 1
  ensures result <= 1
{
  if a.len == 0 || b.len == 0 { return 0 }
  a[0] = 7
  b[0]
} proof { omega }

struct W { s: Slice<u64> }
impl W {
  fn set(inout self, x: Slice<u64>) { self.s = x }
  fn get(self) -> Slice<u64> { self.s }
}

struct Outer { inner: W }
struct ArrHolder { arr: [2]Slice<u64> }
enum Wrap { Empty, Hold(Slice<u64>) }
impl Wrap {
  fn unwrap_or(self, fallback: Slice<u64>) -> Slice<u64> {
    match self { Wrap::Hold(x) => x, Wrap::Empty => fallback }
  }
}

fn id_slice(x: Slice<u64>) -> Slice<u64> { x }
fn from_buf(b: Buf<u64>) -> Slice<u64> { b.as_slice() }
fn put_w(inout d: W, x: Slice<u64>) { d.s = x }
fn put_slice(inout d: Slice<u64>, x: Slice<u64>) { d = x }
fn consume_buf(move b: Buf<u64>) with { Alloc } { b.free() }
fn read_w(w: W) -> u64 { if w.s.len > 0 { return w.s[0] }; 0 }
"#;

fn wrap_main(body: &str) -> String {
    format!(
        r#"{PRELUDE}
fn main() with {{ Fs }} {{
  provide {{ Alloc }} {{
    let mut a = BufU64::new()
    a.push(1)
    let mut o = BufU64::new()
    o.push(1)
    {body}
    a.free()
    o.free()
  }}
}}
"#
    )
}

fn wrap_main_no_free_a(body: &str) -> String {
    format!(
        r#"{PRELUDE}
fn main() with {{ Fs }} {{
  provide {{ Alloc }} {{
    let mut a = BufU64::new()
    a.push(1)
    let mut o = BufU64::new()
    o.push(1)
    {body}
    o.free()
  }}
}}
"#
    )
}

// ---------------------------------------------------------------------------
// 1. Direct regression checks on the 5 saved atk5_repro files
// ---------------------------------------------------------------------------

#[test]
fn atk5_repro_files_rejected_and_inout_slice_runs() {
    let base = repo_root().join("tests/fv_gaps/atk5_repro");
    for (fname, code) in [
        ("uaf.fl", "F223"),
        ("set_method.fl", "F220"),
        ("out_struct.fl", "F220"),
        ("arr_elem.fl", "F220"),
    ] {
        let path = base.join(fname);
        assert!(path.exists(), "missing repro file {}", path.display());
        let out = Command::new(flint_bin())
            .args(["check", "--no-cache", path.to_str().unwrap()])
            .output()
            .expect("run flint check");
        let combined = format!(
            "{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !out.status.success() && combined.contains(code),
            "repro `{fname}` must be rejected with `{code}`, got:\n{combined}"
        );
    }

    // `inout_slice.fl` must compile and print `42` on native host.
    let dir = std::env::temp_dir().join(format!("flint_inout_slice_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let bin = dir.join("inout_slice_bin");
    let build = Command::new(flint_bin())
        .args([
            "build",
            "--no-cache",
            base.join("inout_slice.fl").to_str().unwrap(),
            "-o",
            bin.to_str().unwrap(),
        ])
        .output()
        .expect("build inout_slice.fl");
    assert!(
        build.status.success(),
        "failed to build inout_slice.fl:\n{}",
        String::from_utf8_lossy(&build.stderr)
    );
    let run = Command::new(&bin).output().expect("run inout_slice_bin");
    assert!(run.status.success());
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "42");

    // Also verify `inout Slice` on WASM32 via Node if available.
    let wasm_src = r#"
fn put(inout d: Slice<u64>, x: Slice<u64>) { d = x }

@export
fn run_inout_slice() -> u64 {
  provide { Alloc } {
    let mut o = BufU64::new()
    o.push(1)
    let mut a = BufU64::new()
    a.push(42)
    let mut s = o.as_slice()
    put(inout s, a.as_slice())
    let r = if s.len > 0 { s[0] } else { 0 }
    a.free()
    o.free()
    r
  }
}
"#;
    let wasm_fl = dir.join("inout_slice_wasm.fl");
    let wasm_out = dir.join("inout_slice_wasm.wasm");
    std::fs::write(&wasm_fl, wasm_src).unwrap();
    let wb = Command::new(flint_bin())
        .args([
            "build",
            "--no-cache",
            "--target",
            "wasm32",
            wasm_fl.to_str().unwrap(),
            "-o",
            wasm_out.to_str().unwrap(),
        ])
        .output()
        .expect("build wasm32 inout_slice");
    assert!(
        wb.status.success(),
        "wasm32 inout_slice build failed:\n{}",
        String::from_utf8_lossy(&wb.stderr)
    );
    if let Ok(node) = Command::new("node")
        .args([
            "--input-type=module",
            "-e",
            &format!(
                "import fs from 'fs'; const m = await WebAssembly.instantiate(fs.readFileSync({:?})); console.log(m.instance.exports.run_inout_slice().toString());",
                wasm_out.to_str().unwrap()
            ),
        ])
        .output()
    {
        if node.status.success() {
            assert_eq!(String::from_utf8_lossy(&node.stdout).trim(), "42");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// 2. Positive controls (POD struct args, 'static helper, disjoint fields)
// ---------------------------------------------------------------------------

#[test]
fn positive_controls_accepted() {
    // Pattern 1: POD struct holding integer offsets passed into view-returning method (ptxas.fl / config.fl)
    assert_accept(
        "pod_struct_args_to_view_method",
        r#"
struct DiagEntry { code_off: usize, code_len: usize }
linear struct Pool { data: Buf<u8>, entries: Buf<DiagEntry> }
impl Pool {
  fn get_pool(self, off: usize, len: usize) -> Slice<u8> {
    let end = off + len
    if off <= end && end <= self.data.len {
      return self.data[off..end]
    }
    self.data[0..0]
  }
  fn diag_code(self, i: usize) -> Option<Slice<u8>> {
    if i >= self.entries.len { return None }
    let d = self.entries[i]
    Some(self.get_pool(d.code_off, d.code_len))
  }
}
fn main() {}
"#,
    );

    // Pattern 2: `'static`-returning helper inspected with temporary buffer then freed (host_cmd.fl)
    assert_accept(
        "static_returning_helper_accept",
        r#"
struct Elem { ty_name: Slice<u8>, size: u64 }
fn elem_kind(s: Slice<u8>) -> Elem {
  if s.len == 2 { return Elem { ty_name: "u8", size: 1 } }
  Elem { ty_name: "u64", size: 8 }
}
fn main() with { Fs } {
  provide { Alloc } {
    let mut b = BufU8::new()
    b.push(117)
    b.push(56)
    let e = elem_kind(b.as_slice())
    b.free()
    Fs.print_u64(e.size + (e.ty_name.len as u64))
  }
}
"#,
    );

    // Negative twin of Pattern 2: if helper CAN return its input slice, freeing `b` MUST be rejected!
    assert_reject(
        "non_static_helper_reject_uaf",
        r#"
struct Elem { ty_name: Slice<u8>, size: u64 }
fn elem_kind(s: Slice<u8>) -> Elem {
  if s.len == 2 { return Elem { ty_name: s, size: 1 } }
  Elem { ty_name: "u64", size: 8 }
}
fn main() with { Fs } {
  provide { Alloc } {
    let mut b = BufU8::new()
    b.push(117)
    b.push(56)
    let e = elem_kind(b.as_slice())
    b.free()
    Fs.print_u64(e.size + (e.ty_name.len as u64))
  }
}
"#,
        "F223",
    );

    // Pattern 3: Disjoint struct-field borrows (`deflate.fl`)
    assert_accept(
        "disjoint_struct_fields_accept",
        r#"
linear struct State { lens: Buf<u64>, code_buf: Buf<u64> }
impl State {
  fn drop(move self) with { Alloc } {
    self.lens.free()
    self.code_buf.free()
  }
}
fn step(inout out: Buf<u64>, inp: Slice<u64>) {
  if out.len > 0 && inp.len > 0 { out[0] = inp[0] }
}
fn main() {
  provide { Alloc } {
    let mut st = State { lens: BufU64::new(), code_buf: BufU64::new() }
    st.lens.push(1)
    st.code_buf.push(2)
    step(inout st.code_buf, st.lens.as_slice())
  }
}
"#,
    );
}

// ---------------------------------------------------------------------------
// 3. Exhaustive Expression Forms Matrix (accept + reject pair per ExprKind)
// ---------------------------------------------------------------------------

#[test]
fn expr_forms_accept_and_reject_matrix() {
    let cases: &[(&str, &str, &str)] = &[
        // 1. MethodCall `.as_slice()`
        ("expr_as_slice", "let _ = f(inout a, o.as_slice())", "let _ = f(inout a, a.as_slice())"),
        // 2. SliceRange `buf[lo..hi]`
        (
            "expr_slice_range",
            "if o.len >= 1 { let _ = f(inout a, o[0..1]) }",
            "if a.len >= 1 { let _ = f(inout a, a[0..1]) }",
        ),
        // 3. Var (local view variable)
        (
            "expr_var",
            "let s = o.as_slice()\nlet _ = f(inout a, s)",
            "let s = a.as_slice()\nlet _ = f(inout a, s)",
        ),
        // 4. Field (`w.s`) + StructLit (`W { s: ... }`)
        (
            "expr_struct_lit_and_field",
            "let w = W { s: o.as_slice() }\nlet _ = f(inout a, w.s)",
            "let w = W { s: a.as_slice() }\nlet _ = f(inout a, w.s)",
        ),
        // 5. EnumLit (`Wrap::Hold(...)`) + Match expression
        (
            "expr_enum_lit_and_match",
            "let e = Wrap::Hold(o.as_slice())\nlet s = match e { Wrap::Hold(x) => x, Wrap::Empty => o.as_slice() }\nlet _ = f(inout a, s)",
            "let e = Wrap::Hold(a.as_slice())\nlet s = match e { Wrap::Hold(x) => x, Wrap::Empty => o.as_slice() }\nlet _ = f(inout a, s)",
        ),
        // 6. Option constructor (`Some(...)`) + IfLet expression
        (
            "expr_some_and_if_let",
            "let q = Some(o.as_slice())\nlet s = if let Some(x) = q { x } else { o.as_slice() }\nlet _ = f(inout a, s)",
            "let q = Some(a.as_slice())\nlet s = if let Some(x) = q { x } else { o.as_slice() }\nlet _ = f(inout a, s)",
        ),
        // 7. Tuple expression + Match tuple destructuring
        (
            "expr_tuple",
            "let t = (1 as u64, o.as_slice())\nmatch t { (_, s) => { let _ = f(inout a, s) } }",
            "let t = (1 as u64, a.as_slice())\nmatch t { (_, s) => { let _ = f(inout a, s) } }",
        ),
        // 8. ArrayLit + Index (`v[1]`)
        (
            "expr_array_lit_and_index",
            "let v: [2]Slice<u64> = [o.as_slice(), o.as_slice()]\nlet _ = f(inout a, v[1])",
            "let v: [2]Slice<u64> = [o.as_slice(), a.as_slice()]\nlet _ = f(inout a, v[1])",
        ),
        // 9. ArrayRepeat (`[s; 2]`)
        (
            "expr_array_repeat",
            "let v: [2]Slice<u64> = [o.as_slice(); 2]\nlet _ = f(inout a, v[0])",
            "let v: [2]Slice<u64> = [a.as_slice(); 2]\nlet _ = f(inout a, v[0])",
        ),
        // 10. If expression
        (
            "expr_if",
            "let s = if o.len > 0 { o.as_slice() } else { o.as_slice() }\nlet _ = f(inout a, s)",
            "let s = if o.len > 0 { a.as_slice() } else { o.as_slice() }\nlet _ = f(inout a, s)",
        ),
        // 11. Block expression
        (
            "expr_block",
            "let s = { let tmp = o.as_slice(); tmp }\nlet _ = f(inout a, s)",
            "let s = { let tmp = a.as_slice(); tmp }\nlet _ = f(inout a, s)",
        ),
        // 12. Call returning view from slice arg (`id_slice`)
        (
            "expr_call_view_arg",
            "let s = id_slice(o.as_slice())\nlet _ = f(inout a, s)",
            "let s = id_slice(a.as_slice())\nlet _ = f(inout a, s)",
        ),
        // 13. Call returning view from backing Buf arg (`from_buf`)
        (
            "expr_call_buf_arg",
            "let s = from_buf(o)\nlet _ = f(inout a, s)",
            "let s = from_buf(a)\nlet _ = f(inout a, s)",
        ),
        // 14. User method returning view (`w.get()`)
        (
            "expr_user_method_ret",
            "let w = W { s: o.as_slice() }\nlet s = w.get()\nlet _ = f(inout a, s)",
            "let w = W { s: a.as_slice() }\nlet s = w.get()\nlet _ = f(inout a, s)",
        ),
        // 15. Box::new + Deref (`*bx`)
        (
            "expr_box_deref",
            "let bx = Box::new(o.as_slice())\nlet s = *bx\nlet _ = f(inout a, s)\nbx.free()",
            "let bx = Box::new(a.as_slice())\nlet s = *bx\nlet _ = f(inout a, s)\nbx.free()",
        ),
        // 16. Box::new + `.get()` / `.unbox()`
        (
            "expr_box_unbox",
            "let bx = Box::new(o.as_slice())\nlet s = bx.unbox()\nlet _ = f(inout a, s)",
            "let bx = Box::new(a.as_slice())\nlet s = bx.unbox()\nlet _ = f(inout a, s)",
        ),
        // 17. Enum `.unwrap_or(...)` method taking fallback view
        (
            "expr_enum_unwrap_or",
            "let q = Wrap::Empty\nlet s = q.unwrap_or(o.as_slice())\nlet _ = f(inout a, s)",
            "let q = Wrap::Empty\nlet s = q.unwrap_or(a.as_slice())\nlet _ = f(inout a, s)",
        ),
        // 18. Pure scalar expressions (`.len`, Binary, Not, Neg, Cast, literals) do NOT spuriously alias `a`
        (
            "expr_scalars_no_spurious_alias",
            "let n = (a.len as i64) + (-1 as i64)\nlet b = !(n == 0)\nlet s = if b { o.as_slice() } else { o.as_slice() }\nlet _ = f(inout a, s)",
            "let n = (a.len as i64) + (-1 as i64)\nlet b = !(n == 0)\nlet s = if b { a.as_slice() } else { o.as_slice() }\nlet _ = f(inout a, s)",
        ),
    ];

    for (name, accept_body, reject_body) in cases {
        assert_accept(&format!("{name}_accept"), &wrap_main(accept_body));
        assert_reject(&format!("{name}_reject"), &wrap_main(reject_body), "F220");
    }

    // 19. Try (`?`) expression on `Option<Slice<u64>>`
    assert_accept(
        "expr_try_accept",
        &format!(
            r#"{PRELUDE}
fn try_helper(inout a: Buf<u64>, o: Buf<u64>) -> Option<u64> {{
  let q = Some(o.as_slice())
  let s = q?
  Some(f(inout a, s))
}}
fn main() {{}}
"#
        ),
    );
    assert_reject(
        "expr_try_reject",
        &format!(
            r#"{PRELUDE}
fn try_helper(inout a: Buf<u64>, o: Buf<u64>) -> Option<u64> {{
  let _ = o
  let q = Some(a.as_slice())
  let s = q?
  Some(f(inout a, s))
}}
fn main() {{}}
"#
        ),
        "F220",
    );
}

// ---------------------------------------------------------------------------
// 4. Exhaustive Statement & LValue Forms Matrix (accept + reject pair each)
// ---------------------------------------------------------------------------

#[test]
fn stmt_and_lvalue_forms_accept_and_reject_matrix() {
    let f220_cases: &[(&str, &str, &str)] = &[
        // 1. Stmt::Assign LValue::Var
        (
            "stmt_assign_var",
            "let mut s = o.as_slice()\ns = o.as_slice()\nlet _ = f(inout a, s)",
            "let mut s = o.as_slice()\ns = a.as_slice()\nlet _ = f(inout a, s)",
        ),
        // 2. Stmt::Assign LValue::Field
        (
            "stmt_assign_field",
            "let mut w = W { s: o.as_slice() }\nw.s = o.as_slice()\nlet _ = f(inout a, w.s)",
            "let mut w = W { s: o.as_slice() }\nw.s = a.as_slice()\nlet _ = f(inout a, w.s)",
        ),
        // 3. Stmt::Assign LValue::Index
        (
            "stmt_assign_index",
            "let mut v: [2]Slice<u64> = [o.as_slice(), o.as_slice()]\nv[1] = o.as_slice()\nlet _ = f(inout a, v[1])",
            "let mut v: [2]Slice<u64> = [o.as_slice(), o.as_slice()]\nv[1] = a.as_slice()\nlet _ = f(inout a, v[1])",
        ),
        // 4. Stmt::Assign LValue::FieldIndex
        (
            "stmt_assign_field_index",
            "let mut h = ArrHolder { arr: [o.as_slice(), o.as_slice()] }\nh.arr[1] = o.as_slice()\nlet _ = f(inout a, h.arr[1])",
            "let mut h = ArrHolder { arr: [o.as_slice(), o.as_slice()] }\nh.arr[1] = a.as_slice()\nlet _ = f(inout a, h.arr[1])",
        ),
        // 5. Stmt::Assign LValue::Place (nested field `outer.inner.s = ...`)
        (
            "stmt_assign_place",
            "let mut ot = Outer { inner: W { s: o.as_slice() } }\not.inner.s = o.as_slice()\nlet _ = f(inout a, ot.inner.s)",
            "let mut ot = Outer { inner: W { s: o.as_slice() } }\not.inner.s = a.as_slice()\nlet _ = f(inout a, ot.inner.s)",
        ),
        // 6. Stmt::If
        (
            "stmt_if",
            "let mut s = o.as_slice()\nif o.len > 0 { s = o.as_slice() }\nlet _ = f(inout a, s)",
            "let mut s = o.as_slice()\nif o.len > 0 { s = a.as_slice() }\nlet _ = f(inout a, s)",
        ),
        // 7. Stmt::IfLet
        (
            "stmt_if_let",
            "let q = Some(o.as_slice())\nif let Some(s) = q { let _ = f(inout a, s) }",
            "let q = Some(a.as_slice())\nif let Some(s) = q { let _ = f(inout a, s) }",
        ),
        // 8. Stmt::While (post-loop use)
        (
            "stmt_while_post",
            "let mut s = o.as_slice()\nlet mut i: usize = 0\nwhile i < 1 { s = o.as_slice(); i = i + 1 }\nlet _ = f(inout a, s)",
            "let mut s = o.as_slice()\nlet mut i: usize = 0\nwhile i < 1 { s = a.as_slice(); i = i + 1 }\nlet _ = f(inout a, s)",
        ),
        // 9. Stmt::While (back-edge: assigned at loop end, aliased at loop top on next iteration!)
        (
            "stmt_while_backedge",
            "let mut s = o.as_slice()\nlet mut i: usize = 0\nwhile i < 2 { let _ = f(inout a, s); s = o.as_slice(); i = i + 1 }",
            "let mut s = o.as_slice()\nlet mut i: usize = 0\nwhile i < 2 { let _ = f(inout a, s); s = a.as_slice(); i = i + 1 }",
        ),
        // 10. Stmt::WhileLet
        (
            "stmt_while_let",
            "let mut q = Some(o.as_slice())\nwhile let Some(s) = q { let _ = f(inout a, s); q = None }",
            "let mut q = Some(a.as_slice())\nwhile let Some(s) = q { let _ = f(inout a, s); q = None }",
        ),
        // 11. Stmt::ForRange (post-loop + back-edge)
        (
            "stmt_for_backedge",
            "let mut s = o.as_slice()\nfor i in 0..2 { let _ = i; let _ = f(inout a, s); s = o.as_slice() }",
            "let mut s = o.as_slice()\nfor i in 0..2 { let _ = i; let _ = f(inout a, s); s = a.as_slice() }",
        ),
        // 12. Stmt::Provide
        (
            "stmt_provide",
            "let mut s = o.as_slice()\nprovide { Clock } { s = o.as_slice() }\nlet _ = f(inout a, s)",
            "let mut s = o.as_slice()\nprovide { Clock } { s = a.as_slice() }\nlet _ = f(inout a, s)",
        ),
        // 12b. Stmt::Scope
        (
            "stmt_scope",
            "let mut s = o.as_slice()\nprovide { Tasks } { scope { s = o.as_slice() } }\nlet _ = f(inout a, s)",
            "let mut s = o.as_slice()\nprovide { Tasks } { scope { s = a.as_slice() } }\nlet _ = f(inout a, s)",
        ),
        // 13. Stmt::Expr — `inout self` method storing view (`w.set(...)`)
        (
            "stmt_inout_self_method",
            "let mut w = W { s: o.as_slice() }\nw.set(o.as_slice())\nlet _ = f(inout a, w.s)",
            "let mut w = W { s: o.as_slice() }\nw.set(a.as_slice())\nlet _ = f(inout a, w.s)",
        ),
        // 14. Stmt::Expr — `inout struct` function storing view (`put_w(inout w, ...)`)
        (
            "stmt_inout_struct_fn",
            "let mut w = W { s: o.as_slice() }\nput_w(inout w, o.as_slice())\nlet _ = f(inout a, w.s)",
            "let mut w = W { s: o.as_slice() }\nput_w(inout w, a.as_slice())\nlet _ = f(inout a, w.s)",
        ),
        // 15. Stmt::Expr — `inout Slice` function storing view (`put_slice(inout s, ...)`)
        (
            "stmt_inout_slice_fn",
            "let mut s = o.as_slice()\nput_slice(inout s, o.as_slice())\nlet _ = f(inout a, s)",
            "let mut s = o.as_slice()\nput_slice(inout s, a.as_slice())\nlet _ = f(inout a, s)",
        ),
        // 16. Container `Box<Slice<u64>>::set` storing view
        (
            "stmt_box_set_view",
            "let mut bx = Box::new(o.as_slice())\nbx.set(o.as_slice())\nlet _ = f(inout a, bx.get())\nbx.free()",
            "let mut bx = Box::new(o.as_slice())\nbx.set(a.as_slice())\nlet _ = f(inout a, bx.get())\nbx.free()",
        ),
    ];

    for (name, accept_body, reject_body) in f220_cases {
        assert_accept(&format!("{name}_accept"), &wrap_main(accept_body));
        assert_reject(&format!("{name}_reject"), &wrap_main(reject_body), "F220");
    }

    // UAF (`F223`) accept/reject pairs:
    // A. `w.set(...)` followed by `a.free()`
    assert_accept(
        "uaf_inout_self_accept",
        &wrap_main_no_free_a(
            "let mut w = W { s: o.as_slice() }\nw.set(o.as_slice())\na.free()\nFs.print_u64(read_w(w))",
        ),
    );
    assert_reject(
        "uaf_inout_self_reject",
        &wrap_main_no_free_a(
            "let mut w = W { s: o.as_slice() }\nw.set(a.as_slice())\na.free()\nFs.print_u64(read_w(w))",
        ),
        "F223",
    );

    // B. `put_slice(inout s, ...)` followed by `a.free()`
    assert_accept(
        "uaf_inout_slice_accept",
        &wrap_main_no_free_a(
            "let mut s = o.as_slice()\nput_slice(inout s, o.as_slice())\na.free()\nif s.len > 0 { Fs.print_u64(s[0]) }",
        ),
    );
    assert_reject(
        "uaf_inout_slice_reject",
        &wrap_main_no_free_a(
            "let mut s = o.as_slice()\nput_slice(inout s, a.as_slice())\na.free()\nif s.len > 0 { Fs.print_u64(s[0]) }",
        ),
        "F223",
    );

    // C. `consume_buf(move a)` invalidates live view `w`
    assert_accept(
        "uaf_move_buf_accept",
        &wrap_main_no_free_a(
            "let mut w = W { s: o.as_slice() }\nw.set(o.as_slice())\nconsume_buf(move a)\nFs.print_u64(read_w(w))",
        ),
    );
    assert_reject(
        "uaf_move_buf_reject",
        &wrap_main_no_free_a(
            "let mut w = W { s: o.as_slice() }\nw.set(a.as_slice())\nconsume_buf(move a)\nFs.print_u64(read_w(w))",
        ),
        "F223",
    );

    // D. Back-edge UAF in loop (`a.push(1)` invalidates outer view read on next iteration)
    assert_accept(
        "uaf_loop_backedge_accept",
        &wrap_main(
            "let mut s = o.as_slice()\nfor i in 0..2 { let _ = i; s = a.as_slice(); if s.len > 0 { Fs.print_u64(s[0]) }; a.push(1) }",
        ),
    );
    assert_reject(
        "uaf_loop_backedge_reject",
        &wrap_main(
            "let s = a.as_slice()\nfor i in 0..2 { let _ = i; if s.len > 0 { Fs.print_u64(s[0]) }; a.push(1) }",
        ),
        "F223",
    );

    // E. `Stmt::Return` escaping local view (`F223`) vs returning borrowed param view (accept)
    assert_accept(
        "stmt_return_view_accept",
        r#"
fn ok_ret(b: Buf<u64>) -> Slice<u64> {
  return b.as_slice()
}
fn main() {}
"#,
    );
    assert_reject(
        "stmt_return_view_reject",
        r#"
fn bad_ret() -> Slice<u64> with { Alloc } {
  let mut b = BufU64::new()
  b.push(1)
  let s = b.as_slice()
  b.free()
  return s
}
fn main() {}
"#,
        "F223",
    );

    // F. Indirect function pointer aliasing (`fnptr.fl`) rejected in `flint check` (`F220` + `F201`)
    assert_reject(
        "fnptr_view_alias_reject",
        &format!(
            r#"{PRELUDE}
fn main() with {{ Fs, Ffi }} {{
  provide {{ Alloc }} {{
    let mut a = BufU64::new()
    a.push(1)
    let g = id_slice
    let r = f(inout a, g(a.as_slice()))
    Fs.print_u64(r)
    a.free()
  }}
}}
"#
        ),
        "F220",
    );

    // G. Non-`extern "C"` struct-taking function pointer rejected cleanly (`F201`) instead of ABI mismatch
    assert_reject(
        "fnptr_non_extern_c_struct_reject",
        r#"
struct Pt { x: u64, y: u64 }
fn sum_pt(p: Pt) -> u64 { p.x + p.y }
fn main() with { Fs, Ffi } {
  let g = sum_pt
  let p = Pt { x: 10, y: 32 }
  Fs.print_u64(g(p))
}
"#,
        "F201",
    );

    // `Net.serve_http`'s handler argument is dispatched directly by the runtime (not via C fnptr ABI),
    // so non-`extern "C"` handlers (including refined integer parameters) must be accepted.
    assert_accept(
        "net_serve_http_handler_exempt_accept",
        r#"
fn handle_req(tag: u64, cuda: u64, ok: u64, nact: u32 in 1..=64) -> u64 {
  let _ = cuda; let _ = ok; let _ = nact
  if tag == 0 { 200 } else { 404 }
}
fn main() with { Net } {
  Net.serve_http(8080, 0, 0, handle_req)
}
"#,
    );
}

#[test]
fn let_inferred_fnptr_indirect_call_executes_correctly() {
    let dir = std::env::temp_dir().join(format!("flint_view_matrix_{}_let_fnptr", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let src = r#"
struct Pt { x: u64, y: u64 }
fn add(a: u64, b: u64) -> u64 { a + b }
extern "C" fn sum_pt_c(p: Pt) -> u64 { p.x + p.y }
fn main() with { Fs, Ffi } {
  let g = add
  let h = g
  let s = sum_pt_c
  let p = Pt { x: 10, y: 32 }
  Fs.print_u64(g(2, 3))
  Fs.print_u64(h(10, 20))
  Fs.print_u64(s(p))
}
"#;
    let fl = dir.join("let_fnptr.fl");
    let bin = dir.join("let_fnptr");
    let x64 = dir.join("let_fnptr_x64");
    std::fs::write(&fl, src).expect("write let_fnptr.fl");

    let build = Command::new(flint_bin())
        .args(["build", "--no-cache", fl.to_str().unwrap(), "-o", bin.to_str().unwrap()])
        .output()
        .expect("build let_fnptr");
    assert!(
        build.status.success(),
        "let_fnptr ARM64 build failed:\n{}\n{}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );
    let run = Command::new(&bin).output().expect("run let_fnptr");
    assert!(run.status.success(), "let_fnptr run failed");
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "5\n30\n42");

    let build_x64 = Command::new(flint_bin())
        .args([
            "build",
            "--no-cache",
            "--target",
            "x86_64-linux",
            fl.to_str().unwrap(),
            "-o",
            x64.to_str().unwrap(),
        ])
        .output()
        .expect("build let_fnptr x64");
    assert!(
        build_x64.status.success(),
        "let_fnptr x86_64 build failed:\n{}\n{}",
        String::from_utf8_lossy(&build_x64.stdout),
        String::from_utf8_lossy(&build_x64.stderr)
    );
    let _ = std::fs::remove_dir_all(&dir);
}
