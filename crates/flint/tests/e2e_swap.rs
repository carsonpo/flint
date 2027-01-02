//! `swap(i, j)` on buffers and arrays, and the programs that the compiler must refuse.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

mod common;
use common::has_x86_host;

fn flint(args: &[&str]) -> Output {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    Command::new(env!("CARGO_BIN_EXE_flint")).current_dir(root).args(args).output().unwrap()
}

fn text(out: &Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr))
}

fn refuse(name: &str, src: &str, want: &str) {
    let file = format!("flint_refuse_{name}_{}.fl", std::process::id());
    let path: PathBuf = std::env::temp_dir().join(file);
    std::fs::write(&path, src).unwrap();
    let out = flint(&["check", path.to_str().unwrap()]);
    let _ = std::fs::remove_file(&path);
    let got = text(&out);
    assert!(!out.status.success() && got.contains(want), "{name}: wanted `{want}`, got:\n{got}");
}

#[test]
fn swap_exchanges_two_elements() {
    let mut targets = vec!["arm64", "wasm32"];
    if has_x86_host() {
        targets.push("x86_64-linux");
    }
    for target in targets {
        let out = flint(&["test", "tests/swap/swap.fl", "--target", target]);
        assert!(out.status.success(), "{}", text(&out));
    }
}

#[test]
fn swap_needs_indexes_in_range() {
    let guard = "fn f(inout b: Buf<u8>, i: usize, j: usize) { if i < b.len { b.swap(i, j) } }";
    refuse("one_guard", guard, "cannot prove `j < b.len`");
    refuse("array_end", "fn f(inout a: [3]u8) { a.swap(0, 3) }", "not proven `< 3`");
    refuse("signed", "fn f(inout a: [3]u8, i: i64) { if i < 3 { a.swap(0, i) } }", "not proven `< 3`");
    let pop = "fn f(inout b: Buf<u8>, i: usize) { if i < b.len { let x = b.pop(); b.swap(i, i) } }";
    refuse("after_pop", pop, "cannot prove `i < b.len`");
}

#[test]
fn swap_needs_a_place_that_can_change() {
    refuse("immutable", "fn f(a: [3]u8) { a.swap(0, 1) }", "cannot call `swap` on immutable `a`");
    let constant = "const T: [2]u8 = [1, 2]\nfn f() { T.swap(0, 1) }";
    refuse("constant", constant, "cannot call `swap` on constant `T`");
    let temporary = "fn g() -> [2]u8 { [1, 2] }\nfn f() { g().swap(0, 1) }";
    refuse("temporary", temporary, "`swap` needs a variable");
    refuse("slice", "fn f(s: Slice<u8>) { if s.len > 1 { s.swap(0, 1) } }", "has no method `swap`");
    let spawn = "fn f() with { Tasks } {\n  let mut a: [2]u8 = [1, 2]\n  scope { spawn { a.swap(0, 1) } }\n}";
    refuse("spawn", spawn, "inside `spawn`");
}

#[test]
fn a_proof_does_not_ignore_swap() {
    let src = "fn f() -> u64 ensures result == 1 {\n  let mut a: [2]u64 = [1, 2]\n  a.swap(0, 1)\n  a[0]\n} proof { omega }";
    refuse("proof", src, "unsupported method call `.swap()`");
}

/// The checker accepted this, so a function could change an array that it only borrowed.
#[test]
fn an_element_of_an_immutable_array_cannot_change() {
    refuse("param", "fn f(a: [2]u64) { a[0] = 5 }", "immutable array `a`");
    refuse("local", "fn f() -> u64 {\n  let a: [2]u64 = [1, 2]\n  a[0] = 5\n  a[0]\n}", "immutable array `a`");
}

#[test]
fn size_of_needs_one_type() {
    refuse("no_type", "fn f() -> usize { size_of() }", "`size_of` takes 1 type");
    refuse("value", "fn f() -> usize { size_of::<u8>(3) }", "`size_of` takes 1 type");
    refuse("unknown", "fn f() -> usize { size_of::<Zork>() }", "unknown type `Zork`");
    let proof = "fn f() -> usize ensures result == 1 { size_of::<u8>() } proof { omega }";
    refuse("size_proof", proof, "unsupported call `size_of`");
}
