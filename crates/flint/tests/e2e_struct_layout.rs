//! A struct has the layout of C. The programs are in `tests/layout`.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

mod common;
use common::has_x86_host;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

fn ok(out: Output) {
    let all = [out.stdout, out.stderr].concat();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&all));
}

fn flint(args: &[&str]) {
    ok(Command::new(env!("CARGO_BIN_EXE_flint")).current_dir(root()).args(args).output().unwrap());
}

#[test]
fn fields_of_each_size_keep_their_values() {
    for file in ["tests/layout/fields.fl", "tests/layout/size_of.fl"] {
        flint(&["test", file, "--target", "arm64"]);
        flint(&["test", file, "--target", "wasm32"]);
    }
    if has_x86_host() {
        flint(&["test", "tests/layout/fields.fl", "--target", "x86_64-linux"]);
    }
}

#[test]
fn c_and_python_read_the_same_fields() {
    let dir = std::env::temp_dir().join(format!("flint_layout_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let at = |name: &str| dir.join(name).to_str().unwrap().to_string();
    for (emit, file) in [("header", "c.h"), ("staticlib", "libc_layout.a"), ("py", "c.py")] {
        flint(&["build", "tests/layout/c.fl", "--emit", emit, "-o", &at(file)]);
    }
    let src = root().join("tests/layout");
    let mut clang = Command::new("clang");
    clang.args(["-Wall", "-Werror", "-I", &at("")]).arg(src.join("use_c.c"));
    ok(clang.args([&at("libc_layout.a"), "-o", &at("c_test")]).output().unwrap());
    ok(Command::new(at("c_test")).output().unwrap());
    let mut python = Command::new("python3");
    ok(python.arg(src.join("use_c.py")).env("PYTHONPATH", &dir).output().unwrap());
    let _ = std::fs::remove_dir_all(&dir);
}
