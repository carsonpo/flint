//! Programs that once compiled to wrong code with no error. The cases are in `tests/wrong_code`.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

mod common;
use common::{X86_HOST, has_x86_host};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

fn flint(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_flint")).current_dir(root()).args(args).output().unwrap()
}

fn text(out: &Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr))
}

/// Builds `src` for Linux, runs it on the x86-64 computer and gives its output.
fn run_on_x86(src: &str, tag: &str) -> Option<String> {
    if !has_x86_host() {
        return None;
    }
    let name = format!("flint_wrong_code_{tag}_{}", std::process::id());
    let elf = std::env::temp_dir().join(&name);
    let out = flint(&["build", src, "--target", "x86_64-linux", "-o", elf.to_str().unwrap()]);
    assert!(out.status.success(), "{}", text(&out));
    let copy = Command::new("scp").args(["-q", "-o", "BatchMode=yes"]).arg(&elf).arg(format!("{X86_HOST}:/tmp/{name}")).status();
    assert!(copy.unwrap().success());
    let _ = std::fs::remove_file(&elf);
    let cmd = format!("/tmp/{name}; rc=$?; rm -f /tmp/{name}; exit $rc");
    let out = Command::new("ssh").args(["-o", "BatchMode=yes", X86_HOST, &cmd]).output().unwrap();
    assert!(out.status.success(), "{}", text(&out));
    Some(text(&out))
}

/// A `main` that runs the tests of `file`, because `flint test` has no remote computer.
fn tests_as_main(file: &str, effects: &str) -> PathBuf {
    let src = std::fs::read_to_string(root().join(file)).unwrap();
    let (mut out, mut calls) = (String::new(), String::new());
    for line in src.lines() {
        if line.starts_with("test \"") {
            let n = calls.lines().count();
            out += &format!("fn case{n}() with {{ {effects} }} {{\n");
            calls += &format!("  case{n}()\n");
        } else {
            out += line;
            out.push('\n');
        }
    }
    out += &format!("fn main() -> i32 with {{ {effects} }} {{\n{calls}  0\n}}\n");
    let stem = Path::new(file).file_stem().unwrap().to_str().unwrap();
    let path = std::env::temp_dir().join(format!("flint_{stem}_main_{}.fl", std::process::id()));
    std::fs::write(&path, out).unwrap();
    path
}

#[test]
fn a_value_from_itself_keeps_its_old_parts() {
    for target in ["arm64", "wasm32"] {
        let out = flint(&["test", "tests/wrong_code/values.fl", "--target", target]);
        assert!(out.status.success(), "{}", text(&out));
    }
    let main = tests_as_main("tests/wrong_code/values.fl", "Alloc");
    run_on_x86(main.to_str().unwrap(), "values");
    let _ = std::fs::remove_file(main);
}

#[test]
fn fma_rounds_one_time() {
    let out = flint(&["test", "tests/wrong_code/fma.fl"]);
    assert!(out.status.success(), "{}", text(&out));
    let main = tests_as_main("tests/wrong_code/fma.fl", "Alloc");
    run_on_x86(main.to_str().unwrap(), "fma");
    let _ = std::fs::remove_file(main);
}

/// Build and run the program here and on x86-64, and compare the words that it prints.
fn prints(file: &str, want: &str) {
    let words = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ");
    let path = format!("tests/wrong_code/{file}.fl");
    let exe = std::env::temp_dir().join(format!("flint_{file}_{}", std::process::id()));
    let out = flint(&["build", &path, "-o", exe.to_str().unwrap()]);
    assert!(out.status.success(), "{}", text(&out));
    let got = text(&Command::new(&exe).output().unwrap());
    let _ = std::fs::remove_file(&exe);
    assert_eq!(words(&got), want);
    if let Some(got) = run_on_x86(&path, file) {
        assert_eq!(words(&got), want);
    }
}

#[test]
fn move_self_drops_one_time() {
    prints("drops", "1 2 3 4 5 6 7 8 9 11 111 12 10 0");
}

#[test]
fn a_variable_with_the_name_of_a_moved_one_is_dropped() {
    prints("shadowed_drops", "101 2 103 4 105 6 107 8 120 121 30 0");
}

/// An assignment to a field or to an element did not record the move, so the value was dropped again.
#[test]
fn a_value_that_moves_to_another_place_is_dropped_one_time() {
    let want: Vec<String> = (1..30).chain([0]).map(|n| n.to_string()).collect();
    prints("moves_into_places", &want.join(" "));
}

#[test]
fn assert_without_a_proof_is_an_error() {
    let check = |name: &str, src: &str| {
        let path = std::env::temp_dir().join(format!("flint_assert_{name}_{}.fl", std::process::id()));
        std::fs::write(&path, src).unwrap();
        let out = flint(&["check", path.to_str().unwrap()]);
        let _ = std::fs::remove_file(&path);
        (out.status.success(), text(&out))
    };
    for (name, src) in [("test", "test \"t\" {\n  assert 1 == 2\n}\n"), ("fn", "fn f(x: u64) -> u64 {\n  assert x == 2\n  x\n}\n")] {
        let (ok, msg) = check(name, src);
        assert!(!ok && msg.contains("nothing proves or tests this `assert`"), "{name}: {msg}");
    }
    let (ok, msg) = check("proved", "fn f(x: u64) -> u64\n  requires x == 2\n  ensures result == 2\n{\n  assert x == 2\n  x\n} proof { omega }\n");
    assert!(ok, "{msg}");
}

/// `a[i][j] = v` wrote to a copy of `a[i]`, so the program lost the value with no error.
#[test]
fn a_store_to_an_inner_array_is_not_lost() {
    for target in ["arm64", "wasm32"] {
        let out = flint(&["test", "tests/wrong_code/nested_arrays.fl", "--target", target]);
        assert!(out.status.success(), "{}", text(&out));
    }
    let main = tests_as_main("tests/wrong_code/nested_arrays.fl", "Alloc");
    run_on_x86(main.to_str().unwrap(), "nested_arrays");
    let _ = std::fs::remove_file(main);
}
