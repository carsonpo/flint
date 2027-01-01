#![forbid(unsafe_code)]
//! Proofs in files that other files import with a name (`use "x.fl" as x`), in the compiler and in
//! `flint-check-proof`.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn run(dir: &Path, bin: &str, args: &[&str]) -> Output {
    let exe = Path::new(env!("CARGO_BIN_EXE_flint")).with_file_name(bin);
    Command::new(exe).current_dir(dir).args(args).output().unwrap()
}

fn text(out: &Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr))
}

fn dir(name: &str, files: &[(&str, &str)]) -> PathBuf {
    let d = std::env::temp_dir().join(format!("flint_named_{}_{name}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    for (f, src) in files {
        std::fs::write(d.join(f), src).unwrap();
    }
    d
}

fn prove(d: &Path) -> (bool, String) {
    let out = run(d, "flint", &["explain", "--proof", "--no-cache", "--emit-proof-trace", "t.json", "main.fl"]);
    (out.status.success(), text(&out))
}

fn recheck(d: &Path) -> (bool, String) {
    let out = run(d, "flint-check-proof", &["t.json", "--source", "main.fl"]);
    (out.status.success(), text(&out))
}

/// The two programs accept the proofs.
fn accept(name: &str, files: &[(&str, &str)]) -> PathBuf {
    let d = dir(name, files);
    let (ok, msg) = prove(&d);
    assert!(ok, "{name}: the compiler\n{msg}");
    let (ok, msg) = recheck(&d);
    assert!(ok, "{name}: the checker\n{msg}");
    d
}

fn reject(name: &str, files: &[(&str, &str)], why: &str) {
    let (ok, msg) = prove(&dir(name, files));
    assert!(!ok && msg.contains(why), "{name}\n{msg}");
}

/// Each name that a proof can use: a constant, a spec function, a lemma, a type and a method.
const LIB: &str = "const LIM: u64 = 9
pub opaque spec fn dbl(a: u64) -> u64
  requires a < 1000
{ a + a }
pub lemma dbl_le(a: u64)
  requires a < LIM
  ensures dbl(a) <= 16
{ reveal dbl(a) assert dbl(a) == a + a omega }
pub fn twice(a: u64) -> u64
  requires a < 9
  ensures result == dbl(a) && result <= 16
{ reveal dbl(a) a + a } proof { assert LIM == 9 by_cases (a < LIM) { use_lemma dbl_le(a) omega } else { omega } }
pub struct P { x: u64 }
impl P { pub fn twice(self) -> u64
  requires self.x < LIM
  ensures result == self.x + LIM
{ self.x + LIM } proof { omega } }
enum E { P(P), Nothing }
pub fn count(xs: Slice<u8>) -> u64
  ensures result == xs.len
{ let mut count: u64 = 0
  while count < xs.len invariant count <= xs.len decreases xs.len - count { count = count + 1 }
  count } proof { omega }
";

#[test]
fn a_file_with_a_name_keeps_its_proofs() {
    accept("alone", &[("main.fl", LIB)]);
    accept("lib", &[("lib.fl", LIB), ("main.fl", "use \"lib.fl\" as lib
fn f(a: u64, xs: Slice<u8>) -> u64
  requires a < 9 && xs.len < 100
  ensures result <= 116
{ lib::twice(a) + lib::count(xs) } proof { omega }
")]);
    for (name, from, to) in [
        ("lib_lemma", "ensures dbl(a) <= 16", "ensures dbl(a) <= 15"),
        ("lib_const", "assert LIM == 9", "assert LIM == 8"),
        ("lib_method", "result == self.x + LIM", "result == self.x + 8"),
    ] {
        assert!(LIB.contains(from));
        reject(name, &[("lib.fl", &LIB.replace(from, to)), ("main.fl", "use \"lib.fl\" as lib\n")], "F401");
    }
}

#[test]
fn a_proof_can_use_a_lemma_of_another_file() {
    let main = "use \"lib.fl\" as lib
theorem t(a: u64)
  requires a < 9
  ensures lib::dbl(a) < 17
{ use_lemma lib::dbl_le(a) omega }
theorem r(a: u64)
  requires a < 9
  ensures lib::dbl(a) == 2 * a
{ reveal lib::dbl(a) omega }
fn f(a: u64) -> u64
  requires a < 9
  ensures result == 2 * a
{ reveal lib::dbl(a) lib::twice(a) } proof { omega }
";
    accept("lemma", &[("lib.fl", LIB), ("main.fl", main)]);
    for (name, from, to) in [
        ("lemma_false", "< 17", "< 16"),
        ("lemma_not_used", "use_lemma lib::dbl_le(a) ", ""),
        ("reveal_false", "ensures lib::dbl(a) == 2 * a", "ensures lib::dbl(a) == 3 * a"),
        ("reveal_not_used", "{ reveal lib::dbl(a) omega }", "{ omega }"),
    ] {
        assert!(main.contains(from));
        reject(name, &[("lib.fl", LIB), ("main.fl", &main.replacen(from, to, 1))], "F401");
    }
    reject("lemma_unknown", &[("lib.fl", LIB), ("main.fl", &main.replace("lib::dbl_le", "lib::no_lemma"))], "no_lemma");
}

const A: &str = "pub const K: u64 = 1
fn h(x: u64) -> u64
  requires x < 5
  ensures result == x + 1
{ x + 1 } proof { omega }
pub fn f(x: u64) -> u64
  requires x < 5
  ensures result == x + 1
{ h(x) } proof { omega }
";

const TWO: &str = "use \"a.fl\" as a
use \"b.fl\" as b
fn g(x: u64) -> u64
  requires x < 5
  ensures result == 2 * x + 3
{ a::f(x) + b::f(x) } proof { omega }
theorem t(x: u64)
  requires x < 2 * a::K + b::K
  ensures x < 4
{ omega }
";

#[test]
fn two_files_can_have_the_same_names() {
    let b = A.replace("= 1", "= 2").replace("x + 1", "x + 2");
    let files = [("a.fl", A), ("b.fl", b.as_str()), ("main.fl", TWO)];
    let d = accept("two", &files);
    reject("two_false", &[files[0], files[1], ("main.fl", &TWO.replace("x < 4", "x < 3"))], "F401");
    reject("two_exchanged", &[files[0], files[1], ("main.fl", &TWO.replace("2 * a::K + b::K", "2 * b::K + a::K"))], "F401");

    // The trace is correct for the files above only. It has no hash of an import, so the checker
    // must find the difference in the questions.
    for (file, new) in [
        ("a.fl", A.replace("K: u64 = 1", "K: u64 = 2")),
        ("b.fl", b.replace("K: u64 = 2", "K: u64 = 1")),
        ("b.fl", A.to_string()),
        ("a.fl", A.replace("result == x + 1\n{ h", "result == x + 1 && result > 0\n{ h")),
    ] {
        let old = std::fs::read_to_string(d.join(file)).unwrap();
        std::fs::write(d.join(file), &new).unwrap();
        let (ok, msg) = recheck(&d);
        assert!(!ok && msg.contains("source-binding FAIL"), "{file}: {new}\n{msg}");
        std::fs::write(d.join(file), old).unwrap();
    }
    assert!(recheck(&d).0);
}

/// With no name, the names of the two files are in one list, as before.
#[test]
fn files_with_no_name_cannot_have_the_same_names() {
    let d = accept("flat", &[("a.fl", A), ("main.fl", "use \"a.fl\"\ntheorem t()\n  ensures K == 1\n{ omega }\n")]);
    std::fs::write(d.join("a.fl"), format!("{A}pub const K: u64 = 2\n")).unwrap();
    let (ok, msg) = recheck(&d);
    assert!(!ok && msg.contains("duplicate constant `K`"), "{msg}");
}

#[test]
fn the_checker_does_not_guess() {
    let d = accept("guess", &[("a.fl", A), ("main.fl", "use \"a.fl\" as a\ntheorem t()\n  ensures a::K == 1\n{ omega }\n")]);
    for (extra, why) in [
        ("fn u(K: u64) -> u64 { K }\n", "a constant and a local variable have the name `K`"),
        ("fn u$q$v(x: u64) -> u64 { x }\n", "contains `$`"),
        ("use \"main.fl\" as m\n", "circular"),
    ] {
        std::fs::write(d.join("a.fl"), format!("{A}{extra}")).unwrap();
        let (ok, msg) = recheck(&d);
        assert!(!ok && msg.contains(why), "{extra}\n{msg}");
    }
}
