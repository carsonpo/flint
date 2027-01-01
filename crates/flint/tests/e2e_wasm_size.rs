#![forbid(unsafe_code)]
//! What the size of a WebAssembly file and of its stack depend on: zeros in constants take no
//! room in the file, `--stack-size` sets the stack, and `-Os` and `-Oz` change nothing else.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// `big_array` uses one of 100,000 bytes on the stack; `table` holds one in the data.
const SOURCE: &str = r#"
const TABLE: [300000]u8 = [0; 300000]

@export
fn table(i: u64) -> u64 {
  if i < 300000 { TABLE[i as usize] as u64 } else { 9 }
}

@export
fn big_array(seed: u64) -> u64 {
  let mut all: [100000]u8 = [0; 100000]
  let mut i: u64 = 0
  while i < 100000 decreases 100000 - i {
    all[i as usize] = ((i * 31 + seed) & 255) as u8
    i = i + 1
  }
  let mut sum: u64 = 0
  i = 0
  while i < 100000 decreases 100000 - i {
    sum = sum * 17 + (all[i as usize] as u64)
    i = i + 1
  }
  sum
}

@export
fn divide(a: i64, b: i64) -> i64 { if b != 0 { a / b } else { 0 } }
"#;

const SCRIPT: &str = r#"
const fs = require("fs");
const instance = new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(process.argv[2])));
const x = instance.exports;
const run = (name, ...args) => {
  try { return `${name} ${BigInt.asUintN(64, x[name](...args))}`; } catch (e) { return `${name}: ${e.message}`; }
};
console.log([
  run("table", 5n), run("table", 299999n), run("table", 300000n),
  run("big_array", 3n), run("big_array", 255n), run("table", 7n), run("table", 299999n),
  run("divide", 50n, 7n), run("divide", 1n, 0n), run("divide", -(1n << 63n), -1n),
].join("\n"));
"#;

struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Dir {
        let dir = std::env::temp_dir().join(format!("flint_wasm_size_{tag}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a.fl"), SOURCE).unwrap();
        std::fs::write(dir.join("run.cjs"), SCRIPT).unwrap();
        Dir(dir)
    }

    fn build(&self, flags: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_flint"))
            .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
            .args(["build", "--no-cache"])
            .arg(self.0.join("a.fl"))
            .args(flags)
            .arg("-o")
            .arg(self.0.join("a.wasm"))
            .output()
            .expect("run flint")
    }

    /// Builds with these flags: the size of the file, and what the program does.
    fn result(&self, flags: &[&str]) -> (usize, String) {
        let out = self.build(&[&["--target", "wasm32", "--no-glue"], flags].concat());
        assert!(out.status.success(), "{flags:?}: {}", String::from_utf8_lossy(&out.stderr));
        let wasm = self.0.join("a.wasm");
        let run = Command::new("node").arg(self.0.join("run.cjs")).arg(&wasm).output().expect("run node");
        assert!(run.status.success(), "{flags:?}: {}", String::from_utf8_lossy(&run.stderr));
        let size = std::fs::metadata(&wasm).unwrap().len() as usize;
        (size, String::from_utf8(run.stdout).unwrap())
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn a_larger_stack_and_a_table_of_zeros_are_not_in_the_file() {
    let dir = Dir::new("same");
    let stack = ["--stack-size", "262144"];
    let (plain, expected) = dir.result(&stack);
    assert!(plain < 300_000, "{plain} bytes");
    assert!(expected.contains("divide 7\ndivide 0\ndivide"), "{expected}");
    assert!(expected.starts_with("table 0\ntable 0\ntable 9\nbig_array "), "{expected}");
    for level in ["-Os", "-Oz"] {
        let (small, got) = dir.result(&[&stack[..], &[level]].concat());
        assert_eq!(got, expected, "{level}");
        assert!(small < 2000, "{level}: {small} bytes");
        // The size of the stack is only a number in the file.
        let (default, _) = dir.result(&[level]);
        assert!(small.abs_diff(default) <= 8, "{level}: {small} and {default} bytes");
    }
}

#[test]
fn stack_sizes_that_make_no_sense_are_refused() {
    let dir = Dir::new("refused");
    for size in ["0", "1023", "1073741825", "64k", "-1"] {
        let out = dir.build(&["--target", "wasm32", "--stack-size", size]);
        let text = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(!out.status.success() && text.contains("from 1024 to 1073741824"), "{size}: {text}");
    }
    let out = dir.build(&["--target", "arm64", "--stack-size", "65536"]);
    let text = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(!out.status.success() && text.contains("only for `--target wasm32`"), "{text}");
}
