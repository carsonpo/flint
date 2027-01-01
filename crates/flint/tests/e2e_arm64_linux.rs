//! Programs for `arm64-linux`: the file itself on every computer, and the library's tests on Linux
//! for ARM64 or where Docker can run such a container.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(2).unwrap().to_path_buf()
}

fn flint(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_flint"))
        .current_dir(root())
        .args(args)
        .output()
        .expect("run flint")
}

fn text(o: &Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))
}

fn can_run() -> bool {
    if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
        return true;
    }
    Command::new("docker")
        .args(["run", "--rm", "--platform", "linux/arm64", "debian:bookworm-slim", "uname", "-m"])
        .output()
        .is_ok_and(|o| String::from_utf8_lossy(&o.stdout).trim() == "aarch64")
}

/// Run the tests in each file, the files at the same time.
fn run_tests(files: &[(&str, usize)]) {
    if !can_run() {
        println!("[ARM64 Linux SKIPPED] {files:?}: no Docker for linux/arm64");
        return;
    }
    std::thread::scope(|s| {
        for &(file, count) in files {
            s.spawn(move || {
                let out = flint(&["test", "--target", "arm64-linux", "--jobs", "2", file]);
                let shown = text(&out);
                assert!(out.status.success(), "{file}:\n{shown}");
                assert!(shown.contains(&format!("OK: {count} test(s) passed")), "{file}:\n{shown}");
            });
        }
    });
}

#[test]
fn the_library_on_arm64_linux() {
    run_tests(&[
        ("std/sys_tests.fl", 4),
        ("std/net_http_ws_tests.fl", 5),
        ("std/sync_tests.fl", 6),
        ("std/math_tests.fl", 4),
        ("std/hash_tests.fl", 5),
    ]);
}

#[test]
fn values_and_fma_on_arm64_linux() {
    run_tests(&[("tests/wrong_code/values.fl", 9), ("tests/wrong_code/fma.fl", 4)]);
}

#[test]
fn the_file_is_an_arm64_elf_program_and_nothing_else_can_be_made() {
    let dir = std::env::temp_dir().join(format!("flint_arm64_linux_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (fl, exe) = (dir.join("a.fl"), dir.join("a"));
    std::fs::write(&fl, "fn main() -> i32 { 7 }\n").unwrap();
    let build = |emit: &str| {
        flint(&[
            "build", "--no-cache", "--target", "arm64-linux", "--emit", emit,
            fl.to_str().unwrap(), "-o", exe.to_str().unwrap(),
        ])
    };
    let refused = build("cdylib");
    assert!(!refused.status.success());
    assert!(text(&refused).contains("`arm64-linux` makes executables"), "{}", text(&refused));
    let made = build("exe");
    assert!(made.status.success(), "{}", text(&made));
    let b = std::fs::read(&exe).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(&b[..5], b"\x7fELF\x02", "a 64-bit ELF file");
    assert_eq!(u16::from_le_bytes([b[18], b[19]]), 183, "for AArch64");
}
