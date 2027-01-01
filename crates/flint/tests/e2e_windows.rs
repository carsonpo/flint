//! Programs for `x86_64-windows`: the file itself on every computer, and the program under Wine where
//! Docker has the image (see docs/CLI.md) or `FLINT_WINDOWS_RUNNER` names a runner.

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

/// Build `src` and give the program, or the message of the compiler.
fn build(tag: &str, src: &str, options: &[&str]) -> Result<Vec<u8>, String> {
    let dir = std::env::temp_dir().join(format!("flint_windows_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (fl, exe) = (dir.join("a.fl"), dir.join("a.exe"));
    std::fs::write(&fl, src).unwrap();
    let mut args = vec!["build", "--no-cache", "--target", "windows", fl.to_str().unwrap()];
    args.extend(["-o", exe.to_str().unwrap()]);
    args.extend(options);
    let out = flint(&args);
    let result = if out.status.success() {
        Ok(std::fs::read(&exe).unwrap())
    } else {
        Err(text(&out))
    };
    let _ = std::fs::remove_dir_all(&dir);
    result
}

fn can_run() -> bool {
    if cfg!(windows) || std::env::var("FLINT_WINDOWS_RUNNER").is_ok_and(|r| !r.trim().is_empty()) {
        return true;
    }
    let image = std::env::var("FLINT_WINE_IMAGE").unwrap_or_else(|_| "flint-wine-test".to_string());
    Command::new("docker")
        .args(["image", "inspect", &image])
        .output()
        .is_ok_and(|o| o.status.success())
}

/// Run the tests in `file` on Windows.
fn run_tests(file: &str, count: usize) {
    if !can_run() {
        println!("[Windows SKIPPED] {file}: no Docker image with Wine and no FLINT_WINDOWS_RUNNER");
        return;
    }
    let out = flint(&["test", "--target", "x86_64-windows", "--jobs", "4", file]);
    let shown = text(&out);
    assert!(out.status.success(), "{file}:\n{shown}");
    assert!(shown.contains(&format!("OK: {count} test(s) passed")), "{file}:\n{shown}");
}

#[test]
fn calls_between_flint_and_c() {
    run_tests("crates/flint/tests/windows/abi.fl", 11);
}

#[test]
fn large_frames() {
    run_tests("crates/flint/tests/windows/frames.fl", 4);
}

#[test]
fn the_library_on_windows() {
    run_tests("crates/flint/tests/windows/std.fl", 8);
}

#[test]
fn the_library_with_names() {
    run_tests("crates/flint/tests/windows/named.fl", 3);
    for name in ["env", "fs", "io", "net", "process", "sync", "thread", "tls"] {
        let src = format!("use \"std/{name}.fl\" as part\nfn main() {{}}\n");
        build(&format!("named_{name}"), &src, &[]).unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}

#[test]
fn library_tests_for_all_systems() {
    run_tests("std/sys_tests.fl", 3);
    run_tests("std/net_http_ws_tests.fl", 5);
    run_tests("std/sync_tests.fl", 6);
}

fn u32_at(b: &[u8], at: usize) -> usize {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) as usize
}

fn has(b: &[u8], what: &str) -> bool {
    b.windows(what.len()).any(|w| w == what.as_bytes())
}

#[test]
fn a_program_names_only_the_libraries_that_it_uses() {
    let src = r#"
@cfg(windows) @link(lib = "user32") @link_name("GetSystemMetrics")
extern "C" fn metrics(index: i32) -> i32 with { Ffi }
@cfg(windows) @link(lib = "ole32") @link_name("CoInitializeEx")
extern "C" fn unused(reserved: u64, flags: u32) -> i32 with { Ffi }
fn main() -> u64 with { Ffi } { metrics(0) as u64 }
"#;
    let console = build("libs", src, &[]).unwrap();
    assert!(has(&console, "user32.dll\0") && has(&console, "GetSystemMetrics\0"));
    assert!(!has(&console, "ole32.dll"));
    let gui = build("gui", src, &["--gui"]).unwrap();
    let pe = u32_at(&console, 0x3c);
    assert_eq!(&console[pe..pe + 6], b"PE\0\0\x64\x86");
    let subsystem = pe + 24 + 68;
    assert_eq!((console[subsystem], gui[subsystem]), (3, 2));
}

#[test]
fn a_c_function_without_a_library_is_an_error() {
    let src = "@link_name(\"fork\")\nextern \"C\" fn fork() -> i32 with { Ffi }\n\
               fn main() -> u64 with { Ffi } { fork() as u64 }\n";
    let e = build("fork", src, &[]).unwrap_err();
    assert!(e.contains("`fork` is not in the C library of Windows"), "{e}");
}

#[test]
fn options_that_do_not_fit_the_target_are_errors() {
    let e = build("cdylib", "fn main() {}\n", &["--emit", "cdylib"]).unwrap_err();
    assert!(e.contains("`x86_64-windows` makes executables"), "{e}");
    let out = flint(&["build", "--gui", "examples/avx_kernels.fl"]);
    assert!(!out.status.success() && text(&out).contains("--gui is an option for"), "{}", text(&out));
}
