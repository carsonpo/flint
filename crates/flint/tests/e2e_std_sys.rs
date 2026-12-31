//! End-to-End Verification Suite for Systems Stdlib:
//! - `std/fs.fl`: POSIX filesystem, linear `File`, sorted `read_dir`, `mtime_ns`, pure path helpers
//! - `std/process.fl`: `Command`, `Child`, `CmdOutput`, `current_pid`
//! - `std/io.fl`: `stdin_read`, `stdin_read_exact`, `stdin_read_line`, `stdin_read_all`,
//!   `stdout_write`/`all`, `stderr_write`/`all`, `read_lsp_frame`/`write_lsp_frame`
//! - `std/env.fl`: `args_count`/`args_get`/`args_all`, `env_get`/`set`/`remove`,
//!   `current_dir`, `temp_dir`, `current_exe`, `exit`, `now_ms`, `monotonic_ns`,
//!   `sleep_ms`, `eprint`/`eprintln`
//!
//! Runs LIVE on macOS ARM64 AND compiles `--target x86_64-linux` + executes LIVE on the x86-64 host when reachable.

#![forbid(unsafe_code)]

mod common;
use common::X86_HOST;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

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

fn hub_reachable() -> bool {
    static REACHABLE: OnceLock<bool> = OnceLock::new();
    *REACHABLE.get_or_init(|| {
        Command::new("ssh")
            .args(["-o", "ConnectTimeout=2", "-o", "BatchMode=yes", X86_HOST, "true"])
            .output()
            .is_ok_and(|o| o.status.success())
    })
}

fn build_flint_exe(tag: &str, src_path: &Path, target: Option<&str>) -> PathBuf {
    let suffix = target.unwrap_or("host");
    let out_path = std::env::temp_dir().join(format!(
        "flint_e2e_sys_{tag}_{suffix}_{}",
        std::process::id()
    ));
    let mut cmd = Command::new(flint_bin());
    cmd.current_dir(workspace_root()).arg("build");
    if let Some(t) = target {
        cmd.args(["--target", t]);
    }
    cmd.arg(src_path).arg("-o").arg(&out_path);
    let out = cmd.output().expect("invoke flint build");
    assert!(
        out.status.success(),
        "[{tag}/{suffix}] flint build failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    out_path
}

fn run_on_hub(
    tag: &str,
    local_elf: &Path,
    args: &[&str],
    envs: &[(&str, &str)],
    stdin_bytes: Option<&[u8]>,
) -> std::process::Output {
    let remote = format!("/tmp/flint_e2e_sys_{tag}_{}", std::process::id());
    let scp = Command::new("scp")
        .args([
            "-q",
            "-o",
            "BatchMode=yes",
            local_elf.to_str().unwrap(),
            &format!("{X86_HOST}:{remote}"),
        ])
        .status()
        .expect("scp to the x86-64 host");
    assert!(scp.success(), "[{tag}] scp to the x86-64 host failed");

    let mut remote_cmd = String::new();
    for (k, v) in envs {
        remote_cmd.push_str(&format!("{k}='{v}' "));
    }
    remote_cmd.push_str(&format!("chmod +x {remote} && "));
    for (k, v) in envs {
        remote_cmd.push_str(&format!("{k}='{v}' "));
    }
    remote_cmd.push_str(&remote);
    for a in args {
        let escaped = a.replace('\'', "'\\''");
        remote_cmd.push_str(&format!(" '{escaped}'"));
    }
    remote_cmd.push_str(&format!("; rc=$?; rm -f {remote}; exit $rc"));

    let mut child = Command::new("ssh")
        .args(["-o", "BatchMode=yes", X86_HOST, &remote_cmd])
        .stdin(if stdin_bytes.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn ssh");

    if let Some(data) = stdin_bytes {
        child.stdin.as_mut().unwrap().write_all(data).unwrap();
    }
    child.wait_with_output().expect("wait ssh")
}

#[test]
fn std_sys_1_live_suite_arm64_and_hub_linux() {
    let root = workspace_root();
    let test_file = root.join("std/sys_tests.fl");

    // 1. Live host (macOS ARM64) execution via `flint test`
    let out_arm = Command::new(flint_bin())
        .current_dir(&root)
        .args(["test", test_file.to_str().unwrap()])
        .output()
        .expect("run flint test on host");
    assert!(
        out_arm.status.success(),
        "std/sys_tests.fl failed on host:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out_arm.stdout),
        String::from_utf8_lossy(&out_arm.stderr),
    );
    let arm_stdout = String::from_utf8_lossy(&out_arm.stdout);
    assert!(
        arm_stdout.contains("4 test(s) passed"),
        "expected 4 passed tests, got:\n{arm_stdout}"
    );

    // 2. Cross-compile & verify Linux x86-64 ELF64 (and run LIVE on the x86-64 host if reachable)
    let out_x64 = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "test",
            "--target",
            "x86_64-linux",
            test_file.to_str().unwrap(),
        ])
        .output()
        .expect("run flint test --target x86_64-linux");
    if hub_reachable() {
        assert!(
            out_x64.status.success(),
            "std/sys_tests.fl failed on x86_64-linux:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out_x64.stdout),
            String::from_utf8_lossy(&out_x64.stderr),
        );
    }
}

#[test]
fn std_sys_2_io_piped_child_stdin_lines_exact_and_lsp_roundtrip() {
    let src = r#"
use "std/string.fl"
use "std/io.fl"
use "std/env.fl"

fn main() -> u64 with { Fs, Env, Ffi, Alloc } {
  let mut mode = StrBuf::new()
  defer { mode.free() }
  if let Some(m) = args_get(1) {
    mode.push_str(m.as_slice())
    m.free()
  } else {
    mode.push_str("lsp")
  }

  if str_eq(mode.as_slice(), "lines_exact") {
    let mut line = StrBuf::new()
    defer { line.free() }
    match stdin_read_line(inout line) {
      Ok(true) => {
        let _ = stdout_write_all("L1:")
        let _ = stdout_write_all(line.as_slice())
        let _ = stdout_write_all("\n")
      }
      _ => { exit(10 as i32) }
    }
    match stdin_read_line(inout line) {
      Ok(true) => {
        let _ = stdout_write_all("L2:")
        let _ = stdout_write_all(line.as_slice())
        let _ = stdout_write_all("\n")
      }
      _ => { exit(11 as i32) }
    }
    let mut chunk = BufU8::new()
    defer { chunk.free() }
    match stdin_read_exact(inout chunk, 6) {
      Ok(true) => {
        let _ = stdout_write_all("EX:")
        let _ = stdout_write_all(chunk.as_slice())
        let _ = stdout_write_all("\n")
      }
      _ => { exit(12 as i32) }
    }
    // Next read_exact(6) hits EOF after only 2 bytes -> must return Ok(false)!
    chunk.clear()
    match stdin_read_exact(inout chunk, 6) {
      Ok(false) => {
        let _ = stdout_write_all("SHORT:")
        let _ = stdout_write_all(chunk.as_slice())
        let _ = stdout_write_all("\n")
      }
      _ => { exit(13 as i32) }
    }
    let _ = stderr_write_all("STDERR_OK\n")
    exit(0 as i32)
  }

  if str_eq(mode.as_slice(), "lsp") {
    while true {
      match read_lsp_frame() {
        Ok(Some(payload)) => {
          let mut reply = StrBuf::from_slice("ECHO:")
          reply.push_str(payload.as_slice())
          payload.free()
          let _ = write_lsp_frame(reply.as_slice())
          reply.free()
        }
        Ok(None) => {
          break
        }
        Err(_) => {
          exit(20 as i32)
        }
      }
    }
    exit(0 as i32)
  }

  if str_eq(mode.as_slice(), "read_all") {
    match stdin_read_all() {
      Ok(all) => {
        let _ = stdout_write_all(all.as_slice())
        all.free()
        exit(0 as i32)
      }
      Err(_) => { exit(30 as i32) }
    }
  }

  exit(99 as i32)
  0
}
"#;

    let fl_path = std::env::temp_dir().join(format!("flint_io_child_{}.fl", std::process::id()));
    std::fs::write(&fl_path, src).expect("write io child .fl");

    let lines_input = b"alpha\nbeta\r\nXYZ123ab";
    let expected_lines_out = b"L1:alpha\nL2:beta\nEX:XYZ123\nSHORT:ab\n";

    let lsp_msg1 = r#"{"jsonrpc":"2.0","id":1,"method":"initialize"}"#;
    let lsp_msg2 = r#"{"jsonrpc":"2.0","id":2,"method":"shutdown"}"#;
    let lsp_input = format!(
        "Content-Length: {}\r\n\r\n{}Content-Type: application/vscode-jsonrpc; charset=utf-8\r\ncontent-length: {}\r\n\r\n{}",
        lsp_msg1.len(),
        lsp_msg1,
        lsp_msg2.len(),
        lsp_msg2
    );
    let r1 = format!("ECHO:{lsp_msg1}");
    let r2 = format!("ECHO:{lsp_msg2}");
    let expected_lsp_out = format!(
        "Content-Length: {}\r\n\r\n{}Content-Length: {}\r\n\r\n{}",
        r1.len(),
        r1,
        r2.len(),
        r2
    );

    let big_payload: Vec<u8> = (0..12000).map(|i| b'a' + ((i % 26) as u8)).collect();

    // 1. Run LIVE on host (macOS ARM64)
    let host_bin = build_flint_exe("io_child", &fl_path, None);
    {
        let mut ch = Command::new(&host_bin)
            .arg("lines_exact")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn host io_child lines_exact");
        ch.stdin.as_mut().unwrap().write_all(lines_input).unwrap();
        let out = ch.wait_with_output().unwrap();
        assert!(out.status.success(), "host lines_exact failed: {:?}", out);
        assert_eq!(out.stdout, expected_lines_out);
        assert_eq!(out.stderr, b"STDERR_OK\n");

        let mut ch2 = Command::new(&host_bin)
            .arg("lsp")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn host io_child lsp");
        ch2.stdin
            .as_mut()
            .unwrap()
            .write_all(lsp_input.as_bytes())
            .unwrap();
        let out2 = ch2.wait_with_output().unwrap();
        assert!(out2.status.success(), "host lsp failed: {:?}", out2);
        assert_eq!(out2.stdout, expected_lsp_out.as_bytes());

        let mut ch3 = Command::new(&host_bin)
            .arg("read_all")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn host io_child read_all");
        ch3.stdin.as_mut().unwrap().write_all(&big_payload).unwrap();
        let out3 = ch3.wait_with_output().unwrap();
        assert!(out3.status.success(), "host read_all failed: {:?}", out3);
        assert_eq!(out3.stdout, big_payload);
    }
    let _ = std::fs::remove_file(&host_bin);

    // 2. Build x86-64 Linux ELF64 & execute LIVE on the x86-64 host when reachable
    let x64_bin = build_flint_exe("io_child", &fl_path, Some("x86_64-linux"));
    let elf_bytes = std::fs::read(&x64_bin).expect("read x64 elf");
    assert_eq!(&elf_bytes[0..4], b"\x7FELF");
    if hub_reachable() {
        let out1 = run_on_hub(
            "io_lines",
            &x64_bin,
            &["lines_exact"],
            &[],
            Some(lines_input),
        );
        assert!(out1.status.success(), "x86-64 lines_exact failed: {:?}", out1);
        assert_eq!(out1.stdout, expected_lines_out);
        assert_eq!(out1.stderr, b"STDERR_OK\n");

        let out2 = run_on_hub(
            "io_lsp",
            &x64_bin,
            &["lsp"],
            &[],
            Some(lsp_input.as_bytes()),
        );
        assert!(out2.status.success(), "x86-64 lsp failed: {:?}", out2);
        assert_eq!(out2.stdout, expected_lsp_out.as_bytes());

        let out3 = run_on_hub(
            "io_all",
            &x64_bin,
            &["read_all"],
            &[],
            Some(&big_payload),
        );
        assert!(out3.status.success(), "x86-64 read_all failed: {:?}", out3);
        assert_eq!(out3.stdout, big_payload);
    }
    let _ = std::fs::remove_file(&x64_bin);
    let _ = std::fs::remove_file(&fl_path);
}

#[test]
fn std_sys_3_env_args_custom_env_and_exit_code() {
    let src = r#"
use "std/string.fl"
use "std/io.fl"
use "std/env.fl"

fn main() -> u64 with { Fs, Env, Ffi, Alloc } {
  let mut out = StrBuf::new()
  defer { out.free() }
  out.push_str("argc=")
  out.push_u64(args_count() as u64)
  out.push_byte(b'\n')

  let all = args_all()
  defer { all.free() }
  for i in 1..all.len {
    out.push_str("arg=")
    out.push_str(all[i].as_slice())
    out.push_byte(b'\n')
  }

  out.push_str("env=")
  match env_get("FLINT_PARENT_MAGIC") {
    Some(v) => {
      out.push_str(v.as_slice())
      v.free()
    }
    None => {
      out.push_str("MISSING")
    }
  }
  out.push_byte(b'\n')

  let _ = stdout_write_all(out.as_slice())
  eprintln("eprintln_ok")
  exit(42 as i32)
  0
}
"#;

    let fl_path = std::env::temp_dir().join(format!("flint_env_child_{}.fl", std::process::id()));
    std::fs::write(&fl_path, src).expect("write env child .fl");

    let expected_stdout = "argc=4\narg=--flag\narg=hello world\narg=42\nenv=xyz_789\n";
    let expected_stderr = "eprintln_ok\n";

    // 1. Live on host (macOS ARM64)
    let host_bin = build_flint_exe("env_child", &fl_path, None);
    let out = Command::new(&host_bin)
        .args(["--flag", "hello world", "42"])
        .env("FLINT_PARENT_MAGIC", "xyz_789")
        .output()
        .expect("run host env_child");
    let _ = std::fs::remove_file(&host_bin);
    assert_eq!(out.status.code(), Some(42));
    assert_eq!(String::from_utf8_lossy(&out.stdout), expected_stdout);
    assert_eq!(String::from_utf8_lossy(&out.stderr), expected_stderr);

    // 2. Live on the x86-64 host Linux x86-64
    let x64_bin = build_flint_exe("env_child", &fl_path, Some("x86_64-linux"));
    if hub_reachable() {
        let out_hub = run_on_hub(
            "env_child",
            &x64_bin,
            &["--flag", "hello world", "42"],
            &[("FLINT_PARENT_MAGIC", "xyz_789")],
            None,
        );
        assert_eq!(out_hub.status.code(), Some(42));
        assert_eq!(String::from_utf8_lossy(&out_hub.stdout), expected_stdout);
        assert_eq!(String::from_utf8_lossy(&out_hub.stderr), expected_stderr);
    }
    let _ = std::fs::remove_file(&x64_bin);
    let _ = std::fs::remove_file(&fl_path);
}

#[test]
fn std_sys_4_explain_assumptions_zero_unsafe_zero_trusted() {
    let root = workspace_root();
    for rel in ["std/fs.fl", "std/process.fl", "std/io.fl", "std/env.fl"] {
        let path = root.join(rel);
        let out = Command::new(flint_bin())
            .current_dir(&root)
            .args(["explain", "--assumptions", path.to_str().unwrap()])
            .output()
            .expect("run flint explain --assumptions");
        assert!(
            out.status.success(),
            "explain --assumptions failed on {rel}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains("`provide { Unsafe }` blocks:   0"),
            "expected 0 Unsafe blocks in {rel}, got:\n{stdout}"
        );
        assert!(
            stdout.contains("`@trusted` functions:          0"),
            "expected 0 @trusted functions in {rel}, got:\n{stdout}"
        );
    }
}
