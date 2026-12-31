//! End-to-End Verification Suite for `std/process.fl` Interactive Piping,
//! Deadlock-Free `output_with_stdin`, Non-Blocking `try_wait`, and `kill` / `kill_signal`.
//!
//! Runs LIVE on macOS ARM64 AND compiles `--target x86_64-linux` + executes LIVE on the x86-64 host.

#![forbid(unsafe_code)]

mod common;
use common::X86_HOST;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::{Duration, Instant};

/// Ensures wall-clock kill/timeout tests run alone inside this binary.
static TIMING_ISOLATION: RwLock<()> = RwLock::new(());

fn timing_solo_guard() -> RwLockWriteGuard<'static, ()> {
    TIMING_ISOLATION.write().unwrap_or_else(|e| e.into_inner())
}

fn non_timing_guard() -> RwLockReadGuard<'static, ()> {
    TIMING_ISOLATION.read().unwrap_or_else(|e| e.into_inner())
}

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
        "flint_e2e_proc_{tag}_{suffix}_{}",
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

fn run_on_hub(tag: &str, local_elf: &Path) -> std::process::Output {
    let remote = format!("/tmp/flint_e2e_proc_{tag}_{}", std::process::id());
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

    let remote_cmd = format!("chmod +x {remote} && {remote}; rc=$?; rm -f {remote}; exit $rc");
    Command::new("ssh")
        .args(["-o", "BatchMode=yes", X86_HOST, &remote_cmd])
        .output()
        .expect("run on the x86-64 host via ssh")
}

#[test]
fn proc_pipes_1_large_stdin_256k_roundtrip_and_epipe_arm64_and_hub_linux() {
    let _shared = non_timing_guard();
    let src = r#"
use "std/string.fl"
use "std/process.fl"
use "std/io.fl"
use "std/env.fl"

fn main() -> u64 with { Fs, Env, Clock, Ffi, Alloc } {
  // 1. Empty stdin through `/bin/cat`
  let c_empty = Command::new("/bin/cat")
  match c_empty.output_with_stdin("") {
    Ok(out) => {
      if out.status != 0 || out.stdout.len != 0 || out.stderr.len != 0 {
        exit(10 as i32)
      }
    }
    Err(_) => { exit(11 as i32) }
  }

  // 2. Tiny stdin through `/bin/cat`
  let c_tiny = Command::new("/bin/cat")
  match c_tiny.output_with_stdin("abc") {
    Ok(out) => {
      if out.status != 0 || !str_eq(out.stdout.as_slice(), "abc") || out.stderr.len != 0 {
        exit(12 as i32)
      }
    }
    Err(_) => { exit(13 as i32) }
  }

  // 3. Large 262,144-byte (256 KiB, >> 64 KiB pipe buffer) round-trip through `/bin/cat`
  let total: usize = 262144
  let mut payload = BufU8::with_cap(total)
  defer { payload.free() }
  for i in 0..total {
    let b: u8 = ((i * 131 + 17) & 255) as u8
    payload.push(b)
  }

  let c_big = Command::new("/bin/cat")
  match c_big.output_with_stdin(payload.as_slice()) {
    Ok(out) => {
      if out.status != 0 {
        exit(20 as i32)
      }
      if out.stderr.len != 0 {
        exit(21 as i32)
      }
      if out.stdout.len != total {
        exit(22 as i32)
      }
      let got = out.stdout.as_slice()
      let exp = payload.as_slice()
      for i in 0..total {
        if i < got.len && i < exp.len {
          if got[i] != exp[i] {
            exit(23 as i32)
          }
        } else {
          exit(24 as i32)
        }
      }
    }
    Err(_) => { exit(25 as i32) }
  }

  // 4. Child exits early without reading all 256 KiB -> must NOT die from SIGPIPE!
  let mut c_early = Command::new("/bin/sh")
  c_early.arg("-c")
  c_early.arg("printf 'EARLY_OK'; printf 'EARLY_ERR' >&2; exit 3")
  match c_early.output_with_stdin(payload.as_slice()) {
    Ok(out) => {
      if out.status != 3 {
        exit(30 as i32)
      }
      if !str_eq(out.stdout.as_slice(), "EARLY_OK") {
        exit(31 as i32)
      }
      if !str_eq(out.stderr.as_slice(), "EARLY_ERR") {
        exit(32 as i32)
      }
    }
    Err(_) => { exit(33 as i32) }
  }

  let _ = stdout_write_all("LARGE_STDIN_OK\n")
  exit(0 as i32)
  0
}
"#;

    let fl_path = std::env::temp_dir().join(format!(
        "flint_proc_large_stdin_{}.fl",
        std::process::id()
    ));
    std::fs::write(&fl_path, src).expect("write large_stdin .fl");

    // 1. LIVE on host (macOS ARM64)
    let host_bin = build_flint_exe("large_stdin", &fl_path, None);
    let out = Command::new(&host_bin).output().expect("run host large_stdin");
    let _ = std::fs::remove_file(&host_bin);
    assert!(
        out.status.success(),
        "host large_stdin failed (code {:?}):\nstdout: {}\nstderr: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout), "LARGE_STDIN_OK\n");

    // 2. Cross-compile x86_64-linux ELF64 & execute LIVE on the x86-64 host
    let x64_bin = build_flint_exe("large_stdin", &fl_path, Some("x86_64-linux"));
    let elf_bytes = std::fs::read(&x64_bin).expect("read x64 elf");
    assert_eq!(&elf_bytes[0..4], b"\x7FELF");
    if hub_reachable() {
        let out_hub = run_on_hub("large_stdin", &x64_bin);
        assert!(
            out_hub.status.success(),
            "x86-64 large_stdin failed (code {:?}):\nstdout: {}\nstderr: {}",
            out_hub.status.code(),
            String::from_utf8_lossy(&out_hub.stdout),
            String::from_utf8_lossy(&out_hub.stderr),
        );
        assert_eq!(
            String::from_utf8_lossy(&out_hub.stdout),
            "LARGE_STDIN_OK\n"
        );
    }
    let _ = std::fs::remove_file(&x64_bin);
    let _ = std::fs::remove_file(&fl_path);
}

#[test]
fn proc_pipes_2_interactive_multiturn_stderr_epipe_and_fd_cleanup_arm64_and_hub_linux() {
    let _shared = non_timing_guard();
    let src = r#"
use "std/string.fl"
use "std/process.fl"
use "std/io.fl"
use "std/env.fl"

fn read_stdout_line(inout child: Child, inout line: Buf<u8>) -> Result<bool, i32> with { Env, Ffi, Alloc } {
  line.clear()
  while true {
    let mut b = BufU8::new()
    defer { b.free() }
    let n = child.read_stdout(inout b, 1)?
    if n == 0 {
      return Ok(line.len > 0)
    }
    if b.len > 0 {
      let ch = b[0]
      line.push(ch)
      if ch == b'\n' {
        return Ok(true)
      }
    }
  }
  Ok(false)
}

fn read_stderr_line(inout child: Child, inout line: Buf<u8>) -> Result<bool, i32> with { Env, Ffi, Alloc } {
  line.clear()
  while true {
    let mut b = BufU8::new()
    defer { b.free() }
    let n = child.read_stderr(inout b, 1)?
    if n == 0 {
      return Ok(line.len > 0)
    }
    if b.len > 0 {
      let ch = b[0]
      line.push(ch)
      if ch == b'\n' {
        return Ok(true)
      }
    }
  }
  Ok(false)
}

fn main() -> u64 with { Fs, Env, Clock, Ffi, Alloc } {
  // 1. Multi-turn interactive request/response with separate stdout & stderr
  let mut cmd = Command::new("/bin/sh")
  cmd.arg("-c")
  cmd.arg("while IFS= read -r line; do printf 'REPLY:%s\\n' \"$line\"; printf 'LOG:%s\\n' \"$line\" >&2; done")

  match cmd.spawn_piped() {
    Ok(ch0) => {
      let mut child = ch0
      let mut out_line = BufU8::new()
      defer { out_line.free() }
      let mut err_line = BufU8::new()
      defer { err_line.free() }

      // Turn 1: write_stdin -> read_stdout + read_stderr
      match child.write_stdin("alpha\n") {
        Ok(n) => { if n != 6 { exit(10 as i32) } }
        Err(_) => { exit(11 as i32) }
      }
      match read_stdout_line(inout child, inout out_line) {
        Ok(true) => {
          if !str_eq(out_line.as_slice(), "REPLY:alpha\n") { exit(12 as i32) }
        }
        _ => { exit(13 as i32) }
      }
      match read_stderr_line(inout child, inout err_line) {
        Ok(true) => {
          if !str_eq(err_line.as_slice(), "LOG:alpha\n") { exit(14 as i32) }
        }
        _ => { exit(15 as i32) }
      }

      // Turn 2: write_stdin_all -> read_stdout + read_stderr
      match child.write_stdin_all("beta-42\n") {
        Ok(n) => { if n != 8 { exit(20 as i32) } }
        Err(_) => { exit(21 as i32) }
      }
      match read_stdout_line(inout child, inout out_line) {
        Ok(true) => {
          if !str_eq(out_line.as_slice(), "REPLY:beta-42\n") { exit(22 as i32) }
        }
        _ => { exit(23 as i32) }
      }
      match read_stderr_line(inout child, inout err_line) {
        Ok(true) => {
          if !str_eq(err_line.as_slice(), "LOG:beta-42\n") { exit(24 as i32) }
        }
        _ => { exit(25 as i32) }
      }

      // Turn 3: write_stdin -> close_stdin (twice for idempotency) -> read_stdout + EOF + read_stderr_all
      match child.write_stdin("gamma\n") {
        Ok(n) => { if n != 6 { exit(30 as i32) } }
        Err(_) => { exit(31 as i32) }
      }
      child.close_stdin()
      child.close_stdin()

      match read_stdout_line(inout child, inout out_line) {
        Ok(true) => {
          if !str_eq(out_line.as_slice(), "REPLY:gamma\n") { exit(32 as i32) }
        }
        _ => { exit(33 as i32) }
      }
      // Next read_stdout must return Ok(0) on EOF!
      out_line.clear()
      match child.read_stdout(inout out_line, 64) {
        Ok(n) => { if n != 0 { exit(34 as i32) } }
        Err(_) => { exit(35 as i32) }
      }
      // Drain remaining stderr via read_stderr_all
      match child.read_stderr_all() {
        Ok(se) => {
          let ok = str_eq(se.as_slice(), "LOG:gamma\n")
          se.free()
          if !ok { exit(36 as i32) }
        }
        Err(_) => { exit(37 as i32) }
      }
      // wait() must return 0
      match child.wait() {
        Ok(code) => { if code != 0 { exit(38 as i32) } }
        Err(_) => { exit(39 as i32) }
      }
    }
    Err(_) => { exit(9 as i32) }
  }

  // 2. Writing to a dead child's stdin must return Err(EPIPE = 32), not kill parent!
  let c_dead = Command::new("/usr/bin/true")
  match c_dead.spawn_piped() {
    Ok(ch0) => {
      let mut dead = ch0
      // Wait until child has exited using try_wait so its read end of stdin is closed
      let mut exited = false
      for _ in 0..200 {
        match dead.try_wait() {
          Ok(Some(_)) => {
            exited = true
            break
          }
          Ok(None) => { sleep_ms(5) }
          Err(_) => { exit(40 as i32) }
        }
      }
      if !exited { exit(41 as i32) }
      match dead.write_stdin("boom\n") {
        Ok(_) => { exit(42 as i32) }
        Err(e) => {
          // EPIPE = 32 on both macOS and Linux
          if e != 32 { exit(43 as i32) }
        }
      }
      // Subsequent wait() must return cached exit code 0 without double-reap error!
      match dead.wait() {
        Ok(code) => { if code != 0 { exit(44 as i32) } }
        Err(_) => { exit(45 as i32) }
      }
    }
    Err(_) => { exit(46 as i32) }
  }

  // 3a. Repeated spawn_piped + wait() must close all pipe fds (zero fd leaks)
  let mut max_fd: i32 = -1
  let mut first_fd: i32 = -1
  for iter in 0..20 {
    let c_loop = Command::new("/usr/bin/true")
    match c_loop.spawn_piped() {
      Ok(ch0) => {
        if iter == 0 {
          first_fd = ch0.stdin_fd
        }
        if ch0.stdin_fd > max_fd {
          max_fd = ch0.stdin_fd
        }
        let _ = ch0.wait()
      }
      Err(_) => { exit(50 as i32) }
    }
  }
  // 3b. Repeated spawn_piped + try_wait() + implicit drop() must also close all pipe fds
  for _ in 0..20 {
    let c_loop2 = Command::new("/usr/bin/true")
    match c_loop2.spawn_piped() {
      Ok(ch0) => {
        let mut ch = ch0
        if ch.stdin_fd > max_fd {
          max_fd = ch.stdin_fd
        }
        for _ in 0..200 {
          match ch.try_wait() {
            Ok(Some(_)) => { break }
            Ok(None) => { sleep_ms(2) }
            Err(_) => { exit(52 as i32) }
          }
        }
        // Implicit `drop` closes stdin_fd, stdout_fd, stderr_fd cleanly!
      }
      Err(_) => { exit(53 as i32) }
    }
  }
  if first_fd < 0 || max_fd > first_fd + 16 {
    exit(51 as i32)
  }

  // 4. `stdin_piped()` builder + `spawn()`
  let mut c_sp = Command::new("/bin/cat")
  c_sp.stdin_piped()
  match c_sp.spawn() {
    Ok(ch0) => {
      let mut ch = ch0
      ch.close_stdin()
      match ch.wait() {
        Ok(code) => { if code != 0 { exit(60 as i32) } }
        Err(_) => { exit(61 as i32) }
      }
    }
    Err(_) => { exit(62 as i32) }
  }

  let _ = stdout_write_all("INTERACTIVE_PIPES_OK\n")
  exit(0 as i32)
  0
}
"#;

    let fl_path = std::env::temp_dir().join(format!(
        "flint_proc_interactive_{}.fl",
        std::process::id()
    ));
    std::fs::write(&fl_path, src).expect("write interactive .fl");

    // 1. LIVE on host (macOS ARM64)
    let host_bin = build_flint_exe("interactive", &fl_path, None);
    let out = Command::new(&host_bin)
        .output()
        .expect("run host interactive");
    let _ = std::fs::remove_file(&host_bin);
    assert!(
        out.status.success(),
        "host interactive failed (code {:?}):\nstdout: {}\nstderr: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    assert_eq!(
        String::from_utf8_lossy(&out.stdout),
        "INTERACTIVE_PIPES_OK\n"
    );

    // 2. Cross-compile x86_64-linux ELF64 & execute LIVE on the x86-64 host
    let x64_bin = build_flint_exe("interactive", &fl_path, Some("x86_64-linux"));
    let elf_bytes = std::fs::read(&x64_bin).expect("read x64 elf");
    assert_eq!(&elf_bytes[0..4], b"\x7FELF");
    if hub_reachable() {
        let out_hub = run_on_hub("interactive", &x64_bin);
        assert!(
            out_hub.status.success(),
            "x86-64 interactive failed (code {:?}):\nstdout: {}\nstderr: {}",
            out_hub.status.code(),
            String::from_utf8_lossy(&out_hub.stdout),
            String::from_utf8_lossy(&out_hub.stderr),
        );
        assert_eq!(
            String::from_utf8_lossy(&out_hub.stdout),
            "INTERACTIVE_PIPES_OK\n"
        );
    }
    let _ = std::fs::remove_file(&x64_bin);
    let _ = std::fs::remove_file(&fl_path);
}

#[test]
fn proc_pipes_3_try_wait_and_kill_sleeping_child_arm64_and_hub_linux() {
    let _solo = timing_solo_guard();
    let src = r#"
use "std/string.fl"
use "std/process.fl"
use "std/io.fl"
use "std/env.fl"

fn main() -> u64 with { Fs, Env, Clock, Ffi, Alloc } {
  // 1. Spawn `/bin/sleep 30`, assert try_wait() == Ok(None), call kill(), assert prompt wait() (< 1s)
  let mut c_sleep = Command::new("/bin/sleep")
  c_sleep.arg("30")
  match c_sleep.spawn() {
    Ok(ch0) => {
      let mut child = ch0
      if child.pid() <= 0 { exit(10 as i32) }

      match child.try_wait() {
        Ok(None) => {}
        _ => { exit(11 as i32) }
      }

      let t0 = monotonic_ns()
      match child.kill() {
        Ok(true) => {}
        _ => { exit(12 as i32) }
      }
      match child.wait() {
        Ok(code) => {
          let dt = monotonic_ns() - t0
          // Must terminate promptly (< 1 second) with SIGKILL exit status (128 + 9 = 137)
          if dt >= 1000000000 { exit(13 as i32) }
          if code != 128 + SIGKILL { exit(14 as i32) }
        }
        Err(_) => { exit(15 as i32) }
      }
    }
    Err(_) => { exit(16 as i32) }
  }

  // 2. try_wait() caches exit status so repeated try_wait() and wait() never double-reap
  let mut c_exit = Command::new("/bin/sh")
  c_exit.arg("-c")
  c_exit.arg("exit 42")
  match c_exit.spawn() {
    Ok(ch0) => {
      let mut child = ch0
      let mut got: i32 = -1
      for _ in 0..200 {
        match child.try_wait() {
          Ok(Some(code)) => {
            got = code
            break
          }
          Ok(None) => { sleep_ms(5) }
          Err(_) => { exit(20 as i32) }
        }
      }
      if got != 42 { exit(21 as i32) }
      // Second try_wait() returns cached Ok(Some(42))
      match child.try_wait() {
        Ok(Some(code)) => { if code != 42 { exit(22 as i32) } }
        _ => { exit(23 as i32) }
      }
      // kill() after already reaped returns Ok(false) cleanly
      match child.kill() {
        Ok(false) => {}
        _ => { exit(24 as i32) }
      }
      // wait() returns cached Ok(42)
      match child.wait() {
        Ok(code) => { if code != 42 { exit(25 as i32) } }
        Err(_) => { exit(26 as i32) }
      }
    }
    Err(_) => { exit(27 as i32) }
  }

  // 3. kill_signal(SIGTERM) on piped sleeping child
  let mut c_term = Command::new("/bin/sleep")
  c_term.arg("30")
  match c_term.spawn_piped() {
    Ok(ch0) => {
      let mut child = ch0
      match child.try_wait() {
        Ok(None) => {}
        _ => { exit(30 as i32) }
      }
      let t0 = monotonic_ns()
      match child.kill_signal(SIGTERM) {
        Ok(true) => {}
        _ => { exit(31 as i32) }
      }
      match child.wait() {
        Ok(code) => {
          let dt = monotonic_ns() - t0
          if dt >= 1000000000 { exit(32 as i32) }
          if code != 128 + SIGTERM { exit(33 as i32) }
        }
        Err(_) => { exit(34 as i32) }
      }
    }
    Err(_) => { exit(35 as i32) }
  }

  let _ = stdout_write_all("TRY_WAIT_KILL_OK\n")
  exit(0 as i32)
  0
}
"#;

    let fl_path = std::env::temp_dir().join(format!(
        "flint_proc_try_wait_kill_{}.fl",
        std::process::id()
    ));
    std::fs::write(&fl_path, src).expect("write try_wait_kill .fl");

    // 1. LIVE on host (macOS ARM64)
    let host_bin = build_flint_exe("try_wait_kill", &fl_path, None);
    let t0 = Instant::now();
    let out = Command::new(&host_bin)
        .output()
        .expect("run host try_wait_kill");
    let elapsed = t0.elapsed();
    let _ = std::fs::remove_file(&host_bin);
    assert!(
        out.status.success(),
        "host try_wait_kill failed (code {:?}):\nstdout: {}\nstderr: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout), "TRY_WAIT_KILL_OK\n");
    assert!(
        elapsed < Duration::from_secs(5),
        "host try_wait_kill took too long: {:?}",
        elapsed
    );

    // 2. Cross-compile x86_64-linux ELF64 & execute LIVE on the x86-64 host
    let x64_bin = build_flint_exe("try_wait_kill", &fl_path, Some("x86_64-linux"));
    let elf_bytes = std::fs::read(&x64_bin).expect("read x64 elf");
    assert_eq!(&elf_bytes[0..4], b"\x7FELF");
    if hub_reachable() {
        let out_hub = run_on_hub("try_wait_kill", &x64_bin);
        assert!(
            out_hub.status.success(),
            "x86-64 try_wait_kill failed (code {:?}):\nstdout: {}\nstderr: {}",
            out_hub.status.code(),
            String::from_utf8_lossy(&out_hub.stdout),
            String::from_utf8_lossy(&out_hub.stderr),
        );
        assert_eq!(
            String::from_utf8_lossy(&out_hub.stdout),
            "TRY_WAIT_KILL_OK\n"
        );
    }
    let _ = std::fs::remove_file(&x64_bin);
    let _ = std::fs::remove_file(&fl_path);
}

#[test]
fn proc_pipes_4_explain_assumptions_zero_unsafe_zero_trusted() {
    let _shared = non_timing_guard();
    let root = workspace_root();
    let path = root.join("std/process.fl");
    let out = Command::new(flint_bin())
        .current_dir(&root)
        .args(["explain", "--assumptions", path.to_str().unwrap()])
        .output()
        .expect("run flint explain --assumptions");
    assert!(
        out.status.success(),
        "explain --assumptions failed on std/process.fl: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("`provide { Unsafe }` blocks:   0"),
        "expected 0 Unsafe blocks in std/process.fl, got:\n{stdout}"
    );
    assert!(
        stdout.contains("`@trusted` functions:          0"),
        "expected 0 @trusted functions in std/process.fl, got:\n{stdout}"
    );
}
