#![forbid(unsafe_code)]
//! Live End-to-End Verification Suite for Production Networking Stack:
//! 1. Static assumptions audit (`0` Unsafe, `0` `@trusted`) on `std/net.fl`, `std/http.fl`, `std/tls.fl`, `std/ws.fl` for both ARM64 macOS & x86-64 Linux.
//! 2. Live execution of `std/net_http_ws_tests.fl` covering:
//!    - `std/net.fl` (bind_any, bind_loopback, DNS getaddrinfo, nonblocking fcntl, nodelay, kqueue/epoll EOF, peer-disconnect)
//!    - `std/http.fl` (HTTP/1.1 GET+query, POST Content-Length, POST/Response Transfer-Encoding: chunked, case-insensitive headers, 404)
//!    - `std/http.fl` Streaming Chunked SSE + Client Disconnect Detection (zero SIGPIPE crash)
//!    - `std/ws.fl` RFC 3174 SHA-1 + RFC 6455 §1.3 accept vector + full loopback (>70 KB 64-bit frame)
//!    - `std/tls.fl` OpenSSL `dlopen` symbol resolution & graceful error handling
//! 3. Live TLS 1.2/1.3 handshake via `std/tls.fl` (`TlsClient::connect`, `write_all`, `read`, `shutdown`, `close`) against a local `openssl s_server`
//!    (verifies BOTH `verify_cert = true` rejects self-signed cert AND `verify_cert = false` completes full encrypted HTTPS exchange).
//! 4. Effect-gating negative controls (`F210`) for `Net` / `Ffi` / `Alloc`.

use flint_arm64::compile_ssa_arm64;
use flint_check::check_for_target;
use flint_core::{SimdWidth, TargetConfig};
use flint_ir::{lower_to_ssa_for_target, lower_to_ssa_with_tests_for_target};
use flint_syntax::{load_program_with_options, Item};
use flint_x86_64::compile_ssa_x86_64;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn std_dir() -> PathBuf {
    repo_root().join("std")
}

fn count_trusted_fns(prog: &flint_syntax::Program) -> usize {
    let mut n = 0usize;
    for item in &prog.items {
        match item {
            Item::Fn(f) if f.attrs.iter().any(|a| a.name == "trusted") => n += 1,
            Item::Impl(imp) => {
                for m in &imp.methods {
                    if m.attrs.iter().any(|a| a.name == "trusted") {
                        n += 1;
                    }
                }
            }
            _ => {}
        }
    }
    n
}

#[test]
fn net_http_tls_ws_zero_unsafe_and_zero_trusted_assumptions() {
    let std_root = std_dir();
    let targets = [
        ("arm64-macos", TargetConfig::arm64()),
        ("x86_64-linux", TargetConfig::x86_64(SimdWidth::W128)),
    ];
    for file in ["net.fl", "http.fl", "tls.fl", "ws.fl"] {
        let path = std_root.join(file);
        for (tname, target) in targets {
            let (prog, _, _) = load_program_with_options(&path, Some(&std_root), target, &[])
                .unwrap_or_else(|d| panic!("[{file} / {tname}] load failed: {d:?}"));
            let checked = check_for_target(&prog, target)
                .unwrap_or_else(|ds| panic!("[{file} / {tname}] check failed: {ds:?}"));
            assert_eq!(
                checked.unsafe_blocks, 0,
                "[{file} / {tname}] expected 0 `provide {{ Unsafe }}` blocks, got {}",
                checked.unsafe_blocks
            );
            let trusted = count_trusted_fns(&prog);
            assert_eq!(
                trusted, 0,
                "[{file} / {tname}] expected 0 `@trusted` functions, got {trusted}"
            );
        }
    }
}

#[test]
fn net_http_ws_tests_live_arm64_and_x86_64_elf() {
    let std_root = std_dir();
    let test_file = std_root.join("net_http_ws_tests.fl");

    // 1. Live ARM64 macOS compilation & execution of all 5 integration tests
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let arm_t = TargetConfig::arm64();
        let (prog, _, _) = load_program_with_options(&test_file, Some(&std_root), arm_t, &[])
            .unwrap_or_else(|d| panic!("[arm64] load failed: {d:?}"));
        let checked = check_for_target(&prog, arm_t)
            .unwrap_or_else(|ds| panic!("[arm64] check failed: {ds:?}"));
        assert_eq!(checked.unsafe_blocks, 0);
        let ssa = lower_to_ssa_with_tests_for_target(&prog, &checked, 1, arm_t)
            .unwrap_or_else(|e| panic!("[arm64] SSA lower failed: {e}"));
        assert_eq!(ssa.test_names.len(), 5, "expected 5 live networking tests");
        let art = compile_ssa_arm64(&ssa, "net_http_ws_tests")
            .unwrap_or_else(|e| panic!("[arm64] codegen failed: {e}"));
        let bin_path = std::env::temp_dir()
            .join(format!("flint_net_arm64_{}", std::process::id()));
        std::fs::write(&bin_path, &art.binary).expect("write arm64 test runner");
        std::fs::set_permissions(&bin_path, std::fs::Permissions::from_mode(0o755)).unwrap();
        let out = Command::new(&bin_path)
            .output()
            .expect("execute arm64 networking test runner");
        let _ = std::fs::remove_file(&bin_path);
        assert!(
            out.status.success(),
            "ARM64 networking integration suite failed (exit {:?}):\nstdout: {}\nstderr: {}",
            out.status.code(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }

    // 2. Cross-compile Linux x86-64 ELF64 binary and validate ELF header, dynamic imports, and disassembly
    let x64_t = TargetConfig::x86_64(SimdWidth::W128);
    let (prog_x64, _, _) = load_program_with_options(&test_file, Some(&std_root), x64_t, &[])
        .unwrap_or_else(|d| panic!("[x86_64-linux] load failed: {d:?}"));
    let checked_x64 = check_for_target(&prog_x64, x64_t)
        .unwrap_or_else(|ds| panic!("[x86_64-linux] check failed: {ds:?}"));
    assert_eq!(checked_x64.unsafe_blocks, 0);
    let ssa_x64 = lower_to_ssa_with_tests_for_target(&prog_x64, &checked_x64, 1, x64_t)
        .unwrap_or_else(|e| panic!("[x86_64-linux] SSA lower failed: {e}"));
    let art_x64 = compile_ssa_x86_64(&ssa_x64)
        .unwrap_or_else(|e| panic!("[x86_64-linux] codegen failed: {e}"));
    assert_eq!(&art_x64.binary[0..4], b"\x7FELF", "invalid ELF magic");
    assert_eq!(art_x64.binary[4], 2, "expected ELF64");
    assert_eq!(
        u16::from_le_bytes([art_x64.binary[18], art_x64.binary[19]]),
        62,
        "expected EM_X86_64"
    );
    for sym in [
        "socket",
        "bind",
        "listen",
        "accept",
        "connect",
        "getaddrinfo",
        "freeaddrinfo",
        "fcntl",
        "send",
        "recv",
        "poll",
        "dlopen",
        "dlsym",
    ] {
        assert!(
            art_x64.binary.windows(sym.len()).any(|w| w == sym.as_bytes()),
            "missing `{sym}` dynamic symbol in Linux x86-64 ELF64"
        );
    }

    let elf_path = std::env::temp_dir()
        .join(format!("flint_net_x64_{}.elf", std::process::id()));
    std::fs::write(&elf_path, &art_x64.binary).expect("write x86_64 elf");
    if let Ok(dis) = Command::new("objdump")
        .args(["-d", "--arch-name=x86-64", elf_path.to_str().unwrap()])
        .output()
    {
        if dis.status.success() {
            let txt = String::from_utf8_lossy(&dis.stdout);
            assert!(
                !txt.contains("<unknown>") && !txt.contains("(bad)"),
                "invalid x86-64 instruction in disassembly"
            );
        }
    }
    let _ = std::fs::remove_file(&elf_path);
}

fn compile_and_run_file_arm64(tag: &str, src_path: &Path, std_root: &Path) -> std::process::Output {
    let arm_t = TargetConfig::arm64();
    let (prog, _, _) = load_program_with_options(src_path, Some(std_root), arm_t, &[])
        .unwrap_or_else(|d| panic!("[{tag}] load failed: {d:?}"));
    let checked = check_for_target(&prog, arm_t)
        .unwrap_or_else(|ds| panic!("[{tag}] check failed: {ds:?}"));
    assert_eq!(checked.unsafe_blocks, 0);
    let ssa = lower_to_ssa_for_target(&prog, &checked, 1, arm_t)
        .unwrap_or_else(|e| panic!("[{tag}] SSA lower failed: {e}"));
    let art = compile_ssa_arm64(&ssa, tag)
        .unwrap_or_else(|e| panic!("[{tag}] codegen failed: {e}"));
    let bin_path = std::env::temp_dir().join(format!("flint_{tag}_{}", std::process::id()));
    std::fs::write(&bin_path, &art.binary).expect("write binary");
    std::fs::set_permissions(&bin_path, std::fs::Permissions::from_mode(0o755)).unwrap();
    let out = Command::new(&bin_path).output().expect("execute binary");
    let _ = std::fs::remove_file(&bin_path);
    out
}

#[test]
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn tls_live_openssl_s_server_handshake_arm64() {
    // Skip cleanly only if `openssl` CLI is not available on this host.
    let has_openssl = Command::new("openssl")
        .arg("version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    if !has_openssl {
        return;
    }

    let tmp_dir = std::env::temp_dir().join(format!("flint_tls_e2e_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp_dir);
    let key_path = tmp_dir.join("key.pem");
    let cert_path = tmp_dir.join("cert.pem");

    let cert_gen = Command::new("openssl")
        .args([
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-keyout",
            key_path.to_str().unwrap(),
            "-out",
            cert_path.to_str().unwrap(),
            "-days",
            "1",
            "-nodes",
            "-subj",
            "/CN=127.0.0.1",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("run openssl req");
    assert!(cert_gen.success(), "failed to generate ephemeral TLS cert");

    // Pick a free ephemeral loopback port
    let probe = std::net::TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    let port = probe.local_addr().unwrap().port();
    drop(probe);

    // Spawn local OpenSSL TLS 1.2/1.3 server accepting 2 connections:
    // Conn 1: verify_cert = true (must reject untrusted self-signed cert!)
    // Conn 2: verify_cert = false (must complete full TLS handshake + HTTP 200 response!)
    let mut server = Command::new("openssl")
        .args([
            "s_server",
            "-accept",
            &format!("127.0.0.1:{port}"),
            "-cert",
            cert_path.to_str().unwrap(),
            "-key",
            key_path.to_str().unwrap(),
            "-www",
            "-naccept",
            "2",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn openssl s_server");
    std::thread::sleep(Duration::from_millis(350));

    let fl_path = tmp_dir.join("tls_live_client.fl");
    let fl_src = format!(
        r#"
use "std/net.fl"
use "std/string.fl"
use "std/tls.fl"

@export fn main() -> u64 {{
  provide {{ Net, Ffi, Alloc }} {{
    if !tls_is_available() {{
      return 10
    }}

    // 1. Strict verification (`verify_cert = true`) MUST reject untrusted self-signed cert!
    let mut rejected = false
    match TlsClient::connect("127.0.0.1", {port}, true) {{
      Ok(c) => {{
        c.close()
        return 11
      }}
      Err(_) => {{
        rejected = true
      }}
    }}
    if !rejected {{
      return 12
    }}

    // 2. Permissive mode (`verify_cert = false`) MUST complete TLS handshake & read HTTP 200 status page!
    match TlsClient::connect("127.0.0.1", {port}, false) {{
      Ok(cli0) => {{
        let mut cli = cli0
        match cli.write_all("GET / HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n") {{
          Ok(n) => {{
            if n == 0 {{
              cli.close()
              return 13
            }}
          }}
          Err(_) => {{
            cli.close()
            return 14
          }}
        }}
        let mut resp = BufU8::new()
        let mut i: usize = 0
        while i < 64 {{
          match cli.read(inout resp, 4096) {{
            Ok(k) => {{
              if k == 0 {{ break }}
            }}
            Err(_) => {{ break }}
          }}
          i = i + 1
        }}
        let ok = str_contains(resp.as_slice(), "200 ok") || str_contains(resp.as_slice(), "HTTP/1.0 200")
        let has_cipher = str_contains(resp.as_slice(), "CIPHER") || str_contains(resp.as_slice(), "TLS")
        resp.free()
        let _ = cli.shutdown()
        cli.close()
        if ok && has_cipher {{ 0 }} else {{ 15 }}
      }}
      Err(_) => 16,
    }}
  }}
}}
"#
    );
    std::fs::write(&fl_path, fl_src).expect("write tls_live_client.fl");

    let out = compile_and_run_file_arm64("tls_live_client", &fl_path, &std_dir());
    let _ = server.kill();
    let _ = server.wait();
    let _ = std::fs::remove_dir_all(&tmp_dir);

    assert!(
        out.status.success(),
        "Live OpenSSL TLS 1.2/1.3 handshake failed (exit {:?}):\nstdout: {}\nstderr: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

#[test]
fn effect_gating_negative_controls() {
    let std_root = std_dir();
    let tmp_dir = std::env::temp_dir().join(format!("flint_net_neg_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp_dir);
    let target = TargetConfig::arm64();

    let cases = [
        (
            "missing_net_on_bind",
            r#"
use "std/net.fl"
fn bad() -> u64 with { Alloc } {
  match tcp_bind_loopback(0) {
    Ok(b) => b.port as u64,
    Err(_) => 0,
  }
}
"#,
        ),
        (
            "missing_ffi_on_connect_host",
            r#"
use "std/net.fl"
fn bad() -> i32 with { Net, Alloc } {
  match tcp_connect_host("127.0.0.1", 80) {
    Ok(fd) => fd,
    Err(e) => e,
  }
}
"#,
        ),
        (
            "missing_net_on_http",
            r#"
use "std/http.fl"
fn bad(fd: i32) -> i32 with { Alloc } {
  match write_http_response(fd, 200, "OK", "text/plain", "hi") {
    Ok(_) => 0,
    Err(e) => e,
  }
}
"#,
        ),
        (
            "missing_ffi_on_tls",
            r#"
use "std/tls.fl"
fn bad() -> bool {
  tls_is_available()
}
"#,
        ),
        (
            "missing_alloc_on_ws_accept_key",
            r#"
use "std/ws.fl"
fn bad() -> usize {
  let k = ws_accept_key("dGhlIHNhbXBsZSBub25jZQ==")
  k.len()
}
"#,
        ),
    ];

    for (name, src) in cases {
        let p = tmp_dir.join(format!("{name}.fl"));
        std::fs::write(&p, src).unwrap();
        let (prog, _, _) = load_program_with_options(&p, Some(&std_root), target, &[])
            .unwrap_or_else(|d| panic!("[{name}] load failed: {d:?}"));
        let errs = check_for_target(&prog, target)
            .expect_err(&format!("[{name}] expected F210 effect error"));
        assert!(
            errs.iter().any(|d| d.code == "F210"),
            "[{name}] expected F210, got: {errs:?}"
        );
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
