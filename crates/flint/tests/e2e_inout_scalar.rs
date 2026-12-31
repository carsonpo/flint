//! End-to-End Regression Suite for P0: `inout` Scalar (and i128/bool/float) Pass-by-Reference
//!
//! Tests ARM64 (default & `-O0`), WASM32 (Node.js), and Linux x86-64 (ELF64 + live on the x86-64 host)
//! across all integer widths (`u8`, `i8`, `u16`, `i16`, `u32`, `i32`, `u64`, `i64`, `usize`,
//! `isize`, `u128`, `i128`), `bool`, `f32`, `f64`, extra args, loops, return values,
//! `@noinline` functions, and nested `inout` forwarding.

#![forbid(unsafe_code)]

mod common;
use common::X86_HOST;
use flint_arm64::compile_ssa_arm64;
use flint_check::check_for_target;
use flint_core::{SimdWidth, TargetConfig};
use flint_ir::lower_to_ssa_with_tests_for_target;
use flint_syntax::parse;
use flint_wasm::compile_wasm;
use flint_x86_64::compile_ssa_x86_64;
use std::os::unix::fs::PermissionsExt;
use std::process::Command;
use std::sync::OnceLock;

fn hub_reachable() -> bool {
    static REACHABLE: OnceLock<bool> = OnceLock::new();
    *REACHABLE.get_or_init(|| {
        Command::new("ssh")
            .args(["-o", "ConnectTimeout=2", "-o", "BatchMode=yes", X86_HOST, "true"])
            .output()
            .is_ok_and(|o| o.status.success())
    })
}

fn run_all_targets(tag: &str, src: &str, test_wasm: bool) {
    let prog = parse(src).unwrap_or_else(|d| panic!("[{tag}] parse failed: {d:?}"));

    for (opt_label, opt_level) in [("O2", 1u8), ("O0", 0u8)] {
        let arm_t = TargetConfig::arm64();
        let checked_arm = check_for_target(&prog, arm_t)
            .unwrap_or_else(|ds| panic!("[{tag}/{opt_label}] arm64 check failed: {ds:?}"));
        let ssa_arm = lower_to_ssa_with_tests_for_target(&prog, &checked_arm, opt_level, arm_t)
            .unwrap_or_else(|e| panic!("[{tag}/{opt_label}] arm64 SSA lower failed: {e}"));
        let art_arm = compile_ssa_arm64(&ssa_arm, tag)
            .unwrap_or_else(|e| panic!("[{tag}/{opt_label}] arm64 codegen failed: {e}"));
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            let arm_bin = std::env::temp_dir().join(format!(
                "flint_inout_{tag}_{opt_label}_arm64_{}",
                std::process::id()
            ));
            std::fs::write(&arm_bin, &art_arm.binary).expect("write arm64 bin");
            std::fs::set_permissions(&arm_bin, std::fs::Permissions::from_mode(0o755)).unwrap();
            let arm_out = Command::new(&arm_bin).output().expect("execute arm64 bin");
            let _ = std::fs::remove_file(&arm_bin);
            assert!(
                arm_out.status.success(),
                "[{tag}/{opt_label}] ARM64 live test failed (exit {:?}): {}",
                arm_out.status.code(),
                String::from_utf8_lossy(&arm_out.stderr)
            );
        }
    }

    if test_wasm && Command::new("node").arg("--version").output().is_ok_and(|o| o.status.success()) {
        let wasm_t = TargetConfig::wasm32();
        let checked_wasm = check_for_target(&prog, wasm_t)
            .unwrap_or_else(|ds| panic!("[{tag}] wasm32 check failed: {ds:?}"));
        let ssa_wasm = lower_to_ssa_with_tests_for_target(&prog, &checked_wasm, 1, wasm_t)
            .unwrap_or_else(|e| panic!("[{tag}] wasm32 SSA lower failed: {e}"));
        let art_wasm = compile_wasm(&ssa_wasm)
            .unwrap_or_else(|e| panic!("[{tag}] wasm32 codegen failed: {e}"));
        let wasm_p = std::env::temp_dir().join(format!(
            "flint_inout_{tag}_{}.wasm",
            std::process::id()
        ));
        let js_p = std::env::temp_dir().join(format!(
            "flint_inout_{tag}_{}.mjs",
            std::process::id()
        ));
        std::fs::write(&wasm_p, &art_wasm.wasm).expect("write wasm");
        let js = format!(
            "import fs from 'node:fs';\nconst {{ instance }} = await WebAssembly.instantiate(fs.readFileSync({:?}));\nconst n = instance.exports.main();\nif (n !== {}n) {{ throw new Error('expected {} tests, got ' + n); }}\n",
            wasm_p.to_str().unwrap(),
            ssa_wasm.test_names.len(),
            ssa_wasm.test_names.len(),
        );
        std::fs::write(&js_p, js).expect("write js");
        let node_out = Command::new("node").arg(&js_p).output().expect("run node");
        let _ = std::fs::remove_file(&wasm_p);
        let _ = std::fs::remove_file(&js_p);
        assert!(
            node_out.status.success(),
            "[{tag}] WASM32 live test failed: {}",
            String::from_utf8_lossy(&node_out.stderr)
        );
    }

    let x86_t = TargetConfig::x86_64(SimdWidth::W128);
    let checked_x86 = check_for_target(&prog, x86_t)
        .unwrap_or_else(|ds| panic!("[{tag}] x86-64 check failed: {ds:?}"));
    let ssa_x86 = lower_to_ssa_with_tests_for_target(&prog, &checked_x86, 1, x86_t)
        .unwrap_or_else(|e| panic!("[{tag}] x86-64 SSA lower failed: {e}"));
    let art_x86 = compile_ssa_x86_64(&ssa_x86)
        .unwrap_or_else(|e| panic!("[{tag}] x86-64 codegen failed: {e}"));
    assert!(art_x86.binary.starts_with(b"\x7fELF"), "[{tag}] invalid ELF64");

    if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        let local_x86 = std::env::temp_dir().join(format!(
            "flint_inout_{tag}_x86_{}",
            std::process::id()
        ));
        std::fs::write(&local_x86, &art_x86.binary).expect("write x86 bin");
        std::fs::set_permissions(&local_x86, std::fs::Permissions::from_mode(0o755)).unwrap();
        let run = Command::new(&local_x86).output().expect("exec x86 bin");
        let _ = std::fs::remove_file(&local_x86);
        assert!(
            run.status.success(),
            "[{tag}] x86-64 live test failed (exit {:?}): {}",
            run.status.code(),
            String::from_utf8_lossy(&run.stderr)
        );
    } else if hub_reachable() {
        let local_x86 = std::env::temp_dir().join(format!(
            "flint_inout_{tag}_x86_{}",
            std::process::id()
        ));
        let remote_x86 = format!("/tmp/flint_inout_{tag}_x86_{}", std::process::id());
        std::fs::write(&local_x86, &art_x86.binary).expect("write x86 bin");
        let scp = Command::new("scp")
            .args(["-q", local_x86.to_str().unwrap(), &format!("{X86_HOST}:{remote_x86}")])
            .status()
            .expect("scp");
        let _ = std::fs::remove_file(&local_x86);
        assert!(scp.success(), "[{tag}] scp to the x86-64 host failed");
        let run = Command::new("ssh")
            .args([X86_HOST, &format!("chmod +x {remote_x86} && {remote_x86}; rc=$?; rm -f {remote_x86}; exit $rc")])
            .output()
            .expect("ssh run");
        assert!(
            run.status.success(),
            "[{tag}] x86-64 live test failed (exit {:?}): {}",
            run.status.code(),
            String::from_utf8_lossy(&run.stderr)
        );
    }
}

#[test]
fn inout_scalar_all_widths_bool_floats_loops_and_forwarding() {
    let src = r#"
@noinline
fn set_u64(inout x: u64) {
  x = 9
}

@noinline
fn set_u8(inout x: u8, d: u8) -> u8 {
  let old = x
  x = x + d
  old
}

@noinline
fn set_i8(inout x: i8, d: i8) -> i8 {
  let old = x
  x = x - d
  old
}

@noinline
fn set_u16(inout x: u16, d: u16) -> u16 {
  let old = x
  x = x + d
  old
}

@noinline
fn set_i16(inout x: i16, d: i16) -> i16 {
  let old = x
  x = x - d
  old
}

@noinline
fn set_u32(inout x: u32, d: u32) -> u32 {
  let old = x
  x = x + d
  old
}

@noinline
fn set_i32(inout x: i32, d: i32) -> i32 {
  let old = x
  x = x - d
  old
}

@noinline
fn set_i64(inout x: i64, d: i64) -> i64 {
  let old = x
  x = x + d
  old
}

@noinline
fn set_usize(inout x: usize, d: usize) -> usize {
  let old = x
  x = x + d
  old
}

@noinline
fn set_isize(inout x: isize, d: isize) -> isize {
  let old = x
  x = x - d
  old
}

@noinline
fn flip_bool(inout b: bool) -> bool {
  let old = b
  b = !b
  old
}

@noinline
fn scale_f32(a: f32, inout x: f32, b: f32) -> f32 {
  let old = x
  x = a * x + b
  old
}

@noinline
fn scale_f64(a: f64, inout x: f64, b: f64) -> f64 {
  let old = x
  x = a * x + b
  old
}

@noinline
fn inner_add(inout x: u64, k: u64) {
  x = x + k
}

@noinline
fn outer_forward(inout x: u64, k: u64) -> u64 {
  inner_add(inout x, k)
  inner_add(inout x, k)
  x
}

@noinline
fn swap_two(inout a: u64, inout b: u64) {
  let t = a
  a = b
  b = t
}

test "scalar inout basic and all integer widths" {
  let mut y: u64 = 1
  set_u64(inout y)
  check y == 9

  let mut v_u8: u8 = 250
  let o_u8 = set_u8(inout v_u8, 10)
  check o_u8 == 250
  check v_u8 == 4

  let mut v_i8: i8 = -100
  let o_i8 = set_i8(inout v_i8, 50)
  check o_i8 == -100
  check v_i8 == 106

  let mut v_u16: u16 = 65530
  let o_u16 = set_u16(inout v_u16, 10)
  check o_u16 == 65530
  check v_u16 == 4

  let mut v_i16: i16 = 1000
  let o_i16 = set_i16(inout v_i16, 1500)
  check o_i16 == 1000
  check v_i16 == -500

  let mut v_u32: u32 = 4294967290
  let o_u32 = set_u32(inout v_u32, 10)
  check o_u32 == 4294967290
  check v_u32 == 4

  let mut v_i32: i32 = 10
  let o_i32 = set_i32(inout v_i32, 25)
  check o_i32 == 10
  check v_i32 == -15

  let mut v_i64: i64 = -100
  let o_i64 = set_i64(inout v_i64, 42)
  check o_i64 == -100
  check v_i64 == -58

  let mut v_us: usize = 100
  let o_us = set_usize(inout v_us, 23)
  check o_us == 100
  check v_us == 123

  let mut v_is: isize = 5
  let o_is = set_isize(inout v_is, 12)
  check o_is == 5
  check v_is == -7
}

test "scalar inout bool, f32, f64, loops, extra args, forwarding, swap" {
  let mut flag: bool = false
  let old_flag = flip_bool(inout flag)
  check !old_flag
  check flag
  let old_flag2 = flip_bool(inout flag)
  check old_flag2
  check !flag

  let mut xf32: f32 = 3.0
  let of32 = scale_f32(2.0, inout xf32, 1.5)
  check of32 == 3.0
  check xf32 == 7.5

  let mut xf64: f64 = 4.0
  let of64 = scale_f64(2.5, inout xf64, 0.25)
  check of64 == 4.0
  check xf64 == 10.25

  let mut acc: u64 = 0
  let mut i: u64 = 0
  while i < 1000 {
    inner_add(inout acc, 3)
    i = i + 1
  }
  check acc == 3000

  let mut fw: u64 = 10
  let fw_ret = outer_forward(inout fw, 7)
  check fw == 24
  check fw_ret == 24

  let mut a: u64 = 111
  let mut b: u64 = 222
  swap_two(inout a, inout b)
  check a == 222
  check b == 111
}
"#;
    run_all_targets("scalars", src, true);
}

#[test]
fn inout_i128_and_u128_native_targets() {
    let src = r#"
@noinline
fn add_u128(inout x: u128, d: u128) -> u128 {
  let old = x
  x = x + d
  old
}

@noinline
fn sub_i128(inout x: i128, d: i128) -> i128 {
  let old = x
  x = x - d
  old
}

@noinline
fn forward_u128(inout x: u128, d: u128) {
  let _ = add_u128(inout x, d)
  let _ = add_u128(inout x, d)
}

test "inout u128 and i128 across 64-bit limb carry" {
  let mut u: u128 = 18446744073709551615
  let ou = add_u128(inout u, 5)
  check ou == 18446744073709551615
  check u == 18446744073709551620
  forward_u128(inout u, 10)
  check u == 18446744073709551640

  let mut s: i128 = 10
  let os = sub_i128(inout s, 25)
  check os == 10
  check s == -15
}
"#;
    run_all_targets("i128", src, false);
}
