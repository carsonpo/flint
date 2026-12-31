//! End-to-End Verification Suite for Exact Sub-64-Bit Integer Semantics
//! (`u8`, `u16`, `u32`, `i8`, `i16`, `i32`):
//! 1. Exact bit-width wrapping for `+`, `-`, `*`, `/`, `%`, unary `-` (including signed `MIN / -1`).
//! 2. Exact shift truncation & shift-count masking (`<<`, `>>`, logical vs arithmetic, zero-mask `rotr32`/`rotl32`).
//! 3. Bitwise `!` on integers (`u8`/`u16`/`u32`/`i8`/`i16`/`i32`/`u64`) alongside boolean `!`.
//! 4. Producer audit: params, returns, struct fields, typed array/buf loads, casts, consts, match arms, mixed-width ops.
//! 5. Mask-free 32-bit crypto kernels (RFC 8439 ChaCha20 quarter-round + FIPS 180-4 SHA-256 round/compression
//!    using plain `+`, `rotr32`, and `!e` with ZERO `& 0xFFFF_FFFF` masks).
//! 6. Live execution on macOS ARM64, WASM32 (Node.js), AND Linux x86-64 (the x86-64 host via ssh).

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

/// Compile and execute a Flint test program LIVE on:
/// 1. macOS ARM64
/// 2. WASM32 (Node.js)
/// 3. Linux x86-64 ELF64 (verified ELF header + LIVE execution on the x86-64 host via ssh when reachable)
fn run_live_all_three_targets(tag: &str, src: &str) {
    let prog = parse(src).unwrap_or_else(|d| panic!("[{tag}] parse failed: {d:?}"));

    // 1. ARM64 live execution
    let arm_t = TargetConfig::arm64();
    let checked_arm = check_for_target(&prog, arm_t)
        .unwrap_or_else(|ds| panic!("[{tag}] arm64 check failed: {ds:?}"));
    let ssa_arm = lower_to_ssa_with_tests_for_target(&prog, &checked_arm, 1, arm_t)
        .unwrap_or_else(|e| panic!("[{tag}] arm64 SSA lower failed: {e}"));
    assert!(
        !ssa_arm.test_names.is_empty(),
        "[{tag}] expected at least one `test` block"
    );
    let art_arm = compile_ssa_arm64(&ssa_arm, tag)
        .unwrap_or_else(|e| panic!("[{tag}] arm64 codegen failed: {e}"));
    let arm_bin = std::env::temp_dir().join(format!(
        "flint_sub64_{tag}_arm64_{}",
        std::process::id()
    ));
    std::fs::write(&arm_bin, &art_arm.binary).expect("write arm64 bin");
    std::fs::set_permissions(&arm_bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    let arm_out = Command::new(&arm_bin).output().expect("execute arm64 bin");
    let _ = std::fs::remove_file(&arm_bin);
    assert!(
        arm_out.status.success(),
        "[{tag}] ARM64 live test failed (exit {:?}): {}",
        arm_out.status.code(),
        String::from_utf8_lossy(&arm_out.stderr)
    );

    // 2. WASM32 live execution via Node.js
    let wasm_t = TargetConfig::wasm32();
    let checked_wasm = check_for_target(&prog, wasm_t)
        .unwrap_or_else(|ds| panic!("[{tag}] wasm32 check failed: {ds:?}"));
    let ssa_wasm = lower_to_ssa_with_tests_for_target(&prog, &checked_wasm, 1, wasm_t)
        .unwrap_or_else(|e| panic!("[{tag}] wasm32 SSA lower failed: {e}"));
    let art_wasm = compile_wasm(&ssa_wasm)
        .unwrap_or_else(|e| panic!("[{tag}] wasm32 codegen failed: {e}"));
    let wasm_p = std::env::temp_dir().join(format!(
        "flint_sub64_{tag}_{}.wasm",
        std::process::id()
    ));
    let js_p = std::env::temp_dir().join(format!(
        "flint_sub64_{tag}_{}.mjs",
        std::process::id()
    ));
    std::fs::write(&wasm_p, &art_wasm.wasm).expect("write wasm");
    let js = format!(
        "import fs from 'node:fs';\nconst {{ instance }} = await WebAssembly.instantiate(fs.readFileSync({:?}));\nconst n = instance.exports.main();\nif (n !== {}n) {{ throw new Error('expected {} tests, got ' + n); }}\n",
        wasm_p.to_str().unwrap(),
        ssa_wasm.test_names.len(),
        ssa_wasm.test_names.len(),
    );
    std::fs::write(&js_p, js).expect("write mjs");
    let node_out = Command::new("node").arg(&js_p).output().expect("run node");
    let _ = std::fs::remove_file(&wasm_p);
    let _ = std::fs::remove_file(&js_p);
    assert!(
        node_out.status.success(),
        "[{tag}] WASM32 live test failed: {}",
        String::from_utf8_lossy(&node_out.stderr)
    );

    // 3. Linux x86-64 ELF64 build + LIVE execution on the x86-64 host
    let x64_t = TargetConfig::x86_64(SimdWidth::W128);
    let checked_x64 = check_for_target(&prog, x64_t)
        .unwrap_or_else(|ds| panic!("[{tag}] x86_64 check failed: {ds:?}"));
    let ssa_x64 = lower_to_ssa_with_tests_for_target(&prog, &checked_x64, 1, x64_t)
        .unwrap_or_else(|e| panic!("[{tag}] x86_64 SSA lower failed: {e}"));
    let art_x64 = compile_ssa_x86_64(&ssa_x64)
        .unwrap_or_else(|e| panic!("[{tag}] x86_64 codegen failed: {e}"));
    assert_eq!(&art_x64.binary[0..4], b"\x7FELF", "[{tag}] invalid ELF magic");
    assert_eq!(art_x64.binary[4], 2, "[{tag}] expected ELF64");
    assert_eq!(
        u16::from_le_bytes([art_x64.binary[18], art_x64.binary[19]]),
        62,
        "[{tag}] expected EM_X86_64"
    );
    assert!(art_x64.code_bytes > 0, "[{tag}] x86_64 code empty");

    let x64_elf = std::env::temp_dir().join(format!(
        "flint_sub64_{tag}_x64_{}.elf",
        std::process::id()
    ));
    std::fs::write(&x64_elf, &art_x64.binary).expect("write x64 elf");

    if hub_reachable() {
        let remote = format!("/tmp/flint_sub64_{tag}_{}", std::process::id());
        let scp = Command::new("scp")
            .args([
                "-q",
                "-o",
                "BatchMode=yes",
                x64_elf.to_str().unwrap(),
                &format!("{X86_HOST}:{remote}"),
            ])
            .status()
            .expect("scp x86_64 elf to the x86-64 host");
        assert!(scp.success(), "[{tag}] scp to the x86-64 host failed");

        let cmd = format!("chmod +x {remote} && {remote}; rc=$?; rm -f {remote}; exit $rc");
        let ssh_out = Command::new("ssh")
            .args(["-o", "BatchMode=yes", X86_HOST, &cmd])
            .output()
            .expect("ssh run");
        assert!(
            ssh_out.status.success(),
            "[{tag}] Linux x86-64 LIVE execution on the x86-64 host failed (exit {:?}): stdout={} stderr={}",
            ssh_out.status.code(),
            String::from_utf8_lossy(&ssh_out.stdout),
            String::from_utf8_lossy(&ssh_out.stderr),
        );
    }

    let _ = std::fs::remove_file(&x64_elf);
}

#[test]
fn sub64_1_exact_arithmetic_wrapping_and_div_rem_all_targets() {
    let src = r#"
@noinline
fn add_u8(a: u8, b: u8) -> u8 { a + b }
@noinline
fn sub_u8(a: u8, b: u8) -> u8 { a - b }
@noinline
fn mul_u8(a: u8, b: u8) -> u8 { a * b }
@noinline
fn neg_u8(a: u8) -> u8 { -a }

@noinline
fn add_u16(a: u16, b: u16) -> u16 { a + b }
@noinline
fn sub_u16(a: u16, b: u16) -> u16 { a - b }
@noinline
fn mul_u16(a: u16, b: u16) -> u16 { a * b }

@noinline
fn add_u32(a: u32, b: u32) -> u32 { a + b }
@noinline
fn sub_u32(a: u32, b: u32) -> u32 { a - b }
@noinline
fn mul_u32(a: u32, b: u32) -> u32 { a * b }
@noinline
fn neg_u32(a: u32) -> u32 { -a }

@noinline
fn add_i8(a: i8, b: i8) -> i8 { a + b }
@noinline
fn sub_i8(a: i8, b: i8) -> i8 { a - b }
@noinline
fn mul_i8(a: i8, b: i8) -> i8 { a * b }
@noinline
fn neg_i8(a: i8) -> i8 { -a }
@noinline
fn div_i8(a: i8, b: i8) -> i8 { if b != 0 { a / b } else { 0 as i8 } }
@noinline
fn rem_i8(a: i8, b: i8) -> i8 { if b != 0 { a % b } else { 0 as i8 } }

@noinline
fn add_i16(a: i16, b: i16) -> i16 { a + b }
@noinline
fn sub_i16(a: i16, b: i16) -> i16 { a - b }
@noinline
fn neg_i16(a: i16) -> i16 { -a }
@noinline
fn div_i16(a: i16, b: i16) -> i16 { if b != 0 { a / b } else { 0 as i16 } }
@noinline
fn rem_i16(a: i16, b: i16) -> i16 { if b != 0 { a % b } else { 0 as i16 } }

@noinline
fn add_i32(a: i32, b: i32) -> i32 { a + b }
@noinline
fn sub_i32(a: i32, b: i32) -> i32 { a - b }
@noinline
fn mul_i32(a: i32, b: i32) -> i32 { a * b }
@noinline
fn neg_i32(a: i32) -> i32 { -a }
@noinline
fn div_i32(a: i32, b: i32) -> i32 { if b != 0 { a / b } else { 0 as i32 } }
@noinline
fn rem_i32(a: i32, b: i32) -> i32 { if b != 0 { a % b } else { 0 as i32 } }

test "exact u8/u16/u32/i8/i16/i32 arithmetic wrapping & MIN/-1 div/rem" {
    // u8
    let u8_max: u8 = 255
    let u8_zero: u8 = 0
    let u8_one: u8 = 1
    check u8_max + 1 == 0
    check 1 + u8_max == 0
    check add_u8(u8_max, u8_one) == 0
    check u8_zero - 1 == 255
    check sub_u8(u8_zero, u8_one) == 255
    check mul_u8(16 as u8, 16 as u8) == 0
    check mul_u8(200 as u8, 2 as u8) == 144
    check neg_u8(u8_one) == 255
    check neg_u8(u8_zero) == 0
    check (u8_max + 1) == u8_max.wrapping_add(1)
    check (u8_zero - 1) == u8_zero.wrapping_sub(1)
    check ((200 as u8) * 2) == (200 as u8).wrapping_mul(2)
    check (u8_max / 10) == 25
    check (u8_max % 10) == 5

    // u16
    let u16_max: u16 = 65535
    let u16_zero: u16 = 0
    check u16_max + 1 == 0
    check 1 + u16_max == 0
    check add_u16(u16_max, 2 as u16) == 1
    check u16_zero - 1 == 65535
    check sub_u16(u16_zero, 5 as u16) == 65531
    check mul_u16(256 as u16, 256 as u16) == 0
    check mul_u16(1000 as u16, 100 as u16) == 34464
    check -(1 as u16) == 65535
    check (u16_max / 1000) == 65
    check (u16_max % 1000) == 535

    // u32
    let u32_max: u32 = 0xFFFF_FFFF
    let u32_zero: u32 = 0
    let u32_64k: u32 = 0x10000
    check u32_max + 1 == 0
    check 1 + u32_max == 0
    check add_u32(u32_max, 1 as u32) == 0
    check u32_zero - 1 == 0xFFFF_FFFF
    check sub_u32(u32_zero, 1 as u32) == 0xFFFF_FFFF
    check u32_64k * u32_64k == 0
    check mul_u32(u32_64k, u32_64k) == 0
    check mul_u32(u32_max, u32_max) == 1
    check neg_u32(1 as u32) == 0xFFFF_FFFF
    check neg_u32(0 as u32) == 0
    check (u32_max + 7) == u32_max.wrapping_add(7)
    check (u32_zero - 7) == u32_zero.wrapping_sub(7)
    check (u32_max * 3) == u32_max.wrapping_mul(3)
    check (u32_max / 10) == 429496729
    check (u32_max % 10) == 5

    // i8
    let i8_max: i8 = 127
    let i8_min: i8 = -128
    check i8_max + 1 == -128
    check 1 + i8_max == -128
    check add_i8(i8_max, 1 as i8) == -128
    check i8_min - 1 == 127
    check sub_i8(i8_min, 1 as i8) == 127
    check -i8_min == -128
    check neg_i8(i8_min) == -128
    check -(-128 as i8) == -128
    check mul_i8(16 as i8, 8 as i8) == -128
    check mul_i8(16 as i8, 10 as i8) == -96
    check div_i8(i8_min, -1 as i8) == -128
    check rem_i8(i8_min, -1 as i8) == 0
    check (i8_min / (-1 as i8)) == -128
    check (i8_min % (-1 as i8)) == 0
    check div_i8(-100 as i8, 7 as i8) == -14
    check rem_i8(-100 as i8, 7 as i8) == -2

    // i16
    let i16_max: i16 = 32767
    let i16_min: i16 = -32768
    check i16_max + 1 == -32768
    check add_i16(i16_max, 1 as i16) == -32768
    check i16_min - 1 == 32767
    check sub_i16(i16_min, 1 as i16) == 32767
    check -i16_min == -32768
    check neg_i16(i16_min) == -32768
    check div_i16(i16_min, -1 as i16) == -32768
    check rem_i16(i16_min, -1 as i16) == 0

    // i32
    let i32_max: i32 = 0x7FFF_FFFF
    let i32_min: i32 = -2147483648 as i32
    check i32_max + 1 == -2147483648
    check add_i32(i32_max, 1 as i32) == -2147483648
    check i32_min - 1 == 2147483647
    check sub_i32(i32_min, 1 as i32) == 2147483647
    check -i32_min == -2147483648
    check neg_i32(i32_min) == -2147483648
    check mul_i32(65536 as i32, 32768 as i32) == -2147483648
    check div_i32(i32_min, -1 as i32) == -2147483648
    check rem_i32(i32_min, -1 as i32) == 0
    check (i32_min / (-1 as i32)) == -2147483648
    check (i32_min % (-1 as i32)) == 0
}
"#;
    run_live_all_three_targets("arith", src);
}

#[test]
fn sub64_2_shifts_bitwise_not_and_producers_all_targets() {
    let src = r#"
const C_U8: u8 = 255
const C_U32: u32 = 0xFFFF_FFFF
const C_I8: i8 = -128

struct NarrowHolder {
    a: u8,
    b: u16,
    c: u32,
    d: i8,
    e: i16,
    f: i32,
}

enum OptU32 {
    None,
    Some(u32),
}

enum OptBool {
    None,
    Some(bool),
}

@noinline
fn shl_u32(x: u32, n: u32) -> u32 { x << n }
@noinline
fn shr_u32(x: u32, n: u32) -> u32 { x >> n }
@noinline
fn shl_i32(x: i32, n: u32) -> i32 { x << n }
@noinline
fn shr_i32(x: i32, n: u32) -> i32 { x >> n }
@noinline
fn shr_u32_by_i32(x: u32, n: i32) -> u32 { x >> n }

@noinline
fn shl_u8(x: u8, n: u8) -> u8 { x << n }
@noinline
fn shr_u8(x: u8, n: u8) -> u8 { x >> n }
@noinline
fn shl_i8(x: i8, n: u8) -> i8 { x << n }
@noinline
fn shr_i8(x: i8, n: u8) -> i8 { x >> n }

@noinline
fn shl_u16(x: u16, n: u16) -> u16 { x << n }
@noinline
fn shr_u16(x: u16, n: u16) -> u16 { x >> n }
@noinline
fn shl_i16(x: i16, n: u16) -> i16 { x << n }
@noinline
fn shr_i16(x: i16, n: u16) -> i16 { x >> n }

// Zero `& 0xFFFF_FFFF` masks!
@noinline
fn rotr32(x: u32, n: u32) -> u32 {
    (x >> n) | (x << (32 - n))
}

@noinline
fn rotl32(x: u32, n: u32) -> u32 {
    (x << n) | (x >> (32 - n))
}

@noinline
fn bitnot_u8(x: u8) -> u8 { !x }
@noinline
fn bitnot_u16(x: u16) -> u16 { !x }
@noinline
fn bitnot_u32(x: u32) -> u32 { !x }
@noinline
fn bitnot_i8(x: i8) -> i8 { !x }
@noinline
fn bitnot_i16(x: i16) -> i16 { !x }
@noinline
fn bitnot_i32(x: i32) -> i32 { !x }
@noinline
fn bitnot_u64(x: u64) -> u64 { !x }

@noinline
fn accept_narrow_param(x: u32) -> u32 { x + 1 }

@noinline
fn return_narrow_from_wide(x: u64) -> u32 { x }

test "exact sub-64 shifts, bitwise NOT, and producer normalization" {
    // 32-bit unsigned shifts & masking
    let one32: u32 = 1
    let hi32: u32 = 0x8000_0000
    let all32: u32 = 0xFFFF_FFFF
    check (one32 << 31) == 0x8000_0000
    check (hi32 << 1) == 0
    check shl_u32(hi32, 1 as u32) == 0
    check ((all32 << 1) >> 1) == 0x7FFF_FFFF
    check shr_u32(shl_u32(all32, 1 as u32), 1 as u32) == 0x7FFF_FFFF
    check (all32 << 32) == 0xFFFF_FFFF
    check shl_u32(all32, 32 as u32) == 0xFFFF_FFFF
    check shl_u32(all32, 33 as u32) == 0xFFFF_FFFE
    check shr_u32(all32, 32 as u32) == 0xFFFF_FFFF
    // Unsigned LHS shifted by signed RHS must still be logical shift!
    check shr_u32_by_i32(hi32, 1 as i32) == 0x4000_0000

    // 8-bit & 16-bit shifts & masking
    let u8_all: u8 = 0xFF
    check ((1 as u8) << 7) == 128
    check ((128 as u8) << 1) == 0
    check ((u8_all << 1) >> 1) == 0x7F
    check shl_u8(u8_all, 8 as u8) == 0xFF
    check shr_u8(u8_all, 8 as u8) == 0xFF
    check shl_u8(u8_all, 9 as u8) == 0xFE

    let u16_all: u16 = 0xFFFF
    check ((1 as u16) << 15) == 0x8000
    check ((0x8000 as u16) << 1) == 0
    check ((u16_all << 1) >> 1) == 0x7FFF
    check shl_u16(u16_all, 16 as u16) == 0xFFFF
    check shr_u16(u16_all, 16 as u16) == 0xFFFF

    // Signed shifts (arithmetic >> and sign-extending <<)
    check shl_i8(1 as i8, 7 as u8) == -128
    check shl_i8(-128 as i8, 1 as u8) == 0
    check shr_i8(-16 as i8, 2 as u8) == -4
    check shr_i8(-128 as i8, 7 as u8) == -1
    check shr_i8(-16 as i8, 8 as u8) == -16

    check shl_i16(1 as i16, 15 as u16) == -32768
    check shr_i16(-1024 as i16, 3 as u16) == -128
    check shr_i16(-32768 as i16, 15 as u16) == -1

    let i32_min: i32 = -2147483648 as i32
    check shl_i32(1 as i32, 31 as u32) == -2147483648
    check shl_i32(i32_min, 1 as u32) == 0
    check shr_i32(i32_min, 1 as u32) == -1073741824
    check shr_i32(i32_min, 31 as u32) == -1
    check shr_i32(-16 as i32, 32 as u32) == -16

    // Exact 32-bit rotates with ZERO `& 0xFFFF_FFFF` masks (including n = 0!)
    let v: u32 = 0x1234_5678
    check rotr32(v, 0 as u32) == 0x1234_5678
    check rotr32(v, 4 as u32) == 0x8123_4567
    check rotr32(v, 8 as u32) == 0x7812_3456
    check rotr32(v, 16 as u32) == 0x5678_1234
    check rotr32(v, 31 as u32) == 0x2468_ACF0
    check rotl32(v, 0 as u32) == 0x1234_5678
    check rotl32(v, 4 as u32) == 0x2345_6781
    check rotl32(v, 13 as u32) == 0x8ACF_0246
    check rotl32(rotr32(v, 19 as u32), 19 as u32) == v

    // Bitwise NOT `!` on all integer widths
    check !(0 as u32) == 0xFFFF_FFFF
    check !(0xFFFF_FFFF as u32) == 0
    check !(0xA5A5_5A5A as u32) == 0x5A5A_A5A5
    check bitnot_u32(0 as u32) == 0xFFFF_FFFF
    check !(0 as u8) == 0xFF
    check !(0x55 as u8) == 0xAA
    check bitnot_u8(0 as u8) == 0xFF
    check !(0 as u16) == 0xFFFF
    check !(0x0F0F as u16) == 0xF0F0
    check bitnot_u16(0 as u16) == 0xFFFF
    check !(0 as i8) == -1
    check !(-1 as i8) == 0
    check !(127 as i8) == -128
    check !(-128 as i8) == 127
    check bitnot_i8(0 as i8) == -1
    check !(32767 as i16) == -32768
    check bitnot_i16(0 as i16) == -1
    check !(2147483647 as i32) == -2147483648
    check bitnot_i32(0 as i32) == -1
    check bitnot_u64(0 as u64) == 0xFFFF_FFFF_FFFF_FFFF

    // Boolean `!` remains exact logical NOT (including through `match`)
    let ob = OptBool::Some(true)
    let ok = match ob {
        OptBool::Some(b) => b,
        OptBool::None => false,
    }
    check !ok == false
    check !(ok && false) == true

    // Producers: consts, struct fields, arrays, params, returns, match arms, mixed-width
    check C_U8 + 1 == 0
    check C_U32 + 1 == 0
    check -C_I8 == -128

    let wide: u64 = 0x1_0000_FFFF_FFFF
    check accept_narrow_param(wide) == 0
    check return_narrow_from_wide(wide) == 0xFFFF_FFFF

    let h = NarrowHolder {
        a: 0x1FF,
        b: 0x1_FFFF,
        c: 0x1_FFFF_FFFF,
        d: 200,
        e: 40000,
        f: 0x8000_0000,
    }
    check h.a == 0xFF
    check h.a + 1 == 0
    check h.b == 0xFFFF
    check h.b + 1 == 0
    check h.c == 0xFFFF_FFFF
    check h.c + 1 == 0
    check h.d == -56
    check h.e == -25536
    check h.f == -2147483648

    let ou = OptU32::Some(0xFFFF_FFFF as u32)
    let extracted = match ou {
        OptU32::Some(x) => x,
        OptU32::None => 0 as u32,
    }
    check extracted + 1 == 0

    // Mixed-width widening: u64 + u8 MUST NOT truncate u64!
    let big64: u64 = 0x1_0000_0000
    let small8: u8 = 5
    check (big64 + small8) == 0x1_0000_0005
    check (big64 >> (1 as u32)) == 0x8000_0000
}
"#;
    run_live_all_three_targets("shifts_not", src);
}

#[test]
fn sub64_3_mask_free_chacha20_and_sha256_crypto_kernels_all_targets() {
    let src = r#"
// Pure mask-free 32-bit ChaCha20 & SHA-256 kernels:
// ZERO `& 0xFFFF_FFFF` masks and ZERO `.wrapping_add` calls!

struct ChaCha4 {
    a: u32,
    b: u32,
    c: u32,
    d: u32,
}

@inline
fn rotl32(x: u32, n: u32) -> u32 {
    (x << n) | (x >> (32 - n))
}

@inline
fn rotr32(x: u32, n: u32) -> u32 {
    (x >> n) | (x << (32 - n))
}

// RFC 8439 Section 2.1 ChaCha20 Quarter-Round — 100% mask-free!
fn chacha20_qr(inout s: ChaCha4) {
    s.a = s.a + s.b; s.d = rotl32(s.d ^ s.a, 16)
    s.c = s.c + s.d; s.b = rotl32(s.b ^ s.c, 12)
    s.a = s.a + s.b; s.d = rotl32(s.d ^ s.a, 8)
    s.c = s.c + s.d; s.b = rotl32(s.b ^ s.c, 7)
}

// Full 64-round FIPS 180-4 SHA-256 compression of 1-block "abc" — 100% mask-free,
// using plain `+`, `rotr32`, and bitwise `!e` in `Ch(e, f, g) = (e & f) ^ ((!e) & g)`!
fn sha256_abc_mask_free() -> [8]u32 {
    let mut k: [64]u32 = [0 as u32; 64]
    k[0] = 0x428a2f98; k[1] = 0x71374491; k[2] = 0xb5c0fbcf; k[3] = 0xe9b5dba5
    k[4] = 0x3956c25b; k[5] = 0x59f111f1; k[6] = 0x923f82a4; k[7] = 0xab1c5ed5
    k[8] = 0xd807aa98; k[9] = 0x12835b01; k[10] = 0x243185be; k[11] = 0x550c7dc3
    k[12] = 0x72be5d74; k[13] = 0x80deb1fe; k[14] = 0x9bdc06a7; k[15] = 0xc19bf174
    k[16] = 0xe49b69c1; k[17] = 0xefbe4786; k[18] = 0x0fc19dc6; k[19] = 0x240ca1cc
    k[20] = 0x2de92c6f; k[21] = 0x4a7484aa; k[22] = 0x5cb0a9dc; k[23] = 0x76f988da
    k[24] = 0x983e5152; k[25] = 0xa831c66d; k[26] = 0xb00327c8; k[27] = 0xbf597fc7
    k[28] = 0xc6e00bf3; k[29] = 0xd5a79147; k[30] = 0x06ca6351; k[31] = 0x14292967
    k[32] = 0x27b70a85; k[33] = 0x2e1b2138; k[34] = 0x4d2c6dfc; k[35] = 0x53380d13
    k[36] = 0x650a7354; k[37] = 0x766a0abb; k[38] = 0x81c2c92e; k[39] = 0x92722c85
    k[40] = 0xa2bfe8a1; k[41] = 0xa81a664b; k[42] = 0xc24b8b70; k[43] = 0xc76c51a3
    k[44] = 0xd192e819; k[45] = 0xd6990624; k[46] = 0xf40e3585; k[47] = 0x106aa070
    k[48] = 0x19a4c116; k[49] = 0x1e376c08; k[50] = 0x2748774c; k[51] = 0x34b0bcb5
    k[52] = 0x391c0cb3; k[53] = 0x4ed8aa4a; k[54] = 0x5b9cca4f; k[55] = 0x682e6ff3
    k[56] = 0x748f82ee; k[57] = 0x78a5636f; k[58] = 0x84c87814; k[59] = 0x8cc70208
    k[60] = 0x90befffa; k[61] = 0xa4506ceb; k[62] = 0xbef9a3f7; k[63] = 0xc67178f2

    // Padded single block for "abc" (len = 3 bytes = 24 bits)
    let mut w: [64]u32 = [0 as u32; 64]
    w[0] = 0x61626380
    w[15] = 24

    let mut i: usize = 16
    while i < 64 {
        let w15: u32 = w[(i - 15) & 63]
        let w2: u32 = w[(i - 2) & 63]
        let s0: u32 = rotr32(w15, 7) ^ rotr32(w15, 18) ^ (w15 >> 3)
        let s1: u32 = rotr32(w2, 17) ^ rotr32(w2, 19) ^ (w2 >> 10)
        w[i & 63] = w[(i - 16) & 63] + s0 + w[(i - 7) & 63] + s1
        i = i + 1
    }

    let h0: u32 = 0x6a09e667
    let h1: u32 = 0xbb67ae85
    let h2: u32 = 0x3c6ef372
    let h3: u32 = 0xa54ff53a
    let h4: u32 = 0x510e527f
    let h5: u32 = 0x9b05688c
    let h6: u32 = 0x1f83d9ab
    let h7: u32 = 0x5be0cd19

    let mut a: u32 = h0
    let mut b: u32 = h1
    let mut c: u32 = h2
    let mut d: u32 = h3
    let mut e: u32 = h4
    let mut f: u32 = h5
    let mut g: u32 = h6
    let mut h: u32 = h7

    let mut r: usize = 0
    while r < 64 {
        let r63 = r & 63
        let s1: u32 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25)
        let ch: u32 = (e & f) ^ ((!e) & g)
        let temp1: u32 = h + s1 + ch + k[r63] + w[r63]
        let s0: u32 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22)
        let maj: u32 = (a & b) ^ (a & c) ^ (b & c)
        let temp2: u32 = s0 + maj

        h = g
        g = f
        f = e
        e = d + temp1
        d = c
        c = b
        b = a
        a = temp1 + temp2
        r = r + 1
    }

    let mut out: [8]u32 = [0 as u32; 8]
    out[0] = h0 + a
    out[1] = h1 + b
    out[2] = h2 + c
    out[3] = h3 + d
    out[4] = h4 + e
    out[5] = h5 + f
    out[6] = h6 + g
    out[7] = h7 + h
    out
}

test "mask-free ChaCha20 quarter-round (RFC 8439) and SHA-256 (FIPS 180-4)" {
    // RFC 8439 Section 2.1.1 official ChaCha20 quarter-round test vector
    let mut q = ChaCha4 {
        a: 0x11111111,
        b: 0x01020304,
        c: 0x9b8d6f43,
        d: 0x01234567,
    }
    chacha20_qr(inout q)
    check q.a == 0xea2a92f4
    check q.b == 0xcb1cf8ce
    check q.c == 0x4581472e
    check q.d == 0x5881c4bb

    // FIPS 180-4 SHA-256("abc") =
    // ba7816bf 8f01cfea 414140de 5dae2223 b00361a3 96177a9c b410ff61 f20015ad
    let d = sha256_abc_mask_free()
    check d[0] == 0xba7816bf
    check d[1] == 0x8f01cfea
    check d[2] == 0x414140de
    check d[3] == 0x5dae2223
    check d[4] == 0xb00361a3
    check d[5] == 0x96177a9c
    check d[6] == 0xb410ff61
    check d[7] == 0xf20015ad
}
"#;
    run_live_all_three_targets("crypto", src);
}
