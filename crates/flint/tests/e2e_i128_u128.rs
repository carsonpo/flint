//! End-to-end verification suite for native `i128` and `u128` primitive integer types
//! across ALL THREE backends:
//! - macOS ARM64 (live Mach-O execution)
//! - WASM32 (live Node.js execution)
//! - Linux x86-64 (ELF64 codegen + live execution on the x86-64 host via SSH when reachable)

mod common;
use common::X86_HOST;
use flint_arm64::compile_ssa_arm64;
use flint_check::{check, check_for_target};
use flint_core::{SimdWidth, TargetConfig};
use flint_ir::lower_to_ssa_with_tests_for_target;
use flint_syntax::fmt::format_source;
use flint_syntax::{load_program, parse, Program};
use flint_wasm::{compile_wasm, compile_wasm_with_options, WasmOptOptions};
use flint_x86_64::compile_ssa_x86_64;
use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::Command;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn std_dir() -> PathBuf {
    repo_root().join("std")
}

fn hub_reachable() -> bool {
    Command::new("ssh")
        .args(["-o", "ConnectTimeout=2", "-o", "BatchMode=yes", X86_HOST, "true"])
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn load_inline_program(tag: &str, src: &str) -> Program {
    let dir = std::env::temp_dir().join(format!("flint_e2e_i128_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    let fl_path = dir.join("main.fl");
    std::fs::write(&fl_path, src).expect("write temp fl");
    let prog = load_program(&fl_path, Some(&std_dir()))
        .unwrap_or_else(|d| panic!("[{tag}] load/parse failed: {d:?}"));
    let _ = std::fs::remove_dir_all(&dir);
    prog
}

fn run_program_all_three_backends(tag: &str, prog: &Program) {
    // 1. ARM64 live execution
    let arm_t = TargetConfig::arm64();
    let checked_arm = check_for_target(prog, arm_t)
        .unwrap_or_else(|ds| panic!("[{tag}] arm64 check failed: {ds:?}"));
    let ssa_arm = lower_to_ssa_with_tests_for_target(prog, &checked_arm, 1, arm_t)
        .unwrap_or_else(|e| panic!("[{tag}] arm64 SSA lower failed: {e}"));
    assert!(
        !ssa_arm.test_names.is_empty(),
        "[{tag}] expected at least one `test` block"
    );
    let art_arm = compile_ssa_arm64(&ssa_arm, tag)
        .unwrap_or_else(|e| panic!("[{tag}] arm64 codegen failed: {e}"));
    let arm_bin = std::env::temp_dir().join(format!("flint_i128_{tag}_arm64_{}", std::process::id()));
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
    let checked_wasm = check_for_target(prog, wasm_t)
        .unwrap_or_else(|ds| panic!("[{tag}] wasm32 check failed: {ds:?}"));
    let ssa_wasm = lower_to_ssa_with_tests_for_target(prog, &checked_wasm, 1, wasm_t)
        .unwrap_or_else(|e| panic!("[{tag}] wasm32 SSA lower failed: {e}"));
    let art_wasm = compile_wasm(&ssa_wasm)
        .unwrap_or_else(|e| panic!("[{tag}] wasm32 codegen failed: {e}"));
    let wasm_p = std::env::temp_dir().join(format!("flint_i128_{tag}_{}.wasm", std::process::id()));
    let js_p = std::env::temp_dir().join(format!("flint_i128_{tag}_{}.mjs", std::process::id()));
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

    // 3. Linux x86-64 ELF64 codegen + LIVE execution on the x86-64 host when reachable
    let x64_t = TargetConfig::x86_64(SimdWidth::W128);
    let checked_x64 = check_for_target(prog, x64_t)
        .unwrap_or_else(|ds| panic!("[{tag}] x86_64 check failed: {ds:?}"));
    let ssa_x64 = lower_to_ssa_with_tests_for_target(prog, &checked_x64, 1, x64_t)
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

    if hub_reachable() {
        let local_elf = std::env::temp_dir()
            .join(format!("flint_i128_{tag}_x64_{}.elf", std::process::id()));
        std::fs::write(&local_elf, &art_x64.binary).expect("write x64 elf");
        let remote = format!("/tmp/flint_i128_{tag}_{}.elf", std::process::id());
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
        let _ = std::fs::remove_file(&local_elf);
        assert!(scp.success(), "[{tag}] scp to the x86-64 host failed");

        let run_cmd = format!("chmod +x {remote} && {remote}; rc=$?; rm -f {remote}; exit $rc");
        let ssh_out = Command::new("ssh")
            .args(["-o", "BatchMode=yes", X86_HOST, &run_cmd])
            .output()
            .expect("ssh run on the x86-64 host");
        assert!(
            ssh_out.status.success(),
            "[{tag}] x86-64 LIVE execution on the x86-64 host failed (exit {:?}):\nstdout: {}\nstderr: {}",
            ssh_out.status.code(),
            String::from_utf8_lossy(&ssh_out.stdout),
            String::from_utf8_lossy(&ssh_out.stderr)
        );
    }
}

#[test]
fn i128_1_arith_wide_mul_literals_bitwise() {
    let src = r#"
fn add_u128(a: u128, b: u128) -> u128 {
  a + b
}

fn mul_i128(a: i128, b: i128) -> i128 {
  a * b
}

test "wide_mul_and_carry_borrow" {
  // 64x64 -> 128 wide unsigned multiply: (2^64 - 1)^2 = 2^128 - 2^65 + 1
  let m64: u128 = 0xFFFF_FFFF_FFFF_FFFF
  let prod: u128 = m64 * m64
  check prod == 0xFFFF_FFFF_FFFF_FFFE_0000_0000_0000_0001
  check (prod as u64) == 1
  check ((prod >> 64) as u64) == 0xFFFF_FFFF_FFFF_FFFE

  // Signed negative wide multiply
  let neg_big: i128 = -1000000000000000000
  let pos_big: i128 = 1000000000000000000
  let sp: i128 = mul_i128(neg_big, pos_big)
  check sp == -1000000000000000000000000000000000000
  check mul_i128(neg_big, neg_big) == 1000000000000000000000000000000000000

  // Carry & borrow across 64-bit boundary
  let u64_max: u64 = 0xFFFF_FFFF_FFFF_FFFF
  let two64: u128 = (u64_max as u128) + 1
  check two64 == ((1 as u128) << 64)
  check add_u128(two64, 0xFFFF_FFFF_FFFF_FFFF) == 0x1_FFFF_FFFF_FFFF_FFFF
  let back: u128 = two64 - 1
  check back == 0xFFFF_FFFF_FFFF_FFFF
  check (back as u64) == u64_max

  // Decimal, hex, binary, and octal >64-bit literals + i128::MIN / i128::MAX / u128::MAX
  let umax: u128 = 340282366920938463463374607431768211455
  check umax == 0xFFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF
  check umax.wrapping_add(1) == 0
  check (0 as u128).wrapping_sub(1) == umax

  let imin: i128 = -170141183460469231731687303715884105728
  let imax: i128 = 170141183460469231731687303715884105727
  check imin + 1 == -170141183460469231731687303715884105727
  check imax.wrapping_add(1) == imin
  check imin.wrapping_sub(1) == imax
  check imax.saturating_add(10) == imax
  check imin.saturating_sub(10) == imin
  check umax.saturating_add(10) == umax
  check (5 as u128).saturating_sub(10) == 0

  // Binary and octal >64-bit literals (8 groups of 8 bits = 64 bits after leading 1)
  let bin128: u128 = 0b1_00000000_00000000_00000000_00000000_00000000_00000000_00000000_00000001
  check bin128 == (((1 as u128) << 64) | 1)
  let oct128: u128 = 0o2000000000000000000001
  check oct128 == (((1 as u128) << 64) | 1)

  // Bitwise &, |, ^, !
  let a: u128 = 0xF0F0_0F0F_1234_5678_9ABC_DEF0_1122_3344
  let b: u128 = 0x0F0F_F0F0_FFFF_0000_0000_FFFF_5566_7788
  check (a & b) == 0x0000_0000_1234_0000_0000_DEF0_1122_3300
  check (a | b) == 0xFFFF_FFFF_FFFF_5678_9ABC_FFFF_5566_77CC
  check (a ^ b) == 0xFFFF_FFFF_EDCB_5678_9ABC_210F_4444_44CC
  check (!a) == (a ^ umax)
  check (!(0 as i128)) == -1
  check (!(-1 as i128)) == 0
}
"#;
    // Also verify formatter handles 128-bit literals idempotently
    let formatted = format_source(src).expect("format_source");
    let formatted2 = format_source(&formatted).expect("format_source idempotent");
    assert_eq!(formatted, formatted2);

    let prog = load_inline_program("arith", src);
    run_program_all_three_backends("arith", &prog);
}

#[test]
fn i128_2_shifts_across_bit_64() {
    let src = r#"
fn shl_u(x: u128, s: u32) -> u128 { x << s }
fn shr_u(x: u128, s: u32) -> u128 { x >> s }
fn shr_i(x: i128, s: u32) -> i128 { x >> s }

test "shifts_u128_and_i128" {
  let one: u128 = 1
  check shl_u(one, 0) == 1
  check shl_u(one, 1) == 2
  check shl_u(one, 63) == 0x8000_0000_0000_0000
  check shl_u(one, 64) == 0x1_0000_0000_0000_0000
  check shl_u(one, 65) == 0x2_0000_0000_0000_0000
  check shl_u(one, 100) == 0x10_0000_0000_0000_0000_0000_0000
  check shl_u(one, 127) == 0x8000_0000_0000_0000_0000_0000_0000_0000

  let pat: u128 = 0xDEAD_BEEF_CAFE_BABE_0123_4567_89AB_CDEF
  check shl_u(pat, 0) == pat
  check shl_u(pat, 16) == 0xBEEF_CAFE_BABE_0123_4567_89AB_CDEF_0000
  check shl_u(pat, 64) == 0x0123_4567_89AB_CDEF_0000_0000_0000_0000
  check shl_u(pat, 68) == 0x1234_5678_9ABC_DEF0_0000_0000_0000_0000

  // Logical right shifts on u128
  let hi_bit: u128 = 0x8000_0000_0000_0000_0000_0000_0000_0000
  check shr_u(hi_bit, 0) == hi_bit
  check shr_u(hi_bit, 1) == 0x4000_0000_0000_0000_0000_0000_0000_0000
  check shr_u(hi_bit, 63) == 0x1_0000_0000_0000_0000
  check shr_u(hi_bit, 64) == 0x8000_0000_0000_0000
  check shr_u(hi_bit, 65) == 0x4000_0000_0000_0000
  check shr_u(hi_bit, 100) == 0x0800_0000
  check shr_u(hi_bit, 127) == 1
  check shr_u(pat, 64) == 0xDEAD_BEEF_CAFE_BABE

  // Arithmetic right shifts on negative i128
  let neg1: i128 = -1
  check shr_i(neg1, 0) == -1
  check shr_i(neg1, 1) == -1
  check shr_i(neg1, 63) == -1
  check shr_i(neg1, 64) == -1
  check shr_i(neg1, 127) == -1

  let imin: i128 = -170141183460469231731687303715884105728
  check shr_i(imin, 0) == imin
  check shr_i(imin, 1) == -85070591730234615865843651857942052864
  check shr_i(imin, 63) == -18446744073709551616
  check shr_i(imin, 64) == -9223372036854775808
  check shr_i(imin, 65) == -4611686018427387904
  check shr_i(imin, 100) == -134217728
  check shr_i(imin, 127) == -1
}
"#;
    let prog = load_inline_program("shifts", src);
    run_program_all_three_backends("shifts", &prog);
}

#[test]
fn i128_3_div_rem_signed_and_unsigned() {
    let src = r#"
fn udiv(a: u128, b: u128) -> u128 {
  if b != 0 {
    return a / b
  }
  0
}

fn urem(a: u128, b: u128) -> u128 {
  if b != 0 {
    return a % b
  }
  0
}

fn sdiv(a: i128, b: i128) -> i128 {
  if b != 0 {
    return a / b
  }
  0
}

fn srem(a: i128, b: i128) -> i128 {
  if b != 0 {
    return a % b
  }
  0
}

test "div_rem_128" {
  let umax: u128 = 340282366920938463463374607431768211455
  check udiv(umax, 10) == 34028236692093846346337460743176821145
  check urem(umax, 10) == 5
  check udiv(umax, 1) == umax
  check urem(umax, 1) == 0
  check udiv(umax, umax) == 1
  check urem(umax, umax) == 0
  check udiv(0, umax) == 0

  // Large 128-bit divisor: (1 << 100) / ((1 << 70) + 3)
  let num: u128 = (1 as u128) << 100
  let den: u128 = ((1 as u128) << 70) + 3
  let q: u128 = udiv(num, den)
  let r: u128 = urem(num, den)
  check q == 1073741823
  check (q * den + r) == num
  check r < den

  // Constant-expression form as well
  let cq: u128 = ((1 as u128) << 100) / (((1 as u128) << 70) + 3)
  check cq == 1073741823

  // Signed division/remainder (Rust/C truncated-toward-zero semantics)
  let n7: i128 = -7
  let p7: i128 = 7
  let n2: i128 = -2
  let p2: i128 = 2
  check sdiv(n7, p2) == -3
  check srem(n7, p2) == -1
  check sdiv(p7, n2) == -3
  check srem(p7, n2) == 1
  check sdiv(n7, n2) == 3
  check srem(n7, n2) == -1

  // Large signed negative / positive / negative
  let big_n: i128 = -1000000000000000000000000000000000007
  let big_d: i128 = 1000000000000000000000
  let sq: i128 = sdiv(big_n, big_d)
  let sr: i128 = srem(big_n, big_d)
  check sq == -1000000000000000
  check sr == -7
  check (sq * big_d + sr) == big_n

  // i128::MIN edge cases
  let imin: i128 = -170141183460469231731687303715884105728
  check sdiv(imin, 2) == -85070591730234615865843651857942052864
  check srem(imin, 2) == 0
  check sdiv(imin, 3) == -56713727820156410577229101238628035242
  check srem(imin, 3) == -2
  check sdiv(imin, -1) == imin
  check srem(imin, -1) == 0
  check sdiv(imin, imin) == 1
  check srem(imin, imin) == 0
}
"#;
    let prog = load_inline_program("divrem", src);
    run_program_all_three_backends("divrem", &prog);
}

#[test]
fn i128_4_comparisons_casts_and_floats() {
    let src = r#"
test "comparisons_and_casts" {
  let imin: i128 = -170141183460469231731687303715884105728
  let imax: i128 = 170141183460469231731687303715884105727
  let umax: u128 = 340282366920938463463374607431768211455

  check imin < 0
  check imin < imax
  check imax > 0
  check imax > imin
  check !(imin > imax)
  check umax > 0
  check umax >= 0xFFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFE

  // Same-hi different-lo edge cases (positive and negative!)
  let p1: i128 = ((1 as i128) << 64) + 5
  let p2: i128 = ((1 as i128) << 64) + 9
  check p1 < p2
  check p2 > p1
  check p1 <= p1
  check p1 >= p1

  let m1: i128 = -1
  let m2: i128 = -2
  check m2 < m1
  check m1 > m2
  let m_hi_lo0: i128 = -18446744073709551616
  let m_hi_lo1: i128 = -18446744073709551615
  check m_hi_lo0 < m_hi_lo1
  check cmp_ord(imin, imax) < 0
  check cmp_ord(imax, imin) > 0
  check cmp_ord(m1, m1) == 0
  check eq(umax, umax)
  check !eq(umax, umax - 1)
  check min(m1, m2) == m2
  check max(m1, m2) == m1
  check min(umax, 10) == 10
  check max(umax, 10) == umax
  check select(true, imin, imax) == imin
  check select(false, imin, imax) == imax

  // Integer casts across all widths
  let b_true: bool = true
  let b_false: bool = false
  check (b_true as u128) == 1
  check (b_false as i128) == 0

  let x_u8: u8 = 250
  let x_i8: i8 = -5
  let x_u16: u16 = 60000
  let x_i16: i16 = -12345
  let x_u32: u32 = 3000000000
  let x_i32: i32 = -123456789
  let x_u64: u64 = 0xFEDC_BA98_7654_3210
  let x_i64: i64 = -9223372036854775807
  let x_usize: usize = 424242
  let x_isize: isize = -424242

  check (x_u8 as u128) == 250
  check (x_i8 as i128) == -5
  check (x_u16 as u128) == 60000
  check (x_i16 as i128) == -12345
  check (x_u32 as u128) == 3000000000
  check (x_i32 as i128) == -123456789
  check (x_u64 as u128) == 0xFEDC_BA98_7654_3210
  check (x_i64 as i128) == -9223372036854775807
  check (x_usize as u128) == 424242
  check (x_isize as i128) == -424242

  let big: u128 = 0x1234_5678_9ABC_DEF0_FEDC_BA98_7654_32AB
  check (big as u8) == 0xAB
  check (big as u16) == 0x32AB
  check (big as u32) == 0x7654_32AB
  check (big as u64) == 0xFEDC_BA98_7654_32AB
  check (big as i8) == -85
  check (big as i128 as u128) == big

  // Float casts (> 2^64 round-trip and negative i128!)
  let pow80: u128 = (1 as u128) << 80
  let f64_p80: f64 = pow80 as f64
  check (f64_p80 as u128) == pow80

  let big_exact: u128 = ((1 as u128) << 70) + ((1 as u128) << 30)
  let f64_be: f64 = big_exact as f64
  check (f64_be as u128) == big_exact

  let neg_p80: i128 = -((1 as i128) << 80)
  let f64_np80: f64 = neg_p80 as f64
  check f64_np80 < 0.0
  check (f64_np80 as i128) == neg_p80

  let neg1_f: f64 = (-1 as i128) as f64
  check neg1_f == -1.0
  check (neg1_f as i128) == -1

  let imin_f: f64 = imin as f64
  check imin_f < 0.0
  check (imin_f as i128) == imin

  let f32_p80: f32 = pow80 as f32
  check (f32_p80 as u128) == pow80
  let f32_neg: f32 = (-42 as i128) as f32
  check (f32_neg as i128) == -42
}
"#;
    let prog = load_inline_program("cmp_casts", src);
    run_program_all_three_backends("cmp_casts", &prog);
}

#[test]
fn i128_5_collections_generics_sort_and_fmt() {
    let src = r#"
use "std/string.fl"
use "std/sort.fl"
use "std/collections/hashmap.fl"
use "std/collections/fasthashmap.fl"
use "std/collections/btree.fl"

struct Pair128 {
  k: u128,
  v: i128,
}

fn try_add_i128(a: Option<i128>, b: Option<i128>) -> Option<i128> {
  let x = a?
  let y = b?
  Some(x + y)
}

fn try_res_u128(r: Result<u128, i32>) -> Result<u128, i32> {
  let v = r?
  Ok(v + ((1 as u128) << 64))
}

test "collections_generics_sort_fmt_i128" {
  provide { Alloc = {} } {
    // Buf<i128> and Buf<u128> + BufI128 / BufU128 + Slice<i128>
    let mut bi = BufI128::new()
    bi.push(100)
    bi.push(-170141183460469231731687303715884105728)
    bi.push(170141183460469231731687303715884105727)
    bi.push(-1)
    bi.push(0)
    sort(inout bi)
    check is_sorted(bi.as_slice())
    check bi.len == 5
    if bi.len == 5 {
      check bi[0] == -170141183460469231731687303715884105728
      check bi[1] == -1
      check bi[2] == 0
      check bi[3] == 100
      check bi[4] == 170141183460469231731687303715884105727
    }
    match binary_search(bi.as_slice(), -1 as i128) {
      Some(idx) => { check idx == 1 },
      None => { check false },
    }
    let popped_i: i128 = bi.pop()
    check popped_i == 170141183460469231731687303715884105727
    bi.free()

    let mut bu = BufU128::new()
    bu.push(340282366920938463463374607431768211455)
    bu.push(5)
    bu.push((1 as u128) << 64)
    bu.push(0)
    sort(inout bu)
    check is_sorted(bu.as_slice())
    check bu.len == 4
    if bu.len == 4 {
      check bu[0] == 0
      check bu[1] == 5
      check bu[2] == ((1 as u128) << 64)
      check bu[3] == 340282366920938463463374607431768211455
    }
    match binary_search(bu.as_slice(), (1 as u128) << 64) {
      Some(idx) => { check idx == 2 },
      None => { check false },
    }
    bu.free()

    // Struct with i128/u128 fields & Box<i128> / Box<u128>
    let p = Pair128 { k: ((1 as u128) << 80) + 7, v: -((1 as i128) << 80) - 9 }
    check p.k == (((1 as u128) << 80) + 7)
    check p.v == (-((1 as i128) << 80) - 9)

    let bx = Box::<i128>::new(-123456789012345678901234567890)
    check *bx == -123456789012345678901234567890
    let unboxed: i128 = bx.unbox()
    check unboxed == -123456789012345678901234567890

    // Option<i128> and Result<u128, i32> with `?`
    match try_add_i128(Some((1 as i128) << 70), Some(-1)) {
      Some(v) => { check v == (((1 as i128) << 70) - 1) },
      None => { check false },
    }
    match try_res_u128(Ok(42)) {
      Ok(v) => { check v == (((1 as u128) << 64) + 42) },
      Err(_) => { check false },
    }

    // HashMap<u128, i128>
    let mut hm = HashMap::<u128, i128>::new()
    let k1: u128 = ((1 as u128) << 90) + 1
    let k2: u128 = ((1 as u128) << 90) + 2
    let k3: u128 = 340282366920938463463374607431768211455
    hm.put(k1, -1000000000000000000000)
    hm.put(k2, 2000000000000000000000)
    hm.put(k3, -170141183460469231731687303715884105728)
    check hm.len() == 3
    match hm.get(k1) {
      Some(v) => { check v == -1000000000000000000000 },
      None => { check false },
    }
    match hm.get(k3) {
      Some(v) => { check v == -170141183460469231731687303715884105728 },
      None => { check false },
    }
    hm.free()

    // FastHashMap<u128, i128>
    let mut fhm = FastHashMap::<u128, i128>::new()
    fhm.put(k1, -42)
    fhm.put(k2, 99)
    match fhm.get(k1) {
      Some(v) => { check v == -42 },
      None => { check false },
    }
    fhm.free()

    // BTreeMap<i128, u128>
    let mut bt = BTreeMap::<i128, u128>::new()
    bt.put(-((1 as i128) << 70), 10)
    bt.put(0, 20)
    bt.put((1 as i128) << 70, 30)
    bt.put(-170141183460469231731687303715884105728, 1)
    check bt.len() == 4
    match bt.get(-170141183460469231731687303715884105728) {
      Some(v) => { check v == 1 },
      None => { check false },
    }
    match bt.get((1 as i128) << 70) {
      Some(v) => { check v == 30 },
      None => { check false },
    }
    bt.free()

    // fmt / fmt_ln: {}, {:x}, {:X} for u128::MAX, i128::MIN, 0, hex
    let mut out = StrBuf::new()
    let umax: u128 = 340282366920938463463374607431768211455
    let imin: i128 = -170141183460469231731687303715884105728
    let z: u128 = 0
    let hx: u128 = 0x1234_ABCD_0000_0000_DEAD_BEEF
    fmt(inout out, "{}|{}|{}|{:x}|{:X}", umax, imin, z, hx, hx)
    check str_eq(
      out.as_slice(),
      "340282366920938463463374607431768211455|-170141183460469231731687303715884105728|0|1234abcd00000000deadbeef|1234ABCD00000000DEADBEEF"
    )
    out.free()
  }
}
"#;
    let prog = load_inline_program("collections_fmt", src);
    run_program_all_three_backends("collections_fmt", &prog);
}

#[test]
fn i128_6_negative_compile_errors() {
    // 1. Literal exceeding u128::MAX fails at lex/parse
    let over_u128 = "fn f() -> u128 { 340282366920938463463374607431768211456 }";
    assert!(parse(over_u128).is_err(), "expected lex error for > u128::MAX");

    // 2. Literal > u64::MAX assigned to u64 fails type checking
    let over_u64 = "fn f() -> u64 { let x: u64 = 18446744073709551616\n x }";
    let p2 = parse(over_u64).expect("parse ok");
    assert!(check(&p2).is_err(), "expected type error for > u64::MAX into u64");

    // 3. Literal > i128::MAX assigned to i128 fails type checking
    let over_i128 = "fn f() -> i128 { let x: i128 = 170141183460469231731687303715884105728\n x }";
    let p3 = parse(over_i128).expect("parse ok");
    assert!(check(&p3).is_err(), "expected type error for > i128::MAX into i128");

    // 4. Negated literal overflowing i128::MIN fails type checking
    let under_i128 = "fn f() -> i128 { let x: i128 = -170141183460469231731687303715884105729\n x }";
    let p4 = parse(under_i128).expect("parse ok");
    assert!(check(&p4).is_err(), "expected type error for < i128::MIN");

    // 5. Invalid implicit narrowing u128 -> u64 without `as`
    let narrow_u = "fn f(a: u128) -> u64 { let b: u64 = a\n b }";
    let p5 = parse(narrow_u).expect("parse ok");
    assert!(check(&p5).is_err(), "expected type error for implicit u128 -> u64");

    // 6. Invalid implicit narrowing i128 -> i64 without `as`
    let narrow_i = "fn f(a: i128) -> i64 { a }";
    let p6 = parse(narrow_i).expect("parse ok");
    assert!(check(&p6).is_err(), "expected type error for implicit i128 -> i64");

    // 7. Invalid implicit signed/unsigned mix u128 <-> i128 without `as`
    let mix = "fn f(a: u128, b: i128) -> u128 { a + b }";
    let p7 = parse(mix).expect("parse ok");
    assert!(check(&p7).is_err(), "expected type error for u128 + i128");
}

#[test]
fn i128_7_arrays_buf_methods_match_hash_fmtln_and_oz() {
    let src = r#"
use "std/string.fl"

fn classify_u128(v: u128) -> i64 {
  match v {
    0 => 0,
    340282366920938463463374607431768211455 => 99,
    _ => 1,
  }
}

test "extra_edge_cases" {
  provide { Alloc = {} } {
    // Generic Buf<u128>::zeros / fill / resize / pop_opt
    let mut b = Buf<u128>::zeros(3)
    check b.len == 3
    if b.len == 3 {
      check b[0] == 0
      check b[1] == 0
      check b[2] == 0
    }
    let fill_v: u128 = ((1 as u128) << 72) + 42
    b.fill(fill_v)
    if b.len == 3 {
      check b[0] == fill_v
      check b[2] == fill_v
    }
    let grow_v: u128 = ((1 as u128) << 96) + 7
    b.resize(5, grow_v)
    check b.len == 5
    if b.len == 5 {
      check b[2] == fill_v
      check b[3] == grow_v
      check b[4] == grow_v
    }
    match b.pop_opt() {
      Some(v) => { check v == grow_v },
      None => { check false },
    }
    b.free()

    // Fixed-size [4]u128 array
    let mut arr: [4]u128 = [0 as u128; 4]
    arr[0] = (1 as u128) << 64
    arr[3] = 0xFFFF_FFFF_FFFF_FFFF_0000_0000_0000_0001
    check arr[0] == ((1 as u128) << 64)
    check arr[1] == 0
    check arr[3] == 0xFFFF_FFFF_FFFF_FFFF_0000_0000_0000_0001

    // Box<u128> set / get / unbox
    let mut bx = Box::<u128>::new(10)
    check bx.get() == 10
    bx.set(((1 as u128) << 100) + 99)
    check bx.get() == (((1 as u128) << 100) + 99)
    let uv: u128 = bx.unbox()
    check uv == (((1 as u128) << 100) + 99)

    // Match on u128 with >64-bit literal pattern
    check classify_u128(0) == 0
    check classify_u128(340282366920938463463374607431768211455) == 99
    check classify_u128(42) == 1

    // Hash functions sensitive to upper 64 bits
    let lo_only: u128 = 12345
    let with_hi: u128 = ((1 as u128) << 64) | 12345
    check hash_of(lo_only) != hash_of(with_hi)
    check fast_hash_of(lo_only) != fast_hash_of(with_hi)
    check sip_hash_of(lo_only, 1, 2) != sip_hash_of(with_hi, 1, 2)

    // fmt_ln with i128 and u128
    let mut s = StrBuf::new()
    let neg: i128 = -42
    let big: u128 = (1 as u128) << 64
    fmt_ln(inout s, "neg={neg} hex={big:x}")
    check str_eq(s.as_slice(), "neg=-42 hex=10000000000000000\n")
    s.free()
  }
}
"#;
    let prog = load_inline_program("extra_edge", src);
    run_program_all_three_backends("extra_edge", &prog);

    // Also verify WASM32 `-Oz` (`opt_size = true`) at `opt_level = 2`!
    let wasm_t = TargetConfig::wasm32();
    let checked_wasm = check_for_target(&prog, wasm_t).expect("wasm check");
    let ssa_wasm = lower_to_ssa_with_tests_for_target(&prog, &checked_wasm, 2, wasm_t).expect("wasm ssa -O2");
    let art_oz = compile_wasm_with_options(
        &ssa_wasm,
        &BTreeMap::new(),
        WasmOptOptions { opt_size: true, strip_unused_runtime: false, ..Default::default() },
    )
    .expect("wasm -Oz");
    let wasm_p = std::env::temp_dir().join(format!("flint_i128_oz_{}.wasm", std::process::id()));
    let js_p = std::env::temp_dir().join(format!("flint_i128_oz_{}.mjs", std::process::id()));
    std::fs::write(&wasm_p, &art_oz.wasm).expect("write wasm");
    let js = format!(
        "import fs from 'node:fs';\nconst {{ instance }} = await WebAssembly.instantiate(fs.readFileSync({:?}));\nconst n = instance.exports.main();\nif (n !== {}n) {{ throw new Error('expected {} tests, got ' + n); }}\n",
        wasm_p.to_str().unwrap(),
        ssa_wasm.test_names.len(),
        ssa_wasm.test_names.len(),
    );
    std::fs::write(&js_p, js).expect("write mjs");
    let node_out = Command::new("node").arg(&js_p).output().expect("run node -Oz");
    let _ = std::fs::remove_file(&wasm_p);
    let _ = std::fs::remove_file(&js_p);
    assert!(
        node_out.status.success(),
        "WASM32 -Oz live test failed: {}",
        String::from_utf8_lossy(&node_out.stderr)
    );
}
