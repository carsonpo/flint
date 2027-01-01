//! End-to-end positive & negative soundness tests for Tier-1 expression-level
//! bounds narrowing and early-exit guard narrowing (F301 / F302).

use flint_arm64::compile_ssa_arm64;
use flint_check::check;
use flint_ir::lower_to_ssa_with_tests;
use flint_syntax::parse;
use std::os::unix::fs::PermissionsExt;
use std::process::Command;

fn flint_bin() -> &'static str {
    env!("CARGO_BIN_EXE_flint")
}

fn assert_check_err_code(label: &str, src: &str, expected_code: &str) {
    let prog = parse(src).unwrap_or_else(|e| panic!("[{label}] parse failed: {e:?}"));
    let errs = check(&prog)
        .expect_err(&format!("[{label}] expected Tier-1 rejection `{expected_code}`, but passed!"));
    assert!(
        errs.iter().any(|d| d.code == expected_code),
        "[{label}] expected diagnostic `{expected_code}`, got: {errs:?}"
    );
}

#[test]
fn positive_expression_level_index_and_wide_load_guards() {
    let src = r#"
struct Cursor {
  off: usize,
  tag: u64,
}

fn idx_sum(buf: Slice<u8>, a: usize, b: usize) -> u8 {
  if a + b < buf.len {
    return buf[a + b]
  }
  0
}

fn idx_sum_comm(buf: Slice<u8>, a: usize, b: usize) -> u8 {
  if a + b < buf.len {
    return buf[b + a]
  }
  0
}

fn idx_sum_swapped_cmp(buf: Slice<u8>, a: usize, b: usize) -> u8 {
  if buf.len > a + b {
    return buf[b + a]
  }
  0
}

fn idx_three_terms(buf: Slice<u8>, a: usize, b: usize, c: usize) -> u8 {
  if a + b + c < buf.len {
    return buf[c + a + b]
  }
  0
}

fn idx_mul_stride(buf: Slice<u8>, base: usize, i: usize) -> u8 {
  if base + i * 4 < buf.len {
    return buf[4 * i + base]
  }
  0
}

fn idx_sub(buf: Slice<u8>, a: usize, b: usize) -> u8 {
  if a - b < buf.len {
    return buf[a - b]
  }
  0
}

fn idx_struct_field(buf: Slice<u8>, c: Cursor, i: usize) -> u8 {
  if c.off + i < buf.len {
    return buf[i + c.off]
  }
  0
}

fn idx_while_sum(buf: Slice<u8>, base: usize) -> u64 {
  let mut i: usize = 0
  let mut acc: u64 = 0
  while base + i < buf.len {
    acc = acc + buf[base + i]
    i = i + 1
  }
  acc
}

fn idx_transitivity_ab_lt_n(buf: Slice<u8>, a: usize, b: usize, n: usize) -> u8 {
  if a + b < n && n <= buf.len {
    return buf[a + b]
  }
  0
}

fn idx_transitivity_reversed(buf: Slice<u8>, a: usize, b: usize, n: usize) -> u8 {
  if n <= buf.len && a + b < n {
    return buf[b + a]
  }
  0
}

fn idx_fixed_array(arr: [8]u8, a: usize, b: usize) -> u8 {
  if a + b < arr.len {
    return arr[b + a]
  }
  0
}

fn idx_fixed_array_const(arr: [8]u8, a: usize, b: usize) -> u8 {
  if a + b < 8 {
    return arr[a + b]
  }
  0
}

fn wide_load_bounded_interval(buf: Slice<u8>, a: usize, b: usize) -> u32 {
  if a < 1000 && b < 1000 && a + b + 4 <= buf.len {
    return buf.load_u32_le(a + b)
  }
  0
}

fn wide_load_le_len_no_wrap(buf: Slice<u8>, a: usize, b: usize) -> u32 {
  if a + b <= buf.len && a + b + 4 <= buf.len {
    return buf.load_u32_le(b + a)
  }
  0
}

fn wide_load_sub_guard(buf: Slice<u8>, a: usize, b: usize) -> u32 {
  if buf.len >= 4 && a + b <= buf.len - 4 {
    return buf.load_u32_le(a + b)
  }
  0
}

fn wide_load_swapped_ge(buf: Slice<u8>, a: usize, b: usize) -> u32 {
  if a < 1000 && b < 1000 && buf.len >= a + b + 4 {
    return buf.load_u32_le(a + b)
  }
  0
}

fn wide_load_u32_while(buf: Slice<u8>, a: u32) -> u32 {
  let mut b: u32 = 0
  let mut sum: u32 = 0
  while a < 1000000 && b < 1000000 && a + b + 4 <= buf.len {
    sum = sum + buf.load_u32_le(a + b)
    b = b + 4
  }
  sum
}

test "expr guards execute accurately" {
  let s: Slice<u8> = "abcdefghijkl"
  check idx_sum(s, 2, 3) == b'f'
  check idx_sum_comm(s, 2, 3) == b'f'
  check idx_sum_swapped_cmp(s, 1, 2) == b'd'
  check idx_three_terms(s, 1, 2, 3) == b'g'
  check idx_mul_stride(s, 1, 2) == b'j'
  check idx_sub(s, 5, 2) == b'd'
  let cur = Cursor { off: 3, tag: 0 }
  check idx_struct_field(s, cur, 4) == b'h'
  check idx_while_sum(s, 10) == b'k' + b'l'
  check idx_transitivity_ab_lt_n(s, 2, 3, 10) == b'f'
  check idx_transitivity_reversed(s, 2, 3, 10) == b'f'
  let arr: [8]u8 = [7; 8]
  check idx_fixed_array(arr, 3, 4) == 7
  check idx_fixed_array_const(arr, 2, 5) == 7
  let w1 = wide_load_bounded_interval(s, 1, 2)
  let w2 = wide_load_le_len_no_wrap(s, 1, 2)
  let w3 = wide_load_sub_guard(s, 1, 2)
  let w4 = wide_load_swapped_ge(s, 1, 2)
  check w1 == w2
  check w2 == w3
  check w3 == w4
  check w1 != 0
  check wide_load_u32_while(s, 4) != 0
}
"#;
    let prog = parse(src).expect("parse positive expr guards");
    let checked = check(&prog).expect("check positive expr guards");
    assert_eq!(checked.unsafe_blocks, 0);

    let ssa = lower_to_ssa_with_tests(&prog, &checked, 1).expect("lower expr guards");
    let arm = compile_ssa_arm64(&ssa, "expr_guards").expect("compile arm64");
    assert_eq!(arm.bounds_checks_emitted, 0, "expected 0 implicit bounds checks emitted");

    let bin = std::env::temp_dir().join("flint_e2e_expr_guards");
    std::fs::write(&bin, &arm.binary).unwrap();
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    let out = Command::new(&bin).output().expect("run arm64");
    let _ = std::fs::remove_file(&bin);
    assert!(out.status.success(), "arm64 run failed: {:?}", out.status);
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "1");
}

#[test]
fn explain_assumptions_confirms_tier1_static_elimination() {
    // Verify `flint explain --assumptions` reports Tier-1 statically eliminated bounds
    // (0 runtime-guarded checks, 0 Unsafe, 0 @trusted) for loop/array expression guards!
    let src = r#"
fn sum_while_expr(buf: Slice<u8>, base: usize) -> u64 {
  let mut i: usize = 0
  let mut acc: u64 = 0
  while base + i < buf.len {
    acc = acc + buf[i + base]
    i = i + 1
  }
  acc
}

fn wide_while_u32(buf: Slice<u8>, a: u32) -> u32 {
  let mut b: u32 = 0
  let mut acc: u32 = 0
  while a < 1000000 && b < 1000000 && a + b + 4 <= buf.len {
    acc = acc + buf.load_u32_le(a + b)
    b = b + 4
  }
  acc
}

fn fixed_arr_expr(arr: [16]u8, a: usize, b: usize) -> u8 {
  if a + b < arr.len {
    return arr[b + a]
  }
  0
}
"#;
    let tmp = std::env::temp_dir().join("flint_explain_expr_narrow.fl");
    std::fs::write(&tmp, src).unwrap();
    let out = Command::new(flint_bin())
        .args(["explain", "--assumptions", tmp.to_str().unwrap()])
        .output()
        .expect("run flint explain --assumptions");
    let _ = std::fs::remove_file(&tmp);
    assert!(
        out.status.success(),
        "flint explain --assumptions failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("Statically eliminated bounds: 3"),
        "expected 3 statically eliminated bounds, got:\n{stdout}"
    );
    assert!(
        stdout.contains("Runtime-guarded safe accesses: 0"),
        "expected 0 runtime-guarded accesses, got:\n{stdout}"
    );
    assert!(
        stdout.contains("`provide { Unsafe }` blocks:   0"),
        "expected 0 Unsafe blocks, got:\n{stdout}"
    );
    assert!(
        stdout.contains("`@trusted` functions:          0"),
        "expected 0 @trusted functions, got:\n{stdout}"
    );
}

#[test]
fn positive_early_exit_narrowing_div_and_bounds() {
    let src = r#"
fn div_u64(x: u64, d: u64) -> u64 {
  if d == 0 {
    return 0
  }
  (x / d) + (x % d)
}

fn div_u32(x: u32, d: u32) -> u32 {
  if 0 == d {
    return 0
  }
  (x / d) + (x % d)
}

fn div_usize(x: usize, d: usize) -> usize {
  if d == 0 {
    return 0
  }
  x / d
}

fn div_i64(x: i64, d: i64) -> i64 {
  if d == 0 {
    return 0
  }
  x / d
}

fn mod_i64(x: i64, d: i64) -> i64 {
  if d == 0 {
    return 0
  }
  x % d
}

fn div_i32(x: i32, d: i32) -> i32 {
  if d == 0 {
    return 0
  }
  (x / d) + (x % d)
}

fn div_continue_and_break(xs: Slice<u64>, x: u64) -> u64 {
  let mut acc: u64 = 0
  for i in 0..xs.len {
    let d = xs[i]
    if d == 0 {
      continue
    }
    acc = acc + (x / d)
  }
  let mut j: usize = 0
  while j < xs.len {
    let d = xs[j]
    if d == 0 {
      break
    }
    acc = acc + (x % d)
    j = j + 1
  }
  acc
}

fn div_demorgan_or(x: u64, d: u64, e: u64) -> u64 {
  if d == 0 || e == 0 {
    return 0
  }
  (x / d) + (x / e)
}

fn div_else_exits(x: i64, d: i64) -> i64 {
  let mut bonus: i64 = 0
  if d != 0 {
    bonus = 1
  } else {
    return 0
  }
  (x / d) + bonus
}

fn early_exit_idx(buf: Slice<u8>, i: usize) -> u8 {
  if i >= buf.len {
    return 0
  }
  buf[i]
}

fn early_exit_not_lt(buf: Slice<u8>, i: usize) -> u8 {
  if !(i < buf.len) {
    return 0
  }
  buf[i]
}

fn early_exit_sum_idx(buf: Slice<u8>, a: usize, b: usize) -> u8 {
  if a + b >= buf.len {
    return 0
  }
  buf[a + b]
}

fn early_exit_min_len_load64(buf: Slice<u8>) -> u64 {
  if buf.len < 8 {
    return 0
  }
  buf.load_u64_le(0)
}

fn early_exit_demorgan_sub_load32(buf: Slice<u8>, a: usize, b: usize) -> u32 {
  if buf.len < 4 || a + b > buf.len - 4 {
    return 0
  }
  buf.load_u32_le(a + b)
}

fn nested_all_exit_guard(x: i64, d: i64, flag: bool) -> i64 {
  if d == 0 {
    if flag {
      return 1
    } else {
      return 2
    }
  }
  x / d
}

test "early exit narrowing executes accurately" {
  check div_u64(17, 5) == 5
  check div_u64(17, 0) == 0
  check div_u32(17, 5) == 5
  check div_u32(17, 0) == 0
  check div_usize(20, 4) == 5
  check div_usize(20, 0) == 0
  // Signed negative divisors MUST work accurately!
  check div_i64(10, -2) == -5
  check div_i64(-10, -2) == 5
  check div_i64(10, 0) == 0
  check mod_i64(-10, -3) == -1
  check mod_i64(10, 0) == 0
  check div_i32(-11, -3) == 1
  check div_i32(11, 0) == 0
  check div_demorgan_or(20, 4, 5) == 9
  check div_demorgan_or(20, 0, 5) == 0
  check div_demorgan_or(20, 4, 0) == 0
  check div_else_exits(10, -2) == -4
  check div_else_exits(10, 0) == 0
  check nested_all_exit_guard(12, -3, true) == -4
  check nested_all_exit_guard(12, 0, true) == 1
  let s: Slice<u8> = "0123456789"
  check early_exit_idx(s, 3) == b'3'
  check early_exit_idx(s, 10) == 0
  check early_exit_not_lt(s, 4) == b'4'
  check early_exit_sum_idx(s, 2, 5) == b'7'
  check early_exit_sum_idx(s, 8, 5) == 0
  check early_exit_min_len_load64(s) != 0
  check early_exit_demorgan_sub_load32(s, 1, 2) != 0
  provide { Alloc } {
    let mut nums = BufU64::new()
    nums.push(2)
    nums.push(0)
    nums.push(5)
    check div_continue_and_break(nums.as_slice(), 10) == 7
    nums.free()
  }
}
"#;
    let prog = parse(src).expect("parse early exit narrowing");
    let checked = check(&prog).expect("check early exit narrowing");
    assert_eq!(checked.unsafe_blocks, 0);

    let ssa = lower_to_ssa_with_tests(&prog, &checked, 1).expect("lower early exit");
    let arm = compile_ssa_arm64(&ssa, "early_exit_narrow").expect("compile arm64");
    assert_eq!(arm.bounds_checks_emitted, 0);

    let bin = std::env::temp_dir().join("flint_e2e_early_exit_narrow");
    std::fs::write(&bin, &arm.binary).unwrap();
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    let out = Command::new(&bin).output().expect("run arm64");
    let _ = std::fs::remove_file(&bin);
    assert!(out.status.success(), "arm64 run failed: {:?}", out.status);
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "1");
}

#[test]
fn negative_soundness_rejections_f301_and_f302() {
    // 1. Then-branch does NOT exit -> MUST fail F302
    assert_check_err_code(
        "non_exiting_then_div",
        r#"
fn bad(x: u64, d: u64) -> u64 {
  if d == 0 {
    let _ = 1
  }
  x / d
}
"#,
        "F302",
    );

    // 2. Divisor mutated after early-exit guard -> MUST fail F302
    assert_check_err_code(
        "mutated_divisor_after_guard",
        r#"
fn bad(x: u64, d_in: u64, other: u64) -> u64 {
  let mut d = d_in
  if d == 0 {
    return 0
  }
  d = other
  x / d
}
"#,
        "F302",
    );

    // 3. Divisor conditionally mutated in non-exiting branch -> MUST fail F302
    assert_check_err_code(
        "cond_mutated_divisor_in_branch",
        r#"
fn bad(x: i64, d_in: i64, other: i64, flag: bool) -> i64 {
  let mut d = d_in
  if d == 0 {
    return 0
  }
  if flag {
    d = other
  }
  x / d
}
"#,
        "F302",
    );

    // 4. Divisor mutated inside surviving then-branch of `if ... else { return }` -> MUST fail F302
    assert_check_err_code(
        "mutated_divisor_in_else_exits",
        r#"
fn bad(x: i64, d_in: i64, other: i64) -> i64 {
  let mut d = d_in
  if d != 0 {
    d = other
  } else {
    return 0
  }
  x / d
}
"#,
        "F302",
    );

    // 5. Divisor mutated inside a while loop -> MUST fail F302
    assert_check_err_code(
        "mutated_divisor_in_while",
        r#"
fn bad(x: u64, d_in: u64, other: u64, n: usize) -> u64 {
  let mut d = d_in
  if d == 0 {
    return 0
  }
  let mut i: usize = 0
  let mut acc: u64 = 0
  while i < n {
    acc = acc + (x / d)
    d = other
    i = i + 1
  }
  acc
}
"#,
        "F302",
    );

    // 6. Operand of `a + b` mutated after guard -> MUST fail F301
    assert_check_err_code(
        "mutated_sum_operand_after_guard",
        r#"
fn bad(buf: Slice<u8>, a_in: usize, b: usize) -> u8 {
  let mut a = a_in
  if a + b < buf.len {
    a = a + 1
    return buf[a + b]
  }
  0
}
"#,
        "F301",
    );

    // 7. Operand of `a + b` shadowed after guard -> MUST fail F301
    assert_check_err_code(
        "shadowed_sum_operand_after_guard",
        r#"
fn bad(buf: Slice<u8>, a: usize, b: usize) -> u8 {
  if a + b < buf.len {
    let a: usize = 999
    return buf[a + b]
  }
  0
}
"#,
        "F301",
    );

    // 8. Off-by-one `buf[a + b + 1]` under `if a + b < buf.len` -> MUST fail F301
    assert_check_err_code(
        "off_by_one_sum_index",
        r#"
fn bad(buf: Slice<u8>, a: usize, b: usize) -> u8 {
  if a + b < buf.len {
    return buf[a + b + 1]
  }
  0
}
"#,
        "F301",
    );

    // 9. Buffer shrunk via `.pop()` after early-exit guard -> MUST fail F301
    assert_check_err_code(
        "buf_pop_after_early_exit_guard",
        r#"
fn bad(inout buf: Buf<u8>, a: usize, b: usize) -> u8 {
  if a + b >= buf.len {
    return 0
  }
  let _ = buf.pop()
  buf[a + b]
}
"#,
        "F301",
    );

    // 10. Unconstrained `a + b + 4 <= buf.len` wraparound -> MUST fail F301
    assert_check_err_code(
        "unconstrained_sum_wide_load_wraparound",
        r#"
fn bad(buf: Slice<u8>, a: usize, b: usize) -> u32 {
  if a + b + 4 <= buf.len {
    return buf.load_u32_le(a + b)
  }
  0
}
"#,
        "F301",
    );

    // 11. `a + b <= buf.len - 4` WITHOUT proving `buf.len >= 4` (underflow) -> MUST fail F301
    assert_check_err_code(
        "unproven_sub_underflow_wide_load",
        r#"
fn bad(buf: Slice<u8>, a: usize, b: usize) -> u32 {
  if a + b <= buf.len - 4 {
    return buf.load_u32_le(a + b)
  }
  0
}
"#,
        "F301",
    );

    // 12. Mutating `a` BEFORE indexing inside `while a + b < buf.len` -> MUST fail F301
    assert_check_err_code(
        "while_sum_mutated_before_index",
        r#"
fn bad(buf: Slice<u8>, a_in: usize, b: usize) -> u8 {
  let mut a = a_in
  let mut acc: u8 = 0
  while a + b < buf.len {
    a = a + 1
    acc = acc + buf[a + b]
  }
  acc
}
"#,
        "F301",
    );

    // 13. Signed `i64` sum index guard `if a + b < buf.len` (could be negative!) -> MUST fail F301
    assert_check_err_code(
        "signed_sum_index_guard",
        r#"
fn bad(buf: Slice<u8>, a: i64, b: i64) -> u8 {
  if a + b < buf.len {
    return buf[a + b]
  }
  0
}
"#,
        "F301",
    );
}

/// A user method named `add` that grows a buffer must not count against `u8x16` `.add(..)`.
/// Before, any program with such a method could not import `std/image/png.fl`.
#[test]
fn user_method_name_does_not_affect_simd_chain_in_inout_callee() {
    const TALLY: &str = r#"
linear struct Tally {
  rows: Buf<u8>,
}

impl Tally {
  fn add(inout self, v: u8) with { Alloc } {
    self.rows.push(v)
  }

  fn cut(inout self) with { Alloc } {
    self.rows.clear()
  }
}
"#;
    let good = format!(
        "{TALLY}{}",
        r#"
@noinline
fn double_first(inout out: Buf<u8>) {
  if out.len >= 16 {
    u8x16::load(out, 0).add(u8x16::load(out, 0)).store(out, 0)
  }
}

fn walk(inout out: Buf<u8>, h: usize) -> u8 {
  let n = out.len
  let mut y: usize = 0
  let mut last: u8 = 0
  while y < h {
    if y < n {
      last = out[y]
    }
    double_first(inout out)
    y = y + 1
  }
  last
}
"#
    );
    let prog = parse(&good).expect("parse");
    check(&prog).unwrap_or_else(|e| panic!("expected acceptance, got: {e:?}"));

    // False twin: the callee does call a user method that changes the length.
    let bad = format!(
        "{TALLY}{}",
        r#"
@noinline
fn touch(inout t: Tally) with { Alloc } {
  t.cut()
}

fn walk(inout t: Tally, h: usize) -> u8 with { Alloc } {
  let n = t.rows.len
  let mut y: usize = 0
  let mut last: u8 = 0
  while y < h {
    if y < n {
      last = t.rows[y]
    }
    touch(inout t)
    y = y + 1
  }
  last
}
"#
    );
    assert_check_err_code("user method shrinks buffer", &bad, "F301");
}
