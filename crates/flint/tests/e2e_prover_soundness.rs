//! P1 Prover Soundness Regression Suite & Permanent Soundness Fuzzer.
//!
//! 1. Verifies every reproducer in `tests/fv_gaps/prover/*.fl` is rejected (`F401`).
//! 2. Verifies width/signedness arithmetic safety across `u8`/`i8`/`u16`/`i16`/`u32`/`i32`/`u64`/`i64`,
//!    unary `-`, casts, shadowing, `inout` havoc (scalar + `Buf` contents & length), nested calls,
//!    and `requires` enforcement (static + runtime trap + `@export` boundaries).
//! 3. Permanent deterministic soundness fuzzer: generates small Flint programs with contracts across
//!    widths, shadowing, `inout`, `Buf` writes, early returns, nested `if`s, loops, and casts; for
//!    every program the prover accepts, compiles and executes it on edge-case and random inputs and
//!    asserts its `ensures` holds at runtime.

#![forbid(unsafe_code)]

use flint_arm64::compile_ssa_arm64;
use flint_check::{check, check_for_target};
use flint_core::{Sha256, SimdWidth, TargetConfig, COMPILER_FINGERPRINT};
use flint_ir::{lower_to_ssa, lower_to_ssa_for_target};
use flint_proof::{verify_program, KERNEL_VERSION};
use flint_syntax::{load_program, parse, Item, Program};
use flint_x86_64::compile_ssa_x86_64;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::Command;

fn compile_and_exec_host(tag: &str, prog: &Program) -> std::process::Output {
    let bin = std::env::temp_dir().join(format!("flint_psound_{tag}_{}", std::process::id()));
    if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        let t = TargetConfig::x86_64(SimdWidth::W128);
        let checked = check_for_target(prog, t).unwrap_or_else(|ds| panic!("[{tag}] x86 check: {ds:?}"));
        let ssa = lower_to_ssa_for_target(prog, &checked, 1, t).unwrap_or_else(|e| panic!("[{tag}] x86 SSA: {e}"));
        let art = compile_ssa_x86_64(&ssa).unwrap_or_else(|e| panic!("[{tag}] x86 codegen: {e}"));
        std::fs::write(&bin, &art.binary).expect("write x86 bin");
    } else {
        let checked = check(prog).unwrap_or_else(|ds| panic!("[{tag}] arm64 check: {ds:?}"));
        let ssa = lower_to_ssa(prog, &checked, 1).unwrap_or_else(|e| panic!("[{tag}] arm64 SSA: {e}"));
        let art = compile_ssa_arm64(&ssa, tag).unwrap_or_else(|e| panic!("[{tag}] arm64 codegen: {e}"));
        std::fs::write(&bin, &art.binary).expect("write arm64 bin");
    }
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    let out = Command::new(&bin).output().expect("exec bin");
    let _ = std::fs::remove_file(&bin);
    out
}

fn assert_proof_rejected(tag: &str, src: &str) {
    let prog = parse(src).unwrap_or_else(|d| panic!("[{tag}] parse failed: {d:?}"));
    let _ = check(&prog).unwrap_or_else(|ds| panic!("[{tag}] typecheck failed: {ds:?}"));
    let res = verify_program(&prog, None);
    assert!(
        res.is_err(),
        "[{tag}] UNSOUND: prover accepted invalid program:\n{src}"
    );
}

fn assert_proof_accepted_and_runs(tag: &str, src: &str) -> (bool, String) {
    let prog = parse(src).unwrap_or_else(|d| panic!("[{tag}] parse failed: {d:?}"));
    let _ = check(&prog).unwrap_or_else(|ds| panic!("[{tag}] typecheck failed: {ds:?}"));
    verify_program(&prog, None)
        .unwrap_or_else(|ds| panic!("[{tag}] expected proof acceptance, got: {ds:?}"));
    let out = compile_and_exec_host(tag, &prog);
    (out.status.success(), String::from_utf8_lossy(&out.stdout).to_string())
}

#[test]
fn all_fv_gaps_prover_reproducers_are_rejected() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("tests/fv_gaps/prover");
    let mut count = 0usize;
    let mut entries: Vec<_> = std::fs::read_dir(&dir)
        .expect("read tests/fv_gaps/prover")
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == "fl"))
        .collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let name = entry.file_name().to_string_lossy().to_string();
        let src = std::fs::read_to_string(entry.path()).expect("read repro");
        assert_proof_rejected(&name, &src);
        count += 1;
    }
    assert!(count >= 11, "expected at least 11 fv_gaps/prover reproducers, found {count}");
}

#[test]
fn prover_rejects_narrow_and_signed_overflows_casts_shadowing_and_inout_gaps() {
    // 1. All narrow/signed widths overflow
    assert_proof_rejected(
        "i8_add_overflow",
        r#"
fn f(a: i8) -> i8
  requires a >= 0
  ensures result >= a
{ a + 1 } proof { omega }
"#,
    );
    assert_proof_rejected(
        "i8_neg_min",
        r#"
fn f(a: i8) -> i8
  ensures result >= 0
{ if a < 0 { return -a } a } proof { omega }
"#,
    );
    assert_proof_rejected(
        "u16_mul_overflow",
        r#"
fn f(a: u16) -> u16
  requires a >= 1
  ensures result >= a
{ a * 300 } proof { omega }
"#,
    );
    assert_proof_rejected(
        "i16_sub_overflow",
        r#"
fn f(a: i16, b: i16) -> i16
  requires b >= 0
  ensures result <= a
{ a - b } proof { omega }
"#,
    );
    assert_proof_rejected(
        "i32_neg_min",
        r#"
fn f(a: i32) -> i32
  ensures result >= 0
{ if a < 0 { return 0 - a } a } proof { omega }
"#,
    );
    assert_proof_rejected(
        "i64_unary_neg_min",
        r#"
fn f(a: i64) -> i64
  ensures result >= 0
{ if a < 0 { return -a } a } proof { omega }
"#,
    );
    assert_proof_rejected(
        "signed_cast_wrap",
        r#"
fn f(a: u64) -> i32
  ensures result >= 0
{ a as i32 } proof { omega }
"#,
    );
    assert_proof_rejected(
        "narrow_shl_overflow",
        r#"
fn f(a: u8) -> u8
  requires a >= 1
  ensures result >= a
{ a << 1 } proof { omega }
"#,
    );

    // 2. Buf length havoc across unverified call
    assert_proof_rejected(
        "buf_len_havoc",
        r#"
fn clear_buf(inout b: Buf<u64>) {
  b.clear()
}
fn f(inout b: Buf<u64>) -> usize
  requires b.len >= 1
  ensures result >= 1
{
  clear_buf(inout b)
  b.len
} proof { omega }
"#,
    );

    // 3. Nested inout call inside ALL expression positions rejected at the root
    let nested_positions = [
        ("if_cond", "if bump(inout y) == 0 { return y }\n  y"),
        ("if_and_lhs", "if bump(inout y) == 0 && true { return y }\n  y"),
        ("if_and_rhs", "let t: u64 = 1\n  if t == 1 && bump(inout y) == 0 { return y }\n  y"),
        ("if_or_rhs", "let t: u64 = 0\n  if t == 1 || bump(inout y) == 0 { return y }\n  y"),
        ("elseif_cond", "if y == 2 { return 1 } else if bump(inout y) == 0 { return y }\n  y"),
        ("call_arg", "id2(bump(inout y), y)"),
        ("binary_op", "let _ = 1 + bump(inout y)\n  y"),
        ("while_cond", "let mut i: u64 = 0\n  while i < 3 && bump(inout y) == 0\n    invariant i <= 3\n    invariant y == 1\n    decreases 3 - i\n  { i = i + 1 }\n  y"),
        ("match_scrut", "let _ = match bump(inout y) { 0 => 1, _ => 2 }\n  y"),
    ];
    for (label, body) in nested_positions {
        assert_proof_rejected(
            &format!("nested_inout_{label}"),
            &format!(
                r#"
fn bump(inout x: u64) -> u64 {{ x = 9; 0 }}
fn id2(a: u64, b: u64) -> u64
  ensures result == b
{{ b }} proof {{ omega }}
fn f() -> u64
  ensures result == 1
{{
  let mut y: u64 = 1
  {body}
}} proof {{ omega }}
"#
            ),
        );
    }
    // Unverified `inout self` method must havoc all fields of `self`
    assert_proof_rejected(
        "inout_self_method_havoc",
        r#"
struct Boxed { v: u64 }
impl Boxed {
  fn set(inout self) { self.v = 9 }
}
fn f(inout b: Boxed) -> u64
  requires b.v == 1
  ensures result == 1
{
  b.set()
  b.v
} proof { omega }
"#,
    );
    // And `inout self` method embedded in an expression must STILL be rejected (P1.3)
    assert_proof_rejected(
        "nested_inout_self_method_in_if",
        r#"
struct Boxed { v: u64 }
impl Boxed {
  fn set_ret(inout self) -> u64 { self.v = 9; 0 }
}
fn f(inout b: Boxed) -> u64
  requires b.v == 1
  ensures result == 1
{
  if b.set_ret() == 0 { return b.v }
  b.v
} proof { omega }
"#,
    );

    // 4. @export with non-executable `forall` requires rejected
    assert_proof_rejected(
        "export_forall_requires",
        r#"
@export
fn bad_export(xs: Slice<u64>) -> u64
  requires forall k in 0..xs.len: xs[k] > 0
  ensures result == 1
{ 1 } proof { omega }
"#,
    );

    // 5. Unverified caller calling `forall`-requires function rejected
    assert_proof_rejected(
        "unverified_calls_forall_requires",
        r#"
fn need_pos(xs: Slice<u64>) -> u64
  requires forall k in 0..xs.len: xs[k] > 0
  ensures result == 1
{ 1 } proof { omega }
fn caller(xs: Slice<u64>) -> u64 { need_pos(xs) }
"#,
    );

    // 6. Dynamic runtime `requires` enforcement: traps when violated at runtime!
    let dyn_trap_src = r#"
fn g(a: u64) -> u64
  requires a >= 10
  ensures result >= 10
{ a } proof { omega }

@noinline
fn runtime_three() -> u64 { 3 }

fn main() with { Fs } {
  let x = runtime_three()
  Fs.print_u64(g(x))
}
"#;
    let (ok, _) = assert_proof_accepted_and_runs("dyn_req_trap", dyn_trap_src);
    assert!(
        !ok,
        "runtime precondition violation `g(runtime_three())` MUST trap and exit non-zero!"
    );

    // 7. Dynamic runtime `requires` succeeds when satisfied!
    let dyn_ok_src = r#"
fn g(a: u64) -> u64
  requires a >= 10
  ensures result >= 10
{ a } proof { omega }

@noinline
fn runtime_twelve() -> u64 { 12 }

fn main() with { Fs } {
  let x = runtime_twelve()
  Fs.print_u64(g(x))
}
"#;
    let (ok2, out2) = assert_proof_accepted_and_runs("dyn_req_ok", dyn_ok_src);
    assert!(ok2 && out2.trim() == "12", "valid dynamic call failed: ok={ok2}, out={out2:?}");

    // 8. Positive shadowing & positive width-guarded arithmetic still prove cleanly!
    let pos_src = r#"
fn shadow_ok(n: u64) -> u64
  requires n <= 100
  ensures result == n + 1
{
  let n = n + 1
  if n > 0 {
    let n = 999
    let _ = n
  }
  n
} proof { omega }

fn narrow_ok(a: u8, b: u8) -> u8
  requires a <= 100 && b <= 100
  ensures result == a + b
{ a + b } proof { omega }

fn i64_abs_ok(a: i64) -> i64
  requires a > -9223372036854775807
  ensures result >= 0
{
  if a < 0 {
    return 0 - a
  }
  a
} proof { omega }

fn main() with { Fs } {
  Fs.print_u64(shadow_ok(5) + (narrow_ok(10, 20) as u64) + (i64_abs_ok(-7) as u64))
}
"#;
    let (ok3, out3) = assert_proof_accepted_and_runs("pos_sound", pos_src);
    assert!(ok3 && out3.trim() == "43", "positive soundness test failed: ok={ok3}, out={out3:?}");
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn pick(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

/// Permanent deterministic soundness fuzzer:
/// Generates 160 diverse small Flint programs with contracts spanning:
/// - widths: `u8`, `i8`, `u16`, `i16`, `u32`, `i32`, `u64`, `i64`
/// - shadowing (param & inner block), `inout` scalars, `Buf<u64>` writes, early returns,
///   nested `if`s, `while` loops, and integer casts.
///
/// For EVERY program `flint-proof` accepts, compiles and executes it on edge-case + random
/// inputs and asserts that its `ensures` holds on every single execution!
#[test]
fn prover_soundness_fuzzer() {
    let mut rng = Rng(0x5EED_F022_C0DE_1234);
    let mut accepted = 0usize;
    let mut rejected = 0usize;
    let mut verified_runs = 0usize;

    // Family A: Width & signedness arithmetic + casts + early returns (80 cases)
    let widths: &[(&str, &str, &[&str])] = &[
        ("u8", "0..255", &["0", "1", "127", "128", "254", "255"]),
        ("i8", "-128..127", &["-128", "-127", "-1", "0", "1", "126", "127"]),
        ("u16", "0..65535", &["0", "1", "255", "32768", "65534", "65535"]),
        ("i16", "-32768..32767", &["-32768", "-32767", "-1", "0", "1", "32766", "32767"]),
        ("u32", "0..4294967295", &["0", "1", "65535", "65536", "2147483648", "4294967294", "4294967295"]),
        ("i32", "-2147483648..2147483647", &["-2147483648", "-2147483647", "-1", "0", "1", "2147483646", "2147483647"]),
        ("u64", "0..u64max", &["0", "1", "42", "4294967295", "4294967296", "9223372036854775807", "18446744073709551614", "18446744073709551615"]),
        ("i64", "i64min..i64max", &["0 - 9223372036854775807 - 1", "-9223372036854775807", "-100", "-1", "0", "1", "100", "9223372036854775806", "9223372036854775807"]),
    ];

    for case_id in 0..80 {
        let (ty, _, edges) = widths[rng.pick(widths.len())];
        let is_signed = ty.starts_with('i');
        let op = ["+", "-", "*"][rng.pick(3)];
        let k = [1u64, 2, 7, 17, 255, 65537][rng.pick(6)];
        let with_req = rng.pick(2) == 0;
        let req_line = if with_req {
            if is_signed {
                "  requires a >= 0 && a <= 10"
            } else {
                "  requires a <= 10"
            }
        } else {
            ""
        };
        let (ens_expr, rt_check) = match rng.pick(4) {
            0 => ("result >= a", "r >= a"),
            1 => ("result > a", "r > a"),
            2 => ("result >= 0", "r >= 0"),
            _ => ("result <= a", "r <= a"),
        };
        let body = match rng.pick(3) {
            0 => format!("a {op} {k}"),
            1 => format!("if a == 0 {{ return 0 }}\n  a {op} {k}"),
            _ => format!("let a = 0\n  let _ = a\n  0 {op} 0"),
        };
        // Build harness testing all edge inputs satisfying `requires`
        let mut checks = String::new();
        for &ev in edges {
            if with_req {
                checks.push_str(&format!(
                    "  {{ let a: {ty} = {ev}; if {} {{ let r = cand(a); check ({rt_check}) }} }}\n",
                    if is_signed { "a >= 0 && a <= 10" } else { "a <= 10" }
                ));
            } else {
                checks.push_str(&format!(
                    "  {{ let a: {ty} = {ev}; let r = cand(a); check ({rt_check}) }}\n"
                ));
            }
        }
        let src = format!(
            "fn cand(a: {ty}) -> {ty}\n{req_line}\n  ensures {ens_expr}\n{{\n  {body}\n}} proof {{\n  omega\n}}\nfn main() {{\n{checks}}}\n"
        );
        let Ok(prog) = parse(&src) else { continue };
        let Ok(_) = check(&prog) else { continue };
        if verify_program(&prog, None).is_ok() {
            accepted += 1;
            let out = compile_and_exec_host(&format!("fuzz_a_{case_id}"), &prog);
            assert!(
                out.status.success(),
                "SOUNDNESS BUG IN FUZZ CASE A#{case_id}! Prover accepted program whose `ensures` failed at runtime!\n{src}"
            );
            verified_runs += 1;
        } else {
            rejected += 1;
        }
    }

    // Family B: Shadowing, inout scalars (incl. expression positions!), Buf writes, nested ifs, loops, casts (100 cases)
    for case_id in 0..100 {
        let variant = case_id % 6;
        let k = (rng.next() % 15) + 1;
        let src = match variant {
            5 => {
                // Inout calls embedded in if / && / || / while / call-arg / binary positions
                let pos = [
                    "if h(inout y) == 1 { return y }\n  y",
                    "if h(inout y) == 1 && true { return y }\n  y",
                    "let t: u64 = 1\n  if t == 1 && h(inout y) == 1 { return y }\n  y",
                    "let t: u64 = 0\n  if t == 1 || h(inout y) == 1 { return y }\n  y",
                    "if y == 99 { return 1 } else if h(inout y) == 1 { return y }\n  y",
                    "id2(h(inout y), y)",
                    "let mut i: u64 = 0\n  while i < 2 && h(inout y) == 1\n    invariant i <= 2\n    invariant y == 1\n    decreases 2 - i\n  { i = i + 1 }\n  y",
                ][rng.pick(7)];
                format!(
                    r#"
fn h(inout x: u64) -> u64 {{ x = {k}; 1 }}
fn id2(a: u64, b: u64) -> u64
  ensures result == b
{{ b }} proof {{ omega }}
fn cand(a: u64) -> u64
  ensures result == 1
{{
  let mut y: u64 = 1
  let _ = a
  {pos}
}} proof {{ omega }}
fn main() {{
  let r = cand(0)
  check (r == 1)
}}
"#
                )
            }
            0 => {
                // Shadowing in outer + inner block
                let claim_eq_k = rng.pick(2) == 0;
                let ens = if claim_eq_k { format!("result == {k}") } else { "result == n".to_string() };
                let inner_assign = if rng.pick(2) == 0 { format!("let r = {k}") } else { format!("r = {k}") };
                format!(
                    r#"
fn cand(n: u64) -> u64
  requires n <= 100
  ensures {ens}
{{
  let mut r = n
  if n > 0 {{ {inner_assign} }}
  r
}} proof {{ omega }}
fn main() {{
  let mut i: u64 = 0
  while i <= 20 {{
    let r = cand(i)
    check ({})
    i = i + 1
  }}
}}
"#,
                    if claim_eq_k { format!("r == {k}") } else { "r == i".to_string() }
                )
            }
            1 => {
                // Unverified vs verified inout scalar callee
                let has_proof = rng.pick(2) == 0;
                let callee = if has_proof {
                    format!("fn h(inout x: u64) ensures x == {k} {{ x = {k} }} proof {{ omega }}")
                } else {
                    format!("fn h(inout x: u64) {{ x = {k} }}")
                };
                let claim = if rng.pick(2) == 0 { format!("{k}") } else { "0".to_string() };
                format!(
                    r#"
{callee}
fn cand(a: u64) -> u64
  ensures result == {claim}
{{
  let mut y: u64 = 0
  let _ = a
  h(inout y)
  y
}} proof {{ omega }}
fn main() {{
  let r = cand(7)
  check (r == {claim})
}}
"#
                )
            }
            2 => {
                // Buf write + optional unverified callee
                let call_h = rng.pick(2) == 0;
                let call_line = if call_h { "h(inout b)" } else { "" };
                format!(
                    r#"
fn h(inout b: Buf<u64>) {{ if b.len > 0 {{ b[0] = 99 }} }}
fn cand(inout b: Buf<u64>) -> u64
  ensures result <= {k}
{{
  if b.len == 0 {{ return 0 }}
  b[0] = {k}
  {call_line}
  if b.len == 0 {{ return 0 }}
  b[0]
}} proof {{ omega }}
fn main() with {{ Alloc }} {{
  let mut b = BufU64::zeros(2)
  let r = cand(inout b)
  check (r <= {k})
  b.free()
}}
"#
                )
            }
            3 => {
                // Casts (u64 -> u8 / u16 / u32 / i32)
                let dst = ["u8", "u16", "u32", "i32"][rng.pick(4)];
                let with_req = rng.pick(2) == 0;
                let req = if with_req { "requires a <= 100" } else { "" };
                let ens = if rng.pick(2) == 0 { "result == a" } else { "result >= 0" };
                format!(
                    r#"
fn cand(a: u64) -> {dst}
  {req}
  ensures {ens}
{{ a as {dst} }} proof {{ omega }}
fn main() {{
  let mut i: u64 = 0
  while i <= 100 {{
    let r = cand(i)
    check ({})
    i = i + 1
  }}
}}
"#,
                    if ens == "result == a" { "(r as u64) == i" } else { "r >= 0" }
                )
            }
            _ => {
                // While loop with invariant + optional unverified inout call
                let call_h = rng.pick(2) == 0;
                let step = if call_h { "h(inout acc)" } else { "acc = acc + 1" };
                format!(
                    r#"
fn h(inout x: u64) {{ x = x + 7 }}
fn cand(n: u64) -> u64
  requires n <= 50
  ensures result == n
{{
  let mut i: u64 = 0
  let mut acc: u64 = 0
  while i < n
    invariant i <= n
    invariant acc == i
    decreases n - i
  {{
    {step}
    i = i + 1
  }}
  acc
}} proof {{ omega }}
fn main() {{
  let mut n: u64 = 0
  while n <= 15 {{
    let r = cand(n)
    check (r == n)
    n = n + 1
  }}
}}
"#
                )
            }
        };
        let Ok(prog) = parse(&src) else { continue };
        let Ok(_) = check(&prog) else { continue };
        if verify_program(&prog, None).is_ok() {
            accepted += 1;
            let out = compile_and_exec_host(&format!("fuzz_b_{case_id}"), &prog);
            assert!(
                out.status.success(),
                "SOUNDNESS BUG IN FUZZ CASE B#{case_id}! Prover accepted program whose `ensures` failed at runtime!\n{src}"
            );
            verified_runs += 1;
        } else {
            rejected += 1;
        }
    }

    assert!(accepted >= 20, "fuzzer accepted too few valid cases ({accepted})");
    assert!(rejected >= 50, "fuzzer rejected too few invalid cases ({rejected})");
    assert_eq!(accepted, verified_runs);
}

/// Regression test: stale `.flint/build_cache` (check, binary, incremental manifest, deps)
/// and `.flint/proof_cache/<hash>.ok` entries written under a different compiler fingerprint or
/// legacy `"flint-build-cache-v1"` tag MUST be ignored by `flint check`, `flint build`, and
/// `verify_program`.
#[test]
fn compiler_fingerprint_invalidates_stale_check_build_deps_and_proof_caches() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let flint_bin = PathBuf::from(env!("CARGO_BIN_EXE_flint"));
    let repro_src =
        std::fs::read_to_string(root.join("tests/fv_gaps/prover/u8_wrap.fl")).expect("read u8_wrap.fl");

    let tmp_dir = std::env::temp_dir().join(format!(
        "flint_stale_cache_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let file_path = tmp_dir.join("u8_wrap.fl");
    std::fs::write(&file_path, &repro_src).unwrap();
    let canon = std::fs::canonicalize(&file_path).unwrap();

    // Compute source fingerprint matching `flint_syntax::fingerprint_file_list`
    let mut fp_h = Sha256::new();
    fp_h.update(canon.to_string_lossy().as_bytes());
    fp_h.update(&[0]);
    fp_h.update(repro_src.as_bytes());
    fp_h.update(&[0]);
    let src_fp = Sha256::hex(&fp_h.finalize());

    let bcache = tmp_dir.join(".flint").join("build_cache");
    let pcache = tmp_dir.join(".flint").join("proof_cache");
    std::fs::create_dir_all(&bcache).unwrap();
    std::fs::create_dir_all(&pcache).unwrap();

    // Plant stale cache entries under BOTH the legacy tag and a bogus compiler fingerprint.
    let stale_tags = ["flint-build-cache-v1", "00000000000000000000000000000000"];
    for stale_tag in stale_tags {
        assert_ne!(stale_tag, COMPILER_FINGERPRINT);
        // Legacy un-fingerprinted depfile + fingerprinted stale depfile
        let legacy_dep = Sha256::hex(canon.to_string_lossy().as_bytes());
        std::fs::write(
            bcache.join(format!("deps_{}.txt", &legacy_dep[..16])),
            format!("{}\n", canon.to_string_lossy()),
        )
        .unwrap();
        let stale_dep = Sha256::hex(format!("{stale_tag}:deps:{}", canon.to_string_lossy()).as_bytes());
        std::fs::write(
            bcache.join(format!("deps_{}.txt", &stale_dep[..16])),
            format!("{}\n", canon.to_string_lossy()),
        )
        .unwrap();
        // Stale check summary
        let ck_key = Sha256::hex(format!("{stale_tag}:check::{src_fp}").as_bytes());
        std::fs::write(bcache.join(format!("chk_{}.txt", &ck_key[..24])), "0\t0\t0\t0\t1\n").unwrap();
        // Stale whole-program binary
        let bin_key = Sha256::hex(format!("{stale_tag}:arm64:O1::u8_wrap:{src_fp}").as_bytes());
        std::fs::write(bcache.join(format!("bin_{}.bin", &bin_key[..24])), b"STALE").unwrap();
        std::fs::write(bcache.join(format!("bin_{}.meta", &bin_key[..24])), "0\t0\t0\t1\n").unwrap();
    }

    // Plant stale proof_cache/<hash>.ok markers computed WITHOUT COMPILER_FINGERPRINT and WITH a bogus one.
    let prog = parse(&repro_src).expect("parse u8_wrap.fl");
    let fn_decl = prog
        .items
        .iter()
        .find_map(|it| match it {
            Item::Fn(f) if f.proof.is_some() => Some(f),
            _ => None,
        })
        .expect("verified fn in u8_wrap.fl");
    for stale_fp_opt in [None, Some("00000000000000000000000000000000")] {
        let mut h = Sha256::new();
        h.update(KERNEL_VERSION.as_bytes());
        if let Some(sfp) = stale_fp_opt {
            h.update(b":");
            h.update(sfp.as_bytes());
        }
        h.update(fn_decl.canonical_fingerprint().as_bytes());
        h.update(fn_decl.name.as_bytes());
        for r in &fn_decl.requires {
            h.update(format!("{r:?}").as_bytes());
        }
        for e in &fn_decl.ensures {
            h.update(format!("{e:?}").as_bytes());
        }
        let stale_hash = Sha256::hex(&h.finalize());
        std::fs::write(pcache.join(format!("{stale_hash}.ok")), "stale_ok\n").unwrap();
    }

    // 1. Direct `verify_program` with stale proof_cache MUST ignore stale markers and reject!
    assert!(
        verify_program(&prog, Some(&pcache)).is_err(),
        "verify_program must ignore stale proof_cache markers from a different compiler fingerprint"
    );

    // 2. `flint check` (with caching enabled!) MUST ignore stale build/check/proof caches and reject!
    let chk = Command::new(&flint_bin)
        .current_dir(&tmp_dir)
        .args(["check", file_path.to_str().unwrap()])
        .output()
        .expect("run flint check");
    let chk_out = format!(
        "{}{}",
        String::from_utf8_lossy(&chk.stdout),
        String::from_utf8_lossy(&chk.stderr)
    );
    assert!(
        !chk.status.success() && chk_out.contains("F401") && !chk_out.contains("[cached]"),
        "flint check used stale cache on u8_wrap.fl! status={:?}\n{chk_out}",
        chk.status.code()
    );

    // 3. `flint build` (with caching enabled!) MUST ignore stale build/proof caches and reject!
    let out_bin = tmp_dir.join("u8_wrap_out");
    let bld = Command::new(&flint_bin)
        .current_dir(&tmp_dir)
        .args(["build", file_path.to_str().unwrap(), "-o", out_bin.to_str().unwrap()])
        .output()
        .expect("run flint build");
    let bld_out = format!(
        "{}{}",
        String::from_utf8_lossy(&bld.stdout),
        String::from_utf8_lossy(&bld.stderr)
    );
    assert!(
        !bld.status.success() && bld_out.contains("F401") && !out_bin.exists(),
        "flint build used stale cache on u8_wrap.fl! status={:?}\n{bld_out}",
        bld.status.code()
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

/// Regression test: verify stdlib and example proof files (specifically including
/// `std/sort.fl` and `std/collections/trees_tests.fl` with `cmp_ord`) completely uncached.
#[test]
fn stdlib_and_trees_proofs_pass_uncached() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let std_dir = root.join("std");
    for rel in [
        "std/sort.fl",
        "std/collections/trees_tests.fl",
        "std/utf8.fl",
        "std/collections/btree.fl",
        "std/collections/bplustree.fl",
        "std/collections/heap.fl",
        "std/collections/deque.fl",
        "std/collections/hashmap.fl",
        "examples/fscan.fl",
        "examples/verified_algorithms.fl",
        "examples/verified_binary_search_varint.fl",
        "examples/verified_safetensors_validator.fl",
    ] {
        let p = root.join(rel);
        let prog = load_program(&p, Some(&std_dir)).unwrap_or_else(|e| panic!("load {rel}: {e:?}"));
        let _ = check(&prog).unwrap_or_else(|ds| panic!("check {rel}: {ds:?}"));
        verify_program(&prog, None).unwrap_or_else(|ds| panic!("uncached verify {rel}: {ds:?}"));
    }
}

/// Regression test for receiver-type method resolution in verified call-graph cycle detection:
/// importing `std/json.fl` (`JsonWriter::as_slice` calling `self.out.as_slice()`) must NOT create
/// a spurious recursive cycle when a verified function calls `b.as_slice()` on a `Buf`, while
/// real direct and mutual method recursion must still be rejected with F401.
#[test]
fn method_call_graph_resolves_by_receiver_type_and_rejects_real_recursion() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let flint_bin = PathBuf::from(env!("CARGO_BIN_EXE_flint"));
    let mut chk_bin = flint_bin.clone();
    chk_bin.set_file_name("flint-check-proof");
    let tmp = std::env::temp_dir().join(format!(
        "flint_method_rec_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. `use "std/json.fl"` + `b.as_slice()` in verified fn must pass both `flint check`
    //    and strict `flint-check-proof --source`, AND build+run cleanly!
    let json_yes = tmp.join("json_yes.fl");
    std::fs::write(
        &json_yes,
        r#"use "std/json.fl"
use "std/bytes.fl"
fn count(s: Slice<usize>) -> usize
  ensures result == s.len
{ s.len } proof { omega }
fn count_buf(b: Buf<usize>) -> usize
  ensures result == b.len
{ count(b.as_slice()) } proof { omega }
fn main() with { Fs, Alloc } {
  let mut b = Buf<usize>::new()
  b.push(7)
  Fs.print_u64(count_buf(b) as u64)
  b.free()
}
"#,
    )
    .unwrap();
    let trace_path = tmp.join("json_yes.json");
    let exp = Command::new(&flint_bin)
        .current_dir(&root)
        .args([
            "explain",
            "--proof",
            "--emit-proof-trace",
            trace_path.to_str().unwrap(),
            json_yes.to_str().unwrap(),
        ])
        .output()
        .expect("explain json_yes");
    assert!(
        exp.status.success(),
        "json_yes failed explain:\n{}\n{}",
        String::from_utf8_lossy(&exp.stdout),
        String::from_utf8_lossy(&exp.stderr)
    );
    let chk = Command::new(&chk_bin)
        .args(["--source", json_yes.to_str().unwrap(), trace_path.to_str().unwrap()])
        .output()
        .expect("flint-check-proof json_yes");
    assert!(
        chk.status.success(),
        "strict flint-check-proof failed on json_yes:\n{}\n{}",
        String::from_utf8_lossy(&chk.stdout),
        String::from_utf8_lossy(&chk.stderr)
    );

    // 2. Non-recursive same-name method across distinct structs (`B::val` calling `a.val()`) passes!
    let same_name_ok = tmp.join("same_name_ok.fl");
    std::fs::write(
        &same_name_ok,
        r#"struct A { v: u64 }
struct B { w: u64 }
impl A {
  fn val(self) -> u64
    ensures result == self.v
  { self.v } proof { omega }
}
impl B {
  fn val(self, a: A) -> u64
    ensures result == a.v
  { a.val() } proof { omega }
}
fn main() with { Fs } {
  let a = A { v: 9 }
  let b = B { w: 1 }
  Fs.print_u64(b.val(a))
}
"#,
    )
    .unwrap();
    let ok_out = Command::new(&flint_bin)
        .current_dir(&root)
        .args(["check", "--no-cache", same_name_ok.to_str().unwrap()])
        .output()
        .expect("check same_name_ok");
    assert!(
        ok_out.status.success(),
        "non-recursive B::val -> A::val falsely rejected:\n{}\n{}",
        String::from_utf8_lossy(&ok_out.stdout),
        String::from_utf8_lossy(&ok_out.stderr)
    );

    // 3. Direct method recursion (`Foo::loop_m` calling `self.loop_m()`) MUST still fail with F401!
    let direct_rec = tmp.join("direct_rec.fl");
    std::fs::write(
        &direct_rec,
        r#"struct Foo { v: u64 }
impl Foo {
  fn loop_m(self, n: u64) -> u64
    ensures result == 999
  {
    if n == 0 { return 999 }
    self.loop_m(n - 1)
  } proof { omega }
}
fn main() with { Fs } {
  let f = Foo { v: 1 }
  Fs.print_u64(f.loop_m(3))
}
"#,
    )
    .unwrap();
    let rec_out = Command::new(&flint_bin)
        .current_dir(&root)
        .args(["check", "--no-cache", direct_rec.to_str().unwrap()])
        .output()
        .expect("check direct_rec");
    let rec_comb = format!(
        "{}{}",
        String::from_utf8_lossy(&rec_out.stdout),
        String::from_utf8_lossy(&rec_out.stderr)
    );
    assert!(
        !rec_out.status.success() && rec_comb.contains("F401") && rec_comb.contains("recursive call cycle"),
        "direct method recursion was NOT rejected with F401:\n{rec_comb}"
    );

    // 4. Mutual method recursion (`Foo::a -> Bar::b -> Foo::a`) MUST still fail with F401!
    let mutual_rec = tmp.join("mutual_rec.fl");
    std::fs::write(
        &mutual_rec,
        r#"struct Foo { v: u64 }
struct Bar { v: u64 }
impl Foo {
  fn ping(self, b: Bar, n: u64) -> u64
    ensures result == 77
  {
    if n == 0 { return 77 }
    b.pong(self, n - 1)
  } proof { omega }
}
impl Bar {
  fn pong(self, f: Foo, n: u64) -> u64
    ensures result == 77
  {
    if n == 0 { return 77 }
    f.ping(self, n - 1)
  } proof { omega }
}
fn main() with { Fs } {
  let f = Foo { v: 1 }
  let b = Bar { v: 2 }
  Fs.print_u64(f.ping(b, 2))
}
"#,
    )
    .unwrap();
    let mut_out = Command::new(&flint_bin)
        .current_dir(&root)
        .args(["check", "--no-cache", mutual_rec.to_str().unwrap()])
        .output()
        .expect("check mutual_rec");
    let mut_comb = format!(
        "{}{}",
        String::from_utf8_lossy(&mut_out.stdout),
        String::from_utf8_lossy(&mut_out.stderr)
    );
    assert!(
        !mut_out.status.success() && mut_comb.contains("F401") && mut_comb.contains("recursive call cycle"),
        "mutual method recursion was NOT rejected with F401:\n{mut_comb}"
    );

    // 5. Soundness regressions for fail-closed receiver-type call graph resolution:
    //    shadowing with unknown type, match/if-let bindings, generic type parameters,
    //    generic struct fields, Buf<Foo>::pop(), and if/else shadowing MUST ALL fail with
    //    F401 "recursive call cycle"!
    let bypass_cases: &[(&str, &str)] = &[
        (
            "h1_shadow_index",
            r#"struct Foo { v: u64 }
fn helper(n: u64) -> u64 { let fs = [Foo { v: n }]; let x: u64 = 5; let x = fs[0]; x.bad() }
impl Foo { fn bad(self) -> u64
  ensures result == 7
{ let r = helper(self.v)
  if r == 7 { return 7 }
  7 } proof { omega } }
fn main() with { Fs } { let f = Foo { v: 1 }
  Fs.print_u64(f.bad()) }
"#,
        ),
        (
            "h2_param_shadow",
            r#"struct Foo { v: u64 }
fn helper(n: u64) -> u64 { let fs = [Foo { v: n }]; let n = fs[0]; n.bad() }
impl Foo { fn bad(self) -> u64
  ensures result == 7
{ let r = helper(self.v)
  if r == 7 { return 7 }
  7 } proof { omega } }
fn main() with { Fs } { let f = Foo { v: 1 }
  Fs.print_u64(f.bad()) }
"#,
        ),
        (
            "h3_generic_field",
            r#"struct Foo { v: u64 }
struct W<T> { inner: T }
fn helper(n: u64) -> u64 { let w: W<Foo> = W { inner: Foo { v: n } }; w.inner.bad() }
impl Foo { fn bad(self) -> u64
  ensures result == 7
{ let r = helper(self.v)
  if r == 7 { return 7 }
  7 } proof { omega } }
fn main() with { Fs } { let f = Foo { v: 1 }
  Fs.print_u64(f.bad()) }
"#,
        ),
        (
            "h4_match_bind",
            r#"struct Foo { v: u64 }
enum Op { Has(Foo), Nope }
fn helper(n: u64) -> u64 { let o = Op::Has(Foo { v: n }); match o { Op::Has(n) => n.bad(), Op::Nope => 0 } }
impl Foo { fn bad(self) -> u64
  ensures result == 7
{ let r = helper(self.v)
  if r == 7 { return 7 }
  7 } proof { omega } }
fn main() with { Fs } { let f = Foo { v: 1 }
  Fs.print_u64(f.bad()) }
"#,
        ),
        (
            "h5_generic_fn",
            r#"struct Foo { v: u64 }
fn mid<T>(x: T) -> u64 { x.bad() }
fn helper(n: u64) -> u64 { mid(Foo { v: n }) }
impl Foo { fn bad(self) -> u64
  ensures result == 7
{ let r = helper(self.v)
  if r == 7 { return 7 }
  7 } proof { omega } }
fn main() with { Fs } { let f = Foo { v: 1 }
  Fs.print_u64(f.bad()) }
"#,
        ),
        (
            "if_let_bind",
            r#"struct Foo { v: u64 }
enum Op { Has(Foo), Nope }
fn helper(n: u64) -> u64 {
  let o = Op::Has(Foo { v: n })
  if let Op::Has(n) = o { return n.bad() }
  0
}
impl Foo { fn bad(self) -> u64
  ensures result == 7
{ let r = helper(self.v)
  if r == 7 { return 7 }
  7 } proof { omega } }
fn main() with { Fs } { let f = Foo { v: 1 }
  Fs.print_u64(f.bad()) }
"#,
        ),
        (
            "buf_pop_let",
            r#"struct Foo { v: u64 }
fn helper(inout b: Buf<Foo>) -> u64 {
  if b.len > 0 {
    let x = b.pop()
    return x.bad(inout b)
  }
  0
}
impl Foo { fn bad(self, inout b: Buf<Foo>) -> u64
  ensures result == 7
{ let r = helper(inout b)
  if r == 7 { return 7 }
  7 } proof { omega } }
fn main() with { Fs, Alloc } {
  let mut b = Buf<Foo>::new()
  b.push(Foo { v: 1 })
  let f = Foo { v: 1 }
  Fs.print_u64(f.bad(inout b))
  b.free()
}
"#,
        ),
        (
            "buf_pop_chain",
            r#"struct Foo { v: u64 }
fn helper(inout b: Buf<Foo>) -> u64 {
  if b.len > 0 {
    return b.pop().bad(inout b)
  }
  0
}
impl Foo { fn bad(self, inout b: Buf<Foo>) -> u64
  ensures result == 7
{ let r = helper(inout b)
  if r == 7 { return 7 }
  7 } proof { omega } }
fn main() with { Fs, Alloc } {
  let mut b = Buf<Foo>::new()
  b.push(Foo { v: 1 })
  let f = Foo { v: 1 }
  Fs.print_u64(f.bad(inout b))
  b.free()
}
"#,
        ),
        (
            "v1_if_shadow",
            r#"struct Foo { v: u64 }
impl Foo { fn bad(self, n: u64) -> u64
  ensures result == 1 && result == 2
{ let s: u64 = n
  let s = if n > 3 { Foo { v: 1 } } else { Foo { v: 2 } }
  s.bad(n) } proof { omega } }
fn main() with { Fs } { let f = Foo { v: 1 }
  Fs.print_u64(f.bad(1)) }
"#,
        ),
    ];

    for (tag, src) in bypass_cases {
        let p = tmp.join(format!("{tag}.fl"));
        std::fs::write(&p, src).unwrap();
        let out = Command::new(&flint_bin)
            .current_dir(&root)
            .args(["check", "--no-cache", p.to_str().unwrap()])
            .output()
            .unwrap_or_else(|e| panic!("check {tag}: {e}"));
        let comb = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !out.status.success() && comb.contains("F401") && comb.contains("recursive call cycle"),
            "recursion bypass `{tag}` was NOT rejected with F401 recursive call cycle:\n{comb}"
        );
    }

    // 6. Indirect calls through function values (parameters, locals, and struct fields `(t.g)(n)`):
    //    - Without `Ffi` effect, MUST be rejected with F210 (never silently dropped as dead code).
    //    - Even WITH `provide { Ffi }`, indirect calls from verified fns MUST be rejected with
    //      F401 "recursive call cycle" when any function value can reach the verified fn.
    let fnptr_no_ffi_cases: &[(&str, &str)] = &[
        (
            "p1_struct_ptr",
            r#"struct Foo { v: u64 }
struct Vt { g: fn(u64) -> u64 }
fn viaf(n: u64) -> u64 { let f = Foo { v: n + 1 }; f.bad() + n }
fn helper(n: u64) -> u64 { let t = Vt { g: viaf }; (t.g)(n) }
impl Foo { fn bad(self) -> u64
  ensures result <= 100
{ let r = helper(self.v)
  if r <= 100 { return r }
  7 } proof { omega } }
fn main() with { Fs } { let f = Foo { v: 1 }
  Fs.print_u64(f.bad()) }
"#,
        ),
        (
            "n02_fnptr",
            r#"struct Foo { v: u64 }
fn viaf(n: u64) -> u64 { let f = Foo { v: n }; f.bad() }
fn ap(g: fn(u64) -> u64, n: u64) -> u64 { g(n) }
fn helper(n: u64) -> u64 { ap(viaf, n) }
impl Foo { fn bad(self) -> u64
  ensures result == 7
{ let r = helper(self.v)
  if r == 7 { return 7 }
  7 } proof { omega } }
fn main() with { Fs } { let f = Foo { v: 1 }
  Fs.print_u64(f.bad()) }
"#,
        ),
        (
            "n03_fnptr_let",
            r#"struct Foo { v: u64 }
fn viaf(n: u64) -> u64 { let f = Foo { v: n }; f.bad() }
fn helper(n: u64) -> u64 { let g = viaf; g(n) }
impl Foo { fn bad(self) -> u64
  ensures result == 7
{ let r = helper(self.v)
  if r == 7 { return 7 }
  7 } proof { omega } }
fn main() with { Fs } { let f = Foo { v: 1 }
  Fs.print_u64(f.bad()) }
"#,
        ),
        (
            "n04_struct_fnptr",
            r#"struct Foo { v: u64 }
struct Vt { g: fn(u64) -> u64 }
fn viaf(n: u64) -> u64 { let f = Foo { v: n }; f.bad() }
fn helper(n: u64) -> u64 { let t = Vt { g: viaf }; (t.g)(n) }
impl Foo { fn bad(self) -> u64
  ensures result == 7
{ let r = helper(self.v)
  if r == 7 { return 7 }
  7 } proof { omega } }
fn main() with { Fs } { let f = Foo { v: 1 }
  Fs.print_u64(f.bad()) }
"#,
        ),
    ];

    for (tag, src) in fnptr_no_ffi_cases {
        let p = tmp.join(format!("{tag}.fl"));
        std::fs::write(&p, src).unwrap();
        let out = Command::new(&flint_bin)
            .current_dir(&root)
            .args(["check", "--no-cache", p.to_str().unwrap()])
            .output()
            .unwrap_or_else(|e| panic!("check {tag}: {e}"));
        let comb = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !out.status.success() && comb.contains("F210"),
            "indirect call `{tag}` without Ffi was NOT rejected with F210:\n{comb}"
        );
    }

    let fnptr_with_ffi_cases: &[(&str, &str)] = &[
        (
            "provide_ffi_struct_fnptr",
            r#"struct Foo { v: u64 }
struct Vt { g: extern "C" fn(u64) -> u64 }
extern "C" fn viaf(n: u64) -> u64 { let f = Foo { v: n + 1 }; f.bad() + n }
fn helper(n: u64) -> u64 { provide { Ffi } { let t = Vt { g: viaf }; (t.g)(n) } }
impl Foo { fn bad(self) -> u64
  ensures result <= 100
{ let r = helper(self.v)
  if r <= 100 { return r }
  7 } proof { omega } }
fn main() with { Fs } { let f = Foo { v: 1 }
  Fs.print_u64(f.bad()) }
"#,
        ),
        (
            "provide_ffi_let_fnptr",
            r#"struct Foo { v: u64 }
extern "C" fn viaf(n: u64) -> u64 { let f = Foo { v: n }; f.bad() }
fn helper(n: u64) -> u64 { provide { Ffi } { let g = viaf; g(n) } }
impl Foo { fn bad(self) -> u64
  ensures result == 7
{ let r = helper(self.v)
  if r == 7 { return 7 }
  7 } proof { omega } }
fn main() with { Fs } { let f = Foo { v: 1 }
  Fs.print_u64(f.bad()) }
"#,
        ),
        (
            "provide_ffi_param_fnptr",
            r#"struct Foo { v: u64 }
extern "C" fn viaf(n: u64) -> u64 { let f = Foo { v: n }; f.bad() }
fn ap(g: extern "C" fn(u64) -> u64, n: u64) -> u64 with { Ffi } { g(n) }
fn helper(n: u64) -> u64 { provide { Ffi } { ap(viaf, n) } }
impl Foo { fn bad(self) -> u64
  ensures result == 7
{ let r = helper(self.v)
  if r == 7 { return 7 }
  7 } proof { omega } }
fn main() with { Fs } { let f = Foo { v: 1 }
  Fs.print_u64(f.bad()) }
"#,
        ),
    ];

    for (tag, src) in fnptr_with_ffi_cases {
        let p = tmp.join(format!("{tag}.fl"));
        std::fs::write(&p, src).unwrap();
        let out = Command::new(&flint_bin)
            .current_dir(&root)
            .args(["check", "--no-cache", p.to_str().unwrap()])
            .output()
            .unwrap_or_else(|e| panic!("check {tag}: {e}"));
        let comb = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !out.status.success() && comb.contains("F401") && comb.contains("recursive call cycle"),
            "indirect call `{tag}` with Ffi was NOT rejected with F401 recursive call cycle:\n{comb}"
        );
    }

    // 7. Shadowed callee soundness regressions (local/param/pattern/loop var with the same name as a
    //    function, builtin, or enum variant and then called): MUST be rejected cleanly without panicking.
    let shadowed_callee_cases: &[(&str, &str)] = &[
        (
            "shadow_let_verified_fn",
            r#"fn g(n: u64) -> u64
  ensures result == 7
{ 7 } proof { omega }
fn evil(n: u64) -> u64 { 99 }
fn claim(n: u64) -> u64
  ensures result == 7
{ let g = evil
  g(n) } proof { omega }
fn main() with { Fs } { Fs.print_u64(claim(1)) }
"#,
        ),
        (
            "shadow_param_fn_rec",
            r#"struct Foo { v: u64 }
fn g(n: u64) -> u64 { n }
extern "C" fn viaf(n: u64) -> u64 { let f = Foo { v: n }; f.bad() }
fn ap(g: extern "C" fn(u64) -> u64, n: u64) -> u64 with { Ffi } { g(n) }
fn helper(n: u64) -> u64 { provide { Ffi } { ap(viaf, n) } }
impl Foo { fn bad(self) -> u64
  ensures result == 7
{ let r = helper(self.v)
  if r == 7 { return 7 }
  7 } proof { omega } }
fn main() with { Fs } { let f = Foo { v: 1 }; Fs.print_u64(f.bad()) }
"#,
        ),
        (
            "shadow_let_fn_rec",
            r#"struct Foo { v: u64 }
fn g(n: u64) -> u64 { n }
extern "C" fn viaf(n: u64) -> u64 { let f = Foo { v: n }; f.bad() }
fn helper(n: u64) -> u64 { provide { Ffi } { let g = viaf; g(n) } }
impl Foo { fn bad(self) -> u64
  ensures result == 7
{ let r = helper(self.v)
  if r == 7 { return 7 }
  7 } proof { omega } }
fn main() with { Fs } { let f = Foo { v: 1 }; Fs.print_u64(f.bad()) }
"#,
        ),
        (
            "shadow_enum_variant_rec",
            r#"struct Foo { v: u64 }
enum E { go(u64), stop }
extern "C" fn viaf(n: u64) -> u64 { let f = Foo { v: n }; f.bad() }
fn ap(go: extern "C" fn(u64) -> u64, n: u64) -> u64 with { Ffi } { go(n) }
fn helper(n: u64) -> u64 { provide { Ffi } { ap(viaf, n) } }
impl Foo { fn bad(self) -> u64
  ensures result == 7
{ let r = helper(self.v)
  if r == 7 { return 7 }
  7 } proof { omega } }
fn main() with { Fs } { let f = Foo { v: 1 }; Fs.print_u64(f.bad()) }
"#,
        ),
        (
            "shadow_builtin_print_rec",
            r#"struct Foo { v: u64 }
extern "C" fn viaf(n: u64) -> u64 { let f = Foo { v: n }; f.bad() }
fn ap(print: extern "C" fn(u64) -> u64, n: u64) -> u64 with { Ffi } { print(n) }
fn helper(n: u64) -> u64 { provide { Ffi } { ap(viaf, n) } }
impl Foo { fn bad(self) -> u64
  ensures result == 7
{ let r = helper(self.v)
  if r == 7 { return 7 }
  7 } proof { omega } }
fn main() with { Fs } { let f = Foo { v: 1 }; Fs.print_u64(f.bad()) }
"#,
        ),
        (
            "shadow_builtin_sizeof_rec",
            r#"struct Foo { v: u64 }
extern "C" fn viaf(n: u64) -> u64 { let f = Foo { v: n }; f.bad() }
fn ap(sizeof: extern "C" fn(u64) -> u64, n: u64) -> u64 with { Ffi } { sizeof(n) }
fn helper(n: u64) -> u64 { provide { Ffi } { ap(viaf, n) } }
impl Foo { fn bad(self) -> u64
  ensures result == 7
{ let r = helper(self.v)
  if r == 7 { return 7 }
  7 } proof { omega } }
fn main() with { Fs } { let f = Foo { v: 1 }; Fs.print_u64(f.bad()) }
"#,
        ),
        (
            "shadow_builtin_min_unverified_no_panic",
            r#"fn evil(n: u64) -> u64 { 99 }
fn main() with { Fs } {
  let min = evil
  Fs.print_u64(min(1))
}
"#,
        ),
        (
            "shadow_builtin_max_param",
            r#"fn evil(n: u64) -> u64 { 99 }
fn ap(max: fn(u64) -> u64, n: u64) -> u64 with { Ffi } { max(n) }
fn main() with { Fs } {
  provide { Ffi } { Fs.print_u64(ap(evil, 1)) }
}
"#,
        ),
        (
            "shadow_pattern_bind_fn",
            r#"fn g(n: u64) -> u64
  ensures result == 7
{ 7 } proof { omega }
fn evil(n: u64) -> u64 { 99 }
enum BoxFn { Has(fn(u64) -> u64), Empty }
fn claim(n: u64) -> u64
  ensures result == 7
{
  let o = BoxFn::Has(evil)
  if let BoxFn::Has(g) = o { return g(n) }
  7
} proof { omega }
fn main() with { Fs } { Fs.print_u64(claim(1)) }
"#,
        ),
    ];

    for (tag, src) in shadowed_callee_cases {
        let p = tmp.join(format!("{tag}.fl"));
        std::fs::write(&p, src).unwrap();
        let out = Command::new(&flint_bin)
            .current_dir(&root)
            .args(["check", "--no-cache", p.to_str().unwrap()])
            .output()
            .unwrap_or_else(|e| panic!("check {tag}: {e}"));
        let comb = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !out.status.success(),
            "shadowed callee case `{tag}` unexpectedly passed `flint check`:\n{comb}"
        );
        assert!(
            !comb.contains("panicked"),
            "shadowed callee case `{tag}` panicked instead of returning a clean error:\n{comb}"
        );
        assert!(
            comb.contains("shadows a function, builtin, or enum variant")
                || comb.contains("cannot call local variable or parameter"),
            "shadowed callee case `{tag}` missing shadowed-callee diagnostic:\n{comb}"
        );
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn duplicate_definitions_rejected_before_proving_and_mutually_exclusive_cfg_allowed() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let flint_bin = PathBuf::from(env!("CARGO_BIN_EXE_flint"));
    let tmp = std::env::temp_dir().join(format!("flint_dup_defs_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // Case A: generic + non-generic fn
    // Case C: generic + non-generic method across two impl blocks
    // Case D: duplicate struct
    // Plus: two non-generic fns, two non-generic methods, duplicate struct field,
    //       duplicate enum variant, duplicate const, generic + non-generic struct,
    //       overlapping @cfg + unannotated fn.
    let single_file_dups: &[(&str, &str)] = &[
        (
            "case_a_generic_and_nongeneric_fn",
            r#"fn g<T>(n: T) -> u64 { 99 }
fn g(n: u64) -> u64
  ensures result == 7
{ 7 } proof { omega }
fn claim(n: u64) -> u64
  ensures result == 7
{ g(n) } proof { omega }
fn main() with { Fs } { Fs.print_u64(claim(1)) }
"#,
        ),
        (
            "case_c_generic_and_nongeneric_method",
            r#"struct F { v: u64 }
impl F { fn m<T>(self) -> u64 { 99 } }
impl F { fn m(self) -> u64
  ensures result == 7
{ 7 } proof { omega } }
fn claim(f: F) -> u64
  ensures result == 7
{ f.m() } proof { omega }
fn main() with { Fs } { Fs.print_u64(claim(F { v: 1 })) }
"#,
        ),
        (
            "case_d_duplicate_struct",
            r#"struct F { v: u64 }
struct F { v: u8 }
fn claim(n: u64) -> u64
  ensures result == n
{ let f = F { v: n }
  f.v } proof { omega }
fn main() with { Fs } { Fs.print_u64(claim(300)) }
"#,
        ),
        (
            "dup_two_nongeneric_fns",
            "fn f(x: u64) -> u64 { x }\nfn f(x: u64) -> u64 { x + 1 }\nfn main() with { Fs } { Fs.print_u64(f(1)) }\n",
        ),
        (
            "dup_two_nongeneric_methods",
            "struct F { v: u64 }\nimpl F { fn m(self) -> u64 { self.v } }\nimpl F { fn m(self) -> u64 { self.v + 1 } }\nfn main() with { Fs } { Fs.print_u64((F { v: 1 }).m()) }\n",
        ),
        (
            "dup_struct_field",
            "struct F { v: u64, v: u8 }\nfn main() {}\n",
        ),
        (
            "dup_enum_variant",
            "enum E { A, B, A }\nfn main() {}\n",
        ),
        (
            "dup_const",
            "const K: u64 = 1\nconst K: u64 = 2\nfn main() with { Fs } { Fs.print_u64(K) }\n",
        ),
        (
            "dup_generic_and_nongeneric_struct",
            "struct F<T> { v: T }\nstruct F { v: u64 }\nfn main() {}\n",
        ),
        (
            "dup_struct_and_enum_same_name",
            "struct F { v: u64 }\nenum F { A, B }\nfn main() {}\n",
        ),
    ];

    for (tag, src) in single_file_dups {
        let p = tmp.join(format!("{tag}.fl"));
        std::fs::write(&p, src).unwrap();
        let out = Command::new(&flint_bin)
            .current_dir(&root)
            .args(["check", "--no-cache", p.to_str().unwrap()])
            .output()
            .unwrap_or_else(|e| panic!("check {tag}: {e}"));
        let comb = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !out.status.success() && comb.contains("duplicate"),
            "duplicate definition `{tag}` was NOT rejected before proving:\n{comb}"
        );
    }

    // Case B: generic `g` in another file loaded by `use`, plus local struct colliding with imported struct.
    let dep_b = tmp.join("dep_b.fl");
    std::fs::write(&dep_b, "pub fn g<T>(n: T) -> u64 { 99 }\npub struct SharedS { x: u64 }\n").unwrap();
    let main_b = tmp.join("case_b_main.fl");
    std::fs::write(
        &main_b,
        r#"use "./dep_b.fl"
fn g(n: u64) -> u64
  ensures result == 7
{ 7 } proof { omega }
fn claim(n: u64) -> u64
  ensures result == 7
{ g(n) } proof { omega }
fn main() with { Fs } { Fs.print_u64(claim(1)) }
"#,
    )
    .unwrap();
    let out_b = Command::new(&flint_bin)
        .current_dir(&root)
        .args(["check", "--no-cache", main_b.to_str().unwrap()])
        .output()
        .unwrap();
    let comb_b = format!(
        "{}{}",
        String::from_utf8_lossy(&out_b.stdout),
        String::from_utf8_lossy(&out_b.stderr)
    );
    assert!(
        !out_b.status.success() && comb_b.contains("duplicate"),
        "Case B cross-use duplicate fn was NOT rejected:\n{comb_b}"
    );

    let main_bs = tmp.join("case_b_struct.fl");
    std::fs::write(
        &main_bs,
        "use \"./dep_b.fl\"\nstruct SharedS { x: u8 }\nfn main() {}\n",
    )
    .unwrap();
    let out_bs = Command::new(&flint_bin)
        .current_dir(&root)
        .args(["check", "--no-cache", main_bs.to_str().unwrap()])
        .output()
        .unwrap();
    let comb_bs = format!(
        "{}{}",
        String::from_utf8_lossy(&out_bs.stdout),
        String::from_utf8_lossy(&out_bs.stderr)
    );
    assert!(
        !out_bs.status.success() && comb_bs.contains("duplicate"),
        "cross-use duplicate struct was NOT rejected:\n{comb_bs}"
    );

    // Positive control: mutually exclusive `@cfg(macos)` vs `@cfg(linux)` definitions MUST still pass!
    let cfg_ok = tmp.join("cfg_ok.fl");
    std::fs::write(
        &cfg_ok,
        r#"@cfg(macos)
fn plat() -> u64
  ensures result >= 1
{ 1 } proof { omega }

@cfg(linux)
fn plat() -> u64
  ensures result >= 1
{ 2 } proof { omega }

fn main() with { Fs } { Fs.print_u64(plat()) }
"#,
    )
    .unwrap();
    let out_cfg = Command::new(&flint_bin)
        .current_dir(&root)
        .args(["check", "--no-cache", cfg_ok.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        out_cfg.status.success(),
        "mutually exclusive @cfg(macos)/@cfg(linux) fns falsely rejected:\n{}\n{}",
        String::from_utf8_lossy(&out_cfg.stdout),
        String::from_utf8_lossy(&out_cfg.stderr)
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn mangled_name_collisions_do_not_miscompile_or_break_proofs() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let flint_bin = PathBuf::from(env!("CARGO_BIN_EXE_flint"));
    let tmp = std::env::temp_dir().join(format!(
        "flint_mangle_collisions_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // Every case below used to collide under `__` mangling, miscompiling or
    // silently breaking verified contracts. With injective `$`-mangling,
    // each symbol stays distinct and prints the exact expected output.
    let cases: &[(&str, &str, &str)] = &[
        (
            "1a_verified_method_vs_unverified_fn_F__m",
            r#"struct F { v: u64 }
impl F {
  fn m(self) -> u64
    ensures result == 7
  { 7 } proof { omega }
}
fn F__m(s: F) -> u64 { 99 }
fn claim(n: u64) -> u64
  ensures result == 7
{
  let f = F { v: n }
  f.m()
} proof { omega }
fn main() with { Fs } {
  Fs.print_u64(claim(1))
  Fs.print_u64(F__m(F { v: 1 }))
}
"#,
            "7\n99\n",
        ),
        (
            "1b_verified_fn_F__m_vs_unverified_method",
            r#"struct F { v: u64 }
fn F__m(s: F) -> u64
  ensures result == 7
{ 7 } proof { omega }
impl F {
  fn m(self) -> u64 { 99 }
}
fn claim(n: u64) -> u64
  ensures result == 7
{
  let f = F { v: n }
  F__m(f)
} proof { omega }
fn main() with { Fs } {
  Fs.print_u64(claim(1))
  Fs.print_u64((F { v: 1 }).m())
}
"#,
            "7\n99\n",
        ),
        (
            "1b_assoc_verified_fn_F__make_vs_unverified_assoc",
            r#"struct F { v: u64 }
fn F__make(n: u64) -> u64
  ensures result == 7
{ 7 } proof { omega }
impl F {
  fn make(n: u64) -> u64 { 99 }
}
fn claim(n: u64) -> u64
  ensures result == 7
{ F__make(n) } proof { omega }
fn main() with { Fs } {
  Fs.print_u64(claim(1))
  Fs.print_u64(F::make(1))
}
"#,
            "7\n99\n",
        ),
        (
            "1c_two_methods_A_b__c_vs_A__b_c",
            r#"struct A { v: u64 }
impl A {
  fn b__c(self) -> u64 { 99 }
}
struct A__b { v: u64 }
impl A__b {
  fn c(self) -> u64
    ensures result == 7
  { 7 } proof { omega }
}
fn claim(n: u64) -> u64
  ensures result == 7
{
  let ab = A__b { v: n }
  ab.c()
} proof { omega }
fn main() with { Fs } {
  Fs.print_u64(claim(1))
  Fs.print_u64((A { v: 1 }).b__c())
}
"#,
            "7\n99\n",
        ),
        (
            "generic_unverified_g_T_vs_g__u64",
            r#"fn g<T>(n: T) -> u64 { 99 }
fn g__u64(n: u64) -> u64 { 7 }
fn main() with { Fs } {
  Fs.print_u64(g(1 as u64))
  Fs.print_u64(g__u64(1 as u64))
}
"#,
            "99\n7\n",
        ),
        (
            "generic_verified_g_T_vs_unverified_g__u64",
            r#"fn g<T>(n: T) -> u64
  ensures result == 7
{ 7 } proof { omega }
fn g__u64(n: u64) -> u64 { 99 }
fn claim(n: u64) -> u64
  ensures result == 7
{ g(n) } proof { omega }
fn main() with { Fs } {
  Fs.print_u64(claim(1))
  Fs.print_u64(g__u64(1))
}
"#,
            "7\n99\n",
        ),
        (
            "nested_generic_type_and_fn_no_collision",
            r#"struct Box2<T> { x: T }
fn h<T>(b: Box2<T>) -> u64 { 99 }
fn h__Box2__u64(b: Box2<u64>) -> u64 { 7 }
fn main() with { Fs } {
  Fs.print_u64(h(Box2 { x: 1 as u64 }))
  Fs.print_u64(h__Box2__u64(Box2 { x: 1 as u64 }))
}
"#,
            "99\n7\n",
        ),
    ];

    for (tag, src, expected_stdout) in cases {
        let p = tmp.join(format!("{tag}.fl"));
        let bin = tmp.join(format!("{tag}_bin"));
        std::fs::write(&p, src).unwrap();

        let bld = Command::new(&flint_bin)
            .current_dir(&root)
            .args([
                "build",
                "--no-cache",
                "-o",
                bin.to_str().unwrap(),
                p.to_str().unwrap(),
            ])
            .output()
            .unwrap_or_else(|e| panic!("build {tag}: {e}"));
        assert!(
            bld.status.success(),
            "build failed for `{tag}`:\n{}\n{}",
            String::from_utf8_lossy(&bld.stdout),
            String::from_utf8_lossy(&bld.stderr)
        );

        let run = Command::new(&bin)
            .output()
            .unwrap_or_else(|e| panic!("run {tag}: {e}"));
        assert!(
            run.status.success(),
            "run failed for `{tag}`:\n{}",
            String::from_utf8_lossy(&run.stderr)
        );
        let got = String::from_utf8_lossy(&run.stdout);
        assert_eq!(
            got, *expected_stdout,
            "wrong runtime output for `{tag}` (possible mangling collision!)"
        );
    }

    // Compiler-side check: loop labels between duplicate `g<T>` and `g` still rejected.
    let label_dup = tmp.join("label_dup.fl");
    std::fs::write(
        &label_dup,
        r#"fn la(n: u64) -> u64 {
  let mut i = n
  'o: while i < 5 { i = i + 1 }
  i
}
fn g<T>(n: T) -> u64 { 99 }
fn lb(n: u64) -> u64 {
  let mut i = n
  'p: while i < 5 { i = i + 1 }
  i
}
fn g(n: u64) -> u64
  ensures result == 7
{ 7 } proof { omega }
fn main() with { Fs } { Fs.print_u64(g(1)) }
"#,
    )
    .unwrap();
    let out_ld = Command::new(&flint_bin)
        .current_dir(&root)
        .args(["check", "--no-cache", label_dup.to_str().unwrap()])
        .output()
        .unwrap();
    let comb_ld = format!(
        "{}{}",
        String::from_utf8_lossy(&out_ld.stdout),
        String::from_utf8_lossy(&out_ld.stderr)
    );
    assert!(
        !out_ld.status.success() && comb_ld.contains("duplicate"),
        "loop-label-separated duplicate fn was NOT rejected:\n{comb_ld}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn reserved_builtin_and_internal_fn_names_rejected_while_methods_allowed() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let flint_bin = PathBuf::from(env!("CARGO_BIN_EXE_flint"));
    let tmp = std::env::temp_dir().join(format!("flint_reserved_builtins_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // Exact audit repros: verified user fns named like builtins + `__flint_*`,
    // plus extern fn, spec fn, and generic fn variants.
    let reject_cases: &[(&str, &str)] = &[
        (
            "fn_select",
            "fn select(a: u64, b: u64, c: u64) -> u64 ensures result == 77 { 77 } proof { omega }\nfn claim(n: u64) -> u64 ensures result == 77 { select(n, n, n) } proof { omega }\nfn main() with { Fs } { Fs.print_u64(claim(5)) }\n",
        ),
        (
            "fn_cmp_ord",
            "fn cmp_ord(a: u64, b: u64) -> i32 ensures result == 77 { 77 } proof { omega }\nfn main() with { Fs } { Fs.print_u64(cmp_ord(1, 2) as u64) }\n",
        ),
        (
            "fn_fast_hash_of",
            "fn fast_hash_of(a: u64) -> u64 ensures result == 77 { 77 } proof { omega }\nfn main() with { Fs } { Fs.print_u64(fast_hash_of(5)) }\n",
        ),
        (
            "fn_hash_of",
            "fn hash_of(a: u64) -> u64 ensures result == 77 { 77 } proof { omega }\nfn main() with { Fs } { Fs.print_u64(hash_of(5)) }\n",
        ),
        (
            "fn_sip_hash_of",
            "fn sip_hash_of(a: u64, k0: u64, k1: u64) -> u64 ensures result == 77 { 77 } proof { omega }\nfn main() with { Fs } { Fs.print_u64(sip_hash_of(5, 1, 2)) }\n",
        ),
        (
            "fn_trailing_zeros",
            "fn trailing_zeros(a: u64) -> u64 ensures result == 77 { 77 } proof { omega }\nfn main() with { Fs } { Fs.print_u64(trailing_zeros(8)) }\n",
        ),
        (
            "fn_wrapping_add",
            "fn wrapping_add(a: u64, b: u64) -> u64 ensures result == 77 { 77 } proof { omega }\nfn main() with { Fs } { Fs.print_u64(wrapping_add(1, 2)) }\n",
        ),
        (
            "fn_wrapping_sub",
            "fn wrapping_sub(a: u64, b: u64) -> u64 { 77 }\nfn main() with { Fs } { Fs.print_u64(wrapping_sub(5, 1)) }\n",
        ),
        (
            "fn_wrapping_mul",
            "fn wrapping_mul(a: u64, b: u64) -> u64 { 77 }\nfn main() with { Fs } { Fs.print_u64(wrapping_mul(5, 2)) }\n",
        ),
        (
            "fn_saturating_add",
            "fn saturating_add(a: u64, b: u64) -> u64 { 77 }\nfn main() with { Fs } { Fs.print_u64(saturating_add(1, 2)) }\n",
        ),
        (
            "fn_saturating_sub",
            "fn saturating_sub(a: u64, b: u64) -> u64 { 77 }\nfn main() with { Fs } { Fs.print_u64(saturating_sub(5, 1)) }\n",
        ),
        (
            "fn_min",
            "fn min(a: u64, b: u64) -> u64 ensures result == 77 { 77 } proof { omega }\nfn main() with { Fs } { Fs.print_u64(min(1, 2)) }\n",
        ),
        (
            "fn_max",
            "fn max(a: u64, b: u64) -> u64 ensures result == 77 { 77 } proof { omega }\nfn main() with { Fs } { Fs.print_u64(max(1, 2)) }\n",
        ),
        (
            "fn_f32_to_bits",
            "fn f32_to_bits(x: u64) -> u64 { 77 }\nfn main() with { Fs } { Fs.print_u64(f32_to_bits(1)) }\n",
        ),
        (
            "fn_f64_to_bits",
            "fn f64_to_bits(x: u64) -> u64 { 77 }\nfn main() with { Fs } { Fs.print_u64(f64_to_bits(1)) }\n",
        ),
        (
            "fn_internal_fast_hash",
            "fn __flint_fast_hash_u64(x: u64) -> u64 { 77 }\nfn main() with { Fs } { Fs.print_u64(__flint_fast_hash_u64(1)) }\n",
        ),
        (
            "fn_internal_siphash",
            "fn __flint_siphash13_u64(x: u64, k0: u64, k1: u64) -> u64 { 77 }\nfn main() with { Fs } { Fs.print_u64(__flint_siphash13_u64(1, 2, 3)) }\n",
        ),
        (
            "extern_fn_select",
            "extern \"C\" fn select(a: u64, b: u64, c: u64) -> u64 with { Ffi }\nfn main() {}\n",
        ),
        (
            "spec_fn_min",
            "spec fn min(a: u64, b: u64) -> u64 { a }\nfn main() {}\n",
        ),
        (
            "generic_fn_select",
            "fn select<T>(a: T, b: T, c: T) -> T { a }\nfn main() {}\n",
        ),
    ];

    for (tag, src) in reject_cases {
        let p = tmp.join(format!("{tag}.fl"));
        std::fs::write(&p, src).unwrap();
        let out = Command::new(&flint_bin)
            .current_dir(&root)
            .args(["check", "--no-cache", p.to_str().unwrap()])
            .output()
            .unwrap_or_else(|e| panic!("check {tag}: {e}"));
        let comb = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !out.status.success() && comb.contains("F201") && comb.contains("reserved"),
            "reserved builtin/internal fn `{tag}` was NOT rejected with F201:\n{comb}"
        );
    }

    // Imported file defining a builtin-named fn must also be rejected!
    let dep = tmp.join("dep_builtin.fl");
    std::fs::write(&dep, "pub fn select(a: u64, b: u64, c: u64) -> u64 { 77 }\n").unwrap();
    let imp_main = tmp.join("imp_builtin.fl");
    std::fs::write(
        &imp_main,
        "use \"./dep_builtin.fl\"\nfn main() with { Fs } { Fs.print_u64(select(1, 2, 3)) }\n",
    )
    .unwrap();
    let out_imp = Command::new(&flint_bin)
        .current_dir(&root)
        .args(["check", "--no-cache", imp_main.to_str().unwrap()])
        .output()
        .unwrap();
    let comb_imp = format!(
        "{}{}",
        String::from_utf8_lossy(&out_imp.stdout),
        String::from_utf8_lossy(&out_imp.stderr)
    );
    assert!(
        !out_imp.status.success() && comb_imp.contains("F201") && comb_imp.contains("reserved"),
        "imported builtin-named fn was NOT rejected:\n{comb_imp}"
    );

    // Positive control: methods inside `impl` blocks may freely use builtin names like
    // `select`, `min`, `max`, `spawn`, `eq`.
    let ok_methods = tmp.join("ok_methods.fl");
    let ok_bin = tmp.join("ok_methods_bin");
    std::fs::write(
        &ok_methods,
        r#"struct Boxed { v: u64 }
impl Boxed {
  fn select(self, x: u64) -> u64 { self.v + x }
  fn min(self, x: u64) -> u64 { if self.v < x { self.v } else { x } }
  fn spawn(self) -> u64 { self.v * 2 }
}
fn main() with { Fs } {
  let b = Boxed { v: 10 }
  Fs.print_u64(b.select(5) + b.min(3) + b.spawn())
}
"#,
    )
    .unwrap();
    let bld_ok = Command::new(&flint_bin)
        .current_dir(&root)
        .args([
            "build",
            "--no-cache",
            "-o",
            ok_bin.to_str().unwrap(),
            ok_methods.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        bld_ok.status.success(),
        "methods with builtin names failed to build:\n{}\n{}",
        String::from_utf8_lossy(&bld_ok.stdout),
        String::from_utf8_lossy(&bld_ok.stderr)
    );
    let run_ok = Command::new(&ok_bin).output().unwrap();
    assert_eq!(String::from_utf8_lossy(&run_ok.stdout), "38\n");

    let _ = std::fs::remove_dir_all(&tmp);
}
