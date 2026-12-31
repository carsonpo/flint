#![forbid(unsafe_code)]
//! Adversarial soundness audit regressions + permanent differential soundness fuzzer.
//! Covers:
//!   1. All `tests/fv_gaps/soundness_regressions/` (`ft_*`, `fn_*`, `run_*`, `fnv*`)
//!   2. All `tests/fv_gaps/atk4_repro/` (nested/tail narrow-int overflow + `inout`/view aliasing)
//!   3. Extended view-aliasing rejections (struct-field views, call-through views, reversed args,
//!      `inout self` methods) + positive controls (disjoint struct fields like `deflate.fl`,
//!      slice-derived view return like `fs.fl::path_extension`).
//!   4. Forged trace attacks (`forge.sh`: mutated theorem/fn/body, forged `goal: T`).
//!   5. Differential soundness fuzzer: generates verified functions across narrow widths,
//!      nested blocks, `if`/`else if`, tails, shadowing, loops, `inout`, and calls; compiles
//!      and executes EVERY accepted function on boundary inputs and fails if ANY `ensures` breaks.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static TMP_ID: AtomicUsize = AtomicUsize::new(0);

fn root() -> PathBuf {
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

fn check_proof_bin() -> PathBuf {
    let mut p = flint_bin();
    p.set_file_name("flint-check-proof");
    assert!(p.exists(), "missing flint-check-proof at {}", p.display());
    p
}

fn tmp_dir(tag: &str) -> PathBuf {
    let id = TMP_ID.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("flint_audit_{tag}_{}_{id}", std::process::id()));
    let _ = std::fs::create_dir_all(&d);
    d
}

fn check_src(src: &str, tag: &str) -> (bool, String) {
    let d = tmp_dir(tag);
    let p = d.join("case.fl");
    std::fs::write(&p, src).unwrap();
    let out = Command::new(flint_bin())
        .current_dir(root())
        .args(["check", "--no-cache", p.to_str().unwrap()])
        .output()
        .unwrap();
    let msg = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let _ = std::fs::remove_dir_all(&d);
    (out.status.success(), msg)
}

#[test]
fn all_soundness_regression_fixtures_rejected() {
    let dir = root().join("tests/fv_gaps/soundness_regressions");
    for name in [
        "ft_f64.fl",
        "ft_sf32.fl",
        "ft_u128.fl",
        "ft_i8.fl",
        "ft_negmod.fl",
        "ft_dup.fl",
        "ft_and.fl",
        "ft_or.fl",
        "fn_negmod.fl",
        "fn_negdiv.fl",
        "fn_and.fl",
        "fn_or.fl",
        "run_f32.fl",
        "run_f32i.fl",
        "run_i64.fl",
    ] {
        let p = dir.join(name);
        let out = Command::new(flint_bin())
            .current_dir(root())
            .args(["check", "--no-cache", p.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(
            !out.status.success(),
            "UNSOUND: `{name}` unexpectedly passed `flint check --no-cache`!"
        );
    }

    // Explicit `x % 4 == 1` with `x == -7` regression
    let (ok, _) = check_src(
        "theorem neg_mod4(x: i64) requires x == 0 - 7 ensures x % 4 == 1 { omega }\n",
        "neg_mod4",
    );
    assert!(!ok, "UNSOUND: negative numerator mod 4 must be rejected");
}

#[test]
fn fnv_source_binding_and_forge_attacks() {
    let dir = root().join("tests/fv_gaps/soundness_regressions");
    let fnv_fl = dir.join("fnv.fl");
    let fnv_bad = dir.join("fnv_bad.fl");
    let fnv2_json = dir.join("fnv2.json");

    // Re-emit honest trace from fnv.fl
    let d = tmp_dir("fnv_forge");
    let honest_trace = d.join("honest.json");
    let exp = Command::new(flint_bin())
        .current_dir(root())
        .args([
            "explain",
            "--proof",
            "--emit-proof-trace",
            honest_trace.to_str().unwrap(),
            fnv_fl.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(exp.status.success());

    // 1. Honest trace vs fnv.fl passes strict --source
    let ok = Command::new(check_proof_bin())
        .args(["--source", fnv_fl.to_str().unwrap(), honest_trace.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        ok.status.success(),
        "honest fnv trace failed:\n{}{}",
        String::from_utf8_lossy(&ok.stdout),
        String::from_utf8_lossy(&ok.stderr)
    );
    assert!(String::from_utf8_lossy(&ok.stdout).starts_with("OK (source-bound): verified "));

    // 2. Dropped VCs (fnv2.json) rejected
    let drop_vc = Command::new(check_proof_bin())
        .args(["--source", fnv_fl.to_str().unwrap(), fnv2_json.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!drop_vc.status.success(), "dropped VCs (fnv2.json) must be rejected");

    // 3. Mutated contract (fnv_bad.fl) rejected against honest trace
    let bad_src = Command::new(check_proof_bin())
        .args(["--source", fnv_bad.to_str().unwrap(), honest_trace.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!bad_src.status.success(), "mutated fn contract (fnv_bad.fl) must be rejected");

    // 4. Forged goal `{"k":"T"}` / proof `{"k":"true"}` rejected even with matching source_sha256
    let raw = std::fs::read_to_string(&honest_trace).unwrap();
    let sha_line = raw
        .lines()
        .find(|l| l.contains("source_sha256"))
        .unwrap_or("")
        .to_string();
    let forged = d.join("forged.json");
    std::fs::write(
        &forged,
        format!(
            "{{\n  \"format\": \"flint-proof-trace-v1\",\n  \"source\": \"fnv.fl\",\n{sha_line}\n  \"vcs\": [{{\"kind\":\"fn\",\"item\":\"s\",\"obligation\":\"entry_and_postcondition\",\"arr_bounds\":{{}},\"hyps\":[],\"goal\":{{\"k\":\"T\"}},\"proof\":{{\"k\":\"true\"}}}}]\n}}"
        ),
    )
    .unwrap();
    let bad_forge = Command::new(check_proof_bin())
        .args(["--source", fnv_fl.to_str().unwrap(), forged.to_str().unwrap()])
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&d);
    assert!(!bad_forge.status.success(), "forged true goal must be rejected");
}

#[test]
fn all_atk4_repro_fixtures_and_extended_aliasing_rejected() {
    let dir = root().join("tests/fv_gaps/atk4_repro");
    for (name, expected_code) in [
        ("tail_u8.fl", "F401"),
        ("tail_u32.fl", "F401"),
        ("n_block.fl", "F401"),
        ("n_elseif.fl", "F401"),
        ("n_sub.fl", "F401"),
        ("notail_u8.fl", "F401"),
        ("al_ii.fl", "F220"),
        ("al_is.fl", "F220"),
        ("al_sl.fl", "F220"),
    ] {
        let p = dir.join(name);
        let out = Command::new(flint_bin())
            .current_dir(root())
            .args(["check", "--no-cache", p.to_str().unwrap()])
            .output()
            .unwrap();
        let msg = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !out.status.success() && msg.contains(expected_code),
            "UNSOUND: `{name}` expected `{expected_code}` failure, got ok={}:\n{msg}",
            out.status.success()
        );
    }

    // Extended view aliasing: struct-field view, call-through view, reversed arg order, inout param
    for (tag, src) in [
        (
            "alias_struct_field",
            r#"
struct Wrap { s: Slice<u64> }
fn f(inout a: Buf<u64>, w: Wrap) -> u64 { if a.len == 0 || w.s.len == 0 { return 0 }; a[0] = 7; w.s[0] }
fn main() with { Alloc } {
  let mut a = BufU64::new(); a.push(1)
  let w = Wrap { s: a.as_slice() }
  let _ = f(inout a, w)
  a.free()
}
"#,
        ),
        (
            "alias_call_through",
            r#"
fn id_slice(s: Slice<u64>) -> Slice<u64> { s }
fn f(inout a: Buf<u64>, b: Slice<u64>) -> u64 { if a.len == 0 || b.len == 0 { return 0 }; a[0] = 7; b[0] }
fn main() with { Alloc } {
  let mut a = BufU64::new(); a.push(1)
  let _ = f(inout a, id_slice(a.as_slice()))
  a.free()
}
"#,
        ),
        (
            "alias_reversed_order",
            r#"
fn f(b: Slice<u64>, inout a: Buf<u64>) -> u64 { if a.len == 0 || b.len == 0 { return 0 }; a[0] = 7; b[0] }
fn main() with { Alloc } {
  let mut a = BufU64::new(); a.push(1)
  let s = a.as_slice()
  let _ = f(s, inout a)
  a.free()
}
"#,
        ),
        (
            "alias_inout_param_view",
            r#"
fn f(inout a: Buf<u64>, b: Slice<u64>) -> u64 { if a.len == 0 || b.len == 0 { return 0 }; a[0] = 7; b[0] }
fn caller(inout a: Buf<u64>) -> u64 {
  let s = a.as_slice()
  f(inout a, s)
}
"#,
        ),
    ] {
        let (ok, msg) = check_src(src, tag);
        assert!(
            !ok && msg.contains("F220"),
            "UNSOUND: `{tag}` expected F220 aliasing error, got ok={ok}:\n{msg}"
        );
    }

    // Positive controls: disjoint struct fields (deflate.fl pattern) and param-derived slice return (fs.fl pattern)
    let (ok_disjoint, msg_d) = check_src(
        r#"
linear struct Pair { a: Buf<u64>, b: Buf<u64> }
fn copy0(src: Slice<u64>, inout dst: Buf<u64>) {
  if src.len > 0 && dst.len > 0 { dst[0] = src[0] }
}
fn use_pair(inout p: Pair) {
  copy0(p.a.as_slice(), inout p.b)
}
"#,
        "disjoint_struct_fields_ok",
    );
    assert!(ok_disjoint, "disjoint struct fields must compile:\n{msg_d}");

    let (ok_ret_view, msg_v) = check_src(
        r#"
fn tail_part(p: Slice<u8>) -> Slice<u8> {
  let sub = p[0..p.len]
  if sub.len > 1 { return sub[1..sub.len] }
  sub
}
"#,
        "param_slice_return_ok",
    );
    assert!(ok_ret_view, "returning subslice of param-derived slice must compile:\n{msg_v}");
}

#[test]
fn differential_soundness_fuzzer_nested_widths_inout_and_calls() {
    // Differential oracle: generate a matrix of verified functions across narrow widths
    // (u8, u16, u32, i8, i16, i32), nested blocks, if/else-if/tail exprs, shadowing,
    // loops, inout params, and helper calls. For EVERY case accepted by `flint check --no-cache`:
    //   1. `flint-check-proof --source` must ALSO accept the emitted trace.
    //   2. Compiling & executing on boundary inputs must NEVER violate `ensures`!
    struct Case {
        name: &'static str,
        fn_def: &'static str,
        test_harness: &'static str,
        must_reject: bool,
    }

    let cases: &[Case] = &[
        // --- Narrow-width overflow traps in tail / nested / else-if / loop / shadowed positions ---
        Case {
            name: "u8_tail_add_wrap",
            fn_def: "fn f(x: u8) -> u64 ensures result >= (x as u64) { if x > 10 { let y: u8 = x + 1; y as u64 } else { x as u64 } } proof { omega }",
            test_harness: "if f(255) < 255 { return 1 }",
            must_reject: true,
        },
        Case {
            name: "u8_nested_block_mul_wrap",
            fn_def: "fn f(x: u8) -> u64 ensures result >= (x as u64) { let r: u64 = { let y: u8 = x * 2; y as u64 }; r } proof { omega }",
            test_harness: "if f(200) < 200 { return 1 }",
            must_reject: true,
        },
        Case {
            name: "u16_elseif_sub_underflow",
            fn_def: "fn f(x: u16) -> u64 ensures result <= 65535 { if x == 0 { 0 } else if x == 1 { let y: u16 = x - 2; y as u64 } else { x as u64 } } proof { omega }",
            test_harness: "if f(1) > 65535 { return 1 }",
            must_reject: true,
        },
        Case {
            name: "u32_tail_add_wrap",
            fn_def: "fn f(x: u32) -> u64 requires x >= 1 ensures result > (x as u64) { if x >= 1 { let y: u32 = x + 1; y as u64 } else { 0 } } proof { omega }",
            test_harness: "if f(4294967295) <= 4294967295 { return 1 }",
            must_reject: true,
        },
        Case {
            name: "i8_neg_min_overflow",
            fn_def: "fn f(x: i8) -> i64 requires x < 0 ensures result > 0 { let y: i8 = 0 - x; y as i64 } proof { omega }",
            test_harness: "if f(0 - 128) <= 0 { return 1 }",
            must_reject: true,
        },
        Case {
            name: "i16_nested_add_overflow",
            fn_def: "fn f(x: i16) -> i64 requires x >= 0 ensures result >= (x as i64) { if x >= 0 { let y: i16 = x + 1; y as i64 } else { 0 } } proof { omega }",
            test_harness: "if f(32767) < 32767 { return 1 }",
            must_reject: true,
        },
        Case {
            name: "shadow_param_in_tail",
            fn_def: "fn f(x: u8) -> u8 ensures result == x { if x < 10 { let x: u8 = 42; x } else { x } } proof { omega }",
            test_harness: "if f(3) != 3 { return 1 }",
            must_reject: true,
        },
        // --- Sound guarded narrow-width + nested + inout + call cases (must pass & hold at runtime!) ---
        Case {
            name: "u8_guarded_tail_ok",
            fn_def: "fn f(x: u8) -> u64 ensures result >= (x as u64) && result <= 255 { if x < 255 { let y: u8 = x + 1; y as u64 } else { x as u64 } } proof { omega }",
            test_harness: "let r0 = f(0); let r1 = f(254); let r2 = f(255); if r0 != 1 || r1 != 255 || r2 != 255 { return 1 }",
            must_reject: false,
        },
        Case {
            name: "u16_elseif_guarded_ok",
            fn_def: "fn f(x: u16) -> u64 ensures result <= (x as u64) { if x == 0 { 0 } else if x == 1 { let y: u16 = x - 1; y as u64 } else { let y: u16 = x - 2; y as u64 } } proof { omega }",
            test_harness: "if f(0) != 0 || f(1) != 0 || f(65535) != 65533 { return 1 }",
            must_reject: false,
        },
        Case {
            name: "u32_loop_acc_ok",
            fn_def: r#"
fn f(n: u32) -> u32
  requires n <= 100
  ensures result == n
{
  let mut i: u32 = 0
  while i < n
    invariant i <= n
    decreases n - i
  {
    i = i + 1
  }
  i
} proof { omega }
"#,
            test_harness: "if f(0) != 0 || f(1) != 1 || f(100) != 100 { return 1 }",
            must_reject: false,
        },
        Case {
            name: "inout_scalar_helper_call_ok",
            fn_def: r#"
fn bump(inout x: u16)
  requires x < 65535
  ensures x == old(x) + 1
{ x = x + 1 } proof { omega }

fn f(a: u16) -> u16
  requires a < 65534
  ensures result == a + 2
{
  let mut v: u16 = a
  bump(inout v)
  bump(inout v)
  v
} proof { omega }
"#,
            test_harness: "if f(0) != 2 || f(65533) != 65535 { return 1 }",
            must_reject: false,
        },
        Case {
            name: "pure_helper_nested_call_ok",
            fn_def: r#"
fn inc8(x: u8) -> u8
  requires x < 255
  ensures result == x + 1
{ x + 1 } proof { omega }

fn f(a: u8) -> u8
  requires a < 254
  ensures result == a + 2
{ inc8(inc8(a)) } proof { omega }
"#,
            test_harness: "if f(0) != 2 || f(253) != 255 { return 1 }",
            must_reject: false,
        },
    ];

    let d = tmp_dir("diff_fuzzer");
    for c in cases {
        let src = format!(
            "{}\nfn run_oracle() -> u64 {{\n  {}\n  0\n}}\nfn main() with {{ Fs }} {{ Fs.print_u64(run_oracle()) }}\n",
            c.fn_def, c.test_harness
        );
        let fl = d.join(format!("{}.fl", c.name));
        std::fs::write(&fl, &src).unwrap();

        let chk = Command::new(flint_bin())
            .current_dir(root())
            .args(["check", "--no-cache", fl.to_str().unwrap()])
            .output()
            .unwrap();
        let accepted = chk.status.success();
        if c.must_reject {
            assert!(
                !accepted,
                "DIFF FUZZER SOUNDNESS FAILURE: `{}` was expected to be REJECTED but passed `flint check --no-cache`!",
                c.name
            );
            continue;
        }
        assert!(
            accepted,
            "DIFF FUZZER: valid case `{}` failed `flint check --no-cache`:\n{}{}",
            c.name,
            String::from_utf8_lossy(&chk.stdout),
            String::from_utf8_lossy(&chk.stderr)
        );

        // Verify strict --source trace checking
        let tr = d.join(format!("{}.json", c.name));
        let exp = Command::new(flint_bin())
            .current_dir(root())
            .args(["explain", "--proof", "--emit-proof-trace", tr.to_str().unwrap(), fl.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(exp.status.success(), "explain failed for `{}`", c.name);
        let cp = Command::new(check_proof_bin())
            .args(["--source", fl.to_str().unwrap(), tr.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(
            cp.status.success(),
            "flint-check-proof --source rejected `{}`:\n{}{}",
            c.name,
            String::from_utf8_lossy(&cp.stdout),
            String::from_utf8_lossy(&cp.stderr)
        );

        // Compile & execute on boundary inputs: oracle must print `0`!
        let bin = d.join(format!("{}_bin", c.name));
        let bld = Command::new(flint_bin())
            .current_dir(root())
            .args(["build", "--no-cache", fl.to_str().unwrap(), "-o", bin.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(bld.status.success(), "build failed for `{}`", c.name);
        let run = Command::new(&bin).output().unwrap();
        assert!(run.status.success(), "run crashed for `{}`", c.name);
        assert_eq!(
            String::from_utf8_lossy(&run.stdout).trim(),
            "0",
            "DIFF FUZZER RUNTIME VIOLATION: `{}` violated its proven `ensures` on boundary inputs!",
            c.name
        );
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn generative_differential_width_shape_fuzzer() {
    // Systematic generative matrix over (width, shape, op, guarded) — verifies that
    // EVERY program accepted by `flint check --no-cache` + `flint-check-proof --source`
    // holds its `ensures` at runtime across all boundary values of that width.
    let widths: &[(&str, &str, i64, i64, bool)] = &[
        ("u8", "u64", 0, 255, false),
        ("u16", "u64", 0, 65535, false),
        ("u32", "u64", 0, 4_294_967_295, false),
        ("i8", "i64", -128, 127, true),
        ("i16", "i64", -32768, 32767, true),
    ];
    let shapes: &[&str] = &["tail_if", "nested_block", "else_if", "shadow_inner"];
    let d = tmp_dir("gen_diff");
    let mut accepted_count = 0usize;
    let mut rejected_count = 0usize;

    for &(w, wide, lo, hi, signed) in widths {
        let lit = |v: i64| if v < 0 { format!("(0 - {})", -v) } else { v.to_string() };
        let hi_s = lit(hi);
        let lo_s = lit(lo);
        for &shape in shapes {
            for &guarded in &[false, true] {
                let req = if guarded {
                    format!("requires x < {hi_s}")
                } else {
                    String::new()
                };
                let body = match shape {
                    "tail_if" => format!("if x >= {lo_s} {{ let y: {w} = x + 1; y as {wide} }} else {{ 0 }}"),
                    "nested_block" => format!("{{ let y: {w} = x + 1; y as {wide} }}"),
                    "else_if" => format!("if x == {lo_s} {{ let y: {w} = x + 1; y as {wide} }} else if x > {lo_s} {{ let y: {w} = x + 1; y as {wide} }} else {{ 0 }}"),
                    _ => format!("if x >= {lo_s} {{ let x: {w} = x + 1; x as {wide} }} else {{ 0 }}"),
                };
                let ens = format!("ensures result == (x as {wide}) + 1");
                let mut bounds_vals: Vec<i64> = vec![lo, lo + 1, hi - 1, hi];
                if signed {
                    bounds_vals.extend([-1, 0, 1]);
                }
                let mut checks = String::new();
                for v in bounds_vals {
                    if guarded && v >= hi {
                        continue;
                    }
                    let vs = lit(v);
                    let exp = lit(v + 1);
                    checks.push_str(&format!("  if f({vs}) != {exp} {{ return 1 }}\n"));
                }
                let src = format!(
                    "fn f(x: {w}) -> {wide}\n  {req}\n  {ens}\n{{ {body} }} proof {{ omega }}\n\
                     fn oracle() -> u64 {{\n{checks}  0\n}}\n\
                     fn main() with {{ Fs }} {{ Fs.print_u64(oracle()) }}\n"
                );
                let fl = d.join(format!("g_{w}_{shape}_{guarded}.fl"));
                std::fs::write(&fl, &src).unwrap();
                let chk = Command::new(flint_bin())
                    .current_dir(root())
                    .args(["check", "--no-cache", fl.to_str().unwrap()])
                    .output()
                    .unwrap();
                if !chk.status.success() {
                    rejected_count += 1;
                    continue;
                }
                accepted_count += 1;
                assert!(
                    guarded,
                    "UNSOUND: unguarded overflow case ({w}, {shape}) was accepted!"
                );
                // Independently check trace with --source AND execute compiled binary on all boundary values!
                let tr = d.join(format!("g_{w}_{shape}_{guarded}.json"));
                let exp = Command::new(flint_bin())
                    .current_dir(root())
                    .args(["explain", "--proof", "--emit-proof-trace", tr.to_str().unwrap(), fl.to_str().unwrap()])
                    .output()
                    .unwrap();
                assert!(exp.status.success());
                let cp = Command::new(check_proof_bin())
                    .args(["--source", fl.to_str().unwrap(), tr.to_str().unwrap()])
                    .output()
                    .unwrap();
                assert!(
                    cp.status.success(),
                    "checker rejected valid generated case ({w}, {shape}):\n{}{}",
                    String::from_utf8_lossy(&cp.stdout),
                    String::from_utf8_lossy(&cp.stderr)
                );
                let bin = d.join(format!("g_{w}_{shape}_{guarded}_bin"));
                let bld = Command::new(flint_bin())
                    .current_dir(root())
                    .args(["build", "--no-cache", fl.to_str().unwrap(), "-o", bin.to_str().unwrap()])
                    .output()
                    .unwrap();
                assert!(bld.status.success());
                let run = Command::new(&bin).output().unwrap();
                assert!(run.status.success());
                assert_eq!(
                    String::from_utf8_lossy(&run.stdout).trim(),
                    "0",
                    "RUNTIME VIOLATION on ({w}, {shape})!"
                );
            }
        }
    }
    let _ = std::fs::remove_dir_all(&d);
    assert!(accepted_count >= 15 && rejected_count >= 15, "expected balanced fuzz sweep (acc={accepted_count}, rej={rejected_count})");
}

#[test]
fn mutable_string_slice_reassignment_works_arm64_wasm32_x86_64() {
    let d = tmp_dir("mut_slice_assign");
    let fl = d.join("mut_str.fl");
    let bin = d.join("mut_str_bin");
    let wasm = d.join("mut_str.wasm");
    let elf = d.join("mut_str_x86");
    std::fs::write(
        &fl,
        r#"
fn pick(flag: u64) -> usize {
  let mut x = ""
  if flag == 1 {
    x = "abc"
  } else if flag == 2 {
    x = "hello world"
  }
  let mut s: Slice<u8> = x
  if flag == 2 && s.len >= 5 {
    s = s[0..5]
  }
  s.len
}

fn main() with { Fs } {
  Fs.print_u64(pick(0) * 100 + pick(1) * 10 + pick(2))
}
"#,
    )
    .unwrap();

    let bld = Command::new(flint_bin())
        .current_dir(root())
        .args(["build", "--no-cache", fl.to_str().unwrap(), "-o", bin.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        bld.status.success(),
        "arm64 build failed:\n{}{}",
        String::from_utf8_lossy(&bld.stdout),
        String::from_utf8_lossy(&bld.stderr)
    );
    let run = Command::new(&bin).output().unwrap();
    assert!(run.status.success());
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "35");

    let bw = Command::new(flint_bin())
        .current_dir(root())
        .args(["build", "--no-cache", "--target", "wasm32", fl.to_str().unwrap(), "-o", wasm.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(bw.status.success(), "wasm32 build failed");

    let bx = Command::new(flint_bin())
        .current_dir(root())
        .args(["build", "--no-cache", "--target", "x86_64-linux", fl.to_str().unwrap(), "-o", elf.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(bx.status.success(), "x86-64 build failed");

    let _ = std::fs::remove_dir_all(&d);
}
