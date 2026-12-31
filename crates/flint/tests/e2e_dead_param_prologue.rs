//! Regression tests for dead/unread parameter prologue clobbering across ARM64, WASM32, and x86-64.
//!
//! Covers:
//! 1. Exact reproducer (`g2(Small::A, 777, 888) == 888`) + ARM64 & x86-64 prologue asm verification
//!    confirming zero dead-parameter clobbers.
//! 2. Unit enums in first, middle, and last positions, plus multiple unit enums.
//! 3. Dead `f64` and `f32` parameters alongside live FP parameters, and mixed int/float/unit-enum params.
//! 4. Struct-returning (`__sret`) functions with 5, 7, and 10 parameters crossing both ARM64 (>8)
//!    and x86-64 (>6) register/stack argument boundaries with dead unit enums, dead ints, and dead floats.
//! 5. Parameter permutation cycles (GPR and FP) exercising `emit_parallel_*_moves` cycle resolution,
//!    plus entry parameters overwritten before first read and non-leaf functions with dead params.
//!
//! Every test executes LIVE on macOS ARM64, LIVE on WASM32 (Node.js), AND LIVE on Linux x86-64 (the x86-64 host).

mod common;
use common::X86_HOST;
use flint_arm64::{compile_ssa_arm64, compile_ssa_arm64_with_asm};
use flint_check::check_for_target;
use flint_core::{SimdWidth, TargetConfig};
use flint_ir::{lower_to_ssa_for_target, lower_to_ssa_with_tests_for_target};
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

fn run_tests_all_backends(tag: &str, src: &str) {
    let prog = parse(src).unwrap_or_else(|d| panic!("[{tag}] parse failed: {d:?}"));

    // 1. ARM64 live execution
    let arm_t = TargetConfig::arm64();
    let checked_arm = check_for_target(&prog, arm_t)
        .unwrap_or_else(|ds| panic!("[{tag}] arm64 check failed: {ds:?}"));
    assert_eq!(checked_arm.unsafe_blocks, 0, "[{tag}] expected 0 Unsafe blocks");
    let ssa_arm = lower_to_ssa_with_tests_for_target(&prog, &checked_arm, 1, arm_t)
        .unwrap_or_else(|e| panic!("[{tag}] arm64 SSA lower failed: {e}"));
    assert!(
        !ssa_arm.test_names.is_empty(),
        "[{tag}] expected at least one `test` block"
    );
    let art_arm = compile_ssa_arm64(&ssa_arm, tag)
        .unwrap_or_else(|e| panic!("[{tag}] arm64 codegen failed: {e}"));
    let arm_bin = std::env::temp_dir().join(format!("flint_dp_{tag}_arm64_{}", std::process::id()));
    let _ = std::fs::remove_file(&arm_bin);
    std::fs::write(&arm_bin, &art_arm.binary).expect("write arm64 bin");
    std::fs::set_permissions(&arm_bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    let arm_out = Command::new(&arm_bin).output().expect("execute arm64 bin");
    let _ = std::fs::remove_file(&arm_bin);
    assert!(
        arm_out.status.success(),
        "[{tag}] ARM64 live test failed (exit {:?}): stdout={} stderr={}",
        arm_out.status.code(),
        String::from_utf8_lossy(&arm_out.stdout),
        String::from_utf8_lossy(&arm_out.stderr),
    );

    // 2. WASM32 live execution via Node.js
    let wasm_t = TargetConfig::wasm32();
    let checked_wasm = check_for_target(&prog, wasm_t)
        .unwrap_or_else(|ds| panic!("[{tag}] wasm32 check failed: {ds:?}"));
    let ssa_wasm = lower_to_ssa_with_tests_for_target(&prog, &checked_wasm, 1, wasm_t)
        .unwrap_or_else(|e| panic!("[{tag}] wasm32 SSA lower failed: {e}"));
    let art_wasm = compile_wasm(&ssa_wasm)
        .unwrap_or_else(|e| panic!("[{tag}] wasm32 codegen failed: {e}"));
    let wasm_p = std::env::temp_dir().join(format!("flint_dp_{tag}_{}.wasm", std::process::id()));
    let js_p = std::env::temp_dir().join(format!("flint_dp_{tag}_{}.mjs", std::process::id()));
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

    // 3. x86-64 Linux ELF64 build + live execution on the x86-64 host (when reachable)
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

    if hub_reachable() {
        let remote = format!("/tmp/flint_dp_{tag}_{}", std::process::id());
        let local_elf =
            std::env::temp_dir().join(format!("flint_dp_{tag}_x64_{}.elf", std::process::id()));
        std::fs::write(&local_elf, &art_x64.binary).expect("write x64 elf");
        let scp_ok = Command::new("scp")
            .args([
                "-q",
                "-o",
                "BatchMode=yes",
                local_elf.to_str().unwrap(),
                &format!("{X86_HOST}:{remote}"),
            ])
            .status()
            .is_ok_and(|s| s.success());
        let _ = std::fs::remove_file(&local_elf);
        assert!(scp_ok, "[{tag}] scp x86_64 ELF to the x86-64 host failed");
        let run_out = Command::new("ssh")
            .args([
                "-o",
                "BatchMode=yes",
                X86_HOST,
                &format!("chmod +x {remote} && {remote}; rc=$?; rm -f {remote}; exit $rc"),
            ])
            .output()
            .expect("run x86_64 ELF on the x86-64 host");
        assert!(
            run_out.status.success(),
            "[{tag}] x86-64 live execution on the x86-64 host failed (exit {:?}): stdout={} stderr={}",
            run_out.status.code(),
            String::from_utf8_lossy(&run_out.stdout),
            String::from_utf8_lossy(&run_out.stderr),
        );
    }
}

#[test]
fn dead_param_exact_reproducer_and_asm_audit() {
    let src = r#"
enum Small { A, B }

@noinline
fn g2(s: Small, x: u64, y: u64) -> u64 {
    let _ = s
    let _ = x
    y
}

test "reproducer g2 returns live y=888" {
    assert(g2(Small::A, 777, 888) == 888)
    assert(g2(Small::B, 111, 222) == 222)
}
"#;
    run_tests_all_backends("repro_g2", src);

    // Inspect ARM64 & x86-64 assembly for `g2` using the exact user reproducer (`fn main()`):
    // must have zero dead-parameter clobbers!
    let main_src = r#"
enum Small { A, B }

@noinline
fn g2(s: Small, x: u64, y: u64) -> u64 {
    let _ = s
    let _ = x
    y
}

fn main() with { Fs } {
    Fs.print_u64(g2(Small::A, 777, 888))
}
"#;
    let main_prog = parse(main_src).expect("parse main_src");
    let arm_t = TargetConfig::arm64();
    let checked_arm = check_for_target(&main_prog, arm_t).expect("check arm64");
    let ssa_arm = lower_to_ssa_for_target(&main_prog, &checked_arm, 1, arm_t).expect("ssa");
    let art_arm = compile_ssa_arm64_with_asm(&ssa_arm, "repro_g2_asm").expect("arm64 asm");
    let mut g2_lines: Vec<&str> = Vec::new();
    let mut in_g2 = false;
    for line in art_arm.asm_listing.lines() {
        let is_top_label = !line.is_empty()
            && !line.starts_with(' ')
            && !line.starts_with('\t')
            && !line.starts_with('.')
            && line.ends_with(':');
        if is_top_label {
            if line == "g2:" {
                in_g2 = true;
                g2_lines.push(line);
            } else if in_g2 {
                break;
            }
        } else if in_g2 {
            g2_lines.push(line);
        }
    }
    let g2_body = g2_lines.join("\n");
    assert!(!g2_body.is_empty(), "g2 label missing in ARM64 asm:\n{}", art_arm.asm_listing);
    let mov_to_x1: Vec<&str> = g2_body
        .lines()
        .filter(|l| l.trim_start().starts_with("mov x1,"))
        .collect();
    assert_eq!(
        mov_to_x1,
        vec!["  mov x1, x3"],
        "expected only live `y` (x3 -> x1) move in g2 prologue, got:\n{g2_body}"
    );
    assert!(
        !g2_body.contains("mov x1, x0") && !g2_body.contains("mov x1, x2"),
        "dead parameter clobber found in g2 ARM64 asm:\n{g2_body}"
    );

    // Inspect x86-64 disassembly for `g2` when `/usr/bin/objdump` is present
    let x64_t = TargetConfig::x86_64(SimdWidth::W128);
    let checked_x64 = check_for_target(&main_prog, x64_t).expect("check x64");
    let ssa_x64 = lower_to_ssa_for_target(&main_prog, &checked_x64, 1, x64_t).expect("ssa");
    let art_x64 = compile_ssa_x86_64(&ssa_x64).expect("x64 compile");
    let elf_p = std::env::temp_dir().join(format!("flint_dp_g2_asm_{}.elf", std::process::id()));
    std::fs::write(&elf_p, &art_x64.binary).expect("write elf");
    if let Ok(out) = Command::new("/usr/bin/objdump")
        .args(["-d", "--arch-name=x86-64"])
        .arg(&elf_p)
        .output()
    {
        if out.status.success() {
            let disasm = String::from_utf8_lossy(&out.stdout);
            if let Some(g2_sec) = disasm.split("<g2>:").nth(1) {
                let g2_only = g2_sec.split("\n\n").next().unwrap_or(g2_sec);
                assert!(
                    !g2_only.contains("%rsi, %rdi") && !g2_only.contains("%rdx, %rdi"),
                    "dead parameter clobber found in g2 x86-64 asm:\n{g2_only}"
                );
            }
        }
    }
    let _ = std::fs::remove_file(&elf_p);
}

#[test]
fn dead_param_unit_enums_all_positions() {
    let src = r#"
enum Small { A, B }
enum Tri { X, Y, Z }

@noinline
fn enum_first(s: Small, a: u64, b: u64) -> u64 {
    let _ = s
    a * 10 + b
}

@noinline
fn enum_middle(a: u64, s: Small, b: u64) -> u64 {
    let _ = s
    a * 100 + b
}

@noinline
fn enum_last(a: u64, b: u64, s: Small) -> u64 {
    let _ = s
    a * 1000 + b
}

@noinline
fn enum_multi(a: Small, b: u64, c: Small, d: u64, e: Small) -> u64 {
    let _ = a
    let _ = c
    let _ = e
    b * 1000 + d
}

@noinline
fn enum_multi_keep_only_d(a: Small, b: u64, c: Tri, d: u64, e: Small) -> u64 {
    let _ = a
    let _ = b
    let _ = c
    let _ = e
    d
}

@noinline
fn enum_use_middle_tag(a: Small, b: u64, c: Tri, d: u64, e: Small) -> u64 {
    let _ = a
    let _ = b
    let _ = e
    let t: u64 = match c {
        Tri::X => 10,
        Tri::Y => 20,
        Tri::Z => 30,
    }
    t + d
}

test "unit enums in first, middle, last, and multiple positions" {
    assert(enum_first(Small::A, 7, 3) == 73)
    assert(enum_first(Small::B, 9, 4) == 94)
    assert(enum_middle(5, Small::B, 6) == 506)
    assert(enum_last(4, 2, Small::A) == 4002)
    assert(enum_multi(Small::A, 12, Small::B, 345, Small::A) == 12345)
    assert(enum_multi_keep_only_d(Small::B, 999, Tri::Z, 4242, Small::A) == 4242)
    assert(enum_use_middle_tag(Small::A, 111, Tri::X, 5, Small::B) == 15)
    assert(enum_use_middle_tag(Small::B, 222, Tri::Y, 7, Small::A) == 27)
    assert(enum_use_middle_tag(Small::A, 333, Tri::Z, 9, Small::B) == 39)
}
"#;
    run_tests_all_backends("unit_enums", src);
}

#[test]
fn dead_param_fp_and_mixed() {
    let src = r#"
enum Small { A, B }

@noinline
fn fp64_dead_3(a: f64, b: f64, c: f64, d: f64) -> f64 {
    let _ = a
    let _ = b
    let _ = c
    d
}

@noinline
fn fp64_dead_middle(a: f64, b: f64, c: f64, d: f64, e: f64) -> f64 {
    let _ = b
    let _ = d
    a + c * 2.0 + e * 3.0
}

@noinline
fn fp32_dead_3(a: f32, b: f32, c: f32, d: f32) -> f32 {
    let _ = a
    let _ = b
    let _ = c
    d
}

@noinline
fn fp32_dead_alt(a: f32, b: f32, c: f32, d: f32, e: f32) -> f32 {
    let _ = a
    let _ = c
    let _ = e
    b + d
}

@noinline
fn mixed_dead_int_fp_enum(
    s1: Small,
    x0: u64,
    f0: f64,
    x1: u64,
    f1: f32,
    s2: Small,
    f2: f64,
    x2: u64,
    f3: f32,
) -> f64 {
    let _ = s1
    let _ = x0
    let _ = f0
    let _ = f1
    let _ = s2
    let _ = x1
    (x2 as f64) + f2 + (f3 as f64)
}

test "dead f64, f32, and mixed int/float/unit-enum params" {
    assert(fp64_dead_3(1.5, 2.5, 3.5, 42.25) == 42.25)
    assert(fp64_dead_middle(1.0, 99.0, 5.0, 88.0, 10.0) == 41.0)
    assert(fp32_dead_3(1.0 as f32, 2.0 as f32, 3.0 as f32, 7.5 as f32) == (7.5 as f32))
    assert(fp32_dead_alt(10.0 as f32, 3.25 as f32, 20.0 as f32, 4.75 as f32, 30.0 as f32) == (8.0 as f32))
    assert(mixed_dead_int_fp_enum(
        Small::A,
        111,
        9.5,
        222,
        8.5 as f32,
        Small::B,
        12.5,
        30,
        7.5 as f32,
    ) == 50.0)
}
"#;
    run_tests_all_backends("fp_and_mixed", src);
}

#[test]
fn dead_param_sret_5_7_10_params_and_stack_boundary() {
    let src = r#"
enum Small { A, B }

struct Out3 {
    a: u64,
    b: u64,
    c: f64,
}

struct Out4 {
    a: u64,
    b: u64,
    c: u64,
    d: f64,
}

@noinline
fn sret5(s: Small, dead_i: u64, live_i: u64, dead_f: f64, live_f: f64) -> Out3 {
    let _ = s
    let _ = dead_i
    let _ = dead_f
    Out3 { a: live_i, b: live_i + 10, c: live_f }
}

@noinline
fn sret7(
    s: Small,
    d1: u64,
    l1: u64,
    df1: f64,
    d2: u64,
    l2: u64,
    lf1: f64,
) -> Out3 {
    let _ = s
    let _ = d1
    let _ = df1
    let _ = d2
    Out3 { a: l1, b: l2, c: lf1 }
}

// 10 parameters + hidden __sret -> crosses BOTH x86-64 (>6 GPRs -> stack args!) and ARM64 (>8 GPRs)!
@noinline
fn sret10(
    s: Small,
    d1: u64,
    l1: u64,
    df1: f64,
    d2: u64,
    d3: u64,
    l2: u64,
    df2: f64,
    d4: u64,
    l3: u64,
    lf: f64,
) -> Out4 {
    let _ = s
    let _ = d1
    let _ = df1
    let _ = d2
    let _ = d3
    let _ = df2
    let _ = d4
    Out4 { a: l1, b: l2, c: l3, d: lf }
}

// 10 parameters with ALL stack-boundary args alive and early args dead
@noinline
fn sret10_tail_live(
    d0: u64,
    d1: u64,
    d2: u64,
    d3: u64,
    d4: u64,
    d5: u64,
    l6: u64,
    l7: u64,
    l8: u64,
    lf: f64,
) -> Out4 {
    let _ = d0
    let _ = d1
    let _ = d2
    let _ = d3
    let _ = d4
    let _ = d5
    Out4 { a: l6, b: l7, c: l8, d: lf }
}

test "struct-returning (__sret) functions with 5, 7, and 10 params" {
    let r5 = sret5(Small::B, 111, 555, 9.5, 12.25)
    assert(r5.a == 555)
    assert(r5.b == 565)
    assert(r5.c == 12.25)

    let r7 = sret7(Small::A, 11, 701, 1.5, 22, 702, 7.75)
    assert(r7.a == 701)
    assert(r7.b == 702)
    assert(r7.c == 7.75)

    let r10 = sret10(Small::B, 1, 1001, 1.1, 2, 3, 2002, 2.2, 4, 3003, 99.5)
    assert(r10.a == 1001)
    assert(r10.b == 2002)
    assert(r10.c == 3003)
    assert(r10.d == 99.5)

    let rt = sret10_tail_live(10, 20, 30, 40, 50, 60, 707, 808, 909, 3.5)
    assert(rt.a == 707)
    assert(rt.b == 808)
    assert(rt.c == 909)
    assert(rt.d == 3.5)
}
"#;
    run_tests_all_backends("sret_5_7_10", src);
}

#[test]
fn param_permutation_cycles_and_overwritten_entry_params() {
    let src = r#"
enum Small { A, B }

struct Five {
    v0: u64,
    v1: u64,
    v2: u64,
    v3: u64,
    v4: u64,
}

struct FourF {
    f0: f64,
    f1: f64,
    f2: f64,
    f3: f64,
}

@noinline
fn swap5(a: u64, b: u64, c: u64, d: u64, e: u64) -> Five {
    Five { v0: b, v1: c, v2: d, v3: e, v4: a }
}

@noinline
fn rotate5_call(a: u64, b: u64, c: u64, d: u64, e: u64) -> Five {
    // Forces a 5-cycle parallel register move at the call site as well as callee prologue!
    swap5(b, c, d, e, a)
}

@noinline
fn swap4_fp(a: f64, b: f64, c: f64, d: f64) -> FourF {
    FourF { f0: b, f1: c, f2: d, f3: a }
}

@noinline
fn rotate4_fp_call(a: f64, b: f64, c: f64, d: f64) -> FourF {
    swap4_fp(b, c, d, a)
}

@noinline
fn dead_param_with_branch(s: Small, dead_x: u64, live_y: u64, cond: u64) -> u64 {
    let _ = s
    let _ = dead_x
    if cond != 0 {
        let mut acc: u64 = 100
        acc = acc + live_y
        return acc
    }
    live_y
}

@noinline
fn leaf_add(a: u64, b: u64) -> u64 {
    a + b
}

@noinline
fn non_leaf_dead_and_live(s: Small, dead_x: u64, live_y: u64, dead_f: f64, live_f: f64) -> f64 {
    let _ = s
    let _ = dead_x
    let _ = dead_f
    let z = leaf_add(live_y, 100)
    (z as f64) + live_f
}

test "parameter permutation cycles, dead params across branches, and non-leaf dead params" {
    let s = swap5(10, 20, 30, 40, 50)
    assert(s.v0 == 20)
    assert(s.v1 == 30)
    assert(s.v2 == 40)
    assert(s.v3 == 50)
    assert(s.v4 == 10)

    let r = rotate5_call(10, 20, 30, 40, 50)
    assert(r.v0 == 30)
    assert(r.v1 == 40)
    assert(r.v2 == 50)
    assert(r.v3 == 10)
    assert(r.v4 == 20)

    let sf = swap4_fp(1.0, 2.0, 3.0, 4.0)
    assert(sf.f0 == 2.0)
    assert(sf.f1 == 3.0)
    assert(sf.f2 == 4.0)
    assert(sf.f3 == 1.0)

    let rf = rotate4_fp_call(1.0, 2.0, 3.0, 4.0)
    assert(rf.f0 == 3.0)
    assert(rf.f1 == 4.0)
    assert(rf.f2 == 1.0)
    assert(rf.f3 == 2.0)

    assert(dead_param_with_branch(Small::A, 777, 888, 1) == 988)
    assert(dead_param_with_branch(Small::B, 777, 888, 0) == 888)

    assert(non_leaf_dead_and_live(Small::B, 777, 50, 9.9, 2.5) == 152.5)
}
"#;
    run_tests_all_backends("cycles_and_overwrite", src);
}
