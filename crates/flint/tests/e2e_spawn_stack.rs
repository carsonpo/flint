//! End-to-end verification suite for 16 MiB default worker thread stack size on
//! macOS ARM64 (`_pthread_attr_init`, `_pthread_attr_setstacksize`, `_pthread_attr_destroy`)
//! and Linux x86-64 (`pthread_attr_init`, `pthread_attr_setstacksize`, `pthread_attr_destroy`).
//!
//! Covers:
//! 1. Deep non-tail recursion with `[64]u64` (512 B/frame) × depth 4000 (> 2 MiB real stack,
//!    4× macOS's 512 KiB default secondary-thread stack) across BOTH sibling `spawn` blocks
//!    and looped `for t in 0..4 { spawn { ... } }` inside `scope`.
//! 2. Very deep recursion with `[128]u64` (1024 B/frame) × depth 6500 (> 6.5 MiB real stack)
//!    inside spawned worker threads, fitting cleanly inside the 16 MiB worker stack.
//! 3. Direct `SsaInst::RunSliceJobs` deep-recursion execution (> 2 MiB stack on worker threads)
//!    verifying `emit_run_slice_jobs` configures the 16 MiB stack attribute on both ARM64 & x86-64.
//! 4. Binary & disassembly inspection (`otool -tV` / Mach-O imports on ARM64; `objdump -d` /
//!    ELF64 imports on Linux x86-64) plus live execution on macOS ARM64 and Linux x86-64 (the x86-64 host).

mod common;
use common::X86_HOST;
use flint_arm64::compile_ssa_arm64;
use flint_check::check_for_target;
use flint_core::{SimdWidth, TargetConfig};
use flint_ir::{
    lower_to_ssa_for_target, BlockId, InlineHint, SsaBinOp, SsaBlock, SsaFn, SsaInst, SsaProgram,
    SsaTy, Terminator, ValId,
};
use flint_syntax::parse;
use flint_x86_64::compile_ssa_x86_64;
use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt;
use std::process::Command;

fn hub_is_reachable() -> bool {
    Command::new("ssh")
        .args(["-o", "ConnectTimeout=2", "-o", "BatchMode=yes", X86_HOST, "true"])
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn run_arm64_binary(tag: &str, bin_bytes: &[u8]) -> String {
    let pid = std::process::id();
    let p = std::env::temp_dir().join(format!("flint_stack_{tag}_arm64_{pid}"));
    std::fs::write(&p, bin_bytes).expect("write arm64 bin");
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
    let out = Command::new(&p).output().expect("exec arm64 bin");
    let _ = std::fs::remove_file(&p);
    assert!(
        out.status.success(),
        "[{tag}] ARM64 execution failed (exit {:?}): stdout={} stderr={}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn run_x64_on_hub_if_reachable(tag: &str, elf_bytes: &[u8]) -> Option<String> {
    if !hub_is_reachable() {
        return None;
    }
    let pid = std::process::id();
    let local_p = std::env::temp_dir().join(format!("flint_stack_{tag}_x64_{pid}.elf"));
    let remote_p = format!("/tmp/flint_stack_{tag}_{pid}.elf");
    std::fs::write(&local_p, elf_bytes).expect("write local elf");
    let scp = Command::new("scp")
        .args([
            "-q",
            "-o",
            "BatchMode=yes",
            local_p.to_str().unwrap(),
            &format!("{X86_HOST}:{remote_p}"),
        ])
        .status()
        .expect("scp to the x86-64 host");
    let _ = std::fs::remove_file(&local_p);
    assert!(scp.success(), "[{tag}] scp to the x86-64 host failed");

    let run = Command::new("ssh")
        .args([
            "-o",
            "BatchMode=yes",
            X86_HOST,
            &format!("chmod +x {remote_p} && {remote_p}; rc=$?; rm -f {remote_p}; exit $rc"),
        ])
        .output()
        .expect("ssh run on the x86-64 host");
    assert!(
        run.status.success(),
        "[{tag}] live x86-64 execution on the x86-64 host failed (exit {:?}): stdout={} stderr={}",
        run.status.code(),
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    Some(String::from_utf8_lossy(&run.stdout).into_owned())
}

fn verify_arm64_pthread_attr_macho(tag: &str, bin_bytes: &[u8]) {
    let pid = std::process::id();
    let p = std::env::temp_dir().join(format!("flint_stack_inspect_{tag}_{pid}"));
    std::fs::write(&p, bin_bytes).expect("write arm64 inspect bin");
    let dis = Command::new("/usr/bin/otool")
        .args(["-tV"])
        .arg(&p)
        .output()
        .expect("run otool -tV");
    let _ = std::fs::remove_file(&p);

    assert!(dis.status.success(), "[{tag}] otool -tV failed");
    let dis_text = String::from_utf8_lossy(&dis.stdout);
    // 16 MiB = 0x1000000 = movk x1, #0x100, lsl #16 (0x100 << 16 = 0x0100_0000)
    assert!(
        dis_text.contains("#0x100, lsl #16") || dis_text.contains("#256, lsl #16"),
        "[{tag}] expected 16 MiB stack size immediate in ARM64 otool -tV disassembly"
    );
    for sym in [
        "_pthread_attr_init\0",
        "_pthread_attr_setstacksize\0",
        "_pthread_create\0",
        "_pthread_attr_destroy\0",
    ] {
        assert!(
            bin_bytes.windows(sym.len()).any(|w| w == sym.as_bytes()),
            "[{tag}] Mach-O chained fixups import table missing `{}`",
            sym.trim_end_matches('\0')
        );
    }
}

fn verify_x64_pthread_attr_elf(tag: &str, elf_bytes: &[u8], imports: &[String]) {
    for sym in [
        "pthread_attr_init",
        "pthread_attr_setstacksize",
        "pthread_create",
        "pthread_attr_destroy",
    ] {
        assert!(
            imports.iter().any(|s| s == sym),
            "[{tag}] x86-64 imports missing `{sym}`: {imports:?}"
        );
    }

    let pid = std::process::id();
    let p = std::env::temp_dir().join(format!("flint_stack_inspect_{tag}_{pid}.elf"));
    std::fs::write(&p, elf_bytes).expect("write x64 inspect elf");
    let dis = Command::new("/usr/bin/objdump")
        .args(["-d", "--arch-name=x86-64"])
        .arg(&p)
        .output()
        .expect("run objdump -d");
    let _ = std::fs::remove_file(&p);

    assert!(dis.status.success(), "[{tag}] objdump -d failed");
    let dis_text = String::from_utf8_lossy(&dis.stdout);
    for line in dis_text.lines() {
        assert!(
            !line.contains("<unknown>") && !line.contains(".byte") && !line.contains("(bad)"),
            "[{tag}] invalid x86-64 instruction in disassembly: {line}"
        );
    }
    // 16 MiB = 0x1000000 in `movl $0x1000000, %esi`
    assert!(
        dis_text.contains("0x1000000"),
        "[{tag}] expected 0x1000000 (16 MiB) immediate in x86-64 objdump -d"
    );
    let bin_str = String::from_utf8_lossy(elf_bytes);
    for sym in [
        "pthread_attr_init",
        "pthread_attr_setstacksize",
        "pthread_attr_destroy",
    ] {
        assert!(
            bin_str.contains(sym),
            "[{tag}] ELF64 dynstr missing `{sym}`"
        );
    }
}

#[test]
fn spawn_deep_recursion_sibling_and_loop_over_2mib_and_6mib() {
    // 1. `deep_sum(depth, acc)` allocates `[64]u64` (512 B) per stack frame and reads it
    //    AFTER the recursive call (preventing tail-call elimination or dead-store elimination).
    //    At depth = 4000, real stack usage is > 2.0 MiB (4x macOS's 512 KiB default!).
    // 2. `deep_sum_wide(depth, acc)` allocates `[128]u64` (1024 B) per stack frame.
    //    At depth = 6500, real stack usage is > 6.5 MiB (well within the 16 MiB worker stack!).
    let src = r#"
fn deep_sum(depth: u64, acc: u64) -> u64 {
    let mut buf: [64]u64 = [0; 64]
    let i1: usize = (depth % 64) as usize
    let i2: usize = ((depth + 17) % 64) as usize
    if i1 < 64 && i2 < 64 {
        buf[i1] = depth + acc
        buf[i2] = depth * 3 + acc + 1
        if depth == 0 {
            return buf[i1] + buf[i2]
        }
        let child = deep_sum(depth - 1, acc)
        return child + buf[i1] + buf[i2]
    }
    0
}

fn deep_sum_wide(depth: u64, acc: u64) -> u64 {
    let mut buf: [128]u64 = [0; 128]
    let i1: usize = (depth % 128) as usize
    let i2: usize = ((depth + 31) % 128) as usize
    if i1 < 128 && i2 < 128 {
        buf[i1] = depth + acc
        buf[i2] = depth * 2 + acc + 1
        if depth == 0 {
            return buf[i1] + buf[i2]
        }
        let child = deep_sum_wide(depth - 1, acc)
        return child + buf[i1] + buf[i2]
    }
    0
}

fn main() with { Fs, Tasks, Alloc } {
    // Expected closed-form for deep_sum(N, s): sum_{d=0..=N} (4*d + 2*s + 1) = (N+1)*(2*N + 2*s + 1)
    // Expected closed-form for deep_sum_wide(N, s): sum_{d=0..=N} (3*d + 2*s + 1) = (N+1)*(3*N/2 + 2*s + 1)

    // 1. Sibling `scope { spawn { ... } spawn { ... } }` at depth = 4000 (> 2 MiB stack per worker)
    let a0 = AtomicU64::new(0)
    let a1 = AtomicU64::new(0)
    let a2 = AtomicU64::new(0)
    let a3 = AtomicU64::new(0)
    scope {
        spawn {
            a0.store_release(deep_sum(4000, 1))
        }
        spawn {
            a1.store_release(deep_sum(4000, 2))
        }
        spawn {
            a2.store_release(deep_sum(4000, 3))
        }
        spawn {
            a3.store_release(deep_sum(4000, 4))
        }
    }
    check a0.load_acquire() == 4001 * (8001 + 2 * 1)
    check a1.load_acquire() == 4001 * (8001 + 2 * 2)
    check a2.load_acquire() == 4001 * (8001 + 2 * 3)
    check a3.load_acquire() == 4001 * (8001 + 2 * 4)
    let sib_total = a0.load_acquire() + a1.load_acquire() + a2.load_acquire() + a3.load_acquire()
    a0.free()
    a1.free()
    a2.free()
    a3.free()

    // 2. Looped `for t in 0..4 { spawn { results[t] = deep_sum(4000, t as u64) } }`
    let mut results: [4]u64 = [0; 4]
    scope {
        for t in 0..4 {
            spawn {
                results[t] = deep_sum(4000, t as u64)
            }
        }
    }
    let mut loop_total: u64 = 0
    for i in 0..4 {
        let exp = 4001 * (8001 + 2 * (i as u64))
        check results[i] == exp
        loop_total = loop_total + results[i]
    }

    // 3. Very deep ~6.5+ MiB stack test: `[128]u64` (1024 B/frame) x depth 6500 across 2 sibling spawns
    let w0 = AtomicU64::new(0)
    let w1 = AtomicU64::new(0)
    scope {
        spawn {
            w0.store_release(deep_sum_wide(6500, 5))
        }
        spawn {
            w1.store_release(deep_sum_wide(6500, 9))
        }
    }
    // sum_{d=0..=6500} (3*d + 2*s + 1) = 6501 * (9750 + 2*s + 1) = 6501 * (9751 + 2*s)
    check w0.load_acquire() == 6501 * (9751 + 10)
    check w1.load_acquire() == 6501 * (9751 + 18)
    let wide_total = w0.load_acquire() + w1.load_acquire()
    w0.free()
    w1.free()

    Fs.print_u64(sib_total)
    Fs.print_u64(loop_total)
    Fs.print_u64(wide_total)
}
"#;

    let expected_sib: u64 = (1..=4).map(|s| 4001 * (8001 + 2 * s)).sum();
    let expected_loop: u64 = (0..4).map(|s| 4001 * (8001 + 2 * s)).sum();
    let expected_wide: u64 = 6501 * (9751 + 10) + 6501 * (9751 + 18);
    let expected_stdout = format!("{expected_sib}\n{expected_loop}\n{expected_wide}\n");

    // 1. macOS ARM64 compile, inspect, and execute LIVE
    let arm_t = TargetConfig::arm64();
    let prog_arm = parse(src).expect("parse arm64");
    let checked_arm = check_for_target(&prog_arm, arm_t).expect("check arm64");
    let ssa_arm = lower_to_ssa_for_target(&prog_arm, &checked_arm, 1, arm_t).expect("ssa arm64");
    let art_arm = compile_ssa_arm64(&ssa_arm, "spawn_deep_stack").expect("codegen arm64");
    verify_arm64_pthread_attr_macho("spawn_deep_stack", &art_arm.binary);
    let arm_out = run_arm64_binary("spawn_deep_stack", &art_arm.binary);
    assert_eq!(arm_out, expected_stdout, "ARM64 deep stack output mismatch");

    // 2. Linux x86-64 compile, inspect with objdump, and execute LIVE on the x86-64 host
    let x64_t = TargetConfig::x86_64(SimdWidth::W128);
    let prog_x64 = parse(src).expect("parse x64");
    let checked_x64 = check_for_target(&prog_x64, x64_t).expect("check x64");
    let ssa_x64 = lower_to_ssa_for_target(&prog_x64, &checked_x64, 1, x64_t).expect("ssa x64");
    let art_x64 = compile_ssa_x86_64(&ssa_x64).expect("codegen x64");
    verify_x64_pthread_attr_elf("spawn_deep_stack", &art_x64.binary, &art_x64.imports);
    if let Some(x64_out) = run_x64_on_hub_if_reachable("spawn_deep_stack", &art_x64.binary) {
        assert_eq!(x64_out, expected_stdout, "x86-64 deep stack output mismatch");
    }
}

#[test]
fn run_slice_jobs_deep_recursion_over_2mib_arm64_and_x64() {
    // Directly exercise `SsaInst::RunSliceJobs` with a recursive worker that allocates a
    // 512-byte stack buffer (`StackAlloc(512)`) per frame and recurses to depth = 4000
    // (> 2 MiB stack per worker thread, > 4x macOS's 512 KiB default).
    // Job 0 runs on main thread; jobs 1..3 run on spawned worker pthreads via `emit_run_slice_jobs`.
    let worker = SsaFn {
        name: "deep_job".to_string(),
        export_name: None,
        params: vec![
            ("depth".to_string(), SsaTy::I64),
            ("seed".to_string(), SsaTy::I64),
            ("_unused".to_string(), SsaTy::I64),
        ],
        ret: SsaTy::I64,
        slots: vec![],
        inline_hint: InlineHint::Never,
        c_abi: None,
        blocks: vec![
            SsaBlock {
                id: BlockId(0),
                params: vec![
                    (ValId(0), SsaTy::I64),
                    (ValId(1), SsaTy::I64),
                    (ValId(2), SsaTy::I64),
                ],
                insts: vec![
                    SsaInst::Alloca { dst: ValId(3), bytes: 512 },
                    SsaInst::ConstI64 { dst: ValId(4), val: 63 },
                    SsaInst::BinOp {
                        dst: ValId(5),
                        op: SsaBinOp::BitAnd,
                        lhs: ValId(0),
                        rhs: ValId(4),
                    },
                    SsaInst::BinOp {
                        dst: ValId(6),
                        op: SsaBinOp::Add,
                        lhs: ValId(0),
                        rhs: ValId(1),
                    },
                    SsaInst::MemStoreU64 { ptr: ValId(3), idx: ValId(5), val: ValId(6) },
                    SsaInst::ConstI64 { dst: ValId(7), val: 0 },
                    SsaInst::BinOp {
                        dst: ValId(8),
                        op: SsaBinOp::Eq,
                        lhs: ValId(0),
                        rhs: ValId(7),
                    },
                ],
                term: Terminator::Branch {
                    cond: ValId(8),
                    then_bb: BlockId(1),
                    then_args: vec![],
                    else_bb: BlockId(2),
                    else_args: vec![],
                },
                is_loop_header: false,
                inline_exit: None,
            },
            SsaBlock {
                id: BlockId(1),
                params: vec![],
                insts: vec![SsaInst::MemLoadU64 {
                    dst: ValId(9),
                    ptr: ValId(3),
                    idx: ValId(5),
                }],
                term: Terminator::Return(Some(ValId(9))),
                is_loop_header: false,
                inline_exit: None,
            },
            SsaBlock {
                id: BlockId(2),
                params: vec![],
                insts: vec![
                    SsaInst::ConstI64 { dst: ValId(10), val: 1 },
                    SsaInst::BinOp {
                        dst: ValId(11),
                        op: SsaBinOp::Sub,
                        lhs: ValId(0),
                        rhs: ValId(10),
                    },
                    SsaInst::Call {
                        dst: Some(ValId(12)),
                        callee: "deep_job".to_string(),
                        args: vec![ValId(11), ValId(1), ValId(2)],
                        ret_ty: SsaTy::I64,
                    },
                    SsaInst::MemLoadU64 {
                        dst: ValId(13),
                        ptr: ValId(3),
                        idx: ValId(5),
                    },
                    SsaInst::BinOp {
                        dst: ValId(14),
                        op: SsaBinOp::Add,
                        lhs: ValId(12),
                        rhs: ValId(13),
                    },
                ],
                term: Terminator::Return(Some(ValId(14))),
                is_loop_header: false,
                inline_exit: None,
            },
        ],
        next_val: 15,
    };

    // Launch 4 jobs: job t computes sum_{d=0..=4000} (d + t) = 4000*4001/2 + 4001*t = 8_002_000 + 4001*t.
    // Total across t = 0..4: 4 * 8_002_000 + 4001 * (0 + 1 + 2 + 3) = 32_008_000 + 24_006 = 32_032_006.
    let s_t = flint_ir::SlotId(0);
    let s_sum = flint_ir::SlotId(1);
    let main_fn = SsaFn {
        name: "main".to_string(),
        export_name: Some("main".to_string()),
        params: vec![],
        ret: SsaTy::I64,
        slots: vec![SsaTy::I64, SsaTy::I64],
        inline_hint: InlineHint::Never,
        c_abi: None,
        blocks: vec![
            SsaBlock {
                id: BlockId(0),
                params: vec![],
                insts: vec![
                    SsaInst::ConstI64 { dst: ValId(0), val: 4 },
                    SsaInst::ConstI64 { dst: ValId(1), val: 128 },
                    SsaInst::Alloc { dst: ValId(2), size: ValId(1) }, // jobs_ptr
                    SsaInst::ConstI64 { dst: ValId(3), val: 32 },
                    SsaInst::Alloc { dst: ValId(4), size: ValId(3) }, // out_ptr
                    SsaInst::ConstI64 { dst: ValId(5), val: 0 },
                    SsaInst::SlotStore { slot: s_t, val: ValId(5) },
                    SsaInst::SlotStore { slot: s_sum, val: ValId(5) },
                ],
                term: Terminator::Jump { target: BlockId(1), args: vec![] },
                is_loop_header: false,
                inline_exit: None,
            },
            SsaBlock {
                id: BlockId(1),
                params: vec![],
                insts: vec![
                    SsaInst::SlotLoad { dst: ValId(6), slot: s_t, ty: SsaTy::I64 },
                    SsaInst::BinOp {
                        dst: ValId(7),
                        op: SsaBinOp::Lt,
                        lhs: ValId(6),
                        rhs: ValId(0),
                    },
                ],
                term: Terminator::Branch {
                    cond: ValId(7),
                    then_bb: BlockId(2),
                    then_args: vec![],
                    else_bb: BlockId(3),
                    else_args: vec![],
                },
                is_loop_header: true,
                inline_exit: None,
            },
            SsaBlock {
                id: BlockId(2),
                params: vec![],
                insts: vec![
                    SsaInst::ConstI64 { dst: ValId(8), val: 4 },
                    SsaInst::BinOp { dst: ValId(9), op: SsaBinOp::Mul, lhs: ValId(6), rhs: ValId(8) },
                    SsaInst::ConstI64 { dst: ValId(10), val: 1 },
                    SsaInst::ConstI64 { dst: ValId(11), val: 2 },
                    SsaInst::ConstI64 { dst: ValId(12), val: 3 },
                    SsaInst::BinOp { dst: ValId(13), op: SsaBinOp::Add, lhs: ValId(9), rhs: ValId(10) },
                    SsaInst::BinOp { dst: ValId(14), op: SsaBinOp::Add, lhs: ValId(9), rhs: ValId(11) },
                    SsaInst::BinOp { dst: ValId(15), op: SsaBinOp::Add, lhs: ValId(9), rhs: ValId(12) },
                    SsaInst::ConstI64 { dst: ValId(16), val: 4000 }, // depth
                    SsaInst::ConstI64 { dst: ValId(17), val: 8 },
                    SsaInst::BinOp { dst: ValId(18), op: SsaBinOp::Mul, lhs: ValId(6), rhs: ValId(17) },
                    SsaInst::BinOp { dst: ValId(19), op: SsaBinOp::Add, lhs: ValId(4), rhs: ValId(18) },
                    SsaInst::MemStoreU64 { ptr: ValId(2), idx: ValId(9), val: ValId(16) },  // arg0 = depth
                    SsaInst::MemStoreU64 { ptr: ValId(2), idx: ValId(13), val: ValId(6) },  // arg1 = seed = t
                    SsaInst::MemStoreU64 { ptr: ValId(2), idx: ValId(14), val: ValId(5) },  // arg2 = 0
                    SsaInst::MemStoreU64 { ptr: ValId(2), idx: ValId(15), val: ValId(19) }, // &out[t]
                    SsaInst::BinOp { dst: ValId(20), op: SsaBinOp::Add, lhs: ValId(6), rhs: ValId(10) },
                    SsaInst::SlotStore { slot: s_t, val: ValId(20) },
                ],
                term: Terminator::Jump { target: BlockId(1), args: vec![] },
                is_loop_header: false,
                inline_exit: None,
            },
            SsaBlock {
                id: BlockId(3),
                params: vec![],
                insts: vec![
                    SsaInst::RunSliceJobs {
                        callee: "deep_job".to_string(),
                        jobs_ptr: ValId(2),
                        count: ValId(0),
                    },
                    SsaInst::SlotStore { slot: s_t, val: ValId(5) },
                ],
                term: Terminator::Jump { target: BlockId(4), args: vec![] },
                is_loop_header: false,
                inline_exit: None,
            },
            SsaBlock {
                id: BlockId(4),
                params: vec![],
                insts: vec![
                    SsaInst::SlotLoad { dst: ValId(21), slot: s_t, ty: SsaTy::I64 },
                    SsaInst::BinOp {
                        dst: ValId(23),
                        op: SsaBinOp::Lt,
                        lhs: ValId(21),
                        rhs: ValId(0),
                    },
                ],
                term: Terminator::Branch {
                    cond: ValId(23),
                    then_bb: BlockId(5),
                    then_args: vec![],
                    else_bb: BlockId(6),
                    else_args: vec![],
                },
                is_loop_header: true,
                inline_exit: None,
            },
            SsaBlock {
                id: BlockId(5),
                params: vec![],
                insts: vec![
                    SsaInst::SlotLoad { dst: ValId(22), slot: s_sum, ty: SsaTy::I64 },
                    SsaInst::MemLoadU64 { dst: ValId(24), ptr: ValId(4), idx: ValId(21) },
                    SsaInst::BinOp { dst: ValId(25), op: SsaBinOp::Add, lhs: ValId(22), rhs: ValId(24) },
                    SsaInst::SlotStore { slot: s_sum, val: ValId(25) },
                    SsaInst::ConstI64 { dst: ValId(26), val: 1 },
                    SsaInst::BinOp { dst: ValId(27), op: SsaBinOp::Add, lhs: ValId(21), rhs: ValId(26) },
                    SsaInst::SlotStore { slot: s_t, val: ValId(27) },
                ],
                term: Terminator::Jump { target: BlockId(4), args: vec![] },
                is_loop_header: false,
                inline_exit: None,
            },
            SsaBlock {
                id: BlockId(6),
                params: vec![],
                insts: vec![
                    SsaInst::Free { ptr: ValId(2) },
                    SsaInst::Free { ptr: ValId(4) },
                    SsaInst::SlotLoad { dst: ValId(28), slot: s_sum, ty: SsaTy::I64 },
                ],
                term: Terminator::Return(Some(ValId(28))),
                is_loop_header: false,
                inline_exit: None,
            },
        ],
        next_val: 29,
    };

    let prog = SsaProgram {
        imports: vec![],
        links: vec![],
        funcs: vec![worker, main_fn],
        rodata_strs: vec![],
        test_names: vec![],
        http_server: None,
        pass_log: vec![],
        fn_reports: BTreeMap::new(),
    };
    flint_ir::verify_ssa_program(&prog).expect("verify RunSliceJobs deep stack SSA");

    let art_arm = compile_ssa_arm64(&prog, "run_jobs_deep").expect("arm64 codegen");
    verify_arm64_pthread_attr_macho("run_jobs_deep", &art_arm.binary);
    let arm_out = run_arm64_binary("run_jobs_deep", &art_arm.binary);
    assert_eq!(arm_out.trim(), "32032006", "ARM64 RunSliceJobs deep recursion mismatch");

    let art_x64 = compile_ssa_x86_64(&prog).expect("x64 codegen");
    verify_x64_pthread_attr_elf("run_jobs_deep", &art_x64.binary, &art_x64.imports);
    if let Some(x64_out) = run_x64_on_hub_if_reachable("run_jobs_deep", &art_x64.binary) {
        assert_eq!(x64_out.trim(), "32032006", "x86-64 RunSliceJobs deep recursion mismatch");
    }
}
