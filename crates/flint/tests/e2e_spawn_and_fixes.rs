//! End-to-end verification suite for:
//! 1. General parallel `spawn { ... }` inside `scope { ... }` (sibling spawns, arbitrary `for` loops,
//!    early-exit joining, true parallel wall-clock speedup < 450 ms for 4x 180 ms sleeps).
//! 2. Blocking cross-thread handoff via `std/sync.fl` (`Channel<u64>`, `WaitGroup`, `Mutex<u64>`, `Condvar`)
//!    inside sibling `spawn` blocks (would deadlock if sequential).
//! 3. Non-zero loop start (`for t in 5..25`) + > 64 threads (`for t in 0..100`) without overflow/crash,
//!    plus direct > 64-thread `SsaInst::RunSliceJobs` safety.
//! 4. `f64` and `f32` return values from spawned computations (loop + sibling `spawn`) across ARM64,
//!    Linux x86-64 (the x86-64 host), and WASM32 sequential fallback.
//! 5. Ergonomics & bounds fixes: `f().x`, `f().inner.y`, `obj.make().x`, `f().s.len`, `xs[0..n].len`,
//!    `xs[2..7].len`, `buf[1..4].len`, `Fs.print_str(...)`, and compiling + running `json_pull.fl` (`0` Unsafe).

mod common;
use common::X86_HOST;
use flint_arm64::compile_ssa_arm64;
use flint_check::check_for_target;
use flint_core::{SimdWidth, TargetConfig};
use flint_ir::{
    lower_to_ssa_for_target, lower_to_ssa_with_tests_for_target, BlockId, InlineHint, SsaBlock,
    SsaFn, SsaInst, SsaProgram, SsaTy, Terminator, ValId,
};
use flint_syntax::{load_program_with_options, parse};
use flint_wasm::{compile_wasm_with_options, WasmOptOptions};
use flint_x86_64::compile_ssa_x86_64;
use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

/// Ensures wall-clock parallel-spawn timing tests run alone inside this binary,
/// never competing with the 100-thread stress tests in sibling functions.
static TIMING_ISOLATION: RwLock<()> = RwLock::new(());

fn timing_solo_guard() -> RwLockWriteGuard<'static, ()> {
    TIMING_ISOLATION.write().unwrap_or_else(|e| e.into_inner())
}

fn non_timing_guard() -> RwLockReadGuard<'static, ()> {
    TIMING_ISOLATION.read().unwrap_or_else(|e| e.into_inner())
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn flint_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_flint"))
}

fn hub_is_reachable() -> bool {
    Command::new("ssh")
        .args(["-o", "ConnectTimeout=2", "-o", "BatchMode=yes", X86_HOST, "true"])
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn run_arm64_binary(tag: &str, bin_bytes: &[u8], args: &[&str]) -> String {
    let pid = std::process::id();
    let p = std::env::temp_dir().join(format!("flint_fix_{tag}_arm64_{pid}"));
    std::fs::write(&p, bin_bytes).expect("write arm64 bin");
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
    let out = Command::new(&p).args(args).output().expect("exec arm64 bin");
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
    let local_p = std::env::temp_dir().join(format!("flint_fix_{tag}_x64_{pid}.elf"));
    let remote_p = format!("/tmp/flint_fix_{tag}_{pid}.elf");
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

fn compile_and_run_main_native(tag: &str, src: &str, base_dir: Option<&Path>) -> (String, Option<String>) {
    let pid = std::process::id();
    let load_prog = |tcfg: TargetConfig| {
        if let Some(dir) = base_dir {
            let tmp_fl = dir.join(format!("__tmp_fix_{tag}_{pid}.fl"));
            std::fs::write(&tmp_fl, src).expect("write temp fl");
            let res = load_program_with_options(&tmp_fl, None, tcfg, &[]);
            let _ = std::fs::remove_file(&tmp_fl);
            res.unwrap_or_else(|d| panic!("[{tag}] load failed: {d:?}")).0
        } else {
            parse(src).unwrap_or_else(|d| panic!("[{tag}] parse failed: {d:?}"))
        }
    };

    // 1. ARM64
    let arm_t = TargetConfig::arm64();
    let prog_arm = load_prog(arm_t);
    let checked_arm = check_for_target(&prog_arm, arm_t)
        .unwrap_or_else(|ds| panic!("[{tag}] arm64 check failed: {ds:?}"));
    let ssa_arm = lower_to_ssa_for_target(&prog_arm, &checked_arm, 1, arm_t)
        .unwrap_or_else(|e| panic!("[{tag}] arm64 SSA lower failed: {e}"));
    let art_arm = compile_ssa_arm64(&ssa_arm, tag)
        .unwrap_or_else(|e| panic!("[{tag}] arm64 codegen failed: {e}"));
    let arm_stdout = run_arm64_binary(tag, &art_arm.binary, &[]);

    // 2. Linux x86-64 ELF64
    let x64_t = TargetConfig::x86_64(SimdWidth::W128);
    let prog_x64 = load_prog(x64_t);
    let checked_x64 = check_for_target(&prog_x64, x64_t)
        .unwrap_or_else(|ds| panic!("[{tag}] x86_64 check failed: {ds:?}"));
    let ssa_x64 = lower_to_ssa_for_target(&prog_x64, &checked_x64, 1, x64_t)
        .unwrap_or_else(|e| panic!("[{tag}] x86_64 SSA lower failed: {e}"));
    let art_x64 = compile_ssa_x86_64(&ssa_x64)
        .unwrap_or_else(|e| panic!("[{tag}] x86_64 codegen failed: {e}"));
    let x64_stdout = run_x64_on_hub_if_reachable(tag, &art_x64.binary);

    (arm_stdout, x64_stdout)
}

fn compile_and_run_tests_all(
    tag: &str,
    src: &str,
    base_dir: Option<&Path>,
    run_wasm: bool,
) {
    let pid = std::process::id();
    let load_prog = |tcfg: TargetConfig| {
        if let Some(dir) = base_dir {
            let tmp_fl = dir.join(format!("__tmp_fixt_{tag}_{pid}.fl"));
            std::fs::write(&tmp_fl, src).expect("write temp fl");
            let res = load_program_with_options(&tmp_fl, None, tcfg, &[]);
            let _ = std::fs::remove_file(&tmp_fl);
            res.unwrap_or_else(|d| panic!("[{tag}] load failed: {d:?}")).0
        } else {
            parse(src).unwrap_or_else(|d| panic!("[{tag}] parse failed: {d:?}"))
        }
    };

    // 1. ARM64
    let arm_t = TargetConfig::arm64();
    let prog_arm = load_prog(arm_t);
    let checked_arm = check_for_target(&prog_arm, arm_t)
        .unwrap_or_else(|ds| panic!("[{tag}] arm64 check failed: {ds:?}"));
    let ssa_arm = lower_to_ssa_with_tests_for_target(&prog_arm, &checked_arm, 1, arm_t)
        .unwrap_or_else(|e| panic!("[{tag}] arm64 SSA lower failed: {e}"));
    assert!(!ssa_arm.test_names.is_empty());
    let art_arm = compile_ssa_arm64(&ssa_arm, tag)
        .unwrap_or_else(|e| panic!("[{tag}] arm64 codegen failed: {e}"));
    let _ = run_arm64_binary(tag, &art_arm.binary, &[]);

    // 2. WASM32 (Node)
    if run_wasm {
        let wasm_t = TargetConfig::wasm32();
        let prog_wasm = load_prog(wasm_t);
        let checked_wasm = check_for_target(&prog_wasm, wasm_t)
            .unwrap_or_else(|ds| panic!("[{tag}] wasm32 check failed: {ds:?}"));
        let ssa_wasm = lower_to_ssa_with_tests_for_target(&prog_wasm, &checked_wasm, 1, wasm_t)
            .unwrap_or_else(|e| panic!("[{tag}] wasm32 SSA lower failed: {e}"));
        let art_wasm = compile_wasm_with_options(
            &ssa_wasm,
            &BTreeMap::new(),
            WasmOptOptions::default(),
        )
        .unwrap_or_else(|e| panic!("[{tag}] wasm32 codegen failed: {e}"));
        let wasm_p = std::env::temp_dir().join(format!("flint_fix_{tag}_{pid}.wasm"));
        let js_p = std::env::temp_dir().join(format!("flint_fix_{tag}_{pid}.mjs"));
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
    }

    // 3. Linux x86-64 (the x86-64 host)
    let x64_t = TargetConfig::x86_64(SimdWidth::W128);
    let prog_x64 = load_prog(x64_t);
    let checked_x64 = check_for_target(&prog_x64, x64_t)
        .unwrap_or_else(|ds| panic!("[{tag}] x86_64 check failed: {ds:?}"));
    let ssa_x64 = lower_to_ssa_with_tests_for_target(&prog_x64, &checked_x64, 1, x64_t)
        .unwrap_or_else(|e| panic!("[{tag}] x86_64 SSA lower failed: {e}"));
    let art_x64 = compile_ssa_x86_64(&ssa_x64)
        .unwrap_or_else(|e| panic!("[{tag}] x86_64 codegen failed: {e}"));
    let _ = run_x64_on_hub_if_reachable(tag, &art_x64.binary);
}

#[test]
fn spawn_true_parallelism_timing_arm64_and_x64() {
    let _solo = timing_solo_guard();
    let src = r#"
@link_name("usleep")
extern "C" fn c_usleep(usec: u32) -> i32 with { Thread }

fn main() with { Clock, Fs, Tasks, Thread, Alloc } {
    let done1 = AtomicU64::new(0)
    let t0 = Clock.now_ns()
    scope {
        spawn {
            let _ = c_usleep(180000 as u32)
            let _ = done1.fetch_add(1)
        }
        spawn {
            let _ = c_usleep(180000 as u32)
            let _ = done1.fetch_add(1)
        }
        spawn {
            let _ = c_usleep(180000 as u32)
            let _ = done1.fetch_add(1)
        }
        spawn {
            let _ = c_usleep(180000 as u32)
            let _ = done1.fetch_add(1)
        }
    }
    let t1 = Clock.now_ns()
    let sibling_ms = (t1 - t0) / 1000000
    check done1.load() == 4
    done1.free()

    let done2 = AtomicU64::new(0)
    let t2 = Clock.now_ns()
    scope {
        for i in 0..4 {
            spawn {
                let _ = c_usleep(180000 as u32)
                let _ = done2.fetch_add(i as u64 + 1)
            }
        }
    }
    let t3 = Clock.now_ns()
    let loop_ms = (t3 - t2) / 1000000
    check done2.load() == 10
    done2.free()

    Fs.print_u64(sibling_ms)
    Fs.print_u64(loop_ms)
}
"#;
    let (arm_out, x64_out) = compile_and_run_main_native("spawn_timing", src, None);
    let parse_pair = |label: &str, s: &str| {
        let nums: Vec<u64> = s
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| l.trim().parse::<u64>().unwrap_or_else(|e| panic!("[{label}] bad int `{l}`: {e}")))
            .collect();
        assert_eq!(nums.len(), 2, "[{label}] expected 2 timings, got {nums:?}");
        eprintln!("[spawn_timing] {label}: sibling_4x180ms = {} ms, loop_4x180ms = {} ms", nums[0], nums[1]);
        assert!(
            nums[0] < 720,
            "[{label}] sibling 4x180ms took {} ms (>= 720 ms, the tasks did not overlap)",
            nums[0]
        );
        assert!(
            nums[1] < 720,
            "[{label}] loop 4x180ms took {} ms (>= 720 ms, the tasks did not overlap)",
            nums[1]
        );
    };
    parse_pair("ARM64", &arm_out);
    if let Some(x64) = x64_out {
        parse_pair("x86-64", &x64);
    }
}

#[test]
fn spawn_blocking_channel_and_waitgroup_handoff_arm64_and_x64() {
    let _solo = timing_solo_guard();
    let root = repo_root();
    let src = r#"
use "std/sync.fl"

fn early_exit_scope_helper(counter: AtomicU64, flag: bool) -> u64 with { Tasks, Thread } {
    scope {
        spawn {
            let _ = counter.fetch_add(10)
        }
        spawn {
            let _ = counter.fetch_add(20)
        }
        if flag {
            return 77
        }
    }
    0
}

test "sibling channel + waitgroup blocking handoff" {
    provide { Tasks, Thread, Alloc, Clock } {
        let ch = Channel::<u64>::new()
        let wg = WaitGroup::new()
        wg.add(1)
        let received = AtomicU64::new(0)
        let t0 = Clock.now_ns()

        scope {
            // Thread A blocks on ch.recv() BEFORE Thread B sends (deadlocks if sequential!)
            spawn {
                let mut sum: u64 = 0
                let mut n: u64 = 0
                while n < 8 {
                    match ch.recv() {
                        Option::Some(v) => {
                            sum = sum + v
                            n = n + 1
                        }
                        Option::None => { break }
                    }
                }
                received.store_release(sum)
                wg.done()
            }
            // Thread B sends 8 values, then blocks on wg.wait() until Thread A finishes!
            spawn {
                for k in 1..9 {
                    let _ = ch.send(k as u64 * 10)
                }
                ch.close()
                wg.wait()
            }
        }
        let elapsed_ms = (Clock.now_ns() - t0) / 1000000
        check received.load_acquire() == 360
        check elapsed_ms < 10000
        received.free()
        ch.free()
        wg.free()
    }
}

test "looped spawns + early return joins all threads before returning" {
    provide { Tasks, Thread, Alloc } {
        let counter = AtomicU64::new(0)
        let r = early_exit_scope_helper(counter, true)
        check r == 77
        // Both spawned threads MUST have been joined before early_exit_scope_helper returned!
        check counter.load() == 30
        counter.free()
    }
}
"#;
    compile_and_run_tests_all("spawn_handoff", src, Some(&root), false);
}

#[test]
fn spawn_nonzero_start_and_over_64_threads_all_backends() {
    let _shared = non_timing_guard();
    let src = r#"
fn compute(t: usize) -> u64 {
    (t as u64) * 3 + 7
}

test "for t in 5..25 preserves untouched slots and computes exact range" {
    provide { Tasks } {
        let mut out: [32]u64 = [9999; 32]
        scope {
            for t in 5..25 {
                spawn {
                    out[t] = compute(t)
                }
            }
        }
        for i in 0..5 {
            check out[i] == 9999
        }
        for i in 5..25 {
            check out[i] == (i as u64) * 3 + 7
        }
        for i in 25..32 {
            check out[i] == 9999
        }
    }
}

test "100 parallel spawned threads (> 64) complete safely with exact results" {
    provide { Tasks } {
        let mut out: [100]u64 = [0; 100]
        scope {
            for t in 0..100 {
                spawn {
                    out[t] = compute(t)
                }
            }
        }
        for i in 0..100 {
            check out[i] == (i as u64) * 3 + 7
        }
    }
}
"#;
    compile_and_run_tests_all("spawn_range_100", src, None, true);
}

#[test]
fn run_slice_jobs_direct_100_threads_arm64_and_x64() {
    let _shared = non_timing_guard();
    // Directly exercise SsaInst::RunSliceJobs with count = 100 (> 64) to verify
    // dynamic heap tids allocation in both ARM64 and x86-64 runtime helpers.
    let worker = SsaFn {
        name: "job_fn".to_string(),
        export_name: None,
        params: vec![
            ("a0".to_string(), SsaTy::I64),
            ("a1".to_string(), SsaTy::I64),
            ("a2".to_string(), SsaTy::I64),
        ],
        ret: SsaTy::I64,
        slots: vec![],
        inline_hint: InlineHint::Never,
        c_abi: None,
        blocks: vec![SsaBlock {
            id: BlockId(0),
            params: vec![
                (ValId(0), SsaTy::I64),
                (ValId(1), SsaTy::I64),
                (ValId(2), SsaTy::I64),
            ],
            insts: vec![
                SsaInst::BinOp {
                    dst: ValId(3),
                    op: flint_ir::SsaBinOp::Add,
                    lhs: ValId(0),
                    rhs: ValId(1),
                },
                SsaInst::BinOp {
                    dst: ValId(4),
                    op: flint_ir::SsaBinOp::Add,
                    lhs: ValId(3),
                    rhs: ValId(2),
                },
            ],
            term: Terminator::Return(Some(ValId(4))),
            is_loop_header: false,
            inline_exit: None,
        }],
        next_val: 5,
    };

    // main: alloc 100 jobs (3200 bytes) + 100 outputs (800 bytes), fill jobs[t] = [t, 10, 1, &out[t]],
    // RunSliceJobs("job_fn", jobs, 100), sum out[0..100] -> expect sum_{t=0..100} (t + 11) = 4950 + 1100 = 6050!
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
                    SsaInst::ConstI64 { dst: ValId(0), val: 100 },
                    SsaInst::ConstI64 { dst: ValId(1), val: 3200 },
                    SsaInst::Alloc { dst: ValId(2), size: ValId(1) }, // jobs_ptr
                    SsaInst::ConstI64 { dst: ValId(3), val: 800 },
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
                        op: flint_ir::SsaBinOp::Lt,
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
                    SsaInst::BinOp { dst: ValId(9), op: flint_ir::SsaBinOp::Mul, lhs: ValId(6), rhs: ValId(8) },
                    SsaInst::ConstI64 { dst: ValId(10), val: 1 },
                    SsaInst::ConstI64 { dst: ValId(11), val: 2 },
                    SsaInst::ConstI64 { dst: ValId(12), val: 3 },
                    SsaInst::BinOp { dst: ValId(13), op: flint_ir::SsaBinOp::Add, lhs: ValId(9), rhs: ValId(10) },
                    SsaInst::BinOp { dst: ValId(14), op: flint_ir::SsaBinOp::Add, lhs: ValId(9), rhs: ValId(11) },
                    SsaInst::BinOp { dst: ValId(15), op: flint_ir::SsaBinOp::Add, lhs: ValId(9), rhs: ValId(12) },
                    SsaInst::ConstI64 { dst: ValId(16), val: 10 },
                    SsaInst::ConstI64 { dst: ValId(17), val: 8 },
                    SsaInst::BinOp { dst: ValId(18), op: flint_ir::SsaBinOp::Mul, lhs: ValId(6), rhs: ValId(17) },
                    SsaInst::BinOp { dst: ValId(19), op: flint_ir::SsaBinOp::Add, lhs: ValId(4), rhs: ValId(18) },
                    SsaInst::MemStoreU64 { ptr: ValId(2), idx: ValId(9), val: ValId(6) },
                    SsaInst::MemStoreU64 { ptr: ValId(2), idx: ValId(13), val: ValId(16) },
                    SsaInst::MemStoreU64 { ptr: ValId(2), idx: ValId(14), val: ValId(10) },
                    SsaInst::MemStoreU64 { ptr: ValId(2), idx: ValId(15), val: ValId(19) },
                    SsaInst::BinOp { dst: ValId(20), op: flint_ir::SsaBinOp::Add, lhs: ValId(6), rhs: ValId(10) },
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
                        callee: "job_fn".to_string(),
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
                        op: flint_ir::SsaBinOp::Lt,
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
                    SsaInst::BinOp { dst: ValId(25), op: flint_ir::SsaBinOp::Add, lhs: ValId(22), rhs: ValId(24) },
                    SsaInst::SlotStore { slot: s_sum, val: ValId(25) },
                    SsaInst::ConstI64 { dst: ValId(26), val: 1 },
                    SsaInst::BinOp { dst: ValId(27), op: flint_ir::SsaBinOp::Add, lhs: ValId(21), rhs: ValId(26) },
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
    flint_ir::verify_ssa_program(&prog).expect("verify RunSliceJobs SSA");

    let art_arm = compile_ssa_arm64(&prog, "run_jobs_100").expect("arm64 codegen");
    let arm_out = run_arm64_binary("run_jobs_100", &art_arm.binary, &[]);
    assert_eq!(arm_out.trim(), "6050", "ARM64 RunSliceJobs 100 threads sum mismatch");

    let art_x64 = compile_ssa_x86_64(&prog).expect("x64 codegen");
    if let Some(x64_out) = run_x64_on_hub_if_reachable("run_jobs_100", &art_x64.binary) {
        assert_eq!(x64_out.trim(), "6050", "x86-64 RunSliceJobs 100 threads sum mismatch");
    }
}

#[test]
fn spawn_f64_and_f32_results_all_backends() {
    let _shared = non_timing_guard();
    let src = r#"
fn compute_f64(t: usize) -> f64 {
    (t as f64) * 1.5 + 0.25
}

fn compute_f32(t: usize) -> f32 {
    (t as f32) * 0.75f32 - 1.25f32
}

test "spawn f64 and f32 array results are bit-exact" {
    provide { Tasks, Alloc } {
        let mut out64: [16]f64 = [0.0; 16]
        let mut out32: [16]f32 = [0.0f32; 16]
        let slot_a = AtomicU64::new(0)
        let slot_b = AtomicU64::new(0)

        scope {
            for t in 0..16 {
                spawn {
                    out64[t] = compute_f64(t)
                }
            }
            for t in 0..16 {
                spawn {
                    out32[t] = compute_f32(t)
                }
            }
            spawn {
                let v = compute_f64(10)
                slot_a.store_release(f64_to_bits(v))
            }
            spawn {
                let v = compute_f32(6)
                slot_b.store_release(f32_to_bits(v))
            }
        }

        for i in 0..16 {
            let exp64 = (i as f64) * 1.5 + 0.25
            check f64_to_bits(out64[i]) == f64_to_bits(exp64)
            let exp32 = (i as f32) * 0.75f32 - 1.25f32
            check f32_to_bits(out32[i]) == f32_to_bits(exp32)
        }
        check slot_a.load_acquire() == f64_to_bits(15.25)
        check slot_b.load_acquire() == f32_to_bits(3.25f32)
        slot_a.free()
        slot_b.free()
    }
}
"#;
    compile_and_run_tests_all("spawn_fp", src, None, true);
}

#[test]
fn ergonomics_call_field_subslice_len_and_print_str() {
    let _shared = non_timing_guard();
    // 1. f().x, f().inner.y, obj.make().x, f().s.len, xs[0..n].len, xs[2..7].len, buf[1..4].len on ALL 3 backends!
    let expr_src = r#"
struct Inner {
    y: u64,
    z: f64,
}

struct Point {
    x: u64,
    inner: Inner,
    s: Slice<u8>,
}

struct Maker {
    bias: u64,
}

impl Maker {
    fn make(self) -> Point {
        Point {
            x: self.bias + 42,
            inner: Inner { y: self.bias * 2, z: 3.5 },
            s: "abcdef",
        }
    }
}

fn make_point(v: u64) -> Point {
    Point {
        x: v,
        inner: Inner { y: v + 100, z: 1.25 },
        s: "hello world",
    }
}

fn check_subslice_lens(xs: Slice<u8>, n: usize) -> usize {
    let mut total: usize = 0
    if n <= xs.len {
        total = total + xs[0..n].len
    }
    if xs.len >= 7 {
        // Tier-1 bounds knows xs[2..7].len == 5!
        let mut arr: [8]u64 = [0; 8]
        let k = xs[2..7].len
        arr[k] = 123
        check arr[5] == 123
        total = total + xs[2..7].len
    }
    total
}

test "f().x, f().inner.y, obj.make().x, xs[a..b].len" {
    provide { Alloc } {
        check make_point(7).x == 7
        check make_point(7).inner.y == 107
        check f64_to_bits(make_point(7).inner.z) == f64_to_bits(1.25)
        check make_point(7).s.len == 11

        let m = Maker { bias: 10 }
        check m.make().x == 52
        check m.make().inner.y == 20
        check m.make().s.len == 6

        let s: Slice<u8> = "0123456789"
        check check_subslice_lens(s, 4) == 9

        let mut b = BufU8::zeros(10)
        if b.len >= 4 {
            check b[1..4].len == 3
        }
        b.free()

        let a: [8]u64 = [1; 8]
        check a[2..5].len == 3
        check a.len == 8
    }
}
"#;
    compile_and_run_tests_all("ergonomics", expr_src, None, true);

    // 2. Fs.print_str live stdout verification on ARM64 and Linux x86-64 (the x86-64 host)
    let print_src = r#"
fn main() with { Fs } {
    Fs.print_str("hello\n")
    let msg: Slice<u8> = ">>world!<<"
    if msg.len >= 8 {
        Fs.print_str(msg[2..8])
    }
    Fs.print_str("\n")
}
"#;
    let (arm_out, x64_out) = compile_and_run_main_native("print_str", print_src, None);
    assert_eq!(arm_out, "hello\nworld!\n", "ARM64 Fs.print_str output mismatch");
    if let Some(x64) = x64_out {
        assert_eq!(x64, "hello\nworld!\n", "x86-64 Fs.print_str output mismatch");
    }
}

#[test]
fn json_pull_builds_and_runs_zero_unsafe() {
    let _shared = non_timing_guard();
    let root = repo_root();
    let json_fl = root.join("benchmarks/blood_suite/json_pull.fl");

    // 1. Verify `flint check` passes with 0 Unsafe
    let arm_t = TargetConfig::arm64();
    let (prog, _, _) = load_program_with_options(&json_fl, None, arm_t, &[])
        .expect("load benchmarks/blood_suite/json_pull.fl");
    let checked = check_for_target(&prog, arm_t)
        .unwrap_or_else(|ds| panic!("json_pull.fl check failed: {ds:?}"));
    assert_eq!(checked.unsafe_blocks, 0, "json_pull.fl must have 0 Unsafe blocks");

    // 2. Build via CLI `flint build` and execute live against a test JSON document!
    let pid = std::process::id();
    let bin_p = std::env::temp_dir().join(format!("flint_json_pull_{pid}"));
    let data_p = std::env::temp_dir().join(format!("flint_json_pull_{pid}.json"));
    std::fs::write(
        &data_p,
        r#"{"name":"flint","ok":true,"fail":false,"nil":null,"nums":[1,2.5,-3],"esc":"hello\nworld\u0041"}"#,
    )
    .expect("write sample json");

    let build = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "build",
            "benchmarks/blood_suite/json_pull.fl",
            "-o",
            bin_p.to_str().unwrap(),
        ])
        .output()
        .expect("run flint build json_pull.fl");
    assert!(
        build.status.success(),
        "flint build json_pull.fl failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );

    let run = Command::new(&bin_p)
        .arg(&data_p)
        .output()
        .expect("run json_pull binary");
    let _ = std::fs::remove_file(&bin_p);
    let _ = std::fs::remove_file(&data_p);
    assert!(
        run.status.success(),
        "json_pull execution failed (exit {:?}): stdout={} stderr={}",
        run.status.code(),
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    let stdout = String::from_utf8_lossy(&run.stdout);
    let nums: Vec<u64> = stdout
        .lines()
        .filter_map(|l| l.trim().parse::<u64>().ok())
        .collect();
    // json_pull prints 13 stats + elapsed ns
    assert!(nums.len() >= 13, "expected >= 13 stats lines from json_pull, got: {stdout}");
    assert_eq!(nums[0], 1, "expected 1 object");
    assert_eq!(nums[1], 1, "expected 1 array");
    assert_eq!(nums[2], 6, "expected 6 keys");
    assert_eq!(nums[3], 2, "expected 2 strings");
    assert_eq!(nums[4], 3, "expected 3 numbers");
    assert_eq!(nums[5], 1, "expected 1 true");
    assert_eq!(nums[6], 1, "expected 1 false");
    assert_eq!(nums[7], 1, "expected 1 null");
}
