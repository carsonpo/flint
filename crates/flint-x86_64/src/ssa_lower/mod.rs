//! General SSA IR (`SsaProgram`) -> x86-64 compiler, for Linux (ELF64) and Windows (PE32+).
//! Features:
//! - Flat `u64`-bitset backward liveness & loop-weighted interference-coloring register allocator
//!   (`rbx, r12..r15` callee-saved + `rdi, rsi, rdx, rcx, r8..r10` caller-saved + `xmm/ymm/zmm0..12`)
//! - Cycle-safe parallel register moves for SysV AMD64 parameter/call marshaling
//! - Compare-and-branch fusion (`cmp` + `jcc`, `test` + `jz`/`jnz`), fallthrough elimination,
//!   and branchless `cmovcc` for `Select`
//! - Complete IEEE-754 scalar `f32`/`f64` SSE2 lowering
//! - First-class SSE2 `f32x4`/`u8x16`, AVX2+FMA3 `f32x8`/`f64x4`/`u8x32`, and AVX-512 `f32x16`/`f64x8`/`u8x64`
//! - Native Linux x86-64 runtime helpers (`ClockNowNs`, `PrintU64`, `PrintF64`, `ArgvPath`,
//!   `ArgvThreads`, `MmapFile`, `RunSliceJobs`)

mod emit_fn;
mod helpers;
mod runtime;
#[cfg(test)]
mod tests;
mod win_abi;
mod win_runtime;

use crate::elf::Elf64Builder;
use flint_core::pe::Subsystem;
use emit_fn::*;
use helpers::*;
use runtime::*;
use crate::enc::{
    Cc, Label, X64Asm, R10, R11, R12, R13, R14, R15, R8, R9, RAX, RBP, RBX, RCX, RDI, RDX, RSI,
    RSP,
};
use flint_ir::{
    AtomicOrdering, AtomicWidth, BlockId, CAbiArg, CpuFeatureKind, EightbyteClass, FnOptReport,
    SsaBinOp, SsaFBinOp, SsaFCastKind, SsaFCmpOp, SsaFUnaryOp, SsaFn, SsaInst,
    SsaProgram, SsaTy, Terminator, ValId, VecKind,
};
use std::collections::{BTreeMap, BTreeSet};

const CALLEE_SAVED_GPRS: [u8; 5] = [RBX, R12, R13, R14, R15];
const CALLER_SAVED_GPRS: [u8; 7] = [RDI, RSI, RDX, RCX, R8, R9, R10];
const ARG_GPRS: [u8; 6] = [RDI, RSI, RDX, RCX, R8, R9];
const SCRATCH_A: u8 = RAX;
const SCRATCH_B: u8 = R11;

const FP_VEC_REGS: [u8; 13] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
const XMM_SCRATCH_A: u8 = 13;
const XMM_SCRATCH_B: u8 = 14;
const XMM_SCRATCH_C: u8 = 15;

#[derive(Debug, Clone, Default)]
pub struct X64FnCodegenReport {
    pub frame_bytes: u32,
    pub frameless: bool,
    pub is_leaf: bool,
    pub callee_saved_regs: Vec<u8>,
    pub spilled_slots: usize,
    pub spilled_vals: usize,
    pub code_bytes: usize,
    /// Top spilled SSA values: `(hint_or_val_name, source_byte_offset, use_count)`.
    pub spilled_details: Vec<(String, u32, usize)>,
    /// Sorted `(fn_relative_byte_offset, source_byte_offset)` pairs for line-level `flint profile`.
    pub pc_span_map: Vec<(u32, u32)>,
    /// Per-loop codegen cost, live register pressure, and hazard diagnostics.
    pub loops: Vec<flint_ir::LoopCodegenDiag>,
}

pub struct X64Artifact {
    pub binary: Vec<u8>,
    pub code_bytes: usize,
    pub imports: Vec<String>,
    pub fn_codegen: BTreeMap<String, X64FnCodegenReport>,
}

/// The exact `a * b + c` for one type of operand, by the C library.
#[derive(Clone, Copy)]
struct FmaLabels {
    f32x1: Label,
    f64x1: Label,
    f32x4: Label,
    f64x2: Label,
    /// A `.o` file and a Windows program have no writable slot for the flag, so they always call the
    /// C library.
    has_flag: bool,
}

impl FmaLabels {
    fn new(a: &mut X64Asm, has_flag: bool) -> Self {
        FmaLabels {
            f32x1: a.new_label("__flint_x64_fma_f32"),
            f64x1: a.new_label("__flint_x64_fma_f64"),
            f32x4: a.new_label("__flint_x64_fma_f32x4"),
            f64x2: a.new_label("__flint_x64_fma_f64x2"),
            has_flag,
        }
    }

    /// Only the helpers that the code calls.
    fn emit(self, a: &mut X64Asm, used: [bool; 4], cpu_features: Label) {
        let flag = self.has_flag.then_some(cpu_features);
        let all = [(self.f32x1, 1, true), (self.f64x1, 1, false), (self.f32x4, 4, true), (self.f64x2, 2, false)];
        for ((lbl, lanes, is_f32), used) in all.into_iter().zip(used) {
            if used {
                emit_fma_slow(a, lbl, lanes, is_f32, flag);
            }
        }
    }
}

/// Records the fused multiply-add helper that `inst` needs.
fn note_fma(inst: &SsaInst, used: &mut [bool; 4]) {
    match inst {
        SsaInst::FMadd { ty: SsaTy::F32, .. } => used[0] = true,
        SsaInst::FMadd { .. } => used[1] = true,
        SsaInst::VecFma { kind: VecKind::F32x4, .. } => used[2] = true,
        SsaInst::VecFma { kind: VecKind::F64x2, .. } => used[3] = true,
        _ => {}
    }
}

struct RuntimeLabels<'a> {
    clock_now_ns: Label,
    print_u64: Label,
    print_f64: Label,
    print_str: Label,
    spawn_thread: Label,
    mmap_file: Label,
    parse_threads: Label,
    cpu_features: Label,
    /// Helpers for a fused multiply-add when the CPU has no FMA3 instructions.
    fma: FmaLabels,
    run_jobs: &'a BTreeMap<String, (Label, Label)>,
    import_syms: &'a BTreeMap<String, String>,
    win: win_runtime::WinLabels,
}

impl RuntimeLabels<'_> {
    fn import_name<'s>(&'s self, callee: &'s str) -> &'s str {
        self.import_syms.get(callee).map(String::as_str).unwrap_or(callee)
    }

    /// The code of a callee that follows Flint's own calling convention.
    fn flint_callee(&self, fn_labels: &BTreeMap<String, Label>, callee: &str) -> Option<Label> {
        fn_labels.get(callee).copied().or_else(|| self.win.by_name(self.import_name(callee)))
    }

    /// The callee of an instruction that calls C code on Windows.
    fn win_c_callee<'s>(
        &'s self,
        fn_labels: &BTreeMap<String, Label>,
        inst: &'s SsaInst,
    ) -> Option<win_abi::WinCallee<'s>> {
        match inst {
            SsaInst::Call { callee, .. } if self.flint_callee(fn_labels, callee).is_none() => {
                Some(win_abi::WinCallee::Import(self.import_name(callee)))
            }
            SsaInst::CallC { callee, .. } => Some(match fn_labels.get(callee) {
                Some(&l) => win_abi::WinCallee::Label(l),
                None => win_abi::WinCallee::Import(self.import_name(callee)),
            }),
            SsaInst::CallIndirect { fn_ptr, .. } | SsaInst::CallIndirectC { fn_ptr, .. } => {
                Some(win_abi::WinCallee::Pointer(*fn_ptr))
            }
            _ => None,
        }
    }
}

fn is_callee_saved_gpr(r: u8) -> bool {
    matches!(r, RBX | R12 | R13 | R14 | R15)
}

fn is_fp_or_vec(ty: SsaTy) -> bool {
    matches!(
        ty,
        SsaTy::F32 | SsaTy::F64 | SsaTy::V128 | SsaTy::V256 | SsaTy::V512
    )
}

fn ty_size_align(ty: SsaTy) -> (i32, i32) {
    match ty {
        SsaTy::V512 => (64, 64),
        SsaTy::V256 => (32, 32),
        SsaTy::V128 => (16, 16),
        SsaTy::F32 | SsaTy::F64 | SsaTy::I64 | SsaTy::Ptr | SsaTy::Void => (8, 8),
    }
}

fn is_call_like(inst: &SsaInst) -> bool {
    matches!(
        inst,
        SsaInst::Call { .. }
            | SsaInst::CallIndirect { .. }
            | SsaInst::CallC { .. }
            | SsaInst::CallIndirectC { .. }
            | SsaInst::Alloc { .. }
            | SsaInst::AllocZero { .. }
            | SsaInst::MemCopy { .. }
            | SsaInst::MemSet { .. }
            | SsaInst::Free { .. }
            | SsaInst::ClockNowNs { .. }
            | SsaInst::PrintU64 { .. }
            | SsaInst::PrintF64 { .. }
            | SsaInst::PrintStr { .. }
            | SsaInst::ArgvThreads { .. }
            | SsaInst::MmapFile { .. }
            | SsaInst::RunSliceJobs { .. }
            | SsaInst::SpawnThread { .. }
            | SsaInst::JoinThread { .. }
            | SsaInst::CpuFeature { .. }
    )
}

fn cmp_op_to_cc(op: SsaBinOp) -> Option<Cc> {
    match op {
        SsaBinOp::Eq => Some(Cc::E),
        SsaBinOp::Ne => Some(Cc::Ne),
        SsaBinOp::Lt => Some(Cc::B),
        SsaBinOp::Le => Some(Cc::Be),
        SsaBinOp::Gt => Some(Cc::A),
        SsaBinOp::Ge => Some(Cc::Ae),
        SsaBinOp::SLt => Some(Cc::L),
        SsaBinOp::SLe => Some(Cc::Le),
        SsaBinOp::SGt => Some(Cc::G),
        SsaBinOp::SGe => Some(Cc::Ge),
        _ => None,
    }
}

fn fn_uses_ymm_or_zmm(f: &SsaFn) -> bool {
    if f.slots
        .iter()
        .any(|t| matches!(t, SsaTy::V256 | SsaTy::V512))
    {
        return true;
    }
    if matches!(f.ret, SsaTy::V256 | SsaTy::V512) {
        return true;
    }
    for blk in &f.blocks {
        if blk
            .params
            .iter()
            .any(|(_, t)| matches!(t, SsaTy::V256 | SsaTy::V512))
        {
            return true;
        }
        for inst in &blk.insts {
            if let Some((_, ty)) = inst.dst() {
                if matches!(ty, SsaTy::V256 | SsaTy::V512) {
                    return true;
                }
            }
            match inst {
                SsaInst::VecSplat { kind, .. }
                | SsaInst::VecLoad { kind, .. }
                | SsaInst::VecStore { kind, .. }
                | SsaInst::VecBinOp { kind, .. }
                | SsaInst::VecFma { kind, .. }
                | SsaInst::VecHsum { kind, .. }
                | SsaInst::VecCountEq { kind, .. }
                | SsaInst::VecEqMask { kind, .. }
                | SsaInst::VecMoveMask { kind, .. }
                | SsaInst::VecAnyNonzero { kind, .. }
                    if !matches!(
                        kind,
                        VecKind::F32x4 | VecKind::F64x2 | VecKind::U8x16 | VecKind::I16x8
                    ) =>
                {
                    return true;
                }
                _ => {}
            }
        }
    }
    false
}

/// Emit cycle-safe parallel GPR moves `(dst, src)` using `SCRATCH_B` (`R11`) to break cycles.
/// Fails loudly at compile time if two moves write the same destination register.
fn emit_parallel_gpr_moves(a: &mut X64Asm, moves: &[(u8, u8)]) -> Result<(), String> {
    let mut seen_dst: u16 = 0;
    for &(d, _) in moves {
        if d >= 16 {
            return Err(format!(
                "internal codegen error: invalid x86-64 GPR destination r{d} in parallel move {moves:?}"
            ));
        }
        let bit = 1u16 << d;
        if (seen_dst & bit) != 0 {
            return Err(format!(
                "internal codegen error: duplicate x86-64 GPR destination r{d} in parallel move {moves:?}"
            ));
        }
        seen_dst |= bit;
    }
    let mut pending: Vec<(u8, u8)> = moves.iter().copied().filter(|&(d, s)| d != s).collect();
    while !pending.is_empty() {
        if let Some(pos) = pending
            .iter()
            .position(|&(d, _)| !pending.iter().any(|&(_, s)| s == d))
        {
            let (d, s) = pending.swap_remove(pos);
            a.mov_reg(d, s);
        } else {
            let (_, s0) = pending[0];
            a.mov_reg(SCRATCH_B, s0);
            for m in &mut pending {
                if m.1 == s0 {
                    m.1 = SCRATCH_B;
                }
            }
        }
    }
    Ok(())
}

/// Emit cycle-safe parallel vector/FP register moves `(dst, src, ty)` using `XMM_SCRATCH_C` (`15`).
/// Fails loudly at compile time if two moves write the same destination register.
fn emit_parallel_vec_moves(a: &mut X64Asm, moves: &[(u8, u8, SsaTy)]) -> Result<(), String> {
    let mut seen_dst: u32 = 0;
    for &(d, _, _) in moves {
        if d >= 32 {
            return Err(format!(
                "internal codegen error: invalid x86-64 vector destination xmm{d} in parallel move {moves:?}"
            ));
        }
        let bit = 1u32 << d;
        if (seen_dst & bit) != 0 {
            return Err(format!(
                "internal codegen error: duplicate x86-64 vector destination xmm{d} in parallel move {moves:?}"
            ));
        }
        seen_dst |= bit;
    }
    let mut pending: Vec<(u8, u8, SsaTy)> = moves
        .iter()
        .copied()
        .filter(|&(d, s, _)| d != s)
        .collect();
    let emit_mv = |a: &mut X64Asm, d: u8, s: u8, ty: SsaTy| match ty {
        SsaTy::V512 => a.vmovups_z_z(d, s),
        SsaTy::V256 => a.vmovups_y_y(d, s),
        _ => a.movaps_x_x(d, s),
    };
    while !pending.is_empty() {
        if let Some(pos) = pending
            .iter()
            .position(|&(d, _, _)| !pending.iter().any(|&(_, s, _)| s == d))
        {
            let (d, s, ty) = pending.swap_remove(pos);
            emit_mv(a, d, s, ty);
        } else {
            let (_, s0, ty0) = pending[0];
            emit_mv(a, XMM_SCRATCH_C, s0, ty0);
            for m in &mut pending {
                if m.1 == s0 {
                    m.1 = XMM_SCRATCH_C;
                }
            }
        }
    }
    Ok(())
}

/// Resolve Flint `@link(lib = "...")` directives into deduplicated Linux ELF `DT_NEEDED` names
/// (macOS `@link(framework = ...)` directives are cleanly ignored on Linux).
/// The libraries of the program, and `libm` if a helper calls it.
fn linux_so_libs(links: &[flint_ir::SsaLink], imports: &[String]) -> Vec<String> {
    let mut libs = flint_ir::ssa::linux_so_names(links);
    let libm = "libm.so.6".to_string();
    if imports.iter().any(|i| i == "fma" || i == "fmaf") && !libs.contains(&libm) {
        libs.push(libm);
    }
    libs
}

/// The name that each `extern fn` has in the assembler.
fn import_syms(prog: &SsaProgram, windows: bool) -> BTreeMap<String, String> {
    prog.imports
        .iter()
        .map(|imp| {
            let sym = if windows {
                crate::win_libs::import_key(imp, &prog.links)
            } else {
                imp.import_name.clone()
            };
            (imp.name.clone(), sym)
        })
        .collect()
}

fn emit_linux_start(
    a: &mut X64Asm,
    prog: &SsaProgram,
    start_lbl: Label,
    main_lbl: Label,
    main_ret: SsaTy,
    rt: &RuntimeLabels<'_>,
) {
    // Linux ELF64 `_start`: pass (argc, argv) to `main`, print returned scalar (matching ARM64), exit 0
    a.bind(start_lbl);
    a.xor_reg(RBP, RBP);
    a.load_mem64(RDI, RSP, 0); // argc
    a.mov_reg(RSI, RSP);
    a.add_imm32(RSI, 8); // argv
    a.and_imm32(RSP, -16);
    a.call_label(main_lbl);
    if prog.http_server.is_none() {
        match main_ret {
            SsaTy::I64 => {
                a.mov_reg(RDI, RAX);
                a.call_label(rt.print_u64);
            }
            SsaTy::F64 => {
                a.call_label(rt.print_f64);
            }
            SsaTy::F32 => {
                a.cvtss2sd(0, 0);
                a.call_label(rt.print_f64);
            }
            _ => {}
        }
    }
    a.xor_reg(RDI, RDI);
    a.mov_imm64(RAX, 60); // SYS_exit(0)
    a.syscall();
}

/// Compile for Linux: a dynamic ELF64 executable.
pub fn compile_ssa_x86_64(prog: &SsaProgram) -> Result<X64Artifact, String> {
    compile_exe(prog, None)
}

/// Compile for Windows: a PE32+ executable.
pub fn compile_ssa_x86_64_windows(
    prog: &SsaProgram,
    subsystem: Subsystem,
) -> Result<X64Artifact, String> {
    compile_exe(prog, Some(subsystem))
}

fn compile_exe(prog: &SsaProgram, windows: Option<Subsystem>) -> Result<X64Artifact, String> {
    if windows.is_some() && prog.http_server.is_some() {
        return Err("`@http_server` programs are made for `arm64` and `x86_64-linux`".to_string());
    }
    let mut a = X64Asm::new();
    a.windows = windows.is_some();

    // Reachability pruning from `main` (or HTTP server handler)
    let fn_by_name: BTreeMap<&str, &SsaFn> =
        prog.funcs.iter().map(|f| (f.name.as_str(), f)).collect();
    let root_name = prog
        .http_server
        .as_ref()
        .map(|s| s.handler_fn.clone())
        .unwrap_or_else(|| "main".to_string());
    let mut reachable: BTreeSet<String> = BTreeSet::new();
    let mut worklist = vec![root_name];
    while let Some(name) = worklist.pop() {
        if !reachable.insert(name.clone()) {
            continue;
        }
        if let Some(f) = fn_by_name.get(name.as_str()) {
            for blk in &f.blocks {
                for inst in &blk.insts {
                    match inst {
                        SsaInst::Call { callee, .. }
                        | SsaInst::CallC { callee, .. }
                        | SsaInst::FnAddr { callee, .. }
                        | SsaInst::RunSliceJobs { callee, .. }
                        | SsaInst::SpawnThread { callee, .. } => {
                            if fn_by_name.contains_key(callee.as_str()) {
                                worklist.push(callee.clone());
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    let mut fn_labels: BTreeMap<String, Label> = BTreeMap::new();
    let mut needs_clock_helper = false;
    let mut needs_print_u64 = false;
    let mut needs_print_f64 = false;
    let mut needs_print_str = false;
    let mut needs_spawn_thread = false;
    let mut needs_mmap_helper = false;
    let mut needs_threads_helper = false;
    let mut needs_cpu_features = false;
    let mut uses_fma = [false; 4];
    let mut run_jobs_callees: BTreeMap<String, (Label, Label)> = BTreeMap::new();

    for f in &prog.funcs {
        if reachable.contains(&f.name) {
            let lbl = a.new_label(&f.name);
            a.add_symbol(&f.name, lbl);
            fn_labels.insert(f.name.clone(), lbl);
            for blk in &f.blocks {
                for inst in &blk.insts {
                    note_fma(inst, &mut uses_fma);
                    match inst {
                        SsaInst::ClockNowNs { .. } => needs_clock_helper = true,
                        SsaInst::PrintU64 { .. } => needs_print_u64 = true,
                        SsaInst::PrintF64 { .. } => needs_print_f64 = true,
                        SsaInst::PrintStr { .. } => needs_print_str = true,
                        SsaInst::SpawnThread { .. } => needs_spawn_thread = true,
                        SsaInst::MmapFile { .. } => needs_mmap_helper = true,
                        SsaInst::ArgvThreads { .. } => needs_threads_helper = true,
                        SsaInst::CpuFeature { .. } => needs_cpu_features = true,
                        SsaInst::RunSliceJobs { callee, .. } => {
                            run_jobs_callees.entry(callee.clone()).or_insert_with(|| {
                                let r_lbl = a.new_label(format!("__flint_x64_run_jobs_{callee}"));
                                let t_lbl = a.new_label(format!("__flint_x64_tramp_{callee}"));
                                a.add_symbol(format!("__flint_x64_run_jobs_{callee}"), r_lbl);
                                a.add_symbol(format!("__flint_x64_tramp_{callee}"), t_lbl);
                                (r_lbl, t_lbl)
                            });
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    let start_lbl = a.new_label("_start");
    a.add_symbol("_start", start_lbl);
    let main_lbl = if prog.http_server.is_some() {
        let lbl = a.new_label("main");
        a.add_symbol("main", lbl);
        lbl
    } else {
        *fn_labels
            .get("main")
            .ok_or_else(|| "x86-64 build requires `fn main()`".to_string())?
    };

    let clock_now_ns_lbl = a.new_label("__flint_x64_clock_now_ns");
    let print_u64_lbl = a.new_label("__flint_x64_print_u64");
    let print_f64_lbl = a.new_label("__flint_x64_print_f64");
    let print_str_lbl = a.new_label("__flint_x64_print_str");
    let spawn_thread_lbl = a.new_label("__flint_x64_spawn_thread");
    let mmap_file_lbl = a.new_label("__flint_x64_mmap_file");
    let parse_threads_lbl = a.new_label("__flint_x64_parse_threads");
    let cpu_features_lbl = a.new_label("__flint_x64_cpu_features");
    let fma = FmaLabels::new(&mut a, windows.is_none());
    if needs_clock_helper {
        a.add_symbol("__flint_x64_clock_now_ns", clock_now_ns_lbl);
    }
    if needs_print_u64 {
        a.add_symbol("__flint_x64_print_u64", print_u64_lbl);
    }
    if needs_print_f64 {
        a.add_symbol("__flint_x64_print_f64", print_f64_lbl);
    }
    if needs_print_str {
        a.add_symbol("__flint_x64_print_str", print_str_lbl);
    }
    if needs_spawn_thread {
        a.add_symbol("__flint_x64_spawn_thread", spawn_thread_lbl);
    }
    if needs_mmap_helper {
        a.add_symbol("__flint_x64_mmap_file", mmap_file_lbl);
    }
    if needs_threads_helper {
        a.add_symbol("__flint_x64_parse_threads", parse_threads_lbl);
    }
    needs_cpu_features |= fma.has_flag && uses_fma.contains(&true);
    if needs_cpu_features {
        a.add_symbol("__flint_x64_cpu_features", cpu_features_lbl);
    }

    let main_ret = prog
        .funcs
        .iter()
        .find(|f| f.name == "main")
        .map(|f| f.ret)
        .unwrap_or(SsaTy::Void);
    if prog.http_server.is_none() {
        if main_ret == SsaTy::I64 {
            needs_print_u64 = true;
        } else if matches!(main_ret, SsaTy::F32 | SsaTy::F64) {
            needs_print_f64 = true;
        }
    }

    let win = win_runtime::WinLabels::new(&mut a);
    let import_syms = import_syms(prog, a.windows);
    let rt = RuntimeLabels {
        clock_now_ns: clock_now_ns_lbl,
        print_u64: print_u64_lbl,
        print_f64: print_f64_lbl,
        print_str: print_str_lbl,
        spawn_thread: spawn_thread_lbl,
        mmap_file: mmap_file_lbl,
        parse_threads: parse_threads_lbl,
        cpu_features: cpu_features_lbl,
        fma,
        run_jobs: &run_jobs_callees,
        import_syms: &import_syms,
        win,
    };

    if a.windows {
        let needs_argv = prog.funcs.iter().filter(|f| reachable.contains(&f.name)).any(|f| {
            f.blocks.iter().flat_map(|b| &b.insts).any(|i| {
                matches!(i, SsaInst::ArgvPath { .. } | SsaInst::ArgvThreads { .. })
            })
        });
        win_runtime::emit_start(&mut a, start_lbl, &rt, main_lbl, main_ret, needs_argv);
    } else {
        emit_linux_start(&mut a, prog, start_lbl, main_lbl, main_ret, &rt);
    }

    if let Some(http) = &prog.http_server {
        let handler_lbl = *fn_labels
            .get(&http.handler_fn)
            .ok_or_else(|| format!("missing HTTP handler `{}`", http.handler_fn))?;
        crate::http_cuda::emit_http_cuda_main_x64(
            &mut a,
            main_lbl,
            handler_lbl,
            http.default_port,
            &http.cubin_path,
            &http.entry_name,
        );
    }

    let mut str_offs: Vec<usize> = Vec::with_capacity(prog.rodata_strs.len());
    for s in &prog.rodata_strs {
        let mut b = s.clone();
        b.push(0);
        str_offs.push(a.add_rodata(&b));
    }

    let reachable_fns: Vec<&SsaFn> = prog
        .funcs
        .iter()
        .filter(|f| reachable.contains(&f.name))
        .collect();
    let threads = if reachable_fns.len() >= 64 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 8)
    } else {
        1
    };
    let mut fn_codegen: BTreeMap<String, X64FnCodegenReport> = BTreeMap::new();
    if threads <= 1 {
        for f in reachable_fns {
            let rep = emit_ssa_fn(&mut a, f, prog.fn_reports.get(&f.name), &fn_labels, &str_offs, &rt)?;
            fn_codegen.insert(f.name.clone(), rep);
        }
    } else {
        let global_label_count = a.label_count();
        let chunk_size = reachable_fns.len().div_ceil(threads);
        let template = a.new_chunk();
        type X64ChunkOut = (X64Asm, Vec<(String, X64FnCodegenReport)>);
        let parts: Vec<Result<X64ChunkOut, String>> =
            std::thread::scope(|s| {
                let handles: Vec<_> = reachable_fns
                    .chunks(chunk_size)
                    .map(|chunk| {
                        let mut local_a = template.clone();
                        let fn_labels_ref = &fn_labels;
                        let str_offs_ref = &str_offs;
                        let rt_ref = &rt;
                        let reports_ref = &prog.fn_reports;
                        s.spawn(move || {
                            let mut reps = Vec::with_capacity(chunk.len());
                            for f in chunk {
                                let rep = emit_ssa_fn(
                                    &mut local_a,
                                    f,
                                    reports_ref.get(&f.name),
                                    fn_labels_ref,
                                    str_offs_ref,
                                    rt_ref,
                                )?;
                                reps.push((f.name.clone(), rep));
                            }
                            Ok((local_a, reps))
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
        for part in parts {
            let (chunk_a, reps) = part?;
            a.merge_chunk(chunk_a, global_label_count);
            for (name, rep) in reps {
                fn_codegen.insert(name, rep);
            }
        }
    }

    if a.windows {
        fma.emit(&mut a, uses_fma, cpu_features_lbl);
        let jobs: Vec<(Label, Label, Label, bool)> = run_jobs_callees
            .iter()
            .map(|(callee, &(runner, entry))| {
                let is_c = fn_by_name[callee.as_str()].c_abi.is_some();
                (runner, entry, fn_labels[callee], is_c)
            })
            .collect();
        win_runtime::emit_used(&mut a, &rt, &jobs);
    } else {
        if needs_clock_helper {
            emit_clock_now_ns(&mut a, clock_now_ns_lbl);
        }
        if needs_print_u64 {
            emit_print_u64(&mut a, print_u64_lbl);
        }
        if needs_print_f64 {
            emit_print_f64(&mut a, print_f64_lbl);
        }
        if needs_print_str {
            emit_print_str(&mut a, print_str_lbl);
        }
        if needs_spawn_thread {
            emit_spawn_thread(&mut a, spawn_thread_lbl);
        }
        if needs_mmap_helper {
            emit_mmap_file(&mut a, mmap_file_lbl);
        }
        if needs_threads_helper {
            emit_parse_threads(&mut a, parse_threads_lbl);
        }
        if needs_cpu_features {
            emit_cpu_features(&mut a, cpu_features_lbl);
        }
        fma.emit(&mut a, uses_fma, cpu_features_lbl);
        for (callee, (runner_lbl, tramp_lbl)) in &run_jobs_callees {
            let callee_lbl = fn_labels[callee];
            emit_run_slice_jobs(&mut a, *runner_lbl, *tramp_lbl, callee_lbl);
        }
    }

    let code_bytes = a.code.len();
    let imports = a.imports.clone();
    let binary = match windows {
        Some(subsystem) => crate::pe::build_exe(a, start_lbl, subsystem)?,
        None => {
            let extra_libs = linux_so_libs(&prog.links, &imports);
            Elf64Builder::build_with_links(a, start_lbl, &extra_libs).map_err(|e| e.0)?
        }
    };

    Ok(X64Artifact {
        binary,
        code_bytes,
        imports,
        fn_codegen,
    })
}

#[derive(Debug, Clone)]
pub struct X64ObjectArtifact {
    pub object: Vec<u8>,
    pub code_bytes: usize,
    /// Exported ELF64 global symbol names (e.g. `"my_fn"`).
    pub exported_syms: Vec<String>,
    pub imports: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct X64SoArtifact {
    pub so: Vec<u8>,
    pub code_bytes: usize,
    /// Exported ELF64 global symbol names (e.g. `"my_fn"`).
    pub exported_syms: Vec<String>,
    pub imports: Vec<String>,
}

fn assemble_ssa_x86_64_exports(
    prog: &SsaProgram,
    is_object: bool,
) -> Result<(X64Asm, Vec<(String, Label)>), String> {
    let mut a = X64Asm::new();
    let fn_by_name: BTreeMap<&str, &SsaFn> =
        prog.funcs.iter().map(|f| (f.name.as_str(), f)).collect();

    let mut worklist: Vec<String> = Vec::new();
    let mut export_roots: Vec<(String, String)> = Vec::new();
    for f in &prog.funcs {
        if let Some(ref ename) = f.export_name {
            worklist.push(f.name.clone());
            export_roots.push((f.name.clone(), ename.clone()));
        }
    }
    if export_roots.is_empty() {
        return Err("library build requires at least one `@export fn`".to_string());
    }

    let mut reachable: BTreeSet<String> = BTreeSet::new();
    while let Some(name) = worklist.pop() {
        if !reachable.insert(name.clone()) {
            continue;
        }
        if let Some(f) = fn_by_name.get(name.as_str()) {
            for blk in &f.blocks {
                for inst in &blk.insts {
                    match inst {
                        SsaInst::Call { callee, .. }
                        | SsaInst::CallC { callee, .. }
                        | SsaInst::FnAddr { callee, .. }
                        | SsaInst::RunSliceJobs { callee, .. }
                        | SsaInst::SpawnThread { callee, .. } => {
                            if fn_by_name.contains_key(callee.as_str()) {
                                worklist.push(callee.clone());
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    let mut fn_labels: BTreeMap<String, Label> = BTreeMap::new();
    let mut needs_clock_helper = false;
    let mut needs_print_u64 = false;
    let mut needs_print_f64 = false;
    let mut needs_print_str = false;
    let mut needs_spawn_thread = false;
    let mut needs_mmap_helper = false;
    let mut needs_threads_helper = false;
    let mut needs_cpu_features = false;
    let mut uses_fma = [false; 4];
    let mut run_jobs_callees: BTreeMap<String, (Label, Label)> = BTreeMap::new();

    for f in &prog.funcs {
        if reachable.contains(&f.name) {
            let lbl = a.new_label(&f.name);
            a.add_symbol(&f.name, lbl);
            fn_labels.insert(f.name.clone(), lbl);
            for blk in &f.blocks {
                for inst in &blk.insts {
                    note_fma(inst, &mut uses_fma);
                    match inst {
                        SsaInst::ClockNowNs { .. } => needs_clock_helper = true,
                        SsaInst::PrintU64 { .. } => needs_print_u64 = true,
                        SsaInst::PrintF64 { .. } => needs_print_f64 = true,
                        SsaInst::PrintStr { .. } => needs_print_str = true,
                        SsaInst::SpawnThread { .. } => needs_spawn_thread = true,
                        SsaInst::MmapFile { .. } => needs_mmap_helper = true,
                        SsaInst::ArgvThreads { .. } => needs_threads_helper = true,
                        SsaInst::CpuFeature { .. } => needs_cpu_features = true,
                        SsaInst::RunSliceJobs { callee, .. } => {
                            run_jobs_callees.entry(callee.clone()).or_insert_with(|| {
                                (
                                    a.new_label(format!("__flint_x64_run_jobs_{callee}")),
                                    a.new_label(format!("__flint_x64_tramp_{callee}")),
                                )
                            });
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    let clock_now_ns_lbl = a.new_label("__flint_x64_clock_now_ns");
    let print_u64_lbl = a.new_label("__flint_x64_print_u64");
    let print_f64_lbl = a.new_label("__flint_x64_print_f64");
    let print_str_lbl = a.new_label("__flint_x64_print_str");
    let spawn_thread_lbl = a.new_label("__flint_x64_spawn_thread");
    let mmap_file_lbl = a.new_label("__flint_x64_mmap_file");
    let parse_threads_lbl = a.new_label("__flint_x64_parse_threads");
    let cpu_features_lbl = a.new_label("__flint_x64_cpu_features");
    let fma = FmaLabels::new(&mut a, !is_object);
    if needs_clock_helper {
        a.add_symbol("__flint_x64_clock_now_ns", clock_now_ns_lbl);
    }
    if needs_print_u64 {
        a.add_symbol("__flint_x64_print_u64", print_u64_lbl);
    }
    if needs_print_f64 {
        a.add_symbol("__flint_x64_print_f64", print_f64_lbl);
    }
    if needs_print_str {
        a.add_symbol("__flint_x64_print_str", print_str_lbl);
    }
    if needs_spawn_thread {
        a.add_symbol("__flint_x64_spawn_thread", spawn_thread_lbl);
    }
    if needs_mmap_helper {
        a.add_symbol("__flint_x64_mmap_file", mmap_file_lbl);
    }
    if needs_threads_helper {
        a.add_symbol("__flint_x64_parse_threads", parse_threads_lbl);
    }
    needs_cpu_features |= fma.has_flag && uses_fma.contains(&true);
    if needs_cpu_features {
        a.add_symbol("__flint_x64_cpu_features", cpu_features_lbl);
    }

    let mut str_offs: Vec<usize> = Vec::with_capacity(prog.rodata_strs.len());
    for s in &prog.rodata_strs {
        let mut b = s.clone();
        b.push(0);
        str_offs.push(a.add_rodata(&b));
    }

    let import_syms = import_syms(prog, false);
    let rt = RuntimeLabels {
        clock_now_ns: clock_now_ns_lbl,
        print_u64: print_u64_lbl,
        print_f64: print_f64_lbl,
        print_str: print_str_lbl,
        spawn_thread: spawn_thread_lbl,
        mmap_file: mmap_file_lbl,
        parse_threads: parse_threads_lbl,
        cpu_features: cpu_features_lbl,
        fma,
        run_jobs: &run_jobs_callees,
        import_syms: &import_syms,
        win: win_runtime::WinLabels::new(&mut a),
    };

    for f in &prog.funcs {
        if reachable.contains(&f.name) {
            let _ = emit_ssa_fn(&mut a, f, prog.fn_reports.get(&f.name), &fn_labels, &str_offs, &rt)?;
        }
    }

    if needs_clock_helper {
        emit_clock_now_ns(&mut a, clock_now_ns_lbl);
    }
    if needs_print_u64 {
        emit_print_u64(&mut a, print_u64_lbl);
    }
    if needs_print_f64 {
        emit_print_f64(&mut a, print_f64_lbl);
    }
    if needs_print_str {
        emit_print_str(&mut a, print_str_lbl);
    }
    if needs_spawn_thread {
        emit_spawn_thread(&mut a, spawn_thread_lbl);
    }
    if needs_mmap_helper {
        emit_mmap_file(&mut a, mmap_file_lbl);
    }
    if needs_threads_helper {
        emit_parse_threads(&mut a, parse_threads_lbl);
    }
    if needs_cpu_features {
        emit_cpu_features(&mut a, cpu_features_lbl);
    }
    fma.emit(&mut a, uses_fma, cpu_features_lbl);
    for (callee, (runner_lbl, tramp_lbl)) in &run_jobs_callees {
        let callee_lbl = fn_labels[callee];
        emit_run_slice_jobs(&mut a, *runner_lbl, *tramp_lbl, callee_lbl);
    }

    let exports: Vec<(String, Label)> = export_roots
        .iter()
        .map(|(fname, ename)| (ename.clone(), fn_labels[fname]))
        .collect();
    Ok((a, exports))
}

/// Compile all `@export fn` symbols and their reachable dependencies into a relocatable
/// Linux x86-64 ELF64 object file (`ET_REL`, `.o`) with local-scoped internal helpers.
pub fn compile_ssa_x86_64_object(prog: &SsaProgram) -> Result<X64ObjectArtifact, String> {
    let (a, exports) = assemble_ssa_x86_64_exports(prog, true)?;
    let exported_syms: Vec<String> = exports.iter().map(|(ename, _)| ename.clone()).collect();
    let code_bytes = a.code.len();
    let imports = a.imports.clone();
    let object = Elf64Builder::build_object(a, &exports).map_err(|e| e.0)?;

    Ok(X64ObjectArtifact {
        object,
        code_bytes,
        exported_syms,
        imports,
    })
}

/// Compile all `@export fn` symbols and their reachable dependencies into a self-contained
/// Linux x86-64 ELF64 shared object (`ET_DYN`, `.so`) loadable via `dlopen` / `ctypes.CDLL`.
pub fn compile_ssa_x86_64_so(prog: &SsaProgram, soname: &str) -> Result<X64SoArtifact, String> {
    let (a, exports) = assemble_ssa_x86_64_exports(prog, false)?;
    let exported_syms: Vec<String> = exports.iter().map(|(ename, _)| ename.clone()).collect();
    let code_bytes = a.code.len();
    let imports = a.imports.clone();
    let extra_libs = linux_so_libs(&prog.links, &imports);
    let so = Elf64Builder::build_so_with_links(a, &exports, soname, &extra_libs).map_err(|e| e.0)?;

    Ok(X64SoArtifact {
        so,
        code_bytes,
        exported_syms,
        imports,
    })
}

#[derive(Debug, Clone, Copy)]
enum ValHome {
    /// Held in a physical GPR (`I64` / `Ptr`).
    Reg(u8),
    /// Held in a physical XMM/YMM/ZMM register (`F32` / `F64` / `V128` / `V256` / `V512`).
    FReg(u8),
    /// Compile-time 64-bit integer constant.
    Imm(u64),
    /// Stack frame slot `[rbp + disp]` (`disp < 0`).
    Stack(i32),
    /// Symbolic alias to spilled `SlotId(si)` (resolved to `ValHome::Stack(slot_stack_off[si])` in Step 6).
    SlotStack(usize),
}

/// CFG cleanup for x86-64: thread empty jumps, coalesce single-predecessor blocks,
/// sink cold early returns after hot loop/branch blocks, and compact block IDs densely.
fn simplify_x64_cfg(orig: &SsaFn) -> SsaFn {
    if orig.blocks.len() <= 1 {
        return orig.clone();
    }
    let mut blocks = orig.blocks.clone();
    let n = blocks.len();

    let resolve_empty = |mut tid: usize, blks: &[flint_ir::SsaBlock]| -> usize {
        for _ in 0..8 {
            if blks[tid].insts.is_empty() && blks[tid].params.is_empty() {
                if let Terminator::Jump { target, args } = &blks[tid].term {
                    if args.is_empty() && target.0 as usize != tid {
                        tid = target.0 as usize;
                        continue;
                    }
                }
            }
            break;
        }
        tid
    };
    let mut fwd = vec![0usize; n];
    for (bi, slot) in fwd.iter_mut().enumerate() {
        *slot = resolve_empty(bi, &blocks);
    }
    for blk in &mut blocks {
        match &mut blk.term {
            Terminator::Jump { target, args } if args.is_empty() => {
                *target = BlockId(fwd[target.0 as usize] as u32);
            }
            Terminator::Branch {
                then_bb,
                then_args,
                else_bb,
                else_args,
                ..
            } => {
                if then_args.is_empty() {
                    *then_bb = BlockId(fwd[then_bb.0 as usize] as u32);
                }
                if else_args.is_empty() {
                    *else_bb = BlockId(fwd[else_bb.0 as usize] as u32);
                }
            }
            _ => {}
        }
    }

    let mut reach = vec![false; n];
    let mut stack = vec![0usize];
    while let Some(bi) = stack.pop() {
        if reach[bi] {
            continue;
        }
        reach[bi] = true;
        match &blocks[bi].term {
            Terminator::Jump { target, .. } => stack.push(target.0 as usize),
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                stack.push(then_bb.0 as usize);
                stack.push(else_bb.0 as usize);
            }
            Terminator::Return(_) => {}
        }
    }

    loop {
        let mut pred_cnt = vec![0usize; n];
        for bi in 0..n {
            if !reach[bi] {
                continue;
            }
            match &blocks[bi].term {
                Terminator::Jump { target, .. } => pred_cnt[target.0 as usize] += 1,
                Terminator::Branch {
                    then_bb, else_bb, ..
                } => {
                    pred_cnt[then_bb.0 as usize] += 1;
                    pred_cnt[else_bb.0 as usize] += 1;
                }
                Terminator::Return(_) => {}
            }
        }
        let mut merged = false;
        for bi in 0..n {
            if !reach[bi] {
                continue;
            }
            let target_opt = match &blocks[bi].term {
                Terminator::Jump { target, args } if args.is_empty() => Some(target.0 as usize),
                _ => None,
            };
            if let Some(ti) = target_opt {
                if ti != 0
                    && ti != bi
                    && reach[ti]
                    && pred_cnt[ti] == 1
                    && blocks[ti].params.is_empty()
                {
                    let mut moved_insts = std::mem::take(&mut blocks[ti].insts);
                    let moved_term =
                        std::mem::replace(&mut blocks[ti].term, Terminator::Return(None));
                    blocks[bi].insts.append(&mut moved_insts);
                    blocks[bi].term = moved_term;
                    reach[ti] = false;
                    merged = true;
                }
            }
        }
        if !merged {
            break;
        }
    }

    let mut order = Vec::with_capacity(n);
    let mut cold_rets = Vec::new();
    for bi in 0..n {
        if !reach[bi] {
            continue;
        }
        if bi != 0 && matches!(blocks[bi].term, Terminator::Return(_)) {
            cold_rets.push(bi);
        } else {
            order.push(bi);
        }
    }
    order.extend(cold_rets);
    let mut remap = vec![usize::MAX; n];
    for (ni, &old_bi) in order.iter().enumerate() {
        remap[old_bi] = ni;
    }
    let mut opt_blocks: Vec<Option<flint_ir::SsaBlock>> = blocks.into_iter().map(Some).collect();
    let mut new_blocks = Vec::with_capacity(order.len());
    for (ni, &old_bi) in order.iter().enumerate() {
        let mut blk = opt_blocks[old_bi].take().unwrap();
        blk.id = BlockId(ni as u32);
        new_blocks.push(blk);
    }
    for blk in &mut new_blocks {
        match &mut blk.term {
            Terminator::Jump { target, .. } => {
                *target = BlockId(remap[target.0 as usize] as u32);
            }
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                *then_bb = BlockId(remap[then_bb.0 as usize] as u32);
                *else_bb = BlockId(remap[else_bb.0 as usize] as u32);
            }
            Terminator::Return(_) => {}
        }
    }

    SsaFn {
        name: orig.name.clone(),
        export_name: orig.export_name.clone(),
        params: orig.params.clone(),
        ret: orig.ret,
        slots: orig.slots.clone(),
        inline_hint: orig.inline_hint,
        c_abi: orig.c_abi.clone(),
        blocks: new_blocks,
        next_val: orig.next_val,
    }
}

