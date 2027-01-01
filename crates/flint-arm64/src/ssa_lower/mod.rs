//! General-purpose SSA IR (`SsaProgram`) -> ARM64 + NEON Mach-O compiler.
//! Features:
//! - Loop-weighted callee-saved register allocation (`x19..x28`) for hot `SlotId`s
//! - Zero-copy `SlotLoad` aliasing & direct-target `SlotStore` fusion
//! - Compare-and-branch fusion (`cmp` + `b.cond`, `cbz`/`cbnz`) & fallthrough elimination
//! - Immediate folding (`add_imm`, `sub_imm`, `cmp_imm`, `lsl_imm`, `lsr_imm`)
//! - Intra-block scratch register allocation (`x9..x13`, with `x14..x16` materialization temps)
//! - Native macOS ARM64 helpers for `Clock.now_ns`, `Fs.print_u64`, `Args.file_path`, `Fs.mmap`

mod emit_fn;
mod runtime;
#[cfg(test)]
mod tests;

use emit_fn::*;
use runtime::*;
use crate::enc::{Asm, Cond, Label};
use crate::lower::{CompiledArtifact, FnCodegenReport};
use crate::macho::MachOBuilder;
use flint_ir::{
    AtomicWidth, CAbiArg, SsaBinOp, SsaFBinOp, SsaFCastKind, SsaFCmpOp, SsaFUnaryOp, SsaFn,
    SsaInst, SsaLink, SsaLinkKind, SsaProgram, SsaTy, Terminator, ValId, VecKind,
};
use std::collections::{BTreeMap, BTreeSet};

const CALLER_SAVED_GPRS: [u32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
const CALLEE_SAVED_GPRS: [u32; 10] = [19, 20, 21, 22, 23, 24, 25, 26, 27, 28];
const TEMP_GPRS: [u32; 5] = [9, 10, 11, 12, 13];
const SCRATCH_A: u32 = 14;
const SCRATCH_B: u32 = 15;
const SCRATCH_C: u32 = 16;
const SCRATCH_D: u32 = 17;

const CALLER_SAVED_FPRS: [u32; 14] = [16, 17, 18, 19, 20, 21, 0, 1, 2, 3, 4, 5, 6, 7];
const CALLEE_SAVED_FPRS: [u32; 8] = [8, 9, 10, 11, 12, 13, 14, 15];
const TEMP_FPRS: [u32; 6] = [24, 25, 26, 27, 22, 23];
const FP_SCRATCH_A: u32 = 28;
const FP_SCRATCH_B: u32 = 29;
const FP_SCRATCH_C: u32 = 30;
const FP_SCRATCH_D: u32 = 31;

fn is_fp_scalar(ty: SsaTy) -> bool {
    matches!(ty, SsaTy::F32 | SsaTy::F64)
}

fn is_fp_or_v128(ty: SsaTy) -> bool {
    matches!(ty, SsaTy::F32 | SsaTy::F64 | SsaTy::V128)
}

fn is_unsupported_wide_vec(ty: SsaTy) -> bool {
    matches!(ty, SsaTy::V256 | SsaTy::V512)
}

/// Optional bug-injection switches used exclusively by `fuzz_diff` self-validation tests
/// to verify that our differential fuzzer catches known ARM64 codegen bug classes.
#[derive(Debug, Clone, Copy, Default)]
pub struct Arm64Faults {
    /// Emit naive sequential `mov` instructions instead of cycle-breaking parallel moves.
    pub naive_parallel_moves: bool,
    /// Allow caller-saved `x1..x8` registers for slots live across function calls.
    pub caller_saved_across_call: bool,
}

/// Emit a cycle-safe parallel move of `(dst_reg, src_reg)` pairs using `SCRATCH_A` to break cycles.
/// Fails loudly at compile time if two moves write the same destination register.
fn emit_parallel_reg_moves(
    a: &mut Asm,
    moves: &[(u32, u32)],
    naive_bug: bool,
) -> Result<(), String> {
    let mut seen_dst: u32 = 0;
    for &(d, _) in moves {
        if d >= 32 {
            return Err(format!(
                "internal codegen error: invalid ARM64 GPR destination x{d} in parallel move {moves:?}"
            ));
        }
        let bit = 1u32 << d;
        if (seen_dst & bit) != 0 {
            return Err(format!(
                "internal codegen error: duplicate ARM64 GPR destination x{d} in parallel move {moves:?}"
            ));
        }
        seen_dst |= bit;
    }
    if naive_bug {
        for &(d, s) in moves {
            if d != s {
                a.mov_reg(d, s);
            }
        }
        return Ok(());
    }
    let mut pending: Vec<(u32, u32)> = moves
        .iter()
        .copied()
        .filter(|&(d, s)| d != s)
        .collect();
    while !pending.is_empty() {
        // Find a move whose dst is not used as a src by any remaining move
        if let Some(pos) = pending
            .iter()
            .position(|&(d, _)| !pending.iter().any(|&(_, s)| s == d))
        {
            let (d, s) = pending.swap_remove(pos);
            a.mov_reg(d, s);
        } else {
            // Break cycle using SCRATCH_A
            let (d0, s0) = pending[0];
            a.mov_reg(SCRATCH_A, s0);
            for m in &mut pending {
                if m.1 == s0 {
                    m.1 = SCRATCH_A;
                }
            }
            let _ = d0;
        }
    }
    Ok(())
}

/// Emit a cycle-safe parallel move of `(dst_fp_reg, src_fp_reg)` pairs using `FP_SCRATCH_A`.
/// Fails loudly at compile time if two moves write the same destination register.
fn emit_parallel_fp_moves(
    a: &mut Asm,
    moves: &[(u32, u32)],
    naive_bug: bool,
) -> Result<(), String> {
    let mut seen_dst: u32 = 0;
    for &(d, _) in moves {
        if d >= 32 {
            return Err(format!(
                "internal codegen error: invalid ARM64 FP destination v{d} in parallel move {moves:?}"
            ));
        }
        let bit = 1u32 << d;
        if (seen_dst & bit) != 0 {
            return Err(format!(
                "internal codegen error: duplicate ARM64 FP destination v{d} in parallel move {moves:?}"
            ));
        }
        seen_dst |= bit;
    }
    if naive_bug {
        for &(d, s) in moves {
            if d != s {
                a.mov_16b(d, s);
            }
        }
        return Ok(());
    }
    let mut pending: Vec<(u32, u32)> = moves.iter().copied().filter(|&(d, s)| d != s).collect();
    while !pending.is_empty() {
        if let Some(pos) = pending
            .iter()
            .position(|&(d, _)| !pending.iter().any(|&(_, s)| s == d))
        {
            let (d, s) = pending.swap_remove(pos);
            a.mov_16b(d, s);
        } else {
            let (d0, s0) = pending[0];
            a.mov_16b(FP_SCRATCH_A, s0);
            for m in &mut pending {
                if m.1 == s0 {
                    m.1 = FP_SCRATCH_A;
                }
            }
            let _ = d0;
        }
    }
    Ok(())
}

/// If `val == (1 << k) - 1` for `k in 1..=63`, return `Some(k)` for ARM64 `AND (immediate)`.
fn low_bitmask_width(val: u64) -> Option<u32> {
    if val == 0 || val == u64::MAX {
        return None;
    }
    let plus1 = val.wrapping_add(1);
    if plus1.is_power_of_two() {
        let w = plus1.trailing_zeros();
        if (1..=63).contains(&w) {
            return Some(w);
        }
    }
    None
}

pub fn compile_ssa_arm64(prog: &SsaProgram, ident: &str) -> Result<CompiledArtifact, String> {
    compile_ssa_arm64_internal(prog, ident, Arm64Faults::default(), false, false)
}

pub fn compile_ssa_arm64_with_asm(
    prog: &SsaProgram,
    ident: &str,
) -> Result<CompiledArtifact, String> {
    compile_ssa_arm64_internal(prog, ident, Arm64Faults::default(), true, false)
}

/// Compile for Linux on ARM64: a dynamic ELF64 executable.
pub fn compile_ssa_arm64_linux(
    prog: &SsaProgram,
    record_asm: bool,
) -> Result<CompiledArtifact, String> {
    compile_ssa_arm64_internal(prog, "", Arm64Faults::default(), record_asm, true)
}

pub fn compile_ssa_arm64_with_faults(
    prog: &SsaProgram,
    ident: &str,
    faults: Arm64Faults,
) -> Result<CompiledArtifact, String> {
    compile_ssa_arm64_internal(prog, ident, faults, false, false)
}

#[derive(Debug, Clone)]
pub struct Arm64ObjectArtifact {
    pub object: Vec<u8>,
    pub code_bytes: usize,
    /// Exported Mach-O symbol names (prefixed with `_`, e.g. `"_my_fn"`).
    pub exported_macho_syms: Vec<String>,
    pub fn_codegen: BTreeMap<String, FnCodegenReport>,
}

#[derive(Debug, Clone)]
pub struct Arm64DylibArtifact {
    pub dylib: Vec<u8>,
    pub code_bytes: usize,
    /// Exported C symbol names (unprefixed, e.g. `"my_fn"`).
    pub exported_syms: Vec<String>,
    pub imports: Vec<String>,
    pub fn_codegen: BTreeMap<String, FnCodegenReport>,
}

struct AssembledArm64Exports {
    asm: Asm,
    exports: Vec<(String, Label)>,
    fn_codegen: BTreeMap<String, FnCodegenReport>,
}

/// Resolve Flint `@link(framework = ...)` / `@link(lib = ...)` directives into deduplicated
/// macOS Mach-O `LC_LOAD_DYLIB` paths (automatically adding `/usr/lib/libobjc.A.dylib` when
/// Cocoa/Foundation/AppKit/WebKit or Objective-C runtime symbols are referenced).
fn resolve_macos_dylib_links(links: &[SsaLink], imports: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut needs_objc = false;
    let mut push_path = |p: String| {
        if p != "/usr/lib/libSystem.B.dylib" && seen.insert(p.clone()) {
            out.push(p);
        }
    };
    for l in links {
        match l.kind {
            SsaLinkKind::Framework => {
                if matches!(
                    l.name.as_str(),
                    "Foundation" | "Cocoa" | "AppKit" | "WebKit" | "Metal" | "QuartzCore"
                ) {
                    needs_objc = true;
                }
                push_path(format!(
                    "/System/Library/Frameworks/{0}.framework/{0}",
                    l.name
                ));
            }
            SsaLinkKind::Lib => {
                let path = if l.name.starts_with('/') || l.name.starts_with('@') {
                    l.name.clone()
                } else {
                    match l.name.as_str() {
                        "objc" | "libobjc" => "/usr/lib/libobjc.A.dylib".to_string(),
                        "z" | "libz" => "/usr/lib/libz.1.dylib".to_string(),
                        "sqlite3" | "libsqlite3" => "/usr/lib/libsqlite3.dylib".to_string(),
                        "c" | "System" | "libSystem" => "/usr/lib/libSystem.B.dylib".to_string(),
                        other if other.ends_with(".dylib") => {
                            if other.starts_with("lib") {
                                format!("/usr/lib/{other}")
                            } else {
                                format!("/usr/lib/lib{other}")
                            }
                        }
                        other if other.starts_with("lib") => format!("/usr/lib/{other}.dylib"),
                        other => format!("/usr/lib/lib{other}.dylib"),
                    }
                };
                push_path(path);
            }
        }
    }
    if !needs_objc {
        for imp in imports {
            if imp.starts_with("_objc_")
                || imp.starts_with("_sel_")
                || imp.starts_with("_class_")
                || imp.starts_with("_object_")
                || imp.starts_with("_protocol_")
                || imp.starts_with("_method_")
                || imp.starts_with("_ivar_")
            {
                needs_objc = true;
                break;
            }
        }
    }
    if needs_objc {
        push_path("/usr/lib/libobjc.A.dylib".to_string());
    }
    out
}

fn assemble_ssa_arm64_exports(prog: &SsaProgram) -> Result<AssembledArm64Exports, String> {
    let mut a = Asm::new_fast();
    let fn_by_name: BTreeMap<&str, &SsaFn> =
        prog.funcs.iter().map(|f| (f.name.as_str(), f)).collect();

    let mut worklist: Vec<String> = Vec::new();
    let mut export_roots: Vec<(String, String)> = Vec::new(); // (fn_name, export_name)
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
    let mut needs_mmap_helper = false;
    let mut needs_print_helper = false;
    let mut needs_print_f64_helper = false;
    let mut needs_print_str_helper = false;
    let mut needs_spawn_thread_helper = false;
    let mut needs_threads_helper = false;
    let mut run_jobs_callees: BTreeMap<String, (Label, Label)> = BTreeMap::new();
    for f in &prog.funcs {
        if reachable.contains(&f.name) {
            let lbl = a.new_label(&f.name);
            a.add_symbol(&f.name, lbl);
            fn_labels.insert(f.name.clone(), lbl);
            for blk in &f.blocks {
                for inst in &blk.insts {
                    match inst {
                        SsaInst::MmapFile { .. } => needs_mmap_helper = true,
                        SsaInst::PrintU64 { .. } => needs_print_helper = true,
                        SsaInst::PrintF64 { .. } => needs_print_f64_helper = true,
                        SsaInst::PrintStr { .. } => needs_print_str_helper = true,
                        SsaInst::SpawnThread { .. } => needs_spawn_thread_helper = true,
                        SsaInst::ArgvThreads { .. } => needs_threads_helper = true,
                        SsaInst::RunSliceJobs { callee, .. } => {
                            run_jobs_callees.entry(callee.clone()).or_insert_with(|| {
                                (
                                    a.new_label(format!("__flint_run_jobs_{callee}")),
                                    a.new_label(format!("__flint_tramp_{callee}")),
                                )
                            });
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    let print_u64_lbl = a.new_label("__flint_ssa_print_u64");
    let print_f64_lbl = a.new_label("__flint_ssa_print_f64");
    let print_str_lbl = a.new_label("__flint_ssa_print_str");
    let spawn_thread_lbl = a.new_label("__flint_ssa_spawn_thread");
    let mmap_file_lbl = a.new_label("__flint_ssa_mmap_file");
    let parse_threads_lbl = a.new_label("__flint_ssa_parse_threads");
    if needs_print_helper {
        a.add_symbol("__flint_ssa_print_u64", print_u64_lbl);
    }
    if needs_print_f64_helper {
        a.add_symbol("__flint_ssa_print_f64", print_f64_lbl);
    }
    if needs_print_str_helper {
        a.add_symbol("__flint_ssa_print_str", print_str_lbl);
    }
    if needs_spawn_thread_helper {
        a.add_symbol("__flint_ssa_spawn_thread", spawn_thread_lbl);
    }
    if needs_mmap_helper {
        a.add_symbol("__flint_ssa_mmap_file", mmap_file_lbl);
    }
    if needs_threads_helper {
        a.add_symbol("__flint_ssa_parse_threads", parse_threads_lbl);
    }

    let mut str_offs: Vec<usize> = Vec::with_capacity(prog.rodata_strs.len());
    for s in &prog.rodata_strs {
        let mut b = s.clone();
        b.push(0);
        str_offs.push(a.add_rodata(&b));
    }

    let import_syms: BTreeMap<String, String> = prog
        .imports
        .iter()
        .map(|imp| (imp.name.clone(), imp.import_name.clone()))
        .collect();
    let rt = RuntimeLabels {
        print_u64: print_u64_lbl,
        print_f64: print_f64_lbl,
        print_str: print_str_lbl,
        spawn_thread: spawn_thread_lbl,
        mmap_file: mmap_file_lbl,
        parse_threads: parse_threads_lbl,
        run_jobs: &run_jobs_callees,
        import_syms: &import_syms,
    };
    let mut fn_codegen: BTreeMap<String, FnCodegenReport> = BTreeMap::new();
    for f in &prog.funcs {
        if reachable.contains(&f.name) {
            let rep = emit_ssa_fn(
                &mut a,
                f,
                prog.fn_reports.get(&f.name),
                &fn_labels,
                &str_offs,
                &rt,
                Arm64Faults::default(),
            )?;
            fn_codegen.insert(f.name.clone(), rep);
        }
    }

    if needs_print_helper {
        emit_print_u64(&mut a, print_u64_lbl);
    }
    if needs_print_f64_helper {
        emit_print_f64(&mut a, print_f64_lbl);
    }
    if needs_print_str_helper {
        emit_print_str(&mut a, print_str_lbl);
    }
    if needs_spawn_thread_helper {
        emit_spawn_thread(&mut a, spawn_thread_lbl);
    }
    if needs_mmap_helper {
        emit_mmap_file(&mut a, mmap_file_lbl);
    }
    if needs_threads_helper {
        emit_parse_threads(&mut a, parse_threads_lbl);
    }
    for (callee, (runner_lbl, tramp_lbl)) in &run_jobs_callees {
        let callee_lbl = fn_labels[callee];
        emit_run_slice_jobs(&mut a, *runner_lbl, *tramp_lbl, callee_lbl);
    }

    let exports: Vec<(String, Label)> = export_roots
        .iter()
        .map(|(fname, ename)| (ename.clone(), fn_labels[fname]))
        .collect();
    Ok(AssembledArm64Exports {
        asm: a,
        exports,
        fn_codegen,
    })
}

/// Compile all `@export fn` symbols and their reachable dependencies into a relocatable
/// macOS ARM64 Mach-O object file (`MH_OBJECT`, `.o`) with zero global helper collisions.
pub fn compile_ssa_arm64_object(prog: &SsaProgram) -> Result<Arm64ObjectArtifact, String> {
    let AssembledArm64Exports {
        asm: a,
        exports,
        fn_codegen,
    } = assemble_ssa_arm64_exports(prog)?;
    let exported_macho_syms: Vec<String> = exports
        .iter()
        .map(|(ename, _)| format!("_{ename}"))
        .collect();
    let code_bytes = a.code.len() * 4;
    let object = MachOBuilder::build_object(a, &exports).map_err(|e| e.0)?;

    Ok(Arm64ObjectArtifact {
        object,
        code_bytes,
        exported_macho_syms,
        fn_codegen,
    })
}

/// Compile all `@export fn` symbols and their reachable dependencies into a self-signed
/// macOS ARM64 Mach-O dynamic library (`MH_DYLIB`, `.dylib`) loadable via `dlopen` / `ctypes.CDLL`.
pub fn compile_ssa_arm64_dylib(
    prog: &SsaProgram,
    install_name: &str,
) -> Result<Arm64DylibArtifact, String> {
    let AssembledArm64Exports {
        asm: a,
        exports,
        fn_codegen,
    } = assemble_ssa_arm64_exports(prog)?;
    let exported_syms: Vec<String> = exports.iter().map(|(ename, _)| ename.clone()).collect();
    let imports = a.imports.clone();
    let extra_dylibs = resolve_macos_dylib_links(&prog.links, &imports);
    let code_bytes = a.predicted_text_size();
    let dylib = MachOBuilder::build_dylib_with_links(a, &exports, install_name, &extra_dylibs)
        .map_err(|e| e.0)?;

    Ok(Arm64DylibArtifact {
        dylib,
        code_bytes,
        exported_syms,
        imports,
        fn_codegen,
    })
}

fn compile_ssa_arm64_internal(
    prog: &SsaProgram,
    ident: &str,
    faults: Arm64Faults,
    record_asm: bool,
    linux: bool,
) -> Result<CompiledArtifact, String> {
    let mut a = Asm::with_record_asm(record_asm);
    a.linux = linux;

    // Reachability pruning from `main` (or HTTP server handler) so unused WASM host imports aren't bound in native GOT.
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
    let mut needs_mmap_helper = false;
    let mut needs_print_helper = false;
    let mut needs_print_f64_helper = false;
    let mut needs_print_str_helper = false;
    let mut needs_spawn_thread_helper = false;
    let mut needs_threads_helper = false;
    let mut run_jobs_callees: BTreeMap<String, (Label, Label)> = BTreeMap::new();
    for f in &prog.funcs {
        if reachable.contains(&f.name) {
            let lbl = a.new_label(&f.name);
            a.add_symbol(&f.name, lbl);
            fn_labels.insert(f.name.clone(), lbl);
            for blk in &f.blocks {
                for inst in &blk.insts {
                    match inst {
                        SsaInst::MmapFile { .. } => needs_mmap_helper = true,
                        SsaInst::PrintU64 { .. } => needs_print_helper = true,
                        SsaInst::PrintF64 { .. } => needs_print_f64_helper = true,
                        SsaInst::PrintStr { .. } => needs_print_str_helper = true,
                        SsaInst::SpawnThread { .. } => needs_spawn_thread_helper = true,
                        SsaInst::ArgvThreads { .. } => needs_threads_helper = true,
                        SsaInst::RunSliceJobs { callee, .. } => {
                            run_jobs_callees.entry(callee.clone()).or_insert_with(|| {
                                (
                                    a.new_label(format!("__flint_run_jobs_{callee}")),
                                    a.new_label(format!("__flint_tramp_{callee}")),
                                )
                            });
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    let print_u64_lbl = a.new_label("__flint_ssa_print_u64");
    let print_f64_lbl = a.new_label("__flint_ssa_print_f64");
    let print_str_lbl = a.new_label("__flint_ssa_print_str");
    let spawn_thread_lbl = a.new_label("__flint_ssa_spawn_thread");
    let mmap_file_lbl = a.new_label("__flint_ssa_mmap_file");
    let parse_threads_lbl = a.new_label("__flint_ssa_parse_threads");
    let entry_lbl = a.new_label("__flint_entry");
    a.add_symbol("__flint_entry", entry_lbl);
    a.add_symbol("__flint_ssa_print_u64", print_u64_lbl);
    a.add_symbol("__flint_ssa_print_f64", print_f64_lbl);
    if needs_print_str_helper {
        a.add_symbol("__flint_ssa_print_str", print_str_lbl);
    }
    if needs_spawn_thread_helper {
        a.add_symbol("__flint_ssa_spawn_thread", spawn_thread_lbl);
    }
    a.add_symbol("__flint_ssa_mmap_file", mmap_file_lbl);
    a.add_symbol("__flint_ssa_parse_threads", parse_threads_lbl);

    if linux && prog.http_server.is_some() {
        return Err("`@http_server` programs are made for `arm64` and `x86_64-linux`".to_string());
    }
    if let Some(http) = &prog.http_server {
        let handler_lbl = *fn_labels
            .get(&http.handler_fn)
            .ok_or_else(|| format!("missing HTTP handler `{}`", http.handler_fn))?;
        crate::http_cuda::emit_http_cuda_main(
            &mut a,
            entry_lbl,
            handler_lbl,
            http.default_port,
            &http.cubin_path,
            &http.entry_name,
        );
    } else {
        let main_fn = prog
            .funcs
            .iter()
            .find(|f| f.name == "main")
            .ok_or_else(|| "SSA native build requires `fn main()`".to_string())?;
        let main_lbl = fn_labels["main"];
        if main_fn.ret == SsaTy::I64 {
            needs_print_helper = true;
        } else if matches!(main_fn.ret, SsaTy::F32 | SsaTy::F64) {
            needs_print_f64_helper = true;
        }

        // Entry wrapper: pass `(x0 = argv, x1 = argc)` to `main`, print returned scalar if non-void, exit 0.
        a.bind(entry_lbl);
        if linux {
            // The kernel leaves `argc` and then `argv` on the stack.
            a.ldr_u64(0, 31, 0);
            a.add_imm(1, 31, 8);
        }
        a.stp_pre(29, 30, 31, -16);
        a.mov_sp(29, 31);
        a.mov_reg(2, 0); // x2 = argc
        a.mov_reg(0, 1); // x0 = argv
        a.mov_reg(1, 2); // x1 = argc
        a.bl(main_lbl);
        match main_fn.ret {
            SsaTy::I64 => a.bl(print_u64_lbl),
            SsaTy::F64 => a.bl(print_f64_lbl),
            SsaTy::F32 => {
                a.fcvt_d_s(0, 0);
                a.bl(print_f64_lbl);
            }
            _ => {}
        }
        a.mov_imm64(0, 0);
        if linux {
            a.bl_import("_exit");
        }
        a.ldp_post(29, 30, 31, 16);
        a.ret();
    }

    let mut str_offs: Vec<usize> = Vec::with_capacity(prog.rodata_strs.len());
    for s in &prog.rodata_strs {
        let mut b = s.clone();
        b.push(0);
        str_offs.push(a.add_rodata(&b));
    }

    let import_syms: BTreeMap<String, String> = prog
        .imports
        .iter()
        .map(|imp| (imp.name.clone(), imp.import_name.clone()))
        .collect();
    let rt = RuntimeLabels {
        print_u64: print_u64_lbl,
        print_f64: print_f64_lbl,
        print_str: print_str_lbl,
        spawn_thread: spawn_thread_lbl,
        mmap_file: mmap_file_lbl,
        parse_threads: parse_threads_lbl,
        run_jobs: &run_jobs_callees,
        import_syms: &import_syms,
    };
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
    let mut fn_codegen: BTreeMap<String, FnCodegenReport> = BTreeMap::new();
    if threads <= 1 {
        for f in reachable_fns {
            let rep = emit_ssa_fn(
                &mut a,
                f,
                prog.fn_reports.get(&f.name),
                &fn_labels,
                &str_offs,
                &rt,
                faults,
            )?;
            fn_codegen.insert(f.name.clone(), rep);
        }
    } else {
        let global_label_count = a.label_count();
        let chunk_size = reachable_fns.len().div_ceil(threads);
        let template = a.new_chunk();
        type Arm64ChunkOut = (Asm, Vec<(String, FnCodegenReport)>);
        let parts: Vec<Result<Arm64ChunkOut, String>> =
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
                                    faults,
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

    if needs_print_helper {
        emit_print_u64(&mut a, print_u64_lbl);
    }
    if needs_print_f64_helper {
        emit_print_f64(&mut a, print_f64_lbl);
    }
    if needs_print_str_helper {
        emit_print_str(&mut a, print_str_lbl);
    }
    if needs_spawn_thread_helper {
        emit_spawn_thread(&mut a, spawn_thread_lbl);
    }
    if needs_mmap_helper {
        emit_mmap_file(&mut a, mmap_file_lbl);
    }
    if needs_threads_helper {
        emit_parse_threads(&mut a, parse_threads_lbl);
    }
    for (callee, (runner_lbl, tramp_lbl)) in &run_jobs_callees {
        let callee_lbl = fn_labels[callee];
        emit_run_slice_jobs(&mut a, *runner_lbl, *tramp_lbl, callee_lbl);
    }

    let asm_listing = if record_asm { a.render_asm() } else { String::new() };
    let code_bytes = a.predicted_text_size();
    let binary = if linux {
        crate::elf::build_exe(a, entry_lbl, &flint_ir::ssa::linux_so_names(&prog.links))?
    } else {
        let extra_dylibs = resolve_macos_dylib_links(&prog.links, &a.imports);
        MachOBuilder::build_with_links(a, entry_lbl, ident, &extra_dylibs).map_err(|e| e.0)?
    };

    Ok(CompiledArtifact {
        binary,
        asm_listing,
        code_bytes,
        bounds_checks_emitted: 0,
        fn_codegen,
    })
}

/// Compile an `SsaProgram` into BOTH a self-signed macOS ARM64 Mach-O executable AND a
/// serializable [`crate::inc_link::RelocArm64Image`] so subsequent 1-file edits can
/// re-compile only the modified module and relink in milliseconds.
pub fn compile_ssa_arm64_with_reloc(
    prog: &SsaProgram,
    ident: &str,
) -> Result<(CompiledArtifact, crate::inc_link::RelocArm64Image), String> {
    use crate::inc_link::{RelocArm64Fn, RelocArm64Image, RelocExtFixup};
    use std::collections::HashMap;

    if prog.http_server.is_some() {
        return Err("HTTP server builds do not use incremental reloc image".to_string());
    }

    let fn_by_name: BTreeMap<&str, &SsaFn> =
        prog.funcs.iter().map(|f| (f.name.as_str(), f)).collect();
    let mut reachable: BTreeSet<String> = BTreeSet::new();
    let mut worklist = vec!["main".to_string()];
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
                        | SsaInst::RunSliceJobs { callee, .. } => {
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

    let mut template_a = Asm::new_fast();
    let mut global_label_names: Vec<String> = Vec::new();
    let mut alloc_global = |a: &mut Asm, name: &str| -> Label {
        let lbl = a.new_label(name);
        global_label_names.push(name.to_string());
        lbl
    };

    let mut fn_labels: BTreeMap<String, Label> = BTreeMap::new();
    let mut needs_mmap_helper = false;
    let mut needs_print_helper = false;
    let mut needs_print_f64_helper = false;
    let mut needs_print_str_helper = false;
    let mut needs_spawn_thread_helper = false;
    let mut needs_threads_helper = false;
    let mut run_jobs_callees: BTreeMap<String, (Label, Label)> = BTreeMap::new();
    for f in &prog.funcs {
        if reachable.contains(&f.name) {
            let lbl = alloc_global(&mut template_a, &f.name);
            fn_labels.insert(f.name.clone(), lbl);
            for blk in &f.blocks {
                for inst in &blk.insts {
                    match inst {
                        SsaInst::MmapFile { .. } => needs_mmap_helper = true,
                        SsaInst::PrintU64 { .. } => needs_print_helper = true,
                        SsaInst::PrintF64 { .. } => needs_print_f64_helper = true,
                        SsaInst::PrintStr { .. } => needs_print_str_helper = true,
                        SsaInst::SpawnThread { .. } => needs_spawn_thread_helper = true,
                        SsaInst::ArgvThreads { .. } => needs_threads_helper = true,
                        SsaInst::RunSliceJobs { callee, .. } => {
                            if !run_jobs_callees.contains_key(callee) {
                                let r = alloc_global(
                                    &mut template_a,
                                    &format!("__flint_run_jobs_{callee}"),
                                );
                                let t = alloc_global(
                                    &mut template_a,
                                    &format!("__flint_tramp_{callee}"),
                                );
                                run_jobs_callees.insert(callee.clone(), (r, t));
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    let print_u64_lbl = alloc_global(&mut template_a, "__flint_ssa_print_u64");
    let print_f64_lbl = alloc_global(&mut template_a, "__flint_ssa_print_f64");
    let print_str_lbl = alloc_global(&mut template_a, "__flint_ssa_print_str");
    let spawn_thread_lbl = alloc_global(&mut template_a, "__flint_ssa_spawn_thread");
    let mmap_file_lbl = alloc_global(&mut template_a, "__flint_ssa_mmap_file");
    let parse_threads_lbl = alloc_global(&mut template_a, "__flint_ssa_parse_threads");
    let entry_lbl = alloc_global(&mut template_a, "__flint_entry");

    let main_fn = prog
        .funcs
        .iter()
        .find(|f| f.name == "main")
        .ok_or_else(|| "SSA native build requires `fn main()`".to_string())?;
    let main_lbl = fn_labels["main"];
    if main_fn.ret == SsaTy::I64 {
        needs_print_helper = true;
    } else if matches!(main_fn.ret, SsaTy::F32 | SsaTy::F64) {
        needs_print_f64_helper = true;
    }

    let mut rodata_items: Vec<Vec<u8>> = Vec::with_capacity(prog.rodata_strs.len() + 1);
    let mut str_offs: Vec<usize> = Vec::with_capacity(prog.rodata_strs.len());
    let mut rodata_off_to_idx: HashMap<usize, u32> = HashMap::with_capacity(prog.rodata_strs.len() + 1);
    for (idx, s) in prog.rodata_strs.iter().enumerate() {
        let mut b = s.clone();
        b.push(0);
        let off = template_a.add_rodata(&b);
        rodata_items.push(b);
        str_offs.push(off);
        rodata_off_to_idx.insert(off, idx as u32);
    }

    let import_syms: BTreeMap<String, String> = prog
        .imports
        .iter()
        .map(|imp| (imp.name.clone(), imp.import_name.clone()))
        .collect();
    let rt = RuntimeLabels {
        print_u64: print_u64_lbl,
        print_f64: print_f64_lbl,
        print_str: print_str_lbl,
        spawn_thread: spawn_thread_lbl,
        mmap_file: mmap_file_lbl,
        parse_threads: parse_threads_lbl,
        run_jobs: &run_jobs_callees,
        import_syms: &import_syms,
    };

    // Emit entry wrapper
    let mut entry_a = template_a.new_chunk();
    entry_a.bind(entry_lbl);
    entry_a.stp_pre(29, 30, 31, -16);
    entry_a.mov_sp(29, 31);
    entry_a.mov_reg(2, 0);
    entry_a.mov_reg(0, 1);
    entry_a.mov_reg(1, 2);
    entry_a.bl(main_lbl);
    match main_fn.ret {
        SsaTy::I64 => entry_a.bl(print_u64_lbl),
        SsaTy::F64 => entry_a.bl(print_f64_lbl),
        SsaTy::F32 => {
            entry_a.fcvt_d_s(0, 0);
            entry_a.bl(print_f64_lbl);
        }
        _ => {}
    }
    entry_a.mov_imm64(0, 0);
    entry_a.ldp_post(29, 30, 31, 16);
    entry_a.ret();
    let entry_reloc = entry_a.into_reloc_fn(
        "__flint_entry".to_string(),
        entry_lbl,
        &global_label_names,
        &rodata_off_to_idx,
    )?;

    // Emit all reachable functions in parallel as independent `RelocArm64Fn` units!
    let reachable_fns: Vec<&SsaFn> = prog
        .funcs
        .iter()
        .filter(|f| reachable.contains(&f.name))
        .collect();
    let threads = if reachable_fns.len() >= 64 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 12)
    } else {
        1
    };
    let chunk_template = template_a.new_chunk();
    let emit_one_reloc = |f: &SsaFn| -> Result<(RelocArm64Fn, FnCodegenReport), String> {
        let mut local_a = chunk_template.clone();
        let rep = emit_ssa_fn(
            &mut local_a,
            f,
            prog.fn_reports.get(&f.name),
            &fn_labels,
            &str_offs,
            &rt,
            Arm64Faults::default(),
        )?;
        let rfn = local_a.into_reloc_fn(
            f.name.clone(),
            fn_labels[&f.name],
            &global_label_names,
            &rodata_off_to_idx,
        )?;
        Ok((rfn, rep))
    };

    let mut reloc_funcs: Vec<RelocArm64Fn> = Vec::with_capacity(reachable_fns.len() + 8);
    reloc_funcs.push(entry_reloc);
    let mut fn_codegen: BTreeMap<String, FnCodegenReport> = BTreeMap::new();

    if threads <= 1 {
        for f in reachable_fns {
            let (rfn, rep) = emit_one_reloc(f)?;
            fn_codegen.insert(f.name.clone(), rep);
            reloc_funcs.push(rfn);
        }
    } else {
        let chunk_size = reachable_fns.len().div_ceil(threads);
        let emit_ref = &emit_one_reloc;
        type RelocBatch = Vec<(RelocArm64Fn, String, FnCodegenReport)>;
        let parts: Vec<Result<RelocBatch, String>> =
            std::thread::scope(|s| {
                let handles: Vec<_> = reachable_fns
                    .chunks(chunk_size)
                    .map(|chunk| {
                        s.spawn(move || {
                            let mut out = Vec::with_capacity(chunk.len());
                            for f in chunk {
                                let (rfn, rep) = emit_ref(f)?;
                                out.push((rfn, f.name.clone(), rep));
                            }
                            Ok(out)
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
        for part in parts {
            for (rfn, name, rep) in part? {
                fn_codegen.insert(name, rep);
                reloc_funcs.push(rfn);
            }
        }
    }

    // Emit needed runtime helpers as relocatable units
    if needs_print_helper {
        let mut ha = chunk_template.clone();
        emit_print_u64(&mut ha, print_u64_lbl);
        reloc_funcs.push(ha.into_reloc_fn(
            "__flint_ssa_print_u64".to_string(),
            print_u64_lbl,
            &global_label_names,
            &rodata_off_to_idx,
        )?);
    }
    if needs_print_f64_helper {
        let mut ha = chunk_template.clone();
        emit_print_f64(&mut ha, print_f64_lbl);
        let fmt_idx = rodata_items.len() as u32;
        rodata_items.push(b"%.6f\n\0".to_vec());
        let mut local_rmap = rodata_off_to_idx.clone();
        local_rmap.insert(0, fmt_idx);
        reloc_funcs.push(ha.into_reloc_fn(
            "__flint_ssa_print_f64".to_string(),
            print_f64_lbl,
            &global_label_names,
            &local_rmap,
        )?);
    }
    if needs_print_str_helper {
        let mut ha = chunk_template.clone();
        emit_print_str(&mut ha, print_str_lbl);
        reloc_funcs.push(ha.into_reloc_fn(
            "__flint_ssa_print_str".to_string(),
            print_str_lbl,
            &global_label_names,
            &rodata_off_to_idx,
        )?);
    }
    if needs_spawn_thread_helper {
        let mut ha = chunk_template.clone();
        emit_spawn_thread(&mut ha, spawn_thread_lbl);
        reloc_funcs.push(ha.into_reloc_fn(
            "__flint_ssa_spawn_thread".to_string(),
            spawn_thread_lbl,
            &global_label_names,
            &rodata_off_to_idx,
        )?);
    }
    if needs_mmap_helper {
        let mut ha = chunk_template.clone();
        emit_mmap_file(&mut ha, mmap_file_lbl);
        reloc_funcs.push(ha.into_reloc_fn(
            "__flint_ssa_mmap_file".to_string(),
            mmap_file_lbl,
            &global_label_names,
            &rodata_off_to_idx,
        )?);
    }
    if needs_threads_helper {
        let mut ha = chunk_template.clone();
        emit_parse_threads(&mut ha, parse_threads_lbl);
        reloc_funcs.push(ha.into_reloc_fn(
            "__flint_ssa_parse_threads".to_string(),
            parse_threads_lbl,
            &global_label_names,
            &rodata_off_to_idx,
        )?);
    }
    for (callee, (runner_lbl, tramp_lbl)) in &run_jobs_callees {
        let mut ha = chunk_template.clone();
        emit_run_slice_jobs(&mut ha, *runner_lbl, *tramp_lbl, fn_labels[callee]);
        reloc_funcs.push(ha.into_reloc_fn(
            format!("__flint_run_jobs_{callee}"),
            *runner_lbl,
            &global_label_names,
            &rodata_off_to_idx,
        )?);
    }

    let mut all_imports: Vec<String> = Vec::new();
    let mut seen_imports: BTreeSet<String> = BTreeSet::new();
    for rf in &reloc_funcs {
        for fx in &rf.fixups {
            match fx {
                RelocExtFixup::AdrpLdrGot { import_sym, .. }
                | RelocExtFixup::BlGotThunk { import_sym, .. } => {
                    if seen_imports.insert(import_sym.clone()) {
                        all_imports.push(import_sym.clone());
                    }
                }
                _ => {}
            }
        }
    }
    let extra_dylibs = resolve_macos_dylib_links(&prog.links, &all_imports);
    let image = RelocArm64Image {
        entry_sym: "__flint_entry".to_string(),
        extra_dylibs,
        rodata_items,
        funcs: reloc_funcs,
    };
    let (binary, code_bytes) = image.link_macho(ident)?;
    Ok((
        CompiledArtifact {
            binary,
            asm_listing: String::new(),
            code_bytes,
            bounds_checks_emitted: 0,
            fn_codegen,
        },
        image,
    ))
}

/// Output of [`compile_ssa_arm64_prefix_units`] for single-module incremental patching.
pub struct PrefixArm64Units {
    pub rodata_items: Vec<Vec<u8>>,
    pub funcs: Vec<crate::inc_link::RelocArm64Fn>,
    pub extra_dylibs: Vec<String>,
}

/// Emit relocatable ARM64 units ONLY for functions whose name starts with `prefix`
/// (used by warm 1-file incremental builds).
pub fn compile_ssa_arm64_prefix_units(
    prog: &SsaProgram,
    prefix: &str,
) -> Result<PrefixArm64Units, String> {
    use crate::inc_link::{RelocArm64Fn, RelocExtFixup};
    use std::collections::HashMap;

    let mut template_a = Asm::new_fast();
    let mut global_label_names: Vec<String> = Vec::new();
    let mut alloc_global = |a: &mut Asm, name: &str| -> Label {
        let lbl = a.new_label(name);
        global_label_names.push(name.to_string());
        lbl
    };

    let mut fn_labels: BTreeMap<String, Label> = BTreeMap::new();
    let mut run_jobs_callees: BTreeMap<String, (Label, Label)> = BTreeMap::new();
    for f in &prog.funcs {
        let lbl = alloc_global(&mut template_a, &f.name);
        fn_labels.insert(f.name.clone(), lbl);
        for blk in &f.blocks {
            for inst in &blk.insts {
                if let SsaInst::RunSliceJobs { callee, .. } = inst {
                    if !run_jobs_callees.contains_key(callee) {
                        let r =
                            alloc_global(&mut template_a, &format!("__flint_run_jobs_{callee}"));
                        let t =
                            alloc_global(&mut template_a, &format!("__flint_tramp_{callee}"));
                        run_jobs_callees.insert(callee.clone(), (r, t));
                    }
                }
            }
        }
    }
    let print_u64_lbl = alloc_global(&mut template_a, "__flint_ssa_print_u64");
    let print_f64_lbl = alloc_global(&mut template_a, "__flint_ssa_print_f64");
    let print_str_lbl = alloc_global(&mut template_a, "__flint_ssa_print_str");
    let spawn_thread_lbl = alloc_global(&mut template_a, "__flint_ssa_spawn_thread");
    let mmap_file_lbl = alloc_global(&mut template_a, "__flint_ssa_mmap_file");
    let parse_threads_lbl = alloc_global(&mut template_a, "__flint_ssa_parse_threads");

    let mut rodata_items: Vec<Vec<u8>> = Vec::with_capacity(prog.rodata_strs.len());
    let mut str_offs: Vec<usize> = Vec::with_capacity(prog.rodata_strs.len());
    let mut rodata_off_to_idx: HashMap<usize, u32> = HashMap::with_capacity(prog.rodata_strs.len());
    for (idx, s) in prog.rodata_strs.iter().enumerate() {
        let mut b = s.clone();
        b.push(0);
        let off = template_a.add_rodata(&b);
        rodata_items.push(b);
        str_offs.push(off);
        rodata_off_to_idx.insert(off, idx as u32);
    }

    let import_syms: BTreeMap<String, String> = prog
        .imports
        .iter()
        .map(|imp| (imp.name.clone(), imp.import_name.clone()))
        .collect();
    let rt = RuntimeLabels {
        print_u64: print_u64_lbl,
        print_f64: print_f64_lbl,
        print_str: print_str_lbl,
        spawn_thread: spawn_thread_lbl,
        mmap_file: mmap_file_lbl,
        parse_threads: parse_threads_lbl,
        run_jobs: &run_jobs_callees,
        import_syms: &import_syms,
    };

    let chunk_template = template_a.new_chunk();
    let mut out_funcs: Vec<RelocArm64Fn> = Vec::new();
    let mut all_imports: Vec<String> = Vec::new();
    let mut seen_imports: BTreeSet<String> = BTreeSet::new();

    for f in &prog.funcs {
        if !f.name.starts_with(prefix) {
            continue;
        }
        let mut local_a = chunk_template.clone();
        let _ = emit_ssa_fn(
            &mut local_a,
            f,
            prog.fn_reports.get(&f.name),
            &fn_labels,
            &str_offs,
            &rt,
            Arm64Faults::default(),
        )?;
        let rfn = local_a.into_reloc_fn(
            f.name.clone(),
            fn_labels[&f.name],
            &global_label_names,
            &rodata_off_to_idx,
        )?;
        for fx in &rfn.fixups {
            match fx {
                RelocExtFixup::AdrpLdrGot { import_sym, .. }
                | RelocExtFixup::BlGotThunk { import_sym, .. } => {
                    if seen_imports.insert(import_sym.clone()) {
                        all_imports.push(import_sym.clone());
                    }
                }
                _ => {}
            }
        }
        out_funcs.push(rfn);
    }

    let extra_dylibs = resolve_macos_dylib_links(&prog.links, &all_imports);
    Ok(PrefixArm64Units {
        rodata_items,
        funcs: out_funcs,
        extra_dylibs,
    })
}

#[derive(Debug, Clone, Copy)]
enum ValHome {
    /// Held in a physical GPR (either a callee-saved slot alias or an intra-block temp `x9..x13`).
    Reg(u32),
    /// Held in a physical FP/NEON register (`v0..v27`: scalar `s`/`d` or 128-bit `q`).
    FpReg(u32),
    /// Compile-time constant scalar integer (materialized on demand or folded as immediate).
    Imm(u64),
    /// Compile-time constant `f32` bit pattern (materialized on demand).
    ImmF32(u32),
    /// Compile-time constant `f64` bit pattern (materialized on demand).
    ImmF64(u64),
    /// Stack frame offset `[sp, #off]`.
    Stack(u32),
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
            | SsaInst::PrintU64 { .. }
            | SsaInst::PrintF64 { .. }
            | SsaInst::PrintStr { .. }
            | SsaInst::ClockNowNs { .. }
            | SsaInst::ArgvThreads { .. }
            | SsaInst::MmapFile { .. }
            | SsaInst::RunSliceJobs { .. }
            | SsaInst::SpawnThread { .. }
            | SsaInst::JoinThread { .. }
            | SsaInst::Check { .. }
    )
}

fn cmp_op_to_cond(op: SsaBinOp) -> Option<Cond> {
    match op {
        SsaBinOp::Eq => Some(Cond::Eq),
        SsaBinOp::Ne => Some(Cond::Ne),
        SsaBinOp::Lt => Some(Cond::Lo),
        SsaBinOp::Le => Some(Cond::Ls),
        SsaBinOp::Gt => Some(Cond::Hi),
        SsaBinOp::Ge => Some(Cond::Hs),
        SsaBinOp::SLt => Some(Cond::Lt),
        SsaBinOp::SLe => Some(Cond::Le),
        SsaBinOp::SGt => Some(Cond::Gt),
        SsaBinOp::SGe => Some(Cond::Ge),
        _ => None,
    }
}

/// IEEE-754 ordered floating-point comparisons after ARM64 `fcmp`:
/// - `Eq` (`Z == 1`): false on NaN
/// - `Ne` (`Z == 0`): true on NaN
/// - `Mi` (`N == 1`): ordered `<`, false on NaN
/// - `Ls` (`C == 0 || Z == 1`): ordered `<=`, false on NaN
/// - `Gt` (`Z == 0 && N == V`): ordered `>`, false on NaN
/// - `Ge` (`N == V`): ordered `>=`, false on NaN
fn fcmp_op_to_cond(op: SsaFCmpOp) -> Cond {
    match op {
        SsaFCmpOp::Eq => Cond::Eq,
        SsaFCmpOp::Ne => Cond::Ne,
        SsaFCmpOp::Lt => Cond::Mi,
        SsaFCmpOp::Le => Cond::Ls,
        SsaFCmpOp::Gt => Cond::Gt,
        SsaFCmpOp::Ge => Cond::Ge,
    }
}

fn invert_cond(c: Cond) -> Cond {
    match c {
        Cond::Eq => Cond::Ne,
        Cond::Ne => Cond::Eq,
        Cond::Lo => Cond::Hs,
        Cond::Hs => Cond::Lo,
        Cond::Mi => Cond::Pl,
        Cond::Pl => Cond::Mi,
        Cond::Vs => Cond::Vc,
        Cond::Vc => Cond::Vs,
        Cond::Ls => Cond::Hi,
        Cond::Hi => Cond::Ls,
        Cond::Lt => Cond::Ge,
        Cond::Ge => Cond::Lt,
        Cond::Le => Cond::Gt,
        Cond::Gt => Cond::Le,
    }
}

struct RuntimeLabels<'a> {
    print_u64: Label,
    print_f64: Label,
    print_str: Label,
    spawn_thread: Label,
    mmap_file: Label,
    parse_threads: Label,
    run_jobs: &'a BTreeMap<String, (Label, Label)>,
    import_syms: &'a BTreeMap<String, String>,
}

/// ARM64-only CFG cleanup:
/// 1. Thread jumps/branches through empty unconditional `Jump` blocks (e.g. WASM32 `inline_exit` wrappers).
/// 2. Coalesce `bb_a -> bb_b` whenever `bb_a` unconditionally jumps to `bb_b` and `bb_b` has `pred_cnt == 1`
///    and no block params — turning artificial multi-block inline boundaries into straight-line blocks so
///    slot aliasing and intra-block register allocation eliminate stack spills.
/// 3. Drop unreachable dead blocks and compact block IDs densely.
fn simplify_arm64_cfg(orig: &SsaFn) -> SsaFn {
    if orig.blocks.len() <= 1 {
        return orig.clone();
    }
    let mut blocks = orig.blocks.clone();
    let n = blocks.len();

    // 1. Jump-thread empty Jump-only blocks (cycle-guarded)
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
                *target = flint_ir::BlockId(fwd[target.0 as usize] as u32);
            }
            Terminator::Branch { then_bb, then_args, else_bb, else_args, .. } => {
                if then_args.is_empty() {
                    *then_bb = flint_ir::BlockId(fwd[then_bb.0 as usize] as u32);
                }
                if else_args.is_empty() {
                    *else_bb = flint_ir::BlockId(fwd[else_bb.0 as usize] as u32);
                }
            }
            _ => {}
        }
    }

    // 2. Reachability from block 0
    let mut reach = vec![false; n];
    let mut stack = vec![0usize];
    while let Some(bi) = stack.pop() {
        if reach[bi] {
            continue;
        }
        reach[bi] = true;
        match &blocks[bi].term {
            Terminator::Jump { target, .. } => stack.push(target.0 as usize),
            Terminator::Branch { then_bb, else_bb, .. } => {
                stack.push(then_bb.0 as usize);
                stack.push(else_bb.0 as usize);
            }
            Terminator::Return(_) => {}
        }
    }

    // 3. Coalesce `a -> b` when `a` jumps to `b`, `b != 0`, `b != a`, `pred_cnt[b] == 1`, `b.params.is_empty()`
    loop {
        let mut pred_cnt = vec![0usize; n];
        for bi in 0..n {
            if !reach[bi] {
                continue;
            }
            match &blocks[bi].term {
                Terminator::Jump { target, .. } => pred_cnt[target.0 as usize] += 1,
                Terminator::Branch { then_bb, else_bb, .. } => {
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
                    let moved_term = std::mem::replace(&mut blocks[ti].term, Terminator::Return(None));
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

    // 4. Compact reachable blocks into dense `0..m`, sinking cold early-exit `Return` blocks
    //    after hot loop/branch blocks so hot paths fall through with zero jump-over-return branches!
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
        blk.id = flint_ir::BlockId(ni as u32);
        new_blocks.push(blk);
    }
    for blk in &mut new_blocks {
        match &mut blk.term {
            Terminator::Jump { target, .. } => {
                *target = flint_ir::BlockId(remap[target.0 as usize] as u32);
            }
            Terminator::Branch { then_bb, else_bb, .. } => {
                *then_bb = flint_ir::BlockId(remap[then_bb.0 as usize] as u32);
                *else_bb = flint_ir::BlockId(remap[else_bb.0 as usize] as u32);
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

