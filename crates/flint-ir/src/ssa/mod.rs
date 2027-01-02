//! General-purpose block-parameter SSA IR, post-pass verifier, and optimizer.
//! Shared across all backends (`wasm32`, `arm64`, `x86-64`).

mod c_abi;
mod layout;
mod lower_buf;
mod lower_expr;
mod lower_fmt;
mod lower_gen;
mod lower_i128;
mod lower_stmt;
mod opt;
mod types;
mod verify;

pub use layout::{buf_elem_bytes_checked, field_layout, struct_layout, Layout};
pub use opt::detect_natural_loops;
pub use types::linux_so_names;
pub use types::{
    AtomicOrdering, AtomicWidth, BlockId, CAbiArg, CAbiFnSig, CStructAbi, CpuFeatureKind,
    EightbyteClass, FnOptReport, HttpServerSpec, InlineHint, LoopCodegenDiag, LoopLineCost,
    NaturalLoop, SlotId, SsaBinOp, SsaBlock, SsaFBinOp, SsaFCastKind, SsaFCmpOp, SsaFUnaryOp,
    SsaFn, SsaImport, SsaInst, SsaLink, SsaLinkKind, SsaProgram, SsaTy, Terminator,
    ValId, VecKind,
};
pub use verify::verify_ssa_program;

use c_abi::*;
use layout::*;

use flint_check::{binary_int_ty, common_int_ty, CheckedProgram, Ty};
use flint_core::{SimdWidth, TargetArch, TargetConfig};
use flint_syntax::*;
use lower_buf::*;
use lower_expr::*;
use lower_gen::*;
use lower_i128::*;
use opt::*;
use std::collections::{BTreeMap, BTreeSet};
use types::*;
use verify::*;

/// Optional bug-injection switches used exclusively by `fuzz_diff` self-validation tests
/// to verify that our differential fuzzer catches known compiler bug classes.
#[derive(Debug, Clone, Copy, Default)]
pub struct SsaFaults {
    /// Emit eager `BitAnd`/`BitOr` instead of short-circuiting control flow for `&&`/`||`.
    pub eager_and: bool,
}

pub fn lower_to_ssa(
    prog: &Program,
    checked: &CheckedProgram,
    opt_level: u8,
) -> Result<SsaProgram, String> {
    lower_to_ssa_opts(prog, checked, opt_level, false, None, false, SsaFaults::default(), TargetConfig::default_host(), None)
}

pub fn lower_to_ssa_for_target(
    prog: &Program,
    checked: &CheckedProgram,
    opt_level: u8,
    target: TargetConfig,
) -> Result<SsaProgram, String> {
    lower_to_ssa_opts(prog, checked, opt_level, false, None, false, SsaFaults::default(), target, None)
}

/// Lower a standalone module (plus its transitive imports) keeping all functions whose name
/// starts with `keep_prefix` alive as reachability roots for incremental per-module compilation.
pub fn lower_to_ssa_for_module_prefix(
    prog: &Program,
    checked: &CheckedProgram,
    opt_level: u8,
    target: TargetConfig,
    keep_prefix: &str,
) -> Result<SsaProgram, String> {
    lower_to_ssa_opts(
        prog,
        checked,
        opt_level,
        false,
        None,
        false,
        SsaFaults::default(),
        target,
        Some(keep_prefix),
    )
}

pub fn lower_to_ssa_with_faults(
    prog: &Program,
    checked: &CheckedProgram,
    opt_level: u8,
    faults: SsaFaults,
) -> Result<SsaProgram, String> {
    lower_to_ssa_opts(prog, checked, opt_level, false, None, false, faults, TargetConfig::default_host(), None)
}

pub fn lower_to_ssa_with_tests(
    prog: &Program,
    checked: &CheckedProgram,
    opt_level: u8,
) -> Result<SsaProgram, String> {
    lower_to_ssa_opts(prog, checked, opt_level, true, None, false, SsaFaults::default(), TargetConfig::default_host(), None)
}

pub fn lower_to_ssa_with_tests_for_target(
    prog: &Program,
    checked: &CheckedProgram,
    opt_level: u8,
    target: TargetConfig,
) -> Result<SsaProgram, String> {
    lower_to_ssa_opts(prog, checked, opt_level, true, None, false, SsaFaults::default(), target, None)
}

/// Lower to SSA with tests enabled, optionally filtering to only the 0-based indices
/// in `selected_tests` (referring to `Item::Test` order in `checked.mono_program.items`).
/// The synthesized harness exports `__flint_run_test(idx: i64) -> i64` and dispatches
/// `argv[1]` on native targets so a single compiled binary can execute any single test by index.
pub fn lower_to_ssa_with_selected_tests_for_target(
    prog: &Program,
    checked: &CheckedProgram,
    opt_level: u8,
    target: TargetConfig,
    selected_tests: Option<&[usize]>,
) -> Result<SsaProgram, String> {
    let argv_dispatch = target.arch != TargetArch::Wasm32;
    lower_to_ssa_opts(
        prog,
        checked,
        opt_level,
        true,
        selected_tests,
        argv_dispatch,
        SsaFaults::default(),
        target,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn lower_to_ssa_opts(
    _prog: &Program,
    checked: &CheckedProgram,
    opt_level: u8,
    include_tests: bool,
    selected_tests: Option<&[usize]>,
    argv_dispatch: bool,
    faults: SsaFaults,
    target: TargetConfig,
    keep_prefix: Option<&str>,
) -> Result<SsaProgram, String> {
    let prog = &checked.mono_program;
    let mut imports = Vec::new();
    let mut links = Vec::new();
    let mut seen_links: BTreeSet<(SsaLinkKind, String)> = BTreeSet::new();
    let mut fn_sigs: BTreeMap<String, LoweredSig> = BTreeMap::new();
    let mut rodata_strs: Vec<Vec<u8>> = Vec::new();

    // `flint-check` already collects every function referenced in value position during
    // parallel type checking; avoid a redundant single-threaded whole-AST scan here.
    let addr_taken_fns: &BTreeSet<String> = &checked.addr_taken_fns;

    let register_fn_sig = |fn_name: &str,
                           is_extern_c: bool,
                           is_export: bool,
                           fn_sigs: &mut BTreeMap<String, LoweredSig>| {
        let sig = &checked.fns[fn_name];
        let mut p_tys = Vec::new();
        let (sret_struct, sret_slice, sret_enum, sret_buf, sret_array, sret_i128, ret) = match &sig.ret {
            Ty::Struct(sn) => {
                let nwords = struct_word_count_checked(checked, sn);
                p_tys.push(SsaTy::Ptr); // hidden __sret
                (Some((sn.clone(), nwords)), false, None, false, None, None, SsaTy::Void)
            }
            Ty::SliceU8 | Ty::Slice(_) | Ty::Str => {
                p_tys.push(SsaTy::Ptr); // hidden __sret (16 bytes: ptr, len)
                (None, true, None, false, None, None, SsaTy::Void)
            }
            Ty::Enum(en) => {
                let nwords = enum_word_count(checked, en);
                p_tys.push(SsaTy::Ptr); // hidden __sret (`nwords * 8` bytes)
                (None, false, Some((en.clone(), nwords)), false, None, None, SsaTy::Void)
            }
            Ty::Buf(_) => {
                p_tys.push(SsaTy::Ptr); // hidden __sret (24 bytes: data_ptr, len, cap)
                (None, false, None, true, None, None, SsaTy::Void)
            }
            Ty::Array(elem, n) => {
                p_tys.push(SsaTy::Ptr); // hidden __sret (aligned array buffer)
                (None, false, None, false, Some(((**elem).clone(), *n)), None, SsaTy::Void)
            }
            Ty::I128 => {
                p_tys.push(SsaTy::Ptr); // hidden __sret (16 bytes: lo, hi)
                (None, false, None, false, None, Some(true), SsaTy::Void)
            }
            Ty::U128 => {
                p_tys.push(SsaTy::Ptr); // hidden __sret (16 bytes: lo, hi)
                (None, false, None, false, None, Some(false), SsaTy::Void)
            }
            other => (None, false, None, false, None, None, lower_scalar_ret_ty(other)),
        };
        let is_abi_boundary = is_extern_c || is_export;
        for (mode, _, ty) in &sig.params {
            flatten_param_tys_checked(checked, *mode, ty, is_abi_boundary, &mut p_tys);
        }
        // On native targets, every `extern "C"` definition, every address-taken C-ABI-compatible
        // function, and every `@export` function must expose a platform C-ABI entry so direct
        // calls, indirect function-pointer calls (`CallIndirectC`), and external C/Python callers
        // all agree on registers and stack slots (critical on ARM64 where internal ABI uses 14 GPRs
        // while AAPCS64 uses 8 GPRs + stack).
        let is_native = target.arch != TargetArch::Wasm32;
        let use_c_abi = is_native
            && (is_extern_c
                || (addr_taken_fns.contains(fn_name) && is_c_abi_scalar_compatible(sig)));
        let flat_c_abis = if is_native && !use_c_abi && is_export {
            let mut cabis = Vec::with_capacity(p_tys.len());
            if sret_struct.is_some()
                || sret_slice
                || sret_enum.is_some()
                || sret_buf
                || sret_array.is_some()
                || sret_i128.is_some()
            {
                cabis.push(CAbiArg::Scalar(SsaTy::Ptr, 8));
            }
            for (mode, _, ty) in &sig.params {
                flatten_c_abi_params_checked(checked, *mode, ty, is_abi_boundary, &mut cabis);
            }
            debug_assert_eq!(cabis.len(), p_tys.len());
            Some(cabis)
        } else {
            None
        };
        fn_sigs.insert(
            fn_name.to_string(),
            LoweredSig {
                ret,
                use_c_abi,
                flat_c_abis,
                is_extern_c,
                is_export,
                sret_struct,
                sret_slice,
                sret_enum,
                sret_buf,
                sret_array,
                sret_i128,
            },
        );
    };

    for item in &prog.items {
        match item {
            Item::Link(l) => {
                let kind = match l.kind {
                    LinkKind::Framework => SsaLinkKind::Framework,
                    LinkKind::Lib => SsaLinkKind::Lib,
                };
                if seen_links.insert((kind, l.name.clone())) {
                    links.push(SsaLink { kind, name: l.name.clone() });
                }
            }
            Item::ExternFn(ef) => {
                let sig = &checked.fns[&ef.name];
                let mut p_tys = Vec::new();
                for (_, _, ty) in &sig.params {
                    flatten_param_tys_checked(checked, ParamMode::Borrow, ty, true, &mut p_tys);
                }
                let (sret_struct, r_ty) = match &sig.ret {
                    Ty::Struct(sn) => {
                        let nwords = struct_word_count_checked(checked, sn);
                        (Some((sn.clone(), nwords)), SsaTy::Void)
                    }
                    other => (None, lower_scalar_ret_ty(other)),
                };
                let has_struct_abi = matches!(sig.ret, Ty::Struct(_))
                    || sig.params.iter().any(|(_, _, t)| matches!(t, Ty::Struct(_)));
                let use_c_abi = has_struct_abi
                    || (target.arch != TargetArch::Wasm32 && p_tys.len() > 6);
                fn_sigs.insert(
                    ef.name.clone(),
                    LoweredSig {
                        ret: r_ty,
                        use_c_abi,
                        flat_c_abis: None,
                        is_extern_c: true,
                        is_export: false,
                        sret_struct,
                        sret_slice: false,
                        sret_enum: None,
                        sret_buf: false,
                        sret_array: None,
                        sret_i128: None,
                    },
                );
                imports.push(SsaImport {
                    name: ef.name.clone(),
                    module: ef.import_module.clone(),
                    import_name: ef.import_name.clone(),
                    link_lib: ef.link_lib.clone(),
                    params: p_tys,
                    ret: r_ty,
                    effects: ef.effects.clone(),
                });
            }
            Item::Fn(f) if !f.is_spec => {
                register_fn_sig(&f.name, f.is_extern_c, f.export_name().is_some(), &mut fn_sigs);
            }
            Item::Impl(imp) => {
                for m in &imp.methods {
                    if !m.is_spec {
                        let mangled = flint_core::mangle_method_name(&imp.type_name, &m.name);
                        register_fn_sig(&mangled, m.is_extern_c, m.export_name().is_some(), &mut fn_sigs);
                    }
                }
            }
            _ => {}
        }
    }

    enum LowerTask<'a> {
        Fn(&'a FnDecl, String, Option<String>),
        Test(&'a TestDecl, usize, String),
    }

    let selected_set: Option<BTreeSet<usize>> =
        selected_tests.map(|s| s.iter().copied().collect());
    let mut tasks: Vec<LowerTask<'_>> = Vec::new();
    let mut http_server: Option<HttpServerSpec> = None;
    let mut test_names: Vec<(String, String)> = Vec::new();
    let mut all_test_idx: usize = 0;

    for item in &prog.items {
        match item {
            Item::Fn(f) => {
                if f.is_spec {
                    continue;
                }
                if f.name == "main" {
                    if let Some(spec) = detect_http_server_main(&f.body) {
                        http_server = Some(spec);
                        continue;
                    }
                }
                if uses_native_only_features(&f.body) {
                    continue;
                }
                tasks.push(LowerTask::Fn(f, f.name.clone(), None));
            }
            Item::Impl(imp) => {
                for m in &imp.methods {
                    if m.is_spec || uses_native_only_features(&m.body) {
                        continue;
                    }
                    let mangled = flint_core::mangle_method_name(&imp.type_name, &m.name);
                    let drop_self = if m.name == "drop" {
                        Some("self".to_string())
                    } else {
                        None
                    };
                    tasks.push(LowerTask::Fn(m, mangled, drop_self));
                }
            }
            Item::Test(t) if include_tests => {
                let this_idx = all_test_idx;
                all_test_idx += 1;
                if selected_set
                    .as_ref()
                    .is_some_and(|set| !set.contains(&this_idx))
                {
                    continue;
                }
                let t_idx = test_names.len();
                let fn_name = format!("__flint_test_{t_idx}");
                test_names.push((fn_name.clone(), t.name.clone()));
                tasks.push(LowerTask::Test(t, t_idx, fn_name));
            }
            _ => {}
        }
    }

    type LowerChunkOut = (Vec<(SsaFn, Option<FnDebugMeta>)>, Vec<SsaFn>, Vec<Vec<u8>>);
    let lower_slice = |chunk_idx: usize, slice: &[LowerTask<'_>]| -> Result<LowerChunkOut, String> {
        let mut local_funcs = Vec::with_capacity(slice.len());
        let mut local_extra: Vec<SsaFn> = Vec::new();
        let mut local_spawn_id: u32 = (chunk_idx as u32) * 100_000;
        let mut local_rodata: Vec<Vec<u8>> = Vec::new();
        for task in slice {
            match task {
                LowerTask::Fn(f, name, drop_self) => {
                    let (ssa_fn, dmeta) = lower_fn_named(
                        f,
                        name,
                        drop_self.clone(),
                        checked,
                        &fn_sigs,
                        &mut local_rodata,
                        &mut local_extra,
                        &mut local_spawn_id,
                        faults,
                        target,
                    )?;
                    local_funcs.push((ssa_fn, Some(dmeta)));
                }
                LowerTask::Test(t, t_idx, fn_name) => {
                    let synth = FnDecl {
                        attrs: Vec::new(),
                        is_pub: false,
                        is_spec: false,
                        spec_mode: flint_syntax::SpecMode::Open,
                        is_extern_c: false,
                        name: fn_name.clone(),
                        name_span: t.span,
                        type_params: Vec::new(),
                        sig_span: t.span,
                        sig_end_pos: t.span.start,
                        params: Vec::new(),
                        ret_ty: TypeExpr::Named("void".to_string()),
                        effects: Vec::new(),
                        effect_spans: Vec::new(),
                        with_span: None,
                        with_effects_end: None,
                        requires: Vec::new(),
                        ensures: Vec::new(),
                        decreases: None,
                        body: t.body.clone(),
                        proof: None,
                        span: t.span,
                    };
                    let ssa_fn = lower_test_fn(
                        &synth,
                        (*t_idx as u32 + 1) * 10 + 1,
                        checked,
                        &fn_sigs,
                        &mut local_rodata,
                        &mut local_extra,
                        &mut local_spawn_id,
                        target,
                    )?;
                    local_funcs.push((ssa_fn, None));
                }
            }
        }
        Ok((local_funcs, local_extra, local_rodata))
    };

    let threads = if tasks.len() >= 24 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 8)
    } else {
        1
    };

    let mut funcs = Vec::with_capacity(tasks.len() + 8);
    let mut extra_fns: Vec<SsaFn> = Vec::new();
    let mut fn_debug_meta: BTreeMap<String, FnDebugMeta> = BTreeMap::new();
    if threads <= 1 {
        let (local_funcs, local_extra, local_rodata) = lower_slice(0, &tasks)?;
        rodata_strs = local_rodata;
        for (ssa_fn, dmeta_opt) in local_funcs {
            if let Some(dmeta) = dmeta_opt {
                fn_debug_meta.insert(ssa_fn.name.clone(), dmeta);
            }
            funcs.push(ssa_fn);
        }
        extra_fns.extend(local_extra);
    } else {
        let chunk_size = tasks.len().div_ceil(threads);
        let parts: Vec<Result<_, String>> = std::thread::scope(|s| {
            let handles: Vec<_> = tasks
                .chunks(chunk_size)
                .enumerate()
                .map(|(ci, chunk)| s.spawn(move || lower_slice(ci, chunk)))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for part in parts {
            let (mut local_funcs, mut local_extra, local_rodata) = part?;
            let rodata_off = rodata_strs.len();
            if rodata_off > 0 && !local_rodata.is_empty() {
                for (f, _) in &mut local_funcs {
                    for blk in &mut f.blocks {
                        for inst in &mut blk.insts {
                            if let SsaInst::StrPtr { str_idx, .. } = inst {
                                *str_idx += rodata_off as u32;
                            }
                        }
                    }
                }
                for f in &mut local_extra {
                    for blk in &mut f.blocks {
                        for inst in &mut blk.insts {
                            if let SsaInst::StrPtr { str_idx, .. } = inst {
                                *str_idx += rodata_off as u32;
                            }
                        }
                    }
                }
            }
            rodata_strs.extend(local_rodata);
            for (ssa_fn, dmeta_opt) in local_funcs {
                if let Some(dmeta) = dmeta_opt {
                    fn_debug_meta.insert(ssa_fn.name.clone(), dmeta);
                }
                funcs.push(ssa_fn);
            }
            extra_fns.extend(local_extra);
        }
    }
    funcs.extend(extra_fns);

    // If building test harness, synthesize:
    // 1. `__flint_run_test(idx: i64) -> i64` (balanced binary dispatch over 0..K, exported on all targets)
    // 2. `main() -> i64` (on native targets: if `argv[1] != NULL`, parse decimal index & call `__flint_run_test(idx)`,
    //    else run all tests sequentially; on WASM32: run all tests sequentially, while JS invokes `__flint_run_test(idx)`)
    if include_tests && !test_names.is_empty() {
        // Remove any user `main` or prior harness helper so test harness owns them
        funcs.retain(|f| f.name != "main" && f.name != "__flint_run_test");
        funcs.push(synth_test_dispatch_fn(&test_names));
        funcs.push(synth_test_main_fn(&test_names, argv_dispatch));
    }

    // Synthesize shared cold helpers (pruned automatically if unused):
    // - `__flint_buf_grow`
    // - structural `eq` / `cmp_ord` / `fast_hash_of` / `sip_hash_of` helpers
    // - recursive linear drop helpers `__flint_drop__*`
    funcs.push(synth_buf_grow_fn(target.arch == TargetArch::Wasm32));
    funcs.extend(synth_intrinsic_helpers());
    funcs.extend(synth_i128_helpers());
    funcs.extend(synth_all_drop_helpers(checked, &fn_sigs));

    let mut fn_reports: BTreeMap<String, FnOptReport> = BTreeMap::new();
    let mut seen_lowered_fns: BTreeSet<String> = BTreeSet::new();
    for f in &funcs {
        if !seen_lowered_fns.insert(f.name.clone()) {
            return Err(format!("duplicate lowered SSA function symbol `{}`", f.name));
        }
        let (sb, rb) = checked.fn_bounds.get(&f.name).copied().unwrap_or((0, 0));
        let (val_hints, val_spans, slot_names) = fn_debug_meta.remove(&f.name).unwrap_or_default();
        fn_reports.insert(
            f.name.clone(),
            FnOptReport {
                inline_hint: f.inline_hint,
                ssa_insts: fn_inst_count(f),
                inlined_callees: BTreeMap::new(),
                kept_calls: BTreeMap::new(),
                static_bounds: sb,
                runtime_bounds: rb,
                val_hints,
                val_spans,
                slot_names,
            },
        );
    }

    let mut ssa_prog = SsaProgram {
        imports,
        links,
        funcs,
        rodata_strs,
        test_names,
        http_server,
        pass_log: Vec::new(),
        fn_reports,
    };
    if cfg!(debug_assertions) {
        verify_ssa_program(&ssa_prog)?;
    }
    let total_fns_before = ssa_prog.funcs.len();
    let pruned = opt_prune_unreachable_fns_with_prefix(&mut ssa_prog, keep_prefix);
    ssa_prog.pass_log.push(format!(
        "lower_to_ssa ({total_fns_before} fn(s), pruned {pruned} unreachable -> {} live, {} import(s))",
        ssa_prog.funcs.len(),
        ssa_prog.imports.len()
    ));

    if opt_level >= 1 {
        let inlined = opt_inline(&mut ssa_prog, opt_level);
        if cfg!(debug_assertions) {
            verify_ssa_program(&ssa_prog)?;
        }
        let (sroa, cprop, folded, dead_slots, eliminated) = if cfg!(debug_assertions) {
            let sroa = opt_sroa(&mut ssa_prog);
            verify_ssa_program(&ssa_prog)?;
            let cprop = opt_slot_copy_prop(&mut ssa_prog);
            verify_ssa_program(&ssa_prog)?;
            let folded = opt_const_fold(&mut ssa_prog);
            verify_ssa_program(&ssa_prog)?;
            let dead_slots = opt_dead_slot_stores(&mut ssa_prog);
            verify_ssa_program(&ssa_prog)?;
            let eliminated = opt_dce(&mut ssa_prog);
            (sroa, cprop, folded, dead_slots, eliminated)
        } else {
            opt_per_fn_pipeline_parallel(&mut ssa_prog)
        };
        if opt_level >= 2 {
            let _ = opt_prune_unreachable_fns_with_prefix(&mut ssa_prog, keep_prefix);
        }
        ssa_prog.pass_log.push(format!(
            "opt_inline ({inlined}) + opt_sroa ({sroa}) + opt_slot_cprop ({cprop}) + opt_const_fold ({folded}) + opt_dead_slots ({dead_slots}) + opt_dce ({eliminated}) -> verify_ssa: OK"
        ));
    }
    for f in &ssa_prog.funcs {
        if let Some(rep) = ssa_prog.fn_reports.get_mut(&f.name) {
            rep.ssa_insts = fn_inst_count(f);
        }
    }
    verify_ssa_program(&ssa_prog)?;

    Ok(ssa_prog)
}

fn detect_http_server_main(blk: &Block) -> Option<HttpServerSpec> {
    let mut cubin_path = "layer.cubin".to_string();
    let mut entry_name = "layer".to_string();
    let mut exprs: Vec<&Expr> = Vec::new();
    for s in &blk.stmts {
        match s {
            Stmt::Let { init, .. } | Stmt::Expr { expr: init, .. } => exprs.push(init),
            _ => {}
        }
    }
    if let Some(tail) = &blk.tail {
        exprs.push(tail);
    }
    for expr in exprs {
        if let ExprKind::MethodCall { receiver, method, args, .. } = &expr.kind {
            if matches!(&receiver.kind, ExprKind::Var(n) if n == "Cuda")
                && method == "load_cubin"
                && args.len() >= 3
            {
                if let ExprKind::Str(p) = &args[1].expr.kind {
                    cubin_path = p.clone();
                }
                if let ExprKind::Str(e) = &args[2].expr.kind {
                    entry_name = e.clone();
                }
            }
            if matches!(&receiver.kind, ExprKind::Var(n) if n == "Net")
                && method == "serve_http"
                && args.len() >= 4
            {
                let port = match &args[0].expr.kind {
                    ExprKind::Int(v) => *v as u16,
                    _ => 8080,
                };
                let handler_fn = match &args[3].expr.kind {
                    ExprKind::Var(h) => h.clone(),
                    _ => return None,
                };
                return Some(HttpServerSpec {
                    default_port: port,
                    cubin_path,
                    entry_name,
                    handler_fn,
                });
            }
        }
    }
    None
}

fn uses_native_only_features(blk: &Block) -> bool {
    for s in &blk.stmts {
        match s {
            Stmt::Let { init, .. } | Stmt::Assign { value: init, .. } | Stmt::Expr { expr: init, .. } => {
                if expr_uses_native_only(init) {
                    return true;
                }
            }
            Stmt::While { body, .. }
            | Stmt::ForRange { body, .. }
            | Stmt::Provide { body, .. }
            | Stmt::Scope { body, .. }
            | Stmt::Spawn { body, .. } => {
                if uses_native_only_features(body) {
                    return true;
                }
            }
            Stmt::If { then_blk, else_blk, .. } => {
                if uses_native_only_features(then_blk)
                    || else_blk.as_ref().is_some_and(uses_native_only_features)
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn expr_uses_native_only(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::MethodCall { receiver, .. } => {
            matches!(&receiver.kind, ExprKind::Var(n) if n == "Net" || n == "Cuda")
        }
        ExprKind::Call { args, .. } => args.iter().any(|a| expr_uses_native_only(&a.expr)),
        ExprKind::Binary { lhs, rhs, .. } => {
            expr_uses_native_only(lhs) || expr_uses_native_only(rhs)
        }
        _ => false,
    }
}

fn resolve_elem_ty(te: &TypeExpr) -> Ty {
    match te {
        TypeExpr::Named(n) => match n.as_str() {
            "i8" => Ty::I8,
            "u8" => Ty::U8,
            "i16" => Ty::I16,
            "u16" => Ty::U16,
            "i32" => Ty::I32,
            "u32" => Ty::U32,
            "i64" => Ty::I64,
            "u64" => Ty::U64,
            "i128" => Ty::I128,
            "u128" => Ty::U128,
            "isize" => Ty::Isize,
            "usize" => Ty::Usize,
            "f32" => Ty::F32,
            "f64" => Ty::F64,
            "bool" => Ty::Bool,
            "AtomicU32" => Ty::AtomicU32,
            "AtomicU64" => Ty::AtomicU64,
            "AtomicBool" => Ty::AtomicBool,
            "void" => Ty::Void,
            "FnPtr" => Ty::FnPtr(None),
            "u8x16" => Ty::U8x16,
            "u8x32" => Ty::U8x32,
            "u8x64" => Ty::U8x64,
            "i16x8" => Ty::I16x8,
            "f32x4" => Ty::F32x4,
            "f32x8" => Ty::F32x8,
            "f32x16" => Ty::F32x16,
            "f64x2" => Ty::F64x2,
            "f64x4" => Ty::F64x4,
            "f64x8" => Ty::F64x8,
            other => Ty::Struct(other.to_string()),
        },
        TypeExpr::FnPtr { params, ret, .. } => {
            let ps = params.iter().map(resolve_elem_ty).collect();
            let rt = resolve_elem_ty(ret);
            Ty::FnPtr(Some((ps, Box::new(rt))))
        }
        TypeExpr::Refined { base, lo, hi, inclusive } => {
            let hi_inc = if *inclusive { *hi } else { hi.saturating_sub(1) };
            if base == "u32" {
                Ty::RefinedUsize { lo: *lo, hi: hi_inc }
            } else {
                Ty::U64
            }
        }
        _ => Ty::U64,
    }
}

fn ty_to_ssa_scalar(ty: &Ty) -> SsaTy {
    match ty {
        Ty::Void => SsaTy::Void,
        Ty::F32 => SsaTy::F32,
        Ty::F64 | Ty::FloatLit => SsaTy::F64,
        Ty::U8x16 | Ty::U8x16Mask | Ty::I16x8 | Ty::F32x4 | Ty::F64x2 => SsaTy::V128,
        Ty::F32x8 | Ty::F64x4 | Ty::U8x32 => SsaTy::V256,
        Ty::F32x16 | Ty::F64x8 | Ty::U8x64 => SsaTy::V512,
        _ => SsaTy::I64,
    }
}

/// Returns `true` when an `inout` parameter must be lowered as a pointer to a caller cell
/// (all types that are not already passed by pointer: scalars, i128/u128, slices, Box, and 2-word enums).
/// At ABI boundaries (`extern "C"` or `@export`), `inout Slice<T>`/`inout str` keeps the flat `(ptr, len)`
/// ABI expected by C/JS/Python/WASM callers.
pub(super) fn param_is_inout_by_ptr(
    checked: &CheckedProgram,
    mode: ParamMode,
    ty: &Ty,
    is_abi_boundary: bool,
) -> bool {
    if mode != ParamMode::Inout {
        return false;
    }
    match ty {
        Ty::Struct(_) | Ty::Buf(_) | Ty::Array(_, _) | Ty::Void => false,
        Ty::SliceU8 | Ty::Slice(_) | Ty::Str => !is_abi_boundary,
        Ty::Enum(en) => enum_word_count(checked, en) == 2,
        _ => true,
    }
}

fn flatten_param_tys_checked(
    checked: &CheckedProgram,
    mode: ParamMode,
    ty: &Ty,
    is_abi_boundary: bool,
    out: &mut Vec<SsaTy>,
) {
    if param_is_inout_by_ptr(checked, mode, ty, is_abi_boundary) {
        out.push(SsaTy::Ptr);
        return;
    }
    match ty {
        Ty::SliceU8 | Ty::Slice(_) | Ty::Str => {
            out.push(SsaTy::Ptr);
            out.push(SsaTy::I64);
        }
        Ty::I128 | Ty::U128 => {
            out.push(SsaTy::I64);
            out.push(SsaTy::I64);
        }
        Ty::Array(_, _) => {
            out.push(SsaTy::Ptr);
        }
        // Structs pass a single pointer (zero-copy for Borrow, Inout, and Move!)
        Ty::Struct(_) => {
            out.push(SsaTy::Ptr);
        }
        Ty::Enum(en) => {
            if enum_word_count(checked, en) == 2 {
                out.push(SsaTy::I64); // tag (ABI-compatible with @export JS/Python/C)
                out.push(SsaTy::I64); // payload
            } else {
                out.push(SsaTy::Ptr); // multi-field / aggregate enum pointer
            }
        }
        Ty::Void => {}
        other => out.push(ty_to_ssa_scalar(other)),
    }
}

fn flatten_c_abi_params_checked(
    checked: &CheckedProgram,
    mode: ParamMode,
    ty: &Ty,
    is_abi_boundary: bool,
    out: &mut Vec<CAbiArg>,
) {
    if param_is_inout_by_ptr(checked, mode, ty, is_abi_boundary) {
        out.push(CAbiArg::Scalar(SsaTy::Ptr, 8));
        return;
    }
    match ty {
        Ty::SliceU8 | Ty::Slice(_) | Ty::Str => {
            out.push(CAbiArg::Scalar(SsaTy::Ptr, 8));
            out.push(CAbiArg::Scalar(SsaTy::I64, 8));
        }
        Ty::I128 | Ty::U128 => {
            out.push(CAbiArg::Scalar(SsaTy::I64, 8));
            out.push(CAbiArg::Scalar(SsaTy::I64, 8));
        }
        Ty::Array(_, _) | Ty::Struct(_) => {
            out.push(CAbiArg::Scalar(SsaTy::Ptr, 8));
        }
        Ty::Enum(en) => {
            if enum_word_count(checked, en) == 2 {
                out.push(CAbiArg::Scalar(SsaTy::I64, 8));
                out.push(CAbiArg::Scalar(SsaTy::I64, 8));
            } else {
                out.push(CAbiArg::Scalar(SsaTy::Ptr, 8));
            }
        }
        Ty::Void => {}
        other => out.push(CAbiArg::Scalar(
            ty_to_ssa_scalar(other),
            c_scalar_byte_size(other),
        )),
    }
}

fn lower_scalar_ret_ty(ty: &Ty) -> SsaTy {
    ty_to_ssa_scalar(ty)
}

fn expr_has_short_circuit(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Binary { op: BinOp::And | BinOp::Or, .. } => true,
        ExprKind::Binary { lhs, rhs, .. } => {
            expr_has_short_circuit(lhs) || expr_has_short_circuit(rhs)
        }
        ExprKind::Not(inner) => expr_has_short_circuit(inner),
        ExprKind::Call { args, .. } => args.iter().any(|a| expr_has_short_circuit(&a.expr)),
        ExprKind::MethodCall { receiver, args, .. } => {
            expr_has_short_circuit(receiver) || args.iter().any(|a| expr_has_short_circuit(&a.expr))
        }
        ExprKind::Index { base, index } => {
            expr_has_short_circuit(base) || expr_has_short_circuit(index)
        }
        ExprKind::ArrayLit(elems) => elems.iter().any(expr_has_short_circuit),
        ExprKind::ArrayRepeat { val, .. } => expr_has_short_circuit(val),
        _ => false,
    }
}

/// Synthesize `__flint_run_test(idx: i64) -> i64`, a balanced binary dispatch tree over
/// `__flint_test_0 .. __flint_test_{K-1}`. Returns `1` on pass; traps via `Check` if `idx >= K`.
fn synth_test_dispatch_fn(test_names: &[(String, String)]) -> SsaFn {
    let s_idx = SlotId(0);
    let mut next_val = 1u32; // ValId(0) is the `idx` parameter in bb0
    let mut nv = || -> ValId {
        let v = ValId(next_val);
        next_val += 1;
        v
    };

    let empty_block = |id: BlockId| SsaBlock {
        id,
        params: Vec::new(),
        insts: Vec::new(),
        term: Terminator::Return(None),
        is_loop_header: false,
        inline_exit: None,
    };

    let mut blocks: Vec<SsaBlock> = vec![empty_block(BlockId(0))];
    blocks[0].params = vec![(ValId(0), SsaTy::I64)];

    fn build_tree(
        lo: usize,
        hi: usize,
        s_idx: SlotId,
        test_names: &[(String, String)],
        blocks: &mut Vec<SsaBlock>,
        nv: &mut impl FnMut() -> ValId,
    ) -> BlockId {
        let my_id = BlockId(blocks.len() as u32);
        blocks.push(SsaBlock {
            id: my_id,
            params: Vec::new(),
            insts: Vec::new(),
            term: Terminator::Return(None),
            is_loop_header: false,
            inline_exit: None,
        });
        if lo + 1 == hi {
            let c1 = nv();
            blocks[my_id.0 as usize].insts = vec![
                SsaInst::Call {
                    dst: None,
                    callee: test_names[lo].0.clone(),
                    args: Vec::new(),
                    ret_ty: SsaTy::Void,
                },
                SsaInst::ConstI64 { dst: c1, val: 1 },
            ];
            blocks[my_id.0 as usize].term = Terminator::Return(Some(c1));
        } else {
            let mid = lo + (hi - lo) / 2;
            let left_bb = build_tree(lo, mid, s_idx, test_names, blocks, nv);
            let right_bb = build_tree(mid, hi, s_idx, test_names, blocks, nv);
            let v_idx = nv();
            let c_mid = nv();
            let is_lt = nv();
            blocks[my_id.0 as usize].insts = vec![
                SsaInst::SlotLoad { dst: v_idx, slot: s_idx, ty: SsaTy::I64 },
                SsaInst::ConstI64 { dst: c_mid, val: mid as u64 },
                SsaInst::BinOp { dst: is_lt, op: SsaBinOp::Lt, lhs: v_idx, rhs: c_mid },
            ];
            blocks[my_id.0 as usize].term = Terminator::Branch {
                cond: is_lt,
                then_bb: left_bb,
                then_args: Vec::new(),
                else_bb: right_bb,
                else_args: Vec::new(),
            };
        }
        my_id
    }

    let root_bb = build_tree(0, test_names.len(), s_idx, test_names, &mut blocks, &mut nv);

    let trap_id = BlockId(blocks.len() as u32);
    let c_zero = nv();
    blocks.push(SsaBlock {
        id: trap_id,
        params: Vec::new(),
        insts: vec![
            SsaInst::ConstI64 { dst: c_zero, val: 0 },
            SsaInst::Check { cond: c_zero, id: 999_999 },
        ],
        term: Terminator::Return(Some(c_zero)),
        is_loop_header: false,
        inline_exit: None,
    });

    let c_len = nv();
    let in_range = nv();
    blocks[0].insts = vec![
        SsaInst::SlotStore { slot: s_idx, val: ValId(0) },
        SsaInst::ConstI64 { dst: c_len, val: test_names.len() as u64 },
        SsaInst::BinOp { dst: in_range, op: SsaBinOp::Lt, lhs: ValId(0), rhs: c_len },
    ];
    blocks[0].term = Terminator::Branch {
        cond: in_range,
        then_bb: root_bb,
        then_args: Vec::new(),
        else_bb: trap_id,
        else_args: Vec::new(),
    };

    SsaFn {
        name: "__flint_run_test".to_string(),
        export_name: Some("__flint_run_test".to_string()),
        params: vec![("idx".to_string(), SsaTy::I64)],
        ret: SsaTy::I64,
        slots: vec![SsaTy::I64],
        inline_hint: InlineHint::Never,
        c_abi: None,
        blocks,
        next_val,
    }
}

/// Synthesize test harness `main() -> i64`.
/// - On WASM32: calls every selected test sequentially and returns count (Node invokes `__flint_run_test(idx)` directly).
/// - On native targets (`arm64`, `x86_64`): if `argv[1] != NULL`, parses unsigned decimal index and dispatches
///   to `__flint_run_test(idx)`; otherwise runs every selected test sequentially and returns count.
fn synth_test_main_fn(test_names: &[(String, String)], argv_dispatch: bool) -> SsaFn {
    if !argv_dispatch {
        let mut blk = SsaBlock {
            id: BlockId(0),
            params: Vec::new(),
            insts: Vec::new(),
            term: Terminator::Return(None),
            is_loop_header: false,
            inline_exit: None,
        };
        for (tfn, _) in test_names {
            blk.insts.push(SsaInst::Call {
                dst: None,
                callee: tfn.clone(),
                args: Vec::new(),
                ret_ty: SsaTy::Void,
            });
        }
        let ok_val = ValId(0);
        blk.insts.push(SsaInst::ConstI64 { dst: ok_val, val: test_names.len() as u64 });
        blk.term = Terminator::Return(Some(ok_val));
        return SsaFn {
            name: "main".to_string(),
            export_name: Some("main".to_string()),
            params: Vec::new(),
            ret: SsaTy::I64,
            slots: Vec::new(),
            inline_hint: InlineHint::Never,
            c_abi: None,
            blocks: vec![blk],
            next_val: 1,
        };
    }

    let s_ptr = SlotId(0);
    let s_acc = SlotId(1);
    let s_idx = SlotId(2);
    let slots = vec![SsaTy::Ptr, SsaTy::I64, SsaTy::I64];

    let mut next_val = 0u32;
    let mut nv = || -> ValId {
        let v = ValId(next_val);
        next_val += 1;
        v
    };

    // bb0: load argv[1]; if NULL -> bb1 (run all), else -> bb2 (parse decimal index)
    let p0 = nv();
    let c0 = nv();
    let is_null = nv();
    let bb0 = SsaBlock {
        id: BlockId(0),
        params: Vec::new(),
        insts: vec![
            SsaInst::ArgvPath { dst: p0 },
            SsaInst::SlotStore { slot: s_ptr, val: p0 },
            SsaInst::ConstI64 { dst: c0, val: 0 },
            SsaInst::BinOp { dst: is_null, op: SsaBinOp::Eq, lhs: p0, rhs: c0 },
        ],
        term: Terminator::Branch {
            cond: is_null,
            then_bb: BlockId(1),
            then_args: Vec::new(),
            else_bb: BlockId(2),
            else_args: Vec::new(),
        },
        is_loop_header: false,
        inline_exit: None,
    };

    // bb1: run all tests sequentially
    let mut bb1_insts = Vec::with_capacity(test_names.len() + 1);
    for (tfn, _) in test_names {
        bb1_insts.push(SsaInst::Call {
            dst: None,
            callee: tfn.clone(),
            args: Vec::new(),
            ret_ty: SsaTy::Void,
        });
    }
    let ok_all = nv();
    bb1_insts.push(SsaInst::ConstI64 { dst: ok_all, val: test_names.len() as u64 });
    let bb1 = SsaBlock {
        id: BlockId(1),
        params: Vec::new(),
        insts: bb1_insts,
        term: Terminator::Return(Some(ok_all)),
        is_loop_header: false,
        inline_exit: None,
    };

    // bb2: init decimal parser slots
    let z0 = nv();
    let bb2 = SsaBlock {
        id: BlockId(2),
        params: Vec::new(),
        insts: vec![
            SsaInst::ConstI64 { dst: z0, val: 0 },
            SsaInst::SlotStore { slot: s_acc, val: z0 },
            SsaInst::SlotStore { slot: s_idx, val: z0 },
        ],
        term: Terminator::Jump { target: BlockId(3), args: Vec::new() },
        is_loop_header: false,
        inline_exit: None,
    };

    // bb3: loop header — check argv[1][i] != 0
    let p_hdr = nv();
    let i_hdr = nv();
    let ch_hdr = nv();
    let z_hdr = nv();
    let not_nul = nv();
    let bb3 = SsaBlock {
        id: BlockId(3),
        params: Vec::new(),
        insts: vec![
            SsaInst::SlotLoad { dst: p_hdr, slot: s_ptr, ty: SsaTy::Ptr },
            SsaInst::SlotLoad { dst: i_hdr, slot: s_idx, ty: SsaTy::I64 },
            SsaInst::MemLoadU8 { dst: ch_hdr, ptr: p_hdr, idx: i_hdr },
            SsaInst::ConstI64 { dst: z_hdr, val: 0 },
            SsaInst::BinOp { dst: not_nul, op: SsaBinOp::Ne, lhs: ch_hdr, rhs: z_hdr },
        ],
        term: Terminator::Branch {
            cond: not_nul,
            then_bb: BlockId(4),
            then_args: Vec::new(),
            else_bb: BlockId(5),
            else_args: Vec::new(),
        },
        is_loop_header: true,
        inline_exit: None,
    };

    // bb4: validate ASCII digit & accumulate acc = acc * 10 + (ch - '0')
    let p_body = nv();
    let i_body = nv();
    let ch_body = nv();
    let c48 = nv();
    let digit = nv();
    let c10 = nv();
    let valid_digit = nv();
    let acc_cur = nv();
    let acc_10 = nv();
    let acc_next = nv();
    let c1 = nv();
    let i_next = nv();
    let bb4 = SsaBlock {
        id: BlockId(4),
        params: Vec::new(),
        insts: vec![
            SsaInst::SlotLoad { dst: p_body, slot: s_ptr, ty: SsaTy::Ptr },
            SsaInst::SlotLoad { dst: i_body, slot: s_idx, ty: SsaTy::I64 },
            SsaInst::MemLoadU8 { dst: ch_body, ptr: p_body, idx: i_body },
            SsaInst::ConstI64 { dst: c48, val: 48 },
            SsaInst::BinOp { dst: digit, op: SsaBinOp::Sub, lhs: ch_body, rhs: c48 },
            SsaInst::ConstI64 { dst: c10, val: 10 },
            SsaInst::BinOp { dst: valid_digit, op: SsaBinOp::Lt, lhs: digit, rhs: c10 },
            SsaInst::Check { cond: valid_digit, id: 999_998 },
            SsaInst::SlotLoad { dst: acc_cur, slot: s_acc, ty: SsaTy::I64 },
            SsaInst::BinOp { dst: acc_10, op: SsaBinOp::Mul, lhs: acc_cur, rhs: c10 },
            SsaInst::BinOp { dst: acc_next, op: SsaBinOp::Add, lhs: acc_10, rhs: digit },
            SsaInst::SlotStore { slot: s_acc, val: acc_next },
            SsaInst::ConstI64 { dst: c1, val: 1 },
            SsaInst::BinOp { dst: i_next, op: SsaBinOp::Add, lhs: i_body, rhs: c1 },
            SsaInst::SlotStore { slot: s_idx, val: i_next },
        ],
        term: Terminator::Jump { target: BlockId(3), args: Vec::new() },
        is_loop_header: false,
        inline_exit: None,
    };

    // bb5: verify at least one digit was parsed, then dispatch `__flint_run_test(acc)`
    let i_end = nv();
    let z_end = nv();
    let non_empty = nv();
    let parsed_idx = nv();
    let res = nv();
    let bb5 = SsaBlock {
        id: BlockId(5),
        params: Vec::new(),
        insts: vec![
            SsaInst::SlotLoad { dst: i_end, slot: s_idx, ty: SsaTy::I64 },
            SsaInst::ConstI64 { dst: z_end, val: 0 },
            SsaInst::BinOp { dst: non_empty, op: SsaBinOp::Gt, lhs: i_end, rhs: z_end },
            SsaInst::Check { cond: non_empty, id: 999_997 },
            SsaInst::SlotLoad { dst: parsed_idx, slot: s_acc, ty: SsaTy::I64 },
            SsaInst::Call {
                dst: Some(res),
                callee: "__flint_run_test".to_string(),
                args: vec![parsed_idx],
                ret_ty: SsaTy::I64,
            },
        ],
        term: Terminator::Return(Some(res)),
        is_loop_header: false,
        inline_exit: None,
    };

    SsaFn {
        name: "main".to_string(),
        export_name: Some("main".to_string()),
        params: Vec::new(),
        ret: SsaTy::I64,
        slots,
        inline_hint: InlineHint::Never,
        c_abi: None,
        blocks: vec![bb0, bb1, bb2, bb3, bb4, bb5],
        next_val,
    }
}

fn is_c_scalar_ty(ty: &Ty) -> bool {
    matches!(
        ty,
        Ty::U8
            | Ty::U16
            | Ty::U32
            | Ty::U64
            | Ty::Usize
            | Ty::RefinedUsize { .. }
            | Ty::I8
            | Ty::I16
            | Ty::I32
            | Ty::I64
            | Ty::Isize
            | Ty::F32
            | Ty::F64
            | Ty::FloatLit
            | Ty::Bool
            | Ty::FnPtr(_)
    )
}

fn is_c_abi_scalar_compatible(sig: &flint_check::FnSig) -> bool {
    sig.params
        .iter()
        .all(|(mode, _, ty)| *mode == ParamMode::Borrow && is_c_scalar_ty(ty))
        && (sig.ret == Ty::Void || is_c_scalar_ty(&sig.ret))
}

#[cfg(test)]
mod tests {
    /// Scan a Rust source file for every string literal matched in a `callee` dispatch
    /// (`match callee.as_str() { ... }`, `callee == "..."`, `matches!(callee.as_str(), ...)`)
    /// and verify that every free-function name (no `::`) handled specially by codegen is
    /// registered in the single shared `flint_core::BUILTIN_FREE_FN_NAMES` list.
    fn extract_free_callee_literals(src: &str) -> Vec<String> {
        let mut out = Vec::new();
        let bytes = src.as_bytes();
        let n = bytes.len();

        fn scan_str_lit(bytes: &[u8], i: usize) -> Option<(String, usize)> {
            if bytes.get(i) != Some(&b'"') {
                return None;
            }
            let mut j = i + 1;
            let mut s = String::new();
            while j < bytes.len() {
                if bytes[j] == b'\\' && j + 1 < bytes.len() {
                    s.push(bytes[j + 1] as char);
                    j += 2;
                } else if bytes[j] == b'"' {
                    return Some((s, j + 1));
                } else {
                    s.push(bytes[j] as char);
                    j += 1;
                }
            }
            None
        }

        // 1. Direct comparisons: `callee == "foo"`
        let mut pos = 0;
        while let Some(rel) = src[pos..].find("callee == \"") {
            let start = pos + rel + "callee == ".len();
            if let Some((lit, end)) = scan_str_lit(bytes, start) {
                if !lit.contains("::") {
                    out.push(lit);
                }
                pos = end;
            } else {
                pos = start + 1;
            }
        }

        // 2. `matches!(callee.as_str(), "a" | "b" ...)`
        pos = 0;
        while let Some(rel) = src[pos..].find("matches!(callee.as_str(),") {
            let mut j = pos + rel + "matches!(callee.as_str(),".len();
            let mut depth = 1usize;
            while j < n && depth > 0 {
                match bytes[j] {
                    b'(' => {
                        depth += 1;
                        j += 1;
                    }
                    b')' => {
                        depth -= 1;
                        j += 1;
                    }
                    b'"' => {
                        if let Some((lit, end)) = scan_str_lit(bytes, j) {
                            if !lit.contains("::") {
                                out.push(lit);
                            }
                            j = end;
                        } else {
                            j += 1;
                        }
                    }
                    _ => j += 1,
                }
            }
            pos = j;
        }

        // 3. `match callee.as_str() { <arm_pat> => <arm_body>, ... }`
        pos = 0;
        while let Some(rel) = src[pos..].find("match callee.as_str()") {
            let mut j = pos + rel + "match callee.as_str()".len();
            while j < n && bytes[j] != b'{' {
                j += 1;
            }
            if j >= n {
                break;
            }
            j += 1; // enter `{`
            let mut depth = 1usize;
            let mut in_pattern = true;
            while j < n && depth > 0 {
                // Skip line comments
                if bytes[j] == b'/' && bytes.get(j + 1) == Some(&b'/') {
                    while j < n && bytes[j] != b'\n' {
                        j += 1;
                    }
                    continue;
                }
                if bytes[j] == b'"' {
                    if let Some((lit, end)) = scan_str_lit(bytes, j) {
                        if depth == 1 && in_pattern && !lit.contains("::") {
                            out.push(lit);
                        }
                        j = end;
                        continue;
                    }
                }
                if depth == 1 && bytes[j] == b'=' && bytes.get(j + 1) == Some(&b'>') {
                    in_pattern = false;
                    j += 2;
                    continue;
                }
                match bytes[j] {
                    b'{' | b'(' | b'[' => {
                        depth += 1;
                        j += 1;
                    }
                    b'}' | b')' | b']' => {
                        depth -= 1;
                        j += 1;
                        if depth == 1 && bytes[j - 1] == b'}' {
                            in_pattern = true;
                        }
                    }
                    b',' if depth == 1 => {
                        in_pattern = true;
                        j += 1;
                    }
                    _ => j += 1,
                }
            }
            pos = j;
        }
        out
    }

    #[test]
    fn codegen_builtin_free_fns_are_all_in_shared_reserved_list() {
        let sources: &[(&str, &str)] = &[
            ("lower_expr.rs", include_str!("lower_expr.rs")),
            ("lower_stmt.rs", include_str!("lower_stmt.rs")),
            ("lower_i128.rs", include_str!("lower_i128.rs")),
            ("lower_gen.rs", include_str!("lower_gen.rs")),
        ];
        let mut total_checked = 0usize;
        let mut missing: Vec<String> = Vec::new();
        for (file, src) in sources {
            for name in extract_free_callee_literals(src) {
                total_checked += 1;
                if !flint_core::is_reserved_builtin_fn_name(&name) {
                    missing.push(format!("{file}: `{name}`"));
                }
            }
        }
        assert!(
            total_checked >= 25,
            "expected to scan >= 25 codegen builtin free-fn arms, only found {total_checked}"
        );
        assert!(
            missing.is_empty(),
            "codegen handles free-function builtin(s) not in flint_core::BUILTIN_FREE_FN_NAMES:\n{}",
            missing.join("\n")
        );
    }
}


