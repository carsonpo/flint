//! Independent concrete monomorphization and generic template binding for `flint-check-proof`.
//!
//! Zero shared code with `flint-proof`. Discovers EVERY concrete generic call site across the
//! entire source file (verified functions, unverified functions like `main`, `impl` methods,
//! `const`s, `test` blocks, and transitive generic-calls-generic), validates every concrete
//! type argument against the strict verified allowlist (rejecting `f32`/`f64`/
//! `str`/`Box`/unsupported types with `source-binding FAIL`), substitutes `T -> ConcreteTy`
//! throughout the parsed template AST, and binds each mangled instance (`foo$g$u64$e`,
//! `pair$g$u8$c$u64$e`, ...) for 1-to-1 VC regeneration.
//!
//! Generic verified templates with ZERO call sites in the source (e.g. `lower_bound<T>` and
//! `upper_bound<T>` in standalone `std/sort.fl`) are bound parametrically over abstract `T`.

mod expand;
mod scan;
mod scan_expr;
mod scan_primary;
mod subst;
pub(super) mod types;

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use super::ast::{AstBlock, AstExpr, AstStmt, FnContract, ParsedGenericFn, ParsedPureFn, ParsedSource, RawTy};
use super::lex::lex;

use expand::MonoState;
use scan::TokenCallScanner;
use subst::parse_instantiated_proof_steps;
use types::{
    lower_poly_param_ty, lower_poly_ret_ty, param_kind_to_raw_ty, ret_ty_to_raw_ty,
    struct_field_ty_to_raw_ty,
};

/// Bind all generic verified functions in `parsed`:
/// 1. Discover every concrete call site across all verified & unverified code in `src`.
/// 2. Validate concrete type args against the strict verified allowlist and instantiate each
///    mangled concrete function (`foo$g$u64$e`, ...), rewriting call sites in verified bodies.
/// 3. For any verified generic template with 0 call sites in `src` (e.g. `lower_bound<T>` in
///    standalone `std/sort.fl`), bind it parametrically under its unmangled name.
pub(super) fn monomorphize_and_bind_generics(src: &str, parsed: &mut ParsedSource) -> Result<(), String> {
    if parsed.generic_fns.is_empty() {
        return Ok(());
    }
    let verified_templates: BTreeMap<String, ParsedGenericFn> = parsed
        .generic_fns
        .iter()
        .filter(|(_, g)| g.has_proof || !g.ensures.is_empty() || !g.requires.is_empty() || g.decreases.is_some())
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    if verified_templates.is_empty() {
        return Ok(());
    }

    let mut fn_sigs: BTreeMap<String, (Vec<RawTy>, RawTy)> = BTreeMap::new();
    for (name, fc) in &parsed.fn_contracts {
        fn_sigs.insert(
            name.clone(),
            (
                fc.params.iter().map(|(_, pk, _)| param_kind_to_raw_ty(pk)).collect(),
                ret_ty_to_raw_ty(&fc.ret_ty),
            ),
        );
    }
    let mut method_sigs: BTreeMap<(String, String), (Vec<RawTy>, RawTy)> = BTreeMap::new();
    for ((st, mn), mc) in &parsed.methods {
        method_sigs.insert(
            (st.clone(), mn.clone()),
            (
                mc.params.iter().map(|(_, pk, _)| param_kind_to_raw_ty(pk)).collect(),
                ret_ty_to_raw_ty(&mc.ret_ty),
            ),
        );
    }
    let mut struct_fields: BTreeMap<String, Vec<(String, RawTy)>> = BTreeMap::new();
    for (sn, ps) in &parsed.structs {
        struct_fields.insert(
            sn.clone(),
            ps.fields.iter().map(|(fnm, ft)| (fnm.clone(), struct_field_ty_to_raw_ty(ft))).collect(),
        );
    }

    let initial_pure_names: Vec<String> = parsed.pure_fns.keys().cloned().collect();
    let mut state = MonoState {
        parsed,
        fn_sigs,
        method_sigs,
        struct_fields,
        generic_structs: BTreeMap::new(),
        linear_types: BTreeSet::new(),
        const_tys: BTreeMap::new(),
        verified_templates: verified_templates.clone(),
        unproven_generic_fns: BTreeMap::new(),
        generic_methods: BTreeMap::new(),
        pending_unproven_calls: VecDeque::new(),
        instantiated_templates: BTreeSet::new(),
        instantiated_names: BTreeSet::new(),
        worklist: VecDeque::new(),
    };

    // 1. Pre-scan all signatures (consts, structs, generic structs, non-generic fns/methods,
    //    unproven generic fns, and generic impl methods) BEFORE rewriting verified ASTs so
    //    verified functions calling unproven helpers/structs have full signature info!
    let toks = lex(src)?;
    let mut scanned_unproven = BTreeSet::new();
    let mut scanned_top = false;
    {
        let mut scanner = TokenCallScanner {
            toks: toks.clone(),
            i: 0,
            state: &mut state,
            scanned_unproven: BTreeSet::new(),
            scan_depth: 0,
        };
        scanner.prescan_signatures();
    }

    // 2. Rewrite all non-generic verified `pure_fns` (AST-level exact type inference & call rewriting).
    for fname in &initial_pure_names {
        state.rewrite_pure_fn(fname)?;
    }

    // 3. Scan the entire source token stream (including unverified `fn main()`, `test` blocks,
    //    `impl` methods, `const`s, and transitively through unproven generic fns/methods) so NO
    //    call to a verified generic fn can escape binding!
    loop {
        {
            let mut scanner = TokenCallScanner {
                toks: toks.clone(),
                i: 0,
                state: &mut state,
                scanned_unproven: std::mem::take(&mut scanned_unproven),
                scan_depth: 0,
            };
            if !scanned_top {
                scanner.scan_all_items()?;
                scanned_top = true;
            }
            scanner.drain_pending_unproven()?;
            scanned_unproven = scanner.scanned_unproven;
        }
        if state.worklist.is_empty() {
            break;
        }
        while let Some(mangled) = state.worklist.pop_front() {
            state.rewrite_pure_fn(&mangled)?;
        }
        if state.pending_unproven_calls.is_empty() {
            break;
        }
    }

    let instantiated_templates = state.instantiated_templates.clone();

    // 4. For any verified generic template with ZERO concrete instantiations in `src`
    //    (e.g. `lower_bound<T>` and `upper_bound<T>` in standalone `std/sort.fl`),
    //    plus any verified template transitively called polymorphically by one of them,
    //    bind it parametrically over abstract type parameters.
    let mut keep_poly: BTreeSet<String> = verified_templates
        .keys()
        .filter(|name| !instantiated_templates.contains(*name))
        .cloned()
        .collect();
    fn collect_ast_callees_expr(e: &AstExpr, out: &mut BTreeSet<String>) {
        match e {
            AstExpr::Call { callee, args, .. } => {
                out.insert(callee.clone());
                for a in args { collect_ast_callees_expr(&a.expr, out); }
            }
            AstExpr::MethodCall { recv, args, .. } => {
                collect_ast_callees_expr(recv, out);
                for a in args { collect_ast_callees_expr(&a.expr, out); }
            }
            AstExpr::Field(b, _) | AstExpr::Neg(b) | AstExpr::Not(b) | AstExpr::Cast(b, _) => {
                collect_ast_callees_expr(b, out);
            }
            AstExpr::Index(a, b)
            | AstExpr::Bin(_, a, b)
            | AstExpr::Cmp(_, a, b)
            | AstExpr::Logic { a, b, .. }
            | AstExpr::Implies(a, b)
            | AstExpr::Min(a, b)
            | AstExpr::Max(a, b) => {
                collect_ast_callees_expr(a, out);
                collect_ast_callees_expr(b, out);
            }
            AstExpr::SliceRange(a, b, c) => {
                collect_ast_callees_expr(a, out);
                collect_ast_callees_expr(b, out);
                collect_ast_callees_expr(c, out);
            }
            AstExpr::Forall { lo, hi, body, .. } | AstExpr::Exists { lo, hi, body, .. } => {
                collect_ast_callees_expr(lo, out);
                collect_ast_callees_expr(hi, out);
                collect_ast_callees_expr(body, out);
            }
            AstExpr::StructLit { fields, .. } => {
                for (_, fe) in fields { collect_ast_callees_expr(fe, out); }
            }
            AstExpr::ArrayRepeat(v, _) => collect_ast_callees_expr(v, out),
            AstExpr::EnumLit { payloads, .. } | AstExpr::ArrayLit(payloads) => {
                for p in payloads { collect_ast_callees_expr(p, out); }
            }
            AstExpr::Match { scrutinee, arms } => {
                collect_ast_callees_expr(scrutinee, out);
                for arm in arms {
                    if let Some(g) = &arm.guard { collect_ast_callees_expr(g, out); }
                    collect_ast_callees_expr(&arm.body, out);
                }
            }
            AstExpr::If { cond, then_b, else_b } => {
                collect_ast_callees_expr(cond, out);
                collect_ast_callees_block(then_b, out);
                if let Some(eb) = else_b { collect_ast_callees_block(eb, out); }
            }
            AstExpr::IfLet { scrutinee, then_b, else_b, .. } => {
                collect_ast_callees_expr(scrutinee, out);
                collect_ast_callees_block(then_b, out);
                if let Some(eb) = else_b { collect_ast_callees_block(eb, out); }
            }
            AstExpr::Block(b) => collect_ast_callees_block(b, out),
            AstExpr::Int(_) | AstExpr::Byte(_) | AstExpr::Bool(_) | AstExpr::Var(_) | AstExpr::Old(_) | AstExpr::OldPath(..) => {}
        }
    }
    fn collect_ast_callees_block(blk: &AstBlock, out: &mut BTreeSet<String>) {
        for s in &blk.stmts {
            match s {
                AstStmt::Let { init, .. } => collect_ast_callees_expr(init, out),
                AstStmt::AssignVar { val, .. } | AstStmt::AssignField { val, .. } => collect_ast_callees_expr(val, out),
                AstStmt::AssignIdx { idx, val, .. } | AstStmt::AssignFieldIdx { idx, val, .. } => {
                    collect_ast_callees_expr(idx, out);
                    collect_ast_callees_expr(val, out);
                }
                AstStmt::Return(Some(v)) | AstStmt::Check(v) | AstStmt::Expr(v) => collect_ast_callees_expr(v, out),
                AstStmt::Assert { pred, witnesses } => {
                    collect_ast_callees_expr(pred, out);
                    for w in witnesses { collect_ast_callees_expr(w, out); }
                }
                AstStmt::Witness(ws) | AstStmt::UseLemma { args: ws, .. } => {
                    for w in ws { collect_ast_callees_expr(w, out); }
                }
                AstStmt::If { cond, then_b, else_b } => {
                    collect_ast_callees_expr(cond, out);
                    collect_ast_callees_block(then_b, out);
                    if let Some(eb) = else_b { collect_ast_callees_block(eb, out); }
                }
                AstStmt::IfLet { scrutinee, then_b, else_b, .. } => {
                    collect_ast_callees_expr(scrutinee, out);
                    collect_ast_callees_block(then_b, out);
                    if let Some(eb) = else_b { collect_ast_callees_block(eb, out); }
                }
                AstStmt::While { cond, invariants, decreases, body, .. } => {
                    collect_ast_callees_expr(cond, out);
                    for inv in invariants { collect_ast_callees_expr(inv, out); }
                    if let Some(d) = decreases { collect_ast_callees_expr(d, out); }
                    collect_ast_callees_block(body, out);
                }
                AstStmt::ForRange { lo, hi, invariants, body, .. } => {
                    collect_ast_callees_expr(lo, out);
                    collect_ast_callees_expr(hi, out);
                    for inv in invariants { collect_ast_callees_expr(inv, out); }
                    collect_ast_callees_block(body, out);
                }
                AstStmt::Return(None) | AstStmt::Break(_) | AstStmt::Continue(_) => {}
            }
        }
        if let Some(t) = &blk.tail {
            collect_ast_callees_expr(t, out);
        }
    }
    loop {
        let mut changed = false;
        let snapshot: Vec<String> = keep_poly.iter().cloned().collect();
        for name in snapshot {
            if let Some(tmpl) = verified_templates.get(&name) {
                if let Ok(ref blk) = tmpl.body {
                    let mut cs = BTreeSet::new();
                    collect_ast_callees_block(blk, &mut cs);
                    for c in cs {
                        if verified_templates.contains_key(&c) && keep_poly.insert(c) {
                            changed = true;
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    let empty_subst: BTreeMap<String, RawTy> = BTreeMap::new();
    for (name, tmpl) in &verified_templates {
        if !keep_poly.contains(name) {
            continue;
        }
        let mut params = Vec::with_capacity(tmpl.params.len());
        let mut sig_parts = Vec::with_capacity(tmpl.params.len());
        let mut ok_sig = true;
        let mut fail_reason = String::new();
        for (pn, pty, is_io) in &tmpl.params {
            match lower_poly_param_ty(pty, &tmpl.type_params, &state.parsed.structs, &state.parsed.enums) {
                Ok((pk, ty_s)) => {
                    sig_parts.push(if *is_io { format!("inout {pn}: {ty_s}") } else { format!("{pn}: {ty_s}") });
                    params.push((pn.clone(), pk, *is_io));
                }
                Err(e) => {
                    ok_sig = false;
                    fail_reason = e;
                    break;
                }
            }
        }
        let ret_res = if ok_sig {
            lower_poly_ret_ty(&tmpl.ret_ty, &tmpl.type_params, &state.parsed.structs, &state.parsed.enums)
        } else {
            Err(fail_reason.clone())
        };
        let is_verified = tmpl.has_proof || !tmpl.ensures.is_empty() || tmpl.decreases.is_some();
        state.parsed.fn_names.insert(name.clone());
        if is_verified {
            state.parsed.verified_fn_names.insert(name.clone());
        }
        match ret_res {
            Ok((ret_ty, ret_sig)) => {
                let contract = FnContract {
                    display_name: name.clone(),
                    short_name: name.clone(),
                    params: params.clone(),
                    ret_ty: ret_ty.clone(),
                    has_effects: tmpl.has_effects,
                    has_proof: tmpl.has_proof,
                    requires: tmpl.requires.clone(),
                    ensures: tmpl.ensures.clone(),
                    decreases: tmpl.decreases.clone(),
                };
                state.parsed.fn_contracts.insert(name.clone(), contract);
                if !tmpl.has_proof {
                    if tmpl.decreases.is_some() {
                        return Err(format!("source-binding FAIL: `decreases` on fn `{name}` requires a `proof` block"));
                    }
                    if is_verified {
                        state.parsed.fn_parse_reasons.insert(name.clone(), "fn missing proof block".into());
                    }
                    continue;
                }
                if tmpl.has_disallowed_effects {
                    state.parsed.fn_parse_reasons.insert(name.clone(), "verified fn may only declare `with {}` or `with { Alloc }`".into());
                    continue;
                }
                let body = match &tmpl.body {
                    Ok(b) => b.clone(),
                    Err(e) => {
                        state.parsed.fn_parse_reasons.insert(name.clone(), e.clone());
                        continue;
                    }
                };
                match parse_instantiated_proof_steps(&tmpl.proof_toks, &empty_subst, &params, &ret_ty, state.parsed) {
                    Ok(steps) => {
                        state.parsed.pure_fns.insert(
                            name.clone(),
                            ParsedPureFn {
                                display_name: name.clone(),
                                type_params: tmpl.type_params.clone(),
                                param_sig: sig_parts.join(", "),
                                ret_sig,
                                params,
                                ret_ty,
                                requires: tmpl.requires.clone(),
                                ensures: tmpl.ensures.clone(),
                                decreases: tmpl.decreases.clone(),
                                body,
                                steps,
                            },
                        );
                    }
                    Err(e) => {
                        state.parsed.fn_parse_reasons.insert(name.clone(), e);
                    }
                }
            }
            Err(reason) => {
                if is_verified {
                    state.parsed.fn_parse_reasons.insert(name.clone(), reason);
                }
            }
        }
    }

    Ok(())
}
