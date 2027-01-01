//! General-purpose Floyd-Hoare Weakest-Precondition (WP) Verification Condition Generator
//! & Lean-style structured `theorem` / `lemma` proof checker.
//!
//! Works on ANY pure (`with {}`) Flint function declaring `requires` / `ensures` / `proof`
//! and ANY standalone `theorem` / `lemma` declaration.
//!
//! Generates genuine, non-circular verification conditions:
//!   - Loop base case (`Pre ∧ Path ⊢ Inv`)
//!   - Loop inductive preservation (`Inv ∧ Guard ⊢ wp(Body, Inv)` with full havoc of modified vars & arrays)
//!   - Loop termination (`Inv ∧ Guard ⊢ arith_safety(dec) ∧ dec >= 0 ∧ wp_term(Body, dec' >= 0 ∧ dec' < dec)`)
//!   - Loop exit implication (`Inv ∧ ¬Guard ⊢ Post`)
//!   - Function postcondition (`Pre ⊢ wp(Body, Ensures)`)
//!   - Modular callee preconditions (`Pre ∧ Path ⊢ callee.requires`)
//!   - Standalone `theorem`/`lemma` proofs (`intro`, `assert`, `use_lemma`, `by_cases`, `induction`, `omega`, `simp`)
//!
//! Discharges every obligation via `omega::prove_with_bounds` — zero hardcoded loop-shape shortcuts,
//! zero circular lemma dependencies, and strict rejection of unverified `sorry` by default.

mod boundaries;
mod calls;
mod consts;
mod desugar;
mod explain;
mod generic;
mod lift;
mod replay;
mod safety;
mod simd;
mod spec;
mod types;
mod wp;

pub use boundaries::{
    CallGraphAnalysis, is_executable_requires, verify_callgraph_and_termination,
    verify_no_verified_recursion, verify_unverified_callers_and_exports,
};
pub(crate) use consts::{ConstVal, eval_program_consts};
pub(crate) use generic::monomorphize_verified_generics;
pub(crate) use spec::{SpecRun, verify_spec_decls};
pub(crate) use types::{SpecKind, summarize_fn_contracts};
pub use types::{
    ParamKind, VcObligation, VcgContext, VerifiedTheorem, format_fn_signature,
    format_method_signature, format_theorem_signature,
};

use self::boundaries::{reject_nested_or_unsupported_calls, reject_shadowed_callee_calls};
use self::desugar::{alpha_rename_fn_body, desugar_nested_pure_calls};
pub(crate) use self::replay::proof_steps_contain_sorry;
use self::replay::first_sorry_span;
use self::simd::{SIMD_U8_LANES_SYM, block_uses_portable_u8xn};
use self::spec::{augment_hyps_with_recursive_spec_axioms, build_requires_spec_wf_goal};
use self::types::{
    check_fn_param_name, check_plain_name, ENTRY_DECREASES_VAR, IntType, LeafFieldKind, U64_MAX, enum_domain_axioms, expr_contains_old,
    flatten_struct_fields, is_allowed_verified_effects, old_enum_domain_axioms, old_slice_name,
    old_struct_path_var, old_var_name, param_domain_info_with_types, resolve_enum_schema,
    struct_path_var, subst_old_enum_to_var, validate_local_types_block,
    ret_leaves, validate_verified_return_type, validate_verified_type,
};
use self::explain::Why;
pub(crate) use self::explain::{out_of_time, second_look, start_item};
use self::wp::collect_modified;
use crate::bigint::BigInt;
use crate::logic::{Formula, Term};
use crate::omega;
use crate::omega_trace;
use crate::req_sat::{self, ReqSatResult};
use crate::trace::VcTrace;
use crate::{ProofItemKind, ProofRecord, VerifyOptions};
use flint_core::{Diag, Span};
use flint_syntax::*;
use std::collections::{BTreeMap, BTreeSet};

fn make_base_ctx<'a>(
    params: &[Param],
    verified_specs: &BTreeMap<String, SpecKind>,
    all_fns: BTreeMap<String, &'a FnDecl>,
    consts: &BTreeMap<String, ConstVal>,
    theorems: &'a BTreeMap<String, VerifiedTheorem>,
) -> VcgContext<'a> {
    make_base_ctx_full(
        params,
        &[],
        verified_specs,
        all_fns,
        BTreeMap::new(),
        BTreeMap::new(),
        BTreeMap::new(),
        consts,
        theorems,
    )
}

#[allow(clippy::too_many_arguments)]
fn make_base_ctx_full<'a>(
    params: &[Param],
    type_params: &[String],
    verified_specs: &BTreeMap<String, SpecKind>,
    all_fns: BTreeMap<String, &'a FnDecl>,
    structs: BTreeMap<String, &'a StructDecl>,
    enums: BTreeMap<String, &'a EnumDecl>,
    methods: BTreeMap<(String, String), &'a FnDecl>,
    consts: &BTreeMap<String, ConstVal>,
    theorems: &'a BTreeMap<String, VerifiedTheorem>,
) -> VcgContext<'a> {
    let specs = verified_specs.clone();
    let mut local_names = BTreeSet::new();
    local_names.insert("result".to_string());
    for p in params {
        local_names.insert(p.name.clone());
    }

    let mut ctx = VcgContext {
        specs,
        fn_contracts: all_fns,
        structs,
        enums,
        methods,
        consts: consts.clone(),
        local_names,
        var_struct_tys: BTreeMap::new(),
        var_enum_tys: BTreeMap::new(),
        theorems,
        domain_axioms: Vec::new(),
        fn_requires: Vec::new(),
        type_params: type_params.to_vec(),
        unsigned_vars: BTreeSet::new(),
        var_int_tys: BTreeMap::new(),
        arr_elem_int_tys: BTreeMap::new(),
        opaque_buf_vars: BTreeSet::new(),
        fn_ret_int_ty: None,
        fn_ret_is_type_param: false,
        fn_ret_enum_ty: None,
        fn_ret_buf_elem_ty: None,
        fn_ret_is_opaque_buf: false,
        arr_bounds: BTreeMap::new(),
        array_lens: BTreeMap::new(),
        simd_env: BTreeMap::new(),
        mask_env: BTreeMap::new(),
        marks: None,
        fn_ensures: Formula::True,
        rec_scc: BTreeSet::new(),
        in_contract: false,
        in_termination_wp: false,
        loop_stack: Vec::new(),
        loop_summaries: Vec::new(),
        lemmas_used: BTreeSet::new(),
        fresh_counter: 0,
    };

    for p in params {
        let (pkind, eb) = param_domain_info_with_types(&p.ty, &ctx.structs, &ctx.enums, type_params);
        match pkind {
            ParamKind::TypeParam(_) => {
                // Abstract polymorphic type parameter `T`: emit NO numeric domain bounds and
                // register NO concrete `IntType` so arithmetic/casts on `T` remain forbidden.
            }
            ParamKind::Enum(schema) => {
                ctx.register_enum_var(&p.name, &schema);
                ctx.domain_axioms.extend(enum_domain_axioms(&p.name, &schema));
                if p.mode == ParamMode::Inout {
                    ctx.register_old_enum_slot_tys(&p.name, &schema);
                    ctx.domain_axioms.extend(old_enum_domain_axioms(&p.name, &schema));
                }
            }
            ParamKind::Struct(st_name) => {
                ctx.var_struct_tys.insert(p.name.clone(), st_name.clone());
                if let Some(fields) = flatten_struct_fields(&st_name, &ctx.structs) {
                    for (path, fkind) in fields {
                        let fv = struct_path_var(&p.name, &path);
                        let ofv = old_struct_path_var(&p.name, &path);
                        match fkind {
                            LeafFieldKind::Scalar { ty: fit, lo, hi, is_unsigned } => {
                                if is_unsigned {
                                    ctx.unsigned_vars.insert(fv.clone());
                                }
                                ctx.var_int_tys.insert(fv.clone(), fit);
                                ctx.domain_axioms.push(Formula::Ge(Term::var(&fv), Term::big(lo.clone())));
                                ctx.domain_axioms.push(Formula::Le(Term::var(&fv), Term::big(hi.clone())));
                                if p.mode == ParamMode::Inout {
                                    if is_unsigned {
                                        ctx.unsigned_vars.insert(ofv.clone());
                                    }
                                    ctx.var_int_tys.insert(ofv.clone(), fit);
                                    ctx.domain_axioms.push(Formula::Ge(Term::var(&ofv), Term::big(lo)));
                                    ctx.domain_axioms.push(Formula::Le(Term::var(&ofv), Term::big(hi)));
                                }
                            }
                            LeafFieldKind::Slice { elem_ty, elem_bounds } => {
                                ctx.domain_axioms.push(Formula::Ge(Term::Len(fv.clone()), Term::int(0)));
                                ctx.domain_axioms.push(Formula::Le(Term::Len(fv.clone()), Term::int(U64_MAX)));
                                ctx.arr_bounds.insert(fv.clone(), elem_bounds.clone());
                                ctx.arr_elem_int_tys.insert(fv.clone(), elem_ty);
                                if p.mode == ParamMode::Inout {
                                    // Do NOT assume `Len(old(s.buf)) == Len(s.buf)` globally in domain_axioms;
                                    // entry substitution binds initial length soundly.
                                    ctx.domain_axioms.push(Formula::Ge(Term::Len(ofv.clone()), Term::int(0)));
                                    ctx.domain_axioms.push(Formula::Le(Term::Len(ofv.clone()), Term::int(U64_MAX)));
                                    ctx.arr_bounds.insert(ofv.clone(), elem_bounds);
                                    ctx.arr_elem_int_tys.insert(ofv, elem_ty);
                                }
                            }
                            LeafFieldKind::Array { len, elem_ty, elem_bounds } => {
                                ctx.array_lens.insert(fv.clone(), len);
                                ctx.domain_axioms.push(Formula::Eq(Term::Len(fv.clone()), Term::int(len as i128)));
                                ctx.arr_bounds.insert(fv.clone(), elem_bounds.clone());
                                ctx.arr_elem_int_tys.insert(fv.clone(), elem_ty);
                                if p.mode == ParamMode::Inout {
                                    ctx.array_lens.insert(ofv.clone(), len);
                                    ctx.domain_axioms.push(Formula::Eq(Term::Len(ofv.clone()), Term::int(len as i128)));
                                    ctx.arr_bounds.insert(ofv.clone(), elem_bounds);
                                    ctx.arr_elem_int_tys.insert(ofv, elem_ty);
                                }
                            }
                        }
                    }
                }
            }
            ParamKind::Scalar { lo, hi, is_unsigned } => {
                if is_unsigned {
                    ctx.unsigned_vars.insert(p.name.clone());
                }
                if let Some(it) = IntType::from_type_expr(&p.ty) {
                    ctx.var_int_tys.insert(p.name.clone(), it);
                }
                ctx.domain_axioms.push(Formula::Ge(Term::var(&p.name), Term::big(lo.clone())));
                ctx.domain_axioms.push(Formula::Le(Term::var(&p.name), Term::big(hi.clone())));
                if p.mode == ParamMode::Inout {
                    let ov = old_var_name(&p.name);
                    if let Some(it) = IntType::from_type_expr(&p.ty) {
                        ctx.var_int_tys.insert(ov.clone(), it);
                    }
                    ctx.domain_axioms.push(Formula::Ge(Term::var(&ov), Term::big(lo)));
                    ctx.domain_axioms.push(Formula::Le(Term::var(&ov), Term::big(hi)));
                }
            }
            ParamKind::Slice => {
                ctx.domain_axioms.push(Formula::Ge(Term::Len(p.name.clone()), Term::int(0)));
                ctx.domain_axioms.push(Formula::Le(Term::Len(p.name.clone()), Term::int(U64_MAX)));
                if let Some(ref b) = eb {
                    ctx.arr_bounds.insert(p.name.clone(), b.clone());
                }
                let elem_it = match &p.ty {
                    TypeExpr::Slice(e) | TypeExpr::Buf(e) => IntType::from_type_expr(e),
                    _ => None,
                };
                if let Some(eit) = elem_it {
                    ctx.arr_elem_int_tys.insert(p.name.clone(), eit);
                } else if matches!(
                    &p.ty,
                    TypeExpr::Buf(e) if matches!(e.as_ref(), TypeExpr::Named(n) if type_params.iter().any(|tp| tp == n))
                ) {
                    ctx.opaque_buf_vars.insert(p.name.clone());
                }
                if p.mode == ParamMode::Inout {
                    let os = old_slice_name(&p.name);
                    // Do NOT assume `Len(old(b)) == Len(b)` globally in domain_axioms:
                    // `inout Buf<T>` may change length across calls! Entry unification
                    // (`main_wp.subst_slice(__old_b, b)`) binds entry lengths soundly.
                    ctx.domain_axioms.push(Formula::Ge(Term::Len(os.clone()), Term::int(0)));
                    ctx.domain_axioms.push(Formula::Le(Term::Len(os.clone()), Term::int(U64_MAX)));
                    if let Some(b) = eb {
                        ctx.arr_bounds.insert(os.clone(), b);
                    }
                    if let Some(eit) = elem_it {
                        ctx.arr_elem_int_tys.insert(os, eit);
                    }
                }
            }
            ParamKind::Array(len) => {
                ctx.array_lens.insert(p.name.clone(), len);
                ctx.domain_axioms.push(Formula::Eq(Term::Len(p.name.clone()), Term::int(len as i128)));
                if let Some(ref b) = eb {
                    ctx.arr_bounds.insert(p.name.clone(), b.clone());
                }
                let elem_it = match &p.ty {
                    TypeExpr::Array(e, _) => IntType::from_type_expr(e),
                    _ => None,
                };
                if let Some(eit) = elem_it {
                    ctx.arr_elem_int_tys.insert(p.name.clone(), eit);
                } else if matches!(
                    &p.ty,
                    TypeExpr::Buf(e) if matches!(e.as_ref(), TypeExpr::Named(n) if type_params.iter().any(|tp| tp == n))
                ) {
                    ctx.opaque_buf_vars.insert(p.name.clone());
                }
                if p.mode == ParamMode::Inout {
                    let os = old_slice_name(&p.name);
                    ctx.array_lens.insert(os.clone(), len);
                    ctx.domain_axioms.push(Formula::Eq(Term::Len(os.clone()), Term::int(len as i128)));
                    if let Some(b) = eb {
                        ctx.arr_bounds.insert(os.clone(), b);
                    }
                    if let Some(eit) = elem_it {
                        ctx.arr_elem_int_tys.insert(os, eit);
                    }
                }
            }
        }
    }

    ctx
}

#[allow(clippy::too_many_arguments)]
fn prove_vc_maybe_traced(
    hyps: &[Formula],
    goal: &Formula,
    arr_bounds: &BTreeMap<String, (BigInt, BigInt)>,
    verified_specs: &BTreeMap<String, SpecKind>,
    opts: VerifyOptions,
    item_kind: &str,
    item_name: &str,
    obligation: &str,
    out_traces: &mut Vec<VcTrace>,
) -> Result<omega::ProofCert, String> {
    prove_vc_with_witnesses_maybe_traced(
        hyps,
        goal,
        &[],
        arr_bounds,
        verified_specs,
        opts,
        item_kind,
        item_name,
        obligation,
        out_traces,
    )
}

#[allow(clippy::too_many_arguments)]
fn prove_vc_with_witnesses_maybe_traced(
    hyps: &[Formula],
    goal: &Formula,
    witnesses: &[Term],
    arr_bounds: &BTreeMap<String, (BigInt, BigInt)>,
    verified_specs: &BTreeMap<String, SpecKind>,
    opts: VerifyOptions,
    item_kind: &str,
    item_name: &str,
    obligation: &str,
    out_traces: &mut Vec<VcTrace>,
) -> Result<omega::ProofCert, String> {
    match explain::next_proof() {
        Some(true) => {
            return Ok(omega::ProofCert { method: String::new(), branches_closed: 0, unfolded_steps: 0, forall_insts: 0 });
        }
        Some(false) => return Err("not proved".to_string()),
        None => {}
    }
    let aug_hyps = augment_hyps_with_recursive_spec_axioms(hyps, goal, verified_specs);
    let slow_vc_ms: Option<u128> = std::env::var("FLINT_SLOW_VC_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u128>().ok());
    let t0 = slow_vc_ms.map(|_| std::time::Instant::now());
    let res = if opts.emit_trace {
        match omega_trace::prove_with_bounds_and_witnesses_traced(
            &aug_hyps, goal, witnesses, arr_bounds,
        ) {
            Ok((cert, proof)) => {
                out_traces.push(VcTrace {
                    item_kind: item_kind.to_string(),
                    item_name: item_name.to_string(),
                    obligation: obligation.to_string(),
                    arr_bounds: arr_bounds.clone(),
                    hyps: aug_hyps,
                    goal: goal.clone(),
                    proof,
                });
                Ok(cert)
            }
            Err(e) => Err(e),
        }
    } else {
        // The search that writes a trace takes other splits, and it can find a proof that the fast
        // search does not find. Try it before a failure, so that `check` and `build` prove all
        // that `explain --proof` proves.
        omega::prove_with_bounds_and_witnesses(&aug_hyps, goal, witnesses, arr_bounds).or_else(|e| {
            omega_trace::prove_with_bounds_and_witnesses_traced(&aug_hyps, goal, witnesses, arr_bounds)
                .map(|(cert, _)| cert)
                .map_err(|_| e)
        })
    };
    if let (Some(thresh), Some(start)) = (slow_vc_ms, t0) {
        let ms = start.elapsed().as_millis();
        if ms >= thresh {
            match &res {
                Ok(cert) => eprintln!(
                    "[flint-proof slow VC] {item_kind} `{item_name}::{obligation}` took {ms} ms ({} branch(es), {})",
                    cert.branches_closed, cert.method
                ),
                Err(e) => eprintln!(
                    "[flint-proof slow VC] {item_kind} `{item_name}::{obligation}` FAILED after {ms} ms: {e}"
                ),
            }
        }
    }
    res
}

/// The `W401` warning of an item, at its `requires` clauses. The proof cache keeps only the message.
pub(crate) fn requires_warning(message: String, fallback_span: Span, req_exprs: &[Expr]) -> Diag {
    let primary_span = req_exprs.first().map(|e| e.span).unwrap_or(fallback_span);
    let mut w = Diag::warning("W401", primary_span, message);
    for extra in req_exprs.iter().skip(1) {
        w = w.with_secondary_label(extra.span, "additional `requires` clause");
    }
    w
}

#[allow(clippy::too_many_arguments)]
fn check_item_requires_sat(
    kind: &str,
    display_name: &str,
    fallback_span: Span,
    req_exprs: &[Expr],
    domain_axioms: &[Formula],
    req_formulas: &[Formula],
    arr_bounds: &BTreeMap<String, (BigInt, BigInt)>,
    warnings: &mut Vec<Diag>,
) -> Result<(), Diag> {
    if req_formulas.is_empty() {
        return Ok(());
    }
    let primary_span = req_exprs.first().map(|e| e.span).unwrap_or(fallback_span);
    match req_sat::check_requires_satisfiable(domain_axioms, req_formulas, arr_bounds) {
        ReqSatResult::Sat => Ok(()),
        ReqSatResult::Unsat(reason) => {
            let mut d = Diag::error(
                "F401",
                primary_span,
                format!(
                    "contradictory `requires` in {kind} `{display_name}`: preconditions cannot all be true simultaneously ({reason})"
                ),
            );
            for extra in req_exprs.iter().skip(1) {
                d = d.with_secondary_label(extra.span, "additional `requires` clause");
            }
            d = d.with_note(
                "contradictory `requires` would make every postcondition vacuously provable",
            );
            Err(d)
        }
        ReqSatResult::Unknown(reason) => {
            let w = requires_warning(
                format!(
                    "satisfiability of `requires` in {kind} `{display_name}` could not be confirmed: {reason}"
                ),
                fallback_span,
                req_exprs,
            );
            warnings.push(w);
            Ok(())
        }
    }
}

fn find_unknown_call_in_unverified_requires(
    e: &Expr,
    all_fns: &BTreeMap<String, &FnDecl>,
    verified_specs: &BTreeMap<String, SpecKind>,
    enums: &BTreeMap<String, &EnumDecl>,
) -> Option<(Span, String)> {
    match &e.kind {
        ExprKind::Call { callee, args, .. } => {
            let is_known_builtin = matches!(
                callee.as_str(),
                "old"
                    | "min"
                    | "max"
                    | "select"
                    | "cmp_ord"
                    | "trailing_zeros"
                    | "u8xN::lanes"
                    | "Some"
                    | "None"
                    | "Option::Some"
                    | "Option::None"
                    | "Ok"
                    | "Err"
                    | "Result::Ok"
                    | "Result::Err"
            );
            let is_enum_ctor = callee
                .split_once("::")
                .is_some_and(|(en, vn)| enums.get(en).is_some_and(|ed| ed.variants.iter().any(|v| v.name == vn)));
            if !is_known_builtin
                && !is_enum_ctor
                && !all_fns.contains_key(callee)
                && !verified_specs.contains_key(callee)
            {
                return Some((e.span, callee.clone()));
            }
            for a in args {
                if let Some(hit) =
                    find_unknown_call_in_unverified_requires(&a.expr, all_fns, verified_specs, enums)
                {
                    return Some(hit);
                }
            }
            None
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            find_unknown_call_in_unverified_requires(lhs, all_fns, verified_specs, enums)
                .or_else(|| find_unknown_call_in_unverified_requires(rhs, all_fns, verified_specs, enums))
        }
        ExprKind::Not(inner) | ExprKind::Neg(inner) | ExprKind::Cast { expr: inner, .. } => {
            find_unknown_call_in_unverified_requires(inner, all_fns, verified_specs, enums)
        }
        ExprKind::Index { base, index } => {
            find_unknown_call_in_unverified_requires(base, all_fns, verified_specs, enums)
                .or_else(|| find_unknown_call_in_unverified_requires(index, all_fns, verified_specs, enums))
        }
        ExprKind::Field { base, .. } => {
            find_unknown_call_in_unverified_requires(base, all_fns, verified_specs, enums)
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            if let Some(hit) = find_unknown_call_in_unverified_requires(receiver, all_fns, verified_specs, enums) {
                return Some(hit);
            }
            for a in args {
                if let Some(hit) =
                    find_unknown_call_in_unverified_requires(&a.expr, all_fns, verified_specs, enums)
                {
                    return Some(hit);
                }
            }
            None
        }
        ExprKind::Forall { lo, hi, body, .. } | ExprKind::Exists { lo, hi, body, .. } => {
            find_unknown_call_in_unverified_requires(lo, all_fns, verified_specs, enums)
                .or_else(|| find_unknown_call_in_unverified_requires(hi, all_fns, verified_specs, enums))
                .or_else(|| find_unknown_call_in_unverified_requires(body, all_fns, verified_specs, enums))
        }
        ExprKind::If { cond, then_blk, else_blk } => {
            find_unknown_call_in_unverified_requires(cond, all_fns, verified_specs, enums)
                .or_else(|| {
                    then_blk.tail.as_deref().and_then(|t| {
                        find_unknown_call_in_unverified_requires(t, all_fns, verified_specs, enums)
                    })
                })
                .or_else(|| {
                    else_blk.as_ref().and_then(|eb| {
                        eb.tail.as_deref().and_then(|t| {
                            find_unknown_call_in_unverified_requires(t, all_fns, verified_specs, enums)
                        })
                    })
                })
        }
        _ => None,
    }
}

/// Check `requires` satisfiability on an unverified function/method that declares `requires`
/// without `ensures`/`proof` (whenever its parameters and `requires` lift cleanly).
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_unverified_fn_requires(
    f: &FnDecl,
    impl_type: Option<&str>,
    verified_specs: &BTreeMap<String, SpecKind>,
    all_fns: &BTreeMap<String, &FnDecl>,
    structs: &BTreeMap<String, &StructDecl>,
    enums: &BTreeMap<String, &EnumDecl>,
    methods: &BTreeMap<(String, String), &FnDecl>,
    consts: &BTreeMap<String, ConstVal>,
    verified_theorems: &BTreeMap<String, VerifiedTheorem>,
    diags: &mut Vec<Diag>,
    warnings: &mut Vec<Diag>,
) {
    if f.decreases.is_some() {
        diags.push(Diag::error(
            "F401",
            f.name_span,
            "`decreases` clause on a function requires a `proof { ... }` block".to_string(),
        ));
        return;
    }
    if f.requires.is_empty() {
        return;
    }
    for p in &f.params {
        if check_fn_param_name(&p.name).and_then(|()| validate_verified_type(&p.ty, structs, enums, &f.type_params, true, false, false)).is_err() {
            return;
        }
    }
    let display_name = match impl_type {
        Some(ty) => format!("{ty}::{}", f.name),
        None => f.name.clone(),
    };
    let mut ctx = make_base_ctx_full(
        &f.params,
        &f.type_params,
        verified_specs,
        all_fns.clone(),
        structs.clone(),
        enums.clone(),
        methods.clone(),
        consts,
        verified_theorems,
    );
    ctx.in_contract = true;
    let mut req_formulas = Vec::with_capacity(f.requires.len());
    let mut had_non_liftable_valid = false;
    for req in &f.requires {
        if let Some((bad_span, bad_callee)) =
            find_unknown_call_in_unverified_requires(req, all_fns, verified_specs, enums)
        {
            diags.push(Diag::error(
                "F401",
                bad_span,
                format!("unknown function `{bad_callee}` in contract/specification"),
            ));
            return;
        }
        match ctx.lift_formula(req) {
            Ok(rf) => req_formulas.push(rf),
            Err(_) => {
                had_non_liftable_valid = true;
            }
        }
    }
    if had_non_liftable_valid {
        return;
    }
    let kind = if impl_type.is_some() { "method" } else { "function" };
    if let Err(d) = check_item_requires_sat(
        kind,
        &display_name,
        f.name_span,
        &f.requires,
        &ctx.domain_axioms,
        &req_formulas,
        &ctx.arr_bounds,
        warnings,
    ) {
        diags.push(d);
    }
}

/// Extract a theorem/lemma's signature (`VerifiedTheorem` + formatted `requires`/`ensures`)
/// without running the proof solver, enabling parallel verification of theorems and functions
/// while preserving strict non-circular declaration order.
pub(crate) fn extract_theorem_signature(
    t: &TheoremDecl,
    verified_specs: &BTreeMap<String, SpecKind>,
    enums: &BTreeMap<String, &EnumDecl>,
    consts: &BTreeMap<String, ConstVal>,
    verified_theorems: &BTreeMap<String, VerifiedTheorem>,
) -> Result<(VerifiedTheorem, Vec<String>, Vec<String>, String), Diag> {
    if t.ensures.is_empty() {
        return Err(Diag::error(
            "F401",
            t.name_span,
            format!("theorem `{}` must declare at least one `ensures` goal", t.name),
        ));
    }
    if t.proof.is_empty() {
        return Err(Diag::error(
            "F401",
            t.name_span,
            format!("theorem `{}` has an empty proof block", t.name),
        ));
    }

    let mut seen_params = BTreeSet::new();
    for p in &t.params {
        if !seen_params.insert(p.name.as_str()) {
            return Err(Diag::error(
                "F401",
                p.span,
                format!("duplicate parameter `{}` in theorem `{}`", p.name, t.name),
            ));
        }
        if let Err(msg) =
            check_plain_name(&p.name).and_then(|()| validate_verified_type(&p.ty, &BTreeMap::new(), enums, &[], true, false, false))
        {
            return Err(Diag::error(
                "F401",
                p.span,
                format!("theorem `{}`: {msg}", t.name),
            ));
        }
    }

    let mut ctx = make_base_ctx_full(
        &t.params,
        &[],
        verified_specs,
        BTreeMap::new(),
        BTreeMap::new(),
        enums.clone(),
        BTreeMap::new(),
        consts,
        verified_theorems,
    );
    ctx.in_contract = true;

    let mut param_kinds = Vec::with_capacity(t.params.len());
    for p in &t.params {
        let (pk, _) = param_domain_info_with_types(&p.ty, &BTreeMap::new(), enums, &[]);
        param_kinds.push((p.name.clone(), pk));
    }

    let mut thm_reqs = Vec::new();
    let mut req_strs = Vec::new();
    for req in &t.requires {
        let rf = ctx
            .lift_formula(req)
            .map_err(|m| Diag::error("F401", req.span, m))?;
        req_strs.push(rf.to_string());
        thm_reqs.push(rf);
    }

    let mut thm_enss = Vec::new();
    let mut ens_strs = Vec::new();
    for ens in &t.ensures {
        let ef = ctx
            .lift_formula(ens)
            .map_err(|m| Diag::error("F401", ens.span, m))?;
        ens_strs.push(ef.to_string());
        thm_enss.push(ef);
    }

    let vt = VerifiedTheorem {
        name: t.name.clone(),
        is_lemma: t.is_lemma,
        params: param_kinds,
        requires: thm_reqs,
        ensures: thm_enss,
        sorry_count: 0,
    };
    Ok((vt, req_strs, ens_strs, format_theorem_signature(t)))
}

/// Verify a standalone `theorem` or `lemma` declaration using its Lean-style proof script.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_theorem(
    t: &TheoremDecl,
    verified_specs: &BTreeMap<String, SpecKind>,
    enums: &BTreeMap<String, &EnumDecl>,
    consts: &BTreeMap<String, ConstVal>,
    verified_theorems: &BTreeMap<String, VerifiedTheorem>,
    opts: VerifyOptions,
    explain: bool,
    content_hash: String,
    out_traces: &mut Vec<VcTrace>,
    warnings: &mut Vec<Diag>,
) -> Result<(VerifiedTheorem, ProofRecord), Diag> {
    if t.ensures.is_empty() {
        return Err(Diag::error(
            "F401",
            t.name_span,
            format!("theorem `{}` must declare at least one `ensures` goal", t.name),
        ));
    }
    if t.proof.is_empty() {
        return Err(Diag::error(
            "F401",
            t.name_span,
            format!("theorem `{}` has an empty proof block", t.name),
        ));
    }

    // Reject duplicate parameter names and unsupported types in theorems/lemmas.
    let mut seen_params = BTreeSet::new();
    for p in &t.params {
        if !seen_params.insert(p.name.as_str()) {
            return Err(Diag::error(
                "F401",
                p.span,
                format!("duplicate parameter `{}` in theorem `{}`", p.name, t.name),
            ));
        }
        if let Err(msg) = check_plain_name(&p.name).and_then(|()| validate_verified_type(&p.ty, &BTreeMap::new(), enums, &[], true, false, false)) {
            return Err(Diag::error(
                "F401",
                p.span,
                format!("theorem `{}`: {msg}", t.name),
            ));
        }
    }

    let mut ctx = make_base_ctx_full(
        &t.params,
        &[],
        verified_specs,
        BTreeMap::new(),
        BTreeMap::new(),
        enums.clone(),
        BTreeMap::new(),
        consts,
        verified_theorems,
    );
    ctx.in_contract = true;
    ctx.marks = explain.then(Default::default);

    let mut param_kinds = Vec::with_capacity(t.params.len());
    for p in &t.params {
        let (pk, _) = param_domain_info_with_types(&p.ty, &BTreeMap::new(), enums, &[]);
        param_kinds.push((p.name.clone(), pk));
    }

    let mut thm_reqs = Vec::new();
    let mut req_strs = Vec::new();
    let mut shift_safety_goals = Vec::new();
    for req in &t.requires {
        let mut s_obs = Vec::new();
        ctx.collect_contract_shift_safety(req, &mut s_obs)
            .map_err(|m| Diag::error("F401", req.span, m))?;
        if !s_obs.is_empty() {
            shift_safety_goals.push(Formula::implies(
                Formula::and(thm_reqs.clone()),
                Formula::and(s_obs),
            ));
        }
        let rf = ctx.lift_formula(req).map_err(|m| Diag::error("F401", req.span, m))?;
        req_strs.push(rf.to_string());
        thm_reqs.push(rf);
    }

    let item_kind = if t.is_lemma { "lemma" } else { "theorem" };
    let mut obligations = Vec::new();
    if let Some(wf_goal) = build_requires_spec_wf_goal(&ctx, &t.requires, &thm_reqs)
        .map_err(|m| Diag::error("F401", t.name_span, m))?
    {
        let cert = prove_vc_maybe_traced(
            &ctx.domain_axioms,
            &wf_goal,
            &ctx.arr_bounds,
            verified_specs,
            opts,
            item_kind,
            &t.name,
            "requires_spec_wf",
            out_traces,
        )
        .map_err(|msg| {
            Diag::error(
                "F401",
                t.name_span,
                format!("{item_kind} `{}` requires `spec fn` precondition failed: {msg}", t.name),
            )
        })?;
        obligations.push(format!("requires_spec_wf [{}]", cert.method));
    }

    check_item_requires_sat(
        item_kind,
        &t.name,
        t.name_span,
        &t.requires,
        &ctx.domain_axioms,
        &thm_reqs,
        &ctx.arr_bounds,
        warnings,
    )?;

    let mut thm_enss = Vec::new();
    let mut ens_strs = Vec::new();
    let mut ens_spec_reqs = Vec::new();
    let mut ens_safety = Vec::new();
    for ens in &t.ensures {
        ctx.collect_spec_call_reqs(ens, &mut ens_spec_reqs)
            .map_err(|m| Diag::error("F401", ens.span, m))?;
        ctx.collect_contract_nonlinear_safety(ens, &mut ens_safety)
            .map_err(|m| Diag::error("F401", ens.span, m))?;
        let mut s_obs = Vec::new();
        ctx.collect_contract_shift_safety(ens, &mut s_obs)
            .map_err(|m| Diag::error("F401", ens.span, m))?;
        if !s_obs.is_empty() {
            shift_safety_goals.push(Formula::implies(
                Formula::and(thm_reqs.clone()),
                Formula::and(s_obs),
            ));
        }
        let ef = ctx.lift_formula(ens).map_err(|m| Diag::error("F401", ens.span, m))?;
        ens_strs.push(ef.to_string());
        thm_enss.push(ef);
    }

    if !shift_safety_goals.is_empty() {
        let ss_goal = Formula::and(shift_safety_goals);
        let cert = prove_vc_maybe_traced(
            &ctx.domain_axioms,
            &ss_goal,
            &ctx.arr_bounds,
            verified_specs,
            opts,
            item_kind,
            &t.name,
            "contract_shift_safety",
            out_traces,
        )
        .map_err(|msg| {
            Diag::error(
                "F401",
                t.name_span,
                format!("{item_kind} `{}` shift safety failed: {msg}", t.name),
            )
        })?;
        obligations.push(format!("contract_shift_safety [{}]", cert.method));
    }

    let mut base_hyps = ctx.domain_axioms.clone();
    base_hyps.extend(thm_reqs.iter().cloned());
    if !ens_spec_reqs.is_empty() {
        let ewf = Formula::and(ens_spec_reqs);
        let cert = prove_vc_maybe_traced(
            &base_hyps,
            &ewf,
            &ctx.arr_bounds,
            verified_specs,
            opts,
            item_kind,
            &t.name,
            "ensures_spec_wf",
            out_traces,
        )
        .map_err(|msg| {
            Diag::error(
                "F401",
                t.name_span,
                format!("{item_kind} `{}` ensures `spec fn` precondition failed: {msg}", t.name),
            )
        })?;
        obligations.push(format!("ensures_spec_wf [{}]", cert.method));
    }
    let goal = Formula::and(t.ensures.iter().zip(&thm_enss).map(|(e, f)| ctx.mark_expr(e, f.clone(), Why::Ensures)).collect());

    let mut sorry_count = 0usize;
    if !ens_safety.is_empty() {
        let safety_goal = Formula::and(ens_safety);
        match prove_vc_maybe_traced(
            &base_hyps,
            &safety_goal,
            &ctx.arr_bounds,
            verified_specs,
            opts,
            item_kind,
            &t.name,
            "ensures_safety",
            out_traces,
        ) {
            Ok(cert) => obligations.push(format!("ensures_safety [{}]", cert.method)),
            Err(reason) => {
                return Err(Diag::error(
                    "F401",
                    t.name_span,
                    format!(
                        "{item_kind} `{}` nonlinear arithmetic overflow/safety failed: {reason}",
                        t.name
                    ),
                )
                .with_note(format!("required safety obligation: {safety_goal}")));
            }
        }
    }
    let closed = ctx.exec_proof_steps(
        &t.proof,
        &param_kinds,
        &thm_reqs,
        base_hyps,
        goal,
        item_kind,
        &t.name,
        "goal",
        opts,
        &mut obligations,
        &mut sorry_count,
        out_traces,
    )?;

    if !closed {
        return Err(Diag::error(
            "F401",
            t.span,
            format!(
                "theorem `{}` proof block did not close the goal (end with `omega` or `simp`)",
                t.name
            ),
        ));
    }

    let verified = VerifiedTheorem {
        name: t.name.clone(),
        is_lemma: t.is_lemma,
        params: param_kinds,
        requires: thm_reqs,
        ensures: thm_enss,
        sorry_count,
    };

    let rec = ProofRecord {
        kind: if t.is_lemma { ProofItemKind::Lemma } else { ProofItemKind::Theorem },
        fn_name: t.name.clone(),
        signature: format_theorem_signature(t),
        requires: req_strs,
        ensures: ens_strs,
        loops: Vec::new(),
        lemmas_used: ctx.lemmas_used.into_iter().collect(),
        unproven_termination_deps: Vec::new(),
        sorry_count,
        content_hash,
        cache_hit: false,
            time: std::time::Duration::ZERO,
        obligations,
    };

    Ok((verified, rec))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_fn_vcg(
    f: &FnDecl,
    impl_type: Option<&str>,
    all_specs: &BTreeMap<String, &FnDecl>,
    verified_specs: &BTreeMap<String, SpecKind>,
    all_fns: &BTreeMap<String, &FnDecl>,
    structs: &BTreeMap<String, &StructDecl>,
    enums: &BTreeMap<String, &EnumDecl>,
    methods: &BTreeMap<(String, String), &FnDecl>,
    consts: &BTreeMap<String, ConstVal>,
    verified_theorems: &BTreeMap<String, VerifiedTheorem>,
    rec_scc: &BTreeSet<String>,
    opts: VerifyOptions,
    explain: bool,
    content_hash: String,
    out_traces: &mut Vec<VcTrace>,
    warnings: &mut Vec<Diag>,
) -> Result<ProofRecord, Diag> {
    let display_name = match impl_type {
        Some(ty) => format!("{ty}::{}", f.name),
        None => f.name.clone(),
    };
    if !is_allowed_verified_effects(&f.effects) {
        return Err(Diag::error(
            "F401",
            f.name_span,
            format!(
                "verified function `{display_name}` may only declare `with {{}}` or `with {{ Alloc }}`, found effects {:?}",
                f.effects
            ),
        ));
    }

    let Some(proof_steps) = &f.proof else {
        return Err(Diag::error(
            "F401",
            f.name_span,
            format!("function `{display_name}` declares contracts without a `proof {{ ... }}` block"),
        )
        .with_note(
            "Flint never silently downgrades `ensures` to a runtime trap; supply `proof { omega }` or `proof { omega; simp }`",
        ));
    };

    if proof_steps.is_empty() {
        return Err(Diag::error(
            "F401",
            f.name_span,
            format!("function `{display_name}` has an empty `proof {{}}` block"),
        ));
    }

    // Reject duplicate parameter names and unsupported parameter/return types via strict allowlist.
    let mut seen_params = BTreeSet::new();
    for p in &f.params {
        if !seen_params.insert(p.name.as_str()) {
            return Err(Diag::error(
                "F401",
                p.span,
                format!("duplicate parameter `{}` in verified function `{display_name}`", p.name),
            ));
        }
        if let Err(msg) = check_fn_param_name(&p.name).and_then(|()| validate_verified_type(&p.ty, structs, enums, &f.type_params, true, false, false)) {
            return Err(Diag::error(
                "F401",
                p.span,
                format!("verified function `{display_name}` parameter `{}`: {msg}", p.name),
            ));
        }
    }
    if let Err(msg) = validate_verified_return_type(&f.ret_ty, structs, enums, &f.type_params) {
        return Err(Diag::error(
            "F401",
            f.name_span,
            format!("verified function `{display_name}` return type: {msg}"),
        ));
    }

    let mut ctx = make_base_ctx_full(
        &f.params,
        &f.type_params,
        verified_specs,
        all_fns.clone(),
        structs.clone(),
        enums.clone(),
        methods.clone(),
        consts,
        verified_theorems,
    );
    ctx.fn_ret_int_ty = IntType::from_type_expr(&f.ret_ty);
    ctx.fn_ret_is_type_param = matches!(&f.ret_ty, TypeExpr::Named(n) if f.type_params.iter().any(|tp| tp == n));
    ctx.rec_scc = rec_scc.clone();
    if let Some(es) = resolve_enum_schema(&f.ret_ty, enums, structs) {
        ctx.register_enum_slot_tys("result", &es);
        ctx.fn_ret_enum_ty = Some(es);
    } else if ret_leaves(&f.ret_ty, structs).is_some() {
        ctx.register_ret_leaves("result", &f.ret_ty);
    } else if let TypeExpr::Buf(elem) = &f.ret_ty {
        if let Some(et) = IntType::from_type_expr(elem) {
            ctx.fn_ret_buf_elem_ty = Some(et);
            ctx.arr_elem_int_tys.insert("result".to_string(), et);
            ctx.arr_bounds.insert("result".to_string(), et.bounds());
        } else if matches!(elem.as_ref(), TypeExpr::Named(n) if f.type_params.iter().any(|tp| tp == n)) {
            ctx.fn_ret_is_opaque_buf = true;
            ctx.opaque_buf_vars.insert("result".to_string());
        }
    }

    // Reject calls to local variables or parameters BEFORE alpha-renaming so a local binding
    // shadowing a global function/builtin/enum variant can never silently resolve to the global!
    reject_shadowed_callee_calls(f).map_err(|(sp, msg)| Diag::error("F401", sp, msg))?;

    // P1.2: Alpha-rename all lexical `let` bindings into fresh unique names per scope so
    // shadowing a parameter (`let n = 3`) or an outer variable in an inner block (`if ... { let r = 0 }`)
    // can never alias or overwrite the outer binding in WP substitution!
    let renamed = alpha_rename_fn_body(&f.body, &f.params);

    // Upgrade 2A: ANF-desugar nested PURE function/method calls inside expressions
    // (`f(g(x))` -> `let __pc_0 = g(x); f(__pc_0)` and short-circuit `if a && g(x)`) while
    // STRICTLY never hoisting `inout` calls (preserving P1.3 soundness)!
    let body = desugar_nested_pure_calls(&renamed, &f.params, all_fns, structs, enums, methods);

    // Reject unsupported local type annotations (`let x: f64 = ...`, `let b: Buf<f32> = ...`, etc.).
    validate_local_types_block(&body, structs, enums, &f.type_params)
        .map_err(|(sp, msg)| Diag::error("F401", sp, format!("verified function `{display_name}`: {msg}")))?;

    // P1.3 root guard: reject any remaining nested/unsupported call or `inout` call embedded
    // in sub-expressions (if/while/else-if conditions, &&/||, call args, match scrutinees, etc.).
    reject_nested_or_unsupported_calls(&body, &f.params, all_fns, all_specs, structs, enums, methods)
        .map_err(|(sp, msg)| Diag::error("F401", sp, msg))?;

    // Collect local variable exact `IntType`, struct types, enum types, and array info on the desugared body
    ctx.collect_local_types_block(&body);

    let mut param_kinds = Vec::with_capacity(f.params.len());
    for p in &f.params {
        let (pk, _) = param_domain_info_with_types(&p.ty, structs, enums, &f.type_params);
        param_kinds.push((p.name.clone(), pk));
    }

    ctx.marks = explain.then(Default::default);
    // Lift `requires` and `ensures` under strict contract rules (`in_contract = true`)
    ctx.in_contract = true;
    let mut pre_hyps = ctx.domain_axioms.clone();
    let mut req_strs = Vec::new();
    let mut req_shift_goals = Vec::new();
    for req in &f.requires {
        let mut s_obs = Vec::new();
        ctx.collect_contract_shift_safety(req, &mut s_obs)
            .map_err(|m| Diag::error("F401", req.span, m))?;
        if !s_obs.is_empty() {
            req_shift_goals.push(Formula::implies(
                Formula::and(ctx.fn_requires.clone()),
                Formula::and(s_obs),
            ));
        }
        let rf = ctx.lift_formula(req).map_err(|m| Diag::error("F401", req.span, m))?;
        req_strs.push(rf.to_string());
        ctx.fn_requires.push(rf.clone());
        pre_hyps.push(rf);
    }

    let fn_kind = if impl_type.is_some() { "method" } else { "function" };
    let mut obligations = Vec::new();
    if let Some(wf_goal) = build_requires_spec_wf_goal(&ctx, &f.requires, &ctx.fn_requires)
        .map_err(|m| Diag::error("F401", f.name_span, m))?
    {
        let cert = prove_vc_maybe_traced(
            &ctx.domain_axioms,
            &wf_goal,
            &ctx.arr_bounds,
            verified_specs,
            opts,
            "fn",
            &display_name,
            "requires_spec_wf",
            out_traces,
        )
        .map_err(|msg| {
            Diag::error(
                "F401",
                f.name_span,
                format!("{fn_kind} `{display_name}` requires `spec fn` precondition failed: {msg}"),
            )
        })?;
        obligations.push(format!("requires_spec_wf [{}]", cert.method));
    }

    check_item_requires_sat(
        fn_kind,
        &display_name,
        f.name_span,
        &f.requires,
        &ctx.domain_axioms,
        &ctx.fn_requires,
        &ctx.arr_bounds,
        warnings,
    )?;

    let mut ens_formulas = Vec::new();
    let mut ens_strs = Vec::new();
    let mut ens_shift_obs = Vec::new();
    for ens in &f.ensures {
        ctx.collect_spec_call_reqs(ens, &mut ens_formulas)
            .map_err(|m| Diag::error("F401", ens.span, m))?;
        ctx.collect_contract_shift_safety(ens, &mut ens_shift_obs)
            .map_err(|m| Diag::error("F401", ens.span, m))?;
        let ef = ctx.lift_formula(ens).map_err(|m| Diag::error("F401", ens.span, m))?;
        ens_strs.push(ef.to_string());
        ens_formulas.push(ctx.mark_expr(ens, ef, Why::Ensures));
    }
    let mut fn_decreases_term: Option<Term> = None;
    let mut fn_decreases_entry_goal: Option<Formula> = None;
    if let Some(dec_expr) = &f.decreases {
        if expr_contains_old(dec_expr) {
            return Err(Diag::error(
                "F401",
                dec_expr.span,
                format!("function `{display_name}`: `old(...)` is not allowed in `decreases` (already evaluated on entry state)"),
            ));
        }
        let dec_t = ctx
            .lift_term(dec_expr)
            .map_err(|m| Diag::error("F401", dec_expr.span, format!("function `{display_name}` decreases: {m}")))?;
        let mut dec_vars = BTreeSet::new();
        dec_t.collect_vars(&mut dec_vars);
        if dec_vars.contains("result") {
            return Err(Diag::error(
                "F401",
                dec_expr.span,
                format!("function `{display_name}`: `result` cannot appear in `decreases`"),
            ));
        }
        let mut dec_entry_obs = Vec::new();
        ctx.collect_arith_safety_typed(dec_expr, None, &mut dec_entry_obs)
            .map_err(|m| Diag::error("F401", dec_expr.span, format!("function `{display_name}` decreases safety: {m}")))?;
        dec_entry_obs.push(Formula::Ge(dec_t.clone(), Term::int(0)));
        fn_decreases_entry_goal = Some(Formula::and(dec_entry_obs));
        fn_decreases_term = Some(dec_t);
    } else if !rec_scc.is_empty() {
        return Err(Diag::error(
            "F401",
            f.name_span,
            format!("recursive function `{display_name}` requires a `decreases` termination measure"),
        ));
    }

    ctx.in_contract = false;
    ctx.fn_ensures = Formula::and(ens_formulas);

    // Pre-scan portable `u8xN::lanes()` usage and top-level immutable SIMD bindings
    let mut fn_mod_vars = BTreeSet::new();
    let mut fn_mod_arrays = BTreeSet::new();
    let mut fn_mod_arrays_by_call = BTreeSet::new();
    collect_modified(
        &body,
        &ctx.structs,
        &ctx.methods,
        &ctx.var_struct_tys,
        &mut fn_mod_vars,
        &mut fn_mod_arrays,
        &mut fn_mod_arrays_by_call,
    );
    if block_uses_portable_u8xn(&body) {
        let lanes_t = Term::Var(SIMD_U8_LANES_SYM.to_string());
        ctx.domain_axioms.push(Formula::Ge(lanes_t.clone(), Term::int(1)));
        ctx.domain_axioms.push(Formula::Le(lanes_t.clone(), Term::int(64)));
        pre_hyps.push(Formula::Ge(lanes_t.clone(), Term::int(1)));
        pre_hyps.push(Formula::Le(lanes_t, Term::int(64)));
        for s in &body.stmts {
            if let Stmt::Let { name, init, .. } = s {
                if !fn_mod_vars.contains(name)
                    && matches!(&init.kind, ExprKind::Call { callee, args, .. } if callee == "u8xN::lanes" && args.is_empty())
                {
                    let eq = Formula::Eq(Term::Var(name.clone()), Term::Var(SIMD_U8_LANES_SYM.to_string()));
                    ctx.domain_axioms.push(eq.clone());
                    pre_hyps.push(eq);
                }
            }
        }
    }
    ctx.scan_simd_lets(&body, &fn_mod_vars, &fn_mod_arrays);

    // Compute Weakest Precondition of the entire function body with respect to `fn_ensures`!
    let mut main_wp = ctx
        .wp_fn_body(&body, ctx.fn_ensures.clone())
        .map_err(|(sp, msg)| Diag::error("F401", sp, msg))?;
    // At function entry, every `old(p)` / `old(p.field)` snapshot equals the entry value of `p`.
    for p in &f.params {
        if p.mode == ParamMode::Inout {
            let (pk, _) = param_domain_info_with_types(&p.ty, structs, enums, &f.type_params);
            match pk {
                ParamKind::Scalar { .. } | ParamKind::TypeParam(_) => {
                    main_wp = main_wp.subst(&old_var_name(&p.name), &Term::var(&p.name));
                }
                ParamKind::Slice | ParamKind::Array(_) => {
                    main_wp = main_wp.subst_slice(&old_slice_name(&p.name), &p.name);
                }
                ParamKind::Struct(st_name) => {
                    if let Some(fields) = flatten_struct_fields(&st_name, structs) {
                        for (path, fkind) in fields {
                            let fv = struct_path_var(&p.name, &path);
                            let ofv = old_struct_path_var(&p.name, &path);
                            match fkind {
                                LeafFieldKind::Scalar { .. } => {
                                    main_wp = main_wp.subst(&ofv, &Term::var(&fv));
                                }
                                LeafFieldKind::Slice { .. } | LeafFieldKind::Array { .. } => {
                                    main_wp = main_wp.subst_slice(&ofv, &fv);
                                }
                            }
                        }
                    }
                }
                ParamKind::Enum(schema) => {
                    main_wp = subst_old_enum_to_var(main_wp, &p.name, &schema);
                }
            }
        }
    }
    if let Some(ref dec_t) = fn_decreases_term {
        main_wp = main_wp.subst(ENTRY_DECREASES_VAR, dec_t);
    }

    let mut sorry_count = 0usize;

    // Check if the proof block contains `sorry` (if forbidden, fail immediately with F402!)
    if proof_steps_contain_sorry(proof_steps) && !opts.allow_sorry {
        let sp = first_sorry_span(proof_steps).unwrap_or(f.name_span);
        return Err(Diag::error(
            "F402",
            sp,
            format!("unverified `sorry` is forbidden in proof of `{}`", f.name),
        ));
    }

    // Check if proof block has a pure `sorry` (only reachable when `opts.allow_sorry` is true)
    let only_sorry = proof_steps.iter().any(|s| matches!(s, ProofStep::Sorry(_)));

    if only_sorry {
        sorry_count += 1;
        obligations.push("all_vcs [SORRY - UNVERIFIED AXIOM]".to_string());
    } else {
        if !req_shift_goals.is_empty() {
            let rs_goal = Formula::and(req_shift_goals);
            let cert = prove_vc_maybe_traced(
                &ctx.domain_axioms,
                &rs_goal,
                &ctx.arr_bounds,
                verified_specs,
                opts,
                "fn",
                &display_name,
                "requires_shift_safety",
                out_traces,
            )
            .map_err(|msg| {
                Diag::error(
                    "F401",
                    f.name_span,
                    format!("function `{display_name}` requires shift safety failed: {msg}"),
                )
            })?;
            obligations.push(format!("requires_shift_safety [{}]", cert.method));
        }
        if let Some(ref dec_entry_goal) = fn_decreases_entry_goal {
            let cert = prove_vc_maybe_traced(
                &pre_hyps,
                dec_entry_goal,
                &ctx.arr_bounds,
                verified_specs,
                opts,
                "fn",
                &display_name,
                "decreases_entry",
                out_traces,
            )
            .map_err(|msg| {
                Diag::error(
                    "F401",
                    f.decreases.as_ref().map_or(f.name_span, |d| d.span),
                    format!("function `{display_name}` `decreases` entry well-foundedness failed: {msg}"),
                )
            })?;
            obligations.push(format!("decreases_entry [{}]", cert.method));
        }
        if !ens_shift_obs.is_empty() {
            let mut es_wp = ctx
                .wp_fn_body(&body, Formula::and(ens_shift_obs))
                .map_err(|(sp, msg)| Diag::error("F401", sp, msg))?;
            for p in &f.params {
                if p.mode == ParamMode::Inout {
                    let (pk, _) = param_domain_info_with_types(&p.ty, structs, enums, &f.type_params);
                    match pk {
                        ParamKind::Scalar { .. } | ParamKind::TypeParam(_) => {
                            es_wp = es_wp.subst(&old_var_name(&p.name), &Term::var(&p.name));
                        }
                        ParamKind::Slice | ParamKind::Array(_) => {
                            es_wp = es_wp.subst_slice(&old_slice_name(&p.name), &p.name);
                        }
                        ParamKind::Struct(st_name) => {
                            if let Some(fields) = flatten_struct_fields(&st_name, structs) {
                                for (path, fkind) in fields {
                                    let fv = struct_path_var(&p.name, &path);
                                    let ofv = old_struct_path_var(&p.name, &path);
                                    match fkind {
                                        LeafFieldKind::Scalar { .. } => {
                                            es_wp = es_wp.subst(&ofv, &Term::var(&fv));
                                        }
                                        LeafFieldKind::Slice { .. } | LeafFieldKind::Array { .. } => {
                                            es_wp = es_wp.subst_slice(&ofv, &fv);
                                        }
                                    }
                                }
                            }
                        }
                        ParamKind::Enum(schema) => {
                            es_wp = subst_old_enum_to_var(es_wp, &p.name, &schema);
                        }
                    }
                }
            }
            if let Some(ref dec_t) = fn_decreases_term {
                es_wp = es_wp.subst(ENTRY_DECREASES_VAR, dec_t);
            }
            let cert = prove_vc_maybe_traced(
                &pre_hyps,
                &es_wp,
                &ctx.arr_bounds,
                verified_specs,
                opts,
                "fn",
                &display_name,
                "ensures_shift_safety",
                out_traces,
            )
            .map_err(|msg| {
                Diag::error(
                    "F401",
                    f.name_span,
                    format!("function `{display_name}` ensures shift safety failed: {msg}"),
                )
            })?;
            obligations.push(format!("ensures_shift_safety [{}]", cert.method));
        }
        // Discharge main entry/postcondition VC (including all inlined loop obligations)
        // using the function's `proof { ... }` script!
        ctx.in_contract = true;
        let fn_reqs = ctx.fn_requires.clone();
        let closed = ctx.exec_proof_steps(
            proof_steps,
            &param_kinds,
            &fn_reqs,
            pre_hyps,
            main_wp,
            "fn",
            &display_name,
            "entry_and_postcondition",
            opts,
            &mut obligations,
            &mut sorry_count,
            out_traces,
        )?;
        if !closed {
            return Err(Diag::error(
                "F401",
                f.name_span,
                format!(
                    "function `{display_name}` proof block did not close `entry_and_postcondition` (end with `omega` or `simp`)"
                ),
            ));
        }
    }

    let sig = match impl_type {
        Some(ty) => format_method_signature(ty, f),
        None => format_fn_signature(f),
    };
    Ok(ProofRecord {
        kind: ProofItemKind::Function,
        fn_name: display_name,
        signature: sig,
        requires: req_strs,
        ensures: ens_strs,
        loops: ctx.loop_summaries,
        lemmas_used: ctx.lemmas_used.into_iter().collect(),
        unproven_termination_deps: Vec::new(),
        sorry_count,
        content_hash,
        cache_hit: false,
            time: std::time::Duration::ZERO,
        obligations,
    })
}
