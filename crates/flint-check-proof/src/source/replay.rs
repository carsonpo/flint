//! Proof-script obligation replayer and verified `fn` VC assembly.

use crate::{BigInt, BinOp, CmpOp, Formula, Term};
use std::collections::{BTreeMap, BTreeSet};

use super::analysis::{collect_local_tys, collect_modified};
use super::ast::{
    AstExpr, AstPat, AstStmt, BoundFnInfo, ENTRY_DECREASES_VAR, ExpectedVc, FnContract, Gap,
    LeafFieldKind, ParamKind, ParsedPureFn, ParsedSource, ParsedTheorem, REVEAL, SpecInfo, SpecParamKind, Step, U64_MAX,
    enum_domain_axioms, expr_contains_old, flatten_struct_fields, old_enum_domain_axioms,
    old_struct_path_var, struct_path_var, subst_old_enum_to_var,
};
use super::desugar::{AlphaRenamer, desugar_nested_pure_calls};
use super::lift::LiftCtx;
use super::req_sat::{ReqSatVerdict, check_requires_sat};
use super::simd::{SIMD_U8_LANES_SYM, block_uses_portable_u8xn};
use super::spec_unfold::{augment_hyps_with_recursive_spec_axioms, build_requires_spec_wf_goal, reveal_lemma};
use super::wp::FnWpCtx;

enum LemmaParam {
    Scalar(BigInt, BigInt),
    Slice,
    Array(usize),
}

pub(super) struct ReplayCtx<'a> {
    pub(super) domain_axioms: Vec<Formula>,
    pub(super) arr_bounds: BTreeMap<String, (BigInt, BigInt)>,
    pub(super) arr_lens: BTreeMap<String, usize>,
    pub(super) verified: &'a BTreeMap<String, &'a ParsedTheorem>,
    pub(super) specs: &'a BTreeMap<String, SpecInfo>,
    pub(super) gaps: &'a std::cell::RefCell<Vec<Gap>>,
}

impl<'a> ReplayCtx<'a> {
    pub(super) fn instantiate_lemma(&self, name: &str, args: &[Term]) -> Result<(Formula, Formula), String> {
        if let Some(spec) = name.strip_prefix(REVEAL) {
            let (params, requires, ensures) = reveal_lemma(spec, self.specs)?;
            let params: Vec<(String, LemmaParam)> = params.into_iter().map(|(n, k)| (n, match k {
                SpecParamKind::Scalar { lo, hi, .. } => LemmaParam::Scalar(lo, hi),
                SpecParamKind::Slice { .. } => LemmaParam::Slice,
                SpecParamKind::Array { len, .. } => LemmaParam::Array(len),
            })).collect();
            return self.apply_lemma(name, &params, &requires, &ensures, args);
        }
        let thm = self.verified.get(name).ok_or_else(|| format!("use_lemma `{name}` references unverified/unknown theorem"))?;
        let params: Vec<(String, LemmaParam)> = thm.params.iter().map(|(n, k)| Ok((n.clone(), match k {
            ParamKind::Scalar { lo, hi, .. } => LemmaParam::Scalar(lo.clone(), hi.clone()),
            ParamKind::Slice(_) => LemmaParam::Slice,
            ParamKind::Array(len, _) => LemmaParam::Array(*len),
            _ => return Err("struct/enum/generic parameter in `use_lemma` not supported".to_string()),
        }))).collect::<Result<_, String>>()?;
        self.apply_lemma(name, &params, &thm.requires, &thm.ensures, args)
    }

    fn apply_lemma(
        &self,
        name: &str,
        params: &[(String, LemmaParam)],
        requires: &[Formula],
        ensures: &[Formula],
        args: &[Term],
    ) -> Result<(Formula, Formula), String> {
        if args.len() != params.len() { return Err(format!("use_lemma `{name}` arity mismatch")); }
        let (mut checks, mut s_sub, mut a_sub) = (Vec::new(), Vec::new(), Vec::new());
        for ((pn, pk), arg) in params.iter().zip(args) {
            match pk {
                LemmaParam::Scalar(lo, hi) => {
                    checks.push(Formula::Cmp(CmpOp::Ge, arg.clone(), Term::Int(lo.clone())));
                    checks.push(Formula::Cmp(CmpOp::Le, arg.clone(), Term::Int(hi.clone())));
                    s_sub.push((pn.clone(), arg.clone()));
                }
                LemmaParam::Slice | LemmaParam::Array(_) => {
                    let Term::Var(arr) = arg else { return Err("lemma slice arg must be var".into()); };
                    if let LemmaParam::Array(n) = pk {
                        let lt = self.arr_lens.get(arr).map_or_else(|| Term::Len(arr.clone()), |&k| Term::Int(BigInt::from_i128(k as i128)));
                        checks.push(Formula::Cmp(CmpOp::Eq, lt, Term::Int(BigInt::from_i128(*n as i128))));
                    }
                    a_sub.push((pn.clone(), arr.clone()));
                }
            }
        }
        let mut used_vars = BTreeSet::new();
        for r in requires { r.vars(&mut used_vars); }
        for e in ensures { e.vars(&mut used_vars); }
        for (_, t) in &s_sub { t.vars(&mut used_vars); }
        let mut s_tmps = Vec::with_capacity(s_sub.len());
        for i in 0..s_sub.len() {
            let mut cand = format!("__lemma_tmp_s{i}");
            while used_vars.contains(&cand) { cand.push('_'); }
            used_vars.insert(cand.clone());
            s_tmps.push(cand);
        }
        let subst_all = |mut f: Formula| -> Formula {
            for ((pn, _), tmp) in s_sub.iter().zip(&s_tmps) { f = f.subst(pn, &Term::Var(tmp.clone())); }
            for (i, (pn, _)) in a_sub.iter().enumerate() { f = f.subst_slice(pn, &format!("__lemma_tmp_a{i}")); }
            for ((_, t), tmp) in s_sub.iter().zip(&s_tmps) { f = f.subst(tmp, t); }
            for (i, (_, a)) in a_sub.iter().enumerate() { f = f.subst_slice(&format!("__lemma_tmp_a{i}"), a); }
            f
        };
        let mut reqs = checks;
        for r in requires { reqs.push(subst_all(r.clone())); }
        let ens = Formula::and_f(ensures.iter().map(|e| subst_all(e.clone())).collect());
        Ok((Formula::and_f(reqs), ens))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn replay(
        &self,
        steps: &[Step],
        params: &[(String, ParamKind)],
        base_reqs: &[Formula],
        mut hyps: Vec<Formula>,
        mut goal: Formula,
        kind: &'static str,
        item: &str,
        prefix: &str,
        out: &mut Vec<ExpectedVc>,
    ) -> Result<bool, String> {
        let mut closed = false;
        for (idx, st) in steps.iter().enumerate() {
            if closed && matches!(st, Step::Omega) { continue; }
            match st {
                Step::Intro(var) => {
                    let Formula::Forall { var: bv, lo, hi, body } = goal.clone() else { return Err(format!("`intro {var}` on non-forall in `{item}`")); };
                    super::ast::check_plain_name(var)?;
                    let mut in_scope = BTreeSet::new();
                    for h in &hyps { h.free_vars(&mut in_scope); }
                    lo.vars(&mut in_scope); hi.vars(&mut in_scope);
                    if var != &bv { body.free_vars(&mut in_scope); }
                    if in_scope.contains(var) {
                        return Err(format!("source-binding FAIL: `intro {var}` in `{item}` clashes with existing variable `{var}`"));
                    }
                    let vt = Term::Var(var.clone());
                    hyps.push(Formula::Cmp(CmpOp::Le, lo, vt.clone()));
                    hyps.push(Formula::Cmp(CmpOp::Lt, vt.clone(), hi));
                    goal = body.subst(&bv, &vt);
                }
                Step::Witness(w, req_opt) => {
                    let mut j = idx;
                    let mut w_reqs: Vec<Formula> = Vec::new();
                    while j < steps.len() {
                        if let Step::Witness(_, rq) = &steps[j] {
                            if let Some(r) = rq { w_reqs.push(r.clone()); }
                            j += 1;
                        } else {
                            break;
                        }
                    }
                    let only_omega_after = j < steps.len()
                        && steps[j..].iter().all(|s| matches!(s, Step::Omega));
                    if only_omega_after {
                        let vc_goal = if w_reqs.is_empty() {
                            goal.clone()
                        } else {
                            w_reqs.push(goal.clone());
                            Formula::and_f(w_reqs)
                        };
                        let aug_hyps = augment_hyps_with_recursive_spec_axioms(&hyps, &vc_goal, self.specs);
                        out.push(ExpectedVc {
                            kind,
                            item: item.into(),
                            obligation: prefix.into(),
                            arr_bounds: self.arr_bounds.clone(),
                            hyps: aug_hyps,
                            goal: vc_goal,
                        });
                        return Ok(true);
                    } else {
                        let Formula::Exists { var: bv, lo, hi, body } = goal.clone() else {
                            return Err(format!("`witness` on non-exists in `{item}`"));
                        };
                        let mut parts = Vec::new();
                        if let Some(rq) = req_opt { parts.push(rq.clone()); }
                        parts.push(Formula::Cmp(CmpOp::Le, lo, w.clone()));
                        parts.push(Formula::Cmp(CmpOp::Lt, w.clone(), hi));
                        let bounds_g = Formula::and_f(parts);
                        let aug_hyps = augment_hyps_with_recursive_spec_axioms(&hyps, &bounds_g, self.specs);
                        out.push(ExpectedVc {
                            kind,
                            item: item.into(),
                            obligation: format!("{prefix}::witness_bounds"),
                            arr_bounds: self.arr_bounds.clone(),
                            hyps: aug_hyps,
                            goal: bounds_g,
                        });
                        goal = body.subst(&bv, w);
                    }
                }
                Step::Assert(p, _ws, req_opt) => {
                    let vc_goal = match req_opt {
                        Some(rq) => Formula::and_f(vec![rq.clone(), p.clone()]),
                        None => p.clone(),
                    };
                    let aug_hyps = augment_hyps_with_recursive_spec_axioms(&hyps, &vc_goal, self.specs);
                    out.push(ExpectedVc { kind, item: item.into(), obligation: format!("{prefix}::assert"), arr_bounds: self.arr_bounds.clone(), hyps: aug_hyps, goal: vc_goal });
                    hyps.push(p.clone());
                }
                Step::UseLemma(lname, args, req_opt) => {
                    let (req_g, ens_f) = self.instantiate_lemma(lname, args)?;
                    let full_req = match req_opt {
                        Some(rq) => Formula::and_f(vec![rq.clone(), req_g]),
                        None => req_g,
                    };
                    let aug_hyps = augment_hyps_with_recursive_spec_axioms(&hyps, &full_req, self.specs);
                    out.push(ExpectedVc { kind, item: item.into(), obligation: format!("{prefix}::use_lemma({lname})"), arr_bounds: self.arr_bounds.clone(), hyps: aug_hyps, goal: full_req });
                    hyps.push(ens_f);
                }
                Step::ByCases(c, req_opt, tb, eb) => {
                    if let Some(rq) = req_opt {
                        let aug_hyps = augment_hyps_with_recursive_spec_axioms(&hyps, rq, self.specs);
                        out.push(ExpectedVc { kind, item: item.into(), obligation: format!("{prefix}::by_cases_spec_reqs"), arr_bounds: self.arr_bounds.clone(), hyps: aug_hyps, goal: rq.clone() });
                    }
                    let (mut ht, mut he) = (hyps.clone(), hyps.clone());
                    ht.push(c.clone()); he.push(Formula::not_f(c.clone()));
                    if tb.is_empty() {
                        let rest = &steps[idx + 1..];
                        let t_ok = self.replay(rest, params, base_reqs, ht, goal.clone(), kind, item, &format!("{prefix}::case_true"), out)?;
                        let e_ok = self.replay(rest, params, base_reqs, he, goal, kind, item, &format!("{prefix}::case_false"), out)?;
                        return Ok(t_ok && e_ok);
                    } else {
                        let es = eb.as_ref().ok_or("by_cases missing else")?;
                        if !self.replay(tb, params, base_reqs, ht, goal.clone(), kind, item, &format!("{prefix}::case_true"), out)? { return Err("by_cases true unclosed".into()); }
                        if !self.replay(es, params, base_reqs, he, goal.clone(), kind, item, &format!("{prefix}::case_false"), out)? { return Err("by_cases false unclosed".into()); }
                        closed = true;
                    }
                }
                Step::Induction(var, base_s, step_s) => {
                    let Some((_, ParamKind::Scalar { ty, lo, hi })) = params.iter().find(|(n, _)| n == var) else {
                        return Err(format!("invalid induction variable `{var}` in `{item}`"));
                    };
                    if ty.is_signed() || !lo.is_zero() { return Err(format!("induction variable `{var}` must be unsigned starting at 0")); }
                    let other_dom: Vec<Formula> = self.domain_axioms.iter().filter(|f| { let mut vs = BTreeSet::new(); f.vars(&mut vs); !vs.contains(var) }).cloned().collect();
                    let zero = Term::Int(BigInt::zero());
                    let mut bh = other_dom.clone();
                    for r in base_reqs { bh.push(r.subst(var, &zero)); }
                    if !self.replay(base_s, params, base_reqs, bh, goal.subst(var, &zero), kind, item, &format!("{prefix}::induction_base({var}=0)"), out)? {
                        return Err(format!("induction base unclosed in `{item}`"));
                    }
                    let vt = Term::Var(var.clone());
                    let nxt = Term::Bin(BinOp::Add, Box::new(vt.clone()), Box::new(Term::Int(BigInt::one())));
                    let ih = Formula::Implies(Box::new(Formula::and_f(base_reqs.to_vec())), Box::new(goal.clone()));
                    let mut sh = other_dom;
                    sh.push(Formula::Cmp(CmpOp::Ge, vt.clone(), Term::Int(BigInt::zero())));
                    sh.push(Formula::Cmp(CmpOp::Lt, vt, Term::Int(hi.clone())));
                    sh.push(ih);
                    for r in base_reqs { sh.push(r.subst(var, &nxt)); }
                    if !self.replay(step_s, params, base_reqs, sh, goal.subst(var, &nxt), kind, item, &format!("{prefix}::induction_step({var}->{var}+1)"), out)? {
                        return Err(format!("induction step unclosed in `{item}`"));
                    }
                    closed = true;
                }
                Step::Sorry => {
                    self.gaps.borrow_mut().push(Gap { kind, item: item.into(), obligation: prefix.into() });
                    closed = true;
                }
                Step::Omega => {
                    let aug_hyps = augment_hyps_with_recursive_spec_axioms(&hyps, &goal, self.specs);
                    out.push(ExpectedVc { kind, item: item.into(), obligation: prefix.into(), arr_bounds: self.arr_bounds.clone(), hyps: aug_hyps, goal: goal.clone() });
                    closed = true;
                }
            }
        }
        Ok(closed)
    }
}

fn bind_pat_names_cp(pat: &AstPat, bound: &mut BTreeSet<String>) {
    match pat {
        AstPat::Bind(n) => { if n != "_" { bound.insert(n.clone()); } }
        AstPat::Variant { binds, .. } => { for b in binds { bind_pat_names_cp(b, bound); } }
        AstPat::Wildcard | AstPat::Int(_) | AstPat::Bool(_) => {}
    }
}

fn check_shadowed_calls_expr(e: &AstExpr, bound: &BTreeSet<String>, fn_name: &str) -> Result<(), String> {
    match e {
        AstExpr::Int(_) | AstExpr::Byte(_) | AstExpr::Bool(_) | AstExpr::Var(_) => Ok(()),
        AstExpr::Old(_) | AstExpr::OldPath(..) => {
            if bound.contains("old") {
                return Err(format!("cannot call local variable or parameter `old` in verified fn `{fn_name}`"));
            }
            Ok(())
        }
        AstExpr::Min(a, b) => {
            if bound.contains("min") {
                return Err(format!("cannot call local variable or parameter `min` in verified fn `{fn_name}`"));
            }
            check_shadowed_calls_expr(a, bound, fn_name)?;
            check_shadowed_calls_expr(b, bound, fn_name)
        }
        AstExpr::Max(a, b) => {
            if bound.contains("max") {
                return Err(format!("cannot call local variable or parameter `max` in verified fn `{fn_name}`"));
            }
            check_shadowed_calls_expr(a, bound, fn_name)?;
            check_shadowed_calls_expr(b, bound, fn_name)
        }
        AstExpr::Call { callee, args, .. } => {
            if !callee.contains("::") && bound.contains(callee) {
                return Err(format!(
                    "cannot call local variable or parameter `{callee}` in verified fn `{fn_name}`"
                ));
            }
            for a in args {
                check_shadowed_calls_expr(&a.expr, bound, fn_name)?;
            }
            Ok(())
        }
        AstExpr::MethodCall { recv, args, .. } => {
            check_shadowed_calls_expr(recv, bound, fn_name)?;
            for a in args {
                check_shadowed_calls_expr(&a.expr, bound, fn_name)?;
            }
            Ok(())
        }
        AstExpr::Field(b, _) | AstExpr::Neg(b) | AstExpr::Not(b) | AstExpr::Cast(b, _) => {
            check_shadowed_calls_expr(b, bound, fn_name)
        }
        AstExpr::Index(a, b)
        | AstExpr::Bin(_, a, b)
        | AstExpr::Cmp(_, a, b)
        | AstExpr::Logic { a, b, .. }
        | AstExpr::Implies(a, b) => {
            check_shadowed_calls_expr(a, bound, fn_name)?;
            check_shadowed_calls_expr(b, bound, fn_name)
        }
        AstExpr::SliceRange(a, b, c) => {
            check_shadowed_calls_expr(a, bound, fn_name)?;
            check_shadowed_calls_expr(b, bound, fn_name)?;
            check_shadowed_calls_expr(c, bound, fn_name)
        }
        AstExpr::Forall { var, lo, hi, body, .. } | AstExpr::Exists { var, lo, hi, body, .. } => {
            check_shadowed_calls_expr(lo, bound, fn_name)?;
            check_shadowed_calls_expr(hi, bound, fn_name)?;
            let mut inner = bound.clone();
            if var != "_" {
                inner.insert(var.clone());
            }
            check_shadowed_calls_expr(body, &inner, fn_name)
        }
        AstExpr::StructLit { fields, .. } => {
            for (_, fe) in fields {
                check_shadowed_calls_expr(fe, bound, fn_name)?;
            }
            Ok(())
        }
        AstExpr::ArrayRepeat(v, _) => check_shadowed_calls_expr(v, bound, fn_name),
        AstExpr::EnumLit { payloads, .. } | AstExpr::ArrayLit(payloads) => {
            for pe in payloads { check_shadowed_calls_expr(pe, bound, fn_name)?; }
            Ok(())
        }
        AstExpr::Match { scrutinee, arms } => {
            check_shadowed_calls_expr(scrutinee, bound, fn_name)?;
            for arm in arms {
                let mut inner = bound.clone();
                bind_pat_names_cp(&arm.pat, &mut inner);
                if let Some(g) = &arm.guard { check_shadowed_calls_expr(g, &inner, fn_name)?; }
                check_shadowed_calls_expr(&arm.body, &inner, fn_name)?;
            }
            Ok(())
        }
        AstExpr::IfLet { pat, scrutinee, then_b, else_b } => {
            check_shadowed_calls_expr(scrutinee, bound, fn_name)?;
            let mut inner = bound.clone();
            bind_pat_names_cp(pat, &mut inner);
            check_shadowed_calls_block(then_b, &inner, fn_name)?;
            if let Some(eb) = else_b { check_shadowed_calls_block(eb, bound, fn_name)?; }
            Ok(())
        }
        AstExpr::If { cond, then_b, else_b } => {
            check_shadowed_calls_expr(cond, bound, fn_name)?;
            check_shadowed_calls_block(then_b, bound, fn_name)?;
            if let Some(eb) = else_b {
                check_shadowed_calls_block(eb, bound, fn_name)?;
            }
            Ok(())
        }
        AstExpr::Block(b) => check_shadowed_calls_block(b, bound, fn_name),
    }
}

fn check_shadowed_calls_block(
    blk: &super::ast::AstBlock,
    outer_bound: &BTreeSet<String>,
    fn_name: &str,
) -> Result<(), String> {
    let mut bound = outer_bound.clone();
    for s in &blk.stmts {
        match s {
            AstStmt::Let { name, init, .. } => {
                check_shadowed_calls_expr(init, &bound, fn_name)?;
                if name != "_" {
                    bound.insert(name.clone());
                }
            }
            AstStmt::AssignVar { val, .. } | AstStmt::AssignField { val, .. } => {
                check_shadowed_calls_expr(val, &bound, fn_name)?;
            }
            AstStmt::AssignIdx { idx, val, .. } | AstStmt::AssignFieldIdx { idx, val, .. } => {
                check_shadowed_calls_expr(idx, &bound, fn_name)?;
                check_shadowed_calls_expr(val, &bound, fn_name)?;
            }
            AstStmt::Return(Some(v)) | AstStmt::Check(v) | AstStmt::Expr(v) => {
                check_shadowed_calls_expr(v, &bound, fn_name)?;
            }
            AstStmt::Assert { pred, witnesses } => {
                check_shadowed_calls_expr(pred, &bound, fn_name)?;
                for w in witnesses {
                    check_shadowed_calls_expr(w, &bound, fn_name)?;
                }
            }
            AstStmt::Witness(ws) => {
                for w in ws {
                    check_shadowed_calls_expr(w, &bound, fn_name)?;
                }
            }
            AstStmt::Return(None) => {}
            AstStmt::If { cond, then_b, else_b } => {
                check_shadowed_calls_expr(cond, &bound, fn_name)?;
                check_shadowed_calls_block(then_b, &bound, fn_name)?;
                if let Some(eb) = else_b {
                    check_shadowed_calls_block(eb, &bound, fn_name)?;
                }
            }
            AstStmt::IfLet { pat, scrutinee, then_b, else_b } => {
                check_shadowed_calls_expr(scrutinee, &bound, fn_name)?;
                let mut inner = bound.clone();
                bind_pat_names_cp(pat, &mut inner);
                check_shadowed_calls_block(then_b, &inner, fn_name)?;
                if let Some(eb) = else_b { check_shadowed_calls_block(eb, &bound, fn_name)?; }
            }
            AstStmt::While { cond, invariants, decreases, body, .. } => {
                check_shadowed_calls_expr(cond, &bound, fn_name)?;
                for inv in invariants {
                    check_shadowed_calls_expr(inv, &bound, fn_name)?;
                }
                if let Some(dec) = decreases {
                    check_shadowed_calls_expr(dec, &bound, fn_name)?;
                }
                check_shadowed_calls_block(body, &bound, fn_name)?;
            }
            AstStmt::ForRange { var, lo, hi, invariants, body, .. } => {
                check_shadowed_calls_expr(lo, &bound, fn_name)?;
                check_shadowed_calls_expr(hi, &bound, fn_name)?;
                let mut inner = bound.clone();
                if var != "_" {
                    inner.insert(var.clone());
                }
                for inv in invariants {
                    check_shadowed_calls_expr(inv, &inner, fn_name)?;
                }
                check_shadowed_calls_block(body, &inner, fn_name)?;
            }
            AstStmt::Break(_) | AstStmt::Continue(_) => {}
            AstStmt::UseLemma { args, .. } => {
                for a in args {
                    check_shadowed_calls_expr(a, &bound, fn_name)?;
                }
            }
        }
    }
    if let Some(tail) = &blk.tail {
        check_shadowed_calls_expr(tail, &bound, fn_name)?;
    }
    Ok(())
}

pub(super) fn check_contract_requires_sat(
    display_name: &str,
    fc: &FnContract,
    parsed: &ParsedSource,
    warnings: &mut Vec<String>,
) -> Result<(), String> {
    if fc.requires.is_empty() {
        return Ok(());
    }
    let base_params: Vec<(String, ParamKind)> =
        fc.params.iter().map(|(n, pk, _)| (n.clone(), pk.clone())).collect();
    let mut lctx = LiftCtx::from_params(
        &base_params,
        fc.ret_ty.clone(),
        true,
        &parsed.structs,
        &parsed.enums,
        &parsed.consts,
        &parsed.specs,
        &parsed.fn_contracts,
        &parsed.methods,
    );
    let mut dom = Vec::new();
    let mut ab = BTreeMap::new();
    for (pn, pk, is_inout) in &fc.params {
        match pk {
            ParamKind::Scalar { ty, lo, hi } => {
                dom.push(Formula::Cmp(CmpOp::Ge, Term::Var(pn.clone()), Term::Int(lo.clone())));
                dom.push(Formula::Cmp(CmpOp::Le, Term::Var(pn.clone()), Term::Int(hi.clone())));
                if *is_inout {
                    let ov = format!("__old_{pn}");
                    lctx.var_tys.insert(ov.clone(), *ty);
                    dom.push(Formula::Cmp(CmpOp::Ge, Term::Var(ov.clone()), Term::Int(lo.clone())));
                    dom.push(Formula::Cmp(CmpOp::Le, Term::Var(ov), Term::Int(hi.clone())));
                }
            }
            ParamKind::Enum(es) => {
                dom.extend(enum_domain_axioms(pn, es));
                if *is_inout {
                    lctx.register_old_enum_slot_tys(pn, es);
                    dom.extend(old_enum_domain_axioms(pn, es));
                }
            }
            ParamKind::Struct(st) => {
                if let Some(leaves) = flatten_struct_fields(st, &parsed.structs) {
                    for (path, fkind) in leaves {
                        let fv = struct_path_var(pn, &path);
                        match fkind {
                            LeafFieldKind::Scalar { lo, hi, .. } => {
                                dom.push(Formula::Cmp(CmpOp::Ge, Term::Var(fv.clone()), Term::Int(lo)));
                                dom.push(Formula::Cmp(CmpOp::Le, Term::Var(fv), Term::Int(hi)));
                            }
                            LeafFieldKind::Slice(et) => {
                                dom.push(Formula::Cmp(CmpOp::Ge, Term::Len(fv.clone()), Term::Int(BigInt::zero())));
                                dom.push(Formula::Cmp(CmpOp::Le, Term::Len(fv.clone()), Term::Int(BigInt::from_i128(U64_MAX))));
                                ab.insert(fv, et.bounds());
                            }
                            LeafFieldKind::Array(len, et) => {
                                dom.push(Formula::Cmp(CmpOp::Eq, Term::Len(fv.clone()), Term::Int(BigInt::from_i128(len as i128))));
                                ab.insert(fv, et.bounds());
                            }
                        }
                    }
                }
            }
            ParamKind::Slice(et) => {
                dom.push(Formula::Cmp(CmpOp::Ge, Term::Len(pn.clone()), Term::Int(BigInt::zero())));
                dom.push(Formula::Cmp(CmpOp::Le, Term::Len(pn.clone()), Term::Int(BigInt::from_i128(U64_MAX))));
                ab.insert(pn.clone(), et.bounds());
            }
            ParamKind::Array(len, et) => {
                dom.push(Formula::Cmp(CmpOp::Eq, Term::Len(pn.clone()), Term::Int(BigInt::from_i128(*len as i128))));
                ab.insert(pn.clone(), et.bounds());
            }
            ParamKind::TypeParam(_) => {}
            ParamKind::OpaqueSlice(_) | ParamKind::OpaqueBuf(_) => {
                dom.push(Formula::Cmp(CmpOp::Ge, Term::Len(pn.clone()), Term::Int(BigInt::zero())));
                dom.push(Formula::Cmp(CmpOp::Le, Term::Len(pn.clone()), Term::Int(BigInt::from_i128(U64_MAX))));
            }
            ParamKind::OpaqueArray(len, _) => {
                dom.push(Formula::Cmp(CmpOp::Eq, Term::Len(pn.clone()), Term::Int(BigInt::from_i128(*len as i128))));
            }
        }
    }
    let mut fn_reqs = Vec::with_capacity(fc.requires.len());
    for r in &fc.requires {
        let Ok(rf) = lctx.lift_formula(r) else {
            warnings.push(format!(
                "warning: satisfiability of `requires` in fn `{display_name}` could not be confirmed: failed to lift precondition"
            ));
            return Ok(());
        };
        fn_reqs.push(rf);
    }
    match check_requires_sat(&dom, &fn_reqs, &ab) {
        ReqSatVerdict::Sat => Ok(()),
        ReqSatVerdict::Unsat(reason) => Err(format!(
            "source-binding FAIL: contradictory `requires` in fn `{display_name}`: {reason}"
        )),
        ReqSatVerdict::Unknown(reason) => {
            warnings.push(format!(
                "warning: satisfiability of `requires` in fn `{display_name}` could not be confirmed: {reason}"
            ));
            Ok(())
        }
    }
}

pub(super) fn generate_pure_fn_vcs(
    pf: &ParsedPureFn,
    parsed: &ParsedSource,
    verified_thms: &BTreeMap<String, &ParsedTheorem>,
    rec_scc: &BTreeSet<String>,
    warnings: &mut Vec<String>,
    gaps: &std::cell::RefCell<Vec<Gap>>,
) -> Result<(BoundFnInfo, Vec<ExpectedVc>), String> {
    let base_params: Vec<(String, ParamKind)> = pf.params.iter().map(|(n, pk, _)| (n.clone(), pk.clone())).collect();
    let mut lctx = LiftCtx::from_params(&base_params, pf.ret_ty.clone(), false, &parsed.structs, &parsed.enums, &parsed.consts, &parsed.specs, &parsed.fn_contracts, &parsed.methods);
    lctx.type_params = pf.type_params.clone();
    let mut dom = Vec::new();
    let mut ab = BTreeMap::new();
    if let super::ast::RetTy::Buf(et) = pf.ret_ty {
        ab.insert("result".to_string(), et.bounds());
    } else if pf.ret_ty.leaves(&parsed.structs).is_some() {
        super::analysis::register_ret_leaves_cp("result", &pf.ret_ty, &mut lctx, &mut ab);
    }
    for (pn, pk, is_inout) in &pf.params {
        super::ast::check_fn_param_name(pn)?;
        match pk {
            ParamKind::Scalar { ty, lo, hi } => {
                dom.push(Formula::Cmp(CmpOp::Ge, Term::Var(pn.clone()), Term::Int(lo.clone())));
                dom.push(Formula::Cmp(CmpOp::Le, Term::Var(pn.clone()), Term::Int(hi.clone())));
                if *is_inout {
                    let ov = format!("__old_{pn}");
                    lctx.var_tys.insert(ov.clone(), *ty);
                    dom.push(Formula::Cmp(CmpOp::Ge, Term::Var(ov.clone()), Term::Int(lo.clone())));
                    dom.push(Formula::Cmp(CmpOp::Le, Term::Var(ov), Term::Int(hi.clone())));
                }
            }
            ParamKind::Enum(es) => {
                dom.extend(enum_domain_axioms(pn, es));
                if *is_inout {
                    lctx.register_old_enum_slot_tys(pn, es);
                    dom.extend(old_enum_domain_axioms(pn, es));
                }
            }
            ParamKind::Struct(st) => {
                if let Some(leaves) = flatten_struct_fields(st, &parsed.structs) {
                    for (path, fkind) in leaves {
                        let fv = struct_path_var(pn, &path);
                        let ofv = old_struct_path_var(pn, &path);
                        match fkind {
                            LeafFieldKind::Scalar { ty: fit, lo, hi } => {
                                dom.push(Formula::Cmp(CmpOp::Ge, Term::Var(fv.clone()), Term::Int(lo.clone())));
                                dom.push(Formula::Cmp(CmpOp::Le, Term::Var(fv), Term::Int(hi.clone())));
                                if *is_inout {
                                    lctx.var_tys.insert(ofv.clone(), fit);
                                    dom.push(Formula::Cmp(CmpOp::Ge, Term::Var(ofv.clone()), Term::Int(lo)));
                                    dom.push(Formula::Cmp(CmpOp::Le, Term::Var(ofv), Term::Int(hi)));
                                }
                            }
                            LeafFieldKind::Slice(et) => {
                                dom.push(Formula::Cmp(CmpOp::Ge, Term::Len(fv.clone()), Term::Int(BigInt::zero())));
                                dom.push(Formula::Cmp(CmpOp::Le, Term::Len(fv.clone()), Term::Int(BigInt::from_i128(U64_MAX))));
                                ab.insert(fv, et.bounds());
                                if *is_inout {
                                    lctx.arr_elem_tys.insert(ofv.clone(), et);
                                    ab.insert(ofv.clone(), et.bounds());
                                    dom.push(Formula::Cmp(CmpOp::Ge, Term::Len(ofv.clone()), Term::Int(BigInt::zero())));
                                    dom.push(Formula::Cmp(CmpOp::Le, Term::Len(ofv), Term::Int(BigInt::from_i128(U64_MAX))));
                                }
                            }
                            LeafFieldKind::Array(len, et) => {
                                dom.push(Formula::Cmp(CmpOp::Eq, Term::Len(fv.clone()), Term::Int(BigInt::from_i128(len as i128))));
                                ab.insert(fv, et.bounds());
                                if *is_inout {
                                    lctx.arr_lens.insert(ofv.clone(), len);
                                    lctx.arr_elem_tys.insert(ofv.clone(), et);
                                    ab.insert(ofv.clone(), et.bounds());
                                    dom.push(Formula::Cmp(CmpOp::Eq, Term::Len(ofv), Term::Int(BigInt::from_i128(len as i128))));
                                }
                            }
                        }
                    }
                }
            }
            ParamKind::Slice(et) => {
                dom.push(Formula::Cmp(CmpOp::Ge, Term::Len(pn.clone()), Term::Int(BigInt::zero())));
                dom.push(Formula::Cmp(CmpOp::Le, Term::Len(pn.clone()), Term::Int(BigInt::from_i128(U64_MAX))));
                ab.insert(pn.clone(), et.bounds());
                if *is_inout {
                    let oa = format!("__old_{pn}");
                    lctx.arr_elem_tys.insert(oa.clone(), *et);
                    ab.insert(oa.clone(), et.bounds());
                    dom.push(Formula::Cmp(CmpOp::Ge, Term::Len(oa.clone()), Term::Int(BigInt::zero())));
                    dom.push(Formula::Cmp(CmpOp::Le, Term::Len(oa), Term::Int(BigInt::from_i128(U64_MAX))));
                }
            }
            ParamKind::Array(len, et) => {
                dom.push(Formula::Cmp(CmpOp::Eq, Term::Len(pn.clone()), Term::Int(BigInt::from_i128(*len as i128))));
                ab.insert(pn.clone(), et.bounds());
                if *is_inout {
                    let oa = format!("__old_{pn}");
                    lctx.arr_lens.insert(oa.clone(), *len);
                    lctx.arr_elem_tys.insert(oa.clone(), *et);
                    ab.insert(oa.clone(), et.bounds());
                    dom.push(Formula::Cmp(CmpOp::Eq, Term::Len(oa), Term::Int(BigInt::from_i128(*len as i128))));
                }
            }
            ParamKind::TypeParam(_) => {}
            ParamKind::OpaqueSlice(_) | ParamKind::OpaqueBuf(_) => {
                dom.push(Formula::Cmp(CmpOp::Ge, Term::Len(pn.clone()), Term::Int(BigInt::zero())));
                dom.push(Formula::Cmp(CmpOp::Le, Term::Len(pn.clone()), Term::Int(BigInt::from_i128(U64_MAX))));
                if *is_inout {
                    let oa = format!("__old_{pn}");
                    dom.push(Formula::Cmp(CmpOp::Ge, Term::Len(oa.clone()), Term::Int(BigInt::zero())));
                    dom.push(Formula::Cmp(CmpOp::Le, Term::Len(oa), Term::Int(BigInt::from_i128(U64_MAX))));
                }
            }
            ParamKind::OpaqueArray(len, _) => {
                dom.push(Formula::Cmp(CmpOp::Eq, Term::Len(pn.clone()), Term::Int(BigInt::from_i128(*len as i128))));
                if *is_inout {
                    let oa = format!("__old_{pn}");
                    lctx.arr_lens.insert(oa.clone(), *len);
                    dom.push(Formula::Cmp(CmpOp::Eq, Term::Len(oa), Term::Int(BigInt::from_i128(*len as i128))));
                }
            }
        }
    }
    let mut init_bound: BTreeSet<String> = BTreeSet::new();
    for (pn, _, _) in &pf.params {
        if pn != "_" {
            init_bound.insert(pn.clone());
        }
    }
    for r in &pf.requires {
        check_shadowed_calls_expr(r, &init_bound, &pf.display_name)?;
    }
    for e in &pf.ensures {
        check_shadowed_calls_expr(e, &init_bound, &pf.display_name)?;
    }
    if let Some(d) = &pf.decreases {
        check_shadowed_calls_expr(d, &init_bound, &pf.display_name)?;
    }
    check_shadowed_calls_block(&pf.body, &init_bound, &pf.display_name)?;

    let renamed = AlphaRenamer::new(&pf.params).rename_block(&pf.body);
    let body = desugar_nested_pure_calls(&renamed, &pf.params, &parsed.fn_contracts, &parsed.structs, &parsed.methods);
    collect_local_tys(&body, &mut lctx, &mut ab);
    lctx.in_contract = true;
    let mut fn_reqs = Vec::new();
    let mut req_shift_goals = Vec::new();
    for r in &pf.requires {
        let mut s_obs = Vec::new();
        lctx.collect_contract_shift_safety(r, &mut s_obs)?;
        if !s_obs.is_empty() {
            req_shift_goals.push(Formula::Implies(Box::new(Formula::and_f(fn_reqs.clone())), Box::new(Formula::and_f(s_obs))));
        }
        fn_reqs.push(lctx.lift_formula(r)?);
    }
    let mut out = Vec::new();
    if let Some(wf_goal) = build_requires_spec_wf_goal(&lctx, &pf.requires, &fn_reqs)? {
        let aug_hyps = augment_hyps_with_recursive_spec_axioms(&dom, &wf_goal, &parsed.specs);
        out.push(ExpectedVc {
            kind: "fn",
            item: pf.display_name.clone(),
            obligation: "requires_spec_wf".into(),
            arr_bounds: ab.clone(),
            hyps: aug_hyps,
            goal: wf_goal,
        });
    }
    match check_requires_sat(&dom, &fn_reqs, &ab) {
        ReqSatVerdict::Sat => {}
        ReqSatVerdict::Unsat(reason) => {
            return Err(format!(
                "source-binding FAIL: contradictory `requires` in fn `{}`: {reason}",
                pf.display_name
            ));
        }
        ReqSatVerdict::Unknown(reason) => {
            warnings.push(format!(
                "warning: satisfiability of `requires` in fn `{}` could not be confirmed: {reason}",
                pf.display_name
            ));
        }
    }
    let mut fn_enss = Vec::new();
    let mut fn_ens_wp_parts = Vec::new();
    let mut ens_shift_obs = Vec::new();
    for e in &pf.ensures {
        lctx.collect_spec_call_reqs(e, &mut fn_ens_wp_parts)?;
        lctx.collect_contract_shift_safety(e, &mut ens_shift_obs)?;
        let ef = lctx.lift_formula(e)?;
        fn_enss.push(ef.clone());
        fn_ens_wp_parts.push(ef);
    }
    let mut fn_decreases_term: Option<Term> = None;
    let mut fn_decreases_entry_goal: Option<Formula> = None;
    if let Some(dec_e) = &pf.decreases {
        if expr_contains_old(dec_e) {
            return Err(format!("source-binding FAIL: `old(...)` is not allowed in `decreases` of fn `{}`", pf.display_name));
        }
        let dec_t = lctx.lift_term(dec_e)?;
        let mut dec_vars = BTreeSet::new();
        dec_t.vars(&mut dec_vars);
        if dec_vars.contains("result") {
            return Err(format!("source-binding FAIL: `result` cannot appear in `decreases` of fn `{}`", pf.display_name));
        }
        let mut dec_obs = Vec::new();
        lctx.collect_arith_safety(dec_e, None, &mut dec_obs)?;
        dec_obs.push(Formula::Cmp(CmpOp::Ge, dec_t.clone(), Term::Int(BigInt::zero())));
        fn_decreases_entry_goal = Some(Formula::and_f(dec_obs));
        fn_decreases_term = Some(dec_t);
    } else if !rec_scc.is_empty() {
        return Err(format!("source-binding FAIL: recursive fn `{}` missing `decreases`", pf.display_name));
    }
    lctx.in_contract = false;
    let mut pre_hyps = dom.clone();
    pre_hyps.extend(fn_reqs.iter().cloned());

    let (mut fn_mod_vars, mut fn_mod_arrays, mut fn_mod_arrays_by_call) =
        (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
    collect_modified(
        &body,
        lctx.structs,
        lctx.methods,
        &lctx.var_struct_tys,
        &mut fn_mod_vars,
        &mut fn_mod_arrays,
        &mut fn_mod_arrays_by_call,
    );
    if block_uses_portable_u8xn(&body) {
        let lanes_t = Term::Var(SIMD_U8_LANES_SYM.to_string());
        dom.push(Formula::Cmp(CmpOp::Ge, lanes_t.clone(), Term::Int(BigInt::one())));
        dom.push(Formula::Cmp(CmpOp::Le, lanes_t.clone(), Term::Int(BigInt::from_i128(64))));
        pre_hyps.push(Formula::Cmp(CmpOp::Ge, lanes_t.clone(), Term::Int(BigInt::one())));
        pre_hyps.push(Formula::Cmp(CmpOp::Le, lanes_t, Term::Int(BigInt::from_i128(64))));
        for s in &body.stmts {
            if let AstStmt::Let { name, init, .. } = s {
                if !fn_mod_vars.contains(name)
                    && matches!(init, AstExpr::Call { callee, args, .. } if callee == "u8xN::lanes" && args.is_empty())
                {
                    let eq = Formula::Cmp(CmpOp::Eq, Term::Var(name.clone()), Term::Var(SIMD_U8_LANES_SYM.to_string()));
                    dom.push(eq.clone());
                    pre_hyps.push(eq);
                }
            }
        }
    }
    lctx.scan_simd_lets(&body, &fn_mod_vars, &fn_mod_arrays);

    let mut wp = FnWpCtx {
        lctx, domain_axioms: dom,
        fn_ensures: Formula::and_f(fn_ens_wp_parts), rec_scc: rec_scc.clone(),
        arr_bounds: ab, verified_thms,
        in_term_wp: false, loop_stack: Vec::new(), fresh_counter: 0,
    };
    let mut main_wp = wp.wp_fn_body(&body, wp.fn_ensures.clone())?;
    for (pn, pk, is_inout) in &pf.params {
        if *is_inout {
            match pk {
                ParamKind::Scalar { .. } | ParamKind::TypeParam(_) => { main_wp = main_wp.subst(&format!("__old_{pn}"), &Term::Var(pn.clone())); }
                ParamKind::Slice(_) | ParamKind::Array(_, _) | ParamKind::OpaqueSlice(_) | ParamKind::OpaqueBuf(_) | ParamKind::OpaqueArray(_, _) => { main_wp = main_wp.subst_slice(&format!("__old_{pn}"), pn); }
                ParamKind::Struct(st) => {
                    if let Some(leaves) = flatten_struct_fields(st, &parsed.structs) {
                        for (path, fkind) in leaves {
                            let fv = struct_path_var(pn, &path);
                            let ofv = old_struct_path_var(pn, &path);
                            match fkind {
                                LeafFieldKind::Scalar { .. } => { main_wp = main_wp.subst(&ofv, &Term::Var(fv)); }
                                LeafFieldKind::Slice(_) | LeafFieldKind::Array(_, _) => { main_wp = main_wp.subst_slice(&ofv, &fv); }
                            }
                        }
                    }
                }
                ParamKind::Enum(es) => { main_wp = subst_old_enum_to_var(main_wp, pn, es); }
            }
        }
    }
    if let Some(ref dec_t) = fn_decreases_term {
        main_wp = main_wp.subst(ENTRY_DECREASES_VAR, dec_t);
    }
    if !req_shift_goals.is_empty() {
        let rs_goal = Formula::and_f(req_shift_goals);
        let aug_hyps = augment_hyps_with_recursive_spec_axioms(&wp.domain_axioms, &rs_goal, &parsed.specs);
        out.push(ExpectedVc {
            kind: "fn",
            item: pf.display_name.clone(),
            obligation: "requires_shift_safety".into(),
            arr_bounds: wp.arr_bounds.clone(),
            hyps: aug_hyps,
            goal: rs_goal,
        });
    }
    if let Some(dec_entry_goal) = fn_decreases_entry_goal {
        let aug_hyps = augment_hyps_with_recursive_spec_axioms(&pre_hyps, &dec_entry_goal, &parsed.specs);
        out.push(ExpectedVc {
            kind: "fn",
            item: pf.display_name.clone(),
            obligation: "decreases_entry".into(),
            arr_bounds: wp.arr_bounds.clone(),
            hyps: aug_hyps,
            goal: dec_entry_goal,
        });
    }
    if !ens_shift_obs.is_empty() {
        let mut es_wp = wp.wp_fn_body(&body, Formula::and_f(ens_shift_obs))?;
        for (pn, pk, is_inout) in &pf.params {
            if *is_inout {
                match pk {
                    ParamKind::Scalar { .. } | ParamKind::TypeParam(_) => { es_wp = es_wp.subst(&format!("__old_{pn}"), &Term::Var(pn.clone())); }
                    ParamKind::Slice(_) | ParamKind::Array(_, _) | ParamKind::OpaqueSlice(_) | ParamKind::OpaqueBuf(_) | ParamKind::OpaqueArray(_, _) => { es_wp = es_wp.subst_slice(&format!("__old_{pn}"), pn); }
                    ParamKind::Struct(st) => {
                        if let Some(leaves) = flatten_struct_fields(st, &parsed.structs) {
                            for (path, fkind) in leaves {
                                let fv = struct_path_var(pn, &path);
                                let ofv = old_struct_path_var(pn, &path);
                                match fkind {
                                    LeafFieldKind::Scalar { .. } => { es_wp = es_wp.subst(&ofv, &Term::Var(fv)); }
                                    LeafFieldKind::Slice(_) | LeafFieldKind::Array(_, _) => { es_wp = es_wp.subst_slice(&ofv, &fv); }
                                }
                            }
                        }
                    }
                    ParamKind::Enum(es) => { es_wp = subst_old_enum_to_var(es_wp, pn, es); }
                }
            }
        }
        if let Some(ref dec_t) = fn_decreases_term {
            es_wp = es_wp.subst(ENTRY_DECREASES_VAR, dec_t);
        }
        let aug_hyps = augment_hyps_with_recursive_spec_axioms(&pre_hyps, &es_wp, &parsed.specs);
        out.push(ExpectedVc {
            kind: "fn",
            item: pf.display_name.clone(),
            obligation: "ensures_shift_safety".into(),
            arr_bounds: wp.arr_bounds.clone(),
            hyps: aug_hyps,
            goal: es_wp,
        });
    }
    let rctx = ReplayCtx { domain_axioms: wp.domain_axioms, arr_bounds: wp.arr_bounds, arr_lens: wp.lctx.arr_lens, verified: verified_thms, specs: &parsed.specs, gaps };
    let ok = rctx.replay(&pf.steps, &base_params, &fn_reqs, pre_hyps, main_wp, "fn", &pf.display_name, "entry_and_postcondition", &mut out)?;
    if !ok { return Err(format!("fn `{}` proof script did not close", pf.display_name)); }
    let info = BoundFnInfo { name: pf.display_name.clone(), param_sig: pf.param_sig.clone(), ret_sig: pf.ret_sig.clone(), requires: fn_reqs, ensures: fn_enss };
    Ok((info, out))
}
