//! Verification, termination checking, and bounded definitional unfolding for `spec fn`.

use super::consts::ConstVal;
use super::lift::{is_canonical_byte_count_spec, is_canonical_range_prod_spec};
use super::types::{
    check_plain_name, IntType, ParamKind, SpecBody, SpecDef, SpecKind, SpecParamKind, VerifiedTheorem, decode_specfn_symbol,
    encode_specfn_symbol, extract_slice_var, validate_verified_type,
};
use super::{check_item_requires_sat, make_base_ctx, prove_vc_maybe_traced, requires_warning};
use crate::bigint::BigInt;
use crate::logic::{Formula, Term};
use crate::trace::VcTrace;
use crate::deps::{DepIndex, Root};
use crate::{cache, ProofTime, VerifyOptions};
use flint_core::Diag;
use flint_syntax::*;
use std::collections::{BTreeMap, BTreeSet};

/// Simultaneous capture-avoiding substitution of a `SpecDef`'s parameters (both scalar and slice/array)
/// into a `Term`.
pub(super) fn subst_spec_term(
    t: &Term,
    params: &[(String, SpecParamKind)],
    slice_args: &[String],
    scalar_args: &[Term],
) -> Term {
    let mut scalar_pairs: Vec<(&str, &Term)> = Vec::new();
    let mut slice_pairs: Vec<(&str, &str)> = Vec::new();
    let (mut si, mut ai) = (0usize, 0usize);
    for (pname, pk) in params {
        match pk {
            SpecParamKind::Scalar { .. } => {
                if let Some(arg) = scalar_args.get(si) {
                    scalar_pairs.push((pname.as_str(), arg));
                }
                si += 1;
            }
            SpecParamKind::Slice { .. } | SpecParamKind::Array { .. } => {
                if let Some(arr) = slice_args.get(ai) {
                    slice_pairs.push((pname.as_str(), arr.as_str()));
                }
                ai += 1;
            }
        }
    }
    let mut used = BTreeSet::new();
    t.collect_vars(&mut used);
    for (_, a) in &scalar_pairs {
        a.collect_vars(&mut used);
    }
    let mut s_tmps = Vec::with_capacity(scalar_pairs.len());
    for i in 0..scalar_pairs.len() {
        let mut cand = format!("__sp_s{i}");
        while used.contains(&cand) {
            cand.push('_');
        }
        used.insert(cand.clone());
        s_tmps.push(cand);
    }
    let mut res = t.clone();
    for ((pn, _), tmp) in scalar_pairs.iter().zip(&s_tmps) {
        res = res.subst(pn, &Term::var(tmp));
    }
    for (i, (pn, _)) in slice_pairs.iter().enumerate() {
        res = res.subst_slice(pn, &format!("__sp_a{i}"));
    }
    for ((_, av), tmp) in scalar_pairs.iter().zip(&s_tmps) {
        res = res.subst(tmp, av);
    }
    for (i, (_, arr)) in slice_pairs.iter().enumerate() {
        res = res.subst_slice(&format!("__sp_a{i}"), arr);
    }
    res
}

/// Simultaneous capture-avoiding substitution of a `SpecDef`'s parameters (both scalar and slice/array)
/// into a `Formula`.
pub(super) fn subst_spec_formula(
    f: &Formula,
    params: &[(String, SpecParamKind)],
    slice_args: &[String],
    scalar_args: &[Term],
) -> Formula {
    let mut scalar_pairs: Vec<(&str, &Term)> = Vec::new();
    let mut slice_pairs: Vec<(&str, &str)> = Vec::new();
    let (mut si, mut ai) = (0usize, 0usize);
    for (pname, pk) in params {
        match pk {
            SpecParamKind::Scalar { .. } => {
                if let Some(arg) = scalar_args.get(si) {
                    scalar_pairs.push((pname.as_str(), arg));
                }
                si += 1;
            }
            SpecParamKind::Slice { .. } | SpecParamKind::Array { .. } => {
                if let Some(arr) = slice_args.get(ai) {
                    slice_pairs.push((pname.as_str(), arr.as_str()));
                }
                ai += 1;
            }
        }
    }
    let mut used = BTreeSet::new();
    f.collect_vars(&mut used);
    for (_, a) in &scalar_pairs {
        a.collect_vars(&mut used);
    }
    let mut s_tmps = Vec::with_capacity(scalar_pairs.len());
    for i in 0..scalar_pairs.len() {
        let mut cand = format!("__sp_s{i}");
        while used.contains(&cand) {
            cand.push('_');
        }
        used.insert(cand.clone());
        s_tmps.push(cand);
    }
    let mut res = f.clone();
    for ((pn, _), tmp) in scalar_pairs.iter().zip(&s_tmps) {
        res = res.subst(pn, &Term::var(tmp));
    }
    for (i, (pn, _)) in slice_pairs.iter().enumerate() {
        res = res.subst_slice(pn, &format!("__sp_a{i}"));
    }
    for ((_, av), tmp) in scalar_pairs.iter().zip(&s_tmps) {
        res = res.subst(tmp, av);
    }
    for (i, (_, arr)) in slice_pairs.iter().enumerate() {
        res = res.subst_slice(&format!("__sp_a{i}"), arr);
    }
    res
}

fn collect_expr_callees(expr: &Expr, out: &mut BTreeSet<String>) {
    match &expr.kind {
        ExprKind::Call { callee, args, .. } => {
            out.insert(callee.clone());
            for a in args {
                collect_expr_callees(&a.expr, out);
            }
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            collect_expr_callees(receiver, out);
            for a in args {
                collect_expr_callees(&a.expr, out);
            }
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            collect_expr_callees(lhs, out);
            collect_expr_callees(rhs, out);
        }
        ExprKind::Not(e) | ExprKind::Neg(e) | ExprKind::Cast { expr: e, .. } | ExprKind::Field { base: e, .. } => {
            collect_expr_callees(e, out);
        }
        ExprKind::Index { base, index } => {
            collect_expr_callees(base, out);
            collect_expr_callees(index, out);
        }
        ExprKind::SliceRange { base, lo, hi } => {
            collect_expr_callees(base, out);
            collect_expr_callees(lo, out);
            collect_expr_callees(hi, out);
        }
        ExprKind::If { cond, then_blk, else_blk } => {
            collect_expr_callees(cond, out);
            if let Some(t) = &then_blk.tail {
                collect_expr_callees(t, out);
            }
            if let Some(eb) = else_blk {
                if let Some(t) = &eb.tail {
                    collect_expr_callees(t, out);
                }
            }
        }
        ExprKind::Block(b) => {
            if let Some(t) = &b.tail {
                collect_expr_callees(t, out);
            }
        }
        ExprKind::Forall { lo, hi, body, .. } | ExprKind::Exists { lo, hi, body, .. } => {
            collect_expr_callees(lo, out);
            collect_expr_callees(hi, out);
            collect_expr_callees(body, out);
        }
        _ => {}
    }
}

fn spec_param_kind(p: &Param) -> Result<SpecParamKind, String> {
    if p.mode != ParamMode::Borrow {
        return Err(format!(
            "`spec fn` parameter `{}` cannot be `inout` or `move`",
            p.name
        ));
    }
    match &p.ty {
        TypeExpr::Slice(elem) | TypeExpr::Buf(elem) => {
            let eit = IntType::from_type_expr(elem)
                .ok_or_else(|| format!("unsupported slice element type in spec fn parameter `{}`", p.name))?;
            let (lo, hi) = super::types::elem_type_bounds(elem).unwrap_or_else(|| eit.bounds());
            Ok(SpecParamKind::Slice { lo, hi })
        }
        TypeExpr::Array(elem, len) => {
            let eit = IntType::from_type_expr(elem)
                .ok_or_else(|| format!("unsupported array element type in spec fn parameter `{}`", p.name))?;
            let (lo, hi) = super::types::elem_type_bounds(elem).unwrap_or_else(|| eit.bounds());
            Ok(SpecParamKind::Array { len: *len, lo, hi })
        }
        other => {
            let it = IntType::from_type_expr(other)
                .ok_or_else(|| format!("unsupported parameter type in spec fn parameter `{}`", p.name))?;
            let (pk, _) = super::types::param_domain_info(other);
            let (lo, hi) = match pk {
                super::types::ParamKind::Scalar { lo, hi, .. } => (lo, hi),
                _ => it.bounds(),
            };
            Ok(SpecParamKind::Scalar { ty: it, lo, hi })
        }
    }
}

/// Recursive call site discovered inside a `spec fn` body, together with its exact path condition
/// and enclosing `forall` binders.
struct RecCallSite<'a> {
    callee: String,
    args: &'a [CallArg],
    path_conds: Vec<Formula>,
    forall_binders: Vec<(String, Term, Term)>,
}

fn collect_scc_rec_calls<'a>(
    ctx: &super::VcgContext<'_>,
    expr: &'a Expr,
    scc: &BTreeSet<String>,
    path: &mut Vec<Formula>,
    binders: &mut Vec<(String, Term, Term)>,
    out: &mut Vec<RecCallSite<'a>>,
) -> Result<(), String> {
    match &expr.kind {
        ExprKind::Call { callee, args, .. } => {
            for a in args {
                collect_scc_rec_calls(ctx, &a.expr, scc, path, binders, out)?;
            }
            if scc.contains(callee) {
                out.push(RecCallSite {
                    callee: callee.clone(),
                    args,
                    path_conds: path.clone(),
                    forall_binders: binders.clone(),
                });
            }
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            collect_scc_rec_calls(ctx, receiver, scc, path, binders, out)?;
            for a in args {
                collect_scc_rec_calls(ctx, &a.expr, scc, path, binders, out)?;
            }
        }
        ExprKind::Binary { op: BinOp::And, lhs, rhs } => {
            collect_scc_rec_calls(ctx, lhs, scc, path, binders, out)?;
            let bnames: Vec<String> = binders.iter().map(|(v, _, _)| v.clone()).collect();
            let lf = ctx.lift_formula_bound(lhs, &bnames)?;
            path.push(lf);
            collect_scc_rec_calls(ctx, rhs, scc, path, binders, out)?;
            path.pop();
        }
        ExprKind::Binary { op: BinOp::Or, lhs, rhs } => {
            collect_scc_rec_calls(ctx, lhs, scc, path, binders, out)?;
            let bnames: Vec<String> = binders.iter().map(|(v, _, _)| v.clone()).collect();
            let lf = ctx.lift_formula_bound(lhs, &bnames)?;
            path.push(Formula::not(lf));
            collect_scc_rec_calls(ctx, rhs, scc, path, binders, out)?;
            path.pop();
        }
        ExprKind::Binary { op: BinOp::Implies, lhs, rhs } => {
            collect_scc_rec_calls(ctx, lhs, scc, path, binders, out)?;
            let bnames: Vec<String> = binders.iter().map(|(v, _, _)| v.clone()).collect();
            let lf = ctx.lift_formula_bound(lhs, &bnames)?;
            path.push(lf);
            collect_scc_rec_calls(ctx, rhs, scc, path, binders, out)?;
            path.pop();
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            collect_scc_rec_calls(ctx, lhs, scc, path, binders, out)?;
            collect_scc_rec_calls(ctx, rhs, scc, path, binders, out)?;
        }
        ExprKind::Not(e) | ExprKind::Neg(e) | ExprKind::Cast { expr: e, .. } | ExprKind::Field { base: e, .. } => {
            collect_scc_rec_calls(ctx, e, scc, path, binders, out)?;
        }
        ExprKind::Index { base, index } => {
            collect_scc_rec_calls(ctx, base, scc, path, binders, out)?;
            collect_scc_rec_calls(ctx, index, scc, path, binders, out)?;
        }
        ExprKind::If { cond, then_blk, else_blk } => {
            collect_scc_rec_calls(ctx, cond, scc, path, binders, out)?;
            let bnames: Vec<String> = binders.iter().map(|(v, _, _)| v.clone()).collect();
            let cf = ctx.lift_formula_bound(cond, &bnames)?;
            if then_blk.stmts.is_empty() {
                if let Some(t) = &then_blk.tail {
                    path.push(cf.clone());
                    collect_scc_rec_calls(ctx, t, scc, path, binders, out)?;
                    path.pop();
                }
            }
            if let Some(eb) = else_blk {
                if eb.stmts.is_empty() {
                    if let Some(t) = &eb.tail {
                        path.push(Formula::not(cf));
                        collect_scc_rec_calls(ctx, t, scc, path, binders, out)?;
                        path.pop();
                    }
                }
            }
        }
        ExprKind::Block(b) => {
            if b.stmts.is_empty() {
                if let Some(t) = &b.tail {
                    collect_scc_rec_calls(ctx, t, scc, path, binders, out)?;
                }
            }
        }
        ExprKind::Forall { var, lo, hi, inclusive, body }
        | ExprKind::Exists { var, lo, hi, inclusive, body } => {
            collect_scc_rec_calls(ctx, lo, scc, path, binders, out)?;
            collect_scc_rec_calls(ctx, hi, scc, path, binders, out)?;
            let bnames: Vec<String> = binders.iter().map(|(v, _, _)| v.clone()).collect();
            let lo_t = ctx.lift_term_bound(lo, &bnames)?;
            let hi_raw = ctx.lift_term_bound(hi, &bnames)?;
            let hi_t = if *inclusive { Term::add(hi_raw, Term::int(1)) } else { hi_raw };
            binders.push((var.clone(), lo_t, hi_t));
            collect_scc_rec_calls(ctx, body, scc, path, binders, out)?;
            binders.pop();
        }
        _ => {}
    }
    Ok(())
}

fn wrap_path_and_binders(
    path_conds: &[Formula],
    binders: &[(String, Term, Term)],
    inner: Formula,
) -> Formula {
    let mut f = if path_conds.is_empty() {
        inner
    } else {
        Formula::implies(Formula::and(path_conds.to_vec()), inner)
    };
    for (v, lo, hi) in binders.iter().rev() {
        f = Formula::forall(v.clone(), lo.clone(), hi.clone(), f);
    }
    f
}

/// Build the combined sequential `requires` well-formedness formula:
/// `wf_0 && (R_0 => (wf_1 && (R_1 => ...)))`.
/// Returns `None` if no `requires` clause has any `spec fn` precondition obligations.
pub(super) fn build_requires_spec_wf_goal(
    ctx: &super::VcgContext<'_>,
    req_exprs: &[Expr],
    req_formulas: &[Formula],
) -> Result<Option<Formula>, String> {
    let mut wfs: Vec<Formula> = Vec::with_capacity(req_exprs.len());
    let mut any = false;
    for r in req_exprs {
        let mut obs = Vec::new();
        ctx.collect_spec_call_reqs(r, &mut obs)?;
        if !obs.is_empty() {
            any = true;
        }
        wfs.push(Formula::and(obs));
    }
    if !any {
        return Ok(None);
    }
    let mut acc = Formula::True;
    for i in (0..req_exprs.len()).rev() {
        let mut parts = Vec::new();
        if wfs[i] != Formula::True {
            parts.push(wfs[i].clone());
        }
        if acc != Formula::True {
            parts.push(Formula::implies(req_formulas[i].clone(), acc));
        }
        acc = Formula::and(parts);
    }
    if acc == Formula::True {
        Ok(None)
    } else {
        Ok(Some(acc))
    }
}

/// One proof about a `spec fn`. `(spec, what)` is unique.
struct SpecJob<'a> {
    spec: &'a FnDecl,
    what: &'static str,
    hyps: Vec<Formula>,
    /// `None`: show that the `requires` in `hyps` (after `n_axioms`) can be true.
    goal: Option<Formula>,
    n_axioms: usize,
    arr_bounds: BTreeMap<String, (BigInt, BigInt)>,
    specs: std::sync::Arc<BTreeMap<String, SpecKind>>,
}

/// The result of a `SpecJob`: a warning if there is one.
type SpecJobResult = Result<Option<String>, SpecFailure>;

#[derive(Clone)]
enum SpecFailure {
    Goal(String),
    Requires(Box<Diag>),
}

impl SpecJob<'_> {
    fn run(&self, opts: VerifyOptions, out_traces: &mut Vec<VcTrace>) -> SpecJobResult {
        let Some(goal) = &self.goal else {
            let (axioms, reqs) = self.hyps.split_at(self.n_axioms);
            let mut w = Vec::new();
            return check_item_requires_sat(
                "spec fn",
                &self.spec.name,
                self.spec.name_span,
                &self.spec.requires,
                axioms,
                reqs,
                &self.arr_bounds,
                &mut w,
            )
            .map(|()| w.pop().map(|d| d.message))
            .map_err(|d| SpecFailure::Requires(Box::new(d)));
        };
        prove_vc_maybe_traced(
            &self.hyps,
            goal,
            &self.arr_bounds,
            &self.specs,
            opts,
            "spec",
            &self.spec.name,
            self.what,
            out_traces,
        )
        .map(|_| None)
        .map_err(SpecFailure::Goal)
    }
}

/// `verify_spec_decls` finds the proofs in a first pass, in which each proof counts as done. Then
/// the proofs run in parallel. If one fails, a second pass with the real results makes the
/// diagnostics, because a `spec fn` that failed must not be available to the next ones.
enum SpecPass<'j, 'a> {
    Find(&'j mut Vec<SpecJob<'a>>),
    Report(&'j BTreeMap<(String, &'static str), SpecJobResult>, VerifyOptions),
}

impl<'a> SpecPass<'_, 'a> {
    fn need(&mut self, job: SpecJob<'a>) -> SpecJobResult {
        match self {
            SpecPass::Find(jobs) => {
                jobs.push(job);
                Ok(None)
            }
            SpecPass::Report(done, opts) => match done.get(&(job.spec.name.clone(), job.what)) {
                Some(r) => r.clone(),
                None => job.run(*opts, &mut Vec::new()),
            },
        }
    }
}

/// How `verify_spec_decls` runs its proofs.
pub(crate) struct SpecRun<'r> {
    pub opts: VerifyOptions,
    pub workers: usize,
    pub deps: &'r DepIndex<'r>,
    pub cache_dir: Option<&'r std::path::Path>,
    /// Prove only these, and accept the others with no proof (`--fn`).
    pub only: Option<&'r BTreeSet<String>>,
}

/// Validate and verify all `spec fn` declarations.
/// Returns the map of successfully verified `SpecKind`s (failed `spec fn`s are NOT inserted).
pub(crate) fn verify_spec_decls(
    specs: &BTreeMap<String, &FnDecl>,
    consts: &BTreeMap<String, ConstVal>,
    run: &SpecRun<'_>,
    out_traces: &mut Vec<VcTrace>,
    diags: &mut Vec<Diag>,
    warnings: &mut Vec<Diag>,
    times: &mut Vec<ProofTime>,
) -> BTreeMap<String, SpecKind> {
    let mut jobs = Vec::new();
    let mut found = Vec::new();
    let verified = spec_decls_pass(specs, consts, &mut SpecPass::Find(&mut jobs), &mut found);

    let mut names: Vec<&str> = jobs.iter().map(|j| j.spec.name.as_str()).collect();
    names.sort_unstable();
    names.dedup();
    names.retain(|n| run.only.is_none_or(|o| o.contains(*n)));
    let hits: BTreeMap<&str, (String, Option<cache::Entry>)> = cache::run_parallel(
        names.len(),
        run.workers,
        |_| 0,
        |i| {
            let hash = run.deps.closure(Root::Spec(specs[names[i]]), 0).hash;
            let hit = if run.opts.emit_trace { None } else { cache::load(run.cache_dir, &hash) };
            (names[i], (hash, hit))
        },
    )
    .into_iter()
    .collect();

    let todo: Vec<&SpecJob<'_>> = jobs
        .iter()
        .filter(|j| matches!(hits.get(j.spec.name.as_str()), Some((_, None))))
        .collect();
    let results = cache::run_parallel(
        todo.len(),
        run.workers,
        |i| todo[i].spec.span.end.saturating_sub(todo[i].spec.span.start),
        |i| {
            let t0 = std::time::Instant::now();
            let mut traces = Vec::new();
            let res = todo[i].run(run.opts, &mut traces);
            (res, traces, t0.elapsed())
        },
    );

    let mut by_key: BTreeMap<(String, &'static str), SpecJobResult> = BTreeMap::new();
    let mut entries: BTreeMap<&str, (Option<cache::Entry>, std::time::Duration)> = BTreeMap::new();
    for (job, (res, traces, time)) in todo.iter().zip(results) {
        out_traces.extend(traces);
        let e = entries
            .entry(&job.spec.name)
            .or_insert_with(|| (Some(cache::Entry::default()), std::time::Duration::ZERO));
        e.1 += time;
        match &res {
            Ok(w) => {
                if let Some(entry) = &mut e.0 {
                    entry.warnings.extend(w.clone());
                }
            }
            Err(_) => e.0 = None,
        }
        by_key.insert((job.spec.name.clone(), job.what), res);
    }
    for (name, (hash, hit)) in &hits {
        let (entry, time) = match hit {
            Some(e) => (Some(e), std::time::Duration::ZERO),
            None => {
                let (e, time) = &entries[name];
                if let Some(e) = e {
                    cache::store(run.cache_dir, hash, e);
                }
                (e.as_ref(), *time)
            }
        };
        times.push(ProofTime { name: (*name).to_string(), cache_hit: hit.is_some(), time });
        for w in entry.into_iter().flat_map(|e| &e.warnings) {
            let spec = specs[*name];
            warnings.push(requires_warning(w.clone(), spec.name_span, &spec.requires));
        }
    }
    if by_key.values().all(|r| r.is_ok()) {
        diags.extend(found);
        return verified;
    }
    // A cached proof has no entry in `by_key`, and a job with no entry runs again. Mark it.
    for j in &jobs {
        by_key.entry((j.spec.name.clone(), j.what)).or_insert(Ok(None));
    }
    spec_decls_pass(specs, consts, &mut SpecPass::Report(&by_key, run.opts), diags)
}

fn spec_decls_pass<'a>(
    specs: &BTreeMap<String, &'a FnDecl>,
    consts: &BTreeMap<String, ConstVal>,
    pass: &mut SpecPass<'_, 'a>,
    diags: &mut Vec<Diag>,
) -> BTreeMap<String, SpecKind> {
    let mut verified: BTreeMap<String, SpecKind> = BTreeMap::new();
    let mut general_specs: BTreeMap<String, &'a FnDecl> = BTreeMap::new();
    let empty_structs: BTreeMap<String, &StructDecl> = BTreeMap::new();

    // Pass 1: basic structural validation & legacy ByteCount/RangeProd classification.
    for (name, spec) in specs {
        if !spec.effects.is_empty() {
            diags.push(Diag::error(
                "F401",
                spec.name_span,
                format!("spec fn `{name}` must be pure (`with {{}}`), found effects {:?}", spec.effects),
            ));
            continue;
        }
        if spec.proof.is_some() {
            diags.push(Diag::error(
                "F401",
                spec.name_span,
                format!("spec fn `{name}` cannot have a `proof {{ ... }}` block"),
            ));
            continue;
        }
        if spec.spec_mode == SpecMode::Open
            && spec.requires.is_empty()
            && spec.ensures.is_empty()
            && spec.decreases.is_none()
        {
            if is_canonical_byte_count_spec(spec) {
                verified.insert(name.clone(), SpecKind::ByteCount);
                continue;
            }
            if is_canonical_range_prod_spec(spec) {
                verified.insert(name.clone(), SpecKind::RangeProd);
                continue;
            }
        }
        if spec.spec_mode != SpecMode::NoBody && (!spec.body.stmts.is_empty() || spec.body.tail.is_none()) {
            diags.push(Diag::error(
                "F401",
                spec.name_span,
                format!("spec fn `{name}` rejected: unsupported body in `spec fn {name}`"),
            ));
            continue;
        }
        let mut seen_params = BTreeSet::new();
        let mut bad = false;
        for p in &spec.params {
            if !seen_params.insert(p.name.as_str()) {
                diags.push(Diag::error(
                    "F401",
                    p.span,
                    format!("spec fn `{name}` rejected: duplicate parameter `{}` in spec fn `{name}`", p.name),
                ));
                bad = true;
                break;
            }
            if let Err(msg) = check_plain_name(&p.name).and_then(|()| validate_verified_type(&p.ty, &empty_structs, &BTreeMap::new(), &spec.type_params, false, false, false)) {
                diags.push(Diag::error(
                    "F401",
                    p.span,
                    format!("spec fn `{name}` rejected: {msg}"),
                ));
                bad = true;
                break;
            }
            if let Err(msg) = spec_param_kind(p) {
                diags.push(Diag::error("F401", p.span, format!("spec fn `{name}` rejected: {msg}")));
                bad = true;
                break;
            }
        }
        if bad {
            continue;
        }
        if let Err(msg) = validate_verified_type(&spec.ret_ty, &empty_structs, &BTreeMap::new(), &spec.type_params, false, false, false) {
            diags.push(Diag::error(
                "F401",
                spec.name_span,
                format!("spec fn `{name}` rejected: {msg}"),
            ));
            continue;
        }
        if IntType::from_type_expr(&spec.ret_ty).is_none() {
            diags.push(Diag::error(
                "F401",
                spec.name_span,
                format!("spec fn `{name}` rejected: return type must be a scalar integer or `bool`"),
            ));
            continue;
        }
        if spec.spec_mode == SpecMode::NoBody {
            // There is nothing to prove: no body, and the parser does not allow a contract.
            let params = spec.params.iter().map(|p| (p.name.clone(), spec_param_kind(p).unwrap())).collect();
            verified.insert(name.clone(), SpecKind::General(SpecDef {
                name: name.clone(),
                params,
                ret_ty: IntType::from_type_expr(&spec.ret_ty).unwrap(),
                is_recursive: false,
                mode: SpecMode::NoBody,
                requires: Vec::new(),
                ensures: Vec::new(),
                decreases: None,
                body: SpecBody::Term(Term::int(0)),
            }));
            continue;
        }
        general_specs.insert(name.clone(), *spec);
    }

    let canonical: Vec<String> = verified.keys().cloned().collect();

    // Pass 2: build call graph among general `spec fn`s, check callees, compute SCCs & topological order.
    let mut body_callees: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut header_callees: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut valid_nodes: BTreeSet<String> = BTreeSet::new();

    for (name, spec) in &general_specs {
        let mut bc = BTreeSet::new();
        if let Some(tail) = &spec.body.tail {
            collect_expr_callees(tail, &mut bc);
        }
        let mut hc = BTreeSet::new();
        for r in &spec.requires {
            collect_expr_callees(r, &mut hc);
        }
        for e in &spec.ensures {
            collect_expr_callees(e, &mut hc);
        }
        if let Some(d) = &spec.decreases {
            collect_expr_callees(d, &mut hc);
        }

        let param_names: BTreeSet<&str> = spec.params.iter().map(|p| p.name.as_str()).collect();
        let mut bad = false;
        for callee in bc.union(&hc) {
            if param_names.contains(callee.as_str()) {
                diags.push(Diag::error(
                    "F401",
                    spec.name_span,
                    format!("spec fn `{name}` rejected: cannot call parameter `{callee}` as function"),
                ));
                bad = true;
                break;
            }
            if matches!(callee.as_str(), "min" | "max") {
                continue;
            }
            if !specs.contains_key(callee) {
                diags.push(Diag::error(
                    "F401",
                    spec.name_span,
                    format!("spec fn `{name}` rejected: unsupported call to non-spec function `{callee}`"),
                ));
                bad = true;
                break;
            }
        }
        if bad {
            continue;
        }
        bc.retain(|c| general_specs.contains_key(c));
        hc.retain(|c| general_specs.contains_key(c));
        body_callees.insert(name.clone(), bc);
        header_callees.insert(name.clone(), hc);
        valid_nodes.insert(name.clone());
    }

    // Compute transitive reachability over `body_callees ∪ header_callees`.
    let mut reach: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for n in &valid_nodes {
        let mut visited = BTreeSet::new();
        let mut stack: Vec<String> = Vec::new();
        for c in body_callees.get(n).into_iter().flatten().chain(header_callees.get(n).into_iter().flatten()) {
            if valid_nodes.contains(c) && visited.insert(c.clone()) {
                stack.push(c.clone());
            }
        }
        while let Some(cur) = stack.pop() {
            for nxt in body_callees.get(&cur).into_iter().flatten().chain(header_callees.get(&cur).into_iter().flatten()) {
                if valid_nodes.contains(nxt) && visited.insert(nxt.clone()) {
                    stack.push(nxt.clone());
                }
            }
        }
        reach.insert(n.clone(), visited);
    }

    // Partition `valid_nodes` into SCCs.
    let mut assigned: BTreeSet<String> = BTreeSet::new();
    let mut sccs: Vec<BTreeSet<String>> = Vec::new();
    for n in &valid_nodes {
        if assigned.contains(n) {
            continue;
        }
        let mut comp = BTreeSet::new();
        comp.insert(n.clone());
        let rn = &reach[n];
        for m in &valid_nodes {
            if m != n && rn.contains(m) && reach[m].contains(n) {
                comp.insert(m.clone());
            }
        }
        for m in &comp {
            assigned.insert(m.clone());
        }
        sccs.push(comp);
    }

    // Topologically sort SCCs so callees come before callers (deterministic tie-break by smallest member name).
    let mut ordered_sccs: Vec<BTreeSet<String>> = Vec::with_capacity(sccs.len());
    let mut placed: BTreeSet<String> = BTreeSet::new();
    let mut remaining = sccs;
    while !remaining.is_empty() {
        let idx = remaining
            .iter()
            .position(|comp| {
                comp.iter().all(|u| {
                    body_callees
                        .get(u)
                        .into_iter()
                        .flatten()
                        .chain(header_callees.get(u).into_iter().flatten())
                        .all(|v| !valid_nodes.contains(v) || comp.contains(v) || placed.contains(v))
                })
            })
            .unwrap_or(0);
        let comp = remaining.remove(idx);
        for m in &comp {
            placed.insert(m.clone());
        }
        ordered_sccs.push(comp);
    }

    // Pass 3: Verify each SCC in topological order.
    let empty_theorems = BTreeMap::new();
    for comp in ordered_sccs {
        let is_recursive = comp.len() > 1
            || comp
                .iter()
                .next()
                .is_some_and(|n| reach.get(n).is_some_and(|r| r.contains(n)));

        // Check no circular references in headers and mandatory `decreases` for recursive SCCs.
        let mut scc_ok = true;
        for name in &comp {
            let spec = general_specs[name];
            for hc in header_callees.get(name).into_iter().flatten() {
                if comp.contains(hc) {
                    diags.push(Diag::error(
                        "F401",
                        spec.name_span,
                        format!(
                            "spec fn `{name}` rejected: `requires`/`ensures`/`decreases` cannot recursively reference `{hc}`"
                        ),
                    ));
                    scc_ok = false;
                    break;
                }
            }
            if !scc_ok {
                continue;
            }
            if is_recursive && spec.decreases.is_none() {
                diags.push(Diag::error(
                    "F401",
                    spec.name_span,
                    format!(
                        "recursive spec fn `{name}` requires a `decreases` termination measure"
                    ),
                ));
                scc_ok = false;
            }
        }
        if !scc_ok {
            continue;
        }

        // The specs that this SCC can use: the canonical ones, and the verified ones that it reaches.
        // All of them were verified before it, so the SCC cannot use itself as a fact.
        let used: BTreeSet<&String> = comp.iter().filter_map(|n| reach.get(n)).flatten().collect();
        let prior: std::sync::Arc<BTreeMap<String, SpecKind>> = std::sync::Arc::new(
            canonical
                .iter()
                .chain(used.into_iter().filter(|n| !comp.contains(*n)))
                .filter_map(|n| verified.get(n).map(|k| (n.clone(), k.clone())))
                .collect(),
        );

        // Lift headers (`requires`, `ensures`, `decreases`) using ONLY previously verified specs.
        struct LiftedHeader {
            name: String,
            params: Vec<(String, SpecParamKind)>,
            ret_ty: IntType,
            requires: Vec<Formula>,
            ensures: Vec<Formula>,
            decreases: Option<Term>,
            domain_axioms: Vec<Formula>,
            arr_bounds: BTreeMap<String, (BigInt, BigInt)>,
        }

        let mut headers: BTreeMap<String, LiftedHeader> = BTreeMap::new();
        for name in &comp {
            let spec = general_specs[name];
            let ret_ty = IntType::from_type_expr(&spec.ret_ty).unwrap();
            let mut params = Vec::with_capacity(spec.params.len());
            for p in &spec.params {
                params.push((p.name.clone(), spec_param_kind(p).unwrap()));
            }
            let mut hctx = make_base_ctx(&spec.params, &prior, BTreeMap::new(), consts, &empty_theorems);
            hctx.fn_ret_int_ty = Some(ret_ty);
            hctx.in_contract = true;

            let mut req_formulas = Vec::with_capacity(spec.requires.len());
            for r in &spec.requires {
                match hctx.lift_formula(r) {
                    Ok(rf) => req_formulas.push(rf),
                    Err(msg) => {
                        diags.push(Diag::error("F401", r.span, format!("spec fn `{name}` requires: {msg}")));
                        scc_ok = false;
                        break;
                    }
                }
            }
            if !scc_ok {
                break;
            }

            // Verify `requires` well-formedness (any spec fn calls inside `requires`).
            match build_requires_spec_wf_goal(&hctx, &spec.requires, &req_formulas) {
                Ok(Some(wf_goal)) => {
                    if let Err(SpecFailure::Goal(msg)) = pass.need(SpecJob {
                        spec,
                        what: "spec_requires",
                        hyps: hctx.domain_axioms.clone(),
                        goal: Some(wf_goal),
                        n_axioms: 0,
                        arr_bounds: hctx.arr_bounds.clone(),
                        specs: prior.clone(),
                    }) {
                        diags.push(Diag::error(
                            "F401",
                            spec.name_span,
                            format!("spec fn `{name}` requires precondition check failed: {msg}"),
                        ));
                        scc_ok = false;
                        break;
                    }
                }
                Ok(None) => {}
                Err(msg) => {
                    diags.push(Diag::error("F401", spec.name_span, format!("spec fn `{name}` requires: {msg}")));
                    scc_ok = false;
                    break;
                }
            }

            // Check `requires` satisfiability.
            let mut req_hyps = hctx.domain_axioms.clone();
            req_hyps.extend(req_formulas.iter().cloned());
            if let Err(SpecFailure::Requires(d)) = pass.need(SpecJob {
                spec,
                what: "requires_sat",
                hyps: req_hyps,
                goal: None,
                n_axioms: hctx.domain_axioms.len(),
                arr_bounds: hctx.arr_bounds.clone(),
                specs: prior.clone(),
            }) {
                diags.push(*d);
                scc_ok = false;
                break;
            }

            let mut ens_formulas = Vec::with_capacity(spec.ensures.len());
            for e in &spec.ensures {
                match hctx.lift_formula(e) {
                    Ok(ef) => ens_formulas.push(ef),
                    Err(msg) => {
                        diags.push(Diag::error("F401", e.span, format!("spec fn `{name}` ensures: {msg}")));
                        scc_ok = false;
                        break;
                    }
                }
            }
            if !scc_ok {
                break;
            }

            let dec_term = if let Some(d) = &spec.decreases {
                match hctx.lift_term(d) {
                    Ok(dt) => Some(dt),
                    Err(msg) => {
                        diags.push(Diag::error("F401", d.span, format!("spec fn `{name}` decreases: {msg}")));
                        scc_ok = false;
                        break;
                    }
                }
            } else {
                None
            };

            headers.insert(
                name.clone(),
                LiftedHeader {
                    name: name.clone(),
                    params,
                    ret_ty,
                    requires: req_formulas,
                    ensures: ens_formulas,
                    decreases: dec_term,
                    domain_axioms: hctx.domain_axioms,
                    arr_bounds: hctx.arr_bounds,
                },
            );
        }
        if !scc_ok {
            continue;
        }

        // Build context map with stubs for current SCC (only needed if recursive, so intra-SCC calls lift to Uninterp).
        let mut scc_specs = (*prior).clone();
        if is_recursive {
            for (name, hdr) in &headers {
                scc_specs.insert(
                    name.clone(),
                    SpecKind::General(SpecDef {
                        name: hdr.name.clone(),
                        params: hdr.params.clone(),
                        ret_ty: hdr.ret_ty,
                        is_recursive: true,
                        mode: SpecMode::Open,
                        requires: hdr.requires.clone(),
                        ensures: hdr.ensures.clone(),
                        decreases: hdr.decreases.clone(),
                        body: SpecBody::Term(Term::int(0)),
                    }),
                );
            }
        }

        // Lift bodies and prove termination + safety/ensures for every `spec fn` in the SCC.
        let mut finished_defs: Vec<SpecDef> = Vec::with_capacity(comp.len());
        for name in &comp {
            let spec = general_specs[name];
            let hdr = &headers[name];
            let tail = spec.body.tail.as_deref().unwrap();

            let mut bctx = make_base_ctx(&spec.params, &scc_specs, BTreeMap::new(), consts, &empty_theorems);
            bctx.fn_ret_int_ty = Some(hdr.ret_ty);
            bctx.in_contract = true;

            let body = if hdr.ret_ty == IntType::Bool {
                match bctx.lift_formula(tail) {
                    Ok(f) => SpecBody::Formula(f),
                    Err(msg) => {
                        diags.push(Diag::error("F401", tail.span, format!("spec fn `{name}` rejected: {msg}")));
                        scc_ok = false;
                        break;
                    }
                }
            } else {
                match bctx.lift_term(tail) {
                    Ok(t) => SpecBody::Term(t),
                    Err(msg) => {
                        diags.push(Diag::error("F401", tail.span, format!("spec fn `{name}` rejected: {msg}")));
                        scc_ok = false;
                        break;
                    }
                }
            };

            // Collect all intra-SCC recursive call sites with their exact path conditions & binders.
            let mut rec_sites = Vec::new();
            if is_recursive {
                let mut path = Vec::new();
                let mut binders = Vec::new();
                if let Err(msg) = collect_scc_rec_calls(&bctx, tail, &comp, &mut path, &mut binders, &mut rec_sites) {
                    diags.push(Diag::error("F401", spec.name_span, format!("spec fn `{name}` rejected: {msg}")));
                    scc_ok = false;
                    break;
                }
            }

            // 1. Termination VC (`spec_termination`) when `decreases` is present (required for recursive specs).
            if let Some(dec_expr) = &spec.decreases {
                let dec_self = hdr.decreases.clone().unwrap();
                let mut term_goals = Vec::new();
                if let Err(msg) = bctx.collect_arith_safety_typed(dec_expr, None, &mut term_goals) {
                    diags.push(Diag::error("F401", dec_expr.span, format!("spec fn `{name}` decreases safety: {msg}")));
                    scc_ok = false;
                    break;
                }
                term_goals.push(Formula::Ge(dec_self.clone(), Term::int(0)));

                for site in &rec_sites {
                    let callee_hdr = &headers[&site.callee];
                    if site.args.len() != callee_hdr.params.len() {
                        diags.push(Diag::error(
                            "F401",
                            spec.name_span,
                            format!("spec fn `{name}`: arity mismatch calling `{}`", site.callee),
                        ));
                        scc_ok = false;
                        break;
                    }
                    let mut site_obs = Vec::new();
                    let mut slice_args = Vec::new();
                    let mut scalar_args = Vec::new();
                    for ((_, pk), arg) in callee_hdr.params.iter().zip(site.args.iter()) {
                        match pk {
                            SpecParamKind::Scalar { ty, lo, hi } => {
                                if let Err(msg) = bctx.collect_arith_safety_typed(&arg.expr, Some(*ty), &mut site_obs) {
                                    diags.push(Diag::error("F401", arg.span, format!("spec fn `{name}` recursive call arg: {msg}")));
                                    scc_ok = false;
                                    break;
                                }
                                let at = match bctx.lift_term(&arg.expr) {
                                    Ok(t) => t,
                                    Err(msg) => {
                                        diags.push(Diag::error("F401", arg.span, format!("spec fn `{name}` recursive call arg: {msg}")));
                                        scc_ok = false;
                                        break;
                                    }
                                };
                                let needs_dom = bctx.infer_expr_int_ty(&arg.expr, None).is_none_or(|src_it| {
                                    let (slo, shi) = src_it.bounds();
                                    slo < *lo || shi > *hi
                                });
                                if needs_dom {
                                    site_obs.push(Formula::Ge(at.clone(), Term::big(lo.clone())));
                                    site_obs.push(Formula::Le(at.clone(), Term::big(hi.clone())));
                                }
                                scalar_args.push(at);
                            }
                            SpecParamKind::Slice { .. } | SpecParamKind::Array { .. } => {
                                let Some(arr) = extract_slice_var(&arg.expr) else {
                                    diags.push(Diag::error(
                                        "F401",
                                        arg.span,
                                        format!("spec fn `{name}` recursive call slice arg must be a slice/array variable"),
                                    ));
                                    scc_ok = false;
                                    break;
                                };
                                if let SpecParamKind::Array { len, .. } = pk {
                                    site_obs.push(Formula::Eq(bctx.arr_len_term(&arr), Term::int(*len as i128)));
                                }
                                slice_args.push(arr);
                            }
                        }
                    }
                    if !scc_ok {
                        break;
                    }
                    let dec_callee = subst_spec_term(
                        callee_hdr.decreases.as_ref().unwrap(),
                        &callee_hdr.params,
                        &slice_args,
                        &scalar_args,
                    );
                    site_obs.push(Formula::Ge(dec_callee.clone(), Term::int(0)));
                    site_obs.push(Formula::Lt(dec_callee, dec_self.clone()));
                    for r in &callee_hdr.requires {
                        site_obs.push(subst_spec_formula(r, &callee_hdr.params, &slice_args, &scalar_args));
                    }
                    term_goals.push(wrap_path_and_binders(
                        &site.path_conds,
                        &site.forall_binders,
                        Formula::and(site_obs),
                    ));
                }
                if !scc_ok {
                    break;
                }

                let mut term_hyps = hdr.domain_axioms.clone();
                term_hyps.extend(hdr.requires.iter().cloned());
                let term_goal = Formula::and(term_goals);
                if let Err(SpecFailure::Goal(msg)) = pass.need(SpecJob {
                    spec,
                    what: "spec_termination",
                    hyps: term_hyps,
                    goal: Some(term_goal),
                    n_axioms: 0,
                    arr_bounds: hdr.arr_bounds.clone(),
                    specs: prior.clone(),
                }) {
                    diags.push(Diag::error(
                        "F401",
                        dec_expr.span,
                        format!("spec fn `{name}` termination proof (`decreases`) failed: {msg}"),
                    ));
                    scc_ok = false;
                    break;
                }
            }

            // 2. Safety & `ensures` VC (`spec_safety`) under `dom ∧ reqs ∧ (well-founded IH for intra-SCC calls)`.
            let mut safety_obs = Vec::new();
            if let Err(msg) = bctx.collect_arith_safety_typed(tail, Some(hdr.ret_ty), &mut safety_obs) {
                diags.push(Diag::error("F401", tail.span, format!("spec fn `{name}` rejected: {msg}")));
                scc_ok = false;
                break;
            }
            for e in &spec.ensures {
                if let Err(msg) = bctx.collect_spec_call_reqs(e, &mut safety_obs) {
                    diags.push(Diag::error("F401", e.span, format!("spec fn `{name}` ensures: {msg}")));
                    scc_ok = false;
                    break;
                }
            }
            if !scc_ok {
                break;
            }
            let body_as_term = match &body {
                SpecBody::Term(t) => t.clone(),
                SpecBody::Formula(f) => Term::ite(f.clone(), Term::int(1), Term::int(0)),
            };
            for ef in &hdr.ensures {
                safety_obs.push(ef.subst("result", &body_as_term));
            }
            let safety_goal = Formula::and(safety_obs);
            if safety_goal != Formula::True {
                let mut safety_hyps = hdr.domain_axioms.clone();
                safety_hyps.extend(hdr.requires.iter().cloned());

                // Sound well-founded induction hypotheses for intra-SCC calls (ONLY after `spec_termination` passed!):
                for site in &rec_sites {
                    let callee_hdr = &headers[&site.callee];
                    let mut slice_args = Vec::new();
                    let mut scalar_args = Vec::new();
                    for ((_, pk), arg) in callee_hdr.params.iter().zip(site.args.iter()) {
                        match pk {
                            SpecParamKind::Scalar { .. } => {
                                scalar_args.push(bctx.lift_term(&arg.expr).unwrap());
                            }
                            SpecParamKind::Slice { .. } | SpecParamKind::Array { .. } => {
                                slice_args.push(extract_slice_var(&arg.expr).unwrap());
                            }
                        }
                    }
                    let uf = Term::Uninterp {
                        name: encode_specfn_symbol(&site.callee, &slice_args),
                        args: scalar_args.clone(),
                    };
                    let (rlo, rhi) = callee_hdr.ret_ty.bounds();
                    let mut ih_parts = vec![
                        Formula::Ge(uf.clone(), Term::big(rlo)),
                        Formula::Le(uf.clone(), Term::big(rhi)),
                    ];
                    for ef in &callee_hdr.ensures {
                        let inst = subst_spec_formula(ef, &callee_hdr.params, &slice_args, &scalar_args);
                        ih_parts.push(inst.subst("result", &uf));
                    }
                    safety_hyps.push(wrap_path_and_binders(
                        &site.path_conds,
                        &site.forall_binders,
                        Formula::and(ih_parts),
                    ));
                }

                if let Err(SpecFailure::Goal(msg)) = pass.need(SpecJob {
                    spec,
                    what: "spec_safety",
                    hyps: safety_hyps,
                    goal: Some(safety_goal),
                    n_axioms: 0,
                    arr_bounds: hdr.arr_bounds.clone(),
                    specs: prior.clone(),
                }) {
                    diags.push(Diag::error(
                        "F401",
                        spec.name_span,
                        format!("spec fn `{name}` arithmetic safety/ensures failed: {msg}"),
                    ));
                    scc_ok = false;
                    break;
                }
            }

            finished_defs.push(SpecDef {
                name: hdr.name.clone(),
                params: hdr.params.clone(),
                ret_ty: hdr.ret_ty,
                is_recursive,
                mode: spec.spec_mode,
                requires: hdr.requires.clone(),
                ensures: hdr.ensures.clone(),
                decreases: hdr.decreases.clone(),
                body,
            });
        }

        if scc_ok {
            for def in finished_defs {
                verified.insert(def.name.clone(), SpecKind::General(def));
            }
        }
    }

    verified
}

// ============================================================================
// Deterministic Bounded Definitional Unfolding for Verified Recursive `spec fn`s
// ============================================================================

type UnfoldKey = (Vec<(String, Term, Term)>, String, Vec<String>, Vec<Term>);

fn eval_const_term(t: &Term) -> Option<BigInt> {
    match t {
        Term::Int(v) => Some(v.clone()),
        Term::Add(a, b) => Some(eval_const_term(a)?.add(&eval_const_term(b)?)),
        Term::Sub(a, b) => Some(eval_const_term(a)?.sub(&eval_const_term(b)?)),
        Term::Mul(a, b) => {
            let av = eval_const_term(a)?;
            let bv = eval_const_term(b)?;
            if av.bit_len() + bv.bit_len() > 512 {
                return None;
            }
            Some(av.mul(&bv))
        }
        Term::Div(a, b) => {
            let av = eval_const_term(a)?;
            let bv = eval_const_term(b)?;
            if !av.is_neg() && bv.is_pos() { Some(av.div_floor_pos(&bv)) } else { None }
        }
        Term::Mod(a, b) => {
            let av = eval_const_term(a)?;
            let bv = eval_const_term(b)?;
            if !av.is_neg() && bv.is_pos() { Some(av.div_rem_pos(&bv).1) } else { None }
        }
        Term::BitAnd(a, b) => {
            let av = eval_const_term(a)?;
            let bv = eval_const_term(b)?;
            if !av.is_neg() && !bv.is_neg() { Some(av.bitand_nn(&bv)) } else { None }
        }
        Term::BitOr(a, b) => {
            let av = eval_const_term(a)?;
            let bv = eval_const_term(b)?;
            if !av.is_neg() && !bv.is_neg() { Some(av.bitor_nn(&bv)) } else { None }
        }
        Term::BitXor(a, b) => {
            let av = eval_const_term(a)?;
            let bv = eval_const_term(b)?;
            if !av.is_neg() && !bv.is_neg() { Some(av.bitxor_nn(&bv)) } else { None }
        }
        Term::Shl(a, b) => {
            let av = eval_const_term(a)?;
            let bv = eval_const_term(b)?.to_u32()?;
            if !av.is_neg() && bv <= 127 && av.bit_len() + (bv as usize) <= 512 {
                Some(av.shl_nn(bv))
            } else {
                None
            }
        }
        Term::Shr(a, b) => {
            let av = eval_const_term(a)?;
            let bv = eval_const_term(b)?.to_u32()?;
            if !av.is_neg() && bv <= 127 { Some(av.shr_nn(bv)) } else { None }
        }
        _ => None,
    }
}

fn filter_needed_binders(
    binders: &[(String, Term, Term)],
    args: &[Term],
) -> Vec<(String, Term, Term)> {
    let mut needed_vars = BTreeSet::new();
    for a in args {
        a.collect_vars(&mut needed_vars);
    }
    let mut keep = vec![false; binders.len()];
    for i in (0..binders.len()).rev() {
        if needed_vars.contains(&binders[i].0) {
            keep[i] = true;
            binders[i].1.collect_vars(&mut needed_vars);
            binders[i].2.collect_vars(&mut needed_vars);
        }
    }
    binders
        .iter()
        .enumerate()
        .filter(|(i, _)| keep[*i])
        .map(|(_, b)| b.clone())
        .collect()
}

fn collect_rec_spec_terms_in_term(
    t: &Term,
    verified_specs: &BTreeMap<String, SpecKind>,
    binders: &mut Vec<(String, Term, Term)>,
    out: &mut BTreeSet<UnfoldKey>,
) {
    match t {
        Term::Int(_) | Term::Var(_) | Term::Len(_) => {}
        Term::Select { idx, .. } => collect_rec_spec_terms_in_term(idx, verified_specs, binders, out),
        Term::Add(a, b)
        | Term::Sub(a, b)
        | Term::Mul(a, b)
        | Term::Div(a, b)
        | Term::Mod(a, b)
        | Term::BitAnd(a, b)
        | Term::BitOr(a, b)
        | Term::BitXor(a, b)
        | Term::Shl(a, b)
        | Term::Shr(a, b) => {
            collect_rec_spec_terms_in_term(a, verified_specs, binders, out);
            collect_rec_spec_terms_in_term(b, verified_specs, binders, out);
        }
        Term::Ite { cond, then_t, else_t } => {
            collect_rec_spec_terms_in_formula(cond, verified_specs, binders, out);
            collect_rec_spec_terms_in_term(then_t, verified_specs, binders, out);
            collect_rec_spec_terms_in_term(else_t, verified_specs, binders, out);
        }
        Term::RangeCount { needle, lo, hi, .. } => {
            collect_rec_spec_terms_in_term(needle, verified_specs, binders, out);
            collect_rec_spec_terms_in_term(lo, verified_specs, binders, out);
            collect_rec_spec_terms_in_term(hi, verified_specs, binders, out);
        }
        Term::RangeProd { lo, hi, .. } => {
            collect_rec_spec_terms_in_term(lo, verified_specs, binders, out);
            collect_rec_spec_terms_in_term(hi, verified_specs, binders, out);
        }
        Term::Uninterp { name, args } => {
            for a in args {
                collect_rec_spec_terms_in_term(a, verified_specs, binders, out);
            }
            if let Some((sname, sargs)) = decode_specfn_symbol(name) {
                if let Some(SpecKind::General(def)) = verified_specs.get(sname) {
                    if def.is_symbol() {
                        let nb = filter_needed_binders(binders, args);
                        out.insert((
                            nb,
                            sname.to_string(),
                            sargs.into_iter().map(|s| s.to_string()).collect(),
                            args.clone(),
                        ));
                    }
                }
            }
        }
    }
}

fn collect_rec_spec_terms_in_formula(
    f: &Formula,
    verified_specs: &BTreeMap<String, SpecKind>,
    binders: &mut Vec<(String, Term, Term)>,
    out: &mut BTreeSet<UnfoldKey>,
) {
    match f {
        Formula::True | Formula::False => {}
        Formula::Eq(a, b)
        | Formula::Ne(a, b)
        | Formula::Lt(a, b)
        | Formula::Le(a, b)
        | Formula::Gt(a, b)
        | Formula::Ge(a, b) => {
            collect_rec_spec_terms_in_term(a, verified_specs, binders, out);
            collect_rec_spec_terms_in_term(b, verified_specs, binders, out);
        }
        Formula::Not(x) => collect_rec_spec_terms_in_formula(x, verified_specs, binders, out),
        Formula::And(fs) | Formula::Or(fs) => {
            for x in fs {
                collect_rec_spec_terms_in_formula(x, verified_specs, binders, out);
            }
        }
        Formula::Implies(a, b) => {
            collect_rec_spec_terms_in_formula(a, verified_specs, binders, out);
            collect_rec_spec_terms_in_formula(b, verified_specs, binders, out);
        }
        Formula::Forall { var, lo, hi, body } | Formula::Exists { var, lo, hi, body } => {
            collect_rec_spec_terms_in_term(lo, verified_specs, binders, out);
            collect_rec_spec_terms_in_term(hi, verified_specs, binders, out);
            binders.push((var.clone(), lo.clone(), hi.clone()));
            collect_rec_spec_terms_in_formula(body, verified_specs, binders, out);
            binders.pop();
        }
    }
}

/// `uf`, the symbol of `def` for these arguments, is equal to the body of `def`.
fn definition_fact(def: &SpecDef, uf: &Term, slice_args: &[String], scalar_args: &[Term]) -> Formula {
    match &def.body {
        SpecBody::Term(bt) => {
            Formula::Eq(uf.clone(), subst_spec_term(bt, &def.params, slice_args, scalar_args))
        }
        SpecBody::Formula(bf) => {
            let bf_inst = subst_spec_formula(bf, &def.params, slice_args, scalar_args);
            let uf_true = Formula::Eq(uf.clone(), Term::int(1));
            Formula::and(vec![
                Formula::implies(uf_true.clone(), bf_inst.clone()),
                Formula::implies(bf_inst, uf_true),
            ])
        }
    }
}

/// The lemma that `reveal f(..)` applies: `f(params)` is equal to the body of `f`. The checks of the
/// body (overflow, termination) are proofs about `f`, and the lemma exists only if they passed.
pub(super) fn reveal_lemma(
    name: &str,
    specs: &BTreeMap<String, SpecKind>,
) -> Result<VerifiedTheorem, String> {
    let def = match specs.get(name) {
        Some(SpecKind::General(def)) if def.mode == SpecMode::Opaque => def,
        Some(SpecKind::General(def)) if def.mode == SpecMode::NoBody => {
            return Err(format!("cannot reveal `{name}`: this spec fn has no body"));
        }
        Some(_) => return Err(format!("`reveal {name}` is not necessary: the spec fn is not `opaque`")),
        None => return Err(format!("cannot reveal `{name}`: no verified spec fn has this name")),
    };
    let (mut params, mut slices, mut scalars) = (Vec::new(), Vec::new(), Vec::new());
    for (p, kind) in &def.params {
        params.push((p.clone(), match kind {
            SpecParamKind::Scalar { lo, hi, .. } => {
                scalars.push(Term::var(p));
                ParamKind::Scalar { lo: lo.clone(), hi: hi.clone(), is_unsigned: !lo.is_neg() }
            }
            SpecParamKind::Slice { .. } => {
                slices.push(p.clone());
                ParamKind::Slice
            }
            SpecParamKind::Array { len, .. } => {
                slices.push(p.clone());
                ParamKind::Array(*len)
            }
        }));
    }
    let uf = Term::Uninterp { name: encode_specfn_symbol(name, &slices), args: scalars.clone() };
    Ok(VerifiedTheorem {
        name: format!("{REVEAL_PREFIX}{name}"),
        is_lemma: true,
        params,
        requires: def.requires.clone(),
        ensures: vec![definition_fact(def, &uf, &slices, &scalars)],
        sorry_count: 0,
    })
}

/// Append guarded 1-step definitional unfolding axioms (plus bounded depth-4 unfolding for
/// concrete constant-argument calls) for every verified recursive `spec fn` referenced in
/// `(hyps, goal)`. Deterministic order matches `flint-check-proof`'s independent implementation.
pub(super) fn augment_hyps_with_recursive_spec_axioms(
    hyps: &[Formula],
    goal: &Formula,
    verified_specs: &BTreeMap<String, SpecKind>,
) -> Vec<Formula> {
    let has_rec = verified_specs
        .values()
        .any(|sk| matches!(sk, SpecKind::General(d) if d.is_symbol()));
    if !has_rec {
        return hyps.to_vec();
    }

    let mut initial = BTreeSet::new();
    let mut binders = Vec::new();
    for h in hyps {
        collect_rec_spec_terms_in_formula(h, verified_specs, &mut binders, &mut initial);
    }
    collect_rec_spec_terms_in_formula(goal, verified_specs, &mut binders, &mut initial);
    if initial.is_empty() {
        return hyps.to_vec();
    }

    let mut seen: BTreeSet<UnfoldKey> = initial.clone();
    let mut queue: Vec<(UnfoldKey, usize)> = initial.into_iter().map(|k| (k, 0usize)).collect();
    let mut out_hyps = hyps.to_vec();
    let mut qi = 0usize;

    while qi < queue.len() {
        let ((nb, sname, slice_args, scalar_args), depth) = queue[qi].clone();
        qi += 1;
        let Some(SpecKind::General(def)) = verified_specs.get(&sname) else {
            continue;
        };
        let uf = Term::Uninterp {
            name: encode_specfn_symbol(&sname, &slice_args),
            args: scalar_args.clone(),
        };
        let reqs_inst: Vec<Formula> = def
            .requires
            .iter()
            .map(|r| subst_spec_formula(r, &def.params, &slice_args, &scalar_args))
            .collect();
        // Only an open definition is a fact here. An opaque one needs `reveal`.
        let body_eq = (def.mode == SpecMode::Open).then(|| definition_fact(def, &uf, &slice_args, &scalar_args));
        let (rlo, rhi) = def.ret_ty.bounds();
        let mut concl_parts: Vec<Formula> = body_eq.iter().cloned().collect();
        concl_parts.push(Formula::Ge(uf.clone(), Term::big(rlo)));
        concl_parts.push(Formula::Le(uf.clone(), Term::big(rhi)));
        for ef in &def.ensures {
            let inst = subst_spec_formula(ef, &def.params, &slice_args, &scalar_args);
            concl_parts.push(inst.subst("result", &uf));
        }
        let concl = Formula::and(concl_parts);
        let mut axiom = if reqs_inst.is_empty() {
            concl
        } else {
            Formula::implies(Formula::and(reqs_inst), concl)
        };
        for (v, lo, hi) in nb.iter().rev() {
            axiom = Formula::forall(v.clone(), lo.clone(), hi.clone(), axiom);
        }
        out_hyps.push(axiom);

        // Bounded depth-4 unfolding whenever the call's `decreases` measure is a concrete constant
        // (supports mixed constant/symbolic args such as `all_le(b, 2, lim)` as well as `is_even(4)`).
        let Some(body_eq) = body_eq else { continue };
        let parent_dec_const = def.decreases.as_ref().and_then(|d| {
            eval_const_term(&subst_spec_term(d, &def.params, &slice_args, &scalar_args))
        });
        if nb.is_empty() && depth < 4 {
            if let Some(pdec) = parent_dec_const.filter(|v| v.is_pos()) {
                let mut sub_calls = BTreeSet::new();
                let mut sb = Vec::new();
                collect_rec_spec_terms_in_formula(&body_eq, verified_specs, &mut sb, &mut sub_calls);
                for (cnb, cname, cslices, cscalars) in sub_calls {
                    if !cnb.is_empty() {
                        continue;
                    }
                    let Some(SpecKind::General(cdef)) = verified_specs.get(&cname) else {
                        continue;
                    };
                    let norm_scalars: Vec<Term> = cscalars
                        .iter()
                        .map(|a| eval_const_term(a).map(Term::Int).unwrap_or_else(|| a.clone()))
                        .collect();
                    let child_dec = cdef.decreases.as_ref().and_then(|d| {
                        eval_const_term(&subst_spec_term(d, &cdef.params, &cslices, &norm_scalars))
                    });
                    if let Some(cdec) = child_dec {
                        if !cdec.is_neg() && cdec < pdec {
                            let key = (Vec::new(), cname, cslices, norm_scalars);
                            if seen.insert(key.clone()) {
                                queue.push((key, depth + 1));
                            }
                        }
                    }
                }
            }
        }
    }

    out_hyps
}
