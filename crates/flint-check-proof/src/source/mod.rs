//! Self-contained zero-dependency parser, strict allowlist checker, and independent
//! obligation/VC regenerator for Flint `theorem`/`lemma` declarations, `spec fn`s,
//! verified `fn`s (with modular calls, `inout` args, and scalar-field `struct`/`impl`
//! methods) (`flint-check-proof <trace.json> --source <file.fl> [--allow-unbound-fn]`).
//!
//! Removes Flint's VCG from the TCB for every `theorem`/`lemma` and every verified `fn`
//! in the allowlisted subset, and fails closed (`fn <name>: NOT SOURCE-BOUND`, nonzero exit)
//! for any `fn` outside that subset unless `--allow-unbound-fn` is explicitly passed.

mod analysis;
mod ast;
mod callgraph;
mod consts;
mod desugar;
mod dups;
mod generic;
mod lex;
mod lift;
mod modules;
mod parse;
mod parse_decl;
mod replay;
mod req_sat;
mod safety;
mod simd;
mod spec_unfold;
mod wp;
mod wp_call;

use crate::{BigInt, CmpOp, Formula, Term, VerifiedVc, simp_f};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use ast::{
    SpecKind, SpecMode, Step, has_sorry,
    ExpectedVc, LeafFieldKind, ParamKind, U64_MAX, enum_domain_axioms, flatten_struct_fields,
    struct_path_var,
};
use parse_decl::parse_source_file;
use replay::{ReplayCtx, generate_pure_fn_vcs};
use spec_unfold::augment_hyps_with_recursive_spec_axioms;

pub(crate) use ast::{Gap, ParsedTheorem, SourceBindReport};

/// `f` with `simp_f` applied to the condition of each `if`-value in its terms. `simp_f` itself does
/// not go into terms, and the prover and this checker write a negated `&&` or `||` there in
/// different ways (`!(p && q)` and `!p || !q`). The result is equivalent to `f`, thus two formulas
/// with the same result are equivalent. Only the comparison uses it: the proof is checked against
/// the goal of the trace.
fn with_simp_conds(f: &Formula) -> Formula {
    let t = term_with_simp_conds;
    let b = |x: &Formula| Box::new(with_simp_conds(x));
    match f {
        Formula::True | Formula::False => f.clone(),
        Formula::Cmp(op, x, y) => Formula::Cmp(*op, t(x), t(y)),
        Formula::Not(x) => Formula::Not(b(x)),
        Formula::And(fs) => Formula::And(fs.iter().map(with_simp_conds).collect()),
        Formula::Or(fs) => Formula::Or(fs.iter().map(with_simp_conds).collect()),
        Formula::Implies(x, y) => Formula::Implies(b(x), b(y)),
        Formula::Forall { var, lo, hi, body } => Formula::Forall { var: var.clone(), lo: t(lo), hi: t(hi), body: b(body) },
        Formula::Exists { var, lo, hi, body } => Formula::Exists { var: var.clone(), lo: t(lo), hi: t(hi), body: b(body) },
    }
}

fn term_with_simp_conds(t: &Term) -> Term {
    let s = |x: &Term| Box::new(term_with_simp_conds(x));
    match t {
        Term::Int(_) | Term::Var(_) | Term::Len(_) => t.clone(),
        Term::Bin(op, x, y) => Term::Bin(*op, s(x), s(y)),
        Term::Select(a, i) => Term::Select(a.clone(), s(i)),
        Term::Ite(c, x, y) => Term::Ite(Box::new(simp_f(&with_simp_conds(c))), s(x), s(y)),
        Term::RangeCount(a, n, lo, hi) => Term::RangeCount(a.clone(), s(n), s(lo), s(hi)),
        Term::RangeProd(a, lo, hi) => Term::RangeProd(a.clone(), s(lo), s(hi)),
        Term::Uninterp(n, args) => Term::Uninterp(n.clone(), args.iter().map(term_with_simp_conds).collect()),
    }
}

/// The two formulas are equal, or equal when the conditions in their terms are simplified.
fn same_formula(x: &Formula, y: &Formula) -> bool {
    x == y || with_simp_conds(x) == with_simp_conds(y)
}

fn match_vcs_1to1(expected: &[ExpectedVc], trace_vcs: &[&VerifiedVc]) -> Result<(), String> {
    let mut matched = vec![false; trace_vcs.len()];
    for exp in expected {
        let exp_hyps: Vec<Formula> = exp.hyps.iter().map(simp_f).collect();
        let exp_goal = simp_f(&exp.goal);
        let found = trace_vcs.iter().enumerate().find(|(ti, tv)| {
            !matched[*ti]
                && tv.kind == exp.kind
                && tv.item == exp.item
                && (tv.obligation == exp.obligation || (exp.obligation.ends_with("::assert") && tv.obligation.starts_with(&format!("{}(", exp.obligation))))
                && tv.arr_bounds == exp.arr_bounds
                && tv.hyps.len() == exp_hyps.len()
                && tv.hyps.iter().zip(&exp_hyps).all(|(x, y)| same_formula(x, y))
                && same_formula(&tv.goal, &exp_goal)
        });
        let Some((ti, _)) = found else {
            return Err(format!(
                "source-binding FAIL: missing or mismatched proof obligation `{}::{}` (`{}`)",
                exp.item, exp.obligation, exp.kind
            ));
        };
        matched[ti] = true;
    }
    for (ti, tv) in trace_vcs.iter().enumerate() {
        if !matched[ti] {
            return Err(format!(
                "source-binding FAIL: trace contains extra/unmatched {} VC `{}::{}` not in source",
                tv.kind, tv.item, tv.obligation
            ));
        }
    }
    Ok(())
}

/// Independently verify that `verified_vcs` covers EVERY theorem/lemma AND every verified `fn`
/// obligation parsed from `<file.fl>` with exact matching `arr_bounds`, `hyps`, and `goal`.
/// Fails closed (`fn <name>: NOT SOURCE-BOUND`, nonzero exit) on any `fn` VC outside the
/// independent VCG subset unless `allow_unbound_fn` is explicitly `true`.
fn discover_std_dir(entry: &Path) -> Option<PathBuf> {
    if let Ok(env_p) = std::env::var("FLINT_STD") {
        let p = PathBuf::from(env_p);
        if p.is_dir() { return Some(p); }
    }
    let mut cur = entry.parent();
    while let Some(dir) = cur {
        let cand = dir.join("std");
        if cand.join("mem.fl").exists() { return Some(cand); }
        cur = dir.parent();
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        while let Some(dir) = cur {
            let cand = dir.join("std");
            if cand.join("mem.fl").exists() { return Some(cand); }
            cur = dir.parent();
        }
    }
    None
}

fn discover_packages(entry: &Path) -> BTreeMap<String, PathBuf> {
    let mut map = BTreeMap::new();
    let mut cur = entry.parent();
    while let Some(dir) = cur {
        let manifest = dir.join("flint.toml");
        if manifest.exists() {
            if let Ok(txt) = std::fs::read_to_string(&manifest) {
                let mut in_packages = false;
                for raw in txt.lines() {
                    let line = raw.split('#').next().unwrap_or("").trim();
                    if line.is_empty() { continue; }
                    if line.starts_with('[') && line.ends_with(']') {
                        in_packages = line == "[packages]";
                        continue;
                    }
                    if in_packages {
                        if let Some((k, v)) = line.split_once('=') {
                            map.insert(k.trim().to_string(), dir.join(v.trim().trim_matches('"')));
                        }
                    }
                }
            }
            break;
        }
        cur = dir.parent();
    }
    map
}

fn resolve_import_path(
    spec: &str,
    importer_dir: &Path,
    std_root: Option<&Path>,
    packages: &BTreeMap<String, PathBuf>,
) -> Result<PathBuf, String> {
    if let Some(rest) = spec.strip_prefix("std/") {
        let root = std_root.ok_or_else(|| format!("cannot locate Flint `std/` directory for `use \"{spec}\"`"))?;
        return Ok(root.join(rest));
    }
    if let Some(rest) = spec.strip_prefix("pkg:") {
        let (pkg_name, rel) = rest
            .split_once('/')
            .ok_or_else(|| format!("invalid package import `{spec}` (expected `pkg:<name>/<file.fl>`)"))?;
        let pkg_root = packages
            .get(pkg_name)
            .ok_or_else(|| format!("unknown package `{pkg_name}` (not found in `flint.toml`)"))?;
        return Ok(pkg_root.join(rel));
    }
    Ok(importer_dir.join(spec))
}

pub(crate) fn verify_against_source_file(
    entry_path: &Path,
    entry_src: &str,
    verified_vcs: &[VerifiedVc],
    allow_unbound_fn: bool,
    strict_termination: bool,
    allow_sorry: bool,
) -> Result<SourceBindReport, String> {
    let canon = std::fs::canonicalize(entry_path).unwrap_or_else(|_| entry_path.to_path_buf());
    let std_root = discover_std_dir(&canon);
    let packages = discover_packages(&canon);
    let resolve = |spec: &str, dir: &Path| resolve_import_path(spec, dir, std_root.as_deref(), &packages);
    let mut loaded = modules::Loaded::default();
    modules::load(&canon, entry_src, None, &resolve, &mut loaded)?;
    verify_against_source(&loaded.text, verified_vcs, allow_unbound_fn, strict_termination, allow_sorry)
}

pub(crate) fn verify_against_source(
    src: &str,
    verified_vcs: &[VerifiedVc],
    allow_unbound_fn: bool,
    strict_termination: bool,
    allow_sorry: bool,
) -> Result<SourceBindReport, String> {
    dups::check_no_duplicate_definitions(src)?;
    let parsed = parse_source_file(src)?;
    let mut cg_verified_roots: BTreeSet<String> = BTreeSet::new();
    for vfn in &parsed.verified_fn_names {
        let base = parsed.generic_instance_origins.get(vfn).unwrap_or(vfn);
        cg_verified_roots.insert(base.clone());
    }
    let cg = callgraph::check_callgraph_and_termination(
        src,
        &cg_verified_roots,
        strict_termination,
    )?;
    if !allow_sorry
        && (!cg.sorry_fns.is_empty()
            || parsed.theorems.iter().any(|t| has_sorry(&t.steps))
            || parsed.pure_fns.values().any(|f| has_sorry(&f.steps)))
    {
        return Err("source contains forbidden `sorry` (pass --allow-sorry to check the other proofs and list each gap)".into());
    }
    let gaps: std::cell::RefCell<Vec<Gap>> = std::cell::RefCell::new(Vec::new());
    let mut unproven_termination_deps = cg.unproven_deps;
    let mut recursive_sccs = cg.recursive_sccs;
    for (inst_name, base_name) in &parsed.generic_instance_origins {
        if let Some(deps) = unproven_termination_deps.get(base_name).cloned() {
            unproven_termination_deps.insert(inst_name.clone(), deps);
        }
        if let Some(base_scc) = recursive_sccs.get(base_name).cloned() {
            let mut expanded = base_scc.clone();
            for (other_inst, other_base) in &parsed.generic_instance_origins {
                if base_scc.contains(other_base) {
                    expanded.insert(other_inst.clone());
                }
            }
            recursive_sccs.insert(inst_name.clone(), expanded);
        }
    }
    let empty_scc: BTreeSet<String> = BTreeSet::new();
    let trace_spec_vcs: Vec<&VerifiedVc> = verified_vcs.iter().filter(|v| v.kind == "spec").collect();
    match_vcs_1to1(&parsed.spec_vcs, &trace_spec_vcs)?;
    let mut expected_thms: Vec<ExpectedVc> = Vec::new();
    let mut prev_thms: BTreeMap<String, &ParsedTheorem> = BTreeMap::new();
    let mut warnings: Vec<String> = parsed.spec_warnings.clone();

    for thm in &parsed.theorems {
        if prev_thms.contains_key(&thm.name) {
            return Err(format!("source-binding FAIL: duplicate theorem/lemma `{}` in source", thm.name));
        }
        let (mut dom, mut ab, mut al) = (Vec::new(), BTreeMap::new(), BTreeMap::new());
        for (pn, pk) in &thm.params {
            match pk {
                ParamKind::Scalar { lo, hi, .. } => {
                    dom.push(Formula::Cmp(CmpOp::Ge, Term::Var(pn.clone()), Term::Int(lo.clone())));
                    dom.push(Formula::Cmp(CmpOp::Le, Term::Var(pn.clone()), Term::Int(hi.clone())));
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
                                    al.insert(fv.clone(), len);
                                    dom.push(Formula::Cmp(CmpOp::Eq, Term::Len(fv.clone()), Term::Int(BigInt::from_i128(len as i128))));
                                    ab.insert(fv, et.bounds());
                                }
                            }
                        }
                    }
                }
                ParamKind::Enum(es) => {
                    dom.extend(enum_domain_axioms(pn, es));
                }
                ParamKind::Slice(et) => {
                    dom.push(Formula::Cmp(CmpOp::Ge, Term::Len(pn.clone()), Term::Int(BigInt::zero())));
                    dom.push(Formula::Cmp(CmpOp::Le, Term::Len(pn.clone()), Term::Int(BigInt::from_i128(U64_MAX))));
                    ab.insert(pn.clone(), et.bounds());
                }
                ParamKind::Array(len, et) => {
                    al.insert(pn.clone(), *len);
                    dom.push(Formula::Cmp(CmpOp::Eq, Term::Len(pn.clone()), Term::Int(BigInt::from_i128(*len as i128))));
                    ab.insert(pn.clone(), et.bounds());
                }
                ParamKind::TypeParam(_) => {}
                ParamKind::OpaqueSlice(_) | ParamKind::OpaqueBuf(_) => {
                    dom.push(Formula::Cmp(CmpOp::Ge, Term::Len(pn.clone()), Term::Int(BigInt::zero())));
                    dom.push(Formula::Cmp(CmpOp::Le, Term::Len(pn.clone()), Term::Int(BigInt::from_i128(U64_MAX))));
                }
                ParamKind::OpaqueArray(len, _) => {
                    al.insert(pn.clone(), *len);
                    dom.push(Formula::Cmp(CmpOp::Eq, Term::Len(pn.clone()), Term::Int(BigInt::from_i128(*len as i128))));
                }
            }
        }
        let kind = if thm.is_lemma { "lemma" } else { "theorem" };
        if let Some(wf_goal) = &thm.requires_spec_wf {
            let aug_hyps = augment_hyps_with_recursive_spec_axioms(&dom, wf_goal, &parsed.specs);
            expected_thms.push(ExpectedVc {
                kind,
                item: thm.name.clone(),
                obligation: "requires_spec_wf".to_string(),
                arr_bounds: ab.clone(),
                hyps: aug_hyps,
                goal: wf_goal.clone(),
            });
        }
        match req_sat::check_requires_sat(&dom, &thm.requires, &ab) {
            req_sat::ReqSatVerdict::Sat => {}
            req_sat::ReqSatVerdict::Unsat(reason) => {
                return Err(format!(
                    "source-binding FAIL: contradictory `requires` in {kind} `{}`: {reason}",
                    thm.name
                ));
            }
            req_sat::ReqSatVerdict::Unknown(reason) => {
                warnings.push(format!(
                    "warning: satisfiability of `requires` in {kind} `{}` could not be confirmed: {reason}",
                    thm.name
                ));
            }
        }
        if let Some(ss_goal) = &thm.shift_safety_goal {
            let aug_hyps = augment_hyps_with_recursive_spec_axioms(&dom, ss_goal, &parsed.specs);
            expected_thms.push(ExpectedVc {
                kind,
                item: thm.name.clone(),
                obligation: "contract_shift_safety".into(),
                arr_bounds: ab.clone(),
                hyps: aug_hyps,
                goal: ss_goal.clone(),
            });
        }
        let ctx = ReplayCtx { domain_axioms: dom.clone(), arr_bounds: ab.clone(), arr_lens: al, verified: &prev_thms, specs: &parsed.specs, gaps: &gaps };
        let mut base_hyps = dom;
        base_hyps.extend(thm.requires.iter().cloned());
        if let Some(ewf) = &thm.ensures_spec_wf {
            let aug_hyps = augment_hyps_with_recursive_spec_axioms(&base_hyps, ewf, &parsed.specs);
            expected_thms.push(ExpectedVc {
                kind,
                item: thm.name.clone(),
                obligation: "ensures_spec_wf".to_string(),
                arr_bounds: ab.clone(),
                hyps: aug_hyps,
                goal: ewf.clone(),
            });
        }
        if !thm.ensures_safety.is_empty() {
            let sg = Formula::and_f(thm.ensures_safety.clone());
            let aug_hyps = augment_hyps_with_recursive_spec_axioms(&base_hyps, &sg, &parsed.specs);
            expected_thms.push(ExpectedVc {
                kind,
                item: thm.name.clone(),
                obligation: "ensures_safety".into(),
                arr_bounds: ab,
                hyps: aug_hyps,
                goal: sg,
            });
        }
        let goal = Formula::and_f(thm.ensures.clone());
        let ok = ctx.replay(&thm.steps, &thm.params, &thm.requires, base_hyps, goal, kind, &thm.name, "goal", &mut expected_thms)?;
        if !ok { return Err(format!("source theorem `{}` proof script did not close", thm.name)); }
        prev_thms.insert(thm.name.clone(), thm);
    }

    let trace_thm_vcs: Vec<&VerifiedVc> = verified_vcs.iter().filter(|v| v.kind == "theorem" || v.kind == "lemma").collect();
    match_vcs_1to1(&expected_thms, &trace_thm_vcs)?;

    let mut trace_fns: BTreeMap<String, Vec<&VerifiedVc>> = BTreeMap::new();
    for v in verified_vcs.iter().filter(|v| v.kind == "fn") {
        if !parsed.fn_names.contains(&v.item) {
            return Err(format!("source-binding FAIL: trace contains fn `{}` which does not exist in source file", v.item));
        }
        trace_fns.entry(v.item.clone()).or_default().push(v);
    }
    for req_fn in &parsed.verified_fn_names {
        if !trace_fns.contains_key(req_fn) {
            // A `sorry` at the top of a function proof leaves out all its obligations, so the
            // trace has nothing for it. The gap below says so.
            let base = parsed.generic_instance_origins.get(req_fn).unwrap_or(req_fn);
            let whole_gap = match parsed.pure_fns.get(req_fn) {
                Some(pf) => pf.steps.iter().any(|s| matches!(s, Step::Sorry)),
                None => cg.sorry_fns.contains(base),
            };
            if whole_gap {
                let fc = parsed.fn_contracts.get(req_fn).or_else(|| {
                    req_fn.split_once("::").and_then(|(ty, mn)| parsed.methods.get(&(ty.to_string(), mn.to_string())))
                });
                if let Some(fc) = fc {
                    replay::check_contract_requires_sat(req_fn, fc, &parsed, &mut warnings)?;
                }
                gaps.borrow_mut().push(Gap { kind: "fn", item: req_fn.clone(), obligation: "all obligations".into() });
                continue;
            }
            return Err(format!("source-binding FAIL: verified fn `{req_fn}` from source file is missing from trace"));
        }
    }

    let mut bound_fns = Vec::new();
    let mut unbound_fns = Vec::new();
    for (fname, fvcs) in &trace_fns {
        if let Some(pf) = parsed.pure_fns.get(fname) {
            let fn_scc = recursive_sccs.get(fname).unwrap_or(&empty_scc);
            match generate_pure_fn_vcs(pf, &parsed, &prev_thms, fn_scc, &mut warnings, &gaps) {
                Ok((info, exp_vcs)) => {
                    match_vcs_1to1(&exp_vcs, fvcs)?;
                    bound_fns.push(info);
                }
                Err(reason) => {
                    if reason.starts_with("source-binding FAIL:") {
                        return Err(reason);
                    }
                    if !allow_unbound_fn {
                        return Err(format!(
                            "fn `{fname}`: NOT SOURCE-BOUND ({reason}; pass --allow-unbound-fn to allow VCG-trusted imperative fn VCs)"
                        ));
                    }
                    unbound_fns.push((fname.clone(), reason));
                }
            }
        } else {
            // Even if the function body is outside the source-bound subset (under `--allow-unbound-fn`),
            // independently check its parsed `requires` contract for contradiction / satisfiability!
            if let Some(fc) = parsed.fn_contracts.get(fname).or_else(|| {
                fname.split_once("::").and_then(|(ty, mn)| parsed.methods.get(&(ty.to_string(), mn.to_string())))
            }) {
                replay::check_contract_requires_sat(fname, fc, &parsed, &mut warnings)?;
            }
            let reason = parsed.fn_parse_reasons.get(fname).cloned().unwrap_or_else(|| "outside verified-fn subset".into());
            if !allow_unbound_fn {
                return Err(format!(
                    "fn `{fname}`: NOT SOURCE-BOUND ({reason}; pass --allow-unbound-fn to allow VCG-trusted imperative fn VCs)"
                ));
            }
            unbound_fns.push((fname.clone(), reason));
        }
    }

    // The word scan in `callgraph` does not use the proof parser. A `sorry` that the replay did
    // not report (a function outside the source-bound subset, a generic with no instance) is
    // still a gap.
    let mut gaps = gaps.into_inner();
    for f in &cg.sorry_fns {
        let reported = gaps.iter().any(|g| {
            g.kind == "fn" && parsed.generic_instance_origins.get(&g.item).unwrap_or(&g.item) == f
        });
        if !reported {
            gaps.push(Gap { kind: "fn", item: f.clone(), obligation: "a part of its proof".into() });
        }
    }

    let undefined_specs = parsed
        .specs
        .iter()
        .filter(|(_, s)| matches!(&s.kind, SpecKind::General(d) if d.mode == SpecMode::NoBody))
        .map(|(n, _)| n.clone())
        .collect();
    Ok(SourceBindReport {
        undefined_specs,
        theorems: parsed.theorems,
        bound_fns,
        unbound_fns,
        warnings,
        unproven_termination_deps,
        gaps,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The source hash refuses a changed file first, so this examines the comparison alone.
    #[test]
    fn conditions_of_if_values_compare_by_meaning() {
        let is = |v: &str, n: u128| Formula::Cmp(CmpOp::Eq, Term::Var(v.into()), Term::Int(BigInt::from_u128(n)));
        let (p, q) = (|| is("a", 2), || is("c", 1));
        let not = |f: Formula| Formula::Not(Box::new(f));
        let goal = |c: Formula| {
            let n = |v| Box::new(Term::Int(BigInt::from_u128(v)));
            let arg = Term::Ite(Box::new(c), n(1), n(0));
            Formula::Cmp(CmpOp::Eq, Term::Uninterp("f".into(), vec![arg]), Term::Var("r".into()))
        };
        let traced = goal(not(Formula::And(vec![p(), q()])));
        assert!(same_formula(&traced, &goal(Formula::Or(vec![Formula::not_f(p()), Formula::not_f(q())]))));
        for other in [
            not(Formula::Or(vec![p(), q()])),
            Formula::And(vec![p(), q()]),
            Formula::And(vec![Formula::not_f(p()), Formula::not_f(q())]),
            not(Formula::And(vec![p(), is("c", 2)])),
            Formula::not_f(p()),
            Formula::True,
        ] {
            assert!(!same_formula(&traced, &goal(other)));
        }
    }
}
