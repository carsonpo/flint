use crate::bigint::BigInt;
use crate::logic::{Formula, Term};
use crate::omega::{
    self, Atom, LinExpr, SortedVecMap, collect_atoms_in_lin, lin_to_term, simplify_formula_basic,
    term_to_lin,
};
use std::collections::{BTreeMap, BTreeSet};

const MAX_QF_SELECTS: usize = 64;
const MAX_BODY_SELECTS: usize = 16;
const MAX_SELECT_INST_CANDIDATES: usize = 24;

pub(super) fn prove_requires_unsat(
    domain_axioms: &[Formula],
    requires: &[Formula],
    arr_bounds: &BTreeMap<String, (BigInt, BigInt)>,
) -> Option<String> {
    // 2. Sound UNSAT check: prove `domain_axioms ∧ requires ⊢ False` via `omega`.
    //    To avoid exponential blowups on valid quantified/nonlinear contracts (where a 48-branch
    //    `omega` refutation with `Forall` E-matching + `Implies(lo < hi, ...)` boundary splits
    //    can burn 10-20s per function before returning `Unknown`), we:
    //    (a) Extract the quantifier-free subset `qf_hyps` (preserving `Exists` for Skolemization)
    //        and run a tight `omega` check with ZERO `Forall` E-matching overhead.
    //    (b) For each top-level `Forall { var, lo, hi, body }` with a simple quantifier-free body,
    //        check whether `lo < hi` is ALREADY provable from `qf_hyps` (2-branch budget). Only
    //        when the range is provably non-empty do we instantiate `body[var := lo]` directly
    //        into `qf_hyps` (adding ZERO `Implies` disjunctions!), and re-check with a tight budget.
    let mut qf_hyps: Vec<Formula> = Vec::with_capacity(domain_axioms.len() + requires.len());
    let mut top_foralls: Vec<(String, Term, Term, Formula)> = Vec::new();
    for f in domain_axioms {
        collect_qf_and_foralls(f, &mut qf_hyps, &mut top_foralls);
    }
    for req in requires {
        collect_qf_and_foralls(req, &mut qf_hyps, &mut top_foralls);
    }

    let has_quant_or_nl = !top_foralls.is_empty()
        || requires.iter().any(formula_has_quantifier_or_nl);
    let qf_budget = if has_quant_or_nl { 8 } else { 32 };
    if let Ok(cert) = omega::prove_with_bounds_budget(&qf_hyps, &Formula::False, arr_bounds, qf_budget) {
        return Some(format!("contradiction proved via {}", cert.method));
    }

    // (b) Sound non-empty boundary, Skolem-witness, and quantifier-free `Select`-index
    //     instantiation without adding disjunctive `Implies` wrappers. First Skolemize any
    //     top-level `Exists` into explicit witness terms so `forall k in 0..n: a[k] > 0` +
    //     `exists k in 0..n: a[k] == 0` is caught directly, then collect quantifier-free
    //     `Select` index terms (including linear shifted patterns like `a[base + k]` vs `a[j]`).
    let mut skolem_terms: Vec<Term> = Vec::new();
    let mut sk_idx = 0usize;
    let mut expanded_qf: Vec<Formula> = Vec::with_capacity(qf_hyps.len() + 8);
    for h in &qf_hyps {
        skolemize_top_exists(h, &mut sk_idx, &mut skolem_terms, &mut expanded_qf);
    }

    let mut qf_selects: BTreeSet<(String, LinExpr)> = BTreeSet::new();
    for h in &expanded_qf {
        collect_qf_selects(h, &mut qf_selects, MAX_QF_SELECTS);
    }

    let mut added_inst = false;
    for (var, lo, hi, body) in top_foralls.iter().take(16) {
        if formula_has_quantifier(body) || count_disjunctions(body) > 2 {
            continue;
        }
        let mut body_selects: BTreeSet<(String, LinExpr)> = BTreeSet::new();
        collect_qf_selects(body, &mut body_selects, MAX_BODY_SELECTS);

        // Priority-ordered, deduplicated witness candidates:
        // 1. Skolem witnesses from top-level `Exists`.
        // 2. Exact/shifted linear `Select` index matches on matching arrays (`pat(var) == idx`).
        // 3. Direct `Select` indices from `expanded_qf` (matching arrays first, then others).
        let mut cands: Vec<LinExpr> = Vec::new();
        let mut seen_cands: BTreeSet<LinExpr> = BTreeSet::new();
        let mut push_cand = |c: LinExpr| {
            if cands.len() < MAX_SELECT_INST_CANDIDATES && seen_cands.insert(c.clone()) {
                cands.push(c);
            }
        };
        for sk_t in &skolem_terms {
            push_cand(term_to_lin(sk_t));
        }
        for (arr_b, pat_b) in &body_selects {
            for (arr_q, idx_q) in &qf_selects {
                if arr_b == arr_q {
                    if let Some(solved) = solve_linear_select_index(var, pat_b, idx_q) {
                        push_cand(solved);
                    }
                }
            }
        }
        for (arr_q, idx_q) in &qf_selects {
            if body_selects.iter().any(|(ab, _)| ab == arr_q) {
                push_cand(idx_q.clone());
            }
        }
        for (_, idx_q) in &qf_selects {
            push_cand(idx_q.clone());
        }

        let inst_cap = if count_disjunctions(body) == 0 { 16 } else { 8 };
        let mut instantiated: BTreeSet<LinExpr> = BTreeSet::new();
        for cand_lin in cands {
            if instantiated.len() >= inst_cap {
                break;
            }
            let cand_t = lin_to_term(&cand_lin);
            let in_range = Formula::and(vec![
                Formula::Le(lo.clone(), cand_t.clone()),
                Formula::Lt(cand_t.clone(), hi.clone()),
            ]);
            if omega::prove_with_bounds_budget(&expanded_qf, &in_range, arr_bounds, 2).is_ok() {
                let inst = simplify_formula_basic(&body.subst(var, &cand_t));
                collect_qf_selects(&inst, &mut qf_selects, MAX_QF_SELECTS);
                expanded_qf.push(inst);
                instantiated.insert(cand_lin);
                added_inst = true;
            }
        }
        let nonempty = Formula::Lt(lo.clone(), hi.clone());
        if omega::prove_with_bounds_budget(&expanded_qf, &nonempty, arr_bounds, 2).is_ok() {
            let lo_lin = term_to_lin(lo);
            if instantiated.insert(lo_lin) {
                let inst = simplify_formula_basic(&body.subst(var, lo));
                collect_qf_selects(&inst, &mut qf_selects, MAX_QF_SELECTS);
                expanded_qf.push(inst);
                added_inst = true;
            }
            if count_disjunctions(body) == 0 {
                let ge_two = Formula::Lt(Term::add(lo.clone(), Term::int(1)), hi.clone());
                if omega::prove_with_bounds_budget(&expanded_qf, &ge_two, arr_bounds, 2).is_ok() {
                    let last = Term::sub(hi.clone(), Term::int(1));
                    let last_lin = term_to_lin(&last);
                    if instantiated.insert(last_lin) {
                        let inst = simplify_formula_basic(&body.subst(var, &last));
                        collect_qf_selects(&inst, &mut qf_selects, MAX_QF_SELECTS);
                        expanded_qf.push(inst);
                        added_inst = true;
                    }
                }
            }
        }
    }
    if added_inst {
        if let Ok(cert) = omega::prove_with_bounds_budget(&expanded_qf, &Formula::False, arr_bounds, 8) {
            return Some(format!("contradiction proved via {}", cert.method));
        }
    }
    None
}

fn collect_qf_selects(f: &Formula, out: &mut BTreeSet<(String, LinExpr)>, cap: usize) {
    fn walk_t(t: &Term, out: &mut BTreeSet<(String, LinExpr)>, cap: usize) {
        if out.len() >= cap {
            return;
        }
        match t {
            Term::Int(_) | Term::Var(_) | Term::Len(_) => {}
            Term::Select { arr, idx } => {
                out.insert((arr.clone(), term_to_lin(idx)));
                walk_t(idx, out, cap);
            }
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
                walk_t(a, out, cap);
                walk_t(b, out, cap);
            }
            Term::Ite { cond, then_t, else_t } => {
                walk_f(cond, out, cap);
                walk_t(then_t, out, cap);
                walk_t(else_t, out, cap);
            }
            Term::RangeCount { needle, lo, hi, .. } => {
                walk_t(needle, out, cap);
                walk_t(lo, out, cap);
                walk_t(hi, out, cap);
            }
            Term::RangeProd { lo, hi, .. } => {
                walk_t(lo, out, cap);
                walk_t(hi, out, cap);
            }
            Term::Uninterp { args, .. } => {
                for a in args {
                    walk_t(a, out, cap);
                }
            }
        }
    }
    fn walk_f(f: &Formula, out: &mut BTreeSet<(String, LinExpr)>, cap: usize) {
        if out.len() >= cap {
            return;
        }
        match f {
            Formula::True | Formula::False => {}
            Formula::Eq(a, b)
            | Formula::Ne(a, b)
            | Formula::Lt(a, b)
            | Formula::Le(a, b)
            | Formula::Gt(a, b)
            | Formula::Ge(a, b) => {
                walk_t(a, out, cap);
                walk_t(b, out, cap);
            }
            Formula::Not(x) => walk_f(x, out, cap),
            Formula::And(fs) | Formula::Or(fs) => {
                for x in fs {
                    walk_f(x, out, cap);
                }
            }
            Formula::Implies(a, b) => {
                walk_f(a, out, cap);
                walk_f(b, out, cap);
            }
            Formula::Forall { lo, hi, .. } | Formula::Exists { lo, hi, .. } => {
                walk_t(lo, out, cap);
                walk_t(hi, out, cap);
            }
        }
    }
    walk_f(f, out, cap);
}

/// Solve `pat_lin(var) == idx_lin` for `var` when `pat_lin` is linear in `var` (e.g. `k`,
/// `base + k`, `n - 1 - k`, `2 * k`). Returns `Some(cand)` such that `pat_lin[var := cand] == idx_lin`.
fn solve_linear_select_index(var: &str, pat_lin: &LinExpr, idx_lin: &LinExpr) -> Option<LinExpr> {
    let var_atom = Atom::Var(var.to_string());
    let mut c = pat_lin.coeffs.get(&var_atom)?.clone();
    if c.is_zero() {
        return None;
    }
    let mut offset = pat_lin.clone();
    offset.coeffs.remove(&var_atom);
    let mut offset_atoms = BTreeSet::new();
    collect_atoms_in_lin(&offset, &mut offset_atoms);
    if offset_atoms.contains(&var_atom) {
        return None;
    }
    let mut diff = idx_lin.sub(&offset);
    if c.is_neg() {
        c = c.neg_val();
        diff = diff.neg();
    }
    if c == BigInt::one() {
        return Some(diff);
    }
    let q_const = diff.constant.div_exact(&c)?;
    let mut q_coeffs = Vec::with_capacity(diff.coeffs.len());
    for (a, coeff) in &diff.coeffs {
        q_coeffs.push((a.clone(), coeff.div_exact(&c)?));
    }
    Some(LinExpr { coeffs: SortedVecMap::from_sorted_vec(q_coeffs), constant: q_const })
}

fn skolemize_top_exists(
    f: &Formula,
    sk_idx: &mut usize,
    skolem_terms: &mut Vec<Term>,
    out: &mut Vec<Formula>,
) {
    match f {
        Formula::And(fs) => {
            for sub in fs {
                skolemize_top_exists(sub, sk_idx, skolem_terms, out);
            }
        }
        Formula::Exists { var, lo, hi, body } => {
            *sk_idx += 1;
            let sk = Term::var(format!("__req_sk_{}", *sk_idx));
            out.push(Formula::Le(lo.clone(), sk.clone()));
            out.push(Formula::Lt(sk.clone(), hi.clone()));
            let inst = simplify_formula_basic(&body.subst(var, &sk));
            skolem_terms.push(sk);
            skolemize_top_exists(&inst, sk_idx, skolem_terms, out);
        }
        other => out.push(other.clone()),
    }
}

fn collect_qf_and_foralls(
    f: &Formula,
    qf_out: &mut Vec<Formula>,
    foralls_out: &mut Vec<(String, Term, Term, Formula)>,
) {
    match f {
        Formula::And(fs) => {
            for sub in fs {
                collect_qf_and_foralls(sub, qf_out, foralls_out);
            }
        }
        Formula::Forall { var, lo, hi, body } => {
            foralls_out.push((var.clone(), lo.clone(), hi.clone(), (**body).clone()));
        }
        other => qf_out.push(other.clone()),
    }
}

fn formula_has_quantifier(f: &Formula) -> bool {
    match f {
        Formula::Forall { .. } | Formula::Exists { .. } => true,
        Formula::Not(a) => formula_has_quantifier(a),
        Formula::Implies(a, b) => formula_has_quantifier(a) || formula_has_quantifier(b),
        Formula::And(fs) | Formula::Or(fs) => fs.iter().any(formula_has_quantifier),
        _ => false,
    }
}

fn count_disjunctions(f: &Formula) -> usize {
    match f {
        Formula::Or(fs) => 1 + fs.iter().map(count_disjunctions).sum::<usize>(),
        Formula::Implies(a, b) => 1 + count_disjunctions(a) + count_disjunctions(b),
        Formula::And(fs) => fs.iter().map(count_disjunctions).sum(),
        Formula::Not(a) => count_disjunctions(a),
        _ => 0,
    }
}

fn term_has_nl(t: &Term) -> bool {
    match t {
        Term::Int(_) | Term::Var(_) | Term::Len(_) => false,
        Term::Add(a, b) | Term::Sub(a, b) => term_has_nl(a) || term_has_nl(b),
        Term::Mul(a, b) => {
            (!matches!(a.as_ref(), Term::Int(_)) && !matches!(b.as_ref(), Term::Int(_)))
                || term_has_nl(a)
                || term_has_nl(b)
        }
        Term::Div(a, b) | Term::Mod(a, b) => {
            !matches!(b.as_ref(), Term::Int(v) if v.is_pos()) || term_has_nl(a) || term_has_nl(b)
        }
        Term::BitAnd(_, _)
        | Term::BitOr(_, _)
        | Term::BitXor(_, _)
        | Term::Shl(_, _)
        | Term::Shr(_, _)
        | Term::RangeProd { .. }
        | Term::Uninterp { .. } => true,
        Term::Select { idx, .. } => term_has_nl(idx),
        Term::Ite { cond, then_t, else_t } => {
            formula_has_quantifier_or_nl(cond) || term_has_nl(then_t) || term_has_nl(else_t)
        }
        Term::RangeCount { needle, lo, hi, .. } => {
            term_has_nl(needle) || term_has_nl(lo) || term_has_nl(hi)
        }
    }
}

fn formula_has_quantifier_or_nl(f: &Formula) -> bool {
    match f {
        Formula::True | Formula::False => false,
        Formula::Forall { .. } | Formula::Exists { .. } => true,
        Formula::Eq(a, b)
        | Formula::Ne(a, b)
        | Formula::Lt(a, b)
        | Formula::Le(a, b)
        | Formula::Gt(a, b)
        | Formula::Ge(a, b) => term_has_nl(a) || term_has_nl(b),
        Formula::Not(a) => formula_has_quantifier_or_nl(a),
        Formula::Implies(a, b) => {
            formula_has_quantifier_or_nl(a) || formula_has_quantifier_or_nl(b)
        }
        Formula::And(fs) | Formula::Or(fs) => fs.iter().any(formula_has_quantifier_or_nl),
    }
}

pub(super) fn diagnose_unknown_reason(requires: &[Formula]) -> String {
    let (mut has_forall, mut has_nl, mut has_uninterp) = (false, false, false);
    fn walk_t(t: &Term, has_forall: &mut bool, has_nl: &mut bool, has_uninterp: &mut bool) {
        match t {
            Term::Int(_) | Term::Var(_) | Term::Len(_) => {}
            Term::Add(a, b) | Term::Sub(a, b) => {
                walk_t(a, has_forall, has_nl, has_uninterp);
                walk_t(b, has_forall, has_nl, has_uninterp);
            }
            Term::Mul(a, b) => {
                if !matches!(a.as_ref(), Term::Int(_)) && !matches!(b.as_ref(), Term::Int(_)) {
                    *has_nl = true;
                }
                walk_t(a, has_forall, has_nl, has_uninterp);
                walk_t(b, has_forall, has_nl, has_uninterp);
            }
            Term::Div(a, b) | Term::Mod(a, b) => {
                if !matches!(b.as_ref(), Term::Int(v) if v.is_pos()) {
                    *has_nl = true;
                }
                walk_t(a, has_forall, has_nl, has_uninterp);
                walk_t(b, has_forall, has_nl, has_uninterp);
            }
            Term::BitAnd(a, b)
            | Term::BitOr(a, b)
            | Term::BitXor(a, b)
            | Term::Shl(a, b)
            | Term::Shr(a, b) => {
                *has_nl = true;
                walk_t(a, has_forall, has_nl, has_uninterp);
                walk_t(b, has_forall, has_nl, has_uninterp);
            }
            Term::Select { idx, .. } => walk_t(idx, has_forall, has_nl, has_uninterp),
            Term::Ite { cond, then_t, else_t } => {
                walk_f(cond, has_forall, has_nl, has_uninterp);
                walk_t(then_t, has_forall, has_nl, has_uninterp);
                walk_t(else_t, has_forall, has_nl, has_uninterp);
            }
            Term::RangeCount { needle, lo, hi, .. } => {
                walk_t(needle, has_forall, has_nl, has_uninterp);
                walk_t(lo, has_forall, has_nl, has_uninterp);
                walk_t(hi, has_forall, has_nl, has_uninterp);
            }
            Term::RangeProd { lo, hi, .. } => {
                *has_nl = true;
                walk_t(lo, has_forall, has_nl, has_uninterp);
                walk_t(hi, has_forall, has_nl, has_uninterp);
            }
            Term::Uninterp { args, .. } => {
                *has_uninterp = true;
                for a in args {
                    walk_t(a, has_forall, has_nl, has_uninterp);
                }
            }
        }
    }
    fn walk_f(f: &Formula, has_forall: &mut bool, has_nl: &mut bool, has_uninterp: &mut bool) {
        match f {
            Formula::True | Formula::False => {}
            Formula::Eq(a, b)
            | Formula::Ne(a, b)
            | Formula::Lt(a, b)
            | Formula::Le(a, b)
            | Formula::Gt(a, b)
            | Formula::Ge(a, b) => {
                walk_t(a, has_forall, has_nl, has_uninterp);
                walk_t(b, has_forall, has_nl, has_uninterp);
            }
            Formula::Not(x) => walk_f(x, has_forall, has_nl, has_uninterp),
            Formula::And(fs) | Formula::Or(fs) => {
                for x in fs {
                    walk_f(x, has_forall, has_nl, has_uninterp);
                }
            }
            Formula::Implies(a, b) => {
                walk_f(a, has_forall, has_nl, has_uninterp);
                walk_f(b, has_forall, has_nl, has_uninterp);
            }
            Formula::Forall { lo, hi, body, .. } | Formula::Exists { lo, hi, body, .. } => {
                *has_forall = true;
                walk_t(lo, has_forall, has_nl, has_uninterp);
                walk_t(hi, has_forall, has_nl, has_uninterp);
                walk_f(body, has_forall, has_nl, has_uninterp);
            }
        }
    }
    for r in requires {
        walk_f(r, &mut has_forall, &mut has_nl, &mut has_uninterp);
    }
    let mut features = Vec::new();
    if has_forall {
        features.push("universal quantifier (`forall`)");
    }
    if has_nl {
        features.push("nonlinear arithmetic");
    }
    if has_uninterp {
        features.push("uninterpreted function calls");
    }
    if features.is_empty() {
        "solver could not confirm a satisfying assignment (check for subtle contradictions)".to_string()
    } else {
        format!(
            "preconditions contain {} and no concrete satisfying model was confirmed",
            features.join(" / ")
        )
    }
}

