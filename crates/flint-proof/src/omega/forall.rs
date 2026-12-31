//! Universal quantifier (`forall`) E-matching seed collection, candidate generation,
//! and syntactic instantiation filtering.

use super::lin::{simplify_formula_basic, term_to_lin, Atom, LinExpr};
use crate::bigint::BigInt;
use crate::logic::{Formula, Term};
use std::collections::{BTreeMap, BTreeSet};

fn collect_forall_select_offsets(f: &Formula, var: &str, out: &mut BTreeMap<String, BTreeSet<BigInt>>) {
    fn walk_t(t: &Term, var: &str, out: &mut BTreeMap<String, BTreeSet<BigInt>>) {
        match t {
            Term::Select { arr, idx } => {
                let idx_l = term_to_lin(idx);
                let var_a = Atom::Var(var.to_string());
                if idx_l.coeffs.len() == 1 && idx_l.coeffs.get(&var_a).is_some_and(BigInt::is_one) {
                    out.entry(arr.clone()).or_default().insert(idx_l.constant);
                }
                walk_t(idx, var, out);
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
                walk_t(a, var, out);
                walk_t(b, var, out);
            }
            Term::Ite { cond, then_t, else_t } => {
                collect_forall_select_offsets(cond, var, out);
                walk_t(then_t, var, out);
                walk_t(else_t, var, out);
            }
            Term::RangeCount { needle, lo, hi, .. } => {
                walk_t(needle, var, out);
                walk_t(lo, var, out);
                walk_t(hi, var, out);
            }
            Term::Uninterp { args, .. } => {
                for a in args {
                    walk_t(a, var, out);
                }
            }
            _ => {}
        }
    }
    match f {
        Formula::True | Formula::False => {}
        Formula::Eq(a, b)
        | Formula::Ne(a, b)
        | Formula::Lt(a, b)
        | Formula::Le(a, b)
        | Formula::Gt(a, b)
        | Formula::Ge(a, b) => {
            walk_t(a, var, out);
            walk_t(b, var, out);
        }
        Formula::Not(inner) => collect_forall_select_offsets(inner, var, out),
        Formula::And(fs) | Formula::Or(fs) => {
            for s in fs {
                collect_forall_select_offsets(s, var, out);
            }
        }
        Formula::Implies(a, b) => {
            collect_forall_select_offsets(a, var, out);
            collect_forall_select_offsets(b, var, out);
        }
        Formula::Forall { var: bv, lo, hi, body } | Formula::Exists { var: bv, lo, hi, body } => {
            walk_t(lo, var, out);
            walk_t(hi, var, out);
            if bv != var {
                collect_forall_select_offsets(body, var, out);
            }
        }
    }
}

/// Collect `(arr, idx_lin)` from non-`Forall` subformulas (and existential `Not(Forall)` bodies).
pub(crate) fn collect_seed_selects(f: &Formula, out: &mut Vec<(String, LinExpr)>) {
    fn walk_t(t: &Term, out: &mut Vec<(String, LinExpr)>) {
        match t {
            Term::Select { arr, idx } => {
                out.push((arr.clone(), term_to_lin(idx)));
                walk_t(idx, out);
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
                walk_t(a, out);
                walk_t(b, out);
            }
            Term::Ite { cond, then_t, else_t } => {
                collect_seed_selects(cond, out);
                walk_t(then_t, out);
                walk_t(else_t, out);
            }
            Term::RangeCount { needle, lo, hi, .. } => {
                walk_t(needle, out);
                walk_t(lo, out);
                walk_t(hi, out);
            }
            Term::RangeProd { lo, hi, .. } => {
                walk_t(lo, out);
                walk_t(hi, out);
            }
            Term::Uninterp { args, .. } => {
                for a in args {
                    walk_t(a, out);
                }
            }
            _ => {}
        }
    }
    match f {
        Formula::True | Formula::False | Formula::Forall { .. } => {}
        Formula::Exists { lo, hi, .. } => {
            walk_t(lo, out);
            walk_t(hi, out);
        }
        Formula::Eq(a, b)
        | Formula::Ne(a, b)
        | Formula::Lt(a, b)
        | Formula::Le(a, b)
        | Formula::Gt(a, b)
        | Formula::Ge(a, b) => {
            walk_t(a, out);
            walk_t(b, out);
        }
        Formula::Not(inner) => {
            if !matches!(inner.as_ref(), Formula::Forall { .. }) {
                collect_seed_selects(inner, out);
            }
        }
        Formula::And(fs) | Formula::Or(fs) => {
            for s in fs {
                collect_seed_selects(s, out);
            }
        }
        Formula::Implies(a, b) => {
            collect_seed_selects(a, out);
            collect_seed_selects(b, out);
        }
    }
}

pub(crate) fn is_pure_skolem_lin(e: &LinExpr) -> bool {
    e.constant.is_zero()
        && e.coeffs.len() == 1
        && e.coeffs
            .iter()
            .all(|(a, c)| c.is_one() && matches!(a, Atom::Var(v) if v.contains("__sk_")))
}

pub(crate) fn is_atomic_conjunction(f: &Formula) -> bool {
    match f {
        Formula::True
        | Formula::False
        | Formula::Eq(_, _)
        | Formula::Ne(_, _)
        | Formula::Lt(_, _)
        | Formula::Le(_, _)
        | Formula::Gt(_, _)
        | Formula::Ge(_, _) => true,
        Formula::And(cs) => cs.iter().all(is_atomic_conjunction),
        _ => false,
    }
}

pub(crate) fn is_inst_directly_refuting(inst_f: &Formula, atoms: &[Formula]) -> bool {
    match inst_f {
        Formula::Implies(_, b) => is_inst_directly_refuting(b, atoms),
        Formula::And(cs) => cs.iter().any(|c| is_inst_directly_refuting(c, atoms)),
        other => formula_syntactically_contradicts_atoms(other, atoms),
    }
}

pub(crate) fn is_inst_trivially_satisfied(inst_f: &Formula, atoms: &[Formula]) -> bool {
    match inst_f {
        Formula::True => true,
        Formula::Implies(a, b) => {
            formula_syntactically_contradicts_atoms(a, atoms) || atoms.contains(b.as_ref())
        }
        Formula::Or(ds) => ds.iter().any(|d| formula_syntactically_implied_by_atoms(d, atoms)),
        other => atoms.contains(other),
    }
}

fn formula_syntactically_implied_by_atoms(f: &Formula, atoms: &[Formula]) -> bool {
    match f {
        Formula::True => true,
        Formula::Not(inner) => formula_syntactically_contradicts_atoms(inner, atoms),
        Formula::Or(ds) => ds.iter().any(|d| formula_syntactically_implied_by_atoms(d, atoms)),
        Formula::And(cs) => cs.iter().all(|c| formula_syntactically_implied_by_atoms(c, atoms)),
        Formula::Implies(a, b) => {
            formula_syntactically_contradicts_atoms(a, atoms)
                || formula_syntactically_implied_by_atoms(b, atoms)
        }
        other => {
            if atoms.contains(other) {
                return true;
            }
            let neg = simplify_formula_basic(&Formula::not(other.clone()));
            formula_syntactically_contradicts_atoms(&neg, atoms)
        }
    }
}

fn formula_syntactically_contradicts_atoms(f: &Formula, atoms: &[Formula]) -> bool {
    match f {
        Formula::False => true,
        Formula::True => false,
        Formula::And(cs) => cs.iter().any(|c| formula_syntactically_contradicts_atoms(c, atoms)),
        Formula::Or(ds) => {
            !ds.is_empty() && ds.iter().all(|d| formula_syntactically_contradicts_atoms(d, atoms))
        }
        Formula::Not(inner) => atoms.contains(inner.as_ref()),
        Formula::Eq(a, b) => {
            atoms.iter().any(|at| match at {
                Formula::Ne(x, y) => (x == a && y == b) || (x == b && y == a),
                Formula::Eq(x, Term::Int(v2)) if x == a => {
                    matches!(b, Term::Int(v1) if v1 != v2)
                }
                Formula::Eq(Term::Int(v2), x) if x == a => {
                    matches!(b, Term::Int(v1) if v1 != v2)
                }
                Formula::Lt(x, Term::Int(v2)) if x == a => {
                    matches!(b, Term::Int(v1) if v1 >= v2)
                }
                Formula::Le(x, Term::Int(v2)) if x == a => {
                    matches!(b, Term::Int(v1) if v1 > v2)
                }
                Formula::Gt(x, Term::Int(v2)) if x == a => {
                    matches!(b, Term::Int(v1) if v1 <= v2)
                }
                Formula::Ge(x, Term::Int(v2)) if x == a => {
                    matches!(b, Term::Int(v1) if v1 < v2)
                }
                _ => false,
            })
        }
        Formula::Ne(a, b) => atoms.iter().any(|at| match at {
            Formula::Eq(x, y) => (x == a && y == b) || (x == b && y == a),
            _ => false,
        }),
        Formula::Le(a, b) => atoms.iter().any(|at| match at {
            Formula::Gt(x, y) if x == a && y == b => true,
            Formula::Lt(x, y) if x == b && y == a => true,
            Formula::Eq(x, Term::Int(v2)) | Formula::Ge(x, Term::Int(v2)) if x == a => {
                matches!(b, Term::Int(v1) if v2 > v1)
            }
            Formula::Gt(x, Term::Int(v2)) if x == a => matches!(b, Term::Int(v1) if v2 >= v1),
            _ => false,
        }),
        Formula::Lt(a, b) => atoms.iter().any(|at| match at {
            Formula::Ge(x, y) if x == a && y == b => true,
            Formula::Le(x, y) if x == b && y == a => true,
            Formula::Eq(x, Term::Int(v2))
            | Formula::Ge(x, Term::Int(v2))
            | Formula::Gt(x, Term::Int(v2))
                if x == a =>
            {
                matches!(b, Term::Int(v1) if v2 >= v1)
            }
            _ => false,
        }),
        Formula::Ge(a, b) => atoms.iter().any(|at| match at {
            Formula::Lt(x, y) if x == a && y == b => true,
            Formula::Gt(x, y) if x == b && y == a => true,
            Formula::Eq(x, Term::Int(v2)) | Formula::Le(x, Term::Int(v2)) if x == a => {
                matches!(b, Term::Int(v1) if v2 < v1)
            }
            Formula::Lt(x, Term::Int(v2)) if x == a => matches!(b, Term::Int(v1) if v2 <= v1),
            _ => false,
        }),
        Formula::Gt(a, b) => atoms.iter().any(|at| match at {
            Formula::Le(x, y) if x == a && y == b => true,
            Formula::Ge(x, y) if x == b && y == a => true,
            Formula::Eq(x, Term::Int(v2))
            | Formula::Le(x, Term::Int(v2))
            | Formula::Lt(x, Term::Int(v2))
                if x == a =>
            {
                matches!(b, Term::Int(v1) if v2 <= v1)
            }
            _ => false,
        }),
        _ => false,
    }
}

pub(crate) fn collect_forall_candidates(
    all_atoms: &BTreeSet<Atom>,
    seed_selects: &[(String, LinExpr)],
    foralls: &[Formula],
) -> Vec<LinExpr> {
    let mut offsets: BTreeMap<String, BTreeSet<BigInt>> = BTreeMap::new();
    for fa in foralls {
        if let Formula::Forall { var, body, .. } = fa {
            collect_forall_select_offsets(body, var, &mut offsets);
        }
    }
    let has_select_triggers = !offsets.is_empty();
    let mut cands: BTreeSet<LinExpr> = BTreeSet::new();
    for at in all_atoms {
        if let Atom::Var(v) = at {
            if v.contains("__sk_") || !has_select_triggers {
                let vl = LinExpr::from_atom(Atom::Var(v.clone()));
                cands.insert(vl.clone());
                if v.contains("__sk_") {
                    cands.insert(vl.sub(&LinExpr::from_const(1)));
                }
            }
        }
    }
    for (arr, idx_lin) in seed_selects {
        if has_select_triggers {
            if let Some(offs) = offsets.get(arr) {
                for c in offs {
                    cands.insert(idx_lin.sub(&LinExpr::from_big(c.clone())));
                }
            }
        } else {
            cands.insert(idx_lin.clone());
        }
    }
    let mut out: Vec<LinExpr> = cands.into_iter().collect();
    out.sort_by_key(|c| {
        let is_sk = c
            .coeffs
            .keys()
            .any(|a| matches!(a, Atom::Var(v) if v.contains("__sk_")));
        if is_sk { 0u8 } else { 1u8 }
    });
    out
}

pub(crate) fn collect_primary_forall_candidates(
    all_atoms: &BTreeSet<Atom>,
    seed_selects: &[(String, LinExpr)],
    foralls: &[Formula],
) -> Vec<LinExpr> {
    let mut offsets: BTreeMap<String, BTreeSet<BigInt>> = BTreeMap::new();
    for fa in foralls {
        if let Formula::Forall { var, body, .. } = fa {
            collect_forall_select_offsets(body, var, &mut offsets);
        }
    }
    let mut out = Vec::new();
    let mut seen: BTreeSet<LinExpr> = BTreeSet::new();
    // Priority 1: Skolem variables (`*__sk_*`) — primary witnesses for range extension & splitting!
    for at in all_atoms {
        if let Atom::Var(v) = at {
            if v.contains("__sk_") {
                let vl = LinExpr::from_atom(at.clone());
                if seen.insert(vl.clone()) {
                    out.push(vl);
                }
            }
        }
    }
    // Priority 2: E-matched seed `Select` indices (NEVER derived selects -> zero matching loops!)
    for (arr, idx_lin) in seed_selects {
        if let Some(offs) = offsets.get(arr) {
            for c in offs {
                let cand = idx_lin.sub(&LinExpr::from_big(c.clone()));
                if seen.insert(cand.clone()) {
                    out.push(cand);
                }
            }
        }
    }
    out
}
