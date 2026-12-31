//! Fast constant-interval bounds, formula evaluation under reduced systems,
//! explicit linear bounds, and power-of-two factor matching.

use super::lia::{lia_unsat_with_query, proves_lin_eq, proves_lin_le, proves_lin_lt};
use super::lin::{apply_lin_subst, term_to_lin, Atom, LinExpr, SortedVecMap};
use crate::bigint::BigInt;
use crate::logic::Formula;
use std::collections::BTreeMap;

const MAX_MUL_BOUND_BITS: usize = 260;

/// Build a linear-time $O(|subst| + |red\_les|)$ constant-interval map `[lo, hi]` for atoms
/// from unit equalities (`x == c`) and single-atom inequalities (`x >= lo`, `x <= hi`).
pub(crate) fn build_atom_const_bounds(
    subst: &[(Atom, LinExpr)],
    red_les: &[LinExpr],
) -> BTreeMap<Atom, (Option<BigInt>, Option<BigInt>)> {
    let mut bounds: BTreeMap<Atom, (Option<BigInt>, Option<BigInt>)> = BTreeMap::new();
    for (atom, rhs) in subst {
        if let Some(c) = rhs.is_const() {
            bounds.insert(atom.clone(), (Some(c.clone()), Some(c.clone())));
        }
    }
    for l in red_les {
        if l.coeffs.len() == 1 {
            let (atom, coeff) = l.coeffs.iter().next().unwrap();
            if coeff.is_one() {
                // atom + c <= 0  ==>  atom <= -c
                let ub = l.constant.neg_val();
                let entry = bounds.entry(atom.clone()).or_insert((None, None));
                if entry.1.as_ref().is_none_or(|old| &ub < old) {
                    entry.1 = Some(ub);
                }
            } else if coeff.is_neg_one() {
                // -atom + c <= 0  ==>  atom >= c
                let lb = l.constant.clone();
                let entry = bounds.entry(atom.clone()).or_insert((None, None));
                if entry.0.as_ref().is_none_or(|old| &lb > old) {
                    entry.0 = Some(lb);
                }
            }
        }
    }
    bounds
}

/// Evaluate `[lo, hi]` interval of a reduced `LinExpr` under `bounds` in $O(|expr|)$ time (zero FM calls!).
pub(crate) fn eval_lin_interval(
    expr: &LinExpr,
    bounds: &BTreeMap<Atom, (Option<BigInt>, Option<BigInt>)>,
) -> (Option<BigInt>, Option<BigInt>) {
    let mut lo: Option<BigInt> = Some(expr.constant.clone());
    let mut hi: Option<BigInt> = Some(expr.constant.clone());
    for (atom, coeff) in &expr.coeffs {
        let Some((alo, ahi)) = bounds.get(atom) else {
            return (None, None);
        };
        if coeff.is_pos() {
            lo = match (lo, alo) {
                (Some(a), Some(b)) => Some(a.add(&coeff.mul(b))),
                _ => None,
            };
            hi = match (hi, ahi) {
                (Some(a), Some(b)) => Some(a.add(&coeff.mul(b))),
                _ => None,
            };
        } else {
            lo = match (lo, ahi) {
                (Some(a), Some(b)) => Some(a.add(&coeff.mul(b))),
                _ => None,
            };
            hi = match (hi, alo) {
                (Some(a), Some(b)) => Some(a.add(&coeff.mul(b))),
                _ => None,
            };
        }
        if lo.is_none() && hi.is_none() {
            return (None, None);
        }
    }
    (lo, hi)
}

/// Pure linear $O(N)$ path-condition evaluator using ONLY unit substitutions (`op == 3`) and
/// direct atom interval bounds (`op >= 4 && op <= 7`). NEVER invokes Fourier-Motzkin, so it
/// safely simplifies compound `And`/`Or`/`Implies` formulas (like 14-way opcode dispatchers)
/// in nanoseconds before tableau branching!
pub(crate) fn eval_formula_fast_under_bounds(
    subst: &[(Atom, LinExpr)],
    bounds: &BTreeMap<Atom, (Option<BigInt>, Option<BigInt>)>,
    f: &Formula,
) -> Option<bool> {
    match f {
        Formula::True => Some(true),
        Formula::False => Some(false),
        Formula::Not(inner) => eval_formula_fast_under_bounds(subst, bounds, inner).map(|b| !b),
        Formula::And(fs) => {
            let mut all_true = true;
            for sub in fs {
                match eval_formula_fast_under_bounds(subst, bounds, sub) {
                    Some(false) => return Some(false),
                    Some(true) => {}
                    None => all_true = false,
                }
            }
            if all_true { Some(true) } else { None }
        }
        Formula::Or(fs) => {
            let mut all_false = true;
            for sub in fs {
                match eval_formula_fast_under_bounds(subst, bounds, sub) {
                    Some(true) => return Some(true),
                    Some(false) => {}
                    None => all_false = false,
                }
            }
            if all_false { Some(false) } else { None }
        }
        Formula::Implies(a, b) => {
            match eval_formula_fast_under_bounds(subst, bounds, a) {
                Some(false) => return Some(true),
                Some(true) => return eval_formula_fast_under_bounds(subst, bounds, b),
                None => {}
            }
            if eval_formula_fast_under_bounds(subst, bounds, b) == Some(true) {
                return Some(true);
            }
            None
        }
        Formula::Eq(a, b) => {
            let diff = apply_lin_subst(&term_to_lin(a), subst).sub(&apply_lin_subst(&term_to_lin(b), subst));
            if let Some(c) = diff.is_const() {
                return Some(c.is_zero());
            }
            let (lo, hi) = eval_lin_interval(&diff, bounds);
            if lo.as_ref().is_some_and(|v| v.is_pos()) || hi.as_ref().is_some_and(|v| v.is_neg()) {
                return Some(false);
            }
            if lo.as_ref().is_some_and(|v| v.is_zero()) && hi.as_ref().is_some_and(|v| v.is_zero()) {
                return Some(true);
            }
            None
        }
        Formula::Ne(a, b) => {
            eval_formula_fast_under_bounds(subst, bounds, &Formula::Eq(a.clone(), b.clone())).map(|b| !b)
        }
        Formula::Le(a, b) => {
            let diff = apply_lin_subst(&term_to_lin(a), subst).sub(&apply_lin_subst(&term_to_lin(b), subst));
            if let Some(c) = diff.is_const() {
                return Some(!c.is_pos());
            }
            let (lo, hi) = eval_lin_interval(&diff, bounds);
            if hi.as_ref().is_some_and(|v| !v.is_pos()) {
                return Some(true);
            }
            if lo.as_ref().is_some_and(|v| v.is_pos()) {
                return Some(false);
            }
            None
        }
        Formula::Lt(a, b) => {
            let diff = apply_lin_subst(&term_to_lin(a), subst).sub(&apply_lin_subst(&term_to_lin(b), subst));
            if let Some(c) = diff.is_const() {
                return Some(c.is_neg());
            }
            let (lo, hi) = eval_lin_interval(&diff, bounds);
            if hi.as_ref().is_some_and(|v| v.is_neg()) {
                return Some(true);
            }
            if lo.as_ref().is_some_and(|v| !v.is_neg()) {
                return Some(false);
            }
            None
        }
        Formula::Ge(a, b) => eval_formula_fast_under_bounds(subst, bounds, &Formula::Le(b.clone(), a.clone())),
        Formula::Gt(a, b) => eval_formula_fast_under_bounds(subst, bounds, &Formula::Lt(b.clone(), a.clone())),
        _ => None,
    }
}

pub(crate) fn eval_atomic_under_reduced(
    subst: &[(Atom, LinExpr)],
    rem_eqs: &[LinExpr],
    red_les: &[LinExpr],
    f: &Formula,
) -> Option<bool> {
    match f {
        Formula::True => Some(true),
        Formula::False => Some(false),
        Formula::Not(inner) => eval_atomic_under_reduced(subst, rem_eqs, red_les, inner).map(|b| !b),
        Formula::And(_) | Formula::Or(_) | Formula::Implies(_, _) => {
            let bounds = build_atom_const_bounds(subst, red_les);
            eval_formula_fast_under_bounds(subst, &bounds, f)
        }
        Formula::Eq(a, b) => {
            let la = apply_lin_subst(&term_to_lin(a), subst);
            let lb = apply_lin_subst(&term_to_lin(b), subst);
            let diff = la.sub(&lb);
            if let Some(c) = diff.is_const() {
                return Some(c.is_zero());
            }
            let neg_diff = diff.neg();
            if red_les.iter().any(|l| {
                (l.coeffs == diff.coeffs && l.constant > diff.constant)
                    || (l.coeffs == neg_diff.coeffs && l.constant > neg_diff.constant)
            }) {
                return Some(false);
            }
            if proves_lin_eq(rem_eqs, red_les, &la, &lb) {
                return Some(true);
            }
            if lia_unsat_with_query(rem_eqs, red_les, Some(diff), None) {
                return Some(false);
            }
            None
        }
        Formula::Ne(a, b) => {
            eval_atomic_under_reduced(subst, rem_eqs, red_les, &Formula::Eq(a.clone(), b.clone())).map(|b| !b)
        }
        Formula::Le(a, b) => {
            let la = apply_lin_subst(&term_to_lin(a), subst);
            let lb = apply_lin_subst(&term_to_lin(b), subst);
            if proves_lin_le(rem_eqs, red_les, &la, &lb) {
                return Some(true);
            }
            if proves_lin_lt(rem_eqs, red_les, &lb, &la) {
                return Some(false);
            }
            None
        }
        Formula::Lt(a, b) => {
            let la = apply_lin_subst(&term_to_lin(a), subst);
            let lb = apply_lin_subst(&term_to_lin(b), subst);
            if proves_lin_lt(rem_eqs, red_les, &la, &lb) {
                return Some(true);
            }
            if proves_lin_le(rem_eqs, red_les, &lb, &la) {
                return Some(false);
            }
            None
        }
        Formula::Ge(a, b) => eval_atomic_under_reduced(subst, rem_eqs, red_les, &Formula::Le(b.clone(), a.clone())),
        Formula::Gt(a, b) => eval_atomic_under_reduced(subst, rem_eqs, red_les, &Formula::Lt(b.clone(), a.clone())),
        _ => None,
    }
}

pub(crate) fn find_explicit_upper_bound(les: &[LinExpr], expr: &LinExpr) -> Option<BigInt> {
    if let Some(c) = expr.is_const() {
        return Some(c.clone());
    }
    let mut best: Option<BigInt> = None;
    for l in les {
        // `expr - U <= 0` means `l.coeffs == expr.coeffs` and `expr.constant - U == l.constant`
        if l.coeffs == expr.coeffs {
            let u = expr.constant.sub(&l.constant);
            best = Some(match best {
                Some(prev) => prev.min(u),
                None => u,
            });
        }
    }
    best
}

pub(crate) fn mul_interval_corners(la: &BigInt, ua: &BigInt, lb: &BigInt, ub: &BigInt) -> Option<(BigInt, BigInt)> {
    if la > ua || lb > ub {
        return None;
    }
    let c1 = la.mul(lb);
    let c2 = la.mul(ub);
    let c3 = ua.mul(lb);
    let c4 = ua.mul(ub);
    let lo = c1.clone().min(c2.clone()).min(c3.clone()).min(c4.clone());
    let hi = c1.max(c2).max(c3).max(c4);
    if lo.bit_len() > MAX_MUL_BOUND_BITS || hi.bit_len() > MAX_MUL_BOUND_BITS {
        return None;
    }
    Some((lo, hi))
}

/// Find explicit lower and upper bounds `(lo, hi)` for `expr` from `eqs` and `les`,
/// combining direct exact-coeff matches with component-wise single-atom interval sums
/// (e.g. `a <= 1000 && c <= 1000 => a + c <= 2000`, `-1000 <= a <= 1000 => -2000 <= a - c <= 2000`).
pub(crate) fn find_explicit_bounds(
    eqs: &[LinExpr],
    les: &[LinExpr],
    expr: &LinExpr,
) -> (Option<BigInt>, Option<BigInt>) {
    if let Some(c) = expr.is_const() {
        return (Some(c.clone()), Some(c.clone()));
    }
    let mut best_lo: Option<BigInt> = None;
    let mut best_hi: Option<BigInt> = None;
    let neg_coeffs = SortedVecMap::from_sorted_vec(
        expr.coeffs
            .iter()
            .map(|(a, c)| (a.clone(), c.neg_val()))
            .collect(),
    );

    for l in les {
        if l.coeffs == expr.coeffs {
            let u = expr.constant.sub(&l.constant);
            best_hi = Some(best_hi.map_or(u.clone(), |p| p.min(u)));
        } else if l.coeffs == neg_coeffs {
            let lo = l.constant.add(&expr.constant);
            best_lo = Some(best_lo.map_or(lo.clone(), |p| p.max(lo)));
        }
    }
    for e in eqs {
        if e.coeffs == expr.coeffs {
            let v = expr.constant.sub(&e.constant);
            best_lo = Some(best_lo.map_or(v.clone(), |p| p.max(v.clone())));
            best_hi = Some(best_hi.map_or(v.clone(), |p| p.min(v)));
        } else if e.coeffs == neg_coeffs {
            let v = e.constant.add(&expr.constant);
            best_lo = Some(best_lo.map_or(v.clone(), |p| p.max(v.clone())));
            best_hi = Some(best_hi.map_or(v.clone(), |p| p.min(v)));
        }
    }

    // Component-wise interval arithmetic over single-atom bounds
    if expr.coeffs.len() > 1 || best_lo.is_none() || best_hi.is_none() {
        let mut atom_lo: BTreeMap<&Atom, BigInt> = BTreeMap::new();
        let mut atom_hi: BTreeMap<&Atom, BigInt> = BTreeMap::new();
        for l in les {
            if l.coeffs.len() == 1 {
                let (a, c) = l.coeffs.iter().next().unwrap();
                if c.is_pos() {
                    let ub = l.constant.neg_val().div_floor_pos(c);
                    atom_hi.entry(a).and_modify(|p| { if ub < *p { *p = ub.clone(); } }).or_insert(ub);
                } else if c.is_neg() {
                    let ac = c.neg_val();
                    let lb = l.constant.div_ceil_pos(&ac);
                    atom_lo.entry(a).and_modify(|p| { if lb > *p { *p = lb.clone(); } }).or_insert(lb);
                }
            }
        }
        for e in eqs {
            if e.coeffs.len() == 1 {
                let (a, c) = e.coeffs.iter().next().unwrap();
                if let Some(v) = e.constant.neg_val().div_exact(c) {
                    atom_lo.entry(a).and_modify(|p| { if v > *p { *p = v.clone(); } }).or_insert(v.clone());
                    atom_hi.entry(a).and_modify(|p| { if v < *p { *p = v.clone(); } }).or_insert(v);
                }
            }
        }
        let mut comp_lo = Some(expr.constant.clone());
        let mut comp_hi = Some(expr.constant.clone());
        for (a, c) in &expr.coeffs {
            if c.is_pos() {
                comp_lo = comp_lo.and_then(|acc| atom_lo.get(a).map(|v| acc.add(&c.mul(v))));
                comp_hi = comp_hi.and_then(|acc| atom_hi.get(a).map(|v| acc.add(&c.mul(v))));
            } else if c.is_neg() {
                comp_lo = comp_lo.and_then(|acc| atom_hi.get(a).map(|v| acc.add(&c.mul(v))));
                comp_hi = comp_hi.and_then(|acc| atom_lo.get(a).map(|v| acc.add(&c.mul(v))));
            }
        }
        if let Some(lo) = comp_lo {
            best_lo = Some(best_lo.map_or(lo.clone(), |p| p.max(lo)));
        }
        if let Some(hi) = comp_hi {
            best_hi = Some(best_hi.map_or(hi.clone(), |p| p.min(hi)));
        }
    }
    (best_lo, best_hi)
}

pub(crate) fn match_pow2_multiple(expr: &LinExpr) -> Option<(u32, LinExpr)> {
    fn trailing_zeros_big(v: &BigInt) -> u32 {
        let a = v.abs();
        let mut tz = 0u32;
        while tz < 64 && !a.bit_get(tz as usize) {
            tz += 1;
        }
        tz
    }
    if let Some(c) = expr.is_const() {
        if let Some(u) = c.to_u128() {
            if u > 0 && u.is_power_of_two() {
                let k = u.trailing_zeros();
                if (1..=63).contains(&k) {
                    return Some((k, LinExpr::from_const(1)));
                }
            }
        }
        return None;
    }
    let mut min_tz = 63u32;
    if !expr.constant.is_zero() {
        min_tz = min_tz.min(trailing_zeros_big(&expr.constant));
    }
    for c in expr.coeffs.values() {
        min_tz = min_tz.min(trailing_zeros_big(c));
    }
    if !(1..=63).contains(&min_tz) {
        return None;
    }
    let div = BigInt::pow2(min_tz);
    let mut coeffs = Vec::with_capacity(expr.coeffs.len());
    for (a, c) in &expr.coeffs {
        coeffs.push((a.clone(), c.div_exact(&div)?));
    }
    let constant = expr.constant.div_exact(&div)?;
    Some((min_tz, LinExpr { coeffs: SortedVecMap::from_sorted_vec(coeffs), constant }))
}
