//! Domain axioms, nonlinear multiplication/division/modulo saturation,
//! and inductive `RangeProd` / `RangeCount` unfolding.

use super::bounds::{find_explicit_bounds, mul_interval_corners};
use super::lia::{
    eval_ite_cond_in_lia, lia_unsat, proves_lin_const, proves_lin_eq, proves_lin_le, proves_lin_lt,
};
use super::lin::{
    atom_to_term, canonicalize_atom_cond, collect_atoms_in_lin, lin_to_term, mul_lin_expr,
    term_to_lin, Atom, LinExpr,
};
use super::poly::{atom_to_poly, find_exact_quotient, poly_to_canon_term, term_to_poly};
use super::ProveState;
use crate::bigint::BigInt;
use crate::logic::{Formula, Term};
use std::collections::{BTreeMap, BTreeSet};

const MAX_UNFOLD_K: i128 = 32;

/// Saturate `eqs`/`les` with domain axioms, polynomial/exact-division identities,
/// `MulVar` monotonicity/bounds, and inductive `RangeProd`/`RangeCount` unfolding.
///
/// Returns `true` if a fast-path `lia_unsat` check already closed the branch.
pub(super) fn saturate_domain_axioms(
    all_atoms: &mut BTreeSet<Atom>,
    eqs: &mut Vec<LinExpr>,
    les: &mut Vec<LinExpr>,
    state: &mut ProveState<'_>,
) -> bool {
    for at in all_atoms.iter() {
        match at {
            Atom::Len(_) => {
                les.push(LinExpr::from_atom(at.clone()).scale(-1));
            }
            Atom::Select { arr, .. } => {
                if let Some((lo_b, hi_b)) = state.arr_bounds.get(arr) {
                    les.push(LinExpr::from_big(lo_b.clone()).sub(&LinExpr::from_atom(at.clone())));
                    les.push(LinExpr::from_atom(at.clone()).sub(&LinExpr::from_big(hi_b.clone())));
                }
            }
            Atom::RangeCount { lo_lin, hi_lin, .. } => {
                les.push(LinExpr::from_atom(at.clone()).scale(-1));
                if proves_lin_le(eqs, les, lo_lin, hi_lin) {
                    les.push(LinExpr::from_atom(at.clone()).sub(&hi_lin.sub(lo_lin)));
                }
            }
            Atom::RangeProd { arr, lo_lin, hi_lin } => {
                if let Some((lo_b, _)) = state.arr_bounds.get(arr) {
                    if !lo_b.is_neg() {
                        les.push(LinExpr::from_atom(at.clone()).scale(-1));
                    }
                }
                if proves_lin_le(eqs, les, hi_lin, lo_lin) {
                    eqs.push(LinExpr::from_atom(at.clone()).sub(&LinExpr::from_const(1)));
                }
            }
            Atom::Ite { cond, then_lin, else_lin } => {
                // Sound interval axiom for constant branches: `min(a, b) <= ite(c, a, b) <= max(a, b)`
                if let (Some(a), Some(b)) = (then_lin.is_const(), else_lin.is_const()) {
                    let lo = a.min(b).clone();
                    let hi = a.max(b).clone();
                    les.push(LinExpr::from_big(lo).sub(&LinExpr::from_atom(at.clone())));
                    les.push(LinExpr::from_atom(at.clone()).sub(&LinExpr::from_big(hi)));
                }
                // Zero-branch simplification when `cond` is a decidable scalar/range predicate
                // (e.g. McCarthy `j == i`, or `RangeCount` write range `lo <= idx && idx < hi`)
                if let Some(truth) = eval_ite_cond_in_lia(cond, eqs, les) {
                    if truth {
                        eqs.push(LinExpr::from_atom(at.clone()).sub(then_lin));
                    } else {
                        eqs.push(LinExpr::from_atom(at.clone()).sub(else_lin));
                    }
                }
            }
            Atom::DivConst { num_lin, denom } => {
                let q = LinExpr::from_atom(at.clone());
                let r = LinExpr::from_atom(Atom::ModConst {
                    num_lin: num_lin.clone(),
                    denom: denom.clone(),
                });
                if proves_lin_le(eqs, les, &LinExpr::zero(), num_lin) {
                    eqs.push(num_lin.sub(&q.scale_big(denom)).sub(&r));
                    les.push(r.scale(-1));
                    les.push(r.sub(&LinExpr::from_big(denom.sub(&BigInt::one()))));
                }
                if let Some(k) = proves_lin_const(eqs, les, num_lin) {
                    if !k.is_neg() && denom.is_pos() {
                        let (qv, rv) = k.div_rem_pos(denom);
                        eqs.push(q.sub(&LinExpr::from_big(qv)));
                        eqs.push(r.sub(&LinExpr::from_big(rv)));
                    }
                }
            }
            Atom::ModConst { num_lin, denom } => {
                let r = LinExpr::from_atom(at.clone());
                let q = LinExpr::from_atom(Atom::DivConst {
                    num_lin: num_lin.clone(),
                    denom: denom.clone(),
                });
                if proves_lin_le(eqs, les, &LinExpr::zero(), num_lin) {
                    eqs.push(num_lin.sub(&q.scale_big(denom)).sub(&r));
                    les.push(r.scale(-1));
                    les.push(r.sub(&LinExpr::from_big(denom.sub(&BigInt::one()))));
                }
                // Sound periodicity shortcut for `(base + k * denom) % denom` (non-negative only):
                // If `num_lin.constant >= denom` and `base = num_lin - k*denom` satisfies `0 <= base < denom`,
                // then `num_lin >= 0` and `(base + k*denom) % denom == base` and `(base + k*denom) / denom == k`!
                if &num_lin.constant >= denom && denom.is_pos() {
                    let k = num_lin.constant.div_floor_pos(denom);
                    let base = num_lin.sub(&LinExpr::from_big(k.mul(denom)));
                    if !k.is_neg()
                        && proves_lin_le(eqs, les, &LinExpr::zero(), &base)
                        && proves_lin_lt(eqs, les, &base, &LinExpr::from_big(denom.clone()))
                    {
                        eqs.push(r.sub(&base));
                        eqs.push(q.sub(&LinExpr::from_big(k)));
                    }
                } else if proves_lin_le(eqs, les, &LinExpr::zero(), num_lin)
                    && proves_lin_lt(eqs, les, num_lin, &LinExpr::from_big(denom.clone()))
                {
                    eqs.push(r.sub(num_lin));
                    eqs.push(q);
                }
            }
            Atom::DivVar { num_lin, denom_lin } => {
                let q = LinExpr::from_atom(at.clone());
                if proves_lin_le(eqs, les, &LinExpr::from_const(1), denom_lin)
                    && proves_lin_le(eqs, les, &LinExpr::zero(), num_lin)
                {
                    // Sound Euclidean division axioms for `num >= 0, denom >= 1`:
                    // `0 <= num / denom <= num`, `num == (num / denom) * denom + (num % denom)`,
                    // `0 <= num % denom <= denom - 1`.
                    les.push(q.scale(-1));
                    les.push(q.sub(num_lin));
                    let r = LinExpr::from_atom(Atom::ModVar {
                        num_lin: num_lin.clone(),
                        denom_lin: denom_lin.clone(),
                    });
                    let qd = mul_lin_expr(&q, denom_lin);
                    eqs.push(num_lin.sub(&qd).sub(&r));
                    les.push(r.scale(-1));
                    les.push(r.sub(denom_lin).add(&LinExpr::from_const(1)));
                }
                if let Some(k) = proves_lin_const(eqs, les, denom_lin) {
                    if k.is_pos() && proves_lin_le(eqs, les, &LinExpr::zero(), num_lin) {
                        let dc = Atom::DivConst { num_lin: num_lin.clone(), denom: k.clone() };
                        let r = LinExpr::from_atom(Atom::ModConst {
                            num_lin: num_lin.clone(),
                            denom: k.clone(),
                        });
                        eqs.push(q.sub(&LinExpr::from_atom(dc)));
                        eqs.push(num_lin.sub(&q.scale_big(&k)).sub(&r));
                        les.push(r.scale(-1));
                        les.push(r.sub(&LinExpr::from_big(k.sub(&BigInt::one()))));
                    }
                }
            }
            Atom::ModVar { num_lin, denom_lin } => {
                let r = LinExpr::from_atom(at.clone());
                let d_pos = proves_lin_le(eqs, les, &LinExpr::from_const(1), denom_lin);
                if d_pos {
                    // Alignment round-up (fast O(1) structural check):
                    // `(a + d - (a % d)) % d == 0` whenever `a >= 0 && d >= 1`
                    // (note: runs before `n_nonneg` since `a % d < d` may not yet be in `les`!).
                    for (atom_k, coeff) in &num_lin.coeffs {
                        if coeff.is_neg_one() {
                            if let Atom::ModVar { num_lin: a_lin, denom_lin: d2_lin } = atom_k {
                                if d2_lin == denom_lin {
                                    let ra = LinExpr::from_atom(atom_k.clone());
                                    let aligned = a_lin.add(denom_lin).sub(&ra);
                                    if num_lin == &aligned
                                        && proves_lin_le(eqs, les, &LinExpr::zero(), a_lin)
                                    {
                                        eqs.push(r.clone());
                                    }
                                }
                            }
                        }
                    }
                }
                let n_nonneg = proves_lin_le(eqs, les, &LinExpr::zero(), num_lin);
                if d_pos && n_nonneg {
                    // Sound Euclidean remainder & division axioms for `num >= 0, denom >= 1`:
                    // `0 <= num % denom <= denom - 1`, `num % denom <= num`,
                    // and `num == (num / denom) * denom + (num % denom)`.
                    les.push(r.scale(-1));
                    les.push(r.sub(denom_lin).add(&LinExpr::from_const(1)));
                    les.push(r.sub(num_lin));
                    let q = LinExpr::from_atom(Atom::DivVar {
                        num_lin: num_lin.clone(),
                        denom_lin: denom_lin.clone(),
                    });
                    let qd = mul_lin_expr(&q, denom_lin);
                    eqs.push(num_lin.sub(&qd).sub(&r));
                    // Exact multiple (fast structural check): `(k * d) % d == 0` when `k >= 0 && d >= 1`.
                    if num_lin.constant.is_zero() && num_lin.coeffs.len() == 1 {
                        if let Some((Atom::MulVar { lhs_lin, rhs_lin }, c1)) = num_lin.coeffs.iter().next() {
                            if c1.is_one() {
                                let is_mult = (rhs_lin == denom_lin
                                    && proves_lin_le(eqs, les, &LinExpr::zero(), lhs_lin))
                                    || (lhs_lin == denom_lin
                                        && proves_lin_le(eqs, les, &LinExpr::zero(), rhs_lin));
                                if is_mult {
                                    eqs.push(r.clone());
                                }
                            }
                        }
                    }
                }
                if let Some(k) = denom_lin.is_const().filter(|k| k.is_pos()).cloned() {
                    if proves_lin_le(eqs, les, &LinExpr::zero(), num_lin) {
                        let mc = Atom::ModConst { num_lin: num_lin.clone(), denom: k.clone() };
                        let q = LinExpr::from_atom(Atom::DivConst {
                            num_lin: num_lin.clone(),
                            denom: k.clone(),
                        });
                        eqs.push(r.sub(&LinExpr::from_atom(mc)));
                        eqs.push(num_lin.sub(&q.scale_big(&k)).sub(&r));
                        les.push(r.scale(-1));
                        les.push(r.sub(&LinExpr::from_big(k.sub(&BigInt::one()))));
                    }
                }
            }
            Atom::Uninterp { name, .. } if name.starts_with("__load_u64_le_") => {
                let u = LinExpr::from_atom(at.clone());
                les.push(u.scale(-1));
                les.push(u.sub(&LinExpr::from_const(u64::MAX as i128)));
            }
            Atom::MulVar { lhs_lin, rhs_lin } => {
                let m = LinExpr::from_atom(at.clone());
                // Unconditional ring identity: `(a0 + c) * b == a0 * b + c * b`
                if !lhs_lin.constant.is_zero() && !lhs_lin.coeffs.is_empty() {
                    let a0 = LinExpr { coeffs: lhs_lin.coeffs.clone(), constant: BigInt::zero() };
                    eqs.push(m.sub(&mul_lin_expr(&a0, rhs_lin)).sub(&rhs_lin.scale_big(&lhs_lin.constant)));
                }
                if !rhs_lin.constant.is_zero() && !rhs_lin.coeffs.is_empty() {
                    let b0 = LinExpr { coeffs: rhs_lin.coeffs.clone(), constant: BigInt::zero() };
                    eqs.push(m.sub(&mul_lin_expr(lhs_lin, &b0)).sub(&lhs_lin.scale_big(&rhs_lin.constant)));
                }
                // Checked commutative-ring polynomial canonicalization (`PolyEq`):
                // equates composite products like `(a + c) * b`, `a * (b * c)`, `(a + b) * (c + d)`
                // to their unique canonical polynomial form.
                if let Some(p) = atom_to_poly(at) {
                    if let Some(canon_t) = poly_to_canon_term(&p) {
                        let canon_l = term_to_lin(&canon_t);
                        if canon_l != m {
                            eqs.push(m.sub(&canon_l));
                        }
                    }
                }
                let a_nonneg = proves_lin_le(eqs, les, &LinExpr::zero(), lhs_lin);
                let b_nonneg = proves_lin_le(eqs, les, &LinExpr::zero(), rhs_lin);
                if a_nonneg && b_nonneg {
                    les.push(m.scale(-1));
                }
                if let Some(ka) = proves_lin_const(eqs, les, lhs_lin) {
                    eqs.push(m.sub(&rhs_lin.scale_big(&ka)));
                } else if let Some(kb) = proves_lin_const(eqs, les, rhs_lin) {
                    eqs.push(m.sub(&lhs_lin.scale_big(&kb)));
                } else if a_nonneg && b_nonneg {
                    // Sound division-multiplication overflow guard:
                    // If `b >= 1`, `limit >= 0`, `a <= limit / b`, then `a * b <= limit`!
                    for div_at in all_atoms.iter() {
                        match div_at {
                            Atom::DivVar { num_lin, denom_lin } => {
                                let q = LinExpr::from_atom(div_at.clone());
                                if (rhs_lin == denom_lin || lhs_lin == denom_lin)
                                    && proves_lin_le(eqs, les, &LinExpr::from_const(1), denom_lin)
                                    && proves_lin_le(eqs, les, &LinExpr::zero(), num_lin)
                                {
                                    if rhs_lin == denom_lin {
                                        if proves_lin_le(eqs, les, lhs_lin, &q) {
                                            les.push(m.sub(num_lin));
                                        }
                                        if proves_lin_le(eqs, les, &m, num_lin) {
                                            les.push(lhs_lin.sub(&q));
                                        }
                                    }
                                    if lhs_lin == denom_lin {
                                        if proves_lin_le(eqs, les, rhs_lin, &q) {
                                            les.push(m.sub(num_lin));
                                        }
                                        if proves_lin_le(eqs, les, &m, num_lin) {
                                            les.push(rhs_lin.sub(&q));
                                        }
                                    }
                                }
                            }
                            Atom::DivConst { num_lin, denom } => {
                                let q = LinExpr::from_atom(div_at.clone());
                                let dlin = LinExpr::from_big(denom.clone());
                                if (rhs_lin == &dlin || lhs_lin == &dlin)
                                    && proves_lin_le(eqs, les, &LinExpr::zero(), num_lin)
                                {
                                    if rhs_lin == &dlin {
                                        if proves_lin_le(eqs, les, lhs_lin, &q) {
                                            les.push(m.sub(num_lin));
                                        }
                                        if proves_lin_le(eqs, les, &m, num_lin) {
                                            les.push(lhs_lin.sub(&q));
                                        }
                                    }
                                    if lhs_lin == &dlin {
                                        if proves_lin_le(eqs, les, rhs_lin, &q) {
                                            les.push(m.sub(num_lin));
                                        }
                                        if proves_lin_le(eqs, les, &m, num_lin) {
                                            les.push(rhs_lin.sub(&q));
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                // Checked signed/unsigned interval multiplication bounds (`MulBounds`):
                // `la <= lhs <= ua && lb <= rhs <= ub => min(corners) <= lhs * rhs <= max(corners)`.
                if let ((Some(la), Some(ua)), (Some(lb), Some(ub))) = (
                    find_explicit_bounds(eqs, les, lhs_lin),
                    find_explicit_bounds(eqs, les, rhs_lin),
                ) {
                    if let Some((lo_p, hi_p)) = mul_interval_corners(&la, &ua, &lb, &ub) {
                        les.push(LinExpr::from_big(lo_p).sub(&m));
                        les.push(m.sub(&LinExpr::from_big(hi_p)));
                    }
                }
            }
            _ => {}
        }
    }
    // Checked exact-multiple division/modulo pass (`DivModExact`):
    // runs AFTER `PolyEq` & `MulVar` so `(a * b) % b == 0`, `(a * b) / b == a`,
    // `((a + c) * b) % b == 0`, `((a * b) * c) % b == 0` work for ALL integers (including negative `a`)
    // whenever `denom >= 1`!
    for at in all_atoms.iter() {
        let pair: Option<(&LinExpr, LinExpr)> = match at {
            Atom::ModVar { num_lin, denom_lin } | Atom::DivVar { num_lin, denom_lin } => {
                Some((num_lin, denom_lin.clone()))
            }
            Atom::ModConst { num_lin, denom } | Atom::DivConst { num_lin, denom } if denom.is_pos() => {
                Some((num_lin, LinExpr::from_big(denom.clone())))
            }
            _ => None,
        };
        if let Some((num_lin, denom_lin)) = pair {
            if proves_lin_le(eqs, les, &LinExpr::from_const(1), &denom_lin) {
                if let Some(q_term) = find_exact_quotient(num_lin, &denom_lin) {
                    let num_t = lin_to_term(num_lin);
                    let denom_t = lin_to_term(&denom_lin);
                    let q_lin = term_to_lin(&q_term);
                    let qd_t = Term::mul(q_term.clone(), denom_t.clone());
                    let qd_l = mul_lin_expr(&q_lin, &denom_lin);
                    let eq_ok = proves_lin_eq(eqs, les, num_lin, &qd_l)
                        || match (term_to_poly(&num_t), term_to_poly(&qd_t)) {
                            (Some(p1), Some(p2)) if p1 == p2 => {
                                eqs.push(num_lin.sub(&qd_l));
                                true
                            }
                            _ => false,
                        };
                    if eq_ok {
                        let div_l = term_to_lin(&Term::div(num_t.clone(), denom_t.clone()));
                        let mod_l = term_to_lin(&Term::rem(num_t, denom_t));
                        eqs.push(div_l.sub(&q_lin));
                        eqs.push(mod_l);
                    }
                }
            }
        }
    }
    // Derive inductive `RangeProd` 1-step unfolding & congruence BEFORE `MulVar` Pass 2 so
    // newly introduced `prod_atom = MulVar(pa, sel)` participates in zero-propagation,
    // non-negativity, division monotonicity (`prod * d <= u64_max => prod <= u64_max / d`),
    // and `MulVar` congruence closure!
    let rp_atoms: Vec<Atom> = all_atoms
        .iter()
        .filter(|a| matches!(a, Atom::RangeProd { .. }))
        .cloned()
        .collect();
    let mut rp_eqs: Vec<LinExpr> = Vec::new();
    let mut new_mul_atoms: Vec<Atom> = Vec::new();
    for rpa in &rp_atoms {
        let Atom::RangeProd { arr, lo_lin, hi_lin } = rpa else { continue };
        if proves_lin_le(eqs, les, hi_lin, lo_lin) {
            rp_eqs.push(LinExpr::from_atom(rpa.clone()).sub(&LinExpr::from_const(1)));
            state.unfolded_steps += 1;
        }
        for rpb in &rp_atoms {
            let Atom::RangeProd { arr: arr2, lo_lin: lo2, hi_lin: hi2 } = rpb else { continue };
            if arr != arr2 {
                continue;
            }
            if (lo_lin == lo2 || proves_lin_eq(eqs, les, lo_lin, lo2))
                && hi2.sub(hi_lin).is_const_i128() == Some(1)
                && proves_lin_le(eqs, les, lo_lin, hi_lin)
            {
                let sel = LinExpr::from_atom(Atom::Select {
                    arr: arr.clone(),
                    idx_lin: hi_lin.clone(),
                });
                let pa = LinExpr::from_atom(rpa.clone());
                let prod_atom = if pa <= sel {
                    Atom::MulVar { lhs_lin: pa, rhs_lin: sel }
                } else {
                    Atom::MulVar { lhs_lin: sel, rhs_lin: pa }
                };
                rp_eqs.push(LinExpr::from_atom(rpb.clone()).sub(&LinExpr::from_atom(prod_atom.clone())));
                new_mul_atoms.push(prod_atom);
                state.unfolded_steps += 1;
            }
        }
    }
    for i in 0..rp_atoms.len() {
        for j in (i + 1)..rp_atoms.len() {
            if let (
                Atom::RangeProd { arr: a1, lo_lin: l1, hi_lin: h1 },
                Atom::RangeProd { arr: a2, lo_lin: l2, hi_lin: h2 },
            ) = (&rp_atoms[i], &rp_atoms[j])
            {
                if a1 == a2
                    && (l1 == l2 || proves_lin_eq(eqs, les, l1, l2))
                    && (h1 == h2 || proves_lin_eq(eqs, les, h1, h2))
                {
                    rp_eqs.push(
                        LinExpr::from_atom(rp_atoms[i].clone())
                            .sub(&LinExpr::from_atom(rp_atoms[j].clone())),
                    );
                }
            }
        }
    }
    eqs.extend(rp_eqs);
    for ma in new_mul_atoms {
        all_atoms.insert(ma);
    }

    // Collect any MulVar atoms (including nested ones) newly introduced by DivModVar / MulDistConst / PolyEq.
    let mut extra_atoms = BTreeSet::new();
    for e in eqs.iter() {
        collect_atoms_in_lin(e, &mut extra_atoms);
    }
    for a in extra_atoms {
        if matches!(a, Atom::MulVar { .. }) {
            all_atoms.insert(a);
        }
    }
    // Fast path: if pass-1 theory axioms already close this branch, skip expensive pass-2 MulVar/MulMono saturation!
    if lia_unsat(eqs, les) {
        return true;
    }
    // Second pass for nested `MulVar` constant propagation, interval bounds, non-negativity,
    // monotonicity & division monotonicity
    // (e.g. `outer == 0 => (row * outer) == 0 => ((row * outer) * bb) == 0`,
    // `a, b, c <= 1000 => (a * b) <= 10^6 => (a * b) * c <= 10^9`, and
    // `((a / b) * c) * d <= span => (a / b) * c <= span / d => a / b <= (span / d) / c`).
    for _pass in 0..3 {
        let mut added = false;
        if _pass == 0 {
            let mul_list: Vec<(LinExpr, LinExpr, LinExpr)> = all_atoms
                .iter()
                .filter_map(|a| {
                    if let Atom::MulVar { lhs_lin, rhs_lin } = a {
                        Some((LinExpr::from_atom(a.clone()), lhs_lin.clone(), rhs_lin.clone()))
                    } else {
                        None
                    }
                })
                .collect();
            // Pairwise multiplication monotonicity for products sharing a non-negative factor `b >= 0`:
            // `a1 < a2 && b >= 0 => a1 * b + b <= a2 * b`; `a1 <= a2 && b >= 0 => a1 * b <= a2 * b`.
            if mul_list.len() >= 2 && mul_list.len() <= 24 {
                let mut nn_cache: BTreeMap<LinExpr, bool> = BTreeMap::new();
                for i in 0..mul_list.len() {
                    for j in (i + 1)..mul_list.len() {
                        let (m1, l1, r1) = &mul_list[i];
                        let (m2, l2, r2) = &mul_list[j];
                        let shared: Option<(&LinExpr, &LinExpr, &LinExpr)> = if r1 == r2 {
                            Some((l1, l2, r1))
                        } else if l1 == l2 {
                            Some((r1, r2, l1))
                        } else if r1 == l2 {
                            Some((l1, r2, r1))
                        } else if l1 == r2 {
                            Some((r1, l2, l1))
                        } else {
                            None
                        };
                        if let Some((a1, a2, b)) = shared {
                            let b_nn = *nn_cache
                                .entry(b.clone())
                                .or_insert_with(|| proves_lin_le(eqs, les, &LinExpr::zero(), b));
                            if b_nn {
                                if proves_lin_lt(eqs, les, a1, a2) {
                                    let tgt = m1.add(b);
                                    if !proves_lin_le(eqs, les, &tgt, m2) {
                                        les.push(tgt.sub(m2));
                                        added = true;
                                    }
                                } else if proves_lin_lt(eqs, les, a2, a1) {
                                    let tgt = m2.add(b);
                                    if !proves_lin_le(eqs, les, &tgt, m1) {
                                        les.push(tgt.sub(m1));
                                        added = true;
                                    }
                                } else {
                                    if proves_lin_le(eqs, les, a1, a2)
                                        && !proves_lin_le(eqs, les, m1, m2)
                                    {
                                        les.push(m1.sub(m2));
                                        added = true;
                                    }
                                    if proves_lin_le(eqs, les, a2, a1)
                                        && !proves_lin_le(eqs, les, m2, m1)
                                    {
                                        les.push(m2.sub(m1));
                                        added = true;
                                    }
                                }
                            }
                        }
                    }
                }
                if added && lia_unsat(eqs, les) {
                    return true;
                }
            }
        }
        for at in all_atoms.iter() {
            if let Atom::MulVar { lhs_lin, rhs_lin } = at {
                let m = LinExpr::from_atom(at.clone());
                if let Some(ka) = proves_lin_const(eqs, les, lhs_lin) {
                    let target = rhs_lin.scale_big(&ka);
                    if !proves_lin_eq(eqs, les, &m, &target) {
                        eqs.push(m.sub(&target));
                        added = true;
                    }
                } else if let Some(kb) = proves_lin_const(eqs, les, rhs_lin) {
                    let target = lhs_lin.scale_big(&kb);
                    if !proves_lin_eq(eqs, les, &m, &target) {
                        eqs.push(m.sub(&target));
                        added = true;
                    }
                }
                let a_nonneg = proves_lin_le(eqs, les, &LinExpr::zero(), lhs_lin);
                let b_nonneg = proves_lin_le(eqs, les, &LinExpr::zero(), rhs_lin);
                if a_nonneg && b_nonneg {
                    les.push(m.scale(-1));
                    for div_at in all_atoms.iter() {
                        match div_at {
                            Atom::DivVar { num_lin, denom_lin } => {
                                if rhs_lin == denom_lin || lhs_lin == denom_lin {
                                    let q = LinExpr::from_atom(div_at.clone());
                                    if proves_lin_le(eqs, les, &LinExpr::from_const(1), denom_lin)
                                        && proves_lin_le(eqs, les, &LinExpr::zero(), num_lin)
                                        && proves_lin_le(eqs, les, &m, num_lin)
                                    {
                                        if rhs_lin == denom_lin && !proves_lin_le(eqs, les, lhs_lin, &q) {
                                            les.push(lhs_lin.sub(&q));
                                            added = true;
                                        }
                                        if lhs_lin == denom_lin && !proves_lin_le(eqs, les, rhs_lin, &q) {
                                            les.push(rhs_lin.sub(&q));
                                            added = true;
                                        }
                                    }
                                }
                            }
                            Atom::DivConst { num_lin, denom } => {
                                let dlin = LinExpr::from_big(denom.clone());
                                if rhs_lin == &dlin || lhs_lin == &dlin {
                                    let q = LinExpr::from_atom(div_at.clone());
                                    if proves_lin_le(eqs, les, &LinExpr::zero(), num_lin)
                                        && proves_lin_le(eqs, les, &m, num_lin)
                                    {
                                        if rhs_lin == &dlin && !proves_lin_le(eqs, les, lhs_lin, &q) {
                                            les.push(lhs_lin.sub(&q));
                                            added = true;
                                        }
                                        if lhs_lin == &dlin && !proves_lin_le(eqs, les, rhs_lin, &q) {
                                            les.push(rhs_lin.sub(&q));
                                            added = true;
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                // Propagate signed/unsigned interval bounds through nested products (e.g. `(a * b) * c`)
                if let ((Some(la), Some(ua)), (Some(lb), Some(ub))) = (
                    find_explicit_bounds(eqs, les, lhs_lin),
                    find_explicit_bounds(eqs, les, rhs_lin),
                ) {
                    if let Some((lo_p, hi_p)) = mul_interval_corners(&la, &ua, &lb, &ub) {
                        let (cur_lo, cur_hi) = find_explicit_bounds(eqs, les, &m);
                        let tightens_lo = cur_lo.is_none_or(|c| lo_p > c);
                        let tightens_hi = cur_hi.is_none_or(|c| hi_p < c);
                        if tightens_lo || tightens_hi {
                            les.push(LinExpr::from_big(lo_p).sub(&m));
                            les.push(m.sub(&LinExpr::from_big(hi_p)));
                            added = true;
                        }
                    }
                }
            }
        }
        if !added {
            break;
        }
    }

    // Derive inductive `RangeCount` 1-step unfolding identities & sound range additivity (NON-CIRCULAR!)
    let rc_atoms: Vec<Atom> = all_atoms
        .iter()
        .filter(|a| matches!(a, Atom::RangeCount { .. }))
        .cloned()
        .collect();
    let mut derived_eqs: Vec<LinExpr> = Vec::new();
    for rca in &rc_atoms {
        let Atom::RangeCount { arr, needle_lin, lo_lin, hi_lin } = rca else { continue };
        if proves_lin_le(eqs, les, hi_lin, lo_lin) {
            derived_eqs.push(LinExpr::from_atom(rca.clone()));
            state.unfolded_steps += 1;
        }
        for rcb in &rc_atoms {
            let Atom::RangeCount {
                arr: arr2,
                needle_lin: n2,
                lo_lin: lo2,
                hi_lin: hi2,
            } = rcb
            else {
                continue;
            };
            if arr != arr2 || needle_lin != n2 {
                continue;
            }
            // 1. Inductive k-step unfolding when `lo1 == lo2` and `hi2 - hi1 == k in 1..=MAX_UNFOLD_K`
            if lo_lin == lo2 {
                if let Some(k) = hi2.sub(hi_lin).is_const_i128() {
                    if (1..=MAX_UNFOLD_K).contains(&k) && proves_lin_le(eqs, les, lo_lin, hi_lin) {
                        let mut rhs = LinExpr::from_atom(rca.clone());
                        for j in 0..k {
                            let idx_j = hi_lin.add(&LinExpr::from_const(j));
                            let sel_j = Atom::Select { arr: arr.clone(), idx_lin: idx_j };
                            let eq_cond = canonicalize_atom_cond(&Formula::Eq(
                                atom_to_term(&sel_j),
                                lin_to_term(needle_lin),
                            ));
                            let ind_j = Atom::Ite {
                                cond: eq_cond,
                                then_lin: LinExpr::from_const(1),
                                else_lin: LinExpr::from_const(0),
                            };
                            rhs = rhs.add(&LinExpr::from_atom(ind_j));
                        }
                        derived_eqs.push(LinExpr::from_atom(rcb.clone()).sub(&rhs));
                        state.unfolded_steps += k as usize;
                    }
                }
            }
            // 2. Sound RangeCount additivity (follows by induction on `hi2 - lo2`):
            //    `lo1 <= hi1 == lo2 <= hi2` => `count(lo1..hi1) + count(lo2..hi2) == count(lo1..hi2)`
            if (hi_lin == lo2 || proves_lin_eq(eqs, les, hi_lin, lo2))
                && proves_lin_le(eqs, les, lo_lin, hi_lin)
                && proves_lin_le(eqs, les, lo2, hi2)
            {
                for rcc in &rc_atoms {
                    let Atom::RangeCount {
                        arr: arr3,
                        needle_lin: n3,
                        lo_lin: lo3,
                        hi_lin: hi3,
                    } = rcc
                    else {
                        continue;
                    };
                    if arr != arr3 || needle_lin != n3 {
                        continue;
                    }
                    if (lo_lin == lo3 || proves_lin_eq(eqs, les, lo_lin, lo3))
                        && (hi2 == hi3 || proves_lin_eq(eqs, les, hi2, hi3))
                    {
                        derived_eqs.push(
                            LinExpr::from_atom(rca.clone())
                                .add(&LinExpr::from_atom(rcb.clone()))
                                .sub(&LinExpr::from_atom(rcc.clone())),
                        );
                    }
                }
            }
        }
    }
    eqs.extend(derived_eqs);
    false
}
