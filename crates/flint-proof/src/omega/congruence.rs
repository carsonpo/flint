//! Congruence closure over `RangeCount`, `Select`, `Uninterp`, `RangeProd`,
//! `ModVar`, `DivVar`, `DivConst`, `ModConst`, bitwise/shift terms, and `MulVar`.

use super::bitwise::saturate_bitwise_lia;
use super::bounds::{build_atom_const_bounds, eval_lin_interval};
use super::lia::{lia_unsat, proves_lin_eq, proves_lin_le, proves_lin_lt, reduce_eqs_once, ReducedLia};
use super::lin::{apply_lin_subst, Atom, LinExpr};
use crate::bigint::BigInt;
use std::collections::{BTreeMap, BTreeSet};

type AtomBounds = BTreeMap<Atom, (Option<BigInt>, Option<BigInt>)>;

#[inline]
fn fast_may_eq(red: &ReducedLia, bounds: &AtomBounds, c1: &LinExpr, c2: &LinExpr) -> bool {
    if red.unsat || c1 == c2 {
        return true;
    }
    let diff = c1.sub(c2);
    if let Some(c) = diff.is_const() {
        return c.is_zero();
    }
    let (lo, hi) = eval_lin_interval(&diff, bounds);
    if lo.as_ref().is_some_and(BigInt::is_pos) || hi.as_ref().is_some_and(BigInt::is_neg) {
        return false;
    }
    let neg_diff = diff.neg();
    !red.red_les.iter().any(|l| {
        (l.coeffs == diff.coeffs && l.constant > diff.constant)
            || (l.coeffs == neg_diff.coeffs && l.constant > neg_diff.constant)
    })
}

/// How many times to compare the calls: more than one time only if a call is an argument of a call,
/// because `f(a) == f(b)` must be known before `f(f(a)) == f(f(b))`.
pub(crate) fn uninterp_rounds(calls: &[Atom]) -> usize {
    let nested = calls.iter().any(|c| match c {
        Atom::Uninterp { args_lin, .. } => args_lin.iter().any(|l| {
            let mut inner = BTreeSet::new();
            super::collect_atoms_in_lin(l, &mut inner);
            inner.iter().any(|a| matches!(a, Atom::Uninterp { .. }))
        }),
        _ => false,
    });
    if nested { 4 } else { 1 }
}

pub(super) fn saturate_congruence(
    all_atoms: &BTreeSet<Atom>,
    eqs: &mut Vec<LinExpr>,
    les: &mut Vec<LinExpr>,
) {
    if lia_unsat(eqs, les) {
        return;
    }
    let rc_atoms: Vec<Atom> = all_atoms
        .iter()
        .filter(|a| matches!(a, Atom::RangeCount { .. }))
        .cloned()
        .collect();
    let rp_atoms: Vec<Atom> = all_atoms
        .iter()
        .filter(|a| matches!(a, Atom::RangeProd { .. }))
        .cloned()
        .collect();

    // Congruence closure for `RangeCount`, `Select`, `Uninterp`, `MulVar`, `DivVar`!
    let mut cong_eqs: Vec<LinExpr> = Vec::new();
    for i in 0..rc_atoms.len() {
        for j in (i + 1)..rc_atoms.len() {
            if let (
                Atom::RangeCount { arr: a1, needle_lin: n1, lo_lin: l1, hi_lin: h1 },
                Atom::RangeCount { arr: a2, needle_lin: n2, lo_lin: l2, hi_lin: h2 },
            ) = (&rc_atoms[i], &rc_atoms[j])
            {
                if a1 == a2
                    && (n1 == n2 || proves_lin_eq(eqs, les, n1, n2))
                    && (l1 == l2 || proves_lin_eq(eqs, les, l1, l2))
                    && (h1 == h2 || proves_lin_eq(eqs, les, h1, h2))
                {
                    cong_eqs.push(
                        LinExpr::from_atom(rc_atoms[i].clone())
                            .sub(&LinExpr::from_atom(rc_atoms[j].clone())),
                    );
                }
            }
        }
    }
    let sel_atoms: Vec<Atom> = all_atoms
        .iter()
        .filter(|a| matches!(a, Atom::Select { .. }))
        .cloned()
        .collect();
    let has_same_arr_sel = sel_atoms.len() >= 2 && {
        let mut seen_arrs: BTreeSet<&str> = BTreeSet::new();
        sel_atoms.iter().any(|a| match a {
            Atom::Select { arr, .. } => !seen_arrs.insert(arr.as_str()),
            _ => false,
        })
    };
    if has_same_arr_sel {
        for _pass in 0..2 {
            // Pre-reduce `eqs` ONCE via unit Gaussian elimination so O(S^2) congruence
            // checks avoid re-running Gaussian elimination on every `(i, j)` pair!
            let red = reduce_eqs_once(eqs, les);
            if red.unsat {
                break;
            }
            let apply_subst = |expr: &LinExpr| -> LinExpr {
                apply_lin_subst(expr, &red.substs)
            };
            let canon_idxs: Vec<LinExpr> = sel_atoms
                .iter()
                .map(|a| match a {
                    Atom::Select { idx_lin, .. } => apply_subst(idx_lin),
                    _ => LinExpr::from_const(0),
                })
                .collect();
            let canon_sels: Vec<LinExpr> = sel_atoms
                .iter()
                .map(|a| apply_subst(&LinExpr::from_atom(a.clone())))
                .collect();

            let mut sel_cong: Vec<LinExpr> = Vec::new();
            for i in 0..sel_atoms.len() {
                for j in (i + 1)..sel_atoms.len() {
                    if let (
                        Atom::Select { arr: a1, .. },
                        Atom::Select { arr: a2, .. },
                    ) = (&sel_atoms[i], &sel_atoms[j])
                    {
                        if a1 != a2 {
                            continue;
                        }
                        // Already equal modulo `eqs` => no new congruence equation needed!
                        if canon_sels[i] == canon_sels[j] {
                            continue;
                        }
                        let diff = canon_idxs[i].sub(&canon_idxs[j]);
                        if let Some(c) = diff.is_const() {
                            if !c.is_zero() {
                                continue; // O(1) distinct indices modulo `eqs`
                            }
                            // `canon_idxs[i] == canon_idxs[j]` directly modulo `eqs`!
                            let lhs = LinExpr::from_atom(sel_atoms[i].clone());
                            let rhs = LinExpr::from_atom(sel_atoms[j].clone());
                            sel_cong.push(lhs.sub(&rhs));
                            continue;
                        }
                        // Fast O(red_les.len) strict-inequality reject: since `(eqs, les)`
                        // passed `lia_unsat` above, if `red_les` directly has `ci1 < ci2` or
                        // `ci2 < ci1`, then `ci1 == ci2` cannot be entailed!
                        let neg_diff = diff.neg();
                        let strictly_separated = red.red_les.iter().any(|l| {
                            (l.coeffs == diff.coeffs && l.constant > diff.constant)
                                || (l.coeffs == neg_diff.coeffs && l.constant > neg_diff.constant)
                        });
                        if strictly_separated {
                            continue;
                        }
                        if proves_lin_eq(&red.rem_eqs, &red.red_les, &canon_idxs[i], &canon_idxs[j]) {
                            let lhs = LinExpr::from_atom(sel_atoms[i].clone());
                            let rhs = LinExpr::from_atom(sel_atoms[j].clone());
                            if !proves_lin_eq(&red.rem_eqs, &red.red_les, &canon_sels[i], &canon_sels[j]) {
                                sel_cong.push(lhs.sub(&rhs));
                            }
                        }
                    }
                }
            }
            if sel_cong.is_empty() {
                break;
            }
            eqs.extend(sel_cong);
        }
    }
    let uninterp_atoms: Vec<Atom> = all_atoms
        .iter()
        .filter(|a| matches!(a, Atom::Uninterp { .. }))
        .cloned()
        .collect();
    if uninterp_atoms.len() >= 2 {
        for _ in 0..uninterp_rounds(&uninterp_atoms) {
            let mut round: Vec<LinExpr> = Vec::new();
            let red = reduce_eqs_once(eqs, les);
            if red.unsat {
                return;
            }
            let bounds = build_atom_const_bounds(&red.substs, &red.red_les);
            let canon_us: Vec<LinExpr> = uninterp_atoms
                .iter()
                .map(|a| apply_lin_subst(&LinExpr::from_atom(a.clone()), &red.substs))
                .collect();
            let canon_args: Vec<Vec<LinExpr>> = uninterp_atoms
                .iter()
                .map(|a| match a {
                    Atom::Uninterp { args_lin, .. } => {
                        args_lin.iter().map(|x| apply_lin_subst(x, &red.substs)).collect()
                    }
                    _ => Vec::new(),
                })
                .collect();
            for i in 0..uninterp_atoms.len() {
                for j in (i + 1)..uninterp_atoms.len() {
                    if canon_us[i] == canon_us[j] {
                        continue;
                    }
                    if let (
                        Atom::Uninterp { name: n1, args_lin: a1 },
                        Atom::Uninterp { name: n2, args_lin: a2 },
                    ) = (&uninterp_atoms[i], &uninterp_atoms[j])
                    {
                        if n1 == n2
                            && a1.len() == a2.len()
                            && canon_args[i]
                                .iter()
                                .zip(canon_args[j].iter())
                                .all(|(x, y)| fast_may_eq(&red, &bounds, x, y))
                            && canon_args[i].iter().zip(canon_args[j].iter()).all(|(x, y)| {
                                x == y || proves_lin_eq(&red.rem_eqs, &red.red_les, x, y)
                            })
                        {
                            round.push(
                                LinExpr::from_atom(uninterp_atoms[i].clone())
                                    .sub(&LinExpr::from_atom(uninterp_atoms[j].clone())),
                            );
                        }
                    }
                }
            }
            if round.is_empty() {
                break;
            }
            eqs.extend(round);
        }
    }
    eqs.extend(cong_eqs);
    // RangeProd congruence AFTER `sel_atoms` congruence so `shape_offs[k] == shape_offs[i] && ndims[k] == ndims[i]`
    // implies `slice_prod(dims, shape_offs[k], shape_offs[k] + ndims[k]) == slice_prod(dims, shape_offs[i], shape_offs[i] + ndims[i])`!
    let mut rp_cong2: Vec<LinExpr> = Vec::new();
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
                    rp_cong2.push(
                        LinExpr::from_atom(rp_atoms[i].clone())
                            .sub(&LinExpr::from_atom(rp_atoms[j].clone())),
                    );
                }
            }
        }
    }
    eqs.extend(rp_cong2);

    // Second-order congruence closure: run `DivVar` and `ModVar` BEFORE `MulVar` so
    // `a[k] == a[i] && b[k] == b[i]` derives `(a[k] / b[k]) == (a[i] / b[i])`, which then
    // derives `(a[k] / b[k]) * c[k] == (a[i] / b[i]) * c[i]`!
    let mut div_mod_cong: Vec<LinExpr> = Vec::new();
    let mod_atoms: Vec<Atom> = all_atoms
        .iter()
        .filter(|a| matches!(a, Atom::ModVar { .. }))
        .cloned()
        .collect();
    let mod_is_zero: Vec<bool> = mod_atoms
        .iter()
        .map(|m| {
            let ml = LinExpr::from_atom(m.clone());
            eqs.iter().any(|e| e.coeffs.contains_key(m))
                && proves_lin_eq(eqs, les, &ml, &LinExpr::zero())
        })
        .collect();
    for i in 0..mod_atoms.len() {
        for j in (i + 1)..mod_atoms.len() {
            if let (
                Atom::ModVar { num_lin: n1, denom_lin: d1 },
                Atom::ModVar { num_lin: n2, denom_lin: d2 },
            ) = (&mod_atoms[i], &mod_atoms[j])
            {
                if (n1 == n2 || proves_lin_eq(eqs, les, n1, n2))
                    && (d1 == d2 || proves_lin_eq(eqs, les, d1, d2))
                {
                    div_mod_cong.push(
                        LinExpr::from_atom(mod_atoms[i].clone())
                            .sub(&LinExpr::from_atom(mod_atoms[j].clone())),
                    );
                } else if d1 == d2
                    && mod_is_zero[i]
                    && mod_is_zero[j]
                    && proves_lin_le(eqs, les, &LinExpr::from_const(1), d1)
                {
                    // Sound multiple-spacing axiom: if `n1 % d == 0`, `n2 % d == 0`, `d >= 1`,
                    // then `n1 < n2 => n1 + d <= n2` (and symmetrically `n2 < n1 => n2 + d <= n1`).
                    if proves_lin_lt(eqs, les, n1, n2) {
                        les.push(n1.add(d1).sub(n2));
                    } else if proves_lin_lt(eqs, les, n2, n1) {
                        les.push(n2.add(d1).sub(n1));
                    }
                }
            }
        }
    }
    let div_atoms: Vec<Atom> = all_atoms
        .iter()
        .filter(|a| matches!(a, Atom::DivVar { .. }))
        .cloned()
        .collect();
    for i in 0..div_atoms.len() {
        for j in (i + 1)..div_atoms.len() {
            if let (
                Atom::DivVar { num_lin: n1, denom_lin: d1 },
                Atom::DivVar { num_lin: n2, denom_lin: d2 },
            ) = (&div_atoms[i], &div_atoms[j])
            {
                if (n1 == n2 || proves_lin_eq(eqs, les, n1, n2))
                    && (d1 == d2 || proves_lin_eq(eqs, les, d1, d2))
                {
                    div_mod_cong.push(
                        LinExpr::from_atom(div_atoms[i].clone())
                            .sub(&LinExpr::from_atom(div_atoms[j].clone())),
                    );
                }
            }
        }
    }
    eqs.extend(div_mod_cong);

    // Congruence for `DivConst` and `ModConst`
    let mut dm_const_cong: Vec<LinExpr> = Vec::new();
    let dc_atoms: Vec<Atom> = all_atoms
        .iter()
        .filter(|a| matches!(a, Atom::DivConst { .. }))
        .cloned()
        .collect();
    for i in 0..dc_atoms.len() {
        for j in (i + 1)..dc_atoms.len() {
            if let (
                Atom::DivConst { num_lin: n1, denom: d1 },
                Atom::DivConst { num_lin: n2, denom: d2 },
            ) = (&dc_atoms[i], &dc_atoms[j])
            {
                if d1 == d2 && (n1 == n2 || proves_lin_eq(eqs, les, n1, n2)) {
                    dm_const_cong.push(
                        LinExpr::from_atom(dc_atoms[i].clone())
                            .sub(&LinExpr::from_atom(dc_atoms[j].clone())),
                    );
                }
            }
        }
    }
    let mc_atoms: Vec<Atom> = all_atoms
        .iter()
        .filter(|a| matches!(a, Atom::ModConst { .. }))
        .cloned()
        .collect();
    for i in 0..mc_atoms.len() {
        for j in (i + 1)..mc_atoms.len() {
            if let (
                Atom::ModConst { num_lin: n1, denom: d1 },
                Atom::ModConst { num_lin: n2, denom: d2 },
            ) = (&mc_atoms[i], &mc_atoms[j])
            {
                if d1 == d2 && (n1 == n2 || proves_lin_eq(eqs, les, n1, n2)) {
                    dm_const_cong.push(
                        LinExpr::from_atom(mc_atoms[i].clone())
                            .sub(&LinExpr::from_atom(mc_atoms[j].clone())),
                    );
                }
            }
        }
    }
    eqs.extend(dm_const_cong);

    // Bitwise & variable-shift LIA range/algebraic saturation + congruence!
    saturate_bitwise_lia(all_atoms, eqs, les);
    // Re-check `ModConst` small-range reduction (`0 <= num < denom => num % denom == num`)
    // and `ModConst` congruence after bitwise saturation (e.g. `(((v % 128) | 128) % 256)`
    // and `(x >> s) % 2 == (x / (1 << s)) % 2`)!
    let mut mc_cong2: Vec<LinExpr> = Vec::new();
    for at in &mc_atoms {
        if let Atom::ModConst { num_lin, denom } = at {
            if denom.is_pos()
                && proves_lin_le(eqs, les, &LinExpr::zero(), num_lin)
                && proves_lin_lt(eqs, les, num_lin, &LinExpr::from_big(denom.clone()))
            {
                let r = LinExpr::from_atom(at.clone());
                let q = LinExpr::from_atom(Atom::DivConst {
                    num_lin: num_lin.clone(),
                    denom: denom.clone(),
                });
                if !proves_lin_eq(eqs, les, &r, num_lin) {
                    mc_cong2.push(r.sub(num_lin));
                    mc_cong2.push(q);
                }
            }
        }
    }
    for i in 0..mc_atoms.len() {
        for j in (i + 1)..mc_atoms.len() {
            if let (
                Atom::ModConst { num_lin: n1, denom: d1 },
                Atom::ModConst { num_lin: n2, denom: d2 },
            ) = (&mc_atoms[i], &mc_atoms[j])
            {
                if d1 == d2 && (n1 == n2 || proves_lin_eq(eqs, les, n1, n2)) {
                    mc_cong2.push(
                        LinExpr::from_atom(mc_atoms[i].clone())
                            .sub(&LinExpr::from_atom(mc_atoms[j].clone())),
                    );
                }
            }
        }
    }
    eqs.extend(mc_cong2);

    let mul_atoms: Vec<Atom> = all_atoms
        .iter()
        .filter(|a| matches!(a, Atom::MulVar { .. }))
        .cloned()
        .collect();
    if mul_atoms.len() >= 2 {
        for _pass in 0..3 {
            let red = reduce_eqs_once(eqs, les);
            if red.unsat {
                return;
            }
            let bounds = build_atom_const_bounds(&red.substs, &red.red_les);
            let canon_muls: Vec<LinExpr> = mul_atoms
                .iter()
                .map(|a| apply_lin_subst(&LinExpr::from_atom(a.clone()), &red.substs))
                .collect();
            let canon_lr: Vec<(LinExpr, LinExpr)> = mul_atoms
                .iter()
                .map(|a| match a {
                    Atom::MulVar { lhs_lin, rhs_lin } => (
                        apply_lin_subst(lhs_lin, &red.substs),
                        apply_lin_subst(rhs_lin, &red.substs),
                    ),
                    _ => (LinExpr::zero(), LinExpr::zero()),
                })
                .collect();
            let mut mul_cong: Vec<LinExpr> = Vec::new();
            for i in 0..mul_atoms.len() {
                for j in (i + 1)..mul_atoms.len() {
                    if canon_muls[i] == canon_muls[j] {
                        continue;
                    }
                    let (cl1, cr1) = &canon_lr[i];
                    let (cl2, cr2) = &canon_lr[j];
                    let same_dir = fast_may_eq(&red, &bounds, cl1, cl2)
                        && fast_may_eq(&red, &bounds, cr1, cr2)
                        && (cl1 == cl2 || proves_lin_eq(&red.rem_eqs, &red.red_les, cl1, cl2))
                        && (cr1 == cr2 || proves_lin_eq(&red.rem_eqs, &red.red_les, cr1, cr2));
                    let swap_dir = !same_dir
                        && fast_may_eq(&red, &bounds, cl1, cr2)
                        && fast_may_eq(&red, &bounds, cr1, cl2)
                        && (cl1 == cr2 || proves_lin_eq(&red.rem_eqs, &red.red_les, cl1, cr2))
                        && (cr1 == cl2 || proves_lin_eq(&red.rem_eqs, &red.red_les, cr1, cl2));
                    if same_dir || swap_dir {
                        let eq = LinExpr::from_atom(mul_atoms[i].clone())
                            .sub(&LinExpr::from_atom(mul_atoms[j].clone()));
                        if !proves_lin_eq(&red.rem_eqs, &red.red_les, &canon_muls[i], &canon_muls[j]) {
                            mul_cong.push(eq);
                        }
                    }
                }
            }
            if mul_cong.is_empty() {
                break;
            }
            eqs.extend(mul_cong);
        }
    }
}
