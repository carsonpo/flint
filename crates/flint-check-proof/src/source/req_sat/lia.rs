use super::{MAX_FM_CONSTRAINTS, big_gcd, big_lcm, lin_subst_atom, normalize_le_big};
use crate::{Atom, BigInt, LinExpr};
use std::collections::{BTreeMap, BTreeSet};

const MAX_FM_BACKTRACKS: usize = 64;

// ─── Exact BigInt FM Back-Substitution Solver ────────────────────────────────────────

enum BigElimStep {
    Eq(Atom, LinExpr),
    Fm(Atom, Vec<(BigInt, LinExpr)>, Vec<(BigInt, LinExpr)>),
}

fn eval_lin_big(e: &LinExpr, vals: &BTreeMap<Atom, BigInt>) -> Option<BigInt> {
    let mut acc = e.constant.clone();
    for (a, c) in &e.coeffs {
        let v = vals.get(a)?;
        acc = acc.add(&c.mul(v));
    }
    Some(acc)
}

pub(super) fn solve_lia_big_model(eqs_in: &[LinExpr], les_in: &[LinExpr]) -> Option<BTreeMap<Atom, BigInt>> {
    let mut eqs: Vec<LinExpr> = eqs_in.to_vec();
    let mut les: Vec<LinExpr> = les_in.to_vec();
    let mut steps: Vec<BigElimStep> = Vec::new();
    let one = BigInt::one();
    let neg_one = BigInt::from_i128(-1);

    let mut all_atoms = BTreeSet::new();
    for e in &eqs {
        for a in e.coeffs.keys() {
            all_atoms.insert(a.clone());
        }
    }
    for l in &les {
        for a in l.coeffs.keys() {
            all_atoms.insert(a.clone());
        }
    }

    loop {
        let mut chosen: Option<(usize, Atom, LinExpr)> = None;
        for (idx, eq) in eqs.iter_mut().enumerate() {
            if eq.coeffs.is_empty() {
                if !eq.constant.is_zero() {
                    return None;
                }
                continue;
            }
            let mut g = BigInt::zero();
            for c in eq.coeffs.values() {
                g = big_gcd(&g, c);
            }
            if g > one {
                let (q, rem) = eq.constant.div_rem_pos(&g);
                if !rem.is_zero() {
                    return None;
                }
                for c in eq.coeffs.values_mut() {
                    *c = c.div_rem_pos(&g).0;
                }
                eq.constant = q;
            }
            if let Some((a, c)) = eq.coeffs.iter().find(|(_, c)| **c == one || **c == neg_one) {
                let mut rest = eq.clone();
                rest.coeffs.remove(a);
                let repl = if *c == one { rest.neg() } else { rest };
                chosen = Some((idx, a.clone(), repl));
                break;
            }
        }
        let Some((idx, var, repl)) = chosen else {
            break;
        };
        eqs.remove(idx);
        for e in &mut eqs {
            *e = lin_subst_atom(e, &var, &repl);
        }
        for l in &mut les {
            *l = lin_subst_atom(l, &var, &repl);
        }
        steps.push(BigElimStep::Eq(var, repl));
    }

    for eq in eqs {
        if eq.coeffs.is_empty() {
            if !eq.constant.is_zero() {
                return None;
            }
            continue;
        }
        les.push(eq.clone());
        les.push(eq.neg());
    }

    let mut norm_les: BTreeSet<LinExpr> = BTreeSet::new();
    for l in les {
        match normalize_le_big(&l) {
            Err(()) => return None,
            Ok(Some(n)) => {
                norm_les.insert(n);
            }
            Ok(None) => {}
        }
    }

    loop {
        if norm_les.is_empty() {
            break;
        }
        let mut counts: BTreeMap<Atom, (usize, usize)> = BTreeMap::new();
        for l in &norm_les {
            for (a, c) in &l.coeffs {
                let e = counts.entry(a.clone()).or_insert((0, 0));
                if c.is_pos() {
                    e.0 += 1;
                } else if c.is_neg() {
                    e.1 += 1;
                }
            }
        }
        if counts.is_empty() {
            break;
        }
        let best_var = counts
            .iter()
            .find(|&(_, &(p, n))| p == 0 || n == 0)
            .map(|(a, _)| a.clone())
            .unwrap_or_else(|| {
                counts
                    .iter()
                    .min_by_key(|&(_, &(p, n))| p.saturating_mul(n))
                    .map(|(a, _)| a.clone())
                    .unwrap()
            });

        let mut pos_step = Vec::new();
        let mut neg_step = Vec::new();
        let mut pos_full = Vec::new();
        let mut neg_full = Vec::new();
        let mut rest: BTreeSet<LinExpr> = BTreeSet::new();
        for l in norm_les {
            match l.coeffs.get(&best_var).cloned() {
                Some(c) if c.is_pos() => {
                    let mut rem = l.clone();
                    rem.coeffs.remove(&best_var);
                    pos_step.push((c.clone(), rem));
                    pos_full.push((c, l));
                }
                Some(c) if c.is_neg() => {
                    let mut rem = l.clone();
                    rem.coeffs.remove(&best_var);
                    let ac = c.neg_val();
                    neg_step.push((ac.clone(), rem));
                    neg_full.push((ac, l));
                }
                _ => {
                    rest.insert(l);
                }
            }
        }
        for (cp, lp) in &pos_full {
            for (cn, ln) in &neg_full {
                let m = big_lcm(cp, cn);
                if m.is_zero() {
                    continue;
                }
                let sp = m.div_rem_pos(cp).0;
                let sn = m.div_rem_pos(cn).0;
                let combined = lp.scale(&sp).add(&ln.scale(&sn));
                match normalize_le_big(&combined) {
                    Err(()) => return None,
                    Ok(Some(n)) => {
                        rest.insert(n);
                        if rest.len() > MAX_FM_CONSTRAINTS {
                            return None;
                        }
                    }
                    Ok(None) => {}
                }
            }
        }
        steps.push(BigElimStep::Fm(best_var, pos_step, neg_step));
        norm_les = rest;
    }

    let mut vals: BTreeMap<Atom, BigInt> = BTreeMap::new();
    for a in &all_atoms {
        vals.insert(a.clone(), BigInt::zero());
    }
    let mut budget = MAX_FM_BACKTRACKS;
    if back_subst_big(&steps, steps.len(), &mut vals, &mut budget) {
        Some(vals)
    } else {
        None
    }
}

fn back_subst_big(
    steps: &[BigElimStep],
    idx: usize,
    vals: &mut BTreeMap<Atom, BigInt>,
    budget: &mut usize,
) -> bool {
    if idx == 0 {
        return true;
    }
    if *budget == 0 {
        return false;
    }
    match &steps[idx - 1] {
        BigElimStep::Eq(var, rhs) => {
            let Some(v) = eval_lin_big(rhs, vals) else {
                return false;
            };
            let prev = vals.insert(var.clone(), v);
            if back_subst_big(steps, idx - 1, vals, budget) {
                return true;
            }
            if let Some(p) = prev {
                vals.insert(var.clone(), p);
            }
            false
        }
        BigElimStep::Fm(var, pos, neg) => {
            let mut lo: Option<BigInt> = None;
            for (cn, rem) in neg {
                let Some(rv) = eval_lin_big(rem, vals) else {
                    return false;
                };
                let b = rv.div_ceil_pos(cn);
                lo = Some(lo.map_or(b.clone(), |cur| if b > cur { b } else { cur }));
            }
            let mut hi: Option<BigInt> = None;
            for (cp, rem) in pos {
                let Some(rv) = eval_lin_big(rem, vals) else {
                    return false;
                };
                let b = rv.neg_val().div_rem_pos(cp).0;
                hi = Some(hi.map_or(b.clone(), |cur| if b < cur { b } else { cur }));
            }
            if let (Some(l), Some(u)) = (&lo, &hi) {
                if l > u {
                    *budget = budget.saturating_sub(1);
                    return false;
                }
            }

            let mut cands: Vec<BigInt> = Vec::with_capacity(8);
            let push_uniq = |cands: &mut Vec<BigInt>, v: BigInt| {
                if lo.as_ref().is_none_or(|l| &v >= l)
                    && hi.as_ref().is_none_or(|u| &v <= u)
                    && !cands.contains(&v)
                {
                    cands.push(v);
                }
            };
            push_uniq(&mut cands, BigInt::zero());
            if let Some(l) = &lo {
                push_uniq(&mut cands, l.clone());
                for d in 1..=4i128 {
                    push_uniq(&mut cands, l.add(&BigInt::from_i128(d)));
                }
            }
            if let Some(u) = &hi {
                push_uniq(&mut cands, u.clone());
                for d in 1..=2i128 {
                    push_uniq(&mut cands, u.sub(&BigInt::from_i128(d)));
                }
            }
            if lo.is_none() && hi.is_none() {
                push_uniq(&mut cands, BigInt::one());
                push_uniq(&mut cands, BigInt::from_i128(-1));
            }

            let prev = vals.get(var).cloned();
            for cand in cands {
                vals.insert(var.clone(), cand);
                if back_subst_big(steps, idx - 1, vals, budget) {
                    return true;
                }
                if *budget == 0 {
                    break;
                }
            }
            if let Some(p) = prev {
                vals.insert(var.clone(), p);
            }
            false
        }
    }
}

