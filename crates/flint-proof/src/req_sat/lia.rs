use crate::bigint::BigInt;
use crate::omega::{Atom, LinExpr, SortedVecMap};
use std::collections::{BTreeMap, BTreeSet};

const MAX_FM_CONSTRAINTS: usize = 384;
const MAX_FM_BACKTRACKS: usize = 64;

// ─── Checked Linear Arithmetic & Fourier-Motzkin Witness Extraction ──────────────────

fn normalize_le_checked(l: &LinExpr) -> Result<Option<LinExpr>, ()> {
    if l.coeffs.is_empty() {
        return if l.constant.is_pos() { Err(()) } else { Ok(None) };
    }
    let mut g = BigInt::zero();
    for c in l.coeffs.values() {
        g = g.gcd(c);
    }
    if g <= BigInt::one() {
        return Ok(Some(l.clone()));
    }
    let mut coeffs = Vec::with_capacity(l.coeffs.len());
    for (a, c) in &l.coeffs {
        coeffs.push((a.clone(), c.div_exact(&g).unwrap()));
    }
    Ok(Some(LinExpr {
        coeffs: SortedVecMap::from_sorted_vec(coeffs),
        constant: l.constant.div_ceil_pos(&g),
    }))
}

fn eval_lin_atoms(e: &LinExpr, vals: &BTreeMap<Atom, BigInt>) -> Option<BigInt> {
    let mut acc = e.constant.clone();
    for (a, c) in &e.coeffs {
        let v = vals.get(a)?;
        acc = acc.add(&c.mul(v));
    }
    Some(acc)
}

enum ElimStep {
    /// `atom = rhs` (unit substitution from Gaussian elimination).
    Eq(Atom, LinExpr),
    /// `pos`: `(c_p > 0, rest)` meaning `c_p * atom + rest <= 0` => `atom <= floor(-rest / c_p)`.
    /// `neg`: `(c_n > 0, rest)` meaning `-c_n * atom + rest <= 0` => `atom >= ceil(rest / c_n)`.
    Fm(Atom, Vec<(BigInt, LinExpr)>, Vec<(BigInt, LinExpr)>),
}

/// Solve `eqs (== 0) ∧ les (<= 0)` for a concrete integer assignment to EVERY atom.
pub(super) fn solve_lia_model(eqs_in: &[LinExpr], les_in: &[LinExpr]) -> Option<BTreeMap<Atom, BigInt>> {
    let mut eqs: Vec<LinExpr> = eqs_in.to_vec();
    let mut les: Vec<LinExpr> = les_in.to_vec();
    let mut steps: Vec<ElimStep> = Vec::new();
    let one = BigInt::one();

    // Collect all atoms mentioned anywhere so even unconstrained atoms get assigned.
    let mut all_atoms: BTreeSet<Atom> = BTreeSet::new();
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

    // Phase 1: Gaussian unit elimination with elimination recording.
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
                g = g.gcd(c);
            }
            if g > one {
                let c_div = eq.constant.div_exact(&g)?;
                for c in eq.coeffs.values_mut() {
                    *c = c.div_exact(&g).unwrap();
                }
                eq.constant = c_div;
            }
            if let Some((a, c)) = eq.coeffs.iter().find(|&(_, c)| c.is_one() || c.is_neg_one()) {
                let mut rest = eq.clone();
                rest.coeffs.remove(a);
                let repl = if c.is_one() { rest.neg() } else { rest };
                chosen = Some((idx, a.clone(), repl));
                break;
            }
        }
        let Some((idx, var, repl)) = chosen else {
            break;
        };
        eqs.remove(idx);
        for e in &mut eqs {
            *e = e.subst_atom(&var, &repl);
        }
        for l in &mut les {
            *l = l.subst_atom(&var, &repl);
        }
        steps.push(ElimStep::Eq(var, repl));
    }

    // Remaining non-unit equalities -> pair of inequalities `e <= 0` and `-e <= 0`.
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

    // Phase 2: Normalize inequalities with GCD cuts.
    let mut norm_les: BTreeSet<LinExpr> = BTreeSet::new();
    for l in les {
        match normalize_le_checked(&l) {
            Err(()) => return None,
            Ok(Some(n)) => {
                norm_les.insert(n);
            }
            Ok(None) => {}
        }
    }

    // Phase 3: Fourier-Motzkin elimination with recording.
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

        // Prefer pure variables first, else variable minimizing `pos * neg`.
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

        let mut pos_step: Vec<(BigInt, LinExpr)> = Vec::new();
        let mut neg_step: Vec<(BigInt, LinExpr)> = Vec::new();
        let mut pos_full: Vec<(BigInt, LinExpr)> = Vec::new();
        let mut neg_full: Vec<(BigInt, LinExpr)> = Vec::new();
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
                    let ac = c.neg_val();
                    let mut rem = l.clone();
                    rem.coeffs.remove(&best_var);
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
                let m = cp.lcm(cn);
                if m.is_zero() {
                    continue;
                }
                let sp = m.div_exact(cp).unwrap();
                let sn = m.div_exact(cn).unwrap();
                let combined = lp.scale_big(&sp).add(&ln.scale_big(&sn));
                match normalize_le_checked(&combined) {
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

        steps.push(ElimStep::Fm(best_var, pos_step, neg_step));
        norm_les = rest;
    }

    // Phase 4: Back-substitute with bounded backtracking to handle integer gaps (dark shadow).
    let mut vals: BTreeMap<Atom, BigInt> = BTreeMap::new();
    for a in &all_atoms {
        vals.insert(a.clone(), BigInt::zero());
    }
    let mut budget = MAX_FM_BACKTRACKS;
    if back_substitute(&steps, steps.len(), &mut vals, &mut budget) {
        Some(vals)
    } else {
        None
    }
}

fn back_substitute(
    steps: &[ElimStep],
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
        ElimStep::Eq(var, rhs) => {
            let Some(v) = eval_lin_atoms(rhs, vals) else {
                return false;
            };
            let prev = vals.insert(var.clone(), v);
            if back_substitute(steps, idx - 1, vals, budget) {
                return true;
            }
            if let Some(p) = prev {
                vals.insert(var.clone(), p);
            }
            false
        }
        ElimStep::Fm(var, pos, neg) => {
            let mut lo: Option<BigInt> = None;
            for (cn, rem) in neg {
                let Some(rv) = eval_lin_atoms(rem, vals) else {
                    return false;
                };
                // -cn * x + rv <= 0  =>  x >= ceil(rv / cn)
                let b = rv.div_ceil_pos(cn);
                lo = Some(lo.map_or(b.clone(), |cur| cur.max(b)));
            }
            let mut hi: Option<BigInt> = None;
            for (cp, rem) in pos {
                let Some(rv) = eval_lin_atoms(rem, vals) else {
                    return false;
                };
                // cp * x + rv <= 0  =>  x <= floor(-rv / cp)
                let b = rv.neg_val().div_floor_pos(cp);
                hi = Some(hi.map_or(b.clone(), |cur| cur.min(b)));
            }
            if let (Some(l), Some(u)) = (&lo, &hi) {
                if l > u {
                    *budget = budget.saturating_sub(1);
                    return false;
                }
            }

            // Build candidate values preferring `0`, then smallest feasible `lo`, then small neighbors.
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
            if let Some(ref l) = lo {
                push_uniq(&mut cands, l.clone());
                for d in 1..=4i128 {
                    push_uniq(&mut cands, l.add(&BigInt::from_i128(d)));
                }
            }
            if let Some(ref u) = hi {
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
                if back_substitute(steps, idx - 1, vals, budget) {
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

