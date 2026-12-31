use super::{BigInt, LiaProof};
use crate::omega::{
    atom_to_term, lia_unsat_dense, Atom, DenseRow, FastBuild, FastMap, FastSet, LinExpr,
};
use std::collections::{BTreeMap, BTreeSet};

// ============================================================================
// 3. Proof-Producing LIA Refuter (`lia_unsat_traced`)
// ============================================================================

const MAX_FM_CONSTRAINTS: usize = 512;

/// Sparse sorted linear-combination multiplier vector `[(fact_id, multiplier)]`.
/// Strictly ascending by `fact_id`, all multipliers non-zero.
type Comb = Vec<(usize, BigInt)>;

#[inline]
fn comb_unit(id: usize) -> Comb {
    vec![(id, BigInt::one())]
}

fn comb_scale(c: &Comb, k: &BigInt) -> Comb {
    if k.is_zero() {
        return Vec::new();
    }
    if k.is_one() {
        return c.clone();
    }
    if k.is_neg_one() {
        return c.iter().map(|(id, v)| (*id, v.neg_val())).collect();
    }
    let mut out = Vec::with_capacity(c.len());
    for (id, v) in c {
        let nv = v.mul(k);
        if !nv.is_zero() {
            out.push((*id, nv));
        }
    }
    out
}

fn comb_add_scaled(a: &Comb, ka: &BigInt, b: &Comb, kb: &BigInt) -> Comb {
    if kb.is_zero() {
        return comb_scale(a, ka);
    }
    if ka.is_zero() {
        return comb_scale(b, kb);
    }
    let ka_one = ka.is_one();
    let ka_neg_one = ka.is_neg_one();
    let kb_one = kb.is_one();
    let kb_neg_one = kb.is_neg_one();
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let (ia, ref va) = a[i];
        let (ib, ref vb) = b[j];
        if ia < ib {
            let v = if ka_one {
                va.clone()
            } else if ka_neg_one {
                va.neg_val()
            } else {
                va.mul(ka)
            };
            if !v.is_zero() {
                out.push((ia, v));
            }
            i += 1;
        } else if ib < ia {
            let v = if kb_one {
                vb.clone()
            } else if kb_neg_one {
                vb.neg_val()
            } else {
                vb.mul(kb)
            };
            if !v.is_zero() {
                out.push((ib, v));
            }
            j += 1;
        } else {
            let sa = if ka_one {
                va.clone()
            } else if ka_neg_one {
                va.neg_val()
            } else {
                va.mul(ka)
            };
            let sb = if kb_one {
                vb.clone()
            } else if kb_neg_one {
                vb.neg_val()
            } else {
                vb.mul(kb)
            };
            let sum = sa.add(&sb);
            if !sum.is_zero() {
                out.push((ia, sum));
            }
            i += 1;
            j += 1;
        }
    }
    while i < a.len() {
        let (ia, ref va) = a[i];
        let v = if ka_one {
            va.clone()
        } else if ka_neg_one {
            va.neg_val()
        } else {
            va.mul(ka)
        };
        if !v.is_zero() {
            out.push((ia, v));
        }
        i += 1;
    }
    while j < b.len() {
        let (ib, ref vb) = b[j];
        let v = if kb_one {
            vb.clone()
        } else if kb_neg_one {
            vb.neg_val()
        } else {
            vb.mul(kb)
        };
        if !v.is_zero() {
            out.push((ib, v));
        }
        j += 1;
    }
    out
}

#[derive(Debug, Clone)]
struct CutNode {
    terms: Comb,
    g: BigInt,
    is_eq: bool,
}

/// Remaps and prunes materialized `CutNode`s backwards from a root combination, returning a
/// minimal self-contained `LiaProof` referencing only input indices `0..base_len` and live cuts.
fn finalize_proof(base_len: usize, cuts: &[CutNode], leaf_terms: &Comb, leaf_eq_gcd: Option<BigInt>) -> LiaProof {
    let mut needed: BTreeSet<usize> = BTreeSet::new();
    let mut work: Vec<usize> = leaf_terms
        .iter()
        .map(|&(id, _)| id)
        .filter(|&id| id >= base_len)
        .collect();
    while let Some(id) = work.pop() {
        if needed.insert(id) {
            let cut = &cuts[id - base_len];
            for &(dep, _) in &cut.terms {
                if dep >= base_len && !needed.contains(&dep) {
                    work.push(dep);
                }
            }
        }
    }
    // Topological order: `needed` is a BTreeSet so ascending `id` is guaranteed topological!
    let live_ids: Vec<usize> = needed.into_iter().collect();
    let mut remap: BTreeMap<usize, usize> = BTreeMap::new();
    for (pos, &old_id) in live_ids.iter().enumerate() {
        remap.insert(old_id, base_len + pos);
    }
    let remap_comb = |c: &Comb| -> Vec<(usize, String)> {
        c.iter()
            .filter(|(_, v)| !v.is_zero())
            .map(|&(id, ref v)| {
                let mapped = if id < base_len { id } else { remap[&id] };
                (mapped, v.to_decimal())
            })
            .collect()
    };

    let mut cur = match leaf_eq_gcd {
        Some(g) => LiaProof::EqGcd { terms: remap_comb(leaf_terms), g: g.to_decimal() },
        None => LiaProof::Farkas { terms: remap_comb(leaf_terms) },
    };
    for &old_id in live_ids.iter().rev() {
        let cut = &cuts[old_id - base_len];
        cur = LiaProof::CutStep {
            terms: remap_comb(&cut.terms),
            g: cut.g.to_decimal(),
            is_eq: cut.is_eq,
            sub: Box::new(cur),
        };
    }
    cur
}

pub(crate) fn lia_unsat_traced_dense(
    dense_facts: &[(bool, DenseRow)],
    id_to_atom: &[&Atom],
) -> Option<LiaProof> {
    let num_vars = id_to_atom.len();
    // Fast untraced pre-check directly on the already-interned DenseRows:
    // ZERO Atom clones, ZERO LinExpr clones, ZERO Comb allocations on SAT systems!
    let mut fast_eqs: Vec<DenseRow> = Vec::with_capacity(dense_facts.len());
    let mut fast_les: Vec<DenseRow> = Vec::with_capacity(dense_facts.len());
    for (is_eq, row) in dense_facts {
        if *is_eq {
            if row.terms.is_empty() {
                if !row.constant.is_zero() {
                    fast_eqs.push(row.clone());
                }
            } else {
                fast_eqs.push(row.clone());
            }
        } else if row.terms.is_empty() {
            if row.constant.is_pos() {
                fast_les.push(row.clone());
            }
        } else {
            fast_les.push(row.clone());
        }
    }
    if !lia_unsat_dense(fast_eqs, fast_les, num_vars) {
        return None;
    }

    let base_len = dense_facts.len();
    let mut cuts: Vec<CutNode> = Vec::new();
    let one = BigInt::one();
    let neg_one = BigInt::from_i128(-1);

    let mut eqs: Vec<(DenseRow, Comb)> = Vec::new();
    let mut les: Vec<(DenseRow, Comb)> = Vec::new();
    for (i, (is_eq, row)) in dense_facts.iter().enumerate() {
        if *is_eq {
            eqs.push((row.clone(), comb_unit(i)));
        } else {
            les.push((row.clone(), comb_unit(i)));
        }
    }

    // Phase 1: Gaussian elimination of unit-coefficient equalities + GCD divisibility
    loop {
        let mut chosen: Option<(usize, u32, bool /*is_pos_one*/, DenseRow, Comb)> = None;
        for (idx, (eq, comb)) in eqs.iter_mut().enumerate() {
            if eq.terms.is_empty() {
                if !eq.constant.is_zero() {
                    return Some(finalize_proof(base_len, &cuts, comb, None));
                }
                continue;
            }
            let mut g = BigInt::zero();
            for (_, c) in &eq.terms {
                g = g.gcd(c);
                if g.is_one() {
                    break;
                }
            }
            if g > one {
                let Some(c_div) = eq.constant.div_exact(&g) else {
                    return Some(finalize_proof(base_len, &cuts, comb, Some(g)));
                };
                let cut_id = base_len + cuts.len();
                cuts.push(CutNode { terms: comb.clone(), g: g.clone(), is_eq: true });
                for (_, c) in &mut eq.terms {
                    *c = c.div_exact(&g).unwrap();
                }
                eq.constant = c_div;
                *comb = comb_unit(cut_id);
            }
            if let Some(pos) = eq.terms.iter().position(|(_, c)| c.is_one() || c.is_neg_one()) {
                let (var, ref c) = eq.terms[pos];
                let piv_is_pos = c.is_one();
                let mut rest_terms = Vec::with_capacity(eq.terms.len().saturating_sub(1));
                for (j, (id, coeff)) in eq.terms.iter().enumerate() {
                    if j != pos {
                        rest_terms.push((*id, if piv_is_pos { coeff.neg_val() } else { coeff.clone() }));
                    }
                }
                let repl = DenseRow {
                    terms: rest_terms,
                    constant: if piv_is_pos { eq.constant.neg_val() } else { eq.constant.clone() },
                };
                chosen = Some((idx, var, piv_is_pos, repl, comb.clone()));
                break;
            }
        }
        let Some((idx, var, piv_is_pos, repl, piv_comb)) = chosen else {
            break;
        };
        eqs.swap_remove(idx);
        for (e, comb) in &mut eqs {
            if let Some((cv, next)) = e.subst_var(var, &repl) {
                let mult = if piv_is_pos { cv.neg_val() } else { cv };
                *e = next;
                *comb = comb_add_scaled(comb, &one, &piv_comb, &mult);
            }
        }
        for (l, comb) in &mut les {
            if let Some((cv, next)) = l.subst_var(var, &repl) {
                let mult = if piv_is_pos { cv.neg_val() } else { cv };
                *l = next;
                *comb = comb_add_scaled(comb, &one, &piv_comb, &mult);
            }
        }
    }

    // Small-domain integer split on remaining non-unit equalities
    if !eqs.is_empty() {
        let mut lo_vec: Vec<Option<BigInt>> = vec![None; num_vars];
        let mut hi_vec: Vec<Option<BigInt>> = vec![None; num_vars];
        for (l, _) in &les {
            if l.terms.len() == 1 {
                let (a, ref c) = l.terms[0];
                let ai = a as usize;
                if c.is_pos() {
                    let ub = l.constant.neg_val().div_floor_pos(c);
                    match &mut hi_vec[ai] {
                        Some(v) if ub < *v => *v = ub,
                        None => hi_vec[ai] = Some(ub),
                        _ => {}
                    }
                } else if c.is_neg() {
                    let ac = c.neg_val();
                    let lb = l.constant.div_ceil_pos(&ac);
                    match &mut lo_vec[ai] {
                        Some(v) if lb > *v => *v = lb,
                        None => lo_vec[ai] = Some(lb),
                        _ => {}
                    }
                }
            }
        }
        let max_span = BigInt::from_i128(4);
        let mut split_var: Option<(u32, BigInt, BigInt)> = None;
        'find_split: for (eq, _) in &eqs {
            for &(a, _) in &eq.terms {
                let ai = a as usize;
                if let (Some(lo), Some(hi)) = (&lo_vec[ai], &hi_vec[ai]) {
                    if lo <= hi && hi.sub(lo) <= max_span {
                        split_var = Some((a, lo.clone(), hi.clone()));
                        break 'find_split;
                    }
                }
            }
        }
        if let Some((var, lo, hi)) = split_var {
            let mut lo_facts = dense_facts.to_vec();
            lo_facts.push((
                false,
                DenseRow {
                    terms: vec![(var, BigInt::one())],
                    constant: lo.sub(&one).neg_val(),
                },
            ));
            let mut hi_facts = dense_facts.to_vec();
            hi_facts.push((
                false,
                DenseRow {
                    terms: vec![(var, neg_one.clone())],
                    constant: hi.add(&one),
                },
            ));
            if let (Some(lo_pf), Some(hi_pf)) = (
                lia_unsat_traced_dense(&lo_facts, id_to_atom),
                lia_unsat_traced_dense(&hi_facts, id_to_atom),
            ) {
                let mut cases = Vec::new();
                let mut all_ok = true;
                let mut val = lo.clone();
                while val <= hi {
                    let mut sub_facts = dense_facts.to_vec();
                    sub_facts.push((
                        true,
                        DenseRow {
                            terms: vec![(var, BigInt::one())],
                            constant: val.neg_val(),
                        },
                    ));
                    if let Some(sub_pf) = lia_unsat_traced_dense(&sub_facts, id_to_atom) {
                        cases.push(sub_pf);
                    } else {
                        all_ok = false;
                        break;
                    }
                    val = val.add(&one);
                }
                if all_ok {
                    return Some(LiaProof::IntSplit {
                        var: atom_to_term(id_to_atom[var as usize]),
                        lo: lo.to_decimal(),
                        hi: hi.to_decimal(),
                        lo_proof: Box::new(lo_pf),
                        hi_proof: Box::new(hi_pf),
                        cases,
                    });
                }
            }
        }
    }

    // Convert remaining non-unit equalities into `e <= 0` and `-e <= 0`
    for (eq, comb) in eqs {
        if eq.terms.is_empty() {
            if !eq.constant.is_zero() {
                return Some(finalize_proof(base_len, &cuts, &comb, None));
            }
            continue;
        }
        let neg_eq = eq.neg();
        let neg_comb = comb_scale(&comb, &neg_one);
        les.push((eq, comb));
        les.push((neg_eq, neg_comb));
    }

    // Helper: normalize `l <= 0` via GCD cut, tracking `cuts`
    let normalize_traced = |mut l: DenseRow, comb: Comb, cuts: &mut Vec<CutNode>| -> Result<Option<(DenseRow, Comb)>, LiaProof> {
        if l.terms.is_empty() {
            if l.constant.is_pos() {
                return Err(finalize_proof(base_len, cuts, &comb, None));
            }
            return Ok(None);
        }
        let mut g = BigInt::zero();
        for (_, c) in &l.terms {
            g = g.gcd(c);
            if g.is_one() {
                return Ok(Some((l, comb)));
            }
        }
        if g <= one {
            return Ok(Some((l, comb)));
        }
        let cut_id = base_len + cuts.len();
        cuts.push(CutNode { terms: comb, g: g.clone(), is_eq: false });
        for (_, c) in &mut l.terms {
            *c = c.div_exact(&g).unwrap();
        }
        l.constant = l.constant.div_ceil_pos(&g);
        Ok(Some((l, comb_unit(cut_id))))
    };

    // Phase 2: Normalize all inequalities with GCD cuts (deterministic Vec + FastSet dedup)
    let mut norm_les: Vec<(DenseRow, Comb)> = Vec::with_capacity(les.len());
    let mut seen: FastSet<DenseRow> = FastSet::with_capacity_and_hasher(les.len(), FastBuild);
    for (l, comb) in les {
        match normalize_traced(l, comb, &mut cuts) {
            Err(proof) => return Some(proof),
            Ok(Some((nl, ncomb))) => {
                if seen.insert(nl.clone()) {
                    norm_les.push((nl, ncomb));
                }
            }
            Ok(None) => {}
        }
    }

    // Phase 3: Fourier-Motzkin elimination tracking exact linear combinations
    let mut counts: Vec<(usize, usize)> = vec![(0, 0); num_vars];
    loop {
        if norm_les.is_empty() {
            return None;
        }
        counts.fill((0, 0));
        for (l, _) in &norm_les {
            for (a, c) in &l.terms {
                let entry = &mut counts[*a as usize];
                if c.is_pos() {
                    entry.0 += 1;
                } else if c.is_neg() {
                    entry.1 += 1;
                }
            }
        }
        let mut has_pure = false;
        let mut best_var: Option<(u32, usize)> = None;
        for (vi, &(p, n)) in counts.iter().enumerate() {
            if p == 0 && n == 0 {
                continue;
            }
            if p == 0 || n == 0 {
                has_pure = true;
            } else {
                let prod = p.saturating_mul(n);
                if best_var.is_none_or(|(_, bp)| prod < bp) {
                    best_var = Some((vi as u32, prod));
                }
            }
        }
        if has_pure {
            norm_les.retain(|(l, _)| {
                !l.terms.iter().any(|&(a, _)| {
                    let (p, n) = counts[a as usize];
                    (p == 0) ^ (n == 0)
                })
            });
            continue;
        }
        let (best_var, _) = best_var?;

        let mut pos: Vec<(BigInt, DenseRow, Comb)> = Vec::new();
        let mut neg: Vec<(BigInt, DenseRow, Comb)> = Vec::new();
        let mut rest: Vec<(DenseRow, Comb)> = Vec::with_capacity(norm_les.len());
        let mut rest_seen: FastSet<DenseRow> = FastSet::with_capacity_and_hasher(norm_les.len(), FastBuild);
        for (l, comb) in norm_les {
            match l.get(best_var).cloned() {
                Some(c) if c.is_pos() => pos.push((c, l, comb)),
                Some(c) if c.is_neg() => neg.push((c.neg_val(), l, comb)),
                _ => {
                    if rest_seen.insert(l.clone()) {
                        rest.push((l, comb));
                    }
                }
            }
        }

        for (cp, lp, cp_comb) in &pos {
            for (cn, ln, cn_comb) in &neg {
                let m = cp.lcm(cn);
                if m.is_zero() {
                    continue;
                }
                let sp = m.div_exact(cp).unwrap();
                let sn = m.div_exact(cn).unwrap();
                let combined = DenseRow::add_scaled(lp, &sp, ln, &sn);
                let comb_new = comb_add_scaled(cp_comb, &sp, cn_comb, &sn);
                match normalize_traced(combined, comb_new, &mut cuts) {
                    Err(proof) => return Some(proof),
                    Ok(Some((nl, ncomb))) => {
                        if rest_seen.insert(nl.clone()) {
                            rest.push((nl, ncomb));
                            if rest.len() > MAX_FM_CONSTRAINTS {
                                return None;
                            }
                        }
                    }
                    Ok(None) => {}
                }
            }
        }
        norm_les = rest;
    }
}

/// Proof-producing exact LIA refuter on borrowed `(is_eq, &LinExpr)` slices with zero `LinExpr`/`Atom` clones.
pub(crate) fn lia_unsat_traced_refs(facts: &[(bool, &LinExpr)]) -> Option<LiaProof> {
    let mut intern: FastMap<&Atom, u32> = FastMap::with_hasher(FastBuild);
    let mut id_to_atom: Vec<&Atom> = Vec::new();
    let mut dense_facts: Vec<(bool, DenseRow)> = Vec::with_capacity(facts.len());
    for &(is_eq, e) in facts {
        dense_facts.push((is_eq, DenseRow::from_lin(e, &mut intern, &mut id_to_atom)));
    }
    lia_unsat_traced_dense(&dense_facts, &id_to_atom)
}

/// Proof-producing exact LIA refuter matching `omega::lia_unsat`:
/// Operates directly on unified `facts: &[(bool /*is_eq*/, LinExpr)]` so every `LiaProof` index
/// matches `facts[idx]` 1-to-1 with zero index remapping (even across interleaved `TheoryAxiom`s
/// and `IntSplit` extensions!).
pub(crate) fn lia_unsat_traced(facts: &[(bool, LinExpr)]) -> Option<LiaProof> {
    let mut intern: FastMap<&Atom, u32> = FastMap::with_hasher(FastBuild);
    let mut id_to_atom: Vec<&Atom> = Vec::new();
    let mut dense_facts: Vec<(bool, DenseRow)> = Vec::with_capacity(facts.len());
    for (is_eq, e) in facts {
        dense_facts.push((*is_eq, DenseRow::from_lin(e, &mut intern, &mut id_to_atom)));
    }
    lia_unsat_traced_dense(&dense_facts, &id_to_atom)
}
