use crate::bigint::BigInt;
use crate::logic::{Formula, Term};
use crate::omega::{
    collect_atoms_in_lin, eval_formula_fast_under_bounds, find_explicit_bounds,
    simplify_formula_basic, term_to_lin, Atom, DenseRow, FastBuild, FastMap, LinExpr,
};
use crate::trace::{
    lia_unsat_traced, lia_unsat_traced_dense, lia_unsat_traced_refs, LiaProof, RefuteNode,
};
use std::collections::{BTreeMap, BTreeSet};

/// Deterministic in-order flattening of active formulas (MUST match `flint-check-proof`!).
pub(super) fn flatten_formulas(items: &[Formula], out: &mut Vec<Formula>) {
    for cur in items {
        let s = simplify_formula_basic(cur);
        match s {
            Formula::True => {}
            Formula::And(sub) => flatten_formulas(&sub, out),
            Formula::Implies(a, b) => {
                let expanded = Formula::or(vec![
                    simplify_formula_basic(&Formula::not(*a)),
                    simplify_formula_basic(&b),
                ]);
                flatten_formulas(&[expanded], out);
            }
            other => out.push(other),
        }
    }
}

pub(super) fn remap_lia_proof(pf: LiaProof, orig_map: &[usize], full_len: usize) -> LiaProof {
    let map_idx = |i: usize| -> usize {
        if i < orig_map.len() {
            orig_map[i]
        } else {
            full_len + (i - orig_map.len())
        }
    };
    let map_terms = |terms: Vec<(usize, String)>| -> Vec<(usize, String)> {
        terms.into_iter().map(|(i, c)| (map_idx(i), c)).collect()
    };
    match pf {
        LiaProof::Farkas { terms } => LiaProof::Farkas { terms: map_terms(terms) },
        LiaProof::EqGcd { terms, g } => LiaProof::EqGcd { terms: map_terms(terms), g },
        LiaProof::CutStep { terms, g, is_eq, sub } => LiaProof::CutStep {
            terms: map_terms(terms),
            g,
            is_eq,
            sub: Box::new(remap_lia_proof(*sub, orig_map, full_len)),
        },
        LiaProof::IntSplit { var, lo, hi, lo_proof, hi_proof, cases } => LiaProof::IntSplit {
            var,
            lo,
            hi,
            lo_proof: Box::new(remap_lia_proof(*lo_proof, orig_map, full_len)),
            hi_proof: Box::new(remap_lia_proof(*hi_proof, orig_map, full_len)),
            cases: cases
                .into_iter()
                .map(|c| remap_lia_proof(c, orig_map, full_len))
                .collect(),
        },
    }
}

pub(super) fn lia_unsat_traced_with_query(
    facts: &[(bool, LinExpr)],
    query_is_eq: bool,
    query: LinExpr,
) -> Option<LiaProof> {
    let full_len = facts.len() + 1;
    if query.coeffs.is_empty() {
        let comp = [(query_is_eq, &query)];
        let pf = lia_unsat_traced_refs(&comp)?;
        return Some(remap_lia_proof(pf, &[facts.len()], full_len));
    }
    let mut intern: FastMap<&Atom, u32> = FastMap::with_hasher(FastBuild);
    let mut id_to_atom: Vec<&Atom> = Vec::new();
    let q_row = DenseRow::from_lin(&query, &mut intern, &mut id_to_atom);
    let mut used = vec![false; facts.len()];
    let mut dense_comp: Vec<(bool, DenseRow)> = Vec::new();
    let mut orig_map: Vec<usize> = Vec::new();
    loop {
        let prev_n = id_to_atom.len();
        let mut added = false;
        for (i, (is_eq, f)) in facts.iter().enumerate() {
            if !used[i] && f.coeffs.keys().any(|k| intern.contains_key(k)) {
                used[i] = true;
                dense_comp.push((*is_eq, DenseRow::from_lin(f, &mut intern, &mut id_to_atom)));
                orig_map.push(i);
                added = true;
            }
        }
        if !added || id_to_atom.len() == prev_n {
            break;
        }
    }
    dense_comp.push((query_is_eq, q_row));
    orig_map.push(facts.len());
    let pf = lia_unsat_traced_dense(&dense_comp, &id_to_atom)?;
    Some(remap_lia_proof(pf, &orig_map, full_len))
}

pub(super) fn proves_le_p(facts: &[(bool, LinExpr)], a: &LinExpr, b: &LinExpr) -> Option<LiaProof> {
    // Prove `a <= b` by refuting `b + 1 <= a` i.e. `b - a + 1 <= 0`
    let diff = a.sub(b);
    if !diff.coeffs.is_empty() {
        for (i, (is_eq, f)) in facts.iter().enumerate() {
            if f.coeffs == diff.coeffs && f.constant >= diff.constant {
                return Some(LiaProof::Farkas {
                    terms: vec![(i, "1".to_string()), (facts.len(), "1".to_string())],
                });
            }
            if *is_eq && f.coeffs.len() == diff.coeffs.len() && f.constant.neg_val() >= diff.constant
                && f.coeffs.iter().zip(diff.coeffs.iter()).all(|((ka, ca), (kb, cb))| ka == kb && ca.add(cb).is_zero())
            {
                return Some(LiaProof::Farkas {
                    terms: vec![(i, "-1".to_string()), (facts.len(), "1".to_string())],
                });
            }
        }
    }
    let mut query = diff.neg();
    query.constant = query.constant.add(&BigInt::one());
    lia_unsat_traced_with_query(facts, false, query)
}

pub(super) fn proves_lt_p(facts: &[(bool, LinExpr)], a: &LinExpr, b: &LinExpr) -> Option<LiaProof> {
    // Prove `a < b` by refuting `b <= a` i.e. `b - a <= 0`
    let diff = a.sub(b).add(&LinExpr::from_const(1));
    if !diff.coeffs.is_empty() {
        for (i, (is_eq, f)) in facts.iter().enumerate() {
            if f.coeffs == diff.coeffs && f.constant >= diff.constant {
                return Some(LiaProof::Farkas {
                    terms: vec![(i, "1".to_string()), (facts.len(), "1".to_string())],
                });
            }
            if *is_eq && f.coeffs.len() == diff.coeffs.len() && f.constant.neg_val() >= diff.constant
                && f.coeffs.iter().zip(diff.coeffs.iter()).all(|((ka, ca), (kb, cb))| ka == kb && ca.add(cb).is_zero())
            {
                return Some(LiaProof::Farkas {
                    terms: vec![(i, "-1".to_string()), (facts.len(), "1".to_string())],
                });
            }
        }
    }
    let query = b.sub(a);
    lia_unsat_traced_with_query(facts, false, query)
}

pub(super) fn proves_eq_p(facts: &[(bool, LinExpr)], a: &LinExpr, b: &LinExpr) -> Option<(LiaProof, LiaProof)> {
    let p1 = proves_le_p(facts, a, b)?;
    let p2 = proves_le_p(facts, b, a)?;
    Some((p1, p2))
}

pub(super) fn proves_const_p(facts: &[(bool, LinExpr)], expr: &LinExpr) -> Option<(BigInt, LiaProof, LiaProof)> {
    if let Some(c) = expr.is_const() {
        let (p1, p2) = proves_eq_p(facts, expr, &LinExpr::from_big(c.clone()))?;
        return Some((c.clone(), p1, p2));
    }
    let mut cands: BTreeSet<BigInt> = BTreeSet::new();
    let mut touched_by_eq = false;
    for (is_eq, f) in facts {
        if *is_eq {
            if !touched_by_eq && f.coeffs.keys().any(|k| expr.coeffs.contains_key(k)) {
                touched_by_eq = true;
            }
            if f.coeffs == expr.coeffs {
                cands.insert(expr.constant.sub(&f.constant));
            } else if f.coeffs.len() == 1 && expr.coeffs.len() == 1 {
                let (a1, c1) = f.coeffs.iter().next().unwrap();
                let (a2, c2) = expr.coeffs.iter().next().unwrap();
                if a1 == a2 {
                    if let Some(q) = f.constant.neg_val().div_exact(c1) {
                        cands.insert(q.mul(c2).add(&expr.constant));
                    }
                }
            }
        }
    }
    if touched_by_eq {
        cands.insert(BigInt::zero());
    }
    let les_only: Vec<LinExpr> = facts.iter().filter(|(eq, _)| !*eq).map(|(_, l)| l.clone()).collect();
    if let Some(ub) = crate::omega::find_explicit_upper_bound(&les_only, expr) {
        if let Some(u) = ub.to_i128() {
            if (0..=16).contains(&u) {
                cands.insert(ub);
            }
        }
    }
    for k in cands {
        if let Some((p1, p2)) = proves_eq_p(facts, expr, &LinExpr::from_big(k.clone())) {
            return Some((k, p1, p2));
        }
    }
    None
}

pub(super) fn find_ub_in_facts(facts: &[(bool, LinExpr)], expr: &LinExpr) -> Option<BigInt> {
    find_bounds_in_facts(facts, expr).1
}

pub(super) fn find_bounds_in_facts(facts: &[(bool, LinExpr)], expr: &LinExpr) -> (Option<BigInt>, Option<BigInt>) {
    let mut eqs = Vec::new();
    let mut les = Vec::new();
    for (is_eq, l) in facts {
        if *is_eq {
            eqs.push(l.clone());
        } else {
            les.push(l.clone());
        }
    }
    find_explicit_bounds(&eqs, &les, expr)
}

pub(super) fn eval_ite_cond_traced(
    cond: &Formula,
    facts: &[(bool, LinExpr)],
) -> Option<(bool, RefuteNode)> {
    let has_opaque = |lin: &LinExpr| -> bool {
        lin.coeffs
            .keys()
            .any(|k| matches!(k, Atom::Select { .. } | Atom::RangeCount { .. } | Atom::RangeProd { .. }))
    };
    let s = simplify_formula_basic(cond);
    match &s {
        Formula::True => Some((true, RefuteNode::FalseLeaf)),
        Formula::False => Some((false, RefuteNode::FalseLeaf)),
        Formula::Not(inner) => eval_ite_cond_traced(inner, facts).map(|(b, n)| (!b, n)),
        Formula::And(fs) => {
            // If any conjunct is provably false -> whole And is false (refute And by refuting that conjunct).
            // Note: when checking `And(fs)` as an assumption, flattening adds `fs[0], fs[1], ...` in order,
            // so `fs[i]` sits after `fs[0..i]` in `facts`!
            let mut true_branches = Vec::new();
            let mut all_true = true;
            let mut facts_with_prefix = facts.to_vec();
            for f in fs {
                // First check if `f` is provably false under `facts_with_prefix` (where `fs[0..i]` are present)
                let f_simp = simplify_formula_basic(f);
                if let Some((false, pf)) = eval_ite_cond_traced(&f_simp, &facts_with_prefix) {
                    return Some((false, pf));
                }
                // Check if `f` is provably true under `facts` (for the `Not(And(fs))` CaseOr branch)
                match eval_ite_cond_traced(&f_simp, facts) {
                    Some((true, pf)) => true_branches.push(pf),
                    _ => all_true = false,
                }
                // Append `f_simp` to `facts_with_prefix` in the exact order `flatten_formulas` would
                let mut f_flat = Vec::new();
                flatten_formulas(&[f_simp], &mut f_flat);
                for ff in &f_flat {
                    match ff {
                        Formula::Eq(a, b) => facts_with_prefix.push((true, term_to_lin(a).sub(&term_to_lin(b)))),
                        Formula::Le(a, b) => facts_with_prefix.push((false, term_to_lin(a).sub(&term_to_lin(b)))),
                        Formula::Lt(a, b) => facts_with_prefix.push((false, term_to_lin(a).sub(&term_to_lin(b)).add(&LinExpr::from_const(1)))),
                        Formula::Ge(a, b) => facts_with_prefix.push((false, term_to_lin(b).sub(&term_to_lin(a)))),
                        Formula::Gt(a, b) => facts_with_prefix.push((false, term_to_lin(b).sub(&term_to_lin(a)).add(&LinExpr::from_const(1)))),
                        _ => {}
                    }
                }
            }
            if all_true {
                let neg_or = simplify_formula_basic(&Formula::not(s.clone()));
                if let Formula::Or(_) = &neg_or {
                    return Some((
                        true,
                        RefuteNode::CaseOr {
                            axioms: Vec::new(),
                            or_formula: neg_or,
                            branches: true_branches,
                        },
                    ));
                } else if true_branches.len() == 1 {
                    return Some((true, true_branches.pop().unwrap()));
                }
            }
            None
        }
        Formula::Eq(ca, cb) => {
            let la = term_to_lin(ca);
            let lb = term_to_lin(cb);
            let diff = la.sub(&lb);
            if let Some(c) = diff.is_const() {
                return Some((c.is_zero(), RefuteNode::FalseLeaf));
            }
            if has_opaque(&diff) {
                return None;
            }
            if let Some((p_le, p_ge)) = proves_eq_p(facts, &la, &lb) {
                // Refuting `Not(Eq(ca, cb))` = `Ne(ca, cb)` via NeRefute!
                return Some((
                    true,
                    RefuteNode::NeRefute {
                        axioms: Vec::new(),
                        x: ca.clone(),
                        y: cb.clone(),
                        lt_proof: p_ge, // refutes ca < cb (i.e. cb >= ca+1 -> proves cb <= ca!)
                        gt_proof: p_le, // refutes ca > cb (i.e. ca >= cb+1 -> proves ca <= cb!)
                    },
                ));
            }
            let mut eq_test = facts.to_vec();
            eq_test.push((true, diff));
            if let Some(pf) = lia_unsat_traced(&eq_test) {
                return Some((false, RefuteNode::LiaLeaf { axioms: Vec::new(), lia: pf }));
            }
            None
        }
        Formula::Le(ca, cb) => {
            let la = term_to_lin(ca);
            let lb = term_to_lin(cb);
            let diff = la.sub(&lb);
            if let Some(c) = diff.is_const() {
                return Some((!c.is_pos(), RefuteNode::FalseLeaf));
            }
            if has_opaque(&diff) {
                return None;
            }
            if let Some(pf) = proves_le_p(facts, &la, &lb) {
                return Some((true, RefuteNode::LiaLeaf { axioms: Vec::new(), lia: pf }));
            }
            if let Some(pf) = proves_lt_p(facts, &lb, &la) {
                return Some((false, RefuteNode::LiaLeaf { axioms: Vec::new(), lia: pf }));
            }
            None
        }
        Formula::Lt(ca, cb) => {
            let la = term_to_lin(ca);
            let lb = term_to_lin(cb);
            let diff = la.sub(&lb);
            if let Some(c) = diff.is_const() {
                return Some((c.is_neg(), RefuteNode::FalseLeaf));
            }
            if has_opaque(&diff) {
                return None;
            }
            if let Some(pf) = proves_lt_p(facts, &la, &lb) {
                return Some((true, RefuteNode::LiaLeaf { axioms: Vec::new(), lia: pf }));
            }
            if let Some(pf) = proves_le_p(facts, &lb, &la) {
                return Some((false, RefuteNode::LiaLeaf { axioms: Vec::new(), lia: pf }));
            }
            None
        }
        Formula::Ge(ca, cb) => eval_ite_cond_traced(&Formula::Le(cb.clone(), ca.clone()), facts),
        Formula::Gt(ca, cb) => eval_ite_cond_traced(&Formula::Lt(cb.clone(), ca.clone()), facts),
        _ => None,
    }
}

pub(super) fn split_facts_eq_le(facts: &[(bool, LinExpr)]) -> (Vec<LinExpr>, Vec<LinExpr>) {
    let mut eqs = Vec::new();
    let mut les = Vec::new();
    for (is_eq, l) in facts {
        if *is_eq {
            eqs.push(l.clone());
        } else {
            les.push(l.clone());
        }
    }
    (eqs, les)
}

/// Prove that a single disjunct `f` is FALSE under `facts`, ONLY when a fast pre-check
/// already confirmed `f` is false (so zero BigInt Farkas work is wasted on undetermined/true disjuncts!).
/// Supports atomic formulas, `Not`, and `And(fs)` (by refuting any single flattened conjunct at its exact index).
pub(super) fn refute_false_disjunct_traced(
    facts: &[(bool, LinExpr)],
    subst: &[(Atom, LinExpr)],
    bounds: &BTreeMap<Atom, (Option<BigInt>, Option<BigInt>)>,
    f: &Formula,
) -> Option<RefuteNode> {
    let s = simplify_formula_basic(f);
    match &s {
        Formula::False => Some(RefuteNode::FalseLeaf),
        Formula::Eq(a, b) => {
            let la = term_to_lin(a);
            let lb = term_to_lin(b);
            let pf = lia_unsat_traced_with_query(facts, true, la.sub(&lb))?;
            Some(RefuteNode::LiaLeaf { axioms: Vec::new(), lia: pf })
        }
        Formula::Ne(a, b) => {
            let la = term_to_lin(a);
            let lb = term_to_lin(b);
            let (p_le, p_ge) = proves_eq_p(facts, &la, &lb)?;
            Some(RefuteNode::NeRefute {
                axioms: Vec::new(),
                x: a.clone(),
                y: b.clone(),
                lt_proof: p_ge,
                gt_proof: p_le,
            })
        }
        Formula::Le(a, b) => {
            let la = term_to_lin(a);
            let lb = term_to_lin(b);
            let pf = proves_lt_p(facts, &lb, &la)?;
            Some(RefuteNode::LiaLeaf { axioms: Vec::new(), lia: pf })
        }
        Formula::Lt(a, b) => {
            let la = term_to_lin(a);
            let lb = term_to_lin(b);
            let pf = proves_le_p(facts, &lb, &la)?;
            Some(RefuteNode::LiaLeaf { axioms: Vec::new(), lia: pf })
        }
        Formula::Ge(a, b) => {
            refute_false_disjunct_traced(facts, subst, bounds, &Formula::Le(b.clone(), a.clone()))
        }
        Formula::Gt(a, b) => {
            refute_false_disjunct_traced(facts, subst, bounds, &Formula::Lt(b.clone(), a.clone()))
        }
        Formula::And(_) => {
            // Mirror `flint-check-proof`'s exact flattening of `CaseOr` branch `s`, and ONLY
            // invoke BigInt Farkas on the conjunct already known false in O(1) under `(subst, bounds)`!
            let mut d_flat = Vec::new();
            flatten_formulas(std::slice::from_ref(&s), &mut d_flat);
            if d_flat.contains(&Formula::False) {
                return Some(RefuteNode::FalseLeaf);
            }
            let base_len = facts.len();
            let total_d_facts: usize = d_flat
                .iter()
                .filter(|item| {
                    matches!(
                        item,
                        Formula::Eq(_, _)
                            | Formula::Le(_, _)
                            | Formula::Lt(_, _)
                            | Formula::Ge(_, _)
                            | Formula::Gt(_, _)
                    )
                })
                .count();
            let mut offset = 0usize;
            for item in &d_flat {
                let is_known_false =
                    eval_formula_fast_under_bounds(subst, bounds, item) == Some(false);
                match item {
                    Formula::Eq(a, b) => {
                        if is_known_false {
                            let q = term_to_lin(a).sub(&term_to_lin(b));
                            if let Some(pf) = lia_unsat_traced_with_query(facts, true, q) {
                                let remapped = remap_query_in_block(
                                    pf,
                                    base_len,
                                    base_len + offset,
                                    base_len + total_d_facts,
                                );
                                return Some(RefuteNode::LiaLeaf { axioms: Vec::new(), lia: remapped });
                            }
                        }
                        offset += 1;
                    }
                    Formula::Le(a, b) => {
                        if is_known_false {
                            let q = term_to_lin(a).sub(&term_to_lin(b));
                            if let Some(pf) = lia_unsat_traced_with_query(facts, false, q) {
                                let remapped = remap_query_in_block(
                                    pf,
                                    base_len,
                                    base_len + offset,
                                    base_len + total_d_facts,
                                );
                                return Some(RefuteNode::LiaLeaf { axioms: Vec::new(), lia: remapped });
                            }
                        }
                        offset += 1;
                    }
                    Formula::Lt(a, b) => {
                        if is_known_false {
                            let q = term_to_lin(a).sub(&term_to_lin(b)).add(&LinExpr::from_const(1));
                            if let Some(pf) = lia_unsat_traced_with_query(facts, false, q) {
                                let remapped = remap_query_in_block(
                                    pf,
                                    base_len,
                                    base_len + offset,
                                    base_len + total_d_facts,
                                );
                                return Some(RefuteNode::LiaLeaf { axioms: Vec::new(), lia: remapped });
                            }
                        }
                        offset += 1;
                    }
                    Formula::Ge(a, b) => {
                        if is_known_false {
                            let q = term_to_lin(b).sub(&term_to_lin(a));
                            if let Some(pf) = lia_unsat_traced_with_query(facts, false, q) {
                                let remapped = remap_query_in_block(
                                    pf,
                                    base_len,
                                    base_len + offset,
                                    base_len + total_d_facts,
                                );
                                return Some(RefuteNode::LiaLeaf { axioms: Vec::new(), lia: remapped });
                            }
                        }
                        offset += 1;
                    }
                    Formula::Gt(a, b) => {
                        if is_known_false {
                            let q = term_to_lin(b).sub(&term_to_lin(a)).add(&LinExpr::from_const(1));
                            if let Some(pf) = lia_unsat_traced_with_query(facts, false, q) {
                                let remapped = remap_query_in_block(
                                    pf,
                                    base_len,
                                    base_len + offset,
                                    base_len + total_d_facts,
                                );
                                return Some(RefuteNode::LiaLeaf { axioms: Vec::new(), lia: remapped });
                            }
                        }
                        offset += 1;
                    }
                    Formula::Ne(a, b) => {
                        if is_known_false {
                            let la = term_to_lin(a);
                            let lb = term_to_lin(b);
                            if let Some((p_le, p_ge)) = proves_eq_p(facts, &la, &lb) {
                                let shift = |pf: LiaProof| -> LiaProof {
                                    remap_shift_tail(pf, base_len, total_d_facts)
                                };
                                return Some(RefuteNode::NeRefute {
                                    axioms: Vec::new(),
                                    x: a.clone(),
                                    y: b.clone(),
                                    lt_proof: shift(p_ge),
                                    gt_proof: shift(p_le),
                                });
                            }
                        }
                    }
                    _ => {}
                }
            }
            None
        }
        _ => None,
    }
}

/// Remaps a single-query `LiaProof` (where facts are `0..base_len`, query is at `base_len`,
/// and any CutStep/IntSplit facts start at `base_len + 1`) into a branch where facts are
/// `0..base_len`, the conjunct block occupies `base_len..block_end` with the query at `to_idx`,
/// and CutStep/IntSplit facts start at `block_end`.
fn remap_query_in_block(pf: LiaProof, base_len: usize, to_idx: usize, block_end: usize) -> LiaProof {
    if to_idx == base_len && block_end == base_len + 1 {
        return pf;
    }
    let map_terms = |terms: Vec<(usize, String)>| -> Vec<(usize, String)> {
        terms
            .into_iter()
            .map(|(i, c)| {
                let ni = if i < base_len {
                    i
                } else if i == base_len {
                    to_idx
                } else {
                    block_end + (i - (base_len + 1))
                };
                (ni, c)
            })
            .collect()
    };
    match pf {
        LiaProof::Farkas { terms } => LiaProof::Farkas { terms: map_terms(terms) },
        LiaProof::EqGcd { terms, g } => LiaProof::EqGcd { terms: map_terms(terms), g },
        LiaProof::CutStep { terms, g, is_eq, sub } => LiaProof::CutStep {
            terms: map_terms(terms),
            g,
            is_eq,
            sub: Box::new(remap_query_in_block(*sub, base_len, to_idx, block_end)),
        },
        LiaProof::IntSplit { var, lo, hi, lo_proof, hi_proof, cases } => LiaProof::IntSplit {
            var,
            lo,
            hi,
            lo_proof: Box::new(remap_query_in_block(*lo_proof, base_len, to_idx, block_end)),
            hi_proof: Box::new(remap_query_in_block(*hi_proof, base_len, to_idx, block_end)),
            cases: cases
                .into_iter()
                .map(|c| remap_query_in_block(c, base_len, to_idx, block_end))
                .collect(),
        },
    }
}

/// Shifts all fact indices `>= base_len` upward by `delta` (for `NeRefute` proofs generated
/// against `facts[..base_len]` inside a branch with `delta` additional linear conjuncts).
fn remap_shift_tail(pf: LiaProof, base_len: usize, delta: usize) -> LiaProof {
    if delta == 0 {
        return pf;
    }
    let map_terms = |terms: Vec<(usize, String)>| -> Vec<(usize, String)> {
        terms
            .into_iter()
            .map(|(i, c)| (if i >= base_len { i + delta } else { i }, c))
            .collect()
    };
    match pf {
        LiaProof::Farkas { terms } => LiaProof::Farkas { terms: map_terms(terms) },
        LiaProof::EqGcd { terms, g } => LiaProof::EqGcd { terms: map_terms(terms), g },
        LiaProof::CutStep { terms, g, is_eq, sub } => LiaProof::CutStep {
            terms: map_terms(terms),
            g,
            is_eq,
            sub: Box::new(remap_shift_tail(*sub, base_len, delta)),
        },
        LiaProof::IntSplit { var, lo, hi, lo_proof, hi_proof, cases } => LiaProof::IntSplit {
            var,
            lo,
            hi,
            lo_proof: Box::new(remap_shift_tail(*lo_proof, base_len, delta)),
            hi_proof: Box::new(remap_shift_tail(*hi_proof, base_len, delta)),
            cases: cases
                .into_iter()
                .map(|c| remap_shift_tail(c, base_len, delta))
                .collect(),
        },
    }
}

pub(super) fn eval_atomic_under_lia_traced(
    facts: &[(bool, LinExpr)],
    f: &Formula,
) -> Option<(bool, RefuteNode)> {
    match f {
        Formula::True => Some((true, RefuteNode::FalseLeaf)),
        Formula::False => Some((false, RefuteNode::FalseLeaf)),
        Formula::Eq(a, b) => {
            let la = term_to_lin(a);
            let lb = term_to_lin(b);
            if let Some((p_le, p_ge)) = proves_eq_p(facts, &la, &lb) {
                return Some((
                    true,
                    RefuteNode::NeRefute {
                        axioms: Vec::new(),
                        x: a.clone(),
                        y: b.clone(),
                        lt_proof: p_ge,
                        gt_proof: p_le,
                    },
                ));
            }
            if let Some(pf) = lia_unsat_traced_with_query(facts, true, la.sub(&lb)) {
                return Some((false, RefuteNode::LiaLeaf { axioms: Vec::new(), lia: pf }));
            }
            None
        }
        Formula::Ne(a, b) => {
            let la = term_to_lin(a);
            let lb = term_to_lin(b);
            if let Some((p_le, p_ge)) = proves_eq_p(facts, &la, &lb) {
                return Some((
                    false,
                    RefuteNode::NeRefute {
                        axioms: Vec::new(),
                        x: a.clone(),
                        y: b.clone(),
                        lt_proof: p_ge,
                        gt_proof: p_le,
                    },
                ));
            }
            if let Some(pf) = lia_unsat_traced_with_query(facts, true, la.sub(&lb)) {
                return Some((true, RefuteNode::LiaLeaf { axioms: Vec::new(), lia: pf }));
            }
            None
        }
        Formula::Le(a, b) => {
            let la = term_to_lin(a);
            let lb = term_to_lin(b);
            if let Some(pf) = proves_le_p(facts, &la, &lb) {
                return Some((true, RefuteNode::LiaLeaf { axioms: Vec::new(), lia: pf }));
            }
            if let Some(pf) = proves_lt_p(facts, &lb, &la) {
                return Some((false, RefuteNode::LiaLeaf { axioms: Vec::new(), lia: pf }));
            }
            None
        }
        Formula::Lt(a, b) => {
            let la = term_to_lin(a);
            let lb = term_to_lin(b);
            if let Some(pf) = proves_lt_p(facts, &la, &lb) {
                return Some((true, RefuteNode::LiaLeaf { axioms: Vec::new(), lia: pf }));
            }
            if let Some(pf) = proves_le_p(facts, &lb, &la) {
                return Some((false, RefuteNode::LiaLeaf { axioms: Vec::new(), lia: pf }));
            }
            None
        }
        Formula::Ge(a, b) => eval_atomic_under_lia_traced(facts, &Formula::Le(b.clone(), a.clone())),
        Formula::Gt(a, b) => eval_atomic_under_lia_traced(facts, &Formula::Lt(b.clone(), a.clone())),
        Formula::Not(inner) => eval_atomic_under_lia_traced(facts, inner).map(|(b, pf)| (!b, pf)),
        _ => None,
    }
}

pub(super) fn collect_atoms_from_facts(facts: &[(bool, LinExpr)], nes: &[(Term, Term)]) -> BTreeSet<Atom> {
    let mut out = BTreeSet::new();
    for (_, e) in facts {
        collect_atoms_in_lin(e, &mut out);
    }
    for (x, y) in nes {
        collect_atoms_in_lin(&term_to_lin(x), &mut out);
        collect_atoms_in_lin(&term_to_lin(y), &mut out);
    }
    out
}

pub(super) fn find_first_ite_in_facts(facts: &[(bool, LinExpr)]) -> Option<Atom> {
    for (_, e) in facts {
        for a in e.coeffs.keys() {
            if let Atom::Ite { then_lin, else_lin, .. } = a {
                let ite_lin = LinExpr::from_atom(a.clone());
                let d_then = ite_lin.sub(then_lin);
                let d_then_neg = then_lin.sub(&ite_lin);
                let d_else = ite_lin.sub(else_lin);
                let d_else_neg = else_lin.sub(&ite_lin);
                let resolved = facts.iter().any(|(is_eq, eq)| {
                    *is_eq
                        && (*eq == d_then
                            || *eq == d_then_neg
                            || *eq == d_else
                            || *eq == d_else_neg)
                });
                if !resolved {
                    return Some(a.clone());
                }
            }
        }
    }
    None
}
