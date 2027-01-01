use super::query::{
    eval_atomic_under_lia_traced, find_first_ite_in_facts, flatten_formulas, proves_eq_p,
    proves_le_p, proves_lt_p, refute_false_disjunct_traced, split_facts_eq_le,
};
use super::mul::refute_with_products_traced;
use super::theory::saturate_theory_traced;
use super::{TraceState, MAX_FORALL_INSTS};
use crate::logic::{Formula, Term};
use crate::omega::{order_to_split, MAX_ORDER_SPLITS};
use crate::omega::{
    atom_to_term, build_atom_const_bounds, collect_forall_candidates,
    collect_primary_forall_candidates, eval_atomic_under_reduced, eval_formula_fast_under_bounds,
    is_atomic_conjunction, is_inst_directly_refuting, is_inst_trivially_satisfied,
    is_pure_skolem_lin, lin_to_term, reduce_eqs_once, simplify_formula_basic, term_to_lin, Atom,
    LinExpr,
};
use crate::trace::{lia_unsat_traced, RefuteNode, TheoryAxiom};
use std::collections::BTreeSet;

/// Recursive proof-producing refuter mirroring `omega::refute_formula`.
pub(super) fn refute_rec(
    items: &[Formula],
    instantiated: &BTreeSet<(Formula, LinExpr)>,
    seed_selects: &[(String, LinExpr)],
    state: &mut TraceState<'_>,
    budget: &mut usize,
) -> Result<RefuteNode, String> {
    if *budget == 0 {
        let dom = items
            .iter()
            .find(|x| matches!(x, Formula::Or(_) | Formula::Implies(_, _)))
            .map(|x| {
                let s = x.to_string();
                if s.len() > 120 { format!("{}...", &s[..120]) } else { s }
            });
        return Err(match dom {
            Some(d) => format!("proof trace search branch limit exceeded (dominant split: {d})"),
            None => "proof trace search branch limit exceeded".to_string(),
        });
    }
    if crate::vcg::out_of_time() {
        return Err("proof trace search time limit exceeded".to_string());
    }
    *budget -= 1;

    let mut flat = Vec::new();
    flatten_formulas(items, &mut flat);

    // 1. Check trivial False or existential Skolemization FIRST (before building LIA facts)
    for (idx, f) in flat.iter().enumerate() {
        if *f == Formula::False {
            state.branches_closed += 1;
            return Ok(RefuteNode::FalseLeaf);
        }
        if let Formula::Exists { var, lo, hi, body } = f {
            let sk = state.fresh_skolem(var);
            let sk_t = Term::var(&sk);
            let mut next = Vec::with_capacity(flat.len() + 2);
            for (j, item) in flat.iter().enumerate() {
                if j != idx {
                    next.push(item.clone());
                }
            }
            next.push(Formula::Le(lo.clone(), sk_t.clone()));
            next.push(Formula::Lt(sk_t.clone(), hi.clone()));
            next.push(simplify_formula_basic(&body.subst(var, &sk_t)));
            let sub = refute_rec(&next, instantiated, seed_selects, state, budget)?;
            return Ok(RefuteNode::ExistsElim {
                exists_formula: f.clone(),
                sk,
                sub: Box::new(sub),
            });
        }
        if let Formula::Not(inner) = f {
            if let Formula::Forall { var, lo, hi, body } = inner.as_ref() {
                let sk = state.fresh_skolem(var);
                let sk_t = Term::var(&sk);
                let mut next = Vec::with_capacity(flat.len() + 2);
                for (j, item) in flat.iter().enumerate() {
                    if j != idx {
                        next.push(item.clone());
                    }
                }
                next.push(Formula::Le(lo.clone(), sk_t.clone()));
                next.push(Formula::Lt(sk_t.clone(), hi.clone()));
                next.push(simplify_formula_basic(&Formula::not(body.subst(var, &sk_t))));
                let sub = refute_rec(&next, instantiated, seed_selects, state, budget)?;
                return Ok(RefuteNode::Skolem {
                    forall_formula: (**inner).clone(),
                    sk,
                    sub: Box::new(sub),
                });
            }
        }
    }

    // 2. Partition flattened formulas deterministically into lin_facts, nes, pending_ors, foralls
    let mut facts: Vec<(bool, LinExpr)> = Vec::new();
    let mut nes: Vec<(Term, Term)> = Vec::new();
    let mut foralls: Vec<Formula> = Vec::new();
    let mut pending_ors: Vec<(Formula, Vec<Formula>)> = Vec::new();
    let mut kept_atoms: Vec<Formula> = Vec::new();

    for f in &flat {
        match f {
            Formula::True => {}
            Formula::False => {
                state.branches_closed += 1;
                return Ok(RefuteNode::FalseLeaf);
            }
            Formula::Eq(a, b) => {
                facts.push((true, term_to_lin(a).sub(&term_to_lin(b))));
                kept_atoms.push(f.clone());
            }
            Formula::Le(a, b) => {
                facts.push((false, term_to_lin(a).sub(&term_to_lin(b))));
                kept_atoms.push(f.clone());
            }
            Formula::Lt(a, b) => {
                facts.push((false, term_to_lin(a).sub(&term_to_lin(b)).add(&LinExpr::from_const(1))));
                kept_atoms.push(f.clone());
            }
            Formula::Ge(a, b) => {
                facts.push((false, term_to_lin(b).sub(&term_to_lin(a))));
                kept_atoms.push(f.clone());
            }
            Formula::Gt(a, b) => {
                facts.push((false, term_to_lin(b).sub(&term_to_lin(a)).add(&LinExpr::from_const(1))));
                kept_atoms.push(f.clone());
            }
            Formula::Ne(a, b) => {
                nes.push((a.clone(), b.clone()));
                kept_atoms.push(f.clone());
            }
            Formula::Or(sub) => {
                pending_ors.push((f.clone(), sub.clone()));
            }
            fa @ Formula::Forall { .. } => {
                if !foralls.contains(fa) {
                    foralls.push(fa.clone());
                }
            }
            other => {
                kept_atoms.push(other.clone());
            }
        }
    }

    // 2a. Fast pre-saturation LIA refutation: close pure LIA leaves with zero theory axioms!
    if let Some(lia_pf) = lia_unsat_traced(&facts) {
        state.branches_closed += 1;
        return Ok(RefuteNode::LiaLeaf { axioms: Vec::new(), lia: lia_pf });
    }

    // 2b. Fast pre-saturation O(N) path-condition `pending_ors` unit propagation:
    // Collapses 14-way opcode dispatchers and deep if-else chains with `axioms: []` BEFORE
    // `saturate_theory_traced` runs, preventing exponential theory-axiom snowballing across
    // nested `CaseOr` unit-propagation steps!
    if !pending_ors.is_empty() {
        let (peqs, ples) = split_facts_eq_le(&facts);
        let pred = reduce_eqs_once(&peqs, &ples);
        let pbounds = build_atom_const_bounds(&pred.substs, &pred.red_les);
        let mut remaining_ors: Vec<(Formula, Vec<Formula>)> = Vec::with_capacity(pending_ors.len());
        for (orig_or, disj) in pending_ors {
            let mut satisfied = false;
            let mut live_indices: Vec<usize> = Vec::new();
            let mut closed_branches: Vec<Option<RefuteNode>> = vec![None; disj.len()];
            for (di, d) in disj.iter().enumerate() {
                match eval_formula_fast_under_bounds(&pred.substs, &pbounds, d) {
                    Some(true) => {
                        satisfied = true;
                        break;
                    }
                    Some(false) => {
                        if let Some(pf) =
                            refute_false_disjunct_traced(&facts, &pred.substs, &pbounds, d)
                        {
                            closed_branches[di] = Some(pf);
                        } else {
                            live_indices.push(di);
                        }
                    }
                    None => live_indices.push(di),
                }
            }
            if satisfied {
                continue;
            }
            if live_indices.is_empty() {
                state.branches_closed += 1;
                let branches: Vec<RefuteNode> =
                    closed_branches.into_iter().map(|o| o.unwrap()).collect();
                return Ok(RefuteNode::CaseOr {
                    axioms: Vec::new(),
                    or_formula: orig_or,
                    branches,
                });
            }
            if live_indices.len() == 1 {
                let live_i = live_indices[0];
                if let Some(pos) = flat.iter().position(|f| f == &orig_or) {
                    let mut next: Vec<Formula> = flat
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| *i != pos)
                        .map(|(_, f)| f.clone())
                        .collect();
                    next.push(disj[live_i].clone());
                    let sub = refute_rec(&next, instantiated, seed_selects, state, budget)?;
                    closed_branches[live_i] = Some(sub);
                    let branches: Vec<RefuteNode> =
                        closed_branches.into_iter().map(|o| o.unwrap()).collect();
                    return Ok(RefuteNode::CaseOr {
                        axioms: Vec::new(),
                        or_formula: orig_or,
                        branches,
                    });
                }
            }
            remaining_ors.push((orig_or, disj));
        }
        pending_ors = remaining_ors;
    }

    // 3. Saturate with explicitly logged theory axioms
    let base_facts_len = facts.len();
    let mut axioms: Vec<TheoryAxiom> = Vec::new();
    let all_atoms = saturate_theory_traced(&mut facts, &nes, &mut axioms, state);

    // 4. Direct LIA refutation leaf!
    if let Some(lia_pf) = lia_unsat_traced(&facts) {
        state.branches_closed += 1;
        return Ok(RefuteNode::LiaLeaf { axioms, lia: lia_pf });
    }
    // Then with products of the facts. The wider search is only for the last case splits.
    let products = refute_with_products_traced(&facts, false).or_else(|| {
        if pending_ors.is_empty() { refute_with_products_traced(&facts, true) } else { None }
    });
    if let Some((more, lia)) = products {
        axioms.extend(more);
        state.branches_closed += 1;
        return Ok(RefuteNode::LiaLeaf { axioms, lia });
    }

    // 5. Direct `Ne(x, y)` refutation when `facts ⊢ x == y`!
    for (x, y) in &nes {
        let lx = term_to_lin(x);
        let ly = term_to_lin(y);
        if let Some((p_le, p_ge)) = proves_eq_p(&facts, &lx, &ly) {
            state.branches_closed += 1;
            return Ok(RefuteNode::NeRefute {
                axioms,
                x: x.clone(),
                y: y.clone(),
                lt_proof: p_ge,
                gt_proof: p_le,
            });
        }
    }

    // 6. DPLL(T) unit propagation & tautology elimination on `pending_ors`.
    // Pre-reduce unit equalities ONCE and pre-filter every disjunct with fast `eval_atomic_under_reduced`
    // so BigInt Farkas trace construction runs ONLY on disjuncts that are actually known to be FALSE!
    if !pending_ors.is_empty() {
        let (peqs, ples) = split_facts_eq_le(&facts);
        let pred = reduce_eqs_once(&peqs, &ples);
        let pbounds = build_atom_const_bounds(&pred.substs, &pred.red_les);
        let mut surviving_ors: Vec<(Formula, Vec<Formula>)> = Vec::new();
        for (orig_or, disj) in pending_ors {
            let mut satisfied = false;
            let mut live_indices: Vec<usize> = Vec::new();
            let mut closed_branches: Vec<Option<RefuteNode>> = vec![None; disj.len()];
            for (di, d) in disj.iter().enumerate() {
                let fast = eval_formula_fast_under_bounds(&pred.substs, &pbounds, d);
                let res = if fast.is_some() {
                    fast
                } else if matches!(d, Formula::And(_) | Formula::Or(_) | Formula::Implies(_, _)) {
                    None
                } else {
                    eval_atomic_under_reduced(&pred.substs, &pred.rem_eqs, &pred.red_les, d)
                };
                match res {
                    Some(true) => {
                        satisfied = true;
                        break;
                    }
                    Some(false) => {
                        if let Some(pf) = refute_false_disjunct_traced(&facts, &pred.substs, &pbounds, d) {
                            closed_branches[di] = Some(pf);
                        } else if !matches!(d, Formula::And(_) | Formula::Or(_) | Formula::Implies(_, _)) {
                            if let Some((false, pf)) = eval_atomic_under_lia_traced(&facts, d) {
                                closed_branches[di] = Some(pf);
                            } else {
                                live_indices.push(di);
                            }
                        } else {
                            live_indices.push(di);
                        }
                    }
                    None => live_indices.push(di),
                }
            }
            if satisfied {
                continue;
            }
            if live_indices.is_empty() {
                // Every disjunct refuted directly -> emit CaseOr with all closed leaves!
                state.branches_closed += 1;
                let branches: Vec<RefuteNode> = closed_branches.into_iter().map(|o| o.unwrap()).collect();
                return Ok(RefuteNode::CaseOr {
                    axioms,
                    or_formula: orig_or,
                    branches,
                });
            }
            if live_indices.len() == 1 {
                // Unit propagation: emit CaseOr where all other disjuncts are closed and the 1 live disjunct continues!
                // Append derived axiom facts (as formulas) to `next` BEFORE `disj[live_i]` so the live
                // branch sees the exact same `hyps ++ axiom_formulas ++ [d]` as the closed branches!
                let live_i = live_indices[0];
                let mut next = kept_atoms.clone();
                next.extend(foralls.iter().cloned());
                for (o, _) in &surviving_ors {
                    next.push(o.clone());
                }
                for (other_o, _) in flat.iter().filter_map(|f| match f {
                    Formula::Or(s) if *f != orig_or => Some((f.clone(), s.clone())),
                    _ => None,
                }) {
                    if !next.contains(&other_o) {
                        next.push(other_o);
                    }
                }
                for (is_eq, lin) in &facts[base_facts_len..] {
                    let t = lin_to_term(lin);
                    if *is_eq {
                        next.push(Formula::Eq(t, Term::int(0)));
                    } else {
                        next.push(Formula::Le(t, Term::int(0)));
                    }
                }
                next.push(disj[live_i].clone());
                let sub = refute_rec(&next, instantiated, seed_selects, state, budget)?;
                closed_branches[live_i] = Some(sub);
                let branches: Vec<RefuteNode> = closed_branches.into_iter().map(|o| o.unwrap()).collect();
                return Ok(RefuteNode::CaseOr {
                    axioms,
                    or_formula: orig_or,
                    branches,
                });
            }
            surviving_ors.push((orig_or, disj));
        }
        pending_ors = surviving_ors;
    }

    // 7a. Phase A1: Targeted entailed Universal Quantifier Instantiation BEFORE `pending_ors` split:
    // Pass 0: pure Skolem-variable witness whose instantiation directly contradicts `kept_atoms`.
    // Pass 1: pure Skolem-variable witness peeling a nested `forall` or producing an atomic conjunction.
    if !foralls.is_empty() && instantiated.len() < MAX_FORALL_INSTS {
        let a1_passes = if foralls.len() <= 4 { 4 } else { 2 };
        for pass in 0..a1_passes {
            for fa in &foralls {
                let Formula::Forall { var, lo, hi, body } = fa else { continue };
                let candidates = collect_forall_candidates(&all_atoms, seed_selects, std::slice::from_ref(fa));
                let lo_l = term_to_lin(lo);
                let hi_l = term_to_lin(hi);
                for cand in &candidates {
                    if (pass < 3) != is_pure_skolem_lin(cand) {
                        continue;
                    }
                    let key = (fa.clone(), cand.clone());
                    if instantiated.contains(&key) {
                        continue;
                    }
                    let w = lin_to_term(cand);
                    let inst_f = simplify_formula_basic(&body.subst(var, &w));
                    if is_inst_trivially_satisfied(&inst_f, &kept_atoms) {
                        continue;
                    }
                    if pass == 0 && !is_inst_directly_refuting(&inst_f, &kept_atoms) {
                        continue;
                    }
                    if pass == 1
                        && !matches!(inst_f, Formula::Forall { .. })
                        && !is_atomic_conjunction(&inst_f)
                    {
                        continue;
                    }
                    if let (Some(lo_pf), Some(hi_pf)) = (
                        proves_le_p(&facts, &lo_l, cand),
                        proves_lt_p(&facts, cand, &hi_l),
                    ) {
                        let mut next_inst = instantiated.clone();
                        next_inst.insert(key);
                        state.forall_insts += 1;
                        let mut next = kept_atoms.clone();
                        next.extend(foralls.iter().cloned());
                        for (o, _) in &pending_ors {
                            next.push(o.clone());
                        }
                        next.push(inst_f);
                        let sub = refute_rec(&next, &next_inst, seed_selects, state, budget)?;
                        return Ok(RefuteNode::ForallInst {
                            axioms,
                            forall_formula: fa.clone(),
                            witness: w,
                            lo_proof: lo_pf,
                            hi_proof: hi_pf,
                            sub: Box::new(sub),
                        });
                    }
                }
            }
        }
    }

    // 8. Split smallest surviving `Or`
    if !pending_ors.is_empty() {
        let best_i = pending_ors
            .iter()
            .enumerate()
            .min_by_key(|(_, (_, d))| d.len())
            .map(|(i, _)| i)
            .unwrap();
        let (orig_or, chosen) = pending_ors.swap_remove(best_i);
        let mut branches = Vec::with_capacity(chosen.len());
        for d in chosen {
            let mut next = kept_atoms.clone();
            next.extend(foralls.iter().cloned());
            for (o, _) in &pending_ors {
                next.push(o.clone());
            }
            next.push(d);
            branches.push(refute_rec(&next, instantiated, seed_selects, state, budget)?);
        }
        return Ok(RefuteNode::CaseOr {
            axioms: Vec::new(),
            or_formula: orig_or,
            branches,
        });
    }

    // 7b. Phase A2: Remaining entailed Universal Quantifier Instantiation after `pending_ors` is empty.
    if !foralls.is_empty() && instantiated.len() < MAX_FORALL_INSTS {
        for pass in 0..2 {
            for fa in &foralls {
                let Formula::Forall { var, lo, hi, body } = fa else { continue };
                let candidates = collect_forall_candidates(&all_atoms, seed_selects, std::slice::from_ref(fa));
                let lo_l = term_to_lin(lo);
                let hi_l = term_to_lin(hi);
                for cand in &candidates {
                    if (pass == 0) != is_pure_skolem_lin(cand) {
                        continue;
                    }
                    let key = (fa.clone(), cand.clone());
                    if instantiated.contains(&key) {
                        continue;
                    }
                    let w = lin_to_term(cand);
                    let inst_f = simplify_formula_basic(&body.subst(var, &w));
                    if is_inst_trivially_satisfied(&inst_f, &kept_atoms) {
                        continue;
                    }
                    if let (Some(lo_pf), Some(hi_pf)) = (
                        proves_le_p(&facts, &lo_l, cand),
                        proves_lt_p(&facts, cand, &hi_l),
                    ) {
                        let mut next_inst = instantiated.clone();
                        next_inst.insert(key);
                        state.forall_insts += 1;
                        let mut next = kept_atoms.clone();
                        next.extend(foralls.iter().cloned());
                        next.push(inst_f);
                        let sub = refute_rec(&next, &next_inst, seed_selects, state, budget)?;
                        return Ok(RefuteNode::ForallInst {
                            axioms,
                            forall_formula: fa.clone(),
                            witness: w,
                            lo_proof: lo_pf,
                            hi_proof: hi_pf,
                            sub: Box::new(sub),
                        });
                    }
                }
            }
        }
    }

    // 9. Phase B: Quantifier boundary split via CaseCut `(cand < lo) | (lo <= cand < hi) | (cand >= hi)`
    if !foralls.is_empty() && instantiated.len() < MAX_FORALL_INSTS {
        let primary_cands = collect_primary_forall_candidates(&all_atoms, seed_selects, &foralls);
        for fa in &foralls {
            let Formula::Forall { var, lo, hi, body } = fa else { continue };
            let lo_l = term_to_lin(lo);
            let hi_l = term_to_lin(hi);
            for cand in &primary_cands {
                let key = (fa.clone(), cand.clone());
                if instantiated.contains(&key) {
                    continue;
                }
                let mut in_test = facts.clone();
                in_test.push((false, lo_l.sub(cand)));
                in_test.push((false, cand.sub(&hi_l).add(&LinExpr::from_const(1))));
                if lia_unsat_traced(&in_test).is_some() {
                    continue;
                }
                let mut next_inst = instantiated.clone();
                next_inst.insert(key);
                let cand_t = lin_to_term(cand);
                let inst_f = simplify_formula_basic(&body.subst(var, &cand_t));
                state.forall_insts += 1;

                // Branch `cand < lo`:
                let cond_lt_lo = Formula::Lt(cand_t.clone(), lo.clone());
                let mut b_lo_items = kept_atoms.clone();
                b_lo_items.extend(foralls.iter().cloned());
                b_lo_items.push(cond_lt_lo.clone());
                let b_lo = refute_rec(&b_lo_items, &next_inst, seed_selects, state, budget)?;

                // Branch `cand >= lo`, then split on `cand < hi`:
                let cond_lt_hi = Formula::Lt(cand_t.clone(), hi.clone());
                // Inner branch `lo <= cand && cand < hi`: emit explicit ForallInst!
                let mut b_in_base = kept_atoms.clone();
                b_in_base.extend(foralls.iter().cloned());
                b_in_base.push(Formula::Ge(cand_t.clone(), lo.clone()));
                b_in_base.push(cond_lt_hi.clone());
                // Build trivial 1-step proofs for `lo <= cand` and `cand < hi` in the inner branch:
                // Under `b_in_base`, the last two linear facts are `lo - cand <= 0` and `cand - hi + 1 <= 0`!
                let mut b_in_flat = Vec::new();
                flatten_formulas(&b_in_base, &mut b_in_flat);
                let mut inner_facts: Vec<(bool, LinExpr)> = Vec::new();
                for f in &b_in_flat {
                    match f {
                        Formula::Eq(a, b) => inner_facts.push((true, term_to_lin(a).sub(&term_to_lin(b)))),
                        Formula::Le(a, b) => inner_facts.push((false, term_to_lin(a).sub(&term_to_lin(b)))),
                        Formula::Lt(a, b) => inner_facts.push((false, term_to_lin(a).sub(&term_to_lin(b)).add(&LinExpr::from_const(1)))),
                        Formula::Ge(a, b) => inner_facts.push((false, term_to_lin(b).sub(&term_to_lin(a)))),
                        Formula::Gt(a, b) => inner_facts.push((false, term_to_lin(b).sub(&term_to_lin(a)).add(&LinExpr::from_const(1)))),
                        _ => {}
                    }
                }
                let lo_pf = proves_le_p(&inner_facts, &lo_l, cand)
                    .ok_or_else(|| "internal trace error: lo <= cand not provable after CaseCut".to_string())?;
                let hi_pf = proves_lt_p(&inner_facts, cand, &hi_l)
                    .ok_or_else(|| "internal trace error: cand < hi not provable after CaseCut".to_string())?;
                let mut b_in_after = b_in_base;
                b_in_after.push(inst_f);
                let b_in_sub = refute_rec(&b_in_after, &next_inst, seed_selects, state, budget)?;
                let b_in = RefuteNode::ForallInst {
                    axioms: Vec::new(),
                    forall_formula: fa.clone(),
                    witness: cand_t.clone(),
                    lo_proof: lo_pf,
                    hi_proof: hi_pf,
                    sub: Box::new(b_in_sub),
                };

                // Inner branch `cand >= lo && cand >= hi`:
                let mut b_hi_items = kept_atoms.clone();
                b_hi_items.extend(foralls.iter().cloned());
                b_hi_items.push(Formula::Ge(cand_t.clone(), lo.clone()));
                b_hi_items.push(Formula::Ge(cand_t, hi.clone()));
                let b_hi = refute_rec(&b_hi_items, &next_inst, seed_selects, state, budget)?;

                return Ok(RefuteNode::CaseCut {
                    cond: cond_lt_lo,
                    pos: Box::new(b_lo),
                    neg: Box::new(RefuteNode::CaseCut {
                        cond: cond_lt_hi,
                        pos: Box::new(b_in),
                        neg: Box::new(b_hi),
                    }),
                });
            }
        }
    }

    // 9.5. Bit-vector exact refutation for `u8`/`u16`/`u32` bitwise & variable-shift constraints!
    if let Some(bv_cert) = crate::bv::try_refute_bv_generic(&facts, &nes, |a, b| {
        proves_le_p(&facts, a, b)
    }) {
        state.branches_closed += 1;
        return Ok(RefuteNode::BvRup {
            axioms,
            cert: bv_cert.into_cert(),
        });
    }

    // 10. Split first `Ne(x, y)` into `x < y` vs `x > y`
    if let Some((nx, ny)) = nes.first().cloned() {
        let rest: Vec<Formula> = kept_atoms
            .into_iter()
            .filter(|a| !matches!(a, Formula::Ne(x, y) if x == &nx && y == &ny))
            .collect();
        let mut b1 = rest.clone();
        b1.extend(foralls.iter().cloned());
        b1.push(Formula::Lt(nx.clone(), ny.clone()));
        let mut b2 = rest;
        b2.extend(foralls);
        b2.push(Formula::Gt(nx.clone(), ny.clone()));
        let lt = refute_rec(&b1, instantiated, seed_selects, state, budget)?;
        let gt = refute_rec(&b2, instantiated, seed_selects, state, budget)?;
        return Ok(RefuteNode::CaseNe {
            x: nx,
            y: ny,
            lt: Box::new(lt),
            gt: Box::new(gt),
        });
    }

    // 11. Split first surviving `Ite` on its condition
    if let Some(ite_atom) = find_first_ite_in_facts(&facts) {
        if let Atom::Ite { cond, then_lin, else_lin } = ite_atom.clone() {
            let ite_term = atom_to_term(&ite_atom);
            let then_t = lin_to_term(&then_lin);
            let else_t = lin_to_term(&else_lin);
            let mut b_then = kept_atoms.clone();
            b_then.extend(foralls.iter().cloned());
            b_then.push(cond.clone());
            b_then.push(Formula::Eq(ite_term.clone(), then_t.clone()));
            let mut b_else = kept_atoms;
            b_else.extend(foralls);
            b_else.push(simplify_formula_basic(&Formula::not(cond.clone())));
            b_else.push(Formula::Eq(ite_term.clone(), else_t.clone()));
            let then_sub = refute_rec(&b_then, instantiated, seed_selects, state, budget)?;
            let else_sub = refute_rec(&b_else, instantiated, seed_selects, state, budget)?;
            return Ok(RefuteNode::CaseIte {
                ite_term,
                cond,
                then_term: then_t,
                else_term: else_t,
                then_sub: Box::new(then_sub),
                else_sub: Box::new(else_sub),
            });
        }
    }

    // 12. Split on the order of two factors, if that decides the sign of a product.
    if state.order_splits < MAX_ORDER_SPLITS {
        let (eqs, les) = split_facts_eq_le(&facts);
        if let Some((s, t)) = order_to_split(&eqs, &les) {
            state.order_splits += 1;
            let mut base = kept_atoms;
            base.extend(foralls);
            let lt = Formula::Lt(s.clone(), t.clone());
            let gt = Formula::Gt(s.clone(), t.clone());
            let ge = Formula::Ge(s.clone(), t.clone());
            let mut case = |more: &[&Formula]| {
                let items: Vec<Formula> = base.iter().chain(more.iter().copied()).cloned().collect();
                refute_rec(&items, instantiated, seed_selects, state, budget).map(Box::new)
            };
            let less = case(&[&lt])?;
            let more = case(&[&ge, &gt])?;
            let equal = case(&[&ge, &Formula::Le(s, t)])?;
            return Ok(RefuteNode::CaseCut {
                cond: lt,
                pos: less,
                neg: Box::new(RefuteNode::CaseCut { cond: gt, pos: more, neg: equal }),
            });
        }
    }

    Err("unproven branch during proof trace generation".to_string())
}
