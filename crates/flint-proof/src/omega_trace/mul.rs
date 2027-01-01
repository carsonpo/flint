use super::query::{
    find_bounds_in_facts, proves_const_p, proves_eq_p, proves_le_p, proves_lt_p, remap_lia_proof,
    split_facts_eq_le,
};
use crate::bigint::BigInt;
use crate::logic::Term;
use crate::omega::{
    atom_to_poly, atom_to_term, lin_to_term, mul_interval_corners, mul_lin_expr,
    poly_to_canon_term, has_products, open_divisions, plan_products, term_to_lin, Atom, LinExpr, Product,
};
use crate::trace::{lia_unsat_traced, lia_unsat_traced_refs, LiaProof, TheoryAxiom};
use std::collections::{BTreeMap, BTreeSet};

/// MulVar pass 2: runs pairwise `MulMono` + up to 3 iterations of `saturate_one_mul_traced`.
/// Returns `true` if `facts` became LIA-unsatisfiable after the monotonicity pass.
pub(super) fn saturate_mul_pass2_traced(
    all_atoms: &BTreeSet<Atom>,
    facts: &mut Vec<(bool, LinExpr)>,
    axioms: &mut Vec<TheoryAxiom>,
) -> bool {
    // 4. MulVar pass 2 (up to 2 iterations for nested MulVar / RangeProd chains & monotonicity)
    let all_atoms_vec: Vec<Atom> = all_atoms.iter().cloned().collect();
    let mul_list: Vec<(LinExpr, LinExpr, LinExpr)> = all_atoms_vec
        .iter()
        .filter_map(|a| {
            if let Atom::MulVar { lhs_lin, rhs_lin } = a {
                Some((LinExpr::from_atom(a.clone()), lhs_lin.clone(), rhs_lin.clone()))
            } else {
                None
            }
        })
        .collect();
    for _pass in 0..3 {
        let before = facts.len();
        if _pass == 0 && mul_list.len() >= 2 && mul_list.len() <= 24 {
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
                        let b_is_nn = *nn_cache
                            .entry(b.clone())
                            .or_insert_with(|| proves_le_p(facts, &LinExpr::zero(), b).is_some());
                        if b_is_nn {
                            if let Some(a_lt) = proves_lt_p(facts, a1, a2) {
                                let tgt = m1.add(b);
                                if proves_le_p(facts, &tgt, m2).is_none() {
                                    if let Some(b_nn) = proves_le_p(facts, &LinExpr::zero(), b) {
                                        axioms.push(TheoryAxiom::MulMono {
                                            a1: lin_to_term(a1),
                                            a2: lin_to_term(a2),
                                            b: lin_to_term(b),
                                            strict: true,
                                            a_cmp: a_lt,
                                            b_nn,
                                        });
                                        facts.push((false, tgt.sub(m2)));
                                    }
                                }
                            } else if let Some(a_lt) = proves_lt_p(facts, a2, a1) {
                                let tgt = m2.add(b);
                                if proves_le_p(facts, &tgt, m1).is_none() {
                                    if let Some(b_nn) = proves_le_p(facts, &LinExpr::zero(), b) {
                                        axioms.push(TheoryAxiom::MulMono {
                                            a1: lin_to_term(a2),
                                            a2: lin_to_term(a1),
                                            b: lin_to_term(b),
                                            strict: true,
                                            a_cmp: a_lt,
                                            b_nn,
                                        });
                                        facts.push((false, tgt.sub(m1)));
                                    }
                                }
                            } else {
                                if let Some(a_le) = proves_le_p(facts, a1, a2) {
                                    if proves_le_p(facts, m1, m2).is_none() {
                                        if let Some(b_nn) = proves_le_p(facts, &LinExpr::zero(), b) {
                                            axioms.push(TheoryAxiom::MulMono {
                                                a1: lin_to_term(a1),
                                                a2: lin_to_term(a2),
                                                b: lin_to_term(b),
                                                strict: false,
                                                a_cmp: a_le,
                                                b_nn,
                                            });
                                            facts.push((false, m1.sub(m2)));
                                        }
                                    }
                                }
                                if let Some(a_le) = proves_le_p(facts, a2, a1) {
                                    if proves_le_p(facts, m2, m1).is_none() {
                                        if let Some(b_nn) = proves_le_p(facts, &LinExpr::zero(), b) {
                                            axioms.push(TheoryAxiom::MulMono {
                                                a1: lin_to_term(a2),
                                                a2: lin_to_term(a1),
                                                b: lin_to_term(b),
                                                strict: false,
                                                a_cmp: a_le,
                                                b_nn,
                                            });
                                            facts.push((false, m2.sub(m1)));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if facts.len() > before && lia_unsat_traced(facts).is_some() {
                return true;
            }
        }
        for at in &all_atoms_vec {
            if let Atom::MulVar { lhs_lin, rhs_lin } = at {
                saturate_one_mul_traced(at, lhs_lin, rhs_lin, &all_atoms_vec, facts, axioms, true);
            }
        }
        if facts.len() == before {
            break;
        }
    }

    false
}

#[allow(clippy::too_many_arguments)]
pub(super) fn saturate_one_mul_traced(
    at: &Atom,
    lhs_lin: &LinExpr,
    rhs_lin: &LinExpr,
    all_atoms: &[Atom],
    facts: &mut Vec<(bool, LinExpr)>,
    axioms: &mut Vec<TheoryAxiom>,
    allow_ub: bool,
) {
    let m = LinExpr::from_atom(at.clone());
    // Unconditional ring identity: `(a0 + c) * b == a0 * b + c * b`
    if !lhs_lin.constant.is_zero() && !lhs_lin.coeffs.is_empty() {
        let a0 = LinExpr { coeffs: lhs_lin.coeffs.clone(), constant: BigInt::zero() };
        let c = lhs_lin.constant.clone();
        let rhs_eq = mul_lin_expr(&a0, rhs_lin).add(&rhs_lin.scale_big(&c));
        if proves_eq_p(facts, &m, &rhs_eq).is_none() {
            axioms.push(TheoryAxiom::MulDistConst {
                a: lin_to_term(&a0),
                b: lin_to_term(rhs_lin),
                c,
            });
            facts.push((true, m.sub(&rhs_eq)));
        }
    }
    if !rhs_lin.constant.is_zero() && !rhs_lin.coeffs.is_empty() {
        let b0 = LinExpr { coeffs: rhs_lin.coeffs.clone(), constant: BigInt::zero() };
        let c = rhs_lin.constant.clone();
        let rhs_eq = mul_lin_expr(lhs_lin, &b0).add(&lhs_lin.scale_big(&c));
        if proves_eq_p(facts, &m, &rhs_eq).is_none() {
            axioms.push(TheoryAxiom::MulDistConst {
                a: lin_to_term(&b0),
                b: lin_to_term(lhs_lin),
                c,
            });
            facts.push((true, m.sub(&rhs_eq)));
        }
    }
    // Checked commutative-ring polynomial canonicalization (`PolyEq`)
    if let Some(p) = atom_to_poly(at) {
        if let Some(canon_t) = poly_to_canon_term(&p) {
            let canon_l = term_to_lin(&canon_t);
            if canon_l != m && proves_eq_p(facts, &m, &canon_l).is_none() {
                axioms.push(TheoryAxiom::PolyEq {
                    lhs: atom_to_term(at),
                    rhs: canon_t,
                });
                facts.push((true, m.sub(&canon_l)));
            }
        }
    }
    let both_nn = proves_le_p(facts, &LinExpr::zero(), lhs_lin).is_some()
        && proves_le_p(facts, &LinExpr::zero(), rhs_lin).is_some();
    if both_nn && proves_le_p(facts, &LinExpr::zero(), &m).is_none() {
        if let (Some(p1), Some(p2)) = (
            proves_le_p(facts, &LinExpr::zero(), lhs_lin),
            proves_le_p(facts, &LinExpr::zero(), rhs_lin),
        ) {
            axioms.push(TheoryAxiom::MulNonNeg {
                a: lin_to_term(lhs_lin),
                b: lin_to_term(rhs_lin),
                a_nn: p1,
                b_nn: p2,
            });
            facts.push((false, m.scale(-1)));
        }
    }
    if let Some((ka, p1, p2)) = proves_const_p(facts, lhs_lin) {
        let target = rhs_lin.scale_big(&ka);
        if proves_eq_p(facts, &m, &target).is_none() {
            axioms.push(TheoryAxiom::MulConst {
                a: lin_to_term(lhs_lin),
                b: lin_to_term(rhs_lin),
                k: ka,
                on_lhs: true,
                eq_lo: p1,
                eq_hi: p2,
            });
            facts.push((true, m.sub(&target)));
        }
    } else if let Some((kb, p1, p2)) = proves_const_p(facts, rhs_lin) {
        let target = lhs_lin.scale_big(&kb);
        if proves_eq_p(facts, &m, &target).is_none() {
            axioms.push(TheoryAxiom::MulConst {
                a: lin_to_term(lhs_lin),
                b: lin_to_term(rhs_lin),
                k: kb,
                on_lhs: false,
                eq_lo: p1,
                eq_hi: p2,
            });
            facts.push((true, m.sub(&target)));
        }
    }
    if both_nn {
        for div_at in all_atoms {
            match div_at {
                Atom::DivVar { num_lin, denom_lin } if rhs_lin == denom_lin || lhs_lin == denom_lin => {
                    let q = LinExpr::from_atom(div_at.clone());
                    if proves_le_p(facts, &LinExpr::from_const(1), denom_lin).is_some()
                        && proves_le_p(facts, &LinExpr::zero(), num_lin).is_some()
                    {
                        if rhs_lin == denom_lin {
                            if proves_le_p(facts, &m, num_lin).is_none() {
                                if let (Some(b_pos), Some(a_nn), Some(num_nn), Some(le_q)) = (
                                    proves_le_p(facts, &LinExpr::from_const(1), denom_lin),
                                    proves_le_p(facts, &LinExpr::zero(), lhs_lin),
                                    proves_le_p(facts, &LinExpr::zero(), num_lin),
                                    proves_le_p(facts, lhs_lin, &q),
                                ) {
                                    axioms.push(TheoryAxiom::MulDivLe {
                                        a: lin_to_term(lhs_lin),
                                        b: lin_to_term(rhs_lin),
                                        num: lin_to_term(num_lin),
                                        is_const_div: false,
                                        swapped: false,
                                        b_pos,
                                        a_nn,
                                        num_nn,
                                        le_q,
                                    });
                                    facts.push((false, m.sub(num_lin)));
                                }
                            }
                            if proves_le_p(facts, lhs_lin, &q).is_none() {
                                if let (Some(b_pos), Some(a_nn), Some(num_nn), Some(le_num)) = (
                                    proves_le_p(facts, &LinExpr::from_const(1), denom_lin),
                                    proves_le_p(facts, &LinExpr::zero(), lhs_lin),
                                    proves_le_p(facts, &LinExpr::zero(), num_lin),
                                    proves_le_p(facts, &m, num_lin),
                                ) {
                                    axioms.push(TheoryAxiom::MulDivConverse {
                                        a: lin_to_term(lhs_lin),
                                        b: lin_to_term(rhs_lin),
                                        num: lin_to_term(num_lin),
                                        is_const_div: false,
                                        swapped: false,
                                        b_pos,
                                        a_nn,
                                        num_nn,
                                        le_num,
                                    });
                                    facts.push((false, lhs_lin.sub(&q)));
                                }
                            }
                        }
                        if lhs_lin == denom_lin {
                            if proves_le_p(facts, &m, num_lin).is_none() {
                                if let (Some(b_pos), Some(a_nn), Some(num_nn), Some(le_q)) = (
                                    proves_le_p(facts, &LinExpr::from_const(1), denom_lin),
                                    proves_le_p(facts, &LinExpr::zero(), rhs_lin),
                                    proves_le_p(facts, &LinExpr::zero(), num_lin),
                                    proves_le_p(facts, rhs_lin, &q),
                                ) {
                                    axioms.push(TheoryAxiom::MulDivLe {
                                        a: lin_to_term(rhs_lin),
                                        b: lin_to_term(lhs_lin),
                                        num: lin_to_term(num_lin),
                                        is_const_div: false,
                                        swapped: true,
                                        b_pos,
                                        a_nn,
                                        num_nn,
                                        le_q,
                                    });
                                    facts.push((false, m.sub(num_lin)));
                                }
                            }
                            if proves_le_p(facts, rhs_lin, &q).is_none() {
                                if let (Some(b_pos), Some(a_nn), Some(num_nn), Some(le_num)) = (
                                    proves_le_p(facts, &LinExpr::from_const(1), denom_lin),
                                    proves_le_p(facts, &LinExpr::zero(), rhs_lin),
                                    proves_le_p(facts, &LinExpr::zero(), num_lin),
                                    proves_le_p(facts, &m, num_lin),
                                ) {
                                    axioms.push(TheoryAxiom::MulDivConverse {
                                        a: lin_to_term(rhs_lin),
                                        b: lin_to_term(lhs_lin),
                                        num: lin_to_term(num_lin),
                                        is_const_div: false,
                                        swapped: true,
                                        b_pos,
                                        a_nn,
                                        num_nn,
                                        le_num,
                                    });
                                    facts.push((false, rhs_lin.sub(&q)));
                                }
                            }
                        }
                    }
                }
                Atom::DivConst { num_lin, denom } => {
                    let dlin = LinExpr::from_big(denom.clone());
                    if rhs_lin == &dlin || lhs_lin == &dlin {
                        let q = LinExpr::from_atom(div_at.clone());
                        if proves_le_p(facts, &LinExpr::from_const(1), &dlin).is_some()
                            && proves_le_p(facts, &LinExpr::zero(), num_lin).is_some()
                        {
                            if rhs_lin == &dlin {
                                if proves_le_p(facts, &m, num_lin).is_none() {
                                    if let (Some(b_pos), Some(a_nn), Some(num_nn), Some(le_q)) = (
                                        proves_le_p(facts, &LinExpr::from_const(1), &dlin),
                                        proves_le_p(facts, &LinExpr::zero(), lhs_lin),
                                        proves_le_p(facts, &LinExpr::zero(), num_lin),
                                        proves_le_p(facts, lhs_lin, &q),
                                    ) {
                                        axioms.push(TheoryAxiom::MulDivLe {
                                            a: lin_to_term(lhs_lin),
                                            b: Term::Int(denom.clone()),
                                            num: lin_to_term(num_lin),
                                            is_const_div: true,
                                            swapped: false,
                                            b_pos,
                                            a_nn,
                                            num_nn,
                                            le_q,
                                        });
                                        facts.push((false, m.sub(num_lin)));
                                    }
                                }
                                if proves_le_p(facts, lhs_lin, &q).is_none() {
                                    if let (Some(b_pos), Some(a_nn), Some(num_nn), Some(le_num)) = (
                                        proves_le_p(facts, &LinExpr::from_const(1), &dlin),
                                        proves_le_p(facts, &LinExpr::zero(), lhs_lin),
                                        proves_le_p(facts, &LinExpr::zero(), num_lin),
                                        proves_le_p(facts, &m, num_lin),
                                    ) {
                                        axioms.push(TheoryAxiom::MulDivConverse {
                                            a: lin_to_term(lhs_lin),
                                            b: Term::Int(denom.clone()),
                                            num: lin_to_term(num_lin),
                                            is_const_div: true,
                                            swapped: false,
                                            b_pos,
                                            a_nn,
                                            num_nn,
                                            le_num,
                                        });
                                        facts.push((false, lhs_lin.sub(&q)));
                                    }
                                }
                            }
                            if lhs_lin == &dlin {
                                if proves_le_p(facts, &m, num_lin).is_none() {
                                    if let (Some(b_pos), Some(a_nn), Some(num_nn), Some(le_q)) = (
                                        proves_le_p(facts, &LinExpr::from_const(1), &dlin),
                                        proves_le_p(facts, &LinExpr::zero(), rhs_lin),
                                        proves_le_p(facts, &LinExpr::zero(), num_lin),
                                        proves_le_p(facts, rhs_lin, &q),
                                    ) {
                                        axioms.push(TheoryAxiom::MulDivLe {
                                            a: lin_to_term(rhs_lin),
                                            b: Term::Int(denom.clone()),
                                            num: lin_to_term(num_lin),
                                            is_const_div: true,
                                            swapped: true,
                                            b_pos,
                                            a_nn,
                                            num_nn,
                                            le_q,
                                        });
                                        facts.push((false, m.sub(num_lin)));
                                    }
                                }
                                if proves_le_p(facts, rhs_lin, &q).is_none() {
                                    if let (Some(b_pos), Some(a_nn), Some(num_nn), Some(le_num)) = (
                                        proves_le_p(facts, &LinExpr::from_const(1), &dlin),
                                        proves_le_p(facts, &LinExpr::zero(), rhs_lin),
                                        proves_le_p(facts, &LinExpr::zero(), num_lin),
                                        proves_le_p(facts, &m, num_lin),
                                    ) {
                                        axioms.push(TheoryAxiom::MulDivConverse {
                                            a: lin_to_term(rhs_lin),
                                            b: Term::Int(denom.clone()),
                                            num: lin_to_term(num_lin),
                                            is_const_div: true,
                                            swapped: true,
                                            b_pos,
                                            a_nn,
                                            num_nn,
                                            le_num,
                                        });
                                        facts.push((false, rhs_lin.sub(&q)));
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    // Propagate signed/unsigned interval bounds (`MulBounds`) for `lhs * rhs`
    if allow_ub {
        if let ((Some(la), Some(ua)), (Some(lb), Some(ub))) = (
            find_bounds_in_facts(facts, lhs_lin),
            find_bounds_in_facts(facts, rhs_lin),
        ) {
            if let Some((lo_p, hi_p)) = mul_interval_corners(&la, &ua, &lb, &ub) {
                let (cur_lo, cur_hi) = find_bounds_in_facts(facts, &m);
                let tightens_lo = cur_lo.is_none_or(|c| lo_p > c);
                let tightens_hi = cur_hi.is_none_or(|c| hi_p < c);
                if tightens_lo || tightens_hi {
                    if let (Some(a_ge), Some(a_le), Some(b_ge), Some(b_le)) = (
                        proves_le_p(facts, &LinExpr::from_big(la.clone()), lhs_lin),
                        proves_le_p(facts, lhs_lin, &LinExpr::from_big(ua.clone())),
                        proves_le_p(facts, &LinExpr::from_big(lb.clone()), rhs_lin),
                        proves_le_p(facts, rhs_lin, &LinExpr::from_big(ub.clone())),
                    ) {
                        axioms.push(TheoryAxiom::MulBounds {
                            a: lin_to_term(lhs_lin),
                            b: lin_to_term(rhs_lin),
                            la,
                            ua,
                            lb,
                            ub,
                            a_ge,
                            a_le,
                            b_ge,
                            b_le,
                        });
                        facts.push((false, LinExpr::from_big(lo_p).sub(&m)));
                        facts.push((false, m.sub(&LinExpr::from_big(hi_p))));
                    }
                }
            }
        }
    }
}

/// The traced form of `omega::nonlinear::unsat_with_products`: refute `facts` with products of them,
/// and give the axioms that prove each product.
pub(super) fn refute_with_products_traced(
    facts: &[(bool, LinExpr)],
    deep: bool,
) -> Option<(Vec<TheoryAxiom>, LiaProof)> {
    let (eqs, les) = split_facts_eq_le(facts);
    if !has_products(&eqs, &les) {
        return None;
    }
    let (zero, one) = (LinExpr::zero(), LinExpr::from_const(1));
    let mut facts = facts.to_vec();
    let mut axioms = Vec::new();
    for d in open_divisions(&eqs, &les) {
        if let (Some(d_pos), Some(n_nn)) =
            (proves_le_p(&facts, &one, &d.denom), proves_le_p(&facts, &zero, &d.num))
        {
            axioms.push(TheoryAxiom::DivModVar {
                num: lin_to_term(&d.num),
                denom: lin_to_term(&d.denom),
                d_pos,
                n_nn,
            });
            facts.extend(d.facts());
        }
    }
    let plan = plan_products(&facts, deep)?;
    let n = facts.len();
    // The proof uses only the facts of the plan and the new ones.
    let mut used = plan.facts;
    for (a, canon) in plan.canon {
        axioms.push(TheoryAxiom::PolyEq { lhs: atom_to_term(&a), rhs: lin_to_term(&canon) });
        used.push(facts.len());
        facts.push((true, LinExpr::from_atom(a).sub(&canon)));
    }
    for Product { p, q, value } in plan.products {
        // The query of each proof is the fact after the last one, and there are more facts now.
        let map: Vec<usize> = (0..n).chain([facts.len()]).collect();
        let a_nn = remap_lia_proof(proves_le_p(&facts[..n], &zero, &p)?, &map, facts.len() + 1);
        let b_nn = remap_lia_proof(proves_le_p(&facts[..n], &zero, &q)?, &map, facts.len() + 1);
        let m = mul_lin_expr(&p, &q);
        axioms.push(TheoryAxiom::MulNonNeg { a: lin_to_term(&p), b: lin_to_term(&q), a_nn, b_nn });
        used.push(facts.len());
        facts.push((false, m.scale(-1)));
        if m != value {
            axioms.push(TheoryAxiom::PolyEq {
                lhs: Term::mul(lin_to_term(&p), lin_to_term(&q)),
                rhs: lin_to_term(&value),
            });
            used.push(facts.len());
            facts.push((true, m.sub(&value)));
        }
    }
    let rows: Vec<(bool, &LinExpr)> = used.iter().map(|&i| (facts[i].0, &facts[i].1)).collect();
    let lia = lia_unsat_traced_refs(&rows)?;
    Some((axioms, remap_lia_proof(lia, &used, facts.len())))
}
