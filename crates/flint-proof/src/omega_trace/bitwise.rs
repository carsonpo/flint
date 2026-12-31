use super::query::{find_ub_in_facts, proves_const_p, proves_eq_p, proves_le_p, proves_lt_p};
use super::theory::push_cong_if_new;
use crate::bigint::BigInt;
use crate::logic::Term;
use crate::omega::{lin_to_term, match_pow2_multiple, mul_lin_expr, term_to_lin, Atom, LinExpr};
use crate::trace::{LiaProof, TheoryAxiom};
use std::collections::BTreeSet;

fn find_pow2_ub_k_traced(
    facts: &[(bool, LinExpr)],
    a: &LinExpr,
    b: &LinExpr,
) -> Option<(u32, LiaProof, LiaProof)> {
    if let (Some(ua), Some(ub)) = (find_ub_in_facts(facts, a), find_ub_in_facts(facts, b)) {
        if !ua.is_neg() && !ub.is_neg() {
            let m = ua.max(ub);
            let k = m.bit_len() as u32;
            if k <= 128 {
                let bound = LinExpr::from_big(BigInt::pow2(k));
                if let (Some(pa), Some(pb)) = (
                    proves_lt_p(facts, a, &bound),
                    proves_lt_p(facts, b, &bound),
                ) {
                    return Some((k, pa, pb));
                }
            }
        }
    }
    for &k in &[8u32, 16, 32, 64, 128] {
        let bound = LinExpr::from_big(BigInt::pow2(k));
        if let (Some(pa), Some(pb)) = (
            proves_lt_p(facts, a, &bound),
            proves_lt_p(facts, b, &bound),
        ) {
            return Some((k, pa, pb));
        }
    }
    None
}

pub(super) fn saturate_bitwise_traced(
    all_atoms: &BTreeSet<Atom>,
    facts: &mut Vec<(bool, LinExpr)>,
    axioms: &mut Vec<TheoryAxiom>,
) {
    let bit_atoms: Vec<Atom> = all_atoms
        .iter()
        .filter(|a| {
            matches!(
                a,
                Atom::BitAnd { .. }
                    | Atom::BitOr { .. }
                    | Atom::BitXor { .. }
                    | Atom::Shl { .. }
                    | Atom::Shr { .. }
            )
        })
        .cloned()
        .collect();
    if bit_atoms.is_empty() {
        return;
    }
    let zero = LinExpr::zero();
    let one = LinExpr::from_const(1);
    let mut range_done: BTreeSet<Atom> = BTreeSet::new();
    let mut add_id_done: BTreeSet<(LinExpr, LinExpr)> = BTreeSet::new();
    let mut disj_done: BTreeSet<(LinExpr, LinExpr)> = BTreeSet::new();
    let mut p2ub_done: BTreeSet<(bool, LinExpr, LinExpr)> = BTreeSet::new();
    let mut eqid_done: BTreeSet<Atom> = BTreeSet::new();
    let mut zid_done: BTreeSet<Atom> = BTreeSet::new();
    let mut sh_const_done: BTreeSet<Atom> = BTreeSet::new();
    let mut sh_bound_done: BTreeSet<(Atom, bool)> = BTreeSet::new();
    let mut rt_done: BTreeSet<(LinExpr, LinExpr)> = BTreeSet::new();
    let mut shr_div_done: BTreeSet<(LinExpr, LinExpr)> = BTreeSet::new();
    let mut shl_mul_done: BTreeSet<(LinExpr, LinExpr)> = BTreeSet::new();

    for _pass in 0..2 {
        let before = facts.len();
        for at in &bit_atoms {
            let r = LinExpr::from_atom(at.clone());
            match at {
                Atom::BitAnd { lhs_lin, rhs_lin } => {
                    if !eqid_done.contains(at) {
                        if let Some(ep) = proves_eq_p(facts, lhs_lin, rhs_lin) {
                            eqid_done.insert(at.clone());
                            axioms.push(TheoryAxiom::BitEqId {
                                op: 0,
                                a: lin_to_term(lhs_lin),
                                b: lin_to_term(rhs_lin),
                                eq_p: ep,
                            });
                            facts.push((true, r.sub(lhs_lin)));
                        }
                    }
                    if !zid_done.contains(at) {
                        if let Some(ep) = proves_eq_p(facts, lhs_lin, &zero) {
                            zid_done.insert(at.clone());
                            axioms.push(TheoryAxiom::BitZeroId {
                                op: 0,
                                a: lin_to_term(lhs_lin),
                                b: lin_to_term(rhs_lin),
                                on_lhs: true,
                                eq_p: ep,
                            });
                            facts.push((true, r.clone()));
                        } else if let Some(ep) = proves_eq_p(facts, rhs_lin, &zero) {
                            zid_done.insert(at.clone());
                            axioms.push(TheoryAxiom::BitZeroId {
                                op: 0,
                                a: lin_to_term(lhs_lin),
                                b: lin_to_term(rhs_lin),
                                on_lhs: false,
                                eq_p: ep,
                            });
                            facts.push((true, r.clone()));
                        }
                    }
                    if let (Some(a_nn), Some(b_nn)) = (
                        proves_le_p(facts, &zero, lhs_lin),
                        proves_le_p(facts, &zero, rhs_lin),
                    ) {
                        if range_done.insert(at.clone()) {
                            axioms.push(TheoryAxiom::BitAndRange {
                                a: lin_to_term(lhs_lin),
                                b: lin_to_term(rhs_lin),
                                a_nn,
                                b_nn,
                            });
                            facts.push((false, r.scale(-1)));
                            facts.push((false, r.sub(lhs_lin)));
                            facts.push((false, r.sub(rhs_lin)));
                        }
                        let pair = (lhs_lin.clone(), rhs_lin.clone());
                        let has_or = all_atoms.contains(&Atom::BitOr {
                            lhs_lin: lhs_lin.clone(),
                            rhs_lin: rhs_lin.clone(),
                        });
                        let has_xor = all_atoms.contains(&Atom::BitXor {
                            lhs_lin: lhs_lin.clone(),
                            rhs_lin: rhs_lin.clone(),
                        });
                        if (has_or || has_xor) && !add_id_done.contains(&pair) {
                            if let (Some(p1), Some(p2)) = (
                                proves_le_p(facts, &zero, lhs_lin),
                                proves_le_p(facts, &zero, rhs_lin),
                            ) {
                                add_id_done.insert(pair.clone());
                                let at_t = lin_to_term(lhs_lin);
                                let bt_t = lin_to_term(rhs_lin);
                                let band = term_to_lin(&Term::bit_and(at_t.clone(), bt_t.clone()));
                                let bor = term_to_lin(&Term::bit_or(at_t.clone(), bt_t.clone()));
                                let bxor = term_to_lin(&Term::bit_xor(at_t.clone(), bt_t.clone()));
                                let sum = lhs_lin.add(rhs_lin);
                                axioms.push(TheoryAxiom::BitAddIdentity {
                                    a: at_t,
                                    b: bt_t,
                                    a_nn: p1,
                                    b_nn: p2,
                                });
                                facts.push((true, band.add(&bor).sub(&sum)));
                                facts.push((true, bxor.add(&band.scale(2)).sub(&sum)));
                            }
                        }
                        if !disj_done.contains(&pair) {
                            for (lo_s, hi_s) in [(lhs_lin, rhs_lin), (rhs_lin, lhs_lin)] {
                                if let Some((k, q)) = match_pow2_multiple(hi_s) {
                                    let p_lin = LinExpr::from_const(1i128 << k);
                                    if let (Some(p1), Some(p2), Some(p3), Some(be)) = (
                                        proves_le_p(facts, &zero, lo_s),
                                        proves_lt_p(facts, lo_s, &p_lin),
                                        proves_le_p(facts, &zero, &q),
                                        proves_eq_p(facts, hi_s, &q.scale(1i128 << k)),
                                    ) {
                                        disj_done.insert(pair.clone());
                                        let at_t = lin_to_term(lo_s);
                                        let bt_t = lin_to_term(hi_s);
                                        let band = term_to_lin(&Term::bit_and(at_t.clone(), bt_t.clone()));
                                        let bor = term_to_lin(&Term::bit_or(at_t.clone(), bt_t.clone()));
                                        let bxor = term_to_lin(&Term::bit_xor(at_t.clone(), bt_t.clone()));
                                        let sum = lo_s.add(hi_s);
                                        axioms.push(TheoryAxiom::BitDisjoint {
                                            a: at_t,
                                            b: bt_t,
                                            q: lin_to_term(&q),
                                            k,
                                            a_nn: p1,
                                            a_lt: p2,
                                            q_nn: p3,
                                            b_eq: be,
                                        });
                                        facts.push((true, bor.sub(&sum)));
                                        facts.push((true, bxor.sub(&sum)));
                                        facts.push((true, band));
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                Atom::BitOr { lhs_lin, rhs_lin } => {
                    if !eqid_done.contains(at) {
                        if let Some(ep) = proves_eq_p(facts, lhs_lin, rhs_lin) {
                            eqid_done.insert(at.clone());
                            axioms.push(TheoryAxiom::BitEqId {
                                op: 1,
                                a: lin_to_term(lhs_lin),
                                b: lin_to_term(rhs_lin),
                                eq_p: ep,
                            });
                            facts.push((true, r.sub(lhs_lin)));
                        }
                    }
                    if !zid_done.contains(at) {
                        if let Some(ep) = proves_eq_p(facts, lhs_lin, &zero) {
                            zid_done.insert(at.clone());
                            axioms.push(TheoryAxiom::BitZeroId {
                                op: 1,
                                a: lin_to_term(lhs_lin),
                                b: lin_to_term(rhs_lin),
                                on_lhs: true,
                                eq_p: ep,
                            });
                            facts.push((true, r.sub(rhs_lin)));
                        } else if let Some(ep) = proves_eq_p(facts, rhs_lin, &zero) {
                            zid_done.insert(at.clone());
                            axioms.push(TheoryAxiom::BitZeroId {
                                op: 1,
                                a: lin_to_term(lhs_lin),
                                b: lin_to_term(rhs_lin),
                                on_lhs: false,
                                eq_p: ep,
                            });
                            facts.push((true, r.sub(lhs_lin)));
                        }
                    }
                    if let (Some(a_nn), Some(b_nn)) = (
                        proves_le_p(facts, &zero, lhs_lin),
                        proves_le_p(facts, &zero, rhs_lin),
                    ) {
                        if range_done.insert(at.clone()) {
                            axioms.push(TheoryAxiom::BitOrRange {
                                a: lin_to_term(lhs_lin),
                                b: lin_to_term(rhs_lin),
                                a_nn,
                                b_nn,
                            });
                            facts.push((false, lhs_lin.sub(&r)));
                            facts.push((false, rhs_lin.sub(&r)));
                            facts.push((false, r.sub(&lhs_lin.add(rhs_lin))));
                        }
                        let p2k = (false, lhs_lin.clone(), rhs_lin.clone());
                        if !p2ub_done.contains(&p2k) {
                            if let Some((k, a_lt, b_lt)) = find_pow2_ub_k_traced(facts, lhs_lin, rhs_lin) {
                                if let (Some(p1), Some(p2)) = (
                                    proves_le_p(facts, &zero, lhs_lin),
                                    proves_le_p(facts, &zero, rhs_lin),
                                ) {
                                    p2ub_done.insert(p2k);
                                    axioms.push(TheoryAxiom::BitPow2Ub {
                                        is_xor: false,
                                        a: lin_to_term(lhs_lin),
                                        b: lin_to_term(rhs_lin),
                                        k,
                                        a_nn: p1,
                                        b_nn: p2,
                                        a_lt,
                                        b_lt,
                                    });
                                    facts.push((false, r.sub(&LinExpr::from_big(BigInt::pow2(k).sub(&BigInt::one())))));
                                }
                            }
                        }
                        let pair = (lhs_lin.clone(), rhs_lin.clone());
                        let has_and = all_atoms.contains(&Atom::BitAnd {
                            lhs_lin: lhs_lin.clone(),
                            rhs_lin: rhs_lin.clone(),
                        });
                        let has_xor = all_atoms.contains(&Atom::BitXor {
                            lhs_lin: lhs_lin.clone(),
                            rhs_lin: rhs_lin.clone(),
                        });
                        if (has_and || has_xor) && !add_id_done.contains(&pair) {
                            if let (Some(p1), Some(p2)) = (
                                proves_le_p(facts, &zero, lhs_lin),
                                proves_le_p(facts, &zero, rhs_lin),
                            ) {
                                add_id_done.insert(pair.clone());
                                let at_t = lin_to_term(lhs_lin);
                                let bt_t = lin_to_term(rhs_lin);
                                let band = term_to_lin(&Term::bit_and(at_t.clone(), bt_t.clone()));
                                let bor = term_to_lin(&Term::bit_or(at_t.clone(), bt_t.clone()));
                                let bxor = term_to_lin(&Term::bit_xor(at_t.clone(), bt_t.clone()));
                                let sum = lhs_lin.add(rhs_lin);
                                axioms.push(TheoryAxiom::BitAddIdentity {
                                    a: at_t,
                                    b: bt_t,
                                    a_nn: p1,
                                    b_nn: p2,
                                });
                                facts.push((true, band.add(&bor).sub(&sum)));
                                facts.push((true, bxor.add(&band.scale(2)).sub(&sum)));
                            }
                        }
                        if !disj_done.contains(&pair) {
                            for (lo_s, hi_s) in [(lhs_lin, rhs_lin), (rhs_lin, lhs_lin)] {
                                if let Some((k, q)) = match_pow2_multiple(hi_s) {
                                    let p_lin = LinExpr::from_const(1i128 << k);
                                    if let (Some(p1), Some(p2), Some(p3), Some(be)) = (
                                        proves_le_p(facts, &zero, lo_s),
                                        proves_lt_p(facts, lo_s, &p_lin),
                                        proves_le_p(facts, &zero, &q),
                                        proves_eq_p(facts, hi_s, &q.scale(1i128 << k)),
                                    ) {
                                        disj_done.insert(pair.clone());
                                        let at_t = lin_to_term(lo_s);
                                        let bt_t = lin_to_term(hi_s);
                                        let band = term_to_lin(&Term::bit_and(at_t.clone(), bt_t.clone()));
                                        let bor = term_to_lin(&Term::bit_or(at_t.clone(), bt_t.clone()));
                                        let bxor = term_to_lin(&Term::bit_xor(at_t.clone(), bt_t.clone()));
                                        let sum = lo_s.add(hi_s);
                                        axioms.push(TheoryAxiom::BitDisjoint {
                                            a: at_t,
                                            b: bt_t,
                                            q: lin_to_term(&q),
                                            k,
                                            a_nn: p1,
                                            a_lt: p2,
                                            q_nn: p3,
                                            b_eq: be,
                                        });
                                        facts.push((true, bor.sub(&sum)));
                                        facts.push((true, bxor.sub(&sum)));
                                        facts.push((true, band));
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                Atom::BitXor { lhs_lin, rhs_lin } => {
                    if !eqid_done.contains(at) {
                        if let Some(ep) = proves_eq_p(facts, lhs_lin, rhs_lin) {
                            eqid_done.insert(at.clone());
                            axioms.push(TheoryAxiom::BitEqId {
                                op: 2,
                                a: lin_to_term(lhs_lin),
                                b: lin_to_term(rhs_lin),
                                eq_p: ep,
                            });
                            facts.push((true, r.clone()));
                        }
                    }
                    if !zid_done.contains(at) {
                        if let Some(ep) = proves_eq_p(facts, lhs_lin, &zero) {
                            zid_done.insert(at.clone());
                            axioms.push(TheoryAxiom::BitZeroId {
                                op: 2,
                                a: lin_to_term(lhs_lin),
                                b: lin_to_term(rhs_lin),
                                on_lhs: true,
                                eq_p: ep,
                            });
                            facts.push((true, r.sub(rhs_lin)));
                        } else if let Some(ep) = proves_eq_p(facts, rhs_lin, &zero) {
                            zid_done.insert(at.clone());
                            axioms.push(TheoryAxiom::BitZeroId {
                                op: 2,
                                a: lin_to_term(lhs_lin),
                                b: lin_to_term(rhs_lin),
                                on_lhs: false,
                                eq_p: ep,
                            });
                            facts.push((true, r.sub(lhs_lin)));
                        }
                    }
                    if let (Some(a_nn), Some(b_nn)) = (
                        proves_le_p(facts, &zero, lhs_lin),
                        proves_le_p(facts, &zero, rhs_lin),
                    ) {
                        if range_done.insert(at.clone()) {
                            axioms.push(TheoryAxiom::BitXorRange {
                                a: lin_to_term(lhs_lin),
                                b: lin_to_term(rhs_lin),
                                a_nn,
                                b_nn,
                            });
                            facts.push((false, r.scale(-1)));
                            facts.push((false, r.sub(&lhs_lin.add(rhs_lin))));
                            facts.push((false, lhs_lin.sub(rhs_lin).sub(&r)));
                            facts.push((false, rhs_lin.sub(lhs_lin).sub(&r)));
                        }
                        let p2k = (true, lhs_lin.clone(), rhs_lin.clone());
                        if !p2ub_done.contains(&p2k) {
                            if let Some((k, a_lt, b_lt)) = find_pow2_ub_k_traced(facts, lhs_lin, rhs_lin) {
                                if let (Some(p1), Some(p2)) = (
                                    proves_le_p(facts, &zero, lhs_lin),
                                    proves_le_p(facts, &zero, rhs_lin),
                                ) {
                                    p2ub_done.insert(p2k);
                                    axioms.push(TheoryAxiom::BitPow2Ub {
                                        is_xor: true,
                                        a: lin_to_term(lhs_lin),
                                        b: lin_to_term(rhs_lin),
                                        k,
                                        a_nn: p1,
                                        b_nn: p2,
                                        a_lt,
                                        b_lt,
                                    });
                                    facts.push((false, r.sub(&LinExpr::from_big(BigInt::pow2(k).sub(&BigInt::one())))));
                                }
                            }
                        }
                        let pair = (lhs_lin.clone(), rhs_lin.clone());
                        let has_and = all_atoms.contains(&Atom::BitAnd {
                            lhs_lin: lhs_lin.clone(),
                            rhs_lin: rhs_lin.clone(),
                        });
                        let has_or = all_atoms.contains(&Atom::BitOr {
                            lhs_lin: lhs_lin.clone(),
                            rhs_lin: rhs_lin.clone(),
                        });
                        if (has_and || has_or) && !add_id_done.contains(&pair) {
                            if let (Some(p1), Some(p2)) = (
                                proves_le_p(facts, &zero, lhs_lin),
                                proves_le_p(facts, &zero, rhs_lin),
                            ) {
                                add_id_done.insert(pair.clone());
                                let at_t = lin_to_term(lhs_lin);
                                let bt_t = lin_to_term(rhs_lin);
                                let band = term_to_lin(&Term::bit_and(at_t.clone(), bt_t.clone()));
                                let bor = term_to_lin(&Term::bit_or(at_t.clone(), bt_t.clone()));
                                let bxor = term_to_lin(&Term::bit_xor(at_t.clone(), bt_t.clone()));
                                let sum = lhs_lin.add(rhs_lin);
                                axioms.push(TheoryAxiom::BitAddIdentity {
                                    a: at_t,
                                    b: bt_t,
                                    a_nn: p1,
                                    b_nn: p2,
                                });
                                facts.push((true, band.add(&bor).sub(&sum)));
                                facts.push((true, bxor.add(&band.scale(2)).sub(&sum)));
                            }
                        }
                        if !disj_done.contains(&pair) {
                            for (lo_s, hi_s) in [(lhs_lin, rhs_lin), (rhs_lin, lhs_lin)] {
                                if let Some((k, q)) = match_pow2_multiple(hi_s) {
                                    let p_lin = LinExpr::from_const(1i128 << k);
                                    if let (Some(p1), Some(p2), Some(p3), Some(be)) = (
                                        proves_le_p(facts, &zero, lo_s),
                                        proves_lt_p(facts, lo_s, &p_lin),
                                        proves_le_p(facts, &zero, &q),
                                        proves_eq_p(facts, hi_s, &q.scale(1i128 << k)),
                                    ) {
                                        disj_done.insert(pair.clone());
                                        let at_t = lin_to_term(lo_s);
                                        let bt_t = lin_to_term(hi_s);
                                        let band = term_to_lin(&Term::bit_and(at_t.clone(), bt_t.clone()));
                                        let bor = term_to_lin(&Term::bit_or(at_t.clone(), bt_t.clone()));
                                        let bxor = term_to_lin(&Term::bit_xor(at_t.clone(), bt_t.clone()));
                                        let sum = lo_s.add(hi_s);
                                        axioms.push(TheoryAxiom::BitDisjoint {
                                            a: at_t,
                                            b: bt_t,
                                            q: lin_to_term(&q),
                                            k,
                                            a_nn: p1,
                                            a_lt: p2,
                                            q_nn: p3,
                                            b_eq: be,
                                        });
                                        facts.push((true, bor.sub(&sum)));
                                        facts.push((true, bxor.sub(&sum)));
                                        facts.push((true, band));
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                Atom::Shr { lhs_lin, shift_lin } => {
                    if let (Some(a_nn), Some(s_nn)) = (
                        proves_le_p(facts, &zero, lhs_lin),
                        proves_le_p(facts, &zero, shift_lin),
                    ) {
                        if range_done.insert(at.clone()) {
                            axioms.push(TheoryAxiom::ShrRange {
                                a: lin_to_term(lhs_lin),
                                s: lin_to_term(shift_lin),
                                a_nn,
                                s_nn,
                            });
                            facts.push((false, r.scale(-1)));
                            facts.push((false, r.sub(lhs_lin)));
                        }
                        if !sh_const_done.contains(at) {
                            if let Some((k_big, p1, p2)) = proves_const_p(facts, shift_lin) {
                                if let Some(k) = k_big.to_i128().filter(|&k| (0..=63).contains(&k)) {
                                    if let Some(a_nn2) = proves_le_p(facts, &zero, lhs_lin) {
                                        sh_const_done.insert(at.clone());
                                        let ku = k as u32;
                                        axioms.push(TheoryAxiom::ShrConst {
                                            a: lin_to_term(lhs_lin),
                                            s: lin_to_term(shift_lin),
                                            k: ku,
                                            a_nn: a_nn2,
                                            s_eq: (p1, p2),
                                        });
                                        if ku == 0 {
                                            facts.push((true, r.sub(lhs_lin)));
                                        } else {
                                            let p = BigInt::pow2(ku);
                                            facts.push((false, r.scale_big(&p).sub(lhs_lin)));
                                            facts.push((false, lhs_lin.sub(&r.scale_big(&p)).sub(&LinExpr::from_big(p.sub(&BigInt::one())))));
                                            let dc = LinExpr::from_atom(Atom::DivConst {
                                                num_lin: lhs_lin.clone(),
                                                denom: p,
                                            });
                                            facts.push((true, r.sub(&dc)));
                                        }
                                    }
                                }
                            } else if !sh_bound_done.contains(&(at.clone(), false)) {
                                let k_cand = find_ub_in_facts(facts, &shift_lin.scale(-1))
                                    .and_then(|v| v.to_i128())
                                    .map(|v| -v)
                                    .filter(|&k| (1..=63).contains(&k))
                                    .or(Some(1));
                                if let Some(k) = k_cand {
                                    if let (Some(a_nn2), Some(s_ge)) = (
                                        proves_le_p(facts, &zero, lhs_lin),
                                        proves_le_p(facts, &LinExpr::from_const(k), shift_lin),
                                    ) {
                                        sh_bound_done.insert((at.clone(), false));
                                        let ku = k as u32;
                                        axioms.push(TheoryAxiom::ShrBound {
                                            a: lin_to_term(lhs_lin),
                                            s: lin_to_term(shift_lin),
                                            k: ku,
                                            a_nn: a_nn2,
                                            s_ge_k: s_ge,
                                        });
                                        facts.push((false, r.scale_big(&BigInt::pow2(ku)).sub(lhs_lin)));
                                    }
                                }
                            }
                        }
                        if lhs_lin.constant.is_zero() && lhs_lin.coeffs.len() == 1 {
                            if let Some((Atom::Shl { lhs_lin: x, shift_lin: s2 }, c1)) =
                                lhs_lin.coeffs.iter().next()
                            {
                                let key = (x.clone(), shift_lin.clone());
                                if c1.is_one() && s2 == shift_lin && !rt_done.contains(&key) {
                                    if let (Some(x_nn), Some(sn)) = (
                                        proves_le_p(facts, &zero, x),
                                        proves_le_p(facts, &zero, shift_lin),
                                    ) {
                                        rt_done.insert(key);
                                        let xt = lin_to_term(x);
                                        let st = lin_to_term(shift_lin);
                                        let shl_shr = term_to_lin(&Term::shl(
                                            Term::shr(xt.clone(), st.clone()),
                                            st.clone(),
                                        ));
                                        let shr_shl = term_to_lin(&Term::shr(
                                            Term::shl(xt.clone(), st.clone()),
                                            st.clone(),
                                        ));
                                        axioms.push(TheoryAxiom::ShlShrRoundtrip {
                                            x: xt,
                                            s: st,
                                            x_nn,
                                            s_nn: sn,
                                        });
                                        facts.push((false, shl_shr.sub(x)));
                                        facts.push((true, shr_shl.sub(x)));
                                    }
                                }
                            }
                        }
                        let pow2 = LinExpr::from_atom(Atom::Shl {
                            lhs_lin: one.clone(),
                            shift_lin: shift_lin.clone(),
                        });
                        let dv = Atom::DivVar {
                            num_lin: lhs_lin.clone(),
                            denom_lin: pow2.clone(),
                        };
                        let key = (lhs_lin.clone(), shift_lin.clone());
                        if all_atoms.contains(&dv) && !shr_div_done.contains(&key) {
                            if let (Some(x_nn), Some(sn)) = (
                                proves_le_p(facts, &zero, lhs_lin),
                                proves_le_p(facts, &zero, shift_lin),
                            ) {
                                shr_div_done.insert(key);
                                let xt = lin_to_term(lhs_lin);
                                let st = lin_to_term(shift_lin);
                                let lhs_s = term_to_lin(&Term::shr(xt.clone(), st.clone()));
                                let p2 = term_to_lin(&Term::shl(Term::int(1), st.clone()));
                                let rhs_d = term_to_lin(&Term::div(xt.clone(), Term::shl(Term::int(1), st.clone())));
                                axioms.push(TheoryAxiom::ShrDivPow2 {
                                    x: xt,
                                    s: st,
                                    x_nn,
                                    s_nn: sn,
                                });
                                facts.push((true, lhs_s.sub(&rhs_d)));
                                facts.push((false, one.sub(&p2)));
                            }
                        }
                    }
                }
                Atom::Shl { lhs_lin, shift_lin } => {
                    if let (Some(a_nn), Some(s_nn)) = (
                        proves_le_p(facts, &zero, lhs_lin),
                        proves_le_p(facts, &zero, shift_lin),
                    ) {
                        if range_done.insert(at.clone()) {
                            axioms.push(TheoryAxiom::ShlRange {
                                a: lin_to_term(lhs_lin),
                                s: lin_to_term(shift_lin),
                                a_nn,
                                s_nn,
                            });
                            facts.push((false, lhs_lin.sub(&r)));
                        }
                        if !sh_const_done.contains(at) {
                            if let Some((k_big, p1, p2)) = proves_const_p(facts, shift_lin) {
                                if let Some(k) = k_big.to_i128().filter(|&k| (0..=63).contains(&k)) {
                                    if let Some(a_nn2) = proves_le_p(facts, &zero, lhs_lin) {
                                        sh_const_done.insert(at.clone());
                                        let ku = k as u32;
                                        axioms.push(TheoryAxiom::ShlConst {
                                            a: lin_to_term(lhs_lin),
                                            s: lin_to_term(shift_lin),
                                            k: ku,
                                            a_nn: a_nn2,
                                            s_eq: (p1, p2),
                                        });
                                        facts.push((true, r.sub(&lhs_lin.scale_big(&BigInt::pow2(ku)))));
                                    }
                                }
                            } else {
                                if !sh_bound_done.contains(&(at.clone(), true)) {
                                    if let Some(ub) = find_ub_in_facts(facts, shift_lin).and_then(|v| v.to_i128()) {
                                        if (0..=63).contains(&ub) {
                                            if let (Some(a_nn2), Some(s_nn2), Some(s_le)) = (
                                                proves_le_p(facts, &zero, lhs_lin),
                                                proves_le_p(facts, &zero, shift_lin),
                                                proves_le_p(facts, shift_lin, &LinExpr::from_const(ub)),
                                            ) {
                                                sh_bound_done.insert((at.clone(), true));
                                                let ku = ub as u32;
                                                axioms.push(TheoryAxiom::ShlBound {
                                                    a: lin_to_term(lhs_lin),
                                                    s: lin_to_term(shift_lin),
                                                    k: ku,
                                                    is_ub: true,
                                                    a_nn: a_nn2,
                                                    s_nn: s_nn2,
                                                    s_cmp: s_le,
                                                });
                                                facts.push((false, r.sub(&lhs_lin.scale_big(&BigInt::pow2(ku)))));
                                            }
                                        }
                                    }
                                }
                                if !sh_bound_done.contains(&(at.clone(), false)) {
                                    let k_cand = find_ub_in_facts(facts, &shift_lin.scale(-1))
                                        .and_then(|v| v.to_i128())
                                        .map(|v| -v)
                                        .filter(|&k| (1..=63).contains(&k))
                                        .or(Some(1));
                                    if let Some(k) = k_cand {
                                        if let (Some(a_nn2), Some(s_nn2), Some(s_ge)) = (
                                            proves_le_p(facts, &zero, lhs_lin),
                                            proves_le_p(facts, &zero, shift_lin),
                                            proves_le_p(facts, &LinExpr::from_const(k), shift_lin),
                                        ) {
                                            sh_bound_done.insert((at.clone(), false));
                                            let ku = k as u32;
                                            axioms.push(TheoryAxiom::ShlBound {
                                                a: lin_to_term(lhs_lin),
                                                s: lin_to_term(shift_lin),
                                                k: ku,
                                                is_ub: false,
                                                a_nn: a_nn2,
                                                s_nn: s_nn2,
                                                s_cmp: s_ge,
                                            });
                                            facts.push((false, lhs_lin.scale_big(&BigInt::pow2(ku)).sub(&r)));
                                        }
                                    }
                                }
                            }
                        }
                        if lhs_lin.constant.is_zero() && lhs_lin.coeffs.len() == 1 {
                            if let Some((Atom::Shr { lhs_lin: x, shift_lin: s2 }, c1)) =
                                lhs_lin.coeffs.iter().next()
                            {
                                let key = (x.clone(), shift_lin.clone());
                                if c1.is_one() && s2 == shift_lin && !rt_done.contains(&key) {
                                    if let (Some(x_nn), Some(sn)) = (
                                        proves_le_p(facts, &zero, x),
                                        proves_le_p(facts, &zero, shift_lin),
                                    ) {
                                        rt_done.insert(key);
                                        let xt = lin_to_term(x);
                                        let st = lin_to_term(shift_lin);
                                        let shl_shr = term_to_lin(&Term::shl(
                                            Term::shr(xt.clone(), st.clone()),
                                            st.clone(),
                                        ));
                                        let shr_shl = term_to_lin(&Term::shr(
                                            Term::shl(xt.clone(), st.clone()),
                                            st.clone(),
                                        ));
                                        axioms.push(TheoryAxiom::ShlShrRoundtrip {
                                            x: xt,
                                            s: st,
                                            x_nn,
                                            s_nn: sn,
                                        });
                                        facts.push((false, shl_shr.sub(x)));
                                        facts.push((true, shr_shl.sub(x)));
                                    }
                                }
                            }
                        }
                        let pow2 = LinExpr::from_atom(Atom::Shl {
                            lhs_lin: one.clone(),
                            shift_lin: shift_lin.clone(),
                        });
                        let mul_e = mul_lin_expr(lhs_lin, &pow2);
                        let key = (lhs_lin.clone(), shift_lin.clone());
                        if let Some((ma, _)) = mul_e.coeffs.iter().next() {
                            if mul_e.coeffs.len() == 1 && all_atoms.contains(ma) && !shl_mul_done.contains(&key) {
                                if let (Some(x_nn), Some(sn)) = (
                                    proves_le_p(facts, &zero, lhs_lin),
                                    proves_le_p(facts, &zero, shift_lin),
                                ) {
                                    shl_mul_done.insert(key);
                                    let xt = lin_to_term(lhs_lin);
                                    let st = lin_to_term(shift_lin);
                                    let shl_t = term_to_lin(&Term::shl(xt.clone(), st.clone()));
                                    let mul_t = term_to_lin(&Term::mul(xt.clone(), Term::shl(Term::int(1), st.clone())));
                                    axioms.push(TheoryAxiom::ShlMulPow2 {
                                        x: xt,
                                        s: st,
                                        x_nn,
                                        s_nn: sn,
                                    });
                                    facts.push((true, shl_t.sub(&mul_t)));
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        // Congruence closure for bitwise & shift atoms
        for i in 0..bit_atoms.len() {
            for j in (i + 1)..bit_atoms.len() {
                match (&bit_atoms[i], &bit_atoms[j]) {
                    (
                        Atom::BitAnd { lhs_lin: l1, rhs_lin: r1 },
                        Atom::BitAnd { lhs_lin: l2, rhs_lin: r2 },
                    )
                    | (
                        Atom::BitOr { lhs_lin: l1, rhs_lin: r1 },
                        Atom::BitOr { lhs_lin: l2, rhs_lin: r2 },
                    )
                    | (
                        Atom::BitXor { lhs_lin: l1, rhs_lin: r1 },
                        Atom::BitXor { lhs_lin: l2, rhs_lin: r2 },
                    ) => {
                        if let (Some(el), Some(er)) = (
                            proves_eq_p(facts, l1, l2),
                            proves_eq_p(facts, r1, r2),
                        ) {
                            push_cong_if_new(&bit_atoms[i], &bit_atoms[j], vec![el, er], facts, axioms);
                        } else if let (Some(el), Some(er)) = (
                            proves_eq_p(facts, l1, r2),
                            proves_eq_p(facts, r1, l2),
                        ) {
                            push_cong_if_new(&bit_atoms[i], &bit_atoms[j], vec![el, er], facts, axioms);
                        }
                    }
                    (
                        Atom::Shl { lhs_lin: l1, shift_lin: s1 },
                        Atom::Shl { lhs_lin: l2, shift_lin: s2 },
                    )
                    | (
                        Atom::Shr { lhs_lin: l1, shift_lin: s1 },
                        Atom::Shr { lhs_lin: l2, shift_lin: s2 },
                    ) => {
                        if let (Some(el), Some(es)) = (
                            proves_eq_p(facts, l1, l2),
                            proves_eq_p(facts, s1, s2),
                        ) {
                            push_cong_if_new(&bit_atoms[i], &bit_atoms[j], vec![el, es], facts, axioms);
                        }
                    }
                    _ => {}
                }
            }
        }
        if facts.len() == before {
            break;
        }
    }
}
