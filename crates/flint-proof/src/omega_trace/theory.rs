use super::bitwise::saturate_bitwise_traced;
use super::mul::{saturate_mul_pass2_traced, saturate_one_mul_traced};
use super::query::{
    collect_atoms_from_facts, eval_ite_cond_traced, proves_const_p, proves_eq_p, proves_le_p,
    proves_lt_p, split_facts_eq_le,
};
use super::{TraceState, MAX_UNFOLD_K};
use crate::bigint::BigInt;
use crate::logic::{Formula, Term};
use crate::omega::{
    apply_lin_subst, atom_to_term, build_atom_const_bounds, canonicalize_atom_cond,
    collect_atoms_in_lin, eval_atomic_under_reduced, eval_formula_fast_under_bounds,
    eval_lin_interval, find_exact_quotient, lia_unsat, lin_to_term, mul_lin_expr, reduce_eqs_once,
    term_to_lin, term_to_poly, uninterp_rounds, Atom, LinExpr, ReducedLia,
};
use crate::trace::{lia_unsat_traced, LiaProof, TheoryAxiom};
use std::collections::{BTreeMap, BTreeSet};

/// Saturates `facts` with explicitly recorded `TheoryAxiom`s, mirroring `omega.rs` 1-to-1.
pub(super) fn saturate_theory_traced(
    facts: &mut Vec<(bool, LinExpr)>,
    nes: &[(Term, Term)],
    axioms: &mut Vec<TheoryAxiom>,
    state: &mut TraceState<'_>,
) -> BTreeSet<Atom> {
    // 1. Ne tightening: `(x >= y && x != y) => x >= y + 1`
    if !nes.is_empty() {
        loop {
            let mut tightened = false;
            for (nx, ny) in nes {
                let lx = term_to_lin(nx);
                let ly = term_to_lin(ny);
                if proves_lt_p(facts, &ly, &lx).is_none() {
                    if let Some(le_pf) = proves_le_p(facts, &ly, &lx) {
                        axioms.push(TheoryAxiom::NeTighten {
                            x: nx.clone(),
                            y: ny.clone(),
                            x_le_y: false,
                            le_proof: le_pf,
                        });
                        facts.push((false, ly.sub(&lx).add(&LinExpr::from_const(1))));
                        tightened = true;
                        continue;
                    }
                }
                if proves_lt_p(facts, &lx, &ly).is_none() {
                    if let Some(le_pf) = proves_le_p(facts, &lx, &ly) {
                        axioms.push(TheoryAxiom::NeTighten {
                            x: nx.clone(),
                            y: ny.clone(),
                            x_le_y: true,
                            le_proof: le_pf,
                        });
                        facts.push((false, lx.sub(&ly).add(&LinExpr::from_const(1))));
                        tightened = true;
                    }
                }
            }
            if !tightened {
                break;
            }
        }
    }

    // 2. Domain axioms per atom
    let mut all_atoms = collect_atoms_from_facts(facts, nes);
    let init_atoms: Vec<Atom> = all_atoms.iter().cloned().collect();
    type CachedIteRed = (
        usize,
        crate::omega::ReducedLia,
        BTreeMap<Atom, (Option<BigInt>, Option<BigInt>)>,
    );
    let mut cached_ite_red: Option<CachedIteRed> = None;
    for at in &init_atoms {
        match at {
            Atom::Len(arr) => {
                axioms.push(TheoryAxiom::LenNonNeg { arr: arr.clone() });
                facts.push((false, LinExpr::from_atom(at.clone()).scale(-1)));
            }
            Atom::Select { arr, idx_lin } => {
                if let Some((lo_b, hi_b)) = state.arr_bounds.get(arr) {
                    axioms.push(TheoryAxiom::ArrBounds {
                        arr: arr.clone(),
                        idx: lin_to_term(idx_lin),
                    });
                    facts.push((false, LinExpr::from_big(lo_b.clone()).sub(&LinExpr::from_atom(at.clone()))));
                    facts.push((false, LinExpr::from_atom(at.clone()).sub(&LinExpr::from_big(hi_b.clone()))));
                }
            }
            Atom::RangeCount { arr, needle_lin, lo_lin, hi_lin } => {
                let le_pf = proves_le_p(facts, lo_lin, hi_lin);
                axioms.push(TheoryAxiom::RangeCountBounds {
                    arr: arr.clone(),
                    needle: lin_to_term(needle_lin),
                    lo: lin_to_term(lo_lin),
                    hi: lin_to_term(hi_lin),
                    le_pf: le_pf.clone(),
                });
                facts.push((false, LinExpr::from_atom(at.clone()).scale(-1)));
                if le_pf.is_some() {
                    facts.push((false, LinExpr::from_atom(at.clone()).sub(&hi_lin.sub(lo_lin))));
                }
            }
            Atom::RangeProd { arr, lo_lin, hi_lin } => {
                if let Some((lo_b, _)) = state.arr_bounds.get(arr) {
                    if !lo_b.is_neg() {
                        axioms.push(TheoryAxiom::RangeProdNonNeg {
                            arr: arr.clone(),
                            lo: lin_to_term(lo_lin),
                            hi: lin_to_term(hi_lin),
                        });
                        facts.push((false, LinExpr::from_atom(at.clone()).scale(-1)));
                    }
                }
                if let Some(le_pf) = proves_le_p(facts, hi_lin, lo_lin) {
                    axioms.push(TheoryAxiom::RangeProdEmpty {
                        arr: arr.clone(),
                        lo: lin_to_term(lo_lin),
                        hi: lin_to_term(hi_lin),
                        le_pf,
                    });
                    facts.push((true, LinExpr::from_atom(at.clone()).sub(&LinExpr::from_const(1))));
                }
            }
            Atom::Ite { cond, then_lin, else_lin } => {
                if let (Some(a), Some(b)) = (then_lin.is_const(), else_lin.is_const()) {
                    let lo = a.min(b).clone();
                    let hi = a.max(b).clone();
                    axioms.push(TheoryAxiom::IteBounds {
                        ite_term: atom_to_term(at),
                        cond: cond.clone(),
                        lo: lo.clone(),
                        hi: hi.clone(),
                    });
                    facts.push((false, LinExpr::from_big(lo).sub(&LinExpr::from_atom(at.clone()))));
                    facts.push((false, LinExpr::from_atom(at.clone()).sub(&LinExpr::from_big(hi))));
                }
                // Fast pre-filter with cached reduced LIA before invoking exact BigInt Farkas trace builder!
                let need_rebuild = cached_ite_red.as_ref().is_none_or(|(len, _, _)| *len != facts.len());
                if need_rebuild {
                    let (ieqs, iles) = split_facts_eq_le(facts);
                    let ired = reduce_eqs_once(&ieqs, &iles);
                    let ibounds = build_atom_const_bounds(&ired.substs, &ired.red_les);
                    cached_ite_red = Some((facts.len(), ired, ibounds));
                }
                let (_, ired, ibounds) = cached_ite_red.as_ref().unwrap();
                let cond_likely = ired.unsat
                    || cond_may_have_value(cond, &|f| {
                        eval_formula_fast_under_bounds(&ired.substs, ibounds, f).or_else(|| {
                            if matches!(f, Formula::And(_) | Formula::Or(_) | Formula::Implies(_, _)) {
                                None
                            } else {
                                eval_atomic_under_reduced(&ired.substs, &ired.rem_eqs, &ired.red_les, f)
                            }
                        })
                    });
                if cond_likely {
                    if let Some((truth, c_pf)) = eval_ite_cond_traced(cond, facts) {
                        axioms.push(TheoryAxiom::IteEval {
                            ite_term: atom_to_term(at),
                            cond: cond.clone(),
                            then_term: lin_to_term(then_lin),
                            else_term: lin_to_term(else_lin),
                            is_then: truth,
                            cond_proof: Box::new(c_pf),
                        });
                        if truth {
                            facts.push((true, LinExpr::from_atom(at.clone()).sub(then_lin)));
                        } else {
                            facts.push((true, LinExpr::from_atom(at.clone()).sub(else_lin)));
                        }
                    }
                }
            }
            Atom::DivConst { num_lin, denom } => {
                let q = LinExpr::from_atom(at.clone());
                let r = LinExpr::from_atom(Atom::ModConst { num_lin: num_lin.clone(), denom: denom.clone() });
                if let Some(n_nn) = proves_le_p(facts, &LinExpr::zero(), num_lin) {
                    axioms.push(TheoryAxiom::DivModConst { num: lin_to_term(num_lin), denom: denom.clone(), n_nn });
                    facts.push((true, num_lin.sub(&q.scale_big(denom)).sub(&r)));
                    facts.push((false, r.scale(-1)));
                    facts.push((false, r.sub(&LinExpr::from_big(denom.sub(&BigInt::one())))));
                }
                if let Some((k, p1, p2)) = proves_const_p(facts, num_lin) {
                    if !k.is_neg() && denom.is_pos() {
                        let (qv, rv) = k.div_rem_pos(denom);
                        axioms.push(TheoryAxiom::DivConstExact {
                            num: lin_to_term(num_lin),
                            denom: denom.clone(),
                            k,
                            eq_lo: p1,
                            eq_hi: p2,
                        });
                        facts.push((true, q.sub(&LinExpr::from_big(qv))));
                        facts.push((true, r.sub(&LinExpr::from_big(rv))));
                    }
                }
            }
            Atom::ModConst { num_lin, denom } => {
                let r = LinExpr::from_atom(at.clone());
                let q = LinExpr::from_atom(Atom::DivConst { num_lin: num_lin.clone(), denom: denom.clone() });
                if let Some(n_nn) = proves_le_p(facts, &LinExpr::zero(), num_lin) {
                    axioms.push(TheoryAxiom::DivModConst { num: lin_to_term(num_lin), denom: denom.clone(), n_nn });
                    facts.push((true, num_lin.sub(&q.scale_big(denom)).sub(&r)));
                    facts.push((false, r.scale(-1)));
                    facts.push((false, r.sub(&LinExpr::from_big(denom.sub(&BigInt::one())))));
                }
                if &num_lin.constant >= denom && denom.is_pos() {
                    let k = num_lin.constant.div_floor_pos(denom);
                    let base = num_lin.sub(&LinExpr::from_big(k.mul(denom)));
                    if !k.is_neg() {
                        if let (Some(p1), Some(p2)) = (
                            proves_le_p(facts, &LinExpr::zero(), &base),
                            proves_lt_p(facts, &base, &LinExpr::from_big(denom.clone())),
                        ) {
                            axioms.push(TheoryAxiom::ModConstPeriod {
                                num: lin_to_term(num_lin),
                                denom: denom.clone(),
                                k: k.clone(),
                                base_nn: p1,
                                base_lt: p2,
                            });
                            facts.push((true, r.sub(&base)));
                            facts.push((true, q.sub(&LinExpr::from_big(k))));
                        }
                    }
                } else if let (Some(p1), Some(p2)) = (
                    proves_le_p(facts, &LinExpr::zero(), num_lin),
                    proves_lt_p(facts, num_lin, &LinExpr::from_big(denom.clone())),
                ) {
                    axioms.push(TheoryAxiom::ModConstPeriod {
                        num: lin_to_term(num_lin),
                        denom: denom.clone(),
                        k: BigInt::zero(),
                        base_nn: p1,
                        base_lt: p2,
                    });
                    facts.push((true, r.sub(num_lin)));
                    facts.push((true, q));
                }
            }
            Atom::DivVar { num_lin, denom_lin } => {
                let q = LinExpr::from_atom(at.clone());
                if let (Some(p1), Some(p2)) = (
                    proves_le_p(facts, &LinExpr::from_const(1), denom_lin),
                    proves_le_p(facts, &LinExpr::zero(), num_lin),
                ) {
                    axioms.push(TheoryAxiom::DivVarBounds {
                        num: lin_to_term(num_lin),
                        denom: lin_to_term(denom_lin),
                        d_pos: p1,
                        n_nn: p2,
                    });
                    facts.push((false, q.scale(-1)));
                    facts.push((false, q.sub(num_lin)));
                    if let (Some(dp), Some(nn)) = (
                        proves_le_p(facts, &LinExpr::from_const(1), denom_lin),
                        proves_le_p(facts, &LinExpr::zero(), num_lin),
                    ) {
                        let r = LinExpr::from_atom(Atom::ModVar {
                            num_lin: num_lin.clone(),
                            denom_lin: denom_lin.clone(),
                        });
                        let qd = mul_lin_expr(&q, denom_lin);
                        axioms.push(TheoryAxiom::DivModVar {
                            num: lin_to_term(num_lin),
                            denom: lin_to_term(denom_lin),
                            d_pos: dp,
                            n_nn: nn,
                        });
                        facts.push((true, num_lin.sub(&qd).sub(&r)));
                        facts.push((false, r.scale(-1)));
                        facts.push((false, r.sub(denom_lin).add(&LinExpr::from_const(1))));
                    }
                }
                if let Some((k, p1, p2)) = proves_const_p(facts, denom_lin) {
                    if k.is_pos() {
                        if let Some(n_nn) = proves_le_p(facts, &LinExpr::zero(), num_lin) {
                            let dc = Atom::DivConst { num_lin: num_lin.clone(), denom: k.clone() };
                            let r = LinExpr::from_atom(Atom::ModConst { num_lin: num_lin.clone(), denom: k.clone() });
                            axioms.push(TheoryAxiom::DivVarConst {
                                num: lin_to_term(num_lin),
                                denom: lin_to_term(denom_lin),
                                k: k.clone(),
                                eq_lo: p1,
                                eq_hi: p2,
                                n_nn,
                            });
                            facts.push((true, q.sub(&LinExpr::from_atom(dc))));
                            facts.push((true, num_lin.sub(&q.scale_big(&k)).sub(&r)));
                            facts.push((false, r.scale(-1)));
                            facts.push((false, r.sub(&LinExpr::from_big(k.sub(&BigInt::one())))));
                        }
                    }
                }
            }
            Atom::ModVar { num_lin, denom_lin } => {
                let r = LinExpr::from_atom(at.clone());
                if proves_le_p(facts, &LinExpr::from_const(1), denom_lin).is_some() {
                    for (atom_k, coeff) in &num_lin.coeffs {
                        if coeff.is_neg_one() {
                            if let Atom::ModVar { num_lin: a_lin, denom_lin: d2_lin } = atom_k {
                                if d2_lin == denom_lin {
                                    let ra = LinExpr::from_atom(atom_k.clone());
                                    let aligned = a_lin.add(denom_lin).sub(&ra);
                                    if num_lin == &aligned {
                                        if let (Some(a_nn), Some(d_pos)) = (
                                            proves_le_p(facts, &LinExpr::zero(), a_lin),
                                            proves_le_p(facts, &LinExpr::from_const(1), denom_lin),
                                        ) {
                                            axioms.push(TheoryAxiom::ModVarAlign {
                                                a: lin_to_term(a_lin),
                                                d: lin_to_term(denom_lin),
                                                a_nn,
                                                d_pos,
                                            });
                                            facts.push((true, r.clone()));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if let (Some(d_pos), Some(n_nn)) = (
                    proves_le_p(facts, &LinExpr::from_const(1), denom_lin),
                    proves_le_p(facts, &LinExpr::zero(), num_lin),
                ) {
                    axioms.push(TheoryAxiom::ModVarBounds {
                        num: lin_to_term(num_lin),
                        denom: lin_to_term(denom_lin),
                        d_pos,
                        n_nn,
                    });
                    facts.push((false, r.scale(-1)));
                    facts.push((false, r.sub(denom_lin).add(&LinExpr::from_const(1))));
                    facts.push((false, r.sub(num_lin)));
                    if let (Some(dp), Some(nn)) = (
                        proves_le_p(facts, &LinExpr::from_const(1), denom_lin),
                        proves_le_p(facts, &LinExpr::zero(), num_lin),
                    ) {
                        let q = LinExpr::from_atom(Atom::DivVar {
                            num_lin: num_lin.clone(),
                            denom_lin: denom_lin.clone(),
                        });
                        let qd = mul_lin_expr(&q, denom_lin);
                        axioms.push(TheoryAxiom::DivModVar {
                            num: lin_to_term(num_lin),
                            denom: lin_to_term(denom_lin),
                            d_pos: dp,
                            n_nn: nn,
                        });
                        facts.push((true, num_lin.sub(&qd).sub(&r)));
                        facts.push((false, r.scale(-1)));
                        facts.push((false, r.sub(denom_lin).add(&LinExpr::from_const(1))));
                    }
                    if num_lin.constant.is_zero() && num_lin.coeffs.len() == 1 {
                        if let Some((Atom::MulVar { lhs_lin, rhs_lin }, c1)) = num_lin.coeffs.iter().next() {
                            if c1.is_one() {
                                if rhs_lin == denom_lin {
                                    if let (Some(k_nn), Some(d_pos2)) = (
                                        proves_le_p(facts, &LinExpr::zero(), lhs_lin),
                                        proves_le_p(facts, &LinExpr::from_const(1), denom_lin),
                                    ) {
                                        axioms.push(TheoryAxiom::ModVarMult {
                                            k: lin_to_term(lhs_lin),
                                            d: lin_to_term(denom_lin),
                                            swapped: false,
                                            k_nn,
                                            d_pos: d_pos2,
                                        });
                                        facts.push((true, r.clone()));
                                    }
                                } else if lhs_lin == denom_lin {
                                    if let (Some(k_nn), Some(d_pos2)) = (
                                        proves_le_p(facts, &LinExpr::zero(), rhs_lin),
                                        proves_le_p(facts, &LinExpr::from_const(1), denom_lin),
                                    ) {
                                        axioms.push(TheoryAxiom::ModVarMult {
                                            k: lin_to_term(rhs_lin),
                                            d: lin_to_term(denom_lin),
                                            swapped: true,
                                            k_nn,
                                            d_pos: d_pos2,
                                        });
                                        facts.push((true, r.clone()));
                                    }
                                }
                            }
                        }
                    }
                }
                if let Some(k) = denom_lin.is_const().filter(|k| k.is_pos()).cloned() {
                    if let (Some((p1, p2)), Some(n_nn)) = (
                        proves_eq_p(facts, denom_lin, &LinExpr::from_big(k.clone())),
                        proves_le_p(facts, &LinExpr::zero(), num_lin),
                    ) {
                        let mc = Atom::ModConst { num_lin: num_lin.clone(), denom: k.clone() };
                        let q = LinExpr::from_atom(Atom::DivConst { num_lin: num_lin.clone(), denom: k.clone() });
                        axioms.push(TheoryAxiom::ModVarConst {
                            num: lin_to_term(num_lin),
                            denom: lin_to_term(denom_lin),
                            k: k.clone(),
                            eq_lo: p1,
                            eq_hi: p2,
                            n_nn,
                        });
                        facts.push((true, r.sub(&LinExpr::from_atom(mc))));
                        facts.push((true, num_lin.sub(&q.scale_big(&k)).sub(&r)));
                        facts.push((false, r.scale(-1)));
                        facts.push((false, r.sub(&LinExpr::from_big(k.sub(&BigInt::one())))));
                    }
                }
            }
            Atom::Uninterp { name, args_lin } if name.starts_with("__load_u64_le_") => {
                axioms.push(TheoryAxiom::LoadU64Bounds {
                    name: name.clone(),
                    args: args_lin.iter().map(lin_to_term).collect(),
                });
                let u = LinExpr::from_atom(at.clone());
                facts.push((false, u.scale(-1)));
                facts.push((false, u.sub(&LinExpr::from_const(u64::MAX as i128))));
            }
            Atom::MulVar { lhs_lin, rhs_lin } => {
                saturate_one_mul_traced(at, lhs_lin, rhs_lin, &init_atoms, facts, axioms, true);
            }
            _ => {}
        }
    }

    // 2b. Checked exact-multiple division/modulo pass (`DivModExact`) AFTER `PolyEq` & `MulVar` Pass 1:
    // handles `(a * b) % b == 0`, `(a * b) / b == a`, `((a + c) * b) % b == 0`, `((a * b) * c) % b == 0`
    // for ALL signed/unsigned integers whenever `denom >= 1`.
    for at in &init_atoms {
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
            if proves_le_p(facts, &LinExpr::from_const(1), &denom_lin).is_some() {
                if let Some(q_term) = find_exact_quotient(num_lin, &denom_lin) {
                    let num_t = lin_to_term(num_lin);
                    let denom_t = lin_to_term(&denom_lin);
                    let q_lin = term_to_lin(&q_term);
                    let qd_t = Term::mul(q_term.clone(), denom_t.clone());
                    let qd_l = mul_lin_expr(&q_lin, &denom_lin);
                    if proves_eq_p(facts, num_lin, &qd_l).is_none() {
                        if let (Some(p1), Some(p2)) = (term_to_poly(&num_t), term_to_poly(&qd_t)) {
                            if p1 == p2 {
                                axioms.push(TheoryAxiom::PolyEq {
                                    lhs: num_t.clone(),
                                    rhs: qd_t,
                                });
                                facts.push((true, num_lin.sub(&qd_l)));
                            }
                        }
                    }
                    if let (Some(d_pos), Some((eq_lo, eq_hi))) = (
                        proves_le_p(facts, &LinExpr::from_const(1), &denom_lin),
                        proves_eq_p(facts, num_lin, &qd_l),
                    ) {
                        let div_l = term_to_lin(&Term::div(num_t.clone(), denom_t.clone()));
                        let mod_l = term_to_lin(&Term::rem(num_t.clone(), denom_t.clone()));
                        if proves_eq_p(facts, &div_l, &q_lin).is_none()
                            || proves_eq_p(facts, &mod_l, &LinExpr::zero()).is_none()
                        {
                            axioms.push(TheoryAxiom::DivModExact {
                                num: num_t,
                                denom: denom_t,
                                quot: q_term,
                                d_pos,
                                eq_lo,
                                eq_hi,
                            });
                            facts.push((true, div_l.sub(&q_lin)));
                            facts.push((true, mod_l));
                        }
                    }
                }
            }
        }
    }

    // 3. RangeProd 1-step unfolding BEFORE MulVar pass 2
    let rp_atoms: Vec<Atom> = all_atoms
        .iter()
        .filter(|a| matches!(a, Atom::RangeProd { .. }))
        .cloned()
        .collect();
    let mut new_mul_atoms: Vec<Atom> = Vec::new();
    for rpa in &rp_atoms {
        let Atom::RangeProd { arr, lo_lin, hi_lin } = rpa else { continue };
        if let Some(le_pf) = proves_le_p(facts, hi_lin, lo_lin) {
            axioms.push(TheoryAxiom::RangeProdEmpty {
                arr: arr.clone(),
                lo: lin_to_term(lo_lin),
                hi: lin_to_term(hi_lin),
                le_pf,
            });
            facts.push((true, LinExpr::from_atom(rpa.clone()).sub(&LinExpr::from_const(1))));
            state.unfolded_steps += 1;
        }
        for rpb in &rp_atoms {
            let Atom::RangeProd { arr: arr2, lo_lin: lo2, hi_lin: hi2 } = rpb else { continue };
            if arr != arr2 || hi2.sub(hi_lin).is_const_i128() != Some(1) {
                continue;
            }
            if let (Some(lo_eq), Some(lo_le_hi1)) = (
                proves_eq_p(facts, lo_lin, lo2),
                proves_le_p(facts, lo_lin, hi_lin),
            ) {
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
                axioms.push(TheoryAxiom::RangeProdUnfold {
                    arr: arr.clone(),
                    lo1: lin_to_term(lo_lin),
                    hi1: lin_to_term(hi_lin),
                    lo2: lin_to_term(lo2),
                    lo_eq,
                    lo_le_hi1,
                });
                facts.push((true, LinExpr::from_atom(rpb.clone()).sub(&LinExpr::from_atom(prod_atom.clone()))));
                new_mul_atoms.push(prod_atom);
                state.unfolded_steps += 1;
            }
        }
    }
    for ma in new_mul_atoms {
        all_atoms.insert(ma);
    }
    // Also collect any MulVar atoms (including nested ones) newly introduced by DivModVar / MulDistConst / PolyEq.
    let mut extra_atoms = BTreeSet::new();
    for (_, fe) in facts.iter() {
        collect_atoms_in_lin(fe, &mut extra_atoms);
    }
    for a in extra_atoms {
        if matches!(a, Atom::MulVar { .. }) {
            all_atoms.insert(a);
        }
    }

    // Fast path: if pass-1 theory axioms already close this branch, skip expensive pass-2 MulVar/MulMono saturation!
    if lia_unsat_traced(facts).is_some() {
        return all_atoms;
    }

    // 4. MulVar pass 2 (up to 2 iterations for nested MulVar / RangeProd chains & monotonicity)
    if saturate_mul_pass2_traced(&all_atoms, facts, axioms) {
        return all_atoms;
    }

    // 5. RangeCount 1-step/k-step unfolding & additivity
    let rc_atoms: Vec<Atom> = all_atoms
        .iter()
        .filter(|a| matches!(a, Atom::RangeCount { .. }))
        .cloned()
        .collect();
    for rca in &rc_atoms {
        let Atom::RangeCount { arr, needle_lin, lo_lin, hi_lin } = rca else { continue };
        if let Some(le_pf) = proves_le_p(facts, hi_lin, lo_lin) {
            axioms.push(TheoryAxiom::RangeCountEmpty {
                arr: arr.clone(),
                needle: lin_to_term(needle_lin),
                lo: lin_to_term(lo_lin),
                hi: lin_to_term(hi_lin),
                le_pf,
            });
            facts.push((true, LinExpr::from_atom(rca.clone())));
            state.unfolded_steps += 1;
        }
        for rcb in &rc_atoms {
            let Atom::RangeCount { arr: arr2, needle_lin: n2, lo_lin: lo2, hi_lin: hi2 } = rcb else {
                continue;
            };
            if arr != arr2 || needle_lin != n2 {
                continue;
            }
            if lo_lin == lo2 {
                if let Some(k) = hi2.sub(hi_lin).is_const_i128() {
                    if (1..=MAX_UNFOLD_K).contains(&k) {
                        if let Some(lo_le_hi1) = proves_le_p(facts, lo_lin, hi_lin) {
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
                            axioms.push(TheoryAxiom::RangeCountUnfold {
                                arr: arr.clone(),
                                needle: lin_to_term(needle_lin),
                                lo: lin_to_term(lo_lin),
                                hi1: lin_to_term(hi_lin),
                                k,
                                lo_le_hi1,
                            });
                            facts.push((true, LinExpr::from_atom(rcb.clone()).sub(&rhs)));
                            state.unfolded_steps += k as usize;
                        }
                    }
                }
            }
            if proves_eq_p(facts, hi_lin, lo2).is_some()
                && proves_le_p(facts, lo_lin, hi_lin).is_some()
                && proves_le_p(facts, lo2, hi2).is_some()
            {
                for rcc in &rc_atoms {
                    let Atom::RangeCount { arr: arr3, needle_lin: n3, lo_lin: lo3, hi_lin: hi3 } = rcc else {
                        continue;
                    };
                    if arr != arr3 || needle_lin != n3 {
                        continue;
                    }
                    if let (Some(mid_eq), Some(lo_eq), Some(hi_eq), Some(le1), Some(le2)) = (
                        proves_eq_p(facts, hi_lin, lo2),
                        proves_eq_p(facts, lo_lin, lo3),
                        proves_eq_p(facts, hi2, hi3),
                        proves_le_p(facts, lo_lin, hi_lin),
                        proves_le_p(facts, lo2, hi2),
                    ) {
                        axioms.push(TheoryAxiom::RangeCountAdd {
                            arr: arr.clone(),
                            needle: lin_to_term(needle_lin),
                            lo1: lin_to_term(lo_lin),
                            hi1: lin_to_term(hi_lin),
                            lo2: lin_to_term(lo2),
                            hi2: lin_to_term(hi2),
                            lo3: lin_to_term(lo3),
                            hi3: lin_to_term(hi3),
                            mid_eq,
                            lo_eq,
                            hi_eq,
                            le1,
                            le2,
                        });
                        facts.push((
                            true,
                            LinExpr::from_atom(rca.clone())
                                .add(&LinExpr::from_atom(rcb.clone()))
                                .sub(&LinExpr::from_atom(rcc.clone())),
                        ));
                    }
                }
            }
        }
    }

    // Fast early exit before O(N^2) congruence closure & bitwise saturation:
    // if facts are already LIA-UNSAT (fast untraced check), skip congruence & bitwise completely!
    {
        let (peqs, ples) = split_facts_eq_le(facts);
        if lia_unsat(&peqs, &ples) {
            return all_atoms;
        }
    }

    // 6. Congruence closure (RangeCount, Select 2-pass, Uninterp, RangeProd, ModVar + spacing, DivVar, MulVar 3-pass)
    type AtomBounds = BTreeMap<Atom, (Option<BigInt>, Option<BigInt>)>;
    let make_red = |facts: &[(bool, LinExpr)]| -> (ReducedLia, AtomBounds) {
        let (peqs, ples) = split_facts_eq_le(facts);
        let red = reduce_eqs_once(&peqs, &ples);
        let bounds = build_atom_const_bounds(&red.substs, &red.red_les);
        (red, bounds)
    };
    let fast_may_eq = |red: &ReducedLia, bounds: &AtomBounds, c1: &LinExpr, c2: &LinExpr| -> bool {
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
    };

    if rc_atoms.len() >= 2 {
        let (red, bounds) = make_red(facts);
        for i in 0..rc_atoms.len() {
            for j in (i + 1)..rc_atoms.len() {
                if let (
                    Atom::RangeCount { arr: a1, needle_lin: n1, lo_lin: l1, hi_lin: h1 },
                    Atom::RangeCount { arr: a2, needle_lin: n2, lo_lin: l2, hi_lin: h2 },
                ) = (&rc_atoms[i], &rc_atoms[j])
                {
                    if a1 == a2 {
                        let cn1 = apply_lin_subst(n1, &red.substs);
                        let cn2 = apply_lin_subst(n2, &red.substs);
                        let cl1 = apply_lin_subst(l1, &red.substs);
                        let cl2 = apply_lin_subst(l2, &red.substs);
                        let ch1 = apply_lin_subst(h1, &red.substs);
                        let ch2 = apply_lin_subst(h2, &red.substs);
                        if fast_may_eq(&red, &bounds, &cn1, &cn2)
                            && fast_may_eq(&red, &bounds, &cl1, &cl2)
                            && fast_may_eq(&red, &bounds, &ch1, &ch2)
                        {
                            if let (Some(en), Some(el), Some(eh)) = (
                                proves_eq_p(facts, n1, n2),
                                proves_eq_p(facts, l1, l2),
                                proves_eq_p(facts, h1, h2),
                            ) {
                                push_cong_if_new(&rc_atoms[i], &rc_atoms[j], vec![en, el, eh], facts, axioms);
                            }
                        }
                    }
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
        for _pass in 0..3 {
            let (red, bounds) = make_red(facts);
            if red.unsat {
                return all_atoms;
            }
            let canon_idxs: Vec<LinExpr> = sel_atoms
                .iter()
                .map(|a| match a {
                    Atom::Select { idx_lin, .. } => apply_lin_subst(idx_lin, &red.substs),
                    _ => LinExpr::zero(),
                })
                .collect();
            let canon_sels: Vec<LinExpr> = sel_atoms
                .iter()
                .map(|a| apply_lin_subst(&LinExpr::from_atom(a.clone()), &red.substs))
                .collect();
            let before = facts.len();
            for i in 0..sel_atoms.len() {
                for j in (i + 1)..sel_atoms.len() {
                    if let (
                        Atom::Select { arr: a1, idx_lin: i1 },
                        Atom::Select { arr: a2, idx_lin: i2 },
                    ) = (&sel_atoms[i], &sel_atoms[j])
                    {
                        if a1 != a2 || canon_sels[i] == canon_sels[j] {
                            continue;
                        }
                        if !fast_may_eq(&red, &bounds, &canon_idxs[i], &canon_idxs[j]) {
                            continue;
                        }
                        if let Some(ei) = proves_eq_p(facts, i1, i2) {
                            push_cong_if_new(&sel_atoms[i], &sel_atoms[j], vec![ei], facts, axioms);
                        }
                    }
                }
            }
            if facts.len() == before {
                break;
            }
        }
    }
    let uninterp_atoms: Vec<Atom> = all_atoms
        .iter()
        .filter(|a| matches!(a, Atom::Uninterp { .. }))
        .cloned()
        .collect();
    if uninterp_atoms.len() >= 2 {
        for _ in 0..uninterp_rounds(&uninterp_atoms) {
            let before = facts.len();
            let (red, bounds) = make_red(facts);
            if red.unsat {
                return all_atoms;
            }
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
                        {
                            let mut arg_eqs = Vec::with_capacity(a1.len());
                            let mut ok = true;
                            for (x, y) in a1.iter().zip(a2.iter()) {
                                if let Some(eq_p) = proves_eq_p(facts, x, y) {
                                    arg_eqs.push(eq_p);
                                } else {
                                    ok = false;
                                    break;
                                }
                            }
                            if ok {
                                push_cong_if_new(&uninterp_atoms[i], &uninterp_atoms[j], arg_eqs, facts, axioms);
                            }
                        }
                    }
                }
            }
            if facts.len() == before {
                break;
            }
        }
    }
    if rp_atoms.len() >= 2 {
        let (red, bounds) = make_red(facts);
        if red.unsat {
            return all_atoms;
        }
        for i in 0..rp_atoms.len() {
            for j in (i + 1)..rp_atoms.len() {
                if let (
                    Atom::RangeProd { arr: a1, lo_lin: l1, hi_lin: h1 },
                    Atom::RangeProd { arr: a2, lo_lin: l2, hi_lin: h2 },
                ) = (&rp_atoms[i], &rp_atoms[j])
                {
                    if a1 == a2 {
                        let cl1 = apply_lin_subst(l1, &red.substs);
                        let cl2 = apply_lin_subst(l2, &red.substs);
                        let ch1 = apply_lin_subst(h1, &red.substs);
                        let ch2 = apply_lin_subst(h2, &red.substs);
                        if fast_may_eq(&red, &bounds, &cl1, &cl2)
                            && fast_may_eq(&red, &bounds, &ch1, &ch2)
                        {
                            if let (Some(el), Some(eh)) = (
                                proves_eq_p(facts, l1, l2),
                                proves_eq_p(facts, h1, h2),
                            ) {
                                push_cong_if_new(&rp_atoms[i], &rp_atoms[j], vec![el, eh], facts, axioms);
                            }
                        }
                    }
                }
            }
        }
    }
    let mod_atoms: Vec<Atom> = all_atoms
        .iter()
        .filter(|a| matches!(a, Atom::ModVar { .. }))
        .cloned()
        .collect();
    if mod_atoms.len() >= 2 {
        let (red, bounds) = make_red(facts);
        if red.unsat {
            return all_atoms;
        }
        for i in 0..mod_atoms.len() {
            for j in (i + 1)..mod_atoms.len() {
                if let (
                    Atom::ModVar { num_lin: n1, denom_lin: d1 },
                    Atom::ModVar { num_lin: n2, denom_lin: d2 },
                ) = (&mod_atoms[i], &mod_atoms[j])
                {
                    let cn1 = apply_lin_subst(n1, &red.substs);
                    let cn2 = apply_lin_subst(n2, &red.substs);
                    let cd1 = apply_lin_subst(d1, &red.substs);
                    let cd2 = apply_lin_subst(d2, &red.substs);
                    if fast_may_eq(&red, &bounds, &cn1, &cn2)
                        && fast_may_eq(&red, &bounds, &cd1, &cd2)
                    {
                        if let (Some(en), Some(ed)) = (
                            proves_eq_p(facts, n1, n2),
                            proves_eq_p(facts, d1, d2),
                        ) {
                            push_cong_if_new(&mod_atoms[i], &mod_atoms[j], vec![en, ed], facts, axioms);
                            continue;
                        }
                    }
                    if d1 == d2 {
                        let m1 = LinExpr::from_atom(mod_atoms[i].clone());
                        let m2 = LinExpr::from_atom(mod_atoms[j].clone());
                        let cm1 = apply_lin_subst(&m1, &red.substs);
                        let cm2 = apply_lin_subst(&m2, &red.substs);
                        if !fast_may_eq(&red, &bounds, &cm1, &LinExpr::zero())
                            || !fast_may_eq(&red, &bounds, &cm2, &LinExpr::zero())
                        {
                            continue;
                        }
                        if let (Some(d_pos), Some((r1_lo, r1_hi)), Some((r2_lo, r2_hi))) = (
                            proves_le_p(facts, &LinExpr::from_const(1), d1),
                            proves_eq_p(facts, &m1, &LinExpr::zero()),
                            proves_eq_p(facts, &m2, &LinExpr::zero()),
                        ) {
                            if let Some(lt_pf) = proves_lt_p(facts, n1, n2) {
                                axioms.push(TheoryAxiom::ModVarSpacing {
                                    n1: lin_to_term(n1),
                                    n2: lin_to_term(n2),
                                    d: lin_to_term(d1),
                                    d_pos,
                                    r1_lo,
                                    r1_hi,
                                    r2_lo,
                                    r2_hi,
                                    lt_pf,
                                });
                                facts.push((false, n1.add(d1).sub(n2)));
                            } else if let Some(lt_pf) = proves_lt_p(facts, n2, n1) {
                                axioms.push(TheoryAxiom::ModVarSpacing {
                                    n1: lin_to_term(n2),
                                    n2: lin_to_term(n1),
                                    d: lin_to_term(d1),
                                    d_pos,
                                    r1_lo: r2_lo,
                                    r1_hi: r2_hi,
                                    r2_lo: r1_lo,
                                    r2_hi: r1_hi,
                                    lt_pf,
                                });
                                facts.push((false, n2.add(d1).sub(n1)));
                            }
                        }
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
    if div_atoms.len() >= 2 {
        let (red, bounds) = make_red(facts);
        if red.unsat {
            return all_atoms;
        }
        for i in 0..div_atoms.len() {
            for j in (i + 1)..div_atoms.len() {
                if let (
                    Atom::DivVar { num_lin: n1, denom_lin: d1 },
                    Atom::DivVar { num_lin: n2, denom_lin: d2 },
                ) = (&div_atoms[i], &div_atoms[j])
                {
                    let cn1 = apply_lin_subst(n1, &red.substs);
                    let cn2 = apply_lin_subst(n2, &red.substs);
                    let cd1 = apply_lin_subst(d1, &red.substs);
                    let cd2 = apply_lin_subst(d2, &red.substs);
                    if fast_may_eq(&red, &bounds, &cn1, &cn2)
                        && fast_may_eq(&red, &bounds, &cd1, &cd2)
                    {
                        if let (Some(en), Some(ed)) = (
                            proves_eq_p(facts, n1, n2),
                            proves_eq_p(facts, d1, d2),
                        ) {
                            push_cong_if_new(&div_atoms[i], &div_atoms[j], vec![en, ed], facts, axioms);
                        }
                    }
                }
            }
        }
    }
    let mul_atoms: Vec<Atom> = all_atoms
        .iter()
        .filter(|a| matches!(a, Atom::MulVar { .. }))
        .cloned()
        .collect();
    if mul_atoms.len() >= 2 {
        for _pass in 0..3 {
            let (red, bounds) = make_red(facts);
            if red.unsat {
                return all_atoms;
            }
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
            let before = facts.len();
            for i in 0..mul_atoms.len() {
                for j in (i + 1)..mul_atoms.len() {
                    if canon_muls[i] == canon_muls[j] {
                        continue;
                    }
                    if let (
                        Atom::MulVar { lhs_lin: l1, rhs_lin: r1 },
                        Atom::MulVar { lhs_lin: l2, rhs_lin: r2 },
                    ) = (&mul_atoms[i], &mul_atoms[j])
                    {
                        let (cl1, cr1) = &canon_lr[i];
                        let (cl2, cr2) = &canon_lr[j];
                        let mut matched = false;
                        if fast_may_eq(&red, &bounds, cl1, cl2)
                            && fast_may_eq(&red, &bounds, cr1, cr2)
                        {
                            if let (Some(el), Some(er)) = (
                                proves_eq_p(facts, l1, l2),
                                proves_eq_p(facts, r1, r2),
                            ) {
                                push_cong_if_new(&mul_atoms[i], &mul_atoms[j], vec![el, er], facts, axioms);
                                matched = true;
                            }
                        }
                        if !matched
                            && fast_may_eq(&red, &bounds, cl1, cr2)
                            && fast_may_eq(&red, &bounds, cr1, cl2)
                        {
                            if let (Some(el), Some(er)) = (
                                proves_eq_p(facts, l1, r2),
                                proves_eq_p(facts, r1, l2),
                            ) {
                                push_cong_if_new(&mul_atoms[i], &mul_atoms[j], vec![el, er], facts, axioms);
                            }
                        }
                    }
                }
            }
            if facts.len() == before {
                break;
            }
        }
    }

    let dc_atoms: Vec<Atom> = all_atoms
        .iter()
        .filter(|a| matches!(a, Atom::DivConst { .. }))
        .cloned()
        .collect();
    if dc_atoms.len() >= 2 {
        let (red, bounds) = make_red(facts);
        if red.unsat {
            return all_atoms;
        }
        for i in 0..dc_atoms.len() {
            for j in (i + 1)..dc_atoms.len() {
                if let (
                    Atom::DivConst { num_lin: n1, denom: d1 },
                    Atom::DivConst { num_lin: n2, denom: d2 },
                ) = (&dc_atoms[i], &dc_atoms[j])
                {
                    if d1 == d2 {
                        let cn1 = apply_lin_subst(n1, &red.substs);
                        let cn2 = apply_lin_subst(n2, &red.substs);
                        if fast_may_eq(&red, &bounds, &cn1, &cn2) {
                            if let Some(en) = proves_eq_p(facts, n1, n2) {
                                push_cong_if_new(&dc_atoms[i], &dc_atoms[j], vec![en], facts, axioms);
                            }
                        }
                    }
                }
            }
        }
    }
    let mc_atoms: Vec<Atom> = all_atoms
        .iter()
        .filter(|a| matches!(a, Atom::ModConst { .. }))
        .cloned()
        .collect();
    if mc_atoms.len() >= 2 {
        let (red, bounds) = make_red(facts);
        if red.unsat {
            return all_atoms;
        }
        for i in 0..mc_atoms.len() {
            for j in (i + 1)..mc_atoms.len() {
                if let (
                    Atom::ModConst { num_lin: n1, denom: d1 },
                    Atom::ModConst { num_lin: n2, denom: d2 },
                ) = (&mc_atoms[i], &mc_atoms[j])
                {
                    if d1 == d2 {
                        let cn1 = apply_lin_subst(n1, &red.substs);
                        let cn2 = apply_lin_subst(n2, &red.substs);
                        if fast_may_eq(&red, &bounds, &cn1, &cn2) {
                            if let Some(en) = proves_eq_p(facts, n1, n2) {
                                push_cong_if_new(&mc_atoms[i], &mc_atoms[j], vec![en], facts, axioms);
                            }
                        }
                    }
                }
            }
        }
    }

    saturate_bitwise_traced(&all_atoms, facts, axioms);

    // Re-check `ModConst` small-range reduction (`0 <= num < denom => num % denom == num`)
    // and `ModConst` congruence after bitwise saturation!
    for at in &mc_atoms {
        if let Atom::ModConst { num_lin, denom } = at {
            if denom.is_pos() {
                let r = LinExpr::from_atom(at.clone());
                if proves_eq_p(facts, &r, num_lin).is_none() {
                    if let (Some(base_nn), Some(base_lt)) = (
                        proves_le_p(facts, &LinExpr::zero(), num_lin),
                        proves_lt_p(facts, num_lin, &LinExpr::from_big(denom.clone())),
                    ) {
                        let q = LinExpr::from_atom(Atom::DivConst {
                            num_lin: num_lin.clone(),
                            denom: denom.clone(),
                        });
                        axioms.push(TheoryAxiom::ModConstPeriod {
                            num: lin_to_term(num_lin),
                            denom: denom.clone(),
                            k: BigInt::zero(),
                            base_nn,
                            base_lt,
                        });
                        facts.push((true, r.sub(num_lin)));
                        facts.push((true, q));
                    }
                }
            }
        }
    }
    if mc_atoms.len() >= 2 {
        let (red, bounds) = make_red(facts);
        if !red.unsat {
            for i in 0..mc_atoms.len() {
                for j in (i + 1)..mc_atoms.len() {
                    if let (
                        Atom::ModConst { num_lin: n1, denom: d1 },
                        Atom::ModConst { num_lin: n2, denom: d2 },
                    ) = (&mc_atoms[i], &mc_atoms[j])
                    {
                        if d1 == d2 {
                            let cn1 = apply_lin_subst(n1, &red.substs);
                            let cn2 = apply_lin_subst(n2, &red.substs);
                            if fast_may_eq(&red, &bounds, &cn1, &cn2) {
                                if let Some(en) = proves_eq_p(facts, n1, n2) {
                                    push_cong_if_new(&mc_atoms[i], &mc_atoms[j], vec![en], facts, axioms);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    all_atoms
}

/// A fast test before the exact one: `false` only if the parts of `cond` with a known value cannot
/// give `cond` a value.
fn cond_may_have_value(cond: &Formula, value: &dyn Fn(&Formula) -> Option<bool>) -> bool {
    fn eval(f: &Formula, value: &dyn Fn(&Formula) -> Option<bool>) -> Option<bool> {
        if let Some(v) = value(f) {
            return Some(v);
        }
        let join = |parts: &[Formula], stop: bool| {
            let mut all = true;
            for p in parts {
                match eval(p, value) {
                    Some(v) if v == stop => return Some(stop),
                    Some(_) => {}
                    None => all = false,
                }
            }
            all.then_some(!stop)
        };
        match f {
            Formula::Not(inner) => eval(inner, value).map(|v| !v),
            Formula::And(parts) => join(parts, false),
            Formula::Or(parts) => join(parts, true),
            Formula::Implies(a, b) => match (eval(a, value), eval(b, value)) {
                (Some(false), _) | (_, Some(true)) => Some(true),
                (Some(true), b) => b,
                (None, _) => None,
            },
            _ => None,
        }
    }
    eval(cond, value).is_some()
}

pub(super) fn push_cong_if_new(
    a1: &Atom,
    a2: &Atom,
    arg_eqs: Vec<(LiaProof, LiaProof)>,
    facts: &mut Vec<(bool, LinExpr)>,
    axioms: &mut Vec<TheoryAxiom>,
) {
    let l1 = LinExpr::from_atom(a1.clone());
    let l2 = LinExpr::from_atom(a2.clone());
    if proves_eq_p(facts, &l1, &l2).is_some() {
        return;
    }
    axioms.push(TheoryAxiom::Congruence {
        t1: atom_to_term(a1),
        t2: atom_to_term(a2),
        arg_eqs,
    });
    facts.push((true, l1.sub(&l2)));
}
