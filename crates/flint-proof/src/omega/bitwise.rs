//! Bitwise and variable-shift LIA range/algebraic saturation and congruence helpers.

use super::bounds::{find_explicit_upper_bound, match_pow2_multiple};
use super::lia::{proves_lin_const, proves_lin_eq, proves_lin_le, proves_lin_lt};
use super::lin::{mul_lin_expr, Atom, LinExpr};
use crate::bigint::BigInt;
use std::collections::BTreeSet;

fn find_pow2_ub_k(eqs: &[LinExpr], les: &[LinExpr], a: &LinExpr, b: &LinExpr) -> Option<u32> {
    if let (Some(ua), Some(ub)) = (
        find_explicit_upper_bound(les, a),
        find_explicit_upper_bound(les, b),
    ) {
        if !ua.is_neg() && !ub.is_neg() {
            let m = ua.max(ub);
            let k = m.bit_len() as u32;
            if k <= 128 {
                let bound = LinExpr::from_big(BigInt::pow2(k));
                if proves_lin_lt(eqs, les, a, &bound) && proves_lin_lt(eqs, les, b, &bound) {
                    return Some(k);
                }
            }
        }
    }
    for &k in &[8u32, 16, 32, 64, 128] {
        let bound = LinExpr::from_big(BigInt::pow2(k));
        if proves_lin_lt(eqs, les, a, &bound) && proves_lin_lt(eqs, les, b, &bound) {
            return Some(k);
        }
    }
    None
}

pub(super) fn saturate_bitwise_lia(all_atoms: &BTreeSet<Atom>, eqs: &mut Vec<LinExpr>, les: &mut Vec<LinExpr>) {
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
    let mut add_id_done: BTreeSet<(LinExpr, LinExpr)> = BTreeSet::new();
    let mut eqid_done: BTreeSet<usize> = BTreeSet::new();
    let mut range_done: BTreeSet<usize> = BTreeSet::new();
    let mut p2ub_done: BTreeSet<usize> = BTreeSet::new();
    let mut disj_done: BTreeSet<usize> = BTreeSet::new();

    let max_passes = if bit_atoms.len() > 1 { 2 } else { 1 };
    for _pass in 0..max_passes {
        let before = eqs.len() + les.len();
        for (ai, at) in bit_atoms.iter().enumerate() {
            let r = LinExpr::from_atom(at.clone());
            match at {
                Atom::BitAnd { lhs_lin, rhs_lin } => {
                    if !eqid_done.contains(&ai) {
                        if proves_lin_eq(eqs, les, lhs_lin, rhs_lin) {
                            eqid_done.insert(ai);
                            eqs.push(r.sub(lhs_lin));
                        } else if proves_lin_eq(eqs, les, lhs_lin, &zero)
                            || proves_lin_eq(eqs, les, rhs_lin, &zero)
                        {
                            eqid_done.insert(ai);
                            eqs.push(r.clone());
                        }
                    }
                    if range_done.contains(&ai)
                        || (proves_lin_le(eqs, les, &zero, lhs_lin)
                            && proves_lin_le(eqs, les, &zero, rhs_lin))
                    {
                        if range_done.insert(ai) {
                            les.push(r.scale(-1));
                            les.push(r.sub(lhs_lin));
                            les.push(r.sub(rhs_lin));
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
                        if (has_or || has_xor) && add_id_done.insert(pair) {
                            let bor = LinExpr::from_atom(Atom::BitOr {
                                lhs_lin: lhs_lin.clone(),
                                rhs_lin: rhs_lin.clone(),
                            });
                            let bxor = LinExpr::from_atom(Atom::BitXor {
                                lhs_lin: lhs_lin.clone(),
                                rhs_lin: rhs_lin.clone(),
                            });
                            let sum = lhs_lin.add(rhs_lin);
                            eqs.push(r.add(&bor).sub(&sum));
                            eqs.push(bxor.add(&r.scale(2)).sub(&sum));
                        }
                        if !disj_done.contains(&ai) {
                            for (lo_s, hi_s) in [(lhs_lin, rhs_lin), (rhs_lin, lhs_lin)] {
                                if let Some((k, q)) = match_pow2_multiple(hi_s) {
                                    let p = LinExpr::from_const(1i128 << k);
                                    if proves_lin_le(eqs, les, &zero, &q)
                                        && proves_lin_lt(eqs, les, lo_s, &p)
                                    {
                                        disj_done.insert(ai);
                                        eqs.push(r.clone());
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                Atom::BitOr { lhs_lin, rhs_lin } => {
                    if !eqid_done.contains(&ai) {
                        if proves_lin_eq(eqs, les, lhs_lin, rhs_lin) {
                            eqid_done.insert(ai);
                            eqs.push(r.sub(lhs_lin));
                        } else if proves_lin_eq(eqs, les, lhs_lin, &zero) {
                            eqid_done.insert(ai);
                            eqs.push(r.sub(rhs_lin));
                        } else if proves_lin_eq(eqs, les, rhs_lin, &zero) {
                            eqid_done.insert(ai);
                            eqs.push(r.sub(lhs_lin));
                        }
                    }
                    if range_done.contains(&ai)
                        || (proves_lin_le(eqs, les, &zero, lhs_lin)
                            && proves_lin_le(eqs, les, &zero, rhs_lin))
                    {
                        if range_done.insert(ai) {
                            les.push(lhs_lin.sub(&r));
                            les.push(rhs_lin.sub(&r));
                            les.push(r.sub(&lhs_lin.add(rhs_lin)));
                        }
                        if !p2ub_done.contains(&ai) {
                            if let Some(k) = find_pow2_ub_k(eqs, les, lhs_lin, rhs_lin) {
                                p2ub_done.insert(ai);
                                les.push(r.sub(&LinExpr::from_big(BigInt::pow2(k).sub(&BigInt::one()))));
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
                        if (has_and || has_xor) && add_id_done.insert(pair) {
                            let band = LinExpr::from_atom(Atom::BitAnd {
                                lhs_lin: lhs_lin.clone(),
                                rhs_lin: rhs_lin.clone(),
                            });
                            let bxor = LinExpr::from_atom(Atom::BitXor {
                                lhs_lin: lhs_lin.clone(),
                                rhs_lin: rhs_lin.clone(),
                            });
                            let sum = lhs_lin.add(rhs_lin);
                            eqs.push(band.add(&r).sub(&sum));
                            eqs.push(bxor.add(&band.scale(2)).sub(&sum));
                        }
                        if !disj_done.contains(&ai) {
                            for (lo_s, hi_s) in [(lhs_lin, rhs_lin), (rhs_lin, lhs_lin)] {
                                if let Some((k, q)) = match_pow2_multiple(hi_s) {
                                    let p = LinExpr::from_const(1i128 << k);
                                    if proves_lin_le(eqs, les, &zero, &q)
                                        && proves_lin_lt(eqs, les, lo_s, &p)
                                    {
                                        disj_done.insert(ai);
                                        eqs.push(r.sub(&lhs_lin.add(rhs_lin)));
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                Atom::BitXor { lhs_lin, rhs_lin } => {
                    if !eqid_done.contains(&ai) {
                        if proves_lin_eq(eqs, les, lhs_lin, rhs_lin) {
                            eqid_done.insert(ai);
                            eqs.push(r.clone());
                        } else if proves_lin_eq(eqs, les, lhs_lin, &zero) {
                            eqid_done.insert(ai);
                            eqs.push(r.sub(rhs_lin));
                        } else if proves_lin_eq(eqs, les, rhs_lin, &zero) {
                            eqid_done.insert(ai);
                            eqs.push(r.sub(lhs_lin));
                        }
                    }
                    if range_done.contains(&ai)
                        || (proves_lin_le(eqs, les, &zero, lhs_lin)
                            && proves_lin_le(eqs, les, &zero, rhs_lin))
                    {
                        if range_done.insert(ai) {
                            les.push(r.scale(-1));
                            les.push(r.sub(&lhs_lin.add(rhs_lin)));
                            les.push(lhs_lin.sub(rhs_lin).sub(&r));
                            les.push(rhs_lin.sub(lhs_lin).sub(&r));
                        }
                        if !p2ub_done.contains(&ai) {
                            if let Some(k) = find_pow2_ub_k(eqs, les, lhs_lin, rhs_lin) {
                                p2ub_done.insert(ai);
                                les.push(r.sub(&LinExpr::from_big(BigInt::pow2(k).sub(&BigInt::one()))));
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
                        if (has_and || has_or) && add_id_done.insert(pair) {
                            let band = LinExpr::from_atom(Atom::BitAnd {
                                lhs_lin: lhs_lin.clone(),
                                rhs_lin: rhs_lin.clone(),
                            });
                            let bor = LinExpr::from_atom(Atom::BitOr {
                                lhs_lin: lhs_lin.clone(),
                                rhs_lin: rhs_lin.clone(),
                            });
                            let sum = lhs_lin.add(rhs_lin);
                            eqs.push(band.add(&bor).sub(&sum));
                            eqs.push(r.add(&band.scale(2)).sub(&sum));
                        }
                        if !disj_done.contains(&ai) {
                            for (lo_s, hi_s) in [(lhs_lin, rhs_lin), (rhs_lin, lhs_lin)] {
                                if let Some((k, q)) = match_pow2_multiple(hi_s) {
                                    let p = LinExpr::from_const(1i128 << k);
                                    if proves_lin_le(eqs, les, &zero, &q)
                                        && proves_lin_lt(eqs, les, lo_s, &p)
                                    {
                                        disj_done.insert(ai);
                                        eqs.push(r.sub(&lhs_lin.add(rhs_lin)));
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                Atom::Shr { lhs_lin, shift_lin } => {
                    if proves_lin_le(eqs, les, &zero, lhs_lin)
                        && proves_lin_le(eqs, les, &zero, shift_lin)
                    {
                        les.push(r.scale(-1));
                        les.push(r.sub(lhs_lin));
                        if let Some(k) = proves_lin_const(eqs, les, shift_lin).and_then(|v| v.to_i128()) {
                            if (0..=63).contains(&k) {
                                if k == 0 {
                                    eqs.push(r.sub(lhs_lin));
                                } else {
                                    let p = BigInt::pow2(k as u32);
                                    les.push(r.scale_big(&p).sub(lhs_lin));
                                    les.push(lhs_lin.sub(&r.scale_big(&p)).sub(&LinExpr::from_big(p.sub(&BigInt::one()))));
                                    let dc = LinExpr::from_atom(Atom::DivConst {
                                        num_lin: lhs_lin.clone(),
                                        denom: p,
                                    });
                                    eqs.push(r.sub(&dc));
                                }
                            }
                        } else if let Some(neg_lb) = find_explicit_upper_bound(les, &shift_lin.scale(-1)).and_then(|v| v.to_i128()) {
                            let k = -neg_lb;
                            if (1..=63).contains(&k) && proves_lin_le(eqs, les, &LinExpr::from_const(k), shift_lin) {
                                les.push(r.scale_big(&BigInt::pow2(k as u32)).sub(lhs_lin));
                            }
                        } else if proves_lin_le(eqs, les, &one, shift_lin) {
                            les.push(r.scale(2).sub(lhs_lin));
                        }
                        // `(x << s) >> s == x`
                        if lhs_lin.constant.is_zero() && lhs_lin.coeffs.len() == 1 {
                            if let Some((Atom::Shl { lhs_lin: x, shift_lin: s2 }, c1)) =
                                lhs_lin.coeffs.iter().next()
                            {
                                if c1.is_one() && s2 == shift_lin && proves_lin_le(eqs, les, &zero, x) {
                                    eqs.push(r.sub(x));
                                }
                            }
                        }
                        // `(x >> s) == x / (1 << s)` when `DivVar(x, Shl(1, s))` exists
                        let pow2 = LinExpr::from_atom(Atom::Shl {
                            lhs_lin: one.clone(),
                            shift_lin: shift_lin.clone(),
                        });
                        let dv = Atom::DivVar {
                            num_lin: lhs_lin.clone(),
                            denom_lin: pow2.clone(),
                        };
                        if all_atoms.contains(&dv) {
                            eqs.push(r.sub(&LinExpr::from_atom(dv)));
                            les.push(one.sub(&pow2));
                        }
                    }
                }
                Atom::Shl { lhs_lin, shift_lin } => {
                    if proves_lin_le(eqs, les, &zero, lhs_lin)
                        && proves_lin_le(eqs, les, &zero, shift_lin)
                    {
                        les.push(lhs_lin.sub(&r));
                        if let Some(k) = proves_lin_const(eqs, les, shift_lin).and_then(|v| v.to_i128()) {
                            if (0..=63).contains(&k) {
                                eqs.push(r.sub(&lhs_lin.scale_big(&BigInt::pow2(k as u32))));
                            }
                        } else {
                            if let Some(ub) = find_explicit_upper_bound(les, shift_lin).and_then(|v| v.to_i128()) {
                                if (0..=63).contains(&ub)
                                    && proves_lin_le(eqs, les, shift_lin, &LinExpr::from_const(ub))
                                {
                                    les.push(r.sub(&lhs_lin.scale_big(&BigInt::pow2(ub as u32))));
                                }
                            }
                            if let Some(neg_lb) = find_explicit_upper_bound(les, &shift_lin.scale(-1)).and_then(|v| v.to_i128()) {
                                let k = -neg_lb;
                                if (1..=63).contains(&k)
                                    && proves_lin_le(eqs, les, &LinExpr::from_const(k), shift_lin)
                                {
                                    les.push(lhs_lin.scale_big(&BigInt::pow2(k as u32)).sub(&r));
                                }
                            } else if proves_lin_le(eqs, les, &one, shift_lin) {
                                les.push(lhs_lin.scale(2).sub(&r));
                            }
                        }
                        // `((x >> s) << s) <= x`
                        if lhs_lin.constant.is_zero() && lhs_lin.coeffs.len() == 1 {
                            if let Some((Atom::Shr { lhs_lin: x, shift_lin: s2 }, c1)) =
                                lhs_lin.coeffs.iter().next()
                            {
                                if c1.is_one() && s2 == shift_lin && proves_lin_le(eqs, les, &zero, x) {
                                    les.push(r.sub(x));
                                }
                            }
                        }
                        // `x << s == x * (1 << s)` when `MulVar(x, 1 << s)` exists
                        let pow2 = LinExpr::from_atom(Atom::Shl {
                            lhs_lin: one.clone(),
                            shift_lin: shift_lin.clone(),
                        });
                        let mul_e = mul_lin_expr(lhs_lin, &pow2);
                        if let Some((ma, _)) = mul_e.coeffs.iter().next() {
                            if mul_e.coeffs.len() == 1 && all_atoms.contains(ma) {
                                eqs.push(r.sub(&mul_e));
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
                let same = match (&bit_atoms[i], &bit_atoms[j]) {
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
                        ((l1 == l2 || proves_lin_eq(eqs, les, l1, l2))
                            && (r1 == r2 || proves_lin_eq(eqs, les, r1, r2)))
                            || ((l1 == r2 || proves_lin_eq(eqs, les, l1, r2))
                                && (r1 == l2 || proves_lin_eq(eqs, les, r1, l2)))
                    }
                    (
                        Atom::Shl { lhs_lin: l1, shift_lin: s1 },
                        Atom::Shl { lhs_lin: l2, shift_lin: s2 },
                    )
                    | (
                        Atom::Shr { lhs_lin: l1, shift_lin: s1 },
                        Atom::Shr { lhs_lin: l2, shift_lin: s2 },
                    ) => {
                        (l1 == l2 || proves_lin_eq(eqs, les, l1, l2))
                            && (s1 == s2 || proves_lin_eq(eqs, les, s1, s2))
                    }
                    _ => false,
                };
                if same {
                    let a1 = LinExpr::from_atom(bit_atoms[i].clone());
                    let a2 = LinExpr::from_atom(bit_atoms[j].clone());
                    if !proves_lin_eq(eqs, les, &a1, &a2) {
                        eqs.push(a1.sub(&a2));
                    }
                }
            }
        }
        if eqs.len() + les.len() == before {
            break;
        }
    }
}
