//! Exact multivariate polynomial canonicalization and exact quotient extraction.

use super::lin::{atom_to_term, lin_to_term, term_to_lin, Atom, LinExpr};
use crate::bigint::BigInt;
use crate::logic::Term;
use std::collections::BTreeMap;

const MAX_POLY_DEGREE: u32 = 8;
const MAX_POLY_TERMS: usize = 128;

/// Exact multivariate polynomial over `BigInt`, mapping sorted monomials (multisets of non-`MulVar`
/// base `Atom`s) to non-zero `BigInt` coefficients.
pub(crate) type Monomial = BTreeMap<Atom, u32>;
pub(crate) type Poly = BTreeMap<Monomial, BigInt>;

pub(super) fn monomial_degree(m: &Monomial) -> u32 {
    m.values().copied().fold(0u32, |acc, e| acc.saturating_add(e))
}

fn poly_const(c: BigInt) -> Poly {
    let mut p = BTreeMap::new();
    if !c.is_zero() {
        p.insert(BTreeMap::new(), c);
    }
    p
}

fn poly_atom(a: Atom) -> Poly {
    let mut m = BTreeMap::new();
    m.insert(a, 1);
    let mut p = BTreeMap::new();
    p.insert(m, BigInt::one());
    p
}

fn poly_add(a: &Poly, b: &Poly) -> Option<Poly> {
    let mut out = a.clone();
    for (m, c) in b {
        let next = match out.get(m) {
            Some(cur) => cur.add(c),
            None => c.clone(),
        };
        if next.is_zero() {
            out.remove(m);
        } else {
            out.insert(m.clone(), next);
        }
        if out.len() > MAX_POLY_TERMS {
            return None;
        }
    }
    Some(out)
}

fn poly_sub(a: &Poly, b: &Poly) -> Option<Poly> {
    let mut out = a.clone();
    for (m, c) in b {
        let neg = c.neg_val();
        let next = match out.get(m) {
            Some(cur) => cur.add(&neg),
            None => neg,
        };
        if next.is_zero() {
            out.remove(m);
        } else {
            out.insert(m.clone(), next);
        }
        if out.len() > MAX_POLY_TERMS {
            return None;
        }
    }
    Some(out)
}

fn poly_scale(a: &Poly, k: &BigInt) -> Poly {
    if k.is_zero() {
        return BTreeMap::new();
    }
    let mut out = BTreeMap::new();
    for (m, c) in a {
        let nv = c.mul(k);
        if !nv.is_zero() {
            out.insert(m.clone(), nv);
        }
    }
    out
}

pub(super) fn poly_mul(a: &Poly, b: &Poly) -> Option<Poly> {
    if a.is_empty() || b.is_empty() {
        return Some(BTreeMap::new());
    }
    let mut out: Poly = BTreeMap::new();
    for (ma, ca) in a {
        let da = monomial_degree(ma);
        for (mb, cb) in b {
            if da.saturating_add(monomial_degree(mb)) > MAX_POLY_DEGREE {
                return None;
            }
            let mut prod_m = ma.clone();
            for (atom, &e) in mb {
                *prod_m.entry(atom.clone()).or_insert(0) += e;
            }
            let prod_c = ca.mul(cb);
            let next = match out.get(&prod_m) {
                Some(cur) => cur.add(&prod_c),
                None => prod_c,
            };
            if next.is_zero() {
                out.remove(&prod_m);
            } else {
                out.insert(prod_m, next);
            }
            if out.len() > MAX_POLY_TERMS {
                return None;
            }
        }
    }
    Some(out)
}

pub(crate) fn atom_to_poly(a: &Atom) -> Option<Poly> {
    match a {
        Atom::MulVar { lhs_lin, rhs_lin } => {
            poly_mul(&lin_to_poly(lhs_lin)?, &lin_to_poly(rhs_lin)?)
        }
        other => Some(poly_atom(other.clone())),
    }
}

pub(crate) fn lin_to_poly(l: &LinExpr) -> Option<Poly> {
    let mut acc = poly_const(l.constant.clone());
    for (a, c) in &l.coeffs {
        let ap = atom_to_poly(a)?;
        let scaled = poly_scale(&ap, c);
        acc = poly_add(&acc, &scaled)?;
    }
    Some(acc)
}

pub(crate) fn term_to_poly(t: &Term) -> Option<Poly> {
    match t {
        Term::Int(v) => Some(poly_const(v.clone())),
        Term::Add(a, b) => poly_add(&term_to_poly(a)?, &term_to_poly(b)?),
        Term::Sub(a, b) => poly_sub(&term_to_poly(a)?, &term_to_poly(b)?),
        Term::Mul(a, b) => poly_mul(&term_to_poly(a)?, &term_to_poly(b)?),
        _ => lin_to_poly(&term_to_lin(t)),
    }
}

/// Deterministic canonical `Term` for a polynomial `p`:
/// each monomial is left-associated in sorted `Atom` order (`((x_1 * x_2) * ...)`).
pub(crate) fn poly_to_canon_term(p: &Poly) -> Option<Term> {
    if p.is_empty() {
        return Some(Term::int(0));
    }
    let mut acc: Option<Term> = None;
    for (m, c) in p {
        let term = if m.is_empty() {
            Term::Int(c.clone())
        } else {
            let mut m_acc: Option<Term> = None;
            for (atom, &exp) in m {
                let at = atom_to_term(atom);
                for _ in 0..exp {
                    m_acc = Some(match m_acc {
                        None => at.clone(),
                        Some(prev) => Term::mul(prev, at.clone()),
                    });
                }
            }
            let mt = m_acc.unwrap();
            if c.is_one() {
                mt
            } else {
                Term::mul(Term::Int(c.clone()), mt)
            }
        };
        acc = Some(match acc {
            None => term,
            Some(prev) => Term::add(prev, term),
        });
    }
    Some(acc.unwrap_or_else(|| Term::int(0)))
}

/// Discover an exact polynomial/structural quotient `q` such that `num == q * denom` in $\mathbb{Z}$.
pub(crate) fn find_exact_quotient(num_lin: &LinExpr, denom_lin: &LinExpr) -> Option<Term> {
    if denom_lin.is_const().is_some_and(BigInt::is_zero) {
        return None;
    }
    // Fast structural check 1: `num == k * denom`
    if let Some(c_num) = num_lin.is_const() {
        if let Some(c_den) = denom_lin.is_const() {
            return c_num.div_exact(c_den).map(Term::Int);
        }
        if c_num.is_zero() {
            return Some(Term::int(0));
        }
    }
    if num_lin.coeffs.len() == denom_lin.coeffs.len() && !denom_lin.coeffs.is_empty() {
        if let Some((a0, c_d)) = denom_lin.coeffs.iter().next() {
            if let Some(c_n) = num_lin.coeffs.get(a0) {
                if let Some(k) = c_n.div_exact(c_d) {
                    if &denom_lin.scale_big(&k) == num_lin {
                        return Some(Term::Int(k));
                    }
                }
            }
        }
    }
    // Fast structural check 2: linear combination of `MulVar`s each having `denom_lin` as a factor
    if num_lin.constant.is_zero() && !num_lin.coeffs.is_empty() {
        let mut q_lin = LinExpr::zero();
        let mut all_matched = true;
        for (at, c) in &num_lin.coeffs {
            match at {
                Atom::MulVar { lhs_lin, rhs_lin } if rhs_lin == denom_lin => {
                    q_lin = q_lin.add(&lhs_lin.scale_big(c));
                }
                Atom::MulVar { lhs_lin, rhs_lin } if lhs_lin == denom_lin => {
                    q_lin = q_lin.add(&rhs_lin.scale_big(c));
                }
                _ => {
                    all_matched = false;
                    break;
                }
            }
        }
        if all_matched {
            return Some(lin_to_term(&q_lin));
        }
    }
    // General monomial-divisor check in `Poly`: if `denom` expands to a single non-zero monomial
    // `c_d * M_d`, check whether every monomial of `num` is exactly divisible by `c_d * M_d`!
    let p_num = lin_to_poly(num_lin)?;
    let p_den = lin_to_poly(denom_lin)?;
    if p_den.len() == 1 {
        let (md, cd) = p_den.iter().next().unwrap();
        let mut p_quot: Poly = BTreeMap::new();
        for (mn, cn) in &p_num {
            let cq = cn.div_exact(cd)?;
            let mut mq = mn.clone();
            for (atom, &ed) in md {
                let en = mq.get(atom).copied().unwrap_or(0);
                if en < ed {
                    return None;
                }
                if en == ed {
                    mq.remove(atom);
                } else {
                    mq.insert(atom.clone(), en - ed);
                }
            }
            if !cq.is_zero() {
                p_quot.insert(mq, cq);
            }
        }
        return poly_to_canon_term(&p_quot);
    }
    None
}
