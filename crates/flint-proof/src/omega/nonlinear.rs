//! Products of two known inequalities, for goals that need nonlinear arithmetic.
//!
//! From `p >= 0` and `q >= 0` follows `p * q >= 0`. The product, written as a sum of monomials, is
//! a new linear fact about these monomials. For example `a < n` and `0 <= c` give
//! `(n - 1 - a) * c >= 0`, which is `a * c + c <= n * c`.
//!
//! This module only chooses the pairs. The traced prover logs each one as `MulNonNeg` (with a
//! linear proof for each factor) and `PolyEq`, which the independent checker had before.

use super::lin::{atom_to_term, mul_lin_expr, term_to_lin, Atom, LinExpr};
use super::poly::{lin_to_poly, monomial_degree, poly_mul, poly_to_canon_term, Monomial, Poly};
use super::lia::proves_lin_le;
use crate::bigint::BigInt;
use crate::logic::Term;
use std::collections::{BTreeMap, BTreeSet};

const MAX_PRODUCTS: usize = 256;
const MAX_MONOMIALS: usize = 96;
const MAX_FACTORS: usize = 64;
const MAX_FACTOR_TERMS: usize = 6;
const MAX_DEGREE: u32 = 4;

/// `p >= 0` and `q >= 0`, and the canonical form of `p * q`.
pub(crate) struct Product {
    pub p: LinExpr,
    pub q: LinExpr,
    pub value: LinExpr,
}

fn is_zero_or_linear(m: &Monomial) -> bool {
    monomial_degree(m) <= 1
}

/// `m` and the monomials of degree 2 or more that divide it.
fn add_divisors(m: &Monomial, out: &mut BTreeSet<Monomial>) {
    if is_zero_or_linear(m) || out.len() >= MAX_MONOMIALS || !out.insert(m.clone()) {
        return;
    }
    for a in m.keys() {
        add_divisors(&without(m, a), out);
    }
}

fn without(m: &Monomial, a: &Atom) -> Monomial {
    let mut r = m.clone();
    match r.get_mut(a) {
        Some(e) if *e > 1 => *e -= 1,
        _ => {
            r.remove(a);
        }
    }
    r
}

/// Constant bounds of each atom from `les`, also through other atoms: `a < n` and `n <= 9` give
/// `a <= 8`. A wrong bound is not possible to use: each factor gets its own linear proof.
fn constant_bounds(les: &[LinExpr], eqs: &[LinExpr]) -> BTreeMap<Atom, (Option<BigInt>, Option<BigInt>)> {
    let mut b: BTreeMap<Atom, (Option<BigInt>, Option<BigInt>)> = BTreeMap::new();
    let rows: Vec<LinExpr> = les
        .iter()
        .cloned()
        .chain(eqs.iter().flat_map(|e| [e.clone(), e.neg()]))
        .filter(|l| !l.coeffs.is_empty() && l.coeffs.len() <= MAX_FACTOR_TERMS)
        .collect();
    for _ in 0..4 {
        let mut changed = false;
        for l in &rows {
            for (x, cx) in &l.coeffs {
                // `cx * x <= -(constant + the least value of the other terms)`
                let mut rest = Some(l.constant.clone());
                for (y, cy) in &l.coeffs {
                    if y != x {
                        let (lo, hi) = b.get(y).cloned().unwrap_or((None, None));
                        let end = if cy.is_pos() { lo } else { hi };
                        rest = match (rest, end) {
                            (Some(r), Some(v)) => Some(r.add(&cy.mul(&v))),
                            _ => None,
                        };
                    }
                }
                let Some(rest) = rest else { continue };
                let e = b.entry(x.clone()).or_insert((None, None));
                if cx.is_pos() {
                    let hi = rest.neg_val().div_floor_pos(cx);
                    if e.1.as_ref().is_none_or(|old| &hi < old) {
                        e.1 = Some(hi);
                        changed = true;
                    }
                } else {
                    // `x >= rest / |cx|`, rounded up
                    let lo = rest.neg_val().div_floor_pos(&cx.neg_val()).neg_val();
                    if e.0.as_ref().is_none_or(|old| &lo > old) {
                        e.0 = Some(lo);
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    b
}

/// The products that can help to refute `eqs` and `les`. `deep` also lets a product make monomials
/// that are not in the facts.
pub(crate) fn useful_products(eqs: &[LinExpr], les: &[LinExpr], deep: bool) -> Vec<Product> {
    // The monomials of the facts, and their divisors.
    let mut atoms: BTreeSet<&Atom> = BTreeSet::new();
    for l in eqs.iter().chain(les) {
        atoms.extend(l.coeffs.keys().filter(|a| matches!(a, Atom::MulVar { .. })));
    }
    let mut monomials: BTreeSet<Monomial> = BTreeSet::new();
    for a in atoms {
        let Some(p) = super::atom_to_poly(a) else { continue };
        for m in p.keys().filter(|m| monomial_degree(m) <= MAX_DEGREE) {
            add_divisors(m, &mut monomials);
        }
    }
    if monomials.is_empty() || monomials.len() >= MAX_MONOMIALS {
        return Vec::new();
    }
    let vars: BTreeSet<Atom> = monomials.iter().flat_map(|m| m.keys().cloned()).collect();
    if deep {
        let top = monomials.iter().map(monomial_degree).max().unwrap_or(2).min(3);
        let mut level: BTreeSet<Monomial> = [Monomial::new()].into();
        for degree in 1..=top {
            let mut next = BTreeSet::new();
            for m in &level {
                for v in &vars {
                    let mut m = m.clone();
                    *m.entry(v.clone()).or_insert(0) += 1;
                    next.insert(m);
                }
            }
            if monomials.len() + next.len() >= MAX_MONOMIALS {
                break;
            }
            if degree >= 2 {
                monomials.extend(next.iter().cloned());
            }
            level = next;
        }
    }
    let fits = |p: &Poly| p.keys().all(|m| is_zero_or_linear(m) || monomials.contains(m));
    let in_products = |p: &Poly| p.keys().any(|m| m.keys().any(|a| vars.contains(a)));

    // The factors: each fact as `p >= 0`, and the constant bounds of the variables.
    let mut factors: Vec<(usize, LinExpr, Poly)> = Vec::new();
    let mut seen: BTreeSet<Poly> = BTreeSet::new();
    // The rank says what is more useful: a fact about two variables, then a sign, then a bound.
    let mut add = |rank: usize, l: LinExpr| {
        if l.coeffs.is_empty() || l.coeffs.len() > MAX_FACTOR_TERMS || factors.len() >= MAX_FACTORS {
            return;
        }
        let Some(p) = lin_to_poly(&l) else { return };
        let constant = p.keys().all(|m| m.is_empty());
        if !constant && in_products(&p) && fits(&p) && seen.insert(p.clone()) {
            factors.push((rank, l, p));
        }
    };
    let bounds = constant_bounds(les, eqs);
    for v in &vars {
        let x = LinExpr::from_atom(v.clone());
        if let Some((lo, hi)) = bounds.get(v) {
            if let Some(lo) = lo {
                if !lo.is_neg() {
                    add(1, x.clone());
                }
                add(2, x.sub(&LinExpr::from_big(lo.clone())));
            }
            if let Some(hi) = hi {
                add(2, LinExpr::from_big(hi.clone()).sub(&x));
            }
        }
    }
    // Facts about one variable are weaker than its bounds, or equal to them.
    for l in les.iter().filter(|l| l.coeffs.len() > 1) {
        add(0, l.neg());
    }
    for e in eqs.iter().filter(|e| e.coeffs.len() > 1) {
        add(0, e.clone());
        add(0, e.neg());
    }
    for m in &monomials {
        // A product of variables that are not negative.
        let nonneg = m.keys().all(|a| {
            bounds.get(a).is_some_and(|(lo, _)| lo.as_ref().is_some_and(|v| !v.is_neg()))
        });
        if nonneg {
            let mut p = Poly::new();
            p.insert(m.clone(), BigInt::one());
            if let Some(t) = poly_to_canon_term(&p) {
                add(1, term_to_lin(&t));
            }
        }
    }

    let mut pairs: Vec<(usize, usize, usize, usize)> = Vec::new();
    for i in 0..factors.len() {
        for j in i..factors.len() {
            let ((ri, _, pi), (rj, _, pj)) = (&factors[i], &factors[j]);
            pairs.push((ri + rj, pi.len() + pj.len(), i, j));
        }
    }
    pairs.sort_unstable();
    let mut out = Vec::new();
    let mut done: BTreeSet<Poly> = BTreeSet::new();
    for (_, _, i, j) in pairs {
        let ((_, p, pp), (_, q, qp)) = (&factors[i], &factors[j]);
        let Some(prod) = poly_mul(pp, qp) else { continue };
        // Only products of two variables or more say something new.
        if !fits(&prod) || prod.keys().all(is_zero_or_linear) || !done.insert(prod.clone()) {
            continue;
        }
        let Some(t) = poly_to_canon_term(&prod) else { continue };
        out.push(Product { p: p.clone(), q: q.clone(), value: term_to_lin(&t) });
        if out.len() >= MAX_PRODUCTS {
            break;
        }
    }
    out
}

/// Each product in the facts with its canonical form, if that is different.
pub(crate) fn product_atoms_to_canon(eqs: &[LinExpr], les: &[LinExpr]) -> Vec<(Atom, LinExpr)> {
    let mut atoms: BTreeSet<&Atom> = BTreeSet::new();
    for l in eqs.iter().chain(les) {
        atoms.extend(l.coeffs.keys().filter(|a| matches!(a, Atom::MulVar { .. })));
    }
    atoms
        .into_iter()
        .filter_map(|a| {
            let canon = term_to_lin(&poly_to_canon_term(&super::atom_to_poly(a)?)?);
            (canon != term_to_lin(&atom_to_term(a))).then(|| (a.clone(), canon))
        })
        .collect()
}

/// `num / denom` and `num % denom` in the facts, with no fact yet that connects them.
///
/// The saturation adds that fact only if it can prove `0 <= num`. If `num` has a product, the sign
/// of the product can come later.
pub(crate) fn open_divisions(eqs: &[LinExpr], les: &[LinExpr]) -> Vec<Division> {
    let mut atoms: BTreeSet<Atom> = BTreeSet::new();
    for l in eqs.iter().chain(les) {
        super::collect_atoms_in_lin(l, &mut atoms);
    }
    let mut out: Vec<Division> = Vec::new();
    for a in atoms {
        let (num, denom) = match a {
            Atom::DivVar { num_lin, denom_lin } | Atom::ModVar { num_lin, denom_lin } => (num_lin, denom_lin),
            _ => continue,
        };
        let quot = LinExpr::from_atom(Atom::DivVar { num_lin: num.clone(), denom_lin: denom.clone() });
        let rem = LinExpr::from_atom(Atom::ModVar { num_lin: num.clone(), denom_lin: denom.clone() });
        let law = num.sub(&mul_lin_expr(&quot, &denom)).sub(&rem);
        if !eqs.contains(&law) && !out.iter().any(|d| d.law == law) {
            out.push(Division { num, denom, rem, law });
        }
    }
    out
}

pub(crate) struct Division {
    pub num: LinExpr,
    pub denom: LinExpr,
    pub rem: LinExpr,
    /// `num - (num / denom) * denom - num % denom`, which is 0 if `num >= 0` and `denom >= 1`.
    pub law: LinExpr,
}

impl Division {
    /// The facts of `DivModVar`: the law, and `0 <= rem < denom`.
    pub(crate) fn facts(&self) -> [(bool, LinExpr); 3] {
        let end = self.rem.sub(&self.denom).add(&LinExpr::from_const(1));
        [(true, self.law.clone()), (false, self.rem.neg()), (false, end)]
    }
}

/// True if a fact contains the product of two variables.
pub(crate) fn has_products(eqs: &[LinExpr], les: &[LinExpr]) -> bool {
    eqs.iter().chain(les).any(|l| l.coeffs.keys().any(|a| matches!(a, Atom::MulVar { .. })))
}

/// How to refute facts with products: which facts, canonical forms and products to use.
pub(crate) struct Plan {
    pub facts: Vec<usize>,
    pub canon: Vec<(Atom, LinExpr)>,
    pub products: Vec<Product>,
}

pub(crate) fn plan_products(facts: &[(bool, LinExpr)], deep: bool) -> Option<Plan> {
    let (eqs, les) = super::split_eq_le(facts);
    let products = useful_products(&eqs, &les, deep);
    if products.is_empty() {
        return None;
    }
    let canon = product_atoms_to_canon(&eqs, &les);
    let canon_facts: Vec<LinExpr> =
        canon.iter().map(|(a, c)| LinExpr::from_atom(a.clone()).sub(c)).collect();
    let product_facts: Vec<LinExpr> = products.iter().map(|p| p.value.neg()).collect();
    let all: Vec<(bool, &LinExpr)> = facts
        .iter()
        .map(|(e, l)| (*e, l))
        .chain(canon_facts.iter().map(|l| (true, l)))
        .chain(product_facts.iter().map(|l| (false, l)))
        .collect();
    let used: BTreeSet<usize> = super::farkas::contradiction(&all)?.into_iter().collect();
    let (n, k) = (facts.len(), canon.len());
    let keep = |from: usize| {
        let used = &used;
        move |i: &usize| used.contains(&(from + i))
    };
    Some(Plan {
        facts: (0..n).filter(keep(0)).collect(),
        canon: canon.into_iter().enumerate().filter(|(i, _)| keep(n)(i)).map(|(_, c)| c).collect(),
        products: products.into_iter().enumerate().filter(|(i, _)| keep(n + k)(i)).map(|(_, p)| p).collect(),
    })
}

/// Refute `eqs` and `les` with products of the facts.
pub(super) fn unsat_with_products(eqs: &[LinExpr], les: &[LinExpr], deep: bool) -> bool {
    if !has_products(eqs, les) {
        return false;
    }
    let (zero, one) = (LinExpr::zero(), LinExpr::from_const(1));
    let mut facts: Vec<(bool, LinExpr)> =
        eqs.iter().map(|e| (true, e.clone())).chain(les.iter().map(|l| (false, l.clone()))).collect();
    let mut eqs = eqs.to_vec();
    let mut les = les.to_vec();
    for d in open_divisions(&eqs, &les) {
        if proves_lin_le(&eqs, &les, &one, &d.denom) && proves_lin_le(&eqs, &les, &zero, &d.num) {
            for (is_eq, l) in d.facts() {
                if is_eq { eqs.push(l.clone()) } else { les.push(l.clone()) }
                facts.push((is_eq, l));
            }
        }
    }
    let Some(plan) = plan_products(&facts, deep) else { return false };
    let holds = |p: &LinExpr| proves_lin_le(&eqs, &les, &zero, p);
    if !plan.products.iter().all(|p| holds(&p.p) && holds(&p.q)) {
        return false;
    }
    let (mut eqs2, mut les2) = (Vec::new(), Vec::new());
    for i in plan.facts {
        let (is_eq, l) = facts[i].clone();
        if is_eq { eqs2.push(l) } else { les2.push(l) }
    }
    eqs2.extend(plan.canon.into_iter().map(|(a, c)| LinExpr::from_atom(a).sub(&c)));
    les2.extend(plan.products.into_iter().map(|p| p.value.neg()));
    super::lia_unsat(&eqs2, &les2)
}

/// Two terms to compare, when the order of them decides the sign of a product in an equality.
///
/// `a * c + b == q * c + r` has the terms `(a - q) * c`. In each of the cases `a < q`, `a == q`
/// and `a > q` the products give a linear fact, but not without the cases.
pub(crate) fn order_to_split(eqs: &[LinExpr], les: &[LinExpr]) -> Option<(Term, Term)> {
    if !has_products(eqs, les) {
        return None;
    }
    let laws: Vec<LinExpr> = open_divisions(eqs, les).into_iter().map(|d| d.law).collect();
    for e in eqs.iter().chain(&laws) {
        let Some(p) = lin_to_poly(e) else { continue };
        let vars: BTreeSet<&Atom> =
            p.keys().filter(|m| monomial_degree(m) >= 2).flat_map(|m| m.keys()).collect();
        for v in vars {
            let (mut plus, mut minus) = (Poly::new(), Poly::new());
            for (m, c) in p.iter().filter(|(m, _)| m.contains_key(v)) {
                if c.is_pos() {
                    plus.insert(without(m, v), c.clone());
                } else {
                    minus.insert(without(m, v), c.neg_val());
                }
            }
            if plus.is_empty() || minus.is_empty() {
                continue;
            }
            let (Some(s), Some(t)) = (poly_to_canon_term(&plus), poly_to_canon_term(&minus)) else {
                continue;
            };
            let (ls, lt) = (term_to_lin(&s), term_to_lin(&t));
            let le = proves_lin_le(eqs, les, &ls, &lt);
            let ge = proves_lin_le(eqs, les, &lt, &ls);
            let one = LinExpr::from_const(1);
            let decided = (le && (ge || proves_lin_le(eqs, les, &ls.add(&one), &lt)))
                || (ge && proves_lin_le(eqs, les, &lt.add(&one), &ls));
            if !decided {
                return Some((s, t));
            }
        }
    }
    None
}
