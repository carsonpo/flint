//! Linear Integer Arithmetic (LIA) decision core: unit Gaussian elimination,
//! GCD integer cuts, Fourier-Motzkin elimination, and entailment queries.

use super::bounds::find_explicit_upper_bound;
use super::lin::{term_to_lin, Atom, LinExpr, SortedVecMap};
use crate::bigint::BigInt;
use crate::logic::Formula;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::hash::{BuildHasher, Hasher};

#[derive(Default, Clone, Copy)]
pub(crate) struct FastHasher(u64);

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            let v = u64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
            h = (h.rotate_left(5) ^ v).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        for &b in chunks.remainder() {
            h = (h.rotate_left(5) ^ (b as u64)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        self.0 = h;
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ (i as u64)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn write_i128(&mut self, i: i128) {
        self.write_u64(i as u64);
        self.write_u64((i >> 64) as u64);
    }
}

#[derive(Default, Clone, Copy)]
pub(crate) struct FastBuild;

impl BuildHasher for FastBuild {
    type Hasher = FastHasher;
    #[inline]
    fn build_hasher(&self) -> FastHasher {
        FastHasher(0)
    }
}

pub(crate) type FastMap<K, V> = HashMap<K, V, FastBuild>;
pub(crate) type FastSet<K> = HashSet<K, FastBuild>;

const MAX_FM_CONSTRAINTS: usize = 512;

pub(super) fn proves_lin_le(eqs: &[LinExpr], les: &[LinExpr], a: &LinExpr, b: &LinExpr) -> bool {
    let diff = a.sub(b);
    if let Some(c) = diff.is_const() {
        return !c.is_pos();
    }
    // O(N) zero-allocation direct hit in `les` or `eqs`!
    if les.iter().any(|l| l.coeffs == diff.coeffs && l.constant >= diff.constant) {
        return true;
    }
    if eqs.iter().any(|e| e.coeffs == diff.coeffs && e.constant >= diff.constant) {
        return true;
    }
    // `a <= b` iff `b < a` (i.e. `b - a + 1 <= 0`, which is `-diff + 1 <= 0`) is UNSAT
    let mut query = diff.neg();
    query.constant = query.constant.add(&BigInt::one());
    lia_unsat_with_query(eqs, les, None, Some(query))
}

pub(super) fn proves_lin_lt(eqs: &[LinExpr], les: &[LinExpr], a: &LinExpr, b: &LinExpr) -> bool {
    proves_lin_le(eqs, les, &a.add(&LinExpr::from_const(1)), b)
}

pub(super) fn proves_lin_eq(eqs: &[LinExpr], les: &[LinExpr], a: &LinExpr, b: &LinExpr) -> bool {
    let diff = a.sub(b);
    if let Some(c) = diff.is_const() {
        return c.is_zero();
    }
    proves_lin_le(eqs, les, a, b) && proves_lin_le(eqs, les, b, a)
}

/// Returns `Some(k)` if `eqs ∧ les ⊢ expr == k` for a concrete constant `k` visible from
/// `eqs` / `les` (fast O(N) candidate extraction + exact verification via `proves_lin_eq`).
pub(super) fn proves_lin_const(eqs: &[LinExpr], les: &[LinExpr], expr: &LinExpr) -> Option<BigInt> {
    if let Some(c) = expr.is_const() {
        return Some(c.clone());
    }
    let mut cands: BTreeSet<BigInt> = BTreeSet::new();
    let mut touched_by_eq = false;
    for eq in eqs {
        if !touched_by_eq && eq.coeffs.keys().any(|k| expr.coeffs.contains_key(k)) {
            touched_by_eq = true;
        }
        if eq.coeffs == expr.coeffs {
            cands.insert(expr.constant.sub(&eq.constant));
        } else if eq.coeffs.len() == 1 && expr.coeffs.len() == 1 {
            let (a1, c1) = eq.coeffs.iter().next().unwrap();
            let (a2, c2) = expr.coeffs.iter().next().unwrap();
            if a1 == a2 {
                if let Some(q) = eq.constant.neg_val().div_exact(c1) {
                    cands.insert(q.mul(c2).add(&expr.constant));
                }
            }
        }
    }
    if touched_by_eq {
        cands.insert(BigInt::zero());
    }
    if let Some(ub) = find_explicit_upper_bound(les, expr) {
        if let Some(u128v) = ub.to_i128() {
            if (0..=16).contains(&u128v) {
                cands.insert(ub);
            }
        }
    }
    cands
        .into_iter()
        .find(|k| proves_lin_eq(eqs, les, expr, &LinExpr::from_big(k.clone())))
}

/// Evaluates a simple LIA/range `Ite` condition without branching when provably true or false
/// under `(eqs, les)` (covers McCarthy `j == i` and `RangeCount` store range `lo <= i && i < hi`).
pub(super) fn eval_ite_cond_in_lia(cond: &Formula, eqs: &[LinExpr], les: &[LinExpr]) -> Option<bool> {
    let has_opaque_array = |lin: &LinExpr| -> bool {
        lin.coeffs
            .keys()
            .any(|k| matches!(k, Atom::Select { .. } | Atom::RangeCount { .. } | Atom::RangeProd { .. }))
    };
    match cond {
        Formula::True => Some(true),
        Formula::False => Some(false),
        Formula::Not(inner) => eval_ite_cond_in_lia(inner, eqs, les).map(|b| !b),
        Formula::And(fs) => {
            let mut all_true = true;
            for f in fs {
                match eval_ite_cond_in_lia(f, eqs, les) {
                    Some(false) => return Some(false),
                    Some(true) => {}
                    None => all_true = false,
                }
            }
            if all_true { Some(true) } else { None }
        }
        Formula::Or(fs) => {
            let mut all_false = true;
            for f in fs {
                match eval_ite_cond_in_lia(f, eqs, les) {
                    Some(true) => return Some(true),
                    Some(false) => {}
                    None => all_false = false,
                }
            }
            if all_false { Some(false) } else { None }
        }
        Formula::Implies(a, b) => {
            match eval_ite_cond_in_lia(a, eqs, les) {
                Some(false) => return Some(true),
                Some(true) => return eval_ite_cond_in_lia(b, eqs, les),
                None => {}
            }
            if eval_ite_cond_in_lia(b, eqs, les) == Some(true) {
                return Some(true);
            }
            None
        }
        Formula::Eq(ca, cb) => {
            let la = term_to_lin(ca);
            let lb = term_to_lin(cb);
            let diff = la.sub(&lb);
            if let Some(c) = diff.is_const() {
                return Some(c.is_zero());
            }
            if has_opaque_array(&diff) {
                return None;
            }
            if proves_lin_eq(eqs, les, &la, &lb) {
                return Some(true);
            }
            if lia_unsat_with_query(eqs, les, Some(diff), None) {
                return Some(false);
            }
            None
        }
        Formula::Le(ca, cb) => {
            let la = term_to_lin(ca);
            let lb = term_to_lin(cb);
            let diff = la.sub(&lb);
            if let Some(c) = diff.is_const() {
                return Some(!c.is_pos());
            }
            if has_opaque_array(&diff) {
                return None;
            }
            if proves_lin_le(eqs, les, &la, &lb) {
                return Some(true);
            }
            if proves_lin_lt(eqs, les, &lb, &la) {
                return Some(false);
            }
            None
        }
        Formula::Lt(ca, cb) => {
            let la = term_to_lin(ca);
            let lb = term_to_lin(cb);
            let diff = la.sub(&lb);
            if let Some(c) = diff.is_const() {
                return Some(c.is_neg());
            }
            if has_opaque_array(&diff) {
                return None;
            }
            if proves_lin_lt(eqs, les, &la, &lb) {
                return Some(true);
            }
            if proves_lin_le(eqs, les, &lb, &la) {
                return Some(false);
            }
            None
        }
        Formula::Ge(ca, cb) => eval_ite_cond_in_lia(&Formula::Le(cb.clone(), ca.clone()), eqs, les),
        Formula::Gt(ca, cb) => eval_ite_cond_in_lia(&Formula::Lt(cb.clone(), ca.clone()), eqs, les),
        _ => None,
    }
}

/// Sound single-pass connected-component LIA query: slices `(eqs, les)` to only constraints
/// transitively sharing variables with the added query (`extra_eq` / `extra_le`), interning
/// each `&Atom` ONCE directly into dense `u32` IDs via `FastMap` (zero SipHash, zero clones).
pub(super) fn lia_unsat_with_query(
    eqs: &[LinExpr],
    les: &[LinExpr],
    extra_eq: Option<LinExpr>,
    extra_le: Option<LinExpr>,
) -> bool {
    let mut intern: FastMap<&Atom, u32> = FastMap::with_hasher(FastBuild);
    let mut id_to_atom: Vec<&Atom> = Vec::new();
    let mut dense_eqs: Vec<DenseRow> = Vec::new();
    let mut dense_les: Vec<DenseRow> = Vec::new();

    if let Some(ref e) = extra_eq {
        if e.coeffs.is_empty() {
            return !e.constant.is_zero();
        }
        dense_eqs.push(DenseRow::from_lin(e, &mut intern, &mut id_to_atom));
    }
    if let Some(ref l) = extra_le {
        if l.coeffs.is_empty() {
            return l.constant.is_pos();
        }
        dense_les.push(DenseRow::from_lin(l, &mut intern, &mut id_to_atom));
    }
    let mut eq_used = vec![false; eqs.len()];
    let mut le_used = vec![false; les.len()];
    loop {
        let prev_n = id_to_atom.len();
        let mut added = false;
        for (i, e) in eqs.iter().enumerate() {
            if !eq_used[i] && e.coeffs.keys().any(|k| intern.contains_key(k)) {
                eq_used[i] = true;
                dense_eqs.push(DenseRow::from_lin(e, &mut intern, &mut id_to_atom));
                added = true;
            }
        }
        for (i, l) in les.iter().enumerate() {
            if !le_used[i] && l.coeffs.keys().any(|k| intern.contains_key(k)) {
                le_used[i] = true;
                dense_les.push(DenseRow::from_lin(l, &mut intern, &mut id_to_atom));
                added = true;
            }
        }
        if !added || id_to_atom.len() == prev_n {
            break;
        }
    }
    lia_unsat_dense(dense_eqs, dense_les, id_to_atom.len())
}

pub(crate) struct ReducedLia {
    pub(crate) substs: Vec<(Atom, LinExpr)>,
    pub(crate) rem_eqs: Vec<LinExpr>,
    pub(crate) red_les: Vec<LinExpr>,
    pub(crate) unsat: bool,
}

fn dense_to_lin(row: &DenseRow, id_to_atom: &[&Atom]) -> LinExpr {
    let mut pairs: Vec<(Atom, BigInt)> = Vec::with_capacity(row.terms.len());
    for (id, c) in &row.terms {
        pairs.push((id_to_atom[*id as usize].clone(), c.clone()));
    }
    pairs.sort_by(|(a, _), (b, _)| a.cmp(b));
    LinExpr { coeffs: SortedVecMap::from_sorted_vec(pairs), constant: row.constant.clone() }
}

/// Perform unit-coefficient Gaussian elimination on `eqs_in` ONCE using dense `u32` rows
/// internally, returning the canonical unit substitutions, remaining non-unit equalities,
/// and reduced inequalities.
pub(crate) fn reduce_eqs_once(eqs_in: &[LinExpr], les_in: &[LinExpr]) -> ReducedLia {
    let mut intern: FastMap<&Atom, u32> = FastMap::with_hasher(FastBuild);
    let mut id_to_atom: Vec<&Atom> = Vec::new();
    let mut eqs: Vec<DenseRow> = Vec::with_capacity(eqs_in.len());
    for e in eqs_in {
        if e.coeffs.is_empty() {
            if !e.constant.is_zero() {
                return ReducedLia { substs: Vec::new(), rem_eqs: Vec::new(), red_les: Vec::new(), unsat: true };
            }
            continue;
        }
        eqs.push(DenseRow::from_lin(e, &mut intern, &mut id_to_atom));
    }
    let mut les: Vec<DenseRow> = Vec::with_capacity(les_in.len());
    for l in les_in {
        if l.coeffs.is_empty() {
            if l.constant.is_pos() {
                return ReducedLia { substs: Vec::new(), rem_eqs: Vec::new(), red_les: Vec::new(), unsat: true };
            }
            continue;
        }
        les.push(DenseRow::from_lin(l, &mut intern, &mut id_to_atom));
    }

    let mut dense_substs: Vec<(u32, DenseRow)> = Vec::new();
    let one = BigInt::one();

    loop {
        let mut chosen: Option<(usize, u32, DenseRow)> = None;
        for (idx, eq) in eqs.iter_mut().enumerate() {
            if eq.terms.is_empty() {
                if !eq.constant.is_zero() {
                    return ReducedLia { substs: Vec::new(), rem_eqs: Vec::new(), red_les: Vec::new(), unsat: true };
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
                    return ReducedLia { substs: Vec::new(), rem_eqs: Vec::new(), red_les: Vec::new(), unsat: true };
                };
                for (_, c) in &mut eq.terms {
                    *c = c.div_exact(&g).unwrap();
                }
                eq.constant = c_div;
            }
            if let Some(pos) = eq.terms.iter().position(|(_, c)| c.is_one() || c.is_neg_one()) {
                let (var, ref c) = eq.terms[pos];
                let is_pos_one = c.is_one();
                let mut rest_terms = Vec::with_capacity(eq.terms.len().saturating_sub(1));
                for (j, (id, coeff)) in eq.terms.iter().enumerate() {
                    if j != pos {
                        rest_terms.push((*id, if is_pos_one { coeff.neg_val() } else { coeff.clone() }));
                    }
                }
                let repl = DenseRow {
                    terms: rest_terms,
                    constant: if is_pos_one { eq.constant.neg_val() } else { eq.constant.clone() },
                };
                chosen = Some((idx, var, repl));
                break;
            }
        }
        let Some((idx, var, repl)) = chosen else {
            break;
        };
        eqs.swap_remove(idx);
        for e in &mut eqs {
            if let Some((_, next)) = e.subst_var(var, &repl) {
                *e = next;
            }
        }
        for l in &mut les {
            if let Some((_, next)) = l.subst_var(var, &repl) {
                *l = next;
            }
        }
        dense_substs.push((var, repl));
    }

    let mut norm_les: Vec<LinExpr> = Vec::with_capacity(les.len());
    for l in les {
        match l.normalize_le_zero_owned() {
            Err(()) => {
                return ReducedLia { substs: Vec::new(), rem_eqs: Vec::new(), red_les: Vec::new(), unsat: true };
            }
            Ok(Some(n)) => norm_les.push(dense_to_lin(&n, &id_to_atom)),
            Ok(None) => {}
        }
    }
    let rem_eqs: Vec<LinExpr> = eqs
        .iter()
        .filter(|e| !e.terms.is_empty() || !e.constant.is_zero())
        .map(|e| dense_to_lin(e, &id_to_atom))
        .collect();
    let substs: Vec<(Atom, LinExpr)> = dense_substs
        .iter()
        .map(|(v, r)| (id_to_atom[*v as usize].clone(), dense_to_lin(r, &id_to_atom)))
        .collect();
    ReducedLia { substs, rem_eqs, red_les: norm_les, unsat: false }
}

/// Dense `u32`-interned linear row (`constant + Σ terms[i].1 * atom[terms[i].0]`).
/// Eliminates all `Atom::clone`, `Atom::cmp`, and `BTreeMap` node allocations inside
/// Gaussian elimination, GCD cuts, and Fourier-Motzkin elimination.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct DenseRow {
    pub(crate) terms: Vec<(u32, BigInt)>,
    pub(crate) constant: BigInt,
}

impl DenseRow {
    pub(crate) fn from_lin<'a>(
        e: &'a LinExpr,
        intern: &mut FastMap<&'a Atom, u32>,
        id_to_atom: &mut Vec<&'a Atom>,
    ) -> Self {
        let mut terms = Vec::with_capacity(e.coeffs.len());
        for (a, c) in &e.coeffs {
            let id = *intern.entry(a).or_insert_with(|| {
                let next = id_to_atom.len() as u32;
                id_to_atom.push(a);
                next
            });
            terms.push((id, c.clone()));
        }
        terms.sort_unstable_by_key(|&(id, _)| id);
        Self { terms, constant: e.constant.clone() }
    }

    #[inline]
    pub(crate) fn get(&self, var: u32) -> Option<&BigInt> {
        if self.terms.len() <= 12 {
            for (id, c) in &self.terms {
                if *id == var {
                    return Some(c);
                }
                if *id > var {
                    return None;
                }
            }
            None
        } else {
            self.terms
                .binary_search_by_key(&var, |&(id, _)| id)
                .ok()
                .map(|idx| &self.terms[idx].1)
        }
    }

    pub(crate) fn neg(&self) -> Self {
        Self {
            terms: self.terms.iter().map(|(id, c)| (*id, c.neg_val())).collect(),
            constant: self.constant.neg_val(),
        }
    }

    pub(crate) fn add_scaled(a: &Self, ka: &BigInt, b: &Self, kb: &BigInt) -> Self {
        let ka_one = ka.is_one();
        let kb_one = kb.is_one();
        let mut terms = Vec::with_capacity(a.terms.len() + b.terms.len());
        let (mut i, mut j) = (0usize, 0usize);
        while i < a.terms.len() && j < b.terms.len() {
            let (ia, ref ca) = a.terms[i];
            let (ib, ref cb) = b.terms[j];
            if ia < ib {
                let v = if ka_one { ca.clone() } else { ca.mul(ka) };
                if !v.is_zero() {
                    terms.push((ia, v));
                }
                i += 1;
            } else if ib < ia {
                let v = if kb_one { cb.clone() } else { cb.mul(kb) };
                if !v.is_zero() {
                    terms.push((ib, v));
                }
                j += 1;
            } else {
                let va = if ka_one { ca.clone() } else { ca.mul(ka) };
                let vb = if kb_one { cb.clone() } else { cb.mul(kb) };
                let sum = va.add(&vb);
                if !sum.is_zero() {
                    terms.push((ia, sum));
                }
                i += 1;
                j += 1;
            }
        }
        while i < a.terms.len() {
            let (ia, ref ca) = a.terms[i];
            let v = if ka_one { ca.clone() } else { ca.mul(ka) };
            if !v.is_zero() {
                terms.push((ia, v));
            }
            i += 1;
        }
        while j < b.terms.len() {
            let (ib, ref cb) = b.terms[j];
            let v = if kb_one { cb.clone() } else { cb.mul(kb) };
            if !v.is_zero() {
                terms.push((ib, v));
            }
            j += 1;
        }
        let ca = if ka_one { a.constant.clone() } else { a.constant.mul(ka) };
        let cb = if kb_one { b.constant.clone() } else { b.constant.mul(kb) };
        Self { terms, constant: ca.add(&cb) }
    }

    /// Substitute `var := repl` if `var` appears in `self`, returning `Some((coeff_of_var, new_row))`.
    pub(crate) fn subst_var(&self, var: u32, repl: &Self) -> Option<(BigInt, Self)> {
        let pos = self.terms.binary_search_by_key(&var, |&(id, _)| id).ok()?;
        let cv = self.terms[pos].1.clone();
        let cv_one = cv.is_one();
        let cv_neg_one = cv.is_neg_one();
        let mut terms = Vec::with_capacity(self.terms.len() + repl.terms.len());
        let (mut i, mut j) = (0usize, 0usize);
        while i < self.terms.len() && j < repl.terms.len() {
            if i == pos {
                i += 1;
                continue;
            }
            let (ia, ref ca) = self.terms[i];
            let (ib, ref cb) = repl.terms[j];
            if ia < ib {
                terms.push((ia, ca.clone()));
                i += 1;
            } else if ib < ia {
                let v = if cv_one {
                    cb.clone()
                } else if cv_neg_one {
                    cb.neg_val()
                } else {
                    cb.mul(&cv)
                };
                if !v.is_zero() {
                    terms.push((ib, v));
                }
                j += 1;
            } else {
                let vb = if cv_one {
                    cb.clone()
                } else if cv_neg_one {
                    cb.neg_val()
                } else {
                    cb.mul(&cv)
                };
                let sum = ca.add(&vb);
                if !sum.is_zero() {
                    terms.push((ia, sum));
                }
                i += 1;
                j += 1;
            }
        }
        while i < self.terms.len() {
            if i != pos {
                terms.push(self.terms[i].clone());
            }
            i += 1;
        }
        while j < repl.terms.len() {
            let (ib, ref cb) = repl.terms[j];
            let v = if cv_one {
                cb.clone()
            } else if cv_neg_one {
                cb.neg_val()
            } else {
                cb.mul(&cv)
            };
            if !v.is_zero() {
                terms.push((ib, v));
            }
            j += 1;
        }
        let delta_c = if cv_one {
            repl.constant.clone()
        } else if cv_neg_one {
            repl.constant.neg_val()
        } else {
            repl.constant.mul(&cv)
        };
        Some((cv, Self { terms, constant: self.constant.add(&delta_c) }))
    }

    pub(crate) fn normalize_le_zero_owned(mut self) -> Result<Option<Self>, ()> {
        if self.terms.is_empty() {
            if self.constant.is_pos() {
                return Err(());
            }
            return Ok(None);
        }
        let mut g = BigInt::zero();
        for (_, c) in &self.terms {
            g = g.gcd(c);
            if g.is_one() {
                return Ok(Some(self));
            }
        }
        if g <= BigInt::one() {
            return Ok(Some(self));
        }
        for (_, c) in &mut self.terms {
            *c = c.div_exact(&g).unwrap();
        }
        self.constant = self.constant.div_ceil_pos(&g);
        Ok(Some(self))
    }
}

/// Core LIA decision procedure on dense `u32`-interned rows: returns `true` ONLY when `eqs ∧ les`
/// is provably UNSATISFIABLE over the integers (`ℤ`).
pub(crate) fn lia_unsat_dense(
    mut eqs: Vec<DenseRow>,
    mut les: Vec<DenseRow>,
    num_vars: usize,
) -> bool {
    let one = BigInt::one();

    // Phase 1: Gaussian substitution of unit-coefficient equalities (`±1 * x + rest == 0`)
    loop {
        let mut chosen: Option<(usize, u32, DenseRow)> = None;
        for (idx, eq) in eqs.iter_mut().enumerate() {
            if eq.terms.is_empty() {
                if !eq.constant.is_zero() {
                    return true; // 0 == c (c != 0) => UNSAT!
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
                    return true; // e.g. 2x == 1 has no integer solution!
                };
                for (_, c) in &mut eq.terms {
                    *c = c.div_exact(&g).unwrap();
                }
                eq.constant = c_div;
            }
            if let Some(pos) = eq.terms.iter().position(|(_, c)| c.is_one() || c.is_neg_one()) {
                let (var, ref c) = eq.terms[pos];
                let is_pos_one = c.is_one();
                let mut rest_terms = Vec::with_capacity(eq.terms.len().saturating_sub(1));
                for (j, (id, coeff)) in eq.terms.iter().enumerate() {
                    if j != pos {
                        rest_terms.push((*id, if is_pos_one { coeff.neg_val() } else { coeff.clone() }));
                    }
                }
                let repl = DenseRow {
                    terms: rest_terms,
                    constant: if is_pos_one { eq.constant.neg_val() } else { eq.constant.clone() },
                };
                chosen = Some((idx, var, repl));
                break;
            }
        }
        let Some((idx, var, repl)) = chosen else {
            break;
        };
        eqs.swap_remove(idx);
        for e in &mut eqs {
            if let Some((_, next)) = e.subst_var(var, &repl) {
                *e = next;
            }
        }
        for l in &mut les {
            if let Some((_, next)) = l.subst_var(var, &repl) {
                *l = next;
            }
        }
    }

    // Small-domain integer split on remaining non-unit equalities
    if !eqs.is_empty() {
        let mut lo_vec: Vec<Option<BigInt>> = vec![None; num_vars];
        let mut hi_vec: Vec<Option<BigInt>> = vec![None; num_vars];
        for l in &les {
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
        'find_split: for eq in &eqs {
            for &(a, _) in &eq.terms {
                let ai = a as usize;
                if let (Some(lo), Some(hi)) = (&lo_vec[ai], &hi_vec[ai]) {
                    if lo > hi {
                        return true;
                    }
                    if hi.sub(lo) <= max_span {
                        split_var = Some((a, lo.clone(), hi.clone()));
                        break 'find_split;
                    }
                }
            }
        }
        if let Some((var, lo, hi)) = split_var {
            let mut all_unsat = true;
            let mut val = lo;
            while val <= hi {
                let mut sub_eqs = eqs.clone();
                sub_eqs.push(DenseRow {
                    terms: vec![(var, BigInt::one())],
                    constant: val.neg_val(),
                });
                if !lia_unsat_dense(sub_eqs, les.clone(), num_vars) {
                    all_unsat = false;
                    break;
                }
                val = val.add(&one);
            }
            if all_unsat {
                return true;
            }
        }
    }
    for eq in eqs {
        if eq.terms.is_empty() {
            if !eq.constant.is_zero() {
                return true;
            }
            continue;
        }
        let neg_eq = eq.neg();
        les.push(eq);
        les.push(neg_eq);
    }

    // Phase 2: Normalize all inequalities with GCD integer cuts (deterministic Vec + FastSet dedup)
    let mut norm_les: Vec<DenseRow> = Vec::with_capacity(les.len());
    let mut seen: FastSet<DenseRow> = FastSet::with_capacity_and_hasher(les.len(), FastBuild);
    for l in les {
        match l.normalize_le_zero_owned() {
            Err(()) => return true,
            Ok(Some(n)) => {
                if seen.insert(n.clone()) {
                    norm_les.push(n);
                }
            }
            Ok(None) => {}
        }
    }

    // Phase 3: Fourier-Motzkin variable elimination over `norm_les` using flat `u32` counts
    let mut fm_pairs_tried: usize = 0;
    const MAX_FM_PAIRS: usize = MAX_FM_CONSTRAINTS * 16;
    let mut counts: Vec<(usize, usize)> = vec![(0, 0); num_vars];
    loop {
        if norm_les.is_empty() {
            return false;
        }
        counts.fill((0, 0));
        for l in &norm_les {
            for (a, c) in &l.terms {
                let entry = &mut counts[*a as usize];
                if c.is_pos() {
                    entry.0 += 1;
                } else if c.is_neg() {
                    entry.1 += 1;
                }
            }
        }

        // Batch-eliminate all pure variables (only positive OR only negative) in one pass!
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
            norm_les.retain(|l| {
                !l.terms.iter().any(|&(a, _)| {
                    let (p, n) = counts[a as usize];
                    (p == 0) ^ (n == 0)
                })
            });
            continue;
        }
        let Some((best_var, _)) = best_var else {
            return false;
        };

        let mut pos: Vec<(BigInt, DenseRow)> = Vec::new();
        let mut neg: Vec<(BigInt, DenseRow)> = Vec::new();
        let mut rest: Vec<DenseRow> = Vec::with_capacity(norm_les.len());
        let mut rest_seen: FastSet<DenseRow> = FastSet::with_capacity_and_hasher(norm_les.len(), FastBuild);
        for l in norm_les {
            match l.get(best_var).cloned() {
                Some(c) if c.is_pos() => pos.push((c, l)),
                Some(c) if c.is_neg() => neg.push((c.neg_val(), l)),
                _ => {
                    if rest_seen.insert(l.clone()) {
                        rest.push(l);
                    }
                }
            }
        }

        for (cp, lp) in &pos {
            for (cn, ln) in &neg {
                fm_pairs_tried += 1;
                if fm_pairs_tried > MAX_FM_PAIRS {
                    return false; // budget exceeded -> conservatively unproven
                }
                let m = cp.lcm(cn);
                if m.is_zero() {
                    continue;
                }
                let sp = m.div_exact(cp).unwrap();
                let sn = m.div_exact(cn).unwrap();
                let combined = DenseRow::add_scaled(lp, &sp, ln, &sn);
                match combined.normalize_le_zero_owned() {
                    Err(()) => return true, // CONTRADICTION FOUND!
                    Ok(Some(n)) => {
                        if rest_seen.insert(n.clone()) {
                            rest.push(n);
                            if rest.len() > MAX_FM_CONSTRAINTS {
                                return false; // budget exceeded -> conservatively unproven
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

/// Core LIA decision procedure: returns `true` ONLY when `eqs ∧ les` is provably UNSATISFIABLE
/// over the integers (`ℤ`). Uses dense `u32`-interned Gaussian unit elimination + GCD integer cuts +
/// Fourier-Motzkin elimination.
pub(crate) fn lia_unsat(eqs_in: &[LinExpr], les_in: &[LinExpr]) -> bool {
    let mut intern: FastMap<&Atom, u32> = FastMap::with_hasher(FastBuild);
    let mut id_to_atom: Vec<&Atom> = Vec::new();
    let mut eqs = Vec::with_capacity(eqs_in.len());
    for e in eqs_in {
        if e.coeffs.is_empty() {
            if !e.constant.is_zero() {
                return true;
            }
            continue;
        }
        eqs.push(DenseRow::from_lin(e, &mut intern, &mut id_to_atom));
    }
    let mut les = Vec::with_capacity(les_in.len());
    for l in les_in {
        if l.coeffs.is_empty() {
            if l.constant.is_pos() {
                return true;
            }
            continue;
        }
        les.push(DenseRow::from_lin(l, &mut intern, &mut id_to_atom));
    }
    lia_unsat_dense(eqs, les, id_to_atom.len())
}
