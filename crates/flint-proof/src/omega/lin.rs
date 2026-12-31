//! Canonical linear expressions (`Atom`, `LinExpr`) and basic formula simplification.

use crate::bigint::BigInt;
use crate::logic::{Formula, Term};
use std::collections::BTreeSet;

/// Compact sorted-vector associative map (`Vec<(K, V)>`, strictly ascending by `K`).
///
/// 98%+ of `LinExpr`s hold 1–4 terms. Storing them in a contiguous `Vec` instead of a
/// `BTreeMap` cuts per-expression allocation size by ~10× (no ~1 KB B-tree leaf node for
/// a 1-term expression), eliminates pointer-chasing in `Hash`/`Ord`/`Eq`/`Drop`, and turns
/// `add`/`sub`/`scale`/`subst_atom` into single linear merges.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub(crate) struct SortedVecMap<K, V>(Vec<(K, V)>);

impl<K: Ord, V> SortedVecMap<K, V> {
    #[inline]
    pub(crate) fn new() -> Self {
        Self(Vec::new())
    }

    #[inline]
    pub(crate) fn from_sorted_vec(v: Vec<(K, V)>) -> Self {
        Self(v)
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    #[inline]
    pub(crate) fn iter(&self) -> impl DoubleEndedIterator<Item = (&K, &V)> + ExactSizeIterator {
        self.0.iter().map(|(k, v)| (k, v))
    }

    #[inline]
    pub(crate) fn keys(&self) -> impl DoubleEndedIterator<Item = &K> + ExactSizeIterator {
        self.0.iter().map(|(k, _)| k)
    }

    #[inline]
    pub(crate) fn values(&self) -> impl DoubleEndedIterator<Item = &V> + ExactSizeIterator {
        self.0.iter().map(|(_, v)| v)
    }

    #[inline]
    pub(crate) fn values_mut(&mut self) -> impl DoubleEndedIterator<Item = &mut V> + ExactSizeIterator {
        self.0.iter_mut().map(|(_, v)| v)
    }

    #[inline]
    pub(crate) fn get(&self, key: &K) -> Option<&V> {
        if self.0.len() <= 8 {
            for (k, v) in &self.0 {
                match k.cmp(key) {
                    std::cmp::Ordering::Equal => return Some(v),
                    std::cmp::Ordering::Greater => return None,
                    std::cmp::Ordering::Less => {}
                }
            }
            None
        } else {
            self.0.binary_search_by(|(k, _)| k.cmp(key)).ok().map(|i| &self.0[i].1)
        }
    }

    #[inline]
    pub(crate) fn contains_key(&self, key: &K) -> bool {
        self.get(key).is_some()
    }

    pub(crate) fn insert(&mut self, key: K, val: V) -> Option<V> {
        match self.0.binary_search_by(|(k, _)| k.cmp(&key)) {
            Ok(i) => Some(std::mem::replace(&mut self.0[i].1, val)),
            Err(i) => {
                self.0.insert(i, (key, val));
                None
            }
        }
    }

    pub(crate) fn remove(&mut self, key: &K) -> Option<V> {
        match self.0.binary_search_by(|(k, _)| k.cmp(key)) {
            Ok(i) => Some(self.0.remove(i).1),
            Err(_) => None,
        }
    }
}

impl<'a, K, V> IntoIterator for &'a SortedVecMap<K, V> {
    type Item = (&'a K, &'a V);
    type IntoIter = std::iter::Map<std::slice::Iter<'a, (K, V)>, fn(&'a (K, V)) -> (&'a K, &'a V)>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        fn split<K, V>((k, v): &(K, V)) -> (&K, &V) { (k, v) }
        self.0.iter().map(split)
    }
}

impl<K, V> IntoIterator for SortedVecMap<K, V> {
    type Item = (K, V);
    type IntoIter = std::vec::IntoIter<(K, V)>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

/// Canonical linear expression: `const_term + Σ coeff[atom] * atom`.
/// Non-linear / opaque integer sub-terms (`Len`, `Select`, `RangeCount`, `Ite`, `Uninterp`, `Mul` of vars)
/// are canonically abstracted as opaque `Atom`s, so identical sub-terms cancel algebraically BEFORE
/// any case splitting!
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Atom {
    Var(String),
    Len(String),
    Select { arr: String, idx_lin: LinExpr },
    RangeCount { arr: String, needle_lin: LinExpr, lo_lin: LinExpr, hi_lin: LinExpr },
    RangeProd { arr: String, lo_lin: LinExpr, hi_lin: LinExpr },
    Ite { cond: Formula, then_lin: LinExpr, else_lin: LinExpr },
    DivConst { num_lin: LinExpr, denom: BigInt },
    ModConst { num_lin: LinExpr, denom: BigInt },
    DivVar { num_lin: LinExpr, denom_lin: LinExpr },
    ModVar { num_lin: LinExpr, denom_lin: LinExpr },
    MulVar { lhs_lin: LinExpr, rhs_lin: LinExpr },
    BitAnd { lhs_lin: LinExpr, rhs_lin: LinExpr },
    BitOr { lhs_lin: LinExpr, rhs_lin: LinExpr },
    BitXor { lhs_lin: LinExpr, rhs_lin: LinExpr },
    Shl { lhs_lin: LinExpr, shift_lin: LinExpr },
    Shr { lhs_lin: LinExpr, shift_lin: LinExpr },
    Uninterp { name: String, args_lin: Vec<LinExpr> },
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct LinExpr {
    pub(crate) coeffs: SortedVecMap<Atom, BigInt>,
    pub(crate) constant: BigInt,
}

impl LinExpr {
    #[inline]
    pub(crate) fn zero() -> Self {
        Self { coeffs: SortedVecMap::new(), constant: BigInt::zero() }
    }

    #[inline]
    pub(crate) fn from_const(c: i128) -> Self {
        Self { coeffs: SortedVecMap::new(), constant: BigInt::from_i128(c) }
    }

    #[inline]
    pub(crate) fn from_big(c: BigInt) -> Self {
        Self { coeffs: SortedVecMap::new(), constant: c }
    }

    #[inline]
    pub(crate) fn from_atom(a: Atom) -> Self {
        Self {
            coeffs: SortedVecMap::from_sorted_vec(vec![(a, BigInt::one())]),
            constant: BigInt::zero(),
        }
    }

    #[inline]
    pub(crate) fn is_const(&self) -> Option<&BigInt> {
        if self.coeffs.is_empty() {
            Some(&self.constant)
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn is_const_i128(&self) -> Option<i128> {
        self.is_const().and_then(BigInt::to_i128)
    }

    pub(crate) fn add(&self, other: &LinExpr) -> LinExpr {
        let a = &self.coeffs.0;
        let b = &other.coeffs.0;
        let mut out = Vec::with_capacity(a.len() + b.len());
        let (mut i, mut j) = (0usize, 0usize);
        while i < a.len() && j < b.len() {
            match a[i].0.cmp(&b[j].0) {
                std::cmp::Ordering::Less => {
                    out.push(a[i].clone());
                    i += 1;
                }
                std::cmp::Ordering::Greater => {
                    out.push(b[j].clone());
                    j += 1;
                }
                std::cmp::Ordering::Equal => {
                    let sum = a[i].1.add(&b[j].1);
                    if !sum.is_zero() {
                        out.push((a[i].0.clone(), sum));
                    }
                    i += 1;
                    j += 1;
                }
            }
        }
        out.extend_from_slice(&a[i..]);
        out.extend_from_slice(&b[j..]);
        LinExpr {
            coeffs: SortedVecMap::from_sorted_vec(out),
            constant: self.constant.add(&other.constant),
        }
    }

    pub(crate) fn neg(&self) -> LinExpr {
        let mut out = Vec::with_capacity(self.coeffs.0.len());
        for (a, c) in &self.coeffs.0 {
            out.push((a.clone(), c.neg_val()));
        }
        LinExpr {
            coeffs: SortedVecMap::from_sorted_vec(out),
            constant: self.constant.neg_val(),
        }
    }

    pub(crate) fn sub(&self, other: &LinExpr) -> LinExpr {
        let a = &self.coeffs.0;
        let b = &other.coeffs.0;
        let mut out = Vec::with_capacity(a.len() + b.len());
        let (mut i, mut j) = (0usize, 0usize);
        while i < a.len() && j < b.len() {
            match a[i].0.cmp(&b[j].0) {
                std::cmp::Ordering::Less => {
                    out.push(a[i].clone());
                    i += 1;
                }
                std::cmp::Ordering::Greater => {
                    out.push((b[j].0.clone(), b[j].1.neg_val()));
                    j += 1;
                }
                std::cmp::Ordering::Equal => {
                    let diff = a[i].1.sub(&b[j].1);
                    if !diff.is_zero() {
                        out.push((a[i].0.clone(), diff));
                    }
                    i += 1;
                    j += 1;
                }
            }
        }
        out.extend_from_slice(&a[i..]);
        while j < b.len() {
            out.push((b[j].0.clone(), b[j].1.neg_val()));
            j += 1;
        }
        LinExpr {
            coeffs: SortedVecMap::from_sorted_vec(out),
            constant: self.constant.sub(&other.constant),
        }
    }

    pub(crate) fn scale(&self, k: i128) -> LinExpr {
        self.scale_big(&BigInt::from_i128(k))
    }

    pub(crate) fn scale_big(&self, k: &BigInt) -> LinExpr {
        if k.is_zero() {
            return LinExpr::zero();
        }
        if k.is_one() {
            return self.clone();
        }
        if k.is_neg_one() {
            return self.neg();
        }
        let mut out = Vec::with_capacity(self.coeffs.0.len());
        for (a, c) in &self.coeffs.0 {
            out.push((a.clone(), c.mul(k)));
        }
        LinExpr {
            coeffs: SortedVecMap::from_sorted_vec(out),
            constant: self.constant.mul(k),
        }
    }

    /// Substitute `atom := repl` in `self` in a single linear merge (zero temporary allocations).
    pub(crate) fn subst_atom(&self, target: &Atom, repl: &LinExpr) -> LinExpr {
        let Ok(pos) = self.coeffs.0.binary_search_by(|(k, _)| k.cmp(target)) else {
            return self.clone();
        };
        let cv = &self.coeffs.0[pos].1;
        let cv_one = cv.is_one();
        let cv_neg = cv.is_neg_one();
        let a = &self.coeffs.0;
        let b = &repl.coeffs.0;
        let mut out = Vec::with_capacity(a.len() + b.len());
        let (mut i, mut j) = (0usize, 0usize);
        while i < a.len() && j < b.len() {
            if i == pos {
                i += 1;
                continue;
            }
            match a[i].0.cmp(&b[j].0) {
                std::cmp::Ordering::Less => {
                    out.push(a[i].clone());
                    i += 1;
                }
                std::cmp::Ordering::Greater => {
                    let v = if cv_one { b[j].1.clone() } else if cv_neg { b[j].1.neg_val() } else { b[j].1.mul(cv) };
                    if !v.is_zero() {
                        out.push((b[j].0.clone(), v));
                    }
                    j += 1;
                }
                std::cmp::Ordering::Equal => {
                    let vb = if cv_one { b[j].1.clone() } else if cv_neg { b[j].1.neg_val() } else { b[j].1.mul(cv) };
                    let sum = a[i].1.add(&vb);
                    if !sum.is_zero() {
                        out.push((a[i].0.clone(), sum));
                    }
                    i += 1;
                    j += 1;
                }
            }
        }
        while i < a.len() {
            if i != pos {
                out.push(a[i].clone());
            }
            i += 1;
        }
        while j < b.len() {
            let v = if cv_one { b[j].1.clone() } else if cv_neg { b[j].1.neg_val() } else { b[j].1.mul(cv) };
            if !v.is_zero() {
                out.push((b[j].0.clone(), v));
            }
            j += 1;
        }
        let dc = if cv_one { repl.constant.clone() } else if cv_neg { repl.constant.neg_val() } else { repl.constant.mul(cv) };
        LinExpr {
            coeffs: SortedVecMap::from_sorted_vec(out),
            constant: self.constant.add(&dc),
        }
    }
}

/// Convert a `Term` into a canonical `LinExpr`.
pub(crate) fn mul_lin_expr(a: &LinExpr, b: &LinExpr) -> LinExpr {
    if let Some(ca) = a.is_const() {
        b.scale_big(ca)
    } else if let Some(cb) = b.is_const() {
        a.scale_big(cb)
    } else if a <= b {
        LinExpr::from_atom(Atom::MulVar { lhs_lin: a.clone(), rhs_lin: b.clone() })
    } else {
        LinExpr::from_atom(Atom::MulVar { lhs_lin: b.clone(), rhs_lin: a.clone() })
    }
}

fn add_atom_scaled(out: &mut LinExpr, a: Atom, k: BigInt) {
    if k.is_zero() {
        return;
    }
    let next = match out.coeffs.get(&a) {
        Some(cur) => cur.add(&k),
        None => k,
    };
    if next.is_zero() {
        out.coeffs.remove(&a);
    } else {
        out.coeffs.insert(a, next);
    }
}

fn add_lin_scaled(out: &mut LinExpr, src: &LinExpr, k: &BigInt) {
    if k.is_zero() {
        return;
    }
    if k.is_one() {
        out.constant = out.constant.add(&src.constant);
        for (a, c) in &src.coeffs {
            add_atom_scaled(out, a.clone(), c.clone());
        }
    } else if k.is_neg_one() {
        out.constant = out.constant.sub(&src.constant);
        for (a, c) in &src.coeffs {
            add_atom_scaled(out, a.clone(), c.neg_val());
        }
    } else {
        out.constant = out.constant.add(&src.constant.mul(k));
        for (a, c) in &src.coeffs {
            add_atom_scaled(out, a.clone(), c.mul(k));
        }
    }
}

fn term_to_lin_into(t: &Term, scale: &BigInt, out: &mut LinExpr) {
    if scale.is_zero() {
        return;
    }
    match t {
        Term::Int(v) => {
            out.constant = out.constant.add(&v.mul(scale));
        }
        Term::Var(n) => add_atom_scaled(out, Atom::Var(n.clone()), scale.clone()),
        Term::Len(arr) => add_atom_scaled(out, Atom::Len(arr.clone()), scale.clone()),
        Term::Add(a, b) => {
            term_to_lin_into(a, scale, out);
            term_to_lin_into(b, scale, out);
        }
        Term::Sub(a, b) => {
            term_to_lin_into(a, scale, out);
            let neg_s = scale.neg_val();
            term_to_lin_into(b, &neg_s, out);
        }
        Term::Mul(a, b) => {
            if let Term::Int(ca) = a.as_ref() {
                let s = scale.mul(ca);
                term_to_lin_into(b, &s, out);
                return;
            }
            if let Term::Int(cb) = b.as_ref() {
                let s = scale.mul(cb);
                term_to_lin_into(a, &s, out);
                return;
            }
            let la = term_to_lin(a);
            let lb = term_to_lin(b);
            if let Some(ca) = la.is_const() {
                let s = scale.mul(ca);
                add_lin_scaled(out, &lb, &s);
            } else if let Some(cb) = lb.is_const() {
                let s = scale.mul(cb);
                add_lin_scaled(out, &la, &s);
            } else {
                let m = mul_lin_expr(&la, &lb);
                add_lin_scaled(out, &m, scale);
            }
        }
        other => {
            let sub = term_to_lin_atom(other);
            add_lin_scaled(out, &sub, scale);
        }
    }
}

pub(crate) fn term_to_lin(t: &Term) -> LinExpr {
    match t {
        Term::Int(v) => LinExpr::from_big(v.clone()),
        Term::Var(n) => LinExpr::from_atom(Atom::Var(n.clone())),
        Term::Len(arr) => LinExpr::from_atom(Atom::Len(arr.clone())),
        Term::Add(_, _) | Term::Sub(_, _) | Term::Mul(_, _) => {
            let mut out = LinExpr::zero();
            term_to_lin_into(t, &BigInt::one(), &mut out);
            out
        }
        other => term_to_lin_atom(other),
    }
}

fn term_to_lin_atom(t: &Term) -> LinExpr {
    match t {
        Term::Int(v) => LinExpr::from_big(v.clone()),
        Term::Var(n) => LinExpr::from_atom(Atom::Var(n.clone())),
        Term::Len(arr) => LinExpr::from_atom(Atom::Len(arr.clone())),
        Term::Add(a, b) => term_to_lin(a).add(&term_to_lin(b)),
        Term::Sub(a, b) => term_to_lin(a).sub(&term_to_lin(b)),
        Term::Mul(a, b) => {
            let la = term_to_lin(a);
            let lb = term_to_lin(b);
            if let Some(ca) = la.is_const() {
                lb.scale_big(ca)
            } else if let Some(cb) = lb.is_const() {
                la.scale_big(cb)
            } else if la <= lb {
                LinExpr::from_atom(Atom::MulVar { lhs_lin: la, rhs_lin: lb })
            } else {
                LinExpr::from_atom(Atom::MulVar { lhs_lin: lb, rhs_lin: la })
            }
        }
        Term::Div(a, b) => {
            let la = term_to_lin(a);
            let lb = term_to_lin(b);
            if let Some(k) = lb.is_const().filter(|k| k.is_pos()) {
                if let Some(ca) = la.is_const().filter(|ca| !ca.is_neg()) {
                    LinExpr::from_big(ca.div_floor_pos(k))
                } else {
                    LinExpr::from_atom(Atom::DivConst { num_lin: la, denom: k.clone() })
                }
            } else {
                LinExpr::from_atom(Atom::DivVar { num_lin: la, denom_lin: lb })
            }
        }
        Term::Mod(a, b) => {
            let la = term_to_lin(a);
            let lb = term_to_lin(b);
            if let Some(k) = lb.is_const().filter(|k| k.is_pos()) {
                if let Some(ca) = la.is_const().filter(|ca| !ca.is_neg()) {
                    LinExpr::from_big(ca.div_rem_pos(k).1)
                } else {
                    LinExpr::from_atom(Atom::ModConst { num_lin: la, denom: k.clone() })
                }
            } else {
                LinExpr::from_atom(Atom::ModVar { num_lin: la, denom_lin: lb })
            }
        }
        Term::BitAnd(a, b) => {
            let la = term_to_lin(a);
            let lb = term_to_lin(b);
            if la.is_const().is_some_and(BigInt::is_zero) || lb.is_const().is_some_and(BigInt::is_zero) {
                return LinExpr::zero();
            }
            if la == lb {
                return la;
            }
            if let (Some(ca), Some(cb)) = (la.is_const(), lb.is_const()) {
                if !ca.is_neg() && !cb.is_neg() {
                    return LinExpr::from_big(ca.bitand_nn(cb));
                }
            }
            if la <= lb {
                LinExpr::from_atom(Atom::BitAnd { lhs_lin: la, rhs_lin: lb })
            } else {
                LinExpr::from_atom(Atom::BitAnd { lhs_lin: lb, rhs_lin: la })
            }
        }
        Term::BitOr(a, b) => {
            let la = term_to_lin(a);
            let lb = term_to_lin(b);
            if la.is_const().is_some_and(BigInt::is_zero) {
                return lb;
            }
            if lb.is_const().is_some_and(BigInt::is_zero) {
                return la;
            }
            if la == lb {
                return la;
            }
            if let (Some(ca), Some(cb)) = (la.is_const(), lb.is_const()) {
                if !ca.is_neg() && !cb.is_neg() {
                    return LinExpr::from_big(ca.bitor_nn(cb));
                }
            }
            if la <= lb {
                LinExpr::from_atom(Atom::BitOr { lhs_lin: la, rhs_lin: lb })
            } else {
                LinExpr::from_atom(Atom::BitOr { lhs_lin: lb, rhs_lin: la })
            }
        }
        Term::BitXor(a, b) => {
            let la = term_to_lin(a);
            let lb = term_to_lin(b);
            if la.is_const().is_some_and(BigInt::is_zero) {
                return lb;
            }
            if lb.is_const().is_some_and(BigInt::is_zero) {
                return la;
            }
            if la == lb {
                return LinExpr::zero();
            }
            if let (Some(ca), Some(cb)) = (la.is_const(), lb.is_const()) {
                if !ca.is_neg() && !cb.is_neg() {
                    return LinExpr::from_big(ca.bitxor_nn(cb));
                }
            }
            if la <= lb {
                LinExpr::from_atom(Atom::BitXor { lhs_lin: la, rhs_lin: lb })
            } else {
                LinExpr::from_atom(Atom::BitXor { lhs_lin: lb, rhs_lin: la })
            }
        }
        Term::Shl(a, s) => {
            let la = term_to_lin(a);
            let ls = term_to_lin(s);
            if la.is_const().is_some_and(BigInt::is_zero) {
                return LinExpr::zero();
            }
            if ls.is_const().is_some_and(BigInt::is_zero) {
                return la;
            }
            if let (Some(ca), Some(ks)) = (la.is_const(), ls.is_const_i128()) {
                if !ca.is_neg() && (0..=127).contains(&ks) && ca.bit_len() + (ks as usize) <= 256 {
                    return LinExpr::from_big(ca.shl_nn(ks as u32));
                }
            }
            LinExpr::from_atom(Atom::Shl { lhs_lin: la, shift_lin: ls })
        }
        Term::Shr(a, s) => {
            let la = term_to_lin(a);
            let ls = term_to_lin(s);
            if la.is_const().is_some_and(BigInt::is_zero) {
                return LinExpr::zero();
            }
            if ls.is_const().is_some_and(BigInt::is_zero) {
                return la;
            }
            if let (Some(ca), Some(ks)) = (la.is_const(), ls.is_const_i128()) {
                if !ca.is_neg() && (0..=127).contains(&ks) {
                    return LinExpr::from_big(ca.shr_nn(ks as u32));
                }
            }
            LinExpr::from_atom(Atom::Shr { lhs_lin: la, shift_lin: ls })
        }
        Term::Select { arr, idx } => LinExpr::from_atom(Atom::Select {
            arr: arr.clone(),
            idx_lin: term_to_lin(idx),
        }),
        Term::RangeCount { arr, needle, lo, hi } => {
            let lo_l = term_to_lin(lo);
            let hi_l = term_to_lin(hi);
            // Base axiom: `lo == hi => RangeCount(arr, n, lo, hi) = 0`
            if lo_l == hi_l {
                return LinExpr::zero();
            }
            // If both concrete and lo >= hi -> 0
            if let (Some(lv), Some(hv)) = (lo_l.is_const(), hi_l.is_const()) {
                if lv >= hv {
                    return LinExpr::zero();
                }
            }
            LinExpr::from_atom(Atom::RangeCount {
                arr: arr.clone(),
                needle_lin: term_to_lin(needle),
                lo_lin: lo_l,
                hi_lin: hi_l,
            })
        }
        Term::RangeProd { arr, lo, hi } => {
            let lo_l = term_to_lin(lo);
            let hi_l = term_to_lin(hi);
            if lo_l == hi_l {
                return LinExpr::from_const(1);
            }
            if let (Some(lv), Some(hv)) = (lo_l.is_const(), hi_l.is_const()) {
                if lv >= hv {
                    return LinExpr::from_const(1);
                }
            }
            LinExpr::from_atom(Atom::RangeProd {
                arr: arr.clone(),
                lo_lin: lo_l,
                hi_lin: hi_l,
            })
        }
        Term::Ite { cond, then_t, else_t } => {
            let tc = simplify_formula_basic(cond);
            match tc {
                Formula::True => term_to_lin(then_t),
                Formula::False => term_to_lin(else_t),
                other => {
                    let lt = term_to_lin(then_t);
                    let le = term_to_lin(else_t);
                    if lt == le {
                        lt
                    } else {
                        LinExpr::from_atom(Atom::Ite {
                            cond: canonicalize_atom_cond(&other),
                            then_lin: lt,
                            else_lin: le,
                        })
                    }
                }
            }
        }
        Term::Uninterp { name, args } => LinExpr::from_atom(Atom::Uninterp {
            name: name.clone(),
            args_lin: args.iter().map(term_to_lin).collect(),
        }),
    }
}

/// Canonicalize simple equality/inequality conditions inside `Ite` so structurally equivalent
/// conditions (like `xs[i + 0] == needle` vs `xs[i] == needle`) hash to the exact same `Atom`!
pub(crate) fn canonicalize_atom_cond(f: &Formula) -> Formula {
    match f {
        Formula::Eq(a, b) => {
            let diff = term_to_lin(a).sub(&term_to_lin(b));
            if let Some(c) = diff.is_const() {
                if c.is_zero() { Formula::True } else { Formula::False }
            } else {
                // Normalize sign so leading atom coeff > 0
                let canon = normalize_eq_lin(&diff);
                Formula::Eq(lin_to_term(&canon), Term::int(0))
            }
        }
        Formula::Ne(a, b) => {
            let diff = term_to_lin(a).sub(&term_to_lin(b));
            if let Some(c) = diff.is_const() {
                if !c.is_zero() { Formula::True } else { Formula::False }
            } else {
                let canon = normalize_eq_lin(&diff);
                Formula::Ne(lin_to_term(&canon), Term::int(0))
            }
        }
        other => other.clone(),
    }
}

fn normalize_eq_lin(e: &LinExpr) -> LinExpr {
    if let Some((_, first_c)) = e.coeffs.iter().next() {
        if first_c.is_neg() {
            return e.neg();
        }
    }
    e.clone()
}

pub(crate) fn lin_to_term(e: &LinExpr) -> Term {
    let mut acc: Option<Term> = if !e.constant.is_zero() || e.coeffs.is_empty() {
        Some(Term::Int(e.constant.clone()))
    } else {
        None
    };
    for (atom, c) in &e.coeffs {
        let at = atom_to_term(atom);
        let scaled = if c.is_one() { at } else { Term::mul(Term::Int(c.clone()), at) };
        acc = Some(match acc {
            None => scaled,
            Some(prev) => Term::add(prev, scaled),
        });
    }
    acc.unwrap_or_else(|| Term::int(0))
}

pub(crate) fn atom_to_term(a: &Atom) -> Term {
    match a {
        Atom::Var(s) => Term::Var(s.clone()),
        Atom::Len(s) => Term::Len(s.clone()),
        Atom::Select { arr, idx_lin } => Term::Select {
            arr: arr.clone(),
            idx: Box::new(lin_to_term(idx_lin)),
        },
        Atom::RangeCount { arr, needle_lin, lo_lin, hi_lin } => Term::RangeCount {
            arr: arr.clone(),
            needle: Box::new(lin_to_term(needle_lin)),
            lo: Box::new(lin_to_term(lo_lin)),
            hi: Box::new(lin_to_term(hi_lin)),
        },
        Atom::RangeProd { arr, lo_lin, hi_lin } => Term::RangeProd {
            arr: arr.clone(),
            lo: Box::new(lin_to_term(lo_lin)),
            hi: Box::new(lin_to_term(hi_lin)),
        },
        Atom::Ite { cond, then_lin, else_lin } => {
            Term::ite(cond.clone(), lin_to_term(then_lin), lin_to_term(else_lin))
        }
        Atom::DivConst { num_lin, denom } => Term::div(lin_to_term(num_lin), Term::Int(denom.clone())),
        Atom::ModConst { num_lin, denom } => Term::rem(lin_to_term(num_lin), Term::Int(denom.clone())),
        Atom::MulVar { lhs_lin, rhs_lin } => Term::mul(lin_to_term(lhs_lin), lin_to_term(rhs_lin)),
        Atom::DivVar { num_lin, denom_lin } => Term::div(lin_to_term(num_lin), lin_to_term(denom_lin)),
        Atom::ModVar { num_lin, denom_lin } => Term::rem(lin_to_term(num_lin), lin_to_term(denom_lin)),
        Atom::BitAnd { lhs_lin, rhs_lin } => Term::bit_and(lin_to_term(lhs_lin), lin_to_term(rhs_lin)),
        Atom::BitOr { lhs_lin, rhs_lin } => Term::bit_or(lin_to_term(lhs_lin), lin_to_term(rhs_lin)),
        Atom::BitXor { lhs_lin, rhs_lin } => Term::bit_xor(lin_to_term(lhs_lin), lin_to_term(rhs_lin)),
        Atom::Shl { lhs_lin, shift_lin } => Term::shl(lin_to_term(lhs_lin), lin_to_term(shift_lin)),
        Atom::Shr { lhs_lin, shift_lin } => Term::shr(lin_to_term(lhs_lin), lin_to_term(shift_lin)),
        Atom::Uninterp { name, args_lin } => Term::Uninterp {
            name: name.clone(),
            args: args_lin.iter().map(lin_to_term).collect(),
        },
    }
}

pub(crate) fn simplify_formula_basic(f: &Formula) -> Formula {
    match f {
        Formula::True | Formula::False => f.clone(),
        Formula::Not(inner) => match simplify_formula_basic(inner) {
            Formula::True => Formula::False,
            Formula::False => Formula::True,
            Formula::Not(x) => *x,
            Formula::And(fs) => {
                Formula::or(fs.into_iter().map(|x| simplify_formula_basic(&Formula::not(x))).collect())
            }
            Formula::Or(fs) => {
                Formula::and(fs.into_iter().map(|x| simplify_formula_basic(&Formula::not(x))).collect())
            }
            Formula::Implies(a, b) => Formula::and(vec![
                simplify_formula_basic(&a),
                simplify_formula_basic(&Formula::not(*b)),
            ]),
            Formula::Exists { var, lo, hi, body } => simplify_formula_basic(&Formula::Forall {
                var,
                lo,
                hi,
                body: Box::new(Formula::not(*body)),
            }),
            other => Formula::not(other),
        },
        Formula::Implies(a, b) => Formula::implies(
            simplify_formula_basic(a),
            simplify_formula_basic(b),
        ),
        Formula::And(fs) => Formula::and(fs.iter().map(simplify_formula_basic).collect()),
        Formula::Or(fs) => Formula::or(fs.iter().map(simplify_formula_basic).collect()),
        Formula::Eq(a, b) => {
            let d = term_to_lin(a).sub(&term_to_lin(b));
            if let Some(c) = d.is_const() {
                if c.is_zero() { Formula::True } else { Formula::False }
            } else {
                f.clone()
            }
        }
        Formula::Ne(a, b) => {
            let d = term_to_lin(a).sub(&term_to_lin(b));
            if let Some(c) = d.is_const() {
                if !c.is_zero() { Formula::True } else { Formula::False }
            } else {
                f.clone()
            }
        }
        Formula::Lt(a, b) => {
            let d = term_to_lin(a).sub(&term_to_lin(b));
            if let Some(c) = d.is_const() {
                if c.is_neg() { Formula::True } else { Formula::False }
            } else {
                f.clone()
            }
        }
        Formula::Le(a, b) => {
            let d = term_to_lin(a).sub(&term_to_lin(b));
            if let Some(c) = d.is_const() {
                if !c.is_pos() { Formula::True } else { Formula::False }
            } else {
                f.clone()
            }
        }
        Formula::Gt(a, b) => {
            let d = term_to_lin(a).sub(&term_to_lin(b));
            if let Some(c) = d.is_const() {
                if c.is_pos() { Formula::True } else { Formula::False }
            } else {
                f.clone()
            }
        }
        Formula::Ge(a, b) => {
            let d = term_to_lin(a).sub(&term_to_lin(b));
            if let Some(c) = d.is_const() {
                if !c.is_neg() { Formula::True } else { Formula::False }
            } else {
                f.clone()
            }
        }
        Formula::Forall { var, lo, hi, body } => {
            let body_s = simplify_formula_basic(body);
            if body_s == Formula::True {
                return Formula::True;
            }
            let lo_l = term_to_lin(lo);
            let hi_l = term_to_lin(hi);
            if let Some(diff) = hi_l.sub(&lo_l).is_const() {
                if !diff.is_pos() {
                    return Formula::True;
                }
            }
            Formula::Forall {
                var: var.clone(),
                lo: lo.clone(),
                hi: hi.clone(),
                body: Box::new(body_s),
            }
        }
        Formula::Exists { var, lo, hi, body } => {
            let body_s = simplify_formula_basic(body);
            if body_s == Formula::False {
                return Formula::False;
            }
            let lo_l = term_to_lin(lo);
            let hi_l = term_to_lin(hi);
            if let Some(diff) = hi_l.sub(&lo_l).is_const() {
                if !diff.is_pos() {
                    return Formula::False;
                }
            }
            Formula::Exists {
                var: var.clone(),
                lo: lo.clone(),
                hi: hi.clone(),
                body: Box::new(body_s),
            }
        }
    }
}

pub(crate) fn apply_lin_subst(expr: &LinExpr, subst: &[(Atom, LinExpr)]) -> LinExpr {
    let mut cur = expr.clone();
    for (var, repl) in subst {
        if cur.coeffs.contains_key(var) {
            cur = cur.subst_atom(var, repl);
        }
    }
    cur
}

pub(crate) fn collect_atoms_in_lin(e: &LinExpr, out: &mut BTreeSet<Atom>) {
    for a in e.coeffs.keys() {
        if out.insert(a.clone()) {
            match a {
                Atom::Select { idx_lin, .. } => collect_atoms_in_lin(idx_lin, out),
                Atom::RangeCount { needle_lin, lo_lin, hi_lin, .. } => {
                    collect_atoms_in_lin(needle_lin, out);
                    collect_atoms_in_lin(lo_lin, out);
                    collect_atoms_in_lin(hi_lin, out);
                }
                Atom::RangeProd { lo_lin, hi_lin, .. } => {
                    collect_atoms_in_lin(lo_lin, out);
                    collect_atoms_in_lin(hi_lin, out);
                }
                Atom::Ite { then_lin, else_lin, .. } => {
                    collect_atoms_in_lin(then_lin, out);
                    collect_atoms_in_lin(else_lin, out);
                }
                Atom::DivConst { num_lin, .. } | Atom::ModConst { num_lin, .. } => {
                    collect_atoms_in_lin(num_lin, out);
                }
                Atom::MulVar { lhs_lin, rhs_lin } => {
                    collect_atoms_in_lin(lhs_lin, out);
                    collect_atoms_in_lin(rhs_lin, out);
                }
                Atom::DivVar { num_lin, denom_lin } | Atom::ModVar { num_lin, denom_lin } => {
                    collect_atoms_in_lin(num_lin, out);
                    collect_atoms_in_lin(denom_lin, out);
                }
                Atom::BitAnd { lhs_lin, rhs_lin }
                | Atom::BitOr { lhs_lin, rhs_lin }
                | Atom::BitXor { lhs_lin, rhs_lin } => {
                    collect_atoms_in_lin(lhs_lin, out);
                    collect_atoms_in_lin(rhs_lin, out);
                }
                Atom::Shl { lhs_lin, shift_lin } | Atom::Shr { lhs_lin, shift_lin } => {
                    collect_atoms_in_lin(lhs_lin, out);
                    collect_atoms_in_lin(shift_lin, out);
                }
                Atom::Uninterp { args_lin, .. } => {
                    for al in args_lin {
                        collect_atoms_in_lin(al, out);
                    }
                }
                Atom::Var(_) | Atom::Len(_) => {}
            }
        }
    }
}

pub(super) fn collect_atoms_in_system(
    eqs: &[LinExpr],
    les: &[LinExpr],
    nes: &[(Term, Term)],
) -> BTreeSet<Atom> {
    let mut out = BTreeSet::new();
    for e in eqs.iter().chain(les.iter()) {
        collect_atoms_in_lin(e, &mut out);
    }
    for (x, y) in nes {
        collect_atoms_in_lin(&term_to_lin(x), &mut out);
        collect_atoms_in_lin(&term_to_lin(y), &mut out);
    }
    out
}
