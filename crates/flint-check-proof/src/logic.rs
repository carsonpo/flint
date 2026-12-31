//! Logic AST, linear normal form (`LinExpr` over `BigInt`), polynomial normal form,
//! substitution, simplification, JSON deserialization, and pretty-printing.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::bigint::BigInt;
use crate::json::Json;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub(crate) enum BinOp { Add, Sub, Mul, Div, Mod, BitAnd, BitOr, BitXor, Shl, Shr }

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub(crate) enum CmpOp { Eq, Ne, Lt, Le, Gt, Ge }

/// Logical term AST.
///
/// NOTE: Variant declaration order defines the derived `Ord`, which determines the
/// canonical ordering of `BTreeSet<UnfoldKey>` in recursive `spec fn` axiom unfolding.
/// It MUST match `flint-proof`'s `Term` variant order:
/// `Int < Var < Bin(Add..Shr) < Select < Len < Ite < RangeCount < RangeProd < Uninterp`.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub(crate) enum Term {
    Int(BigInt),
    Var(String),
    Bin(BinOp, Box<Term>, Box<Term>),
    Select(String, Box<Term>),
    Len(String),
    Ite(Box<Formula>, Box<Term>, Box<Term>),
    RangeCount(String, Box<Term>, Box<Term>, Box<Term>),
    RangeProd(String, Box<Term>, Box<Term>),
    Uninterp(String, Vec<Term>),
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub(crate) enum Formula {
    True, False, Cmp(CmpOp, Term, Term), Not(Box<Formula>),
    And(Vec<Formula>), Or(Vec<Formula>), Implies(Box<Formula>, Box<Formula>),
    Forall { var: String, lo: Term, hi: Term, body: Box<Formula> },
    Exists { var: String, lo: Term, hi: Term, body: Box<Formula> },
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub(crate) enum Atom {
    Var(String), Len(String), Select { arr: String, idx: LinExpr },
    RangeCount { arr: String, needle: LinExpr, lo: LinExpr, hi: LinExpr },
    RangeProd { arr: String, lo: LinExpr, hi: LinExpr },
    Ite { cond: Formula, then_l: LinExpr, else_l: LinExpr },
    DivConst { num: LinExpr, denom: BigInt }, ModConst { num: LinExpr, denom: BigInt },
    DivVar { num: LinExpr, denom: LinExpr }, ModVar { num: LinExpr, denom: LinExpr },
    MulVar { lhs: LinExpr, rhs: LinExpr },
    BitAnd { lhs: LinExpr, rhs: LinExpr },
    BitOr { lhs: LinExpr, rhs: LinExpr },
    BitXor { lhs: LinExpr, rhs: LinExpr },
    Shl { lhs: LinExpr, shift: LinExpr },
    Shr { lhs: LinExpr, shift: LinExpr },
    Uninterp { name: String, args: Vec<LinExpr> },
}

/// Compact sorted-vector map for `LinExpr` (typically 1–4 terms; avoids ~1 KB BTreeMap leaf nodes).
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub(crate) struct VecMap<K, V>(Vec<(K, V)>);

impl<K: Ord, V> VecMap<K, V> {
    #[inline] pub(crate) fn new() -> Self { Self(Vec::new()) }
    #[inline] pub(crate) fn from_sorted(v: Vec<(K, V)>) -> Self { Self(v) }
    #[inline] pub(crate) fn is_empty(&self) -> bool { self.0.is_empty() }
    #[inline] pub(crate) fn len(&self) -> usize { self.0.len() }
    #[inline] pub(crate) fn iter(&self) -> impl DoubleEndedIterator<Item = (&K, &V)> + ExactSizeIterator { self.0.iter().map(|(k, v)| (k, v)) }
    #[inline] pub(crate) fn keys(&self) -> impl DoubleEndedIterator<Item = &K> + ExactSizeIterator { self.0.iter().map(|(k, _)| k) }
    #[inline] pub(crate) fn values(&self) -> impl DoubleEndedIterator<Item = &V> + ExactSizeIterator { self.0.iter().map(|(_, v)| v) }
    #[inline] pub(crate) fn values_mut(&mut self) -> impl DoubleEndedIterator<Item = &mut V> + ExactSizeIterator { self.0.iter_mut().map(|(_, v)| v) }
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
    pub(crate) fn insert(&mut self, key: K, val: V) -> Option<V> {
        match self.0.binary_search_by(|(k, _)| k.cmp(&key)) {
            Ok(i) => Some(std::mem::replace(&mut self.0[i].1, val)),
            Err(i) => { self.0.insert(i, (key, val)); None }
        }
    }
    pub(crate) fn remove(&mut self, key: &K) -> Option<V> {
        match self.0.binary_search_by(|(k, _)| k.cmp(key)) {
            Ok(i) => Some(self.0.remove(i).1),
            Err(_) => None,
        }
    }
}

impl<'a, K, V> IntoIterator for &'a VecMap<K, V> {
    type Item = (&'a K, &'a V);
    type IntoIter = std::iter::Map<std::slice::Iter<'a, (K, V)>, fn(&'a (K, V)) -> (&'a K, &'a V)>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        fn split<K, V>((k, v): &(K, V)) -> (&K, &V) { (k, v) }
        self.0.iter().map(split)
    }
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub(crate) struct LinExpr {
    pub(crate) coeffs: VecMap<Atom, BigInt>,
    pub(crate) constant: BigInt,
}

impl LinExpr {
    #[inline] pub(crate) fn zero() -> Self { Self { coeffs: VecMap::new(), constant: BigInt::zero() } }
    #[inline] pub(crate) fn from_c(c: BigInt) -> Self { Self { coeffs: VecMap::new(), constant: c } }
    #[inline] pub(crate) fn i(c: i128) -> Self { Self::from_c(BigInt::from_i128(c)) }
    #[inline] pub(crate) fn atom(a: Atom) -> Self { Self { coeffs: VecMap::from_sorted(vec![(a, BigInt::one())]), constant: BigInt::zero() } }
    #[inline] pub(crate) fn is_const(&self) -> Option<&BigInt> { self.coeffs.is_empty().then_some(&self.constant) }
    pub(crate) fn add(&self, o: &Self) -> Self {
        let (a, b) = (&self.coeffs.0, &o.coeffs.0);
        let mut out = Vec::with_capacity(a.len() + b.len());
        let (mut i, mut j) = (0usize, 0usize);
        while i < a.len() && j < b.len() {
            match a[i].0.cmp(&b[j].0) {
                std::cmp::Ordering::Less => { out.push(a[i].clone()); i += 1; }
                std::cmp::Ordering::Greater => { out.push(b[j].clone()); j += 1; }
                std::cmp::Ordering::Equal => {
                    let s = a[i].1.add(&b[j].1);
                    if !s.is_zero() { out.push((a[i].0.clone(), s)); }
                    i += 1; j += 1;
                }
            }
        }
        out.extend_from_slice(&a[i..]);
        out.extend_from_slice(&b[j..]);
        Self { coeffs: VecMap::from_sorted(out), constant: self.constant.add(&o.constant) }
    }
    pub(crate) fn add_scaled_assign(&mut self, o: &Self, k: &BigInt) {
        if k.is_zero() { return; }
        let k_one = k == &BigInt::one();
        let k_neg = k == &BigInt::from_i128(-1);
        let dc = if k_one { o.constant.clone() } else if k_neg { o.constant.neg_val() } else { o.constant.mul(k) };
        self.constant = self.constant.add(&dc);
        if o.coeffs.0.is_empty() { return; }
        if self.coeffs.0.is_empty() {
            self.coeffs.0.reserve(o.coeffs.0.len());
            for (ak, av) in &o.coeffs.0 {
                let v = if k_one { av.clone() } else if k_neg { av.neg_val() } else { av.mul(k) };
                if !v.is_zero() { self.coeffs.0.push((ak.clone(), v)); }
            }
            return;
        }
        let a = std::mem::take(&mut self.coeffs.0);
        let b = &o.coeffs.0;
        let mut out = Vec::with_capacity(a.len() + b.len());
        let mut ai = a.into_iter().peekable();
        let mut j = 0usize;
        while let (Some((ak, _)), Some((bk, bv))) = (ai.peek(), b.get(j)) {
            match ak.cmp(bk) {
                std::cmp::Ordering::Less => out.push(ai.next().unwrap()),
                std::cmp::Ordering::Greater => {
                    let v = if k_one { bv.clone() } else if k_neg { bv.neg_val() } else { bv.mul(k) };
                    if !v.is_zero() { out.push((bk.clone(), v)); }
                    j += 1;
                }
                std::cmp::Ordering::Equal => {
                    let (ak, av) = ai.next().unwrap();
                    let delta = if k_one { bv.clone() } else if k_neg { bv.neg_val() } else { bv.mul(k) };
                    let s = av.add(&delta);
                    if !s.is_zero() { out.push((ak, s)); }
                    j += 1;
                }
            }
        }
        out.extend(ai);
        while j < b.len() {
            let (bk, bv) = &b[j];
            let v = if k_one { bv.clone() } else if k_neg { bv.neg_val() } else { bv.mul(k) };
            if !v.is_zero() { out.push((bk.clone(), v)); }
            j += 1;
        }
        self.coeffs.0 = out;
    }
    pub(crate) fn scale(&self, k: &BigInt) -> Self {
        if k.is_zero() { return Self::zero(); }
        if k == &BigInt::one() { return self.clone(); }
        if k == &BigInt::from_i128(-1) { return self.neg(); }
        Self {
            coeffs: VecMap::from_sorted(self.coeffs.0.iter().map(|(a, v)| (a.clone(), v.mul(k))).collect()),
            constant: self.constant.mul(k),
        }
    }
    pub(crate) fn neg(&self) -> Self {
        Self {
            coeffs: VecMap::from_sorted(self.coeffs.0.iter().map(|(a, v)| (a.clone(), v.neg_val())).collect()),
            constant: self.constant.neg_val(),
        }
    }
    pub(crate) fn sub(&self, o: &Self) -> Self {
        let (a, b) = (&self.coeffs.0, &o.coeffs.0);
        let mut out = Vec::with_capacity(a.len() + b.len());
        let (mut i, mut j) = (0usize, 0usize);
        while i < a.len() && j < b.len() {
            match a[i].0.cmp(&b[j].0) {
                std::cmp::Ordering::Less => { out.push(a[i].clone()); i += 1; }
                std::cmp::Ordering::Greater => { out.push((b[j].0.clone(), b[j].1.neg_val())); j += 1; }
                std::cmp::Ordering::Equal => {
                    let d = a[i].1.sub(&b[j].1);
                    if !d.is_zero() { out.push((a[i].0.clone(), d)); }
                    i += 1; j += 1;
                }
            }
        }
        out.extend_from_slice(&a[i..]);
        while j < b.len() {
            out.push((b[j].0.clone(), b[j].1.neg_val()));
            j += 1;
        }
        Self { coeffs: VecMap::from_sorted(out), constant: self.constant.sub(&o.constant) }
    }
}

pub(crate) fn mul_lin(a: &LinExpr, b: &LinExpr) -> LinExpr {
    if let Some(ca) = a.is_const() { return b.scale(ca); }
    if let Some(cb) = b.is_const() { return a.scale(cb); }
    if a <= b { LinExpr::atom(Atom::MulVar { lhs: a.clone(), rhs: b.clone() }) }
    else { LinExpr::atom(Atom::MulVar { lhs: b.clone(), rhs: a.clone() }) }
}

const MAX_POLY_DEGREE: u32 = 8;
const MAX_POLY_TERMS: usize = 128;
type Monomial = BTreeMap<Atom, u32>;
pub(crate) type Poly = BTreeMap<Monomial, BigInt>;

fn mono_deg(m: &Monomial) -> u32 { m.values().copied().fold(0u32, u32::saturating_add) }
fn poly_c(c: BigInt) -> Poly { let mut p = BTreeMap::new(); if !c.is_zero() { p.insert(BTreeMap::new(), c); } p }
fn poly_a(a: Atom) -> Poly { let mut m = BTreeMap::new(); m.insert(a, 1); let mut p = BTreeMap::new(); p.insert(m, BigInt::one()); p }

fn poly_add(a: &Poly, b: &Poly) -> Result<Poly, String> {
    let mut out = a.clone();
    for (m, c) in b {
        let nv = out.get(m).map_or_else(|| c.clone(), |x| x.add(c));
        if nv.is_zero() { out.remove(m); } else { out.insert(m.clone(), nv); }
        if out.len() > MAX_POLY_TERMS { return Err("poly_eq term limit exceeded".into()); }
    }
    Ok(out)
}

fn poly_sub(a: &Poly, b: &Poly) -> Result<Poly, String> {
    let mut out = a.clone();
    for (m, c) in b {
        let neg = c.neg_val();
        let nv = match out.get(m) { Some(x) => x.add(&neg), None => neg };
        if nv.is_zero() { out.remove(m); } else { out.insert(m.clone(), nv); }
        if out.len() > MAX_POLY_TERMS { return Err("poly_eq term limit exceeded".into()); }
    }
    Ok(out)
}

fn poly_scale(a: &Poly, k: &BigInt) -> Poly {
    if k.is_zero() { return BTreeMap::new(); }
    a.iter().filter_map(|(m, c)| { let nv = c.mul(k); (!nv.is_zero()).then(|| (m.clone(), nv)) }).collect()
}

fn poly_mul(a: &Poly, b: &Poly) -> Result<Poly, String> {
    if a.is_empty() || b.is_empty() { return Ok(BTreeMap::new()); }
    let mut out: Poly = BTreeMap::new();
    for (ma, ca) in a {
        let da = mono_deg(ma);
        for (mb, cb) in b {
            if da.saturating_add(mono_deg(mb)) > MAX_POLY_DEGREE { return Err("poly_eq degree limit exceeded".into()); }
            let mut pm = ma.clone();
            for (at, &e) in mb { *pm.entry(at.clone()).or_insert(0) += e; }
            let pc = ca.mul(cb);
            let nv = match out.get(&pm) { Some(x) => x.add(&pc), None => pc };
            if nv.is_zero() { out.remove(&pm); } else { out.insert(pm, nv); }
            if out.len() > MAX_POLY_TERMS { return Err("poly_eq term limit exceeded".into()); }
        }
    }
    Ok(out)
}

fn atom_to_poly(a: &Atom) -> Result<Poly, String> {
    match a {
        Atom::MulVar { lhs, rhs } => poly_mul(&lin_to_poly(lhs)?, &lin_to_poly(rhs)?),
        other => Ok(poly_a(other.clone())),
    }
}

fn lin_to_poly(l: &LinExpr) -> Result<Poly, String> {
    let mut acc = poly_c(l.constant.clone());
    for (a, c) in &l.coeffs { acc = poly_add(&acc, &poly_scale(&atom_to_poly(a)?, c))?; }
    Ok(acc)
}

pub(crate) fn term_to_poly(t: &Term) -> Result<Poly, String> {
    match t {
        Term::Int(v) => Ok(poly_c(v.clone())),
        Term::Bin(BinOp::Add, a, b) => poly_add(&term_to_poly(a)?, &term_to_poly(b)?),
        Term::Bin(BinOp::Sub, a, b) => poly_sub(&term_to_poly(a)?, &term_to_poly(b)?),
        Term::Bin(BinOp::Mul, a, b) => poly_mul(&term_to_poly(a)?, &term_to_poly(b)?),
        _ => lin_to_poly(&term_to_lin(t)),
    }
}

impl Term {
    pub(crate) fn ite(c: Formula, t: Term, e: Term) -> Term {
        match c {
            Formula::True => t,
            Formula::False => e,
            _ if t == e => t,
            other => Term::Ite(Box::new(other), Box::new(t), Box::new(e)),
        }
    }
    pub(crate) fn subst(&self, v: &str, r: &Term) -> Term {
        let s = |x: &Term| Box::new(x.subst(v, r));
        match self {
            Term::Int(_) | Term::Len(_) => self.clone(),
            Term::Var(n) => if n == v { r.clone() } else { self.clone() },
            Term::Select(a, i) => Term::Select(a.clone(), s(i)),
            Term::RangeCount(a, n, l, h) => Term::RangeCount(a.clone(), s(n), s(l), s(h)),
            Term::RangeProd(a, l, h) => Term::RangeProd(a.clone(), s(l), s(h)),
            Term::Ite(c, t, e) => Term::Ite(Box::new(c.subst(v, r)), s(t), s(e)),
            Term::Bin(op, a, b) => Term::Bin(*op, s(a), s(b)),
            Term::Uninterp(n, args) => Term::Uninterp(n.clone(), args.iter().map(|x| x.subst(v, r)).collect()),
        }
    }
    pub(crate) fn subst_slice(&self, old_a: &str, new_a: &str) -> Term {
        let s = |x: &Term| Box::new(x.subst_slice(old_a, new_a));
        let rn = |a: &str| if a == old_a { new_a.to_string() } else { a.to_string() };
        match self {
            Term::Int(_) | Term::Var(_) => self.clone(),
            Term::Len(a) => Term::Len(rn(a)),
            Term::Select(a, i) => Term::Select(rn(a), s(i)),
            Term::RangeCount(a, n, l, h) => Term::RangeCount(rn(a), s(n), s(l), s(h)),
            Term::RangeProd(a, l, h) => Term::RangeProd(rn(a), s(l), s(h)),
            Term::Ite(c, t, e) => Term::Ite(Box::new(c.subst_slice(old_a, new_a)), s(t), s(e)),
            Term::Bin(op, a, b) => Term::Bin(*op, s(a), s(b)),
            Term::Uninterp(n, args) => {
                let n2 = if let Some(r) = n.strip_prefix("__load_u64_le_") {
                    if r == old_a { format!("__load_u64_le_{new_a}") } else { n.clone() }
                } else if let Some(rest) = n.strip_prefix("__specfn:") {
                    let mut parts = rest.split(':');
                    if let Some(fn_name) = parts.next() {
                        let mut out = format!("__specfn:{fn_name}");
                        for arr_arg in parts {
                            out.push(':');
                            out.push_str(if arr_arg == old_a { new_a } else { arr_arg });
                        }
                        out
                    } else {
                        n.clone()
                    }
                } else {
                    n.clone()
                };
                Term::Uninterp(n2, args.iter().map(|x| x.subst_slice(old_a, new_a)).collect())
            }
        }
    }
    pub(crate) fn subst_select(&self, arr: &str, store_idx: &Term, store_val: &Term, rp_havoc: &str) -> Term {
        let s = |x: &Term| Box::new(x.subst_select(arr, store_idx, store_val, rp_havoc));
        match self {
            Term::Int(_) | Term::Var(_) | Term::Len(_) => self.clone(),
            Term::Select(a, i) => {
                let i2 = i.subst_select(arr, store_idx, store_val, rp_havoc);
                if a == arr {
                    if &i2 == store_idx {
                        store_val.clone()
                    } else {
                        Term::Ite(
                            Box::new(Formula::Cmp(CmpOp::Eq, i2.clone(), store_idx.clone())),
                            Box::new(store_val.clone()),
                            Box::new(Term::Select(a.clone(), Box::new(i2))),
                        )
                    }
                } else {
                    Term::Select(a.clone(), Box::new(i2))
                }
            }
            Term::RangeCount(a, n, l, h) => {
                let n2 = n.subst_select(arr, store_idx, store_val, rp_havoc);
                let l2 = l.subst_select(arr, store_idx, store_val, rp_havoc);
                let h2 = h.subst_select(arr, store_idx, store_val, rp_havoc);
                let base_rc = Term::RangeCount(
                    a.clone(),
                    Box::new(n2.clone()),
                    Box::new(l2.clone()),
                    Box::new(h2.clone()),
                );
                if a == arr {
                    let in_range = Formula::and_f(vec![
                        Formula::Cmp(CmpOp::Le, l2, store_idx.clone()),
                        Formula::Cmp(CmpOp::Lt, store_idx.clone(), h2),
                    ]);
                    let old_hit = Term::ite(
                        Formula::Cmp(
                            CmpOp::Eq,
                            Term::Select(a.clone(), Box::new(store_idx.clone())),
                            n2.clone(),
                        ),
                        Term::Int(BigInt::one()),
                        Term::Int(BigInt::zero()),
                    );
                    let new_hit = Term::ite(
                        Formula::Cmp(CmpOp::Eq, store_val.clone(), n2),
                        Term::Int(BigInt::one()),
                        Term::Int(BigInt::zero()),
                    );
                    let updated = Term::Bin(
                        BinOp::Add,
                        Box::new(Term::Bin(
                            BinOp::Sub,
                            Box::new(base_rc.clone()),
                            Box::new(old_hit),
                        )),
                        Box::new(new_hit),
                    );
                    Term::ite(in_range, updated, base_rc)
                } else {
                    base_rc
                }
            }
            Term::RangeProd(a, l, h) => {
                let l2 = l.subst_select(arr, store_idx, store_val, rp_havoc);
                let h2 = h.subst_select(arr, store_idx, store_val, rp_havoc);
                let old_prod = Term::RangeProd(a.clone(), Box::new(l2.clone()), Box::new(h2.clone()));
                if a == arr {
                    let inside = Formula::and_f(vec![
                        Formula::Cmp(CmpOp::Le, l2.clone(), store_idx.clone()),
                        Formula::Cmp(CmpOp::Lt, store_idx.clone(), h2.clone()),
                    ]);
                    let unknown_prod = Term::RangeProd(rp_havoc.to_string(), Box::new(l2), Box::new(h2));
                    Term::ite(inside, unknown_prod, old_prod)
                } else {
                    old_prod
                }
            }
            Term::Ite(c, t, e) => Term::Ite(Box::new(c.subst_select(arr, store_idx, store_val, rp_havoc)), s(t), s(e)),
            Term::Bin(op, a, b) => Term::Bin(*op, s(a), s(b)),
            Term::Uninterp(n, args) => {
                let n2 = if let Some(r) = n.strip_prefix("__load_u64_le_") {
                    if r == arr { format!("__load_u64_le_{rp_havoc}") } else { n.clone() }
                } else if let Some(rest) = n.strip_prefix("__specfn:") {
                    let mut parts = rest.split(':');
                    if let Some(fn_name) = parts.next() {
                        let mut out = format!("__specfn:{fn_name}");
                        for a_arg in parts {
                            out.push(':');
                            out.push_str(if a_arg == arr { rp_havoc } else { a_arg });
                        }
                        out
                    } else {
                        n.clone()
                    }
                } else {
                    n.clone()
                };
                Term::Uninterp(n2, args.iter().map(|x| x.subst_select(arr, store_idx, store_val, rp_havoc)).collect())
            }
        }
    }
    pub(crate) fn subst_push(&self, arr: &str, pushed_val: &Term) -> Term {
        let s = |x: &Term| Box::new(x.subst_push(arr, pushed_val));
        let stale = |a: &str| if a == arr { format!("{a}__push_havoc") } else { a.to_string() };
        match self {
            Term::Int(_) | Term::Var(_) => self.clone(),
            Term::Len(a) => {
                if a == arr {
                    Term::Bin(BinOp::Add, Box::new(Term::Len(a.clone())), Box::new(Term::Int(BigInt::one())))
                } else {
                    self.clone()
                }
            }
            Term::Select(a, i) => {
                let i2 = i.subst_push(arr, pushed_val);
                if a == arr {
                    let old_len = Term::Len(a.clone());
                    if i2 == old_len {
                        pushed_val.clone()
                    } else {
                        Term::Ite(
                            Box::new(Formula::Cmp(CmpOp::Eq, i2.clone(), old_len)),
                            Box::new(pushed_val.clone()),
                            Box::new(Term::Select(a.clone(), Box::new(i2))),
                        )
                    }
                } else {
                    Term::Select(a.clone(), Box::new(i2))
                }
            }
            Term::RangeCount(a, n, l, h) => Term::RangeCount(stale(a), s(n), s(l), s(h)),
            Term::RangeProd(a, l, h) => Term::RangeProd(stale(a), s(l), s(h)),
            Term::Ite(c, t, e) => Term::Ite(Box::new(c.subst_push(arr, pushed_val)), s(t), s(e)),
            Term::Bin(op, a, b) => Term::Bin(*op, s(a), s(b)),
            Term::Uninterp(n, args) => {
                let st = format!("{arr}__push_havoc");
                let n2 = if let Some(r) = n.strip_prefix("__load_u64_le_") {
                    if r == arr { format!("__load_u64_le_{st}") } else { n.clone() }
                } else if let Some(rest) = n.strip_prefix("__specfn:") {
                    let mut parts = rest.split(':');
                    if let Some(fn_name) = parts.next() {
                        let mut out = format!("__specfn:{fn_name}");
                        for a_arg in parts {
                            out.push(':');
                            out.push_str(if a_arg == arr { &st } else { a_arg });
                        }
                        out
                    } else {
                        n.clone()
                    }
                } else {
                    n.clone()
                };
                Term::Uninterp(n2, args.iter().map(|x| x.subst_push(arr, pushed_val)).collect())
            }
        }
    }
    pub(crate) fn subst_len(&self, arr: &str, new_len: &Term) -> Term {
        let s = |x: &Term| Box::new(x.subst_len(arr, new_len));
        let stale = |a: &str| if a == arr { format!("{a}__len_havoc") } else { a.to_string() };
        match self {
            Term::Int(_) | Term::Var(_) => self.clone(),
            Term::Len(a) => if a == arr { new_len.clone() } else { self.clone() },
            Term::Select(a, i) => Term::Select(a.clone(), s(i)),
            Term::RangeCount(a, n, l, h) => Term::RangeCount(stale(a), s(n), s(l), s(h)),
            Term::RangeProd(a, l, h) => Term::RangeProd(stale(a), s(l), s(h)),
            Term::Ite(c, t, e) => Term::Ite(Box::new(c.subst_len(arr, new_len)), s(t), s(e)),
            Term::Bin(op, a, b) => Term::Bin(*op, s(a), s(b)),
            Term::Uninterp(n, args) => {
                let st = format!("{arr}__len_havoc");
                let n2 = if let Some(r) = n.strip_prefix("__load_u64_le_") {
                    if r == arr { format!("__load_u64_le_{st}") } else { n.clone() }
                } else if let Some(rest) = n.strip_prefix("__specfn:") {
                    let mut parts = rest.split(':');
                    if let Some(fn_name) = parts.next() {
                        let mut out = format!("__specfn:{fn_name}");
                        for a_arg in parts {
                            out.push(':');
                            out.push_str(if a_arg == arr { &st } else { a_arg });
                        }
                        out
                    } else {
                        n.clone()
                    }
                } else {
                    n.clone()
                };
                Term::Uninterp(n2, args.iter().map(|x| x.subst_len(arr, new_len)).collect())
            }
        }
    }
    pub(crate) fn vars(&self, out: &mut BTreeSet<String>) {
        match self {
            Term::Int(_) | Term::Len(_) => {}
            Term::Var(v) => { out.insert(v.clone()); }
            Term::Select(_, i) => i.vars(out),
            Term::RangeCount(_, n, l, h) => { n.vars(out); l.vars(out); h.vars(out); }
            Term::RangeProd(_, l, h) => { l.vars(out); h.vars(out); }
            Term::Ite(c, t, e) => { c.vars(out); t.vars(out); e.vars(out); }
            Term::Bin(_, a, b) => { a.vars(out); b.vars(out); }
            Term::Uninterp(_, args) => args.iter().for_each(|a| a.vars(out)),
        }
    }
}

impl Formula {
    pub(crate) fn not_f(f: Formula) -> Formula {
        match f {
            Formula::True => Formula::False, Formula::False => Formula::True, Formula::Not(x) => *x,
            Formula::Cmp(op, a, b) => Formula::Cmp(match op {
                CmpOp::Eq => CmpOp::Ne, CmpOp::Ne => CmpOp::Eq, CmpOp::Lt => CmpOp::Ge,
                CmpOp::Ge => CmpOp::Lt, CmpOp::Le => CmpOp::Gt, CmpOp::Gt => CmpOp::Le,
            }, a, b),
            Formula::And(fs) => Formula::or_f(fs.into_iter().map(Formula::not_f).collect()),
            Formula::Or(fs) => Formula::and_f(fs.into_iter().map(Formula::not_f).collect()),
            Formula::Implies(a, b) => Formula::and_f(vec![*a, Formula::not_f(*b)]),
            Formula::Exists { var, lo, hi, body } => Formula::Forall {
                var,
                lo,
                hi,
                body: Box::new(Formula::not_f(*body)),
            },
            other => Formula::Not(Box::new(other)),
        }
    }
    pub(crate) fn and_f(fs: Vec<Formula>) -> Formula {
        let mut flat = Vec::new();
        for f in fs { match f { Formula::True => {} Formula::False => return Formula::False, Formula::And(s) => flat.extend(s), o => flat.push(o) } }
        match flat.len() { 0 => Formula::True, 1 => flat.pop().unwrap(), _ => Formula::And(flat) }
    }
    pub(crate) fn or_f(fs: Vec<Formula>) -> Formula {
        let mut flat = Vec::new();
        for f in fs { match f { Formula::False => {} Formula::True => return Formula::True, Formula::Or(s) => flat.extend(s), o => flat.push(o) } }
        match flat.len() { 0 => Formula::False, 1 => flat.pop().unwrap(), _ => Formula::Or(flat) }
    }
    /// Capture-avoiding substitution: alpha-renames inner `forall` binders whenever a free
    /// variable in `r` would otherwise be captured.
    pub(crate) fn subst(&self, v: &str, r: &Term) -> Formula {
        match self {
            Formula::True | Formula::False => self.clone(),
            Formula::Cmp(op, a, b) => Formula::Cmp(*op, a.subst(v, r), b.subst(v, r)),
            Formula::Not(x) => Formula::Not(Box::new(x.subst(v, r))),
            Formula::And(fs) => Formula::And(fs.iter().map(|x| x.subst(v, r)).collect()),
            Formula::Or(fs) => Formula::Or(fs.iter().map(|x| x.subst(v, r)).collect()),
            Formula::Implies(a, b) => Formula::Implies(Box::new(a.subst(v, r)), Box::new(b.subst(v, r))),
            Formula::Forall { var: bv, lo, hi, body } => {
                let (lo2, hi2) = (lo.subst(v, r), hi.subst(v, r));
                if bv == v {
                    Formula::Forall { var: bv.clone(), lo: lo2, hi: hi2, body: body.clone() }
                } else {
                    let mut rv = BTreeSet::new(); r.vars(&mut rv);
                    if rv.contains(bv) {
                        let mut avoid = BTreeSet::new();
                        body.vars(&mut avoid); lo2.vars(&mut avoid); hi2.vars(&mut avoid);
                        let mut fresh = format!("{bv}__a");
                        while rv.contains(&fresh) || avoid.contains(&fresh) || fresh == v {
                            fresh.push('a');
                        }
                        let renamed = body.subst(bv, &Term::Var(fresh.clone()));
                        Formula::Forall { var: fresh, lo: lo2, hi: hi2, body: Box::new(renamed.subst(v, r)) }
                    } else {
                        Formula::Forall { var: bv.clone(), lo: lo2, hi: hi2, body: Box::new(body.subst(v, r)) }
                    }
                }
            }
            Formula::Exists { var: bv, lo, hi, body } => {
                let (lo2, hi2) = (lo.subst(v, r), hi.subst(v, r));
                if bv == v {
                    Formula::Exists { var: bv.clone(), lo: lo2, hi: hi2, body: body.clone() }
                } else {
                    let mut rv = BTreeSet::new(); r.vars(&mut rv);
                    if rv.contains(bv) {
                        let mut avoid = BTreeSet::new();
                        body.vars(&mut avoid); lo2.vars(&mut avoid); hi2.vars(&mut avoid);
                        let mut fresh = format!("{bv}__a");
                        while rv.contains(&fresh) || avoid.contains(&fresh) || fresh == v {
                            fresh.push('a');
                        }
                        let renamed = body.subst(bv, &Term::Var(fresh.clone()));
                        Formula::Exists { var: fresh, lo: lo2, hi: hi2, body: Box::new(renamed.subst(v, r)) }
                    } else {
                        Formula::Exists { var: bv.clone(), lo: lo2, hi: hi2, body: Box::new(body.subst(v, r)) }
                    }
                }
            }
        }
    }
    pub(crate) fn subst_slice(&self, old_a: &str, new_a: &str) -> Formula {
        match self {
            Formula::True | Formula::False => self.clone(),
            Formula::Cmp(op, a, b) => Formula::Cmp(*op, a.subst_slice(old_a, new_a), b.subst_slice(old_a, new_a)),
            Formula::Not(x) => Formula::Not(Box::new(x.subst_slice(old_a, new_a))),
            Formula::And(fs) => Formula::And(fs.iter().map(|x| x.subst_slice(old_a, new_a)).collect()),
            Formula::Or(fs) => Formula::Or(fs.iter().map(|x| x.subst_slice(old_a, new_a)).collect()),
            Formula::Implies(a, b) => Formula::Implies(Box::new(a.subst_slice(old_a, new_a)), Box::new(b.subst_slice(old_a, new_a))),
            Formula::Forall { var, lo, hi, body } => Formula::Forall {
                var: var.clone(), lo: lo.subst_slice(old_a, new_a), hi: hi.subst_slice(old_a, new_a),
                body: Box::new(body.subst_slice(old_a, new_a)),
            },
            Formula::Exists { var, lo, hi, body } => Formula::Exists {
                var: var.clone(), lo: lo.subst_slice(old_a, new_a), hi: hi.subst_slice(old_a, new_a),
                body: Box::new(body.subst_slice(old_a, new_a)),
            },
        }
    }
    pub(crate) fn subst_select(&self, arr: &str, store_idx: &Term, store_val: &Term, rp_havoc: &str) -> Formula {
        match self {
            Formula::True | Formula::False => self.clone(),
            Formula::Cmp(op, a, b) => Formula::Cmp(*op, a.subst_select(arr, store_idx, store_val, rp_havoc), b.subst_select(arr, store_idx, store_val, rp_havoc)),
            Formula::Not(x) => Formula::Not(Box::new(x.subst_select(arr, store_idx, store_val, rp_havoc))),
            Formula::And(fs) => Formula::And(fs.iter().map(|x| x.subst_select(arr, store_idx, store_val, rp_havoc)).collect()),
            Formula::Or(fs) => Formula::Or(fs.iter().map(|x| x.subst_select(arr, store_idx, store_val, rp_havoc)).collect()),
            Formula::Implies(a, b) => Formula::Implies(Box::new(a.subst_select(arr, store_idx, store_val, rp_havoc)), Box::new(b.subst_select(arr, store_idx, store_val, rp_havoc))),
            Formula::Forall { var, lo, hi, body } => {
                let (lo2, hi2) = (lo.subst_select(arr, store_idx, store_val, rp_havoc), hi.subst_select(arr, store_idx, store_val, rp_havoc));
                let mut sv = BTreeSet::new(); store_idx.vars(&mut sv); store_val.vars(&mut sv);
                if sv.contains(var) {
                    let mut avoid = BTreeSet::new();
                    body.vars(&mut avoid); lo2.vars(&mut avoid); hi2.vars(&mut avoid);
                    let mut fresh = format!("{var}__a");
                    while sv.contains(&fresh) || avoid.contains(&fresh) { fresh.push('a'); }
                    let renamed = body.subst(var, &Term::Var(fresh.clone()));
                    Formula::Forall { var: fresh, lo: lo2, hi: hi2, body: Box::new(renamed.subst_select(arr, store_idx, store_val, rp_havoc)) }
                } else {
                    Formula::Forall { var: var.clone(), lo: lo2, hi: hi2, body: Box::new(body.subst_select(arr, store_idx, store_val, rp_havoc)) }
                }
            }
            Formula::Exists { var, lo, hi, body } => {
                let (lo2, hi2) = (lo.subst_select(arr, store_idx, store_val, rp_havoc), hi.subst_select(arr, store_idx, store_val, rp_havoc));
                let mut sv = BTreeSet::new(); store_idx.vars(&mut sv); store_val.vars(&mut sv);
                if sv.contains(var) {
                    let mut avoid = BTreeSet::new();
                    body.vars(&mut avoid); lo2.vars(&mut avoid); hi2.vars(&mut avoid);
                    let mut fresh = format!("{var}__a");
                    while sv.contains(&fresh) || avoid.contains(&fresh) { fresh.push('a'); }
                    let renamed = body.subst(var, &Term::Var(fresh.clone()));
                    Formula::Exists { var: fresh, lo: lo2, hi: hi2, body: Box::new(renamed.subst_select(arr, store_idx, store_val, rp_havoc)) }
                } else {
                    Formula::Exists { var: var.clone(), lo: lo2, hi: hi2, body: Box::new(body.subst_select(arr, store_idx, store_val, rp_havoc)) }
                }
            }
        }
    }
    pub(crate) fn subst_push(&self, arr: &str, pushed_val: &Term) -> Formula {
        match self {
            Formula::True | Formula::False => self.clone(),
            Formula::Cmp(op, a, b) => Formula::Cmp(*op, a.subst_push(arr, pushed_val), b.subst_push(arr, pushed_val)),
            Formula::Not(x) => Formula::Not(Box::new(x.subst_push(arr, pushed_val))),
            Formula::And(fs) => Formula::And(fs.iter().map(|x| x.subst_push(arr, pushed_val)).collect()),
            Formula::Or(fs) => Formula::Or(fs.iter().map(|x| x.subst_push(arr, pushed_val)).collect()),
            Formula::Implies(a, b) => Formula::Implies(Box::new(a.subst_push(arr, pushed_val)), Box::new(b.subst_push(arr, pushed_val))),
            Formula::Forall { var, lo, hi, body } => {
                let (lo2, hi2) = (lo.subst_push(arr, pushed_val), hi.subst_push(arr, pushed_val));
                let mut pv = BTreeSet::new(); pushed_val.vars(&mut pv);
                if pv.contains(var) {
                    let mut avoid = BTreeSet::new();
                    body.vars(&mut avoid); lo2.vars(&mut avoid); hi2.vars(&mut avoid);
                    let mut fresh = format!("{var}__a");
                    while pv.contains(&fresh) || avoid.contains(&fresh) { fresh.push('a'); }
                    let renamed = body.subst(var, &Term::Var(fresh.clone()));
                    Formula::Forall { var: fresh, lo: lo2, hi: hi2, body: Box::new(renamed.subst_push(arr, pushed_val)) }
                } else {
                    Formula::Forall { var: var.clone(), lo: lo2, hi: hi2, body: Box::new(body.subst_push(arr, pushed_val)) }
                }
            }
            Formula::Exists { var, lo, hi, body } => {
                let (lo2, hi2) = (lo.subst_push(arr, pushed_val), hi.subst_push(arr, pushed_val));
                let mut pv = BTreeSet::new(); pushed_val.vars(&mut pv);
                if pv.contains(var) {
                    let mut avoid = BTreeSet::new();
                    body.vars(&mut avoid); lo2.vars(&mut avoid); hi2.vars(&mut avoid);
                    let mut fresh = format!("{var}__a");
                    while pv.contains(&fresh) || avoid.contains(&fresh) { fresh.push('a'); }
                    let renamed = body.subst(var, &Term::Var(fresh.clone()));
                    Formula::Exists { var: fresh, lo: lo2, hi: hi2, body: Box::new(renamed.subst_push(arr, pushed_val)) }
                } else {
                    Formula::Exists { var: var.clone(), lo: lo2, hi: hi2, body: Box::new(body.subst_push(arr, pushed_val)) }
                }
            }
        }
    }
    pub(crate) fn subst_len(&self, arr: &str, new_len: &Term) -> Formula {
        match self {
            Formula::True | Formula::False => self.clone(),
            Formula::Cmp(op, a, b) => Formula::Cmp(*op, a.subst_len(arr, new_len), b.subst_len(arr, new_len)),
            Formula::Not(x) => Formula::Not(Box::new(x.subst_len(arr, new_len))),
            Formula::And(fs) => Formula::And(fs.iter().map(|x| x.subst_len(arr, new_len)).collect()),
            Formula::Or(fs) => Formula::Or(fs.iter().map(|x| x.subst_len(arr, new_len)).collect()),
            Formula::Implies(a, b) => Formula::Implies(Box::new(a.subst_len(arr, new_len)), Box::new(b.subst_len(arr, new_len))),
            Formula::Forall { var, lo, hi, body } => {
                let (lo2, hi2) = (lo.subst_len(arr, new_len), hi.subst_len(arr, new_len));
                let mut nv = BTreeSet::new(); new_len.vars(&mut nv);
                if nv.contains(var) {
                    let mut avoid = BTreeSet::new();
                    body.vars(&mut avoid); lo2.vars(&mut avoid); hi2.vars(&mut avoid);
                    let mut fresh = format!("{var}__a");
                    while nv.contains(&fresh) || avoid.contains(&fresh) { fresh.push('a'); }
                    let renamed = body.subst(var, &Term::Var(fresh.clone()));
                    Formula::Forall { var: fresh, lo: lo2, hi: hi2, body: Box::new(renamed.subst_len(arr, new_len)) }
                } else {
                    Formula::Forall { var: var.clone(), lo: lo2, hi: hi2, body: Box::new(body.subst_len(arr, new_len)) }
                }
            }
            Formula::Exists { var, lo, hi, body } => {
                let (lo2, hi2) = (lo.subst_len(arr, new_len), hi.subst_len(arr, new_len));
                let mut nv = BTreeSet::new(); new_len.vars(&mut nv);
                if nv.contains(var) {
                    let mut avoid = BTreeSet::new();
                    body.vars(&mut avoid); lo2.vars(&mut avoid); hi2.vars(&mut avoid);
                    let mut fresh = format!("{var}__a");
                    while nv.contains(&fresh) || avoid.contains(&fresh) { fresh.push('a'); }
                    let renamed = body.subst(var, &Term::Var(fresh.clone()));
                    Formula::Exists { var: fresh, lo: lo2, hi: hi2, body: Box::new(renamed.subst_len(arr, new_len)) }
                } else {
                    Formula::Exists { var: var.clone(), lo: lo2, hi: hi2, body: Box::new(body.subst_len(arr, new_len)) }
                }
            }
        }
    }
    pub(crate) fn has_range_prod_over(&self, target_arr: &str) -> bool {
        fn tw(t: &Term, target_arr: &str) -> bool {
            match t {
                Term::Int(_) | Term::Var(_) | Term::Len(_) => false,
                Term::Select(_, i) => tw(i, target_arr),
                Term::RangeCount(_, n, l, h) => tw(n, target_arr) || tw(l, target_arr) || tw(h, target_arr),
                Term::RangeProd(a, l, h) => a == target_arr || tw(l, target_arr) || tw(h, target_arr),
                Term::Ite(c, tt, et) => c.has_range_prod_over(target_arr) || tw(tt, target_arr) || tw(et, target_arr),
                Term::Bin(_, a, b) => tw(a, target_arr) || tw(b, target_arr),
                Term::Uninterp(_, args) => args.iter().any(|x| tw(x, target_arr)),
            }
        }
        match self {
            Formula::True | Formula::False => false,
            Formula::Cmp(_, a, b) => tw(a, target_arr) || tw(b, target_arr),
            Formula::Not(x) => x.has_range_prod_over(target_arr),
            Formula::And(fs) | Formula::Or(fs) => fs.iter().any(|f| f.has_range_prod_over(target_arr)),
            Formula::Implies(a, b) => a.has_range_prod_over(target_arr) || b.has_range_prod_over(target_arr),
            Formula::Forall { lo, hi, body, .. } | Formula::Exists { lo, hi, body, .. } => {
                tw(lo, target_arr) || tw(hi, target_arr) || body.has_range_prod_over(target_arr)
            }
        }
    }
    pub(crate) fn mentions_specfn_or_range_slice(&self, target_arr: &str) -> bool {
        fn tw(t: &Term, target_arr: &str) -> bool {
            match t {
                Term::Int(_) | Term::Var(_) | Term::Len(_) => false,
                Term::Select(_, i) => tw(i, target_arr),
                Term::RangeCount(a, n, l, h) => a == target_arr || tw(n, target_arr) || tw(l, target_arr) || tw(h, target_arr),
                Term::RangeProd(a, l, h) => a == target_arr || tw(l, target_arr) || tw(h, target_arr),
                Term::Ite(c, tt, et) => c.mentions_specfn_or_range_slice(target_arr) || tw(tt, target_arr) || tw(et, target_arr),
                Term::Bin(_, a, b) => tw(a, target_arr) || tw(b, target_arr),
                Term::Uninterp(n, args) => {
                    if let Some(rest) = n.strip_prefix("__specfn:") {
                        if rest.split(':').skip(1).any(|a| a == target_arr) {
                            return true;
                        }
                    }
                    args.iter().any(|x| tw(x, target_arr))
                }
            }
        }
        match self {
            Formula::True | Formula::False => false,
            Formula::Cmp(_, a, b) => tw(a, target_arr) || tw(b, target_arr),
            Formula::Not(x) => x.mentions_specfn_or_range_slice(target_arr),
            Formula::And(fs) | Formula::Or(fs) => fs.iter().any(|f| f.mentions_specfn_or_range_slice(target_arr)),
            Formula::Implies(a, b) => a.mentions_specfn_or_range_slice(target_arr) || b.mentions_specfn_or_range_slice(target_arr),
            Formula::Forall { lo, hi, body, .. } | Formula::Exists { lo, hi, body, .. } => {
                tw(lo, target_arr) || tw(hi, target_arr) || body.mentions_specfn_or_range_slice(target_arr)
            }
        }
    }
    pub(crate) fn slices(&self, out: &mut BTreeSet<String>) {
        fn tw(t: &Term, out: &mut BTreeSet<String>) {
            match t {
                Term::Int(_) | Term::Var(_) => {}
                Term::Len(a) => { out.insert(a.clone()); }
                Term::Select(a, i) => { out.insert(a.clone()); tw(i, out); }
                Term::RangeCount(a, n, l, h) => { out.insert(a.clone()); tw(n, out); tw(l, out); tw(h, out); }
                Term::RangeProd(a, l, h) => { out.insert(a.clone()); tw(l, out); tw(h, out); }
                Term::Ite(c, tt, et) => { c.slices(out); tw(tt, out); tw(et, out); }
                Term::Bin(_, a, b) => { tw(a, out); tw(b, out); }
                Term::Uninterp(n, args) => {
                    if let Some(a) = n.strip_prefix("__load_u64_le_") { out.insert(a.to_string()); }
                    else if let Some(rest) = n.strip_prefix("__specfn:") {
                        for arr_arg in rest.split(':').skip(1) { out.insert(arr_arg.to_string()); }
                    }
                    args.iter().for_each(|x| tw(x, out));
                }
            }
        }
        match self {
            Formula::True | Formula::False => {}
            Formula::Cmp(_, a, b) => { tw(a, out); tw(b, out); }
            Formula::Not(x) => x.slices(out),
            Formula::And(fs) | Formula::Or(fs) => fs.iter().for_each(|f| f.slices(out)),
            Formula::Implies(a, b) => { a.slices(out); b.slices(out); }
            Formula::Forall { lo, hi, body, .. } | Formula::Exists { lo, hi, body, .. } => { tw(lo, out); tw(hi, out); body.slices(out); }
        }
    }
    pub(crate) fn mentions_specfn_slice(&self, target_arr: &str) -> bool {
        fn tw(t: &Term, target_arr: &str) -> bool {
            match t {
                Term::Int(_) | Term::Var(_) | Term::Len(_) => false,
                Term::Select(_, i) => tw(i, target_arr),
                Term::RangeCount(_, n, l, h) => tw(n, target_arr) || tw(l, target_arr) || tw(h, target_arr),
                Term::RangeProd(_, l, h) => tw(l, target_arr) || tw(h, target_arr),
                Term::Ite(c, tt, et) => c.mentions_specfn_slice(target_arr) || tw(tt, target_arr) || tw(et, target_arr),
                Term::Bin(_, a, b) => tw(a, target_arr) || tw(b, target_arr),
                Term::Uninterp(n, args) => {
                    if let Some(rest) = n.strip_prefix("__specfn:") {
                        if rest.split(':').skip(1).any(|a| a == target_arr) {
                            return true;
                        }
                    }
                    args.iter().any(|x| tw(x, target_arr))
                }
            }
        }
        match self {
            Formula::True | Formula::False => false,
            Formula::Cmp(_, a, b) => tw(a, target_arr) || tw(b, target_arr),
            Formula::Not(x) => x.mentions_specfn_slice(target_arr),
            Formula::And(fs) | Formula::Or(fs) => fs.iter().any(|f| f.mentions_specfn_slice(target_arr)),
            Formula::Implies(a, b) => a.mentions_specfn_slice(target_arr) || b.mentions_specfn_slice(target_arr),
            Formula::Forall { lo, hi, body, .. } | Formula::Exists { lo, hi, body, .. } => tw(lo, target_arr) || tw(hi, target_arr) || body.mentions_specfn_slice(target_arr),
        }
    }
    pub(crate) fn free_vars(&self, out: &mut BTreeSet<String>) {
        match self {
            Formula::True | Formula::False => {}
            Formula::Cmp(_, a, b) => { a.vars(out); b.vars(out); }
            Formula::Not(x) => x.free_vars(out),
            Formula::And(fs) | Formula::Or(fs) => fs.iter().for_each(|f| f.free_vars(out)),
            Formula::Implies(a, b) => { a.free_vars(out); b.free_vars(out); }
            Formula::Forall { var, lo, hi, body } | Formula::Exists { var, lo, hi, body } => {
                lo.vars(out); hi.vars(out);
                let mut inner = BTreeSet::new(); body.free_vars(&mut inner);
                inner.remove(var); out.extend(inner);
            }
        }
    }
    pub(crate) fn vars(&self, out: &mut BTreeSet<String>) {
        match self {
            Formula::True | Formula::False => {}
            Formula::Cmp(_, a, b) => { a.vars(out); b.vars(out); }
            Formula::Not(x) => x.vars(out),
            Formula::And(fs) | Formula::Or(fs) => fs.iter().for_each(|f| f.vars(out)),
            Formula::Implies(a, b) => { a.vars(out); b.vars(out); }
            Formula::Forall { var, lo, hi, body } | Formula::Exists { var, lo, hi, body } => { out.insert(var.clone()); lo.vars(out); hi.vars(out); body.vars(out); }
        }
    }
}

pub(crate) fn simp_f(f: &Formula) -> Formula {
    match f {
        Formula::True | Formula::False => f.clone(),
        Formula::Not(inner) => match simp_f(inner) {
            Formula::True => Formula::False, Formula::False => Formula::True, Formula::Not(x) => *x,
            Formula::And(fs) => Formula::or_f(fs.into_iter().map(|x| simp_f(&Formula::not_f(x))).collect()),
            Formula::Or(fs) => Formula::and_f(fs.into_iter().map(|x| simp_f(&Formula::not_f(x))).collect()),
            Formula::Implies(a, b) => Formula::and_f(vec![simp_f(&a), simp_f(&Formula::not_f(*b))]),
            Formula::Exists { var, lo, hi, body } => simp_f(&Formula::Forall {
                var,
                lo,
                hi,
                body: Box::new(Formula::not_f(*body)),
            }),
            other => Formula::not_f(other),
        },
        Formula::And(fs) => Formula::and_f(fs.iter().map(simp_f).collect()),
        Formula::Or(fs) => Formula::or_f(fs.iter().map(simp_f).collect()),
        Formula::Implies(a, b) => match (simp_f(a), simp_f(b)) {
            (Formula::False, _) | (_, Formula::True) => Formula::True,
            (Formula::True, sb) => sb, (sa, sb) => Formula::Implies(Box::new(sa), Box::new(sb)),
        },
        Formula::Cmp(op, a, b) => {
            let Some(c) = term_to_lin(a).sub(&term_to_lin(b)).is_const().cloned() else { return f.clone(); };
            let ok = match op { CmpOp::Eq => c.is_zero(), CmpOp::Ne => !c.is_zero(), CmpOp::Lt => c.is_neg(), CmpOp::Le => !c.is_pos(), CmpOp::Gt => c.is_pos(), CmpOp::Ge => !c.is_neg() };
            if ok { Formula::True } else { Formula::False }
        }
        Formula::Forall { var, lo, hi, body } => {
            let sb = simp_f(body);
            if sb == Formula::True || term_to_lin(hi).sub(&term_to_lin(lo)).is_const().is_some_and(|c| !c.is_pos()) { return Formula::True; }
            Formula::Forall { var: var.clone(), lo: lo.clone(), hi: hi.clone(), body: Box::new(sb) }
        }
        Formula::Exists { var, lo, hi, body } => {
            let sb = simp_f(body);
            if sb == Formula::False || term_to_lin(hi).sub(&term_to_lin(lo)).is_const().is_some_and(|c| !c.is_pos()) { return Formula::False; }
            Formula::Exists { var: var.clone(), lo: lo.clone(), hi: hi.clone(), body: Box::new(sb) }
        }
    }
}

pub(crate) fn canon_cond(f: &Formula) -> Formula {
    if let Formula::Cmp(op @ (CmpOp::Eq | CmpOp::Ne), a, b) = f {
        let d = term_to_lin(a).sub(&term_to_lin(b));
        if let Some(c) = d.is_const() { return if c.is_zero() == (*op == CmpOp::Eq) { Formula::True } else { Formula::False }; }
        let n = if d.coeffs.values().next().is_some_and(BigInt::is_neg) { d.neg() } else { d };
        return Formula::Cmp(*op, lin_to_term(&n), Term::Int(BigInt::zero()));
    }
    f.clone()
}

fn add_atom_scaled(out: &mut LinExpr, a: Atom, k: BigInt) {
    if k.is_zero() { return; }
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
    if k.is_zero() { return; }
    if k == &BigInt::one() {
        out.constant = out.constant.add(&src.constant);
        for (a, c) in &src.coeffs {
            add_atom_scaled(out, a.clone(), c.clone());
        }
    } else if k == &BigInt::from_i128(-1) {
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
    if scale.is_zero() { return; }
    match t {
        Term::Int(v) => {
            out.constant = out.constant.add(&v.mul(scale));
        }
        Term::Var(n) => add_atom_scaled(out, Atom::Var(n.clone()), scale.clone()),
        Term::Len(a) => add_atom_scaled(out, Atom::Len(a.clone()), scale.clone()),
        Term::Bin(BinOp::Add, a, b) => {
            term_to_lin_into(a, scale, out);
            term_to_lin_into(b, scale, out);
        }
        Term::Bin(BinOp::Sub, a, b) => {
            term_to_lin_into(a, scale, out);
            let neg_s = scale.neg_val();
            term_to_lin_into(b, &neg_s, out);
        }
        Term::Bin(BinOp::Mul, a, b) => {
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
            let (la, lb) = (term_to_lin(a), term_to_lin(b));
            if let Some(ca) = la.is_const() {
                let s = scale.mul(ca);
                add_lin_scaled(out, &lb, &s);
            } else if let Some(cb) = lb.is_const() {
                let s = scale.mul(cb);
                add_lin_scaled(out, &la, &s);
            } else {
                let m = mul_lin(&la, &lb);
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
        Term::Int(v) => LinExpr::from_c(v.clone()),
        Term::Var(n) => LinExpr::atom(Atom::Var(n.clone())),
        Term::Len(a) => LinExpr::atom(Atom::Len(a.clone())),
        Term::Bin(BinOp::Add | BinOp::Sub | BinOp::Mul, _, _) => {
            let mut out = LinExpr::zero();
            term_to_lin_into(t, &BigInt::one(), &mut out);
            out
        }
        other => term_to_lin_atom(other),
    }
}

fn term_to_lin_atom(t: &Term) -> LinExpr {
    match t {
        Term::Int(v) => LinExpr::from_c(v.clone()),
        Term::Var(n) => LinExpr::atom(Atom::Var(n.clone())),
        Term::Len(a) => LinExpr::atom(Atom::Len(a.clone())),
        Term::Bin(op, a, b) => {
            let (la, lb) = (term_to_lin(a), term_to_lin(b));
            match op {
                BinOp::Add => la.add(&lb), BinOp::Sub => la.sub(&lb),
                BinOp::Mul => if let Some(ca) = la.is_const() { lb.scale(ca) } else if let Some(cb) = lb.is_const() { la.scale(cb) } else { mul_lin(&la, &lb) },
                BinOp::Div => if let Some(k) = lb.is_const().filter(|k| k.is_pos()) {
                    if let Some(ca) = la.is_const().filter(|c| !c.is_neg()) { LinExpr::from_c(ca.div_rem_pos(k).0) }
                    else { LinExpr::atom(Atom::DivConst { num: la, denom: k.clone() }) }
                } else { LinExpr::atom(Atom::DivVar { num: la, denom: lb }) },
                BinOp::Mod => if let Some(k) = lb.is_const().filter(|k| k.is_pos()) {
                    if let Some(ca) = la.is_const().filter(|c| !c.is_neg()) { LinExpr::from_c(ca.div_rem_pos(k).1) }
                    else { LinExpr::atom(Atom::ModConst { num: la, denom: k.clone() }) }
                } else { LinExpr::atom(Atom::ModVar { num: la, denom: lb }) },
                BinOp::BitAnd => {
                    if la.is_const().is_some_and(BigInt::is_zero) || lb.is_const().is_some_and(BigInt::is_zero) {
                        LinExpr::zero()
                    } else if la == lb {
                        la
                    } else if let (Some(ca), Some(cb)) = (la.is_const(), lb.is_const()) {
                        if !ca.is_neg() && !cb.is_neg() { LinExpr::from_c(ca.bitand_nn(cb)) }
                        else if la <= lb { LinExpr::atom(Atom::BitAnd { lhs: la, rhs: lb }) }
                        else { LinExpr::atom(Atom::BitAnd { lhs: lb, rhs: la }) }
                    } else if la <= lb {
                        LinExpr::atom(Atom::BitAnd { lhs: la, rhs: lb })
                    } else {
                        LinExpr::atom(Atom::BitAnd { lhs: lb, rhs: la })
                    }
                }
                BinOp::BitOr => {
                    if la.is_const().is_some_and(BigInt::is_zero) {
                        lb
                    } else if lb.is_const().is_some_and(BigInt::is_zero) || la == lb {
                        la
                    } else if let (Some(ca), Some(cb)) = (la.is_const(), lb.is_const()) {
                        if !ca.is_neg() && !cb.is_neg() { LinExpr::from_c(ca.bitor_nn(cb)) }
                        else if la <= lb { LinExpr::atom(Atom::BitOr { lhs: la, rhs: lb }) }
                        else { LinExpr::atom(Atom::BitOr { lhs: lb, rhs: la }) }
                    } else if la <= lb {
                        LinExpr::atom(Atom::BitOr { lhs: la, rhs: lb })
                    } else {
                        LinExpr::atom(Atom::BitOr { lhs: lb, rhs: la })
                    }
                }
                BinOp::BitXor => {
                    if la.is_const().is_some_and(BigInt::is_zero) {
                        lb
                    } else if lb.is_const().is_some_and(BigInt::is_zero) {
                        la
                    } else if la == lb {
                        LinExpr::zero()
                    } else if let (Some(ca), Some(cb)) = (la.is_const(), lb.is_const()) {
                        if !ca.is_neg() && !cb.is_neg() { LinExpr::from_c(ca.bitxor_nn(cb)) }
                        else if la <= lb { LinExpr::atom(Atom::BitXor { lhs: la, rhs: lb }) }
                        else { LinExpr::atom(Atom::BitXor { lhs: lb, rhs: la }) }
                    } else if la <= lb {
                        LinExpr::atom(Atom::BitXor { lhs: la, rhs: lb })
                    } else {
                        LinExpr::atom(Atom::BitXor { lhs: lb, rhs: la })
                    }
                }
                BinOp::Shl => {
                    if la.is_const().is_some_and(BigInt::is_zero) {
                        LinExpr::zero()
                    } else if lb.is_const().is_some_and(BigInt::is_zero) {
                        la
                    } else if let (Some(ca), Some(ks)) = (la.is_const(), lb.is_const().and_then(BigInt::to_i128)) {
                        if !ca.is_neg() && (0..=63).contains(&ks) && ca.to_i128().is_some_and(|v| (v as u128).checked_mul(1u128 << (ks as u32)).and_then(|p| i128::try_from(p).ok()).is_some()) {
                            LinExpr::from_c(ca.shl_nn(ks as u32))
                        } else {
                            LinExpr::atom(Atom::Shl { lhs: la, shift: lb })
                        }
                    } else {
                        LinExpr::atom(Atom::Shl { lhs: la, shift: lb })
                    }
                }
                BinOp::Shr => {
                    if la.is_const().is_some_and(BigInt::is_zero) {
                        LinExpr::zero()
                    } else if lb.is_const().is_some_and(BigInt::is_zero) {
                        la
                    } else if let (Some(ca), Some(ks)) = (la.is_const(), lb.is_const().and_then(BigInt::to_i128)) {
                        if !ca.is_neg() && (0..=63).contains(&ks) {
                            LinExpr::from_c(ca.shr_nn(ks as u32))
                        } else {
                            LinExpr::atom(Atom::Shr { lhs: la, shift: lb })
                        }
                    } else {
                        LinExpr::atom(Atom::Shr { lhs: la, shift: lb })
                    }
                }
            }
        }
        Term::Select(a, i) => LinExpr::atom(Atom::Select { arr: a.clone(), idx: term_to_lin(i) }),
        Term::RangeCount(a, n, l, h) => {
            let (ll, hl) = (term_to_lin(l), term_to_lin(h));
            if ll == hl || matches!((ll.is_const(), hl.is_const()), (Some(lv), Some(hv)) if lv >= hv) { return LinExpr::zero(); }
            LinExpr::atom(Atom::RangeCount { arr: a.clone(), needle: term_to_lin(n), lo: ll, hi: hl })
        }
        Term::RangeProd(a, l, h) => {
            let (ll, hl) = (term_to_lin(l), term_to_lin(h));
            if ll == hl || matches!((ll.is_const(), hl.is_const()), (Some(lv), Some(hv)) if lv >= hv) { return LinExpr::i(1); }
            LinExpr::atom(Atom::RangeProd { arr: a.clone(), lo: ll, hi: hl })
        }
        Term::Ite(c, tt, et) => match simp_f(c) {
            Formula::True => term_to_lin(tt), Formula::False => term_to_lin(et),
            o => { let (lt, le) = (term_to_lin(tt), term_to_lin(et)); if lt == le { lt } else { LinExpr::atom(Atom::Ite { cond: canon_cond(&o), then_l: lt, else_l: le }) } }
        },
        Term::Uninterp(n, args) => LinExpr::atom(Atom::Uninterp { name: n.clone(), args: args.iter().map(term_to_lin).collect() }),
    }
}

pub(crate) fn lin_to_term(e: &LinExpr) -> Term {
    let mut acc = (!e.constant.is_zero() || e.coeffs.is_empty()).then(|| Term::Int(e.constant.clone()));
    for (atom, c) in &e.coeffs {
        let at = atom_to_term(atom);
        let sc = if *c == BigInt::one() { at } else { Term::Bin(BinOp::Mul, Box::new(Term::Int(c.clone())), Box::new(at)) };
        acc = Some(acc.map_or(sc.clone(), |p| Term::Bin(BinOp::Add, Box::new(p), Box::new(sc))));
    }
    acc.unwrap_or(Term::Int(BigInt::zero()))
}

pub(crate) fn atom_to_term(a: &Atom) -> Term {
    let l = |x: &LinExpr| Box::new(lin_to_term(x));
    match a {
        Atom::Var(s) => Term::Var(s.clone()), Atom::Len(s) => Term::Len(s.clone()),
        Atom::Select { arr, idx } => Term::Select(arr.clone(), l(idx)),
        Atom::RangeCount { arr, needle, lo, hi } => Term::RangeCount(arr.clone(), l(needle), l(lo), l(hi)),
        Atom::RangeProd { arr, lo, hi } => Term::RangeProd(arr.clone(), l(lo), l(hi)),
        Atom::Ite { cond, then_l, else_l } => Term::Ite(Box::new(cond.clone()), l(then_l), l(else_l)),
        Atom::DivConst { num, denom } => Term::Bin(BinOp::Div, l(num), Box::new(Term::Int(denom.clone()))),
        Atom::ModConst { num, denom } => Term::Bin(BinOp::Mod, l(num), Box::new(Term::Int(denom.clone()))),
        Atom::MulVar { lhs, rhs } => Term::Bin(BinOp::Mul, l(lhs), l(rhs)),
        Atom::DivVar { num, denom } => Term::Bin(BinOp::Div, l(num), l(denom)),
        Atom::ModVar { num, denom } => Term::Bin(BinOp::Mod, l(num), l(denom)),
        Atom::BitAnd { lhs, rhs } => Term::Bin(BinOp::BitAnd, l(lhs), l(rhs)),
        Atom::BitOr { lhs, rhs } => Term::Bin(BinOp::BitOr, l(lhs), l(rhs)),
        Atom::BitXor { lhs, rhs } => Term::Bin(BinOp::BitXor, l(lhs), l(rhs)),
        Atom::Shl { lhs, shift } => Term::Bin(BinOp::Shl, l(lhs), l(shift)),
        Atom::Shr { lhs, shift } => Term::Bin(BinOp::Shr, l(lhs), l(shift)),
        Atom::Uninterp { name, args } => Term::Uninterp(name.clone(), args.iter().map(lin_to_term).collect()),
    }
}

// ─── JSON Deserialization for Terms & Formulas ───────────────────────────────────────

pub(crate) fn jt(j: &Json<'_>, k: &str) -> Result<Term, String> { parse_term(j.get(k)?) }
pub(crate) fn jl(j: &Json<'_>, k: &str) -> Result<LinExpr, String> { Ok(term_to_lin(&jt(j, k)?)) }

pub(crate) fn parse_term(j: &Json<'_>) -> Result<Term, String> {
    let b = |k: &str| Ok::<_, String>(Box::new(jt(j, k)?));
    match j.get("k")?.s()? {
        "int" => Ok(Term::Int(j.get("v")?.big()?)), "var" => Ok(Term::Var(j.get("n")?.s()?.into())),
        "len" => Ok(Term::Len(j.get("a")?.s()?.into())), "sel" => Ok(Term::Select(j.get("a")?.s()?.into(), b("i")?)),
        "rc" => Ok(Term::RangeCount(j.get("a")?.s()?.into(), b("n")?, b("lo")?, b("hi")?)),
        "rp" => Ok(Term::RangeProd(j.get("a")?.s()?.into(), b("lo")?, b("hi")?)),
        "ite" => Ok(Term::Ite(Box::new(parse_formula(j.get("c")?)?), b("t")?, b("e")?)),
        "add" => Ok(Term::Bin(BinOp::Add, b("a")?, b("b")?)), "sub" => Ok(Term::Bin(BinOp::Sub, b("a")?, b("b")?)),
        "mul" => Ok(Term::Bin(BinOp::Mul, b("a")?, b("b")?)), "div" => Ok(Term::Bin(BinOp::Div, b("a")?, b("b")?)),
        "rem" => Ok(Term::Bin(BinOp::Mod, b("a")?, b("b")?)),
        "band" => Ok(Term::Bin(BinOp::BitAnd, b("a")?, b("b")?)),
        "bor" => Ok(Term::Bin(BinOp::BitOr, b("a")?, b("b")?)),
        "bxor" => Ok(Term::Bin(BinOp::BitXor, b("a")?, b("b")?)),
        "shl" => Ok(Term::Bin(BinOp::Shl, b("a")?, b("b")?)),
        "shr" => Ok(Term::Bin(BinOp::Shr, b("a")?, b("b")?)),
        "uf" => Ok(Term::Uninterp(j.get("n")?.s()?.into(), j.get("args")?.a()?.iter().map(parse_term).collect::<Result<_, _>>()?)),
        o => Err(format!("unknown term `{o}`")),
    }
}

pub(crate) fn parse_formula(j: &Json<'_>) -> Result<Formula, String> {
    match j.get("k")?.s()? {
        "T" => Ok(Formula::True), "F" => Ok(Formula::False),
        "eq" => Ok(Formula::Cmp(CmpOp::Eq, jt(j, "a")?, jt(j, "b")?)), "ne" => Ok(Formula::Cmp(CmpOp::Ne, jt(j, "a")?, jt(j, "b")?)),
        "lt" => Ok(Formula::Cmp(CmpOp::Lt, jt(j, "a")?, jt(j, "b")?)), "le" => Ok(Formula::Cmp(CmpOp::Le, jt(j, "a")?, jt(j, "b")?)),
        "gt" => Ok(Formula::Cmp(CmpOp::Gt, jt(j, "a")?, jt(j, "b")?)), "ge" => Ok(Formula::Cmp(CmpOp::Ge, jt(j, "a")?, jt(j, "b")?)),
        "not" => Ok(Formula::Not(Box::new(parse_formula(j.get("x")?)?))),
        "and" => Ok(Formula::And(j.get("fs")?.a()?.iter().map(parse_formula).collect::<Result<_, _>>()?)),
        "or" => Ok(Formula::Or(j.get("fs")?.a()?.iter().map(parse_formula).collect::<Result<_, _>>()?)),
        "imp" => Ok(Formula::Implies(Box::new(parse_formula(j.get("a")?)?), Box::new(parse_formula(j.get("b")?)?))),
        "forall" => Ok(Formula::Forall { var: j.get("v")?.s()?.into(), lo: jt(j, "lo")?, hi: jt(j, "hi")?, body: Box::new(parse_formula(j.get("body")?)?) }),
        "exists" => Ok(Formula::Exists { var: j.get("v")?.s()?.into(), lo: jt(j, "lo")?, hi: jt(j, "hi")?, body: Box::new(parse_formula(j.get("body")?)?) }),
        o => Err(format!("unknown formula `{o}`")),
    }
}

impl fmt::Display for Term {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Term::Int(v) => f.write_str(&v.to_decimal()),
            Term::Var(n) => f.write_str(n),
            Term::Len(a) => write!(f, "{a}.len"),
            Term::Select(a, i) => write!(f, "{a}[{i}]"),
            Term::RangeCount(a, n, l, h) => write!(f, "count({a}, {n}, {l}..{h})"),
            Term::RangeProd(a, l, h) => write!(f, "prod({a}, {l}..{h})"),
            Term::Ite(c, t, e) => write!(f, "ite({c}, {t}, {e})"),
            Term::Bin(op, a, b) => {
                let s = match op {
                    BinOp::Add => "+", BinOp::Sub => "-", BinOp::Mul => "*", BinOp::Div => "/", BinOp::Mod => "%",
                    BinOp::BitAnd => "&", BinOp::BitOr => "|", BinOp::BitXor => "^", BinOp::Shl => "<<", BinOp::Shr => ">>",
                };
                write!(f, "({a} {s} {b})")
            }
            Term::Uninterp(n, args) => {
                write!(f, "{n}(")?;
                for (i, a) in args.iter().enumerate() { if i > 0 { write!(f, ", ")?; } write!(f, "{a}")?; }
                write!(f, ")")
            }
        }
    }
}

impl fmt::Display for Formula {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Formula::True => f.write_str("true"),
            Formula::False => f.write_str("false"),
            Formula::Cmp(op, a, b) => {
                let s = match op { CmpOp::Eq => "==", CmpOp::Ne => "!=", CmpOp::Lt => "<", CmpOp::Le => "<=", CmpOp::Gt => ">", CmpOp::Ge => ">=" };
                write!(f, "({a} {s} {b})")
            }
            Formula::Not(x) => write!(f, "!{x}"),
            Formula::And(fs) => { for (i, x) in fs.iter().enumerate() { if i > 0 { write!(f, " && ")?; } write!(f, "{x}")?; } Ok(()) }
            Formula::Or(fs) => { write!(f, "(")?; for (i, x) in fs.iter().enumerate() { if i > 0 { write!(f, " || ")?; } write!(f, "{x}")?; } write!(f, ")") }
            Formula::Implies(a, b) => write!(f, "({a} => {b})"),
            Formula::Forall { var, lo, hi, body } => write!(f, "(forall {var} in {lo}..{hi}: {body})"),
            Formula::Exists { var, lo, hi, body } => write!(f, "(exists {var} in {lo}..{hi}: {body})"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn term_and_formula_canonical_ord_matches_prover() {
        let z = Term::Int(BigInt::zero());
        let v = Term::Var("x".into());
        let bin_terms: Vec<Term> = [
            BinOp::Add, BinOp::Sub, BinOp::Mul, BinOp::Div, BinOp::Mod,
            BinOp::BitAnd, BinOp::BitOr, BinOp::BitXor, BinOp::Shl, BinOp::Shr,
        ]
        .into_iter()
        .map(|op| Term::Bin(op, Box::new(z.clone()), Box::new(z.clone())))
        .collect();
        let sel = Term::Select("xs".into(), Box::new(z.clone()));
        let len = Term::Len("xs".into());
        let ite = Term::Ite(Box::new(Formula::True), Box::new(z.clone()), Box::new(z.clone()));
        let rc = Term::RangeCount("xs".into(), Box::new(z.clone()), Box::new(z.clone()), Box::new(z.clone()));
        let rp = Term::RangeProd("xs".into(), Box::new(z.clone()), Box::new(z.clone()));
        let uf = Term::Uninterp("__specfn:f".into(), vec![z.clone()]);

        let mut ordered = vec![z.clone(), v];
        ordered.extend(bin_terms);
        ordered.extend([sel, len, ite, rc, rp, uf]);
        for w in ordered.windows(2) {
            assert!(w[0] < w[1], "expected {:?} < {:?}", w[0], w[1]);
        }

        let cmp_fs: Vec<Formula> = [
            CmpOp::Eq, CmpOp::Ne, CmpOp::Lt, CmpOp::Le, CmpOp::Gt, CmpOp::Ge,
        ]
        .into_iter()
        .map(|op| Formula::Cmp(op, z.clone(), z.clone()))
        .collect();
        let mut ordered_f = vec![Formula::True, Formula::False];
        ordered_f.extend(cmp_fs);
        ordered_f.extend([
            Formula::Not(Box::new(Formula::True)),
            Formula::And(vec![]),
            Formula::Or(vec![]),
            Formula::Implies(Box::new(Formula::True), Box::new(Formula::True)),
            Formula::Forall { var: "i".into(), lo: z.clone(), hi: z.clone(), body: Box::new(Formula::True) },
            Formula::Exists { var: "i".into(), lo: z.clone(), hi: z, body: Box::new(Formula::True) },
        ]);
        for w in ordered_f.windows(2) {
            assert!(w[0] < w[1], "expected {:?} < {:?}", w[0], w[1]);
        }
    }
}
