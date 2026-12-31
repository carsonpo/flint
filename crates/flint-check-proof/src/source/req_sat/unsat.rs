use super::{
    MAX_FM_CONSTRAINTS, big_gcd, big_lcm, collect_atoms_in_lin,
};
use crate::{Atom, BigInt, CmpOp, Formula, LinExpr, Term, lin_to_term, simp_f, term_to_lin};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::hash::{BuildHasher, Hasher};

#[derive(Default, Clone, Copy)]
struct FastHash(u64);
impl Hasher for FastHash {
    #[inline]
    fn finish(&self) -> u64 { self.0 }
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
struct FastBuild;
impl BuildHasher for FastBuild {
    type Hasher = FastHash;
    #[inline]
    fn build_hasher(&self) -> FastHash { FastHash(0) }
}

type FastMap<K, V> = HashMap<K, V, FastBuild>;
type FastSet<K> = HashSet<K, FastBuild>;

const MAX_REFUTE_BRANCHES: usize = 64;
const MAX_REFUTE_INSTS: usize = 16;

// ─── Part 1: Independent Dense-u32 Exact BigInt UNSAT Refuter ────────────────────────

#[derive(Clone, PartialEq, Eq, Hash)]
struct DenseBigRow {
    terms: Vec<(u32, BigInt)>,
    constant: BigInt,
}

impl DenseBigRow {
    fn from_lin<'a>(e: &'a LinExpr, intern: &mut FastMap<&'a Atom, u32>, nvars: &mut u32) -> Self {
        let mut terms = Vec::with_capacity(e.coeffs.len());
        for (a, c) in &e.coeffs {
            let id = *intern.entry(a).or_insert_with(|| {
                let id = *nvars;
                *nvars += 1;
                id
            });
            terms.push((id, c.clone()));
        }
        terms.sort_unstable_by_key(|&(id, _)| id);
        Self { terms, constant: e.constant.clone() }
    }

    #[inline]
    fn get(&self, var: u32) -> Option<&BigInt> {
        if self.terms.len() <= 12 {
            for (id, c) in &self.terms {
                if *id == var { return Some(c); }
                if *id > var { return None; }
            }
            None
        } else {
            self.terms.binary_search_by_key(&var, |&(id, _)| id).ok().map(|i| &self.terms[i].1)
        }
    }

    fn neg(&self) -> Self {
        Self {
            terms: self.terms.iter().map(|(id, c)| (*id, c.neg_val())).collect(),
            constant: self.constant.neg_val(),
        }
    }

    fn add_scaled(a: &Self, ka: &BigInt, b: &Self, kb: &BigInt) -> Self {
        let ka_one = ka == &BigInt::one();
        let kb_one = kb == &BigInt::one();
        let mut terms = Vec::with_capacity(a.terms.len() + b.terms.len());
        let (mut i, mut j) = (0usize, 0usize);
        while i < a.terms.len() && j < b.terms.len() {
            let (ia, ref ca) = a.terms[i];
            let (ib, ref cb) = b.terms[j];
            if ia < ib {
                let v = if ka_one { ca.clone() } else { ca.mul(ka) };
                if !v.is_zero() { terms.push((ia, v)); }
                i += 1;
            } else if ib < ia {
                let v = if kb_one { cb.clone() } else { cb.mul(kb) };
                if !v.is_zero() { terms.push((ib, v)); }
                j += 1;
            } else {
                let va = if ka_one { ca.clone() } else { ca.mul(ka) };
                let vb = if kb_one { cb.clone() } else { cb.mul(kb) };
                let sum = va.add(&vb);
                if !sum.is_zero() { terms.push((ia, sum)); }
                i += 1;
                j += 1;
            }
        }
        while i < a.terms.len() {
            let (ia, ref ca) = a.terms[i];
            let v = if ka_one { ca.clone() } else { ca.mul(ka) };
            if !v.is_zero() { terms.push((ia, v)); }
            i += 1;
        }
        while j < b.terms.len() {
            let (ib, ref cb) = b.terms[j];
            let v = if kb_one { cb.clone() } else { cb.mul(kb) };
            if !v.is_zero() { terms.push((ib, v)); }
            j += 1;
        }
        let ca = if ka_one { a.constant.clone() } else { a.constant.mul(ka) };
        let cb = if kb_one { b.constant.clone() } else { b.constant.mul(kb) };
        Self { terms, constant: ca.add(&cb) }
    }

    fn subst_var(&self, var: u32, repl: &Self) -> Option<Self> {
        let pos = self.terms.binary_search_by_key(&var, |&(id, _)| id).ok()?;
        let cv = &self.terms[pos].1;
        let cv_one = cv == &BigInt::one();
        let cv_neg = cv == &BigInt::from_i128(-1);
        let mut terms = Vec::with_capacity(self.terms.len() + repl.terms.len());
        let (mut i, mut j) = (0usize, 0usize);
        while i < self.terms.len() && j < repl.terms.len() {
            if i == pos { i += 1; continue; }
            let (ia, ref ca) = self.terms[i];
            let (ib, ref cb) = repl.terms[j];
            if ia < ib {
                terms.push((ia, ca.clone()));
                i += 1;
            } else if ib < ia {
                let v = if cv_one { cb.clone() } else if cv_neg { cb.neg_val() } else { cb.mul(cv) };
                if !v.is_zero() { terms.push((ib, v)); }
                j += 1;
            } else {
                let vb = if cv_one { cb.clone() } else if cv_neg { cb.neg_val() } else { cb.mul(cv) };
                let sum = ca.add(&vb);
                if !sum.is_zero() { terms.push((ia, sum)); }
                i += 1;
                j += 1;
            }
        }
        while i < self.terms.len() {
            if i != pos { terms.push(self.terms[i].clone()); }
            i += 1;
        }
        while j < repl.terms.len() {
            let (ib, ref cb) = repl.terms[j];
            let v = if cv_one { cb.clone() } else if cv_neg { cb.neg_val() } else { cb.mul(cv) };
            if !v.is_zero() { terms.push((ib, v)); }
            j += 1;
        }
        let dc = if cv_one { repl.constant.clone() } else if cv_neg { repl.constant.neg_val() } else { repl.constant.mul(cv) };
        Some(Self { terms, constant: self.constant.add(&dc) })
    }

    fn normalize_le_owned(mut self) -> Result<Option<Self>, ()> {
        if self.terms.is_empty() {
            return if self.constant.is_pos() { Err(()) } else { Ok(None) };
        }
        let one = BigInt::one();
        let mut g = BigInt::zero();
        for (_, c) in &self.terms {
            g = big_gcd(&g, c);
            if g == one { return Ok(Some(self)); }
        }
        if g <= one { return Ok(Some(self)); }
        for (_, c) in &mut self.terms {
            *c = c.div_rem_pos(&g).0;
        }
        self.constant = self.constant.div_ceil_pos(&g);
        Ok(Some(self))
    }
}

fn lia_unsat_dense_big(mut eqs: Vec<DenseBigRow>, mut les: Vec<DenseBigRow>, nvars: usize) -> bool {
    let one = BigInt::one();
    let neg_one = BigInt::from_i128(-1);

    // Phase 1: Gaussian unit substitution + GCD divisibility test on equalities.
    loop {
        let mut chosen: Option<(usize, u32, DenseBigRow)> = None;
        for (idx, eq) in eqs.iter_mut().enumerate() {
            if eq.terms.is_empty() {
                if !eq.constant.is_zero() { return true; }
                continue;
            }
            let mut g = BigInt::zero();
            for (_, c) in &eq.terms {
                g = big_gcd(&g, c);
                if g == one { break; }
            }
            if g > one {
                let (q, rem) = eq.constant.div_rem_pos(&g);
                if !rem.is_zero() { return true; }
                for (_, c) in &mut eq.terms {
                    *c = c.div_rem_pos(&g).0;
                }
                eq.constant = q;
            }
            if let Some(pos) = eq.terms.iter().position(|(_, c)| *c == one || *c == neg_one) {
                let (var, ref c) = eq.terms[pos];
                let is_pos = *c == one;
                let mut rest_terms = Vec::with_capacity(eq.terms.len().saturating_sub(1));
                for (j, (id, coeff)) in eq.terms.iter().enumerate() {
                    if j != pos {
                        rest_terms.push((*id, if is_pos { coeff.neg_val() } else { coeff.clone() }));
                    }
                }
                let repl = DenseBigRow {
                    terms: rest_terms,
                    constant: if is_pos { eq.constant.neg_val() } else { eq.constant.clone() },
                };
                chosen = Some((idx, var, repl));
                break;
            }
        }
        let Some((idx, var, repl)) = chosen else { break; };
        eqs.swap_remove(idx);
        for e in &mut eqs {
            if let Some(next) = e.subst_var(var, &repl) { *e = next; }
        }
        for l in &mut les {
            if let Some(next) = l.subst_var(var, &repl) { *l = next; }
        }
    }

    // Small-domain split on variables in non-unit equalities (`hi - lo <= 4`).
    if !eqs.is_empty() {
        let mut lo_vec: Vec<Option<BigInt>> = vec![None; nvars];
        let mut hi_vec: Vec<Option<BigInt>> = vec![None; nvars];
        for l in &les {
            if l.terms.len() == 1 {
                let (a, ref c) = l.terms[0];
                let ai = a as usize;
                if c.is_pos() {
                    let ub = l.constant.neg_val().div_rem_pos(c).0;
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
        let four = BigInt::from_i128(4);
        let mut split_var: Option<(u32, BigInt, BigInt)> = None;
        'find_s: for eq in &eqs {
            for &(a, _) in &eq.terms {
                let ai = a as usize;
                if let (Some(lo), Some(hi)) = (&lo_vec[ai], &hi_vec[ai]) {
                    if lo > hi { return true; }
                    if hi.sub(lo) <= four {
                        split_var = Some((a, lo.clone(), hi.clone()));
                        break 'find_s;
                    }
                }
            }
        }
        if let Some((var, lo, hi)) = split_var {
            let mut cur = lo;
            let mut all_unsat = true;
            while cur <= hi {
                let mut sub_eqs = eqs.clone();
                sub_eqs.push(DenseBigRow { terms: vec![(var, BigInt::one())], constant: cur.neg_val() });
                if !lia_unsat_dense_big(sub_eqs, les.clone(), nvars) {
                    all_unsat = false;
                    break;
                }
                cur = cur.add(&one);
            }
            if all_unsat { return true; }
        }
    }

    for eq in eqs {
        if eq.terms.is_empty() {
            if !eq.constant.is_zero() { return true; }
            continue;
        }
        let neg_eq = eq.neg();
        les.push(eq);
        les.push(neg_eq);
    }

    // Phase 2: GCD cuts on inequalities.
    let mut norm_les: Vec<DenseBigRow> = Vec::with_capacity(les.len());
    let mut seen: FastSet<DenseBigRow> = FastSet::with_capacity_and_hasher(les.len(), FastBuild);
    for l in les {
        match l.normalize_le_owned() {
            Err(()) => return true,
            Ok(Some(n)) => if seen.insert(n.clone()) { norm_les.push(n); },
            Ok(None) => {}
        }
    }

    // Phase 3: Exact BigInt Fourier-Motzkin elimination over dense `u32` IDs.
    let mut counts: Vec<(usize, usize)> = vec![(0, 0); nvars];
    loop {
        if norm_les.is_empty() { return false; }
        counts.fill((0, 0));
        for l in &norm_les {
            for &(a, ref c) in &l.terms {
                let e = &mut counts[a as usize];
                if c.is_pos() { e.0 += 1; } else if c.is_neg() { e.1 += 1; }
            }
        }
        let mut has_pure = false;
        let mut best_var: Option<(u32, usize)> = None;
        for (vi, &(p, n)) in counts.iter().enumerate() {
            if p == 0 && n == 0 { continue; }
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
            norm_les.retain(|l| !l.terms.iter().any(|&(a, _)| { let (p, n) = counts[a as usize]; (p == 0) ^ (n == 0) }));
            continue;
        }
        let Some((best_var, _)) = best_var else { return false; };

        let mut pos = Vec::new();
        let mut neg = Vec::new();
        let mut rest: Vec<DenseBigRow> = Vec::with_capacity(norm_les.len());
        let mut rest_seen: FastSet<DenseBigRow> = FastSet::with_capacity_and_hasher(norm_les.len(), FastBuild);
        for l in norm_les {
            match l.get(best_var).cloned() {
                Some(c) if c.is_pos() => pos.push((c, l)),
                Some(c) if c.is_neg() => neg.push((c.neg_val(), l)),
                _ => if rest_seen.insert(l.clone()) { rest.push(l); },
            }
        }
        for (cp, lp) in &pos {
            for (cn, ln) in &neg {
                let m = big_lcm(cp, cn);
                if m.is_zero() { continue; }
                let sp = m.div_rem_pos(cp).0;
                let sn = m.div_rem_pos(cn).0;
                let combined = DenseBigRow::add_scaled(lp, &sp, ln, &sn);
                match combined.normalize_le_owned() {
                    Err(()) => return true,
                    Ok(Some(n)) => {
                        if rest_seen.insert(n.clone()) {
                            rest.push(n);
                            if rest.len() > MAX_FM_CONSTRAINTS { return false; }
                        }
                    }
                    Ok(None) => {}
                }
            }
        }
        norm_les = rest;
    }
}

fn lia_unsat_big_refs(eqs_in: &[&LinExpr], les_in: &[&LinExpr]) -> bool {
    let mut intern: FastMap<&Atom, u32> = FastMap::with_hasher(FastBuild);
    let mut nvars = 0u32;
    let mut eqs = Vec::with_capacity(eqs_in.len());
    for &e in eqs_in {
        if e.coeffs.is_empty() {
            if !e.constant.is_zero() { return true; }
            continue;
        }
        eqs.push(DenseBigRow::from_lin(e, &mut intern, &mut nvars));
    }
    let mut les = Vec::with_capacity(les_in.len());
    for &l in les_in {
        if l.coeffs.is_empty() {
            if l.constant.is_pos() { return true; }
            continue;
        }
        les.push(DenseBigRow::from_lin(l, &mut intern, &mut nvars));
    }
    lia_unsat_dense_big(eqs, les, nvars as usize)
}

fn lia_unsat_big(eqs_in: &[LinExpr], les_in: &[LinExpr]) -> bool {
    let mut intern: FastMap<&Atom, u32> = FastMap::with_hasher(FastBuild);
    let mut nvars = 0u32;
    let mut eqs = Vec::with_capacity(eqs_in.len());
    for e in eqs_in {
        if e.coeffs.is_empty() {
            if !e.constant.is_zero() { return true; }
            continue;
        }
        eqs.push(DenseBigRow::from_lin(e, &mut intern, &mut nvars));
    }
    let mut les = Vec::with_capacity(les_in.len());
    for l in les_in {
        if l.coeffs.is_empty() {
            if l.constant.is_pos() { return true; }
            continue;
        }
        les.push(DenseBigRow::from_lin(l, &mut intern, &mut nvars));
    }
    lia_unsat_dense_big(eqs, les, nvars as usize)
}

/// Zero-clone connected-component slice for query `extra_le <= 0`.
fn lia_unsat_query_big(eqs: &[LinExpr], les: &[LinExpr], extra_le: LinExpr) -> bool {
    if extra_le.coeffs.is_empty() {
        return extra_le.constant.is_pos();
    }
    let mut relevant: FastSet<&Atom> = FastSet::with_hasher(FastBuild);
    relevant.extend(extra_le.coeffs.keys());
    let mut used_eq = vec![false; eqs.len()];
    let mut used_le = vec![false; les.len()];
    let mut comp_eqs: Vec<&LinExpr> = Vec::new();
    let mut comp_les: Vec<&LinExpr> = Vec::new();
    loop {
        let mut grew = false;
        for (i, e) in eqs.iter().enumerate() {
            if !used_eq[i] && e.coeffs.keys().any(|a| relevant.contains(a)) {
                used_eq[i] = true;
                for a in e.coeffs.keys() {
                    if relevant.insert(a) { grew = true; }
                }
                comp_eqs.push(e);
            }
        }
        for (i, l) in les.iter().enumerate() {
            if !used_le[i] && l.coeffs.keys().any(|a| relevant.contains(a)) {
                used_le[i] = true;
                for a in l.coeffs.keys() {
                    if relevant.insert(a) { grew = true; }
                }
                comp_les.push(l);
            }
        }
        if !grew { break; }
    }
    comp_les.push(&extra_le);
    lia_unsat_big_refs(&comp_eqs, &comp_les)
}

fn proves_le_big(eqs: &[LinExpr], les: &[LinExpr], a: &LinExpr, b: &LinExpr) -> bool {
    lia_unsat_query_big(eqs, les, b.sub(a).add(&LinExpr::i(1)))
}

fn proves_lt_big(eqs: &[LinExpr], les: &[LinExpr], a: &LinExpr, b: &LinExpr) -> bool {
    lia_unsat_query_big(eqs, les, b.sub(a))
}

fn proves_eq_big(eqs: &[LinExpr], les: &[LinExpr], a: &LinExpr, b: &LinExpr) -> bool {
    proves_le_big(eqs, les, a, b) && proves_le_big(eqs, les, b, a)
}

fn collect_formula_selects_big(f: &Formula, out: &mut BTreeSet<(String, LinExpr)>, cap: usize) {
    fn wt(t: &Term, out: &mut BTreeSet<(String, LinExpr)>, cap: usize) {
        if out.len() >= cap {
            return;
        }
        match t {
            Term::Select(arr, idx) => {
                out.insert((arr.clone(), term_to_lin(idx)));
                wt(idx, out, cap);
            }
            Term::Bin(_, a, b) => {
                wt(a, out, cap);
                wt(b, out, cap);
            }
            Term::Ite(c, tt, et) => {
                wf(c, out, cap);
                wt(tt, out, cap);
                wt(et, out, cap);
            }
            Term::RangeCount(_, n, l, h) => {
                wt(n, out, cap);
                wt(l, out, cap);
                wt(h, out, cap);
            }
            Term::RangeProd(_, l, h) => {
                wt(l, out, cap);
                wt(h, out, cap);
            }
            Term::Uninterp(_, args) => {
                for a in args {
                    wt(a, out, cap);
                }
            }
            Term::Int(_) | Term::Var(_) | Term::Len(_) => {}
        }
    }
    fn wf(f: &Formula, out: &mut BTreeSet<(String, LinExpr)>, cap: usize) {
        if out.len() >= cap {
            return;
        }
        match f {
            Formula::True | Formula::False => {}
            Formula::Cmp(_, a, b) => {
                wt(a, out, cap);
                wt(b, out, cap);
            }
            Formula::Not(x) => wf(x, out, cap),
            Formula::And(v) | Formula::Or(v) => {
                for x in v {
                    wf(x, out, cap);
                }
            }
            Formula::Implies(a, b) => {
                wf(a, out, cap);
                wf(b, out, cap);
            }
            Formula::Forall { lo, hi, .. } | Formula::Exists { lo, hi, .. } => {
                wt(lo, out, cap);
                wt(hi, out, cap);
            }
        }
    }
    wf(f, out, cap);
}

fn solve_linear_select_index_big(var: &str, pat_lin: &LinExpr, idx_lin: &LinExpr) -> Option<LinExpr> {
    let var_atom = Atom::Var(var.to_string());
    let mut c = pat_lin.coeffs.get(&var_atom)?.clone();
    if c.is_zero() {
        return None;
    }
    let mut offset = pat_lin.clone();
    offset.coeffs.remove(&var_atom);
    let mut offset_atoms = BTreeSet::new();
    collect_atoms_in_lin(&offset, &mut offset_atoms);
    if offset_atoms.contains(&var_atom) {
        return None;
    }
    let mut diff = idx_lin.sub(&offset);
    if c.is_neg() {
        c = c.neg_val();
        diff = diff.neg();
    }
    if c == BigInt::one() {
        return Some(diff);
    }
    let (q_const, r_const) = diff.constant.div_rem_pos(&c);
    if !r_const.is_zero() {
        return None;
    }
    let mut q_coeffs = Vec::with_capacity(diff.coeffs.len());
    for (a, coeff) in &diff.coeffs {
        let (q, r) = coeff.div_rem_pos(&c);
        if !r.is_zero() {
            return None;
        }
        q_coeffs.push((a.clone(), q));
    }
    Some(LinExpr { coeffs: crate::logic::VecMap::from_sorted(q_coeffs), constant: q_const })
}

fn collect_seed_selects_big(fs: &[Formula], out: &mut Vec<(String, LinExpr)>) {
    fn wt(t: &Term, out: &mut Vec<(String, LinExpr)>) {
        match t {
            Term::Select(arr, idx) => {
                out.push((arr.clone(), term_to_lin(idx)));
                wt(idx, out);
            }
            Term::Bin(_, a, b) => {
                wt(a, out);
                wt(b, out);
            }
            Term::Ite(c, tt, et) => {
                wf(c, out);
                wt(tt, out);
                wt(et, out);
            }
            Term::RangeCount(_, n, l, h) => {
                wt(n, out);
                wt(l, out);
                wt(h, out);
            }
            Term::RangeProd(_, l, h) => {
                wt(l, out);
                wt(h, out);
            }
            Term::Uninterp(_, args) => {
                for a in args {
                    wt(a, out);
                }
            }
            Term::Int(_) | Term::Var(_) | Term::Len(_) => {}
        }
    }
    fn wf(f: &Formula, out: &mut Vec<(String, LinExpr)>) {
        match f {
            Formula::True | Formula::False => {}
            Formula::Cmp(_, a, b) => {
                wt(a, out);
                wt(b, out);
            }
            Formula::Not(x) => wf(x, out),
            Formula::And(v) | Formula::Or(v) => {
                for x in v {
                    wf(x, out);
                }
            }
            Formula::Implies(a, b) => {
                wf(a, out);
                wf(b, out);
            }
            Formula::Forall { lo, hi, .. } | Formula::Exists { lo, hi, .. } => {
                wt(lo, out);
                wt(hi, out);
            }
        }
    }
    for f in fs {
        wf(f, out);
    }
}

pub(super) fn refute_conjunction(
    hyps: &[Formula],
    arr_bounds: &BTreeMap<String, (BigInt, BigInt)>,
) -> bool {
    let mut seed_selects = Vec::new();
    collect_seed_selects_big(hyps, &mut seed_selects);

    let mut used_vars = BTreeSet::new();
    for h in hyps {
        h.vars(&mut used_vars);
    }
    let mut sk_counter = 0usize;
    type RefuteWorkItem = (Vec<Formula>, BTreeSet<(Formula, LinExpr)>);
    let mut worklist: Vec<RefuteWorkItem> =
        vec![(hyps.to_vec(), BTreeSet::new())];
    let mut budget = MAX_REFUTE_BRANCHES;

    while let Some((items, mut insts)) = worklist.pop() {
        if budget == 0 {
            return false;
        }
        budget -= 1;

        let mut atoms: Vec<Formula> = Vec::new();
        let mut foralls: Vec<Formula> = Vec::new();
        let mut pending_ors: Vec<Vec<Formula>> = Vec::new();
        let mut trivial_false = false;

        let mut stack: Vec<Formula> = items.into_iter().rev().collect();
        while let Some(cur) = stack.pop() {
            let cur = simp_f(&cur);
            match cur {
                Formula::False => {
                    trivial_false = true;
                    break;
                }
                Formula::True => {}
                Formula::And(sub) => {
                    for s in sub.into_iter().rev() {
                        stack.push(s);
                    }
                }
                Formula::Or(sub) => pending_ors.push(sub),
                Formula::Implies(a, b) => {
                    stack.push(Formula::or_f(vec![simp_f(&Formula::not_f(*a)), simp_f(&b)]));
                }
                Formula::Cmp(CmpOp::Ne, a, b) => {
                    pending_ors.push(vec![
                        Formula::Cmp(CmpOp::Lt, a.clone(), b.clone()),
                        Formula::Cmp(CmpOp::Gt, a, b),
                    ]);
                }
                Formula::Not(inner) => match *inner {
                    Formula::Forall { var, lo, hi, body } => {
                        sk_counter += 1;
                        let sk = format!("__ref_sk_{sk_counter}");
                        let sk_t = Term::Var(sk);
                        stack.push(simp_f(&Formula::not_f(body.subst(&var, &sk_t))));
                        stack.push(Formula::Cmp(CmpOp::Lt, sk_t.clone(), hi));
                        stack.push(Formula::Cmp(CmpOp::Le, lo, sk_t));
                    }
                    other => {
                        let neg = simp_f(&Formula::not_f(other));
                        if !matches!(neg, Formula::Not(_)) {
                            stack.push(neg);
                        }
                    }
                },
                Formula::Exists { var, lo, hi, body } => {
                    let mut sk;
                    loop {
                        sk_counter += 1;
                        sk = format!("__ref_sk_{sk_counter}");
                        if used_vars.insert(sk.clone()) {
                            break;
                        }
                    }
                    let sk_t = Term::Var(sk);
                    stack.push(simp_f(&body.subst(&var, &sk_t)));
                    stack.push(Formula::Cmp(CmpOp::Lt, sk_t.clone(), hi));
                    stack.push(Formula::Cmp(CmpOp::Le, lo, sk_t));
                }
                fa @ Formula::Forall { .. } => foralls.push(fa),
                other => atoms.push(other),
            }
        }
        if trivial_false {
            continue;
        }

        let mut eqs: Vec<LinExpr> = Vec::new();
        let mut les: Vec<LinExpr> = Vec::new();
        for at in &atoms {
            if let Formula::Cmp(op, a, b) = at {
                let (la, lb) = (term_to_lin(a), term_to_lin(b));
                match op {
                    CmpOp::Eq => eqs.push(la.sub(&lb)),
                    CmpOp::Le => les.push(la.sub(&lb)),
                    CmpOp::Lt => les.push(la.sub(&lb).add(&LinExpr::i(1))),
                    CmpOp::Ge => les.push(lb.sub(&la)),
                    CmpOp::Gt => les.push(lb.sub(&la).add(&LinExpr::i(1))),
                    CmpOp::Ne => {}
                }
            }
        }

        let mut all_atoms = BTreeSet::new();
        for e in &eqs {
            collect_atoms_in_lin(e, &mut all_atoms);
        }
        for l in &les {
            collect_atoms_in_lin(l, &mut all_atoms);
        }

        // Add array element bounds and Euclidean div/mod axioms.
        let mut extra_eqs = Vec::new();
        let mut extra_les = Vec::new();
        let mut selects: Vec<(String, LinExpr, Atom)> = Vec::new();
        for a in &all_atoms {
            match a {
                Atom::Select { arr, idx } => {
                    selects.push((arr.clone(), idx.clone(), a.clone()));
                    if let Some((lo, hi)) = arr_bounds.get(arr) {
                        let s = LinExpr::atom(a.clone());
                        extra_les.push(LinExpr::from_c(lo.clone()).sub(&s));
                        extra_les.push(s.sub(&LinExpr::from_c(hi.clone())));
                    }
                }
                Atom::DivConst { num, denom } if denom.is_pos() => {
                    if proves_le_big(&eqs, &les, &LinExpr::zero(), num) {
                        let q = LinExpr::atom(a.clone());
                        let r = LinExpr::atom(Atom::ModConst { num: num.clone(), denom: denom.clone() });
                        extra_eqs.push(num.sub(&q.scale(denom)).sub(&r));
                        extra_les.push(r.neg());
                        extra_les.push(r.sub(&LinExpr::from_c(denom.sub(&BigInt::one()))));
                    }
                }
                Atom::ModConst { num, denom } if denom.is_pos() => {
                    if proves_le_big(&eqs, &les, &LinExpr::zero(), num) {
                        let r = LinExpr::atom(a.clone());
                        let q = LinExpr::atom(Atom::DivConst { num: num.clone(), denom: denom.clone() });
                        extra_eqs.push(num.sub(&q.scale(denom)).sub(&r));
                        extra_les.push(r.neg());
                        extra_les.push(r.sub(&LinExpr::from_c(denom.sub(&BigInt::one()))));
                    }
                }
                _ => {}
            }
        }
        eqs.extend(extra_eqs);
        les.extend(extra_les);

        // Select congruence for provably equal indices.
        if selects.len() <= 24 {
            for i in 0..selects.len() {
                for j in (i + 1)..selects.len() {
                    if selects[i].0 == selects[j].0
                        && (selects[i].1 == selects[j].1
                            || proves_eq_big(&eqs, &les, &selects[i].1, &selects[j].1))
                    {
                        eqs.push(LinExpr::atom(selects[i].2.clone()).sub(&LinExpr::atom(selects[j].2.clone())));
                    }
                }
            }
        }

        if lia_unsat_big(&eqs, &les) {
            continue;
        }

        // Split on any `Ite` atom.
        if let Some(Atom::Ite { cond, then_l, else_l }) =
            all_atoms.iter().find(|a| matches!(a, Atom::Ite { .. })).cloned()
        {
            let ite_t = Term::Ite(
                Box::new(cond.clone()),
                Box::new(lin_to_term(&then_l)),
                Box::new(lin_to_term(&else_l)),
            );
            let mut base = atoms;
            base.extend(foralls);
            for d in pending_ors {
                base.push(Formula::Or(d));
            }
            let mut b1 = base.clone();
            b1.push(cond.clone());
            b1.push(Formula::Cmp(CmpOp::Eq, ite_t.clone(), lin_to_term(&then_l)));
            let mut b2 = base;
            b2.push(Formula::not_f(cond));
            b2.push(Formula::Cmp(CmpOp::Eq, ite_t, lin_to_term(&else_l)));
            worklist.push((b1, insts.clone()));
            worklist.push((b2, insts));
            continue;
        }

        // Instantiate `Forall`s at exact/shifted `Select` index matches, seed/branch select
        // indices, and scalar variables where `lo <= w < hi` is entailed.
        if !foralls.is_empty() && insts.len() < MAX_REFUTE_INSTS {
            let mut branch_selects: BTreeSet<(String, LinExpr)> = BTreeSet::new();
            for (arr, idx) in &seed_selects {
                if branch_selects.len() >= 64 {
                    break;
                }
                branch_selects.insert((arr.clone(), idx.clone()));
            }
            for (arr, idx, _) in &selects {
                if branch_selects.len() >= 64 {
                    break;
                }
                branch_selects.insert((arr.clone(), idx.clone()));
            }
            let mut var_cands: Vec<LinExpr> = Vec::new();
            for a in &all_atoms {
                if matches!(a, Atom::Var(_)) {
                    var_cands.push(LinExpr::atom(a.clone()));
                }
            }
            let mut new_insts = Vec::new();
            for fa in &foralls {
                if let Formula::Forall { var, lo, hi, body } = fa {
                    let (lo_l, hi_l) = (term_to_lin(lo), term_to_lin(hi));
                    let mut body_selects: BTreeSet<(String, LinExpr)> = BTreeSet::new();
                    collect_formula_selects_big(body, &mut body_selects, 16);

                    let mut ordered_cands: Vec<LinExpr> = Vec::new();
                    let mut seen_cands: BTreeSet<LinExpr> = BTreeSet::new();
                    let mut push_cand = |c: LinExpr| {
                        if ordered_cands.len() < 32 && seen_cands.insert(c.clone()) {
                            ordered_cands.push(c);
                        }
                    };
                    for (arr_b, pat_b) in &body_selects {
                        for (arr_q, idx_q) in &branch_selects {
                            if arr_b == arr_q {
                                if let Some(solved) = solve_linear_select_index_big(var, pat_b, idx_q) {
                                    push_cand(solved);
                                }
                            }
                        }
                    }
                    for (arr_q, idx_q) in &branch_selects {
                        if body_selects.iter().any(|(ab, _)| ab == arr_q) {
                            push_cand(idx_q.clone());
                        }
                    }
                    for (_, idx_q) in &branch_selects {
                        push_cand(idx_q.clone());
                    }
                    for v in &var_cands {
                        push_cand(v.clone());
                    }

                    for w in &ordered_cands {
                        if insts.len() + new_insts.len() >= MAX_REFUTE_INSTS {
                            break;
                        }
                        if insts.contains(&(fa.clone(), w.clone())) {
                            continue;
                        }
                        if proves_le_big(&eqs, &les, &lo_l, w) && proves_lt_big(&eqs, &les, w, &hi_l) {
                            insts.insert((fa.clone(), w.clone()));
                            new_insts.push(simp_f(&body.subst(var, &lin_to_term(w))));
                        }
                    }
                }
            }
            if !new_insts.is_empty() {
                let mut next = atoms;
                next.extend(new_insts);
                next.extend(foralls);
                for d in pending_ors {
                    next.push(Formula::Or(d));
                }
                worklist.push((next, insts));
                continue;
            }
        }

        // Split on pending disjunctions (`Or` / `Ne`).
        if let Some(disj) = pending_ors.pop() {
            let mut base = atoms;
            base.extend(foralls);
            for d in pending_ors {
                base.push(Formula::Or(d));
            }
            for alt in disj {
                let mut next = base.clone();
                next.push(alt);
                worklist.push((next, insts.clone()));
            }
            continue;
        }

        // This branch could not be refuted -> cannot prove UNSAT!
        return false;
    }

    true
}

