//! Independent zero-dependency Bit-Vector Tseitin encoder + RUP proof verifier
//! for `flint-check-proof`.
//!
//! Zero code shared with `flint-proof`. Reconstructs the exact unsigned bit-vector CNF
//! directly from the checked LIA facts, LIA-verified leaf bounds (`0 <= v <= 2^w - 1`, `w <= 32`),
//! LIA-verified left-shift bounds (`0 <= s <= s_max`, `s_max <= 32`), and LIA-verified nested
//! sub-expression non-negativity proofs, then checks every clause in the RUP proof sequence
//! via unit propagation until the empty clause `[]` is derived.

use crate::{Atom, BigInt, BinOp, Json, LinExpr, Term, check_le, parse_term, term_to_lin};
use std::collections::{BTreeMap, BTreeSet};

const MAX_BV_LEAF_BITS: u32 = 32;
const MAX_SHL_BOUND: u32 = 32;
const MAX_BV_WIDTH: usize = 96;
const MAX_RUP_VARS: usize = 64000;
const LIT_TRUE: i32 = 1;
const LIT_FALSE: i32 = -1;

struct CnfBuilder {
    num_vars: usize,
    clauses: Vec<Vec<i32>>,
    atom_bits: BTreeMap<Atom, Vec<i32>>,
    shl_ub: BTreeMap<LinExpr, u32>,
    nonneg_allowed: BTreeSet<LinExpr>,
    sub_cache: BTreeMap<LinExpr, Vec<i32>>,
}

impl CnfBuilder {
    fn new() -> Self {
        Self {
            num_vars: 1,
            clauses: vec![vec![LIT_TRUE]],
            atom_bits: BTreeMap::new(),
            shl_ub: BTreeMap::new(),
            nonneg_allowed: BTreeSet::new(),
            sub_cache: BTreeMap::new(),
        }
    }

    fn fresh(&mut self) -> Result<i32, String> {
        self.num_vars += 1;
        if self.num_vars > MAX_RUP_VARS {
            return Err("bv_rup: CNF variable limit exceeded".into());
        }
        Ok(self.num_vars as i32)
    }

    fn add_clause(&mut self, cl: Vec<i32>) {
        let mut out = Vec::with_capacity(cl.len());
        for l in cl {
            if l == LIT_TRUE { return; }
            if l == LIT_FALSE { continue; }
            if out.contains(&(-l)) { return; }
            if !out.contains(&l) { out.push(l); }
        }
        self.clauses.push(out);
    }

    fn mk_and(&mut self, a: i32, b: i32) -> Result<i32, String> {
        if a == LIT_FALSE || b == LIT_FALSE { return Ok(LIT_FALSE); }
        if a == LIT_TRUE { return Ok(b); }
        if b == LIT_TRUE { return Ok(a); }
        if a == b { return Ok(a); }
        if a == -b { return Ok(LIT_FALSE); }
        let v = self.fresh()?;
        self.add_clause(vec![-v, a]);
        self.add_clause(vec![-v, b]);
        self.add_clause(vec![v, -a, -b]);
        Ok(v)
    }

    fn mk_or(&mut self, a: i32, b: i32) -> Result<i32, String> {
        Ok(-self.mk_and(-a, -b)?)
    }

    fn mk_xor(&mut self, a: i32, b: i32) -> Result<i32, String> {
        if a == LIT_FALSE { return Ok(b); }
        if b == LIT_FALSE { return Ok(a); }
        if a == LIT_TRUE { return Ok(-b); }
        if b == LIT_TRUE { return Ok(-a); }
        if a == b { return Ok(LIT_FALSE); }
        if a == -b { return Ok(LIT_TRUE); }
        let v = self.fresh()?;
        self.add_clause(vec![-v, a, b]);
        self.add_clause(vec![-v, -a, -b]);
        self.add_clause(vec![v, -a, b]);
        self.add_clause(vec![v, a, -b]);
        Ok(v)
    }

    fn mk_ite(&mut self, c: i32, t: i32, e: i32) -> Result<i32, String> {
        if c == LIT_TRUE { return Ok(t); }
        if c == LIT_FALSE { return Ok(e); }
        if t == e { return Ok(t); }
        if t == LIT_TRUE && e == LIT_FALSE { return Ok(c); }
        if t == LIT_FALSE && e == LIT_TRUE { return Ok(-c); }
        if t == LIT_TRUE { return self.mk_or(c, e); }
        if t == LIT_FALSE { return self.mk_and(-c, e); }
        if e == LIT_TRUE { return self.mk_or(-c, t); }
        if e == LIT_FALSE { return self.mk_and(c, t); }
        let v = self.fresh()?;
        self.add_clause(vec![-c, -t, v]);
        self.add_clause(vec![-c, t, -v]);
        self.add_clause(vec![c, -e, v]);
        self.add_clause(vec![c, e, -v]);
        self.add_clause(vec![-t, -e, v]);
        self.add_clause(vec![t, e, -v]);
        Ok(v)
    }

    fn bit(v: &[i32], i: usize) -> i32 { v.get(i).copied().unwrap_or(LIT_FALSE) }

    fn trim(mut v: Vec<i32>) -> Vec<i32> {
        while v.last() == Some(&LIT_FALSE) { v.pop(); }
        v
    }

    fn bv_const_big(val: &BigInt) -> Result<Vec<i32>, String> {
        if val.is_neg() { return Err("bv_rup: negative constant".into()); }
        let bits = val.bit_len();
        if bits > MAX_BV_WIDTH { return Err("bv_rup: constant width exceeds limit".into()); }
        let mut out = Vec::with_capacity(bits);
        for i in 0..bits {
            out.push(if val.bit_get(i) { LIT_TRUE } else { LIT_FALSE });
        }
        Ok(out)
    }

    fn bv_add(&mut self, a: &[i32], b: &[i32]) -> Result<Vec<i32>, String> {
        if a.is_empty() { return Ok(b.to_vec()); }
        if b.is_empty() { return Ok(a.to_vec()); }
        let w = a.len().max(b.len());
        if w + 1 > MAX_BV_WIDTH { return Err("bv_rup: adder width exceeds limit".into()); }
        let mut out = Vec::with_capacity(w + 1);
        let mut carry = LIT_FALSE;
        for i in 0..w {
            let (ai, bi) = (Self::bit(a, i), Self::bit(b, i));
            let ab = self.mk_xor(ai, bi)?;
            let sum = self.mk_xor(ab, carry)?;
            let c1 = self.mk_and(ai, bi)?;
            let c2 = self.mk_and(carry, ab)?;
            carry = self.mk_or(c1, c2)?;
            out.push(sum);
        }
        if carry != LIT_FALSE { out.push(carry); }
        Ok(Self::trim(out))
    }

    fn bv_mul_const(&mut self, a: &[i32], k: &BigInt) -> Result<Vec<i32>, String> {
        if a.is_empty() || k.is_zero() { return Ok(Vec::new()); }
        if *k == BigInt::one() { return Ok(a.to_vec()); }
        let kb = k.bit_len();
        if a.len() + kb > MAX_BV_WIDTH { return Err("bv_rup: mul width exceeds limit".into()); }
        let mut acc: Vec<i32> = Vec::new();
        for i in 0..kb {
            if k.bit_get(i) {
                let mut shifted = vec![LIT_FALSE; i];
                shifted.extend_from_slice(a);
                acc = self.bv_add(&acc, &shifted)?;
            }
        }
        Ok(Self::trim(acc))
    }

    fn bv_and(&mut self, a: &[i32], b: &[i32]) -> Result<Vec<i32>, String> {
        let w = a.len().min(b.len());
        let mut out = Vec::with_capacity(w);
        for i in 0..w { out.push(self.mk_and(a[i], b[i])?); }
        Ok(Self::trim(out))
    }

    fn bv_or(&mut self, a: &[i32], b: &[i32]) -> Result<Vec<i32>, String> {
        let w = a.len().max(b.len());
        let mut out = Vec::with_capacity(w);
        for i in 0..w { out.push(self.mk_or(Self::bit(a, i), Self::bit(b, i))?); }
        Ok(Self::trim(out))
    }

    fn bv_xor(&mut self, a: &[i32], b: &[i32]) -> Result<Vec<i32>, String> {
        let w = a.len().max(b.len());
        let mut out = Vec::with_capacity(w);
        for i in 0..w { out.push(self.mk_xor(Self::bit(a, i), Self::bit(b, i))?); }
        Ok(Self::trim(out))
    }

    fn bv_shr(&mut self, a: &[i32], s: &[i32]) -> Result<Vec<i32>, String> {
        if a.is_empty() || s.is_empty() { return Ok(a.to_vec()); }
        let wa = a.len();
        let mut m = 0usize;
        while (1usize << m) < wa { m += 1; }
        let mut cur = a.to_vec();
        for (j, &sj) in s.iter().enumerate().take(m) {
            let step = 1usize << j;
            let mut next = Vec::with_capacity(wa);
            for i in 0..wa {
                next.push(self.mk_ite(sj, Self::bit(&cur, i + step), cur[i])?);
            }
            cur = next;
        }
        if s.len() > m {
            let mut ov = LIT_FALSE;
            for &sj in &s[m..] { ov = self.mk_or(ov, sj)?; }
            for bit in &mut cur { *bit = self.mk_and(-ov, *bit)?; }
        }
        Ok(Self::trim(cur))
    }

    fn bv_shl(&mut self, a: &[i32], s: &[i32], s_max: u32) -> Result<Vec<i32>, String> {
        if a.is_empty() || s.is_empty() || s_max == 0 { return Ok(a.to_vec()); }
        let out_w = a.len() + s_max as usize;
        if out_w > MAX_BV_WIDTH { return Err("bv_rup: shl width exceeds limit".into()); }
        let mut cur = Vec::with_capacity(out_w);
        cur.extend_from_slice(a);
        cur.resize(out_w, LIT_FALSE);
        let mut m = 0usize;
        while (1usize << m) <= s_max as usize { m += 1; }
        for (j, &sj) in s.iter().enumerate().take(m) {
            let step = 1usize << j;
            let mut next = Vec::with_capacity(out_w);
            for i in 0..out_w {
                let lo = if i >= step { cur[i - step] } else { LIT_FALSE };
                next.push(self.mk_ite(sj, lo, cur[i])?);
            }
            cur = next;
        }
        Ok(Self::trim(cur))
    }

    fn assert_eq(&mut self, a: &[i32], b: &[i32]) {
        let w = a.len().max(b.len());
        for i in 0..w {
            let (ai, bi) = (Self::bit(a, i), Self::bit(b, i));
            if ai != bi {
                self.add_clause(vec![ai, -bi]);
                self.add_clause(vec![-ai, bi]);
            }
        }
    }

    fn assert_ne(&mut self, a: &[i32], b: &[i32]) -> Result<(), String> {
        let w = a.len().max(b.len());
        let mut diffs = Vec::with_capacity(w);
        for i in 0..w { diffs.push(self.mk_xor(Self::bit(a, i), Self::bit(b, i))?); }
        self.add_clause(diffs);
        Ok(())
    }

    fn assert_le(&mut self, a: &[i32], b: &[i32]) -> Result<(), String> {
        let w = a.len().max(b.len());
        let mut borrow = LIT_FALSE;
        for i in 0..w {
            let (ai, bi) = (Self::bit(a, i), Self::bit(b, i));
            let tb = self.mk_or(-bi, borrow)?;
            let eb = self.mk_and(-bi, borrow)?;
            borrow = self.mk_ite(ai, tb, eb)?;
        }
        self.add_clause(vec![-borrow]);
        Ok(())
    }

    fn enc_atom(&mut self, atom: &Atom) -> Result<Vec<i32>, String> {
        if let Some(bits) = self.atom_bits.get(atom) {
            return Ok(bits.clone());
        }
        let bits = match atom {
            Atom::BitAnd { lhs, rhs } => {
                let (a, b) = (self.enc_lin_nonneg(lhs)?, self.enc_lin_nonneg(rhs)?);
                self.bv_and(&a, &b)?
            }
            Atom::BitOr { lhs, rhs } => {
                let (a, b) = (self.enc_lin_nonneg(lhs)?, self.enc_lin_nonneg(rhs)?);
                self.bv_or(&a, &b)?
            }
            Atom::BitXor { lhs, rhs } => {
                let (a, b) = (self.enc_lin_nonneg(lhs)?, self.enc_lin_nonneg(rhs)?);
                self.bv_xor(&a, &b)?
            }
            Atom::Shr { lhs, shift } => {
                let (a, s) = (self.enc_lin_nonneg(lhs)?, self.enc_lin_nonneg(shift)?);
                self.bv_shr(&a, &s)?
            }
            Atom::Shl { lhs, shift } => {
                let &s_max = self.shl_ub.get(shift).ok_or("bv_rup: missing shl shift upper bound")?;
                let (a, s) = (self.enc_lin_nonneg(lhs)?, self.enc_lin_nonneg(shift)?);
                self.bv_shl(&a, &s, s_max)?
            }
            Atom::DivConst { num, denom } => {
                let d = denom.to_i128().filter(|&v| v > 0 && (v as u128).is_power_of_two())
                    .ok_or("bv_rup: DivConst requires power-of-2 divisor")?;
                let k = (d as u128).trailing_zeros() as usize;
                let a = self.enc_lin_nonneg(num)?;
                if k >= a.len() { Vec::new() } else { Self::trim(a[k..].to_vec()) }
            }
            Atom::ModConst { num, denom } => {
                let d = denom.to_i128().filter(|&v| v > 0 && (v as u128).is_power_of_two())
                    .ok_or("bv_rup: ModConst requires power-of-2 divisor")?;
                let k = (d as u128).trailing_zeros() as usize;
                let a = self.enc_lin_nonneg(num)?;
                let keep = a.len().min(k);
                Self::trim(a[..keep].to_vec())
            }
            _ => return Err("bv_rup: unbounded or unsupported atom".into()),
        };
        self.atom_bits.insert(atom.clone(), bits.clone());
        Ok(bits)
    }

    fn enc_lin_split(&mut self, lin: &LinExpr) -> Result<(Vec<i32>, Vec<i32>), String> {
        let mut pos = if lin.constant.is_pos() { Self::bv_const_big(&lin.constant)? } else { Vec::new() };
        let mut neg = if lin.constant.is_neg() { Self::bv_const_big(&lin.constant.neg_val())? } else { Vec::new() };
        for (atom, c) in &lin.coeffs {
            let av = self.enc_atom(atom)?;
            if c.is_pos() {
                let sc = self.bv_mul_const(&av, c)?;
                pos = self.bv_add(&pos, &sc)?;
            } else if c.is_neg() {
                let sc = self.bv_mul_const(&av, &c.neg_val())?;
                neg = self.bv_add(&neg, &sc)?;
            }
        }
        Ok((pos, neg))
    }

    fn enc_lin_nonneg(&mut self, lin: &LinExpr) -> Result<Vec<i32>, String> {
        if let Some(c) = lin.is_const() {
            return Self::bv_const_big(c);
        }
        if lin.constant.is_zero() && lin.coeffs.len() == 1 {
            let (a, c) = lin.coeffs.iter().next().unwrap();
            if *c == BigInt::one() {
                return self.enc_atom(a);
            }
        }
        let has_neg = lin.constant.is_neg() || lin.coeffs.values().any(BigInt::is_neg);
        if !has_neg {
            return Ok(self.enc_lin_split(lin)?.0);
        }
        if let Some(cached) = self.sub_cache.get(lin) {
            return Ok(cached.clone());
        }
        if !self.nonneg_allowed.contains(lin) {
            return Err("bv_rup: nested sub-expression with negative term lacks non-negativity proof".into());
        }
        let (pos, neg) = self.enc_lin_split(lin)?;
        let mut diff = Vec::with_capacity(pos.len());
        for _ in 0..pos.len() { diff.push(self.fresh()?); }
        let sum = self.bv_add(&diff, &neg)?;
        self.assert_eq(&sum, &pos);
        self.sub_cache.insert(lin.clone(), diff.clone());
        Ok(diff)
    }
}

// ─── 2-Watched-Literal RUP Proof Verifier ────────────────────────────────────────────

#[inline]
fn widx(lit: i32) -> usize {
    let v = lit.unsigned_abs() as usize;
    if lit > 0 { v * 2 } else { v * 2 + 1 }
}

struct RupChecker {
    num_vars: usize,
    clauses: Vec<Vec<i32>>,
    watches: Vec<Vec<usize>>,
    assign: Vec<i8>,
    trail: Vec<i32>,
    unsat: bool,
}

impl RupChecker {
    fn new(num_vars: usize) -> Self {
        Self {
            num_vars,
            clauses: Vec::new(),
            watches: vec![Vec::new(); (num_vars + 1) * 2],
            assign: vec![0; num_vars + 1],
            trail: Vec::with_capacity(num_vars),
            unsat: false,
        }
    }

    #[inline]
    fn val(&self, lit: i32) -> i8 {
        let a = self.assign[lit.unsigned_abs() as usize];
        if lit > 0 { a } else { -a }
    }

    fn enqueue(&mut self, lit: i32) -> bool {
        let v = self.val(lit);
        if v != 0 { return v > 0; }
        let var = lit.unsigned_abs() as usize;
        self.assign[var] = if lit > 0 { 1 } else { -1 };
        self.trail.push(lit);
        true
    }

    fn propagate(&mut self, mut qhead: usize) -> bool {
        while qhead < self.trail.len() {
            let p = self.trail[qhead];
            qhead += 1;
            let wi = widx(p);
            let mut i = 0;
            while i < self.watches[wi].len() {
                let cid = self.watches[wi][i];
                let fl = -p;
                if self.clauses[cid][0] == fl {
                    self.clauses[cid].swap(0, 1);
                }
                let first = self.clauses[cid][0];
                if self.val(first) > 0 {
                    i += 1;
                    continue;
                }
                let mut moved = false;
                for k in 2..self.clauses[cid].len() {
                    if self.val(self.clauses[cid][k]) >= 0 {
                        self.clauses[cid].swap(1, k);
                        let nw = self.clauses[cid][1];
                        self.watches[wi].swap_remove(i);
                        self.watches[widx(-nw)].push(cid);
                        moved = true;
                        break;
                    }
                }
                if moved { continue; }
                if self.val(first) < 0 {
                    return true; // conflict!
                }
                self.enqueue(first);
                i += 1;
            }
        }
        false
    }

    /// Each value at this point follows from the clauses alone. Thus a true literal makes the clause
    /// redundant, and a false literal can go. A watch on a false literal would never wake up.
    fn add_clause(&mut self, mut cl: Vec<i32>) {
        if self.unsat || cl.iter().any(|&l| self.val(l) > 0) { return; }
        cl.retain(|&l| self.val(l) == 0);
        if cl.is_empty() { self.unsat = true; return; }
        if cl.len() == 1 {
            let qh = self.trail.len();
            if !self.enqueue(cl[0]) || self.propagate(qh) {
                self.unsat = true;
            }
            return;
        }
        let cid = self.clauses.len();
        let (l0, l1) = (cl[0], cl[1]);
        self.watches[widx(-l0)].push(cid);
        self.watches[widx(-l1)].push(cid);
        self.clauses.push(cl);
    }

    fn verify_and_add_rup(&mut self, cl: Vec<i32>) -> Result<(), String> {
        for &l in &cl {
            if l == 0 || (l.unsigned_abs() as usize) > self.num_vars {
                return Err(format!("bv_rup: literal `{l}` out of var range 1..={}", self.num_vars));
            }
        }
        if self.unsat {
            return Ok(());
        }
        if cl.is_empty() {
            // Must already be conflicting at level 0
            return Err("bv_rup: empty clause is not RUP (level-0 unit propagation did not derive conflict)".into());
        }
        let saved_len = self.trail.len();
        let mut conflict = false;
        let mut seen = BTreeSet::new();
        for &l in &cl {
            if seen.contains(&(-l)) {
                // Tautology cannot be relied on; unwind and reject
                while self.trail.len() > saved_len {
                    let u = self.trail.pop().unwrap();
                    self.assign[u.unsigned_abs() as usize] = 0;
                }
                return Err("bv_rup: tautological RUP clause".into());
            }
            seen.insert(l);
            if !self.enqueue(-l) {
                conflict = true;
                break;
            }
        }
        if !conflict {
            conflict = self.propagate(saved_len);
        }
        // Unwind temporary assumptions
        while self.trail.len() > saved_len {
            let u = self.trail.pop().unwrap();
            self.assign[u.unsigned_abs() as usize] = 0;
        }
        if !conflict {
            return Err("bv_rup: clause failed RUP check (no conflict under unit propagation)".into());
        }
        // Add verified RUP clause permanently
        let dedup: Vec<i32> = cl.into_iter().fold(Vec::new(), |mut acc, l| {
            if !acc.contains(&l) { acc.push(l); }
            acc
        });
        self.add_clause(dedup);
        Ok(())
    }
}

pub(crate) fn check_bv_rup(
    facts: &[(bool, LinExpr)],
    nes: &[(Term, Term)],
    node: &Json<'_>,
) -> Result<(), String> {
    let zero = LinExpr::zero();
    let mut cnf = CnfBuilder::new();

    // 1. Verify every leaf variable bound `0 <= v <= 2^w - 1` (`1 <= w <= 32`)
    for vb in node.get("vb")?.a()? {
        let t = parse_term(vb.get("t")?)?;
        let w_u = vb.get("w")?.u()?;
        if !(1..=MAX_BV_LEAF_BITS as usize).contains(&w_u) {
            return Err(format!("bv_rup: leaf bit width {w_u} outside 1..={MAX_BV_LEAF_BITS}"));
        }
        let w = w_u as u32;
        let lin = term_to_lin(&t);
        if !lin.constant.is_zero() || lin.coeffs.len() != 1 {
            return Err("bv_rup: leaf bound term must be a single atom".into());
        }
        let (atom, coeff) = lin.coeffs.iter().next().unwrap();
        if *coeff != BigInt::one() {
            return Err("bv_rup: leaf bound term must have unit coefficient".into());
        }
        if cnf.atom_bits.contains_key(atom) {
            return Err("bv_rup: duplicate leaf atom in var_bounds".into());
        }
        let ub = BigInt::one().shl_nn(w).sub(&BigInt::one());
        check_le(facts, &zero, &lin, vb.get("lo")?)?;
        check_le(facts, &lin, &LinExpr::from_c(ub), vb.get("hi")?)?;
        let mut bits = Vec::with_capacity(w as usize);
        for _ in 0..w { bits.push(cnf.fresh()?); }
        cnf.atom_bits.insert(atom.clone(), bits);
    }

    // 2. Verify nested sub-expression non-negativity proofs `0 <= sub`
    for nn in node.get("nn")?.a()? {
        let t = parse_term(nn.get("t")?)?;
        let lin = term_to_lin(&t);
        check_le(facts, &zero, &lin, nn.get("p")?)?;
        cnf.nonneg_allowed.insert(lin);
    }

    // 3. Verify left-shift exponent bounds `0 <= s <= s_max` (`s_max <= 32`)
    let mut shl_entries = Vec::new();
    for sb in node.get("sb")?.a()? {
        let t = parse_term(sb.get("t")?)?;
        let sm_u = sb.get("m")?.u()?;
        if sm_u > MAX_SHL_BOUND as usize {
            return Err(format!("bv_rup: shl bound {sm_u} > {MAX_SHL_BOUND}"));
        }
        let sm = sm_u as u32;
        let lin = term_to_lin(&t);
        check_le(facts, &zero, &lin, sb.get("lo")?)?;
        check_le(facts, &lin, &LinExpr::from_c(BigInt::from_i128(sm as i128)), sb.get("hi")?)?;
        cnf.shl_ub.insert(lin.clone(), sm);
        shl_entries.push((lin, sm));
    }

    // Assert every LIA-proved `s <= s_max` in CNF (exact `sb` order)
    for (sh_lin, sm) in shl_entries {
        let sbv = cnf.enc_lin_nonneg(&sh_lin)?;
        let ubv = CnfBuilder::bv_const_big(&BigInt::from_i128(sm as i128))?;
        cnf.assert_le(&sbv, &ubv)?;
    }

    // 4. Encode selected facts and disequalities
    for fi in node.get("fi")?.a()? {
        let idx = fi.u()?;
        let (is_eq, lin) = facts.get(idx).ok_or_else(|| format!("bv_rup: fact index {idx} out of bounds"))?;
        let (pos, neg) = cnf.enc_lin_split(lin)?;
        if *is_eq {
            cnf.assert_eq(&pos, &neg);
        } else {
            cnf.assert_le(&pos, &neg)?;
        }
    }
    for ni in node.get("ni")?.a()? {
        let idx = ni.u()?;
        let (x, y) = nes.get(idx).ok_or_else(|| format!("bv_rup: ne index {idx} out of bounds"))?;
        let d = term_to_lin(&Term::Bin(BinOp::Sub, Box::new(x.clone()), Box::new(y.clone())));
        let (pos, neg) = cnf.enc_lin_split(&d)?;
        cnf.assert_ne(&pos, &neg)?;
    }

    // 5. Verify RUP proof sequence ending with the empty clause `[]`
    let rup_arr = node.get("rup")?.a()?;
    if rup_arr.is_empty() {
        return Err("bv_rup: empty RUP proof".into());
    }
    let mut checker = RupChecker::new(cnf.num_vars);
    for cl in cnf.clauses {
        checker.add_clause(cl);
    }
    let mut derived_empty = false;
    for cl_j in rup_arr {
        let mut cl = Vec::new();
        for lit_j in cl_j.a()? {
            let v = lit_j.big()?.to_i128().and_then(|x| i32::try_from(x).ok())
                .ok_or("bv_rup: invalid literal int")?;
            cl.push(v);
        }
        let is_empty = cl.is_empty();
        checker.verify_and_add_rup(cl)?;
        if is_empty {
            derived_empty = true;
            break;
        }
    }
    if !derived_empty {
        return Err("bv_rup: RUP proof did not derive the empty clause []".into());
    }
    Ok(())
}
