//! Exact bit-blasting + CDCL SAT solver + RUP proof-certificate generator for `u8`, `u16`, `u32`
//! bitwise (`&`, `|`, `^`), variable shift (`<<`, `>>`), and mixed linear-arithmetic refutations.
//!
//! Soundness contract:
//! - Every base leaf atom MUST have an LIA-proved unsigned bound `0 <= v <= 2^w - 1` (`1 <= w <= 32`).
//! - Every variable left-shift exponent MUST have an LIA-proved bound `0 <= s <= s_max` (`s_max <= 32`),
//!   and `s <= s_max` is explicitly asserted in the CNF.
//! - Every nested linear sub-expression with negative terms (e.g., `(1 << w) - 1` or `255 - y`) MUST
//!   have an LIA-proved non-negativity proof `0 <= e`.
//! - Every arithmetic/shift gate preserves exact mathematical bit-width (zero modular wraparound).
//! - Every UNSAT result produces a self-contained RUP clause sequence verified independently from
//!   scratch by `flint-check-proof` (zero SAT solver or trusted bit-level rules in the checker).

use crate::logic::Term;
use crate::omega::{atom_to_term, collect_atoms_in_lin, lin_to_term, term_to_lin, Atom, LinExpr};
use crate::trace::LiaProof;
use std::collections::{BTreeMap, BTreeSet};

const MAX_BV_LEAF_BITS: u32 = 32;
const MAX_SHL_BOUND: u32 = 32;
const MAX_BV_WIDTH: usize = 96;
const MAX_CDCL_CONFLICTS: usize = 4000;
const MAX_CDCL_VARS: usize = 24000;

pub(crate) const LIT_TRUE: i32 = 1;
pub(crate) const LIT_FALSE: i32 = -1;

/// Self-contained bit-vector RUP certificate serialized into `RefuteNode::BvRup`.
#[derive(Debug, Clone)]
pub struct BvRupCert {
    /// `(leaf_term, width_bits, lo_proof: 0 <= leaf, hi_proof: leaf <= 2^w - 1)`
    pub var_bounds: Vec<(Term, u32, LiaProof, LiaProof)>,
    /// `(shift_term, s_max, lo_proof: 0 <= s, hi_proof: s <= s_max)`
    pub shl_bounds: Vec<(Term, u32, LiaProof, LiaProof)>,
    /// `(subexpr_term, nn_proof: 0 <= subexpr)` for nested linear expressions with negative terms
    pub nonneg_subexprs: Vec<(Term, LiaProof)>,
    /// Indices into `facts` encoded into the CNF
    pub fact_idxs: Vec<usize>,
    /// Indices into `nes` encoded into the CNF
    pub ne_idxs: Vec<usize>,
    /// Sequence of RUP clauses terminating with the empty clause `[]`
    pub rup_clauses: Vec<Vec<i32>>,
}

// ============================================================================
// 1. Deterministic Tseitin Bit-Blast Encoder (Zero Wraparound)
// ============================================================================

struct BvEncoder {
    num_vars: usize,
    clauses: Vec<Vec<i32>>,
    atom_bits: BTreeMap<Atom, Vec<i32>>,
    shl_ub: BTreeMap<LinExpr, u32>,
    nonneg_allowed: BTreeSet<LinExpr>,
    sub_cache: BTreeMap<LinExpr, Vec<i32>>,
    aborted: bool,
}

impl BvEncoder {
    fn new() -> Self {
        Self {
            num_vars: 1, // var 1 = LIT_TRUE
            clauses: vec![vec![LIT_TRUE]],
            atom_bits: BTreeMap::new(),
            shl_ub: BTreeMap::new(),
            nonneg_allowed: BTreeSet::new(),
            sub_cache: BTreeMap::new(),
            aborted: false,
        }
    }

    fn fresh_var(&mut self) -> i32 {
        self.num_vars += 1;
        if self.num_vars > MAX_CDCL_VARS {
            self.aborted = true;
        }
        self.num_vars as i32
    }

    fn add_clause(&mut self, cl: Vec<i32>) {
        // Drop tautologies, deduplicate literals, remove LIT_FALSE
        let mut out = Vec::with_capacity(cl.len());
        for l in cl {
            if l == LIT_TRUE {
                return;
            }
            if l == LIT_FALSE {
                continue;
            }
            if out.contains(&(-l)) {
                return;
            }
            if !out.contains(&l) {
                out.push(l);
            }
        }
        self.clauses.push(out);
    }

    fn mk_and(&mut self, a: i32, b: i32) -> i32 {
        if a == LIT_FALSE || b == LIT_FALSE {
            return LIT_FALSE;
        }
        if a == LIT_TRUE {
            return b;
        }
        if b == LIT_TRUE {
            return a;
        }
        if a == b {
            return a;
        }
        if a == -b {
            return LIT_FALSE;
        }
        let v = self.fresh_var();
        self.add_clause(vec![-v, a]);
        self.add_clause(vec![-v, b]);
        self.add_clause(vec![v, -a, -b]);
        v
    }

    fn mk_or(&mut self, a: i32, b: i32) -> i32 {
        -self.mk_and(-a, -b)
    }

    fn mk_xor(&mut self, a: i32, b: i32) -> i32 {
        if a == LIT_FALSE {
            return b;
        }
        if b == LIT_FALSE {
            return a;
        }
        if a == LIT_TRUE {
            return -b;
        }
        if b == LIT_TRUE {
            return -a;
        }
        if a == b {
            return LIT_FALSE;
        }
        if a == -b {
            return LIT_TRUE;
        }
        let v = self.fresh_var();
        self.add_clause(vec![-v, a, b]);
        self.add_clause(vec![-v, -a, -b]);
        self.add_clause(vec![v, -a, b]);
        self.add_clause(vec![v, a, -b]);
        v
    }

    fn mk_ite(&mut self, c: i32, t: i32, e: i32) -> i32 {
        if c == LIT_TRUE {
            return t;
        }
        if c == LIT_FALSE {
            return e;
        }
        if t == e {
            return t;
        }
        if t == LIT_TRUE && e == LIT_FALSE {
            return c;
        }
        if t == LIT_FALSE && e == LIT_TRUE {
            return -c;
        }
        if t == LIT_TRUE {
            return self.mk_or(c, e);
        }
        if t == LIT_FALSE {
            return self.mk_and(-c, e);
        }
        if e == LIT_TRUE {
            return self.mk_or(-c, t);
        }
        if e == LIT_FALSE {
            return self.mk_and(c, t);
        }
        let v = self.fresh_var();
        self.add_clause(vec![-c, -t, v]);
        self.add_clause(vec![-c, t, -v]);
        self.add_clause(vec![c, -e, v]);
        self.add_clause(vec![c, e, -v]);
        self.add_clause(vec![-t, -e, v]);
        self.add_clause(vec![t, e, -v]);
        v
    }

    fn bv_bit(v: &[i32], i: usize) -> i32 {
        v.get(i).copied().unwrap_or(LIT_FALSE)
    }

    fn bv_trim(mut v: Vec<i32>) -> Vec<i32> {
        while v.last() == Some(&LIT_FALSE) {
            v.pop();
        }
        v
    }

    fn bv_const(val: u128) -> Vec<i32> {
        if val == 0 {
            return Vec::new();
        }
        let bits = 128 - val.leading_zeros() as usize;
        let mut out = Vec::with_capacity(bits);
        for i in 0..bits {
            out.push(if ((val >> i) & 1) != 0 { LIT_TRUE } else { LIT_FALSE });
        }
        out
    }

    fn bv_add(&mut self, a: &[i32], b: &[i32]) -> Result<Vec<i32>, ()> {
        if a.is_empty() {
            return Ok(b.to_vec());
        }
        if b.is_empty() {
            return Ok(a.to_vec());
        }
        let w = a.len().max(b.len());
        if w + 1 > MAX_BV_WIDTH {
            return Err(());
        }
        let mut out = Vec::with_capacity(w + 1);
        let mut carry = LIT_FALSE;
        for i in 0..w {
            let ai = Self::bv_bit(a, i);
            let bi = Self::bv_bit(b, i);
            let ab = self.mk_xor(ai, bi);
            let sum = self.mk_xor(ab, carry);
            let c1 = self.mk_and(ai, bi);
            let c2 = self.mk_and(carry, ab);
            carry = self.mk_or(c1, c2);
            out.push(sum);
            if self.aborted {
                return Err(());
            }
        }
        if carry != LIT_FALSE {
            out.push(carry);
        }
        Ok(Self::bv_trim(out))
    }

    fn bv_mul_const(&mut self, a: &[i32], k: u128) -> Result<Vec<i32>, ()> {
        if a.is_empty() || k == 0 {
            return Ok(Vec::new());
        }
        if k == 1 {
            return Ok(a.to_vec());
        }
        let k_bits = 128 - k.leading_zeros() as usize;
        if a.len() + k_bits > MAX_BV_WIDTH {
            return Err(());
        }
        let mut acc: Vec<i32> = Vec::new();
        for i in 0..k_bits {
            if ((k >> i) & 1) != 0 {
                let mut shifted = Vec::with_capacity(i + a.len());
                shifted.resize(i, LIT_FALSE);
                shifted.extend_from_slice(a);
                acc = self.bv_add(&acc, &shifted)?;
            }
        }
        Ok(Self::bv_trim(acc))
    }

    fn bv_and(&mut self, a: &[i32], b: &[i32]) -> Vec<i32> {
        let w = a.len().min(b.len());
        let mut out = Vec::with_capacity(w);
        for i in 0..w {
            out.push(self.mk_and(a[i], b[i]));
        }
        Self::bv_trim(out)
    }

    fn bv_or(&mut self, a: &[i32], b: &[i32]) -> Vec<i32> {
        let w = a.len().max(b.len());
        let mut out = Vec::with_capacity(w);
        for i in 0..w {
            out.push(self.mk_or(Self::bv_bit(a, i), Self::bv_bit(b, i)));
        }
        Self::bv_trim(out)
    }

    fn bv_xor(&mut self, a: &[i32], b: &[i32]) -> Vec<i32> {
        let w = a.len().max(b.len());
        let mut out = Vec::with_capacity(w);
        for i in 0..w {
            out.push(self.mk_xor(Self::bv_bit(a, i), Self::bv_bit(b, i)));
        }
        Self::bv_trim(out)
    }

    fn bv_shr(&mut self, a: &[i32], s: &[i32]) -> Result<Vec<i32>, ()> {
        if a.is_empty() || s.is_empty() {
            return Ok(a.to_vec());
        }
        let wa = a.len();
        let mut m = 0usize;
        while (1usize << m) < wa {
            m += 1;
        }
        let mut cur = a.to_vec();
        for j in 0..m {
            if j >= s.len() {
                break;
            }
            let step = 1usize << j;
            let sj = s[j];
            let mut next = Vec::with_capacity(wa);
            for i in 0..wa {
                let hi = Self::bv_bit(&cur, i + step);
                next.push(self.mk_ite(sj, hi, cur[i]));
            }
            cur = next;
            if self.aborted {
                return Err(());
            }
        }
        if s.len() > m {
            let mut ov = LIT_FALSE;
            for &sj in &s[m..] {
                ov = self.mk_or(ov, sj);
            }
            for bit in &mut cur {
                *bit = self.mk_and(-ov, *bit);
            }
        }
        Ok(Self::bv_trim(cur))
    }

    fn bv_shl(&mut self, a: &[i32], s: &[i32], s_max: u32) -> Result<Vec<i32>, ()> {
        if a.is_empty() || s.is_empty() || s_max == 0 {
            return Ok(a.to_vec());
        }
        let out_w = a.len() + s_max as usize;
        if out_w > MAX_BV_WIDTH {
            return Err(());
        }
        let mut cur = Vec::with_capacity(out_w);
        cur.extend_from_slice(a);
        cur.resize(out_w, LIT_FALSE);
        let mut m = 0usize;
        while (1usize << m) <= s_max as usize {
            m += 1;
        }
        for j in 0..m {
            if j >= s.len() {
                break;
            }
            let step = 1usize << j;
            let sj = s[j];
            let mut next = Vec::with_capacity(out_w);
            for i in 0..out_w {
                let lo = if i >= step { cur[i - step] } else { LIT_FALSE };
                next.push(self.mk_ite(sj, lo, cur[i]));
            }
            cur = next;
            if self.aborted {
                return Err(());
            }
        }
        Ok(Self::bv_trim(cur))
    }

    fn assert_eq(&mut self, a: &[i32], b: &[i32]) {
        let w = a.len().max(b.len());
        for i in 0..w {
            let ai = Self::bv_bit(a, i);
            let bi = Self::bv_bit(b, i);
            if ai != bi {
                self.add_clause(vec![ai, -bi]);
                self.add_clause(vec![-ai, bi]);
            }
        }
    }

    fn assert_ne(&mut self, a: &[i32], b: &[i32]) {
        let w = a.len().max(b.len());
        let mut diffs = Vec::with_capacity(w);
        for i in 0..w {
            let d = self.mk_xor(Self::bv_bit(a, i), Self::bv_bit(b, i));
            diffs.push(d);
        }
        self.add_clause(diffs);
    }

    fn assert_le(&mut self, a: &[i32], b: &[i32]) {
        let w = a.len().max(b.len());
        let mut borrow = LIT_FALSE;
        for i in 0..w {
            let ai = Self::bv_bit(a, i);
            let bi = Self::bv_bit(b, i);
            let t_branch = self.mk_or(-bi, borrow);
            let e_branch = self.mk_and(-bi, borrow);
            borrow = self.mk_ite(ai, t_branch, e_branch);
        }
        self.add_clause(vec![-borrow]);
    }

    fn enc_atom(&mut self, atom: &Atom) -> Result<Vec<i32>, ()> {
        if let Some(bits) = self.atom_bits.get(atom) {
            return Ok(bits.clone());
        }
        let bits = match atom {
            Atom::BitAnd { lhs_lin, rhs_lin } => {
                let a = self.enc_lin_nonneg(lhs_lin)?;
                let b = self.enc_lin_nonneg(rhs_lin)?;
                self.bv_and(&a, &b)
            }
            Atom::BitOr { lhs_lin, rhs_lin } => {
                let a = self.enc_lin_nonneg(lhs_lin)?;
                let b = self.enc_lin_nonneg(rhs_lin)?;
                self.bv_or(&a, &b)
            }
            Atom::BitXor { lhs_lin, rhs_lin } => {
                let a = self.enc_lin_nonneg(lhs_lin)?;
                let b = self.enc_lin_nonneg(rhs_lin)?;
                self.bv_xor(&a, &b)
            }
            Atom::Shr { lhs_lin, shift_lin } => {
                let a = self.enc_lin_nonneg(lhs_lin)?;
                let s = self.enc_lin_nonneg(shift_lin)?;
                self.bv_shr(&a, &s)?
            }
            Atom::Shl { lhs_lin, shift_lin } => {
                let &s_max = self.shl_ub.get(shift_lin).ok_or(())?;
                let a = self.enc_lin_nonneg(lhs_lin)?;
                let s = self.enc_lin_nonneg(shift_lin)?;
                self.bv_shl(&a, &s, s_max)?
            }
            Atom::DivConst { num_lin, denom }
                if denom.to_u128().is_some_and(|u| u > 0 && u.is_power_of_two()) =>
            {
                let k = denom.to_u128().unwrap().trailing_zeros() as usize;
                let a = self.enc_lin_nonneg(num_lin)?;
                if k >= a.len() {
                    Vec::new()
                } else {
                    Self::bv_trim(a[k..].to_vec())
                }
            }
            Atom::ModConst { num_lin, denom }
                if denom.to_u128().is_some_and(|u| u > 0 && u.is_power_of_two()) =>
            {
                let k = denom.to_u128().unwrap().trailing_zeros() as usize;
                let a = self.enc_lin_nonneg(num_lin)?;
                let keep = a.len().min(k);
                Self::bv_trim(a[..keep].to_vec())
            }
            _ => return Err(()),
        };
        if self.aborted {
            return Err(());
        }
        self.atom_bits.insert(atom.clone(), bits.clone());
        Ok(bits)
    }

    fn enc_lin_split(&mut self, lin: &LinExpr) -> Result<(Vec<i32>, Vec<i32>), ()> {
        let mut pos = if lin.constant.is_pos() {
            Self::bv_const(lin.constant.to_u128().ok_or(())?)
        } else {
            Vec::new()
        };
        let mut neg = if lin.constant.is_neg() {
            Self::bv_const(lin.constant.abs().to_u128().ok_or(())?)
        } else {
            Vec::new()
        };
        for (atom, c) in &lin.coeffs {
            let av = self.enc_atom(atom)?;
            if c.is_pos() {
                let scaled = self.bv_mul_const(&av, c.to_u128().ok_or(())?)?;
                pos = self.bv_add(&pos, &scaled)?;
            } else if c.is_neg() {
                let scaled = self.bv_mul_const(&av, c.abs().to_u128().ok_or(())?)?;
                neg = self.bv_add(&neg, &scaled)?;
            }
        }
        Ok((pos, neg))
    }

    fn enc_lin_nonneg(&mut self, lin: &LinExpr) -> Result<Vec<i32>, ()> {
        if let Some(c) = lin.is_const() {
            return if !c.is_neg() {
                Ok(Self::bv_const(c.to_u128().ok_or(())?))
            } else {
                Err(())
            };
        }
        if lin.constant.is_zero() && lin.coeffs.len() == 1 {
            let (a, c) = lin.coeffs.iter().next().unwrap();
            if c.is_one() {
                return self.enc_atom(a);
            }
        }
        let has_neg = lin.constant.is_neg() || lin.coeffs.values().any(|c| c.is_neg());
        if !has_neg {
            let (pos, _) = self.enc_lin_split(lin)?;
            return Ok(pos);
        }
        if let Some(cached) = self.sub_cache.get(lin) {
            return Ok(cached.clone());
        }
        if !self.nonneg_allowed.contains(lin) {
            return Err(());
        }
        let (pos, neg) = self.enc_lin_split(lin)?;
        let w = pos.len();
        let mut diff = Vec::with_capacity(w);
        for _ in 0..w {
            diff.push(self.fresh_var());
        }
        if self.aborted {
            return Err(());
        }
        let sum = self.bv_add(&diff, &neg)?;
        self.assert_eq(&sum, &pos);
        self.sub_cache.insert(lin.clone(), diff.clone());
        Ok(diff)
    }
}

// ============================================================================
// 2. Self-Contained CDCL SAT Solver with 2-Watched Literals & RUP Recording
// ============================================================================

struct CdclSolver {
    num_vars: usize,
    clauses: Vec<Vec<i32>>,
    /// Watch lists indexed by `lit_idx(lit)` -> list of clause indices
    watches: Vec<Vec<usize>>,
    /// Current assignment: 0 = unassigned, 1 = true, -1 = false (indexed by var 1..=num_vars)
    assign: Vec<i8>,
    /// Decision level of each assigned var
    level: Vec<usize>,
    /// Antecedent clause index (`usize::MAX` for decision)
    reason: Vec<usize>,
    /// Assignment trail (literals)
    trail: Vec<i32>,
    /// Start index in `trail` for each decision level
    trail_lim: Vec<usize>,
    qhead: usize,
    /// VSIDS variable activity
    activity: Vec<f64>,
    var_inc: f64,
    /// Recorded RUP clauses in exact derivation order
    rup_clauses: Vec<Vec<i32>>,
}

#[inline]
fn lit_idx(lit: i32) -> usize {
    let v = lit.unsigned_abs() as usize;
    if lit > 0 { v * 2 } else { v * 2 + 1 }
}

impl CdclSolver {
    fn new(num_vars: usize) -> Self {
        Self {
            num_vars,
            clauses: Vec::new(),
            watches: vec![Vec::new(); (num_vars + 1) * 2],
            assign: vec![0; num_vars + 1],
            level: vec![0; num_vars + 1],
            reason: vec![usize::MAX; num_vars + 1],
            trail: Vec::with_capacity(num_vars),
            trail_lim: Vec::new(),
            qhead: 0,
            activity: vec![0.0; num_vars + 1],
            var_inc: 1.0,
            rup_clauses: Vec::new(),
        }
    }

    #[inline]
    fn lit_val(&self, lit: i32) -> i8 {
        let v = self.assign[lit.unsigned_abs() as usize];
        if lit > 0 { v } else { -v }
    }

    #[inline]
    fn cur_level(&self) -> usize {
        self.trail_lim.len()
    }

    fn enqueue(&mut self, lit: i32, reason: usize) -> bool {
        let val = self.lit_val(lit);
        if val != 0 {
            return val > 0;
        }
        let v = lit.unsigned_abs() as usize;
        self.assign[v] = if lit > 0 { 1 } else { -1 };
        self.level[v] = self.cur_level();
        self.reason[v] = reason;
        self.trail.push(lit);
        true
    }

    fn add_original_clause(&mut self, mut cl: Vec<i32>) -> bool {
        if cl.is_empty() {
            return false;
        }
        if cl.len() == 1 {
            return self.enqueue(cl[0], usize::MAX);
        }
        for &l in &cl {
            self.activity[l.unsigned_abs() as usize] += 1.0;
        }
        let cid = self.clauses.len();
        let l0 = cl[0];
        let l1 = cl[1];
        self.watches[lit_idx(-l0)].push(cid);
        self.watches[lit_idx(-l1)].push(cid);
        // Ensure clean vec
        cl.shrink_to_fit();
        self.clauses.push(cl);
        true
    }

    fn propagate(&mut self) -> Option<usize> {
        while self.qhead < self.trail.len() {
            let p = self.trail[self.qhead];
            self.qhead += 1;
            let widx = lit_idx(p);
            let mut i = 0;
            while i < self.watches[widx].len() {
                let cid = self.watches[widx][i];
                let false_lit = -p;
                if self.clauses[cid][0] == false_lit {
                    self.clauses[cid].swap(0, 1);
                }
                let first = self.clauses[cid][0];
                if self.lit_val(first) > 0 {
                    i += 1;
                    continue;
                }
                let mut found_replacement = false;
                for k in 2..self.clauses[cid].len() {
                    if self.lit_val(self.clauses[cid][k]) >= 0 {
                        self.clauses[cid].swap(1, k);
                        let new_w = self.clauses[cid][1];
                        self.watches[widx].swap_remove(i);
                        self.watches[lit_idx(-new_w)].push(cid);
                        found_replacement = true;
                        break;
                    }
                }
                if found_replacement {
                    continue;
                }
                if self.lit_val(first) < 0 {
                    return Some(cid);
                }
                // Unit propagation
                self.enqueue(first, cid);
                i += 1;
            }
        }
        None
    }

    fn bump_var(&mut self, v: usize) {
        self.activity[v] += self.var_inc;
        if self.activity[v] > 1e100 {
            for a in &mut self.activity {
                *a *= 1e-100;
            }
            self.var_inc *= 1e-100;
        }
    }

    fn analyze(&mut self, mut confl: usize) -> (Vec<i32>, usize) {
        let mut learned = vec![0i32]; // slot 0 reserved for asserting 1-UIP literal
        let mut seen = vec![false; self.num_vars + 1];
        let mut path_c = 0usize;
        let mut p = 0i32;
        let mut idx = self.trail.len();
        let cur_lvl = self.cur_level();

        loop {
            let start = if p == 0 { 0 } else { 1 };
            let cl_len = self.clauses[confl].len();
            for j in start..cl_len {
                let q = self.clauses[confl][j];
                let v = q.unsigned_abs() as usize;
                if !seen[v] && self.level[v] > 0 {
                    seen[v] = true;
                    self.bump_var(v);
                    if self.level[v] == cur_lvl {
                        path_c += 1;
                    } else {
                        learned.push(q);
                    }
                }
            }
            loop {
                idx -= 1;
                p = self.trail[idx];
                if seen[p.unsigned_abs() as usize] {
                    break;
                }
            }
            seen[p.unsigned_abs() as usize] = false;
            path_c -= 1;
            if path_c == 0 {
                break;
            }
            confl = self.reason[p.unsigned_abs() as usize];
        }
        learned[0] = -p;

        // Compute backtrack level and place a literal at backtrack level in slot 1
        let bt_level = if learned.len() == 1 {
            0
        } else {
            let mut max_i = 1usize;
            let mut max_l = self.level[learned[1].unsigned_abs() as usize];
            for (i, &lit) in learned.iter().enumerate().skip(2) {
                let lv = self.level[lit.unsigned_abs() as usize];
                if lv > max_l {
                    max_l = lv;
                    max_i = i;
                }
            }
            learned.swap(1, max_i);
            max_l
        };

        self.var_inc *= 1.05;
        (learned, bt_level)
    }

    fn backtrack(&mut self, target_lvl: usize) {
        if self.cur_level() <= target_lvl {
            return;
        }
        let lim = self.trail_lim[target_lvl];
        while self.trail.len() > lim {
            let lit = self.trail.pop().unwrap();
            let v = lit.unsigned_abs() as usize;
            self.assign[v] = 0;
            self.level[v] = 0;
            self.reason[v] = usize::MAX;
        }
        self.trail_lim.truncate(target_lvl);
        self.qhead = self.trail.len();
    }

    fn pick_branch_var(&self) -> Option<usize> {
        let mut best_v = 0usize;
        let mut best_act = -1.0f64;
        for v in 1..=self.num_vars {
            if self.assign[v] == 0 && self.activity[v] > best_act {
                best_act = self.activity[v];
                best_v = v;
            }
        }
        if best_v == 0 { None } else { Some(best_v) }
    }

    /// Returns `Some(rup_clauses)` if UNSAT (ending with `[]`), `None` if SAT or budget exceeded.
    fn solve_unsat(mut self, init_clauses: &[Vec<i32>]) -> Option<Vec<Vec<i32>>> {
        for cl in init_clauses {
            if !self.add_original_clause(cl.clone()) {
                self.rup_clauses.push(Vec::new());
                return Some(self.rup_clauses);
            }
        }
        let mut conflicts = 0usize;
        let mut restart_lim = 100usize;
        let mut since_restart = 0usize;

        loop {
            if let Some(confl) = self.propagate() {
                conflicts += 1;
                since_restart += 1;
                if self.cur_level() == 0 {
                    self.rup_clauses.push(Vec::new());
                    return Some(self.rup_clauses);
                }
                if conflicts > MAX_CDCL_CONFLICTS {
                    return None;
                }
                let (learned, bt_level) = self.analyze(confl);
                self.rup_clauses.push(learned.clone());
                self.backtrack(bt_level);
                if learned.len() == 1 {
                    if !self.enqueue(learned[0], usize::MAX) {
                        self.rup_clauses.push(Vec::new());
                        return Some(self.rup_clauses);
                    }
                } else {
                    let cid = self.clauses.len();
                    let l0 = learned[0];
                    let l1 = learned[1];
                    self.watches[lit_idx(-l0)].push(cid);
                    self.watches[lit_idx(-l1)].push(cid);
                    self.clauses.push(learned);
                    self.enqueue(l0, cid);
                }
                if since_restart >= restart_lim {
                    since_restart = 0;
                    restart_lim = (restart_lim * 3) / 2;
                    self.backtrack(0);
                }
            } else {
                let Some(v) = self.pick_branch_var() else {
                    return None; // SAT!
                };
                self.trail_lim.push(self.trail.len());
                self.enqueue(-(v as i32), usize::MAX);
            }
        }
    }
}

// ============================================================================
// 3. Top-Level Integration with `omega` (Untraced & Traced)
// ============================================================================

fn is_bit_atom(a: &Atom) -> bool {
    matches!(
        a,
        Atom::BitAnd { .. }
            | Atom::BitOr { .. }
            | Atom::BitXor { .. }
            | Atom::Shl { .. }
            | Atom::Shr { .. }
    )
}

fn is_bv_op_atom(a: &Atom) -> bool {
    match a {
        Atom::BitAnd { .. }
        | Atom::BitOr { .. }
        | Atom::BitXor { .. }
        | Atom::Shl { .. }
        | Atom::Shr { .. } => true,
        Atom::DivConst { denom, .. } | Atom::ModConst { denom, .. } => {
            denom.to_u128().is_some_and(|u| u > 0 && u.is_power_of_two())
        }
        _ => false,
    }
}

/// Collect leaf atoms, `Shl` shift expressions, and nested sub-expressions with negative terms.
fn collect_bv_reqs_lin(
    lin: &LinExpr,
    is_top_level: bool,
    leaves: &mut BTreeSet<Atom>,
    shl_shifts: &mut BTreeSet<LinExpr>,
    neg_subexprs: &mut BTreeSet<LinExpr>,
) {
    if !is_top_level {
        let has_neg = lin.constant.is_neg() || lin.coeffs.values().any(|c| c.is_neg());
        if has_neg {
            neg_subexprs.insert(lin.clone());
        }
    }
    for atom in lin.coeffs.keys() {
        collect_bv_reqs_atom(atom, leaves, shl_shifts, neg_subexprs);
    }
}

fn collect_bv_reqs_atom(
    atom: &Atom,
    leaves: &mut BTreeSet<Atom>,
    shl_shifts: &mut BTreeSet<LinExpr>,
    neg_subexprs: &mut BTreeSet<LinExpr>,
) {
    match atom {
        Atom::BitAnd { lhs_lin, rhs_lin }
        | Atom::BitOr { lhs_lin, rhs_lin }
        | Atom::BitXor { lhs_lin, rhs_lin } => {
            collect_bv_reqs_lin(lhs_lin, false, leaves, shl_shifts, neg_subexprs);
            collect_bv_reqs_lin(rhs_lin, false, leaves, shl_shifts, neg_subexprs);
        }
        Atom::Shr { lhs_lin, shift_lin } => {
            collect_bv_reqs_lin(lhs_lin, false, leaves, shl_shifts, neg_subexprs);
            collect_bv_reqs_lin(shift_lin, false, leaves, shl_shifts, neg_subexprs);
        }
        Atom::Shl { lhs_lin, shift_lin } => {
            shl_shifts.insert(shift_lin.clone());
            collect_bv_reqs_lin(lhs_lin, false, leaves, shl_shifts, neg_subexprs);
            collect_bv_reqs_lin(shift_lin, false, leaves, shl_shifts, neg_subexprs);
        }
        Atom::DivConst { num_lin, denom } | Atom::ModConst { num_lin, denom }
            if denom.to_u128().is_some_and(|u| u > 0 && u.is_power_of_two()) =>
        {
            collect_bv_reqs_lin(num_lin, false, leaves, shl_shifts, neg_subexprs);
        }
        other => {
            leaves.insert(other.clone());
        }
    }
}

fn lin_has_bit_atom(lin: &LinExpr) -> bool {
    let mut atoms = BTreeSet::new();
    collect_atoms_in_lin(lin, &mut atoms);
    atoms.iter().any(is_bit_atom)
}

/// Find the smallest bit-width `w in 1..=32` such that `proves_le(expr, 2^w - 1)` holds.
fn find_tight_bit_width<F, P>(expr: &LinExpr, mut prove_le: F) -> Option<(u32, P)>
where
    F: FnMut(&LinExpr, &LinExpr) -> Option<P>,
{
    // First check upper bound `2^32 - 1` (fast rejection for u64 / unbounded vars)
    let u32_max = LinExpr::from_const((1i128 << MAX_BV_LEAF_BITS) - 1);
    let mut best_p = prove_le(expr, &u32_max)?;
    let mut best_w = MAX_BV_LEAF_BITS;
    // Try standard tighter widths descending: 16, 8, 5, 4, 3, 2, 1
    for &w in &[16u32, 8, 5, 4, 3, 2, 1] {
        let ub = LinExpr::from_const((1i128 << w) - 1);
        if let Some(p) = prove_le(expr, &ub) {
            best_w = w;
            best_p = p;
        } else {
            break;
        }
    }
    Some((best_w, best_p))
}

fn find_tight_shl_bound<F, P>(expr: &LinExpr, mut prove_le: F) -> Option<(u32, P)>
where
    F: FnMut(&LinExpr, &LinExpr) -> Option<P>,
{
    if let Some(c) = expr.is_const_i128() {
        if (0..=MAX_SHL_BOUND as i128).contains(&c) {
            let p = prove_le(expr, &LinExpr::from_const(c))?;
            return Some((c as u32, p));
        }
        return None;
    }
    let top = LinExpr::from_const(MAX_SHL_BOUND as i128);
    let mut best_p = prove_le(expr, &top)?;
    let mut best_s = MAX_SHL_BOUND;
    for &cand in &[31u32, 16, 15, 8, 7, 4, 3, 2, 1, 0] {
        if let Some(p) = prove_le(expr, &LinExpr::from_const(cand as i128)) {
            best_s = cand;
            best_p = p;
        }
    }
    Some((best_s, best_p))
}

/// Attempt to refute `facts ∧ nes` using exact bit-blasting + CDCL + RUP (generic over LIA prover).
pub(crate) fn try_refute_bv_generic<FLe, P>(
    facts: &[(bool, LinExpr)],
    nes: &[(Term, Term)],
    mut prove_le: FLe,
) -> Option<BvRupCertRaw<P>>
where
    FLe: FnMut(&LinExpr, &LinExpr) -> Option<P>,
{
    // Quick exit: only activate when at least one bitwise/shift atom exists!
    let mut seed_atoms: BTreeSet<Atom> = BTreeSet::new();
    let mut has_any_bit = false;
    for (_, f) in facts {
        if lin_has_bit_atom(f) {
            has_any_bit = true;
            collect_atoms_in_lin(f, &mut seed_atoms);
        }
    }
    for (x, y) in nes {
        let d = term_to_lin(x).sub(&term_to_lin(y));
        if lin_has_bit_atom(&d) {
            has_any_bit = true;
            collect_atoms_in_lin(&d, &mut seed_atoms);
        }
    }
    if !has_any_bit {
        return None;
    }

    // Collect connected component of facts & nes sharing any atom with bitwise/shift expressions
    let mut active_atoms: BTreeSet<Atom> = seed_atoms;
    let mut fact_used = vec![false; facts.len()];
    let mut ne_used = vec![false; nes.len()];

    loop {
        let mut grew = false;
        for (i, (_, f)) in facts.iter().enumerate() {
            if fact_used[i] {
                continue;
            }
            let mut fa = BTreeSet::new();
            collect_atoms_in_lin(f, &mut fa);
            if fa.iter().any(|a| active_atoms.contains(a)) {
                // Only include facts whose leaf atoms are plausible (skip huge unrelated ones)
                fact_used[i] = true;
                for a in fa {
                    if active_atoms.insert(a) {
                        grew = true;
                    }
                }
            }
        }
        for (i, (x, y)) in nes.iter().enumerate() {
            if ne_used[i] {
                continue;
            }
            let d = term_to_lin(x).sub(&term_to_lin(y));
            let mut fa = BTreeSet::new();
            collect_atoms_in_lin(&d, &mut fa);
            if fa.iter().any(|a| active_atoms.contains(a)) {
                ne_used[i] = true;
                for a in fa {
                    if active_atoms.insert(a) {
                        grew = true;
                    }
                }
            }
        }
        if !grew {
            break;
        }
    }

    // Filter out facts/nes whose leaf atoms cannot be bounded in `[0, 2^32 - 1]` or whose `Shl`
    // shifts cannot be bounded in `[0, 32]`, or whose nested negative subexprs aren't `>= 0`.
    let zero = LinExpr::zero();
    let mut valid_fact_idxs = Vec::new();
    let mut valid_ne_idxs = Vec::new();

    // Pre-check candidate facts/nes individually so an unrelated u64 fact in the same component
    // (like `y_u64 >= x_u8`) doesn't poison the entire component!
    let mut bound_cache: BTreeMap<Atom, Option<u32>> = BTreeMap::new();
    let mut shl_cache: BTreeMap<LinExpr, Option<u32>> = BTreeMap::new();
    let mut nn_cache: BTreeMap<LinExpr, bool> = BTreeMap::new();

    let mut check_lin_encodable = |lin: &LinExpr, is_top: bool| -> bool {
        let mut leaves = BTreeSet::new();
        let mut shls = BTreeSet::new();
        let mut negs = BTreeSet::new();
        collect_bv_reqs_lin(lin, is_top, &mut leaves, &mut shls, &mut negs);
        for leaf in leaves {
            let ok = *bound_cache.entry(leaf.clone()).or_insert_with(|| {
                if is_bv_op_atom(&leaf) {
                    return None;
                }
                let ll = LinExpr::from_atom(leaf);
                prove_le(&zero, &ll)?;
                find_tight_bit_width(&ll, |a, b| prove_le(a, b)).map(|(w, _)| w)
            });
            if ok.is_none() {
                return false;
            }
        }
        for sh in shls {
            let ok = *shl_cache.entry(sh.clone()).or_insert_with(|| {
                prove_le(&zero, &sh)?;
                find_tight_shl_bound(&sh, |a, b| prove_le(a, b)).map(|(s, _)| s)
            });
            if ok.is_none() {
                return false;
            }
        }
        for ne in negs {
            let ok = *nn_cache.entry(ne.clone()).or_insert_with(|| prove_le(&zero, &ne).is_some());
            if !ok {
                return false;
            }
        }
        true
    };

    for (i, (_, f)) in facts.iter().enumerate() {
        if fact_used[i] && check_lin_encodable(f, true) {
            valid_fact_idxs.push(i);
        }
    }
    for (i, (x, y)) in nes.iter().enumerate() {
        if ne_used[i] {
            let d = term_to_lin(x).sub(&term_to_lin(y));
            if check_lin_encodable(&d, true) {
                valid_ne_idxs.push(i);
            }
        }
    }
    if valid_fact_idxs.is_empty() && valid_ne_idxs.is_empty() {
        return None;
    }

    // Collect final required leaves, shl_shifts, and nonneg_subexprs from valid facts & nes
    let mut final_leaves = BTreeSet::new();
    let mut final_shls = BTreeSet::new();
    let mut final_negs = BTreeSet::new();
    for &i in &valid_fact_idxs {
        collect_bv_reqs_lin(&facts[i].1, true, &mut final_leaves, &mut final_shls, &mut final_negs);
    }
    for &i in &valid_ne_idxs {
        let d = term_to_lin(&nes[i].0).sub(&term_to_lin(&nes[i].1));
        collect_bv_reqs_lin(&d, true, &mut final_leaves, &mut final_shls, &mut final_negs);
    }

    // Build explicit proof witnesses for var_bounds, shl_bounds, nonneg_subexprs
    let mut enc = BvEncoder::new();
    let mut var_bounds = Vec::with_capacity(final_leaves.len());
    for leaf in final_leaves {
        let ll = LinExpr::from_atom(leaf.clone());
        let lo_p = prove_le(&zero, &ll)?;
        let (w, hi_p) = find_tight_bit_width(&ll, |a, b| prove_le(a, b))?;
        let mut bits = Vec::with_capacity(w as usize);
        for _ in 0..w {
            bits.push(enc.fresh_var());
        }
        if enc.aborted {
            return None;
        }
        enc.atom_bits.insert(leaf.clone(), bits);
        var_bounds.push((atom_to_term(&leaf), w, lo_p, hi_p));
    }

    let mut nonneg_subexprs = Vec::with_capacity(final_negs.len());
    for neg in final_negs {
        let nn_p = prove_le(&zero, &neg)?;
        enc.nonneg_allowed.insert(neg.clone());
        nonneg_subexprs.push((lin_to_term(&neg), nn_p));
    }

    let mut shl_bounds = Vec::with_capacity(final_shls.len());
    for sh in final_shls {
        let lo_p = prove_le(&zero, &sh)?;
        let (s_max, hi_p) = find_tight_shl_bound(&sh, |a, b| prove_le(a, b))?;
        enc.shl_ub.insert(sh.clone(), s_max);
        shl_bounds.push((lin_to_term(&sh), s_max, lo_p, hi_p));
    }

    // Assert every `s <= s_max` in exact `shl_bounds` order for soundness of bounded barrel left-shifter!
    for (sh_term, s_max, _, _) in &shl_bounds {
        let sh_lin = term_to_lin(sh_term);
        let sbv = enc.enc_lin_nonneg(&sh_lin).ok()?;
        let ubv = BvEncoder::bv_const(*s_max as u128);
        enc.assert_le(&sbv, &ubv);
    }

    // Encode all selected facts & nes
    for &i in &valid_fact_idxs {
        let (is_eq, ref lin) = facts[i];
        let (pos, neg) = enc.enc_lin_split(lin).ok()?;
        if is_eq {
            enc.assert_eq(&pos, &neg);
        } else {
            enc.assert_le(&pos, &neg);
        }
    }
    for &i in &valid_ne_idxs {
        let d = term_to_lin(&nes[i].0).sub(&term_to_lin(&nes[i].1));
        let (pos, neg) = enc.enc_lin_split(&d).ok()?;
        enc.assert_ne(&pos, &neg);
    }
    if enc.aborted {
        return None;
    }

    let solver = CdclSolver::new(enc.num_vars);
    let rup_clauses = solver.solve_unsat(&enc.clauses)?;
    Some(BvRupCertRaw {
        var_bounds,
        shl_bounds,
        nonneg_subexprs,
        fact_idxs: valid_fact_idxs,
        ne_idxs: valid_ne_idxs,
        rup_clauses,
    })
}

pub(crate) struct BvRupCertRaw<P> {
    pub(crate) var_bounds: Vec<(Term, u32, P, P)>,
    pub(crate) shl_bounds: Vec<(Term, u32, P, P)>,
    pub(crate) nonneg_subexprs: Vec<(Term, P)>,
    pub(crate) fact_idxs: Vec<usize>,
    pub(crate) ne_idxs: Vec<usize>,
    pub(crate) rup_clauses: Vec<Vec<i32>>,
}

impl BvRupCertRaw<LiaProof> {
    pub(crate) fn into_cert(self) -> BvRupCert {
        BvRupCert {
            var_bounds: self.var_bounds,
            shl_bounds: self.shl_bounds,
            nonneg_subexprs: self.nonneg_subexprs,
            fact_idxs: self.fact_idxs,
            ne_idxs: self.ne_idxs,
            rup_clauses: self.rup_clauses,
        }
    }
}
