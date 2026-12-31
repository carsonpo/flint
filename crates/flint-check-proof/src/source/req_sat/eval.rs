use super::MAX_FORALL_EVAL_SPAN;
use crate::{BigInt, BinOp, CmpOp, Formula, Term};
use std::collections::BTreeMap;

// ─── Part 2: Independent Exact BigInt Constructive Model Finder ──────────────────────

#[derive(Clone, Default)]
pub(super) struct BigModel {
    pub(super) vars: BTreeMap<String, BigInt>,
    pub(super) lens: BTreeMap<String, BigInt>,
    pub(super) arr_defaults: BTreeMap<String, BigInt>,
    pub(super) arr_overrides: BTreeMap<String, BTreeMap<BigInt, BigInt>>,
}

impl BigModel {
    fn select(&self, arr: &str, idx: &BigInt) -> BigInt {
        if let Some(ov) = self.arr_overrides.get(arr) {
            if let Some(v) = ov.get(idx) {
                return v.clone();
            }
        }
        self.arr_defaults.get(arr).cloned().unwrap_or_else(BigInt::zero)
    }

    pub(super) fn is_const_array(&self, arr: &str) -> bool {
        self.arr_overrides.get(arr).is_none_or(|m| m.is_empty())
    }
}

pub(super) fn eval_term_big(m: &BigModel, t: &Term, env: &BTreeMap<String, BigInt>) -> Option<BigInt> {
    match t {
        Term::Int(v) => Some(v.clone()),
        Term::Var(n) => env.get(n).or_else(|| m.vars.get(n)).cloned(),
        Term::Len(a) => m.lens.get(a).cloned(),
        Term::Bin(op, a, b) => {
            let va = eval_term_big(m, a, env)?;
            let vb = eval_term_big(m, b, env)?;
            match op {
                BinOp::Add => Some(va.add(&vb)),
                BinOp::Sub => Some(va.sub(&vb)),
                BinOp::Mul => Some(va.mul(&vb)),
                BinOp::Div => if vb.is_pos() && !va.is_neg() { Some(va.div_rem_pos(&vb).0) } else { None },
                BinOp::Mod => if vb.is_pos() && !va.is_neg() { Some(va.div_rem_pos(&vb).1) } else { None },
                BinOp::BitAnd => if !va.is_neg() && !vb.is_neg() { Some(va.bitand_nn(&vb)) } else { None },
                BinOp::BitOr => if !va.is_neg() && !vb.is_neg() { Some(va.bitor_nn(&vb)) } else { None },
                BinOp::BitXor => if !va.is_neg() && !vb.is_neg() { Some(va.bitxor_nn(&vb)) } else { None },
                BinOp::Shl => if !va.is_neg() { vb.to_i128().filter(|&k| (0..=63).contains(&k)).map(|k| va.shl_nn(k as u32)) } else { None },
                BinOp::Shr => if !va.is_neg() { vb.to_i128().filter(|&k| (0..=63).contains(&k)).map(|k| va.shr_nn(k as u32)) } else { None },
            }
        }
        Term::Select(arr, idx) => {
            let iv = eval_term_big(m, idx, env)?;
            Some(m.select(arr, &iv))
        }
        Term::Ite(c, tt, et) => match eval_formula_big(m, c, env)? {
            true => eval_term_big(m, tt, env),
            false => eval_term_big(m, et, env),
        },
        Term::RangeCount(arr, needle, lo, hi) => {
            let nv = eval_term_big(m, needle, env)?;
            let lv = eval_term_big(m, lo, env)?;
            let hv = eval_term_big(m, hi, env)?;
            if lv >= hv {
                return Some(BigInt::zero());
            }
            let span = hv.sub(&lv).to_i128()?;
            if span > MAX_FORALL_EVAL_SPAN {
                return None;
            }
            let one = BigInt::one();
            let mut cnt = BigInt::zero();
            let mut k = lv;
            while k < hv {
                if m.select(arr, &k) == nv {
                    cnt = cnt.add(&one);
                }
                k = k.add(&one);
            }
            Some(cnt)
        }
        Term::RangeProd(arr, lo, hi) => {
            let lv = eval_term_big(m, lo, env)?;
            let hv = eval_term_big(m, hi, env)?;
            if lv >= hv {
                return Some(BigInt::one());
            }
            let span = hv.sub(&lv).to_i128()?;
            if span > 64 {
                return None;
            }
            let one = BigInt::one();
            let mut acc = BigInt::one();
            let mut k = lv;
            while k < hv {
                acc = acc.mul(&m.select(arr, &k));
                k = k.add(&one);
            }
            Some(acc)
        }
        Term::Uninterp(_, _) => None,
    }
}

fn eval_forall_const_array_big(
    m: &BigModel,
    var: &str,
    body: &Formula,
    env: &BTreeMap<String, BigInt>,
) -> Option<bool> {
    fn fold_t(m: &BigModel, var: &str, t: &Term) -> Option<Term> {
        match t {
            Term::Int(v) => Some(Term::Int(v.clone())),
            Term::Var(n) => if n == var { None } else { Some(Term::Var(n.clone())) },
            Term::Len(a) => Some(Term::Len(a.clone())),
            Term::Bin(op, a, b) => Some(Term::Bin(*op, Box::new(fold_t(m, var, a)?), Box::new(fold_t(m, var, b)?))),
            Term::Select(arr, idx) => {
                if m.is_const_array(arr) {
                    Some(Term::Int(m.arr_defaults.get(arr).cloned().unwrap_or_else(BigInt::zero)))
                } else {
                    Some(Term::Select(arr.clone(), Box::new(fold_t(m, var, idx)?)))
                }
            }
            Term::Ite(c, tt, et) => Some(Term::Ite(
                Box::new(fold_f(m, var, c)?),
                Box::new(fold_t(m, var, tt)?),
                Box::new(fold_t(m, var, et)?),
            )),
            Term::RangeCount(_, _, _, _) | Term::RangeProd(_, _, _) | Term::Uninterp(_, _) => None,
        }
    }
    fn fold_f(m: &BigModel, var: &str, f: &Formula) -> Option<Formula> {
        match f {
            Formula::True => Some(Formula::True),
            Formula::False => Some(Formula::False),
            Formula::Cmp(op, a, b) => Some(Formula::Cmp(*op, fold_t(m, var, a)?, fold_t(m, var, b)?)),
            Formula::Not(x) => Some(Formula::Not(Box::new(fold_f(m, var, x)?))),
            Formula::And(fs) => Some(Formula::And(
                fs.iter().map(|x| fold_f(m, var, x)).collect::<Option<Vec<_>>>()?,
            )),
            Formula::Or(fs) => Some(Formula::Or(
                fs.iter().map(|x| fold_f(m, var, x)).collect::<Option<Vec<_>>>()?,
            )),
            Formula::Implies(a, b) => Some(Formula::Implies(
                Box::new(fold_f(m, var, a)?),
                Box::new(fold_f(m, var, b)?),
            )),
            Formula::Forall { var: bv, lo, hi, body: inner } => {
                if bv == var {
                    Some(Formula::Forall {
                        var: bv.clone(),
                        lo: fold_t(m, var, lo)?,
                        hi: fold_t(m, var, hi)?,
                        body: inner.clone(),
                    })
                } else {
                    Some(Formula::Forall {
                        var: bv.clone(),
                        lo: fold_t(m, var, lo)?,
                        hi: fold_t(m, var, hi)?,
                        body: Box::new(fold_f(m, var, inner)?),
                    })
                }
            }
            Formula::Exists { var: bv, lo, hi, body: inner } => {
                if bv == var {
                    Some(Formula::Exists {
                        var: bv.clone(),
                        lo: fold_t(m, var, lo)?,
                        hi: fold_t(m, var, hi)?,
                        body: inner.clone(),
                    })
                } else {
                    Some(Formula::Exists {
                        var: bv.clone(),
                        lo: fold_t(m, var, lo)?,
                        hi: fold_t(m, var, hi)?,
                        body: Box::new(fold_f(m, var, inner)?),
                    })
                }
            }
        }
    }
    let folded = fold_f(m, var, body)?;
    eval_formula_big(m, &folded, env)
}

pub(super) fn eval_formula_big(m: &BigModel, f: &Formula, env: &BTreeMap<String, BigInt>) -> Option<bool> {
    match f {
        Formula::True => Some(true),
        Formula::False => Some(false),
        Formula::Cmp(op, a, b) => {
            let va = eval_term_big(m, a, env)?;
            let vb = eval_term_big(m, b, env)?;
            Some(match op {
                CmpOp::Eq => va == vb,
                CmpOp::Ne => va != vb,
                CmpOp::Lt => va < vb,
                CmpOp::Le => va <= vb,
                CmpOp::Gt => va > vb,
                CmpOp::Ge => va >= vb,
            })
        }
        Formula::Not(x) => eval_formula_big(m, x, env).map(|b| !b),
        Formula::And(fs) => {
            let mut all_t = true;
            for x in fs {
                match eval_formula_big(m, x, env) {
                    Some(false) => return Some(false),
                    Some(true) => {}
                    None => all_t = false,
                }
            }
            if all_t { Some(true) } else { None }
        }
        Formula::Or(fs) => {
            let mut all_f = true;
            for x in fs {
                match eval_formula_big(m, x, env) {
                    Some(true) => return Some(true),
                    Some(false) => {}
                    None => all_f = false,
                }
            }
            if all_f { Some(false) } else { None }
        }
        Formula::Implies(a, b) => match eval_formula_big(m, a, env) {
            Some(false) => Some(true),
            Some(true) => eval_formula_big(m, b, env),
            None => match eval_formula_big(m, b, env) {
                Some(true) => Some(true),
                _ => None,
            },
        },
        Formula::Forall { var, lo, hi, body } => {
            let lv = eval_term_big(m, lo, env)?;
            let hv = eval_term_big(m, hi, env)?;
            if lv >= hv {
                return Some(true);
            }
            let span = hv.sub(&lv).to_i128();
            if span.is_some_and(|s| s <= MAX_FORALL_EVAL_SPAN) {
                let mut inner_env = env.clone();
                let one = BigInt::one();
                let mut k = lv;
                while k < hv {
                    inner_env.insert(var.clone(), k.clone());
                    match eval_formula_big(m, body, &inner_env) {
                        Some(true) => {}
                        Some(false) => return Some(false),
                        None => return None,
                    }
                    k = k.add(&one);
                }
                Some(true)
            } else {
                match eval_forall_const_array_big(m, var, body, env) {
                    Some(true) => Some(true),
                    _ => None,
                }
            }
        }
        Formula::Exists { var, lo, hi, body } => {
            let lv = eval_term_big(m, lo, env)?;
            let hv = eval_term_big(m, hi, env)?;
            if lv >= hv {
                return Some(false);
            }
            let mut inner_env = env.clone();
            for cand in m.vars.values() {
                if cand >= &lv && cand < &hv {
                    inner_env.insert(var.clone(), cand.clone());
                    if eval_formula_big(m, body, &inner_env) == Some(true) {
                        return Some(true);
                    }
                }
            }
            let span = hv.sub(&lv).to_i128();
            if span.is_some_and(|s| s <= MAX_FORALL_EVAL_SPAN) {
                let mut saw_none = false;
                let one = BigInt::one();
                let mut k = lv;
                while k < hv {
                    inner_env.insert(var.clone(), k.clone());
                    match eval_formula_big(m, body, &inner_env) {
                        Some(true) => return Some(true),
                        Some(false) => {}
                        None => saw_none = true,
                    }
                    k = k.add(&one);
                }
                if saw_none { None } else { Some(false) }
            } else {
                let one = BigInt::one();
                for cand in [lv, hv.sub(&one)] {
                    inner_env.insert(var.clone(), cand);
                    if eval_formula_big(m, body, &inner_env) == Some(true) {
                        return Some(true);
                    }
                }
                None
            }
        }
    }
}

pub(super) fn verify_big_model(
    m: &BigModel,
    all_hyps: &[Formula],
    arr_bounds: &BTreeMap<String, (BigInt, BigInt)>,
) -> bool {
    for lv in m.lens.values() {
        if lv.is_neg() {
            return false;
        }
    }
    for (arr, (lo, hi)) in arr_bounds {
        let def = m.arr_defaults.get(arr).cloned().unwrap_or_else(BigInt::zero);
        if &def < lo || &def > hi {
            return false;
        }
        if let Some(ov) = m.arr_overrides.get(arr) {
            for v in ov.values() {
                if v < lo || v > hi {
                    return false;
                }
            }
        }
    }
    let env = BTreeMap::new();
    for h in all_hyps {
        if eval_formula_big(m, h, &env) != Some(true) {
            return false;
        }
    }
    true
}

