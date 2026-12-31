use super::MAX_FORALL_EVAL_SPAN;
use crate::bigint::BigInt;
use crate::logic::{Formula, Term};
use std::collections::BTreeMap;

// ─── Concrete Model & Exact 3-Valued Evaluator ───────────────────────────────────────

#[derive(Debug, Clone, Default)]
pub(super) struct Model {
    pub(super) vars: BTreeMap<String, BigInt>,
    pub(super) lens: BTreeMap<String, BigInt>,
    pub(super) arr_defaults: BTreeMap<String, BigInt>,
    pub(super) arr_overrides: BTreeMap<String, BTreeMap<BigInt, BigInt>>,
}

impl Model {
    fn select(&self, arr: &str, idx: &BigInt) -> BigInt {
        if let Some(m) = self.arr_overrides.get(arr) {
            if let Some(v) = m.get(idx) {
                return v.clone();
            }
        }
        self.arr_defaults.get(arr).cloned().unwrap_or_else(BigInt::zero)
    }

    pub(super) fn is_const_array(&self, arr: &str) -> bool {
        self.arr_overrides.get(arr).is_none_or(|m| m.is_empty())
    }
}

pub(super) fn eval_term(m: &Model, t: &Term, env: &BTreeMap<String, BigInt>) -> Option<BigInt> {
    match t {
        Term::Int(v) => Some(v.clone()),
        Term::Var(n) => env.get(n).or_else(|| m.vars.get(n)).cloned(),
        Term::Len(arr) => m.lens.get(arr).cloned(),
        Term::Add(a, b) => Some(eval_term(m, a, env)?.add(&eval_term(m, b, env)?)),
        Term::Sub(a, b) => Some(eval_term(m, a, env)?.sub(&eval_term(m, b, env)?)),
        Term::Mul(a, b) => {
            let va = eval_term(m, a, env)?;
            let vb = eval_term(m, b, env)?;
            if va.bit_len() + vb.bit_len() > 512 {
                return None;
            }
            Some(va.mul(&vb))
        }
        Term::Div(a, b) => {
            let va = eval_term(m, a, env)?;
            let vb = eval_term(m, b, env)?;
            if vb.is_pos() && !va.is_neg() { Some(va.div_floor_pos(&vb)) } else { None }
        }
        Term::Mod(a, b) => {
            let va = eval_term(m, a, env)?;
            let vb = eval_term(m, b, env)?;
            if vb.is_pos() && !va.is_neg() { Some(va.div_rem_pos(&vb).1) } else { None }
        }
        Term::BitAnd(a, b) => {
            let va = eval_term(m, a, env)?;
            let vb = eval_term(m, b, env)?;
            if !va.is_neg() && !vb.is_neg() { Some(va.bitand_nn(&vb)) } else { None }
        }
        Term::BitOr(a, b) => {
            let va = eval_term(m, a, env)?;
            let vb = eval_term(m, b, env)?;
            if !va.is_neg() && !vb.is_neg() { Some(va.bitor_nn(&vb)) } else { None }
        }
        Term::BitXor(a, b) => {
            let va = eval_term(m, a, env)?;
            let vb = eval_term(m, b, env)?;
            if !va.is_neg() && !vb.is_neg() { Some(va.bitxor_nn(&vb)) } else { None }
        }
        Term::Shl(a, b) => {
            let va = eval_term(m, a, env)?;
            let vb = eval_term(m, b, env)?.to_u32()?;
            if !va.is_neg() && vb <= 127 && va.bit_len() + (vb as usize) <= 512 {
                Some(va.shl_nn(vb))
            } else {
                None
            }
        }
        Term::Shr(a, b) => {
            let va = eval_term(m, a, env)?;
            let vb = eval_term(m, b, env)?.to_u32()?;
            if !va.is_neg() && vb <= 127 { Some(va.shr_nn(vb)) } else { None }
        }
        Term::Select { arr, idx } => {
            let iv = eval_term(m, idx, env)?;
            Some(m.select(arr, &iv))
        }
        Term::Ite { cond, then_t, else_t } => match eval_formula(m, cond, env)? {
            true => eval_term(m, then_t, env),
            false => eval_term(m, else_t, env),
        },
        Term::RangeCount { arr, needle, lo, hi } => {
            let nv = eval_term(m, needle, env)?;
            let lv = eval_term(m, lo, env)?;
            let hv = eval_term(m, hi, env)?;
            if lv >= hv {
                return Some(BigInt::zero());
            }
            let span = hv.sub(&lv).to_i128()?;
            if span > MAX_FORALL_EVAL_SPAN {
                return None;
            }
            let mut cnt = 0i128;
            let one = BigInt::one();
            let mut k = lv;
            while k < hv {
                if m.select(arr, &k) == nv {
                    cnt += 1;
                }
                k = k.add(&one);
            }
            Some(BigInt::from_i128(cnt))
        }
        Term::RangeProd { arr, lo, hi } => {
            let lv = eval_term(m, lo, env)?;
            let hv = eval_term(m, hi, env)?;
            if lv >= hv {
                return Some(BigInt::one());
            }
            let span = hv.sub(&lv).to_i128()?;
            if span > 64 {
                return None;
            }
            let mut acc = BigInt::one();
            let one = BigInt::one();
            let mut k = lv;
            while k < hv {
                let sv = m.select(arr, &k);
                if acc.bit_len() + sv.bit_len() > 512 {
                    return None;
                }
                acc = acc.mul(&sv);
                k = k.add(&one);
            }
            Some(acc)
        }
        Term::Uninterp { .. } => None,
    }
}

/// Replace any `Select { arr, .. }` on a constant array (with zero overrides) by its constant
/// default value, then check if `var` still occurs free. If `var` is completely eliminated,
/// evaluating the simplified body once is 100% sound for ALL `var ∈ [lo, hi)`.
fn eval_forall_const_array(
    m: &Model,
    var: &str,
    body: &Formula,
    env: &BTreeMap<String, BigInt>,
) -> Option<bool> {
    fn const_fold_term(m: &Model, var: &str, t: &Term) -> Option<Term> {
        match t {
            Term::Int(v) => Some(Term::Int(v.clone())),
            Term::Var(n) => {
                if n == var { None } else { Some(Term::Var(n.clone())) }
            }
            Term::Len(a) => Some(Term::Len(a.clone())),
            Term::Add(a, b) => Some(Term::add(const_fold_term(m, var, a)?, const_fold_term(m, var, b)?)),
            Term::Sub(a, b) => Some(Term::sub(const_fold_term(m, var, a)?, const_fold_term(m, var, b)?)),
            Term::Mul(a, b) => Some(Term::mul(const_fold_term(m, var, a)?, const_fold_term(m, var, b)?)),
            Term::Div(a, b) => Some(Term::div(const_fold_term(m, var, a)?, const_fold_term(m, var, b)?)),
            Term::Mod(a, b) => Some(Term::rem(const_fold_term(m, var, a)?, const_fold_term(m, var, b)?)),
            Term::BitAnd(a, b) => Some(Term::bit_and(const_fold_term(m, var, a)?, const_fold_term(m, var, b)?)),
            Term::BitOr(a, b) => Some(Term::bit_or(const_fold_term(m, var, a)?, const_fold_term(m, var, b)?)),
            Term::BitXor(a, b) => Some(Term::bit_xor(const_fold_term(m, var, a)?, const_fold_term(m, var, b)?)),
            Term::Shl(a, b) => Some(Term::shl(const_fold_term(m, var, a)?, const_fold_term(m, var, b)?)),
            Term::Shr(a, b) => Some(Term::shr(const_fold_term(m, var, a)?, const_fold_term(m, var, b)?)),
            Term::Select { arr, idx } => {
                if m.is_const_array(arr) {
                    Some(Term::Int(m.arr_defaults.get(arr).cloned().unwrap_or_else(BigInt::zero)))
                } else {
                    Some(Term::Select {
                        arr: arr.clone(),
                        idx: Box::new(const_fold_term(m, var, idx)?),
                    })
                }
            }
            Term::Ite { cond, then_t, else_t } => Some(Term::ite(
                const_fold_formula(m, var, cond)?,
                const_fold_term(m, var, then_t)?,
                const_fold_term(m, var, else_t)?,
            )),
            Term::RangeCount { .. } | Term::RangeProd { .. } | Term::Uninterp { .. } => None,
        }
    }
    fn const_fold_formula(m: &Model, var: &str, f: &Formula) -> Option<Formula> {
        match f {
            Formula::True => Some(Formula::True),
            Formula::False => Some(Formula::False),
            Formula::Eq(a, b) => Some(Formula::Eq(const_fold_term(m, var, a)?, const_fold_term(m, var, b)?)),
            Formula::Ne(a, b) => Some(Formula::Ne(const_fold_term(m, var, a)?, const_fold_term(m, var, b)?)),
            Formula::Lt(a, b) => Some(Formula::Lt(const_fold_term(m, var, a)?, const_fold_term(m, var, b)?)),
            Formula::Le(a, b) => Some(Formula::Le(const_fold_term(m, var, a)?, const_fold_term(m, var, b)?)),
            Formula::Gt(a, b) => Some(Formula::Gt(const_fold_term(m, var, a)?, const_fold_term(m, var, b)?)),
            Formula::Ge(a, b) => Some(Formula::Ge(const_fold_term(m, var, a)?, const_fold_term(m, var, b)?)),
            Formula::Not(x) => Some(Formula::Not(Box::new(const_fold_formula(m, var, x)?))),
            Formula::And(fs) => {
                let mut out = Vec::with_capacity(fs.len());
                for x in fs {
                    out.push(const_fold_formula(m, var, x)?);
                }
                Some(Formula::And(out))
            }
            Formula::Or(fs) => {
                let mut out = Vec::with_capacity(fs.len());
                for x in fs {
                    out.push(const_fold_formula(m, var, x)?);
                }
                Some(Formula::Or(out))
            }
            Formula::Implies(a, b) => Some(Formula::Implies(
                Box::new(const_fold_formula(m, var, a)?),
                Box::new(const_fold_formula(m, var, b)?),
            )),
            Formula::Forall { var: bv, lo, hi, body: inner } => {
                if bv == var {
                    Some(Formula::Forall {
                        var: bv.clone(),
                        lo: const_fold_term(m, var, lo)?,
                        hi: const_fold_term(m, var, hi)?,
                        body: inner.clone(),
                    })
                } else {
                    Some(Formula::Forall {
                        var: bv.clone(),
                        lo: const_fold_term(m, var, lo)?,
                        hi: const_fold_term(m, var, hi)?,
                        body: Box::new(const_fold_formula(m, var, inner)?),
                    })
                }
            }
            Formula::Exists { var: bv, lo, hi, body: inner } => {
                if bv == var {
                    Some(Formula::Exists {
                        var: bv.clone(),
                        lo: const_fold_term(m, var, lo)?,
                        hi: const_fold_term(m, var, hi)?,
                        body: inner.clone(),
                    })
                } else {
                    Some(Formula::Exists {
                        var: bv.clone(),
                        lo: const_fold_term(m, var, lo)?,
                        hi: const_fold_term(m, var, hi)?,
                        body: Box::new(const_fold_formula(m, var, inner)?),
                    })
                }
            }
        }
    }
    let folded = const_fold_formula(m, var, body)?;
    eval_formula(m, &folded, env)
}

pub(super) fn eval_formula(m: &Model, f: &Formula, env: &BTreeMap<String, BigInt>) -> Option<bool> {
    match f {
        Formula::True => Some(true),
        Formula::False => Some(false),
        Formula::Eq(a, b) => Some(eval_term(m, a, env)? == eval_term(m, b, env)?),
        Formula::Ne(a, b) => Some(eval_term(m, a, env)? != eval_term(m, b, env)?),
        Formula::Lt(a, b) => Some(eval_term(m, a, env)? < eval_term(m, b, env)?),
        Formula::Le(a, b) => Some(eval_term(m, a, env)? <= eval_term(m, b, env)?),
        Formula::Gt(a, b) => Some(eval_term(m, a, env)? > eval_term(m, b, env)?),
        Formula::Ge(a, b) => Some(eval_term(m, a, env)? >= eval_term(m, b, env)?),
        Formula::Not(x) => eval_formula(m, x, env).map(|b| !b),
        Formula::And(fs) => {
            let mut all_true = true;
            for x in fs {
                match eval_formula(m, x, env) {
                    Some(false) => return Some(false),
                    Some(true) => {}
                    None => all_true = false,
                }
            }
            if all_true { Some(true) } else { None }
        }
        Formula::Or(fs) => {
            let mut all_false = true;
            for x in fs {
                match eval_formula(m, x, env) {
                    Some(true) => return Some(true),
                    Some(false) => {}
                    None => all_false = false,
                }
            }
            if all_false { Some(false) } else { None }
        }
        Formula::Implies(a, b) => match eval_formula(m, a, env) {
            Some(false) => Some(true),
            Some(true) => eval_formula(m, b, env),
            None => match eval_formula(m, b, env) {
                Some(true) => Some(true),
                _ => None,
            },
        },
        Formula::Forall { var, lo, hi, body } => {
            let lv = eval_term(m, lo, env)?;
            let hv = eval_term(m, hi, env)?;
            if lv >= hv {
                return Some(true);
            }
            let span = hv.sub(&lv);
            if span.to_i128().is_some_and(|s| s <= MAX_FORALL_EVAL_SPAN) {
                let mut inner_env = env.clone();
                let one = BigInt::one();
                let mut k = lv;
                while k < hv {
                    inner_env.insert(var.clone(), k.clone());
                    match eval_formula(m, body, &inner_env) {
                        Some(true) => {}
                        Some(false) => return Some(false),
                        None => return None,
                    }
                    k = k.add(&one);
                }
                Some(true)
            } else {
                match eval_forall_const_array(m, var, body, env) {
                    Some(true) => Some(true),
                    _ => None,
                }
            }
        }
        Formula::Exists { var, lo, hi, body } => {
            let lv = eval_term(m, lo, env)?;
            let hv = eval_term(m, hi, env)?;
            if lv >= hv {
                return Some(false);
            }
            // Fast O(1) witness check: try any integer value already in the concrete model (e.g. Skolem var).
            let mut inner_env = env.clone();
            for cand in m.vars.values() {
                if cand >= &lv && cand < &hv {
                    inner_env.insert(var.clone(), cand.clone());
                    if eval_formula(m, body, &inner_env) == Some(true) {
                        return Some(true);
                    }
                }
            }
            let span = hv.sub(&lv);
            if span.to_i128().is_some_and(|s| s <= MAX_FORALL_EVAL_SPAN) {
                let mut saw_none = false;
                let one = BigInt::one();
                let mut k = lv;
                while k < hv {
                    inner_env.insert(var.clone(), k.clone());
                    match eval_formula(m, body, &inner_env) {
                        Some(true) => return Some(true),
                        Some(false) => {}
                        None => saw_none = true,
                    }
                    k = k.add(&one);
                }
                if saw_none { None } else { Some(false) }
            } else {
                let hm1 = hv.sub(&BigInt::one());
                for cand in [lv, hm1] {
                    inner_env.insert(var.clone(), cand);
                    if eval_formula(m, body, &inner_env) == Some(true) {
                        return Some(true);
                    }
                }
                None
            }
        }
    }
}

pub(super) fn verify_model(
    m: &Model,
    all_hyps: &[Formula],
    arr_bounds: &BTreeMap<String, (BigInt, BigInt)>,
) -> bool {
    for lv in m.lens.values() {
        if lv.is_neg() {
            return false;
        }
    }
    let zero = BigInt::zero();
    for (arr, (lo, hi)) in arr_bounds {
        let def = m.arr_defaults.get(arr).unwrap_or(&zero);
        if def < lo || def > hi {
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
        if eval_formula(m, h, &env) != Some(true) {
            return false;
        }
    }
    true
}

