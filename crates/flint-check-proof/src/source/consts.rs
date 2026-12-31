//! Independent, fail-closed compile-time evaluator for scalar (`u8`..`u128`, `i8`..`i128`,
//! `usize`, `isize`, `bool`) top-level `const` declarations in `flint-check-proof`.
//!
//! Zero shared code with `flint-proof`. Any non-scalar, float, string, overflowing, cyclic,
//! ambiguous (`@cfg`), or unmodeled `const` expression fails closed (omitted from the const map).

use crate::{BigInt, CmpOp};
use std::collections::{BTreeMap, BTreeSet};

use super::ast::{AstBin, AstExpr, ConstVal, IntTy};

const MAX_CONST_EVAL_DEPTH: usize = 64;

#[derive(Clone, Debug)]
pub(super) struct RawConst {
    pub(super) ty: IntTy,
    pub(super) lo: BigInt,
    pub(super) hi: BigInt,
    pub(super) expr: AstExpr,
}

fn abs_big(v: &BigInt) -> BigInt {
    if v.is_neg() { v.neg_val() } else { v.clone() }
}

fn div_trunc_big(a: &BigInt, b: &BigInt) -> Option<BigInt> {
    if b.is_zero() {
        return None;
    }
    let am = abs_big(a);
    let bm = abs_big(b);
    let (q, _) = am.div_rem_pos(&bm);
    if a.is_neg() != b.is_neg() && !q.is_zero() {
        Some(q.neg_val())
    } else {
        Some(q)
    }
}

fn rem_trunc_big(a: &BigInt, b: &BigInt) -> Option<BigInt> {
    if b.is_zero() {
        return None;
    }
    let am = abs_big(a);
    let bm = abs_big(b);
    let (_, r) = am.div_rem_pos(&bm);
    if a.is_neg() && !r.is_zero() {
        Some(r.neg_val())
    } else {
        Some(r)
    }
}

fn to_u32_big(v: &BigInt) -> Option<u32> {
    let i = v.to_i128()?;
    u32::try_from(i).ok()
}

struct ConstEval<'a> {
    raw: &'a BTreeMap<String, RawConst>,
    cache: BTreeMap<String, Option<ConstVal>>,
    visiting: BTreeSet<String>,
}

impl<'a> ConstEval<'a> {
    fn resolve(&mut self, name: &str, depth: usize) -> Option<ConstVal> {
        if depth >= MAX_CONST_EVAL_DEPTH {
            return None;
        }
        if let Some(cached) = self.cache.get(name) {
            return cached.clone();
        }
        let rc = self.raw.get(name)?;
        if !self.visiting.insert(name.to_string()) {
            return None;
        }
        let res = self.eval_decl(rc, depth + 1);
        self.visiting.remove(name);
        self.cache.insert(name.to_string(), res.clone());
        res
    }

    fn eval_decl(&mut self, rc: &RawConst, depth: usize) -> Option<ConstVal> {
        let val = if rc.ty == IntTy::Bool {
            let b = self.eval_bool(&rc.expr, depth)?;
            if b { BigInt::one() } else { BigInt::zero() }
        } else {
            self.eval_int(&rc.expr, rc.ty, depth)?
        };
        if val < rc.lo || val > rc.hi {
            return None;
        }
        Some(ConstVal { ty: rc.ty, val })
    }

    fn infer_int_ty(&mut self, e: &AstExpr, depth: usize) -> Option<IntTy> {
        if depth >= MAX_CONST_EVAL_DEPTH {
            return None;
        }
        match e {
            AstExpr::Var(n) => self.resolve(n, depth + 1).map(|cv| cv.ty),
            AstExpr::Bool(_)
            | AstExpr::Not(_)
            | AstExpr::Cmp(..)
            | AstExpr::Logic { .. }
            | AstExpr::Implies(..) => Some(IntTy::Bool),
            AstExpr::Cast(_, ty_name) => IntTy::from_name(ty_name),
            AstExpr::Neg(x) => self.infer_int_ty(x, depth + 1),
            AstExpr::Byte(_) => Some(IntTy::U8),
            AstExpr::Bin(AstBin::Shl | AstBin::Shr, lhs, _) => self.infer_int_ty(lhs, depth + 1),
            AstExpr::Bin(_, lhs, rhs) => {
                match (self.infer_int_ty(lhs, depth + 1), self.infer_int_ty(rhs, depth + 1)) {
                    (Some(l), Some(r)) if (r.bits(), r.is_signed()) > (l.bits(), l.is_signed()) => Some(r),
                    (l, r) => l.or(r),
                }
            }
            AstExpr::If { then_b, else_b, .. } => then_b
                .tail
                .as_deref()
                .and_then(|t| self.infer_int_ty(t, depth + 1))
                .or_else(|| {
                    else_b
                        .as_ref()
                        .and_then(|eb| eb.tail.as_deref())
                        .and_then(|t| self.infer_int_ty(t, depth + 1))
                }),
            AstExpr::Block(b) if b.stmts.is_empty() => {
                b.tail.as_deref().and_then(|t| self.infer_int_ty(t, depth + 1))
            }
            _ => None,
        }
    }

    fn eval_bool(&mut self, e: &AstExpr, depth: usize) -> Option<bool> {
        if depth >= MAX_CONST_EVAL_DEPTH {
            return None;
        }
        match e {
            AstExpr::Bool(b) => Some(*b),
            AstExpr::Var(n) => {
                let cv = self.resolve(n, depth + 1)?;
                if cv.ty != IntTy::Bool {
                    return None;
                }
                Some(!cv.val.is_zero())
            }
            AstExpr::Not(x) => Some(!self.eval_bool(x, depth + 1)?),
            AstExpr::Logic { is_and: true, a, b } => {
                let l = self.eval_bool(a, depth + 1)?;
                let r = self.eval_bool(b, depth + 1)?;
                Some(l && r)
            }
            AstExpr::Logic { is_and: false, a, b } => {
                let l = self.eval_bool(a, depth + 1)?;
                let r = self.eval_bool(b, depth + 1)?;
                Some(l || r)
            }
            AstExpr::Implies(a, b) => {
                let l = self.eval_bool(a, depth + 1)?;
                let r = self.eval_bool(b, depth + 1)?;
                Some(!l || r)
            }
            AstExpr::Cmp(op, a, b) => {
                let lt = self.infer_int_ty(a, depth + 1);
                let rt = self.infer_int_ty(b, depth + 1);
                if matches!(op, CmpOp::Eq | CmpOp::Ne)
                    && (lt == Some(IntTy::Bool) || rt == Some(IntTy::Bool))
                {
                    let lb = self.eval_bool(a, depth + 1)?;
                    let rb = self.eval_bool(b, depth + 1)?;
                    return Some(if *op == CmpOp::Eq { lb == rb } else { lb != rb });
                }
                let cmp_ty = match lt.or(rt) {
                    Some(IntTy::Bool) => return None,
                    Some(t) => t,
                    None => IntTy::I128,
                };
                let lv = self.eval_int(a, cmp_ty, depth + 1)?;
                let rv = self.eval_int(b, cmp_ty, depth + 1)?;
                Some(match op {
                    CmpOp::Eq => lv == rv,
                    CmpOp::Ne => lv != rv,
                    CmpOp::Lt => lv < rv,
                    CmpOp::Le => lv <= rv,
                    CmpOp::Gt => lv > rv,
                    CmpOp::Ge => lv >= rv,
                })
            }
            AstExpr::If { cond, then_b, else_b } => {
                if !then_b.stmts.is_empty() {
                    return None;
                }
                let eb = else_b.as_ref()?;
                if !eb.stmts.is_empty() {
                    return None;
                }
                let c = self.eval_bool(cond, depth + 1)?;
                if c {
                    self.eval_bool(then_b.tail.as_deref()?, depth + 1)
                } else {
                    self.eval_bool(eb.tail.as_deref()?, depth + 1)
                }
            }
            AstExpr::Block(b) if b.stmts.is_empty() => {
                self.eval_bool(b.tail.as_deref()?, depth + 1)
            }
            _ => None,
        }
    }

    fn eval_int(&mut self, e: &AstExpr, ty: IntTy, depth: usize) -> Option<BigInt> {
        if depth >= MAX_CONST_EVAL_DEPTH || ty == IntTy::Bool {
            return None;
        }
        let (lo, hi) = ty.bounds();
        let bits = ty.bits();
        let mut operands: Vec<BigInt> = Vec::new();
        let mut operand = |v: BigInt| {
            operands.push(v.clone());
            v
        };
        let val = match e {
            AstExpr::Int(v) => v.clone(),
            AstExpr::Byte(b) => BigInt::from_i128(i128::from(*b)),
            AstExpr::Var(n) => {
                let cv = self.resolve(n, depth + 1)?;
                if cv.ty == IntTy::Bool {
                    return None;
                }
                cv.val
            }
            AstExpr::Neg(inner) => {
                if !ty.is_signed() {
                    return None;
                }
                match inner.as_ref() {
                    AstExpr::Int(v) => v.neg_val(),
                    _ => self.eval_int(inner, ty, depth + 1)?.neg_val(),
                }
            }
            AstExpr::Cast(inner, ty_name) => {
                let dst = IntTy::from_name(ty_name)?;
                if dst == IntTy::Bool {
                    return None;
                }
                let (dlo, dhi) = dst.bounds();
                let src_ty = self.infer_int_ty(inner, depth + 1);
                let v = if src_ty == Some(IntTy::Bool) {
                    if self.eval_bool(inner, depth + 1)? {
                        BigInt::one()
                    } else {
                        BigInt::zero()
                    }
                } else {
                    let eval_ty = src_ty.unwrap_or(dst);
                    self.eval_int(inner, eval_ty, depth + 1)?
                };
                if v < dlo || v > dhi {
                    return None;
                }
                v
            }
            AstExpr::Bin(op, lhs, rhs) => match op {
                AstBin::Add => {
                    let l = operand(self.eval_int(lhs, ty, depth + 1)?);
                    let r = operand(self.eval_int(rhs, ty, depth + 1)?);
                    l.add(&r)
                }
                AstBin::Sub => {
                    let l = operand(self.eval_int(lhs, ty, depth + 1)?);
                    let r = operand(self.eval_int(rhs, ty, depth + 1)?);
                    l.sub(&r)
                }
                AstBin::Mul => {
                    let l = operand(self.eval_int(lhs, ty, depth + 1)?);
                    let r = operand(self.eval_int(rhs, ty, depth + 1)?);
                    l.mul(&r)
                }
                AstBin::Div => {
                    let l = operand(self.eval_int(lhs, ty, depth + 1)?);
                    let r = operand(self.eval_int(rhs, ty, depth + 1)?);
                    div_trunc_big(&l, &r)?
                }
                AstBin::Mod => {
                    let l = operand(self.eval_int(lhs, ty, depth + 1)?);
                    let r = operand(self.eval_int(rhs, ty, depth + 1)?);
                    if ty.is_signed() && l == lo && r.to_i128() == Some(-1) {
                        return None;
                    }
                    rem_trunc_big(&l, &r)?
                }
                AstBin::Shl => {
                    let l = operand(self.eval_int(lhs, ty, depth + 1)?);
                    if l.is_neg() {
                        return None;
                    }
                    let sh_ty = match self.infer_int_ty(rhs, depth + 1) {
                        Some(IntTy::Bool) => return None,
                        Some(t) => t,
                        None => IntTy::U64,
                    };
                    let r = self.eval_int(rhs, sh_ty, depth + 1)?;
                    let k = to_u32_big(&r)?;
                    if k >= bits {
                        return None;
                    }
                    l.shl_nn(k)
                }
                AstBin::Shr => {
                    let l = operand(self.eval_int(lhs, ty, depth + 1)?);
                    if l.is_neg() {
                        return None;
                    }
                    let sh_ty = match self.infer_int_ty(rhs, depth + 1) {
                        Some(IntTy::Bool) => return None,
                        Some(t) => t,
                        None => IntTy::U64,
                    };
                    let r = self.eval_int(rhs, sh_ty, depth + 1)?;
                    let k = to_u32_big(&r)?;
                    if k >= bits {
                        return None;
                    }
                    l.shr_nn(k)
                }
                AstBin::BitAnd => {
                    let l = operand(self.eval_int(lhs, ty, depth + 1)?);
                    let r = operand(self.eval_int(rhs, ty, depth + 1)?);
                    if l.is_neg() || r.is_neg() {
                        return None;
                    }
                    l.bitand_nn(&r)
                }
                AstBin::BitOr => {
                    let l = operand(self.eval_int(lhs, ty, depth + 1)?);
                    let r = operand(self.eval_int(rhs, ty, depth + 1)?);
                    if l.is_neg() || r.is_neg() {
                        return None;
                    }
                    l.bitor_nn(&r)
                }
                AstBin::BitXor => {
                    let l = operand(self.eval_int(lhs, ty, depth + 1)?);
                    let r = operand(self.eval_int(rhs, ty, depth + 1)?);
                    if l.is_neg() || r.is_neg() {
                        return None;
                    }
                    l.bitxor_nn(&r)
                }
            },
            AstExpr::If { cond, then_b, else_b } => {
                if !then_b.stmts.is_empty() {
                    return None;
                }
                let eb = else_b.as_ref()?;
                if !eb.stmts.is_empty() {
                    return None;
                }
                let c = self.eval_bool(cond, depth + 1)?;
                if c {
                    self.eval_int(then_b.tail.as_deref()?, ty, depth + 1)?
                } else {
                    self.eval_int(eb.tail.as_deref()?, ty, depth + 1)?
                }
            }
            AstExpr::Block(b) if b.stmts.is_empty() => {
                self.eval_int(b.tail.as_deref()?, ty, depth + 1)?
            }
            _ => return None,
        };
        if val < lo || val > hi {
            return None;
        }
        // Compiled code computes in the operands' own type, which can be narrower than `ty`, and
        // converts an `if` arm to the common type. Give no value if either step changes it.
        if let AstExpr::Bin(..) = e {
            if let Some(t) = self.infer_int_ty(e, depth + 1) {
                if operands.iter().chain([&val]).any(|v| !t.contains_range(v, v)) {
                    return None;
                }
            }
        }
        if let AstExpr::If { then_b, else_b, .. } = e {
            let t = then_b.tail.as_deref().and_then(|x| self.infer_int_ty(x, depth + 1));
            let f = else_b.as_ref().and_then(|b| b.tail.as_deref()).and_then(|x| self.infer_int_ty(x, depth + 1));
            if [t, f].into_iter().flatten().any(|t| !t.contains_range(&val, &val)) {
                return None;
            }
        }
        Some(val)
    }
}

pub(super) fn eval_raw_consts(
    raw: &BTreeMap<String, RawConst>,
    ambiguous: &BTreeSet<String>,
) -> BTreeMap<String, ConstVal> {
    let mut filtered = raw.clone();
    for a in ambiguous {
        filtered.remove(a);
    }
    let names: Vec<String> = filtered.keys().cloned().collect();
    let mut eval = ConstEval {
        raw: &filtered,
        cache: BTreeMap::new(),
        visiting: BTreeSet::new(),
    };
    let mut out = BTreeMap::new();
    for name in names {
        if let Some(cv) = eval.resolve(&name, 0) {
            out.insert(name, cv);
        }
    }
    out
}

/// Exact integer arithmetic on two literal values. Division truncates toward zero.
pub(super) fn exact_int_op(op: AstBin, l: &BigInt, r: &BigInt) -> Option<BigInt> {
    // Bit operators on negative operands need two's complement; every operand fits in `i128`.
    let bits = |f: fn(i128, i128) -> i128| Some(BigInt::from_i128(f(l.to_i128()?, r.to_i128()?)));
    let shift = || to_u32_big(r).filter(|k| *k < 64);
    match op {
        AstBin::Add => Some(l.add(r)),
        AstBin::Sub => Some(l.sub(r)),
        AstBin::Mul => Some(l.mul(r)),
        AstBin::Div => div_trunc_big(l, r),
        AstBin::Mod => rem_trunc_big(l, r),
        AstBin::BitAnd => bits(|a, b| a & b),
        AstBin::BitOr => bits(|a, b| a | b),
        AstBin::BitXor => bits(|a, b| a ^ b),
        AstBin::Shl => Some(l.mul(&BigInt::pow2(shift()?))),
        AstBin::Shr => Some(BigInt::from_i128(l.to_i128()? >> shift()?)),
    }
}
