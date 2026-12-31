//! Sound, fail-closed compile-time evaluator for scalar (`u8`..`u128`, `i8`..`i128`, `usize`,
//! `isize`, `bool`) top-level `const` declarations in `flint-proof`.
//!
//! Any non-scalar, float, string, overflowing, cyclic, or unmodeled `const` expression fails
//! closed (omitted from the evaluated const table so proofs cannot assume anything about it).

use super::types::IntType;
use crate::bigint::BigInt;
use flint_syntax::*;
use std::collections::{BTreeMap, BTreeSet};

const MAX_CONST_EVAL_DEPTH: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConstVal {
    pub ty: IntType,
    pub val: BigInt,
}

fn const_decl_bounds(ty: &TypeExpr) -> Option<(IntType, BigInt, BigInt)> {
    let it = IntType::from_type_expr(ty)?;
    let (blo, bhi) = it.bounds();
    match ty {
        TypeExpr::Refined { lo, hi, inclusive, .. } => {
            let rlo = BigInt::from_u64(*lo);
            let rhi = if *inclusive {
                BigInt::from_u64(*hi)
            } else {
                BigInt::from_u64(*hi).sub(&BigInt::one())
            };
            if rlo < blo || rhi > bhi || rlo > rhi {
                return None;
            }
            Some((it, rlo, rhi))
        }
        _ => Some((it, blo, bhi)),
    }
}

struct ConstEval<'a> {
    decls: &'a BTreeMap<String, &'a ConstDecl>,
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
        let decl = *self.decls.get(name)?;
        if !self.visiting.insert(name.to_string()) {
            return None;
        }
        let res = self.eval_decl(decl, depth + 1);
        self.visiting.remove(name);
        self.cache.insert(name.to_string(), res.clone());
        res
    }

    fn eval_decl(&mut self, decl: &ConstDecl, depth: usize) -> Option<ConstVal> {
        let (ty, rlo, rhi) = const_decl_bounds(&decl.ty)?;
        let val = if ty == IntType::Bool {
            let b = self.eval_bool(&decl.value, depth)?;
            if b { BigInt::one() } else { BigInt::zero() }
        } else {
            self.eval_int(&decl.value, ty, depth)?
        };
        if val < rlo || val > rhi {
            return None;
        }
        Some(ConstVal { ty, val })
    }

    fn infer_int_ty(&mut self, expr: &Expr, depth: usize) -> Option<IntType> {
        if depth >= MAX_CONST_EVAL_DEPTH {
            return None;
        }
        match &expr.kind {
            ExprKind::Var(n) => self.resolve(n, depth + 1).map(|cv| cv.ty),
            ExprKind::Bool(_) | ExprKind::Not(_) => Some(IntType::Bool),
            ExprKind::Byte(_) => Some(IntType::U8),
            ExprKind::Cast { ty, .. } => IntType::from_type_expr(ty),
            ExprKind::Neg(x) => self.infer_int_ty(x, depth + 1),
            ExprKind::Binary { op, lhs, rhs } => match op {
                BinOp::Eq
                | BinOp::Ne
                | BinOp::Lt
                | BinOp::Le
                | BinOp::Gt
                | BinOp::Ge
                | BinOp::And
                | BinOp::Or
                | BinOp::Implies => Some(IntType::Bool),
                BinOp::Shl | BinOp::Shr => self.infer_int_ty(lhs, depth + 1),
                _ => match (self.infer_int_ty(lhs, depth + 1), self.infer_int_ty(rhs, depth + 1)) {
                    (Some(l), Some(r)) if (r.bits(), r.is_signed()) > (l.bits(), l.is_signed()) => Some(r),
                    (l, r) => l.or(r),
                },
            },
            ExprKind::If { then_blk, else_blk, .. } => then_blk
                .tail
                .as_deref()
                .and_then(|t| self.infer_int_ty(t, depth + 1))
                .or_else(|| {
                    else_blk
                        .as_ref()
                        .and_then(|eb| eb.tail.as_deref())
                        .and_then(|t| self.infer_int_ty(t, depth + 1))
                }),
            ExprKind::Block(b) if b.stmts.is_empty() => {
                b.tail.as_deref().and_then(|t| self.infer_int_ty(t, depth + 1))
            }
            _ => None,
        }
    }

    fn eval_bool(&mut self, expr: &Expr, depth: usize) -> Option<bool> {
        if depth >= MAX_CONST_EVAL_DEPTH {
            return None;
        }
        match &expr.kind {
            ExprKind::Bool(b) => Some(*b),
            ExprKind::Var(n) => {
                let cv = self.resolve(n, depth + 1)?;
                if cv.ty != IntType::Bool {
                    return None;
                }
                Some(!cv.val.is_zero())
            }
            ExprKind::Not(x) => Some(!self.eval_bool(x, depth + 1)?),
            ExprKind::Binary { op: BinOp::And, lhs, rhs } => {
                let l = self.eval_bool(lhs, depth + 1)?;
                let r = self.eval_bool(rhs, depth + 1)?;
                Some(l && r)
            }
            ExprKind::Binary { op: BinOp::Or, lhs, rhs } => {
                let l = self.eval_bool(lhs, depth + 1)?;
                let r = self.eval_bool(rhs, depth + 1)?;
                Some(l || r)
            }
            ExprKind::Binary { op: BinOp::Implies, lhs, rhs } => {
                let l = self.eval_bool(lhs, depth + 1)?;
                let r = self.eval_bool(rhs, depth + 1)?;
                Some(!l || r)
            }
            ExprKind::Binary {
                op: op @ (BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge),
                lhs,
                rhs,
            } => {
                let lt = self.infer_int_ty(lhs, depth + 1);
                let rt = self.infer_int_ty(rhs, depth + 1);
                if matches!(op, BinOp::Eq | BinOp::Ne)
                    && (lt == Some(IntType::Bool) || rt == Some(IntType::Bool))
                {
                    let lb = self.eval_bool(lhs, depth + 1)?;
                    let rb = self.eval_bool(rhs, depth + 1)?;
                    return Some(if *op == BinOp::Eq { lb == rb } else { lb != rb });
                }
                let cmp_ty = match lt.or(rt) {
                    Some(IntType::Bool) => return None,
                    Some(t) => t,
                    None => IntType::I128,
                };
                let lv = self.eval_int(lhs, cmp_ty, depth + 1)?;
                let rv = self.eval_int(rhs, cmp_ty, depth + 1)?;
                Some(match op {
                    BinOp::Eq => lv == rv,
                    BinOp::Ne => lv != rv,
                    BinOp::Lt => lv < rv,
                    BinOp::Le => lv <= rv,
                    BinOp::Gt => lv > rv,
                    BinOp::Ge => lv >= rv,
                    _ => unreachable!(),
                })
            }
            ExprKind::If { cond, then_blk, else_blk } => {
                if !then_blk.stmts.is_empty() {
                    return None;
                }
                let eb = else_blk.as_ref()?;
                if !eb.stmts.is_empty() {
                    return None;
                }
                let c = self.eval_bool(cond, depth + 1)?;
                if c {
                    self.eval_bool(then_blk.tail.as_deref()?, depth + 1)
                } else {
                    self.eval_bool(eb.tail.as_deref()?, depth + 1)
                }
            }
            ExprKind::Block(b) if b.stmts.is_empty() => {
                self.eval_bool(b.tail.as_deref()?, depth + 1)
            }
            _ => None,
        }
    }

    fn eval_int(&mut self, expr: &Expr, ty: IntType, depth: usize) -> Option<BigInt> {
        if depth >= MAX_CONST_EVAL_DEPTH || ty == IntType::Bool {
            return None;
        }
        let (lo, hi) = ty.bounds();
        let bits = ty.bits();
        let mut operands: Vec<BigInt> = Vec::new();
        let mut operand = |v: BigInt| {
            operands.push(v.clone());
            v
        };
        let val = match &expr.kind {
            ExprKind::Int(v) => BigInt::from_u128(*v),
            ExprKind::Byte(b) => BigInt::from_i128(*b as i128),
            ExprKind::Var(n) => {
                let cv = self.resolve(n, depth + 1)?;
                if cv.ty == IntType::Bool {
                    return None;
                }
                cv.val
            }
            ExprKind::Neg(inner) => {
                if !ty.is_signed() {
                    return None;
                }
                match &inner.kind {
                    ExprKind::Int(v) => BigInt::from_u128(*v).neg_val(),
                    _ => self.eval_int(inner, ty, depth + 1)?.neg_val(),
                }
            }
            ExprKind::Cast { expr: inner, ty: cast_ty } => {
                let dst = IntType::from_type_expr(cast_ty)?;
                if dst == IntType::Bool {
                    return None;
                }
                let (dlo, dhi) = dst.bounds();
                let src_ty = self.infer_int_ty(inner, depth + 1);
                let v = if src_ty == Some(IntType::Bool) {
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
            ExprKind::Binary { op, lhs, rhs } => match op {
                BinOp::Add => {
                    let l = operand(self.eval_int(lhs, ty, depth + 1)?);
                    let r = operand(self.eval_int(rhs, ty, depth + 1)?);
                    l.add(&r)
                }
                BinOp::Sub => {
                    let l = operand(self.eval_int(lhs, ty, depth + 1)?);
                    let r = operand(self.eval_int(rhs, ty, depth + 1)?);
                    l.sub(&r)
                }
                BinOp::Mul => {
                    let l = operand(self.eval_int(lhs, ty, depth + 1)?);
                    let r = operand(self.eval_int(rhs, ty, depth + 1)?);
                    l.mul(&r)
                }
                BinOp::Div => {
                    let l = operand(self.eval_int(lhs, ty, depth + 1)?);
                    let r = operand(self.eval_int(rhs, ty, depth + 1)?);
                    if r.is_zero() {
                        return None;
                    }
                    l.div_trunc(&r)?
                }
                BinOp::Mod => {
                    let l = operand(self.eval_int(lhs, ty, depth + 1)?);
                    let r = operand(self.eval_int(rhs, ty, depth + 1)?);
                    if r.is_zero() {
                        return None;
                    }
                    // Reject `INT_MIN % -1` (traps on x86_64).
                    if ty.is_signed() && l == lo && r.is_neg_one() {
                        return None;
                    }
                    l.rem_trunc(&r)?
                }
                BinOp::Shl => {
                    let l = operand(self.eval_int(lhs, ty, depth + 1)?);
                    if l.is_neg() {
                        return None;
                    }
                    let sh_ty = match self.infer_int_ty(rhs, depth + 1) {
                        Some(IntType::Bool) => return None,
                        Some(t) => t,
                        None => IntType::U64,
                    };
                    let r = self.eval_int(rhs, sh_ty, depth + 1)?;
                    let k = r.to_u32()?;
                    if k >= bits {
                        return None;
                    }
                    l.shl_nn(k)
                }
                BinOp::Shr => {
                    let l = operand(self.eval_int(lhs, ty, depth + 1)?);
                    if l.is_neg() {
                        return None;
                    }
                    let sh_ty = match self.infer_int_ty(rhs, depth + 1) {
                        Some(IntType::Bool) => return None,
                        Some(t) => t,
                        None => IntType::U64,
                    };
                    let r = self.eval_int(rhs, sh_ty, depth + 1)?;
                    let k = r.to_u32()?;
                    if k >= bits {
                        return None;
                    }
                    l.shr_nn(k)
                }
                BinOp::BitAnd => {
                    let l = operand(self.eval_int(lhs, ty, depth + 1)?);
                    let r = operand(self.eval_int(rhs, ty, depth + 1)?);
                    if l.is_neg() || r.is_neg() {
                        return None;
                    }
                    l.bitand_nn(&r)
                }
                BinOp::BitOr => {
                    let l = operand(self.eval_int(lhs, ty, depth + 1)?);
                    let r = operand(self.eval_int(rhs, ty, depth + 1)?);
                    if l.is_neg() || r.is_neg() {
                        return None;
                    }
                    l.bitor_nn(&r)
                }
                BinOp::BitXor => {
                    let l = operand(self.eval_int(lhs, ty, depth + 1)?);
                    let r = operand(self.eval_int(rhs, ty, depth + 1)?);
                    if l.is_neg() || r.is_neg() {
                        return None;
                    }
                    l.bitxor_nn(&r)
                }
                _ => return None,
            },
            ExprKind::If { cond, then_blk, else_blk } => {
                if !then_blk.stmts.is_empty() {
                    return None;
                }
                let eb = else_blk.as_ref()?;
                if !eb.stmts.is_empty() {
                    return None;
                }
                let c = self.eval_bool(cond, depth + 1)?;
                if c {
                    self.eval_int(then_blk.tail.as_deref()?, ty, depth + 1)?
                } else {
                    self.eval_int(eb.tail.as_deref()?, ty, depth + 1)?
                }
            }
            ExprKind::Block(b) if b.stmts.is_empty() => {
                self.eval_int(b.tail.as_deref()?, ty, depth + 1)?
            }
            _ => return None,
        };
        if val < lo || val > hi {
            return None;
        }
        // Compiled code computes in the operands' own type, which can be narrower than `ty`, and
        // converts an `if` arm to the common type. Give no value if either step changes it.
        let changes = |t: IntType, v: &BigInt| {
            let (tlo, thi) = t.bounds();
            *v < tlo || *v > thi
        };
        match &expr.kind {
            ExprKind::Binary { .. } => {
                if let Some(t) = self.infer_int_ty(expr, depth + 1) {
                    if operands.iter().chain([&val]).any(|v| changes(t, v)) {
                        return None;
                    }
                }
            }
            ExprKind::If { then_blk, else_blk, .. } => {
                let tails = [
                    then_blk.tail.as_deref(),
                    else_blk.as_ref().and_then(|eb| eb.tail.as_deref()),
                ];
                for tail in tails.into_iter().flatten() {
                    if self.infer_int_ty(tail, depth + 1).is_some_and(|t| changes(t, &val)) {
                        return None;
                    }
                }
            }
            _ => {}
        }
        Some(val)
    }
}

pub(crate) fn eval_program_consts(prog: &Program) -> BTreeMap<String, ConstVal> {
    let mut decls: BTreeMap<String, &ConstDecl> = BTreeMap::new();
    let mut ambiguous: BTreeSet<String> = BTreeSet::new();
    for item in &prog.items {
        if let Item::Const(c) = item {
            if decls.contains_key(&c.name) {
                ambiguous.insert(c.name.clone());
            } else {
                decls.insert(c.name.clone(), c);
            }
        }
    }
    for dup in &ambiguous {
        decls.remove(dup);
    }
    let names: Vec<String> = decls.keys().cloned().collect();
    let mut eval = ConstEval {
        decls: &decls,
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
