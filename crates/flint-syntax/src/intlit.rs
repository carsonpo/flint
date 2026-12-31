//! Exact evaluation of *untyped* integer expressions (`-1`, `(3 - 10) / 2`, `1 << 20`).
//!
//! An untyped expression contains only integer literals and integer operators, so it has one
//! mathematical value. The type checker and code generator both use this module: they must agree
//! on that value and on its sign, because the proof tools reason about exact integers.

use crate::ast::{BinOp, Expr, ExprKind};

/// Return `true` if `expr` contains only integer literals (at most `u64::MAX`) and integer operators.
pub fn is_untyped_int_expr(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Int(v) => *v <= u64::MAX as u128,
        ExprKind::Neg(inner) => is_untyped_int_expr(inner),
        ExprKind::Binary {
            op: BinOp::Add
                | BinOp::Sub
                | BinOp::Mul
                | BinOp::Div
                | BinOp::Mod
                | BinOp::BitAnd
                | BinOp::BitOr
                | BinOp::BitXor
                | BinOp::Shl
                | BinOp::Shr,
            lhs,
            rhs,
        } => is_untyped_int_expr(lhs) && is_untyped_int_expr(rhs),
        _ => false,
    }
}

/// The exact value of an untyped integer expression. Division truncates toward zero.
///
/// Return `None` if `expr` is not untyped, if it divides by zero, if a shift count is outside
/// `0..64`, or if a value (final or intermediate) does not fit in `i64` or `u64`.
pub fn untyped_int_value(expr: &Expr) -> Option<i128> {
    let v = match &expr.kind {
        ExprKind::Int(v) => i128::try_from(*v).ok()?,
        ExprKind::Neg(inner) => -untyped_int_value(inner)?,
        ExprKind::Binary { op, lhs, rhs } => {
            let l = untyped_int_value(lhs)?;
            let r = untyped_int_value(rhs)?;
            match op {
                BinOp::Add => l + r,
                BinOp::Sub => l - r,
                BinOp::Mul => l.checked_mul(r)?,
                BinOp::Div if r != 0 => l / r,
                BinOp::Mod if r != 0 => l % r,
                BinOp::BitAnd => l & r,
                BinOp::BitOr => l | r,
                BinOp::BitXor => l ^ r,
                BinOp::Shl if (0..64).contains(&r) => l.checked_mul(1i128 << r)?,
                BinOp::Shr if (0..64).contains(&r) => l >> r,
                _ => return None,
            }
        }
        _ => return None,
    };
    (i64::MIN as i128..=u64::MAX as i128).contains(&v).then_some(v)
}

/// Return `true` if `expr` is an untyped integer expression with a negative value.
pub fn is_negative_untyped_int(expr: &Expr) -> bool {
    match untyped_int_value(expr) {
        Some(v) => v < 0,
        None => is_untyped_int_expr(expr) && matches!(expr.kind, ExprKind::Neg(_)),
    }
}

/// The value range of an expression whose every result is an untyped integer expression
/// (`5`, `if c { -1 } else { 300 }`). Return `None` for a typed expression.
pub fn untyped_int_tail_range(expr: &Expr) -> Option<(i128, i128)> {
    let join = |a: (i128, i128), b: (i128, i128)| (a.0.min(b.0), a.1.max(b.1));
    match &expr.kind {
        ExprKind::Block(b) => untyped_int_tail_range(b.tail.as_deref()?),
        ExprKind::If { then_blk, else_blk: Some(eb), .. } => Some(join(
            untyped_int_tail_range(then_blk.tail.as_deref()?)?,
            untyped_int_tail_range(eb.tail.as_deref()?)?,
        )),
        ExprKind::Match { arms, .. } => {
            let mut out = None;
            for a in arms {
                let r = untyped_int_tail_range(&a.body)?;
                out = Some(out.map_or(r, |o| join(o, r)));
            }
            out
        }
        _ if is_untyped_int_expr(expr) => match untyped_int_value(expr) {
            Some(v) => Some((v, v)),
            None if is_negative_untyped_int(expr) => Some((i64::MIN as i128, i64::MAX as i128)),
            None => Some((0, u64::MAX as i128)),
        },
        _ => None,
    }
}

fn int_name_shape(name: &str) -> Option<(u32, bool)> {
    Some(match name {
        "u8" => (8, false),
        "u16" => (16, false),
        "u32" => (32, false),
        "u64" | "usize" => (64, false),
        "u128" => (128, false),
        "i8" => (8, true),
        "i16" => (16, true),
        "i32" => (32, true),
        "i64" | "isize" => (64, true),
        "i128" => (128, true),
        _ => return None,
    })
}

/// How several integer expressions give one value.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum IntJoin {
    /// Operands of an arithmetic or bit operator: the wider type wins; at equal width, the signed one.
    Operands,
    /// Arms of `if`/`match`: the type that contains all the others, or `i64` if none does.
    Arms,
}

/// The type name of a value that `parts` give together, for the inference of generic arguments.
/// Each part has its own type name if one is known. The rules are those of the type checker's
/// `binary_int_ty` and `common_int_ty`. Return `None` if a typed part is not a known integer type.
pub fn join_int_names(join: IntJoin, parts: &[(&Expr, Option<&str>)]) -> Option<String> {
    let contains = |a: (u32, bool), b: (u32, bool)| a == b || (a.0 > b.0 && (a.1 || !b.1));
    let wider = |a: &'_ str, b: &'_ str| -> Option<String> {
        let (sa, sb) = (int_name_shape(a)?, int_name_shape(b)?);
        Some(
            match join {
                IntJoin::Operands if sb > sa => b,
                IntJoin::Operands => a,
                IntJoin::Arms if contains(sa, sb) => a,
                IntJoin::Arms if contains(sb, sa) => b,
                IntJoin::Arms => "i64",
            }
            .to_string(),
        )
    };
    let mut typed: Option<String> = None;
    let mut lits: Option<(i128, i128)> = None;
    for (e, name) in parts {
        if let Some((lo, hi)) = untyped_int_tail_range(e) {
            lits = Some(lits.map_or((lo, hi), |(l, h)| (l.min(lo), h.max(hi))));
        } else {
            let name = (*name)?;
            int_name_shape(name)?;
            typed = Some(match typed {
                Some(p) => wider(&p, name)?,
                None => name.to_string(),
            });
        }
    }
    let lit_name = |lo: i128| if lo < 0 { "i64" } else { "u64" };
    match (typed, lits) {
        (Some(t), Some((lo, hi))) if join == IntJoin::Arms => {
            let (bits, signed) = int_name_shape(&t)?;
            let vbits = bits.min(126) - u32::from(signed);
            let fits = hi < 1i128 << vbits && lo >= if signed { -(1i128 << vbits) } else { 0 };
            if fits { Some(t) } else { wider(&t, lit_name(lo)) }
        }
        (Some(t), _) => Some(t),
        (None, Some((lo, _))) => Some(lit_name(lo).to_string()),
        (None, None) => None,
    }
}
