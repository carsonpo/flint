//! Single canonical definition of runtime-executable `requires` predicates.
//!
//! Shared by BOTH `flint-proof` (which rejects non-executable `requires` at unverified call
//! sites, `@export`, `extern "C"`, and function values) AND `flint-ir` (which lowers every
//! executable `requires` clause with overflow-checked, bounds-checked, left-to-right guards
//! and fails closed with a compile error if lowering ever fails).
//!
//! All matches below are intentionally EXHAUSTIVE (zero `_ =>` wildcards on `ExprKind`,
//! `BinOp`, or `TypeExpr`) so adding a new AST form forces an explicit executability decision.

use crate::ast::{ArgMode, BinOp, Expr, ExprKind, TypeExpr};

/// Builtin free functions explicitly supported by `flint-ir`'s checked `lower_requires_scalar`.
pub fn is_executable_requires_builtin(name: &str) -> bool {
    matches!(name, "min" | "max" | "select" | "trailing_zeros")
}

/// Builtin methods explicitly supported by `flint-ir`'s checked `lower_requires_scalar`.
pub fn is_executable_requires_builtin_method(method: &str) -> bool {
    matches!(method, "load_u32_le" | "load_u64_le" | "as_slice")
}

/// Primitive integer / bool type targets supported by checked narrowing/sign-preserving `as` casts.
pub fn is_executable_requires_cast_target(ty: &TypeExpr) -> bool {
    match ty {
        TypeExpr::Named(n) => matches!(
            n.as_str(),
            "bool" | "u8" | "u16" | "u32" | "u64" | "usize" | "i8" | "i16" | "i32" | "i64" | "isize"
        ),
        TypeExpr::Slice(_)
        | TypeExpr::Buf(_)
        | TypeExpr::Box(_)
        | TypeExpr::Generic { .. }
        | TypeExpr::Array(_, _)
        | TypeExpr::FnPtr { .. }
        | TypeExpr::Refined { .. } => false,
    }
}

/// Returns `true` iff `ty` is a 128-bit integer type (`u128` or `i128`, including refined wrappers).
pub fn is_128_int_type(ty: &TypeExpr) -> bool {
    match ty {
        TypeExpr::Named(n) => matches!(n.as_str(), "u128" | "i128"),
        TypeExpr::Refined { base, .. } => matches!(base.as_str(), "u128" | "i128"),
        TypeExpr::Slice(_)
        | TypeExpr::Buf(_)
        | TypeExpr::Box(_)
        | TypeExpr::Generic { .. }
        | TypeExpr::Array(_, _)
        | TypeExpr::FnPtr { .. } => false,
    }
}

/// Returns `true` iff `expr` can be lowered at run time by `flint-ir`'s checked `requires` guard
/// emitter. `is_exec_fn` must return `true` iff `callee` is a non-spec, non-generic user function
/// or static method (`Type::method`). `is_exec_method` must return `true` iff `method` is a
/// non-spec user method callable on a value receiver.
pub fn expr_is_executable_requires<F, M>(
    expr: &Expr,
    is_exec_fn: &F,
    is_exec_method: &M,
) -> bool
where
    F: Fn(&str) -> bool,
    M: Fn(&str) -> bool,
{
    expr_is_executable_requires_with_128(expr, is_exec_fn, is_exec_method, &|_| false)
}

/// Same as `expr_is_executable_requires`, additionally failing closed (`false`) whenever any
/// sub-expression evaluates to a 128-bit scalar (`u128`/`i128`) as reported by `is_128_val`.
/// Note: container `.len` on `Buf<u128>`/`Slice<u128>` is 64-bit `usize`, so `is_128_val`
/// should return `false` for the container variable itself and for `.len`, while returning
/// `true` for 128-bit scalar variables, 128-bit struct fields, and indexing into 128-bit containers.
pub fn expr_is_executable_requires_with_128<F, M, W>(
    expr: &Expr,
    is_exec_fn: &F,
    is_exec_method: &M,
    is_128_val: &W,
) -> bool
where
    F: Fn(&str) -> bool,
    M: Fn(&str) -> bool,
    W: Fn(&Expr) -> bool,
{
    if is_128_val(expr) {
        return false;
    }
    match &expr.kind {
        ExprKind::Int(v) => u64::try_from(*v).is_ok(),
        ExprKind::Byte(_) | ExprKind::Bool(_) | ExprKind::Var(_) => true,
        ExprKind::Float(_, _)
        | ExprKind::Str(_)
        | ExprKind::Embed { .. }
        | ExprKind::StructLit { .. }
        | ExprKind::EnumLit { .. }
        | ExprKind::Match { .. }
        | ExprKind::If { .. }
        | ExprKind::IfLet { .. }
        | ExprKind::Block(_)
        | ExprKind::Tuple(_)
        | ExprKind::ArrayLit(_)
        | ExprKind::ArrayRepeat { .. }
        | ExprKind::SliceRange { .. }
        | ExprKind::Deref(_)
        | ExprKind::Try(_)
        | ExprKind::Forall { .. }
        | ExprKind::Exists { .. } => false,
        ExprKind::Not(inner) => {
            expr_is_executable_requires_with_128(inner, is_exec_fn, is_exec_method, is_128_val)
        }
        ExprKind::Neg(inner) => {
            if let ExprKind::Int(v) = inner.kind {
                return i64::try_from(-(v as i128)).is_ok();
            }
            expr_is_executable_requires_with_128(inner, is_exec_fn, is_exec_method, is_128_val)
        }
        ExprKind::Cast { expr: inner, ty } => {
            is_executable_requires_cast_target(ty)
                && expr_is_executable_requires_with_128(
                    inner,
                    is_exec_fn,
                    is_exec_method,
                    is_128_val,
                )
        }
        ExprKind::Field { base, field: _ } => {
            expr_is_executable_requires_with_128(base, is_exec_fn, is_exec_method, is_128_val)
        }
        ExprKind::Index { base, index } => {
            expr_is_executable_requires_with_128(base, is_exec_fn, is_exec_method, is_128_val)
                && expr_is_executable_requires_with_128(
                    index,
                    is_exec_fn,
                    is_exec_method,
                    is_128_val,
                )
        }
        ExprKind::Binary { op, lhs, rhs } => {
            let op_ok = match op {
                BinOp::Add
                | BinOp::Sub
                | BinOp::Mul
                | BinOp::Div
                | BinOp::Mod
                | BinOp::BitAnd
                | BinOp::BitOr
                | BinOp::BitXor
                | BinOp::Shl
                | BinOp::Shr
                | BinOp::Eq
                | BinOp::Ne
                | BinOp::Lt
                | BinOp::Le
                | BinOp::Gt
                | BinOp::Ge
                | BinOp::And
                | BinOp::Or => true,
                BinOp::Implies => false,
            };
            op_ok
                && expr_is_executable_requires_with_128(
                    lhs,
                    is_exec_fn,
                    is_exec_method,
                    is_128_val,
                )
                && expr_is_executable_requires_with_128(
                    rhs,
                    is_exec_fn,
                    is_exec_method,
                    is_128_val,
                )
        }
        ExprKind::Call { callee, type_args, args } => {
            if !type_args.is_empty() || callee == "old" {
                return false;
            }
            if !args.iter().all(|a| {
                a.mode == ArgMode::Borrow
                    && expr_is_executable_requires_with_128(
                        &a.expr,
                        is_exec_fn,
                        is_exec_method,
                        is_128_val,
                    )
            }) {
                return false;
            }
            if is_executable_requires_builtin(callee) {
                let arity_ok = match callee.as_str() {
                    "min" | "max" => args.len() == 2,
                    "select" => args.len() == 3,
                    "trailing_zeros" => args.len() == 1,
                    _ => false,
                };
                return arity_ok;
            }
            is_exec_fn(callee)
        }
        ExprKind::MethodCall { receiver, method, type_args, args } => {
            if !type_args.is_empty() {
                return false;
            }
            if !expr_is_executable_requires_with_128(
                receiver,
                is_exec_fn,
                is_exec_method,
                is_128_val,
            ) {
                return false;
            }
            if !args.iter().all(|a| {
                a.mode == ArgMode::Borrow
                    && expr_is_executable_requires_with_128(
                        &a.expr,
                        is_exec_fn,
                        is_exec_method,
                        is_128_val,
                    )
            }) {
                return false;
            }
            if is_executable_requires_builtin_method(method) {
                let arity_ok = match method.as_str() {
                    "load_u32_le" | "load_u64_le" => args.len() == 1,
                    "as_slice" => args.is_empty(),
                    _ => false,
                };
                return arity_ok;
            }
            is_exec_method(method)
        }
    }
}
