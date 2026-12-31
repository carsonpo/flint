//! Concrete monomorphization of verified generic functions for `flint-proof`.
//!
//! When a program calls a verified generic function `fn foo<T>(...)` at concrete types
//! (e.g. `foo(a_u64)` and `foo(b_u8)`), every call site is bound to its deterministic
//! mangled concrete instantiation (`foo$g$u64$e`, `foo$g$u8$e`), concrete type arguments
//! are strictly validated against the verified type allowlist (rejecting `f32`/`f64`/
//! `str`/`Box`/etc. with `F401`), and the prover verifies each instantiation with its
//! exact concrete bit-width, signedness, and array element bounds.
//!
//! Generic verified functions with ZERO call sites in the program (such as `lower_bound<T>`
//! and `upper_bound<T>` when proving `std/sort.fl` standalone) are preserved as polymorphic
//! templates and proved parametrically over abstract `T`.

use super::safety::value_arms;
use super::types::{format_type_expr, validate_verified_type};
use flint_core::{Diag, Span};
use flint_syntax::*;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

const MAX_PROOF_MONO_INSTANTIATIONS: usize = 4096;
const MAX_PROOF_MONO_DEPTH: usize = 32;

fn mangle_type_arg(te: &TypeExpr) -> String {
    match te {
        TypeExpr::Named(n) => n.replace("::", flint_core::QUAL_MANGLE_SEP),
        TypeExpr::Refined { base, .. } => base.clone(),
        TypeExpr::Slice(inner) => format!("$S${}$E", mangle_type_arg(inner)),
        TypeExpr::Buf(inner) => format!("$B${}$E", mangle_type_arg(inner)),
        TypeExpr::Box(inner) => format!("$X${}$E", mangle_type_arg(inner)),
        TypeExpr::Array(inner, n) => format!("$A{n}${}$E", mangle_type_arg(inner)),
        TypeExpr::Generic { name, args } => {
            let base = name.replace("::", flint_core::QUAL_MANGLE_SEP);
            if args.is_empty() {
                base
            } else {
                let parts: Vec<String> = args.iter().map(mangle_type_arg).collect();
                format!("{base}$g${}$e", parts.join("$c$"))
            }
        }
        TypeExpr::FnPtr { params, ret, .. } => {
            let ps: Vec<String> = params.iter().map(mangle_type_arg).collect();
            format!("$F${}$R${}$E", ps.join("$c$"), mangle_type_arg(ret))
        }
    }
}

pub(crate) fn mangle_generic_fn(base: &str, args: &[TypeExpr]) -> String {
    if args.is_empty() {
        base.to_string()
    } else {
        let parts: Vec<String> = args.iter().map(mangle_type_arg).collect();
        format!("{base}$g${}$e", parts.join("$c$"))
    }
}

fn is_verified_fn_decl(f: &FnDecl) -> bool {
    !f.is_spec
        && (!f.ensures.is_empty()
            || f.proof.is_some()
            || !f.requires.is_empty()
            || f.decreases.is_some())
}

fn collect_callees_expr(e: &Expr, out: &mut BTreeSet<String>) {
    match &e.kind {
        ExprKind::Call { callee, args, .. } => {
            out.insert(callee.clone());
            for a in args {
                collect_callees_expr(&a.expr, out);
            }
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            collect_callees_expr(receiver, out);
            for a in args {
                collect_callees_expr(&a.expr, out);
            }
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            collect_callees_expr(lhs, out);
            collect_callees_expr(rhs, out);
        }
        ExprKind::Not(x)
        | ExprKind::Neg(x)
        | ExprKind::Deref(x)
        | ExprKind::Try(x)
        | ExprKind::Cast { expr: x, .. }
        | ExprKind::Field { base: x, .. } => collect_callees_expr(x, out),
        ExprKind::Index { base, index } => {
            collect_callees_expr(base, out);
            collect_callees_expr(index, out);
        }
        ExprKind::SliceRange { base, lo, hi } => {
            collect_callees_expr(base, out);
            collect_callees_expr(lo, out);
            collect_callees_expr(hi, out);
        }
        ExprKind::ArrayLit(es) | ExprKind::Tuple(es) | ExprKind::EnumLit { payloads: es, .. } => {
            for x in es {
                collect_callees_expr(x, out);
            }
        }
        ExprKind::ArrayRepeat { val, .. } => collect_callees_expr(val, out),
        ExprKind::StructLit { fields, .. } => {
            for (_, fe) in fields {
                collect_callees_expr(fe, out);
            }
        }
        ExprKind::Block(b) => collect_callees_block(b, out),
        ExprKind::If { cond, then_blk, else_blk } => {
            collect_callees_expr(cond, out);
            collect_callees_block(then_blk, out);
            if let Some(eb) = else_blk {
                collect_callees_block(eb, out);
            }
        }
        ExprKind::IfLet { scrutinee, then_blk, else_blk, .. } => {
            collect_callees_expr(scrutinee, out);
            collect_callees_block(then_blk, out);
            if let Some(eb) = else_blk {
                collect_callees_block(eb, out);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_callees_expr(scrutinee, out);
            for arm in arms {
                if let Some(g) = &arm.guard {
                    collect_callees_expr(g, out);
                }
                collect_callees_expr(&arm.body, out);
            }
        }
        ExprKind::Forall { lo, hi, body, .. } | ExprKind::Exists { lo, hi, body, .. } => {
            collect_callees_expr(lo, out);
            collect_callees_expr(hi, out);
            collect_callees_expr(body, out);
        }
        _ => {}
    }
}

fn collect_callees_block(blk: &Block, out: &mut BTreeSet<String>) {
    for s in &blk.stmts {
        match s {
            Stmt::Let { init, .. } => collect_callees_expr(init, out),
            Stmt::Assign { target, value, .. } => {
                match target {
                    LValue::Index { index, .. } | LValue::FieldIndex { index, .. } => {
                        collect_callees_expr(index, out);
                    }
                    LValue::Place(e, _) => collect_callees_expr(e, out),
                    _ => {}
                }
                collect_callees_expr(value, out);
            }
            Stmt::While { cond, invariants, decreases, body, .. } => {
                collect_callees_expr(cond, out);
                for inv in invariants {
                    collect_callees_expr(inv, out);
                }
                if let Some(d) = decreases {
                    collect_callees_expr(d, out);
                }
                collect_callees_block(body, out);
            }
            Stmt::WhileLet { scrutinee, body, .. } => {
                collect_callees_expr(scrutinee, out);
                collect_callees_block(body, out);
            }
            Stmt::ForRange { lo, hi, invariants, body, .. } => {
                collect_callees_expr(lo, out);
                collect_callees_expr(hi, out);
                for inv in invariants {
                    collect_callees_expr(inv, out);
                }
                collect_callees_block(body, out);
            }
            Stmt::If { cond, then_blk, else_blk, .. } => {
                collect_callees_expr(cond, out);
                collect_callees_block(then_blk, out);
                if let Some(eb) = else_blk {
                    collect_callees_block(eb, out);
                }
            }
            Stmt::IfLet { scrutinee, then_blk, else_blk, .. } => {
                collect_callees_expr(scrutinee, out);
                collect_callees_block(then_blk, out);
                if let Some(eb) = else_blk {
                    collect_callees_block(eb, out);
                }
            }
            Stmt::Defer { body, .. }
            | Stmt::Scope { body, .. }
            | Stmt::Spawn { body, .. }
            | Stmt::Provide { body, .. } => collect_callees_block(body, out),
            Stmt::Check { cond, .. } => collect_callees_expr(cond, out),
            Stmt::Assert { pred, witnesses, .. } => {
                collect_callees_expr(pred, out);
                for w in witnesses {
                    collect_callees_expr(w, out);
                }
            }
            Stmt::Witness { exprs, .. } => {
                for w in exprs {
                    collect_callees_expr(w, out);
                }
            }
            Stmt::UseLemma { args, .. } => {
                for a in args {
                    collect_callees_expr(a, out);
                }
            }
            Stmt::Return { value: Some(v), .. } | Stmt::Expr { expr: v, .. } => {
                collect_callees_expr(v, out);
            }
            Stmt::Return { value: None, .. } | Stmt::Break(_, _) | Stmt::Continue(_, _) => {}
        }
    }
    if let Some(t) = &blk.tail {
        collect_callees_expr(t, out);
    }
}

fn normalize_type_arg(te: &TypeExpr) -> TypeExpr {
    match te {
        TypeExpr::Refined { base, .. } => TypeExpr::Named(base.clone()),
        TypeExpr::Slice(inner) => TypeExpr::Slice(Box::new(normalize_type_arg(inner))),
        TypeExpr::Buf(inner) => TypeExpr::Buf(Box::new(normalize_type_arg(inner))),
        TypeExpr::Box(inner) => TypeExpr::Box(Box::new(normalize_type_arg(inner))),
        TypeExpr::Array(inner, n) => TypeExpr::Array(Box::new(normalize_type_arg(inner)), *n),
        TypeExpr::Generic { name, args } => {
            let nargs: Vec<TypeExpr> = args.iter().map(normalize_type_arg).collect();
            if name == "Slice" && nargs.len() == 1 {
                return TypeExpr::Slice(Box::new(nargs[0].clone()));
            }
            if name == "Buf" && nargs.len() == 1 {
                return TypeExpr::Buf(Box::new(nargs[0].clone()));
            }
            if name == "Box" && nargs.len() == 1 {
                return TypeExpr::Box(Box::new(nargs[0].clone()));
            }
            TypeExpr::Generic { name: name.clone(), args: nargs }
        }
        other => other.clone(),
    }
}

fn type_depth(te: &TypeExpr) -> usize {
    match te {
        TypeExpr::Slice(x) | TypeExpr::Buf(x) | TypeExpr::Box(x) | TypeExpr::Array(x, _) => {
            1 + type_depth(x)
        }
        TypeExpr::Generic { args, .. } => 1 + args.iter().map(type_depth).max().unwrap_or(0),
        TypeExpr::FnPtr { params, ret, .. } => {
            1 + params
                .iter()
                .map(type_depth)
                .max()
                .unwrap_or(0)
                .max(type_depth(ret))
        }
        _ => 0,
    }
}

fn is_bare_int_literal(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Int(_) => true,
        ExprKind::Neg(inner) => matches!(inner.kind, ExprKind::Int(_)),
        _ => false,
    }
}

type GenericStructDef = (Vec<String>, Vec<(String, TypeExpr)>);
type GenericFnSig = (Vec<String>, Vec<TypeExpr>, TypeExpr);

struct ProofMonoCtx<'a> {
    structs: BTreeMap<String, &'a StructDecl>,
    enums: BTreeMap<String, &'a EnumDecl>,
    struct_fields: BTreeMap<String, Vec<(String, TypeExpr)>>,
    generic_structs: BTreeMap<String, GenericStructDef>,
    consts: BTreeMap<String, TypeExpr>,
    concrete_fns: BTreeMap<String, (Vec<TypeExpr>, TypeExpr)>,
    all_generic_fn_sigs: BTreeMap<String, GenericFnSig>,
    concrete_methods: BTreeMap<(String, String), (Vec<TypeExpr>, TypeExpr)>,
    relevant_templates: BTreeMap<String, FnDecl>,
    verified_templates: BTreeSet<String>,
    instantiated_templates: BTreeSet<String>,
    instantiated_fns: BTreeSet<String>,
    proven_verified_instances: BTreeSet<String>,
    instantiated_list: Vec<FnDecl>,
    worklist: VecDeque<FnDecl>,
    diags: Vec<Diag>,
}

struct TyEnv {
    vars: BTreeMap<String, TypeExpr>,
    ret_ty: TypeExpr,
}

impl<'a> ProofMonoCtx<'a> {
    fn unify(
        &self,
        pat: &TypeExpr,
        concrete: &TypeExpr,
        tparams: &[String],
        subst: &mut BTreeMap<String, TypeExpr>,
    ) -> bool {
        match pat {
            TypeExpr::Named(n) if tparams.iter().any(|tp| tp == n) => {
                let norm = normalize_type_arg(concrete);
                if let Some(existing) = subst.get(n) {
                    existing == &norm
                } else {
                    subst.insert(n.clone(), norm);
                    true
                }
            }
            TypeExpr::Slice(p_in) => match concrete {
                TypeExpr::Slice(c_in) | TypeExpr::Buf(c_in) | TypeExpr::Array(c_in, _) => {
                    self.unify(p_in, c_in, tparams, subst)
                }
                TypeExpr::Named(s) if s == "str" => {
                    self.unify(p_in, &TypeExpr::Named("u8".to_string()), tparams, subst)
                }
                _ => false,
            },
            TypeExpr::Buf(p_in) => match concrete {
                TypeExpr::Buf(c_in) => self.unify(p_in, c_in, tparams, subst),
                _ => false,
            },
            TypeExpr::Box(p_in) => match concrete {
                TypeExpr::Box(c_in) => self.unify(p_in, c_in, tparams, subst),
                _ => false,
            },
            TypeExpr::Array(p_in, pn) => match concrete {
                TypeExpr::Array(c_in, cn) if pn == cn => self.unify(p_in, c_in, tparams, subst),
                _ => false,
            },
            TypeExpr::Generic { name: pn, args: pargs } => match concrete {
                TypeExpr::Generic { name: cn, args: cargs }
                    if pn == cn && pargs.len() == cargs.len() =>
                {
                    pargs
                        .iter()
                        .zip(cargs.iter())
                        .all(|(p, c)| self.unify(p, c, tparams, subst))
                }
                _ => false,
            },
            _ => pat == concrete,
        }
    }

    /// The type of `expr`, a value that `parts` give together. An expression of literals only has
    /// no type unless `include_bare_int` is set.
    fn infer_joined(
        &self,
        join: IntJoin,
        parts: &[&Expr],
        expr: &Expr,
        env: &TyEnv,
        include_bare_int: bool,
    ) -> Option<TypeExpr> {
        if !include_bare_int && untyped_int_tail_range(expr).is_some() {
            return None;
        }
        let tys: Vec<Option<TypeExpr>> =
            parts.iter().map(|e| self.infer_expr_type(e, env, include_bare_int)).collect();
        let named: Vec<(&Expr, Option<&str>)> = parts
            .iter()
            .zip(&tys)
            .map(|(e, t)| (*e, t.as_ref().and_then(|t| if let TypeExpr::Named(n) = t { Some(n.as_str()) } else { None })))
            .collect();
        // Not all integers (for example floats): the first known type.
        join_int_names(join, &named).map(TypeExpr::Named).or_else(|| tys.into_iter().flatten().next())
    }

    fn infer_expr_type(&self, expr: &Expr, env: &TyEnv, include_bare_int: bool) -> Option<TypeExpr> {
        match &expr.kind {
            ExprKind::Int(v) => {
                if !include_bare_int {
                    return None;
                }
                if *v > u64::MAX as u128 {
                    Some(TypeExpr::Named("u128".to_string()))
                } else {
                    Some(TypeExpr::Named("u64".to_string()))
                }
            }
            ExprKind::Float(_, Some(true)) => Some(TypeExpr::Named("f32".to_string())),
            ExprKind::Float(_, _) => Some(TypeExpr::Named("f64".to_string())),
            ExprKind::Byte(_) => Some(TypeExpr::Named("u8".to_string())),
            ExprKind::Bool(_) => Some(TypeExpr::Named("bool".to_string())),
            ExprKind::Str(_) => Some(TypeExpr::Named("str".to_string())),
            ExprKind::Embed { .. } => {
                Some(TypeExpr::Slice(Box::new(TypeExpr::Named("u8".to_string()))))
            }
            ExprKind::Var(n) => env
                .vars
                .get(n)
                .cloned()
                .or_else(|| self.consts.get(n).cloned()),
            ExprKind::StructLit { name, type_args, fields } => {
                if !type_args.is_empty() {
                    return Some(TypeExpr::Generic {
                        name: name.clone(),
                        args: type_args.iter().map(normalize_type_arg).collect(),
                    });
                }
                if let Some((tparams, sfields)) = self.generic_structs.get(name) {
                    let mut subst = BTreeMap::new();
                    for (fnm, fe) in fields {
                        if let Some((_, fty)) = sfields.iter().find(|(n, _)| n == fnm) {
                            if let Some(ft) = self.infer_expr_type(fe, env, false) {
                                self.unify(fty, &ft, tparams, &mut subst);
                            }
                        }
                    }
                    if include_bare_int {
                        for (fnm, fe) in fields {
                            if let Some((_, fty)) = sfields.iter().find(|(n, _)| n == fnm) {
                                if let Some(ft) = self.infer_expr_type(fe, env, true) {
                                    self.unify(fty, &ft, tparams, &mut subst);
                                }
                            }
                        }
                    }
                    if tparams.iter().all(|tp| subst.contains_key(tp)) {
                        let args = tparams.iter().map(|tp| subst[tp].clone()).collect();
                        return Some(TypeExpr::Generic { name: name.clone(), args });
                    }
                    return None;
                }
                Some(TypeExpr::Named(name.clone()))
            }
            ExprKind::EnumLit { enum_name, type_args, .. } => {
                if type_args.is_empty() {
                    Some(TypeExpr::Named(enum_name.clone()))
                } else {
                    Some(TypeExpr::Generic {
                        name: enum_name.clone(),
                        args: type_args.clone(),
                    })
                }
            }
            ExprKind::Cast { ty, .. } => Some(normalize_type_arg(ty)),
            ExprKind::Not(inner) => match self.infer_expr_type(inner, env, include_bare_int) {
                Some(TypeExpr::Named(ref n))
                    if matches!(
                        n.as_str(),
                        "bool"
                            | "u8" | "u16" | "u32" | "u64" | "usize" | "u128"
                            | "i8" | "i16" | "i32" | "i64" | "isize" | "i128"
                    ) =>
                {
                    Some(TypeExpr::Named(n.clone()))
                }
                _ => None,
            },
            ExprKind::Neg(inner) => match &inner.kind {
                ExprKind::Int(v) => {
                    if !include_bare_int {
                        return None;
                    }
                    if *v > (1u128 << 63) {
                        Some(TypeExpr::Named("i128".to_string()))
                    } else {
                        Some(TypeExpr::Named("i64".to_string()))
                    }
                }
                _ => self.infer_expr_type(inner, env, include_bare_int),
            },
            ExprKind::Deref(inner) => match self.infer_expr_type(inner, env, include_bare_int)? {
                TypeExpr::Box(t) => Some(*t),
                _ => None,
            },
            ExprKind::Try(inner) => match self.infer_expr_type(inner, env, include_bare_int)? {
                TypeExpr::Generic { name, args }
                    if (name == "Result" && args.len() == 2)
                        || (name == "Option" && args.len() == 1) =>
                {
                    Some(args[0].clone())
                }
                _ => None,
            },
            ExprKind::Binary { op, lhs, rhs } => match op {
                BinOp::Eq
                | BinOp::Ne
                | BinOp::Lt
                | BinOp::Le
                | BinOp::Gt
                | BinOp::Ge
                | BinOp::And
                | BinOp::Or
                | BinOp::Implies => Some(TypeExpr::Named("bool".to_string())),
                BinOp::Shl | BinOp::Shr => self.infer_joined(IntJoin::Operands, &[lhs], expr, env, include_bare_int),
                _ => self.infer_joined(IntJoin::Operands, &[lhs, rhs], expr, env, include_bare_int),
            },
            ExprKind::Field { base, field } => {
                let bt = self.infer_expr_type(base, env, include_bare_int)?;
                match (&bt, field.as_str()) {
                    (TypeExpr::Slice(_) | TypeExpr::Buf(_) | TypeExpr::Array(_, _), "len")
                    | (TypeExpr::Buf(_), "cap") => Some(TypeExpr::Named("usize".to_string())),
                    (TypeExpr::Named(s), "len") if s == "str" => {
                        Some(TypeExpr::Named("usize".to_string()))
                    }
                    (TypeExpr::Named(sn), f) => self
                        .struct_fields
                        .get(sn)
                        .and_then(|fs| fs.iter().find(|(n, _)| n == f).map(|(_, t)| t.clone())),
                    (TypeExpr::Generic { name: sn, args: sargs }, f) => {
                        let (tparams, sfields) = self.generic_structs.get(sn)?;
                        if tparams.len() != sargs.len() {
                            return None;
                        }
                        let subst: BTreeMap<String, TypeExpr> =
                            tparams.iter().cloned().zip(sargs.iter().cloned()).collect();
                        let (_, fty) = sfields.iter().find(|(n, _)| n == f)?;
                        Some(subst_type(fty, &subst))
                    }
                    _ => None,
                }
            }
            ExprKind::Index { base, .. } => {
                match self.infer_expr_type(base, env, include_bare_int)? {
                    TypeExpr::Slice(et) | TypeExpr::Buf(et) | TypeExpr::Array(et, _) => Some(*et),
                    TypeExpr::Named(s) if s == "str" => Some(TypeExpr::Named("u8".to_string())),
                    _ => None,
                }
            }
            ExprKind::SliceRange { base, .. } => {
                match self.infer_expr_type(base, env, include_bare_int)? {
                    TypeExpr::Slice(et) | TypeExpr::Buf(et) | TypeExpr::Array(et, _) => {
                        Some(TypeExpr::Slice(et))
                    }
                    TypeExpr::Named(s) if s == "str" => {
                        Some(TypeExpr::Slice(Box::new(TypeExpr::Named("u8".to_string()))))
                    }
                    other => Some(other),
                }
            }
            ExprKind::ArrayLit(elems) => {
                let vt = elems
                    .iter()
                    .find_map(|e| self.infer_expr_type(e, env, false))
                    .or_else(|| {
                        if include_bare_int {
                            elems.first().and_then(|e| self.infer_expr_type(e, env, true))
                        } else {
                            None
                        }
                    })?;
                Some(TypeExpr::Array(Box::new(vt), elems.len()))
            }
            ExprKind::ArrayRepeat { val, len } => {
                let vt = self.infer_expr_type(val, env, include_bare_int)?;
                Some(TypeExpr::Array(Box::new(vt), *len))
            }
            ExprKind::Block(b) => b
                .tail
                .as_ref()
                .and_then(|t| self.infer_expr_type(t, env, include_bare_int)),
            ExprKind::If { .. } | ExprKind::IfLet { .. } | ExprKind::Match { .. } => {
                self.infer_joined(IntJoin::Arms, &value_arms(expr), expr, env, include_bare_int)
            }
            ExprKind::Call { callee, type_args, args } => {
                match callee.as_str() {
                    "Buf::new" | "Buf::with_cap" | "Buf::zeros" => {
                        return type_args.first().map(|t| TypeExpr::Buf(Box::new(normalize_type_arg(t))));
                    }
                    "Box::new" => {
                        return type_args.first().map(|t| TypeExpr::Box(Box::new(normalize_type_arg(t))));
                    }
                    "eq" => return Some(TypeExpr::Named("bool".to_string())),
                    "cmp_ord" => return Some(TypeExpr::Named("i32".to_string())),
                    "fast_hash_of" | "hash_of" | "sip_hash_of" => {
                        return Some(TypeExpr::Named("u64".to_string()));
                    }
                    "BufU8::new" | "BufU8::with_cap" | "BufU8::zeros" => {
                        return Some(TypeExpr::Buf(Box::new(TypeExpr::Named("u8".to_string()))));
                    }
                    "BufU16::new" | "BufU16::with_cap" | "BufU16::zeros" => {
                        return Some(TypeExpr::Buf(Box::new(TypeExpr::Named("u16".to_string()))));
                    }
                    "BufU32::new" | "BufU32::with_cap" | "BufU32::zeros" => {
                        return Some(TypeExpr::Buf(Box::new(TypeExpr::Named("u32".to_string()))));
                    }
                    "BufU64::new" | "BufU64::with_cap" | "BufU64::zeros" => {
                        return Some(TypeExpr::Buf(Box::new(TypeExpr::Named("u64".to_string()))));
                    }
                    "BufU128::new" | "BufU128::with_cap" | "BufU128::zeros" => {
                        return Some(TypeExpr::Buf(Box::new(TypeExpr::Named("u128".to_string()))));
                    }
                    "BufUsize::new" | "BufUsize::with_cap" | "BufUsize::zeros" => {
                        return Some(TypeExpr::Buf(Box::new(TypeExpr::Named("usize".to_string()))));
                    }
                    "BufI8::new" | "BufI8::with_cap" | "BufI8::zeros" => {
                        return Some(TypeExpr::Buf(Box::new(TypeExpr::Named("i8".to_string()))));
                    }
                    "BufI16::new" | "BufI16::with_cap" | "BufI16::zeros" => {
                        return Some(TypeExpr::Buf(Box::new(TypeExpr::Named("i16".to_string()))));
                    }
                    "BufI32::new" | "BufI32::with_cap" | "BufI32::zeros" => {
                        return Some(TypeExpr::Buf(Box::new(TypeExpr::Named("i32".to_string()))));
                    }
                    "BufI64::new" | "BufI64::with_cap" | "BufI64::zeros" => {
                        return Some(TypeExpr::Buf(Box::new(TypeExpr::Named("i64".to_string()))));
                    }
                    "BufI128::new" | "BufI128::with_cap" | "BufI128::zeros" => {
                        return Some(TypeExpr::Buf(Box::new(TypeExpr::Named("i128".to_string()))));
                    }
                    "BufF32::new" | "BufF32::with_cap" | "BufF32::zeros" => {
                        return Some(TypeExpr::Buf(Box::new(TypeExpr::Named("f32".to_string()))));
                    }
                    "BufF64::new" | "BufF64::with_cap" | "BufF64::zeros" => {
                        return Some(TypeExpr::Buf(Box::new(TypeExpr::Named("f64".to_string()))));
                    }
                    "Some" | "Option::Some" if args.len() == 1 => {
                        let inner = self.infer_expr_type(&args[0].expr, env, include_bare_int)?;
                        return Some(TypeExpr::Generic {
                            name: "Option".to_string(),
                            args: vec![inner],
                        });
                    }
                    "min" | "max" if args.len() == 2 => {
                        return self
                            .infer_expr_type(&args[0].expr, env, false)
                            .or_else(|| self.infer_expr_type(&args[1].expr, env, false))
                            .or_else(|| {
                                if include_bare_int {
                                    self.infer_expr_type(&args[0].expr, env, true)
                                } else {
                                    None
                                }
                            });
                    }
                    "old" if args.len() == 1 => {
                        return self.infer_expr_type(&args[0].expr, env, include_bare_int);
                    }
                    _ => {}
                }
                if let Some((_, ret)) = self.concrete_fns.get(callee) {
                    return Some(ret.clone());
                }
                if let Some((ty_name, mname)) = callee.split_once("::") {
                    if let Some((_, ret)) =
                        self.concrete_methods.get(&(ty_name.to_string(), mname.to_string()))
                    {
                        return Some(ret.clone());
                    }
                }
                if let Some((tparams, ptys, ret_ty)) = self.all_generic_fn_sigs.get(callee) {
                    let mut subst = BTreeMap::new();
                    if !type_args.is_empty() && type_args.len() == tparams.len() {
                        for (tp, ta) in tparams.iter().zip(type_args.iter()) {
                            subst.insert(tp.clone(), normalize_type_arg(ta));
                        }
                    } else {
                        for (a, pty) in args.iter().zip(ptys.iter()) {
                            if !is_bare_int_literal(&a.expr) {
                                if let Some(at) = self.infer_expr_type(&a.expr, env, false) {
                                    self.unify(pty, &at, tparams, &mut subst);
                                }
                            }
                        }
                        if include_bare_int {
                            for (a, pty) in args.iter().zip(ptys.iter()) {
                                if let Some(at) = self.infer_expr_type(&a.expr, env, true) {
                                    self.unify(pty, &at, tparams, &mut subst);
                                }
                            }
                        }
                    }
                    if tparams.iter().all(|tp| subst.contains_key(tp)) {
                        return Some(subst_type(ret_ty, &subst));
                    }
                }
                None
            }
            ExprKind::MethodCall { receiver, method, .. } => {
                let rt = self.infer_expr_type(receiver, env, include_bare_int)?;
                match (method.as_str(), &rt) {
                    ("as_slice" | "slice", TypeExpr::Buf(et) | TypeExpr::Slice(et) | TypeExpr::Array(et, _)) => {
                        Some(TypeExpr::Slice(et.clone()))
                    }
                    ("pop", TypeExpr::Buf(et)) => Some((**et).clone()),
                    ("pop_opt", TypeExpr::Buf(et)) => Some(TypeExpr::Generic {
                        name: "Option".to_string(),
                        args: vec![(**et).clone()],
                    }),
                    ("as_bytes", TypeExpr::Named(s)) if s == "str" => {
                        Some(TypeExpr::Slice(Box::new(TypeExpr::Named("u8".to_string()))))
                    }
                    ("load_u32_le", _) => Some(TypeExpr::Named("u32".to_string())),
                    ("load_u64_le", _) => Some(TypeExpr::Named("u64".to_string())),
                    ("is_some" | "is_none" | "is_ok" | "is_err", _) => {
                        Some(TypeExpr::Named("bool".to_string()))
                    }
                    (_, TypeExpr::Named(sn)) => self
                        .concrete_methods
                        .get(&(sn.clone(), method.clone()))
                        .map(|(_, ret)| ret.clone()),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn instantiate_fn(&mut self, name: &str, cargs: &[TypeExpr], span: Span) -> String {
        let norm_args: Vec<TypeExpr> = cargs.iter().map(normalize_type_arg).collect();
        let depth = 1 + norm_args.iter().map(type_depth).max().unwrap_or(0);
        if depth > MAX_PROOF_MONO_DEPTH {
            self.diags.push(Diag::error(
                "F401",
                span,
                format!("generic instantiation depth limit exceeded for `{name}`"),
            ));
            return name.to_string();
        }
        let mangled = mangle_generic_fn(name, &norm_args);
        self.instantiated_templates.insert(name.to_string());
        if self.instantiated_fns.contains(&mangled) {
            return mangled;
        }
        if self.instantiated_fns.len() >= MAX_PROOF_MONO_INSTANTIATIONS {
            self.diags.push(Diag::error(
                "F401",
                span,
                format!("generic instantiation limit exceeded for `{name}`"),
            ));
            return mangled;
        }
        let Some(tmpl) = self.relevant_templates.get(name).cloned() else {
            return name.to_string();
        };
        if tmpl.type_params.len() != norm_args.len() {
            self.diags.push(Diag::error(
                "F401",
                span,
                format!(
                    "generic function `{name}` expects {} type argument(s), got {}",
                    tmpl.type_params.len(),
                    norm_args.len()
                ),
            ));
            return mangled;
        }

        // Strictly validate every concrete type argument for verified generic templates so
        // unsupported types (`f32`, `f64`, `str`, `Box`, etc.) can NEVER
        // sneak through a generic instantiation (even as phantom type parameters).
        if self.verified_templates.contains(name) {
            for (tp, carg) in tmpl.type_params.iter().zip(norm_args.iter()) {
                if let Err(msg) = validate_verified_type(
                    carg,
                    &self.structs,
                    &self.enums,
                    &[],
                    true,
                    false,
                    false,
                ) {
                    self.diags.push(Diag::error(
                        "F401",
                        span,
                        format!(
                            "verified generic function `{name}` instantiated with `{tp} = {}`: {msg}",
                            format_type_expr(carg)
                        ),
                    ));
                    self.instantiated_fns.insert(mangled.clone());
                    return mangled;
                }
            }
        }

        self.instantiated_fns.insert(mangled.clone());
        if self.verified_templates.contains(name) {
            self.proven_verified_instances.insert(mangled.clone());
        }
        let subst: BTreeMap<String, TypeExpr> = tmpl
            .type_params
            .iter()
            .cloned()
            .zip(norm_args)
            .collect();
        let mut inst = tmpl;
        inst.name = mangled.clone();
        inst.type_params.clear();
        subst_fn_decl(&mut inst, &subst);
        self.concrete_fns.insert(
            mangled.clone(),
            (
                inst.params.iter().map(|p| p.ty.clone()).collect(),
                inst.ret_ty.clone(),
            ),
        );
        self.worklist.push_back(inst);
        mangled
    }

    fn rewrite_fn(&mut self, f: &mut FnDecl) {
        let mut env = TyEnv {
            vars: BTreeMap::new(),
            ret_ty: f.ret_ty.clone(),
        };
        for p in &f.params {
            env.vars.insert(p.name.clone(), p.ty.clone());
        }
        for req in &mut f.requires {
            self.rewrite_expr(req, &mut env, Some(&TypeExpr::Named("bool".to_string())));
        }
        let prev_res = env.vars.insert("result".to_string(), f.ret_ty.clone());
        for ens in &mut f.ensures {
            self.rewrite_expr(ens, &mut env, Some(&TypeExpr::Named("bool".to_string())));
        }
        if let Some(old) = prev_res {
            env.vars.insert("result".to_string(), old);
        } else {
            env.vars.remove("result");
        }
        if let Some(dec) = &mut f.decreases {
            self.rewrite_expr(dec, &mut env, None);
        }
        let ret_exp = if matches!(&f.ret_ty, TypeExpr::Named(s) if s == "void" || s == "()" || s == "unit")
        {
            None
        } else {
            Some(f.ret_ty.clone())
        };
        self.rewrite_block(&mut f.body, &mut env, ret_exp.as_ref());
    }

    fn rewrite_block(&mut self, blk: &mut Block, env: &mut TyEnv, expected: Option<&TypeExpr>) {
        let saved = env.vars.clone();
        for stmt in &mut blk.stmts {
            self.rewrite_stmt(stmt, env);
        }
        if let Some(tail) = &mut blk.tail {
            self.rewrite_expr(tail, env, expected);
        }
        env.vars = saved;
    }

    fn rewrite_stmt(&mut self, stmt: &mut Stmt, env: &mut TyEnv) {
        match stmt {
            Stmt::Let { name, ty, init, .. } => {
                let exp = ty.as_ref().map(normalize_type_arg);
                self.rewrite_expr(init, env, exp.as_ref());
                let inferred = exp
                    .or_else(|| self.infer_expr_type(init, env, true));
                if let Some(t) = inferred {
                    env.vars.insert(name.clone(), t);
                }
            }
            Stmt::Assign { target, value, .. } => {
                let lhs_ty = match target {
                    LValue::Var(n, _) => env.vars.get(n).cloned(),
                    LValue::Field { base, field, .. } => {
                        if let Some(TypeExpr::Named(sn)) = env.vars.get(base) {
                            self.struct_fields
                                .get(sn)
                                .and_then(|fs| fs.iter().find(|(fn_, _)| fn_ == field).map(|(_, t)| t.clone()))
                        } else {
                            None
                        }
                    }
                    LValue::Index { base, index, .. } => {
                        self.rewrite_expr(index, env, Some(&TypeExpr::Named("usize".to_string())));
                        match env.vars.get(base) {
                            Some(TypeExpr::Buf(et) | TypeExpr::Slice(et) | TypeExpr::Array(et, _)) => {
                                Some((**et).clone())
                            }
                            _ => None,
                        }
                    }
                    LValue::FieldIndex { base, field, index, .. } => {
                        self.rewrite_expr(index, env, Some(&TypeExpr::Named("usize".to_string())));
                        if let Some(TypeExpr::Named(sn)) = env.vars.get(base) {
                            self.struct_fields.get(sn).and_then(|fs| {
                                fs.iter().find(|(fn_, _)| fn_ == field).and_then(|(_, t)| match t {
                                    TypeExpr::Buf(et) | TypeExpr::Slice(et) | TypeExpr::Array(et, _) => {
                                        Some((**et).clone())
                                    }
                                    _ => None,
                                })
                            })
                        } else {
                            None
                        }
                    }
                    LValue::Place(e, _) => {
                        self.rewrite_expr(e, env, None);
                        None
                    }
                };
                self.rewrite_expr(value, env, lhs_ty.as_ref());
            }
            Stmt::While { cond, invariants, decreases, body, .. } => {
                self.rewrite_expr(cond, env, Some(&TypeExpr::Named("bool".to_string())));
                for inv in invariants {
                    self.rewrite_expr(inv, env, Some(&TypeExpr::Named("bool".to_string())));
                }
                if let Some(d) = decreases {
                    self.rewrite_expr(d, env, None);
                }
                self.rewrite_block(body, env, None);
            }
            Stmt::WhileLet { pat, scrutinee, body, .. } => {
                self.rewrite_expr(scrutinee, env, None);
                let saved = env.vars.clone();
                if let Some(st) = self.infer_expr_type(scrutinee, env, false) {
                    self.bind_pattern_vars(pat, &st, env);
                }
                self.rewrite_block(body, env, None);
                env.vars = saved;
            }
            Stmt::ForRange { var, lo, hi, invariants, body, .. } => {
                self.rewrite_expr(lo, env, Some(&TypeExpr::Named("usize".to_string())));
                self.rewrite_expr(hi, env, Some(&TypeExpr::Named("usize".to_string())));
                let saved = env.vars.clone();
                env.vars.insert(var.clone(), TypeExpr::Named("usize".to_string()));
                for inv in invariants {
                    self.rewrite_expr(inv, env, Some(&TypeExpr::Named("bool".to_string())));
                }
                self.rewrite_block(body, env, None);
                env.vars = saved;
            }
            Stmt::If { cond, then_blk, else_blk, .. } => {
                self.rewrite_expr(cond, env, Some(&TypeExpr::Named("bool".to_string())));
                self.rewrite_block(then_blk, env, None);
                if let Some(eb) = else_blk {
                    self.rewrite_block(eb, env, None);
                }
            }
            Stmt::IfLet { pat, scrutinee, then_blk, else_blk, .. } => {
                self.rewrite_expr(scrutinee, env, None);
                let saved = env.vars.clone();
                if let Some(st) = self.infer_expr_type(scrutinee, env, false) {
                    self.bind_pattern_vars(pat, &st, env);
                }
                self.rewrite_block(then_blk, env, None);
                env.vars = saved;
                if let Some(eb) = else_blk {
                    self.rewrite_block(eb, env, None);
                }
            }
            Stmt::Defer { body, .. }
            | Stmt::Scope { body, .. }
            | Stmt::Spawn { body, .. }
            | Stmt::Provide { body, .. } => self.rewrite_block(body, env, None),
            Stmt::Check { cond, .. } => {
                self.rewrite_expr(cond, env, Some(&TypeExpr::Named("bool".to_string())));
            }
            Stmt::Assert { pred, witnesses, .. } => {
                self.rewrite_expr(pred, env, Some(&TypeExpr::Named("bool".to_string())));
                for w in witnesses {
                    self.rewrite_expr(w, env, None);
                }
            }
            Stmt::Witness { exprs, .. } => {
                for w in exprs {
                    self.rewrite_expr(w, env, None);
                }
            }
            Stmt::UseLemma { args, .. } => {
                for a in args {
                    self.rewrite_expr(a, env, None);
                }
            }
            Stmt::Return { value: Some(v), .. } => {
                let rt = env.ret_ty.clone();
                self.rewrite_expr(v, env, Some(&rt));
            }
            Stmt::Return { value: None, .. } | Stmt::Break(_, _) | Stmt::Continue(_, _) => {}
            Stmt::Expr { expr, .. } => self.rewrite_expr(expr, env, None),
        }
    }

    fn rewrite_expr(&mut self, expr: &mut Expr, env: &mut TyEnv, expected: Option<&TypeExpr>) {
        let span = expr.span;
        match &mut expr.kind {
            ExprKind::Binary { op, lhs, rhs } => {
                let side_exp = match op {
                    BinOp::Eq
                    | BinOp::Ne
                    | BinOp::Lt
                    | BinOp::Le
                    | BinOp::Gt
                    | BinOp::Ge => None,
                    BinOp::And | BinOp::Or | BinOp::Implies => {
                        Some(TypeExpr::Named("bool".to_string()))
                    }
                    _ => expected.cloned(),
                };
                self.rewrite_expr(lhs, env, side_exp.as_ref());
                let rhs_exp = if matches!(op, BinOp::And | BinOp::Or | BinOp::Implies) {
                    Some(TypeExpr::Named("bool".to_string()))
                } else {
                    self.infer_expr_type(lhs, env, false).or(side_exp)
                };
                self.rewrite_expr(rhs, env, rhs_exp.as_ref());
            }
            ExprKind::Not(x) => self.rewrite_expr(x, env, expected),
            ExprKind::Neg(x) => self.rewrite_expr(x, env, expected),
            ExprKind::Deref(x) | ExprKind::Try(x) | ExprKind::Cast { expr: x, .. } => {
                self.rewrite_expr(x, env, None);
            }
            ExprKind::Field { base, .. } => self.rewrite_expr(base, env, None),
            ExprKind::Index { base, index } => {
                self.rewrite_expr(base, env, None);
                self.rewrite_expr(index, env, Some(&TypeExpr::Named("usize".to_string())));
            }
            ExprKind::SliceRange { base, lo, hi } => {
                self.rewrite_expr(base, env, None);
                self.rewrite_expr(lo, env, Some(&TypeExpr::Named("usize".to_string())));
                self.rewrite_expr(hi, env, Some(&TypeExpr::Named("usize".to_string())));
            }
            ExprKind::ArrayLit(es) | ExprKind::Tuple(es) | ExprKind::EnumLit { payloads: es, .. } => {
                for x in es {
                    self.rewrite_expr(x, env, None);
                }
            }
            ExprKind::ArrayRepeat { val, .. } => self.rewrite_expr(val, env, None),
            ExprKind::StructLit { fields, .. } => {
                for (_, fe) in fields {
                    self.rewrite_expr(fe, env, None);
                }
            }
            ExprKind::Block(b) => self.rewrite_block(b, env, expected),
            ExprKind::If { cond, then_blk, else_blk } => {
                self.rewrite_expr(cond, env, Some(&TypeExpr::Named("bool".to_string())));
                self.rewrite_block(then_blk, env, expected);
                if let Some(eb) = else_blk {
                    self.rewrite_block(eb, env, expected);
                }
            }
            ExprKind::IfLet { pat, scrutinee, then_blk, else_blk } => {
                self.rewrite_expr(scrutinee, env, None);
                let saved = env.vars.clone();
                if let Some(st) = self.infer_expr_type(scrutinee, env, false) {
                    self.bind_pattern_vars(pat, &st, env);
                }
                self.rewrite_block(then_blk, env, expected);
                env.vars = saved;
                if let Some(eb) = else_blk {
                    self.rewrite_block(eb, env, expected);
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                self.rewrite_expr(scrutinee, env, None);
                let scr_ty = self.infer_expr_type(scrutinee, env, false);
                for arm in arms {
                    let saved = env.vars.clone();
                    if let Some(ref st) = scr_ty {
                        self.bind_pattern_vars(&arm.pat, st, env);
                    }
                    if let Some(g) = &mut arm.guard {
                        self.rewrite_expr(g, env, Some(&TypeExpr::Named("bool".to_string())));
                    }
                    self.rewrite_expr(&mut arm.body, env, expected);
                    env.vars = saved;
                }
            }
            ExprKind::Forall { var, lo, hi, body, .. }
            | ExprKind::Exists { var, lo, hi, body, .. } => {
                self.rewrite_expr(lo, env, Some(&TypeExpr::Named("usize".to_string())));
                self.rewrite_expr(hi, env, Some(&TypeExpr::Named("usize".to_string())));
                let saved = env.vars.clone();
                env.vars.insert(var.clone(), TypeExpr::Named("usize".to_string()));
                self.rewrite_expr(body, env, Some(&TypeExpr::Named("bool".to_string())));
                env.vars = saved;
            }
            ExprKind::MethodCall { receiver, args, .. } => {
                self.rewrite_expr(receiver, env, None);
                for a in args {
                    self.rewrite_expr(&mut a.expr, env, None);
                }
            }
            ExprKind::Call { callee, type_args, args } => {
                if let Some(tmpl) = self.relevant_templates.get(callee.as_str()).cloned() {
                    let cargs: Vec<TypeExpr> = if !type_args.is_empty() {
                        type_args.iter().map(normalize_type_arg).collect()
                    } else {
                        let mut subst = BTreeMap::new();
                        if let Some(exp) = expected {
                            self.unify(&tmpl.ret_ty, exp, &tmpl.type_params, &mut subst);
                        }
                        // First pass: rewrite & unify non-bare-integer-literal arguments so e.g.
                        // `clamp(0, a_u8, 100)` binds `T = u8` rather than `u64`.
                        for (a, p) in args.iter_mut().zip(tmpl.params.iter()) {
                            let pexp = subst_type(&p.ty, &subst);
                            let pexp_opt = if has_unresolved_param(&pexp, &tmpl.type_params) {
                                None
                            } else {
                                Some(pexp)
                            };
                            self.rewrite_expr(&mut a.expr, env, pexp_opt.as_ref());
                            if !is_bare_int_literal(&a.expr) {
                                if let Some(at) = self.infer_expr_type(&a.expr, env, false) {
                                    self.unify(&p.ty, &at, &tmpl.type_params, &mut subst);
                                }
                            }
                        }
                        // Second pass: unify any remaining type params from bare literals.
                        for (a, p) in args.iter().zip(tmpl.params.iter()) {
                            if let Some(at) = self.infer_expr_type(&a.expr, env, true) {
                                self.unify(&p.ty, &at, &tmpl.type_params, &mut subst);
                            }
                        }
                        let mut inferred_cargs = Vec::with_capacity(tmpl.type_params.len());
                        let mut missing_tp = false;
                        for tp in &tmpl.type_params {
                            if let Some(t) = subst.get(tp) {
                                inferred_cargs.push(t.clone());
                            } else {
                                self.diags.push(Diag::error(
                                    "F401",
                                    span,
                                    format!(
                                        "cannot infer concrete type argument `{tp}` for call to generic verified function `{callee}`; pass explicit type arguments (e.g. `{callee}::<T>(...)`) or annotate the argument"
                                    ),
                                ));
                                missing_tp = true;
                            }
                        }
                        if missing_tp {
                            return;
                        }
                        inferred_cargs
                    };
                    let mangled = self.instantiate_fn(callee, &cargs, span);
                    if let Some((ptys, _)) = self.concrete_fns.get(&mangled).cloned() {
                        for (i, a) in args.iter_mut().enumerate() {
                            self.rewrite_expr(&mut a.expr, env, ptys.get(i));
                        }
                    } else {
                        for a in args.iter_mut() {
                            self.rewrite_expr(&mut a.expr, env, None);
                        }
                    }
                    *callee = mangled;
                    type_args.clear();
                    return;
                }
                if let Some((ptys, _)) = self.concrete_fns.get(callee.as_str()).cloned() {
                    for (i, a) in args.iter_mut().enumerate() {
                        self.rewrite_expr(&mut a.expr, env, ptys.get(i));
                    }
                } else {
                    for a in args.iter_mut() {
                        self.rewrite_expr(&mut a.expr, env, None);
                    }
                }
            }
            _ => {}
        }
    }
    fn bind_pattern_vars(&self, pat: &MatchPat, ty: &TypeExpr, env: &mut TyEnv) {
        match pat {
            MatchPat::Bind(name, _) if name != "_" => {
                env.vars.insert(name.clone(), ty.clone());
            }
            MatchPat::Variant { variant, binds, .. } => match ty {
                TypeExpr::Generic { name, args } if name == "Option" && args.len() == 1 => {
                    if variant == "Some" {
                        if let Some(b0) = binds.first() {
                            self.bind_pattern_vars(b0, &args[0], env);
                        }
                    }
                }
                TypeExpr::Generic { name, args } if name == "Result" && args.len() == 2 => {
                    if variant == "Ok" {
                        if let Some(b0) = binds.first() {
                            self.bind_pattern_vars(b0, &args[0], env);
                        }
                    } else if variant == "Err" {
                        if let Some(b0) = binds.first() {
                            self.bind_pattern_vars(b0, &args[1], env);
                        }
                    }
                }
                TypeExpr::Named(en) => {
                    if let Some(ed) = self.enums.get(en) {
                        if let Some(vd) = ed.variants.iter().find(|v| v.name == *variant) {
                            for (b, pt) in binds.iter().zip(vd.payloads.iter()) {
                                self.bind_pattern_vars(b, pt, env);
                            }
                        }
                    }
                }
                TypeExpr::Generic { name: en, args } => {
                    if let Some(ed) = self.enums.get(en) {
                        if ed.type_params.len() == args.len() {
                            let subst: BTreeMap<String, TypeExpr> =
                                ed.type_params.iter().cloned().zip(args.iter().cloned()).collect();
                            if let Some(vd) = ed.variants.iter().find(|v| v.name == *variant) {
                                for (b, pt) in binds.iter().zip(vd.payloads.iter()) {
                                    let ct = subst_type(pt, &subst);
                                    self.bind_pattern_vars(b, &ct, env);
                                }
                            }
                        }
                    }
                }
                _ => {}
            },
            _ => {}
        }
    }
}

fn has_unresolved_param(te: &TypeExpr, tparams: &[String]) -> bool {
    match te {
        TypeExpr::Named(n) => tparams.iter().any(|tp| tp == n),
        TypeExpr::Slice(x) | TypeExpr::Buf(x) | TypeExpr::Box(x) | TypeExpr::Array(x, _) => {
            has_unresolved_param(x, tparams)
        }
        TypeExpr::Generic { args, .. } => args.iter().any(|a| has_unresolved_param(a, tparams)),
        TypeExpr::FnPtr { params, ret, .. } => {
            params.iter().any(|p| has_unresolved_param(p, tparams))
                || has_unresolved_param(ret, tparams)
        }
        TypeExpr::Refined { .. } => false,
    }
}

fn subst_type(te: &TypeExpr, subst: &BTreeMap<String, TypeExpr>) -> TypeExpr {
    match te {
        TypeExpr::Named(n) => subst.get(n).cloned().unwrap_or_else(|| te.clone()),
        TypeExpr::Slice(inner) => TypeExpr::Slice(Box::new(subst_type(inner, subst))),
        TypeExpr::Buf(inner) => TypeExpr::Buf(Box::new(subst_type(inner, subst))),
        TypeExpr::Box(inner) => TypeExpr::Box(Box::new(subst_type(inner, subst))),
        TypeExpr::Array(inner, n) => TypeExpr::Array(Box::new(subst_type(inner, subst)), *n),
        TypeExpr::Generic { name, args } => TypeExpr::Generic {
            name: name.clone(),
            args: args.iter().map(|a| subst_type(a, subst)).collect(),
        },
        TypeExpr::FnPtr { is_extern_c, params, ret } => TypeExpr::FnPtr {
            is_extern_c: *is_extern_c,
            params: params.iter().map(|p| subst_type(p, subst)).collect(),
            ret: Box::new(subst_type(ret, subst)),
        },
        TypeExpr::Refined { .. } => te.clone(),
    }
}

fn subst_fn_decl(f: &mut FnDecl, subst: &BTreeMap<String, TypeExpr>) {
    for p in &mut f.params {
        p.ty = subst_type(&p.ty, subst);
    }
    f.ret_ty = subst_type(&f.ret_ty, subst);
    for req in &mut f.requires {
        subst_expr(req, subst);
    }
    for ens in &mut f.ensures {
        subst_expr(ens, subst);
    }
    if let Some(dec) = &mut f.decreases {
        subst_expr(dec, subst);
    }
    subst_block(&mut f.body, subst);
    if let Some(steps) = &mut f.proof {
        subst_proof_steps(steps, subst);
    }
}

fn subst_proof_steps(steps: &mut [ProofStep], subst: &BTreeMap<String, TypeExpr>) {
    for s in steps {
        match s {
            ProofStep::Assert { pred, witnesses, .. } => {
                subst_expr(pred, subst);
                for w in witnesses {
                    subst_expr(w, subst);
                }
            }
            ProofStep::Witness { expr, .. } => subst_expr(expr, subst),
            ProofStep::UseLemma { args, .. } => {
                for a in args {
                    subst_expr(a, subst);
                }
            }
            ProofStep::ByCases { cond, then_steps, else_steps, .. } => {
                subst_expr(cond, subst);
                subst_proof_steps(then_steps, subst);
                if let Some(es) = else_steps {
                    subst_proof_steps(es, subst);
                }
            }
            ProofStep::Induction { base_steps, step_steps, .. } => {
                subst_proof_steps(base_steps, subst);
                subst_proof_steps(step_steps, subst);
            }
            ProofStep::Tactic(_, _) | ProofStep::Intro { .. } | ProofStep::Sorry(_) => {}
        }
    }
}

fn subst_block(blk: &mut Block, subst: &BTreeMap<String, TypeExpr>) {
    for s in &mut blk.stmts {
        subst_stmt(s, subst);
    }
    if let Some(t) = &mut blk.tail {
        subst_expr(t, subst);
    }
}

fn subst_stmt(stmt: &mut Stmt, subst: &BTreeMap<String, TypeExpr>) {
    match stmt {
        Stmt::Let { ty, init, .. } => {
            if let Some(t) = ty {
                *t = subst_type(t, subst);
            }
            subst_expr(init, subst);
        }
        Stmt::Assign { target, value, .. } => {
            match target {
                LValue::Index { index, .. } | LValue::FieldIndex { index, .. } => {
                    subst_expr(index, subst);
                }
                LValue::Place(e, _) => subst_expr(e, subst),
                _ => {}
            }
            subst_expr(value, subst);
        }
        Stmt::While { cond, invariants, decreases, body, .. } => {
            subst_expr(cond, subst);
            for inv in invariants {
                subst_expr(inv, subst);
            }
            if let Some(d) = decreases {
                subst_expr(d, subst);
            }
            subst_block(body, subst);
        }
        Stmt::WhileLet { pat, scrutinee, body, .. } => {
            subst_pat(pat, subst);
            subst_expr(scrutinee, subst);
            subst_block(body, subst);
        }
        Stmt::ForRange { lo, hi, invariants, body, .. } => {
            subst_expr(lo, subst);
            subst_expr(hi, subst);
            for inv in invariants {
                subst_expr(inv, subst);
            }
            subst_block(body, subst);
        }
        Stmt::If { cond, then_blk, else_blk, .. } => {
            subst_expr(cond, subst);
            subst_block(then_blk, subst);
            if let Some(eb) = else_blk {
                subst_block(eb, subst);
            }
        }
        Stmt::IfLet { pat, scrutinee, then_blk, else_blk, .. } => {
            subst_pat(pat, subst);
            subst_expr(scrutinee, subst);
            subst_block(then_blk, subst);
            if let Some(eb) = else_blk {
                subst_block(eb, subst);
            }
        }
        Stmt::Defer { body, .. }
        | Stmt::Scope { body, .. }
        | Stmt::Spawn { body, .. }
        | Stmt::Provide { body, .. } => subst_block(body, subst),
        Stmt::Check { cond, .. } => subst_expr(cond, subst),
        Stmt::Assert { pred, witnesses, .. } => {
            subst_expr(pred, subst);
            for w in witnesses {
                subst_expr(w, subst);
            }
        }
        Stmt::Witness { exprs, .. } => {
            for w in exprs {
                subst_expr(w, subst);
            }
        }
        Stmt::UseLemma { args, .. } => {
            for a in args {
                subst_expr(a, subst);
            }
        }
        Stmt::Return { value: Some(v), .. } | Stmt::Expr { expr: v, .. } => subst_expr(v, subst),
        Stmt::Return { value: None, .. } | Stmt::Break(_, _) | Stmt::Continue(_, _) => {}
    }
}

fn subst_pat(pat: &mut MatchPat, subst: &BTreeMap<String, TypeExpr>) {
    match pat {
        MatchPat::Variant { type_args, binds, .. } => {
            for ta in type_args {
                *ta = subst_type(ta, subst);
            }
            for b in binds {
                subst_pat(b, subst);
            }
        }
        MatchPat::Tuple(ps, _) => {
            for p in ps {
                subst_pat(p, subst);
            }
        }
        _ => {}
    }
}

fn subst_expr(expr: &mut Expr, subst: &BTreeMap<String, TypeExpr>) {
    match &mut expr.kind {
        ExprKind::Cast { expr: inner, ty } => {
            subst_expr(inner, subst);
            *ty = subst_type(ty, subst);
        }
        ExprKind::Call { type_args, args, .. } => {
            for ta in type_args {
                *ta = subst_type(ta, subst);
            }
            for a in args {
                subst_expr(&mut a.expr, subst);
            }
        }
        ExprKind::MethodCall { receiver, type_args, args, .. } => {
            subst_expr(receiver, subst);
            for ta in type_args {
                *ta = subst_type(ta, subst);
            }
            for a in args {
                subst_expr(&mut a.expr, subst);
            }
        }
        ExprKind::StructLit { type_args, fields, .. } => {
            for ta in type_args {
                *ta = subst_type(ta, subst);
            }
            for (_, fe) in fields {
                subst_expr(fe, subst);
            }
        }
        ExprKind::EnumLit { type_args, payloads, .. } => {
            for ta in type_args {
                *ta = subst_type(ta, subst);
            }
            for p in payloads {
                subst_expr(p, subst);
            }
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            subst_expr(lhs, subst);
            subst_expr(rhs, subst);
        }
        ExprKind::Not(x)
        | ExprKind::Neg(x)
        | ExprKind::Deref(x)
        | ExprKind::Try(x)
        | ExprKind::Field { base: x, .. } => subst_expr(x, subst),
        ExprKind::Index { base, index } => {
            subst_expr(base, subst);
            subst_expr(index, subst);
        }
        ExprKind::SliceRange { base, lo, hi } => {
            subst_expr(base, subst);
            subst_expr(lo, subst);
            subst_expr(hi, subst);
        }
        ExprKind::ArrayLit(es) | ExprKind::Tuple(es) => {
            for x in es {
                subst_expr(x, subst);
            }
        }
        ExprKind::ArrayRepeat { val, .. } => subst_expr(val, subst),
        ExprKind::Block(b) => subst_block(b, subst),
        ExprKind::If { cond, then_blk, else_blk } => {
            subst_expr(cond, subst);
            subst_block(then_blk, subst);
            if let Some(eb) = else_blk {
                subst_block(eb, subst);
            }
        }
        ExprKind::IfLet { pat, scrutinee, then_blk, else_blk } => {
            subst_pat(pat, subst);
            subst_expr(scrutinee, subst);
            subst_block(then_blk, subst);
            if let Some(eb) = else_blk {
                subst_block(eb, subst);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            subst_expr(scrutinee, subst);
            for arm in arms {
                subst_pat(&mut arm.pat, subst);
                if let Some(g) = &mut arm.guard {
                    subst_expr(g, subst);
                }
                subst_expr(&mut arm.body, subst);
            }
        }
        ExprKind::Forall { lo, hi, body, .. } | ExprKind::Exists { lo, hi, body, .. } => {
            subst_expr(lo, subst);
            subst_expr(hi, subst);
            subst_expr(body, subst);
        }
        _ => {}
    }
}

fn expr_mentions_any_callee(e: &Expr, names: &BTreeSet<String>) -> bool {
    match &e.kind {
        ExprKind::Call { callee, args, .. } => {
            names.contains(callee) || args.iter().any(|a| expr_mentions_any_callee(&a.expr, names))
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            expr_mentions_any_callee(receiver, names)
                || args.iter().any(|a| expr_mentions_any_callee(&a.expr, names))
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            expr_mentions_any_callee(lhs, names) || expr_mentions_any_callee(rhs, names)
        }
        ExprKind::Not(x)
        | ExprKind::Neg(x)
        | ExprKind::Deref(x)
        | ExprKind::Try(x)
        | ExprKind::Cast { expr: x, .. }
        | ExprKind::Field { base: x, .. } => expr_mentions_any_callee(x, names),
        ExprKind::Index { base, index } => {
            expr_mentions_any_callee(base, names) || expr_mentions_any_callee(index, names)
        }
        ExprKind::SliceRange { base, lo, hi } => {
            expr_mentions_any_callee(base, names)
                || expr_mentions_any_callee(lo, names)
                || expr_mentions_any_callee(hi, names)
        }
        ExprKind::StructLit { fields, .. } => {
            fields.iter().any(|(_, fe)| expr_mentions_any_callee(fe, names))
        }
        ExprKind::EnumLit { payloads, .. } => {
            payloads.iter().any(|pe| expr_mentions_any_callee(pe, names))
        }
        ExprKind::Tuple(es) | ExprKind::ArrayLit(es) => {
            es.iter().any(|x| expr_mentions_any_callee(x, names))
        }
        ExprKind::ArrayRepeat { val, .. } => expr_mentions_any_callee(val, names),
        ExprKind::Block(b) => block_mentions_any_callee(b, names),
        ExprKind::If { cond, then_blk, else_blk } => {
            expr_mentions_any_callee(cond, names)
                || block_mentions_any_callee(then_blk, names)
                || else_blk.as_ref().is_some_and(|eb| block_mentions_any_callee(eb, names))
        }
        ExprKind::IfLet { scrutinee, then_blk, else_blk, .. } => {
            expr_mentions_any_callee(scrutinee, names)
                || block_mentions_any_callee(then_blk, names)
                || else_blk.as_ref().is_some_and(|eb| block_mentions_any_callee(eb, names))
        }
        ExprKind::Match { scrutinee, arms } => {
            expr_mentions_any_callee(scrutinee, names)
                || arms.iter().any(|a| {
                    a.guard.as_ref().is_some_and(|g| expr_mentions_any_callee(g, names))
                        || expr_mentions_any_callee(&a.body, names)
                })
        }
        ExprKind::Forall { lo, hi, body, .. } | ExprKind::Exists { lo, hi, body, .. } => {
            expr_mentions_any_callee(lo, names)
                || expr_mentions_any_callee(hi, names)
                || expr_mentions_any_callee(body, names)
        }
        _ => false,
    }
}

fn block_mentions_any_callee(blk: &Block, names: &BTreeSet<String>) -> bool {
    for s in &blk.stmts {
        let hit = match s {
            Stmt::Let { init, .. } => expr_mentions_any_callee(init, names),
            Stmt::Assign { target, value, .. } => {
                let t_hit = match target {
                    LValue::Index { index, .. } | LValue::FieldIndex { index, .. } => {
                        expr_mentions_any_callee(index, names)
                    }
                    LValue::Place(p, _) => expr_mentions_any_callee(p, names),
                    _ => false,
                };
                t_hit || expr_mentions_any_callee(value, names)
            }
            Stmt::Return { value, .. } => {
                value.as_ref().is_some_and(|v| expr_mentions_any_callee(v, names))
            }
            Stmt::Expr { expr, .. } | Stmt::Check { cond: expr, .. } => {
                expr_mentions_any_callee(expr, names)
            }
            Stmt::Assert { pred, witnesses, .. } => {
                expr_mentions_any_callee(pred, names)
                    || witnesses.iter().any(|w| expr_mentions_any_callee(w, names))
            }
            Stmt::Witness { exprs, .. } | Stmt::UseLemma { args: exprs, .. } => {
                exprs.iter().any(|e| expr_mentions_any_callee(e, names))
            }
            Stmt::If { cond, then_blk, else_blk, .. } => {
                expr_mentions_any_callee(cond, names)
                    || block_mentions_any_callee(then_blk, names)
                    || else_blk.as_ref().is_some_and(|eb| block_mentions_any_callee(eb, names))
            }
            Stmt::While { cond, invariants, decreases, body, .. } => {
                expr_mentions_any_callee(cond, names)
                    || invariants.iter().any(|i| expr_mentions_any_callee(i, names))
                    || decreases.as_ref().is_some_and(|d| expr_mentions_any_callee(d, names))
                    || block_mentions_any_callee(body, names)
            }
            Stmt::ForRange { lo, hi, invariants, body, .. } => {
                expr_mentions_any_callee(lo, names)
                    || expr_mentions_any_callee(hi, names)
                    || invariants.iter().any(|i| expr_mentions_any_callee(i, names))
                    || block_mentions_any_callee(body, names)
            }
            Stmt::IfLet { scrutinee, then_blk, else_blk, .. } => {
                expr_mentions_any_callee(scrutinee, names)
                    || block_mentions_any_callee(then_blk, names)
                    || else_blk.as_ref().is_some_and(|eb| block_mentions_any_callee(eb, names))
            }
            Stmt::WhileLet { scrutinee, body, .. } => {
                expr_mentions_any_callee(scrutinee, names) || block_mentions_any_callee(body, names)
            }
            Stmt::Provide { body, .. }
            | Stmt::Scope { body, .. }
            | Stmt::Spawn { body, .. }
            | Stmt::Defer { body, .. } => block_mentions_any_callee(body, names),
            Stmt::Break(_, _) | Stmt::Continue(_, _) => false,
        };
        if hit {
            return true;
        }
    }
    blk.tail.as_ref().is_some_and(|t| expr_mentions_any_callee(t, names))
}

fn fn_mentions_any_callee(f: &FnDecl, names: &BTreeSet<String>) -> bool {
    f.requires.iter().any(|e| expr_mentions_any_callee(e, names))
        || f.ensures.iter().any(|e| expr_mentions_any_callee(e, names))
        || f.decreases.as_ref().is_some_and(|e| expr_mentions_any_callee(e, names))
        || block_mentions_any_callee(&f.body, names)
}

/// Monomorphize all used verified generic functions (and any generic wrappers transitively
/// reaching them) into concrete `foo$g$T$e` `FnDecl`s, rewriting every call site in the
/// program. Uninstantiated generic verified functions (0 call sites) remain as polymorphic
/// templates for standalone parametric verification (e.g. `std/sort.fl`).
pub(crate) fn monomorphize_verified_generics<'a>(
    prog: &'a Program,
) -> Result<(Cow<'a, Program>, BTreeSet<String>), Vec<Diag>> {
    let mut all_generic_fns: BTreeMap<String, &FnDecl> = BTreeMap::new();
    let mut verified_templates: BTreeSet<String> = BTreeSet::new();
    for item in &prog.items {
        if let Item::Fn(f) = item {
            if !f.is_spec && !f.type_params.is_empty() {
                all_generic_fns.insert(f.name.clone(), f);
                if is_verified_fn_decl(f) {
                    verified_templates.insert(f.name.clone());
                }
            }
        }
    }
    if verified_templates.is_empty() {
        return Ok((Cow::Borrowed(prog), BTreeSet::new()));
    }

    // Compute generic templates that are verified OR transitively call a verified template.
    let mut template_callees: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (name, f) in &all_generic_fns {
        let mut cs = BTreeSet::new();
        collect_callees_block(&f.body, &mut cs);
        template_callees.insert(name.clone(), cs);
    }
    let mut relevant_names: BTreeSet<String> = verified_templates.clone();
    loop {
        let mut changed = false;
        for (name, cs) in &template_callees {
            if !relevant_names.contains(name) && cs.iter().any(|c| relevant_names.contains(c)) {
                relevant_names.insert(name.clone());
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Fast zero-clone pre-scan: if no concrete item in the program even calls a verified
    // generic template (or any generic wrapper reaching one), return `Cow::Borrowed(prog)`.
    let any_relevant_call = prog.items.iter().any(|item| match item {
        Item::Fn(f) if f.type_params.is_empty() && !f.is_spec => {
            fn_mentions_any_callee(f, &relevant_names)
        }
        Item::Impl(imp) if imp.type_params.is_empty() && imp.type_args.is_empty() => imp
            .methods
            .iter()
            .any(|m| m.type_params.is_empty() && !m.is_spec && fn_mentions_any_callee(m, &relevant_names)),
        Item::Const(c) => expr_mentions_any_callee(&c.value, &relevant_names),
        Item::Test(t) => block_mentions_any_callee(&t.body, &relevant_names),
        _ => false,
    });
    if !any_relevant_call {
        return Ok((Cow::Borrowed(prog), BTreeSet::new()));
    }

    let mut ctx = ProofMonoCtx {
        structs: BTreeMap::new(),
        enums: BTreeMap::new(),
        struct_fields: BTreeMap::new(),
        generic_structs: BTreeMap::new(),
        consts: BTreeMap::new(),
        concrete_fns: BTreeMap::new(),
        all_generic_fn_sigs: BTreeMap::new(),
        concrete_methods: BTreeMap::new(),
        relevant_templates: BTreeMap::new(),
        verified_templates,
        instantiated_templates: BTreeSet::new(),
        instantiated_fns: BTreeSet::new(),
        proven_verified_instances: BTreeSet::new(),
        instantiated_list: Vec::new(),
        worklist: VecDeque::new(),
        diags: Vec::new(),
    };

    for item in &prog.items {
        match item {
            Item::Struct(s) => {
                ctx.structs.insert(s.name.clone(), s);
                if s.type_params.is_empty() {
                    ctx.struct_fields.insert(
                        s.name.clone(),
                        s.fields.iter().map(|(n, t, _)| (n.clone(), t.clone())).collect(),
                    );
                } else {
                    ctx.generic_structs.insert(
                        s.name.clone(),
                        (
                            s.type_params.clone(),
                            s.fields.iter().map(|(n, t, _)| (n.clone(), t.clone())).collect(),
                        ),
                    );
                }
            }
            Item::Enum(e) => {
                ctx.enums.insert(e.name.clone(), e);
            }
            Item::Const(c) => {
                ctx.consts.insert(c.name.clone(), c.ty.clone());
            }
            Item::Fn(f) => {
                if !f.type_params.is_empty() {
                    ctx.all_generic_fn_sigs.insert(
                        f.name.clone(),
                        (
                            f.type_params.clone(),
                            f.params.iter().map(|p| p.ty.clone()).collect(),
                            f.ret_ty.clone(),
                        ),
                    );
                    if relevant_names.contains(&f.name) {
                        ctx.relevant_templates.insert(f.name.clone(), f.clone());
                    }
                } else {
                    ctx.concrete_fns.insert(
                        f.name.clone(),
                        (f.params.iter().map(|p| p.ty.clone()).collect(), f.ret_ty.clone()),
                    );
                }
            }
            Item::ExternFn(ef) => {
                ctx.concrete_fns.insert(
                    ef.name.clone(),
                    (ef.params.iter().map(|p| p.ty.clone()).collect(), ef.ret_ty.clone()),
                );
            }
            Item::Impl(imp) => {
                for m in &imp.methods {
                    if m.type_params.is_empty() {
                        ctx.concrete_methods.insert(
                            (imp.type_name.clone(), m.name.clone()),
                            (m.params.iter().map(|p| p.ty.clone()).collect(), m.ret_ty.clone()),
                        );
                    }
                }
            }
            _ => {}
        }
    }

    // Rewrite all non-generic items first, collecting concrete generic instantiations.
    let mut rewritten_items: Vec<Item> = Vec::with_capacity(prog.items.len());
    for item in &prog.items {
        match item {
            Item::Fn(f) if f.type_params.is_empty() && !f.is_spec => {
                let mut f2 = f.clone();
                ctx.rewrite_fn(&mut f2);
                rewritten_items.push(Item::Fn(f2));
            }
            Item::Impl(imp) if imp.type_params.is_empty() && imp.type_args.is_empty() => {
                let mut imp2 = imp.clone();
                for m in &mut imp2.methods {
                    if m.type_params.is_empty() && !m.is_spec {
                        ctx.rewrite_fn(m);
                    }
                }
                rewritten_items.push(Item::Impl(imp2));
            }
            Item::Const(c) => {
                let mut c2 = c.clone();
                let mut env = TyEnv {
                    vars: BTreeMap::new(),
                    ret_ty: c2.ty.clone(),
                };
                let exp = c2.ty.clone();
                ctx.rewrite_expr(&mut c2.value, &mut env, Some(&exp));
                rewritten_items.push(Item::Const(c2));
            }
            Item::Test(t) => {
                let mut t2 = t.clone();
                let mut env = TyEnv {
                    vars: BTreeMap::new(),
                    ret_ty: TypeExpr::Named("void".to_string()),
                };
                ctx.rewrite_block(&mut t2.body, &mut env, None);
                rewritten_items.push(Item::Test(t2));
            }
            other => rewritten_items.push(other.clone()),
        }
    }

    // Process transitive generic instantiations in worklist order.
    while let Some(mut inst) = ctx.worklist.pop_front() {
        ctx.rewrite_fn(&mut inst);
        ctx.instantiated_list.push(inst);
    }

    if !ctx.diags.is_empty() {
        return Err(ctx.diags);
    }

    // Drop any generic template that has >= 1 concrete instantiation unless it is still
    // called polymorphically by a surviving uninstantiated verified template; keep
    // uninstantiated templates (e.g. standalone `std/sort.fl`) for parametric verification.
    let mut keep_poly: BTreeSet<String> = ctx
        .verified_templates
        .iter()
        .filter(|name| !ctx.instantiated_templates.contains(*name))
        .cloned()
        .collect();
    loop {
        let mut changed = false;
        let snapshot: Vec<String> = keep_poly.iter().cloned().collect();
        for name in snapshot {
            if let Some(cs) = template_callees.get(&name) {
                for callee in cs {
                    if ctx.verified_templates.contains(callee) && keep_poly.insert(callee.clone()) {
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    let mut out_items: Vec<Item> = Vec::with_capacity(rewritten_items.len() + ctx.instantiated_list.len());
    for item in rewritten_items {
        if let Item::Fn(ref f) = item {
            if !f.type_params.is_empty()
                && ctx.instantiated_templates.contains(&f.name)
                && !keep_poly.contains(&f.name)
            {
                continue;
            }
        }
        out_items.push(item);
    }
    for inst in ctx.instantiated_list {
        out_items.push(Item::Fn(inst));
    }

    Ok((Cow::Owned(Program { items: out_items }), ctx.proven_verified_instances))
}
