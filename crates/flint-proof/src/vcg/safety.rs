use super::lift::{EnumExprVal, subst_ast_expr};
use super::simd::SimdWidthSym;
use super::types::{
    EnumSchema, PayTy, IntType, LeafFieldKind, ResolvedFieldKind, SpecKind, SpecParamKind,
    VcgContext, elem_type_bounds, extract_field_path,
    format_type_expr, is_enum_ctor_callee, parse_buf_ctor, parse_opaque_buf_ctor,
    resolve_enum_schema, resolve_field_path_type, ret_leaves, struct_path_var,
};
use super::spec::subst_spec_formula;
use crate::bigint::BigInt;
use crate::logic::{Formula, Term};
use flint_core::Span;
use flint_syntax::*;

impl<'a> VcgContext<'a> {
    /// Register a local variable of struct type `st_name` (including nested structs and `Buf`/`Slice`/`[N]T` fields).
    pub(super) fn register_local_struct(&mut self, var: &str, st_name: &str) {
        self.register_ret_leaves(var, &TypeExpr::Named(st_name.to_string()));
    }

    /// Register a variable with a type that has more than one value: a struct or an array.
    pub(super) fn register_ret_leaves(&mut self, var: &str, ty: &TypeExpr) {
        if let TypeExpr::Named(st_name) = ty {
            self.var_struct_tys.insert(var.to_string(), st_name.clone());
        }
        if let Some(fields) = ret_leaves(ty, &self.structs) {
            for (path, fkind) in fields {
                let fv = struct_path_var(var, &path);
                match fkind {
                    LeafFieldKind::Scalar { ty: fit, is_unsigned, .. } => {
                        self.var_int_tys.insert(fv.clone(), fit);
                        if is_unsigned {
                            self.unsigned_vars.insert(fv);
                        }
                    }
                    LeafFieldKind::Slice { elem_ty, elem_bounds } => {
                        self.arr_bounds.insert(fv.clone(), elem_bounds);
                        self.arr_elem_int_tys.insert(fv, elem_ty);
                    }
                    LeafFieldKind::Array { len, elem_ty, elem_bounds } => {
                        self.array_lens.insert(fv.clone(), len);
                        self.arr_bounds.insert(fv.clone(), elem_bounds);
                        self.arr_elem_int_tys.insert(fv, elem_ty);
                    }
                }
            }
        }
    }

    /// The type that the method call `expr` returns.
    fn method_ret_ty(&self, expr: &Expr) -> Option<&'a TypeExpr> {
        let ExprKind::MethodCall { receiver, method, .. } = &expr.kind else {
            return None;
        };
        let (_, st) = self.resolve_struct_expr(receiver)?;
        self.methods.get(&(st, method.clone())).map(|mf| &mf.ret_ty)
    }

    /// Collect exact `IntType`, struct types, and array metadata for all alpha-renamed local `let` bindings.
    pub(super) fn collect_local_types_block(&mut self, blk: &Block) {
        for s in &blk.stmts {
            match s {
                Stmt::Let { name, ty, init, .. } => {
                    if let Some(te) = ty {
                        match te {
                            TypeExpr::Array(elem, len) => {
                                self.array_lens.insert(name.clone(), *len);
                                if let Some(b) = elem_type_bounds(elem) {
                                    self.arr_bounds.insert(name.clone(), b);
                                }
                                if let Some(eit) = IntType::from_type_expr(elem) {
                                    self.arr_elem_int_tys.insert(name.clone(), eit);
                                }
                            }
                            TypeExpr::Slice(elem) | TypeExpr::Buf(elem) => {
                                if let Some(b) = elem_type_bounds(elem) {
                                    self.arr_bounds.insert(name.clone(), b);
                                }
                                if let Some(eit) = IntType::from_type_expr(elem) {
                                    self.arr_elem_int_tys.insert(name.clone(), eit);
                                } else if matches!(
                                    te,
                                    TypeExpr::Buf(e) if matches!(e.as_ref(), TypeExpr::Named(n) if self.type_params.iter().any(|tp| tp == n))
                                ) {
                                    self.opaque_buf_vars.insert(name.clone());
                                }
                            }
                            TypeExpr::Named(st) if self.structs.contains_key(st) => {
                                let st = st.clone();
                                self.register_local_struct(name, &st);
                            }
                            other => {
                                if let Some(es) = resolve_enum_schema(other, &self.enums, &self.structs) {
                                    self.register_enum_var(name, &es);
                                } else if let Some(it) = IntType::from_type_expr(other) {
                                    self.var_int_tys.insert(name.clone(), it);
                                    if !it.is_signed() {
                                        self.unsigned_vars.insert(name.clone());
                                    }
                                }
                            }
                        }
                    } else if let ExprKind::Call { callee, type_args, .. } = &init.kind {
                        if let Some((et, _)) = parse_buf_ctor(callee, type_args) {
                            self.arr_elem_int_tys.insert(name.clone(), et);
                            self.arr_bounds.insert(name.clone(), et.bounds());
                        } else if parse_opaque_buf_ctor(callee, type_args, &self.type_params).is_some() {
                            self.opaque_buf_vars.insert(name.clone());
                        } else if let Some(cf) = self.fn_contracts.get(callee) {
                            if let TypeExpr::Buf(elem) = &cf.ret_ty {
                                if let Some(et) = IntType::from_type_expr(elem) {
                                    self.arr_elem_int_tys.insert(name.clone(), et);
                                    self.arr_bounds.insert(name.clone(), et.bounds());
                                } else if matches!(elem.as_ref(), TypeExpr::Named(n) if cf.type_params.iter().any(|tp| tp == n)) {
                                    self.opaque_buf_vars.insert(name.clone());
                                }
                            } else if ret_leaves(&cf.ret_ty, &self.structs).is_some() {
                                self.register_ret_leaves(name, &cf.ret_ty);
                            } else if let Some(es) = resolve_enum_schema(&cf.ret_ty, &self.enums, &self.structs) {
                                self.register_enum_var(name, &es);
                            } else if let Some(it) = IntType::from_type_expr(&cf.ret_ty) {
                                self.var_int_tys.insert(name.clone(), it);
                                if !it.is_signed() {
                                    self.unsigned_vars.insert(name.clone());
                                }
                            }
                        } else if let Some(es) = self.infer_enum_expr_schema(init, None) {
                            self.register_enum_var(name, &es);
                        } else if let Some(it) = self.infer_expr_int_ty(init, None) {
                            self.var_int_tys.insert(name.clone(), it);
                            if !it.is_signed() {
                                self.unsigned_vars.insert(name.clone());
                            }
                        }
                    } else if let ExprKind::StructLit { name: st, .. } = &init.kind {
                        if self.structs.contains_key(st) {
                            let st = st.clone();
                            self.register_local_struct(name, &st);
                        }
                    } else if let Some(t) = self.method_ret_ty(init).filter(|t| ret_leaves(t, &self.structs).is_some()) {
                        self.register_ret_leaves(name, t);
                    } else if let Some(es) = self.infer_enum_expr_schema(init, None) {
                        self.register_enum_var(name, &es);
                    } else if let ExprKind::Var(src) = &init.kind {
                        if let Some(st) = self.var_struct_tys.get(src).cloned() {
                            self.register_local_struct(name, &st);
                        } else if let Some(&et) = self.arr_elem_int_tys.get(src) {
                            self.arr_elem_int_tys.insert(name.clone(), et);
                            if let Some(b) = self.arr_bounds.get(src).cloned() {
                                self.arr_bounds.insert(name.clone(), b);
                            }
                            if let Some(&len) = self.array_lens.get(src) {
                                self.array_lens.insert(name.clone(), len);
                            }
                        } else if self.opaque_buf_vars.contains(src) {
                            self.opaque_buf_vars.insert(name.clone());
                        } else if let Some(it) = self.infer_expr_int_ty(init, None) {
                            self.var_int_tys.insert(name.clone(), it);
                            if !it.is_signed() {
                                self.unsigned_vars.insert(name.clone());
                            }
                        }
                    } else if let Some(it) = self.infer_expr_int_ty(init, None) {
                        self.var_int_tys.insert(name.clone(), it);
                        if !it.is_signed() {
                            self.unsigned_vars.insert(name.clone());
                        }
                    } else if is_pure_lit(init) {
                        let it = lit_int_ty(&[init]);
                        self.var_int_tys.insert(name.clone(), it);
                        if !it.is_signed() {
                            self.unsigned_vars.insert(name.clone());
                        }
                    }
                    self.collect_local_types_expr(init);
                }
                Stmt::ForRange { var, lo, hi, body, .. } => {
                    self.collect_local_types_expr(lo);
                    self.collect_local_types_expr(hi);
                    self.var_int_tys.insert(var.clone(), IntType::Usize);
                    self.unsigned_vars.insert(var.clone());
                    self.collect_local_types_block(body);
                }
                Stmt::While { body, .. } | Stmt::Provide { body, .. } => {
                    self.collect_local_types_block(body);
                }
                Stmt::If { then_blk, else_blk, .. } => {
                    self.collect_local_types_block(then_blk);
                    if let Some(eb) = else_blk {
                        self.collect_local_types_block(eb);
                    }
                }
                Stmt::IfLet { pat, scrutinee, then_blk, else_blk, .. } => {
                    self.collect_local_types_expr(scrutinee);
                    self.collect_pat_types(pat, scrutinee);
                    self.collect_local_types_block(then_blk);
                    if let Some(eb) = else_blk {
                        self.collect_local_types_block(eb);
                    }
                }
                Stmt::Expr { expr, .. } => self.collect_local_types_expr(expr),
                Stmt::Assign { value, .. } => self.collect_local_types_expr(value),
                Stmt::Return { value: Some(v), .. } => self.collect_local_types_expr(v),
                _ => {}
            }
        }
        if let Some(tail) = &blk.tail {
            self.collect_local_types_expr(tail);
        }
    }

    pub(super) fn collect_pat_types(&mut self, pat: &MatchPat, scrutinee: &Expr) {
        let scrut_enum = self.infer_enum_expr_schema(scrutinee, None);
        let scrut_int = if scrut_enum.is_none() {
            self.infer_expr_int_ty(scrutinee, None)
        } else {
            None
        };
        self.collect_pat_types_with(pat, scrut_enum.as_ref(), scrut_int);
    }

    fn collect_pat_types_with(
        &mut self,
        pat: &MatchPat,
        scrut_enum: Option<&EnumSchema>,
        scrut_int: Option<IntType>,
    ) {
        match pat {
            MatchPat::Bind(name, _) if name != "_" => {
                if let Some(es) = scrut_enum {
                    self.register_enum_var(name, es);
                } else if let Some(it) = scrut_int {
                    self.var_int_tys.insert(name.clone(), it);
                    if !it.is_signed() {
                        self.unsigned_vars.insert(name.clone());
                    }
                }
            }
            MatchPat::Variant { variant, binds, .. } => {
                if let Some(es) = scrut_enum {
                    if let Some((_, ptys)) = es.variant_info(variant) {
                        for (bp, pty) in binds.iter().zip(ptys) {
                            match (pty, bp) {
                                (PayTy::Int(it), _) => self.collect_pat_types_with(bp, None, Some(*it)),
                                (PayTy::Enum(s), _) => self.collect_pat_types_with(bp, Some(s), None),
                                (PayTy::Struct(st, _), MatchPat::Bind(n, _)) if n != "_" => self.register_local_struct(n, st),
                                (PayTy::Struct(..), _) => {}
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    pub(super) fn collect_local_types_expr(&mut self, expr: &Expr) {
        match &expr.kind {
            ExprKind::If { cond, then_blk, else_blk } => {
                self.collect_local_types_expr(cond);
                self.collect_local_types_block(then_blk);
                if let Some(eb) = else_blk {
                    self.collect_local_types_block(eb);
                }
            }
            ExprKind::IfLet { pat, scrutinee, then_blk, else_blk } => {
                self.collect_local_types_expr(scrutinee);
                self.collect_pat_types(pat, scrutinee);
                self.collect_local_types_block(then_blk);
                if let Some(eb) = else_blk {
                    self.collect_local_types_block(eb);
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                self.collect_local_types_expr(scrutinee);
                for arm in arms {
                    self.collect_pat_types(&arm.pat, scrutinee);
                    if let Some(g) = &arm.guard {
                        self.collect_local_types_expr(g);
                    }
                    self.collect_local_types_expr(&arm.body);
                }
            }
            ExprKind::EnumLit { payloads, .. } => {
                for p in payloads {
                    self.collect_local_types_expr(p);
                }
            }
            ExprKind::Block(inner) => self.collect_local_types_block(inner),
            ExprKind::Binary { lhs, rhs, .. } => {
                self.collect_local_types_expr(lhs);
                self.collect_local_types_expr(rhs);
            }
            ExprKind::Not(x) | ExprKind::Neg(x) | ExprKind::Cast { expr: x, .. } | ExprKind::Field { base: x, .. } => {
                self.collect_local_types_expr(x);
            }
            ExprKind::Index { base, index } => {
                self.collect_local_types_expr(base);
                self.collect_local_types_expr(index);
            }
            ExprKind::Call { args, .. } => {
                for a in args {
                    self.collect_local_types_expr(&a.expr);
                }
            }
            ExprKind::MethodCall { receiver, args, .. } => {
                self.collect_local_types_expr(receiver);
                for a in args {
                    self.collect_local_types_expr(&a.expr);
                }
            }
            ExprKind::StructLit { fields, .. } => {
                for (_, fe) in fields {
                    self.collect_local_types_expr(fe);
                }
            }
            ExprKind::ArrayLit(es) => {
                for x in es {
                    self.collect_local_types_expr(x);
                }
            }
            ExprKind::ArrayRepeat { val, .. } => self.collect_local_types_expr(val),
            _ => {}
        }
    }

    pub(super) fn infer_expr_int_ty(&self, expr: &Expr, expected: Option<IntType>) -> Option<IntType> {
        self.infer_expr_int_ty_bound(expr, expected, &[])
    }

    pub(super) fn infer_expr_int_ty_bound(
        &self,
        expr: &Expr,
        expected: Option<IntType>,
        forall_bound: &[String],
    ) -> Option<IntType> {
        match &expr.kind {
            ExprKind::Var(n) => self
                .var_int_tys
                .get(n)
                .copied()
                .or_else(|| (n == "result").then_some(self.fn_ret_int_ty).flatten())
                .or_else(|| forall_bound.iter().any(|b| b == n).then_some(IntType::Usize))
                .or_else(|| self.resolve_const(n, forall_bound).map(|cv| cv.ty)),
            ExprKind::Bool(_) => Some(IntType::Bool),
            ExprKind::Byte(_) => Some(IntType::U8),
            ExprKind::Int(_) => expected,
            ExprKind::Field { base, field } => {
                if let Some((root, path)) = extract_field_path(expr) {
                    if let Some(st) = self.var_struct_tys.get(&root) {
                        if let Some(ResolvedFieldKind::Scalar(it)) =
                            resolve_field_path_type(st, &path, &self.structs)
                        {
                            return Some(it);
                        }
                    }
                }
                if field == "len" && self.extract_slice_var(base).is_some() {
                    return Some(IntType::Usize);
                }
                if field == "len" { Some(IntType::Usize) } else { None }
            }
            ExprKind::Index { base, .. } => self
                .extract_slice_var(base)
                .and_then(|arr| self.arr_elem_int_tys.get(&arr).copied()),
            ExprKind::Cast { ty, .. } => IntType::from_type_expr(ty),
            ExprKind::Neg(inner) => self.infer_expr_int_ty_bound(inner, expected, forall_bound).or(expected),
            // `!` of an integer is an integer.
            ExprKind::Not(x) => self.infer_expr_int_ty_bound(x, expected, forall_bound),
            ExprKind::Binary { op, lhs, rhs } => match op {
                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
                | BinOp::And | BinOp::Or | BinOp::Implies => Some(IntType::Bool),
                _ if is_pure_lit(expr) => expected,
                _ => self.binary_op_int_ty(*op, lhs, rhs, expected, forall_bound),
            },
            ExprKind::Call { callee, args, .. } => match callee.as_str() {
                "old" if args.len() == 1 => {
                    self.infer_expr_int_ty_bound(&args[0].expr, expected, forall_bound)
                }
                "u8xN::lanes" => Some(IntType::Usize),
                "trailing_zeros" => Some(IntType::U64),
                "cmp_ord" => Some(IntType::I32),
                "min" | "max" if args.len() == 2 => {
                    self.common_arm_int_ty(&[&args[0].expr, &args[1].expr], forall_bound)
                }
                _ => {
                    if let Some(sk) = self.specs.get(callee) {
                        return match sk {
                            SpecKind::ByteCount => Some(IntType::Usize),
                            SpecKind::RangeProd => Some(IntType::U64),
                            SpecKind::General(def) => Some(def.ret_ty),
                        };
                    }
                    self.fn_contracts
                        .get(callee)
                        .and_then(|cf| IntType::from_type_expr(&cf.ret_ty))
                }
            },
            ExprKind::MethodCall { receiver, method, .. } => match method.as_str() {
                "load_u32_le" => Some(IntType::U32),
                "load_u64_le" => Some(IntType::U64),
                "count_eq" | "count" | "popcount" => Some(IntType::Usize),
                "eq_mask" | "movemask" | "trailing_zeros" => Some(IntType::U64),
                "any_nonzero" | "is_some" | "is_none" | "is_ok" | "is_err" => Some(IntType::Bool),
                "pop" => self
                    .extract_slice_var(receiver)
                    .and_then(|arr| self.arr_elem_int_tys.get(&arr).copied()),
                _ => {
                    if let Some((_, st)) = self.resolve_struct_expr(receiver) {
                        return self
                            .methods
                            .get(&(st, method.clone()))
                            .and_then(|mf| IntType::from_type_expr(&mf.ret_ty));
                    }
                    None
                }
            },
            ExprKind::If { .. } | ExprKind::IfLet { .. } | ExprKind::Match { .. } => {
                self.common_arm_int_ty(&value_arms(expr), forall_bound)
            }
            ExprKind::Block(inner) => inner
                .tail
                .as_deref()
                .and_then(|t| self.infer_expr_int_ty(t, expected))
                .or(expected),
            _ => None,
        }
    }

    /// The machine type in which the compiled code computes `lhs <op> rhs`. This is the type
    /// checker's `binary_int_ty` rule: an untyped literal takes the type of the other operand, a
    /// shift has the type of its left operand, and otherwise the wider type wins (at equal width,
    /// the signed one). Return `None` if an operand's type is not known: the caller must then
    /// refuse the proof, because a guess could differ from the compiled code.
    pub(super) fn binary_op_int_ty(
        &self,
        op: BinOp,
        lhs: &Expr,
        rhs: &Expr,
        expected: Option<IntType>,
        forall_bound: &[String],
    ) -> Option<IntType> {
        let (l_lit, r_lit) = (is_pure_lit(lhs), is_pure_lit(rhs));
        if matches!(op, BinOp::Shl | BinOp::Shr) {
            return if l_lit {
                expected.filter(|t| t.bits() <= 64).or_else(|| Some(lit_int_ty(&[lhs])))
            } else {
                self.infer_expr_int_ty_bound(lhs, None, forall_bound)
            };
        }
        match (l_lit, r_lit) {
            (true, true) => expected.filter(|t| t.bits() <= 64).or_else(|| Some(lit_int_ty(&[lhs, rhs]))),
            (true, false) => self.infer_expr_int_ty_bound(rhs, None, forall_bound),
            (false, true) => self.infer_expr_int_ty_bound(lhs, None, forall_bound),
            (false, false) => {
                let lt = self.infer_expr_int_ty_bound(lhs, None, forall_bound)?;
                let rt = self.infer_expr_int_ty_bound(rhs, None, forall_bound)?;
                let r_wins = rt.bits() > lt.bits()
                    || (rt.bits() == lt.bits() && rt.is_signed() && !lt.is_signed());
                Some(if r_wins { rt } else { lt })
            }
        }
    }

    /// The machine type of a value that comes from one of several expressions (`if` and `match`
    /// arms, `min` and `max` operands). This is the type checker's `common_int_ty` rule: the type
    /// that contains all the others, or `i64` if none does.
    pub(super) fn common_arm_int_ty(&self, arms: &[&Expr], forall_bound: &[String]) -> Option<IntType> {
        let wider = |a: IntType, b: IntType| {
            if a.contains(b) {
                a
            } else if b.contains(a) {
                b
            } else {
                IntType::I64
            }
        };
        let mut typed: Option<IntType> = None;
        let mut lits: Option<(i128, i128)> = None;
        for a in arms {
            if let Some((lo, hi)) = untyped_int_tail_range(a) {
                lits = Some(lits.map_or((lo, hi), |(l, h)| (l.min(lo), h.max(hi))));
            } else {
                let t = self.infer_expr_int_ty_bound(a, None, forall_bound)?;
                typed = Some(typed.map_or(t, |p| wider(p, t)));
            }
        }
        let lit_ty = |lo: i128| if lo < 0 { IntType::I64 } else { IntType::U64 };
        match (typed, lits) {
            (Some(t), Some((lo, hi))) if t.contains_range(lo, hi) => Some(t),
            (Some(t), Some((lo, _))) => Some(wider(t, lit_ty(lo))),
            (Some(t), None) => Some(t),
            (None, Some((lo, _))) => Some(lit_ty(lo)),
            (None, None) => None,
        }
    }

    /// Require that every arm of an `if`/`match` value keeps its value in the common arm type.
    /// Only a `u64` arm beside a signed arm can change; the author must then add a cast.
    pub(super) fn check_value_arms(&self, expr: &Expr, forall_bound: &[String]) -> Result<(), String> {
        let arms = value_arms(expr);
        let Some(t) = self.common_arm_int_ty(&arms, forall_bound) else {
            return Ok(());
        };
        for a in arms {
            let fits = match untyped_int_tail_range(a) {
                Some((lo, hi)) => t.contains_range(lo, hi),
                None => self.infer_expr_int_ty_bound(a, None, forall_bound).is_some_and(|at| t.contains(at)),
            };
            if !fits {
                return Err(format!(
                    "the arms have different integer types and the result type `{}` does not contain them all; add a cast (`as {}`)",
                    t.as_str(),
                    t.as_str()
                ));
            }
        }
        Ok(())
    }

    /// Add the obligation that `expr` keeps its value when it converts to `dst`. The compiled code
    /// converts integers silently and drops the high bits, but a proof uses exact integers.
    pub(super) fn push_fits(
        &self,
        expr: &Expr,
        dst: IntType,
        forall_bound: &[String],
        out: &mut Vec<Formula>,
    ) -> Result<(), String> {
        let trivially_fits = dst == IntType::Bool
            || match (&expr.kind, untyped_int_tail_range(expr)) {
                (ExprKind::Int(v), _) => {
                    let v = BigInt::from_u128(*v);
                    let (lo, hi) = dst.bounds();
                    v >= lo && v <= hi
                }
                (_, Some((lo, hi))) => dst.contains_range(lo, hi),
                _ => self
                    .infer_expr_int_ty_bound(expr, None, forall_bound)
                    .is_some_and(|src| dst.contains(src)),
            };
        if !trivially_fits {
            let t = self.lift_term_bound(expr, forall_bound)?;
            out.extend(dst.range_obligations(&t));
        }
        Ok(())
    }

    pub(super) fn collect_arith_safety(&self, expr: &Expr, out: &mut Vec<Formula>) -> Result<(), String> {
        self.collect_arith_safety_typed(expr, None, out)
    }

    /// Collect machine-integer arithmetic & bounds safety obligations at the EXACT declared
    /// integer width & signedness (`u8`..`u64`, `i8`..`i64`, `usize`, `isize`, `bool`):
    /// no overflow/underflow/wrap at declared bit width, no division/modulo by 0 or negative
    /// dividend (so Euclidean LIA agrees with CPU truncating div/rem), disjoint bit-OR,
    /// in-bounds indexing, and sound short-circuiting for `&&` / `||`.
    pub(super) fn collect_arith_safety_typed(
        &self,
        expr: &Expr,
        expected: Option<IntType>,
        out: &mut Vec<Formula>,
    ) -> Result<(), String> {
        let mut bound = Vec::new();
        self.collect_arith_safety_bound(expr, expected, &mut bound, out)?;
        if let Some(dst) = expected {
            let start = out.len();
            self.push_fits(expr, dst, &[], out)?;
            self.mark_safety(expr, start, out);
        }
        Ok(())
    }

    fn collect_arith_safety_bound(
        &self,
        expr: &Expr,
        expected: Option<IntType>,
        forall_bound: &mut Vec<String>,
        out: &mut Vec<Formula>,
    ) -> Result<(), String> {
        let start = out.len();
        self.collect_arith_safety_inner(expr, expected, forall_bound, out)?;
        self.mark_safety(expr, start, out);
        Ok(())
    }

    fn collect_arith_safety_inner(
        &self,
        expr: &Expr,
        expected: Option<IntType>,
        forall_bound: &mut Vec<String>,
        out: &mut Vec<Formula>,
    ) -> Result<(), String> {
        match &expr.kind {
            ExprKind::Binary { op, lhs, rhs } => {
                // Short-circuiting boolean operators guard RHS obligations under LHS!
                if matches!(op, BinOp::And) {
                    self.collect_arith_safety_bound(lhs, Some(IntType::Bool), forall_bound, out)?;
                    let mut rhs_obs = Vec::new();
                    self.collect_arith_safety_bound(rhs, Some(IntType::Bool), forall_bound, &mut rhs_obs)?;
                    if !rhs_obs.is_empty() {
                        let lc = self.lift_formula_bound(lhs, forall_bound)?;
                        out.push(Formula::implies(lc, Formula::and(rhs_obs)));
                    }
                    return Ok(());
                }
                if matches!(op, BinOp::Or) {
                    self.collect_arith_safety_bound(lhs, Some(IntType::Bool), forall_bound, out)?;
                    let mut rhs_obs = Vec::new();
                    self.collect_arith_safety_bound(rhs, Some(IntType::Bool), forall_bound, &mut rhs_obs)?;
                    if !rhs_obs.is_empty() {
                        let lc = self.lift_formula_bound(lhs, forall_bound)?;
                        out.push(Formula::implies(Formula::not(lc), Formula::and(rhs_obs)));
                    }
                    return Ok(());
                }
                if matches!(op, BinOp::Implies) {
                    self.collect_arith_safety_bound(lhs, Some(IntType::Bool), forall_bound, out)?;
                    let mut rhs_obs = Vec::new();
                    self.collect_arith_safety_bound(rhs, Some(IntType::Bool), forall_bound, &mut rhs_obs)?;
                    if !rhs_obs.is_empty() {
                        let lc = self.lift_formula_bound(lhs, forall_bound)?;
                        out.push(Formula::implies(lc, Formula::and(rhs_obs)));
                    }
                    return Ok(());
                }

                if matches!(op, BinOp::Eq | BinOp::Ne) {
                    if let Some(schema) = self
                        .infer_enum_expr_schema(lhs, None)
                        .or_else(|| self.infer_enum_expr_schema(rhs, None))
                    {
                        for side in [lhs, rhs] {
                            if let Some(EnumExprVal::Ctor { schema: cs, vi, payloads, .. }) =
                                self.resolve_enum_expr(side, Some(&schema))?
                            {
                                let ptys = &cs.variants[vi].1;
                                for (pe, &pit) in payloads.iter().zip(ptys.iter()) {
                                    self.collect_arith_safety_bound(pe, Some(pit), forall_bound, out)?;
                                    self.push_fits(pe, pit, forall_bound, out)?;
                                }
                            }
                        }
                        return Ok(());
                    }
                }

                // Determine exact operand integer type (`u8`/`u16`/`u32`/`u64`/`i8`/`i16`/`i32`/`i64`/...)
                // Missing type on a non-literal expression is a hard error (never silently widen to u64!).
                let unknown_width_err = |what: &str| -> String {
                    if self.type_params.is_empty() {
                        format!("cannot determine integer width for {what} in verified code")
                    } else {
                        format!(
                            "cannot determine integer width for {what} in uninstantiated generic verified function (abstract type parameter `{}` has no fixed bit-width or signedness; instantiate at a concrete integer type)",
                            self.type_params.join(", ")
                        )
                    }
                };
                let is_cmp =
                    matches!(op, BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge);
                let op_expected = if is_cmp { None } else { expected };
                let Some(op_ty) = self.binary_op_int_ty(*op, lhs, rhs, op_expected, forall_bound) else {
                    return Err(match op {
                        _ if is_cmp => unknown_width_err("comparison"),
                        BinOp::Shl | BinOp::Shr => unknown_width_err("shift"),
                        _ => unknown_width_err(&format!("`{op:?}`")),
                    });
                };
                // `+`, `-` and `*` give the exact result if it fits in `op_ty`, even if an operand
                // does not (arithmetic modulo 2^bits). The other operators need exact operands.
                if matches!(op, BinOp::Div | BinOp::Mod | BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor) {
                    self.push_fits(lhs, op_ty, forall_bound, out)?;
                    self.push_fits(rhs, op_ty, forall_bound, out)?;
                }

                self.collect_arith_safety_bound(lhs, Some(op_ty), forall_bound, out)?;
                if matches!(op, BinOp::Shl | BinOp::Shr) {
                    self.collect_arith_safety_bound(rhs, Some(IntType::U64), forall_bound, out)?;
                } else {
                    self.collect_arith_safety_bound(rhs, Some(op_ty), forall_bound, out)?;
                }

                let (lo, hi) = op_ty.bounds();
                let bits = op_ty.bits();
                match op {
                    BinOp::Add => {
                        let a = self.lift_term_bound(lhs, forall_bound)?;
                        let b = self.lift_term_bound(rhs, forall_bound)?;
                        let sum = Term::add(a, b);
                        out.push(Formula::Ge(sum.clone(), Term::big(lo)));
                        out.push(Formula::Le(sum, Term::big(hi)));
                    }
                    BinOp::Sub => {
                        let a = self.lift_term_bound(lhs, forall_bound)?;
                        let b = self.lift_term_bound(rhs, forall_bound)?;
                        let diff = Term::sub(a, b);
                        out.push(Formula::Ge(diff.clone(), Term::big(lo)));
                        out.push(Formula::Le(diff, Term::big(hi)));
                    }
                    BinOp::Mul => {
                        let a = self.lift_term_bound(lhs, forall_bound)?;
                        let b = self.lift_term_bound(rhs, forall_bound)?;
                        let prod = Term::mul(a, b);
                        out.push(Formula::Ge(prod.clone(), Term::big(lo)));
                        out.push(Formula::Le(prod, Term::big(hi)));
                    }
                    BinOp::Div | BinOp::Mod => {
                        let b = self.lift_term_bound(rhs, forall_bound)?;
                        // Require `b >= 1`: guarantees no div-by-0 and no `INT_MIN / -1` trap.
                        // (All Euclidean div/mod axioms in `omega` & `flint-check-proof` still
                        // independently require `a >= 0`, while exact-multiple `DivModExact` is
                        // sound for all signed/unsigned dividends under truncating-toward-zero semantics.)
                        out.push(Formula::Ge(b, Term::int(1)));
                    }
                    BinOp::Shr => {
                        let a = self.lift_term_bound(lhs, forall_bound)?;
                        out.push(Formula::Ge(a, Term::int(0)));
                        if let Some(k) = self.const_u64_expr_bound(rhs, forall_bound) {
                            if k >= bits as u64 {
                                return Err(format!("shift count `{k}` out of bounds (>= {bits} bits)"));
                            }
                        } else {
                            let s = self.lift_term_bound(rhs, forall_bound)?;
                            out.push(Formula::Ge(s.clone(), Term::int(0)));
                            out.push(Formula::Lt(s, Term::int(bits as i128)));
                        }
                    }
                    BinOp::Shl => {
                        let a = self.lift_term_bound(lhs, forall_bound)?;
                        out.push(Formula::Ge(a.clone(), Term::int(0)));
                        if let Some(k) = self.const_u64_expr_bound(rhs, forall_bound) {
                            if k >= bits as u64 || k >= 63 {
                                return Err(format!("left-shift count `{k}` out of verified range (< {bits} bits)"));
                            }
                            let factor = BigInt::pow2(k as u32);
                            out.push(Formula::Le(Term::mul(a, Term::big(factor)), Term::big(hi)));
                        } else {
                            let s = self.lift_term_bound(rhs, forall_bound)?;
                            out.push(Formula::Ge(s.clone(), Term::int(0)));
                            out.push(Formula::Lt(s.clone(), Term::int(bits as i128)));
                            out.push(Formula::Le(Term::shl(a, s), Term::big(hi)));
                        }
                    }
                    BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor => {
                        // Bitwise `&`, `|`, `^` on matching integer width `op_ty` never overflow or trap;
                        // operand sub-expressions already have their own safety obligations collected above.
                    }
                    _ => {}
                }
            }
            ExprKind::Neg(inner) => {
                let op_ty = match self.infer_expr_int_ty_bound(inner, expected, forall_bound).or(expected) {
                    Some(t) => t,
                    None if matches!(inner.kind, ExprKind::Int(v) if v > (i64::MAX as u128) + 1) => IntType::I128,
                    None if matches!(inner.kind, ExprKind::Int(_)) => IntType::I64,
                    None => {
                        if self.type_params.is_empty() {
                            return Err("cannot determine integer width for unary `-` in verified code".to_string());
                        }
                        return Err(format!(
                            "cannot determine integer width for unary `-` in uninstantiated generic verified function (abstract type parameter `{}` has no fixed bit-width or signedness; instantiate at a concrete integer type)",
                            self.type_params.join(", ")
                        ));
                    }
                };
                self.collect_arith_safety_bound(inner, Some(op_ty), forall_bound, out)?;
                let (lo, hi) = op_ty.bounds();
                let t = self.lift_term_bound(inner, forall_bound)?;
                let neg = Term::sub(Term::int(0), t);
                out.push(Formula::Ge(neg.clone(), Term::big(lo)));
                out.push(Formula::Le(neg, Term::big(hi)));
            }
            ExprKind::Cast { expr: inner, ty } => {
                let Some(dst_ty) = IntType::from_type_expr(ty) else {
                    return Err(format!("unsupported cast target `{}` in verified code", format_type_expr(ty)));
                };
                self.collect_arith_safety_bound(inner, None, forall_bound, out)?;
                let t = self.lift_term_bound(inner, forall_bound)?;
                let (dlo, dhi) = dst_ty.bounds();
                match dst_ty {
                    IntType::U8 | IntType::U16 | IntType::U32 => {
                        // `lift_term` models non-negative narrow unsigned casts as exact `t % 2^bits`.
                        out.push(Formula::Ge(t, Term::int(0)));
                    }
                    IntType::U64
                    | IntType::U128
                    | IntType::Usize
                    | IntType::I8
                    | IntType::I16
                    | IntType::I32
                    | IntType::I64
                    | IntType::I128
                    | IntType::Isize
                    | IntType::Bool => {
                        // Wide unsigned / signed / bool casts require value already in target range (no silent wrap).
                        out.push(Formula::Ge(t.clone(), Term::big(dlo)));
                        out.push(Formula::Le(t, Term::big(dhi)));
                    }
                }
            }
            ExprKind::Not(inner) => self.collect_arith_safety_bound(inner, Some(IntType::Bool), forall_bound, out)?,
            ExprKind::Call { callee, args, .. } => {
                for a in args {
                    if a.mode == ArgMode::Inout {
                        return Err(format!(
                            "`inout` call to `{callee}` must be a standalone statement, `let`, assignment, or `return`"
                        ));
                    }
                    self.collect_arith_safety_bound(&a.expr, None, forall_bound, out)?;
                }
                if matches!(callee.as_str(), "min" | "max") && args.len() == 2 {
                    if let Some(t) = self.common_arm_int_ty(&[&args[0].expr, &args[1].expr], forall_bound) {
                        self.push_fits(&args[0].expr, t, forall_bound, out)?;
                        self.push_fits(&args[1].expr, t, forall_bound, out)?;
                    }
                }
                let arg_ty = match callee.as_str() {
                    "u8x16::splat" | "u8x32::splat" | "u8x64::splat" | "u8xN::splat" => Some(IntType::U8),
                    "trailing_zeros" => Some(IntType::U64),
                    _ => None,
                };
                if let (Some(t), [a]) = (arg_ty, args.as_slice()) {
                    self.push_fits(&a.expr, t, forall_bound, out)?;
                }
                if let Some(sk) = self.specs.get(callee) {
                    if !self.in_contract {
                        return Err(format!("spec fn `{callee}` cannot be called in runtime code"));
                    }
                    if let SpecKind::General(def) = sk {
                        if args.len() != def.params.len() {
                            return Err(format!("arity mismatch calling spec `{callee}`"));
                        }
                        let (slice_args, scalar_args) = self.lift_spec_call_args_bound(def, args, forall_bound)?;
                        let (mut si, mut ai) = (0usize, 0usize);
                        for ((_, pk), arg) in def.params.iter().zip(args.iter()) {
                            match pk {
                                SpecParamKind::Scalar { lo, hi, .. } => {
                                    let at = &scalar_args[si];
                                    si += 1;
                                    let fits = self.infer_expr_int_ty_bound(&arg.expr, None, forall_bound).is_some_and(|src| {
                                        let (slo, shi) = src.bounds();
                                        slo >= *lo && shi <= *hi
                                    });
                                    if !fits {
                                        out.push(Formula::Ge(at.clone(), Term::big(lo.clone())));
                                        out.push(Formula::Le(at.clone(), Term::big(hi.clone())));
                                    }
                                }
                                SpecParamKind::Slice { .. } => {
                                    ai += 1;
                                }
                                SpecParamKind::Array { len, .. } => {
                                    let arr = &slice_args[ai];
                                    ai += 1;
                                    out.push(Formula::Eq(self.arr_len_term(arr), Term::int(*len as i128)));
                                }
                            }
                        }
                        for req in &def.requires {
                            out.push(subst_spec_formula(req, &def.params, &slice_args, &scalar_args));
                        }
                    }
                    return Ok(());
                }
                if is_enum_ctor_callee(callee, &self.enums) {
                    return Ok(());
                }
                if self.fn_contracts.contains_key(callee) {
                    return Err(format!(
                        "nested call to `{callee}` inside an expression is not supported in verified code; bind it with `let` first"
                    ));
                }
                let load_width = match callee.as_str() {
                    "u8x16::load" => Some(SimdWidthSym::Const(16)),
                    "u8x32::load" => Some(SimdWidthSym::Const(32)),
                    "u8x64::load" => Some(SimdWidthSym::Const(64)),
                    "u8xN::load" => Some(SimdWidthSym::Portable),
                    _ => None,
                };
                if let Some(w) = load_width {
                    if args.len() != 2 {
                        return Err(format!("`{callee}` expects 2 arguments in verified code"));
                    }
                    let Some(arr) = self.extract_slice_var(&args[0].expr) else {
                        return Err(format!("`{callee}` requires a named slice/array variable in verified code"));
                    };
                    let idx = self.lift_term_bound(&args[1].expr, forall_bound)?;
                    out.push(Formula::Ge(idx.clone(), Term::int(0)));
                    out.push(Formula::Le(Term::add(idx, w.to_term()), self.arr_len_term(&arr)));
                } else if !matches!(
                    callee.as_str(),
                    "u8x16::splat"
                        | "u8x32::splat"
                        | "u8x64::splat"
                        | "u8xN::splat"
                        | "u8xN::lanes"
                        | "trailing_zeros"
                        | "min"
                        | "max"
                        | "cmp_ord"
                ) {
                    return Err(format!("unsupported call `{callee}` in verified expression"));
                }
            }
            ExprKind::MethodCall { receiver, method, args, .. } => {
                self.collect_arith_safety_bound(receiver, None, forall_bound, out)?;
                for a in args {
                    if a.mode == ArgMode::Inout {
                        return Err(format!("`inout` method call `.{method}` is not supported in verified code"));
                    }
                    self.collect_arith_safety_bound(&a.expr, None, forall_bound, out)?;
                }
                if method == "load_u32_le" || method == "load_u64_le" {
                    if args.len() != 1 {
                        return Err(format!("`.{method}()` expects 1 argument in verified code"));
                    }
                    let Some(arr) = self.extract_slice_var(receiver) else {
                        return Err(format!("`.{method}()` requires a named slice/array variable in verified code"));
                    };
                    let width = if method == "load_u32_le" { 4 } else { 8 };
                    let idx = self.lift_term_bound(&args[0].expr, forall_bound)?;
                    out.push(Formula::Ge(idx.clone(), Term::int(0)));
                    out.push(Formula::Le(Term::add(idx, Term::int(width)), self.arr_len_term(&arr)));
                } else if !matches!(
                    method.as_str(),
                    "count"
                        | "popcount"
                        | "count_eq"
                        | "eq"
                        | "eq_mask"
                        | "and"
                        | "or"
                        | "xor"
                        | "movemask"
                        | "any_nonzero"
                        | "trailing_zeros"
                        | "as_slice"
                        | "slice"
                        | "is_some"
                        | "is_none"
                        | "is_ok"
                        | "is_err"
                ) {
                    return Err(format!("unsupported method call `.{method}()` in verified code"));
                }
            }
            ExprKind::Index { base, index } => {
                self.collect_arith_safety_bound(base, None, forall_bound, out)?;
                self.collect_arith_safety_bound(index, Some(IntType::Usize), forall_bound, out)?;
                let Some(arr) = self.extract_slice_var(base) else {
                    return Err("indexing requires a named slice/array variable in verified code".to_string());
                };
                let idx = self.lift_term_bound(index, forall_bound)?;
                out.push(Formula::Ge(idx.clone(), Term::int(0)));
                out.push(Formula::Lt(idx, self.arr_len_term(&arr)));
            }
            ExprKind::If { cond, then_blk, else_blk } => {
                self.check_value_arms(expr, forall_bound)?;
                self.collect_arith_safety_bound(cond, Some(IntType::Bool), forall_bound, out)?;
                let c = self.lift_formula_bound(cond, forall_bound)?;
                if !then_blk.stmts.is_empty() {
                    return Err("`if` expression in verified expression must have a single tail expression".to_string());
                }
                if let Some(tt) = &then_blk.tail {
                    let mut tobs = Vec::new();
                    self.collect_arith_safety_bound(tt, expected, forall_bound, &mut tobs)?;
                    if !tobs.is_empty() {
                        out.push(Formula::implies(c.clone(), Formula::and(tobs)));
                    }
                }
                if let Some(eb) = else_blk {
                    if !eb.stmts.is_empty() {
                        return Err("`if` expression `else` in verified expression must have a single tail expression".to_string());
                    }
                    if let Some(et) = &eb.tail {
                        let mut eobs = Vec::new();
                        self.collect_arith_safety_bound(et, expected, forall_bound, &mut eobs)?;
                        if !eobs.is_empty() {
                            out.push(Formula::implies(Formula::not(c), Formula::and(eobs)));
                        }
                    }
                }
            }
            ExprKind::Block(blk) if blk.stmts.is_empty() => {
                if let Some(t) = &blk.tail {
                    self.collect_arith_safety_bound(t, expected, forall_bound, out)?;
                }
            }
            ExprKind::Forall { var, lo, hi, inclusive, body }
            | ExprKind::Exists { var, lo, hi, inclusive, body } => {
                self.collect_arith_safety_bound(lo, Some(IntType::Usize), forall_bound, out)?;
                self.collect_arith_safety_bound(hi, Some(IntType::Usize), forall_bound, out)?;
                let mut bobs = Vec::new();
                forall_bound.push(var.clone());
                let res = self.collect_arith_safety_bound(body, Some(IntType::Bool), forall_bound, &mut bobs);
                forall_bound.pop();
                res?;
                if !bobs.is_empty() {
                    let lo_t = self.lift_term_bound(lo, forall_bound)?;
                    let hi_raw = self.lift_term_bound(hi, forall_bound)?;
                    let hi_t = if *inclusive { Term::add(hi_raw, Term::int(1)) } else { hi_raw };
                    out.push(Formula::forall(var.clone(), lo_t, hi_t, Formula::and(bobs)));
                }
            }
            ExprKind::EnumLit { enum_name, variant, payloads, .. } => {
                let named = resolve_enum_schema(&TypeExpr::Named(enum_name.clone()), &self.enums, &self.structs);
                let val = match named {
                    Some(s) if s.variant_info(variant).is_some() => self.resolve_enum_expr(expr, Some(&s))?,
                    _ => None,
                };
                let (payloads, ptys) = match val {
                    Some(EnumExprVal::Ctor { schema, vi, payloads, .. }) => (payloads, schema.variants[vi].1.clone()),
                    _ => (payloads.clone(), Vec::new()),
                };
                for (i, pe) in payloads.iter().enumerate() {
                    self.collect_arith_safety_bound(pe, ptys.get(i).copied(), forall_bound, out)?;
                    if let Some(&pit) = ptys.get(i) {
                        self.push_fits(pe, pit, forall_bound, out)?;
                    }
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                self.check_value_arms(expr, forall_bound)?;
                let enum_val = if let Some(s) = self.infer_enum_expr_schema(scrutinee, None) {
                    self.resolve_enum_expr(scrutinee, Some(&s))?
                } else {
                    None
                };
                if let Some(EnumExprVal::Ctor { schema, vi, payloads, .. }) = &enum_val {
                    let ptys = &schema.variants[*vi].1;
                    for (pe, &pit) in payloads.iter().zip(ptys.iter()) {
                        self.collect_arith_safety_bound(pe, Some(pit), forall_bound, out)?;
                        self.push_fits(pe, pit, forall_bound, out)?;
                    }
                } else if enum_val.is_none() {
                    self.collect_arith_safety_bound(scrutinee, None, forall_bound, out)?;
                }
                let scalar_term = if enum_val.is_none() {
                    Some(self.lift_term_bound(scrutinee, forall_bound)?)
                } else {
                    None
                };
                let mut prev_no_match: Vec<Formula> = Vec::new();
                for arm in arms {
                    let (pat_cond, binds) = self.match_pat_cond_and_ast_binds(
                        &arm.pat,
                        scrutinee,
                        enum_val.as_ref(),
                        scalar_term.as_ref(),
                    )?;
                    let pat_hit = if prev_no_match.is_empty() {
                        pat_cond.clone()
                    } else {
                        let mut v = prev_no_match.clone();
                        v.push(pat_cond.clone());
                        Formula::and(v)
                    };
                    let arm_hit = if let Some(g) = &arm.guard {
                        let g_sub = subst_ast_expr(g, &binds);
                        let mut gobs = Vec::new();
                        self.collect_arith_safety_bound(&g_sub, Some(IntType::Bool), forall_bound, &mut gobs)?;
                        if !gobs.is_empty() {
                            out.push(Formula::implies(pat_hit.clone(), Formula::and(gobs)));
                        }
                        let gf = self.lift_formula_bound(&g_sub, forall_bound)?;
                        prev_no_match.push(Formula::not(Formula::and(vec![pat_cond, gf.clone()])));
                        Formula::and(vec![pat_hit, gf])
                    } else {
                        prev_no_match.push(Formula::not(pat_cond));
                        pat_hit
                    };
                    let b_sub = subst_ast_expr(&arm.body, &binds);
                    let mut bobs = Vec::new();
                    self.collect_arith_safety_bound(&b_sub, expected, forall_bound, &mut bobs)?;
                    if !bobs.is_empty() {
                        out.push(Formula::implies(arm_hit, Formula::and(bobs)));
                    }
                }
            }
            ExprKind::Int(_) | ExprKind::Byte(_) | ExprKind::Bool(_) | ExprKind::Var(_) | ExprKind::Field { .. } => {}
            other => {
                return Err(format!("unsupported expression in verified code: `{other:?}`"));
            }
        }
        Ok(())
    }

    /// Collect shift well-definedness obligations (`a >= 0`, `0 <= s < width`, and for `<<`
    /// no-overflow `a << s <= hi`) for variable shifts and non-constant left shifts inside
    /// `requires` / `ensures` / `theorem` contracts.
    pub(super) fn collect_contract_shift_safety(
        &self,
        expr: &Expr,
        out: &mut Vec<Formula>,
    ) -> Result<(), String> {
        let mut bound = Vec::new();
        self.collect_contract_shift_safety_bound(expr, &mut bound, out)
    }

    fn collect_contract_shift_safety_bound(
        &self,
        expr: &Expr,
        bound: &mut Vec<String>,
        out: &mut Vec<Formula>,
    ) -> Result<(), String> {
        match &expr.kind {
            ExprKind::Binary { op: BinOp::And | BinOp::Implies, lhs, rhs } => {
                self.collect_contract_shift_safety_bound(lhs, bound, out)?;
                let mut rhs_obs = Vec::new();
                self.collect_contract_shift_safety_bound(rhs, bound, &mut rhs_obs)?;
                if !rhs_obs.is_empty() {
                    let lc = self.lift_formula_bound(lhs, bound)?;
                    out.push(Formula::implies(lc, Formula::and(rhs_obs)));
                }
            }
            ExprKind::Binary { op: BinOp::Or, lhs, rhs } => {
                self.collect_contract_shift_safety_bound(lhs, bound, out)?;
                let mut rhs_obs = Vec::new();
                self.collect_contract_shift_safety_bound(rhs, bound, &mut rhs_obs)?;
                if !rhs_obs.is_empty() {
                    let lc = self.lift_formula_bound(lhs, bound)?;
                    out.push(Formula::implies(Formula::not(lc), Formula::and(rhs_obs)));
                }
            }
            ExprKind::Forall { var, lo, hi, inclusive, body }
            | ExprKind::Exists { var, lo, hi, inclusive, body } => {
                self.collect_contract_shift_safety_bound(lo, bound, out)?;
                self.collect_contract_shift_safety_bound(hi, bound, out)?;
                let mut body_obs = Vec::new();
                bound.push(var.clone());
                let res = self.collect_contract_shift_safety_bound(body, bound, &mut body_obs);
                bound.pop();
                res?;
                if !body_obs.is_empty() {
                    let lo_t = self.lift_term_bound(lo, bound)?;
                    let hi_raw = self.lift_term_bound(hi, bound)?;
                    let hi_t = if *inclusive {
                        Term::add(hi_raw, Term::int(1))
                    } else {
                        hi_raw
                    };
                    out.push(Formula::forall(var.clone(), lo_t, hi_t, Formula::and(body_obs)));
                }
            }
            ExprKind::Binary { op: BinOp::Shr, lhs, rhs } => {
                self.collect_contract_shift_safety_bound(lhs, bound, out)?;
                self.collect_contract_shift_safety_bound(rhs, bound, out)?;
                if self.const_u64_expr_bound(rhs, bound).is_some_and(|k| k < 63) {
                    return Ok(());
                }
                let op_ty = match self.binary_op_int_ty(BinOp::Shr, lhs, rhs, None, bound) {
                    Some(t) => t,
                    None => return Err("cannot determine integer width for `>>` in contract".to_string()),
                };
                let bits = op_ty.bits();
                let a = self.lift_term_bound(lhs, bound)?;
                let s = self.lift_term_bound(rhs, bound)?;
                out.push(Formula::Ge(a, Term::int(0)));
                out.push(Formula::Ge(s.clone(), Term::int(0)));
                out.push(Formula::Lt(s, Term::int(bits as i128)));
            }
            ExprKind::Binary { op: BinOp::Shl, lhs, rhs } => {
                self.collect_contract_shift_safety_bound(lhs, bound, out)?;
                self.collect_contract_shift_safety_bound(rhs, bound, out)?;
                if self.const_u64_expr_bound(lhs, bound).is_some()
                    && self.const_u64_expr_bound(rhs, bound).is_some_and(|k| k < 63)
                {
                    return Ok(());
                }
                let op_ty = match self.binary_op_int_ty(BinOp::Shr, lhs, rhs, None, bound) {
                    Some(t) => t,
                    None => return Err("cannot determine integer width for `<<` in contract".to_string()),
                };
                let bits = op_ty.bits();
                let (_, hi) = op_ty.bounds();
                let a = self.lift_term_bound(lhs, bound)?;
                let s = self.lift_term_bound(rhs, bound)?;
                let shl_t = self.lift_term_bound(expr, bound)?;
                out.push(Formula::Ge(a, Term::int(0)));
                out.push(Formula::Ge(s.clone(), Term::int(0)));
                out.push(Formula::Lt(s, Term::int(bits as i128)));
                out.push(Formula::Le(shl_t, Term::big(hi)));
            }
            ExprKind::Binary { lhs, rhs, .. } => {
                self.collect_contract_shift_safety_bound(lhs, bound, out)?;
                self.collect_contract_shift_safety_bound(rhs, bound, out)?;
            }
            ExprKind::Neg(x) | ExprKind::Not(x) | ExprKind::Cast { expr: x, .. } => {
                self.collect_contract_shift_safety_bound(x, bound, out)?;
            }
            ExprKind::Index { base, index } => {
                self.collect_contract_shift_safety_bound(base, bound, out)?;
                self.collect_contract_shift_safety_bound(index, bound, out)?;
            }
            ExprKind::Field { base, .. } => {
                self.collect_contract_shift_safety_bound(base, bound, out)?;
            }
            ExprKind::Call { args, .. } => {
                for a in args {
                    self.collect_contract_shift_safety_bound(&a.expr, bound, out)?;
                }
            }
            ExprKind::MethodCall { receiver, args, .. } => {
                self.collect_contract_shift_safety_bound(receiver, bound, out)?;
                for a in args {
                    self.collect_contract_shift_safety_bound(&a.expr, bound, out)?;
                }
            }
            ExprKind::If { cond, then_blk, else_blk } => {
                self.collect_contract_shift_safety_bound(cond, bound, out)?;
                if let Some(t) = &then_blk.tail {
                    self.collect_contract_shift_safety_bound(t, bound, out)?;
                }
                if let Some(eb) = else_blk {
                    if let Some(t) = &eb.tail {
                        self.collect_contract_shift_safety_bound(t, bound, out)?;
                    }
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                self.collect_contract_shift_safety_bound(scrutinee, bound, out)?;
                let enum_val = if let Some(s) = self.infer_enum_expr_schema(scrutinee, None) {
                    self.resolve_enum_expr(scrutinee, Some(&s))?
                } else {
                    None
                };
                let scalar_term = if enum_val.is_none() {
                    Some(self.lift_term_bound(scrutinee, bound)?)
                } else {
                    None
                };
                let mut prev_no_match: Vec<Formula> = Vec::new();
                for arm in arms {
                    let (pat_cond, binds) = self.match_pat_cond_and_ast_binds(
                        &arm.pat,
                        scrutinee,
                        enum_val.as_ref(),
                        scalar_term.as_ref(),
                    )?;
                    let pat_hit = if prev_no_match.is_empty() {
                        pat_cond.clone()
                    } else {
                        let mut v = prev_no_match.clone();
                        v.push(pat_cond.clone());
                        Formula::and(v)
                    };
                    let arm_hit = if let Some(g) = &arm.guard {
                        let g_sub = subst_ast_expr(g, &binds);
                        let mut gobs = Vec::new();
                        self.collect_contract_shift_safety_bound(&g_sub, bound, &mut gobs)?;
                        if !gobs.is_empty() {
                            out.push(Formula::implies(pat_hit.clone(), Formula::and(gobs)));
                        }
                        let gf = self.lift_formula_bound(&g_sub, bound)?;
                        prev_no_match.push(Formula::not(Formula::and(vec![pat_cond, gf.clone()])));
                        Formula::and(vec![pat_hit, gf])
                    } else {
                        prev_no_match.push(Formula::not(pat_cond));
                        pat_hit
                    };
                    let b_sub = subst_ast_expr(&arm.body, &binds);
                    let mut bobs = Vec::new();
                    self.collect_contract_shift_safety_bound(&b_sub, bound, &mut bobs)?;
                    if !bobs.is_empty() {
                        out.push(Formula::implies(arm_hit, Formula::and(bobs)));
                    }
                }
            }
            ExprKind::ArrayRepeat { val, .. } => self.collect_contract_shift_safety_bound(val, bound, out)?,
            ExprKind::EnumLit { payloads, .. } | ExprKind::ArrayLit(payloads) => {
                for p in payloads {
                    self.collect_contract_shift_safety_bound(p, bound, out)?;
                }
            }
            ExprKind::Block(b) => {
                if let Some(t) = &b.tail {
                    self.collect_contract_shift_safety_bound(t, bound, out)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    pub(super) fn with_arith_safety(&self, expr: &Expr, wp: Formula) -> Result<Formula, (Span, String)> {
        self.with_arith_safety_typed(expr, None, wp)
    }

    pub(super) fn with_arith_safety_typed(
        &self,
        expr: &Expr,
        expected: Option<IntType>,
        wp: Formula,
    ) -> Result<Formula, (Span, String)> {
        let mut obligs = Vec::new();
        self.collect_arith_safety_typed(expr, expected, &mut obligs)
            .map_err(|m| (expr.span, m))?;
        if obligs.is_empty() {
            Ok(wp)
        } else {
            obligs.push(wp);
            Ok(Formula::and(obligs))
        }
    }

    fn is_const_int_expr(&self, e: &Expr) -> bool {
        match &e.kind {
            ExprKind::Int(_) | ExprKind::Byte(_) => true,
            ExprKind::Var(n) => self.resolve_const(n, &[]).is_some_and(|cv| cv.ty != IntType::Bool),
            ExprKind::Neg(x) => self.is_const_int_expr(x),
            ExprKind::Binary {
                op: BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod,
                lhs,
                rhs,
            } => self.is_const_int_expr(lhs) && self.is_const_int_expr(rhs),
            _ => false,
        }
    }

    fn expr_has_nonlinear_arith(&self, e: &Expr) -> bool {
        match &e.kind {
            ExprKind::Binary { op: BinOp::Mul, lhs, rhs } => {
                (!self.is_const_int_expr(lhs) && !self.is_const_int_expr(rhs))
                    || self.expr_has_nonlinear_arith(lhs)
                    || self.expr_has_nonlinear_arith(rhs)
            }
            ExprKind::Binary { op: BinOp::Div | BinOp::Mod, lhs, rhs } => {
                self.const_u64_expr_bound(rhs, &[]).is_none_or(|v| v < 1)
                    || self.expr_has_nonlinear_arith(lhs)
                    || self.expr_has_nonlinear_arith(rhs)
            }
            ExprKind::Binary { lhs, rhs, .. } => {
                self.expr_has_nonlinear_arith(lhs) || self.expr_has_nonlinear_arith(rhs)
            }
            ExprKind::Neg(x) | ExprKind::Not(x) | ExprKind::Cast { expr: x, .. } => {
                self.expr_has_nonlinear_arith(x)
            }
            ExprKind::Index { index, .. } => self.expr_has_nonlinear_arith(index),
            ExprKind::Call { callee, args, .. } if callee == "min" || callee == "max" => {
                args.iter().any(|a| self.expr_has_nonlinear_arith(&a.expr))
            }
            _ => false,
        }
    }

    fn collect_contract_arith_safety(
        &self,
        expr: &Expr,
        expected: Option<IntType>,
        out: &mut Vec<Formula>,
    ) -> Result<(), String> {
        match &expr.kind {
            ExprKind::Binary {
                op: op @ (BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod),
                lhs,
                rhs,
            } => {
                let op_ty = match self.binary_op_int_ty(*op, lhs, rhs, expected, &[]) {
                    Some(t) => t,
                    None if self.is_const_int_expr(lhs) && self.is_const_int_expr(rhs) => {
                        IntType::U64
                    }
                    None => {
                        return Err(format!(
                            "cannot determine integer width for `{op:?}` in nonlinear contract"
                        ))
                    }
                };
                self.collect_contract_arith_safety(lhs, Some(op_ty), out)?;
                self.collect_contract_arith_safety(rhs, Some(op_ty), out)?;
                let (lo, hi) = op_ty.bounds();
                match op {
                    BinOp::Add => {
                        let s = Term::add(self.lift_term(lhs)?, self.lift_term(rhs)?);
                        out.push(Formula::Ge(s.clone(), Term::big(lo)));
                        out.push(Formula::Le(s, Term::big(hi)));
                    }
                    BinOp::Sub => {
                        let d = Term::sub(self.lift_term(lhs)?, self.lift_term(rhs)?);
                        out.push(Formula::Ge(d.clone(), Term::big(lo)));
                        out.push(Formula::Le(d, Term::big(hi)));
                    }
                    BinOp::Mul => {
                        let p = Term::mul(self.lift_term(lhs)?, self.lift_term(rhs)?);
                        out.push(Formula::Ge(p.clone(), Term::big(lo)));
                        out.push(Formula::Le(p, Term::big(hi)));
                    }
                    BinOp::Div | BinOp::Mod => {
                        let b = self.lift_term(rhs)?;
                        out.push(Formula::Ge(b, Term::int(1)));
                    }
                    _ => {}
                }
            }
            ExprKind::Neg(inner) => {
                let op_ty = match self.infer_expr_int_ty(inner, expected).or(expected) {
                    Some(t) => t,
                    None if self.is_const_int_expr(inner) => IntType::I64,
                    None => {
                        return Err("cannot determine integer width for unary `-` in nonlinear contract".to_string())
                    }
                };
                self.collect_contract_arith_safety(inner, Some(op_ty), out)?;
                let (lo, hi) = op_ty.bounds();
                let neg = Term::sub(Term::int(0), self.lift_term(inner)?);
                out.push(Formula::Ge(neg.clone(), Term::big(lo)));
                out.push(Formula::Le(neg, Term::big(hi)));
            }
            ExprKind::Cast { expr: inner, .. } => {
                self.collect_contract_arith_safety(inner, None, out)?;
            }
            ExprKind::Index { index, .. } => {
                self.collect_contract_arith_safety(index, Some(IntType::Usize), out)?;
            }
            ExprKind::Call { callee, args, .. } if callee == "min" || callee == "max" => {
                for a in args {
                    self.collect_contract_arith_safety(&a.expr, expected, out)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Collect machine-width overflow & div-by-zero safety obligations for nonlinear arithmetic
    /// appearing in positive positions of `ensures` contracts (respecting `=>`, `&&`, `||` guards
    /// and leaving quantified `forall` array congruence specs untouched).
    pub(super) fn collect_contract_nonlinear_safety(
        &self,
        expr: &Expr,
        out: &mut Vec<Formula>,
    ) -> Result<(), String> {
        match &expr.kind {
            ExprKind::Binary { op: BinOp::And, lhs, rhs } => {
                self.collect_contract_nonlinear_safety(lhs, out)?;
                let mut rhs_obs = Vec::new();
                self.collect_contract_nonlinear_safety(rhs, &mut rhs_obs)?;
                if !rhs_obs.is_empty() {
                    let lc = self.lift_formula(lhs)?;
                    out.push(Formula::implies(lc, Formula::and(rhs_obs)));
                }
            }
            ExprKind::Binary { op: BinOp::Or, lhs, rhs } => {
                self.collect_contract_nonlinear_safety(lhs, out)?;
                let mut rhs_obs = Vec::new();
                self.collect_contract_nonlinear_safety(rhs, &mut rhs_obs)?;
                if !rhs_obs.is_empty() {
                    let lc = self.lift_formula(lhs)?;
                    out.push(Formula::implies(Formula::not(lc), Formula::and(rhs_obs)));
                }
            }
            ExprKind::Binary { op: BinOp::Implies, lhs, rhs } => {
                let mut rhs_obs = Vec::new();
                self.collect_contract_nonlinear_safety(rhs, &mut rhs_obs)?;
                if !rhs_obs.is_empty() {
                    let lc = self.lift_formula(lhs)?;
                    out.push(Formula::implies(lc, Formula::and(rhs_obs)));
                }
            }
            ExprKind::Not(inner) => {
                if !matches!(inner.kind, ExprKind::Forall { .. } | ExprKind::Exists { .. }) {
                    self.collect_contract_nonlinear_safety(inner, out)?;
                }
            }
            ExprKind::Forall { .. } | ExprKind::Exists { .. } => {}
            ExprKind::Binary {
                op: BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge,
                lhs,
                rhs,
            } => {
                if self.expr_has_nonlinear_arith(lhs) || self.expr_has_nonlinear_arith(rhs) {
                    let op_ty = match self.binary_op_int_ty(BinOp::Eq, lhs, rhs, None, &[]) {
                        Some(t) => t,
                        None if self.is_const_int_expr(lhs) && self.is_const_int_expr(rhs) => {
                            IntType::U64
                        }
                        None => {
                            return Err("cannot determine integer width for nonlinear comparison in contract".to_string())
                        }
                    };
                    self.collect_contract_arith_safety(lhs, Some(op_ty), out)?;
                    self.collect_contract_arith_safety(rhs, Some(op_ty), out)?;
                }
            }
            _ => {}
        }
        Ok(())
    }
}

/// Return `true` if `e` contains only integer literals and integer operators.
pub(super) fn is_pure_lit(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Int(_) => true,
        ExprKind::Neg(x) => is_pure_lit(x),
        ExprKind::Binary {
            op:
                BinOp::Add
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
        } => is_pure_lit(lhs) && is_pure_lit(rhs),
        _ => false,
    }
}

/// The type of an operation on literals only: `u64`, `i64` if a value is negative, or a 128-bit
/// type if a literal does not fit in `u64`.
pub(super) fn lit_int_ty(es: &[&Expr]) -> IntType {
    let negative = es.iter().any(|e| is_negative_untyped_int(e));
    match (es.iter().all(|e| is_untyped_int_expr(e)), negative) {
        (true, true) => IntType::I64,
        (true, false) => IntType::U64,
        (false, _) if es.iter().any(|e| matches!(e.kind, ExprKind::Neg(_))) => IntType::I128,
        (false, _) => IntType::U128,
    }
}

/// The expressions that can give the value of an `if` or `match` expression. An arm that leaves
/// the function or loop has no value.
pub(super) fn value_arms(expr: &Expr) -> Vec<&Expr> {
    fn tail(b: &Block) -> Option<&Expr> {
        b.tail.as_deref()
    }
    match &expr.kind {
        ExprKind::If { then_blk, else_blk, .. } | ExprKind::IfLet { then_blk, else_blk, .. } => {
            tail(then_blk).into_iter().chain(else_blk.as_ref().and_then(tail)).collect()
        }
        ExprKind::Match { arms, .. } => arms
            .iter()
            .filter(|a| !matches!(&a.body.kind, ExprKind::Block(b) if b.tail.is_none()))
            .map(|a| &a.body)
            .collect(),
        _ => Vec::new(),
    }
}
