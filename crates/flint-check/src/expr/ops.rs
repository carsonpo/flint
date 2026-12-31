//! Unary, cast, binary, field, index, and slice-range expression checking.

use crate::*;

impl<'a> Checker<'a> {
    pub(super) fn check_not(&mut self, inner: &Expr, env: &mut Env) -> Ty {
        let it = self.check_expr(inner, env);
        if matches!(it, Ty::I128 | Ty::U128) {
            it
        } else if matches!(it, Ty::IntLit128(_)) {
            Ty::U128
        } else if matches!(it, Ty::RefinedUsize { .. }) {
            Ty::Usize
        } else if it.is_int() {
            it
        } else {
            Ty::Bool
        }
    }

    pub(super) fn check_neg(&mut self, inner: &Expr, span: Span, env: &mut Env) -> Ty {
        if let ExprKind::Int(v) = &inner.kind {
            let i128_min_mag = 1u128 << 127;
            if *v > i128_min_mag {
                self.diags.push(Diag::error(
                    "F201",
                    span,
                    format!("integer literal `-{v}` overflows `i128`"),
                ));
                return Ty::Error;
            }
            if *v > (1u128 << 63) {
                return Ty::I128;
            }
        }
        if let ExprKind::Int(_) | ExprKind::Neg(_) | ExprKind::Binary { .. } = &inner.kind {
            if let Some(v) = untyped_int_value(inner) {
                // `-1` is a negative value: it must never look like the index `1`.
                return match u64::try_from(-v) {
                    Ok(u) => Ty::RefinedUsize { lo: u, hi: u },
                    Err(_) => Ty::I64,
                };
            }
        }
        let it = self.check_expr(inner, env);
        if it.is_error() {
            return Ty::Error;
        }
        if it == Ty::U128 {
            self.diags.push(Diag::error(
                "F201",
                span,
                "cannot apply unary `-` to unsigned `u128` (cast to `i128` first)",
            ));
            return Ty::Error;
        }
        if let Ty::IntLit128(v) = it {
            let i128_min_mag = 1u128 << 127;
            if v > i128_min_mag {
                self.diags.push(Diag::error(
                    "F201",
                    span,
                    format!("integer literal `-{v}` overflows `i128`"),
                ));
                return Ty::Error;
            }
            return Ty::I128;
        }
        if it.is_float() || it.is_int() {
            it
        } else {
            self.diags.push(Diag::error(
                "F201",
                span,
                format!("cannot negate value of type `{it}`"),
            ));
            Ty::Error
        }
    }

    pub(super) fn check_cast(
        &mut self,
        inner: &Expr,
        ty: &TypeExpr,
        span: Span,
        env: &mut Env,
    ) -> Ty {
        let src_ty = self.check_expr(inner, env);
        let Some(dst_ty) = resolve_ty(ty, self.structs, self.enums, self.target) else {
            self.diags.push(unknown_type_diag(
                ty,
                span,
                &format!("unknown cast target `{}`", format_type_expr(ty)),
                self.structs,
                self.enums,
            ));
            return Ty::Error;
        };
        if src_ty.is_error() {
            return dst_ty;
        }
        let ok = ((src_ty.is_int() || src_ty.is_float() || src_ty == Ty::Bool)
            && (dst_ty.is_int() || dst_ty.is_float()))
            || (matches!(src_ty, Ty::FnPtr(_))
                && (matches!(dst_ty, Ty::FnPtr(_)) || dst_ty.is_int()))
            || (src_ty.is_int() && matches!(dst_ty, Ty::FnPtr(_)));
        if !ok {
            self.diags.push(Diag::error(
                "F201",
                span,
                format!("cannot cast `{src_ty}` to `{dst_ty}`"),
            ));
        }
        dst_ty
    }

    pub(super) fn check_binary(
        &mut self,
        expr: &Expr,
        op: &BinOp,
        lhs: &Expr,
        rhs: &Expr,
        env: &mut Env,
    ) -> Ty {
        let span = expr.span;
        let mut lt = self.check_expr(lhs, env);
        let mut rt = if *op == BinOp::And {
            let mut rhs_env = env.clone();
            self.narrow_cond(lhs, true, &mut rhs_env, true);
            let rt = self.check_expr(rhs, &mut rhs_env);
            for (name, v) in &rhs_env.vars {
                if v.is_linear && v.moved && env.vars.get(name).is_some_and(|ov| !ov.moved) {
                    self.diags.push(Diag::error(
                        "F222",
                        rhs.span,
                        format!("linear value `{name}` conditionally moved inside short-circuit `&&`"),
                    ));
                }
            }
            rt
        } else if *op == BinOp::Or {
            let mut rhs_env = env.clone();
            self.narrow_cond(lhs, false, &mut rhs_env, true);
            let rt = self.check_expr(rhs, &mut rhs_env);
            for (name, v) in &rhs_env.vars {
                if v.is_linear && v.moved && env.vars.get(name).is_some_and(|ov| !ov.moved) {
                    self.diags.push(Diag::error(
                        "F222",
                        rhs.span,
                        format!("linear value `{name}` conditionally moved inside short-circuit `||`"),
                    ));
                }
            }
            rt
        } else {
            self.check_expr(rhs, env)
        };
        // A negative literal next to an `i128` operand is an `i128` literal.
        if lt == Ty::I128 && is_negative_untyped_int(rhs) {
            rt = Ty::I128;
        } else if rt == Ty::I128 && is_negative_untyped_int(lhs) {
            lt = Ty::I128;
        }
        match op {
            BinOp::Add
            | BinOp::Sub
            | BinOp::Mul
            | BinOp::Div
            | BinOp::Mod
            | BinOp::BitAnd
            | BinOp::BitOr
            | BinOp::BitXor
            | BinOp::Shl
            | BinOp::Shr => {
                if lt.is_error() || rt.is_error() {
                    return Ty::Error;
                }
                if lt.is_float() || rt.is_float() {
                    if !matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div) {
                        self.diags.push(Diag::error(
                            "F201",
                            span,
                            format!("operator `{op:?}` is not supported on floating-point values"),
                        ));
                    }
                    if !types_compat(&lt, &rt) {
                        self.diags.push(
                            Diag::error(
                                "F201",
                                span,
                                format!("mismatched float operand types `{lt}` and `{rt}`"),
                            )
                            .with_help("cast explicitly with `as f32` or `as f64`"),
                        );
                    }
                    return match (&lt, &rt) {
                        (Ty::F32, _) | (_, Ty::F32) => Ty::F32,
                        (Ty::F64, _) | (_, Ty::F64) => Ty::F64,
                        _ => Ty::FloatLit,
                    };
                }
                if *op == BinOp::Div || *op == BinOp::Mod {
                    fn is_nonzero_const_lit(e: &Expr) -> bool {
                        match &e.kind {
                            ExprKind::Int(k) => *k > 0,
                            ExprKind::Cast { expr: inner, .. }
                            | ExprKind::Neg(inner) => is_nonzero_const_lit(inner),
                            ExprKind::Binary { op: BinOp::Add, lhs, rhs } => {
                                is_nonzero_const_lit(lhs) || is_nonzero_const_lit(rhs)
                            }
                            ExprKind::Binary { op: BinOp::Shl, lhs, .. } => {
                                is_nonzero_const_lit(lhs)
                            }
                            _ => false,
                        }
                    }
                    let rhs_const_nz = is_nonzero_const_lit(rhs)
                        || matches!(rt, Ty::IntLit128(v) if v > 0)
                        || self.is_expr_nonzero(rhs, env)
                        || self.cur_fn.proof_discharges_bounds;
                    if !rhs_const_nz {
                        let rhs_str = format_expr_brief(rhs);
                        if let Some((rlo, rhi)) = self.expr_interval(rhs, env) {
                            let iv_desc = format_interval(rlo, rhi);
                            self.diags.push(
                                Diag::error(
                                    "F302",
                                    rhs.span,
                                    format!("divisor `{rhs_str}` not proven non-zero (Tier-1 range proof)"),
                                )
                                .with_note(format!(
                                    "prover deduced `{rhs_str}` is in {iv_desc}, which includes `0`"
                                ))
                                .with_help(format!("guard with `if {rhs_str} > 0 {{ ... }}` or `if {rhs_str} != 0 {{ ... }}`")),
                            );
                        } else {
                            self.diags.push(
                                Diag::error(
                                    "F302",
                                    rhs.span,
                                    format!("divisor `{rhs_str}` not proven non-zero (Tier-1 range proof)"),
                                )
                                .with_help(format!("guard with `if {rhs_str} > 0 {{ ... }}` or `if {rhs_str} != 0 {{ ... }}`")),
                            );
                        }
                    }
                }
                if matches!(op, BinOp::Shl | BinOp::Shr) {
                    if !rt.is_int() {
                        self.diags.push(Diag::error(
                            "F201",
                            rhs.span,
                            format!("shift amount must be an integer, got `{rt}`"),
                        ));
                    }
                    if matches!(lt, Ty::I128 | Ty::U128) {
                        return lt;
                    }
                    let lhs_lit: Option<u128> = match lt {
                        Ty::IntLit128(v) => Some(v),
                        Ty::RefinedUsize { lo, hi } if lo == hi => Some(lo as u128),
                        _ => None,
                    };
                    let rhs_lit: Option<u32> = match rt {
                        Ty::RefinedUsize { lo, hi } if lo == hi && lo < 128 => Some(lo as u32),
                        _ => None,
                    };
                    if let (Some(lv), Some(sv)) = (lhs_lit, rhs_lit) {
                        let res = if *op == BinOp::Shl {
                            lv.wrapping_shl(sv)
                        } else {
                            lv.wrapping_shr(sv)
                        };
                        if (*op == BinOp::Shl && sv >= 64) || res > u64::MAX as u128 {
                            return Ty::IntLit128(res);
                        }
                    }
                    if matches!(lt, Ty::IntLit128(_)) {
                        return Ty::U128;
                    }
                } else if lt.is_int128() || rt.is_int128() {
                    if !types_compat(&lt, &rt) {
                        self.diags.push(
                            Diag::error(
                                "F201",
                                span,
                                format!("mismatched integer operand types `{lt}` and `{rt}`"),
                            )
                            .with_help("cast explicitly with `as i128` or `as u128`"),
                        );
                    }
                    if lt == Ty::I128 || rt == Ty::I128 {
                        return Ty::I128;
                    }
                    if lt == Ty::U128 || rt == Ty::U128 {
                        return Ty::U128;
                    }
                    let lval = match lt {
                        Ty::IntLit128(v) => Some(v),
                        Ty::RefinedUsize { lo, hi } if lo == hi => Some(lo as u128),
                        _ => None,
                    };
                    let rval = match rt {
                        Ty::IntLit128(v) => Some(v),
                        Ty::RefinedUsize { lo, hi } if lo == hi => Some(lo as u128),
                        _ => None,
                    };
                    if let (Some(a), Some(b)) = (lval, rval) {
                        let folded = match op {
                            BinOp::Add => a.wrapping_add(b),
                            BinOp::Sub => a.wrapping_sub(b),
                            BinOp::Mul => a.wrapping_mul(b),
                            BinOp::Div if b != 0 => a / b,
                            BinOp::Mod if b != 0 => a % b,
                            BinOp::BitAnd => a & b,
                            BinOp::BitOr => a | b,
                            BinOp::BitXor => a ^ b,
                            _ => a,
                        };
                        return if let Ok(u) = u64::try_from(folded) {
                            Ty::RefinedUsize { lo: u, hi: u }
                        } else {
                            Ty::IntLit128(folded)
                        };
                    }
                    return Ty::U128;
                }
                self.binary_result_ty(*op, expr, lhs, rhs, &lt, &rt)
            }
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                if !lt.is_error()
                    && !rt.is_error()
                    && (lt.is_int128() || rt.is_int128())
                    && !types_compat(&lt, &rt)
                {
                    self.diags.push(
                        Diag::error(
                            "F201",
                            span,
                            format!("cannot compare `{lt}` and `{rt}`"),
                        )
                        .with_help("cast explicitly with `as i128` or `as u128`"),
                    );
                }
                Ty::Bool
            }
            BinOp::And | BinOp::Or | BinOp::Implies => Ty::Bool,
        }
    }

    pub(super) fn check_field(
        &mut self,
        base: &Expr,
        field: &str,
        span: Span,
        env: &mut Env,
    ) -> Ty {
        let bt = self.check_expr(base, env);
        if bt.is_error() {
            return Ty::Error;
        }
        match (&bt, field) {
            (Ty::SliceU8, "len")
            | (Ty::Slice(_), "len")
            | (Ty::Buf(_), "len")
            | (Ty::Buf(_), "cap")
            | (Ty::Str, "len")
            | (Ty::Array(_, _), "len") => Ty::Usize,
            (Ty::Struct(sname), f) => {
                if let Some(sinfo) = self.structs.get(sname) {
                    if let Some((_, fty, _)) = sinfo.fields.iter().find(|(n, _, _)| n == f) {
                        return fty.clone();
                    }
                }
                let field_span = Span::new(
                    span.end.saturating_sub(f.len()),
                    span.end,
                );
                self.emit_unknown_field(sname, f, span, field_span);
                Ty::Error
            }
            (other, f) => {
                let mut d = Diag::error(
                    "F201",
                    span,
                    format!("type `{other}` has no field `{f}`"),
                );
                let avail: &[&str] = match other {
                    Ty::SliceU8 | Ty::Slice(_) | Ty::Str | Ty::Array(_, _) => &["len"],
                    Ty::Buf(_) => &["len", "cap"],
                    _ => &[],
                };
                if !avail.is_empty() {
                    d = d.with_note(format!("available fields on `{other}`: {}", avail.join(", ")));
                    let suggs = did_you_mean(f, avail.iter().copied());
                    if let Some(h) = format_did_you_mean(&suggs) {
                        d = d.with_help(h);
                    }
                }
                self.diags.push(d);
                Ty::Error
            }
        }
    }

    pub(super) fn check_index(
        &mut self,
        base: &Expr,
        index: &Expr,
        span: Span,
        env: &mut Env,
    ) -> Ty {
        let bt = self.check_expr(base, env);
        let idx_ty = self.check_expr(index, env);
        if bt.is_error() {
            return Ty::Error;
        }
        match bt {
            Ty::SliceU8 => {
                if !idx_ty.is_error() {
                    self.check_slice_index_bounds(base, index, 1, span, env);
                }
                Ty::U8
            }
            Ty::Slice(elem) => {
                if !idx_ty.is_error() {
                    self.check_slice_index_bounds(base, index, 1, span, env);
                }
                *elem
            }
            Ty::Buf(elem) => {
                if !idx_ty.is_error() {
                    self.check_slice_index_bounds(base, index, 1, span, env);
                }
                *elem
            }
            Ty::Array(elem, len) => {
                if !idx_ty.is_error() {
                    let target_label = format_expr_brief(base);
                    self.check_array_len_bounds(&target_label, len, index, span, env);
                }
                *elem
            }
            other => {
                self.diags.push(Diag::error(
                    "F201",
                    span,
                    format!("cannot index into type `{other}`"),
                ));
                Ty::Error
            }
        }
    }

    pub(super) fn check_slice_range(
        &mut self,
        base: &Expr,
        lo: &Expr,
        hi: &Expr,
        span: Span,
        env: &mut Env,
    ) -> Ty {
        let bt = self.check_expr(base, env);
        let lo_ty = self.check_expr(lo, env);
        let hi_ty = self.check_expr(hi, env);
        if bt.is_error() || lo_ty.is_error() || hi_ty.is_error() {
            return Ty::Error;
        }
        let ret_ty = match &bt {
            Ty::SliceU8 => Ty::SliceU8,
            Ty::Str => Ty::Str,
            Ty::Slice(elem) => Ty::Slice(elem.clone()),
            Ty::Buf(elem) => {
                if **elem == Ty::U8 {
                    Ty::SliceU8
                } else {
                    Ty::Slice(elem.clone())
                }
            }
            Ty::Array(elem, _) => {
                if **elem == Ty::U8 {
                    Ty::SliceU8
                } else {
                    Ty::Slice(elem.clone())
                }
            }
            _ => {
                self.diags.push(Diag::error(
                    "F201",
                    span,
                    format!(
                        "slice range requires `Slice<T>`, `Buf<T>`, `str`, or array, found `{bt}`"
                    ),
                ));
                return Ty::Error;
            }
        };
        if let Ty::Array(_, arr_len) = &bt {
            let hi_ok = self
                .expr_interval(hi, env)
                .map(|(_, hi_max)| hi_max <= *arr_len as u64)
                .unwrap_or(false)
                || matches!(
                    &hi.kind,
                    ExprKind::Field { base: fb, field }
                        if field == "len"
                            && matches!((&base.kind, &fb.kind), (ExprKind::Var(a), ExprKind::Var(b)) if a == b)
                );
            if hi_ok {
                self.proven_bounds_checks += 1;
            } else {
                let hi_str = format_expr_brief(hi);
                self.diags.push(
                    Diag::error(
                        "F301",
                        span,
                        format!("slice upper bound `{hi_str}` not proven `<= {arr_len}`"),
                    )
                    .with_help(format!(
                        "guard with `if {hi_str} <= {arr_len} {{ ... }}`"
                    )),
                );
            }
        } else if let Some(sl) = expr_buf_path(base) {
            let hi_iv = self.expr_interval(hi, env);
            let hi_ok = match &hi.kind {
                ExprKind::Var(h) => env
                    .vars
                    .get(h)
                    .map(|v| {
                        v.le_slice.as_deref() == Some(sl.as_str())
                            || v.slice_margin.contains_key(&sl)
                    })
                    .unwrap_or(false),
                _ => false,
            } || expr_len_of(hi, env).as_deref() == Some(sl.as_str())
                || self.expr_bounded_by_slice_len(hi, env).as_deref() == Some(sl.as_str())
                || self.expr_to_sym(hi, env).is_some_and(|sym| {
                    env.sym_le_slice.contains(&(sym.clone(), sl.clone()))
                        || env.sym_bounds.contains_key(&(sym, sl.clone()))
                })
                || hi_iv.is_some_and(|(_, hi_max)| {
                    hi_max == 0
                        || env
                            .min_buf_len
                            .get(&sl)
                            .is_some_and(|&min_l| hi_max <= min_l)
                });
            if hi_ok {
                self.proven_bounds_checks += 1;
            } else {
                let hi_str = format_expr_brief(hi);
                self.diags.push(
                    Diag::error(
                        "F301",
                        span,
                        format!("slice upper bound `{hi_str}` not proven `<= {sl}.len`"),
                    )
                    .with_help(format!(
                        "guard with `if {hi_str} <= {sl}.len {{ ... }}` or clamp with `min({hi_str}, {sl}.len)`"
                    )),
                );
            }
        }
        ret_ty
    }
}
