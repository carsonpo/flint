//! Expression, builtin effect, function call, SIMD, and container (`Buf<T>`/`Box<T>`) checking.

mod builtin;
mod call;
mod container;
mod match_expr;
mod method;
mod ops;
mod simd;

use super::*;

impl<'a> Checker<'a> {
    pub(crate) fn check_expr_expected(
        &mut self,
        expr: &Expr,
        expected: Option<&Ty>,
        env: &mut Env,
    ) -> Ty {
        match &expr.kind {
            ExprKind::ArrayLit(elems) => {
                if elems.is_empty() {
                    self.diags.push(Diag::error(
                        "F201",
                        expr.span,
                        "empty array literal `[]` is not allowed (fixed-size arrays require at least 1 element)",
                    ));
                    return Ty::Error;
                }
                if let Some(Ty::Array(exp_elem, exp_len)) = expected {
                    let len_mismatch = elems.len() != *exp_len;
                    if len_mismatch {
                        self.diags.push(
                            Diag::error(
                                "F201",
                                expr.span,
                                format!(
                                    "array literal has {} element(s), expected `{exp_len}` for `[{exp_len}]{exp_elem}`",
                                    elems.len()
                                ),
                            )
                            .with_primary_label(format!("expected {exp_len} element(s), found {}", elems.len())),
                        );
                    }
                    for (idx, el) in elems.iter().enumerate() {
                        let et = self.check_expr_expected(el, Some(exp_elem.as_ref()), env);
                        if !et.is_error() && !types_compat(&et, exp_elem) {
                            self.diags.push(
                                Diag::error(
                                    "F201",
                                    el.span,
                                    format!("array element {idx} expects `{exp_elem}`, got `{et}`"),
                                )
                                .with_primary_label(format!("expected `{exp_elem}`, found `{et}`")),
                            );
                        }
                    }
                    return if len_mismatch {
                        Ty::Error
                    } else {
                        Ty::Array(exp_elem.clone(), *exp_len)
                    };
                }
                let mut elem_ty: Option<Ty> = None;
                let mut had_err = false;
                for (idx, el) in elems.iter().enumerate() {
                    let et = self.check_expr(el, env);
                    if et.is_error() {
                        had_err = true;
                        continue;
                    }
                    match &elem_ty {
                        None => elem_ty = Some(et),
                        Some(cur) => {
                            if (matches!(cur, Ty::RefinedUsize { .. })
                                && et.is_int()
                                && !matches!(et, Ty::RefinedUsize { .. }))
                                || (*cur == Ty::FloatLit && matches!(et, Ty::F32 | Ty::F64))
                            {
                                elem_ty = Some(et);
                            } else if !matches!(et, Ty::RefinedUsize { .. }) && !same_repr(&et, cur) {
                                had_err = true;
                                self.diags.push(
                                    Diag::error(
                                        "F201",
                                        el.span,
                                        format!(
                                            "array literal element {idx} type mismatch: expected `{cur}`, found `{et}`"
                                        ),
                                    )
                                    .with_primary_label(format!("expected `{cur}`, found `{et}`")),
                                );
                            }
                        }
                    }
                }
                if had_err {
                    return Ty::Error;
                }
                let raw = elem_ty.unwrap_or(Ty::Error);
                let norm = if matches!(raw, Ty::RefinedUsize { .. }) {
                    Ty::Usize
                } else if matches!(raw, Ty::IntLit128(_)) {
                    Ty::U128
                } else if raw == Ty::FloatLit {
                    Ty::F64
                } else {
                    raw
                };
                Ty::Array(Box::new(norm), elems.len())
            }
            ExprKind::ArrayRepeat { val, len } => {
                if let Some(Ty::Array(exp_elem, exp_len)) = expected {
                    if *len != *exp_len {
                        self.diags.push(
                            Diag::error(
                                "F201",
                                expr.span,
                                format!(
                                    "array repeat has length `{len}`, expected `{exp_len}` for `[{exp_len}]{exp_elem}`"
                                ),
                            )
                            .with_primary_label(format!("expected length {exp_len}, found {len}")),
                        );
                        let _ = self.check_expr_expected(val, Some(exp_elem.as_ref()), env);
                        return Ty::Error;
                    }
                    let vt = self.check_expr_expected(val, Some(exp_elem.as_ref()), env);
                    if vt.is_error() {
                        return Ty::Error;
                    }
                    if !types_compat(&vt, exp_elem) {
                        self.diags.push(
                            Diag::error(
                                "F201",
                                val.span,
                                format!("array element expects `{exp_elem}`, got `{vt}`"),
                            )
                            .with_primary_label(format!("expected `{exp_elem}`, found `{vt}`")),
                        );
                        return Ty::Error;
                    }
                    return Ty::Array(exp_elem.clone(), *len);
                }
                self.check_expr(expr, env)
            }
            ExprKind::Block(blk) if expected.is_some() => {
                let outer_keys: BTreeSet<String> = env.vars.keys().cloned().collect();
                let sc_depth = env.push_scope();
                let ty = self.check_block_expected(blk, expected, env);
                if !block_always_exits(blk) {
                    self.run_cleanups_down_to(env, sc_depth);
                    self.check_unconsumed_linear(
                        env,
                        Some(&outer_keys),
                        crate::stmt::block_exit_span(blk),
                        "block exits here",
                    );
                }
                env.pop_scope();
                ty
            }
            // The caller of this unsafe primitive states the element type of the memory.
            ExprKind::Call { callee, .. }
                if callee == "__slice_from_raw" && matches!(expected, Some(Ty::Slice(_))) =>
            {
                match (self.check_expr(expr, env), expected) {
                    (Ty::SliceU8, Some(t)) => t.clone(),
                    (t, _) => t,
                }
            }
            _ if expected == Some(&Ty::I128) && is_negative_untyped_int(expr) => {
                self.check_expr(expr, env);
                Ty::I128
            }
            _ => self.check_expr(expr, env),
        }
    }

    pub(crate) fn check_expr(&mut self, expr: &Expr, env: &mut Env) -> Ty {
        let ty = self.check_expr_inner(expr, env);
        // The Tier-1 bounds prover asks later if an expression can be negative.
        if matches!(
            expr.kind,
            ExprKind::Call { .. }
                | ExprKind::MethodCall { .. }
                | ExprKind::Index { .. }
                | ExprKind::If { .. }
                | ExprKind::Match { .. }
                | ExprKind::Block(_)
                | ExprKind::Try(_)
                | ExprKind::Deref(_)
                | ExprKind::Not(_)
        ) {
            let key = (expr.span.start, expr.span.end);
            if ty.is_signed_int() {
                self.signed_expr_tys.insert(key, ty.clone());
            } else if !self.signed_expr_tys.is_empty() {
                self.signed_expr_tys.remove(&key);
            }
        }
        ty
    }

    fn check_expr_inner(&mut self, expr: &Expr, env: &mut Env) -> Ty {
        match &expr.kind {
            ExprKind::Int(v) => {
                if let Ok(u) = u64::try_from(*v) {
                    Ty::RefinedUsize { lo: u, hi: u }
                } else {
                    Ty::IntLit128(*v)
                }
            }
            ExprKind::Float(_, suffix) => match suffix {
                Some(true) => Ty::F32,
                Some(false) => Ty::F64,
                None => Ty::FloatLit,
            },
            ExprKind::Byte(_) => Ty::U8,
            ExprKind::Bool(_) => Ty::Bool,
            ExprKind::Str(_) => Ty::Str,
            ExprKind::Embed { .. } => Ty::SliceU8,
            ExprKind::Var(name) => {
                if let Some(info) = env.vars.get(name).cloned() {
                    if info.moved {
                        self.emit_use_after_move(expr.span, name, &info);
                    }
                    if let Some(ref owner) = info.invalidated_by {
                        self.diags.push(
                            Diag::error(
                                "F223",
                                expr.span,
                                format!(
                                    "borrowed view `{name}` was invalidated by mutation or free of `{owner}`"
                                ),
                            )
                            .with_primary_label(format!("`{name}` cannot be used after `{owner}` changed")),
                        );
                    }
                    info.ty.clone()
                } else if let Some((cty, _)) = self.consts.get(name) {
                    cty.clone()
                } else if let Some(sig) = self.fns.get(name) {
                    if !sig.is_extern_c {
                        let is_scalar_fnptr_ty = |t: &Ty| {
                            matches!(
                                t,
                                Ty::U8
                                    | Ty::U16
                                    | Ty::U32
                                    | Ty::U64
                                    | Ty::Usize
                                    | Ty::RefinedUsize { .. }
                                    | Ty::I8
                                    | Ty::I16
                                    | Ty::I32
                                    | Ty::I64
                                    | Ty::Isize
                                    | Ty::F32
                                    | Ty::F64
                                    | Ty::Bool
                                    | Ty::Void
                                    | Ty::FnPtr(_)
                            )
                        };
                        let has_non_c_abi = sig.params.iter().any(|(m, _, t)| {
                            *m != ParamMode::Borrow || !is_scalar_fnptr_ty(t)
                        }) || !is_scalar_fnptr_ty(&sig.ret);
                        if has_non_c_abi {
                            self.diags.push(Diag::error(
                                "F201",
                                expr.span,
                                format!(
                                    "cannot take function pointer to non-`extern \"C\"` function `{name}` with non-scalar or `inout` signature"
                                ),
                            ));
                        }
                    }
                    self.addr_taken_fns.insert(name.clone());
                    let ps: Vec<Ty> = sig.params.iter().map(|(_, _, t)| t.clone()).collect();
                    Ty::FnPtr(Some((ps, Box::new(sig.ret.clone()))))
                } else {
                    self.emit_unknown_ident(name, expr.span, "identifier", env, true);
                    Ty::Error
                }
            }
            ExprKind::Block(blk) => {
                let outer: BTreeSet<String> = env.vars.keys().cloned().collect();
                let mut sub = env.clone();
                let sc_depth = sub.push_scope();
                let ty = self.check_block(blk, &mut sub);
                if let Some(tail) = &blk.tail {
                    if let ExprKind::Var(v) = &tail.kind {
                        if let Some(info) = sub.vars.get_mut(v) {
                            if info.is_linear {
                                info.moved = true;
                            }
                        }
                    }
                }
                if !block_always_exits(blk) {
                    self.run_cleanups_down_to(&mut sub, sc_depth);
                    let exit_sp = if blk.span.end > blk.span.start {
                        Span::new(blk.span.end - 1, blk.span.end)
                    } else {
                        blk.span
                    };
                    self.check_unconsumed_linear(&sub, Some(&outer), exit_sp, "block exits here");
                }
                sub.pop_scope();
                merge_alias_owners_from(env, &sub, &outer);
                for k in &outer {
                    if sub.vars[k].moved {
                        let v = env.vars.get_mut(k).unwrap();
                        v.moved = true;
                        if v.move_span.is_none() {
                            v.move_span = sub.vars[k].move_span;
                        }
                    }
                }
                ty
            }
            ExprKind::If { cond, then_blk, else_blk } => {
                let cty = self.check_expr(cond, env);
                if cty != Ty::Bool {
                    self.diags.push(Diag::error("F201", cond.span, "`if` condition must be `bool`"));
                }
                let outer_keys: BTreeSet<String> = env.vars.keys().cloned().collect();
                let mut then_env = env.clone();
                let t_depth = then_env.push_scope();
                self.narrow_cond(cond, true, &mut then_env, true);
                let then_ty = self.check_block(then_blk, &mut then_env);
                if let Some(tail) = &then_blk.tail {
                    if let ExprKind::Var(v) = &tail.kind {
                        if let Some(info) = then_env.vars.get_mut(v) {
                            if info.is_linear {
                                info.moved = true;
                            }
                        }
                    }
                }
                let then_exits = block_always_exits(then_blk);
                if !then_exits {
                    self.run_cleanups_down_to(&mut then_env, t_depth);
                    self.check_unconsumed_linear(
                        &then_env,
                        Some(&outer_keys),
                        crate::stmt::block_exit_span(then_blk),
                        "`if` branch exits here",
                    );
                }
                then_env.pop_scope();
                if let Some(eb) = else_blk {
                    let mut else_env = env.clone();
                    let e_depth = else_env.push_scope();
                    self.narrow_cond(cond, false, &mut else_env, true);
                    let else_ty = self.check_block(eb, &mut else_env);
                    if let Some(tail) = &eb.tail {
                        if let ExprKind::Var(v) = &tail.kind {
                            if let Some(info) = else_env.vars.get_mut(v) {
                                if info.is_linear {
                                    info.moved = true;
                                }
                            }
                        }
                    }
                    let else_exits = block_always_exits(eb);
                    if !else_exits {
                        self.run_cleanups_down_to(&mut else_env, e_depth);
                        self.check_unconsumed_linear(
                            &else_env,
                            Some(&outer_keys),
                            crate::stmt::block_exit_span(eb),
                            "`else` branch exits here",
                        );
                    }
                    else_env.pop_scope();
                    for k in &outer_keys {
                        let t_m = then_env.vars[k].moved;
                        let e_m = else_env.vars[k].moved;
                        let is_lin = env.vars[k].is_linear;
                        match (then_exits, else_exits) {
                            (false, false) => {
                                if is_lin && t_m != e_m {
                                    self.diags.push(
                                        Diag::error(
                                            "F222",
                                            expr.span,
                                            format!(
                                                "linear resource `{k}` consumed in only one branch of `if`"
                                            ),
                                        )
                                        .with_note("consume `{k}` in both branches or neither"),
                                    );
                                }
                                env.vars.get_mut(k).unwrap().moved = t_m || e_m;
                            }
                            (false, true) => {
                                env.vars.get_mut(k).unwrap().moved = t_m;
                            }
                            (true, false) => {
                                env.vars.get_mut(k).unwrap().moved = e_m;
                            }
                            (true, true) => {
                                env.vars.get_mut(k).unwrap().moved = t_m || e_m;
                            }
                        }
                    }
                    match (then_exits, else_exits) {
                        (false, true) => merge_surviving_branch_facts(env, &then_env, &outer_keys),
                        (true, false) => merge_surviving_branch_facts(env, &else_env, &outer_keys),
                        (false, false) => join_branch_facts(env, &then_env, &else_env, &outer_keys),
                        (true, true) => {}
                    }
                    match (then_exits, else_exits) {
                        (false, true) => then_ty,
                        (true, false) => else_ty,
                        (true, true) => Ty::Void,
                        (false, false) => {
                            if !types_compat(&then_ty, &else_ty) {
                                self.diags.push(Diag::error(
                                    "F201",
                                    expr.span,
                                    format!(
                                        "`if` branches have incompatible types `{then_ty:?}` and `{else_ty:?}`"
                                    ),
                                ));
                                then_ty
                            } else if let Some(t) = match (&then_blk.tail, &eb.tail) {
                                (Some(a), Some(b)) => common_arm_ty(&[(a, &then_ty), (b, &else_ty)]),
                                _ => None,
                            } {
                                t
                            } else if matches!(
                                then_ty,
                                Ty::RefinedUsize { .. } | Ty::FloatLit | Ty::IntLit128(_)
                            ) && !matches!(
                                else_ty,
                                Ty::RefinedUsize { .. } | Ty::FloatLit | Ty::IntLit128(_)
                            ) {
                                else_ty
                            } else {
                                then_ty
                            }
                        }
                    }
                } else {
                    if then_exits {
                        self.narrow_cond(cond, false, env, true);
                    } else {
                        for k in &outer_keys {
                            let was_m = env.vars[k].moved;
                            let t_m = then_env.vars[k].moved;
                            if !was_m && t_m {
                                if env.vars[k].is_linear {
                                    self.diags.push(
                                        Diag::error(
                                            "F222",
                                            expr.span,
                                            format!(
                                                "linear resource `{k}` conditionally consumed in `if` without `else`"
                                            ),
                                        )
                                        .with_note("add an `else` branch that also consumes `{k}`"),
                                    );
                                }
                                env.vars.get_mut(k).unwrap().moved = true;
                            }
                        }
                        let mut fallthrough_env = env.clone();
                        self.narrow_cond(cond, false, &mut fallthrough_env, true);
                        join_branch_facts(env, &then_env, &fallthrough_env, &outer_keys);
                    }
                    Ty::Void
                }
            }
            ExprKind::StructLit { name, fields, .. } => {
                let Some(sinfo) = self.structs.get(name).cloned() else {
                    let mut d = Diag::error("F202", expr.span, format!("unknown struct `{name}`"))
                        .with_primary_label("struct not found");
                    let cands: Vec<&str> = self.structs.keys().map(String::as_str).collect();
                    let suggs = did_you_mean(name, cands);
                    if let Some(h) = format_did_you_mean(&suggs) {
                        d = d.with_help(h);
                    }
                    if let Some(&best) = suggs.first() {
                        let name_sp = Span::new(expr.span.start, expr.span.start + name.len());
                        d = d.with_suggestion(
                            format!("replace `{name}` with `{best}`"),
                            name_sp,
                            best,
                            if suggs.len() == 1 {
                                Applicability::MachineApplicable
                            } else {
                                Applicability::MaybeIncorrect
                            },
                        );
                    }
                    self.diags.push(d);
                    for (_, fexpr) in fields {
                        let _ = self.check_expr(fexpr, env);
                    }
                    return Ty::Error;
                };
                let mut provided = BTreeSet::new();
                for (fname, fexpr) in fields {
                    let expected_field_ty = sinfo
                        .fields
                        .iter()
                        .find(|(n, _, _)| n == fname)
                        .map(|(_, t, _)| t.clone());
                    let fty = self.check_expr_expected(fexpr, expected_field_ty.as_ref(), env);
                    if self.is_linear_ty(&fty) {
                        match &fexpr.kind {
                            ExprKind::Var(src_v) => {
                                if let Some(sv) = env.vars.get_mut(src_v) {
                                    if !sv.owned {
                                        self.diags.push(Diag::error(
                                            "F220",
                                            fexpr.span,
                                            format!("cannot move or copy borrowed linear value `{src_v}`"),
                                        ));
                                    } else if sv.is_linear {
                                        sv.moved = true;
                                        sv.move_span = Some(fexpr.span);
                                    }
                                }
                            }
                            ExprKind::Field { .. } => {
                                self.diags.push(Diag::error(
                                    "F220",
                                    fexpr.span,
                                    "cannot move or copy linear `Buf<T>` field out of struct",
                                ));
                            }
                            _ => {}
                        }
                    } else if let ExprKind::Var(src_v) = &fexpr.kind {
                        if let Some(sv) = env.vars.get_mut(src_v) {
                            if sv.is_linear {
                                sv.moved = true;
                                sv.move_span = Some(fexpr.span);
                            }
                        }
                    }
                    provided.insert(fname.as_str());
                    if let Some((_, expected_ty, _)) = sinfo.fields.iter().find(|(n, _, _)| n == fname) {
                        if !types_compat(&fty, expected_ty) {
                            self.diags.push(
                                Diag::error(
                                    "F201",
                                    fexpr.span,
                                    format!("field `{name}.{fname}` expects `{expected_ty}`, got `{fty}`"),
                                )
                                .with_primary_label(format!("expected `{expected_ty}`, found `{fty}`"))
                                .with_secondary_label(sinfo.decl_span, format!("struct `{name}` defined here")),
                            );
                        }
                    } else {
                        self.emit_unknown_field(name, fname, fexpr.span, fexpr.span);
                    }
                }
                let missing: Vec<&str> = sinfo
                    .fields
                    .iter()
                    .filter(|(req_name, _, _)| !provided.contains(req_name.as_str()))
                    .map(|(n, _, _)| n.as_str())
                    .collect();
                for req_name in missing {
                    self.diags.push(
                        Diag::error(
                            "F201",
                            expr.span,
                            format!("missing field `{req_name}` in `{name}` literal"),
                        )
                        .with_secondary_label(sinfo.decl_span, format!("struct `{name}` defined here")),
                    );
                }
                Ty::Struct(name.clone())
            }
            ExprKind::IfLet { .. } => Ty::Void,
            ExprKind::Tuple(elems) => {
                let tys: Vec<Ty> = elems.iter().map(|e| self.check_expr(e, env)).collect();
                Ty::Tuple(tys)
            }
            ExprKind::Deref(inner) => {
                let it = self.check_expr(inner, env);
                if it.is_error() {
                    return Ty::Error;
                }
                match it {
                    Ty::Box(elem) => {
                        if self.is_linear_ty(&elem) {
                            self.diags.push(
                                Diag::error(
                                    "F220",
                                    expr.span,
                                    format!("cannot dereference/copy linear value `{elem}` out of `Box<{elem}>`"),
                                )
                                .with_help("use `.unbox()` to consume the `Box` and take ownership of its inner value"),
                            );
                        }
                        *elem
                    }
                    other => {
                        self.diags.push(Diag::error(
                            "F201",
                            expr.span,
                            format!("cannot dereference type `{other}` (only `Box<T>` supports `*`)"),
                        ));
                        Ty::Error
                    }
                }
            }
            ExprKind::Try(inner) => {
                let it = self.check_expr(inner, env);
                if it.is_error() {
                    return Ty::Error;
                }
                // Consuming a local linear `Option<T>` / `Result<T, E>` via `?` moves it!
                if self.is_linear_ty(&it) {
                    if let ExprKind::Var(vn) = &inner.kind {
                        if let Some(vi) = env.vars.get_mut(vn) {
                            if !vi.owned {
                                self.diags.push(Diag::error(
                                    "F220",
                                    inner.span,
                                    format!("cannot apply `?` to borrowed linear value `{vn}`"),
                                ));
                            } else {
                                vi.moved = true;
                                vi.move_span = Some(expr.span);
                            }
                        }
                    }
                }
                let Ty::Enum(ename) = &it else {
                    self.diags.push(Diag::error(
                        "F201",
                        expr.span,
                        format!("`?` operator requires `Option<T>` or `Result<T, E>`, found `{it}`"),
                    ));
                    return Ty::Error;
                };
                let Some((orig, targs)) = self.enum_origins.get(ename).cloned() else {
                    self.diags.push(Diag::error(
                        "F201",
                        expr.span,
                        format!("`?` operator requires `Option<T>` or `Result<T, E>`, found `{it}`"),
                    ));
                    return Ty::Error;
                };
                let ok_ty = match orig.as_str() {
                    "Option" if targs.len() == 1 => {
                        let ret_ok = matches!(&env.ret_ty, Ty::Enum(ren) if self.enum_origins.get(ren).is_some_and(|(o, _)| o == "Option"));
                        if !ret_ok {
                            self.diags.push(Diag::error(
                                "F201",
                                expr.span,
                                format!("`?` on `Option` requires enclosing function to return `Option<...>`, found `{}`", env.ret_ty),
                            ));
                        }
                        targs[0].clone()
                    }
                    "Result" if targs.len() == 2 => {
                        let mut err_ok = false;
                        if let Ty::Enum(ren) = &env.ret_ty {
                            if let Some((ro, rargs)) = self.enum_origins.get(ren) {
                                if ro == "Result" && rargs.len() == 2 && types_compat(&targs[1], &rargs[1]) {
                                    err_ok = true;
                                }
                            }
                        }
                        if !err_ok {
                            self.diags.push(Diag::error(
                                "F201",
                                expr.span,
                                format!(
                                    "`?` on `Result<{}, {}>` is incompatible with enclosing return type `{}`",
                                    targs[0], targs[1], env.ret_ty
                                ),
                            ));
                        }
                        targs[0].clone()
                    }
                    _ => {
                        self.diags.push(Diag::error(
                            "F201",
                            expr.span,
                            format!("`?` operator requires `Option<T>` or `Result<T, E>`, found `{it}`"),
                        ));
                        return Ty::Error;
                    }
                };
                // Simulate the early-return error path: run all active defers & drop hooks and verify F222!
                let mut err_env = env.clone();
                self.run_cleanups_down_to(&mut err_env, 0);
                if let Some(ref dsv) = err_env.drop_self_var.clone() {
                    if let Some(info) = err_env.vars.get_mut(dsv) {
                        info.moved = true;
                    }
                }
                self.check_unconsumed_linear(&err_env, None, expr.span, "early `?` return here");
                ok_ty
            }
            ExprKind::EnumLit { enum_name, variant, payloads, .. } => {
                let Some(einfo) = self.enums.get(enum_name).cloned() else {
                    let mut d = Diag::error("F202", expr.span, format!("unknown enum `{enum_name}`"))
                        .with_primary_label("enum not found");
                    let cands: Vec<&str> = self.enums.keys().map(String::as_str).collect();
                    let suggs = did_you_mean(enum_name, cands);
                    if let Some(h) = format_did_you_mean(&suggs) {
                        d = d.with_help(h);
                    }
                    self.diags.push(d);
                    for p in payloads {
                        let _ = self.check_expr(p, env);
                    }
                    return Ty::Error;
                };
                let Some((_, expected_pays, _)) = einfo.variants.iter().find(|(n, _, _)| n == variant) else {
                    let vnames: Vec<&str> = einfo.variants.iter().map(|(n, _, _)| n.as_str()).collect();
                    let mut d = Diag::error(
                        "F202",
                        expr.span,
                        format!("enum `{enum_name}` has no variant `{variant}`"),
                    )
                    .with_primary_label(format!("unknown variant `{variant}`"))
                    .with_secondary_label(einfo.decl_span, format!("enum `{enum_name}` defined here"))
                    .with_note(format!("available variants: {}", vnames.join(", ")));
                    let suggs = did_you_mean(variant, vnames);
                    if let Some(h) = format_did_you_mean(&suggs) {
                        d = d.with_help(h);
                    }
                    self.diags.push(d);
                    return Ty::Error;
                };
                if payloads.len() != expected_pays.len() {
                    self.diags.push(Diag::error(
                        "F201",
                        expr.span,
                        format!(
                            "`{enum_name}::{variant}` expects {} payload field(s), got {}",
                            expected_pays.len(),
                            payloads.len()
                        ),
                    ));
                    for p in payloads {
                        let _ = self.check_expr(p, env);
                    }
                } else {
                    for (pexpr, pty) in payloads.iter().zip(expected_pays.iter()) {
                        let got = self.check_expr_expected(pexpr, Some(pty), env);
                        self.consume_linear_rvalue_expr(pexpr, &got, env);
                        if !value_compat(pexpr, &got, pty) {
                            self.diags.push(
                                Diag::error(
                                    "F201",
                                    pexpr.span,
                                    format!("`{enum_name}::{variant}` expects `{pty}`, got `{got}`"),
                                )
                                .with_primary_label(format!("expected `{pty}`, found `{got}`")),
                            );
                        }
                    }
                }
                Ty::Enum(enum_name.clone())
            }
            ExprKind::Match { scrutinee, arms } => {
                self.check_match_expr(scrutinee, arms, expr.span, env)
            }
            ExprKind::ArrayLit(_) => self.check_expr_expected(expr, None, env),
            ExprKind::ArrayRepeat { val, len } => {
                let vt = self.check_expr(val, env);
                if vt.is_error() {
                    return Ty::Error;
                }
                let elem = if matches!(vt, Ty::RefinedUsize { .. }) {
                    Ty::Usize
                } else if matches!(vt, Ty::IntLit128(_)) {
                    Ty::U128
                } else {
                    vt
                };
                Ty::Array(Box::new(elem), *len)
            }
            ExprKind::Not(inner) => self.check_not(inner, env),
            ExprKind::Neg(inner) => self.check_neg(inner, expr.span, env),
            ExprKind::Cast { expr: inner, ty } => self.check_cast(inner, ty, expr.span, env),
            ExprKind::Binary { op, lhs, rhs } => self.check_binary(expr, op, lhs, rhs, env),
            ExprKind::Field { base, field } => self.check_field(base, field, expr.span, env),
            ExprKind::Index { base, index } => self.check_index(base, index, expr.span, env),
            ExprKind::SliceRange { base, lo, hi } => {
                self.check_slice_range(base, lo, hi, expr.span, env)
            }
            ExprKind::Forall { .. } | ExprKind::Exists { .. } => Ty::Bool,
            ExprKind::MethodCall { receiver, method, args, .. } => {
                self.check_method_call(receiver, method, args, expr.span, env)
            }
            ExprKind::Call { callee, type_args, args } => {
                self.check_call(callee, type_args, args, expr.span, env)
            }
        }
    }
}
