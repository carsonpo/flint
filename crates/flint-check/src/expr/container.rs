//! Owned heap container (`Buf<T>` and `Box<T>`) constructors, methods, and drop-effect checks.

use super::method::MethodCallCtx;
use crate::*;

impl<'a> Checker<'a> {
    pub(super) fn check_container_ctor(
        &mut self,
        callee: &str,
        type_args: &[TypeExpr],
        args: &[CallArg],
        span: Span,
        env: &mut Env,
    ) -> Option<Ty> {
        match callee {
            "Box::new" => {
                if !env.effects.contains("Alloc") {
                    self.emit_missing_effect(span, "`Box::new`", "Alloc");
                }
                if args.len() != 1 {
                    self.diags.push(Diag::error("F201", span, "`Box::new` expects 1 argument"));
                    return Some(Ty::Error);
                }
                let val_ty = if args[0].mode == ArgMode::Move {
                    if let ExprKind::Var(v) = &args[0].expr.kind {
                        env.vars.get(v).map(|vi| vi.ty.clone()).unwrap_or(Ty::Error)
                    } else {
                        self.check_expr(&args[0].expr, env)
                    }
                } else {
                    let t = self.check_expr(&args[0].expr, env);
                    self.consume_linear_rvalue_expr(&args[0].expr, &t, env);
                    t
                };
                let elem_ty = if let Some(te) = type_args.first() {
                    match resolve_ty(te, self.structs, self.enums, self.target) {
                        Some(t) => {
                            if !types_compat(&val_ty, &t) {
                                self.diags.push(Diag::error(
                                    "F201",
                                    args[0].expr.span,
                                    format!("`Box::<{t}>::new` expects `{t}`, got `{val_ty}`"),
                                ));
                            }
                            t
                        }
                        None => {
                            self.diags.push(unknown_type_diag(
                                te,
                                span,
                                &format!("unknown `Box` element type `{}`", format_type_expr(te)),
                                self.structs,
                                self.enums,
                            ));
                            return Some(Ty::Error);
                        }
                    }
                } else if val_ty == Ty::FloatLit {
                    Ty::F64
                } else if matches!(val_ty, Ty::RefinedUsize { .. }) {
                    Ty::U64
                } else {
                    val_ty
                };
                return Some(Ty::Box(Box::new(elem_ty)));
            }
            "Buf::new" | "Buf::with_cap" | "Buf::zeros" => {
                for a in args {
                    let _ = self.check_expr(&a.expr, env);
                }
                if !env.effects.contains("Alloc") {
                    self.emit_missing_effect(span, &format!("`{callee}`"), "Alloc");
                }
                let Some(te) = type_args.first() else {
                    self.diags.push(Diag::error(
                        "F201",
                        span,
                        format!("`{callee}` requires an element type (e.g. `Buf<u64>::new()`)"),
                    ));
                    return Some(Ty::Error);
                };
                let Some(elem_ty) = resolve_ty(te, self.structs, self.enums, self.target) else {
                    self.diags.push(unknown_type_diag(
                        te,
                        span,
                        &format!("unknown `Buf` element type `{}` in `{callee}`", format_type_expr(te)),
                        self.structs,
                        self.enums,
                    ));
                    return Some(Ty::Error);
                };
                if !ty_is_valid_buf_elem(&elem_ty, self.structs, self.enums) {
                    self.diags.push(Diag::error(
                        "F222",
                        span,
                        format!("`{callee}` element type `{elem_ty}` cannot be a borrowed slice/view"),
                    ));
                }
                if callee == "Buf::zeros" && self.is_linear_ty(&elem_ty) {
                    self.diags.push(Diag::error(
                        "F222",
                        span,
                        format!("cannot use `Buf<{elem_ty}>::zeros` with linear element type `{elem_ty}` (use `::new()` or `::with_cap(n)`)"),
                    ));
                }
                return Some(Ty::Buf(Box::new(elem_ty)));
            }
            "BufF32::new" | "BufF32::with_cap" | "BufF32::zeros" => {
                for a in args { let _ = self.check_expr(&a.expr, env); }
                if !env.effects.contains("Alloc") {
                    self.emit_missing_effect(span, &format!("`{callee}`"), "Alloc");
                }
                return Some(Ty::Buf(Box::new(Ty::F32)));
            }
            "BufF64::new" | "BufF64::with_cap" | "BufF64::zeros" => {
                for a in args { let _ = self.check_expr(&a.expr, env); }
                if !env.effects.contains("Alloc") {
                    self.emit_missing_effect(span, &format!("`{callee}`"), "Alloc");
                }
                return Some(Ty::Buf(Box::new(Ty::F64)));
            }
            "BufU8::new" | "BufU8::with_cap" | "BufU8::zeros" => {
                for a in args { let _ = self.check_expr(&a.expr, env); }
                if !env.effects.contains("Alloc") {
                    self.emit_missing_effect(span, &format!("`{callee}`"), "Alloc");
                }
                return Some(Ty::Buf(Box::new(Ty::U8)));
            }
            "BufU32::new" | "BufU32::with_cap" | "BufU32::zeros" => {
                for a in args { let _ = self.check_expr(&a.expr, env); }
                if !env.effects.contains("Alloc") {
                    self.emit_missing_effect(span, &format!("`{callee}`"), "Alloc");
                }
                return Some(Ty::Buf(Box::new(Ty::U32)));
            }
            "BufU64::new" | "BufU64::with_cap" | "BufU64::zeros" => {
                for a in args { let _ = self.check_expr(&a.expr, env); }
                if !env.effects.contains("Alloc") {
                    self.emit_missing_effect(span, &format!("`{callee}`"), "Alloc");
                }
                return Some(Ty::Buf(Box::new(Ty::U64)));
            }
            _ => {}
        }

        if let Some((elem_name, _method)) = parse_buf_ctor_name(callee) {
            for a in args {
                let _ = self.check_expr(&a.expr, env);
            }
            if !env.effects.contains("Alloc") {
                self.emit_missing_effect(span, &format!("`{callee}`"), "Alloc");
            }
            let elem_ty = match resolve_ty(&TypeExpr::Named(elem_name.to_string()), self.structs, self.enums, self.target) {
                Some(t) => t,
                None => {
                    self.diags.push(unknown_type_diag(
                        &TypeExpr::Named(elem_name.to_string()),
                        span,
                        &format!("unknown `Buf` element type `{elem_name}` in `{callee}`"),
                        self.structs,
                        self.enums,
                    ));
                    return Some(Ty::Error);
                }
            };
            if !ty_is_valid_buf_elem(&elem_ty, self.structs, self.enums) {
                self.diags.push(Diag::error(
                    "F222",
                    span,
                    format!(
                        "`{callee}` element type `{elem_name}` cannot be a borrowed slice/view"
                    ),
                ));
            }
            if _method == "zeros" && self.is_linear_ty(&elem_ty) {
                self.diags.push(Diag::error(
                    "F222",
                    span,
                    format!("cannot use `{callee}` with linear element type `{elem_ty}`"),
                ));
            }
            return Some(Ty::Buf(Box::new(elem_ty)));
        }

        None
    }

    pub(super) fn check_buf_method(
        &mut self,
        elem: &Ty,
        call: &MethodCallCtx<'_>,
        env: &mut Env,
    ) -> Option<Ty> {
        let MethodCallCtx { receiver, method, args, arg_tys, span } = *call;
        let any_arg_err = arg_tys.iter().any(Ty::is_error);
        let ty = match method {
            "load_u64_le" if *elem == Ty::U8 => {
                if args.len() != 1 {
                    self.diags.push(Diag::error("F201", span, "`load_u64_le` expects 1 index argument"));
                } else if !any_arg_err {
                    self.check_slice_index_bounds(receiver, &args[0].expr, 8, span, env);
                }
                Ty::U64
            }
            "load_u32_le" if *elem == Ty::U8 => {
                if args.len() != 1 {
                    self.diags.push(Diag::error("F201", span, "`load_u32_le` expects 1 index argument"));
                } else if !any_arg_err {
                    self.check_slice_index_bounds(receiver, &args[0].expr, 4, span, env);
                }
                Ty::U32
            }
            "store_u64_le" if *elem == Ty::U8 => {
                self.check_buf_mut_and_alloc(receiver, "store_u64_le", false, span, env);
                if args.len() != 2 {
                    self.diags.push(Diag::error("F201", span, "`store_u64_le` expects 2 arguments (index, val)"));
                } else if !any_arg_err {
                    self.check_slice_index_bounds(receiver, &args[0].expr, 8, span, env);
                }
                Ty::Void
            }
            "store_u32_le" if *elem == Ty::U8 => {
                self.check_buf_mut_and_alloc(receiver, "store_u32_le", false, span, env);
                if args.len() != 2 {
                    self.diags.push(Diag::error("F201", span, "`store_u32_le` expects 2 arguments (index, val)"));
                } else if !any_arg_err {
                    self.check_slice_index_bounds(receiver, &args[0].expr, 4, span, env);
                }
                Ty::Void
            }
            "push" => {
                self.check_buf_mut_and_alloc(receiver, "push", true, span, env);
                Self::invalidate_views_of_receiver(receiver, env);
                if args.len() != 1 {
                    self.diags.push(Diag::error("F201", span, "`Buf.push` expects 1 argument"));
                } else {
                    if self.is_linear_ty(elem) {
                        if let ExprKind::Var(vn) = &args[0].expr.kind {
                            if args[0].mode != ArgMode::Move {
                                self.diags.push(
                                    Diag::error(
                                        "F220",
                                        args[0].span,
                                        format!("pushing linear variable `{vn}` into `Buf<{elem}>` requires `move {vn}`"),
                                    )
                                    .with_fix(
                                        format!("add `move ` before `{vn}`"),
                                        Span::new(args[0].span.start, args[0].span.start),
                                        "move ",
                                    ),
                                );
                            }
                            if let Some(vi) = env.vars.get_mut(vn) {
                                if !vi.owned {
                                    self.diags.push(Diag::error(
                                        "F220",
                                        args[0].span,
                                        format!("cannot move borrowed linear value `{vn}` into buffer"),
                                    ));
                                } else {
                                    vi.moved = true;
                                    vi.move_span = Some(args[0].span);
                                }
                            }
                        } else {
                            self.consume_linear_rvalue_expr(&args[0].expr, &arg_tys[0], env);
                        }
                    }
                    if !value_compat(&args[0].expr, &arg_tys[0], elem) {
                        self.diags.push(
                            Diag::error(
                                "F201",
                                args[0].expr.span,
                                format!("`Buf.push` expects `{elem}`, got `{}`", arg_tys[0]),
                            )
                            .with_primary_label(format!("expected `{elem}`, found `{}`", arg_tys[0])),
                        );
                    }
                }
                if let Some(p) = expr_buf_path(receiver) {
                    invalidate_buf_len_changed(&p, env);
                    env.nonempty_bufs.insert(p);
                }
                if self.is_view_ty(elem) && !args.is_empty() {
                    let mut pushed_owners = BTreeSet::new();
                    self.collect_typed_arg_view_owners(&args[0].expr, &arg_tys[0], env, &mut pushed_owners);
                    let buf_ty = Ty::Buf(Box::new(elem.clone()));
                    self.record_view_owners_on_target(receiver, &buf_ty, &pushed_owners, env);
                }
                Ty::Void
            }
            "pop" => {
                self.check_buf_mut_and_alloc(receiver, "pop", false, span, env);
                Self::invalidate_views_of_receiver(receiver, env);
                if let Some(p) = expr_buf_path(receiver) {
                    invalidate_buf_bounds(&p, env);
                }
                if self.is_linear_ty(elem) {
                    self.find_option_ty(elem).unwrap_or_else(|| elem.clone())
                } else {
                    elem.clone()
                }
            }
            "pop_opt" | "pop_move" => {
                self.check_buf_mut_and_alloc(receiver, method, false, span, env);
                Self::invalidate_views_of_receiver(receiver, env);
                if let Some(p) = expr_buf_path(receiver) {
                    invalidate_buf_bounds(&p, env);
                }
                self.find_option_ty(elem).unwrap_or(Ty::Error)
            }
            "clear" => {
                self.check_buf_mut_and_alloc(receiver, "clear", false, span, env);
                Self::invalidate_views_of_receiver(receiver, env);
                if self.is_linear_ty(elem) {
                    self.check_drop_effects_for_ty(elem, span, env);
                }
                if let Some(p) = expr_buf_path(receiver) {
                    invalidate_buf_bounds(&p, env);
                }
                Ty::Void
            }
            "fill" => {
                self.check_buf_mut_and_alloc(receiver, "fill", false, span, env);
                if self.is_linear_ty(elem) {
                    self.diags.push(Diag::error(
                        "F222",
                        span,
                        format!("cannot call `fill` on `Buf<{elem}>` with linear element type"),
                    ));
                }
                if self.is_view_ty(elem) && !args.is_empty() {
                    let mut fill_owners = BTreeSet::new();
                    self.collect_typed_arg_view_owners(&args[0].expr, &arg_tys[0], env, &mut fill_owners);
                    let buf_ty = Ty::Buf(Box::new(elem.clone()));
                    self.record_view_owners_on_target(receiver, &buf_ty, &fill_owners, env);
                }
                Ty::Void
            }
            "resize" => {
                self.check_buf_mut_and_alloc(receiver, "resize", true, span, env);
                Self::invalidate_views_of_receiver(receiver, env);
                if self.is_linear_ty(elem) {
                    self.diags.push(Diag::error(
                        "F222",
                        span,
                        format!("cannot call `resize` on `Buf<{elem}>` with linear element type"),
                    ));
                }
                if let Some(p) = expr_buf_path(receiver) {
                    invalidate_buf_bounds(&p, env);
                }
                Ty::Void
            }
            "extend_slice" => {
                self.check_buf_mut_and_alloc(receiver, "extend_slice", true, span, env);
                Self::invalidate_views_of_receiver(receiver, env);
                if let Some(p) = expr_buf_path(receiver) {
                    invalidate_buf_len_changed(&p, env);
                }
                if self.is_view_ty(elem) && !args.is_empty() {
                    let mut ext_owners = BTreeSet::new();
                    self.collect_typed_arg_view_owners(&args[0].expr, &arg_tys[0], env, &mut ext_owners);
                    let buf_ty = Ty::Buf(Box::new(elem.clone()));
                    self.record_view_owners_on_target(receiver, &buf_ty, &ext_owners, env);
                }
                Ty::Void
            }
            "as_slice" | "slice" => {
                if *elem == Ty::U8 {
                    Ty::SliceU8
                } else {
                    Ty::Slice(Box::new(elem.clone()))
                }
            }
            "free" => {
                if !env.effects.contains("Alloc") {
                    self.emit_missing_effect(span, "`Buf.free()`", "Alloc");
                }
                if self.is_linear_ty(elem) {
                    self.check_drop_effects_for_ty(elem, span, env);
                }
                Self::invalidate_views_of_receiver(receiver, env);
                if let ExprKind::Var(vname) = &receiver.kind {
                    if let Some(vi) = env.vars.get_mut(vname) {
                        vi.moved = true;
                        vi.move_span = Some(span);
                    }
                }
                if let Some(p) = expr_buf_path(receiver) {
                    invalidate_buf_bounds(&p, env);
                }
                Ty::Void
            }
            _ => return None,
        };
        Some(ty)
    }

    pub(super) fn check_box_method(
        &mut self,
        inner: &Ty,
        call: &MethodCallCtx<'_>,
        env: &mut Env,
    ) -> Option<Ty> {
        let MethodCallCtx { receiver, method, args, arg_tys, span } = *call;
        let ty = match method {
            "get" | "as_ref" => {
                if !args.is_empty() {
                    self.diags.push(Diag::error("F201", span, format!("`Box.{method}()` takes no arguments")));
                }
                if self.is_linear_ty(inner) {
                    self.diags.push(
                        Diag::error(
                            "F220",
                            span,
                            format!("cannot copy linear value `{inner}` out of `Box<{inner}>` via `.{method}()`"),
                        )
                        .with_help("use `.unbox()` to consume the `Box` and take ownership of its inner value"),
                    );
                }
                inner.clone()
            }
            "set" => {
                if let Some(root) = expr_root_var(receiver) {
                    if let Some(vi) = env.vars.get(&root) {
                        if !vi.is_mut {
                            self.diags.push(Diag::error(
                                "F220",
                                span,
                                format!("cannot call `Box.set()` on immutable `{root}`"),
                            ));
                        }
                    }
                }
                if self.is_linear_ty(inner) {
                    self.check_drop_effects_for_ty(inner, span, env);
                }
                if args.len() != 1 {
                    self.diags.push(Diag::error("F201", span, "`Box.set` expects 1 argument"));
                } else {
                    self.consume_linear_rvalue_expr(&args[0].expr, &arg_tys[0], env);
                    if !value_compat(&args[0].expr, &arg_tys[0], inner) {
                        self.diags.push(Diag::error(
                            "F201",
                            args[0].expr.span,
                            format!("`Box.set` expects `{inner}`, got `{}`", arg_tys[0]),
                        ));
                    }
                    if self.is_view_ty(inner) {
                        let mut set_owners = BTreeSet::new();
                        self.collect_typed_arg_view_owners(&args[0].expr, &arg_tys[0], env, &mut set_owners);
                        let box_ty = Ty::Box(Box::new(inner.clone()));
                        self.record_view_owners_on_target(receiver, &box_ty, &set_owners, env);
                    }
                }
                Ty::Void
            }
            "unbox" => {
                if !env.effects.contains("Alloc") {
                    self.emit_missing_effect(span, "`Box.unbox()`", "Alloc");
                }
                if let ExprKind::Var(vname) = &receiver.kind {
                    if let Some(vi) = env.vars.get_mut(vname) {
                        if !vi.owned {
                            self.diags.push(Diag::error(
                                "F220",
                                receiver.span,
                                format!("cannot call `unbox()` on borrowed `Box` `{vname}`"),
                            ));
                        } else {
                            vi.moved = true;
                            vi.move_span = Some(span);
                        }
                    }
                }
                inner.clone()
            }
            "free" => {
                if !env.effects.contains("Alloc") {
                    self.emit_missing_effect(span, "`Box.free()`", "Alloc");
                }
                if self.is_linear_ty(inner) {
                    self.check_drop_effects_for_ty(inner, span, env);
                }
                if let ExprKind::Var(vname) = &receiver.kind {
                    if let Some(vi) = env.vars.get_mut(vname) {
                        if !vi.owned {
                            self.diags.push(Diag::error(
                                "F220",
                                receiver.span,
                                format!("cannot call `free()` on borrowed `Box` `{vname}`"),
                            ));
                        } else {
                            vi.moved = true;
                            vi.move_span = Some(span);
                        }
                    }
                }
                Ty::Void
            }
            _ => return None,
        };
        Some(ty)
    }

    /// `b.swap(i, j)` on a buffer or an array. Both elements stay in the container, so that this is
    /// also safe for elements that cannot be copied.
    pub(super) fn check_swap_method(&mut self, rty: &Ty, ctx: &MethodCallCtx, env: &Env) {
        let &MethodCallCtx { receiver, args, arg_tys, span, .. } = ctx;
        if args.len() != 2 {
            self.diags.push(Diag::error("F201", span, "`swap` expects 2 indexes"));
            return;
        }
        for (arg, ty) in args.iter().zip(arg_tys) {
            if !ty.is_error() && !ty.is_int() {
                let msg = format!("an index must be an integer, got `{ty}`");
                self.diags.push(Diag::error("F201", arg.expr.span, msg));
                return;
            }
        }
        let Some(root) = expr_root_var(receiver).filter(|_| is_place(receiver)) else {
            let msg = "`swap` needs a variable, a field or an element";
            self.diags.push(Diag::error("F220", receiver.span, msg));
            return;
        };
        if env.in_spawn && env.spawn_outer_vars.contains(&root) {
            let msg = format!("cannot call `swap` on outer variable `{root}` inside `spawn`");
            self.diags.push(Diag::error("F221", span, msg));
        }
        match env.vars.get(&root) {
            Some(var) if var.is_mut => {}
            Some(var) => {
                let msg = format!("cannot call `swap` on immutable `{root}`");
                self.diags.push(
                    Diag::error("F220", span, msg)
                        .with_secondary_label(var.decl_span, format!("`{root}` declared immutable here"))
                        .with_help(format!("declare `{root}` as `let mut` or `inout`")),
                );
            }
            None => {
                let msg = format!("cannot call `swap` on constant `{root}`");
                self.diags.push(Diag::error("F220", span, msg));
            }
        }
        for (arg, ty) in args.iter().zip(arg_tys) {
            if ty.is_error() {
                continue;
            }
            match rty {
                Ty::Array(_, len) => {
                    let label = format_expr_brief(receiver);
                    self.check_array_len_bounds(&label, *len, &arg.expr, arg.expr.span, env);
                }
                _ => self.check_slice_index_bounds(receiver, &arg.expr, 1, arg.expr.span, env),
            }
        }
    }

    pub(crate) fn check_buf_mut_and_alloc(
        &mut self,
        receiver: &Expr,
        method: &str,
        needs_alloc: bool,
        span: Span,
        env: &Env,
    ) {
        if needs_alloc && !env.effects.contains("Alloc") {
            self.emit_missing_effect(span, &format!("`Buf.{method}()`"), "Alloc");
        }
        if let Some(root) = expr_root_var(receiver) {
            if let Some(vi) = env.vars.get(&root) {
                if !vi.is_mut {
                    self.diags.push(
                        Diag::error(
                            "F220",
                            span,
                            format!("cannot call mutating `Buf.{method}()` on immutable `{root}`"),
                        )
                        .with_secondary_label(vi.decl_span, format!("`{root}` declared immutable here"))
                        .with_help(format!("declare `{root}` as `let mut` or `inout`")),
                    );
                }
            }
        }
    }

    pub(crate) fn consume_linear_rvalue_expr(&mut self, expr: &Expr, ty: &Ty, env: &mut Env) {
        if !self.is_linear_ty(ty) {
            return;
        }
        match &expr.kind {
            ExprKind::Var(src_v) => {
                if let Some(sv) = env.vars.get_mut(src_v) {
                    if !sv.owned {
                        self.diags.push(Diag::error(
                            "F220",
                            expr.span,
                            format!("cannot move or copy borrowed linear value `{src_v}`"),
                        ));
                    } else if sv.is_linear {
                        sv.moved = true;
                        sv.move_span = Some(expr.span);
                    }
                }
            }
            ExprKind::Field { .. } => {
                self.diags.push(Diag::error(
                    "F220",
                    expr.span,
                    "cannot move or copy linear field out of struct",
                ));
            }
            ExprKind::Index { .. } => {
                self.diags.push(Diag::error(
                    "F220",
                    expr.span,
                    "cannot copy linear element out of buffer/slice",
                ));
            }
            _ => {}
        }
    }

    pub(crate) fn find_option_ty(&self, elem: &Ty) -> Option<Ty> {
        for (mangled, (orig, args)) in self.enum_origins {
            if orig == "Option" && args.len() == 1 && types_compat(elem, &args[0]) {
                return Some(Ty::Enum(mangled.clone()));
            }
        }
        None
    }

    pub(crate) fn check_drop_effects_for_ty(&mut self, ty: &Ty, span: Span, env: &Env) {
        let mut vis = BTreeSet::new();
        self.check_drop_effects_rec(ty, span, env, &mut vis);
    }

    fn check_drop_effects_rec(
        &mut self,
        ty: &Ty,
        span: Span,
        env: &Env,
        vis: &mut BTreeSet<String>,
    ) {
        match ty {
            Ty::Buf(inner) | Ty::Box(inner) => {
                if !env.effects.contains("Alloc") {
                    self.emit_missing_effect(span, "dropping linear resource", "Alloc");
                }
                self.check_drop_effects_rec(inner, span, env, vis);
            }
            Ty::Struct(sn) => {
                if !vis.insert(format!("S:{sn}")) {
                    return;
                }
                let drop_fn = flint_core::mangle_method_name(sn, "drop");
                if let Some(sig) = self.fns.get(&drop_fn).cloned() {
                    for eff in &sig.effects {
                        if !env.effects.contains(eff) {
                            self.emit_missing_effect(span, &format!("`{sn}.drop()`"), eff);
                        }
                    }
                    return;
                }
                if let Some(sinfo) = self.structs.get(sn).cloned() {
                    for (_, fty, _) in &sinfo.fields {
                        if self.is_linear_ty(fty) {
                            self.check_drop_effects_rec(fty, span, env, vis);
                        }
                    }
                }
            }
            Ty::Enum(en) => {
                if !vis.insert(format!("E:{en}")) {
                    return;
                }
                if let Some(einfo) = self.enums.get(en).cloned() {
                    for (_, ptys, _) in &einfo.variants {
                        for pty in ptys {
                            if self.is_linear_ty(pty) {
                                self.check_drop_effects_rec(pty, span, env, vis);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

/// A variable, or a field or an element of one. A call makes a new value, so a change to it is lost.
fn is_place(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Var(_) => true,
        ExprKind::Field { base, .. } | ExprKind::Index { base, .. } => is_place(base),
        ExprKind::Deref(inner) => is_place(inner),
        _ => false,
    }
}
