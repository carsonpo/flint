//! Method call checking for primitives, atomics, strings/slices, user types, and diagnostics.

use crate::*;

pub(super) struct MethodCallCtx<'e> {
    pub(super) receiver: &'e Expr,
    pub(super) method: &'e str,
    pub(super) args: &'e [CallArg],
    pub(super) arg_tys: &'e [Ty],
    pub(super) span: Span,
}

fn methods_for_ty(ty: &Ty) -> &'static [&'static str] {
    match ty {
        Ty::Buf(elem) if **elem == Ty::U8 => &[
            "push",
            "pop",
            "clear",
            "fill",
            "swap",
            "resize",
            "extend_slice",
            "as_slice",
            "slice",
            "free",
            "load_u64_le",
            "load_u32_le",
            "store_u64_le",
            "store_u32_le",
        ],
        Ty::Buf(_) => &[
            "push",
            "pop",
            "pop_opt",
            "pop_move",
            "clear",
            "fill",
            "swap",
            "resize",
            "extend_slice",
            "as_slice",
            "slice",
            "free",
        ],
        Ty::Array(_, _) => &["swap"],
        Ty::Box(_) => &["get", "as_ref", "set", "unbox", "free"],
        Ty::SliceU8 => &["load_u64_le", "load_u32_le"],
        Ty::Str => &["as_bytes", "load_u64_le", "load_u32_le"],
        Ty::U8x16 => &[
            "eq", "add", "sub", "avg", "or", "and", "xor", "swizzle", "alignr", "count_eq",
            "eq_mask", "movemask", "any_nonzero", "store",
        ],
        Ty::U8x32 | Ty::U8x64 => &[
            "add", "sub", "avg", "or", "and", "xor", "count_eq", "eq_mask", "movemask",
            "any_nonzero", "store",
        ],
        Ty::U8x16Mask => &["count", "popcount"],
        Ty::I16x8 => &["add", "sub", "mul", "shr_s", "pack_u8_sat", "store"],
        Ty::F32 | Ty::F64 => &["floor", "ceil", "round", "trunc", "abs", "sqrt"],
        Ty::AtomicU32 | Ty::AtomicU64 => &[
            "load", "load_acquire", "store", "store_release", "fetch_add", "fetch_sub",
            "compare_exchange", "swap", "free",
        ],
        Ty::AtomicBool => &[
            "load", "load_acquire", "store", "store_release", "compare_exchange", "swap", "free",
        ],
        Ty::F32x4 | Ty::F32x8 | Ty::F32x16 | Ty::F64x2 | Ty::F64x4 | Ty::F64x8 => {
            &["add", "sub", "mul", "div", "min", "max", "fma", "hsum", "store"]
        }
        _ => &[],
    }
}

impl<'a> Checker<'a> {
    pub(super) fn check_method_call(
        &mut self,
        receiver: &Expr,
        method: &str,
        args: &[CallArg],
        span: Span,
        env: &mut Env,
    ) -> Ty {
        if let ExprKind::Var(ns) = &receiver.kind {
            if matches!(
                ns.as_str(),
                "Fs" | "Args" | "Clock" | "Net" | "Cuda" | "Ffi" | "Os" | "Target" | "Cpu"
            ) {
                return self.check_effect_builtin(ns, method, args, span, env);
            }
        }
        let rty = self.check_expr(receiver, env);
        let arg_tys: Vec<Ty> = args.iter().map(|a| self.check_expr(&a.expr, env)).collect();
        if rty.is_error() {
            return Ty::Error;
        }
        let ctx = MethodCallCtx { receiver, method, args, arg_tys: &arg_tys, span };
        if let Some(ty) = self.check_simd_method(&rty, &ctx, env) {
            return ty;
        }
        if method == "swap" && matches!(rty, Ty::Buf(_) | Ty::Array(_, _)) {
            self.check_swap_method(&rty, &ctx, env);
            return Ty::Void;
        }
        if let Ty::Buf(elem) = &rty {
            if let Some(ty) = self.check_buf_method(elem, &ctx, env) {
                return ty;
            }
        }
        if let Ty::Box(inner) = &rty {
            if let Some(ty) = self.check_box_method(inner, &ctx, env) {
                return ty;
            }
        }
        let any_arg_err = arg_tys.iter().any(Ty::is_error);
        match (&rty, method) {
            (Ty::F32 | Ty::F64 | Ty::FloatLit, "floor" | "ceil" | "round" | "trunc" | "abs" | "sqrt") => {
                if !args.is_empty() {
                    self.diags.push(Diag::error(
                        "F201",
                        span,
                        format!("`{rty}.{method}` takes 0 arguments"),
                    ));
                }
                if rty == Ty::F32 { Ty::F32 } else { Ty::F64 }
            }
            (Ty::AtomicU32 | Ty::AtomicU64 | Ty::AtomicBool, "load" | "load_acquire") => {
                if !args.is_empty() {
                    self.diags.push(Diag::error(
                        "F201",
                        span,
                        format!("`{rty}.{method}` takes 0 arguments"),
                    ));
                }
                match rty {
                    Ty::AtomicU32 => Ty::U32,
                    Ty::AtomicU64 => Ty::U64,
                    _ => Ty::Bool,
                }
            }
            (Ty::AtomicU32 | Ty::AtomicU64 | Ty::AtomicBool, "store" | "store_release") => {
                let expected = match rty {
                    Ty::AtomicU32 => Ty::U32,
                    Ty::AtomicU64 => Ty::U64,
                    _ => Ty::Bool,
                };
                if args.len() != 1 {
                    self.diags.push(Diag::error(
                        "F201",
                        span,
                        format!("`{rty}.{method}` expects 1 argument"),
                    ));
                } else if !any_arg_err && !types_compat(&arg_tys[0], &expected) {
                    self.diags.push(Diag::error(
                        "F201",
                        args[0].expr.span,
                        format!("`{rty}.{method}` expects `{expected}`, got `{}`", arg_tys[0]),
                    ));
                }
                Ty::Void
            }
            (Ty::AtomicU32 | Ty::AtomicU64, "fetch_add" | "fetch_sub") => {
                let expected = if rty == Ty::AtomicU32 { Ty::U32 } else { Ty::U64 };
                if args.len() != 1 {
                    self.diags.push(Diag::error(
                        "F201",
                        span,
                        format!("`{rty}.{method}` expects 1 argument"),
                    ));
                } else if !any_arg_err && !types_compat(&arg_tys[0], &expected) {
                    self.diags.push(Diag::error(
                        "F201",
                        args[0].expr.span,
                        format!("`{rty}.{method}` expects `{expected}`, got `{}`", arg_tys[0]),
                    ));
                }
                expected
            }
            (Ty::AtomicU32 | Ty::AtomicU64 | Ty::AtomicBool, "swap") => {
                let expected = match rty {
                    Ty::AtomicU32 => Ty::U32,
                    Ty::AtomicU64 => Ty::U64,
                    _ => Ty::Bool,
                };
                if args.len() != 1 {
                    self.diags.push(Diag::error(
                        "F201",
                        span,
                        format!("`{rty}.swap` expects 1 argument"),
                    ));
                } else if !any_arg_err && !types_compat(&arg_tys[0], &expected) {
                    self.diags.push(Diag::error(
                        "F201",
                        args[0].expr.span,
                        format!("`{rty}.swap` expects `{expected}`, got `{}`", arg_tys[0]),
                    ));
                }
                expected
            }
            (Ty::AtomicU32 | Ty::AtomicU64 | Ty::AtomicBool, "compare_exchange") => {
                let expected = match rty {
                    Ty::AtomicU32 => Ty::U32,
                    Ty::AtomicU64 => Ty::U64,
                    _ => Ty::Bool,
                };
                if args.len() != 2 {
                    self.diags.push(Diag::error(
                        "F201",
                        span,
                        format!("`{rty}.compare_exchange` expects 2 arguments (expected, desired)"),
                    ));
                } else if !any_arg_err {
                    if !types_compat(&arg_tys[0], &expected) {
                        self.diags.push(Diag::error(
                            "F201",
                            args[0].expr.span,
                            format!("`{rty}.compare_exchange` expected value must be `{expected}`, got `{}`", arg_tys[0]),
                        ));
                    }
                    if !types_compat(&arg_tys[1], &expected) {
                        self.diags.push(Diag::error(
                            "F201",
                            args[1].expr.span,
                            format!("`{rty}.compare_exchange` desired value must be `{expected}`, got `{}`", arg_tys[1]),
                        ));
                    }
                }
                Ty::Bool
            }
            (Ty::AtomicU32 | Ty::AtomicU64 | Ty::AtomicBool, "free") => {
                if !env.effects.contains("Alloc") {
                    self.emit_missing_effect(span, &format!("`{rty}.free()`"), "Alloc");
                }
                if let ExprKind::Var(vname) = &receiver.kind {
                    if let Some(vi) = env.vars.get_mut(vname) {
                        if !vi.owned {
                            self.diags.push(Diag::error(
                                "F220",
                                receiver.span,
                                format!("cannot call `.free()` on borrowed `{vname}`"),
                            ));
                        } else {
                            vi.moved = true;
                            vi.move_span = Some(span);
                        }
                    }
                }
                Ty::Void
            }
            (rty, "trailing_zeros") if rty.is_int() => {
                if !args.is_empty() {
                    self.diags.push(Diag::error(
                        "F201",
                        span,
                        "`trailing_zeros` takes 0 arguments",
                    ));
                }
                Ty::Usize
            }
            (rty, "wrapping_add" | "wrapping_sub" | "wrapping_mul" | "saturating_add" | "saturating_sub")
                if rty.is_int() =>
            {
                if args.len() != 1 {
                    self.diags.push(Diag::error(
                        "F201",
                        span,
                        format!("`{method}` expects 1 argument"),
                    ));
                } else if !arg_tys[0].is_int() {
                    self.diags.push(Diag::error(
                        "F201",
                        args[0].expr.span,
                        format!("`{method}` requires integer argument, got `{:?}`", arg_tys[0]),
                    ));
                }
                if matches!(rty, Ty::RefinedUsize { .. } | Ty::IntLit128(_)) {
                    if !arg_tys.is_empty()
                        && !matches!(arg_tys[0], Ty::RefinedUsize { .. } | Ty::IntLit128(_))
                        && arg_tys[0].is_int()
                    {
                        arg_tys[0].clone()
                    } else if matches!(rty, Ty::IntLit128(_)) {
                        Ty::U128
                    } else {
                        Ty::U64
                    }
                } else {
                    rty.clone()
                }
            }
            (Ty::Str | Ty::SliceU8, "as_bytes") => Ty::SliceU8,
            (Ty::SliceU8 | Ty::Str, "load_u64_le") => {
                if args.len() != 1 {
                    self.diags.push(Diag::error("F201", span, "`load_u64_le` expects 1 index argument"));
                } else if !any_arg_err {
                    self.check_slice_index_bounds(receiver, &args[0].expr, 8, span, env);
                }
                Ty::U64
            }
            (Ty::SliceU8 | Ty::Str, "load_u32_le") => {
                if args.len() != 1 {
                    self.diags.push(Diag::error("F201", span, "`load_u32_le` expects 1 index argument"));
                } else if !any_arg_err {
                    self.check_slice_index_bounds(receiver, &args[0].expr, 4, span, env);
                }
                Ty::U32
            }
            (Ty::Struct(tname) | Ty::Enum(tname), m)
                if self.fns.contains_key(&flint_core::mangle_method_name(tname, m)) =>
            {
                let mangled = flint_core::mangle_method_name(tname, m);
                let sig = self.fns[&mangled].clone();
                for eff in &sig.effects {
                    if !env.effects.contains(eff) {
                        self.diags.push(
                            Diag::error(
                                "F210",
                                span,
                                format!(
                                    "method `{tname}.{m}` requires effect `{eff}`, which caller does not declare"
                                ),
                            )
                            .with_note(format!(
                                "add `with {{ {eff} }}` to caller or wrap in `provide {{ {eff} = ... }}`"
                            )),
                        );
                    }
                }
                if sig.params.is_empty() {
                    self.diags.push(Diag::error(
                        "F201",
                        span,
                        format!("associated function `{tname}::{m}` does not take `self`"),
                    ));
                    return sig.ret;
                }
                let (self_mode, _, _) = &sig.params[0];
                let mut recv_alias_owners = BTreeSet::new();
                self.collect_expr_alias_owners(receiver, env, &mut recv_alias_owners);
                let recv_path_opt = Self::expr_alias_path(receiver);
                if let Some(root) = expr_root_var(receiver) {
                    let recv_path = recv_path_opt.as_deref().unwrap_or(root.as_str());
                    match self_mode {
                        ParamMode::Inout => {
                            if let Some(vi) = env.vars.get(&root) {
                                if !vi.is_mut {
                                    self.diags.push(Diag::error(
                                        "F220",
                                        receiver.span,
                                        format!(
                                            "cannot call `inout self` method `{tname}.{m}` on immutable `{root}`"
                                        ),
                                    ));
                                }
                            }
                            for a in args {
                                let mut arg_owners = BTreeSet::new();
                                self.collect_expr_alias_owners(&a.expr, env, &mut arg_owners);
                                let path_clash = Self::expr_alias_path(&a.expr)
                                    .is_some_and(|ap| Self::paths_overlap(&ap, recv_path));
                                let view_clash = arg_owners
                                    .iter()
                                    .any(|ao| Self::paths_overlap(ao, recv_path));
                                if path_clash || view_clash {
                                    self.diags.push(Diag::error(
                                        "F220",
                                        a.span,
                                        format!(
                                            "aliasing violation: `{recv_path}` (or a live view of `{recv_path}`) passed to `{tname}.{m}` while mutably borrowed as `inout self`"
                                        ),
                                    ));
                                }
                            }
                        }
                        ParamMode::Move => {
                            if matches!(&receiver.kind, ExprKind::Index { .. }) {
                                self.diags.push(Diag::error(
                                    "F220",
                                    receiver.span,
                                    format!(
                                        "cannot call `move self` method `{tname}.{m}` on indexed element of `{root}`"
                                    ),
                                ));
                            } else if let Some(vi) = env.vars.get_mut(&root) {
                                if !vi.owned {
                                    self.diags.push(Diag::error(
                                        "F220",
                                        receiver.span,
                                        format!(
                                            "cannot call `move self` method `{tname}.{m}` on non-owned `{root}`"
                                        ),
                                    ));
                                } else if matches!(&receiver.kind, ExprKind::Var(_)) {
                                    vi.moved = true;
                                }
                            }
                            for a in args {
                                let mut arg_owners = BTreeSet::new();
                                self.collect_expr_alias_owners(&a.expr, env, &mut arg_owners);
                                let path_clash = Self::expr_alias_path(&a.expr)
                                    .is_some_and(|ap| Self::paths_overlap(&ap, recv_path));
                                let view_clash = arg_owners
                                    .iter()
                                    .any(|ao| Self::paths_overlap(ao, recv_path));
                                if path_clash || view_clash {
                                    self.diags.push(Diag::error(
                                        "F220",
                                        a.span,
                                        format!(
                                            "aliasing violation: `{recv_path}` (or a live view of `{recv_path}`) passed to `{tname}.{m}` while moved as `move self`"
                                        ),
                                    ));
                                }
                            }
                        }
                        ParamMode::Borrow => {
                            for a in args {
                                if a.mode == ArgMode::Inout {
                                    if let Some(apath) = Self::expr_alias_path(&a.expr) {
                                        let direct_clash = Self::paths_overlap(&apath, recv_path);
                                        let view_clash = recv_alias_owners
                                            .iter()
                                            .any(|ro| Self::paths_overlap(ro, &apath));
                                        if direct_clash || view_clash {
                                            self.diags.push(Diag::error(
                                                "F220",
                                                a.span,
                                                format!(
                                                    "aliasing violation: `{apath}` passed as `inout` to `{tname}.{m}` while already borrowed via `self`"
                                                ),
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else if *self_mode == ParamMode::Borrow && !recv_alias_owners.is_empty() {
                    for a in args {
                        if a.mode == ArgMode::Inout {
                            if let Some(apath) = Self::expr_alias_path(&a.expr) {
                                if recv_alias_owners.iter().any(|ro| Self::paths_overlap(ro, &apath)) {
                                    self.diags.push(Diag::error(
                                        "F220",
                                        a.span,
                                        format!(
                                            "aliasing violation: `{apath}` passed as `inout` to `{tname}.{m}` while already borrowed via `self`"
                                        ),
                                    ));
                                }
                            }
                        }
                    }
                }
                // Check pairwise MVS aliasing across method arguments (path-disjoint struct fields allowed, live views checked).
                let mut m_seen_borrow: Vec<String> = Vec::new();
                let mut m_seen_inout: Vec<String> = Vec::new();
                for a in args {
                    let mut a_owners = BTreeSet::new();
                    self.collect_expr_alias_owners(&a.expr, env, &mut a_owners);
                    let apath_opt = Self::expr_alias_path(&a.expr);
                    let aroot_opt = expr_root_var(&a.expr);
                    match a.mode {
                        ArgMode::Inout => {
                            if let Some(apath) = apath_opt {
                                let clash = m_seen_inout.iter().any(|p| Self::paths_overlap(p, &apath))
                                    || m_seen_borrow.iter().any(|p| Self::paths_overlap(p, &apath));
                                if clash {
                                    self.diags.push(
                                        Diag::error(
                                            "F220",
                                            a.span,
                                            format!("aliasing violation: `{apath}` passed as `inout` while already borrowed"),
                                        )
                                        .with_primary_label(format!("overlapping `inout` borrow of `{apath}`"))
                                        .with_note("Mutable Value Semantics forbids overlapping `inout` references and live views"),
                                    );
                                }
                                m_seen_inout.push(apath);
                                if let Some(aroot) = aroot_opt {
                                    if let Some(vi) = env.vars.get(&aroot) {
                                        if !vi.is_mut {
                                            self.diags.push(Diag::error(
                                                "F220",
                                                a.span,
                                                format!("cannot pass immutable `{aroot}` as `inout`"),
                                            ));
                                        }
                                    }
                                }
                            }
                            for owner in a_owners {
                                if m_seen_inout.iter().any(|p| Self::paths_overlap(p, &owner)) {
                                    self.diags.push(Diag::error(
                                        "F220",
                                        a.span,
                                        format!("aliasing violation: live view of `{owner}` passed while `{owner}` is passed as `inout`"),
                                    ));
                                }
                                m_seen_borrow.push(owner);
                            }
                        }
                        ArgMode::Borrow => {
                            if let Some(apath) = apath_opt {
                                if m_seen_inout.iter().any(|p| Self::paths_overlap(p, &apath)) {
                                    self.diags.push(
                                        Diag::error(
                                            "F220",
                                            a.span,
                                            format!("aliasing violation: `{apath}` borrowed while already passed as `inout`"),
                                        )
                                        .with_primary_label(format!("conflicts with earlier `inout {apath}`")),
                                    );
                                }
                                m_seen_borrow.push(apath);
                            }
                            for owner in a_owners {
                                if m_seen_inout.iter().any(|p| Self::paths_overlap(p, &owner)) {
                                    self.diags.push(
                                        Diag::error(
                                            "F220",
                                            a.span,
                                            format!("aliasing violation: live view of `{owner}` borrowed while `{owner}` is passed as `inout`"),
                                        )
                                        .with_primary_label(format!("conflicts with earlier `inout {owner}`")),
                                    );
                                }
                                m_seen_borrow.push(owner);
                            }
                        }
                        ArgMode::Move => {
                            if let Some(apath) = apath_opt {
                                if m_seen_inout.iter().any(|p| Self::paths_overlap(p, &apath))
                                    || m_seen_borrow.iter().any(|p| Self::paths_overlap(p, &apath))
                                {
                                    self.diags.push(Diag::error(
                                        "F220",
                                        a.span,
                                        format!("aliasing violation: `{apath}` moved while already borrowed"),
                                    ));
                                }
                                m_seen_inout.push(apath);
                            }
                        }
                    }
                }
                let expected_extra = sig.params.len() - 1;
                if args.len() != expected_extra {
                    self.diags.push(Diag::error(
                        "F201",
                        span,
                        format!(
                            "`{tname}.{m}` expects {expected_extra} arg(s), got {}",
                            args.len()
                        ),
                    ));
                    return sig.ret;
                }
                for ((arg, aty), (pmode, pname, pty)) in
                    args.iter().zip(arg_tys.iter()).zip(sig.params[1..].iter())
                {
                    let mode_ok = matches!(
                        (arg.mode, pmode),
                        (ArgMode::Borrow, ParamMode::Borrow)
                            | (ArgMode::Inout, ParamMode::Inout)
                            | (ArgMode::Move, ParamMode::Move)
                    );
                    if !mode_ok {
                        self.diags.push(Diag::error(
                            "F220",
                            arg.span,
                            format!(
                                "parameter `{pname}` expects mode `{pmode:?}`, call passed `{:?}`",
                                arg.mode
                            ),
                        ));
                    }
                    let ty_ok = if *pmode == ParamMode::Inout { same_repr(aty, pty) } else { value_compat(&arg.expr, aty, pty) };
                    if !ty_ok {
                        self.diags.push(Diag::error(
                            "F201",
                            arg.span,
                            format!(
                                "argument for `{pname}` has type `{aty:?}`, expected `{pty:?}`"
                            ),
                        ));
                    }
                    if arg.mode == ArgMode::Move {
                        if let ExprKind::Var(v) = &arg.expr.kind {
                            if let Some(vi) = env.vars.get_mut(v) {
                                vi.moved = true;
                            }
                        }
                        if self.ty_owns_backing_memory(aty) {
                            Self::invalidate_views_of_receiver(&arg.expr, env);
                        }
                    } else if arg.mode == ArgMode::Inout {
                        let changes_len = self.fn_may_change_buf_len.contains(&mangled);
                        if changes_len {
                            Self::invalidate_views_of_receiver(&arg.expr, env);
                        }
                        match &arg.expr.kind {
                            ExprKind::Var(r) => {
                                invalidate_var_facts(r, env);
                                if changes_len {
                                    invalidate_buf_prefix(r, env);
                                }
                                self.note_inout_change(r);
                                if let Some(vi) = env.vars.get_mut(r) {
                                    vi.interval = default_interval_for_ty(&vi.ty);
                                    vi.slice_margin.clear();
                                    vi.guard_span.clear();
                                    vi.dynamic_guard_margin.clear();
                                    vi.le_slice = None;
                                    vi.lt_var = None;
                                }
                            }
                            ExprKind::Field { base, field } => {
                                if let ExprKind::Var(b) = &base.kind {
                                    invalidate_field_facts(b, field, env);
                                    if changes_len {
                                        invalidate_buf_bounds(&format!("{b}.{field}"), env);
                                    }
                                }
                            }
                            ExprKind::Index { .. } => {}
                            _ => {
                                if let Some(r) = expr_root_var(&arg.expr) {
                                    invalidate_var_facts(&r, env);
                                    if changes_len {
                                        invalidate_buf_prefix(&r, env);
                                    }
                                }
                            }
                        }
                    }
                }
                if *self_mode == ParamMode::Inout {
                    let changes_len = self.fn_may_change_buf_len.contains(&mangled);
                    if changes_len {
                        Self::invalidate_views_of_receiver(receiver, env);
                    }
                    match &receiver.kind {
                        ExprKind::Var(r) => {
                            invalidate_var_facts(r, env);
                            if changes_len {
                                invalidate_buf_prefix(r, env);
                            }
                        }
                        ExprKind::Field { base, field } => {
                            if let ExprKind::Var(b) = &base.kind {
                                invalidate_field_facts(b, field, env);
                                if changes_len {
                                    invalidate_buf_bounds(&format!("{b}.{field}"), env);
                                }
                            }
                        }
                        ExprKind::Index { .. } => {}
                        _ => {
                            if let Some(r) = expr_root_var(receiver) {
                                invalidate_var_facts(&r, env);
                                if changes_len {
                                    invalidate_buf_prefix(&r, env);
                                }
                            }
                        }
                    }
                }
                if *self_mode == ParamMode::Move && self.ty_owns_backing_memory(&rty) {
                    Self::invalidate_views_of_receiver(receiver, env);
                }
                // Conservative type-based view propagation into `inout self` and `inout` arguments.
                let mut method_in_owners = BTreeSet::new();
                self.collect_typed_arg_view_owners(receiver, &rty, env, &mut method_in_owners);
                for (arg, aty) in args.iter().zip(arg_tys.iter()) {
                    self.collect_typed_arg_view_owners(&arg.expr, aty, env, &mut method_in_owners);
                }
                if !method_in_owners.is_empty() {
                    if *self_mode == ParamMode::Inout {
                        self.record_view_owners_on_target(receiver, &rty, &method_in_owners, env);
                    }
                    for (arg, aty) in args.iter().zip(arg_tys.iter()) {
                        if arg.mode == ArgMode::Inout {
                            self.record_view_owners_on_target(&arg.expr, aty, &method_in_owners, env);
                        }
                    }
                }
                sig.ret
            }
            (other, m) => {
                let mut d = Diag::error(
                    "F202",
                    span,
                    format!("type `{other}` has no method `{m}`"),
                );
                // Catch super-common Rust muscle-memory slip: `xs.len()` or `buf.cap()`!
                let is_len_field = m == "len"
                    && matches!(
                        other,
                        Ty::SliceU8 | Ty::Slice(_) | Ty::Buf(_) | Ty::Str | Ty::Array(_, _)
                    );
                let is_cap_field = m == "cap" && matches!(other, Ty::Buf(_));
                if (is_len_field || is_cap_field) && args.is_empty() {
                    let parens_span = Span::new(span.end.saturating_sub(2), span.end);
                    d = d
                        .with_help(format!("`{m}` is a field on `{other}`, not a method — remove `()`"))
                        .with_fix("remove `()`", parens_span, "");
                } else {
                    let avail = methods_for_ty(other);
                    if !avail.is_empty() {
                        let suggs = did_you_mean(m, avail.iter().copied());
                        if let Some(h) = format_did_you_mean(&suggs) {
                            d = d.with_help(h);
                        }
                        d = d.with_note(format!("available methods on `{other}`: {}", avail.join(", ")));
                    }
                }
                self.diags.push(d);
                Ty::Error
            }
        }
    }
}
