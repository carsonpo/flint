//! Function, associated-path, enum-constructor, and function-pointer call checking.

use super::builtin::BUILTIN_FN_NAMES;
use crate::*;

impl<'a> Checker<'a> {
    pub(crate) fn check_call(
        &mut self,
        callee: &str,
        type_args: &[TypeExpr],
        args: &[CallArg],
        span: Span,
        env: &mut Env,
    ) -> Ty {
        let mut seen_borrow: Vec<String> = Vec::new();
        let mut seen_inout: Vec<String> = Vec::new();
        for a in args {
            let mut a_owners = BTreeSet::new();
            self.collect_expr_alias_owners(&a.expr, env, &mut a_owners);
            let path_opt = Self::expr_alias_path(&a.expr);
            let root_opt = expr_root_var(&a.expr);
            match a.mode {
                ArgMode::Inout => {
                    if let Some(apath) = path_opt {
                        let clash = seen_inout.iter().any(|p| Self::paths_overlap(p, &apath))
                            || seen_borrow.iter().any(|p| Self::paths_overlap(p, &apath));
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
                        seen_inout.push(apath);
                        if let Some(root) = root_opt {
                            if let Some(vi) = env.vars.get(&root) {
                                if !vi.is_mut {
                                    self.diags.push(
                                        Diag::error(
                                            "F220",
                                            a.span,
                                            format!("cannot pass immutable `{root}` as `inout`"),
                                        )
                                        .with_secondary_label(vi.decl_span, format!("`{root}` declared immutable here"))
                                        .with_help(format!("declare `{root}` as `let mut` or `inout`")),
                                    );
                                }
                            }
                        }
                    }
                    for owner in a_owners {
                        if seen_inout.iter().any(|p| Self::paths_overlap(p, &owner)) {
                            self.diags.push(
                                Diag::error(
                                    "F220",
                                    a.span,
                                    format!("aliasing violation: live view of `{owner}` passed while `{owner}` is passed as `inout`"),
                                )
                                .with_primary_label(format!("conflicts with earlier `inout {owner}`")),
                            );
                        }
                        seen_borrow.push(owner);
                    }
                }
                ArgMode::Borrow => {
                    if let Some(apath) = path_opt {
                        if seen_inout.iter().any(|p| Self::paths_overlap(p, &apath)) {
                            self.diags.push(
                                Diag::error(
                                    "F220",
                                    a.span,
                                    format!("aliasing violation: `{apath}` borrowed while already passed as `inout`"),
                                )
                                .with_primary_label(format!("conflicts with earlier `inout {apath}`")),
                            );
                        }
                        seen_borrow.push(apath);
                    }
                    for owner in a_owners {
                        if seen_inout.iter().any(|p| Self::paths_overlap(p, &owner)) {
                            self.diags.push(
                                Diag::error(
                                    "F220",
                                    a.span,
                                    format!("aliasing violation: live view of `{owner}` borrowed while `{owner}` is passed as `inout`"),
                                )
                                .with_primary_label(format!("conflicts with earlier `inout {owner}`")),
                            );
                        }
                        seen_borrow.push(owner);
                    }
                }
                ArgMode::Move => {
                    if let Some(apath) = path_opt {
                        if seen_inout.iter().any(|p| Self::paths_overlap(p, &apath))
                            || seen_borrow.iter().any(|p| Self::paths_overlap(p, &apath))
                        {
                            self.diags.push(
                                Diag::error(
                                    "F220",
                                    a.span,
                                    format!("aliasing violation: `{apath}` moved while already borrowed"),
                                )
                                .with_primary_label(format!("conflicts with live borrow of `{apath}`")),
                            );
                        }
                        seen_inout.push(apath);
                    }
                    if let Some(root) = root_opt {
                        if let Some(v) = env.vars.get(&root).cloned() {
                            if !v.owned {
                                self.diags.push(
                                    Diag::error(
                                        "F220",
                                        a.span,
                                        format!("cannot move non-owned parameter `{root}`"),
                                    )
                                    .with_secondary_label(v.decl_span, format!("`{root}` is borrowed here"))
                                    .with_note("only local variables and `move` parameters can be moved"),
                                );
                            } else if v.moved {
                                self.emit_use_after_move(a.span, &root, &v);
                            }
                            if matches!(&a.expr.kind, ExprKind::Var(_)) {
                                if let Some(vm) = env.vars.get_mut(&root) {
                                    vm.moved = true;
                                    if vm.move_span.is_none() {
                                        vm.move_span = Some(a.span);
                                    }
                                }
                            }
                        }
                    }
                    for owner in a_owners {
                        if seen_inout.iter().any(|p| Self::paths_overlap(p, &owner)) {
                            self.diags.push(
                                Diag::error(
                                    "F220",
                                    a.span,
                                    format!("aliasing violation: live view of `{owner}` moved while `{owner}` is passed as `inout`"),
                                ),
                            );
                        }
                        seen_borrow.push(owner);
                    }
                }
            }
        }

        // Reject any local variable or parameter that shadows a function, builtin, or enum variant
        // and is then called. Codegen resolves locals first, whereas contracts/provers resolve
        // global functions/builtins, so allowing shadowed callees creates a soundness split.
        if !callee.contains("::") && !callee.starts_with("__indirect_callee_") {
            if let Some(vi) = env.vars.get(callee).cloned() {
                let is_builtin =
                    flint_core::is_reserved_builtin_fn_name(callee) || BUILTIN_FN_NAMES.contains(&callee);
                let is_enum_variant = self
                    .enums
                    .values()
                    .any(|e| e.variants.iter().any(|(v, _, _)| v == callee));
                if self.fns.contains_key(callee) || is_builtin || is_enum_variant {
                    self.diags.push(
                        Diag::error(
                            "F201",
                            span,
                            format!(
                                "cannot call local variable or parameter `{callee}` because it shadows a function, builtin, or enum variant"
                            ),
                        )
                        .with_primary_label(format!("ambiguous shadowed call `{callee}(...)`"))
                        .with_secondary_label(vi.decl_span, format!("local `{callee}` declared here"))
                        .with_help(format!(
                            "rename local `{callee}` so it does not shadow a function, builtin, or enum variant"
                        )),
                    );
                    for a in args {
                        let _ = self.check_expr(&a.expr, env);
                    }
                    return Ty::Error;
                }
            }
        }

        if let Some(ty) = self.check_builtin_call(callee, type_args, args, span, env) {
            return ty;
        }

        // Resolve `Enum::Variant(payloads...)` and `Type::assoc_fn(...)` path calls
        let mut resolved_callee = callee.to_string();
        if let Some((head, tail)) = callee.rsplit_once("::") {
            if let Some(einfo) = self.enums.get(head).cloned() {
                let Some((_, expected_pays, _)) = einfo.variants.iter().find(|(n, _, _)| n == tail) else {
                    let vnames: Vec<&str> =
                        einfo.variants.iter().map(|(n, _, _)| n.as_str()).collect();
                    let mut d = Diag::error(
                        "F202",
                        span,
                        format!("enum `{head}` has no variant `{tail}`"),
                    )
                    .with_secondary_label(einfo.decl_span, format!("enum `{head}` defined here"))
                    .with_note(format!("available variants: {}", vnames.join(", ")));
                    let suggs = did_you_mean(tail, vnames);
                    if let Some(h) = format_did_you_mean(&suggs) {
                        d = d.with_help(h);
                    }
                    self.diags.push(d);
                    return Ty::Error;
                };
                if args.len() != expected_pays.len() {
                    self.diags.push(Diag::error(
                        "F201",
                        span,
                        format!(
                            "`{head}::{tail}` expects {} payload field(s), got {}",
                            expected_pays.len(),
                            args.len()
                        ),
                    ));
                    for a in args {
                        let _ = self.check_expr(&a.expr, env);
                    }
                } else {
                    for (arg, pty) in args.iter().zip(expected_pays.iter()) {
                        let got = if arg.mode == ArgMode::Move {
                            if let ExprKind::Var(v) = &arg.expr.kind {
                                env.vars.get(v).map(|vi| vi.ty.clone()).unwrap_or(Ty::Error)
                            } else {
                                self.check_expr(&arg.expr, env)
                            }
                        } else {
                            let t = self.check_expr(&arg.expr, env);
                            self.consume_linear_rvalue_expr(&arg.expr, &t, env);
                            t
                        };
                        if !value_compat(&arg.expr, &got, pty) {
                            self.diags.push(
                                Diag::error(
                                    "F201",
                                    arg.expr.span,
                                    format!("`{head}::{tail}` expects `{pty}`, got `{got}`"),
                                )
                                .with_primary_label(format!("expected `{pty}`, found `{got}`")),
                            );
                        }
                    }
                }
                return Ty::Enum(head.to_string());
            }
            let mangled = flint_core::mangle_method_name(head, tail);
            if self.fns.contains_key(&mangled) {
                resolved_callee = mangled;
            }
        }

        let Some(sig) = self.fns.get(&resolved_callee).cloned() else {
            // Check if `callee` is a local variable or parameter holding a typed function pointer!
            if let Some(vi) = env.vars.get(callee).cloned() {
                let is_desugared_indirect = callee.starts_with("__indirect_callee_");
                let display_callee = if is_desugared_indirect {
                    "indirect call".to_string()
                } else {
                    format!("indirect call to `{callee}`")
                };
                if let Ty::FnPtr(Some((param_tys, ret_ty))) = vi.ty {
                    if !env.effects.contains("Ffi") {
                        self.emit_missing_effect(span, &display_callee, "Ffi");
                    }
                    let is_c_abi_ty = |t: &Ty| {
                        !matches!(
                            t,
                            Ty::Slice(_)
                                | Ty::SliceU8
                                | Ty::Str
                                | Ty::Buf(_)
                                | Ty::Box(_)
                                | Ty::Enum(_)
                                | Ty::Tuple(_)
                                | Ty::Array(_, _)
                                | Ty::I128
                                | Ty::U128
                        )
                    };
                    if !is_c_abi_ty(&ret_ty) || param_tys.iter().any(|pt| !is_c_abi_ty(pt)) {
                        self.diags.push(Diag::error(
                            "F201",
                            span,
                            format!(
                                "{display_callee} uses non-C-ABI Flint type; indirect calls only support C-ABI scalar/pointer/struct signatures"
                            ),
                        ));
                    }
                    if args.len() != param_tys.len() {
                        self.diags.push(Diag::error(
                            "F201",
                            span,
                            format!(
                                "{display_callee} expects {} argument(s), got {}",
                                param_tys.len(),
                                args.len()
                            ),
                        ));
                        for a in args {
                            let _ = self.check_expr(&a.expr, env);
                        }
                        return *ret_ty;
                    }
                    let mut fp_arg_tys = Vec::with_capacity(args.len());
                    for (i, (arg, pty)) in args.iter().zip(param_tys.iter()).enumerate() {
                        let aty = self.check_expr(&arg.expr, env);
                        let ty_ok =
                            if arg.mode == ArgMode::Inout { same_repr(&aty, pty) } else { value_compat(&arg.expr, &aty, pty) };
                        if !ty_ok {
                            self.diags.push(Diag::error(
                                "F201",
                                arg.span,
                                format!(
                                    "argument {} for {display_callee} has type `{aty}`, expected `{pty}`",
                                    i + 1
                                ),
                            ));
                        }
                        fp_arg_tys.push(aty);
                    }
                    let mut fp_in_owners = BTreeSet::new();
                    for (arg, aty) in args.iter().zip(fp_arg_tys.iter()) {
                        self.collect_typed_arg_view_owners(&arg.expr, aty, env, &mut fp_in_owners);
                    }
                    for (arg, aty) in args.iter().zip(fp_arg_tys.iter()) {
                        if arg.mode == ArgMode::Inout {
                            self.record_view_owners_on_target(&arg.expr, aty, &fp_in_owners, env);
                        }
                    }
                    return *ret_ty;
                }
                if is_desugared_indirect {
                    for a in args {
                        let _ = self.check_expr(&a.expr, env);
                    }
                    if vi.ty != Ty::Error {
                        self.diags.push(Diag::error(
                            "F201",
                            span,
                            format!("expression of type `{}` is not callable", vi.ty),
                        ));
                    }
                    return Ty::Error;
                }
            }
            let callee_span = Span::new(span.start, (span.start + callee.len()).min(span.end));
            let mut d = Diag::error("F202", callee_span, format!("unknown function `{callee}`"))
                .with_primary_label("function not found");
            let mut cands: Vec<&str> = self.fns.keys().map(String::as_str).collect();
            cands.extend(BUILTIN_FN_NAMES.iter().copied());
            let suggs = did_you_mean(callee, cands);
            if let Some(h) = format_did_you_mean(&suggs) {
                d = d.with_help(h);
            }
            if let Some(&best) = suggs.first() {
                d = d.with_suggestion(
                    format!("replace `{callee}` with `{best}`"),
                    callee_span,
                    best,
                    if suggs.len() == 1 {
                        Applicability::MachineApplicable
                    } else {
                        Applicability::MaybeIncorrect
                    },
                );
            }
            self.diags.push(d);
            // Still check arguments so genuine errors inside args are reported,
            // while returning `Ty::Error` so callers don't cascade `expected X, found Void`!
            for a in args {
                let _ = self.check_expr(&a.expr, env);
            }
            return Ty::Error;
        };

        for eff in &sig.effects {
            if !env.effects.contains(eff) {
                self.emit_missing_effect(span, &format!("call to `{callee}`"), eff);
            }
        }

        if args.len() != sig.params.len() {
            let sig_str = sig.format_sig(callee);
            self.diags.push(
                Diag::error(
                    "F201",
                    span,
                    format!(
                        "`{callee}` expects {} argument(s), got {}",
                        sig.params.len(),
                        args.len()
                    ),
                )
                .with_primary_label(format!(
                    "expected {} argument(s), found {}",
                    sig.params.len(),
                    args.len()
                ))
                .with_secondary_label(sig.sig_span, format!("defined here: `{sig_str}`")),
            );
            for a in args {
                let _ = self.check_expr(&a.expr, env);
            }
            return sig.ret;
        }

        let mut checked_arg_tys = Vec::with_capacity(args.len());
        for (i, (arg, (pmode, pname, pty))) in args.iter().zip(sig.params.iter()).enumerate() {
            let aty = if arg.mode == ArgMode::Move {
                // Already marked moved above; check type directly via var lookup if simple var
                if let ExprKind::Var(v) = &arg.expr.kind {
                    env.vars.get(v).map(|vi| vi.ty.clone()).unwrap_or(Ty::Error)
                } else {
                    self.check_expr_expected(&arg.expr, Some(pty), env)
                }
            } else {
                self.check_expr_expected(&arg.expr, Some(pty), env)
            };
            checked_arg_tys.push(aty.clone());
            let param_span = sig.param_spans.get(i).copied().unwrap_or(sig.sig_span);
            let mode_ok = matches!(
                (arg.mode, pmode),
                (ArgMode::Borrow, ParamMode::Borrow)
                    | (ArgMode::Inout, ParamMode::Inout)
                    | (ArgMode::Move, ParamMode::Move)
            );
            if !mode_ok && !aty.is_error() {
                let mut d = Diag::error(
                    "F220",
                    arg.span,
                    format!(
                        "parameter `{pname}` expects `{}` mode, call passed `{}`",
                        format_param_mode(*pmode),
                        format_arg_mode(arg.mode)
                    ),
                )
                .with_primary_label(format!("expected `{}` here", format_param_mode(*pmode)))
                .with_secondary_label(
                    param_span,
                    format!("defined here: `{}`", sig.format_sig(callee)),
                );
                match (arg.mode, pmode) {
                    (ArgMode::Borrow, ParamMode::Inout) => {
                        d = d.with_fix(
                            format!("add `inout ` before `{}`", format_expr_brief(&arg.expr)),
                            Span::new(arg.span.start, arg.span.start),
                            "inout ",
                        );
                    }
                    (ArgMode::Borrow, ParamMode::Move) => {
                        d = d.with_fix(
                            format!("add `move ` before `{}`", format_expr_brief(&arg.expr)),
                            Span::new(arg.span.start, arg.span.start),
                            "move ",
                        );
                    }
                    _ => {}
                }
                self.diags.push(d);
            }
            let ty_ok = if *pmode == ParamMode::Inout { same_repr(&aty, pty) } else { value_compat(&arg.expr, &aty, pty) };
            if !ty_ok {
                self.diags.push(
                    Diag::error(
                        "F201",
                        arg.span,
                        format!("argument for `{pname}` has type `{aty}`, expected `{pty}`"),
                    )
                    .with_primary_label(format!("expected `{pty}`, found `{aty}`"))
                    .with_secondary_label(
                        param_span,
                        format!("defined here: `{}`", sig.format_sig(callee)),
                    ),
                );
            }
            if !aty.is_error() {
                if let Ty::RefinedUsize { lo, hi } = pty {
                    match self.expr_interval(&arg.expr, env) {
                        Some((alo, ahi)) if alo >= *lo && ahi <= *hi => {
                            self.proven_bounds_checks += 1;
                        }
                        other => {
                            let iv_desc = format_opt_interval(other);
                            let arg_str = format_expr_brief(&arg.expr);
                            self.diags.push(
                                Diag::error(
                                    "F302",
                                    arg.span,
                                    format!(
                                        "argument `{pname}` not proven within `{lo}..={hi}`"
                                    ),
                                )
                                .with_secondary_label(
                                    param_span,
                                    format!("parameter `{pname}: {pty}` requires `{lo}..={hi}`"),
                                )
                                .with_note(format!(
                                    "prover deduced `{arg_str}` is in {iv_desc}, which does not prove `{lo} <= {arg_str} <= {hi}`"
                                ))
                                .with_help(format!(
                                    "guard with `if {arg_str} >= {lo} && {arg_str} <= {hi} {{ ... }}`"
                                )),
                            );
                        }
                    }
                }
            }
            if arg.mode == ArgMode::Inout {
                let changes_len = self.fn_may_change_buf_len.contains(&resolved_callee);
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
            } else if arg.mode == ArgMode::Move && self.ty_owns_backing_memory(&aty) {
                Self::invalidate_views_of_receiver(&arg.expr, env);
            }
        }
        // Conservative type-based view propagation: any `inout` argument whose type can hold a view
        // inherits all view/backing owners from every view-carrying or backing-owning call argument.
        let mut call_in_owners = BTreeSet::new();
        for (arg, aty) in args.iter().zip(checked_arg_tys.iter()) {
            self.collect_typed_arg_view_owners(&arg.expr, aty, env, &mut call_in_owners);
        }
        if !call_in_owners.is_empty() {
            for (arg, aty) in args.iter().zip(checked_arg_tys.iter()) {
                if arg.mode == ArgMode::Inout {
                    self.record_view_owners_on_target(&arg.expr, aty, &call_in_owners, env);
                }
            }
        }
        sig.ret
    }
}
