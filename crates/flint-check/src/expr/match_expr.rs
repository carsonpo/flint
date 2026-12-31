//! `match` expression, pattern binding, linearity, and exhaustiveness checking.

use crate::*;

impl<'a> Checker<'a> {
    fn ty_has_user_drop(&self, ty: &Ty) -> bool {
        match ty {
            Ty::Struct(sn) => self.fns.contains_key(&flint_core::mangle_method_name(sn, "drop")),
            _ => false,
        }
    }

    pub(super) fn check_match_expr(
        &mut self,
        scrutinee: &Expr,
        arms: &[MatchArm],
        span: Span,
        env: &mut Env,
    ) -> Ty {
        let sty = self.check_expr(scrutinee, env);
        if sty.is_error() {
            return Ty::Error;
        }
        // Determine whether scrutinee (or each tuple element) is owned!
        let scrut_owned = match &scrutinee.kind {
            ExprKind::Var(v) => env.vars.get(v).is_some_and(|vi| vi.owned),
            ExprKind::Field { .. } | ExprKind::Index { .. } => false,
            _ => true,
        };
        // If matching on an owned linear variable (or tuple containing owned linear vars), mark it moved!
        if self.is_linear_ty(&sty) && scrut_owned {
            if let ExprKind::Var(v) = &scrutinee.kind {
                if let Some(vi) = env.vars.get_mut(v) {
                    vi.moved = true;
                    vi.move_span = Some(scrutinee.span);
                }
            }
        }
        if let (ExprKind::Tuple(elems), Ty::Tuple(etys)) = (&scrutinee.kind, &sty) {
            for (el, et) in elems.iter().zip(etys.iter()) {
                if self.is_linear_ty(et) {
                    if let ExprKind::Var(v) = &el.kind {
                        if let Some(vi) = env.vars.get_mut(v) {
                            if vi.owned {
                                vi.moved = true;
                                vi.move_span = Some(el.span);
                            }
                        }
                    }
                }
            }
        }

        let outer_keys: BTreeSet<String> = env.vars.keys().cloned().collect();
        let mut arm_moved_states: Vec<BTreeMap<String, (bool, Option<Span>)>> = Vec::new();
        let mut covered_variants: BTreeSet<String> = BTreeSet::new();
        let mut has_unguarded_wild = false;
        let mut result_ty: Option<Ty> = None;
        let mut int_arms: Vec<(&Expr, Ty)> = Vec::new();

        for arm in arms.iter() {
            let mut arm_env = env.clone();
            let arm_depth = arm_env.push_scope();
            let is_guarded = arm.guard.is_some();

            // Check wildcard on owned linear enum: forbid silently dropping an uncovered linear variant!
            if matches!(arm.pat, MatchPat::Wildcard(_)) && !is_guarded {
                if let Ty::Enum(ref ename) = sty {
                    if scrut_owned {
                        if let Some(einfo) = self.enums.get(ename).cloned() {
                            if einfo.is_linear {
                                for (vname, ptys, _) in &einfo.variants {
                                    if !covered_variants.contains(vname) {
                                        let has_undropped_lin = ptys.iter().any(|t| {
                                            self.is_linear_ty(t) && !self.ty_has_user_drop(t)
                                        });
                                        if has_undropped_lin {
                                            self.diags.push(
                                                Diag::error(
                                                    "F222",
                                                    arm.span,
                                                    format!(
                                                        "wildcard `_` drops linear payload in `{ename}::{vname}` without consuming it"
                                                    ),
                                                )
                                                .with_help(format!(
                                                    "match `{ename}::{vname}(...)` explicitly and consume its linear payload"
                                                )),
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                has_unguarded_wild = true;
            } else if matches!(arm.pat, MatchPat::Bind(_, _)) && !is_guarded {
                has_unguarded_wild = true;
            } else if let MatchPat::Tuple(ref sub_pats, _) = arm.pat {
                if !is_guarded
                    && sub_pats
                        .iter()
                        .all(|p| matches!(p, MatchPat::Wildcard(_) | MatchPat::Bind(_, _)))
                {
                    has_unguarded_wild = true;
                }
            }

            if let MatchPat::Variant { variant, .. } = &arm.pat {
                if !is_guarded {
                    covered_variants.insert(variant.clone());
                }
            }

            let mut scrut_alias_owners = BTreeSet::new();
            self.collect_expr_alias_owners(scrutinee, env, &mut scrut_alias_owners);
            self.check_match_pat(&arm.pat, &sty, scrut_owned, &scrut_alias_owners, &mut arm_env);

            if let Some(g) = &arm.guard {
                let pre_moved: BTreeMap<String, bool> =
                    arm_env.vars.iter().map(|(k, v)| (k.clone(), v.moved)).collect();
                let gty = self.check_expr(g, &mut arm_env);
                if !gty.is_error() && gty != Ty::Bool {
                    self.diags.push(Diag::error(
                        "F201",
                        g.span,
                        format!("`match` guard must be `bool`, found `{gty}`"),
                    ));
                }
                for (k, was_moved) in pre_moved {
                    if !was_moved && arm_env.vars[&k].moved && arm_env.vars[&k].is_linear {
                        self.diags.push(Diag::error(
                            "F222",
                            g.span,
                            format!("cannot consume linear value `{k}` inside a `match` guard"),
                        ));
                    }
                }
            }

            let aty = self.check_expr(&arm.body, &mut arm_env);
            let exits = expr_always_exits(&arm.body);
            if !exits {
                // If arm body tail is a linear variable being returned out of match, mark it moved
                if let ExprKind::Var(v) = &arm.body.kind {
                    if let Some(vi) = arm_env.vars.get_mut(v) {
                        if vi.is_linear {
                            vi.moved = true;
                        }
                    }
                }
                self.run_cleanups_down_to(&mut arm_env, arm_depth);
                self.check_unconsumed_linear(
                    &arm_env,
                    Some(&outer_keys),
                    arm.body.span,
                    "`match` arm exits here",
                );
                let am: BTreeMap<String, (bool, Option<Span>)> = outer_keys
                    .iter()
                    .map(|k| (k.clone(), (arm_env.vars[k].moved, arm_env.vars[k].move_span)))
                    .collect();
                arm_moved_states.push(am);
                for k in &outer_keys {
                    if let (Some(dst), Some(src)) = (env.vars.get_mut(k), arm_env.vars.get(k)) {
                        for p in &src.alias_owners {
                            if buf_path_in_outer(p, &outer_keys) {
                                dst.alias_owners.insert(p.clone());
                            }
                        }
                        if dst.borrow_local_owner.is_none() {
                            dst.borrow_local_owner = src
                                .borrow_local_owner
                                .as_ref()
                                .filter(|o| outer_keys.contains(*o))
                                .cloned();
                        }
                        if dst.invalidated_by.is_none() {
                            dst.invalidated_by = src.invalidated_by.clone();
                        }
                    }
                }
                int_arms.push((&arm.body, aty.clone()));
                if let Some(ref rt) = result_ty {
                    if rt.is_error() {
                        result_ty = Some(aty);
                    } else if !types_compat(&aty, rt) && *rt != Ty::Void {
                        self.diags.push(
                            Diag::error(
                                "F201",
                                arm.span,
                                format!("match arm returns `{aty}`, expected `{rt}`"),
                            )
                            .with_primary_label(format!("expected `{rt}`, found `{aty}`")),
                        );
                    } else if matches!(rt, Ty::RefinedUsize { .. } | Ty::FloatLit | Ty::IntLit128(_))
                        && !matches!(aty, Ty::RefinedUsize { .. } | Ty::FloatLit | Ty::IntLit128(_))
                    {
                        result_ty = Some(aty);
                    }
                } else {
                    result_ty = Some(aty);
                }
            }
            arm_env.pop_scope();
        }

        let int_arms: Vec<(&Expr, &Ty)> = int_arms.iter().map(|(e, t)| (*e, t)).collect();
        let result_ty = common_arm_ty(&int_arms).or(result_ty).unwrap_or(Ty::Void);
        if !arm_moved_states.is_empty() {
            for k in &outer_keys {
                let any_m = arm_moved_states.iter().any(|m| m[k].0);
                let all_m = arm_moved_states.iter().all(|m| m[k].0);
                let first_mspan = arm_moved_states.iter().find_map(|m| m[k].1);
                if env.vars[k].is_linear && any_m && !all_m {
                    let mut d = Diag::error(
                        "F222",
                        span,
                        format!("linear resource `{k}` consumed in only some `match` arms"),
                    )
                    .with_help(format!("consume `{k}` in every arm of `match`, or in none"));
                    if let Some(ms) = first_mspan {
                        d = d.with_secondary_label(ms, format!("`{k}` consumed in this arm"));
                    }
                    self.diags.push(d);
                }
                if any_m {
                    let v = env.vars.get_mut(k).unwrap();
                    v.moved = true;
                    if v.move_span.is_none() {
                        v.move_span = first_mspan;
                    }
                }
            }
        }

        if !has_unguarded_wild {
            match &sty {
                Ty::Enum(ename) => {
                    if let Some(einfo) = self.enums.get(ename).cloned() {
                        let missing: Vec<String> = einfo
                            .variants
                            .iter()
                            .filter(|(vname, _, _)| !covered_variants.contains(vname))
                            .map(|(vname, ptys, _)| {
                                if !ptys.is_empty() {
                                    format!("{ename}::{vname}(..)")
                                } else {
                                    format!("{ename}::{vname}")
                                }
                            })
                            .collect();
                        if !missing.is_empty() {
                            self.diags.push(
                                Diag::error(
                                    "F203",
                                    span,
                                    format!(
                                        "non-exhaustive `match` on `{ename}`: missing {}",
                                        missing.iter().map(|m| format!("`{m}`")).collect::<Vec<_>>().join(", ")
                                    ),
                                )
                                .with_primary_label(format!("missing pattern(s): {}", missing.join(", ")))
                                .with_secondary_label(einfo.decl_span, format!("enum `{ename}` defined here"))
                                .with_help(format!(
                                    "add arm(s): {} => ..., or a wildcard `_ => ...`",
                                    missing.join(" => ..., ")
                                )),
                            );
                        }
                    }
                }
                Ty::Bool => {
                    let has_t = arms.iter().any(|a| a.guard.is_none() && matches!(a.pat, MatchPat::Bool(true, _)));
                    let has_f = arms.iter().any(|a| a.guard.is_none() && matches!(a.pat, MatchPat::Bool(false, _)));
                    if !(has_t && has_f) {
                        self.diags.push(Diag::error(
                            "F203",
                            span,
                            "non-exhaustive `match` on `bool` (cover `true` and `false` or add `_ => ...`)",
                        ));
                    }
                }
                _ => {
                    self.diags.push(
                        Diag::error(
                            "F203",
                            span,
                            format!("non-exhaustive `match` on `{sty}`: add a wildcard `_ => ...` arm"),
                        ),
                    );
                }
            }
        }
        result_ty
    }

    fn check_match_pat(
        &mut self,
        pat: &MatchPat,
        ty: &Ty,
        owned: bool,
        scrut_alias_owners: &BTreeSet<String>,
        arm_env: &mut Env,
    ) {
        if ty.is_error() {
            return;
        }
        match pat {
            MatchPat::Wildcard(_) => {}
            MatchPat::Bind(name, sp) => {
                let is_lin = owned && self.is_linear_ty(ty);
                if is_lin {
                    if let Ty::Struct(sn) = ty {
                        if self.fns.contains_key(&flint_core::mangle_method_name(sn, "drop")) {
                            arm_env.push_cleanup(CheckCleanup::DropVar {
                                name: name.clone(),
                                struct_name: sn.clone(),
                                span: *sp,
                            });
                        }
                    }
                }
                let mut vi = VarInfo::from_ty(ty.clone(), false, owned, is_lin, *sp);
                if self.is_view_ty(ty) && !scrut_alias_owners.is_empty() {
                    vi.alias_owners.extend(scrut_alias_owners.iter().cloned());
                    vi.borrow_local_owner = scrut_alias_owners
                        .iter()
                        .find(|r| arm_env.vars.get(*r).is_some_and(|v| v.owned))
                        .cloned();
                }
                arm_env.vars.insert(name.clone(), vi);
            }
            MatchPat::Int(_, sp) => {
                if !ty.is_int() {
                    self.diags.push(Diag::error(
                        "F201",
                        *sp,
                        format!("integer pattern does not match type `{ty}`"),
                    ));
                }
            }
            MatchPat::Bool(_, sp) => {
                if *ty != Ty::Bool {
                    self.diags.push(Diag::error(
                        "F201",
                        *sp,
                        format!("boolean pattern does not match type `{ty}`"),
                    ));
                }
            }
            MatchPat::Tuple(sub_pats, sp) => {
                let Ty::Tuple(etys) = ty else {
                    self.diags.push(Diag::error(
                        "F201",
                        *sp,
                        format!("tuple pattern does not match non-tuple type `{ty}`"),
                    ));
                    return;
                };
                if sub_pats.len() != etys.len() {
                    self.diags.push(Diag::error(
                        "F201",
                        *sp,
                        format!(
                            "tuple pattern has {} element(s), expected {}",
                            sub_pats.len(),
                            etys.len()
                        ),
                    ));
                    return;
                }
                for (sp_i, et_i) in sub_pats.iter().zip(etys.iter()) {
                    self.check_match_pat(sp_i, et_i, owned, scrut_alias_owners, arm_env);
                }
            }
            MatchPat::Variant { enum_name, variant, binds, span, .. } => {
                let Ty::Enum(ename) = ty else {
                    self.diags.push(Diag::error(
                        "F201",
                        *span,
                        format!("enum pattern `{enum_name}::{variant}` does not match `{ty}`"),
                    ));
                    return;
                };
                if !enum_name.is_empty() && enum_name != ename {
                    self.diags.push(
                        Diag::error(
                            "F201",
                            *span,
                            format!("pattern enum `{enum_name}` does not match `{ename}`"),
                        )
                        .with_help(format!("use `{ename}::{variant}`")),
                    );
                    return;
                }
                let Some(einfo) = self.enums.get(ename).cloned() else {
                    return;
                };
                let Some((_, ptys, _)) = einfo.variants.iter().find(|(n, _, _)| n == variant) else {
                    let vnames: Vec<&str> =
                        einfo.variants.iter().map(|(n, _, _)| n.as_str()).collect();
                    let mut d = Diag::error(
                        "F202",
                        *span,
                        format!("enum `{ename}` has no variant `{variant}`"),
                    )
                    .with_secondary_label(einfo.decl_span, format!("enum `{ename}` defined here"))
                    .with_note(format!("available variants: {}", vnames.join(", ")));
                    let suggs = did_you_mean(variant, vnames);
                    if let Some(h) = format_did_you_mean(&suggs) {
                        d = d.with_help(h);
                    }
                    self.diags.push(d);
                    return;
                };
                if binds.len() != ptys.len() {
                    self.diags.push(Diag::error(
                        "F201",
                        *span,
                        format!(
                            "`{ename}::{variant}` has {} payload field(s), pattern binds {}",
                            ptys.len(),
                            binds.len()
                        ),
                    ));
                    return;
                }
                for (bp, pty) in binds.iter().zip(ptys.iter()) {
                    if matches!(bp, MatchPat::Wildcard(_))
                        && owned
                        && self.is_linear_ty(pty)
                        && !self.ty_has_user_drop(pty)
                    {
                        self.diags.push(Diag::error(
                            "F222",
                            *span,
                            format!(
                                "cannot ignore linear payload `{pty}` in `{ename}::{variant}` with `_`"
                            ),
                        ));
                    }
                    self.check_match_pat(bp, pty, owned, scrut_alias_owners, arm_env);
                }
            }
        }
    }
}
