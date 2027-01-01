use super::lift::EnumExprVal;
use super::types::{
    ENTRY_DECREASES_VAR, EnumSchema, IntType, LeafFieldKind, ParamKind, ResolvedFieldKind,
    U64_MAX, VcgContext, conversion_goal, enum_domain_axioms, enum_domain_axioms_for, enum_payload_var,
    enum_tag_var, expr_contains_old, extract_field_path, flatten_struct_fields,
    old_enum_payload_var, old_enum_tag_var, old_slice_name, old_struct_path_var, old_var_name,
    param_domain_info_with_types, resolve_enum_schema, resolve_field_path_type, struct_path_var,
    struct_domain_axioms, struct_ret_name, subst_enum_var_to_var, subst_struct_var_to_var,
};
use crate::logic::{Formula, Term};
use flint_core::Span;
use flint_syntax::*;

impl<'a> VcgContext<'a> {
    pub(super) fn lookup_user_method(&self, receiver: &Expr, method: &str) -> Option<&'a FnDecl> {
        let (_, st) = self.resolve_struct_expr(receiver)?;
        self.methods.get(&(st, method.to_string())).copied()
    }

    pub(super) fn wp_modular_method_call(
        &mut self,
        target_var: Option<&str>,
        receiver: &Expr,
        callee: &FnDecl,
        args: &[CallArg],
        span: Span,
        post: Formula,
    ) -> Result<Formula, (Span, String)> {
        let qname = if let Some((_, st)) = self.resolve_struct_expr(receiver) {
            format!("{st}::{}", callee.name)
        } else {
            callee.name.clone()
        };
        let self_mode = callee
            .params
            .first()
            .map(|p| if p.mode == ParamMode::Inout { ArgMode::Inout } else { ArgMode::Borrow })
            .unwrap_or(ArgMode::Borrow);
        let mut full_args = Vec::with_capacity(args.len() + 1);
        full_args.push(CallArg {
            mode: self_mode,
            expr: receiver.clone(),
            span: receiver.span,
        });
        full_args.extend(args.iter().cloned());
        self.wp_modular_call_named(target_var, &qname, callee, &full_args, span, post)
    }

    pub(super) fn wp_modular_call(
        &mut self,
        target_var: Option<&str>,
        callee: &FnDecl,
        args: &[CallArg],
        span: Span,
        post: Formula,
    ) -> Result<Formula, (Span, String)> {
        self.wp_modular_call_named(target_var, &callee.name, callee, args, span, post)
    }

    /// Modular contract call rule (supporting read-only AND `inout` scalar, struct, & slice/buf/array parameters!):
    ///   - For EVERY `inout` parameter (whether callee is verified OR unverified!):
    ///     * `g.requires` uses pre-state caller variable/struct-fields/array.
    ///     * `g.ensures` (ONLY assumed when `callee.proof.is_some()`!) binds `old(p) := pre`, `p := post_fresh`.
    ///     * Continuation `post` havocs caller variable/struct-fields/array to `post_fresh` (including `Buf` length!).
    ///   - When `callee_display_name` is in the caller's recursive SCC, ALSO enforces before assuming `g.ensures`:
    ///     * arithmetic/bounds/spec safety of `g.decreases(args)`,
    ///     * `g.decreases(args) >= 0`, and
    ///     * strict decrease `g.decreases(args) < __entry_decreases` (evaluated on caller's entry state!).
    fn wp_modular_call_named(
        &mut self,
        target_var: Option<&str>,
        callee_display_name: &str,
        callee: &FnDecl,
        args: &[CallArg],
        span: Span,
        post: Formula,
    ) -> Result<Formula, (Span, String)> {
        if args.len() != callee.params.len() {
            return Err((span, format!("call arity mismatch for `{}`", callee.name)));
        }
        for p in &callee.params {
            super::types::check_plain_name(&p.name).map_err(|m| (span, m))?;
        }
        type InoutScalarSubst = (String, String, String, Option<IntType>, Option<String>);
        type InoutScalarTmp = (String, String, String, String, String, Option<String>);
        let mut scalar_substs: Vec<(String, Term)> = Vec::new();
        let mut inout_scalar_substs: Vec<InoutScalarSubst> = Vec::new();
        let mut inout_enum_axioms: Vec<Formula> = Vec::new();
        let mut slice_substs: Vec<(String, String)> = Vec::new();
        let mut inout_slice_substs: Vec<(String, String, String, Option<usize>)> = Vec::new();
        for (p, a) in callee.params.iter().zip(args.iter()) {
            let (pk, _) = param_domain_info_with_types(&p.ty, &self.structs, &self.enums, &callee.type_params);
            match pk {
                ParamKind::Scalar { .. } | ParamKind::TypeParam(_) => {
                    if p.mode == ParamMode::Inout {
                        let caller_v = match &a.expr.kind {
                            ExprKind::Var(v) => v.clone(),
                            ExprKind::Field { .. } => {
                                let Some((root, path)) = extract_field_path(&a.expr) else {
                                    return Err((
                                        a.span,
                                        format!("`inout` scalar call arg `{}` must be a variable or struct field", p.name),
                                    ));
                                };
                                let Some(st) = self.var_struct_tys.get(&root) else {
                                    return Err((
                                        a.span,
                                        format!("unknown struct `{root}` in `inout` call arg `{}`", p.name),
                                    ));
                                };
                                if !matches!(
                                    resolve_field_path_type(st, &path, &self.structs),
                                    Some(ResolvedFieldKind::Scalar(_))
                                ) {
                                    return Err((
                                        a.span,
                                        format!("`inout` scalar call arg `{}` must be a scalar struct field", p.name),
                                    ));
                                }
                                struct_path_var(&root, &path)
                            }
                            _ => {
                                return Err((
                                    a.span,
                                    format!("`inout` scalar call arg `{}` must be a variable or struct field", p.name),
                                ));
                            }
                        };
                        let post_v = self.fresh_var(&caller_v);
                        let p_it = IntType::from_type_expr(&p.ty)
                            .or_else(|| self.var_int_tys.get(&caller_v).copied());
                        inout_scalar_substs.push((
                            p.name.clone(),
                            caller_v,
                            post_v,
                            p_it,
                            Some(old_var_name(&p.name)),
                        ));
                    } else {
                        let t = self.lift_term(&a.expr).map_err(|m| (a.span, m))?;
                        scalar_substs.push((p.name.clone(), t));
                    }
                }
                ParamKind::Enum(schema) => {
                    if p.mode == ParamMode::Inout {
                        let ExprKind::Var(caller_e) = &a.expr.kind else {
                            return Err((
                                a.span,
                                format!("`inout` enum call arg `{}` must be a variable", p.name),
                            ));
                        };
                        let post_tag = self.fresh_var(&enum_tag_var(caller_e));
                        inout_scalar_substs.push((
                            enum_tag_var(&p.name),
                            enum_tag_var(caller_e),
                            post_tag.clone(),
                            None,
                            Some(old_enum_tag_var(&p.name)),
                        ));
                        let mut post_payloads: Vec<Vec<String>> = Vec::with_capacity(schema.variants.len());
                        for (vi, (_, ptys)) in schema.variants.iter().enumerate() {
                            let mut vps = Vec::with_capacity(ptys.len());
                            for pi in 0..ptys.len() {
                                let cpv = enum_payload_var(caller_e, vi, pi);
                                let ppv = self.fresh_var(&cpv);
                                inout_scalar_substs.push((
                                    enum_payload_var(&p.name, vi, pi),
                                    cpv,
                                    ppv.clone(),
                                    None,
                                    Some(old_enum_payload_var(&p.name, vi, pi)),
                                ));
                                vps.push(ppv);
                            }
                            post_payloads.push(vps);
                        }
                        inout_enum_axioms.extend(enum_domain_axioms_for(
                            &post_tag,
                            |vi, pi| post_payloads[vi][pi].clone(),
                            &schema,
                        ));
                    } else {
                        let ev = self
                            .resolve_enum_expr(&a.expr, Some(&schema))
                            .map_err(|m| (a.span, m))?
                            .ok_or_else(|| {
                                (a.span, format!("enum call arg `{}` must be an enum variable or constructor", p.name))
                            })?;
                        match ev {
                            EnumExprVal::Var { name: caller_e, is_old, .. } => {
                                let ct = if is_old { old_enum_tag_var(&caller_e) } else { enum_tag_var(&caller_e) };
                                scalar_substs.push((enum_tag_var(&p.name), Term::var(&ct)));
                                for (vi, (_, ptys)) in schema.variants.iter().enumerate() {
                                    for pi in 0..ptys.len() {
                                        let cp = if is_old {
                                            old_enum_payload_var(&caller_e, vi, pi)
                                        } else {
                                            enum_payload_var(&caller_e, vi, pi)
                                        };
                                        scalar_substs.push((enum_payload_var(&p.name, vi, pi), Term::var(&cp)));
                                    }
                                }
                            }
                            EnumExprVal::Ctor { vi, payloads, .. } => {
                                scalar_substs.push((enum_tag_var(&p.name), Term::int(vi as i128)));
                                for (vj, (_, ptys)) in schema.variants.iter().enumerate() {
                                    if vj == vi {
                                        for (pi, pe) in payloads.iter().enumerate() {
                                            let pt = self.lift_term(pe).map_err(|m| (pe.span, m))?;
                                            scalar_substs.push((enum_payload_var(&p.name, vj, pi), pt));
                                        }
                                    } else {
                                        for pi in 0..ptys.len() {
                                            let pt = Term::var(self.fresh_var("__enum_unused"));
                                            scalar_substs.push((enum_payload_var(&p.name, vj, pi), pt));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                ParamKind::Struct(st_name) => {
                    let Some(sfields) = flatten_struct_fields(&st_name, &self.structs) else {
                        return Err((
                            a.span,
                            format!("struct `{st_name}` has unsupported fields in verified call"),
                        ));
                    };
                    let Some((caller_prefix, _)) = self.resolve_struct_expr(&a.expr) else {
                        return Err((
                            a.span,
                            format!("struct call arg `{}` must be a struct variable or field path", p.name),
                        ));
                    };
                    if p.mode == ParamMode::Inout {
                        for (path, fkind) in sfields {
                            let param_fv = struct_path_var(&p.name, &path);
                            let old_param_fv = old_struct_path_var(&p.name, &path);
                            let caller_fv = struct_path_var(&caller_prefix, &path);
                            match fkind {
                                LeafFieldKind::Scalar { ty: fit, .. } => {
                                    let post_fv = self.fresh_var(&caller_fv);
                                    inout_scalar_substs.push((
                                        param_fv,
                                        caller_fv,
                                        post_fv,
                                        Some(fit),
                                        Some(old_param_fv),
                                    ));
                                }
                                LeafFieldKind::Slice { elem_ty, elem_bounds } => {
                                    let post_arr = self.fresh_var(&caller_fv);
                                    self.arr_bounds.insert(post_arr.clone(), elem_bounds);
                                    self.arr_elem_int_tys.insert(post_arr.clone(), elem_ty);
                                    inout_slice_substs.push((param_fv, caller_fv, post_arr, None));
                                }
                                LeafFieldKind::Array { len, elem_ty, elem_bounds } => {
                                    let post_arr = self.fresh_var(&caller_fv);
                                    self.arr_bounds.insert(post_arr.clone(), elem_bounds);
                                    self.arr_elem_int_tys.insert(post_arr.clone(), elem_ty);
                                    self.array_lens.insert(post_arr.clone(), len);
                                    inout_slice_substs.push((param_fv, caller_fv, post_arr, Some(len)));
                                }
                            }
                        }
                    } else {
                        for (path, fkind) in sfields {
                            let param_fv = struct_path_var(&p.name, &path);
                            let caller_fv = struct_path_var(&caller_prefix, &path);
                            match fkind {
                                LeafFieldKind::Scalar { .. } => {
                                    scalar_substs.push((param_fv, Term::var(&caller_fv)));
                                }
                                LeafFieldKind::Slice { .. } | LeafFieldKind::Array { .. } => {
                                    slice_substs.push((param_fv, caller_fv));
                                }
                            }
                        }
                    }
                }
                ParamKind::Slice | ParamKind::Array(_) => {
                    let Some(arr) = self.extract_slice_var(&a.expr) else {
                        return Err((a.span, format!("slice/array call arg `{}` must be a variable or struct field", p.name)));
                    };
                    if p.mode == ParamMode::Inout {
                        let post_arr = self.fresh_var(&arr);
                        if let Some(b) = self.arr_bounds.get(&arr).cloned() {
                            self.arr_bounds.insert(post_arr.clone(), b);
                        }
                        if let Some(&eit) = self.arr_elem_int_tys.get(&arr) {
                            self.arr_elem_int_tys.insert(post_arr.clone(), eit);
                        }
                        if self.opaque_buf_vars.contains(&arr) {
                            self.opaque_buf_vars.insert(post_arr.clone());
                        }
                        let fixed_len = match pk {
                            ParamKind::Array(n) => {
                                self.array_lens.insert(post_arr.clone(), n);
                                Some(n)
                            }
                            _ => None,
                        };
                        inout_slice_substs.push((p.name.clone(), arr, post_arr, fixed_len));
                    } else {
                        slice_substs.push((p.name.clone(), arr));
                    }
                }
            }
        }

        // Simultaneous substitution (2-pass via fresh placeholders) prevents capture when
        // caller argument names overlap callee parameter names (e.g. `swap(inout a, j, i)`).
        let scalar_tmps: Vec<(String, String, Term)> = scalar_substs
            .into_iter()
            .map(|(p, av)| {
                let tmp = self.fresh_var(&format!("__arg_{p}"));
                (p, tmp, av)
            })
            .collect();
        let inout_scalar_tmps: Vec<InoutScalarTmp> = inout_scalar_substs
            .iter()
            .map(|(p, caller_v, post_v, _, old_p)| {
                let tmp_old = self.fresh_var(&format!("__ios_old_{p}"));
                let tmp_cur = self.fresh_var(&format!("__ios_cur_{p}"));
                (p.clone(), tmp_old, tmp_cur, caller_v.clone(), post_v.clone(), old_p.clone())
            })
            .collect();
        let slice_tmps: Vec<(String, String, String)> = slice_substs
            .into_iter()
            .map(|(p, arr)| {
                let tmp = self.fresh_var(&format!("__sarg_{p}"));
                (p, tmp, arr)
            })
            .collect();
        let inout_tmps: Vec<(String, String, String, String, String)> = inout_slice_substs
            .iter()
            .map(|(p, arr, post_arr, _)| {
                let tmp_old = self.fresh_var(&format!("__io_old_{p}"));
                let tmp_cur = self.fresh_var(&format!("__io_cur_{p}"));
                (p.clone(), tmp_old, tmp_cur, arr.clone(), post_arr.clone())
            })
            .collect();

        let subst_req = |mut f: Formula| -> Formula {
            for (p, tmp, _) in &scalar_tmps {
                f = f.subst(p, &Term::var(tmp));
            }
            for (p, _, tmp_cur, _, _, _) in &inout_scalar_tmps {
                f = f.subst(p, &Term::var(tmp_cur));
            }
            for (p, tmp, _) in &slice_tmps {
                f = f.subst_slice(p, tmp);
            }
            for (p, _, tmp_cur, _, _) in &inout_tmps {
                f = f.subst_slice(p, tmp_cur);
            }
            for (_, tmp, av) in &scalar_tmps {
                f = f.subst(tmp, av);
            }
            for (_, _, tmp_cur, caller_v, _, _) in &inout_scalar_tmps {
                f = f.subst(tmp_cur, &Term::var(caller_v));
            }
            for (_, tmp, arr) in &slice_tmps {
                f = f.subst_slice(tmp, arr);
            }
            for (_, _, tmp_cur, arr, _) in &inout_tmps {
                f = f.subst_slice(tmp_cur, arr);
            }
            f
        };

        let subst_req_term = |mut t: Term| -> Term {
            for (p, tmp, _) in &scalar_tmps {
                t = t.subst(p, &Term::var(tmp));
            }
            for (p, _, tmp_cur, _, _, _) in &inout_scalar_tmps {
                t = t.subst(p, &Term::var(tmp_cur));
            }
            for (p, tmp, _) in &slice_tmps {
                t = t.subst_slice(p, tmp);
            }
            for (p, _, tmp_cur, _, _) in &inout_tmps {
                t = t.subst_slice(p, tmp_cur);
            }
            for (_, tmp, av) in &scalar_tmps {
                t = t.subst(tmp, av);
            }
            for (_, _, tmp_cur, caller_v, _, _) in &inout_scalar_tmps {
                t = t.subst(tmp_cur, &Term::var(caller_v));
            }
            for (_, tmp, arr) in &slice_tmps {
                t = t.subst_slice(tmp, arr);
            }
            for (_, _, tmp_cur, arr, _) in &inout_tmps {
                t = t.subst_slice(tmp_cur, arr);
            }
            t
        };

        let subst_ens = |mut f: Formula| -> Formula {
            for (p, tmp, _) in &scalar_tmps {
                f = f.subst(p, &Term::var(tmp));
            }
            for (p, tmp_old, tmp_cur, _, _, old_p) in &inout_scalar_tmps {
                if let Some(op) = old_p {
                    f = f.subst(op, &Term::var(tmp_old));
                }
                f = f.subst(p, &Term::var(tmp_cur));
            }
            for (p, tmp, _) in &slice_tmps {
                f = f.subst_slice(p, tmp);
            }
            for (p, tmp_old, tmp_cur, _, _) in &inout_tmps {
                f = f.subst_slice(&old_slice_name(p), tmp_old);
                f = f.subst_slice(p, tmp_cur);
            }
            for (_, tmp, av) in &scalar_tmps {
                f = f.subst(tmp, av);
            }
            for (_, tmp_old, tmp_cur, caller_v, post_v, _) in &inout_scalar_tmps {
                f = f.subst(tmp_old, &Term::var(caller_v));
                f = f.subst(tmp_cur, &Term::var(post_v));
            }
            for (_, tmp, arr) in &slice_tmps {
                f = f.subst_slice(tmp, arr);
            }
            for (_, tmp_old, tmp_cur, arr, post_arr) in &inout_tmps {
                f = f.subst_slice(tmp_old, arr);
                f = f.subst_slice(tmp_cur, post_arr);
            }
            f
        };

        // Temporarily bind ONLY callee's parameter types/bounds, struct types & enum types so
        // caller locals never shadow top-level `const`s inside callee contracts, and callee
        // parameters DO shadow top-level `const`s inside callee contracts!
        let saved_local_names = std::mem::take(&mut self.local_names);
        let saved_var_structs = std::mem::take(&mut self.var_struct_tys);
        let saved_var_enums = std::mem::take(&mut self.var_enum_tys);
        let saved_var_int_tys = std::mem::take(&mut self.var_int_tys);
        let saved_arr_elem_tys = std::mem::take(&mut self.arr_elem_int_tys);
        let saved_arr_bounds = self.arr_bounds.clone();
        let saved_array_lens = std::mem::take(&mut self.array_lens);
        let saved_ret_ty = self.fn_ret_int_ty;
        let saved_ret_is_tp = self.fn_ret_is_type_param;
        let saved_ret_buf_ty = self.fn_ret_buf_elem_ty;
        let saved_ret_is_opaque_buf = self.fn_ret_is_opaque_buf;
        let saved_ret_enum_ty = self.fn_ret_enum_ty.clone();
        let saved_in_contract = self.in_contract;
        self.local_names.insert("result".to_string());
        for p in &callee.params {
            self.local_names.insert(p.name.clone());
        }
        let callee_ret_enum: Option<EnumSchema> = resolve_enum_schema(&callee.ret_ty, &self.enums);
        let callee_ret_buf: Option<IntType> = match &callee.ret_ty {
            TypeExpr::Buf(elem) => IntType::from_type_expr(elem),
            _ => None,
        };
        let callee_ret_opaque_buf = matches!(
            &callee.ret_ty,
            TypeExpr::Buf(elem) if matches!(elem.as_ref(), TypeExpr::Named(n) if callee.type_params.iter().any(|tp| tp == n))
        );
        let callee_ret_struct = struct_ret_name(&callee.ret_ty, &self.structs).map(str::to_string);
        let ret_leaves =
            callee_ret_struct.as_ref().and_then(|st| flatten_struct_fields(st, &self.structs)).unwrap_or_default();
        self.fn_ret_int_ty = IntType::from_type_expr(&callee.ret_ty);
        self.fn_ret_is_type_param = matches!(
            &callee.ret_ty,
            TypeExpr::Named(n) if callee.type_params.iter().any(|tp| tp == n)
        );
        self.fn_ret_buf_elem_ty = callee_ret_buf;
        self.fn_ret_is_opaque_buf = callee_ret_opaque_buf;
        self.fn_ret_enum_ty = callee_ret_enum.clone();
        if let Some(ref es) = callee_ret_enum {
            self.register_enum_slot_tys("result", es);
        } else if let Some(et) = callee_ret_buf {
            self.arr_elem_int_tys.insert("result".to_string(), et);
            self.arr_bounds.insert("result".to_string(), et.bounds());
        } else if let Some(st) = &callee_ret_struct {
            self.register_local_struct("result", st);
        }
        self.in_contract = true;
        for p in &callee.params {
            let (pk, eb) = param_domain_info_with_types(&p.ty, &self.structs, &self.enums, &callee.type_params);
            match pk {
                ParamKind::TypeParam(_) => {}
                ParamKind::Enum(schema) => {
                    self.register_enum_var(&p.name, &schema);
                    if p.mode == ParamMode::Inout {
                        self.register_old_enum_slot_tys(&p.name, &schema);
                    }
                }
                ParamKind::Struct(st) => {
                    self.var_struct_tys.insert(p.name.clone(), st.clone());
                    if let Some(sfields) = flatten_struct_fields(&st, &self.structs) {
                        for (path, fkind) in sfields {
                            let fv = struct_path_var(&p.name, &path);
                            let ofv = old_struct_path_var(&p.name, &path);
                            match fkind {
                                LeafFieldKind::Scalar { ty: fit, .. } => {
                                    self.var_int_tys.insert(fv, fit);
                                    if p.mode == ParamMode::Inout {
                                        self.var_int_tys.insert(ofv, fit);
                                    }
                                }
                                LeafFieldKind::Slice { elem_ty, elem_bounds } => {
                                    self.arr_bounds.insert(fv.clone(), elem_bounds.clone());
                                    self.arr_elem_int_tys.insert(fv, elem_ty);
                                    if p.mode == ParamMode::Inout {
                                        self.arr_bounds.insert(ofv.clone(), elem_bounds);
                                        self.arr_elem_int_tys.insert(ofv, elem_ty);
                                    }
                                }
                                LeafFieldKind::Array { len, elem_ty, elem_bounds } => {
                                    self.array_lens.insert(fv.clone(), len);
                                    self.arr_bounds.insert(fv.clone(), elem_bounds.clone());
                                    self.arr_elem_int_tys.insert(fv, elem_ty);
                                    if p.mode == ParamMode::Inout {
                                        self.array_lens.insert(ofv.clone(), len);
                                        self.arr_bounds.insert(ofv.clone(), elem_bounds);
                                        self.arr_elem_int_tys.insert(ofv, elem_ty);
                                    }
                                }
                            }
                        }
                    }
                }
                ParamKind::Scalar { .. } => {
                    if let Some(it) = IntType::from_type_expr(&p.ty) {
                        self.var_int_tys.insert(p.name.clone(), it);
                        if p.mode == ParamMode::Inout {
                            self.var_int_tys.insert(old_var_name(&p.name), it);
                        }
                    }
                }
                ParamKind::Slice | ParamKind::Array(_) => {
                    if let ParamKind::Array(n) = pk {
                        self.array_lens.insert(p.name.clone(), n);
                        if p.mode == ParamMode::Inout {
                            self.array_lens.insert(old_slice_name(&p.name), n);
                        }
                    }
                    if let Some(b) = eb {
                        self.arr_bounds.insert(p.name.clone(), b.clone());
                        if p.mode == ParamMode::Inout {
                            self.arr_bounds.insert(old_slice_name(&p.name), b);
                        }
                    }
                    let elem_it = match &p.ty {
                        TypeExpr::Slice(e) | TypeExpr::Buf(e) | TypeExpr::Array(e, _) => IntType::from_type_expr(e),
                        _ => None,
                    };
                    if let Some(eit) = elem_it {
                        self.arr_elem_int_tys.insert(p.name.clone(), eit);
                        if p.mode == ParamMode::Inout {
                            self.arr_elem_int_tys.insert(old_slice_name(&p.name), eit);
                        }
                    }
                }
            }
        }

        let mut reqs = Vec::new();
        for r in &callee.requires {
            let rf = match self.lift_formula(r) {
                Ok(x) => x,
                Err(m) => {
                    self.local_names = saved_local_names;
        self.var_struct_tys = saved_var_structs;
                    self.var_enum_tys = saved_var_enums;
                    self.var_int_tys = saved_var_int_tys;
                    self.arr_elem_int_tys = saved_arr_elem_tys;
                    self.arr_bounds = saved_arr_bounds;
                    self.array_lens = saved_array_lens;
                    self.fn_ret_int_ty = saved_ret_ty;
                    self.fn_ret_is_type_param = saved_ret_is_tp;
                    self.fn_ret_buf_elem_ty = saved_ret_buf_ty;
                    self.fn_ret_is_opaque_buf = saved_ret_is_opaque_buf;
                    self.fn_ret_enum_ty = saved_ret_enum_ty;
                    self.in_contract = saved_in_contract;
                    return Err((span, m));
                }
            };
            reqs.push(subst_req(rf));
        }

        if self.rec_scc.contains(callee_display_name) {
            let Some(dec_expr) = &callee.decreases else {
                self.local_names = saved_local_names;
        self.var_struct_tys = saved_var_structs;
                self.var_enum_tys = saved_var_enums;
                self.var_int_tys = saved_var_int_tys;
                self.arr_elem_int_tys = saved_arr_elem_tys;
                self.arr_bounds = saved_arr_bounds;
                self.array_lens = saved_array_lens;
                self.fn_ret_int_ty = saved_ret_ty;
                self.fn_ret_is_type_param = saved_ret_is_tp;
                self.fn_ret_buf_elem_ty = saved_ret_buf_ty;
                self.fn_ret_is_opaque_buf = saved_ret_is_opaque_buf;
                self.fn_ret_enum_ty = saved_ret_enum_ty;
                self.in_contract = saved_in_contract;
                return Err((
                    span,
                    format!("recursive call to `{callee_display_name}` without a `decreases` termination measure"),
                ));
            };
            if expr_contains_old(dec_expr) {
                self.local_names = saved_local_names;
        self.var_struct_tys = saved_var_structs;
                self.var_enum_tys = saved_var_enums;
                self.var_int_tys = saved_var_int_tys;
                self.arr_elem_int_tys = saved_arr_elem_tys;
                self.arr_bounds = saved_arr_bounds;
                self.array_lens = saved_array_lens;
                self.fn_ret_int_ty = saved_ret_ty;
                self.fn_ret_is_type_param = saved_ret_is_tp;
                self.fn_ret_buf_elem_ty = saved_ret_buf_ty;
                self.fn_ret_is_opaque_buf = saved_ret_is_opaque_buf;
                self.fn_ret_enum_ty = saved_ret_enum_ty;
                self.in_contract = saved_in_contract;
                return Err((
                    dec_expr.span,
                    format!("`old(...)` is not allowed in `decreases` of `{callee_display_name}`"),
                ));
            }
            let mut dec_safety = Vec::new();
            if let Err(m) = self.collect_arith_safety_typed(dec_expr, None, &mut dec_safety) {
                self.local_names = saved_local_names;
        self.var_struct_tys = saved_var_structs;
                self.var_enum_tys = saved_var_enums;
                self.var_int_tys = saved_var_int_tys;
                self.arr_elem_int_tys = saved_arr_elem_tys;
                self.arr_bounds = saved_arr_bounds;
                self.array_lens = saved_array_lens;
                self.fn_ret_int_ty = saved_ret_ty;
                self.fn_ret_is_type_param = saved_ret_is_tp;
                self.fn_ret_buf_elem_ty = saved_ret_buf_ty;
                self.fn_ret_is_opaque_buf = saved_ret_is_opaque_buf;
                self.fn_ret_enum_ty = saved_ret_enum_ty;
                self.in_contract = saved_in_contract;
                return Err((span, m));
            }
            let dec_t = match self.lift_term(dec_expr) {
                Ok(x) => x,
                Err(m) => {
                    self.local_names = saved_local_names;
        self.var_struct_tys = saved_var_structs;
                    self.var_enum_tys = saved_var_enums;
                    self.var_int_tys = saved_var_int_tys;
                    self.arr_elem_int_tys = saved_arr_elem_tys;
                    self.arr_bounds = saved_arr_bounds;
                    self.array_lens = saved_array_lens;
                    self.fn_ret_int_ty = saved_ret_ty;
                    self.fn_ret_is_type_param = saved_ret_is_tp;
                    self.fn_ret_buf_elem_ty = saved_ret_buf_ty;
                    self.fn_ret_is_opaque_buf = saved_ret_is_opaque_buf;
                    self.fn_ret_enum_ty = saved_ret_enum_ty;
                    self.in_contract = saved_in_contract;
                    return Err((span, m));
                }
            };
            for ds in dec_safety {
                reqs.push(subst_req(ds));
            }
            let callee_dec = subst_req_term(dec_t);
            reqs.push(Formula::Ge(callee_dec.clone(), Term::int(0)));
            reqs.push(Formula::Lt(callee_dec, Term::var(ENTRY_DECREASES_VAR)));
        }

        let res_var = self.fresh_var(&callee.name);
        let res_term = Term::var(&res_var);
        let mut ens = Vec::new();
        if let Some(ref ret_es) = callee_ret_enum {
            ens.extend(enum_domain_axioms(&res_var, ret_es));
        } else if callee_ret_buf.is_some() || callee_ret_opaque_buf {
            ens.push(Formula::Ge(Term::Len(res_var.clone()), Term::int(0)));
            ens.push(Formula::Le(Term::Len(res_var.clone()), Term::int(U64_MAX)));
        } else if let Some(rit) = IntType::from_type_expr(&callee.ret_ty) {
            let (lo, hi) = rit.bounds();
            ens.push(Formula::Ge(res_term.clone(), Term::big(lo)));
            ens.push(Formula::Le(res_term.clone(), Term::big(hi)));
        }
        ens.extend(struct_domain_axioms(&res_var, &ret_leaves));
        for (_, _, post_v, p_it, _) in &inout_scalar_substs {
            if let Some(it) = p_it {
                let (lo, hi) = it.bounds();
                ens.push(Formula::Ge(Term::var(post_v), Term::big(lo)));
                ens.push(Formula::Le(Term::var(post_v), Term::big(hi)));
            }
        }
        ens.extend(inout_enum_axioms);
        for (_, _, post_arr, fixed_len) in &inout_slice_substs {
            if let Some(n) = fixed_len {
                ens.push(Formula::Eq(Term::Len(post_arr.clone()), Term::int(*n as i128)));
            } else {
                // Soundly havoc `Buf`/`Slice` length: only assume `0 <= len <= U64_MAX` unless
                // callee's PROVEN `ensures` explicitly proves `b.len == old(b).len`!
                ens.push(Formula::Ge(Term::Len(post_arr.clone()), Term::int(0)));
                ens.push(Formula::Le(Term::Len(post_arr.clone()), Term::int(U64_MAX)));
            }
        }
        // Only assume `callee.ensures` when callee actually has a checked `proof { ... }` block!
        if callee.proof.is_some() {
            for e in &callee.ensures {
                let ef = match self.lift_formula(e) {
                    Ok(x) => x,
                    Err(m) => {
                        self.local_names = saved_local_names;
        self.var_struct_tys = saved_var_structs;
                        self.var_enum_tys = saved_var_enums;
                        self.var_int_tys = saved_var_int_tys;
                        self.arr_elem_int_tys = saved_arr_elem_tys;
                        self.arr_bounds = saved_arr_bounds;
                        self.array_lens = saved_array_lens;
                        self.fn_ret_int_ty = saved_ret_ty;
                        self.fn_ret_is_type_param = saved_ret_is_tp;
                        self.fn_ret_buf_elem_ty = saved_ret_buf_ty;
                        self.fn_ret_is_opaque_buf = saved_ret_is_opaque_buf;
                        self.fn_ret_enum_ty = saved_ret_enum_ty;
                        self.in_contract = saved_in_contract;
                        return Err((span, m));
                    }
                };
                let se = subst_ens(ef);
                let bound = if let Some(ref ret_es) = callee_ret_enum {
                    subst_enum_var_to_var(se, "result", &res_var, ret_es)
                } else if callee_ret_buf.is_some() || callee_ret_opaque_buf {
                    se.subst_slice("result", &res_var)
                } else if callee_ret_struct.is_some() {
                    subst_struct_var_to_var(se, "result", &res_var, &ret_leaves)
                } else {
                    se.subst("result", &res_term)
                };
                ens.push(bound);
            }
        }
        self.local_names = saved_local_names;
        self.var_struct_tys = saved_var_structs;
        self.var_enum_tys = saved_var_enums;
        self.var_int_tys = saved_var_int_tys;
        self.arr_elem_int_tys = saved_arr_elem_tys;
        self.arr_bounds = saved_arr_bounds;
        self.array_lens = saved_array_lens;
        self.fn_ret_int_ty = saved_ret_ty;
        self.fn_ret_is_type_param = saved_ret_is_tp;
        self.fn_ret_buf_elem_ty = saved_ret_buf_ty;
        self.fn_ret_is_opaque_buf = saved_ret_is_opaque_buf;
        self.fn_ret_enum_ty = saved_ret_enum_ty;
        self.in_contract = saved_in_contract;
        if let Some(et) = callee_ret_buf {
            self.arr_bounds.insert(res_var.clone(), et.bounds());
            self.arr_elem_int_tys.insert(res_var.clone(), et);
        } else if callee_ret_opaque_buf {
            self.opaque_buf_vars.insert(res_var.clone());
        } else if let Some(st) = &callee_ret_struct {
            self.register_local_struct(&res_var, st);
        }

        let mut post_sub = if let Some(tv) = target_var {
            if let Some(ref ret_es) = callee_ret_enum {
                subst_enum_var_to_var(post, tv, &res_var, ret_es)
            } else if callee_ret_buf.is_some() || callee_ret_opaque_buf {
                post.subst_slice(tv, &res_var)
            } else if callee_ret_struct.is_some() {
                subst_struct_var_to_var(post, tv, &res_var, &ret_leaves)
            } else {
                let dst_ty =
                    if tv == "result" { self.fn_ret_int_ty } else { self.var_int_tys.get(tv).copied() };
                let sub = post.subst(tv, &res_term);
                conversion_goal(IntType::from_type_expr(&callee.ret_ty), dst_ty, &res_term, sub)
                    .map_err(|m| (span, m))?
            }
        } else {
            post
        };
        for (_, caller_v, post_v, _, _) in &inout_scalar_substs {
            post_sub = post_sub.subst(caller_v, &Term::var(post_v));
        }
        for (_, arr, post_arr, _) in &inout_slice_substs {
            post_sub = post_sub.subst_slice(arr, post_arr);
        }
        let cont = Formula::implies(Formula::and(ens), post_sub);
        let mut arg_safety = Vec::new();
        for (p, a) in callee.params.iter().zip(args.iter()) {
            if let Some(es) = resolve_enum_schema(&p.ty, &self.enums) {
                if let Some(EnumExprVal::Ctor { schema: cs, vi, payloads }) =
                    self.resolve_enum_expr(&a.expr, Some(&es)).map_err(|m| (a.span, m))?
                {
                    let ptys = &cs.variants[vi].1;
                    for (pe, &pit) in payloads.iter().zip(ptys.iter()) {
                        self.collect_arith_safety_typed(pe, Some(pit), &mut arg_safety)
                            .map_err(|m| (pe.span, m))?;
                    }
                }
            } else {
                let p_it = IntType::from_type_expr(&p.ty);
                self.collect_arith_safety_typed(&a.expr, p_it, &mut arg_safety)
                    .map_err(|m| (a.span, m))?;
            }
        }
        let mut all = arg_safety;
        all.extend(reqs);
        all.push(cont);
        Ok(Formula::and(all))
    }
}
