//! Modular function and method call WP rule (including `inout` scalar/struct/slice framing).

use crate::{BigInt, CmpOp, Formula, Term};
use std::collections::BTreeMap;

use super::analysis::register_local_struct_cp;
use super::ast::{
    AstArg, AstExpr, ENTRY_DECREASES_VAR, FnContract, IntTy, LeafFieldKind, ParamKind,
    ResolvedFieldKind, RetTy, U64_MAX, enum_domain_axioms, enum_domain_axioms_for,
    enum_payload_var, enum_tag_var, expr_contains_old, extract_ast_field_chain,
    flatten_struct_fields, old_enum_payload_var, old_enum_tag_var, old_struct_path_var,
    resolve_field_path_type, struct_domain_axioms, struct_path_var, subst_enum_var_to_var,
    subst_struct_var_to_var,
};
use super::lift::EnumExprVal;
use super::wp::{FnWpCtx, converted_goal};

impl<'a> FnWpCtx<'a> {
    pub(super) fn wp_modular_method_call(&mut self, target: Option<&str>, recv: &AstExpr, callee: &'a FnContract, args: &[AstArg], post: Formula) -> Result<Formula, String> {
        let self_inout = callee.params.first().is_some_and(|(_, _, io)| *io);
        let mut full = Vec::with_capacity(args.len() + 1);
        full.push(AstArg { is_inout: self_inout, expr: recv.clone() });
        full.extend(args.iter().cloned());
        self.wp_modular_call(target, callee, &full, post)
    }

    pub(super) fn wp_modular_call(&mut self, target: Option<&str>, callee: &'a FnContract, args: &[AstArg], post: Formula) -> Result<Formula, String> {
        if args.len() != callee.params.len() { return Err(format!("call arity mismatch for `{}`", callee.short_name)); }
        for (pn, _, _) in &callee.params { super::ast::check_plain_name(pn)?; }
        type IoScalar = (String, String, String, Option<IntTy>, Option<String>);
        let mut scalar_substs: Vec<(String, Term)> = Vec::new();
        let mut io_scalars: Vec<IoScalar> = Vec::new();
        let mut io_enum_axioms: Vec<Formula> = Vec::new();
        let mut slice_substs: Vec<(String, String)> = Vec::new();
        let mut io_slices: Vec<(String, String, String, Option<usize>)> = Vec::new();
        for ((pn, pk, is_io), a) in callee.params.iter().zip(args.iter()) {
            match pk {
                ParamKind::Scalar { ty, .. } => {
                    if *is_io {
                        let caller_v = match &a.expr {
                            AstExpr::Var(v) => v.clone(),
                            AstExpr::Field(_, _) => {
                                let Some((root, path)) = extract_ast_field_chain(&a.expr) else {
                                    return Err(format!("`inout` scalar call arg `{pn}` must be a variable or struct field"));
                                };
                                let Some(st) = self.lctx.var_struct_tys.get(&root) else {
                                    return Err(format!("unknown struct `{root}` in `inout` call arg `{pn}`"));
                                };
                                if !matches!(resolve_field_path_type(st, &path, self.lctx.structs), Some(ResolvedFieldKind::Scalar(_))) {
                                    return Err(format!("`inout` scalar call arg `{pn}` must be a scalar struct field"));
                                }
                                struct_path_var(&root, &path)
                            }
                            _ => return Err(format!("`inout` scalar call arg `{pn}` must be a variable or struct field")),
                        };
                        let post_v = self.fresh_var(&caller_v);
                        io_scalars.push((pn.clone(), caller_v, post_v, Some(*ty), Some(format!("__old_{pn}"))));
                    } else {
                        scalar_substs.push((pn.clone(), self.lctx.lift_term(&a.expr)?));
                    }
                }
                ParamKind::TypeParam(_) => {
                    if *is_io {
                        let AstExpr::Var(caller_v) = &a.expr else {
                            return Err(format!("`inout` generic call arg `{pn}` must be a variable"));
                        };
                        let post_v = self.fresh_var(caller_v);
                        io_scalars.push((pn.clone(), caller_v.clone(), post_v, None, Some(format!("__old_{pn}"))));
                    } else {
                        scalar_substs.push((pn.clone(), self.lctx.lift_term(&a.expr)?));
                    }
                }
                ParamKind::Enum(schema) => {
                    if *is_io {
                        let AstExpr::Var(caller_e) = &a.expr else { return Err(format!("`inout` enum call arg `{pn}` must be a variable")); };
                        let post_tag = self.fresh_var(&enum_tag_var(caller_e));
                        io_scalars.push((enum_tag_var(pn), enum_tag_var(caller_e), post_tag.clone(), None, Some(old_enum_tag_var(pn))));
                        let mut post_payloads: Vec<Vec<String>> = Vec::with_capacity(schema.variants.len());
                        for (vi, (_, ptys)) in schema.variants.iter().enumerate() {
                            let mut vps = Vec::with_capacity(ptys.len());
                            for pi in 0..ptys.len() {
                                let cpv = enum_payload_var(caller_e, vi, pi);
                                let ppv = self.fresh_var(&cpv);
                                io_scalars.push((enum_payload_var(pn, vi, pi), cpv, ppv.clone(), None, Some(old_enum_payload_var(pn, vi, pi))));
                                vps.push(ppv);
                            }
                            post_payloads.push(vps);
                        }
                        io_enum_axioms.extend(enum_domain_axioms_for(&post_tag, |vi, pi| post_payloads[vi][pi].clone(), schema));
                    } else {
                        let ev = self.lctx.resolve_enum_expr(&a.expr, Some(schema))?
                            .ok_or_else(|| format!("enum call arg `{pn}` must be an enum variable or constructor"))?;
                        match ev {
                            EnumExprVal::Var { name: caller_e, is_old, .. } => {
                                let ct = if is_old { old_enum_tag_var(&caller_e) } else { enum_tag_var(&caller_e) };
                                scalar_substs.push((enum_tag_var(pn), Term::Var(ct)));
                                for (vi, (_, ptys)) in schema.variants.iter().enumerate() {
                                    for pi in 0..ptys.len() {
                                        let cp = if is_old { old_enum_payload_var(&caller_e, vi, pi) } else { enum_payload_var(&caller_e, vi, pi) };
                                        scalar_substs.push((enum_payload_var(pn, vi, pi), Term::Var(cp)));
                                    }
                                }
                            }
                            EnumExprVal::Ctor { vi, payloads, .. } => {
                                scalar_substs.push((enum_tag_var(pn), Term::Int(BigInt::from_i128(vi as i128))));
                                for (vj, (_, ptys)) in schema.variants.iter().enumerate() {
                                    if vj == vi {
                                        for (pi, pe) in payloads.iter().enumerate() {
                                            let pt = self.lctx.lift_term(pe)?;
                                            scalar_substs.push((enum_payload_var(pn, vj, pi), pt));
                                        }
                                    } else {
                                        for pi in 0..ptys.len() {
                                            let pt = Term::Var(self.fresh_var("__enum_unused"));
                                            scalar_substs.push((enum_payload_var(pn, vj, pi), pt));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                ParamKind::Struct(st) => {
                    let leaves = flatten_struct_fields(st, self.lctx.structs)
                        .ok_or_else(|| format!("unknown or unsupported struct `{st}`"))?;
                    let Some((caller_prefix, _)) = self.lctx.resolve_struct_expr(&a.expr) else {
                        return Err(format!("struct call arg `{pn}` must be a struct variable or field path"));
                    };
                    if *is_io {
                        for (path, fkind) in leaves {
                            let pfv = struct_path_var(pn, &path);
                            let opfv = old_struct_path_var(pn, &path);
                            let cfv = struct_path_var(&caller_prefix, &path);
                            match fkind {
                                LeafFieldKind::Scalar { ty: fit, .. } => {
                                    let post_fv = self.fresh_var(&cfv);
                                    io_scalars.push((pfv, cfv, post_fv, Some(fit), Some(opfv)));
                                }
                                LeafFieldKind::Slice(et) => {
                                    let post_arr = self.fresh_var(&cfv);
                                    self.arr_bounds.insert(post_arr.clone(), et.bounds());
                                    self.lctx.arr_elem_tys.insert(post_arr.clone(), et);
                                    io_slices.push((pfv, cfv, post_arr, None));
                                }
                                LeafFieldKind::Array(n, et) => {
                                    let post_arr = self.fresh_var(&cfv);
                                    self.arr_bounds.insert(post_arr.clone(), et.bounds());
                                    self.lctx.arr_elem_tys.insert(post_arr.clone(), et);
                                    self.lctx.arr_lens.insert(post_arr.clone(), n);
                                    io_slices.push((pfv, cfv, post_arr, Some(n)));
                                }
                            }
                        }
                    } else {
                        for (path, fkind) in leaves {
                            let pfv = struct_path_var(pn, &path);
                            let cfv = struct_path_var(&caller_prefix, &path);
                            match fkind {
                                LeafFieldKind::Scalar { .. } => scalar_substs.push((pfv, Term::Var(cfv))),
                                LeafFieldKind::Slice(_) | LeafFieldKind::Array(_, _) => slice_substs.push((pfv, cfv)),
                            }
                        }
                    }
                }
                ParamKind::Slice(_) | ParamKind::Array(_, _) | ParamKind::OpaqueSlice(_) | ParamKind::OpaqueBuf(_) | ParamKind::OpaqueArray(_, _) => {
                    let arr = self.lctx.resolve_slice_var(&a.expr).ok_or_else(|| format!("slice/array call arg `{pn}` must be a variable or struct field"))?;
                    if *is_io {
                        let post_arr = self.fresh_var(&arr);
                        if let Some(b) = self.arr_bounds.get(&arr).cloned() { self.arr_bounds.insert(post_arr.clone(), b); }
                        if let Some(&et) = self.lctx.arr_elem_tys.get(&arr) { self.lctx.arr_elem_tys.insert(post_arr.clone(), et); }
                        if self.lctx.opaque_buf_vars.contains(&arr) { self.lctx.opaque_buf_vars.insert(post_arr.clone()); }
                        let fixed_len = match pk {
                            ParamKind::Array(n, _) | ParamKind::OpaqueArray(n, _) => { self.lctx.arr_lens.insert(post_arr.clone(), *n); Some(*n) }
                            _ => None,
                        };
                        io_slices.push((pn.clone(), arr, post_arr, fixed_len));
                    } else {
                        slice_substs.push((pn.clone(), arr));
                    }
                }
            }
        }
        let scalar_tmps: Vec<(String, String, Term)> = scalar_substs.into_iter().map(|(p, av)| { let t = self.fresh_var(&format!("__arg_{p}")); (p, t, av) }).collect();
        let ios_tmps: Vec<(String, String, String, String, String, Option<String>)> = io_scalars.iter().map(|(p, cv, pv, _, op)| {
            let to = self.fresh_var(&format!("__ios_old_{p}"));
            let tc = self.fresh_var(&format!("__ios_cur_{p}"));
            (p.clone(), to, tc, cv.clone(), pv.clone(), op.clone())
        }).collect();
        let slice_tmps: Vec<(String, String, String)> = slice_substs.into_iter().map(|(p, arr)| { let t = self.fresh_var(&format!("__sarg_{p}")); (p, t, arr) }).collect();
        let io_tmps: Vec<(String, String, String, String, String)> = io_slices.iter().map(|(p, arr, parr, _)| {
            let to = self.fresh_var(&format!("__io_old_{p}"));
            let tc = self.fresh_var(&format!("__io_cur_{p}"));
            (p.clone(), to, tc, arr.clone(), parr.clone())
        }).collect();

        let subst_req = |mut f: Formula| -> Formula {
            for (p, t, _) in &scalar_tmps { f = f.subst(p, &Term::Var(t.clone())); }
            for (p, _, tc, _, _, _) in &ios_tmps { f = f.subst(p, &Term::Var(tc.clone())); }
            for (p, t, _) in &slice_tmps { f = f.subst_slice(p, t); }
            for (p, _, tc, _, _) in &io_tmps { f = f.subst_slice(p, tc); }
            for (_, t, av) in &scalar_tmps { f = f.subst(t, av); }
            for (_, _, tc, cv, _, _) in &ios_tmps { f = f.subst(tc, &Term::Var(cv.clone())); }
            for (_, t, arr) in &slice_tmps { f = f.subst_slice(t, arr); }
            for (_, _, tc, arr, _) in &io_tmps { f = f.subst_slice(tc, arr); }
            f
        };
        let subst_req_term = |mut t: Term| -> Term {
            for (p, tmp, _) in &scalar_tmps { t = t.subst(p, &Term::Var(tmp.clone())); }
            for (p, _, tc, _, _, _) in &ios_tmps { t = t.subst(p, &Term::Var(tc.clone())); }
            for (p, tmp, _) in &slice_tmps { t = t.subst_slice(p, tmp); }
            for (p, _, tc, _, _) in &io_tmps { t = t.subst_slice(p, tc); }
            for (_, tmp, av) in &scalar_tmps { t = t.subst(tmp, av); }
            for (_, _, tc, cv, _, _) in &ios_tmps { t = t.subst(tc, &Term::Var(cv.clone())); }
            for (_, tmp, arr) in &slice_tmps { t = t.subst_slice(tmp, arr); }
            for (_, _, tc, arr, _) in &io_tmps { t = t.subst_slice(tc, arr); }
            t
        };
        let subst_ens = |mut f: Formula| -> Formula {
            for (p, t, _) in &scalar_tmps { f = f.subst(p, &Term::Var(t.clone())); }
            for (p, to, tc, _, _, op) in &ios_tmps {
                if let Some(op) = op { f = f.subst(op, &Term::Var(to.clone())); }
                f = f.subst(p, &Term::Var(tc.clone()));
            }
            for (p, t, _) in &slice_tmps { f = f.subst_slice(p, t); }
            for (p, to, tc, _, _) in &io_tmps {
                f = f.subst_slice(&format!("__old_{p}"), to);
                f = f.subst_slice(p, tc);
            }
            for (_, t, av) in &scalar_tmps { f = f.subst(t, av); }
            for (_, to, tc, cv, pv, _) in &ios_tmps {
                f = f.subst(to, &Term::Var(cv.clone()));
                f = f.subst(tc, &Term::Var(pv.clone()));
            }
            for (_, t, arr) in &slice_tmps { f = f.subst_slice(t, arr); }
            for (_, to, tc, arr, parr) in &io_tmps {
                f = f.subst_slice(to, arr);
                f = f.subst_slice(tc, parr);
            }
            f
        };

        let saved_ln = std::mem::take(&mut self.lctx.local_names);
        let saved_vs = std::mem::take(&mut self.lctx.var_struct_tys);
        let saved_ve = std::mem::take(&mut self.lctx.var_enum_tys);
        let saved_vt = std::mem::take(&mut self.lctx.var_tys);
        let saved_aet = std::mem::take(&mut self.lctx.arr_elem_tys);
        let saved_al = std::mem::take(&mut self.lctx.arr_lens);
        let saved_ret = self.lctx.ret_ty.clone();
        let saved_ic = self.lctx.in_contract;
        self.lctx.local_names.insert("result".to_string());
        for (pn, _, _) in &callee.params {
            self.lctx.local_names.insert(pn.clone());
        }
        self.lctx.ret_ty = callee.ret_ty.clone();
        if let RetTy::Enum(ref es) = callee.ret_ty {
            self.lctx.register_enum_slot_tys("result", es);
        } else if let RetTy::Buf(et) = callee.ret_ty {
            self.lctx.arr_elem_tys.insert("result".to_string(), et);
        } else if let RetTy::Struct(ref st) = callee.ret_ty {
            register_local_struct_cp("result", st, &mut self.lctx, &mut BTreeMap::new());
        } else if matches!(callee.ret_ty, RetTy::OpaqueBuf(_)) {
            self.lctx.opaque_buf_vars.insert("result".to_string());
        }
        self.lctx.in_contract = true;
        for (pn, pk, is_io) in &callee.params {
            match pk {
                ParamKind::Enum(es) => {
                    self.lctx.register_enum_var(pn, es);
                    if *is_io { self.lctx.register_old_enum_slot_tys(pn, es); }
                }
                ParamKind::Struct(st) => {
                    self.lctx.var_struct_tys.insert(pn.clone(), st.clone());
                    if let Some(leaves) = flatten_struct_fields(st, self.lctx.structs) {
                        for (path, fkind) in leaves {
                            let fv = struct_path_var(pn, &path);
                            let ofv = old_struct_path_var(pn, &path);
                            match fkind {
                                LeafFieldKind::Scalar { ty: fit, .. } => {
                                    self.lctx.var_tys.insert(fv, fit);
                                    if *is_io { self.lctx.var_tys.insert(ofv, fit); }
                                }
                                LeafFieldKind::Slice(et) => {
                                    self.lctx.arr_elem_tys.insert(fv, et);
                                    if *is_io { self.lctx.arr_elem_tys.insert(ofv, et); }
                                }
                                LeafFieldKind::Array(n, et) => {
                                    self.lctx.arr_lens.insert(fv.clone(), n);
                                    self.lctx.arr_elem_tys.insert(fv, et);
                                    if *is_io {
                                        self.lctx.arr_lens.insert(ofv.clone(), n);
                                        self.lctx.arr_elem_tys.insert(ofv, et);
                                    }
                                }
                            }
                        }
                    }
                }
                ParamKind::Scalar { ty, .. } => {
                    self.lctx.var_tys.insert(pn.clone(), *ty);
                    if *is_io { self.lctx.var_tys.insert(format!("__old_{pn}"), *ty); }
                }
                ParamKind::Slice(et) => {
                    self.lctx.arr_elem_tys.insert(pn.clone(), *et);
                    if *is_io { self.lctx.arr_elem_tys.insert(format!("__old_{pn}"), *et); }
                }
                ParamKind::Array(n, et) => {
                    self.lctx.arr_lens.insert(pn.clone(), *n);
                    self.lctx.arr_elem_tys.insert(pn.clone(), *et);
                    if *is_io {
                        let oa = format!("__old_{pn}");
                        self.lctx.arr_lens.insert(oa.clone(), *n);
                        self.lctx.arr_elem_tys.insert(oa, *et);
                    }
                }
                ParamKind::TypeParam(_) | ParamKind::OpaqueSlice(_) | ParamKind::OpaqueBuf(_) => {}
                ParamKind::OpaqueArray(n, _) => {
                    self.lctx.arr_lens.insert(pn.clone(), *n);
                    if *is_io {
                        self.lctx.arr_lens.insert(format!("__old_{pn}"), *n);
                    }
                }
            }
        }
        let mut reqs = Vec::new();
        for r in &callee.requires {
            match self.lctx.lift_formula(r) {
                Ok(rf) => reqs.push(subst_req(rf)),
                Err(m) => {
                    self.lctx.local_names = saved_ln;
        self.lctx.var_struct_tys = saved_vs;
                    self.lctx.var_enum_tys = saved_ve;
                    self.lctx.var_tys = saved_vt;
                    self.lctx.arr_elem_tys = saved_aet;
                    self.lctx.arr_lens = saved_al;
                    self.lctx.ret_ty = saved_ret;
                    self.lctx.in_contract = saved_ic;
                    return Err(m);
                }
            }
        }
        if self.rec_scc.contains(&callee.display_name) {
            let Some(dec_e) = &callee.decreases else {
                self.lctx.local_names = saved_ln;
        self.lctx.var_struct_tys = saved_vs;
                self.lctx.var_enum_tys = saved_ve;
                self.lctx.var_tys = saved_vt;
                self.lctx.arr_elem_tys = saved_aet;
                self.lctx.arr_lens = saved_al;
                self.lctx.ret_ty = saved_ret;
                self.lctx.in_contract = saved_ic;
                return Err(format!("recursive call to `{}` without `decreases`", callee.display_name));
            };
            if expr_contains_old(dec_e) {
                self.lctx.local_names = saved_ln;
        self.lctx.var_struct_tys = saved_vs;
                self.lctx.var_enum_tys = saved_ve;
                self.lctx.var_tys = saved_vt;
                self.lctx.arr_elem_tys = saved_aet;
                self.lctx.arr_lens = saved_al;
                self.lctx.ret_ty = saved_ret;
                self.lctx.in_contract = saved_ic;
                return Err(format!("`old(...)` is not allowed in `decreases` of `{}`", callee.display_name));
            }
            let mut dec_safety = Vec::new();
            if let Err(m) = self.lctx.collect_arith_safety(dec_e, None, &mut dec_safety) {
                self.lctx.local_names = saved_ln;
        self.lctx.var_struct_tys = saved_vs;
                self.lctx.var_enum_tys = saved_ve;
                self.lctx.var_tys = saved_vt;
                self.lctx.arr_elem_tys = saved_aet;
                self.lctx.arr_lens = saved_al;
                self.lctx.ret_ty = saved_ret;
                self.lctx.in_contract = saved_ic;
                return Err(m);
            }
            let dec_t = match self.lctx.lift_term(dec_e) {
                Ok(t) => t,
                Err(m) => {
                    self.lctx.local_names = saved_ln;
        self.lctx.var_struct_tys = saved_vs;
                    self.lctx.var_enum_tys = saved_ve;
                    self.lctx.var_tys = saved_vt;
                    self.lctx.arr_elem_tys = saved_aet;
                    self.lctx.arr_lens = saved_al;
                    self.lctx.ret_ty = saved_ret;
                    self.lctx.in_contract = saved_ic;
                    return Err(m);
                }
            };
            for ds in dec_safety {
                reqs.push(subst_req(ds));
            }
            let callee_dec = subst_req_term(dec_t);
            reqs.push(Formula::Cmp(CmpOp::Ge, callee_dec.clone(), Term::Int(BigInt::zero())));
            reqs.push(Formula::Cmp(CmpOp::Lt, callee_dec, Term::Var(ENTRY_DECREASES_VAR.to_string())));
        }
        let res_var = self.fresh_var(&callee.short_name);
        let res_term = Term::Var(res_var.clone());
        let ret_leaves = callee.ret_ty.as_struct().and_then(|st| flatten_struct_fields(st, self.lctx.structs)).unwrap_or_default();
        let mut ens = Vec::new();
        match &callee.ret_ty {
            RetTy::Enum(ret_es) => ens.extend(enum_domain_axioms(&res_var, ret_es)),
            RetTy::Struct(_) => ens.extend(struct_domain_axioms(&res_var, &ret_leaves)),
            RetTy::Buf(_) | RetTy::OpaqueBuf(_) => {
                ens.push(Formula::Cmp(CmpOp::Ge, Term::Len(res_var.clone()), Term::Int(BigInt::zero())));
                ens.push(Formula::Cmp(CmpOp::Le, Term::Len(res_var.clone()), Term::Int(BigInt::from_i128(U64_MAX))));
            }
            RetTy::Scalar(rit) => {
                let (lo, hi) = rit.bounds();
                ens.push(Formula::Cmp(CmpOp::Ge, res_term.clone(), Term::Int(lo)));
                ens.push(Formula::Cmp(CmpOp::Le, res_term.clone(), Term::Int(hi)));
            }
            RetTy::Void | RetTy::TypeParam(_) => {}
        }
        for (_, _, pv, p_it, _) in &io_scalars {
            if let Some(it) = p_it {
                let (lo, hi) = it.bounds();
                ens.push(Formula::Cmp(CmpOp::Ge, Term::Var(pv.clone()), Term::Int(lo)));
                ens.push(Formula::Cmp(CmpOp::Le, Term::Var(pv.clone()), Term::Int(hi)));
            }
        }
        ens.extend(io_enum_axioms);
        for (_, _, parr, flen) in &io_slices {
            if let Some(n) = flen {
                ens.push(Formula::Cmp(CmpOp::Eq, Term::Len(parr.clone()), Term::Int(BigInt::from_i128(*n as i128))));
            } else {
                ens.push(Formula::Cmp(CmpOp::Ge, Term::Len(parr.clone()), Term::Int(BigInt::zero())));
                ens.push(Formula::Cmp(CmpOp::Le, Term::Len(parr.clone()), Term::Int(BigInt::from_i128(U64_MAX))));
            }
        }
        if callee.has_proof {
            for e in &callee.ensures {
                match self.lctx.lift_formula(e) {
                    Ok(ef) => {
                        let se = subst_ens(ef);
                        let bound = if let RetTy::Enum(ref ret_es) = callee.ret_ty {
                            subst_enum_var_to_var(se, "result", &res_var, ret_es)
                        } else if callee.ret_ty.is_buf() {
                            se.subst_slice("result", &res_var)
                        } else if callee.ret_ty.as_struct().is_some() {
                            subst_struct_var_to_var(se, "result", &res_var, &ret_leaves)
                        } else {
                            se.subst("result", &res_term)
                        };
                        ens.push(bound);
                    }
                    Err(m) => {
                        self.lctx.local_names = saved_ln;
        self.lctx.var_struct_tys = saved_vs;
                        self.lctx.var_enum_tys = saved_ve;
                        self.lctx.var_tys = saved_vt;
                        self.lctx.arr_elem_tys = saved_aet;
                        self.lctx.arr_lens = saved_al;
                        self.lctx.ret_ty = saved_ret;
                        self.lctx.in_contract = saved_ic;
                        return Err(m);
                    }
                }
            }
        }
        self.lctx.local_names = saved_ln;
        self.lctx.var_struct_tys = saved_vs;
        self.lctx.var_enum_tys = saved_ve;
        self.lctx.var_tys = saved_vt;
        self.lctx.arr_elem_tys = saved_aet;
        self.lctx.arr_lens = saved_al;
        self.lctx.ret_ty = saved_ret;
        self.lctx.in_contract = saved_ic;
        if let RetTy::Buf(et) = callee.ret_ty {
            self.arr_bounds.insert(res_var.clone(), et.bounds());
            self.lctx.arr_elem_tys.insert(res_var.clone(), et);
        } else if matches!(callee.ret_ty, RetTy::OpaqueBuf(_)) {
            self.lctx.opaque_buf_vars.insert(res_var.clone());
        } else if let RetTy::Struct(ref st) = callee.ret_ty {
            register_local_struct_cp(&res_var, st, &mut self.lctx, &mut self.arr_bounds);
        }

        let mut post_sub = if let Some(tv) = target {
            if let RetTy::Enum(ref ret_es) = callee.ret_ty {
                subst_enum_var_to_var(post, tv, &res_var, ret_es)
            } else if callee.ret_ty.is_buf() {
                post.subst_slice(tv, &res_var)
            } else if callee.ret_ty.as_struct().is_some() {
                subst_struct_var_to_var(post, tv, &res_var, &ret_leaves)
            } else {
                let dst_ty = if tv == "result" { self.lctx.ret_ty.as_int() } else { self.lctx.var_tys.get(tv).copied() };
                converted_goal(callee.ret_ty.as_int(), dst_ty, &res_term, post.subst(tv, &res_term))?
            }
        } else { post };
        for (_, cv, pv, _, _) in &io_scalars { post_sub = post_sub.subst(cv, &Term::Var(pv.clone())); }
        for (_, arr, parr, _) in &io_slices { post_sub = post_sub.subst_slice(arr, parr); }
        let cont = Formula::Implies(Box::new(Formula::and_f(ens)), Box::new(post_sub));
        let mut all = Vec::new();
        for ((_, pk, _), a) in callee.params.iter().zip(args.iter()) {
            if let ParamKind::Enum(es) = pk {
                if let Some(EnumExprVal::Ctor { schema: cs, vi, payloads }) = self.lctx.resolve_enum_expr(&a.expr, Some(es))? {
                    let ptys = &cs.variants[vi].1;
                    for (pe, &pit) in payloads.iter().zip(ptys.iter()) {
                        self.lctx.collect_arith_safety(pe, Some(pit), &mut all)?;
                    }
                }
            } else {
                let p_it = match pk { ParamKind::Scalar { ty, .. } => Some(*ty), _ => None };
                self.lctx.collect_arith_safety(&a.expr, p_it, &mut all)?;
            }
        }
        all.extend(reqs);
        all.push(cont);
        Ok(Formula::and_f(all))
    }
}
