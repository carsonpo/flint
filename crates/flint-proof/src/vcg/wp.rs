use super::explain::Why;
use super::lift::{EnumExprVal, struct_leaf_expr};
use super::safety::value_arms;
use super::simd::SimdEnvSnapshot;
use super::types::{
    EnumSchema, PayTy, IntType, LeafFieldKind, LoopWpFrame, ResolvedFieldKind, U64_MAX, VcgContext, conversion_goal,
    enum_domain_axioms, enum_domain_axioms_for, enum_tag_var, extract_field_path,
    flatten_struct_fields, old_enum_tag_var, parse_buf_ctor,
    new_value_var,
    parse_opaque_buf_ctor, resolve_field_path_type, struct_field_var, struct_path_var,
    subst_enum_var_to_ctor, subst_enum_var_to_var, subst_struct_var_to_var,
};
use crate::logic::{Formula, Term};
use crate::LoopCertSummary;
use flint_core::Span;
use flint_syntax::*;
use std::collections::{BTreeMap, BTreeSet};

fn mark_struct_leaves_modified(
    prefix: &str,
    st_name: &str,
    structs: &BTreeMap<String, &StructDecl>,
    mod_vars: &mut BTreeSet<String>,
    mod_arrays: &mut BTreeSet<String>,
    mod_arrays_by_call: &mut BTreeSet<String>,
) {
    if let Some(fs) = flatten_struct_fields(st_name, structs) {
        for (path, fkind) in fs {
            let fv = struct_path_var(prefix, &path);
            match fkind {
                LeafFieldKind::Scalar { .. } => {
                    mod_vars.insert(fv);
                }
                LeafFieldKind::Slice { .. } | LeafFieldKind::Array { .. } => {
                    mod_arrays.insert(fv.clone());
                    mod_arrays_by_call.insert(fv);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn mark_field_path_modified(
    root: &str,
    path: &[String],
    structs: &BTreeMap<String, &StructDecl>,
    var_struct_tys: &BTreeMap<String, String>,
    by_call: bool,
    mod_vars: &mut BTreeSet<String>,
    mod_arrays: &mut BTreeSet<String>,
    mod_arrays_by_call: &mut BTreeSet<String>,
) {
    let fv = struct_path_var(root, path);
    if let Some(st) = var_struct_tys.get(root) {
        if let Some(kind) = resolve_field_path_type(st, path, structs) {
            match kind {
                ResolvedFieldKind::Scalar(_) => {
                    mod_vars.insert(fv);
                }
                ResolvedFieldKind::Slice | ResolvedFieldKind::Array => {
                    mod_arrays.insert(fv.clone());
                    if by_call {
                        mod_arrays_by_call.insert(fv);
                    }
                }
                ResolvedFieldKind::Struct(sub_st) => {
                    mark_struct_leaves_modified(&fv, &sub_st, structs, mod_vars, mod_arrays, mod_arrays_by_call);
                }
            }
            return;
        }
    }
    mod_vars.insert(fv);
}

type MatchScrutineeInfo = (Option<EnumExprVal>, Option<Term>, Vec<Formula>);

#[derive(Clone)]
enum AssignTarget<'t> {
    Array(&'t str),
    None,
    Scalar(&'t str, Option<IntType>),
    Struct(&'t str, String),
    Enum(&'t str, EnumSchema),
    Buf(&'t str, Option<IntType>),
}

enum PatBindVal {
    Scalar(Term),
    EnumVar { src: String, is_old: bool, schema: EnumSchema },
    EnumCtor { schema: EnumSchema, vi: usize, payloads: Vec<Term> },
    /// The names of the fields of a struct and their values.
    Struct(Vec<(String, Term)>),
}

fn apply_pat_binds(mut f: Formula, binds: &[(String, PatBindVal)]) -> Formula {
    for (name, bv) in binds {
        match bv {
            PatBindVal::Scalar(t) => {
                f = f.subst(name, t);
            }
            PatBindVal::EnumVar { src, is_old, schema } => {
                if *is_old {
                    f = f.subst(&enum_tag_var(name), &Term::var(old_enum_tag_var(src)));
                    for (vi, (_, ptys)) in schema.variants.iter().enumerate() {
                        for pi in 0..ptys.len() {
                            f = f.subst(
                                &schema.slot_var(name, vi, pi),
                                &Term::var(schema.old_slot_var(src, vi, pi)),
                            );
                        }
                    }
                } else {
                    f = subst_enum_var_to_var(f, name, src, schema);
                }
            }
            PatBindVal::EnumCtor { schema, vi, payloads } => {
                f = subst_enum_var_to_ctor(f, name, schema, *vi, payloads);
            }
            PatBindVal::Struct(fields) => {
                for (field, t) in fields {
                    f = f.subst(field, t);
                }
            }
        }
    }
    f
}

pub(super) fn collect_modified(
    blk: &Block,
    structs: &BTreeMap<String, &StructDecl>,
    methods: &BTreeMap<(String, String), &FnDecl>,
    var_struct_tys: &BTreeMap<String, String>,
    mod_vars: &mut BTreeSet<String>,
    mod_arrays: &mut BTreeSet<String>,
    mod_arrays_by_call: &mut BTreeSet<String>,
) {
    for s in &blk.stmts {
        match s {
            Stmt::Let { init, .. } => {
                collect_modified_expr(init, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
            }
            Stmt::Assign { target: LValue::Var(name, _), value, .. } => {
                mod_vars.insert(name.clone());
                if let Some(st) = var_struct_tys.get(name) {
                    mark_struct_leaves_modified(name, st, structs, mod_vars, mod_arrays, mod_arrays_by_call);
                } else {
                    // If `name` is an array or a slice, its contents and its length change.
                    mod_arrays.insert(name.clone());
                    mod_arrays_by_call.insert(name.clone());
                }
                collect_modified_expr(value, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
            }
            Stmt::Assign { target: LValue::Field { base, field, .. }, value, .. } => {
                mark_field_path_modified(
                    base,
                    std::slice::from_ref(field),
                    structs,
                    var_struct_tys,
                    true,
                    mod_vars,
                    mod_arrays,
                    mod_arrays_by_call,
                );
                collect_modified_expr(value, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
            }
            Stmt::Assign { target: LValue::Index { base, index, .. }, value, .. } => {
                mod_arrays.insert(base.clone());
                collect_modified_expr(index, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
                collect_modified_expr(value, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
            }
            Stmt::Assign { target: LValue::FieldIndex { base, field, index, .. }, value, .. } => {
                mod_arrays.insert(struct_field_var(base, field));
                collect_modified_expr(index, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
                collect_modified_expr(value, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
            }
            Stmt::Assign { target: LValue::Place(place, _), value, .. } => {
                if let Some((root, path)) = extract_field_path(place) {
                    if !path.is_empty() {
                        mark_field_path_modified(
                            &root,
                            &path,
                            structs,
                            var_struct_tys,
                            true,
                            mod_vars,
                            mod_arrays,
                            mod_arrays_by_call,
                        );
                    }
                } else if let ExprKind::Index { base, index } = &place.kind {
                    if let Some((root, path)) = extract_field_path(base) {
                        if !path.is_empty() {
                            mod_arrays.insert(struct_path_var(&root, &path));
                        } else {
                            mod_arrays.insert(root);
                        }
                    }
                    collect_modified_expr(index, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
                }
                collect_modified_expr(value, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
            }
            Stmt::Return { value: Some(v), .. } => {
                collect_modified_expr(v, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
            }
            Stmt::While { body, .. } | Stmt::ForRange { body, .. } | Stmt::Provide { body, .. } => {
                collect_modified(body, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
            }
            Stmt::If { cond, then_blk, else_blk, .. } => {
                collect_modified_expr(cond, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
                collect_modified(then_blk, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
                if let Some(eb) = else_blk {
                    collect_modified(eb, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
                }
            }
            Stmt::IfLet { scrutinee, then_blk, else_blk, .. } => {
                collect_modified_expr(scrutinee, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
                collect_modified(then_blk, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
                if let Some(eb) = else_blk {
                    collect_modified(eb, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
                }
            }
            Stmt::Expr { expr, .. } => {
                collect_modified_expr(expr, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
            }
            _ => {}
        }
    }
    if let Some(tail) = &blk.tail {
        collect_modified_expr(tail, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
    }
}

pub(super) fn mark_inout_arg_modified(
    expr: &Expr,
    structs: &BTreeMap<String, &StructDecl>,
    var_struct_tys: &BTreeMap<String, String>,
    mod_vars: &mut BTreeSet<String>,
    mod_arrays: &mut BTreeSet<String>,
    mod_arrays_by_call: &mut BTreeSet<String>,
) {
    match &expr.kind {
        ExprKind::Var(n) => {
            if let Some(st) = var_struct_tys.get(n) {
                if flatten_struct_fields(st, structs).is_some() {
                    mark_struct_leaves_modified(n, st, structs, mod_vars, mod_arrays, mod_arrays_by_call);
                    return;
                }
            }
            mod_arrays.insert(n.clone());
            mod_arrays_by_call.insert(n.clone());
            mod_vars.insert(n.clone());
        }
        ExprKind::Field { .. } => {
            if let Some((root, path)) = extract_field_path(expr) {
                if !path.is_empty() {
                    mark_field_path_modified(
                        &root,
                        &path,
                        structs,
                        var_struct_tys,
                        true,
                        mod_vars,
                        mod_arrays,
                        mod_arrays_by_call,
                    );
                }
            }
        }
        _ => {}
    }
}

pub(super) fn collect_modified_expr(
    expr: &Expr,
    structs: &BTreeMap<String, &StructDecl>,
    methods: &BTreeMap<(String, String), &FnDecl>,
    var_struct_tys: &BTreeMap<String, String>,
    mod_vars: &mut BTreeSet<String>,
    mod_arrays: &mut BTreeSet<String>,
    mod_arrays_by_call: &mut BTreeSet<String>,
) {
    match &expr.kind {
        ExprKind::If { cond, then_blk, else_blk } => {
            collect_modified_expr(cond, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
            collect_modified(then_blk, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
            if let Some(eb) = else_blk {
                collect_modified(eb, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
            }
        }
        ExprKind::IfLet { scrutinee, then_blk, else_blk, .. } => {
            collect_modified_expr(scrutinee, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
            collect_modified(then_blk, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
            if let Some(eb) = else_blk {
                collect_modified(eb, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_modified_expr(scrutinee, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
            for arm in arms {
                if let Some(g) = &arm.guard {
                    collect_modified_expr(g, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
                }
                collect_modified_expr(&arm.body, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
            }
        }
        ExprKind::EnumLit { payloads, .. } => {
            for pe in payloads {
                collect_modified_expr(pe, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
            }
        }
        ExprKind::Block(inner) => {
            collect_modified(inner, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
        }
        ExprKind::Call { args, .. } => {
            for a in args {
                if a.mode == ArgMode::Inout {
                    mark_inout_arg_modified(&a.expr, structs, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
                }
                collect_modified_expr(&a.expr, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
            }
        }
        ExprKind::MethodCall { receiver, method, args, .. } => {
            if matches!(method.as_str(), "push" | "pop") {
                if let Some((root, path)) = extract_field_path(receiver) {
                    if path.is_empty() {
                        mod_arrays.insert(root.clone());
                        mod_arrays_by_call.insert(root);
                    } else {
                        mark_field_path_modified(
                            &root,
                            &path,
                            structs,
                            var_struct_tys,
                            true,
                            mod_vars,
                            mod_arrays,
                            mod_arrays_by_call,
                        );
                    }
                }
            }
            let recv_st = extract_field_path(receiver).and_then(|(root, path)| {
                let rst = var_struct_tys.get(&root)?;
                if path.is_empty() {
                    Some(rst.clone())
                } else {
                    match resolve_field_path_type(rst, &path, structs)? {
                        ResolvedFieldKind::Struct(sub) => Some(sub),
                        _ => None,
                    }
                }
            });
            if let Some(st) = recv_st {
                if let Some(mf) = methods.get(&(st, method.clone())) {
                    if mf.params.first().is_some_and(|p| p.mode == ParamMode::Inout) {
                        mark_inout_arg_modified(receiver, structs, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
                    }
                }
            }
            collect_modified_expr(receiver, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
            for a in args {
                if a.mode == ArgMode::Inout {
                    mark_inout_arg_modified(&a.expr, structs, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
                }
                collect_modified_expr(&a.expr, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
            }
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            collect_modified_expr(lhs, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
            collect_modified_expr(rhs, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
        }
        ExprKind::Not(e) | ExprKind::Neg(e) | ExprKind::Cast { expr: e, .. } => {
            collect_modified_expr(e, structs, methods, var_struct_tys, mod_vars, mod_arrays, mod_arrays_by_call);
        }
        _ => {}
    }
}

fn block_contains_break_or_continue(blk: &Block) -> bool {
    for s in &blk.stmts {
        match s {
            Stmt::Break(_, _) | Stmt::Continue(_, _) => return true,
            Stmt::If { then_blk, else_blk, .. } | Stmt::IfLet { then_blk, else_blk, .. } => {
                if block_contains_break_or_continue(then_blk)
                    || else_blk.as_ref().is_some_and(block_contains_break_or_continue)
                {
                    return true;
                }
            }
            Stmt::While { body, .. } | Stmt::ForRange { body, .. } | Stmt::Provide { body, .. } => {
                if block_contains_break_or_continue(body) {
                    return true;
                }
            }
            Stmt::Expr { expr, .. } => {
                if expr_contains_break_or_continue(expr) {
                    return true;
                }
            }
            _ => {}
        }
    }
    blk.tail.as_deref().is_some_and(expr_contains_break_or_continue)
}

fn expr_contains_break_or_continue(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::If { then_blk, else_blk, .. } | ExprKind::IfLet { then_blk, else_blk, .. } => {
            block_contains_break_or_continue(then_blk)
                || else_blk.as_ref().is_some_and(block_contains_break_or_continue)
        }
        ExprKind::Match { arms, .. } => arms.iter().any(|a| expr_contains_break_or_continue(&a.body)),
        ExprKind::Block(inner) => block_contains_break_or_continue(inner),
        _ => false,
    }
}

impl<'a> VcgContext<'a> {
    fn lookup_loop_frame(
        &self,
        label: Option<&str>,
        kind: &str,
        span: Span,
    ) -> Result<&LoopWpFrame, (Span, String)> {
        match label {
            None => self
                .loop_stack
                .last()
                .ok_or_else(|| (span, format!("`{kind}` outside of any loop"))),
            Some(lbl) => self
                .loop_stack
                .iter()
                .rev()
                .find(|f| f.label.as_deref() == Some(lbl))
                .ok_or_else(|| (span, format!("unknown loop label `'{lbl}` in `{kind}`"))),
        }
    }

    fn fn_return_target(&self) -> AssignTarget<'static> {
        if let Some(ref es) = self.fn_ret_enum_ty {
            AssignTarget::Enum("result", es.clone())
        } else if let Some(et) = self.fn_ret_buf_elem_ty {
            AssignTarget::Buf("result", Some(et))
        } else if self.fn_ret_is_opaque_buf {
            AssignTarget::Buf("result", None)
        } else if let Some(it) = self.fn_ret_int_ty {
            AssignTarget::Scalar("result", Some(it))
        } else if self.fn_ret_is_type_param {
            AssignTarget::Scalar("result", None)
        } else if let Some(st) = self.var_struct_tys.get("result") {
            AssignTarget::Struct("result", st.clone())
        } else if self.array_lens.contains_key("result") {
            AssignTarget::Array("result")
        } else {
            AssignTarget::None
        }
    }

    fn var_assign_target<'t>(&self, name: &'t str) -> AssignTarget<'t> {
        if let Some(es) = self.var_enum_tys.get(name) {
            AssignTarget::Enum(name, es.clone())
        } else if let Some(st) = self.var_struct_tys.get(name) {
            AssignTarget::Struct(name, st.clone())
        } else if let Some(&et) = self.arr_elem_int_tys.get(name) {
            if self.array_lens.contains_key(name) { AssignTarget::Array(name) } else { AssignTarget::Buf(name, Some(et)) }
        } else if self.array_lens.contains_key(name) {
            AssignTarget::Array(name)
        } else if self.opaque_buf_vars.contains(name) {
            AssignTarget::Buf(name, None)
        } else {
            AssignTarget::Scalar(name, self.var_int_tys.get(name).copied())
        }
    }

    fn resolve_mut_buf_receiver(&self, expr: &Expr) -> Option<String> {
        match &expr.kind {
            ExprKind::Var(n) => {
                if !self.var_struct_tys.contains_key(n)
                    && (self.arr_elem_int_tys.contains_key(n) || self.opaque_buf_vars.contains(n))
                    && !self.array_lens.contains_key(n)
                {
                    Some(n.clone())
                } else {
                    None
                }
            }
            ExprKind::Field { .. } => {
                let (root, path) = extract_field_path(expr)?;
                if path.is_empty() {
                    return None;
                }
                let st = self.var_struct_tys.get(&root)?;
                match resolve_field_path_type(st, &path, &self.structs)? {
                    ResolvedFieldKind::Slice => Some(struct_path_var(&root, &path)),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    pub(super) fn wp_fn_body(&mut self, blk: &Block, post: Formula) -> Result<Formula, (Span, String)> {
        let target = self.fn_return_target();
        self.wp_block_assign(&target, blk, post)
    }

    pub(super) fn wp_block(&mut self, blk: &Block, post: Formula) -> Result<Formula, (Span, String)> {
        self.wp_block_assign(&AssignTarget::None, blk, post)
    }

    fn wp_block_assign(
        &mut self,
        target: &AssignTarget<'_>,
        blk: &Block,
        post: Formula,
    ) -> Result<Formula, (Span, String)> {
        let orig_simd = self.simd_env.clone();
        let orig_mask = self.mask_env.clone();
        let snaps = self.build_stmt_simd_snapshots(&blk.stmts);
        let tail_snap = snaps.last().cloned().unwrap_or_else(|| (orig_simd.clone(), orig_mask.clone()));
        self.simd_env = tail_snap.0;
        self.mask_env = tail_snap.1;
        let q_after_stmts = if let Some(tail) = &blk.tail {
            self.wp_assign_expr(target, tail, post)?
        } else {
            post
        };
        let res = self.wp_stmts_with_snaps(&blk.stmts, &snaps, q_after_stmts);
        self.simd_env = orig_simd;
        self.mask_env = orig_mask;
        res
    }

    fn resolve_match_scrutinee(
        &self,
        scrutinee: &Expr,
    ) -> Result<MatchScrutineeInfo, (Span, String)> {
        let mut safety = Vec::new();
        let enum_val = if let Some(s) = self.infer_enum_expr_schema(scrutinee, None) {
            self.resolve_enum_expr(scrutinee, Some(&s))
                .map_err(|m| (scrutinee.span, m))?
        } else {
            None
        };
        if let Some(EnumExprVal::Ctor { schema, vi, payloads, .. }) = &enum_val {
            let ptys = &schema.variants[*vi].1;
            for (pe, &pit) in payloads.iter().zip(ptys.iter()) {
                self.collect_arith_safety_typed(pe, Some(pit), &mut safety)
                    .map_err(|m| (pe.span, m))?;
            }
            return Ok((enum_val, None, safety));
        }
        if enum_val.is_some() {
            return Ok((enum_val, None, safety));
        }
        self.collect_arith_safety_typed(scrutinee, None, &mut safety)
            .map_err(|m| (scrutinee.span, m))?;
        let st = self.lift_term(scrutinee).map_err(|m| (scrutinee.span, m))?;
        Ok((None, Some(st), safety))
    }

    fn match_pat_wp_cond_and_binds(
        &self,
        pat: &MatchPat,
        enum_val: Option<&EnumExprVal>,
        scalar_term: Option<&Term>,
    ) -> Result<(Formula, Vec<(String, PatBindVal)>), String> {
        let mut binds = Vec::new();
        match pat {
            MatchPat::Wildcard(_) => Ok((Formula::True, binds)),
            MatchPat::Bind(name, _) => {
                if name != "_" {
                    if let Some(ev) = enum_val {
                        match ev {
                            EnumExprVal::Var { name: src, is_old, schema } => {
                                binds.push((
                                    name.clone(),
                                    PatBindVal::EnumVar {
                                        src: src.clone(),
                                        is_old: *is_old,
                                        schema: schema.clone(),
                                    },
                                ));
                            }
                            EnumExprVal::Ctor { schema, vi, payloads, .. } => {
                                let mut pts = Vec::with_capacity(payloads.len());
                                for pe in payloads {
                                    pts.push(self.lift_term(pe)?);
                                }
                                binds.push((
                                    name.clone(),
                                    PatBindVal::EnumCtor { schema: schema.clone(), vi: *vi, payloads: pts },
                                ));
                            }
                        }
                    } else if let Some(st) = scalar_term {
                        binds.push((name.clone(), PatBindVal::Scalar(st.clone())));
                    }
                }
                Ok((Formula::True, binds))
            }
            MatchPat::Int(v, _) => {
                let Some(st) = scalar_term else {
                    return Err("integer pattern cannot match enum scrutinee".to_string());
                };
                Ok((Formula::Eq(st.clone(), Term::from_u128(*v)), binds))
            }
            MatchPat::Bool(b, _) => {
                let Some(st) = scalar_term else {
                    return Err("bool pattern cannot match enum scrutinee".to_string());
                };
                Ok((Formula::Eq(st.clone(), Term::int(i128::from(*b))), binds))
            }
            MatchPat::Variant { enum_name, variant, binds: sub_pats, span, .. } => {
                let Some(ev) = enum_val else {
                    return Err(format!("variant pattern `{variant}` requires enum scrutinee"));
                };
                let schema = ev.schema();
                if !enum_name.is_empty() && enum_name != &schema.base_name && enum_name != &schema.name {
                    return Err(format!(
                        "pattern enum `{enum_name}` does not match scrutinee `{}`",
                        schema.name
                    ));
                }
                let Some((vi, ptys)) = schema.variant_info(variant) else {
                    return Err(format!("enum `{}` has no variant `{variant}`", schema.name));
                };
                if sub_pats.len() != ptys.len() {
                    return Err(format!(
                        "`{}::{variant}` has {} payload(s), pattern has {}",
                        schema.name,
                        ptys.len(),
                        sub_pats.len()
                    ));
                }
                let mut conds = vec![Formula::Eq(ev.tag_term(), Term::int(vi as i128))];
                for (pi, (sp, pty)) in sub_pats.iter().zip(ptys).enumerate() {
                    if matches!(sp, MatchPat::Wildcard(_)) || matches!(sp, MatchPat::Bind(n, _) if n == "_") {
                        continue;
                    }
                    let Some(p_ast) = ev.payload_ast_expr(vi, pi, *span) else {
                        continue;
                    };
                    let (sub_enum, sub_term) = match pty {
                        PayTy::Int(_) => (None, Some(self.lift_term(&p_ast)?)),
                        PayTy::Enum(s) => (self.resolve_enum_expr(&p_ast, Some(s))?, None),
                        PayTy::Struct(st, leaves) => {
                            let MatchPat::Bind(bn, _) = sp else {
                                return Err(format!("only a name can match the struct `{st}` in a pattern"));
                            };
                            let mut fields = Vec::with_capacity(leaves.len());
                            for (path, _) in leaves {
                                let t = self.lift_term(&struct_leaf_expr(&p_ast, path)?)?;
                                fields.push((struct_path_var(bn, path), t));
                            }
                            binds.push((bn.clone(), PatBindVal::Struct(fields)));
                            continue;
                        }
                    };
                    let (c, b) = self.match_pat_wp_cond_and_binds(sp, sub_enum.as_ref(), sub_term.as_ref())?;
                    conds.push(c);
                    binds.extend(b);
                }
                Ok((Formula::and(conds), binds))
            }
            MatchPat::Tuple(_, _) => Err("tuple patterns are not supported in verified code".to_string()),
        }
    }

    fn wp_match(
        &mut self,
        target: &AssignTarget<'_>,
        scrutinee: &Expr,
        arms: &[MatchArm],
        span: Span,
        post: Formula,
    ) -> Result<Formula, (Span, String)> {
        if arms.is_empty() {
            return Err((span, "empty `match` expression in verified function".to_string()));
        }
        let (enum_val, scalar_term, scrut_safety) = self.resolve_match_scrutinee(scrutinee)?;
        let mut prev_no_match: Vec<Formula> = Vec::new();
        let mut obligs: Vec<Formula> = scrut_safety;
        for arm in arms {
            let (pat_cond, pat_binds) = self
                .match_pat_wp_cond_and_binds(&arm.pat, enum_val.as_ref(), scalar_term.as_ref())
                .map_err(|m| (arm.span, m))?;
            let pat_hit = if prev_no_match.is_empty() {
                pat_cond.clone()
            } else {
                let mut v = prev_no_match.clone();
                v.push(pat_cond.clone());
                Formula::and(v)
            };
            let arm_hit = if let Some(g) = &arm.guard {
                let mut g_safety = Vec::new();
                self.collect_arith_safety_typed(g, Some(IntType::Bool), &mut g_safety)
                    .map_err(|m| (g.span, m))?;
                if !g_safety.is_empty() {
                    let gs_sub = apply_pat_binds(Formula::and(g_safety), &pat_binds);
                    obligs.push(Formula::implies(pat_hit.clone(), gs_sub));
                }
                let gf = self.lift_formula(g).map_err(|m| (g.span, m))?;
                let gf_sub = apply_pat_binds(gf, &pat_binds);
                prev_no_match.push(Formula::not(Formula::and(vec![pat_cond, gf_sub.clone()])));
                Formula::and(vec![pat_hit, gf_sub])
            } else {
                prev_no_match.push(Formula::not(pat_cond));
                pat_hit
            };
            let wp_body = self.wp_assign_expr(target, &arm.body, post.clone())?;
            let wp_body_sub = apply_pat_binds(wp_body, &pat_binds);
            obligs.push(Formula::implies(arm_hit, wp_body_sub));
        }
        obligs.push(Formula::implies(Formula::and(prev_no_match), Formula::False));
        Ok(Formula::and(obligs))
    }

    #[allow(clippy::too_many_arguments)]
    fn wp_if_let(
        &mut self,
        target: &AssignTarget<'_>,
        pat: &MatchPat,
        scrutinee: &Expr,
        then_blk: &Block,
        else_blk: Option<&Block>,
        span: Span,
        post: Formula,
    ) -> Result<Formula, (Span, String)> {
        let (enum_val, scalar_term, scrut_safety) = self.resolve_match_scrutinee(scrutinee)?;
        let (pat_cond, pat_binds) = self
            .match_pat_wp_cond_and_binds(pat, enum_val.as_ref(), scalar_term.as_ref())
            .map_err(|m| (span, m))?;
        let wp_then = self.wp_block_assign(target, then_blk, post.clone())?;
        let wp_then_sub = apply_pat_binds(wp_then, &pat_binds);
        let wp_else = if let Some(eb) = else_blk {
            self.wp_block_assign(target, eb, post)?
        } else {
            post
        };
        let mut obligs = scrut_safety;
        obligs.push(Formula::implies(pat_cond.clone(), wp_then_sub));
        obligs.push(Formula::implies(Formula::not(pat_cond), wp_else));
        Ok(Formula::and(obligs))
    }

    fn wp_assign_expr(
        &mut self,
        target: &AssignTarget<'_>,
        expr: &Expr,
        post: Formula,
    ) -> Result<Formula, (Span, String)> {
        if let AssignTarget::Scalar(_, dst_ty) = target {
            let arms = value_arms(expr);
            if !arms.is_empty() && dst_ty.is_some() && self.common_arm_int_ty(&arms, &[]).is_none() {
                return Err((expr.span, "cannot determine the integer type of the arms".to_string()));
            }
            self.check_value_arms(expr, &[]).map_err(|m| (expr.span, m))?;
        }
        match &expr.kind {
            ExprKind::If { cond, then_blk, else_blk } => {
                let c = self.lift_formula(cond).map_err(|m| (cond.span, m))?;
                let wp_then = self.wp_block_assign(target, then_blk, post.clone())?;
                let wp_else = if let Some(eb) = else_blk {
                    self.wp_block_assign(target, eb, post)?
                } else {
                    post
                };
                let branch_wp = Formula::and(vec![
                    Formula::implies(c.clone(), wp_then),
                    Formula::implies(Formula::not(c), wp_else),
                ]);
                self.with_arith_safety(cond, branch_wp)
            }
            ExprKind::IfLet { pat, scrutinee, then_blk, else_blk } => {
                self.wp_if_let(target, pat, scrutinee, then_blk, else_blk.as_ref(), expr.span, post)
            }
            ExprKind::Match { scrutinee, arms } => {
                self.wp_match(target, scrutinee, arms, expr.span, post)
            }
            ExprKind::Block(inner) => self.wp_block_assign(target, inner, post),
            ExprKind::Call { callee, args, .. } if self.fn_contracts.contains_key(callee) => {
                let cf = self.fn_contracts[callee];
                let is_void = matches!(&cf.ret_ty, TypeExpr::Named(n) if n == "()" || n == "unit" || n == "void");
                let tv = match target {
                    AssignTarget::None => None,
                    AssignTarget::Scalar(n, _)
                    | AssignTarget::Struct(n, _)
                    | AssignTarget::Array(n)
                    | AssignTarget::Enum(n, _)
                    | AssignTarget::Buf(n, _) => {
                        if is_void { None } else { Some(*n) }
                    }
                };
                self.wp_modular_call(tv, cf, args, expr.span, post)
            }
            ExprKind::MethodCall { receiver, method, args, .. }
                if self.lookup_user_method(receiver, method).is_some() =>
            {
                let mf = self.lookup_user_method(receiver, method).unwrap();
                let is_void = matches!(&mf.ret_ty, TypeExpr::Named(n) if n == "()" || n == "unit" || n == "void");
                let tv = match target {
                    AssignTarget::None => None,
                    AssignTarget::Scalar(n, _)
                    | AssignTarget::Struct(n, _)
                    | AssignTarget::Array(n)
                    | AssignTarget::Enum(n, _)
                    | AssignTarget::Buf(n, _) => {
                        if is_void { None } else { Some(*n) }
                    }
                };
                self.wp_modular_method_call(tv, receiver, mf, args, expr.span, post)
            }
            ExprKind::MethodCall { receiver, method, args, .. }
                if method == "push" && args.len() == 1 && self.resolve_mut_buf_receiver(receiver).is_some() =>
            {
                if !matches!(target, AssignTarget::None) {
                    return Err((expr.span, "`.push()` returns unit and cannot be assigned".to_string()));
                }
                let arr = self.resolve_mut_buf_receiver(receiver).unwrap();
                let val_expr = &args[0].expr;
                let val_t = self.lift_term(val_expr).map_err(|m| (val_expr.span, m))?;
                let mut obligs = Vec::new();
                let elem_ty = self.arr_elem_int_tys.get(&arr).copied();
                self.collect_arith_safety_typed(val_expr, elem_ty, &mut obligs)
                    .map_err(|m| (val_expr.span, m))?;
                obligs.push(Formula::Lt(Term::Len(arr.clone()), Term::int(U64_MAX)));
                let updated = if post.mentions_specfn_or_range_slice(&arr) {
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
                    let frame_j = self.fresh_var("__push_j");
                    let frame = Formula::and(vec![
                        Formula::Eq(
                            Term::Len(post_arr.clone()),
                            Term::add(Term::Len(arr.clone()), Term::int(1)),
                        ),
                        Formula::Eq(
                            Term::Select { arr: post_arr.clone(), idx: Box::new(Term::Len(arr.clone())) },
                            val_t,
                        ),
                        Formula::forall(
                            frame_j.clone(),
                            Term::int(0),
                            Term::Len(arr.clone()),
                            Formula::Eq(
                                Term::Select { arr: post_arr.clone(), idx: Box::new(Term::var(&frame_j)) },
                                Term::Select { arr: arr.clone(), idx: Box::new(Term::var(&frame_j)) },
                            ),
                        ),
                    ]);
                    Formula::implies(frame, post.subst_slice(&arr, &post_arr))
                } else {
                    post.subst_push(&arr, &val_t)
                };
                obligs.push(updated);
                Ok(Formula::and(obligs))
            }
            ExprKind::MethodCall { receiver, method, args, .. }
                if method == "pop" && args.is_empty() && self.resolve_mut_buf_receiver(receiver).is_some() =>
            {
                let arr = self.resolve_mut_buf_receiver(receiver).unwrap();
                let new_len = Term::sub(Term::Len(arr.clone()), Term::int(1));
                let popped = Term::Select {
                    arr: arr.clone(),
                    idx: Box::new(new_len.clone()),
                };
                let len_updated = if post.mentions_specfn_or_range_slice(&arr) {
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
                    let frame_j = self.fresh_var("__pop_j");
                    let frame = Formula::and(vec![
                        Formula::Eq(Term::Len(post_arr.clone()), new_len.clone()),
                        Formula::forall(
                            frame_j.clone(),
                            Term::int(0),
                            new_len,
                            Formula::Eq(
                                Term::Select { arr: post_arr.clone(), idx: Box::new(Term::var(&frame_j)) },
                                Term::Select { arr: arr.clone(), idx: Box::new(Term::var(&frame_j)) },
                            ),
                        ),
                    ]);
                    Formula::implies(frame, post.subst_slice(&arr, &post_arr))
                } else {
                    post.subst_len(&arr, &new_len)
                };
                let updated = match target {
                    AssignTarget::None => len_updated,
                    AssignTarget::Scalar(dst, dst_ty) => {
                        let elem_ty = self.arr_elem_int_tys.get(&arr).copied();
                        conversion_goal(elem_ty, *dst_ty, &popped, len_updated.subst(dst, &popped))
                            .map_err(|m| (expr.span, m))?
                    }
                    _ => {
                        return Err((
                            expr.span,
                            "`.pop()` result must be assigned to a scalar variable or discarded".to_string(),
                        ));
                    }
                };
                Ok(Formula::and(vec![
                    Formula::Gt(Term::Len(arr), Term::int(0)),
                    updated,
                ]))
            }
            ExprKind::MethodCall { receiver, method, args, .. }
                if method == "free" && args.is_empty() && self.resolve_mut_buf_receiver(receiver).is_some() =>
            {
                if !matches!(target, AssignTarget::None) {
                    return Err((expr.span, "`.free()` returns unit and cannot be assigned".to_string()));
                }
                let arr = self.resolve_mut_buf_receiver(receiver).unwrap();
                let mut used_slices = BTreeSet::new();
                post.collect_slices(&mut used_slices);
                if used_slices.contains(&arr) {
                    return Err((
                        expr.span,
                        format!("cannot reference freed buffer `{arr}` after `.free()`"),
                    ));
                }
                Ok(post)
            }
            _ => match target {
                AssignTarget::None => match &expr.kind {
                    ExprKind::Int(_) | ExprKind::Byte(_) | ExprKind::Bool(_) | ExprKind::Var(_) => Ok(post),
                    ExprKind::Call { callee, .. } => Err((
                        expr.span,
                        format!("unsupported function call `{callee}` in verified function"),
                    )),
                    ExprKind::MethodCall { method, .. } => Err((
                        expr.span,
                        format!("unsupported method call `.{method}()` in verified function"),
                    )),
                    other => Err((
                        expr.span,
                        format!("unsupported expression statement in verified function: `{other:?}`"),
                    )),
                },
                AssignTarget::Enum(dst, schema) => {
                    let ev = self
                        .resolve_enum_expr(expr, Some(schema))
                        .map_err(|m| (expr.span, m))?
                        .ok_or_else(|| {
                            (
                                expr.span,
                                format!("expected enum `{}` expression in verified function", schema.name),
                            )
                        })?;
                    match ev {
                        EnumExprVal::Var { name: src, is_old, schema: s } => {
                            if is_old {
                                let mut sub = post.subst(&enum_tag_var(dst), &Term::var(old_enum_tag_var(&src)));
                                for (vi, (_, ptys)) in s.variants.iter().enumerate() {
                                    for pi in 0..ptys.len() {
                                        sub = sub.subst(
                                            &s.slot_var(dst, vi, pi),
                                            &Term::var(s.old_slot_var(&src, vi, pi)),
                                        );
                                    }
                                }
                                Ok(sub)
                            } else {
                                Ok(subst_enum_var_to_var(post, dst, &src, &s))
                            }
                        }
                        EnumExprVal::Ctor { schema: cs, vi, payloads, .. } => {
                            let ptys = &cs.variants[vi].1;
                            let mut obligs = Vec::new();
                            let mut pts = Vec::with_capacity(payloads.len());
                            for (pe, &pit) in payloads.iter().zip(ptys.iter()) {
                                self.collect_arith_safety_typed(pe, Some(pit), &mut obligs)
                                    .map_err(|m| (pe.span, m))?;
                                pts.push(self.lift_term(pe).map_err(|m| (pe.span, m))?);
                            }
                            let sub = subst_enum_var_to_ctor(post, dst, &cs, vi, &pts);
                            if obligs.is_empty() {
                                Ok(sub)
                            } else {
                                obligs.push(sub);
                                Ok(Formula::and(obligs))
                            }
                        }
                    }
                }
                AssignTarget::Struct(dst, st_name) => {
                    let mut obligs = Vec::new();
                    let sub = self.wp_struct_assign(dst, st_name, expr, post, &mut obligs)?;
                    if obligs.is_empty() {
                        Ok(sub)
                    } else {
                        obligs.push(sub);
                        Ok(Formula::and(obligs))
                    }
                }
                AssignTarget::Array(dst) => {
                    let mut obligs = Vec::new();
                    let sub = self.wp_array_value(dst, expr, post, &mut obligs)?;
                    obligs.push(sub);
                    Ok(Formula::and(obligs))
                }
                AssignTarget::Buf(dst, et_opt) => {
                    if let ExprKind::Call { callee, type_args, args } = &expr.kind {
                        let ctor_info: Option<(Option<IntType>, &'static str)> =
                            if let Some((ctor_et, method)) = parse_buf_ctor(callee, type_args) {
                                Some((Some(ctor_et), method))
                            } else if let Some(method) =
                                parse_opaque_buf_ctor(callee, type_args, &self.type_params)
                            {
                                Some((None, method))
                            } else if type_args.is_empty() {
                                match callee.as_str() {
                                    "Buf::new" => Some((*et_opt, "new")),
                                    "Buf::with_cap" => Some((*et_opt, "with_cap")),
                                    _ => None,
                                }
                            } else {
                                None
                            };
                        if let Some((ctor_et_opt, method)) = ctor_info {
                            if (method == "new" && args.is_empty())
                                || (method == "with_cap" && args.len() == 1)
                            {
                                let fresh_b = self.fresh_var(dst);
                                if let Some(ctor_et) = ctor_et_opt {
                                    self.arr_bounds.insert(fresh_b.clone(), ctor_et.bounds());
                                    self.arr_elem_int_tys.insert(fresh_b.clone(), ctor_et);
                                } else {
                                    self.opaque_buf_vars.insert(fresh_b.clone());
                                }
                                let body_wp = Formula::implies(
                                    Formula::Eq(Term::Len(fresh_b.clone()), Term::int(0)),
                                    post.subst_slice(dst, &fresh_b),
                                );
                                if method == "with_cap" {
                                    return self.with_arith_safety_typed(
                                        &args[0].expr,
                                        Some(IntType::Usize),
                                        body_wp,
                                    );
                                }
                                return Ok(body_wp);
                            }
                        }
                    }
                    if let Some(src_arr) = self.extract_slice_var(expr) {
                        return Ok(post.subst_slice(dst, &src_arr));
                    }
                    Err((
                        expr.span,
                        format!("unsupported `Buf` initializer/assignment expression for `{dst}`"),
                    ))
                }
                AssignTarget::Scalar(dst, expected) => {
                    let t = self.lift_term(expr).map_err(|m| (expr.span, m))?;
                    let sub = post.subst(dst, &t);
                    self.with_arith_safety_typed(expr, *expected, sub)
                }
            },
        }
    }

    pub(super) fn wp_stmts_with_snaps(
        &mut self,
        stmts: &[Stmt],
        snaps: &[SimdEnvSnapshot],
        mut post: Formula,
    ) -> Result<Formula, (Span, String)> {
        let mut idx = stmts.len();
        while idx > 0 {
            if matches!(stmts[idx - 1], Stmt::Witness { .. }) {
                // Collect consecutive `witness` statements and apply them in forward order
                // so `witness x; witness y; return ...` binds outer-then-inner `exists`!
                let mut start = idx - 1;
                while start > 0 && matches!(stmts[start - 1], Stmt::Witness { .. }) {
                    start -= 1;
                }
                if self.in_termination_wp {
                    idx = start;
                    continue;
                }
                if let Some((se, me)) = snaps.get(start) {
                    self.simd_env = se.clone();
                    self.mask_env = me.clone();
                }
                let prev = self.in_contract;
                self.in_contract = true;
                let mut sreqs = Vec::new();
                for s in &stmts[start..idx] {
                    if let Stmt::Witness { exprs, span } = s {
                        for wexpr in exprs {
                            self.collect_spec_call_reqs(wexpr, &mut sreqs).map_err(|m| {
                                self.in_contract = prev;
                                (wexpr.span, m)
                            })?;
                            let wt = self.lift_term(wexpr).map_err(|m| {
                                self.in_contract = prev;
                                (wexpr.span, m)
                            })?;
                            post = apply_witness_to_formula(post, &wt).map_err(|m| {
                                self.in_contract = prev;
                                (*span, m)
                            })?;
                        }
                    }
                }
                self.in_contract = prev;
                if !sreqs.is_empty() {
                    sreqs.push(post);
                    post = Formula::and(sreqs);
                }
                idx = start;
                continue;
            }
            idx -= 1;
            if let Some((se, me)) = snaps.get(idx) {
                self.simd_env = se.clone();
                self.mask_env = me.clone();
            }
            post = self.wp_stmt(&stmts[idx], post)?;
        }
        Ok(post)
    }

    pub(super) fn wp_stmt(&mut self, stmt: &Stmt, post: Formula) -> Result<Formula, (Span, String)> {
        match stmt {
            Stmt::Let { name, init, .. } => {
                if self.try_lift_simd(init).is_some() {
                    return self.with_arith_safety(init, post);
                }
                if let Some(msym) = self.try_lift_simd_mask(init) {
                    let mut fv = BTreeSet::new();
                    post.collect_vars(&mut fv);
                    if fv.contains(name) {
                        let m_fresh = self.fresh_var(name);
                        let m_term = Term::var(&m_fresh);
                        let axioms = msym.axioms_for(&m_term);
                        let q = Formula::implies(axioms, post.subst(name, &m_term));
                        return self.with_arith_safety(init, q);
                    }
                    return self.with_arith_safety(init, post);
                }
                let target = if let ExprKind::StructLit { name: st_name, .. } = &init.kind {
                    AssignTarget::Struct(name, st_name.clone())
                } else if !self.var_struct_tys.contains_key(name) {
                    if let Some((_, st_name)) = self.resolve_struct_expr(init) {
                        AssignTarget::Struct(name, st_name)
                    } else {
                        self.var_assign_target(name)
                    }
                } else {
                    self.var_assign_target(name)
                };
                self.wp_assign_expr(&target, init, post)
            }

            Stmt::Assign { target: LValue::Var(name, _), value, .. } => {
                if self.try_lift_simd(value).is_some() {
                    return self.with_arith_safety(value, post);
                }
                if let Some(msym) = self.try_lift_simd_mask(value) {
                    let mut fv = BTreeSet::new();
                    post.collect_vars(&mut fv);
                    if fv.contains(name) {
                        let m_fresh = self.fresh_var(name);
                        let m_term = Term::var(&m_fresh);
                        let axioms = msym.axioms_for(&m_term);
                        let q = Formula::implies(axioms, post.subst(name, &m_term));
                        return self.with_arith_safety(value, q);
                    }
                    return self.with_arith_safety(value, post);
                }
                let target = self.var_assign_target(name);
                self.wp_assign_expr(&target, value, post)
            }

            Stmt::Assign { target: LValue::Field { base, field, span: fspan }, value, .. } => {
                self.wp_assign_field_path(base, std::slice::from_ref(field), *fspan, value, post)
            }

            Stmt::Assign { target: LValue::Index { base, index, span: ispan }, value, .. } => {
                self.wp_store_array(base, index, value, *ispan, post)
            }

            Stmt::Assign { target: LValue::FieldIndex { base, field, index, span: ispan }, value, .. } => {
                let Some(st) = self.var_struct_tys.get(base).cloned() else {
                    return Err((*ispan, format!("unknown struct variable `{base}` in indexed field assignment")));
                };
                match resolve_field_path_type(&st, std::slice::from_ref(field), &self.structs) {
                    Some(ResolvedFieldKind::Slice) | Some(ResolvedFieldKind::Array) => {
                        let arr_name = struct_field_var(base, field);
                        self.wp_store_array(&arr_name, index, value, *ispan, post)
                    }
                    _ => Err((
                        *ispan,
                        format!("field `{base}.{field}` is not a supported `Buf<T>`/`Slice<T>`/`[N]T` in indexed assignment"),
                    )),
                }
            }

            Stmt::Assign { target: LValue::Place(place, pspan), value, .. } => {
                if let Some((root, path)) = extract_field_path(place) {
                    if !path.is_empty() {
                        return self.wp_assign_field_path(&root, &path, *pspan, value, post);
                    }
                }
                if let ExprKind::Index { base, index } = &place.kind {
                    if !matches!(&base.kind, ExprKind::Call { callee, .. } if callee == "old") {
                        if let Some(arr_name) = self.extract_slice_var(base) {
                            return self.wp_store_array(&arr_name, index, value, *pspan, post);
                        }
                    }
                }
                Err((
                    *pspan,
                    format!("WP VCG does not yet support assignment target `{place:?}`"),
                ))
            }

            Stmt::Return { value, .. } => {
                if self.in_termination_wp {
                    // An early `return` exits the loop (no backedge taken) -> termination trivially holds!
                    return Ok(Formula::True);
                }
                if let Some(v) = value {
                    let target = self.fn_return_target();
                    let ens = self.fn_ensures.clone();
                    self.wp_assign_expr(&target, v, ens)
                } else {
                    Ok(self.fn_ensures.clone())
                }
            }

            Stmt::If { cond, then_blk, else_blk, .. } => {
                let c = self.lift_formula(cond).map_err(|m| (cond.span, m))?;
                let wp_then = self.wp_block(then_blk, post.clone())?;
                let wp_else = if let Some(eb) = else_blk {
                    self.wp_block(eb, post)?
                } else {
                    post
                };
                let branch_wp = Formula::and(vec![
                    Formula::implies(c.clone(), wp_then),
                    Formula::implies(Formula::not(c), wp_else),
                ]);
                self.with_arith_safety(cond, branch_wp)
            }

            Stmt::Check { cond, .. } => {
                let prev = self.in_contract;
                self.in_contract = true;
                let mut spec_reqs = Vec::new();
                let req_res = self.collect_spec_call_reqs(cond, &mut spec_reqs);
                let c = self.lift_formula(cond).map(|c| (self.mark_expr(cond, c.clone(), Why::Assert), c));
                self.in_contract = prev;
                req_res.map_err(|m| (cond.span, m))?;
                let (marked, c) = c.map_err(|m| (cond.span, m))?;
                let mut parts = spec_reqs;
                parts.push(marked);
                parts.push(Formula::implies(c, post));
                Ok(Formula::and(parts))
            }

            Stmt::Assert { pred, witnesses, span } => {
                let prev = self.in_contract;
                self.in_contract = true;
                let mut spec_reqs = Vec::new();
                let req_res = self.collect_spec_call_reqs(pred, &mut spec_reqs);
                let p = self.lift_formula(pred).map(|p| (self.mark_expr(pred, p.clone(), Why::Assert), p));
                let mut ws = Vec::with_capacity(witnesses.len());
                if req_res.is_ok() && p.is_ok() {
                    for w in witnesses {
                        if let Err(m) = self.collect_spec_call_reqs(w, &mut spec_reqs) {
                            self.in_contract = prev;
                            return Err((w.span, m));
                        }
                        match self.lift_term(w) {
                            Ok(wt) => ws.push(wt),
                            Err(m) => {
                                self.in_contract = prev;
                                return Err((w.span, m));
                            }
                        }
                    }
                }
                self.in_contract = prev;
                req_res.map_err(|m| (pred.span, m))?;
                let (marked, p) = p.map_err(|m| (pred.span, m))?;
                let prove_p = if ws.is_empty() {
                    marked
                } else {
                    let mut cur = p.clone();
                    for wt in &ws {
                        cur = apply_witness_to_formula(cur, wt).map_err(|m| (*span, m))?;
                    }
                    cur
                };
                let mut parts = spec_reqs;
                parts.push(prove_p);
                parts.push(Formula::implies(p, post));
                Ok(Formula::and(parts))
            }

            Stmt::Witness { exprs, span } => {
                if self.in_termination_wp {
                    return Ok(post);
                }
                let prev = self.in_contract;
                self.in_contract = true;
                let mut sreqs = Vec::new();
                let mut cur = post;
                for wexpr in exprs {
                    self.collect_spec_call_reqs(wexpr, &mut sreqs).map_err(|m| {
                        self.in_contract = prev;
                        (wexpr.span, m)
                    })?;
                    let wt = self.lift_term(wexpr).map_err(|m| {
                        self.in_contract = prev;
                        (wexpr.span, m)
                    })?;
                    cur = apply_witness_to_formula(cur, &wt).map_err(|m| {
                        self.in_contract = prev;
                        (*span, m)
                    })?;
                }
                self.in_contract = prev;
                if sreqs.is_empty() {
                    Ok(cur)
                } else {
                    sreqs.push(cur);
                    Ok(Formula::and(sreqs))
                }
            }

            Stmt::UseLemma { name, args, span } => {
                let (req_goal, ens_fact) = self.instantiate_lemma(name, args, *span)?;
                self.lemmas_used.insert(name.clone());
                Ok(Formula::and(vec![req_goal, Formula::implies(ens_fact, post)]))
            }

            Stmt::While { label, cond, invariants, decreases, body, span } => {
                if invariants.is_empty() {
                    return Err((
                        *span,
                        "verified `while` loop requires at least one `invariant`".to_string(),
                    ));
                }
                let Some(dec_expr) = decreases else {
                    return Err((
                        *span,
                        "verified `while` loop missing `decreases` termination metric".to_string(),
                    ));
                };

                let guard = self.lift_formula(cond).map_err(|m| (cond.span, m))?;
                let prev_in_contract = self.in_contract;
                self.in_contract = true;
                let mut inv_list = Vec::with_capacity(invariants.len());
                let mut inv_spec_reqs = Vec::new();
                let mut inv_strs = Vec::with_capacity(invariants.len());
                for inv in invariants {
                    let f = self.lift_formula(inv);
                    if let Err(m) = f {
                        self.in_contract = prev_in_contract;
                        return Err((inv.span, m));
                    }
                    if let Err(m) = self.collect_spec_call_reqs(inv, &mut inv_spec_reqs) {
                        self.in_contract = prev_in_contract;
                        return Err((inv.span, m));
                    }
                    let f = f.unwrap();
                    inv_strs.push(f.to_string());
                    inv_list.push(f);
                }
                let inv_start = self.mark_invariants(invariants, &inv_list, Why::InvariantStart);
                let inv_turn = self.mark_invariants(invariants, &inv_list, Why::InvariantTurn);
                self.in_contract = prev_in_contract;
                let inv_conj = Formula::and(inv_list);
                let inv_wf = Formula::and(inv_spec_reqs);
                let dec_term = self.lift_term(dec_expr).map_err(|m| (dec_expr.span, m))?;
                if !self.in_termination_wp {
                    self.loop_summaries.push(LoopCertSummary {
                        invariants: inv_strs,
                        decreases: dec_term.to_string(),
                    });
                }

                // Collect ALL variables AND arrays modified by the loop body and create fresh havoc symbols!
                let mut mod_vars = BTreeSet::new();
                let mut mod_arrays = BTreeSet::new();
                let mut mod_arrays_by_call = BTreeSet::new();
                collect_modified(
                    body,
                    &self.structs,
                    &self.methods,
                    &self.var_struct_tys,
                    &mut mod_vars,
                    &mut mod_arrays,
                    &mut mod_arrays_by_call,
                );
                // Separate `inout` call args cleanly into arrays vs scalars based on known context types.
                let mut real_mod_arrays = BTreeSet::new();
                let mut real_mod_vars = BTreeSet::new();
                for a in &mod_arrays {
                    if self.arr_bounds.contains_key(a)
                        || self.array_lens.contains_key(a)
                        || self.opaque_buf_vars.contains(a)
                        || !mod_vars.contains(a)
                    {
                        real_mod_arrays.insert(a.clone());
                    }
                }
                for v in &mod_vars {
                    if !real_mod_arrays.contains(v) {
                        real_mod_vars.insert(v.clone());
                    }
                }
                mod_vars = real_mod_vars;
                mod_arrays = real_mod_arrays;

                let mut havoc_map: BTreeMap<String, String> = BTreeMap::new();
                let mut havoc_arr_map: BTreeMap<String, String> = BTreeMap::new();
                let mut havoc_bounds: Vec<Formula> = Vec::new();
                let mut mod_enums: Vec<(String, EnumSchema)> = Vec::new();

                for v in &mod_vars {
                    if let Some(schema) = self.var_enum_tys.get(v).cloned() {
                        let tv = enum_tag_var(v);
                        let ftv = self.fresh_var(&tv);
                        havoc_map.insert(tv, ftv.clone());
                        let mut fps: Vec<Vec<String>> = Vec::with_capacity(schema.variants.len());
                        for (vi, (_, ptys)) in schema.variants.iter().enumerate() {
                            let mut vps = Vec::with_capacity(ptys.len());
                            for pi in 0..ptys.len() {
                                let pv = schema.slot_var(v, vi, pi);
                                let fpv = self.fresh_var(&pv);
                                havoc_map.insert(pv, fpv.clone());
                                vps.push(fpv);
                            }
                            fps.push(vps);
                        }
                        havoc_bounds.extend(enum_domain_axioms_for(
                            &ftv,
                            |vi, pi| fps[vi][pi].clone(),
                            &schema,
                        ));
                        mod_enums.push((v.clone(), schema));
                    } else {
                        let fv = self.fresh_var(v);
                        if let Some(&it) = self.var_int_tys.get(v) {
                            let (lo, hi) = it.bounds();
                            havoc_bounds.push(Formula::Ge(Term::var(&fv), Term::big(lo)));
                            havoc_bounds.push(Formula::Le(Term::var(&fv), Term::big(hi)));
                        } else if self.unsigned_vars.contains(v) {
                            havoc_bounds.push(Formula::Ge(Term::var(&fv), Term::int(0)));
                            havoc_bounds.push(Formula::Le(Term::var(&fv), Term::int(U64_MAX)));
                        }
                        havoc_map.insert(v.clone(), fv);
                    }
                }
                for arr in &mod_arrays {
                    let fa = self.fresh_var(arr);
                    if let Some(b) = self.arr_bounds.get(arr).cloned() {
                        self.arr_bounds.insert(fa.clone(), b);
                    }
                    if let Some(&eit) = self.arr_elem_int_tys.get(arr) {
                        self.arr_elem_int_tys.insert(fa.clone(), eit);
                    }
                    if self.opaque_buf_vars.contains(arr) {
                        self.opaque_buf_vars.insert(fa.clone());
                    }
                    if let Some(&len) = self.array_lens.get(arr) {
                        self.array_lens.insert(fa.clone(), len);
                        havoc_bounds.push(Formula::Eq(Term::Len(fa.clone()), Term::int(len as i128)));
                    } else if !mod_arrays_by_call.contains(arr) {
                        // Only index stores `arr[i] = v` occurred: length is guaranteed unchanged.
                        havoc_bounds.push(Formula::Eq(Term::Len(fa.clone()), Term::Len(arr.clone())));
                    } else {
                        // Passed `inout` to a call inside the loop: `Buf` length may change!
                        havoc_bounds.push(Formula::Ge(Term::Len(fa.clone()), Term::int(0)));
                        havoc_bounds.push(Formula::Le(Term::Len(fa.clone()), Term::int(U64_MAX)));
                    }
                    havoc_arr_map.insert(arr.clone(), fa);
                }

                let apply_havoc = |mut f: Formula| -> Formula {
                    for (v, fv) in &havoc_map {
                        f = f.subst(v, &Term::var(fv));
                    }
                    for (a, fa) in &havoc_arr_map {
                        f = f.subst_slice(a, fa);
                    }
                    f
                };
                let apply_havoc_term = |mut t: Term| -> Term {
                    for (v, fv) in &havoc_map {
                        t = t.subst(v, &Term::var(fv));
                    }
                    for (a, fa) in &havoc_arr_map {
                        t = t.subst_slice(a, fa);
                    }
                    t
                };

                let inv_h = apply_havoc(inv_conj.clone());
                let guard_h = apply_havoc(guard.clone());

                // Inside an outer loop's termination WP, inner loop base/guard/preservation/termination
                // are already verified in the outer loop's preservation WP; summarize normal exit
                // AND (if the inner loop contains `break`/`continue`) check all early-exit / outer-continue
                // paths against `post` / enclosing termination frames!
                if self.in_termination_wp {
                    let mut exit_ant = havoc_bounds.clone();
                    exit_ant.push(inv_h.clone());
                    exit_ant.push(Formula::not(guard_h.clone()));
                    let exit_impl =
                        Formula::implies(Formula::and(exit_ant), apply_havoc(post.clone()));
                    if block_contains_break_or_continue(body) {
                        self.loop_stack.push(LoopWpFrame {
                            label: label.clone(),
                            break_post: post,
                            cont_post: Formula::True,
                        });
                        let wp_body_term = self.wp_block(body, Formula::True);
                        self.loop_stack.pop();
                        let wp_body_term = wp_body_term?;
                        let mut body_ant = havoc_bounds;
                        body_ant.push(inv_h);
                        body_ant.push(guard_h);
                        let body_impl =
                            Formula::implies(Formula::and(body_ant), apply_havoc(wp_body_term));
                        return Ok(Formula::and(vec![body_impl, exit_impl]));
                    }
                    return Ok(exit_impl);
                }

                let mut obligations: Vec<Formula> = Vec::with_capacity(5);

                // 0. Loop entry base case: `inv` (and its `spec fn` preconditions) holds before entering the loop.
                if inv_wf != Formula::True {
                    obligations.push(inv_wf.clone());
                }
                obligations.push(inv_start);

                // 1. Loop guard arithmetic safety: `havoc_bounds ∧ inv[havoc] => arith_safety(cond)[havoc]`
                let mut guard_safety = Vec::new();
                self.collect_arith_safety(cond, &mut guard_safety)
                    .map_err(|m| (cond.span, m))?;
                if !guard_safety.is_empty() {
                    let mut gs_ant = havoc_bounds.clone();
                    gs_ant.push(inv_h.clone());
                    obligations.push(Formula::implies(
                        Formula::and(gs_ant),
                        apply_havoc(Formula::and(guard_safety)),
                    ));
                }

                // 2. Inductive preservation:
                //    `havoc_bounds ∧ inv[havoc] ∧ guard[havoc] => wp(body, inv_wf ∧ inv ∧ width_bounds)[havoc]`
                //    `break` jumps directly to `post` (without `!guard`), `continue` jumps to `preserve_target`.
                let mut preserve_target = Vec::new();
                if inv_wf != Formula::True {
                    preserve_target.push(inv_wf);
                }
                preserve_target.push(inv_turn);
                for v in &mod_vars {
                    if self.var_enum_tys.contains_key(v) {
                        continue;
                    }
                    if let Some(&it) = self.var_int_tys.get(v) {
                        let (lo, hi) = it.bounds();
                        preserve_target.push(Formula::Ge(Term::var(v), Term::big(lo)));
                        preserve_target.push(Formula::Le(Term::var(v), Term::big(hi)));
                    } else if self.unsigned_vars.contains(v) {
                        preserve_target.push(Formula::Ge(Term::var(v), Term::int(0)));
                    }
                }
                for (ev, schema) in &mod_enums {
                    preserve_target.extend(enum_domain_axioms(ev, schema));
                }
                let cont_post = Formula::and(preserve_target);
                self.loop_stack.push(LoopWpFrame {
                    label: label.clone(),
                    break_post: post.clone(),
                    cont_post: cont_post.clone(),
                });
                let wp_body_inv = self.wp_block(body, cont_post);
                self.loop_stack.pop();
                let wp_body_inv = wp_body_inv?;
                let mut preserve_ant = havoc_bounds.clone();
                preserve_ant.push(inv_h.clone());
                preserve_ant.push(guard_h.clone());
                obligations.push(Formula::implies(
                    Formula::and(preserve_ant),
                    apply_havoc(wp_body_inv),
                ));

                // 3. Termination (checks NO wraparound in `decreases`, `dec >= 0`, and strict decrease `dec' < dec`
                //    on BOTH normal end-of-body AND `continue`! `break` and outer jumps exit this loop -> `True`.)
                let mut dec_safety = Vec::new();
                self.collect_arith_safety(dec_expr, &mut dec_safety)
                    .map_err(|m| (dec_expr.span, m))?;
                let dec_old = apply_havoc_term(dec_term.clone());
                let dec_after_goal = Formula::and(vec![
                    Formula::and(dec_safety.clone()),
                    Formula::Ge(dec_term.clone(), Term::int(0)),
                    self.mark_expr(dec_expr, Formula::Lt(dec_term, dec_old.clone()), Why::Decreases),
                ]);
                let saved_loop_stack = std::mem::take(&mut self.loop_stack);
                for outer in &saved_loop_stack {
                    self.loop_stack.push(LoopWpFrame {
                        label: outer.label.clone(),
                        break_post: Formula::True,
                        cont_post: Formula::True,
                    });
                }
                self.loop_stack.push(LoopWpFrame {
                    label: label.clone(),
                    break_post: Formula::True,
                    cont_post: dec_after_goal.clone(),
                });
                let prev_term_flag = self.in_termination_wp;
                self.in_termination_wp = true;
                let wp_dec_lt = self.wp_block(body, dec_after_goal);
                self.in_termination_wp = prev_term_flag;
                self.loop_stack = saved_loop_stack;
                let wp_dec_lt = wp_dec_lt?;

                let mut term_ant = havoc_bounds.clone();
                term_ant.push(inv_h.clone());
                term_ant.push(guard_h.clone());
                let mut term_goals = Vec::new();
                if !dec_safety.is_empty() {
                    term_goals.push(apply_havoc(Formula::and(dec_safety)));
                }
                term_goals.push(Formula::Ge(dec_old, Term::int(0)));
                term_goals.push(apply_havoc(wp_dec_lt));
                obligations.push(Formula::implies(
                    Formula::and(term_ant),
                    Formula::and(term_goals),
                ));

                // 4. Loop exit continuation: `(havoc_bounds ∧ inv[havoc] ∧ !guard[havoc]) => post[havoc]`
                let mut exit_ant = havoc_bounds;
                exit_ant.push(inv_h);
                exit_ant.push(Formula::not(guard_h));
                obligations.push(Formula::implies(
                    Formula::and(exit_ant),
                    apply_havoc(post),
                ));

                Ok(Formula::and(obligations))
            }

            Stmt::Expr { expr, .. } => self.wp_assign_expr(&AssignTarget::None, expr, post),

            Stmt::IfLet { pat, scrutinee, then_blk, else_blk, span } => {
                self.wp_if_let(&AssignTarget::None, pat, scrutinee, then_blk, else_blk.as_ref(), *span, post)
            }

            Stmt::Provide { body, .. } => self.wp_block(body, post),

            Stmt::ForRange { label, var, lo, hi, invariants, body, span } => {
                let lo_t = self.lift_term(lo).map_err(|m| (lo.span, m))?;
                let hi_t = self.lift_term(hi).map_err(|m| (hi.span, m))?;

                let prev_in_contract = self.in_contract;
                self.in_contract = true;
                let mut inv_list = Vec::with_capacity(invariants.len());
                let mut inv_spec_reqs = Vec::new();
                let mut inv_strs = Vec::with_capacity(invariants.len());
                for inv in invariants {
                    let f = self.lift_formula(inv);
                    if let Err(m) = f {
                        self.in_contract = prev_in_contract;
                        return Err((inv.span, m));
                    }
                    if let Err(m) = self.collect_spec_call_reqs(inv, &mut inv_spec_reqs) {
                        self.in_contract = prev_in_contract;
                        return Err((inv.span, m));
                    }
                    let f = f.unwrap();
                    inv_strs.push(f.to_string());
                    inv_list.push(f);
                }
                let inv_start = self.mark_invariants(invariants, &inv_list, Why::InvariantStart);
                let inv_turn = self.mark_invariants(invariants, &inv_list, Why::InvariantTurn);
                self.in_contract = prev_in_contract;
                let inv_conj = Formula::and(inv_list);
                let inv_wf = Formula::and(inv_spec_reqs);
                if !self.in_termination_wp {
                    self.loop_summaries.push(LoopCertSummary {
                        invariants: inv_strs,
                        decreases: Term::sub(hi_t.clone(), Term::var(var)).to_string(),
                    });
                }

                // Collect ALL variables AND arrays modified by the loop body and create fresh havoc symbols!
                let mut mod_vars = BTreeSet::new();
                let mut mod_arrays = BTreeSet::new();
                let mut mod_arrays_by_call = BTreeSet::new();
                collect_modified(
                    body,
                    &self.structs,
                    &self.methods,
                    &self.var_struct_tys,
                    &mut mod_vars,
                    &mut mod_arrays,
                    &mut mod_arrays_by_call,
                );
                let mut real_mod_arrays = BTreeSet::new();
                let mut real_mod_vars = BTreeSet::new();
                for a in &mod_arrays {
                    if self.arr_bounds.contains_key(a)
                        || self.array_lens.contains_key(a)
                        || self.opaque_buf_vars.contains(a)
                        || !mod_vars.contains(a)
                    {
                        real_mod_arrays.insert(a.clone());
                    }
                }
                for v in &mod_vars {
                    if !real_mod_arrays.contains(v) {
                        real_mod_vars.insert(v.clone());
                    }
                }
                mod_vars = real_mod_vars;
                mod_arrays = real_mod_arrays;

                if mod_vars.contains(var) || mod_arrays.contains(var) {
                    return Err((
                        *span,
                        format!("cannot mutate `for` loop variable `{var}` inside loop body"),
                    ));
                }

                let var_h = self.fresh_var(var);
                let mut havoc_map: BTreeMap<String, String> = BTreeMap::new();
                let mut havoc_arr_map: BTreeMap<String, String> = BTreeMap::new();
                let mut havoc_bounds: Vec<Formula> = Vec::new();
                let mut mod_enums: Vec<(String, EnumSchema)> = Vec::new();

                for v in &mod_vars {
                    if let Some(schema) = self.var_enum_tys.get(v).cloned() {
                        let tv = enum_tag_var(v);
                        let ftv = self.fresh_var(&tv);
                        havoc_map.insert(tv, ftv.clone());
                        let mut fps: Vec<Vec<String>> = Vec::with_capacity(schema.variants.len());
                        for (vi, (_, ptys)) in schema.variants.iter().enumerate() {
                            let mut vps = Vec::with_capacity(ptys.len());
                            for pi in 0..ptys.len() {
                                let pv = schema.slot_var(v, vi, pi);
                                let fpv = self.fresh_var(&pv);
                                havoc_map.insert(pv, fpv.clone());
                                vps.push(fpv);
                            }
                            fps.push(vps);
                        }
                        havoc_bounds.extend(enum_domain_axioms_for(
                            &ftv,
                            |vi, pi| fps[vi][pi].clone(),
                            &schema,
                        ));
                        mod_enums.push((v.clone(), schema));
                    } else {
                        let fv = self.fresh_var(v);
                        if let Some(&it) = self.var_int_tys.get(v) {
                            let (vlo, vhi) = it.bounds();
                            havoc_bounds.push(Formula::Ge(Term::var(&fv), Term::big(vlo)));
                            havoc_bounds.push(Formula::Le(Term::var(&fv), Term::big(vhi)));
                        } else if self.unsigned_vars.contains(v) {
                            havoc_bounds.push(Formula::Ge(Term::var(&fv), Term::int(0)));
                            havoc_bounds.push(Formula::Le(Term::var(&fv), Term::int(U64_MAX)));
                        }
                        havoc_map.insert(v.clone(), fv);
                    }
                }
                for arr in &mod_arrays {
                    let fa = self.fresh_var(arr);
                    if let Some(b) = self.arr_bounds.get(arr).cloned() {
                        self.arr_bounds.insert(fa.clone(), b);
                    }
                    if let Some(&eit) = self.arr_elem_int_tys.get(arr) {
                        self.arr_elem_int_tys.insert(fa.clone(), eit);
                    }
                    if self.opaque_buf_vars.contains(arr) {
                        self.opaque_buf_vars.insert(fa.clone());
                    }
                    if let Some(&len) = self.array_lens.get(arr) {
                        self.array_lens.insert(fa.clone(), len);
                        havoc_bounds.push(Formula::Eq(Term::Len(fa.clone()), Term::int(len as i128)));
                    } else if !mod_arrays_by_call.contains(arr) {
                        havoc_bounds.push(Formula::Eq(Term::Len(fa.clone()), Term::Len(arr.clone())));
                    } else {
                        havoc_bounds.push(Formula::Ge(Term::Len(fa.clone()), Term::int(0)));
                        havoc_bounds.push(Formula::Le(Term::Len(fa.clone()), Term::int(U64_MAX)));
                    }
                    havoc_arr_map.insert(arr.clone(), fa);
                }

                let apply_havoc_mod = |mut f: Formula| -> Formula {
                    for (v, fv) in &havoc_map {
                        f = f.subst(v, &Term::var(fv));
                    }
                    for (a, fa) in &havoc_arr_map {
                        f = f.subst_slice(a, fa);
                    }
                    f
                };
                let apply_havoc_mod_term = |mut t: Term| -> Term {
                    for (v, fv) in &havoc_map {
                        t = t.subst(v, &Term::var(fv));
                    }
                    for (a, fa) in &havoc_arr_map {
                        t = t.subst_slice(a, fa);
                    }
                    t
                };
                let apply_havoc = |f: Formula| -> Formula {
                    apply_havoc_mod(f.subst(var, &Term::var(&var_h)))
                };

                // `lo` and `hi` are evaluated ONCE before entering the loop.
                // Snapshot them if either depends on a variable/array mutated in the body.
                let mut snap_eqs = Vec::new();
                let lo_bound = if apply_havoc_mod_term(lo_t.clone()) != lo_t {
                    let s = self.fresh_var("__for_lo");
                    let t = Term::var(&s);
                    snap_eqs.push(Formula::Eq(t.clone(), lo_t.clone()));
                    t
                } else {
                    lo_t.clone()
                };
                let hi_bound = if apply_havoc_mod_term(hi_t.clone()) != hi_t {
                    let s = self.fresh_var("__for_hi");
                    let t = Term::var(&s);
                    snap_eqs.push(Formula::Eq(t.clone(), hi_t.clone()));
                    t
                } else {
                    hi_t.clone()
                };
                let wrap_snaps = |f: Formula| -> Formula {
                    if snap_eqs.is_empty() {
                        f
                    } else {
                        Formula::implies(Formula::and(snap_eqs.clone()), f)
                    }
                };

                let inv_h = apply_havoc(inv_conj.clone());
                let inv_exit_h = apply_havoc_mod(inv_conj.subst(var, &hi_bound));
                let lo_lt_hi = Formula::Lt(lo_bound.clone(), hi_bound.clone());
                let lo_ge_hi = Formula::Ge(lo_bound.clone(), hi_bound.clone());

                if self.in_termination_wp {
                    let zero_iter = Formula::implies(lo_ge_hi, post.clone());
                    let mut exit_ant = vec![lo_lt_hi.clone()];
                    exit_ant.extend(havoc_bounds.clone());
                    exit_ant.push(inv_exit_h);
                    let exit_impl =
                        Formula::implies(Formula::and(exit_ant), apply_havoc_mod(post.clone()));
                    if block_contains_break_or_continue(body) {
                        self.loop_stack.push(LoopWpFrame {
                            label: label.clone(),
                            break_post: post,
                            cont_post: Formula::True,
                        });
                        let wp_body_term = self.wp_block(body, Formula::True);
                        self.loop_stack.pop();
                        let wp_body_term = wp_body_term?;
                        let mut body_ant = vec![lo_lt_hi];
                        body_ant.extend(havoc_bounds);
                        body_ant.push(Formula::Le(lo_bound, Term::var(&var_h)));
                        body_ant.push(Formula::Lt(Term::var(&var_h), hi_bound));
                        body_ant.push(inv_h);
                        let body_impl =
                            Formula::implies(Formula::and(body_ant), apply_havoc(wp_body_term));
                        return Ok(wrap_snaps(Formula::and(vec![zero_iter, body_impl, exit_impl])));
                    }
                    return Ok(wrap_snaps(Formula::and(vec![zero_iter, exit_impl])));
                }

                // 0. Entry range & arithmetic safety for `lo` and `hi` (unsigned 64-bit bounds match SSA lowering).
                let mut entry_safety = Vec::new();
                self.collect_arith_safety_typed(lo, Some(IntType::Usize), &mut entry_safety)
                    .map_err(|m| (lo.span, m))?;
                self.collect_arith_safety_typed(hi, Some(IntType::Usize), &mut entry_safety)
                    .map_err(|m| (hi.span, m))?;
                entry_safety.push(Formula::Ge(lo_t.clone(), Term::int(0)));
                entry_safety.push(Formula::Le(lo_t, Term::int(U64_MAX)));
                entry_safety.push(Formula::Ge(hi_t.clone(), Term::int(0)));
                entry_safety.push(Formula::Le(hi_t, Term::int(U64_MAX)));

                let mut loop_obs = Vec::with_capacity(4);

                // 1. Zero-iteration exit (`lo >= hi` skips the loop entirely -> `post`).
                loop_obs.push(Formula::implies(lo_ge_hi, post.clone()));

                // 2. Non-empty entry base case (`lo < hi => inv[var := lo]`).
                let mut base_goals = Vec::new();
                if inv_wf != Formula::True {
                    base_goals.push(inv_wf.subst(var, &lo_bound));
                }
                base_goals.push(inv_start.subst(var, &lo_bound));
                loop_obs.push(Formula::implies(lo_lt_hi.clone(), Formula::and(base_goals)));

                // 3. Inductive preservation (`lo < hi ∧ havoc_bounds ∧ lo <= var_h < hi ∧ inv_h => wp(body, inv[var := var + 1])_h`).
                //    `break` jumps directly to `post`; `continue` increments `var` by 1 and checks `inv[var := var + 1]`.
                let next_var = Term::add(Term::var(var), Term::int(1));
                let mut preserve_target = Vec::new();
                if inv_wf != Formula::True {
                    preserve_target.push(inv_wf.subst(var, &next_var));
                }
                preserve_target.push(inv_turn.subst(var, &next_var));
                for v in &mod_vars {
                    if self.var_enum_tys.contains_key(v) {
                        continue;
                    }
                    if let Some(&it) = self.var_int_tys.get(v) {
                        let (vlo, vhi) = it.bounds();
                        preserve_target.push(Formula::Ge(Term::var(v), Term::big(vlo)));
                        preserve_target.push(Formula::Le(Term::var(v), Term::big(vhi)));
                    } else if self.unsigned_vars.contains(v) {
                        preserve_target.push(Formula::Ge(Term::var(v), Term::int(0)));
                    }
                }
                for (ev, schema) in &mod_enums {
                    preserve_target.extend(enum_domain_axioms(ev, schema));
                }
                let cont_post = Formula::and(preserve_target);
                self.loop_stack.push(LoopWpFrame {
                    label: label.clone(),
                    break_post: post.clone(),
                    cont_post: cont_post.clone(),
                });
                let wp_body_inv = self.wp_block(body, cont_post);
                self.loop_stack.pop();
                let wp_body_inv = wp_body_inv?;
                let mut preserve_ant = vec![lo_lt_hi.clone()];
                preserve_ant.extend(havoc_bounds.clone());
                preserve_ant.push(Formula::Le(lo_bound, Term::var(&var_h)));
                preserve_ant.push(Formula::Lt(Term::var(&var_h), hi_bound));
                preserve_ant.push(inv_h);
                loop_obs.push(Formula::implies(
                    Formula::and(preserve_ant),
                    apply_havoc(wp_body_inv),
                ));

                // 4. Non-empty normal exit (`lo < hi ∧ havoc_bounds ∧ inv[var := hi]_h => post_h`).
                let mut exit_ant = vec![lo_lt_hi];
                exit_ant.extend(havoc_bounds);
                exit_ant.push(inv_exit_h);
                loop_obs.push(Formula::implies(
                    Formula::and(exit_ant),
                    apply_havoc_mod(post),
                ));

                entry_safety.push(wrap_snaps(Formula::and(loop_obs)));
                Ok(Formula::and(entry_safety))
            }

            Stmt::Scope { span, .. } | Stmt::Spawn { span, .. } => Err((
                *span,
                "concurrent `scope`/`spawn` blocks are not pure and cannot appear in verified functions".to_string(),
            )),

            Stmt::Break(label, span) => {
                let frame = self.lookup_loop_frame(label.as_deref(), "break", *span)?;
                Ok(frame.break_post.clone())
            }

            Stmt::Continue(label, span) => {
                let frame = self.lookup_loop_frame(label.as_deref(), "continue", *span)?;
                Ok(frame.cont_post.clone())
            }

            Stmt::Defer { span, .. } => Err((
                *span,
                "`defer` inside verified functions is not yet supported by WP VCG".to_string(),
            )),

            Stmt::WhileLet { span, .. } => Err((
                *span,
                "`while let` inside verified functions is not yet supported by WP VCG".to_string(),
            )),
        }
    }

    /// Put the value of `init` in the struct variable `dst`. The fields of `init` can read `dst`
    /// (`p = P { x: p.y, y: p.x }`), so all the fields get their new values together.
    fn wp_struct_assign(
        &mut self,
        dst: &str,
        st_name: &str,
        init: &Expr,
        post: Formula,
        obligs: &mut Vec<Formula>,
    ) -> Result<Formula, (Span, String)> {
        let Some(leaves) = flatten_struct_fields(st_name, &self.structs) else {
            return Err((init.span, format!("struct `{st_name}` has unsupported fields in verified code")));
        };
        let new_dst = new_value_var(dst);
        let post = subst_struct_var_to_var(post, dst, &new_dst, &leaves);
        self.wp_struct_init(&new_dst, st_name, init, post, obligs)
    }

    /// Put the array `init` in `dst`. A literal becomes a new array with the values as known facts.
    fn wp_array_value(
        &mut self,
        dst: &str,
        init: &Expr,
        post: Formula,
        obligs: &mut Vec<Formula>,
    ) -> Result<Formula, (Span, String)> {
        let (elems, len) = match &init.kind {
            ExprKind::ArrayLit(es) => (es.iter().collect::<Vec<_>>(), es.len()),
            ExprKind::ArrayRepeat { val, len } => (vec![val.as_ref()], *len),
            _ => {
                return match self.extract_slice_var(init).filter(|a| self.array_lens.contains_key(a)) {
                    Some(src) => Ok(post.subst_slice(dst, &src)),
                    None => Err((init.span, "unsupported array value in verified code".to_string())),
                };
            }
        };
        let name = dst.strip_prefix("__new_").unwrap_or(dst).to_string();
        let Some(&et) = self.arr_elem_int_tys.get(&name) else {
            return Err((init.span, "the elements of an array literal must be integers in verified code".to_string()));
        };
        let mut vals = Vec::with_capacity(elems.len());
        for e in &elems {
            self.collect_arith_safety_typed(e, Some(et), obligs).map_err(|m| (e.span, m))?;
            vals.push(self.lift_term(e).map_err(|m| (e.span, m))?);
        }
        let fresh = self.fresh_var(&name);
        self.array_lens.insert(fresh.clone(), len);
        self.arr_bounds.insert(fresh.clone(), et.bounds());
        self.arr_elem_int_tys.insert(fresh.clone(), et);
        let cell = |idx| Term::Select { arr: fresh.clone(), idx: Box::new(idx) };
        let mut facts = vec![Formula::Eq(Term::Len(fresh.clone()), Term::int(len as i128))];
        if let ExprKind::ArrayRepeat { .. } = &init.kind {
            let k = self.fresh_var("__fill_k");
            let body = Formula::Eq(cell(Term::var(&k)), vals.remove(0));
            facts.push(Formula::forall(k, Term::int(0), Term::int(len as i128), body));
        } else {
            // With constants only, each element is between the smallest and the largest one. This is
            // useful for an index that is not a constant.
            let nums: Option<Vec<_>> = vals.iter().map(|v| if let Term::Int(n) = v { Some(n) } else { None }).collect();
            if let Some((lo, hi)) = nums.and_then(|n| Some(((*n.iter().min()?).clone(), (*n.iter().max()?).clone()))) {
                let k = self.fresh_var("__elem_k");
                let v = cell(Term::var(&k));
                let body = Formula::and(vec![Formula::Ge(v.clone(), Term::Int(lo)), Formula::Le(v, Term::Int(hi))]);
                facts.push(Formula::forall(k, Term::int(0), Term::int(len as i128), body));
            }
            facts.extend(vals.into_iter().enumerate().map(|(i, v)| Formula::Eq(cell(Term::int(i as i128)), v)));
        }
        Ok(Formula::implies(Formula::and(facts), post.subst_slice(dst, &fresh)))
    }

    fn wp_struct_init(
        &mut self,
        target_prefix: &str,
        st_name: &str,
        init: &Expr,
        post: Formula,
        obligs: &mut Vec<Formula>,
    ) -> Result<Formula, (Span, String)> {
        if flatten_struct_fields(st_name, &self.structs).is_none() {
            return Err((
                init.span,
                format!("struct `{st_name}` has unsupported fields in verified code"),
            ));
        }
        if let ExprKind::StructLit { name: lit_name, fields, .. } = &init.kind {
            if lit_name != st_name {
                return Err((
                    init.span,
                    format!("expected struct `{st_name}`, got `{lit_name}`"),
                ));
            }
            let sd = *self.structs.get(st_name).ok_or_else(|| {
                (init.span, format!("unknown struct `{st_name}` in verified code"))
            })?;
            let mut sub = post;
            for (fname, fexpr) in fields {
                let Some((_, fty, _)) = sd.fields.iter().find(|(n, _, _)| n == fname) else {
                    return Err((fexpr.span, format!("unknown field `{st_name}.{fname}`")));
                };
                let fprefix = struct_field_var(target_prefix, fname);
                match fty {
                    TypeExpr::Named(sub_st) if self.structs.contains_key(sub_st) => {
                        let sub_st = sub_st.clone();
                        sub = self.wp_struct_init(&fprefix, &sub_st, fexpr, sub, obligs)?;
                    }
                    TypeExpr::Buf(elem) => {
                        if let ExprKind::Call { callee, type_args, args } = &fexpr.kind {
                            let ctor_info = parse_buf_ctor(callee, type_args).or_else(|| {
                                let et = IntType::from_type_expr(elem)?;
                                if type_args.is_empty() {
                                    match callee.as_str() {
                                        "Buf::new" => Some((et, "new")),
                                        "Buf::with_cap" => Some((et, "with_cap")),
                                        _ => None,
                                    }
                                } else {
                                    None
                                }
                            });
                            if let Some((ctor_et, method)) = ctor_info {
                                if (method == "new" && args.is_empty())
                                    || (method == "with_cap" && args.len() == 1)
                                {
                                    if method == "with_cap" {
                                        self.collect_arith_safety_typed(
                                            &args[0].expr,
                                            Some(IntType::Usize),
                                            obligs,
                                        )
                                        .map_err(|m| (args[0].expr.span, m))?;
                                    }
                                    let fresh_b = self.fresh_var(fprefix.strip_prefix("__new_").unwrap_or(&fprefix));
                                    self.arr_bounds.insert(fresh_b.clone(), ctor_et.bounds());
                                    self.arr_elem_int_tys.insert(fresh_b.clone(), ctor_et);
                                    sub = Formula::implies(
                                        Formula::Eq(Term::Len(fresh_b.clone()), Term::int(0)),
                                        sub.subst_slice(&fprefix, &fresh_b),
                                    );
                                    continue;
                                }
                            }
                        }
                        let Some(src_arr) = self.extract_slice_var(fexpr) else {
                            return Err((
                                fexpr.span,
                                format!("buffer field `{st_name}.{fname}` initializer must be a named variable, field, or `Buf::new()`"),
                            ));
                        };
                        sub = sub.subst_slice(&fprefix, &src_arr);
                    }
                    TypeExpr::Array(_, _) => sub = self.wp_array_value(&fprefix, fexpr, sub, obligs)?,
                    TypeExpr::Slice(_) => {
                        let Some(src_arr) = self.extract_slice_var(fexpr) else {
                            return Err((
                                fexpr.span,
                                format!("slice field `{st_name}.{fname}` initializer must be a named variable or field"),
                            ));
                        };
                        sub = sub.subst_slice(&fprefix, &src_arr);
                    }
                    _ => {
                        let fit = IntType::from_type_expr(fty);
                        self.collect_arith_safety_typed(fexpr, fit, obligs)
                            .map_err(|m| (fexpr.span, m))?;
                        let val = self.lift_term(fexpr).map_err(|m| (fexpr.span, m))?;
                        sub = sub.subst(&fprefix, &val);
                    }
                }
            }
            return Ok(sub);
        }
        if let Some((src_prefix, src_st)) = self.resolve_struct_expr(init) {
            if src_st != st_name {
                return Err((
                    init.span,
                    format!("expected struct `{st_name}`, got `{src_st}`"),
                ));
            }
            let leaves = flatten_struct_fields(st_name, &self.structs).unwrap();
            return Ok(subst_struct_var_to_var(post, target_prefix, &src_prefix, &leaves));
        }
        Err((
            init.span,
            format!("unsupported struct `{st_name}` initializer in verified code"),
        ))
    }

    fn wp_assign_field_path(
        &mut self,
        root: &str,
        path: &[String],
        fspan: Span,
        value: &Expr,
        post: Formula,
    ) -> Result<Formula, (Span, String)> {
        let Some(st) = self.var_struct_tys.get(root).cloned() else {
            return Err((fspan, format!("unknown struct variable `{root}` in field assignment")));
        };
        let Some(kind) = resolve_field_path_type(&st, path, &self.structs) else {
            return Err((
                fspan,
                format!("unknown or unsupported field `{}.{}` on struct `{st}`", root, path.join(".")),
            ));
        };
        let fv = struct_path_var(root, path);
        match kind {
            ResolvedFieldKind::Scalar(fit) => {
                if let ExprKind::Call { callee, args, .. } = &value.kind {
                    if let Some(&cf) = self.fn_contracts.get(callee) {
                        return self.wp_modular_call(Some(&fv), cf, args, value.span, post);
                    }
                }
                if let ExprKind::MethodCall { receiver, method, args, .. } = &value.kind {
                    if let Some(mf) = self.lookup_user_method(receiver, method) {
                        return self.wp_modular_method_call(Some(&fv), receiver, mf, args, value.span, post);
                    }
                }
                let expected = self.var_int_tys.get(&fv).copied().or(Some(fit));
                let val = self.lift_term(value).map_err(|m| (value.span, m))?;
                let sub = post.subst(&fv, &val);
                self.with_arith_safety_typed(value, expected, sub)
            }
            ResolvedFieldKind::Struct(sub_st) => {
                self.wp_assign_expr(&AssignTarget::Struct(&fv, sub_st), value, post)
            }
            ResolvedFieldKind::Array => self.wp_assign_expr(&AssignTarget::Array(&fv), value, post),
            ResolvedFieldKind::Slice => {
                let Some(src_arr) = self.extract_slice_var(value) else {
                    return Err((
                        fspan,
                        format!("unsupported assignment to buffer/slice field `{}.{}`", root, path.join(".")),
                    ));
                };
                Ok(post.subst_slice(&fv, &src_arr))
            }
        }
    }

    fn wp_store_array(
        &mut self,
        base: &str,
        index: &Expr,
        value: &Expr,
        ispan: Span,
        post: Formula,
    ) -> Result<Formula, (Span, String)> {
        // Sound McCarthy array-store WP rule:
        //   `wp(arr[i] = v, Q) = arith_safety(i, v) ∧ (0 <= i < arr.len) ∧ Q[arr[j] := ite(j == i, v, arr[j])]`
        // When `Q` references a recursive `spec fn` over `base`, introduce a fresh post-store
        // array snapshot with exact McCarthy frame hypotheses so recursive `spec fn`s are never stale!
        let idx_t = self.lift_term(index).map_err(|m| (index.span, m))?;
        let val_t = self.lift_term(value).map_err(|m| (value.span, m))?;
        let updated = if post.mentions_specfn_slice(base) {
            let post_arr = self.fresh_var(base);
            if let Some(b) = self.arr_bounds.get(base).cloned() {
                self.arr_bounds.insert(post_arr.clone(), b);
            }
            if let Some(&eit) = self.arr_elem_int_tys.get(base) {
                self.arr_elem_int_tys.insert(post_arr.clone(), eit);
            }
            if let Some(&len) = self.array_lens.get(base) {
                self.array_lens.insert(post_arr.clone(), len);
            }
            let frame_j = self.fresh_var("__store_j");
            let frame = Formula::and(vec![
                Formula::Eq(self.arr_len_term(&post_arr), self.arr_len_term(base)),
                Formula::Eq(
                    Term::Select { arr: post_arr.clone(), idx: Box::new(idx_t.clone()) },
                    val_t,
                ),
                Formula::forall(
                    frame_j.clone(),
                    Term::int(0),
                    self.arr_len_term(base),
                    Formula::implies(
                        Formula::Ne(Term::var(&frame_j), idx_t.clone()),
                        Formula::Eq(
                            Term::Select { arr: post_arr.clone(), idx: Box::new(Term::var(&frame_j)) },
                            Term::Select { arr: base.to_string(), idx: Box::new(Term::var(&frame_j)) },
                        ),
                    ),
                ),
            ]);
            Formula::implies(frame, post.subst_slice(base, &post_arr))
        } else {
            let rp_fresh = if post.mentions_range_prod_slice(base) {
                let fa = self.fresh_var(base);
                if let Some(b) = self.arr_bounds.get(base).cloned() {
                    self.arr_bounds.insert(fa.clone(), b);
                }
                if let Some(&eit) = self.arr_elem_int_tys.get(base) {
                    self.arr_elem_int_tys.insert(fa.clone(), eit);
                }
                fa
            } else {
                String::new()
            };
            post.subst_select(base, &idx_t, &val_t, &rp_fresh)
        };
        let mut obligs = Vec::new();
        self.collect_arith_safety_typed(index, Some(IntType::Usize), &mut obligs)
            .map_err(|m| (index.span, m))?;
        let elem_ty = self.arr_elem_int_tys.get(base).copied();
        self.collect_arith_safety_typed(value, elem_ty, &mut obligs)
            .map_err(|m| (value.span, m))?;
        obligs.push(Formula::Ge(idx_t.clone(), Term::int(0)));
        obligs.push(Formula::Lt(idx_t, self.arr_len_term(base)));
        let _ = ispan;
        obligs.push(updated);
        Ok(Formula::and(obligs))
    }
}

fn has_unguarded_positive_exists(f: &Formula) -> bool {
    match f {
        Formula::Exists { .. } => true,
        Formula::And(fs) => fs.iter().any(has_unguarded_positive_exists),
        Formula::Implies(_, b) => has_unguarded_positive_exists(b),
        _ => false,
    }
}

/// Apply an explicit witness term `w` to the first positive `Formula::Exists` obligation in `f`:
/// replaces `∃ var ∈ [lo, hi). body` with `(lo <= w) ∧ (w < hi) ∧ body[var := w]`.
pub(super) fn apply_witness_to_formula(f: Formula, w: &Term) -> Result<Formula, String> {
    match f {
        Formula::Exists { var, lo, hi, body } => Ok(Formula::and(vec![
            Formula::Le(lo, w.clone()),
            Formula::Lt(w.clone(), hi),
            body.subst(&var, w),
        ])),
        Formula::Implies(a, b) => Ok(Formula::implies(*a, apply_witness_to_formula(*b, w)?)),
        Formula::And(fs) => {
            let mut applied = false;
            let mut out = Vec::with_capacity(fs.len());
            for sub in fs {
                if !applied && has_unguarded_positive_exists(&sub) {
                    out.push(apply_witness_to_formula(sub, w)?);
                    applied = true;
                } else {
                    out.push(sub);
                }
            }
            if !applied {
                return Err("`witness` requires an `exists` postcondition or obligation".to_string());
            }
            Ok(Formula::and(out))
        }
        other => Err(format!(
            "`witness` requires an `exists` postcondition or obligation, got `{other}`"
        )),
    }
}
