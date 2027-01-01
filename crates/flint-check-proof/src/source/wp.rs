//! Independent weakest-precondition (WP) verification-condition generator for verified `fn`s.

use crate::{BigInt, BinOp, CmpOp, Formula, Term};
use std::collections::{BTreeMap, BTreeSet};

use super::analysis::collect_modified;
use super::ast::{
    AstBlock, AstExpr, AstMatchArm, AstPat, AstStmt, EnumSchema, PayTy, FnContract, IntTy,
    ParsedTheorem, ResolvedFieldKind, RetTy, StructFieldTy, U64_MAX, enum_domain_axioms,
    enum_domain_axioms_for, enum_tag_var, extract_ast_field_chain,
    flatten_struct_fields, old_enum_tag_var, parse_buf_ctor_name,
    new_value_var,
    parse_opaque_buf_ctor_name, resolve_field_path_type, struct_field_var, struct_path_var,
    subst_enum_var_to_ctor, subst_enum_var_to_var, subst_struct_var_to_var,
};
use super::lift::{EnumExprVal, LiftCtx, struct_leaf_expr, value_arms};
use super::replay::ReplayCtx;
use super::simd::SimdEnvSnapshot;

#[derive(Clone, Debug)]
pub(super) struct LoopWpFrame {
    pub(super) label: Option<String>,
    pub(super) break_post: Formula,
    pub(super) cont_post: Formula,
}

fn implies_f(a: Formula, b: Formula) -> Formula {
    match (&a, &b) {
        (Formula::False, _) | (_, Formula::True) => Formula::True,
        (Formula::True, _) => b,
        _ => Formula::Implies(Box::new(a), Box::new(b)),
    }
}

fn block_has_break_or_continue(blk: &AstBlock) -> bool {
    for s in &blk.stmts {
        match s {
            AstStmt::Break(_) | AstStmt::Continue(_) => return true,
            AstStmt::If { then_b, else_b, .. } | AstStmt::IfLet { then_b, else_b, .. } => {
                if block_has_break_or_continue(then_b)
                    || else_b.as_ref().is_some_and(block_has_break_or_continue)
                {
                    return true;
                }
            }
            AstStmt::While { body, .. } | AstStmt::ForRange { body, .. } => {
                if block_has_break_or_continue(body) {
                    return true;
                }
            }
            AstStmt::Expr(e) => {
                if expr_has_break_or_continue(e) {
                    return true;
                }
            }
            _ => {}
        }
    }
    blk.tail.as_deref().is_some_and(expr_has_break_or_continue)
}

fn expr_has_break_or_continue(e: &AstExpr) -> bool {
    match e {
        AstExpr::If { then_b, else_b, .. } | AstExpr::IfLet { then_b, else_b, .. } => {
            block_has_break_or_continue(then_b)
                || else_b.as_ref().is_some_and(block_has_break_or_continue)
        }
        AstExpr::Match { arms, .. } => arms.iter().any(|a| expr_has_break_or_continue(&a.body)),
        AstExpr::Block(inner) => block_has_break_or_continue(inner),
        _ => false,
    }
}

type MatchScrutineeInfo = (Option<EnumExprVal>, Option<Term>, Vec<Formula>);

#[derive(Clone)]
enum AssignTarget<'t> {
    Array(&'t str),
    None,
    Scalar(&'t str, Option<IntTy>),
    Struct(&'t str, String),
    Enum(&'t str, EnumSchema),
    Buf(&'t str, Option<IntTy>),
}

enum PatBindVal {
    Scalar(Term),
    EnumVar { src: String, is_old: bool, schema: EnumSchema },
    EnumCtor { schema: EnumSchema, vi: usize, payloads: Vec<Term> },
    /// The names of the fields of a struct and their values.
    Struct(Vec<(String, Term)>),
}

fn apply_pat_binds_cp(mut f: Formula, binds: &[(String, PatBindVal)]) -> Formula {
    for (name, bv) in binds {
        match bv {
            PatBindVal::Scalar(t) => { f = f.subst(name, t); }
            PatBindVal::EnumVar { src, is_old, schema } => {
                if *is_old {
                    f = f.subst(&enum_tag_var(name), &Term::Var(old_enum_tag_var(src)));
                    for (vi, (_, ptys)) in schema.variants.iter().enumerate() {
                        for pi in 0..ptys.len() {
                            f = f.subst(&schema.slot_var(name, vi, pi), &Term::Var(schema.old_slot_var(src, vi, pi)));
                        }
                    }
                } else {
                    f = subst_enum_var_to_var(f, name, src, schema);
                }
            }
            PatBindVal::EnumCtor { schema, vi, payloads } => { f = subst_enum_var_to_ctor(f, name, schema, *vi, payloads); }
            PatBindVal::Struct(fields) => { for (field, t) in fields { f = f.subst(field, t); } }
        }
    }
    f
}

pub(super) struct FnWpCtx<'a> {
    pub(super) lctx: LiftCtx<'a>,
    pub(super) domain_axioms: Vec<Formula>,
    pub(super) fn_ensures: Formula,
    pub(super) rec_scc: BTreeSet<String>,
    pub(super) arr_bounds: BTreeMap<String, (BigInt, BigInt)>,
    pub(super) verified_thms: &'a BTreeMap<String, &'a ParsedTheorem>,
    pub(super) in_term_wp: bool,
    pub(super) loop_stack: Vec<LoopWpFrame>,
    pub(super) fresh_counter: usize,
}

impl<'a> FnWpCtx<'a> {
    fn lookup_loop(&self, label: Option<&str>, kind: &str) -> Result<&LoopWpFrame, String> {
        match label {
            None => self.loop_stack.last().ok_or_else(|| format!("`{kind}` outside of any loop")),
            Some(lbl) => self
                .loop_stack
                .iter()
                .rev()
                .find(|f| f.label.as_deref() == Some(lbl))
                .ok_or_else(|| format!("unknown loop label `'{lbl}` in `{kind}`")),
        }
    }
    pub(super) fn fresh_var(&mut self, prefix: &str) -> String {
        self.fresh_counter += 1;
        format!("{prefix}__havoc_{}", self.fresh_counter)
    }

    fn lookup_method(&self, recv: &AstExpr, method: &str) -> Option<&'a FnContract> {
        let (_, st) = self.lctx.resolve_struct_expr(recv)?;
        self.lctx.methods.get(&(st, method.to_string()))
    }

    fn with_safety(&self, e: &AstExpr, expected: Option<IntTy>, q: Formula) -> Result<Formula, String> {
        let mut obs = Vec::new();
        self.lctx.collect_arith_safety(e, expected, &mut obs)?;
        if obs.is_empty() { Ok(q) } else { obs.push(q); Ok(Formula::and_f(obs)) }
    }

    fn fn_return_target(&self) -> AssignTarget<'static> {
        match &self.lctx.ret_ty {
            RetTy::Enum(es) => AssignTarget::Enum("result", es.clone()),
            RetTy::Struct(st) => AssignTarget::Struct("result", st.clone()),
            RetTy::Array(..) => AssignTarget::Array("result"),
            RetTy::Buf(et) => AssignTarget::Buf("result", Some(*et)),
            RetTy::OpaqueBuf(_) => AssignTarget::Buf("result", None),
            RetTy::Scalar(it) => AssignTarget::Scalar("result", Some(*it)),
            RetTy::TypeParam(_) => AssignTarget::Scalar("result", None),
            RetTy::Void => AssignTarget::None,
        }
    }

    fn var_assign_target<'t>(&self, name: &'t str) -> AssignTarget<'t> {
        if let Some(es) = self.lctx.var_enum_tys.get(name) {
            AssignTarget::Enum(name, es.clone())
        } else if let Some(st) = self.lctx.var_struct_tys.get(name) {
            AssignTarget::Struct(name, st.clone())
        } else if let Some(&et) = self.lctx.arr_elem_tys.get(name) {
            if self.lctx.arr_lens.contains_key(name) { AssignTarget::Array(name) } else { AssignTarget::Buf(name, Some(et)) }
        } else if self.lctx.arr_lens.contains_key(name) {
            AssignTarget::Array(name)
        } else if self.lctx.opaque_buf_vars.contains(name) {
            AssignTarget::Buf(name, None)
        } else {
            AssignTarget::Scalar(name, self.lctx.var_tys.get(name).copied())
        }
    }

    fn resolve_mut_buf_receiver(&self, expr: &AstExpr) -> Option<String> {
        match expr {
            AstExpr::Var(n) => {
                if !self.lctx.var_struct_tys.contains_key(n)
                    && (self.lctx.arr_elem_tys.contains_key(n) || self.lctx.opaque_buf_vars.contains(n))
                    && !self.lctx.arr_lens.contains_key(n)
                {
                    Some(n.clone())
                } else {
                    None
                }
            }
            AstExpr::Field(_, _) => {
                let (root, path) = extract_ast_field_chain(expr)?;
                if path.is_empty() { return None; }
                let st = self.lctx.var_struct_tys.get(&root)?;
                match resolve_field_path_type(st, &path, self.lctx.structs)? {
                    ResolvedFieldKind::Slice => Some(struct_path_var(&root, &path)),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    pub(super) fn wp_fn_body(&mut self, blk: &AstBlock, post: Formula) -> Result<Formula, String> {
        let target = self.fn_return_target();
        self.wp_block_assign(&target, blk, post)
    }

    fn wp_block(&mut self, blk: &AstBlock, post: Formula) -> Result<Formula, String> {
        self.wp_block_assign(&AssignTarget::None, blk, post)
    }

    fn wp_block_assign(&mut self, target: &AssignTarget<'_>, blk: &AstBlock, post: Formula) -> Result<Formula, String> {
        let orig_simd = self.lctx.simd_env.clone();
        let orig_mask = self.lctx.mask_env.clone();
        let snaps = self.lctx.build_stmt_simd_snapshots(&blk.stmts);
        let tail_snap = snaps.last().cloned().unwrap_or_default();
        self.lctx.simd_env = tail_snap.0;
        self.lctx.mask_env = tail_snap.1;
        let q = if let Some(tail) = &blk.tail { self.wp_assign_expr(target, tail, post)? } else { post };
        let res = self.wp_stmts(&blk.stmts, &snaps, q);
        self.lctx.simd_env = orig_simd;
        self.lctx.mask_env = orig_mask;
        res
    }

    fn resolve_match_scrutinee(&self, scrutinee: &AstExpr) -> Result<MatchScrutineeInfo, String> {
        let mut safety = Vec::new();
        let enum_val = if let Some(s) = self.lctx.infer_enum_schema(scrutinee, None) {
            self.lctx.resolve_enum_expr(scrutinee, Some(&s))?
        } else { None };
        if let Some(EnumExprVal::Ctor { schema, vi, payloads, .. }) = &enum_val {
            let ptys = &schema.variants[*vi].1;
            for (pe, &pit) in payloads.iter().zip(ptys.iter()) {
                self.lctx.collect_arith_safety(pe, Some(pit), &mut safety)?;
            }
            return Ok((enum_val, None, safety));
        }
        if enum_val.is_some() { return Ok((enum_val, None, safety)); }
        self.lctx.collect_arith_safety(scrutinee, None, &mut safety)?;
        Ok((None, Some(self.lctx.lift_term(scrutinee)?), safety))
    }

    fn match_pat_wp_cond_and_binds(
        &self,
        pat: &AstPat,
        enum_val: Option<&EnumExprVal>,
        scalar_term: Option<&Term>,
    ) -> Result<(Formula, Vec<(String, PatBindVal)>), String> {
        let mut binds = Vec::new();
        match pat {
            AstPat::Wildcard => Ok((Formula::True, binds)),
            AstPat::Bind(name) => {
                if name != "_" {
                    if let Some(ev) = enum_val {
                        match ev {
                            EnumExprVal::Var { name: src, is_old, schema } => {
                                binds.push((name.clone(), PatBindVal::EnumVar { src: src.clone(), is_old: *is_old, schema: schema.clone() }));
                            }
                            EnumExprVal::Ctor { schema, vi, payloads, .. } => {
                                let mut pts = Vec::with_capacity(payloads.len());
                                for pe in payloads { pts.push(self.lctx.lift_term(pe)?); }
                                binds.push((name.clone(), PatBindVal::EnumCtor { schema: schema.clone(), vi: *vi, payloads: pts }));
                            }
                        }
                    } else if let Some(st) = scalar_term {
                        binds.push((name.clone(), PatBindVal::Scalar(st.clone())));
                    }
                }
                Ok((Formula::True, binds))
            }
            AstPat::Int(v) => {
                let st = scalar_term.ok_or("integer pattern cannot match enum scrutinee")?;
                Ok((Formula::Cmp(CmpOp::Eq, st.clone(), Term::Int(v.clone())), binds))
            }
            AstPat::Bool(b) => {
                let st = scalar_term.ok_or("bool pattern cannot match enum scrutinee")?;
                Ok((Formula::Cmp(CmpOp::Eq, st.clone(), Term::Int(BigInt::from_i128(i128::from(*b)))), binds))
            }
            AstPat::Variant { enum_name, variant, binds: sub_pats } => {
                let ev = enum_val.ok_or_else(|| format!("variant pattern `{variant}` requires enum scrutinee"))?;
                let schema = ev.schema();
                if !enum_name.is_empty() && enum_name != &schema.base_name && enum_name != &schema.name {
                    return Err(format!("pattern enum `{enum_name}` does not match `{}`", schema.name));
                }
                let (vi, ptys) = schema.variant_info(variant).ok_or_else(|| format!("enum `{}` has no variant `{variant}`", schema.name))?;
                if sub_pats.len() != ptys.len() { return Err(format!("`{}::{variant}` payload count mismatch", schema.name)); }
                let mut conds = vec![Formula::Cmp(CmpOp::Eq, ev.tag_term(), Term::Int(BigInt::from_i128(vi as i128)))];
                for (pi, (sp, pty)) in sub_pats.iter().zip(ptys).enumerate() {
                    if matches!(sp, AstPat::Wildcard) || matches!(sp, AstPat::Bind(n) if n == "_") { continue; }
                    let Some(p_ast) = ev.payload_ast_expr(vi, pi) else { continue };
                    let (sub_enum, sub_term) = match pty {
                        PayTy::Int(_) => (None, Some(self.lctx.lift_term(&p_ast)?)),
                        PayTy::Enum(s) => (self.lctx.resolve_enum_expr(&p_ast, Some(s))?, None),
                        PayTy::Struct(st, leaves) => {
                            let AstPat::Bind(bn) = sp else {
                                return Err(format!("only a name can match the struct `{st}` in a pattern"));
                            };
                            let mut fields = Vec::with_capacity(leaves.len());
                            for (path, _) in leaves {
                                fields.push((struct_path_var(bn, path), self.lctx.lift_term(&struct_leaf_expr(&p_ast, path)?)?));
                            }
                            binds.push((bn.clone(), PatBindVal::Struct(fields)));
                            continue;
                        }
                    };
                    let (c, b) = self.match_pat_wp_cond_and_binds(sp, sub_enum.as_ref(), sub_term.as_ref())?;
                    conds.push(c);
                    binds.extend(b);
                }
                Ok((Formula::and_f(conds), binds))
            }
        }
    }

    fn wp_match(&mut self, target: &AssignTarget<'_>, scrutinee: &AstExpr, arms: &[AstMatchArm], post: Formula) -> Result<Formula, String> {
        if arms.is_empty() { return Err("empty `match` expression in verified fn".into()); }
        let (enum_val, scalar_term, scrut_safety) = self.resolve_match_scrutinee(scrutinee)?;
        let mut prev_no_match: Vec<Formula> = Vec::new();
        let mut obligs: Vec<Formula> = scrut_safety;
        for arm in arms {
            let (pat_cond, pat_binds) = self.match_pat_wp_cond_and_binds(&arm.pat, enum_val.as_ref(), scalar_term.as_ref())?;
            let pat_hit = if prev_no_match.is_empty() {
                pat_cond.clone()
            } else {
                let mut v = prev_no_match.clone();
                v.push(pat_cond.clone());
                Formula::and_f(v)
            };
            let arm_hit = if let Some(g) = &arm.guard {
                let mut gs = Vec::new();
                self.lctx.collect_arith_safety(g, Some(IntTy::Bool), &mut gs)?;
                if !gs.is_empty() {
                    let gs_sub = apply_pat_binds_cp(Formula::and_f(gs), &pat_binds);
                    obligs.push(Formula::Implies(Box::new(pat_hit.clone()), Box::new(gs_sub)));
                }
                let gf_sub = apply_pat_binds_cp(self.lctx.lift_formula(g)?, &pat_binds);
                prev_no_match.push(Formula::not_f(Formula::and_f(vec![pat_cond, gf_sub.clone()])));
                Formula::and_f(vec![pat_hit, gf_sub])
            } else {
                prev_no_match.push(Formula::not_f(pat_cond));
                pat_hit
            };
            let wp_body = self.wp_assign_expr(target, &arm.body, post.clone())?;
            obligs.push(Formula::Implies(Box::new(arm_hit), Box::new(apply_pat_binds_cp(wp_body, &pat_binds))));
        }
        obligs.push(Formula::Implies(Box::new(Formula::and_f(prev_no_match)), Box::new(Formula::False)));
        Ok(Formula::and_f(obligs))
    }

    fn wp_if_let(
        &mut self,
        target: &AssignTarget<'_>,
        pat: &AstPat,
        scrutinee: &AstExpr,
        then_b: &AstBlock,
        else_b: Option<&AstBlock>,
        post: Formula,
    ) -> Result<Formula, String> {
        let (enum_val, scalar_term, scrut_safety) = self.resolve_match_scrutinee(scrutinee)?;
        let (pat_cond, pat_binds) = self.match_pat_wp_cond_and_binds(pat, enum_val.as_ref(), scalar_term.as_ref())?;
        let wp_then = apply_pat_binds_cp(self.wp_block_assign(target, then_b, post.clone())?, &pat_binds);
        let wp_else = if let Some(eb) = else_b { self.wp_block_assign(target, eb, post)? } else { post };
        let mut obligs = scrut_safety;
        obligs.push(Formula::Implies(Box::new(pat_cond.clone()), Box::new(wp_then)));
        obligs.push(Formula::Implies(Box::new(Formula::not_f(pat_cond)), Box::new(wp_else)));
        Ok(Formula::and_f(obligs))
    }

    fn wp_assign_expr(&mut self, target: &AssignTarget<'_>, e: &AstExpr, post: Formula) -> Result<Formula, String> {
        if let AssignTarget::Scalar(_, dst_ty) = target {
            let arms = value_arms(e);
            if !arms.is_empty() && dst_ty.is_some() && self.lctx.arms_int_ty(&arms, &[]).is_none() {
                return Err("cannot determine the integer type of the arms".into());
            }
            self.lctx.check_value_arms(e, &[])?;
        }
        match e {
            AstExpr::If { cond, then_b, else_b } => {
                let c = self.lctx.lift_formula(cond)?;
                let wt = self.wp_block_assign(target, then_b, post.clone())?;
                let we = if let Some(eb) = else_b { self.wp_block_assign(target, eb, post)? } else { post };
                let b = Formula::and_f(vec![Formula::Implies(Box::new(c.clone()), Box::new(wt)), Formula::Implies(Box::new(Formula::not_f(c)), Box::new(we))]);
                self.with_safety(cond, None, b)
            }
            AstExpr::IfLet { pat, scrutinee, then_b, else_b } => {
                self.wp_if_let(target, pat, scrutinee, then_b, else_b.as_ref(), post)
            }
            AstExpr::Match { scrutinee, arms } => self.wp_match(target, scrutinee, arms, post),
            AstExpr::Block(inner) => self.wp_block_assign(target, inner, post),
            AstExpr::Call { callee, args, .. } if self.lctx.fn_contracts.contains_key(callee) => {
                let cf = &self.lctx.fn_contracts[callee];
                let tv = match target {
                    AssignTarget::None => None,
                    AssignTarget::Scalar(n, _)
                    | AssignTarget::Struct(n, _)
                    | AssignTarget::Array(n)
                    | AssignTarget::Enum(n, _)
                    | AssignTarget::Buf(n, _) => {
                        if cf.ret_ty.is_void() { None } else { Some(*n) }
                    }
                };
                self.wp_modular_call(tv, cf, args, post)
            }
            AstExpr::MethodCall { recv, method, args } if self.lookup_method(recv, method).is_some() => {
                let mf = self.lookup_method(recv, method).unwrap();
                let tv = match target {
                    AssignTarget::None => None,
                    AssignTarget::Scalar(n, _)
                    | AssignTarget::Struct(n, _)
                    | AssignTarget::Array(n)
                    | AssignTarget::Enum(n, _)
                    | AssignTarget::Buf(n, _) => {
                        if mf.ret_ty.is_void() { None } else { Some(*n) }
                    }
                };
                self.wp_modular_method_call(tv, recv, mf, args, post)
            }
            AstExpr::MethodCall { recv, method, args }
                if method == "push" && args.len() == 1 && self.resolve_mut_buf_receiver(recv).is_some() =>
            {
                if !matches!(target, AssignTarget::None) {
                    return Err("`.push()` returns unit and cannot be assigned".into());
                }
                let arr = self.resolve_mut_buf_receiver(recv).unwrap();
                let val_expr = &args[0].expr;
                let val_t = self.lctx.lift_term(val_expr)?;
                let mut obs = Vec::new();
                let et = self.lctx.arr_elem_tys.get(&arr).copied();
                self.lctx.collect_arith_safety(val_expr, et, &mut obs)?;
                obs.push(Formula::Cmp(CmpOp::Lt, Term::Len(arr.clone()), Term::Int(BigInt::from_i128(U64_MAX))));
                let upd = if post.mentions_specfn_or_range_slice(&arr) {
                    let post_arr = self.fresh_var(&arr);
                    if let Some(b) = self.arr_bounds.get(&arr).cloned() { self.arr_bounds.insert(post_arr.clone(), b); }
                    if let Some(&eit) = self.lctx.arr_elem_tys.get(&arr) { self.lctx.arr_elem_tys.insert(post_arr.clone(), eit); }
                    if self.lctx.opaque_buf_vars.contains(&arr) { self.lctx.opaque_buf_vars.insert(post_arr.clone()); }
                    let fj = self.fresh_var("__push_j");
                    let frame = Formula::and_f(vec![
                        Formula::Cmp(
                            CmpOp::Eq,
                            Term::Len(post_arr.clone()),
                            Term::Bin(BinOp::Add, Box::new(Term::Len(arr.clone())), Box::new(Term::Int(BigInt::one()))),
                        ),
                        Formula::Cmp(
                            CmpOp::Eq,
                            Term::Select(post_arr.clone(), Box::new(Term::Len(arr.clone()))),
                            val_t,
                        ),
                        Formula::Forall {
                            var: fj.clone(),
                            lo: Term::Int(BigInt::zero()),
                            hi: Term::Len(arr.clone()),
                            body: Box::new(Formula::Cmp(
                                CmpOp::Eq,
                                Term::Select(post_arr.clone(), Box::new(Term::Var(fj.clone()))),
                                Term::Select(arr.clone(), Box::new(Term::Var(fj))),
                            )),
                        },
                    ]);
                    Formula::Implies(Box::new(frame), Box::new(post.subst_slice(&arr, &post_arr)))
                } else {
                    post.subst_push(&arr, &val_t)
                };
                obs.push(upd);
                Ok(Formula::and_f(obs))
            }
            AstExpr::MethodCall { recv, method, args }
                if method == "pop" && args.is_empty() && self.resolve_mut_buf_receiver(recv).is_some() =>
            {
                let arr = self.resolve_mut_buf_receiver(recv).unwrap();
                let new_len = Term::Bin(BinOp::Sub, Box::new(Term::Len(arr.clone())), Box::new(Term::Int(BigInt::one())));
                let popped = Term::Select(arr.clone(), Box::new(new_len.clone()));
                let len_upd = if post.mentions_specfn_or_range_slice(&arr) {
                    let post_arr = self.fresh_var(&arr);
                    if let Some(b) = self.arr_bounds.get(&arr).cloned() { self.arr_bounds.insert(post_arr.clone(), b); }
                    if let Some(&eit) = self.lctx.arr_elem_tys.get(&arr) { self.lctx.arr_elem_tys.insert(post_arr.clone(), eit); }
                    if self.lctx.opaque_buf_vars.contains(&arr) { self.lctx.opaque_buf_vars.insert(post_arr.clone()); }
                    let fj = self.fresh_var("__pop_j");
                    let frame = Formula::and_f(vec![
                        Formula::Cmp(CmpOp::Eq, Term::Len(post_arr.clone()), new_len.clone()),
                        Formula::Forall {
                            var: fj.clone(),
                            lo: Term::Int(BigInt::zero()),
                            hi: new_len,
                            body: Box::new(Formula::Cmp(
                                CmpOp::Eq,
                                Term::Select(post_arr.clone(), Box::new(Term::Var(fj.clone()))),
                                Term::Select(arr.clone(), Box::new(Term::Var(fj))),
                            )),
                        },
                    ]);
                    Formula::Implies(Box::new(frame), Box::new(post.subst_slice(&arr, &post_arr)))
                } else {
                    post.subst_len(&arr, &new_len)
                };
                let upd = match target {
                    AssignTarget::None => len_upd,
                    AssignTarget::Scalar(dst, dst_ty) => {
                        let elem_ty = self.lctx.arr_elem_tys.get(&arr).copied();
                        converted_goal(elem_ty, *dst_ty, &popped, len_upd.subst(dst, &popped))?
                    }
                    _ => return Err("`.pop()` result must be assigned to a scalar variable or discarded".into()),
                };
                Ok(Formula::and_f(vec![
                    Formula::Cmp(CmpOp::Gt, Term::Len(arr), Term::Int(BigInt::zero())),
                    upd,
                ]))
            }
            AstExpr::MethodCall { recv, method, args }
                if method == "free" && args.is_empty() && self.resolve_mut_buf_receiver(recv).is_some() =>
            {
                if !matches!(target, AssignTarget::None) {
                    return Err("`.free()` returns unit and cannot be assigned".into());
                }
                let arr = self.resolve_mut_buf_receiver(recv).unwrap();
                let mut used_slices = BTreeSet::new();
                post.slices(&mut used_slices);
                if used_slices.contains(&arr) {
                    return Err(format!("cannot reference freed buffer `{arr}` after `.free()`"));
                }
                Ok(post)
            }
            _ => match target {
                AssignTarget::None => match e {
                    AstExpr::Int(_) | AstExpr::Byte(_) | AstExpr::Bool(_) | AstExpr::Var(_) => Ok(post),
                    AstExpr::Call { callee, .. } => Err(format!("unsupported function call `{callee}`")),
                    AstExpr::MethodCall { method, .. } => Err(format!("unsupported method call `.{method}()`")),
                    _ => Err("unsupported expression statement in verified fn".into()),
                },
                AssignTarget::Enum(dst, schema) => {
                    let ev = self.lctx.resolve_enum_expr(e, Some(schema))?
                        .ok_or_else(|| format!("expected enum `{}` expression", schema.name))?;
                    match ev {
                        EnumExprVal::Var { name: src, is_old, schema: s } => {
                            if is_old {
                                let mut sub = post.subst(&enum_tag_var(dst), &Term::Var(old_enum_tag_var(&src)));
                                for (vi, (_, ptys)) in s.variants.iter().enumerate() {
                                    for pi in 0..ptys.len() {
                                        sub = sub.subst(&s.slot_var(dst, vi, pi), &Term::Var(s.old_slot_var(&src, vi, pi)));
                                    }
                                }
                                Ok(sub)
                            } else {
                                Ok(subst_enum_var_to_var(post, dst, &src, &s))
                            }
                        }
                        EnumExprVal::Ctor { schema: cs, vi, payloads, .. } => {
                            let ptys = &cs.variants[vi].1;
                            let mut obs = Vec::new();
                            let mut pts = Vec::with_capacity(payloads.len());
                            for (pe, &pit) in payloads.iter().zip(ptys.iter()) {
                                self.lctx.collect_arith_safety(pe, Some(pit), &mut obs)?;
                                pts.push(self.lctx.lift_term(pe)?);
                            }
                            let sub = subst_enum_var_to_ctor(post, dst, &cs, vi, &pts);
                            if obs.is_empty() { Ok(sub) } else { obs.push(sub); Ok(Formula::and_f(obs)) }
                        }
                    }
                }
                AssignTarget::Struct(dst, st_name) => {
                    let mut obs = Vec::new();
                    let sub = self.wp_struct_assign(dst, st_name, e, post, &mut obs)?;
                    if obs.is_empty() { Ok(sub) } else { obs.push(sub); Ok(Formula::and_f(obs)) }
                }
                AssignTarget::Array(dst) => {
                    let mut obs = Vec::new();
                    let sub = self.wp_array_value(dst, e, post, &mut obs)?;
                    obs.push(sub);
                    Ok(Formula::and_f(obs))
                }
                AssignTarget::Buf(dst, et_opt) => {
                    if let AstExpr::Call { callee, args, .. } = e {
                        let ctor_info: Option<(Option<IntTy>, &'static str)> =
                            if let Some((ctor_et, method)) = parse_buf_ctor_name(callee) {
                                Some((Some(ctor_et), method))
                            } else if let Some(method) = parse_opaque_buf_ctor_name(callee, &self.lctx.type_params) {
                                Some((None, method))
                            } else {
                                match callee.as_str() {
                                    "Buf::new" => Some((*et_opt, "new")),
                                    "Buf::with_cap" => Some((*et_opt, "with_cap")),
                                    _ => None,
                                }
                            };
                        if let Some((ctor_et_opt, method)) = ctor_info {
                            if (method == "new" && args.is_empty()) || (method == "with_cap" && args.len() == 1) {
                                let fresh_b = self.fresh_var(dst);
                                if let Some(ctor_et) = ctor_et_opt {
                                    self.arr_bounds.insert(fresh_b.clone(), ctor_et.bounds());
                                    self.lctx.arr_elem_tys.insert(fresh_b.clone(), ctor_et);
                                } else {
                                    self.lctx.opaque_buf_vars.insert(fresh_b.clone());
                                }
                                let body_wp = Formula::Implies(
                                    Box::new(Formula::Cmp(CmpOp::Eq, Term::Len(fresh_b.clone()), Term::Int(BigInt::zero()))),
                                    Box::new(post.subst_slice(dst, &fresh_b)),
                                );
                                if method == "with_cap" {
                                    return self.with_safety(&args[0].expr, Some(IntTy::Usize), body_wp);
                                }
                                return Ok(body_wp);
                            }
                        }
                    }
                    if let Some(src_arr) = self.lctx.resolve_slice_var(e) {
                        return Ok(post.subst_slice(dst, &src_arr));
                    }
                    Err(format!("unsupported `Buf` initializer/assignment expression for `{dst}`"))
                }
                AssignTarget::Scalar(dst, exp) => {
                    let t = self.lctx.lift_term(e)?;
                    let sub = post.subst(dst, &t);
                    self.with_safety(e, *exp, sub)
                }
            },
        }
    }

    fn wp_stmts(&mut self, stmts: &[AstStmt], snaps: &[SimdEnvSnapshot], mut post: Formula) -> Result<Formula, String> {
        let mut idx = stmts.len();
        while idx > 0 {
            if matches!(stmts[idx - 1], AstStmt::Witness(_)) {
                let mut start = idx - 1;
                while start > 0 && matches!(stmts[start - 1], AstStmt::Witness(_)) {
                    start -= 1;
                }
                if self.in_term_wp {
                    idx = start;
                    continue;
                }
                if let Some((se, me)) = snaps.get(start) {
                    self.lctx.simd_env = se.clone();
                    self.lctx.mask_env = me.clone();
                }
                let prev = self.lctx.in_contract;
                self.lctx.in_contract = true;
                let mut sreqs = Vec::new();
                for s in &stmts[start..idx] {
                    if let AstStmt::Witness(ws) = s {
                        for we in ws {
                            self.lctx.collect_spec_call_reqs(we, &mut sreqs).inspect_err(|_| {
                                self.lctx.in_contract = prev;
                            })?;
                            let wt = self.lctx.lift_term(we).inspect_err(|_| {
                                self.lctx.in_contract = prev;
                            })?;
                            post = apply_witness_to_formula_cp(post, &wt).inspect_err(|_| {
                                self.lctx.in_contract = prev;
                            })?;
                        }
                    }
                }
                self.lctx.in_contract = prev;
                if !sreqs.is_empty() {
                    sreqs.push(post);
                    post = Formula::and_f(sreqs);
                }
                idx = start;
                continue;
            }
            idx -= 1;
            if let Some((se, me)) = snaps.get(idx) {
                self.lctx.simd_env = se.clone();
                self.lctx.mask_env = me.clone();
            }
            post = self.wp_stmt(&stmts[idx], post)?;
        }
        Ok(post)
    }

    fn wp_stmt(&mut self, stmt: &AstStmt, post: Formula) -> Result<Formula, String> {
        match stmt {
            AstStmt::Let { name, init, .. } => {
                if self.lctx.try_lift_simd(init).is_some() {
                    return self.with_safety(init, None, post);
                }
                if let Some(msym) = self.lctx.try_lift_simd_mask(init) {
                    let mut fv = BTreeSet::new();
                    post.vars(&mut fv);
                    if fv.contains(name) {
                        let m_fresh = self.fresh_var(name);
                        let m_term = Term::Var(m_fresh);
                        let axioms = msym.axioms_for(&m_term);
                        let q = Formula::Implies(Box::new(axioms), Box::new(post.subst(name, &m_term)));
                        return self.with_safety(init, None, q);
                    }
                    return self.with_safety(init, None, post);
                }
                let target = if let AstExpr::StructLit { name: st, .. } = init {
                    AssignTarget::Struct(name, st.clone())
                } else if !self.lctx.var_struct_tys.contains_key(name) {
                    if let Some((_, st)) = self.lctx.resolve_struct_expr(init) {
                        AssignTarget::Struct(name, st)
                    } else {
                        self.var_assign_target(name)
                    }
                } else {
                    self.var_assign_target(name)
                };
                self.wp_assign_expr(&target, init, post)
            }
            AstStmt::AssignVar { name, val } => {
                if self.lctx.try_lift_simd(val).is_some() {
                    return self.with_safety(val, None, post);
                }
                if let Some(msym) = self.lctx.try_lift_simd_mask(val) {
                    let mut fv = BTreeSet::new();
                    post.vars(&mut fv);
                    if fv.contains(name) {
                        let m_fresh = self.fresh_var(name);
                        let m_term = Term::Var(m_fresh);
                        let axioms = msym.axioms_for(&m_term);
                        let q = Formula::Implies(Box::new(axioms), Box::new(post.subst(name, &m_term)));
                        return self.with_safety(val, None, q);
                    }
                    return self.with_safety(val, None, post);
                }
                let target = self.var_assign_target(name);
                self.wp_assign_expr(&target, val, post)
            }
            AstStmt::AssignField { base, path, val } => {
                let Some(st) = self.lctx.var_struct_tys.get(base).cloned() else {
                    return Err(format!("unknown struct variable `{base}` in field assign"));
                };
                let Some(kind) = resolve_field_path_type(&st, path, self.lctx.structs) else {
                    return Err(format!("unknown or unsupported field `{}.{}` on struct `{st}`", base, path.join(".")));
                };
                let fv = struct_path_var(base, path);
                match kind {
                    ResolvedFieldKind::Scalar(fit) => {
                        if let AstExpr::Call { callee, args, .. } = val {
                            if let Some(cf) = self.lctx.fn_contracts.get(callee) {
                                return self.wp_modular_call(Some(&fv), cf, args, post);
                            }
                        }
                        if let AstExpr::MethodCall { recv, method, args } = val {
                            if let Some(mf) = self.lookup_method(recv, method) {
                                return self.wp_modular_method_call(Some(&fv), recv, mf, args, post);
                            }
                        }
                        let exp = self.lctx.var_tys.get(&fv).copied().or(Some(fit));
                        let vt = self.lctx.lift_term(val)?;
                        let sub = post.subst(&fv, &vt);
                        self.with_safety(val, exp, sub)
                    }
                    ResolvedFieldKind::Struct(sub_st) => {
                        self.wp_assign_expr(&AssignTarget::Struct(&fv, sub_st), val, post)
                    }
                    ResolvedFieldKind::Array => self.wp_assign_expr(&AssignTarget::Array(&fv), val, post),
                    ResolvedFieldKind::Slice => {
                        let src_arr = self.lctx.resolve_slice_var(val)
                            .ok_or_else(|| format!("unsupported assignment to buffer/slice/array field `{}.{}`", base, path.join(".")))?;
                        Ok(post.subst_slice(&fv, &src_arr))
                    }
                }
            }
            AstStmt::AssignIdx { arr, idx, val } => self.wp_store_array(arr, idx, val, post),
            AstStmt::AssignFieldIdx { base, path, idx, val } => {
                let Some(st) = self.lctx.var_struct_tys.get(base).cloned() else {
                    return Err(format!("unknown struct variable `{base}` in indexed field assign"));
                };
                match resolve_field_path_type(&st, path, self.lctx.structs) {
                    Some(ResolvedFieldKind::Slice) | Some(ResolvedFieldKind::Array) => {
                        let arr_name = struct_path_var(base, path);
                        self.wp_store_array(&arr_name, idx, val, post)
                    }
                    _ => Err(format!("field `{}.{}` is not a supported `Buf<T>`/`Slice<T>`/`[N]T`", base, path.join("."))),
                }
            }
            AstStmt::Return(val) => {
                if self.in_term_wp { return Ok(Formula::True); }
                if let Some(v) = val {
                    let target = self.fn_return_target();
                    let ens = self.fn_ensures.clone();
                    self.wp_assign_expr(&target, v, ens)
                } else { Ok(self.fn_ensures.clone()) }
            }
            AstStmt::If { cond, then_b, else_b } => {
                let c = self.lctx.lift_formula(cond)?;
                let wt = self.wp_block(then_b, post.clone())?;
                let we = if let Some(eb) = else_b { self.wp_block(eb, post)? } else { post };
                let b = Formula::and_f(vec![Formula::Implies(Box::new(c.clone()), Box::new(wt)), Formula::Implies(Box::new(Formula::not_f(c)), Box::new(we))]);
                self.with_safety(cond, None, b)
            }
            AstStmt::IfLet { pat, scrutinee, then_b, else_b } => {
                self.wp_if_let(&AssignTarget::None, pat, scrutinee, then_b, else_b.as_ref(), post)
            }
            AstStmt::Check(c) => {
                let prev = self.lctx.in_contract; self.lctx.in_contract = true;
                let mut sreqs = Vec::new();
                let r_res = self.lctx.collect_spec_call_reqs(c, &mut sreqs);
                let cf = self.lctx.lift_formula(c); self.lctx.in_contract = prev;
                r_res?;
                let cf = cf?;
                let mut parts = sreqs;
                parts.push(cf.clone());
                parts.push(Formula::Implies(Box::new(cf), Box::new(post)));
                Ok(Formula::and_f(parts))
            }
            AstStmt::Assert { pred, witnesses } => {
                let prev = self.lctx.in_contract;
                self.lctx.in_contract = true;
                let mut sreqs = Vec::new();
                let r_res = self.lctx.collect_spec_call_reqs(pred, &mut sreqs);
                let pf = self.lctx.lift_formula(pred);
                let mut ws = Vec::with_capacity(witnesses.len());
                if r_res.is_ok() && pf.is_ok() {
                    for w in witnesses {
                        if let Err(e) = self.lctx.collect_spec_call_reqs(w, &mut sreqs) {
                            self.lctx.in_contract = prev;
                            return Err(e);
                        }
                        match self.lctx.lift_term(w) {
                            Ok(wt) => ws.push(wt),
                            Err(e) => {
                                self.lctx.in_contract = prev;
                                return Err(e);
                            }
                        }
                    }
                }
                self.lctx.in_contract = prev;
                r_res?;
                let pf = pf?;
                let prove_pf = if ws.is_empty() {
                    pf.clone()
                } else {
                    let mut cur = pf.clone();
                    for wt in &ws {
                        cur = apply_witness_to_formula_cp(cur, wt)?;
                    }
                    cur
                };
                let mut parts = sreqs;
                parts.push(prove_pf);
                parts.push(Formula::Implies(Box::new(pf), Box::new(post)));
                Ok(Formula::and_f(parts))
            }
            AstStmt::Witness(ws) => {
                if self.in_term_wp {
                    return Ok(post);
                }
                let prev = self.lctx.in_contract;
                self.lctx.in_contract = true;
                let mut sreqs = Vec::new();
                let mut cur = post;
                for we in ws {
                    self.lctx.collect_spec_call_reqs(we, &mut sreqs).inspect_err(|_| {
                        self.lctx.in_contract = prev;
                    })?;
                    let wt = self.lctx.lift_term(we).inspect_err(|_| {
                        self.lctx.in_contract = prev;
                    })?;
                    cur = apply_witness_to_formula_cp(cur, &wt).inspect_err(|_| {
                        self.lctx.in_contract = prev;
                    })?;
                }
                self.lctx.in_contract = prev;
                if sreqs.is_empty() {
                    Ok(cur)
                } else {
                    sreqs.push(cur);
                    Ok(Formula::and_f(sreqs))
                }
            }
            AstStmt::UseLemma { name, args } => {
                let mut sreqs = Vec::new();
                for a in args { self.lctx.collect_spec_call_reqs(a, &mut sreqs)?; }
                let targs: Vec<Term> = args.iter().map(|a| self.lctx.lift_term(a)).collect::<Result<_, _>>()?;
                let gaps = Default::default();
                let rctx = ReplayCtx { domain_axioms: self.domain_axioms.clone(), arr_bounds: self.arr_bounds.clone(), arr_lens: self.lctx.arr_lens.clone(), verified: self.verified_thms, specs: self.lctx.specs, gaps: &gaps };
                let (req_g, ens_f) = rctx.instantiate_lemma(name, &targs)?;
                let mut parts = sreqs;
                parts.push(req_g);
                parts.push(Formula::Implies(Box::new(ens_f), Box::new(post)));
                Ok(Formula::and_f(parts))
            }
            AstStmt::Expr(e) => self.wp_assign_expr(&AssignTarget::None, e, post),
            AstStmt::Break(label) => Ok(self.lookup_loop(label.as_deref(), "break")?.break_post.clone()),
            AstStmt::Continue(label) => Ok(self.lookup_loop(label.as_deref(), "continue")?.cont_post.clone()),
            AstStmt::ForRange { label, var, lo, hi, invariants, body } => {
                let lo_t = self.lctx.lift_term(lo)?;
                let hi_t = self.lctx.lift_term(hi)?;
                let prev_ic = self.lctx.in_contract;
                self.lctx.in_contract = true;
                let mut inv_list = Vec::with_capacity(invariants.len());
                let mut inv_sreqs = Vec::new();
                for inv in invariants {
                    let f = self.lctx.lift_formula(inv).inspect_err(|_| {
                        self.lctx.in_contract = prev_ic;
                    })?;
                    self.lctx.collect_spec_call_reqs(inv, &mut inv_sreqs).inspect_err(|_| {
                        self.lctx.in_contract = prev_ic;
                    })?;
                    inv_list.push(f);
                }
                self.lctx.in_contract = prev_ic;
                let inv_conj = Formula::and_f(inv_list);
                let inv_wf = Formula::and_f(inv_sreqs);

                let (mut raw_vars, mut raw_arrs, mut mod_arrs_by_call) =
                    (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
                collect_modified(
                    body,
                    self.lctx.structs,
                    self.lctx.methods,
                    &self.lctx.var_struct_tys,
                    &mut raw_vars,
                    &mut raw_arrs,
                    &mut mod_arrs_by_call,
                );
                let mut mod_arrs = BTreeSet::new();
                let mut mod_vars = BTreeSet::new();
                for a in &raw_arrs {
                    if self.arr_bounds.contains_key(a)
                        || self.lctx.arr_lens.contains_key(a)
                        || self.lctx.opaque_buf_vars.contains(a)
                        || !raw_vars.contains(a)
                    {
                        mod_arrs.insert(a.clone());
                    }
                }
                for v in &raw_vars {
                    if !mod_arrs.contains(v) {
                        mod_vars.insert(v.clone());
                    }
                }
                if mod_vars.contains(var) || mod_arrs.contains(var) {
                    return Err(format!("cannot mutate `for` loop variable `{var}` inside loop body"));
                }

                let var_h = self.fresh_var(var);
                let mut havoc_map = BTreeMap::new();
                let mut havoc_arr_map = BTreeMap::new();
                let mut havoc_bounds = Vec::new();
                let mut mod_enums: Vec<(String, EnumSchema)> = Vec::new();
                for v in &mod_vars {
                    if let Some(schema) = self.lctx.var_enum_tys.get(v).cloned() {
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
                        havoc_bounds.extend(enum_domain_axioms_for(&ftv, |vi, pi| fps[vi][pi].clone(), &schema));
                        mod_enums.push((v.clone(), schema));
                    } else {
                        let fv = self.fresh_var(v);
                        if let Some(&it) = self.lctx.var_tys.get(v) {
                            let (vlo, vhi) = it.bounds();
                            havoc_bounds.push(Formula::Cmp(CmpOp::Ge, Term::Var(fv.clone()), Term::Int(vlo)));
                            havoc_bounds.push(Formula::Cmp(CmpOp::Le, Term::Var(fv.clone()), Term::Int(vhi)));
                        }
                        havoc_map.insert(v.clone(), fv);
                    }
                }
                for a in &mod_arrs {
                    let fa = self.fresh_var(a);
                    if let Some(b) = self.arr_bounds.get(a).cloned() { self.arr_bounds.insert(fa.clone(), b); }
                    if let Some(&et) = self.lctx.arr_elem_tys.get(a) { self.lctx.arr_elem_tys.insert(fa.clone(), et); }
                    if self.lctx.opaque_buf_vars.contains(a) { self.lctx.opaque_buf_vars.insert(fa.clone()); }
                    if let Some(&len) = self.lctx.arr_lens.get(a) {
                        self.lctx.arr_lens.insert(fa.clone(), len);
                        havoc_bounds.push(Formula::Cmp(CmpOp::Eq, Term::Len(fa.clone()), Term::Int(BigInt::from_i128(len as i128))));
                    } else if !mod_arrs_by_call.contains(a) {
                        havoc_bounds.push(Formula::Cmp(CmpOp::Eq, Term::Len(fa.clone()), Term::Len(a.clone())));
                    } else {
                        havoc_bounds.push(Formula::Cmp(CmpOp::Ge, Term::Len(fa.clone()), Term::Int(BigInt::zero())));
                        havoc_bounds.push(Formula::Cmp(CmpOp::Le, Term::Len(fa.clone()), Term::Int(BigInt::from_i128(U64_MAX))));
                    }
                    havoc_arr_map.insert(a.clone(), fa);
                }
                let apply_hm = |mut f: Formula| -> Formula {
                    for (v, fv) in &havoc_map { f = f.subst(v, &Term::Var(fv.clone())); }
                    for (a, fa) in &havoc_arr_map { f = f.subst_slice(a, fa); }
                    f
                };
                let apply_hmt = |mut t: Term| -> Term {
                    for (v, fv) in &havoc_map { t = t.subst(v, &Term::Var(fv.clone())); }
                    for (a, fa) in &havoc_arr_map { t = t.subst_slice(a, fa); }
                    t
                };
                let apply_h = |f: Formula| -> Formula {
                    apply_hm(f.subst(var, &Term::Var(var_h.clone())))
                };

                let mut snap_eqs = Vec::new();
                let lo_bound = if apply_hmt(lo_t.clone()) != lo_t {
                    let s = self.fresh_var("__for_lo");
                    let t = Term::Var(s);
                    snap_eqs.push(Formula::Cmp(CmpOp::Eq, t.clone(), lo_t.clone()));
                    t
                } else {
                    lo_t.clone()
                };
                let hi_bound = if apply_hmt(hi_t.clone()) != hi_t {
                    let s = self.fresh_var("__for_hi");
                    let t = Term::Var(s);
                    snap_eqs.push(Formula::Cmp(CmpOp::Eq, t.clone(), hi_t.clone()));
                    t
                } else {
                    hi_t.clone()
                };
                let wrap_snaps = |f: Formula| -> Formula {
                    if snap_eqs.is_empty() { f } else { implies_f(Formula::and_f(snap_eqs.clone()), f) }
                };

                let inv_h = apply_h(inv_conj.clone());
                let inv_exit_h = apply_hm(inv_conj.subst(var, &hi_bound));
                let lo_lt_hi = Formula::Cmp(CmpOp::Lt, lo_bound.clone(), hi_bound.clone());
                let lo_ge_hi = Formula::Cmp(CmpOp::Ge, lo_bound.clone(), hi_bound.clone());

                if self.in_term_wp {
                    let zero_iter = implies_f(lo_ge_hi, post.clone());
                    let mut ea = vec![lo_lt_hi.clone()];
                    ea.extend(havoc_bounds.clone());
                    ea.push(inv_exit_h);
                    let exit_impl = implies_f(Formula::and_f(ea), apply_hm(post.clone()));
                    if block_has_break_or_continue(body) {
                        self.loop_stack.push(LoopWpFrame {
                            label: label.clone(),
                            break_post: post,
                            cont_post: Formula::True,
                        });
                        let wp_body_term = self.wp_block(body, Formula::True);
                        self.loop_stack.pop();
                        let wp_body_term = wp_body_term?;
                        let mut ba = vec![lo_lt_hi];
                        ba.extend(havoc_bounds);
                        ba.push(Formula::Cmp(CmpOp::Le, lo_bound, Term::Var(var_h.clone())));
                        ba.push(Formula::Cmp(CmpOp::Lt, Term::Var(var_h.clone()), hi_bound));
                        ba.push(inv_h);
                        let body_impl = implies_f(Formula::and_f(ba), apply_h(wp_body_term));
                        return Ok(wrap_snaps(Formula::and_f(vec![zero_iter, body_impl, exit_impl])));
                    }
                    return Ok(wrap_snaps(Formula::and_f(vec![zero_iter, exit_impl])));
                }

                let mut entry_safety = Vec::new();
                self.lctx.collect_arith_safety(lo, Some(IntTy::Usize), &mut entry_safety)?;
                self.lctx.collect_arith_safety(hi, Some(IntTy::Usize), &mut entry_safety)?;
                entry_safety.push(Formula::Cmp(CmpOp::Ge, lo_t.clone(), Term::Int(BigInt::zero())));
                entry_safety.push(Formula::Cmp(CmpOp::Le, lo_t, Term::Int(BigInt::from_i128(U64_MAX))));
                entry_safety.push(Formula::Cmp(CmpOp::Ge, hi_t.clone(), Term::Int(BigInt::zero())));
                entry_safety.push(Formula::Cmp(CmpOp::Le, hi_t, Term::Int(BigInt::from_i128(U64_MAX))));

                let mut loop_obs = Vec::with_capacity(4);
                loop_obs.push(implies_f(lo_ge_hi, post.clone()));

                let mut base_goals = Vec::new();
                if inv_wf != Formula::True { base_goals.push(inv_wf.subst(var, &lo_bound)); }
                base_goals.push(inv_conj.subst(var, &lo_bound));
                loop_obs.push(implies_f(lo_lt_hi.clone(), Formula::and_f(base_goals)));

                let next_var = Term::Bin(BinOp::Add, Box::new(Term::Var(var.clone())), Box::new(Term::Int(BigInt::one())));
                let mut pt = Vec::new();
                if inv_wf != Formula::True { pt.push(inv_wf.subst(var, &next_var)); }
                pt.push(inv_conj.subst(var, &next_var));
                for v in &mod_vars {
                    if self.lctx.var_enum_tys.contains_key(v) { continue; }
                    if let Some(&it) = self.lctx.var_tys.get(v) {
                        let (vlo, vhi) = it.bounds();
                        pt.push(Formula::Cmp(CmpOp::Ge, Term::Var(v.clone()), Term::Int(vlo)));
                        pt.push(Formula::Cmp(CmpOp::Le, Term::Var(v.clone()), Term::Int(vhi)));
                    }
                }
                for (ev, schema) in &mod_enums {
                    pt.extend(enum_domain_axioms(ev, schema));
                }
                let cont_post = Formula::and_f(pt);
                self.loop_stack.push(LoopWpFrame {
                    label: label.clone(),
                    break_post: post.clone(),
                    cont_post: cont_post.clone(),
                });
                let wp_inv = self.wp_block(body, cont_post);
                self.loop_stack.pop();
                let wp_inv = wp_inv?;
                let mut pa = vec![lo_lt_hi.clone()];
                pa.extend(havoc_bounds.clone());
                pa.push(Formula::Cmp(CmpOp::Le, lo_bound, Term::Var(var_h.clone())));
                pa.push(Formula::Cmp(CmpOp::Lt, Term::Var(var_h.clone()), hi_bound));
                pa.push(inv_h);
                loop_obs.push(implies_f(Formula::and_f(pa), apply_h(wp_inv)));

                let mut ea = vec![lo_lt_hi];
                ea.extend(havoc_bounds);
                ea.push(inv_exit_h);
                loop_obs.push(implies_f(Formula::and_f(ea), apply_hm(post)));

                entry_safety.push(wrap_snaps(Formula::and_f(loop_obs)));
                Ok(Formula::and_f(entry_safety))
            }
            AstStmt::While { label, cond, invariants, decreases, body } => {
                if invariants.is_empty() { return Err("while missing invariant".into()); }
                let dec_e = decreases.as_ref().ok_or("while missing decreases")?;
                let guard = self.lctx.lift_formula(cond)?;
                let prev_ic = self.lctx.in_contract; self.lctx.in_contract = true;
                let mut inv_list = Vec::with_capacity(invariants.len());
                let mut inv_sreqs = Vec::new();
                for inv in invariants {
                    inv_list.push(self.lctx.lift_formula(inv)?);
                    self.lctx.collect_spec_call_reqs(inv, &mut inv_sreqs)?;
                }
                self.lctx.in_contract = prev_ic;
                let inv_conj = Formula::and_f(inv_list);
                let inv_wf = Formula::and_f(inv_sreqs);
                let dec_t = self.lctx.lift_term(dec_e)?;

                let (mut raw_vars, mut raw_arrs, mut mod_arrs_by_call) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
                collect_modified(body, self.lctx.structs, self.lctx.methods, &self.lctx.var_struct_tys, &mut raw_vars, &mut raw_arrs, &mut mod_arrs_by_call);
                let mut mod_arrs = BTreeSet::new();
                let mut mod_vars = BTreeSet::new();
                for a in &raw_arrs {
                    if self.arr_bounds.contains_key(a) || self.lctx.arr_lens.contains_key(a) || self.lctx.opaque_buf_vars.contains(a) || !raw_vars.contains(a) {
                        mod_arrs.insert(a.clone());
                    }
                }
                for v in &raw_vars {
                    if !mod_arrs.contains(v) { mod_vars.insert(v.clone()); }
                }

                let mut havoc_map = BTreeMap::new();
                let mut havoc_arr_map = BTreeMap::new();
                let mut havoc_bounds = Vec::new();
                let mut mod_enums: Vec<(String, EnumSchema)> = Vec::new();
                for v in &mod_vars {
                    if let Some(schema) = self.lctx.var_enum_tys.get(v).cloned() {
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
                        havoc_bounds.extend(enum_domain_axioms_for(&ftv, |vi, pi| fps[vi][pi].clone(), &schema));
                        mod_enums.push((v.clone(), schema));
                    } else {
                        let fv = self.fresh_var(v);
                        if let Some(&it) = self.lctx.var_tys.get(v) {
                            let (lo, hi) = it.bounds();
                            havoc_bounds.push(Formula::Cmp(CmpOp::Ge, Term::Var(fv.clone()), Term::Int(lo)));
                            havoc_bounds.push(Formula::Cmp(CmpOp::Le, Term::Var(fv.clone()), Term::Int(hi)));
                        }
                        havoc_map.insert(v.clone(), fv);
                    }
                }
                for a in &mod_arrs {
                    let fa = self.fresh_var(a);
                    if let Some(b) = self.arr_bounds.get(a).cloned() { self.arr_bounds.insert(fa.clone(), b); }
                    if let Some(&et) = self.lctx.arr_elem_tys.get(a) { self.lctx.arr_elem_tys.insert(fa.clone(), et); }
                    if self.lctx.opaque_buf_vars.contains(a) { self.lctx.opaque_buf_vars.insert(fa.clone()); }
                    if let Some(&len) = self.lctx.arr_lens.get(a) {
                        self.lctx.arr_lens.insert(fa.clone(), len);
                        havoc_bounds.push(Formula::Cmp(CmpOp::Eq, Term::Len(fa.clone()), Term::Int(BigInt::from_i128(len as i128))));
                    } else if !mod_arrs_by_call.contains(a) {
                        havoc_bounds.push(Formula::Cmp(CmpOp::Eq, Term::Len(fa.clone()), Term::Len(a.clone())));
                    } else {
                        havoc_bounds.push(Formula::Cmp(CmpOp::Ge, Term::Len(fa.clone()), Term::Int(BigInt::zero())));
                        havoc_bounds.push(Formula::Cmp(CmpOp::Le, Term::Len(fa.clone()), Term::Int(BigInt::from_i128(U64_MAX))));
                    }
                    havoc_arr_map.insert(a.clone(), fa);
                }
                let apply_h = |mut f: Formula| -> Formula {
                    for (v, fv) in &havoc_map { f = f.subst(v, &Term::Var(fv.clone())); }
                    for (a, fa) in &havoc_arr_map { f = f.subst_slice(a, fa); }
                    f
                };
                let apply_ht = |mut t: Term| -> Term {
                    for (v, fv) in &havoc_map { t = t.subst(v, &Term::Var(fv.clone())); }
                    for (a, fa) in &havoc_arr_map { t = t.subst_slice(a, fa); }
                    t
                };

                let inv_h = apply_h(inv_conj.clone());
                let guard_h = apply_h(guard.clone());

                if self.in_term_wp {
                    let mut ea = havoc_bounds.clone();
                    ea.push(inv_h.clone());
                    ea.push(Formula::not_f(guard_h.clone()));
                    let exit_impl = implies_f(Formula::and_f(ea), apply_h(post.clone()));
                    if block_has_break_or_continue(body) {
                        self.loop_stack.push(LoopWpFrame {
                            label: label.clone(),
                            break_post: post,
                            cont_post: Formula::True,
                        });
                        let wp_body_term = self.wp_block(body, Formula::True);
                        self.loop_stack.pop();
                        let wp_body_term = wp_body_term?;
                        let mut ba = havoc_bounds;
                        ba.push(inv_h);
                        ba.push(guard_h);
                        let body_impl = implies_f(Formula::and_f(ba), apply_h(wp_body_term));
                        return Ok(Formula::and_f(vec![body_impl, exit_impl]));
                    }
                    return Ok(exit_impl);
                }

                let mut obs = Vec::with_capacity(6);
                if inv_wf != Formula::True { obs.push(inv_wf.clone()); }
                obs.push(inv_conj.clone());

                let mut gs = Vec::new();
                self.lctx.collect_arith_safety(cond, None, &mut gs)?;
                if !gs.is_empty() {
                    let mut ga = havoc_bounds.clone();
                    ga.push(inv_h.clone());
                    obs.push(implies_f(Formula::and_f(ga), apply_h(Formula::and_f(gs))));
                }

                let mut pt = Vec::new();
                if inv_wf != Formula::True { pt.push(inv_wf); }
                pt.push(inv_conj);
                for v in &mod_vars {
                    if self.lctx.var_enum_tys.contains_key(v) { continue; }
                    if let Some(&it) = self.lctx.var_tys.get(v) {
                        let (lo, hi) = it.bounds();
                        pt.push(Formula::Cmp(CmpOp::Ge, Term::Var(v.clone()), Term::Int(lo)));
                        pt.push(Formula::Cmp(CmpOp::Le, Term::Var(v.clone()), Term::Int(hi)));
                    }
                }
                for (ev, schema) in &mod_enums {
                    pt.extend(enum_domain_axioms(ev, schema));
                }
                let cont_post = Formula::and_f(pt);
                self.loop_stack.push(LoopWpFrame {
                    label: label.clone(),
                    break_post: post.clone(),
                    cont_post: cont_post.clone(),
                });
                let wp_inv = self.wp_block(body, cont_post);
                self.loop_stack.pop();
                let wp_inv = wp_inv?;
                let mut pa = havoc_bounds.clone();
                pa.push(inv_h.clone());
                pa.push(guard_h.clone());
                obs.push(implies_f(Formula::and_f(pa), apply_h(wp_inv)));

                let mut ds = Vec::new();
                self.lctx.collect_arith_safety(dec_e, None, &mut ds)?;
                let dec_old = apply_ht(dec_t.clone());
                let dec_after = Formula::and_f(vec![Formula::and_f(ds.clone()), Formula::Cmp(CmpOp::Ge, dec_t.clone(), Term::Int(BigInt::zero())), Formula::Cmp(CmpOp::Lt, dec_t, dec_old.clone())]);
                let saved_stack = std::mem::take(&mut self.loop_stack);
                for outer in &saved_stack {
                    self.loop_stack.push(LoopWpFrame {
                        label: outer.label.clone(),
                        break_post: Formula::True,
                        cont_post: Formula::True,
                    });
                }
                self.loop_stack.push(LoopWpFrame {
                    label: label.clone(),
                    break_post: Formula::True,
                    cont_post: dec_after.clone(),
                });
                let prev_t = self.in_term_wp; self.in_term_wp = true;
                let wp_dec = self.wp_block(body, dec_after);
                self.in_term_wp = prev_t;
                self.loop_stack = saved_stack;
                let wp_dec = wp_dec?;
                let mut ta = havoc_bounds.clone();
                ta.push(inv_h.clone());
                ta.push(guard_h.clone());
                let mut tg = Vec::new();
                if !ds.is_empty() { tg.push(apply_h(Formula::and_f(ds))); }
                tg.push(Formula::Cmp(CmpOp::Ge, dec_old, Term::Int(BigInt::zero())));
                tg.push(apply_h(wp_dec));
                obs.push(implies_f(Formula::and_f(ta), Formula::and_f(tg)));

                let mut ea = havoc_bounds;
                ea.push(inv_h);
                ea.push(Formula::not_f(guard_h));
                obs.push(implies_f(Formula::and_f(ea), apply_h(post)));

                Ok(Formula::and_f(obs))
            }
        }
    }

    /// All the fields of `dst` get their new values together, because `init` can read the old ones.
    fn wp_struct_assign(&mut self, dst: &str, st: &str, init: &AstExpr, post: Formula, obs: &mut Vec<Formula>) -> Result<Formula, String> {
        let leaves = flatten_struct_fields(st, self.lctx.structs).ok_or_else(|| format!("unsupported struct `{st}`"))?;
        let new_dst = new_value_var(dst);
        let post = subst_struct_var_to_var(post, dst, &new_dst, &leaves);
        self.wp_struct_init(&new_dst, st, init, post, obs)
    }

    /// Put the array `init` in `dst`. A literal becomes a new array with the values as known facts.
    fn wp_array_value(&mut self, dst: &str, init: &AstExpr, post: Formula, obs: &mut Vec<Formula>) -> Result<Formula, String> {
        let (elems, len) = match init {
            AstExpr::ArrayLit(es) => (es.iter().collect::<Vec<_>>(), es.len()),
            AstExpr::ArrayRepeat(v, n) => (vec![v.as_ref()], *n),
            _ => {
                let src = self.lctx.resolve_slice_var(init).filter(|a| self.lctx.arr_lens.contains_key(a));
                return Ok(post.subst_slice(dst, &src.ok_or("unsupported array value")?));
            }
        };
        let name = dst.strip_prefix("__new_").unwrap_or(dst).to_string();
        let et = *self.lctx.arr_elem_tys.get(&name).ok_or("the elements of an array literal must be integers")?;
        let mut vals = Vec::with_capacity(elems.len());
        for e in elems {
            self.lctx.collect_arith_safety(e, Some(et), obs)?;
            vals.push(self.lctx.lift_term(e)?);
        }
        let fresh = self.fresh_var(&name);
        self.lctx.arr_lens.insert(fresh.clone(), len);
        self.arr_bounds.insert(fresh.clone(), et.bounds());
        self.lctx.arr_elem_tys.insert(fresh.clone(), et);
        let int = |n: usize| Term::Int(BigInt::from_i128(n as i128));
        let is = |idx, v| Formula::Cmp(CmpOp::Eq, Term::Select(fresh.clone(), Box::new(idx)), v);
        let mut facts = vec![Formula::Cmp(CmpOp::Eq, Term::Len(fresh.clone()), int(len))];
        if let AstExpr::ArrayRepeat(..) = init {
            let k = self.fresh_var("__fill_k");
            let body = Box::new(is(Term::Var(k.clone()), vals.remove(0)));
            facts.push(Formula::Forall { var: k, lo: int(0), hi: int(len), body });
        } else {
            // With constants only, each element is between the smallest and the largest one.
            let nums: Option<Vec<&BigInt>> = vals.iter().map(|v| if let Term::Int(n) = v { Some(n) } else { None }).collect();
            if let Some((lo, hi)) = nums.and_then(|n| Some(((*n.iter().min()?).clone(), (*n.iter().max()?).clone()))) {
                let k = self.fresh_var("__elem_k");
                let v = Term::Select(fresh.clone(), Box::new(Term::Var(k.clone())));
                let body = Formula::and_f(vec![Formula::Cmp(CmpOp::Ge, v.clone(), Term::Int(lo)), Formula::Cmp(CmpOp::Le, v, Term::Int(hi))]);
                facts.push(Formula::Forall { var: k, lo: int(0), hi: int(len), body: Box::new(body) });
            }
            facts.extend(vals.into_iter().enumerate().map(|(i, v)| is(int(i), v)));
        }
        Ok(Formula::Implies(Box::new(Formula::and_f(facts)), Box::new(post.subst_slice(dst, &fresh))))
    }

    fn wp_struct_init(&mut self, target_prefix: &str, st: &str, init: &AstExpr, post: Formula, obs: &mut Vec<Formula>) -> Result<Formula, String> {
        let ps = self.lctx.structs.get(st).ok_or_else(|| format!("unsupported struct `{st}`"))?;
        if let AstExpr::StructLit { name: lit_name, fields } = init {
            if lit_name != st {
                return Err(format!("expected struct `{st}`, got `{lit_name}`"));
            }
            let mut sub = post;
            for (fnm, fe) in fields {
                let (_, fty) = ps.fields.iter().find(|(n, _)| n == fnm).ok_or_else(|| format!("unknown field `{st}.{fnm}`"))?;
                let fprefix = struct_field_var(target_prefix, fnm);
                match fty {
                    StructFieldTy::Struct(sub_st) => {
                        sub = self.wp_struct_init(&fprefix, sub_st, fe, sub, obs)?;
                    }
                    StructFieldTy::Slice(et) => {
                        if let AstExpr::Call { callee, args, .. } = fe {
                            let ctor_info = parse_buf_ctor_name(callee).or(match callee.as_str() {
                                "Buf::new" => Some((*et, "new")),
                                "Buf::with_cap" => Some((*et, "with_cap")),
                                _ => None,
                            });
                            if let Some((ctor_et, method)) = ctor_info {
                                if (method == "new" && args.is_empty()) || (method == "with_cap" && args.len() == 1) {
                                    if method == "with_cap" {
                                        self.lctx.collect_arith_safety(&args[0].expr, Some(IntTy::Usize), obs)?;
                                    }
                                    let fresh_b = self.fresh_var(fprefix.strip_prefix("__new_").unwrap_or(&fprefix));
                                    self.arr_bounds.insert(fresh_b.clone(), ctor_et.bounds());
                                    self.lctx.arr_elem_tys.insert(fresh_b.clone(), ctor_et);
                                    sub = Formula::Implies(
                                        Box::new(Formula::Cmp(CmpOp::Eq, Term::Len(fresh_b.clone()), Term::Int(BigInt::zero()))),
                                        Box::new(sub.subst_slice(&fprefix, &fresh_b)),
                                    );
                                    continue;
                                }
                            }
                        }
                        let src_arr = self.lctx.resolve_slice_var(fe)
                            .ok_or_else(|| format!("buffer/slice field `{st}.{fnm}` initializer must be a variable, field, or `Buf::new()`"))?;
                        sub = sub.subst_slice(&fprefix, &src_arr);
                    }
                    StructFieldTy::Array(_, _) => sub = self.wp_array_value(&fprefix, fe, sub, obs)?,
                    StructFieldTy::Scalar { ty, .. } => {
                        self.lctx.collect_arith_safety(fe, Some(*ty), obs)?;
                        let vt = self.lctx.lift_term(fe)?;
                        sub = sub.subst(&fprefix, &vt);
                    }
                }
            }
            return Ok(sub);
        }
        if let Some((src_prefix, src_st)) = self.lctx.resolve_struct_expr(init) {
            if src_st != st {
                return Err(format!("expected struct `{st}`, got `{src_st}`"));
            }
            let leaves = flatten_struct_fields(st, self.lctx.structs).ok_or_else(|| format!("unsupported struct `{st}`"))?;
            return Ok(subst_struct_var_to_var(post, target_prefix, &src_prefix, &leaves));
        }
        Err(format!("unsupported struct `{st}` initializer in verified code"))
    }

    fn wp_store_array(&mut self, arr: &str, idx: &AstExpr, val: &AstExpr, post: Formula) -> Result<Formula, String> {
        let (it, vt) = (self.lctx.lift_term(idx)?, self.lctx.lift_term(val)?);
        let upd = if post.mentions_specfn_slice(arr) {
            let post_arr = self.fresh_var(arr);
            if let Some(b) = self.arr_bounds.get(arr).cloned() { self.arr_bounds.insert(post_arr.clone(), b); }
            if let Some(&et) = self.lctx.arr_elem_tys.get(arr) { self.lctx.arr_elem_tys.insert(post_arr.clone(), et); }
            if let Some(&len) = self.lctx.arr_lens.get(arr) { self.lctx.arr_lens.insert(post_arr.clone(), len); }
            let fj = self.fresh_var("__store_j");
            let frame = Formula::and_f(vec![
                Formula::Cmp(CmpOp::Eq, self.lctx.arr_len_term(&post_arr), self.lctx.arr_len_term(arr)),
                Formula::Cmp(CmpOp::Eq, Term::Select(post_arr.clone(), Box::new(it.clone())), vt),
                Formula::Forall {
                    var: fj.clone(),
                    lo: Term::Int(BigInt::zero()),
                    hi: self.lctx.arr_len_term(arr),
                    body: Box::new(Formula::Implies(
                        Box::new(Formula::Cmp(CmpOp::Ne, Term::Var(fj.clone()), it.clone())),
                        Box::new(Formula::Cmp(
                            CmpOp::Eq,
                            Term::Select(post_arr.clone(), Box::new(Term::Var(fj.clone()))),
                            Term::Select(arr.to_string(), Box::new(Term::Var(fj))),
                        )),
                    )),
                },
            ]);
            Formula::Implies(Box::new(frame), Box::new(post.subst_slice(arr, &post_arr)))
        } else {
            let rp_havoc = if post.has_range_prod_over(arr) {
                let fa = self.fresh_var(arr);
                if let Some(b) = self.arr_bounds.get(arr).cloned() { self.arr_bounds.insert(fa.clone(), b); }
                if let Some(&et) = self.lctx.arr_elem_tys.get(arr) { self.lctx.arr_elem_tys.insert(fa.clone(), et); }
                fa
            } else {
                String::new()
            };
            post.subst_select(arr, &it, &vt, &rp_havoc)
        };
        let mut obs = Vec::new();
        self.lctx.collect_arith_safety(idx, Some(IntTy::Usize), &mut obs)?;
        let et = self.lctx.arr_elem_tys.get(arr).copied();
        self.lctx.collect_arith_safety(val, et, &mut obs)?;
        obs.push(Formula::Cmp(CmpOp::Ge, it.clone(), Term::Int(BigInt::zero())));
        obs.push(Formula::Cmp(CmpOp::Lt, it, self.lctx.arr_len_term(arr)));
        obs.push(upd);
        Ok(Formula::and_f(obs))
    }
}

fn has_positive_exists_cp(f: &Formula) -> bool {
    match f {
        Formula::Exists { .. } => true,
        Formula::And(fs) => fs.iter().any(has_positive_exists_cp),
        Formula::Implies(_, b) => has_positive_exists_cp(b),
        _ => false,
    }
}

fn apply_witness_to_formula_cp(f: Formula, w: &Term) -> Result<Formula, String> {
    match f {
        Formula::Exists { var, lo, hi, body } => Ok(Formula::and_f(vec![
            Formula::Cmp(CmpOp::Le, lo, w.clone()),
            Formula::Cmp(CmpOp::Lt, w.clone(), hi),
            body.subst(&var, w),
        ])),
        Formula::Implies(a, b) => Ok(Formula::Implies(a, Box::new(apply_witness_to_formula_cp(*b, w)?))),
        Formula::And(fs) => {
            let mut applied = false;
            let mut out = Vec::with_capacity(fs.len());
            for sub in fs {
                if !applied && has_positive_exists_cp(&sub) {
                    out.push(apply_witness_to_formula_cp(sub, w)?);
                    applied = true;
                } else {
                    out.push(sub);
                }
            }
            if !applied {
                return Err("`witness` requires an `exists` postcondition or obligation".into());
            }
            Ok(Formula::and_f(out))
        }
        other => Err(format!("`witness` requires an `exists` postcondition or obligation, got `{other}`")),
    }
}

/// The goal for a value `t` of type `src` that a call or `.pop()` stores in a variable of type
/// `dst`. If `dst` does not contain `src`, the value must also fit.
pub(super) fn converted_goal(src: Option<IntTy>, dst: Option<IntTy>, t: &Term, post: Formula) -> Result<Formula, String> {
    let Some(src) = src else { return Ok(post); };
    let dst = dst.ok_or_else(|| format!("cannot determine the type of the variable that receives a `{}`", src.as_str()))?;
    if dst.contains(src) {
        return Ok(post);
    }
    let [lo, hi] = dst.range_obligations(t);
    Ok(Formula::and_f(vec![lo, hi, post]))
}
