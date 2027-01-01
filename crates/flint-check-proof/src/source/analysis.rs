//! Static AST passes: local variable type collection and loop-modified variable/array analysis.

use crate::BigInt;
use std::collections::{BTreeMap, BTreeSet};

use super::ast::{
    AstBlock, AstExpr, AstPat, AstStmt, EnumSchema, FnContract, IntTy, LeafFieldKind, ParamKind, PayTy,
    ParsedStruct, ResolvedFieldKind, RetTy, extract_ast_field_chain, flatten_struct_fields,
    parse_buf_ctor_name, parse_opaque_buf_ctor_name, resolve_field_path_type, struct_path_var,
};
use super::lift::{LiftCtx, literal_ty};

pub(super) fn register_local_struct_cp(
    name: &str,
    st: &str,
    lctx: &mut LiftCtx,
    arr_bounds: &mut BTreeMap<String, (BigInt, BigInt)>,
) {
    register_ret_leaves_cp(name, &RetTy::Struct(st.to_string()), lctx, arr_bounds);
}

/// Register a variable with a type that has more than one value: a struct or an array.
pub(super) fn register_ret_leaves_cp(
    name: &str,
    ty: &RetTy,
    lctx: &mut LiftCtx,
    arr_bounds: &mut BTreeMap<String, (BigInt, BigInt)>,
) {
    if let RetTy::Struct(st) = ty {
        lctx.var_struct_tys.insert(name.to_string(), st.clone());
    }
    if let Some(leaves) = ty.leaves(lctx.structs) {
        for (path, fkind) in leaves {
            let fv = struct_path_var(name, &path);
            match fkind {
                LeafFieldKind::Scalar { ty, .. } => { lctx.var_tys.insert(fv, ty); }
                LeafFieldKind::Slice(et) => {
                    arr_bounds.insert(fv.clone(), et.bounds());
                    lctx.arr_elem_tys.insert(fv, et);
                }
                LeafFieldKind::Array(n, et) => {
                    lctx.arr_lens.insert(fv.clone(), n);
                    arr_bounds.insert(fv.clone(), et.bounds());
                    lctx.arr_elem_tys.insert(fv, et);
                }
            }
        }
    }
}

fn collect_pat_tys(pat: &AstPat, scrutinee: &AstExpr, lctx: &mut LiftCtx) {
    let scrut_enum = lctx.infer_enum_schema(scrutinee, None);
    let scrut_int = if scrut_enum.is_none() { lctx.infer_int_ty(scrutinee, None) } else { None };
    collect_pat_tys_with(pat, scrut_enum.as_ref(), scrut_int, lctx);
}

fn collect_pat_tys_with(
    pat: &AstPat,
    scrut_enum: Option<&EnumSchema>,
    scrut_int: Option<IntTy>,
    lctx: &mut LiftCtx,
) {
    match pat {
        AstPat::Bind(name) if name != "_" => {
            if let Some(es) = scrut_enum {
                lctx.register_enum_var(name, es);
            } else if let Some(it) = scrut_int {
                lctx.var_tys.insert(name.clone(), it);
            }
        }
        AstPat::Variant { variant, binds, .. } => {
            if let Some(es) = scrut_enum {
                if let Some((_, ptys)) = es.variant_info(variant) {
                    for (bp, pty) in binds.iter().zip(ptys) {
                        match (pty, bp) {
                            (PayTy::Int(it), _) => collect_pat_tys_with(bp, None, Some(*it), lctx),
                            (PayTy::Enum(s), _) => collect_pat_tys_with(bp, Some(s), None, lctx),
                            (PayTy::Struct(st, leaves), AstPat::Bind(n)) if n != "_" => {
                                lctx.var_struct_tys.insert(n.clone(), st.clone());
                                for (path, t) in leaves { lctx.var_tys.insert(struct_path_var(n, path), *t); }
                            }
                            (PayTy::Struct(..), _) => {}
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

pub(super) fn collect_local_tys(
    blk: &AstBlock,
    lctx: &mut LiftCtx,
    arr_bounds: &mut BTreeMap<String, (BigInt, BigInt)>,
) {
    for s in &blk.stmts {
        match s {
            AstStmt::Let { name, ty, init } => {
                if let Some(pk) = ty {
                    match pk {
                        ParamKind::Scalar { ty: it, .. } => { lctx.var_tys.insert(name.clone(), *it); }
                        ParamKind::Slice(et) => {
                            arr_bounds.insert(name.clone(), et.bounds());
                            lctx.arr_elem_tys.insert(name.clone(), *et);
                        }
                        ParamKind::Array(n, et) => {
                            lctx.arr_lens.insert(name.clone(), *n);
                            arr_bounds.insert(name.clone(), et.bounds());
                            lctx.arr_elem_tys.insert(name.clone(), *et);
                        }
                        ParamKind::Struct(st) => {
                            register_local_struct_cp(name, st, lctx, arr_bounds);
                        }
                        ParamKind::Enum(es) => {
                            lctx.register_enum_var(name, es);
                        }
                        ParamKind::TypeParam(_) | ParamKind::OpaqueSlice(_) => {}
                        ParamKind::OpaqueBuf(_) => {
                            lctx.opaque_buf_vars.insert(name.clone());
                        }
                        ParamKind::OpaqueArray(n, _) => {
                            lctx.arr_lens.insert(name.clone(), *n);
                        }
                    }
                } else if let AstExpr::StructLit { name: st, .. } = init {
                    if lctx.structs.contains_key(st) {
                        register_local_struct_cp(name, st, lctx, arr_bounds);
                    }
                } else if let AstExpr::Call { callee, .. } = init {
                    if let Some((et, _)) = parse_buf_ctor_name(callee) {
                        arr_bounds.insert(name.clone(), et.bounds());
                        lctx.arr_elem_tys.insert(name.clone(), et);
                    } else if parse_opaque_buf_ctor_name(callee, &lctx.type_params).is_some() {
                        lctx.opaque_buf_vars.insert(name.clone());
                    } else if let Some(st) = lctx.fn_contracts.get(callee).map(|cf| &cf.ret_ty).filter(|t| t.leaves(lctx.structs).is_some()) {
                        register_ret_leaves_cp(name, st, lctx, arr_bounds);
                    } else if let Some(et) = lctx.fn_contracts.get(callee).and_then(|cf| cf.ret_ty.as_buf()) {
                        arr_bounds.insert(name.clone(), et.bounds());
                        lctx.arr_elem_tys.insert(name.clone(), et);
                    } else if lctx.fn_contracts.get(callee).is_some_and(|cf| matches!(cf.ret_ty, RetTy::OpaqueBuf(_))) {
                        lctx.opaque_buf_vars.insert(name.clone());
                    } else if let Some(es) = lctx.infer_enum_schema(init, None) {
                        lctx.register_enum_var(name, &es);
                    } else if let Some(it) = lctx.infer_int_ty(init, None) {
                        lctx.var_tys.insert(name.clone(), it);
                    }
                } else if let AstExpr::MethodCall { recv, method, .. } = init {
                    let mf = lctx.resolve_struct_expr(recv).and_then(|(_, st)| lctx.methods.get(&(st, method.clone())));
                    if let Some(st) = mf.map(|mf| &mf.ret_ty).filter(|t| t.leaves(lctx.structs).is_some()) {
                        register_ret_leaves_cp(name, st, lctx, arr_bounds);
                    } else if let Some(et) = mf.and_then(|mf| mf.ret_ty.as_buf()) {
                        arr_bounds.insert(name.clone(), et.bounds());
                        lctx.arr_elem_tys.insert(name.clone(), et);
                    } else if mf.is_some_and(|mf| matches!(mf.ret_ty, RetTy::OpaqueBuf(_))) {
                        lctx.opaque_buf_vars.insert(name.clone());
                    } else if let Some(es) = lctx.infer_enum_schema(init, None) {
                        lctx.register_enum_var(name, &es);
                    } else if let Some(it) = lctx.infer_int_ty(init, None) {
                        lctx.var_tys.insert(name.clone(), it);
                    }
                } else if let Some(es) = lctx.infer_enum_schema(init, None) {
                    lctx.register_enum_var(name, &es);
                } else if let Some((_, st)) = lctx.resolve_struct_expr(init) {
                    register_local_struct_cp(name, &st, lctx, arr_bounds);
                } else if let Some(arr) = lctx.resolve_slice_var(init) {
                    if let Some(&et) = lctx.arr_elem_tys.get(&arr) {
                        arr_bounds.insert(name.clone(), et.bounds());
                        lctx.arr_elem_tys.insert(name.clone(), et);
                        if let Some(&n) = lctx.arr_lens.get(&arr) {
                            lctx.arr_lens.insert(name.clone(), n);
                        }
                    } else if lctx.opaque_buf_vars.contains(&arr) {
                        lctx.opaque_buf_vars.insert(name.clone());
                    } else if let Some(it) = lctx.infer_int_ty(init, None) {
                        lctx.var_tys.insert(name.clone(), it);
                    }
                } else if let Some(it) = lctx.infer_int_ty(init, None) {
                    lctx.var_tys.insert(name.clone(), it);
                } else if LiftCtx::is_pure_lit(init) {
                    lctx.var_tys.insert(name.clone(), literal_ty(&[init]));
                }
                collect_local_tys_expr(init, lctx, arr_bounds);
            }
            AstStmt::ForRange { var, lo, hi, body, .. } => {
                collect_local_tys_expr(lo, lctx, arr_bounds);
                collect_local_tys_expr(hi, lctx, arr_bounds);
                lctx.var_tys.insert(var.clone(), IntTy::Usize);
                collect_local_tys(body, lctx, arr_bounds);
            }
            AstStmt::While { body, .. } => collect_local_tys(body, lctx, arr_bounds),
            AstStmt::If { then_b, else_b, .. } => {
                collect_local_tys(then_b, lctx, arr_bounds);
                if let Some(eb) = else_b { collect_local_tys(eb, lctx, arr_bounds); }
            }
            AstStmt::IfLet { pat, scrutinee, then_b, else_b } => {
                collect_local_tys_expr(scrutinee, lctx, arr_bounds);
                collect_pat_tys(pat, scrutinee, lctx);
                collect_local_tys(then_b, lctx, arr_bounds);
                if let Some(eb) = else_b { collect_local_tys(eb, lctx, arr_bounds); }
            }
            AstStmt::Expr(e) => collect_local_tys_expr(e, lctx, arr_bounds),
            AstStmt::AssignVar { val, .. } | AstStmt::AssignField { val, .. } => collect_local_tys_expr(val, lctx, arr_bounds),
            AstStmt::AssignIdx { idx, val, .. } | AstStmt::AssignFieldIdx { idx, val, .. } => {
                collect_local_tys_expr(idx, lctx, arr_bounds);
                collect_local_tys_expr(val, lctx, arr_bounds);
            }
            AstStmt::Return(Some(v)) => collect_local_tys_expr(v, lctx, arr_bounds),
            _ => {}
        }
    }
    if let Some(tail) = &blk.tail { collect_local_tys_expr(tail, lctx, arr_bounds); }
}

fn collect_local_tys_expr(
    e: &AstExpr,
    lctx: &mut LiftCtx,
    arr_bounds: &mut BTreeMap<String, (BigInt, BigInt)>,
) {
    match e {
        AstExpr::If { cond, then_b, else_b } => {
            collect_local_tys_expr(cond, lctx, arr_bounds);
            collect_local_tys(then_b, lctx, arr_bounds);
            if let Some(eb) = else_b { collect_local_tys(eb, lctx, arr_bounds); }
        }
        AstExpr::IfLet { pat, scrutinee, then_b, else_b } => {
            collect_local_tys_expr(scrutinee, lctx, arr_bounds);
            collect_pat_tys(pat, scrutinee, lctx);
            collect_local_tys(then_b, lctx, arr_bounds);
            if let Some(eb) = else_b { collect_local_tys(eb, lctx, arr_bounds); }
        }
        AstExpr::Match { scrutinee, arms } => {
            collect_local_tys_expr(scrutinee, lctx, arr_bounds);
            for arm in arms {
                collect_pat_tys(&arm.pat, scrutinee, lctx);
                if let Some(g) = &arm.guard { collect_local_tys_expr(g, lctx, arr_bounds); }
                collect_local_tys_expr(&arm.body, lctx, arr_bounds);
            }
        }
        AstExpr::EnumLit { payloads, .. } | AstExpr::ArrayLit(payloads) => for pe in payloads { collect_local_tys_expr(pe, lctx, arr_bounds); }
        AstExpr::ArrayRepeat(v, _) => collect_local_tys_expr(v, lctx, arr_bounds),
        AstExpr::Block(inner) => collect_local_tys(inner, lctx, arr_bounds),
        AstExpr::Bin(_, a, b) | AstExpr::Cmp(_, a, b) | AstExpr::Logic { a, b, .. } | AstExpr::Implies(a, b) | AstExpr::Min(a, b) | AstExpr::Max(a, b) => {
            collect_local_tys_expr(a, lctx, arr_bounds); collect_local_tys_expr(b, lctx, arr_bounds);
        }
        AstExpr::Neg(x) | AstExpr::Not(x) | AstExpr::Cast(x, _) | AstExpr::Field(x, _) => collect_local_tys_expr(x, lctx, arr_bounds),
        AstExpr::Index(b, i) => { collect_local_tys_expr(b, lctx, arr_bounds); collect_local_tys_expr(i, lctx, arr_bounds); }
        AstExpr::Call { args, .. } => for a in args { collect_local_tys_expr(&a.expr, lctx, arr_bounds); }
        AstExpr::MethodCall { recv, args, .. } => { collect_local_tys_expr(recv, lctx, arr_bounds); for a in args { collect_local_tys_expr(&a.expr, lctx, arr_bounds); } }
        AstExpr::StructLit { fields, .. } => for (_, fe) in fields { collect_local_tys_expr(fe, lctx, arr_bounds); }
        _ => {}
    }
}

fn mark_struct_leaves_mod(
    prefix: &str,
    st: &str,
    structs: &BTreeMap<String, ParsedStruct>,
    mod_vars: &mut BTreeSet<String>,
    mod_arrs: &mut BTreeSet<String>,
    mod_arrs_by_call: &mut BTreeSet<String>,
) {
    if let Some(leaves) = flatten_struct_fields(st, structs) {
        for (path, fkind) in leaves {
            let fv = struct_path_var(prefix, &path);
            match fkind {
                LeafFieldKind::Scalar { .. } => { mod_vars.insert(fv); }
                LeafFieldKind::Slice(_) | LeafFieldKind::Array(_, _) => {
                    mod_arrs.insert(fv.clone());
                    mod_arrs_by_call.insert(fv);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn mark_field_path_mod(
    root: &str,
    path: &[String],
    structs: &BTreeMap<String, ParsedStruct>,
    var_struct_tys: &BTreeMap<String, String>,
    by_call: bool,
    mod_vars: &mut BTreeSet<String>,
    mod_arrs: &mut BTreeSet<String>,
    mod_arrs_by_call: &mut BTreeSet<String>,
) {
    let fv = struct_path_var(root, path);
    if let Some(st) = var_struct_tys.get(root) {
        if let Some(kind) = resolve_field_path_type(st, path, structs) {
            match kind {
                ResolvedFieldKind::Scalar(_) => { mod_vars.insert(fv); }
                ResolvedFieldKind::Slice | ResolvedFieldKind::Array => {
                    mod_arrs.insert(fv.clone());
                    if by_call { mod_arrs_by_call.insert(fv); }
                }
                ResolvedFieldKind::Struct(sub) => {
                    mark_struct_leaves_mod(&fv, &sub, structs, mod_vars, mod_arrs, mod_arrs_by_call);
                }
            }
            return;
        }
    }
    mod_vars.insert(fv);
}

fn mark_inout_arg_mod(
    e: &AstExpr,
    structs: &BTreeMap<String, ParsedStruct>,
    var_struct_tys: &BTreeMap<String, String>,
    mod_vars: &mut BTreeSet<String>,
    mod_arrs: &mut BTreeSet<String>,
    mod_arrs_by_call: &mut BTreeSet<String>,
) {
    match e {
        AstExpr::Var(n) => {
            if let Some(st) = var_struct_tys.get(n) {
                if flatten_struct_fields(st, structs).is_some() {
                    mark_struct_leaves_mod(n, st, structs, mod_vars, mod_arrs, mod_arrs_by_call);
                    return;
                }
            }
            mod_arrs.insert(n.clone());
            mod_arrs_by_call.insert(n.clone());
            mod_vars.insert(n.clone());
        }
        AstExpr::Field(_, _) => {
            if let Some((root, path)) = extract_ast_field_chain(e) {
                if !path.is_empty() {
                    mark_field_path_mod(&root, &path, structs, var_struct_tys, true, mod_vars, mod_arrs, mod_arrs_by_call);
                }
            }
        }
        _ => {}
    }
}

pub(super) fn collect_modified(
    blk: &AstBlock,
    structs: &BTreeMap<String, ParsedStruct>,
    methods: &BTreeMap<(String, String), FnContract>,
    var_struct_tys: &BTreeMap<String, String>,
    mod_vars: &mut BTreeSet<String>,
    mod_arrs: &mut BTreeSet<String>,
    mod_arrs_by_call: &mut BTreeSet<String>,
) {
    for s in &blk.stmts {
        match s {
            AstStmt::Let { init, .. } => collect_modified_expr(init, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call),
            AstStmt::AssignVar { name, val } => {
                mod_vars.insert(name.clone());
                if let Some(st) = var_struct_tys.get(name) {
                    mark_struct_leaves_mod(name, st, structs, mod_vars, mod_arrs, mod_arrs_by_call);
                } else {
                    // If `name` is an array or a slice, its contents and its length change.
                    mod_arrs.insert(name.clone());
                    mod_arrs_by_call.insert(name.clone());
                }
                collect_modified_expr(val, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call);
            }
            AstStmt::AssignField { base, path, val } => {
                mark_field_path_mod(base, path, structs, var_struct_tys, true, mod_vars, mod_arrs, mod_arrs_by_call);
                collect_modified_expr(val, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call);
            }
            AstStmt::AssignIdx { arr, idx, val } => {
                mod_arrs.insert(arr.clone());
                collect_modified_expr(idx, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call);
                collect_modified_expr(val, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call);
            }
            AstStmt::AssignFieldIdx { base, path, idx, val } => {
                mod_arrs.insert(struct_path_var(base, path));
                collect_modified_expr(idx, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call);
                collect_modified_expr(val, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call);
            }
            AstStmt::Return(Some(v)) => collect_modified_expr(v, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call),
            AstStmt::While { body, .. } | AstStmt::ForRange { body, .. } => collect_modified(body, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call),
            AstStmt::If { cond, then_b, else_b } => {
                collect_modified_expr(cond, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call);
                collect_modified(then_b, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call);
                if let Some(eb) = else_b { collect_modified(eb, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call); }
            }
            AstStmt::IfLet { scrutinee, then_b, else_b, .. } => {
                collect_modified_expr(scrutinee, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call);
                collect_modified(then_b, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call);
                if let Some(eb) = else_b { collect_modified(eb, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call); }
            }
            AstStmt::Expr(e) => collect_modified_expr(e, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call),
            _ => {}
        }
    }
    if let Some(t) = &blk.tail { collect_modified_expr(t, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call); }
}

fn collect_modified_expr(
    e: &AstExpr,
    structs: &BTreeMap<String, ParsedStruct>,
    methods: &BTreeMap<(String, String), FnContract>,
    var_struct_tys: &BTreeMap<String, String>,
    mod_vars: &mut BTreeSet<String>,
    mod_arrs: &mut BTreeSet<String>,
    mod_arrs_by_call: &mut BTreeSet<String>,
) {
    match e {
        AstExpr::Call { args, .. } => {
            for a in args {
                if a.is_inout { mark_inout_arg_mod(&a.expr, structs, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call); }
                collect_modified_expr(&a.expr, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call);
            }
        }
        AstExpr::MethodCall { recv, method, args } => {
            if matches!(method.as_str(), "push" | "pop") {
                if let Some((root, path)) = extract_ast_field_chain(recv) {
                    if path.is_empty() {
                        mod_arrs.insert(root.clone());
                        mod_arrs_by_call.insert(root);
                    } else {
                        mark_field_path_mod(&root, &path, structs, var_struct_tys, true, mod_vars, mod_arrs, mod_arrs_by_call);
                    }
                }
            }
            let recv_st = extract_ast_field_chain(recv).and_then(|(root, path)| {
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
                    if mf.params.first().is_some_and(|(_, _, io)| *io) {
                        mark_inout_arg_mod(recv, structs, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call);
                    }
                }
            }
            collect_modified_expr(recv, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call);
            for a in args {
                if a.is_inout { mark_inout_arg_mod(&a.expr, structs, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call); }
                collect_modified_expr(&a.expr, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call);
            }
        }
        AstExpr::If { cond, then_b, else_b } => {
            collect_modified_expr(cond, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call);
            collect_modified(then_b, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call);
            if let Some(eb) = else_b { collect_modified(eb, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call); }
        }
        AstExpr::IfLet { scrutinee, then_b, else_b, .. } => {
            collect_modified_expr(scrutinee, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call);
            collect_modified(then_b, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call);
            if let Some(eb) = else_b { collect_modified(eb, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call); }
        }
        AstExpr::Match { scrutinee, arms } => {
            collect_modified_expr(scrutinee, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call);
            for arm in arms {
                if let Some(g) = &arm.guard { collect_modified_expr(g, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call); }
                collect_modified_expr(&arm.body, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call);
            }
        }
        AstExpr::ArrayRepeat(v, _) => collect_modified_expr(v, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call),
        AstExpr::EnumLit { payloads, .. } | AstExpr::ArrayLit(payloads) => {
            for pe in payloads { collect_modified_expr(pe, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call); }
        }
        AstExpr::Block(b) => collect_modified(b, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call),
        AstExpr::Bin(_, a, b) | AstExpr::Cmp(_, a, b) | AstExpr::Logic { a, b, .. } | AstExpr::Min(a, b) | AstExpr::Max(a, b) => {
            collect_modified_expr(a, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call);
            collect_modified_expr(b, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call);
        }
        AstExpr::Not(x) | AstExpr::Neg(x) | AstExpr::Cast(x, _) | AstExpr::Field(x, _) => {
            collect_modified_expr(x, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call);
        }
        AstExpr::Index(b, i) => {
            collect_modified_expr(b, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call);
            collect_modified_expr(i, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call);
        }
        AstExpr::StructLit { fields, .. } => {
            for (_, fe) in fields { collect_modified_expr(fe, structs, methods, var_struct_tys, mod_vars, mod_arrs, mod_arrs_by_call); }
        }
        _ => {}
    }
}
