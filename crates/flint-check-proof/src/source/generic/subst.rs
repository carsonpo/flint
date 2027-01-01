//! Type-parameter substitution across raw types, AST nodes, and proof-step tokens.

use std::collections::BTreeMap;

use super::super::ast::{
    AstArg, AstBlock, AstExpr, AstMatchArm, AstStmt, EnumSchema, LeafFieldKind, ParamKind,
    ParsedSource, ParsedStruct, RawTy, RetTy, Step, flatten_struct_fields, old_struct_path_var,
};
use super::super::lex::Tok;
use super::super::lift::LiftCtx;
use super::super::parse::Sp;
use super::types::{format_raw_ty, lower_concrete_param_ty};

pub(super) fn subst_raw_ty(ty: &RawTy, subst: &BTreeMap<String, RawTy>) -> RawTy {
    match ty {
        RawTy::Named(n) => subst.get(n).cloned().unwrap_or_else(|| ty.clone()),
        RawTy::Slice(inner) => RawTy::Slice(Box::new(subst_raw_ty(inner, subst))),
        RawTy::Buf(inner) => RawTy::Buf(Box::new(subst_raw_ty(inner, subst))),
        RawTy::Array(n, inner) => RawTy::Array(*n, Box::new(subst_raw_ty(inner, subst))),
        RawTy::Generic { name, args } => RawTy::Generic {
            name: name.clone(),
            args: args.iter().map(|a| subst_raw_ty(a, subst)).collect(),
        },
        RawTy::Refined { .. } | RawTy::Void => ty.clone(),
    }
}

fn subst_param_kind(
    pk: &ParamKind,
    subst: &BTreeMap<String, RawTy>,
    structs: &BTreeMap<String, ParsedStruct>,
    enums: &BTreeMap<String, EnumSchema>,
) -> Result<ParamKind, String> {
    match pk {
        ParamKind::TypeParam(tp) => {
            let ct = subst
                .get(tp)
                .ok_or_else(|| format!("unresolved type parameter `{tp}`"))?;
            Ok(lower_concrete_param_ty(ct, structs, enums)?.0)
        }
        ParamKind::OpaqueSlice(tp) => {
            let ct = subst
                .get(tp)
                .ok_or_else(|| format!("unresolved type parameter `{tp}`"))?;
            let st = RawTy::Slice(Box::new(ct.clone()));
            Ok(lower_concrete_param_ty(&st, structs, enums)?.0)
        }
        ParamKind::OpaqueBuf(tp) => {
            let ct = subst
                .get(tp)
                .ok_or_else(|| format!("unresolved type parameter `{tp}`"))?;
            let bt = RawTy::Buf(Box::new(ct.clone()));
            Ok(lower_concrete_param_ty(&bt, structs, enums)?.0)
        }
        ParamKind::OpaqueArray(n, tp) => {
            let ct = subst
                .get(tp)
                .ok_or_else(|| format!("unresolved type parameter `{tp}`"))?;
            let at = RawTy::Array(*n, Box::new(ct.clone()));
            Ok(lower_concrete_param_ty(&at, structs, enums)?.0)
        }
        other => Ok(other.clone()),
    }
}

pub(super) fn subst_ast_expr(
    e: &AstExpr,
    subst: &BTreeMap<String, RawTy>,
    structs: &BTreeMap<String, ParsedStruct>,
    enums: &BTreeMap<String, EnumSchema>,
) -> Result<AstExpr, String> {
    Ok(match e {
        AstExpr::Int(v) => AstExpr::Int(v.clone()),
        AstExpr::Byte(b) => AstExpr::Byte(*b),
        AstExpr::Bool(b) => AstExpr::Bool(*b),
        AstExpr::Var(n) => AstExpr::Var(n.clone()),
        AstExpr::Old(n) => AstExpr::Old(n.clone()),
        AstExpr::OldPath(r, p) => AstExpr::OldPath(r.clone(), p.clone()),
        AstExpr::Field(b, f) => AstExpr::Field(Box::new(subst_ast_expr(b, subst, structs, enums)?), f.clone()),
        AstExpr::Index(b, i) => AstExpr::Index(
            Box::new(subst_ast_expr(b, subst, structs, enums)?),
            Box::new(subst_ast_expr(i, subst, structs, enums)?),
        ),
        AstExpr::SliceRange(b, lo, hi) => AstExpr::SliceRange(
            Box::new(subst_ast_expr(b, subst, structs, enums)?),
            Box::new(subst_ast_expr(lo, subst, structs, enums)?),
            Box::new(subst_ast_expr(hi, subst, structs, enums)?),
        ),
        AstExpr::Neg(x) => AstExpr::Neg(Box::new(subst_ast_expr(x, subst, structs, enums)?)),
        AstExpr::Not(x) => AstExpr::Not(Box::new(subst_ast_expr(x, subst, structs, enums)?)),
        AstExpr::Cast(inner, ty_name) => {
            let new_ty = match subst.get(ty_name) {
                Some(RawTy::Named(n)) => n.clone(),
                Some(other) => format_raw_ty(other),
                None => ty_name.clone(),
            };
            AstExpr::Cast(Box::new(subst_ast_expr(inner, subst, structs, enums)?), new_ty)
        }
        AstExpr::Bin(op, a, b) => AstExpr::Bin(
            *op,
            Box::new(subst_ast_expr(a, subst, structs, enums)?),
            Box::new(subst_ast_expr(b, subst, structs, enums)?),
        ),
        AstExpr::Cmp(op, a, b) => AstExpr::Cmp(
            *op,
            Box::new(subst_ast_expr(a, subst, structs, enums)?),
            Box::new(subst_ast_expr(b, subst, structs, enums)?),
        ),
        AstExpr::Logic { is_and, a, b } => AstExpr::Logic {
            is_and: *is_and,
            a: Box::new(subst_ast_expr(a, subst, structs, enums)?),
            b: Box::new(subst_ast_expr(b, subst, structs, enums)?),
        },
        AstExpr::Implies(a, b) => AstExpr::Implies(
            Box::new(subst_ast_expr(a, subst, structs, enums)?),
            Box::new(subst_ast_expr(b, subst, structs, enums)?),
        ),
        AstExpr::Forall { var, lo, hi, inc, body } => AstExpr::Forall {
            var: var.clone(),
            lo: Box::new(subst_ast_expr(lo, subst, structs, enums)?),
            hi: Box::new(subst_ast_expr(hi, subst, structs, enums)?),
            inc: *inc,
            body: Box::new(subst_ast_expr(body, subst, structs, enums)?),
        },
        AstExpr::Exists { var, lo, hi, inc, body } => AstExpr::Exists {
            var: var.clone(),
            lo: Box::new(subst_ast_expr(lo, subst, structs, enums)?),
            hi: Box::new(subst_ast_expr(hi, subst, structs, enums)?),
            inc: *inc,
            body: Box::new(subst_ast_expr(body, subst, structs, enums)?),
        },
        AstExpr::Min(a, b) => AstExpr::Min(
            Box::new(subst_ast_expr(a, subst, structs, enums)?),
            Box::new(subst_ast_expr(b, subst, structs, enums)?),
        ),
        AstExpr::Max(a, b) => AstExpr::Max(
            Box::new(subst_ast_expr(a, subst, structs, enums)?),
            Box::new(subst_ast_expr(b, subst, structs, enums)?),
        ),
        AstExpr::Call { callee, type_args, args } => {
            let new_callee = if let Some(rest) = callee.strip_prefix("Buf<") {
                if let Some((et, meth)) = rest.split_once(">::") {
                    if let Some(rep) = subst.get(et) {
                        format!("Buf<{}>::{meth}", format_raw_ty(rep))
                    } else {
                        callee.clone()
                    }
                } else {
                    callee.clone()
                }
            } else {
                callee.clone()
            };
            let new_ta = type_args.iter().map(|t| subst_raw_ty(t, subst)).collect();
            let mut new_args = Vec::with_capacity(args.len());
            for a in args {
                new_args.push(AstArg {
                    is_inout: a.is_inout,
                    expr: subst_ast_expr(&a.expr, subst, structs, enums)?,
                });
            }
            AstExpr::Call { callee: new_callee, type_args: new_ta, args: new_args }
        }
        AstExpr::MethodCall { recv, method, args } => {
            let mut new_args = Vec::with_capacity(args.len());
            for a in args {
                new_args.push(AstArg {
                    is_inout: a.is_inout,
                    expr: subst_ast_expr(&a.expr, subst, structs, enums)?,
                });
            }
            AstExpr::MethodCall {
                recv: Box::new(subst_ast_expr(recv, subst, structs, enums)?),
                method: method.clone(),
                args: new_args,
            }
        }
        AstExpr::StructLit { name, fields } => {
            let mut nfs = Vec::with_capacity(fields.len());
            for (fnm, fe) in fields {
                nfs.push((fnm.clone(), subst_ast_expr(fe, subst, structs, enums)?));
            }
            AstExpr::StructLit { name: name.clone(), fields: nfs }
        }
        AstExpr::ArrayLit(es) => AstExpr::ArrayLit(
            es.iter().map(|x| subst_ast_expr(x, subst, structs, enums)).collect::<Result<_, _>>()?,
        ),
        AstExpr::ArrayRepeat(v, n) => AstExpr::ArrayRepeat(Box::new(subst_ast_expr(v, subst, structs, enums)?), *n),
        AstExpr::EnumLit { enum_name, variant, payloads } => {
            let mut nps = Vec::with_capacity(payloads.len());
            for pe in payloads {
                nps.push(subst_ast_expr(pe, subst, structs, enums)?);
            }
            AstExpr::EnumLit { enum_name: enum_name.clone(), variant: variant.clone(), payloads: nps }
        }
        AstExpr::Match { scrutinee, arms } => {
            let mut narms = Vec::with_capacity(arms.len());
            for arm in arms {
                let g = match &arm.guard {
                    Some(ge) => Some(subst_ast_expr(ge, subst, structs, enums)?),
                    None => None,
                };
                narms.push(AstMatchArm {
                    pat: arm.pat.clone(),
                    guard: g,
                    body: subst_ast_expr(&arm.body, subst, structs, enums)?,
                });
            }
            AstExpr::Match {
                scrutinee: Box::new(subst_ast_expr(scrutinee, subst, structs, enums)?),
                arms: narms,
            }
        }
        AstExpr::If { cond, then_b, else_b } => AstExpr::If {
            cond: Box::new(subst_ast_expr(cond, subst, structs, enums)?),
            then_b: subst_ast_block(then_b, subst, structs, enums)?,
            else_b: match else_b {
                Some(eb) => Some(subst_ast_block(eb, subst, structs, enums)?),
                None => None,
            },
        },
        AstExpr::IfLet { pat, scrutinee, then_b, else_b } => AstExpr::IfLet {
            pat: pat.clone(),
            scrutinee: Box::new(subst_ast_expr(scrutinee, subst, structs, enums)?),
            then_b: subst_ast_block(then_b, subst, structs, enums)?,
            else_b: match else_b {
                Some(eb) => Some(subst_ast_block(eb, subst, structs, enums)?),
                None => None,
            },
        },
        AstExpr::Block(b) => AstExpr::Block(subst_ast_block(b, subst, structs, enums)?),
    })
}

pub(super) fn subst_ast_block(
    blk: &AstBlock,
    subst: &BTreeMap<String, RawTy>,
    structs: &BTreeMap<String, ParsedStruct>,
    enums: &BTreeMap<String, EnumSchema>,
) -> Result<AstBlock, String> {
    let mut stmts = Vec::with_capacity(blk.stmts.len());
    for s in &blk.stmts {
        stmts.push(subst_ast_stmt(s, subst, structs, enums)?);
    }
    let tail = match &blk.tail {
        Some(t) => Some(Box::new(subst_ast_expr(t, subst, structs, enums)?)),
        None => None,
    };
    Ok(AstBlock { stmts, tail })
}

fn subst_ast_stmt(
    s: &AstStmt,
    subst: &BTreeMap<String, RawTy>,
    structs: &BTreeMap<String, ParsedStruct>,
    enums: &BTreeMap<String, EnumSchema>,
) -> Result<AstStmt, String> {
    Ok(match s {
        AstStmt::Let { name, ty, init } => {
            let new_ty = match ty {
                Some(pk) => Some(subst_param_kind(pk, subst, structs, enums)?),
                None => None,
            };
            AstStmt::Let {
                name: name.clone(),
                ty: new_ty,
                init: subst_ast_expr(init, subst, structs, enums)?,
            }
        }
        AstStmt::AssignVar { name, val } => AstStmt::AssignVar {
            name: name.clone(),
            val: subst_ast_expr(val, subst, structs, enums)?,
        },
        AstStmt::AssignField { base, path, val } => AstStmt::AssignField {
            base: base.clone(),
            path: path.clone(),
            val: subst_ast_expr(val, subst, structs, enums)?,
        },
        AstStmt::AssignIdx { arr, idx, val } => AstStmt::AssignIdx {
            arr: arr.clone(),
            idx: subst_ast_expr(idx, subst, structs, enums)?,
            val: subst_ast_expr(val, subst, structs, enums)?,
        },
        AstStmt::AssignFieldIdx { base, path, idx, val } => AstStmt::AssignFieldIdx {
            base: base.clone(),
            path: path.clone(),
            idx: subst_ast_expr(idx, subst, structs, enums)?,
            val: subst_ast_expr(val, subst, structs, enums)?,
        },
        AstStmt::Return(v) => AstStmt::Return(match v {
            Some(e) => Some(subst_ast_expr(e, subst, structs, enums)?),
            None => None,
        }),
        AstStmt::If { cond, then_b, else_b } => AstStmt::If {
            cond: subst_ast_expr(cond, subst, structs, enums)?,
            then_b: subst_ast_block(then_b, subst, structs, enums)?,
            else_b: match else_b {
                Some(eb) => Some(subst_ast_block(eb, subst, structs, enums)?),
                None => None,
            },
        },
        AstStmt::IfLet { pat, scrutinee, then_b, else_b } => AstStmt::IfLet {
            pat: pat.clone(),
            scrutinee: subst_ast_expr(scrutinee, subst, structs, enums)?,
            then_b: subst_ast_block(then_b, subst, structs, enums)?,
            else_b: match else_b {
                Some(eb) => Some(subst_ast_block(eb, subst, structs, enums)?),
                None => None,
            },
        },
        AstStmt::While { label, cond, invariants, decreases, body } => {
            let mut invs = Vec::with_capacity(invariants.len());
            for inv in invariants {
                invs.push(subst_ast_expr(inv, subst, structs, enums)?);
            }
            let dec = match decreases {
                Some(d) => Some(subst_ast_expr(d, subst, structs, enums)?),
                None => None,
            };
            AstStmt::While {
                label: label.clone(),
                cond: subst_ast_expr(cond, subst, structs, enums)?,
                invariants: invs,
                decreases: dec,
                body: subst_ast_block(body, subst, structs, enums)?,
            }
        }
        AstStmt::ForRange { label, var, lo, hi, invariants, body } => {
            let mut invs = Vec::with_capacity(invariants.len());
            for inv in invariants {
                invs.push(subst_ast_expr(inv, subst, structs, enums)?);
            }
            AstStmt::ForRange {
                label: label.clone(),
                var: var.clone(),
                lo: subst_ast_expr(lo, subst, structs, enums)?,
                hi: subst_ast_expr(hi, subst, structs, enums)?,
                invariants: invs,
                body: subst_ast_block(body, subst, structs, enums)?,
            }
        }
        AstStmt::Break(l) => AstStmt::Break(l.clone()),
        AstStmt::Continue(l) => AstStmt::Continue(l.clone()),
        AstStmt::Check(e) => AstStmt::Check(subst_ast_expr(e, subst, structs, enums)?),
        AstStmt::Assert { pred, witnesses } => {
            let mut ws = Vec::with_capacity(witnesses.len());
            for w in witnesses {
                ws.push(subst_ast_expr(w, subst, structs, enums)?);
            }
            AstStmt::Assert { pred: subst_ast_expr(pred, subst, structs, enums)?, witnesses: ws }
        }
        AstStmt::Witness(ws) => {
            let mut nws = Vec::with_capacity(ws.len());
            for w in ws {
                nws.push(subst_ast_expr(w, subst, structs, enums)?);
            }
            AstStmt::Witness(nws)
        }
        AstStmt::UseLemma { name, args } => {
            let mut nargs = Vec::with_capacity(args.len());
            for a in args {
                nargs.push(subst_ast_expr(a, subst, structs, enums)?);
            }
            AstStmt::UseLemma { name: name.clone(), args: nargs }
        }
        AstStmt::Expr(e) => AstStmt::Expr(subst_ast_expr(e, subst, structs, enums)?),
    })
}

fn subst_proof_toks(toks: &[Tok], subst: &BTreeMap<String, RawTy>) -> Vec<Tok> {
    let mut out = Vec::with_capacity(toks.len());
    for (i, t) in toks.iter().enumerate() {
        if let Tok::Ident(n) = t {
            let prev_is_as = i > 0 && matches!(&toks[i - 1], Tok::Ident(k) if k == "as");
            if prev_is_as {
                if let Some(RawTy::Named(cn)) = subst.get(n) {
                    out.push(Tok::Ident(cn.clone()));
                    continue;
                }
            }
        }
        out.push(t.clone());
    }
    out
}

pub(super) fn parse_instantiated_proof_steps(
    proof_toks: &[Tok],
    subst: &BTreeMap<String, RawTy>,
    params: &[(String, ParamKind, bool)],
    ret_ty: &RetTy,
    parsed: &ParsedSource,
) -> Result<Vec<Step>, String> {
    let base_params: Vec<(String, ParamKind)> = params.iter().map(|(n, pk, _)| (n.clone(), pk.clone())).collect();
    let mut lctx = LiftCtx::from_params(
        &base_params,
        ret_ty.clone(),
        true,
        &parsed.structs,
        &parsed.enums,
        &parsed.consts,
        &parsed.specs,
        &parsed.fn_contracts,
        &parsed.methods,
    );
    for (pn, pk, is_io) in params {
        if *is_io {
            match pk {
                ParamKind::Scalar { ty, .. } => {
                    lctx.var_tys.insert(format!("__old_{pn}"), *ty);
                }
                ParamKind::Enum(es) => {
                    lctx.register_old_enum_slot_tys(pn, es);
                }
                ParamKind::Slice(et) => {
                    lctx.arr_elem_tys.insert(format!("__old_{pn}"), *et);
                }
                ParamKind::Array(n, et) => {
                    let oa = format!("__old_{pn}");
                    lctx.arr_lens.insert(oa.clone(), *n);
                    lctx.arr_elem_tys.insert(oa, *et);
                }
                ParamKind::Struct(st) => {
                    if let Some(leaves) = flatten_struct_fields(st, &parsed.structs) {
                        for (path, fk) in leaves {
                            let ofv = old_struct_path_var(pn, &path);
                            match fk {
                                LeafFieldKind::Scalar { ty, .. } => {
                                    lctx.var_tys.insert(ofv, ty);
                                }
                                LeafFieldKind::Slice(et) => {
                                    lctx.arr_elem_tys.insert(ofv, et);
                                }
                                LeafFieldKind::Array(n, et) => {
                                    lctx.arr_lens.insert(ofv.clone(), n);
                                    lctx.arr_elem_tys.insert(ofv, et);
                                }
                            }
                        }
                    }
                }
                ParamKind::TypeParam(_) | ParamKind::OpaqueSlice(_) | ParamKind::OpaqueBuf(_) => {}
                ParamKind::OpaqueArray(n, _) => {
                    lctx.arr_lens.insert(format!("__old_{pn}"), *n);
                }
            }
        }
    }
    let toks = subst_proof_toks(proof_toks, subst);
    let mut sp = Sp {
        toks,
        i: 0,
        struct_names: parsed.structs.keys().cloned().collect(),
        enums: parsed.enums.clone(),
        type_params: Vec::new(),
    };
    sp.parse_proof_steps(&lctx, &parsed.structs)
}
