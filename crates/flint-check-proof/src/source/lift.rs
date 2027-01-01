//! Strict type inference and AST-to-proof-IR (`Term` / `Formula`) lifting.

use crate::{BigInt, BinOp, CmpOp, Formula, Term};
use std::collections::{BTreeMap, BTreeSet};

use super::ast::{
    AstArg, AstBin, AstBlock, AstExpr, AstMatchArm, AstPat, ConstVal, EnumSchema, PayTy, FnContract,
    IntTy, LeafFieldKind, ParamKind, ParsedStruct, ResolvedFieldKind, RetTy, SpecBody, SpecDef,
    SpecInfo, SpecKind, SpecParamKind, U64_MAX, encode_specfn_symbol, enum_payload_var,
    enum_tag_var, extract_ast_field_chain, flatten_struct_fields, is_pow2_u64,
    old_enum_tag_var, old_struct_path_var, resolve_field_path_type,
    struct_path_var,
};
use super::simd::{SIMD_U8_LANES_SYM, SimdMaskSym, SimdVecSym};
use super::spec_unfold::{subst_spec_formula, subst_spec_term};

#[derive(Clone, Debug)]
pub(super) enum EnumExprVal {
    Var { name: String, is_old: bool, schema: EnumSchema },
    /// `payloads` has an expression for each slot, and `args` has the expressions of the program.
    Ctor { schema: EnumSchema, vi: usize, payloads: Vec<AstExpr>, args: Vec<AstExpr> },
}

impl EnumExprVal {
    pub(super) fn schema(&self) -> &EnumSchema {
        match self { Self::Var { schema, .. } | Self::Ctor { schema, .. } => schema }
    }
    pub(super) fn tag_term(&self) -> Term {
        match self {
            Self::Var { name, is_old: false, .. } => Term::Var(enum_tag_var(name)),
            Self::Var { name, is_old: true, .. } => Term::Var(old_enum_tag_var(name)),
            Self::Ctor { vi, .. } => Term::Int(BigInt::from_i128(*vi as i128)),
        }
    }
    pub(super) fn payload_ast_expr(&self, vi: usize, pi: usize) -> Option<AstExpr> {
        match self {
            Self::Var { name, is_old: false, .. } => Some(AstExpr::Var(enum_payload_var(name, vi, pi))),
            Self::Var { name, is_old: true, .. } => Some(AstExpr::Var(format!("__old_{}", enum_payload_var(name, vi, pi)))),
            Self::Ctor { vi: cvi, args, .. } if *cvi == vi => args.get(pi).cloned(),
            _ => None,
        }
    }
}

/// The expression for one field of the struct `e`.
pub(super) fn struct_leaf_expr(e: &AstExpr, path: &[String]) -> Result<AstExpr, String> {
    let Some((first, rest)) = path.split_first() else { return Ok(e.clone()) };
    match e {
        AstExpr::StructLit { fields, .. } => match fields.iter().find(|(n, _)| n == first) {
            Some((_, fe)) => struct_leaf_expr(fe, rest),
            None => Err(format!("the struct value has no field `{first}`")),
        },
        AstExpr::Var(_) | AstExpr::Field(..) => {
            struct_leaf_expr(&AstExpr::Field(Box::new(e.clone()), first.clone()), rest)
        }
        _ => Err("unsupported struct value in an enum".into()),
    }
}

fn collect_pat_bind_names_cp(pat: &AstPat, out: &mut BTreeSet<String>) {
    match pat {
        AstPat::Bind(n) => { if n != "_" { out.insert(n.clone()); } }
        AstPat::Variant { binds, .. } => { for b in binds { collect_pat_bind_names_cp(b, out); } }
        AstPat::Wildcard | AstPat::Int(_) | AstPat::Bool(_) => {}
    }
}

pub(super) fn subst_ast_expr_cp(e: &AstExpr, binds: &BTreeMap<String, AstExpr>) -> AstExpr {
    if binds.is_empty() { return e.clone(); }
    match e {
        AstExpr::Var(n) => binds.get(n).cloned().unwrap_or_else(|| AstExpr::Var(n.clone())),
        AstExpr::Int(_) | AstExpr::Byte(_) | AstExpr::Bool(_) | AstExpr::Old(_) | AstExpr::OldPath(..) => e.clone(),
        AstExpr::Field(b, f) => AstExpr::Field(Box::new(subst_ast_expr_cp(b, binds)), f.clone()),
        AstExpr::Index(b, i) => AstExpr::Index(Box::new(subst_ast_expr_cp(b, binds)), Box::new(subst_ast_expr_cp(i, binds))),
        AstExpr::SliceRange(b, l, h) => AstExpr::SliceRange(Box::new(subst_ast_expr_cp(b, binds)), Box::new(subst_ast_expr_cp(l, binds)), Box::new(subst_ast_expr_cp(h, binds))),
        AstExpr::Neg(x) => AstExpr::Neg(Box::new(subst_ast_expr_cp(x, binds))),
        AstExpr::Not(x) => AstExpr::Not(Box::new(subst_ast_expr_cp(x, binds))),
        AstExpr::Cast(x, t) => AstExpr::Cast(Box::new(subst_ast_expr_cp(x, binds)), t.clone()),
        AstExpr::Bin(op, a, b) => AstExpr::Bin(*op, Box::new(subst_ast_expr_cp(a, binds)), Box::new(subst_ast_expr_cp(b, binds))),
        AstExpr::Cmp(op, a, b) => AstExpr::Cmp(*op, Box::new(subst_ast_expr_cp(a, binds)), Box::new(subst_ast_expr_cp(b, binds))),
        AstExpr::Logic { is_and, a, b } => AstExpr::Logic { is_and: *is_and, a: Box::new(subst_ast_expr_cp(a, binds)), b: Box::new(subst_ast_expr_cp(b, binds)) },
        AstExpr::Implies(a, b) => AstExpr::Implies(Box::new(subst_ast_expr_cp(a, binds)), Box::new(subst_ast_expr_cp(b, binds))),
        AstExpr::Min(a, b) => AstExpr::Min(Box::new(subst_ast_expr_cp(a, binds)), Box::new(subst_ast_expr_cp(b, binds))),
        AstExpr::Max(a, b) => AstExpr::Max(Box::new(subst_ast_expr_cp(a, binds)), Box::new(subst_ast_expr_cp(b, binds))),
        AstExpr::Call { callee, type_args, args } => AstExpr::Call {
            callee: callee.clone(),
            type_args: type_args.clone(),
            args: args.iter().map(|a| AstArg { is_inout: a.is_inout, expr: subst_ast_expr_cp(&a.expr, binds) }).collect(),
        },
        AstExpr::MethodCall { recv, method, args } => AstExpr::MethodCall {
            recv: Box::new(subst_ast_expr_cp(recv, binds)),
            method: method.clone(),
            args: args.iter().map(|a| AstArg { is_inout: a.is_inout, expr: subst_ast_expr_cp(&a.expr, binds) }).collect(),
        },
        AstExpr::ArrayLit(es) => AstExpr::ArrayLit(es.iter().map(|x| subst_ast_expr_cp(x, binds)).collect()),
        AstExpr::ArrayRepeat(v, n) => AstExpr::ArrayRepeat(Box::new(subst_ast_expr_cp(v, binds)), *n),
        AstExpr::EnumLit { enum_name, variant, payloads } => AstExpr::EnumLit {
            enum_name: enum_name.clone(),
            variant: variant.clone(),
            payloads: payloads.iter().map(|p| subst_ast_expr_cp(p, binds)).collect(),
        },
        AstExpr::Forall { var, lo, hi, inc, body } => {
            let mut inner = binds.clone();
            inner.remove(var);
            AstExpr::Forall {
                var: var.clone(),
                lo: Box::new(subst_ast_expr_cp(lo, binds)),
                hi: Box::new(subst_ast_expr_cp(hi, binds)),
                inc: *inc,
                body: Box::new(subst_ast_expr_cp(body, &inner)),
            }
        }
        AstExpr::Exists { var, lo, hi, inc, body } => {
            let mut inner = binds.clone();
            inner.remove(var);
            AstExpr::Exists {
                var: var.clone(),
                lo: Box::new(subst_ast_expr_cp(lo, binds)),
                hi: Box::new(subst_ast_expr_cp(hi, binds)),
                inc: *inc,
                body: Box::new(subst_ast_expr_cp(body, &inner)),
            }
        }
        AstExpr::If { cond, then_b, else_b } => AstExpr::If {
            cond: Box::new(subst_ast_expr_cp(cond, binds)),
            then_b: AstBlock { stmts: then_b.stmts.clone(), tail: then_b.tail.as_ref().map(|t| Box::new(subst_ast_expr_cp(t, binds))) },
            else_b: else_b.as_ref().map(|eb| AstBlock { stmts: eb.stmts.clone(), tail: eb.tail.as_ref().map(|t| Box::new(subst_ast_expr_cp(t, binds))) }),
        },
        AstExpr::Block(b) if b.stmts.is_empty() => AstExpr::Block(AstBlock {
            stmts: Vec::new(),
            tail: b.tail.as_ref().map(|t| Box::new(subst_ast_expr_cp(t, binds))),
        }),
        AstExpr::Match { scrutinee, arms } => {
            let s2 = subst_ast_expr_cp(scrutinee, binds);
            let mut arms2 = Vec::with_capacity(arms.len());
            for arm in arms {
                let mut inner = binds.clone();
                let mut shadowed = BTreeSet::new();
                collect_pat_bind_names_cp(&arm.pat, &mut shadowed);
                for sh in shadowed { inner.remove(&sh); }
                arms2.push(AstMatchArm {
                    pat: arm.pat.clone(),
                    guard: arm.guard.as_ref().map(|g| subst_ast_expr_cp(g, &inner)),
                    body: subst_ast_expr_cp(&arm.body, &inner),
                });
            }
            AstExpr::Match { scrutinee: Box::new(s2), arms: arms2 }
        }
        other => other.clone(),
    }
}

#[derive(Clone)]
pub(super) struct LiftCtx<'a> {
    pub(super) structs: &'a BTreeMap<String, ParsedStruct>,
    pub(super) enums: &'a BTreeMap<String, EnumSchema>,
    pub(super) consts: &'a BTreeMap<String, ConstVal>,
    pub(super) specs: &'a BTreeMap<String, SpecInfo>,
    pub(super) fn_contracts: &'a BTreeMap<String, FnContract>,
    pub(super) methods: &'a BTreeMap<(String, String), FnContract>,
    pub(super) local_names: BTreeSet<String>,
    pub(super) var_tys: BTreeMap<String, IntTy>,
    pub(super) var_struct_tys: BTreeMap<String, String>,
    pub(super) var_enum_tys: BTreeMap<String, EnumSchema>,
    pub(super) arr_elem_tys: BTreeMap<String, IntTy>,
    pub(super) arr_lens: BTreeMap<String, usize>,
    pub(super) opaque_buf_vars: BTreeSet<String>,
    pub(super) type_params: Vec<String>,
    pub(super) simd_env: BTreeMap<String, SimdVecSym>,
    pub(super) mask_env: BTreeMap<String, SimdMaskSym>,
    pub(super) ret_ty: RetTy,
    pub(super) in_contract: bool,
}

impl<'a> LiftCtx<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_params(
        params: &[(String, ParamKind)],
        ret_ty: RetTy,
        in_contract: bool,
        structs: &'a BTreeMap<String, ParsedStruct>,
        enums: &'a BTreeMap<String, EnumSchema>,
        consts: &'a BTreeMap<String, ConstVal>,
        specs: &'a BTreeMap<String, SpecInfo>,
        fn_contracts: &'a BTreeMap<String, FnContract>,
        methods: &'a BTreeMap<(String, String), FnContract>,
    ) -> Self {
        let mut local_names = BTreeSet::new();
        local_names.insert("result".to_string());
        for (pn, _) in params {
            local_names.insert(pn.clone());
        }
        let mut ctx = Self {
            structs, enums, consts, specs, fn_contracts, methods,
            local_names,
            var_tys: BTreeMap::new(), var_struct_tys: BTreeMap::new(),
            var_enum_tys: BTreeMap::new(),
            arr_elem_tys: BTreeMap::new(), arr_lens: BTreeMap::new(),
            opaque_buf_vars: BTreeSet::new(), type_params: Vec::new(),
            simd_env: BTreeMap::new(), mask_env: BTreeMap::new(),
            ret_ty: ret_ty.clone(), in_contract,
        };
        if let RetTy::Enum(ref es) = ret_ty {
            ctx.register_enum_slot_tys("result", es);
        } else if let RetTy::Buf(et) = ret_ty {
            ctx.arr_elem_tys.insert("result".to_string(), et);
        } else if ret_ty.leaves(structs).is_some() {
            super::analysis::register_ret_leaves_cp("result", &ret_ty, &mut ctx, &mut BTreeMap::new());
        } else if matches!(ret_ty, RetTy::OpaqueBuf(_)) {
            ctx.opaque_buf_vars.insert("result".to_string());
        }
        for (pn, pk) in params {
            match pk {
                ParamKind::Scalar { ty, .. } => { ctx.var_tys.insert(pn.clone(), *ty); }
                ParamKind::Slice(et) => { ctx.arr_elem_tys.insert(pn.clone(), *et); }
                ParamKind::Array(n, et) => { ctx.arr_lens.insert(pn.clone(), *n); ctx.arr_elem_tys.insert(pn.clone(), *et); }
                ParamKind::Struct(st) => {
                    ctx.var_struct_tys.insert(pn.clone(), st.clone());
                    if let Some(leaves) = flatten_struct_fields(st, structs) {
                        for (path, fkind) in leaves {
                            let fv = struct_path_var(pn, &path);
                            match fkind {
                                LeafFieldKind::Scalar { ty, .. } => { ctx.var_tys.insert(fv, ty); }
                                LeafFieldKind::Slice(et) => { ctx.arr_elem_tys.insert(fv, et); }
                                LeafFieldKind::Array(n, et) => {
                                    ctx.arr_lens.insert(fv.clone(), n);
                                    ctx.arr_elem_tys.insert(fv, et);
                                }
                            }
                        }
                    }
                }
                ParamKind::Enum(es) => {
                    ctx.register_enum_var(pn, es);
                }
                ParamKind::TypeParam(_) | ParamKind::OpaqueSlice(_) => {}
                ParamKind::OpaqueBuf(_) => { ctx.opaque_buf_vars.insert(pn.clone()); }
                ParamKind::OpaqueArray(n, _) => { ctx.arr_lens.insert(pn.clone(), *n); }
            }
        }
        ctx
    }

    pub(super) fn register_enum_var(&mut self, var: &str, schema: &EnumSchema) {
        self.var_enum_tys.insert(var.to_string(), schema.clone());
        self.register_enum_slot_tys(var, schema);
    }

    pub(super) fn register_enum_slot_tys(&mut self, var: &str, schema: &EnumSchema) {
        self.var_tys.insert(enum_tag_var(var), IntTy::U64);
        for (vi, (_, ptys)) in schema.variants.iter().enumerate() {
            for (pi, &pit) in ptys.iter().enumerate() {
                self.var_tys.insert(schema.slot_var(var, vi, pi), pit);
            }
        }
        for (name, p) in schema.nested_vars(var) {
            match p {
                PayTy::Int(_) => {}
                PayTy::Struct(st, _) => { self.var_struct_tys.insert(name, st.clone()); }
                PayTy::Enum(s) => { self.var_enum_tys.insert(name, (**s).clone()); }
            }
        }
    }

    pub(super) fn register_old_enum_slot_tys(&mut self, var: &str, schema: &EnumSchema) {
        self.register_enum_slot_tys(&format!("__old_{var}"), schema);
    }

    fn infer_pay_ty(&self, e: &AstExpr) -> Option<PayTy> {
        let st = match e {
            AstExpr::StructLit { name, .. } => Some(name),
            AstExpr::Var(n) => self.var_struct_tys.get(n),
            _ => None,
        };
        if let Some(st) = st { return PayTy::from_kind(&ParamKind::Struct(st.clone()), self.structs); }
        if let Some(s) = self.infer_enum_schema(e, None) { return Some(PayTy::Enum(Box::new(s))); }
        self.infer_int_ty(e, None).map(PayTy::Int)
    }

    fn enum_ctor(&self, schema: EnumSchema, vi: usize, args: Vec<AstExpr>) -> Result<EnumExprVal, String> {
        let mut payloads = Vec::with_capacity(schema.variants[vi].1.len());
        for (e, p) in args.iter().zip(&schema.pays[vi]) { self.slot_exprs(e, p, &mut payloads)?; }
        Ok(EnumExprVal::Ctor { schema, vi, payloads, args })
    }

    /// The expression for each slot of the value `e`.
    fn slot_exprs(&self, e: &AstExpr, pty: &PayTy, out: &mut Vec<AstExpr>) -> Result<(), String> {
        let num = |n: usize| AstExpr::Int(BigInt::from_i128(n as i128));
        match pty {
            PayTy::Int(_) => out.push(e.clone()),
            PayTy::Struct(st, leaves) => {
                let ok = match e {
                    AstExpr::StructLit { name, .. } => name == st,
                    _ => self.resolve_struct_expr(e).is_some_and(|(_, found)| &found == st),
                };
                if !ok { return Err(format!("expected a variable or a literal of the struct `{st}` in the enum")); }
                for (path, _) in leaves { out.push(struct_leaf_expr(e, path)?); }
            }
            PayTy::Enum(s) => {
                let ev = self.resolve_enum_expr(e, Some(s))?
                    .ok_or_else(|| format!("expected a variable or a variant of the enum `{}`", s.name))?;
                match ev {
                    EnumExprVal::Var { name, is_old, .. } => {
                        let name = if is_old { format!("__old_{name}") } else { name };
                        out.push(AstExpr::Var(enum_tag_var(&name)));
                        for (nvi, (_, ptys)) in s.variants.iter().enumerate() {
                            for si in 0..ptys.len() { out.push(AstExpr::Var(s.slot_var(&name, nvi, si))); }
                        }
                    }
                    EnumExprVal::Ctor { vi, payloads, .. } => {
                        out.push(num(vi));
                        for (nvi, (_, ptys)) in s.variants.iter().enumerate() {
                            if nvi == vi { out.extend(payloads.iter().cloned()); }
                            else { out.extend((0..ptys.len()).map(|_| num(0))); }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn enum_var_schema(&self, var: &str) -> Option<&EnumSchema> {
        self.var_enum_tys
            .get(var)
            .or_else(|| (var == "result").then(|| self.ret_ty.as_enum()).flatten())
    }

    pub(super) fn is_enum_ctor_callee(&self, callee: &str) -> bool {
        if matches!(callee, "Some" | "Option::Some" | "Ok" | "Result::Ok" | "Err" | "Result::Err") {
            return true;
        }
        if let Some((en, vn)) = callee.split_once("::") {
            if let Some(es) = self.enums.get(en) {
                return es.variant_info(vn).is_some();
            }
        }
        false
    }

    pub(super) fn infer_enum_schema(&self, e: &AstExpr, expected: Option<&EnumSchema>) -> Option<EnumSchema> {
        match e {
            AstExpr::Var(n) => {
                if let Some(s) = self.enum_var_schema(n) { return Some(s.clone()); }
                if n == "None" { return expected.filter(|s| s.base_name == "Option").cloned(); }
                None
            }
            AstExpr::Old(n) => self.enum_var_schema(n).cloned(),
            AstExpr::EnumLit { enum_name, .. } => {
                if enum_name == "Option" { return expected.filter(|s| s.base_name == "Option").cloned(); }
                if enum_name == "Result" { return expected.filter(|s| s.base_name == "Result").cloned(); }
                self.enums.get(enum_name).cloned()
            }
            AstExpr::Call { callee, args, .. } => {
                if matches!(callee.as_str(), "Some" | "Option::Some") && args.len() == 1 {
                    if let Some(s) = expected.filter(|s| s.base_name == "Option") { return Some(s.clone()); }
                    return self.infer_pay_ty(&args[0].expr).map(EnumSchema::option);
                }
                if matches!(callee.as_str(), "Ok" | "Result::Ok" | "Err" | "Result::Err") && args.len() == 1 {
                    return expected.filter(|s| s.base_name == "Result").cloned();
                }
                if let Some((en, _)) = callee.split_once("::") {
                    if let Some(es) = self.enums.get(en) { return Some(es.clone()); }
                }
                self.fn_contracts.get(callee).and_then(|cf| cf.ret_ty.as_enum().cloned())
            }
            AstExpr::MethodCall { recv, method, .. } => {
                if let AstExpr::Var(rv) = recv.as_ref() {
                    if let Some(st) = self.var_struct_tys.get(rv) {
                        return self.methods.get(&(st.clone(), method.clone())).and_then(|mf| mf.ret_ty.as_enum().cloned());
                    }
                }
                None
            }
            AstExpr::If { then_b, else_b, .. } | AstExpr::IfLet { then_b, else_b, .. } => {
                then_b.tail.as_deref().and_then(|t| self.infer_enum_schema(t, expected))
                    .or_else(|| else_b.as_ref().and_then(|eb| eb.tail.as_deref()).and_then(|t| self.infer_enum_schema(t, expected)))
                    .or_else(|| expected.cloned())
            }
            AstExpr::Match { arms, .. } => arms.iter().find_map(|a| self.infer_enum_schema(&a.body, expected)).or_else(|| expected.cloned()),
            AstExpr::Block(b) => b.tail.as_deref().and_then(|t| self.infer_enum_schema(t, expected)).or_else(|| expected.cloned()),
            _ => None,
        }
    }

    pub(super) fn resolve_enum_expr(&self, e: &AstExpr, expected: Option<&EnumSchema>) -> Result<Option<EnumExprVal>, String> {
        match e {
            AstExpr::Var(n) => {
                if let Some(s) = self.enum_var_schema(n) {
                    if let Some(exp) = expected {
                        if exp != s { return Err(format!("enum type mismatch: expected `{}`, found `{}`", exp.name, s.name)); }
                    }
                    return Ok(Some(EnumExprVal::Var { name: n.clone(), is_old: false, schema: s.clone() }));
                }
                if n == "None" && !self.var_tys.contains_key("None") {
                    if let Some(exp) = expected {
                        if exp.base_name != "Option" { return Err(format!("`None` does not match `{}`", exp.name)); }
                        return Ok(Some(EnumExprVal::Ctor { schema: exp.clone(), vi: 0, payloads: Vec::new(), args: Vec::new() }));
                    }
                }
                Ok(None)
            }
            AstExpr::Old(n) => {
                if let Some(s) = self.enum_var_schema(n) {
                    if let Some(exp) = expected {
                        if exp != s { return Err(format!("enum type mismatch: expected `{}`, found `{}`", exp.name, s.name)); }
                    }
                    return Ok(Some(EnumExprVal::Var { name: n.clone(), is_old: true, schema: s.clone() }));
                }
                Ok(None)
            }
            AstExpr::EnumLit { enum_name, variant, payloads } => {
                let schema = if enum_name == "Option" {
                    let exp = expected.ok_or("cannot infer `Option<T>` for `Option::None`")?;
                    if exp.base_name != "Option" { return Err(format!("`Option::{variant}` does not match `{}`", exp.name)); }
                    exp.clone()
                } else {
                    let s = self.enums.get(enum_name).ok_or_else(|| format!("unsupported enum `{enum_name}`"))?.clone();
                    if let Some(exp) = expected {
                        if exp != &s { return Err(format!("enum type mismatch: expected `{}`, found `{}`", exp.name, s.name)); }
                    }
                    s
                };
                let (vi, ptys) = schema.variant_info(variant).ok_or_else(|| format!("enum `{}` has no variant `{variant}`", schema.name))?;
                if payloads.len() != ptys.len() { return Err(format!("`{}::{variant}` payload count mismatch", schema.name)); }
                Ok(Some(self.enum_ctor(schema, vi, payloads.clone())?))
            }
            AstExpr::Call { callee, args, .. } => {
                let spec: Option<(EnumSchema, &str)> = match callee.as_str() {
                    "Some" | "Option::Some" => {
                        let s = if let Some(exp) = expected {
                            if exp.base_name != "Option" { return Err(format!("`{callee}` does not match `{}`", exp.name)); }
                            exp.clone()
                        } else if let Some(a0) = args.first() {
                            let it = self.infer_pay_ty(&a0.expr).ok_or_else(|| {
                                "cannot infer payload type for `Some(...)`".to_string()
                            })?;
                            EnumSchema::option(it)
                        } else { return Err("`Some` expects 1 arg".into()); };
                        Some((s, "Some"))
                    }
                    "Ok" | "Result::Ok" => {
                        let exp = expected.ok_or("cannot infer `Result<T, E>` for `Ok(...)`")?;
                        if exp.base_name != "Result" { return Err(format!("`{callee}` does not match `{}`", exp.name)); }
                        Some((exp.clone(), "Ok"))
                    }
                    "Err" | "Result::Err" => {
                        let exp = expected.ok_or("cannot infer `Result<T, E>` for `Err(...)`")?;
                        if exp.base_name != "Result" { return Err(format!("`{callee}` does not match `{}`", exp.name)); }
                        Some((exp.clone(), "Err"))
                    }
                    other => {
                        if let Some((en, vn)) = other.split_once("::") {
                            if let Some(s) = self.enums.get(en) {
                                if let Some(exp) = expected {
                                    if exp != s { return Err(format!("enum type mismatch: expected `{}`, found `{}`", exp.name, s.name)); }
                                }
                                Some((s.clone(), vn))
                            } else { None }
                        } else { None }
                    }
                };
                if let Some((schema, vn)) = spec {
                    let (vi, ptys) = schema.variant_info(vn).ok_or_else(|| format!("enum `{}` has no variant `{vn}`", schema.name))?;
                    if args.len() != ptys.len() { return Err(format!("`{}::{vn}` payload count mismatch", schema.name)); }
                    let mut payloads = Vec::with_capacity(args.len());
                    for a in args {
                        if a.is_inout { return Err(format!("enum constructor `{callee}` cannot take `inout` args")); }
                        payloads.push(a.expr.clone());
                    }
                    return Ok(Some(self.enum_ctor(schema, vi, payloads)?));
                }
                Ok(None)
            }
            _ => Ok(None),
        }
    }

    pub(super) fn resolve_const(&self, name: &str, bound: &[String]) -> Option<&ConstVal> {
        if self.local_names.contains(name)
            || self.var_tys.contains_key(name)
            || self.var_struct_tys.contains_key(name)
            || self.var_enum_tys.contains_key(name)
            || self.arr_elem_tys.contains_key(name)
            || self.arr_lens.contains_key(name)
            || bound.iter().any(|b| b == name)
        {
            return None;
        }
        self.consts.get(name)
    }

    pub(super) fn const_u64_bound(&self, e: &AstExpr, bound: &[String]) -> Option<u64> {
        match e {
            AstExpr::Int(v) => u64::try_from(v.to_i128()?).ok(),
            AstExpr::Byte(b) => Some(u64::from(*b)),
            AstExpr::Var(n) => {
                let cv = self.resolve_const(n, bound)?;
                if cv.ty == IntTy::Bool {
                    return None;
                }
                u64::try_from(cv.val.to_i128()?).ok()
            }
            _ => None,
        }
    }

    pub(super) fn lift_enum_eq_bound(&self, lhs: &AstExpr, rhs: &AstExpr, bound: &[String]) -> Result<Option<Formula>, String> {
        let Some(schema) = self.infer_enum_schema(lhs, None).or_else(|| self.infer_enum_schema(rhs, None)) else {
            return Ok(None);
        };
        let (Some(lv), Some(rv)) = (self.resolve_enum_expr(lhs, Some(&schema))?, self.resolve_enum_expr(rhs, Some(&schema))?) else {
            return Err(format!("cannot compare enum `{}` with non-enum expression", schema.name));
        };
        let eq = match (&lv, &rv) {
            (EnumExprVal::Ctor { vi: vl, payloads: pl, .. }, EnumExprVal::Ctor { vi: vr, payloads: pr, .. }) => {
                if vl != vr { Formula::False }
                else {
                    let (mut a, mut b) = (Vec::with_capacity(pl.len()), Vec::with_capacity(pl.len()));
                    for (x, y) in pl.iter().zip(pr.iter()) {
                        a.push(self.lift_term_bound(x, bound)?);
                        b.push(self.lift_term_bound(y, bound)?);
                    }
                    Formula::and_f(schema.slots_eq(*vl, &a, &b))
                }
            }
            (EnumExprVal::Var { name, is_old, .. }, EnumExprVal::Ctor { vi, payloads, .. })
            | (EnumExprVal::Ctor { vi, payloads, .. }, EnumExprVal::Var { name, is_old, .. }) => {
                let tv = if *is_old { old_enum_tag_var(name) } else { enum_tag_var(name) };
                let mut cs = vec![Formula::Cmp(CmpOp::Eq, Term::Var(tv), Term::Int(BigInt::from_i128(*vi as i128)))];
                let (mut a, mut b) = (Vec::with_capacity(payloads.len()), Vec::with_capacity(payloads.len()));
                for (pi, pe) in payloads.iter().enumerate() {
                    a.push(Term::Var(if *is_old { schema.old_slot_var(name, *vi, pi) } else { schema.slot_var(name, *vi, pi) }));
                    b.push(self.lift_term_bound(pe, bound)?);
                }
                cs.extend(schema.slots_eq(*vi, &a, &b));
                Formula::and_f(cs)
            }
            (EnumExprVal::Var { name: n1, is_old: o1, schema: s1 }, EnumExprVal::Var { name: n2, is_old: o2, .. }) => {
                let t1 = if *o1 { old_enum_tag_var(n1) } else { enum_tag_var(n1) };
                let t2 = if *o2 { old_enum_tag_var(n2) } else { enum_tag_var(n2) };
                let mut cs = vec![Formula::Cmp(CmpOp::Eq, Term::Var(t1.clone()), Term::Var(t2))];
                for (vi, (_, ptys)) in s1.variants.iter().enumerate() {
                    if ptys.is_empty() { continue; }
                    let side = |n: &str, old: bool| -> Vec<Term> {
                        let name = |pi| if old { s1.old_slot_var(n, vi, pi) } else { s1.slot_var(n, vi, pi) };
                        (0..ptys.len()).map(|pi| Term::Var(name(pi))).collect()
                    };
                    cs.push(Formula::Implies(
                        Box::new(Formula::Cmp(CmpOp::Eq, Term::Var(t1.clone()), Term::Int(BigInt::from_i128(vi as i128)))),
                        Box::new(Formula::and_f(s1.slots_eq(vi, &side(n1, *o1), &side(n2, *o2)))),
                    ));
                }
                Formula::and_f(cs)
            }
        };
        Ok(Some(eq))
    }

    pub(super) fn lift_enum_method_pred(&self, recv: &AstExpr, method: &str, args: &[AstArg]) -> Result<Option<Formula>, String> {
        if !matches!(method, "is_some" | "is_none" | "is_ok" | "is_err") || !args.is_empty() { return Ok(None); }
        let schema = self.infer_enum_schema(recv, None).ok_or_else(|| format!("`.{method}()` receiver is not a known Option/Result"))?;
        let ev = self.resolve_enum_expr(recv, Some(&schema))?.ok_or_else(|| format!("`.{method}()` receiver must be a named Option/Result or literal"))?;
        let want_tag = match (schema.base_name.as_str(), method) {
            ("Option", "is_none") => 0i128,
            ("Option", "is_some") => 1i128,
            ("Result", "is_ok") => 0i128,
            ("Result", "is_err") => 1i128,
            _ => return Err(format!("method `.{method}()` not valid on `{}`", schema.name)),
        };
        Ok(Some(Formula::Cmp(CmpOp::Eq, ev.tag_term(), Term::Int(BigInt::from_i128(want_tag)))))
    }

    pub(super) fn match_pat_cond_and_ast_binds(
        &self,
        pat: &AstPat,
        scrutinee: &AstExpr,
        enum_val: Option<&EnumExprVal>,
        scalar_term: Option<&Term>,
    ) -> Result<(Formula, BTreeMap<String, AstExpr>), String> {
        let mut binds = BTreeMap::new();
        match pat {
            AstPat::Wildcard => Ok((Formula::True, binds)),
            AstPat::Bind(name) => {
                if name != "_" { binds.insert(name.clone(), scrutinee.clone()); }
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
                    if matches!(sp, AstPat::Wildcard) { continue; }
                    let Some(p_ast) = ev.payload_ast_expr(vi, pi) else { continue };
                    let (sub_enum, sub_term) = match pty {
                        _ if matches!(sp, AstPat::Bind(_)) => (None, None),
                        PayTy::Int(_) => (None, Some(self.lift_term(&p_ast)?)),
                        PayTy::Enum(s) => (self.resolve_enum_expr(&p_ast, Some(s))?, None),
                        PayTy::Struct(st, _) => return Err(format!("only a name can match the struct `{st}` in a pattern")),
                    };
                    let (c, b) = self.match_pat_cond_and_ast_binds(sp, &p_ast, sub_enum.as_ref(), sub_term.as_ref())?;
                    conds.push(c);
                    binds.extend(b);
                }
                Ok((Formula::and_f(conds), binds))
            }
        }
    }

    pub(super) fn lift_match_formula_bound(&self, scrutinee: &AstExpr, arms: &[AstMatchArm], bound: &[String]) -> Result<Formula, String> {
        if arms.is_empty() { return Err("empty `match` in formula".into()); }
        let enum_val = if let Some(s) = self.infer_enum_schema(scrutinee, None) { self.resolve_enum_expr(scrutinee, Some(&s))? } else { None };
        let scalar_term = if enum_val.is_none() { Some(self.lift_term_bound(scrutinee, bound)?) } else { None };
        let mut prev_no_match: Vec<Formula> = Vec::new();
        let mut obligs: Vec<Formula> = Vec::new();
        for arm in arms {
            let (pat_cond, binds) = self.match_pat_cond_and_ast_binds(&arm.pat, scrutinee, enum_val.as_ref(), scalar_term.as_ref())?;
            let pat_hit = if prev_no_match.is_empty() {
                pat_cond.clone()
            } else {
                let mut v = prev_no_match.clone();
                v.push(pat_cond.clone());
                Formula::and_f(v)
            };
            let arm_hit = if let Some(g) = &arm.guard {
                let g_sub = subst_ast_expr_cp(g, &binds);
                let gf = self.lift_formula_bound(&g_sub, bound)?;
                prev_no_match.push(Formula::not_f(Formula::and_f(vec![pat_cond, gf.clone()])));
                Formula::and_f(vec![pat_hit, gf])
            } else {
                prev_no_match.push(Formula::not_f(pat_cond));
                pat_hit
            };
            let b_sub = subst_ast_expr_cp(&arm.body, &binds);
            obligs.push(Formula::Implies(Box::new(arm_hit), Box::new(self.lift_formula_bound(&b_sub, bound)?)));
        }
        obligs.push(Formula::Implies(Box::new(Formula::and_f(prev_no_match)), Box::new(Formula::False)));
        Ok(Formula::and_f(obligs))
    }

    pub(super) fn lift_match_term_bound(&self, scrutinee: &AstExpr, arms: &[AstMatchArm], bound: &[String]) -> Result<Term, String> {
        if arms.is_empty() { return Err("empty `match` in proof term".into()); }
        let enum_val = if let Some(s) = self.infer_enum_schema(scrutinee, None) { self.resolve_enum_expr(scrutinee, Some(&s))? } else { None };
        let scalar_term = if enum_val.is_none() { Some(self.lift_term_bound(scrutinee, bound)?) } else { None };
        let mut has_wild = false;
        let mut covered = BTreeSet::new();
        for arm in arms {
            if arm.guard.is_none() {
                match &arm.pat {
                    AstPat::Wildcard | AstPat::Bind(_) => has_wild = true,
                    AstPat::Variant { variant, binds, .. } if binds.iter().all(|b| matches!(b, AstPat::Wildcard | AstPat::Bind(_))) => {
                        covered.insert(variant.clone());
                    }
                    _ => {}
                }
            }
        }
        let exhaustive = has_wild || enum_val.as_ref().is_some_and(|ev| ev.schema().variants.iter().all(|(vn, _)| covered.contains(vn)));
        if !exhaustive { return Err("`match` expression in proof term must be exhaustive".into()); }
        let mut lifted_arms: Vec<(Formula, Term)> = Vec::with_capacity(arms.len());
        for arm in arms {
            let (pat_cond, binds) = self.match_pat_cond_and_ast_binds(&arm.pat, scrutinee, enum_val.as_ref(), scalar_term.as_ref())?;
            let cond = if let Some(g) = &arm.guard {
                let g_sub = subst_ast_expr_cp(g, &binds);
                Formula::and_f(vec![pat_cond, self.lift_formula_bound(&g_sub, bound)?])
            } else { pat_cond };
            let b_sub = subst_ast_expr_cp(&arm.body, &binds);
            lifted_arms.push((cond, self.lift_term_bound(&b_sub, bound)?));
        }
        let mut acc = lifted_arms.pop().unwrap().1;
        while let Some((c, t)) = lifted_arms.pop() {
            acc = Term::ite(c, t, acc);
        }
        Ok(acc)
    }

    pub(super) fn is_pure_lit(e: &AstExpr) -> bool {
        match e {
            AstExpr::Int(_) => true,
            AstExpr::Neg(x) => Self::is_pure_lit(x),
            AstExpr::Bin(_, a, b) => Self::is_pure_lit(a) && Self::is_pure_lit(b),
            _ => false,
        }
    }

    pub(super) fn const_u64(e: &AstExpr) -> Option<u64> {
        let AstExpr::Int(v) = e else { return None; };
        let i = v.to_i128()?;
        u64::try_from(i).ok()
    }

    pub(super) fn resolve_struct_expr(&self, e: &AstExpr) -> Option<(String, String)> {
        let (root, path) = extract_ast_field_chain(e)?;
        let rst = self.var_struct_tys.get(&root)?;
        if path.is_empty() {
            return Some((root, rst.clone()));
        }
        match resolve_field_path_type(rst, &path, self.structs)? {
            ResolvedFieldKind::Struct(sub) => Some((struct_path_var(&root, &path), sub)),
            _ => None,
        }
    }

    pub(super) fn extract_slice_var(e: &AstExpr) -> Option<String> {
        match e {
            AstExpr::Var(n) => Some(n.clone()),
            AstExpr::Old(n) => Some(format!("__old_{n}")),
            AstExpr::MethodCall { recv, method, args }
                if (method == "as_slice" || method == "slice") && args.is_empty() =>
            {
                Self::extract_slice_var(recv)
            }
            _ => None,
        }
    }

    pub(super) fn resolve_slice_var(&self, e: &AstExpr) -> Option<String> {
        match e {
            AstExpr::Var(n) => {
                if self.var_struct_tys.contains_key(n) { None } else { Some(n.clone()) }
            }
            AstExpr::Old(n) => {
                if self.var_struct_tys.contains_key(n) { None } else { Some(format!("__old_{n}")) }
            }
            AstExpr::OldPath(root, path) => {
                let st = self.var_struct_tys.get(root)?;
                match resolve_field_path_type(st, path, self.structs)? {
                    ResolvedFieldKind::Slice | ResolvedFieldKind::Array => {
                        Some(old_struct_path_var(root, path))
                    }
                    _ => None,
                }
            }
            AstExpr::Field(_, _) => {
                let (root, path) = extract_ast_field_chain(e)?;
                let st = self.var_struct_tys.get(&root)?;
                match resolve_field_path_type(st, &path, self.structs)? {
                    ResolvedFieldKind::Slice | ResolvedFieldKind::Array => {
                        Some(struct_path_var(&root, &path))
                    }
                    _ => None,
                }
            }
            AstExpr::MethodCall { recv, method, args }
                if (method == "as_slice" || method == "slice") && args.is_empty() =>
            {
                self.resolve_slice_var(recv)
            }
            _ => None,
        }
    }

    pub(super) fn arr_len_term(&self, arr: &str) -> Term {
        self.arr_lens.get(arr).map_or_else(|| Term::Len(arr.to_string()), |&n| Term::Int(BigInt::from_i128(n as i128)))
    }

    /// The machine type in which compiled code computes `lhs <op> rhs` (`None` as `op` is a
    /// comparison). An untyped literal takes the type of the other operand; a shift has the type
    /// of its left operand; otherwise the wider type wins and, at equal width, the signed type.
    /// `None` means that an operand type is unknown: the caller must refuse the proof.
    pub(super) fn op_int_ty(&self, op: Option<AstBin>, lhs: &AstExpr, rhs: &AstExpr, expected: Option<IntTy>, bound: &[String]) -> Option<IntTy> {
        let narrow = expected.filter(|t| t.bits() <= 64);
        let (l_lit, r_lit) = (Self::is_pure_lit(lhs), Self::is_pure_lit(rhs));
        if matches!(op, Some(AstBin::Shl | AstBin::Shr)) {
            return if l_lit { narrow.or_else(|| Some(literal_ty(&[lhs]))) } else { self.infer_int_ty_bound(lhs, None, bound) };
        }
        if l_lit && r_lit {
            return narrow.or_else(|| Some(literal_ty(&[lhs, rhs])));
        }
        if l_lit {
            return self.infer_int_ty_bound(rhs, None, bound);
        }
        let lt = self.infer_int_ty_bound(lhs, None, bound)?;
        if r_lit {
            return Some(lt);
        }
        let rt = self.infer_int_ty_bound(rhs, None, bound)?;
        let key = |t: IntTy| (t.bits(), t.is_signed());
        Some(if key(rt) > key(lt) { rt } else { lt })
    }

    /// The machine type of a value that one of several expressions supplies: the type that
    /// contains all the others, or `i64` if none does.
    pub(super) fn arms_int_ty(&self, arms: &[&AstExpr], bound: &[String]) -> Option<IntTy> {
        let (mut typed, mut lits): (Option<IntTy>, Option<(BigInt, BigInt)>) = (None, None);
        for a in arms {
            if let Some(r) = literal_range(a) {
                lits = Some(match lits { Some(p) => union(p, r), None => r });
            } else {
                let t = self.infer_int_ty_bound(a, None, bound)?;
                typed = Some(typed.map_or(t, |p| arm_join(p, t)));
            }
        }
        let Some((lo, hi)) = lits else { return typed; };
        let lit_ty = if lo.is_neg() { IntTy::I64 } else { IntTy::U64 };
        Some(match typed {
            None => lit_ty,
            Some(t) if t.contains_range(&lo, &hi) => t,
            Some(t) => arm_join(t, lit_ty),
        })
    }

    /// Refuse an `if`/`match` value if an arm can change when it converts to the common type.
    pub(super) fn check_value_arms(&self, e: &AstExpr, bound: &[String]) -> Result<(), String> {
        let arms = value_arms(e);
        let Some(t) = self.arms_int_ty(&arms, bound) else { return Ok(()); };
        let keeps = |a: &AstExpr| match literal_range(a) {
            Some((lo, hi)) => t.contains_range(&lo, &hi),
            None => self.infer_int_ty_bound(a, None, bound).is_some_and(|at| t.contains(at)),
        };
        if arms.iter().all(|a| keeps(a)) { Ok(()) } else { Err(format!("arms of different integer types do not all fit in `{}`", t.as_str())) }
    }

    /// Add the obligation that `e` keeps its value when compiled code converts it to `dst`.
    pub(super) fn push_fits(&self, e: &AstExpr, dst: IntTy, bound: &[String], out: &mut Vec<Formula>) -> Result<(), String> {
        let fits = dst == IntTy::Bool
            || match (e, literal_range(e)) {
                (AstExpr::Int(v), _) => dst.contains_range(v, v),
                (_, Some((lo, hi))) => dst.contains_range(&lo, &hi),
                _ => self.infer_int_ty_bound(e, None, bound).is_some_and(|src| dst.contains(src)),
            };
        if !fits {
            out.extend(dst.range_obligations(&self.lift_term_bound(e, bound)?));
        }
        Ok(())
    }

    pub(super) fn infer_int_ty(&self, e: &AstExpr, expected: Option<IntTy>) -> Option<IntTy> {
        self.infer_int_ty_bound(e, expected, &[])
    }

    pub(super) fn infer_int_ty_bound(&self, e: &AstExpr, expected: Option<IntTy>, forall_bound: &[String]) -> Option<IntTy> {
        match e {
            AstExpr::Var(n) => self.var_tys.get(n).copied()
                .or_else(|| (n == "result").then(|| self.ret_ty.as_int()).flatten())
                .or_else(|| forall_bound.iter().any(|b| b == n).then_some(IntTy::Usize))
                .or_else(|| self.resolve_const(n, forall_bound).map(|cv| cv.ty)),
            AstExpr::Old(n) => self.var_tys.get(n).copied(),
            AstExpr::OldPath(root, path) => {
                if let Some(st) = self.var_struct_tys.get(root) {
                    if let Some(ResolvedFieldKind::Scalar(it)) = resolve_field_path_type(st, path, self.structs) {
                        return Some(it);
                    }
                }
                if path.last().is_some_and(|l| l == "len") {
                    return Some(IntTy::Usize);
                }
                None
            }
            AstExpr::Bool(_) => Some(IntTy::Bool),
            AstExpr::Byte(_) => Some(IntTy::U8),
            AstExpr::Int(v) => {
                if *v > BigInt::u64_max() {
                    expected.or(Some(IntTy::U128))
                } else {
                    expected
                }
            }
            AstExpr::Field(base, f) => {
                if let Some((root, path)) = extract_ast_field_chain(e) {
                    if let Some(st) = self.var_struct_tys.get(&root) {
                        if let Some(ResolvedFieldKind::Scalar(it)) = resolve_field_path_type(st, &path, self.structs) {
                            return Some(it);
                        }
                    }
                }
                if f == "len" && self.resolve_slice_var(base).is_some() { return Some(IntTy::Usize); }
                if f == "len" { return Some(IntTy::Usize); }
                None
            }
            AstExpr::Index(base, _) => self.resolve_slice_var(base).and_then(|a| self.arr_elem_tys.get(&a).copied()),
            AstExpr::Cast(_, ty) => IntTy::from_name(ty),
            AstExpr::Neg(x) => self.infer_int_ty_bound(x, expected, forall_bound).or(expected),
            // `!` of an integer is an integer.
            AstExpr::Not(x) => self.infer_int_ty_bound(x, expected, forall_bound),
            AstExpr::Cmp(..) | AstExpr::Logic { .. } | AstExpr::Implies(..) | AstExpr::Forall { .. } | AstExpr::Exists { .. } => Some(IntTy::Bool),
            AstExpr::Bin(..) if Self::is_pure_lit(e) => expected,
            AstExpr::Bin(op, lhs, rhs) => self.op_int_ty(Some(*op), lhs, rhs, expected, forall_bound),
            AstExpr::Min(a, b) | AstExpr::Max(a, b) => self.arms_int_ty(&[a, b], forall_bound),
            AstExpr::Call { callee, .. } => match callee.as_str() {
                "u8xN::lanes" => Some(IntTy::Usize),
                "trailing_zeros" => Some(IntTy::U64),
                "cmp_ord" => Some(IntTy::I32),
                _ => {
                    if let Some(si) = self.specs.get(callee) { return si.ret_ty; }
                    self.fn_contracts.get(callee).and_then(|cf| cf.ret_ty.as_int())
                }
            },
            AstExpr::MethodCall { recv, method, .. } => match method.as_str() {
                "load_u32_le" => Some(IntTy::U32),
                "load_u64_le" | "eq_mask" | "movemask" | "trailing_zeros" => Some(IntTy::U64),
                "count_eq" | "count" | "popcount" => Some(IntTy::Usize),
                "any_nonzero" | "is_some" | "is_none" | "is_ok" | "is_err" => Some(IntTy::Bool),
                "pop" => self.resolve_slice_var(recv).and_then(|a| self.arr_elem_tys.get(&a).copied()),
                _ => {
                    if let Some((_, st)) = self.resolve_struct_expr(recv) {
                        return self.methods.get(&(st, method.clone())).and_then(|mf| mf.ret_ty.as_int());
                    }
                    None
                }
            },
            AstExpr::If { .. } | AstExpr::IfLet { .. } | AstExpr::Match { .. } => self.arms_int_ty(&value_arms(e), forall_bound),
            AstExpr::Block(b) => b.tail.as_deref().and_then(|t| self.infer_int_ty_bound(t, expected, forall_bound)).or(expected),
            _ => None,
        }
    }

    fn is_provably_nonneg_bound(&self, e: &AstExpr, bound: &[String]) -> bool {
        match e {
            AstExpr::Int(v) => !v.is_neg(),
            AstExpr::Byte(_) => true,
            AstExpr::Bool(_) => true,
            AstExpr::Field(base, f) => {
                if let Some((root, path)) = extract_ast_field_chain(e) {
                    if let Some(st) = self.var_struct_tys.get(&root) {
                        if let Some(ResolvedFieldKind::Scalar(it)) = resolve_field_path_type(st, &path, self.structs) {
                            return !it.is_signed();
                        }
                    }
                }
                f == "len" && self.resolve_slice_var(base).is_some()
            }
            AstExpr::Var(n) => {
                if let Some(cv) = self.resolve_const(n, bound) {
                    return !cv.val.is_neg();
                }
                self.var_tys.get(n).copied()
                    .or_else(|| (n == "result").then(|| self.ret_ty.as_int()).flatten())
                    .or_else(|| bound.iter().any(|b| b == n).then_some(IntTy::Usize))
                    .is_some_and(|it| !it.is_signed())
            }
            AstExpr::Old(n) => self.var_tys.get(n).is_some_and(|it| !it.is_signed()),
            AstExpr::OldPath(root, path) => {
                if let Some(st) = self.var_struct_tys.get(root) {
                    if let Some(ResolvedFieldKind::Scalar(it)) = resolve_field_path_type(st, path, self.structs) {
                        return !it.is_signed();
                    }
                }
                path.last().is_some_and(|l| l == "len")
            }
            AstExpr::Index(base, _) => self.resolve_slice_var(base).and_then(|a| self.arr_elem_tys.get(&a).copied()).is_some_and(|it| !it.is_signed()),
            AstExpr::Bin(
                AstBin::Add | AstBin::Mul | AstBin::BitAnd | AstBin::BitOr | AstBin::BitXor | AstBin::Shl,
                a,
                b,
            ) => self.is_provably_nonneg_bound(a, bound) && self.is_provably_nonneg_bound(b, bound),
            AstExpr::Bin(AstBin::Shr, a, _) => self.is_provably_nonneg_bound(a, bound),
            _ => false,
        }
    }

    /// A `bool` value that is a formula. `!` of an integer is a different operation.
    fn is_truth_value(&self, e: &AstExpr, bound: &[String]) -> bool {
        match e {
            AstExpr::Cmp(..) | AstExpr::Logic { .. } | AstExpr::Implies(..) | AstExpr::Forall { .. } | AstExpr::Exists { .. } => true,
            AstExpr::Not(x) => self.is_truth_value(x, bound) || self.infer_int_ty_bound(x, None, bound) == Some(IntTy::Bool),
            _ => false,
        }
    }

    pub(super) fn lift_term(&self, e: &AstExpr) -> Result<Term, String> {
        self.lift_term_bound(e, &[])
    }

    pub(super) fn lift_term_bound(&self, e: &AstExpr, bound: &[String]) -> Result<Term, String> {
        match e {
            AstExpr::Int(v) => Ok(Term::Int(v.clone())),
            AstExpr::Byte(b) => Ok(Term::Int(BigInt::from_i128(i128::from(*b)))),
            AstExpr::Bool(b) => Ok(Term::Int(BigInt::from_i128(i128::from(*b)))),
            AstExpr::Var(n) => {
                if let Some(cv) = self.resolve_const(n, bound) {
                    return Ok(Term::Int(cv.val.clone()));
                }
                Ok(Term::Var(n.clone()))
            }
            AstExpr::Old(n) => Ok(Term::Var(format!("__old_{n}"))),
            AstExpr::OldPath(root, path) => {
                if let Some(st) = self.var_struct_tys.get(root) {
                    if let Some(ResolvedFieldKind::Scalar(_)) = resolve_field_path_type(st, path, self.structs) {
                        return Ok(Term::Var(old_struct_path_var(root, path)));
                    }
                }
                if path.last().is_some_and(|l| l == "len") {
                    let prefix = &path[..path.len() - 1];
                    if prefix.is_empty() {
                        if !self.var_struct_tys.contains_key(root) {
                            return Ok(self.arr_len_term(&format!("__old_{root}")));
                        }
                    } else if let Some(st) = self.var_struct_tys.get(root) {
                        if matches!(
                            resolve_field_path_type(st, prefix, self.structs),
                            Some(ResolvedFieldKind::Slice | ResolvedFieldKind::Array)
                        ) {
                            return Ok(self.arr_len_term(&old_struct_path_var(root, prefix)));
                        }
                    }
                }
                Err(format!("unsupported `old({root}.{})` in proof term", path.join(".")))
            }
            _ if self.is_truth_value(e, bound) => {
                Ok(Term::ite(self.lift_formula_bound(e, bound)?, Term::Int(BigInt::one()), Term::Int(BigInt::zero())))
            }
            AstExpr::Neg(x) => Ok(Term::Bin(BinOp::Sub, Box::new(Term::Int(BigInt::zero())), Box::new(self.lift_term_bound(x, bound)?))),
            AstExpr::Field(base, f) => {
                if let Some((root, path)) = extract_ast_field_chain(e) {
                    if let Some(st) = self.var_struct_tys.get(&root) {
                        if let Some(ResolvedFieldKind::Scalar(_)) = resolve_field_path_type(st, &path, self.structs) {
                            return Ok(Term::Var(struct_path_var(&root, &path)));
                        }
                    }
                }
                if f == "len" {
                    let arr = self.resolve_slice_var(base).ok_or("`.len` requires named slice/array variable")?;
                    return Ok(self.arr_len_term(&arr));
                }
                Err(format!("unsupported field `.{f}` in proof term"))
            }
            AstExpr::Index(base, idx) => {
                let arr = self.resolve_slice_var(base).ok_or("indexing requires named slice/array variable")?;
                Ok(Term::Select(arr, Box::new(self.lift_term_bound(idx, bound)?)))
            }
            AstExpr::Min(a, b) => {
                let (at, bt) = (self.lift_term_bound(a, bound)?, self.lift_term_bound(b, bound)?);
                Ok(Term::Ite(Box::new(Formula::Cmp(CmpOp::Le, at.clone(), bt.clone())), Box::new(at), Box::new(bt)))
            }
            AstExpr::Max(a, b) => {
                let (at, bt) = (self.lift_term_bound(a, bound)?, self.lift_term_bound(b, bound)?);
                Ok(Term::Ite(Box::new(Formula::Cmp(CmpOp::Ge, at.clone(), bt.clone())), Box::new(at), Box::new(bt)))
            }
            AstExpr::MethodCall { recv, method, args } if method == "load_u32_le" && args.len() == 1 => {
                let arr = self.resolve_slice_var(recv).ok_or("`.load_u32_le()` requires named slice/array variable")?;
                let idx = self.lift_term_bound(&args[0].expr, bound)?;
                let b0 = Term::Select(arr.clone(), Box::new(idx.clone()));
                let b1 = Term::Select(arr.clone(), Box::new(Term::Bin(BinOp::Add, Box::new(idx.clone()), Box::new(Term::Int(BigInt::one())))));
                let b2 = Term::Select(arr.clone(), Box::new(Term::Bin(BinOp::Add, Box::new(idx.clone()), Box::new(Term::Int(BigInt::from_i128(2))))));
                let b3 = Term::Select(arr.clone(), Box::new(Term::Bin(BinOp::Add, Box::new(idx), Box::new(Term::Int(BigInt::from_i128(3))))));
                let p01 = Term::Bin(BinOp::Add, Box::new(b0), Box::new(Term::Bin(BinOp::Mul, Box::new(b1), Box::new(Term::Int(BigInt::from_i128(256))))));
                let p23 = Term::Bin(
                    BinOp::Add,
                    Box::new(Term::Bin(BinOp::Mul, Box::new(b2), Box::new(Term::Int(BigInt::from_i128(65536))))),
                    Box::new(Term::Bin(BinOp::Mul, Box::new(b3), Box::new(Term::Int(BigInt::from_i128(16777216))))),
                );
                Ok(Term::Bin(BinOp::Add, Box::new(p01), Box::new(p23)))
            }
            AstExpr::MethodCall { recv, method, args } if method == "load_u64_le" && args.len() == 1 => {
                let arr = self.resolve_slice_var(recv).ok_or("`.load_u64_le()` requires named slice/array variable")?;
                let idx = self.lift_term_bound(&args[0].expr, bound)?;
                let mut acc = Term::Select(arr.clone(), Box::new(idx.clone()));
                for k in 1..8i128 {
                    let bk = Term::Select(
                        arr.clone(),
                        Box::new(Term::Bin(BinOp::Add, Box::new(idx.clone()), Box::new(Term::Int(BigInt::from_i128(k))))),
                    );
                    acc = Term::Bin(
                        BinOp::Add,
                        Box::new(acc),
                        Box::new(Term::Bin(BinOp::Mul, Box::new(bk), Box::new(Term::Int(BigInt::from_i128(1i128 << (k * 8)))))),
                    );
                }
                Ok(acc)
            }
            AstExpr::MethodCall { recv, method, args } if (method == "count" || method == "popcount") && args.is_empty() => {
                let Some(SimdVecSym::EqMask16 { arr, base: idx, needle }) = self.try_lift_simd(recv) else {
                    return Err("`.count()` receiver is not a trackable `u8x16` equality mask".into());
                };
                let mut sum = Term::Int(BigInt::zero());
                for k in 0..16i128 {
                    let sel = Term::Select(arr.clone(), Box::new(Term::Bin(BinOp::Add, Box::new(idx.clone()), Box::new(Term::Int(BigInt::from_i128(k))))));
                    let lane = Term::Ite(
                        Box::new(Formula::Cmp(CmpOp::Eq, sel, needle.clone())),
                        Box::new(Term::Int(BigInt::one())),
                        Box::new(Term::Int(BigInt::zero())),
                    );
                    sum = Term::Bin(BinOp::Add, Box::new(sum), Box::new(lane));
                }
                Ok(sum)
            }
            AstExpr::MethodCall { recv, method, args } if method == "count_eq" && args.len() == 1 => {
                let lhs = self.try_lift_simd(recv).ok_or("`.count_eq()` receiver is not a trackable SIMD vector")?;
                let rhs = self.try_lift_simd(&args[0].expr).ok_or("`.count_eq()` argument is not a trackable SIMD vector")?;
                if lhs.width() != rhs.width() { return Err("`.count_eq()` operand SIMD widths do not match".into()); }
                let (arr, base, needle, width) = match (lhs, rhs) {
                    (SimdVecSym::Load { width, arr, base }, SimdVecSym::Splat { val, .. })
                    | (SimdVecSym::Splat { val, .. }, SimdVecSym::Load { width, arr, base }) => (arr, base, val, width),
                    _ => return Err("`.count_eq()` requires one `u8x*::load(slice, idx)` and one `u8x*::splat(byte)`".into()),
                };
                let hi = Term::Bin(BinOp::Add, Box::new(base.clone()), Box::new(width.to_term()));
                Ok(Term::RangeCount(arr, Box::new(needle), Box::new(base), Box::new(hi)))
            }
            AstExpr::MethodCall { recv, method, args } if matches!(method.as_str(), "is_some" | "is_none" | "is_ok" | "is_err") && args.is_empty() => {
                let f = self.lift_enum_method_pred(recv, method, args)?.unwrap();
                Ok(Term::ite(f, Term::Int(BigInt::one()), Term::Int(BigInt::zero())))
            }
            AstExpr::MethodCall { recv, method, args } if method == "trailing_zeros" && args.is_empty() => {
                Ok(Term::Uninterp("trailing_zeros".to_string(), vec![self.lift_term_bound(recv, bound)?]))
            }
            AstExpr::Call { callee, args, .. } => {
                if callee == "u8xN::lanes" && args.is_empty() {
                    return Ok(Term::Var(SIMD_U8_LANES_SYM.to_string()));
                }
                if callee == "trailing_zeros" && args.len() == 1 {
                    return Ok(Term::Uninterp("trailing_zeros".to_string(), vec![self.lift_term_bound(&args[0].expr, bound)?]));
                }
                if callee == "cmp_ord" && args.len() == 2 {
                    let a = self.lift_term_bound(&args[0].expr, bound)?;
                    let b = self.lift_term_bound(&args[1].expr, bound)?;
                    let concrete_scalar = self
                        .infer_int_ty_bound(&args[0].expr, None, bound)
                        .or_else(|| self.infer_int_ty_bound(&args[1].expr, None, bound))
                        .is_some();
                    if concrete_scalar {
                        return Ok(Term::ite(
                            Formula::Cmp(CmpOp::Lt, a.clone(), b.clone()),
                            Term::Int(BigInt::from_i128(-1)),
                            Term::ite(
                                Formula::Cmp(CmpOp::Eq, a, b),
                                Term::Int(BigInt::zero()),
                                Term::Int(BigInt::one()),
                            ),
                        ));
                    }
                    return Ok(Term::Uninterp("cmp_ord".to_string(), vec![a, b]));
                }
                if let Some(si) = self.specs.get(callee) {
                    match &si.kind {
                        SpecKind::ByteCount if args.len() == 2 => {
                            let needle = self.lift_term_bound(&args[1].expr, bound)?;
                            if let Some(arr) = self.resolve_slice_var(&args[0].expr) {
                                return Ok(Term::RangeCount(arr.clone(), Box::new(needle), Box::new(Term::Int(BigInt::zero())), Box::new(Term::Len(arr))));
                            } else if let AstExpr::SliceRange(base, lo, hi) = &args[0].expr {
                                let arr = self.resolve_slice_var(base).ok_or("slice range base must be a variable")?;
                                return Ok(Term::RangeCount(arr, Box::new(needle), Box::new(self.lift_term_bound(lo, bound)?), Box::new(self.lift_term_bound(hi, bound)?)));
                            }
                            return Err(format!("unsupported first arg to spec `{callee}`"));
                        }
                        SpecKind::RangeProd if args.len() == 3 => {
                            let arr = self.resolve_slice_var(&args[0].expr).ok_or_else(|| format!("first arg to `{callee}` must be a slice/array variable"))?;
                            return Ok(Term::RangeProd(arr, Box::new(self.lift_term_bound(&args[1].expr, bound)?), Box::new(self.lift_term_bound(&args[2].expr, bound)?)));
                        }
                        SpecKind::General(def) if args.len() == def.params.len() => {
                            let (slice_args, scalar_args) = self.lift_spec_call_args_bound(def, args, bound)?;
                            if def.is_symbol() {
                                return Ok(Term::Uninterp(encode_specfn_symbol(&def.name, &slice_args), scalar_args));
                            }
                            return Ok(match &def.body {
                                SpecBody::Term(bt) => subst_spec_term(bt, &def.params, &slice_args, &scalar_args),
                                SpecBody::Formula(bf) => Term::ite(
                                    subst_spec_formula(bf, &def.params, &slice_args, &scalar_args),
                                    Term::Int(BigInt::one()),
                                    Term::Int(BigInt::zero()),
                                ),
                            });
                        }
                        _ => return Err(format!("spec `{callee}` arity mismatch")),
                    }
                }
                Err(format!("unsupported call `{callee}(...)` in proof term"))
            }
            AstExpr::If { cond, then_b, else_b } => {
                if !then_b.stmts.is_empty() { return Err("`if` in proof term requires single tail expression".into()); }
                let tt = then_b.tail.as_deref().ok_or("`if` in proof term missing `then` value")?;
                let eb = else_b.as_ref().ok_or("`if` in proof term requires `else` branch")?;
                if !eb.stmts.is_empty() { return Err("`if` in proof term requires single tail expression in `else`".into()); }
                let et = eb.tail.as_deref().ok_or("`if` in proof term missing `else` value")?;
                Ok(Term::ite(self.lift_formula_bound(cond, bound)?, self.lift_term_bound(tt, bound)?, self.lift_term_bound(et, bound)?))
            }
            AstExpr::Match { scrutinee, arms } => self.lift_match_term_bound(scrutinee, arms, bound),
            AstExpr::Block(b) if b.stmts.is_empty() => {
                let t = b.tail.as_deref().ok_or("empty block expression in proof term")?;
                self.lift_term_bound(t, bound)
            }
            AstExpr::Cast(inner, ty_name) => {
                let dst = IntTy::from_name(ty_name).ok_or_else(|| format!("unsupported cast target `{ty_name}`"))?;
                if self.in_contract {
                    let (dlo, dhi) = dst.bounds();
                    let lossless = match inner.as_ref() {
                        AstExpr::Int(v) => *v >= dlo && *v <= dhi,
                        AstExpr::Var(n) if self.resolve_const(n, bound).is_some() => {
                            let cv = self.resolve_const(n, bound).unwrap();
                            cv.val >= dlo && cv.val <= dhi
                        }
                        _ => self.infer_int_ty_bound(inner, None, bound).is_some_and(|src| {
                            let (slo, shi) = src.bounds();
                            slo >= dlo && shi <= dhi
                        }),
                    };
                    if !lossless {
                        return Err(format!("narrowing or sign-changing cast `as {ty_name}` is not permitted in theorems/contracts"));
                    }
                    return self.lift_term_bound(inner, bound);
                }
                let t = self.lift_term_bound(inner, bound)?;
                Ok(match dst {
                    IntTy::U8 => Term::Bin(BinOp::Mod, Box::new(t), Box::new(Term::Int(BigInt::from_i128(256)))),
                    IntTy::U16 => Term::Bin(BinOp::Mod, Box::new(t), Box::new(Term::Int(BigInt::from_i128(65536)))),
                    IntTy::U32 => Term::Bin(BinOp::Mod, Box::new(t), Box::new(Term::Int(BigInt::from_i128(1i128 << 32)))),
                    _ => t,
                })
            }
            AstExpr::Bin(op, a, b) => match op {
                AstBin::Add => Ok(Term::Bin(BinOp::Add, Box::new(self.lift_term_bound(a, bound)?), Box::new(self.lift_term_bound(b, bound)?))),
                AstBin::Sub => Ok(Term::Bin(BinOp::Sub, Box::new(self.lift_term_bound(a, bound)?), Box::new(self.lift_term_bound(b, bound)?))),
                AstBin::Mul => Ok(Term::Bin(BinOp::Mul, Box::new(self.lift_term_bound(a, bound)?), Box::new(self.lift_term_bound(b, bound)?))),
                AstBin::Div => Ok(Term::Bin(BinOp::Div, Box::new(self.lift_term_bound(a, bound)?), Box::new(self.lift_term_bound(b, bound)?))),
                AstBin::Mod => Ok(Term::Bin(BinOp::Mod, Box::new(self.lift_term_bound(a, bound)?), Box::new(self.lift_term_bound(b, bound)?))),
                AstBin::Shr => {
                    if let Some(k) = self.const_u64_bound(b, bound).filter(|&k| k < 63) {
                        if self.in_contract {
                            let is_unsigned_ty = matches!(a.as_ref(), AstExpr::Int(_) | AstExpr::Byte(_) | AstExpr::Bool(_))
                                || self.infer_int_ty_bound(a, None, bound).is_some_and(|it| !it.is_signed());
                            if !is_unsigned_ty {
                                return Err("`>>` in theorems/contracts requires unsigned operand type".into());
                            }
                            if let Some(it) = self.infer_int_ty_bound(a, None, bound) {
                                if k >= it.bits() as u64 { return Err(format!("`>>` shift count `{k}` >= operand width")); }
                            }
                        }
                        return Ok(Term::Bin(BinOp::Div, Box::new(self.lift_term_bound(a, bound)?), Box::new(Term::Int(BigInt::from_i128(1i128 << k)))));
                    }
                    Ok(Term::Bin(BinOp::Shr, Box::new(self.lift_term_bound(a, bound)?), Box::new(self.lift_term_bound(b, bound)?)))
                }
                AstBin::Shl => {
                    if let Some(k) = self.const_u64_bound(b, bound).filter(|&k| k < 63) {
                        if self.in_contract {
                            if let Some(av) = self.const_u64_bound(a, bound) {
                                let prod = (av as i128).checked_mul(1i128 << k).filter(|&p| p <= U64_MAX).ok_or("constant `<<` overflows u64")?;
                                return Ok(Term::Int(BigInt::from_i128(prod)));
                            }
                        }
                        return Ok(Term::Bin(BinOp::Mul, Box::new(self.lift_term_bound(a, bound)?), Box::new(Term::Int(BigInt::from_i128(1i128 << k)))));
                    }
                    Ok(Term::Bin(BinOp::Shl, Box::new(self.lift_term_bound(a, bound)?), Box::new(self.lift_term_bound(b, bound)?)))
                }
                AstBin::BitAnd => {
                    if let Some(m) = self.const_u64_bound(b, bound).filter(|&m| m > 0 && is_pow2_u64(m.wrapping_add(1))) {
                        if self.is_provably_nonneg_bound(a, bound) {
                            return Ok(Term::Bin(BinOp::Mod, Box::new(self.lift_term_bound(a, bound)?), Box::new(Term::Int(BigInt::from_i128((m as i128) + 1)))));
                        }
                    } else if let Some(m) = self.const_u64_bound(a, bound).filter(|&m| m > 0 && is_pow2_u64(m.wrapping_add(1))) {
                        if self.is_provably_nonneg_bound(b, bound) {
                            return Ok(Term::Bin(BinOp::Mod, Box::new(self.lift_term_bound(b, bound)?), Box::new(Term::Int(BigInt::from_i128((m as i128) + 1)))));
                        }
                    }
                    Ok(Term::Bin(BinOp::BitAnd, Box::new(self.lift_term_bound(a, bound)?), Box::new(self.lift_term_bound(b, bound)?)))
                }
                AstBin::BitOr => Ok(Term::Bin(BinOp::BitOr, Box::new(self.lift_term_bound(a, bound)?), Box::new(self.lift_term_bound(b, bound)?))),
                AstBin::BitXor => Ok(Term::Bin(BinOp::BitXor, Box::new(self.lift_term_bound(a, bound)?), Box::new(self.lift_term_bound(b, bound)?))),
            },
            _ => Err("expected arithmetic term expression".into()),
        }
    }

    fn lift_cmp_ord_zero_bound(&self, op: CmpOp, a: &AstExpr, b: &AstExpr, bound: &[String]) -> Result<Option<Formula>, String> {
        let (cmp_args, flipped) = if Self::const_u64(b) == Some(0) {
            if let AstExpr::Call { callee, args, .. } = a {
                if callee == "cmp_ord" && args.len() == 2 {
                    (args, false)
                } else {
                    return Ok(None);
                }
            } else {
                return Ok(None);
            }
        } else if Self::const_u64(a) == Some(0) {
            if let AstExpr::Call { callee, args, .. } = b {
                if callee == "cmp_ord" && args.len() == 2 {
                    (args, true)
                } else {
                    return Ok(None);
                }
            } else {
                return Ok(None);
            }
        } else {
            return Ok(None);
        };
        let concrete_scalar = self
            .infer_int_ty_bound(&cmp_args[0].expr, None, bound)
            .or_else(|| self.infer_int_ty_bound(&cmp_args[1].expr, None, bound))
            .is_some();
        if !concrete_scalar {
            return Ok(None);
        }
        let x = self.lift_term_bound(&cmp_args[0].expr, bound)?;
        let y = self.lift_term_bound(&cmp_args[1].expr, bound)?;
        let (l, r) = if flipped { (y, x) } else { (x, y) };
        Ok(Some(Formula::Cmp(op, l, r)))
    }

    pub(super) fn lift_formula(&self, e: &AstExpr) -> Result<Formula, String> {
        self.lift_formula_bound(e, &[])
    }

    pub(super) fn lift_formula_bound(&self, e: &AstExpr, bound: &[String]) -> Result<Formula, String> {
        match e {
            AstExpr::Bool(true) => Ok(Formula::True),
            AstExpr::Bool(false) => Ok(Formula::False),
            AstExpr::Var(n) => {
                if let Some(cv) = self.resolve_const(n, bound) {
                    return Ok(if cv.val.is_zero() { Formula::False } else { Formula::True });
                }
                Ok(Formula::Cmp(CmpOp::Ne, Term::Var(n.clone()), Term::Int(BigInt::zero())))
            }
            AstExpr::Old(_) | AstExpr::OldPath(..) => {
                Ok(Formula::Cmp(CmpOp::Ne, self.lift_term_bound(e, bound)?, Term::Int(BigInt::zero())))
            }
            AstExpr::Field(_, f) => {
                if let Some((root, path)) = extract_ast_field_chain(e) {
                    if let Some(st) = self.var_struct_tys.get(&root) {
                        if let Some(ResolvedFieldKind::Scalar(_)) = resolve_field_path_type(st, &path, self.structs) {
                            return Ok(Formula::Cmp(CmpOp::Ne, Term::Var(struct_path_var(&root, &path)), Term::Int(BigInt::zero())));
                        }
                    }
                }
                Err(format!("unsupported field `.{f}` in boolean formula"))
            }
            AstExpr::Not(x) => Ok(Formula::not_f(self.lift_formula_bound(x, bound)?)),
            AstExpr::MethodCall { recv, method, args } if matches!(method.as_str(), "is_some" | "is_none" | "is_ok" | "is_err") && args.is_empty() => {
                Ok(self.lift_enum_method_pred(recv, method, args)?.unwrap())
            }
            AstExpr::MethodCall { recv, method, args } if method == "any_nonzero" && args.is_empty() => {
                let v = self.try_lift_simd(recv).ok_or("`.any_nonzero()` receiver is not a trackable SIMD vector")?;
                let base = v.common_base().unwrap_or_else(|| Term::Int(BigInt::zero()));
                let var = "__lane_k".to_string();
                let kt = Term::Var(var.clone());
                let nz_pred = v.lane_is_nonzero(&kt, &base).ok_or("unsupported lane predicate for `.any_nonzero()`")?;
                let hi = Term::Bin(BinOp::Add, Box::new(base.clone()), Box::new(v.width().to_term()));
                Ok(Formula::not_f(Formula::Forall {
                    var,
                    lo: base,
                    hi,
                    body: Box::new(Formula::not_f(nz_pred)),
                }))
            }
            AstExpr::Cmp(op @ (CmpOp::Eq | CmpOp::Ne), a, b) => {
                let inline_mask = if Self::const_u64(b) == Some(0) && !matches!(a.as_ref(), AstExpr::Var(_)) {
                    self.try_lift_simd_mask(a)
                } else if Self::const_u64(a) == Some(0) && !matches!(b.as_ref(), AstExpr::Var(_)) {
                    self.try_lift_simd_mask(b)
                } else {
                    None
                };
                if let Some(msym) = inline_mask {
                    let hi = Term::Bin(BinOp::Add, Box::new(msym.base.clone()), Box::new(msym.width.to_term()));
                    let all_false = Formula::Forall {
                        var: msym.var,
                        lo: msym.base,
                        hi,
                        body: Box::new(Formula::not_f(msym.pred)),
                    };
                    return Ok(if *op == CmpOp::Eq { all_false } else { Formula::not_f(all_false) });
                }
                if let Some(eq_f) = self.lift_enum_eq_bound(a, b, bound)? {
                    return Ok(if *op == CmpOp::Eq { eq_f } else { Formula::not_f(eq_f) });
                }
                if let Some(f) = self.lift_cmp_ord_zero_bound(*op, a, b, bound)? {
                    return Ok(f);
                }
                Ok(Formula::Cmp(*op, self.lift_term_bound(a, bound)?, self.lift_term_bound(b, bound)?))
            }
            AstExpr::Cmp(op, a, b) => {
                if let Some(f) = self.lift_cmp_ord_zero_bound(*op, a, b, bound)? {
                    return Ok(f);
                }
                Ok(Formula::Cmp(*op, self.lift_term_bound(a, bound)?, self.lift_term_bound(b, bound)?))
            }
            AstExpr::Logic { is_and: true, a, b } => Ok(Formula::and_f(vec![self.lift_formula_bound(a, bound)?, self.lift_formula_bound(b, bound)?])),
            AstExpr::Logic { is_and: false, a, b } => Ok(Formula::or_f(vec![self.lift_formula_bound(a, bound)?, self.lift_formula_bound(b, bound)?])),
            AstExpr::Implies(a, b) => Ok(Formula::Implies(Box::new(self.lift_formula_bound(a, bound)?), Box::new(self.lift_formula_bound(b, bound)?))),
            AstExpr::Forall { var, lo, hi, inc, body } => {
                let lt = self.lift_term_bound(lo, bound)?;
                let ht_raw = self.lift_term_bound(hi, bound)?;
                let ht = if *inc { Term::Bin(BinOp::Add, Box::new(ht_raw), Box::new(Term::Int(BigInt::one()))) } else { ht_raw };
                let mut inner_bound = bound.to_vec();
                super::ast::check_plain_name(var)?;
                inner_bound.push(var.clone());
                Ok(Formula::Forall { var: var.clone(), lo: lt, hi: ht, body: Box::new(self.lift_formula_bound(body, &inner_bound)?) })
            }
            AstExpr::Exists { var, lo, hi, inc, body } => {
                let lt = self.lift_term_bound(lo, bound)?;
                let ht_raw = self.lift_term_bound(hi, bound)?;
                let ht = if *inc { Term::Bin(BinOp::Add, Box::new(ht_raw), Box::new(Term::Int(BigInt::one()))) } else { ht_raw };
                let mut inner_bound = bound.to_vec();
                super::ast::check_plain_name(var)?;
                inner_bound.push(var.clone());
                Ok(Formula::Exists { var: var.clone(), lo: lt, hi: ht, body: Box::new(self.lift_formula_bound(body, &inner_bound)?) })
            }
            AstExpr::Call { callee, args, .. } => {
                if let Some(SpecInfo { kind: SpecKind::General(def), .. }) = self.specs.get(callee) {
                    if def.ret_ty != IntTy::Bool {
                        return Err(format!("spec fn `{callee}` does not return `bool` in formula position"));
                    }
                    if args.len() != def.params.len() {
                        return Err(format!("spec `{callee}` arity mismatch"));
                    }
                    let (slice_args, scalar_args) = self.lift_spec_call_args_bound(def, args, bound)?;
                    if def.is_symbol() {
                        let uf = Term::Uninterp(encode_specfn_symbol(&def.name, &slice_args), scalar_args);
                        return Ok(Formula::Cmp(CmpOp::Eq, uf, Term::Int(BigInt::one())));
                    }
                    let SpecBody::Formula(bf) = &def.body else {
                        return Err(format!("internal error: bool spec `{callee}` has non-formula body"));
                    };
                    return Ok(subst_spec_formula(bf, &def.params, &slice_args, &scalar_args));
                }
                Err(format!("unsupported call `{callee}(...)` in boolean formula"))
            }
            AstExpr::If { cond, then_b, else_b } => {
                if !then_b.stmts.is_empty() { return Err("`if` in formula requires single tail expression".into()); }
                let tt = then_b.tail.as_deref().ok_or("`if` in formula missing `then` branch")?;
                let eb = else_b.as_ref().ok_or("`if` in formula requires `else` branch")?;
                if !eb.stmts.is_empty() { return Err("`if` in formula requires single tail expression in `else`".into()); }
                let et = eb.tail.as_deref().ok_or("`if` in formula missing `else` branch")?;
                let c = self.lift_formula_bound(cond, bound)?;
                let tf = self.lift_formula_bound(tt, bound)?;
                let ef = self.lift_formula_bound(et, bound)?;
                Ok(Formula::and_f(vec![
                    Formula::Implies(Box::new(c.clone()), Box::new(tf)),
                    Formula::Implies(Box::new(Formula::not_f(c)), Box::new(ef)),
                ]))
            }
            AstExpr::Match { scrutinee, arms } => self.lift_match_formula_bound(scrutinee, arms, bound),
            AstExpr::Block(b) if b.stmts.is_empty() => {
                let t = b.tail.as_deref().ok_or("empty block expression in formula")?;
                self.lift_formula_bound(t, bound)
            }
            _ => Err("expected boolean formula".into()),
        }
    }

    pub(super) fn lift_spec_call_args_bound(&self, def: &SpecDef, args: &[AstArg], bound: &[String]) -> Result<(Vec<String>, Vec<Term>), String> {
        let mut slice_args = Vec::new();
        let mut scalar_args = Vec::new();
        for ((pname, pk), arg) in def.params.iter().zip(args.iter()) {
            if arg.is_inout {
                return Err(format!("spec fn `{}` argument `{pname}` cannot be `inout`", def.name));
            }
            match pk {
                SpecParamKind::Scalar { .. } => scalar_args.push(self.lift_term_bound(&arg.expr, bound)?),
                SpecParamKind::Slice { lo, hi } | SpecParamKind::Array { lo, hi, .. } => {
                    let arr = self.resolve_slice_var(&arg.expr)
                        .ok_or_else(|| format!("spec fn `{}` parameter `{pname}` requires a slice/array variable", def.name))?;
                    if let Some(&et) = self.arr_elem_tys.get(&arr) {
                        let (clo, chi) = et.bounds();
                        if clo < *lo || chi > *hi {
                            return Err(format!(
                                "spec fn `{}` parameter `{pname}` element bounds [{lo}, {hi}] do not contain `{arr}` bounds [{clo}, {chi}]",
                                def.name
                            ));
                        }
                    }
                    slice_args.push(arr);
                }
            }
        }
        Ok((slice_args, scalar_args))
    }

    pub(super) fn collect_spec_call_reqs(&self, e: &AstExpr, out: &mut Vec<Formula>) -> Result<(), String> {
        let mut bound = Vec::new();
        self.collect_spec_call_reqs_bound(e, &mut bound, out)
    }

    fn collect_spec_call_reqs_bound(&self, e: &AstExpr, bound: &mut Vec<String>, out: &mut Vec<Formula>) -> Result<(), String> {
        match e {
            AstExpr::Logic { is_and: true, a, b } => {
                self.collect_spec_call_reqs_bound(a, bound, out)?;
                let mut robs = Vec::new();
                self.collect_spec_call_reqs_bound(b, bound, &mut robs)?;
                if !robs.is_empty() {
                    let lc = self.lift_formula_bound(a, bound)?;
                    out.push(Formula::Implies(Box::new(lc), Box::new(Formula::and_f(robs))));
                }
            }
            AstExpr::Logic { is_and: false, a, b } => {
                self.collect_spec_call_reqs_bound(a, bound, out)?;
                let mut robs = Vec::new();
                self.collect_spec_call_reqs_bound(b, bound, &mut robs)?;
                if !robs.is_empty() {
                    let lc = self.lift_formula_bound(a, bound)?;
                    out.push(Formula::Implies(Box::new(Formula::not_f(lc)), Box::new(Formula::and_f(robs))));
                }
            }
            AstExpr::Implies(a, b) => {
                self.collect_spec_call_reqs_bound(a, bound, out)?;
                let mut robs = Vec::new();
                self.collect_spec_call_reqs_bound(b, bound, &mut robs)?;
                if !robs.is_empty() {
                    let lc = self.lift_formula_bound(a, bound)?;
                    out.push(Formula::Implies(Box::new(lc), Box::new(Formula::and_f(robs))));
                }
            }
            AstExpr::Bin(_, a, b) | AstExpr::Cmp(_, a, b) | AstExpr::Min(a, b) | AstExpr::Max(a, b) | AstExpr::Index(a, b) => {
                self.collect_spec_call_reqs_bound(a, bound, out)?;
                self.collect_spec_call_reqs_bound(b, bound, out)?;
            }
            AstExpr::Neg(x) | AstExpr::Not(x) | AstExpr::Cast(x, _) | AstExpr::Field(x, _) => {
                self.collect_spec_call_reqs_bound(x, bound, out)?;
            }
            AstExpr::SliceRange(a, b, c) => {
                self.collect_spec_call_reqs_bound(a, bound, out)?;
                self.collect_spec_call_reqs_bound(b, bound, out)?;
                self.collect_spec_call_reqs_bound(c, bound, out)?;
            }
            AstExpr::If { cond, then_b, else_b } => {
                self.collect_spec_call_reqs_bound(cond, bound, out)?;
                let c = self.lift_formula_bound(cond, bound)?;
                if then_b.stmts.is_empty() {
                    if let Some(tt) = &then_b.tail {
                        let mut tobs = Vec::new();
                        self.collect_spec_call_reqs_bound(tt, bound, &mut tobs)?;
                        if !tobs.is_empty() {
                            out.push(Formula::Implies(Box::new(c.clone()), Box::new(Formula::and_f(tobs))));
                        }
                    }
                }
                if let Some(eb) = else_b {
                    if eb.stmts.is_empty() {
                        if let Some(et) = &eb.tail {
                            let mut eobs = Vec::new();
                            self.collect_spec_call_reqs_bound(et, bound, &mut eobs)?;
                            if !eobs.is_empty() {
                                out.push(Formula::Implies(Box::new(Formula::not_f(c)), Box::new(Formula::and_f(eobs))));
                            }
                        }
                    }
                }
            }
            AstExpr::Match { scrutinee, arms } => {
                self.collect_spec_call_reqs_bound(scrutinee, bound, out)?;
                let enum_val = if let Some(s) = self.infer_enum_schema(scrutinee, None) { self.resolve_enum_expr(scrutinee, Some(&s))? } else { None };
                let scalar_term = if enum_val.is_none() { Some(self.lift_term_bound(scrutinee, bound)?) } else { None };
                let mut prev_no_match: Vec<Formula> = Vec::new();
                for arm in arms {
                    let (pat_cond, binds) = self.match_pat_cond_and_ast_binds(&arm.pat, scrutinee, enum_val.as_ref(), scalar_term.as_ref())?;
                    let pat_hit = if prev_no_match.is_empty() {
                        pat_cond.clone()
                    } else {
                        let mut v = prev_no_match.clone();
                        v.push(pat_cond.clone());
                        Formula::and_f(v)
                    };
                    let arm_hit = if let Some(g) = &arm.guard {
                        let g_sub = subst_ast_expr_cp(g, &binds);
                        let mut gobs = Vec::new();
                        self.collect_spec_call_reqs_bound(&g_sub, bound, &mut gobs)?;
                        if !gobs.is_empty() { out.push(Formula::Implies(Box::new(pat_hit.clone()), Box::new(Formula::and_f(gobs)))); }
                        let gf = self.lift_formula_bound(&g_sub, bound)?;
                        prev_no_match.push(Formula::not_f(Formula::and_f(vec![pat_cond, gf.clone()])));
                        Formula::and_f(vec![pat_hit, gf])
                    } else {
                        prev_no_match.push(Formula::not_f(pat_cond));
                        pat_hit
                    };
                    let b_sub = subst_ast_expr_cp(&arm.body, &binds);
                    let mut bobs = Vec::new();
                    self.collect_spec_call_reqs_bound(&b_sub, bound, &mut bobs)?;
                    if !bobs.is_empty() { out.push(Formula::Implies(Box::new(arm_hit), Box::new(Formula::and_f(bobs)))); }
                }
            }
            AstExpr::ArrayRepeat(v, _) => self.collect_spec_call_reqs_bound(v, bound, out)?,
            AstExpr::EnumLit { payloads, .. } | AstExpr::ArrayLit(payloads) => { for p in payloads { self.collect_spec_call_reqs_bound(p, bound, out)?; } }
            AstExpr::Block(b) if b.stmts.is_empty() => {
                if let Some(t) = &b.tail { self.collect_spec_call_reqs_bound(t, bound, out)?; }
            }
            AstExpr::Forall { var, lo, hi, inc, body } | AstExpr::Exists { var, lo, hi, inc, body } => {
                self.collect_spec_call_reqs_bound(lo, bound, out)?;
                self.collect_spec_call_reqs_bound(hi, bound, out)?;
                let mut bobs = Vec::new();
                bound.push(var.clone());
                let res = self.collect_spec_call_reqs_bound(body, bound, &mut bobs);
                bound.pop();
                res?;
                if !bobs.is_empty() {
                    let lt = self.lift_term_bound(lo, bound)?;
                    let hr = self.lift_term_bound(hi, bound)?;
                    let ht = if *inc { Term::Bin(BinOp::Add, Box::new(hr), Box::new(Term::Int(BigInt::one()))) } else { hr };
                    out.push(Formula::Forall { var: var.clone(), lo: lt, hi: ht, body: Box::new(Formula::and_f(bobs)) });
                }
            }
            AstExpr::MethodCall { recv, args, .. } => {
                self.collect_spec_call_reqs_bound(recv, bound, out)?;
                for a in args { self.collect_spec_call_reqs_bound(&a.expr, bound, out)?; }
            }
            AstExpr::Call { callee, args, .. } => {
                for a in args { self.collect_spec_call_reqs_bound(&a.expr, bound, out)?; }
                if let Some(SpecInfo { kind: SpecKind::General(def), .. }) = self.specs.get(callee) {
                    if args.len() != def.params.len() { return Err(format!("spec `{callee}` arity mismatch")); }
                    let (slice_args, scalar_args) = self.lift_spec_call_args_bound(def, args, bound)?;
                    let (mut si, mut ai) = (0usize, 0usize);
                    for ((_, pk), arg) in def.params.iter().zip(args.iter()) {
                        match pk {
                            SpecParamKind::Scalar { lo, hi, .. } => {
                                let at = &scalar_args[si];
                                si += 1;
                                let fits = self.infer_int_ty_bound(&arg.expr, None, bound).is_some_and(|src| {
                                    let (slo, shi) = src.bounds();
                                    slo >= *lo && shi <= *hi
                                });
                                if !fits {
                                    out.push(Formula::Cmp(CmpOp::Ge, at.clone(), Term::Int(lo.clone())));
                                    out.push(Formula::Cmp(CmpOp::Le, at.clone(), Term::Int(hi.clone())));
                                }
                            }
                            SpecParamKind::Slice { .. } => { ai += 1; }
                            SpecParamKind::Array { len, .. } => {
                                let arr = &slice_args[ai];
                                ai += 1;
                                out.push(Formula::Cmp(CmpOp::Eq, self.arr_len_term(arr), Term::Int(BigInt::from_i128(*len as i128))));
                            }
                        }
                    }
                    for req in &def.requires {
                        out.push(subst_spec_formula(req, &def.params, &slice_args, &scalar_args));
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }
}

pub(super) fn arm_join(a: IntTy, b: IntTy) -> IntTy {
    if a.contains(b) { a } else if b.contains(a) { b } else { IntTy::I64 }
}

pub(super) fn union(a: (BigInt, BigInt), b: (BigInt, BigInt)) -> (BigInt, BigInt) {
    (if b.0 < a.0 { b.0 } else { a.0 }, if b.1 > a.1 { b.1 } else { a.1 })
}

/// The exact value of an expression that has only integer literals and integer operators, if it
/// and every intermediate value fit in `i64` or `u64`. `Err(())` if it has no such value.
fn literal_value(e: &AstExpr) -> Option<Result<BigInt, ()>> {
    let in_range = |v: BigInt| {
        if v >= IntTy::I64.bounds().0 && v <= BigInt::u64_max() { Ok(v) } else { Err(()) }
    };
    match e {
        AstExpr::Int(v) => (*v <= BigInt::u64_max()).then(|| Ok(v.clone())),
        AstExpr::Neg(x) => Some(literal_value(x)?.and_then(|v| in_range(v.neg_val()))),
        AstExpr::Bin(op, a, b) => {
            let (a, b) = (literal_value(a)?, literal_value(b)?);
            Some(match (a, b) {
                (Ok(a), Ok(b)) => super::consts::exact_int_op(*op, &a, &b).ok_or(()).and_then(in_range),
                _ => Err(()),
            })
        }
        _ => None,
    }
}

/// The range of an expression whose every result is an untyped literal; `None` if it is typed.
pub(super) fn literal_range(e: &AstExpr) -> Option<(BigInt, BigInt)> {
    match e {
        AstExpr::Block(b) => literal_range(b.tail.as_deref()?),
        AstExpr::If { then_b, else_b, .. } => {
            Some(union(literal_range(then_b.tail.as_deref()?)?, literal_range(else_b.as_ref()?.tail.as_deref()?)?))
        }
        AstExpr::Match { arms, .. } => {
            let mut out: Option<(BigInt, BigInt)> = None;
            for a in arms {
                let r = literal_range(&a.body)?;
                out = Some(match out { Some(p) => union(p, r), None => r });
            }
            out
        }
        _ => Some(match literal_value(e)? {
            Ok(v) => (v.clone(), v),
            Err(()) if matches!(e, AstExpr::Neg(_)) => IntTy::I64.bounds(),
            Err(()) => IntTy::U64.bounds(),
        }),
    }
}

/// The type of an operation on literals only.
pub(super) fn literal_ty(es: &[&AstExpr]) -> IntTy {
    let ranges: Option<Vec<_>> = es.iter().map(|e| literal_range(e)).collect();
    match ranges {
        Some(rs) if rs.iter().any(|r| r.0.is_neg()) => IntTy::I64,
        Some(_) => IntTy::U64,
        None if es.iter().any(|e| matches!(e, AstExpr::Neg(_))) => IntTy::I128,
        None => IntTy::U128,
    }
}

/// The expressions that can give the value of an `if` or `match`. An arm that leaves the function
/// or the loop has no value.
pub(super) fn value_arms(e: &AstExpr) -> Vec<&AstExpr> {
    match e {
        AstExpr::If { then_b, else_b, .. } | AstExpr::IfLet { then_b, else_b, .. } => {
            then_b.tail.as_deref().into_iter().chain(else_b.as_ref().and_then(|b| b.tail.as_deref())).collect()
        }
        AstExpr::Match { arms, .. } => {
            arms.iter().map(|a| &a.body).filter(|b| !matches!(b, AstExpr::Block(b) if b.tail.is_none())).collect()
        }
        _ => Vec::new(),
    }
}
