use super::simd::{SIMD_U8_LANES_SYM, SimdVecSym};
use super::spec::{subst_spec_formula, subst_spec_term};
use super::types::{
    EnumSchema, PayTy, IntType, ResolvedFieldKind, SpecBody, SpecDef, SpecKind, SpecParamKind, U64_MAX,
    VcgContext, encode_specfn_symbol, enum_payload_var, enum_tag_var, extract_field_path,
    format_type_expr, is_power_of_two_u64, old_enum_tag_var,
    old_struct_path_var, old_var_name, resolve_enum_schema, resolve_field_path_type,
    struct_path_var,
};
use crate::bigint::BigInt;
use crate::logic::{Formula, Term};
use flint_syntax::*;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone)]
pub(super) enum EnumExprVal {
    Var { name: String, is_old: bool, schema: EnumSchema },
    /// `payloads` has an expression for each slot, and `args` has the expressions of the program.
    Ctor { schema: EnumSchema, vi: usize, payloads: Vec<Expr>, args: Vec<Expr> },
}

impl EnumExprVal {
    pub(super) fn schema(&self) -> &EnumSchema {
        match self {
            EnumExprVal::Var { schema, .. } | EnumExprVal::Ctor { schema, .. } => schema,
        }
    }

    pub(super) fn tag_term(&self) -> Term {
        match self {
            EnumExprVal::Var { name, is_old: false, .. } => Term::var(enum_tag_var(name)),
            EnumExprVal::Var { name, is_old: true, .. } => Term::var(old_enum_tag_var(name)),
            EnumExprVal::Ctor { vi, .. } => Term::int(*vi as i128),
        }
    }

    pub(super) fn payload_ast_expr(&self, vi: usize, pi: usize, span: flint_core::Span) -> Option<Expr> {
        match self {
            EnumExprVal::Var { name, is_old: false, .. } => {
                Some(Expr { kind: ExprKind::Var(enum_payload_var(name, vi, pi)), span })
            }
            EnumExprVal::Var { name, is_old: true, .. } => {
                Some(Expr { kind: ExprKind::Var(format!("__old_{}", enum_payload_var(name, vi, pi))), span })
            }
            EnumExprVal::Ctor { vi: cvi, args, .. } if *cvi == vi => args.get(pi).cloned(),
            _ => None,
        }
    }
}

/// The expression for one field of the struct `e`.
pub(super) fn struct_leaf_expr(e: &Expr, path: &[String]) -> Result<Expr, String> {
    let Some((first, rest)) = path.split_first() else {
        return Ok(e.clone());
    };
    match &e.kind {
        ExprKind::StructLit { fields, .. } => match fields.iter().find(|(n, _)| n == first) {
            Some((_, fe)) => struct_leaf_expr(fe, rest),
            None => Err(format!("the struct value has no field `{first}`")),
        },
        ExprKind::Var(_) | ExprKind::Field { .. } => {
            let kind = ExprKind::Field { base: Box::new(e.clone()), field: first.clone() };
            struct_leaf_expr(&Expr { kind, span: e.span }, rest)
        }
        _ => Err("put the struct in a `let` before you put it in an enum in verified code".to_string()),
    }
}

pub(super) fn collect_pat_bind_names(pat: &MatchPat, out: &mut BTreeSet<String>) {
    match pat {
        MatchPat::Bind(n, _) => {
            if n != "_" {
                out.insert(n.clone());
            }
        }
        MatchPat::Variant { binds, .. } | MatchPat::Tuple(binds, _) => {
            for b in binds {
                collect_pat_bind_names(b, out);
            }
        }
        MatchPat::Int(_, _) | MatchPat::Bool(_, _) | MatchPat::Wildcard(_) => {}
    }
}

/// Capture-avoiding AST variable substitution (used for contract `match` pattern bindings
/// so `infer_expr_int_ty` / `lift_formula` / `collect_contract_shift_safety` see exact payload types).
pub(super) fn subst_ast_expr(expr: &Expr, binds: &BTreeMap<String, Expr>) -> Expr {
    if binds.is_empty() {
        return expr.clone();
    }
    let kind = match &expr.kind {
        ExprKind::Var(n) => {
            if let Some(rep) = binds.get(n) {
                return rep.clone();
            }
            ExprKind::Var(n.clone())
        }
        ExprKind::Binary { op, lhs, rhs } => ExprKind::Binary {
            op: *op,
            lhs: Box::new(subst_ast_expr(lhs, binds)),
            rhs: Box::new(subst_ast_expr(rhs, binds)),
        },
        ExprKind::Not(x) => ExprKind::Not(Box::new(subst_ast_expr(x, binds))),
        ExprKind::Neg(x) => ExprKind::Neg(Box::new(subst_ast_expr(x, binds))),
        ExprKind::Cast { expr: x, ty } => ExprKind::Cast {
            expr: Box::new(subst_ast_expr(x, binds)),
            ty: ty.clone(),
        },
        ExprKind::Field { base, field } => ExprKind::Field {
            base: Box::new(subst_ast_expr(base, binds)),
            field: field.clone(),
        },
        ExprKind::Index { base, index } => ExprKind::Index {
            base: Box::new(subst_ast_expr(base, binds)),
            index: Box::new(subst_ast_expr(index, binds)),
        },
        ExprKind::SliceRange { base, lo, hi } => ExprKind::SliceRange {
            base: Box::new(subst_ast_expr(base, binds)),
            lo: Box::new(subst_ast_expr(lo, binds)),
            hi: Box::new(subst_ast_expr(hi, binds)),
        },
        ExprKind::Call { callee, type_args, args } => {
            if callee == "old" && args.len() == 1 {
                ExprKind::Call {
                    callee: callee.clone(),
                    type_args: type_args.clone(),
                    args: args.clone(),
                }
            } else {
                ExprKind::Call {
                    callee: callee.clone(),
                    type_args: type_args.clone(),
                    args: args
                        .iter()
                        .map(|a| CallArg {
                            mode: a.mode,
                            expr: subst_ast_expr(&a.expr, binds),
                            span: a.span,
                        })
                        .collect(),
                }
            }
        }
        ExprKind::MethodCall { receiver, method, type_args, args } => ExprKind::MethodCall {
            receiver: Box::new(subst_ast_expr(receiver, binds)),
            method: method.clone(),
            type_args: type_args.clone(),
            args: args
                .iter()
                .map(|a| CallArg {
                    mode: a.mode,
                    expr: subst_ast_expr(&a.expr, binds),
                    span: a.span,
                })
                .collect(),
        },
        ExprKind::ArrayLit(es) => ExprKind::ArrayLit(es.iter().map(|x| subst_ast_expr(x, binds)).collect()),
        ExprKind::ArrayRepeat { val, len } => {
            ExprKind::ArrayRepeat { val: Box::new(subst_ast_expr(val, binds)), len: *len }
        }
        ExprKind::EnumLit { enum_name, type_args, variant, payloads } => ExprKind::EnumLit {
            enum_name: enum_name.clone(),
            type_args: type_args.clone(),
            variant: variant.clone(),
            payloads: payloads.iter().map(|p| subst_ast_expr(p, binds)).collect(),
        },
        ExprKind::Forall { var, lo, hi, inclusive, body } => {
            let mut inner = binds.clone();
            inner.remove(var);
            ExprKind::Forall {
                var: var.clone(),
                lo: Box::new(subst_ast_expr(lo, binds)),
                hi: Box::new(subst_ast_expr(hi, binds)),
                inclusive: *inclusive,
                body: Box::new(subst_ast_expr(body, &inner)),
            }
        }
        ExprKind::Exists { var, lo, hi, inclusive, body } => {
            let mut inner = binds.clone();
            inner.remove(var);
            ExprKind::Exists {
                var: var.clone(),
                lo: Box::new(subst_ast_expr(lo, binds)),
                hi: Box::new(subst_ast_expr(hi, binds)),
                inclusive: *inclusive,
                body: Box::new(subst_ast_expr(body, &inner)),
            }
        }
        ExprKind::If { cond, then_blk, else_blk } => ExprKind::If {
            cond: Box::new(subst_ast_expr(cond, binds)),
            then_blk: Block {
                stmts: then_blk.stmts.clone(),
                tail: then_blk.tail.as_ref().map(|t| Box::new(subst_ast_expr(t, binds))),
                span: then_blk.span,
            },
            else_blk: else_blk.as_ref().map(|eb| Block {
                stmts: eb.stmts.clone(),
                tail: eb.tail.as_ref().map(|t| Box::new(subst_ast_expr(t, binds))),
                span: eb.span,
            }),
        },
        ExprKind::Block(b) if b.stmts.is_empty() => ExprKind::Block(Block {
            stmts: Vec::new(),
            tail: b.tail.as_ref().map(|t| Box::new(subst_ast_expr(t, binds))),
            span: b.span,
        }),
        ExprKind::Match { scrutinee, arms } => {
            let s2 = subst_ast_expr(scrutinee, binds);
            let mut arms2 = Vec::with_capacity(arms.len());
            for arm in arms {
                let mut inner = binds.clone();
                let mut shadowed = BTreeSet::new();
                collect_pat_bind_names(&arm.pat, &mut shadowed);
                for sh in shadowed {
                    inner.remove(&sh);
                }
                arms2.push(MatchArm {
                    pat: arm.pat.clone(),
                    guard: arm.guard.as_ref().map(|g| subst_ast_expr(g, &inner)),
                    body: subst_ast_expr(&arm.body, &inner),
                    span: arm.span,
                });
            }
            ExprKind::Match { scrutinee: Box::new(s2), arms: arms2 }
        }
        other => other.clone(),
    };
    Expr { kind, span: expr.span }
}

pub(super) fn is_canonical_range_prod_spec(spec: &FnDecl) -> bool {
    if spec.params.len() != 3 {
        return false;
    }
    let arr_name = &spec.params[0].name;
    let lo_name = &spec.params[1].name;
    let hi_name = &spec.params[2].name;
    if spec.body.stmts.len() != 2 {
        return false;
    }
    let Stmt::Let { name: acc, init, .. } = &spec.body.stmts[0] else {
        return false;
    };
    if !matches!(&init.kind, ExprKind::Int(1)) {
        return false;
    }
    let Stmt::ForRange { var, lo, hi, body, .. } = &spec.body.stmts[1] else {
        return false;
    };
    if !matches!(&lo.kind, ExprKind::Var(n) if n == lo_name)
        || !matches!(&hi.kind, ExprKind::Var(n) if n == hi_name)
    {
        return false;
    }
    if body.stmts.len() != 1 {
        return false;
    }
    let assign_stmt = match &body.stmts[0] {
        Stmt::If { cond, then_blk, else_blk: None, .. } if then_blk.stmts.len() == 1 => {
            // Accept ONLY the exact bounds guard `var < arr_name.len` (or `arr_name.len > var`),
            // never an arbitrary filter predicate!
            let is_len = |e: &Expr| {
                matches!(
                    &e.kind,
                    ExprKind::Field { base, field }
                        if field == "len" && matches!(&base.kind, ExprKind::Var(a) if a == arr_name)
                )
            };
            let is_var = |e: &Expr| matches!(&e.kind, ExprKind::Var(v) if v == var);
            let guard_ok = matches!(
                &cond.kind,
                ExprKind::Binary { op: BinOp::Lt, lhs, rhs } if is_var(lhs) && is_len(rhs)
            ) || matches!(
                &cond.kind,
                ExprKind::Binary { op: BinOp::Gt, lhs, rhs } if is_len(lhs) && is_var(rhs)
            );
            if !guard_ok {
                return false;
            }
            &then_blk.stmts[0]
        }
        other => other,
    };
    let Stmt::Assign { target: LValue::Var(t, _), value, .. } = assign_stmt else {
        return false;
    };
    if t != acc.as_str() {
        return false;
    }
    let ExprKind::Binary { op: BinOp::Mul, lhs, rhs } = &value.kind else {
        return false;
    };
    let lhs_ok = matches!(&lhs.kind, ExprKind::Var(n) if n == acc);
    let rhs_ok = matches!(
        &rhs.kind,
        ExprKind::Index { base, index }
            if matches!(&base.kind, ExprKind::Var(a) if a == arr_name)
            && matches!(&index.kind, ExprKind::Var(v) if v == var)
    );
    if !lhs_ok || !rhs_ok {
        return false;
    }
    matches!(&spec.body.tail, Some(t) if matches!(&t.kind, ExprKind::Var(n) if n == acc))
}

pub(super) fn is_canonical_byte_count_spec(spec: &FnDecl) -> bool {
    if spec.params.len() != 2 {
        return false;
    }
    let slice_param = &spec.params[0].name;
    let needle_param = &spec.params[1].name;
    let mut acc_var: Option<String> = None;
    let mut verified_for = false;

    for stmt in &spec.body.stmts {
        match stmt {
            Stmt::Let { name, init, .. } if matches!(&init.kind, ExprKind::Int(0)) => {
                acc_var = Some(name.clone());
            }
            Stmt::ForRange { var, lo, hi, body, .. } => {
                let lo_ok = matches!(&lo.kind, ExprKind::Int(0));
                let hi_ok = matches!(
                    &hi.kind,
                    ExprKind::Field { base, field }
                        if field == "len" && matches!(&base.kind, ExprKind::Var(s) if s == slice_param)
                );
                if lo_ok && hi_ok {
                    if let Some(acc) = &acc_var {
                        if body.stmts.len() == 1 {
                            if let Stmt::If { cond, then_blk, else_blk: None, .. } = &body.stmts[0] {
                                let cond_ok = matches!(
                                    &cond.kind,
                                    ExprKind::Binary { op: BinOp::Eq, lhs, rhs }
                                        if matches!(&lhs.kind, ExprKind::Index { base, index }
                                            if matches!(&base.kind, ExprKind::Var(s) if s == slice_param)
                                            && matches!(&index.kind, ExprKind::Var(iv) if iv == var))
                                        && matches!(&rhs.kind, ExprKind::Var(nv) if nv == needle_param)
                                );
                                let body_ok = then_blk.stmts.len() == 1
                                    && matches!(
                                        &then_blk.stmts[0],
                                        Stmt::Assign { target: LValue::Var(t, _), value, .. }
                                            if t == acc && matches!(
                                                &value.kind,
                                                ExprKind::Binary { op: BinOp::Add, lhs, rhs }
                                                    if matches!(&lhs.kind, ExprKind::Var(a) if a == acc)
                                                    && matches!(&rhs.kind, ExprKind::Int(1))
                                            )
                                    );
                                if cond_ok && body_ok {
                                    verified_for = true;
                                }
                            }
                        }
                    }
                }
            }
            _ => return false,
        }
    }

    let tail_ok = acc_var
        .as_deref()
        .is_some_and(|acc| matches!(&spec.body.tail, Some(t) if matches!(&t.kind, ExprKind::Var(v) if v == acc)));
    verified_for && tail_ok
}

impl<'a> VcgContext<'a> {
    fn pay_ty(&self, ty: &TypeExpr) -> Option<PayTy> {
        PayTy::from_type_expr(ty, &self.enums, &self.structs)
    }

    fn infer_pay_ty(&self, e: &Expr) -> Option<PayTy> {
        let st = match &e.kind {
            ExprKind::StructLit { name, .. } => Some(name),
            ExprKind::Var(n) => self.var_struct_tys.get(n),
            _ => None,
        };
        if let Some(st) = st {
            return self.pay_ty(&TypeExpr::Named(st.clone()));
        }
        if let Some(s) = self.infer_enum_expr_schema(e, None) {
            return Some(PayTy::Enum(Box::new(s)));
        }
        self.infer_expr_int_ty(e, None).map(PayTy::Int)
    }

    fn enum_ctor(&self, schema: EnumSchema, vi: usize, args: Vec<Expr>) -> Result<EnumExprVal, String> {
        let mut payloads = Vec::with_capacity(schema.variants[vi].1.len());
        for (e, p) in args.iter().zip(&schema.pays[vi]) {
            self.slot_exprs(e, p, &mut payloads)?;
        }
        Ok(EnumExprVal::Ctor { schema, vi, payloads, args })
    }

    /// The expression for each slot of the value `e`.
    fn slot_exprs(&self, e: &Expr, pty: &PayTy, out: &mut Vec<Expr>) -> Result<(), String> {
        let num = |n: usize| Expr { kind: ExprKind::Int(n as u128), span: e.span };
        match pty {
            PayTy::Int(_) => out.push(e.clone()),
            PayTy::Struct(st, leaves) => {
                let ok = match &e.kind {
                    ExprKind::StructLit { name, .. } => name == st,
                    _ => self.resolve_struct_expr(e).is_some_and(|(_, found)| &found == st),
                };
                if !ok {
                    return Err(format!("expected a variable or a literal of the struct `{st}` in the enum"));
                }
                for (path, _) in leaves {
                    out.push(struct_leaf_expr(e, path)?);
                }
            }
            PayTy::Enum(s) => {
                let Some(ev) = self.resolve_enum_expr(e, Some(s))? else {
                    return Err(format!("expected a variable or a variant of the enum `{}`", s.name));
                };
                match ev {
                    EnumExprVal::Var { name, is_old, .. } => {
                        let name = if is_old { format!("__old_{name}") } else { name };
                        let var = |n: String| Expr { kind: ExprKind::Var(n), span: e.span };
                        out.push(var(enum_tag_var(&name)));
                        for (nvi, (_, ptys)) in s.variants.iter().enumerate() {
                            out.extend((0..ptys.len()).map(|si| var(s.slot_var(&name, nvi, si))));
                        }
                    }
                    EnumExprVal::Ctor { vi, payloads, .. } => {
                        out.push(num(vi));
                        for (nvi, (_, ptys)) in s.variants.iter().enumerate() {
                            if nvi == vi {
                                out.extend(payloads.iter().cloned());
                            } else {
                                out.extend((0..ptys.len()).map(|_| num(0)));
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn infer_enum_expr_schema(
        &self,
        expr: &Expr,
        expected: Option<&EnumSchema>,
    ) -> Option<EnumSchema> {
        match &expr.kind {
            ExprKind::Var(n) => {
                if let Some(s) = self.enum_var_schema(n) {
                    return Some(s.clone());
                }
                if n == "None" {
                    return expected.filter(|s| s.base_name == "Option").cloned();
                }
                None
            }
            ExprKind::EnumLit { enum_name, type_args, .. } => {
                if enum_name == "Option" {
                    if let Some(ta) = type_args.first().and_then(|t| self.pay_ty(t)) {
                        return Some(EnumSchema::option(ta));
                    }
                    return expected.filter(|s| s.base_name == "Option").cloned();
                }
                if enum_name == "Result" {
                    if type_args.len() == 2 {
                        if let (Some(t), Some(e)) = (
                            self.pay_ty(&type_args[0]),
                            self.pay_ty(&type_args[1]),
                        ) {
                            return Some(EnumSchema::result(t, e));
                        }
                    }
                    return expected.filter(|s| s.base_name == "Result").cloned();
                }
                resolve_enum_schema(&TypeExpr::Named(enum_name.clone()), &self.enums, &self.structs)
            }
            ExprKind::Call { callee, type_args, args } => {
                if callee == "old" && args.len() == 1 {
                    if let ExprKind::Var(v) = &args[0].expr.kind {
                        return self.enum_var_schema(v).cloned();
                    }
                }
                if matches!(callee.as_str(), "Some" | "Option::Some") && args.len() == 1 {
                    if let Some(s) = expected.filter(|s| s.base_name == "Option") {
                        return Some(s.clone());
                    }
                    if let Some(ta) = type_args.first().and_then(|t| self.pay_ty(t)) {
                        return Some(EnumSchema::option(ta));
                    }
                    return self.infer_pay_ty(&args[0].expr).map(EnumSchema::option);
                }
                if matches!(callee.as_str(), "Ok" | "Result::Ok" | "Err" | "Result::Err") && args.len() == 1 {
                    if let Some(s) = expected.filter(|s| s.base_name == "Result") {
                        return Some(s.clone());
                    }
                    if type_args.len() == 2 {
                        if let (Some(t), Some(e)) = (
                            self.pay_ty(&type_args[0]),
                            self.pay_ty(&type_args[1]),
                        ) {
                            return Some(EnumSchema::result(t, e));
                        }
                    }
                    return None;
                }
                if let Some((ename, _)) = callee.split_once("::") {
                    if let Some(s) = resolve_enum_schema(&TypeExpr::Named(ename.to_string()), &self.enums, &self.structs) {
                        return Some(s);
                    }
                }
                self.fn_contracts
                    .get(callee)
                    .and_then(|cf| resolve_enum_schema(&cf.ret_ty, &self.enums, &self.structs))
            }
            ExprKind::MethodCall { receiver, method, .. } => {
                if let ExprKind::Var(rv) = &receiver.kind {
                    if let Some(st) = self.var_struct_tys.get(rv) {
                        return self
                            .methods
                            .get(&(st.clone(), method.clone()))
                            .and_then(|mf| resolve_enum_schema(&mf.ret_ty, &self.enums, &self.structs));
                    }
                }
                None
            }
            ExprKind::If { then_blk, else_blk, .. } | ExprKind::IfLet { then_blk, else_blk, .. } => {
                then_blk
                    .tail
                    .as_deref()
                    .and_then(|t| self.infer_enum_expr_schema(t, expected))
                    .or_else(|| {
                        else_blk
                            .as_ref()
                            .and_then(|eb| eb.tail.as_deref())
                            .and_then(|t| self.infer_enum_expr_schema(t, expected))
                    })
                    .or_else(|| expected.cloned())
            }
            ExprKind::Match { arms, .. } => arms
                .iter()
                .find_map(|a| self.infer_enum_expr_schema(&a.body, expected))
                .or_else(|| expected.cloned()),
            ExprKind::Block(inner) => inner
                .tail
                .as_deref()
                .and_then(|t| self.infer_enum_expr_schema(t, expected))
                .or_else(|| expected.cloned()),
            _ => None,
        }
    }

    pub(super) fn resolve_enum_expr(
        &self,
        expr: &Expr,
        expected: Option<&EnumSchema>,
    ) -> Result<Option<EnumExprVal>, String> {
        match &expr.kind {
            ExprKind::Var(n) => {
                if let Some(s) = self.enum_var_schema(n) {
                    if let Some(exp) = expected {
                        if exp != s {
                            return Err(format!(
                                "enum type mismatch: expected `{}`, found `{}`",
                                exp.name, s.name
                            ));
                        }
                    }
                    return Ok(Some(EnumExprVal::Var {
                        name: n.clone(),
                        is_old: false,
                        schema: s.clone(),
                    }));
                }
                if n == "None" && !self.var_int_tys.contains_key("None") {
                    if let Some(exp) = expected {
                        if exp.base_name != "Option" {
                            return Err(format!(
                                "`None` does not match expected enum `{}`",
                                exp.name
                            ));
                        }
                        return Ok(Some(EnumExprVal::Ctor {
                            schema: exp.clone(),
                            vi: 0,
                            payloads: Vec::new(),
                            args: Vec::new(),
                        }));
                    }
                    return Ok(None);
                }
                Ok(None)
            }
            ExprKind::EnumLit { enum_name, type_args, variant, payloads } => {
                let schema = if enum_name == "Option" {
                    if let Some(exp) = expected {
                        if exp.base_name != "Option" {
                            return Err(format!(
                                "`Option::{variant}` does not match expected enum `{}`",
                                exp.name
                            ));
                        }
                        exp.clone()
                    } else if let Some(ta) = type_args.first().and_then(|t| self.pay_ty(t)) {
                        EnumSchema::option(ta)
                    } else {
                        return Err("cannot infer `Option<T>` payload type for `Option::None`".to_string());
                    }
                } else {
                    let Some(s) = resolve_enum_schema(&TypeExpr::Named(enum_name.clone()), &self.enums, &self.structs) else {
                        return Err(format!("unsupported enum `{enum_name}` in verified code"));
                    };
                    if let Some(exp) = expected {
                        if exp != &s {
                            return Err(format!(
                                "enum type mismatch: expected `{}`, found `{}`",
                                exp.name, s.name
                            ));
                        }
                    }
                    s
                };
                let Some((vi, ptys)) = schema.variant_info(variant) else {
                    return Err(format!("enum `{}` has no variant `{variant}`", schema.name));
                };
                if payloads.len() != ptys.len() {
                    return Err(format!(
                        "`{}::{variant}` expects {} payload(s), got {}",
                        schema.name,
                        ptys.len(),
                        payloads.len()
                    ));
                }
                Ok(Some(self.enum_ctor(schema, vi, payloads.clone())?))
            }
            ExprKind::Call { callee, type_args, args } => {
                if callee == "old" && args.len() == 1 {
                    if let ExprKind::Var(v) = &args[0].expr.kind {
                        if let Some(s) = self.enum_var_schema(v) {
                            if let Some(exp) = expected {
                                if exp != s {
                                    return Err(format!(
                                        "enum type mismatch: expected `{}`, found `{}`",
                                        exp.name, s.name
                                    ));
                                }
                            }
                            return Ok(Some(EnumExprVal::Var {
                                name: v.clone(),
                                is_old: true,
                                schema: s.clone(),
                            }));
                        }
                    }
                    return Ok(None);
                }
                let ctor_spec: Option<(EnumSchema, &str)> = match callee.as_str() {
                    "Some" | "Option::Some" => {
                        let s = if let Some(exp) = expected {
                            if exp.base_name != "Option" {
                                return Err(format!("`{callee}` does not match expected enum `{}`", exp.name));
                            }
                            exp.clone()
                        } else if let Some(ta) = type_args.first().and_then(|t| self.pay_ty(t)) {
                            EnumSchema::option(ta)
                        } else if let Some(a0) = args.first() {
                            let it = self.infer_pay_ty(&a0.expr).ok_or_else(|| {
                                "cannot infer payload type for `Some(...)`; add an explicit type annotation".to_string()
                            })?;
                            EnumSchema::option(it)
                        } else {
                            return Err("`Some` expects 1 argument".to_string());
                        };
                        Some((s, "Some"))
                    }
                    "Ok" | "Result::Ok" => {
                        let s = if let Some(exp) = expected {
                            if exp.base_name != "Result" {
                                return Err(format!("`{callee}` does not match expected enum `{}`", exp.name));
                            }
                            exp.clone()
                        } else if type_args.len() == 2 {
                            let t = self.pay_ty(&type_args[0])
                                .ok_or_else(|| "unsupported `Result` Ok type".to_string())?;
                            let e = self.pay_ty(&type_args[1])
                                .ok_or_else(|| "unsupported `Result` Err type".to_string())?;
                            EnumSchema::result(t, e)
                        } else {
                            return Err("cannot infer `Result<T, E>` type for `Ok(...)`".to_string());
                        };
                        Some((s, "Ok"))
                    }
                    "Err" | "Result::Err" => {
                        let s = if let Some(exp) = expected {
                            if exp.base_name != "Result" {
                                return Err(format!("`{callee}` does not match expected enum `{}`", exp.name));
                            }
                            exp.clone()
                        } else if type_args.len() == 2 {
                            let t = self.pay_ty(&type_args[0])
                                .ok_or_else(|| "unsupported `Result` Ok type".to_string())?;
                            let e = self.pay_ty(&type_args[1])
                                .ok_or_else(|| "unsupported `Result` Err type".to_string())?;
                            EnumSchema::result(t, e)
                        } else {
                            return Err("cannot infer `Result<T, E>` type for `Err(...)`".to_string());
                        };
                        Some((s, "Err"))
                    }
                    other => {
                        if let Some((ename, vname)) = other.split_once("::") {
                            if let Some(s) = resolve_enum_schema(&TypeExpr::Named(ename.to_string()), &self.enums, &self.structs) {
                                if let Some(exp) = expected {
                                    if exp != &s {
                                        return Err(format!(
                                            "enum type mismatch: expected `{}`, found `{}`",
                                            exp.name, s.name
                                        ));
                                    }
                                }
                                Some((s, vname))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                };
                if let Some((schema, vname)) = ctor_spec {
                    let Some((vi, ptys)) = schema.variant_info(vname) else {
                        return Err(format!("enum `{}` has no variant `{vname}`", schema.name));
                    };
                    if args.len() != ptys.len() {
                        return Err(format!(
                            "`{}::{vname}` expects {} payload(s), got {}",
                            schema.name,
                            ptys.len(),
                            args.len()
                        ));
                    }
                    let mut payloads = Vec::with_capacity(args.len());
                    for a in args {
                        if a.mode != ArgMode::Borrow {
                            return Err(format!("enum constructor `{callee}` cannot take `inout`/`move` args"));
                        }
                        payloads.push(a.expr.clone());
                    }
                    return Ok(Some(self.enum_ctor(schema, vi, payloads)?));
                }
                Ok(None)
            }
            _ => Ok(None),
        }
    }

    pub(super) fn lift_enum_eq_bound(&self, lhs: &Expr, rhs: &Expr, bound: &[String]) -> Result<Option<Formula>, String> {
        let hint = self
            .infer_enum_expr_schema(lhs, None)
            .or_else(|| self.infer_enum_expr_schema(rhs, None));
        let Some(schema) = hint else {
            return Ok(None);
        };
        let lv = self.resolve_enum_expr(lhs, Some(&schema))?;
        let rv = self.resolve_enum_expr(rhs, Some(&schema))?;
        let (Some(lv), Some(rv)) = (lv, rv) else {
            return Err(format!(
                "cannot compare enum `{}` with non-enum expression",
                schema.name
            ));
        };
        let eq = match (&lv, &rv) {
            (EnumExprVal::Ctor { vi: vl, payloads: pl, .. }, EnumExprVal::Ctor { vi: vr, payloads: pr, .. }) => {
                if vl != vr {
                    Formula::False
                } else {
                    let (mut a, mut b) = (Vec::with_capacity(pl.len()), Vec::with_capacity(pl.len()));
                    for (x, y) in pl.iter().zip(pr.iter()) {
                        a.push(self.lift_term_bound(x, bound)?);
                        b.push(self.lift_term_bound(y, bound)?);
                    }
                    Formula::and(schema.slots_eq(*vl, &a, &b))
                }
            }
            (EnumExprVal::Var { name, is_old, .. }, EnumExprVal::Ctor { vi, payloads, .. })
            | (EnumExprVal::Ctor { vi, payloads, .. }, EnumExprVal::Var { name, is_old, .. }) => {
                let tag_v = if *is_old { old_enum_tag_var(name) } else { enum_tag_var(name) };
                let mut cs = vec![Formula::Eq(Term::var(&tag_v), Term::int(*vi as i128))];
                let (mut a, mut b) = (Vec::with_capacity(payloads.len()), Vec::with_capacity(payloads.len()));
                for (pi, pe) in payloads.iter().enumerate() {
                    let pv = if *is_old { schema.old_slot_var(name, *vi, pi) } else { schema.slot_var(name, *vi, pi) };
                    a.push(Term::var(&pv));
                    b.push(self.lift_term_bound(pe, bound)?);
                }
                cs.extend(schema.slots_eq(*vi, &a, &b));
                Formula::and(cs)
            }
            (
                EnumExprVal::Var { name: n1, is_old: o1, schema: s1 },
                EnumExprVal::Var { name: n2, is_old: o2, .. },
            ) => {
                let t1 = if *o1 { old_enum_tag_var(n1) } else { enum_tag_var(n1) };
                let t2 = if *o2 { old_enum_tag_var(n2) } else { enum_tag_var(n2) };
                let mut cs = vec![Formula::Eq(Term::var(&t1), Term::var(&t2))];
                for (vi, (_, ptys)) in s1.variants.iter().enumerate() {
                    if ptys.is_empty() {
                        continue;
                    }
                    let side = |n: &str, old: bool| -> Vec<Term> {
                        let name = |pi| if old { s1.old_slot_var(n, vi, pi) } else { s1.slot_var(n, vi, pi) };
                        (0..ptys.len()).map(|pi| Term::var(name(pi))).collect()
                    };
                    cs.push(Formula::implies(
                        Formula::Eq(Term::var(&t1), Term::int(vi as i128)),
                        Formula::and(s1.slots_eq(vi, &side(n1, *o1), &side(n2, *o2))),
                    ));
                }
                Formula::and(cs)
            }
        };
        Ok(Some(eq))
    }

    pub(super) fn lift_enum_method_pred(
        &self,
        receiver: &Expr,
        method: &str,
        args: &[CallArg],
    ) -> Result<Option<Formula>, String> {
        if !matches!(method, "is_some" | "is_none" | "is_ok" | "is_err") || !args.is_empty() {
            return Ok(None);
        }
        let Some(schema) = self.infer_enum_expr_schema(receiver, None) else {
            return Err(format!("`.{method}()` receiver is not a known `Option`/`Result`"));
        };
        let Some(ev) = self.resolve_enum_expr(receiver, Some(&schema))? else {
            return Err(format!("`.{method}()` receiver must be a named `Option`/`Result` or literal"));
        };
        let want_tag = match (schema.base_name.as_str(), method) {
            ("Option", "is_none") => 0i128,
            ("Option", "is_some") => 1i128,
            ("Result", "is_ok") => 0i128,
            ("Result", "is_err") => 1i128,
            _ => return Err(format!("method `.{method}()` is not valid on `{}`", schema.name)),
        };
        Ok(Some(Formula::Eq(ev.tag_term(), Term::int(want_tag))))
    }

    pub(super) fn match_pat_cond_and_ast_binds(
        &self,
        pat: &MatchPat,
        scrutinee: &Expr,
        enum_val: Option<&EnumExprVal>,
        scalar_term: Option<&Term>,
    ) -> Result<(Formula, BTreeMap<String, Expr>), String> {
        let mut binds = BTreeMap::new();
        match pat {
            MatchPat::Wildcard(_) => Ok((Formula::True, binds)),
            MatchPat::Bind(name, _) => {
                if name != "_" {
                    binds.insert(name.clone(), scrutinee.clone());
                }
                Ok((Formula::True, binds))
            }
            MatchPat::Int(v, _) => {
                let Some(st) = scalar_term else {
                    return Err("integer pattern cannot match enum scrutinee".to_string());
                };
                Ok((Formula::Eq(st.clone(), Term::int(*v as i128)), binds))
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
                    if matches!(sp, MatchPat::Wildcard(_)) {
                        continue;
                    }
                    let Some(p_ast) = ev.payload_ast_expr(vi, pi, *span) else {
                        continue;
                    };
                    let (sub_enum, sub_term) = match pty {
                        _ if matches!(sp, MatchPat::Bind(..)) => (None, None),
                        PayTy::Int(_) => (None, Some(self.lift_term(&p_ast)?)),
                        PayTy::Enum(s) => (self.resolve_enum_expr(&p_ast, Some(s))?, None),
                        PayTy::Struct(st, _) => {
                            return Err(format!("only a name can match the struct `{st}` in a pattern"));
                        }
                    };
                    let (c, b) = self.match_pat_cond_and_ast_binds(sp, &p_ast, sub_enum.as_ref(), sub_term.as_ref())?;
                    conds.push(c);
                    binds.extend(b);
                }
                Ok((Formula::and(conds), binds))
            }
            MatchPat::Tuple(_, _) => Err("tuple patterns are not supported in verified code".to_string()),
        }
    }

    pub(super) fn lift_match_formula_bound(
        &self,
        scrutinee: &Expr,
        arms: &[MatchArm],
        bound: &[String],
    ) -> Result<Formula, String> {
        if arms.is_empty() {
            return Err("empty `match` expression in formula".to_string());
        }
        let enum_val = if let Some(s) = self.infer_enum_expr_schema(scrutinee, None) {
            self.resolve_enum_expr(scrutinee, Some(&s))?
        } else {
            None
        };
        let scalar_term = if enum_val.is_none() {
            Some(self.lift_term_bound(scrutinee, bound)?)
        } else {
            None
        };
        let mut prev_no_match: Vec<Formula> = Vec::new();
        let mut obligs: Vec<Formula> = Vec::new();
        for arm in arms {
            let (pat_cond, binds) = self.match_pat_cond_and_ast_binds(
                &arm.pat,
                scrutinee,
                enum_val.as_ref(),
                scalar_term.as_ref(),
            )?;
            let pat_hit = if prev_no_match.is_empty() {
                pat_cond.clone()
            } else {
                let mut v = prev_no_match.clone();
                v.push(pat_cond.clone());
                Formula::and(v)
            };
            let arm_hit = if let Some(g) = &arm.guard {
                let g_sub = subst_ast_expr(g, &binds);
                let gf = self.lift_formula_bound(&g_sub, bound)?;
                prev_no_match.push(Formula::not(Formula::and(vec![pat_cond, gf.clone()])));
                Formula::and(vec![pat_hit, gf])
            } else {
                prev_no_match.push(Formula::not(pat_cond));
                pat_hit
            };
            let b_sub = subst_ast_expr(&arm.body, &binds);
            let bf = self.lift_formula_bound(&b_sub, bound)?;
            obligs.push(Formula::implies(arm_hit, bf));
        }
        obligs.push(Formula::implies(Formula::and(prev_no_match), Formula::False));
        Ok(Formula::and(obligs))
    }

    pub(super) fn lift_match_term_bound(
        &self,
        scrutinee: &Expr,
        arms: &[MatchArm],
        bound: &[String],
    ) -> Result<Term, String> {
        if arms.is_empty() {
            return Err("empty `match` expression in proof term".to_string());
        }
        let enum_val = if let Some(s) = self.infer_enum_expr_schema(scrutinee, None) {
            self.resolve_enum_expr(scrutinee, Some(&s))?
        } else {
            None
        };
        let scalar_term = if enum_val.is_none() {
            Some(self.lift_term_bound(scrutinee, bound)?)
        } else {
            None
        };
        let mut has_wild = false;
        let mut covered_variants = BTreeSet::new();
        for arm in arms {
            if arm.guard.is_none() {
                match &arm.pat {
                    MatchPat::Wildcard(_) | MatchPat::Bind(_, _) => has_wild = true,
                    MatchPat::Variant { variant, binds, .. }
                        if binds
                            .iter()
                            .all(|b| matches!(b, MatchPat::Wildcard(_) | MatchPat::Bind(_, _))) =>
                    {
                        covered_variants.insert(variant.clone());
                    }
                    _ => {}
                }
            }
        }
        let exhaustive = has_wild
            || enum_val.as_ref().is_some_and(|ev| {
                ev.schema()
                    .variants
                    .iter()
                    .all(|(vn, _)| covered_variants.contains(vn))
            });
        if !exhaustive {
            return Err("`match` expression in proof term must be exhaustive".to_string());
        }
        let mut lifted_arms: Vec<(Formula, Term)> = Vec::with_capacity(arms.len());
        for arm in arms {
            let (pat_cond, binds) = self.match_pat_cond_and_ast_binds(
                &arm.pat,
                scrutinee,
                enum_val.as_ref(),
                scalar_term.as_ref(),
            )?;
            let cond = if let Some(g) = &arm.guard {
                let g_sub = subst_ast_expr(g, &binds);
                Formula::and(vec![pat_cond, self.lift_formula_bound(&g_sub, bound)?])
            } else {
                pat_cond
            };
            let b_sub = subst_ast_expr(&arm.body, &binds);
            let bt = self.lift_term_bound(&b_sub, bound)?;
            lifted_arms.push((cond, bt));
        }
        let mut acc = lifted_arms.pop().unwrap().1;
        while let Some((c, t)) = lifted_arms.pop() {
            acc = Term::ite(c, t, acc);
        }
        Ok(acc)
    }

    fn lift_cmp_ord_zero_bound(&self, op: BinOp, lhs: &Expr, rhs: &Expr, bound: &[String]) -> Result<Option<Formula>, String> {
        let (cmp_args, flipped) = if matches!(rhs.kind, ExprKind::Int(0)) {
            if let ExprKind::Call { callee, args, .. } = &lhs.kind {
                if callee == "cmp_ord" && args.len() == 2 {
                    (args, false)
                } else {
                    return Ok(None);
                }
            } else {
                return Ok(None);
            }
        } else if matches!(lhs.kind, ExprKind::Int(0)) {
            if let ExprKind::Call { callee, args, .. } = &rhs.kind {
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
            .infer_expr_int_ty_bound(&cmp_args[0].expr, None, bound)
            .or_else(|| self.infer_expr_int_ty_bound(&cmp_args[1].expr, None, bound))
            .is_some();
        if !concrete_scalar {
            return Ok(None);
        }
        let a = self.lift_term_bound(&cmp_args[0].expr, bound)?;
        let b = self.lift_term_bound(&cmp_args[1].expr, bound)?;
        let (x, y) = if flipped { (b, a) } else { (a, b) };
        let f = match op {
            BinOp::Eq => Formula::Eq(x, y),
            BinOp::Ne => Formula::Ne(x, y),
            BinOp::Lt => Formula::Lt(x, y),
            BinOp::Le => Formula::Le(x, y),
            BinOp::Gt => Formula::Gt(x, y),
            BinOp::Ge => Formula::Ge(x, y),
            _ => return Ok(None),
        };
        Ok(Some(f))
    }

    pub(super) fn is_provably_nonneg_expr_bound(&self, expr: &Expr, bound: &[String]) -> bool {
        match &expr.kind {
            ExprKind::Int(_) | ExprKind::Byte(_) | ExprKind::Bool(_) => true,
            ExprKind::Var(n) => {
                if let Some(cv) = self.resolve_const(n, bound) {
                    return !cv.val.is_neg();
                }
                self.var_int_tys
                    .get(n)
                    .copied()
                    .or_else(|| (n == "result").then_some(self.fn_ret_int_ty).flatten())
                    .or_else(|| bound.iter().any(|b| b == n).then_some(IntType::Usize))
                    .is_some_and(|it| !it.is_signed())
            }
            ExprKind::Field { base, field } => {
                if let Some((root, path)) = extract_field_path(expr) {
                    if let Some(st) = self.var_struct_tys.get(&root) {
                        if let Some(ResolvedFieldKind::Scalar(it)) =
                            resolve_field_path_type(st, &path, &self.structs)
                        {
                            return !it.is_signed();
                        }
                    }
                }
                if field == "len" && self.extract_slice_var(base).is_some() {
                    return true;
                }
                false
            }
            ExprKind::Index { base, .. } => self
                .extract_slice_var(base)
                .and_then(|arr| self.arr_elem_int_tys.get(&arr).copied())
                .is_some_and(|it| !it.is_signed()),
            ExprKind::Call { callee, args, .. } if callee == "old" && args.len() == 1 => {
                self.is_provably_nonneg_expr_bound(&args[0].expr, bound)
            }
            ExprKind::Binary { op: BinOp::Add | BinOp::Mul, lhs, rhs } => {
                self.is_provably_nonneg_expr_bound(lhs, bound)
                    && self.is_provably_nonneg_expr_bound(rhs, bound)
            }
            ExprKind::Binary { op: BinOp::Shr, lhs, .. } => {
                self.is_provably_nonneg_expr_bound(lhs, bound)
            }
            ExprKind::Binary {
                op: BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl,
                lhs,
                rhs,
            } => {
                self.is_provably_nonneg_expr_bound(lhs, bound)
                    && self.is_provably_nonneg_expr_bound(rhs, bound)
            }
            _ => false,
        }
    }

    /// A `bool` value that is a formula: a comparison, `&&`, `||`, `=>`, `forall`, `exists`, or `!`
    /// of a `bool`. `!` of an integer is a different operation.
    fn is_truth_value(&self, expr: &Expr, bound: &[String]) -> bool {
        match &expr.kind {
            ExprKind::Forall { .. } | ExprKind::Exists { .. } => true,
            ExprKind::Binary { op, .. } => matches!(
                op,
                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
                    | BinOp::And | BinOp::Or | BinOp::Implies
            ),
            ExprKind::Not(inner) => {
                self.is_truth_value(inner, bound)
                    || self.infer_expr_int_ty_bound(inner, None, bound) == Some(IntType::Bool)
            }
            _ => false,
        }
    }

    pub(super) fn lift_term(&self, expr: &Expr) -> Result<Term, String> {
        self.lift_term_bound(expr, &[])
    }

    pub(super) fn lift_term_bound(&self, expr: &Expr, bound: &[String]) -> Result<Term, String> {
        match &expr.kind {
            ExprKind::Int(v) => Ok(Term::from_u128(*v)),
            ExprKind::Byte(b) => Ok(Term::int(*b as i128)),
            ExprKind::Bool(b) => Ok(Term::int(i128::from(*b))),
            ExprKind::Var(n) => {
                if let Some(cv) = self.resolve_const(n, bound) {
                    return Ok(Term::big(cv.val.clone()));
                }
                Ok(Term::Var(n.clone()))
            }
            ExprKind::Neg(inner) => Ok(Term::sub(Term::int(0), self.lift_term_bound(inner, bound)?)),
            ExprKind::Cast { expr: inner, ty } => {
                let Some(dst_it) = IntType::from_type_expr(ty) else {
                    return Err(format!("unsupported cast target `{}` in proof term", format_type_expr(ty)));
                };
                if self.in_contract {
                    let (dlo, dhi) = dst_it.bounds();
                    let lossless = match &inner.kind {
                        ExprKind::Int(v) => {
                            let bv = BigInt::from_u128(*v);
                            bv >= dlo && bv <= dhi
                        }
                        ExprKind::Var(n) if self.resolve_const(n, bound).is_some() => {
                            let cv = self.resolve_const(n, bound).unwrap();
                            cv.val >= dlo && cv.val <= dhi
                        }
                        _ => self.infer_expr_int_ty_bound(inner, None, bound).is_some_and(|src_it| {
                            let (slo, shi) = src_it.bounds();
                            slo >= dlo && shi <= dhi
                        }),
                    };
                    if !lossless {
                        return Err(format!(
                            "narrowing or sign-changing cast `as {}` is not permitted in theorems/contracts",
                            format_type_expr(ty)
                        ));
                    }
                    return self.lift_term_bound(inner, bound);
                }
                let t = self.lift_term_bound(inner, bound)?;
                match dst_it {
                    IntType::U8 => Ok(Term::rem(t, Term::int(256))),
                    IntType::U16 => Ok(Term::rem(t, Term::int(65536))),
                    IntType::U32 => Ok(Term::rem(t, Term::int(1i128 << 32))),
                    IntType::U64
                    | IntType::U128
                    | IntType::Usize
                    | IntType::I8
                    | IntType::I16
                    | IntType::I32
                    | IntType::I64
                    | IntType::I128
                    | IntType::Isize
                    | IntType::Bool => Ok(t),
                }
            }
            _ if self.is_truth_value(expr, bound) => {
                Ok(Term::ite(self.lift_formula_bound(expr, bound)?, Term::int(1), Term::int(0)))
            }
            ExprKind::Binary { op, lhs, rhs } => {
                match op {
                    BinOp::Add => Ok(Term::add(self.lift_term_bound(lhs, bound)?, self.lift_term_bound(rhs, bound)?)),
                    BinOp::Sub => Ok(Term::sub(self.lift_term_bound(lhs, bound)?, self.lift_term_bound(rhs, bound)?)),
                    BinOp::Mul => Ok(Term::mul(self.lift_term_bound(lhs, bound)?, self.lift_term_bound(rhs, bound)?)),
                    BinOp::Div => Ok(Term::div(self.lift_term_bound(lhs, bound)?, self.lift_term_bound(rhs, bound)?)),
                    BinOp::Mod => Ok(Term::rem(self.lift_term_bound(lhs, bound)?, self.lift_term_bound(rhs, bound)?)),
                    BinOp::Shr => {
                        if let Some(k) = self.const_u64_expr_bound(rhs, bound).filter(|&k| k < 63) {
                            if self.in_contract {
                                let is_unsigned_ty = matches!(lhs.kind, ExprKind::Int(_) | ExprKind::Byte(_) | ExprKind::Bool(_))
                                    || self.infer_expr_int_ty_bound(lhs, None, bound).is_some_and(|it| !it.is_signed());
                                if !is_unsigned_ty {
                                    return Err("`>>` in theorems/contracts requires unsigned operand type".to_string());
                                }
                                if let Some(it) = self.infer_expr_int_ty_bound(lhs, None, bound) {
                                    if k >= it.bits() as u64 {
                                        return Err(format!("`>>` shift count `{k}` >= operand width {}", it.bits()));
                                    }
                                }
                            }
                            let a = self.lift_term_bound(lhs, bound)?;
                            return Ok(Term::div(a, Term::int(1i128 << k)));
                        }
                        Ok(Term::shr(self.lift_term_bound(lhs, bound)?, self.lift_term_bound(rhs, bound)?))
                    }
                    BinOp::Shl => {
                        if let Some(k) = self.const_u64_expr_bound(rhs, bound).filter(|&k| k < 63) {
                            if self.in_contract {
                                if let Some(a_val) = self.const_u64_expr_bound(lhs, bound) {
                                    let prod = (a_val as i128).checked_mul(1i128 << k);
                                    if prod.is_none_or(|p| p > U64_MAX) {
                                        return Err("constant `<<` overflows u64 in theorem/contract".to_string());
                                    }
                                    return Ok(Term::int(prod.unwrap()));
                                }
                            }
                            let a = self.lift_term_bound(lhs, bound)?;
                            return Ok(Term::mul(a, Term::int(1i128 << k)));
                        }
                        Ok(Term::shl(self.lift_term_bound(lhs, bound)?, self.lift_term_bound(rhs, bound)?))
                    }
                    BinOp::BitAnd => {
                        if let Some(m) = self.const_u64_expr_bound(rhs, bound)
                            .filter(|&m| m > 0 && is_power_of_two_u64(m.wrapping_add(1)))
                        {
                            if self.is_provably_nonneg_expr_bound(lhs, bound) {
                                let a = self.lift_term_bound(lhs, bound)?;
                                return Ok(Term::rem(a, Term::int((m as i128) + 1)));
                            }
                        } else if let Some(m) = self.const_u64_expr_bound(lhs, bound)
                            .filter(|&m| m > 0 && is_power_of_two_u64(m.wrapping_add(1)))
                        {
                            if self.is_provably_nonneg_expr_bound(rhs, bound) {
                                let b = self.lift_term_bound(rhs, bound)?;
                                return Ok(Term::rem(b, Term::int((m as i128) + 1)));
                            }
                        }
                        Ok(Term::bit_and(self.lift_term_bound(lhs, bound)?, self.lift_term_bound(rhs, bound)?))
                    }
                    BinOp::BitOr => Ok(Term::bit_or(self.lift_term_bound(lhs, bound)?, self.lift_term_bound(rhs, bound)?)),
                    BinOp::BitXor => Ok(Term::bit_xor(self.lift_term_bound(lhs, bound)?, self.lift_term_bound(rhs, bound)?)),
                    _ => Err(format!("unsupported arithmetic operator `{op:?}` in proof term")),
                }
            }
            ExprKind::Field { base, field } => {
                if let Some((root, path)) = extract_field_path(expr) {
                    if let Some(st) = self.var_struct_tys.get(&root) {
                        if let Some(ResolvedFieldKind::Scalar(_)) =
                            resolve_field_path_type(st, &path, &self.structs)
                        {
                            return Ok(Term::Var(struct_path_var(&root, &path)));
                        }
                    }
                }
                if field == "len" {
                    if let Some(arr) = self.extract_slice_var(base) {
                        return Ok(self.arr_len_term(&arr));
                    }
                    return Err("`.len` in proof term requires named slice/array variable".to_string());
                }
                Err(format!("unsupported field `.{field}` in proof term"))
            }
            ExprKind::Index { base, index } => {
                if let Some(arr) = self.extract_slice_var(base) {
                    Ok(Term::Select {
                        arr,
                        idx: Box::new(self.lift_term_bound(index, bound)?),
                    })
                } else {
                    Err("indexing in proof term requires named slice/array variable".to_string())
                }
            }
            ExprKind::MethodCall { receiver, method, args, .. }
                if method == "load_u32_le" && args.len() == 1 =>
            {
                let Some(arr) = self.extract_slice_var(receiver) else {
                    return Err("`.load_u32_le()` in proof term requires named slice/array variable".to_string());
                };
                let idx = self.lift_term_bound(&args[0].expr, bound)?;
                let b0 = Term::Select { arr: arr.clone(), idx: Box::new(idx.clone()) };
                let b1 = Term::Select { arr: arr.clone(), idx: Box::new(Term::add(idx.clone(), Term::int(1))) };
                let b2 = Term::Select { arr: arr.clone(), idx: Box::new(Term::add(idx.clone(), Term::int(2))) };
                let b3 = Term::Select { arr: arr.clone(), idx: Box::new(Term::add(idx, Term::int(3))) };
                Ok(Term::add(
                    Term::add(b0, Term::mul(b1, Term::int(256))),
                    Term::add(Term::mul(b2, Term::int(65536)), Term::mul(b3, Term::int(16777216))),
                ))
            }
            ExprKind::MethodCall { receiver, method, args, .. }
                if method == "load_u64_le" && args.len() == 1 =>
            {
                let Some(arr) = self.extract_slice_var(receiver) else {
                    return Err("`.load_u64_le()` in proof term requires named slice/array variable".to_string());
                };
                let idx = self.lift_term_bound(&args[0].expr, bound)?;
                let mut acc = Term::Select { arr: arr.clone(), idx: Box::new(idx.clone()) };
                for k in 1..8i128 {
                    let bk = Term::Select {
                        arr: arr.clone(),
                        idx: Box::new(Term::add(idx.clone(), Term::int(k))),
                    };
                    acc = Term::add(acc, Term::mul(bk, Term::int(1i128 << (k * 8))));
                }
                Ok(acc)
            }
            ExprKind::MethodCall { receiver, method, args, .. }
                if method == "count" || method == "popcount" =>
            {
                let _ = args;
                let Some(SimdVecSym::EqMask16 { arr, base: idx, needle }) = self.try_lift_simd(receiver) else {
                    return Err("`.count()` receiver is not a trackable `u8x16` equality mask".to_string());
                };
                let mut sum = Term::int(0);
                for k in 0..16i128 {
                    let sel = Term::Select {
                        arr: arr.clone(),
                        idx: Box::new(Term::add(idx.clone(), Term::int(k))),
                    };
                    let lane = Term::ite(Formula::Eq(sel, needle.clone()), Term::int(1), Term::int(0));
                    sum = Term::add(sum, lane);
                }
                Ok(sum)
            }
            ExprKind::MethodCall { receiver, method, args, .. }
                if method == "count_eq" && args.len() == 1 =>
            {
                let lhs = self
                    .try_lift_simd(receiver)
                    .ok_or_else(|| "`.count_eq()` receiver is not a trackable SIMD vector".to_string())?;
                let rhs = self
                    .try_lift_simd(&args[0].expr)
                    .ok_or_else(|| "`.count_eq()` argument is not a trackable SIMD vector".to_string())?;
                if lhs.width() != rhs.width() {
                    return Err("`.count_eq()` operand SIMD widths do not match".to_string());
                }
                let (arr, base, needle, width) = match (lhs, rhs) {
                    (SimdVecSym::Load { width, arr, base }, SimdVecSym::Splat { val, .. })
                    | (SimdVecSym::Splat { val, .. }, SimdVecSym::Load { width, arr, base }) => {
                        (arr, base, val, width)
                    }
                    _ => {
                        return Err(
                            "`.count_eq()` requires one `u8x*::load(slice, idx)` and one `u8x*::splat(byte)`"
                                .to_string(),
                        );
                    }
                };
                Ok(Term::RangeCount {
                    arr,
                    needle: Box::new(needle),
                    lo: Box::new(base.clone()),
                    hi: Box::new(Term::add(base, width.to_term())),
                })
            }
            ExprKind::MethodCall { receiver, method, args, .. }
                if matches!(method.as_str(), "is_some" | "is_none" | "is_ok" | "is_err") && args.is_empty() =>
            {
                let f = self.lift_enum_method_pred(receiver, method, args)?.unwrap();
                Ok(Term::ite(f, Term::int(1), Term::int(0)))
            }
            ExprKind::MethodCall { receiver, method, args, .. }
                if method == "trailing_zeros" && args.is_empty() =>
            {
                Ok(Term::Uninterp {
                    name: "trailing_zeros".to_string(),
                    args: vec![self.lift_term_bound(receiver, bound)?],
                })
            }
            ExprKind::Call { callee, args, .. } => {
                if callee == "old" && args.len() == 1 {
                    let inner = &args[0].expr;
                    if let ExprKind::Var(v) = &inner.kind {
                        if !self.var_struct_tys.contains_key(v) {
                            return Ok(Term::Var(old_var_name(v)));
                        }
                    }
                    if let Some((root, path)) = extract_field_path(inner) {
                        if !path.is_empty() {
                            if let Some(st) = self.var_struct_tys.get(&root) {
                                if let Some(ResolvedFieldKind::Scalar(_)) =
                                    resolve_field_path_type(st, &path, &self.structs)
                                {
                                    return Ok(Term::Var(old_struct_path_var(&root, &path)));
                                }
                            }
                            if path.last().is_some_and(|l| l == "len") {
                                if let ExprKind::Field { base, .. } = &inner.kind {
                                    if let Some(old_arr) = self.extract_old_slice_var(base) {
                                        return Ok(self.arr_len_term(&old_arr));
                                    }
                                }
                            }
                        }
                    }
                    if let ExprKind::Index { base, index } = &inner.kind {
                        if let Some(old_arr) = self.extract_old_slice_var(base) {
                            return Ok(Term::Select {
                                arr: old_arr,
                                idx: Box::new(self.lift_term_bound(index, bound)?),
                            });
                        }
                    }
                    return Err("`old(...)` in proof term requires a variable, struct field, `.len`, or indexed buffer".to_string());
                }
                if callee == "u8xN::lanes" && args.is_empty() {
                    return Ok(Term::Var(SIMD_U8_LANES_SYM.to_string()));
                }
                if callee == "trailing_zeros" && args.len() == 1 {
                    return Ok(Term::Uninterp {
                        name: "trailing_zeros".to_string(),
                        args: vec![self.lift_term_bound(&args[0].expr, bound)?],
                    });
                }
                if callee == "min" && args.len() == 2 {
                    let a = self.lift_term_bound(&args[0].expr, bound)?;
                    let b = self.lift_term_bound(&args[1].expr, bound)?;
                    return Ok(Term::ite(Formula::Le(a.clone(), b.clone()), a, b));
                }
                if callee == "max" && args.len() == 2 {
                    let a = self.lift_term_bound(&args[0].expr, bound)?;
                    let b = self.lift_term_bound(&args[1].expr, bound)?;
                    return Ok(Term::ite(Formula::Ge(a.clone(), b.clone()), a, b));
                }
                if callee == "cmp_ord" && args.len() == 2 {
                    let a = self.lift_term_bound(&args[0].expr, bound)?;
                    let b = self.lift_term_bound(&args[1].expr, bound)?;
                    let concrete_scalar = self
                        .infer_expr_int_ty_bound(&args[0].expr, None, bound)
                        .or_else(|| self.infer_expr_int_ty_bound(&args[1].expr, None, bound))
                        .is_some();
                    if concrete_scalar {
                        return Ok(Term::ite(
                            Formula::Lt(a.clone(), b.clone()),
                            Term::int(-1),
                            Term::ite(Formula::Eq(a, b), Term::int(0), Term::int(1)),
                        ));
                    }
                    return Ok(Term::Uninterp { name: "cmp_ord".to_string(), args: vec![a, b] });
                }
                if let Some(sk) = self.specs.get(callee) {
                    match sk {
                        SpecKind::ByteCount if args.len() == 2 => {
                            let needle = self.lift_term_bound(&args[1].expr, bound)?;
                            if let Some(arr) = self.extract_slice_var(&args[0].expr) {
                                Ok(Term::RangeCount {
                                    arr: arr.clone(),
                                    needle: Box::new(needle),
                                    lo: Box::new(Term::int(0)),
                                    hi: Box::new(Term::Len(arr)),
                                })
                            } else if let ExprKind::SliceRange { base, lo, hi } = &args[0].expr.kind {
                                let Some(arr) = self.extract_slice_var(base) else {
                                    return Err("slice range base must be a variable".to_string());
                                };
                                Ok(Term::RangeCount {
                                    arr,
                                    needle: Box::new(needle),
                                    lo: Box::new(self.lift_term_bound(lo, bound)?),
                                    hi: Box::new(self.lift_term_bound(hi, bound)?),
                                })
                            } else {
                                Err(format!("unsupported first arg to `{callee}`"))
                            }
                        }
                        SpecKind::RangeProd if args.len() == 3 => {
                            let Some(arr) = self.extract_slice_var(&args[0].expr) else {
                                return Err(format!("first arg to `{callee}` must be a slice/array variable"));
                            };
                            let lo = self.lift_term_bound(&args[1].expr, bound)?;
                            let hi = self.lift_term_bound(&args[2].expr, bound)?;
                            Ok(Term::RangeProd {
                                arr,
                                lo: Box::new(lo),
                                hi: Box::new(hi),
                            })
                        }
                        SpecKind::General(def) if def.params.len() == args.len() => {
                            let (slice_args, scalar_args) = self.lift_spec_call_args_bound(def, args, bound)?;
                            if def.is_symbol() {
                                Ok(Term::Uninterp {
                                    name: encode_specfn_symbol(&def.name, &slice_args),
                                    args: scalar_args,
                                })
                            } else {
                                match &def.body {
                                    SpecBody::Term(bt) => Ok(subst_spec_term(bt, &def.params, &slice_args, &scalar_args)),
                                    SpecBody::Formula(bf) => Ok(Term::ite(
                                        subst_spec_formula(bf, &def.params, &slice_args, &scalar_args),
                                        Term::int(1),
                                        Term::int(0),
                                    )),
                                }
                            }
                        }
                        _ => Err(format!("arity mismatch calling spec `{callee}`")),
                    }
                } else {
                    Err(format!("unknown function `{callee}` in contract/specification"))
                }
            }
            ExprKind::If { cond, then_blk, else_blk } => {
                if !then_blk.stmts.is_empty() {
                    return Err("`if` expression in proof term must have a single tail expression".to_string());
                }
                let Some(then_tail) = &then_blk.tail else {
                    return Err("`if` expression in proof term missing `then` value".to_string());
                };
                let Some(eb) = else_blk else {
                    return Err("`if` expression in proof term requires an `else` branch".to_string());
                };
                if !eb.stmts.is_empty() {
                    return Err("`if` expression in proof term must have a single tail expression in `else`".to_string());
                }
                let Some(else_tail) = &eb.tail else {
                    return Err("`if` expression in proof term missing `else` value".to_string());
                };
                let c = self.lift_formula_bound(cond, bound)?;
                let tt = self.lift_term_bound(then_tail, bound)?;
                let et = self.lift_term_bound(else_tail, bound)?;
                Ok(Term::ite(c, tt, et))
            }
            ExprKind::Match { scrutinee, arms } => self.lift_match_term_bound(scrutinee, arms, bound),
            ExprKind::Block(blk) if blk.stmts.is_empty() => {
                let Some(tail) = &blk.tail else {
                    return Err("empty block expression in proof term".to_string());
                };
                self.lift_term_bound(tail, bound)
            }
            ExprKind::ArrayLit(_) | ExprKind::ArrayRepeat { .. } => Err(
                "an array value needs a name and a type in verified code, for example `let t: [3]u8 = [1, 2, 3]`".to_string(),
            ),
            other => Err(format!("unsupported expression in proof term: `{other:?}`")),
        }
    }

    pub(super) fn lift_spec_call_args_bound(
        &self,
        def: &SpecDef,
        args: &[CallArg],
        bound: &[String],
    ) -> Result<(Vec<String>, Vec<Term>), String> {
        let mut slice_args = Vec::new();
        let mut scalar_args = Vec::new();
        for ((pname, pk), arg) in def.params.iter().zip(args.iter()) {
            if arg.mode != ArgMode::Borrow {
                return Err(format!(
                    "spec fn `{}` argument `{pname}` cannot be `inout` or `move`",
                    def.name
                ));
            }
            match pk {
                SpecParamKind::Scalar { .. } => {
                    scalar_args.push(self.lift_term_bound(&arg.expr, bound)?);
                }
                SpecParamKind::Slice { lo, hi, .. } | SpecParamKind::Array { lo, hi, .. } => {
                    let Some(arr) = self.extract_slice_var(&arg.expr) else {
                        return Err(format!(
                            "spec fn `{}` parameter `{pname}` requires a slice/array variable",
                            def.name
                        ));
                    };
                    if let Some((clo, chi)) = self.arr_bounds.get(&arr) {
                        if clo < lo || chi > hi {
                            return Err(format!(
                                "spec fn `{}` parameter `{pname}` element bounds [{lo}, {hi}] do not contain `{arr}` element bounds [{clo}, {chi}]",
                                def.name
                            ));
                        }
                    } else if let Some(&eit) = self.arr_elem_int_tys.get(&arr) {
                        let (clo, chi) = eit.bounds();
                        if clo < *lo || chi > *hi {
                            return Err(format!(
                                "spec fn `{}` parameter `{pname}` element bounds [{lo}, {hi}] do not contain `{arr}` element bounds [{clo}, {chi}]",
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

    /// Collect all `spec fn` precondition (`requires` + parameter domain/array-len) obligations
    /// for every `spec fn` call occurring inside `expr`, preserving short-circuiting and `forall` scopes.
    pub(super) fn collect_spec_call_reqs(
        &self,
        expr: &Expr,
        out: &mut Vec<Formula>,
    ) -> Result<(), String> {
        let mut bound = Vec::new();
        self.collect_spec_call_reqs_bound(expr, &mut bound, out)
    }

    fn collect_spec_call_reqs_bound(
        &self,
        expr: &Expr,
        bound: &mut Vec<String>,
        out: &mut Vec<Formula>,
    ) -> Result<(), String> {
        match &expr.kind {
            ExprKind::Binary { op: BinOp::And, lhs, rhs } => {
                self.collect_spec_call_reqs_bound(lhs, bound, out)?;
                let mut rhs_obs = Vec::new();
                self.collect_spec_call_reqs_bound(rhs, bound, &mut rhs_obs)?;
                if !rhs_obs.is_empty() {
                    let lc = self.lift_formula_bound(lhs, bound)?;
                    out.push(Formula::implies(lc, Formula::and(rhs_obs)));
                }
            }
            ExprKind::Binary { op: BinOp::Or, lhs, rhs } => {
                self.collect_spec_call_reqs_bound(lhs, bound, out)?;
                let mut rhs_obs = Vec::new();
                self.collect_spec_call_reqs_bound(rhs, bound, &mut rhs_obs)?;
                if !rhs_obs.is_empty() {
                    let lc = self.lift_formula_bound(lhs, bound)?;
                    out.push(Formula::implies(Formula::not(lc), Formula::and(rhs_obs)));
                }
            }
            ExprKind::Binary { op: BinOp::Implies, lhs, rhs } => {
                self.collect_spec_call_reqs_bound(lhs, bound, out)?;
                let mut rhs_obs = Vec::new();
                self.collect_spec_call_reqs_bound(rhs, bound, &mut rhs_obs)?;
                if !rhs_obs.is_empty() {
                    let lc = self.lift_formula_bound(lhs, bound)?;
                    out.push(Formula::implies(lc, Formula::and(rhs_obs)));
                }
            }
            ExprKind::Binary { lhs, rhs, .. } => {
                self.collect_spec_call_reqs_bound(lhs, bound, out)?;
                self.collect_spec_call_reqs_bound(rhs, bound, out)?;
            }
            ExprKind::Not(x)
            | ExprKind::Neg(x)
            | ExprKind::Cast { expr: x, .. }
            | ExprKind::Field { base: x, .. } => {
                self.collect_spec_call_reqs_bound(x, bound, out)?;
            }
            ExprKind::Index { base, index } => {
                self.collect_spec_call_reqs_bound(base, bound, out)?;
                self.collect_spec_call_reqs_bound(index, bound, out)?;
            }
            ExprKind::SliceRange { base, lo, hi } => {
                self.collect_spec_call_reqs_bound(base, bound, out)?;
                self.collect_spec_call_reqs_bound(lo, bound, out)?;
                self.collect_spec_call_reqs_bound(hi, bound, out)?;
            }
            ExprKind::If { cond, then_blk, else_blk } => {
                self.collect_spec_call_reqs_bound(cond, bound, out)?;
                let c = self.lift_formula_bound(cond, bound)?;
                if then_blk.stmts.is_empty() {
                    if let Some(tt) = &then_blk.tail {
                        let mut tobs = Vec::new();
                        self.collect_spec_call_reqs_bound(tt, bound, &mut tobs)?;
                        if !tobs.is_empty() {
                            out.push(Formula::implies(c.clone(), Formula::and(tobs)));
                        }
                    }
                }
                if let Some(eb) = else_blk {
                    if eb.stmts.is_empty() {
                        if let Some(et) = &eb.tail {
                            let mut eobs = Vec::new();
                            self.collect_spec_call_reqs_bound(et, bound, &mut eobs)?;
                            if !eobs.is_empty() {
                                out.push(Formula::implies(Formula::not(c), Formula::and(eobs)));
                            }
                        }
                    }
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                self.collect_spec_call_reqs_bound(scrutinee, bound, out)?;
                let enum_val = if let Some(s) = self.infer_enum_expr_schema(scrutinee, None) {
                    self.resolve_enum_expr(scrutinee, Some(&s))?
                } else {
                    None
                };
                let scalar_term = if enum_val.is_none() {
                    Some(self.lift_term_bound(scrutinee, bound)?)
                } else {
                    None
                };
                let mut prev_no_match: Vec<Formula> = Vec::new();
                for arm in arms {
                    let (pat_cond, binds) = self.match_pat_cond_and_ast_binds(
                        &arm.pat,
                        scrutinee,
                        enum_val.as_ref(),
                        scalar_term.as_ref(),
                    )?;
                    let pat_hit = if prev_no_match.is_empty() {
                        pat_cond.clone()
                    } else {
                        let mut v = prev_no_match.clone();
                        v.push(pat_cond.clone());
                        Formula::and(v)
                    };
                    let arm_hit = if let Some(g) = &arm.guard {
                        let g_sub = subst_ast_expr(g, &binds);
                        let mut gobs = Vec::new();
                        self.collect_spec_call_reqs_bound(&g_sub, bound, &mut gobs)?;
                        if !gobs.is_empty() {
                            out.push(Formula::implies(pat_hit.clone(), Formula::and(gobs)));
                        }
                        let gf = self.lift_formula_bound(&g_sub, bound)?;
                        prev_no_match.push(Formula::not(Formula::and(vec![pat_cond, gf.clone()])));
                        Formula::and(vec![pat_hit, gf])
                    } else {
                        prev_no_match.push(Formula::not(pat_cond));
                        pat_hit
                    };
                    let b_sub = subst_ast_expr(&arm.body, &binds);
                    let mut bobs = Vec::new();
                    self.collect_spec_call_reqs_bound(&b_sub, bound, &mut bobs)?;
                    if !bobs.is_empty() {
                        out.push(Formula::implies(arm_hit, Formula::and(bobs)));
                    }
                }
            }
            ExprKind::ArrayLit(es) => {
                for x in es {
                    self.collect_spec_call_reqs_bound(x, bound, out)?;
                }
            }
            ExprKind::ArrayRepeat { val, .. } => self.collect_spec_call_reqs_bound(val, bound, out)?,
            ExprKind::EnumLit { payloads, .. } => {
                for p in payloads {
                    self.collect_spec_call_reqs_bound(p, bound, out)?;
                }
            }
            ExprKind::Block(b) if b.stmts.is_empty() => {
                if let Some(t) = &b.tail {
                    self.collect_spec_call_reqs_bound(t, bound, out)?;
                }
            }
            ExprKind::Forall { var, lo, hi, inclusive, body }
            | ExprKind::Exists { var, lo, hi, inclusive, body } => {
                self.collect_spec_call_reqs_bound(lo, bound, out)?;
                self.collect_spec_call_reqs_bound(hi, bound, out)?;
                let mut bobs = Vec::new();
                bound.push(var.clone());
                let res = self.collect_spec_call_reqs_bound(body, bound, &mut bobs);
                bound.pop();
                res?;
                if !bobs.is_empty() {
                    let lo_t = self.lift_term_bound(lo, bound)?;
                    let hi_raw = self.lift_term_bound(hi, bound)?;
                    let hi_t = if *inclusive { Term::add(hi_raw, Term::int(1)) } else { hi_raw };
                    out.push(Formula::forall(var.clone(), lo_t, hi_t, Formula::and(bobs)));
                }
            }
            ExprKind::MethodCall { receiver, args, .. } => {
                self.collect_spec_call_reqs_bound(receiver, bound, out)?;
                for a in args {
                    self.collect_spec_call_reqs_bound(&a.expr, bound, out)?;
                }
            }
            ExprKind::Call { callee, args, .. } => {
                for a in args {
                    self.collect_spec_call_reqs_bound(&a.expr, bound, out)?;
                }
                if let Some(SpecKind::General(def)) = self.specs.get(callee) {
                    if args.len() != def.params.len() {
                        return Err(format!("arity mismatch calling spec `{callee}`"));
                    }
                    let (slice_args, scalar_args) = self.lift_spec_call_args_bound(def, args, bound)?;
                    let (mut si, mut ai) = (0usize, 0usize);
                    for ((_, pk), arg) in def.params.iter().zip(args.iter()) {
                        match pk {
                            SpecParamKind::Scalar { lo, hi, .. } => {
                                let at = &scalar_args[si];
                                si += 1;
                                let fits = self.infer_expr_int_ty_bound(&arg.expr, None, bound).is_some_and(|src| {
                                    let (slo, shi) = src.bounds();
                                    slo >= *lo && shi <= *hi
                                });
                                if !fits {
                                    out.push(Formula::Ge(at.clone(), Term::big(lo.clone())));
                                    out.push(Formula::Le(at.clone(), Term::big(hi.clone())));
                                }
                            }
                            SpecParamKind::Slice { .. } => {
                                ai += 1;
                            }
                            SpecParamKind::Array { len, .. } => {
                                let arr = &slice_args[ai];
                                ai += 1;
                                out.push(Formula::Eq(self.arr_len_term(arr), Term::int(*len as i128)));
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

    pub(super) fn lift_formula(&self, expr: &Expr) -> Result<Formula, String> {
        self.lift_formula_bound(expr, &[])
    }

    pub(super) fn lift_formula_bound(&self, expr: &Expr, bound: &[String]) -> Result<Formula, String> {
        match &expr.kind {
            ExprKind::Bool(true) => Ok(Formula::True),
            ExprKind::Bool(false) => Ok(Formula::False),
            ExprKind::Var(n) => {
                if let Some(cv) = self.resolve_const(n, bound) {
                    return Ok(if cv.val.is_zero() { Formula::False } else { Formula::True });
                }
                Ok(Formula::Ne(Term::Var(n.clone()), Term::int(0)))
            }
            ExprKind::Field { field, .. } => {
                if let Some((root, path)) = extract_field_path(expr) {
                    if let Some(st) = self.var_struct_tys.get(&root) {
                        if let Some(ResolvedFieldKind::Scalar(_)) =
                            resolve_field_path_type(st, &path, &self.structs)
                        {
                            return Ok(Formula::Ne(
                                Term::Var(struct_path_var(&root, &path)),
                                Term::int(0),
                            ));
                        }
                    }
                }
                Err(format!("unsupported field `.{field}` in boolean formula"))
            }
            ExprKind::Not(inner) => Ok(Formula::not(self.lift_formula_bound(inner, bound)?)),
            ExprKind::MethodCall { receiver, method, args, .. }
                if matches!(method.as_str(), "is_some" | "is_none" | "is_ok" | "is_err") && args.is_empty() =>
            {
                Ok(self.lift_enum_method_pred(receiver, method, args)?.unwrap())
            }
            ExprKind::MethodCall { receiver, method, args, .. }
                if method == "any_nonzero" && args.is_empty() =>
            {
                let v = self
                    .try_lift_simd(receiver)
                    .ok_or_else(|| "`.any_nonzero()` receiver is not a trackable SIMD vector".to_string())?;
                let base = v.common_base().unwrap_or(Term::int(0));
                let var = "__lane_k".to_string();
                let kt = Term::Var(var.clone());
                let nz_pred = v
                    .lane_is_nonzero(&kt, &base)
                    .ok_or_else(|| "unsupported lane predicate for `.any_nonzero()`".to_string())?;
                let hi = Term::add(base.clone(), v.width().to_term());
                // `any_nonzero()` <==> `!(forall k in base..(base + L): !lane_is_nonzero(k))`
                Ok(Formula::not(Formula::forall(
                    var,
                    base,
                    hi,
                    Formula::not(nz_pred),
                )))
            }
            ExprKind::Forall { var, lo, hi, inclusive, body } => {
                let lo_t = self.lift_term_bound(lo, bound)?;
                let hi_raw = self.lift_term_bound(hi, bound)?;
                let hi_t = if *inclusive { Term::add(hi_raw, Term::int(1)) } else { hi_raw };
                let mut inner_bound = bound.to_vec();
                super::types::check_plain_name(var)?;
                inner_bound.push(var.clone());
                let body_f = self.lift_formula_bound(body, &inner_bound)?;
                Ok(Formula::forall(var.clone(), lo_t, hi_t, body_f))
            }
            ExprKind::Exists { var, lo, hi, inclusive, body } => {
                let lo_t = self.lift_term_bound(lo, bound)?;
                let hi_raw = self.lift_term_bound(hi, bound)?;
                let hi_t = if *inclusive { Term::add(hi_raw, Term::int(1)) } else { hi_raw };
                let mut inner_bound = bound.to_vec();
                super::types::check_plain_name(var)?;
                inner_bound.push(var.clone());
                let body_f = self.lift_formula_bound(body, &inner_bound)?;
                Ok(Formula::exists(var.clone(), lo_t, hi_t, body_f))
            }
            ExprKind::Binary { op, lhs, rhs } => match op {
                BinOp::And => Ok(Formula::and(vec![
                    self.lift_formula_bound(lhs, bound)?,
                    self.lift_formula_bound(rhs, bound)?,
                ])),
                BinOp::Or => Ok(Formula::or(vec![
                    self.lift_formula_bound(lhs, bound)?,
                    self.lift_formula_bound(rhs, bound)?,
                ])),
                BinOp::Implies => Ok(Formula::implies(
                    self.lift_formula_bound(lhs, bound)?,
                    self.lift_formula_bound(rhs, bound)?,
                )),
                BinOp::Eq | BinOp::Ne => {
                    // Direct inline comparison of a SIMD mask expression against 0 (e.g. `chunk.movemask() != 0`),
                    // while keeping `let`-bound mask variables as scalar `m == 0` / `m != 0` so they connect to `axioms_for`.
                    let inline_mask = if matches!(rhs.kind, ExprKind::Int(0))
                        && !matches!(lhs.kind, ExprKind::Var(_))
                    {
                        self.try_lift_simd_mask(lhs)
                    } else if matches!(lhs.kind, ExprKind::Int(0))
                        && !matches!(rhs.kind, ExprKind::Var(_))
                    {
                        self.try_lift_simd_mask(rhs)
                    } else {
                        None
                    };
                    if let Some(msym) = inline_mask {
                        let hi = Term::add(msym.base.clone(), msym.width.to_term());
                        let all_false = Formula::forall(
                            msym.var,
                            msym.base,
                            hi,
                            Formula::not(msym.pred),
                        );
                        if *op == BinOp::Eq {
                            return Ok(all_false);
                        } else {
                            return Ok(Formula::not(all_false));
                        }
                    }
                    if let Some(eq_f) = self.lift_enum_eq_bound(lhs, rhs, bound)? {
                        return Ok(if *op == BinOp::Eq { eq_f } else { Formula::not(eq_f) });
                    }
                    if let Some(f) = self.lift_cmp_ord_zero_bound(*op, lhs, rhs, bound)? {
                        return Ok(f);
                    }
                    let lt = self.lift_term_bound(lhs, bound)?;
                    let rt = self.lift_term_bound(rhs, bound)?;
                    if *op == BinOp::Eq {
                        Ok(Formula::Eq(lt, rt))
                    } else {
                        Ok(Formula::Ne(lt, rt))
                    }
                }
                BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                    if let Some(f) = self.lift_cmp_ord_zero_bound(*op, lhs, rhs, bound)? {
                        return Ok(f);
                    }
                    let lt = self.lift_term_bound(lhs, bound)?;
                    let rt = self.lift_term_bound(rhs, bound)?;
                    match op {
                        BinOp::Lt => Ok(Formula::Lt(lt, rt)),
                        BinOp::Le => Ok(Formula::Le(lt, rt)),
                        BinOp::Gt => Ok(Formula::Gt(lt, rt)),
                        BinOp::Ge => Ok(Formula::Ge(lt, rt)),
                        _ => unreachable!(),
                    }
                }
                _ => Err(format!("expected boolean formula, got `{op:?}`")),
            },
            ExprKind::Call { callee, args, .. } => {
                if callee == "old" && args.len() == 1 {
                    let t = self.lift_term_bound(expr, bound)?;
                    return Ok(Formula::Ne(t, Term::int(0)));
                }
                if let Some(SpecKind::General(def)) = self.specs.get(callee) {
                    if def.ret_ty != IntType::Bool {
                        return Err(format!(
                            "spec fn `{callee}` returns `{:?}`, expected `bool` in formula position",
                            def.ret_ty
                        ));
                    }
                    if args.len() != def.params.len() {
                        return Err(format!("arity mismatch calling spec `{callee}`"));
                    }
                    let (slice_args, scalar_args) = self.lift_spec_call_args_bound(def, args, bound)?;
                    if def.is_symbol() {
                        let uf = Term::Uninterp {
                            name: encode_specfn_symbol(&def.name, &slice_args),
                            args: scalar_args,
                        };
                        return Ok(Formula::Eq(uf, Term::int(1)));
                    }
                    let SpecBody::Formula(bf) = &def.body else {
                        return Err(format!("internal error: bool spec fn `{callee}` has non-formula body"));
                    };
                    return Ok(subst_spec_formula(bf, &def.params, &slice_args, &scalar_args));
                }
                Err(format!("unknown function `{callee}` in contract/specification"))
            }
            ExprKind::If { cond, then_blk, else_blk } => {
                if !then_blk.stmts.is_empty() {
                    return Err("`if` expression in formula must have a single tail expression".to_string());
                }
                let Some(then_tail) = &then_blk.tail else {
                    return Err("`if` expression in formula missing `then` branch".to_string());
                };
                let Some(eb) = else_blk else {
                    return Err("`if` expression in formula requires an `else` branch".to_string());
                };
                if !eb.stmts.is_empty() {
                    return Err("`if` expression in formula must have a single tail expression in `else`".to_string());
                }
                let Some(else_tail) = &eb.tail else {
                    return Err("`if` expression in formula missing `else` branch".to_string());
                };
                let c = self.lift_formula_bound(cond, bound)?;
                let tf = self.lift_formula_bound(then_tail, bound)?;
                let ef = self.lift_formula_bound(else_tail, bound)?;
                Ok(Formula::and(vec![
                    Formula::implies(c.clone(), tf),
                    Formula::implies(Formula::not(c), ef),
                ]))
            }
            ExprKind::Match { scrutinee, arms } => self.lift_match_formula_bound(scrutinee, arms, bound),
            ExprKind::Block(blk) if blk.stmts.is_empty() => {
                let Some(tail) = &blk.tail else {
                    return Err("empty block expression in formula".to_string());
                };
                self.lift_formula_bound(tail, bound)
            }
            other => Err(format!("unsupported formula expression: `{other:?}`")),
        }
    }
}

