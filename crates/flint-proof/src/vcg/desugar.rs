use super::types::{
    IntType, ResolvedFieldKind, extract_field_path, let_struct_ty, resolve_enum_schema,
    resolve_field_path_type, ret_leaves,
};
use flint_core::Span;
use flint_syntax::*;
use std::collections::BTreeMap;

/// P1.2: Lexical alpha-renaming pass over a verified function body.
/// Gives every `let` binding a globally unique name (`{name}__let_{id}`) scoped strictly
/// to its enclosing lexical block, so shadowing a parameter or outer local never aliases
/// the outer variable in WP substitution. `old(p)` always preserves the original param name.
pub(super) fn alpha_rename_fn_body(blk: &Block, params: &[Param]) -> Block {
    struct Renamer {
        scopes: Vec<BTreeMap<String, String>>,
        next_id: usize,
    }
    impl Renamer {
        fn lookup(&self, name: &str) -> String {
            for sc in self.scopes.iter().rev() {
                if let Some(mapped) = sc.get(name) {
                    return mapped.clone();
                }
            }
            name.to_string()
        }
        fn bind_fresh(&mut self, name: &str) -> String {
            let id = self.next_id;
            self.next_id += 1;
            let fresh = format!("{name}__let_{id}");
            if let Some(sc) = self.scopes.last_mut() {
                sc.insert(name.to_string(), fresh.clone());
            }
            fresh
        }
        fn rename_block(&mut self, b: &Block) -> Block {
            self.scopes.push(BTreeMap::new());
            let mut stmts = Vec::with_capacity(b.stmts.len());
            for s in &b.stmts {
                stmts.push(self.rename_stmt(s));
            }
            let tail = b.tail.as_ref().map(|t| Box::new(self.rename_expr(t)));
            self.scopes.pop();
            Block { stmts, tail, span: b.span }
        }
        fn rename_lvalue(&mut self, lv: &LValue) -> LValue {
            match lv {
                LValue::Var(n, sp) => LValue::Var(self.lookup(n), *sp),
                LValue::Index { base, index, span } => LValue::Index {
                    base: self.lookup(base),
                    index: Box::new(self.rename_expr(index)),
                    span: *span,
                },
                LValue::Field { base, field, span } => LValue::Field {
                    base: self.lookup(base),
                    field: field.clone(),
                    span: *span,
                },
                LValue::FieldIndex { base, field, index, span } => LValue::FieldIndex {
                    base: self.lookup(base),
                    field: field.clone(),
                    index: Box::new(self.rename_expr(index)),
                    span: *span,
                },
                LValue::Place(e, sp) => LValue::Place(Box::new(self.rename_expr(e)), *sp),
            }
        }
        fn rename_pat(&mut self, pat: &MatchPat) -> MatchPat {
            match pat {
                MatchPat::Bind(n, sp) => MatchPat::Bind(self.bind_fresh(n), *sp),
                MatchPat::Variant { enum_name, type_args, variant, binds, span } => {
                    MatchPat::Variant {
                        enum_name: enum_name.clone(),
                        type_args: type_args.clone(),
                        variant: variant.clone(),
                        binds: binds.iter().map(|b| self.rename_pat(b)).collect(),
                        span: *span,
                    }
                }
                MatchPat::Tuple(ps, sp) => {
                    MatchPat::Tuple(ps.iter().map(|p| self.rename_pat(p)).collect(), *sp)
                }
                MatchPat::Int(v, sp) => MatchPat::Int(*v, *sp),
                MatchPat::Bool(b, sp) => MatchPat::Bool(*b, *sp),
                MatchPat::Wildcard(sp) => MatchPat::Wildcard(*sp),
            }
        }
        fn rename_stmt(&mut self, s: &Stmt) -> Stmt {
            match s {
                Stmt::Let { name, is_mut, ty, init, span } => {
                    let init2 = self.rename_expr(init);
                    let fresh = self.bind_fresh(name);
                    Stmt::Let {
                        name: fresh,
                        is_mut: *is_mut,
                        ty: ty.clone(),
                        init: init2,
                        span: *span,
                    }
                }
                Stmt::Assign { target, value, span } => Stmt::Assign {
                    target: self.rename_lvalue(target),
                    value: self.rename_expr(value),
                    span: *span,
                },
                Stmt::Return { value, span } => Stmt::Return {
                    value: value.as_ref().map(|v| self.rename_expr(v)),
                    span: *span,
                },
                Stmt::If { cond, then_blk, else_blk, span } => Stmt::If {
                    cond: self.rename_expr(cond),
                    then_blk: self.rename_block(then_blk),
                    else_blk: else_blk.as_ref().map(|eb| self.rename_block(eb)),
                    span: *span,
                },
                Stmt::IfLet { pat, scrutinee, then_blk, else_blk, span } => {
                    let scrut2 = self.rename_expr(scrutinee);
                    self.scopes.push(BTreeMap::new());
                    let pat2 = self.rename_pat(pat);
                    let then2 = self.rename_block(then_blk);
                    self.scopes.pop();
                    let else2 = else_blk.as_ref().map(|eb| self.rename_block(eb));
                    Stmt::IfLet {
                        pat: pat2,
                        scrutinee: scrut2,
                        then_blk: then2,
                        else_blk: else2,
                        span: *span,
                    }
                }
                Stmt::While { label, cond, invariants, decreases, body, span } => Stmt::While {
                    label: label.clone(),
                    cond: self.rename_expr(cond),
                    invariants: invariants.iter().map(|e| self.rename_expr(e)).collect(),
                    decreases: decreases.as_ref().map(|e| self.rename_expr(e)),
                    body: self.rename_block(body),
                    span: *span,
                },
                Stmt::ForRange { label, var, lo, hi, invariants, body, span } => {
                    let lo2 = self.rename_expr(lo);
                    let hi2 = self.rename_expr(hi);
                    self.scopes.push(BTreeMap::new());
                    let v2 = self.bind_fresh(var);
                    let invs2 = invariants.iter().map(|e| self.rename_expr(e)).collect();
                    let b2 = self.rename_block(body);
                    self.scopes.pop();
                    Stmt::ForRange {
                        label: label.clone(),
                        var: v2,
                        lo: lo2,
                        hi: hi2,
                        invariants: invs2,
                        body: b2,
                        span: *span,
                    }
                }
                Stmt::Provide { effects, effect_spans, body, span } => Stmt::Provide {
                    effects: effects.clone(),
                    effect_spans: effect_spans.clone(),
                    body: self.rename_block(body),
                    span: *span,
                },
                Stmt::Check { cond, span } => Stmt::Check {
                    cond: self.rename_expr(cond),
                    span: *span,
                },
                Stmt::Assert { pred, witnesses, span } => Stmt::Assert {
                    pred: self.rename_expr(pred),
                    witnesses: witnesses.iter().map(|w| self.rename_expr(w)).collect(),
                    span: *span,
                },
                Stmt::Witness { exprs, span } => Stmt::Witness {
                    exprs: exprs.iter().map(|w| self.rename_expr(w)).collect(),
                    span: *span,
                },
                Stmt::UseLemma { name, args, span } => Stmt::UseLemma {
                    name: name.clone(),
                    args: args.iter().map(|e| self.rename_expr(e)).collect(),
                    span: *span,
                },
                Stmt::Expr { expr, span } => Stmt::Expr {
                    expr: self.rename_expr(expr),
                    span: *span,
                },
                other => other.clone(),
            }
        }
        fn rename_expr(&mut self, e: &Expr) -> Expr {
            self.rename_expr_mut(e)
        }
        fn rename_expr_mut(&mut self, e: &Expr) -> Expr {
            let kind = match &e.kind {
                ExprKind::Var(n) => ExprKind::Var(self.lookup(n)),
                ExprKind::Binary { op, lhs, rhs } => ExprKind::Binary {
                    op: *op,
                    lhs: Box::new(self.rename_expr_mut(lhs)),
                    rhs: Box::new(self.rename_expr_mut(rhs)),
                },
                ExprKind::Not(inner) => ExprKind::Not(Box::new(self.rename_expr_mut(inner))),
                ExprKind::Neg(inner) => ExprKind::Neg(Box::new(self.rename_expr_mut(inner))),
                ExprKind::Cast { expr, ty } => ExprKind::Cast {
                    expr: Box::new(self.rename_expr_mut(expr)),
                    ty: ty.clone(),
                },
                ExprKind::Field { base, field } => ExprKind::Field {
                    base: Box::new(self.rename_expr_mut(base)),
                    field: field.clone(),
                },
                ExprKind::Index { base, index } => ExprKind::Index {
                    base: Box::new(self.rename_expr_mut(base)),
                    index: Box::new(self.rename_expr_mut(index)),
                },
                ExprKind::SliceRange { base, lo, hi } => ExprKind::SliceRange {
                    base: Box::new(self.rename_expr_mut(base)),
                    lo: Box::new(self.rename_expr_mut(lo)),
                    hi: Box::new(self.rename_expr_mut(hi)),
                },
                ExprKind::Call { callee, type_args, args } => {
                    if callee == "old" && args.len() == 1 {
                        // `old(p)` / `old(p.a)` / `old(s.buf)` always refers to the function's entry parameter,
                        // while any index expression in `old(b[i])` / `old(s.buf[i])` still refers to the current scope!
                        let renamed_arg = match &args[0].expr.kind {
                            ExprKind::Index { base, index } => CallArg {
                                mode: args[0].mode,
                                expr: Expr {
                                    kind: ExprKind::Index {
                                        base: base.clone(),
                                        index: Box::new(self.rename_expr_mut(index)),
                                    },
                                    span: args[0].expr.span,
                                },
                                span: args[0].span,
                            },
                            _ => args[0].clone(),
                        };
                        ExprKind::Call {
                            callee: callee.clone(),
                            type_args: type_args.clone(),
                            args: vec![renamed_arg],
                        }
                    } else {
                        ExprKind::Call {
                            callee: callee.clone(),
                            type_args: type_args.clone(),
                            args: args
                                .iter()
                                .map(|a| CallArg {
                                    mode: a.mode,
                                    expr: self.rename_expr_mut(&a.expr),
                                    span: a.span,
                                })
                                .collect(),
                        }
                    }
                }
                ExprKind::MethodCall { receiver, method, type_args, args } => ExprKind::MethodCall {
                    receiver: Box::new(self.rename_expr_mut(receiver)),
                    method: method.clone(),
                    type_args: type_args.clone(),
                    args: args
                        .iter()
                        .map(|a| CallArg {
                            mode: a.mode,
                            expr: self.rename_expr_mut(&a.expr),
                            span: a.span,
                        })
                        .collect(),
                },
                ExprKind::Forall { var, lo, hi, inclusive, body } => {
                    let lo2 = self.rename_expr_mut(lo);
                    let hi2 = self.rename_expr_mut(hi);
                    self.scopes.push(BTreeMap::new());
                    if let Some(sc) = self.scopes.last_mut() {
                        sc.insert(var.clone(), var.clone());
                    }
                    let body2 = self.rename_expr_mut(body);
                    self.scopes.pop();
                    ExprKind::Forall {
                        var: var.clone(),
                        lo: Box::new(lo2),
                        hi: Box::new(hi2),
                        inclusive: *inclusive,
                        body: Box::new(body2),
                    }
                }
                ExprKind::Exists { var, lo, hi, inclusive, body } => {
                    let lo2 = self.rename_expr_mut(lo);
                    let hi2 = self.rename_expr_mut(hi);
                    self.scopes.push(BTreeMap::new());
                    if let Some(sc) = self.scopes.last_mut() {
                        sc.insert(var.clone(), var.clone());
                    }
                    let body2 = self.rename_expr_mut(body);
                    self.scopes.pop();
                    ExprKind::Exists {
                        var: var.clone(),
                        lo: Box::new(lo2),
                        hi: Box::new(hi2),
                        inclusive: *inclusive,
                        body: Box::new(body2),
                    }
                }
                ExprKind::If { cond, then_blk, else_blk } => ExprKind::If {
                    cond: Box::new(self.rename_expr_mut(cond)),
                    then_blk: self.rename_block(then_blk),
                    else_blk: else_blk.as_ref().map(|eb| self.rename_block(eb)),
                },
                ExprKind::IfLet { pat, scrutinee, then_blk, else_blk } => {
                    let scrut2 = self.rename_expr_mut(scrutinee);
                    self.scopes.push(BTreeMap::new());
                    let pat2 = self.rename_pat(pat);
                    let then2 = self.rename_block(then_blk);
                    self.scopes.pop();
                    let else2 = else_blk.as_ref().map(|eb| self.rename_block(eb));
                    ExprKind::IfLet {
                        pat: pat2,
                        scrutinee: Box::new(scrut2),
                        then_blk: then2,
                        else_blk: else2,
                    }
                }
                ExprKind::Match { scrutinee, arms } => {
                    let scrut2 = self.rename_expr_mut(scrutinee);
                    let mut arms2 = Vec::with_capacity(arms.len());
                    for arm in arms {
                        self.scopes.push(BTreeMap::new());
                        let pat2 = self.rename_pat(&arm.pat);
                        let guard2 = arm.guard.as_ref().map(|g| self.rename_expr_mut(g));
                        let body2 = self.rename_expr_mut(&arm.body);
                        self.scopes.pop();
                        arms2.push(MatchArm { pat: pat2, guard: guard2, body: body2, span: arm.span });
                    }
                    ExprKind::Match { scrutinee: Box::new(scrut2), arms: arms2 }
                }
                ExprKind::EnumLit { enum_name, type_args, variant, payloads } => ExprKind::EnumLit {
                    enum_name: enum_name.clone(),
                    type_args: type_args.clone(),
                    variant: variant.clone(),
                    payloads: payloads.iter().map(|p| self.rename_expr_mut(p)).collect(),
                },
                ExprKind::StructLit { name, type_args, fields } => ExprKind::StructLit {
                    name: name.clone(),
                    type_args: type_args.clone(),
                    fields: fields.iter().map(|(fnm, fe)| (fnm.clone(), self.rename_expr_mut(fe))).collect(),
                },
                ExprKind::ArrayLit(es) => ExprKind::ArrayLit(es.iter().map(|x| self.rename_expr_mut(x)).collect()),
                ExprKind::ArrayRepeat { val, len } => {
                    ExprKind::ArrayRepeat { val: Box::new(self.rename_expr_mut(val)), len: *len }
                }
                ExprKind::Block(inner) => ExprKind::Block(self.rename_block(inner)),
                other => other.clone(),
            };
            Expr { kind, span: e.span }
        }
    }

    let mut base = BTreeMap::new();
    for p in params {
        base.insert(p.name.clone(), p.name.clone());
    }
    let mut r = Renamer { scopes: vec![base], next_id: 0 };
    r.rename_block(blk)
}

/// Upgrade 2A: ANF desugaring pass for nested PURE function/method calls inside expressions.
///
/// Transforms `f(g(x))` -> `let __pc_0: T = g(x); f(__pc_0)` in strict left-to-right evaluation
/// order, and splits short-circuit `if a && b` / `if a || b` when `b` contains a pure call so `a`
/// guards `b`'s preconditions & bounds.
///
/// CRITICAL SOUNDNESS INVARIANT (P1.3): NEVER hoists any call with `inout` parameters, `inout`
/// arguments, `inout self`, or non-empty effects — those remain embedded so
/// `reject_nested_or_unsupported_calls` rejects them cleanly!
pub(super) fn desugar_nested_pure_calls(
    blk: &Block,
    params: &[Param],
    all_fns: &BTreeMap<String, &FnDecl>,
    structs: &BTreeMap<String, &StructDecl>,
    enums: &BTreeMap<String, &EnumDecl>,
    methods: &BTreeMap<(String, String), &FnDecl>,
) -> Block {
    struct Hoister<'a> {
        all_fns: &'a BTreeMap<String, &'a FnDecl>,
        structs: &'a BTreeMap<String, &'a StructDecl>,
        enums: &'a BTreeMap<String, &'a EnumDecl>,
        methods: &'a BTreeMap<(String, String), &'a FnDecl>,
        var_struct_tys: BTreeMap<String, String>,
        next_id: usize,
    }

    impl<'a> Hoister<'a> {
        fn fresh_tmp(&mut self) -> String {
            let id = self.next_id;
            self.next_id += 1;
            format!("__pc_{id}")
        }

        fn pure_fn_ret_ty(&self, callee: &str, args: &[CallArg]) -> Option<Option<TypeExpr>> {
            let cf = *self.all_fns.get(callee)?;
            if !cf.effects.is_empty() {
                return None;
            }
            if cf.params.iter().any(|p| p.mode == ParamMode::Inout)
                || args.iter().any(|a| a.mode == ArgMode::Inout)
            {
                return None;
            }
            if IntType::from_type_expr(&cf.ret_ty).is_some()
                || resolve_enum_schema(&cf.ret_ty, self.enums, self.structs).is_some()
                || ret_leaves(&cf.ret_ty, self.structs).is_some()
            {
                Some(Some(cf.ret_ty.clone()))
            } else if matches!(&cf.ret_ty, TypeExpr::Named(n) if cf.type_params.iter().any(|tp| tp == n)) {
                Some(None)
            } else {
                None
            }
        }

        fn resolve_struct_ty(&self, expr: &Expr) -> Option<String> {
            let (root, path) = extract_field_path(expr)?;
            let root_st = self.var_struct_tys.get(&root)?;
            if path.is_empty() {
                return Some(root_st.clone());
            }
            match resolve_field_path_type(root_st, &path, self.structs)? {
                ResolvedFieldKind::Struct(sub) => Some(sub),
                _ => None,
            }
        }

        fn pure_method_ret_ty(&self, receiver: &Expr, method: &str, args: &[CallArg]) -> Option<TypeExpr> {
            let st_name = self.resolve_struct_ty(receiver)?;
            let mf = *self.methods.get(&(st_name, method.to_string()))?;
            if !mf.effects.is_empty() {
                return None;
            }
            if mf.params.iter().any(|p| p.mode == ParamMode::Inout)
                || args.iter().any(|a| a.mode == ArgMode::Inout)
            {
                return None;
            }
            if IntType::from_type_expr(&mf.ret_ty).is_some()
                || resolve_enum_schema(&mf.ret_ty, self.enums, self.structs).is_some()
                || ret_leaves(&mf.ret_ty, self.structs).is_some()
            {
                Some(mf.ret_ty.clone())
            } else {
                None
            }
        }

        fn contains_hoistable_pure_call(&self, expr: &Expr) -> bool {
            match &expr.kind {
                ExprKind::Call { callee, args, .. } => {
                    self.pure_fn_ret_ty(callee, args).is_some()
                        || args.iter().any(|a| self.contains_hoistable_pure_call(&a.expr))
                }
                ExprKind::MethodCall { receiver, method, args, .. } => {
                    self.pure_method_ret_ty(receiver, method, args).is_some()
                        || self.contains_hoistable_pure_call(receiver)
                        || args.iter().any(|a| self.contains_hoistable_pure_call(&a.expr))
                }
                ExprKind::Binary { lhs, rhs, .. } => {
                    self.contains_hoistable_pure_call(lhs) || self.contains_hoistable_pure_call(rhs)
                }
                ExprKind::Not(e)
                | ExprKind::Neg(e)
                | ExprKind::Deref(e)
                | ExprKind::Cast { expr: e, .. }
                | ExprKind::Field { base: e, .. } => self.contains_hoistable_pure_call(e),
                ExprKind::Index { base, index } => {
                    self.contains_hoistable_pure_call(base) || self.contains_hoistable_pure_call(index)
                }
                ExprKind::StructLit { fields, .. } => {
                    fields.iter().any(|(_, fe)| self.contains_hoistable_pure_call(fe))
                }
                ExprKind::ArrayLit(es) => es.iter().any(|x| self.contains_hoistable_pure_call(x)),
                ExprKind::ArrayRepeat { val, .. } => self.contains_hoistable_pure_call(val),
                _ => false,
            }
        }

        fn hoist_subexpr(&mut self, expr: &Expr, prefix: &mut Vec<Stmt>) -> Expr {
            match &expr.kind {
                ExprKind::Call { callee, type_args, args } => {
                    let new_args: Vec<CallArg> = args
                        .iter()
                        .map(|a| CallArg {
                            mode: a.mode,
                            expr: if a.mode == ArgMode::Inout {
                                a.expr.clone()
                            } else {
                                self.hoist_subexpr(&a.expr, prefix)
                            },
                            span: a.span,
                        })
                        .collect();
                    let rebuilt = Expr {
                        kind: ExprKind::Call {
                            callee: callee.clone(),
                            type_args: type_args.clone(),
                            args: new_args.clone(),
                        },
                        span: expr.span,
                    };
                    if let Some(rty_opt) = self.pure_fn_ret_ty(callee, &new_args) {
                        let tmp = self.fresh_tmp();
                        self.track_let_struct(&tmp, &rty_opt, &rebuilt);
                        prefix.push(Stmt::Let {
                            name: tmp.clone(),
                            is_mut: false,
                            ty: rty_opt,
                            init: rebuilt,
                            span: expr.span,
                        });
                        Expr { kind: ExprKind::Var(tmp), span: expr.span }
                    } else {
                        rebuilt
                    }
                }
                ExprKind::MethodCall { receiver, method, type_args, args } => {
                    let new_recv = self.hoist_subexpr(receiver, prefix);
                    let new_args: Vec<CallArg> = args
                        .iter()
                        .map(|a| CallArg {
                            mode: a.mode,
                            expr: if a.mode == ArgMode::Inout {
                                a.expr.clone()
                            } else {
                                self.hoist_subexpr(&a.expr, prefix)
                            },
                            span: a.span,
                        })
                        .collect();
                    let rebuilt = Expr {
                        kind: ExprKind::MethodCall {
                            receiver: Box::new(new_recv.clone()),
                            method: method.clone(),
                            type_args: type_args.clone(),
                            args: new_args.clone(),
                        },
                        span: expr.span,
                    };
                    if let Some(rty) = self.pure_method_ret_ty(&new_recv, method, &new_args) {
                        let tmp = self.fresh_tmp();
                        self.track_let_struct(&tmp, &Some(rty.clone()), &rebuilt);
                        prefix.push(Stmt::Let {
                            name: tmp.clone(),
                            is_mut: false,
                            ty: Some(rty),
                            init: rebuilt,
                            span: expr.span,
                        });
                        Expr { kind: ExprKind::Var(tmp), span: expr.span }
                    } else {
                        rebuilt
                    }
                }
                ExprKind::Binary { op, lhs, rhs } => {
                    let l2 = self.hoist_subexpr(lhs, prefix);
                    // Preserve short-circuit evaluation for `&&` / `||`: do not eagerly hoist RHS.
                    let r2 = if matches!(op, BinOp::And | BinOp::Or) {
                        (**rhs).clone()
                    } else {
                        self.hoist_subexpr(rhs, prefix)
                    };
                    Expr {
                        kind: ExprKind::Binary {
                            op: *op,
                            lhs: Box::new(l2),
                            rhs: Box::new(r2),
                        },
                        span: expr.span,
                    }
                }
                ExprKind::Not(e) => Expr {
                    kind: ExprKind::Not(Box::new(self.hoist_subexpr(e, prefix))),
                    span: expr.span,
                },
                ExprKind::Neg(e) => Expr {
                    kind: ExprKind::Neg(Box::new(self.hoist_subexpr(e, prefix))),
                    span: expr.span,
                },
                ExprKind::Deref(e) => Expr {
                    kind: ExprKind::Deref(Box::new(self.hoist_subexpr(e, prefix))),
                    span: expr.span,
                },
                ExprKind::Cast { expr: e, ty } => Expr {
                    kind: ExprKind::Cast {
                        expr: Box::new(self.hoist_subexpr(e, prefix)),
                        ty: ty.clone(),
                    },
                    span: expr.span,
                },
                ExprKind::Field { base, field } => Expr {
                    kind: ExprKind::Field {
                        base: Box::new(self.hoist_subexpr(base, prefix)),
                        field: field.clone(),
                    },
                    span: expr.span,
                },
                ExprKind::Index { base, index } => Expr {
                    kind: ExprKind::Index {
                        base: Box::new(self.hoist_subexpr(base, prefix)),
                        index: Box::new(self.hoist_subexpr(index, prefix)),
                    },
                    span: expr.span,
                },
                ExprKind::StructLit { name, type_args, fields } => {
                    let nf = fields
                        .iter()
                        .map(|(fnm, fe)| (fnm.clone(), self.hoist_subexpr(fe, prefix)))
                        .collect();
                    Expr {
                        kind: ExprKind::StructLit { name: name.clone(), type_args: type_args.clone(), fields: nf },
                        span: expr.span,
                    }
                }
                ExprKind::EnumLit { enum_name, type_args, variant, payloads } => {
                    let np = payloads.iter().map(|pe| self.hoist_subexpr(pe, prefix)).collect();
                    Expr {
                        kind: ExprKind::EnumLit {
                            enum_name: enum_name.clone(),
                            type_args: type_args.clone(),
                            variant: variant.clone(),
                            payloads: np,
                        },
                        span: expr.span,
                    }
                }
                ExprKind::ArrayLit(es) => Expr {
                    kind: ExprKind::ArrayLit(es.iter().map(|x| self.hoist_subexpr(x, prefix)).collect()),
                    span: expr.span,
                },
                ExprKind::ArrayRepeat { val, len } => Expr {
                    kind: ExprKind::ArrayRepeat { val: Box::new(self.hoist_subexpr(val, prefix)), len: *len },
                    span: expr.span,
                },
                _ => expr.clone(),
            }
        }

        fn desugar_arm_body(&mut self, body: &Expr) -> Expr {
            match &body.kind {
                ExprKind::Block(inner) => Expr {
                    kind: ExprKind::Block(self.desugar_block(inner)),
                    span: body.span,
                },
                _ => {
                    let mut prefix = Vec::new();
                    let b2 = self.hoist_top_expr(body, &mut prefix);
                    if prefix.is_empty() {
                        b2
                    } else {
                        Expr {
                            kind: ExprKind::Block(Block {
                                stmts: prefix,
                                tail: Some(Box::new(b2)),
                                span: body.span,
                            }),
                            span: body.span,
                        }
                    }
                }
            }
        }

        /// Hoist pure calls inside the arguments of a top-level call / method call, keeping the
        /// outer call itself intact at top-level statement / `let` / assign / `return` position.
        fn hoist_top_expr(&mut self, expr: &Expr, prefix: &mut Vec<Stmt>) -> Expr {
            match &expr.kind {
                ExprKind::Match { scrutinee, arms } => {
                    let s2 = self.hoist_subexpr(scrutinee, prefix);
                    let arms2 = arms
                        .iter()
                        .map(|arm| MatchArm {
                            pat: arm.pat.clone(),
                            guard: arm.guard.clone(),
                            body: self.desugar_arm_body(&arm.body),
                            span: arm.span,
                        })
                        .collect();
                    Expr {
                        kind: ExprKind::Match { scrutinee: Box::new(s2), arms: arms2 },
                        span: expr.span,
                    }
                }
                ExprKind::IfLet { pat, scrutinee, then_blk, else_blk } => {
                    let s2 = self.hoist_subexpr(scrutinee, prefix);
                    Expr {
                        kind: ExprKind::IfLet {
                            pat: pat.clone(),
                            scrutinee: Box::new(s2),
                            then_blk: self.desugar_block(then_blk),
                            else_blk: else_blk.as_ref().map(|eb| self.desugar_block(eb)),
                        },
                        span: expr.span,
                    }
                }
                ExprKind::If { cond, then_blk, else_blk } => {
                    let c2 = self.hoist_subexpr(cond, prefix);
                    Expr {
                        kind: ExprKind::If {
                            cond: Box::new(c2),
                            then_blk: self.desugar_block(then_blk),
                            else_blk: else_blk.as_ref().map(|eb| self.desugar_block(eb)),
                        },
                        span: expr.span,
                    }
                }
                ExprKind::Block(inner) => Expr {
                    kind: ExprKind::Block(self.desugar_block(inner)),
                    span: expr.span,
                },
                ExprKind::Call { callee, type_args, args } if self.all_fns.contains_key(callee) => {
                    let new_args = args
                        .iter()
                        .map(|a| CallArg {
                            mode: a.mode,
                            expr: if a.mode == ArgMode::Inout {
                                a.expr.clone()
                            } else {
                                self.hoist_subexpr(&a.expr, prefix)
                            },
                            span: a.span,
                        })
                        .collect();
                    Expr {
                        kind: ExprKind::Call {
                            callee: callee.clone(),
                            type_args: type_args.clone(),
                            args: new_args,
                        },
                        span: expr.span,
                    }
                }
                ExprKind::MethodCall { receiver, method, type_args, args }
                    if self.resolve_struct_ty(receiver).is_some_and(|st| self.methods.contains_key(&(st, method.clone()))) =>
                {
                    let new_args = args
                        .iter()
                        .map(|a| CallArg {
                            mode: a.mode,
                            expr: if a.mode == ArgMode::Inout {
                                a.expr.clone()
                            } else {
                                self.hoist_subexpr(&a.expr, prefix)
                            },
                            span: a.span,
                        })
                        .collect();
                    Expr {
                        kind: ExprKind::MethodCall {
                            receiver: receiver.clone(),
                            method: method.clone(),
                            type_args: type_args.clone(),
                            args: new_args,
                        },
                        span: expr.span,
                    }
                }
                _ => self.hoist_subexpr(expr, prefix),
            }
        }

        fn desugar_if_stmt(
            &mut self,
            cond: &Expr,
            then_blk: &Block,
            else_blk: Option<&Block>,
            span: Span,
            out: &mut Vec<Stmt>,
        ) {
            if let ExprKind::Binary { op: BinOp::And, lhs, rhs } = &cond.kind {
                if self.contains_hoistable_pure_call(rhs) {
                    let mut inner_stmts = Vec::new();
                    self.desugar_if_stmt(rhs, then_blk, else_blk, span, &mut inner_stmts);
                    let inner_then = Block { stmts: inner_stmts, tail: None, span };
                    self.desugar_if_stmt(lhs, &inner_then, else_blk, span, out);
                    return;
                }
            }
            if let ExprKind::Binary { op: BinOp::Or, lhs, rhs } = &cond.kind {
                if self.contains_hoistable_pure_call(rhs) {
                    let mut inner_stmts = Vec::new();
                    self.desugar_if_stmt(rhs, then_blk, else_blk, span, &mut inner_stmts);
                    let inner_else = Block { stmts: inner_stmts, tail: None, span };
                    self.desugar_if_stmt(lhs, then_blk, Some(&inner_else), span, out);
                    return;
                }
            }
            let c2 = self.hoist_subexpr(cond, out);
            let tb2 = self.desugar_block(then_blk);
            let eb2 = else_blk.map(|eb| self.desugar_block(eb));
            out.push(Stmt::If {
                cond: c2,
                then_blk: tb2,
                else_blk: eb2,
                span,
            });
        }

        fn track_let_struct(&mut self, name: &str, ty: &Option<TypeExpr>, init: &Expr) {
            if let Some(st) = let_struct_ty(ty, init, self.structs, self.all_fns, self.methods, &self.var_struct_tys) {
                self.var_struct_tys.insert(name.to_string(), st);
            }
        }

        fn desugar_block(&mut self, b: &Block) -> Block {
            let mut out = Vec::with_capacity(b.stmts.len());
            for s in &b.stmts {
                match s {
                    Stmt::Let { name, is_mut, ty, init, span } => {
                        self.track_let_struct(name, ty, init);
                        let init2 = self.hoist_top_expr(init, &mut out);
                        out.push(Stmt::Let {
                            name: name.clone(),
                            is_mut: *is_mut,
                            ty: ty.clone(),
                            init: init2,
                            span: *span,
                        });
                    }
                    Stmt::Assign { target, value, span } => {
                        let (t2, v2) = match target {
                            LValue::Var(_, _) | LValue::Field { .. } => {
                                (target.clone(), self.hoist_top_expr(value, &mut out))
                            }
                            LValue::Index { base, index, span: is } => {
                                let i2 = self.hoist_subexpr(index, &mut out);
                                let v2 = self.hoist_subexpr(value, &mut out);
                                (LValue::Index { base: base.clone(), index: Box::new(i2), span: *is }, v2)
                            }
                            LValue::FieldIndex { base, field, index, span: is } => {
                                let i2 = self.hoist_subexpr(index, &mut out);
                                let v2 = self.hoist_subexpr(value, &mut out);
                                (
                                    LValue::FieldIndex {
                                        base: base.clone(),
                                        field: field.clone(),
                                        index: Box::new(i2),
                                        span: *is,
                                    },
                                    v2,
                                )
                            }
                            LValue::Place(p, ps) => {
                                if extract_field_path(p).is_some() {
                                    (LValue::Place(p.clone(), *ps), self.hoist_top_expr(value, &mut out))
                                } else {
                                    let p2 = self.hoist_subexpr(p, &mut out);
                                    let v2 = self.hoist_subexpr(value, &mut out);
                                    (LValue::Place(Box::new(p2), *ps), v2)
                                }
                            }
                        };
                        out.push(Stmt::Assign { target: t2, value: v2, span: *span });
                    }
                    Stmt::Return { value, span } => {
                        let v2 = value.as_ref().map(|v| self.hoist_top_expr(v, &mut out));
                        out.push(Stmt::Return { value: v2, span: *span });
                    }
                    Stmt::If { cond, then_blk, else_blk, span } => {
                        self.desugar_if_stmt(cond, then_blk, else_blk.as_ref(), *span, &mut out);
                    }
                    Stmt::IfLet { pat, scrutinee, then_blk, else_blk, span } => {
                        let s2 = self.hoist_subexpr(scrutinee, &mut out);
                        out.push(Stmt::IfLet {
                            pat: pat.clone(),
                            scrutinee: s2,
                            then_blk: self.desugar_block(then_blk),
                            else_blk: else_blk.as_ref().map(|eb| self.desugar_block(eb)),
                            span: *span,
                        });
                    }
                    Stmt::While { label, cond, invariants, decreases, body, span } => {
                        out.push(Stmt::While {
                            label: label.clone(),
                            cond: cond.clone(),
                            invariants: invariants.clone(),
                            decreases: decreases.clone(),
                            body: self.desugar_block(body),
                            span: *span,
                        });
                    }
                    Stmt::ForRange { label, var, lo, hi, invariants, body, span } => {
                        let lo2 = self.hoist_subexpr(lo, &mut out);
                        let hi2 = self.hoist_subexpr(hi, &mut out);
                        out.push(Stmt::ForRange {
                            label: label.clone(),
                            var: var.clone(),
                            lo: lo2,
                            hi: hi2,
                            invariants: invariants.clone(),
                            body: self.desugar_block(body),
                            span: *span,
                        });
                    }
                    Stmt::Provide { effects, effect_spans, body, span } => {
                        out.push(Stmt::Provide {
                            effects: effects.clone(),
                            effect_spans: effect_spans.clone(),
                            body: self.desugar_block(body),
                            span: *span,
                        });
                    }
                    Stmt::Expr { expr, span } => match &expr.kind {
                        ExprKind::If { cond, then_blk, else_blk } => {
                            self.desugar_if_stmt(cond, then_blk, else_blk.as_ref(), *span, &mut out);
                        }
                        ExprKind::Block(inner) => {
                            out.push(Stmt::Expr {
                                expr: Expr { kind: ExprKind::Block(self.desugar_block(inner)), span: expr.span },
                                span: *span,
                            });
                        }
                        _ => {
                            let e2 = self.hoist_top_expr(expr, &mut out);
                            out.push(Stmt::Expr { expr: e2, span: *span });
                        }
                    },
                    other => out.push(other.clone()),
                }
            }
            let tail = b.tail.as_ref().map(|t| match &t.kind {
                ExprKind::If { cond, then_blk, else_blk } => {
                    if let ExprKind::Binary { op: BinOp::And, lhs, rhs } = &cond.kind {
                        if self.contains_hoistable_pure_call(rhs) {
                            let inner_if = Expr {
                                kind: ExprKind::If {
                                    cond: rhs.clone(),
                                    then_blk: then_blk.clone(),
                                    else_blk: else_blk.clone(),
                                },
                                span: t.span,
                            };
                            let outer = Expr {
                                kind: ExprKind::If {
                                    cond: lhs.clone(),
                                    then_blk: Block { stmts: Vec::new(), tail: Some(Box::new(inner_if)), span: t.span },
                                    else_blk: else_blk.clone(),
                                },
                                span: t.span,
                            };
                            return Box::new(self.desugar_tail_expr(&outer, &mut out));
                        }
                    }
                    Box::new(self.desugar_tail_expr(t, &mut out))
                }
                ExprKind::Block(inner) => Box::new(Expr {
                    kind: ExprKind::Block(self.desugar_block(inner)),
                    span: t.span,
                }),
                _ => Box::new(self.hoist_top_expr(t, &mut out)),
            });
            Block { stmts: out, tail, span: b.span }
        }

        fn desugar_tail_expr(&mut self, t: &Expr, out: &mut Vec<Stmt>) -> Expr {
            match &t.kind {
                ExprKind::If { cond, then_blk, else_blk } => {
                    let c2 = self.hoist_subexpr(cond, out);
                    Expr {
                        kind: ExprKind::If {
                            cond: Box::new(c2),
                            then_blk: self.desugar_block(then_blk),
                            else_blk: else_blk.as_ref().map(|eb| self.desugar_block(eb)),
                        },
                        span: t.span,
                    }
                }
                _ => self.hoist_top_expr(t, out),
            }
        }
    }

    let mut var_struct_tys = BTreeMap::new();
    for p in params {
        if let TypeExpr::Named(st) = &p.ty {
            if structs.contains_key(st) {
                var_struct_tys.insert(p.name.clone(), st.clone());
            }
        }
    }
    let mut h = Hoister { all_fns, structs, enums, methods, var_struct_tys, next_id: 0 };
    h.desugar_block(blk)
}
