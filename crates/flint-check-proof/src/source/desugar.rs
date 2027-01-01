//! Alpha-renaming of shadowed local bindings and pure-call ANF desugaring.

use std::collections::BTreeMap;

use super::ast::{
    AstArg, AstBlock, AstExpr, AstMatchArm, AstPat, AstStmt, FnContract, ParamKind, ParsedStruct,
    ResolvedFieldKind, RetTy, extract_ast_field_chain, resolve_field_path_type,
};

pub(super) struct AlphaRenamer { scopes: Vec<BTreeMap<String, String>>, next_id: usize }

impl AlphaRenamer {
    pub(super) fn new(params: &[(String, ParamKind, bool)]) -> Self {
        let mut root = BTreeMap::new();
        for (pn, _, _) in params { root.insert(pn.clone(), pn.clone()); }
        Self { scopes: vec![root], next_id: 0 }
    }
    fn lookup(&self, name: &str) -> String {
        for sc in self.scopes.iter().rev() { if let Some(m) = sc.get(name) { return m.clone(); } }
        name.to_string()
    }
    fn bind_fresh(&mut self, name: &str) -> String {
        let id = self.next_id; self.next_id += 1;
        let fresh = format!("{name}__let_{id}");
        if let Some(sc) = self.scopes.last_mut() { sc.insert(name.to_string(), fresh.clone()); }
        fresh
    }
    pub(super) fn rename_block(&mut self, b: &AstBlock) -> AstBlock {
        self.scopes.push(BTreeMap::new());
        let stmts = b.stmts.iter().map(|s| self.rename_stmt(s)).collect();
        let tail = b.tail.as_ref().map(|t| Box::new(self.rename_expr(t)));
        self.scopes.pop();
        AstBlock { stmts, tail }
    }
    fn rename_pat(&mut self, pat: &AstPat) -> AstPat {
        match pat {
            AstPat::Bind(n) => AstPat::Bind(self.bind_fresh(n)),
            AstPat::Variant { enum_name, variant, binds } => AstPat::Variant {
                enum_name: enum_name.clone(),
                variant: variant.clone(),
                binds: binds.iter().map(|b| self.rename_pat(b)).collect(),
            },
            AstPat::Int(v) => AstPat::Int(v.clone()),
            AstPat::Bool(b) => AstPat::Bool(*b),
            AstPat::Wildcard => AstPat::Wildcard,
        }
    }
    fn rename_stmt(&mut self, s: &AstStmt) -> AstStmt {
        match s {
            AstStmt::Let { name, ty, init } => {
                let init2 = self.rename_expr(init);
                let fresh = self.bind_fresh(name);
                AstStmt::Let { name: fresh, ty: ty.clone(), init: init2 }
            }
            AstStmt::AssignVar { name, val } => AstStmt::AssignVar { name: self.lookup(name), val: self.rename_expr(val) },
            AstStmt::AssignField { base, path, val } => AstStmt::AssignField { base: self.lookup(base), path: path.clone(), val: self.rename_expr(val) },
            AstStmt::AssignIdx { arr, idx, val } => AstStmt::AssignIdx { arr: self.lookup(arr), idx: self.rename_expr(idx), val: self.rename_expr(val) },
            AstStmt::AssignFieldIdx { base, path, idx, val } => AstStmt::AssignFieldIdx { base: self.lookup(base), path: path.clone(), idx: self.rename_expr(idx), val: self.rename_expr(val) },
            AstStmt::Return(v) => AstStmt::Return(v.as_ref().map(|x| self.rename_expr(x))),
            AstStmt::If { cond, then_b, else_b } => AstStmt::If {
                cond: self.rename_expr(cond), then_b: self.rename_block(then_b), else_b: else_b.as_ref().map(|eb| self.rename_block(eb)),
            },
            AstStmt::IfLet { pat, scrutinee, then_b, else_b } => {
                let s2 = self.rename_expr(scrutinee);
                self.scopes.push(BTreeMap::new());
                let p2 = self.rename_pat(pat);
                let tb2 = self.rename_block(then_b);
                self.scopes.pop();
                let eb2 = else_b.as_ref().map(|eb| self.rename_block(eb));
                AstStmt::IfLet { pat: p2, scrutinee: s2, then_b: tb2, else_b: eb2 }
            }
            AstStmt::While { label, cond, invariants, decreases, body } => AstStmt::While {
                label: label.clone(),
                cond: self.rename_expr(cond),
                invariants: invariants.iter().map(|x| self.rename_expr(x)).collect(),
                decreases: decreases.as_ref().map(|x| self.rename_expr(x)),
                body: self.rename_block(body),
            },
            AstStmt::ForRange { label, var, lo, hi, invariants, body } => {
                let (lo2, hi2) = (self.rename_expr(lo), self.rename_expr(hi));
                self.scopes.push(BTreeMap::new());
                let v2 = self.bind_fresh(var);
                let invs2 = invariants.iter().map(|x| self.rename_expr(x)).collect();
                let b2 = self.rename_block(body);
                self.scopes.pop();
                AstStmt::ForRange { label: label.clone(), var: v2, lo: lo2, hi: hi2, invariants: invs2, body: b2 }
            }
            AstStmt::Break(l) => AstStmt::Break(l.clone()),
            AstStmt::Continue(l) => AstStmt::Continue(l.clone()),
            AstStmt::Check(c) => AstStmt::Check(self.rename_expr(c)),
            AstStmt::Assert { pred, witnesses } => AstStmt::Assert {
                pred: self.rename_expr(pred),
                witnesses: witnesses.iter().map(|w| self.rename_expr(w)).collect(),
            },
            AstStmt::Witness(ws) => AstStmt::Witness(ws.iter().map(|w| self.rename_expr(w)).collect()),
            AstStmt::UseLemma { name, args } => AstStmt::UseLemma { name: name.clone(), args: args.iter().map(|x| self.rename_expr(x)).collect() },
            AstStmt::Expr(e) => AstStmt::Expr(self.rename_expr(e)),
        }
    }
    fn rename_expr(&mut self, e: &AstExpr) -> AstExpr {
        match e {
            AstExpr::Int(_) | AstExpr::Byte(_) | AstExpr::Bool(_) | AstExpr::Old(_) | AstExpr::OldPath(..) => e.clone(),
            AstExpr::Var(n) => AstExpr::Var(self.lookup(n)),
            AstExpr::Field(b, f) => AstExpr::Field(Box::new(self.rename_expr(b)), f.clone()),
            AstExpr::Index(b, i) => AstExpr::Index(Box::new(self.rename_expr(b)), Box::new(self.rename_expr(i))),
            AstExpr::SliceRange(b, lo, hi) => AstExpr::SliceRange(Box::new(self.rename_expr(b)), Box::new(self.rename_expr(lo)), Box::new(self.rename_expr(hi))),
            AstExpr::Neg(x) => AstExpr::Neg(Box::new(self.rename_expr(x))),
            AstExpr::Not(x) => AstExpr::Not(Box::new(self.rename_expr(x))),
            AstExpr::Cast(x, t) => AstExpr::Cast(Box::new(self.rename_expr(x)), t.clone()),
            AstExpr::Bin(op, a, b) => AstExpr::Bin(*op, Box::new(self.rename_expr(a)), Box::new(self.rename_expr(b))),
            AstExpr::Cmp(op, a, b) => AstExpr::Cmp(*op, Box::new(self.rename_expr(a)), Box::new(self.rename_expr(b))),
            AstExpr::Logic { is_and, a, b } => AstExpr::Logic { is_and: *is_and, a: Box::new(self.rename_expr(a)), b: Box::new(self.rename_expr(b)) },
            AstExpr::Implies(a, b) => AstExpr::Implies(Box::new(self.rename_expr(a)), Box::new(self.rename_expr(b))),
            AstExpr::Min(a, b) => AstExpr::Min(Box::new(self.rename_expr(a)), Box::new(self.rename_expr(b))),
            AstExpr::Max(a, b) => AstExpr::Max(Box::new(self.rename_expr(a)), Box::new(self.rename_expr(b))),
            AstExpr::Call { callee, type_args, args } => AstExpr::Call {
                callee: callee.clone(),
                type_args: type_args.clone(),
                args: args.iter().map(|a| AstArg { is_inout: a.is_inout, expr: self.rename_expr(&a.expr) }).collect(),
            },
            AstExpr::MethodCall { recv, method, args } => AstExpr::MethodCall {
                recv: Box::new(self.rename_expr(recv)),
                method: method.clone(),
                args: args.iter().map(|a| AstArg { is_inout: a.is_inout, expr: self.rename_expr(&a.expr) }).collect(),
            },
            AstExpr::StructLit { name, fields } => AstExpr::StructLit {
                name: name.clone(),
                fields: fields.iter().map(|(fnm, fe)| (fnm.clone(), self.rename_expr(fe))).collect(),
            },
            AstExpr::ArrayLit(es) => AstExpr::ArrayLit(es.iter().map(|x| self.rename_expr(x)).collect()),
            AstExpr::ArrayRepeat(v, n) => AstExpr::ArrayRepeat(Box::new(self.rename_expr(v)), *n),
            AstExpr::EnumLit { enum_name, variant, payloads } => AstExpr::EnumLit {
                enum_name: enum_name.clone(),
                variant: variant.clone(),
                payloads: payloads.iter().map(|p| self.rename_expr(p)).collect(),
            },
            AstExpr::Match { scrutinee, arms } => {
                let s2 = self.rename_expr(scrutinee);
                let mut arms2 = Vec::with_capacity(arms.len());
                for arm in arms {
                    self.scopes.push(BTreeMap::new());
                    let p2 = self.rename_pat(&arm.pat);
                    let g2 = arm.guard.as_ref().map(|g| self.rename_expr(g));
                    let b2 = self.rename_expr(&arm.body);
                    self.scopes.pop();
                    arms2.push(AstMatchArm { pat: p2, guard: g2, body: b2 });
                }
                AstExpr::Match { scrutinee: Box::new(s2), arms: arms2 }
            }
            AstExpr::IfLet { pat, scrutinee, then_b, else_b } => {
                let s2 = self.rename_expr(scrutinee);
                self.scopes.push(BTreeMap::new());
                let p2 = self.rename_pat(pat);
                let tb2 = self.rename_block(then_b);
                self.scopes.pop();
                let eb2 = else_b.as_ref().map(|eb| self.rename_block(eb));
                AstExpr::IfLet { pat: p2, scrutinee: Box::new(s2), then_b: tb2, else_b: eb2 }
            }
            AstExpr::Forall { var, lo, hi, inc, body } => {
                let (lo2, hi2) = (Box::new(self.rename_expr(lo)), Box::new(self.rename_expr(hi)));
                self.scopes.push(BTreeMap::new());
                if let Some(sc) = self.scopes.last_mut() { sc.insert(var.clone(), var.clone()); }
                let b2 = Box::new(self.rename_expr(body));
                self.scopes.pop();
                AstExpr::Forall { var: var.clone(), lo: lo2, hi: hi2, inc: *inc, body: b2 }
            }
            AstExpr::Exists { var, lo, hi, inc, body } => {
                let (lo2, hi2) = (Box::new(self.rename_expr(lo)), Box::new(self.rename_expr(hi)));
                self.scopes.push(BTreeMap::new());
                if let Some(sc) = self.scopes.last_mut() { sc.insert(var.clone(), var.clone()); }
                let b2 = Box::new(self.rename_expr(body));
                self.scopes.pop();
                AstExpr::Exists { var: var.clone(), lo: lo2, hi: hi2, inc: *inc, body: b2 }
            }
            AstExpr::If { cond, then_b, else_b } => AstExpr::If {
                cond: Box::new(self.rename_expr(cond)), then_b: self.rename_block(then_b), else_b: else_b.as_ref().map(|eb| self.rename_block(eb)),
            },
            AstExpr::Block(b) => AstExpr::Block(self.rename_block(b)),
        }
    }
}

/// Exact mirror of `vcg.rs::desugar_nested_pure_calls`: hoists pure non-`inout` calls/methods
/// out of sub-expressions into `let __pc_N = ...`, preserving `&&`/`||` short-circuiting.
pub(super) fn desugar_nested_pure_calls(
    blk: &AstBlock,
    params: &[(String, ParamKind, bool)],
    fn_contracts: &BTreeMap<String, FnContract>,
    structs: &BTreeMap<String, ParsedStruct>,
    methods: &BTreeMap<(String, String), FnContract>,
) -> AstBlock {
    struct Hoister<'a> {
        fn_contracts: &'a BTreeMap<String, FnContract>,
        structs: &'a BTreeMap<String, ParsedStruct>,
        methods: &'a BTreeMap<(String, String), FnContract>,
        var_struct_tys: BTreeMap<String, String>,
        next_id: usize,
    }
    impl<'a> Hoister<'a> {
        fn fresh_tmp(&mut self) -> String { let id = self.next_id; self.next_id += 1; format!("__pc_{id}") }
        fn pure_fn_ret_ty(&self, callee: &str, args: &[AstArg]) -> Option<ParamKind> {
            let cf = self.fn_contracts.get(callee)?;
            if cf.has_effects || cf.params.iter().any(|(_, _, io)| *io) || args.iter().any(|a| a.is_inout) { return None; }
            match &cf.ret_ty {
                RetTy::Scalar(it) => { let (lo, hi) = it.bounds(); Some(ParamKind::Scalar { ty: *it, lo, hi }) }
                RetTy::Enum(es) => Some(ParamKind::Enum(es.clone())),
                RetTy::Struct(st) => Some(ParamKind::Struct(st.clone())),
                RetTy::Array(n, et) => Some(ParamKind::Array(*n, *et)),
                RetTy::TypeParam(tp) => Some(ParamKind::TypeParam(tp.clone())),
                RetTy::Buf(_) | RetTy::OpaqueBuf(_) | RetTy::Void => None,
            }
        }
        fn resolve_struct_ty(&self, recv: &AstExpr) -> Option<String> {
            let (root, path) = extract_ast_field_chain(recv)?;
            let rst = self.var_struct_tys.get(&root)?;
            if path.is_empty() {
                return Some(rst.clone());
            }
            match resolve_field_path_type(rst, &path, self.structs)? {
                ResolvedFieldKind::Struct(sub) => Some(sub),
                _ => None,
            }
        }
        fn pure_method_ret_ty(&self, recv: &AstExpr, method: &str, args: &[AstArg]) -> Option<ParamKind> {
            let st = self.resolve_struct_ty(recv)?;
            let mf = self.methods.get(&(st, method.to_string()))?;
            if mf.has_effects || mf.params.iter().any(|(_, _, io)| *io) || args.iter().any(|a| a.is_inout) { return None; }
            match &mf.ret_ty {
                RetTy::Scalar(it) => { let (lo, hi) = it.bounds(); Some(ParamKind::Scalar { ty: *it, lo, hi }) }
                RetTy::Enum(es) => Some(ParamKind::Enum(es.clone())),
                RetTy::Struct(st) => Some(ParamKind::Struct(st.clone())),
                RetTy::Array(n, et) => Some(ParamKind::Array(*n, *et)),
                RetTy::TypeParam(tp) => Some(ParamKind::TypeParam(tp.clone())),
                RetTy::Buf(_) | RetTy::OpaqueBuf(_) | RetTy::Void => None,
            }
        }
        fn contains_hoistable(&self, e: &AstExpr) -> bool {
            match e {
                AstExpr::Call { callee, args, .. } => self.pure_fn_ret_ty(callee, args).is_some() || args.iter().any(|a| self.contains_hoistable(&a.expr)),
                AstExpr::MethodCall { recv, method, args } => self.pure_method_ret_ty(recv, method, args).is_some() || self.contains_hoistable(recv) || args.iter().any(|a| self.contains_hoistable(&a.expr)),
                AstExpr::Bin(_, a, b) | AstExpr::Cmp(_, a, b) | AstExpr::Logic { a, b, .. } | AstExpr::Min(a, b) | AstExpr::Max(a, b) => self.contains_hoistable(a) || self.contains_hoistable(b),
                AstExpr::Not(x) | AstExpr::Neg(x) | AstExpr::Cast(x, _) | AstExpr::Field(x, _) => self.contains_hoistable(x),
                AstExpr::Index(b, i) => self.contains_hoistable(b) || self.contains_hoistable(i),
                AstExpr::StructLit { fields, .. } => fields.iter().any(|(_, fe)| self.contains_hoistable(fe)),
                AstExpr::ArrayLit(es) => es.iter().any(|x| self.contains_hoistable(x)),
                AstExpr::ArrayRepeat(v, _) => self.contains_hoistable(v),
                _ => false,
            }
        }
        fn hoist_subexpr(&mut self, e: &AstExpr, prefix: &mut Vec<AstStmt>) -> AstExpr {
            match e {
                AstExpr::Call { callee, type_args, args } => {
                    let new_args: Vec<AstArg> = args.iter().map(|a| AstArg {
                        is_inout: a.is_inout,
                        expr: if a.is_inout { a.expr.clone() } else { self.hoist_subexpr(&a.expr, prefix) },
                    }).collect();
                    let rebuilt = AstExpr::Call { callee: callee.clone(), type_args: type_args.clone(), args: new_args.clone() };
                    if let Some(pk) = self.pure_fn_ret_ty(callee, &new_args) {
                        let tmp = self.fresh_tmp();
                        self.track_let_struct(&tmp, &Some(pk.clone()), &rebuilt);
                        prefix.push(AstStmt::Let { name: tmp.clone(), ty: Some(pk), init: rebuilt });
                        AstExpr::Var(tmp)
                    } else { rebuilt }
                }
                AstExpr::MethodCall { recv, method, args } => {
                    let nr = self.hoist_subexpr(recv, prefix);
                    let new_args: Vec<AstArg> = args.iter().map(|a| AstArg {
                        is_inout: a.is_inout,
                        expr: if a.is_inout { a.expr.clone() } else { self.hoist_subexpr(&a.expr, prefix) },
                    }).collect();
                    let rebuilt = AstExpr::MethodCall { recv: Box::new(nr.clone()), method: method.clone(), args: new_args.clone() };
                    if let Some(pk) = self.pure_method_ret_ty(&nr, method, &new_args) {
                        let tmp = self.fresh_tmp();
                        self.track_let_struct(&tmp, &Some(pk.clone()), &rebuilt);
                        prefix.push(AstStmt::Let { name: tmp.clone(), ty: Some(pk), init: rebuilt });
                        AstExpr::Var(tmp)
                    } else { rebuilt }
                }
                AstExpr::Logic { is_and, a, b } => AstExpr::Logic { is_and: *is_and, a: Box::new(self.hoist_subexpr(a, prefix)), b: b.clone() },
                AstExpr::Cmp(op, a, b) => AstExpr::Cmp(*op, Box::new(self.hoist_subexpr(a, prefix)), Box::new(self.hoist_subexpr(b, prefix))),
                AstExpr::Bin(op, a, b) => AstExpr::Bin(*op, Box::new(self.hoist_subexpr(a, prefix)), Box::new(self.hoist_subexpr(b, prefix))),
                AstExpr::Min(a, b) => AstExpr::Min(Box::new(self.hoist_subexpr(a, prefix)), Box::new(self.hoist_subexpr(b, prefix))),
                AstExpr::Max(a, b) => AstExpr::Max(Box::new(self.hoist_subexpr(a, prefix)), Box::new(self.hoist_subexpr(b, prefix))),
                AstExpr::Not(x) => AstExpr::Not(Box::new(self.hoist_subexpr(x, prefix))),
                AstExpr::Neg(x) => AstExpr::Neg(Box::new(self.hoist_subexpr(x, prefix))),
                AstExpr::Cast(x, t) => AstExpr::Cast(Box::new(self.hoist_subexpr(x, prefix)), t.clone()),
                AstExpr::Field(b, f) => AstExpr::Field(Box::new(self.hoist_subexpr(b, prefix)), f.clone()),
                AstExpr::Index(b, i) => AstExpr::Index(Box::new(self.hoist_subexpr(b, prefix)), Box::new(self.hoist_subexpr(i, prefix))),
                AstExpr::StructLit { name, fields } => AstExpr::StructLit {
                    name: name.clone(),
                    fields: fields.iter().map(|(fnm, fe)| (fnm.clone(), self.hoist_subexpr(fe, prefix))).collect(),
                },
                AstExpr::ArrayLit(es) => AstExpr::ArrayLit(es.iter().map(|x| self.hoist_subexpr(x, prefix)).collect()),
                AstExpr::ArrayRepeat(v, n) => AstExpr::ArrayRepeat(Box::new(self.hoist_subexpr(v, prefix)), *n),
                AstExpr::EnumLit { enum_name, variant, payloads } => AstExpr::EnumLit {
                    enum_name: enum_name.clone(),
                    variant: variant.clone(),
                    payloads: payloads.iter().map(|pe| self.hoist_subexpr(pe, prefix)).collect(),
                },
                _ => e.clone(),
            }
        }
        fn desugar_arm_body(&mut self, body: &AstExpr) -> AstExpr {
            match body {
                AstExpr::Block(inner) => AstExpr::Block(self.desugar_block(inner)),
                _ => {
                    let mut prefix = Vec::new();
                    let b2 = self.hoist_top(body, &mut prefix);
                    if prefix.is_empty() {
                        b2
                    } else {
                        AstExpr::Block(AstBlock { stmts: prefix, tail: Some(Box::new(b2)) })
                    }
                }
            }
        }
        fn hoist_top(&mut self, e: &AstExpr, prefix: &mut Vec<AstStmt>) -> AstExpr {
            match e {
                AstExpr::Match { scrutinee, arms } => {
                    let s2 = self.hoist_subexpr(scrutinee, prefix);
                    let arms2 = arms.iter().map(|arm| AstMatchArm {
                        pat: arm.pat.clone(),
                        guard: arm.guard.clone(),
                        body: self.desugar_arm_body(&arm.body),
                    }).collect();
                    AstExpr::Match { scrutinee: Box::new(s2), arms: arms2 }
                }
                AstExpr::IfLet { pat, scrutinee, then_b, else_b } => {
                    let s2 = self.hoist_subexpr(scrutinee, prefix);
                    AstExpr::IfLet {
                        pat: pat.clone(),
                        scrutinee: Box::new(s2),
                        then_b: self.desugar_block(then_b),
                        else_b: else_b.as_ref().map(|eb| self.desugar_block(eb)),
                    }
                }
                AstExpr::If { cond, then_b, else_b } => {
                    let c2 = self.hoist_subexpr(cond, prefix);
                    AstExpr::If {
                        cond: Box::new(c2),
                        then_b: self.desugar_block(then_b),
                        else_b: else_b.as_ref().map(|eb| self.desugar_block(eb)),
                    }
                }
                AstExpr::Block(inner) => AstExpr::Block(self.desugar_block(inner)),
                AstExpr::Call { callee, type_args, args } if self.fn_contracts.contains_key(callee) => AstExpr::Call {
                    callee: callee.clone(),
                    type_args: type_args.clone(),
                    args: args.iter().map(|a| AstArg { is_inout: a.is_inout, expr: if a.is_inout { a.expr.clone() } else { self.hoist_subexpr(&a.expr, prefix) } }).collect(),
                },
                AstExpr::MethodCall { recv, method, args }
                    if self.resolve_struct_ty(recv).is_some_and(|st| self.methods.contains_key(&(st, method.clone()))) =>
                {
                    AstExpr::MethodCall {
                        recv: recv.clone(),
                        method: method.clone(),
                        args: args.iter().map(|a| AstArg { is_inout: a.is_inout, expr: if a.is_inout { a.expr.clone() } else { self.hoist_subexpr(&a.expr, prefix) } }).collect(),
                    }
                }
                _ => self.hoist_subexpr(e, prefix),
            }
        }
        fn desugar_if_stmt(&mut self, cond: &AstExpr, then_b: &AstBlock, else_b: Option<&AstBlock>, out: &mut Vec<AstStmt>) {
            if let AstExpr::Logic { is_and: true, a, b } = cond {
                if self.contains_hoistable(b) {
                    let mut inner = Vec::new();
                    self.desugar_if_stmt(b, then_b, else_b, &mut inner);
                    self.desugar_if_stmt(a, &AstBlock { stmts: inner, tail: None }, else_b, out);
                    return;
                }
            }
            if let AstExpr::Logic { is_and: false, a, b } = cond {
                if self.contains_hoistable(b) {
                    let mut inner = Vec::new();
                    self.desugar_if_stmt(b, then_b, else_b, &mut inner);
                    self.desugar_if_stmt(a, then_b, Some(&AstBlock { stmts: inner, tail: None }), out);
                    return;
                }
            }
            let c2 = self.hoist_subexpr(cond, out);
            out.push(AstStmt::If { cond: c2, then_b: self.desugar_block(then_b), else_b: else_b.map(|eb| self.desugar_block(eb)) });
        }
        fn track_let_struct(&mut self, name: &str, ty: &Option<ParamKind>, init: &AstExpr) {
            if let Some(ParamKind::Struct(st)) = ty { self.var_struct_tys.insert(name.to_string(), st.clone()); return; }
            match init {
                AstExpr::StructLit { name: st, .. } if self.structs.contains_key(st) => { self.var_struct_tys.insert(name.to_string(), st.clone()); }
                AstExpr::Var(src) => if let Some(st) = self.var_struct_tys.get(src).cloned() { self.var_struct_tys.insert(name.to_string(), st); }
                AstExpr::Call { callee, .. } => {
                    if let Some(st) = self.fn_contracts.get(callee).and_then(|cf| cf.ret_ty.as_struct()) { self.var_struct_tys.insert(name.to_string(), st.to_string()); }
                }
                AstExpr::MethodCall { recv, method, .. } => {
                    let mf = self.resolve_struct_ty(recv).and_then(|st| self.methods.get(&(st, method.clone())));
                    if let Some(st) = mf.and_then(|mf| mf.ret_ty.as_struct()) { self.var_struct_tys.insert(name.to_string(), st.to_string()); }
                }
                _ => {}
            }
        }
        fn desugar_block(&mut self, b: &AstBlock) -> AstBlock {
            let mut out = Vec::with_capacity(b.stmts.len());
            for s in &b.stmts {
                match s {
                    AstStmt::Let { name, ty, init } => {
                        self.track_let_struct(name, ty, init);
                        let i2 = self.hoist_top(init, &mut out);
                        out.push(AstStmt::Let { name: name.clone(), ty: ty.clone(), init: i2 });
                    }
                    AstStmt::AssignVar { name, val } => {
                        let v2 = self.hoist_top(val, &mut out);
                        out.push(AstStmt::AssignVar { name: name.clone(), val: v2 });
                    }
                    AstStmt::AssignField { base, path, val } => {
                        let v2 = self.hoist_top(val, &mut out);
                        out.push(AstStmt::AssignField { base: base.clone(), path: path.clone(), val: v2 });
                    }
                    AstStmt::AssignIdx { arr, idx, val } => {
                        let i2 = self.hoist_subexpr(idx, &mut out);
                        let v2 = self.hoist_subexpr(val, &mut out);
                        out.push(AstStmt::AssignIdx { arr: arr.clone(), idx: i2, val: v2 });
                    }
                    AstStmt::AssignFieldIdx { base, path, idx, val } => {
                        let i2 = self.hoist_subexpr(idx, &mut out);
                        let v2 = self.hoist_subexpr(val, &mut out);
                        out.push(AstStmt::AssignFieldIdx { base: base.clone(), path: path.clone(), idx: i2, val: v2 });
                    }
                    AstStmt::Return(v) => {
                        let v2 = v.as_ref().map(|x| self.hoist_top(x, &mut out));
                        out.push(AstStmt::Return(v2));
                    }
                    AstStmt::If { cond, then_b, else_b } => self.desugar_if_stmt(cond, then_b, else_b.as_ref(), &mut out),
                    AstStmt::IfLet { pat, scrutinee, then_b, else_b } => {
                        let s2 = self.hoist_subexpr(scrutinee, &mut out);
                        out.push(AstStmt::IfLet {
                            pat: pat.clone(),
                            scrutinee: s2,
                            then_b: self.desugar_block(then_b),
                            else_b: else_b.as_ref().map(|eb| self.desugar_block(eb)),
                        });
                    }
                    AstStmt::While { label, cond, invariants, decreases, body } => out.push(AstStmt::While {
                        label: label.clone(), cond: cond.clone(), invariants: invariants.clone(), decreases: decreases.clone(), body: self.desugar_block(body),
                    }),
                    AstStmt::ForRange { label, var, lo, hi, invariants, body } => {
                        let lo2 = self.hoist_subexpr(lo, &mut out);
                        let hi2 = self.hoist_subexpr(hi, &mut out);
                        out.push(AstStmt::ForRange {
                            label: label.clone(),
                            var: var.clone(),
                            lo: lo2,
                            hi: hi2,
                            invariants: invariants.clone(),
                            body: self.desugar_block(body),
                        });
                    }
                    AstStmt::Expr(e) => match e {
                        AstExpr::If { cond, then_b, else_b } => self.desugar_if_stmt(cond, then_b, else_b.as_ref(), &mut out),
                        AstExpr::Block(inner) => out.push(AstStmt::Expr(AstExpr::Block(self.desugar_block(inner)))),
                        _ => { let e2 = self.hoist_top(e, &mut out); out.push(AstStmt::Expr(e2)); }
                    },
                    other => out.push(other.clone()),
                }
            }
            let tail = b.tail.as_ref().map(|t| match t.as_ref() {
                AstExpr::Block(inner) => Box::new(AstExpr::Block(self.desugar_block(inner))),
                _ => Box::new(self.desugar_tail(t, &mut out)),
            });
            AstBlock { stmts: out, tail }
        }
        fn desugar_tail(&mut self, t: &AstExpr, out: &mut Vec<AstStmt>) -> AstExpr {
            match t {
                // `a && b` and `a || b`: the program calculates `b` only if `a` does not decide.
                AstExpr::If { cond, then_b, else_b } if matches!(cond.as_ref(), AstExpr::Logic { b, .. } if self.contains_hoistable(b)) => {
                    let AstExpr::Logic { is_and, a, b } = cond.as_ref() else { unreachable!() };
                    let inner = AstExpr::If { cond: b.clone(), then_b: then_b.clone(), else_b: else_b.clone() };
                    let inner = AstBlock { stmts: Vec::new(), tail: Some(Box::new(inner)) };
                    let (then_b, else_b) = if *is_and { (inner, else_b.clone()) } else { (then_b.clone(), Some(inner)) };
                    self.desugar_tail(&AstExpr::If { cond: a.clone(), then_b, else_b }, out)
                }
                AstExpr::If { cond, then_b, else_b } => AstExpr::If {
                    cond: Box::new(self.hoist_subexpr(cond, out)),
                    then_b: self.desugar_block(then_b),
                    else_b: else_b.as_ref().map(|eb| self.desugar_block(eb)),
                },
                _ => self.hoist_top(t, out),
            }
        }
    }
    let mut var_struct_tys = BTreeMap::new();
    for (pn, pk, _) in params {
        if let ParamKind::Struct(st) = pk { var_struct_tys.insert(pn.clone(), st.clone()); }
    }
    let mut h = Hoister { fn_contracts, structs, methods, var_struct_tys, next_id: 0 };
    h.desugar_block(blk)
}
