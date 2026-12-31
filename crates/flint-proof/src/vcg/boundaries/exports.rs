use super::super::consts::ConstVal;
use super::super::make_base_ctx;
use super::super::types::VerifiedTheorem;
use crate::bigint::BigInt;
use crate::logic::{Formula, Term};
use crate::omega;
use flint_core::{Diag, Span};
use flint_syntax::*;
use std::collections::{BTreeMap, BTreeSet};

fn resolve_req_expr_ty<'a>(
    expr: &Expr,
    params: &'a [Param],
    structs: &'a BTreeMap<String, &'a StructDecl>,
    const_tys: &'a BTreeMap<String, &'a TypeExpr>,
) -> Option<&'a TypeExpr> {
    match &expr.kind {
        ExprKind::Var(n) => params
            .iter()
            .find(|p| p.name == *n)
            .map(|p| &p.ty)
            .or_else(|| const_tys.get(n).copied()),
        ExprKind::Field { base, field } => {
            if field == "len" {
                return None;
            }
            let base_ty = resolve_req_expr_ty(base, params, structs, const_tys)?;
            let TypeExpr::Named(sname) = base_ty else {
                return None;
            };
            let sd = structs.get(sname)?;
            sd.fields.iter().find(|(fnm, _, _)| fnm == field).map(|(_, fty, _)| fty)
        }
        ExprKind::Index { base, .. } => {
            let base_ty = resolve_req_expr_ty(base, params, structs, const_tys)?;
            match base_ty {
                TypeExpr::Slice(e) | TypeExpr::Buf(e) | TypeExpr::Array(e, _) => Some(e.as_ref()),
                _ => None,
            }
        }
        _ => None,
    }
}

fn fn_has_128_sig(f: &FnDecl) -> bool {
    is_128_int_type(&f.ret_ty) || f.params.iter().any(|p| is_128_int_type(&p.ty))
}

/// Returns `true` when a `requires` expression on a function with `params` is runtime-checkable
/// under the SINGLE shared definition in `flint_syntax::expr_is_executable_requires_with_128`
/// (shared with `flint-ir`), failing closed on any 128-bit (`u128`/`i128`) scalar expression.
pub fn is_executable_requires_for_decl(
    expr: &Expr,
    params: &[Param],
    structs: &BTreeMap<String, &StructDecl>,
    const_tys: &BTreeMap<String, &TypeExpr>,
    all_fns: &BTreeMap<String, &FnDecl>,
    methods: &BTreeMap<(String, String), &FnDecl>,
    specs: &BTreeMap<String, &FnDecl>,
) -> bool {
    let is_exec_fn = |callee: &str| -> bool {
        if specs.contains_key(callee) {
            return false;
        }
        if let Some(&f) = all_fns.get(callee) {
            return !f.is_spec && f.type_params.is_empty() && !fn_has_128_sig(f);
        }
        if let Some((ty, mname)) = callee.split_once("::") {
            if let Some(&mf) = methods.get(&(ty.to_string(), mname.to_string())) {
                return !mf.is_spec && mf.type_params.is_empty() && !fn_has_128_sig(mf);
            }
        }
        false
    };
    let is_exec_method = |method: &str| -> bool {
        methods.iter().any(|((_, mn), mf)| {
            mn == method && !mf.is_spec && mf.type_params.is_empty() && !fn_has_128_sig(mf)
        })
    };
    let is_128_val = |e: &Expr| -> bool {
        resolve_req_expr_ty(e, params, structs, const_tys).is_some_and(is_128_int_type)
    };
    flint_syntax::expr_is_executable_requires_with_128(expr, &is_exec_fn, &is_exec_method, &is_128_val)
}

/// Returns `true` when a `requires` expression is runtime-checkable under the SINGLE shared
/// definition in `flint_syntax::expr_is_executable_requires` (shared with `flint-ir`).
pub fn is_executable_requires_with_env(
    expr: &Expr,
    all_fns: &BTreeMap<String, &FnDecl>,
    methods: &BTreeMap<(String, String), &FnDecl>,
    specs: &BTreeMap<String, &FnDecl>,
) -> bool {
    let empty_structs = BTreeMap::new();
    let empty_consts = BTreeMap::new();
    is_executable_requires_for_decl(expr, &[], &empty_structs, &empty_consts, all_fns, methods, specs)
}

/// Backward-compatible wrapper when only `specs` is available (treats unknown calls conservatively).
pub fn is_executable_requires(expr: &Expr, specs: &BTreeMap<String, &FnDecl>) -> bool {
    let empty_fns = BTreeMap::new();
    let empty_methods = BTreeMap::new();
    is_executable_requires_with_env(expr, &empty_fns, &empty_methods, specs)
}

fn resolve_callee_decl<'a>(
    callee: &str,
    all_fns: &BTreeMap<String, &'a FnDecl>,
    methods: &BTreeMap<(String, String), &'a FnDecl>,
) -> Option<&'a FnDecl> {
    if let Some(&f) = all_fns.get(callee) {
        return Some(f);
    }
    if let Some((ty, mname)) = callee.split_once("::") {
        if let Some(&mf) = methods.get(&(ty.to_string(), mname.to_string())) {
            return Some(mf);
        }
    }
    None
}

fn const_big_arg(expr: &Expr) -> Option<BigInt> {
    match &expr.kind {
        ExprKind::Int(v) => Some(BigInt::from_u128(*v)),
        ExprKind::Byte(b) => Some(BigInt::from_i128(*b as i128)),
        ExprKind::Bool(b) => Some(BigInt::from_i128(i128::from(*b))),
        ExprKind::Neg(inner) => const_big_arg(inner).map(|v| v.neg_val()),
        _ => None,
    }
}

/// P1.4: Enforce `requires` across unverified callers and `@export` boundaries:
/// 1. Any `@export` function with non-executable `requires` (`forall`, `spec fn`, `old`, `=>`) is rejected (`F401`),
///    because C/Python/JS callers cannot be statically verified and non-executable predicates cannot trap at FFI entry.
/// 2. Any unverified caller (no `proof { ... }`) calling a function with non-executable `requires` is rejected (`F401`).
/// 3. Any unverified caller whose literal arguments provably violate an executable `requires` (e.g. `g(3)` when
///    `requires a >= 10`) is rejected statically (`F401`). All other dynamic unverified/`@export` calls are guarded
///    by runtime `Check` traps emitted at callee entry in `flint-ir`.
pub fn verify_unverified_callers_and_exports(
    prog: &Program,
    all_fns: &BTreeMap<String, &FnDecl>,
    structs: &BTreeMap<String, &StructDecl>,
    methods: &BTreeMap<(String, String), &FnDecl>,
    specs: &BTreeMap<String, &FnDecl>,
    consts: &BTreeMap<String, ConstVal>,
    diags: &mut Vec<Diag>,
) {
    let any_requires = all_fns.values().any(|f| !f.requires.is_empty())
        || methods.values().any(|m| !m.requires.is_empty());
    if !any_requires {
        return;
    }
    let mut const_tys: BTreeMap<String, &TypeExpr> = BTreeMap::new();
    for item in &prog.items {
        if let Item::Const(c) = item {
            const_tys.insert(c.name.clone(), &c.ty);
        }
    }

    // 1. Check `@export` and `extern "C"` functions AND methods for non-executable `requires`.
    for item in &prog.items {
        match item {
            Item::Fn(f) => {
                if f.export_name().is_some() || f.is_extern_c {
                    for req in &f.requires {
                        if !is_executable_requires_for_decl(req, &f.params, structs, &const_tys, all_fns, methods, specs) {
                            diags.push(Diag::error(
                                "F401",
                                req.span,
                                format!(
                                    "exported / extern \"C\" function `{}` has non-executable `requires` that cannot be checked at the FFI boundary",
                                    f.name
                                ),
                            ));
                        }
                    }
                }
            }
            Item::Impl(imp) => {
                for m in &imp.methods {
                    if m.export_name().is_some() || m.is_extern_c {
                        for req in &m.requires {
                            if !is_executable_requires_for_decl(req, &m.params, structs, &const_tys, all_fns, methods, specs) {
                                diags.push(Diag::error(
                                    "F401",
                                    req.span,
                                    format!(
                                        "exported / extern \"C\" method `{}::{}` has non-executable `requires` that cannot be checked at the FFI boundary",
                                        imp.type_name, m.name
                                    ),
                                ));
                            }
                        }
                    }
                }
            }
            Item::Use { .. }
            | Item::Link(_)
            | Item::Theorem(_)
            | Item::ExternFn(_)
            | Item::Struct(_)
            | Item::Enum(_)
            | Item::Const(_)
            | Item::Test(_) => {}
        }
    }

    // Track methods (both by short name and qualified `Type::method`) and free functions
    // that carry at least one non-executable `requires`.
    let mut non_exec_req_methods: BTreeSet<String> = BTreeSet::new();
    let mut non_exec_req_callees: BTreeSet<String> = BTreeSet::new();
    for ((ty_name, mname), mf) in methods {
        if mf
            .requires
            .iter()
            .any(|r| !is_executable_requires_for_decl(r, &mf.params, structs, &const_tys, all_fns, methods, specs))
        {
            non_exec_req_methods.insert(mname.clone());
            non_exec_req_callees.insert(format!("{ty_name}::{mname}"));
        }
    }
    for (fname, f) in all_fns {
        if f.requires
            .iter()
            .any(|r| !is_executable_requires_for_decl(r, &f.params, structs, &const_tys, all_fns, methods, specs))
        {
            non_exec_req_callees.insert(fname.clone());
        }
    }

    let mut req_free_fns: BTreeSet<&str> = BTreeSet::new();
    let mut req_qual_methods: BTreeSet<String> = BTreeSet::new();
    for (fname, f) in all_fns {
        if !f.requires.is_empty() {
            req_free_fns.insert(fname.as_str());
        }
    }
    for ((ty_name, mname), mf) in methods {
        if !mf.requires.is_empty() {
            req_qual_methods.insert(format!("{ty_name}::{mname}"));
        }
    }

    let empty_theorems = BTreeMap::new();

    fn push_pat_vars<'a>(pat: &'a MatchPat, stack: &mut Vec<&'a str>) {
        match pat {
            MatchPat::Bind(name, _) => {
                stack.push(name.as_str());
            }
            MatchPat::Variant { binds, .. } => {
                for p in binds {
                    push_pat_vars(p, stack);
                }
            }
            MatchPat::Tuple(elems, _) => {
                for p in elems {
                    push_pat_vars(p, stack);
                }
            }
            MatchPat::Int(_, _) | MatchPat::Bool(_, _) | MatchPat::Wildcard(_) => {}
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_callee_invocation(
        caller_name: &str,
        callee_label: &str,
        cf: &FnDecl,
        args: &[CallArg],
        span: Span,
        structs: &BTreeMap<String, &StructDecl>,
        const_tys: &BTreeMap<String, &TypeExpr>,
        all_fns: &BTreeMap<String, &FnDecl>,
        methods: &BTreeMap<(String, String), &FnDecl>,
        specs: &BTreeMap<String, &FnDecl>,
        consts: &BTreeMap<String, ConstVal>,
        empty_theorems: &BTreeMap<String, VerifiedTheorem>,
        diags: &mut Vec<Diag>,
    ) {
        if cf.requires.is_empty() {
            return;
        }
        let mut any_non_exec = false;
        for req in &cf.requires {
            if !is_executable_requires_for_decl(req, &cf.params, structs, const_tys, all_fns, methods, specs) {
                any_non_exec = true;
                diags.push(Diag::error(
                    "F401",
                    span,
                    format!(
                        "unverified caller `{caller_name}` cannot call `{callee_label}`: precondition is not runtime-checkable (call from a verified `proof {{ ... }}` function instead)"
                    ),
                ));
                break;
            }
        }
        if !any_non_exec && args.len() == cf.params.len() {
            let empty_specs = BTreeMap::new();
            let ctx = make_base_ctx(&cf.params, &empty_specs, all_fns.clone(), consts, empty_theorems);
            let mut hyps = ctx.domain_axioms.clone();
            for (p, a) in cf.params.iter().zip(args.iter()) {
                if let Some(cv) = const_big_arg(&a.expr) {
                    hyps.push(Formula::Eq(Term::var(&p.name), Term::big(cv)));
                }
            }
            for req in &cf.requires {
                if let Ok(rf) = ctx.lift_formula(req) {
                    let neg = Formula::not(rf.clone());
                    if omega::prove_with_bounds(&hyps, &neg, &ctx.arr_bounds).is_ok() {
                        diags.push(Diag::error(
                            "F401",
                            span,
                            format!(
                                "call to `{callee_label}` in `{caller_name}` provably violates precondition `{rf}`"
                            ),
                        ));
                    }
                }
            }
        }
    }

    struct UnverifiedEnv<'a> {
        structs: &'a BTreeMap<String, &'a StructDecl>,
        const_tys: &'a BTreeMap<String, &'a TypeExpr>,
        all_fns: &'a BTreeMap<String, &'a FnDecl>,
        methods: &'a BTreeMap<(String, String), &'a FnDecl>,
        specs: &'a BTreeMap<String, &'a FnDecl>,
        consts: &'a BTreeMap<String, ConstVal>,
        non_exec_req_methods: &'a BTreeSet<String>,
        non_exec_req_callees: &'a BTreeSet<String>,
        req_free_fns: &'a BTreeSet<&'a str>,
        req_qual_methods: &'a BTreeSet<String>,
        empty_theorems: &'a BTreeMap<String, VerifiedTheorem>,
    }

    // Helper: exhaustively walk every statement in an unverified block (ZERO `_ =>` wildcards!).
    // Uses a reusable scope stack (`&mut Vec<&str>`) when `non_exec_req_callees` is non-empty,
    // and avoids all scope allocations completely when `non_exec_req_callees` is empty.
    fn check_block_calls<'a>(
        caller_name: &str,
        blk: &'a Block,
        local_vars: &mut Vec<&'a str>,
        env: &UnverifiedEnv<'_>,
        diags: &mut Vec<Diag>,
    ) {
        let track_locals = !env.non_exec_req_callees.is_empty();
        let mark = local_vars.len();
        for s in &blk.stmts {
            match s {
                Stmt::Let { name, init, .. } => {
                    check_expr_calls(caller_name, init, local_vars, env, diags);
                    if track_locals {
                        local_vars.push(name.as_str());
                    }
                }
                Stmt::Assign { target, value, .. } => {
                    match target {
                        LValue::Var(_, _) | LValue::Field { .. } => {}
                        LValue::Index { index, .. } | LValue::FieldIndex { index, .. } => {
                            check_expr_calls(caller_name, index, local_vars, env, diags);
                        }
                        LValue::Place(p, _) => {
                            check_expr_calls(caller_name, p, local_vars, env, diags);
                        }
                    }
                    check_expr_calls(caller_name, value, local_vars, env, diags);
                }
                Stmt::Return { value, .. } => {
                    if let Some(v) = value {
                        check_expr_calls(caller_name, v, local_vars, env, diags);
                    }
                }
                Stmt::Expr { expr: v, .. }
                | Stmt::Check { cond: v, .. } => {
                    check_expr_calls(caller_name, v, local_vars, env, diags);
                }
                Stmt::Assert { pred: v, witnesses, .. } => {
                    check_expr_calls(caller_name, v, local_vars, env, diags);
                    for w in witnesses {
                        check_expr_calls(caller_name, w, local_vars, env, diags);
                    }
                }
                Stmt::Witness { exprs, .. } => {
                    for w in exprs {
                        check_expr_calls(caller_name, w, local_vars, env, diags);
                    }
                }
                Stmt::UseLemma { args, .. } => {
                    for a in args {
                        check_expr_calls(caller_name, a, local_vars, env, diags);
                    }
                }
                Stmt::If { cond, then_blk, else_blk, .. } => {
                    check_expr_calls(caller_name, cond, local_vars, env, diags);
                    check_block_calls(caller_name, then_blk, local_vars, env, diags);
                    if let Some(eb) = else_blk {
                        check_block_calls(caller_name, eb, local_vars, env, diags);
                    }
                }
                Stmt::While { cond, invariants, decreases, body, .. } => {
                    check_expr_calls(caller_name, cond, local_vars, env, diags);
                    for inv in invariants {
                        check_expr_calls(caller_name, inv, local_vars, env, diags);
                    }
                    if let Some(dec) = decreases {
                        check_expr_calls(caller_name, dec, local_vars, env, diags);
                    }
                    check_block_calls(caller_name, body, local_vars, env, diags);
                }
                Stmt::ForRange { var, lo, hi, invariants, body, .. } => {
                    check_expr_calls(caller_name, lo, local_vars, env, diags);
                    check_expr_calls(caller_name, hi, local_vars, env, diags);
                    let fmark = local_vars.len();
                    if track_locals {
                        local_vars.push(var.as_str());
                    }
                    for inv in invariants {
                        check_expr_calls(caller_name, inv, local_vars, env, diags);
                    }
                    check_block_calls(caller_name, body, local_vars, env, diags);
                    local_vars.truncate(fmark);
                }
                Stmt::Provide { body, .. }
                | Stmt::Scope { body, .. }
                | Stmt::Spawn { body, .. }
                | Stmt::Defer { body, .. } => {
                    check_block_calls(caller_name, body, local_vars, env, diags);
                }
                Stmt::IfLet { pat, scrutinee, then_blk, else_blk, .. } => {
                    check_expr_calls(caller_name, scrutinee, local_vars, env, diags);
                    let imark = local_vars.len();
                    if track_locals {
                        push_pat_vars(pat, local_vars);
                    }
                    check_block_calls(caller_name, then_blk, local_vars, env, diags);
                    local_vars.truncate(imark);
                    if let Some(eb) = else_blk {
                        check_block_calls(caller_name, eb, local_vars, env, diags);
                    }
                }
                Stmt::WhileLet { pat, scrutinee, body, .. } => {
                    check_expr_calls(caller_name, scrutinee, local_vars, env, diags);
                    let wmark = local_vars.len();
                    if track_locals {
                        push_pat_vars(pat, local_vars);
                    }
                    check_block_calls(caller_name, body, local_vars, env, diags);
                    local_vars.truncate(wmark);
                }
                Stmt::Break(_, _) | Stmt::Continue(_, _) => {}
            }
        }
        if let Some(tail) = &blk.tail {
            check_expr_calls(caller_name, tail, local_vars, env, diags);
        }
        local_vars.truncate(mark);
    }

    // Helper: exhaustively walk every expression (ZERO `_ =>` wildcards!).
    fn check_expr_calls<'a>(
        caller_name: &str,
        expr: &'a Expr,
        local_vars: &mut Vec<&'a str>,
        env: &UnverifiedEnv<'_>,
        diags: &mut Vec<Diag>,
    ) {
        match &expr.kind {
            ExprKind::Int(_)
            | ExprKind::Float(_, _)
            | ExprKind::Byte(_)
            | ExprKind::Bool(_)
            | ExprKind::Str(_)
            | ExprKind::Embed { .. } => {}
            ExprKind::Var(name) => {
                if !env.non_exec_req_callees.is_empty()
                    && env.non_exec_req_callees.contains(name)
                    && !local_vars.contains(&name.as_str())
                {
                    diags.push(Diag::error(
                        "F401",
                        expr.span,
                        format!(
                            "cannot use `{name}` as a function value in `{caller_name}`: precondition is not runtime-checkable"
                        ),
                    ));
                }
            }
            ExprKind::Call { callee, args, .. } => {
                for a in args {
                    check_expr_calls(caller_name, &a.expr, local_vars, env, diags);
                }
                let has_req = env.req_free_fns.contains(callee.as_str())
                    || env.req_qual_methods.contains(callee.as_str());
                if has_req {
                    if let Some(cf) = resolve_callee_decl(callee, env.all_fns, env.methods) {
                        check_callee_invocation(
                            caller_name,
                            callee,
                            cf,
                            args,
                            expr.span,
                            env.structs,
                            env.const_tys,
                            env.all_fns,
                            env.methods,
                            env.specs,
                            env.consts,
                            env.empty_theorems,
                            diags,
                        );
                    }
                }
            }
            ExprKind::MethodCall { receiver, method, args, .. } => {
                check_expr_calls(caller_name, receiver, local_vars, env, diags);
                for a in args {
                    check_expr_calls(caller_name, &a.expr, local_vars, env, diags);
                }
                if !env.non_exec_req_methods.is_empty() && env.non_exec_req_methods.contains(method) {
                    diags.push(Diag::error(
                        "F401",
                        expr.span,
                        format!(
                            "unverified caller `{caller_name}` cannot call method `.{method}()` with non-executable `requires`"
                        ),
                    ));
                }
            }
            ExprKind::Binary { lhs, rhs, .. } => {
                check_expr_calls(caller_name, lhs, local_vars, env, diags);
                check_expr_calls(caller_name, rhs, local_vars, env, diags);
            }
            ExprKind::Not(e)
            | ExprKind::Neg(e)
            | ExprKind::Deref(e)
            | ExprKind::Try(e)
            | ExprKind::Cast { expr: e, .. }
            | ExprKind::Field { base: e, .. } => {
                check_expr_calls(caller_name, e, local_vars, env, diags);
            }
            ExprKind::Index { base, index } => {
                check_expr_calls(caller_name, base, local_vars, env, diags);
                check_expr_calls(caller_name, index, local_vars, env, diags);
            }
            ExprKind::SliceRange { base, lo, hi } => {
                check_expr_calls(caller_name, base, local_vars, env, diags);
                check_expr_calls(caller_name, lo, local_vars, env, diags);
                check_expr_calls(caller_name, hi, local_vars, env, diags);
            }
            ExprKind::If { cond, then_blk, else_blk } => {
                check_expr_calls(caller_name, cond, local_vars, env, diags);
                check_block_calls(caller_name, then_blk, local_vars, env, diags);
                if let Some(eb) = else_blk {
                    check_block_calls(caller_name, eb, local_vars, env, diags);
                }
            }
            ExprKind::IfLet { pat, scrutinee, then_blk, else_blk } => {
                check_expr_calls(caller_name, scrutinee, local_vars, env, diags);
                let imark = local_vars.len();
                if !env.non_exec_req_callees.is_empty() {
                    push_pat_vars(pat, local_vars);
                }
                check_block_calls(caller_name, then_blk, local_vars, env, diags);
                local_vars.truncate(imark);
                if let Some(eb) = else_blk {
                    check_block_calls(caller_name, eb, local_vars, env, diags);
                }
            }
            ExprKind::Block(inner) => {
                check_block_calls(caller_name, inner, local_vars, env, diags);
            }
            ExprKind::Match { scrutinee, arms } => {
                check_expr_calls(caller_name, scrutinee, local_vars, env, diags);
                let track = !env.non_exec_req_callees.is_empty();
                for arm in arms {
                    let amark = local_vars.len();
                    if track {
                        push_pat_vars(&arm.pat, local_vars);
                    }
                    if let Some(g) = &arm.guard {
                        check_expr_calls(caller_name, g, local_vars, env, diags);
                    }
                    check_expr_calls(caller_name, &arm.body, local_vars, env, diags);
                    local_vars.truncate(amark);
                }
            }
            ExprKind::StructLit { fields, .. } => {
                for (_, fe) in fields {
                    check_expr_calls(caller_name, fe, local_vars, env, diags);
                }
            }
            ExprKind::EnumLit { payloads, .. } => {
                for pe in payloads {
                    check_expr_calls(caller_name, pe, local_vars, env, diags);
                }
            }
            ExprKind::Tuple(elems) | ExprKind::ArrayLit(elems) => {
                for e in elems {
                    check_expr_calls(caller_name, e, local_vars, env, diags);
                }
            }
            ExprKind::ArrayRepeat { val, .. } => {
                check_expr_calls(caller_name, val, local_vars, env, diags);
            }
            ExprKind::Forall { var, lo, hi, body, .. }
            | ExprKind::Exists { var, lo, hi, body, .. } => {
                check_expr_calls(caller_name, lo, local_vars, env, diags);
                check_expr_calls(caller_name, hi, local_vars, env, diags);
                let fmark = local_vars.len();
                if !env.non_exec_req_callees.is_empty() {
                    local_vars.push(var.as_str());
                }
                check_expr_calls(caller_name, body, local_vars, env, diags);
                local_vars.truncate(fmark);
            }
        }
    }

    let env = UnverifiedEnv {
        structs,
        const_tys: &const_tys,
        all_fns,
        methods,
        specs,
        consts,
        non_exec_req_methods: &non_exec_req_methods,
        non_exec_req_callees: &non_exec_req_callees,
        req_free_fns: &req_free_fns,
        req_qual_methods: &req_qual_methods,
        empty_theorems: &empty_theorems,
    };

    let track_locals = !non_exec_req_callees.is_empty();
    let check_item_slice = |items: &[Item]| -> Vec<Diag> {
        let mut local_diags: Vec<Diag> = Vec::new();
        let mut local_stack: Vec<&str> = Vec::new();
        for item in items {
            match item {
                Item::Fn(f) if !f.is_spec => {
                    local_stack.clear();
                    if track_locals {
                        for p in &f.params {
                            local_stack.push(p.name.as_str());
                        }
                    }
                    // Always check calls inside `f.requires` (Hole 4a: runtime entry checks run
                    // outside proof discharge and must never call a callee with non-executable `requires`).
                    for req in &f.requires {
                        if is_executable_requires_for_decl(req, &f.params, structs, &const_tys, all_fns, methods, specs) {
                            check_expr_calls(&f.name, req, &mut local_stack, &env, &mut local_diags);
                        }
                    }
                    if f.proof.is_none() {
                        check_block_calls(&f.name, &f.body, &mut local_stack, &env, &mut local_diags);
                    }
                }
                Item::Fn(_) => {}
                Item::Impl(imp) => {
                    for m in &imp.methods {
                        if m.is_spec {
                            continue;
                        }
                        let qname = format!("{}::{}", imp.type_name, m.name);
                        local_stack.clear();
                        if track_locals {
                            for p in &m.params {
                                local_stack.push(p.name.as_str());
                            }
                            local_stack.push("self");
                        }
                        for req in &m.requires {
                            if is_executable_requires_for_decl(req, &m.params, structs, &const_tys, all_fns, methods, specs) {
                                check_expr_calls(&qname, req, &mut local_stack, &env, &mut local_diags);
                            }
                        }
                        if m.proof.is_none() {
                            check_block_calls(&qname, &m.body, &mut local_stack, &env, &mut local_diags);
                        }
                    }
                }
                Item::Test(t) => {
                    local_stack.clear();
                    check_block_calls(&t.name, &t.body, &mut local_stack, &env, &mut local_diags);
                }
                Item::Const(c) => {
                    local_stack.clear();
                    check_expr_calls(&c.name, &c.value, &mut local_stack, &env, &mut local_diags);
                }
                Item::Use { .. }
                | Item::Link(_)
                | Item::Theorem(_)
                | Item::ExternFn(_)
                | Item::Struct(_)
                | Item::Enum(_) => {}
            }
        }
        local_diags
    };

    let threads = if prog.items.len() >= 128 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 8)
    } else {
        1
    };
    if threads <= 1 {
        diags.extend(check_item_slice(&prog.items));
    } else {
        let chunk_size = prog.items.len().div_ceil(threads);
        let parts: Vec<Vec<Diag>> = std::thread::scope(|s| {
            let handles: Vec<_> = prog
                .items
                .chunks(chunk_size)
                .map(|chunk| s.spawn(move || check_item_slice(chunk)))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for part in parts {
            diags.extend(part);
        }
    }
}

