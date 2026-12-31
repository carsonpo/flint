use super::super::types::is_allowed_verified_effects;
use super::callgraph_env::{
    RecvTy, TypeEnv, infer_recv_ty, is_builtin_free_call, is_builtin_method, resolve_type_expr,
    unbind_pat,
};
use flint_core::{Diag, Span};
use flint_syntax::*;
use std::collections::{BTreeMap, BTreeSet};

#[allow(clippy::too_many_arguments)]
fn collect_expr_callees(
    expr: &Expr,
    all_fns: &BTreeMap<String, &FnDecl>,
    methods: &BTreeMap<(String, String), &FnDecl>,
    vars: &BTreeMap<String, RecvTy>,
    bound: &BTreeSet<String>,
    tparams: &BTreeSet<String>,
    tenv: &TypeEnv,
    force_conservative: bool,
    direct_out: &mut BTreeSet<String>,
    cons_out: &mut BTreeSet<String>,
    shadow_errs: &mut Vec<(Span, String)>,
) {
    match &expr.kind {
        ExprKind::Call { callee, args, .. } => {
            if !callee.contains("::") && bound.contains(callee) {
                // Local variable or parameter shadows a callee name:
                // reject if it collides with a function, builtin, or enum variant, and
                // ALWAYS treat it as an indirect call (never a direct call to the global).
                if all_fns.contains_key(callee)
                    || is_builtin_free_call(callee)
                    || tenv.enum_variants.contains(callee)
                {
                    shadow_errs.push((
                        expr.span,
                        format!(
                            "cannot call local variable or parameter `{callee}` because it shadows a function, builtin, or enum variant"
                        ),
                    ));
                }
                for fv in tenv.fn_values() {
                    cons_out.insert(fv.clone());
                }
            } else if all_fns.contains_key(callee) || tenv.extern_fns.contains(callee) {
                if force_conservative {
                    cons_out.insert(callee.clone());
                } else {
                    direct_out.insert(callee.clone());
                }
            } else if let Some((type_name, method)) = callee.split_once("::") {
                if methods.contains_key(&(type_name.to_string(), method.to_string())) {
                    if force_conservative {
                        cons_out.insert(callee.clone());
                    } else {
                        direct_out.insert(callee.clone());
                    }
                }
            } else if !is_builtin_free_call(callee)
                && !tenv.enum_variants.contains(callee)
                && !tenv.non_callable_decls.contains(callee)
            {
                // Indirect call through a function value (e.g. `g(n)` or desugared `(t.g)(n)`):
                // conservatively add an edge to every function used as a value in the program.
                for fv in tenv.fn_values() {
                    cons_out.insert(fv.clone());
                }
            }
            for a in args {
                collect_expr_callees(&a.expr, all_fns, methods, vars, bound, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs);
            }
        }
        ExprKind::MethodCall { receiver, method, args, .. } => {
            let is_effect_ns = matches!(
                &receiver.kind,
                ExprKind::Var(ns)
                    if matches!(
                        ns.as_str(),
                        "Fs" | "Args"
                            | "Clock"
                            | "Net"
                            | "Cuda"
                            | "Ffi"
                            | "Os"
                            | "Target"
                            | "Cpu"
                    )
            );
            if !is_effect_ns {
                match infer_recv_ty(receiver, vars, tparams, tenv) {
                    Some(ty) if is_builtin_method(&ty, method) => {
                        // Certain built-in receiver type AND real built-in method of that type.
                    }
                    Some(RecvTy::UserType(st))
                        if methods.contains_key(&(st.clone(), method.clone())) =>
                    {
                        let q = format!("{st}::{method}");
                        if force_conservative {
                            cons_out.insert(q);
                        } else {
                            direct_out.insert(q);
                        }
                    }
                    _ => {
                        // Fail closed: add a conservative edge to every method with this name.
                        if let Some(qs) = tenv.methods_by_name.get(method) {
                            for q in qs {
                                cons_out.insert(q.clone());
                            }
                        }
                    }
                }
            }
            collect_expr_callees(receiver, all_fns, methods, vars, bound, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs);
            for a in args {
                collect_expr_callees(&a.expr, all_fns, methods, vars, bound, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs);
            }
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            collect_expr_callees(lhs, all_fns, methods, vars, bound, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs);
            collect_expr_callees(rhs, all_fns, methods, vars, bound, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs);
        }
        ExprKind::Not(e)
        | ExprKind::Neg(e)
        | ExprKind::Deref(e)
        | ExprKind::Try(e)
        | ExprKind::Cast { expr: e, .. }
        | ExprKind::Field { base: e, .. } => {
            collect_expr_callees(e, all_fns, methods, vars, bound, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs)
        }
        ExprKind::Index { base, index } => {
            collect_expr_callees(base, all_fns, methods, vars, bound, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs);
            collect_expr_callees(index, all_fns, methods, vars, bound, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs);
        }
        ExprKind::SliceRange { base, lo, hi } => {
            collect_expr_callees(base, all_fns, methods, vars, bound, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs);
            collect_expr_callees(lo, all_fns, methods, vars, bound, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs);
            collect_expr_callees(hi, all_fns, methods, vars, bound, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs);
        }
        ExprKind::If { cond, then_blk, else_blk } => {
            collect_expr_callees(cond, all_fns, methods, vars, bound, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs);
            collect_block_callees(then_blk, all_fns, methods, vars, bound, tparams, tenv, true, force_conservative, direct_out, cons_out, shadow_errs);
            if let Some(eb) = else_blk {
                collect_block_callees(eb, all_fns, methods, vars, bound, tparams, tenv, true, force_conservative, direct_out, cons_out, shadow_errs);
            }
        }
        ExprKind::IfLet { pat, scrutinee, then_blk, else_blk } => {
            collect_expr_callees(scrutinee, all_fns, methods, vars, bound, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs);
            let mut inner = vars.clone();
            let mut inner_b = bound.clone();
            unbind_pat(pat, &mut inner, &mut inner_b);
            collect_block_callees(then_blk, all_fns, methods, &inner, &inner_b, tparams, tenv, true, force_conservative, direct_out, cons_out, shadow_errs);
            if let Some(eb) = else_blk {
                collect_block_callees(eb, all_fns, methods, vars, bound, tparams, tenv, true, force_conservative, direct_out, cons_out, shadow_errs);
            }
        }
        ExprKind::Block(b) => {
            collect_block_callees(b, all_fns, methods, vars, bound, tparams, tenv, true, force_conservative, direct_out, cons_out, shadow_errs)
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_expr_callees(scrutinee, all_fns, methods, vars, bound, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs);
            for arm in arms {
                let mut inner = vars.clone();
                let mut inner_b = bound.clone();
                unbind_pat(&arm.pat, &mut inner, &mut inner_b);
                if let Some(g) = &arm.guard {
                    collect_expr_callees(g, all_fns, methods, &inner, &inner_b, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs);
                }
                collect_expr_callees(&arm.body, all_fns, methods, &inner, &inner_b, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs);
            }
        }
        ExprKind::StructLit { fields, .. } => {
            for (_, fe) in fields {
                collect_expr_callees(fe, all_fns, methods, vars, bound, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs);
            }
        }
        ExprKind::EnumLit { payloads, .. } => {
            for pe in payloads {
                collect_expr_callees(pe, all_fns, methods, vars, bound, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs);
            }
        }
        ExprKind::Forall { var, lo, hi, body, .. }
        | ExprKind::Exists { var, lo, hi, body, .. } => {
            collect_expr_callees(lo, all_fns, methods, vars, bound, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs);
            collect_expr_callees(hi, all_fns, methods, vars, bound, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs);
            let mut inner = vars.clone();
            let mut inner_b = bound.clone();
            inner.remove(var);
            if var != "_" {
                inner_b.insert(var.clone());
            }
            collect_expr_callees(body, all_fns, methods, &inner, &inner_b, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs);
        }
        ExprKind::Tuple(es) | ExprKind::ArrayLit(es) => {
            for e in es {
                collect_expr_callees(e, all_fns, methods, vars, bound, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs);
            }
        }
        ExprKind::ArrayRepeat { val, .. } => {
            collect_expr_callees(val, all_fns, methods, vars, bound, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs)
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_block_callees(
    blk: &Block,
    all_fns: &BTreeMap<String, &FnDecl>,
    methods: &BTreeMap<(String, String), &FnDecl>,
    outer_vars: &BTreeMap<String, RecvTy>,
    outer_bound: &BTreeSet<String>,
    tparams: &BTreeSet<String>,
    tenv: &TypeEnv,
    include_ghost: bool,
    force_conservative: bool,
    direct_out: &mut BTreeSet<String>,
    cons_out: &mut BTreeSet<String>,
    shadow_errs: &mut Vec<(Span, String)>,
) {
    let mut vars = outer_vars.clone();
    let mut bound = outer_bound.clone();
    for s in &blk.stmts {
        match s {
            Stmt::Let { name, ty, init, .. } => {
                collect_expr_callees(init, all_fns, methods, &vars, &bound, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs);
                let new_ty = if let Some(te) = ty {
                    resolve_type_expr(te, tparams, &tenv.non_generic_types)
                } else {
                    infer_recv_ty(init, &vars, tparams, tenv)
                };
                if let Some(t) = new_ty {
                    vars.insert(name.clone(), t);
                } else {
                    vars.remove(name);
                }
                if name != "_" {
                    bound.insert(name.clone());
                }
            }
            Stmt::Assign { target, value, .. } => {
                if let LValue::Index { index, .. } | LValue::FieldIndex { index, .. } = target {
                    collect_expr_callees(index, all_fns, methods, &vars, &bound, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs);
                } else if let LValue::Place(p, _) = target {
                    collect_expr_callees(p, all_fns, methods, &vars, &bound, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs);
                }
                collect_expr_callees(value, all_fns, methods, &vars, &bound, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs);
            }
            Stmt::Return { value: Some(v), .. } => {
                collect_expr_callees(v, all_fns, methods, &vars, &bound, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs)
            }
            Stmt::If { cond, then_blk, else_blk, .. } => {
                collect_expr_callees(cond, all_fns, methods, &vars, &bound, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs);
                collect_block_callees(then_blk, all_fns, methods, &vars, &bound, tparams, tenv, include_ghost, force_conservative, direct_out, cons_out, shadow_errs);
                if let Some(eb) = else_blk {
                    collect_block_callees(eb, all_fns, methods, &vars, &bound, tparams, tenv, include_ghost, force_conservative, direct_out, cons_out, shadow_errs);
                }
            }
            Stmt::IfLet { pat, scrutinee, then_blk, else_blk, .. } => {
                collect_expr_callees(scrutinee, all_fns, methods, &vars, &bound, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs);
                let mut inner = vars.clone();
                let mut inner_b = bound.clone();
                unbind_pat(pat, &mut inner, &mut inner_b);
                collect_block_callees(then_blk, all_fns, methods, &inner, &inner_b, tparams, tenv, include_ghost, force_conservative, direct_out, cons_out, shadow_errs);
                if let Some(eb) = else_blk {
                    collect_block_callees(eb, all_fns, methods, &vars, &bound, tparams, tenv, include_ghost, force_conservative, direct_out, cons_out, shadow_errs);
                }
            }
            Stmt::While { cond, invariants, decreases, body, .. } => {
                collect_expr_callees(cond, all_fns, methods, &vars, &bound, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs);
                if include_ghost {
                    for inv in invariants {
                        collect_expr_callees(inv, all_fns, methods, &vars, &bound, tparams, tenv, true, direct_out, cons_out, shadow_errs);
                    }
                    if let Some(dec) = decreases {
                        collect_expr_callees(dec, all_fns, methods, &vars, &bound, tparams, tenv, true, direct_out, cons_out, shadow_errs);
                    }
                }
                collect_block_callees(body, all_fns, methods, &vars, &bound, tparams, tenv, include_ghost, force_conservative, direct_out, cons_out, shadow_errs);
            }
            Stmt::WhileLet { pat, scrutinee, body, .. } => {
                collect_expr_callees(scrutinee, all_fns, methods, &vars, &bound, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs);
                let mut inner = vars.clone();
                let mut inner_b = bound.clone();
                unbind_pat(pat, &mut inner, &mut inner_b);
                collect_block_callees(body, all_fns, methods, &inner, &inner_b, tparams, tenv, include_ghost, force_conservative, direct_out, cons_out, shadow_errs);
            }
            Stmt::ForRange { var, lo, hi, invariants, body, .. } => {
                collect_expr_callees(lo, all_fns, methods, &vars, &bound, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs);
                collect_expr_callees(hi, all_fns, methods, &vars, &bound, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs);
                let mut inner = vars.clone();
                let mut inner_b = bound.clone();
                inner.remove(var);
                if var != "_" {
                    inner_b.insert(var.clone());
                }
                if include_ghost {
                    for inv in invariants {
                        collect_expr_callees(inv, all_fns, methods, &inner, &inner_b, tparams, tenv, true, direct_out, cons_out, shadow_errs);
                    }
                }
                collect_block_callees(body, all_fns, methods, &inner, &inner_b, tparams, tenv, include_ghost, force_conservative, direct_out, cons_out, shadow_errs);
            }
            Stmt::Provide { body, .. }
            | Stmt::Scope { body, .. }
            | Stmt::Spawn { body, .. }
            | Stmt::Defer { body, .. } => {
                collect_block_callees(body, all_fns, methods, &vars, &bound, tparams, tenv, include_ghost, force_conservative, direct_out, cons_out, shadow_errs);
            }
            Stmt::Check { cond, .. } => {
                collect_expr_callees(cond, all_fns, methods, &vars, &bound, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs);
            }
            Stmt::Assert { pred: cond, witnesses, .. } => {
                if include_ghost {
                    collect_expr_callees(cond, all_fns, methods, &vars, &bound, tparams, tenv, true, direct_out, cons_out, shadow_errs);
                    for w in witnesses {
                        collect_expr_callees(w, all_fns, methods, &vars, &bound, tparams, tenv, true, direct_out, cons_out, shadow_errs);
                    }
                }
            }
            Stmt::Witness { exprs, .. } => {
                if include_ghost {
                    for w in exprs {
                        collect_expr_callees(w, all_fns, methods, &vars, &bound, tparams, tenv, true, direct_out, cons_out, shadow_errs);
                    }
                }
            }
            Stmt::UseLemma { args, .. } => {
                if include_ghost {
                    for a in args {
                        collect_expr_callees(a, all_fns, methods, &vars, &bound, tparams, tenv, true, direct_out, cons_out, shadow_errs);
                    }
                }
            }
            Stmt::Expr { expr, .. } => {
                collect_expr_callees(expr, all_fns, methods, &vars, &bound, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs)
            }
            _ => {}
        }
    }
    if let Some(tail) = &blk.tail {
        collect_expr_callees(tail, all_fns, methods, &vars, &bound, tparams, tenv, force_conservative, direct_out, cons_out, shadow_errs);
    }
}

/// Reject direct or mutual recursion cycles reachable from any verified function/method
/// (without a function-level termination metric, circular `ensures` assumptions are unsound).
pub fn verify_no_verified_recursion(
    prog: &Program,
    all_fns: &BTreeMap<String, &FnDecl>,
    methods: &BTreeMap<(String, String), &FnDecl>,
    diags: &mut Vec<Diag>,
) {
    let _ = verify_callgraph_and_termination(
        prog,
        &BTreeMap::new(),
        all_fns,
        methods,
        false,
        diags,
    );
}

/// Result of call-graph and termination dependency analysis across a program.
pub struct CallGraphAnalysis {
    /// For each verified function/method, the sorted transitive set of unproven
    /// functions/methods reachable from its runtime body.
    pub unproven_deps_by_fn: BTreeMap<String, Vec<String>>,
    /// For each verified function/method belonging to a valid recursive SCC
    /// (every member has a complete `sorry`-free `proof` and explicit `decreases`,
    /// with only direct intra-SCC calls), the full set of member names in its SCC.
    pub recursive_sccs: BTreeMap<String, BTreeSet<String>>,
}

/// Analyze the call graph of `prog`:
/// 1. Rejects shadowed local calls and any direct or mutual recursion cycle reachable from
///    a verified function/method that lacks a complete `sorry`-free `proof` and explicit
///    `decreases` on every member (or contains indirect/ambiguous/header recursive edges) (`F401`).
/// 2. Identifies valid recursive SCCs so VCG enforces strict `decreases` obligations on every
///    intra-SCC call.
/// 3. Computes, for every verified function/method, the exact sorted transitive set of
///    unproven functions/methods (those lacking a complete, `sorry`-free `proof { ... }`,
///    excluding pure modeled built-ins and `spec fn`s) reachable from its runtime body.
/// 4. When `strict_termination` is `true`, rejects with `F401` any verified function/method
///    that directly or transitively calls an unproven function/method.
pub fn verify_callgraph_and_termination(
    prog: &Program,
    specs: &BTreeMap<String, &FnDecl>,
    all_fns: &BTreeMap<String, &FnDecl>,
    methods: &BTreeMap<(String, String), &FnDecl>,
    strict_termination: bool,
    diags: &mut Vec<Diag>,
) -> CallGraphAnalysis {
    let has_any_verified = prog.items.iter().any(|item| match item {
        Item::Theorem(_) => true,
        Item::Fn(f) if !f.is_spec => f.proof.is_some() || !f.ensures.is_empty(),
        Item::Impl(imp) => imp
            .methods
            .iter()
            .any(|m| !m.is_spec && (m.proof.is_some() || !m.ensures.is_empty())),
        _ => false,
    });
    if !has_any_verified {
        return CallGraphAnalysis {
            unproven_deps_by_fn: BTreeMap::new(),
            recursive_sccs: BTreeMap::new(),
        };
    }
    let tenv = TypeEnv::build(prog, specs, all_fns, methods);
    let empty_tparams: BTreeSet<String> = BTreeSet::new();

    let is_complete_proven_fn = |f: &FnDecl| -> bool {
        is_allowed_verified_effects(&f.effects)
            && f.proof
                .as_ref()
                .is_some_and(|steps| !steps.is_empty() && !super::super::replay::proof_steps_contain_sorry(steps))
    };

    // Index every function and method declaration once in O(items), collect ONLY verified roots,
    // and lazily walk ONLY the call-graph subgraph reachable from those verified roots via BFS.
    // Unreachable unverified functions/methods in large multi-module programs are never walked.
    type DeclEntry<'a> = (&'a FnDecl, Option<(&'a ImplDecl, bool)>);
    let mut fn_decls_by_name: BTreeMap<String, DeclEntry<'_>> = BTreeMap::new();
    let mut verified_roots: Vec<(String, Span)> = Vec::new();
    let mut shadow_errs: Vec<(Span, String)> = Vec::new();
    for item in &prog.items {
        match item {
            Item::Fn(f) if !f.is_spec => {
                fn_decls_by_name.insert(f.name.clone(), (f, None));
                if f.proof.is_some() || !f.ensures.is_empty() || f.decreases.is_some() {
                    verified_roots.push((f.name.clone(), f.name_span));
                }
            }
            Item::Impl(imp) => {
                let imp_non_generic = imp.type_params.is_empty()
                    && imp.type_args.is_empty()
                    && tenv.non_generic_types.contains(&imp.type_name);
                for m in &imp.methods {
                    if m.is_spec {
                        continue;
                    }
                    let q = format!("{}::{}", imp.type_name, m.name);
                    fn_decls_by_name.insert(q.clone(), (m, Some((imp, imp_non_generic))));
                    if m.proof.is_some() || !m.ensures.is_empty() || m.decreases.is_some() {
                        verified_roots.push((q, m.name_span));
                    }
                }
            }
            Item::Theorem(t) => {
                let mut bound = BTreeSet::new();
                for p in &t.params {
                    if p.name != "_" {
                        bound.insert(p.name.clone());
                    }
                }
                let empty_vars = BTreeMap::new();
                let mut unused_direct = BTreeSet::new();
                let mut cs = BTreeSet::new();
                for req in &t.requires {
                    collect_expr_callees(req, all_fns, methods, &empty_vars, &bound, &empty_tparams, &tenv, true, &mut unused_direct, &mut cs, &mut shadow_errs);
                }
                for ens in &t.ensures {
                    collect_expr_callees(ens, all_fns, methods, &empty_vars, &bound, &empty_tparams, &tenv, true, &mut unused_direct, &mut cs, &mut shadow_errs);
                }
            }
            _ => {}
        }
    }

    let mut edges: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut cons_edges: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut runtime_edges: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut proven_nodes: BTreeSet<String> = BTreeSet::new();
    let mut decreases_nodes: BTreeSet<String> = BTreeSet::new();

    let mut bfs_visited: BTreeSet<String> = BTreeSet::new();
    let mut bfs_queue: std::collections::VecDeque<String> = std::collections::VecDeque::new();
    for (root, _) in &verified_roots {
        if bfs_visited.insert(root.clone()) {
            bfs_queue.push_back(root.clone());
        }
    }

    while let Some(node) = bfs_queue.pop_front() {
        let Some(&(decl, imp_info)) = fn_decls_by_name.get(&node) else {
            continue;
        };
        let mut tparams: BTreeSet<String> = decl.type_params.iter().cloned().collect();
        if let Some((imp, _)) = imp_info {
            tparams.extend(imp.type_params.iter().cloned());
        }
        let mut vars = BTreeMap::new();
        let mut bound = BTreeSet::new();
        for p in &decl.params {
            if p.name != "_" {
                bound.insert(p.name.clone());
            }
            if p.name == "self" {
                if let Some((imp, true)) = imp_info {
                    vars.insert("self".to_string(), RecvTy::UserType(imp.type_name.clone()));
                }
            } else if let Some(rt) = resolve_type_expr(&p.ty, &tparams, &tenv.non_generic_types) {
                vars.insert(p.name.clone(), rt);
            }
        }
        let mut unused_direct = BTreeSet::new();
        let mut header_cons = BTreeSet::new();
        for req in &decl.requires {
            collect_expr_callees(req, all_fns, methods, &vars, &bound, &tparams, &tenv, true, &mut unused_direct, &mut header_cons, &mut shadow_errs);
        }
        for ens in &decl.ensures {
            collect_expr_callees(ens, all_fns, methods, &vars, &bound, &tparams, &tenv, true, &mut unused_direct, &mut header_cons, &mut shadow_errs);
        }
        if let Some(dec) = &decl.decreases {
            collect_expr_callees(dec, all_fns, methods, &vars, &bound, &tparams, &tenv, true, &mut unused_direct, &mut header_cons, &mut shadow_errs);
        }
        let mut r_direct = BTreeSet::new();
        let mut r_cons = BTreeSet::new();
        collect_block_callees(&decl.body, all_fns, methods, &vars, &bound, &tparams, &tenv, false, false, &mut r_direct, &mut r_cons, &mut shadow_errs);
        let mut rcs = r_direct.clone();
        rcs.extend(r_cons.iter().cloned());

        let mut all_cons = header_cons;
        all_cons.extend(r_cons.iter().cloned());
        let mut ghost_shadow_unused = Vec::new();
        let mut ghost_direct_unused = BTreeSet::new();
        collect_block_callees(&decl.body, all_fns, methods, &vars, &bound, &tparams, &tenv, true, false, &mut ghost_direct_unused, &mut all_cons, &mut ghost_shadow_unused);

        let mut cs = r_direct;
        cs.extend(all_cons.iter().cloned());
        for nxt in &cs {
            if bfs_visited.insert(nxt.clone()) {
                bfs_queue.push_back(nxt.clone());
            }
        }
        edges.insert(node.clone(), cs);
        cons_edges.insert(node.clone(), all_cons);
        runtime_edges.insert(node.clone(), rcs);
        if is_complete_proven_fn(decl) {
            proven_nodes.insert(node.clone());
        }
        if decl.decreases.is_some() {
            decreases_nodes.insert(node);
        }
    }
    for (sp, msg) in shadow_errs {
        diags.push(Diag::error("F401", sp, msg));
    }

    // Compute strongly connected components (Tarjan's algorithm) over `edges`.
    let mut all_nodes: BTreeSet<&str> = BTreeSet::new();
    for (u, vs) in &edges {
        all_nodes.insert(u.as_str());
        for v in vs {
            all_nodes.insert(v.as_str());
        }
    }
    struct Tarjan<'a> {
        edges: &'a BTreeMap<String, BTreeSet<String>>,
        index: usize,
        indices: BTreeMap<&'a str, usize>,
        lowlink: BTreeMap<&'a str, usize>,
        stack: Vec<&'a str>,
        on_stack: BTreeSet<&'a str>,
        sccs: Vec<BTreeSet<String>>,
    }
    impl<'a> Tarjan<'a> {
        fn strongconnect(&mut self, v: &'a str) {
            self.indices.insert(v, self.index);
            self.lowlink.insert(v, self.index);
            self.index += 1;
            self.stack.push(v);
            self.on_stack.insert(v);
            if let Some(ws) = self.edges.get(v) {
                for w in ws {
                    let w_str = w.as_str();
                    if !self.indices.contains_key(w_str) {
                        self.strongconnect(w_str);
                        let lw = self.lowlink[w_str];
                        if lw < self.lowlink[v] {
                            self.lowlink.insert(v, lw);
                        }
                    } else if self.on_stack.contains(w_str) {
                        let iw = self.indices[w_str];
                        if iw < self.lowlink[v] {
                            self.lowlink.insert(v, iw);
                        }
                    }
                }
            }
            if self.lowlink[v] == self.indices[v] {
                let mut comp = BTreeSet::new();
                while let Some(w) = self.stack.pop() {
                    self.on_stack.remove(w);
                    comp.insert(w.to_string());
                    if w == v {
                        break;
                    }
                }
                self.sccs.push(comp);
            }
        }
    }
    let mut tarjan = Tarjan {
        edges: &edges,
        index: 0,
        indices: BTreeMap::new(),
        lowlink: BTreeMap::new(),
        stack: Vec::new(),
        on_stack: BTreeSet::new(),
        sccs: Vec::new(),
    };
    for &n in &all_nodes {
        if !tarjan.indices.contains_key(n) {
            tarjan.strongconnect(n);
        }
    }

    let mut recursive_sccs: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut invalid_sccs: Vec<BTreeSet<String>> = Vec::new();
    for comp in tarjan.sccs {
        let is_cyclic = comp.len() > 1
            || comp
                .iter()
                .next()
                .is_some_and(|u| edges.get(u).is_some_and(|ns| ns.contains(u)));
        if !is_cyclic {
            continue;
        }
        let all_proven = comp.iter().all(|u| proven_nodes.contains(u));
        let all_decreases = comp.iter().all(|u| decreases_nodes.contains(u));
        let no_cons_intra = comp.iter().all(|u| {
            cons_edges
                .get(u)
                .is_none_or(|cs| cs.iter().all(|v| !comp.contains(v)))
        });
        if all_proven && all_decreases && no_cons_intra {
            for u in &comp {
                recursive_sccs.insert(u.clone(), comp.clone());
            }
        } else {
            invalid_sccs.push(comp);
        }
    }

    fn find_cycle_in_scc<'a>(
        start: &'a str,
        scc: &BTreeSet<String>,
        edges: &'a BTreeMap<String, BTreeSet<String>>,
    ) -> Option<String> {
        fn dfs<'a>(
            node: &'a str,
            scc: &BTreeSet<String>,
            edges: &'a BTreeMap<String, BTreeSet<String>>,
            state: &mut BTreeMap<&'a str, u8>,
            stack: &mut Vec<&'a str>,
        ) -> Option<String> {
            state.insert(node, 1);
            stack.push(node);
            if let Some(nexts) = edges.get(node) {
                for nxt in nexts {
                    if !scc.contains(nxt.as_str()) {
                        continue;
                    }
                    let st = state.get(nxt.as_str()).copied().unwrap_or(0);
                    if st == 1 {
                        let pos = stack.iter().position(|&x| x == nxt.as_str()).unwrap_or(0);
                        let mut cyc: Vec<&str> = stack[pos..].to_vec();
                        cyc.push(nxt.as_str());
                        return Some(cyc.join(" -> "));
                    }
                    if st == 0 {
                        if let Some(c) = dfs(nxt.as_str(), scc, edges, state, stack) {
                            return Some(c);
                        }
                    }
                }
            }
            stack.pop();
            state.insert(node, 2);
            None
        }
        let mut state = BTreeMap::new();
        let mut stack = Vec::new();
        dfs(start, scc, edges, &mut state, &mut stack)
    }

    let mut unproven_deps_by_fn: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (root, sp) in verified_roots {
        // Compute all nodes reachable from `root` in the full call graph (including `root`).
        let mut reach_all: BTreeSet<&str> = BTreeSet::new();
        let mut rq: std::collections::VecDeque<&str> = std::collections::VecDeque::new();
        reach_all.insert(root.as_str());
        rq.push_back(root.as_str());
        while let Some(cur) = rq.pop_front() {
            if let Some(nexts) = edges.get(cur) {
                for nxt in nexts {
                    if reach_all.insert(nxt.as_str()) {
                        rq.push_back(nxt.as_str());
                    }
                }
            }
        }
        for bad_scc in &invalid_sccs {
            if let Some(entry) = bad_scc
                .contains(&root)
                .then_some(root.as_str())
                .or_else(|| bad_scc.iter().map(|s| s.as_str()).find(|n| reach_all.contains(n)))
            {
                let cycle = find_cycle_in_scc(entry, bad_scc, &edges)
                    .unwrap_or_else(|| format!("{entry} -> {entry}"));
                diags.push(Diag::error(
                    "F401",
                    sp,
                    format!("verified function `{root}` reaches recursive call cycle `{cycle}` without a termination proof"),
                ));
                break;
            }
        }

        // Compute the exact transitive set of unproven functions/methods reachable from `root`.
        let mut visited: BTreeSet<&str> = BTreeSet::new();
        let mut queue: std::collections::VecDeque<&str> = std::collections::VecDeque::new();
        if let Some(direct) = runtime_edges.get(root.as_str()) {
            for nxt in direct {
                if visited.insert(nxt.as_str()) {
                    queue.push_back(nxt.as_str());
                }
            }
        }
        let mut unproven: BTreeSet<String> = BTreeSet::new();
        while let Some(cur) = queue.pop_front() {
            if cur != root.as_str() && !proven_nodes.contains(cur) {
                unproven.insert(cur.to_string());
            }
            if let Some(nexts) = runtime_edges.get(cur) {
                for nxt in nexts {
                    if visited.insert(nxt.as_str()) {
                        queue.push_back(nxt.as_str());
                    }
                }
            }
        }
        if !unproven.is_empty() {
            let deps: Vec<String> = unproven.into_iter().collect();
            if strict_termination {
                diags.push(Diag::error(
                    "F401",
                    sp,
                    format!(
                        "verified function `{root}` depends on unproven function(s) for termination: {} (remove unproven calls or prove them to satisfy `--strict-termination`)",
                        deps.join(", ")
                    ),
                ));
            }
            unproven_deps_by_fn.insert(root, deps);
        }
    }
    CallGraphAnalysis { unproven_deps_by_fn, recursive_sccs }
}
