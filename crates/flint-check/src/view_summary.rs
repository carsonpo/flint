//! Sound interprocedural summary of which parameters may flow into a function's returned view.
//!
//! Used by MVS view-ownership tracking so pure `'static`-returning helpers like
//! `fn rust_elem(ty_str: Slice<u8>) -> RustElem { ... "u8" ... }` do not spuriously borrow
//! temporary buffers passed only for inspection, while any function that can return a view
//! derived from parameter `i` (directly, through locals, branches, structs/enums, or nested calls)
//! always includes `i` in `fn_ret_borrows[callee]`.

use crate::*;

/// Computes, for every defined Flint function/method whose return type can contain a view,
/// the conservative set of parameter indices (0-based; `0` is `self` for methods) that may
/// flow into the returned value.
pub(crate) fn compute_fn_ret_borrows(
    prog: &Program,
    fns: &BTreeMap<String, FnSig>,
    structs: &BTreeMap<String, StructInfo>,
    enums: &BTreeMap<String, EnumInfo>,
) -> BTreeMap<String, BTreeSet<usize>> {
    // Collect all defined (non-extern, non-spec) function bodies with view-capable return types.
    let mut bodies: Vec<(String, &FnDecl)> = Vec::new();
    for item in &prog.items {
        match item {
            Item::Fn(f) if !f.is_spec => {
                if let Some(sig) = fns.get(&f.name) {
                    if ty_contains_slice(&sig.ret, structs, enums) {
                        bodies.push((f.name.clone(), f));
                    }
                }
            }
            Item::Impl(imp) => {
                for m in &imp.methods {
                    if m.is_spec {
                        continue;
                    }
                    let mangled = flint_core::mangle_method_name(&imp.type_name, &m.name);
                    if let Some(sig) = fns.get(&mangled) {
                        if ty_contains_slice(&sig.ret, structs, enums) {
                            bodies.push((mangled, m));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // Index method names -> all mangled method names that share that method suffix.
    let mut method_candidates: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (k, sig) in fns {
        if !sig.is_extern && ty_contains_slice(&sig.ret, structs, enums) {
            if let Some((_, m)) = k.rsplit_once(flint_core::METHOD_MANGLE_SEP) {
                method_candidates.entry(m.to_string()).or_default().push(k.clone());
            }
        }
    }

    // Start from empty sets for every defined view-returning function and iterate to fixpoint.
    let mut summaries: BTreeMap<String, BTreeSet<usize>> = bodies
        .iter()
        .map(|(k, _)| (k.clone(), BTreeSet::new()))
        .collect();

    loop {
        let mut changed = false;
        for (fname, fdecl) in &bodies {
            let sig = &fns[fname];
            let mut var_origins: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
            for (i, (_, pname, pty)) in sig.params.iter().enumerate() {
                if ty_contains_slice(pty, structs, enums) || ty_owns_backing_in(pty, structs, enums)
                {
                    let mut s = BTreeSet::new();
                    s.insert(i);
                    var_origins.insert(pname.clone(), s);
                }
            }

            // Intra-procedural monotone fixpoint over `var_origins` (handles loops & reassignments).
            let mut ret_set = BTreeSet::new();
            loop {
                let before_vars = var_origins.clone();
                let before_ret = ret_set.len();
                walk_block_origins(
                    &fdecl.body,
                    &mut var_origins,
                    &mut ret_set,
                    &summaries,
                    &method_candidates,
                    true,
                );
                if var_origins == before_vars && ret_set.len() == before_ret {
                    break;
                }
            }

            let entry = summaries.get_mut(fname).unwrap();
            let prev_len = entry.len();
            entry.extend(ret_set);
            if entry.len() != prev_len {
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    summaries
}

fn walk_block_origins(
    blk: &Block,
    vars: &mut BTreeMap<String, BTreeSet<usize>>,
    ret_set: &mut BTreeSet<usize>,
    summaries: &BTreeMap<String, BTreeSet<usize>>,
    method_candidates: &BTreeMap<String, Vec<String>>,
    tail_is_return: bool,
) -> BTreeSet<usize> {
    for stmt in &blk.stmts {
        walk_stmt_origins(stmt, vars, ret_set, summaries, method_candidates);
    }
    if let Some(tail) = &blk.tail {
        let t_orig = expr_origins(tail, vars, ret_set, summaries, method_candidates);
        if tail_is_return {
            ret_set.extend(t_orig.iter().copied());
        }
        t_orig
    } else {
        BTreeSet::new()
    }
}

fn walk_stmt_origins(
    stmt: &Stmt,
    vars: &mut BTreeMap<String, BTreeSet<usize>>,
    ret_set: &mut BTreeSet<usize>,
    summaries: &BTreeMap<String, BTreeSet<usize>>,
    method_candidates: &BTreeMap<String, Vec<String>>,
) {
    match stmt {
        Stmt::Let { name, init, .. } => {
            let orig = expr_origins(init, vars, ret_set, summaries, method_candidates);
            if !orig.is_empty() {
                vars.entry(name.clone()).or_default().extend(orig);
            }
        }
        Stmt::Assign { target, value, .. } => {
            let orig = expr_origins(value, vars, ret_set, summaries, method_candidates);
            let target_root = match target {
                LValue::Var(n, _)
                | LValue::Field { base: n, .. }
                | LValue::Index { base: n, .. }
                | LValue::FieldIndex { base: n, .. } => Some(n.clone()),
                LValue::Place(p, _) => {
                    let _ = expr_origins(p, vars, ret_set, summaries, method_candidates);
                    expr_root_var(p)
                }
            };
            if let LValue::Index { index, .. } | LValue::FieldIndex { index, .. } = target {
                let _ = expr_origins(index, vars, ret_set, summaries, method_candidates);
            }
            if !orig.is_empty() {
                if let Some(root) = target_root {
                    vars.entry(root).or_default().extend(orig);
                }
            }
        }
        Stmt::While { cond, body, .. } => {
            let _ = expr_origins(cond, vars, ret_set, summaries, method_candidates);
            let _ = walk_block_origins(body, vars, ret_set, summaries, method_candidates, false);
        }
        Stmt::ForRange { lo, hi, body, .. } => {
            let _ = expr_origins(lo, vars, ret_set, summaries, method_candidates);
            let _ = expr_origins(hi, vars, ret_set, summaries, method_candidates);
            let _ = walk_block_origins(body, vars, ret_set, summaries, method_candidates, false);
        }
        Stmt::If { cond, then_blk, else_blk, .. } => {
            let _ = expr_origins(cond, vars, ret_set, summaries, method_candidates);
            let _ = walk_block_origins(then_blk, vars, ret_set, summaries, method_candidates, false);
            if let Some(eb) = else_blk {
                let _ = walk_block_origins(eb, vars, ret_set, summaries, method_candidates, false);
            }
        }
        Stmt::IfLet { pat, scrutinee, then_blk, else_blk, .. } => {
            let sc = expr_origins(scrutinee, vars, ret_set, summaries, method_candidates);
            bind_pat_origins(pat, &sc, vars);
            let _ = walk_block_origins(then_blk, vars, ret_set, summaries, method_candidates, false);
            if let Some(eb) = else_blk {
                let _ = walk_block_origins(eb, vars, ret_set, summaries, method_candidates, false);
            }
        }
        Stmt::WhileLet { pat, scrutinee, body, .. } => {
            let sc = expr_origins(scrutinee, vars, ret_set, summaries, method_candidates);
            bind_pat_origins(pat, &sc, vars);
            let _ = walk_block_origins(body, vars, ret_set, summaries, method_candidates, false);
        }
        Stmt::Defer { body, .. }
        | Stmt::Scope { body, .. }
        | Stmt::Spawn { body, .. }
        | Stmt::Provide { body, .. } => {
            let _ = walk_block_origins(body, vars, ret_set, summaries, method_candidates, false);
        }
        Stmt::Check { cond, .. } => {
            let _ = expr_origins(cond, vars, ret_set, summaries, method_candidates);
        }
        Stmt::Return { value: Some(v), .. } => {
            let orig = expr_origins(v, vars, ret_set, summaries, method_candidates);
            ret_set.extend(orig);
        }
        Stmt::Expr { expr, .. } => {
            let _ = expr_origins(expr, vars, ret_set, summaries, method_candidates);
        }
        Stmt::Return { value: None, .. }
        | Stmt::Assert { .. }
        | Stmt::Witness { .. }
        | Stmt::UseLemma { .. }
        | Stmt::Break(_, _)
        | Stmt::Continue(_, _) => {}
    }
}

fn bind_pat_origins(
    pat: &MatchPat,
    scrut: &BTreeSet<usize>,
    vars: &mut BTreeMap<String, BTreeSet<usize>>,
) {
    if scrut.is_empty() {
        return;
    }
    match pat {
        MatchPat::Bind(n, _) => {
            vars.entry(n.clone()).or_default().extend(scrut.iter().copied());
        }
        MatchPat::Tuple(ps, _) => {
            for p in ps {
                bind_pat_origins(p, scrut, vars);
            }
        }
        MatchPat::Variant { binds, .. } => {
            for p in binds {
                bind_pat_origins(p, scrut, vars);
            }
        }
        MatchPat::Int(_, _) | MatchPat::Bool(_, _) | MatchPat::Wildcard(_) => {}
    }
}

fn expr_origins(
    expr: &Expr,
    vars: &mut BTreeMap<String, BTreeSet<usize>>,
    ret_set: &mut BTreeSet<usize>,
    summaries: &BTreeMap<String, BTreeSet<usize>>,
    method_candidates: &BTreeMap<String, Vec<String>>,
) -> BTreeSet<usize> {
    match &expr.kind {
        // Pure scalar / static literals: never borrow any parameter.
        ExprKind::Int(_)
        | ExprKind::Float(_, _)
        | ExprKind::Byte(_)
        | ExprKind::Bool(_)
        | ExprKind::Str(_)
        | ExprKind::Embed { .. }
        | ExprKind::Forall { .. }
        | ExprKind::Exists { .. } => BTreeSet::new(),

        ExprKind::Binary { lhs, rhs, .. } => {
            let _ = expr_origins(lhs, vars, ret_set, summaries, method_candidates);
            let _ = expr_origins(rhs, vars, ret_set, summaries, method_candidates);
            BTreeSet::new()
        }
        ExprKind::Not(inner) | ExprKind::Neg(inner) | ExprKind::Cast { expr: inner, .. } => {
            let _ = expr_origins(inner, vars, ret_set, summaries, method_candidates);
            BTreeSet::new()
        }

        ExprKind::Var(v) => vars.get(v).cloned().unwrap_or_default(),
        ExprKind::Field { base, field } => {
            if field == "len" || field == "cap" {
                BTreeSet::new()
            } else {
                expr_origins(base, vars, ret_set, summaries, method_candidates)
            }
        }
        ExprKind::Index { base, index } => {
            let _ = expr_origins(index, vars, ret_set, summaries, method_candidates);
            expr_origins(base, vars, ret_set, summaries, method_candidates)
        }
        ExprKind::Deref(inner) | ExprKind::Try(inner) => {
            expr_origins(inner, vars, ret_set, summaries, method_candidates)
        }
        ExprKind::SliceRange { base, lo, hi } => {
            let _ = expr_origins(lo, vars, ret_set, summaries, method_candidates);
            let _ = expr_origins(hi, vars, ret_set, summaries, method_candidates);
            expr_origins(base, vars, ret_set, summaries, method_candidates)
        }
        ExprKind::StructLit { fields, .. } => {
            let mut out = BTreeSet::new();
            for (_, fe) in fields {
                out.extend(expr_origins(fe, vars, ret_set, summaries, method_candidates));
            }
            out
        }
        ExprKind::EnumLit { payloads, .. } => {
            let mut out = BTreeSet::new();
            for p in payloads {
                out.extend(expr_origins(p, vars, ret_set, summaries, method_candidates));
            }
            out
        }
        ExprKind::Tuple(elems) | ExprKind::ArrayLit(elems) => {
            let mut out = BTreeSet::new();
            for e in elems {
                out.extend(expr_origins(e, vars, ret_set, summaries, method_candidates));
            }
            out
        }
        ExprKind::ArrayRepeat { val, .. } => {
            expr_origins(val, vars, ret_set, summaries, method_candidates)
        }
        ExprKind::Block(blk) => {
            walk_block_origins(blk, vars, ret_set, summaries, method_candidates, false)
        }
        ExprKind::If { cond, then_blk, else_blk } => {
            let _ = expr_origins(cond, vars, ret_set, summaries, method_candidates);
            let mut out =
                walk_block_origins(then_blk, vars, ret_set, summaries, method_candidates, false);
            if let Some(eb) = else_blk {
                out.extend(walk_block_origins(
                    eb,
                    vars,
                    ret_set,
                    summaries,
                    method_candidates,
                    false,
                ));
            }
            out
        }
        ExprKind::IfLet { pat, scrutinee, then_blk, else_blk } => {
            let sc = expr_origins(scrutinee, vars, ret_set, summaries, method_candidates);
            bind_pat_origins(pat, &sc, vars);
            let mut out =
                walk_block_origins(then_blk, vars, ret_set, summaries, method_candidates, false);
            if let Some(eb) = else_blk {
                out.extend(walk_block_origins(
                    eb,
                    vars,
                    ret_set,
                    summaries,
                    method_candidates,
                    false,
                ));
            }
            out
        }
        ExprKind::Match { scrutinee, arms } => {
            let sc = expr_origins(scrutinee, vars, ret_set, summaries, method_candidates);
            let mut out = BTreeSet::new();
            for arm in arms {
                bind_pat_origins(&arm.pat, &sc, vars);
                if let Some(g) = &arm.guard {
                    let _ = expr_origins(g, vars, ret_set, summaries, method_candidates);
                }
                out.extend(expr_origins(&arm.body, vars, ret_set, summaries, method_candidates));
            }
            out
        }
        ExprKind::Call { callee, args, .. } => {
            let arg_origs: Vec<BTreeSet<usize>> = args
                .iter()
                .map(|a| expr_origins(&a.expr, vars, ret_set, summaries, method_candidates))
                .collect();
            // Propagate all arg origins into any `inout` arguments (sound intra-procedural summary).
            let mut all_orig = BTreeSet::new();
            for ao in &arg_origs {
                all_orig.extend(ao.iter().copied());
            }
            if !all_orig.is_empty() {
                for a in args {
                    if a.mode == ArgMode::Inout {
                        if let Some(root) = expr_root_var(&a.expr) {
                            vars.entry(root).or_default().extend(all_orig.iter().copied());
                        }
                    }
                }
            }
            let resolved = if summaries.contains_key(callee) {
                Some(callee.as_str())
            } else {
                None
            };
            let mangled_owned;
            let lookup_key = if let Some(k) = resolved {
                Some(k)
            } else if let Some((h, t)) = callee.rsplit_once("::") {
                mangled_owned = flint_core::mangle_method_name(h, t);
                if summaries.contains_key(&mangled_owned) {
                    Some(mangled_owned.as_str())
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(k) = lookup_key {
                let mut out = BTreeSet::new();
                for &pidx in &summaries[k] {
                    if let Some(ao) = arg_origs.get(pidx) {
                        out.extend(ao.iter().copied());
                    }
                }
                out
            } else {
                all_orig
            }
        }
        ExprKind::MethodCall { receiver, method, args, .. } => {
            let recv_orig = expr_origins(receiver, vars, ret_set, summaries, method_candidates);
            let arg_origs: Vec<BTreeSet<usize>> = args
                .iter()
                .map(|a| expr_origins(&a.expr, vars, ret_set, summaries, method_candidates))
                .collect();
            let mut all_orig = recv_orig.clone();
            for ao in &arg_origs {
                all_orig.extend(ao.iter().copied());
            }
            // Conservatively propagate arg origins into receiver (may be `inout self` or `push`/`set`)
            // and into any `inout` args.
            if !all_orig.is_empty() {
                if let Some(rroot) = expr_root_var(receiver) {
                    vars.entry(rroot).or_default().extend(all_orig.iter().copied());
                }
                for a in args {
                    if a.mode == ArgMode::Inout {
                        if let Some(root) = expr_root_var(&a.expr) {
                            vars.entry(root).or_default().extend(all_orig.iter().copied());
                        }
                    }
                }
            }
            if matches!(
                method.as_str(),
                "as_slice"
                    | "slice"
                    | "as_bytes"
                    | "as_str"
                    | "unwrap"
                    | "unbox"
                    | "unwrap_or"
                    | "get"
                    | "as_ref"
                    | "pop"
                    | "pop_opt"
                    | "pop_move"
            ) {
                return all_orig;
            }
            if let Some(cands) = method_candidates.get(method) {
                if !cands.is_empty() && cands.iter().all(|c| summaries.contains_key(c)) {
                    let mut out = BTreeSet::new();
                    for c in cands {
                        for &pidx in &summaries[c] {
                            if pidx == 0 {
                                out.extend(recv_orig.iter().copied());
                            } else if let Some(ao) = arg_origs.get(pidx - 1) {
                                out.extend(ao.iter().copied());
                            }
                        }
                    }
                    return out;
                }
            }
            all_orig
        }
    }
}
