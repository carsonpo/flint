use super::super::types::{
    ResolvedFieldKind, extract_field_path, is_enum_ctor_callee, parse_buf_ctor,
    resolve_field_path_type,
};
use flint_core::Span;
use flint_syntax::*;
use std::collections::{BTreeMap, BTreeSet};

fn is_modeled_pure_method(method: &str) -> bool {
    matches!(
        method,
        "load_u32_le"
            | "load_u64_le"
            | "count"
            | "popcount"
            | "count_eq"
            | "eq"
            | "eq_mask"
            | "and"
            | "or"
            | "xor"
            | "movemask"
            | "any_nonzero"
            | "trailing_zeros"
            | "as_slice"
            | "slice"
            | "is_some"
            | "is_none"
            | "is_ok"
            | "is_err"
    )
}

fn is_modeled_pure_builtin_call(callee: &str) -> bool {
    matches!(
        callee,
        "u8x16::load"
            | "u8x32::load"
            | "u8x64::load"
            | "u8xN::load"
            | "u8x16::splat"
            | "u8x32::splat"
            | "u8x64::splat"
            | "u8xN::splat"
            | "u8xN::lanes"
            | "trailing_zeros"
            | "min"
            | "max"
            | "cmp_ord"
    )
}

/// P1.3 root validator: walks the ENTIRE verified function body AST and rejects any user function
/// call, `inout` call, or unmodeled method call (including `inout self` methods) outside top-level
/// statement / direct `let` / direct var-assign / direct `return` / tail-call positions, as well
/// as ANY nested call inside a call's arguments.
pub(in super::super) fn reject_nested_or_unsupported_calls(
    blk: &Block,
    params: &[Param],
    all_fns: &BTreeMap<String, &FnDecl>,
    specs: &BTreeMap<String, &FnDecl>,
    structs: &BTreeMap<String, &StructDecl>,
    enums: &BTreeMap<String, &EnumDecl>,
    methods: &BTreeMap<(String, String), &FnDecl>,
) -> Result<(), (Span, String)> {
    let mut var_struct_tys: BTreeMap<String, String> = BTreeMap::new();
    for p in params {
        if let TypeExpr::Named(st) = &p.ty {
            if structs.contains_key(st) {
                var_struct_tys.insert(p.name.clone(), st.clone());
            }
        }
    }
    fn collect_struct_vars(
        b: &Block,
        structs: &BTreeMap<String, &StructDecl>,
        map: &mut BTreeMap<String, String>,
    ) {
        for s in &b.stmts {
            match s {
                Stmt::Let { name, ty, init, .. } => {
                    if let Some(TypeExpr::Named(st)) = ty {
                        if structs.contains_key(st) {
                            map.insert(name.clone(), st.clone());
                            continue;
                        }
                    }
                    match &init.kind {
                        ExprKind::StructLit { name: st, .. } if structs.contains_key(st) => {
                            map.insert(name.clone(), st.clone());
                        }
                        ExprKind::Var(src) => {
                            if let Some(st) = map.get(src).cloned() {
                                map.insert(name.clone(), st);
                            }
                        }
                        _ => {}
                    }
                }
                Stmt::If { then_blk, else_blk, .. } => {
                    collect_struct_vars(then_blk, structs, map);
                    if let Some(eb) = else_blk {
                        collect_struct_vars(eb, structs, map);
                    }
                }
                Stmt::While { body, .. } | Stmt::ForRange { body, .. } | Stmt::Provide { body, .. } => {
                    collect_struct_vars(body, structs, map);
                }
                _ => {}
            }
        }
    }
    collect_struct_vars(blk, structs, &mut var_struct_tys);

    #[allow(clippy::too_many_arguments)]
    fn check_subexpr(
        expr: &Expr,
        all_fns: &BTreeMap<String, &FnDecl>,
        specs: &BTreeMap<String, &FnDecl>,
        structs: &BTreeMap<String, &StructDecl>,
        enums: &BTreeMap<String, &EnumDecl>,
        methods: &BTreeMap<(String, String), &FnDecl>,
        var_struct_tys: &BTreeMap<String, String>,
    ) -> Result<(), (Span, String)> {
        match &expr.kind {
            ExprKind::Call { callee, args, .. } => {
                for a in args {
                    if a.mode == ArgMode::Inout {
                        return Err((
                            expr.span,
                            format!(
                                "`inout` call to `{callee}` is only allowed as a standalone statement, direct `let`, direct assignment, or `return`"
                            ),
                        ));
                    }
                    check_subexpr(&a.expr, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                }
                if is_enum_ctor_callee(callee, enums) {
                    return Ok(());
                }
                if all_fns.contains_key(callee) {
                    return Err((
                        expr.span,
                        format!(
                            "nested call to `{callee}` inside an expression is not allowed in verified code; bind it in a separate `let` statement first"
                        ),
                    ));
                }
                if !is_modeled_pure_builtin_call(callee) && !specs.contains_key(callee) {
                    return Err((
                        expr.span,
                        format!("unsupported call `{callee}` inside verified expression"),
                    ));
                }
                Ok(())
            }
            ExprKind::MethodCall { receiver, method, args, .. } => {
                check_subexpr(receiver, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                for a in args {
                    if a.mode == ArgMode::Inout {
                        return Err((
                            expr.span,
                            format!("`inout` method call `.{method}()` is not allowed inside an expression"),
                        ));
                    }
                    check_subexpr(&a.expr, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                }
                if !is_modeled_pure_method(method) {
                    return Err((
                        expr.span,
                        format!("unsupported method call `.{method}()` in verified expression"),
                    ));
                }
                Ok(())
            }
            ExprKind::Binary { lhs, rhs, .. } => {
                check_subexpr(lhs, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                check_subexpr(rhs, all_fns, specs, structs, enums, methods, var_struct_tys)
            }
            ExprKind::Not(e)
            | ExprKind::Neg(e)
            | ExprKind::Deref(e)
            | ExprKind::Try(e)
            | ExprKind::Cast { expr: e, .. }
            | ExprKind::Field { base: e, .. } => {
                check_subexpr(e, all_fns, specs, structs, enums, methods, var_struct_tys)
            }
            ExprKind::Index { base, index } => {
                check_subexpr(base, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                check_subexpr(index, all_fns, specs, structs, enums, methods, var_struct_tys)
            }
            ExprKind::SliceRange { base, lo, hi } => {
                check_subexpr(base, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                check_subexpr(lo, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                check_subexpr(hi, all_fns, specs, structs, enums, methods, var_struct_tys)
            }
            ExprKind::If { cond, then_blk, else_blk } => {
                check_subexpr(cond, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                check_block(then_blk, all_fns, specs, structs, enums, methods, var_struct_tys, false)?;
                if let Some(eb) = else_blk {
                    check_block(eb, all_fns, specs, structs, enums, methods, var_struct_tys, false)?;
                }
                Ok(())
            }
            ExprKind::IfLet { scrutinee, then_blk, else_blk, .. } => {
                check_subexpr(scrutinee, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                check_block(then_blk, all_fns, specs, structs, enums, methods, var_struct_tys, false)?;
                if let Some(eb) = else_blk {
                    check_block(eb, all_fns, specs, structs, enums, methods, var_struct_tys, false)?;
                }
                Ok(())
            }
            ExprKind::Block(inner) => {
                check_block(inner, all_fns, specs, structs, enums, methods, var_struct_tys, false)
            }
            ExprKind::Match { scrutinee, arms } => {
                check_subexpr(scrutinee, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                for arm in arms {
                    if let Some(g) = &arm.guard {
                        check_subexpr(g, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                    }
                    check_subexpr(&arm.body, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                }
                Ok(())
            }
            ExprKind::EnumLit { payloads, .. } => {
                for p in payloads {
                    check_subexpr(p, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                }
                Ok(())
            }
            ExprKind::StructLit { fields, .. } => {
                for (_, fe) in fields {
                    check_subexpr(fe, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                }
                Ok(())
            }
            ExprKind::ArrayLit(elems) => {
                for e in elems {
                    check_subexpr(e, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                }
                Ok(())
            }
            ExprKind::ArrayRepeat { val, .. } => {
                check_subexpr(val, all_fns, specs, structs, enums, methods, var_struct_tys)
            }
            ExprKind::Forall { lo, hi, body, .. } | ExprKind::Exists { lo, hi, body, .. } => {
                check_subexpr(lo, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                check_subexpr(hi, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                check_subexpr(body, all_fns, specs, structs, enums, methods, var_struct_tys)
            }
            _ => Ok(()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_top_call_or_subexpr(
        expr: &Expr,
        all_fns: &BTreeMap<String, &FnDecl>,
        specs: &BTreeMap<String, &FnDecl>,
        structs: &BTreeMap<String, &StructDecl>,
        enums: &BTreeMap<String, &EnumDecl>,
        methods: &BTreeMap<(String, String), &FnDecl>,
        var_struct_tys: &BTreeMap<String, String>,
    ) -> Result<(), (Span, String)> {
        match &expr.kind {
            ExprKind::If { cond, then_blk, else_blk } => {
                check_subexpr(cond, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                check_block(then_blk, all_fns, specs, structs, enums, methods, var_struct_tys, true)?;
                if let Some(eb) = else_blk {
                    check_block(eb, all_fns, specs, structs, enums, methods, var_struct_tys, true)?;
                }
                return Ok(());
            }
            ExprKind::IfLet { scrutinee, then_blk, else_blk, .. } => {
                check_subexpr(scrutinee, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                check_block(then_blk, all_fns, specs, structs, enums, methods, var_struct_tys, true)?;
                if let Some(eb) = else_blk {
                    check_block(eb, all_fns, specs, structs, enums, methods, var_struct_tys, true)?;
                }
                return Ok(());
            }
            ExprKind::Match { scrutinee, arms } => {
                check_subexpr(scrutinee, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                for arm in arms {
                    if let Some(g) = &arm.guard {
                        check_subexpr(g, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                    }
                    check_top_call_or_subexpr(
                        &arm.body,
                        all_fns,
                        specs,
                        structs,
                        enums,
                        methods,
                        var_struct_tys,
                    )?;
                }
                return Ok(());
            }
            ExprKind::Block(inner) => {
                return check_block(inner, all_fns, specs, structs, enums, methods, var_struct_tys, true);
            }
            ExprKind::Call { callee, type_args, args }
                if all_fns.contains_key(callee)
                    || parse_buf_ctor(callee, type_args).is_some()
                    || matches!(callee.as_str(), "Buf::new" | "Buf::with_cap") =>
            {
                for a in args {
                    check_subexpr(&a.expr, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                }
                return Ok(());
            }
            ExprKind::StructLit { fields, .. } => {
                for (_, fe) in fields {
                    if let ExprKind::Call { callee, type_args, args } = &fe.kind {
                        if parse_buf_ctor(callee, type_args).is_some()
                            || matches!(callee.as_str(), "Buf::new" | "Buf::with_cap")
                        {
                            for a in args {
                                check_subexpr(
                                    &a.expr,
                                    all_fns,
                                    specs,
                                    structs,
                                    enums,
                                    methods,
                                    var_struct_tys,
                                )?;
                            }
                            continue;
                        }
                    }
                    check_subexpr(fe, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                }
                return Ok(());
            }
            ExprKind::MethodCall { receiver, method, args, .. } => {
                if matches!(method.as_str(), "push" | "pop" | "free") {
                    check_subexpr(receiver, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                    for a in args {
                        check_subexpr(&a.expr, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                    }
                    return Ok(());
                }
                let recv_st = extract_field_path(receiver).and_then(|(root, path)| {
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
                if recv_st.is_some_and(|st| methods.contains_key(&(st, method.clone()))) {
                    for a in args {
                        check_subexpr(&a.expr, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                    }
                    return Ok(());
                }
            }
            _ => {}
        }
        check_subexpr(expr, all_fns, specs, structs, enums, methods, var_struct_tys)
    }

    #[allow(clippy::too_many_arguments)]
    fn check_block(
        blk: &Block,
        all_fns: &BTreeMap<String, &FnDecl>,
        specs: &BTreeMap<String, &FnDecl>,
        structs: &BTreeMap<String, &StructDecl>,
        enums: &BTreeMap<String, &EnumDecl>,
        methods: &BTreeMap<(String, String), &FnDecl>,
        var_struct_tys: &BTreeMap<String, String>,
        allow_tail_call: bool,
    ) -> Result<(), (Span, String)> {
        for s in &blk.stmts {
            match s {
                Stmt::Let { init, .. } => {
                    check_top_call_or_subexpr(init, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                }
                Stmt::Assign { target, value, .. } => match target {
                    LValue::Var(_, _) | LValue::Field { .. } => {
                        check_top_call_or_subexpr(value, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                    }
                    LValue::Index { index, .. } | LValue::FieldIndex { index, .. } => {
                        check_subexpr(index, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                        check_subexpr(value, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                    }
                    LValue::Place(p, _) => {
                        check_subexpr(p, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                        if extract_field_path(p).is_some() {
                            check_top_call_or_subexpr(
                                value,
                                all_fns,
                                specs,
                                structs,
                                enums,
                                methods,
                                var_struct_tys,
                            )?;
                        } else {
                            check_subexpr(value, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                        }
                    }
                },
                Stmt::Return { value: Some(v), .. } => {
                    check_top_call_or_subexpr(v, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                }
                Stmt::Return { value: None, .. } => {}
                Stmt::Expr { expr, .. } => {
                    check_top_call_or_subexpr(expr, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                }
                Stmt::If { cond, then_blk, else_blk, .. } => {
                    check_subexpr(cond, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                    check_block(then_blk, all_fns, specs, structs, enums, methods, var_struct_tys, true)?;
                    if let Some(eb) = else_blk {
                        check_block(eb, all_fns, specs, structs, enums, methods, var_struct_tys, true)?;
                    }
                }
                Stmt::IfLet { scrutinee, then_blk, else_blk, .. } => {
                    check_subexpr(scrutinee, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                    check_block(then_blk, all_fns, specs, structs, enums, methods, var_struct_tys, true)?;
                    if let Some(eb) = else_blk {
                        check_block(eb, all_fns, specs, structs, enums, methods, var_struct_tys, true)?;
                    }
                }
                Stmt::While { cond, body, .. } => {
                    check_subexpr(cond, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                    check_block(body, all_fns, specs, structs, enums, methods, var_struct_tys, true)?;
                }
                Stmt::ForRange { lo, hi, body, .. } => {
                    check_subexpr(lo, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                    check_subexpr(hi, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                    check_block(body, all_fns, specs, structs, enums, methods, var_struct_tys, true)?;
                }
                Stmt::Provide { body, .. } => {
                    check_block(body, all_fns, specs, structs, enums, methods, var_struct_tys, true)?;
                }
                Stmt::Check { cond, .. } => {
                    check_subexpr(cond, all_fns, specs, structs, enums, methods, var_struct_tys)?;
                }
                Stmt::Assert { .. } | Stmt::Witness { .. } | Stmt::UseLemma { .. } => {}
                _ => {}
            }
        }
        if let Some(tail) = &blk.tail {
            if allow_tail_call {
                check_top_call_or_subexpr(tail, all_fns, specs, structs, enums, methods, var_struct_tys)?;
            } else {
                check_subexpr(tail, all_fns, specs, structs, enums, methods, var_struct_tys)?;
            }
        }
        Ok(())
    }

    check_block(blk, all_fns, specs, structs, enums, methods, &var_struct_tys, true)
}


/// Reject any call `callee(...)` inside a verified function's contracts or body where `callee`
/// is shadowed by a parameter, `let` binding, `for` variable, `forall` binder, or pattern binding.
/// Runs BEFORE `alpha_rename_fn_body` so local shadowing can never silently resolve to a global fn/builtin.
pub(in super::super) fn reject_shadowed_callee_calls(f: &FnDecl) -> Result<(), (Span, String)> {
    fn bind_pat(pat: &MatchPat, bound: &mut BTreeSet<String>) {
        match pat {
            MatchPat::Bind(name, _) => {
                if name != "_" {
                    bound.insert(name.clone());
                }
            }
            MatchPat::Variant { binds, .. } | MatchPat::Tuple(binds, _) => {
                for b in binds {
                    bind_pat(b, bound);
                }
            }
            MatchPat::Int(_, _) | MatchPat::Bool(_, _) | MatchPat::Wildcard(_) => {}
        }
    }

    fn check_expr(e: &Expr, bound: &BTreeSet<String>) -> Result<(), (Span, String)> {
        match &e.kind {
            ExprKind::Call { callee, args, .. } => {
                if !callee.contains("::") && bound.contains(callee) {
                    return Err((
                        e.span,
                        format!(
                            "cannot call local variable or parameter `{callee}` inside verified function"
                        ),
                    ));
                }
                for a in args {
                    check_expr(&a.expr, bound)?;
                }
                Ok(())
            }
            ExprKind::MethodCall { receiver, args, .. } => {
                check_expr(receiver, bound)?;
                for a in args {
                    check_expr(&a.expr, bound)?;
                }
                Ok(())
            }
            ExprKind::Binary { lhs, rhs, .. } => {
                check_expr(lhs, bound)?;
                check_expr(rhs, bound)
            }
            ExprKind::Not(x)
            | ExprKind::Neg(x)
            | ExprKind::Deref(x)
            | ExprKind::Try(x)
            | ExprKind::Cast { expr: x, .. }
            | ExprKind::Field { base: x, .. } => check_expr(x, bound),
            ExprKind::Index { base, index } => {
                check_expr(base, bound)?;
                check_expr(index, bound)
            }
            ExprKind::SliceRange { base, lo, hi } => {
                check_expr(base, bound)?;
                check_expr(lo, bound)?;
                check_expr(hi, bound)
            }
            ExprKind::If { cond, then_blk, else_blk } => {
                check_expr(cond, bound)?;
                check_block(then_blk, bound)?;
                if let Some(eb) = else_blk {
                    check_block(eb, bound)?;
                }
                Ok(())
            }
            ExprKind::IfLet { pat, scrutinee, then_blk, else_blk } => {
                check_expr(scrutinee, bound)?;
                let mut inner = bound.clone();
                bind_pat(pat, &mut inner);
                check_block(then_blk, &inner)?;
                if let Some(eb) = else_blk {
                    check_block(eb, bound)?;
                }
                Ok(())
            }
            ExprKind::Match { scrutinee, arms } => {
                check_expr(scrutinee, bound)?;
                for arm in arms {
                    let mut inner = bound.clone();
                    bind_pat(&arm.pat, &mut inner);
                    if let Some(g) = &arm.guard {
                        check_expr(g, &inner)?;
                    }
                    check_expr(&arm.body, &inner)?;
                }
                Ok(())
            }
            ExprKind::Block(b) => check_block(b, bound),
            ExprKind::StructLit { fields, .. } => {
                for (_, fe) in fields {
                    check_expr(fe, bound)?;
                }
                Ok(())
            }
            ExprKind::EnumLit { payloads, .. } => {
                for pe in payloads {
                    check_expr(pe, bound)?;
                }
                Ok(())
            }
            ExprKind::Forall { var, lo, hi, body, .. }
            | ExprKind::Exists { var, lo, hi, body, .. } => {
                check_expr(lo, bound)?;
                check_expr(hi, bound)?;
                let mut inner = bound.clone();
                if var != "_" {
                    inner.insert(var.clone());
                }
                check_expr(body, &inner)
            }
            ExprKind::Tuple(es) | ExprKind::ArrayLit(es) => {
                for x in es {
                    check_expr(x, bound)?;
                }
                Ok(())
            }
            ExprKind::ArrayRepeat { val, .. } => check_expr(val, bound),
            _ => Ok(()),
        }
    }

    fn check_block(blk: &Block, outer_bound: &BTreeSet<String>) -> Result<(), (Span, String)> {
        let mut bound = outer_bound.clone();
        for s in &blk.stmts {
            match s {
                Stmt::Let { name, init, .. } => {
                    check_expr(init, &bound)?;
                    if name != "_" {
                        bound.insert(name.clone());
                    }
                }
                Stmt::Assign { target, value, .. } => {
                    if let LValue::Index { index, .. } | LValue::FieldIndex { index, .. } = target {
                        check_expr(index, &bound)?;
                    } else if let LValue::Place(p, _) = target {
                        check_expr(p, &bound)?;
                    }
                    check_expr(value, &bound)?;
                }
                Stmt::Return { value: Some(v), .. }
                | Stmt::Check { cond: v, .. }
                | Stmt::Expr { expr: v, .. } => check_expr(v, &bound)?,
                Stmt::Assert { pred: v, witnesses, .. } => {
                    check_expr(v, &bound)?;
                    for w in witnesses {
                        check_expr(w, &bound)?;
                    }
                }
                Stmt::Witness { exprs, .. } => {
                    for w in exprs {
                        check_expr(w, &bound)?;
                    }
                }
                Stmt::If { cond, then_blk, else_blk, .. } => {
                    check_expr(cond, &bound)?;
                    check_block(then_blk, &bound)?;
                    if let Some(eb) = else_blk {
                        check_block(eb, &bound)?;
                    }
                }
                Stmt::IfLet { pat, scrutinee, then_blk, else_blk, .. } => {
                    check_expr(scrutinee, &bound)?;
                    let mut inner = bound.clone();
                    bind_pat(pat, &mut inner);
                    check_block(then_blk, &inner)?;
                    if let Some(eb) = else_blk {
                        check_block(eb, &bound)?;
                    }
                }
                Stmt::While { cond, invariants, decreases, body, .. } => {
                    check_expr(cond, &bound)?;
                    for inv in invariants {
                        check_expr(inv, &bound)?;
                    }
                    if let Some(dec) = decreases {
                        check_expr(dec, &bound)?;
                    }
                    check_block(body, &bound)?;
                }
                Stmt::WhileLet { pat, scrutinee, body, .. } => {
                    check_expr(scrutinee, &bound)?;
                    let mut inner = bound.clone();
                    bind_pat(pat, &mut inner);
                    check_block(body, &inner)?;
                }
                Stmt::ForRange { var, lo, hi, invariants, body, .. } => {
                    check_expr(lo, &bound)?;
                    check_expr(hi, &bound)?;
                    let mut inner = bound.clone();
                    if var != "_" {
                        inner.insert(var.clone());
                    }
                    for inv in invariants {
                        check_expr(inv, &inner)?;
                    }
                    check_block(body, &inner)?;
                }
                Stmt::Provide { body, .. }
                | Stmt::Scope { body, .. }
                | Stmt::Spawn { body, .. }
                | Stmt::Defer { body, .. } => check_block(body, &bound)?,
                Stmt::UseLemma { args, .. } => {
                    for a in args {
                        check_expr(a, &bound)?;
                    }
                }
                _ => {}
            }
        }
        if let Some(tail) = &blk.tail {
            check_expr(tail, &bound)?;
        }
        Ok(())
    }

    let mut bound = BTreeSet::new();
    for p in &f.params {
        if p.name != "_" {
            bound.insert(p.name.clone());
        }
    }
    for req in &f.requires {
        check_expr(req, &bound)?;
    }
    for ens in &f.ensures {
        check_expr(ens, &bound)?;
    }
    if let Some(dec) = &f.decreases {
        check_expr(dec, &bound)?;
    }
    check_block(&f.body, &bound)
}
