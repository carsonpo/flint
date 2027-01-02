//! Function, block, statement, linear-resource, and MVS view-escape checking.

use super::*;

pub(crate) fn block_exit_span(blk: &Block) -> Span {
    if blk.span.end > blk.span.start {
        Span::new(blk.span.end - 1, blk.span.end)
    } else {
        blk.span
    }
}

impl<'a> Checker<'a> {
    pub(crate) fn is_linear_ty(&self, ty: &Ty) -> bool {
        match ty {
            Ty::Struct(n) => self.structs.get(n).is_some_and(|s| s.is_linear),
            Ty::Enum(n) => self.enums.get(n).is_some_and(|e| e.is_linear),
            Ty::Buf(_) | Ty::Box(_) | Ty::AtomicU32 | Ty::AtomicU64 | Ty::AtomicBool => true,
            _ => false,
        }
    }

    pub(crate) fn is_view_ty(&self, ty: &Ty) -> bool {
        ty_contains_slice(ty, self.structs, self.enums)
    }

    /// True if a variable of type `ty` owns actual backing storage (`Buf`, `[N]T`, `Box`,
    /// or a struct/enum/tuple transitively containing one) — never true for POD scalar structs
    /// or borrowed `Slice<T>`/`SliceU8`/`Str` fat-pointer views.
    pub(crate) fn ty_owns_backing_memory(&self, ty: &Ty) -> bool {
        ty_owns_backing_in(ty, self.structs, self.enums)
    }

    /// Best-effort read-only type resolution for view-ownership analysis (emits no diagnostics).
    /// Used so scalar fields/indices/arguments (e.g. `d.code_off: usize`) are never mistaken
    /// for view carriers or backing buffers.
    pub(crate) fn expr_ty_hint(&self, expr: &Expr, env: &Env) -> Option<Ty> {
        match &expr.kind {
            ExprKind::Int(_) => Some(Ty::U64),
            ExprKind::Float(_, Some(true)) => Some(Ty::F32),
            ExprKind::Float(_, _) => Some(Ty::F64),
            ExprKind::Byte(_) => Some(Ty::U8),
            ExprKind::Bool(_) | ExprKind::Forall { .. } | ExprKind::Exists { .. } => Some(Ty::Bool),
            ExprKind::Str(_) => Some(Ty::Str),
            ExprKind::Embed { .. } => Some(Ty::SliceU8),
            ExprKind::Var(v) => env
                .vars
                .get(v)
                .map(|vi| vi.ty.clone())
                .or_else(|| self.consts.get(v).map(|(t, _)| t.clone())),
            ExprKind::Field { base, field } => {
                if field == "len" || field == "cap" {
                    return Some(Ty::Usize);
                }
                let bty = self.expr_ty_hint(base, env)?;
                match bty {
                    Ty::Struct(sname) => self.structs.get(&sname).and_then(|si| {
                        si.fields.iter().find(|(n, _, _)| n == field).map(|(_, t, _)| t.clone())
                    }),
                    Ty::Tuple(elems) => field.parse::<usize>().ok().and_then(|i| elems.get(i).cloned()),
                    _ => None,
                }
            }
            ExprKind::Index { base, .. } => {
                let bty = self.expr_ty_hint(base, env)?;
                match bty {
                    Ty::Buf(et) | Ty::Slice(et) | Ty::Array(et, _) => Some(*et),
                    Ty::SliceU8 | Ty::Str => Some(Ty::U8),
                    _ => None,
                }
            }
            ExprKind::Deref(inner) => match self.expr_ty_hint(inner, env)? {
                Ty::Box(inner_ty) => Some(*inner_ty),
                other => Some(other),
            },
            ExprKind::Try(inner) => match self.expr_ty_hint(inner, env)? {
                Ty::Enum(en) => self.enums.get(&en).and_then(|ei| {
                    ei.variants
                        .iter()
                        .find(|(vn, _, _)| vn == "Some" || vn == "Ok")
                        .and_then(|(_, ptys, _)| ptys.first().cloned())
                }),
                other => Some(other),
            },
            ExprKind::SliceRange { base, .. } => {
                let bty = self.expr_ty_hint(base, env)?;
                match bty {
                    Ty::Buf(et) | Ty::Slice(et) | Ty::Array(et, _) => {
                        if *et == Ty::U8 {
                            Some(Ty::SliceU8)
                        } else {
                            Some(Ty::Slice(et))
                        }
                    }
                    Ty::SliceU8 => Some(Ty::SliceU8),
                    Ty::Str => Some(Ty::Str),
                    _ => None,
                }
            }
            ExprKind::StructLit { name, .. } => Some(Ty::Struct(name.clone())),
            ExprKind::EnumLit { enum_name, .. } => Some(Ty::Enum(enum_name.clone())),
            ExprKind::Tuple(elems) => {
                let ts: Option<Vec<Ty>> = elems.iter().map(|e| self.expr_ty_hint(e, env)).collect();
                ts.map(Ty::Tuple)
            }
            ExprKind::ArrayLit(elems) => elems
                .first()
                .and_then(|e| self.expr_ty_hint(e, env))
                .map(|et| Ty::Array(Box::new(et), elems.len())),
            ExprKind::ArrayRepeat { val, len } => self
                .expr_ty_hint(val, env)
                .map(|et| Ty::Array(Box::new(et), *len)),
            ExprKind::Binary { op, lhs, .. } => match op {
                BinOp::Eq
                | BinOp::Ne
                | BinOp::Lt
                | BinOp::Le
                | BinOp::Gt
                | BinOp::Ge
                | BinOp::And
                | BinOp::Or
                | BinOp::Implies => Some(Ty::Bool),
                _ => self.expr_ty_hint(lhs, env),
            },
            ExprKind::Not(inner) | ExprKind::Neg(inner) => self.expr_ty_hint(inner, env),
            ExprKind::Cast { ty, .. } => resolve_ty(ty, self.structs, self.enums, self.target),
            ExprKind::Block(blk) => blk.tail.as_deref().and_then(|t| self.expr_ty_hint(t, env)),
            ExprKind::If { then_blk, else_blk, .. }
            | ExprKind::IfLet { then_blk, else_blk, .. } => then_blk
                .tail
                .as_deref()
                .and_then(|t| self.expr_ty_hint(t, env))
                .or_else(|| {
                    else_blk
                        .as_ref()
                        .and_then(|eb| eb.tail.as_deref())
                        .and_then(|t| self.expr_ty_hint(t, env))
                }),
            ExprKind::Match { arms, .. } => {
                arms.iter().find_map(|a| self.expr_ty_hint(&a.body, env))
            }
            ExprKind::Call { callee, args, .. } => {
                if let Some(sig) = self.fns.get(callee) {
                    return Some(sig.ret.clone());
                }
                if let Some(vi) = env.vars.get(callee) {
                    if let Ty::FnPtr(Some((_, ret_ty))) = &vi.ty {
                        return Some((**ret_ty).clone());
                    }
                }
                if callee == "Box::new" {
                    return args
                        .first()
                        .and_then(|a| self.expr_ty_hint(&a.expr, env))
                        .map(|t| Ty::Box(Box::new(t)));
                }
                if let Some((head, tail)) = callee.rsplit_once("::") {
                    if self.enums.contains_key(head) {
                        return Some(Ty::Enum(head.to_string()));
                    }
                    let mangled = flint_core::mangle_method_name(head, tail);
                    if let Some(sig) = self.fns.get(&mangled) {
                        return Some(sig.ret.clone());
                    }
                }
                None
            }
            ExprKind::MethodCall { receiver, method, .. } => {
                let rty = self.expr_ty_hint(receiver, env)?;
                match (&rty, method.as_str()) {
                    (Ty::Buf(et), "as_slice" | "slice") => {
                        if **et == Ty::U8 {
                            Some(Ty::SliceU8)
                        } else {
                            Some(Ty::Slice(et.clone()))
                        }
                    }
                    (Ty::Buf(et), "pop") => Some((**et).clone()),
                    (Ty::Buf(et), "pop_opt" | "pop_move") => self.find_option_ty(et),
                    (Ty::Box(inner), "get" | "as_ref" | "unbox") => Some((**inner).clone()),
                    (Ty::Str | Ty::SliceU8, "as_bytes") => Some(Ty::SliceU8),
                    (Ty::Struct(tn) | Ty::Enum(tn), m) => {
                        self.fns.get(&flint_core::mangle_method_name(tn, m)).map(|s| s.ret.clone())
                    }
                    _ => None,
                }
            }
        }
    }

    pub(crate) fn expr_owns_backing_memory(&self, expr: &Expr, env: &Env) -> bool {
        if let Some(ty) = self.expr_ty_hint(expr, env) {
            self.ty_owns_backing_memory(&ty)
        } else if let Some(path) = Self::expr_alias_path(expr) {
            let root = Self::path_root(&path);
            env.vars.get(root).is_some_and(|vi| self.ty_owns_backing_memory(&vi.ty))
        } else {
            false
        }
    }

    /// Collect all view/backing owners contributed by an expression `expr` whose resolved type is `ty`.
    pub(crate) fn collect_typed_arg_view_owners(
        &self,
        expr: &Expr,
        ty: &Ty,
        env: &Env,
        out: &mut BTreeSet<String>,
    ) {
        if self.is_view_ty(ty) {
            self.collect_expr_alias_owners(expr, env, out);
        }
        if self.ty_owns_backing_memory(ty) {
            if let Some(path) = Self::expr_alias_path(expr) {
                out.insert(path);
            }
            if !self.is_view_ty(ty) {
                self.collect_expr_alias_owners(expr, env, out);
            }
        }
    }

    /// Merge `new_owners` into variable `dst_root` if its type (or `target_ty`) can hold a view.
    pub(crate) fn record_view_owners_on_var(
        &self,
        dst_root: &str,
        target_ty: Option<&Ty>,
        new_owners: &BTreeSet<String>,
        env: &mut Env,
    ) {
        if new_owners.is_empty() {
            return;
        }
        let dst_can_hold_view = target_ty.is_some_and(|t| self.is_view_ty(t))
            || env.vars.get(dst_root).is_some_and(|vi| self.is_view_ty(&vi.ty));
        if !dst_can_hold_view {
            return;
        }
        let local_owner = new_owners.iter().find_map(|p| {
            let r = Self::path_root(p);
            if r != dst_root
                && env
                    .vars
                    .get(r)
                    .is_some_and(|ov| ov.owned && self.ty_owns_backing_memory(&ov.ty))
            {
                Some(r.to_string())
            } else {
                None
            }
        });
        if let Some(vi) = env.vars.get_mut(dst_root) {
            for owner in new_owners {
                if Self::path_root(owner) != dst_root {
                    vi.alias_owners.insert(owner.clone());
                }
            }
            if vi.borrow_local_owner.is_none() {
                vi.borrow_local_owner = local_owner;
            }
        }
    }

    /// Merge `new_owners` into the root variable of `target_expr` if its type or root can hold a view.
    pub(crate) fn record_view_owners_on_target(
        &self,
        target_expr: &Expr,
        target_ty: &Ty,
        new_owners: &BTreeSet<String>,
        env: &mut Env,
    ) {
        if let Some(dst_root) = expr_root_var(target_expr) {
            self.record_view_owners_on_var(&dst_root, Some(target_ty), new_owners, env);
        }
    }

    /// Returns a field-qualified alias path for an lvalue/place expression
    /// (e.g. `a` -> `"a"`, `sc.code_buf` -> `"sc.code_buf"`, `sc.lens[i]` -> `"sc.lens"`).
    /// Two paths conflict iff one is a dot-delimited prefix of the other (`paths_overlap`).
    pub(crate) fn expr_alias_path(expr: &Expr) -> Option<String> {
        match &expr.kind {
            ExprKind::Var(n) => Some(n.clone()),
            ExprKind::Field { base, field } => {
                if field == "len" || field == "cap" {
                    Self::expr_alias_path(base)
                } else {
                    Self::expr_alias_path(base).map(|b| format!("{b}.{field}"))
                }
            }
            ExprKind::Index { base, .. } | ExprKind::Deref(base) => Self::expr_alias_path(base),
            _ => None,
        }
    }

    pub(crate) fn paths_overlap(a: &str, b: &str) -> bool {
        if a == b {
            return true;
        }
        if a.len() < b.len() {
            b.as_bytes().get(a.len()) == Some(&b'.') && b.starts_with(a)
        } else {
            a.as_bytes().get(b.len()) == Some(&b'.') && a.starts_with(b)
        }
    }

    pub(crate) fn path_root(path: &str) -> &str {
        path.split('.').next().unwrap_or(path)
    }

    /// Collect every field-qualified backing path in `env` (local owned OR `inout`/borrowed param)
    /// whose backing memory `expr` may produce or hold a live view into.
    ///
    /// Type-based and exhaustive over `ExprKind`: no wildcard catch-all, so any new AST expression
    /// form must be classified explicitly. Scalar-typed subexpressions (e.g. `d.code_off: usize`)
    /// never contribute owners; any expression whose type can contain a view conservatively
    /// inherits all owners from its view-carrying and backing-memory inputs.
    pub(crate) fn collect_expr_alias_owners(
        &self,
        expr: &Expr,
        env: &Env,
        out: &mut BTreeSet<String>,
    ) {
        match &expr.kind {
            // Pure scalar / static literals & arithmetic: never borrow from local/mutable backing storage.
            ExprKind::Int(_)
            | ExprKind::Float(_, _)
            | ExprKind::Byte(_)
            | ExprKind::Bool(_)
            | ExprKind::Str(_)
            | ExprKind::Embed { .. }
            | ExprKind::Forall { .. }
            | ExprKind::Exists { .. }
            | ExprKind::Binary { .. }
            | ExprKind::Not(_)
            | ExprKind::Neg(_)
            | ExprKind::Cast { .. } => {}

            ExprKind::Var(v) => {
                if let Some(vi) = env.vars.get(v) {
                    out.extend(vi.alias_owners.iter().cloned());
                    if let Some(owner) = &vi.borrow_local_owner {
                        out.insert(owner.clone());
                    }
                }
            }
            ExprKind::Field { base, field } => {
                // Scalar fields (including `.len`, `.cap`, and integer struct fields) copy a value, not a view.
                if field == "len" || field == "cap" {
                    return;
                }
                if let Some(fty) = self.expr_ty_hint(expr, env) {
                    if !self.is_view_ty(&fty) && !self.ty_owns_backing_memory(&fty) {
                        return;
                    }
                }
                self.collect_expr_alias_owners(base, env, out);
            }
            ExprKind::Index { base, .. } => {
                if let Some(ety) = self.expr_ty_hint(expr, env) {
                    if !self.is_view_ty(&ety) && !self.ty_owns_backing_memory(&ety) {
                        return;
                    }
                }
                self.collect_expr_alias_owners(base, env, out);
            }
            ExprKind::Deref(inner) | ExprKind::Try(inner) => {
                self.collect_expr_alias_owners(inner, env, out);
            }
            ExprKind::SliceRange { base, .. } => {
                if self.expr_owns_backing_memory(base, env) {
                    if let Some(path) = Self::expr_alias_path(base) {
                        out.insert(path);
                    }
                }
                self.collect_expr_alias_owners(base, env, out);
            }
            ExprKind::MethodCall { receiver, method, args, .. } => match method.as_str() {
                "as_slice" | "slice" | "as_bytes" | "as_str" => {
                    if self.expr_owns_backing_memory(receiver, env) {
                        if let Some(path) = Self::expr_alias_path(receiver) {
                            out.insert(path);
                        }
                    }
                    self.collect_expr_alias_owners(receiver, env, out);
                }
                "unwrap" | "unbox" | "unwrap_or" | "get" | "as_ref" | "pop" | "pop_opt" | "pop_move" => {
                    let ret_may_hold_view = self
                        .expr_ty_hint(expr, env)
                        .is_none_or(|t| self.is_view_ty(&t));
                    if ret_may_hold_view {
                        self.collect_expr_alias_owners(receiver, env, out);
                        for a in args {
                            self.collect_expr_alias_owners(&a.expr, env, out);
                        }
                    }
                }
                _ => {
                    let resolved_method = self.expr_ty_hint(receiver, env).and_then(|rty| match rty {
                        Ty::Struct(tn) | Ty::Enum(tn) => Some(flint_core::mangle_method_name(&tn, method)),
                        _ => None,
                    });
                    let ret_is_view = match self.expr_ty_hint(expr, env) {
                        Some(ret_ty) => self.is_view_ty(&ret_ty),
                        None => {
                            let suffix = format!("{}{method}", flint_core::METHOD_MANGLE_SEP);
                            self.fns
                                .iter()
                                .any(|(k, sig)| k.ends_with(&suffix) && self.is_view_ty(&sig.ret))
                        }
                    };
                    if ret_is_view {
                        let summary = resolved_method
                            .as_deref()
                            .and_then(|k| self.fn_ret_borrows.get(k));
                        let borrow_recv = summary.is_none_or(|s| s.contains(&0));
                        if borrow_recv {
                            if self.expr_owns_backing_memory(receiver, env) {
                                if let Some(path) = Self::expr_alias_path(receiver) {
                                    out.insert(path);
                                }
                            }
                            self.collect_expr_alias_owners(receiver, env, out);
                        }
                        for (ai, a) in args.iter().enumerate() {
                            if summary.is_some_and(|s| !s.contains(&(ai + 1))) {
                                continue;
                            }
                            if self.expr_owns_backing_memory(&a.expr, env) {
                                if let Some(path) = Self::expr_alias_path(&a.expr) {
                                    out.insert(path);
                                }
                            }
                            self.collect_expr_alias_owners(&a.expr, env, out);
                        }
                    }
                }
            },
            ExprKind::StructLit { fields, .. } => {
                for (_, fe) in fields {
                    self.collect_expr_alias_owners(fe, env, out);
                }
            }
            ExprKind::EnumLit { payloads, .. } => {
                for p in payloads {
                    self.collect_expr_alias_owners(p, env, out);
                }
            }
            ExprKind::Tuple(elems) | ExprKind::ArrayLit(elems) => {
                for e in elems {
                    self.collect_expr_alias_owners(e, env, out);
                }
            }
            ExprKind::ArrayRepeat { val, .. } => {
                self.collect_expr_alias_owners(val, env, out);
            }
            ExprKind::If { then_blk, else_blk, .. } => {
                self.collect_block_alias_owners(then_blk, env, out);
                if let Some(eb) = else_blk {
                    self.collect_block_alias_owners(eb, env, out);
                }
            }
            ExprKind::IfLet { scrutinee, then_blk, else_blk, .. } => {
                self.collect_expr_alias_owners(scrutinee, env, out);
                self.collect_block_alias_owners(then_blk, env, out);
                if let Some(eb) = else_blk {
                    self.collect_block_alias_owners(eb, env, out);
                }
            }
            ExprKind::Block(blk) => {
                self.collect_block_alias_owners(blk, env, out);
            }
            ExprKind::Match { scrutinee, arms } => {
                self.collect_expr_alias_owners(scrutinee, env, out);
                for arm in arms {
                    self.collect_expr_alias_owners(&arm.body, env, out);
                }
            }
            ExprKind::Call { callee, args, .. } => {
                let mut resolved_fn: Option<String> = None;
                let mut ret_is_view = matches!(callee.as_str(), "Some" | "Ok" | "Err" | "Box::new")
                    || self
                        .expr_ty_hint(expr, env)
                        .is_some_and(|t| self.is_view_ty(&t))
                    || env
                        .vars
                        .get(callee)
                        .is_some_and(|vi| matches!(vi.ty, Ty::FnPtr(None)));
                if self.fns.contains_key(callee) {
                    resolved_fn = Some(callee.clone());
                } else if let Some((head, tail)) = callee.rsplit_once("::") {
                    if self.enums.contains_key(head)
                        && self.is_view_ty(&Ty::Enum(head.to_string()))
                    {
                        ret_is_view = true;
                    } else {
                        let mangled = flint_core::mangle_method_name(head, tail);
                        if self.fns.get(&mangled).is_some_and(|sig| self.is_view_ty(&sig.ret)) {
                            ret_is_view = true;
                            resolved_fn = Some(mangled);
                        }
                    }
                }
                if ret_is_view {
                    let summary = resolved_fn
                        .as_deref()
                        .and_then(|k| self.fn_ret_borrows.get(k));
                    for (ai, a) in args.iter().enumerate() {
                        if summary.is_some_and(|s| !s.contains(&ai)) {
                            continue;
                        }
                        if self.expr_owns_backing_memory(&a.expr, env) {
                            if let Some(path) = Self::expr_alias_path(&a.expr) {
                                out.insert(path);
                            }
                        }
                        self.collect_expr_alias_owners(&a.expr, env, out);
                    }
                }
            }
        }
    }

    pub(crate) fn collect_block_alias_owners(
        &self,
        blk: &Block,
        env: &Env,
        out: &mut BTreeSet<String>,
    ) {
        for s in &blk.stmts {
            if let Stmt::Let { init, .. } = s {
                self.collect_expr_alias_owners(init, env, out);
            }
        }
        if let Some(tail) = &blk.tail {
            self.collect_expr_alias_owners(tail, env, out);
        }
    }

    /// If `expr` produces a slice or view struct that borrows from a local owned `Buf`/struct/array
    /// variable in `env`, return that root owner variable's name so we can enforce escape & mutation safety.
    pub(crate) fn expr_local_borrow_owner(&self, expr: &Expr, env: &Env) -> Option<String> {
        let mut owners = BTreeSet::new();
        self.collect_expr_alias_owners(expr, env, &mut owners);
        owners.into_iter().find_map(|p| {
            let r = Self::path_root(&p);
            if env.vars.get(r).is_some_and(|vi| vi.owned && self.ty_owns_backing_memory(&vi.ty)) {
                Some(r.to_string())
            } else {
                None
            }
        })
    }

    pub(crate) fn invalidate_views_of_receiver(receiver: &Expr, env: &mut Env) {
        if let Some(recv_path) = Self::expr_alias_path(receiver) {
            let root = Self::path_root(&recv_path).to_string();
            for vi in env.vars.values_mut() {
                let overlaps_alias = vi.alias_owners.iter().any(|p| Self::paths_overlap(p, &recv_path));
                let overlaps_local = vi
                    .borrow_local_owner
                    .as_deref()
                    .is_some_and(|o| vi.alias_owners.is_empty() && Self::paths_overlap(o, &recv_path));
                if overlaps_alias || overlaps_local {
                    vi.invalidated_by = Some(root.clone());
                }
            }
        }
    }

    pub(crate) fn run_cleanups_down_to(&mut self, env: &mut Env, target_depth: usize) {
        if target_depth >= env.scopes.len() {
            return;
        }
        let scopes_to_run: Vec<Vec<CheckCleanup>> = env.scopes[target_depth..]
            .iter()
            .rev()
            .map(|sc| sc.cleanups.clone())
            .collect();
        for cleanups in scopes_to_run {
            for item in cleanups.into_iter().rev() {
                match item {
                    CheckCleanup::Defer(blk) => {
                        let prev_in_defer = env.in_defer;
                        env.in_defer = true;
                        let sc_depth = env.push_scope();
                        let outer: BTreeSet<String> = env.vars.keys().cloned().collect();
                        let _ = self.check_block(&blk, env);
                        self.run_cleanups_down_to(env, sc_depth);
                        env.pop_scope();
                        self.check_unconsumed_linear(
                            env,
                            Some(&outer),
                            block_exit_span(&blk),
                            "`defer` block exits here",
                        );
                        env.in_defer = prev_in_defer;
                    }
                    CheckCleanup::DropVar { name, struct_name, span } => {
                        let needs_drop = env
                            .vars
                            .get(&name)
                            .is_some_and(|vi| vi.is_linear && !vi.moved);
                        if needs_drop {
                            let drop_fn = flint_core::mangle_method_name(&struct_name, "drop");
                            if let Some(sig) = self.fns.get(&drop_fn).cloned() {
                                for eff in &sig.effects {
                                    if !env.effects.contains(eff) {
                                        self.diags.push(
                                            Diag::error(
                                                "F210",
                                                span,
                                                format!(
                                                    "automatic `drop` of `{name}: {struct_name}` requires effect `{eff}`, which caller does not declare"
                                                ),
                                            )
                                            .with_note(format!(
                                                "add `with {{ {eff} }}` to the enclosing function or wrap in `provide {{ {eff} = ... }}`"
                                            )),
                                        );
                                    }
                                }
                                if let Some(vi) = env.vars.get_mut(&name) {
                                    vi.moved = true;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    pub(crate) fn check_fn_named(&mut self, f: &FnDecl, sig_key: &str, drop_self_var: Option<String>) {
        // The same condition as `is_verified_fn_decl` in `flint-proof`.
        self.in_proved_fn = f.is_spec
            || f.proof.is_some()
            || f.decreases.is_some()
            || !f.requires.is_empty()
            || !f.ensures.is_empty();
        let sig = self.fns[sig_key].clone();
        let mut vars = BTreeMap::new();
        let mut param_drops = Vec::new();
        for ((mode, name, ty), p_ast) in sig.params.iter().zip(f.params.iter()) {
            let is_mut = matches!(mode, ParamMode::Inout | ParamMode::Move);
            let owned = matches!(mode, ParamMode::Move);
            // `move` linear params transfer the linear obligation to the callee;
            // the callee MUST forward (`move x`), return `x`, call `consume(move x)`, or rely on `drop`.
            let is_lin = owned && self.is_linear_ty(ty);
            if is_lin && drop_self_var.as_deref() != Some(name.as_str()) {
                if let Ty::Struct(sn) = ty {
                    if self.fns.contains_key(&flint_core::mangle_method_name(sn, "drop")) {
                        param_drops.push(CheckCleanup::DropVar {
                            name: name.clone(),
                            struct_name: sn.clone(),
                            span: p_ast.span,
                        });
                    }
                }
            }
            vars.insert(name.clone(), VarInfo::from_ty(ty.clone(), is_mut, owned, is_lin, p_ast.span));
        }
        let mut env = Env::new(vars, sig.effects, sig.ret.clone(), drop_self_var);
        for pd in param_drops {
            env.push_cleanup(pd);
        }
        if f.spec_mode == SpecMode::NoBody {
            return;
        }
        let tail_ty = self.check_block_expected(&f.body, Some(&sig.ret), &mut env);
        // If tail expression is a linear variable being returned, mark it consumed!
        if let Some(tail) = &f.body.tail {
            if let ExprKind::Var(v) = &tail.kind {
                if let Some(info) = env.vars.get_mut(v) {
                    if info.is_linear {
                        info.moved = true;
                        info.move_span = Some(tail.span);
                    }
                }
            }
            if self.is_view_ty(&sig.ret) {
                if let Some(owner) = self.expr_local_borrow_owner(tail, &env) {
                    self.diags.push(Diag::error(
                        "F223",
                        tail.span,
                        format!(
                            "cannot return borrowed slice/view referencing local `{owner}` (would dangle)"
                        ),
                    ));
                }
            }
        }
        // Run lexical defers & automatic `drop` hooks on normal function exit, then verify F222.
        if !block_always_returns(&f.body) {
            self.run_cleanups_down_to(&mut env, 0);
            if let Some(ref dsv) = env.drop_self_var {
                if let Some(info) = env.vars.get_mut(dsv) {
                    info.moved = true;
                }
            }
            self.check_unconsumed_linear(&env, None, block_exit_span(&f.body), "scope exits here");
        }

        if sig.ret != Ty::Void
            && f.body.tail.is_some()
            && !block_always_returns(&f.body)
            && !types_compat(&tail_ty, &sig.ret)
        {
            let tail_span = f.body.tail.as_ref().map(|t| t.span).unwrap_or(f.body.span);
            self.diags.push(
                Diag::error(
                    "F201",
                    tail_span,
                    format!("function `{}` returns `{tail_ty}`, expected `{}`", f.name, sig.ret),
                )
                .with_primary_label(format!("expected `{}`, found `{tail_ty}`", sig.ret))
                .with_secondary_label(
                    f.sig_span,
                    format!("function `{}` expects return type `{}`", f.name, sig.ret),
                ),
            );
        }
    }

    pub(crate) fn check_unconsumed_linear(
        &mut self,
        env: &Env,
        outer_keys: Option<&BTreeSet<String>>,
        exit_span: Span,
        exit_label: &str,
    ) {
        for (name, info) in &env.vars {
            if let Some(outer) = outer_keys {
                if outer.contains(name) {
                    continue;
                }
            }
            if info.is_linear && !info.moved {
                let mut d = Diag::error(
                    "F222",
                    exit_span,
                    format!("linear value `{name}` (`{}`) dropped without being consumed", info.ty),
                )
                .with_primary_label(format!("{exit_label} without consuming `{name}`"))
                .with_secondary_label(info.decl_span, format!("linear value `{name}` created here"));

                match &info.ty {
                    Ty::Buf(_) => {
                        d = d.with_help(format!(
                            "free it before exiting scope: `{name}.free()` (or return `{name}`)"
                        ));
                    }
                    Ty::Box(_) => {
                        d = d.with_help(format!(
                            "free or unwrap it before exiting scope: `{name}.free()` or `{name}.unbox()` (or return `{name}`)"
                        ));
                    }
                    Ty::Enum(_) => {
                        d = d.with_help(format!(
                            "destructure it with `match {name} {{ ... }}` or `?`, pass via `move`, or return `{name}`"
                        ));
                    }
                    Ty::Struct(sname) => {
                        if let Some(consumer) = self.find_linear_consumer(sname) {
                            d = d.with_help(format!(
                                "consume it before exiting scope: `{consumer}(move {name})` (or return `{name}`)"
                            ));
                        } else {
                            d = d.with_help(format!(
                                "pass it via `move` to a consuming function (e.g. `consume(move {name})`) or return `{name}`"
                            ));
                        }
                    }
                    _ => {
                        d = d.with_help(format!(
                            "pass `{name}` via `move` to a consuming function or return it"
                        ));
                    }
                }
                self.diags.push(d);
            }
        }
    }

    pub(crate) fn check_test(&mut self, t: &TestDecl) {
        self.in_proved_fn = false;
        let mut env = Env::new(BTreeMap::new(), BTreeSet::new(), Ty::Void, None);
        let _ = self.check_block(&t.body, &mut env);
        if !block_always_returns(&t.body) {
            self.run_cleanups_down_to(&mut env, 0);
            self.check_unconsumed_linear(&env, None, block_exit_span(&t.body), "test exits here");
        }
    }

    /// Check a loop body to fixpoint over outer variables' view-ownership and invalidation sets,
    /// so back-edge aliasing (`s = a.as_slice()` at loop end used at loop top on iteration 2)
    /// and back-edge UAF (`a.push(1)` at loop end invalidating outer `s` read at loop top)
    /// are caught soundly without penalizing loops whose outer view sets do not grow.
    ///
    /// The same fixpoint finds the loop counters: variables changed in the loop that stay at or below
    /// `COUNTER_MAX`. It assumes this for each candidate and drops a candidate if an assignment does
    /// not keep the bound (see `note_loop_assignment`).
    #[allow(clippy::too_many_arguments)]
    fn check_loop_body_with_view_fixpoint(
        &mut self,
        body: &Block,
        base_body_env: &Env,
        outer_keys: &BTreeSet<String>,
        skip_var: Option<&str>,
        sc_depth: usize,
        mutated: &BTreeSet<String>,
        proven_len_facts: &BTreeMap<String, bool>,
        cond: Option<&Expr>,
    ) -> (Env, LoopCounters) {
        let mut seed = base_body_env.clone();
        let mut counters = LoopCounters::default();
        for v in mutated {
            if let Some(vi) = seed.vars.get(v) {
                if matches!(vi.ty, Ty::Usize | Ty::U64) && vi.interval.1 <= COUNTER_MAX {
                    let shrinks = vi.interval.1 < COUNTER_MAX && loop_var_seems_to_shrink(v, body);
                    let bound = if shrinks { vi.interval.1 } else { COUNTER_MAX };
                    counters.bounds.insert(v.clone(), bound);
                }
                // `le_slice` / `len_of`: true before the loop. Keep the fact if the shape of the
                // assignments proves it; otherwise check each assignment.
                if let Some(sl) = vi.le_slice.as_ref().or(vi.len_of.as_ref()) {
                    let proven = proven_len_facts.get(v);
                    let fact = LenFact {
                        slice: sl.clone(),
                        strict: proven == Some(&true) && vi.slice_margin.contains_key(sl),
                        checked: proven.is_some(),
                    };
                    counters.len_facts.insert(v.clone(), fact);
                }
            }
        }
        loop {
            for v in mutated {
                if skip_var == Some(v.as_str()) {
                    continue;
                }
                if let Some(vi) = seed.vars.get_mut(v) {
                    counters.restore(v, vi);
                }
            }
            forget_reassigned_slices(mutated, body, &mut seed);
            let diag_mark = self.diags.len();
            let bounds_mark = self.bounds_sites.len();
            let proven_mark = self.proven_bounds_checks;
            let rt_mark = self.runtime_guarded_bounds;
            let spawns_mark = self.proven_disjoint_spawns;
            let unsafe_mark = self.unsafe_blocks;
            let mut run_env = seed.clone();
            if let Some(cond) = cond {
                self.narrow_cond(cond, true, &mut run_env, false);
            }
            self.loop_counters.push(counters.clone());
            self.check_block(body, &mut run_env);
            if !block_always_exits(body) {
                self.run_cleanups_down_to(&mut run_env, sc_depth);
                self.check_unconsumed_linear(
                    &run_env,
                    Some(outer_keys),
                    block_exit_span(body),
                    "loop iteration ends here",
                );
            }
            let mut grew = false;
            for k in outer_keys {
                if skip_var == Some(k.as_str()) {
                    continue;
                }
                if let (Some(dst), Some(src)) = (seed.vars.get_mut(k), run_env.vars.get(k)) {
                    for p in &src.alias_owners {
                        if buf_path_in_outer(p, outer_keys) && dst.alias_owners.insert(p.clone()) {
                            grew = true;
                        }
                    }
                    if dst.borrow_local_owner.is_none() {
                        if let Some(o) =
                            src.borrow_local_owner.as_ref().filter(|o| outer_keys.contains(*o))
                        {
                            dst.borrow_local_owner = Some(o.clone());
                            grew = true;
                        }
                    }
                    if dst.invalidated_by.is_none() {
                        if let Some(inv) = src.invalidated_by.clone() {
                            dst.invalidated_by = Some(inv);
                            grew = true;
                        }
                    }
                }
            }
            let kept = self.loop_counters.pop().unwrap_or_default();
            if kept != counters {
                counters = kept;
                grew = true;
            }
            if !grew {
                return (run_env, counters);
            }
            self.diags.truncate(diag_mark);
            self.bounds_sites.truncate(bounds_mark);
            self.proven_bounds_checks = proven_mark;
            self.runtime_guarded_bounds = rt_mark;
            self.proven_disjoint_spawns = spawns_mark;
            self.unsafe_blocks = unsafe_mark;
        }
    }

    /// `var` gets a value with interval `value` (`None` = unknown): remove the assumptions of the
    /// enclosing loops that this breaks. Return the interval to record for `var`.
    pub(crate) fn note_loop_assignment(&mut self, var: &str, value: Option<(u64, u64)>) -> Option<(u64, u64)> {
        // A small step above `COUNTER_MAX` is permitted (see there).
        let value = value.map(|(lo, hi)| {
            if hi <= COUNTER_MAX + MAX_LOOP_STEP { (lo.min(COUNTER_MAX), hi.min(COUNTER_MAX)) } else { (lo, hi) }
        });
        for frame in &mut self.loop_counters {
            if let Some(bound) = frame.bounds.get_mut(var) {
                match value {
                    Some((_, hi)) if hi <= *bound => {}
                    Some((_, hi)) if hi <= COUNTER_MAX => *bound = COUNTER_MAX,
                    _ => {
                        frame.bounds.remove(var);
                    }
                }
            }
        }
        value
    }

    /// A callee can change `var` through `inout`: no assumption about it survives.
    pub(crate) fn note_inout_change(&mut self, var: &str) {
        for frame in &mut self.loop_counters {
            frame.bounds.remove(var);
            frame.len_facts.remove(var);
        }
    }

    pub(crate) fn check_block(&mut self, blk: &Block, env: &mut Env) -> Ty {
        self.check_block_expected(blk, None, env)
    }

    pub(crate) fn check_block_expected(
        &mut self,
        blk: &Block,
        expected: Option<&Ty>,
        env: &mut Env,
    ) -> Ty {
        for stmt in &blk.stmts {
            self.check_stmt(stmt, env);
        }
        if let Some(tail) = &blk.tail {
            self.check_expr_expected(tail, expected, env)
        } else {
            Ty::Void
        }
    }

    pub(crate) fn check_stmt(&mut self, stmt: &Stmt, env: &mut Env) {
        match stmt {
            Stmt::Let { is_mut, name, ty, init, span } => {
                let resolved_ann = if let Some(te) = ty {
                    match resolve_ty(te, self.structs, self.enums, self.target) {
                        Some(t) => Some(t),
                        None => {
                            self.diags.push(unknown_type_diag(
                                te,
                                *span,
                                &format!("unknown type `{}`", format_type_expr(te)),
                                self.structs,
                                self.enums,
                            ));
                            Some(Ty::Error)
                        }
                    }
                } else {
                    None
                };
                let init_ty = self.check_expr_expected(init, resolved_ann.as_ref(), env);
                let final_ty = if let Some(t) = resolved_ann {
                    if !t.is_error() && !types_compat(&init_ty, &t) {
                        self.diags.push(
                            Diag::error(
                                "F201",
                                init.span,
                                format!("cannot initialize `{name}: {t}` with `{init_ty}`"),
                            )
                            .with_primary_label(format!("expected `{t}`, found `{init_ty}`")),
                        );
                    }
                    t
                } else {
                    init_ty.clone()
                };

                // Guardrail 1: prevent copying or moving a borrowed linear value (e.g. `let s2 = s` where `s` is borrowed)
                // or extracting a linear `Buf<T>` field out of a struct (`let b = s.keys`).
                if self.is_linear_ty(&final_ty) {
                    match &init.kind {
                        ExprKind::Var(src_v) => {
                            if let Some(sv) = env.vars.get_mut(src_v) {
                                if !sv.owned {
                                    self.diags.push(
                                        Diag::error(
                                            "F220",
                                            init.span,
                                            format!("cannot move or copy borrowed linear value `{src_v}`"),
                                        )
                                        .with_help(format!("declare parameter `{src_v}` as `move` if ownership transfer is intended")),
                                    );
                                } else if sv.is_linear {
                                    sv.moved = true;
                                    sv.move_span = Some(init.span);
                                }
                            }
                        }
                        ExprKind::Field { .. } => {
                            self.diags.push(Diag::error(
                                "F220",
                                init.span,
                                "cannot move or copy linear field out of struct",
                            ));
                        }
                        ExprKind::Index { .. } => {
                            self.diags.push(Diag::error(
                                "F220",
                                init.span,
                                "cannot copy linear element out of buffer/slice; use `.pop()` or borrow a field",
                            ));
                        }
                        _ => {}
                    }
                } else if let ExprKind::Var(src_v) = &init.kind {
                    if let Some(sv) = env.vars.get_mut(src_v) {
                        if sv.is_linear {
                            sv.moved = true;
                            sv.move_span = Some(init.span);
                        }
                    }
                }

                // Verify refined range on initialization!
                if !init_ty.is_error() {
                    if let Ty::RefinedUsize { lo, hi } = &final_ty {
                        let init_iv = match &init_ty {
                            Ty::RefinedUsize { lo: ilo, hi: ihi } => Some((*ilo, *ihi)),
                            _ => self.expr_interval(init, env),
                        };
                        match init_iv {
                            Some((ilo, ihi)) if ilo >= *lo && ihi <= *hi => {
                                self.proven_bounds_checks += 1;
                            }
                            other => {
                                let iv_desc = format_opt_interval(other);
                                self.diags.push(
                                    Diag::error(
                                        "F302",
                                        init.span,
                                        format!(
                                            "initializer for `{name}: usize in {lo}..={hi}` not proven in range"
                                        ),
                                    )
                                    .with_note(format!(
                                        "prover deduced interval {iv_desc}, which does not prove `{lo} <= value <= {hi}`"
                                    ))
                                    .with_help(format!(
                                        "guard with `if value >= {lo} && value <= {hi} {{ ... }}`"
                                    )),
                                );
                            }
                        }
                    }
                }

                let is_lin = self.is_linear_ty(&final_ty);
                // Prevent shadowing an unconsumed linear variable with the same name
                if let Some(prev) = env.vars.get(name) {
                    if prev.is_linear && !prev.moved {
                        self.diags.push(
                            Diag::error(
                                "F222",
                                *span,
                                format!("shadowing unconsumed linear resource `{name}` leaks it"),
                            )
                            .with_primary_label(format!("rebinding `{name}` here drops the previous linear value"))
                            .with_secondary_label(prev.decl_span, format!("previous linear value `{name}` created here"))
                            .with_help(format!("consume or move `{name}` before rebinding the same name")),
                        );
                    }
                }
                let final_ty = if final_ty == Ty::FloatLit {
                    Ty::F64
                } else if matches!(final_ty, Ty::IntLit128(_)) {
                    Ty::U128
                } else {
                    final_ty
                };
                let mut info = VarInfo::from_ty(final_ty, *is_mut, true, is_lin, *span);
                if !matches!(info.ty, Ty::RefinedUsize { .. }) {
                    if let Some(iv) = fit_interval(self.expr_interval(init, env), &info.ty) {
                        info.interval = iv;
                        info.interval_span = Some(*span);
                    }
                }
                if let Some(sl) = self.expr_bounded_by_slice_len(init, env) {
                    info.le_slice = Some(sl);
                }
                if let Some(path) = expr_len_of(init, env) {
                    info.len_of = Some(path.clone());
                    if info.le_slice.is_none() {
                        info.le_slice = Some(path);
                    }
                }
                if let Some(path) = expr_minus_one_of(init, env) {
                    info.minus_one_of = Some(path);
                }
                if let Some(path) = self.expr_strictly_lt_buf(init, env) {
                    let e = info.slice_margin.entry(path.clone()).or_insert(0);
                    *e = (*e).max(1);
                    info.guard_span.insert(path.clone(), init.span);
                    info.le_slice = Some(path);
                }
                if let Some((path, hi_v)) = expr_midpoint_lt_buf(init, env) {
                    let e = info.slice_margin.entry(path.clone()).or_insert(0);
                    *e = (*e).max(1);
                    info.le_slice = Some(path);
                    info.lt_var = Some(hi_v);
                }
                // Propagate proven `SymExpr` bounds from `init` to the newly bound variable (e.g. `let idx = a + b`).
                if let Some(sym) = self.expr_to_sym(init, env) {
                    for ((e, sl), binfo) in &env.sym_bounds {
                        if e == &sym {
                            let prev = info.slice_margin.get(sl).copied().unwrap_or(0);
                            if prev < binfo.margin {
                                info.slice_margin.insert(sl.clone(), binfo.margin);
                                info.guard_span.insert(sl.clone(), binfo.span);
                                if binfo.is_dynamic {
                                    info.dynamic_guard_margin.insert(sl.clone());
                                }
                            }
                            if info.le_slice.is_none() {
                                info.le_slice = Some(sl.clone());
                            }
                        }
                    }
                    if info.le_slice.is_none() {
                        if let Some((_, sl)) = env.sym_le_slice.iter().find(|(e, _)| e == &sym) {
                            info.le_slice = Some(sl.clone());
                        }
                    }
                }
                let init_is_nonzero = self.is_expr_nonzero(init, env);
                // `Buf*::zeros(N)` with constant `N > 0` starts proven non-empty
                if let ExprKind::Call { callee, args, .. } = &init.kind {
                    if parse_buf_ctor_name(callee).is_some_and(|(_, m)| m == "zeros")
                        || callee == "Buf::zeros"
                    {
                        if let Some(a0) = args.first() {
                            if self.expr_interval(&a0.expr, env).is_some_and(|(lo, _)| lo >= 1) {
                                env.nonempty_bufs.insert(name.clone());
                            }
                        }
                    }
                }
                if self.is_view_ty(&info.ty) {
                    info.borrow_local_owner = self.expr_local_borrow_owner(init, env);
                    self.collect_expr_alias_owners(init, env, &mut info.alias_owners);
                }
                if info.is_linear {
                    if let Ty::Struct(ref sn) = info.ty {
                        if self.fns.contains_key(&flint_core::mangle_method_name(sn, "drop")) {
                            env.push_cleanup(CheckCleanup::DropVar {
                                name: name.clone(),
                                struct_name: sn.clone(),
                                span: *span,
                            });
                        }
                    }
                }
                // Shadowing `name` must invalidate any existing `SymExpr` / `non_zero` facts referencing the outer `name`.
                invalidate_var_facts(name, env);
                env.vars.insert(name.clone(), info);
                if init_is_nonzero {
                    env.non_zero.insert(name.clone());
                }
                env.spawn_outer_vars.remove(name);
            }

            Stmt::Defer { body, .. } => {
                env.push_cleanup(CheckCleanup::Defer(body.clone()));
            }

            Stmt::Assign { target, value, span } => {
                let expected_rhs: Option<Ty> = match target {
                    LValue::Var(name, _) => env.vars.get(name).map(|vi| vi.ty.clone()),
                    LValue::Field { base, field, .. } => {
                        if let Some(info) = env.vars.get(base) {
                            if let Ty::Struct(sname) = &info.ty {
                                self.structs.get(sname).and_then(|si| {
                                    si.fields.iter().find(|(n, _, _)| n == field).map(|(_, t, _)| t.clone())
                                })
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                    LValue::Index { base, .. } => env.vars.get(base).and_then(|vi| match &vi.ty {
                        Ty::Buf(et) | Ty::Slice(et) | Ty::Array(et, _) => Some((**et).clone()),
                        Ty::SliceU8 => Some(Ty::U8),
                        _ => None,
                    }),
                    LValue::FieldIndex { base, field, .. } => {
                        if let Some(info) = env.vars.get(base) {
                            if let Ty::Struct(sname) = &info.ty {
                                self.structs.get(sname).and_then(|si| {
                                    si.fields.iter().find(|(n, _, _)| n == field).and_then(|(_, t, _)| match t {
                                        Ty::Buf(et) | Ty::Slice(et) | Ty::Array(et, _) => Some((**et).clone()),
                                        Ty::SliceU8 => Some(Ty::U8),
                                        _ => None,
                                    })
                                })
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                    LValue::Place(_, _) => None,
                };
                let val_ty = self.check_expr_expected(value, expected_rhs.as_ref(), env);
                let val_interval = self.expr_interval(value, env);
                match target {
                    LValue::Var(name, vspan) => {
                        if env.in_spawn && env.spawn_outer_vars.contains(name) {
                            self.diags.push(Diag::error(
                                "F221",
                                *vspan,
                                format!("cannot mutate outer scalar `{name}` from inside `spawn`"),
                            ));
                        }
                        if let Some(info) = env.vars.get(name).cloned() {
                            if info.is_linear && !info.moved {
                                self.diags.push(
                                    Diag::error(
                                        "F222",
                                        *vspan,
                                        format!("cannot overwrite unconsumed linear resource `{name}`"),
                                    )
                                    .with_secondary_label(info.decl_span, format!("linear value `{name}` created here"))
                                    .with_help(format!("consume `{name}` before assigning a new value")),
                                );
                            }
                            if !info.is_mut {
                                self.diags.push(
                                    Diag::error(
                                        "F220",
                                        *vspan,
                                        format!("cannot assign to immutable variable `{name}`"),
                                    )
                                    .with_secondary_label(info.decl_span, format!("`{name}` declared immutable here"))
                                    .with_help(format!("declare it as `let mut {name} = ...` or `inout {name}`")),
                                );
                            }
                            if !types_compat(&val_ty, &info.ty) {
                                self.diags.push(
                                    Diag::error(
                                        "F201",
                                        *span,
                                        format!("cannot assign `{val_ty}` to `{name}: {}`", info.ty),
                                    )
                                    .with_primary_label(format!("expected `{}`, found `{val_ty}`", info.ty)),
                                );
                            }
                            if !val_ty.is_error() {
                                if let Ty::RefinedUsize { lo, hi } = info.ty {
                                    let eff_iv = match val_ty {
                                        Ty::RefinedUsize { lo: ilo, hi: ihi } => Some((ilo, ihi)),
                                        _ => val_interval,
                                    };
                                    match eff_iv {
                                        Some((ilo, ihi)) if ilo >= lo && ihi <= hi => {
                                            self.proven_bounds_checks += 1;
                                        }
                                        other => {
                                            let iv_desc = format_opt_interval(other);
                                            self.diags.push(
                                                Diag::error(
                                                    "F302",
                                                    *span,
                                                    format!(
                                                        "assignment to `{name}: usize in {lo}..={hi}` not proven in range"
                                                    ),
                                                )
                                                .with_note(format!(
                                                    "prover deduced interval {iv_desc}, which does not prove `{lo} <= value <= {hi}`"
                                                )),
                                            );
                                        }
                                    }
                                } else if env.vars.contains_key(name) {
                                    let new_lt = self.expr_strictly_lt_buf(value, env);
                                    let new_len_of = expr_len_of(value, env);
                                    let new_m1 = expr_minus_one_of(value, env);
                                    let val_is_nz = self.is_expr_nonzero(value, env);
                                    // Sound forward-step preservation: if `base: usize|u64` satisfies
                                    // `base + m <= sl.len` and we assign `base + k` with `k <= m` into
                                    // a `usize|u64` variable, then `base + k` cannot wrap and satisfies
                                    // `base + k <= sl.len` (with remaining margin `m - k`).
                                    let mut step_le_slice: Option<String> = None;
                                    let mut step_margins: Vec<(String, u64, Option<Span>, bool)> = Vec::new();
                                    if matches!(info.ty, Ty::Usize | Ty::U64) {
                                        let base_and_k: Option<(&str, u64)> = match &value.kind {
                                            ExprKind::Var(bv) => Some((bv.as_str(), 0)),
                                            ExprKind::Binary { op: BinOp::Add, lhs, rhs } => {
                                                if let (ExprKind::Var(bv), Some(k)) =
                                                    (&lhs.kind, self.expr_const_u64_ctx(rhs, env))
                                                {
                                                    Some((bv.as_str(), k))
                                                } else if let (Some(k), ExprKind::Var(bv)) =
                                                    (self.expr_const_u64_ctx(lhs, env), &rhs.kind)
                                                {
                                                    Some((bv.as_str(), k))
                                                } else {
                                                    None
                                                }
                                            }
                                            _ => None,
                                        };
                                        if let Some((bv, k)) = base_and_k {
                                            if let Some(binfo) = env.vars.get(bv) {
                                                if matches!(binfo.ty, Ty::Usize | Ty::U64) {
                                                    if k == 0 {
                                                        step_le_slice = binfo.le_slice.clone();
                                                    }
                                                    for (sl, &m) in &binfo.slice_margin {
                                                        if m >= k {
                                                            if step_le_slice.is_none() {
                                                                step_le_slice = Some(sl.clone());
                                                            }
                                                            let rem = m - k;
                                                            if rem >= 1 {
                                                                step_margins.push((
                                                                    sl.clone(),
                                                                    rem,
                                                                    binfo.guard_span.get(sl).copied(),
                                                                    binfo.dynamic_guard_margin.contains(sl),
                                                                ));
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    let new_borrow_owner = if self.is_view_ty(&info.ty) {
                                        self.expr_local_borrow_owner(value, env)
                                    } else {
                                        None
                                    };
                                    let mut new_alias_owners = BTreeSet::new();
                                    if self.is_view_ty(&info.ty) {
                                        self.collect_expr_alias_owners(value, env, &mut new_alias_owners);
                                    }
                                    let is_buf_or_slice = matches!(
                                        info.ty,
                                        Ty::Buf(_) | Ty::Slice(_) | Ty::SliceU8 | Ty::Str
                                    );
                                    invalidate_var_facts(name, env);
                                    if is_buf_or_slice {
                                        invalidate_buf_bounds(name, env);
                                    }
                                    let val_interval = self.note_loop_assignment(name, val_interval);
                                    let vi = env.vars.get_mut(name).unwrap();
                                    if self.is_view_ty(&vi.ty) {
                                        vi.borrow_local_owner = new_borrow_owner;
                                        vi.alias_owners = new_alias_owners;
                                        vi.invalidated_by = None;
                                    }
                                    vi.interval = fit_interval(val_interval, &vi.ty)
                                        .unwrap_or_else(|| default_interval_for_ty(&vi.ty));
                                    vi.interval_span = Some(*span);
                                    vi.slice_margin.clear();
                                    vi.guard_span.clear();
                                    vi.dynamic_guard_margin.clear();
                                    vi.le_slice = step_le_slice;
                                    vi.lt_var = None;
                                    vi.len_of = new_len_of;
                                    vi.minus_one_of = new_m1;
                                    for (sl, rem, gspan, is_dyn) in step_margins {
                                        vi.slice_margin.insert(sl.clone(), rem);
                                        if let Some(gs) = gspan {
                                            vi.guard_span.insert(sl.clone(), gs);
                                        }
                                        if is_dyn {
                                            vi.dynamic_guard_margin.insert(sl);
                                        }
                                    }
                                    if let Some(path) = new_lt {
                                        vi.slice_margin.insert(path.clone(), 1);
                                        vi.guard_span.insert(path.clone(), value.span);
                                        vi.le_slice = Some(path);
                                    }
                                    for frame in &mut self.loop_counters {
                                        frame.check_len_fact(name, vi);
                                    }
                                    if !vi.is_linear {
                                        vi.moved = false;
                                        vi.move_span = None;
                                    }
                                    if val_is_nz {
                                        env.non_zero.insert(name.clone());
                                    }
                                }
                            }
                        } else {
                            self.emit_unknown_ident(name, *vspan, "variable", env, false);
                        }
                    }
                    LValue::Field { base, field, span: fspan } => {
                        if self.is_linear_ty(&val_ty) {
                            match &value.kind {
                                ExprKind::Var(src_v) => {
                                    if let Some(sv) = env.vars.get_mut(src_v) {
                                        if !sv.owned {
                                            self.diags.push(Diag::error(
                                                "F220",
                                                value.span,
                                                format!("cannot move or copy borrowed linear value `{src_v}`"),
                                            ));
                                        } else if sv.is_linear {
                                            sv.moved = true;
                                            sv.move_span = Some(value.span);
                                        }
                                    }
                                }
                                ExprKind::Field { .. } => {
                                    self.diags.push(Diag::error(
                                        "F220",
                                        value.span,
                                        "cannot move or copy linear `Buf<T>` field out of struct",
                                    ));
                                }
                                _ => {}
                            }
                        } else if let ExprKind::Var(src_v) = &value.kind {
                            if let Some(sv) = env.vars.get_mut(src_v) {
                                if sv.is_linear {
                                    sv.moved = true;
                                    sv.move_span = Some(value.span);
                                }
                            }
                        }
                        let Some(info) = env.vars.get(base).cloned() else {
                            self.emit_unknown_ident(base, *fspan, "variable", env, false);
                            return;
                        };
                        if info.ty.is_error() {
                            return;
                        }
                        if info.moved {
                            self.emit_use_after_move(*fspan, base, &info);
                        }
                        if !info.is_mut {
                            self.diags.push(
                                Diag::error(
                                    "F220",
                                    *fspan,
                                    format!("cannot mutate field `{base}.{field}` of immutable variable `{base}`"),
                                )
                                .with_secondary_label(info.decl_span, format!("`{base}` declared immutable here"))
                                .with_help(format!("declare `{base}` as `let mut` or `inout`")),
                            );
                        }
                        if let Ty::Struct(sname) = &info.ty {
                            if let Some(sinfo) = self.structs.get(sname).cloned() {
                                if let Some((_, fty, _)) = sinfo.fields.iter().find(|(n, _, _)| n == field) {
                                    if !types_compat(&val_ty, fty) {
                                        self.diags.push(
                                            Diag::error(
                                                "F201",
                                                *span,
                                                format!("field `{sname}.{field}` expects `{fty}`, got `{val_ty}`"),
                                            )
                                            .with_primary_label(format!("expected `{fty}`, found `{val_ty}`")),
                                        );
                                    }
                                    if matches!(fty, Ty::Buf(_) | Ty::Slice(_) | Ty::SliceU8 | Ty::Str) {
                                        invalidate_buf_bounds(&format!("{base}.{field}"), env);
                                    }
                                } else {
                                    let field_span = Span::new(
                                        fspan.end.saturating_sub(field.len()),
                                        fspan.end,
                                    );
                                    self.emit_unknown_field(sname, field, *fspan, field_span);
                                }
                            }
                        }
                        let mut val_alias_owners = BTreeSet::new();
                        if self.is_view_ty(&val_ty) {
                            self.collect_expr_alias_owners(value, env, &mut val_alias_owners);
                        }
                        self.record_view_owners_on_var(base, Some(&val_ty), &val_alias_owners, env);
                        invalidate_field_facts(base, field, env);
                    }
                    LValue::Index { base, index, span: ispan } => {
                        let idx_ty = self.check_expr(index, env);
                        if env.in_spawn && env.spawn_outer_vars.contains(base) {
                            let ok = matches!(
                                (&env.spawn_loop_var, &index.kind),
                                (Some(lv), ExprKind::Var(iv)) if lv == iv
                            );
                            if ok {
                                self.proven_disjoint_spawns += 1;
                            } else {
                                self.diags.push(
                                    Diag::error(
                                        "F221",
                                        *ispan,
                                        format!(
                                            "concurrent write to `{base}[...]` inside `spawn` is not proven disjoint"
                                        ),
                                    )
                                    .with_note(
                                        "index must be the enclosing `for` loop variable to prove disjoint per-task writes",
                                    ),
                                );
                            }
                        }
                        if let Some(info) = env.vars.get(base).cloned() {
                            if info.ty.is_error() {
                                return;
                            }
                            if let Ty::Buf(elem) = &info.ty {
                                if !info.is_mut {
                                    self.diags.push(
                                        Diag::error(
                                            "F220",
                                            *ispan,
                                            format!("cannot mutate element of immutable buffer `{base}`"),
                                        )
                                        .with_secondary_label(info.decl_span, format!("`{base}` declared immutable here"))
                                        .with_help(format!("declare `{base}` as `let mut` or `inout`")),
                                    );
                                }
                                if !types_compat(&val_ty, elem) {
                                    self.diags.push(
                                        Diag::error(
                                            "F201",
                                            *span,
                                            format!("buffer `{base}` expects `{elem}`, got `{val_ty}`"),
                                        )
                                        .with_primary_label(format!("expected `{elem}`, found `{val_ty}`")),
                                    );
                                }
                                if !idx_ty.is_error() {
                                    self.check_path_index_bounds(base, index, 1, *ispan, env);
                                }
                            } else if !idx_ty.is_error() {
                                if !info.is_mut && matches!(info.ty, Ty::Array(_, _)) {
                                    self.diags.push(
                                        Diag::error(
                                            "F220",
                                            *ispan,
                                            format!("cannot mutate element of immutable array `{base}`"),
                                        )
                                        .with_secondary_label(info.decl_span, format!("`{base}` declared immutable here"))
                                        .with_help(format!("declare `{base}` as `let mut` or `inout`")),
                                    );
                                }
                                self.check_array_index_bounds(base, index, *ispan, env);
                            }
                            if self.is_view_ty(&val_ty) {
                                let mut val_alias_owners = BTreeSet::new();
                                self.collect_expr_alias_owners(value, env, &mut val_alias_owners);
                                self.record_view_owners_on_var(base, Some(&val_ty), &val_alias_owners, env);
                            }
                        } else {
                            self.emit_unknown_ident(base, *ispan, "variable", env, false);
                        }
                    }
                    LValue::FieldIndex { base, field, index, span: ispan } => {
                        let idx_ty = self.check_expr(index, env);
                        let Some(info) = env.vars.get(base).cloned() else {
                            self.emit_unknown_ident(base, *ispan, "variable", env, false);
                            return;
                        };
                        if info.ty.is_error() {
                            return;
                        }
                        if info.moved {
                            self.emit_use_after_move(*ispan, base, &info);
                        }
                        if !info.is_mut {
                            self.diags.push(
                                Diag::error(
                                    "F220",
                                    *ispan,
                                    format!("cannot mutate `{base}.{field}[...]` of immutable struct `{base}`"),
                                )
                                .with_secondary_label(info.decl_span, format!("`{base}` declared immutable here")),
                            );
                        }
                        let mut elem_ty: Option<Ty> = None;
                        let mut fixed_arr_len: Option<usize> = None;
                        if let Ty::Struct(sname) = &info.ty {
                            if let Some(sinfo) = self.structs.get(sname).cloned() {
                                if let Some((_, fty, _)) = sinfo.fields.iter().find(|(n, _, _)| n == field) {
                                    match fty {
                                        Ty::Buf(et) => {
                                            elem_ty = Some((**et).clone());
                                        }
                                        Ty::Array(et, len) => {
                                            elem_ty = Some((**et).clone());
                                            fixed_arr_len = Some(*len);
                                        }
                                        _ => {
                                            self.diags.push(Diag::error(
                                                "F201",
                                                *ispan,
                                                format!("field `{sname}.{field}` is `{fty}`, not an indexable `Buf<T>` or `[N]T`"),
                                            ));
                                        }
                                    }
                                } else {
                                    self.emit_unknown_field(sname, field, *ispan, *ispan);
                                }
                            }
                        }
                        if let Some(et) = elem_ty {
                            if !types_compat(&val_ty, &et) {
                                self.diags.push(
                                    Diag::error(
                                        "F201",
                                        *span,
                                        format!("`{base}.{field}` expects `{et}`, got `{val_ty}`"),
                                    )
                                    .with_primary_label(format!("expected `{et}`, found `{val_ty}`")),
                                );
                            }
                            if !idx_ty.is_error() {
                                let path = format!("{base}.{field}");
                                if let Some(alen) = fixed_arr_len {
                                    self.check_array_len_bounds(&path, alen, index, *ispan, env);
                                } else {
                                    self.check_path_index_bounds(&path, index, 1, *ispan, env);
                                }
                            }
                        }
                        if self.is_view_ty(&val_ty) {
                            let mut val_alias_owners = BTreeSet::new();
                            self.collect_expr_alias_owners(value, env, &mut val_alias_owners);
                            self.record_view_owners_on_var(base, Some(&val_ty), &val_alias_owners, env);
                        }
                    }
                    LValue::Place(place, pspan) => {
                        if self.is_linear_ty(&val_ty) {
                            match &value.kind {
                                ExprKind::Var(src_v) => {
                                    if let Some(sv) = env.vars.get_mut(src_v) {
                                        if !sv.owned {
                                            self.diags.push(Diag::error(
                                                "F220",
                                                value.span,
                                                format!("cannot move or copy borrowed linear value `{src_v}`"),
                                            ));
                                        } else if sv.is_linear {
                                            sv.moved = true;
                                            sv.move_span = Some(value.span);
                                        }
                                    }
                                }
                                ExprKind::Field { .. } => {
                                    self.diags.push(Diag::error(
                                        "F220",
                                        value.span,
                                        "cannot move or copy linear field out of struct",
                                    ));
                                }
                                ExprKind::Index { .. } => {
                                    self.diags.push(Diag::error(
                                        "F220",
                                        value.span,
                                        "cannot copy linear element out of buffer/slice",
                                    ));
                                }
                                _ => {}
                            }
                        } else if let ExprKind::Var(src_v) = &value.kind {
                            if let Some(sv) = env.vars.get_mut(src_v) {
                                if sv.is_linear {
                                    sv.moved = true;
                                    sv.move_span = Some(value.span);
                                }
                            }
                        }
                        if let Some(root) = expr_root_var(place) {
                            if env.in_spawn && env.spawn_outer_vars.contains(&root) {
                                self.diags.push(Diag::error(
                                    "F221",
                                    *pspan,
                                    format!("cannot mutate `{root}` through nested place inside `spawn`"),
                                ));
                            }
                            if let Some(info) = env.vars.get(&root).cloned() {
                                if !info.ty.is_error() {
                                    if info.moved {
                                        self.emit_use_after_move(*pspan, &root, &info);
                                    }
                                    if !info.is_mut {
                                        self.diags.push(
                                            Diag::error(
                                                "F220",
                                                *pspan,
                                                format!("cannot mutate field/element of immutable variable `{root}`"),
                                            )
                                            .with_secondary_label(info.decl_span, format!("`{root}` declared immutable here"))
                                            .with_help(format!("declare `{root}` as `let mut` or `inout`")),
                                        );
                                    }
                                }
                            }
                        }
                        let place_ty = self.check_expr(place, env);
                        if !place_ty.is_error() && !val_ty.is_error() && !types_compat(&val_ty, &place_ty) {
                            self.diags.push(
                                Diag::error(
                                    "F201",
                                    *span,
                                    format!("cannot assign `{val_ty}` to place of type `{place_ty}`"),
                                )
                                .with_primary_label(format!("expected `{place_ty}`, found `{val_ty}`")),
                            );
                        }
                        if self.is_view_ty(&val_ty) {
                            let mut val_alias_owners = BTreeSet::new();
                            self.collect_expr_alias_owners(value, env, &mut val_alias_owners);
                            self.record_view_owners_on_target(place, &place_ty, &val_alias_owners, env);
                        }
                    }
                }
            }

            Stmt::While { label, cond, body, span, .. } => {
                let cty = self.check_expr(cond, env);
                if !cty.is_error() && cty != Ty::Bool {
                    self.diags.push(
                        Diag::error("F201", cond.span, format!("`while` condition must be `bool`, found `{cty}`"))
                            .with_primary_label(format!("expected `bool`, found `{cty}`")),
                    );
                }
                let outer_keys: BTreeSet<String> = env.vars.keys().cloned().collect();
                let pre_moved: BTreeMap<String, bool> =
                    env.vars.iter().map(|(k, v)| (k.clone(), v.moved)).collect();
                let mut body_env = env.clone();
                let sc_depth = body_env.push_scope();
                body_env.loop_stack.push(LoopCheckInfo {
                    label: label.clone(),
                    outer_vars: outer_keys.clone(),
                    scope_depth: sc_depth,
                });
                // Soundness: invalidate pre-loop `SymExpr` / `non_zero` / shrunk-buf facts for any variable
                // or buffer mutated anywhere inside the loop body BEFORE applying the loop's own condition!
                let mut loop_mutated_vars = BTreeSet::new();
                let mut loop_mutated_fields = BTreeSet::new();
                let mut loop_shrunk_bufs = BTreeSet::new();
                self.collect_block_mutations(
                    body,
                    env,
                    &mut loop_mutated_vars,
                    &mut loop_mutated_fields,
                    &mut loop_shrunk_bufs,
                );
                // A counter that starts at 0 is `<= len` for every slice. Record the slice that the loop
                // condition compares it with: the checks below then prove or drop the fact.
                let zero_counters: Vec<&String> = loop_mutated_vars
                    .iter()
                    .filter(|v| {
                        env.vars.get(*v).is_some_and(|vi| {
                            matches!(vi.ty, Ty::Usize | Ty::U64)
                                && vi.interval == (0, 0)
                                && vi.le_slice.is_none()
                                && vi.len_of.is_none()
                        })
                    })
                    .collect();
                if !zero_counters.is_empty() {
                    let mut inside = env.clone();
                    self.narrow_cond(cond, true, &mut inside, false);
                    for v in zero_counters {
                        let limit = inside.vars.get(v).and_then(|vi| {
                            vi.le_slice.clone().or_else(|| vi.slice_margin.keys().next().cloned())
                        });
                        for e in [&mut *env, &mut body_env] {
                            if let Some(vi) = e.vars.get_mut(v) {
                                vi.le_slice = limit.clone();
                            }
                        }
                    }
                }
                // Soundness: clear `le_slice` for any outer variable mutated inside the loop
                // unless every mutation provably preserves `<= sl.len` (e.g. `hi = mid`, `hi = hi - k`,
                // `idx = ... & mask`, or guarded advance `while i + K <= sl.len { ... i = i + c }` with `c <= K`).
                let mut any_iteration = env.clone();
                for v in &loop_mutated_vars {
                    invalidate_var_facts(v, &mut any_iteration);
                    if let Some(vi) = any_iteration.vars.get_mut(v) {
                        vi.interval = default_interval_for_ty(&vi.ty);
                    }
                }
                let mut proven_len_facts: BTreeMap<String, bool> = BTreeMap::new();
                for k in &loop_mutated_vars {
                    let preserved = env.vars.get(k).and_then(|vi| vi.le_slice.clone()).is_some_and(|sl| {
                        loop_var_le_preserved(self, k, &sl, cond, body, &any_iteration)
                    });
                    let strict = env.vars.get(k).and_then(|vi| vi.le_slice.clone()).is_some_and(|sl| {
                        loop_var_lt_preserved(self, k, &sl, body, &any_iteration)
                    });
                    if preserved || strict {
                        proven_len_facts.insert(k.clone(), strict);
                    }
                }
                for v in &loop_mutated_vars {
                    invalidate_var_facts(v, &mut body_env);
                }
                for (b, f) in &loop_mutated_fields {
                    invalidate_field_facts(b, f, &mut body_env);
                }
                for p in &loop_shrunk_bufs {
                    invalidate_buf_bounds(p, &mut body_env);
                }
                let (mut body_env, counters) = self.check_loop_body_with_view_fixpoint(
                    body,
                    &body_env,
                    &outer_keys,
                    None,
                    sc_depth,
                    &loop_mutated_vars,
                    &proven_len_facts,
                    Some(cond),
                );
                body_env.pop_scope();
                // Soundness: variables / buffers mutated inside the loop may have changed by loop exit!
                for v in &loop_mutated_vars {
                    invalidate_var_facts(v, env);
                    if let Some(vi) = env.vars.get_mut(v) {
                        counters.restore(v, vi);
                    }
                }
                forget_reassigned_slices(&loop_mutated_vars, body, env);
                for (b, f) in &loop_mutated_fields {
                    invalidate_field_facts(b, f, env);
                }
                for p in &loop_shrunk_bufs {
                    invalidate_buf_bounds(p, env);
                }
                for k in &outer_keys {
                    if let (Some(dst), Some(src)) = (env.vars.get_mut(k), body_env.vars.get(k)) {
                        for p in &src.alias_owners {
                            if buf_path_in_outer(p, &outer_keys) {
                                dst.alias_owners.insert(p.clone());
                            }
                        }
                        if dst.borrow_local_owner.is_none() {
                            dst.borrow_local_owner = src
                                .borrow_local_owner
                                .as_ref()
                                .filter(|o| outer_keys.contains(*o))
                                .cloned();
                        }
                        if dst.invalidated_by.is_none() {
                            dst.invalidated_by = src.invalidated_by.clone();
                        }
                    }
                    if !pre_moved[k] && body_env.vars[k].moved {
                        let mspan = body_env.vars[k].move_span.unwrap_or(*span);
                        self.diags.push(
                            Diag::error(
                                "F220",
                                mspan,
                                format!("cannot move outer variable `{k}` inside a `while` loop"),
                            )
                            .with_primary_label(format!("`{k}` moved here on every loop iteration"))
                            .with_note("value could be moved more than once across loop iterations")
                            .with_help("borrow the value inside the loop, or move it after the loop"),
                        );
                        if let Some(v) = env.vars.get_mut(k) {
                            v.moved = true;
                            v.move_span = Some(mspan);
                        }
                    }
                }
            }

            Stmt::ForRange { label, var, lo, hi, body, span, .. } => {
                let _ = self.check_expr(lo, env);
                let _ = self.check_expr(hi, env);
                let outer_keys: BTreeSet<String> = env.vars.keys().cloned().collect();
                let pre_moved: BTreeMap<String, bool> =
                    env.vars.iter().map(|(k, v)| (k.clone(), v.moved)).collect();
                let mut body_env = env.clone();
                let sc_depth = body_env.push_scope();
                body_env.loop_stack.push(LoopCheckInfo {
                    label: label.clone(),
                    outer_vars: outer_keys.clone(),
                    scope_depth: sc_depth,
                });
                let mut vinfo = VarInfo::from_ty(Ty::Usize, false, true, false, lo.span.merge(hi.span));
                let lo_val = self.expr_interval(lo, env).map(|x| x.0).unwrap_or(0);
                if let Some((_, hi_max)) = self.expr_interval(hi, env) {
                    vinfo.interval = (lo_val.min(hi_max), hi_max.saturating_sub(1));
                    vinfo.interval_span = Some(lo.span.merge(hi.span));
                }
                if let Some(sl) = expr_len_of(hi, env) {
                    vinfo.slice_margin.insert(sl.clone(), 1);
                    vinfo.guard_span.insert(sl.clone(), lo.span.merge(hi.span));
                    vinfo.le_slice = Some(sl);
                }
                if let ExprKind::Var(hi_name) = &hi.kind {
                    vinfo.lt_var = Some(hi_name.clone());
                }
                let mut loop_mutated_vars = BTreeSet::new();
                let mut loop_mutated_fields = BTreeSet::new();
                let mut loop_shrunk_bufs = BTreeSet::new();
                self.collect_block_mutations(
                    body,
                    env,
                    &mut loop_mutated_vars,
                    &mut loop_mutated_fields,
                    &mut loop_shrunk_bufs,
                );
                invalidate_var_facts(var, &mut body_env);
                for v in &loop_mutated_vars {
                    invalidate_var_facts(v, &mut body_env);
                }
                for (b, f) in &loop_mutated_fields {
                    invalidate_field_facts(b, f, &mut body_env);
                }
                for p in &loop_shrunk_bufs {
                    invalidate_buf_bounds(p, &mut body_env);
                }
                body_env.vars.insert(var.clone(), vinfo);
                body_env.spawn_outer_vars.remove(var);
                if body_env.in_scope {
                    body_env.spawn_loop_var = Some(var.clone());
                }
                let (mut body_env, counters) = self.check_loop_body_with_view_fixpoint(
                    body,
                    &body_env,
                    &outer_keys,
                    Some(var.as_str()),
                    sc_depth,
                    &loop_mutated_vars,
                    &BTreeMap::new(),
                    None,
                );
                body_env.pop_scope();
                for v in &loop_mutated_vars {
                    invalidate_var_facts(v, env);
                    if let Some(vi) = env.vars.get_mut(v) {
                        counters.restore(v, vi);
                    }
                }
                forget_reassigned_slices(&loop_mutated_vars, body, env);
                for (b, f) in &loop_mutated_fields {
                    invalidate_field_facts(b, f, env);
                }
                for p in &loop_shrunk_bufs {
                    invalidate_buf_bounds(p, env);
                }
                for k in &outer_keys {
                    if k != var {
                        if let (Some(dst), Some(src)) = (env.vars.get_mut(k), body_env.vars.get(k)) {
                            for p in &src.alias_owners {
                                if buf_path_in_outer(p, &outer_keys) {
                                    dst.alias_owners.insert(p.clone());
                                }
                            }
                            if dst.borrow_local_owner.is_none() {
                                dst.borrow_local_owner = src
                                    .borrow_local_owner
                                    .as_ref()
                                    .filter(|o| outer_keys.contains(*o))
                                    .cloned();
                            }
                            if dst.invalidated_by.is_none() {
                                dst.invalidated_by = src.invalidated_by.clone();
                            }
                        }
                    }
                    if k != var && !pre_moved[k] && body_env.vars[k].moved {
                        let mspan = body_env.vars[k].move_span.unwrap_or(*span);
                        self.diags.push(
                            Diag::error(
                                "F220",
                                mspan,
                                format!("cannot move outer variable `{k}` inside a `for` loop"),
                            )
                            .with_primary_label(format!("`{k}` moved here on every loop iteration"))
                            .with_note("value could be moved more than once across loop iterations")
                            .with_help("borrow the value inside the loop, or move it after the loop"),
                        );
                        if let Some(v) = env.vars.get_mut(k) {
                            v.moved = true;
                            v.move_span = Some(mspan);
                        }
                    }
                }
            }

            Stmt::If { cond, then_blk, else_blk, span } => {
                let cty = self.check_expr(cond, env);
                if !cty.is_error() && cty != Ty::Bool {
                    self.diags.push(
                        Diag::error("F201", cond.span, format!("`if` condition must be `bool`, found `{cty}`"))
                            .with_primary_label(format!("expected `bool`, found `{cty}`")),
                    );
                }
                let outer_keys: BTreeSet<String> = env.vars.keys().cloned().collect();
                let mut then_env = env.clone();
                let t_depth = then_env.push_scope();
                self.narrow_cond(cond, true, &mut then_env, true);
                self.check_block(then_blk, &mut then_env);
                let then_exits = block_always_exits(then_blk);
                if !then_exits {
                    self.run_cleanups_down_to(&mut then_env, t_depth);
                    self.check_unconsumed_linear(
                        &then_env,
                        Some(&outer_keys),
                        block_exit_span(then_blk),
                        "`if` branch exits here",
                    );
                }
                then_env.pop_scope();
                if let Some(eb) = else_blk {
                    let mut else_env = env.clone();
                    let e_depth = else_env.push_scope();
                    self.narrow_cond(cond, false, &mut else_env, true);
                    self.check_block(eb, &mut else_env);
                    let else_exits = block_always_exits(eb);
                    if !else_exits {
                        self.run_cleanups_down_to(&mut else_env, e_depth);
                        self.check_unconsumed_linear(
                            &else_env,
                            Some(&outer_keys),
                            block_exit_span(eb),
                            "`else` branch exits here",
                        );
                    }
                    else_env.pop_scope();
                    for k in &outer_keys {
                        let t_m = then_env.vars[k].moved;
                        let e_m = else_env.vars[k].moved;
                        let is_lin = env.vars[k].is_linear;
                        match (then_exits, else_exits) {
                            (false, false) => {
                                if is_lin && t_m != e_m {
                                    let mut d = Diag::error(
                                        "F222",
                                        *span,
                                        format!(
                                            "linear resource `{k}` consumed in only one branch of `if`"
                                        ),
                                    )
                                    .with_help(format!("consume `{k}` in both branches or neither"));
                                    if let Some(ms) = then_env.vars[k].move_span.or(else_env.vars[k].move_span) {
                                        d = d.with_secondary_label(ms, format!("`{k}` consumed in this branch"));
                                    }
                                    self.diags.push(d);
                                }
                                let v = env.vars.get_mut(k).unwrap();
                                v.moved = t_m || e_m;
                                if v.move_span.is_none() {
                                    v.move_span = then_env.vars[k].move_span.or(else_env.vars[k].move_span);
                                }
                            }
                            (false, true) => {
                                let v = env.vars.get_mut(k).unwrap();
                                v.moved = t_m;
                                if v.move_span.is_none() {
                                    v.move_span = then_env.vars[k].move_span;
                                }
                            }
                            (true, false) => {
                                let v = env.vars.get_mut(k).unwrap();
                                v.moved = e_m;
                                if v.move_span.is_none() {
                                    v.move_span = else_env.vars[k].move_span;
                                }
                            }
                            (true, true) => {
                                let v = env.vars.get_mut(k).unwrap();
                                v.moved = t_m || e_m;
                                if v.move_span.is_none() {
                                    v.move_span = then_env.vars[k].move_span.or(else_env.vars[k].move_span);
                                }
                            }
                        }
                    }
                    match (then_exits, else_exits) {
                        (false, true) => merge_surviving_branch_facts(env, &then_env, &outer_keys),
                        (true, false) => merge_surviving_branch_facts(env, &else_env, &outer_keys),
                        (false, false) => join_branch_facts(env, &then_env, &else_env, &outer_keys),
                        (true, true) => {}
                    }
                } else if then_exits {
                    // Early return/break/continue: negated guard holds on fallthrough!
                    self.narrow_cond(cond, false, env, true);
                } else {
                    for k in &outer_keys {
                        let was_m = env.vars[k].moved;
                        let t_m = then_env.vars[k].moved;
                        if !was_m && t_m {
                            if env.vars[k].is_linear {
                                let mut d = Diag::error(
                                    "F222",
                                    *span,
                                    format!(
                                        "linear resource `{k}` conditionally consumed in `if` without `else`"
                                    ),
                                )
                                .with_help(format!("add an `else` branch that also consumes `{k}`"));
                                if let Some(ms) = then_env.vars[k].move_span {
                                    d = d.with_secondary_label(ms, format!("`{k}` consumed here"));
                                }
                                self.diags.push(d);
                            }
                            let v = env.vars.get_mut(k).unwrap();
                            v.moved = true;
                            if v.move_span.is_none() {
                                v.move_span = then_env.vars[k].move_span;
                            }
                        }
                    }
                    let mut fallthrough_env = env.clone();
                    self.narrow_cond(cond, false, &mut fallthrough_env, true);
                    join_branch_facts(env, &then_env, &fallthrough_env, &outer_keys);
                }
            }

            Stmt::IfLet { .. } | Stmt::WhileLet { .. } => {}

            Stmt::Scope { body, span } => {
                if !env.effects.contains("Tasks") {
                    self.emit_missing_effect(*span, "`scope`", "Tasks");
                }
                let outer_keys: BTreeSet<String> = env.vars.keys().cloned().collect();
                let mut sub = env.clone();
                let sc_depth = sub.push_scope();
                sub.in_scope = true;
                self.check_block(body, &mut sub);
                if !block_always_exits(body) {
                    self.run_cleanups_down_to(&mut sub, sc_depth);
                    self.check_unconsumed_linear(
                        &sub,
                        Some(&outer_keys),
                        block_exit_span(body),
                        "`scope` exits here",
                    );
                }
                sub.pop_scope();
                merge_alias_owners_from(env, &sub, &outer_keys);
                for k in &outer_keys {
                    if sub.vars[k].moved {
                        let v = env.vars.get_mut(k).unwrap();
                        v.moved = true;
                        if v.move_span.is_none() {
                            v.move_span = sub.vars[k].move_span;
                        }
                    }
                }
            }

            Stmt::Spawn { body, span } => {
                if !env.in_scope {
                    self.diags.push(
                        Diag::error(
                            "F221",
                            *span,
                            "`spawn` is only allowed inside a structured `scope { ... }` block",
                        )
                        .with_help("wrap `spawn { ... }` inside `scope { ... }`"),
                    );
                }
                if !env.effects.contains("Tasks") {
                    self.emit_missing_effect(*span, "`spawn`", "Tasks");
                }
                let outer_keys: BTreeSet<String> = env.vars.keys().cloned().collect();
                let pre_moved: BTreeMap<String, bool> =
                    env.vars.iter().map(|(k, v)| (k.clone(), v.moved)).collect();
                let mut sub = env.clone();
                let sc_depth = sub.push_scope();
                sub.in_spawn = true;
                sub.spawn_outer_vars = outer_keys.clone();
                self.check_block(body, &mut sub);
                if !block_always_exits(body) {
                    self.run_cleanups_down_to(&mut sub, sc_depth);
                    self.check_unconsumed_linear(
                        &sub,
                        Some(&outer_keys),
                        block_exit_span(body),
                        "`spawn` task exits here",
                    );
                }
                sub.pop_scope();
                for k in &outer_keys {
                    if !pre_moved[k] && sub.vars[k].moved {
                        self.diags.push(Diag::error(
                            "F221",
                            sub.vars[k].move_span.unwrap_or(*span),
                            format!("cannot move outer variable `{k}` inside `spawn`"),
                        ));
                    }
                }
            }

            Stmt::Provide { effects, effect_spans, body, .. } => {
                for (i, e) in effects.iter().enumerate() {
                    if !self.known_effects.contains(e) {
                        let esp = effect_spans.get(i).copied().unwrap_or(body.span);
                        self.diags.push(unknown_effect_diag(e, esp, self.known_effects));
                    }
                }
                if effects.iter().any(|e| e == "Unsafe") {
                    self.unsafe_blocks += 1;
                }
                let outer_keys: BTreeSet<String> = env.vars.keys().cloned().collect();
                let mut sub = env.clone();
                let sc_depth = sub.push_scope();
                for e in effects {
                    sub.effects.insert(e.clone());
                }
                self.check_block(body, &mut sub);
                if !block_always_exits(body) {
                    self.run_cleanups_down_to(&mut sub, sc_depth);
                    self.check_unconsumed_linear(
                        &sub,
                        Some(&outer_keys),
                        block_exit_span(body),
                        "`provide` block exits here",
                    );
                }
                sub.pop_scope();
                merge_alias_owners_from(env, &sub, &outer_keys);
                for k in &outer_keys {
                    if sub.vars[k].moved {
                        let v = env.vars.get_mut(k).unwrap();
                        v.moved = true;
                        if v.move_span.is_none() {
                            v.move_span = sub.vars[k].move_span;
                        }
                    }
                }
            }

            Stmt::Check { cond, .. } => {
                let cty = self.check_expr(cond, env);
                if !cty.is_error() && cty != Ty::Bool {
                    self.diags.push(
                        Diag::error("F201", cond.span, format!("`check` condition must be `bool`, found `{cty}`"))
                            .with_primary_label(format!("expected `bool`, found `{cty}`")),
                    );
                }
                self.narrow_cond(cond, true, env, true);
            }

            // Ghost proof statements: zero runtime effect, verified statically by `flint-proof`.
            Stmt::Assert { span, .. } => {
                if !self.in_proved_fn {
                    let word = Span { end: span.start + "assert".len(), ..*span };
                    self.diags.push(
                        Diag::error("F201", *span, "nothing proves or tests this `assert`")
                            .with_primary_label("`assert` is a proof step, and this body has no proof")
                            .with_help("use `check` to test a condition when the program runs, or give the function a contract")
                            .with_fix("replace `assert` with `check`", word, "check"),
                    );
                }
            }
            Stmt::Witness { .. } | Stmt::UseLemma { .. } => {}

            Stmt::Return { value, span } => {
                if env.in_defer {
                    self.diags.push(Diag::error(
                        "F201",
                        *span,
                        "cannot use `return` inside a `defer` block",
                    ));
                    return;
                }
                let ty = if let Some(v) = value {
                    let ret_exp = env.ret_ty.clone();
                    let t = self.check_expr_expected(v, Some(&ret_exp), env);
                    if let ExprKind::Var(vn) = &v.kind {
                        if let Some(info) = env.vars.get_mut(vn) {
                            if info.is_linear {
                                info.moved = true;
                                info.move_span = Some(v.span);
                            }
                        }
                    }
                    if self.is_view_ty(&env.ret_ty) {
                        if let Some(owner) = self.expr_local_borrow_owner(v, env) {
                            self.diags.push(Diag::error(
                                "F223",
                                v.span,
                                format!(
                                    "cannot return borrowed slice/view referencing local `{owner}` (would dangle)"
                                ),
                            ));
                        }
                    }
                    t
                } else {
                    Ty::Void
                };
                if !types_compat(&ty, &env.ret_ty) {
                    let mut d = Diag::error(
                        "F201",
                        *span,
                        format!("return type mismatch: got `{ty}`, expected `{}`", env.ret_ty),
                    )
                    .with_primary_label(format!("expected `{}`, found `{ty}`", env.ret_ty));
                    if !self.cur_fn.is_test && !self.cur_fn.name.is_empty() {
                        d = d.with_secondary_label(
                            self.cur_fn.sig_span,
                            format!("function `{}` expects return type `{}`", self.cur_fn.name, env.ret_ty),
                        );
                    }
                    self.diags.push(d);
                }
                // Run all active lexical defers & automatic drop hooks in LIFO order before verifying F222!
                let mut exit_env = env.clone();
                self.run_cleanups_down_to(&mut exit_env, 0);
                if let Some(ref dsv) = exit_env.drop_self_var.clone() {
                    if let Some(info) = exit_env.vars.get_mut(dsv) {
                        info.moved = true;
                    }
                }
                self.check_unconsumed_linear(&exit_env, None, *span, "early `return` here");
            }

            Stmt::Break(label, span) | Stmt::Continue(label, span) => {
                if env.in_defer {
                    self.diags.push(Diag::error(
                        "F201",
                        *span,
                        "cannot use `break` / `continue` inside a `defer` block",
                    ));
                    return;
                }
                let target_loop = if let Some(lbl) = label {
                    env.loop_stack
                        .iter()
                        .rev()
                        .find(|l| l.label.as_deref() == Some(lbl.as_str()))
                        .cloned()
                } else {
                    env.loop_stack.last().cloned()
                };
                let Some(target) = target_loop else {
                    let msg = match label {
                        Some(l) => format!("unknown loop label `'{l}`"),
                        None => "`break` / `continue` is only allowed inside a `while` or `for` loop".to_string(),
                    };
                    self.diags.push(Diag::error("F201", *span, msg));
                    return;
                };
                let mut exit_env = env.clone();
                self.run_cleanups_down_to(&mut exit_env, target.scope_depth);
                self.check_unconsumed_linear(
                    &exit_env,
                    Some(&target.outer_vars),
                    *span,
                    "loop jump here",
                );
            }

            Stmt::Expr { expr, span } => {
                let ty = self.check_expr(expr, env);
                if self.is_linear_ty(&ty) {
                    let mut d = Diag::error(
                        "F222",
                        *span,
                        format!("discarded linear resource of type `{ty}`"),
                    )
                    .with_primary_label("linear value must be bound and consumed");
                    if let Ty::Struct(sname) = &ty {
                        if let Some(consumer) = self.find_linear_consumer(sname) {
                            d = d.with_help(format!(
                                "bind it (`let x = ...`) and pass to `{consumer}(move x)`"
                            ));
                        }
                    } else if matches!(ty, Ty::Buf(_)) {
                        d = d.with_help("bind it (`let b = ...`) and call `b.free()` before scope exit");
                    } else if matches!(ty, Ty::Box(_)) {
                        d = d.with_help("bind it (`let b = ...`) and call `b.free()` or `b.unbox()` before scope exit");
                    } else if matches!(ty, Ty::Enum(_)) {
                        d = d.with_help("bind or match it (`match ...` / `if let ...` / `?`) so linear payloads are consumed");
                    }
                    self.diags.push(d);
                }
            }
        }
    }
}

/// A loop that assigns a slice or buffer variable can change its length: forget each fact about it.
fn forget_reassigned_slices(mutated: &BTreeSet<String>, body: &Block, env: &mut Env) {
    for v in mutated {
        // `mutated` also has the buffers of which the loop only writes elements.
        let assigned = !all_assignments(body, v, &mut |_| false);
        if assigned && env.vars.get(v).is_some_and(|vi| matches!(vi.ty, Ty::Buf(_) | Ty::Slice(_) | Ty::SliceU8 | Ty::Str)) {
            invalidate_buf_bounds(v, env);
        }
    }
}
