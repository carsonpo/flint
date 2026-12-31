use flint_syntax::*;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum RecvTy {
    Buf,
    Slice,
    Box,
    Str,
    Array,
    SimdVec,
    SimdMask,
    Float,
    Atomic,
    UserType(String),
}

pub(super) fn is_builtin_method(ty: &RecvTy, method: &str) -> bool {
    match ty {
        RecvTy::Buf => matches!(
            method,
            "push"
                | "pop"
                | "pop_opt"
                | "pop_move"
                | "clear"
                | "fill"
                | "resize"
                | "extend_slice"
                | "as_slice"
                | "slice"
                | "free"
                | "load_u64_le"
                | "load_u32_le"
                | "store_u64_le"
                | "store_u32_le"
        ),
        RecvTy::Slice => {
            matches!(method, "load_u64_le" | "load_u32_le" | "as_slice" | "slice")
        }
        RecvTy::Box => matches!(method, "get" | "as_ref" | "set" | "unbox" | "free"),
        RecvTy::Str => matches!(method, "as_bytes" | "load_u64_le" | "load_u32_le"),
        RecvTy::Array => matches!(method, "as_slice" | "slice"),
        RecvTy::SimdVec => matches!(
            method,
            "eq" | "add"
                | "sub"
                | "mul"
                | "div"
                | "min"
                | "max"
                | "fma"
                | "hsum"
                | "avg"
                | "or"
                | "and"
                | "xor"
                | "swizzle"
                | "alignr"
                | "count_eq"
                | "eq_mask"
                | "movemask"
                | "any_nonzero"
                | "shr_s"
                | "pack_u8_sat"
                | "store"
        ),
        RecvTy::SimdMask => matches!(method, "count" | "popcount"),
        RecvTy::Float => {
            matches!(method, "floor" | "ceil" | "round" | "trunc" | "abs" | "sqrt")
        }
        RecvTy::Atomic => matches!(
            method,
            "load"
                | "load_acquire"
                | "store"
                | "store_release"
                | "fetch_add"
                | "fetch_sub"
                | "compare_exchange"
                | "swap"
                | "free"
        ),
        RecvTy::UserType(_) => false,
    }
}

pub(super) fn resolve_type_expr(
    te: &TypeExpr,
    tparams: &BTreeSet<String>,
    non_generic_types: &BTreeSet<String>,
) -> Option<RecvTy> {
    match te {
        TypeExpr::Buf(_) => Some(RecvTy::Buf),
        TypeExpr::Slice(_) => Some(RecvTy::Slice),
        TypeExpr::Box(_) => Some(RecvTy::Box),
        TypeExpr::Array(_, _) => Some(RecvTy::Array),
        TypeExpr::Generic { name, .. } => match name.as_str() {
            "Buf" => Some(RecvTy::Buf),
            "Slice" => Some(RecvTy::Slice),
            "Box" => Some(RecvTy::Box),
            _ => None,
        },
        TypeExpr::Named(n) => {
            if tparams.contains(n) {
                return None;
            }
            match n.as_str() {
                "BufU8" | "BufU16" | "BufU32" | "BufU64" | "BufUsize" | "BufI8" | "BufI16"
                | "BufI32" | "BufI64" | "BufIsize" | "BufF32" | "BufF64" | "BufBool" => {
                    Some(RecvTy::Buf)
                }
                "SliceU8" | "SliceU16" | "SliceU32" | "SliceU64" | "SliceUsize"
                | "SliceI8" | "SliceI16" | "SliceI32" | "SliceI64" | "SliceIsize"
                | "SliceF32" | "SliceF64" | "SliceBool" => Some(RecvTy::Slice),
                "str" => Some(RecvTy::Str),
                "f32" | "f64" => Some(RecvTy::Float),
                "AtomicU32" | "AtomicU64" | "AtomicBool" => Some(RecvTy::Atomic),
                "u8x16" | "u8x32" | "u8x64" | "u8xN" | "i16x8" | "f32x4" | "f32x8"
                | "f32x16" | "f64x2" | "f64x4" | "f64x8" => Some(RecvTy::SimdVec),
                "u8x16_mask" | "u8x32_mask" | "u8x64_mask" | "u8xN_mask" => {
                    Some(RecvTy::SimdMask)
                }
                _ if non_generic_types.contains(n) => Some(RecvTy::UserType(n.clone())),
                _ => None,
            }
        }
        TypeExpr::FnPtr { .. } | TypeExpr::Refined { .. } => None,
    }
}

pub(super) struct TypeEnv<'a> {
    prog: &'a Program,
    all_fns: &'a BTreeMap<String, &'a FnDecl>,
    pub(super) non_generic_types: BTreeSet<String>,
    pub(super) struct_fields: BTreeMap<(String, String), RecvTy>,
    pub(super) fn_rets: BTreeMap<String, RecvTy>,
    pub(super) method_rets: BTreeMap<(String, String), RecvTy>,
    pub(super) methods_by_name: BTreeMap<String, Vec<String>>,
    fn_values_cell: std::cell::OnceCell<BTreeSet<String>>,
    pub(super) enum_variants: BTreeSet<String>,
    pub(super) non_callable_decls: BTreeSet<String>,
    pub(super) extern_fns: BTreeSet<String>,
}

impl<'a> TypeEnv<'a> {
    pub(super) fn fn_values(&self) -> &BTreeSet<String> {
        self.fn_values_cell.get_or_init(|| {
            let mut fn_values = BTreeSet::new();
            for item in &self.prog.items {
                match item {
                    Item::Fn(f) if !f.is_spec => {
                        collect_fn_values_block(&f.body, self.all_fns, &mut fn_values);
                    }
                    Item::Impl(imp) => {
                        for m in &imp.methods {
                            if !m.is_spec {
                                collect_fn_values_block(&m.body, self.all_fns, &mut fn_values);
                            }
                        }
                    }
                    Item::Const(c) => {
                        collect_fn_values_expr(&c.value, self.all_fns, &mut fn_values);
                    }
                    Item::Test(t) => {
                        collect_fn_values_block(&t.body, self.all_fns, &mut fn_values);
                    }
                    _ => {}
                }
            }
            fn_values
        })
    }
}

fn collect_fn_values_expr(
    expr: &Expr,
    all_fns: &BTreeMap<String, &FnDecl>,
    out: &mut BTreeSet<String>,
) {
    match &expr.kind {
        ExprKind::Var(name) => {
            if all_fns.contains_key(name) {
                out.insert(name.clone());
            }
        }
        ExprKind::Call { args, .. } => {
            for a in args {
                collect_fn_values_expr(&a.expr, all_fns, out);
            }
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            collect_fn_values_expr(receiver, all_fns, out);
            for a in args {
                collect_fn_values_expr(&a.expr, all_fns, out);
            }
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            collect_fn_values_expr(lhs, all_fns, out);
            collect_fn_values_expr(rhs, all_fns, out);
        }
        ExprKind::Not(e)
        | ExprKind::Neg(e)
        | ExprKind::Deref(e)
        | ExprKind::Try(e)
        | ExprKind::Cast { expr: e, .. }
        | ExprKind::Field { base: e, .. } => collect_fn_values_expr(e, all_fns, out),
        ExprKind::Index { base, index } => {
            collect_fn_values_expr(base, all_fns, out);
            collect_fn_values_expr(index, all_fns, out);
        }
        ExprKind::SliceRange { base, lo, hi } => {
            collect_fn_values_expr(base, all_fns, out);
            collect_fn_values_expr(lo, all_fns, out);
            collect_fn_values_expr(hi, all_fns, out);
        }
        ExprKind::If { cond, then_blk, else_blk } => {
            collect_fn_values_expr(cond, all_fns, out);
            collect_fn_values_block(then_blk, all_fns, out);
            if let Some(eb) = else_blk {
                collect_fn_values_block(eb, all_fns, out);
            }
        }
        ExprKind::IfLet { scrutinee, then_blk, else_blk, .. } => {
            collect_fn_values_expr(scrutinee, all_fns, out);
            collect_fn_values_block(then_blk, all_fns, out);
            if let Some(eb) = else_blk {
                collect_fn_values_block(eb, all_fns, out);
            }
        }
        ExprKind::Block(b) => collect_fn_values_block(b, all_fns, out),
        ExprKind::Match { scrutinee, arms } => {
            collect_fn_values_expr(scrutinee, all_fns, out);
            for arm in arms {
                if let Some(g) = &arm.guard {
                    collect_fn_values_expr(g, all_fns, out);
                }
                collect_fn_values_expr(&arm.body, all_fns, out);
            }
        }
        ExprKind::StructLit { fields, .. } => {
            for (_, fe) in fields {
                collect_fn_values_expr(fe, all_fns, out);
            }
        }
        ExprKind::EnumLit { payloads, .. } => {
            for pe in payloads {
                collect_fn_values_expr(pe, all_fns, out);
            }
        }
        ExprKind::Forall { lo, hi, body, .. } | ExprKind::Exists { lo, hi, body, .. } => {
            collect_fn_values_expr(lo, all_fns, out);
            collect_fn_values_expr(hi, all_fns, out);
            collect_fn_values_expr(body, all_fns, out);
        }
        ExprKind::Tuple(es) | ExprKind::ArrayLit(es) => {
            for e in es {
                collect_fn_values_expr(e, all_fns, out);
            }
        }
        ExprKind::ArrayRepeat { val, .. } => collect_fn_values_expr(val, all_fns, out),
        _ => {}
    }
}

fn collect_fn_values_block(
    blk: &Block,
    all_fns: &BTreeMap<String, &FnDecl>,
    out: &mut BTreeSet<String>,
) {
    for s in &blk.stmts {
        match s {
            Stmt::Let { init, .. } => collect_fn_values_expr(init, all_fns, out),
            Stmt::Assign { target, value, .. } => {
                if let LValue::Index { index, .. } | LValue::FieldIndex { index, .. } = target {
                    collect_fn_values_expr(index, all_fns, out);
                } else if let LValue::Place(p, _) = target {
                    collect_fn_values_expr(p, all_fns, out);
                }
                collect_fn_values_expr(value, all_fns, out);
            }
            Stmt::Return { value: Some(v), .. } => collect_fn_values_expr(v, all_fns, out),
            Stmt::If { cond, then_blk, else_blk, .. } => {
                collect_fn_values_expr(cond, all_fns, out);
                collect_fn_values_block(then_blk, all_fns, out);
                if let Some(eb) = else_blk {
                    collect_fn_values_block(eb, all_fns, out);
                }
            }
            Stmt::IfLet { scrutinee, then_blk, else_blk, .. } => {
                collect_fn_values_expr(scrutinee, all_fns, out);
                collect_fn_values_block(then_blk, all_fns, out);
                if let Some(eb) = else_blk {
                    collect_fn_values_block(eb, all_fns, out);
                }
            }
            Stmt::While { cond, body, .. } => {
                collect_fn_values_expr(cond, all_fns, out);
                collect_fn_values_block(body, all_fns, out);
            }
            Stmt::WhileLet { scrutinee, body, .. } => {
                collect_fn_values_expr(scrutinee, all_fns, out);
                collect_fn_values_block(body, all_fns, out);
            }
            Stmt::ForRange { lo, hi, body, .. } => {
                collect_fn_values_expr(lo, all_fns, out);
                collect_fn_values_expr(hi, all_fns, out);
                collect_fn_values_block(body, all_fns, out);
            }
            Stmt::Provide { body, .. }
            | Stmt::Scope { body, .. }
            | Stmt::Spawn { body, .. }
            | Stmt::Defer { body, .. } => collect_fn_values_block(body, all_fns, out),
            Stmt::Check { cond, .. } => {
                collect_fn_values_expr(cond, all_fns, out);
            }
            Stmt::Assert { pred: cond, witnesses, .. } => {
                collect_fn_values_expr(cond, all_fns, out);
                for w in witnesses {
                    collect_fn_values_expr(w, all_fns, out);
                }
            }
            Stmt::Witness { exprs, .. } => {
                for w in exprs {
                    collect_fn_values_expr(w, all_fns, out);
                }
            }
            Stmt::UseLemma { args, .. } => {
                for a in args {
                    collect_fn_values_expr(a, all_fns, out);
                }
            }
            Stmt::Expr { expr, .. } => collect_fn_values_expr(expr, all_fns, out),
            _ => {}
        }
    }
    if let Some(tail) = &blk.tail {
        collect_fn_values_expr(tail, all_fns, out);
    }
}

pub(super) fn is_builtin_free_call(callee: &str) -> bool {
    if callee.contains("::") {
        return true;
    }
    matches!(
        callee,
        "min"
            | "max"
            | "select"
            | "abs"
            | "sqrt"
            | "floor"
            | "ceil"
            | "round"
            | "trunc"
            | "fma"
            | "cmp_ord"
            | "eq"
            | "hash_of"
            | "fast_hash_of"
            | "sip_hash_of"
            | "trailing_zeros"
            | "leading_zeros"
            | "count_ones"
            | "wrapping_add"
            | "wrapping_sub"
            | "wrapping_mul"
            | "saturating_add"
            | "saturating_sub"
            | "f32_to_bits"
            | "f32_from_bits"
            | "f64_to_bits"
            | "f64_from_bits"
            | "consume"
            | "old"
            | "Some"
            | "None"
            | "Ok"
            | "Err"
            | "fmt"
            | "fmt_ln"
            | "print"
            | "println"
            | "panic"
            | "sizeof"
            | "alignof"
            | "assert"
            | "assert_eq"
            | "load_u16_le"
            | "load_u32_le"
            | "load_u64_le"
            | "store_u32_le"
            | "__mem_alloc"
            | "__mem_free"
            | "__mem_load_u8"
            | "__mem_load_u32"
            | "__mem_load_u64"
            | "__mem_store_u8"
            | "__mem_store_u32"
            | "__mem_store_u64"
    )
}


impl<'a> TypeEnv<'a> {
    pub(super) fn build(
        prog: &'a Program,
        specs: &BTreeMap<String, &FnDecl>,
        all_fns: &'a BTreeMap<String, &'a FnDecl>,
        methods: &BTreeMap<(String, String), &FnDecl>,
    ) -> Self {
        let mut non_generic_types: BTreeSet<String> = BTreeSet::new();
        let mut enum_variants: BTreeSet<String> = BTreeSet::new();
        let mut non_callable_decls: BTreeSet<String> = specs.keys().cloned().collect();
        let mut extern_fns: BTreeSet<String> = BTreeSet::new();
        for item in &prog.items {
            match item {
                Item::Struct(s) if s.type_params.is_empty() => {
                    non_generic_types.insert(s.name.clone());
                }
                Item::Enum(e) => {
                    if e.type_params.is_empty() {
                        non_generic_types.insert(e.name.clone());
                    }
                    for v in &e.variants {
                        enum_variants.insert(v.name.clone());
                    }
                }
                Item::Fn(f) if f.is_spec => {
                    non_callable_decls.insert(f.name.clone());
                }
                Item::Theorem(t) => {
                    non_callable_decls.insert(t.name.clone());
                }
                Item::ExternFn(ef) => {
                    extern_fns.insert(ef.name.clone());
                }
                _ => {}
            }
        }

        let empty_tparams: BTreeSet<String> = BTreeSet::new();
        let mut struct_fields: BTreeMap<(String, String), RecvTy> = BTreeMap::new();
        let mut fn_rets: BTreeMap<String, RecvTy> = BTreeMap::new();
        let mut method_rets: BTreeMap<(String, String), RecvTy> = BTreeMap::new();
        let mut methods_by_name: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (st, mn) in methods.keys() {
            methods_by_name
                .entry(mn.clone())
                .or_default()
                .push(format!("{st}::{mn}"));
        }
        for item in &prog.items {
            match item {
                Item::Struct(s) if s.type_params.is_empty() => {
                    for (fname, fty, _) in &s.fields {
                        if let Some(rt) = resolve_type_expr(fty, &empty_tparams, &non_generic_types) {
                            struct_fields.insert((s.name.clone(), fname.clone()), rt);
                        }
                    }
                }
                Item::Fn(f) => {
                    if f.type_params.is_empty() {
                        if let Some(rt) =
                            resolve_type_expr(&f.ret_ty, &empty_tparams, &non_generic_types)
                        {
                            fn_rets.insert(f.name.clone(), rt);
                        }
                    }
                }
                Item::Impl(imp) => {
                    if imp.type_params.is_empty() && imp.type_args.is_empty() {
                        for m in &imp.methods {
                            if m.type_params.is_empty() {
                                if let Some(rt) =
                                    resolve_type_expr(&m.ret_ty, &empty_tparams, &non_generic_types)
                                {
                                    method_rets.insert((imp.type_name.clone(), m.name.clone()), rt);
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        TypeEnv {
            prog,
            all_fns,
            non_generic_types,
            struct_fields,
            fn_rets,
            method_rets,
            methods_by_name,
            fn_values_cell: std::cell::OnceCell::new(),
            enum_variants,
            non_callable_decls,
            extern_fns,
        }
    }
}

pub(super) fn unbind_pat(pat: &MatchPat, vars: &mut BTreeMap<String, RecvTy>, bound: &mut BTreeSet<String>) {
    match pat {
        MatchPat::Bind(name, _) => {
            vars.remove(name);
            if name != "_" {
                bound.insert(name.clone());
            }
        }
        MatchPat::Variant { binds, .. } | MatchPat::Tuple(binds, _) => {
            for b in binds {
                unbind_pat(b, vars, bound);
            }
        }
        MatchPat::Int(_, _) | MatchPat::Bool(_, _) | MatchPat::Wildcard(_) => {}
    }
}

fn infer_block_ty(
    blk: &Block,
    outer_vars: &BTreeMap<String, RecvTy>,
    tparams: &BTreeSet<String>,
    tenv: &TypeEnv,
) -> Option<RecvTy> {
    let tail = blk.tail.as_deref()?;
    let mut vars = outer_vars.clone();
    for s in &blk.stmts {
        if let Stmt::Let { name, ty, init, .. } = s {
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
        }
    }
    infer_recv_ty(tail, &vars, tparams, tenv)
}

pub(super) fn infer_recv_ty(
    expr: &Expr,
    vars: &BTreeMap<String, RecvTy>,
    tparams: &BTreeSet<String>,
    tenv: &TypeEnv,
) -> Option<RecvTy> {
    match &expr.kind {
        ExprKind::Var(v) => vars.get(v).cloned(),
        ExprKind::Str(_) => Some(RecvTy::Str),
        ExprKind::SliceRange { .. } => Some(RecvTy::Slice),
        ExprKind::StructLit { name, type_args, .. } => {
            if type_args.is_empty() && tenv.non_generic_types.contains(name) {
                Some(RecvTy::UserType(name.clone()))
            } else {
                None
            }
        }
        ExprKind::EnumLit { enum_name, type_args, .. } => {
            if type_args.is_empty() && tenv.non_generic_types.contains(enum_name) {
                Some(RecvTy::UserType(enum_name.clone()))
            } else {
                None
            }
        }
        ExprKind::Field { base, field } => match infer_recv_ty(base, vars, tparams, tenv)? {
            RecvTy::UserType(st) => tenv.struct_fields.get(&(st, field.clone())).cloned(),
            _ => None,
        },
        ExprKind::Call { callee, type_args, .. } => {
            if !type_args.is_empty() {
                return None;
            }
            if let Some((type_name, method)) = callee.split_once("::") {
                if !tenv.non_generic_types.contains(type_name) {
                    match (type_name, method) {
                        (
                            "Buf" | "BufU8" | "BufU16" | "BufU32" | "BufU64" | "BufUsize"
                            | "BufI8" | "BufI16" | "BufI32" | "BufI64" | "BufIsize"
                            | "BufF32" | "BufF64" | "BufBool",
                            "new" | "with_cap" | "zeros",
                        ) => return Some(RecvTy::Buf),
                        ("Box", "new") => return Some(RecvTy::Box),
                        (
                            "u8x16" | "u8x32" | "u8x64" | "u8xN" | "i16x8" | "f32x4"
                            | "f32x8" | "f32x16" | "f64x2" | "f64x4" | "f64x8",
                            "load" | "splat",
                        ) => return Some(RecvTy::SimdVec),
                        _ => return None,
                    }
                }
                tenv.method_rets
                    .get(&(type_name.to_string(), method.to_string()))
                    .cloned()
            } else {
                tenv.fn_rets.get(callee).cloned()
            }
        }
        ExprKind::MethodCall { receiver, method, type_args, .. } => {
            if !type_args.is_empty() {
                return None;
            }
            match infer_recv_ty(receiver, vars, tparams, tenv)? {
                RecvTy::Buf | RecvTy::Array if matches!(method.as_str(), "as_slice" | "slice") => {
                    Some(RecvTy::Slice)
                }
                RecvTy::Str if method == "as_bytes" => Some(RecvTy::Slice),
                RecvTy::SimdVec if method == "eq_mask" => Some(RecvTy::SimdMask),
                RecvTy::UserType(st) => {
                    tenv.method_rets.get(&(st, method.clone())).cloned()
                }
                _ => None,
            }
        }
        ExprKind::Block(b) => infer_block_ty(b, vars, tparams, tenv),
        ExprKind::If { then_blk, else_blk: Some(eb), .. } => {
            let t1 = infer_block_ty(then_blk, vars, tparams, tenv)?;
            let t2 = infer_block_ty(eb, vars, tparams, tenv)?;
            if t1 == t2 { Some(t1) } else { None }
        }
        _ => None,
    }
}

