//! Demand-driven monomorphization pass + built-in `Option<T>` / `Result<T, E>` synthesis
//! + `if let` / `while let` desugaring.
//!
//! Runs right before type-checking so `flint-check`, `flint-ir`, `flint-arm64`, `flint-x86_64`,
//! and `flint-wasm` all receive a 100% concrete monomorphic AST with ZERO trait solver or vtables.

use flint_core::{Diag, Span};
use flint_syntax::*;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

const MAX_MONO_INSTANTIATIONS: usize = 65536;
const MAX_MONO_TYPE_DEPTH: usize = 64;

/// Result of monomorphizing a Flint program.
#[derive(Debug, Clone)]
pub struct MonoOutput {
    pub program: Program,
    /// Maps each instantiated generic enum's mangled name (e.g. `Option__u64`, `Result__Buf__u8__u32`)
    /// back to `(template_name, concrete_type_arg_exprs)`.
    pub enum_origins: BTreeMap<String, (String, Vec<TypeExpr>)>,
    /// Maps each instantiated generic struct's mangled name back to `(template_name, concrete_type_arg_exprs)`.
    pub struct_origins: BTreeMap<String, (String, Vec<TypeExpr>)>,
    /// Maps each instantiated generic function's mangled name back to `(template_name, concrete_type_arg_exprs)`.
    pub fn_origins: BTreeMap<String, (String, Vec<TypeExpr>)>,
}

/// Deterministic injective mangling for concrete `TypeExpr`s using `$` (forbidden in Flint identifiers).
pub fn mangle_type_expr(te: &TypeExpr) -> String {
    mangle_type_expr_arg(te)
}

fn mangle_type_expr_arg(te: &TypeExpr) -> String {
    match te {
        TypeExpr::Named(n) => n.replace("::", flint_core::QUAL_MANGLE_SEP),
        TypeExpr::Refined { base, .. } => base.clone(),
        TypeExpr::Slice(inner) => format!("$S${}$E", mangle_type_expr_arg(inner)),
        TypeExpr::Buf(inner) => format!("$B${}$E", mangle_type_expr_arg(inner)),
        TypeExpr::Box(inner) => format!("$X${}$E", mangle_type_expr_arg(inner)),
        TypeExpr::Array(inner, n) => format!("$A{n}${}$E", mangle_type_expr_arg(inner)),
        TypeExpr::Generic { name, args } => {
            let base = name.replace("::", flint_core::QUAL_MANGLE_SEP);
            if args.is_empty() {
                base
            } else {
                let parts: Vec<String> = args.iter().map(mangle_type_expr_arg).collect();
                format!("{base}$g${}$e", parts.join("$c$"))
            }
        }
        TypeExpr::FnPtr { params, ret, .. } => {
            let ps: Vec<String> = params.iter().map(mangle_type_expr_arg).collect();
            format!("$F${}$R${}$E", ps.join("$c$"), mangle_type_expr_arg(ret))
        }
    }
}

pub fn mangle_generic(base: &str, args: &[TypeExpr]) -> String {
    if args.is_empty() {
        base.to_string()
    } else {
        let parts: Vec<String> = args.iter().map(mangle_type_expr_arg).collect();
        format!("{base}$g${}$e", parts.join("$c$"))
    }
}

pub fn monomorphize(prog: &Program) -> Result<MonoOutput, Vec<Diag>> {
    let mut ctx = MonoCtx::new(prog);
    ctx.run()?;
    Ok(MonoOutput {
        program: Program { items: ctx.out_items },
        enum_origins: ctx.enum_origins,
        struct_origins: ctx.struct_origins,
        fn_origins: ctx.fn_origins,
    })
}

#[allow(clippy::large_enum_variant)]
enum PendingItem {
    Struct(StructDecl),
    Enum(EnumDecl),
    Impl(ImplDecl),
    Fn(FnDecl),
    Const(ConstDecl),
    Test(TestDecl),
    ExternFn(ExternFnDecl),
    Theorem(TheoremDecl),
}

struct MonoCtx {
    struct_templates: HashMap<String, StructDecl>,
    enum_templates: HashMap<String, EnumDecl>,
    fn_templates: HashMap<String, FnDecl>,
    impl_templates: HashMap<String, Vec<ImplDecl>>,

    /// Concrete struct fields (by mangled name) for type inference during rewriting.
    concrete_structs: HashMap<String, (bool, Vec<(String, TypeExpr)>)>,
    /// Concrete enum variants (by mangled name) for type inference during rewriting.
    concrete_enums: HashMap<String, Vec<(String, Vec<TypeExpr>)>>,
    /// Concrete fn signatures (by mangled name): `(param_tys, ret_ty)`.
    concrete_fns: HashMap<String, (Vec<TypeExpr>, TypeExpr)>,
    /// Concrete constants: `name -> ty`.
    concrete_consts: HashMap<String, TypeExpr>,

    instantiated_types: HashSet<String>,
    instantiated_fns: HashSet<String>,
    /// Transitive generic nesting depth of every concrete instantiated struct/enum name.
    type_depth: HashMap<String, usize>,
    /// Count of newly monomorphized generic instances (excludes non-generic top-level decls).
    mono_instantiations: usize,
    enum_origins: BTreeMap<String, (String, Vec<TypeExpr>)>,
    struct_origins: BTreeMap<String, (String, Vec<TypeExpr>)>,
    fn_origins: BTreeMap<String, (String, Vec<TypeExpr>)>,

    worklist: VecDeque<PendingItem>,
    out_items: Vec<Item>,
    diags: Vec<Diag>,
}

impl MonoCtx {
    fn new(prog: &Program) -> Self {
        let cap = prog.items.len();
        let mut ctx = Self {
            struct_templates: HashMap::new(),
            enum_templates: HashMap::new(),
            fn_templates: HashMap::new(),
            impl_templates: HashMap::new(),
            concrete_structs: HashMap::new(),
            concrete_enums: HashMap::new(),
            concrete_fns: HashMap::with_capacity(cap),
            concrete_consts: HashMap::new(),
            instantiated_types: HashSet::new(),
            instantiated_fns: HashSet::with_capacity(cap),
            type_depth: HashMap::new(),
            mono_instantiations: 0,
            enum_origins: BTreeMap::new(),
            struct_origins: BTreeMap::new(),
            fn_origins: BTreeMap::new(),
            worklist: VecDeque::with_capacity(cap),
            out_items: Vec::with_capacity(cap),
            diags: Vec::new(),
        };

        let mut has_option = false;
        let mut has_result = false;
        for item in &prog.items {
            if let Item::Enum(e) = item {
                if e.name == "Option" {
                    has_option = true;
                } else if e.name == "Result" {
                    has_result = true;
                }
            }
        }
        if !has_option {
            ctx.register_builtin_option();
        }
        if !has_result {
            ctx.register_builtin_result();
        }

        for item in &prog.items {
            match item {
                Item::Struct(s) => {
                    if !s.type_params.is_empty() {
                        ctx.struct_templates.insert(s.name.clone(), s.clone());
                    } else {
                        ctx.instantiated_types.insert(s.name.clone());
                        ctx.concrete_structs.insert(
                            s.name.clone(),
                            (
                                s.is_linear,
                                s.fields.iter().map(|(n, t, _)| (n.clone(), t.clone())).collect(),
                            ),
                        );
                        ctx.worklist.push_back(PendingItem::Struct(s.clone()));
                    }
                }
                Item::Enum(e) => {
                    if !e.type_params.is_empty() {
                        ctx.enum_templates.insert(e.name.clone(), e.clone());
                    } else {
                        ctx.instantiated_types.insert(e.name.clone());
                        ctx.concrete_enums.insert(
                            e.name.clone(),
                            e.variants
                                .iter()
                                .map(|v| (v.name.clone(), v.payloads.clone()))
                                .collect(),
                        );
                        ctx.worklist.push_back(PendingItem::Enum(e.clone()));
                    }
                }
                Item::Impl(imp) => {
                    if !imp.type_params.is_empty() || !imp.type_args.is_empty() {
                        ctx.impl_templates
                            .entry(imp.type_name.clone())
                            .or_default()
                            .push(imp.clone());
                    } else {
                        for m in &imp.methods {
                            if m.type_params.is_empty() {
                                let key = flint_core::mangle_method_name(&imp.type_name, &m.name);
                                ctx.concrete_fns.insert(
                                    key,
                                    (
                                        m.params.iter().map(|p| p.ty.clone()).collect(),
                                        m.ret_ty.clone(),
                                    ),
                                );
                            }
                        }
                        ctx.worklist.push_back(PendingItem::Impl(imp.clone()));
                    }
                }
                Item::Fn(f) => {
                    if !f.type_params.is_empty() {
                        ctx.fn_templates.insert(f.name.clone(), f.clone());
                    } else {
                        ctx.instantiated_fns.insert(f.name.clone());
                        ctx.concrete_fns.insert(
                            f.name.clone(),
                            (
                                f.params.iter().map(|p| p.ty.clone()).collect(),
                                f.ret_ty.clone(),
                            ),
                        );
                        ctx.worklist.push_back(PendingItem::Fn(f.clone()));
                    }
                }
                Item::Const(c) => {
                    ctx.concrete_consts.insert(c.name.clone(), c.ty.clone());
                    ctx.worklist.push_back(PendingItem::Const(c.clone()));
                }
                Item::Test(t) => {
                    ctx.worklist.push_back(PendingItem::Test(t.clone()));
                }
                Item::ExternFn(ef) => {
                    ctx.concrete_fns.insert(
                        ef.name.clone(),
                        (
                            ef.params.iter().map(|p| p.ty.clone()).collect(),
                            ef.ret_ty.clone(),
                        ),
                    );
                    ctx.worklist.push_back(PendingItem::ExternFn(ef.clone()));
                }
                Item::Theorem(th) => {
                    ctx.worklist.push_back(PendingItem::Theorem(th.clone()));
                }
                Item::Link(l) => {
                    ctx.out_items.push(Item::Link(l.clone()));
                }
                Item::Use { .. } => {}
            }
        }
        ctx
    }

    fn register_builtin_option(&mut self) {
        let sp = Span::default();
        self.enum_templates.insert(
            "Option".to_string(),
            EnumDecl {
                attrs: Vec::new(),
                is_pub: true,
                name: "Option".to_string(),
                name_span: sp,
                type_params: vec!["T".to_string()],
                variants: vec![
                    EnumVariant {
                        name: "Some".to_string(),
                        payloads: vec![TypeExpr::Named("T".to_string())],
                        span: sp,
                    },
                    EnumVariant { name: "None".to_string(), payloads: Vec::new(), span: sp },
                ],
                span: sp,
            },
        );
        // Synthesize `impl<T> Option<T> { fn is_some(self) -> bool ... fn is_none(self) -> bool ... }`
        let self_ty = TypeExpr::Generic {
            name: "Option".to_string(),
            args: vec![TypeExpr::Named("T".to_string())],
        };
        let mk_pred_fn = |fname: &str, some_val: bool, none_val: bool| FnDecl {
            attrs: Vec::new(),
            is_pub: true,
            is_spec: false,
            spec_mode: flint_syntax::SpecMode::Open,
            is_extern_c: false,
            name: fname.to_string(),
            name_span: sp,
            type_params: Vec::new(),
            sig_span: sp,
            sig_end_pos: 0,
            params: vec![Param {
                mode: ParamMode::Borrow,
                name: "self".to_string(),
                ty: self_ty.clone(),
                span: sp,
            }],
            ret_ty: TypeExpr::Named("bool".to_string()),
            effects: Vec::new(),
            effect_spans: Vec::new(),
            with_span: None,
            with_effects_end: None,
            requires: Vec::new(),
            ensures: Vec::new(),
            decreases: None,
            body: Block {
                stmts: Vec::new(),
                tail: Some(Box::new(Expr {
                    kind: ExprKind::Match {
                        scrutinee: Box::new(Expr { kind: ExprKind::Var("self".to_string()), span: sp }),
                        arms: vec![
                            MatchArm {
                                pat: MatchPat::Variant {
                                    enum_name: String::new(),
                                    type_args: Vec::new(),
                                    variant: "Some".to_string(),
                                    binds: vec![MatchPat::Wildcard(sp)],
                                    span: sp,
                                },
                                guard: None,
                                body: Expr { kind: ExprKind::Bool(some_val), span: sp },
                                span: sp,
                            },
                            MatchArm {
                                pat: MatchPat::Variant {
                                    enum_name: String::new(),
                                    type_args: Vec::new(),
                                    variant: "None".to_string(),
                                    binds: Vec::new(),
                                    span: sp,
                                },
                                guard: None,
                                body: Expr { kind: ExprKind::Bool(none_val), span: sp },
                                span: sp,
                            },
                        ],
                    },
                    span: sp,
                })),
                span: sp,
            },
            proof: None,
            span: sp,
        };
        self.impl_templates
            .entry("Option".to_string())
            .or_default()
            .push(ImplDecl {
            attrs: Vec::new(),
            type_params: vec!["T".to_string()],
            type_name: "Option".to_string(),
            type_args: vec![TypeExpr::Named("T".to_string())],
            methods: vec![
                mk_pred_fn("is_some", true, false),
                mk_pred_fn("is_none", false, true),
            ],
            span: sp,
        });
    }

    fn register_builtin_result(&mut self) {
        let sp = Span::default();
        self.enum_templates.insert(
            "Result".to_string(),
            EnumDecl {
                attrs: Vec::new(),
                is_pub: true,
                name: "Result".to_string(),
                name_span: sp,
                type_params: vec!["T".to_string(), "E".to_string()],
                variants: vec![
                    EnumVariant {
                        name: "Ok".to_string(),
                        payloads: vec![TypeExpr::Named("T".to_string())],
                        span: sp,
                    },
                    EnumVariant {
                        name: "Err".to_string(),
                        payloads: vec![TypeExpr::Named("E".to_string())],
                        span: sp,
                    },
                ],
                span: sp,
            },
        );
        let self_ty = TypeExpr::Generic {
            name: "Result".to_string(),
            args: vec![TypeExpr::Named("T".to_string()), TypeExpr::Named("E".to_string())],
        };
        let mk_pred_fn = |fname: &str, ok_val: bool, err_val: bool| FnDecl {
            attrs: Vec::new(),
            is_pub: true,
            is_spec: false,
            spec_mode: flint_syntax::SpecMode::Open,
            is_extern_c: false,
            name: fname.to_string(),
            name_span: sp,
            type_params: Vec::new(),
            sig_span: sp,
            sig_end_pos: 0,
            params: vec![Param {
                mode: ParamMode::Borrow,
                name: "self".to_string(),
                ty: self_ty.clone(),
                span: sp,
            }],
            ret_ty: TypeExpr::Named("bool".to_string()),
            effects: Vec::new(),
            effect_spans: Vec::new(),
            with_span: None,
            with_effects_end: None,
            requires: Vec::new(),
            ensures: Vec::new(),
            decreases: None,
            body: Block {
                stmts: Vec::new(),
                tail: Some(Box::new(Expr {
                    kind: ExprKind::Match {
                        scrutinee: Box::new(Expr { kind: ExprKind::Var("self".to_string()), span: sp }),
                        arms: vec![
                            MatchArm {
                                pat: MatchPat::Variant {
                                    enum_name: String::new(),
                                    type_args: Vec::new(),
                                    variant: "Ok".to_string(),
                                    binds: vec![MatchPat::Wildcard(sp)],
                                    span: sp,
                                },
                                guard: None,
                                body: Expr { kind: ExprKind::Bool(ok_val), span: sp },
                                span: sp,
                            },
                            MatchArm {
                                pat: MatchPat::Variant {
                                    enum_name: String::new(),
                                    type_args: Vec::new(),
                                    variant: "Err".to_string(),
                                    binds: vec![MatchPat::Wildcard(sp)],
                                    span: sp,
                                },
                                guard: None,
                                body: Expr { kind: ExprKind::Bool(err_val), span: sp },
                                span: sp,
                            },
                        ],
                    },
                    span: sp,
                })),
                span: sp,
            },
            proof: None,
            span: sp,
        };
        self.impl_templates
            .entry("Result".to_string())
            .or_default()
            .push(ImplDecl {
            attrs: Vec::new(),
            type_params: vec!["T".to_string(), "E".to_string()],
            type_name: "Result".to_string(),
            type_args: vec![TypeExpr::Named("T".to_string()), TypeExpr::Named("E".to_string())],
            methods: vec![
                mk_pred_fn("is_ok", true, false),
                mk_pred_fn("is_err", false, true),
            ],
            span: sp,
        });
    }

    fn run(&mut self) -> Result<(), Vec<Diag>> {
        // First pass: resolve types on all initial concrete signatures so fn/struct/enum lookup tables
        // contain mangled names before we rewrite bodies.
        let mut initial = Vec::new();
        while let Some(item) = self.worklist.pop_front() {
            initial.push(item);
        }
        for item in &mut initial {
            match item {
                PendingItem::Struct(s) => {
                    for (_, fty, _) in &mut s.fields {
                        *fty = self.concretize_type(fty, s.span);
                    }
                    self.concrete_structs.insert(
                        s.name.clone(),
                        (
                            s.is_linear,
                            s.fields.iter().map(|(n, t, _)| (n.clone(), t.clone())).collect(),
                        ),
                    );
                }
                PendingItem::Enum(e) => {
                    for v in &mut e.variants {
                        for pty in &mut v.payloads {
                            *pty = self.concretize_type(pty, v.span);
                        }
                    }
                    self.concrete_enums.insert(
                        e.name.clone(),
                        e.variants
                            .iter()
                            .map(|v| (v.name.clone(), v.payloads.clone()))
                            .collect(),
                    );
                }
                PendingItem::Fn(f) => {
                    for p in &mut f.params {
                        p.ty = self.concretize_type(&p.ty, p.span);
                    }
                    f.ret_ty = self.concretize_type(&f.ret_ty, f.name_span);
                    self.concrete_fns.insert(
                        f.name.clone(),
                        (f.params.iter().map(|p| p.ty.clone()).collect(), f.ret_ty.clone()),
                    );
                }
                PendingItem::Impl(imp) => {
                    for m in &mut imp.methods {
                        if m.type_params.is_empty() {
                            for p in &mut m.params {
                                p.ty = self.concretize_type(&p.ty, p.span);
                            }
                            m.ret_ty = self.concretize_type(&m.ret_ty, m.name_span);
                            let key = flint_core::mangle_method_name(&imp.type_name, &m.name);
                            self.concrete_fns.insert(
                                key,
                                (m.params.iter().map(|p| p.ty.clone()).collect(), m.ret_ty.clone()),
                            );
                        }
                    }
                }
                PendingItem::ExternFn(ef) => {
                    for p in &mut ef.params {
                        p.ty = self.concretize_type(&p.ty, p.span);
                    }
                    ef.ret_ty = self.concretize_type(&ef.ret_ty, ef.name_span);
                    self.concrete_fns.insert(
                        ef.name.clone(),
                        (ef.params.iter().map(|p| p.ty.clone()).collect(), ef.ret_ty.clone()),
                    );
                }
                PendingItem::Const(c) => {
                    c.ty = self.concretize_type(&c.ty, c.span);
                    self.concrete_consts.insert(c.name.clone(), c.ty.clone());
                }
                _ => {}
            }
        }
        // Re-queue initial items at the front so newly instantiated generic items are processed too.
        for item in initial.into_iter().rev() {
            self.worklist.push_front(item);
        }

        while let Some(item) = self.worklist.pop_front() {
            match item {
                PendingItem::Struct(mut s) => {
                    for (_, fty, _) in &mut s.fields {
                        *fty = self.concretize_type(fty, s.span);
                    }
                    self.concrete_structs.insert(
                        s.name.clone(),
                        (
                            s.is_linear,
                            s.fields.iter().map(|(n, t, _)| (n.clone(), t.clone())).collect(),
                        ),
                    );
                    self.out_items.push(Item::Struct(s));
                }
                PendingItem::Enum(mut e) => {
                    for v in &mut e.variants {
                        for pty in &mut v.payloads {
                            *pty = self.concretize_type(pty, v.span);
                        }
                    }
                    self.concrete_enums.insert(
                        e.name.clone(),
                        e.variants
                            .iter()
                            .map(|v| (v.name.clone(), v.payloads.clone()))
                            .collect(),
                    );
                    self.out_items.push(Item::Enum(e));
                }
                PendingItem::Impl(mut imp) => {
                    let mut concrete_methods = Vec::new();
                    for mut m in imp.methods {
                        if !m.type_params.is_empty() {
                            // Register generic method template under `TypeName__method`
                            let mut tmpl = m;
                            tmpl.name = flint_core::mangle_method_name(&imp.type_name, &tmpl.name);
                            self.fn_templates.insert(tmpl.name.clone(), tmpl);
                            continue;
                        }
                        self.rewrite_fn(&mut m);
                        concrete_methods.push(m);
                    }
                    imp.methods = concrete_methods;
                    self.out_items.push(Item::Impl(imp));
                }
                PendingItem::Fn(mut f) => {
                    self.rewrite_fn(&mut f);
                    self.out_items.push(Item::Fn(f));
                }
                PendingItem::Const(mut c) => {
                    c.ty = self.concretize_type(&c.ty, c.span);
                    let mut env = LocalTyEnv::new(c.ty.clone());
                    let exp = c.ty.clone();
                    self.rewrite_expr(&mut c.value, &mut env, Some(&exp));
                    self.out_items.push(Item::Const(c));
                }
                PendingItem::Test(mut t) => {
                    let mut env = LocalTyEnv::new(TypeExpr::Named("void".to_string()));
                    self.rewrite_block(&mut t.body, &mut env, None);
                    self.out_items.push(Item::Test(t));
                }
                PendingItem::ExternFn(ef) => {
                    self.out_items.push(Item::ExternFn(ef));
                }
                PendingItem::Theorem(th) => {
                    self.out_items.push(Item::Theorem(th));
                }
            }
        }

        if !self.diags.is_empty() {
            return Err(std::mem::take(&mut self.diags));
        }
        Ok(())
    }

    /// Concretize any `TypeExpr`, instantiating generic structs/enums on demand.
    fn concretize_type(&mut self, te: &TypeExpr, span: Span) -> TypeExpr {
        match te {
            TypeExpr::Named(_) | TypeExpr::Refined { .. } => te.clone(),
            TypeExpr::Slice(inner) => TypeExpr::Slice(Box::new(self.concretize_type(inner, span))),
            TypeExpr::Buf(inner) => TypeExpr::Buf(Box::new(self.concretize_type(inner, span))),
            TypeExpr::Box(inner) => TypeExpr::Box(Box::new(self.concretize_type(inner, span))),
            TypeExpr::Array(inner, n) => {
                TypeExpr::Array(Box::new(self.concretize_type(inner, span)), *n)
            }
            TypeExpr::Generic { name, args } => {
                let cargs: Vec<TypeExpr> = args.iter().map(|a| self.concretize_type(a, span)).collect();
                if name == "Slice" && cargs.len() == 1 {
                    return TypeExpr::Slice(Box::new(cargs[0].clone()));
                }
                if name == "Buf" && cargs.len() == 1 {
                    return TypeExpr::Buf(Box::new(cargs[0].clone()));
                }
                if name == "Box" && cargs.len() == 1 {
                    return TypeExpr::Box(Box::new(cargs[0].clone()));
                }
                let mangled = self.instantiate_type(name, &cargs, span);
                TypeExpr::Named(mangled)
            }
            TypeExpr::FnPtr { is_extern_c, params, ret } => TypeExpr::FnPtr {
                is_extern_c: *is_extern_c,
                params: params.iter().map(|p| self.concretize_type(p, span)).collect(),
                ret: Box::new(self.concretize_type(ret, span)),
            },
        }
    }

    fn type_expr_depth(&self, te: &TypeExpr) -> usize {
        match te {
            TypeExpr::Named(n) => self.type_depth.get(n).copied().unwrap_or(0),
            TypeExpr::Slice(inner)
            | TypeExpr::Buf(inner)
            | TypeExpr::Box(inner)
            | TypeExpr::Array(inner, _) => 1 + self.type_expr_depth(inner),
            TypeExpr::Generic { args, .. } => {
                1 + args.iter().map(|a| self.type_expr_depth(a)).max().unwrap_or(0)
            }
            TypeExpr::FnPtr { params, ret, .. } => {
                let pmax = params.iter().map(|p| self.type_expr_depth(p)).max().unwrap_or(0);
                1 + pmax.max(self.type_expr_depth(ret))
            }
            TypeExpr::Refined { .. } => 0,
        }
    }

    /// Instantiate generic struct or enum `name<cargs...>` if not already instantiated,
    /// returning its concrete mangled name.
    fn instantiate_type(&mut self, name: &str, cargs: &[TypeExpr], span: Span) -> String {
        let depth = 1 + cargs.iter().map(|a| self.type_expr_depth(a)).max().unwrap_or(0);
        if depth > MAX_MONO_TYPE_DEPTH {
            self.diags.push(Diag::error(
                "F201",
                span,
                format!(
                    "monomorphization type nesting depth limit ({MAX_MONO_TYPE_DEPTH}) exceeded while instantiating `{name}`"
                ),
            ));
            return name.to_string();
        }
        let mangled = mangle_generic(name, cargs);
        if self.instantiated_types.contains(&mangled) {
            return mangled;
        }
        if self.mono_instantiations >= MAX_MONO_INSTANTIATIONS {
            self.diags.push(Diag::error(
                "F201",
                span,
                format!("monomorphization limit exceeded while instantiating `{name}`"),
            ));
            return mangled;
        }

        if let Some(st) = self.struct_templates.get(name).cloned() {
            if st.type_params.len() != cargs.len() {
                self.diags.push(Diag::error(
                    "F201",
                    span,
                    format!(
                        "struct `{name}` expects {} type argument(s), got {}",
                        st.type_params.len(),
                        cargs.len()
                    ),
                ));
                return mangled;
            }
            self.instantiated_types.insert(mangled.clone());
            self.type_depth.insert(mangled.clone(), depth);
            self.mono_instantiations += 1;
            self.struct_origins
                .insert(mangled.clone(), (name.to_string(), cargs.to_vec()));
            let subst: BTreeMap<String, TypeExpr> = st
                .type_params
                .iter()
                .cloned()
                .zip(cargs.iter().cloned())
                .collect();
            let mut inst = st;
            inst.name = mangled.clone();
            inst.type_params.clear();
            for (_, fty, fsp) in &mut inst.fields {
                let s = subst_type(fty, &subst);
                *fty = self.concretize_type(&s, *fsp);
            }
            self.concrete_structs.insert(
                mangled.clone(),
                (
                    inst.is_linear,
                    inst.fields.iter().map(|(n, t, _)| (n.clone(), t.clone())).collect(),
                ),
            );
            self.worklist.push_back(PendingItem::Struct(inst));
            self.instantiate_impls_for(name, &mangled, cargs, span);
            return mangled;
        }

        if let Some(en) = self.enum_templates.get(name).cloned() {
            if en.type_params.len() != cargs.len() {
                self.diags.push(Diag::error(
                    "F201",
                    span,
                    format!(
                        "enum `{name}` expects {} type argument(s), got {}",
                        en.type_params.len(),
                        cargs.len()
                    ),
                ));
                return mangled;
            }
            self.instantiated_types.insert(mangled.clone());
            self.type_depth.insert(mangled.clone(), depth);
            self.mono_instantiations += 1;
            self.enum_origins
                .insert(mangled.clone(), (name.to_string(), cargs.to_vec()));
            let subst: BTreeMap<String, TypeExpr> = en
                .type_params
                .iter()
                .cloned()
                .zip(cargs.iter().cloned())
                .collect();
            let mut inst = en;
            inst.name = mangled.clone();
            inst.type_params.clear();
            for v in &mut inst.variants {
                for pty in &mut v.payloads {
                    let s = subst_type(pty, &subst);
                    *pty = self.concretize_type(&s, v.span);
                }
            }
            self.concrete_enums.insert(
                mangled.clone(),
                inst.variants
                    .iter()
                    .map(|v| (v.name.clone(), v.payloads.clone()))
                    .collect(),
            );
            self.worklist.push_back(PendingItem::Enum(inst));
            self.instantiate_impls_for(name, &mangled, cargs, span);
            return mangled;
        }

        mangled
    }

    fn instantiate_impls_for(
        &mut self,
        base_name: &str,
        mangled: &str,
        cargs: &[TypeExpr],
        span: Span,
    ) {
        let matching: Vec<ImplDecl> = self
            .impl_templates
            .get(base_name)
            .cloned()
            .unwrap_or_default();
        for imp in matching {
            let mut subst = BTreeMap::new();
            let impl_args = if imp.type_args.is_empty() {
                imp.type_params
                    .iter()
                    .map(|tp| TypeExpr::Named(tp.clone()))
                    .collect::<Vec<_>>()
            } else {
                imp.type_args.clone()
            };
            if impl_args.len() != cargs.len() {
                continue;
            }
            let mut ok = true;
            for (pat, concrete) in impl_args.iter().zip(cargs.iter()) {
                if !self.unify_type_expr(pat, concrete, &imp.type_params, &mut subst) {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            let mut inst_imp = imp;
            inst_imp.type_params.clear();
            inst_imp.type_name = mangled.to_string();
            inst_imp.type_args.clear();
            for m in &mut inst_imp.methods {
                // Remove method's own type params from outer subst to avoid shadowing
                let mut msubst = subst.clone();
                for tp in &m.type_params {
                    msubst.remove(tp);
                }
                subst_fn_decl(m, &msubst);
                if m.type_params.is_empty() {
                    for p in &mut m.params {
                        p.ty = self.concretize_type(&p.ty, span);
                    }
                    m.ret_ty = self.concretize_type(&m.ret_ty, span);
                    let key = flint_core::mangle_method_name(mangled, &m.name);
                    self.concrete_fns.insert(
                        key,
                        (m.params.iter().map(|p| p.ty.clone()).collect(), m.ret_ty.clone()),
                    );
                }
            }
            self.worklist.push_back(PendingItem::Impl(inst_imp));
        }
    }

    fn instantiate_fn(&mut self, name: &str, cargs: &[TypeExpr], span: Span) -> String {
        let depth = 1 + cargs.iter().map(|a| self.type_expr_depth(a)).max().unwrap_or(0);
        if depth > MAX_MONO_TYPE_DEPTH {
            self.diags.push(Diag::error(
                "F201",
                span,
                format!(
                    "monomorphization type nesting depth limit ({MAX_MONO_TYPE_DEPTH}) exceeded while instantiating `fn {name}`"
                ),
            ));
            return name.to_string();
        }
        let mangled = mangle_generic(name, cargs);
        if self.instantiated_fns.contains(&mangled) {
            return mangled;
        }
        if self.mono_instantiations >= MAX_MONO_INSTANTIATIONS {
            self.diags.push(Diag::error(
                "F201",
                span,
                format!("monomorphization limit exceeded while instantiating `fn {name}`"),
            ));
            return mangled;
        }
        let Some(tmpl) = self.fn_templates.get(name).cloned() else {
            return name.to_string();
        };
        if tmpl.type_params.len() != cargs.len() {
            self.diags.push(Diag::error(
                "F201",
                span,
                format!(
                    "function `{name}` expects {} type argument(s), got {}",
                    tmpl.type_params.len(),
                    cargs.len()
                ),
            ));
            return mangled;
        }
        self.instantiated_fns.insert(mangled.clone());
        self.fn_origins
            .insert(mangled.clone(), (name.to_string(), cargs.to_vec()));
        self.mono_instantiations += 1;
        let subst: BTreeMap<String, TypeExpr> = tmpl
            .type_params
            .iter()
            .cloned()
            .zip(cargs.iter().cloned())
            .collect();
        let mut inst = tmpl;
        inst.name = mangled.clone();
        inst.type_params.clear();
        subst_fn_decl(&mut inst, &subst);
        for p in &mut inst.params {
            p.ty = self.concretize_type(&p.ty, p.span);
        }
        inst.ret_ty = self.concretize_type(&inst.ret_ty, inst.name_span);
        self.concrete_fns.insert(
            mangled.clone(),
            (
                inst.params.iter().map(|p| p.ty.clone()).collect(),
                inst.ret_ty.clone(),
            ),
        );
        self.worklist.push_back(PendingItem::Fn(inst));
        mangled
    }

    fn rewrite_fn(&mut self, f: &mut FnDecl) {
        for p in &mut f.params {
            p.ty = self.concretize_type(&p.ty, p.span);
        }
        f.ret_ty = self.concretize_type(&f.ret_ty, f.name_span);
        let mut env = LocalTyEnv::new(f.ret_ty.clone());
        for p in &f.params {
            env.vars.insert(p.name.clone(), p.ty.clone());
        }
        for req in &mut f.requires {
            self.rewrite_expr(req, &mut env, Some(&TypeExpr::Named("bool".to_string())));
        }
        let prev_result = env.vars.insert("result".to_string(), f.ret_ty.clone());
        for ens in &mut f.ensures {
            self.rewrite_expr(ens, &mut env, Some(&TypeExpr::Named("bool".to_string())));
        }
        if let Some(old_r) = prev_result {
            env.vars.insert("result".to_string(), old_r);
        } else {
            env.vars.remove("result");
        }
        if let Some(dec) = &mut f.decreases {
            self.rewrite_expr(dec, &mut env, None);
        }
        let ret_exp = if f.ret_ty == TypeExpr::Named("void".to_string()) {
            None
        } else {
            Some(f.ret_ty.clone())
        };
        self.rewrite_block(&mut f.body, &mut env, ret_exp.as_ref());
    }

    fn rewrite_block(&mut self, blk: &mut Block, env: &mut LocalTyEnv, expected: Option<&TypeExpr>) {
        let saved = env.vars.clone();
        let mut new_stmts = Vec::with_capacity(blk.stmts.len());
        for stmt in std::mem::take(&mut blk.stmts) {
            new_stmts.push(self.rewrite_stmt(stmt, env));
        }
        blk.stmts = new_stmts;
        if let Some(tail) = &mut blk.tail {
            self.rewrite_expr(tail, env, expected);
        }
        env.vars = saved;
    }

    fn rewrite_stmt(&mut self, stmt: Stmt, env: &mut LocalTyEnv) -> Stmt {
        match stmt {
            Stmt::Let { is_mut, name, ty, mut init, span } => {
                let concrete_ty = ty.map(|t| self.concretize_type(&t, span));
                self.rewrite_expr(&mut init, env, concrete_ty.as_ref());
                let inferred = concrete_ty
                    .clone()
                    .or_else(|| self.infer_expr_type(&init, env));
                if let Some(t) = inferred {
                    env.vars.insert(name.clone(), t);
                }
                Stmt::Let { is_mut, name, ty: concrete_ty, init, span }
            }
            Stmt::Assign { mut target, mut value, span } => {
                let lhs_ty = match &mut target {
                    LValue::Var(n, _) => env.vars.get(n).cloned(),
                    LValue::Field { base, field, .. } => {
                        if let Some(TypeExpr::Named(sn)) = env.vars.get(base) {
                            self.concrete_structs
                                .get(sn)
                                .and_then(|(_, fs)| fs.iter().find(|(fn_, _)| fn_ == field).map(|(_, t)| t.clone()))
                        } else {
                            None
                        }
                    }
                    LValue::Index { base, index, .. } => {
                        self.rewrite_expr(index, env, None);
                        match env.vars.get(base) {
                            Some(TypeExpr::Buf(et) | TypeExpr::Slice(et) | TypeExpr::Array(et, _)) => {
                                Some((**et).clone())
                            }
                            _ => None,
                        }
                    }
                    LValue::FieldIndex { base, field, index, .. } => {
                        self.rewrite_expr(index, env, None);
                        if let Some(TypeExpr::Named(sn)) = env.vars.get(base) {
                            self.concrete_structs.get(sn).and_then(|(_, fs)| {
                                fs.iter().find(|(fn_, _)| fn_ == field).and_then(|(_, t)| match t {
                                    TypeExpr::Buf(et) | TypeExpr::Slice(et) | TypeExpr::Array(et, _) => {
                                        Some((**et).clone())
                                    }
                                    _ => None,
                                })
                            })
                        } else {
                            None
                        }
                    }
                    LValue::Place(expr, _) => {
                        self.rewrite_expr(expr, env, None);
                        self.infer_expr_type(expr, env)
                    }
                };
                self.rewrite_expr(&mut value, env, lhs_ty.as_ref());
                Stmt::Assign { target, value, span }
            }
            Stmt::While { label, mut cond, mut invariants, mut decreases, mut body, span } => {
                self.rewrite_expr(&mut cond, env, Some(&TypeExpr::Named("bool".to_string())));
                for inv in &mut invariants {
                    self.rewrite_expr(inv, env, Some(&TypeExpr::Named("bool".to_string())));
                }
                if let Some(dec) = &mut decreases {
                    self.rewrite_expr(dec, env, None);
                }
                self.rewrite_block(&mut body, env, None);
                Stmt::While { label, cond, invariants, decreases, body, span }
            }
            Stmt::WhileLet { label, pat, scrutinee, body, span } => {
                // Desugar `while let pat = scrutinee { body }` ->
                // `while true { match scrutinee { pat => { body }, _ => { break } } }`
                let break_blk = Block {
                    stmts: vec![Stmt::Break(label.clone(), span)],
                    tail: None,
                    span,
                };
                let match_expr = Expr {
                    kind: ExprKind::Match {
                        scrutinee: Box::new(scrutinee),
                        arms: vec![
                            MatchArm {
                                pat,
                                guard: None,
                                body: Expr { kind: ExprKind::Block(body), span },
                                span,
                            },
                            MatchArm {
                                pat: MatchPat::Wildcard(span),
                                guard: None,
                                body: Expr { kind: ExprKind::Block(break_blk), span },
                                span,
                            },
                        ],
                    },
                    span,
                };
                let mut desugared = Stmt::While {
                    label,
                    cond: Expr { kind: ExprKind::Bool(true), span },
                    invariants: Vec::new(),
                    decreases: None,
                    body: Block {
                        stmts: vec![Stmt::Expr { expr: match_expr, span }],
                        tail: None,
                        span,
                    },
                    span,
                };
                desugared = self.rewrite_stmt(desugared, env);
                desugared
            }
            Stmt::ForRange { label, var, mut lo, mut hi, mut invariants, mut body, span } => {
                self.rewrite_expr(&mut lo, env, None);
                self.rewrite_expr(&mut hi, env, None);
                let saved = env.vars.clone();
                env.vars.insert(var.clone(), TypeExpr::Named("usize".to_string()));
                for inv in &mut invariants {
                    self.rewrite_expr(inv, env, Some(&TypeExpr::Named("bool".to_string())));
                }
                self.rewrite_block(&mut body, env, None);
                env.vars = saved;
                Stmt::ForRange { label, var, lo, hi, invariants, body, span }
            }
            Stmt::If { mut cond, mut then_blk, mut else_blk, span } => {
                self.rewrite_expr(&mut cond, env, Some(&TypeExpr::Named("bool".to_string())));
                self.rewrite_block(&mut then_blk, env, None);
                if let Some(eb) = &mut else_blk {
                    self.rewrite_block(eb, env, None);
                }
                Stmt::If { cond, then_blk, else_blk, span }
            }
            Stmt::IfLet { pat, scrutinee, then_blk, else_blk, span } => {
                let mut m = desugar_if_let(pat, scrutinee, then_blk, else_blk, span);
                self.rewrite_expr(&mut m, env, None);
                Stmt::Expr { expr: m, span }
            }
            Stmt::Defer { mut body, span } => {
                self.rewrite_block(&mut body, env, None);
                Stmt::Defer { body, span }
            }
            Stmt::Scope { mut body, span } => {
                self.rewrite_block(&mut body, env, None);
                Stmt::Scope { body, span }
            }
            Stmt::Spawn { mut body, span } => {
                self.rewrite_block(&mut body, env, None);
                Stmt::Spawn { body, span }
            }
            Stmt::Provide { effects, effect_spans, mut body, span } => {
                self.rewrite_block(&mut body, env, None);
                Stmt::Provide { effects, effect_spans, body, span }
            }
            Stmt::Check { mut cond, span } => {
                self.rewrite_expr(&mut cond, env, Some(&TypeExpr::Named("bool".to_string())));
                Stmt::Check { cond, span }
            }
            Stmt::Assert { mut pred, mut witnesses, span } => {
                self.rewrite_expr(&mut pred, env, Some(&TypeExpr::Named("bool".to_string())));
                for w in &mut witnesses {
                    self.rewrite_expr(w, env, None);
                }
                Stmt::Assert { pred, witnesses, span }
            }
            Stmt::Witness { mut exprs, span } => {
                for w in &mut exprs {
                    self.rewrite_expr(w, env, None);
                }
                Stmt::Witness { exprs, span }
            }
            Stmt::UseLemma { name, mut args, span } => {
                for a in &mut args {
                    self.rewrite_expr(a, env, None);
                }
                Stmt::UseLemma { name, args, span }
            }
            Stmt::Return { mut value, span } => {
                let ret_ty = env.ret_ty.clone();
                if let Some(v) = &mut value {
                    self.rewrite_expr(v, env, Some(&ret_ty));
                }
                Stmt::Return { value, span }
            }
            Stmt::Break(l, s) => Stmt::Break(l, s),
            Stmt::Continue(l, s) => Stmt::Continue(l, s),
            Stmt::Expr { mut expr, span } => {
                self.rewrite_expr(&mut expr, env, None);
                Stmt::Expr { expr, span }
            }
        }
    }

    fn rewrite_expr(&mut self, expr: &mut Expr, env: &mut LocalTyEnv, expected: Option<&TypeExpr>) {
        let span = expr.span;
        // Desugar `ExprKind::IfLet` first
        if matches!(expr.kind, ExprKind::IfLet { .. }) {
            let old = std::mem::replace(&mut expr.kind, ExprKind::Bool(false));
            if let ExprKind::IfLet { pat, scrutinee, then_blk, else_blk } = old {
                *expr = desugar_if_let(pat, *scrutinee, then_blk, else_blk, span);
                self.rewrite_expr(expr, env, expected);
                return;
            }
        }

        // Bare `None` -> concrete `Option__T::None` using expected type!
        if let ExprKind::Var(ref name) = expr.kind {
            if name == "None" && !env.vars.contains_key("None") && !self.concrete_consts.contains_key("None") {
                if let Some(opt_name) = self.extract_option_expected(expected, span) {
                    expr.kind = ExprKind::EnumLit {
                        enum_name: opt_name,
                        type_args: Vec::new(),
                        variant: "None".to_string(),
                        payloads: Vec::new(),
                    };
                    return;
                }
            }
        }

        match &mut expr.kind {
            ExprKind::Int(_)
            | ExprKind::Float(_, _)
            | ExprKind::Byte(_)
            | ExprKind::Bool(_)
            | ExprKind::Str(_)
            | ExprKind::Embed { .. }
            | ExprKind::Var(_)
            | ExprKind::IfLet { .. } => {}

            ExprKind::Block(blk) => {
                self.rewrite_block(blk, env, expected);
            }

            ExprKind::Tuple(elems) => {
                for el in elems {
                    self.rewrite_expr(el, env, None);
                }
            }

            ExprKind::If { cond, then_blk, else_blk } => {
                self.rewrite_expr(cond, env, Some(&TypeExpr::Named("bool".to_string())));
                // If expected is None, infer from one branch to inform the other (e.g. `if c { Some(x) } else { None }`)
                if expected.is_none() {
                    let mut then_has_hint = false;
                    if let Some(t) = &then_blk.tail {
                        if !is_untyped_option_or_result_leaf(t) {
                            then_has_hint = true;
                        }
                    }
                    if then_has_hint {
                        self.rewrite_block(then_blk, env, None);
                        let inferred = then_blk
                            .tail
                            .as_ref()
                            .and_then(|t| self.infer_expr_type(t, env));
                        if let Some(eb) = else_blk {
                            self.rewrite_block(eb, env, inferred.as_ref());
                        }
                    } else if let Some(eb) = else_blk {
                        self.rewrite_block(eb, env, None);
                        let inferred = eb
                            .tail
                            .as_ref()
                            .and_then(|t| self.infer_expr_type(t, env));
                        self.rewrite_block(then_blk, env, inferred.as_ref());
                    } else {
                        self.rewrite_block(then_blk, env, None);
                    }
                } else {
                    self.rewrite_block(then_blk, env, expected);
                    if let Some(eb) = else_blk {
                        self.rewrite_block(eb, env, expected);
                    }
                }
            }

            ExprKind::StructLit { name, type_args, fields } => {
                let mut cargs: Vec<TypeExpr> = type_args
                    .iter()
                    .map(|t| self.concretize_type(t, span))
                    .collect();
                if self.struct_templates.contains_key(name.as_str()) {
                    let tmpl = self.struct_templates[name.as_str()].clone();
                    if cargs.is_empty() {
                        // Try expected type first, then infer from field expressions!
                        let mut subst = BTreeMap::new();
                        if let Some(TypeExpr::Named(exp_n)) = expected {
                            if let Some((orig, oargs)) = self.struct_origins.get(exp_n) {
                                if orig == name && oargs.len() == tmpl.type_params.len() {
                                    for (tp, oa) in tmpl.type_params.iter().zip(oargs.iter()) {
                                        subst.insert(tp.clone(), oa.clone());
                                    }
                                }
                            }
                        }
                        for (fname, fexpr) in fields.iter_mut() {
                            let fexp = tmpl
                                .fields
                                .iter()
                                .find(|(n, _, _)| n == fname)
                                .map(|(_, t, _)| subst_type(t, &subst))
                                .filter(|t| !has_unresolved_param(t, &tmpl.type_params));
                            self.rewrite_expr(fexpr, env, fexp.as_ref());
                            if let Some((_, ft, _)) = tmpl.fields.iter().find(|(n, _, _)| n == fname)
                            {
                                if let Some(val_ty) = self.infer_expr_type(fexpr, env) {
                                    self.unify_type_expr(ft, &val_ty, &tmpl.type_params, &mut subst);
                                }
                            }
                        }
                        cargs = tmpl
                            .type_params
                            .iter()
                            .map(|tp| {
                                subst
                                    .get(tp)
                                    .cloned()
                                    .unwrap_or_else(|| TypeExpr::Named("u64".to_string()))
                            })
                            .collect();
                    }
                    let mangled = self.instantiate_type(name, &cargs, span);
                    *name = mangled.clone();
                    type_args.clear();
                    let field_tys: Vec<(String, TypeExpr)> = self
                        .concrete_structs
                        .get(&mangled)
                        .map(|(_, fs)| fs.clone())
                        .unwrap_or_default();
                    for (fname, fexpr) in fields.iter_mut() {
                        let fexp = field_tys
                            .iter()
                            .find(|(n, _)| n == fname)
                            .map(|(_, t)| t.clone());
                        self.rewrite_expr(fexpr, env, fexp.as_ref());
                    }
                } else {
                    type_args.clear();
                    let field_tys: Vec<(String, TypeExpr)> = self
                        .concrete_structs
                        .get(name.as_str())
                        .map(|(_, fs)| fs.clone())
                        .unwrap_or_default();
                    for (fname, fexpr) in fields.iter_mut() {
                        let fexp = field_tys
                            .iter()
                            .find(|(n, _)| n == fname)
                            .map(|(_, t)| t.clone());
                        self.rewrite_expr(fexpr, env, fexp.as_ref());
                    }
                }
            }

            ExprKind::EnumLit { enum_name, type_args, variant, payloads } => {
                let mut cargs: Vec<TypeExpr> = type_args
                    .iter()
                    .map(|t| self.concretize_type(t, span))
                    .collect();
                if self.enum_templates.contains_key(enum_name.as_str()) {
                    let tmpl = self.enum_templates[enum_name.as_str()].clone();
                    if cargs.is_empty() {
                        let mut subst = BTreeMap::new();
                        if let Some(TypeExpr::Named(exp_n)) = expected {
                            if let Some((orig, oargs)) = self.enum_origins.get(exp_n) {
                                if orig == enum_name && oargs.len() == tmpl.type_params.len() {
                                    for (tp, oa) in tmpl.type_params.iter().zip(oargs.iter()) {
                                        subst.insert(tp.clone(), oa.clone());
                                    }
                                }
                            }
                        }
                        if let Some(vdecl) = tmpl.variants.iter().find(|v| &v.name == variant) {
                            for (pexpr, pty) in payloads.iter_mut().zip(vdecl.payloads.iter()) {
                                let pexp = subst_type(pty, &subst);
                                let pexp_opt = if has_unresolved_param(&pexp, &tmpl.type_params) {
                                    None
                                } else {
                                    Some(pexp)
                                };
                                self.rewrite_expr(pexpr, env, pexp_opt.as_ref());
                                if let Some(vt) = self.infer_expr_type(pexpr, env) {
                                    self.unify_type_expr(pty, &vt, &tmpl.type_params, &mut subst);
                                }
                            }
                        }
                        cargs = tmpl
                            .type_params
                            .iter()
                            .map(|tp| {
                                subst
                                    .get(tp)
                                    .cloned()
                                    .unwrap_or_else(|| TypeExpr::Named("u64".to_string()))
                            })
                            .collect();
                    }
                    let mangled = self.instantiate_type(enum_name, &cargs, span);
                    *enum_name = mangled.clone();
                    type_args.clear();
                    let ptys = self
                        .concrete_enums
                        .get(&mangled)
                        .and_then(|vs| vs.iter().find(|(n, _)| n == variant).map(|(_, ts)| ts.clone()))
                        .unwrap_or_default();
                    for (i, pexpr) in payloads.iter_mut().enumerate() {
                        self.rewrite_expr(pexpr, env, ptys.get(i));
                    }
                } else {
                    type_args.clear();
                    let ptys = self
                        .concrete_enums
                        .get(enum_name.as_str())
                        .and_then(|vs| vs.iter().find(|(n, _)| n == variant).map(|(_, ts)| ts.clone()))
                        .unwrap_or_default();
                    for (i, pexpr) in payloads.iter_mut().enumerate() {
                        self.rewrite_expr(pexpr, env, ptys.get(i));
                    }
                }
            }

            ExprKind::Match { scrutinee, arms } => {
                self.rewrite_expr(scrutinee, env, None);
                let scrut_tys: Vec<Option<TypeExpr>> = match &scrutinee.kind {
                    ExprKind::Tuple(elems) => {
                        elems.iter().map(|e| self.infer_expr_type(e, env)).collect()
                    }
                    _ => vec![self.infer_expr_type(scrutinee, env)],
                };
                let is_tuple_scrut = matches!(scrutinee.kind, ExprKind::Tuple(_));
                let mut inferred_arm_ty: Option<TypeExpr> = expected.cloned();
                for arm in arms.iter_mut() {
                    let saved = env.vars.clone();
                    if is_tuple_scrut {
                        self.rewrite_tuple_pat(&mut arm.pat, &scrut_tys, env, span);
                    } else {
                        self.rewrite_pat(&mut arm.pat, scrut_tys[0].as_ref(), env, span);
                    }
                    if let Some(g) = &mut arm.guard {
                        self.rewrite_expr(g, env, Some(&TypeExpr::Named("bool".to_string())));
                    }
                    self.rewrite_expr(&mut arm.body, env, inferred_arm_ty.as_ref());
                    if inferred_arm_ty.is_none() {
                        if let Some(t) = self.infer_expr_type(&arm.body, env) {
                            if t != TypeExpr::Named("void".to_string()) {
                                inferred_arm_ty = Some(t);
                            }
                        }
                    }
                    env.vars = saved;
                }
            }

            ExprKind::ArrayLit(elems) => {
                let elem_exp = match expected {
                    Some(TypeExpr::Array(et, _)) => Some(et.as_ref()),
                    _ => None,
                };
                for el in elems {
                    self.rewrite_expr(el, env, elem_exp);
                }
            }

            ExprKind::ArrayRepeat { val, .. } => {
                let elem_exp = match expected {
                    Some(TypeExpr::Array(et, _)) => Some(et.as_ref()),
                    _ => None,
                };
                self.rewrite_expr(val, env, elem_exp);
            }

            ExprKind::Not(inner) => {
                self.rewrite_expr(inner, env, Some(&TypeExpr::Named("bool".to_string())));
            }
            ExprKind::Neg(inner) | ExprKind::Deref(inner) => {
                self.rewrite_expr(inner, env, None);
            }
            ExprKind::Try(inner) => {
                self.rewrite_expr(inner, env, None);
            }
            ExprKind::Cast { expr: inner, ty } => {
                *ty = self.concretize_type(ty, span);
                self.rewrite_expr(inner, env, None);
            }
            ExprKind::Binary { op, lhs, rhs } => {
                if matches!(op, BinOp::Eq | BinOp::Ne) {
                    if is_untyped_option_or_result_leaf(lhs) && !is_untyped_option_or_result_leaf(rhs) {
                        self.rewrite_expr(rhs, env, None);
                        let rty = self.infer_expr_type(rhs, env);
                        self.rewrite_expr(lhs, env, rty.as_ref());
                    } else {
                        self.rewrite_expr(lhs, env, None);
                        let lty = self.infer_expr_type(lhs, env);
                        let rhs_exp = if is_untyped_option_or_result_leaf(rhs)
                            || matches!(&lty, Some(TypeExpr::Named(n)) if self.concrete_enums.contains_key(n))
                        {
                            lty.as_ref()
                        } else {
                            None
                        };
                        self.rewrite_expr(rhs, env, rhs_exp);
                    }
                } else {
                    self.rewrite_expr(lhs, env, None);
                    self.rewrite_expr(rhs, env, None);
                }
            }
            ExprKind::Field { base, .. } => {
                self.rewrite_expr(base, env, None);
            }
            ExprKind::Index { base, index } => {
                self.rewrite_expr(base, env, None);
                self.rewrite_expr(index, env, None);
            }
            ExprKind::SliceRange { base, lo, hi } => {
                self.rewrite_expr(base, env, None);
                self.rewrite_expr(lo, env, None);
                self.rewrite_expr(hi, env, None);
            }
            ExprKind::Forall { var, lo, hi, body, .. }
            | ExprKind::Exists { var, lo, hi, body, .. } => {
                self.rewrite_expr(lo, env, None);
                self.rewrite_expr(hi, env, None);
                let saved = env.vars.clone();
                env.vars.insert(var.clone(), TypeExpr::Named("usize".to_string()));
                self.rewrite_expr(body, env, Some(&TypeExpr::Named("bool".to_string())));
                env.vars = saved;
            }

            ExprKind::MethodCall { receiver, method, type_args, args } => {
                self.rewrite_expr(receiver, env, None);
                let rty = self.infer_expr_type(receiver, env);
                let cargs: Vec<TypeExpr> = type_args
                    .iter()
                    .map(|t| self.concretize_type(t, span))
                    .collect();

                // If `Buf<T>::pop()` on linear T or `pop_opt` / `pop_move`, instantiate `Option<T>`!
                if let Some(TypeExpr::Buf(ref elem_ty)) = rty {
                    if matches!(method.as_str(), "pop_opt" | "pop_move")
                        || (method == "pop" && self.is_linear_type_expr(elem_ty))
                    {
                        self.instantiate_type("Option", &[elem_ty.as_ref().clone()], span);
                    }
                    if method == "push" {
                        if let Some(a0) = args.first_mut() {
                            self.rewrite_expr(&mut a0.expr, env, Some(elem_ty.as_ref()));
                            for a in args.iter_mut().skip(1) {
                                self.rewrite_expr(&mut a.expr, env, None);
                            }
                            type_args.clear();
                            return;
                        }
                    }
                }
                if let Some(TypeExpr::Box(ref inner_ty)) = rty {
                    if method == "set" {
                        if let Some(a0) = args.first_mut() {
                            self.rewrite_expr(&mut a0.expr, env, Some(inner_ty.as_ref()));
                            type_args.clear();
                            return;
                        }
                    }
                }

                // Check for generic method template `Type__method`
                if let Some(TypeExpr::Named(ref tname)) = rty {
                    let tmpl_key = flint_core::mangle_method_name(tname, method);
                    if self.fn_templates.contains_key(&tmpl_key) {
                        let tmpl = self.fn_templates[&tmpl_key].clone();
                        let mut margs = cargs;
                        if margs.is_empty() {
                            let mut subst = BTreeMap::new();
                            if let Some(exp) = expected {
                                self.unify_type_expr(&tmpl.ret_ty, exp, &tmpl.type_params, &mut subst);
                            }
                            for (a, p) in args.iter_mut().zip(tmpl.params.iter().skip(1)) {
                                self.rewrite_expr(&mut a.expr, env, None);
                                if let Some(at) = self.infer_expr_type(&a.expr, env) {
                                    self.unify_type_expr(&p.ty, &at, &tmpl.type_params, &mut subst);
                                }
                            }
                            margs = tmpl
                                .type_params
                                .iter()
                                .map(|tp| {
                                    subst
                                        .get(tp)
                                        .cloned()
                                        .unwrap_or_else(|| TypeExpr::Named("u64".to_string()))
                                })
                                .collect();
                        } else {
                            for a in args.iter_mut() {
                                self.rewrite_expr(&mut a.expr, env, None);
                            }
                        }
                        let mangled_fn = self.instantiate_fn(&tmpl_key, &margs, span);
                        // Rewrite `recv.method::<U>(args)` -> `Type__method__U(recv, args)`
                        let mut new_args = Vec::with_capacity(args.len() + 1);
                        let self_mode = match tmpl.params.first().map(|p| p.mode) {
                            Some(ParamMode::Inout) => ArgMode::Inout,
                            Some(ParamMode::Move) => ArgMode::Move,
                            _ => ArgMode::Borrow,
                        };
                        new_args.push(CallArg {
                            mode: self_mode,
                            expr: *receiver.clone(),
                            span: receiver.span,
                        });
                        new_args.extend(args.iter().cloned());
                        expr.kind = ExprKind::Call {
                            callee: mangled_fn,
                            type_args: Vec::new(),
                            args: new_args,
                        };
                        return;
                    }
                    // Concrete method: propagate parameter expected types!
                    if let Some((ptys, _)) = self.concrete_fns.get(&tmpl_key).cloned() {
                        for (i, a) in args.iter_mut().enumerate() {
                            self.rewrite_expr(&mut a.expr, env, ptys.get(i + 1));
                        }
                        type_args.clear();
                        return;
                    }
                }

                for a in args.iter_mut() {
                    self.rewrite_expr(&mut a.expr, env, None);
                }
                type_args.clear();
            }

            ExprKind::Call { callee, type_args, args } => {
                // 1. Unqualified `Some(x)` / `Ok(x)` / `Err(e)` built-in constructors!
                if matches!(callee.as_str(), "Some" | "Ok" | "Err")
                    && !self.concrete_fns.contains_key(callee.as_str())
                    && !self.fn_templates.contains_key(callee.as_str())
                {
                    let (ename, vname) = match callee.as_str() {
                        "Some" => ("Option", "Some"),
                        "Ok" => ("Result", "Ok"),
                        "Err" => ("Result", "Err"),
                        _ => unreachable!(),
                    };
                    if let Some(mangled) =
                        self.resolve_builtin_enum_ctor(ename, vname, type_args, args, env, expected, span)
                    {
                        let payloads: Vec<Expr> = args.iter().map(|a| a.expr.clone()).collect();
                        expr.kind = ExprKind::EnumLit {
                            enum_name: mangled,
                            type_args: Vec::new(),
                            variant: vname.to_string(),
                            payloads,
                        };
                        return;
                    }
                }

                // 2. `Buf::new` / `Buf::with_cap` / `Buf::zeros` with `type_args: [elem_ty]`
                if matches!(callee.as_str(), "Buf::new" | "Buf::with_cap" | "Buf::zeros") {
                    for ta in type_args.iter_mut() {
                        *ta = self.concretize_type(ta, span);
                    }
                    if type_args.is_empty() {
                        if let Some(TypeExpr::Buf(et)) = expected {
                            type_args.push((**et).clone());
                        }
                    }
                    for a in args.iter_mut() {
                        self.rewrite_expr(&mut a.expr, env, None);
                    }
                    return;
                }

                if callee == "size_of" {
                    for ta in type_args.iter_mut() {
                        *ta = self.concretize_type(ta, span);
                    }
                    return;
                }

                // 3. `Box::new(val)` / `Box::<T>::new(val)`
                if callee == "Box::new" {
                    let mut elem_ty = type_args.first().map(|t| self.concretize_type(t, span));
                    if elem_ty.is_none() {
                        if let Some(TypeExpr::Box(et)) = expected {
                            elem_ty = Some((**et).clone());
                        }
                    }
                    if let Some(a0) = args.first_mut() {
                        self.rewrite_expr(&mut a0.expr, env, elem_ty.as_ref());
                        if elem_ty.is_none() {
                            elem_ty = self.infer_expr_type(&a0.expr, env);
                        }
                    }
                    for a in args.iter_mut().skip(1) {
                        self.rewrite_expr(&mut a.expr, env, None);
                    }
                    type_args.clear();
                    if let Some(et) = elem_ty {
                        type_args.push(et);
                    }
                    return;
                }

                // 4. `Type::<Args>::Variant(...)` or `Type::<Args>::assoc(...)`
                if let Some((head, tail)) = callee.rsplit_once("::") {
                    // 4a. Generic enum variant constructor (`Option::Some`, `Result::Ok`, `MyEnum::Var`)
                    if self.enum_templates.contains_key(head) {
                        if let Some(mangled) =
                            self.resolve_builtin_enum_ctor(head, tail, type_args, args, env, expected, span)
                        {
                            let payloads: Vec<Expr> = args.iter().map(|a| a.expr.clone()).collect();
                            expr.kind = ExprKind::EnumLit {
                                enum_name: mangled,
                                type_args: Vec::new(),
                                variant: tail.to_string(),
                                payloads,
                            };
                            return;
                        }
                    }

                    // 4b. Generic struct/enum associated function (`Map::<K, V>::new(...)`, `Holder::new(x)`)
                    if self.struct_templates.contains_key(head) || self.enum_templates.contains_key(head) {
                        let tparams: Vec<String> = self
                            .struct_templates
                            .get(head)
                            .map(|s| s.type_params.clone())
                            .or_else(|| self.enum_templates.get(head).map(|e| e.type_params.clone()))
                            .unwrap_or_default();
                        let mut cargs: Vec<TypeExpr> = type_args
                            .iter()
                            .map(|t| self.concretize_type(t, span))
                            .collect();
                        if cargs.is_empty() {
                            let mut subst = BTreeMap::new();
                            // Try expected type (e.g. `let m: Map<u64, u32> = Map::new()`)
                            if let Some(TypeExpr::Named(exp_n)) = expected {
                                if let Some((orig, oargs)) = self
                                    .struct_origins
                                    .get(exp_n)
                                    .or_else(|| self.enum_origins.get(exp_n))
                                {
                                    if orig == head && oargs.len() == tparams.len() {
                                        for (tp, oa) in tparams.iter().zip(oargs.iter()) {
                                            subst.insert(tp.clone(), oa.clone());
                                        }
                                    }
                                }
                            }
                            // Also try matching impl method's parameter types against call args!
                            let method_tmpl = self
                                .impl_templates
                                .get(head)
                                .and_then(|imps| {
                                    imps.iter()
                                        .find_map(|imp| imp.methods.iter().find(|m| m.name == tail).cloned())
                                });
                            if let Some(mt) = method_tmpl {
                                for (a, p) in args.iter_mut().zip(mt.params.iter()) {
                                    let pexp = subst_type(&p.ty, &subst);
                                    let pexp_opt = if has_unresolved_param(&pexp, &tparams) {
                                        None
                                    } else {
                                        Some(pexp)
                                    };
                                    self.rewrite_expr(&mut a.expr, env, pexp_opt.as_ref());
                                    if let Some(at) = self.infer_expr_type(&a.expr, env) {
                                        self.unify_type_expr(&p.ty, &at, &tparams, &mut subst);
                                    }
                                }
                            } else {
                                for a in args.iter_mut() {
                                    self.rewrite_expr(&mut a.expr, env, None);
                                }
                            }
                            cargs = tparams
                                .iter()
                                .map(|tp| {
                                    subst
                                        .get(tp)
                                        .cloned()
                                        .unwrap_or_else(|| TypeExpr::Named("u64".to_string()))
                                })
                                .collect();
                        }
                        let mangled = self.instantiate_type(head, &cargs, span);
                        let new_callee = format!("{mangled}::{tail}");
                        let key = flint_core::mangle_method_name(&mangled, tail);
                        if let Some((ptys, _)) = self.concrete_fns.get(&key).cloned() {
                            for (i, a) in args.iter_mut().enumerate() {
                                self.rewrite_expr(&mut a.expr, env, ptys.get(i));
                            }
                        } else {
                            for a in args.iter_mut() {
                                self.rewrite_expr(&mut a.expr, env, None);
                            }
                        }
                        *callee = new_callee;
                        type_args.clear();
                        return;
                    }

                    // 4c. Concrete enum variant constructor (`Expr::Bin(op, l, r)` or `Color::Rgb(r, g, b)`)
                    if let Some(vs) = self.concrete_enums.get(head).cloned() {
                        if let Some((_, ptys)) = vs.iter().find(|(vn, _)| vn == tail) {
                            for (i, a) in args.iter_mut().enumerate() {
                                self.rewrite_expr(&mut a.expr, env, ptys.get(i));
                            }
                            type_args.clear();
                            return;
                        }
                    }

                    // 4d. Concrete associated function `Type::assoc(...)`
                    let assoc_key = flint_core::mangle_method_name(head, tail);
                    if let Some((ptys, _)) = self.concrete_fns.get(&assoc_key).cloned() {
                        for (i, a) in args.iter_mut().enumerate() {
                            self.rewrite_expr(&mut a.expr, env, ptys.get(i));
                        }
                        type_args.clear();
                        return;
                    }
                }

                // 5. Generic free function call `foo::<T>(...)` or inferred `foo(...)`
                if self.fn_templates.contains_key(callee.as_str()) {
                    let tmpl = self.fn_templates[callee.as_str()].clone();
                    let mut cargs: Vec<TypeExpr> = type_args
                        .iter()
                        .map(|t| self.concretize_type(t, span))
                        .collect();
                    if cargs.is_empty() {
                        let mut subst = BTreeMap::new();
                        if let Some(exp) = expected {
                            self.unify_type_expr(&tmpl.ret_ty, exp, &tmpl.type_params, &mut subst);
                        }
                        for (a, p) in args.iter_mut().zip(tmpl.params.iter()) {
                            let pexp = subst_type(&p.ty, &subst);
                            let pexp_opt = if has_unresolved_param(&pexp, &tmpl.type_params) {
                                None
                            } else {
                                Some(pexp)
                            };
                            self.rewrite_expr(&mut a.expr, env, pexp_opt.as_ref());
                            if let Some(at) = self.infer_expr_type(&a.expr, env) {
                                self.unify_type_expr(&p.ty, &at, &tmpl.type_params, &mut subst);
                            }
                        }
                        cargs = tmpl
                            .type_params
                            .iter()
                            .map(|tp| {
                                subst
                                    .get(tp)
                                    .cloned()
                                    .unwrap_or_else(|| TypeExpr::Named("u64".to_string()))
                            })
                            .collect();
                    }
                    let mangled = self.instantiate_fn(callee, &cargs, span);
                    if let Some((ptys, _)) = self.concrete_fns.get(&mangled).cloned() {
                        for (i, a) in args.iter_mut().enumerate() {
                            self.rewrite_expr(&mut a.expr, env, ptys.get(i));
                        }
                    } else {
                        for a in args.iter_mut() {
                            self.rewrite_expr(&mut a.expr, env, None);
                        }
                    }
                    *callee = mangled;
                    type_args.clear();
                    return;
                }

                // 6. Regular concrete function call
                if let Some((ptys, _)) = self.concrete_fns.get(callee.as_str()).cloned() {
                    for (i, a) in args.iter_mut().enumerate() {
                        self.rewrite_expr(&mut a.expr, env, ptys.get(i));
                    }
                } else {
                    for a in args.iter_mut() {
                        self.rewrite_expr(&mut a.expr, env, None);
                    }
                }
                type_args.clear();
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_builtin_enum_ctor(
        &mut self,
        enum_name: &str,
        variant: &str,
        type_args: &mut Vec<TypeExpr>,
        args: &mut [CallArg],
        env: &mut LocalTyEnv,
        expected: Option<&TypeExpr>,
        span: Span,
    ) -> Option<String> {
        let tmpl = self.enum_templates.get(enum_name)?.clone();
        let mut cargs: Vec<TypeExpr> = type_args
            .iter()
            .map(|t| self.concretize_type(t, span))
            .collect();
        if cargs.is_empty() {
            let mut subst = BTreeMap::new();
            if let Some(TypeExpr::Named(exp_n)) = expected {
                if let Some((orig, oargs)) = self.enum_origins.get(exp_n) {
                    if orig == enum_name && oargs.len() == tmpl.type_params.len() {
                        for (tp, oa) in tmpl.type_params.iter().zip(oargs.iter()) {
                            subst.insert(tp.clone(), oa.clone());
                        }
                    }
                }
            }
            if let Some(vdecl) = tmpl.variants.iter().find(|v| v.name == variant) {
                for (a, pty) in args.iter_mut().zip(vdecl.payloads.iter()) {
                    let pexp = subst_type(pty, &subst);
                    let pexp_opt = if has_unresolved_param(&pexp, &tmpl.type_params) {
                        None
                    } else {
                        Some(pexp)
                    };
                    self.rewrite_expr(&mut a.expr, env, pexp_opt.as_ref());
                    if let Some(at) = self.infer_expr_type(&a.expr, env) {
                        self.unify_type_expr(pty, &at, &tmpl.type_params, &mut subst);
                    }
                }
            }
            cargs = tmpl
                .type_params
                .iter()
                .map(|tp| {
                    subst
                        .get(tp)
                        .cloned()
                        .unwrap_or_else(|| TypeExpr::Named("u64".to_string()))
                })
                .collect();
        }
        let mangled = self.instantiate_type(enum_name, &cargs, span);
        let ptys = self
            .concrete_enums
            .get(&mangled)
            .and_then(|vs| vs.iter().find(|(n, _)| n == variant).map(|(_, ts)| ts.clone()))
            .unwrap_or_default();
        for (i, a) in args.iter_mut().enumerate() {
            self.rewrite_expr(&mut a.expr, env, ptys.get(i));
        }
        type_args.clear();
        Some(mangled)
    }

    fn extract_option_expected(&mut self, expected: Option<&TypeExpr>, span: Span) -> Option<String> {
        match expected {
            Some(TypeExpr::Named(n)) => {
                if self.enum_origins.get(n).is_some_and(|(o, _)| o == "Option") {
                    Some(n.clone())
                } else {
                    None
                }
            }
            Some(TypeExpr::Generic { name, args }) if name == "Option" && args.len() == 1 => {
                let c0 = self.concretize_type(&args[0], span);
                Some(self.instantiate_type("Option", &[c0], span))
            }
            _ => None,
        }
    }

    fn rewrite_tuple_pat(
        &mut self,
        pat: &mut MatchPat,
        scrut_tys: &[Option<TypeExpr>],
        env: &mut LocalTyEnv,
        span: Span,
    ) {
        match pat {
            MatchPat::Tuple(sub_pats, _) => {
                for (i, sp) in sub_pats.iter_mut().enumerate() {
                    let sty = scrut_tys.get(i).and_then(|o| o.as_ref());
                    self.rewrite_pat(sp, sty, env, span);
                }
            }
            MatchPat::Wildcard(_) => {}
            other => {
                self.rewrite_pat(other, scrut_tys.first().and_then(|o| o.as_ref()), env, span);
            }
        }
    }

    fn rewrite_pat(
        &mut self,
        pat: &mut MatchPat,
        scrut_ty: Option<&TypeExpr>,
        env: &mut LocalTyEnv,
        span: Span,
    ) {
        match pat {
            MatchPat::Wildcard(_) | MatchPat::Int(_, _) | MatchPat::Bool(_, _) => {}
            MatchPat::Bind(name, _) => {
                if let Some(st) = scrut_ty {
                    env.vars.insert(name.clone(), st.clone());
                }
            }
            MatchPat::Tuple(sub_pats, _) => {
                for sp in sub_pats {
                    self.rewrite_pat(sp, None, env, span);
                }
            }
            MatchPat::Variant { enum_name, type_args, variant, binds, .. } => {
                if !type_args.is_empty() && self.enum_templates.contains_key(enum_name.as_str()) {
                    let cargs: Vec<TypeExpr> = type_args
                        .iter()
                        .map(|t| self.concretize_type(t, span))
                        .collect();
                    *enum_name = self.instantiate_type(enum_name, &cargs, span);
                    type_args.clear();
                } else if enum_name.is_empty()
                    || self.enum_templates.contains_key(enum_name.as_str())
                {
                    if let Some(TypeExpr::Named(sn)) = scrut_ty {
                        if self.concrete_enums.contains_key(sn) {
                            *enum_name = sn.clone();
                        }
                    }
                    type_args.clear();
                }
                let ptys = self
                    .concrete_enums
                    .get(enum_name.as_str())
                    .and_then(|vs| vs.iter().find(|(n, _)| n == variant).map(|(_, ts)| ts.clone()))
                    .unwrap_or_default();
                for (i, b) in binds.iter_mut().enumerate() {
                    self.rewrite_pat(b, ptys.get(i), env, span);
                }
            }
        }
    }

    fn is_linear_type_expr(&self, te: &TypeExpr) -> bool {
        let mut vis = BTreeSet::new();
        self.is_linear_type_expr_rec(te, &mut vis)
    }

    fn is_linear_type_expr_rec(&self, te: &TypeExpr, vis: &mut BTreeSet<String>) -> bool {
        match te {
            TypeExpr::Buf(_) | TypeExpr::Box(_) => true,
            TypeExpr::Named(n) => {
                if !vis.insert(n.clone()) {
                    return false;
                }
                if let Some((is_lin, _)) = self.concrete_structs.get(n) {
                    return *is_lin;
                }
                if let Some(vs) = self.concrete_enums.get(n) {
                    return vs
                        .iter()
                        .any(|(_, ptys)| ptys.iter().any(|p| self.is_linear_type_expr_rec(p, vis)));
                }
                false
            }
            _ => false,
        }
    }

    fn infer_joined_int(&self, join: IntJoin, parts: &[&Expr], env: &LocalTyEnv) -> Option<TypeExpr> {
        let tys: Vec<Option<TypeExpr>> = parts.iter().map(|e| self.infer_expr_type(e, env)).collect();
        let named: Vec<(&Expr, Option<&str>)> = parts
            .iter()
            .zip(&tys)
            .map(|(e, t)| (*e, t.as_ref().and_then(|t| if let TypeExpr::Named(n) = t { Some(n.as_str()) } else { None })))
            .collect();
        // Not all integers (for example floats): the first known type, as before.
        join_int_names(join, &named)
            .map(TypeExpr::Named)
            .or_else(|| tys.iter().flatten().find(|t| **t != TypeExpr::Named("void".to_string())).cloned())
    }

    fn infer_expr_type(&self, expr: &Expr, env: &LocalTyEnv) -> Option<TypeExpr> {
        match &expr.kind {
            ExprKind::Int(v) => {
                if *v > u64::MAX as u128 {
                    Some(TypeExpr::Named("u128".to_string()))
                } else {
                    Some(TypeExpr::Named("u64".to_string()))
                }
            }
            ExprKind::Float(_, Some(true)) => Some(TypeExpr::Named("f32".to_string())),
            ExprKind::Float(_, _) => Some(TypeExpr::Named("f64".to_string())),
            ExprKind::Byte(_) => Some(TypeExpr::Named("u8".to_string())),
            ExprKind::Bool(_) => Some(TypeExpr::Named("bool".to_string())),
            ExprKind::Str(_) => Some(TypeExpr::Named("str".to_string())),
            ExprKind::Embed { .. } => Some(TypeExpr::Slice(Box::new(TypeExpr::Named("u8".to_string())))),
            ExprKind::Var(n) => env
                .vars
                .get(n)
                .cloned()
                .or_else(|| self.concrete_consts.get(n).cloned()),
            ExprKind::StructLit { name, .. } => Some(TypeExpr::Named(name.clone())),
            ExprKind::EnumLit { enum_name, .. } => Some(TypeExpr::Named(enum_name.clone())),
            ExprKind::Cast { ty, .. } => Some(ty.clone()),
            ExprKind::Not(inner) => match self.infer_expr_type(inner, env) {
                Some(TypeExpr::Named(ref n))
                    if matches!(
                        n.as_str(),
                        "u8" | "u16" | "u32" | "u64" | "usize" | "u128"
                            | "i8" | "i16" | "i32" | "i64" | "isize" | "i128"
                    ) =>
                {
                    Some(TypeExpr::Named(n.clone()))
                }
                _ => Some(TypeExpr::Named("bool".to_string())),
            },
            ExprKind::Neg(inner) => match &inner.kind {
                ExprKind::Int(v) if *v > (1u128 << 63) => Some(TypeExpr::Named("i128".to_string())),
                ExprKind::Int(_) => Some(TypeExpr::Named("i64".to_string())),
                _ => self.infer_expr_type(inner, env),
            },
            ExprKind::Deref(inner) => match self.infer_expr_type(inner, env)? {
                TypeExpr::Box(t) => Some(*t),
                _ => None,
            },
            ExprKind::Try(inner) => {
                let it = self.infer_expr_type(inner, env)?;
                if let TypeExpr::Named(en) = it {
                    if let Some((orig, args)) = self.enum_origins.get(&en) {
                        if (orig == "Option" || orig == "Result") && !args.is_empty() {
                            return Some(args[0].clone());
                        }
                    }
                }
                None
            }
            ExprKind::Binary { op, lhs, rhs } => match op {
                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
                | BinOp::And | BinOp::Or | BinOp::Implies => {
                    Some(TypeExpr::Named("bool".to_string()))
                }
                BinOp::Shl | BinOp::Shr => self.infer_joined_int(IntJoin::Operands, &[lhs], env),
                _ => self.infer_joined_int(IntJoin::Operands, &[lhs, rhs], env),
            },
            ExprKind::Field { base, field } => {
                let bt = self.infer_expr_type(base, env)?;
                match (&bt, field.as_str()) {
                    (TypeExpr::Slice(_) | TypeExpr::Buf(_) | TypeExpr::Array(_, _), "len")
                    | (TypeExpr::Buf(_), "cap") => Some(TypeExpr::Named("usize".to_string())),
                    (TypeExpr::Named(s), "len") if s == "str" => {
                        Some(TypeExpr::Named("usize".to_string()))
                    }
                    (TypeExpr::Named(sn), f) => self
                        .concrete_structs
                        .get(sn)
                        .and_then(|(_, fs)| fs.iter().find(|(n, _)| n == f).map(|(_, t)| t.clone())),
                    _ => None,
                }
            }
            ExprKind::Index { base, .. } => match self.infer_expr_type(base, env)? {
                TypeExpr::Slice(et) | TypeExpr::Buf(et) | TypeExpr::Array(et, _) => Some(*et),
                _ => None,
            },
            ExprKind::SliceRange { base, .. } => self.infer_expr_type(base, env),
            ExprKind::ArrayLit(elems) => {
                let vt = elems
                    .first()
                    .and_then(|e| self.infer_expr_type(e, env))?;
                Some(TypeExpr::Array(Box::new(vt), elems.len()))
            }
            ExprKind::ArrayRepeat { val, len } => {
                let vt = self.infer_expr_type(val, env)?;
                Some(TypeExpr::Array(Box::new(vt), *len))
            }
            ExprKind::Block(blk) => blk.tail.as_ref().and_then(|t| self.infer_expr_type(t, env)),
            ExprKind::If { then_blk, else_blk, .. } => {
                let tails = [Some(then_blk), else_blk.as_ref()];
                let values: Vec<&Expr> = tails.into_iter().flatten().filter_map(|b| b.tail.as_deref()).collect();
                self.infer_joined_int(IntJoin::Arms, &values, env)
            }
            ExprKind::Match { arms, .. } => {
                let values: Vec<&Expr> = arms
                    .iter()
                    .map(|a| &a.body)
                    .filter(|b| !matches!(&b.kind, ExprKind::Block(b) if b.tail.is_none()))
                    .collect();
                self.infer_joined_int(IntJoin::Arms, &values, env)
            }
            ExprKind::Call { callee, type_args, .. } => {
                match callee.as_str() {
                    "Buf::new" | "Buf::with_cap" | "Buf::zeros" => {
                        return type_args.first().map(|t| TypeExpr::Buf(Box::new(t.clone())));
                    }
                    "Box::new" => {
                        return type_args.first().map(|t| TypeExpr::Box(Box::new(t.clone())));
                    }
                    "eq" => return Some(TypeExpr::Named("bool".to_string())),
                    "cmp_ord" => return Some(TypeExpr::Named("i32".to_string())),
                    "size_of" => return Some(TypeExpr::Named("usize".to_string())),
                    "fast_hash_of" | "hash_of" | "sip_hash_of" => {
                        return Some(TypeExpr::Named("u64".to_string()));
                    }
                    "BufU8::new" | "BufU8::with_cap" | "BufU8::zeros" => {
                        return Some(TypeExpr::Buf(Box::new(TypeExpr::Named("u8".to_string()))));
                    }
                    "BufU32::new" | "BufU32::with_cap" | "BufU32::zeros" => {
                        return Some(TypeExpr::Buf(Box::new(TypeExpr::Named("u32".to_string()))));
                    }
                    "BufU64::new" | "BufU64::with_cap" | "BufU64::zeros" => {
                        return Some(TypeExpr::Buf(Box::new(TypeExpr::Named("u64".to_string()))));
                    }
                    "BufI64::new" | "BufI64::with_cap" | "BufI64::zeros" => {
                        return Some(TypeExpr::Buf(Box::new(TypeExpr::Named("i64".to_string()))));
                    }
                    "BufI128::new" | "BufI128::with_cap" | "BufI128::zeros" => {
                        return Some(TypeExpr::Buf(Box::new(TypeExpr::Named("i128".to_string()))));
                    }
                    "BufU128::new" | "BufU128::with_cap" | "BufU128::zeros" => {
                        return Some(TypeExpr::Buf(Box::new(TypeExpr::Named("u128".to_string()))));
                    }
                    "BufF32::new" | "BufF32::with_cap" | "BufF32::zeros" => {
                        return Some(TypeExpr::Buf(Box::new(TypeExpr::Named("f32".to_string()))));
                    }
                    "BufF64::new" | "BufF64::with_cap" | "BufF64::zeros" => {
                        return Some(TypeExpr::Buf(Box::new(TypeExpr::Named("f64".to_string()))));
                    }
                    _ => {}
                }
                if let Some((head, tail)) = callee.rsplit_once("::") {
                    if self.concrete_enums.contains_key(head) {
                        return Some(TypeExpr::Named(head.to_string()));
                    }
                    let key = flint_core::mangle_method_name(head, tail);
                    if let Some((_, rt)) = self.concrete_fns.get(&key) {
                        return Some(rt.clone());
                    }
                }
                self.concrete_fns.get(callee.as_str()).map(|(_, rt)| rt.clone())
            }
            ExprKind::MethodCall { receiver, method, .. } => {
                let rty = self.infer_expr_type(receiver, env)?;
                match (&rty, method.as_str()) {
                    (TypeExpr::Box(inner), "get" | "as_ref" | "unbox") => Some((**inner).clone()),
                    (TypeExpr::Buf(elem), "pop_opt" | "pop_move") => {
                        Some(TypeExpr::Named(mangle_generic("Option", &[elem.as_ref().clone()])))
                    }
                    (TypeExpr::Buf(elem), "pop") => {
                        if self.is_linear_type_expr(elem) {
                            Some(TypeExpr::Named(mangle_generic("Option", &[elem.as_ref().clone()])))
                        } else {
                            Some((**elem).clone())
                        }
                    }
                    (TypeExpr::Buf(elem), "as_slice" | "slice") => {
                        Some(TypeExpr::Slice(elem.clone()))
                    }
                    (TypeExpr::Named(s), "as_bytes") if s == "str" => {
                        Some(TypeExpr::Slice(Box::new(TypeExpr::Named("u8".to_string()))))
                    }
                    (TypeExpr::Named(tname), m) => {
                        let key = flint_core::mangle_method_name(tname, m);
                        self.concrete_fns.get(&key).map(|(_, rt)| rt.clone())
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }
    fn unify_type_expr(
        &self,
        pat: &TypeExpr,
        concrete: &TypeExpr,
        tparams: &[String],
        subst: &mut BTreeMap<String, TypeExpr>,
    ) -> bool {
        match pat {
            TypeExpr::Named(n) if tparams.iter().any(|tp| tp == n) => {
                if let Some(existing) = subst.get(n) {
                    existing == concrete
                } else {
                    subst.insert(n.clone(), concrete.clone());
                    true
                }
            }
            TypeExpr::Slice(p_in) => match concrete {
                TypeExpr::Slice(c_in) => self.unify_type_expr(p_in, c_in, tparams, subst),
                _ => false,
            },
            TypeExpr::Buf(p_in) => match concrete {
                TypeExpr::Buf(c_in) => self.unify_type_expr(p_in, c_in, tparams, subst),
                _ => false,
            },
            TypeExpr::Box(p_in) => match concrete {
                TypeExpr::Box(c_in) => self.unify_type_expr(p_in, c_in, tparams, subst),
                _ => false,
            },
            TypeExpr::Array(p_in, pn) => match concrete {
                TypeExpr::Array(c_in, cn) if pn == cn => {
                    self.unify_type_expr(p_in, c_in, tparams, subst)
                }
                _ => false,
            },
            TypeExpr::Generic { name: pn, args: pargs } => match concrete {
                TypeExpr::Generic { name: cn, args: cargs }
                    if pn == cn && pargs.len() == cargs.len() =>
                {
                    pargs
                        .iter()
                        .zip(cargs.iter())
                        .all(|(p, c)| self.unify_type_expr(p, c, tparams, subst))
                }
                TypeExpr::Named(cn) => {
                    if let Some((orig, oargs)) = self
                        .struct_origins
                        .get(cn)
                        .or_else(|| self.enum_origins.get(cn))
                    {
                        if orig == pn && oargs.len() == pargs.len() {
                            return pargs
                                .iter()
                                .zip(oargs.iter())
                                .all(|(p, c)| self.unify_type_expr(p, c, tparams, subst));
                        }
                    }
                    false
                }
                _ => false,
            },
            _ => pat == concrete,
        }
    }
}

struct LocalTyEnv {
    vars: BTreeMap<String, TypeExpr>,
    ret_ty: TypeExpr,
}

impl LocalTyEnv {
    fn new(ret_ty: TypeExpr) -> Self {
        Self { vars: BTreeMap::new(), ret_ty }
    }
}

fn is_untyped_option_or_result_leaf(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Var(n) => n == "None",
        ExprKind::Call { callee, type_args, .. } => {
            type_args.is_empty() && matches!(callee.as_str(), "Ok" | "Err" | "Result::Ok" | "Result::Err")
        }
        ExprKind::EnumLit { enum_name, type_args, .. } => {
            type_args.is_empty() && matches!(enum_name.as_str(), "Option" | "Result")
        }
        _ => false,
    }
}

fn desugar_if_let(
    pat: MatchPat,
    scrutinee: Expr,
    then_blk: Block,
    else_blk: Option<Block>,
    span: Span,
) -> Expr {
    let else_expr = match else_blk {
        Some(eb) => {
            let sp = eb.span;
            Expr { kind: ExprKind::Block(eb), span: sp }
        }
        None => Expr {
            kind: ExprKind::Block(Block { stmts: Vec::new(), tail: None, span }),
            span,
        },
    };
    let then_sp = then_blk.span;
    Expr {
        kind: ExprKind::Match {
            scrutinee: Box::new(scrutinee),
            arms: vec![
                MatchArm {
                    pat,
                    guard: None,
                    body: Expr { kind: ExprKind::Block(then_blk), span: then_sp },
                    span: then_sp,
                },
                MatchArm {
                    pat: MatchPat::Wildcard(span),
                    guard: None,
                    body: else_expr,
                    span,
                },
            ],
        },
        span,
    }
}

fn has_unresolved_param(te: &TypeExpr, tparams: &[String]) -> bool {
    match te {
        TypeExpr::Named(n) => tparams.iter().any(|tp| tp == n),
        TypeExpr::Slice(i) | TypeExpr::Buf(i) | TypeExpr::Box(i) | TypeExpr::Array(i, _) => {
            has_unresolved_param(i, tparams)
        }
        TypeExpr::Generic { args, .. } => args.iter().any(|a| has_unresolved_param(a, tparams)),
        TypeExpr::FnPtr { params, ret, .. } => {
            params.iter().any(|p| has_unresolved_param(p, tparams))
                || has_unresolved_param(ret, tparams)
        }
        TypeExpr::Refined { .. } => false,
    }
}

fn subst_type(te: &TypeExpr, subst: &BTreeMap<String, TypeExpr>) -> TypeExpr {
    match te {
        TypeExpr::Named(n) => subst.get(n).cloned().unwrap_or_else(|| te.clone()),
        TypeExpr::Slice(i) => TypeExpr::Slice(Box::new(subst_type(i, subst))),
        TypeExpr::Buf(i) => TypeExpr::Buf(Box::new(subst_type(i, subst))),
        TypeExpr::Box(i) => TypeExpr::Box(Box::new(subst_type(i, subst))),
        TypeExpr::Array(i, n) => TypeExpr::Array(Box::new(subst_type(i, subst)), *n),
        TypeExpr::Generic { name, args } => TypeExpr::Generic {
            name: name.clone(),
            args: args.iter().map(|a| subst_type(a, subst)).collect(),
        },
        TypeExpr::FnPtr { is_extern_c, params, ret } => TypeExpr::FnPtr {
            is_extern_c: *is_extern_c,
            params: params.iter().map(|p| subst_type(p, subst)).collect(),
            ret: Box::new(subst_type(ret, subst)),
        },
        TypeExpr::Refined { .. } => te.clone(),
    }
}

fn subst_fn_decl(f: &mut FnDecl, subst: &BTreeMap<String, TypeExpr>) {
    for p in &mut f.params {
        p.ty = subst_type(&p.ty, subst);
    }
    f.ret_ty = subst_type(&f.ret_ty, subst);
    for req in &mut f.requires {
        subst_expr(req, subst);
    }
    for ens in &mut f.ensures {
        subst_expr(ens, subst);
    }
    if let Some(dec) = &mut f.decreases {
        subst_expr(dec, subst);
    }
    subst_block(&mut f.body, subst);
}

fn subst_block(blk: &mut Block, subst: &BTreeMap<String, TypeExpr>) {
    for s in &mut blk.stmts {
        subst_stmt(s, subst);
    }
    if let Some(t) = &mut blk.tail {
        subst_expr(t, subst);
    }
}

fn subst_stmt(stmt: &mut Stmt, subst: &BTreeMap<String, TypeExpr>) {
    match stmt {
        Stmt::Let { ty, init, .. } => {
            if let Some(t) = ty {
                *t = subst_type(t, subst);
            }
            subst_expr(init, subst);
        }
        Stmt::Assign { target, value, .. } => {
            match target {
                LValue::Index { index, .. } | LValue::FieldIndex { index, .. } => {
                    subst_expr(index, subst);
                }
                LValue::Place(expr, _) => {
                    subst_expr(expr, subst);
                }
                _ => {}
            }
            subst_expr(value, subst);
        }
        Stmt::While { cond, invariants, decreases, body, .. } => {
            subst_expr(cond, subst);
            for inv in invariants {
                subst_expr(inv, subst);
            }
            if let Some(d) = decreases {
                subst_expr(d, subst);
            }
            subst_block(body, subst);
        }
        Stmt::WhileLet { pat, scrutinee, body, .. } => {
            subst_pat(pat, subst);
            subst_expr(scrutinee, subst);
            subst_block(body, subst);
        }
        Stmt::ForRange { lo, hi, invariants, body, .. } => {
            subst_expr(lo, subst);
            subst_expr(hi, subst);
            for inv in invariants {
                subst_expr(inv, subst);
            }
            subst_block(body, subst);
        }
        Stmt::If { cond, then_blk, else_blk, .. } => {
            subst_expr(cond, subst);
            subst_block(then_blk, subst);
            if let Some(eb) = else_blk {
                subst_block(eb, subst);
            }
        }
        Stmt::IfLet { pat, scrutinee, then_blk, else_blk, .. } => {
            subst_pat(pat, subst);
            subst_expr(scrutinee, subst);
            subst_block(then_blk, subst);
            if let Some(eb) = else_blk {
                subst_block(eb, subst);
            }
        }
        Stmt::Defer { body, .. }
        | Stmt::Scope { body, .. }
        | Stmt::Spawn { body, .. }
        | Stmt::Provide { body, .. } => subst_block(body, subst),
        Stmt::Check { cond, .. } => subst_expr(cond, subst),
        Stmt::Assert { pred, witnesses, .. } => {
            subst_expr(pred, subst);
            for w in witnesses {
                subst_expr(w, subst);
            }
        }
        Stmt::Witness { exprs, .. } => {
            for w in exprs {
                subst_expr(w, subst);
            }
        }
        Stmt::UseLemma { args, .. } => {
            for a in args {
                subst_expr(a, subst);
            }
        }
        Stmt::Return { value: Some(v), .. } => subst_expr(v, subst),
        Stmt::Return { value: None, .. } | Stmt::Break(_, _) | Stmt::Continue(_, _) => {}
        Stmt::Expr { expr, .. } => subst_expr(expr, subst),
    }
}

fn subst_pat(pat: &mut MatchPat, subst: &BTreeMap<String, TypeExpr>) {
    match pat {
        MatchPat::Variant { type_args, binds, .. } => {
            for ta in type_args {
                *ta = subst_type(ta, subst);
            }
            for b in binds {
                subst_pat(b, subst);
            }
        }
        MatchPat::Tuple(ps, _) => {
            for p in ps {
                subst_pat(p, subst);
            }
        }
        _ => {}
    }
}

fn subst_expr(expr: &mut Expr, subst: &BTreeMap<String, TypeExpr>) {
    match &mut expr.kind {
        ExprKind::StructLit { type_args, fields, .. } => {
            for ta in type_args {
                *ta = subst_type(ta, subst);
            }
            for (_, fe) in fields {
                subst_expr(fe, subst);
            }
        }
        ExprKind::EnumLit { type_args, payloads, .. } => {
            for ta in type_args {
                *ta = subst_type(ta, subst);
            }
            for p in payloads {
                subst_expr(p, subst);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            subst_expr(scrutinee, subst);
            for arm in arms {
                subst_pat(&mut arm.pat, subst);
                if let Some(g) = &mut arm.guard {
                    subst_expr(g, subst);
                }
                subst_expr(&mut arm.body, subst);
            }
        }
        ExprKind::If { cond, then_blk, else_blk } => {
            subst_expr(cond, subst);
            subst_block(then_blk, subst);
            if let Some(eb) = else_blk {
                subst_block(eb, subst);
            }
        }
        ExprKind::IfLet { pat, scrutinee, then_blk, else_blk } => {
            subst_pat(pat, subst);
            subst_expr(scrutinee, subst);
            subst_block(then_blk, subst);
            if let Some(eb) = else_blk {
                subst_block(eb, subst);
            }
        }
        ExprKind::Block(b) => subst_block(b, subst),
        ExprKind::Tuple(els) | ExprKind::ArrayLit(els) => {
            for el in els {
                subst_expr(el, subst);
            }
        }
        ExprKind::ArrayRepeat { val, .. }
        | ExprKind::Not(val)
        | ExprKind::Neg(val)
        | ExprKind::Deref(val)
        | ExprKind::Try(val)
        | ExprKind::Field { base: val, .. } => subst_expr(val, subst),
        ExprKind::Cast { expr: inner, ty } => {
            subst_expr(inner, subst);
            *ty = subst_type(ty, subst);
        }
        ExprKind::Binary { lhs, rhs, .. } | ExprKind::Index { base: lhs, index: rhs } => {
            subst_expr(lhs, subst);
            subst_expr(rhs, subst);
        }
        ExprKind::SliceRange { base, lo, hi } => {
            subst_expr(base, subst);
            subst_expr(lo, subst);
            subst_expr(hi, subst);
        }
        ExprKind::Forall { lo, hi, body, .. } | ExprKind::Exists { lo, hi, body, .. } => {
            subst_expr(lo, subst);
            subst_expr(hi, subst);
            subst_expr(body, subst);
        }
        ExprKind::Call { type_args, args, .. } => {
            for ta in type_args {
                *ta = subst_type(ta, subst);
            }
            for a in args {
                subst_expr(&mut a.expr, subst);
            }
        }
        ExprKind::MethodCall { receiver, type_args, args, .. } => {
            subst_expr(receiver, subst);
            for ta in type_args {
                *ta = subst_type(ta, subst);
            }
            for a in args {
                subst_expr(&mut a.expr, subst);
            }
        }
        _ => {}
    }
}
