use flint_core::Span;

#[derive(Debug, Clone)]
pub struct Program {
    pub items: Vec<Item>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum LinkKind {
    Framework,
    Lib,
}

#[derive(Debug, Clone)]
pub struct LinkDecl {
    pub attrs: Vec<Attr>,
    pub kind: LinkKind,
    pub name: String,
    pub span: Span,
}

#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum Item {
    Use { attrs: Vec<Attr>, path: String, alias: Option<String>, span: Span },
    Link(LinkDecl),
    Fn(FnDecl),
    Theorem(TheoremDecl),
    ExternFn(ExternFnDecl),
    Struct(StructDecl),
    Enum(EnumDecl),
    Impl(ImplDecl),
    Const(ConstDecl),
    Test(TestDecl),
}

#[derive(Debug, Clone)]
pub struct TheoremDecl {
    pub is_lemma: bool,
    pub name: String,
    pub name_span: Span,
    pub params: Vec<Param>,
    pub requires: Vec<Expr>,
    pub ensures: Vec<Expr>,
    pub proof: Vec<ProofStep>,
    pub span: Span,
}

impl TheoremDecl {
    pub fn canonical_fingerprint(&self) -> String {
        format!("{self:?}")
    }
}

#[derive(Debug, Clone)]
pub enum ProofStep {
    Tactic(String, Span),
    Assert {
        pred: Expr,
        witnesses: Vec<Expr>,
        span: Span,
    },
    Witness {
        expr: Expr,
        span: Span,
    },
    UseLemma {
        name: String,
        args: Vec<Expr>,
        span: Span,
    },
    ByCases {
        cond: Expr,
        then_steps: Vec<ProofStep>,
        else_steps: Option<Vec<ProofStep>>,
        span: Span,
    },
    Induction {
        var: String,
        base_steps: Vec<ProofStep>,
        step_steps: Vec<ProofStep>,
        span: Span,
    },
    Intro {
        var: String,
        span: Span,
    },
    Sorry(Span),
}

#[derive(Debug, Clone)]
pub struct Attr {
    pub name: String,
    pub args: Vec<String>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct StructDecl {
    pub attrs: Vec<Attr>,
    pub is_pub: bool,
    pub is_linear: bool,
    pub name: String,
    pub name_span: Span,
    pub type_params: Vec<String>,
    pub fields: Vec<(String, TypeExpr, Span)>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct EnumDecl {
    pub attrs: Vec<Attr>,
    pub is_pub: bool,
    pub name: String,
    pub name_span: Span,
    pub type_params: Vec<String>,
    pub variants: Vec<EnumVariant>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct ImplDecl {
    pub attrs: Vec<Attr>,
    pub type_params: Vec<String>,
    pub type_name: String,
    pub type_args: Vec<TypeExpr>,
    pub methods: Vec<FnDecl>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct ConstDecl {
    pub attrs: Vec<Attr>,
    pub is_pub: bool,
    pub name: String,
    pub ty: TypeExpr,
    pub value: Expr,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct EnumVariant {
    pub name: String,
    pub payloads: Vec<TypeExpr>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct ExternFnDecl {
    pub attrs: Vec<Attr>,
    pub is_pub: bool,
    pub import_module: String,
    pub import_name: String,
    /// The library that `@link(lib = "...")` names for this function (on Windows, its DLL).
    pub link_lib: Option<String>,
    pub name: String,
    pub name_span: Span,
    pub sig_span: Span,
    pub params: Vec<Param>,
    pub ret_ty: TypeExpr,
    pub effects: Vec<String>,
    pub effect_spans: Vec<Span>,
    pub span: Span,
}

/// What a proof knows about a `spec fn`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpecMode {
    /// A proof sees the definition.
    #[default]
    Open,
    /// `opaque spec fn`: a proof sees the definition only after `reveal f(args)`.
    Opaque,
    /// A `spec fn` with no body: a proof knows only that equal inputs give equal outputs.
    NoBody,
}

/// The name of the built-in lemma that `reveal f(args)` applies. A space cannot be in a user's name.
pub const REVEAL_PREFIX: &str = "reveal ";

#[derive(Debug, Clone)]
pub struct FnDecl {
    pub attrs: Vec<Attr>,
    pub is_pub: bool,
    pub is_spec: bool,
    pub spec_mode: SpecMode,
    pub is_extern_c: bool,
    pub name: String,
    pub name_span: Span,
    pub type_params: Vec<String>,
    pub sig_span: Span,
    /// Byte offset right after `)` or return type (before `with` / `{`), for inserting ` with { Eff }`.
    pub sig_end_pos: usize,
    pub params: Vec<Param>,
    pub ret_ty: TypeExpr,
    pub effects: Vec<String>,
    pub effect_spans: Vec<Span>,
    pub with_span: Option<Span>,
    /// Byte offset immediately after the last effect name inside `with { ... }` (or after `{` if empty).
    pub with_effects_end: Option<usize>,
    pub requires: Vec<Expr>,
    pub ensures: Vec<Expr>,
    pub decreases: Option<Expr>,
    pub body: Block,
    pub proof: Option<Vec<ProofStep>>,
    pub span: Span,
}

impl FnDecl {
    pub fn export_name(&self) -> Option<String> {
        for a in &self.attrs {
            if a.name == "export" {
                return Some(a.args.first().cloned().unwrap_or_else(|| self.name.clone()));
            }
        }
        None
    }

    pub fn canonical_fingerprint(&self) -> String {
        format!("{self:?}")
    }
}

#[derive(Debug, Clone)]
pub struct TestDecl {
    pub attrs: Vec<Attr>,
    pub name: String,
    pub body: Block,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamMode {
    Borrow,
    Inout,
    Move,
}

#[derive(Debug, Clone)]
pub struct Param {
    pub mode: ParamMode,
    pub name: String,
    pub ty: TypeExpr,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypeExpr {
    Named(String),
    Slice(Box<TypeExpr>),
    Buf(Box<TypeExpr>),
    Box(Box<TypeExpr>),
    Generic {
        name: String,
        args: Vec<TypeExpr>,
    },
    Array(Box<TypeExpr>, usize),
    FnPtr {
        params: Vec<TypeExpr>,
        ret: Box<TypeExpr>,
        is_extern_c: bool,
    },
    Refined {
        base: String,
        lo: u64,
        hi: u64,
        inclusive: bool,
    },
}

#[derive(Debug, Clone)]
pub struct Block {
    pub stmts: Vec<Stmt>,
    pub tail: Option<Box<Expr>>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub enum Stmt {
    Let {
        is_mut: bool,
        name: String,
        ty: Option<TypeExpr>,
        init: Expr,
        span: Span,
    },
    Assign {
        target: LValue,
        value: Expr,
        span: Span,
    },
    While {
        label: Option<String>,
        cond: Expr,
        invariants: Vec<Expr>,
        decreases: Option<Expr>,
        body: Block,
        span: Span,
    },
    ForRange {
        label: Option<String>,
        var: String,
        lo: Expr,
        hi: Expr,
        invariants: Vec<Expr>,
        body: Block,
        span: Span,
    },
    If {
        cond: Expr,
        then_blk: Block,
        else_blk: Option<Block>,
        span: Span,
    },
    IfLet {
        pat: MatchPat,
        scrutinee: Expr,
        then_blk: Block,
        else_blk: Option<Block>,
        span: Span,
    },
    WhileLet {
        label: Option<String>,
        pat: MatchPat,
        scrutinee: Expr,
        body: Block,
        span: Span,
    },
    Defer {
        body: Block,
        span: Span,
    },
    Scope {
        body: Block,
        span: Span,
    },
    Spawn {
        body: Block,
        span: Span,
    },
    Provide {
        effects: Vec<String>,
        effect_spans: Vec<Span>,
        body: Block,
        span: Span,
    },
    Check {
        cond: Expr,
        span: Span,
    },
    /// Ghost proof assertion (zero runtime code emitted; checked statically by `flint-proof`).
    Assert {
        pred: Expr,
        witnesses: Vec<Expr>,
        span: Span,
    },
    /// Ghost witness statement for existential goals (zero runtime code emitted; checked statically by `flint-proof`).
    Witness {
        exprs: Vec<Expr>,
        span: Span,
    },
    /// Ghost lemma invocation (zero runtime code emitted; instantiates a verified `theorem`/`lemma`).
    UseLemma {
        name: String,
        args: Vec<Expr>,
        span: Span,
    },
    Return {
        value: Option<Expr>,
        span: Span,
    },
    Break(Option<String>, Span),
    Continue(Option<String>, Span),
    Expr {
        expr: Expr,
        span: Span,
    },
}

#[derive(Debug, Clone)]
pub enum LValue {
    Var(String, Span),
    Field { base: String, field: String, span: Span },
    Index { base: String, index: Box<Expr>, span: Span },
    FieldIndex { base: String, field: String, index: Box<Expr>, span: Span },
    Place(Box<Expr>, Span),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
    Implies,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArgMode {
    Borrow,
    Inout,
    Move,
}

#[derive(Debug, Clone)]
pub struct CallArg {
    pub mode: ArgMode,
    pub expr: Expr,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub enum MatchPat {
    Variant {
        enum_name: String,
        type_args: Vec<TypeExpr>,
        variant: String,
        binds: Vec<MatchPat>,
        span: Span,
    },
    Tuple(Vec<MatchPat>, Span),
    Bind(String, Span),
    Int(u128, Span),
    Bool(bool, Span),
    Wildcard(Span),
}

#[derive(Debug, Clone)]
pub struct MatchArm {
    pub pat: MatchPat,
    pub guard: Option<Expr>,
    pub body: Expr,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub enum ExprKind {
    Int(u128),
    /// IEEE-754 `f64` bits + optional suffix (`Some(true)` = `f32`, `Some(false)` = `f64`, `None` = unsuffixed)
    Float(u64, Option<bool>),
    Byte(u8),
    Bool(bool),
    Str(String),
    Embed { path: String, is_str: bool, data: Option<Vec<u8>> },
    Var(String),
    StructLit { name: String, type_args: Vec<TypeExpr>, fields: Vec<(String, Expr)> },
    EnumLit { enum_name: String, type_args: Vec<TypeExpr>, variant: String, payloads: Vec<Expr> },
    Match { scrutinee: Box<Expr>, arms: Vec<MatchArm> },
    If { cond: Box<Expr>, then_blk: Block, else_blk: Option<Block> },
    IfLet { pat: MatchPat, scrutinee: Box<Expr>, then_blk: Block, else_blk: Option<Block> },
    Block(Block),
    Tuple(Vec<Expr>),
    ArrayLit(Vec<Expr>),
    ArrayRepeat { val: Box<Expr>, len: usize },
    Binary { op: BinOp, lhs: Box<Expr>, rhs: Box<Expr> },
    Not(Box<Expr>),
    Neg(Box<Expr>),
    Deref(Box<Expr>),
    Try(Box<Expr>),
    Cast { expr: Box<Expr>, ty: TypeExpr },
    Field { base: Box<Expr>, field: String },
    Index { base: Box<Expr>, index: Box<Expr> },
    SliceRange { base: Box<Expr>, lo: Box<Expr>, hi: Box<Expr> },
    /// Universal quantification over integer range `forall var in lo..hi: body` (or `lo..=hi`).
    Forall {
        var: String,
        lo: Box<Expr>,
        hi: Box<Expr>,
        inclusive: bool,
        body: Box<Expr>,
    },
    /// Existential quantification over integer range `exists var in lo..hi: body` (or `lo..=hi`).
    Exists {
        var: String,
        lo: Box<Expr>,
        hi: Box<Expr>,
        inclusive: bool,
        body: Box<Expr>,
    },
    Call { callee: String, type_args: Vec<TypeExpr>, args: Vec<CallArg> },
    MethodCall { receiver: Box<Expr>, method: String, type_args: Vec<TypeExpr>, args: Vec<CallArg> },
}
