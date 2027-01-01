//! Type checker, MVS ownership/aliasing/disjointness/linearity checker,
//! effect checker, exhaustiveness checker, and Tier-1 static range & bounds prover.

mod bounds;
mod expr;
pub mod fmt_check;
pub mod monomorph;
mod stmt;
mod view_summary;

use bounds::*;
use flint_core::{
    did_you_mean, format_did_you_mean, Applicability, Diag, SimdWidth, Span, TargetConfig,
};
use flint_syntax::*;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

pub(crate) const BUILTIN_EFFECTS: &[&str] = &[
    "Alloc", "Fs", "Clock", "Env", "Net", "Thread", "Tasks", "Unsafe", "Ffi", "Cuda",
];

const BUILTIN_TYPE_NAMES: &[&str] = &[
    "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128", "isize",
    "usize", "f32", "f64", "str", "FnPtr", "Slice", "Buf", "Box", "Option", "Result",
    "AtomicU32", "AtomicU64", "AtomicBool", "u8x16", "u8x16Mask", "u8x32", "u8x64", "u8xN",
    "i16x8", "f32x4", "f32x8", "f32x16", "f32xN", "f64x2", "f64x4", "f64x8", "f64xN",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Ty {
    Bool,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    I128,
    U128,
    /// Untyped integer literal exceeding `u64::MAX` (`u64::MAX < val <= u128::MAX`).
    /// Compatible with `u128`, and with `i128` when `val <= i128::MAX as u128` (defaults to `u128`).
    IntLit128(u128),
    Isize,
    Usize,
    F32,
    F64,
    /// Unsuffixed float literal (`3.14`) compatible with both `f32` and `f64` (defaults to `f64`).
    FloatLit,
    Str,
    Void,
    /// Poison sentinel emitted after an error to prevent cascading bogus diagnostics.
    Error,
    SliceU8,
    Slice(Box<Ty>),
    Buf(Box<Ty>),
    Box(Box<Ty>),
    Tuple(Vec<Ty>),
    AtomicU32,
    AtomicU64,
    AtomicBool,
    U8x16,
    U8x16Mask,
    U8x32,
    U8x64,
    I16x8,
    F32x4,
    F32x8,
    F32x16,
    F64x2,
    F64x4,
    F64x8,
    Array(Box<Ty>, usize),
    RefinedUsize { lo: u64, hi: u64 },
    RawArray,
    /// Raw or typed C-ABI function pointer (`FnPtr` or `extern "C" fn(...) -> ...`).
    FnPtr(Option<(Vec<Ty>, Box<Ty>)>),
    Struct(String),
    Enum(String),
}

impl Ty {
    pub fn is_int(&self) -> bool {
        matches!(
            self,
            Ty::I8
                | Ty::U8
                | Ty::I16
                | Ty::U16
                | Ty::I32
                | Ty::U32
                | Ty::I64
                | Ty::U64
                | Ty::I128
                | Ty::U128
                | Ty::IntLit128(_)
                | Ty::Isize
                | Ty::Usize
                | Ty::RefinedUsize { .. }
        )
    }

    pub fn is_signed_int(&self) -> bool {
        matches!(self, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64 | Ty::I128 | Ty::Isize)
    }

    pub fn is_int128(&self) -> bool {
        matches!(self, Ty::I128 | Ty::U128 | Ty::IntLit128(_))
    }

    pub fn int_bits(&self) -> Option<u32> {
        match self {
            Ty::I8 | Ty::U8 => Some(8),
            Ty::I16 | Ty::U16 => Some(16),
            Ty::I32 | Ty::U32 => Some(32),
            Ty::I64 | Ty::U64 | Ty::Isize | Ty::Usize | Ty::RefinedUsize { .. } => Some(64),
            Ty::I128 | Ty::U128 | Ty::IntLit128(_) => Some(128),
            _ => None,
        }
    }

    pub fn is_float(&self) -> bool {
        matches!(self, Ty::F32 | Ty::F64 | Ty::FloatLit)
    }

    pub fn is_usize_compat(&self) -> bool {
        matches!(
            self,
            Ty::I8
                | Ty::I16
                | Ty::U16
                | Ty::I32
                | Ty::U32
                | Ty::Usize
                | Ty::Isize
                | Ty::U64
                | Ty::I64
                | Ty::RefinedUsize { .. }
        )
    }

    pub fn is_error(&self) -> bool {
        matches!(self, Ty::Error)
    }
}

/// The machine integer type of `lhs <op> rhs` when neither operand is 128-bit or floating point.
///
/// This is the ONE rule for mixed integer operands. The type checker, the Tier-1 bounds prover and
/// the code generator all call it (`flint-proof` and `flint-check-proof` implement the same rule),
/// because a proof about one type is worthless if the compiled code uses another:
/// - an untyped literal takes the type of the other operand;
/// - two untyped literals give `u64`, or `i64` if the value is negative;
/// - a shift has the type of its left operand;
/// - otherwise the wider type wins, and at equal width the signed type wins.
pub fn binary_int_ty(op: BinOp, lhs: &Expr, rhs: &Expr, lt: &Ty, rt: &Ty) -> Ty {
    let l_lit = is_untyped_int_expr(lhs);
    if matches!(op, BinOp::Shl | BinOp::Shr) {
        return if !l_lit {
            lt.clone()
        } else if is_negative_untyped_int(lhs) {
            Ty::I64
        } else {
            Ty::U64
        };
    }
    let r_lit = is_untyped_int_expr(rhs);
    match (l_lit, r_lit) {
        (true, true) => {
            if is_negative_untyped_int(lhs) || is_negative_untyped_int(rhs) {
                Ty::I64
            } else {
                Ty::U64
            }
        }
        (true, false) => rt.clone(),
        (false, true) => lt.clone(),
        (false, false) => {
            let lw = lt.int_bits().unwrap_or(64);
            let rw = rt.int_bits().unwrap_or(64);
            if rw > lw || (rw == lw && rt.is_signed_int() && !lt.is_signed_int()) {
                rt.clone()
            } else {
                lt.clone()
            }
        }
    }
}

/// Smallest and largest value of a (at most 64-bit) integer type.
fn int_ty_range(ty: &Ty) -> (i128, i128) {
    let bits = ty.int_bits().unwrap_or(64).min(64);
    if ty.is_signed_int() {
        (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
    } else {
        (0, (1i128 << bits) - 1)
    }
}

/// The one integer type for a value that comes from one of several expressions: the arms of `if`
/// and `match`, and the operands of `select`, `min` and `max`.
///
/// It is the arm type that contains all the others, or `i64` if none does. An untyped literal
/// takes the type of the other arms if it fits, and counts as `u64` (`i64` if negative) if not.
/// Thus no arm changes value, except a `u64` of 2^63 or more that shares a result with a signed
/// arm. The type checker, the code generator and both proof tools use this rule.
///
/// Return `None` if an arm is not an integer of at most 64 bits.
pub fn common_int_ty(arms: &[(&Expr, &Ty)]) -> Option<Ty> {
    fn wider(a: Ty, b: Ty) -> Ty {
        let ((alo, ahi), (blo, bhi)) = (int_ty_range(&a), int_ty_range(&b));
        if alo <= blo && ahi >= bhi {
            a
        } else if blo <= alo && bhi >= ahi {
            b
        } else {
            Ty::I64
        }
    }
    let mut typed: Option<Ty> = None;
    let mut lits: Option<(i128, i128)> = None;
    for (e, ty) in arms {
        if !ty.is_int() || ty.is_int128() || matches!(ty, Ty::Bool) {
            return None;
        }
        if let Some((lo, hi)) = untyped_int_tail_range(e) {
            lits = Some(lits.map_or((lo, hi), |(l, h)| (l.min(lo), h.max(hi))));
        } else {
            let t = if matches!(ty, Ty::RefinedUsize { .. }) { Ty::Usize } else { (*ty).clone() };
            typed = Some(match typed {
                Some(p) => wider(p, t),
                None => t,
            });
        }
    }
    match (typed, lits) {
        (Some(t), Some((lo, hi))) => {
            let (tlo, thi) = int_ty_range(&t);
            if lo >= tlo && hi <= thi {
                Some(t)
            } else {
                Some(wider(t, if lo < 0 { Ty::I64 } else { Ty::U64 }))
            }
        }
        (Some(t), None) => Some(t),
        (None, Some((lo, _))) => Some(if lo < 0 { Ty::I64 } else { Ty::U64 }),
        (None, None) => None,
    }
}

/// The type checker's view of [`common_int_ty`]: arms with a known `usize` range keep its union.
pub(crate) fn common_arm_ty(arms: &[(&Expr, &Ty)]) -> Option<Ty> {
    let mut union: Option<(u64, u64)> = None;
    for (_, ty) in arms {
        let Ty::RefinedUsize { lo, hi } = ty else {
            return common_int_ty(arms);
        };
        union = Some(union.map_or((*lo, *hi), |(l, h)| (l.min(*lo), h.max(*hi))));
    }
    union.map(|(lo, hi)| Ty::RefinedUsize { lo, hi })
}

/// Largest value of a (at most 64-bit) integer type.
pub(crate) fn int_ty_max(ty: &Ty) -> u64 {
    let bits = ty.int_bits().unwrap_or(64).min(64);
    let bits = if ty.is_signed_int() { bits - 1 } else { bits };
    if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 }
}

impl fmt::Display for Ty {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Ty::Bool => write!(f, "bool"),
            Ty::I8 => write!(f, "i8"),
            Ty::U8 => write!(f, "u8"),
            Ty::I16 => write!(f, "i16"),
            Ty::U16 => write!(f, "u16"),
            Ty::I32 => write!(f, "i32"),
            Ty::U32 => write!(f, "u32"),
            Ty::U64 => write!(f, "u64"),
            Ty::I128 => write!(f, "i128"),
            Ty::U128 => write!(f, "u128"),
            Ty::IntLit128(v) => write!(f, "{{int128:{v}}}"),
            Ty::Usize => write!(f, "usize"),
            Ty::I64 => write!(f, "i64"),
            Ty::Isize => write!(f, "isize"),
            Ty::F32 => write!(f, "f32"),
            Ty::F64 => write!(f, "f64"),
            Ty::FloatLit => write!(f, "{{float}}"),
            Ty::Str => write!(f, "str"),
            Ty::Void => write!(f, "void"),
            Ty::Error => write!(f, "{{error}}"),
            Ty::SliceU8 => write!(f, "Slice<u8>"),
            Ty::Slice(inner) => write!(f, "Slice<{inner}>"),
            Ty::Buf(inner) => write!(f, "Buf<{inner}>"),
            Ty::Box(inner) => write!(f, "Box<{inner}>"),
            Ty::Tuple(elems) => {
                let parts: Vec<String> = elems.iter().map(|t| t.to_string()).collect();
                write!(f, "({})", parts.join(", "))
            }
            Ty::AtomicU32 => write!(f, "AtomicU32"),
            Ty::AtomicU64 => write!(f, "AtomicU64"),
            Ty::AtomicBool => write!(f, "AtomicBool"),
            Ty::U8x16 => write!(f, "u8x16"),
            Ty::U8x16Mask => write!(f, "u8x16Mask"),
            Ty::U8x32 => write!(f, "u8x32"),
            Ty::U8x64 => write!(f, "u8x64"),
            Ty::I16x8 => write!(f, "i16x8"),
            Ty::F32x4 => write!(f, "f32x4"),
            Ty::F32x8 => write!(f, "f32x8"),
            Ty::F32x16 => write!(f, "f32x16"),
            Ty::F64x2 => write!(f, "f64x2"),
            Ty::F64x4 => write!(f, "f64x4"),
            Ty::F64x8 => write!(f, "f64x8"),
            Ty::Array(inner, n) => write!(f, "[{n}]{inner}"),
            Ty::RefinedUsize { lo, hi } => write!(f, "usize in {lo}..={hi}"),
            Ty::RawArray => write!(f, "RawArray"),
            Ty::FnPtr(None) => write!(f, "FnPtr"),
            Ty::FnPtr(Some((ps, ret))) => {
                let ps_s: Vec<String> = ps.iter().map(ToString::to_string).collect();
                if **ret == Ty::Void {
                    write!(f, "extern \"C\" fn({})", ps_s.join(", "))
                } else {
                    write!(f, "extern \"C\" fn({}) -> {ret}", ps_s.join(", "))
                }
            }
            Ty::Struct(n) | Ty::Enum(n) => write!(f, "{n}"),
        }
    }
}

pub(crate) fn format_type_expr(te: &TypeExpr) -> String {
    match te {
        TypeExpr::Named(n) => n.clone(),
        TypeExpr::Slice(inner) => format!("Slice<{}>", format_type_expr(inner)),
        TypeExpr::Buf(inner) => format!("Buf<{}>", format_type_expr(inner)),
        TypeExpr::Box(inner) => format!("Box<{}>", format_type_expr(inner)),
        TypeExpr::Generic { name, args } => {
            let parts: Vec<String> = args.iter().map(format_type_expr).collect();
            format!("{name}<{}>", parts.join(", "))
        }
        TypeExpr::Array(inner, n) => format!("[{n}]{}", format_type_expr(inner)),
        TypeExpr::FnPtr { params, ret, is_extern_c } => {
            let pfx = if *is_extern_c { "extern \"C\" fn" } else { "fn" };
            let ps: Vec<String> = params.iter().map(format_type_expr).collect();
            let rs = format_type_expr(ret);
            if rs == "void" {
                format!("{pfx}({})", ps.join(", "))
            } else {
                format!("{pfx}({}) -> {rs}", ps.join(", "))
            }
        }
        TypeExpr::Refined { base, lo, hi, inclusive } => {
            let op = if *inclusive { "..=" } else { ".." };
            format!("{base} in {lo}{op}{hi}")
        }
    }
}

pub(crate) fn format_param_mode(m: ParamMode) -> &'static str {
    match m {
        ParamMode::Borrow => "borrow",
        ParamMode::Inout => "inout",
        ParamMode::Move => "move",
    }
}

pub(crate) fn format_arg_mode(m: ArgMode) -> &'static str {
    match m {
        ArgMode::Borrow => "borrow",
        ArgMode::Inout => "inout",
        ArgMode::Move => "move",
    }
}

#[derive(Debug, Clone)]
pub struct StructInfo {
    pub is_linear: bool,
    pub has_slice_field: bool,
    pub has_backing_buf: bool,
    pub decl_span: Span,
    pub fields: Vec<(String, Ty, u32)>, // (name, ty, byte_offset)
    pub byte_size: u32,
}

#[derive(Debug, Clone)]
pub struct EnumInfo {
    pub is_linear: bool,
    pub has_slice_field: bool,
    pub has_backing_buf: bool,
    pub decl_span: Span,
    pub variants: Vec<(String, Vec<Ty>, u32)>, // (name, payload_tys, tag)
}

#[derive(Debug, Clone)]
pub struct FnSig {
    pub is_spec: bool,
    pub is_extern: bool,
    pub is_extern_c: bool,
    pub name_span: Span,
    pub sig_span: Span,
    pub param_spans: Vec<Span>,
    pub params: Vec<(ParamMode, String, Ty)>,
    pub ret: Ty,
    pub effects: BTreeSet<String>,
}

impl FnSig {
    pub fn format_sig(&self, name: &str) -> String {
        let params: Vec<String> = self
            .params
            .iter()
            .map(|(m, pn, ty)| match m {
                ParamMode::Borrow => format!("{pn}: {ty}"),
                ParamMode::Inout => format!("inout {pn}: {ty}"),
                ParamMode::Move => format!("move {pn}: {ty}"),
            })
            .collect();
        let ret = if self.ret == Ty::Void {
            String::new()
        } else {
            format!(" -> {}", self.ret)
        };
        let eff = if self.effects.is_empty() {
            String::new()
        } else {
            let es: Vec<&str> = self.effects.iter().map(String::as_str).collect();
            format!(" with {{ {} }}", es.join(", "))
        };
        format!("fn {name}({}){ret}{eff}", params.join(", "))
    }
}

#[derive(Debug, Clone)]
pub struct BoundsSite {
    pub fn_name: String,
    pub span: Span,
    pub target: String,
    pub width: u64,
    pub is_runtime: bool,
    pub reason: &'static str,
}

#[derive(Debug, Clone)]
pub struct CheckedProgram {
    pub fns: BTreeMap<String, FnSig>,
    pub structs: BTreeMap<String, StructInfo>,
    pub enums: BTreeMap<String, EnumInfo>,
    pub consts: BTreeMap<String, (Ty, Expr)>,
    /// Fully monomorphized & desugared concrete AST consumed by `flint-ir`.
    pub mono_program: Program,
    /// Maps each monomorphized generic enum (e.g. `Option__u64`, `Result__Buf_u8__u32`)
    /// to `(template_name, resolved_type_args)`.
    pub enum_origins: BTreeMap<String, (String, Vec<Ty>)>,
    /// Maps each monomorphized generic function's mangled name back to
    /// `(template_name, concrete_type_arg_exprs)` produced by `monomorphize`.
    pub fn_origins: BTreeMap<String, (String, Vec<TypeExpr>)>,
    /// Accesses statically eliminated via loop induction, bitmask/modulo bounds, or refined types (0 extra branch).
    pub proven_bounds_checks: usize,
    /// Accesses memory-safe via an explicit runtime `if idx < len` / `if idx >= len { return }` guard.
    pub runtime_guarded_bounds: usize,
    pub proven_disjoint_spawns: usize,
    pub unsafe_blocks: usize,
    /// Per-function `(static_bounds, runtime_guarded_bounds)` counts for `flint profile` diagnostics.
    pub fn_bounds: BTreeMap<String, (usize, usize)>,
    /// Source-level bounds audit entries for `flint explain --bounds` and `flint explain --perf`.
    pub bounds_sites: Vec<BoundsSite>,
    /// Defined function/method names referenced in value position (`ExprKind::Var`).
    pub addr_taken_fns: BTreeSet<String>,
}

#[derive(Debug, Clone)]
struct VarInfo {
    ty: Ty,
    is_mut: bool,
    owned: bool,
    moved: bool,
    move_span: Option<Span>,
    is_linear: bool,
    decl_span: Span,
    interval: (u64, u64),
    interval_span: Option<Span>,
    slice_margin: BTreeMap<String, u64>,
    /// Where each slice margin (`i < xs.len`, `i + K <= xs.len`, `for i in 0..xs.len`) was established.
    guard_span: BTreeMap<String, Span>,
    /// Buffer/slice paths whose current margin came from an explicit runtime `if` guard (vs loop/bitmask/refined proof).
    dynamic_guard_margin: BTreeSet<String>,
    le_slice: Option<String>,
    lt_var: Option<String>,
    /// If `let n = path.len`, tracks `Some(path)` so `i < n` / `for i in 0..n` refines `path`.
    len_of: Option<String>,
    /// If `let mask = path.len - 1` (with `path` proven non-empty), tracks `Some(path)` so `h & mask` proves `< path.len`.
    minus_one_of: Option<String>,
    /// If this slice or view struct borrows from a local owned `Buf`/struct/array variable, records its root variable name.
    borrow_local_owner: Option<String>,
    /// All root variables (local owned OR `inout`/borrowed parameters) whose backing memory this view may alias.
    alias_owners: BTreeSet<String>,
    /// Set if the borrowed local owner was mutated (`push`/`resize`/`clear`/`pop`) or `free`d.
    invalidated_by: Option<String>,
}

impl VarInfo {
    /// Forget all facts about slice lengths.
    fn forget_len_facts(&mut self) {
        self.slice_margin.clear();
        self.guard_span.clear();
        self.dynamic_guard_margin.clear();
        self.le_slice = None;
        self.lt_var = None;
        self.len_of = None;
        self.minus_one_of = None;
    }

    fn from_ty(ty: Ty, is_mut: bool, owned: bool, is_linear: bool, decl_span: Span) -> Self {
        let interval = match &ty {
            Ty::U8 => (0, 255),
            Ty::U16 => (0, 65535),
            Ty::U32 => (0, u32::MAX as u64),
            Ty::RefinedUsize { lo, hi } => (*lo, *hi),
            _ => (0, u64::MAX),
        };
        Self {
            ty,
            is_mut,
            owned,
            moved: false,
            move_span: None,
            is_linear,
            decl_span,
            interval,
            interval_span: None,
            slice_margin: BTreeMap::new(),
            guard_span: BTreeMap::new(),
            dynamic_guard_margin: BTreeSet::new(),
            le_slice: None,
            lt_var: None,
            len_of: None,
            minus_one_of: None,
            borrow_local_owner: None,
            alias_owners: BTreeSet::new(),
            invalidated_by: None,
        }
    }
}

#[derive(Debug, Clone, Default)]
struct CurrentFnInfo {
    name: String,
    sig_span: Span,
    sig_end_pos: usize,
    with_effects_end: Option<usize>,
    has_effects: bool,
    is_test: bool,
    /// True when this function/method has a non-empty `proof { ... }` block with no `sorry`
    /// and empty effect set, so the Tier-2 proof engine (`omega`) + standalone checker
    /// independently discharge every slice/Buf/array/SIMD-load index bounds obligation.
    proof_discharges_bounds: bool,
}

fn proof_steps_contain_sorry(steps: &[ProofStep]) -> bool {
    steps.iter().any(|st| match st {
        ProofStep::Sorry(_) => true,
        ProofStep::ByCases { then_steps, else_steps, .. } => {
            proof_steps_contain_sorry(then_steps)
                || else_steps
                    .as_deref()
                    .is_some_and(proof_steps_contain_sorry)
        }
        _ => false,
    })
}

pub fn check(prog: &Program) -> Result<CheckedProgram, Vec<Diag>> {
    check_for_target(prog, TargetConfig::default_host())
}

fn program_has_cfg_attrs(prog: &Program) -> bool {
    let has_cfg = |attrs: &[Attr]| attrs.iter().any(|a| a.name == "cfg");
    prog.items.iter().any(|item| match item {
        Item::Use { attrs, .. } => has_cfg(attrs),
        Item::Link(l) => has_cfg(&l.attrs),
        Item::Fn(f) => has_cfg(&f.attrs),
        Item::ExternFn(ef) => has_cfg(&ef.attrs),
        Item::Struct(s) => has_cfg(&s.attrs),
        Item::Enum(e) => has_cfg(&e.attrs),
        Item::Const(c) => has_cfg(&c.attrs),
        Item::Test(t) => has_cfg(&t.attrs),
        Item::Impl(imp) => has_cfg(&imp.attrs) || imp.methods.iter().any(|m| has_cfg(&m.attrs)),
        Item::Theorem(_) => false,
    })
}

/// Reject duplicate active definitions before monomorphization or proving:
/// - functions (`fn`, `extern fn`, `spec fn`, `theorem`/`lemma`), generic or non-generic, across `use`
/// - structs and enums (shared type namespace), generic or non-generic, across `use`
/// - fields within a struct and variants within an enum
/// - constants across `use`
/// - methods per type across all `impl` blocks (generic or non-generic, across `use`)
///
/// Called after `@cfg(...)` filtering for the active target, so mutually exclusive `@cfg`
/// definitions (e.g. `@cfg(macos)` vs `@cfg(linux)` in `std/`) do not collide.
pub fn check_duplicate_definitions(prog: &Program) -> Result<(), Vec<Diag>> {
    let mut diags: Vec<Diag> = Vec::new();
    let mut seen_fns: BTreeMap<&str, Span> = BTreeMap::new();
    let mut seen_types: BTreeMap<&str, Span> = BTreeMap::new();
    let mut seen_consts: BTreeMap<&str, Span> = BTreeMap::new();
    let mut seen_methods: BTreeMap<(&str, &str), Span> = BTreeMap::new();

    for item in &prog.items {
        match item {
            Item::Fn(f) => {
                if flint_core::is_reserved_builtin_fn_name(&f.name) {
                    diags.push(
                        Diag::error(
                            "F201",
                            f.name_span,
                            format!(
                                "cannot define function `{}`: name is reserved for a compiler builtin or internal symbol",
                                f.name
                            ),
                        )
                        .with_primary_label(format!("reserved builtin/internal name `{}`", f.name)),
                    );
                } else if let Some(&prev) = seen_fns.get(f.name.as_str()) {
                    diags.push(
                        Diag::error("F201", f.name_span, format!("duplicate function `{}`", f.name))
                            .with_primary_label(format!("`{}` redefined here", f.name))
                            .with_secondary_label(prev, format!("previous definition of `{}` here", f.name)),
                    );
                } else {
                    seen_fns.insert(f.name.as_str(), f.name_span);
                }
            }
            Item::ExternFn(ef) => {
                if flint_core::is_reserved_builtin_fn_name(&ef.name) {
                    diags.push(
                        Diag::error(
                            "F201",
                            ef.name_span,
                            format!(
                                "cannot define extern function `{}`: name is reserved for a compiler builtin or internal symbol",
                                ef.name
                            ),
                        )
                        .with_primary_label(format!("reserved builtin/internal name `{}`", ef.name)),
                    );
                } else if let Some(&prev) = seen_fns.get(ef.name.as_str()) {
                    diags.push(
                        Diag::error("F201", ef.name_span, format!("duplicate function `{}`", ef.name))
                            .with_primary_label(format!("`{}` redefined here", ef.name))
                            .with_secondary_label(prev, format!("previous definition of `{}` here", ef.name)),
                    );
                } else {
                    seen_fns.insert(ef.name.as_str(), ef.name_span);
                }
            }
            Item::Theorem(t) => {
                if flint_core::is_reserved_builtin_fn_name(&t.name) {
                    diags.push(
                        Diag::error(
                            "F201",
                            t.name_span,
                            format!(
                                "cannot define theorem/lemma `{}`: name is reserved for a compiler builtin or internal symbol",
                                t.name
                            ),
                        )
                        .with_primary_label(format!("reserved builtin/internal name `{}`", t.name)),
                    );
                } else if let Some(&prev) = seen_fns.get(t.name.as_str()) {
                    diags.push(
                        Diag::error(
                            "F201",
                            t.name_span,
                            format!("duplicate theorem/function `{}`", t.name),
                        )
                        .with_primary_label(format!("`{}` redefined here", t.name))
                        .with_secondary_label(prev, format!("previous definition of `{}` here", t.name)),
                    );
                } else {
                    seen_fns.insert(t.name.as_str(), t.name_span);
                }
            }
            Item::Struct(s) => {
                if let Some(&prev) = seen_types.get(s.name.as_str()) {
                    diags.push(
                        Diag::error("F201", s.name_span, format!("duplicate struct/type `{}`", s.name))
                            .with_primary_label(format!("`{}` redefined here", s.name))
                            .with_secondary_label(prev, format!("previous definition of `{}` here", s.name)),
                    );
                } else {
                    seen_types.insert(s.name.as_str(), s.name_span);
                }
                let mut seen_fields: BTreeMap<&str, Span> = BTreeMap::new();
                for (fname, _, fspan) in &s.fields {
                    if let Some(&prev) = seen_fields.get(fname.as_str()) {
                        diags.push(
                            Diag::error(
                                "F201",
                                *fspan,
                                format!("duplicate field `{fname}` in struct `{}`", s.name),
                            )
                            .with_primary_label(format!("duplicate field `{fname}`"))
                            .with_secondary_label(prev, format!("previous field `{fname}` here")),
                        );
                    } else {
                        seen_fields.insert(fname.as_str(), *fspan);
                    }
                }
            }
            Item::Enum(e) => {
                if let Some(&prev) = seen_types.get(e.name.as_str()) {
                    diags.push(
                        Diag::error("F201", e.name_span, format!("duplicate enum/type `{}`", e.name))
                            .with_primary_label(format!("`{}` redefined here", e.name))
                            .with_secondary_label(prev, format!("previous definition of `{}` here", e.name)),
                    );
                } else {
                    seen_types.insert(e.name.as_str(), e.name_span);
                }
                let mut seen_variants: BTreeMap<&str, Span> = BTreeMap::new();
                for v in &e.variants {
                    if let Some(&prev) = seen_variants.get(v.name.as_str()) {
                        diags.push(
                            Diag::error(
                                "F201",
                                v.span,
                                format!("duplicate variant `{}` in enum `{}`", v.name, e.name),
                            )
                            .with_primary_label(format!("duplicate variant `{}`", v.name))
                            .with_secondary_label(prev, format!("previous variant `{}` here", v.name)),
                        );
                    } else {
                        seen_variants.insert(v.name.as_str(), v.span);
                    }
                }
            }
            Item::Const(c) => {
                if let Some(&prev) = seen_consts.get(c.name.as_str()) {
                    diags.push(
                        Diag::error("F201", c.span, format!("duplicate constant `{}`", c.name))
                            .with_primary_label(format!("`{}` redefined here", c.name))
                            .with_secondary_label(prev, format!("previous definition of `{}` here", c.name)),
                    );
                } else {
                    seen_consts.insert(c.name.as_str(), c.span);
                }
            }
            Item::Impl(imp) => {
                for m in &imp.methods {
                    let key = (imp.type_name.as_str(), m.name.as_str());
                    if let Some(&prev) = seen_methods.get(&key) {
                        diags.push(
                            Diag::error(
                                "F201",
                                m.name_span,
                                format!("duplicate method `{}::{}`", imp.type_name, m.name),
                            )
                            .with_primary_label(format!("`{}::{}` redefined here", imp.type_name, m.name))
                            .with_secondary_label(prev, format!("previous definition of `{}::{}` here", imp.type_name, m.name)),
                        );
                    } else {
                        seen_methods.insert(key, m.name_span);
                    }
                }
            }
            _ => {}
        }
    }

    if diags.is_empty() {
        Ok(())
    } else {
        Err(diags)
    }
}

pub fn check_for_target(prog: &Program, target: TargetConfig) -> Result<CheckedProgram, Vec<Diag>> {
    let filtered_owned;
    let src_prog: &Program = if program_has_cfg_attrs(prog) {
        let active_cfgs = target.active_cfgs(&[]);
        filtered_owned = filter_cfg_program(prog.clone(), &active_cfgs);
        &filtered_owned
    } else {
        prog
    };
    check_duplicate_definitions(src_prog)?;
    let mono = monomorph::monomorphize(src_prog)?;
    let prog = &mono.program;
    let mut structs = BTreeMap::new();
    let mut enums = BTreeMap::new();
    let mut fns = BTreeMap::new();
    let mut consts = BTreeMap::new();
    let mut diags = Vec::new();

    // Collect known effects: built-ins + any custom effects declared on `extern fn`s (e.g. `Telemetry`).
    let mut known_effects: BTreeSet<String> =
        BUILTIN_EFFECTS.iter().map(|s| (*s).to_string()).collect();
    for item in &prog.items {
        if let Item::ExternFn(ef) = item {
            for e in &ef.effects {
                known_effects.insert(e.clone());
            }
        }
    }

    // Pass 1: register struct & enum names (hard error backstop on any symbol collision)
    for item in &prog.items {
        match item {
            Item::Struct(s) => {
                if structs.contains_key(&s.name) || enums.contains_key(&s.name) {
                    diags.push(Diag::error(
                        "F201",
                        s.name_span,
                        format!("duplicate lowered type symbol `{}`", s.name),
                    ));
                    continue;
                }
                structs.insert(
                    s.name.clone(),
                    StructInfo {
                        is_linear: s.is_linear,
                        has_slice_field: false,
                        has_backing_buf: false,
                        decl_span: s.name_span,
                        fields: Vec::new(),
                        byte_size: 0,
                    },
                );
            }
            Item::Enum(e) => {
                if structs.contains_key(&e.name) || enums.contains_key(&e.name) {
                    diags.push(Diag::error(
                        "F201",
                        e.name_span,
                        format!("duplicate lowered type symbol `{}`", e.name),
                    ));
                    continue;
                }
                enums.insert(
                    e.name.clone(),
                    EnumInfo {
                        is_linear: false,
                        has_slice_field: false,
                        has_backing_buf: false,
                        decl_span: e.name_span,
                        variants: Vec::new(),
                    },
                );
            }
            _ => {}
        }
    }

    // Pass 2: resolve struct fields & enum variants
    for item in &prog.items {
        match item {
            Item::Struct(s) => {
                let mut resolved = Vec::new();
                let mut offset = 0u32;
                for (fname, fte, fspan) in &s.fields {
                    match resolve_ty(fte, &structs, &enums, target) {
                        Some(ty) => {
                            let sz = ty_byte_size(&ty);
                            resolved.push((fname.clone(), ty, offset));
                            offset += sz;
                        }
                        None => diags.push(unknown_type_diag(
                            fte,
                            *fspan,
                            &format!("unknown field type `{}` on struct `{}`", format_type_expr(fte), s.name),
                            &structs,
                            &enums,
                        )),
                    }
                }
                let info = structs.get_mut(&s.name).unwrap();
                info.fields = resolved;
                info.byte_size = offset.max(8);
            }
            Item::Enum(e) => {
                let mut variants = Vec::new();
                for (tag, v) in e.variants.iter().enumerate() {
                    let mut ptys = Vec::new();
                    for te in &v.payloads {
                        match resolve_ty(te, &structs, &enums, target) {
                            Some(t) => ptys.push(t),
                            None => diags.push(unknown_type_diag(
                                te,
                                v.span,
                                format!(
                                    "unknown payload type `{}` on `{}::{}`",
                                    format_type_expr(te),
                                    e.name,
                                    v.name
                                )
                                .as_str(),
                                &structs,
                                &enums,
                            )),
                        }
                    }
                    variants.push((v.name.clone(), ptys, tag as u32));
                }
                enums.get_mut(&e.name).unwrap().variants = variants;
            }
            _ => {}
        }
    }

    // Pass 2b: fixpoint for enum automatic linearity (`enum.is_linear`) and `has_slice_field`
    // across both structs and enums, then validate struct/Buf safety rules.
    // Avoids cloning `StructInfo`/`EnumInfo` maps on each fixpoint step by tracking flags in-place.
    loop {
        let mut changed = false;
        let enum_updates: Vec<(String, bool, bool, bool)> = enums
            .iter()
            .filter_map(|(ename, einfo)| {
                let lin = einfo.is_linear
                    || einfo
                        .variants
                        .iter()
                        .any(|(_, ptys, _)| ptys.iter().any(|t| ty_is_linear_in(t, &structs, &enums)));
                let has_sl = einfo.has_slice_field
                    || einfo
                        .variants
                        .iter()
                        .any(|(_, ptys, _)| ptys.iter().any(|t| ty_contains_slice(t, &structs, &enums)));
                let has_bk = einfo.has_backing_buf
                    || einfo
                        .variants
                        .iter()
                        .any(|(_, ptys, _)| ptys.iter().any(|t| ty_owns_backing_in(t, &structs, &enums)));
                if lin != einfo.is_linear || has_sl != einfo.has_slice_field || has_bk != einfo.has_backing_buf {
                    Some((ename.clone(), lin, has_sl, has_bk))
                } else {
                    None
                }
            })
            .collect();
        for (ename, lin, has_sl, has_bk) in enum_updates {
            let einfo = enums.get_mut(&ename).unwrap();
            einfo.is_linear = lin;
            einfo.has_slice_field = has_sl;
            einfo.has_backing_buf = has_bk;
            changed = true;
        }
        let struct_updates: Vec<(String, bool, bool)> = structs
            .iter()
            .filter_map(|(sname, sinfo)| {
                let has_sl = sinfo.has_slice_field
                    || sinfo
                        .fields
                        .iter()
                        .any(|(_, fty, _)| ty_contains_slice(fty, &structs, &enums));
                let has_bk = sinfo.has_backing_buf
                    || sinfo
                        .fields
                        .iter()
                        .any(|(_, fty, _)| ty_owns_backing_in(fty, &structs, &enums));
                if has_sl != sinfo.has_slice_field || has_bk != sinfo.has_backing_buf {
                    Some((sname.clone(), has_sl, has_bk))
                } else {
                    None
                }
            })
            .collect();
        for (sname, has_sl, has_bk) in struct_updates {
            let sinfo = structs.get_mut(&sname).unwrap();
            sinfo.has_slice_field = has_sl;
            sinfo.has_backing_buf = has_bk;
            changed = true;
        }
        if !changed {
            break;
        }
    }
    for item in &prog.items {
        let Item::Struct(s) = item else { continue };
        let Some(sinfo) = structs.get(&s.name) else { continue };
        for ((fname, fty, _), (_, _, fspan)) in sinfo.fields.iter().zip(s.fields.iter()) {
            if !sinfo.is_linear && ty_is_linear_in(fty, &structs, &enums) {
                diags.push(
                    Diag::error(
                        "F222",
                        *fspan,
                        format!(
                            "non-linear struct `{}` cannot contain linear field `{fname}: {fty}`",
                            s.name
                        ),
                    )
                    .with_help(format!("declare `linear struct {}` instead", s.name)),
                );
            }
            if sinfo.is_linear && ty_contains_slice(fty, &structs, &enums) {
                diags.push(Diag::error(
                    "F222",
                    *fspan,
                    format!(
                        "linear struct `{}` cannot contain borrowed slice/view field `{fname}: {fty}`",
                        s.name
                    ),
                ));
            }
            if let Ty::Buf(elem) = fty {
                if !ty_is_valid_buf_elem(elem, &structs, &enums) {
                    diags.push(Diag::error(
                        "F222",
                        *fspan,
                        format!(
                            "buffer field `{}.{fname}` element type `{elem}` cannot be a borrowed slice/view",
                            s.name
                        ),
                    ));
                }
            }
        }
    }

    let mut enum_origins: BTreeMap<String, (String, Vec<Ty>)> = BTreeMap::new();
    for (mangled, (orig, targs)) in &mono.enum_origins {
        let resolved_args: Vec<Ty> = targs
            .iter()
            .filter_map(|te| resolve_ty(te, &structs, &enums, target))
            .collect();
        if resolved_args.len() == targs.len() {
            enum_origins.insert(mangled.clone(), (orig.clone(), resolved_args));
        }
    }

    // Pass 3: resolve function, impl method, extern function, and const signatures
    for item in &prog.items {
        match item {
            Item::Fn(f) => {
                let mut params = Vec::new();
                let mut param_spans = Vec::new();
                for p in &f.params {
                    param_spans.push(p.span);
                    match resolve_ty(&p.ty, &structs, &enums, target) {
                        Some(ty) => params.push((p.mode, p.name.clone(), ty)),
                        None => {
                            diags.push(unknown_type_diag(
                                &p.ty,
                                p.span,
                                &format!("unknown type `{}` for parameter `{}`", format_type_expr(&p.ty), p.name),
                                &structs,
                                &enums,
                            ));
                            params.push((p.mode, p.name.clone(), Ty::Error));
                        }
                    }
                }
                let ret = match resolve_ty(&f.ret_ty, &structs, &enums, target) {
                    Some(t) => t,
                    None => {
                        diags.push(unknown_type_diag(
                            &f.ret_ty,
                            f.name_span,
                            &format!("unknown return type `{}`", format_type_expr(&f.ret_ty)),
                            &structs,
                            &enums,
                        ));
                        Ty::Error
                    }
                };
                // Validate declared effect names against known effects!
                for (i, eff) in f.effects.iter().enumerate() {
                    if !known_effects.contains(eff) {
                        let esp = f.effect_spans.get(i).copied().unwrap_or(f.name_span);
                        diags.push(unknown_effect_diag(eff, esp, &known_effects));
                    }
                }
                let effects: BTreeSet<String> = f.effects.iter().cloned().collect();
                if fns.contains_key(&f.name) {
                    diags.push(Diag::error(
                        "F201",
                        f.name_span,
                        format!("duplicate lowered function symbol `{}`", f.name),
                    ));
                } else {
                    fns.insert(
                        f.name.clone(),
                        FnSig {
                            is_spec: f.is_spec,
                            is_extern: false,
                            is_extern_c: f.is_extern_c,
                            name_span: f.name_span,
                            sig_span: f.sig_span,
                            param_spans,
                            params,
                            ret,
                            effects,
                        },
                    );
                }
            }
            Item::Impl(imp) => {
                if !structs.contains_key(&imp.type_name) && !enums.contains_key(&imp.type_name) {
                    diags.push(Diag::error(
                        "F202",
                        imp.span,
                        format!("unknown type `{}` in `impl` block", imp.type_name),
                    ));
                    continue;
                }
                for m in &imp.methods {
                    let mangled = flint_core::mangle_method_name(&imp.type_name, &m.name);
                    let mut params = Vec::new();
                    let mut param_spans = Vec::new();
                    for p in &m.params {
                        match resolve_ty(&p.ty, &structs, &enums, target) {
                            Some(ty) => {
                                params.push((p.mode, p.name.clone(), ty));
                                param_spans.push(p.span);
                            }
                            None => diags.push(Diag::error(
                                "F201",
                                p.span,
                                format!("unknown type `{}` for parameter `{}`", format_type_expr(&p.ty), p.name),
                            )),
                        }
                    }
                    let ret = match resolve_ty(&m.ret_ty, &structs, &enums, target) {
                        Some(t) => t,
                        None => {
                            diags.push(Diag::error(
                                "F201",
                                m.name_span,
                                format!("unknown return type `{:?}`", m.ret_ty),
                            ));
                            Ty::Void
                        }
                    };
                    if m.name == "drop" {
                        let valid_drop = params.len() == 1
                            && params[0].0 == ParamMode::Move
                            && params[0].1 == "self"
                            && ret == Ty::Void;
                        if !valid_drop {
                            diags.push(Diag::error(
                                "F201",
                                m.name_span,
                                format!(
                                    "`fn drop` on `{}` must have signature `fn drop(move self)` returning void",
                                    imp.type_name
                                ),
                            ));
                        }
                    }
                    let effects: BTreeSet<String> = m.effects.iter().cloned().collect();
                    match fns.entry(mangled) {
                        std::collections::btree_map::Entry::Occupied(occ) => {
                            diags.push(Diag::error(
                                "F201",
                                m.name_span,
                                format!("duplicate lowered method symbol `{}`", occ.key()),
                            ));
                        }
                        std::collections::btree_map::Entry::Vacant(vac) => {
                            vac.insert(FnSig {
                                is_spec: m.is_spec,
                                is_extern: false,
                                is_extern_c: m.is_extern_c,
                                name_span: m.name_span,
                                sig_span: m.sig_span,
                                param_spans,
                                params,
                                ret,
                                effects,
                            });
                        }
                    }
                }
            }
            Item::Const(c) => {
                match resolve_ty(&c.ty, &structs, &enums, target) {
                    Some(ty) => {
                        if consts.contains_key(&c.name) {
                            diags.push(Diag::error(
                                "F201",
                                c.span,
                                format!("duplicate lowered constant symbol `{}`", c.name),
                            ));
                        } else {
                            consts.insert(c.name.clone(), (ty, c.value.clone()));
                        }
                    }
                    None => diags.push(Diag::error(
                        "F201",
                        c.span,
                        format!("unknown type `{:?}` for const `{}`", c.ty, c.name),
                    )),
                }
            }
            Item::ExternFn(ef) => {
                let mut params = Vec::new();
                let mut param_spans = Vec::new();
                for p in &ef.params {
                    param_spans.push(p.span);
                    match resolve_ty(&p.ty, &structs, &enums, target) {
                        Some(ty) => params.push((p.mode, p.name.clone(), ty)),
                        None => {
                            diags.push(unknown_type_diag(
                                &p.ty,
                                p.span,
                                &format!("unknown type `{}` for extern param `{}`", format_type_expr(&p.ty), p.name),
                                &structs,
                                &enums,
                            ));
                            params.push((p.mode, p.name.clone(), Ty::Error));
                        }
                    }
                }
                let ret = resolve_ty(&ef.ret_ty, &structs, &enums, target).unwrap_or(Ty::Error);
                let effects: BTreeSet<String> = ef.effects.iter().cloned().collect();
                if fns.contains_key(&ef.name) {
                    diags.push(Diag::error(
                        "F201",
                        ef.name_span,
                        format!("duplicate lowered function symbol `{}`", ef.name),
                    ));
                } else {
                    fns.insert(
                        ef.name.clone(),
                        FnSig {
                            is_spec: false,
                            is_extern: true,
                            is_extern_c: true,
                            name_span: ef.name_span,
                            sig_span: ef.sig_span,
                            param_spans,
                            params,
                            ret,
                            effects,
                        },
                    );
                }
            }
            _ => {}
        }
    }

    if !diags.is_empty() {
        return Err(diags);
    }

    let mut inline_diags: Vec<Diag> = Vec::new();
    let mut inline_fns: BTreeMap<String, Span> = BTreeMap::new();
    for item in &prog.items {
        match item {
            Item::Fn(f) => {
                let has_inline = f.attrs.iter().any(|a| a.name == "inline");
                let has_noinline = f.attrs.iter().any(|a| a.name == "noinline");
                if has_inline && has_noinline {
                    inline_diags.push(Diag::error(
                        "F201",
                        f.name_span,
                        format!("function `{}` cannot have both `@inline` and `@noinline`", f.name),
                    ));
                }
                if has_inline {
                    inline_fns.insert(f.name.clone(), f.name_span);
                }
            }
            Item::Impl(imp) => {
                for m in &imp.methods {
                    let mangled = flint_core::mangle_method_name(&imp.type_name, &m.name);
                    let has_inline = m.attrs.iter().any(|a| a.name == "inline");
                    let has_noinline = m.attrs.iter().any(|a| a.name == "noinline");
                    if has_inline && has_noinline {
                        inline_diags.push(Diag::error(
                            "F201",
                            m.name_span,
                            format!("method `{mangled}` cannot have both `@inline` and `@noinline`"),
                        ));
                    }
                    if has_inline {
                        inline_fns.insert(mangled, m.name_span);
                    }
                }
            }
            _ => {}
        }
    }
    if !inline_fns.is_empty() {
        let mut fn_direct_calls: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for item in &prog.items {
            match item {
                Item::Fn(f) => {
                    let mut calls = BTreeSet::new();
                    collect_block_callees(&f.body, &mut calls);
                    fn_direct_calls.insert(f.name.clone(), calls);
                }
                Item::Impl(imp) => {
                    for m in &imp.methods {
                        let mangled = flint_core::mangle_method_name(&imp.type_name, &m.name);
                        let mut calls = BTreeSet::new();
                        collect_block_callees(&m.body, &mut calls);
                        fn_direct_calls.insert(mangled, calls);
                    }
                }
                _ => {}
            }
        }
        // Reject direct or mutual recursion on `@inline` functions so `@inline` is 100% deterministic.
        for (fname, &fspan) in &inline_fns {
            let mut visited = BTreeSet::new();
            let mut stack: Vec<String> = fn_direct_calls
                .get(fname)
                .map(|s| s.iter().cloned().collect())
                .unwrap_or_default();
            let mut is_rec = false;
            while let Some(cur) = stack.pop() {
                if &cur == fname {
                    is_rec = true;
                    break;
                }
                if visited.insert(cur.clone()) {
                    if let Some(nexts) = fn_direct_calls.get(&cur) {
                        for n in nexts {
                            if !visited.contains(n) {
                                stack.push(n.clone());
                            }
                        }
                    }
                }
            }
            if is_rec {
                inline_diags.push(Diag::error(
                    "F201",
                    fspan,
                    format!("`@inline` function `{fname}` cannot be recursive"),
                ));
            }
        }
    }

    let fn_may_change_buf_len = compute_fn_may_change_buf_len(prog, &fns, &structs, &enums);
    let method_names_may_change_buf_len: BTreeSet<String> = fn_may_change_buf_len
        .iter()
        .filter_map(|fname| {
            fname
                .rsplit_once(flint_core::METHOD_MANGLE_SEP)
                .map(|(_, m)| m.to_string())
        })
        .collect();
    let fn_ret_borrows = view_summary::compute_fn_ret_borrows(prog, &fns, &structs, &enums);

    struct ChunkCheckOut {
        diags: Vec<Diag>,
        fn_bounds: BTreeMap<String, (usize, usize)>,
        bounds_sites: Vec<BoundsSite>,
        addr_taken_fns: BTreeSet<String>,
        proven_bounds_checks: usize,
        runtime_guarded_bounds: usize,
        proven_disjoint_spawns: usize,
        unsafe_blocks: usize,
    }

    let check_items_slice = |items: &[Item]| -> ChunkCheckOut {
        let mut checker = Checker {
            fns: &fns,
            structs: &structs,
            enums: &enums,
            enum_origins: &enum_origins,
            consts: &consts,
            known_effects: &known_effects,
            fn_may_change_buf_len: &fn_may_change_buf_len,
            method_names_may_change_buf_len: &method_names_may_change_buf_len,
            fn_ret_borrows: &fn_ret_borrows,
            target,
            diags: Vec::new(),
            in_proved_fn: false,
            proven_bounds_checks: 0,
            runtime_guarded_bounds: 0,
            proven_disjoint_spawns: 0,
            unsafe_blocks: 0,
            current_fn: String::new(),
            cur_fn: CurrentFnInfo::default(),
            bounds_sites: Vec::new(),
            addr_taken_fns: BTreeSet::new(),
            signed_expr_tys: std::collections::HashMap::new(),
            loop_counters: Vec::new(),
        };
        let mut local_bounds: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        for item in items {
            match item {
                Item::Fn(f) => {
                    let s0 = checker.proven_bounds_checks;
                    let r0 = checker.runtime_guarded_bounds;
                    checker.current_fn = f.name.clone();
                    checker.cur_fn = CurrentFnInfo {
                        name: f.name.clone(),
                        sig_span: f.sig_span,
                        sig_end_pos: f.sig_end_pos,
                        with_effects_end: f.with_effects_end,
                        has_effects: !f.effects.is_empty(),
                        is_test: false,
                        proof_discharges_bounds: (f.is_spec && f.effects.is_empty())
                            || (!f.is_spec
                                && f.effects.iter().all(|e| e == "Alloc")
                                && f.proof.as_ref().is_some_and(|s| {
                                    !s.is_empty() && !proof_steps_contain_sorry(s)
                                })),
                    };
                    checker.check_fn_named(f, &f.name, None);
                    local_bounds.insert(
                        f.name.clone(),
                        (
                            checker.proven_bounds_checks - s0,
                            checker.runtime_guarded_bounds - r0,
                        ),
                    );
                }
                Item::Impl(imp) => {
                    for m in &imp.methods {
                        let mangled = flint_core::mangle_method_name(&imp.type_name, &m.name);
                        let s0 = checker.proven_bounds_checks;
                        let r0 = checker.runtime_guarded_bounds;
                        checker.current_fn = mangled.clone();
                        checker.cur_fn = CurrentFnInfo {
                            name: mangled.clone(),
                            sig_span: m.sig_span,
                            sig_end_pos: m.sig_end_pos,
                            with_effects_end: m.with_effects_end,
                            has_effects: !m.effects.is_empty(),
                            is_test: false,
                            proof_discharges_bounds: (m.is_spec && m.effects.is_empty())
                                || (!m.is_spec
                                    && m.effects.iter().all(|e| e == "Alloc")
                                    && m.proof.as_ref().is_some_and(|s| {
                                        !s.is_empty() && !proof_steps_contain_sorry(s)
                                    })),
                        };
                        let drop_self = if m.name == "drop" {
                            Some("self".to_string())
                        } else {
                            None
                        };
                        checker.check_fn_named(m, &mangled, drop_self);
                        local_bounds.insert(
                            mangled,
                            (
                                checker.proven_bounds_checks - s0,
                                checker.runtime_guarded_bounds - r0,
                            ),
                        );
                    }
                }
                Item::Const(c) => {
                    let mut cenv = Env::new(BTreeMap::new(), BTreeSet::new(), Ty::Void, None);
                    let expected_opt = consts.get(&c.name).map(|(t, _)| t.clone());
                    let got = checker.check_expr_expected(&c.value, expected_opt.as_ref(), &mut cenv);
                    if let Some(expected) = expected_opt {
                        if !types_compat(&got, &expected) {
                            checker.diags.push(Diag::error(
                                "F201",
                                c.span,
                                format!("const `{}` expects `{expected}`, got `{got}`", c.name),
                            ));
                        }
                    }
                }
                Item::Test(t) => {
                    checker.current_fn = format!("test \"{}\"", t.name);
                    checker.cur_fn = CurrentFnInfo {
                        name: checker.current_fn.clone(),
                        sig_span: t.span,
                        sig_end_pos: t.span.start,
                        with_effects_end: None,
                        has_effects: false,
                        is_test: true,
                        proof_discharges_bounds: false,
                    };
                    checker.check_test(t);
                }
                _ => {}
            }
        }
        ChunkCheckOut {
            diags: checker.diags,
            fn_bounds: local_bounds,
            bounds_sites: checker.bounds_sites,
            addr_taken_fns: checker.addr_taken_fns,
            proven_bounds_checks: checker.proven_bounds_checks,
            runtime_guarded_bounds: checker.runtime_guarded_bounds,
            proven_disjoint_spawns: checker.proven_disjoint_spawns,
            unsafe_blocks: checker.unsafe_blocks,
        }
    };

    let threads = if prog.items.len() >= 32 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 8)
    } else {
        1
    };

    let mut all_diags = inline_diags;
    let mut fn_bounds: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut bounds_sites: Vec<BoundsSite> = Vec::new();
    let mut addr_taken_fns: BTreeSet<String> = BTreeSet::new();
    let mut proven_bounds_checks = 0usize;
    let mut runtime_guarded_bounds = 0usize;
    let mut proven_disjoint_spawns = 0usize;
    let mut unsafe_blocks = 0usize;

    if threads <= 1 {
        let out = check_items_slice(&prog.items);
        all_diags.extend(out.diags);
        fn_bounds = out.fn_bounds;
        bounds_sites = out.bounds_sites;
        addr_taken_fns = out.addr_taken_fns;
        proven_bounds_checks = out.proven_bounds_checks;
        runtime_guarded_bounds = out.runtime_guarded_bounds;
        proven_disjoint_spawns = out.proven_disjoint_spawns;
        unsafe_blocks = out.unsafe_blocks;
    } else {
        let chunk_size = prog.items.len().div_ceil(threads);
        let parts: Vec<ChunkCheckOut> = std::thread::scope(|s| {
            let handles: Vec<_> = prog
                .items
                .chunks(chunk_size)
                .map(|chunk| s.spawn(move || check_items_slice(chunk)))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for out in parts {
            all_diags.extend(out.diags);
            fn_bounds.extend(out.fn_bounds);
            bounds_sites.extend(out.bounds_sites);
            addr_taken_fns.extend(out.addr_taken_fns);
            proven_bounds_checks += out.proven_bounds_checks;
            runtime_guarded_bounds += out.runtime_guarded_bounds;
            proven_disjoint_spawns += out.proven_disjoint_spawns;
            unsafe_blocks += out.unsafe_blocks;
        }
    }

    // Deduplicate identical diagnostics (e.g., from a `defer` checked on multiple exit paths).
    let mut seen_diags = BTreeSet::new();
    all_diags.retain(|d| {
        seen_diags.insert((d.code, d.span.start, d.span.end, d.message.clone()))
    });

    if !all_diags.is_empty() {
        return Err(all_diags);
    }

    Ok(CheckedProgram {
        fns,
        structs,
        enums,
        consts,
        mono_program: mono.program,
        enum_origins,
        fn_origins: mono.fn_origins,
        proven_bounds_checks,
        runtime_guarded_bounds,
        proven_disjoint_spawns,
        unsafe_blocks,
        fn_bounds,
        bounds_sites,
        addr_taken_fns,
    })
}

pub(crate) fn unknown_effect_diag(
    eff: &str,
    span: Span,
    known_effects: &BTreeSet<String>,
) -> Diag {
    let mut d = Diag::error("F210", span, format!("unknown effect `{eff}`"))
        .with_primary_label("not a known effect");
    let cands: Vec<&str> = known_effects.iter().map(String::as_str).collect();
    let suggs = did_you_mean(eff, cands.iter().copied());
    if let Some(msg) = format_did_you_mean(&suggs) {
        d = d.with_help(msg);
    }
    if let Some(&best) = suggs.first() {
        let app = if suggs.len() == 1 {
            Applicability::MachineApplicable
        } else {
            Applicability::MaybeIncorrect
        };
        d = d.with_suggestion(format!("replace `{eff}` with `{best}`"), span, best, app);
    }
    d = d.with_note(format!("available effects: {}", BUILTIN_EFFECTS.join(", ")));
    d
}

pub(crate) fn unknown_type_diag(
    te: &TypeExpr,
    span: Span,
    msg: &str,
    structs: &BTreeMap<String, StructInfo>,
    enums: &BTreeMap<String, EnumInfo>,
) -> Diag {
    let mut d = Diag::error("F201", span, msg);
    if let TypeExpr::Named(name) = te {
        let mut cands: Vec<&str> = BUILTIN_TYPE_NAMES.to_vec();
        cands.extend(structs.keys().map(String::as_str));
        cands.extend(enums.keys().map(String::as_str));
        let suggs = did_you_mean(name, cands);
        if let Some(h) = format_did_you_mean(&suggs) {
            d = d.with_help(h);
        }
    }
    d
}

fn collect_block_callees(blk: &Block, out: &mut BTreeSet<String>) {
    for stmt in &blk.stmts {
        match stmt {
            Stmt::Let { init, .. } => collect_expr_callees(init, out),
            Stmt::Assign { value, target, .. } => {
                collect_expr_callees(value, out);
                match target {
                    LValue::Index { index, .. } | LValue::FieldIndex { index, .. } => {
                        collect_expr_callees(index, out);
                    }
                    LValue::Place(expr, _) => {
                        collect_expr_callees(expr, out);
                    }
                    _ => {}
                }
            }
            Stmt::Expr { expr, .. } => collect_expr_callees(expr, out),
            Stmt::Return { value: Some(v), .. } => collect_expr_callees(v, out),
            Stmt::Return { value: None, .. } | Stmt::Break(_, _) | Stmt::Continue(_, _) => {}
            Stmt::Defer { body, .. } => collect_block_callees(body, out),
            Stmt::If { cond, then_blk, else_blk, .. } => {
                collect_expr_callees(cond, out);
                collect_block_callees(then_blk, out);
                if let Some(eb) = else_blk {
                    collect_block_callees(eb, out);
                }
            }
            Stmt::IfLet { scrutinee, then_blk, else_blk, .. } => {
                collect_expr_callees(scrutinee, out);
                collect_block_callees(then_blk, out);
                if let Some(eb) = else_blk {
                    collect_block_callees(eb, out);
                }
            }
            Stmt::WhileLet { scrutinee, body, .. } => {
                collect_expr_callees(scrutinee, out);
                collect_block_callees(body, out);
            }
            Stmt::While { cond, body, .. } => {
                collect_expr_callees(cond, out);
                collect_block_callees(body, out);
            }
            Stmt::ForRange { lo, hi, body, .. } => {
                collect_expr_callees(lo, out);
                collect_expr_callees(hi, out);
                collect_block_callees(body, out);
            }
            Stmt::Scope { body, .. } | Stmt::Spawn { body, .. } | Stmt::Provide { body, .. } => {
                collect_block_callees(body, out);
            }
            Stmt::Check { cond, .. } => collect_expr_callees(cond, out),
            Stmt::Assert { .. } | Stmt::Witness { .. } | Stmt::UseLemma { .. } => {}
        }
    }
    if let Some(t) = &blk.tail {
        collect_expr_callees(t, out);
    }
}

fn collect_expr_callees(expr: &Expr, out: &mut BTreeSet<String>) {
    match &expr.kind {
        ExprKind::Call { callee, args, .. } => {
            out.insert(callee.clone());
            for a in args {
                collect_expr_callees(&a.expr, out);
            }
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            collect_expr_callees(receiver, out);
            for a in args {
                collect_expr_callees(&a.expr, out);
            }
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            collect_expr_callees(lhs, out);
            collect_expr_callees(rhs, out);
        }
        ExprKind::Not(e)
        | ExprKind::Neg(e)
        | ExprKind::Deref(e)
        | ExprKind::Try(e)
        | ExprKind::Cast { expr: e, .. } => {
            collect_expr_callees(e, out);
        }
        ExprKind::Index { base, index } => {
            collect_expr_callees(base, out);
            collect_expr_callees(index, out);
        }
        ExprKind::SliceRange { base, lo, hi } => {
            collect_expr_callees(base, out);
            collect_expr_callees(lo, out);
            collect_expr_callees(hi, out);
        }
        ExprKind::Field { base, .. } => collect_expr_callees(base, out),
        ExprKind::StructLit { fields, .. } => {
            for (_, fe) in fields {
                collect_expr_callees(fe, out);
            }
        }
        ExprKind::EnumLit { payloads, .. } => {
            for p in payloads {
                collect_expr_callees(p, out);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_expr_callees(scrutinee, out);
            for arm in arms {
                if let Some(g) = &arm.guard {
                    collect_expr_callees(g, out);
                }
                collect_expr_callees(&arm.body, out);
            }
        }
        ExprKind::If { cond, then_blk, else_blk } => {
            collect_expr_callees(cond, out);
            collect_block_callees(then_blk, out);
            if let Some(eb) = else_blk {
                collect_block_callees(eb, out);
            }
        }
        ExprKind::IfLet { scrutinee, then_blk, else_blk, .. } => {
            collect_expr_callees(scrutinee, out);
            collect_block_callees(then_blk, out);
            if let Some(eb) = else_blk {
                collect_block_callees(eb, out);
            }
        }
        ExprKind::Tuple(els) | ExprKind::ArrayLit(els) => {
            for el in els {
                collect_expr_callees(el, out);
            }
        }
        ExprKind::ArrayRepeat { val, .. } => collect_expr_callees(val, out),
        ExprKind::Block(b) => collect_block_callees(b, out),
        _ => {}
    }
}

fn resolve_ty(
    te: &TypeExpr,
    structs: &BTreeMap<String, StructInfo>,
    enums: &BTreeMap<String, EnumInfo>,
    target: TargetConfig,
) -> Option<Ty> {
    match te {
        TypeExpr::Named(n) => match n.as_str() {
            "bool" => Some(Ty::Bool),
            "i8" => Some(Ty::I8),
            "u8" => Some(Ty::U8),
            "i16" => Some(Ty::I16),
            "u16" => Some(Ty::U16),
            "i32" => Some(Ty::I32),
            "u32" => Some(Ty::U32),
            "i64" => Some(Ty::I64),
            "u64" => Some(Ty::U64),
            "i128" => Some(Ty::I128),
            "u128" => Some(Ty::U128),
            "isize" => Some(Ty::Isize),
            "usize" => Some(Ty::Usize),
            "f32" => Some(Ty::F32),
            "f64" => Some(Ty::F64),
            "str" => Some(Ty::Str),
            "void" => Some(Ty::Void),
            "AtomicU32" => Some(Ty::AtomicU32),
            "AtomicU64" => Some(Ty::AtomicU64),
            "AtomicBool" => Some(Ty::AtomicBool),
            "FnPtr" => Some(Ty::FnPtr(None)),
            "u8x16" => Some(Ty::U8x16),
            "u8x16Mask" => Some(Ty::U8x16Mask),
            "u8x32" => Some(Ty::U8x32),
            "u8x64" => Some(Ty::U8x64),
            "i16x8" => Some(Ty::I16x8),
            "u8xN" => Some(match target.simd {
                SimdWidth::W128 => Ty::U8x16,
                SimdWidth::W256 => Ty::U8x32,
                SimdWidth::W512 => Ty::U8x64,
            }),
            "f32x4" => Some(Ty::F32x4),
            "f32x8" => Some(Ty::F32x8),
            "f32x16" => Some(Ty::F32x16),
            "f32xN" => Some(match target.simd {
                SimdWidth::W128 => Ty::F32x4,
                SimdWidth::W256 => Ty::F32x8,
                SimdWidth::W512 => Ty::F32x16,
            }),
            "f64x2" => Some(Ty::F64x2),
            "f64x4" => Some(Ty::F64x4),
            "f64x8" => Some(Ty::F64x8),
            "f64xN" => Some(match target.simd {
                SimdWidth::W128 => Ty::F64x2,
                SimdWidth::W256 => Ty::F64x4,
                SimdWidth::W512 => Ty::F64x8,
            }),
            other => {
                if structs.contains_key(other) {
                    Some(Ty::Struct(other.to_string()))
                } else if enums.contains_key(other) {
                    Some(Ty::Enum(other.to_string()))
                } else {
                    None
                }
            }
        },
        TypeExpr::Slice(inner) => match resolve_ty(inner, structs, enums, target)? {
            Ty::U8 => Some(Ty::SliceU8),
            other => Some(Ty::Slice(Box::new(other))),
        },
        TypeExpr::Buf(inner) => Some(Ty::Buf(Box::new(resolve_ty(inner, structs, enums, target)?))),
        TypeExpr::Box(inner) => Some(Ty::Box(Box::new(resolve_ty(inner, structs, enums, target)?))),
        TypeExpr::Generic { name, args } => {
            let mangled = monomorph::mangle_generic(name, args);
            if structs.contains_key(&mangled) {
                Some(Ty::Struct(mangled))
            } else if enums.contains_key(&mangled) {
                Some(Ty::Enum(mangled))
            } else {
                None
            }
        }
        TypeExpr::Array(inner, n) => {
            Some(Ty::Array(Box::new(resolve_ty(inner, structs, enums, target)?), *n))
        }
        TypeExpr::FnPtr { params, ret, .. } => {
            let mut rps = Vec::with_capacity(params.len());
            for p in params {
                rps.push(resolve_ty(p, structs, enums, target)?);
            }
            let rret = resolve_ty(ret, structs, enums, target)?;
            Some(Ty::FnPtr(Some((rps, Box::new(rret)))))
        }
        TypeExpr::Refined { base, lo, hi, inclusive } => {
            if base != "usize" && base != "u64" && base != "u32" {
                return None;
            }
            let hi_inc = if *inclusive { *hi } else { hi.saturating_sub(1) };
            Some(Ty::RefinedUsize { lo: *lo, hi: hi_inc })
        }
    }
}

fn ty_is_linear_in(
    ty: &Ty,
    structs: &BTreeMap<String, StructInfo>,
    enums: &BTreeMap<String, EnumInfo>,
) -> bool {
    match ty {
        Ty::Buf(_) | Ty::Box(_) => true,
        Ty::Struct(sn) => structs.get(sn).is_some_and(|si| si.is_linear),
        Ty::Enum(en) => enums.get(en).is_some_and(|ei| ei.is_linear),
        Ty::Array(inner, _) => ty_is_linear_in(inner, structs, enums),
        _ => false,
    }
}

fn ty_contains_slice(
    ty: &Ty,
    structs: &BTreeMap<String, StructInfo>,
    enums: &BTreeMap<String, EnumInfo>,
) -> bool {
    match ty {
        Ty::SliceU8 | Ty::Slice(_) | Ty::Str => true,
        Ty::Struct(sn) => structs.get(sn).is_some_and(|si| si.has_slice_field),
        Ty::Enum(en) => enums.get(en).is_some_and(|ei| ei.has_slice_field),
        Ty::Tuple(elems) => elems.iter().any(|e| ty_contains_slice(e, structs, enums)),
        Ty::Box(inner) | Ty::Buf(inner) | Ty::Array(inner, _) => {
            ty_contains_slice(inner, structs, enums)
        }
        _ => false,
    }
}

pub(crate) fn ty_owns_backing_in(
    ty: &Ty,
    structs: &BTreeMap<String, StructInfo>,
    enums: &BTreeMap<String, EnumInfo>,
) -> bool {
    match ty {
        Ty::Buf(_) | Ty::Array(_, _) | Ty::Box(_) => true,
        Ty::Struct(sn) => structs.get(sn).is_some_and(|si| si.has_backing_buf),
        Ty::Enum(en) => enums.get(en).is_some_and(|ei| ei.has_backing_buf),
        Ty::Tuple(elems) => elems.iter().any(|e| ty_owns_backing_in(e, structs, enums)),
        _ => false,
    }
}

fn ty_is_valid_buf_elem(
    ty: &Ty,
    structs: &BTreeMap<String, StructInfo>,
    enums: &BTreeMap<String, EnumInfo>,
) -> bool {
    match ty {
        Ty::AtomicU32
        | Ty::AtomicU64
        | Ty::AtomicBool
        | Ty::SliceU8
        | Ty::Slice(_)
        | Ty::Str
        | Ty::Void
        | Ty::Error => false,
        Ty::Struct(sn) => structs.get(sn).is_some_and(|si| !si.has_slice_field),
        Ty::Enum(en) => enums.get(en).is_some_and(|ei| !ei.has_slice_field),
        Ty::Box(inner) | Ty::Buf(inner) | Ty::Array(inner, _) => {
            ty_is_valid_buf_elem(inner, structs, enums)
        }
        _ => true,
    }
}

fn parse_buf_ctor_name(callee: &str) -> Option<(&str, &str)> {
    match callee {
        "BufI8::new" => Some(("i8", "new")),
        "BufI8::with_cap" => Some(("i8", "with_cap")),
        "BufI8::zeros" => Some(("i8", "zeros")),
        "BufU8::new" => Some(("u8", "new")),
        "BufU8::with_cap" => Some(("u8", "with_cap")),
        "BufU8::zeros" => Some(("u8", "zeros")),
        "BufI16::new" => Some(("i16", "new")),
        "BufI16::with_cap" => Some(("i16", "with_cap")),
        "BufI16::zeros" => Some(("i16", "zeros")),
        "BufU16::new" => Some(("u16", "new")),
        "BufU16::with_cap" => Some(("u16", "with_cap")),
        "BufU16::zeros" => Some(("u16", "zeros")),
        "BufI32::new" => Some(("i32", "new")),
        "BufI32::with_cap" => Some(("i32", "with_cap")),
        "BufI32::zeros" => Some(("i32", "zeros")),
        "BufU32::new" => Some(("u32", "new")),
        "BufU32::with_cap" => Some(("u32", "with_cap")),
        "BufU32::zeros" => Some(("u32", "zeros")),
        "BufI64::new" => Some(("i64", "new")),
        "BufI64::with_cap" => Some(("i64", "with_cap")),
        "BufI64::zeros" => Some(("i64", "zeros")),
        "BufU64::new" => Some(("u64", "new")),
        "BufU64::with_cap" => Some(("u64", "with_cap")),
        "BufU64::zeros" => Some(("u64", "zeros")),
        "BufI128::new" => Some(("i128", "new")),
        "BufI128::with_cap" => Some(("i128", "with_cap")),
        "BufI128::zeros" => Some(("i128", "zeros")),
        "BufU128::new" => Some(("u128", "new")),
        "BufU128::with_cap" => Some(("u128", "with_cap")),
        "BufU128::zeros" => Some(("u128", "zeros")),
        "BufIsize::new" => Some(("isize", "new")),
        "BufIsize::with_cap" => Some(("isize", "with_cap")),
        "BufIsize::zeros" => Some(("isize", "zeros")),
        "BufF32::new" => Some(("f32", "new")),
        "BufF32::with_cap" => Some(("f32", "with_cap")),
        "BufF32::zeros" => Some(("f32", "zeros")),
        "BufF64::new" => Some(("f64", "new")),
        "BufF64::with_cap" => Some(("f64", "with_cap")),
        "BufF64::zeros" => Some(("f64", "zeros")),
        _ => {
            let rest = callee.strip_prefix("Buf<")?;
            let (elem, method) = rest.split_once(">::")?;
            if matches!(method, "new" | "with_cap" | "zeros") {
                Some((elem, method))
            } else {
                None
            }
        }
    }
}

fn ty_byte_size(ty: &Ty) -> u32 {
    match ty {
        Ty::SliceU8 | Ty::Slice(_) | Ty::Str | Ty::I128 | Ty::U128 | Ty::IntLit128(_) => 16,
        _ => 8,
    }
}

struct Checker<'a> {
    fns: &'a BTreeMap<String, FnSig>,
    structs: &'a BTreeMap<String, StructInfo>,
    enums: &'a BTreeMap<String, EnumInfo>,
    enum_origins: &'a BTreeMap<String, (String, Vec<Ty>)>,
    consts: &'a BTreeMap<String, (Ty, Expr)>,
    known_effects: &'a BTreeSet<String>,
    fn_may_change_buf_len: &'a BTreeSet<String>,
    method_names_may_change_buf_len: &'a BTreeSet<String>,
    fn_ret_borrows: &'a BTreeMap<String, BTreeSet<usize>>,
    target: TargetConfig,
    diags: Vec<Diag>,
    /// The body that is checked now has proof conditions, so its `assert` statements are proved.
    in_proved_fn: bool,
    proven_bounds_checks: usize,
    runtime_guarded_bounds: usize,
    proven_disjoint_spawns: usize,
    unsafe_blocks: usize,
    current_fn: String,
    cur_fn: CurrentFnInfo,
    bounds_sites: Vec<BoundsSite>,
    addr_taken_fns: BTreeSet<String>,
    /// Signed integer types of already checked calls, elements and branches, by source span.
    signed_expr_tys: std::collections::HashMap<(usize, usize), Ty>,
    /// Assumed counters of each enclosing loop, innermost last.
    loop_counters: Vec<LoopCounters>,
}

/// What a loop keeps true for the variables that it changes. The checker assumes these facts at the
/// start of each iteration, and removes one if an assignment in the loop does not keep it.
#[derive(Clone, Default, PartialEq)]
struct LoopCounters {
    /// `var <= bound` for `usize` / `u64` variables.
    bounds: BTreeMap<String, u64>,
    len_facts: BTreeMap<String, LenFact>,
}

/// `var <= slice.len`, or `var < slice.len` if `strict`.
#[derive(Clone, PartialEq)]
struct LenFact {
    slice: String,
    strict: bool,
    /// The shape of the assignments in the loop already proves this fact.
    checked: bool,
}

impl LoopCounters {
    /// Set the facts about `var` at the start of each iteration and after the loop.
    fn restore(&self, var: &str, vi: &mut VarInfo) {
        vi.interval =
            self.bounds.get(var).map_or_else(|| default_interval_for_ty(&vi.ty), |&hi| (0, hi));
        vi.forget_len_facts();
        if let Some(fact) = self.len_facts.get(var) {
            vi.le_slice = Some(fact.slice.clone());
            if fact.strict {
                vi.slice_margin.insert(fact.slice.clone(), 1);
            }
        }
    }

    /// The loop assigned `var`, and `vi` has the facts about the new value.
    fn check_len_fact(&mut self, var: &str, vi: &VarInfo) {
        if let Some(fact) = self.len_facts.get(var) {
            let holds = vi.slice_margin.contains_key(&fact.slice)
                || vi.le_slice.as_ref() == Some(&fact.slice)
                || vi.len_of.as_ref() == Some(&fact.slice);
            if !fact.checked && !holds {
                self.len_facts.remove(var);
            }
        }
    }
}

impl<'a> Checker<'a> {
    /// Emit a crisp `F210` missing-effect diagnostic with secondary span on the enclosing `fn`
    /// signature AND a machine-applicable `CodeSuggestion` adding `with { <eff> }` (or inserting
    /// `, <eff>` into an existing `with { ... }` clause).
    pub(crate) fn emit_missing_effect(&mut self, call_span: Span, what: &str, eff: &str) {
        let mut d = if !self.cur_fn.is_test && !self.cur_fn.name.is_empty() {
            Diag::error(
                "F210",
                call_span,
                format!(
                    "{what} requires effect `{eff}`, which `{}` does not declare",
                    self.cur_fn.name
                ),
            )
            .with_primary_label(format!("requires `{eff}` effect"))
        } else {
            Diag::error("F210", call_span, format!("{what} requires effect `{eff}`"))
                .with_primary_label(format!("requires `{eff}` effect"))
        };

        if !self.cur_fn.is_test && !self.cur_fn.name.is_empty() {
            d = d.with_secondary_label(
                self.cur_fn.sig_span,
                format!("function `{}` defined here without `{eff}`", self.cur_fn.name),
            );
            if let Some(insert_pos) = self.cur_fn.with_effects_end {
                let repl = if self.cur_fn.has_effects {
                    format!(", {eff}")
                } else {
                    format!(" {eff} ")
                };
                d = d
                    .with_help(format!(
                        "add `{eff}` to `with {{ ... }}` on `fn {}`, or wrap in `provide {{ {eff} }} {{ ... }}`",
                        self.cur_fn.name
                    ))
                    .with_fix(
                        format!("add `{eff}` to `with {{ ... }}` on `fn {}`", self.cur_fn.name),
                        Span::new(insert_pos, insert_pos),
                        repl,
                    );
            } else {
                let pos = self.cur_fn.sig_end_pos;
                d = d
                    .with_help(format!(
                        "add `with {{ {eff} }}` to `fn {}`, or wrap in `provide {{ {eff} }} {{ ... }}`",
                        self.cur_fn.name
                    ))
                    .with_fix(
                        format!("add `with {{ {eff} }}` to `fn {}`", self.cur_fn.name),
                        Span::new(pos, pos),
                        format!(" with {{ {eff} }}"),
                    );
            }
        } else {
            d = d.with_help(format!("wrap in `provide {{ {eff} }} {{ ... }}`"));
        }

        self.diags.push(d);
    }

    /// Emit `F220` use-after-move with primary label at the illegal use + secondary label pointing
    /// directly to where the value was moved + actionable help.
    pub(crate) fn emit_use_after_move(&mut self, use_span: Span, name: &str, info: &VarInfo) {
        let mut d = Diag::error("F220", use_span, format!("use of moved value `{name}`"))
            .with_primary_label("value used here after move");
        if let Some(mspan) = info.move_span {
            let kind = if info.is_linear { "linear value" } else { "value" };
            d = d.with_secondary_label(mspan, format!("{kind} `{name}` moved here"));
        }
        d = d.with_help("pass by borrow instead of `move`, or reorder this use before the move");
        self.diags.push(d);
    }

    /// Emit `F202` unknown variable with `did_you_mean` against in-scope locals (and optionally fns).
    pub(crate) fn emit_unknown_ident(
        &mut self,
        name: &str,
        span: Span,
        kind_label: &str,
        env: &Env,
        include_fns: bool,
    ) {
        let mut d = Diag::error("F202", span, format!("unknown {kind_label} `{name}`"))
            .with_primary_label("not found in this scope");
        let mut cands: Vec<&str> = env.vars.keys().map(String::as_str).collect();
        if include_fns {
            cands.extend(self.fns.keys().map(String::as_str));
        }
        let suggs = did_you_mean(name, cands);
        if let Some(h) = format_did_you_mean(&suggs) {
            d = d.with_help(h);
        }
        if let Some(&best) = suggs.first() {
            let app = if suggs.len() == 1 {
                Applicability::MachineApplicable
            } else {
                Applicability::MaybeIncorrect
            };
            d = d.with_suggestion(format!("replace `{name}` with `{best}`"), span, best, app);
        }
        self.diags.push(d);
    }

    /// Emit `F202` unknown struct field, listing available fields + `did_you_mean` + suggestion.
    pub(crate) fn emit_unknown_field(
        &mut self,
        sname: &str,
        field: &str,
        full_span: Span,
        field_span: Span,
    ) {
        let mut d = Diag::error(
            "F202",
            full_span,
            format!("struct `{sname}` has no field `{field}`"),
        )
        .with_primary_label(format!("unknown field `{field}`"));

        if let Some(sinfo) = self.structs.get(sname) {
            d = d.with_secondary_label(sinfo.decl_span, format!("struct `{sname}` defined here"));
            let field_names: Vec<&str> = sinfo.fields.iter().map(|(n, _, _)| n.as_str()).collect();
            if field_names.is_empty() {
                d = d.with_note(format!("struct `{sname}` has no fields"));
            } else {
                d = d.with_note(format!("available fields: {}", field_names.join(", ")));
            }
            let suggs = did_you_mean(field, field_names);
            if let Some(h) = format_did_you_mean(&suggs) {
                d = d.with_help(h);
            }
            if let Some(&best) = suggs.first() {
                let app = if suggs.len() == 1 {
                    Applicability::MachineApplicable
                } else {
                    Applicability::MaybeIncorrect
                };
                d = d.with_suggestion(format!("replace `{field}` with `{best}`"), field_span, best, app);
            }
        }
        self.diags.push(d);
    }

    /// Search in-scope functions for a consumer taking `move x: <struct_name>`, prioritizing `*_free`.
    pub(crate) fn find_linear_consumer(&self, struct_name: &str) -> Option<String> {
        let mut matches: Vec<&String> = Vec::new();
        for (fname, sig) in self.fns {
            if sig.params.len() == 1 {
                let (mode, _, ref pty) = sig.params[0];
                if mode == ParamMode::Move && matches!(pty, Ty::Struct(sn) if sn == struct_name) {
                    matches.push(fname);
                }
            }
        }
        if let Some(f) = matches.iter().find(|n| n.ends_with("_free")) {
            return Some((*f).clone());
        }
        if let Some(f) = matches.iter().find(|n| {
            n.starts_with("free_")
                || n.contains("free")
                || n.contains("destroy")
                || n.contains("close")
                || n.contains("release")
        }) {
            return Some((*f).clone());
        }
        matches.first().map(|s| (*s).clone())
    }
}

#[derive(Clone)]
enum CheckCleanup {
    Defer(Block),
    DropVar {
        name: String,
        struct_name: String,
        span: Span,
    },
}

#[derive(Clone, Default)]
struct CheckScope {
    cleanups: Vec<CheckCleanup>,
}

#[derive(Clone)]
struct LoopCheckInfo {
    label: Option<String>,
    outer_vars: BTreeSet<String>,
    scope_depth: usize,
}

#[derive(Clone)]
struct Env {
    vars: BTreeMap<String, VarInfo>,
    effects: BTreeSet<String>,
    ret_ty: Ty,
    in_scope: bool,
    in_spawn: bool,
    spawn_outer_vars: BTreeSet<String>,
    in_defer: bool,
    loop_stack: Vec<LoopCheckInfo>,
    scopes: Vec<CheckScope>,
    drop_self_var: Option<String>,
    spawn_loop_var: Option<String>,
    /// Canonical buffer/slice paths (`"b"`, `"s.vocab"`) statically proven to have `len >= 1`.
    nonempty_bufs: BTreeSet<String>,
    /// Canonical buffer/slice paths statically proven to have `len >= K` (via `if b.len >= K` / `check b.len == K`).
    min_buf_len: BTreeMap<String, u64>,
    /// Variable names statically proven `!= 0` (sound for BOTH unsigned and signed `i8`..`i128`!).
    non_zero: BTreeSet<String>,
    /// Canonical non-variable expressions statically proven `!= 0`.
    nonzero_exprs: BTreeSet<SymExpr>,
    /// Structural expression bounds relative to a slice/buffer length:
    /// `(expr, slice_path) -> SymBoundInfo { margin, is_dynamic, span }` meaning `expr + margin <= slice_path.len`
    /// without wraparound (`margin >= 1`).
    sym_bounds: BTreeMap<(SymExpr, String), SymBoundInfo>,
    /// Structural expressions statically proven `<= slice_path.len`.
    sym_le_slice: BTreeSet<(SymExpr, String)>,
    /// Structural expressions statically proven `< var_name` (for transitivity `a + b < n && n <= buf.len`).
    sym_lt_var: BTreeSet<(SymExpr, String)>,
    /// Structural expressions statically proven `<= var_name` (for transitivity `a + b <= n && n <= buf.len`).
    sym_le_var: BTreeSet<(SymExpr, String)>,
    /// Structural expression constant upper bounds: `expr -> (max_inclusive, span)` meaning `0 <= expr <= max_inclusive`.
    sym_upper_const: BTreeMap<SymExpr, (u64, Span)>,
}

impl Env {
    fn new(
        vars: BTreeMap<String, VarInfo>,
        effects: BTreeSet<String>,
        ret_ty: Ty,
        drop_self_var: Option<String>,
    ) -> Self {
        Self {
            vars,
            effects,
            ret_ty,
            in_scope: false,
            in_spawn: false,
            spawn_outer_vars: BTreeSet::new(),
            in_defer: false,
            loop_stack: Vec::new(),
            scopes: vec![CheckScope::default()],
            drop_self_var,
            spawn_loop_var: None,
            nonempty_bufs: BTreeSet::new(),
            min_buf_len: BTreeMap::new(),
            non_zero: BTreeSet::new(),
            nonzero_exprs: BTreeSet::new(),
            sym_bounds: BTreeMap::new(),
            sym_le_slice: BTreeSet::new(),
            sym_lt_var: BTreeSet::new(),
            sym_le_var: BTreeSet::new(),
            sym_upper_const: BTreeMap::new(),
        }
    }

    fn push_scope(&mut self) -> usize {
        self.scopes.push(CheckScope::default());
        self.scopes.len() - 1
    }

    fn pop_scope(&mut self) {
        if self.scopes.len() > 1 {
            self.scopes.pop();
        }
    }

    fn push_cleanup(&mut self, item: CheckCleanup) {
        if let Some(sc) = self.scopes.last_mut() {
            sc.cleanups.push(item);
        }
    }
}
