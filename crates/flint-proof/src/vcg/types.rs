use super::consts::ConstVal;
use super::{make_base_ctx, make_base_ctx_full};
use super::simd::{SimdMaskSym, SimdVecSym};
use crate::bigint::BigInt;
use crate::logic::{Formula, Term};
use crate::LoopCertSummary;
use flint_core::Span;
use flint_syntax::*;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone)]
pub struct VcObligation {
    pub label: String,
    pub span: Span,
    pub hyps: Vec<Formula>,
    pub goal: Formula,
}

/// A value in a variant of an enum.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PayTy {
    Int(IntType),
    /// A struct that contains only numbers, with the path to each one.
    Struct(String, Vec<(Vec<String>, IntType)>),
    Enum(Box<EnumSchema>),
}

impl PayTy {
    pub(super) fn from_type_expr(
        ty: &TypeExpr,
        enums: &BTreeMap<String, &EnumDecl>,
        structs: &BTreeMap<String, &StructDecl>,
    ) -> Option<Self> {
        pay_ty(ty, enums, structs, &mut Vec::new())
    }

    fn name(&self) -> String {
        match self {
            PayTy::Int(t) => t.as_str().to_string(),
            PayTy::Struct(n, _) => n.clone(),
            PayTy::Enum(s) => s.name.clone(),
        }
    }

    /// The numbers that hold this value: the end of the name, the type, and the largest tag.
    fn slots(&self, out: &mut Vec<(String, IntType, Option<usize>)>, at: &str) {
        match self {
            PayTy::Int(t) => out.push((at.to_string(), *t, None)),
            PayTy::Struct(_, leaves) => {
                out.extend(leaves.iter().map(|(path, t)| (struct_path_var(at, path), *t, None)));
            }
            PayTy::Enum(s) => {
                out.push((enum_tag_var(at), IntType::U64, Some(s.variants.len() - 1)));
                for (vi, slots) in s.slots.iter().enumerate() {
                    out.extend(slots.iter().map(|(end, t, max)| (format!("{at}__v{vi}_{end}"), *t, *max)));
                }
            }
        }
    }

    pub(super) fn width(&self) -> usize {
        let mut out = Vec::new();
        self.slots(&mut out, "");
        out.len()
    }
}

/// An enum in a proof is a tag and a list of numbers (slots) for each variant. A struct or an enum
/// in a variant becomes more slots. Its slots have the names of a variable `e__v0_p1`, so the rules
/// for structs and enums apply to it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnumSchema {
    pub name: String,
    pub base_name: String,
    /// The type of each slot.
    pub variants: Vec<(String, Vec<IntType>)>,
    /// The values as the program declares them.
    pub pays: Vec<Vec<PayTy>>,
    slots: Vec<Vec<(String, IntType, Option<usize>)>>,
}

impl EnumSchema {
    fn new(name: String, base_name: &str, vs: Vec<(String, Vec<PayTy>)>) -> Self {
        let mut out = Self { name, base_name: base_name.to_string(), variants: vec![], pays: vec![], slots: vec![] };
        for (vn, pays) in vs {
            let mut slots = Vec::new();
            for (pi, p) in pays.iter().enumerate() {
                p.slots(&mut slots, &format!("p{pi}"));
            }
            out.variants.push((vn, slots.iter().map(|(_, t, _)| *t).collect()));
            out.pays.push(pays);
            out.slots.push(slots);
        }
        out
    }

    pub(super) fn option(t: PayTy) -> Self {
        let name = format!("Option<{}>", t.name());
        Self::new(name, "Option", vec![("None".to_string(), Vec::new()), ("Some".to_string(), vec![t])])
    }

    pub(super) fn result(t: PayTy, e: PayTy) -> Self {
        let name = format!("Result<{}, {}>", t.name(), e.name());
        Self::new(name, "Result", vec![("Ok".to_string(), vec![t]), ("Err".to_string(), vec![e])])
    }

    /// The number of a variant and the types of its values.
    pub(super) fn variant_info(&self, variant: &str) -> Option<(usize, &[PayTy])> {
        let vi = self.variants.iter().position(|(vn, _)| vn == variant)?;
        Some((vi, &self.pays[vi]))
    }

    /// The name of slot `si` of variant `vi`, for the enum variable `var`.
    pub(super) fn slot_var(&self, var: &str, vi: usize, si: usize) -> String {
        format!("{var}__v{vi}_{}", self.slots[vi][si].0)
    }

    pub(super) fn old_slot_var(&self, var: &str, vi: usize, si: usize) -> String {
        format!("__old_{}", self.slot_var(var, vi, si))
    }

    /// The structs and enums in this enum, as variables.
    pub(super) fn nested_vars(&self, var: &str) -> Vec<(String, &PayTy)> {
        let mut out = Vec::new();
        for (vi, pays) in self.pays.iter().enumerate() {
            for (pi, p) in pays.iter().enumerate() {
                let name = enum_payload_var(var, vi, pi);
                if let PayTy::Enum(s) = p {
                    out.extend(s.nested_vars(&name));
                }
                if !matches!(p, PayTy::Int(_)) {
                    out.push((name, p));
                }
            }
        }
        out
    }

    /// The facts that make the slots `a` and `b` of variant `vi` equal. The slots of a variant that
    /// a nested enum does not have at this time have no effect.
    pub(super) fn slots_eq(&self, vi: usize, a: &[Term], b: &[Term]) -> Vec<Formula> {
        let mut out = Vec::new();
        let mut at = 0;
        for p in &self.pays[vi] {
            let end = at + p.width();
            let (x, y) = (&a[at..end], &b[at..end]);
            at = end;
            let PayTy::Enum(s) = p else {
                out.extend(x.iter().zip(y).map(|(x, y)| Formula::Eq(x.clone(), y.clone())));
                continue;
            };
            out.push(Formula::Eq(x[0].clone(), y[0].clone()));
            let mut k = 1;
            for (nvi, slots) in s.slots.iter().enumerate().filter(|(_, slots)| !slots.is_empty()) {
                let r = k..k + slots.len();
                k = r.end;
                out.push(Formula::implies(
                    Formula::Eq(x[0].clone(), Term::int(nvi as i128)),
                    Formula::and(s.slots_eq(nvi, &x[r.clone()], &y[r])),
                ));
            }
        }
        out
    }
}

#[derive(Debug, Clone)]
pub enum ParamKind {
    Scalar { lo: BigInt, hi: BigInt, is_unsigned: bool },
    Slice,
    Array(usize),
    Struct(String),
    Enum(EnumSchema),
    TypeParam(String),
}

#[derive(Debug, Clone)]
pub struct VerifiedTheorem {
    pub name: String,
    pub is_lemma: bool,
    pub params: Vec<(String, ParamKind)>,
    pub requires: Vec<Formula>,
    pub ensures: Vec<Formula>,
    pub sorry_count: usize,
}

#[derive(Debug, Clone)]
pub(crate) enum SpecParamKind {
    Scalar { ty: IntType, lo: BigInt, hi: BigInt },
    Slice { lo: BigInt, hi: BigInt },
    Array { len: usize, lo: BigInt, hi: BigInt },
}

#[derive(Debug, Clone)]
pub(crate) enum SpecBody {
    Term(Term),
    Formula(Formula),
}

#[derive(Debug, Clone)]
pub(crate) struct SpecDef {
    pub(super) name: String,
    pub(super) params: Vec<(String, SpecParamKind)>,
    pub(super) ret_ty: IntType,
    pub(super) is_recursive: bool,
    pub(super) mode: flint_syntax::SpecMode,
    pub(super) requires: Vec<Formula>,
    pub(super) ensures: Vec<Formula>,
    pub(super) decreases: Option<Term>,
    pub(super) body: SpecBody,
}

impl SpecDef {
    /// A call stays a symbol, with facts about it, and is not replaced with the body.
    pub(super) fn is_symbol(&self) -> bool {
        self.is_recursive || self.mode != flint_syntax::SpecMode::Open
    }
}

#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub(crate) enum SpecKind {
    /// Canonical `for i in 0..xs.len { if xs[i] == needle { n = n + 1 } }; n`
    ByteCount,
    /// Canonical `for i in lo..hi { p = p * xs[i] }; p` (starting from `p = 1`)
    RangeProd,
    /// Pure expression spec function (scalar or bool, optional requires/ensures, optional recursion with decreases)
    General(SpecDef),
}

pub(super) fn encode_specfn_symbol(name: &str, slice_args: &[String]) -> String {
    if slice_args.is_empty() {
        format!("__specfn:{name}")
    } else {
        format!("__specfn:{name}:{}", slice_args.join(":"))
    }
}

pub(super) fn decode_specfn_symbol(sym: &str) -> Option<(&str, Vec<&str>)> {
    let rest = sym.strip_prefix("__specfn:")?;
    let mut parts = rest.split(':');
    let name = parts.next()?;
    if name.is_empty() {
        return None;
    }
    let slice_args: Vec<&str> = parts.collect();
    Some((name, slice_args))
}

pub(super) const U64_MAX: i128 = u64::MAX as i128;
pub(super) const U32_MAX: i128 = u32::MAX as i128;
pub(super) const U16_MAX: i128 = u16::MAX as i128;
pub(super) const U8_MAX: i128 = u8::MAX as i128;
pub(super) const I64_MIN: i128 = i64::MIN as i128;
pub(super) const I64_MAX: i128 = i64::MAX as i128;
pub(super) const I32_MIN: i128 = i32::MIN as i128;
pub(super) const I32_MAX: i128 = i32::MAX as i128;
pub(super) const I16_MIN: i128 = i16::MIN as i128;
pub(super) const I16_MAX: i128 = i16::MAX as i128;
pub(super) const I8_MIN: i128 = i8::MIN as i128;
pub(super) const I8_MAX: i128 = i8::MAX as i128;

/// Exact machine integer width & signedness modeled by `flint-proof`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntType {
    U8,
    U16,
    U32,
    U64,
    U128,
    Usize,
    I8,
    I16,
    I32,
    I64,
    I128,
    Isize,
    Bool,
}

impl IntType {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            IntType::U8 => "u8",
            IntType::U16 => "u16",
            IntType::U32 => "u32",
            IntType::U64 => "u64",
            IntType::U128 => "u128",
            IntType::Usize => "usize",
            IntType::I8 => "i8",
            IntType::I16 => "i16",
            IntType::I32 => "i32",
            IntType::I64 => "i64",
            IntType::I128 => "i128",
            IntType::Isize => "isize",
            IntType::Bool => "bool",
        }
    }

    pub(super) fn from_type_expr(ty: &TypeExpr) -> Option<Self> {
        match ty {
            TypeExpr::Named(n) => match n.as_str() {
                "u8" => Some(IntType::U8),
                "u16" => Some(IntType::U16),
                "u32" => Some(IntType::U32),
                "u64" => Some(IntType::U64),
                "u128" => Some(IntType::U128),
                "usize" => Some(IntType::Usize),
                "i8" => Some(IntType::I8),
                "i16" => Some(IntType::I16),
                "i32" => Some(IntType::I32),
                "i64" => Some(IntType::I64),
                "i128" => Some(IntType::I128),
                "isize" => Some(IntType::Isize),
                "bool" => Some(IntType::Bool),
                _ => None,
            },
            TypeExpr::Refined { base, .. } => Self::from_type_expr(&TypeExpr::Named(base.clone())),
            _ => None,
        }
    }

    pub(super) fn bounds(self) -> (BigInt, BigInt) {
        match self {
            IntType::U8 => (BigInt::zero(), BigInt::from_i128(U8_MAX)),
            IntType::U16 => (BigInt::zero(), BigInt::from_i128(U16_MAX)),
            IntType::U32 => (BigInt::zero(), BigInt::from_i128(U32_MAX)),
            IntType::U64 | IntType::Usize => (BigInt::zero(), BigInt::from_i128(U64_MAX)),
            IntType::U128 => (BigInt::zero(), BigInt::u128_max()),
            IntType::I8 => (BigInt::from_i128(I8_MIN), BigInt::from_i128(I8_MAX)),
            IntType::I16 => (BigInt::from_i128(I16_MIN), BigInt::from_i128(I16_MAX)),
            IntType::I32 => (BigInt::from_i128(I32_MIN), BigInt::from_i128(I32_MAX)),
            IntType::I64 | IntType::Isize => (BigInt::from_i128(I64_MIN), BigInt::from_i128(I64_MAX)),
            IntType::I128 => (BigInt::i128_min(), BigInt::i128_max()),
            IntType::Bool => (BigInt::zero(), BigInt::one()),
        }
    }

    pub(super) fn bits(self) -> u32 {
        match self {
            IntType::Bool => 1,
            IntType::U8 | IntType::I8 => 8,
            IntType::U16 | IntType::I16 => 16,
            IntType::U32 | IntType::I32 => 32,
            IntType::U64 | IntType::Usize | IntType::I64 | IntType::Isize => 64,
            IntType::U128 | IntType::I128 => 128,
        }
    }

    /// Return `true` if every value of `other` is also a value of `self`.
    pub(super) fn contains(self, other: IntType) -> bool {
        let ((lo, hi), (olo, ohi)) = (self.bounds(), other.bounds());
        lo <= olo && hi >= ohi
    }

    pub(super) fn contains_range(self, lo: i128, hi: i128) -> bool {
        let (tlo, thi) = self.bounds();
        tlo <= BigInt::from_i128(lo) && thi >= BigInt::from_i128(hi)
    }

    /// The two obligations that `t` is a value of this type.
    pub(super) fn range_obligations(self, t: &Term) -> [Formula; 2] {
        let (lo, hi) = self.bounds();
        [Formula::Ge(t.clone(), Term::big(lo)), Formula::Le(t.clone(), Term::big(hi))]
    }

    pub(super) fn is_signed(self) -> bool {
        matches!(
            self,
            IntType::I8 | IntType::I16 | IntType::I32 | IntType::I64 | IntType::I128 | IntType::Isize
        )
    }
}

pub(super) fn is_allowed_verified_effects(effects: &[String]) -> bool {
    effects.iter().all(|e| e == "Alloc")
}

/// Recognize `Buf<T>::new()` / `Buf<T>::with_cap(n)` and typed shorthand constructors
/// (`BufU8::new`, `BufU64::with_cap`, `BufU128::new`, `BufI128::new`, etc.).
pub(super) fn parse_buf_ctor(callee: &str, type_args: &[TypeExpr]) -> Option<(IntType, &'static str)> {
    match callee {
        "Buf::new" => Some((IntType::from_type_expr(type_args.first()?)?, "new")),
        "Buf::with_cap" => Some((IntType::from_type_expr(type_args.first()?)?, "with_cap")),
        "BufU8::new" => Some((IntType::U8, "new")),
        "BufU8::with_cap" => Some((IntType::U8, "with_cap")),
        "BufU16::new" => Some((IntType::U16, "new")),
        "BufU16::with_cap" => Some((IntType::U16, "with_cap")),
        "BufU32::new" => Some((IntType::U32, "new")),
        "BufU32::with_cap" => Some((IntType::U32, "with_cap")),
        "BufU64::new" => Some((IntType::U64, "new")),
        "BufU64::with_cap" => Some((IntType::U64, "with_cap")),
        "BufU128::new" => Some((IntType::U128, "new")),
        "BufU128::with_cap" => Some((IntType::U128, "with_cap")),
        "BufUsize::new" => Some((IntType::Usize, "new")),
        "BufUsize::with_cap" => Some((IntType::Usize, "with_cap")),
        "BufI8::new" => Some((IntType::I8, "new")),
        "BufI8::with_cap" => Some((IntType::I8, "with_cap")),
        "BufI16::new" => Some((IntType::I16, "new")),
        "BufI16::with_cap" => Some((IntType::I16, "with_cap")),
        "BufI32::new" => Some((IntType::I32, "new")),
        "BufI32::with_cap" => Some((IntType::I32, "with_cap")),
        "BufI64::new" => Some((IntType::I64, "new")),
        "BufI64::with_cap" => Some((IntType::I64, "with_cap")),
        "BufI128::new" => Some((IntType::I128, "new")),
        "BufI128::with_cap" => Some((IntType::I128, "with_cap")),
        "BufIsize::new" => Some((IntType::Isize, "new")),
        "BufIsize::with_cap" => Some((IntType::Isize, "with_cap")),
        _ => None,
    }
}

pub(super) fn parse_opaque_buf_ctor(
    callee: &str,
    type_args: &[TypeExpr],
    type_params: &[String],
) -> Option<&'static str> {
    let method = match callee {
        "Buf::new" => "new",
        "Buf::with_cap" => "with_cap",
        _ => return None,
    };
    match type_args.first()? {
        TypeExpr::Named(n) if type_params.iter().any(|tp| tp == n) => Some(method),
        _ => None,
    }
}

#[derive(Debug, Clone)]
pub(super) struct LoopWpFrame {
    pub(super) label: Option<String>,
    pub(super) break_post: Formula,
    pub(super) cont_post: Formula,
}

pub(super) const ENTRY_DECREASES_VAR: &str = "__entry_decreases";

pub struct VcgContext<'a> {
    pub(super) specs: BTreeMap<String, SpecKind>,
    pub(super) fn_contracts: BTreeMap<String, &'a FnDecl>,
    pub(super) structs: BTreeMap<String, &'a StructDecl>,
    pub(super) enums: BTreeMap<String, &'a EnumDecl>,
    pub(super) methods: BTreeMap<(String, String), &'a FnDecl>,
    pub(super) consts: BTreeMap<String, ConstVal>,
    pub(super) local_names: BTreeSet<String>,
    pub(super) var_struct_tys: BTreeMap<String, String>,
    pub(super) var_enum_tys: BTreeMap<String, EnumSchema>,
    pub(super) theorems: &'a BTreeMap<String, VerifiedTheorem>,
    pub(super) domain_axioms: Vec<Formula>,
    pub(super) fn_requires: Vec<Formula>,
    pub(super) type_params: Vec<String>,
    pub(super) unsigned_vars: BTreeSet<String>,
    pub(super) var_int_tys: BTreeMap<String, IntType>,
    pub(super) arr_elem_int_tys: BTreeMap<String, IntType>,
    pub(super) opaque_buf_vars: BTreeSet<String>,
    pub(super) fn_ret_int_ty: Option<IntType>,
    pub(super) fn_ret_is_type_param: bool,
    pub(super) fn_ret_enum_ty: Option<EnumSchema>,
    pub(super) fn_ret_buf_elem_ty: Option<IntType>,
    pub(super) fn_ret_is_opaque_buf: bool,
    pub(super) arr_bounds: BTreeMap<String, (BigInt, BigInt)>,
    pub(super) array_lens: BTreeMap<String, usize>,
    pub(super) simd_env: BTreeMap<String, SimdVecSym>,
    pub(super) mask_env: BTreeMap<String, SimdMaskSym>,
    /// Function-level postcondition (expressed in terms of `result`)
    pub(super) fn_ensures: Formula,
    /// When the current verified function/method belongs to a recursive SCC, the set of
    /// member display names in its SCC (used to enforce strict `decreases` on intra-SCC calls).
    pub(super) rec_scc: BTreeSet<String>,
    /// When `true`, lifting a theorem/contract/invariant expression where `collect_arith_safety_typed`
    /// does not run; enforces strict lossless casts and sound bitwise/shift side conditions.
    pub(super) in_contract: bool,
    /// When `true`, `return` inside a loop body yields `Formula::True` (exits loop without backedge).
    pub(super) in_termination_wp: bool,
    pub(super) loop_stack: Vec<LoopWpFrame>,
    pub(super) loop_summaries: Vec<LoopCertSummary>,
    pub(super) lemmas_used: BTreeSet<String>,
    pub(super) fresh_counter: usize,
    /// The list of marks, for the second look at a proof that fails.
    pub(super) marks: super::explain::Marks,
}

impl<'a> VcgContext<'a> {
    pub(super) fn fresh_var(&mut self, base: &str) -> String {
        self.fresh_counter += 1;
        format!("{base}__havoc_{}", self.fresh_counter)
    }

    pub(super) fn arr_len_term(&self, arr: &str) -> Term {
        if let Some(&n) = self.array_lens.get(arr) {
            Term::int(n as i128)
        } else {
            Term::Len(arr.to_string())
        }
    }

    pub(super) fn register_enum_var(&mut self, var: &str, schema: &EnumSchema) {
        self.var_enum_tys.insert(var.to_string(), schema.clone());
        self.register_enum_slot_tys(var, schema);
    }

    pub(super) fn register_enum_slot_tys(&mut self, var: &str, schema: &EnumSchema) {
        let tv = enum_tag_var(var);
        self.var_int_tys.insert(tv.clone(), IntType::U64);
        self.unsigned_vars.insert(tv);
        for (vi, (_, ptys)) in schema.variants.iter().enumerate() {
            for (pi, &pit) in ptys.iter().enumerate() {
                let pv = schema.slot_var(var, vi, pi);
                self.var_int_tys.insert(pv.clone(), pit);
                if !pit.is_signed() {
                    self.unsigned_vars.insert(pv);
                }
            }
        }
        for (name, p) in schema.nested_vars(var) {
            match p {
                PayTy::Int(_) => {}
                PayTy::Struct(st, _) => {
                    self.var_struct_tys.insert(name, st.clone());
                }
                PayTy::Enum(s) => {
                    self.var_enum_tys.insert(name, (**s).clone());
                }
            }
        }
    }

    pub(super) fn register_old_enum_slot_tys(&mut self, var: &str, schema: &EnumSchema) {
        self.register_enum_slot_tys(&format!("__old_{var}"), schema);
    }

    pub(super) fn enum_var_schema(&self, var: &str) -> Option<&EnumSchema> {
        self.var_enum_tys
            .get(var)
            .or_else(|| (var == "result").then_some(self.fn_ret_enum_ty.as_ref()).flatten())
    }

    /// Resolve a top-level `const` ONLY when `name` is NOT shadowed by any local variable,
    /// parameter, `result`, struct/enum/array binding, or enclosing quantifier binder.
    pub(super) fn resolve_const(&self, name: &str, bound: &[String]) -> Option<&ConstVal> {
        if self.local_names.contains(name)
            || self.var_int_tys.contains_key(name)
            || self.var_struct_tys.contains_key(name)
            || self.var_enum_tys.contains_key(name)
            || self.arr_elem_int_tys.contains_key(name)
            || self.array_lens.contains_key(name)
            || bound.iter().any(|b| b == name)
        {
            return None;
        }
        self.consts.get(name)
    }

    pub(super) fn const_u64_expr_bound(&self, e: &Expr, bound: &[String]) -> Option<u64> {
        match &e.kind {
            ExprKind::Int(v) => u64::try_from(*v).ok(),
            ExprKind::Byte(b) => Some(*b as u64),
            ExprKind::Var(n) => {
                let cv = self.resolve_const(n, bound)?;
                if cv.ty == IntType::Bool {
                    return None;
                }
                cv.val.to_u64()
            }
            _ => None,
        }
    }
}

pub(super) fn enum_tag_var(var: &str) -> String {
    format!("{var}__tag")
}

pub(super) fn enum_payload_var(var: &str, vi: usize, pi: usize) -> String {
    format!("{var}__v{vi}_p{pi}")
}

pub(super) fn old_enum_tag_var(var: &str) -> String {
    format!("__old_{var}__tag")
}

pub(super) fn enum_domain_axioms_for(
    tag_var: &str,
    payload_var: impl Fn(usize, usize) -> String,
    schema: &EnumSchema,
) -> Vec<Formula> {
    let mut out = Vec::new();
    let max_tag = schema.variants.len().saturating_sub(1) as i128;
    out.push(Formula::Ge(Term::var(tag_var), Term::int(0)));
    out.push(Formula::Le(Term::var(tag_var), Term::int(max_tag)));
    for (vi, (_, ptys)) in schema.variants.iter().enumerate() {
        if ptys.is_empty() {
            continue;
        }
        let mut bs = Vec::with_capacity(ptys.len() * 2);
        for (pi, &pit) in ptys.iter().enumerate() {
            let (lo, mut hi) = pit.bounds();
            if let Some(max) = schema.slots[vi][pi].2 {
                hi = BigInt::from_u64(max as u64);
            }
            let pv = payload_var(vi, pi);
            bs.push(Formula::Ge(Term::var(&pv), Term::big(lo)));
            bs.push(Formula::Le(Term::var(&pv), Term::big(hi)));
        }
        out.push(Formula::implies(
            Formula::Eq(Term::var(tag_var), Term::int(vi as i128)),
            Formula::and(bs),
        ));
    }
    out
}

pub(super) fn enum_domain_axioms(var: &str, schema: &EnumSchema) -> Vec<Formula> {
    enum_domain_axioms_for(&enum_tag_var(var), |vi, pi| schema.slot_var(var, vi, pi), schema)
}

pub(super) fn old_enum_domain_axioms(var: &str, schema: &EnumSchema) -> Vec<Formula> {
    enum_domain_axioms_for(
        &old_enum_tag_var(var),
        |vi, pi| schema.old_slot_var(var, vi, pi),
        schema,
    )
}

pub(super) fn subst_enum_var_to_var(
    mut f: Formula,
    dst: &str,
    src: &str,
    schema: &EnumSchema,
) -> Formula {
    f = f.subst(&enum_tag_var(dst), &Term::var(enum_tag_var(src)));
    for (vi, (_, ptys)) in schema.variants.iter().enumerate() {
        for pi in 0..ptys.len() {
            f = f.subst(
                &schema.slot_var(dst, vi, pi),
                &Term::var(schema.slot_var(src, vi, pi)),
            );
        }
    }
    f
}

pub(super) fn subst_old_enum_to_var(mut f: Formula, var: &str, schema: &EnumSchema) -> Formula {
    f = f.subst(&old_enum_tag_var(var), &Term::var(enum_tag_var(var)));
    for (vi, (_, ptys)) in schema.variants.iter().enumerate() {
        for pi in 0..ptys.len() {
            f = f.subst(
                &schema.old_slot_var(var, vi, pi),
                &Term::var(schema.slot_var(var, vi, pi)),
            );
        }
    }
    f
}

pub(super) fn subst_enum_var_to_ctor(
    mut f: Formula,
    dst: &str,
    schema: &EnumSchema,
    vi: usize,
    payload_terms: &[Term],
) -> Formula {
    f = f.subst(&enum_tag_var(dst), &Term::int(vi as i128));
    // A payload can read the old payloads of `dst` (`e = V(<e.1>, <e.0>)`), so all the slots get
    // their new values together.
    for pi in 0..payload_terms.len() {
        let slot = schema.slot_var(dst, vi, pi);
        f = f.subst(&slot, &Term::var(new_value_var(&slot)));
    }
    for (pi, pt) in payload_terms.iter().enumerate() {
        f = f.subst(&new_value_var(&schema.slot_var(dst, vi, pi)), pt);
    }
    f
}

fn pay_ty(
    ty: &TypeExpr,
    enums: &BTreeMap<String, &EnumDecl>,
    structs: &BTreeMap<String, &StructDecl>,
    open: &mut Vec<String>,
) -> Option<PayTy> {
    if let Some(t) = IntType::from_type_expr(ty) {
        return Some(PayTy::Int(t));
    }
    if let TypeExpr::Named(n) = ty {
        if structs.contains_key(n) {
            let leaves = flatten_struct_fields(n, structs)?.into_iter().map(|(path, kind)| match kind {
                LeafFieldKind::Scalar { ty, lo, hi, .. } => (ty.bounds() == (lo, hi)).then_some((path, ty)),
                _ => None,
            });
            return Some(PayTy::Struct(n.clone(), leaves.collect::<Option<_>>()?));
        }
    }
    enum_schema(ty, enums, structs, open).map(|s| PayTy::Enum(Box::new(s)))
}

/// `open` contains the enums that this one is in, because an enum cannot contain itself.
fn enum_schema(
    ty: &TypeExpr,
    enums: &BTreeMap<String, &EnumDecl>,
    structs: &BTreeMap<String, &StructDecl>,
    open: &mut Vec<String>,
) -> Option<EnumSchema> {
    match ty {
        TypeExpr::Generic { name, args } if name == "Option" && args.len() == 1 => {
            Some(EnumSchema::option(pay_ty(&args[0], enums, structs, open)?))
        }
        TypeExpr::Generic { name, args } if name == "Result" && args.len() == 2 => {
            let t = pay_ty(&args[0], enums, structs, open)?;
            Some(EnumSchema::result(t, pay_ty(&args[1], enums, structs, open)?))
        }
        TypeExpr::Named(n) => {
            let ed = enums.get(n)?;
            if !ed.type_params.is_empty() || ed.variants.is_empty() || open.contains(n) {
                return None;
            }
            open.push(n.clone());
            let vs = ed.variants.iter().map(|v| {
                let pays = v.payloads.iter().map(|p| pay_ty(p, enums, structs, open)).collect::<Option<_>>()?;
                Some((v.name.clone(), pays))
            });
            let vs = vs.collect::<Option<_>>();
            open.pop();
            Some(EnumSchema::new(ed.name.clone(), &ed.name, vs?))
        }
        _ => None,
    }
}

pub(super) fn resolve_enum_schema(
    ty: &TypeExpr,
    enums: &BTreeMap<String, &EnumDecl>,
    structs: &BTreeMap<String, &StructDecl>,
) -> Option<EnumSchema> {
    enum_schema(ty, enums, structs, &mut Vec::new())
}

pub(super) fn is_enum_ctor_callee(callee: &str, enums: &BTreeMap<String, &EnumDecl>) -> bool {
    if matches!(
        callee,
        "Some" | "Option::Some" | "Ok" | "Result::Ok" | "Err" | "Result::Err"
    ) {
        return true;
    }
    if let Some((ename, vname)) = callee.split_once("::") {
        if let Some(ed) = enums.get(ename) {
            return ed.variants.iter().any(|v| v.name == vname);
        }
    }
    false
}

/// The names of the fields, old values and new values in a formula contain `__` (`p.x` is
/// `p__f_x`). A name from the program must not be equal to one of them.
pub(super) fn check_plain_name(name: &str) -> Result<(), String> {
    if name.contains("__") {
        return Err(format!("the name `{name}` contains `__`, which the prover keeps for its own names"));
    }
    Ok(())
}

/// As [`check_plain_name`], for a parameter of a verified function. `result` is the value that the
/// function returns.
pub(super) fn check_fn_param_name(name: &str) -> Result<(), String> {
    if name == "result" {
        return Err("a parameter of a verified function cannot have the name `result`".to_string());
    }
    check_plain_name(name)
}

/// The name that a variable has while an assignment puts new values in several variables together.
pub(super) fn new_value_var(var: &str) -> String {
    format!("__new_{var}")
}

/// What is always true for the leaf fields of a struct value in `var`.
pub(super) fn struct_domain_axioms(var: &str, leaves: &[(Vec<String>, LeafFieldKind)]) -> Vec<Formula> {
    let mut out = Vec::new();
    for (path, kind) in leaves {
        let fv = struct_path_var(var, path);
        match kind {
            LeafFieldKind::Scalar { ty, .. } => {
                let (lo, hi) = ty.bounds();
                out.push(Formula::Ge(Term::var(&fv), Term::big(lo)));
                out.push(Formula::Le(Term::var(&fv), Term::big(hi)));
            }
            LeafFieldKind::Slice { .. } => {
                out.push(Formula::Ge(Term::Len(fv.clone()), Term::int(0)));
                out.push(Formula::Le(Term::Len(fv), Term::int(U64_MAX)));
            }
            LeafFieldKind::Array { len, .. } => {
                out.push(Formula::Eq(Term::Len(fv), Term::int(*len as i128)));
            }
        }
    }
    out
}

/// Rename the variable of each leaf field from `from` to `to`.
pub(super) fn subst_struct_var_to_var(
    mut f: Formula,
    from: &str,
    to: &str,
    leaves: &[(Vec<String>, LeafFieldKind)],
) -> Formula {
    for (path, kind) in leaves {
        let (from, to) = (struct_path_var(from, path), struct_path_var(to, path));
        f = match kind {
            LeafFieldKind::Scalar { .. } => f.subst(&from, &Term::var(to)),
            LeafFieldKind::Slice { .. } | LeafFieldKind::Array { .. } => f.subst_slice(&from, &to),
        };
    }
    f
}

pub(super) fn struct_field_var(var: &str, field: &str) -> String {
    format!("{var}__f_{field}")
}

pub(super) fn struct_path_var(root: &str, path: &[String]) -> String {
    let mut s = root.to_string();
    for f in path {
        s.push_str("__f_");
        s.push_str(f);
    }
    s
}

pub(super) fn old_struct_path_var(root: &str, path: &[String]) -> String {
    format!("__old_{}", struct_path_var(root, path))
}

#[derive(Debug, Clone)]
pub(super) enum LeafFieldKind {
    Scalar {
        ty: IntType,
        lo: BigInt,
        hi: BigInt,
        is_unsigned: bool,
    },
    Slice {
        elem_ty: IntType,
        elem_bounds: (BigInt, BigInt),
    },
    Array {
        len: usize,
        elem_ty: IntType,
        elem_bounds: (BigInt, BigInt),
    },
}

#[derive(Debug, Clone)]
pub(super) enum ResolvedFieldKind {
    Scalar(IntType),
    Slice,
    Array,
    Struct(String),
}

fn flatten_struct_fields_inner(
    st_name: &str,
    structs: &BTreeMap<String, &StructDecl>,
    prefix: &mut Vec<String>,
    visiting: &mut BTreeSet<String>,
    out: &mut Vec<(Vec<String>, LeafFieldKind)>,
) -> Option<()> {
    let sd = structs.get(st_name)?;
    if sd.fields.is_empty() || !sd.type_params.is_empty() {
        return None;
    }
    if !visiting.insert(st_name.to_string()) {
        return None;
    }
    for (fname, fty, _) in &sd.fields {
        check_plain_name(fname).ok()?;
        prefix.push(fname.clone());
        match fty {
            TypeExpr::Named(n) => {
                if let Some(it) = IntType::from_type_expr(fty) {
                    let (lo, hi) = it.bounds();
                    out.push((
                        prefix.clone(),
                        LeafFieldKind::Scalar {
                            ty: it,
                            lo,
                            hi,
                            is_unsigned: !it.is_signed(),
                        },
                    ));
                } else if structs.contains_key(n) {
                    flatten_struct_fields_inner(n, structs, prefix, visiting, out)?;
                } else {
                    prefix.pop();
                    visiting.remove(st_name);
                    return None;
                }
            }
            TypeExpr::Refined { base, lo, hi, inclusive } => {
                let it = IntType::from_type_expr(&TypeExpr::Named(base.clone()))?;
                let (blo, bhi) = it.bounds();
                let hi_inc = if *inclusive { *hi } else { hi.saturating_sub(1) };
                let lo_b = BigInt::from_u64(*lo);
                let hi_b = BigInt::from_u64(hi_inc);
                if lo_b < blo || hi_b > bhi || lo_b > hi_b {
                    prefix.pop();
                    visiting.remove(st_name);
                    return None;
                }
                out.push((
                    prefix.clone(),
                    LeafFieldKind::Scalar {
                        ty: it,
                        lo: lo_b,
                        hi: hi_b,
                        is_unsigned: !it.is_signed(),
                    },
                ));
            }
            TypeExpr::Buf(elem) | TypeExpr::Slice(elem) => {
                let elem_ty = IntType::from_type_expr(elem)?;
                let elem_bounds = elem_type_bounds(elem)?;
                out.push((prefix.clone(), LeafFieldKind::Slice { elem_ty, elem_bounds }));
            }
            TypeExpr::Array(elem, len) => {
                let elem_ty = IntType::from_type_expr(elem)?;
                let elem_bounds = elem_type_bounds(elem)?;
                out.push((
                    prefix.clone(),
                    LeafFieldKind::Array { len: *len, elem_ty, elem_bounds },
                ));
            }
            _ => {
                prefix.pop();
                visiting.remove(st_name);
                return None;
            }
        }
        prefix.pop();
    }
    visiting.remove(st_name);
    Some(())
}

/// Flatten `st_name` (including `linear struct`s holding `Buf<T>`/`Slice<T>`/`[N]T` and nested
/// structs) into all leaf scalar and slice/buffer/array fields. Returns `None` if any field has
/// an unsupported type (e.g. float, enum, Box, FnPtr) or if the struct definition is cyclic/empty.
pub(super) fn flatten_struct_fields(
    st_name: &str,
    structs: &BTreeMap<String, &StructDecl>,
) -> Option<Vec<(Vec<String>, LeafFieldKind)>> {
    let mut out = Vec::new();
    let mut prefix = Vec::new();
    let mut visiting = BTreeSet::new();
    flatten_struct_fields_inner(st_name, structs, &mut prefix, &mut visiting, &mut out)?;
    if out.is_empty() {
        return None;
    }
    Some(out)
}

/// Resolve a field path (e.g. `["a"]`, `["inner", "a"]`, `["buf"]`) starting from struct `st_name`.
pub(super) fn resolve_field_path_type(
    st_name: &str,
    path: &[String],
    structs: &BTreeMap<String, &StructDecl>,
) -> Option<ResolvedFieldKind> {
    if path.is_empty() {
        return Some(ResolvedFieldKind::Struct(st_name.to_string()));
    }
    let mut cur_st = st_name.to_string();
    for (idx, seg) in path.iter().enumerate() {
        let sd = structs.get(&cur_st)?;
        let (_, fty, _) = sd.fields.iter().find(|(n, _, _)| n == seg)?;
        let is_last = idx + 1 == path.len();
        match fty {
            TypeExpr::Named(n) if structs.contains_key(n) => {
                if is_last {
                    return Some(ResolvedFieldKind::Struct(n.clone()));
                }
                cur_st = n.clone();
            }
            TypeExpr::Named(_) | TypeExpr::Refined { .. } => {
                if !is_last {
                    return None;
                }
                return Some(ResolvedFieldKind::Scalar(IntType::from_type_expr(fty)?));
            }
            TypeExpr::Buf(elem) | TypeExpr::Slice(elem) => {
                if !is_last {
                    return None;
                }
                let _ = IntType::from_type_expr(elem)?;
                let _ = elem_type_bounds(elem)?;
                return Some(ResolvedFieldKind::Slice);
            }
            TypeExpr::Array(elem, _) => {
                if !is_last {
                    return None;
                }
                let _ = IntType::from_type_expr(elem)?;
                let _ = elem_type_bounds(elem)?;
                return Some(ResolvedFieldKind::Array);
            }
            _ => return None,
        }
    }
    None
}

/// Extract a `(root_var, field_path)` chain from `Var(x)` or `Field(Field(Var(x), a), b)`.
pub(super) fn extract_field_path(expr: &Expr) -> Option<(String, Vec<String>)> {
    match &expr.kind {
        ExprKind::Var(n) => Some((n.clone(), Vec::new())),
        ExprKind::Field { base, field } => {
            let (root, mut path) = extract_field_path(base)?;
            path.push(field.clone());
            Some((root, path))
        }
        _ => None,
    }
}

impl<'a> VcgContext<'a> {
    /// Resolve `expr` (e.g. `p`, `o.inner`) to `(prefix_var, struct_type_name)` if it denotes a struct.
    pub(super) fn resolve_struct_expr(&self, expr: &Expr) -> Option<(String, String)> {
        let (root, path) = extract_field_path(expr)?;
        let root_st = self.var_struct_tys.get(&root)?;
        if path.is_empty() {
            return Some((root, root_st.clone()));
        }
        match resolve_field_path_type(root_st, &path, &self.structs)? {
            ResolvedFieldKind::Struct(sub_st) => Some((struct_path_var(&root, &path), sub_st)),
            _ => None,
        }
    }

    /// Resolve a slice/buf/array expression in the current context, supporting:
    /// - bare variables `b`, `b.as_slice()`, `b.slice()`
    /// - struct buffer/slice/array fields `s.buf`, `s.buf.as_slice()`, `s.inner.buf`
    /// - entry snapshots `old(b)`, `old(b).as_slice()`, `old(s.buf)`, `old(s.buf.as_slice())`
    pub(super) fn extract_slice_var(&self, expr: &Expr) -> Option<String> {
        match &expr.kind {
            ExprKind::Var(n) => {
                if self.var_struct_tys.contains_key(n) {
                    None
                } else {
                    Some(n.clone())
                }
            }
            ExprKind::MethodCall { receiver, method, args, .. }
                if (method == "as_slice" || method == "slice") && args.is_empty() =>
            {
                self.extract_slice_var(receiver)
            }
            ExprKind::Field { .. } => {
                let (root, path) = extract_field_path(expr)?;
                let st = self.var_struct_tys.get(&root)?;
                match resolve_field_path_type(st, &path, &self.structs)? {
                    ResolvedFieldKind::Slice | ResolvedFieldKind::Array => {
                        Some(struct_path_var(&root, &path))
                    }
                    _ => None,
                }
            }
            ExprKind::Call { callee, args, .. } if callee == "old" && args.len() == 1 => {
                self.extract_old_slice_var(&args[0].expr)
            }
            _ => None,
        }
    }

    pub(super) fn extract_old_slice_var(&self, inner: &Expr) -> Option<String> {
        match &inner.kind {
            ExprKind::Var(n) => {
                if self.var_struct_tys.contains_key(n) {
                    None
                } else {
                    Some(old_slice_name(n))
                }
            }
            ExprKind::MethodCall { receiver, method, args, .. }
                if (method == "as_slice" || method == "slice") && args.is_empty() =>
            {
                self.extract_old_slice_var(receiver)
            }
            ExprKind::Field { .. } => {
                let (root, path) = extract_field_path(inner)?;
                let st = self.var_struct_tys.get(&root)?;
                match resolve_field_path_type(st, &path, &self.structs)? {
                    ResolvedFieldKind::Slice | ResolvedFieldKind::Array => {
                        Some(old_struct_path_var(&root, &path))
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }
}

fn validate_scalar_int_name(n: &str) -> Result<(), String> {
    if matches!(
        n,
        "bool" | "u8" | "u16" | "u32" | "u64" | "u128" | "usize" | "i8" | "i16" | "i32" | "i64" | "i128" | "isize"
    ) {
        Ok(())
    } else {
        Err(format!(
            "unsupported type `{n}` in verified code/theorem (allowed scalars: bool, u8..u128, usize, i8..i128, isize)"
        ))
    }
}

fn validate_scalar_int_type(ty: &TypeExpr, type_params: &[String]) -> Result<(), String> {
    match ty {
        TypeExpr::Named(n) if type_params.iter().any(|tp| tp == n) => Ok(()),
        TypeExpr::Named(n) => validate_scalar_int_name(n),
        TypeExpr::Refined { base, .. } => validate_scalar_int_name(base),
        other => Err(format!(
            "unsupported type `{}` in verified code/theorem (allowed scalars: bool, u8..u128, usize, i8..i128, isize)",
            format_type_expr(other)
        )),
    }
}

pub(super) fn validate_verified_type(
    ty: &TypeExpr,
    structs: &BTreeMap<String, &StructDecl>,
    enums: &BTreeMap<String, &EnumDecl>,
    type_params: &[String],
    allow_structs: bool,
    allow_void: bool,
    allow_simd: bool,
) -> Result<(), String> {
    match ty {
        TypeExpr::Named(n) if allow_void && matches!(n.as_str(), "void" | "()" | "unit") => Ok(()),
        TypeExpr::Named(n) if type_params.iter().any(|tp| tp == n) => Ok(()),
        TypeExpr::Named(n)
            if allow_simd && matches!(n.as_str(), "u8x16" | "u8x32" | "u8x64" | "u8xN") =>
        {
            Ok(())
        }
        TypeExpr::Named(n)
            if matches!(
                n.as_str(),
                "bool" | "u8" | "u16" | "u32" | "u64" | "u128" | "usize" | "i8" | "i16" | "i32" | "i64" | "i128" | "isize"
            ) =>
        {
            Ok(())
        }
        TypeExpr::Named(n) if allow_structs && structs.contains_key(n) => {
            if flatten_struct_fields(n, structs).is_some() {
                Ok(())
            } else {
                Err(format!(
                    "struct `{n}` has unsupported fields in verified code (allowed: integers/bool, `Buf<T>`, `Slice<T>`, `[N]T`, and nested structs thereof)"
                ))
            }
        }
        TypeExpr::Named(n) if allow_structs && enums.contains_key(n) => {
            if resolve_enum_schema(ty, enums, structs).is_some() {
                Ok(())
            } else {
                Err(format!(
                    "enum `{n}` is not supported in verified code: a variant can contain integers, `bool`, structs of these, and enums of these"
                ))
            }
        }
        TypeExpr::Generic { name, args } if allow_structs && (name == "Option" || name == "Result") => {
            if resolve_enum_schema(ty, enums, structs).is_some() {
                Ok(())
            } else {
                Err(format!(
                    "unsupported generic enum `{}` in verified code (it can contain integers, `bool`, structs of these, and enums of these)",
                    format_type_expr(&TypeExpr::Generic { name: name.clone(), args: args.clone() })
                ))
            }
        }
        TypeExpr::Refined { base, .. } => validate_scalar_int_name(base),
        TypeExpr::Slice(elem) | TypeExpr::Buf(elem) | TypeExpr::Array(elem, _) => {
            validate_scalar_int_type(elem, type_params)
        }
        other => Err(format!(
            "unsupported type `{}` in verified code/theorem",
            format_type_expr(other)
        )),
    }
}

/// The name of the struct that a function returns.
pub(super) fn struct_ret_name<'t>(
    ret_ty: &'t TypeExpr,
    structs: &BTreeMap<String, &StructDecl>,
) -> Option<&'t str> {
    match ret_ty {
        TypeExpr::Named(n) if flatten_struct_fields(n, structs).is_some() => Some(n),
        _ => None,
    }
}

/// The leaves of a returned struct or array. An array is one leaf with an empty path.
pub(super) fn ret_leaves(
    ret_ty: &TypeExpr,
    structs: &BTreeMap<String, &StructDecl>,
) -> Option<Vec<(Vec<String>, LeafFieldKind)>> {
    match ret_ty {
        TypeExpr::Named(st) => flatten_struct_fields(st, structs),
        TypeExpr::Array(elem, len) => {
            let (elem_ty, elem_bounds) = (IntType::from_type_expr(elem)?, elem_type_bounds(elem)?);
            Some(vec![(Vec::new(), LeafFieldKind::Array { len: *len, elem_ty, elem_bounds })])
        }
        _ => None,
    }
}

/// The struct type of `let name: ty = init`, if it has one. `vars` has the structs that are known.
pub(super) fn let_struct_ty(
    ty: &Option<TypeExpr>,
    init: &Expr,
    structs: &BTreeMap<String, &StructDecl>,
    fns: &BTreeMap<String, &FnDecl>,
    methods: &BTreeMap<(String, String), &FnDecl>,
    vars: &BTreeMap<String, String>,
) -> Option<String> {
    if let Some(TypeExpr::Named(st)) = ty {
        if structs.contains_key(st) {
            return Some(st.clone());
        }
    }
    match &init.kind {
        ExprKind::StructLit { name, .. } => structs.contains_key(name).then(|| name.clone()),
        ExprKind::Var(src) => vars.get(src).cloned(),
        ExprKind::Call { callee, .. } => struct_ret_name(&fns.get(callee)?.ret_ty, structs).map(str::to_string),
        ExprKind::MethodCall { receiver, method, .. } => {
            let (root, path) = extract_field_path(receiver)?;
            let ResolvedFieldKind::Struct(st) = resolve_field_path_type(vars.get(&root)?, &path, structs)? else {
                return None;
            };
            struct_ret_name(&methods.get(&(st, method.clone()))?.ret_ty, structs).map(str::to_string)
        }
        _ => None,
    }
}

pub(super) fn validate_verified_return_type(
    ty: &TypeExpr,
    structs: &BTreeMap<String, &StructDecl>,
    enums: &BTreeMap<String, &EnumDecl>,
    type_params: &[String],
) -> Result<(), String> {
    match ty {
        TypeExpr::Named(n) if matches!(n.as_str(), "void" | "()" | "unit") => Ok(()),
        TypeExpr::Named(n) if type_params.iter().any(|tp| tp == n) => Ok(()),
        TypeExpr::Named(n)
            if matches!(
                n.as_str(),
                "bool" | "u8" | "u16" | "u32" | "u64" | "u128" | "usize" | "i8" | "i16" | "i32" | "i64" | "i128" | "isize"
            ) =>
        {
            Ok(())
        }
        TypeExpr::Named(n) if structs.contains_key(n) => {
            if flatten_struct_fields(n, structs).is_some() {
                Ok(())
            } else {
                Err(format!("struct `{n}` has unsupported fields in verified code"))
            }
        }
        TypeExpr::Named(n) if enums.contains_key(n) => {
            if resolve_enum_schema(ty, enums, structs).is_some() {
                Ok(())
            } else {
                Err(format!(
                    "enum `{n}` is not supported in verified code: a variant can contain integers, `bool`, structs of these, and enums of these"
                ))
            }
        }
        TypeExpr::Generic { name, args } if name == "Option" || name == "Result" => {
            if resolve_enum_schema(ty, enums, structs).is_some() {
                Ok(())
            } else {
                Err(format!(
                    "unsupported generic enum `{}` in verified code (it can contain integers, `bool`, structs of these, and enums of these)",
                    format_type_expr(&TypeExpr::Generic { name: name.clone(), args: args.clone() })
                ))
            }
        }
        TypeExpr::Refined { base, .. } => validate_scalar_int_name(base),
        TypeExpr::Buf(elem) => validate_scalar_int_type(elem, type_params),
        TypeExpr::Array(elem, _) => validate_scalar_int_type(elem, &[]),
        other => Err(format!(
            "unsupported return type `{}` in verified code (allowed: void, scalar integers/bool, scalar-payload enums, structs, `Buf<T>`, `[N]T`, or type parameter)",
            format_type_expr(other)
        )),
    }
}

pub(super) fn validate_local_types_block(
    blk: &Block,
    structs: &BTreeMap<String, &StructDecl>,
    enums: &BTreeMap<String, &EnumDecl>,
    type_params: &[String],
) -> Result<(), (Span, String)> {
    for s in &blk.stmts {
        match s {
            Stmt::Let { ty: Some(te), init, span, .. } => {
                validate_verified_type(te, structs, enums, type_params, true, false, true)
                    .map_err(|m| (*span, m))?;
                validate_local_types_expr(init, structs, enums, type_params)?;
            }
            Stmt::Let { ty: None, init, .. } => {
                validate_local_types_expr(init, structs, enums, type_params)?;
            }
            Stmt::While { body, .. } | Stmt::ForRange { body, .. } | Stmt::Provide { body, .. } => {
                validate_local_types_block(body, structs, enums, type_params)?;
            }
            Stmt::If { then_blk, else_blk, .. } | Stmt::IfLet { then_blk, else_blk, .. } => {
                validate_local_types_block(then_blk, structs, enums, type_params)?;
                if let Some(eb) = else_blk {
                    validate_local_types_block(eb, structs, enums, type_params)?;
                }
            }
            Stmt::Expr { expr, .. } => validate_local_types_expr(expr, structs, enums, type_params)?,
            Stmt::Return { value: Some(v), .. } => validate_local_types_expr(v, structs, enums, type_params)?,
            Stmt::Assign { value, .. } => validate_local_types_expr(value, structs, enums, type_params)?,
            _ => {}
        }
    }
    if let Some(tail) = &blk.tail {
        validate_local_types_expr(tail, structs, enums, type_params)?;
    }
    Ok(())
}

fn validate_local_types_expr(
    expr: &Expr,
    structs: &BTreeMap<String, &StructDecl>,
    enums: &BTreeMap<String, &EnumDecl>,
    type_params: &[String],
) -> Result<(), (Span, String)> {
    match &expr.kind {
        ExprKind::If { then_blk, else_blk, .. } | ExprKind::IfLet { then_blk, else_blk, .. } => {
            validate_local_types_block(then_blk, structs, enums, type_params)?;
            if let Some(eb) = else_blk {
                validate_local_types_block(eb, structs, enums, type_params)?;
            }
            Ok(())
        }
        ExprKind::Match { arms, .. } => {
            for arm in arms {
                validate_local_types_expr(&arm.body, structs, enums, type_params)?;
            }
            Ok(())
        }
        ExprKind::Block(inner) => validate_local_types_block(inner, structs, enums, type_params),
        _ => Ok(()),
    }
}

pub(super) fn param_domain_info_with_types(
    ty: &TypeExpr,
    structs: &BTreeMap<String, &StructDecl>,
    enums: &BTreeMap<String, &EnumDecl>,
    type_params: &[String],
) -> (ParamKind, Option<(BigInt, BigInt)>) {
    if let TypeExpr::Named(n) = ty {
        if type_params.iter().any(|tp| tp == n) {
            return (ParamKind::TypeParam(n.clone()), None);
        }
        if structs.contains_key(n) {
            return (ParamKind::Struct(n.clone()), None);
        }
    }
    if let Some(schema) = resolve_enum_schema(ty, enums, structs) {
        return (ParamKind::Enum(schema), None);
    }
    param_domain_info(ty)
}

pub(super) fn param_domain_info(ty: &TypeExpr) -> (ParamKind, Option<(BigInt, BigInt)>) {
    match ty {
        TypeExpr::Named(n) => {
            if let Some(it) = IntType::from_type_expr(ty) {
                let (lo, hi) = it.bounds();
                (ParamKind::Scalar { lo, hi, is_unsigned: !it.is_signed() }, None)
            } else {
                let _ = n;
                (
                    ParamKind::Scalar {
                        lo: BigInt::from_i128(I64_MIN),
                        hi: BigInt::from_i128(U64_MAX),
                        is_unsigned: false,
                    },
                    None,
                )
            }
        }
        TypeExpr::Refined { lo, hi, inclusive, .. } => {
            let hi_inc = if *inclusive { *hi } else { hi.saturating_sub(1) };
            (
                ParamKind::Scalar {
                    lo: BigInt::from_u64(*lo),
                    hi: BigInt::from_u64(hi_inc),
                    is_unsigned: true,
                },
                None,
            )
        }
        TypeExpr::Slice(elem) | TypeExpr::Buf(elem) => (ParamKind::Slice, elem_type_bounds(elem)),
        TypeExpr::Box(_) | TypeExpr::Generic { .. } => (
            ParamKind::Scalar {
                lo: BigInt::from_i128(I64_MIN),
                hi: BigInt::from_i128(U64_MAX),
                is_unsigned: false,
            },
            None,
        ),
        TypeExpr::Array(elem, len) => (ParamKind::Array(*len), elem_type_bounds(elem)),
        TypeExpr::FnPtr { .. } => (
            ParamKind::Scalar { lo: BigInt::zero(), hi: BigInt::from_i128(U64_MAX), is_unsigned: true },
            None,
        ),
    }
}

pub(super) fn elem_type_bounds(ty: &TypeExpr) -> Option<(BigInt, BigInt)> {
    match ty {
        TypeExpr::Named(_) => IntType::from_type_expr(ty).map(IntType::bounds),
        TypeExpr::Refined { lo, hi, inclusive, .. } => {
            let hi_inc = if *inclusive { *hi } else { hi.saturating_sub(1) };
            Some((BigInt::from_u64(*lo), BigInt::from_u64(hi_inc)))
        }
        _ => None,
    }
}

pub(super) fn format_type_expr(ty: &TypeExpr) -> String {
    match ty {
        TypeExpr::Named(n) => n.clone(),
        TypeExpr::Slice(inner) => format!("Slice<{}>", format_type_expr(inner)),
        TypeExpr::Buf(inner) => format!("Buf<{}>", format_type_expr(inner)),
        TypeExpr::Box(inner) => format!("Box<{}>", format_type_expr(inner)),
        TypeExpr::Generic { name, args } => {
            let ps: Vec<String> = args.iter().map(format_type_expr).collect();
            format!("{name}<{}>", ps.join(", "))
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

pub fn format_method_signature(type_name: &str, f: &FnDecl) -> String {
    let params: Vec<String> = f
        .params
        .iter()
        .map(|p| {
            let m = match p.mode {
                ParamMode::Borrow => "",
                ParamMode::Inout => "inout ",
                ParamMode::Move => "move ",
            };
            format!("{m}{}: {}", p.name, format_type_expr(&p.ty))
        })
        .collect();
    let ret = format_type_expr(&f.ret_ty);
    if ret == "void" {
        format!("fn {type_name}::{}({})", f.name, params.join(", "))
    } else {
        format!("fn {type_name}::{}({}) -> {ret}", f.name, params.join(", "))
    }
}

pub fn format_fn_signature(f: &FnDecl) -> String {
    let params: Vec<String> = f
        .params
        .iter()
        .map(|p| {
            let m = match p.mode {
                ParamMode::Borrow => "",
                ParamMode::Inout => "inout ",
                ParamMode::Move => "move ",
            };
            format!("{m}{}: {}", p.name, format_type_expr(&p.ty))
        })
        .collect();
    let ret = format_type_expr(&f.ret_ty);
    if ret == "void" {
        format!("fn {}({})", f.name, params.join(", "))
    } else {
        format!("fn {}({}) -> {ret}", f.name, params.join(", "))
    }
}

pub fn format_theorem_signature(t: &TheoremDecl) -> String {
    let kw = if t.is_lemma { "lemma" } else { "theorem" };
    let params: Vec<String> = t
        .params
        .iter()
        .map(|p| format!("{}: {}", p.name, format_type_expr(&p.ty)))
        .collect();
    format!("{kw} {}({})", t.name, params.join(", "))
}

/// Extract display strings for `requires`, `ensures`, and loops (used for both live runs and cache hits).
#[allow(clippy::too_many_arguments)]
pub(crate) fn summarize_fn_contracts(
    f: &FnDecl,
    verified_specs: &BTreeMap<String, SpecKind>,
    structs: &BTreeMap<String, &StructDecl>,
    enums: &BTreeMap<String, &EnumDecl>,
    methods: &BTreeMap<(String, String), &FnDecl>,
    consts: &BTreeMap<String, ConstVal>,
    theorems: &BTreeMap<String, VerifiedTheorem>,
) -> (Vec<String>, Vec<String>, Vec<LoopCertSummary>) {
    let mut ctx = make_base_ctx_full(
        &f.params,
        &f.type_params,
        verified_specs,
        BTreeMap::new(),
        structs.clone(),
        enums.clone(),
        methods.clone(),
        consts,
        theorems,
    );
    ctx.fn_ret_int_ty = IntType::from_type_expr(&f.ret_ty);
    ctx.fn_ret_is_type_param = matches!(&f.ret_ty, TypeExpr::Named(n) if f.type_params.iter().any(|tp| tp == n));
    if let Some(es) = resolve_enum_schema(&f.ret_ty, enums, structs) {
        ctx.register_enum_slot_tys("result", &es);
        ctx.fn_ret_enum_ty = Some(es);
    } else if ret_leaves(&f.ret_ty, structs).is_some() {
        ctx.register_ret_leaves("result", &f.ret_ty);
    } else if let TypeExpr::Buf(elem) = &f.ret_ty {
        if let Some(et) = IntType::from_type_expr(elem) {
            ctx.fn_ret_buf_elem_ty = Some(et);
            ctx.arr_elem_int_tys.insert("result".to_string(), et);
            ctx.arr_bounds.insert("result".to_string(), et.bounds());
        } else if matches!(elem.as_ref(), TypeExpr::Named(n) if f.type_params.iter().any(|tp| tp == n)) {
            ctx.fn_ret_is_opaque_buf = true;
            ctx.opaque_buf_vars.insert("result".to_string());
        }
    }
    let reqs = f
        .requires
        .iter()
        .map(|e| ctx.lift_formula(e).map(|x| x.to_string()).unwrap_or_else(|_| format!("{e:?}")))
        .collect();
    let enss = f
        .ensures
        .iter()
        .map(|e| ctx.lift_formula(e).map(|x| x.to_string()).unwrap_or_else(|_| format!("{e:?}")))
        .collect();
    let mut loops = Vec::new();
    collect_loop_summaries(&ctx, &f.body, &mut loops);
    (reqs, enss, loops)
}

#[allow(dead_code)]
pub(crate) fn summarize_theorem_contracts(
    t: &TheoremDecl,
    verified_specs: &BTreeMap<String, SpecKind>,
    consts: &BTreeMap<String, ConstVal>,
    theorems: &BTreeMap<String, VerifiedTheorem>,
) -> (Vec<String>, Vec<String>) {
    let ctx = make_base_ctx(&t.params, verified_specs, BTreeMap::new(), consts, theorems);
    let reqs = t
        .requires
        .iter()
        .map(|e| ctx.lift_formula(e).map(|x| x.to_string()).unwrap_or_else(|_| format!("{e:?}")))
        .collect();
    let enss = t
        .ensures
        .iter()
        .map(|e| ctx.lift_formula(e).map(|x| x.to_string()).unwrap_or_else(|_| format!("{e:?}")))
        .collect();
    (reqs, enss)
}

fn collect_loop_summaries(ctx: &VcgContext<'_>, blk: &Block, out: &mut Vec<LoopCertSummary>) {
    for s in &blk.stmts {
        match s {
            Stmt::While { invariants, decreases, body, .. } => {
                let invs = invariants
                    .iter()
                    .map(|e| ctx.lift_formula(e).map(|x| x.to_string()).unwrap_or_else(|_| format!("{e:?}")))
                    .collect();
                let dec = decreases
                    .as_ref()
                    .map(|e| ctx.lift_term(e).map(|x| x.to_string()).unwrap_or_else(|_| format!("{e:?}")))
                    .unwrap_or_else(|| "<missing>".to_string());
                out.push(LoopCertSummary { invariants: invs, decreases: dec });
                collect_loop_summaries(ctx, body, out);
            }
            Stmt::If { then_blk, else_blk, .. } => {
                collect_loop_summaries(ctx, then_blk, out);
                if let Some(eb) = else_blk {
                    collect_loop_summaries(ctx, eb, out);
                }
            }
            Stmt::ForRange { var, hi, invariants, body, .. } => {
                let invs = invariants
                    .iter()
                    .map(|e| ctx.lift_formula(e).map(|x| x.to_string()).unwrap_or_else(|_| format!("{e:?}")))
                    .collect();
                let dec = ctx
                    .lift_term(hi)
                    .map(|ht| Term::sub(ht, Term::var(var)).to_string())
                    .unwrap_or_else(|_| "<range>".to_string());
                out.push(LoopCertSummary { invariants: invs, decreases: dec });
                collect_loop_summaries(ctx, body, out);
            }
            Stmt::Provide { body, .. } => {
                collect_loop_summaries(ctx, body, out);
            }
            _ => {}
        }
    }
}

pub(super) fn old_slice_name(arr: &str) -> String {
    format!("__old_{arr}")
}

pub(super) fn old_var_name(v: &str) -> String {
    format!("__old_{v}")
}

pub(super) fn extract_old_var(expr: &Expr) -> Option<&str> {
    if let ExprKind::Call { callee, args, .. } = &expr.kind {
        if callee == "old" && args.len() == 1 {
            if let ExprKind::Var(n) = &args[0].expr.kind {
                return Some(n.as_str());
            }
        }
    }
    None
}

pub(super) fn expr_contains_old(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Call { callee, args, .. } => {
            callee == "old" || args.iter().any(|a| expr_contains_old(&a.expr))
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            expr_contains_old(receiver) || args.iter().any(|a| expr_contains_old(&a.expr))
        }
        ExprKind::Binary { lhs, rhs, .. } => expr_contains_old(lhs) || expr_contains_old(rhs),
        ExprKind::Not(e)
        | ExprKind::Neg(e)
        | ExprKind::Deref(e)
        | ExprKind::Try(e)
        | ExprKind::Cast { expr: e, .. }
        | ExprKind::Field { base: e, .. } => expr_contains_old(e),
        ExprKind::Index { base, index } => expr_contains_old(base) || expr_contains_old(index),
        ExprKind::SliceRange { base, lo, hi } => {
            expr_contains_old(base) || expr_contains_old(lo) || expr_contains_old(hi)
        }
        ExprKind::If { cond, then_blk, else_blk } => {
            expr_contains_old(cond)
                || then_blk.tail.as_deref().is_some_and(expr_contains_old)
                || else_blk
                    .as_ref()
                    .and_then(|eb| eb.tail.as_deref())
                    .is_some_and(expr_contains_old)
        }
        ExprKind::IfLet { scrutinee, then_blk, else_blk, .. } => {
            expr_contains_old(scrutinee)
                || then_blk.tail.as_deref().is_some_and(expr_contains_old)
                || else_blk
                    .as_ref()
                    .and_then(|eb| eb.tail.as_deref())
                    .is_some_and(expr_contains_old)
        }
        ExprKind::Match { scrutinee, arms } => {
            expr_contains_old(scrutinee)
                || arms.iter().any(|arm| {
                    arm.guard.as_ref().is_some_and(expr_contains_old)
                        || expr_contains_old(&arm.body)
                })
        }
        ExprKind::StructLit { fields, .. } => fields.iter().any(|(_, fe)| expr_contains_old(fe)),
        ExprKind::EnumLit { payloads, .. } | ExprKind::Tuple(payloads) | ExprKind::ArrayLit(payloads) => {
            payloads.iter().any(expr_contains_old)
        }
        ExprKind::ArrayRepeat { val, .. } => expr_contains_old(val),
        ExprKind::Block(b) => b.tail.as_deref().is_some_and(expr_contains_old),
        ExprKind::Forall { lo, hi, body, .. } | ExprKind::Exists { lo, hi, body, .. } => {
            expr_contains_old(lo) || expr_contains_old(hi) || expr_contains_old(body)
        }
        _ => false,
    }
}

pub(super) fn extract_slice_var(expr: &Expr) -> Option<String> {
    match &expr.kind {
        ExprKind::Var(n) => Some(n.clone()),
        ExprKind::MethodCall { receiver, method, args, .. }
            if (method == "as_slice" || method == "slice") && args.is_empty() =>
        {
            if let ExprKind::Var(n) = &receiver.kind {
                Some(n.clone())
            } else {
                None
            }
        }
        _ => extract_old_var(expr).map(old_slice_name),
    }
}

pub(super) fn is_power_of_two_u64(v: u64) -> bool {
    v > 0 && (v & (v - 1)) == 0
}

/// The goal `post` for a value `t` of type `src` that a call or `pop` stores in a variable of type
/// `dst`: if `dst` does not contain `src`, the value must also fit, because the store converts it.
pub(super) fn conversion_goal(
    src: Option<IntType>,
    dst: Option<IntType>,
    t: &Term,
    post: Formula,
) -> Result<Formula, String> {
    match (src, dst) {
        (Some(src), Some(dst)) if dst.contains(src) => Ok(post),
        (Some(_), Some(dst)) => {
            let [lo, hi] = dst.range_obligations(t);
            Ok(Formula::and(vec![lo, hi, post]))
        }
        (Some(src), None) => {
            Err(format!("cannot determine the integer type of the variable that receives this `{}`", src.as_str()))
        }
        (None, _) => Ok(post),
    }
}
