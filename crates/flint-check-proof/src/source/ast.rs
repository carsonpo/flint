//! Core AST, type, contract, and source-binding IR definitions.

use crate::{BigInt, CmpOp, Formula, Term};
use std::collections::{BTreeMap, BTreeSet};

pub(super) const U64_MAX: i128 = u64::MAX as i128;
const U32_MAX: i128 = u32::MAX as i128;
const U16_MAX: i128 = u16::MAX as i128;
const U8_MAX: i128 = u8::MAX as i128;
const I64_MIN: i128 = i64::MIN as i128;
const I64_MAX: i128 = i64::MAX as i128;
const I32_MIN: i128 = i32::MIN as i128;
const I32_MAX: i128 = i32::MAX as i128;
const I16_MIN: i128 = i16::MIN as i128;
const I16_MAX: i128 = i16::MAX as i128;
const I8_MIN: i128 = i8::MIN as i128;
const I8_MAX: i128 = i8::MAX as i128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum IntTy { Bool, U8, U16, U32, U64, U128, Usize, I8, I16, I32, I64, I128, Isize }

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ConstVal {
    pub(super) ty: IntTy,
    pub(super) val: BigInt,
}

impl IntTy {
    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::Bool => "bool", Self::U8 => "u8", Self::U16 => "u16",
            Self::U32 => "u32", Self::U64 => "u64", Self::U128 => "u128", Self::Usize => "usize",
            Self::I8 => "i8", Self::I16 => "i16", Self::I32 => "i32",
            Self::I64 => "i64", Self::I128 => "i128", Self::Isize => "isize",
        }
    }
    pub(super) fn from_name(s: &str) -> Option<Self> {
        match s {
            "bool" => Some(Self::Bool), "u8" => Some(Self::U8), "u16" => Some(Self::U16),
            "u32" => Some(Self::U32), "u64" => Some(Self::U64), "u128" => Some(Self::U128),
            "usize" => Some(Self::Usize),
            "i8" => Some(Self::I8), "i16" => Some(Self::I16), "i32" => Some(Self::I32),
            "i64" => Some(Self::I64), "i128" => Some(Self::I128), "isize" => Some(Self::Isize),
            _ => None,
        }
    }
    pub(super) fn bounds(self) -> (BigInt, BigInt) {
        match self {
            Self::Bool => (BigInt::zero(), BigInt::one()),
            Self::U8 => (BigInt::zero(), BigInt::from_i128(U8_MAX)),
            Self::U16 => (BigInt::zero(), BigInt::from_i128(U16_MAX)),
            Self::U32 => (BigInt::zero(), BigInt::from_i128(U32_MAX)),
            Self::U64 | Self::Usize => (BigInt::zero(), BigInt::from_i128(U64_MAX)),
            Self::U128 => (BigInt::zero(), BigInt::u128_max()),
            Self::I8 => (BigInt::from_i128(I8_MIN), BigInt::from_i128(I8_MAX)),
            Self::I16 => (BigInt::from_i128(I16_MIN), BigInt::from_i128(I16_MAX)),
            Self::I32 => (BigInt::from_i128(I32_MIN), BigInt::from_i128(I32_MAX)),
            Self::I64 | Self::Isize => (BigInt::from_i128(I64_MIN), BigInt::from_i128(I64_MAX)),
            Self::I128 => (BigInt::i128_min(), BigInt::i128_max()),
        }
    }
    /// Return `true` if every value of `other` is also a value of `self`.
    pub(super) fn contains(self, other: Self) -> bool {
        let ((lo, hi), (olo, ohi)) = (self.bounds(), other.bounds());
        lo <= olo && hi >= ohi
    }
    pub(super) fn contains_range(self, lo: &BigInt, hi: &BigInt) -> bool {
        let (tlo, thi) = self.bounds();
        tlo <= *lo && thi >= *hi
    }
    /// The two obligations that `t` is a value of this type.
    pub(super) fn range_obligations(self, t: &Term) -> [Formula; 2] {
        let (lo, hi) = self.bounds();
        [Formula::Cmp(CmpOp::Ge, t.clone(), Term::Int(lo)), Formula::Cmp(CmpOp::Le, t.clone(), Term::Int(hi))]
    }
    pub(super) fn bits(self) -> u32 {
        match self {
            Self::Bool => 1, Self::U8 | Self::I8 => 8, Self::U16 | Self::I16 => 16,
            Self::U32 | Self::I32 => 32,
            Self::U64 | Self::Usize | Self::I64 | Self::Isize => 64,
            Self::U128 | Self::I128 => 128,
        }
    }
    pub(super) fn is_signed(self) -> bool {
        matches!(self, Self::I8 | Self::I16 | Self::I32 | Self::I64 | Self::I128 | Self::Isize)
    }
}

pub(super) fn parse_buf_ctor_name(callee: &str) -> Option<(IntTy, &'static str)> {
    let (ty_part, method) = callee.split_once("::")?;
    let m = match method {
        "new" => "new",
        "with_cap" => "with_cap",
        _ => return None,
    };
    if let Some(inner) = ty_part.strip_prefix("Buf<").and_then(|s| s.strip_suffix('>')) {
        return Some((IntTy::from_name(inner)?, m));
    }
    let et = match ty_part {
        "BufU8" => IntTy::U8,
        "BufU16" => IntTy::U16,
        "BufU32" => IntTy::U32,
        "BufU64" => IntTy::U64,
        "BufU128" => IntTy::U128,
        "BufUsize" => IntTy::Usize,
        "BufI8" => IntTy::I8,
        "BufI16" => IntTy::I16,
        "BufI32" => IntTy::I32,
        "BufI64" => IntTy::I64,
        "BufI128" => IntTy::I128,
        "BufIsize" => IntTy::Isize,
        "BufBool" => IntTy::Bool,
        _ => return None,
    };
    Some((et, m))
}

pub(super) fn parse_opaque_buf_ctor_name(callee: &str, type_params: &[String]) -> Option<&'static str> {
    let (ty_part, method) = callee.split_once("::")?;
    let m = match method {
        "new" => "new",
        "with_cap" => "with_cap",
        _ => return None,
    };
    let inner = ty_part.strip_prefix("Buf<").and_then(|s| s.strip_suffix('>'))?;
    if type_params.iter().any(|tp| tp == inner) {
        Some(m)
    } else {
        None
    }
}

pub(super) fn is_pow2_u64(v: u64) -> bool { v != 0 && (v & (v - 1)) == 0 }
pub(super) fn struct_field_var(v: &str, f: &str) -> String { format!("{v}__f_{f}") }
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
pub(super) fn enum_tag_var(v: &str) -> String { format!("{v}__tag") }
pub(super) fn enum_payload_var(v: &str, vi: usize, pi: usize) -> String { format!("{v}__v{vi}_p{pi}") }
pub(super) fn old_enum_tag_var(v: &str) -> String { format!("__old_{v}__tag") }

/// A value in a variant of an enum.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum PayTy {
    Int(IntTy),
    /// A struct that contains only numbers, with the path to each one.
    Struct(String, Vec<(Vec<String>, IntTy)>),
    Enum(Box<EnumSchema>),
}

impl PayTy {
    /// `None` for a type that an enum in a proof cannot contain.
    pub(super) fn from_kind(pk: &ParamKind, structs: &BTreeMap<String, ParsedStruct>) -> Option<Self> {
        let int = |ty: IntTy, lo: &BigInt, hi: &BigInt| {
            let (tlo, thi) = ty.bounds();
            (*lo == tlo && *hi == thi).then_some(ty)
        };
        match pk {
            ParamKind::Scalar { ty, lo, hi } => int(*ty, lo, hi).map(Self::Int),
            ParamKind::Enum(s) => Some(Self::Enum(Box::new(s.clone()))),
            ParamKind::Struct(n) => {
                let mut out = Vec::new();
                for (path, kind) in flatten_struct_fields(n, structs)? {
                    let LeafFieldKind::Scalar { ty, lo, hi } = kind else { return None };
                    out.push((path, int(ty, &lo, &hi)?));
                }
                Some(Self::Struct(n.clone(), out))
            }
            _ => None,
        }
    }
    fn name(&self) -> String {
        match self {
            Self::Int(t) => t.as_str().to_string(),
            Self::Struct(n, _) => n.clone(),
            Self::Enum(s) => s.name.clone(),
        }
    }
    /// The numbers that hold this value: the end of the name, the type, and the largest tag.
    fn slots(&self, out: &mut Vec<(String, IntTy, Option<usize>)>, at: &str) {
        match self {
            Self::Int(t) => out.push((at.to_string(), *t, None)),
            Self::Struct(_, leaves) => {
                for (path, t) in leaves { out.push((struct_path_var(at, path), *t, None)); }
            }
            Self::Enum(s) => {
                out.push((enum_tag_var(at), IntTy::U64, Some(s.variants.len() - 1)));
                for (vi, slots) in s.slots.iter().enumerate() {
                    for (end, t, max) in slots { out.push((format!("{at}__v{vi}_{end}"), *t, *max)); }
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
/// in a variant becomes more slots, with the names of a variable `e__v0_p1`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct EnumSchema {
    pub(super) name: String,
    pub(super) base_name: String,
    /// The type of each slot.
    pub(super) variants: Vec<(String, Vec<IntTy>)>,
    /// The values as the program declares them.
    pub(super) pays: Vec<Vec<PayTy>>,
    slots: Vec<Vec<(String, IntTy, Option<usize>)>>,
}

impl EnumSchema {
    pub(super) fn new(name: String, base_name: &str, vs: Vec<(String, Vec<PayTy>)>) -> Self {
        let mut out = Self { name, base_name: base_name.to_string(), variants: vec![], pays: vec![], slots: vec![] };
        for (vn, pays) in vs {
            let mut slots = Vec::new();
            for (pi, p) in pays.iter().enumerate() { p.slots(&mut slots, &format!("p{pi}")); }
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
    /// The name of slot `si` of variant `vi`, for the enum variable `v`.
    pub(super) fn slot_var(&self, v: &str, vi: usize, si: usize) -> String {
        format!("{v}__v{vi}_{}", self.slots[vi][si].0)
    }
    pub(super) fn old_slot_var(&self, v: &str, vi: usize, si: usize) -> String {
        format!("__old_{}", self.slot_var(v, vi, si))
    }
    /// The structs and enums in this enum, as variables.
    pub(super) fn nested_vars(&self, v: &str) -> Vec<(String, &PayTy)> {
        let mut out = Vec::new();
        for (vi, pays) in self.pays.iter().enumerate() {
            for (pi, p) in pays.iter().enumerate() {
                let name = enum_payload_var(v, vi, pi);
                if let PayTy::Enum(s) = p { out.extend(s.nested_vars(&name)); }
                if !matches!(p, PayTy::Int(_)) { out.push((name, p)); }
            }
        }
        out
    }
    /// The facts that make the slots `a` and `b` of variant `vi` equal. The slots of a variant that
    /// a nested enum does not have at this time have no effect.
    pub(super) fn slots_eq(&self, vi: usize, a: &[Term], b: &[Term]) -> Vec<Formula> {
        let eq = |x: &Term, y: &Term| Formula::Cmp(CmpOp::Eq, x.clone(), y.clone());
        let mut out = Vec::new();
        let mut at = 0;
        for p in &self.pays[vi] {
            let end = at + p.width();
            let (x, y) = (&a[at..end], &b[at..end]);
            at = end;
            let PayTy::Enum(s) = p else {
                out.extend(x.iter().zip(y).map(|(x, y)| eq(x, y)));
                continue;
            };
            out.push(eq(&x[0], &y[0]));
            let mut k = 1;
            for (nvi, slots) in s.slots.iter().enumerate() {
                if slots.is_empty() { continue; }
                let (lo, hi) = (k, k + slots.len());
                k = hi;
                out.push(Formula::Implies(
                    Box::new(eq(&x[0], &Term::Int(BigInt::from_i128(nvi as i128)))),
                    Box::new(Formula::and_f(s.slots_eq(nvi, &x[lo..hi], &y[lo..hi]))),
                ));
            }
        }
        out
    }
}

pub(super) fn enum_domain_axioms_for(
    tag_var: &str,
    payload_var: impl Fn(usize, usize) -> String,
    schema: &EnumSchema,
) -> Vec<Formula> {
    let mut out = Vec::new();
    let max_tag = schema.variants.len().saturating_sub(1) as i128;
    out.push(Formula::Cmp(CmpOp::Ge, Term::Var(tag_var.to_string()), Term::Int(BigInt::zero())));
    out.push(Formula::Cmp(CmpOp::Le, Term::Var(tag_var.to_string()), Term::Int(BigInt::from_i128(max_tag))));
    for (vi, (_, ptys)) in schema.variants.iter().enumerate() {
        if ptys.is_empty() { continue; }
        let mut bs = Vec::with_capacity(ptys.len() * 2);
        for (pi, &pit) in ptys.iter().enumerate() {
            let (lo, mut hi) = pit.bounds();
            if let Some(max) = schema.slots[vi][pi].2 { hi = BigInt::from_i128(max as i128); }
            let pv = payload_var(vi, pi);
            bs.push(Formula::Cmp(CmpOp::Ge, Term::Var(pv.clone()), Term::Int(lo)));
            bs.push(Formula::Cmp(CmpOp::Le, Term::Var(pv), Term::Int(hi)));
        }
        out.push(Formula::Implies(
            Box::new(Formula::Cmp(CmpOp::Eq, Term::Var(tag_var.to_string()), Term::Int(BigInt::from_i128(vi as i128)))),
            Box::new(Formula::and_f(bs)),
        ));
    }
    out
}

pub(super) fn enum_domain_axioms(v: &str, schema: &EnumSchema) -> Vec<Formula> {
    enum_domain_axioms_for(&enum_tag_var(v), |vi, pi| schema.slot_var(v, vi, pi), schema)
}

pub(super) fn old_enum_domain_axioms(v: &str, schema: &EnumSchema) -> Vec<Formula> {
    enum_domain_axioms_for(&old_enum_tag_var(v), |vi, pi| schema.old_slot_var(v, vi, pi), schema)
}

pub(super) fn subst_enum_var_to_var(mut f: Formula, dst: &str, src: &str, schema: &EnumSchema) -> Formula {
    f = f.subst(&enum_tag_var(dst), &Term::Var(enum_tag_var(src)));
    for (vi, (_, ptys)) in schema.variants.iter().enumerate() {
        for pi in 0..ptys.len() {
            f = f.subst(&schema.slot_var(dst, vi, pi), &Term::Var(schema.slot_var(src, vi, pi)));
        }
    }
    f
}

pub(super) fn subst_old_enum_to_var(mut f: Formula, var: &str, schema: &EnumSchema) -> Formula {
    f = f.subst(&old_enum_tag_var(var), &Term::Var(enum_tag_var(var)));
    for (vi, (_, ptys)) in schema.variants.iter().enumerate() {
        for pi in 0..ptys.len() {
            f = f.subst(&schema.old_slot_var(var, vi, pi), &Term::Var(schema.slot_var(var, vi, pi)));
        }
    }
    f
}

pub(super) fn subst_enum_var_to_ctor(mut f: Formula, dst: &str, schema: &EnumSchema, vi: usize, payload_terms: &[Term]) -> Formula {
    f = f.subst(&enum_tag_var(dst), &Term::Int(BigInt::from_i128(vi as i128)));
    // All the slots get their new values together, because a payload can read the old ones.
    for pi in 0..payload_terms.len() {
        let slot = schema.slot_var(dst, vi, pi);
        f = f.subst(&slot, &Term::Var(new_value_var(&slot)));
    }
    for (pi, pt) in payload_terms.iter().enumerate() {
        f = f.subst(&new_value_var(&schema.slot_var(dst, vi, pi)), pt);
    }
    f
}

/// The names of the fields, old values and new values in a formula contain `__` (`p.x` is
/// `p__f_x`). A name from the program must not be equal to one of them.
pub(super) fn check_plain_name(name: &str) -> Result<(), String> {
    if name.contains("__") {
        return Err(format!("the name `{name}` contains `__`, which the checker keeps for its own names"));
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
    let cmp = |op, t, n| Formula::Cmp(op, t, Term::Int(n));
    let mut out = Vec::new();
    for (path, kind) in leaves {
        let fv = struct_path_var(var, path);
        match kind {
            LeafFieldKind::Scalar { ty, .. } => {
                let (lo, hi) = ty.bounds();
                out.push(cmp(CmpOp::Ge, Term::Var(fv.clone()), lo));
                out.push(cmp(CmpOp::Le, Term::Var(fv), hi));
            }
            LeafFieldKind::Slice(_) => {
                out.push(cmp(CmpOp::Ge, Term::Len(fv.clone()), BigInt::zero()));
                out.push(cmp(CmpOp::Le, Term::Len(fv), BigInt::from_i128(U64_MAX)));
            }
            LeafFieldKind::Array(n, _) => out.push(cmp(CmpOp::Eq, Term::Len(fv), BigInt::from_i128(*n as i128))),
        }
    }
    out
}

/// Rename the variable of each leaf field from `from` to `to`.
pub(super) fn subst_struct_var_to_var(mut f: Formula, from: &str, to: &str, leaves: &[(Vec<String>, LeafFieldKind)]) -> Formula {
    for (path, kind) in leaves {
        let (from, to) = (struct_path_var(from, path), struct_path_var(to, path));
        f = match kind {
            LeafFieldKind::Scalar { .. } => f.subst(&from, &Term::Var(to)),
            LeafFieldKind::Slice(_) | LeafFieldKind::Array(_, _) => f.subst_slice(&from, &to),
        };
    }
    f
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum RawTy {
    Named(String),
    Refined { base: String, lo: BigInt, hi: BigInt },
    Slice(Box<RawTy>),
    Buf(Box<RawTy>),
    Array(usize, Box<RawTy>),
    Generic { name: String, args: Vec<RawTy> },
    Void,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum RetTy {
    Void,
    Scalar(IntTy),
    Enum(EnumSchema),
    Struct(String),
    Array(usize, IntTy),
    Buf(IntTy),
    OpaqueBuf(String),
    TypeParam(String),
}

impl RetTy {
    /// The leaves of a returned struct or array. An array is one leaf with an empty path.
    pub(super) fn leaves(&self, structs: &BTreeMap<String, ParsedStruct>) -> Option<Vec<(Vec<String>, LeafFieldKind)>> {
        match self {
            Self::Struct(st) => flatten_struct_fields(st, structs),
            Self::Array(n, et) => Some(vec![(Vec::new(), LeafFieldKind::Array(*n, *et))]),
            _ => None,
        }
    }
    pub(super) fn as_struct(&self) -> Option<&str> {
        match self { Self::Struct(st) => Some(st), _ => None }
    }
    pub(super) fn as_int(&self) -> Option<IntTy> {
        match self { Self::Scalar(it) => Some(*it), _ => None }
    }
    pub(super) fn as_enum(&self) -> Option<&EnumSchema> {
        match self { Self::Enum(es) => Some(es), _ => None }
    }
    pub(super) fn as_buf(&self) -> Option<IntTy> {
        match self { Self::Buf(et) => Some(*et), _ => None }
    }
    pub(super) fn is_buf(&self) -> bool {
        matches!(self, Self::Buf(_) | Self::OpaqueBuf(_))
    }
    pub(super) fn is_void(&self) -> bool {
        matches!(self, Self::Void)
    }
}

#[derive(Clone, Debug)]
pub(super) enum ParamKind {
    Scalar { ty: IntTy, lo: BigInt, hi: BigInt },
    Slice(IntTy),
    Array(usize, IntTy),
    Struct(String),
    Enum(EnumSchema),
    TypeParam(String),
    OpaqueSlice(String),
    OpaqueBuf(String),
    OpaqueArray(usize, String),
}

#[derive(Clone, Debug)]
pub(super) enum StructFieldTy {
    Scalar { ty: IntTy, lo: BigInt, hi: BigInt },
    Slice(IntTy),
    Array(usize, IntTy),
    Struct(String),
}

#[derive(Clone, Debug)]
pub(super) struct ParsedStruct {
    pub(super) fields: Vec<(String, StructFieldTy)>,
}

#[derive(Clone, Debug)]
pub(super) enum LeafFieldKind {
    Scalar { ty: IntTy, lo: BigInt, hi: BigInt },
    Slice(IntTy),
    Array(usize, IntTy),
}

#[derive(Clone, Debug)]
pub(super) enum ResolvedFieldKind {
    Scalar(IntTy),
    Slice,
    Array,
    Struct(String),
}

fn flatten_struct_fields_inner(
    st_name: &str,
    structs: &BTreeMap<String, ParsedStruct>,
    prefix: &mut Vec<String>,
    visiting: &mut BTreeSet<String>,
    out: &mut Vec<(Vec<String>, LeafFieldKind)>,
) -> Option<()> {
    let ps = structs.get(st_name)?;
    if ps.fields.is_empty() || !visiting.insert(st_name.to_string()) {
        return None;
    }
    for (fname, fty) in &ps.fields {
        check_plain_name(fname).ok()?;
        prefix.push(fname.clone());
        match fty {
            StructFieldTy::Scalar { ty, lo, hi } => {
                out.push((prefix.clone(), LeafFieldKind::Scalar { ty: *ty, lo: lo.clone(), hi: hi.clone() }));
            }
            StructFieldTy::Slice(et) => {
                out.push((prefix.clone(), LeafFieldKind::Slice(*et)));
            }
            StructFieldTy::Array(len, et) => {
                out.push((prefix.clone(), LeafFieldKind::Array(*len, *et)));
            }
            StructFieldTy::Struct(sub) => {
                if flatten_struct_fields_inner(sub, structs, prefix, visiting, out).is_none() {
                    prefix.pop();
                    visiting.remove(st_name);
                    return None;
                }
            }
        }
        prefix.pop();
    }
    visiting.remove(st_name);
    Some(())
}

pub(super) fn flatten_struct_fields(
    st_name: &str,
    structs: &BTreeMap<String, ParsedStruct>,
) -> Option<Vec<(Vec<String>, LeafFieldKind)>> {
    let mut out = Vec::new();
    let mut prefix = Vec::new();
    let mut visiting = BTreeSet::new();
    flatten_struct_fields_inner(st_name, structs, &mut prefix, &mut visiting, &mut out)?;
    if out.is_empty() { None } else { Some(out) }
}

pub(super) fn resolve_field_path_type(
    st_name: &str,
    path: &[String],
    structs: &BTreeMap<String, ParsedStruct>,
) -> Option<ResolvedFieldKind> {
    if path.is_empty() {
        return Some(ResolvedFieldKind::Struct(st_name.to_string()));
    }
    let mut cur_st = st_name.to_string();
    for (idx, seg) in path.iter().enumerate() {
        let ps = structs.get(&cur_st)?;
        let (_, fty) = ps.fields.iter().find(|(n, _)| n == seg)?;
        let is_last = idx + 1 == path.len();
        match fty {
            StructFieldTy::Struct(sub) => {
                if is_last {
                    return Some(ResolvedFieldKind::Struct(sub.clone()));
                }
                cur_st = sub.clone();
            }
            StructFieldTy::Scalar { ty, .. } => {
                if !is_last { return None; }
                return Some(ResolvedFieldKind::Scalar(*ty));
            }
            StructFieldTy::Slice(_) => {
                if !is_last { return None; }
                return Some(ResolvedFieldKind::Slice);
            }
            StructFieldTy::Array(_, _) => {
                if !is_last { return None; }
                return Some(ResolvedFieldKind::Array);
            }
        }
    }
    None
}

pub(super) fn extract_ast_field_chain(e: &AstExpr) -> Option<(String, Vec<String>)> {
    match e {
        AstExpr::Var(n) => Some((n.clone(), Vec::new())),
        AstExpr::Field(b, f) => {
            let (root, mut path) = extract_ast_field_chain(b)?;
            path.push(f.clone());
            Some((root, path))
        }
        _ => None,
    }
}

#[derive(Clone, Debug)]
pub(super) enum SpecParamKind {
    Scalar { ty: IntTy, lo: BigInt, hi: BigInt },
    Slice { lo: BigInt, hi: BigInt },
    Array { len: usize, lo: BigInt, hi: BigInt },
}

#[derive(Clone, Debug)]
pub(super) enum SpecBody {
    Term(Term),
    Formula(Formula),
}

/// What a proof can use about a `spec fn`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SpecMode {
    Open,
    /// `opaque spec fn`: the definition is a fact only after `reveal f(..)`.
    Opaque,
    /// No body: a call is a symbol, and nothing is known about it but its type.
    NoBody,
}

/// `reveal f(..)` is a lemma with this prefix. A space cannot be in a name from the source.
pub(super) const REVEAL: &str = "reveal ";

#[derive(Clone, Debug)]
pub(super) struct SpecDef {
    pub(super) name: String,
    pub(super) params: Vec<(String, SpecParamKind)>,
    pub(super) ret_ty: IntTy,
    pub(super) is_recursive: bool,
    pub(super) mode: SpecMode,
    pub(super) requires: Vec<Formula>,
    pub(super) ensures: Vec<Formula>,
    pub(super) decreases: Option<Term>,
    pub(super) body: SpecBody,
}

impl SpecDef {
    /// A call stays a symbol and is not replaced with the body.
    pub(super) fn is_symbol(&self) -> bool {
        self.is_recursive || self.mode != SpecMode::Open
    }
}

#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
pub(super) enum SpecKind {
    ByteCount,
    RangeProd,
    General(SpecDef),
}

#[derive(Clone, Debug)]
pub(super) struct SpecInfo {
    pub(super) kind: SpecKind,
    pub(super) ret_ty: Option<IntTy>,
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

#[derive(Clone, Debug)]
pub(super) struct ParsedSpecRaw {
    pub(super) name: String,
    pub(super) mode: SpecMode,
    pub(super) params: Vec<(String, ParamKind)>,
    pub(super) ret_ty: Option<IntTy>,
    pub(super) requires: Vec<AstExpr>,
    pub(super) ensures: Vec<AstExpr>,
    pub(super) decreases: Option<AstExpr>,
    pub(super) body: AstBlock,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AstBin { Add, Sub, Mul, Div, Mod, BitAnd, BitOr, BitXor, Shl, Shr }

#[derive(Clone, Debug)]
pub(super) struct AstArg { pub(super) is_inout: bool, pub(super) expr: AstExpr }

#[derive(Clone, Debug)]
pub(super) enum AstPat {
    Wildcard,
    Bind(String),
    Int(BigInt),
    Bool(bool),
    Variant { enum_name: String, variant: String, binds: Vec<AstPat> },
}

#[derive(Clone, Debug)]
pub(super) struct AstMatchArm {
    pub(super) pat: AstPat,
    pub(super) guard: Option<AstExpr>,
    pub(super) body: AstExpr,
}

#[derive(Clone, Debug)]
pub(super) enum AstExpr {
    Int(BigInt),
    /// `b'x'`: a literal of type `u8`.
    Byte(u8),
    Bool(bool),
    Var(String),
    Field(Box<AstExpr>, String),
    Index(Box<AstExpr>, Box<AstExpr>),
    SliceRange(Box<AstExpr>, Box<AstExpr>, Box<AstExpr>),
    Neg(Box<AstExpr>),
    Not(Box<AstExpr>),
    Cast(Box<AstExpr>, String),
    Bin(AstBin, Box<AstExpr>, Box<AstExpr>),
    Cmp(CmpOp, Box<AstExpr>, Box<AstExpr>),
    Logic { is_and: bool, a: Box<AstExpr>, b: Box<AstExpr> },
    Implies(Box<AstExpr>, Box<AstExpr>),
    Forall { var: String, lo: Box<AstExpr>, hi: Box<AstExpr>, inc: bool, body: Box<AstExpr> },
    Exists { var: String, lo: Box<AstExpr>, hi: Box<AstExpr>, inc: bool, body: Box<AstExpr> },
    Min(Box<AstExpr>, Box<AstExpr>),
    Max(Box<AstExpr>, Box<AstExpr>),
    Old(String),
    OldPath(String, Vec<String>),
    Call { callee: String, type_args: Vec<RawTy>, args: Vec<AstArg> },
    MethodCall { recv: Box<AstExpr>, method: String, args: Vec<AstArg> },
    StructLit { name: String, fields: Vec<(String, AstExpr)> },
    EnumLit { enum_name: String, variant: String, payloads: Vec<AstExpr> },
    ArrayLit(Vec<AstExpr>),
    ArrayRepeat(Box<AstExpr>, usize),
    Match { scrutinee: Box<AstExpr>, arms: Vec<AstMatchArm> },
    If { cond: Box<AstExpr>, then_b: AstBlock, else_b: Option<AstBlock> },
    IfLet { pat: AstPat, scrutinee: Box<AstExpr>, then_b: AstBlock, else_b: Option<AstBlock> },
    Block(AstBlock),
}

#[derive(Clone, Debug)]
pub(super) enum AstStmt {
    Let { name: String, ty: Option<ParamKind>, init: AstExpr },
    AssignVar { name: String, val: AstExpr },
    AssignField { base: String, path: Vec<String>, val: AstExpr },
    AssignIdx { arr: String, idx: AstExpr, val: AstExpr },
    AssignFieldIdx { base: String, path: Vec<String>, idx: AstExpr, val: AstExpr },
    Return(Option<AstExpr>),
    If { cond: AstExpr, then_b: AstBlock, else_b: Option<AstBlock> },
    IfLet { pat: AstPat, scrutinee: AstExpr, then_b: AstBlock, else_b: Option<AstBlock> },
    While { label: Option<String>, cond: AstExpr, invariants: Vec<AstExpr>, decreases: Option<AstExpr>, body: AstBlock },
    ForRange { label: Option<String>, var: String, lo: AstExpr, hi: AstExpr, invariants: Vec<AstExpr>, body: AstBlock },
    Break(Option<String>),
    Continue(Option<String>),
    Check(AstExpr),
    Assert { pred: AstExpr, witnesses: Vec<AstExpr> },
    Witness(Vec<AstExpr>),
    UseLemma { name: String, args: Vec<AstExpr> },
    Expr(AstExpr),
}

#[derive(Clone, Debug)]
pub(super) struct AstBlock { pub(super) stmts: Vec<AstStmt>, pub(super) tail: Option<Box<AstExpr>> }

#[derive(Clone, Debug)]
pub(super) enum Step {
    Intro(String),
    Witness(Term, Option<Formula>),
    Assert(Formula, Vec<Term>, Option<Formula>),
    UseLemma(String, Vec<Term>, Option<Formula>),
    ByCases(Formula, Option<Formula>, Vec<Step>, Option<Vec<Step>>),
    Induction(String, Vec<Step>, Vec<Step>),
    Omega,
    /// `sorry`: a gap. `verify_against_source` rejects it without `--allow-sorry`.
    Sorry,
}

/// `true` when a `sorry` is in `steps`, at any depth.
pub(super) fn has_sorry(steps: &[Step]) -> bool {
    steps.iter().any(|s| match s {
        Step::Sorry => true,
        Step::ByCases(_, _, t, e) => has_sorry(t) || e.as_deref().is_some_and(has_sorry),
        Step::Induction(_, b, s) => has_sorry(b) || has_sorry(s),
        _ => false,
    })
}

/// A part of a proof that `sorry` leaves out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Gap {
    pub(crate) kind: &'static str,
    pub(crate) item: String,
    /// The obligation that has no proof.
    pub(crate) obligation: String,
}

#[derive(Clone, Debug)]
pub(crate) struct ParsedTheorem {
    pub(crate) is_lemma: bool,
    pub(crate) name: String,
    pub(crate) param_sig: String,
    pub(super) params: Vec<(String, ParamKind)>,
    pub(crate) requires: Vec<Formula>,
    pub(super) requires_spec_wf: Option<Formula>,
    pub(crate) ensures: Vec<Formula>,
    pub(super) ensures_spec_wf: Option<Formula>,
    pub(super) ensures_safety: Vec<Formula>,
    pub(super) shift_safety_goal: Option<Formula>,
    pub(super) steps: Vec<Step>,
}

#[derive(Clone, Debug)]
pub(crate) struct BoundFnInfo {
    pub(crate) name: String,
    pub(crate) param_sig: String,
    pub(crate) ret_sig: String,
    pub(crate) requires: Vec<Formula>,
    pub(crate) ensures: Vec<Formula>,
}

pub(super) const ENTRY_DECREASES_VAR: &str = "__entry_decreases";

pub(super) fn expr_contains_old(e: &AstExpr) -> bool {
    match e {
        AstExpr::Old(_) | AstExpr::OldPath(_, _) => true,
        AstExpr::Int(_) | AstExpr::Byte(_) | AstExpr::Bool(_) | AstExpr::Var(_) => false,
        AstExpr::Field(b, _) | AstExpr::Neg(b) | AstExpr::Not(b) | AstExpr::Cast(b, _) => expr_contains_old(b),
        AstExpr::Index(a, b)
        | AstExpr::Bin(_, a, b)
        | AstExpr::Cmp(_, a, b)
        | AstExpr::Logic { a, b, .. }
        | AstExpr::Implies(a, b)
        | AstExpr::Min(a, b)
        | AstExpr::Max(a, b) => expr_contains_old(a) || expr_contains_old(b),
        AstExpr::SliceRange(a, b, c) => expr_contains_old(a) || expr_contains_old(b) || expr_contains_old(c),
        AstExpr::Forall { lo, hi, body, .. } | AstExpr::Exists { lo, hi, body, .. } => {
            expr_contains_old(lo) || expr_contains_old(hi) || expr_contains_old(body)
        }
        AstExpr::Call { callee, args, .. } => callee == "old" || args.iter().any(|a| expr_contains_old(&a.expr)),
        AstExpr::MethodCall { recv, args, .. } => expr_contains_old(recv) || args.iter().any(|a| expr_contains_old(&a.expr)),
        AstExpr::StructLit { fields, .. } => fields.iter().any(|(_, fe)| expr_contains_old(fe)),
        AstExpr::EnumLit { payloads, .. } | AstExpr::ArrayLit(payloads) => payloads.iter().any(expr_contains_old),
        AstExpr::ArrayRepeat(v, _) => expr_contains_old(v),
        AstExpr::Match { scrutinee, arms } => {
            expr_contains_old(scrutinee)
                || arms.iter().any(|a| a.guard.as_ref().is_some_and(expr_contains_old) || expr_contains_old(&a.body))
        }
        AstExpr::If { cond, then_b, else_b } => {
            expr_contains_old(cond)
                || then_b.tail.as_deref().is_some_and(expr_contains_old)
                || else_b.as_ref().and_then(|eb| eb.tail.as_deref()).is_some_and(expr_contains_old)
        }
        AstExpr::IfLet { scrutinee, then_b, else_b, .. } => {
            expr_contains_old(scrutinee)
                || then_b.tail.as_deref().is_some_and(expr_contains_old)
                || else_b.as_ref().and_then(|eb| eb.tail.as_deref()).is_some_and(expr_contains_old)
        }
        AstExpr::Block(b) => b.tail.as_deref().is_some_and(expr_contains_old),
    }
}

#[derive(Clone, Debug)]
pub(super) struct FnContract {
    pub(super) display_name: String,
    pub(super) short_name: String,
    pub(super) params: Vec<(String, ParamKind, bool /* is_inout */)>,
    pub(super) ret_ty: RetTy,
    pub(super) has_effects: bool,
    pub(super) has_proof: bool,
    pub(super) requires: Vec<AstExpr>,
    pub(super) ensures: Vec<AstExpr>,
    pub(super) decreases: Option<AstExpr>,
}

#[derive(Clone, Debug)]
pub(super) struct ParsedPureFn {
    pub(super) display_name: String,
    pub(super) type_params: Vec<String>,
    pub(super) param_sig: String,
    pub(super) ret_sig: String,
    pub(super) params: Vec<(String, ParamKind, bool /* is_inout */)>,
    pub(super) ret_ty: RetTy,
    pub(super) requires: Vec<AstExpr>,
    pub(super) ensures: Vec<AstExpr>,
    pub(super) decreases: Option<AstExpr>,
    pub(super) body: AstBlock,
    pub(super) steps: Vec<Step>,
}

#[derive(Clone, Debug)]
pub(super) struct ParsedGenericFn {
    pub(super) type_params: Vec<String>,
    pub(super) params: Vec<(String, RawTy, bool /* is_inout */)>,
    pub(super) ret_ty: RawTy,
    pub(super) has_effects: bool,
    pub(super) has_disallowed_effects: bool,
    pub(super) has_proof: bool,
    pub(super) requires: Vec<AstExpr>,
    pub(super) ensures: Vec<AstExpr>,
    pub(super) decreases: Option<AstExpr>,
    pub(super) body: Result<AstBlock, String>,
    pub(super) proof_toks: Vec<super::lex::Tok>,
}

pub(crate) struct SourceBindReport {
    pub(crate) theorems: Vec<ParsedTheorem>,
    pub(crate) bound_fns: Vec<BoundFnInfo>,
    pub(crate) unbound_fns: Vec<(String, String)>,
    pub(crate) warnings: Vec<String>,
    pub(crate) unproven_termination_deps: BTreeMap<String, Vec<String>>,
    /// Each `spec fn` with no body.
    pub(crate) undefined_specs: Vec<String>,
    /// Each part of a proof that `sorry` leaves out (empty without `--allow-sorry`).
    pub(crate) gaps: Vec<Gap>,
}

pub(super) struct ParsedSource {
    pub(super) structs: BTreeMap<String, ParsedStruct>,
    pub(super) enums: BTreeMap<String, EnumSchema>,
    pub(super) consts: BTreeMap<String, ConstVal>,
    pub(super) specs: BTreeMap<String, SpecInfo>,
    pub(super) spec_vcs: Vec<ExpectedVc>,
    pub(super) spec_warnings: Vec<String>,
    pub(super) theorems: Vec<ParsedTheorem>,
    pub(super) fn_contracts: BTreeMap<String, FnContract>,
    pub(super) methods: BTreeMap<(String, String), FnContract>,
    pub(super) pure_fns: BTreeMap<String, ParsedPureFn>,
    pub(super) fn_parse_reasons: BTreeMap<String, String>,
    pub(super) fn_names: BTreeSet<String>,
    pub(super) verified_fn_names: BTreeSet<String>,
    pub(super) generic_fns: BTreeMap<String, ParsedGenericFn>,
    pub(super) generic_instance_origins: BTreeMap<String, String>,
}

pub(super) struct ExpectedVc {
    pub(super) kind: &'static str,
    pub(super) item: String,
    pub(super) obligation: String,
    pub(super) arr_bounds: BTreeMap<String, (BigInt, BigInt)>,
    pub(super) hyps: Vec<Formula>,
    pub(super) goal: Formula,
}
