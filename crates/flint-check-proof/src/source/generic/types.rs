//! Type mangling, formatting, normalization, lowering, and unification helpers for generics.

use std::collections::BTreeMap;

use super::super::ast::{
    AstExpr, EnumSchema, IntTy, ParamKind, ParsedStruct, RawTy, RetTy, StructFieldTy,
};

pub(super) fn mangle_raw_ty(ty: &RawTy) -> String {
    match ty {
        RawTy::Named(n) => n.replace("::", "$q$"),
        RawTy::Refined { base, .. } => base.clone(),
        RawTy::Slice(inner) => format!("$S${}$E", mangle_raw_ty(inner)),
        RawTy::Buf(inner) => format!("$B${}$E", mangle_raw_ty(inner)),
        RawTy::Array(n, inner) => format!("$A{n}${}$E", mangle_raw_ty(inner)),
        RawTy::Generic { name, args } => {
            let base = name.replace("::", "$q$");
            if args.is_empty() {
                base
            } else {
                let ps: Vec<String> = args.iter().map(mangle_raw_ty).collect();
                format!("{base}$g${}$e", ps.join("$c$"))
            }
        }
        RawTy::Void => "void".to_string(),
    }
}

pub(super) fn mangle_generic_name(base: &str, args: &[RawTy]) -> String {
    if args.is_empty() {
        base.to_string()
    } else {
        let ps: Vec<String> = args.iter().map(mangle_raw_ty).collect();
        format!("{base}$g${}$e", ps.join("$c$"))
    }
}

pub(super) fn format_raw_ty(ty: &RawTy) -> String {
    match ty {
        RawTy::Named(n) => n.clone(),
        RawTy::Refined { base, lo, hi } => format!("{base} in {lo}..={hi}"),
        RawTy::Slice(inner) => format!("Slice<{}>", format_raw_ty(inner)),
        RawTy::Buf(inner) => format!("Buf<{}>", format_raw_ty(inner)),
        RawTy::Array(n, inner) => format!("[{n}]{}", format_raw_ty(inner)),
        RawTy::Generic { name, args } => {
            let ps: Vec<String> = args.iter().map(format_raw_ty).collect();
            format!("{name}<{}>", ps.join(", "))
        }
        RawTy::Void => "void".to_string(),
    }
}

pub(super) fn normalize_raw_ty(ty: &RawTy) -> RawTy {
    match ty {
        RawTy::Refined { base, .. } => RawTy::Named(base.clone()),
        RawTy::Slice(inner) => RawTy::Slice(Box::new(normalize_raw_ty(inner))),
        RawTy::Buf(inner) => RawTy::Buf(Box::new(normalize_raw_ty(inner))),
        RawTy::Array(n, inner) => RawTy::Array(*n, Box::new(normalize_raw_ty(inner))),
        RawTy::Generic { name, args } => {
            let nargs: Vec<RawTy> = args.iter().map(normalize_raw_ty).collect();
            if name == "Slice" && nargs.len() == 1 {
                return RawTy::Slice(Box::new(nargs[0].clone()));
            }
            if name == "Buf" && nargs.len() == 1 {
                return RawTy::Buf(Box::new(nargs[0].clone()));
            }
            RawTy::Generic { name: name.clone(), args: nargs }
        }
        other => other.clone(),
    }
}

pub(super) fn raw_ty_depth(ty: &RawTy) -> usize {
    match ty {
        RawTy::Slice(x) | RawTy::Buf(x) | RawTy::Array(_, x) => 1 + raw_ty_depth(x),
        RawTy::Generic { args, .. } => 1 + args.iter().map(raw_ty_depth).max().unwrap_or(0),
        _ => 0,
    }
}

pub(super) fn param_kind_to_raw_ty(pk: &ParamKind) -> RawTy {
    match pk {
        ParamKind::Scalar { ty, .. } => RawTy::Named(ty.as_str().to_string()),
        ParamKind::Slice(et) => RawTy::Slice(Box::new(RawTy::Named(et.as_str().to_string()))),
        ParamKind::Array(n, et) => RawTy::Array(*n, Box::new(RawTy::Named(et.as_str().to_string()))),
        ParamKind::Struct(st) => RawTy::Named(st.clone()),
        ParamKind::Enum(es) => {
            if es.base_name == "Option" && es.variants.len() == 2 && es.variants[1].1.len() == 1 {
                RawTy::Generic {
                    name: "Option".to_string(),
                    args: vec![RawTy::Named(es.variants[1].1[0].as_str().to_string())],
                }
            } else if es.base_name == "Result"
                && es.variants.len() == 2
                && es.variants[0].1.len() == 1
                && es.variants[1].1.len() == 1
            {
                RawTy::Generic {
                    name: "Result".to_string(),
                    args: vec![
                        RawTy::Named(es.variants[0].1[0].as_str().to_string()),
                        RawTy::Named(es.variants[1].1[0].as_str().to_string()),
                    ],
                }
            } else {
                RawTy::Named(es.name.clone())
            }
        }
        ParamKind::TypeParam(tp) => RawTy::Named(tp.clone()),
        ParamKind::OpaqueSlice(tp) => RawTy::Slice(Box::new(RawTy::Named(tp.clone()))),
        ParamKind::OpaqueBuf(tp) => RawTy::Buf(Box::new(RawTy::Named(tp.clone()))),
        ParamKind::OpaqueArray(n, tp) => RawTy::Array(*n, Box::new(RawTy::Named(tp.clone()))),
    }
}

pub(super) fn ret_ty_to_raw_ty(rt: &RetTy) -> RawTy {
    match rt {
        RetTy::Void => RawTy::Void,
        RetTy::Scalar(it) => RawTy::Named(it.as_str().to_string()),
        RetTy::Struct(st) => RawTy::Named(st.clone()),
        RetTy::Array(n, et) => RawTy::Array(*n, Box::new(RawTy::Named(et.as_str().to_string()))),
        RetTy::Enum(es) => param_kind_to_raw_ty(&ParamKind::Enum(es.clone())),
        RetTy::Buf(et) => RawTy::Buf(Box::new(RawTy::Named(et.as_str().to_string()))),
        RetTy::OpaqueBuf(tp) => RawTy::Buf(Box::new(RawTy::Named(tp.clone()))),
        RetTy::TypeParam(tp) => RawTy::Named(tp.clone()),
    }
}

pub(super) fn struct_field_ty_to_raw_ty(ft: &StructFieldTy) -> RawTy {
    match ft {
        StructFieldTy::Scalar { ty, .. } => RawTy::Named(ty.as_str().to_string()),
        StructFieldTy::Slice(et) => RawTy::Slice(Box::new(RawTy::Named(et.as_str().to_string()))),
        StructFieldTy::Array(n, et) => RawTy::Array(*n, Box::new(RawTy::Named(et.as_str().to_string()))),
        StructFieldTy::Struct(st) => RawTy::Named(st.clone()),
    }
}

pub(super) fn int_ty_to_raw_ty(ty: IntTy) -> RawTy {
    let s = match ty {
        IntTy::Bool => "bool",
        IntTy::U8 => "u8",
        IntTy::U16 => "u16",
        IntTy::U32 => "u32",
        IntTy::U64 => "u64",
        IntTy::Usize => "usize",
        IntTy::U128 => "u128",
        IntTy::I8 => "i8",
        IntTy::I16 => "i16",
        IntTy::I32 => "i32",
        IntTy::I64 => "i64",
        IntTy::Isize => "isize",
        IntTy::I128 => "i128",
    };
    RawTy::Named(s.to_string())
}

/// Strictly validate and lower a concrete `RawTy` to `(ParamKind, display_sig)`.
/// Rejects `f32`/`f64`/`str`/`Box`/unsupported types.
pub(super) fn lower_concrete_param_ty(
    ty: &RawTy,
    structs: &BTreeMap<String, ParsedStruct>,
    enums: &BTreeMap<String, EnumSchema>,
) -> Result<(ParamKind, String), String> {
    match ty {
        RawTy::Named(n) => {
            if let Some(it) = IntTy::from_name(n) {
                let (lo, hi) = it.bounds();
                return Ok((ParamKind::Scalar { ty: it, lo, hi }, n.clone()));
            }
            if structs.contains_key(n) {
                return Ok((ParamKind::Struct(n.clone()), n.clone()));
            }
            if let Some(es) = enums.get(n) {
                return Ok((ParamKind::Enum(es.clone()), n.clone()));
            }
            Err(format!("unsupported type `{n}` (not in strict verified allowlist)"))
        }
        RawTy::Refined { base, lo, hi } => {
            let it = IntTy::from_name(base)
                .ok_or_else(|| format!("unsupported refined base type `{base}`"))?;
            let (blo, bhi) = it.bounds();
            if *lo < blo || *hi > bhi || *lo > *hi {
                return Err("refined bounds out of base integer range".into());
            }
            Ok((ParamKind::Scalar { ty: it, lo: lo.clone(), hi: hi.clone() }, format!("{base} in {lo}..={hi}")))
        }
        RawTy::Slice(inner) => {
            if let RawTy::Named(en) = inner.as_ref() {
                if let Some(eit) = IntTy::from_name(en) {
                    return Ok((ParamKind::Slice(eit), format!("Slice<{en}>")));
                }
            }
            Err(format!("unsupported Slice element type `{}`", format_raw_ty(inner)))
        }
        RawTy::Buf(inner) => {
            if let RawTy::Named(en) = inner.as_ref() {
                if let Some(eit) = IntTy::from_name(en) {
                    return Ok((ParamKind::Slice(eit), format!("Buf<{en}>")));
                }
            }
            Err(format!("unsupported Buf element type `{}`", format_raw_ty(inner)))
        }
        RawTy::Array(n, inner) => {
            if let RawTy::Named(en) = inner.as_ref() {
                if let Some(eit) = IntTy::from_name(en) {
                    return Ok((ParamKind::Array(*n, eit), format!("[{n}]{en}")));
                }
            }
            Err(format!("unsupported array element type `{}`", format_raw_ty(inner)))
        }
        RawTy::Generic { name, args } if name == "Option" && args.len() == 1 => {
            if let RawTy::Named(en) = &args[0] {
                if let Some(eit) = IntTy::from_name(en) {
                    return Ok((ParamKind::Enum(EnumSchema::option(eit)), format!("Option<{en}>")));
                }
            }
            Err(format!("unsupported Option payload type `{}`", format_raw_ty(&args[0])))
        }
        RawTy::Generic { name, args } if name == "Result" && args.len() == 2 => {
            if let (RawTy::Named(tn), RawTy::Named(en)) = (&args[0], &args[1]) {
                if let (Some(tit), Some(eit)) = (IntTy::from_name(tn), IntTy::from_name(en)) {
                    return Ok((
                        ParamKind::Enum(EnumSchema::result(tit, eit)),
                        format!("Result<{tn}, {en}>"),
                    ));
                }
            }
            Err(format!("unsupported Result type `{}`", format_raw_ty(ty)))
        }
        other => Err(format!("unsupported type `{}` (not in strict verified allowlist)", format_raw_ty(other))),
    }
}

pub(super) fn lower_concrete_ret_ty(
    ty: &RawTy,
    structs: &BTreeMap<String, ParsedStruct>,
    enums: &BTreeMap<String, EnumSchema>,
) -> Result<(RetTy, String), String> {
    if matches!(ty, RawTy::Void) {
        return Ok((RetTy::Void, "void".to_string()));
    }
    let (pk, sig) = lower_concrete_param_ty(ty, structs, enums)?;
    match pk {
        ParamKind::Scalar { ty: it, .. } => Ok((RetTy::Scalar(it), sig)),
        ParamKind::Enum(es) => Ok((RetTy::Enum(es), sig)),
        ParamKind::Struct(st) => Ok((RetTy::Struct(st), sig)),
        ParamKind::Array(n, et) => Ok((RetTy::Array(n, et), sig)),
        ParamKind::Slice(et) if matches!(ty, RawTy::Buf(_)) => Ok((RetTy::Buf(et), sig)),
        _ => Err(format!("unsupported return type `{sig}`")),
    }
}

pub(super) fn lower_poly_param_ty(
    ty: &RawTy,
    tparams: &[String],
    structs: &BTreeMap<String, ParsedStruct>,
    enums: &BTreeMap<String, EnumSchema>,
) -> Result<(ParamKind, String), String> {
    match ty {
        RawTy::Named(n) if tparams.iter().any(|tp| tp == n) => {
            Ok((ParamKind::TypeParam(n.clone()), n.clone()))
        }
        RawTy::Slice(inner) => {
            if let RawTy::Named(n) = inner.as_ref() {
                if tparams.iter().any(|tp| tp == n) {
                    return Ok((ParamKind::OpaqueSlice(n.clone()), format!("Slice<{n}>")));
                }
            }
            lower_concrete_param_ty(ty, structs, enums)
        }
        RawTy::Buf(inner) => {
            if let RawTy::Named(n) = inner.as_ref() {
                if tparams.iter().any(|tp| tp == n) {
                    return Ok((ParamKind::OpaqueBuf(n.clone()), format!("Buf<{n}>")));
                }
            }
            lower_concrete_param_ty(ty, structs, enums)
        }
        RawTy::Array(len, inner) => {
            if let RawTy::Named(n) = inner.as_ref() {
                if tparams.iter().any(|tp| tp == n) {
                    return Ok((ParamKind::OpaqueArray(*len, n.clone()), format!("[{len}]{n}")));
                }
            }
            lower_concrete_param_ty(ty, structs, enums)
        }
        _ => lower_concrete_param_ty(ty, structs, enums),
    }
}

pub(super) fn lower_poly_ret_ty(
    ty: &RawTy,
    tparams: &[String],
    structs: &BTreeMap<String, ParsedStruct>,
    enums: &BTreeMap<String, EnumSchema>,
) -> Result<(RetTy, String), String> {
    if let RawTy::Named(n) = ty {
        if tparams.iter().any(|tp| tp == n) {
            return Ok((RetTy::TypeParam(n.clone()), n.clone()));
        }
    }
    if let RawTy::Buf(inner) = ty {
        if let RawTy::Named(n) = inner.as_ref() {
            if tparams.iter().any(|tp| tp == n) {
                return Ok((RetTy::OpaqueBuf(n.clone()), format!("Buf<{n}>")));
            }
        }
    }
    lower_concrete_ret_ty(ty, structs, enums)
}

pub(super) fn unify_raw(
    pat: &RawTy,
    concrete: &RawTy,
    tparams: &[String],
    subst: &mut BTreeMap<String, RawTy>,
) -> bool {
    match pat {
        RawTy::Named(n) if tparams.iter().any(|tp| tp == n) => {
            let norm = normalize_raw_ty(concrete);
            if let Some(existing) = subst.get(n) {
                existing == &norm
            } else {
                subst.insert(n.clone(), norm);
                true
            }
        }
        RawTy::Slice(p_in) => match concrete {
            RawTy::Slice(c_in) | RawTy::Buf(c_in) | RawTy::Array(_, c_in) => {
                unify_raw(p_in, c_in, tparams, subst)
            }
            RawTy::Named(s) if s == "str" => {
                unify_raw(p_in, &RawTy::Named("u8".to_string()), tparams, subst)
            }
            _ => false,
        },
        RawTy::Buf(p_in) => match concrete {
            // The type of a `Buf` field of a struct is kept as a slice. This only finds `T`.
            RawTy::Buf(c_in) | RawTy::Slice(c_in) => unify_raw(p_in, c_in, tparams, subst),
            _ => false,
        },
        RawTy::Array(pn, p_in) => match concrete {
            RawTy::Array(cn, c_in) if pn == cn => unify_raw(p_in, c_in, tparams, subst),
            _ => false,
        },
        RawTy::Generic { name: pn, args: pargs } => match concrete {
            RawTy::Generic { name: cn, args: cargs } if pn == cn && pargs.len() == cargs.len() => {
                pargs.iter().zip(cargs.iter()).all(|(p, c)| unify_raw(p, c, tparams, subst))
            }
            _ => false,
        },
        _ => pat == concrete,
    }
}

pub(super) fn has_unresolved_raw(ty: &RawTy, tparams: &[String]) -> bool {
    match ty {
        RawTy::Named(n) => tparams.iter().any(|tp| tp == n),
        RawTy::Slice(x) | RawTy::Buf(x) | RawTy::Array(_, x) => has_unresolved_raw(x, tparams),
        RawTy::Generic { args, .. } => args.iter().any(|a| has_unresolved_raw(a, tparams)),
        RawTy::Refined { .. } | RawTy::Void => false,
    }
}

pub(super) fn is_bare_int_ast(e: &AstExpr) -> bool {
    match e {
        AstExpr::Int(_) => true,
        AstExpr::Neg(inner) => matches!(inner.as_ref(), AstExpr::Int(_)),
        _ => false,
    }
}
