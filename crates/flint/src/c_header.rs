//! Auto-generated C99/C11 `.h` header emitter for Flint `@export fn` symbols.
//! Matches Flint's exact AAPCS64 and SysV AMD64 C ABI lowering.

use flint_check::{CheckedProgram, StructInfo, Ty};
use flint_syntax::{Item, ParamMode, Program};
use std::collections::{BTreeMap, BTreeSet};

fn field_word_count(structs: &BTreeMap<String, StructInfo>, ty: &Ty) -> usize {
    match ty {
        Ty::Buf(_) => 3,
        Ty::SliceU8 | Ty::Slice(_) | Ty::Str | Ty::Enum(_) => 2,
        Ty::Struct(inner) => struct_word_count(structs, inner),
        Ty::Array(inner, len) => {
            let eb = match inner.as_ref() {
                Ty::U8 | Ty::I8 => 1,
                Ty::U16 | Ty::I16 => 2,
                Ty::U32 | Ty::I32 | Ty::F32 | Ty::RefinedUsize { .. } => 4,
                Ty::Struct(sn) => struct_word_count(structs, sn) * 8,
                Ty::Buf(_) => 24,
                Ty::SliceU8 | Ty::Slice(_) | Ty::Str | Ty::I128 | Ty::U128 => 16,
                _ => 8,
            };
            ((*len) * eb).div_ceil(8).max(1)
        }
        _ => 1,
    }
}

fn struct_word_count(structs: &BTreeMap<String, StructInfo>, sname: &str) -> usize {
    let Some(sinfo) = structs.get(sname) else {
        return 1;
    };
    sinfo
        .fields
        .iter()
        .map(|(_, ty, _)| field_word_count(structs, ty))
        .sum::<usize>()
        .max(1)
}

fn struct_contains_buf(structs: &BTreeMap<String, StructInfo>, sname: &str) -> bool {
    let Some(sinfo) = structs.get(sname) else {
        return false;
    };
    sinfo.fields.iter().any(|(_, ty, _)| match ty {
        Ty::Buf(_) => true,
        Ty::Struct(inner) => struct_contains_buf(structs, inner),
        _ => false,
    })
}

fn collect_referenced_structs(
    ty: &Ty,
    structs: &BTreeMap<String, StructInfo>,
    visited: &mut BTreeSet<String>,
    ordered: &mut Vec<String>,
) {
    match ty {
        Ty::Struct(sname) => {
            if !visited.insert(sname.clone()) {
                return;
            }
            if let Some(sinfo) = structs.get(sname) {
                for (_, fty, _) in &sinfo.fields {
                    collect_referenced_structs(fty, structs, visited, ordered);
                }
            }
            ordered.push(sname.clone());
        }
        Ty::Slice(inner) | Ty::Buf(inner) | Ty::Array(inner, _) => {
            collect_referenced_structs(inner, structs, visited, ordered);
        }
        _ => {}
    }
}

fn slice_c_elem_ty(elem: &Ty) -> &'static str {
    match elem {
        Ty::I8 => "int8_t",
        Ty::U8 => "uint8_t",
        Ty::I16 => "int16_t",
        Ty::U16 => "uint16_t",
        Ty::I32 => "int32_t",
        Ty::U32 | Ty::RefinedUsize { .. } => "uint32_t",
        Ty::U64 | Ty::Usize => "uint64_t",
        Ty::I64 | Ty::Isize => "int64_t",
        Ty::F32 => "float",
        Ty::F64 | Ty::FloatLit => "double",
        Ty::Bool => "uint8_t",
        _ => "uint64_t",
    }
}

fn slice_struct_name(ty: &Ty) -> &'static str {
    match ty {
        Ty::SliceU8 | Ty::Str => "FlintSliceU8",
        Ty::Slice(inner) => match inner.as_ref() {
            Ty::I8 => "FlintSliceI8",
            Ty::U8 => "FlintSliceU8",
            Ty::I16 => "FlintSliceI16",
            Ty::U16 => "FlintSliceU16",
            Ty::I32 => "FlintSliceI32",
            Ty::U32 | Ty::RefinedUsize { .. } => "FlintSliceU32",
            Ty::U64 | Ty::Usize => "FlintSliceU64",
            Ty::I64 | Ty::Isize => "FlintSliceI64",
            Ty::F32 => "FlintSliceF32",
            Ty::F64 | Ty::FloatLit => "FlintSliceF64",
            _ => "FlintSliceU64",
        },
        _ => "FlintSliceU8",
    }
}

fn scalar_c_ty(ty: &Ty) -> &'static str {
    match ty {
        Ty::Void => "void",
        Ty::Bool => "bool",
        Ty::I8 => "int8_t",
        Ty::U8 => "uint8_t",
        Ty::I16 => "int16_t",
        Ty::U16 => "uint16_t",
        Ty::I32 => "int32_t",
        Ty::U32 | Ty::RefinedUsize { .. } => "uint32_t",
        Ty::U64 => "uint64_t",
        Ty::Usize => "size_t",
        Ty::I64 => "int64_t",
        Ty::Isize => "ptrdiff_t",
        Ty::F32 => "float",
        Ty::F64 | Ty::FloatLit => "double",
        Ty::RawArray => "void*",
        _ => "uint64_t",
    }
}

/// Generate a C99/C11 header describing every `@export fn` and its referenced data types.
pub fn generate_c_header(prog: &Program, checked: &CheckedProgram, unit_name: &str) -> String {
    let mut exported_fns = Vec::new();
    let mut visited_structs = BTreeSet::new();
    let mut ordered_structs = Vec::new();
    let mut needed_slice_rets = BTreeSet::new();

    for item in &prog.items {
        let Item::Fn(f) = item else { continue };
        if f.is_spec {
            continue;
        }
        let Some(export_name) = f.export_name() else {
            continue;
        };
        let sig = &checked.fns[&f.name];
        for (_, _, pty) in &sig.params {
            collect_referenced_structs(pty, &checked.structs, &mut visited_structs, &mut ordered_structs);
        }
        collect_referenced_structs(&sig.ret, &checked.structs, &mut visited_structs, &mut ordered_structs);
        if matches!(sig.ret, Ty::SliceU8 | Ty::Slice(_) | Ty::Str) {
            needed_slice_rets.insert(slice_struct_name(&sig.ret));
        }
        exported_fns.push((export_name, sig));
    }

    let mut out = String::new();
    out.push_str(&format!(
        "/* Auto-generated by Flint (`flint build --emit header`) for `{unit_name}`.\n"
    ));
    out.push_str(" * Platform C ABI: AAPCS64 (macOS ARM64) / SysV AMD64 (Linux x86-64).\n");
    out.push_str(" */\n");
    out.push_str("#pragma once\n\n");
    out.push_str("#include <stdbool.h>\n");
    out.push_str("#include <stddef.h>\n");
    out.push_str("#include <stdint.h>\n\n");
    out.push_str("#ifdef __cplusplus\nextern \"C\" {\n#endif\n\n");

    // Slice return wrapper structs (16 bytes: { ptr, len })
    for sname in &needed_slice_rets {
        let elem = match *sname {
            "FlintSliceI8" => "const int8_t*",
            "FlintSliceU8" => "const uint8_t*",
            "FlintSliceI16" => "const int16_t*",
            "FlintSliceU16" => "const uint16_t*",
            "FlintSliceI32" => "const int32_t*",
            "FlintSliceU32" => "const uint32_t*",
            "FlintSliceU64" => "const uint64_t*",
            "FlintSliceI64" => "const int64_t*",
            "FlintSliceF32" => "const float*",
            "FlintSliceF64" => "const double*",
            _ => "const void*",
        };
        out.push_str(&format!(
            "typedef struct {sname} {{\n  {elem} ptr;\n  size_t len;\n}} {sname};\n\n"
        ));
    }

    // Referenced structs in topological order
    for sname in &ordered_structs {
        let Some(sinfo) = checked.structs.get(sname) else {
            continue;
        };
        let words = struct_word_count(&checked.structs, sname);
        if sinfo.is_linear || struct_contains_buf(&checked.structs, sname) {
            out.push_str(&format!(
                "/* Opaque linear handle ({} bytes); destroy via the matching Flint free function. */\n",
                words * 8
            ));
            out.push_str(&format!(
                "typedef struct {sname} {{\n  uint64_t _opaque[{words}];\n}} {sname};\n\n"
            ));
        } else {
            out.push_str(&format!("typedef struct {sname} {{\n"));
            for (fname, fty, _) in &sinfo.fields {
                match fty {
                    Ty::Struct(inner) => {
                        out.push_str(&format!("  {inner} {fname};\n"));
                    }
                    Ty::SliceU8 | Ty::Str => {
                        out.push_str(&format!("  const uint8_t* {fname}_ptr;\n  size_t {fname}_len;\n"));
                    }
                    Ty::Slice(inner) => {
                        let ct = slice_c_elem_ty(inner);
                        out.push_str(&format!("  const {ct}* {fname}_ptr;\n  size_t {fname}_len;\n"));
                    }
                    Ty::Enum(_) => {
                        out.push_str(&format!("  uint64_t {fname}_tag;\n  uint64_t {fname}_payload;\n"));
                    }
                    Ty::I64 | Ty::Isize => {
                        out.push_str(&format!("  int64_t {fname};\n"));
                    }
                    Ty::I8 => {
                        out.push_str(&format!("  int64_t {fname}; /* i8 sign-extended in 64-bit slot */\n"));
                    }
                    Ty::I16 => {
                        out.push_str(&format!("  int64_t {fname}; /* i16 sign-extended in 64-bit slot */\n"));
                    }
                    Ty::I32 => {
                        out.push_str(&format!("  int64_t {fname}; /* i32 sign-extended in 64-bit slot */\n"));
                    }
                    Ty::U16 => {
                        out.push_str(&format!("  uint64_t {fname}; /* u16 stored in 64-bit slot */\n"));
                    }
                    Ty::F64 | Ty::FloatLit => {
                        out.push_str(&format!("  double {fname};\n"));
                    }
                    Ty::F32 => {
                        out.push_str(&format!("  float {fname};\n  uint32_t _pad_{fname};\n"));
                    }
                    Ty::U64 | Ty::Usize => {
                        out.push_str(&format!("  uint64_t {fname};\n"));
                    }
                    Ty::U32 | Ty::RefinedUsize { .. } => {
                        out.push_str(&format!("  uint64_t {fname}; /* u32 stored in 64-bit slot */\n"));
                    }
                    Ty::U8 => {
                        out.push_str(&format!("  uint64_t {fname}; /* u8 stored in 64-bit slot */\n"));
                    }
                    Ty::Bool => {
                        out.push_str(&format!("  uint64_t {fname}; /* bool stored in 64-bit slot */\n"));
                    }
                    _ => {
                        out.push_str(&format!("  uint64_t {fname};\n"));
                    }
                }
            }
            out.push_str(&format!("}} {sname};\n\n"));
        }
    }

    // Exported function prototypes
    for (export_name, sig) in &exported_fns {
        let mut c_params: Vec<String> = Vec::new();
        let ret_str: String = match &sig.ret {
            Ty::Struct(sname) => {
                c_params.push(format!("{sname}* out_ret"));
                "void".to_string()
            }
            Ty::SliceU8 | Ty::Slice(_) | Ty::Str => {
                c_params.push(format!("{}* out_ret", slice_struct_name(&sig.ret)));
                "void".to_string()
            }
            other => scalar_c_ty(other).to_string(),
        };

        for (mode, pname, pty) in &sig.params {
            let is_mut = matches!(mode, ParamMode::Inout | ParamMode::Move);
            match pty {
                Ty::SliceU8 | Ty::Str => {
                    let qual = if is_mut { "" } else { "const " };
                    c_params.push(format!("{qual}uint8_t* {pname}_ptr"));
                    c_params.push(format!("size_t {pname}_len"));
                }
                Ty::Slice(inner) => {
                    let qual = if is_mut { "" } else { "const " };
                    let ct = slice_c_elem_ty(inner);
                    c_params.push(format!("{qual}{ct}* {pname}_ptr"));
                    c_params.push(format!("size_t {pname}_len"));
                }
                Ty::Array(inner, _) => {
                    let qual = if is_mut { "" } else { "const " };
                    let ct = slice_c_elem_ty(inner);
                    c_params.push(format!("{qual}{ct}* {pname}"));
                }
                Ty::Struct(sname) => {
                    let qual = if is_mut { "" } else { "const " };
                    c_params.push(format!("{qual}{sname}* {pname}"));
                }
                Ty::Buf(_) => {
                    c_params.push(format!("void* {pname}"));
                }
                Ty::Enum(_) => {
                    c_params.push(format!("uint64_t {pname}_tag"));
                    c_params.push(format!("uint64_t {pname}_payload"));
                }
                Ty::Void => {}
                other => {
                    c_params.push(format!("{} {pname}", scalar_c_ty(other)));
                }
            }
        }

        let params_str = if c_params.is_empty() {
            "void".to_string()
        } else {
            c_params.join(", ")
        };
        out.push_str(&format!("{ret_str} {export_name}({params_str});\n"));
    }

    out.push_str("\n#ifdef __cplusplus\n}\n#endif\n");
    out
}
