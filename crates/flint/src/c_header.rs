//! Auto-generated C99/C11 `.h` header emitter for Flint `@export fn` symbols.
//! Matches Flint's exact AAPCS64 and SysV AMD64 C ABI lowering.

use flint_check::{CheckedProgram, StructInfo, Ty};
use flint_syntax::{Item, ParamMode, Program};
use std::collections::{BTreeMap, BTreeSet};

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

fn slice_c_elem_ty(elem: &Ty) -> &str {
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
        Ty::Struct(sname) => sname,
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

/// Declares a struct field. A Flint struct has the C layout, so that each field has its own type.
fn c_member(checked: &CheckedProgram, name: &str, ty: &Ty) -> String {
    match ty {
        Ty::Struct(inner) => format!("{inner} {name};"),
        Ty::SliceU8 | Ty::Str => format!("const uint8_t* {name}_ptr; size_t {name}_len;"),
        Ty::Slice(inner) => {
            format!("const {}* {name}_ptr; size_t {name}_len;", slice_c_elem_ty(inner))
        }
        Ty::Enum(_) => match flint_ir::field_layout(checked, ty).size / 8 {
            2 => format!("uint64_t {name}_tag; uint64_t {name}_payload;"),
            words => format!("uint64_t {name}_tag; uint64_t {name}_payload[{}];", words - 1),
        },
        Ty::I128 | Ty::U128 => format!("uint64_t {name}[2];"),
        Ty::Array(elem, len) => match elem.as_ref() {
            Ty::Struct(_) | Ty::Array(_, _) => c_member(checked, &format!("{name}[{len}]"), elem),
            e if flint_ir::buf_elem_bytes_checked(checked, e) <= 8 => {
                format!("{} {name}[{len}];", slice_c_elem_ty(e))
            }
            e => {
                let words = flint_ir::buf_elem_bytes_checked(checked, e) / 8;
                format!("uint64_t {name}[{len}][{words}];")
            }
        },
        Ty::RefinedUsize { .. } | Ty::Usize => format!("uint64_t {name};"),
        other => format!("{} {name};", scalar_c_ty(other)),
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
        let layout = flint_ir::struct_layout(checked, sname);
        if sinfo.is_linear || struct_contains_buf(&checked.structs, sname) {
            out.push_str(&format!(
                "/* Opaque linear handle ({} bytes); destroy via the matching Flint free function. */\n",
                layout.size
            ));
            out.push_str(&format!(
                "typedef struct {sname} {{\n  uint{}_t _opaque[{}];\n}} {sname};\n\n",
                layout.align * 8,
                layout.size / layout.align
            ));
        } else {
            out.push_str(&format!("typedef struct {sname} {{\n"));
            for (fname, fty, _) in &sinfo.fields {
                out.push_str(&format!("  {}\n", c_member(checked, fname, fty)));
            }
            if sinfo.fields.is_empty() {
                out.push_str("  uint8_t _empty;\n");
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
