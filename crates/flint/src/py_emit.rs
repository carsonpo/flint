//! Auto-generated PEP-484 typed Python wrapper emitter (`flint build --emit py`)
//! for Flint `@export fn` shared libraries (`.dylib` on macOS ARM64, `.so` on Linux x86-64).
//!
//! Features:
//! - Pure Python stdlib (`ctypes`), zero external dependencies, zero NumPy hard dependency
//! - Zero-copy marshaling for `Slice<u8|u32|u64|usize|i64|f32|f64>` from `bytes`, `bytearray`,
//!   `memoryview`, `array.array`, `ctypes.Array`, or NumPy `ndarray` (via `__array_interface__`)
//! - POD structs mapped to typed `ctypes.Structure` classes with `__init__`/`__repr__`/`__eq__`
//! - Opaque linear handles wrapped in Python classes with `__enter__`/`__exit__` + `__del__` safety net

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

fn is_opaque_handle(structs: &BTreeMap<String, StructInfo>, sname: &str) -> bool {
    let Some(sinfo) = structs.get(sname) else {
        return false;
    };
    sinfo.is_linear || struct_contains_buf(structs, sname)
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

fn escape_py_ident(name: &str) -> String {
    const PY_KEYWORDS: &[&str] = &[
        "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class",
        "continue", "def", "del", "elif", "else", "except", "finally", "for", "from", "global",
        "if", "import", "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise", "return",
        "try", "while", "with", "yield",
    ];
    if PY_KEYWORDS.contains(&name) {
        format!("{name}_")
    } else {
        name.to_string()
    }
}

fn scalar_ctypes(ty: &Ty) -> &'static str {
    match ty {
        Ty::Void => "None",
        Ty::Bool => "ctypes.c_bool",
        Ty::I8 => "ctypes.c_int8",
        Ty::U8 => "ctypes.c_uint8",
        Ty::I16 => "ctypes.c_int16",
        Ty::U16 => "ctypes.c_uint16",
        Ty::I32 => "ctypes.c_int32",
        Ty::U32 | Ty::RefinedUsize { .. } => "ctypes.c_uint32",
        Ty::U64 => "ctypes.c_uint64",
        Ty::Usize => "ctypes.c_size_t",
        Ty::I64 => "ctypes.c_int64",
        Ty::Isize => "ctypes.c_ssize_t",
        Ty::F32 => "ctypes.c_float",
        Ty::F64 | Ty::FloatLit => "ctypes.c_double",
        Ty::RawArray => "ctypes.c_void_p",
        _ => "ctypes.c_uint64",
    }
}

fn scalar_py_hint(ty: &Ty) -> &'static str {
    match ty {
        Ty::Void => "None",
        Ty::Bool => "bool",
        Ty::I8
        | Ty::U8
        | Ty::I16
        | Ty::U16
        | Ty::I32
        | Ty::U32
        | Ty::U64
        | Ty::Usize
        | Ty::I64
        | Ty::Isize
        | Ty::RefinedUsize { .. } => "int",
        Ty::F32 | Ty::F64 | Ty::FloatLit => "float",
        Ty::RawArray => "int",
        _ => "int",
    }
}

fn flint_ty_display(ty: &Ty) -> String {
    match ty {
        Ty::Void => "()".to_string(),
        Ty::Bool => "bool".to_string(),
        Ty::I8 => "i8".to_string(),
        Ty::U8 => "u8".to_string(),
        Ty::I16 => "i16".to_string(),
        Ty::U16 => "u16".to_string(),
        Ty::I32 => "i32".to_string(),
        Ty::U32 => "u32".to_string(),
        Ty::U64 => "u64".to_string(),
        Ty::Usize => "usize".to_string(),
        Ty::I64 => "i64".to_string(),
        Ty::Isize => "isize".to_string(),
        Ty::F32 => "f32".to_string(),
        Ty::F64 | Ty::FloatLit => "f64".to_string(),
        Ty::Str => "Str".to_string(),
        Ty::SliceU8 => "Slice<u8>".to_string(),
        Ty::Slice(inner) => format!("Slice<{}>", flint_ty_display(inner)),
        Ty::Buf(inner) => format!("Buf<{}>", flint_ty_display(inner)),
        Ty::Array(inner, n) => format!("[{}; {n}]", flint_ty_display(inner)),
        Ty::RefinedUsize { lo, hi } => format!("usize[{lo}..{hi}]"),
        Ty::RawArray => "RawArray".to_string(),
        Ty::Struct(s) => s.clone(),
        Ty::Enum(e) => e.clone(),
        _ => "u64".to_string(),
    }
}

/// Returns `(elem_size_bytes, allowed_py_typecodes, allowed_np_typestrs, ctypes_elem)` for slice element type.
fn slice_elem_spec(elem: &Ty) -> (usize, &'static str, &'static str, &'static str) {
    match elem {
        Ty::I8 => (1, "('b', 'B', 'c')", "('i1', 'u1')", "ctypes.c_int8"),
        Ty::U8 | Ty::Bool => (1, "('B', 'b', 'c', '?')", "('u1', 'i1', 'b1', 'S1')", "ctypes.c_uint8"),
        Ty::I16 => (2, "('h',)", "('i2',)", "ctypes.c_int16"),
        Ty::U16 => (2, "('H',)", "('u2',)", "ctypes.c_uint16"),
        Ty::I32 => (4, "('i', 'l')", "('i4',)", "ctypes.c_int32"),
        Ty::U32 | Ty::RefinedUsize { .. } => (4, "('I', 'L')", "('u4',)", "ctypes.c_uint32"),
        Ty::U64 | Ty::Usize => (8, "('Q', 'L')", "('u8',)", "ctypes.c_uint64"),
        Ty::I64 | Ty::Isize => (8, "('q', 'l')", "('i8',)", "ctypes.c_int64"),
        Ty::F32 => (4, "('f',)", "('f4',)", "ctypes.c_float"),
        Ty::F64 | Ty::FloatLit => (8, "('d',)", "('f8',)", "ctypes.c_double"),
        _ => (8, "('Q', 'q')", "('u8', 'i8')", "ctypes.c_uint64"),
    }
}

/// Generate a self-contained, PEP-484 typed Python module loading the companion shared library
/// `_{py_stem}.dylib` (macOS) / `_{py_stem}.so` (Linux) next to `__file__`.
pub fn generate_python_module(
    prog: &Program,
    checked: &CheckedProgram,
    py_stem: &str,
    emitted_lib_filename: &str,
) -> String {
    let mut exported_fns = Vec::new();
    let mut visited_structs = BTreeSet::new();
    let mut ordered_structs = Vec::new();
    let mut needs_slice_ret = false;
    let mut needs_slice_param = false;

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
            collect_referenced_structs(
                pty,
                &checked.structs,
                &mut visited_structs,
                &mut ordered_structs,
            );
            if matches!(pty, Ty::SliceU8 | Ty::Slice(_) | Ty::Str | Ty::Array(_, _)) {
                needs_slice_param = true;
            }
        }
        collect_referenced_structs(
            &sig.ret,
            &checked.structs,
            &mut visited_structs,
            &mut ordered_structs,
        );
        if matches!(sig.ret, Ty::SliceU8 | Ty::Slice(_) | Ty::Str) {
            needs_slice_ret = true;
        }
        exported_fns.push((export_name, sig));
    }

    // Detect single-param `move h: Handle` destructor function for each opaque linear handle.
    let mut handle_destructors: BTreeMap<String, String> = BTreeMap::new();
    for (export_name, sig) in &exported_fns {
        if sig.params.len() == 1 {
            let (mode, _, pty) = &sig.params[0];
            if *mode == ParamMode::Move {
                if let Ty::Struct(sname) = pty {
                    if is_opaque_handle(&checked.structs, sname) {
                        handle_destructors
                            .entry(sname.clone())
                            .or_insert_with(|| export_name.clone());
                    }
                }
            }
        }
    }

    let mut out = String::new();
    out.push_str(&format!(
        concat!(
            "\"\"\"Auto-generated Python bindings for Flint module `{py_stem}`.\n\n",
            "Generated by `flint build --emit py`.\n",
            "Zero external dependencies — loads native shared library directly via `ctypes`.\n",
            "\"\"\"\n\n",
            "from __future__ import annotations\n\n",
            "import ctypes\n",
            "import sys\n",
            "from pathlib import Path\n",
            "from typing import Any, Tuple, Union\n\n",
        ),
        py_stem = py_stem,
    ));

    // Shared library loader relative to `__file__`
    out.push_str(&format!(
        concat!(
            "_DIR = Path(__file__).resolve().parent\n",
            "_LIB_EXT = \"dylib\" if sys.platform == \"darwin\" else \"so\"\n",
            "_LIB_PATH = _DIR / f\"_{py_stem}.{{_LIB_EXT}}\"\n",
            "if not _LIB_PATH.exists():\n",
            "    _LIB_PATH = _DIR / \"{emitted_lib_filename}\"\n",
            "_LIB = ctypes.CDLL(str(_LIB_PATH))\n\n",
        ),
        py_stem = py_stem,
        emitted_lib_filename = emitted_lib_filename,
    ));

    if needs_slice_param {
        out.push_str(
            r#"BufferLike = Union[bytes, bytearray, memoryview, Any]

class _PyBuffer(ctypes.Structure):
    _fields_ = [
        ("buf", ctypes.c_void_p),
        ("obj", ctypes.py_object),
        ("len", ctypes.c_ssize_t),
        ("itemsize", ctypes.c_ssize_t),
        ("readonly", ctypes.c_int),
        ("ndim", ctypes.c_int),
        ("format", ctypes.c_char_p),
        ("shape", ctypes.POINTER(ctypes.c_ssize_t)),
        ("strides", ctypes.POINTER(ctypes.c_ssize_t)),
        ("suboffsets", ctypes.POINTER(ctypes.c_ssize_t)),
        ("internal", ctypes.c_void_p),
    ]

try:
    _PY_GET_BUF = ctypes.PYFUNCTYPE(
        ctypes.c_int, ctypes.py_object, ctypes.c_void_p, ctypes.c_int
    )(("PyObject_GetBuffer", ctypes.pythonapi))
    _PY_REL_BUF = ctypes.PYFUNCTYPE(
        None, ctypes.c_void_p
    )(("PyBuffer_Release", ctypes.pythonapi))
except Exception:
    _PY_GET_BUF = None
    _PY_REL_BUF = None

def _check_c_contiguous(shape: Tuple[int, ...], strides: Tuple[int, ...], itemsize: int) -> bool:
    expected = itemsize
    for dim, st in zip(reversed(shape), reversed(strides)):
        if dim > 1 and st != expected:
            return False
        expected *= dim
    return True

def _acquire_slice(
    obj: Any,
    elem_size: int,
    typecodes: Tuple[str, ...],
    np_kinds: Tuple[str, ...],
    writable: bool,
) -> Tuple[int, int, Any]:
    """Zero-copy pointer + element count extractor for bytes/bytearray/memoryview/array/ndarray."""
    ai = getattr(obj, "__array_interface__", None)
    if ai is not None:
        typestr = ai.get("typestr", "")
        if len(typestr) < 3 or typestr[0] not in ("|", "<", "=") or typestr[1:] not in np_kinds:
            raise TypeError(f"incompatible array dtype {typestr!r}; expected one of {np_kinds}")
        shape = ai.get("shape", ())
        strides = ai.get("strides")
        if strides is not None and not _check_c_contiguous(shape, strides, elem_size):
            raise ValueError("array must be C-contiguous for zero-copy Flint slice")
        ptr, ro = ai["data"]
        if writable and ro:
            raise ValueError("array is read-only; inout Slice requires a writable buffer")
        count = 1
        for dim in shape:
            count *= dim
        return (int(ptr) if count else 0), count, None

    if isinstance(obj, ctypes.Array):
        nbytes = ctypes.sizeof(obj)
        if nbytes % elem_size != 0:
            raise ValueError(f"ctypes.Array byte size {nbytes} is not a multiple of {elem_size}")
        return ctypes.addressof(obj), nbytes // elem_size, None

    fmt = getattr(obj, "typecode", None) or getattr(obj, "format", None)
    if isinstance(fmt, str):
        clean_fmt = fmt.lstrip("@=<>!")
        if clean_fmt and clean_fmt != "B" and clean_fmt not in typecodes:
            raise TypeError(f"incompatible buffer format {fmt!r}; expected one of {typecodes}")

    if _PY_GET_BUF is not None:
        pb = _PyBuffer()
        flags = 1 if writable else 0
        _PY_GET_BUF(obj, ctypes.byref(pb), flags)
        if pb.len % elem_size != 0:
            _PY_REL_BUF(ctypes.byref(pb))
            raise ValueError(f"buffer byte length {pb.len} is not a multiple of {elem_size}")
        return (int(pb.buf) if pb.buf and pb.len else 0), pb.len // elem_size, pb

    if isinstance(obj, bytes):
        if writable:
            raise TypeError("bytes is read-only; inout Slice requires a writable buffer")
        if len(obj) % elem_size != 0:
            raise ValueError(f"bytes length {len(obj)} is not a multiple of {elem_size}")
        ptr = ctypes.cast(ctypes.c_char_p(obj), ctypes.c_void_p).value or 0
        return (ptr if len(obj) else 0), len(obj) // elem_size, obj

    mv = memoryview(obj)
    if not mv.c_contiguous:
        mv.release()
        raise BufferError("buffer must be C-contiguous")
    if writable and mv.readonly:
        mv.release()
        raise BufferError("buffer is read-only")
    if mv.nbytes % elem_size != 0:
        n = mv.nbytes
        mv.release()
        raise ValueError(f"buffer byte length {n} is not a multiple of {elem_size}")
    if mv.nbytes == 0:
        mv.release()
        return 0, 0, None
    arr = (ctypes.c_char * mv.nbytes).from_buffer(mv)
    return ctypes.addressof(arr), mv.nbytes // elem_size, (mv, arr)

def _release_slice(guard: Any) -> None:
    if guard is None:
        return
    if isinstance(guard, _PyBuffer) and _PY_REL_BUF is not None:
        _PY_REL_BUF(ctypes.byref(guard))
    elif isinstance(guard, tuple) and len(guard) == 2 and isinstance(guard[0], memoryview):
        guard[0].release()

"#,
        );
    }

    if needs_slice_ret {
        out.push_str(
            r#"class _FlintSlice(ctypes.Structure):
    _fields_ = [
        ("ptr", ctypes.c_void_p),
        ("len", ctypes.c_size_t),
    ]

"#,
        );
    }

    // Track public symbols for `__all__`
    let mut public_all: Vec<String> = Vec::new();

    // Emit structs (POD structs as typed `ctypes.Structure`, linear handles as context-manager wrappers)
    for sname in &ordered_structs {
        let Some(sinfo) = checked.structs.get(sname) else {
            continue;
        };
        let words = struct_word_count(&checked.structs, sname);
        public_all.push(sname.clone());

        if is_opaque_handle(&checked.structs, sname) {
            out.push_str(&format!(
                "class _{sname}Raw(ctypes.Structure):\n    _fields_ = [(\"_opaque\", ctypes.c_uint64 * {words})]\n\n"
            ));
            let dtor_stmt = if let Some(dtor) = handle_destructors.get(sname) {
                format!("_fn_{dtor}(ctypes.byref(self._raw))")
            } else {
                "pass".to_string()
            };
            let bytes = words * 8;
            out.push_str(&format!(
                concat!(
                    "class {sname}:\n",
                    "    \"\"\"Opaque Flint linear handle `{sname}` ({bytes} bytes) with context-manager cleanup.\"\"\"\n",
                    "    __slots__ = (\"_raw\", \"_closed\")\n\n",
                    "    def __init__(self, _raw: _{sname}Raw) -> None:\n",
                    "        self._raw = _raw\n",
                    "        self._closed = False\n\n",
                    "    @property\n",
                    "    def closed(self) -> bool:\n",
                    "        return self._closed\n\n",
                    "    def _as_ptr(self) -> Any:\n",
                    "        if self._closed:\n",
                    "            raise ValueError(\"{sname} has already been closed or consumed\")\n",
                    "        return ctypes.byref(self._raw)\n\n",
                    "    def close(self) -> None:\n",
                    "        if not self._closed:\n",
                    "            self._closed = True\n",
                    "            {dtor_stmt}\n\n",
                    "    def __enter__(self) -> {sname}:\n",
                    "        if self._closed:\n",
                    "            raise ValueError(\"{sname} has already been closed or consumed\")\n",
                    "        return self\n\n",
                    "    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:\n",
                    "        self.close()\n\n",
                    "    def __del__(self) -> None:\n",
                    "        if not getattr(self, \"_closed\", True):\n",
                    "            try:\n",
                    "                self.close()\n",
                    "            except Exception:\n",
                    "                pass\n\n",
                ),
                sname = sname,
                bytes = bytes,
                dtor_stmt = dtor_stmt,
            ));
        } else {
            // POD struct: exact 64-bit-slot C ABI layout
            out.push_str(&format!(
                concat!(
                    "class {sname}(ctypes.Structure):\n",
                    "    \"\"\"Flint POD struct `{sname}` (C-ABI compatible `ctypes.Structure`).\"\"\"\n",
                    "    _fields_ = [\n",
                ),
                sname = sname,
            ));
            let mut init_params: Vec<(String, String, String)> = Vec::new(); // (field_name, py_type, default_expr)
            for (fname, fty, _) in &sinfo.fields {
                let pyf = escape_py_ident(fname);
                match fty {
                    Ty::Struct(inner) => {
                        out.push_str(&format!("        (\"{pyf}\", {inner}),\n"));
                        init_params.push((pyf, inner.clone(), format!("{inner}()")));
                    }
                    Ty::SliceU8 | Ty::Str | Ty::Slice(_) => {
                        out.push_str(&format!("        (\"{pyf}_ptr\", ctypes.c_void_p),\n"));
                        out.push_str(&format!("        (\"{pyf}_len\", ctypes.c_size_t),\n"));
                        init_params.push((format!("{pyf}_ptr"), "int".to_string(), "0".to_string()));
                        init_params.push((format!("{pyf}_len"), "int".to_string(), "0".to_string()));
                    }
                    Ty::Enum(_) => {
                        out.push_str(&format!("        (\"{pyf}_tag\", ctypes.c_uint64),\n"));
                        out.push_str(&format!("        (\"{pyf}_payload\", ctypes.c_uint64),\n"));
                        init_params.push((format!("{pyf}_tag"), "int".to_string(), "0".to_string()));
                        init_params.push((format!("{pyf}_payload"), "int".to_string(), "0".to_string()));
                    }
                    Ty::I64 | Ty::Isize | Ty::I8 | Ty::I16 | Ty::I32 => {
                        out.push_str(&format!("        (\"{pyf}\", ctypes.c_int64),\n"));
                        init_params.push((pyf, "int".to_string(), "0".to_string()));
                    }
                    Ty::F64 | Ty::FloatLit => {
                        out.push_str(&format!("        (\"{pyf}\", ctypes.c_double),\n"));
                        init_params.push((pyf, "float".to_string(), "0.0".to_string()));
                    }
                    Ty::F32 => {
                        out.push_str(&format!("        (\"{pyf}\", ctypes.c_float),\n"));
                        out.push_str(&format!("        (\"_pad_{pyf}\", ctypes.c_uint32),\n"));
                        init_params.push((pyf, "float".to_string(), "0.0".to_string()));
                    }
                    Ty::Bool => {
                        out.push_str(&format!("        (\"{pyf}\", ctypes.c_bool),\n"));
                        out.push_str(&format!("        (\"_pad_{pyf}\", ctypes.c_uint8 * 7),\n"));
                        init_params.push((pyf, "bool".to_string(), "False".to_string()));
                    }
                    _ => {
                        out.push_str(&format!("        (\"{pyf}\", ctypes.c_uint64),\n"));
                        init_params.push((pyf, "int".to_string(), "0".to_string()));
                    }
                }
            }
            out.push_str("    ]\n\n");

            // __init__
            let sig_args: Vec<String> = init_params
                .iter()
                .map(|(n, ty, def)| format!("{n}: {ty} = {def}"))
                .collect();
            if sig_args.is_empty() {
                out.push_str("    def __init__(self) -> None:\n        super().__init__()\n\n");
            } else {
                out.push_str(&format!(
                    "    def __init__(self, {}) -> None:\n        super().__init__()\n",
                    sig_args.join(", ")
                ));
                for (n, _, _) in &init_params {
                    out.push_str(&format!("        self.{n} = {n}\n"));
                }
                out.push('\n');
            }

            // __repr__
            let repr_parts: Vec<String> = init_params
                .iter()
                .map(|(n, _, _)| format!("{n}={{self.{n}!r}}"))
                .collect();
            out.push_str(&format!(
                "    def __repr__(self) -> str:\n        return f\"{sname}({})\"\n\n",
                repr_parts.join(", ")
            ));

            // __eq__
            let eq_parts: Vec<String> = init_params
                .iter()
                .map(|(n, _, _)| format!("self.{n} == other.{n}"))
                .collect();
            let eq_expr = if eq_parts.is_empty() {
                "True".to_string()
            } else {
                eq_parts.join(" and ")
            };
            out.push_str(&format!(
                "    def __eq__(self, other: object) -> bool:\n        if not isinstance(other, {sname}):\n            return NotImplemented\n        return {eq_expr}\n\n"
            ));
        }
    }

    // Bind raw C-ABI symbols with exact `argtypes` / `restype`
    for (export_name, sig) in &exported_fns {
        let mut argtypes: Vec<String> = Vec::new();
        let restype: String = match &sig.ret {
            Ty::Struct(sname) => {
                if is_opaque_handle(&checked.structs, sname) {
                    argtypes.push(format!("ctypes.POINTER(_{sname}Raw)"));
                } else {
                    argtypes.push(format!("ctypes.POINTER({sname})"));
                }
                "None".to_string()
            }
            Ty::SliceU8 | Ty::Slice(_) | Ty::Str => {
                argtypes.push("ctypes.POINTER(_FlintSlice)".to_string());
                "None".to_string()
            }
            other => scalar_ctypes(other).to_string(),
        };

        for (_, _, pty) in &sig.params {
            match pty {
                Ty::SliceU8 | Ty::Str | Ty::Slice(_) => {
                    argtypes.push("ctypes.c_void_p".to_string());
                    argtypes.push("ctypes.c_size_t".to_string());
                }
                Ty::Array(_, _) | Ty::Buf(_) => {
                    argtypes.push("ctypes.c_void_p".to_string());
                }
                Ty::Struct(sname) => {
                    if is_opaque_handle(&checked.structs, sname) {
                        argtypes.push(format!("ctypes.POINTER(_{sname}Raw)"));
                    } else {
                        argtypes.push(format!("ctypes.POINTER({sname})"));
                    }
                }
                Ty::Enum(_) => {
                    argtypes.push("ctypes.c_uint64".to_string());
                    argtypes.push("ctypes.c_uint64".to_string());
                }
                Ty::Void => {}
                other => {
                    argtypes.push(scalar_ctypes(other).to_string());
                }
            }
        }

        out.push_str(&format!(
            "_fn_{export_name} = getattr(_LIB, \"{export_name}\")\n_fn_{export_name}.argtypes = [{args}]\n_fn_{export_name}.restype = {restype}\n",
            args = argtypes.join(", ")
        ));
    }
    out.push('\n');

    // Emit Pythonic typed wrapper functions
    for (export_name, sig) in &exported_fns {
        let py_fn_name = escape_py_ident(export_name);
        public_all.push(py_fn_name.clone());

        let mut py_params: Vec<String> = Vec::new();
        let mut doc_params: Vec<String> = Vec::new();
        for (mode, pname, pty) in &sig.params {
            if *pty == Ty::Void {
                continue;
            }
            let pyp = escape_py_ident(pname);
            let mode_prefix = match mode {
                ParamMode::Borrow => "",
                ParamMode::Inout => "inout ",
                ParamMode::Move => "move ",
            };
            doc_params.push(format!("{mode_prefix}{pname}: {}", flint_ty_display(pty)));

            let py_ty = match pty {
                Ty::Str => "Union[str, BufferLike]".to_string(),
                Ty::SliceU8 | Ty::Slice(_) | Ty::Array(_, _) => "BufferLike".to_string(),
                Ty::Struct(sname) => sname.clone(),
                Ty::Buf(_) => "int".to_string(),
                Ty::Enum(_) => "Tuple[int, int]".to_string(),
                other => scalar_py_hint(other).to_string(),
            };
            py_params.push(format!("{pyp}: {py_ty}"));
        }

        let py_ret = match &sig.ret {
            Ty::Struct(sname) => sname.clone(),
            Ty::SliceU8 | Ty::Str => "bytes".to_string(),
            Ty::Slice(_) => "memoryview".to_string(),
            other => scalar_py_hint(other).to_string(),
        };

        out.push_str(&format!(
            "def {py_fn_name}({params}) -> {py_ret}:\n    \"\"\"Flint `@export fn {export_name}({doc_p}) -> {doc_r}`.\"\"\"\n",
            params = py_params.join(", "),
            doc_p = doc_params.join(", "),
            doc_r = flint_ty_display(&sig.ret),
        ));

        let mut guards: Vec<String> = Vec::new();
        let mut call_args: Vec<String> = Vec::new();
        let mut consumed_handles: Vec<String> = Vec::new();

        // Pre-call sret allocation if returning Struct or Slice
        match &sig.ret {
            Ty::Struct(sname) => {
                if is_opaque_handle(&checked.structs, sname) {
                    out.push_str(&format!("    _out = _{sname}Raw()\n"));
                } else {
                    out.push_str(&format!("    _out = {sname}()\n"));
                }
                call_args.push("ctypes.byref(_out)".to_string());
            }
            Ty::SliceU8 | Ty::Slice(_) | Ty::Str => {
                out.push_str("    _out = _FlintSlice()\n");
                call_args.push("ctypes.byref(_out)".to_string());
            }
            _ => {}
        }

        // Marshal parameters
        for (idx, (mode, pname, pty)) in sig.params.iter().enumerate() {
            if *pty == Ty::Void {
                continue;
            }
            let pyp = escape_py_ident(pname);
            let writable = matches!(mode, ParamMode::Inout | ParamMode::Move);
            match pty {
                Ty::Str => {
                    let (es, tc, npk, _) = slice_elem_spec(&Ty::U8);
                    out.push_str(&format!(
                        "    _s{idx} = {pyp}.encode(\"utf-8\") if isinstance({pyp}, str) else {pyp}\n    _p{idx}, _n{idx}, _g{idx} = _acquire_slice(_s{idx}, {es}, {tc}, {npk}, {w})\n",
                        w = if writable { "True" } else { "False" }
                    ));
                    guards.push(format!("_g{idx}"));
                    call_args.push(format!("_p{idx}"));
                    call_args.push(format!("_n{idx}"));
                }
                Ty::SliceU8 => {
                    let (es, tc, npk, _) = slice_elem_spec(&Ty::U8);
                    out.push_str(&format!(
                        "    _p{idx}, _n{idx}, _g{idx} = _acquire_slice({pyp}, {es}, {tc}, {npk}, {w})\n",
                        w = if writable { "True" } else { "False" }
                    ));
                    guards.push(format!("_g{idx}"));
                    call_args.push(format!("_p{idx}"));
                    call_args.push(format!("_n{idx}"));
                }
                Ty::Slice(elem) => {
                    let (es, tc, npk, _) = slice_elem_spec(elem);
                    out.push_str(&format!(
                        "    _p{idx}, _n{idx}, _g{idx} = _acquire_slice({pyp}, {es}, {tc}, {npk}, {w})\n",
                        w = if writable { "True" } else { "False" }
                    ));
                    guards.push(format!("_g{idx}"));
                    call_args.push(format!("_p{idx}"));
                    call_args.push(format!("_n{idx}"));
                }
                Ty::Array(elem, expected_len) => {
                    let (es, tc, npk, _) = slice_elem_spec(elem);
                    out.push_str(&format!(
                        "    _p{idx}, _n{idx}, _g{idx} = _acquire_slice({pyp}, {es}, {tc}, {npk}, {w})\n    if _n{idx} < {expected_len}:\n        _release_slice(_g{idx})\n        raise ValueError(f\"array `{pname}` requires at least {expected_len} elements, got {{_n{idx}}}\")\n",
                        w = if writable { "True" } else { "False" }
                    ));
                    guards.push(format!("_g{idx}"));
                    call_args.push(format!("_p{idx}"));
                }
                Ty::Struct(sname) => {
                    if is_opaque_handle(&checked.structs, sname) {
                        call_args.push(format!("{pyp}._as_ptr()"));
                        if *mode == ParamMode::Move {
                            consumed_handles.push(pyp);
                        }
                    } else {
                        call_args.push(format!("ctypes.byref({pyp})"));
                    }
                }
                Ty::Enum(_) => {
                    call_args.push(format!("{pyp}[0]"));
                    call_args.push(format!("{pyp}[1]"));
                }
                _ => {
                    call_args.push(pyp);
                }
            }
        }

        let indent = if guards.is_empty() {
            "    "
        } else {
            out.push_str("    try:\n");
            "        "
        };

        // Emit Python-level `requires` precondition checks so invalid calls from Python
        // raise a clean `ValueError` (naming the function and failed condition) instead of
        // terminating the Python interpreter via the native trap.
        if let Some(f) = prog.items.iter().find_map(|it| match it {
            Item::Fn(fd) if fd.export_name().as_deref() == Some(export_name.as_str()) => Some(fd),
            _ => None,
        }) {
            if !f.requires.is_empty() {
                let mut slice_len_vars: std::collections::BTreeMap<String, String> =
                    std::collections::BTreeMap::new();
                for (idx, (_, pname, pty)) in sig.params.iter().enumerate() {
                    if matches!(pty, Ty::Str | Ty::SliceU8 | Ty::Slice(_) | Ty::Array(_, _)) {
                        slice_len_vars.insert(pname.clone(), format!("_n{idx}"));
                    }
                }
                for req in &f.requires {
                    if let Some((py_cond, readable)) = render_py_requires_expr(req, &slice_len_vars)
                    {
                        let msg = format!(
                            "Flint precondition failed in `{export_name}`: requires {readable}"
                        );
                        out.push_str(&format!(
                            "{indent}if not ({py_cond}):\n{indent}    raise ValueError({msg:?})\n"
                        ));
                    }
                }
            }
        }

        let call_expr = format!("_fn_{export_name}({})", call_args.join(", "));
        if matches!(sig.ret, Ty::Void | Ty::Struct(_) | Ty::SliceU8 | Ty::Slice(_) | Ty::Str) {
            out.push_str(&format!("{indent}{call_expr}\n"));
        } else {
            out.push_str(&format!("{indent}_res = {call_expr}\n"));
        }
        for ch in &consumed_handles {
            out.push_str(&format!("{indent}{ch}._closed = True\n"));
        }

        // Return value conversion
        match &sig.ret {
            Ty::Void => {}
            Ty::Struct(sname) => {
                if is_opaque_handle(&checked.structs, sname) {
                    out.push_str(&format!("{indent}return {sname}(_out)\n"));
                } else {
                    out.push_str(&format!("{indent}return _out\n"));
                }
            }
            Ty::SliceU8 | Ty::Str => {
                out.push_str(&format!(
                    "{indent}return ctypes.string_at(_out.ptr, _out.len) if (_out.ptr and _out.len) else b\"\"\n"
                ));
            }
            Ty::Slice(elem) => {
                let (_, _, _, ct) = slice_elem_spec(elem);
                out.push_str(&format!(
                    "{indent}return memoryview(({ct} * _out.len).from_address(_out.ptr)) if (_out.ptr and _out.len) else memoryview(b\"\")\n"
                ));
            }
            Ty::Bool => {
                out.push_str(&format!("{indent}return bool(_res)\n"));
            }
            _ => {
                out.push_str(&format!("{indent}return _res\n"));
            }
        }

        if !guards.is_empty() {
            out.push_str("    finally:\n");
            for g in guards.iter().rev() {
                out.push_str(&format!("        _release_slice({g})\n"));
            }
        }
        out.push('\n');
    }

    let all_items: Vec<String> = public_all.iter().map(|s| format!("\"{s}\"")).collect();
    out.push_str(&format!("__all__ = [{}]\n", all_items.join(", ")));
    out
}

fn render_py_requires_expr(
    expr: &flint_syntax::Expr,
    slice_len_vars: &std::collections::BTreeMap<String, String>,
) -> Option<(String, String)> {
    use flint_syntax::{BinOp, ExprKind};
    match &expr.kind {
        ExprKind::Int(v) => Some((v.to_string(), v.to_string())),
        ExprKind::Byte(b) => Some((b.to_string(), b.to_string())),
        ExprKind::Bool(b) => Some((
            if *b { "True".to_string() } else { "False".to_string() },
            if *b { "true".to_string() } else { "false".to_string() },
        )),
        ExprKind::Var(n) => Some((escape_py_ident(n), n.clone())),
        ExprKind::Field { base, field } if field == "len" => {
            if let ExprKind::Var(n) = &base.kind {
                if let Some(len_var) = slice_len_vars.get(n) {
                    return Some((len_var.clone(), format!("{n}.len")));
                }
                return Some((format!("len({})", escape_py_ident(n)), format!("{n}.len")));
            }
            None
        }
        ExprKind::Index { .. } => None,
        ExprKind::Not(inner) => {
            let (p, r) = render_py_requires_expr(inner, slice_len_vars)?;
            Some((format!("(not ({p}))"), format!("!({r})")))
        }
        ExprKind::Neg(inner) => {
            let (p, r) = render_py_requires_expr(inner, slice_len_vars)?;
            Some((format!("(-({p}))"), format!("-({r})")))
        }
        ExprKind::Cast { .. } => None,
        ExprKind::Call { callee, args, .. } => match (callee.as_str(), args.as_slice()) {
            ("min" | "max", [a, b]) => {
                let (ap, ar) = render_py_requires_expr(&a.expr, slice_len_vars)?;
                let (bp, br) = render_py_requires_expr(&b.expr, slice_len_vars)?;
                Some((format!("{callee}({ap}, {bp})"), format!("{callee}({ar}, {br})")))
            }
            ("trailing_zeros", [a]) => {
                let (ap, ar) = render_py_requires_expr(&a.expr, slice_len_vars)?;
                Some((
                    format!("(64 if ({ap}) == 0 else (({ap}) & -({ap})).bit_length() - 1)"),
                    format!("trailing_zeros({ar})"),
                ))
            }
            _ => None,
        },
        ExprKind::Binary { op, lhs, rhs } => {
            let (lp, lr) = render_py_requires_expr(lhs, slice_len_vars)?;
            let (rp, rr) = render_py_requires_expr(rhs, slice_len_vars)?;
            let (py_op, fl_op) = match op {
                BinOp::Add => ("+", "+"),
                BinOp::Sub => ("-", "-"),
                BinOp::Mul => ("*", "*"),
                BinOp::Eq => ("==", "=="),
                BinOp::Ne => ("!=", "!="),
                BinOp::Lt => ("<", "<"),
                BinOp::Le => ("<=", "<="),
                BinOp::Gt => (">", ">"),
                BinOp::Ge => (">=", ">="),
                BinOp::And => ("and", "&&"),
                BinOp::Or => ("or", "||"),
                BinOp::Div
                | BinOp::Mod
                | BinOp::BitAnd
                | BinOp::BitOr
                | BinOp::BitXor
                | BinOp::Shl
                | BinOp::Shr
                | BinOp::Implies => return None,
            };
            Some((format!("({lp} {py_op} {rp})"), format!("{lr} {fl_op} {rr}")))
        }
        _ => None,
    }
}
