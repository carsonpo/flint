//! Runtime-agnostic ESM (`.mjs`) and TypeScript (`.d.ts`) emitter for Flint WASM32 libraries.
//! Generates zero-dependency bindings that work identically in Node.js, Bun, Deno, and Browsers.

use flint_check::{CheckedProgram, FnSig, Ty};
use flint_ir::SsaProgram;
use flint_syntax::{Item, ParamMode, Program};
use flint_wasm::{WasmAbiSig, WasmAbiTy};
use std::collections::{BTreeMap, BTreeSet};

struct ExportedFn<'a> {
    export_name: String,
    sig: &'a FnSig,
}

fn collect_exported_fns<'a>(
    prog: &'a Program,
    checked: &'a CheckedProgram,
    ssa: &SsaProgram,
) -> Vec<ExportedFn<'a>> {
    let compiled_names: BTreeSet<&str> = ssa.funcs.iter().map(|f| f.name.as_str()).collect();
    let has_explicit = prog
        .items
        .iter()
        .any(|it| matches!(it, Item::Fn(f) if !f.is_spec && f.export_name().is_some()));

    let mut out = Vec::new();
    for item in &prog.items {
        let Item::Fn(f) = item else { continue };
        if f.is_spec || !compiled_names.contains(f.name.as_str()) {
            continue;
        }
        let export_name = if let Some(en) = f.export_name() {
            en
        } else if !has_explicit && !f.name.starts_with("__flint_") {
            f.name.clone()
        } else {
            continue;
        };
        if let Some(sig) = checked.fns.get(&f.name) {
            out.push(ExportedFn { export_name, sig });
        }
    }
    out
}

fn flint_scalar_to_wasm_abi(ty: &Ty) -> WasmAbiTy {
    match ty {
        Ty::Void => WasmAbiTy::Void,
        Ty::Bool | Ty::U8 | Ty::U16 | Ty::U32 | Ty::Usize | Ty::RefinedUsize { .. } => {
            WasmAbiTy::I32
        }
        Ty::I8 | Ty::I16 | Ty::I32 => WasmAbiTy::I32S,
        Ty::U64 | Ty::I64 | Ty::Isize | Ty::Buf(_) => WasmAbiTy::I64,
        Ty::F32 => WasmAbiTy::F32,
        Ty::F64 | Ty::FloatLit => WasmAbiTy::F64,
        _ => WasmAbiTy::I64,
    }
}

/// Build the clean WASM32 ABI signature map for every exported function.
/// - `u8`/`u32`/`usize`/`bool` -> `i32`
/// - `u64`/`i64` -> `i64`
/// - `f32` -> `f32`, `f64` -> `f64`
/// - `Slice<T>` / `str` -> `(ptr: i32, len: i32)`
pub fn build_wasm_export_abis(
    prog: &Program,
    checked: &CheckedProgram,
    ssa: &SsaProgram,
) -> BTreeMap<String, WasmAbiSig> {
    let mut map = BTreeMap::new();
    for ef in collect_exported_fns(prog, checked, ssa) {
        let mut params = Vec::new();
        let ret = match &ef.sig.ret {
            Ty::Struct(_) | Ty::SliceU8 | Ty::Slice(_) | Ty::Str => {
                params.push(WasmAbiTy::I32); // hidden __sret pointer
                WasmAbiTy::Void
            }
            other => flint_scalar_to_wasm_abi(other),
        };
        for (_, _, pty) in &ef.sig.params {
            match pty {
                Ty::SliceU8 | Ty::Str | Ty::Slice(_) => {
                    params.push(WasmAbiTy::I32);
                    params.push(WasmAbiTy::I32);
                }
                Ty::Array(_, _) | Ty::Struct(_) => params.push(WasmAbiTy::I32),
                Ty::Enum(_) => {
                    params.push(WasmAbiTy::I64);
                    params.push(WasmAbiTy::I64);
                }
                Ty::Void => {}
                other => params.push(flint_scalar_to_wasm_abi(other)),
            }
        }
        map.insert(ef.export_name, WasmAbiSig { params, ret });
    }
    map
}

#[derive(Clone, Copy)]
enum TypedSliceKind {
    I8,
    I16,
    U16,
    I32,
    U32,
    U64,
    I64,
    F32,
    F64,
}

impl TypedSliceKind {
    fn from_elem(ty: &Ty) -> Option<Self> {
        match ty {
            Ty::I8 => Some(Self::I8),
            Ty::I16 => Some(Self::I16),
            Ty::U16 => Some(Self::U16),
            Ty::I32 => Some(Self::I32),
            Ty::U32 | Ty::RefinedUsize { .. } => Some(Self::U32),
            Ty::U64 | Ty::Usize => Some(Self::U64),
            Ty::I64 | Ty::Isize => Some(Self::I64),
            Ty::F32 => Some(Self::F32),
            Ty::F64 | Ty::FloatLit => Some(Self::F64),
            _ => None,
        }
    }

    fn ctor_name(self) -> &'static str {
        match self {
            Self::I8 => "Int8Array",
            Self::I16 => "Int16Array",
            Self::U16 => "Uint16Array",
            Self::I32 => "Int32Array",
            Self::U32 => "Uint32Array",
            Self::U64 => "BigUint64Array",
            Self::I64 => "BigInt64Array",
            Self::F32 => "Float32Array",
            Self::F64 => "Float64Array",
        }
    }
}

fn is_byte_slice(ty: &Ty) -> bool {
    match ty {
        Ty::SliceU8 | Ty::Str => true,
        Ty::Slice(inner) => matches!(inner.as_ref(), Ty::U8),
        _ => false,
    }
}

fn safe_js_param(name: &str) -> String {
    match name {
        "break" | "case" | "catch" | "class" | "const" | "continue" | "debugger" | "default"
        | "delete" | "do" | "else" | "enum" | "export" | "extends" | "false" | "finally"
        | "for" | "function" | "if" | "import" | "in" | "instanceof" | "let" | "new" | "null"
        | "return" | "super" | "switch" | "this" | "throw" | "true" | "try" | "typeof" | "var"
        | "void" | "while" | "with" | "yield" | "await" | "static" | "implements" | "interface"
        | "package" | "private" | "protected" | "public" | "arguments" | "eval" | "wasm"
        | "memory" | "alloc" | "free" => format!("{name}_"),
        _ => name.to_string(),
    }
}

fn escape_js_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c => out.push(c),
        }
    }
    out
}

fn emit_fn_body(
    ef: &ExportedFn<'_>,
    indent: &str,
    wasm_ref: &str,
    mem_ref: &str,
    out: &mut String,
) {
    let mut js_args = Vec::new();
    let mut wasm_args = Vec::new();

    // Track staged slice allocations so we always free in reverse order in `finally`.
    enum StagedSlice {
        Bytes {
            idx: usize,
            js_param: String,
            is_inout: bool,
        },
        Typed {
            idx: usize,
            js_param: String,
            kind: TypedSliceKind,
            is_inout: bool,
        },
    }
    let mut staged: Vec<StagedSlice> = Vec::new();

    for (i, (mode, pname, pty)) in ef.sig.params.iter().enumerate() {
        if *pty == Ty::Void {
            continue;
        }
        let jp = safe_js_param(pname);
        let is_inout = matches!(mode, ParamMode::Inout);
        js_args.push(jp.clone());

        if is_byte_slice(pty) {
            staged.push(StagedSlice::Bytes { idx: i, js_param: jp, is_inout });
            wasm_args.push(format!("_p{i}"));
            wasm_args.push(format!("_l{i}"));
        } else if let Ty::Slice(inner) = pty {
            if let Some(kind) = TypedSliceKind::from_elem(inner) {
                staged.push(StagedSlice::Typed { idx: i, js_param: jp, kind, is_inout });
                wasm_args.push(format!("_p{i}"));
                wasm_args.push(format!("_l{i}"));
            } else {
                wasm_args.push(format!("{jp}_ptr"));
                wasm_args.push(format!("{jp}_len"));
            }
        } else {
            match pty {
                Ty::Bool => wasm_args.push(format!("({jp} ? 1 : 0)")),
                Ty::I8 => wasm_args.push(format!("(({jp} << 24) >> 24)")),
                Ty::U8 => wasm_args.push(format!("({jp} & 0xff)")),
                Ty::I16 => wasm_args.push(format!("(({jp} << 16) >> 16)")),
                Ty::U16 => wasm_args.push(format!("({jp} & 0xffff)")),
                Ty::I32 => wasm_args.push(format!("({jp} | 0)")),
                Ty::U32 | Ty::Usize | Ty::RefinedUsize { .. } => {
                    wasm_args.push(format!("({jp} >>> 0)"))
                }
                Ty::U64 | Ty::I64 | Ty::Isize => wasm_args.push(format!("BigInt({jp})")),
                Ty::Enum(_) => {
                    wasm_args.push(format!("BigInt({jp}.tag)"));
                    wasm_args.push(format!("BigInt({jp}.payload ?? 0n)"));
                }
                _ => wasm_args.push(jp),
            }
        }
    }

    let ename = &ef.export_name;
    let call_expr = format!("{wasm_ref}.{ename}({})", wasm_args.join(", "));
    let converted_call = match &ef.sig.ret {
        Ty::Void => call_expr.clone(),
        Ty::Bool => format!("({call_expr} !== 0)"),
        Ty::I8 => format!("(({call_expr} << 24) >> 24)"),
        Ty::U8 => format!("({call_expr} & 0xff)"),
        Ty::I16 => format!("(({call_expr} << 16) >> 16)"),
        Ty::U16 => format!("({call_expr} & 0xffff)"),
        Ty::I32 => format!("({call_expr} | 0)"),
        Ty::U32 | Ty::Usize | Ty::RefinedUsize { .. } => format!("({call_expr} >>> 0)"),
        Ty::U64 => format!("BigInt.asUintN(64, {call_expr})"),
        _ => call_expr.clone(),
    };

    if staged.is_empty() {
        if ef.sig.ret == Ty::Void {
            out.push_str(&format!("{indent}{converted_call};\n"));
        } else {
            out.push_str(&format!("{indent}return {converted_call};\n"));
        }
        return;
    }

    // Declare staging locals before `try` so `finally` always sees them even on partial failure.
    for st in &staged {
        match st {
            StagedSlice::Bytes { idx, .. } => {
                out.push_str(&format!("{indent}let _p{idx} = 0, _l{idx} = 0;\n"));
            }
            StagedSlice::Typed { idx, .. } => {
                out.push_str(&format!("{indent}let _p{idx} = 0, _l{idx} = 0, _b{idx} = 0;\n"));
            }
        }
    }

    out.push_str(&format!("{indent}try {{\n"));
    let i2 = format!("{indent}  ");
    for st in &staged {
        match st {
            StagedSlice::Bytes { idx, js_param, is_inout } => {
                if *is_inout {
                    out.push_str(&format!("{i2}const _u{idx} = _toBytes({js_param});\n"));
                    out.push_str(&format!(
                        "{i2}[_p{idx}, _l{idx}] = _stageBytes({wasm_ref}, {mem_ref}, _u{idx});\n"
                    ));
                } else {
                    out.push_str(&format!(
                        "{i2}[_p{idx}, _l{idx}] = _stageBytes({wasm_ref}, {mem_ref}, _toBytes({js_param}));\n"
                    ));
                }
            }
            StagedSlice::Typed { idx, js_param, kind, .. } => {
                let ctor = kind.ctor_name();
                out.push_str(&format!(
                    "{i2}[_p{idx}, _l{idx}, _b{idx}] = _stageTyped({wasm_ref}, {mem_ref}, {js_param}, {ctor}, \"{ctor}\");\n"
                ));
            }
        }
    }

    let has_inout = staged.iter().any(|s| match s {
        StagedSlice::Bytes { is_inout, .. } | StagedSlice::Typed { is_inout, .. } => *is_inout,
    });

    if has_inout {
        if ef.sig.ret == Ty::Void {
            out.push_str(&format!("{i2}{converted_call};\n"));
        } else {
            out.push_str(&format!("{i2}const _res = {converted_call};\n"));
        }
        for st in &staged {
            match st {
                StagedSlice::Bytes { idx, js_param, is_inout: true } => {
                    out.push_str(&format!(
                        "{i2}if (typeof {js_param} !== \"string\" && _p{idx} !== 0) _u{idx}.set(new Uint8Array({mem_ref}.buffer, _p{idx}, _l{idx}));\n"
                    ));
                }
                StagedSlice::Typed { idx, js_param, is_inout: true, .. } => {
                    out.push_str(&format!(
                        "{i2}if (_p{idx} !== 0) new Uint8Array({js_param}.buffer, {js_param}.byteOffset, _b{idx}).set(new Uint8Array({mem_ref}.buffer, _p{idx}, _b{idx}));\n"
                    ));
                }
                _ => {}
            }
        }
        if ef.sig.ret != Ty::Void {
            out.push_str(&format!("{i2}return _res;\n"));
        }
    } else if ef.sig.ret == Ty::Void {
        out.push_str(&format!("{i2}{converted_call};\n"));
    } else {
        out.push_str(&format!("{i2}return {converted_call};\n"));
    }

    out.push_str(&format!("{indent}}} finally {{\n"));
    // Free in reverse allocation order to hit O(1) bump-tail rollback in `__flint_free`.
    for st in staged.iter().rev() {
        match st {
            StagedSlice::Bytes { idx, .. } => {
                out.push_str(&format!(
                    "{i2}if (_p{idx} !== 0) {wasm_ref}.__flint_free(_p{idx}, _l{idx});\n"
                ));
            }
            StagedSlice::Typed { idx, .. } => {
                out.push_str(&format!(
                    "{i2}if (_p{idx} !== 0) {wasm_ref}.__flint_free(_p{idx}, _b{idx});\n"
                ));
            }
        }
    }
    out.push_str(&format!("{indent}}}\n"));
}

/// Generate a zero-dependency, runtime-agnostic ESM (`.mjs`) module for Node.js, Bun, Deno, and Browsers.
pub fn generate_js_module(
    prog: &Program,
    checked: &CheckedProgram,
    ssa: &SsaProgram,
    wasm_filename: &str,
) -> String {
    let exports = collect_exported_fns(prog, checked, ssa);
    let uses_byte_slice = exports.iter().any(|ef| {
        ef.sig.params.iter().any(|(_, _, pty)| is_byte_slice(pty))
    });
    let uses_typed_slice = exports.iter().any(|ef| {
        ef.sig.params.iter().any(|(_, _, pty)| {
            matches!(pty, Ty::Slice(inner) if TypedSliceKind::from_elem(inner).is_some())
        })
    });

    let mut out = String::new();
    out.push_str("// Auto-generated by Flint (`flint build --emit js`).\n");
    out.push_str("// Zero-dependency ESM bindings for Node.js, Bun, Deno, and Browsers.\n\n");

    let escaped_wasm = escape_js_str(wasm_filename);
    out.push_str(&format!(
        "const _wasmUrl = new URL(\"./{escaped_wasm}\", import.meta.url);\n\n"
    ));

    out.push_str(
        "async function _loadWasmBytes(url) {\n\
         \x20 if (\n\
         \x20   typeof process !== \"undefined\" &&\n\
         \x20   process.versions &&\n\
         \x20   (process.versions.node || process.versions.bun)\n\
         \x20 ) {\n\
         \x20   const { readFileSync } = await import(\"node:fs\");\n\
         \x20   return readFileSync(url);\n\
         \x20 }\n\
         \x20 if (\n\
         \x20   typeof Deno !== \"undefined\" &&\n\
         \x20   typeof Deno.readFile === \"function\" &&\n\
         \x20   url.protocol === \"file:\"\n\
         \x20 ) {\n\
         \x20   return await Deno.readFile(url);\n\
         \x20 }\n\
         \x20 const resp = await fetch(url);\n\
         \x20 if (!resp.ok) {\n\
         \x20   throw new Error(`Failed to load WASM module from ${url}: ${resp.status} ${resp.statusText}`);\n\
         \x20 }\n\
         \x20 return await resp.arrayBuffer();\n\
         }\n\n",
    );

    if uses_byte_slice {
        out.push_str(
            "const _encoder = new TextEncoder();\n\n\
             function _toBytes(input) {\n\
             \x20 if (typeof input === \"string\") return _encoder.encode(input);\n\
             \x20 if (input instanceof Uint8Array) return input;\n\
             \x20 if (input instanceof ArrayBuffer) return new Uint8Array(input);\n\
             \x20 if (ArrayBuffer.isView(input)) {\n\
             \x20   return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);\n\
             \x20 }\n\
             \x20 throw new TypeError(\"Expected Uint8Array, ArrayBuffer, Buffer, or string for Slice<u8>\");\n\
             }\n\n\
             function _stageBytes(w, mem, u8) {\n\
             \x20 const len = u8.byteLength;\n\
             \x20 if (len === 0) return [0, 0];\n\
             \x20 const ptr = w.__flint_alloc(len);\n\
             \x20 new Uint8Array(mem.buffer, ptr, len).set(u8);\n\
             \x20 return [ptr, len];\n\
             }\n\n",
        );
    }

    if uses_typed_slice {
        out.push_str(
            "function _stageTyped(w, mem, arr, Ctor, typeName) {\n\
             \x20 if (!(arr instanceof Ctor)) {\n\
             \x20   throw new TypeError(`Expected ${typeName} for typed slice parameter`);\n\
             \x20 }\n\
             \x20 const len = arr.length;\n\
             \x20 const byteLen = arr.byteLength;\n\
             \x20 if (byteLen === 0) return [0, 0, 0];\n\
             \x20 const ptr = w.__flint_alloc(byteLen);\n\
             \x20 new Uint8Array(mem.buffer, ptr, byteLen).set(\n\
             \x20   new Uint8Array(arr.buffer, arr.byteOffset, byteLen),\n\
             \x20 );\n\
             \x20 return [ptr, len, byteLen];\n\
             }\n\n",
        );
    }

    out.push_str("const _wasmBytes = await _loadWasmBytes(_wasmUrl);\n");

    if ssa.imports.is_empty() {
        out.push_str(
            "const { instance: _instance } = await WebAssembly.instantiate(_wasmBytes, {});\n\n\
             export const wasm = _instance.exports;\n\
             export const memory = wasm.memory;\n\
             export const alloc = (size) => wasm.__flint_alloc(size);\n\
             export const free = (ptr, size) => wasm.__flint_free(ptr, size);\n",
        );

        for ef in &exports {
            let params: Vec<String> = ef
                .sig
                .params
                .iter()
                .filter(|(_, _, pty)| *pty != Ty::Void)
                .map(|(_, pname, _)| safe_js_param(pname))
                .collect();
            out.push_str(&format!(
                "\nexport function {}({}) {{\n",
                ef.export_name,
                params.join(", ")
            ));
            emit_fn_body(ef, "  ", "wasm", "memory", &mut out);
            out.push_str("}\n");
        }
    } else {
        out.push_str(
            "\nexport async function instantiate(imports = {}) {\n\
             \x20 const { instance } = await WebAssembly.instantiate(_wasmBytes, imports);\n\
             \x20 const wasm = instance.exports;\n\
             \x20 const memory = wasm.memory;\n\
             \x20 const alloc = (size) => wasm.__flint_alloc(size);\n\
             \x20 const free = (ptr, size) => wasm.__flint_free(ptr, size);\n",
        );
        for ef in &exports {
            let params: Vec<String> = ef
                .sig
                .params
                .iter()
                .filter(|(_, _, pty)| *pty != Ty::Void)
                .map(|(_, pname, _)| safe_js_param(pname))
                .collect();
            out.push_str(&format!(
                "\x20 function {}({}) {{\n",
                ef.export_name,
                params.join(", ")
            ));
            emit_fn_body(ef, "    ", "wasm", "memory", &mut out);
            out.push_str("  }\n");
        }
        let mut names: Vec<String> = vec![
            "wasm".to_string(),
            "memory".to_string(),
            "alloc".to_string(),
            "free".to_string(),
        ];
        for ef in &exports {
            names.push(ef.export_name.clone());
        }
        out.push_str(&format!("  return {{ {} }};\n}}\n", names.join(", ")));
    }

    out
}

fn ts_param_ty(ty: &Ty) -> &'static str {
    if is_byte_slice(ty) {
        return "ByteSliceInput";
    }
    match ty {
        Ty::Bool => "boolean",
        Ty::I8
        | Ty::U8
        | Ty::I16
        | Ty::U16
        | Ty::I32
        | Ty::U32
        | Ty::Usize
        | Ty::RefinedUsize { .. }
        | Ty::F32
        | Ty::F64
        | Ty::FloatLit => "number",
        Ty::U64 | Ty::I64 | Ty::Isize => "bigint | number",
        Ty::Slice(inner) => match TypedSliceKind::from_elem(inner) {
            Some(TypedSliceKind::I8) => "Int8Array",
            Some(TypedSliceKind::I16) => "Int16Array",
            Some(TypedSliceKind::U16) => "Uint16Array",
            Some(TypedSliceKind::I32) => "Int32Array",
            Some(TypedSliceKind::U32) => "Uint32Array",
            Some(TypedSliceKind::U64) => "BigUint64Array",
            Some(TypedSliceKind::I64) => "BigInt64Array",
            Some(TypedSliceKind::F32) => "Float32Array",
            Some(TypedSliceKind::F64) => "Float64Array",
            None => "ArrayBufferView",
        },
        Ty::Void => "void",
        _ => "number",
    }
}

fn ts_ret_ty(ty: &Ty) -> &'static str {
    match ty {
        Ty::Void => "void",
        Ty::Bool => "boolean",
        Ty::I8
        | Ty::U8
        | Ty::I16
        | Ty::U16
        | Ty::I32
        | Ty::U32
        | Ty::Usize
        | Ty::RefinedUsize { .. }
        | Ty::F32
        | Ty::F64
        | Ty::FloatLit => "number",
        Ty::U64 | Ty::I64 | Ty::Isize => "bigint",
        _ => "number",
    }
}

fn wasm_abi_to_ts(ty: WasmAbiTy) -> &'static str {
    match ty {
        WasmAbiTy::I32 | WasmAbiTy::I32S | WasmAbiTy::F32 | WasmAbiTy::F64 => "number",
        WasmAbiTy::I64 => "bigint",
        WasmAbiTy::Void => "void",
    }
}

/// Generate TypeScript declarations (`.d.ts`) matching `generate_js_module`.
pub fn generate_ts_defs(prog: &Program, checked: &CheckedProgram, ssa: &SsaProgram) -> String {
    let exports = collect_exported_fns(prog, checked, ssa);
    let abis = build_wasm_export_abis(prog, checked, ssa);
    let uses_byte_slice = exports.iter().any(|ef| {
        ef.sig.params.iter().any(|(_, _, pty)| is_byte_slice(pty))
    });

    let mut out = String::new();
    out.push_str("// Auto-generated TypeScript declarations by Flint (`flint build --emit js`).\n\n");

    if uses_byte_slice {
        out.push_str(
            "export type ByteSliceInput = Uint8Array | ArrayBuffer | ArrayBufferView | string;\n\n",
        );
    }

    out.push_str("export interface FlintWasmExports {\n");
    out.push_str("  readonly memory: WebAssembly.Memory;\n");
    out.push_str("  __flint_alloc(size: number): number;\n");
    out.push_str("  __flint_free(ptr: number, size: number): void;\n");
    out.push_str("  __flint_reset_heap(): void;\n");
    for ef in &exports {
        if let Some(abi) = abis.get(&ef.export_name) {
            let mut raw_params = Vec::new();
            let mut arg_idx = 0usize;
            for (_, pname, pty) in &ef.sig.params {
                if *pty == Ty::Void {
                    continue;
                }
                let jp = safe_js_param(pname);
                match pty {
                    Ty::SliceU8 | Ty::Str | Ty::Slice(_) => {
                        let t0 = abi.params.get(arg_idx).copied().unwrap_or(WasmAbiTy::I32);
                        let t1 = abi.params.get(arg_idx + 1).copied().unwrap_or(WasmAbiTy::I32);
                        raw_params.push(format!("{jp}_ptr: {}", wasm_abi_to_ts(t0)));
                        raw_params.push(format!("{jp}_len: {}", wasm_abi_to_ts(t1)));
                        arg_idx += 2;
                    }
                    Ty::Enum(_) => {
                        let t0 = abi.params.get(arg_idx).copied().unwrap_or(WasmAbiTy::I64);
                        let t1 = abi.params.get(arg_idx + 1).copied().unwrap_or(WasmAbiTy::I64);
                        raw_params.push(format!("{jp}_tag: {}", wasm_abi_to_ts(t0)));
                        raw_params.push(format!("{jp}_pay: {}", wasm_abi_to_ts(t1)));
                        arg_idx += 2;
                    }
                    _ => {
                        let t0 = abi.params.get(arg_idx).copied().unwrap_or(WasmAbiTy::I32);
                        raw_params.push(format!("{jp}: {}", wasm_abi_to_ts(t0)));
                        arg_idx += 1;
                    }
                }
            }
            out.push_str(&format!(
                "  {}({}): {};\n",
                ef.export_name,
                raw_params.join(", "),
                wasm_abi_to_ts(abi.ret)
            ));
        }
    }
    out.push_str("}\n\n");

    if ssa.imports.is_empty() {
        out.push_str("export const wasm: FlintWasmExports;\n");
        out.push_str("export const memory: WebAssembly.Memory;\n");
        out.push_str("export function alloc(size: number): number;\n");
        out.push_str("export function free(ptr: number, size: number): void;\n");
        if !exports.is_empty() {
            out.push('\n');
        }
        for ef in &exports {
            let params: Vec<String> = ef
                .sig
                .params
                .iter()
                .filter(|(_, _, pty)| *pty != Ty::Void)
                .map(|(_, pname, pty)| format!("{}: {}", safe_js_param(pname), ts_param_ty(pty)))
                .collect();
            out.push_str(&format!(
                "export function {}({}): {};\n",
                ef.export_name,
                params.join(", "),
                ts_ret_ty(&ef.sig.ret)
            ));
        }
    } else {
        out.push_str("export interface FlintInstance {\n");
        out.push_str("  readonly wasm: FlintWasmExports;\n");
        out.push_str("  readonly memory: WebAssembly.Memory;\n");
        out.push_str("  alloc(size: number): number;\n");
        out.push_str("  free(ptr: number, size: number): void;\n");
        for ef in &exports {
            let params: Vec<String> = ef
                .sig
                .params
                .iter()
                .filter(|(_, _, pty)| *pty != Ty::Void)
                .map(|(_, pname, pty)| format!("{}: {}", safe_js_param(pname), ts_param_ty(pty)))
                .collect();
            out.push_str(&format!(
                "  {}({}): {};\n",
                ef.export_name,
                params.join(", "),
                ts_ret_ty(&ef.sig.ret)
            ));
        }
        out.push_str("}\n\n");
        out.push_str(
            "export function instantiate(imports?: WebAssembly.Imports): Promise<FlintInstance>;\n",
        );
    }

    out
}
