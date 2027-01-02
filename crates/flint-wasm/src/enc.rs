//! Direct `flint-ir` SSA -> WebAssembly 1.0 + SIMD128 binary emitter.
//! Supports shadow-stack `Alloca`, active data strings (`StrPtr`), bump `Alloc`,
//! `Check` traps, and structured zero-overhead `while`/`for`/`break`/`continue`/`if`.

use flint_ir::{
    AtomicWidth, BlockId, SsaBinOp, SsaBlock, SsaFBinOp, SsaFCastKind, SsaFCmpOp, SsaFUnaryOp,
    SsaFn, SsaInst, SsaProgram, SsaTy, Terminator, ValId, VecKind,
};
use std::collections::{BTreeMap, BTreeSet};

const VAL_I32: u8 = 0x7F;
const VAL_I64: u8 = 0x7E;
const VAL_F32: u8 = 0x7D;
const VAL_F64: u8 = 0x7C;
const VAL_V128: u8 = 0x7B;

const DATA_BASE: u32 = 1024;
/// Bytes of the shadow stack, which grows downward from the heap to the data.
pub const DEFAULT_STACK_SIZE: u32 = 65536;
/// The sizes that `WasmOptOptions::stack_size` may have.
pub const STACK_SIZES: std::ops::RangeInclusive<u32> = 1024..=1 << 30;
const HEAP_HDR_SIZE: i32 = 16;
/// Allocated-block header magic (`"FLAM"`). Low 4 bits are `0xD != 0`, so it can
/// never collide with any 16-byte-aligned free-block size stored at the same offset.
const ALLOC_MAGIC: i32 = 0x464C_414D;

pub struct WasmArtifact {
    pub wasm: Vec<u8>,
    pub exports: Vec<String>,
    pub imports: Vec<(String, String)>,
}

/// External WASM32 ABI value type for `@export fn` boundary thunks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WasmAbiTy {
    I32,
    I32S,
    I64,
    F32,
    F64,
    Void,
}

impl WasmAbiTy {
    fn to_wasm_byte(self) -> Option<u8> {
        match self {
            WasmAbiTy::I32 | WasmAbiTy::I32S => Some(VAL_I32),
            WasmAbiTy::I64 => Some(VAL_I64),
            WasmAbiTy::F32 => Some(VAL_F32),
            WasmAbiTy::F64 => Some(VAL_F64),
            WasmAbiTy::Void => None,
        }
    }
}

/// External WASM32 ABI signature for an exported function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WasmAbiSig {
    pub params: Vec<WasmAbiTy>,
    pub ret: WasmAbiTy,
}

/// Size-optimization options for WASM32 codegen (`-Os` / `-Oz`).
#[derive(Debug, Clone, Copy, Default)]
pub struct WasmOptOptions {
    /// Enable whole-program dead-fn & dead-rodata pruning, rodata deduplication,
    /// compact 1-byte string packing, and the optimizer in `opt`.
    pub opt_size: bool,
    /// Omit unused `__flint_alloc`/`__flint_free`/`__flint_alloc_zero` runtime exports
    /// and helpers when `--no-glue` is enabled (`__flint_reset_heap` is always exported
    /// whenever linear memory is exported, and internal free-list recycling is retained
    /// whenever live functions execute `SsaInst::Free`).
    pub strip_unused_runtime: bool,
    /// Bytes of linear memory for the shadow stack, which holds arrays, structs and
    /// spilled values of every active call. `None` is [`DEFAULT_STACK_SIZE`]. The
    /// stack costs memory at run time, and nothing in the file.
    pub stack_size: Option<u32>,
}

pub fn compile_wasm(prog: &SsaProgram) -> Result<WasmArtifact, String> {
    compile_wasm_with_options(prog, &BTreeMap::new(), WasmOptOptions::default())
}

pub fn compile_wasm_with_abi(
    prog: &SsaProgram,
    export_abis: &BTreeMap<String, WasmAbiSig>,
) -> Result<WasmArtifact, String> {
    compile_wasm_with_options(prog, export_abis, WasmOptOptions::default())
}

pub fn compile_wasm_with_options(
    prog: &SsaProgram,
    export_abis: &BTreeMap<String, WasmAbiSig>,
    opts: WasmOptOptions,
) -> Result<WasmArtifact, String> {
    // 0. Select eligible user functions and (under `-Os`/`-Oz`) prune unreachable functions
    let eligible_fns: Vec<&SsaFn> = prog
        .funcs
        .iter()
        .filter(|f| !(f.export_name.is_none() && fn_uses_native_os_io(f)))
        .collect();

    let has_explicit_exports = prog.funcs.iter().any(|f| f.export_name.is_some());
    let live_fns: Vec<&SsaFn> = if opts.opt_size {
        let name_to_pos: BTreeMap<&str, usize> = eligible_fns
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.as_str(), i))
            .collect();
        let mut visited = vec![false; eligible_fns.len()];
        let mut work = Vec::new();
        for (i, f) in eligible_fns.iter().enumerate() {
            let is_root = f.export_name.is_some()
                || (!has_explicit_exports && !f.name.starts_with("__flint_"));
            if is_root {
                visited[i] = true;
                work.push(i);
            }
        }
        while let Some(fi) = work.pop() {
            for blk in &eligible_fns[fi].blocks {
                for inst in &blk.insts {
                    if let SsaInst::Call { callee, .. } | SsaInst::CallC { callee, .. } = inst {
                        if let Some(&ci) = name_to_pos.get(callee.as_str()) {
                            if !visited[ci] {
                                visited[ci] = true;
                                work.push(ci);
                            }
                        }
                    }
                }
            }
        }
        eligible_fns
            .into_iter()
            .enumerate()
            .filter_map(|(i, f)| if visited[i] { Some(f) } else { None })
            .collect()
    } else {
        eligible_fns
    };

    // Scan live functions for allocator usage and live string indices
    let mut uses_alloc = false;
    let mut uses_alloc_zero = false;
    let mut uses_free = false;
    let mut uses_extend = false;
    let mut live_str_indices: BTreeSet<u32> = BTreeSet::new();
    for f in &live_fns {
        for blk in &f.blocks {
            for inst in &blk.insts {
                match inst {
                    SsaInst::Alloc { .. } => uses_alloc = true,
                    SsaInst::AllocZero { .. } => {
                        uses_alloc = true;
                        uses_alloc_zero = true;
                    }
                    SsaInst::Free { .. } => uses_free = true,
                    SsaInst::Call { callee, .. } if callee == "__flint_extend" => uses_extend = true,
                    SsaInst::StrPtr { str_idx, .. } => {
                        live_str_indices.insert(*str_idx);
                    }
                    _ => {}
                }
            }
        }
    }

    // 1. Pack static string literals into linear memory starting at DATA_BASE
    //    Under `-Os`/`-Oz`: prune unreachable segments, deduplicate identical byte slices, and pack compactly!
    let mut data_blob: Vec<u8> = Vec::new();
    let mut str_addrs: Vec<u32> = vec![DATA_BASE; prog.rodata_strs.len()];
    if opts.opt_size {
        let mut dedup: BTreeMap<&[u8], u32> = BTreeMap::new();
        for (i, s) in prog.rodata_strs.iter().enumerate() {
            if !live_str_indices.contains(&(i as u32)) {
                continue;
            }
            if let Some(&existing) = dedup.get(s.as_slice()) {
                str_addrs[i] = existing;
            } else {
                let addr = DATA_BASE + data_blob.len() as u32;
                data_blob.extend_from_slice(s);
                data_blob.push(0);
                dedup.insert(s.as_slice(), addr);
                str_addrs[i] = addr;
            }
        }
    } else {
        for (i, s) in prog.rodata_strs.iter().enumerate() {
            while data_blob.len() % 4 != 0 {
                data_blob.push(0);
            }
            str_addrs[i] = DATA_BASE + data_blob.len() as u32;
            data_blob.extend_from_slice(s);
            data_blob.push(0);
        }
    }

    // 2. Collect function signatures (Type section)
    let mut types: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    let mut intern_type = |params: Vec<u8>, results: Vec<u8>| -> u32 {
        if let Some(pos) = types.iter().position(|(p, r)| p == &params && r == &results) {
            return pos as u32;
        }
        let idx = types.len() as u32;
        types.push((params, results));
        idx
    };

    let mut fn_indices: BTreeMap<String, u32> = BTreeMap::new();
    let mut fn_param_tys: BTreeMap<String, Vec<SsaTy>> = BTreeMap::new();
    let mut import_entries: Vec<(String, String, u32)> = Vec::new();
    let mut import_list: Vec<(String, String)> = Vec::new();

    // Under `-Oz`, also prune unused imports!
    let used_imports: BTreeSet<&str> = if opts.opt_size {
        let mut s = BTreeSet::new();
        for f in &live_fns {
            for blk in &f.blocks {
                for inst in &blk.insts {
                    if let SsaInst::Call { callee, .. } | SsaInst::CallC { callee, .. } = inst {
                        s.insert(callee.as_str());
                    }
                }
            }
        }
        s
    } else {
        BTreeSet::new()
    };

    for imp in &prog.imports {
        if opts.opt_size && !used_imports.contains(imp.name.as_str()) {
            continue;
        }
        let idx = fn_indices.len() as u32;
        fn_indices.insert(imp.name.clone(), idx);
        fn_param_tys.insert(imp.name.clone(), imp.params.clone());
        let p: Vec<u8> = imp
            .params
            .iter()
            .map(|t| ssa_to_wasm_ty(*t))
            .collect::<Result<Vec<_>, _>>()?;
        let r: Vec<u8> =
            if imp.ret == SsaTy::Void { vec![] } else { vec![ssa_to_wasm_ty(imp.ret)?] };
        let ty_idx = intern_type(p, r);
        import_entries.push((imp.module.clone(), imp.import_name.clone(), ty_idx));
        import_list.push((imp.module.clone(), imp.import_name.clone()));
    }

    let emit_full_runtime = !opts.strip_unused_runtime;
    let emit_alloc = emit_full_runtime || uses_alloc;
    let emit_free = emit_full_runtime || uses_free;
    let free_has_size_param = emit_full_runtime;
    let emit_alloc_zero = emit_full_runtime || uses_alloc_zero;
    let emit_reset = true;

    let mut defined_type_indices: Vec<u32> = Vec::new();
    let mut alloc_fn_idx = 0u32;
    let mut free_fn_idx = 0u32;
    let mut alloc_zero_fn_idx = 0u32;
    let mut reset_fn_idx = 0u32;

    if emit_alloc {
        alloc_fn_idx = fn_indices.len() as u32;
        fn_indices.insert("__flint_alloc".to_string(), alloc_fn_idx);
        defined_type_indices.push(intern_type(vec![VAL_I32], vec![VAL_I32]));
    }
    if emit_free {
        free_fn_idx = fn_indices.len() as u32;
        fn_indices.insert("__flint_free".to_string(), free_fn_idx);
        let free_params = if free_has_size_param { vec![VAL_I32, VAL_I32] } else { vec![VAL_I32] };
        defined_type_indices.push(intern_type(free_params, vec![]));
    }
    if uses_extend {
        fn_indices.insert("__flint_extend".to_string(), fn_indices.len() as u32);
        fn_param_tys.insert("__flint_extend".to_string(), vec![SsaTy::Ptr, SsaTy::I64]);
        defined_type_indices.push(intern_type(vec![VAL_I32, VAL_I64], vec![VAL_I64]));
    }
    if emit_alloc_zero {
        alloc_zero_fn_idx = fn_indices.len() as u32;
        fn_indices.insert("__flint_alloc_zero".to_string(), alloc_zero_fn_idx);
        defined_type_indices.push(intern_type(vec![VAL_I32, VAL_I32], vec![VAL_I32]));
    }
    if emit_reset {
        reset_fn_idx = fn_indices.len() as u32;
        fn_indices.insert("__flint_reset_heap".to_string(), reset_fn_idx);
        defined_type_indices.push(intern_type(vec![], vec![]));
    }

    let mut user_fn_indices: Vec<(u32, &SsaFn)> = Vec::new();
    for &f in &live_fns {
        let idx = fn_indices.len() as u32;
        fn_indices.insert(f.name.clone(), idx);
        fn_param_tys.insert(f.name.clone(), f.params.iter().map(|(_, t)| *t).collect());
        let p: Vec<u8> = f
            .params
            .iter()
            .map(|(_, t)| ssa_to_wasm_ty(*t))
            .collect::<Result<Vec<_>, _>>()?;
        let r: Vec<u8> = if f.ret == SsaTy::Void { vec![] } else { vec![ssa_to_wasm_ty(f.ret)?] };
        let ty_idx = intern_type(p, r);
        defined_type_indices.push(ty_idx);
        user_fn_indices.push((idx, f));
    }

    let mut export_funcs: Vec<(String, u32)> = Vec::new();
    if emit_full_runtime {
        export_funcs.push(("__flint_alloc".to_string(), alloc_fn_idx));
        export_funcs.push(("__flint_free".to_string(), free_fn_idx));
    }
    if emit_reset {
        export_funcs.push(("__flint_reset_heap".to_string(), reset_fn_idx));
    }
    let mut export_names = Vec::new();
    let mut abi_thunks: Vec<Vec<u8>> = Vec::new();
    let mut next_fn_idx = fn_indices.len() as u32;

    for &(idx, f) in &user_fn_indices {
        let ename = if let Some(en) = &f.export_name {
            en.clone()
        } else if !has_explicit_exports && !f.name.starts_with("__flint_") {
            f.name.clone()
        } else {
            continue;
        };

        let mut exported_idx = idx;
        if let Some(abi) = export_abis.get(&ename).or_else(|| export_abis.get(&f.name)) {
            if abi.params.len() == f.params.len() && abi_differs_from_ssa(f, abi) {
                let abi_p: Vec<u8> = abi.params.iter().filter_map(|t| t.to_wasm_byte()).collect();
                let abi_r: Vec<u8> = abi.ret.to_wasm_byte().into_iter().collect();
                let thunk_ty_idx = intern_type(abi_p, abi_r);
                defined_type_indices.push(thunk_ty_idx);
                abi_thunks.push(emit_abi_thunk_body(idx, f, abi));
                exported_idx = next_fn_idx;
                next_fn_idx += 1;
            }
        }
        export_funcs.push((ename.clone(), exported_idx));
        export_names.push(ename);
    }

    // Dynamic layout so arbitrarily large `@embed_bytes` / `@embed_str` assets never collide with stack/heap.
    let data_end = DATA_BASE + data_blob.len() as u32;
    let stack_size = opts.stack_size.unwrap_or(DEFAULT_STACK_SIZE);
    if !STACK_SIZES.contains(&stack_size) {
        return Err(format!(
            "stack size {stack_size} is out of range ({} to {} bytes)",
            STACK_SIZES.start(),
            STACK_SIZES.end()
        ));
    }
    let stack_top = ((data_end + stack_size + 15) & !15) as i32;
    let heap_base = stack_top;
    // Start compactly (data + shadow stack + >= 64 KiB initial heap); allocator grows on demand.
    let init_pages = (heap_base as u32).div_ceil(65536) + 1;

    // 3. Emit function bodies
    let mut bodies: Vec<Vec<u8>> = Vec::new();
    if emit_alloc {
        if emit_free {
            bodies.push(emit_alloc_body());
        } else {
            bodies.push(emit_bump_alloc_body());
        }
    }
    if emit_free {
        bodies.push(emit_free_body(heap_base, free_has_size_param));
    }
    if uses_extend {
        bodies.push(emit_extend_body(heap_base));
    }
    if emit_alloc_zero {
        bodies.push(emit_alloc_zero_body(alloc_fn_idx));
    }
    if emit_reset {
        bodies.push(emit_reset_heap_body(heap_base));
    }
    let rt_fns = WasmRuntimeFns {
        alloc_fn_idx,
        free_fn_idx,
        free_has_size_param,
        alloc_zero_fn_idx,
    };
    for &(_, f) in &user_fn_indices {
        bodies.push(emit_ssa_fn_body(
            f,
            &fn_indices,
            &fn_param_tys,
            &str_addrs,
            rt_fns,
        )?);
    }
    bodies.extend(abi_thunks);
    if opts.opt_size {
        let imported = import_entries.iter().map(|e| e.2);
        let small = crate::opt::Module {
            types: &types,
            functions: imported.chain(defined_type_indices.iter().copied()).collect(),
            bodies,
            exports: export_funcs.iter().map(|e| e.1).collect(),
        }
        .optimize()?;
        types = small.types;
        for (entry, ty) in import_entries.iter_mut().zip(&small.functions) {
            entry.2 = *ty;
        }
        defined_type_indices = small.functions[import_entries.len()..].to_vec();
        for (_, idx) in &mut export_funcs {
            *idx = small.index[*idx as usize];
        }
        bodies = small.bodies;
    }

    // 4. Assemble WASM binary module
    let mut wasm = Vec::new();
    wasm.extend_from_slice(&[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);

    // Section 1: Type
    {
        let mut sec = Vec::new();
        put_uleb(&mut sec, types.len() as u32);
        for (p, r) in &types {
            sec.push(0x60);
            put_uleb(&mut sec, p.len() as u32);
            sec.extend_from_slice(p);
            put_uleb(&mut sec, r.len() as u32);
            sec.extend_from_slice(r);
        }
        put_section(&mut wasm, 1, &sec);
    }

    // Section 2: Import
    if !import_entries.is_empty() {
        let mut sec = Vec::new();
        put_uleb(&mut sec, import_entries.len() as u32);
        for (m, n, ty_idx) in &import_entries {
            put_str(&mut sec, m);
            put_str(&mut sec, n);
            sec.push(0x00);
            put_uleb(&mut sec, *ty_idx);
        }
        put_section(&mut wasm, 2, &sec);
    }

    // Section 3: Function
    {
        let mut sec = Vec::new();
        put_uleb(&mut sec, defined_type_indices.len() as u32);
        for ty_idx in &defined_type_indices {
            put_uleb(&mut sec, *ty_idx);
        }
        put_section(&mut wasm, 3, &sec);
    }

    // Section 5: Memory (data, stack and the first of the heap; growable)
    {
        let mut sec = Vec::new();
        put_uleb(&mut sec, 1);
        sec.push(0x00);
        put_uleb(&mut sec, init_pages);
        put_section(&mut wasm, 5, &sec);
    }

    // Section 6: Globals (`global 0`: __heap_ptr, `global 1`: __stack_ptr, `global 2`: __free_head)
    {
        let mut sec = Vec::new();
        put_uleb(&mut sec, 3);
        // global 0: __heap_ptr
        sec.push(VAL_I32);
        sec.push(0x01);
        sec.push(0x41);
        put_sleb32(&mut sec, heap_base);
        sec.push(0x0B);
        // global 1: __stack_ptr
        sec.push(VAL_I32);
        sec.push(0x01);
        sec.push(0x41);
        put_sleb32(&mut sec, stack_top);
        sec.push(0x0B);
        // global 2: __free_head = 0
        sec.push(VAL_I32);
        sec.push(0x01);
        sec.push(0x41);
        put_sleb32(&mut sec, 0);
        sec.push(0x0B);
        put_section(&mut wasm, 6, &sec);
    }

    // Section 7: Export
    {
        let mut sec = Vec::new();
        put_uleb(&mut sec, (1 + export_funcs.len()) as u32);
        put_str(&mut sec, "memory");
        sec.push(0x02);
        put_uleb(&mut sec, 0);
        for (name, idx) in &export_funcs {
            put_str(&mut sec, name);
            sec.push(0x00);
            put_uleb(&mut sec, *idx);
        }
        put_section(&mut wasm, 7, &sec);
    }

    // Section 10: Code
    {
        let mut sec = Vec::new();
        put_uleb(&mut sec, bodies.len() as u32);
        for body in &bodies {
            put_uleb(&mut sec, body.len() as u32);
            sec.extend_from_slice(body);
        }
        put_section(&mut wasm, 10, &sec);
    }

    // Section 11: Data (active segments for the string literals and other static bytes)
    if let Some(sec) = crate::data::data_section(&data_blob, DATA_BASE) {
        put_section(&mut wasm, 11, &sec);
    }

    Ok(WasmArtifact { wasm, exports: export_names, imports: import_list })
}

fn fn_uses_native_os_io(f: &SsaFn) -> bool {
    f.blocks.iter().any(|b| {
        b.insts.iter().any(|i| {
            matches!(
                i,
                SsaInst::ClockNowNs { .. }
                    | SsaInst::PrintU64 { .. }
                    | SsaInst::PrintF64 { .. }
                    | SsaInst::PrintStr { .. }
                    | SsaInst::ArgvPath { .. }
                    | SsaInst::ArgvThreads { .. }
                    | SsaInst::MmapFile { .. }
                    | SsaInst::RunSliceJobs { .. }
                    | SsaInst::SpawnThread { .. }
                    | SsaInst::JoinThread { .. }
            )
        })
    })
}

fn ssa_to_wasm_ty(ty: SsaTy) -> Result<u8, String> {
    match ty {
        SsaTy::Ptr => Ok(VAL_I32),
        SsaTy::I64 | SsaTy::Void => Ok(VAL_I64),
        SsaTy::F32 => Ok(VAL_F32),
        SsaTy::F64 => Ok(VAL_F64),
        SsaTy::V128 => Ok(VAL_V128),
        SsaTy::V256 => {
            Err("wasm32 backend: V256 SIMD type requires x86-64 AVX2/AVX-512 target".to_string())
        }
        SsaTy::V512 => {
            Err("wasm32 backend: V512 SIMD type requires x86-64 AVX2/AVX-512 target".to_string())
        }
    }
}

fn abi_differs_from_ssa(f: &SsaFn, abi: &WasmAbiSig) -> bool {
    for (&abi_p, &(_, ssa_p)) in abi.params.iter().zip(f.params.iter()) {
        if abi_p.to_wasm_byte() != ssa_to_wasm_ty(ssa_p).ok() {
            return true;
        }
    }
    let ssa_ret = if f.ret == SsaTy::Void { None } else { ssa_to_wasm_ty(f.ret).ok() };
    abi.ret.to_wasm_byte() != ssa_ret
}

fn emit_abi_thunk_body(internal_idx: u32, f: &SsaFn, abi: &WasmAbiSig) -> Vec<u8> {
    let mut b = Vec::new();
    put_uleb(&mut b, 0); // 0 extra locals
    for (i, (&abi_p, &(_, ssa_p))) in abi.params.iter().zip(f.params.iter()).enumerate() {
        b.push(0x20);
        put_uleb(&mut b, i as u32); // local.get i
        match (abi_p, ssa_p) {
            (WasmAbiTy::I32, SsaTy::I64) => b.push(0xAD),  // i64.extend_i32_u
            (WasmAbiTy::I32S, SsaTy::I64) => b.push(0xAC), // i64.extend_i32_s
            (WasmAbiTy::I64, SsaTy::Ptr) => b.push(0xA7),  // i32.wrap_i64
            _ => {}
        }
    }
    b.push(0x10);
    put_uleb(&mut b, internal_idx); // call internal_idx
    match (abi.ret, f.ret) {
        (WasmAbiTy::I32 | WasmAbiTy::I32S, SsaTy::I64) => b.push(0xA7), // i32.wrap_i64
        (WasmAbiTy::I64, SsaTy::Ptr) => b.push(0xAD),                  // i64.extend_i32_u
        _ => {}
    }
    b.push(0x0B); // end
    b
}

/// The allocators take a signed 32-bit size and add a header to it.
const MAX_ALLOC_BYTES: u64 = 0x7FFF_FF00;

/// 16-byte-aligned first-fit free-list + bump allocator (`__flint_alloc(size: i32) -> i32`).
///
/// Each allocated block is preceded by a 16-byte header at `blk = user_ptr - 16`:
/// - `blk + 0`: total block size in bytes (including 16-byte header, multiple of 16, `>= 32`)
/// - `blk + 4`: `ALLOC_MAGIC` (`0x464C414D`)
///
/// Free blocks in the address-sorted singly-linked list (`global 2`: `__free_head`) store:
/// - `blk + 0`: `next` free block address (or `0`)
/// - `blk + 4`: total block size in bytes (multiple of 16, `>= 32`, never equal to `ALLOC_MAGIC`)
///
/// Uses `global 0` (`__heap_ptr`) and `global 2` (`__free_head`).
fn emit_alloc_body() -> Vec<u8> {
    let mut b = Vec::new();
    // 8 extra i32 locals:
    //   1 = req, 2 = prev, 3 = cur / blk, 4 = blk_sz,
    //   5 = next, 6 = rem, 7 = end, 8 = cur_bytes
    put_uleb(&mut b, 1);
    put_uleb(&mut b, 8);
    b.push(VAL_I32);

    // req = (size < 1) ? 32 : ((size + 31) & !15)  [16-byte header + >=16-byte 16B-aligned payload]
    b.push(0x20); put_uleb(&mut b, 0);
    b.push(0x41); put_sleb32(&mut b, 1);
    b.push(0x48); // i32.lt_s
    b.push(0x04); b.push(VAL_I32);
    b.push(0x41); put_sleb32(&mut b, HEAP_HDR_SIZE + 16);
    b.push(0x05);
    b.push(0x20); put_uleb(&mut b, 0);
    b.push(0x41); put_sleb32(&mut b, HEAP_HDR_SIZE + 15);
    b.push(0x6A); // i32.add
    b.push(0x41); put_sleb32(&mut b, !15);
    b.push(0x71); // i32.and
    b.push(0x0B);
    b.push(0x22); put_uleb(&mut b, 1); // local.tee req

    // Guard against i32 wraparound on huge requests: if req <_u 32 { unreachable }
    b.push(0x41); put_sleb32(&mut b, HEAP_HDR_SIZE + 16);
    b.push(0x49); // i32.lt_u
    b.push(0x04); b.push(0x40);
    b.push(0x00); // unreachable
    b.push(0x0B);

    // prev = 0; cur = __free_head (global 2)
    b.push(0x41); put_sleb32(&mut b, 0);
    b.push(0x21); put_uleb(&mut b, 2);
    b.push(0x23); put_uleb(&mut b, 2);
    b.push(0x21); put_uleb(&mut b, 3);

    // block $search_done { loop $search { ... } }
    b.push(0x02); b.push(0x40);
    b.push(0x03); b.push(0x40);

    // if cur == 0 { br $search_done }
    b.push(0x20); put_uleb(&mut b, 3);
    b.push(0x45); // i32.eqz
    b.push(0x0D); put_uleb(&mut b, 1);

    // next = i32.load(cur + 0)
    b.push(0x20); put_uleb(&mut b, 3);
    b.push(0x28); b.push(0x02); put_uleb(&mut b, 0);
    b.push(0x21); put_uleb(&mut b, 5);

    // blk_sz = i32.load(cur + 4)
    b.push(0x20); put_uleb(&mut b, 3);
    b.push(0x28); b.push(0x02); put_uleb(&mut b, 4);
    b.push(0x22); put_uleb(&mut b, 4); // local.tee blk_sz

    // if blk_sz >=_u req
    b.push(0x20); put_uleb(&mut b, 1);
    b.push(0x4F); // i32.ge_u
    b.push(0x04); b.push(0x40);

    // Split only if remainder is >= 32 bytes (min usable block: 16B header + 16B payload)
    b.push(0x20); put_uleb(&mut b, 4);
    b.push(0x20); put_uleb(&mut b, 1);
    b.push(0x41); put_sleb32(&mut b, HEAP_HDR_SIZE + 16);
    b.push(0x6A); // i32.add
    b.push(0x4F); // i32.ge_u
    b.push(0x04); b.push(0x40);

    // rem = cur + req
    b.push(0x20); put_uleb(&mut b, 3);
    b.push(0x20); put_uleb(&mut b, 1);
    b.push(0x6A); // i32.add
    b.push(0x22); put_uleb(&mut b, 6); // local.tee rem (leaves rem on stack)
    // i32.store(rem + 0, next)
    b.push(0x20); put_uleb(&mut b, 5);
    b.push(0x36); b.push(0x02); put_uleb(&mut b, 0);
    // i32.store(rem + 4, blk_sz - req)
    b.push(0x20); put_uleb(&mut b, 6);
    b.push(0x20); put_uleb(&mut b, 4);
    b.push(0x20); put_uleb(&mut b, 1);
    b.push(0x6B); // i32.sub
    b.push(0x36); b.push(0x02); put_uleb(&mut b, 4);
    // Link rem in place of cur
    b.push(0x20); put_uleb(&mut b, 2);
    b.push(0x45); // prev == 0
    b.push(0x04); b.push(0x40);
    b.push(0x20); put_uleb(&mut b, 6);
    b.push(0x24); put_uleb(&mut b, 2); // __free_head = rem
    b.push(0x05);
    b.push(0x20); put_uleb(&mut b, 2);
    b.push(0x20); put_uleb(&mut b, 6);
    b.push(0x36); b.push(0x02); put_uleb(&mut b, 0); // prev.next = rem
    b.push(0x0B);
    // Write allocated header at cur: [cur + 0] = req, [cur + 4] = ALLOC_MAGIC
    b.push(0x20); put_uleb(&mut b, 3);
    b.push(0x20); put_uleb(&mut b, 1);
    b.push(0x36); b.push(0x02); put_uleb(&mut b, 0);
    b.push(0x20); put_uleb(&mut b, 3);
    b.push(0x41); put_sleb32(&mut b, ALLOC_MAGIC);
    b.push(0x36); b.push(0x02); put_uleb(&mut b, 4);

    b.push(0x05); // else consume entire block (exact fit or +16B slack): unlink cur
    b.push(0x20); put_uleb(&mut b, 2);
    b.push(0x45); // prev == 0
    b.push(0x04); b.push(0x40);
    b.push(0x20); put_uleb(&mut b, 5);
    b.push(0x24); put_uleb(&mut b, 2); // __free_head = next
    b.push(0x05);
    b.push(0x20); put_uleb(&mut b, 2);
    b.push(0x20); put_uleb(&mut b, 5);
    b.push(0x36); b.push(0x02); put_uleb(&mut b, 0); // prev.next = next
    b.push(0x0B);
    // Write allocated header at cur: [cur + 0] = blk_sz, [cur + 4] = ALLOC_MAGIC
    b.push(0x20); put_uleb(&mut b, 3);
    b.push(0x20); put_uleb(&mut b, 4);
    b.push(0x36); b.push(0x02); put_uleb(&mut b, 0);
    b.push(0x20); put_uleb(&mut b, 3);
    b.push(0x41); put_sleb32(&mut b, ALLOC_MAGIC);
    b.push(0x36); b.push(0x02); put_uleb(&mut b, 4);
    b.push(0x0B); // end split if

    // return cur + 16
    b.push(0x20); put_uleb(&mut b, 3);
    b.push(0x41); put_sleb32(&mut b, HEAP_HDR_SIZE);
    b.push(0x6A);
    b.push(0x0F); // return
    b.push(0x0B); // end blk_sz >= req if

    // prev = cur; cur = next; br $search
    b.push(0x20); put_uleb(&mut b, 3);
    b.push(0x21); put_uleb(&mut b, 2);
    b.push(0x20); put_uleb(&mut b, 5);
    b.push(0x21); put_uleb(&mut b, 3);
    b.push(0x0C); put_uleb(&mut b, 0); // br $search

    b.push(0x0B); // end loop $search
    b.push(0x0B); // end block $search_done

    // Bump allocate: blk = (global0 + 15) & !15
    b.push(0x23); put_uleb(&mut b, 0);
    b.push(0x41); put_sleb32(&mut b, 15);
    b.push(0x6A);
    b.push(0x41); put_sleb32(&mut b, !15);
    b.push(0x71);
    b.push(0x22); put_uleb(&mut b, 3); // blk

    // end = blk + req
    b.push(0x20); put_uleb(&mut b, 1);
    b.push(0x6A);
    b.push(0x22); put_uleb(&mut b, 7); // end (left on stack)

    // Guard against unsigned wraparound: if end <_u blk { unreachable }
    b.push(0x20); put_uleb(&mut b, 3);
    b.push(0x49); // i32.lt_u
    b.push(0x04); b.push(0x40);
    b.push(0x00); // unreachable
    b.push(0x0B);

    // cur_bytes = memory.size << 16
    b.push(0x20); put_uleb(&mut b, 7); // end
    b.push(0x3F); b.push(0x00);
    b.push(0x41); put_sleb32(&mut b, 16);
    b.push(0x74);
    b.push(0x22); put_uleb(&mut b, 8); // cur_bytes (left on stack)

    // if end >_u cur_bytes { memory.grow(...) }
    b.push(0x4B); // i32.gt_u
    b.push(0x04); b.push(0x40);
    b.push(0x20); put_uleb(&mut b, 7);
    b.push(0x20); put_uleb(&mut b, 8);
    b.push(0x6B); // i32.sub
    b.push(0x41); put_sleb32(&mut b, 65535);
    b.push(0x6A); // i32.add
    b.push(0x41); put_sleb32(&mut b, 16);
    b.push(0x76); // i32.shr_u
    b.push(0x40); b.push(0x00); // memory.grow 0
    b.push(0x41); put_sleb32(&mut b, -1);
    b.push(0x46); // i32.eq
    b.push(0x04); b.push(0x40);
    b.push(0x00); // unreachable on OOM
    b.push(0x0B);
    b.push(0x0B);

    // __heap_ptr = end
    b.push(0x20); put_uleb(&mut b, 7);
    b.push(0x24); put_uleb(&mut b, 0);
    // Write allocated header at blk: [blk + 0] = req, [blk + 4] = ALLOC_MAGIC
    b.push(0x20); put_uleb(&mut b, 3);
    b.push(0x20); put_uleb(&mut b, 1);
    b.push(0x36); b.push(0x02); put_uleb(&mut b, 0);
    b.push(0x20); put_uleb(&mut b, 3);
    b.push(0x41); put_sleb32(&mut b, ALLOC_MAGIC);
    b.push(0x36); b.push(0x02); put_uleb(&mut b, 4);
    // return blk + 16
    b.push(0x20); put_uleb(&mut b, 3);
    b.push(0x41); put_sleb32(&mut b, HEAP_HDR_SIZE);
    b.push(0x6A);
    b.push(0x0B);
    b
}

/// Address-sorted coalescing free with bump-tail rollback.
/// Reads the block's true total size from the 16-byte header at `ptr - 16`, so it works
/// seamlessly for both 1-arg `SsaInst::Free { ptr }` and 2-arg JS `__flint_free(ptr, _size)`.
/// Safe no-op for `ptr == 0`, static/stack/unaligned/out-of-heap pointers, and double-free.
fn emit_free_body(heap_base: i32, has_size_param: bool) -> Vec<u8> {
    let mut b = Vec::new();
    // Params: 0 = ptr (and optional 1 = _size, ignored)
    // 6 extra i32 locals starting at `base`:
    //   l_blk, l_req, l_prev_prev, l_prev, l_cur, l_blk_sz
    let base: u32 = if has_size_param { 2 } else { 1 };
    let l_blk = base;
    let l_req = base + 1;
    let l_prev_prev = base + 2;
    let l_prev = base + 3;
    let l_cur = base + 4;
    let l_blk_sz = base + 5;

    put_uleb(&mut b, 1);
    put_uleb(&mut b, 6);
    b.push(VAL_I32);

    // Guard 1: if ptr <_u (heap_base + 16), return (safe no-op for null / static / stack pointers)
    b.push(0x20); put_uleb(&mut b, 0);
    b.push(0x41); put_sleb32(&mut b, heap_base + HEAP_HDR_SIZE);
    b.push(0x49); // i32.lt_u
    b.push(0x04); b.push(0x40);
    b.push(0x0F); // return
    b.push(0x0B);

    // Guard 2: if (ptr & 15) != 0, return (reject unaligned / interior pointers)
    b.push(0x20); put_uleb(&mut b, 0);
    b.push(0x41); put_sleb32(&mut b, 15);
    b.push(0x71); // i32.and
    b.push(0x04); b.push(0x40);
    b.push(0x0F); // return
    b.push(0x0B);

    // blk = ptr - 16
    b.push(0x20); put_uleb(&mut b, 0);
    b.push(0x41); put_sleb32(&mut b, HEAP_HDR_SIZE);
    b.push(0x6B); // i32.sub
    b.push(0x22); put_uleb(&mut b, l_blk); // local.tee blk

    // Guard 3: if blk >=_u __heap_ptr, return (reject out-of-heap / post-reset stale pointers)
    b.push(0x23); put_uleb(&mut b, 0);
    b.push(0x4F); // i32.ge_u
    b.push(0x04); b.push(0x40);
    b.push(0x0F); // return
    b.push(0x0B);

    // Guard 4: if i32.load(blk + 4) != ALLOC_MAGIC, return (O(1) double-free & invalid-ptr guard)
    b.push(0x20); put_uleb(&mut b, l_blk);
    b.push(0x28); b.push(0x02); put_uleb(&mut b, 4);
    b.push(0x41); put_sleb32(&mut b, ALLOC_MAGIC);
    b.push(0x47); // i32.ne
    b.push(0x04); b.push(0x40);
    b.push(0x0F); // return
    b.push(0x0B);

    // req = i32.load(blk + 0)
    b.push(0x20); put_uleb(&mut b, l_blk);
    b.push(0x28); b.push(0x02); put_uleb(&mut b, 0);
    b.push(0x22); put_uleb(&mut b, l_req); // local.tee req

    // Guard 5: if req <_u 32 || (req & 15) != 0, return
    b.push(0x41); put_sleb32(&mut b, HEAP_HDR_SIZE + 16);
    b.push(0x49); // i32.lt_u
    b.push(0x04); b.push(0x40);
    b.push(0x0F);
    b.push(0x0B);
    b.push(0x20); put_uleb(&mut b, l_req);
    b.push(0x41); put_sleb32(&mut b, 15);
    b.push(0x71); // i32.and
    b.push(0x04); b.push(0x40);
    b.push(0x0F);
    b.push(0x0B);

    // Immediately invalidate magic tag at blk + 4 (prevents double-free even after left-merge/rollback)
    b.push(0x20); put_uleb(&mut b, l_blk);
    b.push(0x41); put_sleb32(&mut b, 0);
    b.push(0x36); b.push(0x02); put_uleb(&mut b, 4);

    // prev_prev = 0; prev = 0; cur = __free_head (global 2)
    b.push(0x41); put_sleb32(&mut b, 0);
    b.push(0x21); put_uleb(&mut b, l_prev_prev);
    b.push(0x41); put_sleb32(&mut b, 0);
    b.push(0x21); put_uleb(&mut b, l_prev);
    b.push(0x23); put_uleb(&mut b, 2);
    b.push(0x21); put_uleb(&mut b, l_cur);

    // Walk sorted free list: while cur != 0 && cur <_u blk
    b.push(0x02); b.push(0x40);
    b.push(0x03); b.push(0x40);
    b.push(0x20); put_uleb(&mut b, l_cur);
    b.push(0x45); // cur == 0
    b.push(0x0D); put_uleb(&mut b, 1);
    b.push(0x20); put_uleb(&mut b, l_cur);
    b.push(0x20); put_uleb(&mut b, l_blk);
    b.push(0x4F); // cur >=_u blk
    b.push(0x0D); put_uleb(&mut b, 1);

    // prev_prev = prev; prev = cur; cur = i32.load(cur + 0)
    b.push(0x20); put_uleb(&mut b, l_prev);
    b.push(0x21); put_uleb(&mut b, l_prev_prev);
    b.push(0x20); put_uleb(&mut b, l_cur);
    b.push(0x21); put_uleb(&mut b, l_prev);
    b.push(0x20); put_uleb(&mut b, l_cur);
    b.push(0x28); b.push(0x02); put_uleb(&mut b, 0);
    b.push(0x21); put_uleb(&mut b, l_cur);
    b.push(0x0C); put_uleb(&mut b, 0);
    b.push(0x0B); // end loop
    b.push(0x0B); // end block

    // Belt-and-suspenders guard: if cur == blk, return
    b.push(0x20); put_uleb(&mut b, l_cur);
    b.push(0x20); put_uleb(&mut b, l_blk);
    b.push(0x46); // i32.eq
    b.push(0x04); b.push(0x40);
    b.push(0x0F); // return
    b.push(0x0B);

    // Merge right: if cur != 0 && blk + req == cur
    b.push(0x20); put_uleb(&mut b, l_cur);
    b.push(0x41); put_sleb32(&mut b, 0);
    b.push(0x47); // i32.ne
    b.push(0x04); b.push(0x40);
    b.push(0x20); put_uleb(&mut b, l_blk);
    b.push(0x20); put_uleb(&mut b, l_req);
    b.push(0x6A); // blk + req
    b.push(0x20); put_uleb(&mut b, l_cur);
    b.push(0x46); // == cur
    b.push(0x04); b.push(0x40);
    // req += cur.size
    b.push(0x20); put_uleb(&mut b, l_req);
    b.push(0x20); put_uleb(&mut b, l_cur);
    b.push(0x28); b.push(0x02); put_uleb(&mut b, 4);
    b.push(0x6A);
    b.push(0x21); put_uleb(&mut b, l_req);
    // cur = cur.next
    b.push(0x20); put_uleb(&mut b, l_cur);
    b.push(0x28); b.push(0x02); put_uleb(&mut b, 0);
    b.push(0x21); put_uleb(&mut b, l_cur);
    b.push(0x0B);
    b.push(0x0B);

    // Merge left check: prev != 0 && prev + prev.size == blk
    b.push(0x20); put_uleb(&mut b, l_prev);
    b.push(0x41); put_sleb32(&mut b, 0);
    b.push(0x47); // prev != 0
    b.push(0x04); b.push(VAL_I32);
    b.push(0x20); put_uleb(&mut b, l_prev);
    b.push(0x20); put_uleb(&mut b, l_prev);
    b.push(0x28); b.push(0x02); put_uleb(&mut b, 4);
    b.push(0x6A); // prev + prev.size
    b.push(0x20); put_uleb(&mut b, l_blk);
    b.push(0x46); // == blk
    b.push(0x05);
    b.push(0x41); put_sleb32(&mut b, 0);
    b.push(0x0B);

    b.push(0x04); b.push(0x40); // if merged left
    // blk_sz = prev.size + req
    b.push(0x20); put_uleb(&mut b, l_prev);
    b.push(0x28); b.push(0x02); put_uleb(&mut b, 4);
    b.push(0x20); put_uleb(&mut b, l_req);
    b.push(0x6A);
    b.push(0x21); put_uleb(&mut b, l_blk_sz);

    // Tail rollback check: cur == 0 && prev + blk_sz == __heap_ptr
    b.push(0x20); put_uleb(&mut b, l_cur);
    b.push(0x45); // cur == 0
    b.push(0x04); b.push(VAL_I32);
    b.push(0x20); put_uleb(&mut b, l_prev);
    b.push(0x20); put_uleb(&mut b, l_blk_sz);
    b.push(0x6A);
    b.push(0x23); put_uleb(&mut b, 0); // __heap_ptr
    b.push(0x46);
    b.push(0x05);
    b.push(0x41); put_sleb32(&mut b, 0);
    b.push(0x0B);

    b.push(0x04); b.push(0x40); // if tail rollback (left-merged)
    b.push(0x20); put_uleb(&mut b, l_prev_prev); // prev_prev == 0
    b.push(0x45);
    b.push(0x04); b.push(0x40);
    b.push(0x41); put_sleb32(&mut b, 0);
    b.push(0x24); put_uleb(&mut b, 2); // __free_head = 0
    b.push(0x05);
    b.push(0x20); put_uleb(&mut b, l_prev_prev);
    b.push(0x41); put_sleb32(&mut b, 0);
    b.push(0x36); b.push(0x02); put_uleb(&mut b, 0); // prev_prev.next = 0
    b.push(0x0B);
    b.push(0x20); put_uleb(&mut b, l_prev);
    b.push(0x24); put_uleb(&mut b, 0); // __heap_ptr = prev
    b.push(0x05); // else keep merged prev in free list
    b.push(0x20); put_uleb(&mut b, l_prev);
    b.push(0x20); put_uleb(&mut b, l_cur);
    b.push(0x36); b.push(0x02); put_uleb(&mut b, 0); // prev.next = cur
    b.push(0x20); put_uleb(&mut b, l_prev);
    b.push(0x20); put_uleb(&mut b, l_blk_sz);
    b.push(0x36); b.push(0x02); put_uleb(&mut b, 4); // prev.size = blk_sz
    b.push(0x0B);

    b.push(0x05); // else NOT merged left
    // Tail rollback check: cur == 0 && blk + req == __heap_ptr
    b.push(0x20); put_uleb(&mut b, l_cur);
    b.push(0x45); // cur == 0
    b.push(0x04); b.push(VAL_I32);
    b.push(0x20); put_uleb(&mut b, l_blk);
    b.push(0x20); put_uleb(&mut b, l_req);
    b.push(0x6A);
    b.push(0x23); put_uleb(&mut b, 0); // __heap_ptr
    b.push(0x46);
    b.push(0x05);
    b.push(0x41); put_sleb32(&mut b, 0);
    b.push(0x0B);

    b.push(0x04); b.push(0x40); // if tail rollback (unmerged left)
    b.push(0x20); put_uleb(&mut b, l_prev); // prev == 0
    b.push(0x45);
    b.push(0x04); b.push(0x40);
    b.push(0x41); put_sleb32(&mut b, 0);
    b.push(0x24); put_uleb(&mut b, 2); // __free_head = 0
    b.push(0x05);
    b.push(0x20); put_uleb(&mut b, l_prev);
    b.push(0x41); put_sleb32(&mut b, 0);
    b.push(0x36); b.push(0x02); put_uleb(&mut b, 0); // prev.next = 0
    b.push(0x0B);
    b.push(0x20); put_uleb(&mut b, l_blk);
    b.push(0x24); put_uleb(&mut b, 0); // __heap_ptr = blk
    b.push(0x05); // else insert blk between prev and cur
    b.push(0x20); put_uleb(&mut b, l_blk);
    b.push(0x20); put_uleb(&mut b, l_cur);
    b.push(0x36); b.push(0x02); put_uleb(&mut b, 0); // blk.next = cur
    b.push(0x20); put_uleb(&mut b, l_blk);
    b.push(0x20); put_uleb(&mut b, l_req);
    b.push(0x36); b.push(0x02); put_uleb(&mut b, 4); // blk.size = req
    b.push(0x20); put_uleb(&mut b, l_prev); // prev == 0
    b.push(0x45);
    b.push(0x04); b.push(0x40);
    b.push(0x20); put_uleb(&mut b, l_blk);
    b.push(0x24); put_uleb(&mut b, 2); // __free_head = blk
    b.push(0x05);
    b.push(0x20); put_uleb(&mut b, l_prev);
    b.push(0x20); put_uleb(&mut b, l_blk);
    b.push(0x36); b.push(0x02); put_uleb(&mut b, 0); // prev.next = blk
    b.push(0x0B);
    b.push(0x0B);

    b.push(0x0B); // end merged-left if
    b.push(0x0B); // end func
    b
}

/// `__flint_extend(ptr: i32, size: i64) -> i64`: makes the block at `ptr` hold `size` bytes without
/// moving it. Gives 1 if it did, and 0 if the caller must allocate a new block and copy.
///
/// A block can grow if it is the last one before `__heap_ptr`, or if a large enough free block
/// starts where it ends. Without this, each doubling of a `Buf` needs a block that is larger than
/// all the blocks which it freed before, so that memory is never used again.
fn emit_extend_body(heap_base: i32) -> Vec<u8> {
    const PTR: u32 = 0;
    const SIZE: u32 = 1;
    const BLK: u32 = 2;
    const REQ: u32 = 3;
    const CUR: u32 = 4;
    const END: u32 = 5;
    const PREV: u32 = 6;
    const NODE: u32 = 7;
    const NEXT: u32 = 8;
    const LINK: u32 = 9;

    let mut b = Vec::new();
    put_uleb(&mut b, 1);
    put_uleb(&mut b, 8);
    b.push(VAL_I32);

    let get = |b: &mut Vec<u8>, l: u32| { b.push(0x20); put_uleb(b, l); };
    let set = |b: &mut Vec<u8>, l: u32| { b.push(0x21); put_uleb(b, l); };
    let int = |b: &mut Vec<u8>, v: i32| { b.push(0x41); put_sleb32(b, v); };
    let load = |b: &mut Vec<u8>, off: u32| { b.extend([0x28, 0x02]); put_uleb(b, off); };
    let store = |b: &mut Vec<u8>, off: u32| { b.extend([0x36, 0x02]); put_uleb(b, off); };
    let global_get = |b: &mut Vec<u8>, g: u32| { b.push(0x23); put_uleb(b, g); };
    let global_set = |b: &mut Vec<u8>, g: u32| { b.push(0x24); put_uleb(b, g); };
    // if <condition on the stack> { return value }
    let return_if = |b: &mut Vec<u8>, v: u8| b.extend([0x04, 0x40, 0x42, v, 0x0F, 0x0B]);
    const ADD: u8 = 0x6A;
    const SUB: u8 = 0x6B;
    const AND: u8 = 0x71;
    const NE: u8 = 0x47;
    const LT_U: u8 = 0x49;
    const GT_U: u8 = 0x4B;
    const LE_U: u8 = 0x4D;

    // A size that is too large is for `__flint_alloc`, which traps.
    get(&mut b, SIZE);
    b.push(0x42);
    put_sleb64(&mut b, MAX_ALLOC_BYTES as i64);
    b.push(0x56); // i64.gt_u
    return_if(&mut b, 0);

    // The same tests as in `__flint_free`: a null or static pointer, or not an allocated block.
    get(&mut b, PTR);
    int(&mut b, heap_base + HEAP_HDR_SIZE);
    b.push(LT_U);
    return_if(&mut b, 0);
    get(&mut b, PTR);
    int(&mut b, HEAP_HDR_SIZE);
    b.push(SUB);
    set(&mut b, BLK);
    get(&mut b, BLK);
    load(&mut b, 4);
    int(&mut b, ALLOC_MAGIC);
    b.push(NE);
    return_if(&mut b, 0);

    // req = (size + 31) & !15; the block can have this space already
    get(&mut b, SIZE);
    b.push(0xA7); // i32.wrap_i64
    int(&mut b, HEAP_HDR_SIZE + 15);
    b.push(ADD);
    int(&mut b, !15);
    b.push(AND);
    set(&mut b, REQ);
    get(&mut b, BLK);
    load(&mut b, 0);
    set(&mut b, CUR);
    get(&mut b, REQ);
    get(&mut b, CUR);
    b.push(LE_U);
    return_if(&mut b, 1);

    get(&mut b, BLK);
    get(&mut b, CUR);
    b.push(ADD);
    set(&mut b, END);

    // The last block: move __heap_ptr.
    get(&mut b, END);
    global_get(&mut b, 0);
    b.push(0x46); // i32.eq
    b.extend([0x04, 0x40]);
    {
        get(&mut b, BLK);
        get(&mut b, REQ);
        b.push(ADD);
        set(&mut b, END);
        get(&mut b, END); // more than 4 GiB
        get(&mut b, BLK);
        b.push(LT_U);
        return_if(&mut b, 0);
        get(&mut b, END);
        b.extend([0x3F, 0x00]); // memory.size
        int(&mut b, 16);
        b.push(0x74); // i32.shl
        b.push(GT_U);
        b.extend([0x04, 0x40]);
        {
            // pages = (end + 65535) >> 16 - memory.size, without a carry out of 32 bits
            get(&mut b, END);
            int(&mut b, 1);
            b.push(SUB);
            int(&mut b, 16);
            b.push(0x76); // i32.shr_u
            int(&mut b, 1);
            b.push(ADD);
            b.extend([0x3F, 0x00]);
            b.push(SUB);
            b.extend([0x40, 0x00]); // memory.grow
            int(&mut b, -1);
            b.push(0x46);
            return_if(&mut b, 0);
        }
        b.push(0x0B);
        get(&mut b, END);
        global_set(&mut b, 0);
        get(&mut b, BLK);
        get(&mut b, REQ);
        store(&mut b, 0);
        b.extend([0x42, 1, 0x0F]); // return 1
    }
    b.push(0x0B);

    // Find the free block that starts at `end`. The list is sorted by address.
    global_get(&mut b, 2);
    set(&mut b, NODE);
    b.extend([0x02, 0x40, 0x03, 0x40]); // block loop
    get(&mut b, NODE);
    b.push(0x45); // i32.eqz
    b.extend([0x0D, 1]);
    get(&mut b, NODE);
    get(&mut b, END);
    b.push(0x4F); // i32.ge_u
    b.extend([0x0D, 1]);
    get(&mut b, NODE);
    set(&mut b, PREV);
    get(&mut b, NODE);
    load(&mut b, 0);
    set(&mut b, NODE);
    b.extend([0x0C, 0, 0x0B, 0x0B]);
    get(&mut b, NODE);
    get(&mut b, END);
    b.push(NE);
    return_if(&mut b, 0);

    // cur = the size of both blocks
    get(&mut b, CUR);
    get(&mut b, NODE);
    load(&mut b, 4);
    b.push(ADD);
    set(&mut b, CUR);
    get(&mut b, CUR);
    get(&mut b, REQ);
    b.push(LT_U);
    return_if(&mut b, 0);
    get(&mut b, NODE);
    load(&mut b, 0);
    set(&mut b, NEXT);

    // link = the block that replaces `node` in the list: the rest of it, or its successor
    get(&mut b, CUR);
    get(&mut b, REQ);
    b.push(SUB);
    int(&mut b, HEAP_HDR_SIZE + 16);
    b.push(LT_U);
    b.extend([0x04, 0x40]);
    {
        get(&mut b, CUR);
        set(&mut b, REQ);
        get(&mut b, NEXT);
        set(&mut b, LINK);
    }
    b.push(0x05);
    {
        get(&mut b, BLK);
        get(&mut b, REQ);
        b.push(ADD);
        set(&mut b, LINK);
        get(&mut b, LINK);
        get(&mut b, NEXT);
        store(&mut b, 0);
        get(&mut b, LINK);
        get(&mut b, CUR);
        get(&mut b, REQ);
        b.push(SUB);
        store(&mut b, 4);
    }
    b.push(0x0B);
    get(&mut b, PREV);
    b.extend([0x04, 0x40]);
    get(&mut b, PREV);
    get(&mut b, LINK);
    store(&mut b, 0);
    b.push(0x05);
    get(&mut b, LINK);
    global_set(&mut b, 2);
    b.push(0x0B);
    get(&mut b, BLK);
    get(&mut b, REQ);
    store(&mut b, 0);
    b.extend([0x42, 1, 0x0B]);
    b
}

fn emit_alloc_zero_body(alloc_fn_idx: u32) -> Vec<u8> {
    let mut b = Vec::new();
    // 2 extra i32 locals: local 2 = total_bytes, local 3 = ptr
    put_uleb(&mut b, 1);
    put_uleb(&mut b, 2);
    b.push(VAL_I32);

    // total_bytes = count * elem_size
    b.push(0x20); put_uleb(&mut b, 0);
    b.push(0x20); put_uleb(&mut b, 1);
    b.push(0x6C); // i32.mul
    b.push(0x22); put_uleb(&mut b, 2); // local.tee 2

    // ptr = __flint_alloc(total_bytes)
    b.push(0x10); put_uleb(&mut b, alloc_fn_idx);
    b.push(0x22); put_uleb(&mut b, 3); // local.tee 3 (leaves ptr on stack as dst for memory.fill)

    // memory.fill(ptr, 0, total_bytes)
    b.push(0x41); put_sleb32(&mut b, 0);
    b.push(0x20); put_uleb(&mut b, 2);
    b.extend_from_slice(&[0xFC, 0x0B, 0x00]);

    // return ptr
    b.push(0x20); put_uleb(&mut b, 3);
    b.push(0x0B);
    b
}

/// Compact bump-only 16-byte-aligned allocator used under `-Oz --no-glue` when `__flint_free` is omitted.
fn emit_bump_alloc_body() -> Vec<u8> {
    let mut b = Vec::new();
    // 4 extra i32 locals: 1 = req, 2 = ptr, 3 = end, 4 = cur_bytes
    put_uleb(&mut b, 1);
    put_uleb(&mut b, 4);
    b.push(VAL_I32);

    // req = (size < 1) ? 16 : ((size + 15) & !15)
    b.push(0x20); put_uleb(&mut b, 0);
    b.push(0x41); put_sleb32(&mut b, 1);
    b.push(0x48); // i32.lt_s
    b.push(0x04); b.push(VAL_I32);
    b.push(0x41); put_sleb32(&mut b, 16);
    b.push(0x05);
    b.push(0x20); put_uleb(&mut b, 0);
    b.push(0x41); put_sleb32(&mut b, 15);
    b.push(0x6A);
    b.push(0x41); put_sleb32(&mut b, !15);
    b.push(0x71);
    b.push(0x0B);
    b.push(0x21); put_uleb(&mut b, 1); // local.set req

    // ptr = (__heap_ptr + 15) & !15
    b.push(0x23); put_uleb(&mut b, 0);
    b.push(0x41); put_sleb32(&mut b, 15);
    b.push(0x6A);
    b.push(0x41); put_sleb32(&mut b, !15);
    b.push(0x71);
    b.push(0x22); put_uleb(&mut b, 2); // tee ptr

    // end = ptr + req
    b.push(0x20); put_uleb(&mut b, 1);
    b.push(0x6A);
    b.push(0x22); put_uleb(&mut b, 3); // tee end

    // cur_bytes = memory.size << 16
    b.push(0x3F); b.push(0x00);
    b.push(0x41); put_sleb32(&mut b, 16);
    b.push(0x74);
    b.push(0x22); put_uleb(&mut b, 4); // tee cur_bytes

    // if end >_u cur_bytes { memory.grow(...) }
    b.push(0x4B);
    b.push(0x04); b.push(0x40);
    b.push(0x20); put_uleb(&mut b, 3);
    b.push(0x20); put_uleb(&mut b, 4);
    b.push(0x6B);
    b.push(0x41); put_sleb32(&mut b, 65535);
    b.push(0x6A);
    b.push(0x41); put_sleb32(&mut b, 16);
    b.push(0x76);
    b.push(0x40); b.push(0x00);
    b.push(0x41); put_sleb32(&mut b, -1);
    b.push(0x46);
    b.push(0x04); b.push(0x40);
    b.push(0x00);
    b.push(0x0B);
    b.push(0x0B);

    // __heap_ptr = end; return ptr
    b.push(0x20); put_uleb(&mut b, 3);
    b.push(0x24); put_uleb(&mut b, 0);
    b.push(0x20); put_uleb(&mut b, 2);
    b.push(0x0B);
    b
}

fn emit_reset_heap_body(heap_base: i32) -> Vec<u8> {
    let mut b = Vec::new();
    put_uleb(&mut b, 0);
    b.push(0x41);
    put_sleb32(&mut b, heap_base);
    b.push(0x24);
    put_uleb(&mut b, 0);
    b.push(0x41);
    put_sleb32(&mut b, 0);
    b.push(0x24);
    put_uleb(&mut b, 2);
    b.push(0x0B);
    b
}

#[derive(Clone, Copy)]
struct WasmRuntimeFns {
    alloc_fn_idx: u32,
    free_fn_idx: u32,
    free_has_size_param: bool,
    alloc_zero_fn_idx: u32,
}

struct WasmFnEmitter<'a> {
    f: &'a SsaFn,
    fn_indices: &'a BTreeMap<String, u32>,
    fn_param_tys: &'a BTreeMap<String, Vec<SsaTy>>,
    str_addrs: &'a [u32],
    rt_fns: WasmRuntimeFns,
    val_local: BTreeMap<ValId, (u32, SsaTy)>,
    slot_local: Vec<(u32, SsaTy)>,
    alloca_off: BTreeMap<ValId, i32>,
    frame_base_local: Option<u32>,
    umulhi_locals: Option<(u32, u32, u32, u32)>,
    frame_size: i32,
    /// Stack of enclosing WASM structured labels: `(target_bb, depth_at_open)`.
    label_stack: Vec<(BlockId, u32)>,
    cur_depth: u32,
    /// Values of the constants emitted so far.
    consts: BTreeMap<ValId, u64>,
    code: Vec<u8>,
}

fn emit_ssa_fn_body(
    f: &SsaFn,
    fn_indices: &BTreeMap<String, u32>,
    fn_param_tys: &BTreeMap<String, Vec<SsaTy>>,
    str_addrs: &[u32],
    rt_fns: WasmRuntimeFns,
) -> Result<Vec<u8>, String> {
    let mut val_local: BTreeMap<ValId, (u32, SsaTy)> = BTreeMap::new();
    let mut extra_locals: Vec<u8> = Vec::new();
    let num_params = f.params.len() as u32;

    for (i, &(v, ty)) in f.blocks[0].params.iter().enumerate() {
        val_local.insert(v, (i as u32, ty));
    }

    let mut alloca_off: BTreeMap<ValId, i32> = BTreeMap::new();
    let mut frame_size: i32 = 0;
    for blk in &f.blocks {
        for inst in &blk.insts {
            if let SsaInst::Alloca { dst, bytes } = inst {
                let sz = ((*bytes + 15) & !15) as i32;
                alloca_off.insert(*dst, frame_size);
                frame_size += sz.max(16);
            }
        }
    }

    let has_umulhi = f.blocks.iter().any(|blk| {
        blk.insts
            .iter()
            .any(|inst| matches!(inst, SsaInst::BinOp { op: SsaBinOp::UMulHi, .. }))
    });
    let mut slot_local = vec![(0u32, SsaTy::I64); f.slots.len()];
    let mut alloc_local = |wty: u8| -> u32 {
        let idx = num_params + extra_locals.len() as u32;
        extra_locals.push(wty);
        idx
    };
    let frame_base_local = if frame_size > 0 { Some(alloc_local(VAL_I32)) } else { None };
    let umulhi_locals = if has_umulhi {
        Some((
            alloc_local(VAL_I64),
            alloc_local(VAL_I64),
            alloc_local(VAL_I64),
            alloc_local(VAL_I64),
        ))
    } else {
        None
    };
    for (si, &sty) in f.slots.iter().enumerate() {
        slot_local[si] = (alloc_local(ssa_to_wasm_ty(sty)?), sty);
    }
    for (bi, blk) in f.blocks.iter().enumerate() {
        if bi > 0 {
            for &(v, ty) in &blk.params {
                val_local.insert(v, (alloc_local(ssa_to_wasm_ty(ty)?), ty));
            }
        }
        for inst in &blk.insts {
            if let Some((v, ty)) = inst.dst() {
                val_local.insert(v, (alloc_local(ssa_to_wasm_ty(ty)?), ty));
            }
        }
    }

    let mut em = WasmFnEmitter {
        f,
        fn_indices,
        fn_param_tys,
        str_addrs,
        rt_fns,
        val_local,
        slot_local,
        alloca_off,
        frame_base_local,
        umulhi_locals,
        frame_size,
        label_stack: Vec::new(),
        cur_depth: 0,
        consts: BTreeMap::new(),
        code: Vec::new(),
    };

    // Reserve fixed shadow-stack frame once on entry (zero growth inside loops!)
    if let Some(fb_loc) = frame_base_local {
        em.code.push(0x23); put_uleb(&mut em.code, 1); // global.get __stack_ptr
        em.code.push(0x41); put_sleb32(&mut em.code, frame_size);
        em.code.push(0x6B); // i32.sub
        em.code.push(0x22); put_uleb(&mut em.code, fb_loc); // local.tee frame_base
        em.code.push(0x24); put_uleb(&mut em.code, 1); // global.set __stack_ptr
    }

    em.emit_region(BlockId(0), None)?;

    if f.ret != SsaTy::Void {
        em.code.push(0x00); // unreachable (satisfies WASM stack typing after explicit return)
    }
    em.code.push(0x0B); // end func

    let mut body = Vec::new();
    let mut groups: Vec<(u32, u8)> = Vec::new();
    for ty in extra_locals {
        if let Some(last) = groups.last_mut() {
            if last.1 == ty {
                last.0 += 1;
                continue;
            }
        }
        groups.push((1, ty));
    }
    put_uleb(&mut body, groups.len() as u32);
    for (cnt, ty) in groups {
        put_uleb(&mut body, cnt);
        body.push(ty);
    }
    body.extend_from_slice(&em.code);
    Ok(body)
}

impl<'a> WasmFnEmitter<'a> {
    /// Sizes have 64 bits, but an address has 32: trap if an allocation is too large, instead of
    /// allocating the low 32 bits of its size.
    fn trap_if_too_large(&mut self, count: ValId, elem_size: Option<ValId>) {
        let known = |v: ValId| self.consts.get(&v).copied();
        let esz = match elem_size {
            Some(e) => known(e),
            None => Some(1),
        };
        if let (Some(n), Some(e)) = (known(count), esz) {
            if n.checked_mul(e).is_some_and(|b| b <= MAX_ALLOC_BYTES) {
                return;
            }
        }
        self.get_as(count, SsaTy::I64);
        if let Some(e) = elem_size {
            self.get_as(e, SsaTy::I64);
            self.code.push(0x7E); // i64.mul
        }
        self.code.push(0x42);
        put_sleb64(&mut self.code, MAX_ALLOC_BYTES as i64);
        self.code.push(0x56); // i64.gt_u
        self.code.extend_from_slice(&[0x04, 0x40, 0x00, 0x0B]); // if unreachable end
    }

    fn get_as(&mut self, v: ValId, want: SsaTy) {
        let (idx, have) = self.val_local[&v];
        self.code.push(0x20);
        put_uleb(&mut self.code, idx);
        match (have, want) {
            (SsaTy::I64, SsaTy::Ptr) => self.code.push(0xA7), // i32.wrap_i64
            (SsaTy::Ptr, SsaTy::I64) => self.code.push(0xAD), // i64.extend_i32_u
            _ => {}
        }
    }

    fn set_val(&mut self, v: ValId) {
        let (idx, _) = self.val_local[&v];
        self.code.push(0x21);
        put_uleb(&mut self.code, idx);
    }

    fn find_label_depth(&self, target: BlockId) -> Option<u32> {
        for &(bb, open_depth) in self.label_stack.iter().rev() {
            if bb == target {
                return Some(self.cur_depth - open_depth);
            }
        }
        None
    }

    /// Detect if a loop body uses a separate `inc_bb` (from `for ... in lo..hi` loops):
    /// `inc_bb` is a block whose terminator jumps directly back to `hdr_bb` and is NOT `body_bb` itself.
    fn find_for_inc_block(&self, hdr_bb: BlockId, body_bb: BlockId, exit_bb: BlockId) -> Option<BlockId> {
        let body_reach = self.reachable(body_bb, Some(hdr_bb), Some(exit_bb));
        let mut back_jumpers: Vec<BlockId> = body_reach
            .into_iter()
            .filter(|&bb| {
                bb != body_bb
                    && matches!(
                        self.f.blocks[bb.0 as usize].term,
                        Terminator::Jump { target, .. } if target == hdr_bb
                    )
            })
            .collect();
        if back_jumpers.len() == 1 {
            let cand = back_jumpers.pop().unwrap();
            // Verify it looks like an increment block (small block jumping to hdr)
            if self.f.blocks[cand.0 as usize].insts.len() <= 6 {
                return Some(cand);
            }
        }
        None
    }

    fn emit_region(&mut self, mut cur: BlockId, stop: Option<BlockId>) -> Result<(), String> {
        loop {
            if Some(cur) == stop {
                return Ok(());
            }
            let blk = self.f.blocks[cur.0 as usize].clone();

            if let Some(exit_bb) = blk.inline_exit {
                if let Terminator::Jump { target, .. } = &blk.term {
                    // Structured WASM block wrapping an inlined callee's early returns -> `br $exit_bb`
                    self.code.push(0x02); self.code.push(0x40); // block $exit_bb
                    self.cur_depth += 1;
                    self.label_stack.push((exit_bb, self.cur_depth));

                    self.emit_region(*target, Some(exit_bb))?;

                    self.label_stack.pop();
                    self.cur_depth -= 1;
                    self.code.push(0x0B); // end block
                    cur = exit_bb;
                    continue;
                }
            }

            if blk.is_loop_header {
                if let Terminator::Branch { cond, then_bb, else_bb, .. } = &blk.term {
                    let inc_opt = self.find_for_inc_block(cur, *then_bb, *else_bb);

                    // block $exit
                    self.code.push(0x02); self.code.push(0x40);
                    self.cur_depth += 1;
                    self.label_stack.push((*else_bb, self.cur_depth));

                    // loop $hdr
                    self.code.push(0x03); self.code.push(0x40);
                    self.cur_depth += 1;
                    self.label_stack.push((cur, self.cur_depth));

                    self.emit_block_insts(&blk)?;
                    self.get_as(*cond, SsaTy::I64);
                    self.code.push(0x50); // i64.eqz
                    self.code.push(0x0D); put_uleb(&mut self.code, 1); // br_if $exit

                    if let Some(inc_bb) = inc_opt {
                        // block $cont (target = inc_bb)
                        self.code.push(0x02); self.code.push(0x40);
                        self.cur_depth += 1;
                        self.label_stack.push((inc_bb, self.cur_depth));

                        self.emit_region(*then_bb, Some(inc_bb))?;

                        self.label_stack.pop();
                        self.cur_depth -= 1;
                        self.code.push(0x0B); // end block $cont

                        let inc_blk = self.f.blocks[inc_bb.0 as usize].clone();
                        self.emit_block_insts(&inc_blk)?;
                    } else {
                        self.emit_region(*then_bb, Some(cur))?;
                    }

                    self.code.push(0x0C); put_uleb(&mut self.code, 0); // br $hdr

                    self.label_stack.pop();
                    self.cur_depth -= 1;
                    self.code.push(0x0B); // end loop

                    self.label_stack.pop();
                    self.cur_depth -= 1;
                    self.code.push(0x0B); // end block

                    cur = *else_bb;
                    continue;
                }
            }

            self.emit_block_insts(&blk)?;

            match &blk.term {
                Terminator::Return(None) if self.f.ret != SsaTy::Void => {
                    // The end of a body in which each path returned before: the program cannot come here.
                    self.code.push(0x00); // unreachable
                    return Ok(());
                }
                Terminator::Return(opt) => {
                    if let Some(fb_loc) = self.frame_base_local {
                        self.code.push(0x20); put_uleb(&mut self.code, fb_loc);
                        self.code.push(0x41); put_sleb32(&mut self.code, self.frame_size);
                        self.code.push(0x6A); // i32.add
                        self.code.push(0x24); put_uleb(&mut self.code, 1); // restore __stack_ptr
                    }
                    if let Some(v) = opt {
                        self.get_as(*v, self.f.ret);
                    }
                    self.code.push(0x0F); // return
                    return Ok(());
                }
                Terminator::Jump { target, .. } => {
                    if Some(*target) == stop {
                        return Ok(());
                    }
                    if let Some(rel_depth) = self.find_label_depth(*target) {
                        self.code.push(0x0C); // br (break or continue!)
                        put_uleb(&mut self.code, rel_depth);
                        return Ok(());
                    }
                    cur = *target;
                }
                Terminator::Branch { cond, then_bb, else_bb, .. } => {
                    let merge = self.find_merge_block(cur, *then_bb, *else_bb, stop);
                    self.get_as(*cond, SsaTy::I64);
                    self.code.push(0xA7); // i32.wrap_i64
                    self.code.push(0x04); self.code.push(0x40); // if void
                    self.cur_depth += 1;
                    self.emit_region(*then_bb, merge.or(stop))?;
                    self.code.push(0x05); // else
                    self.emit_region(*else_bb, merge.or(stop))?;
                    self.cur_depth -= 1;
                    self.code.push(0x0B); // end if
                    if let Some(m) = merge {
                        cur = m;
                    } else {
                        return Ok(());
                    }
                }
            }
        }
    }

    fn find_merge_block(
        &self,
        cur: BlockId,
        a: BlockId,
        b: BlockId,
        stop: Option<BlockId>,
    ) -> Option<BlockId> {
        let mut stops: BTreeSet<BlockId> = self.label_stack.iter().map(|(bb, _)| *bb).collect();
        if let Some(s) = stop {
            stops.insert(s);
        }
        let ra = self.reachable_set(a, &stops);
        let rb = self.reachable_set(b, &stops);
        ra.intersection(&rb).copied().find(|&id| id.0 > cur.0)
    }

    fn reachable_set(&self, start: BlockId, stops: &BTreeSet<BlockId>) -> BTreeSet<BlockId> {
        let mut vis = BTreeSet::new();
        let mut stack = vec![start];
        while let Some(bb) = stack.pop() {
            if stops.contains(&bb) || !vis.insert(bb) {
                continue;
            }
            match &self.f.blocks[bb.0 as usize].term {
                Terminator::Jump { target, .. } => stack.push(*target),
                Terminator::Branch { then_bb, else_bb, .. } => {
                    stack.push(*then_bb);
                    stack.push(*else_bb);
                }
                Terminator::Return(_) => {}
            }
        }
        vis
    }

    fn reachable(&self, start: BlockId, stop1: Option<BlockId>, stop2: Option<BlockId>) -> BTreeSet<BlockId> {
        let mut stops = BTreeSet::new();
        if let Some(s) = stop1 { stops.insert(s); }
        if let Some(s) = stop2 { stops.insert(s); }
        self.reachable_set(start, &stops)
    }

    fn emit_block_insts(&mut self, blk: &SsaBlock) -> Result<(), String> {
        for inst in &blk.insts {
            match inst {
                SsaInst::ConstI64 { dst, val } => {
                    self.consts.insert(*dst, *val);
                    self.code.push(0x42);
                    put_sleb64(&mut self.code, *val as i64);
                    self.set_val(*dst);
                }
                SsaInst::ConstF32 { dst, bits } => {
                    self.code.push(0x43);
                    self.code.extend_from_slice(&bits.to_le_bytes());
                    self.set_val(*dst);
                }
                SsaInst::ConstF64 { dst, bits } => {
                    self.code.push(0x44);
                    self.code.extend_from_slice(&bits.to_le_bytes());
                    self.set_val(*dst);
                }
                SsaInst::StrPtr { dst, str_idx } => {
                    let addr = self.str_addrs[*str_idx as usize];
                    self.code.push(0x41);
                    put_sleb32(&mut self.code, addr as i32);
                    self.set_val(*dst);
                }
                SsaInst::Alloca { dst, .. } => {
                    let fb = self.frame_base_local.unwrap();
                    let off = self.alloca_off[dst];
                    self.code.push(0x20); put_uleb(&mut self.code, fb);
                    if off != 0 {
                        self.code.push(0x41); put_sleb32(&mut self.code, off);
                        self.code.push(0x6A); // i32.add
                    }
                    self.set_val(*dst);
                }
                SsaInst::Alloc { dst, size } => {
                    self.trap_if_too_large(*size, None);
                    self.get_as(*size, SsaTy::Ptr); // i32 size
                    self.code.push(0x10);
                    put_uleb(&mut self.code, self.rt_fns.alloc_fn_idx);
                    self.code.push(0xAD); // i64.extend_i32_u
                    self.set_val(*dst);
                }
                SsaInst::AllocZero { dst, count, elem_size } => {
                    self.trap_if_too_large(*count, Some(*elem_size));
                    self.get_as(*count, SsaTy::Ptr);
                    self.get_as(*elem_size, SsaTy::Ptr);
                    self.code.push(0x10);
                    put_uleb(&mut self.code, self.rt_fns.alloc_zero_fn_idx);
                    self.code.push(0xAD); // i64.extend_i32_u
                    self.set_val(*dst);
                }
                SsaInst::MemCopy { dst_ptr, src_ptr, bytes } => {
                    self.get_as(*dst_ptr, SsaTy::Ptr);
                    self.get_as(*src_ptr, SsaTy::Ptr);
                    self.get_as(*bytes, SsaTy::Ptr);
                    self.code.extend_from_slice(&[0xFC, 0x0A, 0x00, 0x00]); // memory.copy 0 0
                }
                SsaInst::MemSet { dst_ptr, byte_val, bytes } => {
                    self.get_as(*dst_ptr, SsaTy::Ptr);
                    self.get_as(*byte_val, SsaTy::Ptr);
                    self.get_as(*bytes, SsaTy::Ptr);
                    self.code.extend_from_slice(&[0xFC, 0x0B, 0x00]); // memory.fill 0
                }
                SsaInst::Free { ptr } => {
                    self.get_as(*ptr, SsaTy::Ptr); // i32 user pointer
                    if self.rt_fns.free_has_size_param {
                        self.code.push(0x41); // i32.const 0 (true size read from 16-byte header)
                        put_sleb32(&mut self.code, 0);
                    }
                    self.code.push(0x10);
                    put_uleb(&mut self.code, self.rt_fns.free_fn_idx);
                }
                SsaInst::CallIndirect { .. }
                | SsaInst::FnAddr { .. }
                | SsaInst::CallIndirectC { .. } => {
                    return Err("wasm32 backend: native C FFI calls/function pointers require arm64 or x86_64-linux target".to_string());
                }
                SsaInst::CallC { dst, callee, args, arg_abis, ret_abi, ret_ptr } => {
                    if ret_ptr.is_some()
                        || !matches!(ret_abi, flint_ir::CAbiArg::Scalar(_, _))
                        || arg_abis.iter().any(|a| !matches!(a, flint_ir::CAbiArg::Scalar(_, _)))
                    {
                        return Err("wasm32 backend: native C FFI struct calls require arm64 or x86_64-linux target".to_string());
                    }
                    let ptys = self.fn_param_tys.get(callee).cloned().unwrap_or_default();
                    for (i, &a) in args.iter().enumerate() {
                        let want = ptys.get(i).copied().unwrap_or(SsaTy::I64);
                        self.get_as(a, want);
                    }
                    let fidx = self
                        .fn_indices
                        .get(callee)
                        .copied()
                        .ok_or_else(|| format!("wasm codegen: unknown callee `{callee}`"))?;
                    self.code.push(0x10);
                    put_uleb(&mut self.code, fidx);
                    if let Some(d) = dst {
                        self.set_val(*d);
                    }
                }
                SsaInst::TargetOs { dst } | SsaInst::CpuFeature { dst, .. } => {
                    self.code.push(0x42); // i64.const 0 (WASM32)
                    put_sleb64(&mut self.code, 0);
                    self.set_val(*dst);
                }
                SsaInst::Check { cond, .. } => {
                    self.get_as(*cond, SsaTy::I64);
                    self.code.push(0x50); // i64.eqz
                    self.code.push(0x04); self.code.push(0x40); // if void
                    self.code.push(0x00); // unreachable (trap!)
                    self.code.push(0x0B); // end if
                }
                SsaInst::ClockNowNs { .. }
                | SsaInst::PrintU64 { .. }
                | SsaInst::PrintF64 { .. }
                | SsaInst::PrintStr { .. }
                | SsaInst::ArgvPath { .. }
                | SsaInst::ArgvThreads { .. }
                | SsaInst::MmapFile { .. }
                | SsaInst::RunSliceJobs { .. }
                | SsaInst::SpawnThread { .. }
                | SsaInst::JoinThread { .. } => {
                    return Err("native OS I/O instruction (`Fs.mmap`/`Fs.print_*`/`Args`/`Clock`) is not supported in wasm32 exports".to_string());
                }
                SsaInst::Not { dst, val } => {
                    self.get_as(*val, SsaTy::I64);
                    self.code.push(0x50);
                    self.code.push(0xAD);
                    self.set_val(*dst);
                }
                SsaInst::Select { dst, cond, if_true, if_false } => {
                    self.get_as(*if_true, SsaTy::I64);
                    self.get_as(*if_false, SsaTy::I64);
                    self.get_as(*cond, SsaTy::I64);
                    self.code.push(0x50); // i64.eqz -> i32 (0 if true, 1 if false)
                    self.code.push(0x45); // i32.eqz -> i32 (1 if true, 0 if false)
                    self.code.push(0x1B); // select
                    self.set_val(*dst);
                }
                SsaInst::FSelect { dst, ty, cond, if_true, if_false } => {
                    self.get_as(*if_true, *ty);
                    self.get_as(*if_false, *ty);
                    self.get_as(*cond, SsaTy::I64);
                    self.code.push(0x50); // i64.eqz -> i32 (0 if true, 1 if false)
                    self.code.push(0x45); // i32.eqz -> i32 (1 if true, 0 if false)
                    self.code.push(0x1B); // select
                    self.set_val(*dst);
                }
                SsaInst::FBinOp { dst, op, ty, lhs, rhs } => {
                    self.get_as(*lhs, *ty);
                    self.get_as(*rhs, *ty);
                    let opcode = match (ty, op) {
                        (SsaTy::F32, SsaFBinOp::Add) => 0x92,
                        (SsaTy::F32, SsaFBinOp::Sub) => 0x93,
                        (SsaTy::F32, SsaFBinOp::Mul) => 0x94,
                        (SsaTy::F32, SsaFBinOp::Div) => 0x95,
                        (SsaTy::F32, SsaFBinOp::Min) => 0x96,
                        (SsaTy::F32, SsaFBinOp::Max) => 0x97,
                        (SsaTy::F64, SsaFBinOp::Add) => 0xA0,
                        (SsaTy::F64, SsaFBinOp::Sub) => 0xA1,
                        (SsaTy::F64, SsaFBinOp::Mul) => 0xA2,
                        (SsaTy::F64, SsaFBinOp::Div) => 0xA3,
                        (SsaTy::F64, SsaFBinOp::Min) => 0xA4,
                        (SsaTy::F64, SsaFBinOp::Max) => 0xA5,
                        _ => return Err(format!("wasm codegen: invalid FBinOp type {ty:?}")),
                    };
                    self.code.push(opcode);
                    self.set_val(*dst);
                }
                SsaInst::FCmp { dst, op, ty, lhs, rhs } => {
                    self.get_as(*lhs, *ty);
                    self.get_as(*rhs, *ty);
                    let opcode = match (ty, op) {
                        (SsaTy::F32, SsaFCmpOp::Eq) => 0x5B,
                        (SsaTy::F32, SsaFCmpOp::Ne) => 0x5C,
                        (SsaTy::F32, SsaFCmpOp::Lt) => 0x5D,
                        (SsaTy::F32, SsaFCmpOp::Gt) => 0x5E,
                        (SsaTy::F32, SsaFCmpOp::Le) => 0x5F,
                        (SsaTy::F32, SsaFCmpOp::Ge) => 0x60,
                        (SsaTy::F64, SsaFCmpOp::Eq) => 0x61,
                        (SsaTy::F64, SsaFCmpOp::Ne) => 0x62,
                        (SsaTy::F64, SsaFCmpOp::Lt) => 0x63,
                        (SsaTy::F64, SsaFCmpOp::Gt) => 0x64,
                        (SsaTy::F64, SsaFCmpOp::Le) => 0x65,
                        (SsaTy::F64, SsaFCmpOp::Ge) => 0x66,
                        _ => return Err(format!("wasm codegen: invalid FCmp type {ty:?}")),
                    };
                    self.code.push(opcode);
                    self.code.push(0xAD); // i64.extend_i32_u
                    self.set_val(*dst);
                }
                SsaInst::FUnary { dst, op, ty, val } => {
                    self.get_as(*val, *ty);
                    let opcode = match (ty, op) {
                        (SsaTy::F32, SsaFUnaryOp::Abs) => 0x8B,
                        (SsaTy::F32, SsaFUnaryOp::Neg) => 0x8C,
                        (SsaTy::F32, SsaFUnaryOp::Ceil) => 0x8D,
                        (SsaTy::F32, SsaFUnaryOp::Floor) => 0x8E,
                        (SsaTy::F32, SsaFUnaryOp::Trunc) => 0x8F,
                        (SsaTy::F32, SsaFUnaryOp::Round) => 0x90,
                        (SsaTy::F32, SsaFUnaryOp::Sqrt) => 0x91,
                        (SsaTy::F64, SsaFUnaryOp::Abs) => 0x99,
                        (SsaTy::F64, SsaFUnaryOp::Neg) => 0x9A,
                        (SsaTy::F64, SsaFUnaryOp::Ceil) => 0x9B,
                        (SsaTy::F64, SsaFUnaryOp::Floor) => 0x9C,
                        (SsaTy::F64, SsaFUnaryOp::Trunc) => 0x9D,
                        (SsaTy::F64, SsaFUnaryOp::Round) => 0x9E,
                        (SsaTy::F64, SsaFUnaryOp::Sqrt) => 0x9F,
                        _ => return Err(format!("wasm codegen: invalid FUnary type {ty:?}")),
                    };
                    self.code.push(opcode);
                    self.set_val(*dst);
                }
                SsaInst::FMadd { dst, ty, a, b, c } => {
                    let (mul_op, add_op) = match ty {
                        SsaTy::F32 => (0x94, 0x92),
                        SsaTy::F64 => (0xA2, 0xA0),
                        _ => return Err(format!("wasm codegen: invalid FMadd type {ty:?}")),
                    };
                    self.get_as(*a, *ty);
                    self.get_as(*b, *ty);
                    self.code.push(mul_op);
                    self.get_as(*c, *ty);
                    self.code.push(add_op);
                    self.set_val(*dst);
                }
                SsaInst::FCast { dst, kind, val } => {
                    match kind {
                        SsaFCastKind::U64ToF32 => {
                            self.get_as(*val, SsaTy::I64);
                            self.code.push(0xB5); // f32.convert_i64_u
                        }
                        SsaFCastKind::U64ToF64 => {
                            self.get_as(*val, SsaTy::I64);
                            self.code.push(0xBA); // f64.convert_i64_u
                        }
                        SsaFCastKind::I64ToF32 => {
                            self.get_as(*val, SsaTy::I64);
                            self.code.push(0xB4); // f32.convert_i64_s
                        }
                        SsaFCastKind::I64ToF64 => {
                            self.get_as(*val, SsaTy::I64);
                            self.code.push(0xB9); // f64.convert_i64_s
                        }
                        SsaFCastKind::F32ToU64 => {
                            self.get_as(*val, SsaTy::F32);
                            self.code.push(0xAF); // i64.trunc_f32_u
                        }
                        SsaFCastKind::F64ToU64 => {
                            self.get_as(*val, SsaTy::F64);
                            self.code.push(0xB1); // i64.trunc_f64_u
                        }
                        SsaFCastKind::F32ToI64 => {
                            self.get_as(*val, SsaTy::F32);
                            self.code.push(0xAE); // i64.trunc_f32_s
                        }
                        SsaFCastKind::F64ToI64 => {
                            self.get_as(*val, SsaTy::F64);
                            self.code.push(0xB0); // i64.trunc_f64_s
                        }
                        SsaFCastKind::F32ToF64 => {
                            self.get_as(*val, SsaTy::F32);
                            self.code.push(0xBB); // f64.promote_f32
                        }
                        SsaFCastKind::F64ToF32 => {
                            self.get_as(*val, SsaTy::F64);
                            self.code.push(0xB6); // f32.demote_f64
                        }
                        SsaFCastKind::F32ToBits => {
                            self.get_as(*val, SsaTy::F32);
                            self.code.push(0xBC); // i32.reinterpret_f32
                            self.code.push(0xAD); // i64.extend_i32_u
                        }
                        SsaFCastKind::BitsToF32 => {
                            self.get_as(*val, SsaTy::I64);
                            self.code.push(0xA7); // i32.wrap_i64
                            self.code.push(0xBE); // f32.reinterpret_i32
                        }
                        SsaFCastKind::F64ToBits => {
                            self.get_as(*val, SsaTy::F64);
                            self.code.push(0xBD); // i64.reinterpret_f64
                        }
                        SsaFCastKind::BitsToF64 => {
                            self.get_as(*val, SsaTy::I64);
                            self.code.push(0xBF); // f64.reinterpret_i64
                        }
                    }
                    self.set_val(*dst);
                }
                SsaInst::BinOp { dst, op, lhs, rhs } => {
                    self.get_as(*lhs, SsaTy::I64);
                    self.get_as(*rhs, SsaTy::I64);
                    match op {
                        SsaBinOp::Add => self.code.push(0x7C),
                        SsaBinOp::Sub => self.code.push(0x7D),
                        SsaBinOp::Mul => self.code.push(0x7E),
                        SsaBinOp::UMulHi => {
                            let (la, lb, lp1, lp2) = self.umulhi_locals.expect("umulhi scratch locals");
                            let mask32 = 0xFFFF_FFFFi64;
                            // Pop [a, b] into (la, lb)
                            self.code.push(0x21); put_uleb(&mut self.code, lb);
                            self.code.push(0x21); put_uleb(&mut self.code, la);
                            // p0_hi = ((la & mask32) * (lb & mask32)) >>u 32
                            self.code.push(0x20); put_uleb(&mut self.code, la);
                            self.code.push(0x42); put_sleb64(&mut self.code, mask32);
                            self.code.push(0x83);
                            self.code.push(0x20); put_uleb(&mut self.code, lb);
                            self.code.push(0x42); put_sleb64(&mut self.code, mask32);
                            self.code.push(0x83);
                            self.code.push(0x7E);
                            self.code.push(0x42); put_sleb64(&mut self.code, 32);
                            self.code.push(0x88);
                            // lp1 = (la & mask32) * (lb >>u 32); stack += lp1 & mask32
                            self.code.push(0x20); put_uleb(&mut self.code, la);
                            self.code.push(0x42); put_sleb64(&mut self.code, mask32);
                            self.code.push(0x83);
                            self.code.push(0x20); put_uleb(&mut self.code, lb);
                            self.code.push(0x42); put_sleb64(&mut self.code, 32);
                            self.code.push(0x88);
                            self.code.push(0x7E);
                            self.code.push(0x22); put_uleb(&mut self.code, lp1);
                            self.code.push(0x42); put_sleb64(&mut self.code, mask32);
                            self.code.push(0x83);
                            self.code.push(0x7C);
                            // lp2 = (la >>u 32) * (lb & mask32); stack = (stack + (lp2 & mask32)) >>u 32
                            self.code.push(0x20); put_uleb(&mut self.code, la);
                            self.code.push(0x42); put_sleb64(&mut self.code, 32);
                            self.code.push(0x88);
                            self.code.push(0x20); put_uleb(&mut self.code, lb);
                            self.code.push(0x42); put_sleb64(&mut self.code, mask32);
                            self.code.push(0x83);
                            self.code.push(0x7E);
                            self.code.push(0x22); put_uleb(&mut self.code, lp2);
                            self.code.push(0x42); put_sleb64(&mut self.code, mask32);
                            self.code.push(0x83);
                            self.code.push(0x7C);
                            self.code.push(0x42); put_sleb64(&mut self.code, 32);
                            self.code.push(0x88);
                            // stack += (lp1 >>u 32) + (lp2 >>u 32) + (la >>u 32) * (lb >>u 32)
                            self.code.push(0x20); put_uleb(&mut self.code, lp1);
                            self.code.push(0x42); put_sleb64(&mut self.code, 32);
                            self.code.push(0x88);
                            self.code.push(0x7C);
                            self.code.push(0x20); put_uleb(&mut self.code, lp2);
                            self.code.push(0x42); put_sleb64(&mut self.code, 32);
                            self.code.push(0x88);
                            self.code.push(0x7C);
                            self.code.push(0x20); put_uleb(&mut self.code, la);
                            self.code.push(0x42); put_sleb64(&mut self.code, 32);
                            self.code.push(0x88);
                            self.code.push(0x20); put_uleb(&mut self.code, lb);
                            self.code.push(0x42); put_sleb64(&mut self.code, 32);
                            self.code.push(0x88);
                            self.code.push(0x7E);
                            self.code.push(0x7C);
                        }
                        SsaBinOp::UDiv => self.code.push(0x80),
                        SsaBinOp::URem => self.code.push(0x82),
                        SsaBinOp::SDiv => self.code.push(0x7F),
                        SsaBinOp::SRem => self.code.push(0x81),
                        SsaBinOp::BitAnd => self.code.push(0x83),
                        SsaBinOp::BitOr => self.code.push(0x84),
                        SsaBinOp::BitXor => self.code.push(0x85),
                        SsaBinOp::Shl => self.code.push(0x86),
                        SsaBinOp::Shr => self.code.push(0x88),
                        SsaBinOp::AShr => self.code.push(0x87),
                        SsaBinOp::Eq => { self.code.push(0x51); self.code.push(0xAD); }
                        SsaBinOp::Ne => { self.code.push(0x52); self.code.push(0xAD); }
                        SsaBinOp::Lt => { self.code.push(0x54); self.code.push(0xAD); }
                        SsaBinOp::Gt => { self.code.push(0x56); self.code.push(0xAD); }
                        SsaBinOp::Le => { self.code.push(0x58); self.code.push(0xAD); }
                        SsaBinOp::Ge => { self.code.push(0x5A); self.code.push(0xAD); }
                        SsaBinOp::SLt => { self.code.push(0x53); self.code.push(0xAD); }
                        SsaBinOp::SGt => { self.code.push(0x55); self.code.push(0xAD); }
                        SsaBinOp::SLe => { self.code.push(0x57); self.code.push(0xAD); }
                        SsaBinOp::SGe => { self.code.push(0x59); self.code.push(0xAD); }
                    }
                    self.set_val(*dst);
                }
                SsaInst::SlotLoad { dst, slot, .. } => {
                    let (sl, _) = self.slot_local[slot.0 as usize];
                    self.code.push(0x20);
                    put_uleb(&mut self.code, sl);
                    self.set_val(*dst);
                }
                SsaInst::SlotStore { slot, val } => {
                    let (sl, sty) = self.slot_local[slot.0 as usize];
                    self.get_as(*val, sty);
                    self.code.push(0x21);
                    put_uleb(&mut self.code, sl);
                }
                SsaInst::MemLoadU8 { dst, ptr, idx } => {
                    self.get_as(*ptr, SsaTy::Ptr);
                    self.get_as(*idx, SsaTy::Ptr);
                    self.code.push(0x6A);
                    self.code.extend_from_slice(&[0x31, 0x00, 0x00]); // i64.load8_u
                    self.set_val(*dst);
                }
                SsaInst::MemLoadU16 { dst, ptr, idx } => {
                    self.get_as(*ptr, SsaTy::Ptr);
                    self.get_as(*idx, SsaTy::Ptr);
                    self.code.push(0x41); put_sleb32(&mut self.code, 1);
                    self.code.push(0x74);
                    self.code.push(0x6A);
                    self.code.extend_from_slice(&[0x33, 0x01, 0x00]); // i64.load16_u
                    self.set_val(*dst);
                }
                SsaInst::MemLoadU32 { dst, ptr, idx } => {
                    self.get_as(*ptr, SsaTy::Ptr);
                    self.get_as(*idx, SsaTy::Ptr);
                    self.code.push(0x41); put_sleb32(&mut self.code, 2);
                    self.code.push(0x74);
                    self.code.push(0x6A);
                    self.code.extend_from_slice(&[0x35, 0x02, 0x00]); // i64.load32_u
                    self.set_val(*dst);
                }
                SsaInst::MemLoadU64 { dst, ptr, idx } => {
                    self.get_as(*ptr, SsaTy::Ptr);
                    self.get_as(*idx, SsaTy::Ptr);
                    self.code.push(0x41); put_sleb32(&mut self.code, 3);
                    self.code.push(0x74);
                    self.code.push(0x6A);
                    self.code.extend_from_slice(&[0x29, 0x03, 0x00]); // i64.load
                    self.set_val(*dst);
                }
                SsaInst::MemLoadF32 { dst, ptr, idx } => {
                    self.get_as(*ptr, SsaTy::Ptr);
                    self.get_as(*idx, SsaTy::Ptr);
                    self.code.push(0x41); put_sleb32(&mut self.code, 2);
                    self.code.push(0x74);
                    self.code.push(0x6A);
                    self.code.extend_from_slice(&[0x2A, 0x02, 0x00]); // f32.load align=2 off=0
                    self.set_val(*dst);
                }
                SsaInst::MemLoadF64 { dst, ptr, idx } => {
                    self.get_as(*ptr, SsaTy::Ptr);
                    self.get_as(*idx, SsaTy::Ptr);
                    self.code.push(0x41); put_sleb32(&mut self.code, 3);
                    self.code.push(0x74);
                    self.code.push(0x6A);
                    self.code.extend_from_slice(&[0x2B, 0x03, 0x00]); // f64.load align=3 off=0
                    self.set_val(*dst);
                }
                SsaInst::MemStoreU8 { ptr, idx, val } => {
                    self.get_as(*ptr, SsaTy::Ptr);
                    self.get_as(*idx, SsaTy::Ptr);
                    self.code.push(0x6A);
                    self.get_as(*val, SsaTy::I64);
                    self.code.extend_from_slice(&[0x3C, 0x00, 0x00]); // i64.store8
                }
                SsaInst::MemStoreU16 { ptr, idx, val } => {
                    self.get_as(*ptr, SsaTy::Ptr);
                    self.get_as(*idx, SsaTy::Ptr);
                    self.code.push(0x41); put_sleb32(&mut self.code, 1);
                    self.code.push(0x74);
                    self.code.push(0x6A);
                    self.get_as(*val, SsaTy::I64);
                    self.code.extend_from_slice(&[0x3D, 0x01, 0x00]); // i64.store16
                }
                SsaInst::MemStoreU32 { ptr, idx, val } => {
                    self.get_as(*ptr, SsaTy::Ptr);
                    self.get_as(*idx, SsaTy::Ptr);
                    self.code.push(0x41); put_sleb32(&mut self.code, 2);
                    self.code.push(0x74);
                    self.code.push(0x6A);
                    self.get_as(*val, SsaTy::I64);
                    self.code.extend_from_slice(&[0x3E, 0x02, 0x00]); // i64.store32
                }
                SsaInst::MemStoreU64 { ptr, idx, val } => {
                    self.get_as(*ptr, SsaTy::Ptr);
                    self.get_as(*idx, SsaTy::Ptr);
                    self.code.push(0x41); put_sleb32(&mut self.code, 3);
                    self.code.push(0x74);
                    self.code.push(0x6A);
                    self.get_as(*val, SsaTy::I64);
                    self.code.extend_from_slice(&[0x37, 0x03, 0x00]); // i64.store
                }
                SsaInst::MemStoreF32 { ptr, idx, val } => {
                    self.get_as(*ptr, SsaTy::Ptr);
                    self.get_as(*idx, SsaTy::Ptr);
                    self.code.push(0x41); put_sleb32(&mut self.code, 2);
                    self.code.push(0x74);
                    self.code.push(0x6A);
                    self.get_as(*val, SsaTy::F32);
                    self.code.extend_from_slice(&[0x38, 0x02, 0x00]); // f32.store align=2 off=0
                }
                SsaInst::MemStoreF64 { ptr, idx, val } => {
                    self.get_as(*ptr, SsaTy::Ptr);
                    self.get_as(*idx, SsaTy::Ptr);
                    self.code.push(0x41); put_sleb32(&mut self.code, 3);
                    self.code.push(0x74);
                    self.code.push(0x6A);
                    self.get_as(*val, SsaTy::F64);
                    self.code.extend_from_slice(&[0x39, 0x03, 0x00]); // f64.store align=3 off=0
                }
                SsaInst::SimdSplatU8 { dst, byte } => {
                    self.get_as(*byte, SsaTy::Ptr);
                    self.code.push(0xFD);
                    put_uleb(&mut self.code, 0x0F);
                    self.set_val(*dst);
                }
                SsaInst::SimdLoad16 { dst, ptr, idx } => {
                    self.get_as(*ptr, SsaTy::Ptr);
                    self.get_as(*idx, SsaTy::Ptr);
                    self.code.push(0x6A);
                    self.code.push(0xFD);
                    put_uleb(&mut self.code, 0x00);
                    self.code.push(0x00);
                    self.code.push(0x00);
                    self.set_val(*dst);
                }
                SsaInst::SimdEq16 { dst, a, b } => {
                    self.get_as(*a, SsaTy::V128);
                    self.get_as(*b, SsaTy::V128);
                    self.code.push(0xFD);
                    put_uleb(&mut self.code, 0x23);
                    self.set_val(*dst);
                }
                SsaInst::SimdCountMask16 { dst, mask } => {
                    self.get_as(*mask, SsaTy::V128);
                    self.code.push(0xFD);
                    put_uleb(&mut self.code, 0x64);
                    self.code.push(0x69);
                    self.code.push(0xAD);
                    self.set_val(*dst);
                }
                SsaInst::SimdAnyNonzero16 { dst, val } => {
                    self.get_as(*val, SsaTy::V128);
                    self.code.push(0xFD);
                    put_uleb(&mut self.code, 0x53); // v128.any_true -> i32 (0 or 1)
                    self.code.push(0xAD);           // i64.extend_i32_u
                    self.set_val(*dst);
                }
                SsaInst::SimdSwizzle16 { dst, val, idx } => {
                    self.get_as(*val, SsaTy::V128);
                    self.get_as(*idx, SsaTy::V128);
                    self.code.push(0xFD);
                    put_uleb(&mut self.code, 0x0E); // i8x16.swizzle
                    self.set_val(*dst);
                }
                SsaInst::SimdAlignr16 { dst, hi, lo, imm } => {
                    self.get_as(*lo, SsaTy::V128);
                    self.get_as(*hi, SsaTy::V128);
                    self.code.push(0xFD);
                    put_uleb(&mut self.code, 0x0D); // i8x16.shuffle
                    let off = (*imm).min(16);
                    for k in 0u8..16 {
                        self.code.push(off + k);
                    }
                    self.set_val(*dst);
                }
                SsaInst::VecSplat { dst, kind, val } => match kind {
                    VecKind::I16x8 => {
                        self.get_as(*val, SsaTy::Ptr); // i32
                        self.code.push(0xFD);
                        put_uleb(&mut self.code, 0x10); // i16x8.splat
                        self.set_val(*dst);
                    }
                    VecKind::F32x4 => {
                        self.get_as(*val, SsaTy::F32);
                        self.code.push(0xFD);
                        put_uleb(&mut self.code, 0x13); // f32x4.splat
                        self.set_val(*dst);
                    }
                    VecKind::F64x2 => {
                        self.get_as(*val, SsaTy::F64);
                        self.code.push(0xFD);
                        put_uleb(&mut self.code, 0x14); // f64x2.splat
                        self.set_val(*dst);
                    }
                    other => {
                        return Err(format!(
                            "wasm32 backend: VecSplat({other:?}) requires x86-64 AVX2/AVX-512 target"
                        ));
                    }
                },
                SsaInst::VecLoad { dst, kind, ptr, idx } => match kind {
                    VecKind::I16x8 => {
                        self.get_as(*ptr, SsaTy::Ptr);
                        self.get_as(*idx, SsaTy::Ptr);
                        self.code.push(0x41); put_sleb32(&mut self.code, 1);
                        self.code.push(0x74); // i32.shl (idx * 2)
                        self.code.push(0x6A); // i32.add
                        self.code.push(0xFD);
                        put_uleb(&mut self.code, 0x00); // v128.load
                        self.code.push(0x01); // align=1 (2 bytes)
                        self.code.push(0x00); // offset=0
                        self.set_val(*dst);
                    }
                    VecKind::F32x4 => {
                        self.get_as(*ptr, SsaTy::Ptr);
                        self.get_as(*idx, SsaTy::Ptr);
                        self.code.push(0x41); put_sleb32(&mut self.code, 2);
                        self.code.push(0x74); // i32.shl (idx * 4)
                        self.code.push(0x6A); // i32.add
                        self.code.push(0xFD);
                        put_uleb(&mut self.code, 0x00); // v128.load
                        self.code.push(0x02); // align=2 (4 bytes)
                        self.code.push(0x00); // offset=0
                        self.set_val(*dst);
                    }
                    VecKind::F64x2 => {
                        self.get_as(*ptr, SsaTy::Ptr);
                        self.get_as(*idx, SsaTy::Ptr);
                        self.code.push(0x41); put_sleb32(&mut self.code, 3);
                        self.code.push(0x74); // i32.shl (idx * 8)
                        self.code.push(0x6A); // i32.add
                        self.code.push(0xFD);
                        put_uleb(&mut self.code, 0x00); // v128.load
                        self.code.push(0x03); // align=3 (8 bytes)
                        self.code.push(0x00); // offset=0
                        self.set_val(*dst);
                    }
                    other => {
                        return Err(format!(
                            "wasm32 backend: VecLoad({other:?}) requires x86-64 AVX2/AVX-512 target"
                        ));
                    }
                },
                SsaInst::VecStore { kind, ptr, idx, val } => match kind {
                    VecKind::I16x8 => {
                        self.get_as(*ptr, SsaTy::Ptr);
                        self.get_as(*idx, SsaTy::Ptr);
                        self.code.push(0x41); put_sleb32(&mut self.code, 1);
                        self.code.push(0x74); // i32.shl (idx * 2)
                        self.code.push(0x6A); // i32.add
                        self.get_as(*val, SsaTy::V128);
                        self.code.push(0xFD);
                        put_uleb(&mut self.code, 0x0B); // v128.store
                        self.code.push(0x01); // align=1 (2 bytes)
                        self.code.push(0x00); // offset=0
                    }
                    VecKind::F32x4 => {
                        self.get_as(*ptr, SsaTy::Ptr);
                        self.get_as(*idx, SsaTy::Ptr);
                        self.code.push(0x41); put_sleb32(&mut self.code, 2);
                        self.code.push(0x74); // i32.shl (idx * 4)
                        self.code.push(0x6A); // i32.add
                        self.get_as(*val, SsaTy::V128);
                        self.code.push(0xFD);
                        put_uleb(&mut self.code, 0x0B); // v128.store
                        self.code.push(0x02); // align=2 (4 bytes)
                        self.code.push(0x00); // offset=0
                    }
                    VecKind::F64x2 => {
                        self.get_as(*ptr, SsaTy::Ptr);
                        self.get_as(*idx, SsaTy::Ptr);
                        self.code.push(0x41); put_sleb32(&mut self.code, 3);
                        self.code.push(0x74); // i32.shl (idx * 8)
                        self.code.push(0x6A); // i32.add
                        self.get_as(*val, SsaTy::V128);
                        self.code.push(0xFD);
                        put_uleb(&mut self.code, 0x0B); // v128.store
                        self.code.push(0x03); // align=3 (8 bytes)
                        self.code.push(0x00); // offset=0
                    }
                    VecKind::U8x16 => {
                        self.get_as(*ptr, SsaTy::Ptr);
                        self.get_as(*idx, SsaTy::Ptr);
                        self.code.push(0x6A); // i32.add
                        self.get_as(*val, SsaTy::V128);
                        self.code.push(0xFD);
                        put_uleb(&mut self.code, 0x0B); // v128.store
                        self.code.push(0x00); // align=0 (unaligned bytes)
                        self.code.push(0x00); // offset=0
                    }
                    other => {
                        return Err(format!(
                            "wasm32 backend: VecStore({other:?}) requires x86-64 AVX2/AVX-512 target"
                        ));
                    }
                },
                SsaInst::VecBinOp { dst, kind, op, lhs, rhs } => match kind {
                    VecKind::F32x4 => {
                        self.get_as(*lhs, SsaTy::V128);
                        self.get_as(*rhs, SsaTy::V128);
                        let simd_op = match op {
                            SsaFBinOp::Add => 0xE4, // f32x4.add ([0xE4, 0x01])
                            SsaFBinOp::Sub => 0xE5, // f32x4.sub ([0xE5, 0x01])
                            SsaFBinOp::Mul => 0xE6, // f32x4.mul ([0xE6, 0x01])
                            SsaFBinOp::Div => 0xE7, // f32x4.div ([0xE7, 0x01])
                            SsaFBinOp::Min => 0xE8, // f32x4.min ([0xE8, 0x01])
                            SsaFBinOp::Max => 0xE9, // f32x4.max ([0xE9, 0x01])
                            other => return Err(format!("wasm32 backend: f32x4 does not support {other:?}")),
                        };
                        self.code.push(0xFD);
                        put_uleb(&mut self.code, simd_op);
                        self.set_val(*dst);
                    }
                    VecKind::F64x2 => {
                        self.get_as(*lhs, SsaTy::V128);
                        self.get_as(*rhs, SsaTy::V128);
                        let simd_op = match op {
                            SsaFBinOp::Add => 0xF0, // f64x2.add
                            SsaFBinOp::Sub => 0xF1, // f64x2.sub
                            SsaFBinOp::Mul => 0xF2, // f64x2.mul
                            SsaFBinOp::Div => 0xF3, // f64x2.div
                            SsaFBinOp::Min => 0xF4, // f64x2.min
                            SsaFBinOp::Max => 0xF5, // f64x2.max
                            other => return Err(format!("wasm32 backend: f64x2 does not support {other:?}")),
                        };
                        self.code.push(0xFD);
                        put_uleb(&mut self.code, simd_op);
                        self.set_val(*dst);
                    }
                    VecKind::U8x16 => {
                        if *op == SsaFBinOp::Avg {
                            // Truncating unsigned byte average `(a + b) >> 1` = (a & b) + ((a ^ b) >> 1)
                            self.get_as(*lhs, SsaTy::V128);
                            self.get_as(*rhs, SsaTy::V128);
                            self.code.push(0xFD);
                            put_uleb(&mut self.code, 0x4E); // v128.and
                            self.get_as(*lhs, SsaTy::V128);
                            self.get_as(*rhs, SsaTy::V128);
                            self.code.push(0xFD);
                            put_uleb(&mut self.code, 0x51); // v128.xor
                            self.code.push(0x41);
                            put_sleb32(&mut self.code, 1);  // i32.const 1
                            self.code.push(0xFD);
                            put_uleb(&mut self.code, 0x6D); // i8x16.shr_u
                            self.code.push(0xFD);
                            put_uleb(&mut self.code, 0x6E); // i8x16.add
                            self.set_val(*dst);
                        } else {
                            self.get_as(*lhs, SsaTy::V128);
                            self.get_as(*rhs, SsaTy::V128);
                            let simd_op = match op {
                                SsaFBinOp::Add => 0x6E,   // i8x16.add
                                SsaFBinOp::Sub => 0x71,   // i8x16.sub
                                SsaFBinOp::BitOr => 0x50, // v128.or
                                SsaFBinOp::BitAnd => 0x4E, // v128.and
                                SsaFBinOp::BitXor => 0x51, // v128.xor
                                other => return Err(format!("wasm32 backend: u8x16 does not support {other:?}")),
                            };
                            self.code.push(0xFD);
                            put_uleb(&mut self.code, simd_op);
                            self.set_val(*dst);
                        }
                    }
                    VecKind::I16x8 => {
                        self.get_as(*lhs, SsaTy::V128);
                        self.get_as(*rhs, SsaTy::V128);
                        let simd_op = match op {
                            SsaFBinOp::Add => 0x8E, // i16x8.add
                            SsaFBinOp::Sub => 0x91, // i16x8.sub
                            SsaFBinOp::Mul => 0x95, // i16x8.mul
                            other => return Err(format!("wasm32 backend: i16x8 does not support {other:?}")),
                        };
                        self.code.push(0xFD);
                        put_uleb(&mut self.code, simd_op);
                        self.set_val(*dst);
                    }
                    other => {
                        return Err(format!(
                            "wasm32 backend: VecBinOp({other:?}) requires x86-64 AVX2/AVX-512 target"
                        ));
                    }
                },
                SsaInst::VecShrS { dst, kind, val, shift } => {
                    if *kind != VecKind::I16x8 {
                        return Err(format!("wasm32 backend: VecShrS({kind:?}) unsupported"));
                    }
                    self.get_as(*val, SsaTy::V128);
                    self.get_as(*shift, SsaTy::Ptr);
                    self.code.push(0xFD);
                    put_uleb(&mut self.code, 0x8C); // i16x8.shr_s
                    self.set_val(*dst);
                }
                SsaInst::VecPackU8Sat { dst, lo, hi } => {
                    self.get_as(*lo, SsaTy::V128);
                    self.get_as(*hi, SsaTy::V128);
                    self.code.push(0xFD);
                    put_uleb(&mut self.code, 0x66); // i8x16.narrow_i16x8_u
                    self.set_val(*dst);
                }
                SsaInst::AtomicLoad { dst, ptr, width, .. } => {
                    self.get_as(*ptr, SsaTy::Ptr);
                    match width {
                        AtomicWidth::W32 => {
                            self.code.extend_from_slice(&[0x28, 0x02, 0x00]); // i32.load
                            self.code.push(0xAD); // i64.extend_i32_u
                        }
                        AtomicWidth::W64 => {
                            self.code.extend_from_slice(&[0x29, 0x03, 0x00]); // i64.load
                        }
                    }
                    self.set_val(*dst);
                }
                SsaInst::AtomicStore { ptr, val, width, .. } => {
                    self.get_as(*ptr, SsaTy::Ptr);
                    match width {
                        AtomicWidth::W32 => {
                            self.get_as(*val, SsaTy::Ptr);
                            self.code.extend_from_slice(&[0x36, 0x02, 0x00]); // i32.store
                        }
                        AtomicWidth::W64 => {
                            self.get_as(*val, SsaTy::I64);
                            self.code.extend_from_slice(&[0x37, 0x03, 0x00]); // i64.store
                        }
                    }
                }
                SsaInst::AtomicFetchAdd { dst, ptr, val, width, .. }
                | SsaInst::AtomicFetchSub { dst, ptr, val, width, .. } => {
                    let is_add = matches!(inst, SsaInst::AtomicFetchAdd { .. });
                    // Load old into `dst`
                    self.get_as(*ptr, SsaTy::Ptr);
                    match width {
                        AtomicWidth::W32 => {
                            self.code.extend_from_slice(&[0x28, 0x02, 0x00]);
                            self.code.push(0xAD);
                            self.set_val(*dst);
                            // Store old +/- val
                            self.get_as(*ptr, SsaTy::Ptr);
                            self.get_as(*dst, SsaTy::Ptr);
                            self.get_as(*val, SsaTy::Ptr);
                            self.code.push(if is_add { 0x6A } else { 0x6B }); // i32.add / i32.sub
                            self.code.extend_from_slice(&[0x36, 0x02, 0x00]);
                        }
                        AtomicWidth::W64 => {
                            self.code.extend_from_slice(&[0x29, 0x03, 0x00]);
                            self.set_val(*dst);
                            self.get_as(*ptr, SsaTy::Ptr);
                            self.get_as(*dst, SsaTy::I64);
                            self.get_as(*val, SsaTy::I64);
                            self.code.push(if is_add { 0x7C } else { 0x7D }); // i64.add / i64.sub
                            self.code.extend_from_slice(&[0x37, 0x03, 0x00]);
                        }
                    }
                }
                SsaInst::AtomicSwap { dst, ptr, val, width, .. } => {
                    self.get_as(*ptr, SsaTy::Ptr);
                    match width {
                        AtomicWidth::W32 => {
                            self.code.extend_from_slice(&[0x28, 0x02, 0x00]);
                            self.code.push(0xAD);
                            self.set_val(*dst);
                            self.get_as(*ptr, SsaTy::Ptr);
                            self.get_as(*val, SsaTy::Ptr);
                            self.code.extend_from_slice(&[0x36, 0x02, 0x00]);
                        }
                        AtomicWidth::W64 => {
                            self.code.extend_from_slice(&[0x29, 0x03, 0x00]);
                            self.set_val(*dst);
                            self.get_as(*ptr, SsaTy::Ptr);
                            self.get_as(*val, SsaTy::I64);
                            self.code.extend_from_slice(&[0x37, 0x03, 0x00]);
                        }
                    }
                }
                SsaInst::AtomicCas { dst, ptr, expected, desired, width, .. } => {
                    self.get_as(*ptr, SsaTy::Ptr);
                    match width {
                        AtomicWidth::W32 => {
                            self.code.extend_from_slice(&[0x28, 0x02, 0x00]); // i32.load
                            self.get_as(*expected, SsaTy::Ptr);
                            self.code.push(0x46); // i32.eq
                            self.code.push(0x04); self.code.push(VAL_I64); // if (result i64)
                            self.get_as(*ptr, SsaTy::Ptr);
                            self.get_as(*desired, SsaTy::Ptr);
                            self.code.extend_from_slice(&[0x36, 0x02, 0x00]); // i32.store
                            self.code.push(0x42); put_sleb64(&mut self.code, 1);
                            self.code.push(0x05); // else
                            self.code.push(0x42); put_sleb64(&mut self.code, 0);
                            self.code.push(0x0B); // end
                        }
                        AtomicWidth::W64 => {
                            self.code.extend_from_slice(&[0x29, 0x03, 0x00]); // i64.load
                            self.get_as(*expected, SsaTy::I64);
                            self.code.push(0x51); // i64.eq
                            self.code.push(0x04); self.code.push(VAL_I64); // if (result i64)
                            self.get_as(*ptr, SsaTy::Ptr);
                            self.get_as(*desired, SsaTy::I64);
                            self.code.extend_from_slice(&[0x37, 0x03, 0x00]); // i64.store
                            self.code.push(0x42); put_sleb64(&mut self.code, 1);
                            self.code.push(0x05); // else
                            self.code.push(0x42); put_sleb64(&mut self.code, 0);
                            self.code.push(0x0B); // end
                        }
                    }
                    self.set_val(*dst);
                }
                SsaInst::VecFma { dst, kind, acc, a, b } => match kind {
                    VecKind::F32x4 => {
                        self.get_as(*acc, SsaTy::V128);
                        self.get_as(*a, SsaTy::V128);
                        self.get_as(*b, SsaTy::V128);
                        self.code.push(0xFD);
                        put_uleb(&mut self.code, 0xE6); // f32x4.mul
                        self.code.push(0xFD);
                        put_uleb(&mut self.code, 0xE4); // f32x4.add
                        self.set_val(*dst);
                    }
                    VecKind::F64x2 => {
                        self.get_as(*acc, SsaTy::V128);
                        self.get_as(*a, SsaTy::V128);
                        self.get_as(*b, SsaTy::V128);
                        self.code.push(0xFD);
                        put_uleb(&mut self.code, 0xF2); // f64x2.mul
                        self.code.push(0xFD);
                        put_uleb(&mut self.code, 0xF0); // f64x2.add
                        self.set_val(*dst);
                    }
                    other => {
                        return Err(format!(
                            "wasm32 backend: VecFma({other:?}) requires x86-64 AVX2/AVX-512 target"
                        ));
                    }
                },
                SsaInst::VecHsum { dst, kind, val } => match kind {
                    VecKind::F32x4 => {
                        // Pairwise reduction ((l0 + l1) + (l2 + l3)) matching ARM64 faddp.4s
                        self.get_as(*val, SsaTy::V128);
                        self.code.extend_from_slice(&[0xFD, 0x1F, 0x00]); // f32x4.extract_lane 0
                        self.get_as(*val, SsaTy::V128);
                        self.code.extend_from_slice(&[0xFD, 0x1F, 0x01]); // f32x4.extract_lane 1
                        self.code.push(0x92); // f32.add
                        self.get_as(*val, SsaTy::V128);
                        self.code.extend_from_slice(&[0xFD, 0x1F, 0x02]); // f32x4.extract_lane 2
                        self.get_as(*val, SsaTy::V128);
                        self.code.extend_from_slice(&[0xFD, 0x1F, 0x03]); // f32x4.extract_lane 3
                        self.code.push(0x92); // f32.add
                        self.code.push(0x92); // f32.add
                        self.set_val(*dst);
                    }
                    VecKind::F64x2 => {
                        self.get_as(*val, SsaTy::V128);
                        self.code.extend_from_slice(&[0xFD, 0x21, 0x00]); // f64x2.extract_lane 0
                        self.get_as(*val, SsaTy::V128);
                        self.code.extend_from_slice(&[0xFD, 0x21, 0x01]); // f64x2.extract_lane 1
                        self.code.push(0xA0); // f64.add
                        self.set_val(*dst);
                    }
                    other => {
                        return Err(format!(
                            "wasm32 backend: VecHsum({other:?}) requires x86-64 AVX2/AVX-512 target"
                        ));
                    }
                },
                SsaInst::VecCountEq { kind, .. } => {
                    return Err(format!(
                        "wasm32 backend: VecCountEq({kind:?}) requires x86-64 AVX2/AVX-512 target"
                    ));
                }
                SsaInst::VecEqMask { dst, kind, a, b } => match kind {
                    VecKind::U8x16 => {
                        self.get_as(*a, SsaTy::V128);
                        self.get_as(*b, SsaTy::V128);
                        self.code.push(0xFD);
                        put_uleb(&mut self.code, 0x23); // i8x16.eq
                        self.code.push(0xFD);
                        put_uleb(&mut self.code, 0x64); // i8x16.bitmask -> i32 (16 bits)
                        self.code.push(0xAD);           // i64.extend_i32_u
                        self.set_val(*dst);
                    }
                    other => {
                        return Err(format!(
                            "wasm32 backend: VecEqMask({other:?}) requires x86-64 AVX2/AVX-512 target"
                        ));
                    }
                },
                SsaInst::VecMoveMask { dst, kind, val } => match kind {
                    VecKind::U8x16 => {
                        self.get_as(*val, SsaTy::V128);
                        self.code.push(0xFD);
                        put_uleb(&mut self.code, 0x64); // i8x16.bitmask -> i32 (16 bits)
                        self.code.push(0xAD);           // i64.extend_i32_u
                        self.set_val(*dst);
                    }
                    other => {
                        return Err(format!(
                            "wasm32 backend: VecMoveMask({other:?}) requires x86-64 AVX2/AVX-512 target"
                        ));
                    }
                },
                SsaInst::VecAnyNonzero { kind, .. } => {
                    return Err(format!(
                        "wasm32 backend: VecAnyNonzero({kind:?}) requires x86-64 AVX2/AVX-512 target"
                    ));
                }
                SsaInst::Ctz64 { dst, val } => {
                    self.get_as(*val, SsaTy::I64);
                    self.code.push(0x7A); // i64.ctz
                    self.set_val(*dst);
                }
                SsaInst::Call { dst, callee, args, .. } => {
                    let ptys = self.fn_param_tys.get(callee).cloned().unwrap_or_default();
                    for (i, &a) in args.iter().enumerate() {
                        let want = ptys.get(i).copied().unwrap_or(SsaTy::I64);
                        self.get_as(a, want);
                    }
                    let fidx = self
                        .fn_indices
                        .get(callee)
                        .copied()
                        .ok_or_else(|| format!("wasm codegen: unknown callee `{callee}`"))?;
                    self.code.push(0x10);
                    put_uleb(&mut self.code, fidx);
                    if let Some(d) = dst {
                        self.set_val(*d);
                    }
                }
            }
        }
        Ok(())
    }
}

fn put_section(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    out.push(id);
    put_uleb(out, payload.len() as u32);
    out.extend_from_slice(payload);
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    put_uleb(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

pub(crate) fn put_uleb(out: &mut Vec<u8>, mut val: u32) {
    loop {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

pub(crate) fn put_sleb32(out: &mut Vec<u8>, mut val: i32) {
    loop {
        let byte = (val & 0x7F) as u8;
        val >>= 7;
        let done = (val == 0 && (byte & 0x40) == 0) || (val == -1 && (byte & 0x40) != 0);
        out.push(if done { byte } else { byte | 0x80 });
        if done {
            break;
        }
    }
}

pub(crate) fn put_sleb64(out: &mut Vec<u8>, mut val: i64) {
    loop {
        let byte = (val & 0x7F) as u8;
        val >>= 7;
        let done = (val == 0 && (byte & 0x40) == 0) || (val == -1 && (byte & 0x40) != 0);
        out.push(if done { byte } else { byte | 0x80 });
        if done {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flint_ir::{verify_ssa_program, InlineHint, SlotId};
    use std::process::Command;

    fn make_fn(
        name: &str,
        params: Vec<(&str, SsaTy)>,
        ret: SsaTy,
        slots: Vec<SsaTy>,
        insts: Vec<SsaInst>,
        ret_val: Option<ValId>,
        next_val: u32,
    ) -> SsaFn {
        let blk_params: Vec<(ValId, SsaTy)> = params
            .iter()
            .enumerate()
            .map(|(i, &(_, ty))| (ValId(i as u32), ty))
            .collect();
        SsaFn {
            name: name.to_string(),
            export_name: Some(name.to_string()),
            params: params.into_iter().map(|(n, ty)| (n.to_string(), ty)).collect(),
            ret,
            slots,
            inline_hint: InlineHint::Default,
            c_abi: None,
            blocks: vec![SsaBlock {
                id: BlockId(0),
                params: blk_params,
                insts,
                term: Terminator::Return(ret_val),
                is_loop_header: false,
                inline_exit: None,
            }],
            next_val,
        }
    }

    fn make_prog(funcs: Vec<SsaFn>) -> SsaProgram {
        SsaProgram {
            imports: Vec::new(),
            links: Vec::new(),
            funcs,
            rodata_strs: Vec::new(),
            test_names: Vec::new(),
            http_server: None,
            pass_log: Vec::new(),
            fn_reports: BTreeMap::new(),
        }
    }

    #[test]
    fn wasm_fp_and_simd128_live_node() {
        let mut funcs = Vec::new();

        // 1. Constants
        funcs.push(make_fn(
            "const_f32",
            vec![],
            SsaTy::F32,
            vec![],
            vec![SsaInst::ConstF32 { dst: ValId(0), bits: (-3.25_f32).to_bits() }],
            Some(ValId(0)),
            1,
        ));
        funcs.push(make_fn(
            "const_f64",
            vec![],
            SsaTy::F64,
            vec![],
            vec![SsaInst::ConstF64 { dst: ValId(0), bits: std::f64::consts::PI.to_bits() }],
            Some(ValId(0)),
            1,
        ));

        // 2. Binary FP ops (f32 and f64)
        for (op_name, op) in [
            ("add", SsaFBinOp::Add),
            ("sub", SsaFBinOp::Sub),
            ("mul", SsaFBinOp::Mul),
            ("div", SsaFBinOp::Div),
            ("min", SsaFBinOp::Min),
            ("max", SsaFBinOp::Max),
        ] {
            funcs.push(make_fn(
                &format!("f32_{op_name}"),
                vec![("a", SsaTy::F32), ("b", SsaTy::F32)],
                SsaTy::F32,
                vec![],
                vec![SsaInst::FBinOp {
                    dst: ValId(2),
                    op,
                    ty: SsaTy::F32,
                    lhs: ValId(0),
                    rhs: ValId(1),
                }],
                Some(ValId(2)),
                3,
            ));
            funcs.push(make_fn(
                &format!("f64_{op_name}"),
                vec![("a", SsaTy::F64), ("b", SsaTy::F64)],
                SsaTy::F64,
                vec![],
                vec![SsaInst::FBinOp {
                    dst: ValId(2),
                    op,
                    ty: SsaTy::F64,
                    lhs: ValId(0),
                    rhs: ValId(1),
                }],
                Some(ValId(2)),
                3,
            ));
        }

        // 3. Comparisons packed into 6-bit mask: eq|(ne<<1)|(lt<<2)|(le<<3)|(gt<<4)|(ge<<5)
        for (prefix, fty) in [("f32", SsaTy::F32), ("f64", SsaTy::F64)] {
            let mut insts = Vec::new();
            let ops = [
                SsaFCmpOp::Eq,
                SsaFCmpOp::Ne,
                SsaFCmpOp::Lt,
                SsaFCmpOp::Le,
                SsaFCmpOp::Gt,
                SsaFCmpOp::Ge,
            ];
            let mut nv = 2u32;
            let mut acc_val = None;
            for (bit, op) in ops.into_iter().enumerate() {
                let c = ValId(nv);
                nv += 1;
                insts.push(SsaInst::FCmp {
                    dst: c,
                    op,
                    ty: fty,
                    lhs: ValId(0),
                    rhs: ValId(1),
                });
                let term = if bit == 0 {
                    c
                } else {
                    let sh = ValId(nv);
                    let shifted = ValId(nv + 1);
                    nv += 2;
                    insts.push(SsaInst::ConstI64 { dst: sh, val: bit as u64 });
                    insts.push(SsaInst::BinOp {
                        dst: shifted,
                        op: SsaBinOp::Shl,
                        lhs: c,
                        rhs: sh,
                    });
                    shifted
                };
                acc_val = Some(match acc_val {
                    None => term,
                    Some(prev) => {
                        let ored = ValId(nv);
                        nv += 1;
                        insts.push(SsaInst::BinOp {
                            dst: ored,
                            op: SsaBinOp::BitOr,
                            lhs: prev,
                            rhs: term,
                        });
                        ored
                    }
                });
            }
            funcs.push(make_fn(
                &format!("{prefix}_cmp_mask"),
                vec![("a", fty), ("b", fty)],
                SsaTy::I64,
                vec![],
                insts,
                acc_val,
                nv,
            ));
        }

        // 4. Unary ops (abs, neg, sqrt)
        for (op_name, op) in [
            ("abs", SsaFUnaryOp::Abs),
            ("neg", SsaFUnaryOp::Neg),
            ("sqrt", SsaFUnaryOp::Sqrt),
        ] {
            funcs.push(make_fn(
                &format!("f32_{op_name}"),
                vec![("x", SsaTy::F32)],
                SsaTy::F32,
                vec![],
                vec![SsaInst::FUnary { dst: ValId(1), op, ty: SsaTy::F32, val: ValId(0) }],
                Some(ValId(1)),
                2,
            ));
            funcs.push(make_fn(
                &format!("f64_{op_name}"),
                vec![("x", SsaTy::F64)],
                SsaTy::F64,
                vec![],
                vec![SsaInst::FUnary { dst: ValId(1), op, ty: SsaTy::F64, val: ValId(0) }],
                Some(ValId(1)),
                2,
            ));
        }

        // 5. FMadd (a * b + c)
        funcs.push(make_fn(
            "f32_fma",
            vec![("a", SsaTy::F32), ("b", SsaTy::F32), ("c", SsaTy::F32)],
            SsaTy::F32,
            vec![],
            vec![SsaInst::FMadd {
                dst: ValId(3),
                ty: SsaTy::F32,
                a: ValId(0),
                b: ValId(1),
                c: ValId(2),
            }],
            Some(ValId(3)),
            4,
        ));
        funcs.push(make_fn(
            "f64_fma",
            vec![("a", SsaTy::F64), ("b", SsaTy::F64), ("c", SsaTy::F64)],
            SsaTy::F64,
            vec![],
            vec![SsaInst::FMadd {
                dst: ValId(3),
                ty: SsaTy::F64,
                a: ValId(0),
                b: ValId(1),
                c: ValId(2),
            }],
            Some(ValId(3)),
            4,
        ));

        // 6. FSelect
        funcs.push(make_fn(
            "f32_select",
            vec![("cond", SsaTy::I64), ("t", SsaTy::F32), ("f", SsaTy::F32)],
            SsaTy::F32,
            vec![],
            vec![SsaInst::FSelect {
                dst: ValId(3),
                ty: SsaTy::F32,
                cond: ValId(0),
                if_true: ValId(1),
                if_false: ValId(2),
            }],
            Some(ValId(3)),
            4,
        ));
        funcs.push(make_fn(
            "f64_select",
            vec![("cond", SsaTy::I64), ("t", SsaTy::F64), ("f", SsaTy::F64)],
            SsaTy::F64,
            vec![],
            vec![SsaInst::FSelect {
                dst: ValId(3),
                ty: SsaTy::F64,
                cond: ValId(0),
                if_true: ValId(1),
                if_false: ValId(2),
            }],
            Some(ValId(3)),
            4,
        ));

        // 7. All 14 FCast kinds
        let casts = [
            ("cast_u64_to_f32", SsaTy::I64, SsaFCastKind::U64ToF32),
            ("cast_u64_to_f64", SsaTy::I64, SsaFCastKind::U64ToF64),
            ("cast_i64_to_f32", SsaTy::I64, SsaFCastKind::I64ToF32),
            ("cast_i64_to_f64", SsaTy::I64, SsaFCastKind::I64ToF64),
            ("cast_f32_to_u64", SsaTy::F32, SsaFCastKind::F32ToU64),
            ("cast_f64_to_u64", SsaTy::F64, SsaFCastKind::F64ToU64),
            ("cast_f32_to_i64", SsaTy::F32, SsaFCastKind::F32ToI64),
            ("cast_f64_to_i64", SsaTy::F64, SsaFCastKind::F64ToI64),
            ("cast_f32_to_f64", SsaTy::F32, SsaFCastKind::F32ToF64),
            ("cast_f64_to_f32", SsaTy::F64, SsaFCastKind::F64ToF32),
            ("cast_f32_to_bits", SsaTy::F32, SsaFCastKind::F32ToBits),
            ("cast_bits_to_f32", SsaTy::I64, SsaFCastKind::BitsToF32),
            ("cast_f64_to_bits", SsaTy::F64, SsaFCastKind::F64ToBits),
            ("cast_bits_to_f64", SsaTy::I64, SsaFCastKind::BitsToF64),
        ];
        for (name, src_ty, kind) in casts {
            funcs.push(make_fn(
                name,
                vec![("x", src_ty)],
                kind.dst_ty(),
                vec![],
                vec![SsaInst::FCast { dst: ValId(1), kind, val: ValId(0) }],
                Some(ValId(1)),
                2,
            ));
        }

        // 8. MemStoreF32 / MemLoadF32 & MemStoreF64 / MemLoadF64
        funcs.push(make_fn(
            "mem_f32_rw",
            vec![("ptr", SsaTy::Ptr), ("idx", SsaTy::I64), ("v", SsaTy::F32)],
            SsaTy::F32,
            vec![],
            vec![
                SsaInst::MemStoreF32 { ptr: ValId(0), idx: ValId(1), val: ValId(2) },
                SsaInst::MemLoadF32 { dst: ValId(3), ptr: ValId(0), idx: ValId(1) },
            ],
            Some(ValId(3)),
            4,
        ));
        funcs.push(make_fn(
            "mem_f64_rw",
            vec![("ptr", SsaTy::Ptr), ("idx", SsaTy::I64), ("v", SsaTy::F64)],
            SsaTy::F64,
            vec![],
            vec![
                SsaInst::MemStoreF64 { ptr: ValId(0), idx: ValId(1), val: ValId(2) },
                SsaInst::MemLoadF64 { dst: ValId(3), ptr: ValId(0), idx: ValId(1) },
            ],
            Some(ValId(3)),
            4,
        ));

        // 9. Zero-initialized F32/F64 slots
        funcs.push(make_fn(
            "zero_fp_slots",
            vec![],
            SsaTy::F64,
            vec![SsaTy::F32, SsaTy::F64],
            vec![
                SsaInst::SlotLoad { dst: ValId(0), slot: SlotId(0), ty: SsaTy::F32 },
                SsaInst::SlotLoad { dst: ValId(1), slot: SlotId(1), ty: SsaTy::F64 },
                SsaInst::FCast { dst: ValId(2), kind: SsaFCastKind::F32ToF64, val: ValId(0) },
                SsaInst::FBinOp {
                    dst: ValId(3),
                    op: SsaFBinOp::Add,
                    ty: SsaTy::F64,
                    lhs: ValId(2),
                    rhs: ValId(1),
                },
            ],
            Some(ValId(3)),
            4,
        ));

        // 10. SIMD128 f32x4: splat, load, add, sub, mul, fma, store, hsum
        funcs.push(make_fn(
            "simd_splat_hsum",
            vec![("x", SsaTy::F32)],
            SsaTy::F32,
            vec![],
            vec![
                SsaInst::VecSplat { dst: ValId(1), kind: VecKind::F32x4, val: ValId(0) },
                SsaInst::VecHsum { dst: ValId(2), kind: VecKind::F32x4, val: ValId(1) },
            ],
            Some(ValId(2)),
            3,
        ));
        funcs.push(make_fn(
            "simd_f32x4_pipeline",
            vec![
                ("src_a", SsaTy::Ptr),
                ("src_b", SsaTy::Ptr),
                ("dst", SsaTy::Ptr),
                ("idx", SsaTy::I64),
            ],
            SsaTy::F32,
            vec![],
            vec![
                SsaInst::VecLoad {
                    dst: ValId(4),
                    kind: VecKind::F32x4,
                    ptr: ValId(0),
                    idx: ValId(3),
                },
                SsaInst::VecLoad {
                    dst: ValId(5),
                    kind: VecKind::F32x4,
                    ptr: ValId(1),
                    idx: ValId(3),
                },
                SsaInst::VecBinOp {
                    dst: ValId(6),
                    kind: VecKind::F32x4,
                    op: SsaFBinOp::Add,
                    lhs: ValId(4),
                    rhs: ValId(5),
                },
                SsaInst::VecBinOp {
                    dst: ValId(7),
                    kind: VecKind::F32x4,
                    op: SsaFBinOp::Sub,
                    lhs: ValId(4),
                    rhs: ValId(5),
                },
                SsaInst::VecBinOp {
                    dst: ValId(8),
                    kind: VecKind::F32x4,
                    op: SsaFBinOp::Mul,
                    lhs: ValId(6),
                    rhs: ValId(7),
                },
                SsaInst::ConstF32 { dst: ValId(9), bits: 2.0_f32.to_bits() },
                SsaInst::VecSplat { dst: ValId(10), kind: VecKind::F32x4, val: ValId(9) },
                SsaInst::VecFma {
                    dst: ValId(11),
                    kind: VecKind::F32x4,
                    acc: ValId(8),
                    a: ValId(4),
                    b: ValId(10),
                },
                SsaInst::VecStore {
                    kind: VecKind::F32x4,
                    ptr: ValId(2),
                    idx: ValId(3),
                    val: ValId(11),
                },
                SsaInst::VecHsum { dst: ValId(12), kind: VecKind::F32x4, val: ValId(11) },
            ],
            Some(ValId(12)),
            13,
        ));
        funcs.push(make_fn(
            "simd_hsum_order",
            vec![("src", SsaTy::Ptr)],
            SsaTy::F32,
            vec![],
            vec![
                SsaInst::ConstI64 { dst: ValId(1), val: 0 },
                SsaInst::VecLoad {
                    dst: ValId(2),
                    kind: VecKind::F32x4,
                    ptr: ValId(0),
                    idx: ValId(1),
                },
                SsaInst::VecHsum { dst: ValId(3), kind: VecKind::F32x4, val: ValId(2) },
            ],
            Some(ValId(3)),
            4,
        ));

        let prog = make_prog(funcs);
        verify_ssa_program(&prog).expect("SSA verification failed");
        let artifact = compile_wasm(&prog).expect("WASM compilation failed");

        // Check TypeScript glue types for f32/f64
        let dts = crate::generate_dts(&prog);
        assert!(dts.contains("f32_add(a: number, b: number): number;"));
        assert!(dts.contains("f64_fma(a: number, b: number, c: number): number;"));
        assert!(dts.contains("cast_f64_to_bits(x: number): bigint;"));

        let tmp_path = std::env::temp_dir().join(format!(
            "flint_wasm_fp_simd_test_{}.wasm",
            std::process::id()
        ));
        std::fs::write(&tmp_path, &artifact.wasm).expect("write temp wasm");

        let js = r#"
const fs = require('fs');
const assert = require('assert');
const wasmPath = process.argv[1];
const bytes = fs.readFileSync(wasmPath);

function f32Bits(x) {
  const buf = new ArrayBuffer(4);
  new Float32Array(buf)[0] = x;
  return new Uint32Array(buf)[0];
}
function f64Bits(x) {
  const buf = new ArrayBuffer(8);
  new Float64Array(buf)[0] = x;
  return new BigUint64Array(buf)[0];
}

(async () => {
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const e = instance.exports;

  // Constants
  assert.strictEqual(f32Bits(e.const_f32()), f32Bits(-3.25));
  assert.strictEqual(f64Bits(e.const_f64()), f64Bits(Math.PI));

  // f32 binary ops
  assert.strictEqual(f32Bits(e.f32_add(1.5, 2.25)), f32Bits(3.75));
  assert.strictEqual(f32Bits(e.f32_sub(1.5, 2.25)), f32Bits(-0.75));
  assert.strictEqual(f32Bits(e.f32_mul(-3.0, 2.5)), f32Bits(-7.5));
  assert.strictEqual(f32Bits(e.f32_div(7.0, 2.0)), f32Bits(3.5));
  assert.strictEqual(f32Bits(e.f32_min(-2.5, 4.0)), f32Bits(-2.5));
  assert.strictEqual(f32Bits(e.f32_max(-2.5, 4.0)), f32Bits(4.0));

  // f64 binary ops
  assert.strictEqual(f64Bits(e.f64_add(1.5, 2.25)), f64Bits(3.75));
  assert.strictEqual(f64Bits(e.f64_sub(1.5, 2.25)), f64Bits(-0.75));
  assert.strictEqual(f64Bits(e.f64_mul(-3.0, 2.5)), f64Bits(-7.5));
  assert.strictEqual(f64Bits(e.f64_div(7.0, 2.0)), f64Bits(3.5));
  assert.strictEqual(f64Bits(e.f64_min(-2.5, 4.0)), f64Bits(-2.5));
  assert.strictEqual(f64Bits(e.f64_max(-2.5, 4.0)), f64Bits(4.0));

  // Comparisons: eq(1) | ne(2) | lt(4) | le(8) | gt(16) | ge(32)
  assert.strictEqual(e.f32_cmp_mask(2.0, 2.0), 1n | 8n | 32n);
  assert.strictEqual(e.f32_cmp_mask(1.0, 2.0), 2n | 4n | 8n);
  assert.strictEqual(e.f32_cmp_mask(3.0, 2.0), 2n | 16n | 32n);
  assert.strictEqual(e.f32_cmp_mask(NaN, 2.0), 2n);

  assert.strictEqual(e.f64_cmp_mask(2.0, 2.0), 1n | 8n | 32n);
  assert.strictEqual(e.f64_cmp_mask(1.0, 2.0), 2n | 4n | 8n);
  assert.strictEqual(e.f64_cmp_mask(3.0, 2.0), 2n | 16n | 32n);
  assert.strictEqual(e.f64_cmp_mask(NaN, NaN), 2n);

  // Unary ops
  assert.strictEqual(f32Bits(e.f32_abs(-9.5)), f32Bits(9.5));
  assert.strictEqual(f32Bits(e.f32_neg(9.5)), f32Bits(-9.5));
  assert.strictEqual(f32Bits(e.f32_sqrt(16.0)), f32Bits(4.0));
  assert.strictEqual(f64Bits(e.f64_abs(-9.5)), f64Bits(9.5));
  assert.strictEqual(f64Bits(e.f64_neg(9.5)), f64Bits(-9.5));
  assert.strictEqual(f64Bits(e.f64_sqrt(2.0)), f64Bits(Math.SQRT2));

  // FMadd
  assert.strictEqual(f32Bits(e.f32_fma(3.0, 4.0, 5.0)), f32Bits(17.0));
  assert.strictEqual(f64Bits(e.f64_fma(3.5, 2.0, -1.25)), f64Bits(5.75));

  // FSelect (including high-32-bit non-zero condition!)
  assert.strictEqual(f32Bits(e.f32_select(1n, 10.5, 20.5)), f32Bits(10.5));
  assert.strictEqual(f32Bits(e.f32_select(0x1_0000_0000n, 10.5, 20.5)), f32Bits(10.5));
  assert.strictEqual(f32Bits(e.f32_select(0n, 10.5, 20.5)), f32Bits(20.5));
  assert.strictEqual(f64Bits(e.f64_select(1n, -1.25, 2.5)), f64Bits(-1.25));
  assert.strictEqual(f64Bits(e.f64_select(0x1_0000_0000n, -1.25, 2.5)), f64Bits(-1.25));
  assert.strictEqual(f64Bits(e.f64_select(0n, -1.25, 2.5)), f64Bits(2.5));

  // All 14 FCast conversions
  assert.strictEqual(f32Bits(e.cast_u64_to_f32(1n << 63n)), f32Bits(9223372036854775808.0));
  assert.strictEqual(f64Bits(e.cast_u64_to_f64(1n << 63n)), f64Bits(9223372036854775808.0));
  assert.strictEqual(f32Bits(e.cast_i64_to_f32(-42n)), f32Bits(-42.0));
  assert.strictEqual(f64Bits(e.cast_i64_to_f64(-42n)), f64Bits(-42.0));
  assert.strictEqual(e.cast_f32_to_u64(123.75), 123n);
  assert.strictEqual(e.cast_f64_to_u64(9876543210.9), 9876543210n);
  assert.strictEqual(e.cast_f32_to_i64(-123.75), -123n);
  assert.strictEqual(e.cast_f64_to_i64(-9876543210.9), -9876543210n);
  assert.strictEqual(f64Bits(e.cast_f32_to_f64(1.5)), f64Bits(1.5));
  assert.strictEqual(f32Bits(e.cast_f64_to_f32(Math.PI)), f32Bits(Math.fround(Math.PI)));
  assert.strictEqual(e.cast_f32_to_bits(-0.0), 0x8000_0000n);
  assert.strictEqual(f32Bits(e.cast_bits_to_f32(0x3fc0_0000n)), 0x3fc0_0000);
  assert.strictEqual(e.cast_f64_to_bits(Math.PI), f64Bits(Math.PI));
  assert.strictEqual(f64Bits(e.cast_bits_to_f64(0x400921fb54442d18n)), 0x400921fb54442d18n);

  // Zero-initialized FP slots
  assert.strictEqual(f64Bits(e.zero_fp_slots()), 0n);

  // MemStoreF32 / MemLoadF32 & MemStoreF64 / MemLoadF64
  const ptr = e.__flint_alloc(256);
  assert.strictEqual(f32Bits(e.mem_f32_rw(ptr, 3n, -7.125)), f32Bits(-7.125));
  assert.strictEqual(new DataView(e.memory.buffer).getFloat32(ptr + 3 * 4, true), -7.125);
  assert.strictEqual(f64Bits(e.mem_f64_rw(ptr, 5n, Math.E)), f64Bits(Math.E));
  assert.strictEqual(new DataView(e.memory.buffer).getFloat64(ptr + 5 * 8, true), Math.E);

  // SIMD128 f32x4 splat + hsum
  assert.strictEqual(f32Bits(e.simd_splat_hsum(1.25)), f32Bits(5.0));

  // SIMD128 f32x4 load, add, sub, mul, fma, store, hsum at non-zero element idx=1
  const pa = e.__flint_alloc(64);
  const pb = e.__flint_alloc(64);
  const pd = e.__flint_alloc(64);
  const fa = new Float32Array(e.memory.buffer, pa, 8);
  const fb = new Float32Array(e.memory.buffer, pb, 8);
  fa.set([99, 2.0, 3.0, 4.0, 5.0]);
  fb.set([88, 1.0, 2.0, 1.5, 3.0]);
  const hsum = e.simd_f32x4_pipeline(pa, pb, pd, 1n);
  // Expected per lane: (a+b)*(a-b) + a*2.0
  // lane0: (3)*(1) + 4 = 7.0
  // lane1: (5)*(1) + 6 = 11.0
  // lane2: (5.5)*(2.5) + 8 = 13.75 + 8 = 21.75
  // lane3: (8)*(2) + 10 = 26.0
  const fd = new Float32Array(e.memory.buffer, pd, 8);
  assert.strictEqual(f32Bits(fd[1]), f32Bits(7.0));
  assert.strictEqual(f32Bits(fd[2]), f32Bits(11.0));
  assert.strictEqual(f32Bits(fd[3]), f32Bits(21.75));
  assert.strictEqual(f32Bits(fd[4]), f32Bits(26.0));
  assert.strictEqual(f32Bits(hsum), f32Bits((7.0 + 11.0) + (21.75 + 26.0)));

  // Pairwise hsum order check: ((1e16 + -1e16) + (1.0 + 2.0)) == 3.0,
  // whereas (((1e16 + 1.0) + 2.0) + -1e16) would cancel to 0.0!
  // Also test [1.0, 1e-7, 1e-7, 1e-7] where pairwise vs left-to-right differs in LSB!
  const po = e.__flint_alloc(32);
  const fo = new Float32Array(e.memory.buffer, po, 4);
  fo.set([1.0, 1e-7, 1e-7, 1e-7]);
  const l0 = Math.fround(1.0);
  const l1 = Math.fround(1e-7);
  const l2 = Math.fround(1e-7);
  const l3 = Math.fround(1e-7);
  const expectedPairwise = Math.fround(Math.fround(l0 + l1) + Math.fround(l2 + l3));
  assert.strictEqual(f32Bits(e.simd_hsum_order(po)), f32Bits(expectedPairwise));
  console.log('WASM_FP_SIMD_OK');
})().catch((err) => { console.error(err); process.exit(1); });
"#;

        let out = Command::new("node")
            .arg("-e")
            .arg(js)
            .arg(&tmp_path)
            .output()
            .expect("failed to execute node");
        let _ = std::fs::remove_file(&tmp_path);

        assert!(
            out.status.success(),
            "Node.js WASM execution failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(String::from_utf8_lossy(&out.stdout).contains("WASM_FP_SIMD_OK"));
    }

    #[test]
    fn wasm_rejects_avx_and_handles_print_f64() {
        // V256 / V512 parameter or instruction -> clear error mentioning x86-64 AVX2/AVX-512
        let avx_fn = make_fn(
            "bad_avx",
            vec![("x", SsaTy::F32)],
            SsaTy::V256,
            vec![],
            vec![SsaInst::VecSplat { dst: ValId(1), kind: VecKind::F32x8, val: ValId(0) }],
            Some(ValId(1)),
            2,
        );
        let err = compile_wasm(&make_prog(vec![avx_fn]))
            .err()
            .expect("V256 should fail on wasm32");
        assert!(err.contains("x86-64 AVX2/AVX-512"), "unexpected error: {err}");

        // Exported PrintF64 -> clear error
        let exp_print = make_fn(
            "bad_print",
            vec![("x", SsaTy::F64)],
            SsaTy::Void,
            vec![],
            vec![SsaInst::PrintF64 { val: ValId(0) }],
            None,
            1,
        );
        let err = compile_wasm(&make_prog(vec![exp_print]))
            .err()
            .expect("exported PrintF64 should fail on wasm32");
        assert!(err.contains("not supported in wasm32"), "unexpected error: {err}");

        // Non-exported main with PrintF64 alongside an exported function -> skipped cleanly
        let mut cli_main = make_fn(
            "main",
            vec![("x", SsaTy::F64)],
            SsaTy::Void,
            vec![],
            vec![SsaInst::PrintF64 { val: ValId(0) }],
            None,
            1,
        );
        cli_main.export_name = None;
        let ok_export = make_fn(
            "ok_fn",
            vec![("x", SsaTy::F64)],
            SsaTy::F64,
            vec![],
            vec![SsaInst::FUnary {
                dst: ValId(1),
                op: SsaFUnaryOp::Abs,
                ty: SsaTy::F64,
                val: ValId(0),
            }],
            Some(ValId(1)),
            2,
        );
        let art = compile_wasm(&make_prog(vec![cli_main, ok_export]))
            .expect("non-exported PrintF64 main should be skipped");
        assert_eq!(art.exports, vec!["ok_fn".to_string()]);
    }

    #[test]
    fn wasm_allocator_free_list_coalescing_split_and_no_leak() {
        let dummy = make_fn(
            "noop",
            vec![],
            SsaTy::Void,
            vec![],
            vec![],
            None,
            0,
        );
        let art = compile_wasm(&make_prog(vec![dummy])).expect("compile_wasm");
        let tmp_path = std::env::temp_dir().join(format!(
            "flint_wasm_alloc_test_{}.wasm",
            std::process::id()
        ));
        std::fs::write(&tmp_path, &art.wasm).expect("write temp wasm");

        let js = r#"
const fs = require('fs');
const assert = require('assert');
const bytes = fs.readFileSync(process.argv[1]);

(async () => {
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const e = instance.exports;

  // 1. LIFO bump rollback
  const a1 = e.__flint_alloc(64);
  const a2 = e.__flint_alloc(128);
  assert.strictEqual(a1 % 16, 0);
  assert.strictEqual(a2 % 16, 0);
  e.__flint_free(a2, 128);
  e.__flint_free(a1, 64);
  assert.strictEqual(e.__flint_alloc(64), a1);
  e.__flint_free(a1, 64);

  // 2. FIFO order coalesces & rolls back __heap_ptr to base
  const f1 = e.__flint_alloc(100);
  const f2 = e.__flint_alloc(200);
  e.__flint_free(f1, 100);
  e.__flint_free(f2, 200);
  assert.strictEqual(e.__flint_alloc(100), f1);
  e.__flint_free(f1, 100);

  // 3. Both-neighbor coalescing + block splitting with a pinned tail allocation
  const b1 = e.__flint_alloc(64);
  const b2 = e.__flint_alloc(64);
  const b3 = e.__flint_alloc(64);
  const pin = e.__flint_alloc(64);
  e.__flint_free(b1, 64);
  e.__flint_free(b3, 64);
  // Freeing b2 coalesces b1 + b2 + b3 into a single 192-byte free block!
  e.__flint_free(b2, 64);
  const merged = e.__flint_alloc(192);
  assert.strictEqual(merged, b1, 'expected 3-way coalesced block at b1');
  // Free merged (240 B total incl. header) and split into 32 (48B) + 32 (48B) + 128 (144B)
  e.__flint_free(merged, 192);
  const s1 = e.__flint_alloc(32);
  const s2 = e.__flint_alloc(32);
  const s3 = e.__flint_alloc(128);
  assert.strictEqual(s1, b1);
  assert.strictEqual(s2, b1 + 48);
  assert.strictEqual(s3, b1 + 96);
  // Safe no-op edge cases: free(0), unaligned, alloc(0)
  e.__flint_free(0, 0);
  e.__flint_free(s1 + 4, 0);
  const z0 = e.__flint_alloc(0);
  assert.ok(z0 > 0 && z0 % 16 === 0);
  e.__flint_free(z0, 0);
  // Double-free guard (must not corrupt or hang)
  e.__flint_free(s1, 0);
  e.__flint_free(s1, 0);
  e.__flint_free(s2, 0);
  e.__flint_free(s3, 0);
  e.__flint_free(pin, 0);
  assert.strictEqual(e.__flint_alloc(64), b1, 'expected full rollback after unpinning tail');
  e.__flint_free(b1, 0);

  // 4. 10,000 iterations of varying sizes with zero memory growth
  const initialBytes = e.memory.buffer.byteLength;
  for (let i = 0; i < 10000; i++) {
    const sz1 = ((i % 37) + 1) * 32;
    const sz2 = ((i % 19) + 1) * 64;
    const p1 = e.__flint_alloc(sz1);
    const p2 = e.__flint_alloc(sz2);
    if ((i & 1) === 0) {
      e.__flint_free(p1, sz1);
      e.__flint_free(p2, sz2);
    } else {
      e.__flint_free(p2, sz2);
      e.__flint_free(p1, sz1);
    }
  }
  assert.strictEqual(e.memory.buffer.byteLength, initialBytes);
  assert.strictEqual(e.__flint_alloc(64), b1);
  e.__flint_free(b1, 64);
  console.log('WASM_ALLOC_OK');
})().catch((err) => { console.error(err); process.exit(1); });
"#;
        let out = Command::new("node")
            .arg("-e")
            .arg(js)
            .arg(&tmp_path)
            .output()
            .expect("failed to execute node");
        let _ = std::fs::remove_file(&tmp_path);
        assert!(
            out.status.success(),
            "WASM allocator test failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        assert!(String::from_utf8_lossy(&out.stdout).contains("WASM_ALLOC_OK"));
    }
}
