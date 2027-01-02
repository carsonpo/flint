//! SSA IR post-pass verifier and synthesized runtime helpers (`__flint_buf_grow`).

use super::*;

pub fn verify_ssa_program(prog: &SsaProgram) -> Result<(), String> {
    let mut known: BTreeMap<&str, (usize, SsaTy)> = BTreeMap::new();
    let mut defined_c_abi: BTreeMap<&str, Option<usize>> = BTreeMap::new();
    for imp in &prog.imports {
        known.insert(&imp.name, (imp.params.len(), imp.ret));
    }
    known.insert("dlopen", (2, SsaTy::I64));
    known.insert("dlsym", (2, SsaTy::I64));
    known.insert("dlclose", (1, SsaTy::I64));
    // The WebAssembly runtime has it. Only `__flint_buf_grow` calls it.
    known.insert("__flint_extend", (2, SsaTy::I64));
    for f in &prog.funcs {
        known.insert(&f.name, (f.params.len(), f.ret));
        defined_c_abi.insert(&f.name, f.c_abi.as_ref().map(|c| c.params.len()));
    }

    let verify_fn = |f: &SsaFn| -> Result<(), String> {
        let mut defined: Vec<Option<SsaTy>> = vec![None; f.next_val as usize];
        for blk in &f.blocks {
            for &(v, ty) in &blk.params {
                let idx = v.0 as usize;
                if idx >= defined.len() {
                    defined.resize(idx + 1, None);
                }
                if defined[idx].replace(ty).is_some() {
                    return Err(format!("SSA verify `{}`: duplicate def {v:?}", f.name));
                }
            }
            for inst in &blk.insts {
                if let Some((v, ty)) = inst.dst() {
                    let idx = v.0 as usize;
                    if idx >= defined.len() {
                        defined.resize(idx + 1, None);
                    }
                    if defined[idx].replace(ty).is_some() {
                        return Err(format!("SSA verify `{}`: duplicate def {v:?}", f.name));
                    }
                }
            }
        }

        let mut reach_cache: Option<Vec<bool>> = None;
        for blk in &f.blocks {
            for inst in &blk.insts {
                for u in inst.uses() {
                    if defined.get(u.0 as usize).copied().flatten().is_none() {
                        return Err(format!("SSA verify `{}`: use of undefined {u:?}", f.name));
                    }
                }
                match inst {
                    SsaInst::SlotLoad { slot, ty, .. } => {
                        let st = f
                            .slots
                            .get(slot.0 as usize)
                            .ok_or_else(|| format!("SSA verify `{}`: invalid slot {slot:?}", f.name))?;
                        if st != ty {
                            return Err(format!("SSA verify `{}`: slot type mismatch", f.name));
                        }
                    }
                    SsaInst::SlotStore { slot, .. } => {
                        if (slot.0 as usize) >= f.slots.len() {
                            return Err(format!("SSA verify `{}`: invalid slot {slot:?}", f.name));
                        }
                    }
                    SsaInst::Call { callee, args, .. } => {
                        let Some((arity, _)) = known.get(callee.as_str()) else {
                            return Err(format!("SSA verify `{}`: unknown callee `{callee}`", f.name));
                        };
                        if defined_c_abi.get(callee.as_str()).is_some_and(|c| c.is_some()) {
                            return Err(format!(
                                "SSA verify `{}`: internal Call targets C-ABI function `{callee}` (must use CallC)",
                                f.name
                            ));
                        }
                        if *arity != args.len() {
                            return Err(format!(
                                "SSA verify `{}`: call `{callee}` arity mismatch ({} vs {})",
                                f.name,
                                args.len(),
                                arity
                            ));
                        }
                    }
                    SsaInst::CallC { callee, args, arg_abis, .. } => {
                        if !known.contains_key(callee.as_str()) {
                            return Err(format!("SSA verify `{}`: unknown CallC callee `{callee}`", f.name));
                        }
                        if let Some(cabi_arity) = defined_c_abi.get(callee.as_str()) {
                            let Some(expected_cabi) = cabi_arity else {
                                return Err(format!(
                                    "SSA verify `{}`: CallC targets non-C-ABI function `{callee}`",
                                    f.name
                                ));
                            };
                            if *expected_cabi != arg_abis.len() {
                                return Err(format!(
                                    "SSA verify `{}`: CallC `{callee}` C-ABI param count mismatch ({} vs {})",
                                    f.name,
                                    arg_abis.len(),
                                    expected_cabi
                                ));
                            }
                        }
                        if args.len() != arg_abis.len() {
                            return Err(format!(
                                "SSA verify `{}`: CallC `{callee}` arg/abi count mismatch",
                                f.name
                            ));
                        }
                    }
                    SsaInst::CallIndirectC { args, arg_abis, .. } => {
                        if args.len() != arg_abis.len() {
                            return Err(format!(
                                "SSA verify `{}`: CallIndirectC arg/abi count mismatch",
                                f.name
                            ));
                        }
                    }
                    SsaInst::FnAddr { callee, .. } => {
                        if !known.contains_key(callee.as_str()) {
                            return Err(format!("SSA verify `{}`: unknown FnAddr target `{callee}`", f.name));
                        }
                        if defined_c_abi.get(callee.as_str()).is_some_and(|c| c.is_none()) {
                            return Err(format!(
                                "SSA verify `{}`: FnAddr targets `{callee}` without C-ABI entry",
                                f.name
                            ));
                        }
                    }
                    SsaInst::SpawnThread { callee, .. } => {
                        let Some((arity, _)) = known.get(callee.as_str()) else {
                            return Err(format!("SSA verify `{}`: unknown SpawnThread worker `{callee}`", f.name));
                        };
                        if *arity != 1 {
                            return Err(format!(
                                "SSA verify `{}`: SpawnThread worker `{callee}` must take 1 param, got {arity}",
                                f.name
                            ));
                        }
                    }
                    _ => {}
                }
            }
            for u in blk.term.uses() {
                if defined.get(u.0 as usize).copied().flatten().is_none() {
                    return Err(format!("SSA verify `{}`: terminator uses undefined {u:?}", f.name));
                }
            }
            match &blk.term {
                Terminator::Jump { target, args } => {
                    let tb = f
                        .blocks
                        .get(target.0 as usize)
                        .ok_or_else(|| format!("SSA verify `{}`: bad jump target {target:?}", f.name))?;
                    if tb.params.len() != args.len() {
                        return Err(format!("SSA verify `{}`: jump arg count mismatch", f.name));
                    }
                }
                Terminator::Branch { then_bb, then_args, else_bb, else_args, .. } => {
                    let tb = f
                        .blocks
                        .get(then_bb.0 as usize)
                        .ok_or_else(|| format!("SSA verify `{}`: bad then target", f.name))?;
                    let eb = f
                        .blocks
                        .get(else_bb.0 as usize)
                        .ok_or_else(|| format!("SSA verify `{}`: bad else target", f.name))?;
                    if tb.params.len() != then_args.len() || eb.params.len() != else_args.len() {
                        return Err(format!("SSA verify `{}`: branch arg count mismatch", f.name));
                    }
                }
                Terminator::Return(rv) => {
                    if f.ret != SsaTy::Void && rv.is_none() {
                        let reach = reach_cache.get_or_insert_with(|| {
                            let mut r = vec![false; f.blocks.len()];
                            let mut stack = vec![0usize];
                            while let Some(bi) = stack.pop() {
                                if r[bi] {
                                    continue;
                                }
                                r[bi] = true;
                                match &f.blocks[bi].term {
                                    Terminator::Jump { target, .. } => stack.push(target.0 as usize),
                                    Terminator::Branch { then_bb, else_bb, .. } => {
                                        stack.push(then_bb.0 as usize);
                                        stack.push(else_bb.0 as usize);
                                    }
                                    Terminator::Return(_) => {}
                                }
                            }
                            r
                        });
                        if reach[blk.id.0 as usize] {
                            return Err(format!(
                                "SSA verify `{}`: reachable block bb{} returns void in non-void fn returning {:?}",
                                f.name, blk.id.0, f.ret
                            ));
                        }
                    }
                }
            }
        }
        Ok(())
    };

    let threads = if prog.funcs.len() >= 24 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 8)
    } else {
        1
    };
    if threads <= 1 {
        for f in &prog.funcs {
            verify_fn(f)?;
        }
    } else {
        let chunk_size = prog.funcs.len().div_ceil(threads);
        let verify_fn_ref = &verify_fn;
        let results: Vec<Result<(), String>> = std::thread::scope(|s| {
            let handles: Vec<_> = prog
                .funcs
                .chunks(chunk_size)
                .map(|chunk| {
                    s.spawn(move || {
                        for f in chunk {
                            verify_fn_ref(f)?;
                        }
                        Ok(())
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for r in results {
            r?;
        }
    }
    Ok(())
}

/// Prune functions unreachable from `main`, `@export` functions, or HTTP handler
/// BEFORE running optimization passes (`opt_inline`, `opt_sroa`, `opt_licm`, etc.).
/// Largest capacity (in elements) of a `Buf`. The size in bytes cannot wrap in 64 bits, and no
/// computer has this much memory.
pub(super) const MAX_BUF_CAP: u64 = 1 << 44;

/// Synthesizes the shared cold reallocation helper `__flint_buf_grow(hdr, need, esz) -> void`.
/// Outlining this helper shrinks every `push`/`resize`/`extend_slice` call site from ~70 SSA insts
/// to ~10 insts, improving both compile speed and caller I-cache / register allocation.
///
/// It stops the program if `need` is not a possible capacity, or if the allocation fails.
pub(super) fn synth_buf_grow_fn(is_wasm: bool) -> SsaFn {
    let s_hdr = SlotId(0);
    let s_need = SlotId(1);
    let s_esz = SlotId(2);
    let s_ncap = SlotId(3);
    let s_new_ptr = SlotId(4);
    let s_old_ptr = SlotId(5);
    let s_copy_bytes = SlotId(6);
    let slots = vec![SsaTy::I64; 7];

    let mut next_val = 3u32;
    let mut nv = || {
        let v = ValId(next_val);
        next_val += 1;
        v
    };

    // bb0: entry (params: v0=hdr, v1=need, v2=esz)
    let c0 = nv();
    let c1 = nv();
    let c2 = nv();
    let c8 = nv();
    let c_max = nv();
    let need_ok = nv();
    let cap0 = nv();
    let is_z = nv();
    let ncap0 = nv();
    let bb0 = SsaBlock {
        id: BlockId(0),
        params: vec![(ValId(0), SsaTy::I64), (ValId(1), SsaTy::I64), (ValId(2), SsaTy::I64)],
        insts: vec![
            SsaInst::SlotStore { slot: s_hdr, val: ValId(0) },
            SsaInst::SlotStore { slot: s_need, val: ValId(1) },
            SsaInst::SlotStore { slot: s_esz, val: ValId(2) },
            SsaInst::ConstI64 { dst: c0, val: 0 },
            SsaInst::ConstI64 { dst: c1, val: 1 },
            SsaInst::ConstI64 { dst: c2, val: 2 },
            SsaInst::ConstI64 { dst: c8, val: 8 },
            SsaInst::ConstI64 { dst: c_max, val: MAX_BUF_CAP },
            SsaInst::BinOp { dst: need_ok, op: SsaBinOp::Le, lhs: ValId(1), rhs: c_max },
            SsaInst::Check { cond: need_ok, id: 999_996 },
            SsaInst::MemLoadU64 { dst: cap0, ptr: ValId(0), idx: c2 },
            SsaInst::BinOp { dst: is_z, op: SsaBinOp::Eq, lhs: cap0, rhs: c0 },
            SsaInst::Select { dst: ncap0, cond: is_z, if_true: c8, if_false: cap0 },
            SsaInst::SlotStore { slot: s_ncap, val: ncap0 },
        ],
        term: Terminator::Jump { target: BlockId(1), args: Vec::new() },
        is_loop_header: false,
        inline_exit: None,
    };

    // bb1: while ncap < need
    let nc = nv();
    let nd = nv();
    let lt = nv();
    let bb1 = SsaBlock {
        id: BlockId(1),
        params: Vec::new(),
        insts: vec![
            SsaInst::SlotLoad { dst: nc, slot: s_ncap, ty: SsaTy::I64 },
            SsaInst::SlotLoad { dst: nd, slot: s_need, ty: SsaTy::I64 },
            SsaInst::BinOp { dst: lt, op: SsaBinOp::Lt, lhs: nc, rhs: nd },
        ],
        term: Terminator::Branch {
            cond: lt,
            then_bb: BlockId(2),
            then_args: Vec::new(),
            else_bb: BlockId(3),
            else_args: Vec::new(),
        },
        is_loop_header: true,
        inline_exit: None,
    };

    // bb2: ncap = ncap + ncap
    let nc2 = nv();
    let nc_dbl = nv();
    let bb2 = SsaBlock {
        id: BlockId(2),
        params: Vec::new(),
        insts: vec![
            SsaInst::SlotLoad { dst: nc2, slot: s_ncap, ty: SsaTy::I64 },
            SsaInst::BinOp { dst: nc_dbl, op: SsaBinOp::Add, lhs: nc2, rhs: nc2 },
            SsaInst::SlotStore { slot: s_ncap, val: nc_dbl },
        ],
        term: Terminator::Jump { target: BlockId(1), args: Vec::new() },
        is_loop_header: false,
        inline_exit: None,
    };

    // bb3: alloc new buffer, compute copy_bytes, branch if copy_bytes > 0
    let new_cap = nv();
    let esz1 = nv();
    let alloc_bytes = nv();
    let new_ptr = nv();
    let ptr_ok = nv();
    let hdr2 = nv();
    let old_ptr = nv();
    let old_len = nv();
    let esz2 = nv();
    let copy_bytes = nv();
    let has_copy = nv();
    let mut bb3 = SsaBlock {
        id: BlockId(3),
        params: Vec::new(),
        insts: vec![
            SsaInst::SlotLoad { dst: new_cap, slot: s_ncap, ty: SsaTy::I64 },
            SsaInst::SlotLoad { dst: esz1, slot: s_esz, ty: SsaTy::I64 },
            SsaInst::BinOp { dst: alloc_bytes, op: SsaBinOp::Mul, lhs: new_cap, rhs: esz1 },
            SsaInst::Alloc { dst: new_ptr, size: alloc_bytes },
            SsaInst::SlotStore { slot: s_new_ptr, val: new_ptr },
            SsaInst::SlotLoad { dst: hdr2, slot: s_hdr, ty: SsaTy::I64 },
            SsaInst::MemLoadU64 { dst: old_ptr, ptr: hdr2, idx: c0 },
            SsaInst::MemLoadU64 { dst: old_len, ptr: hdr2, idx: c1 },
            SsaInst::SlotStore { slot: s_old_ptr, val: old_ptr },
            SsaInst::SlotLoad { dst: esz2, slot: s_esz, ty: SsaTy::I64 },
            SsaInst::BinOp { dst: copy_bytes, op: SsaBinOp::Mul, lhs: old_len, rhs: esz2 },
            SsaInst::SlotStore { slot: s_copy_bytes, val: copy_bytes },
            SsaInst::BinOp { dst: has_copy, op: SsaBinOp::Gt, lhs: copy_bytes, rhs: c0 },
        ],
        term: Terminator::Branch {
            cond: has_copy,
            then_bb: BlockId(4),
            then_args: Vec::new(),
            else_bb: BlockId(5),
            else_args: Vec::new(),
        },
        is_loop_header: false,
        inline_exit: None,
    };

    if !is_wasm {
        // The WebAssembly allocator traps itself.
        let after_alloc = 1 + bb3.insts.iter().position(|i| matches!(i, SsaInst::Alloc { .. })).unwrap();
        bb3.insts.splice(
            after_alloc..after_alloc,
            [
                SsaInst::BinOp { dst: ptr_ok, op: SsaBinOp::Ne, lhs: new_ptr, rhs: c0 },
                SsaInst::Check { cond: ptr_ok, id: 999_995 },
            ],
        );
    }

    // bb4: memcpy(new_ptr, old_ptr, copy_bytes)
    let np4 = nv();
    let op4 = nv();
    let cb4 = nv();
    let bb4 = SsaBlock {
        id: BlockId(4),
        params: Vec::new(),
        insts: vec![
            SsaInst::SlotLoad { dst: np4, slot: s_new_ptr, ty: SsaTy::I64 },
            SsaInst::SlotLoad { dst: op4, slot: s_old_ptr, ty: SsaTy::I64 },
            SsaInst::SlotLoad { dst: cb4, slot: s_copy_bytes, ty: SsaTy::I64 },
            SsaInst::MemCopy { dst_ptr: np4, src_ptr: op4, bytes: cb4 },
        ],
        term: Terminator::Jump { target: BlockId(5), args: Vec::new() },
        is_loop_header: false,
        inline_exit: None,
    };

    // bb5: free(old_ptr), store hdr[0] = new_ptr, hdr[2] = ncap
    let op5 = nv();
    let hdr5 = nv();
    let np5 = nv();
    let nc5 = nv();
    let bb5 = SsaBlock {
        id: BlockId(5),
        params: Vec::new(),
        insts: vec![
            SsaInst::SlotLoad { dst: op5, slot: s_old_ptr, ty: SsaTy::I64 },
            SsaInst::Free { ptr: op5 },
            SsaInst::SlotLoad { dst: hdr5, slot: s_hdr, ty: SsaTy::I64 },
            SsaInst::SlotLoad { dst: np5, slot: s_new_ptr, ty: SsaTy::I64 },
            SsaInst::SlotLoad { dst: nc5, slot: s_ncap, ty: SsaTy::I64 },
            SsaInst::MemStoreU64 { ptr: hdr5, idx: c0, val: np5 },
            SsaInst::MemStoreU64 { ptr: hdr5, idx: c2, val: nc5 },
        ],
        term: Terminator::Return(None),
        is_loop_header: false,
        inline_exit: None,
    };

    let mut blocks = vec![bb0, bb1, bb2, bb3, bb4, bb5];
    if is_wasm {
        // A large buffer grows by one half: blocks that it released can then become large enough
        // for a later size. If each size is twice the last one, they never do.
        let (big, large, half, step) = (nv(), nv(), nv(), nv());
        blocks[2].insts = vec![
            SsaInst::SlotLoad { dst: nc2, slot: s_ncap, ty: SsaTy::I64 },
            SsaInst::ConstI64 { dst: big, val: 4096 },
            SsaInst::BinOp { dst: large, op: SsaBinOp::Ge, lhs: nc2, rhs: big },
            SsaInst::BinOp { dst: half, op: SsaBinOp::Shr, lhs: nc2, rhs: large },
            SsaInst::BinOp { dst: step, op: SsaBinOp::Add, lhs: nc2, rhs: half },
            SsaInst::SlotStore { slot: s_ncap, val: step },
        ];
        // bb3 first asks the allocator to extend the old block in place. bb6: it did, so only
        // the capacity changes. bb7: the rest of bb3, which allocates and copies.
        let (old, bytes, extended) = (nv(), nv(), nv());
        let (cap, esz, hdr) = (nv(), nv(), nv());
        let rest = std::mem::replace(
            &mut blocks[3].insts,
            vec![
                SsaInst::SlotLoad { dst: hdr, slot: s_hdr, ty: SsaTy::I64 },
                SsaInst::MemLoadU64 { dst: old, ptr: hdr, idx: c0 },
                SsaInst::SlotLoad { dst: cap, slot: s_ncap, ty: SsaTy::I64 },
                SsaInst::SlotLoad { dst: esz, slot: s_esz, ty: SsaTy::I64 },
                SsaInst::BinOp { dst: bytes, op: SsaBinOp::Mul, lhs: cap, rhs: esz },
                SsaInst::Call {
                    dst: Some(extended),
                    callee: "__flint_extend".to_string(),
                    args: vec![old, bytes],
                    ret_ty: SsaTy::I64,
                },
            ],
        );
        let rest_term = std::mem::replace(
            &mut blocks[3].term,
            Terminator::Branch {
                cond: extended,
                then_bb: BlockId(6),
                then_args: Vec::new(),
                else_bb: BlockId(7),
                else_args: Vec::new(),
            },
        );
        let (hdr6, cap6) = (nv(), nv());
        blocks.push(SsaBlock {
            id: BlockId(6),
            params: Vec::new(),
            insts: vec![
                SsaInst::SlotLoad { dst: hdr6, slot: s_hdr, ty: SsaTy::I64 },
                SsaInst::SlotLoad { dst: cap6, slot: s_ncap, ty: SsaTy::I64 },
                SsaInst::MemStoreU64 { ptr: hdr6, idx: c2, val: cap6 },
            ],
            term: Terminator::Return(None),
            is_loop_header: false,
            inline_exit: None,
        });
        blocks.push(SsaBlock {
            id: BlockId(7),
            params: Vec::new(),
            insts: rest,
            term: rest_term,
            is_loop_header: false,
            inline_exit: None,
        });
    }

    SsaFn {
        name: "__flint_buf_grow".to_string(),
        export_name: None,
        params: vec![
            ("hdr".to_string(), SsaTy::I64),
            ("need".to_string(), SsaTy::I64),
            ("esz".to_string(), SsaTy::I64),
        ],
        ret: SsaTy::Void,
        slots,
        inline_hint: InlineHint::Never,
        c_abi: None,
        blocks,
        next_val,
    }
}

