//! Predictable SSA optimization passes: dead-fn pruning, inlining, SROA, slot copy-prop, const-fold, DCE.

use super::*;

pub(super) fn opt_prune_unreachable_fns_with_prefix(
    prog: &mut SsaProgram,
    keep_prefix: Option<&str>,
) -> usize {
    let mut roots: Vec<String> = Vec::new();
    if let Some(http) = &prog.http_server {
        roots.push(http.handler_fn.clone());
    }
    for f in &prog.funcs {
        if f.name == "main"
            || f.export_name.is_some()
            || keep_prefix.is_some_and(|pfx| f.name.starts_with(pfx))
        {
            roots.push(f.name.clone());
        }
    }
    if roots.is_empty() {
        return 0;
    }
    let fn_idx: BTreeMap<&str, usize> = prog
        .funcs
        .iter()
        .enumerate()
        .map(|(i, f)| (f.name.as_str(), i))
        .collect();
    let mut visited = vec![false; prog.funcs.len()];
    let mut worklist: Vec<usize> = Vec::new();
    for r in &roots {
        if let Some(&idx) = fn_idx.get(r.as_str()) {
            if !visited[idx] {
                visited[idx] = true;
                worklist.push(idx);
            }
        }
    }
    while let Some(fi) = worklist.pop() {
        for blk in &prog.funcs[fi].blocks {
            for inst in &blk.insts {
                match inst {
                    SsaInst::Call { callee, .. }
                    | SsaInst::CallC { callee, .. }
                    | SsaInst::FnAddr { callee, .. }
                    | SsaInst::RunSliceJobs { callee, .. }
                    | SsaInst::SpawnThread { callee, .. } => {
                        if let Some(&ci) = fn_idx.get(callee.as_str()) {
                            if !visited[ci] {
                                visited[ci] = true;
                                worklist.push(ci);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    let before = prog.funcs.len();
    let mut keep_idx = 0usize;
    prog.funcs.retain(|_| {
        let k = visited[keep_idx];
        keep_idx += 1;
        k
    });
    before - prog.funcs.len()
}

pub(super) fn opt_const_fold(prog: &mut SsaProgram) -> usize {
    prog.funcs.iter_mut().map(opt_const_fold_fn).sum()
}

/// Remove `SlotStore` instructions targeting slots that are never loaded anywhere in the function.
pub(super) fn opt_dead_slot_stores(prog: &mut SsaProgram) -> usize {
    prog.funcs.iter_mut().map(opt_dead_slot_stores_fn).sum()
}

pub(super) fn opt_dce(prog: &mut SsaProgram) -> usize {
    prog.funcs.iter_mut().map(opt_dce_fn).sum()
}

pub(super) fn opt_dce_fn(f: &mut SsaFn) -> usize {
    let mut removed = 0usize;
    let mut used = vec![false; f.next_val as usize];
    for blk in &f.blocks {
        for inst in &blk.insts {
            for u in inst.uses() {
                if let Some(slot) = used.get_mut(u.0 as usize) {
                    *slot = true;
                }
            }
        }
        for u in blk.term.uses() {
            if let Some(slot) = used.get_mut(u.0 as usize) {
                *slot = true;
            }
        }
    }
    for blk in &mut f.blocks {
        let before = blk.insts.len();
        blk.insts.retain(|inst| match inst {
            SsaInst::SlotStore { .. }
            | SsaInst::Alloca { .. }
            | SsaInst::Alloc { .. }
            | SsaInst::AllocZero { .. }
            | SsaInst::MemCopy { .. }
            | SsaInst::MemSet { .. }
            | SsaInst::Free { .. }
            | SsaInst::MemStoreU8 { .. }
            | SsaInst::MemStoreU16 { .. }
            | SsaInst::MemStoreU32 { .. }
            | SsaInst::MemStoreU64 { .. }
            | SsaInst::MemStoreF32 { .. }
            | SsaInst::MemStoreF64 { .. }
            | SsaInst::VecStore { .. }
            | SsaInst::AtomicLoad { .. }
            | SsaInst::AtomicStore { .. }
            | SsaInst::AtomicFetchAdd { .. }
            | SsaInst::AtomicFetchSub { .. }
            | SsaInst::AtomicSwap { .. }
            | SsaInst::AtomicCas { .. }
            | SsaInst::Check { .. }
            | SsaInst::ClockNowNs { .. }
            | SsaInst::PrintU64 { .. }
            | SsaInst::PrintF64 { .. }
            | SsaInst::PrintStr { .. }
            | SsaInst::ArgvPath { .. }
            | SsaInst::ArgvThreads { .. }
            | SsaInst::MmapFile { .. }
            | SsaInst::RunSliceJobs { .. }
            | SsaInst::SpawnThread { .. }
            | SsaInst::JoinThread { .. }
            | SsaInst::Call { .. }
            | SsaInst::CallIndirect { .. }
            | SsaInst::CallC { .. }
            | SsaInst::CallIndirectC { .. } => true,
            other => other
                .dst()
                .is_none_or(|(d, _)| used.get(d.0 as usize).copied().unwrap_or(false)),
        });
        removed += before - blk.insts.len();
    }
    removed
}

/// Detect all natural loops in an SSA function CFG using exact iterative bitset dominators.
/// Multiple backedges targeting the same header `h` (e.g. `continue` statements) are merged
/// into a single `NaturalLoop` headed at `h`. Loops are returned sorted by `header` ascending.
pub fn detect_natural_loops(f: &SsaFn) -> Vec<NaturalLoop> {
    let n = f.blocks.len();
    if n == 0 {
        return Vec::new();
    }

    // 1. Reachability from entry block 0 & predecessor lists
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (bi, blk) in f.blocks.iter().enumerate() {
        match &blk.term {
            Terminator::Jump { target, .. } => {
                let t = target.0 as usize;
                if t < n {
                    succs[bi].push(t);
                }
            }
            Terminator::Branch { then_bb, else_bb, .. } => {
                let t1 = then_bb.0 as usize;
                let t2 = else_bb.0 as usize;
                if t1 < n {
                    succs[bi].push(t1);
                }
                if t2 < n && t2 != t1 {
                    succs[bi].push(t2);
                }
            }
            Terminator::Return(_) => {}
        }
    }

    let mut reach = vec![false; n];
    let mut stack = vec![0usize];
    while let Some(u) = stack.pop() {
        if reach[u] {
            continue;
        }
        reach[u] = true;
        for &v in &succs[u] {
            if !reach[v] {
                stack.push(v);
            }
        }
    }

    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (u, sv) in succs.iter().enumerate() {
        if !reach[u] {
            continue;
        }
        for &v in sv {
            preds[v].push(u);
        }
    }

    // 2. Iterative bitset dominators over reachable blocks
    let words = n.div_ceil(64);
    let mut all_ones = vec![u64::MAX; words];
    let rem_bits = n % 64;
    if rem_bits != 0 {
        all_ones[words - 1] = (1u64 << rem_bits) - 1;
    }
    let mut dom: Vec<Vec<u64>> = vec![all_ones.clone(); n];
    dom[0] = vec![0u64; words];
    dom[0][0] = 1u64;

    loop {
        let mut changed = false;
        for bi in 1..n {
            if !reach[bi] || preds[bi].is_empty() {
                continue;
            }
            let mut new_dom = all_ones.clone();
            for &p in &preds[bi] {
                for (w, &pd) in new_dom.iter_mut().zip(dom[p].iter()) {
                    *w &= pd;
                }
            }
            new_dom[bi >> 6] |= 1u64 << (bi & 63);
            if new_dom != dom[bi] {
                dom[bi] = new_dom;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // 3. Collect backedges `u -> h` where `h` dominates `u`, grouped by header `h`
    let mut header_latches: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (u, sv) in succs.iter().enumerate() {
        if !reach[u] {
            continue;
        }
        for &h in sv {
            if (dom[u][h >> 6] & (1u64 << (h & 63))) != 0 {
                header_latches.entry(h).or_default().push(u);
            }
        }
    }

    // 4. Construct natural loop body for each header via backward BFS through `preds`
    let mut loops: Vec<NaturalLoop> = Vec::with_capacity(header_latches.len());
    for (h, latches) in header_latches {
        let mut in_body = vec![false; n];
        in_body[h] = true;
        let mut wl = Vec::new();
        for latch in latches {
            if !in_body[latch] {
                in_body[latch] = true;
                wl.push(latch);
            }
        }
        while let Some(x) = wl.pop() {
            for &p in &preds[x] {
                if !in_body[p] {
                    in_body[p] = true;
                    wl.push(p);
                }
            }
        }
        let body: Vec<usize> = in_body
            .iter()
            .enumerate()
            .filter_map(|(bi, &b)| if b { Some(bi) } else { None })
            .collect();
        loops.push(NaturalLoop {
            header: h,
            body,
            depth: 1,
        });
    }

    // 5. Compute nesting depth (1 = outermost, 2 = nested inside 1 outer loop, etc.)
    for i in 0..loops.len() {
        let h_i = loops[i].header;
        let mut depth = 1u32;
        for (j, other) in loops.iter().enumerate() {
            if i != j && other.body.binary_search(&h_i).is_ok() {
                depth += 1;
            }
        }
        loops[i].depth = depth;
    }

    loops
}

pub(super) fn compute_in_loop(f: &SsaFn) -> Vec<bool> {
    let mut in_loop = vec![false; f.blocks.len()];
    for (bi, blk) in f.blocks.iter().enumerate() {
        if blk.is_loop_header {
            in_loop[bi] = true;
        }
        let targets: Vec<usize> = match &blk.term {
            Terminator::Jump { target, .. } => vec![target.0 as usize],
            Terminator::Branch { then_bb, else_bb, .. } => {
                vec![then_bb.0 as usize, else_bb.0 as usize]
            }
            Terminator::Return(_) => Vec::new(),
        };
        for t in targets {
            if t <= bi {
                for flag in in_loop.iter_mut().take(bi + 1).skip(t) {
                    *flag = true;
                }
            }
        }
    }
    in_loop
}

pub(super) fn fn_inst_count(f: &SsaFn) -> usize {
    f.blocks.iter().map(|b| b.insts.len()).sum()
}

pub(super) fn fn_has_loop(f: &SsaFn) -> bool {
    compute_in_loop(f).into_iter().any(|x| x)
}

pub(super) fn fn_uses_argv(f: &SsaFn) -> bool {
    f.blocks.iter().any(|b| {
        b.insts.iter().any(|i| {
            matches!(
                i,
                SsaInst::ArgvPath { .. }
                    | SsaInst::ArgvThreads { .. }
                    | SsaInst::RunSliceJobs { .. }
            )
        })
    })
}

pub(super) fn remap_val_vec(v: ValId, map: &[ValId]) -> ValId {
    map.get(v.0 as usize).copied().unwrap_or(v)
}

pub(super) fn remap_inst_vec(inst: &SsaInst, vmap: &[ValId], slot_base: u32) -> SsaInst {
    let rv = |v: &ValId| remap_val_vec(*v, vmap);
    let rs = |s: &SlotId| SlotId(s.0 + slot_base);
    match inst {
        SsaInst::ConstI64 { dst, val } => SsaInst::ConstI64 { dst: rv(dst), val: *val },
        SsaInst::ConstF32 { dst, bits } => SsaInst::ConstF32 { dst: rv(dst), bits: *bits },
        SsaInst::ConstF64 { dst, bits } => SsaInst::ConstF64 { dst: rv(dst), bits: *bits },
        SsaInst::StrPtr { dst, str_idx } => SsaInst::StrPtr { dst: rv(dst), str_idx: *str_idx },
        SsaInst::Alloca { dst, bytes } => SsaInst::Alloca { dst: rv(dst), bytes: *bytes },
        SsaInst::Alloc { dst, size } => SsaInst::Alloc { dst: rv(dst), size: rv(size) },
        SsaInst::AllocZero { dst, count, elem_size } => SsaInst::AllocZero {
            dst: rv(dst),
            count: rv(count),
            elem_size: rv(elem_size),
        },
        SsaInst::MemCopy { dst_ptr, src_ptr, bytes } => SsaInst::MemCopy {
            dst_ptr: rv(dst_ptr),
            src_ptr: rv(src_ptr),
            bytes: rv(bytes),
        },
        SsaInst::MemSet { dst_ptr, byte_val, bytes } => SsaInst::MemSet {
            dst_ptr: rv(dst_ptr),
            byte_val: rv(byte_val),
            bytes: rv(bytes),
        },
        SsaInst::Free { ptr } => SsaInst::Free { ptr: rv(ptr) },
        SsaInst::BinOp { dst, op, lhs, rhs } => SsaInst::BinOp {
            dst: rv(dst),
            op: *op,
            lhs: rv(lhs),
            rhs: rv(rhs),
        },
        SsaInst::Not { dst, val } => SsaInst::Not { dst: rv(dst), val: rv(val) },
        SsaInst::Select { dst, cond, if_true, if_false } => SsaInst::Select {
            dst: rv(dst),
            cond: rv(cond),
            if_true: rv(if_true),
            if_false: rv(if_false),
        },
        SsaInst::SlotLoad { dst, slot, ty } => SsaInst::SlotLoad {
            dst: rv(dst),
            slot: rs(slot),
            ty: *ty,
        },
        SsaInst::SlotStore { slot, val } => SsaInst::SlotStore {
            slot: rs(slot),
            val: rv(val),
        },
        SsaInst::MemLoadU8 { dst, ptr, idx } => SsaInst::MemLoadU8 {
            dst: rv(dst),
            ptr: rv(ptr),
            idx: rv(idx),
        },
        SsaInst::MemLoadU16 { dst, ptr, idx } => SsaInst::MemLoadU16 {
            dst: rv(dst),
            ptr: rv(ptr),
            idx: rv(idx),
        },
        SsaInst::MemLoadU32 { dst, ptr, idx } => SsaInst::MemLoadU32 {
            dst: rv(dst),
            ptr: rv(ptr),
            idx: rv(idx),
        },
        SsaInst::MemLoadU64 { dst, ptr, idx } => SsaInst::MemLoadU64 {
            dst: rv(dst),
            ptr: rv(ptr),
            idx: rv(idx),
        },
        SsaInst::MemLoadF32 { dst, ptr, idx } => SsaInst::MemLoadF32 {
            dst: rv(dst),
            ptr: rv(ptr),
            idx: rv(idx),
        },
        SsaInst::MemLoadF64 { dst, ptr, idx } => SsaInst::MemLoadF64 {
            dst: rv(dst),
            ptr: rv(ptr),
            idx: rv(idx),
        },
        SsaInst::MemStoreU8 { ptr, idx, val } => SsaInst::MemStoreU8 {
            ptr: rv(ptr),
            idx: rv(idx),
            val: rv(val),
        },
        SsaInst::MemStoreU16 { ptr, idx, val } => SsaInst::MemStoreU16 {
            ptr: rv(ptr),
            idx: rv(idx),
            val: rv(val),
        },
        SsaInst::MemStoreU32 { ptr, idx, val } => SsaInst::MemStoreU32 {
            ptr: rv(ptr),
            idx: rv(idx),
            val: rv(val),
        },
        SsaInst::MemStoreU64 { ptr, idx, val } => SsaInst::MemStoreU64 {
            ptr: rv(ptr),
            idx: rv(idx),
            val: rv(val),
        },
        SsaInst::MemStoreF32 { ptr, idx, val } => SsaInst::MemStoreF32 {
            ptr: rv(ptr),
            idx: rv(idx),
            val: rv(val),
        },
        SsaInst::MemStoreF64 { ptr, idx, val } => SsaInst::MemStoreF64 {
            ptr: rv(ptr),
            idx: rv(idx),
            val: rv(val),
        },
        SsaInst::FBinOp { dst, op, ty, lhs, rhs } => SsaInst::FBinOp {
            dst: rv(dst),
            op: *op,
            ty: *ty,
            lhs: rv(lhs),
            rhs: rv(rhs),
        },
        SsaInst::FCmp { dst, op, ty, lhs, rhs } => SsaInst::FCmp {
            dst: rv(dst),
            op: *op,
            ty: *ty,
            lhs: rv(lhs),
            rhs: rv(rhs),
        },
        SsaInst::FUnary { dst, op, ty, val } => SsaInst::FUnary {
            dst: rv(dst),
            op: *op,
            ty: *ty,
            val: rv(val),
        },
        SsaInst::FMadd { dst, ty, a, b, c } => SsaInst::FMadd {
            dst: rv(dst),
            ty: *ty,
            a: rv(a),
            b: rv(b),
            c: rv(c),
        },
        SsaInst::FCast { dst, kind, val } => SsaInst::FCast {
            dst: rv(dst),
            kind: *kind,
            val: rv(val),
        },
        SsaInst::FSelect { dst, ty, cond, if_true, if_false } => SsaInst::FSelect {
            dst: rv(dst),
            ty: *ty,
            cond: rv(cond),
            if_true: rv(if_true),
            if_false: rv(if_false),
        },
        SsaInst::VecSplat { dst, kind, val } => SsaInst::VecSplat {
            dst: rv(dst),
            kind: *kind,
            val: rv(val),
        },
        SsaInst::VecLoad { dst, kind, ptr, idx } => SsaInst::VecLoad {
            dst: rv(dst),
            kind: *kind,
            ptr: rv(ptr),
            idx: rv(idx),
        },
        SsaInst::VecStore { kind, ptr, idx, val } => SsaInst::VecStore {
            kind: *kind,
            ptr: rv(ptr),
            idx: rv(idx),
            val: rv(val),
        },
        SsaInst::VecBinOp { dst, kind, op, lhs, rhs } => SsaInst::VecBinOp {
            dst: rv(dst),
            kind: *kind,
            op: *op,
            lhs: rv(lhs),
            rhs: rv(rhs),
        },
        SsaInst::VecShrS { dst, kind, val, shift } => SsaInst::VecShrS {
            dst: rv(dst),
            kind: *kind,
            val: rv(val),
            shift: rv(shift),
        },
        SsaInst::VecPackU8Sat { dst, lo, hi } => SsaInst::VecPackU8Sat {
            dst: rv(dst),
            lo: rv(lo),
            hi: rv(hi),
        },
        SsaInst::SimdSwizzle16 { dst, val, idx } => SsaInst::SimdSwizzle16 {
            dst: rv(dst),
            val: rv(val),
            idx: rv(idx),
        },
        SsaInst::SimdAlignr16 { dst, hi, lo, imm } => SsaInst::SimdAlignr16 {
            dst: rv(dst),
            hi: rv(hi),
            lo: rv(lo),
            imm: *imm,
        },
        SsaInst::AtomicLoad { dst, ptr, width, ord } => SsaInst::AtomicLoad {
            dst: rv(dst),
            ptr: rv(ptr),
            width: *width,
            ord: *ord,
        },
        SsaInst::AtomicStore { ptr, val, width, ord } => SsaInst::AtomicStore {
            ptr: rv(ptr),
            val: rv(val),
            width: *width,
            ord: *ord,
        },
        SsaInst::AtomicFetchAdd { dst, ptr, val, width, ord } => SsaInst::AtomicFetchAdd {
            dst: rv(dst),
            ptr: rv(ptr),
            val: rv(val),
            width: *width,
            ord: *ord,
        },
        SsaInst::AtomicFetchSub { dst, ptr, val, width, ord } => SsaInst::AtomicFetchSub {
            dst: rv(dst),
            ptr: rv(ptr),
            val: rv(val),
            width: *width,
            ord: *ord,
        },
        SsaInst::AtomicSwap { dst, ptr, val, width, ord } => SsaInst::AtomicSwap {
            dst: rv(dst),
            ptr: rv(ptr),
            val: rv(val),
            width: *width,
            ord: *ord,
        },
        SsaInst::AtomicCas { dst, ptr, expected, desired, width, ord } => SsaInst::AtomicCas {
            dst: rv(dst),
            ptr: rv(ptr),
            expected: rv(expected),
            desired: rv(desired),
            width: *width,
            ord: *ord,
        },
        SsaInst::VecFma { dst, kind, acc, a, b } => SsaInst::VecFma {
            dst: rv(dst),
            kind: *kind,
            acc: rv(acc),
            a: rv(a),
            b: rv(b),
        },
        SsaInst::VecHsum { dst, kind, val } => SsaInst::VecHsum {
            dst: rv(dst),
            kind: *kind,
            val: rv(val),
        },
        SsaInst::VecCountEq { dst, kind, a, b } => SsaInst::VecCountEq {
            dst: rv(dst),
            kind: *kind,
            a: rv(a),
            b: rv(b),
        },
        SsaInst::VecEqMask { dst, kind, a, b } => SsaInst::VecEqMask {
            dst: rv(dst),
            kind: *kind,
            a: rv(a),
            b: rv(b),
        },
        SsaInst::VecMoveMask { dst, kind, val } => SsaInst::VecMoveMask {
            dst: rv(dst),
            kind: *kind,
            val: rv(val),
        },
        SsaInst::VecAnyNonzero { dst, kind, val } => SsaInst::VecAnyNonzero {
            dst: rv(dst),
            kind: *kind,
            val: rv(val),
        },
        SsaInst::Ctz64 { dst, val } => SsaInst::Ctz64 {
            dst: rv(dst),
            val: rv(val),
        },
        SsaInst::CpuFeature { dst, feature } => SsaInst::CpuFeature {
            dst: rv(dst),
            feature: *feature,
        },
        SsaInst::PrintF64 { val } => SsaInst::PrintF64 { val: rv(val) },
        SsaInst::SimdSplatU8 { dst, byte } => SsaInst::SimdSplatU8 {
            dst: rv(dst),
            byte: rv(byte),
        },
        SsaInst::SimdLoad16 { dst, ptr, idx } => SsaInst::SimdLoad16 {
            dst: rv(dst),
            ptr: rv(ptr),
            idx: rv(idx),
        },
        SsaInst::SimdEq16 { dst, a, b } => SsaInst::SimdEq16 {
            dst: rv(dst),
            a: rv(a),
            b: rv(b),
        },
        SsaInst::SimdCountMask16 { dst, mask } => SsaInst::SimdCountMask16 {
            dst: rv(dst),
            mask: rv(mask),
        },
        SsaInst::SimdAnyNonzero16 { dst, val } => SsaInst::SimdAnyNonzero16 {
            dst: rv(dst),
            val: rv(val),
        },
        SsaInst::Call { dst, callee, args, ret_ty } => SsaInst::Call {
            dst: dst.map(|d| rv(&d)),
            callee: callee.clone(),
            args: args.iter().map(rv).collect(),
            ret_ty: *ret_ty,
        },
        SsaInst::CallIndirect { dst, fn_ptr, args, ret_ty } => SsaInst::CallIndirect {
            dst: dst.map(|d| rv(&d)),
            fn_ptr: rv(fn_ptr),
            args: args.iter().map(rv).collect(),
            ret_ty: *ret_ty,
        },
        SsaInst::FnAddr { dst, callee } => SsaInst::FnAddr {
            dst: rv(dst),
            callee: callee.clone(),
        },
        SsaInst::CallC { dst, callee, args, arg_abis, ret_abi, ret_ptr } => SsaInst::CallC {
            dst: dst.map(|d| rv(&d)),
            callee: callee.clone(),
            args: args.iter().map(rv).collect(),
            arg_abis: arg_abis.clone(),
            ret_abi: ret_abi.clone(),
            ret_ptr: ret_ptr.map(|p| rv(&p)),
        },
        SsaInst::CallIndirectC { dst, fn_ptr, args, arg_abis, ret_abi, ret_ptr } => {
            SsaInst::CallIndirectC {
                dst: dst.map(|d| rv(&d)),
                fn_ptr: rv(fn_ptr),
                args: args.iter().map(rv).collect(),
                arg_abis: arg_abis.clone(),
                ret_abi: ret_abi.clone(),
                ret_ptr: ret_ptr.map(|p| rv(&p)),
            }
        }
        SsaInst::TargetOs { dst } => SsaInst::TargetOs { dst: rv(dst) },
        SsaInst::Check { cond, id } => SsaInst::Check { cond: rv(cond), id: *id },
        SsaInst::ClockNowNs { dst } => SsaInst::ClockNowNs { dst: rv(dst) },
        SsaInst::PrintU64 { val } => SsaInst::PrintU64 { val: rv(val) },
        SsaInst::PrintStr { ptr, len } => SsaInst::PrintStr { ptr: rv(ptr), len: rv(len) },
        SsaInst::ArgvPath { dst } => SsaInst::ArgvPath { dst: rv(dst) },
        SsaInst::ArgvThreads { dst } => SsaInst::ArgvThreads { dst: rv(dst) },
        SsaInst::MmapFile { out_pair_ptr, path_ptr } => SsaInst::MmapFile {
            out_pair_ptr: rv(out_pair_ptr),
            path_ptr: rv(path_ptr),
        },
        SsaInst::RunSliceJobs { callee, jobs_ptr, count } => SsaInst::RunSliceJobs {
            callee: callee.clone(),
            jobs_ptr: rv(jobs_ptr),
            count: rv(count),
        },
        SsaInst::SpawnThread { dst_tid, callee, env_ptr } => SsaInst::SpawnThread {
            dst_tid: rv(dst_tid),
            callee: callee.clone(),
            env_ptr: rv(env_ptr),
        },
        SsaInst::JoinThread { tid } => SsaInst::JoinThread { tid: rv(tid) },
    }
}

pub(super) fn remap_block_id(b: BlockId, split_idx: usize, delta: usize) -> BlockId {
    if (b.0 as usize) > split_idx {
        BlockId((b.0 as usize + delta) as u32)
    } else {
        b
    }
}

pub(super) fn remap_term_blocks(term: &mut Terminator, split_idx: usize, delta: usize) {
    match term {
        Terminator::Jump { target, .. } => {
            *target = remap_block_id(*target, split_idx, delta);
        }
        Terminator::Branch { then_bb, else_bb, .. } => {
            *then_bb = remap_block_id(*then_bb, split_idx, delta);
            *else_bb = remap_block_id(*else_bb, split_idx, delta);
        }
        Terminator::Return(_) => {}
    }
}

pub(super) fn fn_has_call(f: &SsaFn) -> bool {
    f.blocks.iter().any(|b| {
        b.insts.iter().any(|i| {
            matches!(
                i,
                SsaInst::Call { .. }
                    | SsaInst::CallIndirect { .. }
                    | SsaInst::CallC { .. }
                    | SsaInst::CallIndirectC { .. }
                    | SsaInst::Alloc { .. }
                    | SsaInst::AllocZero { .. }
                    | SsaInst::MemCopy { .. }
                    | SsaInst::MemSet { .. }
                    | SsaInst::Free { .. }
                    | SsaInst::PrintU64 { .. }
                    | SsaInst::PrintF64 { .. }
                    | SsaInst::PrintStr { .. }
                    | SsaInst::ClockNowNs { .. }
                    | SsaInst::MmapFile { .. }
                    | SsaInst::RunSliceJobs { .. }
                    | SsaInst::SpawnThread { .. }
                    | SsaInst::JoinThread { .. }
                    | SsaInst::AtomicLoad { .. }
                    | SsaInst::AtomicStore { .. }
                    | SsaInst::AtomicFetchAdd { .. }
                    | SsaInst::AtomicFetchSub { .. }
                    | SsaInst::AtomicSwap { .. }
                    | SsaInst::AtomicCas { .. }
            )
        })
    })
}

/// Predictable bottom-up topological SSA inliner (O(N) per caller, zero opaque heuristics):
/// 1. `@inline` (`InlineHint::Always`) ALWAYS inlines (up to safety guard `MAX_CALLER_SIZE`),
///    except under `-Oz` (`opt_level >= 3`) where expansion is suppressed beyond tiny leaves.
/// 2. `@noinline` (`InlineHint::Never`) NEVER inlines.
/// 3. Unannotated functions inline ONLY if they are tiny leaf functions (`!has_loop && !has_call && <= tiny_cap`).
///
/// Every inlined and kept call site is recorded in `prog.fn_reports` for `flint profile`.
pub(super) fn opt_inline(prog: &mut SsaProgram, opt_level: u8) -> usize {
    let tiny_leaf_callee: usize = match opt_level {
        3.. => 6,  // -Oz: only tiny leaves (call-overhead neutral or smaller!)
        2 => 10,   // -Os: conservative size-oriented leaf cap
        _ => 36,   // -O1 / -O2: default speed-oriented leaf cap
    };
    let size_opt = opt_level >= 2;
    const MAX_CALLER_SIZE: usize = 8000;

    let n_fns = prog.funcs.len();
    if n_fns == 0 {
        return 0;
    }

    let fn_idx: BTreeMap<String, usize> = prog
        .funcs
        .iter()
        .enumerate()
        .map(|(i, f)| (f.name.clone(), i))
        .collect();

    // Build call-graph adjacency and compute bottom-up post-order (callees before callers)
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_fns];
    for (fi, f) in prog.funcs.iter().enumerate() {
        for blk in &f.blocks {
            for inst in &blk.insts {
                if let SsaInst::Call { callee, .. } = inst {
                    if let Some(&ci) = fn_idx.get(callee) {
                        if ci != fi {
                            adj[fi].push(ci);
                        }
                    }
                }
            }
        }
    }
    let mut state = vec![0u8; n_fns];
    let mut order: Vec<usize> = Vec::with_capacity(n_fns);
    for start in 0..n_fns {
        if state[start] != 0 {
            continue;
        }
        let mut stack: Vec<(usize, usize)> = vec![(start, 0)];
        state[start] = 1;
        while let Some((u, ei)) = stack.last_mut() {
            let u_val = *u;
            if *ei < adj[u_val].len() {
                let v = adj[u_val][*ei];
                *ei += 1;
                if state[v] == 0 {
                    state[v] = 1;
                    stack.push((v, 0));
                }
            } else {
                state[u_val] = 2;
                order.push(u_val);
                stack.pop();
            }
        }
    }

    let mut meta: Vec<(usize, bool, bool, bool)> = prog
        .funcs
        .iter()
        .map(|f| (fn_inst_count(f), fn_has_loop(f), fn_has_call(f), fn_uses_argv(f)))
        .collect();

    let mut total_inlined = 0usize;

    let inline_one = |fi: usize,
                      mut caller: SsaFn,
                      caller_init_size: usize,
                      funcs_ro: &[SsaFn],
                      meta_ro: &[(usize, bool, bool, bool)],
                      reports_ro: &BTreeMap<String, FnOptReport>| {
        let mut caller_size = caller_init_size;
        let mut inlines_this_fn = 0usize;
        let mut pending_subst: Vec<(ValId, ValId)> = Vec::new();
        let mut inlined_map: BTreeMap<String, usize> = BTreeMap::new();
        let mut kept_map: BTreeMap<String, (usize, String)> = BTreeMap::new();
        let mut inlined_slot_names: Vec<(u32, String)> = Vec::new();

        let mut bi = 0usize;
        let mut ii = 0usize;
        while bi < caller.blocks.len() {
            if caller.blocks[bi].is_loop_header {
                bi += 1;
                ii = 0;
                continue;
            }
            if ii >= caller.blocks[bi].insts.len() {
                bi += 1;
                ii = 0;
                continue;
            }
            let callee_name = match &caller.blocks[bi].insts[ii] {
                SsaInst::Call { callee, .. } => callee.clone(),
                _ => {
                    ii += 1;
                    continue;
                }
            };
            if callee_name == caller.name {
                let e = kept_map
                    .entry(callee_name)
                    .or_insert_with(|| (0, "recursive".to_string()));
                e.0 += 1;
                ii += 1;
                continue;
            }
            if callee_name == "main" || callee_name == "__flint_buf_grow" {
                let e = kept_map
                    .entry(callee_name)
                    .or_insert_with(|| (0, "runtime helper".to_string()));
                e.0 += 1;
                ii += 1;
                continue;
            }
            let Some(&ci) = fn_idx.get(&callee_name) else {
                let e = kept_map
                    .entry(callee_name)
                    .or_insert_with(|| (0, "extern".to_string()));
                e.0 += 1;
                ii += 1;
                continue;
            };
            let (c_insts, c_has_loop, c_has_call, c_uses_argv) = meta_ro[ci];
            let callee = &funcs_ro[ci];

            let reject_reason: Option<String> = if callee.blocks.is_empty() || c_uses_argv {
                Some("uses argv".to_string())
            } else if callee.inline_hint == InlineHint::Never {
                Some("@noinline".to_string())
            } else if inlines_this_fn >= 128 || caller_size + c_insts > MAX_CALLER_SIZE {
                Some(format!("caller size cap ({MAX_CALLER_SIZE})"))
            } else if callee.inline_hint == InlineHint::Always && (!size_opt || c_insts <= tiny_leaf_callee) {
                None
            } else if c_has_loop {
                Some("has loop (add @inline)".to_string())
            } else if c_has_call {
                Some("has call (add @inline)".to_string())
            } else if c_insts > tiny_leaf_callee {
                Some(format!("size {c_insts} > tiny-leaf cap {tiny_leaf_callee} (add @inline)"))
            } else {
                None
            };

            if let Some(reason) = reject_reason {
                let e = kept_map.entry(callee_name).or_insert_with(|| (0, reason));
                e.0 += 1;
                ii += 1;
                continue;
            }

            if !pending_subst.is_empty() {
                apply_pending_substs(&mut caller, &mut pending_subst);
            }

            let slot_base = caller.slots.len() as u32;
            if let Some(crep) = reports_ro.get(&callee_name) {
                for (&sidx, sname) in &crep.slot_names {
                    inlined_slot_names.push((sidx + slot_base, sname.clone()));
                }
            }
            let added_blocks =
                inline_call_site_fast(&mut caller, bi, ii, callee, c_has_loop, &mut pending_subst);
            caller_size = caller_size.saturating_add(c_insts).saturating_sub(1);
            inlines_this_fn += 1;
            *inlined_map.entry(callee_name).or_insert(0) += 1;

            if added_blocks > 0 {
                bi += added_blocks;
                ii = 0;
            } else {
                ii += callee.blocks[0].insts.len();
            }
        }

        if !pending_subst.is_empty() {
            apply_pending_substs(&mut caller, &mut pending_subst);
        }

        if inlines_this_fn > 0 {
            opt_promote_single_def_slots_fn(&mut caller);
            opt_slot_copy_prop_fn(&mut caller);
            opt_const_fold_fn(&mut caller);
            opt_dead_slot_stores_fn(&mut caller);
        }

        let new_meta = (
            fn_inst_count(&caller),
            fn_has_loop(&caller),
            fn_has_call(&caller),
            meta_ro[fi].3,
        );
        (fi, caller, inlines_this_fn, new_meta, inlined_map, kept_map, inlined_slot_names)
    };

    let mk_placeholder = || SsaFn {
        name: String::new(),
        export_name: None,
        params: Vec::new(),
        ret: SsaTy::Void,
        slots: Vec::new(),
        inline_hint: InlineHint::Default,
        c_abi: None,
        blocks: Vec::new(),
        next_val: 0,
    };

    let threads = if n_fns >= 24 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 12)
    } else {
        1
    };

    // Group acyclic bottom-up post-order into dependency waves where no function in a wave
    // calls another function in the same wave; fall back to sequential for any mutual-recursion cycle.
    let mut pos_in_order = vec![0usize; n_fns];
    for (pos, &fi) in order.iter().enumerate() {
        pos_in_order[fi] = pos;
    }
    let has_cycle = order
        .iter()
        .any(|&fi| adj[fi].iter().any(|&ci| pos_in_order[ci] > pos_in_order[fi]));

    if threads <= 1 || has_cycle {
        for &fi in &order {
            let caller = std::mem::replace(&mut prog.funcs[fi], mk_placeholder());
            let (fi, caller, inlined_n, new_meta, inlined_map, kept_map, inlined_slot_names) =
                inline_one(fi, caller, meta[fi].0, &prog.funcs, &meta, &prog.fn_reports);
            total_inlined += inlined_n;
            if let Some(rep) = prog.fn_reports.get_mut(&caller.name) {
                rep.inlined_callees = inlined_map;
                rep.kept_calls = kept_map;
                for (sidx, sname) in inlined_slot_names {
                    rep.slot_names.entry(sidx).or_insert(sname);
                }
            }
            meta[fi] = new_meta;
            prog.funcs[fi] = caller;
        }
    } else {
        let mut wave_of = vec![0usize; n_fns];
        let mut max_wave = 0usize;
        for &fi in &order {
            let w = adj[fi]
                .iter()
                .map(|&ci| wave_of[ci] + 1)
                .max()
                .unwrap_or(0);
            wave_of[fi] = w;
            if w > max_wave {
                max_wave = w;
            }
        }
        let mut waves: Vec<Vec<usize>> = vec![Vec::new(); max_wave + 1];
        for &fi in &order {
            waves[wave_of[fi]].push(fi);
        }

        for wave in waves {
            if wave.len() < 16 {
                for fi in wave {
                    let caller = std::mem::replace(&mut prog.funcs[fi], mk_placeholder());
                    let (fi, caller, inlined_n, new_meta, inlined_map, kept_map, inlined_slot_names) =
                        inline_one(fi, caller, meta[fi].0, &prog.funcs, &meta, &prog.fn_reports);
                    total_inlined += inlined_n;
                    if let Some(rep) = prog.fn_reports.get_mut(&caller.name) {
                        rep.inlined_callees = inlined_map;
                        rep.kept_calls = kept_map;
                        for (sidx, sname) in inlined_slot_names {
                            rep.slot_names.entry(sidx).or_insert(sname);
                        }
                    }
                    meta[fi] = new_meta;
                    prog.funcs[fi] = caller;
                }
            } else {
                let mut taken: Vec<(usize, SsaFn, usize)> = Vec::with_capacity(wave.len());
                for fi in wave {
                    let caller = std::mem::replace(&mut prog.funcs[fi], mk_placeholder());
                    taken.push((fi, caller, meta[fi].0));
                }
                let funcs_ro = &prog.funcs;
                let meta_ro = &meta;
                let reports_ro = &prog.fn_reports;
                let inline_one_ref = &inline_one;
                let chunk_size = taken.len().div_ceil(threads);
                let mut buckets: Vec<Vec<(usize, SsaFn, usize)>> = Vec::with_capacity(threads);
                let mut it = taken.into_iter();
                loop {
                    let b: Vec<_> = it.by_ref().take(chunk_size).collect();
                    if b.is_empty() {
                        break;
                    }
                    buckets.push(b);
                }
                let results: Vec<Vec<_>> = std::thread::scope(|s| {
                    let handles: Vec<_> = buckets
                        .into_iter()
                        .map(|bucket| {
                            s.spawn(move || {
                                let mut out = Vec::with_capacity(bucket.len());
                                for (fi, caller, sz) in bucket {
                                    out.push(inline_one_ref(
                                        fi, caller, sz, funcs_ro, meta_ro, reports_ro,
                                    ));
                                }
                                out
                            })
                        })
                        .collect();
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                for batch in results {
                    for (fi, caller, inlined_n, new_meta, inlined_map, kept_map, inlined_slot_names) in batch {
                        total_inlined += inlined_n;
                        if let Some(rep) = prog.fn_reports.get_mut(&caller.name) {
                            rep.inlined_callees = inlined_map;
                            rep.kept_calls = kept_map;
                            for (sidx, sname) in inlined_slot_names {
                                rep.slot_names.entry(sidx).or_insert(sname);
                            }
                        }
                        meta[fi] = new_meta;
                        prog.funcs[fi] = caller;
                    }
                }
            }
        }
    }

    total_inlined
}

pub(super) fn apply_pending_substs(f: &mut SsaFn, pending: &mut Vec<(ValId, ValId)>) {
    if pending.is_empty() {
        return;
    }
    let mut map: Vec<ValId> = (0..f.next_val).map(ValId).collect();
    for &(from, to) in pending.iter() {
        if (from.0 as usize) < map.len() {
            map[from.0 as usize] = to;
        }
    }
    // Resolve chains
    for i in 0..map.len() {
        let mut cur = map[i];
        for _ in 0..16 {
            let next = map[cur.0 as usize];
            if next == cur {
                break;
            }
            cur = next;
        }
        map[i] = cur;
    }
    for blk in &mut f.blocks {
        for inst in &mut blk.insts {
            remap_vals_in_inst_vec(inst, &map);
        }
        remap_vals_in_term_vec(&mut blk.term, &map);
    }
    pending.clear();
}

pub(super) fn remap_vals_in_inst_vec(inst: &mut SsaInst, map: &[ValId]) {
    let sub = |v: &mut ValId| {
        if let Some(&to) = map.get(v.0 as usize) {
            *v = to;
        }
    };
    match inst {
        SsaInst::ConstI64 { .. }
        | SsaInst::ConstF32 { .. }
        | SsaInst::ConstF64 { .. }
        | SsaInst::StrPtr { .. }
        | SsaInst::FnAddr { .. }
        | SsaInst::Alloca { .. }
        | SsaInst::SlotLoad { .. }
        | SsaInst::ClockNowNs { .. }
        | SsaInst::ArgvPath { .. }
        | SsaInst::ArgvThreads { .. } => {}
        SsaInst::Alloc { size, .. } => sub(size),
        SsaInst::AllocZero { count, elem_size, .. } => {
            sub(count);
            sub(elem_size);
        }
        SsaInst::MemCopy { dst_ptr, src_ptr, bytes } => {
            sub(dst_ptr);
            sub(src_ptr);
            sub(bytes);
        }
        SsaInst::MemSet { dst_ptr, byte_val, bytes } => {
            sub(dst_ptr);
            sub(byte_val);
            sub(bytes);
        }
        SsaInst::Free { ptr } => sub(ptr),
        SsaInst::BinOp { lhs, rhs, .. }
        | SsaInst::FBinOp { lhs, rhs, .. }
        | SsaInst::FCmp { lhs, rhs, .. }
        | SsaInst::VecBinOp { lhs, rhs, .. }
        | SsaInst::VecShrS { val: lhs, shift: rhs, .. }
        | SsaInst::VecPackU8Sat { lo: lhs, hi: rhs, .. }
        | SsaInst::SimdSwizzle16 { val: lhs, idx: rhs, .. }
        | SsaInst::SimdAlignr16 { hi: lhs, lo: rhs, .. }
        | SsaInst::AtomicStore { ptr: lhs, val: rhs, .. }
        | SsaInst::AtomicFetchAdd { ptr: lhs, val: rhs, .. }
        | SsaInst::AtomicFetchSub { ptr: lhs, val: rhs, .. }
        | SsaInst::AtomicSwap { ptr: lhs, val: rhs, .. } => {
            sub(lhs);
            sub(rhs);
        }
        SsaInst::AtomicLoad { ptr, .. } => sub(ptr),
        SsaInst::AtomicCas { ptr, expected, desired, .. } => {
            sub(ptr);
            sub(expected);
            sub(desired);
        }
        SsaInst::Not { val, .. }
        | SsaInst::FUnary { val, .. }
        | SsaInst::FCast { val, .. }
        | SsaInst::VecSplat { val, .. }
        | SsaInst::VecHsum { val, .. } => sub(val),
        SsaInst::Select { cond, if_true, if_false, .. }
        | SsaInst::FSelect { cond, if_true, if_false, .. } => {
            sub(cond);
            sub(if_true);
            sub(if_false);
        }
        SsaInst::FMadd { a, b, c, .. } => {
            sub(a);
            sub(b);
            sub(c);
        }
        SsaInst::VecFma { acc, a, b, .. } => {
            sub(acc);
            sub(a);
            sub(b);
        }
        SsaInst::SlotStore { val, .. } => sub(val),
        SsaInst::MemLoadU8 { ptr, idx, .. }
        | SsaInst::MemLoadU16 { ptr, idx, .. }
        | SsaInst::MemLoadU32 { ptr, idx, .. }
        | SsaInst::MemLoadU64 { ptr, idx, .. }
        | SsaInst::MemLoadF32 { ptr, idx, .. }
        | SsaInst::MemLoadF64 { ptr, idx, .. }
        | SsaInst::SimdLoad16 { ptr, idx, .. }
        | SsaInst::VecLoad { ptr, idx, .. } => {
            sub(ptr);
            sub(idx);
        }
        SsaInst::MemStoreU8 { ptr, idx, val }
        | SsaInst::MemStoreU16 { ptr, idx, val }
        | SsaInst::MemStoreU32 { ptr, idx, val }
        | SsaInst::MemStoreU64 { ptr, idx, val }
        | SsaInst::MemStoreF32 { ptr, idx, val }
        | SsaInst::MemStoreF64 { ptr, idx, val }
        | SsaInst::VecStore { ptr, idx, val, .. } => {
            sub(ptr);
            sub(idx);
            sub(val);
        }
        SsaInst::SimdSplatU8 { byte, .. } => sub(byte),
        SsaInst::SimdEq16 { a, b, .. }
        | SsaInst::VecCountEq { a, b, .. }
        | SsaInst::VecEqMask { a, b, .. } => {
            sub(a);
            sub(b);
        }
        SsaInst::SimdCountMask16 { mask, .. } => sub(mask),
        SsaInst::SimdAnyNonzero16 { val, .. }
        | SsaInst::VecMoveMask { val, .. }
        | SsaInst::VecAnyNonzero { val, .. }
        | SsaInst::Ctz64 { val, .. } => sub(val),
        SsaInst::CpuFeature { .. } => {}
        SsaInst::Call { args, .. } => {
            for a in args {
                sub(a);
            }
        }
        SsaInst::CallIndirect { fn_ptr, args, .. } => {
            sub(fn_ptr);
            for a in args {
                sub(a);
            }
        }
        SsaInst::CallC { args, ret_ptr, .. } => {
            for a in args {
                sub(a);
            }
            if let Some(rp) = ret_ptr {
                sub(rp);
            }
        }
        SsaInst::CallIndirectC { fn_ptr, args, ret_ptr, .. } => {
            sub(fn_ptr);
            for a in args {
                sub(a);
            }
            if let Some(rp) = ret_ptr {
                sub(rp);
            }
        }
        SsaInst::TargetOs { .. } => {}
        SsaInst::Check { cond, .. } => sub(cond),
        SsaInst::PrintU64 { val }
        | SsaInst::PrintF64 { val }
        | SsaInst::SpawnThread { env_ptr: val, .. }
        | SsaInst::JoinThread { tid: val } => sub(val),
        SsaInst::PrintStr { ptr, len } => {
            sub(ptr);
            sub(len);
        }
        SsaInst::MmapFile { out_pair_ptr, path_ptr } => {
            sub(out_pair_ptr);
            sub(path_ptr);
        }
        SsaInst::RunSliceJobs { jobs_ptr, count, .. } => {
            sub(jobs_ptr);
            sub(count);
        }
    }
}

pub(super) fn remap_vals_in_term_vec(term: &mut Terminator, map: &[ValId]) {
    let sub = |v: &mut ValId| {
        if let Some(&to) = map.get(v.0 as usize) {
            *v = to;
        }
    };
    match term {
        Terminator::Jump { args, .. } => {
            for a in args {
                sub(a);
            }
        }
        Terminator::Branch { cond, then_args, else_args, .. } => {
            sub(cond);
            for a in then_args {
                sub(a);
            }
            for a in else_args {
                sub(a);
            }
        }
        Terminator::Return(Some(v)) => sub(v),
        Terminator::Return(None) => {}
    }
}

pub(super) fn opt_const_fold_fn(f: &mut SsaFn) -> usize {
    let mut folded = 0usize;
    let mut consts: Vec<Option<u64>> = vec![None; f.next_val as usize];
    for blk in &mut f.blocks {
        let mut new_insts = Vec::with_capacity(blk.insts.len());
        for inst in blk.insts.drain(..) {
            match inst {
                SsaInst::ConstI64 { dst, val } => {
                    let di = dst.0 as usize;
                    if di >= consts.len() {
                        consts.resize(di + 1, None);
                    }
                    consts[di] = Some(val);
                    new_insts.push(SsaInst::ConstI64 { dst, val });
                }
                SsaInst::BinOp { dst, op, lhs, rhs } => {
                    let lc = consts.get(lhs.0 as usize).copied().flatten();
                    let rc = consts.get(rhs.0 as usize).copied().flatten();
                    if let (Some(a), Some(b)) = (lc, rc) {
                        let res = match op {
                            SsaBinOp::Add => Some(a.wrapping_add(b)),
                            SsaBinOp::Sub => Some(a.wrapping_sub(b)),
                            SsaBinOp::Mul => Some(a.wrapping_mul(b)),
                            SsaBinOp::UMulHi => Some((((a as u128) * (b as u128)) >> 64) as u64),
                            SsaBinOp::UDiv if b != 0 => Some(a / b),
                            SsaBinOp::URem if b != 0 => Some(a % b),
                            SsaBinOp::SDiv if b != 0 && !(a as i64 == i64::MIN && b as i64 == -1) => {
                                Some(((a as i64) / (b as i64)) as u64)
                            }
                            SsaBinOp::SRem if b != 0 && !(a as i64 == i64::MIN && b as i64 == -1) => {
                                Some(((a as i64) % (b as i64)) as u64)
                            }
                            SsaBinOp::BitAnd => Some(a & b),
                            SsaBinOp::BitOr => Some(a | b),
                            SsaBinOp::BitXor => Some(a ^ b),
                            SsaBinOp::Shl => Some(a.wrapping_shl(b as u32)),
                            SsaBinOp::Shr => Some(a.wrapping_shr(b as u32)),
                            SsaBinOp::AShr => Some(((a as i64).wrapping_shr(b as u32)) as u64),
                            SsaBinOp::Eq => Some(u64::from(a == b)),
                            SsaBinOp::Ne => Some(u64::from(a != b)),
                            SsaBinOp::Lt => Some(u64::from(a < b)),
                            SsaBinOp::Le => Some(u64::from(a <= b)),
                            SsaBinOp::Gt => Some(u64::from(a > b)),
                            SsaBinOp::Ge => Some(u64::from(a >= b)),
                            SsaBinOp::SLt => Some(u64::from((a as i64) < (b as i64))),
                            SsaBinOp::SLe => Some(u64::from((a as i64) <= (b as i64))),
                            SsaBinOp::SGt => Some(u64::from((a as i64) > (b as i64))),
                            SsaBinOp::SGe => Some(u64::from((a as i64) >= (b as i64))),
                            _ => None,
                        };
                        if let Some(val) = res {
                            let di = dst.0 as usize;
                            if di >= consts.len() {
                                consts.resize(di + 1, None);
                            }
                            consts[di] = Some(val);
                            new_insts.push(SsaInst::ConstI64 { dst, val });
                            folded += 1;
                            continue;
                        }
                    }
                    if let Some(b) = rc {
                        if op == SsaBinOp::Mul && b > 1 && b.is_power_of_two() {
                            let shift_v = ValId(f.next_val);
                            f.next_val += 1;
                            let sh = b.trailing_zeros() as u64;
                            consts.push(Some(sh));
                            new_insts.push(SsaInst::ConstI64 { dst: shift_v, val: sh });
                            new_insts.push(SsaInst::BinOp {
                                dst,
                                op: SsaBinOp::Shl,
                                lhs,
                                rhs: shift_v,
                            });
                            folded += 1;
                            continue;
                        }
                        if op == SsaBinOp::UDiv && b > 1 && b.is_power_of_two() {
                            let shift_v = ValId(f.next_val);
                            f.next_val += 1;
                            let sh = b.trailing_zeros() as u64;
                            consts.push(Some(sh));
                            new_insts.push(SsaInst::ConstI64 { dst: shift_v, val: sh });
                            new_insts.push(SsaInst::BinOp {
                                dst,
                                op: SsaBinOp::Shr,
                                lhs,
                                rhs: shift_v,
                            });
                            folded += 1;
                            continue;
                        }
                        if op == SsaBinOp::URem && b > 1 && b.is_power_of_two() {
                            let mask_v = ValId(f.next_val);
                            f.next_val += 1;
                            let mask = b - 1;
                            consts.push(Some(mask));
                            new_insts.push(SsaInst::ConstI64 { dst: mask_v, val: mask });
                            new_insts.push(SsaInst::BinOp {
                                dst,
                                op: SsaBinOp::BitAnd,
                                lhs,
                                rhs: mask_v,
                            });
                            folded += 1;
                            continue;
                        }
                    }
                    if let Some(a) = lc {
                        if op == SsaBinOp::Mul && a > 1 && a.is_power_of_two() {
                            let shift_v = ValId(f.next_val);
                            f.next_val += 1;
                            let sh = a.trailing_zeros() as u64;
                            consts.push(Some(sh));
                            new_insts.push(SsaInst::ConstI64 { dst: shift_v, val: sh });
                            new_insts.push(SsaInst::BinOp {
                                dst,
                                op: SsaBinOp::Shl,
                                lhs: rhs,
                                rhs: shift_v,
                            });
                            folded += 1;
                            continue;
                        }
                    }
                    new_insts.push(SsaInst::BinOp { dst, op, lhs, rhs });
                }
                other => new_insts.push(other),
            }
        }
        blk.insts = new_insts;
    }
    folded
}

pub(super) fn opt_dead_slot_stores_fn(f: &mut SsaFn) -> usize {
    let mut loaded = vec![false; f.slots.len()];
    for blk in &f.blocks {
        for inst in &blk.insts {
            if let SsaInst::SlotLoad { slot, .. } = inst {
                loaded[slot.0 as usize] = true;
            }
        }
    }
    let mut removed = 0usize;
    for blk in &mut f.blocks {
        let before = blk.insts.len();
        blk.insts.retain(|inst| match inst {
            SsaInst::SlotStore { slot, .. } => loaded[slot.0 as usize],
            _ => true,
        });
        removed += before - blk.insts.len();
    }
    removed
}

pub(super) fn opt_slot_copy_prop_fn(f: &mut SsaFn) -> usize {
    let mut total = 0usize;
    loop {
        let mut store_count = vec![0usize; f.slots.len()];
        let mut sole_store: Vec<Option<ValId>> = vec![None; f.slots.len()];
        let mut load_src: Vec<Option<SlotId>> = vec![None; f.next_val as usize];

        for blk in &f.blocks {
            for inst in &blk.insts {
                match inst {
                    SsaInst::SlotStore { slot, val } => {
                        let idx = slot.0 as usize;
                        store_count[idx] += 1;
                        sole_store[idx] = Some(*val);
                    }
                    SsaInst::SlotLoad { dst, slot, .. } => {
                        if let Some(s) = load_src.get_mut(dst.0 as usize) {
                            *s = Some(*slot);
                        }
                    }
                    _ => {}
                }
            }
        }

        let mut remap: Vec<Option<SlotId>> = vec![None; f.slots.len()];
        let mut any = false;
        for (si, &cnt) in store_count.iter().enumerate() {
            if cnt != 1 {
                continue;
            }
            let Some(v) = sole_store[si] else { continue };
            let Some(src_slot) = load_src.get(v.0 as usize).copied().flatten() else { continue };
            if src_slot.0 as usize != si
                && store_count[src_slot.0 as usize] == 1
                && f.slots[si] == f.slots[src_slot.0 as usize]
            {
                remap[si] = Some(src_slot);
                any = true;
            }
        }
        if !any {
            break;
        }
        let resolve = |mut s: SlotId| -> SlotId {
            for _ in 0..16 {
                if let Some(next) = remap[s.0 as usize] {
                    s = next;
                } else {
                    break;
                }
            }
            s
        };
        let mut changed = 0usize;
        for blk in &mut f.blocks {
            let mut new_insts = Vec::with_capacity(blk.insts.len());
            for inst in blk.insts.drain(..) {
                match inst {
                    SsaInst::SlotStore { slot, .. } if remap[slot.0 as usize].is_some() => {
                        changed += 1;
                    }
                    SsaInst::SlotLoad { dst, slot, ty } if remap[slot.0 as usize].is_some() => {
                        new_insts.push(SsaInst::SlotLoad { dst, slot: resolve(slot), ty });
                        changed += 1;
                    }
                    other => new_insts.push(other),
                }
            }
            blk.insts = new_insts;
        }
        total += changed;
        if changed == 0 {
            break;
        }
    }
    total
}

pub(super) fn opt_promote_single_def_slots_fn(f: &mut SsaFn) -> usize {
    let mut total = 0usize;
    for _iter in 0..4 {
        let n_slots = f.slots.len();
        let n_vals = f.next_val as usize;
        let mut store_cnt = vec![0usize; n_slots];
        let mut sole_store: Vec<Option<(usize, usize, ValId)>> = vec![None; n_slots];
        let mut loads: Vec<Vec<(usize, usize, ValId)>> = vec![Vec::new(); n_slots];
        let mut consts: Vec<Option<u64>> = vec![None; n_vals];
        let mut entry_params = vec![false; n_vals];
        if !f.blocks.is_empty() {
            for &(v, _) in &f.blocks[0].params {
                if (v.0 as usize) < n_vals {
                    entry_params[v.0 as usize] = true;
                }
            }
        }
        let mut val_use_bb: Vec<Option<usize>> = vec![None; n_vals];
        let mut val_last_use: Vec<usize> = vec![0; n_vals];
        let mut blk_call_prefix: Vec<Vec<u32>> = Vec::with_capacity(f.blocks.len());

        for (bi, blk) in f.blocks.iter().enumerate() {
            let mut pref = Vec::with_capacity(blk.insts.len() + 1);
            let mut csum = 0u32;
            pref.push(0);
            for (ii, inst) in blk.insts.iter().enumerate() {
                if inst_is_call_like_ssa(inst) {
                    csum += 1;
                }
                pref.push(csum);
                match inst {
                    SsaInst::ConstI64 { dst, val } => {
                        if (dst.0 as usize) < n_vals {
                            consts[dst.0 as usize] = Some(*val);
                        }
                    }
                    SsaInst::SlotStore { slot, val } => {
                        let si = slot.0 as usize;
                        store_cnt[si] += 1;
                        sole_store[si] = Some((bi, ii, *val));
                    }
                    SsaInst::SlotLoad { dst, slot, .. } => {
                        loads[slot.0 as usize].push((bi, ii, *dst));
                    }
                    _ => {}
                }
                for u in inst.uses() {
                    let ui = u.0 as usize;
                    if ui < n_vals {
                        match val_use_bb[ui] {
                            None => {
                                val_use_bb[ui] = Some(bi);
                                val_last_use[ui] = ii;
                            }
                            Some(prev) if prev == bi => {
                                val_last_use[ui] = val_last_use[ui].max(ii);
                            }
                            _ => {
                                val_use_bb[ui] = Some(usize::MAX);
                            }
                        }
                    }
                }
            }
            for u in blk.term.uses() {
                let ui = u.0 as usize;
                if ui < n_vals {
                    match val_use_bb[ui] {
                        None => {
                            val_use_bb[ui] = Some(bi);
                            val_last_use[ui] = blk.insts.len();
                        }
                        Some(prev) if prev == bi => {
                            val_last_use[ui] = blk.insts.len();
                        }
                        _ => {
                            val_use_bb[ui] = Some(usize::MAX);
                        }
                    }
                }
            }
            blk_call_prefix.push(pref);
        }

        let mut changed = 0usize;
        for si in 0..n_slots {
            if store_cnt[si] != 1 || f.slots[si] == SsaTy::V128 || loads[si].is_empty() {
                continue;
            }
            let Some((_, _, sval)) = sole_store[si] else { continue };
            if let Some(cval) = consts.get(sval.0 as usize).copied().flatten() {
                for &(lbi, lii, ldst) in &loads[si] {
                    f.blocks[lbi].insts[lii] = SsaInst::ConstI64 { dst: ldst, val: cval };
                    changed += 1;
                }
            }
        }
        if changed > 0 {
            total += changed;
            continue;
        }

        let mut val_repl: Vec<ValId> = (0..n_vals as u32).map(ValId).collect();
        let mut dead_loads: Vec<Vec<bool>> =
            f.blocks.iter().map(|b| vec![false; b.insts.len()]).collect();
        for si in 0..n_slots {
            if store_cnt[si] != 1 || f.slots[si] == SsaTy::V128 || loads[si].is_empty() {
                continue;
            }
            let Some((sbi, sii, sval)) = sole_store[si] else { continue };
            if entry_params.get(sval.0 as usize).copied().unwrap_or(false) {
                continue;
            }
            let pref = &blk_call_prefix[sbi];
            let blen = f.blocks[sbi].insts.len();
            let mut safe = true;
            for &(lbi, lii, ldst) in &loads[si] {
                if lbi != sbi || lii <= sii || pref[lii] > pref[sii + 1] {
                    safe = false;
                    break;
                }
                let ui = ldst.0 as usize;
                match val_use_bb[ui] {
                    None => {}
                    Some(ubi) if ubi == sbi => {
                        let end_u = val_last_use[ui].min(blen);
                        if end_u > sii + 1 && pref[end_u] > pref[sii + 1] {
                            safe = false;
                            break;
                        }
                    }
                    _ => {
                        safe = false;
                        break;
                    }
                }
            }
            if !safe {
                continue;
            }
            for &(lbi, lii, ldst) in &loads[si] {
                val_repl[ldst.0 as usize] = sval;
                dead_loads[lbi][lii] = true;
                changed += 1;
            }
        }
        if changed == 0 {
            break;
        }
        for i in 0..n_vals {
            let mut cur = val_repl[i];
            for _ in 0..16 {
                let nx = val_repl[cur.0 as usize];
                if nx == cur {
                    break;
                }
                cur = nx;
            }
            val_repl[i] = cur;
        }
        for (bi, blk) in f.blocks.iter_mut().enumerate() {
            let mut new_insts = Vec::with_capacity(blk.insts.len());
            for (ii, mut inst) in blk.insts.drain(..).enumerate() {
                if dead_loads[bi][ii] {
                    continue;
                }
                remap_vals_in_inst_vec(&mut inst, &val_repl);
                new_insts.push(inst);
            }
            remap_vals_in_term_vec(&mut blk.term, &val_repl);
            blk.insts = new_insts;
        }
        total += changed;
    }
    total
}

pub(super) fn inst_is_call_like_ssa(inst: &SsaInst) -> bool {
    matches!(
        inst,
        SsaInst::Call { .. }
            | SsaInst::Alloc { .. }
            | SsaInst::AllocZero { .. }
            | SsaInst::MemCopy { .. }
            | SsaInst::MemSet { .. }
            | SsaInst::Free { .. }
            | SsaInst::PrintU64 { .. }
            | SsaInst::PrintF64 { .. }
            | SsaInst::PrintStr { .. }
            | SsaInst::ClockNowNs { .. }
            | SsaInst::ArgvThreads { .. }
            | SsaInst::MmapFile { .. }
            | SsaInst::RunSliceJobs { .. }
            | SsaInst::SpawnThread { .. }
            | SsaInst::JoinThread { .. }
            | SsaInst::AtomicLoad { .. }
            | SsaInst::AtomicStore { .. }
            | SsaInst::AtomicFetchAdd { .. }
            | SsaInst::AtomicFetchSub { .. }
            | SsaInst::AtomicSwap { .. }
            | SsaInst::AtomicCas { .. }
            | SsaInst::Check { .. }
    )
}

/// Returns number of new blocks inserted after `call_bi` (`0` for single-block fast path).
pub(super) fn inline_call_site_fast(
    caller: &mut SsaFn,
    call_bi: usize,
    call_ii: usize,
    callee: &SsaFn,
    callee_has_loop: bool,
    pending_subst: &mut Vec<(ValId, ValId)>,
) -> usize {
    let call_inst = caller.blocks[call_bi].insts[call_ii].clone();
    let SsaInst::Call { dst: call_dst, args: call_args, ret_ty: call_ret_ty, .. } = call_inst else {
        unreachable!()
    };

    // Fast path: single-block callee — zero block split, zero `ret_slot`, zero full-fn scan!
    if callee.blocks.len() == 1 {
        if let Terminator::Return(ret_opt) = &callee.blocks[0].term {
            let slot_base = caller.slots.len() as u32;
            caller.slots.extend_from_slice(&callee.slots);

            let mut vmap: Vec<ValId> = (0..callee.next_val).map(ValId).collect();
            for (&(p_val, _), &arg_val) in callee.blocks[0].params.iter().zip(call_args.iter()) {
                vmap[p_val.0 as usize] = arg_val;
            }
            // If `ret_opt` is defined by an instruction in `callee.blocks[0]` and `call_dst` is Some,
            // map that instruction's dst directly to `call_dst` -> ZERO substitution needed!
            let mut reused_call_dst = false;
            for inst in &callee.blocks[0].insts {
                if let Some((dv, _)) = inst.dst() {
                    if let (Some(cd), Some(rv)) = (call_dst, *ret_opt) {
                        if dv == rv && !reused_call_dst {
                            vmap[dv.0 as usize] = cd;
                            reused_call_dst = true;
                            continue;
                        }
                    }
                    let nv = ValId(caller.next_val);
                    caller.next_val += 1;
                    vmap[dv.0 as usize] = nv;
                }
            }

            let inlined_insts: Vec<SsaInst> = callee.blocks[0]
                .insts
                .iter()
                .map(|inst| remap_inst_vec(inst, &vmap, slot_base))
                .collect();
            caller.blocks[call_bi]
                .insts
                .splice(call_ii..=call_ii, inlined_insts);

            if let (Some(dst), Some(rv)) = (call_dst, *ret_opt) {
                if !reused_call_dst {
                    let mapped_rv = remap_val_vec(rv, &vmap);
                    pending_subst.push((dst, mapped_rv));
                }
            }
            return 0;
        }
    }

    // General multi-block callee path (flat `Vec<ValId>` remap, preserves WASM32 structured CFG)
    let slot_base = caller.slots.len() as u32;
    caller.slots.extend_from_slice(&callee.slots);
    let ret_slot = if call_dst.is_some() && call_ret_ty != SsaTy::Void {
        let sid = SlotId(caller.slots.len() as u32);
        caller.slots.push(call_ret_ty);
        Some(sid)
    } else {
        None
    };

    let mut vmap: Vec<ValId> = (0..callee.next_val).map(ValId).collect();
    for (&(p_val, _), &arg_val) in callee.blocks[0].params.iter().zip(call_args.iter()) {
        vmap[p_val.0 as usize] = arg_val;
    }
    for (cbi, cblk) in callee.blocks.iter().enumerate() {
        if cbi > 0 {
            for &(pv, _) in &cblk.params {
                let nv = ValId(caller.next_val);
                caller.next_val += 1;
                vmap[pv.0 as usize] = nv;
            }
        }
        for inst in &cblk.insts {
            if let Some((dv, _)) = inst.dst() {
                let nv = ValId(caller.next_val);
                caller.next_val += 1;
                vmap[dv.0 as usize] = nv;
            }
        }
    }

    let n_callee = callee.blocks.len();
    let return_count = callee
        .blocks
        .iter()
        .filter(|b| matches!(b.term, Terminator::Return(_)))
        .count();
    let need_wrapper = return_count > 1 || callee_has_loop || n_callee > 1;
    let wrapper_slots = usize::from(need_wrapper);
    let delta = wrapper_slots + n_callee + 1;
    let wrapper_bb_id = BlockId((call_bi + 1) as u32);
    let callee_base = call_bi + 1 + wrapper_slots;
    let cont_bb_id = BlockId((callee_base + n_callee) as u32);

    for blk in &mut caller.blocks {
        blk.id = remap_block_id(blk.id, call_bi, delta);
        remap_term_blocks(&mut blk.term, call_bi, delta);
        if let Some(ex) = blk.inline_exit {
            blk.inline_exit = Some(remap_block_id(ex, call_bi, delta));
        }
    }

    let orig_term = caller.blocks[call_bi].term.clone();
    let suffix_insts: Vec<SsaInst> = caller.blocks[call_bi].insts.drain((call_ii + 1)..).collect();
    caller.blocks[call_bi].insts.pop(); // remove the Call itself
    caller.blocks[call_bi].term = Terminator::Jump {
        target: BlockId((call_bi + 1) as u32),
        args: Vec::new(),
    };

    let mut cont_insts = Vec::with_capacity(suffix_insts.len() + 1);
    if let (Some(dst), Some(rslot)) = (call_dst, ret_slot) {
        cont_insts.push(SsaInst::SlotLoad {
            dst,
            slot: rslot,
            ty: call_ret_ty,
        });
    }
    cont_insts.extend(suffix_insts);
    let cont_bb = SsaBlock {
        id: cont_bb_id,
        params: Vec::new(),
        insts: cont_insts,
        term: orig_term,
        is_loop_header: false,
        inline_exit: None,
    };

    // 6. Build spliced blocks: [optional wrapper] + remapped callee blocks + cont_bb
    let mut spliced: Vec<SsaBlock> = Vec::with_capacity(delta);
    if need_wrapper {
        spliced.push(SsaBlock {
            id: wrapper_bb_id,
            params: Vec::new(),
            insts: Vec::new(),
            term: Terminator::Jump {
                target: BlockId(callee_base as u32),
                args: Vec::new(),
            },
            is_loop_header: false,
            inline_exit: Some(cont_bb_id),
        });
    }

    for (cbi, cblk) in callee.blocks.iter().enumerate() {
        let new_id = BlockId((callee_base + cbi) as u32);
        let new_params = if cbi == 0 {
            Vec::new()
        } else {
            cblk.params.iter().map(|&(v, ty)| (remap_val_vec(v, &vmap), ty)).collect()
        };
        let mut new_insts: Vec<SsaInst> = cblk
            .insts
            .iter()
            .map(|inst| remap_inst_vec(inst, &vmap, slot_base))
            .collect();
        let new_term = match &cblk.term {
            Terminator::Jump { target, args } => Terminator::Jump {
                target: BlockId((callee_base + target.0 as usize) as u32),
                args: args.iter().map(|v| remap_val_vec(*v, &vmap)).collect(),
            },
            Terminator::Branch { cond, then_bb, then_args, else_bb, else_args } => {
                Terminator::Branch {
                    cond: remap_val_vec(*cond, &vmap),
                    then_bb: BlockId((callee_base + then_bb.0 as usize) as u32),
                    then_args: then_args.iter().map(|v| remap_val_vec(*v, &vmap)).collect(),
                    else_bb: BlockId((callee_base + else_bb.0 as usize) as u32),
                    else_args: else_args.iter().map(|v| remap_val_vec(*v, &vmap)).collect(),
                }
            }
            Terminator::Return(opt) => {
                if let (Some(v), Some(rslot)) = (opt, ret_slot) {
                    new_insts.push(SsaInst::SlotStore {
                        slot: rslot,
                        val: remap_val_vec(*v, &vmap),
                    });
                }
                Terminator::Jump {
                    target: cont_bb_id,
                    args: Vec::new(),
                }
            }
        };
        let new_inline_exit = cblk
            .inline_exit
            .map(|ex| BlockId((callee_base + ex.0 as usize) as u32));
        spliced.push(SsaBlock {
            id: new_id,
            params: new_params,
            insts: new_insts,
            term: new_term,
            is_loop_header: cblk.is_loop_header,
            inline_exit: new_inline_exit,
        });
    }
    spliced.push(cont_bb);

    // 7. Splice into `caller.blocks` right after `call_bi`
    caller.blocks.splice((call_bi + 1)..(call_bi + 1), spliced);
    delta
}

/// Scalar Replacement of Aggregates (SROA) for non-escaping stack `Alloca` structs
/// (such as inlined `sret` returns like `JsonU64 { val, next_pos, ok }`).
/// Replaces constant-indexed integer loads and stores into non-escaping allocas with
/// scalar `SlotId`s so ARM64 keeps them in registers and WASM32 keeps them in locals.
/// Each place in memory must always be used with the same size.
pub(super) fn opt_sroa(prog: &mut SsaProgram) -> usize {
    prog.funcs.iter_mut().map(opt_sroa_fn).sum()
}

/// For a load or a store of an integer: the address, the index and the size in bytes.
fn int_mem_access(inst: &SsaInst) -> Option<(ValId, ValId, u32)> {
    match *inst {
        SsaInst::MemLoadU8 { ptr, idx, .. } | SsaInst::MemStoreU8 { ptr, idx, .. } => Some((ptr, idx, 1)),
        SsaInst::MemLoadU16 { ptr, idx, .. } | SsaInst::MemStoreU16 { ptr, idx, .. } => Some((ptr, idx, 2)),
        SsaInst::MemLoadU32 { ptr, idx, .. } | SsaInst::MemStoreU32 { ptr, idx, .. } => Some((ptr, idx, 4)),
        SsaInst::MemLoadU64 { ptr, idx, .. } | SsaInst::MemStoreU64 { ptr, idx, .. } => Some((ptr, idx, 8)),
        _ => None,
    }
}

pub(super) fn opt_sroa_fn(f: &mut SsaFn) -> usize {
    let mut replaced = 0usize;
    {
        let n_vals = f.next_val as usize;
        let n_slots = f.slots.len();
        let mut consts: Vec<Option<u64>> = vec![None; n_vals];
        let mut allocas: Vec<(ValId, u32)> = Vec::new();
        let mut slot_store_vals: Vec<Vec<ValId>> = vec![Vec::new(); n_slots];
        let mut slot_load_dsts: Vec<Vec<ValId>> = vec![Vec::new(); n_slots];
        let mut val_uses_locs: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_vals];
        let mut val_in_term = vec![false; n_vals];

        for (bi, blk) in f.blocks.iter().enumerate() {
            for (ii, inst) in blk.insts.iter().enumerate() {
                match inst {
                    SsaInst::ConstI64 { dst, val } => {
                        consts[dst.0 as usize] = Some(*val);
                    }
                    SsaInst::Alloca { dst, bytes }
                        if *bytes > 0 && *bytes <= 64 && *bytes % 8 == 0 =>
                    {
                        allocas.push((*dst, *bytes));
                    }
                    SsaInst::SlotStore { slot, val } => {
                        slot_store_vals[slot.0 as usize].push(*val);
                    }
                    SsaInst::SlotLoad { dst, slot, .. } => {
                        slot_load_dsts[slot.0 as usize].push(*dst);
                    }
                    _ => {}
                }
                for u in inst.uses() {
                    val_uses_locs[u.0 as usize].push((bi, ii));
                }
            }
            for u in blk.term.uses() {
                val_in_term[u.0 as usize] = true;
            }
        }
        if allocas.is_empty() {
            return 0;
        }

        // Batch all safe allocas for this function so we rewrite `f.blocks` at most ONCE per function!
        let mut remove_alloca_val = vec![false; n_vals];
        let mut remove_alias_slot = vec![false; n_slots];
        let mut val_to_field_slots: Vec<Option<usize>> = vec![None; n_vals];
        let mut all_field_slots: Vec<Vec<(u32, SlotId)>> = Vec::new();

        for (alloca_val, bytes) in allocas {
            let mut alias_vals: Vec<ValId> = vec![alloca_val];
            let mut is_alias_val = vec![false; n_vals];
            is_alias_val[alloca_val.0 as usize] = true;
            let mut alias_slots: Vec<SlotId> = Vec::new();
            let mut is_alias_slot = vec![false; n_slots];

            // O(local uses) fixed-point: walk only uses of newly discovered `alias_vals`!
            let mut cursor = 0usize;
            while cursor < alias_vals.len() {
                let v = alias_vals[cursor];
                cursor += 1;
                for &(bi, ii) in &val_uses_locs[v.0 as usize] {
                    if let SsaInst::SlotStore { slot, .. } = f.blocks[bi].insts[ii] {
                        let si = slot.0 as usize;
                        if !is_alias_slot[si]
                            && !slot_store_vals[si].is_empty()
                            && slot_store_vals[si].iter().all(|sv| is_alias_val[sv.0 as usize])
                        {
                            is_alias_slot[si] = true;
                            alias_slots.push(slot);
                            for &ld in &slot_load_dsts[si] {
                                if !is_alias_val[ld.0 as usize] {
                                    is_alias_val[ld.0 as usize] = true;
                                    alias_vals.push(ld);
                                }
                            }
                        }
                    }
                }
            }

            // O(local uses) escape check: inspect ONLY instructions using `alias_vals`!
            let mut safe = true;
            let mut places: Vec<(u32, u32)> = Vec::new();
            'check: for &av in &alias_vals {
                if val_in_term[av.0 as usize] {
                    safe = false;
                    break;
                }
                for &(bi, ii) in &val_uses_locs[av.0 as usize] {
                    match &f.blocks[bi].insts[ii] {
                        SsaInst::SlotStore { slot, val }
                            if is_alias_slot[slot.0 as usize] && is_alias_val[val.0 as usize] => {}
                        inst => {
                            let access = int_mem_access(inst).and_then(|(ptr, idx, size)| {
                                let stored = match inst {
                                    SsaInst::MemStoreU8 { val, .. }
                                    | SsaInst::MemStoreU16 { val, .. }
                                    | SsaInst::MemStoreU32 { val, .. }
                                    | SsaInst::MemStoreU64 { val, .. } => Some(*val),
                                    _ => None,
                                };
                                if !is_alias_val[ptr.0 as usize]
                                    || is_alias_val[idx.0 as usize]
                                    || stored.is_some_and(|v| is_alias_val[v.0 as usize])
                                {
                                    return None;
                                }
                                let off = consts[idx.0 as usize]?.checked_mul(size as u64)?;
                                (off + size as u64 <= bytes as u64).then_some((off as u32, size))
                            });
                            let Some((off, size)) = access else {
                                safe = false;
                                break 'check;
                            };
                            let clash = |&(o, s): &(u32, u32)| {
                                (o, s) != (off, size) && o < off + size && off < o + s
                            };
                            if places.iter().any(clash) {
                                safe = false;
                                break 'check;
                            }
                            if !places.contains(&(off, size)) {
                                places.push((off, size));
                            }
                        }
                    }
                }
            }
            if !safe {
                continue;
            }

            let group_id = all_field_slots.len();
            let mut field_slots = Vec::with_capacity(places.len());
            for (off, _) in places {
                let sid = SlotId(f.slots.len() as u32);
                f.slots.push(SsaTy::I64);
                field_slots.push((off, sid));
            }
            all_field_slots.push(field_slots);
            remove_alloca_val[alloca_val.0 as usize] = true;
            for s in alias_slots {
                remove_alias_slot[s.0 as usize] = true;
            }
            for av in alias_vals {
                val_to_field_slots[av.0 as usize] = Some(group_id);
            }
            replaced += 1;
        }

        if all_field_slots.is_empty() {
            return 0;
        }
        // The size in bytes of values that come from a small load, and 0 for all others.
        let mut narrow = vec![0u32; n_vals];
        for blk in &f.blocks {
            for inst in &blk.insts {
                match inst {
                    SsaInst::MemLoadU8 { dst, .. } => narrow[dst.0 as usize] = 1,
                    SsaInst::MemLoadU16 { dst, .. } => narrow[dst.0 as usize] = 2,
                    SsaInst::MemLoadU32 { dst, .. } => narrow[dst.0 as usize] = 4,
                    _ => {}
                }
            }
        }
        for blk in &mut f.blocks {
            let mut new_insts = Vec::with_capacity(blk.insts.len());
            for inst in blk.insts.drain(..) {
                match inst {
                    SsaInst::Alloca { dst, .. } if remove_alloca_val[dst.0 as usize] => {}
                    SsaInst::SlotStore { slot, .. }
                        if (slot.0 as usize) < n_slots && remove_alias_slot[slot.0 as usize] => {}
                    SsaInst::SlotLoad { slot, .. }
                        if (slot.0 as usize) < n_slots && remove_alias_slot[slot.0 as usize] => {}
                    other => {
                        let place = int_mem_access(&other).and_then(|(ptr, idx, size)| {
                            let gid = val_to_field_slots[ptr.0 as usize]?;
                            let off = consts[idx.0 as usize].unwrap() as u32 * size;
                            let (_, slot) = all_field_slots[gid].iter().find(|(o, _)| *o == off)?;
                            Some((*slot, size))
                        });
                        let Some((slot, size)) = place else {
                            new_insts.push(other);
                            continue;
                        };
                        match other {
                            SsaInst::MemLoadU8 { dst, .. }
                            | SsaInst::MemLoadU16 { dst, .. }
                            | SsaInst::MemLoadU32 { dst, .. }
                            | SsaInst::MemLoadU64 { dst, .. } => {
                                new_insts.push(SsaInst::SlotLoad { dst, slot, ty: SsaTy::I64 });
                            }
                            SsaInst::MemStoreU8 { val, .. }
                            | SsaInst::MemStoreU16 { val, .. }
                            | SsaInst::MemStoreU32 { val, .. }
                            | SsaInst::MemStoreU64 { val, .. } => {
                                // Memory keeps only the low bytes of the value. So must the slot.
                                let mut kept = val;
                                if size < 8 && !(1..=size).contains(&narrow[val.0 as usize]) {
                                    let mask = ValId(f.next_val);
                                    kept = ValId(f.next_val + 1);
                                    f.next_val += 2;
                                    new_insts.push(SsaInst::ConstI64 {
                                        dst: mask,
                                        val: (1u64 << (size * 8)) - 1,
                                    });
                                    new_insts.push(SsaInst::BinOp {
                                        dst: kept,
                                        op: SsaBinOp::BitAnd,
                                        lhs: val,
                                        rhs: mask,
                                    });
                                }
                                new_insts.push(SsaInst::SlotStore { slot, val: kept });
                            }
                            _ => unreachable!(),
                        }
                    }
                }
            }
            blk.insts = new_insts;
        }
    }
    replaced
}

/// Propagates immutable single-definition `SlotId` copies introduced by function inlining
/// (e.g., `callee_xs_ptr = caller_buf_ptr`), eliminating duplicate slots and reducing register pressure.
pub(super) fn opt_slot_copy_prop(prog: &mut SsaProgram) -> usize {
    prog.funcs.iter_mut().map(opt_slot_copy_prop_fn).sum()
}

/// Fused parallel per-function optimization pipeline (`opt_sroa` -> `opt_slot_copy_prop` ->
/// `opt_const_fold` -> `opt_dead_slot_stores` -> `opt_dce`), identical in result to running
/// each pass sequentially across `prog.funcs`.
pub(super) fn opt_per_fn_pipeline_parallel(
    prog: &mut SsaProgram,
) -> (usize, usize, usize, usize, usize) {
    let run_slice = |funcs: &mut [SsaFn]| -> (usize, usize, usize, usize, usize) {
        let (mut sroa, mut cprop, mut folded, mut dead_slots, mut dce) = (0, 0, 0, 0, 0);
        for f in funcs {
            sroa += opt_sroa_fn(f);
            cprop += opt_slot_copy_prop_fn(f);
            folded += opt_const_fold_fn(f);
            dead_slots += opt_dead_slot_stores_fn(f);
            dce += opt_dce_fn(f);
        }
        (sroa, cprop, folded, dead_slots, dce)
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
        return run_slice(&mut prog.funcs);
    }
    let chunk_size = prog.funcs.len().div_ceil(threads);
    let mut totals = (0usize, 0usize, 0usize, 0usize, 0usize);
    std::thread::scope(|s| {
        let handles: Vec<_> = prog
            .funcs
            .chunks_mut(chunk_size)
            .map(|chunk| s.spawn(move || run_slice(chunk)))
            .collect();
        for h in handles {
            let (a, b, c, d, e) = h.join().unwrap();
            totals.0 += a;
            totals.1 += b;
            totals.2 += c;
            totals.3 += d;
            totals.4 += e;
        }
    });
    totals
}
