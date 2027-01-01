//! Per-function x86-64 liveness, register allocation, stack layout, and instruction lowering.

use super::*;

fn call_inst_name(inst: &SsaInst) -> Option<String> {
    match inst {
        SsaInst::Call { callee, .. } | SsaInst::CallC { callee, .. } => Some(callee.clone()),
        SsaInst::CallIndirect { .. } | SsaInst::CallIndirectC { .. } => {
            Some("<indirect>".to_string())
        }
        SsaInst::Alloc { .. } => Some("malloc".to_string()),
        SsaInst::AllocZero { .. } => Some("calloc".to_string()),
        SsaInst::MemCopy { .. } => Some("memcpy".to_string()),
        SsaInst::MemSet { .. } => Some("memset".to_string()),
        SsaInst::Free { .. } => Some("free".to_string()),
        SsaInst::PrintU64 { .. } => Some("Fs.print_u64".to_string()),
        SsaInst::PrintF64 { .. } => Some("Fs.print_f64".to_string()),
        SsaInst::PrintStr { .. } => Some("Fs.print_str".to_string()),
        SsaInst::ClockNowNs { .. } => Some("Clock.now_ns".to_string()),
        SsaInst::MmapFile { .. } => Some("Fs.mmap".to_string()),
        SsaInst::RunSliceJobs { callee, .. } => Some(format!("spawn({callee})")),
        SsaInst::SpawnThread { callee, .. } => Some(format!("spawn({callee})")),
        SsaInst::JoinThread { .. } => Some("pthread_join".to_string()),
        _ => None,
    }
}

pub(super) fn emit_ssa_fn(
    a: &mut X64Asm,
    orig_f: &SsaFn,
    opt_report: Option<&FnOptReport>,
    fn_labels: &BTreeMap<String, Label>,
    str_offs: &[usize],
    rt: &RuntimeLabels<'_>,
) -> Result<X64FnCodegenReport, String> {
    let fn_start_byte = a.code.len();
    let mut pc_span_map: Vec<(u32, u32)> = Vec::new();
    let lbl = fn_labels[&orig_f.name];
    a.bind(lbl);
    let cleaned = simplify_x64_cfg(orig_f);
    let f = &cleaned;
    let uses_ymm_zmm = fn_uses_ymm_or_zmm(f);

    // 1. Loop nesting depth per block
    let n_blocks = f.blocks.len();
    let n_slots = f.slots.len();
    let n_vals = f.next_val as usize;
    let mut loop_depth = vec![0u32; n_blocks];
    for (bi, blk) in f.blocks.iter().enumerate() {
        let targets: Vec<usize> = match &blk.term {
            Terminator::Jump { target, .. } => vec![target.0 as usize],
            Terminator::Branch {
                then_bb, else_bb, ..
            } => vec![then_bb.0 as usize, else_bb.0 as usize],
            Terminator::Return(_) => vec![],
        };
        for t in targets {
            if t <= bi {
                for d in loop_depth.iter_mut().take(bi + 1).skip(t) {
                    *d = d.saturating_add(1);
                }
            }
        }
    }

    // 2. Collect ValId definitions, types, constants, uses, and last-use indices
    let is_leaf = !f.blocks.iter().any(|b| b.insts.iter().any(is_call_like));
    let mut val_def_bb: Vec<u32> = vec![u32::MAX; n_vals];
    let mut val_ty: Vec<SsaTy> = vec![SsaTy::I64; n_vals];
    let mut val_const: Vec<Option<u64>> = vec![None; n_vals];
    let mut val_uses: Vec<u32> = vec![0; n_vals];
    let mut cross_block: Vec<bool> = vec![false; n_vals];
    let mut val_last_use: Vec<u32> = vec![u32::MAX; n_vals];
    let mut has_argv = false;

    for (bi, blk) in f.blocks.iter().enumerate() {
        let bi32 = bi as u32;
        for &(v, ty) in &blk.params {
            let vi = v.0 as usize;
            val_def_bb[vi] = bi32;
            val_ty[vi] = ty;
            cross_block[vi] = true;
        }
        for inst in &blk.insts {
            if let SsaInst::ConstI64 { dst, val } = inst {
                val_const[dst.0 as usize] = Some(*val);
            }
            if let Some((v, ty)) = inst.dst() {
                let vi = v.0 as usize;
                val_def_bb[vi] = bi32;
                val_ty[vi] = ty;
            }
        }
    }
    for (bi, blk) in f.blocks.iter().enumerate() {
        let bi32 = bi as u32;
        for (ii, inst) in blk.insts.iter().enumerate() {
            for u in inst.uses() {
                let ui = u.0 as usize;
                val_uses[ui] = val_uses[ui].saturating_add(1);
                if val_def_bb[ui] != bi32 {
                    cross_block[ui] = true;
                } else {
                    val_last_use[ui] = ii as u32;
                }
            }
        }
        let term_ii = blk.insts.len() as u32;
        for u in blk.term.uses() {
            let ui = u.0 as usize;
            val_uses[ui] = val_uses[ui].saturating_add(1);
            if val_def_bb[ui] != bi32 {
                cross_block[ui] = true;
            } else {
                val_last_use[ui] = term_ii;
            }
        }
    }

    // Pre-scan direct-entry parameter `SlotStore` prefix in block 0 before slot liveness & coloring
    // so live direct-entry parameter slots get spans starting at `(bi=0, ii=0)` (preventing two
    // simultaneous prologue moves from ever sharing a physical register) and dead/unread entry
    // parameter stores are eliminated completely.
    struct DirectEntryCand {
        ii: usize,
        slot_idx: usize,
        val: ValId,
        abi_reg: u8,
        vec_ty: Option<SsaTy>,
    }
    let mut skip_inst: Vec<Vec<bool>> = f
        .blocks
        .iter()
        .map(|b| vec![false; b.insts.len()])
        .collect();
    let mut direct_entry_cands: Vec<DirectEntryCand> = Vec::new();
    if f.c_abi.is_none() && !f.blocks.is_empty() {
        let mut param_gpr_reg: Vec<u8> = vec![u8::MAX; n_vals];
        let mut param_vec_reg: Vec<u8> = vec![u8::MAX; n_vals];
        let mut gi = 0usize;
        let mut xi = 0u8;
        for &(pv, ty) in &f.blocks[0].params {
            if is_fp_or_vec(ty) {
                if xi < 8 {
                    param_vec_reg[pv.0 as usize] = xi;
                    xi += 1;
                }
            } else if gi < ARG_GPRS.len() {
                param_gpr_reg[pv.0 as usize] = ARG_GPRS[gi];
                gi += 1;
            }
        }
        let mut seen_direct_slot = vec![false; n_slots];
        for (ii, inst) in f.blocks[0].insts.iter().enumerate() {
            if let SsaInst::SlotStore { slot, val } = inst {
                let si = slot.0 as usize;
                let vi = val.0 as usize;
                if !seen_direct_slot[si] && val_uses[vi] == 1 {
                    if param_gpr_reg[vi] != u8::MAX {
                        direct_entry_cands.push(DirectEntryCand {
                            ii,
                            slot_idx: si,
                            val: *val,
                            abi_reg: param_gpr_reg[vi],
                            vec_ty: None,
                        });
                        seen_direct_slot[si] = true;
                        continue;
                    }
                    if param_vec_reg[vi] != u8::MAX {
                        direct_entry_cands.push(DirectEntryCand {
                            ii,
                            slot_idx: si,
                            val: *val,
                            abi_reg: param_vec_reg[vi],
                            vec_ty: Some(f.slots[si]),
                        });
                        seen_direct_slot[si] = true;
                        continue;
                    }
                }
            }
            break;
        }
    }

    // 3. Flat u64-bitset backward liveness for `SlotId`s + clobber tracking (`call`, `div`, var-shift)
    let words = n_slots.div_ceil(64).max(1);
    let mut slot_has_load = vec![false; n_slots];
    let mut slot_weights = vec![0u64; n_slots];
    let mut blk_use: Vec<u64> = vec![0; n_blocks * words];
    let mut blk_def: Vec<u64> = vec![0; n_blocks * words];
    let mut blk_succs: Vec<[usize; 2]> = vec![[usize::MAX; 2]; n_blocks];
    let mut blk_succ_cnt: Vec<u8> = vec![0; n_blocks];
    let mut blk_calls: Vec<Vec<usize>> = vec![Vec::new(); n_blocks];
    let mut blk_divs: Vec<Vec<usize>> = vec![Vec::new(); n_blocks];
    let mut blk_vshifts: Vec<Vec<usize>> = vec![Vec::new(); n_blocks];

    for (bi, blk) in f.blocks.iter().enumerate() {
        let base_w = 10u64.saturating_pow(loop_depth[bi].min(3));
        let w = if blk.is_loop_header {
            base_w.saturating_mul(4)
        } else {
            base_w
        };
        match &blk.term {
            Terminator::Jump { target, .. } => {
                blk_succs[bi][0] = target.0 as usize;
                blk_succ_cnt[bi] = 1;
            }
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                blk_succs[bi][0] = then_bb.0 as usize;
                blk_succs[bi][1] = else_bb.0 as usize;
                blk_succ_cnt[bi] = 2;
            }
            Terminator::Return(_) => {}
        }
        let b_off = bi * words;
        for (ii, inst) in blk.insts.iter().enumerate() {
            if is_call_like(inst) {
                blk_calls[bi].push(ii);
            }
            if let SsaInst::BinOp { op, rhs, .. } = inst {
                match op {
                    SsaBinOp::UMulHi
                    | SsaBinOp::UDiv
                    | SsaBinOp::URem
                    | SsaBinOp::SDiv
                    | SsaBinOp::SRem => {
                        blk_divs[bi].push(ii)
                    }
                    SsaBinOp::Shl | SsaBinOp::Shr | SsaBinOp::AShr => {
                        if val_const[rhs.0 as usize].is_none() {
                            blk_vshifts[bi].push(ii);
                        }
                    }
                    _ => {}
                }
            }
            match inst {
                SsaInst::SlotLoad { slot, .. } => {
                    let si = slot.0 as usize;
                    slot_has_load[si] = true;
                    slot_weights[si] = slot_weights[si].saturating_add(w);
                    let wd = si >> 6;
                    let bit = 1u64 << (si & 63);
                    if (blk_def[b_off + wd] & bit) == 0 {
                        blk_use[b_off + wd] |= bit;
                    }
                }
                SsaInst::SlotStore { slot, .. } => {
                    let si = slot.0 as usize;
                    slot_weights[si] = slot_weights[si].saturating_add(w);
                    let wd = si >> 6;
                    let bit = 1u64 << (si & 63);
                    if (blk_use[b_off + wd] & bit) == 0 {
                        blk_def[b_off + wd] |= bit;
                    }
                }
                SsaInst::ArgvPath { .. } | SsaInst::ArgvThreads { .. } => has_argv = true,
                _ => {}
            }
        }
    }

    let mut live_in: Vec<u64> = vec![0; n_blocks * words];
    let mut live_out: Vec<u64> = vec![0; n_blocks * words];
    if n_slots > 0 {
        loop {
            let mut changed = false;
            for bi in (0..n_blocks).rev() {
                let b_off = bi * words;
                let sc = blk_succ_cnt[bi] as usize;
                for wd in 0..words {
                    let mut new_out = 0u64;
                    for si_idx in 0..sc {
                        let succ = blk_succs[bi][si_idx];
                        new_out |= live_in[succ * words + wd];
                    }
                    let new_in = blk_use[b_off + wd] | (new_out & !blk_def[b_off + wd]);
                    if new_out != live_out[b_off + wd] || new_in != live_in[b_off + wd] {
                        live_out[b_off + wd] = new_out;
                        live_in[b_off + wd] = new_in;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    // Eliminate unread slots (zero `SlotLoad`s) and classify direct-entry parameter stores as live vs dead.
    let mut skipped_val_uses: Vec<u32> = vec![0; n_vals];
    for si in 0..n_slots {
        if !slot_has_load[si] {
            slot_weights[si] = 0;
        }
    }
    for (bi, blk) in f.blocks.iter().enumerate() {
        for (ii, inst) in blk.insts.iter().enumerate() {
            if let SsaInst::SlotStore { slot, val } = inst {
                if !slot_has_load[slot.0 as usize] {
                    skip_inst[bi][ii] = true;
                    skipped_val_uses[val.0 as usize] =
                        skipped_val_uses[val.0 as usize].saturating_add(1);
                }
            }
        }
    }
    let mut direct_entry_gpr_params: Vec<(u8, usize)> = Vec::new();
    let mut direct_entry_vec_params: Vec<(u8, usize, SsaTy)> = Vec::new();
    let mut direct_param_vals: Vec<bool> = vec![false; n_vals];
    let mut live_direct_entry_slot: Vec<bool> = vec![false; n_slots];
    for cand in &direct_entry_cands {
        let si = cand.slot_idx;
        let entry_live = if !slot_has_load[si] {
            false
        } else {
            let mut found = None;
            for inst_after in &f.blocks[0].insts[cand.ii + 1..] {
                match inst_after {
                    SsaInst::SlotLoad { slot: s2, .. } if s2.0 as usize == si => {
                        found = Some(true);
                        break;
                    }
                    SsaInst::SlotStore { slot: s2, .. } if s2.0 as usize == si => {
                        found = Some(false);
                        break;
                    }
                    _ => {}
                }
            }
            found.unwrap_or_else(|| {
                let wd = si >> 6;
                let bit = 1u64 << (si & 63);
                (live_out[wd] & bit) != 0
            })
        };
        direct_param_vals[cand.val.0 as usize] = true;
        if !skip_inst[0][cand.ii] {
            skip_inst[0][cand.ii] = true;
            if !entry_live {
                skipped_val_uses[cand.val.0 as usize] =
                    skipped_val_uses[cand.val.0 as usize].saturating_add(1);
            }
        }
        if entry_live {
            live_direct_entry_slot[si] = true;
            if let Some(ty) = cand.vec_ty {
                direct_entry_vec_params.push((cand.abi_reg, si, ty));
            } else {
                direct_entry_gpr_params.push((cand.abi_reg, si));
            }
        }
    }

    // Per-slot active spans and clobber crossing flags
    let mut slot_spans: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); n_slots];
    let mut slot_crosses_call = vec![false; n_slots];
    let mut slot_crosses_div = vec![false; n_slots];
    let mut slot_crosses_vshift = vec![false; n_slots];
    let mut touched_seen: Vec<u32> = vec![u32::MAX; n_slots];
    let mut touched_span: Vec<(usize, usize)> = vec![(0, 0); n_slots];
    let mut touched_list: Vec<usize> = Vec::new();

    for (bi, blk) in f.blocks.iter().enumerate() {
        let bi32 = bi as u32;
        let end_of_blk = blk.insts.len();
        touched_list.clear();
        let b_off = bi * words;
        for wd in 0..words {
            let mut m = live_in[b_off + wd];
            while m != 0 {
                let tz = m.trailing_zeros() as usize;
                m &= m - 1;
                let si = (wd << 6) + tz;
                if si < n_slots && slot_has_load[si] {
                    touched_seen[si] = bi32;
                    touched_span[si] = (0, 0);
                    touched_list.push(si);
                }
            }
            let mut m2 = live_out[b_off + wd];
            while m2 != 0 {
                let tz = m2.trailing_zeros() as usize;
                m2 &= m2 - 1;
                let si = (wd << 6) + tz;
                if si < n_slots && slot_has_load[si] {
                    if touched_seen[si] == bi32 {
                        touched_span[si].1 = end_of_blk;
                    } else {
                        touched_seen[si] = bi32;
                        touched_span[si] = (end_of_blk, end_of_blk);
                        touched_list.push(si);
                    }
                }
            }
        }
        // All live direct-entry parameter slots are simultaneously defined at prologue entry (ii = 0).
        if bi == 0 {
            for si in 0..n_slots {
                if live_direct_entry_slot[si] {
                    if touched_seen[si] == bi32 {
                        touched_span[si].0 = 0;
                    } else {
                        touched_seen[si] = bi32;
                        touched_span[si] = (0, 0);
                        touched_list.push(si);
                    }
                }
            }
        }
        for (ii, inst) in blk.insts.iter().enumerate() {
            if skip_inst[bi][ii] {
                continue;
            }
            match inst {
                SsaInst::SlotLoad { dst, slot, .. } => {
                    let si = slot.0 as usize;
                    let lu = val_last_use[dst.0 as usize];
                    let ext_end = if lu == u32::MAX { ii } else { lu as usize };
                    if touched_seen[si] == bi32 {
                        let (s, e) = &mut touched_span[si];
                        *s = (*s).min(ii);
                        *e = (*e).max(ext_end);
                    } else {
                        touched_seen[si] = bi32;
                        touched_span[si] = (ii, ext_end);
                        touched_list.push(si);
                    }
                }
                SsaInst::SlotStore { slot, .. } => {
                    let si = slot.0 as usize;
                    if touched_seen[si] == bi32 {
                        let (s, e) = &mut touched_span[si];
                        *s = (*s).min(ii);
                        *e = (*e).max(ii);
                    } else {
                        touched_seen[si] = bi32;
                        touched_span[si] = (ii, ii);
                        touched_list.push(si);
                    }
                }
                _ => {}
            }
        }
        for &si in &touched_list {
            let (s_i, e_i) = touched_span[si];
            slot_spans[si].push((bi, s_i, e_i));
            let wd = si >> 6;
            let bit = 1u64 << (si & 63);
            let is_live_in =
                (live_in[b_off + wd] & bit) != 0 || (bi == 0 && live_direct_entry_slot[si]);
            let is_live_out = (live_out[b_off + wd] & bit) != 0;
            let crosses_any = |events: &[usize]| -> bool {
                events.iter().any(|&ei| {
                    ((s_i < ei || (s_i == 0 && is_live_in)) && ei < e_i)
                        || (ei == e_i && is_live_out)
                        || (s_i <= ei && ei <= e_i && (is_live_in || is_live_out))
                })
            };
            if crosses_any(&blk_calls[bi]) {
                slot_crosses_call[si] = true;
            }
            // For div/vshift, also guard against live-at-instruction
            if blk_divs[bi].iter().any(|&di| s_i <= di && di <= e_i) {
                slot_crosses_div[si] = true;
            }
            if blk_vshifts[bi].iter().any(|&vi| s_i <= vi && vi <= e_i) {
                slot_crosses_vshift[si] = true;
            }
        }
    }

    let spans_interfere = |a_sp: &[(usize, usize, usize)], b_sp: &[(usize, usize, usize)]| -> bool {
        let (mut i, mut j) = (0usize, 0usize);
        while i < a_sp.len() && j < b_sp.len() {
            let (ba, sa, ea) = a_sp[i];
            let (bb, sb, eb) = b_sp[j];
            if ba < bb {
                i += 1;
            } else if bb < ba {
                j += 1;
            } else {
                if sa <= eb && sb <= ea {
                    return true;
                }
                i += 1;
                j += 1;
            }
        }
        false
    };

    // 4. Priority-ordered interference coloring for GPR slots & FP/Vector slots
    let mut gpr_slots: Vec<(usize, u64)> = Vec::new();
    let mut vec_slots: Vec<(usize, u64)> = Vec::new();
    for (si, &ty) in f.slots.iter().enumerate() {
        if slot_weights[si] == 0 {
            continue;
        }
        if is_fp_or_vec(ty) {
            vec_slots.push((si, slot_weights[si]));
        } else {
            gpr_slots.push((si, slot_weights[si]));
        }
    }
    gpr_slots.sort_by(|x, y| y.1.cmp(&x.1).then_with(|| x.0.cmp(&y.0)));
    vec_slots.sort_by(|x, y| y.1.cmp(&x.1).then_with(|| x.0.cmp(&y.0)));

    let mut slot_gpr: Vec<Option<u8>> = vec![None; n_slots];
    let mut slot_freg: Vec<Option<u8>> = vec![None; n_slots];
    let mut gpr_assigned: [Vec<usize>; 16] = std::array::from_fn(|_| Vec::new());
    let mut freg_assigned: [Vec<usize>; 16] = std::array::from_fn(|_| Vec::new());
    let mut used_callee_mask: u16 = 0;

    // When a function has >10 GPR slots, reserve R9 & R10 for short-lived intra-block SSA
    // expression temporaries instead of letting all 12 GPRs saturate with long-lived slots
    // (preventing 100+ short-lived ALU/load temps from spilling to stack!).
    let reserve_temp_gprs = gpr_slots.len() > 10;
    for (si, _) in gpr_slots {
        let mut cands: Vec<u8> = Vec::with_capacity(12);
        if !slot_crosses_call[si] {
            for &r in &CALLER_SAVED_GPRS {
                if reserve_temp_gprs && (r == R9 || r == R10) {
                    continue;
                }
                if r == RDX && slot_crosses_div[si] {
                    continue;
                }
                if r == RCX && slot_crosses_vshift[si] {
                    continue;
                }
                cands.push(r);
            }
        }
        cands.extend_from_slice(&CALLEE_SAVED_GPRS);

        for &r in &cands {
            let list = &gpr_assigned[r as usize];
            let conflict = !list.is_empty()
                && list
                    .iter()
                    .any(|&other| spans_interfere(&slot_spans[si], &slot_spans[other]));
            if !conflict {
                slot_gpr[si] = Some(r);
                gpr_assigned[r as usize].push(si);
                if is_callee_saved_gpr(r) {
                    used_callee_mask |= 1u16 << r;
                }
                break;
            }
        }
    }

    for (si, _) in vec_slots {
        if slot_crosses_call[si] {
            // SysV AMD64 has no callee-saved XMM/YMM/ZMM registers -> keep on stack.
            continue;
        }
        for &xr in &FP_VEC_REGS {
            let list = &freg_assigned[xr as usize];
            let conflict = !list.is_empty()
                && list
                    .iter()
                    .any(|&other| spans_interfere(&slot_spans[si], &slot_spans[other]));
            if !conflict {
                slot_freg[si] = Some(xr);
                freg_assigned[xr as usize].push(si);
                break;
            }
        }
    }

    // 4b. Automatic Loop-Invariant 64-Bit Constant Hoisting (LICM):
    //     Hoist hot 64-bit constants (> u32::MAX, which otherwise emit 10-byte `movabsq` on every
    //     use) out of loops into a dedicated GPR initialized once in the function prologue!
    let mut const_reg: BTreeMap<u64, u8> = BTreeMap::new();
    let mut const_reg_mask: u16 = 0;
    {
        let fn_has_div = blk_divs.iter().any(|v| !v.is_empty());
        let fn_has_vshift = blk_vshifts.iter().any(|v| !v.is_empty());
        let mut free_const_pool: Vec<u8> = Vec::new();
        if is_leaf {
            // Keep up to 2 caller-saved GPRs free for intra-block temps so small leaf fns stay frameless.
            let free_caller: Vec<u8> = CALLER_SAVED_GPRS
                .iter()
                .copied()
                .filter(|&r| {
                    gpr_assigned[r as usize].is_empty()
                        && (r != RDX || !fn_has_div)
                        && (r != RCX || !fn_has_vshift)
                })
                .collect();
            let take_caller = free_caller.len().saturating_sub(2);
            free_const_pool.extend_from_slice(&free_caller[..take_caller]);
        }
        for &r in &CALLEE_SAVED_GPRS {
            if gpr_assigned[r as usize].is_empty() {
                free_const_pool.push(r);
            }
        }
        if !free_const_pool.is_empty() {
            let mut const_weights: BTreeMap<u64, u64> = BTreeMap::new();
            for (bi, blk) in f.blocks.iter().enumerate() {
                if loop_depth[bi] == 0 {
                    continue;
                }
                let w = 10u64.saturating_pow(loop_depth[bi].min(4));
                for inst in &blk.insts {
                    if matches!(inst, SsaInst::ConstI64 { .. }) {
                        continue;
                    }
                    for u in inst.uses() {
                        if let Some(c) = val_const[u.0 as usize] {
                            if c > u32::MAX as u64 {
                                *const_weights.entry(c).or_insert(0) += w;
                            }
                        }
                    }
                }
                for u in blk.term.uses() {
                    if let Some(c) = val_const[u.0 as usize] {
                        if c > u32::MAX as u64 {
                            *const_weights.entry(c).or_insert(0) += w;
                        }
                    }
                }
            }
            let mut hot_consts: Vec<(u64, u64)> = const_weights.into_iter().collect();
            hot_consts.sort_by(|x, y| y.1.cmp(&x.1).then_with(|| x.0.cmp(&y.0)));
            // Keep at least 1 callee-saved GPR available for intra-block temps if needed
            let max_hoist = if free_const_pool.len() >= 2 {
                free_const_pool.len() - 1
            } else {
                free_const_pool.len()
            };
            for ((cval, _), r) in hot_consts
                .into_iter()
                .zip(free_const_pool.into_iter().take(max_hoist))
            {
                const_reg.insert(cval, r);
                const_reg_mask |= 1u16 << r;
                if is_callee_saved_gpr(r) {
                    used_callee_mask |= 1u16 << r;
                }
            }
        }
    }

    // 5. Intra-block value home planning, fusion (`cmp+jcc`, `cmp+cmov`), and non-direct param homes
    let mut val_home: Vec<ValHome> = vec![ValHome::Imm(0); n_vals];
    let mut fused_branch_cmp: Vec<Option<(SsaBinOp, ValId, ValId)>> = vec![None; n_blocks];
    let mut fused_select_cmp: BTreeMap<(usize, usize), (SsaBinOp, ValId, ValId)> = BTreeMap::new();
    let mut needs_stack_val: Vec<bool> = vec![false; n_vals];
    let mut any_stack_val = false;

    // 5a. Non-direct entry parameter & block parameter stack homes (direct & dead entry params resolved in Step 3).
    if f.c_abi.is_some() {
        for blk in &f.blocks {
            for &(pv, _) in &blk.params {
                needs_stack_val[pv.0 as usize] = true;
                any_stack_val = true;
            }
        }
    } else {
        for (bi, blk) in f.blocks.iter().enumerate() {
            for &(pv, _) in &blk.params {
                let vi = pv.0 as usize;
                if bi > 0 || (!direct_param_vals[vi] && val_uses[vi] > skipped_val_uses[vi]) {
                    needs_stack_val[vi] = true;
                    any_stack_val = true;
                }
            }
        }
    }

    let slot_live_in_range = |si: usize, bi: usize, s: usize, e: usize| -> bool {
        let sp = &slot_spans[si];
        if let Ok(idx) = sp.binary_search_by_key(&bi, |&(b, _, _)| b) {
            let (_, sb, eb) = sp[idx];
            s <= eb && sb <= e
        } else {
            false
        }
    };

    let mut active_gpr_temps: Vec<(u8, usize)> = Vec::with_capacity(12);
    let mut active_vec_temps: Vec<(u8, usize)> = Vec::with_capacity(13);

    for (bi, blk) in f.blocks.iter().enumerate() {
        let bi32 = bi as u32;

        // Detect `Select` + preceding integer comparison fusion (`cmp` + `cmovcc`)
        for (ii, inst) in blk.insts.iter().enumerate() {
            if let SsaInst::Select { cond, .. } = inst {
                if ii > 0 {
                    if let SsaInst::BinOp {
                        dst: cdst,
                        op,
                        lhs,
                        rhs,
                    } = &blk.insts[ii - 1]
                    {
                        if cdst == cond
                            && cmp_op_to_cc(*op).is_some()
                            && !cross_block[cdst.0 as usize]
                            && val_uses[cdst.0 as usize] == 1
                        {
                            skip_inst[bi][ii - 1] = true;
                            fused_select_cmp.insert((bi, ii), (*op, *lhs, *rhs));
                            for &ov in &[lhs, rhs] {
                                if val_def_bb[ov.0 as usize] == bi32 {
                                    let cur = val_last_use[ov.0 as usize];
                                    val_last_use[ov.0 as usize] =
                                        (if cur == u32::MAX { 0 } else { cur }).max(ii as u32);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Detect compare-and-branch fusion at block end
        if let Terminator::Branch { cond, .. } = &blk.term {
            if let Some(last_i) = blk.insts.len().checked_sub(1) {
                if let SsaInst::BinOp { dst, op, lhs, rhs } = &blk.insts[last_i] {
                    if dst == cond
                        && cmp_op_to_cc(*op).is_some()
                        && !cross_block[dst.0 as usize]
                        && val_uses[dst.0 as usize] == 1
                    {
                        fused_branch_cmp[bi] = Some((*op, *lhs, *rhs));
                        skip_inst[bi][last_i] = true;
                        let end_i = blk.insts.len() as u32;
                        if val_def_bb[lhs.0 as usize] == bi32 {
                            val_last_use[lhs.0 as usize] = end_i;
                        }
                        if val_def_bb[rhs.0 as usize] == bi32 {
                            val_last_use[rhs.0 as usize] = end_i;
                        }
                    }
                }
            }
        }

        let call_indices = &blk_calls[bi];
        let div_indices = &blk_divs[bi];
        let vshift_indices = &blk_vshifts[bi];
        active_gpr_temps.clear();
        active_vec_temps.clear();

        for (ii, inst) in blk.insts.iter().enumerate() {
            active_gpr_temps.retain(|&(_, lu)| lu >= ii);
            active_vec_temps.retain(|&(_, lu)| lu >= ii);

            if skip_inst[bi][ii] {
                continue;
            }
            let Some((dst, ty)) = inst.dst() else {
                continue;
            };
            let di = dst.0 as usize;

            if let SsaInst::ConstI64 { val, .. } = inst {
                val_home[di] = ValHome::Imm(*val);
                skip_inst[bi][ii] = true;
                continue;
            }

            // Direct-target SlotStore fusion: write directly into slot's allocated reg (or spilled slot stack)!
            if !cross_block[di] && val_uses[di] == 1 && ii + 1 < blk.insts.len() {
                if let SsaInst::SlotStore { slot, val } = &blk.insts[ii + 1] {
                    if *val == dst {
                        if is_fp_or_vec(ty) {
                            if let Some(xr) = slot_freg[slot.0 as usize] {
                                val_home[di] = ValHome::FReg(xr);
                                skip_inst[bi][ii + 1] = true;
                                continue;
                            }
                        } else if let Some(r) = slot_gpr[slot.0 as usize] {
                            val_home[di] = ValHome::Reg(r);
                            skip_inst[bi][ii + 1] = true;
                            continue;
                        } else if !matches!(inst, SsaInst::SlotLoad { .. })
                            && slot_weights[slot.0 as usize] > 0
                        {
                            // Spilled slot: write directly into the slot's stack location,
                            // avoiding a duplicate temp stack slot & stack-to-stack copy!
                            val_home[di] = ValHome::SlotStack(slot.0 as usize);
                            skip_inst[bi][ii + 1] = true;
                            continue;
                        }
                    }
                }
            }

            // Zero-copy SlotLoad aliasing when the slot's home (register OR spilled stack slot!)
            // isn't clobbered before last use!
            if let SsaInst::SlotLoad { slot, .. } = inst {
                if !cross_block[di] {
                    let lu_raw = val_last_use[di];
                    let lu = if lu_raw == u32::MAX { ii } else { lu_raw as usize };
                    let end_lu = lu.min(blk.insts.len());
                    if is_fp_or_vec(ty) {
                        if let Some(xr) = slot_freg[slot.0 as usize] {
                            let clobbered = end_lu > ii + 1
                                && blk.insts[ii + 1..end_lu].iter().any(|ni| {
                                    is_call_like(ni)
                                        || matches!(ni, SsaInst::SlotStore { slot: s2, .. } if slot_freg[s2.0 as usize] == Some(xr))
                                });
                            if !clobbered {
                                val_home[di] = ValHome::FReg(xr);
                                skip_inst[bi][ii] = true;
                                continue;
                            }
                        } else if slot_weights[slot.0 as usize] > 0 {
                            let clobbered = end_lu > ii + 1
                                && blk.insts[ii + 1..end_lu]
                                    .iter()
                                    .any(|ni| matches!(ni, SsaInst::SlotStore { slot: s2, .. } if *s2 == *slot));
                            if !clobbered {
                                val_home[di] = ValHome::SlotStack(slot.0 as usize);
                                skip_inst[bi][ii] = true;
                                continue;
                            }
                        }
                    } else if let Some(r) = slot_gpr[slot.0 as usize] {
                        let clobbered = end_lu > ii + 1
                            && blk.insts[ii + 1..end_lu].iter().any(|ni| {
                                (!is_callee_saved_gpr(r) && is_call_like(ni))
                                    || (r == RDX
                                        && matches!(
                                            ni,
                                            SsaInst::BinOp {
                                                op: SsaBinOp::UMulHi
                                                    | SsaBinOp::UDiv
                                                    | SsaBinOp::URem
                                                    | SsaBinOp::SDiv
                                                    | SsaBinOp::SRem,
                                                ..
                                            }
                                        ))
                                    || (r == RCX
                                        && matches!(
                                            ni,
                                            SsaInst::BinOp {
                                                op: SsaBinOp::Shl | SsaBinOp::Shr | SsaBinOp::AShr,
                                                rhs,
                                                ..
                                            } if val_const[rhs.0 as usize].is_none()
                                        ))
                                    || matches!(ni, SsaInst::SlotStore { slot: s2, .. } if slot_gpr[s2.0 as usize] == Some(r))
                            });
                        if !clobbered {
                            val_home[di] = ValHome::Reg(r);
                            skip_inst[bi][ii] = true;
                            continue;
                        }
                    } else if slot_weights[slot.0 as usize] > 0 {
                        let clobbered = end_lu > ii + 1
                            && blk.insts[ii + 1..end_lu]
                                .iter()
                                .any(|ni| matches!(ni, SsaInst::SlotStore { slot: s2, .. } if *s2 == *slot));
                        if !clobbered {
                            val_home[di] = ValHome::SlotStack(slot.0 as usize);
                            skip_inst[bi][ii] = true;
                            continue;
                        }
                    }
                }
            }

            let lu_raw = val_last_use[di];
            let lu = if lu_raw == u32::MAX { ii } else { lu_raw as usize };
            let crosses_call = call_indices.iter().any(|&ci| ii < ci && ci < lu);

            if cross_block[di] {
                needs_stack_val[di] = true;
                any_stack_val = true;
                continue;
            }

            if is_fp_or_vec(ty) {
                if crosses_call {
                    needs_stack_val[di] = true;
                    any_stack_val = true;
                    continue;
                }
                let mut used_mask: u16 = 0;
                for &(xr, _) in &active_vec_temps {
                    used_mask |= 1u16 << xr;
                }
                if let Some(&free_xr) = FP_VEC_REGS.iter().find(|&&xr| {
                    (used_mask & (1u16 << xr)) == 0
                        && !freg_assigned[xr as usize]
                            .iter()
                            .any(|&si| slot_live_in_range(si, bi, ii, lu))
                }) {
                    val_home[di] = ValHome::FReg(free_xr);
                    active_vec_temps.push((free_xr, lu));
                } else {
                    needs_stack_val[di] = true;
                    any_stack_val = true;
                }
            } else {
                let crosses_div = div_indices.iter().any(|&di2| ii < di2 && di2 < lu);
                let crosses_vshift = vshift_indices.iter().any(|&vi2| ii < vi2 && vi2 < lu);
                let mut used_mask: u16 = 0;
                for &(r, _) in &active_gpr_temps {
                    used_mask |= 1u16 << r;
                }
                let picked = if !crosses_call {
                    // Prefer caller-saved GPRs first (liveness-aware against slot spans!),
                    // then already-saved callee-saved GPRs, then claim a fresh unused callee-saved GPR
                    // rather than spilling a hot intra-block temp to stack.
                    CALLER_SAVED_GPRS
                        .iter()
                        .copied()
                        .find(|&r| {
                            (const_reg_mask & (1u16 << r)) == 0
                                && (used_mask & (1u16 << r)) == 0
                                && (r != RDX || !crosses_div)
                                && (r != RCX || !crosses_vshift)
                                && !gpr_assigned[r as usize]
                                    .iter()
                                    .any(|&si| slot_live_in_range(si, bi, ii, lu))
                        })
                        .or_else(|| {
                            CALLEE_SAVED_GPRS.iter().copied().find(|&r| {
                                (const_reg_mask & (1u16 << r)) == 0
                                    && (used_callee_mask & (1u16 << r)) != 0
                                    && (used_mask & (1u16 << r)) == 0
                                    && !gpr_assigned[r as usize]
                                        .iter()
                                        .any(|&si| slot_live_in_range(si, bi, ii, lu))
                            })
                        })
                        .or_else(|| {
                            CALLEE_SAVED_GPRS.iter().copied().find(|&r| {
                                (const_reg_mask & (1u16 << r)) == 0
                                    && (used_mask & (1u16 << r)) == 0
                                    && !gpr_assigned[r as usize]
                                        .iter()
                                        .any(|&si| slot_live_in_range(si, bi, ii, lu))
                            })
                        })
                } else {
                    // Crosses a call inside the same block: use an available callee-saved GPR!
                    CALLEE_SAVED_GPRS
                        .iter()
                        .copied()
                        .find(|&r| {
                            (const_reg_mask & (1u16 << r)) == 0
                                && (used_callee_mask & (1u16 << r)) != 0
                                && (used_mask & (1u16 << r)) == 0
                                && !gpr_assigned[r as usize]
                                    .iter()
                                    .any(|&si| slot_live_in_range(si, bi, ii, lu))
                        })
                        .or_else(|| {
                            CALLEE_SAVED_GPRS.iter().copied().find(|&r| {
                                (const_reg_mask & (1u16 << r)) == 0
                                    && (used_mask & (1u16 << r)) == 0
                                    && !gpr_assigned[r as usize]
                                        .iter()
                                        .any(|&si| slot_live_in_range(si, bi, ii, lu))
                            })
                        })
                };
                if let Some(free_r) = picked {
                    if is_callee_saved_gpr(free_r) {
                        used_callee_mask |= 1u16 << free_r;
                    }
                    val_home[di] = ValHome::Reg(free_r);
                    active_gpr_temps.push((free_r, lu));
                } else {
                    needs_stack_val[di] = true;
                    any_stack_val = true;
                }
            }
        }
    }

    // 5b. Promote hottest cross-block / call-crossing scalar ValIds into any remaining free callee-saved GPRs
    let mut used_callee_saved: Vec<u8> = CALLEE_SAVED_GPRS
        .iter()
        .copied()
        .filter(|&r| (used_callee_mask & (1u16 << r)) != 0)
        .collect();
    let free_callee_gprs: Vec<u8> = CALLEE_SAVED_GPRS
        .iter()
        .copied()
        .filter(|&r| {
            gpr_assigned[r as usize].is_empty()
                && (used_callee_mask & (1u16 << r)) == 0
                && (const_reg_mask & (1u16 << r)) == 0
        })
        .collect();
    if !free_callee_gprs.is_empty() && any_stack_val {
        let mut is_block_param = vec![false; n_vals];
        for blk in &f.blocks {
            for &(pv, _) in &blk.params {
                is_block_param[pv.0 as usize] = true;
            }
        }
        let mut cands: Vec<(usize, u64)> = Vec::new();
        for vi in 0..n_vals {
            if needs_stack_val[vi] && !is_fp_or_vec(val_ty[vi]) && !is_block_param[vi] {
                let dbb = val_def_bb[vi] as usize;
                let ld = if dbb < loop_depth.len() {
                    loop_depth[dbb]
                } else {
                    0
                };
                let score = (val_uses[vi] as u64).saturating_mul(10u64.saturating_pow(ld.min(3)));
                if score > 0 {
                    cands.push((vi, score));
                }
            }
        }
        cands.sort_by(|x, y| y.1.cmp(&x.1).then_with(|| x.0.cmp(&y.0)));
        for ((vi, _), r) in cands.into_iter().zip(free_callee_gprs.into_iter()) {
            needs_stack_val[vi] = false;
            val_home[vi] = ValHome::Reg(r);
            if !used_callee_saved.contains(&r) {
                used_callee_saved.push(r);
            }
        }
        used_callee_saved.sort_unstable();
        any_stack_val = needs_stack_val.iter().any(|&b| b);
    }

    // A C caller on Windows also expects these back.
    if a.windows && f.c_abi.is_some() {
        used_callee_saved.extend([RSI, RDI]);
    }

    // 6. Stack frame layout (negative offsets below RBP, starting after pushed callee-saved regs)
    let saved_bytes = (used_callee_saved.len() as i32) * 8;
    let mut off: i32 = saved_bytes;
    let alloc_frame = |off: &mut i32, size: i32, align: i32| -> i32 {
        let mask = align - 1;
        *off = (*off + mask) & !mask;
        *off += size;
        -*off
    };

    let argv_off = if has_argv {
        Some(alloc_frame(&mut off, 16, 16)) // [rbp + argv_off]: argv, [+8]: argc
    } else {
        None
    };

    let mut slot_stack_off: Vec<Option<i32>> = vec![None; n_slots];
    for (si, &ty) in f.slots.iter().enumerate() {
        let in_reg = if is_fp_or_vec(ty) {
            slot_freg[si].is_some()
        } else {
            slot_gpr[si].is_some()
        };
        if !in_reg && slot_weights[si] > 0 {
            let (sz, al) = ty_size_align(ty);
            slot_stack_off[si] = Some(alloc_frame(&mut off, sz, al));
        }
    }

    for vi in 0..n_vals {
        if let ValHome::SlotStack(si) = val_home[vi] {
            val_home[vi] = ValHome::Stack(slot_stack_off[si].unwrap());
            continue;
        }
        if !needs_stack_val[vi] {
            continue;
        }
        let (sz, al) = ty_size_align(val_ty[vi]);
        val_home[vi] = ValHome::Stack(alloc_frame(&mut off, sz, al));
    }

    let mut alloca_off: Vec<i32> = vec![0; n_vals];
    let mut any_alloca = false;
    for blk in &f.blocks {
        for inst in &blk.insts {
            if let SsaInst::Alloca { dst, bytes } = inst {
                let sz = ((*bytes).max(16) as i32 + 15) & !15;
                alloca_off[dst.0 as usize] = alloc_frame(&mut off, sz, 16);
                any_alloca = true;
            }
        }
    }

    // Dedicated 8-byte spill slot for `CallC`/`CallIndirectC` struct return pointer across call
    let has_c_ret_ptr = f.blocks.iter().any(|blk| {
        blk.insts.iter().any(|inst| {
            matches!(
                inst,
                SsaInst::CallC { ret_ptr: Some(_), .. }
                    | SsaInst::CallIndirectC { ret_ptr: Some(_), .. }
            )
        })
    });
    let c_ret_ptr_off: Option<i32> = if has_c_ret_ptr {
        any_alloca = true;
        Some(alloc_frame(&mut off, 8, 8))
    } else {
        None
    };

    // Stack buffers for C-ABI struct callback parameters & return value when `f.c_abi.is_some()`
    let mut c_abi_ret_buf_off: Option<i32> = None;
    let mut c_abi_sret_save_off: Option<i32> = None;
    let mut c_abi_param_buf_offs: Vec<Option<i32>> = Vec::new();
    if let Some(cabi) = &f.c_abi {
        any_alloca = true;
        if let CAbiArg::Struct(st) = &cabi.ret {
            if win_abi::by_address(a.windows, st) {
                c_abi_sret_save_off = Some(alloc_frame(&mut off, 8, 8));
            } else {
                let sz = ((st.c_size as i32 + 15) & !15).max(16);
                c_abi_ret_buf_off = Some(alloc_frame(&mut off, sz, 16));
            }
        }
        for p in &cabi.params {
            if let CAbiArg::Struct(st) = p {
                if !win_abi::by_address(a.windows, st) {
                    let sz = ((st.c_size as i32 + 15) & !15).max(16);
                    c_abi_param_buf_offs.push(Some(alloc_frame(&mut off, sz, 16)));
                } else {
                    c_abi_param_buf_offs.push(None);
                }
            } else {
                c_abi_param_buf_offs.push(None);
            }
        }
    }

    let win_xmm_save: Option<i32> = if a.windows && f.c_abi.is_some() {
        Some(alloc_frame(&mut off, win_abi::SAVED_XMM_BYTES, 16))
    } else {
        None
    };

    let has_stack_params = {
        let mut gi = 0usize;
        let mut xi = 0u8;
        let mut overflow = false;
        for &(_, ty) in &f.blocks[0].params {
            if is_fp_or_vec(ty) {
                if xi >= 8 {
                    overflow = true;
                }
                xi += 1;
            } else {
                if gi >= ARG_GPRS.len() {
                    overflow = true;
                }
                gi += 1;
            }
        }
        overflow
    };

    let frameless = is_leaf
        && f.c_abi.is_none()
        && !has_stack_params
        && used_callee_saved.is_empty()
        && argv_off.is_none()
        && slot_stack_off.iter().all(Option::is_none)
        && !any_stack_val
        && !any_alloca;
    let mut total_below_rbp = if frameless { 0 } else { (off + 15) & !15 };
    if a.windows && !frameless {
        total_below_rbp +=
            win_abi::outgoing_bytes(f, &val_ty, |name| rt.flint_callee(fn_labels, name).is_some());
    }
    let local_sub = total_below_rbp - saved_bytes;

    // 7. Prologue
    if !frameless {
        if a.windows {
            win_abi::emit_prologue(a, &used_callee_saved, local_sub, win_xmm_save, rt.win.probe_stack);
        } else {
            a.push(RBP);
            a.mov_reg(RBP, RSP);
            for &r in &used_callee_saved {
                a.push(r);
            }
            if local_sub > 0 {
                a.sub_imm32(RSP, local_sub);
            }
        }
        if let Some(aoff) = argv_off {
            // `_start` passes RDI = argc, RSI = argv
            a.store_rbp64(aoff, RSI);
            a.store_rbp64(aoff + 8, RDI);
        }
    }

    // Save non-direct incoming SysV AMD64 parameters (both register and stack overflow `[rbp + 16 + off]`)
    if let (Some(cabi), true) = (&f.c_abi, a.windows) {
        win_abi::emit_c_params(
            a,
            cabi,
            &f.blocks[0].params,
            &val_home,
            c_abi_ret_buf_off,
            c_abi_sret_save_off,
            &c_abi_param_buf_offs,
        )?;
    } else if let Some(cabi) = &f.c_abi {
        let mut p_idx = 0usize;
        let mut gi = 0usize;
        let mut xi = 0u8;
        let mut stack_in_off: i32 = 16;

        // Hidden `__sret` (param 0) when returning a C-ABI struct
        if let CAbiArg::Struct(st) = &cabi.ret {
            let (sret_v, _) = f.blocks[0].params[p_idx];
            let ValHome::Stack(sret_home_disp) = val_home[sret_v.0 as usize] else {
                unreachable!();
            };
            p_idx += 1;
            if st.sysv_classes.is_empty() {
                // SysV MEMORY (>16B): hidden pointer arrives in RDI (consuming GPR 0) and must be returned in RAX
                a.store_rbp64(sret_home_disp, ARG_GPRS[0]);
                a.store_rbp64(c_abi_sret_save_off.unwrap(), ARG_GPRS[0]);
                gi = 1;
            } else {
                let buf_off = c_abi_ret_buf_off.unwrap();
                a.lea_rbp_disp(SCRATCH_A, buf_off);
                a.store_rbp64(sret_home_disp, SCRATCH_A);
            }
        }

        for (ci, cabi_p) in cabi.params.iter().enumerate() {
            let (pv, _) = f.blocks[0].params[p_idx];
            let ValHome::Stack(home_disp) = val_home[pv.0 as usize] else {
                unreachable!();
            };
            p_idx += 1;
            match cabi_p {
                CAbiArg::Scalar(ty, _) if is_fp_or_vec(*ty) => {
                    if xi < 8 {
                        store_vec_rbp(a, home_disp, xi, *ty);
                        xi += 1;
                    } else {
                        load_vec_rbp(a, XMM_SCRATCH_A, stack_in_off, *ty);
                        store_vec_rbp(a, home_disp, XMM_SCRATCH_A, *ty);
                        stack_in_off += 8;
                    }
                }
                CAbiArg::Scalar(_, _) => {
                    if gi < ARG_GPRS.len() {
                        a.store_rbp64(home_disp, ARG_GPRS[gi]);
                        gi += 1;
                    } else {
                        a.load_rbp64(SCRATCH_A, stack_in_off);
                        a.store_rbp64(home_disp, SCRATCH_A);
                        stack_in_off += 8;
                    }
                }
                CAbiArg::Struct(st) => {
                    if st.sysv_classes.is_empty() {
                        // MEMORY (>16B): passed directly by value on caller's stack at `[rbp + stack_in_off]`
                        a.lea_rbp_disp(SCRATCH_A, stack_in_off);
                        a.store_rbp64(home_disp, SCRATCH_A);
                        stack_in_off += (st.c_size.div_ceil(8).max(1) as i32) * 8;
                    } else {
                        let need_g = st
                            .sysv_classes
                            .iter()
                            .filter(|&&c| c == EightbyteClass::Integer)
                            .count();
                        let need_x = st
                            .sysv_classes
                            .iter()
                            .filter(|&&c| c == EightbyteClass::Sse)
                            .count() as u8;
                        if gi + need_g <= ARG_GPRS.len() && xi + need_x <= 8 {
                            let buf_off = c_abi_param_buf_offs[ci].unwrap();
                            a.lea_rbp_disp(SCRATCH_A, buf_off);
                            a.store_rbp64(home_disp, SCRATCH_A);
                            for (k, &cls) in st.sysv_classes.iter().enumerate() {
                                let bo = buf_off + (k as i32) * 8;
                                match cls {
                                    EightbyteClass::Integer => {
                                        a.store_rbp64(bo, ARG_GPRS[gi]);
                                        gi += 1;
                                    }
                                    EightbyteClass::Sse => {
                                        a.movsd_m_x(RBP, bo, xi);
                                        xi += 1;
                                    }
                                }
                            }
                        } else {
                            // Overflow to caller stack
                            a.lea_rbp_disp(SCRATCH_A, stack_in_off);
                            a.store_rbp64(home_disp, SCRATCH_A);
                            stack_in_off += (st.sysv_classes.len() as i32) * 8;
                        }
                    }
                }
            }
        }
    } else {
        let mut gi = 0usize;
        let mut xi = 0u8;
        let mut stack_in_off: i32 = 16;
        for &(v, ty) in &f.blocks[0].params {
            let vi = v.0 as usize;
            let live_non_direct = !direct_param_vals[vi] && val_uses[vi] > skipped_val_uses[vi];
            if is_fp_or_vec(ty) {
                if xi < 8 {
                    if live_non_direct {
                        let ValHome::Stack(disp) = val_home[vi] else {
                            unreachable!();
                        };
                        store_vec_rbp(a, disp, xi, ty);
                    }
                    xi += 1;
                } else {
                    let (sz, al) = ty_size_align(ty);
                    let mask = al.max(8) - 1;
                    stack_in_off = (stack_in_off + mask) & !mask;
                    if live_non_direct {
                        let ValHome::Stack(disp) = val_home[vi] else {
                            unreachable!();
                        };
                        load_vec_rbp(a, XMM_SCRATCH_A, stack_in_off, ty);
                        store_vec_rbp(a, disp, XMM_SCRATCH_A, ty);
                    }
                    stack_in_off += sz.max(8);
                }
            } else if gi < ARG_GPRS.len() {
                if live_non_direct {
                    let ValHome::Stack(disp) = val_home[vi] else {
                        unreachable!();
                    };
                    a.store_rbp64(disp, ARG_GPRS[gi]);
                }
                gi += 1;
            } else {
                if live_non_direct {
                    let ValHome::Stack(disp) = val_home[vi] else {
                        unreachable!();
                    };
                    a.load_rbp64(SCRATCH_A, stack_in_off);
                    a.store_rbp64(disp, SCRATCH_A);
                }
                stack_in_off += 8;
            }
        }
    }

    // Direct entry parameter binding: spill stack-homed slots first, then parallel-move register-homed slots!
    {
        let mut gpr_moves: Vec<(u8, u8)> = Vec::new();
        for &(pgpr, si) in &direct_entry_gpr_params {
            if let Some(dr) = slot_gpr[si] {
                gpr_moves.push((dr, pgpr));
            } else if let Some(disp) = slot_stack_off[si] {
                a.store_rbp64(disp, pgpr);
            }
        }
        emit_parallel_gpr_moves(a, &gpr_moves)?;

        let mut vec_moves: Vec<(u8, u8, SsaTy)> = Vec::new();
        for &(pxr, si, ty) in &direct_entry_vec_params {
            if let Some(dxr) = slot_freg[si] {
                vec_moves.push((dxr, pxr, ty));
            } else if let Some(disp) = slot_stack_off[si] {
                store_vec_rbp(a, disp, pxr, ty);
            }
        }
        emit_parallel_vec_moves(a, &vec_moves)?;
    }

    // Materialize loop-invariant hoisted 64-bit constants ONCE in the prologue (after moving params!)
    for (&cval, &reg) in &const_reg {
        a.mov_imm64(reg, cval);
    }

    let bb_labels: Vec<Label> = (0..n_blocks)
        .map(|i| a.new_label(format!("{}_bb{i}", f.name)))
        .collect();

    // Per-instruction diagnostic trackers for loop cost & hazard attribution
    let cur_const_remat = std::cell::Cell::new(0usize);
    let cur_const_vals: std::cell::RefCell<Vec<u64>> = std::cell::RefCell::new(Vec::new());
    let cur_spills = std::cell::Cell::new(0usize);

    // Value access helpers
    let read_gpr_reg = |a: &mut X64Asm, v: ValId, scratch: u8| -> u8 {
        match val_home[v.0 as usize] {
            ValHome::Reg(r) => r,
            ValHome::Imm(c) => {
                if let Some(&hr) = const_reg.get(&c) {
                    hr
                } else {
                    if c > u32::MAX as u64 {
                        cur_const_remat.set(cur_const_remat.get() + 1);
                        cur_const_vals.borrow_mut().push(c);
                    }
                    a.mov_imm64(scratch, c);
                    scratch
                }
            }
            ValHome::Stack(disp) => {
                cur_spills.set(cur_spills.get() + 1);
                a.load_rbp64(scratch, disp);
                scratch
            }
            ValHome::FReg(_) | ValHome::SlotStack(_) => unreachable!("expected GPR ValHome"),
        }
    };
    let read_gpr_reg_noflags = |a: &mut X64Asm, v: ValId, scratch: u8| -> u8 {
        match val_home[v.0 as usize] {
            ValHome::Reg(r) => r,
            ValHome::Imm(c) => {
                if let Some(&hr) = const_reg.get(&c) {
                    hr
                } else {
                    if c > u32::MAX as u64 {
                        cur_const_remat.set(cur_const_remat.get() + 1);
                        cur_const_vals.borrow_mut().push(c);
                    }
                    a.mov_imm64_noflags(scratch, c);
                    scratch
                }
            }
            ValHome::Stack(disp) => {
                cur_spills.set(cur_spills.get() + 1);
                a.load_rbp64(scratch, disp);
                scratch
            }
            ValHome::FReg(_) | ValHome::SlotStack(_) => unreachable!("expected GPR ValHome"),
        }
    };
    let read_gpr_into = |a: &mut X64Asm, v: ValId, dst_r: u8| match val_home[v.0 as usize] {
        ValHome::Reg(r) => a.mov_reg(dst_r, r),
        ValHome::Imm(c) => {
            if let Some(&hr) = const_reg.get(&c) {
                a.mov_reg(dst_r, hr);
            } else {
                if c > u32::MAX as u64 {
                    cur_const_remat.set(cur_const_remat.get() + 1);
                    cur_const_vals.borrow_mut().push(c);
                }
                a.mov_imm64(dst_r, c);
            }
        }
        ValHome::Stack(disp) => {
            cur_spills.set(cur_spills.get() + 1);
            a.load_rbp64(dst_r, disp);
        }
        ValHome::FReg(_) | ValHome::SlotStack(_) => unreachable!("expected GPR ValHome"),
    };
    let read_gpr_into_noflags = |a: &mut X64Asm, v: ValId, dst_r: u8| match val_home[v.0 as usize] {
        ValHome::Reg(r) => a.mov_reg(dst_r, r),
        ValHome::Imm(c) => {
            if let Some(&hr) = const_reg.get(&c) {
                a.mov_reg(dst_r, hr);
            } else {
                if c > u32::MAX as u64 {
                    cur_const_remat.set(cur_const_remat.get() + 1);
                    cur_const_vals.borrow_mut().push(c);
                }
                a.mov_imm64_noflags(dst_r, c);
            }
        }
        ValHome::Stack(disp) => {
            cur_spills.set(cur_spills.get() + 1);
            a.load_rbp64(dst_r, disp);
        }
        ValHome::FReg(_) | ValHome::SlotStack(_) => unreachable!("expected GPR ValHome"),
    };
    let dst_gpr_for = |v: ValId, fallback: u8| -> u8 {
        match val_home[v.0 as usize] {
            ValHome::Reg(r) => r,
            _ => fallback,
        }
    };
    let commit_gpr = |a: &mut X64Asm, v: ValId, reg: u8| match val_home[v.0 as usize] {
        ValHome::Reg(r) => a.mov_reg(r, reg),
        ValHome::Stack(disp) => {
            cur_spills.set(cur_spills.get() + 1);
            a.store_rbp64(disp, reg);
        }
        ValHome::Imm(_) | ValHome::FReg(_) | ValHome::SlotStack(_) => {}
    };

    let read_vec_reg = |a: &mut X64Asm, v: ValId, scratch: u8| -> u8 {
        let ty = val_ty[v.0 as usize];
        match val_home[v.0 as usize] {
            ValHome::FReg(xr) => xr,
            ValHome::Stack(disp) => {
                cur_spills.set(cur_spills.get() + 1);
                load_vec_rbp(a, scratch, disp, ty);
                scratch
            }
            _ => unreachable!("expected FP/Vec ValHome"),
        }
    };
    let read_vec_into = |a: &mut X64Asm, v: ValId, dst_x: u8| {
        let ty = val_ty[v.0 as usize];
        match val_home[v.0 as usize] {
            ValHome::FReg(xr) => move_vec_reg(a, dst_x, xr, ty),
            ValHome::Stack(disp) => {
                cur_spills.set(cur_spills.get() + 1);
                load_vec_rbp(a, dst_x, disp, ty);
            }
            _ => unreachable!("expected FP/Vec ValHome"),
        }
    };
    let dst_vec_for = |v: ValId, fallback: u8| -> u8 {
        match val_home[v.0 as usize] {
            ValHome::FReg(xr) => xr,
            _ => fallback,
        }
    };
    let commit_vec = |a: &mut X64Asm, v: ValId, xr: u8| {
        let ty = val_ty[v.0 as usize];
        match val_home[v.0 as usize] {
            ValHome::FReg(dr) => move_vec_reg(a, dr, xr, ty),
            ValHome::Stack(disp) => {
                cur_spills.set(cur_spills.get() + 1);
                store_vec_rbp(a, disp, xr, ty);
            }
            _ => {}
        }
    };

    // Cycle-safe helper for block-parameter edge moves (for blocks with non-empty `params`)
    let emit_block_args = |a: &mut X64Asm, target: BlockId, args: &[ValId]| {
        if args.is_empty() {
            return;
        }
        let dst_params = &f.blocks[target.0 as usize].params;
        let mut pending: Vec<(ValId, ValId, SsaTy)> = args
            .iter()
            .zip(dst_params.iter())
            .filter_map(|(&src_v, &(dst_v, ty))| {
                if src_v == dst_v {
                    None
                } else {
                    Some((dst_v, src_v, ty))
                }
            })
            .collect();
        while !pending.is_empty() {
            if let Some(pos) = pending
                .iter()
                .position(|&(d, _, _)| !pending.iter().any(|&(_, s, _)| s == d))
            {
                let (dst_v, src_v, ty) = pending.swap_remove(pos);
                if is_fp_or_vec(ty) {
                    let sx = read_vec_reg(a, src_v, XMM_SCRATCH_A);
                    commit_vec(a, dst_v, sx);
                } else {
                    let sr = read_gpr_reg(a, src_v, SCRATCH_A);
                    commit_gpr(a, dst_v, sr);
                }
            } else {
                // Break cycle by saving pending[0].1 into scratch, applying the chain, then committing
                let (d0, s0, ty0) = pending.swap_remove(0);
                if is_fp_or_vec(ty0) {
                    read_vec_into(a, s0, XMM_SCRATCH_B);
                    let mut cur_dst = s0;
                    while let Some(pos) = pending.iter().position(|&(d, _, _)| d == cur_dst) {
                        let (d, s, _) = pending.swap_remove(pos);
                        let sx = read_vec_reg(a, s, XMM_SCRATCH_A);
                        commit_vec(a, d, sx);
                        cur_dst = s;
                    }
                    commit_vec(a, d0, XMM_SCRATCH_B);
                } else {
                    read_gpr_into(a, s0, SCRATCH_B);
                    let mut cur_dst = s0;
                    while let Some(pos) = pending.iter().position(|&(d, _, _)| d == cur_dst) {
                        let (d, s, _) = pending.swap_remove(pos);
                        let sr = read_gpr_reg(a, s, SCRATCH_A);
                        commit_gpr(a, d, sr);
                        cur_dst = s;
                    }
                    commit_gpr(a, d0, SCRATCH_B);
                }
            }
        }
    };

    // Per-block emission stats for natural-loop diagnostics
    struct BlkEmitStats {
        insts: usize,
        bytes: usize,
        first_span: u32,
        spills: usize,
        const_remat: usize,
        const_remat_vals: Vec<u64>,
        checks: usize,
        calls: Vec<String>,
        span_entries: Vec<flint_ir::LoopLineCost>,
    }
    let mut blk_stats: Vec<BlkEmitStats> = (0..n_blocks)
        .map(|_| BlkEmitStats {
            insts: 0,
            bytes: 0,
            first_span: 0,
            spills: 0,
            const_remat: 0,
            const_remat_vals: Vec::new(),
            checks: 0,
            calls: Vec::new(),
            span_entries: Vec::new(),
        })
        .collect();

    // 8. Emit Basic Blocks
    for (bi, blk) in f.blocks.iter().enumerate() {
        a.bind(bb_labels[bi]);
        let mut last_blk_span = 0u32;
        for (ii, inst) in blk.insts.iter().enumerate() {
            let inst_span = opt_report
                .and_then(|r| {
                    inst.dst()
                        .and_then(|(d, _)| r.val_spans.get(&d.0).copied())
                        .or_else(|| {
                            inst.uses()
                                .into_iter()
                                .rev()
                                .find_map(|u| r.val_spans.get(&u.0).copied())
                        })
                })
                .unwrap_or(0);
            if inst_span > 0 {
                if blk_stats[bi].first_span == 0 {
                    blk_stats[bi].first_span = inst_span;
                }
                last_blk_span = inst_span;
            }
            if skip_inst[bi][ii] {
                continue;
            }
            if inst_span > 0 {
                let rel = (a.code.len() - fn_start_byte) as u32;
                if pc_span_map.last().map(|&(_, s)| s) != Some(inst_span) {
                    pc_span_map.push((rel, inst_span));
                }
            }
            let before_insts = a.inst_count;
            let before_bytes = a.code.len();
            cur_const_remat.set(0);
            cur_const_vals.borrow_mut().clear();
            cur_spills.set(0);
            let touches_stack_slot = matches!(
                inst,
                SsaInst::SlotLoad { slot, .. } | SsaInst::SlotStore { slot, .. }
                    if slot_stack_off[slot.0 as usize].is_some()
            );
            let touches_folded_stack = touches_stack_slot
                || inst
                    .dst()
                    .is_some_and(|(d, _)| matches!(val_home[d.0 as usize], ValHome::Stack(_)))
                || inst
                    .uses()
                    .iter()
                    .any(|u| matches!(val_home[u.0 as usize], ValHome::Stack(_)));
            if let SsaInst::ConstF64 { bits, .. } = inst {
                if *bits > u32::MAX as u64 {
                    cur_const_remat.set(1);
                    cur_const_vals.borrow_mut().push(*bits);
                }
            }
            let inst_call = call_inst_name(inst);
            let inst_is_check = matches!(inst, SsaInst::Check { .. });
            match inst {
                SsaInst::ConstI64 { dst, val } => {
                    let rd = dst_gpr_for(*dst, SCRATCH_A);
                    a.mov_imm64(rd, *val);
                    commit_gpr(a, *dst, rd);
                }
                SsaInst::ConstF32 { dst, bits } => {
                    let xd = dst_vec_for(*dst, XMM_SCRATCH_A);
                    if *bits == 0 {
                        a.xorps(xd, xd);
                    } else {
                        a.mov_r32_imm32(SCRATCH_A, *bits);
                        a.movd_x_r32(xd, SCRATCH_A);
                    }
                    commit_vec(a, *dst, xd);
                }
                SsaInst::ConstF64 { dst, bits } => {
                    let xd = dst_vec_for(*dst, XMM_SCRATCH_A);
                    if *bits == 0 {
                        a.xorpd(xd, xd);
                    } else {
                        a.mov_imm64(SCRATCH_A, *bits);
                        a.movq_x_r64(xd, SCRATCH_A);
                    }
                    commit_vec(a, *dst, xd);
                }
                SsaInst::StrPtr { dst, str_idx } => {
                    let rd = dst_gpr_for(*dst, SCRATCH_A);
                    a.lea_rip_rodata(rd, str_offs[*str_idx as usize]);
                    commit_gpr(a, *dst, rd);
                }
                SsaInst::Alloca { dst, .. } => {
                    let rd = dst_gpr_for(*dst, SCRATCH_A);
                    a.lea_rbp_disp(rd, alloca_off[dst.0 as usize]);
                    commit_gpr(a, *dst, rd);
                }
                SsaInst::Alloc { dst, size } => {
                    read_gpr_into(a, *size, c_arg_gprs(a)[0]);
                    if uses_ymm_zmm {
                        a.vzeroupper();
                    }
                    call_libc(a, "malloc");
                    commit_gpr(a, *dst, RAX);
                }
                SsaInst::AllocZero {
                    dst,
                    count,
                    elem_size,
                } => {
                    marshal_gpr_call_args(a, c_arg_gprs(a), &[*count, *elem_size], &val_home, &const_reg)?;
                    if uses_ymm_zmm {
                        a.vzeroupper();
                    }
                    call_libc(a, "calloc");
                    commit_gpr(a, *dst, RAX);
                }
                SsaInst::MemCopy {
                    dst_ptr,
                    src_ptr,
                    bytes,
                } => {
                    marshal_gpr_call_args(a, c_arg_gprs(a), &[*dst_ptr, *src_ptr, *bytes], &val_home, &const_reg)?;
                    if uses_ymm_zmm {
                        a.vzeroupper();
                    }
                    call_libc(a, "memcpy");
                }
                SsaInst::MemSet {
                    dst_ptr,
                    byte_val,
                    bytes,
                } => {
                    marshal_gpr_call_args(a, c_arg_gprs(a), &[*dst_ptr, *byte_val, *bytes], &val_home, &const_reg)?;
                    if uses_ymm_zmm {
                        a.vzeroupper();
                    }
                    call_libc(a, "memset");
                }
                SsaInst::Free { ptr } => {
                    read_gpr_into(a, *ptr, c_arg_gprs(a)[0]);
                    if uses_ymm_zmm {
                        a.vzeroupper();
                    }
                    call_libc(a, "free");
                }
                SsaInst::ClockNowNs { dst } => {
                    if uses_ymm_zmm {
                        a.vzeroupper();
                    }
                    a.call_label(rt.clock_now_ns);
                    commit_gpr(a, *dst, RAX);
                }
                SsaInst::PrintU64 { val } => {
                    read_gpr_into(a, *val, RDI);
                    if uses_ymm_zmm {
                        a.vzeroupper();
                    }
                    a.call_label(rt.print_u64);
                }
                SsaInst::PrintF64 { val } => {
                    read_vec_into(a, *val, 0);
                    if uses_ymm_zmm {
                        a.vzeroupper();
                    }
                    a.call_label(rt.print_f64);
                }
                SsaInst::PrintStr { ptr, len } => {
                    marshal_gpr_call_args(a, &ARG_GPRS, &[*ptr, *len], &val_home, &const_reg)?;
                    if uses_ymm_zmm {
                        a.vzeroupper();
                    }
                    a.call_label(rt.print_str);
                }
                SsaInst::ArgvPath { dst } => {
                    let aoff = argv_off.ok_or("ArgvPath outside main")?;
                    let rd = dst_gpr_for(*dst, SCRATCH_A);
                    a.load_rbp64(SCRATCH_B, aoff);
                    a.load_mem64(rd, SCRATCH_B, 8); // argv[1]
                    commit_gpr(a, *dst, rd);
                }
                SsaInst::ArgvThreads { dst } => {
                    let aoff = argv_off.ok_or("ArgvThreads outside main")?;
                    a.load_rbp64(RDI, aoff); // argv
                    a.load_rbp64(RSI, aoff + 8); // argc
                    if uses_ymm_zmm {
                        a.vzeroupper();
                    }
                    a.call_label(rt.parse_threads);
                    commit_gpr(a, *dst, RAX);
                }
                SsaInst::MmapFile {
                    out_pair_ptr,
                    path_ptr,
                } => {
                    marshal_gpr_call_args(a, &ARG_GPRS, &[*path_ptr, *out_pair_ptr], &val_home, &const_reg)?;
                    if uses_ymm_zmm {
                        a.vzeroupper();
                    }
                    a.call_label(rt.mmap_file);
                }
                SsaInst::RunSliceJobs {
                    callee,
                    jobs_ptr,
                    count,
                } => {
                    let (runner_lbl, _) = rt.run_jobs[callee];
                    marshal_gpr_call_args(a, &ARG_GPRS, &[*jobs_ptr, *count], &val_home, &const_reg)?;
                    if uses_ymm_zmm {
                        a.vzeroupper();
                    }
                    a.call_label(runner_lbl);
                }
                SsaInst::SpawnThread {
                    dst_tid,
                    callee,
                    env_ptr,
                } => {
                    read_gpr_into(a, *env_ptr, RSI);
                    let lbl = *fn_labels
                        .get(callee)
                        .ok_or_else(|| format!("unknown spawn worker `{callee}`"))?;
                    a.lea_rip_label(RDI, lbl);
                    if uses_ymm_zmm {
                        a.vzeroupper();
                    }
                    a.call_label(rt.spawn_thread);
                    commit_gpr(a, *dst_tid, RAX);
                }
                SsaInst::JoinThread { tid } => {
                    read_gpr_into(a, *tid, RDI);
                    a.xor_reg(RSI, RSI);
                    if uses_ymm_zmm {
                        a.vzeroupper();
                    }
                    if a.windows {
                        a.call_label(rt.win.join_thread);
                    } else {
                        a.call_import("pthread_join");
                    }
                }
                SsaInst::Check { cond, id } => {
                    let ok_lbl = a.new_label(format!("{}_chk_{id}", f.name));
                    let rc = read_gpr_reg(a, *cond, SCRATCH_A);
                    a.test_reg(rc, rc);
                    a.jcc(Cc::Ne, ok_lbl);
                    a.mov_imm64(RDI, (*id).max(1) as u64);
                    if a.windows {
                        if *id % 256 == 0 {
                            // Shells often keep only the low byte of an exit code.
                            a.mov_imm64(RDI, *id as u64 + 1);
                        }
                        a.call_label(rt.win.check_failed);
                    } else {
                        a.mov_imm64(RAX, 60);
                        a.syscall();
                    }
                    a.bind(ok_lbl);
                }
                SsaInst::Not { dst, val } => {
                    let rv = read_gpr_reg(a, *val, SCRATCH_A);
                    let rd = dst_gpr_for(*dst, SCRATCH_A);
                    a.test_reg(rv, rv);
                    a.setcc_zext(rd, Cc::E);
                    commit_gpr(a, *dst, rd);
                }
                SsaInst::Select {
                    dst,
                    cond,
                    if_true,
                    if_false,
                } => {
                    // 1. Set EFLAGS via fused `cmp` or `test`
                    let cc = if let Some(&(op, lhs, rhs)) = fused_select_cmp.get(&(bi, ii)) {
                        emit_int_cmp(a, lhs, rhs, &val_home, &val_const, &read_gpr_reg);
                        cmp_op_to_cc(op).unwrap()
                    } else {
                        let rc = read_gpr_reg(a, *cond, SCRATCH_A);
                        a.test_reg(rc, rc);
                        Cc::Ne
                    };
                    // 2. Load operands without touching EFLAGS, then emit branchless `cmovcc`!
                    let out_r = dst_gpr_for(*dst, SCRATCH_A);
                    let mut rt = read_gpr_reg_noflags(a, *if_true, SCRATCH_B);
                    if rt == out_r {
                        a.mov_reg(SCRATCH_B, rt);
                        rt = SCRATCH_B;
                    }
                    read_gpr_into_noflags(a, *if_false, out_r);
                    a.cmovcc_r_r(cc, out_r, rt);
                    commit_gpr(a, *dst, out_r);
                }
                SsaInst::FSelect {
                    dst,
                    ty,
                    cond,
                    if_true,
                    if_false,
                } => {
                    let skip_lbl = a.new_label("fsel_skip");
                    let rc = read_gpr_reg(a, *cond, SCRATCH_A);
                    let xd = dst_vec_for(*dst, XMM_SCRATCH_A);
                    let mut xt = read_vec_reg(a, *if_true, XMM_SCRATCH_B);
                    if xt == xd {
                        move_vec_reg(a, XMM_SCRATCH_B, xt, *ty);
                        xt = XMM_SCRATCH_B;
                    }
                    read_vec_into(a, *if_false, xd);
                    a.test_reg(rc, rc);
                    a.jcc(Cc::E, skip_lbl);
                    match ty {
                        SsaTy::F32 => a.movss_x_x(xd, xt),
                        SsaTy::F64 => a.movsd_x_x(xd, xt),
                        _ => move_vec_reg(a, xd, xt, *ty),
                    }
                    a.bind(skip_lbl);
                    commit_vec(a, *dst, xd);
                }
                SsaInst::BinOp { dst, op, lhs, rhs } => {
                    let rd = dst_gpr_for(*dst, SCRATCH_A);
                    let lc = val_const[lhs.0 as usize];
                    let rc = val_const[rhs.0 as usize];
                    let lh = val_home[lhs.0 as usize];
                    let rh = val_home[rhs.0 as usize];
                    let dh = val_home[dst.0 as usize];
                    match op {
                        SsaBinOp::Add => {
                            if let (ValHome::Stack(dd), ValHome::Stack(ld), Some(k)) =
                                (dh, lh, rc.and_then(|v| i32::try_from(v).ok()))
                            {
                                if dd == ld {
                                    if k != 0 {
                                        a.add_rbp64_imm32(dd, k);
                                    }
                                    continue;
                                }
                            }
                            if let Some(k) = rc.and_then(|v| i32::try_from(v).ok()) {
                                read_gpr_into(a, *lhs, rd);
                                if k != 0 {
                                    a.add_imm32(rd, k);
                                }
                            } else if let Some(k) = lc.and_then(|v| i32::try_from(v).ok()) {
                                read_gpr_into(a, *rhs, rd);
                                if k != 0 {
                                    a.add_imm32(rd, k);
                                }
                            } else if let (ValHome::Reg(rl), ValHome::Stack(disp)) = (lh, rh) {
                                a.mov_reg(rd, rl);
                                a.add_r_rbp64(rd, disp);
                            } else if let (ValHome::Stack(disp), ValHome::Reg(rr)) = (lh, rh) {
                                a.mov_reg(rd, rr);
                                a.add_r_rbp64(rd, disp);
                            } else {
                                let rl = read_gpr_reg(a, *lhs, SCRATCH_A);
                                let rr = read_gpr_reg(a, *rhs, SCRATCH_B);
                                if rd == rr && rd != rl {
                                    a.add_reg(rd, rl);
                                } else {
                                    a.mov_reg(rd, rl);
                                    a.add_reg(rd, rr);
                                }
                            }
                        }
                        SsaBinOp::Sub => {
                            if let (ValHome::Stack(dd), ValHome::Stack(ld), Some(k)) =
                                (dh, lh, rc.and_then(|v| i32::try_from(v).ok()))
                            {
                                if dd == ld {
                                    if k != 0 {
                                        a.sub_rbp64_imm32(dd, k);
                                    }
                                    continue;
                                }
                            }
                            if let Some(k) = rc.and_then(|v| i32::try_from(v).ok()) {
                                read_gpr_into(a, *lhs, rd);
                                if k != 0 {
                                    a.sub_imm32(rd, k);
                                }
                            } else if let (ValHome::Reg(rl), ValHome::Stack(disp)) = (lh, rh) {
                                a.mov_reg(rd, rl);
                                a.sub_r_rbp64(rd, disp);
                            } else {
                                let rl = read_gpr_reg(a, *lhs, SCRATCH_A);
                                let rr = read_gpr_reg(a, *rhs, SCRATCH_B);
                                if rd == rr && rd != rl {
                                    a.mov_reg(SCRATCH_A, rl);
                                    a.sub_reg(SCRATCH_A, rr);
                                    a.mov_reg(rd, SCRATCH_A);
                                } else {
                                    a.mov_reg(rd, rl);
                                    a.sub_reg(rd, rr);
                                }
                            }
                        }
                        SsaBinOp::Mul => {
                            if let Some(k) = rc.and_then(|v| i32::try_from(v).ok()) {
                                let rl = read_gpr_reg(a, *lhs, SCRATCH_A);
                                a.imul_imm32(rd, rl, k);
                            } else if let Some(k) = lc.and_then(|v| i32::try_from(v).ok()) {
                                let rr = read_gpr_reg(a, *rhs, SCRATCH_A);
                                a.imul_imm32(rd, rr, k);
                            } else if let (ValHome::Reg(rl), ValHome::Stack(disp)) = (lh, rh) {
                                a.mov_reg(rd, rl);
                                a.imul_r_rbp64(rd, disp);
                            } else if let (ValHome::Stack(disp), ValHome::Reg(rr)) = (lh, rh) {
                                a.mov_reg(rd, rr);
                                a.imul_r_rbp64(rd, disp);
                            } else {
                                let rl = read_gpr_reg(a, *lhs, SCRATCH_A);
                                let rr = read_gpr_reg(a, *rhs, SCRATCH_B);
                                if rd == rr && rd != rl {
                                    a.imul_reg(rd, rl);
                                } else {
                                    a.mov_reg(rd, rl);
                                    a.imul_reg(rd, rr);
                                }
                            }
                        }
                        SsaBinOp::UMulHi => {
                            read_gpr_into(a, *rhs, SCRATCH_B);
                            read_gpr_into(a, *lhs, RAX);
                            a.mul_reg(SCRATCH_B);
                            a.mov_reg(rd, RDX);
                        }
                        SsaBinOp::UDiv => {
                            read_gpr_into(a, *rhs, SCRATCH_B);
                            read_gpr_into(a, *lhs, RAX);
                            a.xor_reg(RDX, RDX);
                            a.div_reg(SCRATCH_B);
                            a.mov_reg(rd, RAX);
                        }
                        SsaBinOp::URem => {
                            read_gpr_into(a, *rhs, SCRATCH_B);
                            read_gpr_into(a, *lhs, RAX);
                            a.xor_reg(RDX, RDX);
                            a.div_reg(SCRATCH_B);
                            a.mov_reg(rd, RDX);
                        }
                        SsaBinOp::SDiv => {
                            read_gpr_into(a, *rhs, SCRATCH_B);
                            read_gpr_into(a, *lhs, RAX);
                            a.cqo();
                            a.idiv_reg(SCRATCH_B);
                            a.mov_reg(rd, RAX);
                        }
                        SsaBinOp::SRem => {
                            read_gpr_into(a, *rhs, SCRATCH_B);
                            read_gpr_into(a, *lhs, RAX);
                            a.cqo();
                            a.idiv_reg(SCRATCH_B);
                            a.mov_reg(rd, RDX);
                        }
                        SsaBinOp::BitAnd => {
                            if let Some(k) = rc.and_then(|v| i32::try_from(v).ok()) {
                                read_gpr_into(a, *lhs, rd);
                                a.and_imm32(rd, k);
                            } else if let Some(k) = lc.and_then(|v| i32::try_from(v).ok()) {
                                read_gpr_into(a, *rhs, rd);
                                a.and_imm32(rd, k);
                            } else if let (ValHome::Reg(rl), ValHome::Stack(disp)) = (lh, rh) {
                                a.mov_reg(rd, rl);
                                a.and_r_rbp64(rd, disp);
                            } else if let (ValHome::Stack(disp), ValHome::Reg(rr)) = (lh, rh) {
                                a.mov_reg(rd, rr);
                                a.and_r_rbp64(rd, disp);
                            } else {
                                let rl = read_gpr_reg(a, *lhs, SCRATCH_A);
                                let rr = read_gpr_reg(a, *rhs, SCRATCH_B);
                                if rd == rr && rd != rl {
                                    a.and_reg(rd, rl);
                                } else {
                                    a.mov_reg(rd, rl);
                                    a.and_reg(rd, rr);
                                }
                            }
                        }
                        SsaBinOp::BitOr => {
                            if let Some(k) = rc.and_then(|v| i32::try_from(v).ok()) {
                                read_gpr_into(a, *lhs, rd);
                                a.or_imm32(rd, k);
                            } else if let Some(k) = lc.and_then(|v| i32::try_from(v).ok()) {
                                read_gpr_into(a, *rhs, rd);
                                a.or_imm32(rd, k);
                            } else if let (ValHome::Reg(rl), ValHome::Stack(disp)) = (lh, rh) {
                                a.mov_reg(rd, rl);
                                a.or_r_rbp64(rd, disp);
                            } else if let (ValHome::Stack(disp), ValHome::Reg(rr)) = (lh, rh) {
                                a.mov_reg(rd, rr);
                                a.or_r_rbp64(rd, disp);
                            } else {
                                let rl = read_gpr_reg(a, *lhs, SCRATCH_A);
                                let rr = read_gpr_reg(a, *rhs, SCRATCH_B);
                                if rd == rr && rd != rl {
                                    a.or_reg(rd, rl);
                                } else {
                                    a.mov_reg(rd, rl);
                                    a.or_reg(rd, rr);
                                }
                            }
                        }
                        SsaBinOp::BitXor => {
                            if let Some(k) = rc.and_then(|v| i32::try_from(v).ok()) {
                                read_gpr_into(a, *lhs, rd);
                                a.xor_imm32(rd, k);
                            } else if let Some(k) = lc.and_then(|v| i32::try_from(v).ok()) {
                                read_gpr_into(a, *rhs, rd);
                                a.xor_imm32(rd, k);
                            } else if let (ValHome::Reg(rl), ValHome::Stack(disp)) = (lh, rh) {
                                a.mov_reg(rd, rl);
                                a.xor_r_rbp64(rd, disp);
                            } else if let (ValHome::Stack(disp), ValHome::Reg(rr)) = (lh, rh) {
                                a.mov_reg(rd, rr);
                                a.xor_r_rbp64(rd, disp);
                            } else {
                                let rl = read_gpr_reg(a, *lhs, SCRATCH_A);
                                let rr = read_gpr_reg(a, *rhs, SCRATCH_B);
                                if rd == rr && rd != rl {
                                    a.xor_reg(rd, rl);
                                } else {
                                    a.mov_reg(rd, rl);
                                    a.xor_reg(rd, rr);
                                }
                            }
                        }
                        SsaBinOp::Shl => {
                            if let Some(k) = rc {
                                read_gpr_into(a, *lhs, rd);
                                a.shl_imm(rd, (k & 63) as u8);
                            } else {
                                read_gpr_into(a, *lhs, SCRATCH_A);
                                read_gpr_into(a, *rhs, RCX);
                                a.shl_cl(SCRATCH_A);
                                a.mov_reg(rd, SCRATCH_A);
                            }
                        }
                        SsaBinOp::Shr => {
                            if let Some(k) = rc {
                                read_gpr_into(a, *lhs, rd);
                                a.shr_imm(rd, (k & 63) as u8);
                            } else {
                                read_gpr_into(a, *lhs, SCRATCH_A);
                                read_gpr_into(a, *rhs, RCX);
                                a.shr_cl(SCRATCH_A);
                                a.mov_reg(rd, SCRATCH_A);
                            }
                        }
                        SsaBinOp::AShr => {
                            if let Some(k) = rc {
                                read_gpr_into(a, *lhs, rd);
                                a.sar_imm(rd, (k & 63) as u8);
                            } else {
                                read_gpr_into(a, *lhs, SCRATCH_A);
                                read_gpr_into(a, *rhs, RCX);
                                a.sar_cl(SCRATCH_A);
                                a.mov_reg(rd, SCRATCH_A);
                            }
                        }
                        SsaBinOp::Eq
                        | SsaBinOp::Ne
                        | SsaBinOp::Lt
                        | SsaBinOp::Le
                        | SsaBinOp::Gt
                        | SsaBinOp::Ge
                        | SsaBinOp::SLt
                        | SsaBinOp::SLe
                        | SsaBinOp::SGt
                        | SsaBinOp::SGe => {
                            emit_int_cmp(a, *lhs, *rhs, &val_home, &val_const, &read_gpr_reg);
                            a.setcc_zext(rd, cmp_op_to_cc(*op).unwrap());
                        }
                    }
                    commit_gpr(a, *dst, rd);
                }
                SsaInst::FBinOp {
                    dst,
                    op,
                    ty,
                    lhs,
                    rhs,
                } => {
                    let xd = dst_vec_for(*dst, XMM_SCRATCH_A);
                    let xl = read_vec_reg(a, *lhs, XMM_SCRATCH_A);
                    let xr = read_vec_reg(a, *rhs, XMM_SCRATCH_B);
                    let is_comm = matches!(op, SsaFBinOp::Add | SsaFBinOp::Mul);
                    let (target, src) = if xd == xr && xd != xl {
                        if is_comm {
                            (xd, xl)
                        } else {
                            move_scalar_fp(a, XMM_SCRATCH_C, xl, *ty);
                            (XMM_SCRATCH_C, xr)
                        }
                    } else {
                        move_scalar_fp(a, xd, xl, *ty);
                        (xd, xr)
                    };
                    match (*ty, op) {
                        (SsaTy::F32, SsaFBinOp::Add) => a.addss(target, src),
                        (SsaTy::F32, SsaFBinOp::Sub) => a.subss(target, src),
                        (SsaTy::F32, SsaFBinOp::Mul) => a.mulss(target, src),
                        (SsaTy::F32, SsaFBinOp::Div) => a.divss(target, src),
                        (SsaTy::F32, SsaFBinOp::Min) => a.minss(target, src),
                        (SsaTy::F32, SsaFBinOp::Max) => a.maxss(target, src),
                        (_, SsaFBinOp::Add) => a.addsd(target, src),
                        (_, SsaFBinOp::Sub) => a.subsd(target, src),
                        (_, SsaFBinOp::Mul) => a.mulsd(target, src),
                        (_, SsaFBinOp::Div) => a.divsd(target, src),
                        (_, SsaFBinOp::Min) => a.minsd(target, src),
                        (_, SsaFBinOp::Max) => a.maxsd(target, src),
                        _ => return Err(format!("x86-64: unsupported scalar FBinOp {op:?}")),
                    }
                    commit_vec(a, *dst, target);
                }
                SsaInst::FCmp {
                    dst,
                    op,
                    ty,
                    lhs,
                    rhs,
                } => {
                    let xl = read_vec_reg(a, *lhs, XMM_SCRATCH_A);
                    let xr = read_vec_reg(a, *rhs, XMM_SCRATCH_B);
                    let rd = dst_gpr_for(*dst, SCRATCH_A);
                    let emit_ucomi = |a: &mut X64Asm, x1: u8, x2: u8| {
                        if *ty == SsaTy::F32 {
                            a.ucomiss(x1, x2);
                        } else {
                            a.ucomisd(x1, x2);
                        }
                    };
                    match op {
                        SsaFCmpOp::Gt => {
                            emit_ucomi(a, xl, xr);
                            a.setcc_zext(rd, Cc::A);
                        }
                        SsaFCmpOp::Ge => {
                            emit_ucomi(a, xl, xr);
                            a.setcc_zext(rd, Cc::Ae);
                        }
                        SsaFCmpOp::Lt => {
                            // Swap operands so unordered NaN yields CF=1 -> `seta` is 0!
                            emit_ucomi(a, xr, xl);
                            a.setcc_zext(rd, Cc::A);
                        }
                        SsaFCmpOp::Le => {
                            emit_ucomi(a, xr, xl);
                            a.setcc_zext(rd, Cc::Ae);
                        }
                        SsaFCmpOp::Eq => {
                            // ZF=1 AND PF=0
                            emit_ucomi(a, xl, xr);
                            a.setcc_zext(SCRATCH_A, Cc::E);
                            a.setcc_zext(SCRATCH_B, Cc::Np);
                            a.and_reg(SCRATCH_A, SCRATCH_B);
                            a.mov_reg(rd, SCRATCH_A);
                        }
                        SsaFCmpOp::Ne => {
                            // ZF=0 OR PF=1
                            emit_ucomi(a, xl, xr);
                            a.setcc_zext(SCRATCH_A, Cc::Ne);
                            a.setcc_zext(SCRATCH_B, Cc::P);
                            a.or_reg(SCRATCH_A, SCRATCH_B);
                            a.mov_reg(rd, SCRATCH_A);
                        }
                    }
                    commit_gpr(a, *dst, rd);
                }
                SsaInst::FUnary { dst, op, ty, val } => {
                    let xv = read_vec_reg(a, *val, XMM_SCRATCH_A);
                    let xd = dst_vec_for(*dst, XMM_SCRATCH_A);
                    match (*ty, op) {
                        (SsaTy::F32, SsaFUnaryOp::Sqrt) => a.sqrtss(xd, xv),
                        (_, SsaFUnaryOp::Sqrt) => a.sqrtsd(xd, xv),
                        (SsaTy::F32, SsaFUnaryOp::Floor) => a.roundss(xd, xv, 1),
                        (_, SsaFUnaryOp::Floor) => a.roundsd(xd, xv, 1),
                        (SsaTy::F32, SsaFUnaryOp::Ceil) => a.roundss(xd, xv, 2),
                        (_, SsaFUnaryOp::Ceil) => a.roundsd(xd, xv, 2),
                        (SsaTy::F32, SsaFUnaryOp::Round) => a.roundss(xd, xv, 0),
                        (_, SsaFUnaryOp::Round) => a.roundsd(xd, xv, 0),
                        (SsaTy::F32, SsaFUnaryOp::Trunc) => a.roundss(xd, xv, 3),
                        (_, SsaFUnaryOp::Trunc) => a.roundsd(xd, xv, 3),
                        (SsaTy::F32, SsaFUnaryOp::Neg) => {
                            a.movss_x_x(xd, xv);
                            a.mov_r32_imm32(SCRATCH_A, 0x8000_0000);
                            a.movd_x_r32(XMM_SCRATCH_C, SCRATCH_A);
                            a.xorps(xd, XMM_SCRATCH_C);
                        }
                        (_, SsaFUnaryOp::Neg) => {
                            a.movsd_x_x(xd, xv);
                            a.mov_imm64(SCRATCH_A, 0x8000_0000_0000_0000);
                            a.movq_x_r64(XMM_SCRATCH_C, SCRATCH_A);
                            a.xorpd(xd, XMM_SCRATCH_C);
                        }
                        (SsaTy::F32, SsaFUnaryOp::Abs) => {
                            a.movss_x_x(xd, xv);
                            a.mov_r32_imm32(SCRATCH_A, 0x7FFF_FFFF);
                            a.movd_x_r32(XMM_SCRATCH_C, SCRATCH_A);
                            a.andps(xd, XMM_SCRATCH_C);
                        }
                        (_, SsaFUnaryOp::Abs) => {
                            a.movsd_x_x(xd, xv);
                            a.mov_imm64(SCRATCH_A, 0x7FFF_FFFF_FFFF_FFFF);
                            a.movq_x_r64(XMM_SCRATCH_C, SCRATCH_A);
                            a.andpd(xd, XMM_SCRATCH_C);
                        }
                    }
                    commit_vec(a, *dst, xd);
                }
                SsaInst::FMadd {
                    dst,
                    ty,
                    a: va,
                    b: vb,
                    c: vc,
                } => {
                    for (v, x) in [(va, XMM_SCRATCH_A), (vb, XMM_SCRATCH_B), (vc, XMM_SCRATCH_C)] {
                        read_vec_into(a, *v, x);
                    }
                    let is_f32 = *ty == SsaTy::F32;
                    let slow = if is_f32 { rt.fma.f32x1 } else { rt.fma.f64x1 };
                    let r = emit_fused_mul_add(a, 1, is_f32, slow, uses_ymm_zmm, rt.fma.has_flag);
                    commit_vec(a, *dst, r);
                }
                SsaInst::FCast { dst, kind, val } => match kind {
                    SsaFCastKind::I64ToF32 => {
                        let rg = read_gpr_reg(a, *val, SCRATCH_A);
                        let xd = dst_vec_for(*dst, XMM_SCRATCH_A);
                        a.cvtsi2ss_r64(xd, rg);
                        commit_vec(a, *dst, xd);
                    }
                    SsaFCastKind::I64ToF64 => {
                        let rg = read_gpr_reg(a, *val, SCRATCH_A);
                        let xd = dst_vec_for(*dst, XMM_SCRATCH_A);
                        a.cvtsi2sd_r64(xd, rg);
                        commit_vec(a, *dst, xd);
                    }
                    SsaFCastKind::U64ToF32 | SsaFCastKind::U64ToF64 => {
                        let hi_lbl = a.new_label("u64_to_fp_hi");
                        let done_lbl = a.new_label("u64_to_fp_done");
                        let rg = read_gpr_reg(a, *val, SCRATCH_A);
                        let xd = dst_vec_for(*dst, XMM_SCRATCH_A);
                        let is_f32 = *kind == SsaFCastKind::U64ToF32;
                        a.test_reg(rg, rg);
                        a.jcc(Cc::S, hi_lbl);
                        if is_f32 {
                            a.cvtsi2ss_r64(xd, rg);
                        } else {
                            a.cvtsi2sd_r64(xd, rg);
                        }
                        a.jmp(done_lbl);
                        a.bind(hi_lbl);
                        a.mov_reg(SCRATCH_B, rg);
                        a.mov_reg(SCRATCH_A, rg);
                        a.shr_imm(SCRATCH_A, 1);
                        a.and_imm32(SCRATCH_B, 1);
                        a.or_reg(SCRATCH_A, SCRATCH_B);
                        if is_f32 {
                            a.cvtsi2ss_r64(xd, SCRATCH_A);
                            a.addss(xd, xd);
                        } else {
                            a.cvtsi2sd_r64(xd, SCRATCH_A);
                            a.addsd(xd, xd);
                        }
                        a.bind(done_lbl);
                        commit_vec(a, *dst, xd);
                    }
                    SsaFCastKind::F32ToI64 => {
                        let xv = read_vec_reg(a, *val, XMM_SCRATCH_A);
                        let rd = dst_gpr_for(*dst, SCRATCH_A);
                        a.cvttss2si_r64(rd, xv);
                        commit_gpr(a, *dst, rd);
                    }
                    SsaFCastKind::F64ToI64 => {
                        let xv = read_vec_reg(a, *val, XMM_SCRATCH_A);
                        let rd = dst_gpr_for(*dst, SCRATCH_A);
                        a.cvttsd2si_r64(rd, xv);
                        commit_gpr(a, *dst, rd);
                    }
                    SsaFCastKind::F32ToU64 | SsaFCastKind::F64ToU64 => {
                        let hi_lbl = a.new_label("fp_to_u64_hi");
                        let done_lbl = a.new_label("fp_to_u64_done");
                        let xv = read_vec_reg(a, *val, XMM_SCRATCH_A);
                        let rd = dst_gpr_for(*dst, SCRATCH_A);
                        let is_f32 = *kind == SsaFCastKind::F32ToU64;
                        if is_f32 {
                            a.mov_r32_imm32(SCRATCH_B, 0x5F00_0000); // 2^63 as f32
                            a.movd_x_r32(XMM_SCRATCH_C, SCRATCH_B);
                            a.ucomiss(xv, XMM_SCRATCH_C);
                        } else {
                            a.mov_imm64(SCRATCH_B, 0x43E0_0000_0000_0000); // 2^63 as f64
                            a.movq_x_r64(XMM_SCRATCH_C, SCRATCH_B);
                            a.ucomisd(xv, XMM_SCRATCH_C);
                        }
                        a.jcc(Cc::Ae, hi_lbl);
                        if is_f32 {
                            a.cvttss2si_r64(rd, xv);
                        } else {
                            a.cvttsd2si_r64(rd, xv);
                        }
                        a.jmp(done_lbl);
                        a.bind(hi_lbl);
                        if is_f32 {
                            a.movss_x_x(XMM_SCRATCH_B, xv);
                            a.subss(XMM_SCRATCH_B, XMM_SCRATCH_C);
                            a.cvttss2si_r64(rd, XMM_SCRATCH_B);
                        } else {
                            a.movsd_x_x(XMM_SCRATCH_B, xv);
                            a.subsd(XMM_SCRATCH_B, XMM_SCRATCH_C);
                            a.cvttsd2si_r64(rd, XMM_SCRATCH_B);
                        }
                        a.mov_imm64(SCRATCH_B, 0x8000_0000_0000_0000);
                        a.xor_reg(rd, SCRATCH_B);
                        a.bind(done_lbl);
                        commit_gpr(a, *dst, rd);
                    }
                    SsaFCastKind::F32ToF64 => {
                        let xv = read_vec_reg(a, *val, XMM_SCRATCH_A);
                        let xd = dst_vec_for(*dst, XMM_SCRATCH_A);
                        a.cvtss2sd(xd, xv);
                        commit_vec(a, *dst, xd);
                    }
                    SsaFCastKind::F64ToF32 => {
                        let xv = read_vec_reg(a, *val, XMM_SCRATCH_A);
                        let xd = dst_vec_for(*dst, XMM_SCRATCH_A);
                        a.cvtsd2ss(xd, xv);
                        commit_vec(a, *dst, xd);
                    }
                    SsaFCastKind::F32ToBits => {
                        let xv = read_vec_reg(a, *val, XMM_SCRATCH_A);
                        let rd = dst_gpr_for(*dst, SCRATCH_A);
                        a.movd_r32_x(rd, xv);
                        commit_gpr(a, *dst, rd);
                    }
                    SsaFCastKind::BitsToF32 => {
                        let rg = read_gpr_reg(a, *val, SCRATCH_A);
                        let xd = dst_vec_for(*dst, XMM_SCRATCH_A);
                        a.movd_x_r32(xd, rg);
                        commit_vec(a, *dst, xd);
                    }
                    SsaFCastKind::F64ToBits => {
                        let xv = read_vec_reg(a, *val, XMM_SCRATCH_A);
                        let rd = dst_gpr_for(*dst, SCRATCH_A);
                        a.movq_r64_x(rd, xv);
                        commit_gpr(a, *dst, rd);
                    }
                    SsaFCastKind::BitsToF64 => {
                        let rg = read_gpr_reg(a, *val, SCRATCH_A);
                        let xd = dst_vec_for(*dst, XMM_SCRATCH_A);
                        a.movq_x_r64(xd, rg);
                        commit_vec(a, *dst, xd);
                    }
                },
                SsaInst::SlotLoad { dst, slot, ty } => {
                    let si = slot.0 as usize;
                    if is_fp_or_vec(*ty) {
                        if let Some(sx) = slot_freg[si] {
                            commit_vec(a, *dst, sx);
                        } else {
                            let disp = slot_stack_off[si].unwrap();
                            let xd = dst_vec_for(*dst, XMM_SCRATCH_A);
                            load_vec_rbp(a, xd, disp, *ty);
                            commit_vec(a, *dst, xd);
                        }
                    } else if let Some(sr) = slot_gpr[si] {
                        commit_gpr(a, *dst, sr);
                    } else {
                        let disp = slot_stack_off[si].unwrap();
                        let rd = dst_gpr_for(*dst, SCRATCH_A);
                        a.load_rbp64(rd, disp);
                        commit_gpr(a, *dst, rd);
                    }
                }
                SsaInst::SlotStore { slot, val } => {
                    let si = slot.0 as usize;
                    let sty = f.slots[si];
                    if is_fp_or_vec(sty) {
                        if let Some(dx) = slot_freg[si] {
                            read_vec_into(a, *val, dx);
                        } else {
                            let disp = slot_stack_off[si].unwrap();
                            let sx = read_vec_reg(a, *val, XMM_SCRATCH_A);
                            store_vec_rbp(a, disp, sx, sty);
                        }
                    } else if let Some(dr) = slot_gpr[si] {
                        read_gpr_into(a, *val, dr);
                    } else {
                        let disp = slot_stack_off[si].unwrap();
                        if let Some(k) = val_const[val.0 as usize].and_then(|v| i32::try_from(v).ok()) {
                            a.store_rbp64_imm32(disp, k);
                        } else {
                            let sr = read_gpr_reg(a, *val, SCRATCH_A);
                            a.store_rbp64(disp, sr);
                        }
                    }
                }
                SsaInst::MemLoadU8 { dst, ptr, idx } => {
                    let rp = read_gpr_reg(a, *ptr, SCRATCH_A);
                    let rd = dst_gpr_for(*dst, SCRATCH_A);
                    if let Some(d) = val_const[idx.0 as usize].and_then(|k| i32::try_from(k).ok()) {
                        a.movzx_r64_rm8(rd, rp, d);
                    } else {
                        let ri = read_gpr_reg(a, *idx, SCRATCH_B);
                        a.load_u8_sib(rd, rp, ri);
                    }
                    commit_gpr(a, *dst, rd);
                }
                SsaInst::MemLoadU16 { dst, ptr, idx } => {
                    let rp = read_gpr_reg(a, *ptr, SCRATCH_A);
                    let rd = dst_gpr_for(*dst, SCRATCH_A);
                    if let Some(d) = val_const[idx.0 as usize]
                        .and_then(|k| k.checked_mul(2))
                        .and_then(|k| i32::try_from(k).ok())
                    {
                        a.movzx_r64_rm16(rd, rp, d);
                    } else {
                        let ri = read_gpr_reg(a, *idx, SCRATCH_B);
                        a.load_u16_sib(rd, rp, ri);
                    }
                    commit_gpr(a, *dst, rd);
                }
                SsaInst::MemLoadU32 { dst, ptr, idx } => {
                    let rp = read_gpr_reg(a, *ptr, SCRATCH_A);
                    let rd = dst_gpr_for(*dst, SCRATCH_A);
                    if let Some(d) = val_const[idx.0 as usize]
                        .and_then(|k| k.checked_mul(4))
                        .and_then(|k| i32::try_from(k).ok())
                    {
                        a.load_mem32(rd, rp, d);
                    } else {
                        let ri = read_gpr_reg(a, *idx, SCRATCH_B);
                        a.load_u32_sib(rd, rp, ri);
                    }
                    commit_gpr(a, *dst, rd);
                }
                SsaInst::MemLoadU64 { dst, ptr, idx } => {
                    let rp = read_gpr_reg(a, *ptr, SCRATCH_A);
                    let rd = dst_gpr_for(*dst, SCRATCH_A);
                    if let Some(d) = val_const[idx.0 as usize]
                        .and_then(|k| k.checked_mul(8))
                        .and_then(|k| i32::try_from(k).ok())
                    {
                        a.load_mem64(rd, rp, d);
                    } else {
                        let ri = read_gpr_reg(a, *idx, SCRATCH_B);
                        a.load_u64_sib(rd, rp, ri);
                    }
                    commit_gpr(a, *dst, rd);
                }
                SsaInst::MemLoadF32 { dst, ptr, idx } => {
                    let rp = read_gpr_reg(a, *ptr, SCRATCH_A);
                    let xd = dst_vec_for(*dst, XMM_SCRATCH_A);
                    if let Some(d) = val_const[idx.0 as usize]
                        .and_then(|k| k.checked_mul(4))
                        .and_then(|k| i32::try_from(k).ok())
                    {
                        a.movss_x_m(xd, rp, d);
                    } else {
                        let ri = read_gpr_reg(a, *idx, SCRATCH_B);
                        a.movss_x_sib(xd, rp, ri);
                    }
                    commit_vec(a, *dst, xd);
                }
                SsaInst::MemLoadF64 { dst, ptr, idx } => {
                    let rp = read_gpr_reg(a, *ptr, SCRATCH_A);
                    let xd = dst_vec_for(*dst, XMM_SCRATCH_A);
                    if let Some(d) = val_const[idx.0 as usize]
                        .and_then(|k| k.checked_mul(8))
                        .and_then(|k| i32::try_from(k).ok())
                    {
                        a.movsd_x_m(xd, rp, d);
                    } else {
                        let ri = read_gpr_reg(a, *idx, SCRATCH_B);
                        a.movsd_x_sib(xd, rp, ri);
                    }
                    commit_vec(a, *dst, xd);
                }
                SsaInst::MemStoreU8 { ptr, idx, val } => {
                    emit_gpr_mem_store(a, *ptr, *idx, *val, 0, &val_home, &val_const, &read_gpr_reg);
                }
                SsaInst::MemStoreU16 { ptr, idx, val } => {
                    emit_gpr_mem_store(a, *ptr, *idx, *val, 1, &val_home, &val_const, &read_gpr_reg);
                }
                SsaInst::MemStoreU32 { ptr, idx, val } => {
                    emit_gpr_mem_store(a, *ptr, *idx, *val, 2, &val_home, &val_const, &read_gpr_reg);
                }
                SsaInst::MemStoreU64 { ptr, idx, val } => {
                    emit_gpr_mem_store(a, *ptr, *idx, *val, 3, &val_home, &val_const, &read_gpr_reg);
                }
                SsaInst::MemStoreF32 { ptr, idx, val } => {
                    let rp = read_gpr_reg(a, *ptr, SCRATCH_A);
                    let xv = read_vec_reg(a, *val, XMM_SCRATCH_A);
                    if let Some(d) = val_const[idx.0 as usize]
                        .and_then(|k| k.checked_mul(4))
                        .and_then(|k| i32::try_from(k).ok())
                    {
                        a.movss_m_x(rp, d, xv);
                    } else {
                        let ri = read_gpr_reg(a, *idx, SCRATCH_B);
                        a.movss_sib_x(rp, ri, xv);
                    }
                }
                SsaInst::MemStoreF64 { ptr, idx, val } => {
                    let rp = read_gpr_reg(a, *ptr, SCRATCH_A);
                    let xv = read_vec_reg(a, *val, XMM_SCRATCH_A);
                    if let Some(d) = val_const[idx.0 as usize]
                        .and_then(|k| k.checked_mul(8))
                        .and_then(|k| i32::try_from(k).ok())
                    {
                        a.movsd_m_x(rp, d, xv);
                    } else {
                        let ri = read_gpr_reg(a, *idx, SCRATCH_B);
                        a.movsd_sib_x(rp, ri, xv);
                    }
                }
                SsaInst::SimdSplatU8 { dst, byte } => {
                    let rb = read_gpr_reg(a, *byte, SCRATCH_A);
                    let xd = dst_vec_for(*dst, XMM_SCRATCH_A);
                    a.splat_u8_xmm(xd, rb, XMM_SCRATCH_C);
                    commit_vec(a, *dst, xd);
                }
                SsaInst::SimdLoad16 { dst, ptr, idx } => {
                    let rp = read_gpr_reg(a, *ptr, SCRATCH_A);
                    let ri = read_gpr_reg(a, *idx, SCRATCH_B);
                    let xd = dst_vec_for(*dst, XMM_SCRATCH_A);
                    a.load_xmm_sib(xd, rp, ri);
                    commit_vec(a, *dst, xd);
                }
                SsaInst::SimdEq16 { dst, a: va, b: vb } => {
                    let xa = read_vec_reg(a, *va, XMM_SCRATCH_A);
                    let xb = read_vec_reg(a, *vb, XMM_SCRATCH_B);
                    let xd = dst_vec_for(*dst, XMM_SCRATCH_A);
                    if xd == xb && xd != xa {
                        a.pcmpeqb(xd, xa);
                    } else {
                        a.movaps_x_x(xd, xa);
                        a.pcmpeqb(xd, xb);
                    }
                    commit_vec(a, *dst, xd);
                }
                SsaInst::SimdCountMask16 { dst, mask } => {
                    let xm = read_vec_reg(a, *mask, XMM_SCRATCH_A);
                    let rd = dst_gpr_for(*dst, SCRATCH_A);
                    a.pmovmskb_popcnt(rd, xm);
                    commit_gpr(a, *dst, rd);
                }
                SsaInst::SimdAnyNonzero16 { dst, val } => {
                    let xv = read_vec_reg(a, *val, XMM_SCRATCH_A);
                    let rd = dst_gpr_for(*dst, SCRATCH_A);
                    a.pxor(XMM_SCRATCH_B, XMM_SCRATCH_B);
                    a.pcmpeqb(XMM_SCRATCH_B, xv);
                    a.pmovmskb(rd, XMM_SCRATCH_B);
                    a.cmp_imm32(rd, 0xFFFF);
                    a.setcc_zext(rd, Cc::Ne);
                    commit_gpr(a, *dst, rd);
                }
                SsaInst::SimdSwizzle16 { dst, val, idx } => {
                    let xv = read_vec_reg(a, *val, XMM_SCRATCH_A);
                    let xi = read_vec_reg(a, *idx, XMM_SCRATCH_B);
                    let xd = dst_vec_for(*dst, XMM_SCRATCH_A);
                    let target = if xd == xi && xd != xv {
                        a.movaps_x_x(XMM_SCRATCH_C, xv);
                        XMM_SCRATCH_C
                    } else {
                        a.movaps_x_x(xd, xv);
                        xd
                    };
                    a.pshufb(target, xi);
                    commit_vec(a, *dst, target);
                }
                SsaInst::SimdAlignr16 { dst, hi, lo, imm } => {
                    let xh = read_vec_reg(a, *hi, XMM_SCRATCH_A);
                    let xl = read_vec_reg(a, *lo, XMM_SCRATCH_B);
                    let xd = dst_vec_for(*dst, XMM_SCRATCH_A);
                    if *imm == 0 {
                        a.movaps_x_x(xd, xl);
                        commit_vec(a, *dst, xd);
                    } else if *imm >= 16 {
                        a.movaps_x_x(xd, xh);
                        commit_vec(a, *dst, xd);
                    } else {
                        let target = if xd == xl && xd != xh {
                            a.movaps_x_x(XMM_SCRATCH_C, xh);
                            XMM_SCRATCH_C
                        } else {
                            a.movaps_x_x(xd, xh);
                            xd
                        };
                        a.palignr(target, xl, *imm);
                        commit_vec(a, *dst, target);
                    }
                }
                SsaInst::VecSplat { dst, kind, val } => {
                    let xd = dst_vec_for(*dst, XMM_SCRATCH_A);
                    match kind {
                        VecKind::U8x16 => {
                            return Err("x86-64: VecSplat(U8x16) uses SimdSplatU8".into());
                        }
                        VecKind::I16x8 => {
                            let rv = read_gpr_reg(a, *val, SCRATCH_A);
                            a.movd_x_r32(xd, rv);
                            a.pshuflw(xd, xd, 0x00);
                            a.pshufd(xd, xd, 0x00);
                        }
                        VecKind::F32x4 => {
                            let xv = read_vec_reg(a, *val, XMM_SCRATCH_B);
                            a.movss_x_x(xd, xv);
                            a.shufps(xd, xd, 0x00);
                        }
                        VecKind::F64x2 => {
                            let xv = read_vec_reg(a, *val, XMM_SCRATCH_B);
                            a.movsd_x_x(xd, xv);
                            a.unpcklpd(xd, xd);
                        }
                        VecKind::F32x8 => {
                            let xv = read_vec_reg(a, *val, XMM_SCRATCH_B);
                            a.vbroadcastss_y_x(xd, xv);
                        }
                        VecKind::F64x4 => {
                            let xv = read_vec_reg(a, *val, XMM_SCRATCH_B);
                            a.vbroadcastsd_y_x(xd, xv);
                        }
                        VecKind::U8x32 => {
                            let rb = read_gpr_reg(a, *val, SCRATCH_A);
                            a.movd_x_r32(XMM_SCRATCH_C, rb);
                            a.vpbroadcastb_y_x(xd, XMM_SCRATCH_C);
                        }
                        VecKind::F32x16 => {
                            let xv = read_vec_reg(a, *val, XMM_SCRATCH_B);
                            a.vbroadcastss_z_x(xd, xv);
                        }
                        VecKind::F64x8 => {
                            let xv = read_vec_reg(a, *val, XMM_SCRATCH_B);
                            a.vbroadcastsd_z_x(xd, xv);
                        }
                        VecKind::U8x64 => {
                            let rb = read_gpr_reg(a, *val, SCRATCH_A);
                            a.movd_x_r32(XMM_SCRATCH_C, rb);
                            a.vpbroadcastb_z_x(xd, XMM_SCRATCH_C);
                        }
                    }
                    commit_vec(a, *dst, xd);
                }
                SsaInst::VecLoad {
                    dst,
                    kind,
                    ptr,
                    idx,
                } => {
                    let rp = read_gpr_reg(a, *ptr, SCRATCH_A);
                    let xd = dst_vec_for(*dst, XMM_SCRATCH_A);
                    let scale = vec_elem_scale_log2(*kind);
                    let elem_bytes = 1u64 << scale;
                    if let Some(d) = val_const[idx.0 as usize]
                        .and_then(|k| k.checked_mul(elem_bytes))
                        .and_then(|k| i32::try_from(k).ok())
                    {
                        match kind {
                            VecKind::U8x16 | VecKind::I16x8 | VecKind::F32x4 | VecKind::F64x2 => a.movups_x_m(xd, rp, d),
                            VecKind::F32x8 | VecKind::F64x4 => a.vmovups_y_m(xd, rp, d),
                            VecKind::U8x32 => a.vmovdqu_y_m(xd, rp, d),
                            VecKind::F32x16 | VecKind::F64x8 => a.vmovups_z_m(xd, rp, d),
                            VecKind::U8x64 => a.vmovdqu8_z_m(xd, rp, d),
                        }
                    } else {
                        let ri = read_gpr_reg(a, *idx, SCRATCH_B);
                        match kind {
                            VecKind::U8x16 | VecKind::I16x8 | VecKind::F32x4 | VecKind::F64x2 => a.movups_x_sib(xd, rp, ri, scale),
                            VecKind::F32x8 | VecKind::F64x4 => a.vmovups_y_sib(xd, rp, ri, scale),
                            VecKind::U8x32 => a.vmovdqu_y_sib(xd, rp, ri, scale),
                            VecKind::F32x16 | VecKind::F64x8 => a.vmovups_z_sib(xd, rp, ri, scale),
                            VecKind::U8x64 => a.vmovdqu8_z_sib(xd, rp, ri, scale),
                        }
                    }
                    commit_vec(a, *dst, xd);
                }
                SsaInst::VecStore {
                    kind,
                    ptr,
                    idx,
                    val,
                } => {
                    let rp = read_gpr_reg(a, *ptr, SCRATCH_A);
                    let xv = read_vec_reg(a, *val, XMM_SCRATCH_A);
                    let scale = vec_elem_scale_log2(*kind);
                    let elem_bytes = 1u64 << scale;
                    if let Some(d) = val_const[idx.0 as usize]
                        .and_then(|k| k.checked_mul(elem_bytes))
                        .and_then(|k| i32::try_from(k).ok())
                    {
                        match kind {
                            VecKind::U8x16 | VecKind::I16x8 | VecKind::F32x4 | VecKind::F64x2 => a.movups_m_x(rp, d, xv),
                            VecKind::F32x8 | VecKind::F64x4 => a.vmovups_m_y(rp, d, xv),
                            VecKind::U8x32 => a.vmovdqu_m_y(rp, d, xv),
                            VecKind::F32x16 | VecKind::F64x8 => a.vmovups_m_z(rp, d, xv),
                            VecKind::U8x64 => a.vmovdqu8_m_z(rp, d, xv),
                        }
                    } else {
                        let ri = read_gpr_reg(a, *idx, SCRATCH_B);
                        match kind {
                            VecKind::U8x16 | VecKind::I16x8 | VecKind::F32x4 | VecKind::F64x2 => a.movups_sib_x(rp, ri, scale, xv),
                            VecKind::F32x8 | VecKind::F64x4 => a.vmovups_sib_y(rp, ri, scale, xv),
                            VecKind::U8x32 => a.vmovdqu_sib_y(rp, ri, scale, xv),
                            VecKind::F32x16 | VecKind::F64x8 => a.vmovups_sib_z(rp, ri, scale, xv),
                            VecKind::U8x64 => a.vmovdqu8_sib_z(rp, ri, scale, xv),
                        }
                    }
                }
                SsaInst::VecBinOp {
                    dst,
                    kind,
                    op,
                    lhs,
                    rhs,
                } => {
                    let xl = read_vec_reg(a, *lhs, XMM_SCRATCH_A);
                    let xr = read_vec_reg(a, *rhs, XMM_SCRATCH_B);
                    let xd = dst_vec_for(*dst, XMM_SCRATCH_A);
                    match kind {
                        VecKind::U8x16 => {
                            if *op == SsaFBinOp::Avg {
                                // Truncating unsigned byte average `(a + b) >> 1` (exact PNG Average filter):
                                //   pavgb(a, b) - ((a ^ b) & 0x01)
                                // Compute `0x01` in every byte via `pcmpeqb t, t` (0xFF) + `paddb t, t` (0xFE) + `pandn t, (a^b)`!
                                a.movaps_x_x(XMM_SCRATCH_C, xl);
                                a.pxor(XMM_SCRATCH_C, xr);
                                a.movaps_x_x(XMM_SCRATCH_B, xl);
                                a.pavgb(XMM_SCRATCH_B, xr);
                                a.pcmpeqb(XMM_SCRATCH_A, XMM_SCRATCH_A); // 0xFF
                                a.paddb(XMM_SCRATCH_A, XMM_SCRATCH_A);   // 0xFE
                                a.pandn(XMM_SCRATCH_A, XMM_SCRATCH_C);   // (~0xFE) & (a ^ b) == (a ^ b) & 1
                                a.psubb(XMM_SCRATCH_B, XMM_SCRATCH_A);
                                commit_vec(a, *dst, XMM_SCRATCH_B);
                            } else {
                                let is_comm = matches!(
                                    op,
                                    SsaFBinOp::Add | SsaFBinOp::BitOr | SsaFBinOp::BitAnd | SsaFBinOp::BitXor
                                );
                                let (target, src) = if xd == xr && xd != xl {
                                    if is_comm {
                                        (xd, xl)
                                    } else {
                                        a.movaps_x_x(XMM_SCRATCH_C, xl);
                                        (XMM_SCRATCH_C, xr)
                                    }
                                } else {
                                    a.movaps_x_x(xd, xl);
                                    (xd, xr)
                                };
                                match op {
                                    SsaFBinOp::Add => a.paddb(target, src),
                                    SsaFBinOp::Sub => a.psubb(target, src),
                                    SsaFBinOp::BitOr => a.por(target, src),
                                    SsaFBinOp::BitAnd => a.pand(target, src),
                                    SsaFBinOp::BitXor => a.pxor(target, src),
                                    other => return Err(format!("x86-64: u8x16 does not support {other:?}")),
                                }
                                commit_vec(a, *dst, target);
                            }
                        }
                        VecKind::I16x8 => {
                            let is_comm = matches!(op, SsaFBinOp::Add | SsaFBinOp::Mul);
                            let (target, src) = if xd == xr && xd != xl {
                                if is_comm {
                                    (xd, xl)
                                } else {
                                    a.movaps_x_x(XMM_SCRATCH_C, xl);
                                    (XMM_SCRATCH_C, xr)
                                }
                            } else {
                                a.movaps_x_x(xd, xl);
                                (xd, xr)
                            };
                            match op {
                                SsaFBinOp::Add => a.paddw(target, src),
                                SsaFBinOp::Sub => a.psubw(target, src),
                                SsaFBinOp::Mul => a.pmullw(target, src),
                                other => return Err(format!("x86-64: i16x8 does not support {other:?}")),
                            }
                            commit_vec(a, *dst, target);
                        }
                        VecKind::F32x4 => {
                            let is_comm = matches!(op, SsaFBinOp::Add | SsaFBinOp::Mul);
                            let (target, src) = if xd == xr && xd != xl {
                                if is_comm {
                                    (xd, xl)
                                } else {
                                    a.movaps_x_x(XMM_SCRATCH_C, xl);
                                    (XMM_SCRATCH_C, xr)
                                }
                            } else {
                                a.movaps_x_x(xd, xl);
                                (xd, xr)
                            };
                            match op {
                                SsaFBinOp::Add => a.addps(target, src),
                                SsaFBinOp::Sub => a.subps(target, src),
                                SsaFBinOp::Mul => a.mulps(target, src),
                                SsaFBinOp::Div => a.divps(target, src),
                                SsaFBinOp::Min => a.minps(target, src),
                                SsaFBinOp::Max => a.maxps(target, src),
                                other => return Err(format!("x86-64: f32x4 does not support {other:?}")),
                            }
                            commit_vec(a, *dst, target);
                        }
                        VecKind::F32x8 => {
                            match op {
                                SsaFBinOp::Add => a.vaddps_y(xd, xl, xr),
                                SsaFBinOp::Sub => a.vsubps_y(xd, xl, xr),
                                SsaFBinOp::Mul => a.vmulps_y(xd, xl, xr),
                                SsaFBinOp::Div => a.vdivps_y(xd, xl, xr),
                                SsaFBinOp::Min => a.vminps_y(xd, xl, xr),
                                SsaFBinOp::Max => a.vmaxps_y(xd, xl, xr),
                                other => return Err(format!("x86-64: f32x8 does not support {other:?}")),
                            }
                            commit_vec(a, *dst, xd);
                        }
                        VecKind::F64x4 => {
                            match op {
                                SsaFBinOp::Add => a.vaddpd_y(xd, xl, xr),
                                SsaFBinOp::Sub => a.vsubpd_y(xd, xl, xr),
                                SsaFBinOp::Mul => a.vmulpd_y(xd, xl, xr),
                                SsaFBinOp::Div => a.vdivpd_y(xd, xl, xr),
                                SsaFBinOp::Min => a.vminpd_y(xd, xl, xr),
                                SsaFBinOp::Max => a.vmaxpd_y(xd, xl, xr),
                                other => return Err(format!("x86-64: f64x4 does not support {other:?}")),
                            }
                            commit_vec(a, *dst, xd);
                        }
                        VecKind::F32x16 => {
                            match op {
                                SsaFBinOp::Add => a.vaddps_z(xd, xl, xr),
                                SsaFBinOp::Sub => a.vsubps_z(xd, xl, xr),
                                SsaFBinOp::Mul => a.vmulps_z(xd, xl, xr),
                                SsaFBinOp::Div => a.vdivps_z(xd, xl, xr),
                                SsaFBinOp::Min => a.vminps_z(xd, xl, xr),
                                SsaFBinOp::Max => a.vmaxps_z(xd, xl, xr),
                                other => return Err(format!("x86-64: f32x16 does not support {other:?}")),
                            }
                            commit_vec(a, *dst, xd);
                        }
                        VecKind::F64x8 => {
                            match op {
                                SsaFBinOp::Add => a.vaddpd_z(xd, xl, xr),
                                SsaFBinOp::Sub => a.vsubpd_z(xd, xl, xr),
                                SsaFBinOp::Mul => a.vmulpd_z(xd, xl, xr),
                                SsaFBinOp::Div => a.vdivpd_z(xd, xl, xr),
                                SsaFBinOp::Min => a.vminpd_z(xd, xl, xr),
                                SsaFBinOp::Max => a.vmaxpd_z(xd, xl, xr),
                                other => return Err(format!("x86-64: f64x8 does not support {other:?}")),
                            }
                            commit_vec(a, *dst, xd);
                        }
                        VecKind::F64x2 => {
                            let is_comm = matches!(op, SsaFBinOp::Add | SsaFBinOp::Mul);
                            let (target, src) = if xd == xr && xd != xl {
                                if is_comm {
                                    (xd, xl)
                                } else {
                                    a.movaps_x_x(XMM_SCRATCH_C, xl);
                                    (XMM_SCRATCH_C, xr)
                                }
                            } else {
                                a.movaps_x_x(xd, xl);
                                (xd, xr)
                            };
                            match op {
                                SsaFBinOp::Add => a.addpd(target, src),
                                SsaFBinOp::Sub => a.subpd(target, src),
                                SsaFBinOp::Mul => a.mulpd(target, src),
                                SsaFBinOp::Div => a.divpd(target, src),
                                SsaFBinOp::Min => a.minpd(target, src),
                                SsaFBinOp::Max => a.maxpd(target, src),
                                other => return Err(format!("x86-64: f64x2 does not support {other:?}")),
                            }
                            commit_vec(a, *dst, target);
                        }
                        VecKind::U8x32 => {
                            if *op == SsaFBinOp::Avg {
                                // Truncating unsigned byte average `(a + b) >> 1` = vpavgb(a, b) - ((a ^ b) & 1)
                                a.vpxor_y(XMM_SCRATCH_C, xl, xr);
                                a.mov_r32_imm32(SCRATCH_A, 1);
                                a.movd_x_r32(XMM_SCRATCH_A, SCRATCH_A);
                                a.vpbroadcastb_y_x(XMM_SCRATCH_A, XMM_SCRATCH_A);
                                a.vpand_y(XMM_SCRATCH_C, XMM_SCRATCH_C, XMM_SCRATCH_A);
                                a.vpavgb_y(XMM_SCRATCH_B, xl, xr);
                                a.vpsubb_y(xd, XMM_SCRATCH_B, XMM_SCRATCH_C);
                            } else {
                                match op {
                                    SsaFBinOp::Add => a.vpaddb_y(xd, xl, xr),
                                    SsaFBinOp::Sub => a.vpsubb_y(xd, xl, xr),
                                    SsaFBinOp::BitOr => a.vpor_y(xd, xl, xr),
                                    SsaFBinOp::BitAnd => a.vpand_y(xd, xl, xr),
                                    SsaFBinOp::BitXor => a.vpxor_y(xd, xl, xr),
                                    other => return Err(format!("x86-64: u8x32 does not support {other:?}")),
                                }
                            }
                            commit_vec(a, *dst, xd);
                        }
                        VecKind::U8x64 => {
                            if *op == SsaFBinOp::Avg {
                                a.vpxord_z(XMM_SCRATCH_C, xl, xr);
                                a.mov_r32_imm32(SCRATCH_A, 1);
                                a.movd_x_r32(XMM_SCRATCH_A, SCRATCH_A);
                                a.vpbroadcastb_z_x(XMM_SCRATCH_A, XMM_SCRATCH_A);
                                a.vpandd_z(XMM_SCRATCH_C, XMM_SCRATCH_C, XMM_SCRATCH_A);
                                a.vpavgb_z(XMM_SCRATCH_B, xl, xr);
                                a.vpsubb_z(xd, XMM_SCRATCH_B, XMM_SCRATCH_C);
                            } else {
                                match op {
                                    SsaFBinOp::Add => a.vpaddb_z(xd, xl, xr),
                                    SsaFBinOp::Sub => a.vpsubb_z(xd, xl, xr),
                                    SsaFBinOp::BitOr => a.vpord_z(xd, xl, xr),
                                    SsaFBinOp::BitAnd => a.vpandd_z(xd, xl, xr),
                                    SsaFBinOp::BitXor => a.vpxord_z(xd, xl, xr),
                                    other => return Err(format!("x86-64: u8x64 does not support {other:?}")),
                                }
                            }
                            commit_vec(a, *dst, xd);
                        }
                    }
                }
                SsaInst::VecShrS { dst, kind, val, shift } => {
                    if *kind != VecKind::I16x8 {
                        return Err(format!("x86-64: VecShrS({kind:?}) unsupported"));
                    }
                    let xv = read_vec_reg(a, *val, XMM_SCRATCH_A);
                    let xd = dst_vec_for(*dst, XMM_SCRATCH_A);
                    a.movaps_x_x(xd, xv);
                    if let Some(k) = val_const[shift.0 as usize] {
                        let sh = (k & 15) as u8;
                        if sh > 0 {
                            a.psraw_imm(xd, sh);
                        }
                    } else {
                        let rs = read_gpr_reg(a, *shift, SCRATCH_A);
                        a.mov_reg(SCRATCH_B, rs);
                        a.and_imm32(SCRATCH_B, 15);
                        a.movd_x_r32(XMM_SCRATCH_C, SCRATCH_B);
                        a.psraw_xmm(xd, XMM_SCRATCH_C);
                    }
                    commit_vec(a, *dst, xd);
                }
                SsaInst::VecPackU8Sat { dst, lo, hi } => {
                    let xl = read_vec_reg(a, *lo, XMM_SCRATCH_A);
                    let xh = read_vec_reg(a, *hi, XMM_SCRATCH_B);
                    let xd = dst_vec_for(*dst, XMM_SCRATCH_A);
                    let target = if xd == xh && xd != xl {
                        a.movaps_x_x(XMM_SCRATCH_C, xl);
                        XMM_SCRATCH_C
                    } else {
                        a.movaps_x_x(xd, xl);
                        xd
                    };
                    a.packuswb(target, xh);
                    commit_vec(a, *dst, target);
                }
                SsaInst::AtomicLoad { dst, ptr, width, .. } => {
                    let rp = read_gpr_reg(a, *ptr, SCRATCH_A);
                    let rd = dst_gpr_for(*dst, SCRATCH_A);
                    match width {
                        AtomicWidth::W32 => a.load_mem32(rd, rp, 0),
                        AtomicWidth::W64 => a.load_mem64(rd, rp, 0),
                    }
                    commit_gpr(a, *dst, rd);
                }
                SsaInst::AtomicStore { ptr, val, width, ord } => {
                    let rp = read_gpr_reg(a, *ptr, SCRATCH_B);
                    read_gpr_into(a, *val, SCRATCH_A);
                    match (width, ord) {
                        (AtomicWidth::W32, AtomicOrdering::Release) => {
                            a.store_mem32(rp, 0, SCRATCH_A);
                        }
                        (AtomicWidth::W64, AtomicOrdering::Release) => {
                            a.store_mem64(rp, 0, SCRATCH_A);
                        }
                        (AtomicWidth::W32, _) => {
                            a.xchg_m32_r(rp, SCRATCH_A);
                        }
                        (AtomicWidth::W64, _) => {
                            a.xchg_m64_r(rp, SCRATCH_A);
                        }
                    }
                }
                SsaInst::AtomicFetchAdd { dst, ptr, val, width, .. } => {
                    let rp = read_gpr_reg(a, *ptr, SCRATCH_B);
                    read_gpr_into(a, *val, SCRATCH_A);
                    match width {
                        AtomicWidth::W32 => a.lock_xadd_m32_r(rp, SCRATCH_A),
                        AtomicWidth::W64 => a.lock_xadd_m64_r(rp, SCRATCH_A),
                    }
                    commit_gpr(a, *dst, SCRATCH_A);
                }
                SsaInst::AtomicFetchSub { dst, ptr, val, width, .. } => {
                    let rp = read_gpr_reg(a, *ptr, SCRATCH_B);
                    read_gpr_into(a, *val, SCRATCH_A);
                    a.neg_reg(SCRATCH_A);
                    match width {
                        AtomicWidth::W32 => a.lock_xadd_m32_r(rp, SCRATCH_A),
                        AtomicWidth::W64 => a.lock_xadd_m64_r(rp, SCRATCH_A),
                    }
                    commit_gpr(a, *dst, SCRATCH_A);
                }
                SsaInst::AtomicSwap { dst, ptr, val, width, .. } => {
                    let rp = read_gpr_reg(a, *ptr, SCRATCH_B);
                    read_gpr_into(a, *val, SCRATCH_A);
                    match width {
                        AtomicWidth::W32 => a.xchg_m32_r(rp, SCRATCH_A),
                        AtomicWidth::W64 => a.xchg_m64_r(rp, SCRATCH_A),
                    }
                    commit_gpr(a, *dst, SCRATCH_A);
                }
                SsaInst::AtomicCas { dst, ptr, expected, desired, width, .. } => {
                    let rp = read_gpr_reg(a, *ptr, SCRATCH_B);
                    if let ValHome::Reg(rdes) = val_home[desired.0 as usize] {
                        read_gpr_into(a, *expected, SCRATCH_A);
                        match width {
                            AtomicWidth::W32 => a.lock_cmpxchg_m32_r(rp, rdes),
                            AtomicWidth::W64 => a.lock_cmpxchg_m64_r(rp, rdes),
                        }
                        a.setcc_zext(SCRATCH_A, Cc::E);
                        commit_gpr(a, *dst, SCRATCH_A);
                    } else {
                        let tmp = if rp == RCX { RDX } else { RCX };
                        a.push(tmp);
                        read_gpr_into(a, *desired, tmp);
                        read_gpr_into(a, *expected, SCRATCH_A);
                        match width {
                            AtomicWidth::W32 => a.lock_cmpxchg_m32_r(rp, tmp),
                            AtomicWidth::W64 => a.lock_cmpxchg_m64_r(rp, tmp),
                        }
                        a.setcc_zext(SCRATCH_A, Cc::E);
                        a.pop(tmp);
                        commit_gpr(a, *dst, SCRATCH_A);
                    }
                }
                SsaInst::VecFma {
                    dst,
                    kind,
                    acc,
                    a: va,
                    b: vb,
                } => {
                    if matches!(kind, VecKind::F32x4 | VecKind::F64x2) {
                        for (v, x) in [(va, XMM_SCRATCH_A), (vb, XMM_SCRATCH_B), (acc, XMM_SCRATCH_C)] {
                            read_vec_into(a, *v, x);
                        }
                        let (lanes, is_f32, slow) = if *kind == VecKind::F32x4 {
                            (4, true, rt.fma.f32x4)
                        } else {
                            (2, false, rt.fma.f64x2)
                        };
                        let r = emit_fused_mul_add(a, lanes, is_f32, slow, uses_ymm_zmm, rt.fma.has_flag);
                        commit_vec(a, *dst, r);
                        continue;
                    }
                    let xacc = read_vec_reg(a, *acc, XMM_SCRATCH_A);
                    let xa = read_vec_reg(a, *va, XMM_SCRATCH_B);
                    let xb = read_vec_reg(a, *vb, XMM_SCRATCH_C);
                    let xd = dst_vec_for(*dst, XMM_SCRATCH_A);
                    match kind {
                        VecKind::U8x16 => {
                            return Err("x86-64: VecFma not supported for U8x16".into());
                        }
                        VecKind::F32x8 => {
                            let target = if xd != xacc && (xd == xa || xd == xb) {
                                a.vmovups_y_y(XMM_SCRATCH_A, xacc);
                                XMM_SCRATCH_A
                            } else {
                                a.vmovups_y_y(xd, xacc);
                                xd
                            };
                            a.vfmadd231ps_y(target, xa, xb);
                            commit_vec(a, *dst, target);
                        }
                        VecKind::F64x4 => {
                            let target = if xd != xacc && (xd == xa || xd == xb) {
                                a.vmovups_y_y(XMM_SCRATCH_A, xacc);
                                XMM_SCRATCH_A
                            } else {
                                a.vmovups_y_y(xd, xacc);
                                xd
                            };
                            a.vfmadd231pd_y(target, xa, xb);
                            commit_vec(a, *dst, target);
                        }
                        VecKind::F32x16 => {
                            let target = if xd != xacc && (xd == xa || xd == xb) {
                                a.vmovups_z_z(XMM_SCRATCH_A, xacc);
                                XMM_SCRATCH_A
                            } else {
                                a.vmovups_z_z(xd, xacc);
                                xd
                            };
                            a.vfmadd231ps_z(target, xa, xb);
                            commit_vec(a, *dst, target);
                        }
                        VecKind::F64x8 => {
                            let target = if xd != xacc && (xd == xa || xd == xb) {
                                a.vmovups_z_z(XMM_SCRATCH_A, xacc);
                                XMM_SCRATCH_A
                            } else {
                                a.vmovups_z_z(xd, xacc);
                                xd
                            };
                            a.vfmadd231pd_z(target, xa, xb);
                            commit_vec(a, *dst, target);
                        }
                        VecKind::F32x4 | VecKind::F64x2 | VecKind::I16x8 | VecKind::U8x32 | VecKind::U8x64 => {
                            return Err(format!("VecFma not supported for {kind:?}"));
                        }
                    }
                }
                SsaInst::VecHsum { dst, kind, val } => {
                    let xv = read_vec_reg(a, *val, XMM_SCRATCH_A);
                    match kind {
                        VecKind::U8x16 => {
                            return Err("x86-64: VecHsum not supported for U8x16".into());
                        }
                        VecKind::F32x4 => {
                            a.movaps_x_x(XMM_SCRATCH_A, xv);
                            emit_f32x4_hsum(a, XMM_SCRATCH_A, XMM_SCRATCH_B);
                        }
                        VecKind::F64x2 => {
                            a.movaps_x_x(XMM_SCRATCH_A, xv);
                            a.movaps_x_x(XMM_SCRATCH_B, xv);
                            a.unpckhpd(XMM_SCRATCH_B, XMM_SCRATCH_A);
                            a.addsd(XMM_SCRATCH_A, XMM_SCRATCH_B);
                        }
                        VecKind::F32x8 => {
                            a.vextractf128_x_y(XMM_SCRATCH_B, xv, 1);
                            a.movaps_x_x(XMM_SCRATCH_A, xv);
                            a.addps(XMM_SCRATCH_A, XMM_SCRATCH_B);
                            emit_f32x4_hsum(a, XMM_SCRATCH_A, XMM_SCRATCH_B);
                        }
                        VecKind::F64x4 => {
                            a.vextractf128_x_y(XMM_SCRATCH_B, xv, 1);
                            a.movaps_x_x(XMM_SCRATCH_A, xv);
                            a.addpd(XMM_SCRATCH_A, XMM_SCRATCH_B);
                            a.movaps_x_x(XMM_SCRATCH_B, XMM_SCRATCH_A);
                            a.unpckhpd(XMM_SCRATCH_B, XMM_SCRATCH_A);
                            a.addsd(XMM_SCRATCH_A, XMM_SCRATCH_B);
                        }
                        VecKind::F32x16 => {
                            a.vextractf32x8_y_z(XMM_SCRATCH_B, xv, 1);
                            a.vaddps_y(XMM_SCRATCH_A, xv, XMM_SCRATCH_B);
                            a.vextractf128_x_y(XMM_SCRATCH_B, XMM_SCRATCH_A, 1);
                            a.addps(XMM_SCRATCH_A, XMM_SCRATCH_B);
                            emit_f32x4_hsum(a, XMM_SCRATCH_A, XMM_SCRATCH_B);
                        }
                        VecKind::F64x8 => {
                            a.vextractf64x4_y_z(XMM_SCRATCH_B, xv, 1);
                            a.vaddpd_y(XMM_SCRATCH_A, xv, XMM_SCRATCH_B);
                            a.vextractf128_x_y(XMM_SCRATCH_B, XMM_SCRATCH_A, 1);
                            a.addpd(XMM_SCRATCH_A, XMM_SCRATCH_B);
                            a.movaps_x_x(XMM_SCRATCH_B, XMM_SCRATCH_A);
                            a.unpckhpd(XMM_SCRATCH_B, XMM_SCRATCH_A);
                            a.addsd(XMM_SCRATCH_A, XMM_SCRATCH_B);
                        }
                        VecKind::I16x8 | VecKind::U8x32 | VecKind::U8x64 => {
                            return Err(format!("VecHsum not supported for {kind:?}"));
                        }
                    }
                    commit_vec(a, *dst, XMM_SCRATCH_A);
                }
                SsaInst::VecCountEq {
                    dst,
                    kind,
                    a: va,
                    b: vb,
                } => {
                    let xa = read_vec_reg(a, *va, XMM_SCRATCH_A);
                    let xb = read_vec_reg(a, *vb, XMM_SCRATCH_B);
                    let rd = dst_gpr_for(*dst, SCRATCH_A);
                    match kind {
                        VecKind::U8x32 => {
                            a.vpcmpeqb_y(XMM_SCRATCH_C, xa, xb);
                            a.vpmovmskb_r32_y(rd, XMM_SCRATCH_C);
                            a.popcnt_r_r(rd, rd);
                        }
                        VecKind::U8x64 => {
                            a.vpcmpeqb_k_z_z(1, xa, xb);
                            a.kmovq_r64_k(rd, 1);
                            a.popcnt_r_r(rd, rd);
                        }
                        _ => {
                            return Err(format!("VecCountEq not supported for {kind:?}"));
                        }
                    }
                    commit_gpr(a, *dst, rd);
                }
                SsaInst::VecEqMask {
                    dst,
                    kind,
                    a: va,
                    b: vb,
                } => {
                    let xa = read_vec_reg(a, *va, XMM_SCRATCH_A);
                    let xb = read_vec_reg(a, *vb, XMM_SCRATCH_B);
                    let rd = dst_gpr_for(*dst, SCRATCH_A);
                    match kind {
                        VecKind::U8x16 => {
                            a.movaps_x_x(XMM_SCRATCH_C, xa);
                            a.pcmpeqb(XMM_SCRATCH_C, xb);
                            a.pmovmskb(rd, XMM_SCRATCH_C);
                        }
                        VecKind::U8x32 => {
                            a.vpcmpeqb_y(XMM_SCRATCH_C, xa, xb);
                            a.vpmovmskb_r32_y(rd, XMM_SCRATCH_C);
                        }
                        VecKind::U8x64 => {
                            a.vpcmpeqb_k_z_z(1, xa, xb);
                            a.kmovq_r64_k(rd, 1);
                        }
                        _ => {
                            return Err(format!("VecEqMask not supported for {kind:?}"));
                        }
                    }
                    commit_gpr(a, *dst, rd);
                }
                SsaInst::VecMoveMask { dst, kind, val } => {
                    let xv = read_vec_reg(a, *val, XMM_SCRATCH_A);
                    let rd = dst_gpr_for(*dst, SCRATCH_A);
                    match kind {
                        VecKind::U8x16 => a.pmovmskb(rd, xv),
                        VecKind::U8x32 => a.vpmovmskb_r32_y(rd, xv),
                        VecKind::U8x64 => {
                            a.vpmovb2m_k_z(1, xv);
                            a.kmovq_r64_k(rd, 1);
                        }
                        _ => {
                            return Err(format!("VecMoveMask not supported for {kind:?}"));
                        }
                    }
                    commit_gpr(a, *dst, rd);
                }
                SsaInst::VecAnyNonzero { dst, kind, val } => {
                    let xv = read_vec_reg(a, *val, XMM_SCRATCH_A);
                    let rd = dst_gpr_for(*dst, SCRATCH_A);
                    match kind {
                        VecKind::U8x16 => {
                            a.pxor(XMM_SCRATCH_B, XMM_SCRATCH_B);
                            a.pcmpeqb(XMM_SCRATCH_B, xv);
                            a.pmovmskb(SCRATCH_B, XMM_SCRATCH_B);
                            a.cmp_imm32(SCRATCH_B, 0xFFFF);
                            a.setcc_zext(rd, Cc::Ne);
                        }
                        VecKind::U8x32 => {
                            a.vpxor_y(XMM_SCRATCH_B, XMM_SCRATCH_B, XMM_SCRATCH_B);
                            a.vpcmpeqb_y(XMM_SCRATCH_B, XMM_SCRATCH_B, xv);
                            a.vpmovmskb_r32_y(SCRATCH_B, XMM_SCRATCH_B);
                            a.mov_r32_imm32(SCRATCH_A, 0xFFFF_FFFF);
                            a.cmp_reg(SCRATCH_B, SCRATCH_A);
                            a.setcc_zext(rd, Cc::Ne);
                        }
                        VecKind::U8x64 => {
                            a.vptestmb_k_z_z(1, xv, xv);
                            a.kmovq_r64_k(SCRATCH_B, 1);
                            a.test_reg(SCRATCH_B, SCRATCH_B);
                            a.setcc_zext(rd, Cc::Ne);
                        }
                        _ => {
                            return Err(format!("VecAnyNonzero not supported for {kind:?}"));
                        }
                    }
                    commit_gpr(a, *dst, rd);
                }
                SsaInst::Ctz64 { dst, val } => {
                    let rx = read_gpr_reg(a, *val, SCRATCH_A);
                    let rd = dst_gpr_for(*dst, SCRATCH_A);
                    a.bsf_r_r(SCRATCH_B, rx);
                    a.mov_r32_imm32(rd, 64);
                    a.cmovcc_r_r(Cc::Ne, rd, SCRATCH_B);
                    commit_gpr(a, *dst, rd);
                }
                SsaInst::CpuFeature { dst, feature } => {
                    if uses_ymm_zmm {
                        a.vzeroupper();
                    }
                    a.call_label(rt.cpu_features);
                    let rd = dst_gpr_for(*dst, SCRATCH_A);
                    let bit_shift = match feature {
                        CpuFeatureKind::Avx2 => 0u8,
                        CpuFeatureKind::Avx512 => 1u8,
                    };
                    if bit_shift > 0 {
                        a.shr_imm(RAX, bit_shift);
                    }
                    a.and_imm32(RAX, 1);
                    a.mov_reg(rd, RAX);
                    commit_gpr(a, *dst, rd);
                }
                // Calls to C on Windows
                SsaInst::Call { dst, args, ret_ty, .. }
                | SsaInst::CallIndirect { dst, args, ret_ty, .. }
                    if a.windows && rt.win_c_callee(fn_labels, inst).is_some() =>
                {
                    let callee = rt.win_c_callee(fn_labels, inst).unwrap();
                    let places = args
                        .iter()
                        .map(|&v| win_abi::scalar_arg(v, val_ty[v.0 as usize]))
                        .collect::<Result<Vec<_>, _>>()?;
                    win_abi::emit_c_call(a, callee, &places, &val_home, &const_reg, uses_ymm_zmm)?;
                    if let Some(d) = dst {
                        if is_fp_or_vec(*ret_ty) {
                            commit_vec(a, *d, 0);
                        } else {
                            commit_gpr(a, *d, RAX);
                        }
                    }
                }
                SsaInst::CallC { dst, args, arg_abis, ret_abi, ret_ptr, .. }
                | SsaInst::CallIndirectC { dst, args, arg_abis, ret_abi, ret_ptr, .. }
                    if a.windows =>
                {
                    let callee = rt.win_c_callee(fn_labels, inst).ok_or("C call without a callee")?;
                    if let Some(rp) = ret_ptr {
                        let r = read_gpr_reg(a, *rp, SCRATCH_A);
                        a.store_rbp64(c_ret_ptr_off.expect("c_ret_ptr_off reserved"), r);
                    }
                    let places = win_abi::c_args(args, arg_abis, ret_abi, *ret_ptr)?;
                    win_abi::emit_c_call(a, callee, &places, &val_home, &const_reg, uses_ymm_zmm)?;
                    match ret_abi {
                        CAbiArg::Scalar(ret_ty, _) => {
                            if let Some(d) = dst {
                                if is_fp_or_vec(*ret_ty) {
                                    commit_vec(a, *d, 0);
                                } else {
                                    commit_gpr(a, *d, RAX);
                                }
                            }
                        }
                        CAbiArg::Struct(st) if !win_abi::by_address(true, st) => {
                            a.load_rbp64(SCRATCH_B, c_ret_ptr_off.expect("c_ret_ptr_off"));
                            a.store_mem64(SCRATCH_B, 0, RAX);
                        }
                        CAbiArg::Struct(_) => {} // the callee wrote it
                    }
                }
                SsaInst::Call {
                    dst,
                    callee,
                    args,
                    ret_ty,
                } => {
                    let flint_callee = rt.flint_callee(fn_labels, callee);
                    let mut gpr_reg_moves: Vec<(u8, u8)> = Vec::new();
                    let mut gpr_non_reg: Vec<(u8, ValId)> = Vec::new();
                    let mut vec_reg_moves: Vec<(u8, u8, SsaTy)> = Vec::new();
                    let mut vec_non_reg: Vec<(u8, ValId)> = Vec::new();
                    let mut stack_args: Vec<(ValId, SsaTy, i32)> = Vec::new();
                    let mut stack_out_off: i32 = 0;
                    let mut has_wide_vec_arg = false;
                    let mut gi = 0usize;
                    let mut xi = 0u8;
                    for &arg in args {
                        let aty = val_ty[arg.0 as usize];
                        if is_fp_or_vec(aty) {
                            if matches!(aty, SsaTy::V256 | SsaTy::V512) {
                                has_wide_vec_arg = true;
                            }
                            if xi < 8 {
                                match val_home[arg.0 as usize] {
                                    ValHome::FReg(sx) => vec_reg_moves.push((xi, sx, aty)),
                                    _ => vec_non_reg.push((xi, arg)),
                                }
                                xi += 1;
                            } else {
                                let (sz, al) = ty_size_align(aty);
                                let mask = al.max(8) - 1;
                                stack_out_off = (stack_out_off + mask) & !mask;
                                stack_args.push((arg, aty, stack_out_off));
                                stack_out_off += sz.max(8);
                            }
                        } else if gi < ARG_GPRS.len() {
                            let dst_g = ARG_GPRS[gi];
                            match val_home[arg.0 as usize] {
                                ValHome::Reg(sr) => gpr_reg_moves.push((dst_g, sr)),
                                _ => gpr_non_reg.push((dst_g, arg)),
                            }
                            gi += 1;
                        } else {
                            stack_args.push((arg, SsaTy::I64, stack_out_off));
                            stack_out_off += 8;
                        }
                    }
                    let stack_pad = (stack_out_off + 15) & !15;
                    // On Windows the frame already has room for the arguments of every call.
                    let move_rsp = stack_pad > 0 && !a.windows;
                    if move_rsp {
                        a.sub_imm32(RSP, stack_pad);
                    }
                    if stack_pad > 0 {
                        for (arg, aty, off) in &stack_args {
                            if is_fp_or_vec(*aty) {
                                let xr = read_vec_reg(a, *arg, XMM_SCRATCH_A);
                                match *aty {
                                    SsaTy::F32 => a.movss_m_x(RSP, *off, xr),
                                    SsaTy::F64 => a.movsd_m_x(RSP, *off, xr),
                                    SsaTy::V128 => a.movups_m_x(RSP, *off, xr),
                                    SsaTy::V256 => a.vmovups_m_y(RSP, *off, xr),
                                    SsaTy::V512 => a.vmovups_m_z(RSP, *off, xr),
                                    _ => {}
                                }
                            } else {
                                let rg = read_gpr_reg(a, *arg, SCRATCH_A);
                                a.store_mem64(RSP, *off, rg);
                            }
                        }
                    }
                    emit_parallel_gpr_moves(a, &gpr_reg_moves)?;
                    for (dst_g, arg) in gpr_non_reg {
                        read_gpr_into(a, arg, dst_g);
                    }
                    emit_parallel_vec_moves(a, &vec_reg_moves)?;
                    for (dst_x, arg) in vec_non_reg {
                        read_vec_into(a, arg, dst_x);
                    }
                    if uses_ymm_zmm && !has_wide_vec_arg {
                        a.vzeroupper();
                    }
                    if let Some(target) = flint_callee {
                        a.call_label(target);
                    } else {
                        a.call_import(rt.import_name(callee));
                    }
                    if move_rsp {
                        a.add_imm32(RSP, stack_pad);
                    }
                    if let Some(d) = dst {
                        if is_fp_or_vec(*ret_ty) {
                            commit_vec(a, *d, 0);
                        } else {
                            commit_gpr(a, *d, RAX);
                        }
                    }
                }
                SsaInst::CallIndirect { dst, fn_ptr, args, ret_ty } => {
                    let mut gpr_reg_moves: Vec<(u8, u8)> = Vec::new();
                    let mut gpr_non_reg: Vec<(u8, ValId)> = Vec::new();
                    let mut vec_reg_moves: Vec<(u8, u8, SsaTy)> = Vec::new();
                    let mut vec_non_reg: Vec<(u8, ValId, SsaTy)> = Vec::new();
                    let mut stack_args: Vec<(ValId, SsaTy, i32)> = Vec::new();
                    let mut stack_out_off: i32 = 0;
                    let mut has_wide_vec_arg = false;
                    let mut g = 0usize;
                    let mut v = 0usize;
                    for &arg in args {
                        let aty = val_ty[arg.0 as usize];
                        if is_fp_or_vec(aty) {
                            if matches!(aty, SsaTy::V256 | SsaTy::V512) {
                                has_wide_vec_arg = true;
                            }
                            if v < 8 {
                                match val_home[arg.0 as usize] {
                                    ValHome::FReg(sr) => vec_reg_moves.push((v as u8, sr, aty)),
                                    _ => vec_non_reg.push((v as u8, arg, aty)),
                                }
                            } else {
                                let (sz, al) = ty_size_align(aty);
                                let mask = al.max(8) - 1;
                                stack_out_off = (stack_out_off + mask) & !mask;
                                stack_args.push((arg, aty, stack_out_off));
                                stack_out_off += sz.max(8);
                            }
                            v += 1;
                        } else {
                            if g < ARG_GPRS.len() {
                                match val_home[arg.0 as usize] {
                                    ValHome::Reg(sr) => gpr_reg_moves.push((ARG_GPRS[g], sr)),
                                    _ => gpr_non_reg.push((ARG_GPRS[g], arg)),
                                }
                            } else {
                                stack_args.push((arg, SsaTy::I64, stack_out_off));
                                stack_out_off += 8;
                            }
                            g += 1;
                        }
                    }
                    // Route `fn_ptr` into R10 (caller-saved, non-arg GPR) via parallel move schedule!
                    match val_home[fn_ptr.0 as usize] {
                        ValHome::Reg(sr) => gpr_reg_moves.push((R10, sr)),
                        _ => gpr_non_reg.push((R10, *fn_ptr)),
                    }
                    let stack_pad = (stack_out_off + 15) & !15;
                    if stack_pad > 0 {
                        a.sub_imm32(RSP, stack_pad);
                        for (arg, aty, off) in &stack_args {
                            if is_fp_or_vec(*aty) {
                                let xr = read_vec_reg(a, *arg, XMM_SCRATCH_A);
                                match *aty {
                                    SsaTy::F32 => a.movss_m_x(RSP, *off, xr),
                                    SsaTy::F64 => a.movsd_m_x(RSP, *off, xr),
                                    SsaTy::V128 => a.movups_m_x(RSP, *off, xr),
                                    SsaTy::V256 => a.vmovups_m_y(RSP, *off, xr),
                                    SsaTy::V512 => a.vmovups_m_z(RSP, *off, xr),
                                    _ => {}
                                }
                            } else {
                                let rg = read_gpr_reg(a, *arg, SCRATCH_A);
                                a.store_mem64(RSP, *off, rg);
                            }
                        }
                    }
                    emit_parallel_gpr_moves(a, &gpr_reg_moves)?;
                    for (dst_g, arg) in gpr_non_reg {
                        read_gpr_into(a, arg, dst_g);
                    }
                    emit_parallel_vec_moves(a, &vec_reg_moves)?;
                    for (dst_x, arg, aty) in vec_non_reg {
                        let _ = aty;
                        read_vec_into(a, arg, dst_x);
                    }
                    if uses_ymm_zmm && !has_wide_vec_arg {
                        a.vzeroupper();
                    }
                    a.call_reg(R10);
                    if stack_pad > 0 {
                        a.add_imm32(RSP, stack_pad);
                    }
                    if let Some(d) = dst {
                        if is_fp_or_vec(*ret_ty) {
                            commit_vec(a, *d, 0);
                        } else {
                            commit_gpr(a, *d, RAX);
                        }
                    }
                }
                SsaInst::FnAddr { dst, callee } => {
                    let rd = dst_gpr_for(*dst, SCRATCH_A);
                    if let Some(&target) = fn_labels.get(callee) {
                        a.lea_rip_label(rd, target);
                    } else {
                        a.load_import_addr(rd, rt.import_name(callee));
                    }
                    commit_gpr(a, *dst, rd);
                }
                SsaInst::CallC {
                    dst,
                    args,
                    arg_abis,
                    ret_abi,
                    ret_ptr,
                    ..
                }
                | SsaInst::CallIndirectC {
                    dst,
                    args,
                    arg_abis,
                    ret_abi,
                    ret_ptr,
                    ..
                } => {
                    let fn_ptr_opt = match inst {
                        SsaInst::CallIndirectC { fn_ptr, .. } => Some(*fn_ptr),
                        _ => None,
                    };
                    let callee_opt = match inst {
                        SsaInst::CallC { callee, .. } => Some(callee.as_str()),
                        _ => None,
                    };
                    // 1. Save struct return pointer across call in `[rbp + c_ret_ptr_off]`
                    if let Some(rp) = ret_ptr {
                        let roff = c_ret_ptr_off.expect("c_ret_ptr_off reserved");
                        let r = read_gpr_reg(a, *rp, SCRATCH_A);
                        a.store_rbp64(roff, r);
                    }

                    // 2. Classify all SysV AMD64 arguments
                    let mut gpr_reg_moves: Vec<(u8, u8)> = Vec::new();
                    let mut gpr_non_reg: Vec<(u8, ValId)> = Vec::new();
                    let mut vec_reg_moves: Vec<(u8, u8, SsaTy)> = Vec::new();
                    let mut vec_non_reg: Vec<(u8, ValId)> = Vec::new();
                    let mut struct_sse_loads: Vec<(u8, ValId, i32)> = Vec::new();
                    let mut struct_gpr_loads: Vec<(u8, ValId, i32)> = Vec::new();
                    enum X64StackArg {
                        ScalarGpr(ValId, i32),
                        ScalarFp(ValId, SsaTy, i32),
                        StructBytes(ValId, usize, i32), // (ptr_val, nwords, sp_off)
                    }
                    let mut stack_args: Vec<X64StackArg> = Vec::new();
                    let mut gi = 0usize;
                    let mut xi = 0u8;
                    let mut stack_out_off: i32 = 0;

                    // SysV MEMORY (>16B) return struct consumes hidden RDI (GPR 0)!
                    if let CAbiArg::Struct(st) = ret_abi {
                        if st.sysv_classes.is_empty() {
                            let rp = ret_ptr.expect("SysV MEMORY sret ptr");
                            match val_home[rp.0 as usize] {
                                ValHome::Reg(sr) => gpr_reg_moves.push((ARG_GPRS[0], sr)),
                                _ => gpr_non_reg.push((ARG_GPRS[0], rp)),
                            }
                            gi = 1;
                        }
                    }

                    for (&arg, abi) in args.iter().zip(arg_abis.iter()) {
                        match abi {
                            CAbiArg::Scalar(aty, _) if is_fp_or_vec(*aty) => {
                                if xi < 8 {
                                    match val_home[arg.0 as usize] {
                                        ValHome::FReg(sx) => vec_reg_moves.push((xi, sx, *aty)),
                                        _ => vec_non_reg.push((xi, arg)),
                                    }
                                    xi += 1;
                                } else {
                                    stack_args.push(X64StackArg::ScalarFp(arg, *aty, stack_out_off));
                                    stack_out_off += 8;
                                }
                            }
                            CAbiArg::Scalar(_, _) => {
                                if gi < ARG_GPRS.len() {
                                    match val_home[arg.0 as usize] {
                                        ValHome::Reg(sr) => gpr_reg_moves.push((ARG_GPRS[gi], sr)),
                                        _ => gpr_non_reg.push((ARG_GPRS[gi], arg)),
                                    }
                                    gi += 1;
                                } else {
                                    stack_args.push(X64StackArg::ScalarGpr(arg, stack_out_off));
                                    stack_out_off += 8;
                                }
                            }
                            CAbiArg::Struct(st) => {
                                if st.sysv_classes.is_empty() {
                                    let nwords = st.c_size.div_ceil(8).max(1) as usize;
                                    stack_args.push(X64StackArg::StructBytes(
                                        arg,
                                        nwords,
                                        stack_out_off,
                                    ));
                                    stack_out_off += (nwords as i32) * 8;
                                } else {
                                    let need_g = st
                                        .sysv_classes
                                        .iter()
                                        .filter(|&&c| c == EightbyteClass::Integer)
                                        .count();
                                    let need_x = st
                                        .sysv_classes
                                        .iter()
                                        .filter(|&&c| c == EightbyteClass::Sse)
                                        .count() as u8;
                                    if gi + need_g <= ARG_GPRS.len() && xi + need_x <= 8 {
                                        for (k, &cls) in st.sysv_classes.iter().enumerate() {
                                            let bo = (k as i32) * 8;
                                            match cls {
                                                EightbyteClass::Integer => {
                                                    struct_gpr_loads.push((ARG_GPRS[gi], arg, bo));
                                                    gi += 1;
                                                }
                                                EightbyteClass::Sse => {
                                                    struct_sse_loads.push((xi, arg, bo));
                                                    xi += 1;
                                                }
                                            }
                                        }
                                    } else {
                                        let nwords = st.sysv_classes.len();
                                        stack_args.push(X64StackArg::StructBytes(
                                            arg,
                                            nwords,
                                            stack_out_off,
                                        ));
                                        stack_out_off += (nwords as i32) * 8;
                                    }
                                }
                            }
                        }
                    }

                    // 3. Allocate outgoing stack frame (stack args + staging slots for GPR struct eightbytes)
                    let staging_base = stack_out_off;
                    let staging_bytes = (struct_gpr_loads.len() as i32) * 8;
                    let stack_pad = (staging_base + staging_bytes + 15) & !15;
                    if stack_pad > 0 {
                        a.sub_imm32(RSP, stack_pad);
                        for sa in &stack_args {
                            match sa {
                                X64StackArg::ScalarGpr(arg, off) => {
                                    let rg = read_gpr_reg(a, *arg, SCRATCH_A);
                                    a.store_mem64(RSP, *off, rg);
                                }
                                X64StackArg::ScalarFp(arg, aty, off) => {
                                    let xr = read_vec_reg(a, *arg, XMM_SCRATCH_A);
                                    match *aty {
                                        SsaTy::F32 => a.movss_m_x(RSP, *off, xr),
                                        _ => a.movsd_m_x(RSP, *off, xr),
                                    }
                                }
                                X64StackArg::StructBytes(arg_ptr, nwords, off) => {
                                    let pr = read_gpr_reg(a, *arg_ptr, SCRATCH_A);
                                    for k in 0..*nwords {
                                        let bo = (k as i32) * 8;
                                        a.load_mem64(SCRATCH_B, pr, bo);
                                        a.store_mem64(RSP, *off + bo, SCRATCH_B);
                                    }
                                }
                            }
                        }
                        for (idx, &(_, arg_ptr, bo)) in struct_gpr_loads.iter().enumerate() {
                            let pr = read_gpr_reg(a, arg_ptr, SCRATCH_A);
                            a.load_mem64(SCRATCH_B, pr, bo);
                            a.store_mem64(RSP, staging_base + (idx as i32) * 8, SCRATCH_B);
                        }
                    }

                    // 4. Scalar FP args into XMM0..XMM7
                    emit_parallel_vec_moves(a, &vec_reg_moves)?;
                    for (dst_x, arg) in vec_non_reg {
                        read_vec_into(a, arg, dst_x);
                    }

                    // 5. Struct SSE eightbytes into disjoint XMM regs (GPR arg_ptrs untouched!)
                    for &(dst_x, arg_ptr, bo) in &struct_sse_loads {
                        let pr = read_gpr_reg(a, arg_ptr, SCRATCH_A);
                        a.movsd_x_m(dst_x, pr, bo);
                    }

                    // 6. Route `fn_ptr` into R10 for `CallIndirectC`
                    if let Some(fp) = fn_ptr_opt {
                        match val_home[fp.0 as usize] {
                            ValHome::Reg(sr) => gpr_reg_moves.push((R10, sr)),
                            _ => gpr_non_reg.push((R10, fp)),
                        }
                    }

                    // 7. Scalar GPR args + hidden RDI sret + R10 fn_ptr
                    emit_parallel_gpr_moves(a, &gpr_reg_moves)?;
                    for (dst_g, arg) in gpr_non_reg {
                        read_gpr_into(a, arg, dst_g);
                    }

                    // 8. Load staged struct GPR eightbytes into their disjoint target GPRs
                    for (idx, &(dst_g, _, _)) in struct_gpr_loads.iter().enumerate() {
                        a.load_mem64(dst_g, RSP, staging_base + (idx as i32) * 8);
                    }

                    // 9. SysV variadic AL = number of XMM registers used + vzeroupper + call!
                    if xi == 0 {
                        a.xor_reg(RAX, RAX);
                    } else {
                        a.mov_imm64(RAX, xi as u64);
                    }
                    if uses_ymm_zmm {
                        a.vzeroupper();
                    }
                    if let Some(callee) = callee_opt {
                        if let Some(&target) = fn_labels.get(callee) {
                            a.call_label(target);
                        } else {
                            a.call_import(rt.import_name(callee));
                        }
                    } else {
                        a.call_reg(R10);
                    }

                    // 10. Restore outgoing stack space
                    if stack_pad > 0 {
                        a.add_imm32(RSP, stack_pad);
                    }

                    // 11. Unpack return value (scalar or SysV struct)
                    match ret_abi {
                        CAbiArg::Scalar(ret_ty, _) => {
                            if let Some(d) = dst {
                                if is_fp_or_vec(*ret_ty) {
                                    commit_vec(a, *d, 0);
                                } else {
                                    commit_gpr(a, *d, RAX);
                                }
                            }
                        }
                        CAbiArg::Struct(st) => {
                            if !st.sysv_classes.is_empty() {
                                let roff = c_ret_ptr_off.expect("c_ret_ptr_off");
                                a.load_rbp64(SCRATCH_B, roff);
                                let mut ret_gi = 0usize;
                                let mut ret_xi = 0u8;
                                for (k, &cls) in st.sysv_classes.iter().enumerate() {
                                    let bo = (k as i32) * 8;
                                    match cls {
                                        EightbyteClass::Integer => {
                                            let r = if ret_gi == 0 { RAX } else { RDX };
                                            a.store_mem64(SCRATCH_B, bo, r);
                                            ret_gi += 1;
                                        }
                                        EightbyteClass::Sse => {
                                            a.movsd_m_x(SCRATCH_B, bo, ret_xi);
                                            ret_xi += 1;
                                        }
                                    }
                                }
                            }
                            // Else (MEMORY): callee already wrote directly into [ret_ptr]!
                        }
                    }
                }
                SsaInst::TargetOs { dst } => {
                    let rd = dst_gpr_for(*dst, SCRATCH_A);
                    a.mov_imm64(rd, if a.windows { 3 } else { 2 });
                    commit_gpr(a, *dst, rd);
                }
            }
            let delta_i = a.inst_count.saturating_sub(before_insts);
            let delta_b = a.code.len().saturating_sub(before_bytes);
            let remat_n = cur_const_remat.get();
            let mut spill_n = cur_spills.get();
            if spill_n == 0 && touches_folded_stack && delta_i > 0 {
                spill_n = 1;
            }
            let st = &mut blk_stats[bi];
            st.insts += delta_i;
            st.bytes += delta_b;
            st.spills += spill_n;
            st.const_remat += remat_n;
            if remat_n > 0 {
                st.const_remat_vals.extend(cur_const_vals.borrow().iter().copied());
            }
            if inst_is_check {
                st.checks += 1;
            }
            let has_call = if let Some(cname) = inst_call {
                st.calls.push(cname);
                true
            } else {
                false
            };
            let attr_span = if inst_span > 0 { inst_span } else { last_blk_span };
            if delta_i > 0 || remat_n > 0 || spill_n > 0 || has_call || inst_is_check {
                st.span_entries.push(flint_ir::LoopLineCost {
                    span_start: attr_span,
                    insts: delta_i,
                    bytes: delta_b,
                    has_const_remat: remat_n > 0,
                    has_spill: spill_n > 0,
                    has_call,
                    has_check: inst_is_check,
                });
            }
        }

        // 9. Emit Terminator (compare-and-branch fusion + fallthrough elimination)
        let term_before_i = a.inst_count;
        let term_before_b = a.code.len();
        cur_const_remat.set(0);
        cur_const_vals.borrow_mut().clear();
        cur_spills.set(0);
        let term_touches_folded_stack = fused_branch_cmp[bi].is_some_and(|(_, l, r)| {
            matches!(val_home[l.0 as usize], ValHome::Stack(_))
                || matches!(val_home[r.0 as usize], ValHome::Stack(_))
        });
        let next_bb = bi + 1;
        match &blk.term {
            Terminator::Jump { target, args } => {
                emit_block_args(a, *target, args);
                if target.0 as usize != next_bb {
                    a.jmp(bb_labels[target.0 as usize]);
                }
            }
            Terminator::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => {
                let has_edge_args = !then_args.is_empty() || !else_args.is_empty();
                let cc = if let Some((op, lhs, rhs)) = fused_branch_cmp[bi] {
                    emit_int_cmp(a, lhs, rhs, &val_home, &val_const, &read_gpr_reg);
                    cmp_op_to_cc(op).unwrap()
                } else {
                    let rc = read_gpr_reg(a, *cond, SCRATCH_A);
                    a.test_reg(rc, rc);
                    Cc::Ne
                };
                if !has_edge_args {
                    if else_bb.0 as usize == next_bb {
                        a.jcc(cc, bb_labels[then_bb.0 as usize]);
                    } else if then_bb.0 as usize == next_bb {
                        a.jcc(cc.invert(), bb_labels[else_bb.0 as usize]);
                    } else {
                        a.jcc(cc, bb_labels[then_bb.0 as usize]);
                        a.jmp(bb_labels[else_bb.0 as usize]);
                    }
                } else {
                    let then_tramp = a.new_label("br_then_args");
                    a.jcc(cc, then_tramp);
                    emit_block_args(a, *else_bb, else_args);
                    if else_bb.0 as usize != next_bb {
                        a.jmp(bb_labels[else_bb.0 as usize]);
                    }
                    a.bind(then_tramp);
                    emit_block_args(a, *then_bb, then_args);
                    a.jmp(bb_labels[then_bb.0 as usize]);
                }
            }
            Terminator::Return(opt) => {
                let mut ret_is_wide = false;
                if let Some(cabi) = &f.c_abi {
                    if let CAbiArg::Struct(st) = &cabi.ret {
                        if a.windows && !win_abi::by_address(true, st) {
                            a.load_rbp64(RAX, c_abi_ret_buf_off.unwrap());
                        } else if a.windows || st.sysv_classes.is_empty() {
                            // SysV MEMORY (>16B): return hidden sret pointer in RAX
                            a.load_rbp64(RAX, c_abi_sret_save_off.unwrap());
                        } else {
                            let buf_off = c_abi_ret_buf_off.unwrap();
                            let mut ret_gi = 0usize;
                            let mut ret_xi = 0u8;
                            for (k, &cls) in st.sysv_classes.iter().enumerate() {
                                let bo = buf_off + (k as i32) * 8;
                                match cls {
                                    EightbyteClass::Integer => {
                                        let r = if ret_gi == 0 { RAX } else { RDX };
                                        a.load_rbp64(r, bo);
                                        ret_gi += 1;
                                    }
                                    EightbyteClass::Sse => {
                                        a.movsd_x_m(ret_xi, RBP, bo);
                                        ret_xi += 1;
                                    }
                                }
                            }
                        }
                    } else if let Some(v) = opt {
                        let ty = val_ty[v.0 as usize];
                        if is_fp_or_vec(ty) {
                            ret_is_wide = matches!(ty, SsaTy::V256 | SsaTy::V512);
                            read_vec_into(a, *v, 0);
                        } else {
                            read_gpr_into(a, *v, RAX);
                        }
                    }
                } else if let Some(v) = opt {
                    let ty = val_ty[v.0 as usize];
                    if is_fp_or_vec(ty) {
                        ret_is_wide = matches!(ty, SsaTy::V256 | SsaTy::V512);
                        read_vec_into(a, *v, 0);
                    } else {
                        read_gpr_into(a, *v, RAX);
                    }
                }
                if uses_ymm_zmm && !ret_is_wide {
                    a.vzeroupper();
                }
                if let Some(at) = win_xmm_save {
                    win_abi::restore_xmm(a, at);
                }
                if !frameless {
                    if local_sub > 0 {
                        a.add_imm32(RSP, local_sub);
                    }
                    for &r in used_callee_saved.iter().rev() {
                        a.pop(r);
                    }
                    a.pop(RBP);
                }
                a.ret();
            }
        }
        let term_delta_i = a.inst_count.saturating_sub(term_before_i);
        let term_delta_b = a.code.len().saturating_sub(term_before_b);
        let term_remat = cur_const_remat.get();
        let mut term_spills = cur_spills.get();
        if term_spills == 0 && term_touches_folded_stack && term_delta_i > 0 {
            term_spills = 1;
        }
        let term_span = opt_report
            .and_then(|r| {
                blk.term
                    .uses()
                    .into_iter()
                    .find_map(|u| r.val_spans.get(&u.0).copied())
            })
            .unwrap_or(last_blk_span);
        let st = &mut blk_stats[bi];
        st.insts += term_delta_i;
        st.bytes += term_delta_b;
        st.spills += term_spills;
        st.const_remat += term_remat;
        if term_remat > 0 {
            st.const_remat_vals.extend(cur_const_vals.borrow().iter().copied());
        }
        if term_delta_i > 0 || term_remat > 0 || term_spills > 0 {
            st.span_entries.push(flint_ir::LoopLineCost {
                span_start: term_span,
                insts: term_delta_i,
                bytes: term_delta_b,
                has_const_remat: term_remat > 0,
                has_spill: term_spills > 0,
                has_call: false,
                has_check: false,
            });
        }
    }

    if a.windows && !frameless {
        win_abi::end_function(a);
    }

    // 10. Build per-loop codegen & live-register-pressure diagnostics
    let nat_loops = flint_ir::detect_natural_loops(f);
    let mut slot_name_cache: Vec<String> = (0..n_slots)
        .map(|si| {
            opt_report
                .and_then(|r| r.slot_names.get(&(si as u32)).cloned())
                .unwrap_or_default()
        })
        .collect();
    if let Some(r) = opt_report {
        for blk in &f.blocks {
            for inst in &blk.insts {
                match inst {
                    SsaInst::SlotLoad { dst, slot, .. } => {
                        let si = slot.0 as usize;
                        if slot_name_cache[si].is_empty() {
                            if let Some(h) = r.val_hints.get(&dst.0) {
                                slot_name_cache[si] = h.clone();
                            }
                        }
                    }
                    SsaInst::SlotStore { slot, val } => {
                        let si = slot.0 as usize;
                        if slot_name_cache[si].is_empty() {
                            if let Some(h) = r.val_hints.get(&val.0) {
                                slot_name_cache[si] = h.clone();
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    for (si, nm) in slot_name_cache.iter_mut().enumerate() {
        if nm.is_empty() {
            *nm = format!("s{si}");
        }
    }

    let mut loops: Vec<flint_ir::LoopCodegenDiag> = Vec::with_capacity(nat_loops.len());
    for lp in nat_loops {
        let mut diag = flint_ir::LoopCodegenDiag {
            header_block: lp.header,
            depth: lp.depth,
            block_count: lp.body.len(),
            header_span: blk_stats[lp.header].first_span,
            min_span: u32::MAX,
            max_span: 0,
            ..Default::default()
        };
        let mut loop_has_call = false;
        let mut hoisted_consts_used: BTreeSet<u64> = BTreeSet::new();
        let mut remat_set: BTreeSet<u64> = BTreeSet::new();
        let mut span_agg: BTreeMap<u32, flint_ir::LoopLineCost> = BTreeMap::new();
        let mut spilled_set: Vec<String> = Vec::new();
        let mut seen_spilled: BTreeSet<String> = BTreeSet::new();

        for &bi in &lp.body {
            let st = &blk_stats[bi];
            diag.insts += st.insts;
            diag.bytes += st.bytes;
            diag.spills_in_loop += st.spills;
            diag.const_remat_count += st.const_remat;
            for &cv in &st.const_remat_vals {
                remat_set.insert(cv);
            }
            diag.check_guards += st.checks;
            for cname in &st.calls {
                *diag.calls_in_loop.entry(cname.clone()).or_insert(0) += 1;
            }
            if !blk_calls[bi].is_empty() {
                loop_has_call = true;
            }
            for e in &st.span_entries {
                if e.span_start > 0 {
                    diag.min_span = diag.min_span.min(e.span_start);
                    diag.max_span = diag.max_span.max(e.span_start);
                }
                let entry = span_agg
                    .entry(e.span_start)
                    .or_insert_with(|| flint_ir::LoopLineCost {
                        span_start: e.span_start,
                        ..Default::default()
                    });
                entry.insts += e.insts;
                entry.bytes += e.bytes;
                entry.has_const_remat |= e.has_const_remat;
                entry.has_spill |= e.has_spill;
                entry.has_call |= e.has_call;
                entry.has_check |= e.has_check;
            }
            for inst in &f.blocks[bi].insts {
                for u in inst.uses() {
                    if let Some(c) = val_const[u.0 as usize] {
                        if const_reg.contains_key(&c) {
                            hoisted_consts_used.insert(c);
                        }
                    }
                    if needs_stack_val[u.0 as usize] {
                        let nm = opt_report
                            .and_then(|r| r.val_hints.get(&u.0).cloned())
                            .unwrap_or_else(|| format!("v{}", u.0));
                        if seen_spilled.insert(nm.clone()) {
                            spilled_set.push(nm);
                        }
                    }
                }
                if let Some((d, _)) = inst.dst() {
                    if needs_stack_val[d.0 as usize] {
                        let nm = opt_report
                            .and_then(|r| r.val_hints.get(&d.0).cloned())
                            .unwrap_or_else(|| format!("v{}", d.0));
                        if seen_spilled.insert(nm.clone()) {
                            spilled_set.push(nm);
                        }
                    }
                }
            }
            for u in f.blocks[bi].term.uses() {
                if let Some(c) = val_const[u.0 as usize] {
                    if const_reg.contains_key(&c) {
                        hoisted_consts_used.insert(c);
                    }
                }
            }
        }
        if diag.min_span == u32::MAX {
            diag.min_span = 0;
        }
        if diag.header_span == 0 {
            diag.header_span = diag.min_span;
        }
        diag.const_remat_vals = remat_set.into_iter().collect();
        diag.span_costs = span_agg.into_values().collect();
        diag.gpr_budget = if loop_has_call {
            CALLEE_SAVED_GPRS.len()
        } else if reserve_temp_gprs {
            10
        } else {
            CALLEE_SAVED_GPRS.len() + CALLER_SAVED_GPRS.len()
        };

        // Live-across-loop GPR slots (`live_in[header]`)
        let hdr_off = lp.header * words;
        for si in 0..n_slots {
            if is_fp_or_vec(f.slots[si]) || slot_weights[si] == 0 {
                continue;
            }
            let wd = si >> 6;
            let bit = 1u64 << (si & 63);
            if (live_in[hdr_off + wd] & bit) != 0 {
                diag.live_across.push(slot_name_cache[si].clone());
            }
        }

        // Peak simultaneous GPR pressure & spilled slots inside `lp.body`
        let hoisted_n = hoisted_consts_used.len();
        let mut peak_gpr = diag.live_across.len() + hoisted_n;
        let mut body_spilled_slots: Vec<String> = Vec::new();
        let mut seen_slot_spilled: BTreeSet<String> = BTreeSet::new();
        for &bi in &lp.body {
            let blen = f.blocks[bi].insts.len();
            let mut active_slots_in_blk: Vec<(usize, usize, usize)> = Vec::new();
            for si in 0..n_slots {
                if slot_weights[si] == 0 {
                    continue;
                }
                if let Ok(idx) = slot_spans[si].binary_search_by_key(&bi, |&(b, _, _)| b) {
                    let (_, s, e) = slot_spans[si][idx];
                    if !is_fp_or_vec(f.slots[si]) {
                        active_slots_in_blk.push((si, s, e));
                    }
                    if slot_stack_off[si].is_some()
                        && seen_slot_spilled.insert(slot_name_cache[si].clone())
                    {
                        body_spilled_slots.push(slot_name_cache[si].clone());
                    }
                }
            }
            let mut active_vals_in_blk: Vec<(usize, usize)> = Vec::new();
            for (ii, inst) in f.blocks[bi].insts.iter().enumerate() {
                if skip_inst[bi][ii] {
                    continue;
                }
                if let Some((d, ty)) = inst.dst() {
                    let di = d.0 as usize;
                    if !is_fp_or_vec(ty)
                        && !matches!(val_home[di], ValHome::Imm(_))
                        && !matches!(inst, SsaInst::SlotLoad { .. })
                    {
                        let lu = val_last_use[di];
                        let end_i = if lu == u32::MAX { ii } else { (lu as usize).min(blen) };
                        if end_i > ii {
                            active_vals_in_blk.push((ii, end_i));
                        }
                    }
                }
            }
            for ii in 0..=blen {
                let s_live = active_slots_in_blk
                    .iter()
                    .filter(|&&(_, s, e)| s <= ii && ii <= e)
                    .count();
                let v_live = active_vals_in_blk
                    .iter()
                    .filter(|&&(s, e)| s <= ii && ii < e)
                    .count();
                peak_gpr = peak_gpr.max(s_live + v_live + hoisted_n);
            }
        }
        diag.peak_gpr_pressure = peak_gpr;
        for nm in spilled_set {
            if seen_slot_spilled.insert(nm.clone()) {
                body_spilled_slots.push(nm);
            }
        }
        diag.spilled_vars = body_spilled_slots;
        loops.push(diag);
    }

    let spilled_slots = slot_stack_off.iter().filter(|o| o.is_some()).count();
    let mut spilled_vals = 0usize;
    let mut spilled_details: Vec<(String, u32, usize)> = Vec::new();
    for (vi, &sp) in needs_stack_val.iter().enumerate() {
        if sp {
            spilled_vals += 1;
            let uses = val_uses.get(vi).copied().unwrap_or(0) as usize;
            let hint = opt_report
                .and_then(|r| r.val_hints.get(&(vi as u32)))
                .cloned()
                .unwrap_or_else(|| format!("v{vi}"));
            let src_off = opt_report
                .and_then(|r| r.val_spans.get(&(vi as u32)))
                .copied()
                .unwrap_or(0);
            spilled_details.push((hint, src_off, uses));
        }
    }
    spilled_details.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

    Ok(X64FnCodegenReport {
        frame_bytes: if frameless { 0 } else { (total_below_rbp as u32) + 8 },
        frameless,
        is_leaf,
        callee_saved_regs: used_callee_saved,
        spilled_slots,
        spilled_vals,
        code_bytes: a.code.len().saturating_sub(fn_start_byte),
        spilled_details,
        pc_span_map,
        loops,
    })
}


/// `xmm13 * xmm14 + xmm15`, rounded one time. Returns the register of the result.
///
/// A function that uses 256-bit registers can only run on a CPU with FMA3. Each other function tests
/// the flag, and calls `slow` until the flag says that the CPU has FMA3.
fn emit_fused_mul_add(
    a: &mut X64Asm,
    lanes: i32,
    is_f32: bool,
    slow: Label,
    has_fma3: bool,
    has_flag: bool,
) -> u8 {
    let fast = a.new_label("x64_fma_fast");
    let done = a.new_label("x64_fma_end");
    if !has_fma3 {
        if has_flag {
            a.cmp_flag_imm8(FMA_FLAG, 1);
            a.jcc(Cc::E, fast);
        }
        a.call_label(slow);
        a.movaps_x_x(XMM_SCRATCH_C, XMM_SCRATCH_A);
        if !has_flag {
            return XMM_SCRATCH_C;
        }
        a.jmp(done);
    }
    a.bind(fast);
    emit_fma3(a, XMM_SCRATCH_A, XMM_SCRATCH_B, XMM_SCRATCH_C, lanes, is_f32);
    a.bind(done);
    XMM_SCRATCH_C
}
