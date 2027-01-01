//! Per-function ARM64 liveness, graph-coloring regalloc, and instruction lowering.

use super::*;

fn arm64_const_inst_count(val: u64) -> usize {
    1 + usize::from(((val >> 16) & 0xFFFF) != 0)
        + usize::from(((val >> 32) & 0xFFFF) != 0)
        + usize::from(((val >> 48) & 0xFFFF) != 0)
}

/// Compute `(align, byte_size)` for a C-ABI stack argument on ARM64.
/// - Apple Darwin ARM64 (`is_darwin == true`): fundamental scalars and HFAs pack on the stack
///   at their natural size and alignment (`u8`/`i8`/`bool`: 1/1, `u16`/`i16`: 2/2, `u32`/`i32`/`f32`:
///   4/4, `u64`/`i64`/`ptr`/`f64`: 8/8, `v128`: 16/16, `HFA(f32 x k)`: 4/(4*k), `HFA(f64 x k)`:
///   8/(8*k)); non-HFA structs `<= 16B` align to `max(8, c_align)` and advance by `align_up(c_size, 8)`
///   (matching Apple Clang / Darwin AAPCS64).
/// - Linux AAPCS64 (`is_darwin == false`): every stack slot is 8-byte aligned and an 8-byte multiple
///   (16-byte aligned for `V128` or 16-byte-aligned structs).
pub(super) fn arm64_c_abi_stack_slot(abi: &CAbiArg, is_darwin: bool) -> (u32, u32) {
    match abi {
        CAbiArg::Scalar(ty, sz) => {
            if *ty == SsaTy::V128 {
                (16, 16)
            } else if is_darwin {
                if *ty == SsaTy::F32 {
                    (4, 4)
                } else if *ty == SsaTy::F64 {
                    (8, 8)
                } else {
                    let s = (*sz as u32).clamp(1, 8);
                    (s, s)
                }
            } else {
                (8, 8)
            }
        }
        CAbiArg::Struct(st) => {
            if let Some((is_f64, count)) = st.hfa {
                if is_darwin {
                    let esz = if is_f64 { 8 } else { 4 };
                    (esz, esz * (count as u32))
                } else {
                    (8, st.c_size.div_ceil(8).max(1) * 8)
                }
            } else if st.c_size <= 16 {
                (st.c_align.max(8), st.c_size.div_ceil(8).max(1) * 8)
            } else {
                (8, 8)
            }
        }
    }
}

fn align_up_u32(v: u32, align: u32) -> u32 {
    let a = align.max(1);
    (v + a - 1) & !(a - 1)
}

/// Emit `ldr{b,h,w,x} dst, [sp + off]` handling arbitrary stack offsets using `SCRATCH_C`/`SCRATCH_D`.
fn emit_load_sp_int(a: &mut Asm, dst_gpr: u32, off: u32, size: u8) {
    let (base, eff) = match size {
        1 if off < 4096 => (31, off),
        2 if off < 8192 && off.is_multiple_of(2) => (31, off),
        4 if off < 16384 && off.is_multiple_of(4) => (31, off),
        8 if off < 32768 && off.is_multiple_of(8) => (31, off),
        _ => {
            a.mov_sp(SCRATCH_C, 31);
            a.mov_imm64(SCRATCH_D, off as u64);
            a.add_reg(SCRATCH_C, SCRATCH_C, SCRATCH_D);
            (SCRATCH_C, 0)
        }
    };
    match size {
        1 => a.ldrb_imm(dst_gpr, base, eff),
        2 => a.ldrh_imm(dst_gpr, base, eff),
        4 => a.ldr_u32(dst_gpr, base, eff),
        _ => a.ldr_u64(dst_gpr, base, eff),
    }
}

/// Emit `str{b,h,w,x} src, [sp + off]` handling arbitrary stack offsets using `SCRATCH_C`/`SCRATCH_D`.
fn emit_store_sp_int(a: &mut Asm, src_gpr: u32, off: u32, size: u8) {
    let (base, eff) = match size {
        1 if off < 4096 => (31, off),
        2 if off < 8192 && off.is_multiple_of(2) => (31, off),
        4 if off < 16384 && off.is_multiple_of(4) => (31, off),
        8 if off < 32768 && off.is_multiple_of(8) => (31, off),
        _ => {
            a.mov_sp(SCRATCH_C, 31);
            a.mov_imm64(SCRATCH_D, off as u64);
            a.add_reg(SCRATCH_C, SCRATCH_C, SCRATCH_D);
            (SCRATCH_C, 0)
        }
    };
    match size {
        1 => a.strb_imm(src_gpr, base, eff),
        2 => a.strh_imm(src_gpr, base, eff),
        4 => a.str_u32(src_gpr, base, eff),
        _ => a.str_u64(src_gpr, base, eff),
    }
}

/// Emit `ldr {s,d,q}dst, [sp + off]` handling arbitrary stack offsets using `SCRATCH_C`/`SCRATCH_D`.
fn emit_load_sp_fp(a: &mut Asm, dst_fp: u32, off: u32, ty: SsaTy) {
    let (base, eff) = match ty {
        SsaTy::F32 if off < 16384 && off.is_multiple_of(4) => (31, off),
        SsaTy::F64 if off < 32768 && off.is_multiple_of(8) => (31, off),
        SsaTy::V128 if off < 65536 && off.is_multiple_of(16) => (31, off),
        _ => {
            a.mov_sp(SCRATCH_C, 31);
            a.mov_imm64(SCRATCH_D, off as u64);
            a.add_reg(SCRATCH_C, SCRATCH_C, SCRATCH_D);
            (SCRATCH_C, 0)
        }
    };
    match ty {
        SsaTy::F32 => a.ldr_s_imm(dst_fp, base, eff),
        SsaTy::F64 => a.ldr_d_imm(dst_fp, base, eff),
        SsaTy::V128 => a.ldr_q_imm(dst_fp, base, eff),
        _ => a.ldr_d_imm(dst_fp, base, eff),
    }
}

/// Emit `str {s,d,q}src, [sp + off]` handling arbitrary stack offsets using `SCRATCH_C`/`SCRATCH_D`.
fn emit_store_sp_fp(a: &mut Asm, src_fp: u32, off: u32, ty: SsaTy) {
    let (base, eff) = match ty {
        SsaTy::F32 if off < 16384 && off.is_multiple_of(4) => (31, off),
        SsaTy::F64 if off < 32768 && off.is_multiple_of(8) => (31, off),
        SsaTy::V128 if off < 65536 && off.is_multiple_of(16) => (31, off),
        _ => {
            a.mov_sp(SCRATCH_C, 31);
            a.mov_imm64(SCRATCH_D, off as u64);
            a.add_reg(SCRATCH_C, SCRATCH_C, SCRATCH_D);
            (SCRATCH_C, 0)
        }
    };
    match ty {
        SsaTy::F32 => a.str_s_imm(src_fp, base, eff),
        SsaTy::F64 => a.str_d_imm(src_fp, base, eff),
        SsaTy::V128 => a.str_q_imm(src_fp, base, eff),
        _ => a.str_d_imm(src_fp, base, eff),
    }
}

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
    a: &mut Asm,
    orig_f: &SsaFn,
    opt_rep: Option<&flint_ir::FnOptReport>,
    fn_labels: &BTreeMap<String, Label>,
    str_offs: &[usize],
    rt: &RuntimeLabels<'_>,
    faults: Arm64Faults,
) -> Result<FnCodegenReport, String> {
    let start_code_bytes = a.predicted_text_size();
    let lbl = fn_labels[&orig_f.name];
    a.bind(lbl);
    let cleaned = simplify_arm64_cfg(orig_f);
    let f = &cleaned;

    // Reject x86-64 AVX2/AVX-512 wide vector types early with a clear diagnostic.
    if is_unsupported_wide_vec(f.ret)
        || f.params.iter().any(|(_, ty)| is_unsupported_wide_vec(*ty))
        || f.slots.iter().any(|ty| is_unsupported_wide_vec(*ty))
    {
        return Err(format!(
            "function `{}` uses V256/V512 SIMD types which require x86-64 AVX2/AVX-512 target",
            f.name
        ));
    }

    // 1. Compute loop nesting depth per block (each backedge `target <= bi` adds 1 to `[target..=bi]`).
    let mut loop_depth = vec![0u32; f.blocks.len()];
    for (bi, blk) in f.blocks.iter().enumerate() {
        let targets: Vec<usize> = match &blk.term {
            Terminator::Jump { target, .. } => vec![target.0 as usize],
            Terminator::Branch { then_bb, else_bb, .. } => {
                vec![then_bb.0 as usize, else_bb.0 as usize]
            }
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

    // 2. Exact backward dataflow liveness + priority-ordered interference coloring for `SlotId`s!
    //    - Call-free slots use caller-saved `x1..x8` FIRST (zero prologue/epilogue save!), then `x19..x28`.
    //    - Call-crossing slots use callee-saved `x19..x28`.
    //    - Slots with disjoint live ranges SHARE the same physical GPR!
    let is_leaf = !f
        .blocks
        .iter()
        .any(|b| b.insts.iter().any(is_call_like));
    let n_slots = f.slots.len();
    let n_blocks = f.blocks.len();
    let n_vals = f.next_val as usize;
    let mut slot_weights = vec![0u64; n_slots];
    let mut has_argv = false;

    // Precompute ValId defining block & last use per block using flat O(1) Vecs
    let mut val_def_bb: Vec<u32> = vec![u32::MAX; n_vals];
    let mut val_ty: Vec<SsaTy> = vec![SsaTy::I64; n_vals];
    let mut val_const: Vec<Option<u64>> = vec![None; n_vals];
    let mut val_uses: Vec<u32> = vec![0; n_vals];
    let mut cross_block: Vec<bool> = vec![false; n_vals];
    let mut val_last_use: Vec<u32> = vec![u32::MAX; n_vals];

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
        abi_reg: u32,
        fp_ty: Option<SsaTy>,
    }
    let mut skip_inst: Vec<Vec<bool>> = f.blocks.iter().map(|b| vec![false; b.insts.len()]).collect();
    let mut direct_entry_cands: Vec<DirectEntryCand> = Vec::new();
    if f.c_abi.is_none() && !f.blocks.is_empty() {
        let mut param_gpr_map: Vec<u32> = vec![u32::MAX; n_vals];
        let mut param_fpr_map: Vec<(u32, SsaTy)> = vec![(u32::MAX, SsaTy::I64); n_vals];
        let mut gpr_i = 0u32;
        let mut fpr_i = 0u32;
        for &(pv, ty) in &f.blocks[0].params {
            if is_fp_or_v128(ty) {
                if fpr_i < 8 {
                    param_fpr_map[pv.0 as usize] = (fpr_i, ty);
                }
                fpr_i += 1;
            } else {
                if gpr_i < 14 {
                    param_gpr_map[pv.0 as usize] = gpr_i;
                }
                gpr_i += 1;
            }
        }
        let mut seen_direct_slot = vec![false; n_slots];
        for (ii, inst) in f.blocks[0].insts.iter().enumerate() {
            if let SsaInst::SlotStore { slot, val } = inst {
                let si = slot.0 as usize;
                let pgpr = param_gpr_map[val.0 as usize];
                let (pfpr, pty) = param_fpr_map[val.0 as usize];
                if !seen_direct_slot[si] && val_uses[val.0 as usize] == 1 {
                    if pgpr != u32::MAX {
                        direct_entry_cands.push(DirectEntryCand {
                            ii,
                            slot_idx: si,
                            val: *val,
                            abi_reg: pgpr,
                            fp_ty: None,
                        });
                        seen_direct_slot[si] = true;
                        continue;
                    }
                    if pfpr != u32::MAX {
                        direct_entry_cands.push(DirectEntryCand {
                            ii,
                            slot_idx: si,
                            val: *val,
                            abi_reg: pfpr,
                            fp_ty: Some(pty),
                        });
                        seen_direct_slot[si] = true;
                        continue;
                    }
                }
            }
            break;
        }
    }

    // Build per-block slot USE/DEF flat u64 bitsets, successor lists, and call indices
    let words = n_slots.div_ceil(64).max(1);
    let mut slot_has_load = vec![false; n_slots];
    let mut blk_use: Vec<u64> = vec![0; n_blocks * words];
    let mut blk_def: Vec<u64> = vec![0; n_blocks * words];
    let mut blk_succs: Vec<[usize; 2]> = vec![[usize::MAX; 2]; n_blocks];
    let mut blk_succ_cnt: Vec<u8> = vec![0; n_blocks];
    let mut blk_calls: Vec<Vec<usize>> = vec![Vec::new(); n_blocks];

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
            Terminator::Branch { then_bb, else_bb, .. } => {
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

    // Backward fixed-point liveness iteration over flat u64 bitsets (zero allocations per iter!)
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
    let mut direct_entry_params: Vec<(u32, usize)> = Vec::new();
    let mut direct_entry_fp_params: Vec<(u32, usize, SsaTy)> = Vec::new();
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
            if let Some(pty) = cand.fp_ty {
                direct_entry_fp_params.push((cand.abi_reg, si, pty));
            } else {
                direct_entry_params.push((cand.abi_reg, si));
            }
        }
    }

    // Compute per-slot active spans `slot_spans[si]`: Vec<(bi, start_ii, end_ii)> and `slot_crosses_call[si]`
    let mut slot_spans: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); n_slots];
    let mut slot_crosses_call = vec![false; n_slots];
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
            for &ci in &blk_calls[bi] {
                if (s_i < ci || (s_i == 0 && is_live_in)) && ci < e_i {
                    slot_crosses_call[si] = true;
                    break;
                }
                if ci == e_i && is_live_out {
                    slot_crosses_call[si] = true;
                    break;
                }
            }
        }
    }

    let spans_interfere = |a: &[(usize, usize, usize)], b: &[(usize, usize, usize)]| -> bool {
        let (mut i, mut j) = (0usize, 0usize);
        while i < a.len() && j < b.len() {
            let (ba, sa, ea) = a[i];
            let (bb, sb, eb) = b[j];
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

    // Priority-ordered graph coloring on exact per-block slot live spans
    let mut scalar_slots: Vec<(usize, u64)> = f
        .slots
        .iter()
        .enumerate()
        .filter(|(i, ty)| !is_fp_or_v128(**ty) && slot_weights[*i] > 0)
        .map(|(i, _)| (i, slot_weights[i]))
        .collect();
    scalar_slots.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut slot_reg: Vec<Option<u32>> = vec![None; n_slots];
    let mut reg_assigned_slots: [Vec<usize>; 32] = std::array::from_fn(|_| Vec::new());
    let mut used_callee_mask: u32 = 0;

    for (si, _) in scalar_slots {
        let candidate_regs: &[u32] = if slot_crosses_call[si] && !faults.caller_saved_across_call {
            &CALLEE_SAVED_GPRS
        } else {
            &[1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28]
        };
        let mut chosen = None;
        for &r in candidate_regs {
            let list = &reg_assigned_slots[r as usize];
            let conflict = !list.is_empty()
                && list
                    .iter()
                    .any(|&other| spans_interfere(&slot_spans[si], &slot_spans[other]));
            if !conflict {
                chosen = Some(r);
                break;
            }
        }
        if let Some(r) = chosen {
            slot_reg[si] = Some(r);
            reg_assigned_slots[r as usize].push(si);
            if r >= 19 {
                used_callee_mask |= 1u32 << r;
            }
        }
    }

    // Priority-ordered graph coloring for FP (`F32`/`F64`) and call-free `V128` slots!
    // - Call-crossing `F32`/`F64` slots live in callee-saved `d8..d15` (lower 64 bits preserved by AAPCS64).
    // - Call-free `F32`/`F64` slots prefer caller-saved `v16..v23, v0..v7` first, then `d8..d15`.
    // - Call-free `V128` slots live in caller-saved `v16..v23, v0..v7` (upper 64 bits of `v8..v15` are NOT callee-saved).
    let mut slot_fp_reg: Vec<Option<u32>> = vec![None; n_slots];
    let mut fp_reg_assigned_slots: [Vec<usize>; 32] = std::array::from_fn(|_| Vec::new());
    let mut used_callee_fp_mask: u32 = 0;

    let mut fp_and_vec_slots: Vec<(usize, u64)> = f
        .slots
        .iter()
        .enumerate()
        .filter(|(i, ty)| is_fp_or_v128(**ty) && slot_weights[*i] > 0)
        .map(|(i, _)| (i, slot_weights[i]))
        .collect();
    fp_and_vec_slots.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    for (si, _) in fp_and_vec_slots {
        let ty = f.slots[si];
        let candidate_regs: &[u32] = if ty == SsaTy::V128 {
            if slot_crosses_call[si] {
                // Upper 64 bits of v8..v15 are NOT callee-saved on AAPCS64; spill call-crossing V128 slots.
                &[]
            } else {
                &CALLER_SAVED_FPRS
            }
        } else if slot_crosses_call[si] && !faults.caller_saved_across_call {
            &CALLEE_SAVED_FPRS
        } else {
            &[
                16, 17, 18, 19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
                15,
            ]
        };
        let mut chosen = None;
        for &r in candidate_regs {
            let list = &fp_reg_assigned_slots[r as usize];
            let conflict = !list.is_empty()
                && list
                    .iter()
                    .any(|&other| spans_interfere(&slot_spans[si], &slot_spans[other]));
            if !conflict {
                chosen = Some(r);
                break;
            }
        }
        if let Some(r) = chosen {
            slot_fp_reg[si] = Some(r);
            fp_reg_assigned_slots[r as usize].push(si);
            if (8..=15).contains(&r) {
                used_callee_fp_mask |= 1u32 << r;
            }
        }
    }

    // 2b. Loop-Invariant Constant Hoisting (LICM): hoist hot multi-instruction 64-bit constants
    //     (and non-imm12 constants) used anywhere inside loops — whether defined inside or outside!
    let mut const_reg: BTreeMap<u64, u32> = BTreeMap::new();
    let free_const_pool: Vec<u32> = if is_leaf {
        CALLER_SAVED_GPRS
            .iter()
            .copied()
            .chain(std::iter::once(17u32))
            .chain(CALLEE_SAVED_GPRS.iter().copied())
            .filter(|&r| reg_assigned_slots[r as usize].is_empty())
            .collect()
    } else {
        CALLEE_SAVED_GPRS
            .iter()
            .copied()
            .filter(|&r| reg_assigned_slots[r as usize].is_empty())
            .collect()
    };
    if !free_const_pool.is_empty() {
        let mut const_weights: BTreeMap<u64, u64> = BTreeMap::new();
        for (bi, blk) in f.blocks.iter().enumerate() {
            if loop_depth[bi] == 0 {
                continue;
            }
            let w = 10u64.saturating_pow(loop_depth[bi].min(4));
            let mut record_use = |c: u64, foldable_imm12: bool, foldable_bitmask: bool| {
                if foldable_imm12 && c < 4096 {
                    return;
                }
                if foldable_bitmask && low_bitmask_width(c).is_some() {
                    return;
                }
                let n_insts = arm64_const_inst_count(c);
                if n_insts > 1 {
                    // Strongly prioritize multi-instruction 64-bit constants (movz + movk...)
                    *const_weights.entry(c).or_insert(0) +=
                        w.saturating_mul((n_insts as u64) * 16);
                } else if c >= 4096 {
                    *const_weights.entry(c).or_insert(0) += w;
                }
            };
            for inst in &blk.insts {
                match inst {
                    SsaInst::BinOp { op, lhs, rhs, .. } => {
                        if let Some(lc) = val_const[lhs.0 as usize] {
                            let f12 = matches!(op, SsaBinOp::Add);
                            let fbm = matches!(op, SsaBinOp::BitAnd);
                            record_use(lc, f12, fbm);
                        }
                        if let Some(rc) = val_const[rhs.0 as usize] {
                            if !(matches!(op, SsaBinOp::Shl | SsaBinOp::Shr) && rc < 64) {
                                let f12 = matches!(
                                    op,
                                    SsaBinOp::Add
                                        | SsaBinOp::Sub
                                        | SsaBinOp::Eq
                                        | SsaBinOp::Ne
                                        | SsaBinOp::Lt
                                        | SsaBinOp::Le
                                        | SsaBinOp::Gt
                                        | SsaBinOp::Ge
                                );
                                let fbm = matches!(op, SsaBinOp::BitAnd);
                                record_use(rc, f12, fbm);
                            }
                        }
                    }
                    SsaInst::ConstI64 { .. } => {}
                    other => {
                        for u in other.uses() {
                            if let Some(c) = val_const[u.0 as usize] {
                                record_use(c, false, false);
                            }
                        }
                    }
                }
            }
            for u in blk.term.uses() {
                if let Some(c) = val_const[u.0 as usize] {
                    record_use(c, false, false);
                }
            }
        }
        let mut hot_consts: Vec<(u64, u64)> = const_weights.into_iter().collect();
        hot_consts.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for ((cval, _), r) in hot_consts.into_iter().zip(free_const_pool.into_iter()) {
            const_reg.insert(cval, r);
            if r >= 19 {
                used_callee_mask |= 1u32 << r;
            }
        }
    }
    let used_callee_saved: Vec<u32> = CALLEE_SAVED_GPRS
        .iter()
        .copied()
        .filter(|&r| (used_callee_mask & (1u32 << r)) != 0)
        .collect();
    let mut used_callee_saved_fp: Vec<u32> = CALLEE_SAVED_FPRS
        .iter()
        .copied()
        .filter(|&r| (used_callee_fp_mask & (1u32 << r)) != 0)
        .collect();

    // 3. Per-block intra-block register allocation & fusion planning (flat O(1) Vecs!).
    let mut val_home: Vec<ValHome> = vec![ValHome::Imm(0); n_vals];
    let mut fused_branch_cmp: Vec<Option<(SsaBinOp, ValId, ValId)>> = vec![None; n_blocks];
    let mut fused_branch_fcmp: Vec<Option<(SsaFCmpOp, SsaTy, ValId, ValId)>> = vec![None; n_blocks];
    let mut fused_branch_tbz: Vec<Option<(ValId, u32, bool)>> = vec![None; n_blocks]; // (val, bit, branch_if_zero)
    let mut fused_ror: BTreeMap<(usize, usize), (ValId, u32)> = BTreeMap::new();
    let mut fused_madd: BTreeMap<(usize, usize), (ValId, ValId, ValId)> = BTreeMap::new();
    let mut fused_add_lsl: BTreeMap<(usize, usize), (ValId, ValId, u32)> = BTreeMap::new();
    let mut fused_sub_lsl: BTreeMap<(usize, usize), (ValId, ValId, u32)> = BTreeMap::new();
    let mut fused_select_cmp: BTreeMap<(usize, usize), (SsaBinOp, ValId, ValId)> = BTreeMap::new();
    let mut needs_stack_val: Vec<bool> = vec![false; n_vals];
    let mut any_stack_val = false;
    let total_fn_insts: usize = f.blocks.iter().map(|b| b.insts.len()).sum();

    // 3a. Non-direct entry parameter stack homes (direct & dead entry params were resolved in Step 2).
    if f.c_abi.is_some() {
        for &(pv, _) in &f.blocks[0].params {
            needs_stack_val[pv.0 as usize] = true;
            any_stack_val = true;
        }
    } else if !f.blocks.is_empty() {
        for &(pv, _) in &f.blocks[0].params {
            let vi = pv.0 as usize;
            if !direct_param_vals[vi] && val_uses[vi] > skipped_val_uses[vi] {
                needs_stack_val[vi] = true;
                any_stack_val = true;
            }
        }
    }

    let mut shift_defs: Vec<(u32, usize, SsaBinOp, ValId, u64)> =
        vec![(u32::MAX, 0, SsaBinOp::Add, ValId(0), 0); n_vals];
    let mut mul_defs: Vec<(u32, usize, ValId, ValId)> =
        vec![(u32::MAX, 0, ValId(0), ValId(0)); n_vals];
    let mut bitand_bit_defs: Vec<(u32, usize, ValId, u32)> =
        vec![(u32::MAX, 0, ValId(0), 0); n_vals];
    let mut active_temps: Vec<(u32, usize)> = Vec::with_capacity(8);
    let mut active_fp_temps: Vec<(u32, usize)> = Vec::with_capacity(8);

    for (bi, blk) in f.blocks.iter().enumerate() {
        let bi32 = bi as u32;

        // Detect 64-bit rotate fusion, MADD fusion `(a * b) + c`, single-bit BitAnd for TBZ/TBNZ, and Select+Cmp fusion!
        for (ii, inst) in blk.insts.iter().enumerate() {
            match inst {
                SsaInst::BinOp { dst, op, lhs, rhs } => {
                    if matches!(op, SsaBinOp::Shl | SsaBinOp::Shr)
                        && !cross_block[dst.0 as usize]
                        && val_uses[dst.0 as usize] == 1
                    {
                        if let Some(k) = val_const[rhs.0 as usize] {
                            if k > 0 && k < 64 {
                                shift_defs[dst.0 as usize] = (bi32, ii, *op, *lhs, k);
                            }
                        }
                    } else if *op == SsaBinOp::Mul
                        && !cross_block[dst.0 as usize]
                        && val_uses[dst.0 as usize] == 1
                    {
                        mul_defs[dst.0 as usize] = (bi32, ii, *lhs, *rhs);
                    } else if *op == SsaBinOp::BitAnd
                        && !cross_block[dst.0 as usize]
                        && val_uses[dst.0 as usize] == 1
                    {
                        if let Some(m) = val_const[rhs.0 as usize] {
                            if m.is_power_of_two() {
                                bitand_bit_defs[dst.0 as usize] =
                                    (bi32, ii, *lhs, m.trailing_zeros());
                            }
                        } else if let Some(m) = val_const[lhs.0 as usize] {
                            if m.is_power_of_two() {
                                bitand_bit_defs[dst.0 as usize] =
                                    (bi32, ii, *rhs, m.trailing_zeros());
                            }
                        }
                    } else if *op == SsaBinOp::Add {
                        let m_lhs = mul_defs[lhs.0 as usize];
                        let m_rhs = mul_defs[rhs.0 as usize];
                        if m_lhs.0 == bi32 && val_const[rhs.0 as usize].is_none() {
                            let (_, mi, a_v, b_v) = m_lhs;
                            let no_call = !blk_calls[bi].iter().any(|&ci| mi < ci && ci < ii);
                            if no_call {
                                skip_inst[bi][mi] = true;
                                fused_madd.insert((bi, ii), (a_v, b_v, *rhs));
                                for &ov in &[a_v, b_v] {
                                    if val_def_bb[ov.0 as usize] == bi32 {
                                        let cur = val_last_use[ov.0 as usize];
                                        val_last_use[ov.0 as usize] =
                                            (if cur == u32::MAX { 0 } else { cur }).max(ii as u32);
                                    }
                                }
                            }
                        } else if m_rhs.0 == bi32 && val_const[lhs.0 as usize].is_none() {
                            let (_, mi, a_v, b_v) = m_rhs;
                            let no_call = !blk_calls[bi].iter().any(|&ci| mi < ci && ci < ii);
                            if no_call {
                                skip_inst[bi][mi] = true;
                                fused_madd.insert((bi, ii), (a_v, b_v, *lhs));
                                for &ov in &[a_v, b_v] {
                                    if val_def_bb[ov.0 as usize] == bi32 {
                                        let cur = val_last_use[ov.0 as usize];
                                        val_last_use[ov.0 as usize] =
                                            (if cur == u32::MAX { 0 } else { cur }).max(ii as u32);
                                    }
                                }
                            }
                        } else {
                            // Shifted-register ADD fusion: `(x << k) + y` or `y + (x << k)` -> `add rd, y, x, lsl #k`
                            let s_lhs = shift_defs[lhs.0 as usize];
                            let s_rhs = shift_defs[rhs.0 as usize];
                            if s_lhs.0 == bi32 && s_lhs.2 == SsaBinOp::Shl && val_const[rhs.0 as usize].is_none() {
                                let (_, si, _, xv, k) = s_lhs;
                                let no_call = !blk_calls[bi].iter().any(|&ci| si < ci && ci < ii);
                                if no_call {
                                    skip_inst[bi][si] = true;
                                    fused_add_lsl.insert((bi, ii), (*rhs, xv, k as u32));
                                    if val_def_bb[xv.0 as usize] == bi32 {
                                        let cur = val_last_use[xv.0 as usize];
                                        val_last_use[xv.0 as usize] =
                                            (if cur == u32::MAX { 0 } else { cur }).max(ii as u32);
                                    }
                                }
                            } else if s_rhs.0 == bi32 && s_rhs.2 == SsaBinOp::Shl && val_const[lhs.0 as usize].is_none() {
                                let (_, si, _, xv, k) = s_rhs;
                                let no_call = !blk_calls[bi].iter().any(|&ci| si < ci && ci < ii);
                                if no_call {
                                    skip_inst[bi][si] = true;
                                    fused_add_lsl.insert((bi, ii), (*lhs, xv, k as u32));
                                    if val_def_bb[xv.0 as usize] == bi32 {
                                        let cur = val_last_use[xv.0 as usize];
                                        val_last_use[xv.0 as usize] =
                                            (if cur == u32::MAX { 0 } else { cur }).max(ii as u32);
                                    }
                                }
                            }
                        }
                    } else if *op == SsaBinOp::Sub {
                        let s_rhs = shift_defs[rhs.0 as usize];
                        if s_rhs.0 == bi32 && s_rhs.2 == SsaBinOp::Shl && val_const[lhs.0 as usize].is_none() {
                            let (_, si, _, xv, k) = s_rhs;
                            let no_call = !blk_calls[bi].iter().any(|&ci| si < ci && ci < ii);
                            if no_call {
                                skip_inst[bi][si] = true;
                                fused_sub_lsl.insert((bi, ii), (*lhs, xv, k as u32));
                                if val_def_bb[xv.0 as usize] == bi32 {
                                    let cur = val_last_use[xv.0 as usize];
                                    val_last_use[xv.0 as usize] =
                                        (if cur == u32::MAX { 0 } else { cur }).max(ii as u32);
                                }
                            }
                        }
                    } else if *op == SsaBinOp::BitOr {
                        let s1 = shift_defs[lhs.0 as usize];
                        let s2 = shift_defs[rhs.0 as usize];
                        if s1.0 == bi32 && s2.0 == bi32 {
                            let (_, i1, op1, x1, k1) = s1;
                            let (_, i2, op2, x2, k2) = s2;
                            if x1 == x2 && op1 != op2 && k1 + k2 == 64 {
                                let ror_amt = if op1 == SsaBinOp::Shr { k1 } else { k2 };
                                skip_inst[bi][i1] = true;
                                skip_inst[bi][i2] = true;
                                fused_ror.insert((bi, ii), (x1, ror_amt as u32));
                                if val_def_bb[x1.0 as usize] == bi32 {
                                    let cur = val_last_use[x1.0 as usize];
                                    let cur_v = if cur == u32::MAX { 0 } else { cur };
                                    val_last_use[x1.0 as usize] = cur_v.max(ii as u32);
                                }
                            }
                        }
                    }
                }
                SsaInst::Select { cond, .. } if ii > 0 => {
                    if let SsaInst::BinOp { dst: cdst, op, lhs, rhs } = &blk.insts[ii - 1] {
                        if cdst == cond
                            && cmp_op_to_cond(*op).is_some()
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
                _ => {}
            }
        }

        // Check if last instruction is a comparison feeding directly into `Terminator::Branch`.
        if let Terminator::Branch { cond, .. } = &blk.term {
            if let Some(last_i) = blk.insts.len().checked_sub(1) {
                match &blk.insts[last_i] {
                    SsaInst::BinOp { dst, op, lhs, rhs } => {
                        if dst == cond
                            && cmp_op_to_cond(*op).is_some()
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
                            // Check `(x & (1 << k)) == 0 / != 0` -> single `tbz` / `tbnz`!
                            // Guarded by `total_fn_insts < 3000` so 14-bit signed offset (+/-32 KiB) always fits.
                            if total_fn_insts < 3000
                                && matches!(op, SsaBinOp::Eq | SsaBinOp::Ne)
                                && val_const[rhs.0 as usize] == Some(0)
                            {
                                let bd = bitand_bit_defs[lhs.0 as usize];
                                if bd.0 == bi32 {
                                    let (_, and_ii, x_v, bit) = bd;
                                    let no_call =
                                        !blk_calls[bi].iter().any(|&ci| and_ii < ci && ci < last_i);
                                    if no_call {
                                        skip_inst[bi][and_ii] = true;
                                        fused_branch_tbz[bi] =
                                            Some((x_v, bit, *op == SsaBinOp::Eq));
                                        if val_def_bb[x_v.0 as usize] == bi32 {
                                            val_last_use[x_v.0 as usize] = end_i;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    SsaInst::FCmp { dst, op, ty, lhs, rhs } => {
                        if dst == cond
                            && !cross_block[dst.0 as usize]
                            && val_uses[dst.0 as usize] == 1
                        {
                            fused_branch_fcmp[bi] = Some((*op, *ty, *lhs, *rhs));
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
                    _ => {}
                }
            }
        }

        let call_indices = &blk_calls[bi];
        active_temps.clear();
        active_fp_temps.clear();

        for (ii, inst) in blk.insts.iter().enumerate() {
            active_temps.retain(|&(_, lu)| lu >= ii);
            active_fp_temps.retain(|&(_, lu)| lu >= ii);

            if skip_inst[bi][ii] {
                continue;
            }

            let Some((dst, ty)) = inst.dst() else {
                continue;
            };
            let di = dst.0 as usize;

            if is_unsupported_wide_vec(ty) {
                return Err(format!(
                    "function `{}` uses V256/V512 SIMD types which require x86-64 AVX2/AVX-512 target",
                    f.name
                ));
            }

            if let SsaInst::ConstI64 { val, .. } = inst {
                val_home[di] = ValHome::Imm(*val);
                skip_inst[bi][ii] = true;
                continue;
            }

            if !cross_block[di] && val_uses[di] == 1 && ii + 1 < blk.insts.len() {
                if let SsaInst::SlotStore { slot, val } = &blk.insts[ii + 1] {
                    if *val == dst {
                        if is_fp_or_v128(ty) {
                            if let Some(r) = slot_fp_reg[slot.0 as usize] {
                                val_home[di] = ValHome::FpReg(r);
                                skip_inst[bi][ii + 1] = true;
                                continue;
                            }
                        } else if let Some(r) = slot_reg[slot.0 as usize] {
                            val_home[di] = ValHome::Reg(r);
                            skip_inst[bi][ii + 1] = true;
                            continue;
                        }
                    }
                }
            }

            if let SsaInst::ConstF32 { bits, .. } = inst {
                if val_uses[di] <= 1 {
                    val_home[di] = ValHome::ImmF32(*bits);
                    skip_inst[bi][ii] = true;
                    continue;
                }
            }
            if let SsaInst::ConstF64 { bits, .. } = inst {
                if val_uses[di] <= 1 {
                    val_home[di] = ValHome::ImmF64(*bits);
                    skip_inst[bi][ii] = true;
                    continue;
                }
            }

            if let SsaInst::SlotLoad { slot, .. } = inst {
                if !cross_block[di] {
                    let lu_raw = val_last_use[di];
                    let lu = if lu_raw == u32::MAX { ii } else { lu_raw as usize };
                    let end_lu = lu.min(blk.insts.len());
                    if is_fp_or_v128(ty) {
                        if let Some(r) = slot_fp_reg[slot.0 as usize] {
                            let is_callee_saved_fp = ty != SsaTy::V128 && (8..=15).contains(&r);
                            let clobbered = end_lu > ii + 1
                                && blk.insts[ii + 1..end_lu].iter().any(|ni| {
                                    (!is_callee_saved_fp && is_call_like(ni))
                                        || matches!(ni, SsaInst::SlotStore { slot: s2, .. } if slot_fp_reg[s2.0 as usize] == Some(r))
                                });
                            if !clobbered {
                                val_home[di] = ValHome::FpReg(r);
                                skip_inst[bi][ii] = true;
                                continue;
                            }
                        }
                    } else if let Some(r) = slot_reg[slot.0 as usize] {
                        let clobbered = end_lu > ii + 1
                            && blk.insts[ii + 1..end_lu].iter().any(|ni| {
                                (r < 19 && is_call_like(ni))
                                    || matches!(ni, SsaInst::SlotStore { slot: s2, .. } if slot_reg[s2.0 as usize] == Some(r))
                            });
                        if !clobbered {
                            val_home[di] = ValHome::Reg(r);
                            skip_inst[bi][ii] = true;
                            continue;
                        }
                    }
                }
            }

            let lu_raw = val_last_use[di];
            let lu = if lu_raw == u32::MAX { ii } else { lu_raw as usize };
            let crosses_call = call_indices.iter().any(|&ci| ii < ci && ci < lu);

            if cross_block[di] || crosses_call {
                needs_stack_val[di] = true;
                any_stack_val = true;
                continue;
            }

            if is_fp_or_v128(ty) {
                let mut used_mask: u32 = 0;
                for &(r, _) in &active_fp_temps {
                    used_mask |= 1u32 << r;
                }
                if let Some(&free_r) = TEMP_FPRS.iter().find(|&&r| {
                    fp_reg_assigned_slots[r as usize].is_empty() && (used_mask & (1u32 << r)) == 0
                }) {
                    val_home[di] = ValHome::FpReg(free_r);
                    active_fp_temps.push((free_r, lu));
                } else {
                    needs_stack_val[di] = true;
                    any_stack_val = true;
                }
            } else {
                let mut used_mask: u32 = 0;
                for &(r, _) in &active_temps {
                    used_mask |= 1u32 << r;
                }
                if let Some(&free_r) = TEMP_GPRS
                    .iter()
                    .find(|&&r| reg_assigned_slots[r as usize].is_empty() && (used_mask & (1u32 << r)) == 0)
                {
                    val_home[di] = ValHome::Reg(free_r);
                    active_temps.push((free_r, lu));
                } else {
                    needs_stack_val[di] = true;
                    any_stack_val = true;
                }
            }
        }
    }

    // 4b. Allocate remaining unused callee-saved GPRs to the hottest cross-block / call-crossing scalar ValIds!
    //     (Excludes entry params and FP/V128 values; uses only GPRs completely unused by any slot or hoisted const.)
    let mut free_val_gprs: Vec<u32> = CALLEE_SAVED_GPRS
        .iter()
        .copied()
        .filter(|&r| reg_assigned_slots[r as usize].is_empty() && !const_reg.values().any(|&cr| cr == r))
        .collect();
    if is_leaf {
        for &r in &CALLER_SAVED_GPRS {
            if reg_assigned_slots[r as usize].is_empty() && !const_reg.values().any(|&cr| cr == r) {
                free_val_gprs.push(r);
            }
        }
    }
    let mut used_callee_saved = used_callee_saved;
    let mut is_entry_param = vec![false; n_vals];
    for &(pv, _) in &f.blocks[0].params {
        is_entry_param[pv.0 as usize] = true;
    }
    if !free_val_gprs.is_empty() && any_stack_val {
        let mut cands: Vec<(usize, u64)> = Vec::new();
        for vi in 0..n_vals {
            if needs_stack_val[vi] && !is_fp_or_v128(val_ty[vi]) && !is_entry_param[vi] {
                let dbb = val_def_bb[vi] as usize;
                let ld = if dbb < loop_depth.len() { loop_depth[dbb] } else { 0 };
                let score = (val_uses[vi] as u64).saturating_mul(10u64.saturating_pow(ld.min(3)));
                if score > 0 {
                    cands.push((vi, score));
                }
            }
        }
        cands.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for ((vi, _), r) in cands.into_iter().zip(free_val_gprs.into_iter()) {
            needs_stack_val[vi] = false;
            val_home[vi] = ValHome::Reg(r);
            if r >= 19 && !used_callee_saved.contains(&r) {
                used_callee_saved.push(r);
            }
        }
        used_callee_saved.sort_unstable();
        any_stack_val = needs_stack_val.iter().any(|&b| b);
    }

    // 4c. Allocate remaining unused FPRs to the hottest cross-block / call-crossing FP/V128 ValIds!
    //     In leaf functions, prefer caller-saved FPRs first so leaf functions remain frameless.
    let mut free_val_fprs_caller: Vec<u32> = if is_leaf {
        CALLER_SAVED_FPRS
            .iter()
            .copied()
            .filter(|&r| fp_reg_assigned_slots[r as usize].is_empty())
            .collect()
    } else {
        Vec::new()
    };
    let mut free_val_fprs_callee: Vec<u32> = CALLEE_SAVED_FPRS
        .iter()
        .copied()
        .filter(|&r| fp_reg_assigned_slots[r as usize].is_empty())
        .collect();
    if any_stack_val && (!free_val_fprs_caller.is_empty() || !free_val_fprs_callee.is_empty()) {
        let mut fp_cands: Vec<(usize, u64)> = Vec::new();
        for vi in 0..n_vals {
            let ty = val_ty[vi];
            if needs_stack_val[vi] && is_fp_or_v128(ty) && !is_entry_param[vi] {
                if ty == SsaTy::V128 && !is_leaf {
                    continue;
                }
                let dbb = val_def_bb[vi] as usize;
                let ld = if dbb < loop_depth.len() { loop_depth[dbb] } else { 0 };
                let score = (val_uses[vi] as u64).saturating_mul(10u64.saturating_pow(ld.min(3)));
                if score > 0 {
                    fp_cands.push((vi, score));
                }
            }
        }
        fp_cands.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for (vi, _) in fp_cands {
            let ty = val_ty[vi];
            let chosen = if !free_val_fprs_caller.is_empty() {
                Some(free_val_fprs_caller.remove(0))
            } else if is_fp_scalar(ty) && !free_val_fprs_callee.is_empty() {
                Some(free_val_fprs_callee.remove(0))
            } else {
                None
            };
            if let Some(r) = chosen {
                needs_stack_val[vi] = false;
                val_home[vi] = ValHome::FpReg(r);
                if (8..=15).contains(&r) && !used_callee_saved_fp.contains(&r) {
                    used_callee_saved_fp.push(r);
                }
            }
        }
        used_callee_saved_fp.sort_unstable();
        any_stack_val = needs_stack_val.iter().any(|&b| b);
    }

    // 5. Assign stack frame layout:
    //    [sp + 0 .. 16): x29, x30
    //    [sp + 16 .. ): saved callee-saved GPR pairs (<= 80 bytes) + callee-saved FPR pairs (<= 64 bytes)
    //    then argv_off (if main uses ArgvPath), spilled slots, spilled ValIds, and static Allocas.
    let mut offset: u32 = 16;
    let mut callee_pairs: Vec<(u32, u32, u32)> = Vec::new();
    let mut ci = 0;
    while ci < used_callee_saved.len() {
        let r1 = used_callee_saved[ci];
        let r2 = if ci + 1 < used_callee_saved.len() { used_callee_saved[ci + 1] } else { 31 };
        callee_pairs.push((r1, r2, offset));
        offset += 16;
        ci += 2;
    }

    let mut callee_fp_pairs: Vec<(u32, u32, u32)> = Vec::new();
    let mut fci = 0;
    while fci < used_callee_saved_fp.len() {
        let r1 = used_callee_saved_fp[fci];
        let r2 = if fci + 1 < used_callee_saved_fp.len() {
            used_callee_saved_fp[fci + 1]
        } else {
            31
        };
        callee_fp_pairs.push((r1, r2, offset));
        offset += 16;
        fci += 2;
    }

    let argv_off = if has_argv {
        let o = offset;
        offset += 16; // [o]: argv, [o+8]: argc
        Some(o)
    } else {
        None
    };

    let mut slot_stack_off: Vec<Option<u32>> = vec![None; f.slots.len()];
    for (si, &ty) in f.slots.iter().enumerate() {
        let has_reg = if is_fp_or_v128(ty) {
            slot_fp_reg[si].is_some()
        } else {
            slot_reg[si].is_some()
        };
        if !has_reg && slot_weights[si] > 0 {
            if ty == SsaTy::V128 {
                offset = (offset + 15) & !15;
                slot_stack_off[si] = Some(offset);
                offset += 16;
            } else {
                slot_stack_off[si] = Some(offset);
                offset += 8;
            }
        }
    }

    for vi in 0..n_vals {
        if !needs_stack_val[vi] {
            continue;
        }
        let ty = val_ty[vi];
        if ty == SsaTy::V128 {
            offset = (offset + 15) & !15;
            val_home[vi] = ValHome::Stack(offset);
            offset += 16;
        } else {
            val_home[vi] = ValHome::Stack(offset);
            offset += 8;
        }
    }

    let mut alloca_off: Vec<u32> = vec![0; n_vals];
    let mut any_alloca = false;
    for blk in &f.blocks {
        for inst in &blk.insts {
            if let SsaInst::Alloca { dst, bytes } = inst {
                offset = (offset + 15) & !15;
                alloca_off[dst.0 as usize] = offset;
                offset += (*bytes).max(16);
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
    let c_ret_ptr_off: Option<u32> = if has_c_ret_ptr {
        offset = (offset + 7) & !7;
        let o = offset;
        offset += 8;
        any_alloca = true;
        Some(o)
    } else {
        None
    };
    // Stack buffers for C-ABI struct callback parameters & return value when `f.c_abi.is_some()`
    let mut c_abi_ret_buf_off: Option<u32> = None;
    let mut c_abi_param_buf_offs: Vec<Option<u32>> = Vec::new();
    if let Some(cabi) = &f.c_abi {
        any_alloca = true;
        if let CAbiArg::Struct(st) = &cabi.ret {
            if st.hfa.is_some() || st.c_size <= 16 {
                offset = (offset + 15) & !15;
                c_abi_ret_buf_off = Some(offset);
                offset += ((st.c_size + 15) & !15).max(16);
            }
        }
        for p in &cabi.params {
            if let CAbiArg::Struct(st) = p {
                if st.hfa.is_some() || st.c_size <= 16 {
                    offset = (offset + 15) & !15;
                    c_abi_param_buf_offs.push(Some(offset));
                    offset += ((st.c_size + 15) & !15).max(16);
                } else {
                    c_abi_param_buf_offs.push(None);
                }
            } else {
                c_abi_param_buf_offs.push(None);
            }
        }
    }
    let frameless = is_leaf
        && f.c_abi.is_none()
        && callee_pairs.is_empty()
        && callee_fp_pairs.is_empty()
        && argv_off.is_none()
        && slot_stack_off.iter().all(Option::is_none)
        && !any_stack_val
        && !any_alloca;
    let frame_size = if frameless { 0 } else { (offset + 15) & !15 };

    let spilled_slots = slot_stack_off.iter().filter(|o| o.is_some()).count();
    let spilled_vals = needs_stack_val.iter().filter(|&&b| b).count();
    let mut spilled_details: Vec<(String, u32, usize)> = Vec::new();
    for vi in 0..n_vals {
        if needs_stack_val[vi] {
            let hint = opt_rep
                .and_then(|r| r.val_hints.get(&(vi as u32)).cloned())
                .unwrap_or_else(|| format!("v{vi}"));
            let span_start = opt_rep
                .and_then(|r| r.val_spans.get(&(vi as u32)).copied())
                .unwrap_or(0);
            spilled_details.push((hint, span_start, val_uses[vi] as usize));
        }
    }
    spilled_details.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.1.cmp(&b.1)));
    let mut pc_span_map: Vec<(u32, u32)> = Vec::new();

    // 6. Emit Prologue
    if !frameless {
        sub_sp_large(a, frame_size);
        a.stp_off(29, 30, 31, 0);
        a.mov_sp(29, 31);
        for &(r1, r2, off) in &callee_pairs {
            if r2 != 31 {
                a.stp_off(r1, r2, 31, off as i32);
            } else {
                a.str_u64(r1, 31, off);
            }
        }
        for &(r1, r2, off) in &callee_fp_pairs {
            if r2 != 31 {
                a.stp_d_off(r1, r2, 31, off as i32);
            } else {
                a.str_d_imm(r1, 31, off);
            }
        }
        if let Some(aoff) = argv_off {
            a.str_u64(0, 31, aoff);
            a.str_u64(1, 31, aoff + 8);
        }
    }

    // Save non-direct incoming AAPCS64 parameters into stack homes first
    // Flint's ARM64 backend targets Apple Darwin Mach-O (`is_darwin = true`), where C-ABI
    // sub-8-byte scalars and f32 HFAs pack at their natural size/alignment on the stack.
    let is_darwin_arm64 = !a.linux;
    if let Some(cabi) = &f.c_abi {
        let mut p_idx = 0usize;
        // Hidden `__sret` (param 0) when returning a C-ABI struct
        if let CAbiArg::Struct(st) = &cabi.ret {
            let (sret_v, _) = f.blocks[0].params[p_idx];
            let ValHome::Stack(sret_home_off) = val_home[sret_v.0 as usize] else {
                unreachable!();
            };
            if let Some(buf_off) = c_abi_ret_buf_off {
                // HFA or <=16B struct: point `__sret` to local stack buffer `sp + buf_off`
                a.mov_sp(SCRATCH_A, 31);
                if buf_off < 4096 {
                    a.add_imm(SCRATCH_A, SCRATCH_A, buf_off);
                } else {
                    a.mov_imm64(SCRATCH_B, buf_off as u64);
                    a.add_reg(SCRATCH_A, SCRATCH_A, SCRATCH_B);
                }
                a.str_u64(SCRATCH_A, 31, sret_home_off);
            } else {
                // >16B non-HFA struct: AAPCS64 passes indirect result buffer address in `x8`!
                let _ = st;
                a.str_u64(8, 31, sret_home_off);
            }
            p_idx += 1;
        }
        let mut gpr_i = 0u32;
        let mut fpr_i = 0u32;
        let mut caller_arg_off = 0u32;
        for (ci, cabi_p) in cabi.params.iter().enumerate() {
            let (pv, _) = f.blocks[0].params[p_idx];
            let ValHome::Stack(home_off) = val_home[pv.0 as usize] else {
                unreachable!();
            };
            p_idx += 1;
            match cabi_p {
                CAbiArg::Scalar(ty, _) if is_fp_or_v128(*ty) => {
                    if fpr_i < 8 {
                        emit_store_sp_fp(a, fpr_i, home_off, *ty);
                        fpr_i += 1;
                    } else {
                        let (al, sz_bytes) = arm64_c_abi_stack_slot(cabi_p, is_darwin_arm64);
                        caller_arg_off = align_up_u32(caller_arg_off, al);
                        emit_load_sp_fp(a, FP_SCRATCH_A, frame_size + caller_arg_off, *ty);
                        emit_store_sp_fp(a, FP_SCRATCH_A, home_off, *ty);
                        caller_arg_off += sz_bytes;
                    }
                }
                CAbiArg::Scalar(_, sz) => {
                    if gpr_i < 8 {
                        emit_store_sp_int(a, gpr_i, home_off, 8);
                        gpr_i += 1;
                    } else {
                        let (al, sz_bytes) = arm64_c_abi_stack_slot(cabi_p, is_darwin_arm64);
                        caller_arg_off = align_up_u32(caller_arg_off, al);
                        let load_sz = if is_darwin_arm64 { (*sz).clamp(1, 8) } else { 8 };
                        emit_load_sp_int(a, SCRATCH_A, frame_size + caller_arg_off, load_sz);
                        emit_store_sp_int(a, SCRATCH_A, home_off, 8);
                        caller_arg_off += sz_bytes;
                    }
                }
                CAbiArg::Struct(st) => {
                    if let Some((is_f64, count)) = st.hfa {
                        let buf_off = c_abi_param_buf_offs[ci].unwrap();
                        a.mov_sp(SCRATCH_A, 31);
                        if buf_off < 4096 {
                            a.add_imm(SCRATCH_A, SCRATCH_A, buf_off);
                        } else {
                            a.mov_imm64(SCRATCH_B, buf_off as u64);
                            a.add_reg(SCRATCH_A, SCRATCH_A, SCRATCH_B);
                        }
                        emit_store_sp_int(a, SCRATCH_A, home_off, 8);
                        let cnt = count as u32;
                        if fpr_i + cnt <= 8 {
                            for k in 0..cnt {
                                if is_f64 {
                                    a.str_d_imm(fpr_i + k, SCRATCH_A, k * 8);
                                } else {
                                    a.str_s_imm(fpr_i + k, SCRATCH_A, k * 4);
                                }
                            }
                            fpr_i += cnt;
                        } else {
                            fpr_i = 8;
                            let (al, sz_bytes) = arm64_c_abi_stack_slot(cabi_p, is_darwin_arm64);
                            caller_arg_off = align_up_u32(caller_arg_off, al);
                            if is_darwin_arm64 && !is_f64 {
                                for k in 0..cnt {
                                    emit_load_sp_int(a, SCRATCH_B, frame_size + caller_arg_off + k * 4, 4);
                                    a.str_u32(SCRATCH_B, SCRATCH_A, k * 4);
                                }
                            } else {
                                let nwords = st.c_size.div_ceil(8).max(1);
                                for k in 0..nwords {
                                    emit_load_sp_int(a, SCRATCH_B, frame_size + caller_arg_off + k * 8, 8);
                                    a.str_u64(SCRATCH_B, SCRATCH_A, k * 8);
                                }
                            }
                            caller_arg_off += sz_bytes;
                        }
                    } else if st.c_size <= 16 {
                        let buf_off = c_abi_param_buf_offs[ci].unwrap();
                        a.mov_sp(SCRATCH_A, 31);
                        if buf_off < 4096 {
                            a.add_imm(SCRATCH_A, SCRATCH_A, buf_off);
                        } else {
                            a.mov_imm64(SCRATCH_B, buf_off as u64);
                            a.add_reg(SCRATCH_A, SCRATCH_A, SCRATCH_B);
                        }
                        emit_store_sp_int(a, SCRATCH_A, home_off, 8);
                        let nwords = st.c_size.div_ceil(8).max(1);
                        if gpr_i + nwords <= 8 {
                            for k in 0..nwords {
                                a.str_u64(gpr_i + k, SCRATCH_A, k * 8);
                            }
                            gpr_i += nwords;
                        } else {
                            gpr_i = 8;
                            let (al, sz_bytes) = arm64_c_abi_stack_slot(cabi_p, is_darwin_arm64);
                            caller_arg_off = align_up_u32(caller_arg_off, al);
                            for k in 0..nwords {
                                emit_load_sp_int(a, SCRATCH_B, frame_size + caller_arg_off + k * 8, 8);
                                a.str_u64(SCRATCH_B, SCRATCH_A, k * 8);
                            }
                            caller_arg_off += sz_bytes;
                        }
                    } else {
                        // >16B non-HFA struct: AAPCS64 passes pointer to caller's copy in next GPR (or stack)
                        if gpr_i < 8 {
                            emit_store_sp_int(a, gpr_i, home_off, 8);
                            gpr_i += 1;
                        } else {
                            caller_arg_off = align_up_u32(caller_arg_off, 8);
                            emit_load_sp_int(a, SCRATCH_A, frame_size + caller_arg_off, 8);
                            emit_store_sp_int(a, SCRATCH_A, home_off, 8);
                            caller_arg_off += 8;
                        }
                    }
                }
            }
        }
    } else {
        let mut gpr_i = 0u32;
        let mut fpr_i = 0u32;
        let mut caller_stack_off = frame_size;
        for &(v, ty) in &f.blocks[0].params {
            let vi = v.0 as usize;
            let live_non_direct = !direct_param_vals[vi] && val_uses[vi] > skipped_val_uses[vi];
            if is_fp_or_v128(ty) {
                if fpr_i < 8 {
                    if live_non_direct {
                        let ValHome::Stack(off) = val_home[vi] else {
                            unreachable!();
                        };
                        match ty {
                            SsaTy::F32 => a.str_s_imm(fpr_i, 31, off),
                            SsaTy::F64 => a.str_d_imm(fpr_i, 31, off),
                            SsaTy::V128 => a.str_q_imm(fpr_i, 31, off),
                            _ => unreachable!(),
                        }
                    }
                } else {
                    if ty == SsaTy::V128 {
                        caller_stack_off = (caller_stack_off + 15) & !15;
                    }
                    if live_non_direct {
                        let ValHome::Stack(off) = val_home[vi] else {
                            unreachable!();
                        };
                        match ty {
                            SsaTy::F32 => {
                                if caller_stack_off < 16384 {
                                    a.ldr_s_imm(FP_SCRATCH_A, 31, caller_stack_off);
                                } else {
                                    a.mov_imm64(SCRATCH_B, caller_stack_off as u64);
                                    a.mov_sp(SCRATCH_A, 31);
                                    a.add_reg(SCRATCH_A, SCRATCH_A, SCRATCH_B);
                                    a.ldr_s_imm(FP_SCRATCH_A, SCRATCH_A, 0);
                                }
                                a.str_s_imm(FP_SCRATCH_A, 31, off);
                            }
                            SsaTy::F64 => {
                                if caller_stack_off < 32768 {
                                    a.ldr_d_imm(FP_SCRATCH_A, 31, caller_stack_off);
                                } else {
                                    a.mov_imm64(SCRATCH_B, caller_stack_off as u64);
                                    a.mov_sp(SCRATCH_A, 31);
                                    a.add_reg(SCRATCH_A, SCRATCH_A, SCRATCH_B);
                                    a.ldr_d_imm(FP_SCRATCH_A, SCRATCH_A, 0);
                                }
                                a.str_d_imm(FP_SCRATCH_A, 31, off);
                            }
                            SsaTy::V128 => {
                                if caller_stack_off < 65536 {
                                    a.ldr_q_imm(FP_SCRATCH_A, 31, caller_stack_off);
                                } else {
                                    a.mov_imm64(SCRATCH_B, caller_stack_off as u64);
                                    a.mov_sp(SCRATCH_A, 31);
                                    a.add_reg(SCRATCH_A, SCRATCH_A, SCRATCH_B);
                                    a.ldr_q_imm(FP_SCRATCH_A, SCRATCH_A, 0);
                                }
                                a.str_q_imm(FP_SCRATCH_A, 31, off);
                            }
                            _ => unreachable!(),
                        }
                    }
                    caller_stack_off += if ty == SsaTy::V128 { 16 } else { 8 };
                }
                fpr_i += 1;
            } else {
                if gpr_i < 14 {
                    if live_non_direct {
                        let ValHome::Stack(off) = val_home[vi] else {
                            unreachable!();
                        };
                        a.str_u64(gpr_i, 31, off);
                    }
                } else {
                    if live_non_direct {
                        let ValHome::Stack(off) = val_home[vi] else {
                            unreachable!();
                        };
                        if caller_stack_off < 32768 {
                            a.ldr_u64(SCRATCH_A, 31, caller_stack_off);
                        } else {
                            a.mov_imm64(SCRATCH_B, caller_stack_off as u64);
                            a.mov_sp(SCRATCH_A, 31);
                            a.add_reg(SCRATCH_A, SCRATCH_A, SCRATCH_B);
                            a.ldr_u64(SCRATCH_A, SCRATCH_A, 0);
                        }
                        a.str_u64(SCRATCH_A, 31, off);
                    }
                    caller_stack_off += 8;
                }
                gpr_i += 1;
            }
        }
    }

    // Direct entry parameter binding: first store any spilled direct params, then parallel-move reg params!
    let mut reg_param_moves: Vec<(u32, u32)> = Vec::new();
    for &(pgpr, slot_idx) in &direct_entry_params {
        if let Some(dst_r) = slot_reg[slot_idx] {
            reg_param_moves.push((dst_r, pgpr));
        } else if let Some(soff) = slot_stack_off[slot_idx] {
            a.str_u64(pgpr, 31, soff);
        }
    }
    emit_parallel_reg_moves(a, &reg_param_moves, faults.naive_parallel_moves)?;

    let mut fp_param_moves: Vec<(u32, u32)> = Vec::new();
    for &(pfpr, slot_idx, pty) in &direct_entry_fp_params {
        if let Some(dst_r) = slot_fp_reg[slot_idx] {
            fp_param_moves.push((dst_r, pfpr));
        } else if let Some(soff) = slot_stack_off[slot_idx] {
            match pty {
                SsaTy::F32 => a.str_s_imm(pfpr, 31, soff),
                SsaTy::F64 => a.str_d_imm(pfpr, 31, soff),
                SsaTy::V128 => a.str_q_imm(pfpr, 31, soff),
                _ => unreachable!(),
            }
        }
    }
    emit_parallel_fp_moves(a, &fp_param_moves, faults.naive_parallel_moves)?;

    // Materialize loop-invariant hoisted constants ONCE in the prologue (after moving incoming params!)
    for (&cval, &reg) in &const_reg {
        a.mov_imm64(reg, cval);
    }

    let bb_labels: Vec<Label> = (0..f.blocks.len())
        .map(|_| a.new_anon_label())
        .collect();

    // Per-instruction diagnostic trackers for loop cost & hazard attribution
    let cur_const_remat = std::cell::Cell::new(0usize);
    let cur_const_vals: std::cell::RefCell<Vec<u64>> = std::cell::RefCell::new(Vec::new());
    let cur_spills = std::cell::Cell::new(0usize);

    // Helpers for reading/writing integer scalar values with zero redundant moves.
    let read_val_reg = |a: &mut Asm, v: ValId, scratch: u32| -> u32 {
        match val_home[v.0 as usize] {
            ValHome::Reg(r) => r,
            ValHome::Imm(c) => {
                if let Some(&hr) = const_reg.get(&c) {
                    hr
                } else {
                    if arm64_const_inst_count(c) > 1 {
                        cur_const_remat.set(cur_const_remat.get() + 1);
                        cur_const_vals.borrow_mut().push(c);
                    }
                    a.mov_imm64(scratch, c);
                    scratch
                }
            }
            ValHome::Stack(off) => {
                cur_spills.set(cur_spills.get() + 1);
                a.ldr_u64(scratch, 31, off);
                scratch
            }
            ValHome::FpReg(_) | ValHome::ImmF32(_) | ValHome::ImmF64(_) => {
                unreachable!("FP ValHome read as GPR for {:?}", v)
            }
        }
    };
    let read_val_into = |a: &mut Asm, v: ValId, dst_reg: u32| {
        match val_home[v.0 as usize] {
            ValHome::Reg(r) => {
                if r != dst_reg {
                    a.mov_reg(dst_reg, r);
                }
            }
            ValHome::Imm(c) => {
                if let Some(&hr) = const_reg.get(&c) {
                    if hr != dst_reg {
                        a.mov_reg(dst_reg, hr);
                    }
                } else {
                    if arm64_const_inst_count(c) > 1 {
                        cur_const_remat.set(cur_const_remat.get() + 1);
                        cur_const_vals.borrow_mut().push(c);
                    }
                    a.mov_imm64(dst_reg, c);
                }
            }
            ValHome::Stack(off) => {
                cur_spills.set(cur_spills.get() + 1);
                a.ldr_u64(dst_reg, 31, off);
            }
            ValHome::FpReg(_) | ValHome::ImmF32(_) | ValHome::ImmF64(_) => {
                unreachable!("FP ValHome read into GPR for {:?}", v)
            }
        }
    };
    let dst_reg_for = |v: ValId, fallback: u32| -> u32 {
        match val_home[v.0 as usize] {
            ValHome::Reg(r) => r,
            _ => fallback,
        }
    };
    let commit_dst = |a: &mut Asm, v: ValId, reg: u32| {
        match val_home[v.0 as usize] {
            ValHome::Reg(r) => {
                if r != reg {
                    a.mov_reg(r, reg);
                }
            }
            ValHome::Stack(off) => {
                cur_spills.set(cur_spills.get() + 1);
                a.str_u64(reg, 31, off);
            }
            ValHome::Imm(_) | ValHome::FpReg(_) | ValHome::ImmF32(_) | ValHome::ImmF64(_) => {}
        }
    };

    // Helpers for reading/writing FP (`F32`/`F64`) and `V128` values.
    // Note: materializing `ImmF32`/`ImmF64` uses `SCRATCH_A` (GPR x14).
    let load_fp_stack = |a: &mut Asm, rd: u32, off: u32, ty: SsaTy| match ty {
        SsaTy::F32 => a.ldr_s_imm(rd, 31, off),
        SsaTy::F64 => a.ldr_d_imm(rd, 31, off),
        SsaTy::V128 => a.ldr_q_imm(rd, 31, off),
        _ => unreachable!("non-FP type in load_fp_stack: {:?}", ty),
    };
    let store_fp_stack = |a: &mut Asm, rs: u32, off: u32, ty: SsaTy| match ty {
        SsaTy::F32 => a.str_s_imm(rs, 31, off),
        SsaTy::F64 => a.str_d_imm(rs, 31, off),
        SsaTy::V128 => a.str_q_imm(rs, 31, off),
        _ => unreachable!("non-FP type in store_fp_stack: {:?}", ty),
    };
    let read_fp_reg = |a: &mut Asm, v: ValId, scratch: u32| -> u32 {
        let ty = val_ty[v.0 as usize];
        match val_home[v.0 as usize] {
            ValHome::FpReg(r) => r,
            ValHome::ImmF32(bits) => {
                a.mov_imm64(SCRATCH_A, bits as u64);
                a.fmov_s_w(scratch, SCRATCH_A);
                scratch
            }
            ValHome::ImmF64(bits) => {
                if arm64_const_inst_count(bits) > 1 {
                    cur_const_remat.set(cur_const_remat.get() + 1);
                    cur_const_vals.borrow_mut().push(bits);
                }
                a.mov_imm64(SCRATCH_A, bits);
                a.fmov_d_x(scratch, SCRATCH_A);
                scratch
            }
            ValHome::Stack(off) => {
                cur_spills.set(cur_spills.get() + 1);
                load_fp_stack(a, scratch, off, ty);
                scratch
            }
            ValHome::Reg(_) | ValHome::Imm(_) => {
                unreachable!("GPR ValHome read as FP for {:?}", v)
            }
        }
    };
    let read_fp_into = |a: &mut Asm, v: ValId, dst_reg: u32, ty: SsaTy| match val_home[v.0 as usize] {
        ValHome::FpReg(r) => {
            if r != dst_reg {
                match ty {
                    SsaTy::F32 => a.fmov_s(dst_reg, r),
                    SsaTy::F64 => a.fmov_d(dst_reg, r),
                    SsaTy::V128 => a.mov_16b(dst_reg, r),
                    _ => unreachable!(),
                }
            }
        }
        ValHome::ImmF32(bits) => {
            a.mov_imm64(SCRATCH_A, bits as u64);
            a.fmov_s_w(dst_reg, SCRATCH_A);
        }
        ValHome::ImmF64(bits) => {
            if arm64_const_inst_count(bits) > 1 {
                cur_const_remat.set(cur_const_remat.get() + 1);
                cur_const_vals.borrow_mut().push(bits);
            }
            a.mov_imm64(SCRATCH_A, bits);
            a.fmov_d_x(dst_reg, SCRATCH_A);
        }
        ValHome::Stack(off) => {
            cur_spills.set(cur_spills.get() + 1);
            load_fp_stack(a, dst_reg, off, ty);
        }
        ValHome::Reg(_) | ValHome::Imm(_) => {
            unreachable!("GPR ValHome read into FP for {:?}", v)
        }
    };
    let read_val_into_fp_base = |a: &mut Asm, v: ValId, dst_reg: u32| {
        match val_home[v.0 as usize] {
            ValHome::Reg(r) => {
                if r != dst_reg {
                    a.mov_reg(dst_reg, r);
                }
            }
            ValHome::Imm(c) => {
                if let Some(&hr) = const_reg.get(&c) {
                    if hr != dst_reg {
                        a.mov_reg(dst_reg, hr);
                    }
                } else {
                    a.mov_imm64(dst_reg, c);
                }
            }
            ValHome::Stack(off) => {
                a.ldr_u64(dst_reg, 29, off);
            }
            ValHome::FpReg(_) | ValHome::ImmF32(_) | ValHome::ImmF64(_) => {
                unreachable!("FP ValHome read into GPR for {:?}", v)
            }
        }
    };
    let read_fp_into_fp_base = |a: &mut Asm, v: ValId, dst_reg: u32, ty: SsaTy| match val_home[v.0 as usize] {
        ValHome::FpReg(r) => {
            if r != dst_reg {
                match ty {
                    SsaTy::F32 => a.fmov_s(dst_reg, r),
                    SsaTy::F64 => a.fmov_d(dst_reg, r),
                    SsaTy::V128 => a.mov_16b(dst_reg, r),
                    _ => unreachable!(),
                }
            }
        }
        ValHome::ImmF32(bits) => {
            a.mov_imm64(SCRATCH_A, bits as u64);
            a.fmov_s_w(dst_reg, SCRATCH_A);
        }
        ValHome::ImmF64(bits) => {
            a.mov_imm64(SCRATCH_A, bits);
            a.fmov_d_x(dst_reg, SCRATCH_A);
        }
        ValHome::Stack(off) => match ty {
            SsaTy::F32 => a.ldr_s_imm(dst_reg, 29, off),
            SsaTy::F64 => a.ldr_d_imm(dst_reg, 29, off),
            SsaTy::V128 => a.ldr_q_imm(dst_reg, 29, off),
            _ => unreachable!(),
        },
        ValHome::Reg(_) | ValHome::Imm(_) => {
            unreachable!("GPR ValHome read into FP for {:?}", v)
        }
    };
    let dst_fp_reg_for = |v: ValId, fallback: u32| -> u32 {
        match val_home[v.0 as usize] {
            ValHome::FpReg(r) => r,
            _ => fallback,
        }
    };
    let commit_fp_dst = |a: &mut Asm, v: ValId, reg: u32, ty: SsaTy| match val_home[v.0 as usize] {
        ValHome::FpReg(r) => {
            if r != reg {
                match ty {
                    SsaTy::F32 => a.fmov_s(r, reg),
                    SsaTy::F64 => a.fmov_d(r, reg),
                    SsaTy::V128 => a.mov_16b(r, reg),
                    _ => unreachable!(),
                }
            }
        }
        ValHome::Stack(off) => {
            cur_spills.set(cur_spills.get() + 1);
            store_fp_stack(a, reg, off, ty);
        }
        ValHome::ImmF32(_) | ValHome::ImmF64(_) | ValHome::Imm(_) | ValHome::Reg(_) => {}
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

    // 7. Emit Basic Blocks
    for (bi, blk) in f.blocks.iter().enumerate() {
        a.bind(bb_labels[bi]);
        let mut last_blk_span = 0u32;
        for (ii, inst) in blk.insts.iter().enumerate() {
            let inst_span = opt_rep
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
                let rel_pc = a.predicted_text_size().saturating_sub(start_code_bytes) as u32;
                if pc_span_map.last().map(|&(_, s)| s) != Some(inst_span) {
                    pc_span_map.push((rel_pc, inst_span));
                }
            }
            let before_w = a.code.len();
            cur_const_remat.set(0);
            cur_const_vals.borrow_mut().clear();
            cur_spills.set(0);
            if matches!(
                inst,
                SsaInst::SlotLoad { slot, .. } | SsaInst::SlotStore { slot, .. }
                    if slot_stack_off[slot.0 as usize].is_some()
            ) {
                cur_spills.set(1);
            }
            if let SsaInst::ConstF64 { bits, .. } = inst {
                if arm64_const_inst_count(*bits) > 1 {
                    cur_const_remat.set(1);
                    cur_const_vals.borrow_mut().push(*bits);
                }
            }
            let inst_call = call_inst_name(inst);
            let inst_is_check = matches!(inst, SsaInst::Check { .. });
            match inst {
                SsaInst::ConstI64 { dst, val } => {
                    let rd = dst_reg_for(*dst, SCRATCH_A);
                    a.mov_imm64(rd, *val);
                    commit_dst(a, *dst, rd);
                }
                SsaInst::ConstF32 { dst, bits } => {
                    let rd = dst_fp_reg_for(*dst, FP_SCRATCH_A);
                    a.mov_imm64(SCRATCH_A, *bits as u64);
                    a.fmov_s_w(rd, SCRATCH_A);
                    commit_fp_dst(a, *dst, rd, SsaTy::F32);
                }
                SsaInst::ConstF64 { dst, bits } => {
                    let rd = dst_fp_reg_for(*dst, FP_SCRATCH_A);
                    a.mov_imm64(SCRATCH_A, *bits);
                    a.fmov_d_x(rd, SCRATCH_A);
                    commit_fp_dst(a, *dst, rd, SsaTy::F64);
                }
                SsaInst::StrPtr { dst, str_idx } => {
                    let rd = dst_reg_for(*dst, SCRATCH_A);
                    a.load_rodata_addr(rd, str_offs[*str_idx as usize]);
                    commit_dst(a, *dst, rd);
                }
                SsaInst::Alloca { dst, .. } => {
                    let aoff = alloca_off[dst.0 as usize];
                    let rd = dst_reg_for(*dst, SCRATCH_A);
                    a.mov_sp(rd, 31);
                    if aoff < 4096 {
                        a.add_imm(rd, rd, aoff);
                    } else {
                        a.mov_imm64(SCRATCH_B, aoff as u64);
                        a.add_reg(rd, rd, SCRATCH_B);
                    }
                    commit_dst(a, *dst, rd);
                }
                SsaInst::Alloc { dst, size } => {
                    read_val_into(a, *size, 0);
                    a.bl_import("_malloc");
                    commit_dst(a, *dst, 0);
                }
                SsaInst::AllocZero { dst, count, elem_size } => {
                    let args = [*count, *elem_size];
                    let mut reg_moves: Vec<(u32, u32)> = Vec::new();
                    let mut non_reg: Vec<(u32, ValId)> = Vec::new();
                    for (g, &arg) in args.iter().enumerate() {
                        match val_home[arg.0 as usize] {
                            ValHome::Reg(sr) => reg_moves.push((g as u32, sr)),
                            _ => non_reg.push((g as u32, arg)),
                        }
                    }
                    emit_parallel_reg_moves(a, &reg_moves, faults.naive_parallel_moves)?;
                    for (dst_g, arg) in non_reg {
                        read_val_into(a, arg, dst_g);
                    }
                    a.bl_import("_calloc");
                    commit_dst(a, *dst, 0);
                }
                SsaInst::MemCopy { dst_ptr, src_ptr, bytes } => {
                    let args = [*dst_ptr, *src_ptr, *bytes];
                    let mut reg_moves: Vec<(u32, u32)> = Vec::new();
                    let mut non_reg: Vec<(u32, ValId)> = Vec::new();
                    for (g, &arg) in args.iter().enumerate() {
                        match val_home[arg.0 as usize] {
                            ValHome::Reg(sr) => reg_moves.push((g as u32, sr)),
                            _ => non_reg.push((g as u32, arg)),
                        }
                    }
                    emit_parallel_reg_moves(a, &reg_moves, faults.naive_parallel_moves)?;
                    for (dst_g, arg) in non_reg {
                        read_val_into(a, arg, dst_g);
                    }
                    a.bl_import("_memcpy");
                }
                SsaInst::MemSet { dst_ptr, byte_val, bytes } => {
                    let args = [*dst_ptr, *byte_val, *bytes];
                    let mut reg_moves: Vec<(u32, u32)> = Vec::new();
                    let mut non_reg: Vec<(u32, ValId)> = Vec::new();
                    for (g, &arg) in args.iter().enumerate() {
                        match val_home[arg.0 as usize] {
                            ValHome::Reg(sr) => reg_moves.push((g as u32, sr)),
                            _ => non_reg.push((g as u32, arg)),
                        }
                    }
                    emit_parallel_reg_moves(a, &reg_moves, faults.naive_parallel_moves)?;
                    for (dst_g, arg) in non_reg {
                        read_val_into(a, arg, dst_g);
                    }
                    a.bl_import("_memset");
                }
                SsaInst::Free { ptr } => {
                    read_val_into(a, *ptr, 0);
                    a.bl_import("_free");
                }
                SsaInst::ClockNowNs { dst } => {
                    if a.linux {
                        a.sub_imm(31, 31, 16); // struct timespec
                        a.mov_imm64(0, 1); // CLOCK_MONOTONIC
                        a.mov_sp(1, 31);
                        a.bl_import("_clock_gettime");
                        a.ldr_u64(0, 31, 0);
                        a.mov_imm64(1, 1_000_000_000);
                        a.mul(0, 0, 1);
                        a.ldr_u64(1, 31, 8);
                        a.add_reg(0, 0, 1);
                        a.add_imm(31, 31, 16);
                    } else {
                        a.mov_imm64(0, 4); // CLOCK_MONOTONIC_RAW on macOS
                        a.bl_import("_clock_gettime_nsec_np");
                    }
                    commit_dst(a, *dst, 0);
                }
                SsaInst::PrintU64 { val } => {
                    read_val_into(a, *val, 0);
                    a.bl(rt.print_u64);
                }
                SsaInst::PrintF64 { val } => {
                    read_fp_into(a, *val, 0, SsaTy::F64);
                    a.bl(rt.print_f64);
                }
                SsaInst::PrintStr { ptr, len } => {
                    let mut reg_moves = Vec::new();
                    let mut non_reg = Vec::new();
                    for (g, &arg) in [*ptr, *len].iter().enumerate() {
                        match val_home[arg.0 as usize] {
                            ValHome::Reg(sr) => reg_moves.push((g as u32, sr)),
                            _ => non_reg.push((g as u32, arg)),
                        }
                    }
                    emit_parallel_reg_moves(a, &reg_moves, faults.naive_parallel_moves)?;
                    for (dst_g, arg) in non_reg {
                        read_val_into(a, arg, dst_g);
                    }
                    a.bl(rt.print_str);
                }
                SsaInst::ArgvPath { dst } => {
                    let aoff = argv_off.ok_or("ArgvPath outside main")?;
                    let rd = dst_reg_for(*dst, SCRATCH_A);
                    a.ldr_u64(SCRATCH_B, 31, aoff);
                    a.ldr_u64(rd, SCRATCH_B, 8); // argv[1]
                    commit_dst(a, *dst, rd);
                }
                SsaInst::ArgvThreads { dst } => {
                    let aoff = argv_off.ok_or("ArgvThreads outside main")?;
                    a.ldr_u64(0, 31, aoff);     // x0 = argv
                    a.ldr_u64(1, 31, aoff + 8); // x1 = argc
                    a.bl(rt.parse_threads);
                    commit_dst(a, *dst, 0);
                }
                SsaInst::MmapFile { out_pair_ptr, path_ptr } => {
                    let mut reg_moves = Vec::new();
                    let mut non_reg = Vec::new();
                    for (g, &arg) in [*path_ptr, *out_pair_ptr].iter().enumerate() {
                        match val_home[arg.0 as usize] {
                            ValHome::Reg(sr) => reg_moves.push((g as u32, sr)),
                            _ => non_reg.push((g as u32, arg)),
                        }
                    }
                    emit_parallel_reg_moves(a, &reg_moves, faults.naive_parallel_moves)?;
                    for (dst_g, arg) in non_reg {
                        read_val_into(a, arg, dst_g);
                    }
                    a.bl(rt.mmap_file);
                }
                SsaInst::RunSliceJobs { callee, jobs_ptr, count } => {
                    let (runner_lbl, _) = rt.run_jobs[callee];
                    let mut reg_moves = Vec::new();
                    let mut non_reg = Vec::new();
                    for (g, &arg) in [*jobs_ptr, *count].iter().enumerate() {
                        match val_home[arg.0 as usize] {
                            ValHome::Reg(sr) => reg_moves.push((g as u32, sr)),
                            _ => non_reg.push((g as u32, arg)),
                        }
                    }
                    emit_parallel_reg_moves(a, &reg_moves, faults.naive_parallel_moves)?;
                    for (dst_g, arg) in non_reg {
                        read_val_into(a, arg, dst_g);
                    }
                    a.bl(runner_lbl);
                }
                SsaInst::SpawnThread { dst_tid, callee, env_ptr } => {
                    read_val_into(a, *env_ptr, 1);
                    let lbl = *fn_labels
                        .get(callee)
                        .ok_or_else(|| format!("unknown spawn worker `{callee}`"))?;
                    a.load_label_addr(0, lbl);
                    a.bl(rt.spawn_thread);
                    commit_dst(a, *dst_tid, 0);
                }
                SsaInst::JoinThread { tid } => {
                    read_val_into(a, *tid, 0);
                    a.mov_imm64(1, 0);
                    a.bl_import("_pthread_join");
                }
                SsaInst::Check { cond, id } => {
                    let ok_lbl = a.new_label(format!("{}_chk_{id}", f.name));
                    let rc = read_val_reg(a, *cond, SCRATCH_A);
                    a.cbnz(rc, ok_lbl);
                    a.mov_imm64(0, (*id).max(1) as u64);
                    a.bl_import("_exit");
                    a.bind(ok_lbl);
                }
                SsaInst::Not { dst, val } => {
                    let rn = read_val_reg(a, *val, SCRATCH_A);
                    let rd = dst_reg_for(*dst, SCRATCH_A);
                    a.cmp_imm(rn, 0);
                    a.cset(rd, Cond::Eq);
                    commit_dst(a, *dst, rd);
                }
                SsaInst::Select { dst, cond, if_true, if_false } => {
                    // Emit `cmp` FIRST using SCRATCH_A/B freely; ARM64 `ldr`/`movz`/`movk` never touch NZCV flags!
                    let cc = if let Some(&(op, lhs, rhs)) = fused_select_cmp.get(&(bi, ii)) {
                        let rc = val_const[rhs.0 as usize];
                        if let Some(k) = rc.filter(|&k| k < 4096) {
                            let rn = read_val_reg(a, lhs, SCRATCH_A);
                            a.cmp_imm(rn, k as u32);
                        } else {
                            let rn = read_val_reg(a, lhs, SCRATCH_A);
                            let rm = read_val_reg(a, rhs, SCRATCH_B);
                            a.cmp_reg(rn, rm);
                        }
                        cmp_op_to_cond(op).unwrap()
                    } else {
                        let rc = read_val_reg(a, *cond, SCRATCH_A);
                        a.cmp_imm(rc, 0);
                        Cond::Ne
                    };
                    let rd = dst_reg_for(*dst, SCRATCH_A);
                    let rt = read_val_reg(a, *if_true, SCRATCH_A);
                    let rf = read_val_reg(a, *if_false, SCRATCH_B);
                    a.csel(rd, rt, rf, cc);
                    commit_dst(a, *dst, rd);
                }
                SsaInst::BinOp { dst, op, lhs, rhs } => {
                    let rd = dst_reg_for(*dst, SCRATCH_A);
                    let lc = val_const[lhs.0 as usize];
                    let rc = val_const[rhs.0 as usize];
                    match op {
                        SsaBinOp::Add => {
                            if let Some(&(ma, mb, madd_add)) = fused_madd.get(&(bi, ii)) {
                                let ra = read_val_reg(a, ma, SCRATCH_A);
                                let rb = read_val_reg(a, mb, SCRATCH_B);
                                let rc_add = read_val_reg(a, madd_add, SCRATCH_C);
                                a.madd(rd, ra, rb, rc_add);
                            } else if let Some(&(rn_v, rm_v, sh)) = fused_add_lsl.get(&(bi, ii)) {
                                let rn = read_val_reg(a, rn_v, SCRATCH_A);
                                let rm = read_val_reg(a, rm_v, SCRATCH_B);
                                a.add_reg_lsl(rd, rn, rm, sh);
                            } else if let Some(k) = rc.filter(|&k| k < 4096) {
                                let rn = read_val_reg(a, *lhs, SCRATCH_A);
                                a.add_imm(rd, rn, k as u32);
                            } else if let Some(k) = lc.filter(|&k| k < 4096) {
                                let rn = read_val_reg(a, *rhs, SCRATCH_A);
                                a.add_imm(rd, rn, k as u32);
                            } else {
                                let rn = read_val_reg(a, *lhs, SCRATCH_A);
                                let rm = read_val_reg(a, *rhs, SCRATCH_B);
                                a.add_reg(rd, rn, rm);
                            }
                        }
                        SsaBinOp::Sub => {
                            if let Some(&(rn_v, rm_v, sh)) = fused_sub_lsl.get(&(bi, ii)) {
                                let rn = read_val_reg(a, rn_v, SCRATCH_A);
                                let rm = read_val_reg(a, rm_v, SCRATCH_B);
                                a.sub_reg_lsl(rd, rn, rm, sh);
                            } else if let Some(k) = rc.filter(|&k| k < 4096) {
                                let rn = read_val_reg(a, *lhs, SCRATCH_A);
                                a.sub_imm(rd, rn, k as u32);
                            } else {
                                let rn = read_val_reg(a, *lhs, SCRATCH_A);
                                let rm = read_val_reg(a, *rhs, SCRATCH_B);
                                a.sub_reg(rd, rn, rm);
                            }
                        }
                        SsaBinOp::Mul => {
                            let small_sh = |k: u64| -> Option<u32> {
                                match k {
                                    3 => Some(1),
                                    5 => Some(2),
                                    9 => Some(3),
                                    _ => None,
                                }
                            };
                            if let Some(sh) = rc.and_then(small_sh) {
                                let rn = read_val_reg(a, *lhs, SCRATCH_A);
                                a.add_reg_lsl(rd, rn, rn, sh);
                            } else if let Some(sh) = lc.and_then(small_sh) {
                                let rn = read_val_reg(a, *rhs, SCRATCH_A);
                                a.add_reg_lsl(rd, rn, rn, sh);
                            } else if rc == Some(7) {
                                let rn = read_val_reg(a, *lhs, SCRATCH_A);
                                a.lsl_imm(SCRATCH_B, rn, 3);
                                a.sub_reg(rd, SCRATCH_B, rn);
                            } else if lc == Some(7) {
                                let rn = read_val_reg(a, *rhs, SCRATCH_A);
                                a.lsl_imm(SCRATCH_B, rn, 3);
                                a.sub_reg(rd, SCRATCH_B, rn);
                            } else {
                                let rn = read_val_reg(a, *lhs, SCRATCH_A);
                                let rm = read_val_reg(a, *rhs, SCRATCH_B);
                                a.mul(rd, rn, rm);
                            }
                        }
                        SsaBinOp::UMulHi => {
                            let rn = read_val_reg(a, *lhs, SCRATCH_A);
                            let rm = read_val_reg(a, *rhs, SCRATCH_B);
                            a.umulh(rd, rn, rm);
                        }
                        SsaBinOp::UDiv => {
                            let rn = read_val_reg(a, *lhs, SCRATCH_A);
                            let rm = read_val_reg(a, *rhs, SCRATCH_B);
                            a.udiv(rd, rn, rm);
                        }
                        SsaBinOp::URem => {
                            let rn = read_val_reg(a, *lhs, SCRATCH_A);
                            let rm = read_val_reg(a, *rhs, SCRATCH_B);
                            a.udiv(SCRATCH_C, rn, rm);
                            a.msub(rd, SCRATCH_C, rm, rn);
                        }
                        SsaBinOp::SDiv => {
                            let rn = read_val_reg(a, *lhs, SCRATCH_A);
                            let rm = read_val_reg(a, *rhs, SCRATCH_B);
                            a.sdiv(rd, rn, rm);
                        }
                        SsaBinOp::SRem => {
                            let rn = read_val_reg(a, *lhs, SCRATCH_A);
                            let rm = read_val_reg(a, *rhs, SCRATCH_B);
                            a.sdiv(SCRATCH_C, rn, rm);
                            a.msub(rd, SCRATCH_C, rm, rn);
                        }
                        SsaBinOp::BitAnd => {
                            if let Some(w) = rc.and_then(low_bitmask_width) {
                                let rn = read_val_reg(a, *lhs, SCRATCH_A);
                                a.and_imm_mask(rd, rn, w);
                            } else if let Some(w) = lc.and_then(low_bitmask_width) {
                                let rn = read_val_reg(a, *rhs, SCRATCH_A);
                                a.and_imm_mask(rd, rn, w);
                            } else {
                                let rn = read_val_reg(a, *lhs, SCRATCH_A);
                                let rm = read_val_reg(a, *rhs, SCRATCH_B);
                                a.and_reg(rd, rn, rm);
                            }
                        }
                        SsaBinOp::BitOr => {
                            if let Some(&(rx_val, ror_amt)) = fused_ror.get(&(bi, ii)) {
                                let rn = read_val_reg(a, rx_val, SCRATCH_A);
                                a.ror_imm(rd, rn, ror_amt);
                            } else {
                                let rn = read_val_reg(a, *lhs, SCRATCH_A);
                                let rm = read_val_reg(a, *rhs, SCRATCH_B);
                                a.orr_reg(rd, rn, rm);
                            }
                        }
                        SsaBinOp::BitXor => {
                            let rn = read_val_reg(a, *lhs, SCRATCH_A);
                            let rm = read_val_reg(a, *rhs, SCRATCH_B);
                            a.eor_reg(rd, rn, rm);
                        }
                        SsaBinOp::Shl => {
                            if let Some(k) = rc.filter(|&k| k > 0 && k < 64) {
                                let rn = read_val_reg(a, *lhs, SCRATCH_A);
                                a.lsl_imm(rd, rn, k as u32);
                            } else {
                                let rn = read_val_reg(a, *lhs, SCRATCH_A);
                                let rm = read_val_reg(a, *rhs, SCRATCH_B);
                                a.lslv(rd, rn, rm);
                            }
                        }
                        SsaBinOp::Shr => {
                            if let Some(k) = rc.filter(|&k| k > 0 && k < 64) {
                                let rn = read_val_reg(a, *lhs, SCRATCH_A);
                                a.lsr_imm(rd, rn, k as u32);
                            } else {
                                let rn = read_val_reg(a, *lhs, SCRATCH_A);
                                let rm = read_val_reg(a, *rhs, SCRATCH_B);
                                a.lsrv(rd, rn, rm);
                            }
                        }
                        SsaBinOp::AShr => {
                            if let Some(k) = rc.filter(|&k| k > 0 && k < 64) {
                                let rn = read_val_reg(a, *lhs, SCRATCH_A);
                                a.asr_imm(rd, rn, k as u32);
                            } else {
                                let rn = read_val_reg(a, *lhs, SCRATCH_A);
                                let rm = read_val_reg(a, *rhs, SCRATCH_B);
                                a.asrv(rd, rn, rm);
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
                            let cc = cmp_op_to_cond(*op).unwrap();
                            if let Some(k) = rc.filter(|&k| k < 4096) {
                                let rn = read_val_reg(a, *lhs, SCRATCH_A);
                                a.cmp_imm(rn, k as u32);
                            } else {
                                let rn = read_val_reg(a, *lhs, SCRATCH_A);
                                let rm = read_val_reg(a, *rhs, SCRATCH_B);
                                a.cmp_reg(rn, rm);
                            }
                            a.cset(rd, cc);
                        }
                    }
                    commit_dst(a, *dst, rd);
                }
                SsaInst::FBinOp { dst, op, ty, lhs, rhs } => {
                    let rn = read_fp_reg(a, *lhs, FP_SCRATCH_A);
                    let rm = read_fp_reg(a, *rhs, FP_SCRATCH_B);
                    let rd = dst_fp_reg_for(*dst, FP_SCRATCH_A);
                    match (*ty, *op) {
                        (SsaTy::F32, SsaFBinOp::Add) => a.fadd_s(rd, rn, rm),
                        (SsaTy::F32, SsaFBinOp::Sub) => a.fsub_s(rd, rn, rm),
                        (SsaTy::F32, SsaFBinOp::Mul) => a.fmul_s(rd, rn, rm),
                        (SsaTy::F32, SsaFBinOp::Div) => a.fdiv_s(rd, rn, rm),
                        (SsaTy::F32, SsaFBinOp::Min) => a.fminnm_s(rd, rn, rm),
                        (SsaTy::F32, SsaFBinOp::Max) => a.fmaxnm_s(rd, rn, rm),
                        (SsaTy::F64, SsaFBinOp::Add) => a.fadd_d(rd, rn, rm),
                        (SsaTy::F64, SsaFBinOp::Sub) => a.fsub_d(rd, rn, rm),
                        (SsaTy::F64, SsaFBinOp::Mul) => a.fmul_d(rd, rn, rm),
                        (SsaTy::F64, SsaFBinOp::Div) => a.fdiv_d(rd, rn, rm),
                        (SsaTy::F64, SsaFBinOp::Min) => a.fminnm_d(rd, rn, rm),
                        (SsaTy::F64, SsaFBinOp::Max) => a.fmaxnm_d(rd, rn, rm),
                        _ => return Err(format!("unsupported FBinOp type {ty:?}")),
                    }
                    commit_fp_dst(a, *dst, rd, *ty);
                }
                SsaInst::FCmp { dst, op, ty, lhs, rhs } => {
                    let rn = read_fp_reg(a, *lhs, FP_SCRATCH_A);
                    let rm = read_fp_reg(a, *rhs, FP_SCRATCH_B);
                    match *ty {
                        SsaTy::F32 => a.fcmp_s(rn, rm),
                        SsaTy::F64 => a.fcmp_d(rn, rm),
                        _ => return Err(format!("unsupported FCmp type {ty:?}")),
                    }
                    let rd = dst_reg_for(*dst, SCRATCH_A);
                    a.cset(rd, fcmp_op_to_cond(*op));
                    commit_dst(a, *dst, rd);
                }
                SsaInst::FUnary { dst, op, ty, val } => {
                    let rn = read_fp_reg(a, *val, FP_SCRATCH_A);
                    let rd = dst_fp_reg_for(*dst, FP_SCRATCH_A);
                    match (*ty, *op) {
                        (SsaTy::F32, SsaFUnaryOp::Neg) => a.fneg_s(rd, rn),
                        (SsaTy::F32, SsaFUnaryOp::Abs) => a.fabs_s(rd, rn),
                        (SsaTy::F32, SsaFUnaryOp::Sqrt) => a.fsqrt_s(rd, rn),
                        (SsaTy::F32, SsaFUnaryOp::Floor) => a.frintm_s(rd, rn),
                        (SsaTy::F32, SsaFUnaryOp::Ceil) => a.frintp_s(rd, rn),
                        (SsaTy::F32, SsaFUnaryOp::Round) => a.frintn_s(rd, rn),
                        (SsaTy::F32, SsaFUnaryOp::Trunc) => a.frintz_s(rd, rn),
                        (SsaTy::F64, SsaFUnaryOp::Neg) => a.fneg_d(rd, rn),
                        (SsaTy::F64, SsaFUnaryOp::Abs) => a.fabs_d(rd, rn),
                        (SsaTy::F64, SsaFUnaryOp::Sqrt) => a.fsqrt_d(rd, rn),
                        (SsaTy::F64, SsaFUnaryOp::Floor) => a.frintm_d(rd, rn),
                        (SsaTy::F64, SsaFUnaryOp::Ceil) => a.frintp_d(rd, rn),
                        (SsaTy::F64, SsaFUnaryOp::Round) => a.frintn_d(rd, rn),
                        (SsaTy::F64, SsaFUnaryOp::Trunc) => a.frintz_d(rd, rn),
                        _ => return Err(format!("unsupported FUnary type {ty:?}")),
                    }
                    commit_fp_dst(a, *dst, rd, *ty);
                }
                SsaInst::FMadd { dst, ty, a: va, b: vb, c: vc } => {
                    let rn = read_fp_reg(a, *va, FP_SCRATCH_A);
                    let rm = read_fp_reg(a, *vb, FP_SCRATCH_B);
                    let ra = read_fp_reg(a, *vc, FP_SCRATCH_C);
                    let rd = dst_fp_reg_for(*dst, FP_SCRATCH_A);
                    match *ty {
                        SsaTy::F32 => a.fmadd_s(rd, rn, rm, ra),
                        SsaTy::F64 => a.fmadd_d(rd, rn, rm, ra),
                        _ => return Err(format!("unsupported FMadd type {ty:?}")),
                    }
                    commit_fp_dst(a, *dst, rd, *ty);
                }
                SsaInst::FCast { dst, kind, val } => match *kind {
                    SsaFCastKind::U64ToF32 => {
                        let rn = read_val_reg(a, *val, SCRATCH_A);
                        let rd = dst_fp_reg_for(*dst, FP_SCRATCH_A);
                        a.ucvtf_s_x(rd, rn);
                        commit_fp_dst(a, *dst, rd, SsaTy::F32);
                    }
                    SsaFCastKind::U64ToF64 => {
                        let rn = read_val_reg(a, *val, SCRATCH_A);
                        let rd = dst_fp_reg_for(*dst, FP_SCRATCH_A);
                        a.ucvtf_d_x(rd, rn);
                        commit_fp_dst(a, *dst, rd, SsaTy::F64);
                    }
                    SsaFCastKind::I64ToF32 => {
                        let rn = read_val_reg(a, *val, SCRATCH_A);
                        let rd = dst_fp_reg_for(*dst, FP_SCRATCH_A);
                        a.scvtf_s_x(rd, rn);
                        commit_fp_dst(a, *dst, rd, SsaTy::F32);
                    }
                    SsaFCastKind::I64ToF64 => {
                        let rn = read_val_reg(a, *val, SCRATCH_A);
                        let rd = dst_fp_reg_for(*dst, FP_SCRATCH_A);
                        a.scvtf_d_x(rd, rn);
                        commit_fp_dst(a, *dst, rd, SsaTy::F64);
                    }
                    SsaFCastKind::F32ToU64 => {
                        let rn = read_fp_reg(a, *val, FP_SCRATCH_A);
                        let rd = dst_reg_for(*dst, SCRATCH_A);
                        a.fcvtzu_x_s(rd, rn);
                        commit_dst(a, *dst, rd);
                    }
                    SsaFCastKind::F64ToU64 => {
                        let rn = read_fp_reg(a, *val, FP_SCRATCH_A);
                        let rd = dst_reg_for(*dst, SCRATCH_A);
                        a.fcvtzu_x_d(rd, rn);
                        commit_dst(a, *dst, rd);
                    }
                    SsaFCastKind::F32ToI64 => {
                        let rn = read_fp_reg(a, *val, FP_SCRATCH_A);
                        let rd = dst_reg_for(*dst, SCRATCH_A);
                        a.fcvtzs_x_s(rd, rn);
                        commit_dst(a, *dst, rd);
                    }
                    SsaFCastKind::F64ToI64 => {
                        let rn = read_fp_reg(a, *val, FP_SCRATCH_A);
                        let rd = dst_reg_for(*dst, SCRATCH_A);
                        a.fcvtzs_x_d(rd, rn);
                        commit_dst(a, *dst, rd);
                    }
                    SsaFCastKind::F32ToF64 => {
                        let rn = read_fp_reg(a, *val, FP_SCRATCH_A);
                        let rd = dst_fp_reg_for(*dst, FP_SCRATCH_A);
                        a.fcvt_d_s(rd, rn);
                        commit_fp_dst(a, *dst, rd, SsaTy::F64);
                    }
                    SsaFCastKind::F64ToF32 => {
                        let rn = read_fp_reg(a, *val, FP_SCRATCH_A);
                        let rd = dst_fp_reg_for(*dst, FP_SCRATCH_A);
                        a.fcvt_s_d(rd, rn);
                        commit_fp_dst(a, *dst, rd, SsaTy::F32);
                    }
                    SsaFCastKind::F32ToBits => {
                        let rn = read_fp_reg(a, *val, FP_SCRATCH_A);
                        let rd = dst_reg_for(*dst, SCRATCH_A);
                        a.fmov_w_s(rd, rn);
                        commit_dst(a, *dst, rd);
                    }
                    SsaFCastKind::BitsToF32 => {
                        let rn = read_val_reg(a, *val, SCRATCH_A);
                        let rd = dst_fp_reg_for(*dst, FP_SCRATCH_A);
                        a.fmov_s_w(rd, rn);
                        commit_fp_dst(a, *dst, rd, SsaTy::F32);
                    }
                    SsaFCastKind::F64ToBits => {
                        let rn = read_fp_reg(a, *val, FP_SCRATCH_A);
                        let rd = dst_reg_for(*dst, SCRATCH_A);
                        a.fmov_x_d(rd, rn);
                        commit_dst(a, *dst, rd);
                    }
                    SsaFCastKind::BitsToF64 => {
                        let rn = read_val_reg(a, *val, SCRATCH_A);
                        let rd = dst_fp_reg_for(*dst, FP_SCRATCH_A);
                        a.fmov_d_x(rd, rn);
                        commit_fp_dst(a, *dst, rd, SsaTy::F64);
                    }
                },
                SsaInst::FSelect { dst, ty, cond, if_true, if_false } => {
                    // Emit `cmp` FIRST; subsequent `ldr`/`movz`/`movk`/`fmov` never alter NZCV flags!
                    let rc = read_val_reg(a, *cond, SCRATCH_A);
                    a.cmp_imm(rc, 0);
                    let rt = read_fp_reg(a, *if_true, FP_SCRATCH_A);
                    let rf = read_fp_reg(a, *if_false, FP_SCRATCH_B);
                    let rd = dst_fp_reg_for(*dst, FP_SCRATCH_A);
                    match *ty {
                        SsaTy::F32 => a.fcsel_s(rd, rt, rf, Cond::Ne),
                        SsaTy::F64 => a.fcsel_d(rd, rt, rf, Cond::Ne),
                        _ => return Err(format!("unsupported FSelect type {ty:?}")),
                    }
                    commit_fp_dst(a, *dst, rd, *ty);
                }
                SsaInst::SlotLoad { dst, slot, ty } => {
                    if is_fp_or_v128(*ty) {
                        if let Some(sr) = slot_fp_reg[slot.0 as usize] {
                            commit_fp_dst(a, *dst, sr, *ty);
                        } else {
                            let soff = slot_stack_off[slot.0 as usize].unwrap();
                            let rd = dst_fp_reg_for(*dst, FP_SCRATCH_A);
                            load_fp_stack(a, rd, soff, *ty);
                            commit_fp_dst(a, *dst, rd, *ty);
                        }
                    } else if let Some(sr) = slot_reg[slot.0 as usize] {
                        commit_dst(a, *dst, sr);
                    } else {
                        let soff = slot_stack_off[slot.0 as usize].unwrap();
                        let rd = dst_reg_for(*dst, SCRATCH_A);
                        a.ldr_u64(rd, 31, soff);
                        commit_dst(a, *dst, rd);
                    }
                }
                SsaInst::SlotStore { slot, val } => {
                    let sty = f.slots[slot.0 as usize];
                    if is_fp_or_v128(sty) {
                        if let Some(sr) = slot_fp_reg[slot.0 as usize] {
                            read_fp_into(a, *val, sr, sty);
                        } else {
                            let soff = slot_stack_off[slot.0 as usize].unwrap();
                            let rv = read_fp_reg(a, *val, FP_SCRATCH_A);
                            store_fp_stack(a, rv, soff, sty);
                        }
                    } else if let Some(sr) = slot_reg[slot.0 as usize] {
                        read_val_into(a, *val, sr);
                    } else {
                        let soff = slot_stack_off[slot.0 as usize].unwrap();
                        let rv = read_val_reg(a, *val, SCRATCH_A);
                        a.str_u64(rv, 31, soff);
                    }
                }
                SsaInst::MemLoadU8 { dst, ptr, idx } => {
                    let rp = read_val_reg(a, *ptr, SCRATCH_A);
                    let rd = dst_reg_for(*dst, SCRATCH_A);
                    if let Some(k) = val_const[idx.0 as usize].filter(|&k| k < 4096) {
                        a.ldrb_imm(rd, rp, k as u32);
                    } else {
                        let ri = read_val_reg(a, *idx, SCRATCH_B);
                        a.ldrb_reg(rd, rp, ri);
                    }
                    commit_dst(a, *dst, rd);
                }
                SsaInst::MemLoadU16 { dst, ptr, idx } => {
                    let rp = read_val_reg(a, *ptr, SCRATCH_A);
                    let rd = dst_reg_for(*dst, SCRATCH_A);
                    if let Some(k) = val_const[idx.0 as usize].filter(|&k| k * 2 < 8192) {
                        a.ldrh_imm(rd, rp, (k * 2) as u32);
                    } else {
                        let ri = read_val_reg(a, *idx, SCRATCH_B);
                        a.ldrh_reg_lsl1(rd, rp, ri);
                    }
                    commit_dst(a, *dst, rd);
                }
                SsaInst::MemLoadU32 { dst, ptr, idx } => {
                    let rp = read_val_reg(a, *ptr, SCRATCH_A);
                    let rd = dst_reg_for(*dst, SCRATCH_A);
                    if let Some(k) = val_const[idx.0 as usize].filter(|&k| k * 4 < 16384) {
                        a.ldr_u32(rd, rp, (k * 4) as u32);
                    } else {
                        let ri = read_val_reg(a, *idx, SCRATCH_B);
                        a.ldr_u32_reg_lsl2(rd, rp, ri);
                    }
                    commit_dst(a, *dst, rd);
                }
                SsaInst::MemLoadU64 { dst, ptr, idx } => {
                    let rp = read_val_reg(a, *ptr, SCRATCH_A);
                    let rd = dst_reg_for(*dst, SCRATCH_A);
                    if let Some(k) = val_const[idx.0 as usize].filter(|&k| k * 8 < 32760) {
                        a.ldr_u64(rd, rp, (k * 8) as u32);
                    } else {
                        let ri = read_val_reg(a, *idx, SCRATCH_B);
                        a.ldr_u64_reg_lsl3(rd, rp, ri);
                    }
                    commit_dst(a, *dst, rd);
                }
                SsaInst::MemLoadF32 { dst, ptr, idx } => {
                    let rp = read_val_reg(a, *ptr, SCRATCH_A);
                    let rd = dst_fp_reg_for(*dst, FP_SCRATCH_A);
                    if let Some(k) = val_const[idx.0 as usize].filter(|&k| k < 4096) {
                        a.ldr_s_imm(rd, rp, (k as u32) * 4);
                    } else {
                        let ri = read_val_reg(a, *idx, SCRATCH_B);
                        a.ldr_s_reg_lsl2(rd, rp, ri);
                    }
                    commit_fp_dst(a, *dst, rd, SsaTy::F32);
                }
                SsaInst::MemLoadF64 { dst, ptr, idx } => {
                    let rp = read_val_reg(a, *ptr, SCRATCH_A);
                    let rd = dst_fp_reg_for(*dst, FP_SCRATCH_A);
                    if let Some(k) = val_const[idx.0 as usize].filter(|&k| k < 4096) {
                        a.ldr_d_imm(rd, rp, (k as u32) * 8);
                    } else {
                        let ri = read_val_reg(a, *idx, SCRATCH_B);
                        a.ldr_d_reg_lsl3(rd, rp, ri);
                    }
                    commit_fp_dst(a, *dst, rd, SsaTy::F64);
                }
                SsaInst::MemStoreU8 { ptr, idx, val } => {
                    let rp = read_val_reg(a, *ptr, SCRATCH_A);
                    let rv = read_val_reg(a, *val, SCRATCH_C);
                    if let Some(k) = val_const[idx.0 as usize].filter(|&k| k < 4096) {
                        a.strb_imm(rv, rp, k as u32);
                    } else {
                        let ri = read_val_reg(a, *idx, SCRATCH_B);
                        a.strb_reg(rv, rp, ri);
                    }
                }
                SsaInst::MemStoreU16 { ptr, idx, val } => {
                    let rp = read_val_reg(a, *ptr, SCRATCH_A);
                    let rv = read_val_reg(a, *val, SCRATCH_C);
                    if let Some(k) = val_const[idx.0 as usize].filter(|&k| k * 2 < 8192) {
                        a.strh_imm(rv, rp, (k * 2) as u32);
                    } else {
                        let ri = read_val_reg(a, *idx, SCRATCH_B);
                        a.strh_reg_lsl1(rv, rp, ri);
                    }
                }
                SsaInst::MemStoreU32 { ptr, idx, val } => {
                    let rp = read_val_reg(a, *ptr, SCRATCH_A);
                    let rv = read_val_reg(a, *val, SCRATCH_C);
                    if let Some(k) = val_const[idx.0 as usize].filter(|&k| k * 4 < 16384) {
                        a.str_u32(rv, rp, (k * 4) as u32);
                    } else {
                        let ri = read_val_reg(a, *idx, SCRATCH_B);
                        a.str_u32_reg_lsl2(rv, rp, ri);
                    }
                }
                SsaInst::MemStoreU64 { ptr, idx, val } => {
                    let rp = read_val_reg(a, *ptr, SCRATCH_A);
                    let rv = read_val_reg(a, *val, SCRATCH_C);
                    if let Some(k) = val_const[idx.0 as usize].filter(|&k| k * 8 < 32760) {
                        a.str_u64(rv, rp, (k * 8) as u32);
                    } else {
                        let ri = read_val_reg(a, *idx, SCRATCH_B);
                        a.str_u64_reg_lsl3(rv, rp, ri);
                    }
                }
                SsaInst::MemStoreF32 { ptr, idx, val } => {
                    // Read FP value FIRST so ImmF32 materialization can freely use SCRATCH_A.
                    let rv = read_fp_reg(a, *val, FP_SCRATCH_A);
                    let rp = read_val_reg(a, *ptr, SCRATCH_A);
                    if let Some(k) = val_const[idx.0 as usize].filter(|&k| k < 4096) {
                        a.str_s_imm(rv, rp, (k as u32) * 4);
                    } else {
                        let ri = read_val_reg(a, *idx, SCRATCH_B);
                        a.str_s_reg_lsl2(rv, rp, ri);
                    }
                }
                SsaInst::MemStoreF64 { ptr, idx, val } => {
                    let rv = read_fp_reg(a, *val, FP_SCRATCH_A);
                    let rp = read_val_reg(a, *ptr, SCRATCH_A);
                    if let Some(k) = val_const[idx.0 as usize].filter(|&k| k < 4096) {
                        a.str_d_imm(rv, rp, (k as u32) * 8);
                    } else {
                        let ri = read_val_reg(a, *idx, SCRATCH_B);
                        a.str_d_reg_lsl3(rv, rp, ri);
                    }
                }
                SsaInst::SimdSplatU8 { dst, byte } => {
                    let rb = read_val_reg(a, *byte, SCRATCH_A);
                    let rd = dst_fp_reg_for(*dst, FP_SCRATCH_A);
                    a.dup_16b_gpr(rd, rb);
                    commit_fp_dst(a, *dst, rd, SsaTy::V128);
                }
                SsaInst::SimdLoad16 { dst, ptr, idx } => {
                    let rp = read_val_reg(a, *ptr, SCRATCH_A);
                    let ri = read_val_reg(a, *idx, SCRATCH_B);
                    let rd = dst_fp_reg_for(*dst, FP_SCRATCH_A);
                    a.ldr_q_reg(rd, rp, ri);
                    commit_fp_dst(a, *dst, rd, SsaTy::V128);
                }
                SsaInst::SimdEq16 { dst, a: va, b: vb } => {
                    let ra = read_fp_reg(a, *va, FP_SCRATCH_A);
                    let rb = read_fp_reg(a, *vb, FP_SCRATCH_B);
                    let rd = dst_fp_reg_for(*dst, FP_SCRATCH_A);
                    a.cmeq_16b(rd, ra, rb);
                    commit_fp_dst(a, *dst, rd, SsaTy::V128);
                }
                SsaInst::SimdCountMask16 { dst, mask } => {
                    let rm = read_fp_reg(a, *mask, FP_SCRATCH_A);
                    a.ushr_16b_7(FP_SCRATCH_A, rm);
                    a.uaddlv_16b(FP_SCRATCH_A, FP_SCRATCH_A);
                    let rd = dst_reg_for(*dst, SCRATCH_A);
                    a.umov_h0(rd, FP_SCRATCH_A);
                    commit_dst(a, *dst, rd);
                }
                SsaInst::SimdAnyNonzero16 { dst, val } => {
                    let rv = read_fp_reg(a, *val, FP_SCRATCH_A);
                    a.umaxv_16b(FP_SCRATCH_A, rv);
                    let rd = dst_reg_for(*dst, SCRATCH_A);
                    a.umov_b0(rd, FP_SCRATCH_A);
                    a.cmp_imm(rd, 0);
                    a.cset(rd, Cond::Ne);
                    commit_dst(a, *dst, rd);
                }
                SsaInst::SimdSwizzle16 { dst, val, idx } => {
                    let rv = read_fp_reg(a, *val, FP_SCRATCH_A);
                    let ri = read_fp_reg(a, *idx, FP_SCRATCH_B);
                    let rd = dst_fp_reg_for(*dst, FP_SCRATCH_C);
                    a.tbl_16b(rd, rv, ri);
                    commit_fp_dst(a, *dst, rd, SsaTy::V128);
                }
                SsaInst::SimdAlignr16 { dst, hi, lo, imm } => {
                    let r_hi = read_fp_reg(a, *hi, FP_SCRATCH_A);
                    let r_lo = read_fp_reg(a, *lo, FP_SCRATCH_B);
                    let rd = dst_fp_reg_for(*dst, FP_SCRATCH_C);
                    if *imm == 0 {
                        a.mov_16b(rd, r_lo);
                    } else if *imm >= 16 {
                        a.mov_16b(rd, r_hi);
                    } else {
                        a.ext_16b(rd, r_lo, r_hi, *imm as u32);
                    }
                    commit_fp_dst(a, *dst, rd, SsaTy::V128);
                }
                SsaInst::VecSplat { dst, kind, val } => {
                    let rd = dst_fp_reg_for(*dst, FP_SCRATCH_A);
                    match kind {
                        VecKind::I16x8 => {
                            let rv = read_val_reg(a, *val, SCRATCH_A);
                            a.dup_8h_gpr(rd, rv);
                        }
                        VecKind::F32x4 => {
                            let rv = read_fp_reg(a, *val, FP_SCRATCH_A);
                            a.dup_4s_lane0(rd, rv);
                        }
                        VecKind::F64x2 => {
                            let rv = read_fp_reg(a, *val, FP_SCRATCH_A);
                            a.dup_2d_lane0(rd, rv);
                        }
                        _ => return Err(format!("{kind:?} requires x86-64 AVX2/AVX-512 target")),
                    }
                    commit_fp_dst(a, *dst, rd, SsaTy::V128);
                }
                SsaInst::VecLoad { dst, kind, ptr, idx } => {
                    let shift = match kind {
                        VecKind::I16x8 => 1u32,
                        VecKind::F32x4 => 2u32,
                        VecKind::F64x2 => 3u32,
                        _ => return Err(format!("{kind:?} requires x86-64 AVX2/AVX-512 target")),
                    };
                    let rp = read_val_reg(a, *ptr, SCRATCH_A);
                    let rd = dst_fp_reg_for(*dst, FP_SCRATCH_A);
                    let byte_scale = 1u64 << shift;
                    if let Some(byte_off) = val_const[idx.0 as usize]
                        .and_then(|k| k.checked_mul(byte_scale))
                        .filter(|&b| b < 65536 && (b & 15) == 0)
                    {
                        a.ldr_q_imm(rd, rp, byte_off as u32);
                    } else {
                        let ri = read_val_reg(a, *idx, SCRATCH_B);
                        a.add_reg_lsl(SCRATCH_A, rp, ri, shift);
                        a.ldr_q_imm(rd, SCRATCH_A, 0);
                    }
                    commit_fp_dst(a, *dst, rd, SsaTy::V128);
                }
                SsaInst::VecStore { kind, ptr, idx, val } => {
                    let shift = match kind {
                        VecKind::I16x8 => 1u32,
                        VecKind::F32x4 => 2u32,
                        VecKind::F64x2 => 3u32,
                        VecKind::U8x16 => 0u32,
                        _ => return Err(format!("{kind:?} requires x86-64 AVX2/AVX-512 target")),
                    };
                    let rv = read_fp_reg(a, *val, FP_SCRATCH_A);
                    let rp = read_val_reg(a, *ptr, SCRATCH_A);
                    let byte_scale = 1u64 << shift;
                    if let Some(byte_off) = val_const[idx.0 as usize]
                        .and_then(|k| k.checked_mul(byte_scale))
                        .filter(|&b| b < 65536 && (b & 15) == 0)
                    {
                        a.str_q_imm(rv, rp, byte_off as u32);
                    } else {
                        let ri = read_val_reg(a, *idx, SCRATCH_B);
                        if shift == 0 {
                            a.add_reg(SCRATCH_A, rp, ri);
                        } else {
                            a.add_reg_lsl(SCRATCH_A, rp, ri, shift);
                        }
                        a.str_q_imm(rv, SCRATCH_A, 0);
                    }
                }
                SsaInst::VecBinOp { dst, kind, op, lhs, rhs } => {
                    let rn = read_fp_reg(a, *lhs, FP_SCRATCH_A);
                    let rm = read_fp_reg(a, *rhs, FP_SCRATCH_B);
                    let rd = dst_fp_reg_for(*dst, FP_SCRATCH_A);
                    match kind {
                        VecKind::F32x4 => match *op {
                            SsaFBinOp::Add => a.fadd_4s(rd, rn, rm),
                            SsaFBinOp::Sub => a.fsub_4s(rd, rn, rm),
                            SsaFBinOp::Mul => a.fmul_4s(rd, rn, rm),
                            SsaFBinOp::Div => a.fdiv_4s(rd, rn, rm),
                            SsaFBinOp::Min => a.fminnm_4s(rd, rn, rm),
                            SsaFBinOp::Max => a.fmaxnm_4s(rd, rn, rm),
                            other => return Err(format!("f32x4 does not support {other:?}")),
                        },
                        VecKind::F64x2 => match *op {
                            SsaFBinOp::Add => a.fadd_2d(rd, rn, rm),
                            SsaFBinOp::Sub => a.fsub_2d(rd, rn, rm),
                            SsaFBinOp::Mul => a.fmul_2d(rd, rn, rm),
                            SsaFBinOp::Div => a.fdiv_2d(rd, rn, rm),
                            SsaFBinOp::Min => a.fminnm_2d(rd, rn, rm),
                            SsaFBinOp::Max => a.fmaxnm_2d(rd, rn, rm),
                            other => return Err(format!("f64x2 does not support {other:?}")),
                        },
                        VecKind::U8x16 => match *op {
                            SsaFBinOp::Add => a.add_16b(rd, rn, rm),
                            SsaFBinOp::Sub => a.sub_16b(rd, rn, rm),
                            SsaFBinOp::Avg => a.uhadd_16b(rd, rn, rm),
                            SsaFBinOp::BitOr => a.orr_16b(rd, rn, rm),
                            SsaFBinOp::BitAnd => a.and_16b(rd, rn, rm),
                            SsaFBinOp::BitXor => a.eor_16b(rd, rn, rm),
                            other => return Err(format!("u8x16 does not support {other:?}")),
                        },
                        VecKind::I16x8 => match *op {
                            SsaFBinOp::Add => a.add_8h(rd, rn, rm),
                            SsaFBinOp::Sub => a.sub_8h(rd, rn, rm),
                            SsaFBinOp::Mul => a.mul_8h(rd, rn, rm),
                            other => return Err(format!("i16x8 does not support {other:?}")),
                        },
                        _ => return Err(format!("{kind:?} requires x86-64 AVX2/AVX-512 target")),
                    }
                    commit_fp_dst(a, *dst, rd, SsaTy::V128);
                }
                SsaInst::VecShrS { dst, kind, val, shift } => {
                    if *kind != VecKind::I16x8 {
                        return Err(format!("arm64: VecShrS({kind:?}) unsupported"));
                    }
                    let rv = read_fp_reg(a, *val, FP_SCRATCH_A);
                    let rd = dst_fp_reg_for(*dst, FP_SCRATCH_A);
                    if let Some(k) = val_const[shift.0 as usize] {
                        let sh = (k & 15) as u32;
                        if sh == 0 {
                            a.mov_16b(rd, rv);
                        } else {
                            a.sshr_8h_imm(rd, rv, sh);
                        }
                    } else {
                        let rs = read_val_reg(a, *shift, SCRATCH_A);
                        a.mov_imm64(SCRATCH_B, 15);
                        a.and_reg(SCRATCH_B, rs, SCRATCH_B);
                        a.neg_reg(SCRATCH_B, SCRATCH_B);
                        a.dup_8h_gpr(FP_SCRATCH_B, SCRATCH_B);
                        a.sshl_8h(rd, rv, FP_SCRATCH_B);
                    }
                    commit_fp_dst(a, *dst, rd, SsaTy::V128);
                }
                SsaInst::VecPackU8Sat { dst, lo, hi } => {
                    let r_lo = read_fp_reg(a, *lo, FP_SCRATCH_A);
                    let r_hi = read_fp_reg(a, *hi, FP_SCRATCH_B);
                    let mut rd = dst_fp_reg_for(*dst, FP_SCRATCH_C);
                    if rd == r_hi {
                        rd = FP_SCRATCH_C;
                    }
                    a.sqxtun_8b(rd, r_lo);
                    a.sqxtun2_16b(rd, r_hi);
                    commit_fp_dst(a, *dst, rd, SsaTy::V128);
                }
                SsaInst::AtomicLoad { dst, ptr, width, .. } => {
                    let rp = read_val_reg(a, *ptr, SCRATCH_A);
                    let rd = dst_reg_for(*dst, SCRATCH_A);
                    match width {
                        AtomicWidth::W32 => a.ldar_w(rd, rp),
                        AtomicWidth::W64 => a.ldar_x(rd, rp),
                    }
                    commit_dst(a, *dst, rd);
                }
                SsaInst::AtomicStore { ptr, val, width, .. } => {
                    let rp = read_val_reg(a, *ptr, SCRATCH_A);
                    let rv = read_val_reg(a, *val, SCRATCH_B);
                    match width {
                        AtomicWidth::W32 => a.stlr_w(rv, rp),
                        AtomicWidth::W64 => a.stlr_x(rv, rp),
                    }
                }
                SsaInst::AtomicFetchAdd { dst, ptr, val, width, .. } => {
                    let rp = read_val_reg(a, *ptr, SCRATCH_A);
                    let rv = read_val_reg(a, *val, SCRATCH_B);
                    let rd = dst_reg_for(*dst, SCRATCH_C);
                    let loop_lbl = a.new_label("atomic_fadd");
                    a.bind(loop_lbl);
                    match width {
                        AtomicWidth::W32 => {
                            a.ldaxr_w(SCRATCH_C, rp);
                            a.add_reg_w(SCRATCH_D, SCRATCH_C, rv);
                            a.stlxr_w(SCRATCH_C, SCRATCH_D, rp);
                            a.cbnz(SCRATCH_C, loop_lbl);
                            a.sub_reg_w(rd, SCRATCH_D, rv);
                        }
                        AtomicWidth::W64 => {
                            a.ldaxr_x(SCRATCH_C, rp);
                            a.add_reg(SCRATCH_D, SCRATCH_C, rv);
                            a.stlxr_x(SCRATCH_C, SCRATCH_D, rp);
                            a.cbnz(SCRATCH_C, loop_lbl);
                            a.sub_reg(rd, SCRATCH_D, rv);
                        }
                    }
                    commit_dst(a, *dst, rd);
                }
                SsaInst::AtomicFetchSub { dst, ptr, val, width, .. } => {
                    let rp = read_val_reg(a, *ptr, SCRATCH_A);
                    let rv = read_val_reg(a, *val, SCRATCH_B);
                    let rd = dst_reg_for(*dst, SCRATCH_C);
                    let loop_lbl = a.new_label("atomic_fsub");
                    a.bind(loop_lbl);
                    match width {
                        AtomicWidth::W32 => {
                            a.ldaxr_w(SCRATCH_C, rp);
                            a.sub_reg_w(SCRATCH_D, SCRATCH_C, rv);
                            a.stlxr_w(SCRATCH_C, SCRATCH_D, rp);
                            a.cbnz(SCRATCH_C, loop_lbl);
                            a.add_reg_w(rd, SCRATCH_D, rv);
                        }
                        AtomicWidth::W64 => {
                            a.ldaxr_x(SCRATCH_C, rp);
                            a.sub_reg(SCRATCH_D, SCRATCH_C, rv);
                            a.stlxr_x(SCRATCH_C, SCRATCH_D, rp);
                            a.cbnz(SCRATCH_C, loop_lbl);
                            a.add_reg(rd, SCRATCH_D, rv);
                        }
                    }
                    commit_dst(a, *dst, rd);
                }
                SsaInst::AtomicSwap { dst, ptr, val, width, .. } => {
                    let rp = read_val_reg(a, *ptr, SCRATCH_A);
                    let rv = read_val_reg(a, *val, SCRATCH_B);
                    let loop_lbl = a.new_label("atomic_swap");
                    a.bind(loop_lbl);
                    match width {
                        AtomicWidth::W32 => {
                            a.ldaxr_w(SCRATCH_C, rp);
                            a.stlxr_w(SCRATCH_D, rv, rp);
                            a.cbnz(SCRATCH_D, loop_lbl);
                        }
                        AtomicWidth::W64 => {
                            a.ldaxr_x(SCRATCH_C, rp);
                            a.stlxr_x(SCRATCH_D, rv, rp);
                            a.cbnz(SCRATCH_D, loop_lbl);
                        }
                    }
                    commit_dst(a, *dst, SCRATCH_C);
                }
                SsaInst::AtomicCas { dst, ptr, expected, desired, width, .. } => {
                    let rp = read_val_reg(a, *ptr, SCRATCH_A);
                    let re = read_val_reg(a, *expected, SCRATCH_B);
                    let rdes = read_val_reg(a, *desired, SCRATCH_C);
                    let rd = dst_reg_for(*dst, SCRATCH_D);
                    let loop_lbl = a.new_label("atomic_cas_loop");
                    let fail_lbl = a.new_label("atomic_cas_fail");
                    let done_lbl = a.new_label("atomic_cas_done");
                    a.bind(loop_lbl);
                    match width {
                        AtomicWidth::W32 => {
                            a.ldaxr_w(SCRATCH_D, rp);
                            a.cmp_reg_w(SCRATCH_D, re);
                            a.b_cond(Cond::Ne, fail_lbl);
                            a.stlxr_w(SCRATCH_D, rdes, rp);
                            a.cbnz(SCRATCH_D, loop_lbl);
                        }
                        AtomicWidth::W64 => {
                            a.ldaxr_x(SCRATCH_D, rp);
                            a.cmp_reg(SCRATCH_D, re);
                            a.b_cond(Cond::Ne, fail_lbl);
                            a.stlxr_x(SCRATCH_D, rdes, rp);
                            a.cbnz(SCRATCH_D, loop_lbl);
                        }
                    }
                    a.mov_imm64(rd, 1);
                    a.b(done_lbl);
                    a.bind(fail_lbl);
                    a.clrex();
                    a.mov_imm64(rd, 0);
                    a.bind(done_lbl);
                    commit_dst(a, *dst, rd);
                }
                SsaInst::VecFma { dst, kind, acc, a: va, b: vb } => {
                    let r_acc = read_fp_reg(a, *acc, FP_SCRATCH_A);
                    let r_a = read_fp_reg(a, *va, FP_SCRATCH_B);
                    let r_b = read_fp_reg(a, *vb, FP_SCRATCH_C);
                    let mut rd = dst_fp_reg_for(*dst, FP_SCRATCH_D);
                    if rd != r_acc {
                        if rd == r_a || rd == r_b {
                            rd = FP_SCRATCH_D;
                        }
                        a.mov_16b(rd, r_acc);
                    }
                    match kind {
                        VecKind::F32x4 => a.fmla_4s(rd, r_a, r_b),
                        VecKind::F64x2 => a.fmla_2d(rd, r_a, r_b),
                        _ => return Err(format!("{kind:?} requires x86-64 AVX2/AVX-512 target")),
                    }
                    commit_fp_dst(a, *dst, rd, SsaTy::V128);
                }
                SsaInst::VecHsum { dst, kind, val } => {
                    let rv = read_fp_reg(a, *val, FP_SCRATCH_A);
                    let rd = dst_fp_reg_for(*dst, FP_SCRATCH_A);
                    match kind {
                        VecKind::F32x4 => {
                            a.faddp_4s(FP_SCRATCH_B, rv, rv);
                            a.faddp_4s(rd, FP_SCRATCH_B, FP_SCRATCH_B);
                            commit_fp_dst(a, *dst, rd, SsaTy::F32);
                        }
                        VecKind::F64x2 => {
                            a.faddp_2d(rd, rv, rv);
                            commit_fp_dst(a, *dst, rd, SsaTy::F64);
                        }
                        _ => return Err(format!("{kind:?} requires x86-64 AVX2/AVX-512 target")),
                    }
                }
                SsaInst::VecCountEq { kind, .. } => {
                    return Err(format!(
                        "{kind:?} count_eq requires x86-64 AVX2/AVX-512 target"
                    ));
                }
                SsaInst::VecEqMask { dst, kind, a: va, b: vb } => {
                    if *kind != VecKind::U8x16 {
                        return Err(format!("{kind:?} eq_mask requires x86-64 AVX2/AVX-512 target"));
                    }
                    let ra = read_fp_reg(a, *va, FP_SCRATCH_A);
                    let rb = read_fp_reg(a, *vb, FP_SCRATCH_B);
                    a.cmeq_16b(FP_SCRATCH_A, ra, rb);
                    a.mov_imm64(SCRATCH_A, 0x8040_2010_0804_0201);
                    a.dup_2d_gpr(FP_SCRATCH_B, SCRATCH_A);
                    a.and_16b(FP_SCRATCH_A, FP_SCRATCH_A, FP_SCRATCH_B);
                    a.addp_16b(FP_SCRATCH_A, FP_SCRATCH_A, FP_SCRATCH_A);
                    a.addp_16b(FP_SCRATCH_A, FP_SCRATCH_A, FP_SCRATCH_A);
                    a.addp_16b(FP_SCRATCH_A, FP_SCRATCH_A, FP_SCRATCH_A);
                    let rd = dst_reg_for(*dst, SCRATCH_A);
                    a.umov_h0(rd, FP_SCRATCH_A);
                    commit_dst(a, *dst, rd);
                }
                SsaInst::VecMoveMask { dst, kind, val } => {
                    if *kind != VecKind::U8x16 {
                        return Err(format!("{kind:?} movemask requires x86-64 AVX2/AVX-512 target"));
                    }
                    let rv = read_fp_reg(a, *val, FP_SCRATCH_A);
                    a.cmlt_16b_zero(FP_SCRATCH_A, rv);
                    a.mov_imm64(SCRATCH_A, 0x8040_2010_0804_0201);
                    a.dup_2d_gpr(FP_SCRATCH_B, SCRATCH_A);
                    a.and_16b(FP_SCRATCH_A, FP_SCRATCH_A, FP_SCRATCH_B);
                    a.addp_16b(FP_SCRATCH_A, FP_SCRATCH_A, FP_SCRATCH_A);
                    a.addp_16b(FP_SCRATCH_A, FP_SCRATCH_A, FP_SCRATCH_A);
                    a.addp_16b(FP_SCRATCH_A, FP_SCRATCH_A, FP_SCRATCH_A);
                    let rd = dst_reg_for(*dst, SCRATCH_A);
                    a.umov_h0(rd, FP_SCRATCH_A);
                    commit_dst(a, *dst, rd);
                }
                SsaInst::VecAnyNonzero { kind, .. } => {
                    return Err(format!("{kind:?} any_nonzero requires x86-64 AVX2/AVX-512 target"));
                }
                SsaInst::Ctz64 { dst, val } => {
                    let rx = read_val_reg(a, *val, SCRATCH_A);
                    let rd = dst_reg_for(*dst, SCRATCH_A);
                    a.rbit_64(SCRATCH_B, rx);
                    a.clz_64(rd, SCRATCH_B);
                    commit_dst(a, *dst, rd);
                }
                SsaInst::CpuFeature { dst, .. } => {
                    let rd = dst_reg_for(*dst, SCRATCH_A);
                    a.mov_imm64(rd, 0);
                    commit_dst(a, *dst, rd);
                }
                SsaInst::Call { dst, callee, args, ret_ty } => {
                    // Cycle-safe parallel moves for GPR (x0..x13) and FP/NEON (v0..v7),
                    // with arbitrary overflow arguments passed on the 16-byte-aligned outgoing stack.
                    let mut reg_moves: Vec<(u32, u32)> = Vec::new();
                    let mut non_reg_loads: Vec<(u32, ValId)> = Vec::new();
                    let mut fp_moves: Vec<(u32, u32)> = Vec::new();
                    let mut fp_non_reg_loads: Vec<(u32, ValId, SsaTy)> = Vec::new();
                    let mut stack_args: Vec<(ValId, SsaTy, u32)> = Vec::new();
                    let mut stack_out_off = 0u32;
                    let mut g = 0u32;
                    let mut v = 0u32;
                    for &arg in args {
                        let aty = val_ty[arg.0 as usize];
                        if is_fp_or_v128(aty) {
                            if v < 8 {
                                match val_home[arg.0 as usize] {
                                    ValHome::FpReg(sr) => fp_moves.push((v, sr)),
                                    _ => fp_non_reg_loads.push((v, arg, aty)),
                                }
                            } else {
                                if aty == SsaTy::V128 {
                                    stack_out_off = (stack_out_off + 15) & !15;
                                }
                                stack_args.push((arg, aty, stack_out_off));
                                stack_out_off += if aty == SsaTy::V128 { 16 } else { 8 };
                            }
                            v += 1;
                        } else {
                            if g < 14 {
                                match val_home[arg.0 as usize] {
                                    ValHome::Reg(sr) => reg_moves.push((g, sr)),
                                    _ => non_reg_loads.push((g, arg)),
                                }
                            } else {
                                stack_args.push((arg, SsaTy::I64, stack_out_off));
                                stack_out_off += 8;
                            }
                            g += 1;
                        }
                    }
                    let stack_pad = stack_out_off.next_multiple_of(16);
                    if stack_pad > 0 {
                        sub_sp_large(a, stack_pad);
                        for &(arg, aty, out_off) in &stack_args {
                            if is_fp_or_v128(aty) {
                                read_fp_into_fp_base(a, arg, FP_SCRATCH_A, aty);
                                match aty {
                                    SsaTy::F32 => {
                                        if out_off < 16384 {
                                            a.str_s_imm(FP_SCRATCH_A, 31, out_off);
                                        } else {
                                            a.mov_imm64(SCRATCH_B, out_off as u64);
                                            a.mov_sp(SCRATCH_C, 31);
                                            a.add_reg(SCRATCH_C, SCRATCH_C, SCRATCH_B);
                                            a.str_s_imm(FP_SCRATCH_A, SCRATCH_C, 0);
                                        }
                                    }
                                    SsaTy::F64 => {
                                        if out_off < 32768 {
                                            a.str_d_imm(FP_SCRATCH_A, 31, out_off);
                                        } else {
                                            a.mov_imm64(SCRATCH_B, out_off as u64);
                                            a.mov_sp(SCRATCH_C, 31);
                                            a.add_reg(SCRATCH_C, SCRATCH_C, SCRATCH_B);
                                            a.str_d_imm(FP_SCRATCH_A, SCRATCH_C, 0);
                                        }
                                    }
                                    SsaTy::V128 => {
                                        if out_off < 65536 {
                                            a.str_q_imm(FP_SCRATCH_A, 31, out_off);
                                        } else {
                                            a.mov_imm64(SCRATCH_B, out_off as u64);
                                            a.mov_sp(SCRATCH_C, 31);
                                            a.add_reg(SCRATCH_C, SCRATCH_C, SCRATCH_B);
                                            a.str_q_imm(FP_SCRATCH_A, SCRATCH_C, 0);
                                        }
                                    }
                                    _ => unreachable!(),
                                }
                            } else {
                                read_val_into_fp_base(a, arg, SCRATCH_A);
                                if out_off < 32768 {
                                    a.str_u64(SCRATCH_A, 31, out_off);
                                } else {
                                    a.mov_imm64(SCRATCH_B, out_off as u64);
                                    a.mov_sp(SCRATCH_C, 31);
                                    a.add_reg(SCRATCH_C, SCRATCH_C, SCRATCH_B);
                                    a.str_u64(SCRATCH_A, SCRATCH_C, 0);
                                }
                            }
                        }
                    }
                    emit_parallel_fp_moves(a, &fp_moves, faults.naive_parallel_moves)?;
                    for (dst_v, arg, aty) in fp_non_reg_loads {
                        if stack_pad > 0 {
                            read_fp_into_fp_base(a, arg, dst_v, aty);
                        } else {
                            read_fp_into(a, arg, dst_v, aty);
                        }
                    }
                    emit_parallel_reg_moves(a, &reg_moves, faults.naive_parallel_moves)?;
                    for (dst_g, arg) in non_reg_loads {
                        if stack_pad > 0 {
                            read_val_into_fp_base(a, arg, dst_g);
                        } else {
                            read_val_into(a, arg, dst_g);
                        }
                    }
                    if let Some(&target) = fn_labels.get(callee) {
                        a.bl(target);
                    } else {
                        let c_name = rt.import_syms.get(callee).map(String::as_str).unwrap_or(callee.as_str());
                        let sym = format!("_{c_name}");
                        a.bl_import(&sym);
                    }
                    if stack_pad > 0 {
                        add_sp_large(a, stack_pad);
                    }
                    if let Some(d) = dst {
                        if is_fp_or_v128(*ret_ty) {
                            commit_fp_dst(a, *d, 0, *ret_ty);
                        } else {
                            commit_dst(a, *d, 0);
                        }
                    }
                }
                SsaInst::CallIndirect { dst, fn_ptr, args, ret_ty } => {
                    let mut reg_moves: Vec<(u32, u32)> = Vec::new();
                    let mut non_reg_loads: Vec<(u32, ValId)> = Vec::new();
                    let mut fp_moves: Vec<(u32, u32)> = Vec::new();
                    let mut fp_non_reg_loads: Vec<(u32, ValId, SsaTy)> = Vec::new();
                    let mut stack_args: Vec<(ValId, SsaTy, u32)> = Vec::new();
                    let mut stack_out_off = 0u32;
                    let mut g = 0u32;
                    let mut v = 0u32;
                    for &arg in args {
                        let aty = val_ty[arg.0 as usize];
                        if is_fp_or_v128(aty) {
                            if v < 8 {
                                match val_home[arg.0 as usize] {
                                    ValHome::FpReg(sr) => fp_moves.push((v, sr)),
                                    _ => fp_non_reg_loads.push((v, arg, aty)),
                                }
                            } else {
                                if aty == SsaTy::V128 {
                                    stack_out_off = (stack_out_off + 15) & !15;
                                }
                                stack_args.push((arg, aty, stack_out_off));
                                stack_out_off += if aty == SsaTy::V128 { 16 } else { 8 };
                            }
                            v += 1;
                        } else {
                            if g < 14 {
                                match val_home[arg.0 as usize] {
                                    ValHome::Reg(sr) => reg_moves.push((g, sr)),
                                    _ => non_reg_loads.push((g, arg)),
                                }
                            } else {
                                stack_args.push((arg, SsaTy::I64, stack_out_off));
                                stack_out_off += 8;
                            }
                            g += 1;
                        }
                    }
                    // Route `fn_ptr` into IP0 (`x16`) inside the parallel move schedule so `x0..x13` never clobber it!
                    match val_home[fn_ptr.0 as usize] {
                        ValHome::Reg(sr) => reg_moves.push((16, sr)),
                        _ => non_reg_loads.push((16, *fn_ptr)),
                    }
                    let stack_pad = stack_out_off.next_multiple_of(16);
                    if stack_pad > 0 {
                        sub_sp_large(a, stack_pad);
                        for &(arg, aty, out_off) in &stack_args {
                            if is_fp_or_v128(aty) {
                                read_fp_into_fp_base(a, arg, FP_SCRATCH_A, aty);
                                match aty {
                                    SsaTy::F32 => {
                                        if out_off < 16384 {
                                            a.str_s_imm(FP_SCRATCH_A, 31, out_off);
                                        } else {
                                            a.mov_imm64(SCRATCH_B, out_off as u64);
                                            a.mov_sp(SCRATCH_C, 31);
                                            a.add_reg(SCRATCH_C, SCRATCH_C, SCRATCH_B);
                                            a.str_s_imm(FP_SCRATCH_A, SCRATCH_C, 0);
                                        }
                                    }
                                    SsaTy::F64 => {
                                        if out_off < 32768 {
                                            a.str_d_imm(FP_SCRATCH_A, 31, out_off);
                                        } else {
                                            a.mov_imm64(SCRATCH_B, out_off as u64);
                                            a.mov_sp(SCRATCH_C, 31);
                                            a.add_reg(SCRATCH_C, SCRATCH_C, SCRATCH_B);
                                            a.str_d_imm(FP_SCRATCH_A, SCRATCH_C, 0);
                                        }
                                    }
                                    SsaTy::V128 => {
                                        if out_off < 65536 {
                                            a.str_q_imm(FP_SCRATCH_A, 31, out_off);
                                        } else {
                                            a.mov_imm64(SCRATCH_B, out_off as u64);
                                            a.mov_sp(SCRATCH_C, 31);
                                            a.add_reg(SCRATCH_C, SCRATCH_C, SCRATCH_B);
                                            a.str_q_imm(FP_SCRATCH_A, SCRATCH_C, 0);
                                        }
                                    }
                                    _ => unreachable!(),
                                }
                            } else {
                                read_val_into_fp_base(a, arg, SCRATCH_A);
                                if out_off < 32768 {
                                    a.str_u64(SCRATCH_A, 31, out_off);
                                } else {
                                    a.mov_imm64(SCRATCH_B, out_off as u64);
                                    a.mov_sp(SCRATCH_C, 31);
                                    a.add_reg(SCRATCH_C, SCRATCH_C, SCRATCH_B);
                                    a.str_u64(SCRATCH_A, SCRATCH_C, 0);
                                }
                            }
                        }
                    }
                    emit_parallel_fp_moves(a, &fp_moves, faults.naive_parallel_moves)?;
                    for (dst_v, arg, aty) in fp_non_reg_loads {
                        if stack_pad > 0 {
                            read_fp_into_fp_base(a, arg, dst_v, aty);
                        } else {
                            read_fp_into(a, arg, dst_v, aty);
                        }
                    }
                    emit_parallel_reg_moves(a, &reg_moves, faults.naive_parallel_moves)?;
                    for (dst_g, arg) in non_reg_loads {
                        if stack_pad > 0 {
                            read_val_into_fp_base(a, arg, dst_g);
                        } else {
                            read_val_into(a, arg, dst_g);
                        }
                    }
                    a.blr(16);
                    if stack_pad > 0 {
                        add_sp_large(a, stack_pad);
                    }
                    if let Some(d) = dst {
                        if is_fp_or_v128(*ret_ty) {
                            commit_fp_dst(a, *d, 0, *ret_ty);
                        } else {
                            commit_dst(a, *d, 0);
                        }
                    }
                }
                SsaInst::FnAddr { dst, callee } => {
                    let rd = dst_reg_for(*dst, SCRATCH_A);
                    if let Some(&target) = fn_labels.get(callee) {
                        a.load_label_addr(rd, target);
                    } else {
                        let c_name = rt.import_syms.get(callee).map(String::as_str).unwrap_or(callee.as_str());
                        let sym = format!("_{c_name}");
                        a.load_import_addr(rd, &sym);
                    }
                    commit_dst(a, *dst, rd);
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
                    // 1. Save struct return pointer across call in dedicated frame slot `[x29 + c_ret_ptr_off]`
                    if let Some(rp) = ret_ptr {
                        let roff = c_ret_ptr_off.expect("c_ret_ptr_off reserved");
                        read_val_into_fp_base(a, *rp, SCRATCH_A);
                        a.str_u64(SCRATCH_A, 29, roff);
                    }
                    // 2. Classify all AAPCS64 arguments
                    let mut fp_reg_moves: Vec<(u32, u32)> = Vec::new();
                    let mut fp_non_reg: Vec<(u32, ValId, SsaTy)> = Vec::new();
                    let mut hfa_loads: Vec<(u32, ValId, bool, u8)> = Vec::new();
                    let mut gpr_reg_moves: Vec<(u32, u32)> = Vec::new();
                    let mut gpr_non_reg: Vec<(u32, ValId)> = Vec::new();
                    let mut small_struct_loads: Vec<(u32, ValId, u32)> = Vec::new();
                    enum Arm64StackArg {
                        ScalarGpr(ValId, u8, u32),    // (val, store_size_bytes, sp_off)
                        ScalarFp(ValId, SsaTy, u32),  // (val, ty, sp_off)
                        HfaF32Words(ValId, u32, u32), // (ptr_val, count_f32s, sp_off)
                        StructBytes(ValId, u32, u32), // (ptr_val, nwords_8b, sp_off)
                    }
                    let mut stack_args: Vec<Arm64StackArg> = Vec::new();
                    let mut g = 0u32;
                    let mut v = 0u32;
                    let mut stack_out_off = 0u32;

                    for (&arg, abi) in args.iter().zip(arg_abis.iter()) {
                        match abi {
                            CAbiArg::Scalar(aty, _) if is_fp_or_v128(*aty) => {
                                if v < 8 {
                                    match val_home[arg.0 as usize] {
                                        ValHome::FpReg(sr) => fp_reg_moves.push((v, sr)),
                                        _ => fp_non_reg.push((v, arg, *aty)),
                                    }
                                    v += 1;
                                } else {
                                    let (al, sz_bytes) = arm64_c_abi_stack_slot(abi, is_darwin_arm64);
                                    stack_out_off = align_up_u32(stack_out_off, al);
                                    stack_args.push(Arm64StackArg::ScalarFp(arg, *aty, stack_out_off));
                                    stack_out_off += sz_bytes;
                                }
                            }
                            CAbiArg::Scalar(_, sz) => {
                                if g < 8 {
                                    match val_home[arg.0 as usize] {
                                        ValHome::Reg(sr) => gpr_reg_moves.push((g, sr)),
                                        _ => gpr_non_reg.push((g, arg)),
                                    }
                                    g += 1;
                                } else {
                                    let (al, sz_bytes) = arm64_c_abi_stack_slot(abi, is_darwin_arm64);
                                    stack_out_off = align_up_u32(stack_out_off, al);
                                    let store_sz = if is_darwin_arm64 { (*sz).clamp(1, 8) } else { 8 };
                                    stack_args.push(Arm64StackArg::ScalarGpr(arg, store_sz, stack_out_off));
                                    stack_out_off += sz_bytes;
                                }
                            }
                            CAbiArg::Struct(st) => {
                                if let Some((is_f64, count)) = st.hfa {
                                    let cnt = count as u32;
                                    if v + cnt <= 8 {
                                        hfa_loads.push((v, arg, is_f64, count));
                                        v += cnt;
                                    } else {
                                        v = 8;
                                        let (al, sz_bytes) = arm64_c_abi_stack_slot(abi, is_darwin_arm64);
                                        stack_out_off = align_up_u32(stack_out_off, al);
                                        if is_darwin_arm64 && !is_f64 {
                                            stack_args.push(Arm64StackArg::HfaF32Words(
                                                arg,
                                                cnt,
                                                stack_out_off,
                                            ));
                                        } else {
                                            let nwords = st.c_size.div_ceil(8).max(1);
                                            stack_args.push(Arm64StackArg::StructBytes(
                                                arg,
                                                nwords,
                                                stack_out_off,
                                            ));
                                        }
                                        stack_out_off += sz_bytes;
                                    }
                                } else if st.c_size <= 16 {
                                    let nwords = st.c_size.div_ceil(8).max(1);
                                    if g + nwords <= 8 {
                                        small_struct_loads.push((g, arg, nwords));
                                        g += nwords;
                                    } else {
                                        g = 8;
                                        let (al, sz_bytes) = arm64_c_abi_stack_slot(abi, is_darwin_arm64);
                                        stack_out_off = align_up_u32(stack_out_off, al);
                                        stack_args.push(Arm64StackArg::StructBytes(
                                            arg,
                                            nwords,
                                            stack_out_off,
                                        ));
                                        stack_out_off += sz_bytes;
                                    }
                                } else {
                                    // >16B non-HFA struct: pass pointer to caller's copy in next GPR or stack
                                    if g < 8 {
                                        match val_home[arg.0 as usize] {
                                            ValHome::Reg(sr) => gpr_reg_moves.push((g, sr)),
                                            _ => gpr_non_reg.push((g, arg)),
                                        }
                                        g += 1;
                                    } else {
                                        stack_out_off = align_up_u32(stack_out_off, 8);
                                        stack_args.push(Arm64StackArg::ScalarGpr(arg, 8, stack_out_off));
                                        stack_out_off += 8;
                                    }
                                }
                            }
                        }
                    }

                    // 3. Allocate outgoing stack space (stack overflow args + 8B-aligned staging area for small structs)
                    let staging_base = align_up_u32(stack_out_off, 8);
                    let staging_words: u32 = small_struct_loads.iter().map(|(_, _, nw)| *nw).sum();
                    let total_sub = (staging_base + staging_words * 8 + 15) & !15;
                    if total_sub > 0 {
                        sub_sp_large(a, total_sub);
                        for sa in &stack_args {
                            match sa {
                                Arm64StackArg::ScalarGpr(arg, store_sz, off) => {
                                    read_val_into_fp_base(a, *arg, SCRATCH_A);
                                    emit_store_sp_int(a, SCRATCH_A, *off, *store_sz);
                                }
                                Arm64StackArg::ScalarFp(arg, ty, off) => {
                                    read_fp_into_fp_base(a, *arg, FP_SCRATCH_A, *ty);
                                    emit_store_sp_fp(a, FP_SCRATCH_A, *off, *ty);
                                }
                                Arm64StackArg::HfaF32Words(arg_ptr, cnt, off) => {
                                    read_val_into_fp_base(a, *arg_ptr, SCRATCH_A);
                                    for k in 0..*cnt {
                                        a.ldr_u32(SCRATCH_B, SCRATCH_A, k * 4);
                                        emit_store_sp_int(a, SCRATCH_B, *off + k * 4, 4);
                                    }
                                }
                                Arm64StackArg::StructBytes(arg_ptr, nwords, off) => {
                                    read_val_into_fp_base(a, *arg_ptr, SCRATCH_A);
                                    for k in 0..*nwords {
                                        a.ldr_u64(SCRATCH_B, SCRATCH_A, k * 8);
                                        emit_store_sp_int(a, SCRATCH_B, *off + k * 8, 8);
                                    }
                                }
                            }
                        }
                        let mut cur_stage = staging_base;
                        for &(_, arg_ptr, nwords) in &small_struct_loads {
                            read_val_into_fp_base(a, arg_ptr, SCRATCH_A);
                            for k in 0..nwords {
                                a.ldr_u64(SCRATCH_B, SCRATCH_A, k * 8);
                                emit_store_sp_int(a, SCRATCH_B, cur_stage + k * 8, 8);
                            }
                            cur_stage += nwords * 8;
                        }
                    }

                    // 4. Scalar FP args into `v0..v7`
                    emit_parallel_fp_moves(a, &fp_reg_moves, faults.naive_parallel_moves)?;
                    for (dst_v, arg, aty) in fp_non_reg {
                        read_fp_into_fp_base(a, arg, dst_v, aty);
                    }

                    // 5. HFA struct args into `d_i..` / `s_i..` (arg pointers in GPRs/x29 untouched by step 4!)
                    for &(v_start, arg_ptr, is_f64, count) in &hfa_loads {
                        read_val_into_fp_base(a, arg_ptr, SCRATCH_A);
                        for k in 0..(count as u32) {
                            if is_f64 {
                                a.ldr_d_imm(v_start + k, SCRATCH_A, k * 8);
                            } else {
                                a.ldr_s_imm(v_start + k, SCRATCH_A, k * 4);
                            }
                        }
                    }

                    // 6. Add indirect result pointer `x8` (AAPCS64 non-HFA >16B sret) and `x16` (`fn_ptr`)
                    if let CAbiArg::Struct(st) = ret_abi {
                        if st.hfa.is_none() && st.c_size > 16 {
                            let rp = ret_ptr.expect("sret ret_ptr");
                            match val_home[rp.0 as usize] {
                                ValHome::Reg(sr) => gpr_reg_moves.push((8, sr)),
                                _ => gpr_non_reg.push((8, rp)),
                            }
                        }
                    }
                    if let Some(fp) = fn_ptr_opt {
                        match val_home[fp.0 as usize] {
                            ValHome::Reg(sr) => gpr_reg_moves.push((16, sr)),
                            _ => gpr_non_reg.push((16, fp)),
                        }
                    }

                    // 7. Scalar GPR args + `x8` + `x16`
                    emit_parallel_reg_moves(a, &gpr_reg_moves, faults.naive_parallel_moves)?;
                    for (dst_g, arg) in gpr_non_reg {
                        read_val_into_fp_base(a, arg, dst_g);
                    }

                    // 8. Load staged small-struct GPR words into their disjoint target `x_g` registers
                    {
                        let mut cur_stage = staging_base;
                        for &(g_start, _, nwords) in &small_struct_loads {
                            for k in 0..nwords {
                                a.ldr_u64(g_start + k, 31, cur_stage + k * 8);
                            }
                            cur_stage += nwords * 8;
                        }
                    }

                    // 9. Call!
                    if let Some(callee) = callee_opt {
                        if let Some(&target) = fn_labels.get(callee) {
                            a.bl(target);
                        } else {
                            let c_name = rt.import_syms.get(callee).map(String::as_str).unwrap_or(callee);
                            let sym = format!("_{c_name}");
                            a.bl_import(&sym);
                        }
                    } else {
                        a.blr(16);
                    }

                    // 10. Restore outgoing stack space
                    if total_sub > 0 {
                        add_sp_large(a, total_sub);
                    }

                    // 11. Unpack return value (scalar or C-ABI struct)
                    match ret_abi {
                        CAbiArg::Scalar(ret_ty, _) => {
                            if let Some(d) = dst {
                                if is_fp_or_v128(*ret_ty) {
                                    commit_fp_dst(a, *d, 0, *ret_ty);
                                } else {
                                    commit_dst(a, *d, 0);
                                }
                            }
                        }
                        CAbiArg::Struct(st) => {
                            if let Some((is_f64, count)) = st.hfa {
                                let roff = c_ret_ptr_off.expect("c_ret_ptr_off");
                                a.ldr_u64(SCRATCH_A, 29, roff);
                                for k in 0..(count as u32) {
                                    if is_f64 {
                                        a.str_d_imm(k, SCRATCH_A, k * 8);
                                    } else {
                                        a.str_s_imm(k, SCRATCH_A, k * 4);
                                    }
                                }
                            } else if st.c_size <= 16 {
                                let roff = c_ret_ptr_off.expect("c_ret_ptr_off");
                                a.ldr_u64(SCRATCH_A, 29, roff);
                                a.str_u64(0, SCRATCH_A, 0);
                                if st.c_size > 8 {
                                    a.str_u64(1, SCRATCH_A, 8);
                                }
                            }
                            // Else (>16B non-HFA): callee already wrote directly to [x8] == [ret_ptr]
                        }
                    }
                }
                SsaInst::TargetOs { dst } => {
                    let rd = dst_reg_for(*dst, SCRATCH_A);
                    a.mov_imm64(rd, if a.linux { 2 } else { 1 });
                    commit_dst(a, *dst, rd);
                }
            }
            let delta_i = a.code.len().saturating_sub(before_w);
            let remat_n = cur_const_remat.get();
            let spill_n = cur_spills.get();
            let st = &mut blk_stats[bi];
            st.insts += delta_i;
            st.bytes += delta_i * 4;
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
                    bytes: delta_i * 4,
                    has_const_remat: remat_n > 0,
                    has_spill: spill_n > 0,
                    has_call,
                    has_check: inst_is_check,
                });
            }
        }

        // Emit Terminator (with compare+branch fusion and fallthrough elimination)
        let term_before_w = a.code.len();
        cur_const_remat.set(0);
        cur_const_vals.borrow_mut().clear();
        cur_spills.set(0);
        let next_bb = bi + 1;
        match &blk.term {
            Terminator::Jump { target, .. } => {
                if target.0 as usize != next_bb {
                    a.b(bb_labels[target.0 as usize]);
                }
            }
            Terminator::Branch { cond, then_bb, else_bb, .. } => {
                if let Some((op, ty, lhs, rhs)) = fused_branch_fcmp[bi] {
                    let rn = read_fp_reg(a, lhs, FP_SCRATCH_A);
                    let rm = read_fp_reg(a, rhs, FP_SCRATCH_B);
                    match ty {
                        SsaTy::F32 => a.fcmp_s(rn, rm),
                        SsaTy::F64 => a.fcmp_d(rn, rm),
                        _ => return Err(format!("unsupported fused FCmp type {ty:?}")),
                    }
                    let cc = fcmp_op_to_cond(op);
                    if else_bb.0 as usize == next_bb {
                        a.b_cond(cc, bb_labels[then_bb.0 as usize]);
                    } else if then_bb.0 as usize == next_bb {
                        a.b_cond(invert_cond(cc), bb_labels[else_bb.0 as usize]);
                    } else {
                        a.b_cond(cc, bb_labels[then_bb.0 as usize]);
                        a.b(bb_labels[else_bb.0 as usize]);
                    }
                } else if let Some((x_v, bit, is_zero)) = fused_branch_tbz[bi] {
                    let rx = read_val_reg(a, x_v, SCRATCH_A);
                    if else_bb.0 as usize == next_bb {
                        if is_zero {
                            a.tbz(rx, bit, bb_labels[then_bb.0 as usize]);
                        } else {
                            a.tbnz(rx, bit, bb_labels[then_bb.0 as usize]);
                        }
                    } else if then_bb.0 as usize == next_bb {
                        if is_zero {
                            a.tbnz(rx, bit, bb_labels[else_bb.0 as usize]);
                        } else {
                            a.tbz(rx, bit, bb_labels[else_bb.0 as usize]);
                        }
                    } else {
                        if is_zero {
                            a.tbz(rx, bit, bb_labels[then_bb.0 as usize]);
                        } else {
                            a.tbnz(rx, bit, bb_labels[then_bb.0 as usize]);
                        }
                        a.b(bb_labels[else_bb.0 as usize]);
                    }
                } else if let Some((op, lhs, rhs)) = fused_branch_cmp[bi] {
                    let cc = cmp_op_to_cond(op).unwrap();
                    let rc = val_const[rhs.0 as usize];
                    // Fast path: `x == 0` / `x != 0` -> `cbz` / `cbnz`!
                    if rc == Some(0) && matches!(op, SsaBinOp::Eq | SsaBinOp::Ne) {
                        let rn = read_val_reg(a, lhs, SCRATCH_A);
                        let is_eq = op == SsaBinOp::Eq;
                        if else_bb.0 as usize == next_bb {
                            if is_eq {
                                a.cbz(rn, bb_labels[then_bb.0 as usize]);
                            } else {
                                a.cbnz(rn, bb_labels[then_bb.0 as usize]);
                            }
                        } else if then_bb.0 as usize == next_bb {
                            if is_eq {
                                a.cbnz(rn, bb_labels[else_bb.0 as usize]);
                            } else {
                                a.cbz(rn, bb_labels[else_bb.0 as usize]);
                            }
                        } else {
                            if is_eq {
                                a.cbz(rn, bb_labels[then_bb.0 as usize]);
                            } else {
                                a.cbnz(rn, bb_labels[then_bb.0 as usize]);
                            }
                            a.b(bb_labels[else_bb.0 as usize]);
                        }
                    } else {
                        if let Some(k) = rc.filter(|&k| k < 4096) {
                            let rn = read_val_reg(a, lhs, SCRATCH_A);
                            a.cmp_imm(rn, k as u32);
                        } else {
                            let rn = read_val_reg(a, lhs, SCRATCH_A);
                            let rm = read_val_reg(a, rhs, SCRATCH_B);
                            a.cmp_reg(rn, rm);
                        }
                        if else_bb.0 as usize == next_bb {
                            a.b_cond(cc, bb_labels[then_bb.0 as usize]);
                        } else if then_bb.0 as usize == next_bb {
                            a.b_cond(invert_cond(cc), bb_labels[else_bb.0 as usize]);
                        } else {
                            a.b_cond(cc, bb_labels[then_bb.0 as usize]);
                            a.b(bb_labels[else_bb.0 as usize]);
                        }
                    }
                } else if let Some(c) = val_const[cond.0 as usize] {
                    let target_i = if c != 0 { then_bb.0 as usize } else { else_bb.0 as usize };
                    if target_i != next_bb {
                        a.b(bb_labels[target_i]);
                    }
                } else {
                    let rc = read_val_reg(a, *cond, SCRATCH_A);
                    if else_bb.0 as usize == next_bb {
                        a.cbnz(rc, bb_labels[then_bb.0 as usize]);
                    } else if then_bb.0 as usize == next_bb {
                        a.cbz(rc, bb_labels[else_bb.0 as usize]);
                    } else {
                        a.cbnz(rc, bb_labels[then_bb.0 as usize]);
                        a.b(bb_labels[else_bb.0 as usize]);
                    }
                }
            }
            Terminator::Return(opt) => {
                if let Some(cabi) = &f.c_abi {
                    if let CAbiArg::Struct(st) = &cabi.ret {
                        if let Some(buf_off) = c_abi_ret_buf_off {
                            a.mov_sp(SCRATCH_A, 31);
                            if buf_off < 4096 {
                                a.add_imm(SCRATCH_A, SCRATCH_A, buf_off);
                            } else {
                                a.mov_imm64(SCRATCH_B, buf_off as u64);
                                a.add_reg(SCRATCH_A, SCRATCH_A, SCRATCH_B);
                            }
                            if let Some((is_f64, count)) = st.hfa {
                                for k in 0..(count as u32) {
                                    if is_f64 {
                                        a.ldr_d_imm(k, SCRATCH_A, k * 8);
                                    } else {
                                        a.ldr_s_imm(k, SCRATCH_A, k * 4);
                                    }
                                }
                            } else if st.c_size <= 16 {
                                a.ldr_u64(0, SCRATCH_A, 0);
                                if st.c_size > 8 {
                                    a.ldr_u64(1, SCRATCH_A, 8);
                                }
                            }
                        }
                    } else if let Some(v) = opt {
                        let ty = val_ty[v.0 as usize];
                        if is_fp_or_v128(ty) {
                            read_fp_into(a, *v, 0, ty);
                        } else {
                            read_val_into(a, *v, 0);
                        }
                    }
                } else if let Some(v) = opt {
                    let ty = val_ty[v.0 as usize];
                    if is_fp_or_v128(ty) {
                        read_fp_into(a, *v, 0, ty);
                    } else {
                        read_val_into(a, *v, 0);
                    }
                }
                if !frameless {
                    for &(r1, r2, off) in callee_fp_pairs.iter().rev() {
                        if r2 != 31 {
                            a.ldp_d_off(r1, r2, 31, off as i32);
                        } else {
                            a.ldr_d_imm(r1, 31, off);
                        }
                    }
                    for &(r1, r2, off) in callee_pairs.iter().rev() {
                        if r2 != 31 {
                            a.ldp_off(r1, r2, 31, off as i32);
                        } else {
                            a.ldr_u64(r1, 31, off);
                        }
                    }
                    a.ldp_off(29, 30, 31, 0);
                    add_sp_large(a, frame_size);
                }
                a.ret();
            }
        }
        let term_delta = a.code.len().saturating_sub(term_before_w);
        let term_remat = cur_const_remat.get();
        let term_spills = cur_spills.get();
        let term_span = opt_rep
            .and_then(|r| {
                blk.term
                    .uses()
                    .into_iter()
                    .find_map(|u| r.val_spans.get(&u.0).copied())
            })
            .unwrap_or(last_blk_span);
        let st = &mut blk_stats[bi];
        st.insts += term_delta;
        st.bytes += term_delta * 4;
        st.spills += term_spills;
        st.const_remat += term_remat;
        if term_remat > 0 {
            st.const_remat_vals.extend(cur_const_vals.borrow().iter().copied());
        }
        if term_delta > 0 || term_remat > 0 || term_spills > 0 {
            st.span_entries.push(flint_ir::LoopLineCost {
                span_start: term_span,
                insts: term_delta,
                bytes: term_delta * 4,
                has_const_remat: term_remat > 0,
                has_spill: term_spills > 0,
                has_call: false,
                has_check: false,
            });
        }
    }

    // 8. Build per-loop codegen & live-register-pressure diagnostics
    let nat_loops = flint_ir::detect_natural_loops(f);
    let mut slot_name_cache: Vec<String> = (0..n_slots)
        .map(|si| {
            opt_rep
                .and_then(|r| r.slot_names.get(&(si as u32)).cloned())
                .unwrap_or_default()
        })
        .collect();
    if let Some(r) = opt_rep {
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
                        let nm = opt_rep
                            .and_then(|r| r.val_hints.get(&u.0).cloned())
                            .unwrap_or_else(|| format!("v{}", u.0));
                        if seen_spilled.insert(nm.clone()) {
                            spilled_set.push(nm);
                        }
                    }
                }
                if let Some((d, _)) = inst.dst() {
                    if needs_stack_val[d.0 as usize] {
                        let nm = opt_rep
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
        } else {
            21
        };

        // Live-across-loop GPR slots (`live_in[header]`)
        let hdr_off = lp.header * words;
        for si in 0..n_slots {
            if is_fp_or_v128(f.slots[si]) || slot_weights[si] == 0 {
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
                    if !is_fp_or_v128(f.slots[si]) {
                        active_slots_in_blk.push((si, s, e));
                    }
                    if slot_stack_off[si].is_some()
                        && seen_slot_spilled.insert(slot_name_cache[si].clone())
                    {
                        body_spilled_slots.push(slot_name_cache[si].clone());
                    }
                }
            }
            // Active non-aliased intra-block GPR temps in `bi`
            let mut active_vals_in_blk: Vec<(usize, usize)> = Vec::new();
            for (ii, inst) in f.blocks[bi].insts.iter().enumerate() {
                if skip_inst[bi][ii] {
                    continue;
                }
                if let Some((d, ty)) = inst.dst() {
                    let di = d.0 as usize;
                    if !is_fp_or_v128(ty)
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

    let code_bytes = a.predicted_text_size().saturating_sub(start_code_bytes);
    Ok(FnCodegenReport {
        frame_bytes: frame_size,
        frameless,
        is_leaf,
        callee_saved_regs: used_callee_saved,
        spilled_slots,
        spilled_vals,
        code_bytes,
        spilled_details,
        pc_span_map,
        loops,
    })
}

