//! Low-level x86-64 vector/compare/store/call-marshaling codegen helpers.

use super::*;

// ---- Low-level Codegen Helpers ----

pub(super) fn vec_elem_scale_log2(kind: VecKind) -> u8 {
    match kind {
        VecKind::F32x4 | VecKind::F32x8 | VecKind::F32x16 => 2, // 4 bytes
        VecKind::F64x2 | VecKind::F64x4 | VecKind::F64x8 => 3,  // 8 bytes
        VecKind::I16x8 => 1,                                    // 2 bytes
        VecKind::U8x16 | VecKind::U8x32 | VecKind::U8x64 => 0,  // 1 byte
    }
}

pub(super) fn load_vec_rbp(a: &mut X64Asm, dst: u8, disp: i32, ty: SsaTy) {
    match ty {
        SsaTy::F32 => a.movss_x_m(dst, RBP, disp),
        SsaTy::F64 => a.movsd_x_m(dst, RBP, disp),
        SsaTy::V128 => a.load_xmm_rbp(dst, disp),
        SsaTy::V256 => a.vmovups_y_m(dst, RBP, disp),
        SsaTy::V512 => a.vmovups_z_m(dst, RBP, disp),
        _ => unreachable!("non-vector type in load_vec_rbp"),
    }
}

pub(super) fn store_vec_rbp(a: &mut X64Asm, disp: i32, src: u8, ty: SsaTy) {
    match ty {
        SsaTy::F32 => a.movss_m_x(RBP, disp, src),
        SsaTy::F64 => a.movsd_m_x(RBP, disp, src),
        SsaTy::V128 => a.store_xmm_rbp(disp, src),
        SsaTy::V256 => a.vmovups_m_y(RBP, disp, src),
        SsaTy::V512 => a.vmovups_m_z(RBP, disp, src),
        _ => unreachable!("non-vector type in store_vec_rbp"),
    }
}

pub(super) fn move_vec_reg(a: &mut X64Asm, dst: u8, src: u8, ty: SsaTy) {
    if dst == src {
        return;
    }
    match ty {
        SsaTy::F32 => a.movss_x_x(dst, src),
        SsaTy::F64 => a.movsd_x_x(dst, src),
        SsaTy::V128 => a.movaps_x_x(dst, src),
        SsaTy::V256 => a.vmovups_y_y(dst, src),
        SsaTy::V512 => a.vmovups_z_z(dst, src),
        _ => unreachable!("non-vector type in move_vec_reg"),
    }
}

pub(super) fn move_scalar_fp(a: &mut X64Asm, dst: u8, src: u8, ty: SsaTy) {
    if dst == src {
        return;
    }
    if ty == SsaTy::F32 {
        a.movss_x_x(dst, src);
    } else {
        a.movsd_x_x(dst, src);
    }
}

/// Exact `(l0 + l1) + (l2 + l3)` horizontal sum of `f32x4` in `x` (leaves scalar result in `x[0]`).
pub(super) fn emit_f32x4_hsum(a: &mut X64Asm, x: u8, tmp: u8) {
    a.movaps_x_x(tmp, x);
    a.shufps(tmp, x, 0xB1); // [l1, l0, l3, l2]
    a.addps(x, tmp);        // [l0+l1, l1+l0, l2+l3, l3+l2]
    a.movhlps(tmp, x);      // [l2+l3, l3+l2, ?, ?]
    a.addss(x, tmp);        // (l0+l1) + (l2+l3)
}

pub(super) fn emit_int_cmp(
    a: &mut X64Asm,
    lhs: ValId,
    rhs: ValId,
    val_home: &[ValHome],
    val_const: &[Option<u64>],
    read_gpr_reg: &impl Fn(&mut X64Asm, ValId, u8) -> u8,
) {
    let lh = val_home[lhs.0 as usize];
    let rh = val_home[rhs.0 as usize];
    // Memory-operand folding: `cmp [rbp+disp], imm32`, `cmp [rbp+disp], reg`, `cmp reg, [rbp+disp]`
    if let ValHome::Stack(disp) = lh {
        if let Some(k) = val_const[rhs.0 as usize].and_then(|v| i32::try_from(v).ok()) {
            a.cmp_rbp64_imm32(disp, k);
            return;
        }
        if let ValHome::Reg(rr) = rh {
            a.cmp_rbp64_r(disp, rr);
            return;
        }
    }
    if let (ValHome::Reg(rl), ValHome::Stack(disp)) = (lh, rh) {
        a.cmp_r_rbp64(rl, disp);
        return;
    }
    let rl = read_gpr_reg(a, lhs, SCRATCH_A);
    if let Some(0) = val_const[rhs.0 as usize] {
        a.test_reg(rl, rl);
    } else if let Some(k) = val_const[rhs.0 as usize].and_then(|v| i32::try_from(v).ok()) {
        a.cmp_imm32(rl, k);
    } else {
        let rr = read_gpr_reg(a, rhs, SCRATCH_B);
        a.cmp_reg(rl, rr);
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_gpr_mem_store(
    a: &mut X64Asm,
    ptr: ValId,
    idx: ValId,
    val: ValId,
    scale_log2: u8,
    val_home: &[ValHome],
    val_const: &[Option<u64>],
    read_gpr_reg: &impl Fn(&mut X64Asm, ValId, u8) -> u8,
) {
    let elem_bytes = 1u64 << scale_log2;
    let rp = read_gpr_reg(a, ptr, SCRATCH_A);
    if let Some(d) = val_const[idx.0 as usize]
        .and_then(|k| k.checked_mul(elem_bytes))
        .and_then(|k| i32::try_from(k).ok())
    {
        let rv = read_gpr_reg(a, val, SCRATCH_B);
        match scale_log2 {
            0 => a.store_mem8(rp, d, rv),
            1 => a.store_mem16(rp, d, rv),
            2 => a.store_mem32(rp, d, rv),
            _ => a.store_mem64(rp, d, rv),
        }
        return;
    }
    let ri = read_gpr_reg(a, idx, SCRATCH_B);
    if let ValHome::Reg(rv) = val_home[val.0 as usize] {
        match scale_log2 {
            0 => a.store_u8_sib(rp, ri, rv),
            1 => a.store_u16_sib(rp, ri, rv),
            2 => a.store_u32_sib(rp, ri, rv),
            _ => a.store_u64_sib(rp, ri, rv),
        }
    } else {
        // Compute effective address into SCRATCH_A to free SCRATCH_B for `val`!
        a.lea_scaled(SCRATCH_A, rp, ri, scale_log2);
        let rv = read_gpr_reg(a, val, SCRATCH_B);
        match scale_log2 {
            0 => a.store_mem8(SCRATCH_A, 0, rv),
            1 => a.store_mem16(SCRATCH_A, 0, rv),
            2 => a.store_mem32(SCRATCH_A, 0, rv),
            _ => a.store_mem64(SCRATCH_A, 0, rv),
        }
    }
}

/// Where a C function with integer arguments only looks for them.
pub(super) fn c_arg_gprs(a: &X64Asm) -> &'static [u8] {
    if a.windows { &win_abi::WIN_ARG_GPRS } else { &ARG_GPRS }
}

/// Call a function of the C library.
pub(super) fn call_libc(a: &mut X64Asm, sym: &str) {
    if a.windows {
        a.call_import(&format!("{}!{sym}", crate::win_libs::CRT));
    } else {
        a.call_import(sym);
    }
}

pub(super) fn marshal_gpr_call_args(
    a: &mut X64Asm,
    arg_gprs: &[u8],
    args: &[ValId],
    val_home: &[ValHome],
    const_reg: &BTreeMap<u64, u8>,
) -> Result<(), String> {
    let mut reg_moves: Vec<(u8, u8)> = Vec::new();
    let mut non_reg: Vec<(u8, ValId)> = Vec::new();
    for (gi, &arg) in args.iter().enumerate() {
        let dst_g = arg_gprs[gi];
        match val_home[arg.0 as usize] {
            ValHome::Reg(sr) => reg_moves.push((dst_g, sr)),
            ValHome::Imm(c) if const_reg.contains_key(&c) => {
                reg_moves.push((dst_g, const_reg[&c]));
            }
            _ => non_reg.push((dst_g, arg)),
        }
    }
    emit_parallel_gpr_moves(a, &reg_moves)?;
    for (dst_g, arg) in non_reg {
        match val_home[arg.0 as usize] {
            ValHome::Imm(c) => {
                if let Some(&hr) = const_reg.get(&c) {
                    a.mov_reg(dst_g, hr);
                } else {
                    a.mov_imm64(dst_g, c);
                }
            }
            ValHome::Stack(disp) => a.load_rbp64(dst_g, disp),
            ValHome::Reg(r) => a.mov_reg(dst_g, r),
            ValHome::FReg(_) | ValHome::SlotStack(_) => {}
        }
    }
    Ok(())
}

// ---- Native Linux x86-64 Runtime Helpers ----
