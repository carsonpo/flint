//! The Microsoft x64 convention, at the boundary between Flint code and C code on Windows.
//!
//! Flint functions call each other as on Linux. A call to C, and an `extern "C" fn` with a body,
//! follow Microsoft's rules instead: each argument takes one place, the first four places are
//! `rcx/xmm0`, `rdx/xmm1`, `r8/xmm2`, `r9/xmm3`, the others are on the stack above 32 bytes that
//! belong to the callee; structs of 1, 2, 4 or 8 bytes travel as integers and the others by
//! address; and `rdi`, `rsi` and `xmm6..15` keep their values.
//!
//! Every frame has room for the arguments of all its calls at the bottom, so that `rsp` does not
//! move after the prologue and `UNWIND_INFO` describes the function exactly.

use super::*;
use flint_core::pe::{Unwind, UnwindOp};
use flint_ir::CAbiFnSig;

pub(super) const WIN_ARG_GPRS: [u8; 4] = [RCX, RDX, R8, R9];
/// The part of each call's arguments that the callee may overwrite.
pub(super) const SHADOW: i32 = 32;
/// Registers that C callers expect back, and that Flint functions do not save.
const EXTRA_CALLEE_SAVED_XMM: std::ops::RangeInclusive<u8> = 6..=15;
pub(super) const SAVED_XMM_BYTES: i32 = 10 * 16;
/// A frame of this size can jump over the guard page that makes the stack grow.
const PROBE_FROM: i32 = 4096;

/// Whether a struct travels by address and not in a register.
pub(super) fn by_address(windows: bool, st: &flint_ir::CStructAbi) -> bool {
    if windows {
        !matches!(st.c_size, 1 | 2 | 4 | 8)
    } else {
        st.sysv_classes.is_empty()
    }
}

pub(super) enum WinArg {
    Gpr(ValId),
    Fp(ValId, SsaTy),
    /// The 8 bytes at this address.
    Word(ValId),
}

pub(super) enum WinCallee<'a> {
    Import(&'a str),
    Label(Label),
    Pointer(ValId),
}

/// The places of the arguments of a call with C types, including the hidden address of a result.
pub(super) fn c_args(
    args: &[ValId],
    abis: &[CAbiArg],
    ret: &CAbiArg,
    ret_ptr: Option<ValId>,
) -> Result<Vec<WinArg>, String> {
    let mut out = Vec::with_capacity(args.len() + 1);
    if let (CAbiArg::Struct(st), Some(p)) = (ret, ret_ptr) {
        if by_address(true, st) {
            out.push(WinArg::Gpr(p));
        }
    }
    for (&arg, abi) in args.iter().zip(abis) {
        out.push(match abi {
            CAbiArg::Scalar(ty, _) => scalar_arg(arg, *ty)?,
            CAbiArg::Struct(st) if by_address(true, st) => WinArg::Gpr(arg),
            CAbiArg::Struct(_) => WinArg::Word(arg),
        });
    }
    Ok(out)
}

pub(super) fn scalar_arg(arg: ValId, ty: SsaTy) -> Result<WinArg, String> {
    match ty {
        SsaTy::F32 | SsaTy::F64 => Ok(WinArg::Fp(arg, ty)),
        SsaTy::V128 | SsaTy::V256 | SsaTy::V512 => {
            Err("a SIMD value cannot be an argument of a C function on Windows".to_string())
        }
        _ => Ok(WinArg::Gpr(arg)),
    }
}

/// Bytes at the bottom of the frame that a call with `n` places needs.
pub(super) fn c_call_bytes(n: usize) -> i32 {
    SHADOW + 8 * n.saturating_sub(4) as i32
}

/// Bytes that the stack arguments of a call between Flint functions need.
pub(super) fn flint_call_bytes(tys: impl Iterator<Item = SsaTy>) -> i32 {
    let (mut gprs, mut vecs, mut bytes) = (0usize, 0usize, 0i32);
    for ty in tys {
        if is_fp_or_vec(ty) {
            vecs += 1;
            if vecs > 8 {
                let (size, align) = ty_size_align(ty);
                bytes = (bytes + align - 1) & !(align - 1);
                bytes += size;
            }
        } else {
            gprs += 1;
            if gprs > ARG_GPRS.len() {
                bytes += 8;
            }
        }
    }
    bytes
}

/// The most stack that the arguments of any call in `f` need, or 0 if it calls nothing.
pub(super) fn outgoing_bytes(
    f: &SsaFn,
    val_ty: &[SsaTy],
    is_flint_fn: impl Fn(&str) -> bool,
) -> i32 {
    let mut most = 0;
    for inst in f.blocks.iter().flat_map(|b| &b.insts) {
        let bytes = match inst {
            SsaInst::Call { callee, args, .. } if is_flint_fn(callee) => {
                flint_call_bytes(args.iter().map(|a| val_ty[a.0 as usize]))
            }
            SsaInst::Call { args, .. } | SsaInst::CallIndirect { args, .. } => {
                c_call_bytes(args.len())
            }
            SsaInst::CallC { args, .. } | SsaInst::CallIndirectC { args, .. } => {
                c_call_bytes(args.len() + 1)
            }
            other if is_call_like(other) => SHADOW,
            _ => 0,
        };
        most = most.max(bytes);
    }
    (most + 15) & !15
}

/// Read a value that is in a general register, on the stack, or a constant.
fn read_gpr(
    a: &mut X64Asm,
    v: ValId,
    scratch: u8,
    val_home: &[ValHome],
    const_reg: &BTreeMap<u64, u8>,
) -> u8 {
    match val_home[v.0 as usize] {
        ValHome::Reg(r) => return r,
        ValHome::Imm(c) => match const_reg.get(&c) {
            Some(&r) => return r,
            None => a.mov_imm64(scratch, c),
        },
        ValHome::Stack(disp) => a.load_rbp64(scratch, disp),
        ValHome::FReg(_) | ValHome::SlotStack(_) => unreachable!("expected GPR ValHome"),
    }
    scratch
}

/// Emit a call with the Microsoft convention. The result is in `rax` or `xmm0`.
pub(super) fn emit_c_call(
    a: &mut X64Asm,
    callee: WinCallee<'_>,
    args: &[WinArg],
    val_home: &[ValHome],
    const_reg: &BTreeMap<u64, u8>,
    vzeroupper: bool,
) -> Result<(), String> {
    // Each place has 8 bytes above `rsp`, those of the first four too. Fill the stack places, and
    // put the words that go to registers there for a moment, while all registers still have
    // their values.
    for (i, arg) in args.iter().enumerate() {
        let at = 8 * i as i32;
        match arg {
            WinArg::Gpr(v) if i >= 4 => {
                let r = read_gpr(a, *v, SCRATCH_A, val_home, const_reg);
                a.store_mem64(RSP, at, r);
            }
            WinArg::Fp(v, ty) if i >= 4 => {
                let x = match val_home[v.0 as usize] {
                    ValHome::FReg(x) => x,
                    ValHome::Stack(disp) => {
                        load_vec_rbp(a, XMM_SCRATCH_A, disp, *ty);
                        XMM_SCRATCH_A
                    }
                    _ => unreachable!("expected FP ValHome"),
                };
                if *ty == SsaTy::F32 {
                    a.movss_m_x(RSP, at, x);
                } else {
                    a.movsd_m_x(RSP, at, x);
                }
            }
            WinArg::Word(v) => {
                let r = read_gpr(a, *v, SCRATCH_A, val_home, const_reg);
                a.load_mem64(SCRATCH_B, r, 0);
                a.store_mem64(RSP, at, SCRATCH_B);
            }
            _ => {}
        }
    }

    let in_regs = &args[..args.len().min(4)];
    let mut vec_moves: Vec<(u8, u8, SsaTy)> = Vec::new();
    let mut gpr_moves: Vec<(u8, u8)> = Vec::new();
    let mut gpr_loads: Vec<(u8, ValId)> = Vec::new();
    let mut want_gpr = |dst: u8, v: ValId| match val_home[v.0 as usize] {
        ValHome::Reg(r) => gpr_moves.push((dst, r)),
        ValHome::Imm(c) if const_reg.contains_key(&c) => gpr_moves.push((dst, const_reg[&c])),
        _ => gpr_loads.push((dst, v)),
    };
    for (i, arg) in in_regs.iter().enumerate() {
        match arg {
            WinArg::Gpr(v) => want_gpr(WIN_ARG_GPRS[i], *v),
            WinArg::Fp(v, ty) => {
                if let ValHome::FReg(x) = val_home[v.0 as usize] {
                    vec_moves.push((i as u8, x, *ty));
                }
            }
            WinArg::Word(_) => {}
        }
    }
    if let WinCallee::Pointer(p) = callee {
        want_gpr(R10, p);
    }
    emit_parallel_vec_moves(a, &vec_moves)?;
    emit_parallel_gpr_moves(a, &gpr_moves)?;
    for (dst, v) in gpr_loads {
        let r = read_gpr(a, v, dst, val_home, const_reg);
        a.mov_reg(dst, r);
    }
    for (i, arg) in in_regs.iter().enumerate() {
        match arg {
            WinArg::Gpr(_) => {}
            WinArg::Word(_) => a.load_mem64(WIN_ARG_GPRS[i], RSP, 8 * i as i32),
            WinArg::Fp(v, ty) => {
                if let ValHome::Stack(disp) = val_home[v.0 as usize] {
                    load_vec_rbp(a, i as u8, disp, *ty);
                }
                if *ty == SsaTy::F64 {
                    // A function with `...` looks for it in the general register.
                    a.movq_r64_x(WIN_ARG_GPRS[i], i as u8);
                }
            }
        }
    }
    if vzeroupper {
        a.vzeroupper();
    }
    match callee {
        WinCallee::Import(name) => a.call_import(name),
        WinCallee::Label(l) => a.call_label(l),
        WinCallee::Pointer(_) => a.call_reg(R10),
    }
    Ok(())
}

/// Store the incoming parameters of an `extern "C" fn` into their stack homes. `params` starts
/// with the hidden result address if `sig` returns a struct.
pub(super) fn emit_c_params(
    a: &mut X64Asm,
    sig: &CAbiFnSig,
    params: &[(ValId, SsaTy)],
    val_home: &[ValHome],
    ret_buf: Option<i32>,
    ret_save: Option<i32>,
    param_bufs: &[Option<i32>],
) -> Result<(), String> {
    let home = |v: ValId| match val_home[v.0 as usize] {
        ValHome::Stack(disp) => disp,
        _ => unreachable!("C parameters have stack homes"),
    };
    // `[rbp]` is the saved `rbp`, then the return address, then the caller's places.
    let place = |i: usize| 16 + 8 * i as i32;
    let mut params = params.iter();
    let mut i = 0usize;
    if let CAbiArg::Struct(st) = &sig.ret {
        let &(v, _) = params.next().expect("the hidden result address");
        if by_address(true, st) {
            a.store_rbp64(home(v), RCX);
            a.store_rbp64(ret_save.expect("a place for the result address"), RCX);
            i = 1;
        } else {
            a.lea_rbp_disp(SCRATCH_A, ret_buf.expect("a place for the result"));
            a.store_rbp64(home(v), SCRATCH_A);
        }
    }
    for ((cabi, buf), &(v, _)) in sig.params.iter().zip(param_bufs).zip(params) {
        match cabi {
            CAbiArg::Scalar(SsaTy::V128 | SsaTy::V256 | SsaTy::V512, _) => {
                return Err("an `extern \"C\" fn` cannot take a SIMD value on Windows".to_string());
            }
            CAbiArg::Scalar(ty, _) if is_fp_or_vec(*ty) => {
                let x = if i < 4 {
                    i as u8
                } else {
                    load_vec_rbp(a, XMM_SCRATCH_A, place(i), *ty);
                    XMM_SCRATCH_A
                };
                store_vec_rbp(a, home(v), x, *ty);
            }
            _ => {
                let r = if i < 4 {
                    WIN_ARG_GPRS[i]
                } else {
                    a.load_rbp64(SCRATCH_A, place(i));
                    SCRATCH_A
                };
                match (cabi, buf) {
                    (CAbiArg::Struct(st), Some(buf)) if !by_address(true, st) => {
                        a.store_rbp64(*buf, r);
                        a.lea_rbp_disp(SCRATCH_A, *buf);
                        a.store_rbp64(home(v), SCRATCH_A);
                    }
                    _ => a.store_rbp64(home(v), r),
                }
            }
        }
        i += 1;
    }
    Ok(())
}

/// Emit the prologue: `push rbp`, `mov rbp, rsp`, the pushes, and `sub rsp, local_sub`, and record
/// it for the unwinder. `xmm_save` is the `rbp` offset where `xmm6..15` go. The caller sets the
/// end of the function with `end_function`.
pub(super) fn emit_prologue(
    a: &mut X64Asm,
    pushes: &[u8],
    local_sub: i32,
    xmm_save: Option<i32>,
    probe: Label,
) {
    let begin = a.code.len();
    let mut ops: Vec<(u8, UnwindOp)> = Vec::new();
    let mut step = |a: &X64Asm, op: UnwindOp| ops.push(((a.code.len() - begin) as u8, op));
    a.push(RBP);
    step(a, UnwindOp::Push(RBP));
    a.mov_reg(RBP, RSP);
    for &r in pushes {
        a.push(r);
        step(a, UnwindOp::Push(r));
    }
    if local_sub >= PROBE_FROM {
        a.mov_imm64(RAX, local_sub as u64);
        a.call_label(probe);
        a.sub_reg(RSP, RAX);
    } else if local_sub > 0 {
        a.sub_imm32(RSP, local_sub);
    }
    if local_sub > 0 {
        step(a, UnwindOp::Alloc(local_sub as u32));
    }
    if let Some(at) = xmm_save {
        let below_rbp = 8 * pushes.len() as i32 + local_sub;
        for (k, x) in EXTRA_CALLEE_SAVED_XMM.enumerate() {
            let disp = at + 16 * k as i32;
            a.movups_m_x(RBP, disp, x);
            step(a, UnwindOp::SaveXmm(x, (below_rbp + disp) as u32));
        }
    }
    a.unwind.push(Unwind { begin, end: begin, ops });
}

pub(super) fn restore_xmm(a: &mut X64Asm, at: i32) {
    for (k, x) in EXTRA_CALLEE_SAVED_XMM.enumerate() {
        a.movups_x_m(x, RBP, at + 16 * k as i32);
    }
}

/// The function whose prologue came last ends here.
pub(super) fn end_function(a: &mut X64Asm) {
    let end = a.code.len();
    if let Some(u) = a.unwind.last_mut() {
        u.end = end;
    }
}
