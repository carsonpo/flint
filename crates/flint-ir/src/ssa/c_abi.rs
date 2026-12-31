//! C-ABI struct layout, AAPCS64 HFA / SysV AMD64 eightbyte classification,
//! and SSA pack/unpack helpers for `CallC`, `CallIndirectC`, and C-ABI callbacks.

use super::*;

#[derive(Debug, Clone)]
pub(super) struct CLeafField {
    pub(super) ty: Ty,
    pub(super) c_byte_off: u32,
    pub(super) flint_word_off: usize,
}

pub(super) fn c_prim_size_align(ty: &Ty) -> Option<(u32, u32)> {
    match ty {
        Ty::Bool | Ty::I8 | Ty::U8 => Some((1, 1)),
        Ty::I16 | Ty::U16 => Some((2, 2)),
        Ty::I32 | Ty::U32 | Ty::F32 => Some((4, 4)),
        Ty::I64
        | Ty::U64
        | Ty::Isize
        | Ty::Usize
        | Ty::RefinedUsize { .. }
        | Ty::F64
        | Ty::FloatLit
        | Ty::FnPtr(_) => Some((8, 8)),
        _ => None,
    }
}

fn align_up_u32(v: u32, align: u32) -> u32 {
    let a = align.max(1);
    (v + a - 1) & !(a - 1)
}

/// Flatten a Flint struct recursively into C-layout leaf fields with exact C byte offsets
/// and Flint internal 8-byte word offsets, returning `(leaves, total_c_size, c_align)`.
pub(super) fn flatten_c_struct_fields(
    structs: &BTreeMap<String, flint_check::StructInfo>,
    sname: &str,
) -> Result<(Vec<CLeafField>, u32, u32), String> {
    let sinfo = structs
        .get(sname)
        .ok_or_else(|| format!("unknown C-ABI struct `{sname}`"))?;
    let mut leaves = Vec::new();
    let mut c_off = 0u32;
    let mut c_align = 1u32;
    for (fi, (fname, fty, _)) in sinfo.fields.iter().enumerate() {
        let base_word = struct_field_word_off(structs, sname, fi);
        match fty {
            Ty::Struct(inner) => {
                let (inner_leaves, inner_sz, inner_al) = flatten_c_struct_fields(structs, inner)?;
                c_off = align_up_u32(c_off, inner_al);
                for mut lf in inner_leaves {
                    lf.c_byte_off += c_off;
                    lf.flint_word_off += base_word;
                    leaves.push(lf);
                }
                c_off += inner_sz;
                c_align = c_align.max(inner_al);
            }
            other => {
                let (sz, al) = c_prim_size_align(other).ok_or_else(|| {
                    format!(
                        "field `{sname}.{fname}` of type `{other}` is not supported in C-ABI struct-by-value"
                    )
                })?;
                c_off = align_up_u32(c_off, al);
                leaves.push(CLeafField {
                    ty: other.clone(),
                    c_byte_off: c_off,
                    flint_word_off: base_word,
                });
                c_off += sz;
                c_align = c_align.max(al);
            }
        }
    }
    let total_size = align_up_u32(c_off, c_align);
    Ok((leaves, total_size, c_align))
}

/// Compute both AAPCS64 HFA and SysV AMD64 eightbyte classifications for a struct.
pub(super) fn compute_c_struct_abi(
    structs: &BTreeMap<String, flint_check::StructInfo>,
    sname: &str,
) -> Result<CStructAbi, String> {
    let (leaves, c_size, c_align) = flatten_c_struct_fields(structs, sname)?;

    // AAPCS64 HFA: 1..=4 leaf fields, all identical `f64` or all identical `f32`, tightly packed.
    let hfa = if !leaves.is_empty() && leaves.len() <= 4 {
        let all_f64 = leaves.iter().all(|l| matches!(l.ty, Ty::F64 | Ty::FloatLit));
        let all_f32 = leaves.iter().all(|l| l.ty == Ty::F32);
        if all_f64 && c_size == (leaves.len() as u32) * 8 {
            Some((true, leaves.len() as u8))
        } else if all_f32 && c_size == (leaves.len() as u32) * 4 {
            Some((false, leaves.len() as u8))
        } else {
            None
        }
    } else {
        None
    };

    // SysV AMD64: structs > 16 bytes are MEMORY (empty `sysv_classes`).
    // Structs <= 16 bytes are split into 1 or 2 eightbytes, each INTEGER or SSE.
    let sysv_classes = if c_size > 16 {
        Vec::new()
    } else {
        let n_eb = c_size.div_ceil(8).max(1);
        let mut classes = Vec::with_capacity(n_eb as usize);
        for eb in 0..n_eb {
            let lo = eb * 8;
            let hi = lo + 8;
            let mut has_int = false;
            let mut has_sse = false;
            for lf in &leaves {
                let (sz, _) = c_prim_size_align(&lf.ty).unwrap_or((8, 8));
                let flo = lf.c_byte_off;
                let fhi = flo + sz;
                if flo < hi && fhi > lo {
                    if matches!(lf.ty, Ty::F32 | Ty::F64 | Ty::FloatLit) {
                        has_sse = true;
                    } else {
                        has_int = true;
                    }
                }
            }
            if has_int || !has_sse {
                classes.push(EightbyteClass::Integer);
            } else {
                classes.push(EightbyteClass::Sse);
            }
        }
        classes
    };

    Ok(CStructAbi {
        c_size,
        c_align,
        hfa,
        sysv_classes,
    })
}

pub(super) fn c_scalar_byte_size(ty: &Ty) -> u8 {
    match ty {
        Ty::Void => 0,
        Ty::Bool | Ty::I8 | Ty::U8 => 1,
        Ty::I16 | Ty::U16 => 2,
        Ty::I32 | Ty::U32 | Ty::F32 => 4,
        other => match ty_to_ssa_scalar(other) {
            SsaTy::V128 => 16,
            SsaTy::Void => 0,
            SsaTy::F32 => 4,
            _ => 8,
        },
    }
}

pub(super) fn c_ssa_ty_default_bytes(ty: SsaTy) -> u8 {
    match ty {
        SsaTy::Void => 0,
        SsaTy::F32 => 4,
        SsaTy::V128 => 16,
        _ => 8,
    }
}

pub(super) fn ty_to_c_abi_arg(
    structs: &BTreeMap<String, flint_check::StructInfo>,
    ty: &Ty,
) -> Result<CAbiArg, String> {
    match ty {
        Ty::Struct(sn) => Ok(CAbiArg::Struct(compute_c_struct_abi(structs, sn)?)),
        other => Ok(CAbiArg::Scalar(ty_to_ssa_scalar(other), c_scalar_byte_size(other))),
    }
}

pub(super) fn struct_matches_c_layout(
    structs: &BTreeMap<String, flint_check::StructInfo>,
    sname: &str,
) -> bool {
    let Ok((leaves, c_size, _)) = flatten_c_struct_fields(structs, sname) else {
        return false;
    };
    let nwords = struct_word_count(structs, sname);
    if c_size != (nwords as u32) * 8 {
        return false;
    }
    leaves.iter().all(|lf| {
        let sz = c_prim_size_align(&lf.ty).map(|(s, _)| s).unwrap_or(0);
        sz == 8 && lf.c_byte_off == (lf.flint_word_off as u32) * 8
    })
}

pub(super) enum CCallTarget {
    Direct(String),
    Indirect(ValId),
}

impl<'a> FnBuilder<'a> {
    /// Allocate a fresh C-layout stack buffer (`align_up(c_size, 8).max(16)` bytes) and pack
    /// all leaf fields from a Flint-layout struct pointer (`flint_ptr`) into exact C offsets.
    pub(super) fn emit_pack_flint_struct_to_c(
        &mut self,
        flint_ptr: ValId,
        sname: &str,
    ) -> Result<ValId, String> {
        let (_, c_size, _) = flatten_c_struct_fields(&self.checked.structs, sname)?;
        let alloc_bytes = align_up_u32(c_size, 8).max(16);
        let c_buf = self.new_val();
        self.emit(SsaInst::Alloca { dst: c_buf, bytes: alloc_bytes });
        self.emit_pack_flint_struct_into_c(flint_ptr, sname, c_buf)?;
        Ok(c_buf)
    }

    /// Pack all leaf fields from `flint_ptr` into an existing C-layout buffer `c_buf`.
    pub(super) fn emit_pack_flint_struct_into_c(
        &mut self,
        flint_ptr: ValId,
        sname: &str,
        c_buf: ValId,
    ) -> Result<(), String> {
        let (leaves, c_size, _) = flatten_c_struct_fields(&self.checked.structs, sname)?;
        let alloc_bytes = align_up_u32(c_size, 8).max(16);

        // Fast path: 100% identical 8-byte-per-field layout (e.g. CGPoint, CGSize, CGRect)
        if struct_matches_c_layout(&self.checked.structs, sname) {
            let nwords = struct_word_count(&self.checked.structs, sname);
            for wi in 0..nwords {
                let idx = self.const_i64(wi as u64);
                let w = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: w, ptr: flint_ptr, idx });
                self.emit(SsaInst::MemStoreU64 { ptr: c_buf, idx, val: w });
            }
            return Ok(());
        }

        // Zero-initialize all 8-byte words so padding bytes are deterministic zero.
        let z = self.const_i64(0);
        for wi in 0..(alloc_bytes / 8) {
            let idx = self.const_i64(wi as u64);
            self.emit(SsaInst::MemStoreU64 { ptr: c_buf, idx, val: z });
        }

        for lf in &leaves {
            let widx = self.const_i64(lf.flint_word_off as u64);
            let raw = self.new_val();
            self.emit(SsaInst::MemLoadU64 { dst: raw, ptr: flint_ptr, idx: widx });
            match lf.ty {
                Ty::Bool | Ty::I8 | Ty::U8 => {
                    let off = self.const_i64(lf.c_byte_off as u64);
                    self.emit(SsaInst::MemStoreU8 { ptr: c_buf, idx: off, val: raw });
                }
                Ty::I16 | Ty::U16 => {
                    let idx = self.const_i64((lf.c_byte_off / 2) as u64);
                    self.emit(SsaInst::MemStoreU16 { ptr: c_buf, idx, val: raw });
                }
                Ty::I32 | Ty::U32 | Ty::F32 => {
                    // For F32, Flint stores IEEE-754 bits in the low 32 bits of the u64 word!
                    let idx = self.const_i64((lf.c_byte_off / 4) as u64);
                    self.emit(SsaInst::MemStoreU32 { ptr: c_buf, idx, val: raw });
                }
                _ => {
                    let idx = self.const_i64((lf.c_byte_off / 8) as u64);
                    self.emit(SsaInst::MemStoreU64 { ptr: c_buf, idx, val: raw });
                }
            }
        }
        Ok(())
    }

    /// Unpack a C-layout struct buffer (`c_buf`) into a Flint-layout struct buffer (`flint_ptr`).
    pub(super) fn emit_unpack_c_struct_to_flint(
        &mut self,
        c_buf: ValId,
        sname: &str,
        flint_ptr: ValId,
    ) -> Result<(), String> {
        let (leaves, _, _) = flatten_c_struct_fields(&self.checked.structs, sname)?;
        if struct_matches_c_layout(&self.checked.structs, sname) {
            let nwords = struct_word_count(&self.checked.structs, sname);
            for wi in 0..nwords {
                let idx = self.const_i64(wi as u64);
                let w = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: w, ptr: c_buf, idx });
                self.emit(SsaInst::MemStoreU64 { ptr: flint_ptr, idx, val: w });
            }
            return Ok(());
        }

        for lf in &leaves {
            let val_u64 = match lf.ty {
                Ty::Bool | Ty::U8 => {
                    let off = self.const_i64(lf.c_byte_off as u64);
                    let v = self.new_val();
                    self.emit(SsaInst::MemLoadU8 { dst: v, ptr: c_buf, idx: off });
                    v
                }
                Ty::I8 => {
                    let off = self.const_i64(lf.c_byte_off as u64);
                    let v = self.new_val();
                    self.emit(SsaInst::MemLoadU8 { dst: v, ptr: c_buf, idx: off });
                    self.emit_int_norm(v, &Ty::I8)
                }
                Ty::U16 => {
                    let idx = self.const_i64((lf.c_byte_off / 2) as u64);
                    let v = self.new_val();
                    self.emit(SsaInst::MemLoadU16 { dst: v, ptr: c_buf, idx });
                    v
                }
                Ty::I16 => {
                    let idx = self.const_i64((lf.c_byte_off / 2) as u64);
                    let v = self.new_val();
                    self.emit(SsaInst::MemLoadU16 { dst: v, ptr: c_buf, idx });
                    self.emit_int_norm(v, &Ty::I16)
                }
                Ty::U32 | Ty::F32 => {
                    let idx = self.const_i64((lf.c_byte_off / 4) as u64);
                    let v = self.new_val();
                    self.emit(SsaInst::MemLoadU32 { dst: v, ptr: c_buf, idx });
                    v
                }
                Ty::I32 => {
                    let idx = self.const_i64((lf.c_byte_off / 4) as u64);
                    let v = self.new_val();
                    self.emit(SsaInst::MemLoadU32 { dst: v, ptr: c_buf, idx });
                    self.emit_int_norm(v, &Ty::I32)
                }
                _ => {
                    let idx = self.const_i64((lf.c_byte_off / 8) as u64);
                    let v = self.new_val();
                    self.emit(SsaInst::MemLoadU64 { dst: v, ptr: c_buf, idx });
                    v
                }
            };
            let widx = self.const_i64(lf.flint_word_off as u64);
            self.emit(SsaInst::MemStoreU64 { ptr: flint_ptr, idx: widx, val: val_u64 });
        }
        Ok(())
    }

    /// Lower a direct (`CallC`) or indirect (`CallIndirectC`) C-ABI call with full struct-by-value
    /// argument & return marshaling.
    pub(super) fn lower_c_abi_call(
        &mut self,
        target: CCallTarget,
        param_tys: &[Ty],
        ret_ty: &Ty,
        args: &[CallArg],
        sret_flint_ptr: Option<ValId>,
    ) -> Result<Option<ValId>, String> {
        let mut arg_vals = Vec::with_capacity(args.len());
        let mut arg_abis = Vec::with_capacity(args.len());

        for (ai, a) in args.iter().enumerate() {
            if a.mode == ArgMode::Move {
                if let ExprKind::Var(vn) = &a.expr.kind {
                    self.moved_vars.insert(vn.clone());
                }
            }
            let pty = param_tys.get(ai).cloned().unwrap_or(Ty::U64);
            match &pty {
                Ty::Struct(sname) => {
                    // Lower struct argument into a Flint struct ptr, then pack to a fresh C-layout buffer.
                    let flint_ptr = match &a.expr.kind {
                        ExprKind::Var(vn) => match self.vars.get(vn).cloned() {
                            Some(VarLoc::StructPtr(_, slot)) => {
                                let p = self.new_val();
                                self.emit(SsaInst::SlotLoad { dst: p, slot, ty: SsaTy::Ptr });
                                p
                            }
                            _ => {
                                let nwords = struct_word_count(&self.checked.structs, sname);
                                let tmp = self.new_val();
                                self.emit(SsaInst::Alloca {
                                    dst: tmp,
                                    bytes: (nwords.max(1) * 8) as u32,
                                });
                                self.lower_struct_into(&a.expr, sname, tmp)?;
                                tmp
                            }
                        },
                        _ => {
                            let nwords = struct_word_count(&self.checked.structs, sname);
                            let tmp = self.new_val();
                            self.emit(SsaInst::Alloca {
                                dst: tmp,
                                bytes: (nwords.max(1) * 8) as u32,
                            });
                            self.lower_struct_into(&a.expr, sname, tmp)?;
                            tmp
                        }
                    };
                    let c_buf = self.emit_pack_flint_struct_to_c(flint_ptr, sname)?;
                    let abi = compute_c_struct_abi(&self.checked.structs, sname)?;
                    arg_vals.push(c_buf);
                    arg_abis.push(CAbiArg::Struct(abi));
                }
                other => {
                    let ssa_ty = ty_to_ssa_scalar(other);
                    let mut v = self
                        .lower_expr_typed(&a.expr, Some(ssa_ty))?
                        .ok_or("C-ABI call arg void")?;
                    if Self::is_sub64_int(other)
                        && (self.infer_expr_ty(&a.expr) != *other
                            || self.is_untyped_int_expr(&a.expr))
                    {
                        v = self.emit_int_norm(v, other);
                    }
                    arg_vals.push(v);
                    arg_abis.push(ty_to_c_abi_arg(&self.checked.structs, other)?);
                }
            }
        }

        let ret_abi = ty_to_c_abi_arg(&self.checked.structs, ret_ty)?;
        let (dst, ret_ptr, unpack_info) = match (ret_ty, &ret_abi) {
            (Ty::Struct(sname), CAbiArg::Struct(sabi)) => {
                let direct_match = struct_matches_c_layout(&self.checked.structs, sname);
                if direct_match {
                    if let Some(fp) = sret_flint_ptr {
                        (None, Some(fp), None)
                    } else {
                        let tmp = self.new_val();
                        self.emit(SsaInst::Alloca {
                            dst: tmp,
                            bytes: align_up_u32(sabi.c_size, 8).max(16),
                        });
                        (None, Some(tmp), None)
                    }
                } else {
                    let c_ret = self.new_val();
                    self.emit(SsaInst::Alloca {
                        dst: c_ret,
                        bytes: align_up_u32(sabi.c_size, 8).max(16),
                    });
                    (None, Some(c_ret), sret_flint_ptr.map(|fp| (c_ret, sname.clone(), fp)))
                }
            }
            (_, CAbiArg::Scalar(SsaTy::Void, _)) => (None, None, None),
            (_, CAbiArg::Scalar(_, _)) => (Some(self.new_val()), None, None),
            _ => (None, None, None),
        };

        match target {
            CCallTarget::Direct(callee) => {
                self.emit(SsaInst::CallC {
                    dst,
                    callee,
                    args: arg_vals,
                    arg_abis,
                    ret_abi,
                    ret_ptr,
                });
            }
            CCallTarget::Indirect(fn_ptr) => {
                self.emit(SsaInst::CallIndirectC {
                    dst,
                    fn_ptr,
                    args: arg_vals,
                    arg_abis,
                    ret_abi,
                    ret_ptr,
                });
            }
        }

        if let Some((c_ret, sname, fp)) = unpack_info {
            self.emit_unpack_c_struct_to_flint(c_ret, &sname, fp)?;
        }

        if let Some(d) = dst {
            let normed = match ret_ty {
                Ty::Bool => {
                    let m = self.const_i64(1);
                    let r = self.new_val();
                    self.emit(SsaInst::BinOp { dst: r, op: SsaBinOp::BitAnd, lhs: d, rhs: m });
                    r
                }
                Ty::I8 | Ty::U8 | Ty::I16 | Ty::U16 | Ty::I32 | Ty::U32 => {
                    self.emit_int_norm(d, ret_ty)
                }
                _ => d,
            };
            Ok(Some(normed))
        } else {
            Ok(None)
        }
    }
}
