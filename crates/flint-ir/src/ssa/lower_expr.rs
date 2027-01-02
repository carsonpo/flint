//! Expression, SIMD/Target/Cpu/Ffi, and function-level SSA lowering.

use super::*;

impl<'a> FnBuilder<'a> {
    pub(super) fn lower_expr_scalar(&mut self, expr: &Expr) -> Result<Option<ValId>, String> {
        self.lower_expr_typed(expr, None)
    }

    pub(super) fn lower_expr_typed(
        &mut self,
        expr: &Expr,
        expected: Option<SsaTy>,
    ) -> Result<Option<ValId>, String> {
        if expr.span.start > 0 {
            self.cur_span_start = expr.span.start as u32;
        }
        match &expr.kind {
            ExprKind::Int(v) => Ok(Some(self.const_i64(*v as u64))),
            ExprKind::Float(bits, is_f32) => {
                let dst = self.new_val();
                let use_f32 = match is_f32 {
                    Some(true) => true,
                    Some(false) => false,
                    None => expected == Some(SsaTy::F32),
                };
                if use_f32 {
                    let f = f64::from_bits(*bits) as f32;
                    self.emit(SsaInst::ConstF32 { dst, bits: f.to_bits() });
                } else {
                    self.emit(SsaInst::ConstF64 { dst, bits: *bits });
                }
                Ok(Some(dst))
            }
            ExprKind::Byte(b) => Ok(Some(self.const_i64(*b as u64))),
            ExprKind::Bool(b) => Ok(Some(self.const_i64(if *b { 1 } else { 0 }))),
            ExprKind::Str(s) => {
                let (p, _) = self.intern_str(s);
                Ok(Some(p))
            }
            ExprKind::Embed { path, data, .. } => {
                let bytes = match data {
                    Some(b) => b.clone(),
                    None => std::fs::read(path)
                        .map_err(|e| format!("cannot read embedded asset `{path}`: {e}"))?,
                };
                let (p, _) = self.intern_bytes(&bytes);
                Ok(Some(p))
            }
            ExprKind::Var(name) => match self.vars.get(name).cloned() {
                Some(VarLoc::Scalar(slot, ty)) => {
                    let dst = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst, slot, ty });
                    Ok(Some(dst))
                }
                Some(VarLoc::InoutScalar(ptr_slot, ty)) => {
                    Ok(Some(self.emit_load_inout_scalar(ptr_slot, ty)))
                }
                Some(VarLoc::Buf(slot, _)) | Some(VarLoc::Box(slot, _)) => {
                    let dst = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst, slot, ty: SsaTy::I64 });
                    Ok(Some(dst))
                }
                Some(VarLoc::InoutBox(ptr_slot, _)) => {
                    Ok(Some(self.emit_load_inout_scalar(ptr_slot, SsaTy::I64)))
                }
                None => {
                    if let Some((cty, cexpr)) = self.checked.consts.get(name).cloned() {
                        let exp = expected.or(Some(ty_to_ssa_scalar(&cty)));
                        let v = self.lower_expr_typed(&cexpr, exp)?;
                        if let Some(val) = v {
                            if Self::is_sub64_int(&cty) {
                                return Ok(Some(self.emit_int_norm(val, &cty)));
                            }
                            return Ok(Some(val));
                        }
                        return Ok(None);
                    }
                    let resolved = self.resolve_path_callee(name);
                    if self.fn_sigs.contains_key(&resolved) {
                        let dst = self.new_val();
                        self.emit(SsaInst::FnAddr { dst, callee: resolved });
                        return Ok(Some(dst));
                    }
                    Err(format!("cannot load non-scalar `{name}` as single SSA value"))
                }
                _ => Err(format!("cannot load non-scalar `{name}` as single SSA value")),
            },
            ExprKind::Block(blk) => self.lower_block_typed(blk, expected),
            ExprKind::If { cond, then_blk, else_blk } => {
                if let Some(cval) = self.eval_const_bool(cond) {
                    return if cval {
                        self.lower_block_typed(then_blk, expected)
                    } else if let Some(eb) = else_blk {
                        self.lower_block_typed(eb, expected)
                    } else {
                        Ok(None)
                    };
                }
                let res_ssa = expected.unwrap_or_else(|| {
                    let it = self.infer_expr_ty(expr);
                    ty_to_ssa_scalar(&it)
                });
                let is_void = res_ssa == SsaTy::Void || else_blk.is_none();
                let res_slot = if is_void { None } else { Some(self.new_slot(res_ssa)) };
                let c = self.lower_expr_scalar(cond)?.ok_or("if expr cond void")?;
                let then_bb = self.new_block(false);
                let else_bb = self.new_block(false);
                let join_bb = self.new_block(false);
                self.terminate(Terminator::Branch {
                    cond: c,
                    then_bb,
                    then_args: Vec::new(),
                    else_bb,
                    else_args: Vec::new(),
                });
                let saved_moved = self.moved_vars.clone();
                self.cur_bb = then_bb;
                let tv = self.lower_block_typed(then_blk, if is_void { None } else { Some(res_ssa) })?;
                let then_term = self.is_terminated();
                let then_moved = self.moved_vars.clone();
                if !then_term {
                    if let (Some(rs), Some(v)) = (res_slot, tv) {
                        self.emit(SsaInst::SlotStore { slot: rs, val: v });
                    }
                    self.terminate(Terminator::Jump { target: join_bb, args: Vec::new() });
                }
                self.moved_vars = saved_moved;
                self.cur_bb = else_bb;
                let ev = if let Some(eb) = else_blk {
                    self.lower_block_typed(eb, if is_void { None } else { Some(res_ssa) })?
                } else {
                    None
                };
                let else_term = self.is_terminated();
                if !else_term {
                    if let (Some(rs), Some(v)) = (res_slot, ev) {
                        self.emit(SsaInst::SlotStore { slot: rs, val: v });
                    }
                    self.terminate(Terminator::Jump { target: join_bb, args: Vec::new() });
                }
                match (then_term, else_term) {
                    (false, false) => self.moved_vars.extend(then_moved),
                    (false, true) => self.moved_vars = then_moved,
                    (true, false) => {}
                    (true, true) => {
                        self.moved_vars.extend(then_moved);
                        // Both branches diverged; mark join_bb terminated/unreachable so caller sees terminated
                        self.cur_bb = join_bb;
                        self.terminated.insert(join_bb);
                        return Ok(None);
                    }
                }
                self.cur_bb = join_bb;
                if let Some(rs) = res_slot {
                    let dst = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst, slot: rs, ty: res_ssa });
                    Ok(Some(dst))
                } else {
                    Ok(None)
                }
            }
            ExprKind::Not(inner) => {
                let ity = self.infer_expr_ty(inner);
                let v = self.lower_expr_scalar(inner)?.ok_or("not operand void")?;
                if ity.is_int() {
                    let ones = self.const_i64(u64::MAX);
                    let dst = self.new_val();
                    self.emit(SsaInst::BinOp { dst, op: SsaBinOp::BitXor, lhs: v, rhs: ones });
                    let normed = if Self::is_sub64_int(&ity) && !self.is_untyped_int_expr(inner) {
                        self.emit_int_norm(dst, &ity)
                    } else {
                        dst
                    };
                    Ok(Some(normed))
                } else {
                    let dst = self.new_val();
                    self.emit(SsaInst::Not { dst, val: v });
                    Ok(Some(dst))
                }
            }
            ExprKind::Neg(inner) => {
                let ity = self.infer_expr_ty(inner);
                if ity.is_float() {
                    let fty = if ity == Ty::F32 || (ity == Ty::FloatLit && expected == Some(SsaTy::F32)) {
                        SsaTy::F32
                    } else {
                        SsaTy::F64
                    };
                    let v = self.lower_expr_typed(inner, Some(fty))?.ok_or("neg operand void")?;
                    let dst = self.new_val();
                    self.emit(SsaInst::FUnary { dst, op: SsaFUnaryOp::Neg, ty: fty, val: v });
                    Ok(Some(dst))
                } else {
                    let v = self.lower_expr_scalar(inner)?.ok_or("neg operand void")?;
                    let z = self.const_i64(0);
                    let dst = self.new_val();
                    self.emit(SsaInst::BinOp { dst, op: SsaBinOp::Sub, lhs: z, rhs: v });
                    let normed = if Self::is_sub64_int(&ity) && !self.is_untyped_int_expr(inner) {
                        self.emit_int_norm(dst, &ity)
                    } else {
                        dst
                    };
                    Ok(Some(normed))
                }
            }
            ExprKind::Cast { expr: inner, ty } => {
                let dst_ty = resolve_type_expr_ssa(ty, self.checked)
                    .unwrap_or_else(|| resolve_elem_ty(ty));
                let src_ty = self.infer_expr_ty(inner);
                if src_ty.is_int128() {
                    let src_signed = matches!(src_ty, Ty::I128);
                    let v128 = self.lower_i128_expr(inner, src_signed)?;
                    if matches!(dst_ty, Ty::F32 | Ty::F64) {
                        return Ok(Some(self.emit_i128_to_float(
                            v128,
                            src_signed,
                            dst_ty == Ty::F32,
                        )));
                    }
                    if dst_ty == Ty::Bool {
                        let orv = self.new_val();
                        self.emit(SsaInst::BinOp {
                            dst: orv,
                            op: SsaBinOp::BitOr,
                            lhs: v128.0,
                            rhs: v128.1,
                        });
                        let z = self.const_i64(0);
                        let b = self.new_val();
                        self.emit(SsaInst::BinOp {
                            dst: b,
                            op: SsaBinOp::Ne,
                            lhs: orv,
                            rhs: z,
                        });
                        return Ok(Some(b));
                    }
                    return Ok(Some(self.emit_int_norm(v128.0, &dst_ty)));
                }
                let src_exp = if src_ty == Ty::FloatLit {
                    Some(if dst_ty == Ty::F32 { SsaTy::F32 } else { SsaTy::F64 })
                } else {
                    None
                };
                let v = self.lower_expr_typed(inner, src_exp)?.ok_or("cast operand void")?;
                let src_ssa = match src_ty {
                    Ty::F32 => SsaTy::F32,
                    Ty::F64 => SsaTy::F64,
                    Ty::FloatLit => src_exp.unwrap_or(SsaTy::F64),
                    _ => SsaTy::I64,
                };
                let dst_ssa = ty_to_ssa_scalar(&dst_ty);
                if src_ssa == dst_ssa {
                    return Ok(Some(self.emit_int_norm(v, &dst_ty)));
                }
                let kind = match (src_ssa, dst_ssa) {
                    (SsaTy::I64, SsaTy::F32) => {
                        if src_ty.is_signed_int() { SsaFCastKind::I64ToF32 } else { SsaFCastKind::U64ToF32 }
                    }
                    (SsaTy::I64, SsaTy::F64) => {
                        if src_ty.is_signed_int() { SsaFCastKind::I64ToF64 } else { SsaFCastKind::U64ToF64 }
                    }
                    (SsaTy::F32, SsaTy::I64) => {
                        if dst_ty.is_signed_int() { SsaFCastKind::F32ToI64 } else { SsaFCastKind::F32ToU64 }
                    }
                    (SsaTy::F64, SsaTy::I64) => {
                        if dst_ty.is_signed_int() { SsaFCastKind::F64ToI64 } else { SsaFCastKind::F64ToU64 }
                    }
                    (SsaTy::F32, SsaTy::F64) => SsaFCastKind::F32ToF64,
                    (SsaTy::F64, SsaTy::F32) => SsaFCastKind::F64ToF32,
                    _ => return Err(format!("unsupported cast from {src_ty:?} to {dst_ty:?}")),
                };
                let dst = self.new_val();
                self.emit(SsaInst::FCast { dst, kind, val: v });
                let normed = if dst_ssa == SsaTy::I64 {
                    self.emit_int_norm(dst, &dst_ty)
                } else {
                    dst
                };
                Ok(Some(normed))
            }
            ExprKind::Binary { op, lhs, rhs } => {
                // True short-circuiting `&&` and `||` everywhere (including `while` conditions!)
                if matches!(op, BinOp::And | BinOp::Or) && !self.faults.eager_and {
                    let l = self.lower_expr_scalar(lhs)?.ok_or("lhs void")?;
                    let res_slot = self.new_slot(SsaTy::I64);
                    let rhs_bb = self.new_block(false);
                    let short_bb = self.new_block(false);
                    let join_bb = self.new_block(false);
                    if *op == BinOp::And {
                        self.terminate(Terminator::Branch {
                            cond: l,
                            then_bb: rhs_bb,
                            then_args: Vec::new(),
                            else_bb: short_bb,
                            else_args: Vec::new(),
                        });
                        self.cur_bb = rhs_bb;
                        let r = self.lower_expr_scalar(rhs)?.ok_or("rhs void")?;
                        self.emit(SsaInst::SlotStore { slot: res_slot, val: r });
                        self.terminate(Terminator::Jump { target: join_bb, args: Vec::new() });
                        self.cur_bb = short_bb;
                        let z = self.const_i64(0);
                        self.emit(SsaInst::SlotStore { slot: res_slot, val: z });
                        self.terminate(Terminator::Jump { target: join_bb, args: Vec::new() });
                    } else {
                        self.terminate(Terminator::Branch {
                            cond: l,
                            then_bb: short_bb,
                            then_args: Vec::new(),
                            else_bb: rhs_bb,
                            else_args: Vec::new(),
                        });
                        self.cur_bb = short_bb;
                        let one = self.const_i64(1);
                        self.emit(SsaInst::SlotStore { slot: res_slot, val: one });
                        self.terminate(Terminator::Jump { target: join_bb, args: Vec::new() });
                        self.cur_bb = rhs_bb;
                        let r = self.lower_expr_scalar(rhs)?.ok_or("rhs void")?;
                        self.emit(SsaInst::SlotStore { slot: res_slot, val: r });
                        self.terminate(Terminator::Jump { target: join_bb, args: Vec::new() });
                    }
                    self.cur_bb = join_bb;
                    let dst = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst, slot: res_slot, ty: SsaTy::I64 });
                    return Ok(Some(dst));
                }
                let lt = self.infer_expr_ty(lhs);
                let rt = self.infer_expr_ty(rhs);
                if matches!(op, BinOp::Eq | BinOp::Ne)
                    && (matches!(lt, Ty::Enum(_)) || matches!(rt, Ty::Enum(_)))
                {
                    let eq_v = self.lower_structural_eq(lhs, rhs)?;
                    if *op == BinOp::Eq {
                        return Ok(Some(eq_v));
                    }
                    let z = self.const_i64(0);
                    let dst = self.new_val();
                    self.emit(SsaInst::BinOp { dst, op: SsaBinOp::Eq, lhs: eq_v, rhs: z });
                    return Ok(Some(dst));
                }
                if (lt.is_int128() || rt.is_int128())
                    && matches!(
                        op,
                        BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
                    )
                {
                    let cmp_signed = lt == Ty::I128 || rt == Ty::I128;
                    let a = self.lower_i128_expr(lhs, cmp_signed)?;
                    let b = self.lower_i128_expr(rhs, cmp_signed)?;
                    return Ok(Some(self.emit_i128_cmp(*op, cmp_signed, a, b)));
                }
                if lt.is_float() || rt.is_float() {
                    let fty = if lt == Ty::F32
                        || rt == Ty::F32
                        || (lt == Ty::FloatLit && rt == Ty::FloatLit && expected == Some(SsaTy::F32))
                    {
                        SsaTy::F32
                    } else {
                        SsaTy::F64
                    };
                    let l = self.lower_expr_typed(lhs, Some(fty))?.ok_or("fp lhs void")?;
                    let r = self.lower_expr_typed(rhs, Some(fty))?.ok_or("fp rhs void")?;
                    let dst = self.new_val();
                    match op {
                        BinOp::Add => self.emit(SsaInst::FBinOp { dst, op: SsaFBinOp::Add, ty: fty, lhs: l, rhs: r }),
                        BinOp::Sub => self.emit(SsaInst::FBinOp { dst, op: SsaFBinOp::Sub, ty: fty, lhs: l, rhs: r }),
                        BinOp::Mul => self.emit(SsaInst::FBinOp { dst, op: SsaFBinOp::Mul, ty: fty, lhs: l, rhs: r }),
                        BinOp::Div => self.emit(SsaInst::FBinOp { dst, op: SsaFBinOp::Div, ty: fty, lhs: l, rhs: r }),
                        BinOp::Eq => self.emit(SsaInst::FCmp { dst, op: SsaFCmpOp::Eq, ty: fty, lhs: l, rhs: r }),
                        BinOp::Ne => self.emit(SsaInst::FCmp { dst, op: SsaFCmpOp::Ne, ty: fty, lhs: l, rhs: r }),
                        BinOp::Lt => self.emit(SsaInst::FCmp { dst, op: SsaFCmpOp::Lt, ty: fty, lhs: l, rhs: r }),
                        BinOp::Le => self.emit(SsaInst::FCmp { dst, op: SsaFCmpOp::Le, ty: fty, lhs: l, rhs: r }),
                        BinOp::Gt => self.emit(SsaInst::FCmp { dst, op: SsaFCmpOp::Gt, ty: fty, lhs: l, rhs: r }),
                        BinOp::Ge => self.emit(SsaInst::FCmp { dst, op: SsaFCmpOp::Ge, ty: fty, lhs: l, rhs: r }),
                        _ => return Err(format!("unsupported float op {op:?}")),
                    }
                    return Ok(Some(dst));
                }
                // An expression with only literals has one exact value: use it.
                if let Some(v) = untyped_int_value(expr) {
                    return Ok(Some(self.const_i64(v as u64)));
                }
                let is_shift = matches!(op, BinOp::Shl | BinOp::Shr);
                let is_cmp = matches!(
                    op,
                    BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
                );
                if is_cmp {
                    let l = self.lower_expr_scalar(lhs)?.ok_or("lhs void")?;
                    let r = self.lower_expr_scalar(rhs)?.ok_or("rhs void")?;
                    return Ok(Some(self.emit_exact_int_cmp(*op, lhs, rhs, &lt, &rt, l, r)));
                }
                let op_ty = self.binop_int_ty(*op, lhs, rhs, &lt, &rt);
                let is_signed = op_ty.is_signed_int();
                let mut l = self.lower_expr_scalar(lhs)?.ok_or("lhs void")?;
                let mut r = self.lower_expr_scalar(rhs)?.ok_or("rhs void")?;
                let sub64 = Self::is_sub64_int(&op_ty);
                if sub64 {
                    if is_shift {
                        if let Some(sh_mask) = Self::sub64_shift_mask(&op_ty) {
                            let mc = self.const_i64(sh_mask);
                            let rm = self.new_val();
                            self.emit(SsaInst::BinOp {
                                dst: rm,
                                op: SsaBinOp::BitAnd,
                                lhs: r,
                                rhs: mc,
                            });
                            r = rm;
                        }
                        if lt != op_ty || self.is_untyped_int_expr(lhs) {
                            l = self.emit_int_norm(l, &op_ty);
                        }
                    } else if matches!(
                        op,
                        BinOp::Div | BinOp::Mod | BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor
                    ) {
                        if lt != op_ty || self.is_untyped_int_expr(lhs) {
                            l = self.emit_int_norm(l, &op_ty);
                        }
                        if rt != op_ty || self.is_untyped_int_expr(rhs) {
                            r = self.emit_int_norm(r, &op_ty);
                        }
                    }
                }
                let sop = match op {
                    BinOp::Add => SsaBinOp::Add,
                    BinOp::Sub => SsaBinOp::Sub,
                    BinOp::Mul => SsaBinOp::Mul,
                    BinOp::Div => if is_signed { SsaBinOp::SDiv } else { SsaBinOp::UDiv },
                    BinOp::Mod => if is_signed { SsaBinOp::SRem } else { SsaBinOp::URem },
                    BinOp::BitAnd | BinOp::And => SsaBinOp::BitAnd,
                    BinOp::BitOr | BinOp::Or => SsaBinOp::BitOr,
                    BinOp::BitXor => SsaBinOp::BitXor,
                    BinOp::Shl => SsaBinOp::Shl,
                    BinOp::Shr => if is_signed { SsaBinOp::AShr } else { SsaBinOp::Shr },
                    BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                        return Err("comparison reached integer arithmetic lowering".to_string());
                    }
                    BinOp::Implies => {
                        return Err("implication `=>` is only valid in specifications and proofs".to_string());
                    }
                };
                let dst = self.new_val();
                self.emit(SsaInst::BinOp { dst, op: sop, lhs: l, rhs: r });
                if sub64 {
                    let need_norm = match op {
                        BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Shl => true,
                        BinOp::Div | BinOp::Mod => is_signed,
                        _ => false,
                    };
                    if need_norm {
                        return Ok(Some(self.emit_int_norm(dst, &op_ty)));
                    }
                }
                Ok(Some(dst))
            }
            ExprKind::Field { base, field } => {
                // `b.len` / `b.cap` on `Buf<T>` OR `s.buf.len` / `a.b.buf.len` / `entries[i].buf.len`!
                if field == "len" || field == "cap" {
                    if let Ok((base_ptr, base_word, _)) = self.lower_buf_loc(base) {
                        let idx = self.const_i64(base_word + if field == "len" { 1 } else { 2 });
                        let dst = self.new_val();
                        self.emit(SsaInst::MemLoadU64 { dst, ptr: base_ptr, idx });
                        return Ok(Some(dst));
                    }
                }
                // `s.slice_field.len` / `entries[i].slice_field.len` on a borrowed `Slice<T>`/`Str` struct field!
                if field == "len" {
                    if let Some((sptr, word_off, _)) = self.lower_slice_field_loc(base) {
                        let idx = self.const_i64(word_off + 1);
                        let dst = self.new_val();
                        self.emit(SsaInst::MemLoadU64 { dst, ptr: sptr, idx });
                        return Ok(Some(dst));
                    }
                    if let ExprKind::Var(bname) = &base.kind {
                        match self.vars.get(bname).cloned() {
                            Some(VarLoc::Slice(_, len_slot, _)) => {
                                let dst = self.new_val();
                                self.emit(SsaInst::SlotLoad { dst, slot: len_slot, ty: SsaTy::I64 });
                                return Ok(Some(dst));
                            }
                            Some(VarLoc::InoutSlice(cell_slot, _)) => {
                                let cell = self.new_val();
                                self.emit(SsaInst::SlotLoad { dst: cell, slot: cell_slot, ty: SsaTy::Ptr });
                                let c1 = self.const_i64(1);
                                let dst = self.new_val();
                                self.emit(SsaInst::MemLoadU64 { dst, ptr: cell, idx: c1 });
                                return Ok(Some(dst));
                            }
                            Some(VarLoc::ArrayPtr(_, _)) => {
                                if let Some(Ty::Array(_, arr_len)) = self.var_tys.get(bname) {
                                    return Ok(Some(self.const_i64(*arr_len as u64)));
                                }
                            }
                            _ => {}
                        }
                    }
                }
                // General recursive handling for:
                // - ANY struct field read (`s.f`, `a.b.c.d`, `self.entries[i].sp.file`, `(*bx).sp.file`, `f().x`)
                // - `.len` / `.cap` on any slice/str/array/buf expression
                let base_ty = self.infer_expr_ty(base);
                match (&base_ty, field.as_str()) {
                    (Ty::Struct(sname), _) => {
                        let sinfo = self
                            .checked
                            .structs
                            .get(sname)
                            .ok_or_else(|| format!("unknown struct `{sname}`"))?
                            .clone();
                        let (fi, (_, fty, _)) = sinfo
                            .fields
                            .iter()
                            .enumerate()
                            .find(|(_, (n, _, _))| n == field)
                            .ok_or_else(|| format!("unknown field `{sname}.{field}`"))?;
                        let word_off = struct_field_word_off_checked(self.checked, sname, fi) as u64;
                        let ptr = self.lower_struct_base_ptr(base, sname)?;
                        if matches!(fty, Ty::Buf(_) | Ty::Struct(_) | Ty::Enum(_) | Ty::Array(_, _)) {
                            let hdr = self.lower_buf_hdr_ptr(ptr, word_off);
                            return Ok(Some(hdr));
                        }
                        let idx = self.const_i64(word_off);
                        let raw = self.new_val();
                        self.emit(SsaInst::MemLoadU64 { dst: raw, ptr, idx });
                        let dst = self.unpack_field_from_u64(fty, raw);
                        Ok(Some(dst))
                    }
                    (Ty::SliceU8 | Ty::Slice(_) | Ty::Str, "len") => {
                        let (_, len_v) = self.lower_slice_expr(base)?;
                        Ok(Some(len_v))
                    }
                    (Ty::Array(_, arr_len), "len") => Ok(Some(self.const_i64(*arr_len as u64))),
                    (Ty::Buf(elem_ty), "len" | "cap") => {
                        let hdr = self.lower_buf_hdr_value(base, elem_ty)?;
                        let idx = self.const_i64(if field == "len" { 1 } else { 2 });
                        let dst = self.new_val();
                        self.emit(SsaInst::MemLoadU64 { dst, ptr: hdr, idx });
                        Ok(Some(dst))
                    }
                    _ => Err(format!("unsupported field `.{field}` on `{base_ty}`")),
                }
            }
            ExprKind::Index { base, index } => {
                let idx0 = self.lower_expr_scalar(index)?.ok_or("index void")?;
                let idx_slot = self.new_slot(SsaTy::I64);
                self.emit(SsaInst::SlotStore { slot: idx_slot, val: idx0 });
                // Support standalone `b[i]`, `s.buf[i]`, `a.b.buf[i]`, `entries[i].xs[j]`, `(*bx).buf[i]`!
                if let Ok((base_ptr, base_word, elem_ty)) = self.lower_buf_loc(base) {
                    let w0 = self.const_i64(base_word);
                    let data_p = self.new_val();
                    self.emit(SsaInst::MemLoadU64 { dst: data_p, ptr: base_ptr, idx: w0 });
                    let idx = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: idx, slot: idx_slot, ty: SsaTy::I64 });
                    let dst = self.emit_typed_load(&elem_ty, data_p, idx);
                    return Ok(Some(dst));
                }
                // Support indexing into a borrowed `Slice<T>` struct field (`r.schema[i]`, `entries[i].sl[j]`)!
                if let Some((sptr, word_off, elem_ty)) = self.lower_slice_field_loc(base) {
                    let w0 = self.const_i64(word_off);
                    let data_p = self.new_val();
                    self.emit(SsaInst::MemLoadU64 { dst: data_p, ptr: sptr, idx: w0 });
                    let idx = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: idx, slot: idx_slot, ty: SsaTy::I64 });
                    let dst = self.emit_typed_load(&elem_ty, data_p, idx);
                    return Ok(Some(dst));
                }
                // Support indexing into a fixed-size `[N]T` struct field (`s.buf[i]`, `s.nested.arr[i]`, `buf[k].arr[i]`)!
                if let Some((sptr, word_off, elem_ty, _)) = self.lower_array_field_loc(base) {
                    let arr_p = self.lower_buf_hdr_ptr(sptr, word_off);
                    let idx = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: idx, slot: idx_slot, ty: SsaTy::I64 });
                    let dst = self.emit_typed_load(&elem_ty, arr_p, idx);
                    return Ok(Some(dst));
                }
                if let ExprKind::Var(bname) = &base.kind {
                    match self.vars.get(bname).cloned() {
                        Some(VarLoc::Slice(ptr_slot, _, elem_ty))
                        | Some(VarLoc::ArrayPtr(ptr_slot, elem_ty)) => {
                            let pty = self.slots[ptr_slot.0 as usize];
                            let ptr = self.new_val();
                            self.emit(SsaInst::SlotLoad { dst: ptr, slot: ptr_slot, ty: pty });
                            let idx = self.new_val();
                            self.emit(SsaInst::SlotLoad { dst: idx, slot: idx_slot, ty: SsaTy::I64 });
                            let dst = self.emit_typed_load(&elem_ty, ptr, idx);
                            return Ok(Some(dst));
                        }
                        Some(VarLoc::InoutSlice(cell_slot, elem_ty)) => {
                            let cell = self.new_val();
                            self.emit(SsaInst::SlotLoad { dst: cell, slot: cell_slot, ty: SsaTy::Ptr });
                            let c0 = self.const_i64(0);
                            let ptr = self.new_val();
                            self.emit(SsaInst::MemLoadU64 { dst: ptr, ptr: cell, idx: c0 });
                            let idx = self.new_val();
                            self.emit(SsaInst::SlotLoad { dst: idx, slot: idx_slot, ty: SsaTy::I64 });
                            let dst = self.emit_typed_load(&elem_ty, ptr, idx);
                            return Ok(Some(dst));
                        }
                        None => {
                            if let Some((Ty::Array(elem_ty, arr_len), cexpr)) =
                                self.checked.consts.get(bname).cloned()
                            {
                                if let Some(ro_p) =
                                    self.try_lower_const_array_ptr(&cexpr, &elem_ty, arr_len)
                                {
                                    let idx = self.new_val();
                                    self.emit(SsaInst::SlotLoad { dst: idx, slot: idx_slot, ty: SsaTy::I64 });
                                    let dst = self.emit_typed_load(&elem_ty, ro_p, idx);
                                    return Ok(Some(dst));
                                }
                                let bytes = self.array_sret_bytes(&elem_ty, arr_len);
                                let tmp = self.new_val();
                                self.emit(SsaInst::Alloca { dst: tmp, bytes });
                                let tmp_slot = self.new_slot(SsaTy::Ptr);
                                self.emit(SsaInst::SlotStore { slot: tmp_slot, val: tmp });
                                self.lower_array_into(&cexpr, &elem_ty, arr_len, tmp)?;
                                let ptr = self.new_val();
                                self.emit(SsaInst::SlotLoad { dst: ptr, slot: tmp_slot, ty: SsaTy::Ptr });
                                let idx = self.new_val();
                                self.emit(SsaInst::SlotLoad { dst: idx, slot: idx_slot, ty: SsaTy::I64 });
                                let dst = self.emit_typed_load(&elem_ty, ptr, idx);
                                return Ok(Some(dst));
                            }
                            return Err(format!("cannot index `{bname}` in general SSA"));
                        }
                        _ => return Err(format!("cannot index `{bname}` in general SSA")),
                    }
                }
                match self.infer_expr_ty(base) {
                    Ty::SliceU8 | Ty::Str => {
                        let (data_p, _) = self.lower_slice_expr(base)?;
                        let idx = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: idx, slot: idx_slot, ty: SsaTy::I64 });
                        let dst = self.emit_typed_load(&Ty::U8, data_p, idx);
                        Ok(Some(dst))
                    }
                    Ty::Slice(elem_ty) => {
                        let (data_p, _) = self.lower_slice_expr(base)?;
                        let idx = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: idx, slot: idx_slot, ty: SsaTy::I64 });
                        let dst = self.emit_typed_load(&elem_ty, data_p, idx);
                        Ok(Some(dst))
                    }
                    Ty::Buf(elem_ty) => {
                        let hdr = self.lower_buf_hdr_value(base, &elem_ty)?;
                        let c0 = self.const_i64(0);
                        let data_p = self.new_val();
                        self.emit(SsaInst::MemLoadU64 { dst: data_p, ptr: hdr, idx: c0 });
                        let idx = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: idx, slot: idx_slot, ty: SsaTy::I64 });
                        let dst = self.emit_typed_load(&elem_ty, data_p, idx);
                        Ok(Some(dst))
                    }
                    Ty::Array(elem_ty, arr_len) => {
                        if let Some(ro_p) = self.try_lower_const_array_ptr(base, &elem_ty, arr_len) {
                            let idx = self.new_val();
                            self.emit(SsaInst::SlotLoad { dst: idx, slot: idx_slot, ty: SsaTy::I64 });
                            let dst = self.emit_typed_load(&elem_ty, ro_p, idx);
                            return Ok(Some(dst));
                        }
                        let bytes = self.array_sret_bytes(&elem_ty, arr_len);
                        let tmp = self.new_val();
                        self.emit(SsaInst::Alloca { dst: tmp, bytes });
                        let tmp_slot = self.new_slot(SsaTy::Ptr);
                        self.emit(SsaInst::SlotStore { slot: tmp_slot, val: tmp });
                        self.lower_array_into(base, &elem_ty, arr_len, tmp)?;
                        let ptr = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: ptr, slot: tmp_slot, ty: SsaTy::Ptr });
                        let idx = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: idx, slot: idx_slot, ty: SsaTy::I64 });
                        let dst = self.emit_typed_load(&elem_ty, ptr, idx);
                        Ok(Some(dst))
                    }
                    _ => Err("complex index base not supported".to_string()),
                }
            }
            ExprKind::Deref(inner) => {
                let inner_ty = match self.infer_expr_ty(inner) {
                    Ty::Box(t) => *t,
                    _ => Ty::U64,
                };
                Ok(Some(self.lower_box_load_scalar(inner, &inner_ty, false)?))
            }
            ExprKind::Try(inner) => self.lower_try_scalar(inner, expected),
            ExprKind::Match { scrutinee, arms } => {
                let it = self.infer_expr_ty(expr);
                let target = match it {
                    Ty::Void => MatchTarget::Void,
                    Ty::Box(_) => MatchTarget::Box,
                    _ => {
                        let st = expected.unwrap_or_else(|| ty_to_ssa_scalar(&it));
                        if st == SsaTy::Void { MatchTarget::Void } else { MatchTarget::Scalar(st) }
                    }
                };
                self.lower_match_generic(scrutinee, arms, target)
            }
            ExprKind::MethodCall { receiver, method, args, .. } => {
                if let Ty::Box(inner_ty) = self.infer_expr_ty(receiver) {
                    match method.as_str() {
                        "get" | "as_ref" => {
                            return Ok(Some(self.lower_box_load_scalar(receiver, &inner_ty, false)?));
                        }
                        "unbox" => {
                            if let ExprKind::Var(vn) = &receiver.kind {
                                self.mark_moved(vn);
                            }
                            return Ok(Some(self.lower_box_load_scalar(receiver, &inner_ty, true)?));
                        }
                        "set" => {
                            self.lower_box_set(receiver, &args[0].expr, &inner_ty)?;
                            return Ok(None);
                        }
                        "free" => {
                            if let ExprKind::Var(vn) = &receiver.kind {
                                self.mark_moved(vn);
                            }
                            self.lower_box_free(receiver, &inner_ty)?;
                            return Ok(None);
                        }
                        _ => {}
                    }
                }
                if let ExprKind::Var(ns) = &receiver.kind {
                    if ns == "Clock" && method == "now_ns" {
                        let dst = self.new_val();
                        self.emit(SsaInst::ClockNowNs { dst });
                        return Ok(Some(dst));
                    }
                    if ns == "Fs" && method == "print_u64" {
                        let v = self.lower_expr_scalar(&args[0].expr)?.ok_or("print_u64 arg void")?;
                        self.emit(SsaInst::PrintU64 { val: v });
                        return Ok(None);
                    }
                    if ns == "Fs" && method == "print_f64" {
                        let rt = self.infer_expr_ty(&args[0].expr);
                        let v = self.lower_expr_typed(&args[0].expr, Some(SsaTy::F64))?.ok_or("print_f64 arg void")?;
                        let v64 = if rt == Ty::F32 {
                            let d = self.new_val();
                            self.emit(SsaInst::FCast { dst: d, kind: SsaFCastKind::F32ToF64, val: v });
                            d
                        } else {
                            v
                        };
                        self.emit(SsaInst::PrintF64 { val: v64 });
                        return Ok(None);
                    }
                    if ns == "Fs" && method == "print_str" {
                        let (ptr, len) = self.lower_slice_expr(&args[0].expr)?;
                        self.emit(SsaInst::PrintStr { ptr, len });
                        return Ok(None);
                    }
                    if ns == "Args" && method == "file_path" {
                        let dst = self.new_val();
                        self.emit(SsaInst::ArgvPath { dst });
                        return Ok(Some(dst));
                    }
                    if ns == "Args" && method == "threads" {
                        let dst = self.new_val();
                        self.emit(SsaInst::ArgvThreads { dst });
                        return Ok(Some(dst));
                    }
                    if ns == "Os" && matches!(method.as_str(), "is_macos" | "is_linux" | "is_windows") {
                        let os_v = self.new_val();
                        self.emit(SsaInst::TargetOs { dst: os_v });
                        let want = self.const_i64(match method.as_str() {
                            "is_macos" => 1,
                            "is_linux" => 2,
                            _ => 3,
                        });
                        let dst = self.new_val();
                        self.emit(SsaInst::BinOp { dst, op: SsaBinOp::Eq, lhs: os_v, rhs: want });
                        return Ok(Some(dst));
                    }
                    if ns == "Target" {
                        let val = match method.as_str() {
                            "is_x86_64" => u64::from(self.target.arch == TargetArch::X86_64),
                            "is_arm64" => u64::from(self.target.arch == TargetArch::Arm64),
                            "is_wasm32" => u64::from(self.target.arch == TargetArch::Wasm32),
                            "simd_bits" => self.target.simd_bits() as u64,
                            _ => return Err(format!("unknown Target method `{method}`")),
                        };
                        return Ok(Some(self.const_i64(val)));
                    }
                    if ns == "Cpu" {
                        let feat = match method.as_str() {
                            "has_avx2" => CpuFeatureKind::Avx2,
                            "has_avx512" => CpuFeatureKind::Avx512,
                            _ => return Err(format!("unknown Cpu method `{method}`")),
                        };
                        if self.target.arch != TargetArch::X86_64 {
                            return Ok(Some(self.const_i64(0)));
                        }
                        let dst = self.new_val();
                        self.emit(SsaInst::CpuFeature { dst, feature: feat });
                        return Ok(Some(dst));
                    }
                    if ns == "Ffi" {
                        match method.as_str() {
                            "dlopen" => {
                                let p = self.lower_data_ptr(&args[0].expr)?;
                                let flags = self.lower_expr_scalar(&args[1].expr)?.ok_or("dlopen flags void")?;
                                let dst = self.new_val();
                                self.emit(SsaInst::Call {
                                    dst: Some(dst),
                                    callee: "dlopen".to_string(),
                                    args: vec![p, flags],
                                    ret_ty: SsaTy::I64,
                                });
                                return Ok(Some(dst));
                            }
                            "dlsym" => {
                                let h = self.lower_expr_scalar(&args[0].expr)?.ok_or("dlsym handle void")?;
                                let p = self.lower_data_ptr(&args[1].expr)?;
                                let dst = self.new_val();
                                self.emit(SsaInst::Call {
                                    dst: Some(dst),
                                    callee: "dlsym".to_string(),
                                    args: vec![h, p],
                                    ret_ty: SsaTy::I64,
                                });
                                return Ok(Some(dst));
                            }
                            "dlclose" => {
                                let h = self.lower_expr_scalar(&args[0].expr)?.ok_or("dlclose handle void")?;
                                let dst = self.new_val();
                                self.emit(SsaInst::Call {
                                    dst: Some(dst),
                                    callee: "dlclose".to_string(),
                                    args: vec![h],
                                    ret_ty: SsaTy::I64,
                                });
                                return Ok(Some(dst));
                            }
                            "call0" | "call1" | "call2" | "call3" | "call4" | "call5" | "call6" => {
                                let fp = self.lower_expr_scalar(&args[0].expr)?.ok_or("Ffi.call fn_ptr void")?;
                                let mut cargs = Vec::with_capacity(args.len().saturating_sub(1));
                                for a in &args[1..] {
                                    let v = self.lower_expr_scalar(&a.expr)?.ok_or("Ffi.call arg void")?;
                                    cargs.push(v);
                                }
                                let dst = self.new_val();
                                self.emit(SsaInst::CallIndirect {
                                    dst: Some(dst),
                                    fn_ptr: fp,
                                    args: cargs,
                                    ret_ty: SsaTy::I64,
                                });
                                return Ok(Some(dst));
                            }
                            "call1_f64" | "call2_f64" => {
                                let fp = self.lower_expr_scalar(&args[0].expr)?.ok_or("Ffi.call_f64 fn_ptr void")?;
                                let mut cargs = Vec::with_capacity(args.len().saturating_sub(1));
                                for a in &args[1..] {
                                    let v = self.lower_expr_typed(&a.expr, Some(SsaTy::F64))?.ok_or("Ffi.call_f64 arg void")?;
                                    cargs.push(v);
                                }
                                let dst = self.new_val();
                                self.emit(SsaInst::CallIndirect {
                                    dst: Some(dst),
                                    fn_ptr: fp,
                                    args: cargs,
                                    ret_ty: SsaTy::F64,
                                });
                                return Ok(Some(dst));
                            }
                            "buf_ptr" => {
                                let (base_ptr, base_word, _) = self.lower_buf_loc(&args[0].expr)?;
                                let w0 = self.const_i64(base_word);
                                let dp = self.new_val();
                                self.emit(SsaInst::MemLoadU64 { dst: dp, ptr: base_ptr, idx: w0 });
                                return Ok(Some(dp));
                            }
                            "slice_ptr" => {
                                let dp = self.lower_data_ptr(&args[0].expr)?;
                                return Ok(Some(dp));
                            }
                            "fn_ptr" => {
                                let fp = self.lower_expr_scalar(&args[0].expr)?.ok_or("Ffi.fn_ptr arg void")?;
                                return Ok(Some(fp));
                            }
                            "read_u8" | "read_i8" | "read_u16" | "read_i16" | "read_u32" | "read_i32"
                            | "read_u64" | "read_i64" | "read_f32" | "read_f64" => {
                                let ptr = self.lower_expr_scalar(&args[0].expr)?.ok_or("Ffi.read ptr void")?;
                                let z = self.const_i64(0);
                                let raw = self.new_val();
                                match method.as_str() {
                                    "read_u8" | "read_i8" => {
                                        self.emit(SsaInst::MemLoadU8 { dst: raw, ptr, idx: z });
                                    }
                                    "read_u16" | "read_i16" => {
                                        self.emit(SsaInst::MemLoadU16 { dst: raw, ptr, idx: z });
                                    }
                                    "read_u32" | "read_i32" => {
                                        self.emit(SsaInst::MemLoadU32 { dst: raw, ptr, idx: z });
                                    }
                                    "read_u64" | "read_i64" => {
                                        self.emit(SsaInst::MemLoadU64 { dst: raw, ptr, idx: z });
                                    }
                                    "read_f32" => {
                                        self.emit(SsaInst::MemLoadF32 { dst: raw, ptr, idx: z });
                                    }
                                    "read_f64" => {
                                        self.emit(SsaInst::MemLoadF64 { dst: raw, ptr, idx: z });
                                    }
                                    _ => unreachable!(),
                                }
                                let res = match method.as_str() {
                                    "read_i8" => self.emit_int_norm(raw, &Ty::I8),
                                    "read_i16" => self.emit_int_norm(raw, &Ty::I16),
                                    "read_i32" => self.emit_int_norm(raw, &Ty::I32),
                                    _ => raw,
                                };
                                return Ok(Some(res));
                            }
                            "write_u8" | "write_i8" | "write_u16" | "write_i16" | "write_u32"
                            | "write_i32" | "write_u64" | "write_i64" | "write_f32" | "write_f64" => {
                                let ptr = self.lower_expr_scalar(&args[0].expr)?.ok_or("Ffi.write ptr void")?;
                                let exp = match method.as_str() {
                                    "write_f32" => Some(SsaTy::F32),
                                    "write_f64" => Some(SsaTy::F64),
                                    _ => Some(SsaTy::I64),
                                };
                                let val = self.lower_expr_typed(&args[1].expr, exp)?.ok_or("Ffi.write val void")?;
                                let z = self.const_i64(0);
                                match method.as_str() {
                                    "write_u8" | "write_i8" => {
                                        self.emit(SsaInst::MemStoreU8 { ptr, idx: z, val });
                                    }
                                    "write_u16" | "write_i16" => {
                                        self.emit(SsaInst::MemStoreU16 { ptr, idx: z, val });
                                    }
                                    "write_u32" | "write_i32" => {
                                        self.emit(SsaInst::MemStoreU32 { ptr, idx: z, val });
                                    }
                                    "write_u64" | "write_i64" => {
                                        self.emit(SsaInst::MemStoreU64 { ptr, idx: z, val });
                                    }
                                    "write_f32" => {
                                        self.emit(SsaInst::MemStoreF32 { ptr, idx: z, val });
                                    }
                                    "write_f64" => {
                                        self.emit(SsaInst::MemStoreF64 { ptr, idx: z, val });
                                    }
                                    _ => unreachable!(),
                                }
                                return Ok(None);
                            }
                            _ => {}
                        }
                    }
                }
                if let Some(mangled) = self.resolve_method_callee(receiver, method) {
                    let param_tys_opt: Option<Vec<(ParamMode, Ty)>> = self
                        .checked
                        .fns
                        .get(&mangled)
                        .map(|s| s.params.iter().map(|(m, _, t)| (*m, t.clone())).collect());
                    if let Some(ps) = &param_tys_opt {
                        if ps.first().is_some_and(|(m, _)| *m == ParamMode::Move) {
                            if let ExprKind::Var(vn) = &receiver.kind {
                                self.mark_moved(vn);
                            }
                        }
                    }
                    let lsig = self
                        .fn_sigs
                        .get(&mangled)
                        .cloned()
                        .ok_or_else(|| format!("unknown method `{mangled}`"))?;
                    let mut flat_args = Vec::new();
                    let buf_sret_slot = if lsig.sret_buf {
                        let sret = self.new_val();
                        self.emit(SsaInst::Alloca { dst: sret, bytes: 24 });
                        let ss = self.new_slot(SsaTy::I64);
                        self.emit(SsaInst::SlotStore { slot: ss, val: sret });
                        flat_args.push(sret);
                        Some((ss, SsaTy::I64))
                    } else if let Some((ref ety, len)) = lsig.sret_array {
                        let bytes = self.array_sret_bytes(ety, len);
                        let sret = self.new_val();
                        self.emit(SsaInst::Alloca { dst: sret, bytes });
                        let ss = self.new_slot(SsaTy::Ptr);
                        self.emit(SsaInst::SlotStore { slot: ss, val: sret });
                        flat_args.push(sret);
                        Some((ss, SsaTy::Ptr))
                    } else if let Some((_, nwords)) = &lsig.sret_enum {
                        let sret = self.new_val();
                        self.emit(SsaInst::Alloca { dst: sret, bytes: (*nwords * 8) as u32 });
                        flat_args.push(sret);
                        None
                    } else if let Some((_, nwords)) = &lsig.sret_struct {
                        let sret = self.new_val();
                        self.emit(SsaInst::Alloca { dst: sret, bytes: (*nwords * 8) as u32 });
                        flat_args.push(sret);
                        None
                    } else if lsig.sret_slice || lsig.sret_i128.is_some() {
                        let sret = self.new_val();
                        self.emit(SsaInst::Alloca { dst: sret, bytes: 16 });
                        flat_args.push(sret);
                        None
                    } else {
                        None
                    };
                    let writebacks = self.flatten_call_args_for_callee(
                        &mangled,
                        Some(receiver),
                        args,
                        &mut flat_args,
                    )?;
                    let ret_ty = lsig.ret;
                    let dst = if ret_ty == SsaTy::Void { None } else { Some(self.new_val()) };
                    self.emit_user_call(dst, mangled, flat_args, ret_ty);
                    self.emit_inout_writebacks(writebacks)?;
                    if let Some((ss, sty)) = buf_sret_slot {
                        let out = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: out, slot: ss, ty: sty });
                        return Ok(Some(out));
                    }
                    return Ok(dst);
                }
                match method.as_str() {
                    "wrapping_add" | "wrapping_sub" | "wrapping_mul" | "saturating_add" | "saturating_sub" => {
                        let rty = self.infer_expr_ty(receiver);
                        let a = self.lower_expr_scalar(receiver)?.ok_or("arith recv void")?;
                        let b = self.lower_expr_scalar(&args[0].expr)?.ok_or("arith arg void")?;
                        let a_n = self.emit_int_norm(a, &rty);
                        let b_n = self.emit_int_norm(b, &rty);
                        let dst = self.emit_wrapping_or_saturating(method, &rty, a_n, b_n);
                        Ok(Some(dst))
                    }
                    "free" => {
                        let rty = self.infer_expr_ty(receiver);
                        if matches!(rty, Ty::AtomicU32 | Ty::AtomicU64 | Ty::AtomicBool) {
                            if let ExprKind::Var(vn) = &receiver.kind {
                                self.mark_moved(vn);
                            }
                            let ptr = self.lower_expr_scalar(receiver)?.ok_or("atomic free ptr void")?;
                            self.emit(SsaInst::Free { ptr });
                            Ok(None)
                        } else {
                            let (base_ptr, base_word, elem_ty) = self.lower_buf_loc(receiver)?;
                            let hdr = self.lower_buf_hdr_ptr(base_ptr, base_word);
                            self.lower_buf_method(hdr, &elem_ty, method, args)
                        }
                    }
                    "push" | "pop" | "clear" | "fill" | "resize" | "extend_slice" => {
                        let (base_ptr, base_word, elem_ty) = self.lower_buf_loc(receiver)?;
                        let hdr = self.lower_buf_hdr_ptr(base_ptr, base_word);
                        self.lower_buf_method(hdr, &elem_ty, method, args)
                    }
                    "load" | "load_acquire" => {
                        let rty = self.infer_expr_ty(receiver);
                        let width = match rty {
                            Ty::AtomicU64 => AtomicWidth::W64,
                            Ty::AtomicU32 | Ty::AtomicBool => AtomicWidth::W32,
                            _ => return Err(format!("unsupported `.{method}` on `{rty}`")),
                        };
                        let ord = if method == "load_acquire" {
                            AtomicOrdering::Acquire
                        } else {
                            AtomicOrdering::SeqCst
                        };
                        let ptr = self.lower_expr_scalar(receiver)?.ok_or("atomic load ptr void")?;
                        let dst = self.new_val();
                        self.emit(SsaInst::AtomicLoad { dst, ptr, width, ord });
                        Ok(Some(dst))
                    }
                    "store_release" => {
                        let rty = self.infer_expr_ty(receiver);
                        let width = match rty {
                            Ty::AtomicU64 => AtomicWidth::W64,
                            Ty::AtomicU32 | Ty::AtomicBool => AtomicWidth::W32,
                            _ => return Err(format!("unsupported `.store_release` on `{rty}`")),
                        };
                        let ptr = self.lower_expr_scalar(receiver)?.ok_or("atomic store ptr void")?;
                        let val = self.lower_expr_scalar(&args[0].expr)?.ok_or("atomic store val void")?;
                        self.emit(SsaInst::AtomicStore {
                            ptr,
                            val,
                            width,
                            ord: AtomicOrdering::Release,
                        });
                        Ok(None)
                    }
                    "fetch_add" | "fetch_sub" | "swap" => {
                        let rty = self.infer_expr_ty(receiver);
                        let width = match rty {
                            Ty::AtomicU64 => AtomicWidth::W64,
                            Ty::AtomicU32 | Ty::AtomicBool => AtomicWidth::W32,
                            _ => return Err(format!("unsupported `.{method}` on `{rty}`")),
                        };
                        let ptr = self.lower_expr_scalar(receiver)?.ok_or("atomic rmw ptr void")?;
                        let val = self.lower_expr_scalar(&args[0].expr)?.ok_or("atomic rmw val void")?;
                        let dst = self.new_val();
                        let ord = AtomicOrdering::SeqCst;
                        match method.as_str() {
                            "fetch_add" => self.emit(SsaInst::AtomicFetchAdd { dst, ptr, val, width, ord }),
                            "fetch_sub" => self.emit(SsaInst::AtomicFetchSub { dst, ptr, val, width, ord }),
                            _ => self.emit(SsaInst::AtomicSwap { dst, ptr, val, width, ord }),
                        }
                        Ok(Some(dst))
                    }
                    "compare_exchange" => {
                        let rty = self.infer_expr_ty(receiver);
                        let width = match rty {
                            Ty::AtomicU64 => AtomicWidth::W64,
                            Ty::AtomicU32 | Ty::AtomicBool => AtomicWidth::W32,
                            _ => return Err(format!("unsupported `.compare_exchange` on `{rty}`")),
                        };
                        let ptr = self.lower_expr_scalar(receiver)?.ok_or("atomic cas ptr void")?;
                        let expected = self.lower_expr_scalar(&args[0].expr)?.ok_or("atomic cas exp void")?;
                        let desired = self.lower_expr_scalar(&args[1].expr)?.ok_or("atomic cas des void")?;
                        let dst = self.new_val();
                        self.emit(SsaInst::AtomicCas {
                            dst,
                            ptr,
                            expected,
                            desired,
                            width,
                            ord: AtomicOrdering::SeqCst,
                        });
                        Ok(Some(dst))
                    }
                    "floor" | "ceil" | "round" | "trunc" | "abs" | "sqrt" => {
                        let rty = self.infer_expr_ty(receiver);
                        let fty = if rty == Ty::F32 || (rty == Ty::FloatLit && expected == Some(SsaTy::F32)) {
                            SsaTy::F32
                        } else {
                            SsaTy::F64
                        };
                        let v = self.lower_expr_typed(receiver, Some(fty))?.ok_or("unary fp recv void")?;
                        let op = match method.as_str() {
                            "floor" => SsaFUnaryOp::Floor,
                            "ceil" => SsaFUnaryOp::Ceil,
                            "round" => SsaFUnaryOp::Round,
                            "trunc" => SsaFUnaryOp::Trunc,
                            "abs" => SsaFUnaryOp::Abs,
                            _ => SsaFUnaryOp::Sqrt,
                        };
                        let dst = self.new_val();
                        self.emit(SsaInst::FUnary { dst, op, ty: fty, val: v });
                        Ok(Some(dst))
                    }
                    "swizzle" => {
                        let val = self.lower_expr_scalar(receiver)?.ok_or("swizzle recv void")?;
                        let idx = self.lower_expr_scalar(&args[0].expr)?.ok_or("swizzle idx void")?;
                        let dst = self.new_val();
                        self.emit(SsaInst::SimdSwizzle16 { dst, val, idx });
                        Ok(Some(dst))
                    }
                    "alignr" => {
                        let hi = self.lower_expr_scalar(receiver)?.ok_or("alignr recv void")?;
                        let lo = self.lower_expr_scalar(&args[0].expr)?.ok_or("alignr lo void")?;
                        let imm = match &args[1].expr.kind {
                            ExprKind::Int(v) if *v <= 16 => *v as u8,
                            _ => return Err("u8x16.alignr immediate must be an integer constant in 0..=16".to_string()),
                        };
                        let dst = self.new_val();
                        self.emit(SsaInst::SimdAlignr16 { dst, hi, lo, imm });
                        Ok(Some(dst))
                    }
                    "shr_s" => {
                        let kind = ty_to_vec_kind(&self.infer_expr_ty(receiver))
                            .ok_or("vector shr_s receiver is not i16x8")?;
                        let val = self.lower_expr_scalar(receiver)?.ok_or("shr_s recv void")?;
                        let shift = self.lower_expr_scalar(&args[0].expr)?.ok_or("shr_s shift void")?;
                        let dst = self.new_val();
                        self.emit(SsaInst::VecShrS { dst, kind, val, shift });
                        Ok(Some(dst))
                    }
                    "pack_u8_sat" => {
                        let lo = self.lower_expr_scalar(receiver)?.ok_or("pack_u8_sat recv void")?;
                        let hi = self.lower_expr_scalar(&args[0].expr)?.ok_or("pack_u8_sat arg void")?;
                        let dst = self.new_val();
                        self.emit(SsaInst::VecPackU8Sat { dst, lo, hi });
                        Ok(Some(dst))
                    }
                    "eq" => {
                        let a = self.lower_expr_scalar(receiver)?.ok_or("eq recv void")?;
                        let b = self.lower_expr_scalar(&args[0].expr)?.ok_or("eq arg void")?;
                        let dst = self.new_val();
                        self.emit(SsaInst::SimdEq16 { dst, a, b });
                        Ok(Some(dst))
                    }
                    "count" | "popcount" => {
                        let m = self.lower_expr_scalar(receiver)?.ok_or("count recv void")?;
                        let dst = self.new_val();
                        self.emit(SsaInst::SimdCountMask16 { dst, mask: m });
                        Ok(Some(dst))
                    }
                    "any_nonzero" => {
                        let kind = ty_to_vec_kind(&self.infer_expr_ty(receiver))
                            .unwrap_or(VecKind::U8x16);
                        let v = self.lower_expr_scalar(receiver)?.ok_or("any_nonzero recv void")?;
                        let dst = self.new_val();
                        if kind == VecKind::U8x16 {
                            self.emit(SsaInst::SimdAnyNonzero16 { dst, val: v });
                        } else {
                            self.emit(SsaInst::VecAnyNonzero { dst, kind, val: v });
                        }
                        Ok(Some(dst))
                    }
                    "add" | "sub" | "mul" | "div" | "min" | "max" | "avg" | "or" | "and" | "xor" => {
                        let kind = ty_to_vec_kind(&self.infer_expr_ty(receiver))
                            .ok_or("vector arith receiver is not a SIMD vector")?;
                        let a = self.lower_expr_scalar(receiver)?.ok_or("vec lhs void")?;
                        let b = self.lower_expr_scalar(&args[0].expr)?.ok_or("vec rhs void")?;
                        let op = match method.as_str() {
                            "add" => SsaFBinOp::Add,
                            "sub" => SsaFBinOp::Sub,
                            "div" => SsaFBinOp::Div,
                            "min" => SsaFBinOp::Min,
                            "max" => SsaFBinOp::Max,
                            "avg" => SsaFBinOp::Avg,
                            "or" => SsaFBinOp::BitOr,
                            "and" => SsaFBinOp::BitAnd,
                            "xor" => SsaFBinOp::BitXor,
                            _ => SsaFBinOp::Mul,
                        };
                        let dst = self.new_val();
                        self.emit(SsaInst::VecBinOp { dst, kind, op, lhs: a, rhs: b });
                        Ok(Some(dst))
                    }
                    "fma" => {
                        let kind = ty_to_vec_kind(&self.infer_expr_ty(receiver))
                            .ok_or("vector fma receiver is not a SIMD vector")?;
                        let acc = self.lower_expr_scalar(receiver)?.ok_or("vec fma acc void")?;
                        let a = self.lower_expr_scalar(&args[0].expr)?.ok_or("vec fma a void")?;
                        let b = self.lower_expr_scalar(&args[1].expr)?.ok_or("vec fma b void")?;
                        let dst = self.new_val();
                        self.emit(SsaInst::VecFma { dst, kind, acc, a, b });
                        Ok(Some(dst))
                    }
                    "hsum" => {
                        let kind = ty_to_vec_kind(&self.infer_expr_ty(receiver))
                            .ok_or("vector hsum receiver is not a SIMD vector")?;
                        let v = self.lower_expr_scalar(receiver)?.ok_or("vec hsum recv void")?;
                        let dst = self.new_val();
                        self.emit(SsaInst::VecHsum { dst, kind, val: v });
                        Ok(Some(dst))
                    }
                    "store" => {
                        let rty = self.infer_expr_ty(receiver);
                        if matches!(rty, Ty::AtomicU32 | Ty::AtomicU64 | Ty::AtomicBool) {
                            let width = if rty == Ty::AtomicU64 {
                                AtomicWidth::W64
                            } else {
                                AtomicWidth::W32
                            };
                            let ptr = self.lower_expr_scalar(receiver)?.ok_or("atomic store ptr void")?;
                            let val = self.lower_expr_scalar(&args[0].expr)?.ok_or("atomic store val void")?;
                            self.emit(SsaInst::AtomicStore {
                                ptr,
                                val,
                                width,
                                ord: AtomicOrdering::SeqCst,
                            });
                            Ok(None)
                        } else {
                            let kind = ty_to_vec_kind(&rty)
                                .ok_or("vector store receiver is not a SIMD vector")?;
                            let v = self.lower_expr_scalar(receiver)?.ok_or("vec store val void")?;
                            let ptr = self.lower_data_ptr(&args[0].expr)?;
                            let idx = self.lower_expr_scalar(&args[1].expr)?.ok_or("vec store idx void")?;
                            self.emit(SsaInst::VecStore { kind, ptr, idx, val: v });
                            Ok(None)
                        }
                    }
                    "load_u64_le" | "load_u32_le" => {
                        let base = self.lower_data_ptr(receiver)?;
                        let idx = self.lower_expr_scalar(&args[0].expr)?.ok_or("load_u*_le idx void")?;
                        let ptr = self.new_val();
                        self.emit(SsaInst::BinOp { dst: ptr, op: SsaBinOp::Add, lhs: base, rhs: idx });
                        let zero = self.new_val();
                        self.emit(SsaInst::ConstI64 { dst: zero, val: 0 });
                        let dst = self.new_val();
                        if method == "load_u64_le" {
                            self.emit(SsaInst::MemLoadU64 { dst, ptr, idx: zero });
                        } else {
                            self.emit(SsaInst::MemLoadU32 { dst, ptr, idx: zero });
                        }
                        Ok(Some(dst))
                    }
                    "store_u64_le" | "store_u32_le" => {
                        let base = self.lower_data_ptr(receiver)?;
                        let idx = self.lower_expr_scalar(&args[0].expr)?.ok_or("store_u*_le idx void")?;
                        let val = self.lower_expr_scalar(&args[1].expr)?.ok_or("store_u*_le val void")?;
                        let ptr = self.new_val();
                        self.emit(SsaInst::BinOp { dst: ptr, op: SsaBinOp::Add, lhs: base, rhs: idx });
                        let zero = self.new_val();
                        self.emit(SsaInst::ConstI64 { dst: zero, val: 0 });
                        if method == "store_u64_le" {
                            self.emit(SsaInst::MemStoreU64 { ptr, idx: zero, val });
                        } else {
                            self.emit(SsaInst::MemStoreU32 { ptr, idx: zero, val });
                        }
                        Ok(None)
                    }
                    "count_eq" => {
                        let kind = ty_to_vec_kind(&self.infer_expr_ty(receiver))
                            .ok_or("vector count_eq receiver is not u8x16/u8x32/u8x64")?;
                        let a = self.lower_expr_scalar(receiver)?.ok_or("vec count_eq a void")?;
                        let b = self.lower_expr_scalar(&args[0].expr)?.ok_or("vec count_eq b void")?;
                        let dst = self.new_val();
                        if kind == VecKind::U8x16 {
                            let mask = self.new_val();
                            self.emit(SsaInst::SimdEq16 { dst: mask, a, b });
                            self.emit(SsaInst::SimdCountMask16 { dst, mask });
                        } else {
                            self.emit(SsaInst::VecCountEq { dst, kind, a, b });
                        }
                        Ok(Some(dst))
                    }
                    "eq_mask" => {
                        let kind = ty_to_vec_kind(&self.infer_expr_ty(receiver))
                            .ok_or("vector eq_mask receiver is not u8x16/u8x32/u8x64")?;
                        let a = self.lower_expr_scalar(receiver)?.ok_or("vec eq_mask a void")?;
                        let b = self.lower_expr_scalar(&args[0].expr)?.ok_or("vec eq_mask b void")?;
                        let dst = self.new_val();
                        self.emit(SsaInst::VecEqMask { dst, kind, a, b });
                        Ok(Some(dst))
                    }
                    "movemask" => {
                        let kind = ty_to_vec_kind(&self.infer_expr_ty(receiver))
                            .ok_or("vector movemask receiver is not u8x16/u8x32/u8x64")?;
                        let val = self.lower_expr_scalar(receiver)?.ok_or("vec movemask val void")?;
                        let dst = self.new_val();
                        self.emit(SsaInst::VecMoveMask { dst, kind, val });
                        Ok(Some(dst))
                    }
                    "trailing_zeros" => {
                        let val = self.lower_expr_scalar(receiver)?.ok_or("trailing_zeros recv void")?;
                        let dst = self.new_val();
                        self.emit(SsaInst::Ctz64 { dst, val });
                        Ok(Some(dst))
                    }
                    _ => Err(format!("unsupported method `{method}` in general SSA")),
                }
            }
            ExprKind::Call { callee, type_args, args } => match callee.as_str() {
                "fmt" | "fmt_ln" => {
                    self.lower_fmt_call(callee == "fmt_ln", args)?;
                    Ok(None)
                }
                "consume" => {
                    // Explicit zero-cost linear-struct destructor boundary (enforced by flint-check).
                    if let Some(a0) = args.first() {
                        if let ExprKind::Var(vn) = &a0.expr.kind {
                            self.mark_moved(vn);
                        }
                    }
                    Ok(None)
                }
                "eq" => Ok(Some(self.lower_structural_eq(&args[0].expr, &args[1].expr)?)),
                "cmp_ord" => Ok(Some(self.lower_structural_cmp(&args[0].expr, &args[1].expr)?)),
                "fast_hash_of" => Ok(Some(self.lower_fast_hash(&args[0].expr)?)),
                "hash_of" => {
                    let k0 = self.const_i64(0x0706_0504_0302_0100);
                    let k1 = self.const_i64(0x0f0e_0d0c_0b0a_0908);
                    Ok(Some(self.lower_sip_hash(&args[0].expr, k0, k1)?))
                }
                "sip_hash_of" => {
                    let k0 = self.lower_expr_scalar(&args[1].expr)?.ok_or("sip k0 void")?;
                    let k1 = self.lower_expr_scalar(&args[2].expr)?.ok_or("sip k1 void")?;
                    Ok(Some(self.lower_sip_hash(&args[0].expr, k0, k1)?))
                }
                "Box::new" => {
                    let inner_ty = type_args
                        .first()
                        .and_then(|te| resolve_type_expr_ssa(te, self.checked))
                        .unwrap_or_else(|| self.infer_expr_ty(&args[0].expr));
                    Ok(Some(self.lower_box_new(&args[0].expr, &inner_ty)?))
                }
                c if buf_ctor_elem_ty_with_args(c, type_args, self.checked).is_some() => {
                    let elem_ty = buf_ctor_elem_ty_with_args(c, type_args, self.checked).unwrap();
                    let hdr = self.lower_buf_ctor(c, args, &elem_ty)?;
                    Ok(Some(hdr))
                }
                "__mem_alloc" => {
                    let sz = self.lower_expr_scalar(&args[0].expr)?.ok_or("alloc sz void")?;
                    let dst = self.new_val();
                    self.emit(SsaInst::Alloc { dst, size: sz });
                    Ok(Some(dst))
                }
                "__mem_free" => {
                    let p = self.lower_expr_scalar(&args[0].expr)?.ok_or("free ptr void")?;
                    self.emit(SsaInst::Free { ptr: p });
                    Ok(None)
                }
                "__mem_load_u8" => {
                    let p = self.lower_expr_scalar(&args[0].expr)?.ok_or("ptr void")?;
                    let i = self.lower_expr_scalar(&args[1].expr)?.ok_or("idx void")?;
                    let dst = self.new_val();
                    self.emit(SsaInst::MemLoadU8 { dst, ptr: p, idx: i });
                    Ok(Some(dst))
                }
                "__mem_load_u32" => {
                    let p = self.lower_expr_scalar(&args[0].expr)?.ok_or("ptr void")?;
                    let i = self.lower_expr_scalar(&args[1].expr)?.ok_or("idx void")?;
                    let dst = self.new_val();
                    self.emit(SsaInst::MemLoadU32 { dst, ptr: p, idx: i });
                    Ok(Some(dst))
                }
                "__mem_load_u64" => {
                    let p = self.lower_expr_scalar(&args[0].expr)?.ok_or("ptr void")?;
                    let i = self.lower_expr_scalar(&args[1].expr)?.ok_or("idx void")?;
                    let dst = self.new_val();
                    self.emit(SsaInst::MemLoadU64 { dst, ptr: p, idx: i });
                    Ok(Some(dst))
                }
                "__mem_store_u8" => {
                    let p = self.lower_expr_scalar(&args[0].expr)?.ok_or("ptr void")?;
                    let i = self.lower_expr_scalar(&args[1].expr)?.ok_or("idx void")?;
                    let v = self.lower_expr_scalar(&args[2].expr)?.ok_or("val void")?;
                    self.emit(SsaInst::MemStoreU8 { ptr: p, idx: i, val: v });
                    Ok(None)
                }
                "__mem_store_u32" => {
                    let p = self.lower_expr_scalar(&args[0].expr)?.ok_or("ptr void")?;
                    let i = self.lower_expr_scalar(&args[1].expr)?.ok_or("idx void")?;
                    let v = self.lower_expr_scalar(&args[2].expr)?.ok_or("val void")?;
                    self.emit(SsaInst::MemStoreU32 { ptr: p, idx: i, val: v });
                    Ok(None)
                }
                "__mem_store_u64" => {
                    let p = self.lower_expr_scalar(&args[0].expr)?.ok_or("ptr void")?;
                    let i = self.lower_expr_scalar(&args[1].expr)?.ok_or("idx void")?;
                    let v = self.lower_expr_scalar(&args[2].expr)?.ok_or("val void")?;
                    self.emit(SsaInst::MemStoreU64 { ptr: p, idx: i, val: v });
                    Ok(None)
                }
                "__slice_ptr" | "__str_ptr" => {
                    let (p, _) = self.lower_slice_expr(&args[0].expr)?;
                    Ok(Some(p))
                }
                "u8xN::lanes" => Ok(Some(self.const_i64(self.target.u8_lanes() as u64))),
                "f32xN::lanes" => Ok(Some(self.const_i64(self.target.f32_lanes() as u64))),
                "f64xN::lanes" => Ok(Some(self.const_i64(self.target.f64_lanes() as u64))),
                "u8x16::splat" => {
                    let b = self.lower_expr_scalar(&args[0].expr)?.ok_or("splat arg void")?;
                    let dst = self.new_val();
                    self.emit(SsaInst::SimdSplatU8 { dst, byte: b });
                    Ok(Some(dst))
                }
                "u8x16::load" => {
                    let ptr = self.lower_data_ptr(&args[0].expr)?;
                    let idx = self.lower_expr_scalar(&args[1].expr)?.ok_or("load idx void")?;
                    let dst = self.new_val();
                    self.emit(SsaInst::SimdLoad16 { dst, ptr, idx });
                    Ok(Some(dst))
                }
                "u8x16::swizzle" => {
                    let val = self.lower_expr_scalar(&args[0].expr)?.ok_or("swizzle val void")?;
                    let idx = self.lower_expr_scalar(&args[1].expr)?.ok_or("swizzle idx void")?;
                    let dst = self.new_val();
                    self.emit(SsaInst::SimdSwizzle16 { dst, val, idx });
                    Ok(Some(dst))
                }
                "u8x16::alignr" => {
                    let hi = self.lower_expr_scalar(&args[0].expr)?.ok_or("alignr hi void")?;
                    let lo = self.lower_expr_scalar(&args[1].expr)?.ok_or("alignr lo void")?;
                    let imm = match &args[2].expr.kind {
                        ExprKind::Int(v) if *v <= 16 => *v as u8,
                        _ => return Err("u8x16::alignr immediate must be an integer constant in 0..=16".to_string()),
                    };
                    let dst = self.new_val();
                    self.emit(SsaInst::SimdAlignr16 { dst, hi, lo, imm });
                    Ok(Some(dst))
                }
                "AtomicU32::new" | "AtomicU64::new" | "AtomicBool::new" => {
                    let init_v = self.lower_expr_scalar(&args[0].expr)?.ok_or("atomic init void")?;
                    let sz = self.const_i64(8);
                    let ptr = self.new_val();
                    self.emit(SsaInst::Alloc { dst: ptr, size: sz });
                    let zero = self.const_i64(0);
                    let z_val = self.const_i64(0);
                    self.emit(SsaInst::MemStoreU64 { ptr, idx: zero, val: z_val });
                    let width = if callee == "AtomicU64::new" {
                        AtomicWidth::W64
                    } else {
                        AtomicWidth::W32
                    };
                    self.emit(SsaInst::AtomicStore {
                        ptr,
                        val: init_v,
                        width,
                        ord: AtomicOrdering::SeqCst,
                    });
                    Ok(Some(ptr))
                }
                c if vec_splat_kind(c, self.target).is_some() => {
                    let kind = vec_splat_kind(c, self.target).unwrap();
                    let val = self.lower_expr_typed(&args[0].expr, Some(kind.elem_ty()))?.ok_or("vec splat arg void")?;
                    let dst = self.new_val();
                    if kind == VecKind::U8x16 {
                        self.emit(SsaInst::SimdSplatU8 { dst, byte: val });
                    } else {
                        self.emit(SsaInst::VecSplat { dst, kind, val });
                    }
                    Ok(Some(dst))
                }
                c if vec_load_kind(c, self.target).is_some() => {
                    let kind = vec_load_kind(c, self.target).unwrap();
                    let ptr = self.lower_data_ptr(&args[0].expr)?;
                    let idx = self.lower_expr_scalar(&args[1].expr)?.ok_or("vec load idx void")?;
                    let dst = self.new_val();
                    if kind == VecKind::U8x16 {
                        self.emit(SsaInst::SimdLoad16 { dst, ptr, idx });
                    } else {
                        self.emit(SsaInst::VecLoad { dst, kind, ptr, idx });
                    }
                    Ok(Some(dst))
                }
                "sqrt" | "abs" | "floor" | "ceil" | "round" | "trunc" => {
                    let at = self.infer_expr_ty(&args[0].expr);
                    let fty = if at == Ty::F32 || (at == Ty::FloatLit && expected == Some(SsaTy::F32)) {
                        SsaTy::F32
                    } else {
                        SsaTy::F64
                    };
                    let v = self.lower_expr_typed(&args[0].expr, Some(fty))?.ok_or("unary fp arg void")?;
                    let op = match callee.as_str() {
                        "sqrt" => SsaFUnaryOp::Sqrt,
                        "abs" => SsaFUnaryOp::Abs,
                        "floor" => SsaFUnaryOp::Floor,
                        "ceil" => SsaFUnaryOp::Ceil,
                        "round" => SsaFUnaryOp::Round,
                        _ => SsaFUnaryOp::Trunc,
                    };
                    let dst = self.new_val();
                    self.emit(SsaInst::FUnary { dst, op, ty: fty, val: v });
                    Ok(Some(dst))
                }
                "fma" => {
                    let t0 = self.infer_expr_ty(&args[0].expr);
                    let t1 = self.infer_expr_ty(&args[1].expr);
                    let t2 = self.infer_expr_ty(&args[2].expr);
                    let fty = if t0 == Ty::F32
                        || t1 == Ty::F32
                        || t2 == Ty::F32
                        || expected == Some(SsaTy::F32)
                    {
                        SsaTy::F32
                    } else {
                        SsaTy::F64
                    };
                    let a = self.lower_expr_typed(&args[0].expr, Some(fty))?.ok_or("fma a void")?;
                    let b = self.lower_expr_typed(&args[1].expr, Some(fty))?.ok_or("fma b void")?;
                    let c = self.lower_expr_typed(&args[2].expr, Some(fty))?.ok_or("fma c void")?;
                    let dst = self.new_val();
                    self.emit(SsaInst::FMadd { dst, ty: fty, a, b, c });
                    Ok(Some(dst))
                }
                "f32_to_bits" => {
                    let v = self.lower_expr_typed(&args[0].expr, Some(SsaTy::F32))?.ok_or("f32_to_bits void")?;
                    let dst = self.new_val();
                    self.emit(SsaInst::FCast { dst, kind: SsaFCastKind::F32ToBits, val: v });
                    Ok(Some(dst))
                }
                "f32_from_bits" => {
                    let v = self.lower_expr_scalar(&args[0].expr)?.ok_or("f32_from_bits void")?;
                    let dst = self.new_val();
                    self.emit(SsaInst::FCast { dst, kind: SsaFCastKind::BitsToF32, val: v });
                    Ok(Some(dst))
                }
                "f64_to_bits" => {
                    let v = self.lower_expr_typed(&args[0].expr, Some(SsaTy::F64))?.ok_or("f64_to_bits void")?;
                    let dst = self.new_val();
                    self.emit(SsaInst::FCast { dst, kind: SsaFCastKind::F64ToBits, val: v });
                    Ok(Some(dst))
                }
                "trailing_zeros" => {
                    let val = self.lower_expr_scalar(&args[0].expr)?.ok_or("trailing_zeros arg void")?;
                    let dst = self.new_val();
                    self.emit(SsaInst::Ctz64 { dst, val });
                    Ok(Some(dst))
                }
                "f64_from_bits" => {
                    let v = self.lower_expr_scalar(&args[0].expr)?.ok_or("f64_from_bits void")?;
                    let dst = self.new_val();
                    self.emit(SsaInst::FCast { dst, kind: SsaFCastKind::BitsToF64, val: v });
                    Ok(Some(dst))
                }
                "wrapping_add" | "wrapping_sub" | "wrapping_mul" | "saturating_add" | "saturating_sub" => {
                    let ta = self.infer_expr_ty(&args[0].expr);
                    let tb = self.infer_expr_ty(&args[1].expr);
                    let ty = if ta != Ty::U64 && ta.is_int() { ta } else if tb.is_int() { tb } else { Ty::U64 };
                    let a = self.lower_expr_scalar(&args[0].expr)?.ok_or("arith a void")?;
                    let b = self.lower_expr_scalar(&args[1].expr)?.ok_or("arith b void")?;
                    let a_n = self.emit_int_norm(a, &ty);
                    let b_n = self.emit_int_norm(b, &ty);
                    let dst = self.emit_wrapping_or_saturating(callee, &ty, a_n, b_n);
                    Ok(Some(dst))
                }
                "min" | "max" => {
                    if args.len() != 2 {
                        return Err(format!("`{callee}` expects 2 arguments, got {}", args.len()));
                    }
                    let t0 = self.infer_expr_ty(&args[0].expr);
                    let t1 = self.infer_expr_ty(&args[1].expr);
                    if t0.is_float() || t1.is_float() {
                        let fty = if t0 == Ty::F32
                            || t1 == Ty::F32
                            || (t0 == Ty::FloatLit && t1 == Ty::FloatLit && expected == Some(SsaTy::F32))
                        {
                            SsaTy::F32
                        } else {
                            SsaTy::F64
                        };
                        let a = self.lower_expr_typed(&args[0].expr, Some(fty))?.ok_or("min/max a void")?;
                        let b = self.lower_expr_typed(&args[1].expr, Some(fty))?.ok_or("min/max b void")?;
                        let op = if callee == "min" { SsaFBinOp::Min } else { SsaFBinOp::Max };
                        let dst = self.new_val();
                        self.emit(SsaInst::FBinOp { dst, op, ty: fty, lhs: a, rhs: b });
                        return Ok(Some(dst));
                    }
                    let a = self.lower_expr_scalar(&args[0].expr)?.ok_or("min/max a void")?;
                    let b = self.lower_expr_scalar(&args[1].expr)?.ok_or("min/max b void")?;
                    let op = if callee == "min" { BinOp::Lt } else { BinOp::Gt };
                    let cond = self.emit_exact_int_cmp(op, &args[0].expr, &args[1].expr, &t0, &t1, a, b);
                    let dst = self.new_val();
                    self.emit(SsaInst::Select { dst, cond, if_true: a, if_false: b });
                    Ok(Some(dst))
                }
                "select" => {
                    let cond = self.lower_expr_scalar(&args[0].expr)?.ok_or("select cond void")?;
                    let t1 = self.infer_expr_ty(&args[1].expr);
                    let t2 = self.infer_expr_ty(&args[2].expr);
                    if t1.is_float() || t2.is_float() {
                        let fty = if t1 == Ty::F32
                            || t2 == Ty::F32
                            || (t1 == Ty::FloatLit && t2 == Ty::FloatLit && expected == Some(SsaTy::F32))
                        {
                            SsaTy::F32
                        } else {
                            SsaTy::F64
                        };
                        let a = self.lower_expr_typed(&args[1].expr, Some(fty))?.ok_or("select if_true void")?;
                        let b = self.lower_expr_typed(&args[2].expr, Some(fty))?.ok_or("select if_false void")?;
                        let dst = self.new_val();
                        self.emit(SsaInst::FSelect { dst, ty: fty, cond, if_true: a, if_false: b });
                        return Ok(Some(dst));
                    }
                    let a = self.lower_expr_scalar(&args[1].expr)?.ok_or("select if_true void")?;
                    let b = self.lower_expr_scalar(&args[2].expr)?.ok_or("select if_false void")?;
                    let dst = self.new_val();
                    self.emit(SsaInst::Select { dst, cond, if_true: a, if_false: b });
                    Ok(Some(dst))
                }
                _ => {
                    // Check if `callee` is a local variable holding a typed C function pointer!
                    if let Some(Ty::FnPtr(Some((param_tys, ret_ty)))) = self.var_tys.get(callee).cloned() {
                        match self.vars.get(callee).cloned() {
                            Some(VarLoc::Scalar(slot, sty)) => {
                                let fp = self.new_val();
                                self.emit(SsaInst::SlotLoad { dst: fp, slot, ty: sty });
                                return self.lower_c_abi_call(
                                    CCallTarget::Indirect(fp),
                                    &param_tys,
                                    &ret_ty,
                                    args,
                                    None,
                                );
                            }
                            Some(VarLoc::InoutScalar(ptr_slot, sty)) => {
                                let fp = self.emit_load_inout_scalar(ptr_slot, sty);
                                return self.lower_c_abi_call(
                                    CCallTarget::Indirect(fp),
                                    &param_tys,
                                    &ret_ty,
                                    args,
                                    None,
                                );
                            }
                            _ => {}
                        }
                    }
                    let resolved = self.resolve_path_callee(callee);
                    if let Some(lsig) = self.fn_sigs.get(&resolved).cloned() {
                        if lsig.use_c_abi {
                            let sig = &self.checked.fns[&resolved];
                            let param_tys: Vec<Ty> =
                                sig.params.iter().map(|(_, _, t)| t.clone()).collect();
                            let ret_ty = sig.ret.clone();
                            return self.lower_c_abi_call(
                                CCallTarget::Direct(resolved),
                                &param_tys,
                                &ret_ty,
                                args,
                                None,
                            );
                        }
                    }
                    let lsig = self
                        .fn_sigs
                        .get(&resolved)
                        .cloned()
                        .ok_or_else(|| format!("unknown callee `{callee}`"))?;
                    let mut flat_args = Vec::new();
                    let buf_sret_slot = if lsig.sret_buf {
                        let sret = self.new_val();
                        self.emit(SsaInst::Alloca { dst: sret, bytes: 24 });
                        let ss = self.new_slot(SsaTy::I64);
                        self.emit(SsaInst::SlotStore { slot: ss, val: sret });
                        flat_args.push(sret);
                        Some((ss, SsaTy::I64))
                    } else if let Some((ref ety, len)) = lsig.sret_array {
                        let bytes = self.array_sret_bytes(ety, len);
                        let sret = self.new_val();
                        self.emit(SsaInst::Alloca { dst: sret, bytes });
                        let ss = self.new_slot(SsaTy::Ptr);
                        self.emit(SsaInst::SlotStore { slot: ss, val: sret });
                        flat_args.push(sret);
                        Some((ss, SsaTy::Ptr))
                    } else if let Some((_, nwords)) = &lsig.sret_enum {
                        let sret = self.new_val();
                        self.emit(SsaInst::Alloca { dst: sret, bytes: (*nwords * 8) as u32 });
                        flat_args.push(sret);
                        None
                    } else if let Some((_, nwords)) = &lsig.sret_struct {
                        let sret = self.new_val();
                        self.emit(SsaInst::Alloca { dst: sret, bytes: (*nwords * 8) as u32 });
                        flat_args.push(sret);
                        None
                    } else if lsig.sret_slice || lsig.sret_i128.is_some() {
                        let sret = self.new_val();
                        self.emit(SsaInst::Alloca { dst: sret, bytes: 16 });
                        flat_args.push(sret);
                        None
                    } else {
                        None
                    };
                    let writebacks = self.flatten_call_args_for_callee(
                        &resolved,
                        None,
                        args,
                        &mut flat_args,
                    )?;
                    let ret_ty = lsig.ret;
                    let is_ext_c = lsig.is_extern_c;
                    let dst = if ret_ty == SsaTy::Void { None } else { Some(self.new_val()) };
                    self.emit_user_call(dst, resolved.clone(), flat_args, ret_ty);
                    self.emit_inout_writebacks(writebacks)?;
                    if let Some((ss, sty)) = buf_sret_slot {
                        let out = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: out, slot: ss, ty: sty });
                        return Ok(Some(out));
                    }
                    if is_ext_c {
                        if let (Some(d), Some(sig)) = (dst, self.checked.fns.get(&resolved)) {
                            let rty = sig.ret.clone();
                            if matches!(rty, Ty::Bool | Ty::U8 | Ty::U16 | Ty::U32 | Ty::I8 | Ty::I16 | Ty::I32) {
                                let norm = if rty == Ty::Bool {
                                    let m = self.const_i64(1);
                                    let nv = self.new_val();
                                    self.emit(SsaInst::BinOp { dst: nv, op: SsaBinOp::BitAnd, lhs: d, rhs: m });
                                    nv
                                } else {
                                    self.emit_int_norm(d, &rty)
                                };
                                return Ok(Some(norm));
                            }
                        }
                    }
                    Ok(dst)
                }
            },
            _ => Err(format!("unsupported expr `{:?}` in general SSA", expr.kind)),
        }
    }

    pub(super) fn flatten_call_arg_with_ty(
        &mut self,
        expr: &Expr,
        param_ty: Option<&Ty>,
        out: &mut Vec<ValId>,
    ) -> Result<(), String> {
        if let Some(Ty::I128 | Ty::U128) = param_ty {
            let (lo, hi) = self.lower_i128_expr(expr, matches!(param_ty, Some(Ty::I128)))?;
            out.push(lo);
            out.push(hi);
            return Ok(());
        }
        if let Some(Ty::SliceU8 | Ty::Slice(_) | Ty::Str) = param_ty {
            let (p, l) = self.lower_slice_expr(expr)?;
            out.push(p);
            out.push(l);
            return Ok(());
        }
        if let Some(Ty::Array(elem_ty, len)) = param_ty {
            if let ExprKind::Var(name) = &expr.kind {
                if let Some(VarLoc::ArrayPtr(slot, _)) = self.vars.get(name).cloned() {
                    let p = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: p, slot, ty: SsaTy::Ptr });
                    out.push(p);
                    return Ok(());
                }
            }
            if let Some((sptr, word_off, _, _)) = self.lower_array_field_loc(expr) {
                let arr_p = self.lower_buf_hdr_ptr(sptr, word_off);
                out.push(arr_p);
                return Ok(());
            }
            if let Some(ro_p) = self.try_lower_const_array_ptr(expr, elem_ty, *len) {
                out.push(ro_p);
                return Ok(());
            }
            let bytes = self.array_sret_bytes(elem_ty, *len);
            let tmp = self.new_val();
            self.emit(SsaInst::Alloca { dst: tmp, bytes });
            let tmp_slot = self.new_slot(SsaTy::Ptr);
            self.emit(SsaInst::SlotStore { slot: tmp_slot, val: tmp });
            self.lower_array_into(expr, elem_ty, *len, tmp)?;
            let tp = self.new_val();
            self.emit(SsaInst::SlotLoad { dst: tp, slot: tmp_slot, ty: SsaTy::Ptr });
            out.push(tp);
            return Ok(());
        }
        let exp = param_ty.map(ty_to_ssa_scalar);
        let prev_len = out.len();
        self.flatten_call_arg_typed(expr, exp, out)?;
        if let Some(pty) = param_ty {
            if Self::is_sub64_int(pty)
                && out.len() == prev_len + 1
                && (self.infer_expr_ty(expr) != *pty || self.is_untyped_int_expr(expr))
            {
                let v = *out.last().unwrap();
                let nv = self.emit_int_norm(v, pty);
                *out.last_mut().unwrap() = nv;
            }
        }
        Ok(())
    }

    pub(super) fn emit_load_cell_scalar(&mut self, cell: ValId, ty: SsaTy) -> ValId {
        let c0 = self.const_i64(0);
        let dst = self.new_val();
        match ty {
            SsaTy::F32 => self.emit(SsaInst::MemLoadF32 { dst, ptr: cell, idx: c0 }),
            SsaTy::F64 => self.emit(SsaInst::MemLoadF64 { dst, ptr: cell, idx: c0 }),
            SsaTy::V128 => self.emit(SsaInst::VecLoad { dst, kind: VecKind::U8x16, ptr: cell, idx: c0 }),
            _ => self.emit(SsaInst::MemLoadU64 { dst, ptr: cell, idx: c0 }),
        }
        dst
    }

    pub(super) fn emit_store_cell_scalar(&mut self, cell: ValId, ty: SsaTy, val: ValId) {
        let c0 = self.const_i64(0);
        match ty {
            SsaTy::F32 => self.emit(SsaInst::MemStoreF32 { ptr: cell, idx: c0, val }),
            SsaTy::F64 => self.emit(SsaInst::MemStoreF64 { ptr: cell, idx: c0, val }),
            SsaTy::V128 => self.emit(SsaInst::VecStore { kind: VecKind::U8x16, ptr: cell, idx: c0, val }),
            _ => self.emit(SsaInst::MemStoreU64 { ptr: cell, idx: c0, val }),
        }
    }

    pub(super) fn emit_load_inout_scalar(&mut self, ptr_slot: SlotId, ty: SsaTy) -> ValId {
        let cell = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: cell, slot: ptr_slot, ty: SsaTy::Ptr });
        self.emit_load_cell_scalar(cell, ty)
    }

    pub(super) fn emit_store_inout_scalar(&mut self, ptr_slot: SlotId, ty: SsaTy, val: ValId) {
        let cell = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: cell, slot: ptr_slot, ty: SsaTy::Ptr });
        self.emit_store_cell_scalar(cell, ty, val);
    }

    pub(super) fn flatten_inout_arg(
        &mut self,
        expr: &Expr,
        pty: &Ty,
        out: &mut Vec<ValId>,
        writebacks: &mut Vec<InoutWriteback>,
    ) -> Result<(), String> {
        if let ExprKind::Var(name) = &expr.kind {
            if let Some(loc) = self.vars.get(name).cloned() {
                match loc {
                    VarLoc::InoutScalar(ps, _)
                    | VarLoc::InoutInt128(ps, _)
                    | VarLoc::InoutSlice(ps, _)
                    | VarLoc::InoutBox(ps, _)
                    | VarLoc::EnumPtr(_, ps) => {
                        let ptr = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: ptr, slot: ps, ty: SsaTy::Ptr });
                        out.push(ptr);
                        return Ok(());
                    }
                    VarLoc::Scalar(slot, sty) => {
                        let bytes = if sty == SsaTy::V128 { 16 } else { 8 };
                        let cell = self.new_val();
                        self.emit(SsaInst::Alloca { dst: cell, bytes });
                        let cell_slot = self.new_slot(SsaTy::Ptr);
                        self.emit(SsaInst::SlotStore { slot: cell_slot, val: cell });
                        let cur = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: cur, slot, ty: sty });
                        self.emit_store_cell_scalar(cell, sty, cur);
                        let p = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: p, slot: cell_slot, ty: SsaTy::Ptr });
                        out.push(p);
                        writebacks.push(InoutWriteback::ScalarSlot { cell_slot, dst_slot: slot, ty: sty });
                        return Ok(());
                    }
                    VarLoc::Int128(ls, hs, _) => {
                        let cell = self.new_val();
                        self.emit(SsaInst::Alloca { dst: cell, bytes: 16 });
                        let cell_slot = self.new_slot(SsaTy::Ptr);
                        self.emit(SsaInst::SlotStore { slot: cell_slot, val: cell });
                        let lo = self.new_val();
                        let hi = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: lo, slot: ls, ty: SsaTy::I64 });
                        self.emit(SsaInst::SlotLoad { dst: hi, slot: hs, ty: SsaTy::I64 });
                        let c0 = self.const_i64(0);
                        let c1 = self.const_i64(1);
                        self.emit(SsaInst::MemStoreU64 { ptr: cell, idx: c0, val: lo });
                        self.emit(SsaInst::MemStoreU64 { ptr: cell, idx: c1, val: hi });
                        let p = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: p, slot: cell_slot, ty: SsaTy::Ptr });
                        out.push(p);
                        writebacks.push(InoutWriteback::Int128Slot { cell_slot, lo_slot: ls, hi_slot: hs });
                        return Ok(());
                    }
                    VarLoc::Slice(ps, ls, _) => {
                        let cell = self.new_val();
                        self.emit(SsaInst::Alloca { dst: cell, bytes: 16 });
                        let cell_slot = self.new_slot(SsaTy::Ptr);
                        self.emit(SsaInst::SlotStore { slot: cell_slot, val: cell });
                        let pty_s = self.slots[ps.0 as usize];
                        let sp = self.new_val();
                        let sl = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: sp, slot: ps, ty: pty_s });
                        self.emit(SsaInst::SlotLoad { dst: sl, slot: ls, ty: SsaTy::I64 });
                        let c0 = self.const_i64(0);
                        let c1 = self.const_i64(1);
                        self.emit(SsaInst::MemStoreU64 { ptr: cell, idx: c0, val: sp });
                        self.emit(SsaInst::MemStoreU64 { ptr: cell, idx: c1, val: sl });
                        let p = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: p, slot: cell_slot, ty: SsaTy::Ptr });
                        out.push(p);
                        writebacks.push(InoutWriteback::SliceSlot { cell_slot, ptr_slot: ps, len_slot: ls });
                        return Ok(());
                    }
                    VarLoc::Box(slot, _) => {
                        let cell = self.new_val();
                        self.emit(SsaInst::Alloca { dst: cell, bytes: 8 });
                        let cell_slot = self.new_slot(SsaTy::Ptr);
                        self.emit(SsaInst::SlotStore { slot: cell_slot, val: cell });
                        let cur = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: cur, slot, ty: SsaTy::I64 });
                        let c0 = self.const_i64(0);
                        self.emit(SsaInst::MemStoreU64 { ptr: cell, idx: c0, val: cur });
                        let p = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: p, slot: cell_slot, ty: SsaTy::Ptr });
                        out.push(p);
                        writebacks.push(InoutWriteback::BoxSlot { cell_slot, dst_slot: slot });
                        return Ok(());
                    }
                    _ => {}
                }
            }
        }
        // Arbitrary mutable place (e.g. `inout s.field`, `inout arr[i]`, `inout *bx`):
        // copy-in to a cell, pass cell pointer, copy-out after call.
        match pty {
            Ty::Enum(ename) => {
                // In-place pointer for struct field / buf element enum
                let ptr = self.lower_enum_base_ptr(expr, ename)?;
                out.push(ptr);
                Ok(())
            }
            Ty::I128 | Ty::U128 => {
                let (lo, hi) = self.lower_i128_expr(expr, matches!(pty, Ty::I128))?;
                let cell = self.new_val();
                self.emit(SsaInst::Alloca { dst: cell, bytes: 16 });
                let cell_slot = self.new_slot(SsaTy::Ptr);
                self.emit(SsaInst::SlotStore { slot: cell_slot, val: cell });
                let c0 = self.const_i64(0);
                let c1 = self.const_i64(1);
                self.emit(SsaInst::MemStoreU64 { ptr: cell, idx: c0, val: lo });
                self.emit(SsaInst::MemStoreU64 { ptr: cell, idx: c1, val: hi });
                let p = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: p, slot: cell_slot, ty: SsaTy::Ptr });
                out.push(p);
                writebacks.push(InoutWriteback::Place {
                    cell_slot,
                    place: Box::new(expr.clone()),
                    ty: pty.clone(),
                });
                Ok(())
            }
            Ty::SliceU8 | Ty::Slice(_) | Ty::Str => {
                let (sp, sl) = self.lower_slice_expr(expr)?;
                let cell = self.new_val();
                self.emit(SsaInst::Alloca { dst: cell, bytes: 16 });
                let cell_slot = self.new_slot(SsaTy::Ptr);
                self.emit(SsaInst::SlotStore { slot: cell_slot, val: cell });
                let c0 = self.const_i64(0);
                let c1 = self.const_i64(1);
                self.emit(SsaInst::MemStoreU64 { ptr: cell, idx: c0, val: sp });
                self.emit(SsaInst::MemStoreU64 { ptr: cell, idx: c1, val: sl });
                let p = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: p, slot: cell_slot, ty: SsaTy::Ptr });
                out.push(p);
                writebacks.push(InoutWriteback::Place {
                    cell_slot,
                    place: Box::new(expr.clone()),
                    ty: pty.clone(),
                });
                Ok(())
            }
            _ => {
                let sty = ty_to_ssa_scalar(pty);
                let bytes = if sty == SsaTy::V128 { 16 } else { 8 };
                let cur = self.lower_expr_typed(expr, Some(sty))?.ok_or("inout arg void")?;
                let cell = self.new_val();
                self.emit(SsaInst::Alloca { dst: cell, bytes });
                let cell_slot = self.new_slot(SsaTy::Ptr);
                self.emit(SsaInst::SlotStore { slot: cell_slot, val: cell });
                self.emit_store_cell_scalar(cell, sty, cur);
                let p = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: p, slot: cell_slot, ty: SsaTy::Ptr });
                out.push(p);
                writebacks.push(InoutWriteback::Place {
                    cell_slot,
                    place: Box::new(expr.clone()),
                    ty: pty.clone(),
                });
                Ok(())
            }
        }
    }

    pub(super) fn emit_inout_writebacks(&mut self, writebacks: Vec<InoutWriteback>) -> Result<(), String> {
        for wb in writebacks {
            match wb {
                InoutWriteback::ScalarSlot { cell_slot, dst_slot, ty } => {
                    let v = self.emit_load_inout_scalar(cell_slot, ty);
                    self.emit(SsaInst::SlotStore { slot: dst_slot, val: v });
                }
                InoutWriteback::Int128Slot { cell_slot, lo_slot, hi_slot } => {
                    let cell = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: cell, slot: cell_slot, ty: SsaTy::Ptr });
                    let c0 = self.const_i64(0);
                    let c1 = self.const_i64(1);
                    let lo = self.new_val();
                    let hi = self.new_val();
                    self.emit(SsaInst::MemLoadU64 { dst: lo, ptr: cell, idx: c0 });
                    self.emit(SsaInst::MemLoadU64 { dst: hi, ptr: cell, idx: c1 });
                    self.emit(SsaInst::SlotStore { slot: lo_slot, val: lo });
                    self.emit(SsaInst::SlotStore { slot: hi_slot, val: hi });
                }
                InoutWriteback::SliceSlot { cell_slot, ptr_slot, len_slot } => {
                    let cell = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: cell, slot: cell_slot, ty: SsaTy::Ptr });
                    let c0 = self.const_i64(0);
                    let c1 = self.const_i64(1);
                    let sp = self.new_val();
                    let sl = self.new_val();
                    self.emit(SsaInst::MemLoadU64 { dst: sp, ptr: cell, idx: c0 });
                    self.emit(SsaInst::MemLoadU64 { dst: sl, ptr: cell, idx: c1 });
                    self.emit(SsaInst::SlotStore { slot: ptr_slot, val: sp });
                    self.emit(SsaInst::SlotStore { slot: len_slot, val: sl });
                }
                InoutWriteback::BoxSlot { cell_slot, dst_slot } => {
                    let v = self.emit_load_inout_scalar(cell_slot, SsaTy::I64);
                    self.emit(SsaInst::SlotStore { slot: dst_slot, val: v });
                }
                InoutWriteback::Place { cell_slot, place, ty } => {
                    self.lower_place_writeback(&place, cell_slot, &ty)?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn flatten_call_args_for_callee(
        &mut self,
        callee: &str,
        receiver: Option<&Expr>,
        args: &[CallArg],
        out: &mut Vec<ValId>,
    ) -> Result<Vec<InoutWriteback>, String> {
        let param_info_opt: Option<Vec<(ParamMode, Ty)>> = self
            .checked
            .fns
            .get(callee)
            .map(|sig| sig.params.iter().map(|(m, _, t)| (*m, t.clone())).collect());
        let is_ext_c = self.fn_sigs.get(callee).is_some_and(|s| s.is_extern_c);
        let is_abi_boundary = self
            .fn_sigs
            .get(callee)
            .is_some_and(|s| s.is_extern_c || s.is_export);
        let mut writebacks = Vec::new();
        let mut arg_off = 0usize;
        if let Some(recv) = receiver {
            let pinfo = param_info_opt.as_ref().and_then(|ps| ps.first());
            if let Some((pmode, pty)) = pinfo {
                if !is_ext_c && param_is_inout_by_ptr(self.checked, *pmode, pty, is_abi_boundary) {
                    self.flatten_inout_arg(recv, pty, out, &mut writebacks)?;
                } else {
                    self.flatten_call_arg_with_ty(recv, Some(pty), out)?;
                }
            } else {
                self.flatten_call_arg_with_ty(recv, None, out)?;
            }
            arg_off = 1;
        }
        for (ai, a) in args.iter().enumerate() {
            if a.mode == ArgMode::Move {
                if let ExprKind::Var(vn) = &a.expr.kind {
                    self.mark_moved(vn);
                }
            }
            let pinfo = param_info_opt.as_ref().and_then(|ps| ps.get(ai + arg_off));
            if let Some((pmode, pty)) = pinfo {
                if !is_ext_c && param_is_inout_by_ptr(self.checked, *pmode, pty, is_abi_boundary) {
                    self.flatten_inout_arg(&a.expr, pty, out, &mut writebacks)?;
                } else {
                    self.flatten_call_arg_with_ty(&a.expr, Some(pty), out)?;
                }
            } else {
                self.flatten_call_arg_with_ty(&a.expr, None, out)?;
            }
        }
        // `move self`: the callee owns the receiver, so this function must not drop it again. Here, not
        // at each call site, because the call can give any kind of result.
        if let (Some(Expr { kind: ExprKind::Var(vn), .. }), Some((ParamMode::Move, _))) =
            (receiver, param_info_opt.as_ref().and_then(|ps| ps.first()))
        {
            self.mark_moved(vn);
        }
        Ok(writebacks)
    }

    pub(super) fn flatten_call_arg_typed(
        &mut self,
        expr: &Expr,
        expected: Option<SsaTy>,
        out: &mut Vec<ValId>,
    ) -> Result<(), String> {
        // String literal or `@embed_*` passed where `Slice<u8>` or `str` is expected -> `(ptr, len)`
        if let ExprKind::Str(s) = &expr.kind {
            let (p, l) = self.intern_str(s);
            out.push(p);
            out.push(l);
            return Ok(());
        }
        if matches!(&expr.kind, ExprKind::Embed { .. }) {
            let (p, l) = self.lower_slice_expr(expr)?;
            out.push(p);
            out.push(l);
            return Ok(());
        }
        // Uniform aggregate argument flattening for Struct / Enum / Slice / Buf / Box / Int128!
        // Note: `ExprKind::Field` of `Struct` type must pass the IN-PLACE field pointer (so `inout c.fsm` mutates `c.fsm`!).
        if !matches!(&expr.kind, ExprKind::Var(_)) {
            match self.infer_expr_ty(expr) {
                Ty::I128 | Ty::U128 | Ty::IntLit128(_) => {
                    let is_s = matches!(self.infer_expr_ty(expr), Ty::I128);
                    let (lo, hi) = self.lower_i128_expr(expr, is_s)?;
                    out.push(lo);
                    out.push(hi);
                    return Ok(());
                }
                Ty::SliceU8 | Ty::Slice(_) | Ty::Str => {
                    let (p, l) = self.lower_slice_expr(expr)?;
                    out.push(p);
                    out.push(l);
                    return Ok(());
                }
                Ty::Struct(sname) => {
                    // Pass in-place pointer for places (`s.f`, `a.b.c`, `b[i]`, `self.entries[i].msg`, `*bx`)
                    // so `b[i].add(...)` and `fn(inout b[i])` mutate the element directly in-place without
                    // copying linear fields into a temporary! Rvalues still materialize into a stack alloca.
                    let ptr = self.lower_struct_base_ptr(expr, &sname)?;
                    out.push(ptr);
                    return Ok(());
                }
                Ty::Enum(ename) => {
                    let nwords = enum_word_count(self.checked, &ename);
                    let ptr = self.lower_enum_base_ptr(expr, &ename)?;
                    if nwords == 2 {
                        let c0 = self.const_i64(0);
                        let c1 = self.const_i64(1);
                        let t = self.new_val();
                        let p = self.new_val();
                        self.emit(SsaInst::MemLoadU64 { dst: t, ptr, idx: c0 });
                        self.emit(SsaInst::MemLoadU64 { dst: p, ptr, idx: c1 });
                        out.push(t);
                        out.push(p);
                    } else {
                        out.push(ptr);
                    }
                    return Ok(());
                }
                Ty::Buf(elem_ty) => {
                    let h = self.lower_buf_hdr_value(expr, &elem_ty)?;
                    out.push(h);
                    return Ok(());
                }
                Ty::Array(elem_ty, len) => {
                    if let Some((sptr, word_off, _, _)) = self.lower_array_field_loc(expr) {
                        out.push(self.lower_buf_hdr_ptr(sptr, word_off));
                        return Ok(());
                    }
                    if let Some(ro_p) = self.try_lower_const_array_ptr(expr, &elem_ty, len) {
                        out.push(ro_p);
                        return Ok(());
                    }
                    let bytes = self.array_sret_bytes(&elem_ty, len);
                    let tmp = self.new_val();
                    self.emit(SsaInst::Alloca { dst: tmp, bytes });
                    let tmp_slot = self.new_slot(SsaTy::Ptr);
                    self.emit(SsaInst::SlotStore { slot: tmp_slot, val: tmp });
                    self.lower_array_into(expr, &elem_ty, len, tmp)?;
                    let tp = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: tp, slot: tmp_slot, ty: SsaTy::Ptr });
                    out.push(tp);
                    return Ok(());
                }
                _ => {}
            }
        }
        if let ExprKind::Var(name) = &expr.kind {
            if let Some(loc) = self.vars.get(name).cloned() {
                match loc {
                    VarLoc::Int128(ls, hs, _) => {
                        let lo = self.new_val();
                        let hi = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: lo, slot: ls, ty: SsaTy::I64 });
                        self.emit(SsaInst::SlotLoad { dst: hi, slot: hs, ty: SsaTy::I64 });
                        out.push(lo);
                        out.push(hi);
                        return Ok(());
                    }
                    VarLoc::Slice(ps, ls, _) => {
                        let pty = self.slots[ps.0 as usize];
                        let p = self.new_val();
                        let l = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: p, slot: ps, ty: pty });
                        self.emit(SsaInst::SlotLoad { dst: l, slot: ls, ty: SsaTy::I64 });
                        out.push(p);
                        out.push(l);
                        return Ok(());
                    }
                    VarLoc::StructPtr(_, slot) | VarLoc::ArrayPtr(slot, _) => {
                        let p = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: p, slot, ty: SsaTy::Ptr });
                        out.push(p);
                        return Ok(());
                    }
                    VarLoc::EnumPtr(ename, slot) => {
                        let p = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: p, slot, ty: SsaTy::Ptr });
                        if enum_word_count(self.checked, &ename) == 2 {
                            let c0 = self.const_i64(0);
                            let c1 = self.const_i64(1);
                            let t = self.new_val();
                            let pay = self.new_val();
                            self.emit(SsaInst::MemLoadU64 { dst: t, ptr: p, idx: c0 });
                            self.emit(SsaInst::MemLoadU64 { dst: pay, ptr: p, idx: c1 });
                            out.push(t);
                            out.push(pay);
                        } else {
                            out.push(p);
                        }
                        return Ok(());
                    }
                    VarLoc::Buf(slot, _) | VarLoc::Box(slot, _) => {
                        let v = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: v, slot, ty: SsaTy::I64 });
                        out.push(v);
                        return Ok(());
                    }
                    VarLoc::Scalar(slot, ty) => {
                        let v = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: v, slot, ty });
                        out.push(v);
                        return Ok(());
                    }
                    VarLoc::InoutScalar(ptr_slot, ty) => {
                        let v = self.emit_load_inout_scalar(ptr_slot, ty);
                        out.push(v);
                        return Ok(());
                    }
                    VarLoc::InoutInt128(ptr_slot, _) => {
                        let cell = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: cell, slot: ptr_slot, ty: SsaTy::Ptr });
                        let c0 = self.const_i64(0);
                        let c1 = self.const_i64(1);
                        let lo = self.new_val();
                        let hi = self.new_val();
                        self.emit(SsaInst::MemLoadU64 { dst: lo, ptr: cell, idx: c0 });
                        self.emit(SsaInst::MemLoadU64 { dst: hi, ptr: cell, idx: c1 });
                        out.push(lo);
                        out.push(hi);
                        return Ok(());
                    }
                    VarLoc::InoutSlice(ptr_slot, _) => {
                        let cell = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: cell, slot: ptr_slot, ty: SsaTy::Ptr });
                        let c0 = self.const_i64(0);
                        let c1 = self.const_i64(1);
                        let sp = self.new_val();
                        let sl = self.new_val();
                        self.emit(SsaInst::MemLoadU64 { dst: sp, ptr: cell, idx: c0 });
                        self.emit(SsaInst::MemLoadU64 { dst: sl, ptr: cell, idx: c1 });
                        out.push(sp);
                        out.push(sl);
                        return Ok(());
                    }
                    VarLoc::InoutBox(ptr_slot, _) => {
                        let v = self.emit_load_inout_scalar(ptr_slot, SsaTy::I64);
                        out.push(v);
                        return Ok(());
                    }
                }
            }
        }
        if let Some(v) = self.lower_expr_typed(expr, expected)? {
            out.push(v);
        }
        Ok(())
    }

    pub(super) fn eval_const_bool(&self, expr: &Expr) -> Option<bool> {
        match &expr.kind {
            ExprKind::Bool(b) => Some(*b),
            ExprKind::Not(inner) => self.eval_const_bool(inner).map(|b| !b),
            ExprKind::MethodCall { receiver, method, args, .. } if args.is_empty() => {
                if let ExprKind::Var(ns) = &receiver.kind {
                    if ns == "Target" {
                        return match method.as_str() {
                            "is_x86_64" => Some(self.target.arch == TargetArch::X86_64),
                            "is_arm64" => Some(self.target.arch == TargetArch::Arm64),
                            "is_wasm32" => Some(self.target.arch == TargetArch::Wasm32),
                            _ => None,
                        };
                    }
                    if ns == "Cpu" && self.target.arch != TargetArch::X86_64 {
                        return match method.as_str() {
                            "has_avx2" | "has_avx512" => Some(false),
                            _ => None,
                        };
                    }
                }
                None
            }
            ExprKind::Binary { op: BinOp::And, lhs, rhs } => {
                let l = self.eval_const_bool(lhs);
                if l == Some(false) {
                    return Some(false);
                }
                let r = self.eval_const_bool(rhs);
                if r == Some(false) {
                    return Some(false);
                }
                if l == Some(true) && r == Some(true) {
                    return Some(true);
                }
                None
            }
            ExprKind::Binary { op: BinOp::Or, lhs, rhs } => {
                let l = self.eval_const_bool(lhs);
                if l == Some(true) {
                    return Some(true);
                }
                let r = self.eval_const_bool(rhs);
                if r == Some(true) {
                    return Some(true);
                }
                if l == Some(false) && r == Some(false) {
                    return Some(false);
                }
                None
            }
            _ => None,
        }
    }
}


pub(super) fn ty_to_vec_kind(ty: &Ty) -> Option<VecKind> {
    match ty {
        Ty::U8x16 => Some(VecKind::U8x16),
        Ty::I16x8 => Some(VecKind::I16x8),
        Ty::F32x4 => Some(VecKind::F32x4),
        Ty::F32x8 => Some(VecKind::F32x8),
        Ty::F32x16 => Some(VecKind::F32x16),
        Ty::F64x2 => Some(VecKind::F64x2),
        Ty::F64x4 => Some(VecKind::F64x4),
        Ty::F64x8 => Some(VecKind::F64x8),
        Ty::U8x32 => Some(VecKind::U8x32),
        Ty::U8x64 => Some(VecKind::U8x64),
        _ => None,
    }
}

pub(super) fn vec_splat_kind(callee: &str, target: TargetConfig) -> Option<VecKind> {
    match callee {
        "u8xN::splat" => Some(match target.simd {
            SimdWidth::W128 => VecKind::U8x16,
            SimdWidth::W256 => VecKind::U8x32,
            SimdWidth::W512 => VecKind::U8x64,
        }),
        "f32x4::splat" => Some(VecKind::F32x4),
        "f32x8::splat" => Some(VecKind::F32x8),
        "f32x16::splat" => Some(VecKind::F32x16),
        "f32xN::splat" => Some(match target.simd {
            SimdWidth::W128 => VecKind::F32x4,
            SimdWidth::W256 => VecKind::F32x8,
            SimdWidth::W512 => VecKind::F32x16,
        }),
        "f64x2::splat" => Some(VecKind::F64x2),
        "f64x4::splat" => Some(VecKind::F64x4),
        "f64x8::splat" => Some(VecKind::F64x8),
        "f64xN::splat" => Some(match target.simd {
            SimdWidth::W128 => VecKind::F64x2,
            SimdWidth::W256 => VecKind::F64x4,
            SimdWidth::W512 => VecKind::F64x8,
        }),
        "u8x32::splat" => Some(VecKind::U8x32),
        "u8x64::splat" => Some(VecKind::U8x64),
        "i16x8::splat" => Some(VecKind::I16x8),
        _ => None,
    }
}

pub(super) fn vec_load_kind(callee: &str, target: TargetConfig) -> Option<VecKind> {
    match callee {
        "u8xN::load" => Some(match target.simd {
            SimdWidth::W128 => VecKind::U8x16,
            SimdWidth::W256 => VecKind::U8x32,
            SimdWidth::W512 => VecKind::U8x64,
        }),
        "f32x4::load" => Some(VecKind::F32x4),
        "f32x8::load" => Some(VecKind::F32x8),
        "f32x16::load" => Some(VecKind::F32x16),
        "f32xN::load" => Some(match target.simd {
            SimdWidth::W128 => VecKind::F32x4,
            SimdWidth::W256 => VecKind::F32x8,
            SimdWidth::W512 => VecKind::F32x16,
        }),
        "f64x2::load" => Some(VecKind::F64x2),
        "f64x4::load" => Some(VecKind::F64x4),
        "f64x8::load" => Some(VecKind::F64x8),
        "f64xN::load" => Some(match target.simd {
            SimdWidth::W128 => VecKind::F64x2,
            SimdWidth::W256 => VecKind::F64x4,
            SimdWidth::W512 => VecKind::F64x8,
        }),
        "u8x32::load" => Some(VecKind::U8x32),
        "u8x64::load" => Some(VecKind::U8x64),
        "i16x8::load" => Some(VecKind::I16x8),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn lower_test_fn(
    f: &FnDecl,
    check_base_id: u32,
    checked: &CheckedProgram,
    fn_sigs: &BTreeMap<String, LoweredSig>,
    rodata_strs: &mut Vec<Vec<u8>>,
    extra_fns: &mut Vec<SsaFn>,
    next_spawn_id: &mut u32,
    target: TargetConfig,
) -> Result<SsaFn, String> {
    let mut b = FnBuilder {
        checked,
        fn_sigs,
        rodata_strs,
        extra_fns,
        next_spawn_id,
        spawn_scope_stack: Vec::new(),
        is_spawn_worker: false,
        target,
        params: Vec::new(),
        slots: Vec::new(),
        blocks: Vec::new(),
        cur_bb: BlockId(0),
        terminated: BTreeSet::new(),
        loop_stack: Vec::new(),
        scope_stack: vec![ScopeFrame::default()],
        moved_vars: BTreeSet::new(),
        inout_bufs: BTreeSet::new(),
        sret_slot: None,
        sret_is_c_layout: false,
        next_val: 0,
        next_check_id: check_base_id,
        vars: BTreeMap::new(),
        var_tys: BTreeMap::new(),
        fn_ret_ty: Ty::Void,
        faults: SsaFaults::default(),
        cur_span_start: 0,
        cur_let_name: None,
        slot_names: Vec::new(),
        val_hints: BTreeMap::new(),
        val_spans: BTreeMap::new(),
    };
    let entry = b.new_block(false);
    b.cur_bb = entry;
    let _ = b.lower_fn_body(&f.body)?;
    if !b.is_terminated() {
        b.terminate(Terminator::Return(None));
    }
    Ok(SsaFn {
        name: f.name.clone(),
        export_name: None,
        params: Vec::new(),
        ret: SsaTy::Void,
        slots: b.slots,
        inline_hint: InlineHint::Never,
        c_abi: None,
        blocks: b.blocks,
        next_val: b.next_val,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn lower_fn_named(
    f: &FnDecl,
    fn_name: &str,
    drop_self_var: Option<String>,
    checked: &CheckedProgram,
    fn_sigs: &BTreeMap<String, LoweredSig>,
    rodata_strs: &mut Vec<Vec<u8>>,
    extra_fns: &mut Vec<SsaFn>,
    next_spawn_id: &mut u32,
    faults: SsaFaults,
    target: TargetConfig,
) -> Result<(SsaFn, FnDebugMeta), String> {
    let sig = &checked.fns[fn_name];
    let lsig = &fn_sigs[fn_name];
    let ret_ty = lsig.ret;

    let c_abi = if lsig.use_c_abi {
        let mut c_params = Vec::with_capacity(sig.params.len());
        for (_, _, pty) in &sig.params {
            c_params.push(ty_to_c_abi_arg(&checked.structs, pty)?);
        }
        let c_ret = ty_to_c_abi_arg(&checked.structs, &sig.ret)?;
        Some(CAbiFnSig { params: c_params, ret: c_ret })
    } else {
        lsig.flat_c_abis.as_ref().map(|flat_params| CAbiFnSig {
            params: flat_params.clone(),
            ret: CAbiArg::Scalar(lsig.ret, c_ssa_ty_default_bytes(lsig.ret)),
        })
    };

    let mut b = FnBuilder {
        checked,
        fn_sigs,
        rodata_strs,
        extra_fns,
        next_spawn_id,
        spawn_scope_stack: Vec::new(),
        is_spawn_worker: false,
        target,
        params: Vec::new(),
        slots: Vec::new(),
        blocks: Vec::new(),
        cur_bb: BlockId(0),
        terminated: BTreeSet::new(),
        loop_stack: Vec::new(),
        scope_stack: vec![ScopeFrame::default()],
        moved_vars: BTreeSet::new(),
        inout_bufs: BTreeSet::new(),
        sret_slot: None,
        sret_is_c_layout: f.is_extern_c && c_abi.is_some() && matches!(sig.ret, Ty::Struct(_)),
        next_val: 0,
        next_check_id: 1,
        vars: BTreeMap::new(),
        var_tys: BTreeMap::new(),
        fn_ret_ty: sig.ret.clone(),
        faults,
        cur_span_start: f.span.start as u32,
        cur_let_name: None,
        slot_names: Vec::new(),
        val_hints: BTreeMap::new(),
        val_spans: BTreeMap::new(),
    };

    let entry = b.new_block(false);
    b.cur_bb = entry;

    // Hidden `__sret: Ptr` param if returning a Struct, Slice, Enum, Buf, Array, or i128/u128
    if lsig.sret_struct.is_some()
        || lsig.sret_slice
        || lsig.sret_enum.is_some()
        || lsig.sret_buf
        || lsig.sret_array.is_some()
        || lsig.sret_i128.is_some()
    {
        let sv = b.new_val();
        b.params.push(("__sret".to_string(), SsaTy::Ptr));
        b.blocks[0].params.push((sv, SsaTy::Ptr));
        let ss = b.new_slot(SsaTy::Ptr);
        b.emit(SsaInst::SlotStore { slot: ss, val: sv });
        let sname = lsig.sret_struct.as_ref().map(|(n, _)| n.clone());
        let ename = lsig.sret_enum.as_ref().map(|(n, _)| n.clone());
        b.sret_slot = Some((
            ss,
            sname,
            lsig.sret_slice,
            ename,
            lsig.sret_buf,
            lsig.sret_array.clone(),
            lsig.sret_i128,
        ));
    }

    let inline_hint = if c_abi.is_some() {
        InlineHint::Never
    } else if f.attrs.iter().any(|a| a.name == "inline") {
        InlineHint::Always
    } else if f.attrs.iter().any(|a| a.name == "noinline") {
        InlineHint::Never
    } else {
        InlineHint::Default
    };
    let is_abi_boundary = f.is_extern_c || f.export_name().is_some();
    for (pmode, pname, pty) in &sig.params {
        if !f.is_extern_c && param_is_inout_by_ptr(checked, *pmode, pty, is_abi_boundary) {
            let pv = b.new_val();
            b.params.push((pname.clone(), SsaTy::Ptr));
            b.blocks[0].params.push((pv, SsaTy::Ptr));
            let ps = b.new_slot(SsaTy::Ptr);
            if let Some(sn) = b.slot_names.get_mut(ps.0 as usize) {
                *sn = Some(pname.clone());
            }
            b.val_hints.insert(pv.0, pname.clone());
            b.emit(SsaInst::SlotStore { slot: ps, val: pv });
            b.var_tys.insert(pname.clone(), pty.clone());
            match pty {
                Ty::I128 | Ty::U128 => {
                    b.vars.insert(pname.clone(), VarLoc::InoutInt128(ps, matches!(pty, Ty::I128)));
                }
                Ty::SliceU8 | Ty::Str => {
                    b.vars.insert(pname.clone(), VarLoc::InoutSlice(ps, Ty::U8));
                }
                Ty::Slice(elem) => {
                    b.vars.insert(pname.clone(), VarLoc::InoutSlice(ps, (**elem).clone()));
                }
                Ty::Box(inner) => {
                    b.vars.insert(pname.clone(), VarLoc::InoutBox(ps, (**inner).clone()));
                }
                Ty::Enum(ename) => {
                    b.vars.insert(pname.clone(), VarLoc::EnumPtr(ename.clone(), ps));
                }
                other => {
                    b.vars.insert(pname.clone(), VarLoc::InoutScalar(ps, ty_to_ssa_scalar(other)));
                }
            }
            continue;
        }
        match pty {
            Ty::I128 | Ty::U128 => {
                let lv = b.new_val();
                let hv = b.new_val();
                b.params.push((format!("{pname}_lo"), SsaTy::I64));
                b.params.push((format!("{pname}_hi"), SsaTy::I64));
                b.blocks[0].params.push((lv, SsaTy::I64));
                b.blocks[0].params.push((hv, SsaTy::I64));
                let ls = b.new_slot(SsaTy::I64);
                let hs = b.new_slot(SsaTy::I64);
                if let Some(sn) = b.slot_names.get_mut(ls.0 as usize) {
                    *sn = Some(format!("{pname}.lo"));
                }
                if let Some(sn) = b.slot_names.get_mut(hs.0 as usize) {
                    *sn = Some(format!("{pname}.hi"));
                }
                b.val_hints.insert(lv.0, format!("{pname}.lo"));
                b.val_hints.insert(hv.0, format!("{pname}.hi"));
                b.emit(SsaInst::SlotStore { slot: ls, val: lv });
                b.emit(SsaInst::SlotStore { slot: hs, val: hv });
                b.vars.insert(pname.clone(), VarLoc::Int128(ls, hs, matches!(pty, Ty::I128)));
                b.var_tys.insert(pname.clone(), pty.clone());
            }
            Ty::SliceU8 | Ty::Str => {
                let pv = b.new_val();
                let lv = b.new_val();
                b.params.push((format!("{pname}_ptr"), SsaTy::Ptr));
                b.params.push((format!("{pname}_len"), SsaTy::I64));
                b.blocks[0].params.push((pv, SsaTy::Ptr));
                b.blocks[0].params.push((lv, SsaTy::I64));
                let ps = b.new_slot(SsaTy::Ptr);
                let ls = b.new_slot(SsaTy::I64);
                if let Some(sn) = b.slot_names.get_mut(ps.0 as usize) {
                    *sn = Some(format!("{pname}.ptr"));
                }
                if let Some(sn) = b.slot_names.get_mut(ls.0 as usize) {
                    *sn = Some(format!("{pname}.len"));
                }
                b.val_hints.insert(pv.0, format!("{pname}.ptr"));
                b.val_hints.insert(lv.0, format!("{pname}.len"));
                b.emit(SsaInst::SlotStore { slot: ps, val: pv });
                b.emit(SsaInst::SlotStore { slot: ls, val: lv });
                b.vars.insert(pname.clone(), VarLoc::Slice(ps, ls, Ty::U8));
            }
            Ty::Slice(elem) => {
                let pv = b.new_val();
                let lv = b.new_val();
                b.params.push((format!("{pname}_ptr"), SsaTy::Ptr));
                b.params.push((format!("{pname}_len"), SsaTy::I64));
                b.blocks[0].params.push((pv, SsaTy::Ptr));
                b.blocks[0].params.push((lv, SsaTy::I64));
                let ps = b.new_slot(SsaTy::Ptr);
                let ls = b.new_slot(SsaTy::I64);
                if let Some(sn) = b.slot_names.get_mut(ps.0 as usize) {
                    *sn = Some(format!("{pname}.ptr"));
                }
                if let Some(sn) = b.slot_names.get_mut(ls.0 as usize) {
                    *sn = Some(format!("{pname}.len"));
                }
                b.val_hints.insert(pv.0, format!("{pname}.ptr"));
                b.val_hints.insert(lv.0, format!("{pname}.len"));
                b.emit(SsaInst::SlotStore { slot: ps, val: pv });
                b.emit(SsaInst::SlotStore { slot: ls, val: lv });
                b.vars.insert(pname.clone(), VarLoc::Slice(ps, ls, (**elem).clone()));
            }
            Ty::Array(elem, _) => {
                let pv = b.new_val();
                b.params.push((pname.clone(), SsaTy::Ptr));
                b.blocks[0].params.push((pv, SsaTy::Ptr));
                let ps = b.new_slot(SsaTy::Ptr);
                if let Some(sn) = b.slot_names.get_mut(ps.0 as usize) {
                    *sn = Some(pname.clone());
                }
                b.val_hints.insert(pv.0, pname.clone());
                b.emit(SsaInst::SlotStore { slot: ps, val: pv });
                b.var_tys.insert(pname.clone(), pty.clone());
                b.vars.insert(pname.clone(), VarLoc::ArrayPtr(ps, (**elem).clone()));
                b.var_tys.insert(pname.clone(), pty.clone());
            }
            Ty::Buf(elem) => {
                let pv = b.new_val();
                b.params.push((pname.clone(), SsaTy::I64));
                b.blocks[0].params.push((pv, SsaTy::I64));
                let ps = b.new_slot(SsaTy::I64);
                if let Some(sn) = b.slot_names.get_mut(ps.0 as usize) {
                    *sn = Some(pname.clone());
                }
                b.val_hints.insert(pv.0, pname.clone());
                b.emit(SsaInst::SlotStore { slot: ps, val: pv });
                if *pmode == ParamMode::Inout {
                    b.inout_bufs.insert(ps);
                }
                b.vars.insert(pname.clone(), VarLoc::Buf(ps, (**elem).clone()));
            }
            Ty::Box(inner) => {
                let pv = b.new_val();
                b.params.push((pname.clone(), SsaTy::I64));
                b.blocks[0].params.push((pv, SsaTy::I64));
                let ps = b.new_slot(SsaTy::I64);
                if let Some(sn) = b.slot_names.get_mut(ps.0 as usize) {
                    *sn = Some(pname.clone());
                }
                b.val_hints.insert(pv.0, pname.clone());
                b.emit(SsaInst::SlotStore { slot: ps, val: pv });
                b.vars.insert(pname.clone(), VarLoc::Box(ps, (**inner).clone()));
            }
            Ty::Struct(sname) => {
                let pv = b.new_val();
                b.params.push((pname.clone(), SsaTy::Ptr));
                b.blocks[0].params.push((pv, SsaTy::Ptr));
                let ps = b.new_slot(SsaTy::Ptr);
                if let Some(sn) = b.slot_names.get_mut(ps.0 as usize) {
                    *sn = Some(pname.clone());
                }
                b.val_hints.insert(pv.0, pname.clone());
                if f.is_extern_c && c_abi.is_some() && !struct_matches_c_layout(&checked.structs, sname) {
                    let nwords = struct_word_count_checked(checked, sname);
                    let flint_buf = b.new_val();
                    b.emit(SsaInst::Alloca { dst: flint_buf, bytes: (nwords.max(1) * 8) as u32 });
                    b.emit_unpack_c_struct_to_flint(pv, sname, flint_buf)?;
                    b.emit(SsaInst::SlotStore { slot: ps, val: flint_buf });
                } else {
                    b.emit(SsaInst::SlotStore { slot: ps, val: pv });
                }
                b.vars.insert(pname.clone(), VarLoc::StructPtr(sname.clone(), ps));
                if *pmode == ParamMode::Move && drop_self_var.as_deref() != Some(pname.as_str()) {
                    b.register_drop_if_needed(pname, sname);
                }
            }
            Ty::Enum(ename) => {
                if enum_word_count(checked, ename) == 2 {
                    let tv = b.new_val();
                    let pv = b.new_val();
                    b.params.push((format!("{pname}_tag"), SsaTy::I64));
                    b.params.push((format!("{pname}_pay"), SsaTy::I64));
                    b.blocks[0].params.push((tv, SsaTy::I64));
                    b.blocks[0].params.push((pv, SsaTy::I64));
                    let buf = b.new_val();
                    b.emit(SsaInst::Alloca { dst: buf, bytes: 16 });
                    let c0 = b.const_i64(0);
                    let c1 = b.const_i64(1);
                    b.emit(SsaInst::MemStoreU64 { ptr: buf, idx: c0, val: tv });
                    b.emit(SsaInst::MemStoreU64 { ptr: buf, idx: c1, val: pv });
                    let ps = b.new_slot(SsaTy::Ptr);
                    b.emit(SsaInst::SlotStore { slot: ps, val: buf });
                    b.vars.insert(pname.clone(), VarLoc::EnumPtr(ename.clone(), ps));
                } else {
                    let pv = b.new_val();
                    b.params.push((pname.clone(), SsaTy::Ptr));
                    b.blocks[0].params.push((pv, SsaTy::Ptr));
                    let ps = b.new_slot(SsaTy::Ptr);
                    b.emit(SsaInst::SlotStore { slot: ps, val: pv });
                    b.vars.insert(pname.clone(), VarLoc::EnumPtr(ename.clone(), ps));
                }
            }
            other => {
                let st = ty_to_ssa_scalar(other);
                let v = b.new_val();
                b.params.push((pname.clone(), st));
                b.blocks[0].params.push((v, st));
                let slot = b.new_slot(st);
                if let Some(sn) = b.slot_names.get_mut(slot.0 as usize) {
                    *sn = Some(pname.clone());
                }
                b.val_hints.insert(v.0, pname.clone());
                // C ABI hygiene: narrow scalar params (`u8`/`bool`/`u32`) passed from C/Rust/FnPtr may
                // have undefined upper bits under AAPCS64 / SysV AMD64; normalize at every C-ABI entry.
                let store_v = if c_abi.is_some() || f.export_name().is_some() || f.is_extern_c {
                    match other {
                        Ty::Bool => {
                            let m = b.const_i64(1);
                            let masked = b.new_val();
                            b.emit(SsaInst::BinOp { dst: masked, op: SsaBinOp::BitAnd, lhs: v, rhs: m });
                            masked
                        }
                        Ty::U8 | Ty::U16 | Ty::U32 | Ty::I8 | Ty::I16 | Ty::I32 => {
                            b.emit_int_norm(v, other)
                        }
                        _ => v,
                    }
                } else {
                    v
                };
                b.emit(SsaInst::SlotStore { slot, val: store_v });
                b.vars.insert(pname.clone(), VarLoc::Scalar(slot, st));
                b.var_tys.insert(pname.clone(), other.clone());
            }
        }
    }

    // Enforce every executable `requires` precondition at function entry using the SINGLE shared
    // definition `flint_syntax::expr_is_executable_requires_with_128` (identical to `flint-proof`).
    // Never silently drop a runtime-executable clause: lowering errors are hard compile errors.
    // Non-executable `requires` (`forall`, `spec fn`, `old`, `=>`, 128-bit predicates, unmodeled builtins)
    // are statically restricted to verified callers by `flint-proof` (and rejected on FFI here too).
    fn resolve_req_ssa_ty(
        expr: &Expr,
        params: &[(String, Ty)],
        checked: &CheckedProgram,
    ) -> Option<Ty> {
        match &expr.kind {
            ExprKind::Var(n) => params
                .iter()
                .find(|(pn, _)| pn == n)
                .map(|(_, t)| t.clone())
                .or_else(|| checked.consts.get(n).map(|(t, _)| t.clone())),
            ExprKind::Field { base, field } => {
                if field == "len" {
                    return None;
                }
                let Ty::Struct(sname) = resolve_req_ssa_ty(base, params, checked)? else {
                    return None;
                };
                let sinfo = checked.structs.get(&sname)?;
                sinfo.fields.iter().find(|(fnm, _, _)| fnm == field).map(|(_, t, _)| t.clone())
            }
            ExprKind::Index { base, .. } => match resolve_req_ssa_ty(base, params, checked)? {
                Ty::Slice(e) | Ty::Buf(e) | Ty::Array(e, _) => Some(*e),
                _ => None,
            },
            _ => None,
        }
    }
    let param_tys_for_req: Vec<(String, Ty)> = f
        .params
        .iter()
        .zip(sig.params.iter())
        .map(|(p, (_, _, t))| (p.name.clone(), t.clone()))
        .collect();
    for req in &f.requires {
        let is_exec = {
            let is_exec_fn = |callee: &str| -> bool {
                let resolved = b.resolve_path_callee(callee);
                b.fn_sigs.contains_key(&resolved)
                    && b.checked.fns.get(&resolved).is_some_and(|csig| {
                        !csig.is_spec
                            && !matches!(csig.ret, Ty::U128 | Ty::I128)
                            && !csig.params.iter().any(|(_, _, t)| matches!(t, Ty::U128 | Ty::I128))
                    })
            };
            let is_exec_method = |method: &str| -> bool {
                let suffix = format!("$m${method}");
                b.checked.fns.iter().any(|(k, csig)| {
                    !csig.is_spec
                        && k.ends_with(&suffix)
                        && !matches!(csig.ret, Ty::U128 | Ty::I128)
                        && !csig.params.iter().any(|(_, _, t)| matches!(t, Ty::U128 | Ty::I128))
                })
            };
            let is_128_val = |e: &Expr| -> bool {
                matches!(
                    resolve_req_ssa_ty(e, &param_tys_for_req, b.checked),
                    Some(Ty::U128 | Ty::I128)
                )
            };
            flint_syntax::expr_is_executable_requires_with_128(
                req,
                &is_exec_fn,
                &is_exec_method,
                &is_128_val,
            )
        };
        if is_exec {
            b.emit_requires_guard(req)?;
        } else if f.export_name().is_some() || f.is_extern_c {
            return Err(format!(
                "exported / extern \"C\" function `{fn_name}` has non-executable `requires` that cannot be checked at entry"
            ));
        }
    }

    let tail = b.lower_fn_body(&f.body)?;
    if !b.is_terminated() {
        b.terminate(Terminator::Return(if ret_ty == SsaTy::Void { None } else { tail }));
    }

    let slot_names: BTreeMap<u32, String> = b
        .slot_names
        .into_iter()
        .enumerate()
        .filter_map(|(i, nm)| nm.map(|n| (i as u32, n)))
        .collect();
    Ok((
        SsaFn {
            name: fn_name.to_string(),
            export_name: f.export_name(),
            params: b.params,
            ret: ret_ty,
            slots: b.slots,
            inline_hint,
            c_abi,
            blocks: b.blocks,
            next_val: b.next_val,
        },
        (b.val_hints, b.val_spans, slot_names),
    ))
}

impl<'a> FnBuilder<'a> {
    /// Compare two integers (at most 64 bits each) by their mathematical values.
    ///
    /// Signed values are sign-extended to 64 bits and unsigned values are zero-extended, so one
    /// machine comparison is exact unless a signed operand meets a full-width unsigned operand.
    /// In that case the sign of the signed operand decides first (`-1 < x` for each `x: u64`).
    #[allow(clippy::too_many_arguments)]
    fn emit_exact_int_cmp(
        &mut self,
        op: BinOp,
        lhs: &Expr,
        rhs: &Expr,
        lt: &Ty,
        rt: &Ty,
        l: ValId,
        r: ValId,
    ) -> ValId {
        #[derive(Clone, Copy, PartialEq)]
        enum Range {
            /// Fits in both `i64` and `u64`.
            Both,
            Signed,
            Unsigned64,
        }
        let lit_l = untyped_int_value(lhs);
        let lit_r = untyped_int_value(rhs);
        if let (Some(a), Some(b)) = (lit_l, lit_r) {
            let v = match op {
                BinOp::Eq => a == b,
                BinOp::Ne => a != b,
                BinOp::Lt => a < b,
                BinOp::Le => a <= b,
                BinOp::Gt => a > b,
                _ => a >= b,
            };
            return self.const_i64(v as u64);
        }
        let range = |lit: Option<i128>, ty: &Ty| match lit {
            Some(v) if v < 0 => Range::Signed,
            Some(v) if v > i64::MAX as i128 => Range::Unsigned64,
            Some(_) => Range::Both,
            None if ty.is_signed_int() => Range::Signed,
            None if ty.is_int() && ty.int_bits() == Some(64) => Range::Unsigned64,
            None if ty.is_int() || *ty == Ty::Bool => Range::Both,
            None => Range::Unsigned64,
        };
        let (rl, rr) = (range(lit_l, lt), range(lit_r, rt));
        let is_eq = matches!(op, BinOp::Eq | BinOp::Ne);
        // `x == -1` for `x: u64` / `usize` tests the bit pattern (the C "all ones" sentinel).
        let sentinel = is_eq && (lit_l.is_some_and(|v| v < 0) || lit_r.is_some_and(|v| v < 0));
        let mixed = rl != rr && rl != Range::Both && rr != Range::Both && !sentinel;
        if !mixed {
            let signed = rl == Range::Signed || rr == Range::Signed;
            let sop = match op {
                BinOp::Eq => SsaBinOp::Eq,
                BinOp::Ne => SsaBinOp::Ne,
                BinOp::Lt => if signed { SsaBinOp::SLt } else { SsaBinOp::Lt },
                BinOp::Le => if signed { SsaBinOp::SLe } else { SsaBinOp::Le },
                BinOp::Gt => if signed { SsaBinOp::SGt } else { SsaBinOp::Gt },
                _ => if signed { SsaBinOp::SGe } else { SsaBinOp::Ge },
            };
            let dst = self.new_val();
            self.emit(SsaInst::BinOp { dst, op: sop, lhs: l, rhs: r });
            return dst;
        }
        // Put the signed operand on the left: `s <op> u`.
        let (s, u, op) = if rl == Range::Signed {
            (l, r, op)
        } else {
            let flipped = match op {
                BinOp::Lt => BinOp::Gt,
                BinOp::Le => BinOp::Ge,
                BinOp::Gt => BinOp::Lt,
                BinOp::Ge => BinOp::Le,
                other => other,
            };
            (r, l, flipped)
        };
        let (uop, sign_op, join) = match op {
            BinOp::Eq => (SsaBinOp::Eq, SsaBinOp::SGe, SsaBinOp::BitAnd),
            BinOp::Ne => (SsaBinOp::Ne, SsaBinOp::SLt, SsaBinOp::BitOr),
            BinOp::Lt => (SsaBinOp::Lt, SsaBinOp::SLt, SsaBinOp::BitOr),
            BinOp::Le => (SsaBinOp::Le, SsaBinOp::SLt, SsaBinOp::BitOr),
            BinOp::Gt => (SsaBinOp::Gt, SsaBinOp::SGe, SsaBinOp::BitAnd),
            _ => (SsaBinOp::Ge, SsaBinOp::SGe, SsaBinOp::BitAnd),
        };
        let bits = self.new_val();
        self.emit(SsaInst::BinOp { dst: bits, op: uop, lhs: s, rhs: u });
        let zero = self.const_i64(0);
        let sign = self.new_val();
        self.emit(SsaInst::BinOp { dst: sign, op: sign_op, lhs: s, rhs: zero });
        let dst = self.new_val();
        self.emit(SsaInst::BinOp { dst, op: join, lhs: bits, rhs: sign });
        dst
    }

    pub(super) fn emit_req_check(&mut self, cond: ValId) {
        let id = self.next_check_id;
        self.next_check_id += 1;
        self.emit(SsaInst::Check { cond, id });
    }

    /// Check that `val` fits in the declared sub-64-bit integer type `ty`.
    fn emit_requires_sub64_range_check(&mut self, val: ValId, ty: &Ty) {
        if !Self::is_sub64_int(ty) {
            return;
        }
        let is_signed = ty.is_signed_int();
        let (lo, hi) = match ty {
            Ty::U8 => (0i64, u8::MAX as i64),
            Ty::U16 => (0, u16::MAX as i64),
            Ty::U32 => (0, u32::MAX as i64),
            Ty::I8 => (i8::MIN as i64, i8::MAX as i64),
            Ty::I16 => (i16::MIN as i64, i16::MAX as i64),
            Ty::I32 => (i32::MIN as i64, i32::MAX as i64),
            _ => return,
        };
        if is_signed {
            let lo_v = self.const_i64(lo as u64);
            let hi_v = self.const_i64(hi as u64);
            let ge_lo = self.new_val();
            self.emit(SsaInst::BinOp { dst: ge_lo, op: SsaBinOp::SGe, lhs: val, rhs: lo_v });
            self.emit_req_check(ge_lo);
            let le_hi = self.new_val();
            self.emit(SsaInst::BinOp { dst: le_hi, op: SsaBinOp::SLe, lhs: val, rhs: hi_v });
            self.emit_req_check(le_hi);
        } else {
            let hi_v = self.const_i64(hi as u64);
            let le_hi = self.new_val();
            self.emit(SsaInst::BinOp { dst: le_hi, op: SsaBinOp::Le, lhs: val, rhs: hi_v });
            self.emit_req_check(le_hi);
        }
    }

    /// Resolve a slice/buf/array/str expression inside a runtime `requires` guard to `(ptr, len, elem_ty)`
    /// without ever falling back to unchecked `lower_expr_scalar`.
    fn lower_requires_slice_ptr_len(&mut self, expr: &Expr) -> Result<(ValId, ValId, Ty), String> {
        match &expr.kind {
            ExprKind::Var(bname) => match self.vars.get(bname).cloned() {
                Some(VarLoc::Slice(ptr_slot, len_slot, elem_ty)) => {
                    let pty = self.slots[ptr_slot.0 as usize];
                    let ptr = self.new_val();
                    let len = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: ptr, slot: ptr_slot, ty: pty });
                    self.emit(SsaInst::SlotLoad { dst: len, slot: len_slot, ty: SsaTy::I64 });
                    Ok((ptr, len, elem_ty))
                }
                Some(VarLoc::InoutSlice(cell_slot, elem_ty)) => {
                    let cell = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: cell, slot: cell_slot, ty: SsaTy::Ptr });
                    let c0 = self.const_i64(0);
                    let c1 = self.const_i64(1);
                    let ptr = self.new_val();
                    let len = self.new_val();
                    self.emit(SsaInst::MemLoadU64 { dst: ptr, ptr: cell, idx: c0 });
                    self.emit(SsaInst::MemLoadU64 { dst: len, ptr: cell, idx: c1 });
                    Ok((ptr, len, elem_ty))
                }
                Some(VarLoc::Buf(hdr_slot, elem_ty)) => {
                    let hdr = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: hdr, slot: hdr_slot, ty: SsaTy::I64 });
                    let c0 = self.const_i64(0);
                    let c1 = self.const_i64(1);
                    let ptr = self.new_val();
                    let len = self.new_val();
                    self.emit(SsaInst::MemLoadU64 { dst: ptr, ptr: hdr, idx: c0 });
                    self.emit(SsaInst::MemLoadU64 { dst: len, ptr: hdr, idx: c1 });
                    Ok((ptr, len, elem_ty))
                }
                Some(VarLoc::ArrayPtr(ptr_slot, elem_ty)) => {
                    let Some(Ty::Array(_, arr_len)) = self.var_tys.get(bname).cloned() else {
                        return Err(format!("missing array length for `{bname}` in requires"));
                    };
                    let pty = self.slots[ptr_slot.0 as usize];
                    let ptr = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: ptr, slot: ptr_slot, ty: pty });
                    let len = self.const_i64(arr_len as u64);
                    Ok((ptr, len, elem_ty))
                }
                None => {
                    if let Some((Ty::Array(elem_ty, arr_len), cexpr)) =
                        self.checked.consts.get(bname).cloned()
                    {
                        if let Some(ro_p) = self.try_lower_const_array_ptr(&cexpr, &elem_ty, arr_len) {
                            let len = self.const_i64(arr_len as u64);
                            return Ok((ro_p, len, *elem_ty));
                        }
                    }
                    Err(format!("unsupported slice/buf `{bname}` in runtime requires"))
                }
                _ => Err(format!("unsupported slice/buf `{bname}` in runtime requires")),
            },
            ExprKind::MethodCall { receiver, method, type_args, args }
                if method == "as_slice" && type_args.is_empty() && args.is_empty() =>
            {
                self.lower_requires_slice_ptr_len(receiver)
            }
            ExprKind::Field { base, field } => {
                // Only allow field projections rooted at a simple var/field chain (never arbitrary expressions).
                let (sptr, sname) = self.lower_requires_struct_ptr(base)?;
                let sinfo = self
                    .checked
                    .structs
                    .get(&sname)
                    .ok_or_else(|| format!("unknown struct `{sname}` in requires"))?
                    .clone();
                let (fi, (_, fty, _)) = sinfo
                    .fields
                    .iter()
                    .enumerate()
                    .find(|(_, (n, _, _))| n == field)
                    .ok_or_else(|| format!("unknown field `{sname}.{field}` in requires"))?;
                let word_off = struct_field_word_off_checked(self.checked, &sname, fi) as u64;
                match fty {
                    Ty::Buf(elem_ty) => {
                        let w0 = self.const_i64(word_off);
                        let w1 = self.const_i64(word_off + 1);
                        let ptr = self.new_val();
                        let len = self.new_val();
                        self.emit(SsaInst::MemLoadU64 { dst: ptr, ptr: sptr, idx: w0 });
                        self.emit(SsaInst::MemLoadU64 { dst: len, ptr: sptr, idx: w1 });
                        Ok((ptr, len, (**elem_ty).clone()))
                    }
                    Ty::SliceU8 | Ty::Str => {
                        let w0 = self.const_i64(word_off);
                        let w1 = self.const_i64(word_off + 1);
                        let ptr = self.new_val();
                        let len = self.new_val();
                        self.emit(SsaInst::MemLoadU64 { dst: ptr, ptr: sptr, idx: w0 });
                        self.emit(SsaInst::MemLoadU64 { dst: len, ptr: sptr, idx: w1 });
                        Ok((ptr, len, Ty::U8))
                    }
                    Ty::Slice(elem_ty) => {
                        let w0 = self.const_i64(word_off);
                        let w1 = self.const_i64(word_off + 1);
                        let ptr = self.new_val();
                        let len = self.new_val();
                        self.emit(SsaInst::MemLoadU64 { dst: ptr, ptr: sptr, idx: w0 });
                        self.emit(SsaInst::MemLoadU64 { dst: len, ptr: sptr, idx: w1 });
                        Ok((ptr, len, (**elem_ty).clone()))
                    }
                    Ty::Array(elem_ty, arr_len) => {
                        let ptr = self.lower_buf_hdr_ptr(sptr, word_off);
                        let len = self.const_i64(*arr_len as u64);
                        Ok((ptr, len, (**elem_ty).clone()))
                    }
                    _ => Err(format!("field `{sname}.{field}` is not a slice/buf/array in runtime requires")),
                }
            }
            _ => Err("unsupported slice/buf base expression in runtime requires".to_string()),
        }
    }

    fn lower_requires_struct_ptr(&mut self, expr: &Expr) -> Result<(ValId, String), String> {
        match &expr.kind {
            ExprKind::Var(name) => match self.vars.get(name).cloned() {
                Some(VarLoc::StructPtr(sname, slot)) => {
                    let p = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: p, slot, ty: SsaTy::Ptr });
                    Ok((p, sname))
                }
                _ => Err(format!("variable `{name}` is not a struct in runtime requires")),
            },
            ExprKind::Field { base, field } => {
                let (p, sname) = self.lower_requires_struct_ptr(base)?;
                let sinfo = self
                    .checked
                    .structs
                    .get(&sname)
                    .ok_or_else(|| format!("unknown struct `{sname}` in requires"))?
                    .clone();
                let (fi, (_, fty, _)) = sinfo
                    .fields
                    .iter()
                    .enumerate()
                    .find(|(_, (n, _, _))| n == field)
                    .ok_or_else(|| format!("unknown field `{sname}.{field}` in requires"))?;
                let Ty::Struct(inner_st) = fty else {
                    return Err(format!("field `{sname}.{field}` is not a struct in runtime requires"));
                };
                let word_off = struct_field_word_off_checked(self.checked, &sname, fi) as u64;
                let inner_p = self.lower_buf_hdr_ptr(p, word_off);
                Ok((inner_p, inner_st.clone()))
            }
            _ => Err("unsupported struct base expression in runtime requires".to_string()),
        }
    }

    fn lower_requires_call_arg(
        &mut self,
        expr: &Expr,
        pty: &Ty,
        out: &mut Vec<ValId>,
    ) -> Result<(), String> {
        match pty {
            Ty::SliceU8 | Ty::Slice(_) | Ty::Str => {
                let (p, l, _) = self.lower_requires_slice_ptr_len(expr)?;
                out.push(p);
                out.push(l);
                Ok(())
            }
            Ty::Buf(_) => {
                if let ExprKind::Var(name) = &expr.kind {
                    if let Some(VarLoc::Buf(slot, _)) = self.vars.get(name).cloned() {
                        let v = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: v, slot, ty: SsaTy::I64 });
                        out.push(v);
                        return Ok(());
                    }
                }
                Err("unsupported Buf argument expression in runtime requires call".to_string())
            }
            Ty::Struct(_) => {
                let (p, _) = self.lower_requires_struct_ptr(expr)?;
                out.push(p);
                Ok(())
            }
            Ty::Bool
            | Ty::U8
            | Ty::U16
            | Ty::U32
            | Ty::U64
            | Ty::Usize
            | Ty::I8
            | Ty::I16
            | Ty::I32
            | Ty::I64
            | Ty::Isize
            | Ty::RefinedUsize { .. } => {
                let v = self.lower_requires_scalar(expr)?;
                out.push(v);
                Ok(())
            }
            _ => Err(format!("unsupported parameter type `{pty:?}` in runtime requires call")),
        }
    }

    /// Emit a fail-closed, short-circuiting, overflow-checked runtime guard for a `requires` clause.
    fn emit_requires_guard(&mut self, expr: &Expr) -> Result<(), String> {
        if let ExprKind::Binary { op: BinOp::And, lhs, rhs } = &expr.kind {
            self.emit_requires_guard(lhs)?;
            self.emit_requires_guard(rhs)?;
            return Ok(());
        }
        let cond = self.lower_requires_scalar(expr)?;
        self.emit_req_check(cond);
        Ok(())
    }

    /// Exhaustively lower a scalar expression inside a runtime `requires` guard, trapping on ANY
    /// integer overflow/underflow, shift overflow/OOB shift, narrowing/sign-changing cast failure,
    /// div-by-zero, or out-of-bounds array/slice/load access. Zero `_ =>` fallback to unchecked
    /// `lower_expr_scalar`.
    /// Before `lhs <op> rhs` in a run-time contract check, trap if an operand does not fit in
    /// `op_ty`: proofs use the exact value, so a check must not continue with a reinterpreted one.
    fn emit_requires_operand_sign_checks(&mut self, op_ty: &Ty, operands: [(&Expr, &Ty, ValId); 2]) {
        for (e, ty, v) in operands {
            let reinterprets = !is_untyped_int_expr(e)
                && ty.is_int()
                && ty.is_signed_int() != op_ty.is_signed_int()
                && (ty.is_signed_int() || ty.int_bits() == op_ty.int_bits());
            if reinterprets {
                let zero = self.const_i64(0);
                let ok = self.new_val();
                self.emit(SsaInst::BinOp { dst: ok, op: SsaBinOp::SGe, lhs: v, rhs: zero });
                self.emit_req_check(ok);
            }
        }
    }

    fn lower_requires_scalar(&mut self, expr: &Expr) -> Result<ValId, String> {
        if let Some(v) = untyped_int_value(expr) {
            return Ok(self.const_i64(v as u64));
        }
        match &expr.kind {
            ExprKind::Int(v) => {
                let u = u64::try_from(*v)
                    .map_err(|_| format!("integer literal `{v}` out of u64 range in runtime requires"))?;
                Ok(self.const_i64(u))
            }
            ExprKind::Byte(b) => Ok(self.const_i64(*b as u64)),
            ExprKind::Bool(b) => Ok(self.const_i64(u64::from(*b))),
            ExprKind::Var(name) => match self.vars.get(name).cloned() {
                Some(VarLoc::Scalar(slot, SsaTy::I64)) => {
                    let dst = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst, slot, ty: SsaTy::I64 });
                    Ok(dst)
                }
                Some(VarLoc::InoutScalar(ptr_slot, SsaTy::I64)) => {
                    Ok(self.emit_load_inout_scalar(ptr_slot, SsaTy::I64))
                }
                None => {
                    if let Some((cty, cexpr)) = self.checked.consts.get(name).cloned() {
                        if matches!(
                            cty,
                            Ty::Bool
                                | Ty::U8
                                | Ty::U16
                                | Ty::U32
                                | Ty::U64
                                | Ty::Usize
                                | Ty::I8
                                | Ty::I16
                                | Ty::I32
                                | Ty::I64
                                | Ty::Isize
                        ) {
                            let v = self.lower_requires_scalar(&cexpr)?;
                            self.emit_requires_sub64_range_check(v, &cty);
                            return Ok(v);
                        }
                    }
                    Err(format!("unsupported variable `{name}` in runtime requires"))
                }
                _ => Err(format!("non-scalar variable `{name}` in runtime requires")),
            },
            ExprKind::Field { base, field } => {
                let is_struct_base = matches!(self.infer_expr_ty(base), Ty::Struct(_))
                    || matches!(
                        &base.kind,
                        ExprKind::Var(n) if matches!(self.vars.get(n), Some(VarLoc::StructPtr(_, _)))
                    );
                if !is_struct_base {
                    if field == "len" {
                        let (_, len, _) = self.lower_requires_slice_ptr_len(base)?;
                        return Ok(len);
                    }
                    if field == "cap" {
                        if let ExprKind::Var(bname) = &base.kind {
                            if let Some(VarLoc::Buf(hdr_slot, _)) = self.vars.get(bname).cloned() {
                                let hdr = self.new_val();
                                self.emit(SsaInst::SlotLoad { dst: hdr, slot: hdr_slot, ty: SsaTy::I64 });
                                let c2 = self.const_i64(2);
                                let dst = self.new_val();
                                self.emit(SsaInst::MemLoadU64 { dst, ptr: hdr, idx: c2 });
                                return Ok(dst);
                            }
                        }
                        return Err("unsupported `.cap` base in runtime requires".to_string());
                    }
                }
                let (ptr, sname) = self.lower_requires_struct_ptr(base)?;
                let sinfo = self
                    .checked
                    .structs
                    .get(&sname)
                    .ok_or_else(|| format!("unknown struct `{sname}` in requires"))?
                    .clone();
                let (fi, (_, fty, _)) = sinfo
                    .fields
                    .iter()
                    .enumerate()
                    .find(|(_, (n, _, _))| n == field)
                    .ok_or_else(|| format!("unknown field `{sname}.{field}` in requires"))?;
                if !matches!(
                    fty,
                    Ty::Bool
                        | Ty::U8
                        | Ty::U16
                        | Ty::U32
                        | Ty::U64
                        | Ty::Usize
                        | Ty::I8
                        | Ty::I16
                        | Ty::I32
                        | Ty::I64
                        | Ty::Isize
                        | Ty::RefinedUsize { .. }
                ) {
                    return Err(format!("non-integer struct field `{sname}.{field}` in runtime requires"));
                }
                let word_off = struct_field_word_off_checked(self.checked, &sname, fi) as u64;
                let idx = self.const_i64(word_off);
                let raw = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: raw, ptr, idx });
                Ok(self.unpack_field_from_u64(fty, raw))
            }
            ExprKind::Index { base, index } => {
                let idx = self.lower_requires_scalar(index)?;
                let idx_slot = self.new_slot(SsaTy::I64);
                self.emit(SsaInst::SlotStore { slot: idx_slot, val: idx });
                let (ptr, len_v, elem_ty) = self.lower_requires_slice_ptr_len(base)?;
                let idx_v = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: idx_v, slot: idx_slot, ty: SsaTy::I64 });
                let it = self.infer_expr_ty(index);
                if it.is_signed_int() || matches!(index.kind, ExprKind::Neg(_)) {
                    let z = self.const_i64(0);
                    let ge0 = self.new_val();
                    self.emit(SsaInst::BinOp { dst: ge0, op: SsaBinOp::SGe, lhs: idx_v, rhs: z });
                    self.emit_req_check(ge0);
                }
                let lt = self.new_val();
                self.emit(SsaInst::BinOp { dst: lt, op: SsaBinOp::Lt, lhs: idx_v, rhs: len_v });
                self.emit_req_check(lt);
                if !matches!(
                    elem_ty,
                    Ty::Bool
                        | Ty::U8
                        | Ty::U16
                        | Ty::U32
                        | Ty::U64
                        | Ty::Usize
                        | Ty::I8
                        | Ty::I16
                        | Ty::I32
                        | Ty::I64
                        | Ty::Isize
                        | Ty::RefinedUsize { .. }
                ) {
                    return Err(format!("non-scalar element type `{elem_ty:?}` in runtime requires index"));
                }
                Ok(self.emit_typed_load(&elem_ty, ptr, idx_v))
            }
            ExprKind::Not(inner) => {
                let ity = self.infer_expr_ty(inner);
                let v = self.lower_requires_scalar(inner)?;
                if ity.is_int() {
                    let ones = self.const_i64(u64::MAX);
                    let dst = self.new_val();
                    self.emit(SsaInst::BinOp { dst, op: SsaBinOp::BitXor, lhs: v, rhs: ones });
                    let normed = if Self::is_sub64_int(&ity) && !self.is_untyped_int_expr(inner) {
                        self.emit_int_norm(dst, &ity)
                    } else {
                        dst
                    };
                    Ok(normed)
                } else {
                    let z = self.const_i64(0);
                    let dst = self.new_val();
                    self.emit(SsaInst::BinOp { dst, op: SsaBinOp::Eq, lhs: v, rhs: z });
                    Ok(dst)
                }
            }
            ExprKind::Neg(inner) => {
                if let ExprKind::Int(n) = inner.kind {
                    if let Ok(sv) = i64::try_from(-(n as i128)) {
                        return Ok(self.const_i64(sv as u64));
                    }
                    return Err(format!("signed integer literal `-{n}` out of i64 range in requires"));
                }
                let v = self.lower_requires_scalar(inner)?;
                let ty = self.infer_expr_ty(inner);
                let z = self.const_i64(0);
                if ty.is_signed_int() {
                    let min_i64 = self.const_i64(i64::MIN as u64);
                    let ok = self.new_val();
                    self.emit(SsaInst::BinOp { dst: ok, op: SsaBinOp::Ne, lhs: v, rhs: min_i64 });
                    self.emit_req_check(ok);
                } else {
                    let ok = self.new_val();
                    self.emit(SsaInst::BinOp { dst: ok, op: SsaBinOp::Eq, lhs: v, rhs: z });
                    self.emit_req_check(ok);
                }
                let dst = self.new_val();
                self.emit(SsaInst::BinOp { dst, op: SsaBinOp::Sub, lhs: z, rhs: v });
                self.emit_requires_sub64_range_check(dst, &ty);
                Ok(dst)
            }
            ExprKind::Cast { expr: inner, ty } => {
                let dst_ty = resolve_type_expr_ssa(ty, self.checked)
                    .unwrap_or_else(|| resolve_elem_ty(ty));
                let (dst_signed, dst_lo, dst_hi): (bool, i64, u64) = match dst_ty {
                    Ty::Bool => (false, 0, 1),
                    Ty::U8 => (false, 0, u8::MAX as u64),
                    Ty::U16 => (false, 0, u16::MAX as u64),
                    Ty::U32 => (false, 0, u32::MAX as u64),
                    Ty::U64 | Ty::Usize => (false, 0, u64::MAX),
                    Ty::I8 => (true, i8::MIN as i64, i8::MAX as u64),
                    Ty::I16 => (true, i16::MIN as i64, i16::MAX as u64),
                    Ty::I32 => (true, i32::MIN as i64, i32::MAX as u64),
                    Ty::I64 | Ty::Isize => (true, i64::MIN, i64::MAX as u64),
                    _ => return Err(format!("unsupported cast target `{dst_ty:?}` in runtime requires")),
                };
                let src_ty = self.infer_expr_ty(inner);
                let src_signed = src_ty.is_signed_int() || matches!(inner.kind, ExprKind::Neg(_));
                let v = self.lower_requires_scalar(inner)?;
                match (src_signed, dst_signed) {
                    (true, false) => {
                        let z = self.const_i64(0);
                        let ge0 = self.new_val();
                        self.emit(SsaInst::BinOp { dst: ge0, op: SsaBinOp::SGe, lhs: v, rhs: z });
                        self.emit_req_check(ge0);
                        if dst_hi < i64::MAX as u64 {
                            let hi_v = self.const_i64(dst_hi);
                            let le_hi = self.new_val();
                            self.emit(SsaInst::BinOp { dst: le_hi, op: SsaBinOp::SLe, lhs: v, rhs: hi_v });
                            self.emit_req_check(le_hi);
                        }
                    }
                    (false, true) => {
                        let hi_v = self.const_i64(dst_hi);
                        let le_hi = self.new_val();
                        self.emit(SsaInst::BinOp { dst: le_hi, op: SsaBinOp::Le, lhs: v, rhs: hi_v });
                        self.emit_req_check(le_hi);
                    }
                    (true, true) => {
                        if dst_lo > i64::MIN {
                            let lo_v = self.const_i64(dst_lo as u64);
                            let ge_lo = self.new_val();
                            self.emit(SsaInst::BinOp { dst: ge_lo, op: SsaBinOp::SGe, lhs: v, rhs: lo_v });
                            self.emit_req_check(ge_lo);
                        }
                        if dst_hi < i64::MAX as u64 {
                            let hi_v = self.const_i64(dst_hi);
                            let le_hi = self.new_val();
                            self.emit(SsaInst::BinOp { dst: le_hi, op: SsaBinOp::SLe, lhs: v, rhs: hi_v });
                            self.emit_req_check(le_hi);
                        }
                    }
                    (false, false) => {
                        if dst_hi < u64::MAX {
                            let hi_v = self.const_i64(dst_hi);
                            let le_hi = self.new_val();
                            self.emit(SsaInst::BinOp { dst: le_hi, op: SsaBinOp::Le, lhs: v, rhs: hi_v });
                            self.emit_req_check(le_hi);
                        }
                    }
                }
                Ok(v)
            }
            ExprKind::Binary { op, lhs, rhs } => match op {
                BinOp::And | BinOp::Or => {
                    let l = self.lower_requires_scalar(lhs)?;
                    let res_slot = self.new_slot(SsaTy::I64);
                    let rhs_bb = self.new_block(false);
                    let short_bb = self.new_block(false);
                    let join_bb = self.new_block(false);
                    if *op == BinOp::And {
                        self.terminate(Terminator::Branch {
                            cond: l,
                            then_bb: rhs_bb,
                            then_args: Vec::new(),
                            else_bb: short_bb,
                            else_args: Vec::new(),
                        });
                        self.cur_bb = rhs_bb;
                        let r = self.lower_requires_scalar(rhs)?;
                        self.emit(SsaInst::SlotStore { slot: res_slot, val: r });
                        self.terminate(Terminator::Jump { target: join_bb, args: Vec::new() });
                        self.cur_bb = short_bb;
                        let z = self.const_i64(0);
                        self.emit(SsaInst::SlotStore { slot: res_slot, val: z });
                        self.terminate(Terminator::Jump { target: join_bb, args: Vec::new() });
                    } else {
                        self.terminate(Terminator::Branch {
                            cond: l,
                            then_bb: short_bb,
                            then_args: Vec::new(),
                            else_bb: rhs_bb,
                            else_args: Vec::new(),
                        });
                        self.cur_bb = short_bb;
                        let one = self.const_i64(1);
                        self.emit(SsaInst::SlotStore { slot: res_slot, val: one });
                        self.terminate(Terminator::Jump { target: join_bb, args: Vec::new() });
                        self.cur_bb = rhs_bb;
                        let r = self.lower_requires_scalar(rhs)?;
                        self.emit(SsaInst::SlotStore { slot: res_slot, val: r });
                        self.terminate(Terminator::Jump { target: join_bb, args: Vec::new() });
                    }
                    self.cur_bb = join_bb;
                    let dst = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst, slot: res_slot, ty: SsaTy::I64 });
                    Ok(dst)
                }
                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                    let lt = self.infer_expr_ty(lhs);
                    let rt = self.infer_expr_ty(rhs);
                    if lt.is_int128() || rt.is_int128() || lt.is_float() || rt.is_float() {
                        return Err("unsupported float/128-bit comparison in runtime requires".to_string());
                    }
                    let l = self.lower_requires_scalar(lhs)?;
                    let r = self.lower_requires_scalar(rhs)?;
                    Ok(self.emit_exact_int_cmp(*op, lhs, rhs, &lt, &rt, l, r))
                }
                BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor => {
                    let lt = self.infer_expr_ty(lhs);
                    let rt = self.infer_expr_ty(rhs);
                    if lt.is_int128() || rt.is_int128() || lt.is_float() || rt.is_float() {
                        return Err("unsupported bitwise operand type in runtime requires".to_string());
                    }
                    let op_ty = self.binop_int_ty(*op, lhs, rhs, &lt, &rt);
                    let l = self.lower_requires_scalar(lhs)?;
                    let r = self.lower_requires_scalar(rhs)?;
                    self.emit_requires_operand_sign_checks(&op_ty, [(lhs, &lt, l), (rhs, &rt, r)]);
                    let sop = match op {
                        BinOp::BitAnd => SsaBinOp::BitAnd,
                        BinOp::BitOr => SsaBinOp::BitOr,
                        BinOp::BitXor => SsaBinOp::BitXor,
                        _ => unreachable!(),
                    };
                    let dst = self.new_val();
                    self.emit(SsaInst::BinOp { dst, op: sop, lhs: l, rhs: r });
                    Ok(dst)
                }
                BinOp::Shl | BinOp::Shr => {
                    let lt = self.infer_expr_ty(lhs);
                    let rt = self.infer_expr_ty(rhs);
                    let op_ty = self.binop_int_ty(*op, lhs, rhs, &lt, &rt);
                    if op_ty.is_int128() || lt.is_float() || rt.is_float() {
                        return Err("unsupported shift operand type in runtime requires".to_string());
                    }
                    let width_bits = op_ty.int_bits().unwrap_or(64) as u64;
                    let is_signed = op_ty.is_signed_int();
                    let l = self.lower_requires_scalar(lhs)?;
                    let r = self.lower_requires_scalar(rhs)?;
                    if rt.is_signed_int() || matches!(rhs.kind, ExprKind::Neg(_)) {
                        let z = self.const_i64(0);
                        let ge0 = self.new_val();
                        self.emit(SsaInst::BinOp { dst: ge0, op: SsaBinOp::SGe, lhs: r, rhs: z });
                        self.emit_req_check(ge0);
                    }
                    let wb = self.const_i64(width_bits);
                    let r_ok = self.new_val();
                    self.emit(SsaInst::BinOp { dst: r_ok, op: SsaBinOp::Lt, lhs: r, rhs: wb });
                    self.emit_req_check(r_ok);
                    if *op == BinOp::Shr {
                        let sop = if is_signed { SsaBinOp::AShr } else { SsaBinOp::Shr };
                        let dst = self.new_val();
                        self.emit(SsaInst::BinOp { dst, op: sop, lhs: l, rhs: r });
                        Ok(dst)
                    } else {
                        let res = self.new_val();
                        self.emit(SsaInst::BinOp { dst: res, op: SsaBinOp::Shl, lhs: l, rhs: r });
                        let back = self.new_val();
                        let rev_op = if is_signed { SsaBinOp::AShr } else { SsaBinOp::Shr };
                        self.emit(SsaInst::BinOp { dst: back, op: rev_op, lhs: res, rhs: r });
                        let no_ov = self.new_val();
                        self.emit(SsaInst::BinOp { dst: no_ov, op: SsaBinOp::Eq, lhs: back, rhs: l });
                        self.emit_req_check(no_ov);
                        self.emit_requires_sub64_range_check(res, &op_ty);
                        Ok(res)
                    }
                }
                BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod => {
                    let lt = self.infer_expr_ty(lhs);
                    let rt = self.infer_expr_ty(rhs);
                    let op_ty = self.binop_int_ty(*op, lhs, rhs, &lt, &rt);
                    if op_ty.is_int128() || lt.is_float() || rt.is_float() {
                        return Err("unsupported float/128-bit arithmetic in runtime requires".to_string());
                    }
                    let l = self.lower_requires_scalar(lhs)?;
                    let r = self.lower_requires_scalar(rhs)?;
                    self.emit_requires_operand_sign_checks(&op_ty, [(lhs, &lt, l), (rhs, &rt, r)]);
                    let is_signed = op_ty.is_signed_int();
                    let dst = match op {
                        BinOp::Add => {
                            let sum = self.new_val();
                            self.emit(SsaInst::BinOp { dst: sum, op: SsaBinOp::Add, lhs: l, rhs: r });
                            if is_signed {
                                let x1 = self.new_val();
                                self.emit(SsaInst::BinOp { dst: x1, op: SsaBinOp::BitXor, lhs: sum, rhs: l });
                                let x2 = self.new_val();
                                self.emit(SsaInst::BinOp { dst: x2, op: SsaBinOp::BitXor, lhs: sum, rhs: r });
                                let ov = self.new_val();
                                self.emit(SsaInst::BinOp { dst: ov, op: SsaBinOp::BitAnd, lhs: x1, rhs: x2 });
                                let z = self.const_i64(0);
                                let ok = self.new_val();
                                self.emit(SsaInst::BinOp { dst: ok, op: SsaBinOp::SGe, lhs: ov, rhs: z });
                                self.emit_req_check(ok);
                            } else {
                                let ok = self.new_val();
                                self.emit(SsaInst::BinOp { dst: ok, op: SsaBinOp::Ge, lhs: sum, rhs: l });
                                self.emit_req_check(ok);
                            }
                            sum
                        }
                        BinOp::Sub => {
                            let diff = self.new_val();
                            self.emit(SsaInst::BinOp { dst: diff, op: SsaBinOp::Sub, lhs: l, rhs: r });
                            if is_signed {
                                let x1 = self.new_val();
                                self.emit(SsaInst::BinOp { dst: x1, op: SsaBinOp::BitXor, lhs: l, rhs: r });
                                let x2 = self.new_val();
                                self.emit(SsaInst::BinOp { dst: x2, op: SsaBinOp::BitXor, lhs: l, rhs: diff });
                                let ov = self.new_val();
                                self.emit(SsaInst::BinOp { dst: ov, op: SsaBinOp::BitAnd, lhs: x1, rhs: x2 });
                                let z = self.const_i64(0);
                                let ok = self.new_val();
                                self.emit(SsaInst::BinOp { dst: ok, op: SsaBinOp::SGe, lhs: ov, rhs: z });
                                self.emit_req_check(ok);
                            } else {
                                let ok = self.new_val();
                                self.emit(SsaInst::BinOp { dst: ok, op: SsaBinOp::Ge, lhs: l, rhs: r });
                                self.emit_req_check(ok);
                            }
                            diff
                        }
                        BinOp::Mul => {
                            let prod = self.new_val();
                            self.emit(SsaInst::BinOp { dst: prod, op: SsaBinOp::Mul, lhs: l, rhs: r });
                            let z = self.const_i64(0);
                            let l_nz = self.new_val();
                            self.emit(SsaInst::BinOp { dst: l_nz, op: SsaBinOp::Ne, lhs: l, rhs: z });
                            let chk_bb = self.new_block(false);
                            let done_bb = self.new_block(false);
                            self.terminate(Terminator::Branch {
                                cond: l_nz,
                                then_bb: chk_bb,
                                then_args: Vec::new(),
                                else_bb: done_bb,
                                else_args: Vec::new(),
                            });
                            self.cur_bb = chk_bb;
                            if is_signed {
                                let m1 = self.const_i64(-1i64 as u64);
                                let is_m1 = self.new_val();
                                self.emit(SsaInst::BinOp { dst: is_m1, op: SsaBinOp::Eq, lhs: l, rhs: m1 });
                                let m1_bb = self.new_block(false);
                                let div_bb = self.new_block(false);
                                self.terminate(Terminator::Branch {
                                    cond: is_m1,
                                    then_bb: m1_bb,
                                    then_args: Vec::new(),
                                    else_bb: div_bb,
                                    else_args: Vec::new(),
                                });
                                self.cur_bb = m1_bb;
                                let min_i64 = self.const_i64(i64::MIN as u64);
                                let r_ok = self.new_val();
                                self.emit(SsaInst::BinOp { dst: r_ok, op: SsaBinOp::Ne, lhs: r, rhs: min_i64 });
                                self.emit_req_check(r_ok);
                                self.terminate(Terminator::Jump { target: done_bb, args: Vec::new() });
                                self.cur_bb = div_bb;
                                let q = self.new_val();
                                self.emit(SsaInst::BinOp { dst: q, op: SsaBinOp::SDiv, lhs: prod, rhs: l });
                                let ok = self.new_val();
                                self.emit(SsaInst::BinOp { dst: ok, op: SsaBinOp::Eq, lhs: q, rhs: r });
                                self.emit_req_check(ok);
                                self.terminate(Terminator::Jump { target: done_bb, args: Vec::new() });
                            } else {
                                let q = self.new_val();
                                self.emit(SsaInst::BinOp { dst: q, op: SsaBinOp::UDiv, lhs: prod, rhs: l });
                                let ok = self.new_val();
                                self.emit(SsaInst::BinOp { dst: ok, op: SsaBinOp::Eq, lhs: q, rhs: r });
                                self.emit_req_check(ok);
                                self.terminate(Terminator::Jump { target: done_bb, args: Vec::new() });
                            }
                            self.cur_bb = done_bb;
                            prod
                        }
                        BinOp::Div | BinOp::Mod => {
                            let z = self.const_i64(0);
                            let nz = self.new_val();
                            self.emit(SsaInst::BinOp { dst: nz, op: SsaBinOp::Ne, lhs: r, rhs: z });
                            self.emit_req_check(nz);
                            if is_signed {
                                let min_i64 = self.const_i64(i64::MIN as u64);
                                let m1 = self.const_i64(-1i64 as u64);
                                let is_min = self.new_val();
                                self.emit(SsaInst::BinOp { dst: is_min, op: SsaBinOp::Eq, lhs: l, rhs: min_i64 });
                                let is_m1 = self.new_val();
                                self.emit(SsaInst::BinOp { dst: is_m1, op: SsaBinOp::Eq, lhs: r, rhs: m1 });
                                let bad = self.new_val();
                                self.emit(SsaInst::BinOp { dst: bad, op: SsaBinOp::BitAnd, lhs: is_min, rhs: is_m1 });
                                let ok = self.new_val();
                                self.emit(SsaInst::BinOp { dst: ok, op: SsaBinOp::Eq, lhs: bad, rhs: z });
                                self.emit_req_check(ok);
                            }
                            let sop = match (op, is_signed) {
                                (BinOp::Div, true) => SsaBinOp::SDiv,
                                (BinOp::Div, false) => SsaBinOp::UDiv,
                                (BinOp::Mod, true) => SsaBinOp::SRem,
                                _ => SsaBinOp::URem,
                            };
                            let res = self.new_val();
                            self.emit(SsaInst::BinOp { dst: res, op: sop, lhs: l, rhs: r });
                            res
                        }
                        _ => unreachable!(),
                    };
                    self.emit_requires_sub64_range_check(dst, &op_ty);
                    Ok(dst)
                }
                BinOp::Implies => Err("implication `=>` is not executable at runtime".to_string()),
            },
            ExprKind::Call { callee, type_args, args } => {
                if !type_args.is_empty() || callee == "old" {
                    return Err(format!("unsupported call `{callee}` in runtime requires"));
                }
                if args.iter().any(|a| a.mode != ArgMode::Borrow) {
                    return Err(format!("non-borrow argument to `{callee}` in runtime requires"));
                }
                match callee.as_str() {
                    "min" | "max" => {
                        if args.len() != 2 {
                            return Err(format!("`{callee}` expects 2 arguments in runtime requires"));
                        }
                        let t0 = self.infer_expr_ty(&args[0].expr);
                        let t1 = self.infer_expr_ty(&args[1].expr);
                        if t0.is_float() || t1.is_float() || t0.is_int128() || t1.is_int128() {
                            return Err(format!("unsupported float/128-bit `{callee}` in runtime requires"));
                        }
                        let a = self.lower_requires_scalar(&args[0].expr)?;
                        let b = self.lower_requires_scalar(&args[1].expr)?;
                        let op = if callee == "min" { BinOp::Lt } else { BinOp::Gt };
                        let cond = self.emit_exact_int_cmp(op, &args[0].expr, &args[1].expr, &t0, &t1, a, b);
                        let dst = self.new_val();
                        self.emit(SsaInst::Select { dst, cond, if_true: a, if_false: b });
                        Ok(dst)
                    }
                    "select" => {
                        if args.len() != 3 {
                            return Err("`select` expects 3 arguments in runtime requires".to_string());
                        }
                        let cond = self.lower_requires_scalar(&args[0].expr)?;
                        let a = self.lower_requires_scalar(&args[1].expr)?;
                        let b = self.lower_requires_scalar(&args[2].expr)?;
                        let dst = self.new_val();
                        self.emit(SsaInst::Select { dst, cond, if_true: a, if_false: b });
                        Ok(dst)
                    }
                    "trailing_zeros" => {
                        if args.len() != 1 {
                            return Err("`trailing_zeros` expects 1 argument in runtime requires".to_string());
                        }
                        let v = self.lower_requires_scalar(&args[0].expr)?;
                        let dst = self.new_val();
                        self.emit(SsaInst::Ctz64 { dst, val: v });
                        Ok(dst)
                    }
                    _ => {
                        let resolved = self.resolve_path_callee(callee);
                        let lsig = self
                            .fn_sigs
                            .get(&resolved)
                            .cloned()
                            .ok_or_else(|| format!("unsupported call `{callee}` in runtime requires"))?;
                        let sig = self
                            .checked
                            .fns
                            .get(&resolved)
                            .cloned()
                            .ok_or_else(|| format!("missing signature for `{callee}` in runtime requires"))?;
                        let has_struct_cabi = lsig.use_c_abi
                            && (matches!(sig.ret, Ty::Struct(_))
                                || sig.params.iter().any(|(_, _, t)| matches!(t, Ty::Struct(_))));
                        if sig.is_spec || lsig.ret != SsaTy::I64 || has_struct_cabi {
                            return Err(format!("non-scalar/spec/C-ABI call `{callee}` in runtime requires"));
                        }
                        if sig.params.len() != args.len() {
                            return Err(format!("arity mismatch calling `{callee}` in runtime requires"));
                        }
                        let mut flat_args = Vec::new();
                        for ((pmode, _, pty), a) in sig.params.iter().zip(args.iter()) {
                            if *pmode != ParamMode::Borrow {
                                return Err(format!("`inout`/`move` param in `{callee}` not allowed in runtime requires"));
                            }
                            self.lower_requires_call_arg(&a.expr, pty, &mut flat_args)?;
                        }
                        let dst = self.new_val();
                        if lsig.use_c_abi {
                            let mut arg_abis = Vec::with_capacity(sig.params.len());
                            for (_, _, pty) in &sig.params {
                                arg_abis.push(ty_to_c_abi_arg(&self.checked.structs, pty)?);
                            }
                            let ret_abi = ty_to_c_abi_arg(&self.checked.structs, &sig.ret)?;
                            self.emit(SsaInst::CallC {
                                dst: Some(dst),
                                callee: resolved,
                                args: flat_args,
                                arg_abis,
                                ret_abi,
                                ret_ptr: None,
                            });
                        } else {
                            self.emit_user_call(Some(dst), resolved, flat_args, SsaTy::I64);
                        }
                        Ok(dst)
                    }
                }
            }
            ExprKind::MethodCall { receiver, method, type_args, args } => {
                if !type_args.is_empty() {
                    return Err(format!("generic method `.{method}()` not supported in runtime requires"));
                }
                if args.iter().any(|a| a.mode != ArgMode::Borrow) {
                    return Err(format!("non-borrow argument to `.{method}()` in runtime requires"));
                }
                match method.as_str() {
                    "load_u32_le" | "load_u64_le" => {
                        if args.len() != 1 {
                            return Err(format!("`.{method}()` expects 1 argument in runtime requires"));
                        }
                        let width = if method == "load_u64_le" { 8u64 } else { 4u64 };
                        let idx = self.lower_requires_scalar(&args[0].expr)?;
                        let idx_slot = self.new_slot(SsaTy::I64);
                        self.emit(SsaInst::SlotStore { slot: idx_slot, val: idx });
                        let (base_ptr, len_v, _) = self.lower_requires_slice_ptr_len(receiver)?;
                        let idx_v = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: idx_v, slot: idx_slot, ty: SsaTy::I64 });
                        let it = self.infer_expr_ty(&args[0].expr);
                        if it.is_signed_int() || matches!(args[0].expr.kind, ExprKind::Neg(_)) {
                            let z = self.const_i64(0);
                            let ge0 = self.new_val();
                            self.emit(SsaInst::BinOp { dst: ge0, op: SsaBinOp::SGe, lhs: idx_v, rhs: z });
                            self.emit_req_check(ge0);
                        }
                        // Overflow-free bounds check: `idx <= len && len - idx >= width`
                        let le_len = self.new_val();
                        self.emit(SsaInst::BinOp { dst: le_len, op: SsaBinOp::Le, lhs: idx_v, rhs: len_v });
                        self.emit_req_check(le_len);
                        let rem = self.new_val();
                        self.emit(SsaInst::BinOp { dst: rem, op: SsaBinOp::Sub, lhs: len_v, rhs: idx_v });
                        let wv = self.const_i64(width);
                        let ge_w = self.new_val();
                        self.emit(SsaInst::BinOp { dst: ge_w, op: SsaBinOp::Ge, lhs: rem, rhs: wv });
                        self.emit_req_check(ge_w);
                        let ptr = self.new_val();
                        self.emit(SsaInst::BinOp { dst: ptr, op: SsaBinOp::Add, lhs: base_ptr, rhs: idx_v });
                        let zero = self.const_i64(0);
                        let dst = self.new_val();
                        if method == "load_u64_le" {
                            self.emit(SsaInst::MemLoadU64 { dst, ptr, idx: zero });
                        } else {
                            self.emit(SsaInst::MemLoadU32 { dst, ptr, idx: zero });
                        }
                        Ok(dst)
                    }
                    _ => {
                        let (recv_ptr, sname) = self.lower_requires_struct_ptr(receiver)?;
                        let resolved = self.resolve_path_callee(&format!("{sname}::{method}"));
                        let lsig = self
                            .fn_sigs
                            .get(&resolved)
                            .cloned()
                            .ok_or_else(|| format!("unsupported method `.{method}()` in runtime requires"))?;
                        let sig = self
                            .checked
                            .fns
                            .get(&resolved)
                            .cloned()
                            .ok_or_else(|| format!("missing signature for `{sname}::{method}` in runtime requires"))?;
                        let has_struct_cabi = lsig.use_c_abi
                            && (matches!(sig.ret, Ty::Struct(_))
                                || sig.params.iter().any(|(_, _, t)| matches!(t, Ty::Struct(_))));
                        if sig.is_spec || lsig.ret != SsaTy::I64 || has_struct_cabi {
                            return Err(format!("non-scalar/spec/C-ABI method `{sname}::{method}` in runtime requires"));
                        }
                        if sig.params.len() != args.len() + 1 || sig.params[0].0 != ParamMode::Borrow {
                            return Err(format!("invalid signature for `{sname}::{method}` in runtime requires"));
                        }
                        let mut flat_args = vec![recv_ptr];
                        for ((pmode, _, pty), a) in sig.params[1..].iter().zip(args.iter()) {
                            if *pmode != ParamMode::Borrow {
                                return Err(format!("`inout`/`move` param in `{sname}::{method}` not allowed in runtime requires"));
                            }
                            self.lower_requires_call_arg(&a.expr, pty, &mut flat_args)?;
                        }
                        let dst = self.new_val();
                        self.emit_user_call(Some(dst), resolved, flat_args, SsaTy::I64);
                        Ok(dst)
                    }
                }
            }
            ExprKind::Float(_, _)
            | ExprKind::Str(_)
            | ExprKind::Embed { .. }
            | ExprKind::StructLit { .. }
            | ExprKind::EnumLit { .. }
            | ExprKind::Match { .. }
            | ExprKind::If { .. }
            | ExprKind::IfLet { .. }
            | ExprKind::Block(_)
            | ExprKind::Tuple(_)
            | ExprKind::ArrayLit(_)
            | ExprKind::ArrayRepeat { .. }
            | ExprKind::SliceRange { .. }
            | ExprKind::Deref(_)
            | ExprKind::Try(_)
            | ExprKind::Forall { .. }
            | ExprKind::Exists { .. } => {
                Err(format!("unsupported expression `{:?}` in runtime requires", expr.kind))
            }
        }
    }
}

