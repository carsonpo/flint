//! Block, statement, control-flow, struct-init, and slice-expr SSA lowering.

use super::*;

impl<'a> FnBuilder<'a> {
    pub(super) fn lower_block(&mut self, blk: &Block) -> Result<Option<ValId>, String> {
        self.lower_block_typed(blk, None)
    }

    pub(super) fn lower_block_typed(
        &mut self,
        blk: &Block,
        expected: Option<SsaTy>,
    ) -> Result<Option<ValId>, String> {
        let sc_depth = self.push_scope();
        let saved_vars = self.vars.clone();
        let saved_var_tys = self.var_tys.clone();
        let last_provide_tail = blk.tail.is_none()
            && matches!(blk.stmts.last(), Some(Stmt::Provide { .. }));
        let n = if last_provide_tail {
            blk.stmts.len() - 1
        } else {
            blk.stmts.len()
        };
        for stmt in &blk.stmts[..n] {
            if self.is_terminated() {
                break;
            }
            self.lower_stmt(stmt)?;
        }
        let mut res = if self.is_terminated() {
            None
        } else if last_provide_tail {
            if let Some(Stmt::Provide { body, .. }) = blk.stmts.last() {
                self.lower_block_typed(body, expected)?
            } else {
                None
            }
        } else if let Some(tail) = &blk.tail {
            let exp = expected.or_else(|| {
                let it = self.infer_expr_ty(tail);
                if it == Ty::FloatLit { None } else { Some(ty_to_ssa_scalar(&it)) }
            });
            let v = self.lower_expr_typed(tail, exp)?;
            if let ExprKind::Var(vn) = &tail.kind {
                if matches!(self.vars.get(vn), Some(VarLoc::StructPtr(_, _))) {
                    self.mark_moved(vn);
                }
            }
            v
        } else {
            None
        };
        let has_cleanups = !self.scope_stack[sc_depth].cleanups.is_empty();
        if !self.is_terminated() && has_cleanups {
            if let Some(rv) = res {
                let rty = expected.unwrap_or_else(|| {
                    blk.tail
                        .as_ref()
                        .map(|t| ty_to_ssa_scalar(&self.infer_expr_ty(t)))
                        .unwrap_or(SsaTy::I64)
                });
                let tmp_ty = if rty == SsaTy::Void { SsaTy::I64 } else { rty };
                let tmp_slot = self.new_slot(tmp_ty);
                self.emit(SsaInst::SlotStore { slot: tmp_slot, val: rv });
                self.emit_cleanups_down_to(sc_depth)?;
                if !self.is_terminated() {
                    let reloaded = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: reloaded, slot: tmp_slot, ty: tmp_ty });
                    res = Some(reloaded);
                }
            } else {
                self.emit_cleanups_down_to(sc_depth)?;
            }
        }
        self.pop_scope();
        self.vars = saved_vars;
        self.var_tys = saved_var_tys;
        Ok(res)
    }

    pub(super) fn lower_block_struct_into(
        &mut self,
        blk: &Block,
        sname: &str,
        dst_ptr: ValId,
    ) -> Result<(), String> {
        let sc_depth = self.push_scope();
        let saved_vars = self.vars.clone();
        let saved_var_tys = self.var_tys.clone();
        for stmt in &blk.stmts {
            if self.is_terminated() {
                break;
            }
            self.lower_stmt(stmt)?;
        }
        if !self.is_terminated() {
            if let Some(tail) = &blk.tail {
                self.lower_struct_into(tail, sname, dst_ptr)?;
                if let ExprKind::Var(vn) = &tail.kind {
                    if matches!(self.vars.get(vn), Some(VarLoc::StructPtr(_, _))) {
                        self.mark_moved(vn);
                    }
                }
            }
            if !self.is_terminated() {
                self.emit_cleanups_down_to(sc_depth)?;
            }
        }
        self.pop_scope();
        self.vars = saved_vars;
        self.var_tys = saved_var_tys;
        Ok(())
    }

    pub(super) fn lower_block_slice(&mut self, blk: &Block) -> Result<(ValId, ValId), String> {
        let sc_depth = self.push_scope();
        let saved_vars = self.vars.clone();
        let saved_var_tys = self.var_tys.clone();
        for stmt in &blk.stmts {
            if self.is_terminated() {
                break;
            }
            self.lower_stmt(stmt)?;
        }
        let mut pair = if !self.is_terminated() {
            if let Some(tail) = &blk.tail {
                Some(self.lower_slice_expr(tail)?)
            } else {
                None
            }
        } else {
            None
        };
        let has_cleanups = !self.scope_stack[sc_depth].cleanups.is_empty();
        if !self.is_terminated() && has_cleanups {
            if let Some((p, l)) = pair {
                let ps = self.new_slot(SsaTy::Ptr);
                let ls = self.new_slot(SsaTy::I64);
                self.emit(SsaInst::SlotStore { slot: ps, val: p });
                self.emit(SsaInst::SlotStore { slot: ls, val: l });
                self.emit_cleanups_down_to(sc_depth)?;
                if !self.is_terminated() {
                    let p2 = self.new_val();
                    let l2 = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: p2, slot: ps, ty: SsaTy::Ptr });
                    self.emit(SsaInst::SlotLoad { dst: l2, slot: ls, ty: SsaTy::I64 });
                    pair = Some((p2, l2));
                }
            } else {
                self.emit_cleanups_down_to(sc_depth)?;
            }
        }
        self.pop_scope();
        self.vars = saved_vars;
        self.var_tys = saved_var_tys;
        Ok(pair.unwrap_or_else(|| {
            let z0 = self.const_i64(0);
            let z1 = self.const_i64(0);
            (z0, z1)
        }))
    }

    pub(super) fn lower_fn_body(&mut self, blk: &Block) -> Result<Option<ValId>, String> {
        let last_provide_tail = blk.tail.is_none()
            && matches!(blk.stmts.last(), Some(Stmt::Provide { .. }));
        let n = if last_provide_tail {
            blk.stmts.len() - 1
        } else {
            blk.stmts.len()
        };
        for stmt in &blk.stmts[..n] {
            if self.is_terminated() {
                break;
            }
            self.lower_stmt(stmt)?;
        }
        if self.is_terminated() {
            return Ok(None);
        }
        if last_provide_tail {
            if let Some(Stmt::Provide { body, .. }) = blk.stmts.last() {
                return self.lower_fn_body(body);
            }
        }
        let has_cleanups = !self.scope_stack.is_empty()
            && self.scope_stack.iter().any(|sc| !sc.cleanups.is_empty());
        if let Some(tail) = &blk.tail {
            if let Some((sret_slot, sname_opt, is_slice, ename_opt, is_buf, arr_opt, sret_i128)) = self.sret_slot.clone() {
                let sret_ptr = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: sret_ptr, slot: sret_slot, ty: SsaTy::Ptr });
                if let Some(sname) = sname_opt {
                    if self.sret_is_c_layout && !struct_matches_c_layout(&self.checked.structs, &sname) {
                        let nwords = struct_word_count_checked(self.checked, &sname);
                        let tmp = self.new_val();
                        self.emit(SsaInst::Alloca { dst: tmp, bytes: (nwords.max(1) * 8) as u32 });
                        self.lower_struct_into(tail, &sname, tmp)?;
                        self.emit_pack_flint_struct_into_c(tmp, &sname, sret_ptr)?;
                    } else {
                        self.lower_struct_into(tail, &sname, sret_ptr)?;
                    }
                    if let ExprKind::Var(vn) = &tail.kind {
                        self.mark_moved(vn);
                    }
                    if !self.is_terminated() && has_cleanups {
                        self.emit_cleanups_down_to(0)?;
                    }
                    return Ok(None);
                }
                if is_slice {
                    let (p, l) = self.lower_slice_expr(tail)?;
                    let c0 = self.const_i64(0);
                    let c1 = self.const_i64(1);
                    self.emit(SsaInst::MemStoreU64 { ptr: sret_ptr, idx: c0, val: p });
                    self.emit(SsaInst::MemStoreU64 { ptr: sret_ptr, idx: c1, val: l });
                    if !self.is_terminated() && has_cleanups {
                        self.emit_cleanups_down_to(0)?;
                    }
                    return Ok(None);
                }
                if let Some(ename) = ename_opt {
                    self.lower_enum_into(tail, &ename, sret_ptr)?;
                    if let ExprKind::Var(vn) = &tail.kind {
                        self.mark_moved(vn);
                    }
                    if !self.is_terminated() && has_cleanups {
                        self.emit_cleanups_down_to(0)?;
                    }
                    return Ok(None);
                }
                if is_buf {
                    let ety = match &self.fn_ret_ty {
                        Ty::Buf(e) => (**e).clone(),
                        _ => Ty::U8,
                    };
                    let src_hdr = self.lower_buf_hdr_value(tail, &ety)?;
                    let sp = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: sp, slot: sret_slot, ty: SsaTy::Ptr });
                    self.emit_copy_words(sp, src_hdr, 3);
                    if let ExprKind::Var(vn) = &tail.kind {
                        self.mark_moved(vn);
                    }
                    if !self.is_terminated() && has_cleanups {
                        self.emit_cleanups_down_to(0)?;
                    }
                    return Ok(None);
                }
                if let Some((elem_ty, arr_len)) = arr_opt {
                    self.lower_array_into(tail, &elem_ty, arr_len, sret_ptr)?;
                    if !self.is_terminated() && has_cleanups {
                        self.emit_cleanups_down_to(0)?;
                    }
                    return Ok(None);
                }
                if let Some(is_signed) = sret_i128 {
                    let (lo, hi) = self.lower_i128_expr(tail, is_signed)?;
                    let sp = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: sp, slot: sret_slot, ty: SsaTy::Ptr });
                    let c0 = self.const_i64(0);
                    let c1 = self.const_i64(1);
                    self.emit(SsaInst::MemStoreU64 { ptr: sp, idx: c0, val: lo });
                    self.emit(SsaInst::MemStoreU64 { ptr: sp, idx: c1, val: hi });
                    if !self.is_terminated() && has_cleanups {
                        self.emit_cleanups_down_to(0)?;
                    }
                    return Ok(None);
                }
            }
            let ret_exp = ty_to_ssa_scalar(&self.fn_ret_ty);
            let mut val = self.lower_expr_typed(tail, Some(ret_exp))?;
            if let Some(rv) = val {
                if Self::is_sub64_int(&self.fn_ret_ty)
                    && (self.infer_expr_ty(tail) != self.fn_ret_ty || self.is_untyped_int_expr(tail))
                {
                    let rty = self.fn_ret_ty.clone();
                    val = Some(self.emit_int_norm(rv, &rty));
                }
            }
            if !self.is_terminated() && has_cleanups {
                if let Some(rv) = val {
                    if ret_exp != SsaTy::Void {
                        let tmp_slot = self.new_slot(ret_exp);
                        self.emit(SsaInst::SlotStore { slot: tmp_slot, val: rv });
                        self.emit_cleanups_down_to(0)?;
                        if !self.is_terminated() {
                            let reloaded = self.new_val();
                            self.emit(SsaInst::SlotLoad { dst: reloaded, slot: tmp_slot, ty: ret_exp });
                            val = Some(reloaded);
                        }
                    } else {
                        self.emit_cleanups_down_to(0)?;
                    }
                } else {
                    self.emit_cleanups_down_to(0)?;
                }
            }
            Ok(val)
        } else {
            if has_cleanups {
                self.emit_cleanups_down_to(0)?;
            }
            Ok(None)
        }
    }

    pub(super) fn lower_struct_into(&mut self, expr: &Expr, sname: &str, dst_ptr: ValId) -> Result<(), String> {
        let sinfo = self.checked.structs[sname].clone();
        match &expr.kind {
            ExprKind::StructLit { fields, .. } => {
                let dst_slot = self.new_slot(SsaTy::Ptr);
                self.emit(SsaInst::SlotStore { slot: dst_slot, val: dst_ptr });
                for (fi, (fname, fty, _)) in sinfo.fields.iter().enumerate() {
                    let word_off = struct_field_word_off_checked(self.checked, sname, fi) as u64;
                    let (_, fexpr) = fields.iter().find(|(n, _)| n == fname).unwrap();
                    if ty_is_linear_checked(self.checked, fty) {
                        if let ExprKind::Var(vn) = &fexpr.kind {
                            self.mark_moved(vn);
                        }
                    }
                    let dp = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: dp, slot: dst_slot, ty: SsaTy::Ptr });
                    self.store_expr_into_mem(fexpr, fty, dp, word_off)?;
                }
                Ok(())
            }
            ExprKind::Var(vname) => match self.vars.get(vname).cloned() {
                Some(VarLoc::StructPtr(_, src_slot)) => {
                    let src_ptr = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: src_ptr, slot: src_slot, ty: SsaTy::Ptr });
                    let nwords = struct_word_count_checked(self.checked, sname);
                    self.emit_copy_words(dst_ptr, src_ptr, nwords);
                    // The copy is the owner now: a field, an element, a variable or a result.
                    self.mark_moved(vname);
                    Ok(())
                }
                _ => Err(format!("`{vname}` is not a struct")),
            },
            ExprKind::Deref(inner) => {
                let bp = self.lower_expr_scalar(inner)?.ok_or("box deref struct void")?;
                let nwords = struct_word_count_checked(self.checked, sname);
                self.emit_copy_words(dst_ptr, bp, nwords);
                Ok(())
            }
            ExprKind::Try(inner) => {
                self.lower_try_into_mem(inner, dst_ptr, &Ty::Struct(sname.to_string()))
            }
            ExprKind::Call { callee, args, .. } => {
                // Indirect call through typed C function pointer returning a struct
                if let Some(Ty::FnPtr(Some((param_tys, ret_ty)))) = self.var_tys.get(callee).cloned() {
                    match self.vars.get(callee).cloned() {
                        Some(VarLoc::Scalar(slot, sty)) => {
                            let fp = self.new_val();
                            self.emit(SsaInst::SlotLoad { dst: fp, slot, ty: sty });
                            self.lower_c_abi_call(
                                CCallTarget::Indirect(fp),
                                &param_tys,
                                &ret_ty,
                                args,
                                Some(dst_ptr),
                            )?;
                            return Ok(());
                        }
                        Some(VarLoc::InoutScalar(ptr_slot, sty)) => {
                            let fp = self.emit_load_inout_scalar(ptr_slot, sty);
                            self.lower_c_abi_call(
                                CCallTarget::Indirect(fp),
                                &param_tys,
                                &ret_ty,
                                args,
                                Some(dst_ptr),
                            )?;
                            return Ok(());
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
                        self.lower_c_abi_call(
                            CCallTarget::Direct(resolved),
                            &param_tys,
                            &ret_ty,
                            args,
                            Some(dst_ptr),
                        )?;
                        return Ok(());
                    }
                }
                let mut flat = vec![dst_ptr];
                let writebacks = self.flatten_call_args_for_callee(&resolved, None, args, &mut flat)?;
                self.emit_user_call(None, resolved, flat, SsaTy::Void);
                self.emit_inout_writebacks(writebacks)?;
                Ok(())
            }
            ExprKind::MethodCall { receiver, method, .. }
                if matches!(method.as_str(), "get" | "as_ref" | "unbox")
                    && matches!(self.infer_expr_ty(receiver), Ty::Box(_)) =>
            {
                let dst_slot = self.new_slot(SsaTy::Ptr);
                self.emit(SsaInst::SlotStore { slot: dst_slot, val: dst_ptr });
                let bp = self.lower_expr_scalar(receiver)?.ok_or("box struct recv void")?;
                let bp_slot = self.new_slot(SsaTy::I64);
                self.emit(SsaInst::SlotStore { slot: bp_slot, val: bp });
                let dp = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: dp, slot: dst_slot, ty: SsaTy::Ptr });
                let nwords = struct_word_count_checked(self.checked, sname);
                self.emit_copy_words(dp, bp, nwords);
                if method == "unbox" {
                    let bp2 = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: bp2, slot: bp_slot, ty: SsaTy::I64 });
                    self.emit(SsaInst::Free { ptr: bp2 });
                }
                Ok(())
            }
            ExprKind::MethodCall { receiver, method, args, .. }
                if self.resolve_method_callee(receiver, method).is_some() =>
            {
                let mangled = self.resolve_method_callee(receiver, method).unwrap();
                if let Some(sig) = self.checked.fns.get(&mangled) {
                    if sig.params.first().is_some_and(|(m, _, _)| *m == ParamMode::Move) {
                        if let ExprKind::Var(vn) = &receiver.kind {
                            self.mark_moved(vn);
                        }
                    }
                }
                let mut flat = vec![dst_ptr];
                let writebacks = self.flatten_call_args_for_callee(&mangled, Some(receiver), args, &mut flat)?;
                self.emit_user_call(None, mangled, flat, SsaTy::Void);
                self.emit_inout_writebacks(writebacks)?;
                Ok(())
            }
            ExprKind::If { cond, then_blk, else_blk } => {
                let dst_slot = self.new_slot(SsaTy::Ptr);
                self.emit(SsaInst::SlotStore { slot: dst_slot, val: dst_ptr });
                let c = self.lower_expr_scalar(cond)?.ok_or("if struct cond void")?;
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
                let dp1 = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: dp1, slot: dst_slot, ty: SsaTy::Ptr });
                self.lower_block_struct_into(then_blk, sname, dp1)?;
                if !self.is_terminated() {
                    self.terminate(Terminator::Jump { target: join_bb, args: Vec::new() });
                }
                let then_moved = self.moved_vars.clone();
                self.moved_vars = saved_moved;
                self.cur_bb = else_bb;
                if let Some(eb) = else_blk {
                    let dp2 = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: dp2, slot: dst_slot, ty: SsaTy::Ptr });
                    self.lower_block_struct_into(eb, sname, dp2)?;
                }
                if !self.is_terminated() {
                    self.terminate(Terminator::Jump { target: join_bb, args: Vec::new() });
                }
                self.moved_vars.extend(then_moved);
                self.cur_bb = join_bb;
                Ok(())
            }
            ExprKind::Match { scrutinee, arms } => {
                let _ = self.lower_match_generic(
                    scrutinee,
                    arms,
                    MatchTarget::Struct(sname.to_string(), dst_ptr),
                )?;
                Ok(())
            }
            ExprKind::Block(blk) => self.lower_block_struct_into(blk, sname, dst_ptr),
            ExprKind::Index { base, index } => {
                let (src_ptr, _) = self.lower_index_elem_ptr(base, index)?;
                let nwords = struct_word_count_checked(self.checked, sname);
                self.emit_copy_words(dst_ptr, src_ptr, nwords);
                Ok(())
            }
            ExprKind::MethodCall { receiver, method, .. } if method == "pop" => {
                let dst_slot = self.new_slot(SsaTy::Ptr);
                self.emit(SsaInst::SlotStore { slot: dst_slot, val: dst_ptr });
                let (base_ptr, base_word, elem_ty) = self.lower_buf_loc(receiver)?;
                let esz = self.buf_elem_bytes(&elem_ty);
                let hdr = self.lower_buf_hdr_ptr(base_ptr, base_word);
                let src_ptr = self.lower_buf_pop_agg(hdr, esz)?;
                let dp = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: dp, slot: dst_slot, ty: SsaTy::Ptr });
                let nwords = struct_word_count_checked(self.checked, sname);
                self.emit_copy_words(dp, src_ptr, nwords);
                Ok(())
            }
            ExprKind::Field { base, field } => {
                let dst_slot = self.new_slot(SsaTy::Ptr);
                self.emit(SsaInst::SlotStore { slot: dst_slot, val: dst_ptr });
                let Ty::Struct(outer_name) = self.infer_expr_ty(base) else {
                    return Err("nested struct field base is not a struct".to_string());
                };
                let sinfo = self
                    .checked
                    .structs
                    .get(&outer_name)
                    .ok_or_else(|| format!("unknown struct `{outer_name}`"))?
                    .clone();
                let (fi, _) = sinfo
                    .fields
                    .iter()
                    .enumerate()
                    .find(|(_, (n, _, _))| n == field)
                    .ok_or_else(|| format!("unknown field `{outer_name}.{field}`"))?;
                let word_off = struct_field_word_off_checked(self.checked, &outer_name, fi) as u64;
                let outer_ptr = self.lower_struct_base_ptr(base, &outer_name)?;
                let dp = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: dp, slot: dst_slot, ty: SsaTy::Ptr });
                let nwords = struct_word_count_checked(self.checked, sname);
                let src_ptr = self.lower_buf_hdr_ptr(outer_ptr, word_off);
                self.emit_copy_words(dp, src_ptr, nwords);
                Ok(())
            }
            _ => Err(format!("unsupported struct expr `{:?}`", expr.kind)),
        }
    }

    /// An aggregate value is built directly in its target. This is wrong if the expression reads the
    /// target (`x = f(x)`, `p = P { a: p.b, b: p.a }`), because it can read a word after the new value
    /// is there. Gives the type of the target if that can occur.
    fn assign_reads_target(&self, target: &LValue, value: &Expr) -> Option<Ty> {
        let var = |n: &str, span| Expr { kind: ExprKind::Var(n.to_string()), span };
        let fld = |b: &str, f: &str, span| Expr {
            kind: ExprKind::Field { base: Box::new(var(b, span)), field: f.to_string() },
            span,
        };
        let at = |b: Expr, i: &Expr| Expr {
            kind: ExprKind::Index { base: Box::new(b), index: Box::new(i.clone()) },
            span: i.span,
        };
        let sp = value.span;
        let place = match target {
            LValue::Var(n, _) => var(n, sp),
            LValue::Field { base, field, .. } => fld(base, field, sp),
            LValue::Index { base, index, .. } => at(var(base, sp), index),
            LValue::FieldIndex { base, field, index, .. } => at(fld(base, field, sp), index),
            LValue::Place(e, _) => (**e).clone(),
        };
        let ty = self.infer_expr_ty(&place);
        if !matches!(ty, Ty::Struct(_) | Ty::Enum(_) | Ty::Array(_, _)) {
            return None;
        }
        // A copy from one place to another: the two places are the same or do not overlap.
        if is_plain_place(value) {
            return None;
        }
        let mut reads = BTreeSet::new();
        collect_free_vars_expr(value, &BTreeSet::new(), &mut reads);
        let root = place_root(&place);
        let overlap = root.is_none_or(|r| reads.contains(r))
            || reads.iter().any(|n| {
                self.var_tys.get(n).is_some_and(|t| self.ty_has_view(t, &mut BTreeSet::new()))
            });
        overlap.then_some(ty)
    }

    /// Can a value of this type point at the memory of a struct, an enum or an array that has a
    /// different owner?
    fn ty_has_view(&self, ty: &Ty, seen: &mut BTreeSet<String>) -> bool {
        match ty {
            Ty::Slice(e) => !matches!(**e, Ty::U8),
            Ty::Array(e, _) | Ty::Buf(e) | Ty::Box(e) => self.ty_has_view(e, seen),
            Ty::Struct(n) => {
                seen.insert(n.clone())
                    && self
                        .checked
                        .structs
                        .get(n)
                        .is_some_and(|s| s.fields.iter().any(|(_, t, _)| self.ty_has_view(t, seen)))
            }
            Ty::Enum(n) => {
                seen.insert(n.clone())
                    && self.checked.enums.get(n).is_some_and(|e| {
                        e.variants.iter().any(|(_, ps, _)| ps.iter().any(|t| self.ty_has_view(t, seen)))
                    })
            }
            _ => false,
        }
    }

    /// `target = value` as `let tmp = value` and then `target = tmp`.
    fn lower_assign_through_temp(
        &mut self,
        target: &LValue,
        value: &Expr,
        ty: &Ty,
        span: flint_core::Span,
    ) -> Result<(), String> {
        let nwords = field_ty_word_count_checked(self.checked, ty).max(1);
        let tmp = self.new_val();
        self.emit(SsaInst::Alloca { dst: tmp, bytes: (nwords * 8).max(16) as u32 });
        let slot = self.new_slot(SsaTy::Ptr);
        self.emit(SsaInst::SlotStore { slot, val: tmp });
        self.store_expr_into_mem(value, ty, tmp, 0)?;
        if self.is_terminated() {
            return Ok(());
        }
        let loc = match ty {
            Ty::Struct(n) => VarLoc::StructPtr(n.clone(), slot),
            Ty::Enum(n) => VarLoc::EnumPtr(n.clone(), slot),
            Ty::Array(e, _) => VarLoc::ArrayPtr(slot, (**e).clone()),
            _ => return Err(format!("no temporary for a value of type `{ty}`")),
        };
        // A space cannot occur in a source name.
        let name = "assign tmp".to_string();
        self.vars.insert(name.clone(), loc);
        self.var_tys.insert(name.clone(), ty.clone());
        let value = Expr { kind: ExprKind::Var(name.clone()), span: value.span };
        let res = self.lower_stmt(&Stmt::Assign { target: target.clone(), value, span });
        self.vars.remove(&name);
        self.var_tys.remove(&name);
        res
    }

    pub(super) fn array_sret_bytes(&self, elem_ty: &Ty, len: usize) -> u32 {
        let words = array_word_count_checked(self.checked, elem_ty, len);
        ((words * 8).max(16)) as u32
    }

    pub(super) fn array_sret_words(&self, elem_ty: &Ty, len: usize) -> usize {
        array_word_count_checked(self.checked, elem_ty, len)
    }

    pub(super) fn lower_array_into(
        &mut self,
        expr: &Expr,
        elem_ty: &Ty,
        len: usize,
        dst_ptr: ValId,
    ) -> Result<(), String> {
        let nwords = self.array_sret_words(elem_ty, len);
        match &expr.kind {
            ExprKind::ArrayLit(elems) => {
                if elems.len() >= 4 {
                    if let Some(ro_p) = self.try_lower_const_array_ptr(expr, elem_ty, len) {
                        self.emit_copy_words(dst_ptr, ro_p, nwords);
                        return Ok(());
                    }
                }
                let dst_slot = self.new_slot(SsaTy::Ptr);
                self.emit(SsaInst::SlotStore { slot: dst_slot, val: dst_ptr });
                for (k, el) in elems.iter().enumerate() {
                    if elem_ty.is_int128() {
                        let (lo, hi) = self.lower_i128_expr(el, matches!(elem_ty, Ty::I128))?;
                        let dp = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: dp, slot: dst_slot, ty: SsaTy::Ptr });
                        let idx0 = self.const_i64((k * 2) as u64);
                        let idx1 = self.const_i64((k * 2 + 1) as u64);
                        self.emit(SsaInst::MemStoreU64 { ptr: dp, idx: idx0, val: lo });
                        self.emit(SsaInst::MemStoreU64 { ptr: dp, idx: idx1, val: hi });
                    } else if let Ty::Struct(sn) = elem_ty {
                        let dp = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: dp, slot: dst_slot, ty: SsaTy::Ptr });
                        let ki = self.const_i64(k as u64);
                        let ep = self.emit_elem_ptr(dp, ki, elem_ty);
                        self.lower_struct_into(el, sn, ep)?;
                    } else if let Ty::Enum(en) = elem_ty {
                        let dp = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: dp, slot: dst_slot, ty: SsaTy::Ptr });
                        let ki = self.const_i64(k as u64);
                        let ep = self.emit_elem_ptr(dp, ki, elem_ty);
                        self.lower_enum_into(el, en, ep)?;
                    } else if let Ty::Array(inner, ilen) = elem_ty {
                        let dp = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: dp, slot: dst_slot, ty: SsaTy::Ptr });
                        let ki = self.const_i64(k as u64);
                        let ep = self.emit_elem_ptr(dp, ki, elem_ty);
                        self.lower_array_into(el, inner, *ilen, ep)?;
                    } else {
                        let exp_ssa = ty_to_ssa_scalar(elem_ty);
                        let v = self
                            .lower_expr_typed(el, Some(exp_ssa))?
                            .ok_or("array literal element void")?;
                        let dp = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: dp, slot: dst_slot, ty: SsaTy::Ptr });
                        let idx = self.const_i64(k as u64);
                        self.emit_typed_store(elem_ty, dp, idx, v);
                    }
                }
                Ok(())
            }
            ExprKind::ArrayRepeat { val, len: rlen } => {
                if self.is_const_zero_expr(val, elem_ty) {
                    let z = self.const_i64(0);
                    for wi in 0..nwords {
                        let idx = self.const_i64(wi as u64);
                        self.emit(SsaInst::MemStoreU64 { ptr: dst_ptr, idx, val: z });
                    }
                    return Ok(());
                }
                let dst_slot = self.new_slot(SsaTy::Ptr);
                self.emit(SsaInst::SlotStore { slot: dst_slot, val: dst_ptr });
                if elem_ty.is_int128() {
                    let (lo, hi) = self.lower_i128_expr(val, matches!(elem_ty, Ty::I128))?;
                    let dp = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: dp, slot: dst_slot, ty: SsaTy::Ptr });
                    for k in 0..(*rlen) {
                        let idx0 = self.const_i64((k * 2) as u64);
                        let idx1 = self.const_i64((k * 2 + 1) as u64);
                        self.emit(SsaInst::MemStoreU64 { ptr: dp, idx: idx0, val: lo });
                        self.emit(SsaInst::MemStoreU64 { ptr: dp, idx: idx1, val: hi });
                    }
                } else {
                    let exp_ssa = ty_to_ssa_scalar(elem_ty);
                    let v = self
                        .lower_expr_typed(val, Some(exp_ssa))?
                        .ok_or("array repeat val void")?;
                    let dp = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: dp, slot: dst_slot, ty: SsaTy::Ptr });
                    for k in 0..(*rlen) {
                        let idx = self.const_i64(k as u64);
                        self.emit_typed_store(elem_ty, dp, idx, v);
                    }
                }
                Ok(())
            }
            ExprKind::Var(vname) => match self.vars.get(vname).cloned() {
                Some(VarLoc::ArrayPtr(src_slot, _)) => {
                    let src_ptr = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: src_ptr, slot: src_slot, ty: SsaTy::Ptr });
                    self.emit_copy_words(dst_ptr, src_ptr, nwords);
                    Ok(())
                }
                None => {
                    if let Some((_, cexpr)) = self.checked.consts.get(vname).cloned() {
                        if let Some(ro_p) = self.try_lower_const_array_ptr(&cexpr, elem_ty, len) {
                            self.emit_copy_words(dst_ptr, ro_p, nwords);
                            return Ok(());
                        }
                        return self.lower_array_into(&cexpr, elem_ty, len, dst_ptr);
                    }
                    Err(format!("`{vname}` is not a fixed-size array"))
                }
                _ => Err(format!("`{vname}` is not a fixed-size array")),
            },
            ExprKind::Field { .. } => {
                let dst_slot = self.new_slot(SsaTy::Ptr);
                self.emit(SsaInst::SlotStore { slot: dst_slot, val: dst_ptr });
                if let Some((sptr, word_off, _, _)) = self.lower_array_field_loc(expr) {
                    let src_ptr = self.lower_buf_hdr_ptr(sptr, word_off);
                    let dp = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: dp, slot: dst_slot, ty: SsaTy::Ptr });
                    self.emit_copy_words(dp, src_ptr, nwords);
                    Ok(())
                } else {
                    Err("field expression is not a fixed-size array".to_string())
                }
            }
            ExprKind::Index { base, index } => {
                let dst_slot = self.new_slot(SsaTy::Ptr);
                self.emit(SsaInst::SlotStore { slot: dst_slot, val: dst_ptr });
                let (src_ptr, _) = self.lower_index_elem_ptr(base, index)?;
                let dp = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: dp, slot: dst_slot, ty: SsaTy::Ptr });
                self.emit_copy_words(dp, src_ptr, nwords);
                Ok(())
            }
            ExprKind::Call { callee, args, .. } => {
                let resolved = self.resolve_path_callee(callee);
                let mut flat = vec![dst_ptr];
                let writebacks = self.flatten_call_args_for_callee(&resolved, None, args, &mut flat)?;
                self.emit_user_call(None, resolved, flat, SsaTy::Void);
                self.emit_inout_writebacks(writebacks)?;
                Ok(())
            }
            ExprKind::MethodCall { receiver, method, args, .. } => {
                let mangled = self
                    .resolve_method_callee(receiver, method)
                    .ok_or_else(|| format!("unknown method `{method}` returning array"))?;
                let mut flat = vec![dst_ptr];
                let writebacks = self.flatten_call_args_for_callee(&mangled, Some(receiver), args, &mut flat)?;
                self.emit_user_call(None, mangled, flat, SsaTy::Void);
                self.emit_inout_writebacks(writebacks)?;
                Ok(())
            }
            ExprKind::Block(blk) => {
                let dst_slot = self.new_slot(SsaTy::Ptr);
                self.emit(SsaInst::SlotStore { slot: dst_slot, val: dst_ptr });
                let sc_depth = self.push_scope();
                for s in &blk.stmts {
                    if self.is_terminated() {
                        break;
                    }
                    self.lower_stmt(s)?;
                }
                if !self.is_terminated() {
                    if let Some(t) = &blk.tail {
                        let dp = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: dp, slot: dst_slot, ty: SsaTy::Ptr });
                        self.lower_array_into(t, elem_ty, len, dp)?;
                    }
                }
                if !self.is_terminated() {
                    self.emit_cleanups_down_to(sc_depth)?;
                }
                self.pop_scope();
                Ok(())
            }
            ExprKind::If { cond, then_blk, else_blk } => {
                let dst_slot = self.new_slot(SsaTy::Ptr);
                self.emit(SsaInst::SlotStore { slot: dst_slot, val: dst_ptr });
                let c = self.lower_expr_scalar(cond)?.ok_or("if array cond void")?;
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
                self.cur_bb = then_bb;
                let dp_t = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: dp_t, slot: dst_slot, ty: SsaTy::Ptr });
                self.lower_array_into(
                    &Expr { kind: ExprKind::Block(then_blk.clone()), span: expr.span },
                    elem_ty,
                    len,
                    dp_t,
                )?;
                if !self.is_terminated() {
                    self.terminate(Terminator::Jump { target: join_bb, args: Vec::new() });
                }
                self.cur_bb = else_bb;
                if let Some(eb) = else_blk {
                    let dp_e = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: dp_e, slot: dst_slot, ty: SsaTy::Ptr });
                    self.lower_array_into(
                        &Expr { kind: ExprKind::Block(eb.clone()), span: expr.span },
                        elem_ty,
                        len,
                        dp_e,
                    )?;
                }
                if !self.is_terminated() {
                    self.terminate(Terminator::Jump { target: join_bb, args: Vec::new() });
                }
                self.cur_bb = join_bb;
                Ok(())
            }
            _ => Err(format!("unsupported array expr `{:?}`", expr.kind)),
        }
    }

    pub(super) fn lower_slice_expr(&mut self, expr: &Expr) -> Result<(ValId, ValId), String> {
        match &expr.kind {
            ExprKind::Str(s) => Ok(self.intern_str(s)),
            ExprKind::Embed { path, data, .. } => {
                let bytes = match data {
                    Some(b) => b.clone(),
                    None => std::fs::read(path)
                        .map_err(|e| format!("cannot read embedded asset `{path}`: {e}"))?,
                };
                Ok(self.intern_bytes(&bytes))
            }
            ExprKind::Var(v) => match self.vars.get(v).cloned() {
                Some(VarLoc::Slice(ps, ls, _)) => {
                    let p = self.new_val();
                    let l = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: p, slot: ps, ty: SsaTy::Ptr });
                    self.emit(SsaInst::SlotLoad { dst: l, slot: ls, ty: SsaTy::I64 });
                    Ok((p, l))
                }
                Some(VarLoc::InoutSlice(cell_slot, _)) => {
                    let cell = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: cell, slot: cell_slot, ty: SsaTy::Ptr });
                    let c0 = self.const_i64(0);
                    let c1 = self.const_i64(1);
                    let p = self.new_val();
                    let l = self.new_val();
                    self.emit(SsaInst::MemLoadU64 { dst: p, ptr: cell, idx: c0 });
                    self.emit(SsaInst::MemLoadU64 { dst: l, ptr: cell, idx: c1 });
                    Ok((p, l))
                }
                Some(VarLoc::Buf(hdr_slot, _)) => {
                    let hdr = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: hdr, slot: hdr_slot, ty: SsaTy::I64 });
                    let c0 = self.const_i64(0);
                    let c1 = self.const_i64(1);
                    let p = self.new_val();
                    let l = self.new_val();
                    self.emit(SsaInst::MemLoadU64 { dst: p, ptr: hdr, idx: c0 });
                    self.emit(SsaInst::MemLoadU64 { dst: l, ptr: hdr, idx: c1 });
                    Ok((p, l))
                }
                Some(VarLoc::ArrayPtr(ps, _)) => {
                    let p = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: p, slot: ps, ty: SsaTy::Ptr });
                    let arr_len = match self.var_tys.get(v) {
                        Some(Ty::Array(_, n)) => *n as u64,
                        _ => return Err(format!("array `{v}` missing length metadata")),
                    };
                    let l = self.const_i64(arr_len);
                    Ok((p, l))
                }
                None => {
                    if let Some((cty, cexpr)) = self.checked.consts.get(v).cloned() {
                        if let Ty::Array(elem_ty, arr_len) = cty {
                            if let Some(ro_p) =
                                self.try_lower_const_array_ptr(&cexpr, &elem_ty, arr_len)
                            {
                                let l = self.const_i64(arr_len as u64);
                                return Ok((ro_p, l));
                            }
                            let bytes = self.array_sret_bytes(&elem_ty, arr_len);
                            let tmp = self.new_val();
                            self.emit(SsaInst::Alloca { dst: tmp, bytes });
                            let tmp_slot = self.new_slot(SsaTy::Ptr);
                            self.emit(SsaInst::SlotStore { slot: tmp_slot, val: tmp });
                            self.lower_array_into(&cexpr, &elem_ty, arr_len, tmp)?;
                            let p = self.new_val();
                            self.emit(SsaInst::SlotLoad { dst: p, slot: tmp_slot, ty: SsaTy::Ptr });
                            let l = self.const_i64(arr_len as u64);
                            return Ok((p, l));
                        }
                        return self.lower_slice_expr(&cexpr);
                    }
                    Err(format!("`{v}` is not a slice"))
                }
                _ => Err(format!("`{v}` is not a slice")),
            },
            ExprKind::If { cond, then_blk, else_blk } => {
                let c = self.lower_expr_scalar(cond)?.ok_or("if slice cond void")?;
                let ps = self.new_slot(SsaTy::Ptr);
                let ls = self.new_slot(SsaTy::I64);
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
                let (tp, tl) = self.lower_block_slice(then_blk)?;
                if !self.is_terminated() {
                    self.emit(SsaInst::SlotStore { slot: ps, val: tp });
                    self.emit(SsaInst::SlotStore { slot: ls, val: tl });
                    self.terminate(Terminator::Jump { target: join_bb, args: Vec::new() });
                }
                let then_moved = self.moved_vars.clone();
                self.moved_vars = saved_moved;
                self.cur_bb = else_bb;
                if let Some(eb) = else_blk {
                    let (ep, el) = self.lower_block_slice(eb)?;
                    if !self.is_terminated() {
                        self.emit(SsaInst::SlotStore { slot: ps, val: ep });
                        self.emit(SsaInst::SlotStore { slot: ls, val: el });
                        self.terminate(Terminator::Jump { target: join_bb, args: Vec::new() });
                    }
                } else {
                    self.terminate(Terminator::Jump { target: join_bb, args: Vec::new() });
                }
                self.moved_vars.extend(then_moved);
                self.cur_bb = join_bb;
                let p = self.new_val();
                let l = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: p, slot: ps, ty: SsaTy::Ptr });
                self.emit(SsaInst::SlotLoad { dst: l, slot: ls, ty: SsaTy::I64 });
                Ok((p, l))
            }
            ExprKind::Block(blk) => self.lower_block_slice(blk),
            ExprKind::Field { .. } => {
                if let Some((sptr, word_off, _)) = self.lower_slice_field_loc(expr) {
                    let w0 = self.const_i64(word_off);
                    let w1 = self.const_i64(word_off + 1);
                    let p = self.new_val();
                    let l = self.new_val();
                    self.emit(SsaInst::MemLoadU64 { dst: p, ptr: sptr, idx: w0 });
                    self.emit(SsaInst::MemLoadU64 { dst: l, ptr: sptr, idx: w1 });
                    Ok((p, l))
                } else if let Some((sptr, word_off, _, arr_len)) = self.lower_array_field_loc(expr) {
                    let p = self.lower_buf_hdr_ptr(sptr, word_off);
                    let l = self.const_i64(arr_len as u64);
                    Ok((p, l))
                } else {
                    Err("field expression is not a slice".to_string())
                }
            }
            ExprKind::ArrayLit(_) | ExprKind::ArrayRepeat { .. } => {
                let Ty::Array(elem_ty, arr_len) = self.infer_expr_ty(expr) else {
                    return Err("array literal is not a slice".to_string());
                };
                if let Some(ro_p) = self.try_lower_const_array_ptr(expr, &elem_ty, arr_len) {
                    let l = self.const_i64(arr_len as u64);
                    return Ok((ro_p, l));
                }
                let bytes = self.array_sret_bytes(&elem_ty, arr_len);
                let tmp = self.new_val();
                self.emit(SsaInst::Alloca { dst: tmp, bytes });
                let tmp_slot = self.new_slot(SsaTy::Ptr);
                self.emit(SsaInst::SlotStore { slot: tmp_slot, val: tmp });
                self.lower_array_into(expr, &elem_ty, arr_len, tmp)?;
                let p = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: p, slot: tmp_slot, ty: SsaTy::Ptr });
                let l = self.const_i64(arr_len as u64);
                Ok((p, l))
            }
            ExprKind::Index { base, index } => {
                let (ep, _) = self.lower_index_elem_ptr(base, index)?;
                let c0 = self.const_i64(0);
                let c1 = self.const_i64(1);
                let p = self.new_val();
                let l = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: p, ptr: ep, idx: c0 });
                self.emit(SsaInst::MemLoadU64 { dst: l, ptr: ep, idx: c1 });
                Ok((p, l))
            }
            ExprKind::Deref(inner) => {
                let bp = self.lower_expr_scalar(inner)?.ok_or("box deref slice void")?;
                let c0 = self.const_i64(0);
                let c1 = self.const_i64(1);
                let p = self.new_val();
                let l = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: p, ptr: bp, idx: c0 });
                self.emit(SsaInst::MemLoadU64 { dst: l, ptr: bp, idx: c1 });
                Ok((p, l))
            }
            ExprKind::MethodCall { receiver, method, args, .. }
                if matches!(method.as_str(), "as_slice" | "slice")
                    && self.resolve_method_callee(receiver, method).is_none() =>
            {
                let (base_ptr, base_word, elem_ty) = self.lower_buf_loc(receiver)?;
                let w0 = self.const_i64(base_word);
                let w1 = self.const_i64(base_word + 1);
                let data_p = self.new_val();
                let len_v = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: data_p, ptr: base_ptr, idx: w0 });
                self.emit(SsaInst::MemLoadU64 { dst: len_v, ptr: base_ptr, idx: w1 });
                if method == "as_slice" {
                    return Ok((data_p, len_v));
                }
                // `b.slice(lo, hi)` — safe clamping against `len_v`
                let lo_v = self.lower_expr_scalar(&args[0].expr)?.ok_or("slice lo void")?;
                let hi_v = self.lower_expr_scalar(&args[1].expr)?.ok_or("slice hi void")?;
                let lo_slot = self.new_slot(SsaTy::I64);
                let hi_slot = self.new_slot(SsaTy::I64);
                self.emit(SsaInst::SlotStore { slot: lo_slot, val: lo_v });
                self.emit(SsaInst::SlotStore { slot: hi_slot, val: hi_v });
                // Clamp hi to len_v
                let cmp_hi = self.new_val();
                self.emit(SsaInst::BinOp { dst: cmp_hi, op: SsaBinOp::Gt, lhs: hi_v, rhs: len_v });
                let clamp_hi_bb = self.new_block(false);
                let after_hi_bb = self.new_block(false);
                self.terminate(Terminator::Branch {
                    cond: cmp_hi,
                    then_bb: clamp_hi_bb,
                    then_args: Vec::new(),
                    else_bb: after_hi_bb,
                    else_args: Vec::new(),
                });
                self.cur_bb = clamp_hi_bb;
                self.emit(SsaInst::SlotStore { slot: hi_slot, val: len_v });
                self.terminate(Terminator::Jump { target: after_hi_bb, args: Vec::new() });
                self.cur_bb = after_hi_bb;

                // If lo > hi, set lo = hi (empty slice, 0 len)
                let lo2 = self.new_val();
                let hi2 = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: lo2, slot: lo_slot, ty: SsaTy::I64 });
                self.emit(SsaInst::SlotLoad { dst: hi2, slot: hi_slot, ty: SsaTy::I64 });
                let cmp_lo = self.new_val();
                self.emit(SsaInst::BinOp { dst: cmp_lo, op: SsaBinOp::Gt, lhs: lo2, rhs: hi2 });
                let clamp_lo_bb = self.new_block(false);
                let after_lo_bb = self.new_block(false);
                self.terminate(Terminator::Branch {
                    cond: cmp_lo,
                    then_bb: clamp_lo_bb,
                    then_args: Vec::new(),
                    else_bb: after_lo_bb,
                    else_args: Vec::new(),
                });
                self.cur_bb = clamp_lo_bb;
                self.emit(SsaInst::SlotStore { slot: lo_slot, val: hi2 });
                self.terminate(Terminator::Jump { target: after_lo_bb, args: Vec::new() });
                self.cur_bb = after_lo_bb;

                let lo_f = self.new_val();
                let hi_f = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: lo_f, slot: lo_slot, ty: SsaTy::I64 });
                self.emit(SsaInst::SlotLoad { dst: hi_f, slot: hi_slot, ty: SsaTy::I64 });
                let esz = self.buf_elem_bytes(&elem_ty);
                let byte_off = if esz == 1 {
                    lo_f
                } else {
                    let cs = self.const_i64(esz);
                    let bo = self.new_val();
                    self.emit(SsaInst::BinOp { dst: bo, op: SsaBinOp::Mul, lhs: lo_f, rhs: cs });
                    bo
                };
                let ptr_f = self.new_val();
                let len_f = self.new_val();
                self.emit(SsaInst::BinOp { dst: ptr_f, op: SsaBinOp::Add, lhs: data_p, rhs: byte_off });
                self.emit(SsaInst::BinOp { dst: len_f, op: SsaBinOp::Sub, lhs: hi_f, rhs: lo_f });
                Ok((ptr_f, len_f))
            }
            ExprKind::MethodCall { receiver, method, .. } if method == "as_bytes" => {
                self.lower_slice_expr(receiver)
            }
            ExprKind::SliceRange { base, lo, hi } => {
                let elem_ty = self.infer_slice_elem_ty(base);
                let esz = self.buf_elem_bytes(&elem_ty);
                let (base_p, _) = self.lower_slice_expr(base)?;
                let lo_v = self.lower_expr_scalar(lo)?.ok_or("slice range lo void")?;
                let hi_v = self.lower_expr_scalar(hi)?.ok_or("slice range hi void")?;
                // The type checker proves `hi <= len`. `lo <= hi` is checked here: without it,
                // `hi - lo` wraps to a huge length.
                if !matches!(lo.kind, ExprKind::Int(0)) {
                    let ordered = self.new_val();
                    self.emit(SsaInst::BinOp { dst: ordered, op: SsaBinOp::Le, lhs: lo_v, rhs: hi_v });
                    self.emit_req_check(ordered);
                }
                let byte_off = if esz == 1 {
                    lo_v
                } else {
                    let cs = self.const_i64(esz);
                    let bo = self.new_val();
                    self.emit(SsaInst::BinOp { dst: bo, op: SsaBinOp::Mul, lhs: lo_v, rhs: cs });
                    bo
                };
                let new_p = self.new_val();
                let new_l = self.new_val();
                self.emit(SsaInst::BinOp { dst: new_p, op: SsaBinOp::Add, lhs: base_p, rhs: byte_off });
                self.emit(SsaInst::BinOp { dst: new_l, op: SsaBinOp::Sub, lhs: hi_v, rhs: lo_v });
                Ok((new_p, new_l))
            }
            ExprKind::MethodCall { receiver, method, args, .. }
                if matches!(&receiver.kind, ExprKind::Var(n) if n == "Fs") && method == "mmap" =>
            {
                let path_ptr = if let ExprKind::Var(v) = &args[0].expr.kind {
                    match self.vars.get(v).cloned() {
                        Some(VarLoc::Slice(ps, _, _)) => {
                            let p = self.new_val();
                            self.emit(SsaInst::SlotLoad { dst: p, slot: ps, ty: self.slots[ps.0 as usize] });
                            p
                        }
                        Some(VarLoc::InoutSlice(cell_slot, _)) => {
                            let cell = self.new_val();
                            self.emit(SsaInst::SlotLoad { dst: cell, slot: cell_slot, ty: SsaTy::Ptr });
                            let c0 = self.const_i64(0);
                            let p = self.new_val();
                            self.emit(SsaInst::MemLoadU64 { dst: p, ptr: cell, idx: c0 });
                            p
                        }
                        _ => self.lower_expr_scalar(&args[0].expr)?.ok_or("mmap path void")?,
                    }
                } else {
                    self.lower_expr_scalar(&args[0].expr)?.ok_or("mmap path void")?
                };
                let pair = self.new_val();
                self.emit(SsaInst::Alloca { dst: pair, bytes: 16 });
                self.emit(SsaInst::MmapFile { out_pair_ptr: pair, path_ptr });
                let c0 = self.const_i64(0);
                let c1 = self.const_i64(1);
                let p = self.new_val();
                let l = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: p, ptr: pair, idx: c0 });
                self.emit(SsaInst::MemLoadU64 { dst: l, ptr: pair, idx: c1 });
                Ok((p, l))
            }
            ExprKind::MethodCall { receiver, method, .. }
                if matches!(&receiver.kind, ExprKind::Var(n) if n == "Args") && method == "file_path" =>
            {
                let p = self.new_val();
                self.emit(SsaInst::ArgvPath { dst: p });
                let l = self.const_i64(0);
                Ok((p, l))
            }
            ExprKind::Call { callee, args, .. } if callee == "__slice_from_raw" => {
                let p = self.lower_expr_scalar(&args[0].expr)?.ok_or("raw ptr void")?;
                let l = self.lower_expr_scalar(&args[1].expr)?.ok_or("raw len void")?;
                Ok((p, l))
            }
            ExprKind::Match { scrutinee, arms } => self.lower_match_slice(scrutinee, arms),
            ExprKind::Try(inner) => {
                let tmp = self.new_val();
                self.emit(SsaInst::Alloca { dst: tmp, bytes: 16 });
                let tmp_slot = self.new_slot(SsaTy::Ptr);
                self.emit(SsaInst::SlotStore { slot: tmp_slot, val: tmp });
                self.lower_try_into_mem(inner, tmp, &Ty::SliceU8)?;
                let t2 = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: t2, slot: tmp_slot, ty: SsaTy::Ptr });
                let c0 = self.const_i64(0);
                let c1 = self.const_i64(1);
                let p = self.new_val();
                let l = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: p, ptr: t2, idx: c0 });
                self.emit(SsaInst::MemLoadU64 { dst: l, ptr: t2, idx: c1 });
                Ok((p, l))
            }
            ExprKind::MethodCall { receiver, method, args, .. }
                if self.resolve_method_callee(receiver, method).is_some() =>
            {
                let mangled = self.resolve_method_callee(receiver, method).unwrap();
                if let Some(sig) = self.checked.fns.get(&mangled) {
                    if sig.params.first().is_some_and(|(m, _, _)| *m == ParamMode::Move) {
                        if let ExprKind::Var(vn) = &receiver.kind {
                            self.mark_moved(vn);
                        }
                    }
                }
                if let Some((ref ety, len)) = self.fn_sigs.get(&mangled).and_then(|s| s.sret_array.clone()) {
                    let bytes = self.array_sret_bytes(ety, len);
                    let tmp = self.new_val();
                    self.emit(SsaInst::Alloca { dst: tmp, bytes });
                    let tmp_slot = self.new_slot(SsaTy::Ptr);
                    self.emit(SsaInst::SlotStore { slot: tmp_slot, val: tmp });
                    let mut flat = vec![tmp];
                    let writebacks = self.flatten_call_args_for_callee(&mangled, Some(receiver), args, &mut flat)?;
                    self.emit_user_call(None, mangled, flat, SsaTy::Void);
                    self.emit_inout_writebacks(writebacks)?;
                    let p = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: p, slot: tmp_slot, ty: SsaTy::Ptr });
                    let l = self.const_i64(len as u64);
                    return Ok((p, l));
                }
                let tmp = self.new_val();
                self.emit(SsaInst::Alloca { dst: tmp, bytes: 16 });
                let mut flat = vec![tmp];
                let writebacks = self.flatten_call_args_for_callee(&mangled, Some(receiver), args, &mut flat)?;
                self.emit_user_call(None, mangled, flat, SsaTy::Void);
                self.emit_inout_writebacks(writebacks)?;
                let c0 = self.const_i64(0);
                let c1 = self.const_i64(1);
                let p = self.new_val();
                let l = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: p, ptr: tmp, idx: c0 });
                self.emit(SsaInst::MemLoadU64 { dst: l, ptr: tmp, idx: c1 });
                Ok((p, l))
            }
            ExprKind::Call { callee, args, .. } => {
                let resolved = self.resolve_path_callee(callee);
                if let Some((ref ety, len)) = self.fn_sigs.get(&resolved).and_then(|s| s.sret_array.clone()) {
                    let bytes = self.array_sret_bytes(ety, len);
                    let tmp = self.new_val();
                    self.emit(SsaInst::Alloca { dst: tmp, bytes });
                    let tmp_slot = self.new_slot(SsaTy::Ptr);
                    self.emit(SsaInst::SlotStore { slot: tmp_slot, val: tmp });
                    let mut flat = vec![tmp];
                    let writebacks = self.flatten_call_args_for_callee(&resolved, None, args, &mut flat)?;
                    self.emit_user_call(None, resolved, flat, SsaTy::Void);
                    self.emit_inout_writebacks(writebacks)?;
                    let p = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: p, slot: tmp_slot, ty: SsaTy::Ptr });
                    let l = self.const_i64(len as u64);
                    return Ok((p, l));
                }
                let tmp = self.new_val();
                self.emit(SsaInst::Alloca { dst: tmp, bytes: 16 });
                let mut flat = vec![tmp];
                let writebacks = self.flatten_call_args_for_callee(&resolved, None, args, &mut flat)?;
                self.emit_user_call(None, resolved, flat, SsaTy::Void);
                self.emit_inout_writebacks(writebacks)?;
                let c0 = self.const_i64(0);
                let c1 = self.const_i64(1);
                let p = self.new_val();
                let l = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: p, ptr: tmp, idx: c0 });
                self.emit(SsaInst::MemLoadU64 { dst: l, ptr: tmp, idx: c1 });
                Ok((p, l))
            }
            _ => Err(format!("unsupported slice expr `{:?}`", expr.kind)),
        }
    }

    pub(super) fn lower_place_assign(&mut self, place: &Expr, value: &Expr) -> Result<(), String> {
        match &place.kind {
            ExprKind::Field { base, field } => {
                let Ty::Struct(sname) = self.infer_expr_ty(base) else {
                    return Err(format!("field assignment `.{field}` on non-struct"));
                };
                let sinfo = self
                    .checked
                    .structs
                    .get(&sname)
                    .ok_or_else(|| format!("unknown struct `{sname}`"))?
                    .clone();
                let (fi, (_, fty, _)) = sinfo
                    .fields
                    .iter()
                    .enumerate()
                    .find(|(_, (n, _, _))| n == field)
                    .ok_or_else(|| format!("unknown field `{sname}.{field}`"))?;
                let word_off = struct_field_word_off_checked(self.checked, &sname, fi) as u64;
                let sptr = self.lower_struct_base_ptr(base, &sname)?;
                let fty_c = fty.clone();
                self.store_expr_into_mem(value, &fty_c, sptr, word_off)
            }
            ExprKind::Index { base, index } => {
                let (ep, elem_ty) = self.lower_index_elem_ptr(base, index)?;
                if matches!(
                    elem_ty,
                    Ty::Struct(_)
                        | Ty::Enum(_)
                        | Ty::Buf(_)
                        | Ty::I128
                        | Ty::U128
                        | Ty::SliceU8
                        | Ty::Slice(_)
                        | Ty::Str
                ) {
                    self.store_expr_into_mem(value, &elem_ty, ep, 0)
                } else {
                    let ep_slot = self.new_slot(SsaTy::I64);
                    self.emit(SsaInst::SlotStore { slot: ep_slot, val: ep });
                    let exp_ty = ty_to_ssa_scalar(&elem_ty);
                    let val = self
                        .lower_expr_typed(value, Some(exp_ty))?
                        .ok_or("place index assign rhs void")?;
                    let ep2 = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: ep2, slot: ep_slot, ty: SsaTy::I64 });
                    let c0 = self.const_i64(0);
                    self.emit_typed_store(&elem_ty, ep2, c0, val);
                    Ok(())
                }
            }
            ExprKind::Deref(inner) => {
                let inner_ty = match self.infer_expr_ty(inner) {
                    Ty::Box(t) => *t,
                    _ => Ty::U64,
                };
                self.lower_box_set(inner, value, &inner_ty)
            }
            _ => Err(format!("unsupported assignment place `{:?}`", place.kind)),
        }
    }

    pub(super) fn lower_place_writeback(
        &mut self,
        place: &Expr,
        cell_slot: SlotId,
        ty: &Ty,
    ) -> Result<(), String> {
        let sty = ty_to_ssa_scalar(ty);
        match &place.kind {
            ExprKind::Field { base, field } => {
                let Ty::Struct(sname) = self.infer_expr_ty(base) else {
                    return Err(format!("inout writeback `.{field}` on non-struct"));
                };
                let sinfo = self.checked.structs[&sname].clone();
                let (fi, (_, fty, _)) = sinfo
                    .fields
                    .iter()
                    .enumerate()
                    .find(|(_, (n, _, _))| n == field)
                    .ok_or_else(|| format!("unknown field `{sname}.{field}`"))?;
                let word_off = struct_field_word_off_checked(self.checked, &sname, fi) as u64;
                let sptr = self.lower_struct_base_ptr(base, &sname)?;
                let cell = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: cell, slot: cell_slot, ty: SsaTy::Ptr });
                match fty {
                    Ty::I128 | Ty::U128 | Ty::SliceU8 | Ty::Slice(_) | Ty::Str => {
                        let c0 = self.const_i64(0);
                        let c1 = self.const_i64(1);
                        let w0 = self.new_val();
                        let w1 = self.new_val();
                        self.emit(SsaInst::MemLoadU64 { dst: w0, ptr: cell, idx: c0 });
                        self.emit(SsaInst::MemLoadU64 { dst: w1, ptr: cell, idx: c1 });
                        let i0 = self.const_i64(word_off);
                        let i1 = self.const_i64(word_off + 1);
                        self.emit(SsaInst::MemStoreU64 { ptr: sptr, idx: i0, val: w0 });
                        self.emit(SsaInst::MemStoreU64 { ptr: sptr, idx: i1, val: w1 });
                    }
                    _ => {
                        let v = self.emit_load_cell_scalar(cell, sty);
                        let idx = self.const_i64(word_off);
                        match sty {
                            SsaTy::F32 => {
                                let i32_idx = self.const_i64(word_off * 2);
                                self.emit(SsaInst::MemStoreF32 { ptr: sptr, idx: i32_idx, val: v });
                            }
                            SsaTy::F64 => self.emit(SsaInst::MemStoreF64 { ptr: sptr, idx, val: v }),
                            _ => self.emit(SsaInst::MemStoreU64 { ptr: sptr, idx, val: v }),
                        }
                    }
                }
                Ok(())
            }
            ExprKind::Index { base, index } => {
                let (ep, elem_ty) = self.lower_index_elem_ptr(base, index)?;
                let ep_slot = self.new_slot(SsaTy::I64);
                self.emit(SsaInst::SlotStore { slot: ep_slot, val: ep });
                let cell = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: cell, slot: cell_slot, ty: SsaTy::Ptr });
                let ep2 = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: ep2, slot: ep_slot, ty: SsaTy::I64 });
                let c0 = self.const_i64(0);
                match elem_ty {
                    Ty::I128 | Ty::U128 | Ty::SliceU8 | Ty::Slice(_) | Ty::Str => {
                        let c1 = self.const_i64(1);
                        let w0 = self.new_val();
                        let w1 = self.new_val();
                        self.emit(SsaInst::MemLoadU64 { dst: w0, ptr: cell, idx: c0 });
                        self.emit(SsaInst::MemLoadU64 { dst: w1, ptr: cell, idx: c1 });
                        self.emit(SsaInst::MemStoreU64 { ptr: ep2, idx: c0, val: w0 });
                        self.emit(SsaInst::MemStoreU64 { ptr: ep2, idx: c1, val: w1 });
                    }
                    _ => {
                        let v = self.emit_load_cell_scalar(cell, sty);
                        self.emit_typed_store(&elem_ty, ep2, c0, v);
                    }
                }
                Ok(())
            }
            _ => Err(format!("unsupported inout writeback place `{:?}`", place.kind)),
        }
    }

    pub(super) fn lower_stmt(&mut self, stmt: &Stmt) -> Result<(), String> {
        let prev_span = self.cur_span_start;
        let prev_let = self.cur_let_name.take();
        let stmt_span = match stmt {
            Stmt::Let { span, name, .. } => {
                self.cur_let_name = Some(name.clone());
                span.start
            }
            Stmt::Assign { span, target, .. } => {
                if let LValue::Var(n, _) = target {
                    self.cur_let_name = Some(n.clone());
                }
                span.start
            }
            Stmt::Return { span, .. }
            | Stmt::If { span, .. }
            | Stmt::IfLet { span, .. }
            | Stmt::WhileLet { span, .. }
            | Stmt::Defer { span, .. }
            | Stmt::While { span, .. }
            | Stmt::ForRange { span, .. }
            | Stmt::Provide { span, .. }
            | Stmt::Scope { span, .. }
            | Stmt::Spawn { span, .. }
            | Stmt::Check { span, .. }
            | Stmt::Assert { span, .. }
            | Stmt::Witness { span, .. }
            | Stmt::UseLemma { span, .. }
            | Stmt::Expr { span, .. } => span.start,
            Stmt::Break(_, span) | Stmt::Continue(_, span) => span.start,
        };
        if stmt_span > 0 {
            self.cur_span_start = stmt_span as u32;
        }
        let res = self.lower_stmt_inner(stmt);
        self.cur_span_start = prev_span;
        self.cur_let_name = prev_let;
        res
    }

    pub(super) fn lower_stmt_inner(&mut self, stmt: &Stmt) -> Result<(), String> {
        match stmt {
            Stmt::Defer { body, .. } => {
                self.push_cleanup(CleanupItem::Defer(body.clone()));
                Ok(())
            }

            Stmt::Let { name, ty: ann_ty, init, .. } => {
                // 1. Struct literal
                if let ExprKind::StructLit { name: sname, .. } = &init.kind {
                    let nwords = struct_word_count_checked(self.checked, sname);
                    let ptr = self.new_val();
                    self.emit(SsaInst::Alloca { dst: ptr, bytes: (nwords * 8) as u32 });
                    self.lower_struct_into(init, sname, ptr)?;
                    let slot = self.new_slot(SsaTy::Ptr);
                    self.emit(SsaInst::SlotStore { slot, val: ptr });
                    self.vars.insert(name.clone(), VarLoc::StructPtr(sname.clone(), slot));
                    self.register_drop_if_needed(name, sname);
                    return Ok(());
                }
                // 1b. General inferred aggregate / Box / Buf / Enum / Struct / Slice handling for `?`, `Box::new`, `unbox`, `pop`, `match`, `if`, `block`, etc.!
                let init_ty = match ann_ty {
                    Some(te) => resolve_type_expr_ssa(te, self.checked).unwrap_or_else(|| self.infer_expr_ty(init)),
                    None => self.infer_expr_ty(init),
                };
                if let ExprKind::Call { callee, type_args, args } = &init.kind {
                    if callee == "__array_from_raw" {
                        let p = self.lower_expr_scalar(&args[0].expr)?.ok_or("array raw ptr void")?;
                        let elem_ty = match ann_ty {
                            Some(TypeExpr::Array(inner, _)) => resolve_elem_ty(inner),
                            _ => Ty::U64,
                        };
                        let ps = self.new_slot(SsaTy::Ptr);
                        self.emit(SsaInst::SlotStore { slot: ps, val: p });
                        self.vars.insert(name.clone(), VarLoc::ArrayPtr(ps, elem_ty));
                        return Ok(());
                    }
                    if let Some(elem_ty) = buf_ctor_elem_ty_with_args(callee, type_args, self.checked) {
                        let hdr = self.lower_buf_ctor(callee, args, &elem_ty)?;
                        let slot = self.new_slot(SsaTy::I64);
                        self.emit(SsaInst::SlotStore { slot, val: hdr });
                        self.vars.insert(name.clone(), VarLoc::Buf(slot, elem_ty));
                        return Ok(());
                    }
                    if callee == "Box::new" {
                        let inner_ty = type_args
                            .first()
                            .and_then(|te| resolve_type_expr_ssa(te, self.checked))
                            .unwrap_or_else(|| self.infer_expr_ty(&args[0].expr));
                        let ptr = self.lower_box_new(&args[0].expr, &inner_ty)?;
                        let slot = self.new_slot(SsaTy::I64);
                        self.emit(SsaInst::SlotStore { slot, val: ptr });
                        self.vars.insert(name.clone(), VarLoc::Box(slot, inner_ty));
                        return Ok(());
                    }
                    if callee == "__slice_from_raw" {
                        let (p, l) = self.lower_slice_expr(init)?;
                        let elem_ty = match ann_ty {
                            Some(TypeExpr::Slice(inner)) => resolve_elem_ty(inner),
                            _ => Ty::U8,
                        };
                        let ps = self.new_slot(SsaTy::Ptr);
                        let ls = self.new_slot(SsaTy::I64);
                        if let Some(sn) = self.slot_names.get_mut(ps.0 as usize) {
                            *sn = Some(format!("{name}.ptr"));
                        }
                        if let Some(sn) = self.slot_names.get_mut(ls.0 as usize) {
                            *sn = Some(format!("{name}.len"));
                        }
                        self.emit(SsaInst::SlotStore { slot: ps, val: p });
                        self.emit(SsaInst::SlotStore { slot: ls, val: l });
                        self.vars.insert(name.clone(), VarLoc::Slice(ps, ls, elem_ty));
                        return Ok(());
                    }

                }
                if let ExprKind::ArrayRepeat { val, len } = &init.kind {
                    let elem_ty = match ann_ty {
                        Some(TypeExpr::Array(et, _)) => resolve_type_expr_ssa(et, self.checked)
                            .unwrap_or_else(|| resolve_elem_ty(et)),
                        _ => {
                            let t = self.infer_expr_ty(val);
                            if t == Ty::FloatLit { Ty::F64 } else { t }
                        }
                    };
                    let bytes = self.array_sret_bytes(&elem_ty, *len);
                    let ptr = self.new_val();
                    self.emit(SsaInst::Alloca { dst: ptr, bytes });
                    let slot = self.new_slot(SsaTy::Ptr);
                    self.emit(SsaInst::SlotStore { slot, val: ptr });
                    self.lower_array_into(init, &elem_ty, *len, ptr)?;
                    self.var_tys.insert(name.clone(), Ty::Array(Box::new(elem_ty.clone()), *len));
                    self.vars.insert(name.clone(), VarLoc::ArrayPtr(slot, elem_ty));
                    return Ok(());
                }
                match &init_ty {
                    Ty::I128 | Ty::U128 | Ty::IntLit128(_) => {
                        let is_signed = matches!(init_ty, Ty::I128);
                        let (lo, hi) = self.lower_i128_expr(init, is_signed)?;
                        let ls = self.new_slot(SsaTy::I64);
                        let hs = self.new_slot(SsaTy::I64);
                        if let Some(sn) = self.slot_names.get_mut(ls.0 as usize) {
                            *sn = Some(format!("{name}.lo"));
                        }
                        if let Some(sn) = self.slot_names.get_mut(hs.0 as usize) {
                            *sn = Some(format!("{name}.hi"));
                        }
                        self.emit(SsaInst::SlotStore { slot: ls, val: lo });
                        self.emit(SsaInst::SlotStore { slot: hs, val: hi });
                        self.vars.insert(name.clone(), VarLoc::Int128(ls, hs, is_signed));
                        self.var_tys.insert(
                            name.clone(),
                            if is_signed { Ty::I128 } else { Ty::U128 },
                        );
                        return Ok(());
                    }
                    Ty::Struct(sname) => {
                        let nwords = struct_word_count_checked(self.checked, sname);
                        let ptr = self.new_val();
                        self.emit(SsaInst::Alloca { dst: ptr, bytes: (nwords * 8) as u32 });
                        let slot = self.new_slot(SsaTy::Ptr);
                        self.emit(SsaInst::SlotStore { slot, val: ptr });
                        self.lower_struct_into(init, sname, ptr)?;
                        if let ExprKind::Var(src_v) = &init.kind {
                            self.mark_moved(src_v);
                        }
                        self.vars.insert(name.clone(), VarLoc::StructPtr(sname.clone(), slot));
                        self.register_drop_if_needed(name, sname);
                        return Ok(());
                    }
                    Ty::Enum(ename) => {
                        let nwords = enum_word_count(self.checked, ename);
                        let ptr = self.new_val();
                        self.emit(SsaInst::Alloca { dst: ptr, bytes: (nwords * 8) as u32 });
                        let slot = self.new_slot(SsaTy::Ptr);
                        self.emit(SsaInst::SlotStore { slot, val: ptr });
                        self.lower_enum_into(init, ename, ptr)?;
                        if let ExprKind::Var(src_v) = &init.kind {
                            self.mark_moved(src_v);
                        }
                        self.vars.insert(name.clone(), VarLoc::EnumPtr(ename.clone(), slot));
                        return Ok(());
                    }
                    Ty::Buf(elem_ty) => {
                        let hdr = self.lower_buf_hdr_value(init, elem_ty)?;
                        if let ExprKind::Var(src_v) = &init.kind {
                            self.mark_moved(src_v);
                        }
                        let slot = self.new_slot(SsaTy::I64);
                        self.emit(SsaInst::SlotStore { slot, val: hdr });
                        self.vars.insert(name.clone(), VarLoc::Buf(slot, (**elem_ty).clone()));
                        return Ok(());
                    }
                    Ty::Box(inner_ty) => {
                        let ptr = self.lower_expr_scalar(init)?.ok_or("box init void")?;
                        if let ExprKind::Var(src_v) = &init.kind {
                            self.mark_moved(src_v);
                        }
                        let slot = self.new_slot(SsaTy::I64);
                        self.emit(SsaInst::SlotStore { slot, val: ptr });
                        self.vars.insert(name.clone(), VarLoc::Box(slot, (**inner_ty).clone()));
                        return Ok(());
                    }
                    Ty::SliceU8 | Ty::Str => {
                        let (p, l) = self.lower_slice_expr(init)?;
                        let ps = self.new_slot(SsaTy::Ptr);
                        let ls = self.new_slot(SsaTy::I64);
                        if let Some(sn) = self.slot_names.get_mut(ps.0 as usize) {
                            *sn = Some(format!("{name}.ptr"));
                        }
                        if let Some(sn) = self.slot_names.get_mut(ls.0 as usize) {
                            *sn = Some(format!("{name}.len"));
                        }
                        self.emit(SsaInst::SlotStore { slot: ps, val: p });
                        self.emit(SsaInst::SlotStore { slot: ls, val: l });
                        self.vars.insert(name.clone(), VarLoc::Slice(ps, ls, Ty::U8));
                        return Ok(());
                    }
                    Ty::Slice(et) => {
                        let (p, l) = self.lower_slice_expr(init)?;
                        let ps = self.new_slot(SsaTy::Ptr);
                        let ls = self.new_slot(SsaTy::I64);
                        if let Some(sn) = self.slot_names.get_mut(ps.0 as usize) {
                            *sn = Some(format!("{name}.ptr"));
                        }
                        if let Some(sn) = self.slot_names.get_mut(ls.0 as usize) {
                            *sn = Some(format!("{name}.len"));
                        }
                        self.emit(SsaInst::SlotStore { slot: ps, val: p });
                        self.emit(SsaInst::SlotStore { slot: ls, val: l });
                        self.vars.insert(name.clone(), VarLoc::Slice(ps, ls, (**et).clone()));
                        return Ok(());
                    }
                    Ty::Array(elem_ty, len) => {
                        let bytes = self.array_sret_bytes(elem_ty, *len);
                        let ptr = self.new_val();
                        self.emit(SsaInst::Alloca { dst: ptr, bytes });
                        let slot = self.new_slot(SsaTy::Ptr);
                        self.emit(SsaInst::SlotStore { slot, val: ptr });
                        self.lower_array_into(init, elem_ty, *len, ptr)?;
                        self.var_tys.insert(name.clone(), Ty::Array(elem_ty.clone(), *len));
                        self.vars.insert(name.clone(), VarLoc::ArrayPtr(slot, (**elem_ty).clone()));
                        return Ok(());
                    }
                    _ => {}
                }
                let fty = if init_ty == Ty::FloatLit { Ty::F64 } else { init_ty };
                let ty = ty_to_ssa_scalar(&fty);
                let slot = self.new_slot(ty);
                if let Some(v) = self.lower_expr_typed(init, Some(ty))? {
                    let v = if ann_ty.is_some() && matches!(fty, Ty::I8 | Ty::U8 | Ty::I16 | Ty::U16 | Ty::I32 | Ty::U32) {
                        self.emit_int_norm(v, &fty)
                    } else {
                        v
                    };
                    self.emit(SsaInst::SlotStore { slot, val: v });
                }
                self.vars.insert(name.clone(), VarLoc::Scalar(slot, ty));
                self.var_tys.insert(name.clone(), fty);
                Ok(())
            }

            Stmt::Assign { target, value, span } => {
                if let Some(ty) = self.assign_reads_target(target, value) {
                    return self.lower_assign_through_temp(target, value, &ty, *span);
                }
                // Arbitrary nested place assignment (`a.b.c = 42`, `b[i].field = v`, `self.entries[i].sp.line = 99`, `(*bx).sp.line = 10`)
                if let LValue::Place(place, _) = target {
                    return self.lower_place_assign(place, value);
                }
                // Fast-path variable assignment for aggregate `StructPtr` / `EnumPtr` / `Box` / `Buf` / `Int128`
                if let LValue::Var(vname, _) = target {
                    match self.vars.get(vname).cloned() {
                        Some(VarLoc::Int128(ls, hs, is_signed)) => {
                            let (lo, hi) = self.lower_i128_expr(value, is_signed)?;
                            self.emit(SsaInst::SlotStore { slot: ls, val: lo });
                            self.emit(SsaInst::SlotStore { slot: hs, val: hi });
                            return Ok(());
                        }
                        Some(VarLoc::InoutInt128(ptr_slot, is_signed)) => {
                            let (lo, hi) = self.lower_i128_expr(value, is_signed)?;
                            let cell = self.new_val();
                            self.emit(SsaInst::SlotLoad { dst: cell, slot: ptr_slot, ty: SsaTy::Ptr });
                            let c0 = self.const_i64(0);
                            let c1 = self.const_i64(1);
                            self.emit(SsaInst::MemStoreU64 { ptr: cell, idx: c0, val: lo });
                            self.emit(SsaInst::MemStoreU64 { ptr: cell, idx: c1, val: hi });
                            return Ok(());
                        }
                        Some(VarLoc::Slice(ptr_slot, len_slot, _)) => {
                            let (sp, sl) = self.lower_slice_expr(value)?;
                            self.emit(SsaInst::SlotStore { slot: ptr_slot, val: sp });
                            self.emit(SsaInst::SlotStore { slot: len_slot, val: sl });
                            return Ok(());
                        }
                        Some(VarLoc::InoutSlice(ptr_slot, _)) => {
                            let (sp, sl) = self.lower_slice_expr(value)?;
                            let cell = self.new_val();
                            self.emit(SsaInst::SlotLoad { dst: cell, slot: ptr_slot, ty: SsaTy::Ptr });
                            let c0 = self.const_i64(0);
                            let c1 = self.const_i64(1);
                            self.emit(SsaInst::MemStoreU64 { ptr: cell, idx: c0, val: sp });
                            self.emit(SsaInst::MemStoreU64 { ptr: cell, idx: c1, val: sl });
                            return Ok(());
                        }
                        Some(VarLoc::InoutBox(ptr_slot, _)) => {
                            let v = self.lower_expr_scalar(value)?.ok_or("inout box assign rhs void")?;
                            self.emit_store_inout_scalar(ptr_slot, SsaTy::I64, v);
                            return Ok(());
                        }
                        Some(VarLoc::StructPtr(sname, ptr_slot)) => {
                            let ptr = self.new_val();
                            self.emit(SsaInst::SlotLoad { dst: ptr, slot: ptr_slot, ty: SsaTy::Ptr });
                            self.lower_struct_into(value, &sname, ptr)?;
                            return Ok(());
                        }
                        Some(VarLoc::EnumPtr(ename, ptr_slot)) => {
                            let ptr = self.new_val();
                            self.emit(SsaInst::SlotLoad { dst: ptr, slot: ptr_slot, ty: SsaTy::Ptr });
                            self.lower_enum_into(value, &ename, ptr)?;
                            return Ok(());
                        }
                        Some(VarLoc::Box(slot, _)) => {
                            let v = self.lower_expr_scalar(value)?.ok_or("box assign rhs void")?;
                            self.emit(SsaInst::SlotStore { slot, val: v });
                            return Ok(());
                        }
                        Some(VarLoc::Buf(slot, elem_ty)) => {
                            if self.inout_bufs.contains(&slot) {
                                // The caller must get the new buffer, not only this function.
                                let src = self.lower_buf_hdr_value(value, &elem_ty)?;
                                let dst = self.new_val();
                                self.emit(SsaInst::SlotLoad { dst, slot, ty: SsaTy::I64 });
                                self.emit_copy_words(dst, src, 3);
                                return Ok(());
                            }
                            let v = self.lower_buf_hdr_value(value, &elem_ty)?;
                            self.emit(SsaInst::SlotStore { slot, val: v });
                            return Ok(());
                        }
                        Some(VarLoc::ArrayPtr(ptr_slot, elem_ty)) => {
                            let arr_len = match self.var_tys.get(vname) {
                                Some(Ty::Array(_, n)) => *n,
                                _ => return Err(format!("array `{vname}` missing length metadata")),
                            };
                            let ptr = self.new_val();
                            self.emit(SsaInst::SlotLoad { dst: ptr, slot: ptr_slot, ty: SsaTy::Ptr });
                            self.lower_array_into(value, &elem_ty, arr_len, ptr)?;
                            return Ok(());
                        }
                        _ => {}
                    }
                }
                // Fast-path inline 3-word `Buf<T>` / `Slice` / `Enum` / `Struct` field assignment
                if let LValue::Field { base, field, .. } = target {
                    if let Some(VarLoc::StructPtr(sname, ptr_slot)) = self.vars.get(base).cloned() {
                        let sinfo = self.checked.structs[&sname].clone();
                        let (fi, (_, fty, _)) = sinfo
                            .fields
                            .iter()
                            .enumerate()
                            .find(|(_, (n, _, _))| n == field)
                            .ok_or_else(|| format!("unknown field `{sname}.{field}`"))?;
                        let word_off = struct_field_word_off_checked(self.checked, &sname, fi) as u64;
                        if matches!(
                            fty,
                            Ty::Buf(_)
                                | Ty::SliceU8
                                | Ty::Slice(_)
                                | Ty::Str
                                | Ty::Enum(_)
                                | Ty::Struct(_)
                                | Ty::Array(_, _)
                                | Ty::I128
                                | Ty::U128
                        ) {
                            let ptr = self.new_val();
                            self.emit(SsaInst::SlotLoad { dst: ptr, slot: ptr_slot, ty: SsaTy::Ptr });
                            self.store_expr_into_mem(value, fty, ptr, word_off)?;
                            return Ok(());
                        }
                    }
                }
                // Aggregate index assignment (`buf[i] = struct_val` / `s.buf[i] = struct_val` / `buf[i] = enum_val`)
                if let LValue::Index { base, index, .. } = target {
                    let elem_ty = match self.vars.get(base) {
                        Some(VarLoc::Buf(_, et))
                        | Some(VarLoc::Slice(_, _, et))
                        | Some(VarLoc::InoutSlice(_, et))
                        | Some(VarLoc::ArrayPtr(_, et)) => Some(et.clone()),
                        _ => None,
                    };
                    if let Some(Ty::Struct(sn)) = elem_ty {
                        let base_expr = Expr { kind: ExprKind::Var(base.clone()), span: index.span };
                        let (ep, _) = self.lower_index_elem_ptr(&base_expr, index)?;
                        self.lower_struct_into(value, &sn, ep)?;
                        return Ok(());
                    }
                    if let Some(Ty::Enum(en)) = elem_ty {
                        let base_expr = Expr { kind: ExprKind::Var(base.clone()), span: index.span };
                        let (ep, _) = self.lower_index_elem_ptr(&base_expr, index)?;
                        self.lower_enum_into(value, &en, ep)?;
                        return Ok(());
                    }
                    if let Some(et @ (Ty::I128 | Ty::U128)) = elem_ty {
                        let (lo, hi) = self.lower_i128_expr(value, matches!(et, Ty::I128))?;
                        let lo_s = self.new_slot(SsaTy::I64);
                        let hi_s = self.new_slot(SsaTy::I64);
                        self.emit(SsaInst::SlotStore { slot: lo_s, val: lo });
                        self.emit(SsaInst::SlotStore { slot: hi_s, val: hi });
                        let base_expr = Expr { kind: ExprKind::Var(base.clone()), span: index.span };
                        let (ep, _) = self.lower_index_elem_ptr(&base_expr, index)?;
                        let lo2 = self.new_val();
                        let hi2 = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: lo2, slot: lo_s, ty: SsaTy::I64 });
                        self.emit(SsaInst::SlotLoad { dst: hi2, slot: hi_s, ty: SsaTy::I64 });
                        let c0 = self.const_i64(0);
                        let c1 = self.const_i64(1);
                        self.emit(SsaInst::MemStoreU64 { ptr: ep, idx: c0, val: lo2 });
                        self.emit(SsaInst::MemStoreU64 { ptr: ep, idx: c1, val: hi2 });
                        return Ok(());
                    }
                }
                if let LValue::FieldIndex { base, field, index, .. } = target {
                    let fake_expr = Expr {
                        kind: ExprKind::Field {
                            base: Box::new(Expr { kind: ExprKind::Var(base.clone()), span: index.span }),
                            field: field.clone(),
                        },
                        span: index.span,
                    };
                    let agg_elem_ty = self
                        .lower_buf_loc(&fake_expr)
                        .ok()
                        .map(|(_, _, et)| et)
                        .or_else(|| self.lower_array_field_loc(&fake_expr).map(|(_, _, et, _)| et));
                    if let Some(elem_ty) = agg_elem_ty {
                        if let Ty::Struct(sn) = elem_ty {
                            let (ep, _) = self.lower_index_elem_ptr(&fake_expr, index)?;
                            self.lower_struct_into(value, &sn, ep)?;
                            return Ok(());
                        }
                        if let Ty::Enum(en) = elem_ty {
                            let (ep, _) = self.lower_index_elem_ptr(&fake_expr, index)?;
                            self.lower_enum_into(value, &en, ep)?;
                            return Ok(());
                        }
                        if matches!(elem_ty, Ty::I128 | Ty::U128) {
                            let (lo, hi) = self.lower_i128_expr(value, matches!(elem_ty, Ty::I128))?;
                            let lo_s = self.new_slot(SsaTy::I64);
                            let hi_s = self.new_slot(SsaTy::I64);
                            self.emit(SsaInst::SlotStore { slot: lo_s, val: lo });
                            self.emit(SsaInst::SlotStore { slot: hi_s, val: hi });
                            let (ep, _) = self.lower_index_elem_ptr(&fake_expr, index)?;
                            let lo2 = self.new_val();
                            let hi2 = self.new_val();
                            self.emit(SsaInst::SlotLoad { dst: lo2, slot: lo_s, ty: SsaTy::I64 });
                            self.emit(SsaInst::SlotLoad { dst: hi2, slot: hi_s, ty: SsaTy::I64 });
                            let c0 = self.const_i64(0);
                            let c1 = self.const_i64(1);
                            self.emit(SsaInst::MemStoreU64 { ptr: ep, idx: c0, val: lo2 });
                            self.emit(SsaInst::MemStoreU64 { ptr: ep, idx: c1, val: hi2 });
                            return Ok(());
                        }
                    }
                }
                let exp_ssa: Option<SsaTy> = match target {
                    LValue::Var(name, _) => match self.vars.get(name) {
                        Some(VarLoc::Scalar(_, st)) | Some(VarLoc::InoutScalar(_, st)) => Some(*st),
                        _ => None,
                    },
                    LValue::Field { base, field, .. } => match self.vars.get(base) {
                        Some(VarLoc::StructPtr(sname, _)) => self.checked.structs[sname]
                            .fields
                            .iter()
                            .find(|(n, _, _)| n == field)
                            .map(|(_, fty, _)| ty_to_ssa_scalar(fty)),
                        _ => None,
                    },
                    LValue::Index { base, .. } => match self.vars.get(base) {
                        Some(VarLoc::Slice(_, _, et))
                        | Some(VarLoc::InoutSlice(_, et))
                        | Some(VarLoc::ArrayPtr(_, et))
                        | Some(VarLoc::Buf(_, et)) => Some(ty_to_ssa_scalar(et)),
                        _ => None,
                    },
                    LValue::FieldIndex { base, field, .. } => match self.vars.get(base) {
                        Some(VarLoc::StructPtr(sname, _)) => self.checked.structs[sname]
                            .fields
                            .iter()
                            .find(|(n, _, _)| n == field)
                            .and_then(|(_, fty, _)| match fty {
                                Ty::Buf(et) | Ty::Array(et, _) => Some(ty_to_ssa_scalar(et)),
                                _ => None,
                            }),
                        _ => None,
                    },
                    LValue::Place(_, _) => unreachable!(),
                };
                let v = self.lower_expr_typed(value, exp_ssa)?.ok_or("assign rhs produced void")?;
                match target {
                    LValue::Var(name, _) => match self.vars.get(name).cloned() {
                        Some(VarLoc::Scalar(slot, _)) => {
                            let v = if let Some(vt) = self.var_tys.get(name).cloned() {
                                if matches!(vt, Ty::I8 | Ty::U8 | Ty::I16 | Ty::U16 | Ty::I32 | Ty::U32) {
                                    self.emit_int_norm(v, &vt)
                                } else {
                                    v
                                }
                            } else {
                                v
                            };
                            self.emit(SsaInst::SlotStore { slot, val: v });
                        }
                        Some(VarLoc::InoutScalar(ptr_slot, sty)) => {
                            let v = if let Some(vt) = self.var_tys.get(name).cloned() {
                                if matches!(vt, Ty::I8 | Ty::U8 | Ty::I16 | Ty::U16 | Ty::I32 | Ty::U32) {
                                    self.emit_int_norm(v, &vt)
                                } else {
                                    v
                                }
                            } else {
                                v
                            };
                            self.emit_store_inout_scalar(ptr_slot, sty, v);
                        }
                        _ => return Err(format!("cannot assign scalar to `{name}`")),
                    },
                    LValue::Field { base, field, .. } => match self.vars.get(base).cloned() {
                        Some(VarLoc::StructPtr(sname, ptr_slot)) => {
                            let sinfo = self.checked.structs[&sname].clone();
                            let (fi, (_, fty, _)) = sinfo
                                .fields
                                .iter()
                                .enumerate()
                                .find(|(_, (n, _, _))| n == field)
                                .ok_or_else(|| format!("unknown field `{sname}.{field}`"))?;
                            let word_off = struct_field_word_off_checked(self.checked, &sname, fi) as u64;
                            let v_u64 = self.pack_field_to_u64(fty, v);
                            let ptr = self.new_val();
                            self.emit(SsaInst::SlotLoad { dst: ptr, slot: ptr_slot, ty: SsaTy::Ptr });
                            let idx = self.const_i64(word_off);
                            self.emit(SsaInst::MemStoreU64 { ptr, idx, val: v_u64 });
                        }
                        _ => return Err(format!("`{base}` is not a struct")),
                    },
                    LValue::Index { base, index, .. } => {
                        let idx = self.lower_expr_scalar(index)?.ok_or("index produced void")?;
                        match self.vars.get(base).cloned() {
                            Some(VarLoc::Slice(ptr_slot, _, elem_ty))
                            | Some(VarLoc::ArrayPtr(ptr_slot, elem_ty)) => {
                                let pty = self.slots[ptr_slot.0 as usize];
                                let ptr = self.new_val();
                                self.emit(SsaInst::SlotLoad { dst: ptr, slot: ptr_slot, ty: pty });
                                self.emit_typed_store(&elem_ty, ptr, idx, v);
                            }
                            Some(VarLoc::InoutSlice(cell_slot, elem_ty)) => {
                                let cell = self.new_val();
                                self.emit(SsaInst::SlotLoad { dst: cell, slot: cell_slot, ty: SsaTy::Ptr });
                                let c0 = self.const_i64(0);
                                let ptr = self.new_val();
                                self.emit(SsaInst::MemLoadU64 { dst: ptr, ptr: cell, idx: c0 });
                                self.emit_typed_store(&elem_ty, ptr, idx, v);
                            }
                            Some(VarLoc::Buf(hdr_slot, elem_ty)) => {
                                let hdr = self.new_val();
                                self.emit(SsaInst::SlotLoad { dst: hdr, slot: hdr_slot, ty: SsaTy::I64 });
                                let c0 = self.const_i64(0);
                                let data_p = self.new_val();
                                self.emit(SsaInst::MemLoadU64 { dst: data_p, ptr: hdr, idx: c0 });
                                self.emit_typed_store(&elem_ty, data_p, idx, v);
                            }
                            _ => return Err(format!("unsupported index assign on `{base}`")),
                        }
                    }
                    LValue::FieldIndex { base, field, index, .. } => {
                        let idx = self.lower_expr_scalar(index)?.ok_or("field index produced void")?;
                        let fake_expr = Expr {
                            kind: ExprKind::Field {
                                base: Box::new(Expr {
                                    kind: ExprKind::Var(base.clone()),
                                    span: index.span,
                                }),
                                field: field.clone(),
                            },
                            span: index.span,
                        };
                        if let Some((sptr, word_off, elem_ty, _)) =
                            self.lower_array_field_loc(&fake_expr)
                        {
                            let arr_p = self.lower_buf_hdr_ptr(sptr, word_off);
                            self.emit_typed_store(&elem_ty, arr_p, idx, v);
                        } else {
                            let (base_ptr, base_word, elem_ty) = self.lower_buf_loc(&fake_expr)?;
                            let w0 = self.const_i64(base_word);
                            let data_p = self.new_val();
                            self.emit(SsaInst::MemLoadU64 { dst: data_p, ptr: base_ptr, idx: w0 });
                            self.emit_typed_store(&elem_ty, data_p, idx, v);
                        }
                    }
                    LValue::Place(_, _) => unreachable!(),
                }
                Ok(())
            }

            Stmt::While { label, cond, body, .. } => {
                let hdr_bb = self.new_block(true);
                let has_sc = expr_has_short_circuit(cond);
                let eval_bb = if has_sc { Some(self.new_block(false)) } else { None };
                let body_bb = self.new_block(false);
                let break_bb = if has_sc { Some(self.new_block(false)) } else { None };
                let exit_bb = self.new_block(false);

                self.terminate(Terminator::Jump { target: hdr_bb, args: Vec::new() });

                self.cur_bb = hdr_bb;
                if let (Some(ev_bb), Some(brk_bb)) = (eval_bb, break_bb) {
                    // Keep `hdr_bb` as a single-block loop header for WASM32 structured CFG
                    // while allowing arbitrary multi-block short-circuit `&&`/`||` inside `ev_bb`.
                    let one = self.const_i64(1);
                    self.terminate(Terminator::Branch {
                        cond: one,
                        then_bb: ev_bb,
                        then_args: Vec::new(),
                        else_bb: exit_bb,
                        else_args: Vec::new(),
                    });
                    self.cur_bb = ev_bb;
                    let c = self.lower_expr_scalar(cond)?.ok_or("while cond void")?;
                    self.terminate(Terminator::Branch {
                        cond: c,
                        then_bb: body_bb,
                        then_args: Vec::new(),
                        else_bb: brk_bb,
                        else_args: Vec::new(),
                    });
                    self.cur_bb = brk_bb;
                    self.terminate(Terminator::Jump { target: exit_bb, args: Vec::new() });
                } else {
                    let c = self.lower_expr_scalar(cond)?.ok_or("while cond void")?;
                    self.terminate(Terminator::Branch {
                        cond: c,
                        then_bb: body_bb,
                        then_args: Vec::new(),
                        else_bb: exit_bb,
                        else_args: Vec::new(),
                    });
                }

                self.cur_bb = body_bb;
                let sc_depth = self.push_scope();
                let saved_vars = self.vars.clone();
                let saved_var_tys = self.var_tys.clone();
                self.loop_stack.push((label.clone(), hdr_bb, exit_bb, sc_depth));
                for s in &body.stmts {
                    if self.is_terminated() {
                        break;
                    }
                    self.lower_stmt(s)?;
                }
                if !self.is_terminated() {
                    if let Some(t) = &body.tail {
                        let _ = self.lower_expr_scalar(t)?;
                    }
                    if !self.is_terminated() {
                        self.emit_cleanups_down_to(sc_depth)?;
                    }
                }
                self.loop_stack.pop();
                self.pop_scope();
                self.vars = saved_vars;
                self.var_tys = saved_var_tys;
                if !self.is_terminated() {
                    self.terminate(Terminator::Jump { target: hdr_bb, args: Vec::new() });
                }

                self.cur_bb = exit_bb;
                Ok(())
            }

            Stmt::ForRange { label, var, lo, hi, body, .. } => {
                let lo_v = self.lower_expr_scalar(lo)?.ok_or("for lo void")?;
                let mut hi_v = self.lower_expr_scalar(hi)?.ok_or("for hi void")?;
                if self.infer_expr_ty(hi).is_signed_int() {
                    // The loop variable is `usize`: a negative upper bound gives no iterations.
                    let zero = self.const_i64(0);
                    let non_neg = self.new_val();
                    self.emit(SsaInst::BinOp { dst: non_neg, op: SsaBinOp::SGt, lhs: hi_v, rhs: zero });
                    let clamped = self.new_val();
                    self.emit(SsaInst::Select { dst: clamped, cond: non_neg, if_true: hi_v, if_false: zero });
                    hi_v = clamped;
                }
                let iv_slot = self.new_slot(SsaTy::I64);
                let hi_slot = self.new_slot(SsaTy::I64);
                if let Some(sn) = self.slot_names.get_mut(iv_slot.0 as usize) {
                    *sn = Some(var.clone());
                }
                if let Some(sn) = self.slot_names.get_mut(hi_slot.0 as usize) {
                    *sn = Some(format!("{var}_end"));
                }
                self.emit(SsaInst::SlotStore { slot: iv_slot, val: lo_v });
                self.emit(SsaInst::SlotStore { slot: hi_slot, val: hi_v });

                let prev_var = self.vars.insert(var.clone(), VarLoc::Scalar(iv_slot, SsaTy::I64));

                let hdr_bb = self.new_block(true);
                let body_bb = self.new_block(false);
                let inc_bb = self.new_block(false);
                let exit_bb = self.new_block(false);

                self.terminate(Terminator::Jump { target: hdr_bb, args: Vec::new() });

                self.cur_bb = hdr_bb;
                let iv = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: iv, slot: iv_slot, ty: SsaTy::I64 });
                let hv = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: hv, slot: hi_slot, ty: SsaTy::I64 });
                let cond = self.new_val();
                self.emit(SsaInst::BinOp { dst: cond, op: SsaBinOp::Lt, lhs: iv, rhs: hv });
                self.terminate(Terminator::Branch {
                    cond,
                    then_bb: body_bb,
                    then_args: Vec::new(),
                    else_bb: exit_bb,
                    else_args: Vec::new(),
                });

                self.cur_bb = body_bb;
                let sc_depth = self.push_scope();
                let saved_vars = self.vars.clone();
                let saved_var_tys = self.var_tys.clone();
                self.loop_stack.push((label.clone(), inc_bb, exit_bb, sc_depth));
                for s in &body.stmts {
                    if self.is_terminated() {
                        break;
                    }
                    self.lower_stmt(s)?;
                }
                if !self.is_terminated() {
                    if let Some(t) = &body.tail {
                        let _ = self.lower_expr_scalar(t)?;
                    }
                    if !self.is_terminated() {
                        self.emit_cleanups_down_to(sc_depth)?;
                    }
                }
                self.loop_stack.pop();
                self.pop_scope();
                self.vars = saved_vars;
                self.var_tys = saved_var_tys;
                if !self.is_terminated() {
                    self.terminate(Terminator::Jump { target: inc_bb, args: Vec::new() });
                }

                self.cur_bb = inc_bb;
                let cur = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: cur, slot: iv_slot, ty: SsaTy::I64 });
                let one = self.const_i64(1);
                let next = self.new_val();
                self.emit(SsaInst::BinOp { dst: next, op: SsaBinOp::Add, lhs: cur, rhs: one });
                self.emit(SsaInst::SlotStore { slot: iv_slot, val: next });
                self.terminate(Terminator::Jump { target: hdr_bb, args: Vec::new() });

                if let Some(p) = prev_var {
                    self.vars.insert(var.clone(), p);
                } else {
                    self.vars.remove(var);
                }
                self.cur_bb = exit_bb;
                Ok(())
            }

            Stmt::Break(label, _) => {
                let target = if let Some(lbl) = label {
                    self.loop_stack
                        .iter()
                        .rev()
                        .find(|(l, _, _, _)| l.as_deref() == Some(lbl.as_str()))
                        .cloned()
                } else {
                    self.loop_stack.last().cloned()
                };
                let (_, _, exit_bb, sc_depth) = target.ok_or("break outside loop")?;
                self.emit_cleanups_down_to(sc_depth)?;
                if !self.is_terminated() {
                    self.terminate(Terminator::Jump { target: exit_bb, args: Vec::new() });
                }
                Ok(())
            }

            Stmt::Continue(label, _) => {
                let target = if let Some(lbl) = label {
                    self.loop_stack
                        .iter()
                        .rev()
                        .find(|(l, _, _, _)| l.as_deref() == Some(lbl.as_str()))
                        .cloned()
                } else {
                    self.loop_stack.last().cloned()
                };
                let (_, cont_bb, _, sc_depth) = target.ok_or("continue outside loop")?;
                self.emit_cleanups_down_to(sc_depth)?;
                if !self.is_terminated() {
                    self.terminate(Terminator::Jump { target: cont_bb, args: Vec::new() });
                }
                Ok(())
            }

            Stmt::If { cond, then_blk, else_blk, span } => {
                // Compile-time target/arch dead-branch pruning so `if Target.is_x86_64() { ... }`
                // (and `if Target.is_x86_64() && Cpu.has_avx512() { ... }`) never emits unreachable
                // target-specific SIMD instructions on ARM64 / WASM32, even at `-O0`.
                if let Some(cval) = self.eval_const_bool(cond) {
                    if cval {
                        let _ = self.lower_block(then_blk)?;
                    } else if let Some(eb) = else_blk {
                        let _ = self.lower_block(eb)?;
                    }
                    return Ok(());
                }
                // Zero-materialization short-circuit & negation lowering (100% structured for WASM32,
                // eliminates `res_slot` + `cset` + `cbz` inside hot loops on ARM64 & WASM32!).
                if !self.faults.eager_and {
                    // 1. `if !c { T } else { E }` -> `if c { E } else { T }`
                    if let ExprKind::Not(inner) = &cond.kind {
                        if let Some(eb) = else_blk {
                            let swapped = Stmt::If {
                                cond: (**inner).clone(),
                                then_blk: eb.clone(),
                                else_blk: Some(then_blk.clone()),
                                span: *span,
                            };
                            return self.lower_stmt(&swapped);
                        }
                        // `if !(a || b) { T }` -> `if !a { if !b { T } }` (e.g. `json_skip_ws`)
                        if let ExprKind::Binary { op: BinOp::Or, lhs, rhs } = &inner.kind {
                            let not_l = Expr { kind: ExprKind::Not(lhs.clone()), span: lhs.span };
                            let not_r = Expr { kind: ExprKind::Not(rhs.clone()), span: rhs.span };
                            let inner_if = Stmt::If {
                                cond: not_r,
                                then_blk: then_blk.clone(),
                                else_blk: None,
                                span: *span,
                            };
                            let outer_if = Stmt::If {
                                cond: not_l,
                                then_blk: Block { stmts: vec![inner_if], tail: None, span: then_blk.span },
                                else_blk: None,
                                span: *span,
                            };
                            return self.lower_stmt(&outer_if);
                        }
                        // `if !c { T }` (no else) -> `if c { } else { T }` (eliminates `Not`!)
                        let empty_then = Block { stmts: Vec::new(), tail: None, span: *span };
                        let swapped = Stmt::If {
                            cond: (**inner).clone(),
                            then_blk: empty_then,
                            else_blk: Some(then_blk.clone()),
                            span: *span,
                        };
                        return self.lower_stmt(&swapped);
                    }
                    // 2. `if a && b { T }` (no else) -> `if a { if b { T } }`
                    if else_blk.is_none() {
                        if let ExprKind::Binary { op: BinOp::And, lhs, rhs } = &cond.kind {
                            let inner_if = Stmt::If {
                                cond: (**rhs).clone(),
                                then_blk: then_blk.clone(),
                                else_blk: None,
                                span: *span,
                            };
                            let outer_then = Block {
                                stmts: vec![inner_if],
                                tail: None,
                                span: then_blk.span,
                            };
                            let outer_if = Stmt::If {
                                cond: (**lhs).clone(),
                                then_blk: outer_then,
                                else_blk: None,
                                span: *span,
                            };
                            return self.lower_stmt(&outer_if);
                        }
                        // 3. `if a || b { <small early exit> }` -> `if a { exit } if b { exit }`
                        //    Eliminates materialized boolean `||` in hot loop guards (`fsm_dfa_next`, `tok_ht_find_entry`)!
                        let is_small_early_exit = then_blk.tail.is_none()
                            && !then_blk.stmts.is_empty()
                            && then_blk.stmts.len() <= 2
                            && matches!(
                                then_blk.stmts.last(),
                                Some(Stmt::Return { .. } | Stmt::Break(_, _) | Stmt::Continue(_, _))
                            );
                        if is_small_early_exit {
                            if let ExprKind::Binary { op: BinOp::Or, lhs, rhs } = &cond.kind {
                                let first_if = Stmt::If {
                                    cond: (**lhs).clone(),
                                    then_blk: then_blk.clone(),
                                    else_blk: None,
                                    span: *span,
                                };
                                let second_if = Stmt::If {
                                    cond: (**rhs).clone(),
                                    then_blk: then_blk.clone(),
                                    else_blk: None,
                                    span: *span,
                                };
                                self.lower_stmt(&first_if)?;
                                return self.lower_stmt(&second_if);
                            }
                        }
                    }
                }
                let c = self.lower_expr_scalar(cond)?.ok_or("if cond void")?;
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
                let _ = self.lower_block(then_blk)?;
                let then_term = self.is_terminated();
                let then_moved = self.moved_vars.clone();
                if !then_term {
                    self.terminate(Terminator::Jump { target: join_bb, args: Vec::new() });
                }

                self.moved_vars = saved_moved;
                self.cur_bb = else_bb;
                if let Some(eb) = else_blk {
                    let _ = self.lower_block(eb)?;
                }
                let else_term = self.is_terminated();
                if !else_term {
                    self.terminate(Terminator::Jump { target: join_bb, args: Vec::new() });
                }
                match (then_term, else_term) {
                    (false, false) => self.moved_vars.extend(then_moved),
                    (false, true) => self.moved_vars = then_moved,
                    (true, false) => {}
                    (true, true) => self.moved_vars.extend(then_moved),
                }

                self.cur_bb = join_bb;
                Ok(())
            }

            Stmt::Provide { body, .. } => {
                let _ = self.lower_block(body)?;
                Ok(())
            }

            Stmt::Check { cond, .. } => {
                let c = self.lower_expr_scalar(cond)?.ok_or("check cond void")?;
                let id = self.next_check_id;
                self.next_check_id += 1;
                self.emit(SsaInst::Check { cond: c, id });
                Ok(())
            }

            Stmt::IfLet { .. } | Stmt::WhileLet { .. } => Ok(()),

            // Ghost proof statements emit zero runtime instructions!
            Stmt::Assert { .. } | Stmt::Witness { .. } | Stmt::UseLemma { .. } => Ok(()),

            Stmt::Return { value, .. } => {
                let has_cleanups = self.scope_stack.iter().any(|sc| !sc.cleanups.is_empty());
                if self.is_spawn_worker {
                    if let Some(e) = value {
                        let _ = self.lower_expr_scalar(e)?;
                    }
                    if has_cleanups {
                        self.emit_cleanups_down_to(0)?;
                    }
                    if !self.is_terminated() {
                        let z = self.const_i64(0);
                        self.terminate(Terminator::Return(Some(z)));
                    }
                    return Ok(());
                }
                if let Some((sret_slot, sname_opt, is_slice, ename_opt, is_buf, arr_opt, sret_i128)) = self.sret_slot.clone() {
                    if let Some(e) = value {
                        let sret_ptr = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: sret_ptr, slot: sret_slot, ty: SsaTy::Ptr });
                        if let Some(sname) = sname_opt {
                            if self.sret_is_c_layout && !struct_matches_c_layout(&self.checked.structs, &sname) {
                                let nwords = struct_word_count_checked(self.checked, &sname);
                                let tmp = self.new_val();
                                self.emit(SsaInst::Alloca { dst: tmp, bytes: (nwords.max(1) * 8) as u32 });
                                self.lower_struct_into(e, &sname, tmp)?;
                                self.emit_pack_flint_struct_into_c(tmp, &sname, sret_ptr)?;
                            } else {
                                self.lower_struct_into(e, &sname, sret_ptr)?;
                            }
                            if let ExprKind::Var(vn) = &e.kind {
                                self.mark_moved(vn);
                            }
                        } else if is_slice {
                            let (p, l) = self.lower_slice_expr(e)?;
                            let c0 = self.const_i64(0);
                            let c1 = self.const_i64(1);
                            self.emit(SsaInst::MemStoreU64 { ptr: sret_ptr, idx: c0, val: p });
                            self.emit(SsaInst::MemStoreU64 { ptr: sret_ptr, idx: c1, val: l });
                        } else if let Some(ename) = ename_opt {
                            self.lower_enum_into(e, &ename, sret_ptr)?;
                            if let ExprKind::Var(vn) = &e.kind {
                                self.mark_moved(vn);
                            }
                        } else if is_buf {
                            let ety = match &self.fn_ret_ty {
                                Ty::Buf(inner) => (**inner).clone(),
                                _ => Ty::U8,
                            };
                            let src_hdr = self.lower_buf_hdr_value(e, &ety)?;
                            let sp = self.new_val();
                            self.emit(SsaInst::SlotLoad { dst: sp, slot: sret_slot, ty: SsaTy::Ptr });
                            self.emit_copy_words(sp, src_hdr, 3);
                            if let ExprKind::Var(vn) = &e.kind {
                                self.mark_moved(vn);
                            }
                        } else if let Some((elem_ty, arr_len)) = arr_opt {
                            self.lower_array_into(e, &elem_ty, arr_len, sret_ptr)?;
                        } else if let Some(is_signed) = sret_i128 {
                            let (lo, hi) = self.lower_i128_expr(e, is_signed)?;
                            let sp = self.new_val();
                            self.emit(SsaInst::SlotLoad { dst: sp, slot: sret_slot, ty: SsaTy::Ptr });
                            let c0 = self.const_i64(0);
                            let c1 = self.const_i64(1);
                            self.emit(SsaInst::MemStoreU64 { ptr: sp, idx: c0, val: lo });
                            self.emit(SsaInst::MemStoreU64 { ptr: sp, idx: c1, val: hi });
                        }
                    }
                    if has_cleanups {
                        self.emit_cleanups_down_to(0)?;
                    }
                    if !self.is_terminated() {
                        self.terminate(Terminator::Return(None));
                    }
                    return Ok(());
                }
                let ret_exp = ty_to_ssa_scalar(&self.fn_ret_ty);
                let mut rv = match value {
                    Some(e) => {
                        let v = self.lower_expr_typed(e, Some(ret_exp))?;
                        if let Some(val) = v {
                            if Self::is_sub64_int(&self.fn_ret_ty)
                                && (self.infer_expr_ty(e) != self.fn_ret_ty
                                    || self.is_untyped_int_expr(e))
                            {
                                let rty = self.fn_ret_ty.clone();
                                Some(self.emit_int_norm(val, &rty))
                            } else {
                                Some(val)
                            }
                        } else {
                            None
                        }
                    }
                    None => None,
                };
                if has_cleanups {
                    if let Some(v) = rv {
                        if ret_exp != SsaTy::Void {
                            let tmp_slot = self.new_slot(ret_exp);
                            self.emit(SsaInst::SlotStore { slot: tmp_slot, val: v });
                            self.emit_cleanups_down_to(0)?;
                            if !self.is_terminated() {
                                let reloaded = self.new_val();
                                self.emit(SsaInst::SlotLoad { dst: reloaded, slot: tmp_slot, ty: ret_exp });
                                rv = Some(reloaded);
                            }
                        } else {
                            self.emit_cleanups_down_to(0)?;
                        }
                    } else {
                        self.emit_cleanups_down_to(0)?;
                    }
                }
                if !self.is_terminated() {
                    self.terminate(Terminator::Return(rv));
                }
                Ok(())
            }

            Stmt::Expr { expr, .. } => {
                let ety = self.infer_expr_ty(expr);
                if ety.is_int128() {
                    let _ = self.lower_i128_expr(expr, matches!(ety, Ty::I128))?;
                } else {
                    let _ = self.lower_expr_scalar(expr)?;
                }
                Ok(())
            }

            Stmt::Scope { body, .. } => {
                if self.target.arch == TargetArch::Wasm32 {
                    let _ = self.lower_block(body)?;
                    return Ok(());
                }
                // Structured concurrency scope with a dynamic heap-grown handle list `[data_ptr, len, cap]`
                // (each entry is 16 bytes `[tid, env_ptr]`). Joins EVERY spawned task and frees its env
                // on normal exit AND on any early `return` / `?` / `break` / `continue`.
                let hdr = self.new_val();
                self.emit(SsaInst::Alloca { dst: hdr, bytes: 24 });
                let c0 = self.const_i64(0);
                let c1 = self.const_i64(1);
                let c2 = self.const_i64(2);
                self.emit(SsaInst::MemStoreU64 { ptr: hdr, idx: c0, val: c0 });
                self.emit(SsaInst::MemStoreU64 { ptr: hdr, idx: c1, val: c0 });
                self.emit(SsaInst::MemStoreU64 { ptr: hdr, idx: c2, val: c0 });
                let hdr_slot = self.new_slot(SsaTy::Ptr);
                self.emit(SsaInst::SlotStore { slot: hdr_slot, val: hdr });

                let sc_depth = self.push_scope();
                self.push_cleanup(CleanupItem::JoinScope { hdr_slot });
                self.spawn_scope_stack.push(hdr_slot);

                let mut res = Ok(());
                for stmt in &body.stmts {
                    if self.is_terminated() {
                        break;
                    }
                    if let Err(e) = self.lower_stmt(stmt) {
                        res = Err(e);
                        break;
                    }
                }
                if res.is_ok() && !self.is_terminated() {
                    if let Some(tail) = &body.tail {
                        if let Err(e) = self.lower_expr_scalar(tail) {
                            res = Err(e);
                        }
                    }
                }
                if res.is_ok() && !self.is_terminated() {
                    res = self.emit_cleanups_down_to(sc_depth);
                }

                self.spawn_scope_stack.pop();
                self.pop_scope();
                res
            }
            Stmt::Spawn { body, .. } => {
                if self.target.arch == TargetArch::Wasm32 || self.spawn_scope_stack.is_empty() {
                    let _ = self.lower_block(body)?;
                    return Ok(());
                }
                self.lower_parallel_spawn(body)
            }
        }
    }

    fn emit_scope_push_task(&mut self, hdr_slot: SlotId, tid: ValId, env_ptr: ValId) {
        let tid_slot = self.new_slot(SsaTy::I64);
        let env_slot = self.new_slot(SsaTy::I64);
        self.emit(SsaInst::SlotStore { slot: tid_slot, val: tid });
        self.emit(SsaInst::SlotStore { slot: env_slot, val: env_ptr });

        let hdr = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: hdr, slot: hdr_slot, ty: SsaTy::Ptr });
        let c1 = self.const_i64(1);
        let c2 = self.const_i64(2);
        let len_v = self.new_val();
        let cap_v = self.new_val();
        self.emit(SsaInst::MemLoadU64 { dst: len_v, ptr: hdr, idx: c1 });
        self.emit(SsaInst::MemLoadU64 { dst: cap_v, ptr: hdr, idx: c2 });
        let need_grow = self.new_val();
        self.emit(SsaInst::BinOp { dst: need_grow, op: SsaBinOp::Eq, lhs: len_v, rhs: cap_v });

        let grow_bb = self.new_block(false);
        let store_bb = self.new_block(false);
        self.terminate(Terminator::Branch {
            cond: need_grow,
            then_bb: grow_bb,
            then_args: Vec::new(),
            else_bb: store_bb,
            else_args: Vec::new(),
        });

        self.cur_bb = grow_bb;
        let hdr_g = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: hdr_g, slot: hdr_slot, ty: SsaTy::Ptr });
        let g0 = self.const_i64(0);
        let g1 = self.const_i64(1);
        let g2 = self.const_i64(2);
        let old_dp = self.new_val();
        let old_len = self.new_val();
        let old_cap = self.new_val();
        self.emit(SsaInst::MemLoadU64 { dst: old_dp, ptr: hdr_g, idx: g0 });
        self.emit(SsaInst::MemLoadU64 { dst: old_len, ptr: hdr_g, idx: g1 });
        self.emit(SsaInst::MemLoadU64 { dst: old_cap, ptr: hdr_g, idx: g2 });

        let old_dp_slot = self.new_slot(SsaTy::I64);
        let old_len_slot = self.new_slot(SsaTy::I64);
        let new_dp_slot = self.new_slot(SsaTy::I64);
        let new_cap_slot = self.new_slot(SsaTy::I64);
        self.emit(SsaInst::SlotStore { slot: old_dp_slot, val: old_dp });
        self.emit(SsaInst::SlotStore { slot: old_len_slot, val: old_len });

        let is_zero = self.new_val();
        self.emit(SsaInst::BinOp { dst: is_zero, op: SsaBinOp::Eq, lhs: old_cap, rhs: g0 });
        let doubled = self.new_val();
        self.emit(SsaInst::BinOp { dst: doubled, op: SsaBinOp::Mul, lhs: old_cap, rhs: g2 });
        let init_cap = self.const_i64(8);
        let new_cap = self.new_val();
        self.emit(SsaInst::Select {
            dst: new_cap,
            cond: is_zero,
            if_true: init_cap,
            if_false: doubled,
        });
        self.emit(SsaInst::SlotStore { slot: new_cap_slot, val: new_cap });

        let sixteen = self.const_i64(16);
        let new_bytes = self.new_val();
        self.emit(SsaInst::BinOp { dst: new_bytes, op: SsaBinOp::Mul, lhs: new_cap, rhs: sixteen });
        let new_dp = self.new_val();
        self.emit(SsaInst::Alloc { dst: new_dp, size: new_bytes });
        self.emit(SsaInst::SlotStore { slot: new_dp_slot, val: new_dp });

        let has_old = self.new_val();
        let old_dp_chk = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: old_dp_chk, slot: old_dp_slot, ty: SsaTy::I64 });
        let z_chk = self.const_i64(0);
        self.emit(SsaInst::BinOp { dst: has_old, op: SsaBinOp::Ne, lhs: old_dp_chk, rhs: z_chk });
        let copy_bb = self.new_block(false);
        let finish_grow_bb = self.new_block(false);
        self.terminate(Terminator::Branch {
            cond: has_old,
            then_bb: copy_bb,
            then_args: Vec::new(),
            else_bb: finish_grow_bb,
            else_args: Vec::new(),
        });

        self.cur_bb = copy_bb;
        let cp_dst = self.new_val();
        let cp_src = self.new_val();
        let cp_len = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: cp_dst, slot: new_dp_slot, ty: SsaTy::I64 });
        self.emit(SsaInst::SlotLoad { dst: cp_src, slot: old_dp_slot, ty: SsaTy::I64 });
        self.emit(SsaInst::SlotLoad { dst: cp_len, slot: old_len_slot, ty: SsaTy::I64 });
        let c16 = self.const_i64(16);
        let cp_bytes = self.new_val();
        self.emit(SsaInst::BinOp { dst: cp_bytes, op: SsaBinOp::Mul, lhs: cp_len, rhs: c16 });
        self.emit(SsaInst::MemCopy { dst_ptr: cp_dst, src_ptr: cp_src, bytes: cp_bytes });
        let cp_src_free = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: cp_src_free, slot: old_dp_slot, ty: SsaTy::I64 });
        self.emit(SsaInst::Free { ptr: cp_src_free });
        self.terminate(Terminator::Jump { target: finish_grow_bb, args: Vec::new() });

        self.cur_bb = finish_grow_bb;
        let hdr_g2 = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: hdr_g2, slot: hdr_slot, ty: SsaTy::Ptr });
        let ndp = self.new_val();
        let ncap = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: ndp, slot: new_dp_slot, ty: SsaTy::I64 });
        self.emit(SsaInst::SlotLoad { dst: ncap, slot: new_cap_slot, ty: SsaTy::I64 });
        let fg0 = self.const_i64(0);
        let fg2 = self.const_i64(2);
        self.emit(SsaInst::MemStoreU64 { ptr: hdr_g2, idx: fg0, val: ndp });
        self.emit(SsaInst::MemStoreU64 { ptr: hdr_g2, idx: fg2, val: ncap });
        self.terminate(Terminator::Jump { target: store_bb, args: Vec::new() });

        self.cur_bb = store_bb;
        let hdr_s = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: hdr_s, slot: hdr_slot, ty: SsaTy::Ptr });
        let s0 = self.const_i64(0);
        let s1 = self.const_i64(1);
        let s2 = self.const_i64(2);
        let dp_s = self.new_val();
        let len_s = self.new_val();
        self.emit(SsaInst::MemLoadU64 { dst: dp_s, ptr: hdr_s, idx: s0 });
        self.emit(SsaInst::MemLoadU64 { dst: len_s, ptr: hdr_s, idx: s1 });
        let w0 = self.new_val();
        let w1 = self.new_val();
        self.emit(SsaInst::BinOp { dst: w0, op: SsaBinOp::Mul, lhs: len_s, rhs: s2 });
        self.emit(SsaInst::BinOp { dst: w1, op: SsaBinOp::Add, lhs: w0, rhs: s1 });
        let tid_v = self.new_val();
        let env_v = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: tid_v, slot: tid_slot, ty: SsaTy::I64 });
        self.emit(SsaInst::SlotLoad { dst: env_v, slot: env_slot, ty: SsaTy::I64 });
        self.emit(SsaInst::MemStoreU64 { ptr: dp_s, idx: w0, val: tid_v });
        self.emit(SsaInst::MemStoreU64 { ptr: dp_s, idx: w1, val: env_v });
        let next_len = self.new_val();
        self.emit(SsaInst::BinOp { dst: next_len, op: SsaBinOp::Add, lhs: len_s, rhs: s1 });
        self.emit(SsaInst::MemStoreU64 { ptr: hdr_s, idx: s1, val: next_len });
    }

    pub(super) fn emit_join_scope(&mut self, hdr_slot: SlotId) {
        let hdr = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: hdr, slot: hdr_slot, ty: SsaTy::Ptr });
        let c0 = self.const_i64(0);
        let c1 = self.const_i64(1);
        let dp = self.new_val();
        let len = self.new_val();
        self.emit(SsaInst::MemLoadU64 { dst: dp, ptr: hdr, idx: c0 });
        self.emit(SsaInst::MemLoadU64 { dst: len, ptr: hdr, idx: c1 });

        let dp_slot = self.new_slot(SsaTy::I64);
        let len_slot = self.new_slot(SsaTy::I64);
        let idx_slot = self.new_slot(SsaTy::I64);
        self.emit(SsaInst::SlotStore { slot: dp_slot, val: dp });
        self.emit(SsaInst::SlotStore { slot: len_slot, val: len });
        self.emit(SsaInst::SlotStore { slot: idx_slot, val: c0 });

        let loop_hdr = self.new_block(true);
        let loop_body = self.new_block(false);
        let after_loop = self.new_block(false);
        self.terminate(Terminator::Jump { target: loop_hdr, args: Vec::new() });

        self.cur_bb = loop_hdr;
        let cur_i = self.new_val();
        let cur_n = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: cur_i, slot: idx_slot, ty: SsaTy::I64 });
        self.emit(SsaInst::SlotLoad { dst: cur_n, slot: len_slot, ty: SsaTy::I64 });
        let cmp = self.new_val();
        self.emit(SsaInst::BinOp { dst: cmp, op: SsaBinOp::Lt, lhs: cur_i, rhs: cur_n });
        self.terminate(Terminator::Branch {
            cond: cmp,
            then_bb: loop_body,
            then_args: Vec::new(),
            else_bb: after_loop,
            else_args: Vec::new(),
        });

        self.cur_bb = loop_body;
        let b_dp = self.new_val();
        let b_i = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: b_dp, slot: dp_slot, ty: SsaTy::I64 });
        self.emit(SsaInst::SlotLoad { dst: b_i, slot: idx_slot, ty: SsaTy::I64 });
        let b1 = self.const_i64(1);
        let b2 = self.const_i64(2);
        let w0 = self.new_val();
        let w1 = self.new_val();
        self.emit(SsaInst::BinOp { dst: w0, op: SsaBinOp::Mul, lhs: b_i, rhs: b2 });
        self.emit(SsaInst::BinOp { dst: w1, op: SsaBinOp::Add, lhs: w0, rhs: b1 });
        let tid = self.new_val();
        let env_p = self.new_val();
        self.emit(SsaInst::MemLoadU64 { dst: tid, ptr: b_dp, idx: w0 });
        self.emit(SsaInst::MemLoadU64 { dst: env_p, ptr: b_dp, idx: w1 });
        let env_slot = self.new_slot(SsaTy::I64);
        self.emit(SsaInst::SlotStore { slot: env_slot, val: env_p });
        self.emit(SsaInst::JoinThread { tid });

        let ep = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: ep, slot: env_slot, ty: SsaTy::I64 });
        let z0 = self.const_i64(0);
        let ep_nz = self.new_val();
        self.emit(SsaInst::BinOp { dst: ep_nz, op: SsaBinOp::Ne, lhs: ep, rhs: z0 });
        let free_env_bb = self.new_block(false);
        let next_iter_bb = self.new_block(false);
        self.terminate(Terminator::Branch {
            cond: ep_nz,
            then_bb: free_env_bb,
            then_args: Vec::new(),
            else_bb: next_iter_bb,
            else_args: Vec::new(),
        });

        self.cur_bb = free_env_bb;
        let ep_f = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: ep_f, slot: env_slot, ty: SsaTy::I64 });
        self.emit(SsaInst::Free { ptr: ep_f });
        self.terminate(Terminator::Jump { target: next_iter_bb, args: Vec::new() });

        self.cur_bb = next_iter_bb;
        let ni_cur = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: ni_cur, slot: idx_slot, ty: SsaTy::I64 });
        let one = self.const_i64(1);
        let ni_next = self.new_val();
        self.emit(SsaInst::BinOp { dst: ni_next, op: SsaBinOp::Add, lhs: ni_cur, rhs: one });
        self.emit(SsaInst::SlotStore { slot: idx_slot, val: ni_next });
        self.terminate(Terminator::Jump { target: loop_hdr, args: Vec::new() });

        self.cur_bb = after_loop;
        let final_dp = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: final_dp, slot: dp_slot, ty: SsaTy::I64 });
        let z1 = self.const_i64(0);
        let dp_nz = self.new_val();
        self.emit(SsaInst::BinOp { dst: dp_nz, op: SsaBinOp::Ne, lhs: final_dp, rhs: z1 });
        let free_dp_bb = self.new_block(false);
        let done_bb = self.new_block(false);
        self.terminate(Terminator::Branch {
            cond: dp_nz,
            then_bb: free_dp_bb,
            then_args: Vec::new(),
            else_bb: done_bb,
            else_args: Vec::new(),
        });

        self.cur_bb = free_dp_bb;
        let fdp = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: fdp, slot: dp_slot, ty: SsaTy::I64 });
        self.emit(SsaInst::Free { ptr: fdp });
        self.terminate(Terminator::Jump { target: done_bb, args: Vec::new() });

        self.cur_bb = done_bb;
        let hdr2 = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: hdr2, slot: hdr_slot, ty: SsaTy::Ptr });
        let d0 = self.const_i64(0);
        let d1 = self.const_i64(1);
        let d2 = self.const_i64(2);
        self.emit(SsaInst::MemStoreU64 { ptr: hdr2, idx: d0, val: d0 });
        self.emit(SsaInst::MemStoreU64 { ptr: hdr2, idx: d1, val: d0 });
        self.emit(SsaInst::MemStoreU64 { ptr: hdr2, idx: d2, val: d0 });
    }

    fn lower_parallel_spawn(&mut self, body: &Block) -> Result<(), String> {
        let mut free_vars = BTreeSet::new();
        let mut bound = BTreeSet::new();
        collect_free_vars_block(body, &mut bound, &mut free_vars);

        let captures: Vec<(String, VarLoc, Option<Ty>, u64)> = {
            let mut list = Vec::new();
            let mut word_off: u64 = 0;
            for name in free_vars {
                let Some(loc) = self.vars.get(&name).cloned() else {
                    continue;
                };
                let vty = self.var_tys.get(&name).cloned();
                match &loc {
                    VarLoc::Scalar(_, SsaTy::V128) => {
                        if word_off % 2 != 0 {
                            word_off += 1;
                        }
                        list.push((name, loc, vty, word_off));
                        word_off += 2;
                    }
                    VarLoc::Slice(_, _, _) | VarLoc::Int128(_, _, _) => {
                        list.push((name, loc, vty, word_off));
                        word_off += 2;
                    }
                    _ => {
                        list.push((name, loc, vty, word_off));
                        word_off += 1;
                    }
                }
            }
            list
        };
        let env_words: u64 = captures
            .last()
            .map(|(_, loc, _, off)| {
                off + match loc {
                    VarLoc::Slice(_, _, _) | VarLoc::Int128(_, _, _) | VarLoc::Scalar(_, SsaTy::V128) => 2,
                    _ => 1,
                }
            })
            .unwrap_or(0);

        let spawn_id = *self.next_spawn_id;
        *self.next_spawn_id += 1;
        let worker_name = format!("__flint_spawn_{spawn_id}");

        // 1. Outline worker function `fn __flint_spawn_<id>(env_ptr: Ptr) -> I64`
        let worker_fn = {
            let mut w = FnBuilder {
                checked: self.checked,
                fn_sigs: self.fn_sigs,
                rodata_strs: self.rodata_strs,
                extra_fns: self.extra_fns,
                next_spawn_id: self.next_spawn_id,
                spawn_scope_stack: Vec::new(),
                is_spawn_worker: true,
                target: self.target,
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
                next_check_id: self.next_check_id,
                vars: BTreeMap::new(),
                var_tys: BTreeMap::new(),
                fn_ret_ty: Ty::Void,
                faults: self.faults,
                cur_span_start: body.span.start as u32,
                cur_let_name: None,
                slot_names: Vec::new(),
                val_hints: BTreeMap::new(),
                val_spans: BTreeMap::new(),
            };
            let entry = w.new_block(false);
            w.cur_bb = entry;
            let env_v = w.new_val();
            w.params.push(("__env".to_string(), SsaTy::Ptr));
            w.blocks[0].params.push((env_v, SsaTy::Ptr));

            for (name, loc, vty, word_off) in &captures {
                if let Some(t) = vty {
                    w.var_tys.insert(name.clone(), t.clone());
                }
                match loc {
                    VarLoc::Scalar(_, SsaTy::F64) => {
                        let idx = w.const_i64(*word_off);
                        let v = w.new_val();
                        w.emit(SsaInst::MemLoadF64 { dst: v, ptr: env_v, idx });
                        let s = w.new_slot(SsaTy::F64);
                        w.emit(SsaInst::SlotStore { slot: s, val: v });
                        w.vars.insert(name.clone(), VarLoc::Scalar(s, SsaTy::F64));
                    }
                    VarLoc::Scalar(_, SsaTy::F32) => {
                        let idx = w.const_i64(*word_off * 2);
                        let v = w.new_val();
                        w.emit(SsaInst::MemLoadF32 { dst: v, ptr: env_v, idx });
                        let s = w.new_slot(SsaTy::F32);
                        w.emit(SsaInst::SlotStore { slot: s, val: v });
                        w.vars.insert(name.clone(), VarLoc::Scalar(s, SsaTy::F32));
                    }
                    VarLoc::Scalar(_, SsaTy::V128) => {
                        let idx = w.const_i64(*word_off * 8);
                        let v = w.new_val();
                        w.emit(SsaInst::VecLoad { dst: v, kind: VecKind::U8x16, ptr: env_v, idx });
                        let s = w.new_slot(SsaTy::V128);
                        w.emit(SsaInst::SlotStore { slot: s, val: v });
                        w.vars.insert(name.clone(), VarLoc::Scalar(s, SsaTy::V128));
                    }
                    VarLoc::Scalar(_, sty) => {
                        let idx = w.const_i64(*word_off);
                        let v = w.new_val();
                        w.emit(SsaInst::MemLoadU64 { dst: v, ptr: env_v, idx });
                        let s = w.new_slot(*sty);
                        w.emit(SsaInst::SlotStore { slot: s, val: v });
                        w.vars.insert(name.clone(), VarLoc::Scalar(s, *sty));
                    }
                    VarLoc::Int128(_, _, is_signed) => {
                        let i0 = w.const_i64(*word_off);
                        let i1 = w.const_i64(*word_off + 1);
                        let lv = w.new_val();
                        let hv = w.new_val();
                        w.emit(SsaInst::MemLoadU64 { dst: lv, ptr: env_v, idx: i0 });
                        w.emit(SsaInst::MemLoadU64 { dst: hv, ptr: env_v, idx: i1 });
                        let ls = w.new_slot(SsaTy::I64);
                        let hs = w.new_slot(SsaTy::I64);
                        w.emit(SsaInst::SlotStore { slot: ls, val: lv });
                        w.emit(SsaInst::SlotStore { slot: hs, val: hv });
                        w.vars.insert(name.clone(), VarLoc::Int128(ls, hs, *is_signed));
                    }
                    VarLoc::Slice(_, _, elem_ty) => {
                        let i0 = w.const_i64(*word_off);
                        let i1 = w.const_i64(*word_off + 1);
                        let pv = w.new_val();
                        let lv = w.new_val();
                        w.emit(SsaInst::MemLoadU64 { dst: pv, ptr: env_v, idx: i0 });
                        w.emit(SsaInst::MemLoadU64 { dst: lv, ptr: env_v, idx: i1 });
                        let ps = w.new_slot(SsaTy::Ptr);
                        let ls = w.new_slot(SsaTy::I64);
                        w.emit(SsaInst::SlotStore { slot: ps, val: pv });
                        w.emit(SsaInst::SlotStore { slot: ls, val: lv });
                        w.vars.insert(name.clone(), VarLoc::Slice(ps, ls, elem_ty.clone()));
                    }
                    VarLoc::ArrayPtr(_, elem_ty) => {
                        let idx = w.const_i64(*word_off);
                        let pv = w.new_val();
                        w.emit(SsaInst::MemLoadU64 { dst: pv, ptr: env_v, idx });
                        let ps = w.new_slot(SsaTy::Ptr);
                        w.emit(SsaInst::SlotStore { slot: ps, val: pv });
                        w.vars.insert(name.clone(), VarLoc::ArrayPtr(ps, elem_ty.clone()));
                    }
                    VarLoc::Buf(_, elem_ty) => {
                        let idx = w.const_i64(*word_off);
                        let hv = w.new_val();
                        w.emit(SsaInst::MemLoadU64 { dst: hv, ptr: env_v, idx });
                        let hs = w.new_slot(SsaTy::I64);
                        w.emit(SsaInst::SlotStore { slot: hs, val: hv });
                        w.vars.insert(name.clone(), VarLoc::Buf(hs, elem_ty.clone()));
                    }
                    VarLoc::Box(_, inner_ty) => {
                        let idx = w.const_i64(*word_off);
                        let bv = w.new_val();
                        w.emit(SsaInst::MemLoadU64 { dst: bv, ptr: env_v, idx });
                        let bs = w.new_slot(SsaTy::I64);
                        w.emit(SsaInst::SlotStore { slot: bs, val: bv });
                        w.vars.insert(name.clone(), VarLoc::Box(bs, inner_ty.clone()));
                    }
                    VarLoc::StructPtr(sname, _) => {
                        let idx = w.const_i64(*word_off);
                        let pv = w.new_val();
                        w.emit(SsaInst::MemLoadU64 { dst: pv, ptr: env_v, idx });
                        let ps = w.new_slot(SsaTy::Ptr);
                        w.emit(SsaInst::SlotStore { slot: ps, val: pv });
                        w.vars.insert(name.clone(), VarLoc::StructPtr(sname.clone(), ps));
                    }
                    VarLoc::EnumPtr(ename, _) => {
                        let idx = w.const_i64(*word_off);
                        let pv = w.new_val();
                        w.emit(SsaInst::MemLoadU64 { dst: pv, ptr: env_v, idx });
                        let ps = w.new_slot(SsaTy::Ptr);
                        w.emit(SsaInst::SlotStore { slot: ps, val: pv });
                        w.vars.insert(name.clone(), VarLoc::EnumPtr(ename.clone(), ps));
                    }
                    VarLoc::InoutScalar(_, sty) => {
                        let idx = w.const_i64(*word_off);
                        let pv = w.new_val();
                        w.emit(SsaInst::MemLoadU64 { dst: pv, ptr: env_v, idx });
                        let ps = w.new_slot(SsaTy::Ptr);
                        w.emit(SsaInst::SlotStore { slot: ps, val: pv });
                        w.vars.insert(name.clone(), VarLoc::InoutScalar(ps, *sty));
                    }
                    VarLoc::InoutInt128(_, is_s) => {
                        let idx = w.const_i64(*word_off);
                        let pv = w.new_val();
                        w.emit(SsaInst::MemLoadU64 { dst: pv, ptr: env_v, idx });
                        let ps = w.new_slot(SsaTy::Ptr);
                        w.emit(SsaInst::SlotStore { slot: ps, val: pv });
                        w.vars.insert(name.clone(), VarLoc::InoutInt128(ps, *is_s));
                    }
                    VarLoc::InoutSlice(_, et) => {
                        let idx = w.const_i64(*word_off);
                        let pv = w.new_val();
                        w.emit(SsaInst::MemLoadU64 { dst: pv, ptr: env_v, idx });
                        let ps = w.new_slot(SsaTy::Ptr);
                        w.emit(SsaInst::SlotStore { slot: ps, val: pv });
                        w.vars.insert(name.clone(), VarLoc::InoutSlice(ps, et.clone()));
                    }
                    VarLoc::InoutBox(_, it) => {
                        let idx = w.const_i64(*word_off);
                        let pv = w.new_val();
                        w.emit(SsaInst::MemLoadU64 { dst: pv, ptr: env_v, idx });
                        let ps = w.new_slot(SsaTy::Ptr);
                        w.emit(SsaInst::SlotStore { slot: ps, val: pv });
                        w.vars.insert(name.clone(), VarLoc::InoutBox(ps, it.clone()));
                    }
                }
            }

            let _ = w.lower_block(body)?;
            if !w.is_terminated() {
                w.emit_cleanups_down_to(0)?;
            }
            if !w.is_terminated() {
                let z = w.const_i64(0);
                w.terminate(Terminator::Return(Some(z)));
            }
            self.next_check_id = w.next_check_id;
            SsaFn {
                name: worker_name.clone(),
                export_name: None,
                params: w.params,
                ret: SsaTy::I64,
                slots: w.slots,
                inline_hint: InlineHint::Never,
                c_abi: None,
                blocks: w.blocks,
                next_val: w.next_val,
            }
        };
        self.extra_fns.push(worker_fn);

        // 2. Allocate & pack heap env struct in parent
        let env_ptr = if env_words > 0 {
            let sz = self.const_i64(env_words * 8);
            let p = self.new_val();
            self.emit(SsaInst::Alloc { dst: p, size: sz });
            for (_, loc, _, word_off) in &captures {
                match loc {
                    VarLoc::Scalar(slot, SsaTy::F64) => {
                        let v = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: v, slot: *slot, ty: SsaTy::F64 });
                        let idx = self.const_i64(*word_off);
                        self.emit(SsaInst::MemStoreF64 { ptr: p, idx, val: v });
                    }
                    VarLoc::Scalar(slot, SsaTy::F32) => {
                        let v = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: v, slot: *slot, ty: SsaTy::F32 });
                        let idx = self.const_i64(*word_off * 2);
                        self.emit(SsaInst::MemStoreF32 { ptr: p, idx, val: v });
                    }
                    VarLoc::Scalar(slot, SsaTy::V128) => {
                        let v = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: v, slot: *slot, ty: SsaTy::V128 });
                        let idx = self.const_i64(*word_off * 8);
                        self.emit(SsaInst::VecStore { kind: VecKind::U8x16, ptr: p, idx, val: v });
                    }
                    VarLoc::Scalar(slot, sty) => {
                        let v = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: v, slot: *slot, ty: *sty });
                        let idx = self.const_i64(*word_off);
                        self.emit(SsaInst::MemStoreU64 { ptr: p, idx, val: v });
                    }
                    VarLoc::Int128(ls, hs, _) => {
                        let lv = self.new_val();
                        let hv = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: lv, slot: *ls, ty: SsaTy::I64 });
                        self.emit(SsaInst::SlotLoad { dst: hv, slot: *hs, ty: SsaTy::I64 });
                        let i0 = self.const_i64(*word_off);
                        let i1 = self.const_i64(*word_off + 1);
                        self.emit(SsaInst::MemStoreU64 { ptr: p, idx: i0, val: lv });
                        self.emit(SsaInst::MemStoreU64 { ptr: p, idx: i1, val: hv });
                    }
                    VarLoc::Slice(ps, ls, _) => {
                        let pv = self.new_val();
                        let lv = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: pv, slot: *ps, ty: SsaTy::Ptr });
                        self.emit(SsaInst::SlotLoad { dst: lv, slot: *ls, ty: SsaTy::I64 });
                        let i0 = self.const_i64(*word_off);
                        let i1 = self.const_i64(*word_off + 1);
                        self.emit(SsaInst::MemStoreU64 { ptr: p, idx: i0, val: pv });
                        self.emit(SsaInst::MemStoreU64 { ptr: p, idx: i1, val: lv });
                    }
                    VarLoc::ArrayPtr(ps, _)
                    | VarLoc::StructPtr(_, ps)
                    | VarLoc::EnumPtr(_, ps)
                    | VarLoc::InoutScalar(ps, _)
                    | VarLoc::InoutInt128(ps, _)
                    | VarLoc::InoutSlice(ps, _)
                    | VarLoc::InoutBox(ps, _) => {
                        let pv = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: pv, slot: *ps, ty: SsaTy::Ptr });
                        let idx = self.const_i64(*word_off);
                        self.emit(SsaInst::MemStoreU64 { ptr: p, idx, val: pv });
                    }
                    VarLoc::Buf(hs, _) | VarLoc::Box(hs, _) => {
                        let hv = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: hv, slot: *hs, ty: SsaTy::I64 });
                        let idx = self.const_i64(*word_off);
                        self.emit(SsaInst::MemStoreU64 { ptr: p, idx, val: hv });
                    }
                }
            }
            p
        } else {
            self.const_i64(0)
        };

        // 3. Launch pthread and record `(tid, env_ptr)` in active scope list
        let env_save = self.new_slot(SsaTy::I64);
        self.emit(SsaInst::SlotStore { slot: env_save, val: env_ptr });
        let tid = self.new_val();
        self.emit(SsaInst::SpawnThread { dst_tid: tid, callee: worker_name, env_ptr });
        let env_reloaded = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: env_reloaded, slot: env_save, ty: SsaTy::I64 });
        let hdr_slot = *self.spawn_scope_stack.last().unwrap();
        self.emit_scope_push_task(hdr_slot, tid, env_reloaded);
        Ok(())
    }

    pub(super) fn is_untyped_int_expr(&self, expr: &Expr) -> bool {
        is_untyped_int_expr(expr)
    }

    pub(super) fn binop_int_ty(&self, op: BinOp, lhs: &Expr, rhs: &Expr, lt: &Ty, rt: &Ty) -> Ty {
        binary_int_ty(op, lhs, rhs, lt, rt)
    }

    /// Return `true` if `expr` gives an untyped integer on every path (`if c { 1 } else { -1 }`).
    fn is_untyped_int_tail(&self, expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::Block(b) => b.tail.as_deref().is_some_and(|t| self.is_untyped_int_tail(t)),
            ExprKind::If { then_blk, else_blk: Some(eb), .. } => {
                then_blk.tail.as_deref().is_some_and(|t| self.is_untyped_int_tail(t))
                    && eb.tail.as_deref().is_some_and(|t| self.is_untyped_int_tail(t))
            }
            ExprKind::Match { arms, .. } => {
                !arms.is_empty() && arms.iter().all(|a| self.is_untyped_int_tail(&a.body))
            }
            _ => is_untyped_int_expr(expr),
        }
    }

    fn collect_pat_tys(&self, pat: &MatchPat, scr_ty: &Ty, out: &mut BTreeMap<String, Ty>) {
        match pat {
            MatchPat::Bind(name, _) => {
                out.insert(name.clone(), scr_ty.clone());
            }
            MatchPat::Variant { variant, binds, .. } => {
                if let Ty::Enum(ename) = scr_ty {
                    if let Some(einfo) = self.checked.enums.get(ename) {
                        if let Some((_, ptys, _)) = einfo.variants.iter().find(|(n, _, _)| n == variant) {
                            for (bp, pty) in binds.iter().zip(ptys.iter()) {
                                self.collect_pat_tys(bp, pty, out);
                            }
                        }
                    }
                }
            }
            MatchPat::Tuple(binds, _) => {
                if let Ty::Tuple(etys) = scr_ty {
                    for (bp, ety) in binds.iter().zip(etys.iter()) {
                        self.collect_pat_tys(bp, ety, out);
                    }
                }
            }
            _ => {}
        }
    }

    pub(super) fn infer_expr_ty(&self, expr: &Expr) -> Ty {
        match &expr.kind {
            ExprKind::Int(v) => {
                if *v > u64::MAX as u128 {
                    Ty::IntLit128(*v)
                } else {
                    Ty::U64
                }
            }
            ExprKind::Float(_, Some(true)) => Ty::F32,
            ExprKind::Float(_, Some(false)) => Ty::F64,
            ExprKind::Float(_, None) => Ty::FloatLit,
            ExprKind::Byte(_) => Ty::U8,
            ExprKind::Bool(_) => Ty::Bool,
            ExprKind::Str(_) => Ty::Str,
            ExprKind::Embed { .. } => Ty::SliceU8,
            ExprKind::StructLit { name, .. } => Ty::Struct(name.clone()),
            ExprKind::EnumLit { enum_name, .. } => Ty::Enum(enum_name.clone()),
            ExprKind::ArrayLit(elems) => {
                let mut et = elems
                    .first()
                    .map(|e| self.infer_expr_ty(e))
                    .unwrap_or(Ty::U64);
                let mut untyped = elems.first().is_some_and(|e| self.is_untyped_int_tail(e));
                for el in elems.iter().skip(1) {
                    let t = self.infer_expr_ty(el);
                    if untyped && et == Ty::I64 && t.is_int() {
                        // `[-1, x]`: a typed element decides; `[-1, 2]` stays `i64`.
                        if !self.is_untyped_int_tail(el) {
                            untyped = false;
                            et = t;
                        } else if t.is_int128() {
                            et = t;
                        }
                    } else if (et == Ty::U64 && !matches!(t, Ty::U64 | Ty::Void | Ty::Error) && t.is_int())
                        || (et == Ty::FloatLit && matches!(t, Ty::F32 | Ty::F64))
                    {
                        et = t;
                    }
                }
                if et == Ty::FloatLit {
                    et = Ty::F64;
                } else if matches!(et, Ty::IntLit128(_)) {
                    et = Ty::U128;
                }
                Ty::Array(Box::new(et), elems.len())
            }
            ExprKind::ArrayRepeat { val, len } => {
                let mut et = self.infer_expr_ty(val);
                if et == Ty::FloatLit {
                    et = Ty::F64;
                } else if matches!(et, Ty::IntLit128(_)) {
                    et = Ty::U128;
                }
                Ty::Array(Box::new(et), *len)
            }
            ExprKind::Block(blk) => blk
                .tail
                .as_ref()
                .map(|t| self.infer_expr_ty(t))
                .unwrap_or(Ty::Void),
            ExprKind::If { then_blk, else_blk, .. } => {
                let tt = then_blk.tail.as_ref().map(|t| self.infer_expr_ty(t));
                let et = else_blk
                    .as_ref()
                    .and_then(|eb| eb.tail.as_ref().map(|t| self.infer_expr_ty(t)));
                let t_untyped = then_blk
                    .tail
                    .as_ref()
                    .is_some_and(|t| self.is_untyped_int_tail(t));
                match (tt, et) {
                    (Some(a), Some(b)) => {
                        let tails = (then_blk.tail.as_deref(), else_blk.as_ref().and_then(|eb| eb.tail.as_deref()));
                        if let (Some(te), Some(ee)) = tails {
                            if let Some(t) = common_int_ty(&[(te, &a), (ee, &b)]) {
                                return t;
                            }
                        }
                        if (matches!(a, Ty::Void | Ty::FloatLit) && !matches!(b, Ty::Void))
                            || (t_untyped && b.is_int())
                        {
                            b
                        } else {
                            a
                        }
                    }
                    (Some(a), None) => a,
                    (None, Some(b)) => b,
                    (None, None) => Ty::Void,
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                let scr_ty = self.infer_expr_ty(scrutinee);
                let mut fallback = Ty::Void;
                let mut int_arms = Vec::new();
                for arm in arms {
                    let mut pbinds = BTreeMap::new();
                    self.collect_pat_tys(&arm.pat, &scr_ty, &mut pbinds);
                    let tail_expr = match &arm.body.kind {
                        ExprKind::Block(blk) => blk.tail.as_deref(),
                        _ => Some(&arm.body),
                    };
                    let t = if let Some(Expr { kind: ExprKind::Var(bn), .. }) = tail_expr {
                        pbinds.get(bn).cloned().unwrap_or_else(|| self.infer_expr_ty(&arm.body))
                    } else {
                        self.infer_expr_ty(&arm.body)
                    };
                    if t != Ty::Void {
                        if t.is_int() && !t.is_int128() {
                            int_arms.push((&arm.body, t));
                            continue;
                        }
                        if !self.is_untyped_int_tail(&arm.body) {
                            return t;
                        }
                        if fallback == Ty::Void || (fallback == Ty::U64 && t != Ty::U64) {
                            fallback = t;
                        }
                    }
                }
                let int_arms: Vec<(&Expr, &Ty)> = int_arms.iter().map(|(e, t)| (*e, t)).collect();
                match common_int_ty(&int_arms) {
                    Some(t) if fallback == Ty::Void => t,
                    _ => fallback,
                }
            }
            ExprKind::Var(n) => {
                if let Some(t) = self.var_tys.get(n) {
                    return t.clone();
                }
                match self.vars.get(n) {
                    Some(VarLoc::Scalar(_, SsaTy::F32)) => Ty::F32,
                    Some(VarLoc::Scalar(_, SsaTy::F64)) => Ty::F64,
                    Some(VarLoc::Scalar(_, SsaTy::V128)) => Ty::U8x16,
                    Some(VarLoc::Int128(_, _, true)) => Ty::I128,
                    Some(VarLoc::Int128(_, _, false)) => Ty::U128,
                    Some(VarLoc::StructPtr(sn, _)) => Ty::Struct(sn.clone()),
                    Some(VarLoc::EnumPtr(en, _)) => Ty::Enum(en.clone()),
                    Some(VarLoc::Buf(_, et)) => Ty::Buf(Box::new(et.clone())),
                    Some(VarLoc::Box(_, inner)) => Ty::Box(Box::new(inner.clone())),
                    Some(VarLoc::Slice(_, _, Ty::U8)) | Some(VarLoc::InoutSlice(_, Ty::U8)) => {
                        Ty::SliceU8
                    }
                    Some(VarLoc::Slice(_, _, et)) | Some(VarLoc::InoutSlice(_, et)) => {
                        Ty::Slice(Box::new(et.clone()))
                    }
                    Some(VarLoc::ArrayPtr(_, et)) => Ty::Array(Box::new(et.clone()), 0),
                    None => {
                        if let Some((t, _)) = self.checked.consts.get(n) {
                            return t.clone();
                        }
                        let resolved = self.resolve_path_callee(n);
                        if let Some(sig) = self.checked.fns.get(&resolved) {
                            let ps = sig.params.iter().map(|(_, _, t)| t.clone()).collect();
                            return Ty::FnPtr(Some((ps, Box::new(sig.ret.clone()))));
                        }
                        Ty::U64
                    }
                    _ => Ty::U64,
                }
            }
            ExprKind::Neg(inner) => match &inner.kind {
                ExprKind::Int(v) if *v > (1u128 << 63) => Ty::I128,
                _ if is_negative_untyped_int(expr) => Ty::I64,
                _ if is_untyped_int_expr(expr) => Ty::U64,
                _ => self.infer_expr_ty(inner),
            },
            ExprKind::Not(inner) => {
                let it = self.infer_expr_ty(inner);
                if it.is_int128() {
                    if it == Ty::I128 { Ty::I128 } else { Ty::U128 }
                } else if it.is_int() {
                    it
                } else {
                    Ty::Bool
                }
            }
            ExprKind::Deref(inner) => match self.infer_expr_ty(inner) {
                Ty::Box(t) => *t,
                _ => Ty::U64,
            },
            ExprKind::Try(inner) => {
                if let Ty::Enum(en) = self.infer_expr_ty(inner) {
                    if let Some((_, args)) = self.checked.enum_origins.get(&en) {
                        if let Some(t) = args.first() {
                            return t.clone();
                        }
                    }
                }
                Ty::U64
            }
            ExprKind::SliceRange { base, .. } => {
                let et = self.infer_slice_elem_ty(base);
                if et == Ty::U8 { Ty::SliceU8 } else { Ty::Slice(Box::new(et)) }
            }
            ExprKind::Cast { ty, .. } => resolve_type_expr_ssa(ty, self.checked).unwrap_or_else(|| resolve_elem_ty(ty)),
            ExprKind::Binary { op, lhs, rhs } => {
                if matches!(op, BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::And | BinOp::Or) {
                    return Ty::Bool;
                }
                let lt = self.infer_expr_ty(lhs);
                let rt = self.infer_expr_ty(rhs);
                if matches!(op, BinOp::Shl | BinOp::Shr) {
                    if matches!(lt, Ty::I128 | Ty::U128) {
                        return lt;
                    }
                    if *op == BinOp::Shl {
                        if let (ExprKind::Int(_), ExprKind::Int(s)) = (&lhs.kind, &rhs.kind) {
                            if *s >= 64 {
                                return Ty::U128;
                            }
                        }
                    }
                    if lt.is_int128() {
                        return Ty::U128;
                    }
                } else if lt == Ty::I128 || rt == Ty::I128 {
                    return Ty::I128;
                } else if lt.is_int128() || rt.is_int128() {
                    return Ty::U128;
                }
                if lt == Ty::F32 || rt == Ty::F32 {
                    Ty::F32
                } else if lt == Ty::F64 || rt == Ty::F64 {
                    Ty::F64
                } else if lt == Ty::FloatLit || rt == Ty::FloatLit {
                    Ty::FloatLit
                } else if let Some(v) = untyped_int_value(expr) {
                    if v < 0 { Ty::I64 } else { Ty::U64 }
                } else {
                    self.binop_int_ty(*op, lhs, rhs, &lt, &rt)
                }
            }
            ExprKind::Index { base, .. } => self.infer_slice_elem_ty(base),
            ExprKind::Field { base, field } => {
                if let Ty::Struct(sname) = self.infer_expr_ty(base) {
                    if let Some(sinfo) = self.checked.structs.get(&sname) {
                        if let Some((_, fty, _)) = sinfo.fields.iter().find(|(n, _, _)| n == field) {
                            return fty.clone();
                        }
                    }
                }
                if field == "len" || field == "cap" {
                    return Ty::Usize;
                }
                Ty::U64
            }
            ExprKind::MethodCall { receiver, method, .. } => {
                if let ExprKind::Var(ns) = &receiver.kind {
                    if ns == "Fs" && method == "mmap" {
                        return Ty::SliceU8;
                    }
                    if ns == "Args" && method == "file_path" {
                        return Ty::Str;
                    }
                }
                if let Ty::Box(inner) = self.infer_expr_ty(receiver) {
                    if matches!(method.as_str(), "get" | "as_ref" | "unbox") {
                        return *inner;
                    }
                    return Ty::Void;
                }
                if let Some(mangled) = self.resolve_method_callee(receiver, method) {
                    if let Some(sig) = self.checked.fns.get(&mangled) {
                        return sig.ret.clone();
                    }
                }
                match method.as_str() {
                "as_bytes" => Ty::SliceU8,
                "as_slice" | "slice" => {
                    let et = self.infer_slice_elem_ty(receiver);
                    if et == Ty::U8 { Ty::SliceU8 } else { Ty::Slice(Box::new(et)) }
                }
                "wrapping_add" | "wrapping_sub" | "wrapping_mul" | "saturating_add" | "saturating_sub" => {
                    self.infer_expr_ty(receiver)
                }
                "eq" => Ty::U8x16Mask,
                "count" | "popcount" | "count_eq" | "trailing_zeros" => Ty::Usize,
                "eq_mask" | "movemask" => Ty::U64,
                "any_nonzero" | "is_x86_64" | "is_arm64" | "is_wasm32" | "has_avx2" | "has_avx512" => Ty::Bool,
                "simd_bits" => Ty::Usize,
                "call1_f64" | "call2_f64" | "read_f64" => Ty::F64,
                "read_f32" => Ty::F32,
                "read_i8" => Ty::I8,
                "read_u8" => Ty::U8,
                "read_i16" => Ty::I16,
                "read_u16" => Ty::U16,
                "read_i32" => Ty::I32,
                "read_u32" | "load_u32_le" => Ty::U32,
                "read_i64" => Ty::I64,
                "read_u64" | "load_u64_le" => Ty::U64,
                "add" | "sub" | "mul" | "div" | "min" | "max" | "fma" | "avg" | "or" | "and" | "xor"
                | "swizzle" | "alignr" | "shr_s"
                | "floor" | "ceil" | "round" | "trunc" | "abs" | "sqrt" => self.infer_expr_ty(receiver),
                "pack_u8_sat" => Ty::U8x16,
                "load" | "load_acquire" | "fetch_add" | "fetch_sub" | "swap" => {
                    match self.infer_expr_ty(receiver) {
                        Ty::AtomicU32 => Ty::U32,
                        Ty::AtomicBool => Ty::Bool,
                        _ => Ty::U64,
                    }
                }
                "compare_exchange" => Ty::Bool,
                "hsum" => match self.infer_expr_ty(receiver) {
                    Ty::F64x2 | Ty::F64x4 | Ty::F64x8 => Ty::F64,
                    _ => Ty::F32,
                },
                "pop" => {
                    let et = self.infer_slice_elem_ty(receiver);
                    if ty_is_linear_checked(self.checked, &et) {
                        self.find_option_enum_name(&et)
                            .map(Ty::Enum)
                            .unwrap_or(et)
                    } else {
                        et
                    }
                }
                "pop_opt" | "pop_move" => {
                    let et = self.infer_slice_elem_ty(receiver);
                    self.find_option_enum_name(&et)
                        .map(Ty::Enum)
                        .unwrap_or(et)
                }
                _ => Ty::U64,
            }
            }
            ExprKind::Call { callee, type_args, args } => match callee.as_str() {
                "fmt" | "fmt_ln" => Ty::Void,
                "eq" => Ty::Bool,
                "cmp_ord" => Ty::I32,
                "fast_hash_of" | "hash_of" | "sip_hash_of" => Ty::U64,
                "Box::new" => {
                    let inner = type_args
                        .first()
                        .and_then(|te| resolve_type_expr_ssa(te, self.checked))
                        .unwrap_or_else(|| args.first().map(|a| self.infer_expr_ty(&a.expr)).unwrap_or(Ty::U64));
                    Ty::Box(Box::new(inner))
                }
                "Buf::new" | "Buf::with_cap" | "Buf::zeros" => {
                    let et = type_args
                        .first()
                        .and_then(|te| resolve_type_expr_ssa(te, self.checked))
                        .unwrap_or(Ty::U8);
                    Ty::Buf(Box::new(et))
                }
                "u8xN::lanes" | "f32xN::lanes" | "f64xN::lanes" | "trailing_zeros" => Ty::Usize,
                "u8x16::splat" | "u8x16::load" | "u8x16::swizzle" | "u8x16::alignr" => Ty::U8x16,
                "i16x8::splat" | "i16x8::load" => Ty::I16x8,
                "AtomicU32::new" => Ty::AtomicU32,
                "AtomicU64::new" => Ty::AtomicU64,
                "AtomicBool::new" => Ty::AtomicBool,
                "u8x32::splat" | "u8x32::load" => Ty::U8x32,
                "u8x64::splat" | "u8x64::load" => Ty::U8x64,
                "u8xN::splat" | "u8xN::load" => match self.target.simd {
                    SimdWidth::W128 => Ty::U8x16,
                    SimdWidth::W256 => Ty::U8x32,
                    SimdWidth::W512 => Ty::U8x64,
                },
                "f32x4::splat" | "f32x4::load" => Ty::F32x4,
                "f32x8::splat" | "f32x8::load" => Ty::F32x8,
                "f32x16::splat" | "f32x16::load" => Ty::F32x16,
                "f32xN::splat" | "f32xN::load" => match self.target.simd {
                    SimdWidth::W128 => Ty::F32x4,
                    SimdWidth::W256 => Ty::F32x8,
                    SimdWidth::W512 => Ty::F32x16,
                },
                "f64x2::splat" | "f64x2::load" => Ty::F64x2,
                "f64x4::splat" | "f64x4::load" => Ty::F64x4,
                "f64x8::splat" | "f64x8::load" => Ty::F64x8,
                "f64xN::splat" | "f64xN::load" => match self.target.simd {
                    SimdWidth::W128 => Ty::F64x2,
                    SimdWidth::W256 => Ty::F64x4,
                    SimdWidth::W512 => Ty::F64x8,
                },
                "f32_from_bits" => Ty::F32,
                "f64_from_bits" => Ty::F64,
                "f32_to_bits" | "f64_to_bits" => Ty::U64,
                "sqrt" | "abs" | "floor" | "ceil" | "round" | "trunc" => args
                    .first()
                    .map(|a| self.infer_expr_ty(&a.expr))
                    .unwrap_or(Ty::F64),
                "fma" => {
                    for a in args {
                        let t = self.infer_expr_ty(&a.expr);
                        if t == Ty::F32 {
                            return Ty::F32;
                        }
                    }
                    Ty::F64
                }
                "__mem_load_u8" => Ty::U8,
                "__mem_load_u32" => Ty::U32,
                "wrapping_add" | "wrapping_sub" | "wrapping_mul" | "saturating_add" | "saturating_sub" => {
                    args.first().map(|a| self.infer_expr_ty(&a.expr)).unwrap_or(Ty::U64)
                }
                "min" | "max" => {
                    let mut f: Option<Ty> = None;
                    let mut i128_t: Option<Ty> = None;
                    for a in args {
                        let t = self.infer_expr_ty(&a.expr);
                        if t == Ty::F32 {
                            return Ty::F32;
                        }
                        if t == Ty::F64 {
                            f = Some(Ty::F64);
                        } else if t == Ty::FloatLit && f.is_none() {
                            f = Some(Ty::FloatLit);
                        } else if t == Ty::I128 {
                            i128_t = Some(Ty::I128);
                        } else if matches!(t, Ty::U128 | Ty::IntLit128(_)) && i128_t.is_none() {
                            i128_t = Some(Ty::U128);
                        }
                    }
                    if let Some(t) = f.or(i128_t) {
                        return t;
                    }
                    if args.len() == 2 {
                        let ta = self.infer_expr_ty(&args[0].expr);
                        let tb = self.infer_expr_ty(&args[1].expr);
                        return common_int_ty(&[(&args[0].expr, &ta), (&args[1].expr, &tb)]).unwrap_or(Ty::U64);
                    }
                    Ty::U64
                }
                "select" => {
                    if args.len() == 3 {
                        let ta = self.infer_expr_ty(&args[1].expr);
                        let tb = self.infer_expr_ty(&args[2].expr);
                        if ta == Ty::F32 || tb == Ty::F32 {
                            return Ty::F32;
                        }
                        if ta == Ty::F64 || tb == Ty::F64 {
                            return Ty::F64;
                        }
                        if ta == Ty::FloatLit || tb == Ty::FloatLit {
                            return Ty::FloatLit;
                        }
                        if ta == Ty::I128 || tb == Ty::I128 {
                            return Ty::I128;
                        }
                        if ta.is_int128() || tb.is_int128() {
                            return Ty::U128;
                        }
                        if ta == Ty::Bool && tb == Ty::Bool {
                            return Ty::Bool;
                        }
                        return common_int_ty(&[(&args[1].expr, &ta), (&args[2].expr, &tb)]).unwrap_or(Ty::U64);
                    }
                    Ty::U64
                }
                other => {
                    if let Some(et) = buf_ctor_elem_ty(other, self.checked) {
                        return Ty::Buf(Box::new(et));
                    }
                    if let Some(Ty::FnPtr(Some((_, ret_ty)))) = self.var_tys.get(other) {
                        return (**ret_ty).clone();
                    }
                    if let Some((head, _)) = other.rsplit_once("::") {
                        if self.checked.enums.contains_key(head) {
                            return Ty::Enum(head.to_string());
                        }
                    }
                    let resolved = self.resolve_path_callee(other);
                    self.checked
                        .fns
                        .get(&resolved)
                        .map(|sig| sig.ret.clone())
                        .unwrap_or(Ty::U64)
                }
            },
            _ => Ty::U64,
        }
    }
}

/// The variable that holds the place `e`.
fn place_root(e: &Expr) -> Option<&str> {
    match &e.kind {
        ExprKind::Var(n) => Some(n),
        ExprKind::Field { base, .. } | ExprKind::Index { base, .. } | ExprKind::SliceRange { base, .. } => {
            place_root(base)
        }
        ExprKind::Deref(inner) => place_root(inner),
        ExprKind::MethodCall { receiver, .. } => place_root(receiver),
        _ => None,
    }
}

/// A variable, field or element, with an index that has no side effects.
fn is_plain_place(e: &Expr) -> bool {
    fn plain_index(e: &Expr) -> bool {
        match &e.kind {
            ExprKind::Int(..) => true,
            ExprKind::Binary { lhs, rhs, .. } => plain_index(lhs) && plain_index(rhs),
            ExprKind::Cast { expr, .. } => plain_index(expr),
            _ => is_plain_place(e),
        }
    }
    match &e.kind {
        ExprKind::Var(_) => true,
        ExprKind::Field { base, .. } => is_plain_place(base),
        ExprKind::Index { base, index } => is_plain_place(base) && plain_index(index),
        _ => false,
    }
}

fn collect_pat_binds(pat: &MatchPat, bound: &mut BTreeSet<String>) {
    match pat {
        MatchPat::Bind(name, _) => {
            bound.insert(name.clone());
        }
        MatchPat::Variant { binds, .. } | MatchPat::Tuple(binds, _) => {
            for p in binds {
                collect_pat_binds(p, bound);
            }
        }
        MatchPat::Int(_, _) | MatchPat::Bool(_, _) | MatchPat::Wildcard(_) => {}
    }
}

fn collect_free_vars_block(
    blk: &Block,
    bound: &mut BTreeSet<String>,
    out: &mut BTreeSet<String>,
) {
    let mut local_bound = bound.clone();
    for s in &blk.stmts {
        collect_free_vars_stmt(s, &mut local_bound, out);
    }
    if let Some(t) = &blk.tail {
        collect_free_vars_expr(t, &local_bound, out);
    }
}

fn collect_free_vars_stmt(
    stmt: &Stmt,
    bound: &mut BTreeSet<String>,
    out: &mut BTreeSet<String>,
) {
    match stmt {
        Stmt::Let { name, init, .. } => {
            collect_free_vars_expr(init, bound, out);
            bound.insert(name.clone());
        }
        Stmt::Assign { target, value, .. } => {
            match target {
                LValue::Var(n, _) | LValue::Field { base: n, .. } => {
                    if !bound.contains(n) {
                        out.insert(n.clone());
                    }
                }
                LValue::Index { base, index, .. } | LValue::FieldIndex { base, index, .. } => {
                    if !bound.contains(base) {
                        out.insert(base.clone());
                    }
                    collect_free_vars_expr(index, bound, out);
                }
                LValue::Place(expr, _) => {
                    collect_free_vars_expr(expr, bound, out);
                }
            }
            collect_free_vars_expr(value, bound, out);
        }
        Stmt::While { cond, body, .. } => {
            collect_free_vars_expr(cond, bound, out);
            collect_free_vars_block(body, bound, out);
        }
        Stmt::ForRange { var, lo, hi, body, .. } => {
            collect_free_vars_expr(lo, bound, out);
            collect_free_vars_expr(hi, bound, out);
            let mut inner_bound = bound.clone();
            inner_bound.insert(var.clone());
            collect_free_vars_block(body, &mut inner_bound, out);
        }
        Stmt::If { cond, then_blk, else_blk, .. } => {
            collect_free_vars_expr(cond, bound, out);
            collect_free_vars_block(then_blk, bound, out);
            if let Some(eb) = else_blk {
                collect_free_vars_block(eb, bound, out);
            }
        }
        Stmt::IfLet { pat, scrutinee, then_blk, else_blk, .. } => {
            collect_free_vars_expr(scrutinee, bound, out);
            let mut then_bound = bound.clone();
            collect_pat_binds(pat, &mut then_bound);
            collect_free_vars_block(then_blk, &mut then_bound, out);
            if let Some(eb) = else_blk {
                collect_free_vars_block(eb, bound, out);
            }
        }
        Stmt::WhileLet { pat, scrutinee, body, .. } => {
            collect_free_vars_expr(scrutinee, bound, out);
            let mut body_bound = bound.clone();
            collect_pat_binds(pat, &mut body_bound);
            collect_free_vars_block(body, &mut body_bound, out);
        }
        Stmt::Defer { body, .. }
        | Stmt::Scope { body, .. }
        | Stmt::Spawn { body, .. }
        | Stmt::Provide { body, .. } => {
            collect_free_vars_block(body, bound, out);
        }
        Stmt::Check { cond, .. } => collect_free_vars_expr(cond, bound, out),
        Stmt::Return { value: Some(v), .. } => collect_free_vars_expr(v, bound, out),
        Stmt::Expr { expr, .. } => collect_free_vars_expr(expr, bound, out),
        Stmt::Assert { .. }
        | Stmt::Witness { .. }
        | Stmt::UseLemma { .. }
        | Stmt::Return { value: None, .. }
        | Stmt::Break(_, _)
        | Stmt::Continue(_, _) => {}
    }
}

fn collect_free_vars_expr(
    expr: &Expr,
    bound: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) {
    match &expr.kind {
        ExprKind::Var(name) => {
            if !bound.contains(name) {
                out.insert(name.clone());
            }
        }
        ExprKind::StructLit { fields, .. } => {
            for (_, e) in fields {
                collect_free_vars_expr(e, bound, out);
            }
        }
        ExprKind::EnumLit { payloads, .. }
        | ExprKind::Tuple(payloads)
        | ExprKind::ArrayLit(payloads) => {
            for e in payloads {
                collect_free_vars_expr(e, bound, out);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_free_vars_expr(scrutinee, bound, out);
            for arm in arms {
                let mut arm_bound = bound.clone();
                collect_pat_binds(&arm.pat, &mut arm_bound);
                if let Some(g) = &arm.guard {
                    collect_free_vars_expr(g, &arm_bound, out);
                }
                collect_free_vars_expr(&arm.body, &arm_bound, out);
            }
        }
        ExprKind::If { cond, then_blk, else_blk } => {
            collect_free_vars_expr(cond, bound, out);
            let mut b1 = bound.clone();
            collect_free_vars_block(then_blk, &mut b1, out);
            if let Some(eb) = else_blk {
                let mut b2 = bound.clone();
                collect_free_vars_block(eb, &mut b2, out);
            }
        }
        ExprKind::IfLet { pat, scrutinee, then_blk, else_blk } => {
            collect_free_vars_expr(scrutinee, bound, out);
            let mut b1 = bound.clone();
            collect_pat_binds(pat, &mut b1);
            collect_free_vars_block(then_blk, &mut b1, out);
            if let Some(eb) = else_blk {
                let mut b2 = bound.clone();
                collect_free_vars_block(eb, &mut b2, out);
            }
        }
        ExprKind::Block(blk) => {
            let mut b1 = bound.clone();
            collect_free_vars_block(blk, &mut b1, out);
        }
        ExprKind::ArrayRepeat { val, .. }
        | ExprKind::Not(val)
        | ExprKind::Neg(val)
        | ExprKind::Deref(val)
        | ExprKind::Try(val)
        | ExprKind::Cast { expr: val, .. }
        | ExprKind::Field { base: val, .. } => {
            collect_free_vars_expr(val, bound, out);
        }
        ExprKind::Binary { lhs, rhs, .. } | ExprKind::Index { base: lhs, index: rhs } => {
            collect_free_vars_expr(lhs, bound, out);
            collect_free_vars_expr(rhs, bound, out);
        }
        ExprKind::SliceRange { base, lo, hi } => {
            collect_free_vars_expr(base, bound, out);
            collect_free_vars_expr(lo, bound, out);
            collect_free_vars_expr(hi, bound, out);
        }
        ExprKind::Forall { var, lo, hi, body, .. }
        | ExprKind::Exists { var, lo, hi, body, .. } => {
            collect_free_vars_expr(lo, bound, out);
            collect_free_vars_expr(hi, bound, out);
            let mut inner = bound.clone();
            inner.insert(var.clone());
            collect_free_vars_expr(body, &inner, out);
        }
        ExprKind::Call { callee, args, .. } => {
            if !bound.contains(callee) {
                out.insert(callee.clone());
            }
            for a in args {
                collect_free_vars_expr(&a.expr, bound, out);
            }
            if (callee == "fmt" || callee == "fmt_ln") && args.len() >= 2 {
                if let ExprKind::Str(tpl) = &args[1].expr.kind {
                    if let Ok(segs) = flint_check::fmt_check::parse_fmt_template(tpl) {
                        for seg in segs {
                            if let flint_check::fmt_check::FmtSegment::Placeholder {
                                arg: flint_check::fmt_check::FmtArgRef::Named(name),
                                ..
                            } = seg
                            {
                                let root = name.split('.').next().unwrap_or(&name);
                                if !bound.contains(root) {
                                    out.insert(root.to_string());
                                }
                            }
                        }
                    }
                }
            }
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            collect_free_vars_expr(receiver, bound, out);
            for a in args {
                collect_free_vars_expr(&a.expr, bound, out);
            }
        }
        ExprKind::Int(_)
        | ExprKind::Float(_, _)
        | ExprKind::Byte(_)
        | ExprKind::Bool(_)
        | ExprKind::Str(_)
        | ExprKind::Embed { .. } => {}
    }
}
