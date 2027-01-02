//! `FnBuilder` definition plus `Buf<T>`, struct, enum, and slice-location SSA lowering.

use super::*;

#[derive(Clone)]
pub(super) enum CleanupItem {
    Defer(Block),
    DropVar {
        /// The slot of the variable, which holds the pointer to the struct.
        slot: SlotId,
        drop_fn: String,
    },
    JoinScope {
        hdr_slot: SlotId,
    },
}

#[derive(Clone, Default)]
pub(super) struct ScopeFrame {
    pub(super) cleanups: Vec<CleanupItem>,
}

pub(super) type SretSlotInfo = (
    SlotId,
    Option<String>,
    bool,
    Option<String>,
    bool,
    Option<(Ty, usize)>,
    Option<bool>,
);

pub(super) struct FnBuilder<'a> {
    pub(super) checked: &'a CheckedProgram,
    pub(super) fn_sigs: &'a BTreeMap<String, LoweredSig>,
    pub(super) rodata_strs: &'a mut Vec<Vec<u8>>,
    pub(super) extra_fns: &'a mut Vec<SsaFn>,
    pub(super) next_spawn_id: &'a mut u32,
    pub(super) spawn_scope_stack: Vec<SlotId>,
    pub(super) is_spawn_worker: bool,
    pub(super) target: TargetConfig,
    pub(super) params: Vec<(String, SsaTy)>,
    pub(super) slots: Vec<SsaTy>,
    pub(super) blocks: Vec<SsaBlock>,
    pub(super) cur_bb: BlockId,
    pub(super) terminated: BTreeSet<BlockId>,
    pub(super) loop_stack: Vec<(Option<String>, BlockId, BlockId, usize)>, // (label, cont_bb, break_bb, scope_depth)
    pub(super) scope_stack: Vec<ScopeFrame>,
    /// The slots of the struct variables that were moved. A name is not enough: an inner variable
    /// can have the name of an outer one.
    pub(super) moved_vars: BTreeSet<SlotId>,
    /// The slots of `inout` buffer parameters. Each one holds the address of the caller's header.
    pub(super) inout_bufs: BTreeSet<SlotId>,
    pub(super) sret_slot: Option<SretSlotInfo>, // (slot, struct_name, is_slice, enum_name, is_buf)
    pub(super) next_val: u32,
    pub(super) next_check_id: u32,
    pub(super) vars: BTreeMap<String, VarLoc>,
    pub(super) var_tys: BTreeMap<String, Ty>,
    pub(super) fn_ret_ty: Ty,
    pub(super) faults: SsaFaults,
    pub(super) cur_span_start: u32,
    pub(super) cur_let_name: Option<String>,
    pub(super) slot_names: Vec<Option<String>>,
    pub(super) val_hints: BTreeMap<u32, String>,
    pub(super) val_spans: BTreeMap<u32, u32>,
}

pub(super) fn buf_ctor_elem_ty(callee: &str, checked: &CheckedProgram) -> Option<Ty> {
    let elem_name = match callee {
        "BufI8::new" | "BufI8::with_cap" | "BufI8::zeros" => "i8",
        "BufU8::new" | "BufU8::with_cap" | "BufU8::zeros" => "u8",
        "BufI16::new" | "BufI16::with_cap" | "BufI16::zeros" => "i16",
        "BufU16::new" | "BufU16::with_cap" | "BufU16::zeros" => "u16",
        "BufI32::new" | "BufI32::with_cap" | "BufI32::zeros" => "i32",
        "BufU32::new" | "BufU32::with_cap" | "BufU32::zeros" => "u32",
        "BufI64::new" | "BufI64::with_cap" | "BufI64::zeros" => "i64",
        "BufU64::new" | "BufU64::with_cap" | "BufU64::zeros" => "u64",
        "BufI128::new" | "BufI128::with_cap" | "BufI128::zeros" => "i128",
        "BufU128::new" | "BufU128::with_cap" | "BufU128::zeros" => "u128",
        "BufIsize::new" | "BufIsize::with_cap" | "BufIsize::zeros" => "isize",
        "BufF32::new" | "BufF32::with_cap" | "BufF32::zeros" => "f32",
        "BufF64::new" | "BufF64::with_cap" | "BufF64::zeros" => "f64",
        _ => {
            let rest = callee.strip_prefix("Buf<")?;
            let (elem, method) = rest.split_once(">::")?;
            if !matches!(method, "new" | "with_cap" | "zeros") {
                return None;
            }
            elem
        }
    };
    match elem_name {
        "i8" => Some(Ty::I8),
        "u8" => Some(Ty::U8),
        "i16" => Some(Ty::I16),
        "u16" => Some(Ty::U16),
        "i32" => Some(Ty::I32),
        "u32" => Some(Ty::U32),
        "i64" => Some(Ty::I64),
        "u64" => Some(Ty::U64),
        "i128" => Some(Ty::I128),
        "u128" => Some(Ty::U128),
        "isize" => Some(Ty::Isize),
        "usize" => Some(Ty::Usize),
        "f32" => Some(Ty::F32),
        "f64" => Some(Ty::F64),
        "bool" => Some(Ty::Bool),
        other => {
            if checked.structs.contains_key(other) {
                Some(Ty::Struct(other.to_string()))
            } else if checked.enums.contains_key(other) {
                Some(Ty::Enum(other.to_string()))
            } else {
                None
            }
        }
    }
}

impl<'a> FnBuilder<'a> {
    pub(super) fn buf_elem_bytes(&self, ty: &Ty) -> u64 {
        buf_elem_bytes_checked(self.checked, ty)
    }

    pub(super) fn emit_elem_ptr(&mut self, data_ptr: ValId, idx: ValId, elem_ty: &Ty) -> ValId {
        let esz = self.buf_elem_bytes(elem_ty);
        let byte_off = if esz == 1 {
            idx
        } else {
            let cs = self.const_i64(esz);
            let bo = self.new_val();
            self.emit(SsaInst::BinOp { dst: bo, op: SsaBinOp::Mul, lhs: idx, rhs: cs });
            bo
        };
        let p = self.new_val();
        self.emit(SsaInst::BinOp { dst: p, op: SsaBinOp::Add, lhs: data_ptr, rhs: byte_off });
        p
    }

    /// Resolve any struct-typed base expression to a pointer to its words:
    /// - `Var` -> load `StructPtr` slot
    /// - `Field` -> recurse on outer struct base + field word offset
    /// - `Index` -> `lower_index_elem_ptr` (zero copy, in-place element pointer)
    /// - `Deref` -> load `Box<Struct>` heap pointer (zero copy, in-place)
    /// - Any other expression (`Call`, `MethodCall`, `StructLit`, `If`, `Match`, `Block`, `Try`, etc.)
    ///   -> stack `Alloca` + `lower_struct_into`.
    pub(super) fn lower_struct_base_ptr(&mut self, base: &Expr, st_name: &str) -> Result<ValId, String> {
        match &base.kind {
            ExprKind::Var(sname) => match self.vars.get(sname).cloned() {
                Some(VarLoc::StructPtr(_, ptr_slot)) => {
                    let sptr = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: sptr, slot: ptr_slot, ty: SsaTy::Ptr });
                    Ok(sptr)
                }
                _ => Err(format!("`{sname}` is not a struct")),
            },
            ExprKind::Field { base: outer, field } => {
                let Ty::Struct(outer_name) = self.infer_expr_ty(outer) else {
                    return Err("nested struct field base is not a struct".to_string());
                };
                let sinfo = self
                    .checked
                    .structs
                    .get(&outer_name)
                    .ok_or_else(|| format!("unknown struct `{outer_name}`"))?;
                let (fi, _) = sinfo
                    .fields
                    .iter()
                    .enumerate()
                    .find(|(_, (n, _, _))| n == field)
                    .ok_or_else(|| format!("unknown field `{outer_name}.{field}`"))?;
                let word_off = struct_field_off(self.checked, &outer_name, fi);
                let outer_ptr = self.lower_struct_base_ptr(outer, &outer_name)?;
                Ok(self.lower_buf_hdr_ptr(outer_ptr, word_off))
            }
            ExprKind::Index { base: idx_base, index } => {
                let (ep, _) = self.lower_index_elem_ptr(idx_base, index)?;
                Ok(ep)
            }
            ExprKind::Deref(inner) => self
                .lower_expr_scalar(inner)?
                .ok_or_else(|| "box deref struct base void".to_string()),
            _ => {
                let nwords = struct_word_count_checked(self.checked, st_name);
                let tmp = self.new_val();
                self.emit(SsaInst::Alloca { dst: tmp, bytes: (nwords.max(1) * 8) as u32 });
                let tmp_slot = self.new_slot(SsaTy::Ptr);
                self.emit(SsaInst::SlotStore { slot: tmp_slot, val: tmp });
                self.lower_struct_into(base, st_name, tmp)?;
                let out = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: out, slot: tmp_slot, ty: SsaTy::Ptr });
                Ok(out)
            }
        }
    }

    /// Resolve any enum-typed base expression to a pointer to its words:
    /// - `Var` -> load `EnumPtr` slot
    /// - `Field` -> `lower_struct_base_ptr` on outer struct + field word offset
    /// - `Index` -> `lower_index_elem_ptr` (zero copy, in-place element pointer)
    /// - `Deref` -> load `Box<Enum>` heap pointer (zero copy, in-place)
    /// - Any other expression -> stack `Alloca` + `lower_enum_into`.
    pub(super) fn lower_enum_base_ptr(&mut self, base: &Expr, en_name: &str) -> Result<ValId, String> {
        match &base.kind {
            ExprKind::Var(ename) => match self.vars.get(ename).cloned() {
                Some(VarLoc::EnumPtr(_, ptr_slot)) => {
                    let eptr = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: eptr, slot: ptr_slot, ty: SsaTy::Ptr });
                    Ok(eptr)
                }
                _ => Err(format!("`{ename}` is not an enum")),
            },
            ExprKind::Field { base: outer, field } => {
                let Ty::Struct(outer_name) = self.infer_expr_ty(outer) else {
                    return Err("enum field base is not a struct".to_string());
                };
                let sinfo = self
                    .checked
                    .structs
                    .get(&outer_name)
                    .ok_or_else(|| format!("unknown struct `{outer_name}`"))?;
                let (fi, _) = sinfo
                    .fields
                    .iter()
                    .enumerate()
                    .find(|(_, (n, _, _))| n == field)
                    .ok_or_else(|| format!("unknown field `{outer_name}.{field}`"))?;
                let word_off = struct_field_off(self.checked, &outer_name, fi);
                let outer_ptr = self.lower_struct_base_ptr(outer, &outer_name)?;
                Ok(self.lower_buf_hdr_ptr(outer_ptr, word_off))
            }
            ExprKind::Index { base: idx_base, index } => {
                let (ep, _) = self.lower_index_elem_ptr(idx_base, index)?;
                Ok(ep)
            }
            ExprKind::Deref(inner) => self
                .lower_expr_scalar(inner)?
                .ok_or_else(|| "box deref enum base void".to_string()),
            _ => {
                let nwords = enum_word_count(self.checked, en_name);
                let tmp = self.new_val();
                self.emit(SsaInst::Alloca { dst: tmp, bytes: (nwords.max(2) * 8) as u32 });
                let tmp_slot = self.new_slot(SsaTy::Ptr);
                self.emit(SsaInst::SlotStore { slot: tmp_slot, val: tmp });
                self.lower_enum_into(base, en_name, tmp)?;
                let out = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: out, slot: tmp_slot, ty: SsaTy::Ptr });
                Ok(out)
            }
        }
    }

    /// Resolve a struct-field `Slice<T>`/`Str` (`s.field`, `f().field`, `a.b.field`, `entries[i].field`)
    /// to `(struct_ptr, word_off, elem_ty)`.
    pub(super) fn lower_slice_field_loc(&mut self, expr: &Expr) -> Option<(ValId, u64, Ty)> {
        let ExprKind::Field { base, field } = &expr.kind else {
            return None;
        };
        let Ty::Struct(st_name) = self.infer_expr_ty(base) else {
            return None;
        };
        let sinfo = self.checked.structs.get(&st_name)?.clone();
        let (fi, (_, fty, _)) = sinfo.fields.iter().enumerate().find(|(_, (n, _, _))| n == field)?;
        let elem_ty = match fty {
            Ty::SliceU8 | Ty::Str => Ty::U8,
            Ty::Slice(inner) => (**inner).clone(),
            _ => return None,
        };
        let word_off = struct_field_off(self.checked, &st_name, fi);
        let sptr = self.lower_struct_base_ptr(base, &st_name).ok()?;
        Some((sptr, word_off.word(), elem_ty))
    }

    /// Resolve a struct-field fixed-size array (`s.arr`, `s.nested.arr`, `buf[i].arr`, `f().arr`)
    /// to `(struct_ptr, word_off, elem_ty, arr_len)`.
    pub(super) fn lower_array_field_loc(&mut self, expr: &Expr) -> Option<(ValId, MemOff, Ty, usize)> {
        let ExprKind::Field { base, field } = &expr.kind else {
            return None;
        };
        let Ty::Struct(st_name) = self.infer_expr_ty(base) else {
            return None;
        };
        let sinfo = self.checked.structs.get(&st_name)?.clone();
        let (fi, (_, fty, _)) = sinfo.fields.iter().enumerate().find(|(_, (n, _, _))| n == field)?;
        let Ty::Array(inner, len) = fty else {
            return None;
        };
        let word_off = struct_field_off(self.checked, &st_name, fi);
        let sptr = self.lower_struct_base_ptr(base, &st_name).ok()?;
        Some((sptr, word_off, (**inner).clone(), *len))
    }

    /// `base.swap(i, j)`. Evaluates `i`, then `j`, and then finds the elements one time, because an
    /// index can contain a call that moves the buffer in memory.
    pub(super) fn lower_swap(&mut self, base: &Expr, i: &Expr, j: &Expr) -> Result<(), String> {
        let i_val = self.lower_expr_scalar(i)?.ok_or("index void")?;
        let i_slot = self.new_slot(SsaTy::I64);
        self.emit(SsaInst::SlotStore { slot: i_slot, val: i_val });
        let j_val = self.lower_expr_scalar(j)?.ok_or("index void")?;
        let j_slot = self.new_slot(SsaTy::I64);
        self.emit(SsaInst::SlotStore { slot: j_slot, val: j_val });
        let first = Expr { kind: ExprKind::Int(0), span: base.span };
        let (data, elem_ty) = self.lower_index_elem_ptr(base, &first)?;
        let at = [i_slot, j_slot].map(|slot| {
            let idx = self.new_val();
            self.emit(SsaInst::SlotLoad { dst: idx, slot, ty: SsaTy::I64 });
            self.emit_elem_ptr(data, idx, &elem_ty)
        });
        self.emit_swap_bytes(at[0], at[1], self.buf_elem_bytes(&elem_ty));
        Ok(())
    }

    /// For `a[i]` whose elements are arrays: the address of that inner array, and the type of its
    /// elements. Without this, `a[i][j] = v` would write to a copy of the inner array.
    pub(super) fn lower_inner_array_ptr(&mut self, e: &Expr) -> Result<Option<(ValId, Ty)>, String> {
        let ExprKind::Index { base, index } = &e.kind else { return Ok(None) };
        let Ty::Array(elem_ty, _) = self.infer_expr_ty(e) else { return Ok(None) };
        let (ptr, _) = self.lower_index_elem_ptr(base, index)?;
        Ok(Some((ptr, *elem_ty)))
    }

    /// Resolve `base[index]` into `(elem_ptr, elem_ty)` for `Buf<T>`, `s.buf`, `a.b.buf`, `Slice<T>`, `s.slice`, `s.arr`, or `[N]T`.
    pub(super) fn lower_index_elem_ptr(&mut self, base: &Expr, index: &Expr) -> Result<(ValId, Ty), String> {
        let idx0 = self.lower_expr_scalar(index)?.ok_or("index void")?;
        let idx_slot = self.new_slot(SsaTy::I64);
        self.emit(SsaInst::SlotStore { slot: idx_slot, val: idx0 });
        if let Ok((base_ptr, base_word, elem_ty)) = self.lower_buf_loc(base) {
            let w0 = self.const_i64(base_word);
            let data_p = self.new_val();
            self.emit(SsaInst::MemLoadU64 { dst: data_p, ptr: base_ptr, idx: w0 });
            let idx = self.new_val();
            self.emit(SsaInst::SlotLoad { dst: idx, slot: idx_slot, ty: SsaTy::I64 });
            let ep = self.emit_elem_ptr(data_p, idx, &elem_ty);
            return Ok((ep, elem_ty));
        }
        if let Some((sptr, word_off, elem_ty)) = self.lower_slice_field_loc(base) {
            let w0 = self.const_i64(word_off);
            let data_p = self.new_val();
            self.emit(SsaInst::MemLoadU64 { dst: data_p, ptr: sptr, idx: w0 });
            let idx = self.new_val();
            self.emit(SsaInst::SlotLoad { dst: idx, slot: idx_slot, ty: SsaTy::I64 });
            let ep = self.emit_elem_ptr(data_p, idx, &elem_ty);
            return Ok((ep, elem_ty));
        }
        if let Some((sptr, word_off, elem_ty, _)) = self.lower_array_field_loc(base) {
            let arr_p = self.lower_buf_hdr_ptr(sptr, word_off);
            let idx = self.new_val();
            self.emit(SsaInst::SlotLoad { dst: idx, slot: idx_slot, ty: SsaTy::I64 });
            let ep = self.emit_elem_ptr(arr_p, idx, &elem_ty);
            return Ok((ep, elem_ty));
        }
        if let ExprKind::Var(bname) = &base.kind {
            if let Some(VarLoc::Slice(ptr_slot, _, elem_ty))
            | Some(VarLoc::ArrayPtr(ptr_slot, elem_ty)) = self.vars.get(bname).cloned()
            {
                let pty = self.slots[ptr_slot.0 as usize];
                let ptr = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: ptr, slot: ptr_slot, ty: pty });
                let idx = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: idx, slot: idx_slot, ty: SsaTy::I64 });
                let ep = self.emit_elem_ptr(ptr, idx, &elem_ty);
                return Ok((ep, elem_ty));
            }
            if let Some(VarLoc::InoutSlice(cell_slot, elem_ty)) = self.vars.get(bname).cloned() {
                let cell = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: cell, slot: cell_slot, ty: SsaTy::Ptr });
                let c0 = self.const_i64(0);
                let ptr = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: ptr, ptr: cell, idx: c0 });
                let idx = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: idx, slot: idx_slot, ty: SsaTy::I64 });
                let ep = self.emit_elem_ptr(ptr, idx, &elem_ty);
                return Ok((ep, elem_ty));
            }
            if let Some((Ty::Array(elem_ty, arr_len), cexpr)) = self.checked.consts.get(bname).cloned() {
                if let Some(ro_p) = self.try_lower_const_array_ptr(&cexpr, &elem_ty, arr_len) {
                    let idx = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: idx, slot: idx_slot, ty: SsaTy::I64 });
                    let ep = self.emit_elem_ptr(ro_p, idx, &elem_ty);
                    return Ok((ep, *elem_ty));
                }
            }
        }
        if let Some((arr_p, elem_ty)) = self.lower_inner_array_ptr(base)? {
            let idx = self.new_val();
            self.emit(SsaInst::SlotLoad { dst: idx, slot: idx_slot, ty: SsaTy::I64 });
            let ep = self.emit_elem_ptr(arr_p, idx, &elem_ty);
            return Ok((ep, elem_ty));
        }
        if let Ty::Array(elem_ty, arr_len) = self.infer_expr_ty(base) {
            if let Some(ro_p) = self.try_lower_const_array_ptr(base, &elem_ty, arr_len) {
                let idx = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: idx, slot: idx_slot, ty: SsaTy::I64 });
                let ep = self.emit_elem_ptr(ro_p, idx, &elem_ty);
                return Ok((ep, *elem_ty));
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
            let ep = self.emit_elem_ptr(ptr, idx, &elem_ty);
            return Ok((ep, *elem_ty));
        }
        match self.infer_expr_ty(base) {
            Ty::SliceU8 | Ty::Str => {
                let (data_p, _) = self.lower_slice_expr(base)?;
                let idx = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: idx, slot: idx_slot, ty: SsaTy::I64 });
                let ep = self.emit_elem_ptr(data_p, idx, &Ty::U8);
                Ok((ep, Ty::U8))
            }
            Ty::Slice(elem_ty) => {
                let (data_p, _) = self.lower_slice_expr(base)?;
                let idx = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: idx, slot: idx_slot, ty: SsaTy::I64 });
                let ep = self.emit_elem_ptr(data_p, idx, &elem_ty);
                Ok((ep, *elem_ty))
            }
            Ty::Buf(elem_ty) => {
                let hdr = self.lower_buf_hdr_value(base, &elem_ty)?;
                let c0 = self.const_i64(0);
                let data_p = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: data_p, ptr: hdr, idx: c0 });
                let idx = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: idx, slot: idx_slot, ty: SsaTy::I64 });
                let ep = self.emit_elem_ptr(data_p, idx, &elem_ty);
                Ok((ep, *elem_ty))
            }
            Ty::Array(elem_ty, arr_len) => {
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
                let ep = self.emit_elem_ptr(ptr, idx, &elem_ty);
                Ok((ep, *elem_ty))
            }
            _ => Err("unsupported index base".to_string()),
        }
    }

    /// Pop an aggregate (`Struct` or `Enum`) element of `esz` bytes from `hdr` into a fresh stack `Alloca(esz)`.
    pub(super) fn lower_buf_pop_agg(&mut self, hdr: ValId, elem_ty: &Ty) -> Result<ValId, String> {
        let esz = self.buf_elem_bytes(elem_ty);
        let hdr_slot = self.new_slot(SsaTy::I64);
        self.emit(SsaInst::SlotStore { slot: hdr_slot, val: hdr });
        let dst = self.new_val();
        self.emit(SsaInst::Alloca { dst, bytes: (esz as u32).next_multiple_of(8).max(16) });
        let dst_slot = self.new_slot(SsaTy::Ptr);
        self.emit(SsaInst::SlotStore { slot: dst_slot, val: dst });
        let c0 = self.const_i64(0);
        let c1 = self.const_i64(1);
        self.emit_zero_bytes(dst, esz);
        let l0 = self.new_val();
        self.emit(SsaInst::MemLoadU64 { dst: l0, ptr: hdr, idx: c1 });
        let has = self.new_val();
        self.emit(SsaInst::BinOp { dst: has, op: SsaBinOp::Gt, lhs: l0, rhs: c0 });
        let pop_bb = self.new_block(false);
        let done_bb = self.new_block(false);
        self.terminate(Terminator::Branch {
            cond: has,
            then_bb: pop_bb,
            then_args: Vec::new(),
            else_bb: done_bb,
            else_args: Vec::new(),
        });
        self.cur_bb = pop_bb;
        let h2 = self.new_val();
        let d2 = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: h2, slot: hdr_slot, ty: SsaTy::I64 });
        self.emit(SsaInst::SlotLoad { dst: d2, slot: dst_slot, ty: SsaTy::Ptr });
        let l1 = self.new_val();
        let dp = self.new_val();
        self.emit(SsaInst::MemLoadU64 { dst: l1, ptr: h2, idx: c1 });
        self.emit(SsaInst::MemLoadU64 { dst: dp, ptr: h2, idx: c0 });
        let nl = self.new_val();
        self.emit(SsaInst::BinOp { dst: nl, op: SsaBinOp::Sub, lhs: l1, rhs: c1 });
        self.emit(SsaInst::MemStoreU64 { ptr: h2, idx: c1, val: nl });
        let cs = self.const_i64(esz);
        let bo = self.new_val();
        self.emit(SsaInst::BinOp { dst: bo, op: SsaBinOp::Mul, lhs: nl, rhs: cs });
        let src_p = self.new_val();
        self.emit(SsaInst::BinOp { dst: src_p, op: SsaBinOp::Add, lhs: dp, rhs: bo });
        self.emit_copy_value(d2, src_p, elem_ty);
        self.terminate(Terminator::Jump { target: done_bb, args: Vec::new() });
        self.cur_bb = done_bb;
        let out = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: out, slot: dst_slot, ty: SsaTy::Ptr });
        Ok(out)
    }

    pub(super) fn is_sub64_int(ty: &Ty) -> bool {
        matches!(ty, Ty::U8 | Ty::U16 | Ty::U32 | Ty::I8 | Ty::I16 | Ty::I32)
    }

    pub(super) fn sub64_shift_mask(ty: &Ty) -> Option<u64> {
        match ty {
            Ty::U8 | Ty::I8 => Some(7),
            Ty::U16 | Ty::I16 => Some(15),
            Ty::U32 | Ty::I32 => Some(31),
            _ => None,
        }
    }

    pub(super) fn emit_int_norm(&mut self, val: ValId, ty: &Ty) -> ValId {
        match ty {
            Ty::U8 => {
                let m = self.const_i64(0xFF);
                let dst = self.new_val();
                self.emit(SsaInst::BinOp { dst, op: SsaBinOp::BitAnd, lhs: val, rhs: m });
                dst
            }
            Ty::U16 => {
                let m = self.const_i64(0xFFFF);
                let dst = self.new_val();
                self.emit(SsaInst::BinOp { dst, op: SsaBinOp::BitAnd, lhs: val, rhs: m });
                dst
            }
            Ty::U32 => {
                let m = self.const_i64(0xFFFF_FFFF);
                let dst = self.new_val();
                self.emit(SsaInst::BinOp { dst, op: SsaBinOp::BitAnd, lhs: val, rhs: m });
                dst
            }
            Ty::I8 => {
                let sh = self.const_i64(56);
                let t = self.new_val();
                self.emit(SsaInst::BinOp { dst: t, op: SsaBinOp::Shl, lhs: val, rhs: sh });
                let dst = self.new_val();
                self.emit(SsaInst::BinOp { dst, op: SsaBinOp::AShr, lhs: t, rhs: sh });
                dst
            }
            Ty::I16 => {
                let sh = self.const_i64(48);
                let t = self.new_val();
                self.emit(SsaInst::BinOp { dst: t, op: SsaBinOp::Shl, lhs: val, rhs: sh });
                let dst = self.new_val();
                self.emit(SsaInst::BinOp { dst, op: SsaBinOp::AShr, lhs: t, rhs: sh });
                dst
            }
            Ty::I32 => {
                let sh = self.const_i64(32);
                let t = self.new_val();
                self.emit(SsaInst::BinOp { dst: t, op: SsaBinOp::Shl, lhs: val, rhs: sh });
                let dst = self.new_val();
                self.emit(SsaInst::BinOp { dst, op: SsaBinOp::AShr, lhs: t, rhs: sh });
                dst
            }
            _ => val,
        }
    }

    pub(super) fn emit_wrapping_or_saturating(&mut self, op_name: &str, ty: &Ty, a: ValId, b: ValId) -> ValId {
        match op_name {
            "wrapping_add" => {
                let raw = self.new_val();
                self.emit(SsaInst::BinOp { dst: raw, op: SsaBinOp::Add, lhs: a, rhs: b });
                self.emit_int_norm(raw, ty)
            }
            "wrapping_sub" => {
                let raw = self.new_val();
                self.emit(SsaInst::BinOp { dst: raw, op: SsaBinOp::Sub, lhs: a, rhs: b });
                self.emit_int_norm(raw, ty)
            }
            "wrapping_mul" => {
                let raw = self.new_val();
                self.emit(SsaInst::BinOp { dst: raw, op: SsaBinOp::Mul, lhs: a, rhs: b });
                self.emit_int_norm(raw, ty)
            }
            "saturating_add" => match ty {
                Ty::U8 | Ty::U16 | Ty::U32 => {
                    let max_val = match ty {
                        Ty::U8 => u8::MAX as u64,
                        Ty::U16 => u16::MAX as u64,
                        _ => u32::MAX as u64,
                    };
                    let sum = self.new_val();
                    self.emit(SsaInst::BinOp { dst: sum, op: SsaBinOp::Add, lhs: a, rhs: b });
                    let max_c = self.const_i64(max_val);
                    let ov = self.new_val();
                    self.emit(SsaInst::BinOp { dst: ov, op: SsaBinOp::Gt, lhs: sum, rhs: max_c });
                    let dst = self.new_val();
                    self.emit(SsaInst::Select { dst, cond: ov, if_true: max_c, if_false: sum });
                    dst
                }
                Ty::I8 | Ty::I16 | Ty::I32 => {
                    let (min_val, max_val) = match ty {
                        Ty::I8 => (i8::MIN as i64 as u64, i8::MAX as i64 as u64),
                        Ty::I16 => (i16::MIN as i64 as u64, i16::MAX as i64 as u64),
                        _ => (i32::MIN as i64 as u64, i32::MAX as i64 as u64),
                    };
                    let sum = self.new_val();
                    self.emit(SsaInst::BinOp { dst: sum, op: SsaBinOp::Add, lhs: a, rhs: b });
                    let max_c = self.const_i64(max_val);
                    let min_c = self.const_i64(min_val);
                    let hi_ov = self.new_val();
                    self.emit(SsaInst::BinOp { dst: hi_ov, op: SsaBinOp::SGt, lhs: sum, rhs: max_c });
                    let s1 = self.new_val();
                    self.emit(SsaInst::Select { dst: s1, cond: hi_ov, if_true: max_c, if_false: sum });
                    let lo_ov = self.new_val();
                    self.emit(SsaInst::BinOp { dst: lo_ov, op: SsaBinOp::SLt, lhs: s1, rhs: min_c });
                    let dst = self.new_val();
                    self.emit(SsaInst::Select { dst, cond: lo_ov, if_true: min_c, if_false: s1 });
                    dst
                }
                Ty::I64 | Ty::Isize => {
                    let sum = self.new_val();
                    self.emit(SsaInst::BinOp { dst: sum, op: SsaBinOp::Add, lhs: a, rhs: b });
                    let xa = self.new_val();
                    let xb = self.new_val();
                    let both = self.new_val();
                    self.emit(SsaInst::BinOp { dst: xa, op: SsaBinOp::BitXor, lhs: a, rhs: sum });
                    self.emit(SsaInst::BinOp { dst: xb, op: SsaBinOp::BitXor, lhs: b, rhs: sum });
                    self.emit(SsaInst::BinOp { dst: both, op: SsaBinOp::BitAnd, lhs: xa, rhs: xb });
                    let zero = self.const_i64(0);
                    let ov = self.new_val();
                    self.emit(SsaInst::BinOp { dst: ov, op: SsaBinOp::SLt, lhs: both, rhs: zero });
                    let a_neg = self.new_val();
                    self.emit(SsaInst::BinOp { dst: a_neg, op: SsaBinOp::SLt, lhs: a, rhs: zero });
                    let min_c = self.const_i64(i64::MIN as u64);
                    let max_c = self.const_i64(i64::MAX as u64);
                    let sat = self.new_val();
                    self.emit(SsaInst::Select { dst: sat, cond: a_neg, if_true: min_c, if_false: max_c });
                    let dst = self.new_val();
                    self.emit(SsaInst::Select { dst, cond: ov, if_true: sat, if_false: sum });
                    dst
                }
                _ => {
                    // Unsigned 64-bit: carry iff sum < a (unsigned)
                    let sum = self.new_val();
                    self.emit(SsaInst::BinOp { dst: sum, op: SsaBinOp::Add, lhs: a, rhs: b });
                    let ov = self.new_val();
                    self.emit(SsaInst::BinOp { dst: ov, op: SsaBinOp::Lt, lhs: sum, rhs: a });
                    let max_c = self.const_i64(u64::MAX);
                    let dst = self.new_val();
                    self.emit(SsaInst::Select { dst, cond: ov, if_true: max_c, if_false: sum });
                    dst
                }
            },
            "saturating_sub" => match ty {
                Ty::I8 | Ty::I16 | Ty::I32 => {
                    let (min_val, max_val) = match ty {
                        Ty::I8 => (i8::MIN as i64 as u64, i8::MAX as i64 as u64),
                        Ty::I16 => (i16::MIN as i64 as u64, i16::MAX as i64 as u64),
                        _ => (i32::MIN as i64 as u64, i32::MAX as i64 as u64),
                    };
                    let diff = self.new_val();
                    self.emit(SsaInst::BinOp { dst: diff, op: SsaBinOp::Sub, lhs: a, rhs: b });
                    let max_c = self.const_i64(max_val);
                    let min_c = self.const_i64(min_val);
                    let hi_ov = self.new_val();
                    self.emit(SsaInst::BinOp { dst: hi_ov, op: SsaBinOp::SGt, lhs: diff, rhs: max_c });
                    let d1 = self.new_val();
                    self.emit(SsaInst::Select { dst: d1, cond: hi_ov, if_true: max_c, if_false: diff });
                    let lo_ov = self.new_val();
                    self.emit(SsaInst::BinOp { dst: lo_ov, op: SsaBinOp::SLt, lhs: d1, rhs: min_c });
                    let dst = self.new_val();
                    self.emit(SsaInst::Select { dst, cond: lo_ov, if_true: min_c, if_false: d1 });
                    dst
                }
                Ty::I64 | Ty::Isize => {
                    let diff = self.new_val();
                    self.emit(SsaInst::BinOp { dst: diff, op: SsaBinOp::Sub, lhs: a, rhs: b });
                    let xab = self.new_val();
                    let xad = self.new_val();
                    let both = self.new_val();
                    self.emit(SsaInst::BinOp { dst: xab, op: SsaBinOp::BitXor, lhs: a, rhs: b });
                    self.emit(SsaInst::BinOp { dst: xad, op: SsaBinOp::BitXor, lhs: a, rhs: diff });
                    self.emit(SsaInst::BinOp { dst: both, op: SsaBinOp::BitAnd, lhs: xab, rhs: xad });
                    let zero = self.const_i64(0);
                    let ov = self.new_val();
                    self.emit(SsaInst::BinOp { dst: ov, op: SsaBinOp::SLt, lhs: both, rhs: zero });
                    let a_neg = self.new_val();
                    self.emit(SsaInst::BinOp { dst: a_neg, op: SsaBinOp::SLt, lhs: a, rhs: zero });
                    let min_c = self.const_i64(i64::MIN as u64);
                    let max_c = self.const_i64(i64::MAX as u64);
                    let sat = self.new_val();
                    self.emit(SsaInst::Select { dst: sat, cond: a_neg, if_true: min_c, if_false: max_c });
                    let dst = self.new_val();
                    self.emit(SsaInst::Select { dst, cond: ov, if_true: sat, if_false: diff });
                    dst
                }
                _ => {
                    // Unsigned (any width): borrow iff a < b (unsigned)
                    let diff = self.new_val();
                    self.emit(SsaInst::BinOp { dst: diff, op: SsaBinOp::Sub, lhs: a, rhs: b });
                    let under = self.new_val();
                    self.emit(SsaInst::BinOp { dst: under, op: SsaBinOp::Lt, lhs: a, rhs: b });
                    let zero = self.const_i64(0);
                    let dst = self.new_val();
                    self.emit(SsaInst::Select { dst, cond: under, if_true: zero, if_false: diff });
                    dst
                }
            },
            _ => unreachable!(),
        }
    }

    pub(super) fn emit_typed_load(&mut self, elem_ty: &Ty, ptr: ValId, idx: ValId) -> ValId {
        let dst = self.new_val();
        match elem_ty {
            Ty::U8 | Ty::Bool => {
                self.emit(SsaInst::MemLoadU8 { dst, ptr, idx });
                dst
            }
            Ty::I8 => {
                self.emit(SsaInst::MemLoadU8 { dst, ptr, idx });
                self.emit_int_norm(dst, &Ty::I8)
            }
            Ty::U16 => {
                self.emit(SsaInst::MemLoadU16 { dst, ptr, idx });
                dst
            }
            Ty::I16 => {
                self.emit(SsaInst::MemLoadU16 { dst, ptr, idx });
                self.emit_int_norm(dst, &Ty::I16)
            }
            Ty::U32 | Ty::RefinedUsize { .. } => {
                self.emit(SsaInst::MemLoadU32 { dst, ptr, idx });
                dst
            }
            Ty::I32 => {
                self.emit(SsaInst::MemLoadU32 { dst, ptr, idx });
                self.emit_int_norm(dst, &Ty::I32)
            }
            Ty::F32 => {
                self.emit(SsaInst::MemLoadF32 { dst, ptr, idx });
                dst
            }
            Ty::F64 => {
                self.emit(SsaInst::MemLoadF64 { dst, ptr, idx });
                dst
            }
            _ => {
                self.emit(SsaInst::MemLoadU64 { dst, ptr, idx });
                dst
            }
        }
    }

    pub(super) fn emit_typed_store(&mut self, elem_ty: &Ty, ptr: ValId, idx: ValId, val: ValId) {
        match elem_ty {
            Ty::U8 | Ty::I8 | Ty::Bool => self.emit(SsaInst::MemStoreU8 { ptr, idx, val }),
            Ty::U16 | Ty::I16 => self.emit(SsaInst::MemStoreU16 { ptr, idx, val }),
            Ty::U32 | Ty::I32 | Ty::RefinedUsize { .. } => self.emit(SsaInst::MemStoreU32 { ptr, idx, val }),
            Ty::F32 => self.emit(SsaInst::MemStoreF32 { ptr, idx, val }),
            Ty::F64 => self.emit(SsaInst::MemStoreF64 { ptr, idx, val }),
            _ => self.emit(SsaInst::MemStoreU64 { ptr, idx, val }),
        }
    }

    pub(super) fn lower_data_ptr(&mut self, expr: &Expr) -> Result<ValId, String> {
        if let Ok((base_ptr, base_word, _)) = self.lower_buf_loc(expr) {
            let w0 = self.const_i64(base_word);
            let data_p = self.new_val();
            self.emit(SsaInst::MemLoadU64 { dst: data_p, ptr: base_ptr, idx: w0 });
            return Ok(data_p);
        }
        if let Some((sptr, word_off, _, _)) = self.lower_array_field_loc(expr) {
            return Ok(self.lower_buf_hdr_ptr(sptr, word_off));
        }
        if let ExprKind::Var(name) = &expr.kind {
            if let Some(VarLoc::Slice(ptr_slot, _, _) | VarLoc::ArrayPtr(ptr_slot, _)) =
                self.vars.get(name).cloned()
            {
                let pty = self.slots[ptr_slot.0 as usize];
                let ptr = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: ptr, slot: ptr_slot, ty: pty });
                return Ok(ptr);
            }
        }
        let (p, _) = self.lower_slice_expr(expr)?;
        Ok(p)
    }

    /// Resolve a `Buf<T>` expression to `(base_ptr, base_word_off, elem_ty)`:
    /// - Standalone `VarLoc::Buf`: `base_ptr` points to 24-byte stack `[data_ptr, len, cap]`, `base_word_off = 0`.
    /// - Struct field `s.buf`: `base_ptr` is `s`'s struct pointer, `base_word_off` is `s.buf`'s inline 3-word offset!
    pub(super) fn lower_buf_loc(&mut self, expr: &Expr) -> Result<(ValId, u64, Ty), String> {
        match &expr.kind {
            ExprKind::Var(name) => match self.vars.get(name).cloned() {
                Some(VarLoc::Buf(slot, elem_ty)) => {
                    let hdr = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: hdr, slot, ty: SsaTy::I64 });
                    Ok((hdr, 0, elem_ty))
                }
                _ => Err(format!("`{name}` is not a `Buf<T>`")),
            },
            ExprKind::Field { base, field } => {
                let Ty::Struct(st_name) = self.infer_expr_ty(base) else {
                    return Err("buf field base is not a struct".to_string());
                };
                let sinfo = self.checked.structs[&st_name].clone();
                let (fi, (_, fty, _)) = sinfo
                    .fields
                    .iter()
                    .enumerate()
                    .find(|(_, (n, _, _))| n == field)
                    .ok_or_else(|| format!("unknown field `{st_name}.{field}`"))?;
                let Ty::Buf(elem_ty) = fty else {
                    return Err(format!("field `{st_name}.{field}` is not a `Buf<T>`"));
                };
                let word_off = struct_field_off(self.checked, &st_name, fi);
                let sptr = self.lower_struct_base_ptr(base, &st_name)?;
                Ok((sptr, word_off.word(), (**elem_ty).clone()))
            }
            ExprKind::Index { base, index } => {
                let (ep, ety) = self.lower_index_elem_ptr(base, index)?;
                let Ty::Buf(elem_ty) = ety else {
                    return Err("indexed element is not a `Buf<T>`".to_string());
                };
                Ok((ep, 0, *elem_ty))
            }
            ExprKind::Deref(inner) => {
                let Ty::Box(box_inner) = self.infer_expr_ty(inner) else {
                    return Err("deref receiver is not a `Box<Buf<T>>`".to_string());
                };
                let Ty::Buf(elem_ty) = *box_inner else {
                    return Err("deref inner is not a `Buf<T>`".to_string());
                };
                let bp = self.lower_expr_scalar(inner)?.ok_or("box deref buf void")?;
                Ok((bp, 0, *elem_ty))
            }
            _ => Err("receiver is not a `Buf<T>`".to_string()),
        }
    }

    pub(super) fn lower_buf_hdr_ptr(&mut self, base_ptr: ValId, off: impl Into<MemOff>) -> ValId {
        let off = off.into().bytes;
        if off == 0 {
            base_ptr
        } else {
            let off_bytes = self.const_i64(off);
            let p = self.new_val();
            self.emit(SsaInst::BinOp {
                dst: p,
                op: SsaBinOp::Add,
                lhs: base_ptr,
                rhs: off_bytes,
            });
            p
        }
    }

    /// Initialize an unboxed 3-word `[data_ptr, len, cap]` `Buf<T>` directly into
    /// `dst_ptr[base_word .. base_word + 3]` with ZERO heap header allocation!
    pub(super) fn lower_buf_ctor_into(
        &mut self,
        callee: &str,
        args: &[CallArg],
        elem_ty: &Ty,
        dst_ptr: ValId,
        base_word: u64,
    ) -> Result<(), String> {
        let esz = self.buf_elem_bytes(elem_ty);
        let is_zeros = callee.ends_with("::zeros");
        let is_with_cap = callee.ends_with("::with_cap");

        let dst_slot = self.new_slot(SsaTy::I64);
        self.emit(SsaInst::SlotStore { slot: dst_slot, val: dst_ptr });

        let cap_slot = self.new_slot(SsaTy::I64);
        let len_slot = self.new_slot(SsaTy::I64);
        if is_zeros || is_with_cap {
            let n_v = self.lower_expr_scalar(&args[0].expr)?.ok_or("buf ctor arg void")?;
            let len_v = if is_zeros { n_v } else { self.const_i64(0) };
            self.emit(SsaInst::SlotStore { slot: len_slot, val: len_v });
            self.emit(SsaInst::SlotStore { slot: cap_slot, val: n_v });
            let c1 = self.const_i64(1);
            let cmp = self.new_val();
            self.emit(SsaInst::BinOp { dst: cmp, op: SsaBinOp::Lt, lhs: n_v, rhs: c1 });
            let fix_bb = self.new_block(false);
            let cont_bb = self.new_block(false);
            self.terminate(Terminator::Branch {
                cond: cmp,
                then_bb: fix_bb,
                then_args: Vec::new(),
                else_bb: cont_bb,
                else_args: Vec::new(),
            });
            self.cur_bb = fix_bb;
            let c1b = self.const_i64(1);
            self.emit(SsaInst::SlotStore { slot: cap_slot, val: c1b });
            self.terminate(Terminator::Jump { target: cont_bb, args: Vec::new() });
            self.cur_bb = cont_bb;
        } else {
            let c8 = self.const_i64(8);
            let c0 = self.const_i64(0);
            self.emit(SsaInst::SlotStore { slot: cap_slot, val: c8 });
            self.emit(SsaInst::SlotStore { slot: len_slot, val: c0 });
        }

        let cap_v = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: cap_v, slot: cap_slot, ty: SsaTy::I64 });
        let checked = is_zeros || is_with_cap;
        if checked && !matches!(args[0].expr.kind, ExprKind::Int(n) if n <= MAX_BUF_CAP as u128) {
            let max = self.const_i64(MAX_BUF_CAP);
            let fits = self.new_val();
            self.emit(SsaInst::BinOp { dst: fits, op: SsaBinOp::Le, lhs: cap_v, rhs: max });
            self.emit_req_check(fits);
        }
        let data_p = self.new_val();
        if is_zeros {
            let cs = self.const_i64(esz);
            self.emit(SsaInst::AllocZero { dst: data_p, count: cap_v, elem_size: cs });
        } else {
            let bytes = if esz == 1 {
                cap_v
            } else {
                let cs = self.const_i64(esz);
                let b = self.new_val();
                self.emit(SsaInst::BinOp { dst: b, op: SsaBinOp::Mul, lhs: cap_v, rhs: cs });
                b
            };
            self.emit(SsaInst::Alloc { dst: data_p, size: bytes });
        }
        // A failed allocation is a null pointer: with a large length, `b[i]` could reach any address.
        // The WebAssembly allocator traps itself.
        if checked && self.target.arch != TargetArch::Wasm32 {
            let zero = self.const_i64(0);
            let ok = self.new_val();
            self.emit(SsaInst::BinOp { dst: ok, op: SsaBinOp::Ne, lhs: data_p, rhs: zero });
            self.emit_req_check(ok);
        }
        let data_slot = self.new_slot(SsaTy::I64);
        self.emit(SsaInst::SlotStore { slot: data_slot, val: data_p });

        let w0 = self.const_i64(base_word);
        let w1 = self.const_i64(base_word + 1);
        let w2 = self.const_i64(base_word + 2);
        let dp = self.new_val();
        let lv = self.new_val();
        let cv = self.new_val();
        let bp = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: dp, slot: data_slot, ty: SsaTy::I64 });
        self.emit(SsaInst::SlotLoad { dst: lv, slot: len_slot, ty: SsaTy::I64 });
        self.emit(SsaInst::SlotLoad { dst: cv, slot: cap_slot, ty: SsaTy::I64 });
        self.emit(SsaInst::SlotLoad { dst: bp, slot: dst_slot, ty: SsaTy::I64 });
        self.emit(SsaInst::MemStoreU64 { ptr: bp, idx: w0, val: dp });
        self.emit(SsaInst::MemStoreU64 { ptr: bp, idx: w1, val: lv });
        self.emit(SsaInst::MemStoreU64 { ptr: bp, idx: w2, val: cv });
        Ok(())
    }

    pub(super) fn lower_buf_ctor(&mut self, callee: &str, args: &[CallArg], elem_ty: &Ty) -> Result<ValId, String> {
        let hdr = self.new_val();
        self.emit(SsaInst::Alloca { dst: hdr, bytes: 24 });
        let hdr_slot = self.new_slot(SsaTy::I64);
        self.emit(SsaInst::SlotStore { slot: hdr_slot, val: hdr });
        self.lower_buf_ctor_into(callee, args, elem_ty, hdr, 0)?;
        let out_hdr = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: out_hdr, slot: hdr_slot, ty: SsaTy::I64 });
        Ok(out_hdr)
    }

    pub(super) fn emit_buf_ensure_cap(&mut self, hdr_slot: SlotId, elem_ty: &Ty, need_slot: SlotId) {
        let esz = self.buf_elem_bytes(elem_ty);
        let c2 = self.const_i64(2);

        let hdr0 = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: hdr0, slot: hdr_slot, ty: SsaTy::I64 });
        let cap0 = self.new_val();
        self.emit(SsaInst::MemLoadU64 { dst: cap0, ptr: hdr0, idx: c2 });
        let need0 = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: need0, slot: need_slot, ty: SsaTy::I64 });

        let need_grow = self.new_val();
        self.emit(SsaInst::BinOp { dst: need_grow, op: SsaBinOp::Gt, lhs: need0, rhs: cap0 });
        let grow_bb = self.new_block(false);
        let done_bb = self.new_block(false);
        self.terminate(Terminator::Branch {
            cond: need_grow,
            then_bb: grow_bb,
            then_args: Vec::new(),
            else_bb: done_bb,
            else_args: Vec::new(),
        });

        // Cold slow path: call shared outlined `__flint_buf_grow(hdr, need, esz)`.
        self.cur_bb = grow_bb;
        let hdr1 = self.new_val();
        let need1 = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: hdr1, slot: hdr_slot, ty: SsaTy::I64 });
        self.emit(SsaInst::SlotLoad { dst: need1, slot: need_slot, ty: SsaTy::I64 });
        let esz_v = self.const_i64(esz);
        self.emit(SsaInst::Call {
            dst: None,
            callee: "__flint_buf_grow".to_string(),
            args: vec![hdr1, need1, esz_v],
            ret_ty: SsaTy::Void,
        });
        self.terminate(Terminator::Jump { target: done_bb, args: Vec::new() });

        self.cur_bb = done_bb;
    }

    pub(super) fn lower_buf_method(
        &mut self,
        hdr: ValId,
        elem_ty: &Ty,
        method: &str,
        args: &[CallArg],
    ) -> Result<Option<ValId>, String> {
        let hdr_slot = self.new_slot(SsaTy::I64);
        self.emit(SsaInst::SlotStore { slot: hdr_slot, val: hdr });
        let c0 = self.const_i64(0);
        let c1 = self.const_i64(1);
        let elem_ssa_ty = ty_to_ssa_scalar(elem_ty);

        match method {
            "push" => {
                if args[0].mode == ArgMode::Move || ty_is_linear_checked(self.checked, elem_ty) {
                    if let ExprKind::Var(vn) = &args[0].expr.kind {
                        self.mark_moved(vn);
                    }
                }
                if matches!(elem_ty, Ty::Struct(_) | Ty::Enum(_) | Ty::Buf(_) | Ty::I128 | Ty::U128) {
                    let esz = self.buf_elem_bytes(elem_ty);
                    let tmp = self.new_val();
                    self.emit(SsaInst::Alloca { dst: tmp, bytes: (esz as u32).next_multiple_of(8).max(8) });
                    let tmp_slot = self.new_slot(SsaTy::Ptr);
                    self.emit(SsaInst::SlotStore { slot: tmp_slot, val: tmp });
                    self.store_expr_into_mem(&args[0].expr, elem_ty, tmp, 0)?;
                    let h0 = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: h0, slot: hdr_slot, ty: SsaTy::I64 });
                    let cur_len = self.new_val();
                    self.emit(SsaInst::MemLoadU64 { dst: cur_len, ptr: h0, idx: c1 });
                    let need = self.new_val();
                    self.emit(SsaInst::BinOp { dst: need, op: SsaBinOp::Add, lhs: cur_len, rhs: c1 });
                    let need_slot = self.new_slot(SsaTy::I64);
                    self.emit(SsaInst::SlotStore { slot: need_slot, val: need });
                    self.emit_buf_ensure_cap(hdr_slot, elem_ty, need_slot);

                    let h2 = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: h2, slot: hdr_slot, ty: SsaTy::I64 });
                    let dp = self.new_val();
                    let l2 = self.new_val();
                    let src_p = self.new_val();
                    self.emit(SsaInst::MemLoadU64 { dst: dp, ptr: h2, idx: c0 });
                    self.emit(SsaInst::MemLoadU64 { dst: l2, ptr: h2, idx: c1 });
                    self.emit(SsaInst::SlotLoad { dst: src_p, slot: tmp_slot, ty: SsaTy::Ptr });
                    let dst_p = self.emit_elem_ptr(dp, l2, elem_ty);
                    self.emit_copy_value(dst_p, src_p, elem_ty);
                    let l3 = self.new_val();
                    self.emit(SsaInst::BinOp { dst: l3, op: SsaBinOp::Add, lhs: l2, rhs: c1 });
                    self.emit(SsaInst::MemStoreU64 { ptr: h2, idx: c1, val: l3 });
                    return Ok(None);
                }
                let val = self.lower_expr_typed(&args[0].expr, Some(elem_ssa_ty))?.ok_or("push val void")?;
                let val_slot = self.new_slot(elem_ssa_ty);
                self.emit(SsaInst::SlotStore { slot: val_slot, val });
                let cur_len = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: cur_len, ptr: hdr, idx: c1 });
                let need = self.new_val();
                self.emit(SsaInst::BinOp { dst: need, op: SsaBinOp::Add, lhs: cur_len, rhs: c1 });
                let need_slot = self.new_slot(SsaTy::I64);
                self.emit(SsaInst::SlotStore { slot: need_slot, val: need });
                self.emit_buf_ensure_cap(hdr_slot, elem_ty, need_slot);

                let h2 = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: h2, slot: hdr_slot, ty: SsaTy::I64 });
                let dp = self.new_val();
                let l2 = self.new_val();
                let v2 = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: dp, ptr: h2, idx: c0 });
                self.emit(SsaInst::MemLoadU64 { dst: l2, ptr: h2, idx: c1 });
                self.emit(SsaInst::SlotLoad { dst: v2, slot: val_slot, ty: elem_ssa_ty });
                self.emit_typed_store(elem_ty, dp, l2, v2);
                let l3 = self.new_val();
                self.emit(SsaInst::BinOp { dst: l3, op: SsaBinOp::Add, lhs: l2, rhs: c1 });
                self.emit(SsaInst::MemStoreU64 { ptr: h2, idx: c1, val: l3 });
                Ok(None)
            }
            "pop" => {
                let res_slot = self.new_slot(elem_ssa_ty);
                let zero_v = self.const_zero(elem_ssa_ty);
                self.emit(SsaInst::SlotStore { slot: res_slot, val: zero_v });
                let l0 = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: l0, ptr: hdr, idx: c1 });
                let has = self.new_val();
                self.emit(SsaInst::BinOp { dst: has, op: SsaBinOp::Gt, lhs: l0, rhs: c0 });
                let pop_bb = self.new_block(false);
                let done_bb = self.new_block(false);
                self.terminate(Terminator::Branch {
                    cond: has,
                    then_bb: pop_bb,
                    then_args: Vec::new(),
                    else_bb: done_bb,
                    else_args: Vec::new(),
                });
                self.cur_bb = pop_bb;
                let h2 = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: h2, slot: hdr_slot, ty: SsaTy::I64 });
                let l1 = self.new_val();
                let dp = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: l1, ptr: h2, idx: c1 });
                self.emit(SsaInst::MemLoadU64 { dst: dp, ptr: h2, idx: c0 });
                let nl = self.new_val();
                self.emit(SsaInst::BinOp { dst: nl, op: SsaBinOp::Sub, lhs: l1, rhs: c1 });
                self.emit(SsaInst::MemStoreU64 { ptr: h2, idx: c1, val: nl });
                let ev = self.emit_typed_load(elem_ty, dp, nl);
                self.emit(SsaInst::SlotStore { slot: res_slot, val: ev });
                self.terminate(Terminator::Jump { target: done_bb, args: Vec::new() });
                self.cur_bb = done_bb;
                let out = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: out, slot: res_slot, ty: elem_ssa_ty });
                Ok(Some(out))
            }
            "clear" => {
                if ty_is_linear_checked(self.checked, elem_ty) {
                    let helper = drop_helper_name(elem_ty);
                    let iv_slot = self.new_slot(SsaTy::I64);
                    self.emit(SsaInst::SlotStore { slot: iv_slot, val: c0 });
                    let fl_hdr = self.new_block(true);
                    let fl_body = self.new_block(false);
                    let fl_exit = self.new_block(false);
                    self.terminate(Terminator::Jump { target: fl_hdr, args: Vec::new() });
                    self.cur_bb = fl_hdr;
                    let h2 = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: h2, slot: hdr_slot, ty: SsaTy::I64 });
                    let lv = self.new_val();
                    self.emit(SsaInst::MemLoadU64 { dst: lv, ptr: h2, idx: c1 });
                    let iv = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: iv, slot: iv_slot, ty: SsaTy::I64 });
                    let cond = self.new_val();
                    self.emit(SsaInst::BinOp { dst: cond, op: SsaBinOp::Lt, lhs: iv, rhs: lv });
                    self.terminate(Terminator::Branch {
                        cond,
                        then_bb: fl_body,
                        then_args: Vec::new(),
                        else_bb: fl_exit,
                        else_args: Vec::new(),
                    });
                    self.cur_bb = fl_body;
                    let h3 = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: h3, slot: hdr_slot, ty: SsaTy::I64 });
                    let dp = self.new_val();
                    self.emit(SsaInst::MemLoadU64 { dst: dp, ptr: h3, idx: c0 });
                    let iv2 = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: iv2, slot: iv_slot, ty: SsaTy::I64 });
                    let ep = self.emit_elem_ptr(dp, iv2, elem_ty);
                    self.emit(SsaInst::Call {
                        dst: None,
                        callee: helper,
                        args: vec![ep],
                        ret_ty: SsaTy::Void,
                    });
                    let nxt = self.new_val();
                    self.emit(SsaInst::BinOp { dst: nxt, op: SsaBinOp::Add, lhs: iv2, rhs: c1 });
                    self.emit(SsaInst::SlotStore { slot: iv_slot, val: nxt });
                    self.terminate(Terminator::Jump { target: fl_hdr, args: Vec::new() });
                    self.cur_bb = fl_exit;
                }
                let h_end = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: h_end, slot: hdr_slot, ty: SsaTy::I64 });
                self.emit(SsaInst::MemStoreU64 { ptr: h_end, idx: c1, val: c0 });
                Ok(None)
            }
            "fill" => {
                let esz = self.buf_elem_bytes(elem_ty);
                if matches!(elem_ty, Ty::Struct(_) | Ty::Enum(_) | Ty::I128 | Ty::U128) {
                    let tmp = self.new_val();
                    self.emit(SsaInst::Alloca { dst: tmp, bytes: (esz as u32).next_multiple_of(8).max(16) });
                    let tmp_slot = self.new_slot(SsaTy::Ptr);
                    self.emit(SsaInst::SlotStore { slot: tmp_slot, val: tmp });
                    self.store_expr_into_mem(&args[0].expr, elem_ty, tmp, 0)?;
                    let iv_slot = self.new_slot(SsaTy::I64);
                    self.emit(SsaInst::SlotStore { slot: iv_slot, val: c0 });
                    let fl_hdr = self.new_block(true);
                    let fl_body = self.new_block(false);
                    let fl_exit = self.new_block(false);
                    self.terminate(Terminator::Jump { target: fl_hdr, args: Vec::new() });
                    self.cur_bb = fl_hdr;
                    let h2 = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: h2, slot: hdr_slot, ty: SsaTy::I64 });
                    let lv = self.new_val();
                    self.emit(SsaInst::MemLoadU64 { dst: lv, ptr: h2, idx: c1 });
                    let iv = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: iv, slot: iv_slot, ty: SsaTy::I64 });
                    let cond = self.new_val();
                    self.emit(SsaInst::BinOp { dst: cond, op: SsaBinOp::Lt, lhs: iv, rhs: lv });
                    self.terminate(Terminator::Branch {
                        cond,
                        then_bb: fl_body,
                        then_args: Vec::new(),
                        else_bb: fl_exit,
                        else_args: Vec::new(),
                    });
                    self.cur_bb = fl_body;
                    let h3 = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: h3, slot: hdr_slot, ty: SsaTy::I64 });
                    let dp = self.new_val();
                    self.emit(SsaInst::MemLoadU64 { dst: dp, ptr: h3, idx: c0 });
                    let iv2 = self.new_val();
                    let src_p = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: iv2, slot: iv_slot, ty: SsaTy::I64 });
                    self.emit(SsaInst::SlotLoad { dst: src_p, slot: tmp_slot, ty: SsaTy::Ptr });
                    let dst_p = self.emit_elem_ptr(dp, iv2, elem_ty);
                    self.emit_copy_value(dst_p, src_p, elem_ty);
                    let nxt = self.new_val();
                    self.emit(SsaInst::BinOp { dst: nxt, op: SsaBinOp::Add, lhs: iv2, rhs: c1 });
                    self.emit(SsaInst::SlotStore { slot: iv_slot, val: nxt });
                    self.terminate(Terminator::Jump { target: fl_hdr, args: Vec::new() });
                    self.cur_bb = fl_exit;
                    return Ok(None);
                }
                let is_lit_zero = matches!(args[0].expr.kind, ExprKind::Int(0) | ExprKind::Float(0, _));
                let val = self.lower_expr_typed(&args[0].expr, Some(elem_ssa_ty))?.ok_or("fill val void")?;
                if esz == 1 || is_lit_zero {
                    let byte_v = if is_lit_zero { c0 } else { val };
                    let val_slot = self.new_slot(SsaTy::I64);
                    self.emit(SsaInst::SlotStore { slot: val_slot, val: byte_v });
                    let h2 = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: h2, slot: hdr_slot, ty: SsaTy::I64 });
                    let lv = self.new_val();
                    self.emit(SsaInst::MemLoadU64 { dst: lv, ptr: h2, idx: c1 });
                    let has = self.new_val();
                    self.emit(SsaInst::BinOp { dst: has, op: SsaBinOp::Gt, lhs: lv, rhs: c0 });
                    let set_bb = self.new_block(false);
                    let done_bb = self.new_block(false);
                    self.terminate(Terminator::Branch {
                        cond: has,
                        then_bb: set_bb,
                        then_args: Vec::new(),
                        else_bb: done_bb,
                        else_args: Vec::new(),
                    });
                    self.cur_bb = set_bb;
                    let h3 = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: h3, slot: hdr_slot, ty: SsaTy::I64 });
                    let dp = self.new_val();
                    let lv2 = self.new_val();
                    let bv = self.new_val();
                    self.emit(SsaInst::MemLoadU64 { dst: dp, ptr: h3, idx: c0 });
                    self.emit(SsaInst::MemLoadU64 { dst: lv2, ptr: h3, idx: c1 });
                    self.emit(SsaInst::SlotLoad { dst: bv, slot: val_slot, ty: SsaTy::I64 });
                    let nbytes = if esz == 1 {
                        lv2
                    } else {
                        let cs = self.const_i64(esz);
                        let nb = self.new_val();
                        self.emit(SsaInst::BinOp { dst: nb, op: SsaBinOp::Mul, lhs: lv2, rhs: cs });
                        nb
                    };
                    self.emit(SsaInst::MemSet { dst_ptr: dp, byte_val: bv, bytes: nbytes });
                    self.terminate(Terminator::Jump { target: done_bb, args: Vec::new() });
                    self.cur_bb = done_bb;
                    return Ok(None);
                }
                let val_slot = self.new_slot(elem_ssa_ty);
                self.emit(SsaInst::SlotStore { slot: val_slot, val });
                let iv_slot = self.new_slot(SsaTy::I64);
                self.emit(SsaInst::SlotStore { slot: iv_slot, val: c0 });
                let fl_hdr = self.new_block(true);
                let fl_body = self.new_block(false);
                let fl_exit = self.new_block(false);
                self.terminate(Terminator::Jump { target: fl_hdr, args: Vec::new() });
                self.cur_bb = fl_hdr;
                let h2 = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: h2, slot: hdr_slot, ty: SsaTy::I64 });
                let lv = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: lv, ptr: h2, idx: c1 });
                let iv = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: iv, slot: iv_slot, ty: SsaTy::I64 });
                let cond = self.new_val();
                self.emit(SsaInst::BinOp { dst: cond, op: SsaBinOp::Lt, lhs: iv, rhs: lv });
                self.terminate(Terminator::Branch {
                    cond,
                    then_bb: fl_body,
                    then_args: Vec::new(),
                    else_bb: fl_exit,
                    else_args: Vec::new(),
                });
                self.cur_bb = fl_body;
                let h3 = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: h3, slot: hdr_slot, ty: SsaTy::I64 });
                let dp = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: dp, ptr: h3, idx: c0 });
                let iv2 = self.new_val();
                let v2 = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: iv2, slot: iv_slot, ty: SsaTy::I64 });
                self.emit(SsaInst::SlotLoad { dst: v2, slot: val_slot, ty: elem_ssa_ty });
                self.emit_typed_store(elem_ty, dp, iv2, v2);
                let nxt = self.new_val();
                self.emit(SsaInst::BinOp { dst: nxt, op: SsaBinOp::Add, lhs: iv2, rhs: c1 });
                self.emit(SsaInst::SlotStore { slot: iv_slot, val: nxt });
                self.terminate(Terminator::Jump { target: fl_hdr, args: Vec::new() });
                self.cur_bb = fl_exit;
                Ok(None)
            }
            "resize" => {
                let esz = self.buf_elem_bytes(elem_ty);
                if matches!(elem_ty, Ty::Struct(_) | Ty::Enum(_) | Ty::I128 | Ty::U128) {
                    let nlen = self.lower_expr_scalar(&args[0].expr)?.ok_or("resize len void")?;
                    let nlen_slot = self.new_slot(SsaTy::I64);
                    self.emit(SsaInst::SlotStore { slot: nlen_slot, val: nlen });
                    let tmp = self.new_val();
                    self.emit(SsaInst::Alloca { dst: tmp, bytes: (esz as u32).next_multiple_of(8).max(16) });
                    let tmp_slot = self.new_slot(SsaTy::Ptr);
                    self.emit(SsaInst::SlotStore { slot: tmp_slot, val: tmp });
                    self.store_expr_into_mem(&args[1].expr, elem_ty, tmp, 0)?;
                    self.emit_buf_ensure_cap(hdr_slot, elem_ty, nlen_slot);
                    let h2 = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: h2, slot: hdr_slot, ty: SsaTy::I64 });
                    let old_l = self.new_val();
                    self.emit(SsaInst::MemLoadU64 { dst: old_l, ptr: h2, idx: c1 });
                    let iv_slot = self.new_slot(SsaTy::I64);
                    self.emit(SsaInst::SlotStore { slot: iv_slot, val: old_l });
                    let fl_hdr = self.new_block(true);
                    let fl_body = self.new_block(false);
                    let fl_exit = self.new_block(false);
                    self.terminate(Terminator::Jump { target: fl_hdr, args: Vec::new() });
                    self.cur_bb = fl_hdr;
                    let iv = self.new_val();
                    let nl = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: iv, slot: iv_slot, ty: SsaTy::I64 });
                    self.emit(SsaInst::SlotLoad { dst: nl, slot: nlen_slot, ty: SsaTy::I64 });
                    let cond = self.new_val();
                    self.emit(SsaInst::BinOp { dst: cond, op: SsaBinOp::Lt, lhs: iv, rhs: nl });
                    self.terminate(Terminator::Branch {
                        cond,
                        then_bb: fl_body,
                        then_args: Vec::new(),
                        else_bb: fl_exit,
                        else_args: Vec::new(),
                    });
                    self.cur_bb = fl_body;
                    let h3 = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: h3, slot: hdr_slot, ty: SsaTy::I64 });
                    let dp = self.new_val();
                    self.emit(SsaInst::MemLoadU64 { dst: dp, ptr: h3, idx: c0 });
                    let iv2 = self.new_val();
                    let src_p = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: iv2, slot: iv_slot, ty: SsaTy::I64 });
                    self.emit(SsaInst::SlotLoad { dst: src_p, slot: tmp_slot, ty: SsaTy::Ptr });
                    let dst_p = self.emit_elem_ptr(dp, iv2, elem_ty);
                    self.emit_copy_value(dst_p, src_p, elem_ty);
                    let nxt = self.new_val();
                    self.emit(SsaInst::BinOp { dst: nxt, op: SsaBinOp::Add, lhs: iv2, rhs: c1 });
                    self.emit(SsaInst::SlotStore { slot: iv_slot, val: nxt });
                    self.terminate(Terminator::Jump { target: fl_hdr, args: Vec::new() });
                    self.cur_bb = fl_exit;
                    let h4 = self.new_val();
                    let nl2 = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: h4, slot: hdr_slot, ty: SsaTy::I64 });
                    self.emit(SsaInst::SlotLoad { dst: nl2, slot: nlen_slot, ty: SsaTy::I64 });
                    self.emit(SsaInst::MemStoreU64 { ptr: h4, idx: c1, val: nl2 });
                    return Ok(None);
                }
                let is_lit_zero = matches!(args[1].expr.kind, ExprKind::Int(0) | ExprKind::Float(0, _));
                let nlen = self.lower_expr_scalar(&args[0].expr)?.ok_or("resize len void")?;
                let fill = self.lower_expr_typed(&args[1].expr, Some(elem_ssa_ty))?.ok_or("resize fill void")?;
                let nlen_slot = self.new_slot(SsaTy::I64);
                let fill_slot = self.new_slot(if esz == 1 || is_lit_zero { SsaTy::I64 } else { elem_ssa_ty });
                self.emit(SsaInst::SlotStore { slot: nlen_slot, val: nlen });
                self.emit(SsaInst::SlotStore { slot: fill_slot, val: if is_lit_zero { c0 } else { fill } });
                self.emit_buf_ensure_cap(hdr_slot, elem_ty, nlen_slot);

                let h2 = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: h2, slot: hdr_slot, ty: SsaTy::I64 });
                let old_l = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: old_l, ptr: h2, idx: c1 });
                if esz == 1 || is_lit_zero {
                    let old_l_slot = self.new_slot(SsaTy::I64);
                    self.emit(SsaInst::SlotStore { slot: old_l_slot, val: old_l });
                    let nl = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: nl, slot: nlen_slot, ty: SsaTy::I64 });
                    let growing = self.new_val();
                    self.emit(SsaInst::BinOp { dst: growing, op: SsaBinOp::Gt, lhs: nl, rhs: old_l });
                    let set_bb = self.new_block(false);
                    let done_bb = self.new_block(false);
                    self.terminate(Terminator::Branch {
                        cond: growing,
                        then_bb: set_bb,
                        then_args: Vec::new(),
                        else_bb: done_bb,
                        else_args: Vec::new(),
                    });
                    self.cur_bb = set_bb;
                    let h3 = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: h3, slot: hdr_slot, ty: SsaTy::I64 });
                    let dp = self.new_val();
                    self.emit(SsaInst::MemLoadU64 { dst: dp, ptr: h3, idx: c0 });
                    let ol2 = self.new_val();
                    let nl2 = self.new_val();
                    let fv = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: ol2, slot: old_l_slot, ty: SsaTy::I64 });
                    self.emit(SsaInst::SlotLoad { dst: nl2, slot: nlen_slot, ty: SsaTy::I64 });
                    self.emit(SsaInst::SlotLoad { dst: fv, slot: fill_slot, ty: SsaTy::I64 });
                    let diff = self.new_val();
                    self.emit(SsaInst::BinOp { dst: diff, op: SsaBinOp::Sub, lhs: nl2, rhs: ol2 });
                    let (dst_off, nbytes) = if esz == 1 {
                        (ol2, diff)
                    } else {
                        let cs = self.const_i64(esz);
                        let off = self.new_val();
                        let nb = self.new_val();
                        self.emit(SsaInst::BinOp { dst: off, op: SsaBinOp::Mul, lhs: ol2, rhs: cs });
                        self.emit(SsaInst::BinOp { dst: nb, op: SsaBinOp::Mul, lhs: diff, rhs: cs });
                        (off, nb)
                    };
                    let dst_p = self.new_val();
                    self.emit(SsaInst::BinOp { dst: dst_p, op: SsaBinOp::Add, lhs: dp, rhs: dst_off });
                    self.emit(SsaInst::MemSet { dst_ptr: dst_p, byte_val: fv, bytes: nbytes });
                    self.terminate(Terminator::Jump { target: done_bb, args: Vec::new() });
                    self.cur_bb = done_bb;
                } else {
                    let iv_slot = self.new_slot(SsaTy::I64);
                    self.emit(SsaInst::SlotStore { slot: iv_slot, val: old_l });

                    let fl_hdr = self.new_block(true);
                    let fl_body = self.new_block(false);
                    let fl_exit = self.new_block(false);
                    self.terminate(Terminator::Jump { target: fl_hdr, args: Vec::new() });
                    self.cur_bb = fl_hdr;
                    let iv = self.new_val();
                    let nl = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: iv, slot: iv_slot, ty: SsaTy::I64 });
                    self.emit(SsaInst::SlotLoad { dst: nl, slot: nlen_slot, ty: SsaTy::I64 });
                    let cond = self.new_val();
                    self.emit(SsaInst::BinOp { dst: cond, op: SsaBinOp::Lt, lhs: iv, rhs: nl });
                    self.terminate(Terminator::Branch {
                        cond,
                        then_bb: fl_body,
                        then_args: Vec::new(),
                        else_bb: fl_exit,
                        else_args: Vec::new(),
                    });
                    self.cur_bb = fl_body;
                    let h3 = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: h3, slot: hdr_slot, ty: SsaTy::I64 });
                    let dp = self.new_val();
                    self.emit(SsaInst::MemLoadU64 { dst: dp, ptr: h3, idx: c0 });
                    let iv2 = self.new_val();
                    let fv = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: iv2, slot: iv_slot, ty: SsaTy::I64 });
                    self.emit(SsaInst::SlotLoad { dst: fv, slot: fill_slot, ty: elem_ssa_ty });
                    self.emit_typed_store(elem_ty, dp, iv2, fv);
                    let nxt = self.new_val();
                    self.emit(SsaInst::BinOp { dst: nxt, op: SsaBinOp::Add, lhs: iv2, rhs: c1 });
                    self.emit(SsaInst::SlotStore { slot: iv_slot, val: nxt });
                    self.terminate(Terminator::Jump { target: fl_hdr, args: Vec::new() });
                    self.cur_bb = fl_exit;
                }

                let h4 = self.new_val();
                let nl2 = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: h4, slot: hdr_slot, ty: SsaTy::I64 });
                self.emit(SsaInst::SlotLoad { dst: nl2, slot: nlen_slot, ty: SsaTy::I64 });
                self.emit(SsaInst::MemStoreU64 { ptr: h4, idx: c1, val: nl2 });
                Ok(None)
            }
            "extend_slice" => {
                let esz = self.buf_elem_bytes(elem_ty);
                let (sp, sl) = self.lower_slice_expr(&args[0].expr)?;
                let sp_slot = self.new_slot(SsaTy::I64);
                let sl_slot = self.new_slot(SsaTy::I64);
                self.emit(SsaInst::SlotStore { slot: sp_slot, val: sp });
                self.emit(SsaInst::SlotStore { slot: sl_slot, val: sl });

                let cur_l = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: cur_l, ptr: hdr, idx: c1 });
                let base_slot = self.new_slot(SsaTy::I64);
                self.emit(SsaInst::SlotStore { slot: base_slot, val: cur_l });
                let need = self.new_val();
                self.emit(SsaInst::BinOp { dst: need, op: SsaBinOp::Add, lhs: cur_l, rhs: sl });
                let need_slot = self.new_slot(SsaTy::I64);
                self.emit(SsaInst::SlotStore { slot: need_slot, val: need });
                self.emit_buf_ensure_cap(hdr_slot, elem_ty, need_slot);

                let sl_chk = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: sl_chk, slot: sl_slot, ty: SsaTy::I64 });
                let has = self.new_val();
                self.emit(SsaInst::BinOp { dst: has, op: SsaBinOp::Gt, lhs: sl_chk, rhs: c0 });
                let cp_bb = self.new_block(false);
                let done_bb = self.new_block(false);
                self.terminate(Terminator::Branch {
                    cond: has,
                    then_bb: cp_bb,
                    then_args: Vec::new(),
                    else_bb: done_bb,
                    else_args: Vec::new(),
                });
                self.cur_bb = cp_bb;
                let h3 = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: h3, slot: hdr_slot, ty: SsaTy::I64 });
                let dp = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: dp, ptr: h3, idx: c0 });
                let sp2 = self.new_val();
                let sl2 = self.new_val();
                let b2 = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: sp2, slot: sp_slot, ty: SsaTy::I64 });
                self.emit(SsaInst::SlotLoad { dst: sl2, slot: sl_slot, ty: SsaTy::I64 });
                self.emit(SsaInst::SlotLoad { dst: b2, slot: base_slot, ty: SsaTy::I64 });
                let (dst_off, nbytes) = if esz == 1 {
                    (b2, sl2)
                } else {
                    let cs = self.const_i64(esz);
                    let off = self.new_val();
                    let nb = self.new_val();
                    self.emit(SsaInst::BinOp { dst: off, op: SsaBinOp::Mul, lhs: b2, rhs: cs });
                    self.emit(SsaInst::BinOp { dst: nb, op: SsaBinOp::Mul, lhs: sl2, rhs: cs });
                    (off, nb)
                };
                let dst_p = self.new_val();
                self.emit(SsaInst::BinOp { dst: dst_p, op: SsaBinOp::Add, lhs: dp, rhs: dst_off });
                self.emit(SsaInst::MemCopy { dst_ptr: dst_p, src_ptr: sp2, bytes: nbytes });
                self.terminate(Terminator::Jump { target: done_bb, args: Vec::new() });
                self.cur_bb = done_bb;

                let h4 = self.new_val();
                let nd2 = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: h4, slot: hdr_slot, ty: SsaTy::I64 });
                self.emit(SsaInst::SlotLoad { dst: nd2, slot: need_slot, ty: SsaTy::I64 });
                self.emit(SsaInst::MemStoreU64 { ptr: h4, idx: c1, val: nd2 });
                Ok(None)
            }
            "free" => {
                // If element type is linear, invoke `__flint_drop__<Buf<T>>(hdr)` which drops all
                // remaining elements `0..len` cleanly and frees `data_ptr`; otherwise just free `data_ptr`!
                if ty_is_linear_checked(self.checked, elem_ty) {
                    let helper = drop_helper_name(&Ty::Buf(Box::new(elem_ty.clone())));
                    self.emit(SsaInst::Call {
                        dst: None,
                        callee: helper,
                        args: vec![hdr],
                        ret_ty: SsaTy::Void,
                    });
                } else {
                    let dp = self.new_val();
                    self.emit(SsaInst::MemLoadU64 { dst: dp, ptr: hdr, idx: c0 });
                    self.emit(SsaInst::Free { ptr: dp });
                }
                Ok(None)
            }
            _ => Err(format!("unsupported Buf method `{method}`")),
        }
    }

    pub(super) fn new_val(&mut self) -> ValId {
        let id = ValId(self.next_val);
        self.next_val += 1;
        id
    }

    pub(super) fn new_slot(&mut self, ty: SsaTy) -> SlotId {
        let id = SlotId(self.slots.len() as u32);
        self.slots.push(ty);
        self.slot_names.push(self.cur_let_name.clone());
        id
    }

    pub(super) fn new_block(&mut self, is_loop_header: bool) -> BlockId {
        let id = BlockId(self.blocks.len() as u32);
        self.blocks.push(SsaBlock {
            id,
            params: Vec::new(),
            insts: Vec::new(),
            term: Terminator::Return(None),
            is_loop_header,
            inline_exit: None,
        });
        id
    }

    pub(super) fn emit(&mut self, inst: SsaInst) {
        if let Some((dst, _)) = inst.dst() {
            if self.cur_span_start > 0 {
                self.val_spans.insert(dst.0, self.cur_span_start);
            }
            if let SsaInst::SlotLoad { slot, .. } = &inst {
                if let Some(Some(nm)) = self.slot_names.get(slot.0 as usize) {
                    self.val_hints.insert(dst.0, nm.clone());
                }
            } else if let Some(nm) = &self.cur_let_name {
                self.val_hints.entry(dst.0).or_insert_with(|| nm.clone());
            }
        }
        self.blocks[self.cur_bb.0 as usize].insts.push(inst);
    }

    pub(super) fn terminate(&mut self, term: Terminator) {
        self.blocks[self.cur_bb.0 as usize].term = term;
        self.terminated.insert(self.cur_bb);
    }

    pub(super) fn is_terminated(&self) -> bool {
        self.terminated.contains(&self.cur_bb)
    }

    pub(super) fn const_i64(&mut self, val: u64) -> ValId {
        let dst = self.new_val();
        self.emit(SsaInst::ConstI64 { dst, val });
        dst
    }

    pub(super) fn const_zero(&mut self, ty: SsaTy) -> ValId {
        let dst = self.new_val();
        match ty {
            SsaTy::F32 => self.emit(SsaInst::ConstF32 { dst, bits: 0 }),
            SsaTy::F64 => self.emit(SsaInst::ConstF64 { dst, bits: 0 }),
            _ => self.emit(SsaInst::ConstI64 { dst, val: 0 }),
        }
        dst
    }

    pub(super) fn pack_field_to_u64(&mut self, fty: &Ty, val: ValId) -> ValId {
        match fty {
            Ty::F32 => {
                let b = self.new_val();
                self.emit(SsaInst::FCast { dst: b, kind: SsaFCastKind::F32ToBits, val });
                b
            }
            Ty::F64 => {
                let b = self.new_val();
                self.emit(SsaInst::FCast { dst: b, kind: SsaFCastKind::F64ToBits, val });
                b
            }
            Ty::U8 | Ty::U16 | Ty::U32 | Ty::I8 | Ty::I16 | Ty::I32 => {
                self.emit_int_norm(val, fty)
            }
            _ => val,
        }
    }

    pub(super) fn unpack_field_from_u64(&mut self, fty: &Ty, val: ValId) -> ValId {
        match fty {
            Ty::F32 => {
                let f = self.new_val();
                self.emit(SsaInst::FCast { dst: f, kind: SsaFCastKind::BitsToF32, val });
                f
            }
            Ty::F64 => {
                let f = self.new_val();
                self.emit(SsaInst::FCast { dst: f, kind: SsaFCastKind::BitsToF64, val });
                f
            }
            _ => val,
        }
    }

    pub(super) fn infer_slice_elem_ty(&self, expr: &Expr) -> Ty {
        match self.infer_expr_ty(expr) {
            Ty::Buf(et) | Ty::Slice(et) | Ty::Array(et, _) => *et,
            Ty::SliceU8 | Ty::Str => Ty::U8,
            _ => Ty::U8,
        }
    }

    pub(super) fn intern_str(&mut self, s: &str) -> (ValId, ValId) {
        self.intern_bytes(s.as_bytes())
    }

    pub(super) fn intern_bytes(&mut self, bytes: &[u8]) -> (ValId, ValId) {
        let idx = self.rodata_strs.len() as u32;
        let len = bytes.len() as u64;
        self.rodata_strs.push(bytes.to_vec());
        let p = self.new_val();
        self.emit(SsaInst::StrPtr { dst: p, str_idx: idx });
        let l = self.const_i64(len);
        (p, l)
    }

    /// Intern a read-only constant byte blob (e.g. packed `const` array table), deduplicating
    /// identical blobs across the whole program so repeated references share one rodata copy.
    pub(super) fn intern_rodata_blob(&mut self, bytes: &[u8]) -> ValId {
        let idx = if let Some(pos) = self.rodata_strs.iter().position(|b| b.as_slice() == bytes) {
            pos as u32
        } else {
            let i = self.rodata_strs.len() as u32;
            self.rodata_strs.push(bytes.to_vec());
            i
        };
        let p = self.new_val();
        self.emit(SsaInst::StrPtr { dst: p, str_idx: idx });
        p
    }

    pub(super) fn eval_const_int_u128(&self, expr: &Expr) -> Option<u128> {
        if let Some(v) = untyped_int_value(expr) {
            return Some(v as u128);
        }
        match &expr.kind {
            ExprKind::Int(v) => Some(*v),
            ExprKind::Byte(b) => Some(*b as u128),
            ExprKind::Bool(b) => Some(if *b { 1 } else { 0 }),
            ExprKind::Neg(inner) => Some(0u128.wrapping_sub(self.eval_const_int_u128(inner)?)),
            ExprKind::Not(inner) => Some(!self.eval_const_int_u128(inner)?),
            ExprKind::Cast { expr: inner, ty } => {
                let v = self.eval_const_int_u128(inner)?;
                let dst = resolve_type_expr_ssa(ty, self.checked).unwrap_or_else(|| resolve_elem_ty(ty));
                Some(match dst {
                    Ty::U8 => (v as u8) as u128,
                    Ty::I8 => (v as i8) as i128 as u128,
                    Ty::U16 => (v as u16) as u128,
                    Ty::I16 => (v as i16) as i128 as u128,
                    Ty::U32 => (v as u32) as u128,
                    Ty::I32 => (v as i32) as i128 as u128,
                    Ty::U64 | Ty::Usize => (v as u64) as u128,
                    Ty::I64 | Ty::Isize => (v as i64) as i128 as u128,
                    _ => v,
                })
            }
            ExprKind::Var(cname) => {
                if self.vars.contains_key(cname) {
                    return None;
                }
                let (_, cexpr) = self.checked.consts.get(cname)?;
                self.eval_const_int_u128(cexpr)
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let l = self.eval_const_int_u128(lhs)?;
                let r = self.eval_const_int_u128(rhs)?;
                match op {
                    BinOp::Add => Some(l.wrapping_add(r)),
                    BinOp::Sub => Some(l.wrapping_sub(r)),
                    BinOp::Mul => Some(l.wrapping_mul(r)),
                    BinOp::BitAnd => Some(l & r),
                    BinOp::BitOr => Some(l | r),
                    BinOp::BitXor => Some(l ^ r),
                    // A value with the top bit set is negative or a large `u128`: do not guess.
                    _ if l > i128::MAX as u128 || r > i128::MAX as u128 => None,
                    BinOp::Div if r != 0 => Some(l / r),
                    BinOp::Mod if r != 0 => Some(l % r),
                    BinOp::Shl if r < 128 => Some(l << r),
                    BinOp::Shr if r < 128 => Some(l >> r),
                    _ => None,
                }
                .filter(|&v| {
                    // Keep only results that the run-time operation also gives (no wraparound).
                    let ty = self.infer_expr_ty(expr);
                    let sv = v as i128;
                    match (ty.int_bits(), ty.is_signed_int()) {
                        (Some(128) | None, _) => true,
                        (Some(b), true) => (-(1i128 << (b - 1))..1i128 << (b - 1)).contains(&sv),
                        (Some(b), false) => (0..1i128 << b).contains(&sv),
                    }
                })
            }
            _ => None,
        }
    }

    pub(super) fn eval_const_f64_bits(&self, expr: &Expr) -> Option<u64> {
        match &expr.kind {
            ExprKind::Float(bits, _) => Some(*bits),
            ExprKind::Int(v) => Some((*v as f64).to_bits()),
            ExprKind::Neg(inner) => Some(self.eval_const_f64_bits(inner)? ^ (1u64 << 63)),
            ExprKind::Cast { expr: inner, .. } => self.eval_const_f64_bits(inner),
            ExprKind::Var(cname) => {
                if self.vars.contains_key(cname) {
                    return None;
                }
                let (_, cexpr) = self.checked.consts.get(cname)?;
                self.eval_const_f64_bits(cexpr)
            }
            _ => None,
        }
    }

    pub(super) fn eval_const_bool_lit(&self, expr: &Expr) -> Option<bool> {
        match &expr.kind {
            ExprKind::Bool(b) => Some(*b),
            ExprKind::Not(inner) => Some(!self.eval_const_bool_lit(inner)?),
            ExprKind::Var(cname) => {
                if self.vars.contains_key(cname) {
                    return None;
                }
                let (_, cexpr) = self.checked.consts.get(cname)?;
                self.eval_const_bool_lit(cexpr)
            }
            _ => None,
        }
    }

    pub(super) fn is_const_zero_expr(&self, expr: &Expr, elem_ty: &Ty) -> bool {
        match elem_ty {
            Ty::Bool => self.eval_const_bool_lit(expr) == Some(false),
            Ty::F32 | Ty::F64 | Ty::FloatLit => self.eval_const_f64_bits(expr) == Some(0),
            Ty::U8
            | Ty::I8
            | Ty::U16
            | Ty::I16
            | Ty::U32
            | Ty::I32
            | Ty::U64
            | Ty::I64
            | Ty::Usize
            | Ty::Isize
            | Ty::I128
            | Ty::U128
            | Ty::RefinedUsize { .. } => self.eval_const_int_u128(expr) == Some(0),
            _ => false,
        }
    }

    fn pack_const_elem_bytes(&self, expr: &Expr, elem_ty: &Ty, out: &mut Vec<u8>) -> Option<()> {
        match elem_ty {
            Ty::U8 => {
                let v = self.eval_const_int_u128(expr)? as u8;
                out.extend_from_slice(&v.to_le_bytes());
                Some(())
            }
            Ty::I8 => {
                let v = self.eval_const_int_u128(expr)? as i8;
                out.extend_from_slice(&v.to_le_bytes());
                Some(())
            }
            Ty::U16 => {
                let v = self.eval_const_int_u128(expr)? as u16;
                out.extend_from_slice(&v.to_le_bytes());
                Some(())
            }
            Ty::I16 => {
                let v = self.eval_const_int_u128(expr)? as i16;
                out.extend_from_slice(&v.to_le_bytes());
                Some(())
            }
            Ty::U32 | Ty::RefinedUsize { .. } => {
                let v = self.eval_const_int_u128(expr)? as u32;
                out.extend_from_slice(&v.to_le_bytes());
                Some(())
            }
            Ty::I32 => {
                let v = self.eval_const_int_u128(expr)? as i32;
                out.extend_from_slice(&v.to_le_bytes());
                Some(())
            }
            Ty::U64 | Ty::Usize => {
                let v = self.eval_const_int_u128(expr)? as u64;
                out.extend_from_slice(&v.to_le_bytes());
                Some(())
            }
            Ty::I64 | Ty::Isize => {
                let v = self.eval_const_int_u128(expr)? as i64;
                out.extend_from_slice(&v.to_le_bytes());
                Some(())
            }
            Ty::Bool => {
                out.push(self.eval_const_bool_lit(expr)? as u8);
                Some(())
            }
            Ty::F32 => {
                let bits = self.eval_const_f64_bits(expr)?;
                let f = f64::from_bits(bits) as f32;
                out.extend_from_slice(&f.to_le_bytes());
                Some(())
            }
            Ty::F64 | Ty::FloatLit => {
                let bits = self.eval_const_f64_bits(expr)?;
                out.extend_from_slice(&bits.to_le_bytes());
                Some(())
            }
            Ty::I128 | Ty::U128 => {
                let v = self.eval_const_int_u128(expr)?;
                out.extend_from_slice(&v.to_le_bytes());
                Some(())
            }
            _ => None,
        }
    }

    pub(super) fn try_pack_const_array_bytes(
        &self,
        expr: &Expr,
        elem_ty: &Ty,
        len: usize,
    ) -> Option<Vec<u8>> {
        let mut raw = Vec::new();
        match &expr.kind {
            ExprKind::Var(cname) => {
                if self.vars.contains_key(cname) {
                    return None;
                }
                let (_, cexpr) = self.checked.consts.get(cname)?;
                return self.try_pack_const_array_bytes(cexpr, elem_ty, len);
            }
            ExprKind::ArrayLit(elems) => {
                if elems.len() != len {
                    return None;
                }
                for el in elems {
                    self.pack_const_elem_bytes(el, elem_ty, &mut raw)?;
                }
            }
            ExprKind::ArrayRepeat { val, len: rlen } => {
                if *rlen != len {
                    return None;
                }
                let mut one = Vec::new();
                self.pack_const_elem_bytes(val, elem_ty, &mut one)?;
                raw.reserve(one.len() * len);
                for _ in 0..len {
                    raw.extend_from_slice(&one);
                }
            }
            _ => return None,
        }
        // Pad to exact 8-byte word multiple so 64-bit word copies from rodata never read out of bounds.
        let padded_len = array_word_count_checked(self.checked, elem_ty, len) * 8;
        if raw.len() < padded_len {
            raw.resize(padded_len, 0);
        }
        Some(raw)
    }

    /// If `expr` is a compile-time constant `[len]elem_ty` array, pack its little-endian bytes
    /// into deduplicated rodata and emit a single `StrPtr` (zero stack allocation!).
    pub(super) fn try_lower_const_array_ptr(
        &mut self,
        expr: &Expr,
        elem_ty: &Ty,
        len: usize,
    ) -> Option<ValId> {
        let bytes = self.try_pack_const_array_bytes(expr, elem_ty, len)?;
        Some(self.intern_rodata_blob(&bytes))
    }

    pub(super) fn push_scope(&mut self) -> usize {
        self.scope_stack.push(ScopeFrame::default());
        self.scope_stack.len() - 1
    }

    pub(super) fn pop_scope(&mut self) {
        if self.scope_stack.len() > 1 {
            self.scope_stack.pop();
        }
    }

    pub(super) fn push_cleanup(&mut self, item: CleanupItem) {
        if let Some(frame) = self.scope_stack.last_mut() {
            frame.cleanups.push(item);
        }
    }

    pub(super) fn emit_cleanups_down_to(&mut self, target_depth: usize) -> Result<(), String> {
        if target_depth >= self.scope_stack.len() {
            return Ok(());
        }
        let scopes_snapshot: Vec<Vec<CleanupItem>> = self.scope_stack[target_depth..]
            .iter()
            .rev()
            .map(|sc| sc.cleanups.clone())
            .collect();
        // Structured concurrency safety: join all active `scope` thread lists BEFORE
        // running any `defer` or `drop` cleanups so no spawned thread can observe freed state!
        for cleanups in &scopes_snapshot {
            for item in cleanups.iter().rev() {
                if self.is_terminated() {
                    return Ok(());
                }
                if let CleanupItem::JoinScope { hdr_slot } = item {
                    self.emit_join_scope(*hdr_slot);
                }
            }
        }
        for cleanups in scopes_snapshot {
            for item in cleanups.into_iter().rev() {
                if self.is_terminated() {
                    return Ok(());
                }
                match item {
                    CleanupItem::JoinScope { .. } => {}
                    CleanupItem::Defer(blk) => {
                        let _ = self.lower_block(&blk)?;
                    }
                    CleanupItem::DropVar { slot, drop_fn } => {
                        if !self.moved_vars.contains(&slot) {
                            let ptr = self.new_val();
                            self.emit(SsaInst::SlotLoad { dst: ptr, slot, ty: SsaTy::Ptr });
                            self.emit(SsaInst::Call {
                                dst: None,
                                callee: drop_fn,
                                args: vec![ptr],
                                ret_ty: SsaTy::Void,
                            });
                        }
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn register_drop_if_needed(&mut self, var_name: &str, struct_name: &str) {
        let drop_fn = flint_core::mangle_method_name(struct_name, "drop");
        if let (true, Some(VarLoc::StructPtr(_, slot))) =
            (self.fn_sigs.contains_key(&drop_fn), self.vars.get(var_name))
        {
            let slot = *slot;
            self.push_cleanup(CleanupItem::DropVar { slot, drop_fn });
        }
    }

    /// The value of `name`, as it is visible here, has a new owner. It is not dropped at the end of
    /// its scope.
    pub(super) fn mark_moved(&mut self, name: &str) {
        if let Some(VarLoc::StructPtr(_, slot)) = self.vars.get(name) {
            self.moved_vars.insert(*slot);
        }
    }

    pub(super) fn resolve_method_callee(&self, receiver: &Expr, method: &str) -> Option<String> {
        let rty = self.infer_expr_ty(receiver);
        let tname = match rty {
            Ty::Struct(n) | Ty::Enum(n) => n,
            _ => return None,
        };
        let mangled = flint_core::mangle_method_name(&tname, method);
        if self.fn_sigs.contains_key(&mangled) {
            Some(mangled)
        } else {
            None
        }
    }

    pub(super) fn resolve_path_callee(&self, callee: &str) -> String {
        if self.fn_sigs.contains_key(callee) {
            return callee.to_string();
        }
        if let Some((head, tail)) = callee.rsplit_once("::") {
            let mangled = flint_core::mangle_method_name(head, tail);
            if self.fn_sigs.contains_key(&mangled) {
                return mangled;
            }
        }
        callee.to_string()
    }

    /// Emit a direct call to a user-defined function, automatically routing through `CallC`
    /// when the callee has a flattened C-ABI entry (`@export` on native targets).
    pub(super) fn emit_user_call(
        &mut self,
        dst: Option<ValId>,
        callee: String,
        args: Vec<ValId>,
        ret_ty: SsaTy,
    ) {
        if let Some(arg_abis) = self.fn_sigs.get(&callee).and_then(|s| s.flat_c_abis.clone()) {
            self.emit(SsaInst::CallC {
                dst,
                callee,
                args,
                arg_abis,
                ret_abi: CAbiArg::Scalar(ret_ty, c_ssa_ty_default_bytes(ret_ty)),
                ret_ptr: None,
            });
        } else {
            self.emit(SsaInst::Call {
                dst,
                callee,
                args,
                ret_ty,
            });
        }
    }

}
