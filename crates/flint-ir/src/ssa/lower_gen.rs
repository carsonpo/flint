//! SSA lowering:
//! - Multi-field & linear enums (`VarLoc::EnumPtr`, arbitrary word counts)
//! - `Box<T>` linear single-object heap indirection + recursive drop helpers (`__flint_drop__*`)
//! - `Buf<LinearStruct>` / `Buf<LinearEnum>` `pop() -> Option<T>` & element-dropping `free()`/`clear()`
//! - `?` error propagation with full `defer` + `drop` cleanup execution on early exit
//! - General `match` (multi-field, nested, 2/3-tuple scrutinees, guards) with WASM32-safe CFG
//! - Structural intrinsics (`eq`, `cmp_ord`, `fast_hash_of`, `hash_of`, `sip_hash_of`)

use super::*;

pub(super) fn ty_is_linear_checked(checked: &CheckedProgram, ty: &Ty) -> bool {
    match ty {
        Ty::Buf(_) | Ty::Box(_) | Ty::AtomicU32 | Ty::AtomicU64 | Ty::AtomicBool => true,
        Ty::Struct(sn) => checked.structs.get(sn).is_some_and(|s| s.is_linear),
        Ty::Enum(en) => checked.enums.get(en).is_some_and(|e| e.is_linear),
        _ => false,
    }
}

/// POD struct word count for C-ABI layout helpers (no multi-word enums).
pub(super) fn struct_word_count(
    structs: &BTreeMap<String, flint_check::StructInfo>,
    sname: &str,
) -> usize {
    let Some(sinfo) = structs.get(sname) else {
        return 1;
    };
    let mut total = 0usize;
    for (_, fty, _) in &sinfo.fields {
        total += match fty {
            Ty::Buf(_) => 3,
            Ty::SliceU8 | Ty::Slice(_) | Ty::Str | Ty::I128 | Ty::U128 => 2,
            Ty::Struct(inner) => struct_word_count(structs, inner),
            Ty::Array(elem, len) => {
                let eb = match elem.as_ref() {
                    Ty::U8 | Ty::I8 => 1,
                    Ty::U16 | Ty::I16 => 2,
                    Ty::U32 | Ty::I32 | Ty::F32 | Ty::RefinedUsize { .. } => 4,
                    Ty::Struct(sn) => struct_word_count(structs, sn) * 8,
                    Ty::Buf(_) => 24,
                    Ty::SliceU8 | Ty::Slice(_) | Ty::Str | Ty::I128 | Ty::U128 => 16,
                    _ => 8,
                };
                ((*len) * eb).div_ceil(8).max(1)
            }
            _ => 1,
        };
    }
    total.max(1)
}

/// POD struct field word offset for C-ABI layout helpers.
pub(super) fn struct_field_word_off(
    structs: &BTreeMap<String, flint_check::StructInfo>,
    sname: &str,
    field_idx: usize,
) -> usize {
    let Some(sinfo) = structs.get(sname) else {
        return 0;
    };
    let mut off = 0usize;
    for (_, fty, _) in sinfo.fields.iter().take(field_idx) {
        off += match fty {
            Ty::Buf(_) => 3,
            Ty::SliceU8 | Ty::Slice(_) | Ty::Str | Ty::I128 | Ty::U128 => 2,
            Ty::Struct(inner) => struct_word_count(structs, inner),
            Ty::Array(elem, len) => {
                let eb = match elem.as_ref() {
                    Ty::U8 | Ty::I8 => 1,
                    Ty::U16 | Ty::I16 => 2,
                    Ty::U32 | Ty::I32 | Ty::F32 | Ty::RefinedUsize { .. } => 4,
                    Ty::Struct(sn) => struct_word_count(structs, sn) * 8,
                    Ty::Buf(_) => 24,
                    Ty::SliceU8 | Ty::Slice(_) | Ty::Str | Ty::I128 | Ty::U128 => 16,
                    _ => 8,
                };
                ((*len) * eb).div_ceil(8).max(1)
            }
            _ => 1,
        };
    }
    off
}

pub(super) fn array_word_count_checked(checked: &CheckedProgram, elem: &Ty, len: usize) -> usize {
    let mut vis = BTreeSet::new();
    array_word_count_rec(checked, elem, len, &mut vis)
}

fn buf_elem_bytes_rec(checked: &CheckedProgram, ty: &Ty, vis: &mut BTreeSet<String>) -> usize {
    match ty {
        Ty::U8 | Ty::I8 => 1,
        Ty::U16 | Ty::I16 => 2,
        Ty::U32 | Ty::I32 | Ty::F32 | Ty::RefinedUsize { .. } => 4,
        Ty::Struct(sn) => struct_word_count_rec(checked, sn, vis) * 8,
        Ty::Enum(en) => enum_word_count_rec(checked, en, vis) * 8,
        Ty::Buf(_) => 24,
        Ty::SliceU8 | Ty::Slice(_) | Ty::Str | Ty::I128 | Ty::U128 => 16,
        Ty::Array(inner, n) => array_word_count_rec(checked, inner, *n, vis) * 8,
        _ => 8,
    }
}

fn array_word_count_rec(
    checked: &CheckedProgram,
    elem: &Ty,
    len: usize,
    vis: &mut BTreeSet<String>,
) -> usize {
    let eb = buf_elem_bytes_rec(checked, elem, vis);
    (len * eb).div_ceil(8).max(1)
}

pub(super) fn field_ty_word_count_checked(checked: &CheckedProgram, fty: &Ty) -> usize {
    let mut vis = BTreeSet::new();
    field_ty_word_count_rec(checked, fty, &mut vis)
}

fn field_ty_word_count_rec(checked: &CheckedProgram, fty: &Ty, vis: &mut BTreeSet<String>) -> usize {
    match fty {
        Ty::Buf(_) => 3,
        Ty::SliceU8 | Ty::Slice(_) | Ty::Str | Ty::I128 | Ty::U128 => 2,
        Ty::Box(_) => 1,
        Ty::Struct(inner) => struct_word_count_rec(checked, inner, vis),
        Ty::Enum(inner) => enum_word_count_rec(checked, inner, vis),
        Ty::Array(elem, len) => array_word_count_rec(checked, elem, *len, vis),
        _ => 1,
    }
}

fn struct_word_count_rec(checked: &CheckedProgram, sname: &str, vis: &mut BTreeSet<String>) -> usize {
    if !vis.insert(format!("S:{sname}")) {
        return 1;
    }
    let Some(sinfo) = checked.structs.get(sname) else {
        return 1;
    };
    let mut total = 0usize;
    for (_, fty, _) in &sinfo.fields {
        total += field_ty_word_count_rec(checked, fty, vis);
    }
    vis.remove(&format!("S:{sname}"));
    total.max(1)
}

pub(super) fn enum_word_count(checked: &CheckedProgram, ename: &str) -> usize {
    let mut vis = BTreeSet::new();
    enum_word_count_rec(checked, ename, &mut vis)
}

fn enum_word_count_rec(checked: &CheckedProgram, ename: &str, vis: &mut BTreeSet<String>) -> usize {
    if !vis.insert(format!("E:{ename}")) {
        return 2;
    }
    let Some(einfo) = checked.enums.get(ename) else {
        return 2;
    };
    let mut max_pay = 1usize; // minimum 2 words total (tag + 1 word) for ABI compatibility
    for (_, ptys, _) in &einfo.variants {
        let mut sum = 0usize;
        for pt in ptys {
            sum += field_ty_word_count_rec(checked, pt, vis);
        }
        if sum > max_pay {
            max_pay = sum;
        }
    }
    vis.remove(&format!("E:{ename}"));
    1 + max_pay
}

pub(super) fn struct_field_word_off_checked(
    checked: &CheckedProgram,
    sname: &str,
    field_idx: usize,
) -> usize {
    let sinfo = &checked.structs[sname];
    let mut off = 0usize;
    for (_, fty, _) in sinfo.fields.iter().take(field_idx) {
        off += field_ty_word_count_checked(checked, fty);
    }
    off
}

pub(super) fn struct_word_count_checked(checked: &CheckedProgram, sname: &str) -> usize {
    let sinfo = &checked.structs[sname];
    struct_field_word_off_checked(checked, sname, sinfo.fields.len()).max(1)
}

pub(super) fn ty_mem_bytes(checked: &CheckedProgram, ty: &Ty) -> u64 {
    (field_ty_word_count_checked(checked, ty).max(1) as u64) * 8
}

pub(super) fn mangle_ty_for_helper(ty: &Ty) -> String {
    match ty {
        Ty::Bool => "bool".to_string(),
        Ty::I8 => "i8".to_string(),
        Ty::U8 => "u8".to_string(),
        Ty::I16 => "i16".to_string(),
        Ty::U16 => "u16".to_string(),
        Ty::I32 => "i32".to_string(),
        Ty::U32 => "u32".to_string(),
        Ty::I64 => "i64".to_string(),
        Ty::U64 => "u64".to_string(),
        Ty::I128 => "i128".to_string(),
        Ty::U128 => "u128".to_string(),
        Ty::Isize => "isize".to_string(),
        Ty::Usize | Ty::RefinedUsize { .. } => "usize".to_string(),
        Ty::F32 => "f32".to_string(),
        Ty::F64 | Ty::FloatLit => "f64".to_string(),
        Ty::Str => "str".to_string(),
        Ty::SliceU8 => "$S$u8$E".to_string(),
        Ty::Slice(i) => format!("$S${}$E", mangle_ty_for_helper(i)),
        Ty::Buf(i) => format!("$B${}$E", mangle_ty_for_helper(i)),
        Ty::Box(i) => format!("$X${}$E", mangle_ty_for_helper(i)),
        Ty::Array(i, n) => format!("$A{n}${}$E", mangle_ty_for_helper(i)),
        Ty::Struct(n) | Ty::Enum(n) => n.clone(),
        _ => "u64".to_string(),
    }
}

pub(super) fn drop_helper_name(ty: &Ty) -> String {
    format!("__flint_drop$d${}", mangle_ty_for_helper(ty))
}

/// Destination for lowering a general `Match` or `Try` expression.
#[allow(dead_code)]
pub(super) enum MatchTarget {
    Void,
    Scalar(SsaTy),
    Int128(bool, ValId),
    Struct(String, ValId),
    Enum(String, ValId),
    Slice,
    Buf(ValId), // 24-byte header pointer
    Box,
}

impl<'a> FnBuilder<'a> {
    pub(super) fn find_option_enum_name(&self, elem: &Ty) -> Option<String> {
        for (mangled, (orig, args)) in &self.checked.enum_origins {
            if orig == "Option" && args.len() == 1 && args[0] == *elem {
                return Some(mangled.clone());
            }
        }
        // Fallback: integer/refined compatibility
        for (mangled, (orig, args)) in &self.checked.enum_origins {
            if orig == "Option" && args.len() == 1 {
                if matches!((elem, &args[0]), (Ty::RefinedUsize { .. }, Ty::U64 | Ty::Usize)) {
                    return Some(mangled.clone());
                }
            }
        }
        None
    }

    pub(super) fn emit_copy_words(&mut self, dst_ptr: ValId, src_ptr: ValId, nwords: usize) {
        for wi in 0..nwords {
            let idx = self.const_i64(wi as u64);
            let fv = self.new_val();
            self.emit(SsaInst::MemLoadU64 { dst: fv, ptr: src_ptr, idx });
            self.emit(SsaInst::MemStoreU64 { ptr: dst_ptr, idx, val: fv });
        }
    }

    /// Store an arbitrary Flint expression of type `ty` into memory at `dst_ptr[word_off ..]`.
    pub(super) fn store_expr_into_mem(
        &mut self,
        expr: &Expr,
        ty: &Ty,
        dst_ptr: ValId,
        word_off: u64,
    ) -> Result<(), String> {
        let dst_slot = self.new_slot(SsaTy::I64);
        self.emit(SsaInst::SlotStore { slot: dst_slot, val: dst_ptr });
        match ty {
            Ty::Struct(sname) => {
                let dp = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: dp, slot: dst_slot, ty: SsaTy::I64 });
                let inner_ptr = self.lower_buf_hdr_ptr(dp, word_off);
                self.lower_struct_into(expr, sname, inner_ptr)?;
            }
            Ty::Enum(ename) => {
                let dp = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: dp, slot: dst_slot, ty: SsaTy::I64 });
                let inner_ptr = self.lower_buf_hdr_ptr(dp, word_off);
                self.lower_enum_into(expr, ename, inner_ptr)?;
            }
            Ty::Array(elem_ty, len) => {
                let dp = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: dp, slot: dst_slot, ty: SsaTy::I64 });
                let inner_ptr = self.lower_buf_hdr_ptr(dp, word_off);
                self.lower_array_into(expr, elem_ty, *len, inner_ptr)?;
            }
            Ty::Buf(elem_ty) => {
                let dp = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: dp, slot: dst_slot, ty: SsaTy::I64 });
                if let ExprKind::Call { callee, type_args, args } = &expr.kind {
                    if buf_ctor_elem_ty_with_args(callee, type_args, self.checked).is_some() {
                        self.lower_buf_ctor_into(callee, args, elem_ty, dp, word_off)?;
                        return Ok(());
                    }
                }
                let src_hdr = self.lower_buf_hdr_value(expr, elem_ty)?;
                let dp2 = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: dp2, slot: dst_slot, ty: SsaTy::I64 });
                for k in 0..3u64 {
                    let sk = self.const_i64(k);
                    let dk = self.const_i64(word_off + k);
                    let wv = self.new_val();
                    self.emit(SsaInst::MemLoadU64 { dst: wv, ptr: src_hdr, idx: sk });
                    self.emit(SsaInst::MemStoreU64 { ptr: dp2, idx: dk, val: wv });
                }
            }
            Ty::I128 | Ty::U128 => {
                let (lo, hi) = self.lower_i128_expr(expr, matches!(ty, Ty::I128))?;
                let dp = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: dp, slot: dst_slot, ty: SsaTy::I64 });
                let w0 = self.const_i64(word_off);
                let w1 = self.const_i64(word_off + 1);
                self.emit(SsaInst::MemStoreU64 { ptr: dp, idx: w0, val: lo });
                self.emit(SsaInst::MemStoreU64 { ptr: dp, idx: w1, val: hi });
            }
            Ty::SliceU8 | Ty::Slice(_) | Ty::Str => {
                let (sp, sl) = self.lower_slice_expr(expr)?;
                let dp = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: dp, slot: dst_slot, ty: SsaTy::I64 });
                let w0 = self.const_i64(word_off);
                let w1 = self.const_i64(word_off + 1);
                self.emit(SsaInst::MemStoreU64 { ptr: dp, idx: w0, val: sp });
                self.emit(SsaInst::MemStoreU64 { ptr: dp, idx: w1, val: sl });
            }
            _ => {
                let exp_ty = ty_to_ssa_scalar(ty);
                let fv = self
                    .lower_expr_typed(expr, Some(exp_ty))?
                    .unwrap_or_else(|| self.const_zero(exp_ty));
                let fv_u64 = self.pack_field_to_u64(ty, fv);
                let dp = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: dp, slot: dst_slot, ty: SsaTy::I64 });
                let idx = self.const_i64(word_off);
                self.emit(SsaInst::MemStoreU64 { ptr: dp, idx, val: fv_u64 });
            }
        }
        Ok(())
    }

    /// Lower any `Buf<T>`-producing expression to its 24-byte header pointer (`SsaTy::I64`).
    pub(super) fn lower_buf_hdr_value(&mut self, expr: &Expr, elem_ty: &Ty) -> Result<ValId, String> {
        if let ExprKind::Try(inner) = &expr.kind {
            let hdr = self.new_val();
            self.emit(SsaInst::Alloca { dst: hdr, bytes: 24 });
            let hdr_slot = self.new_slot(SsaTy::I64);
            self.emit(SsaInst::SlotStore { slot: hdr_slot, val: hdr });
            self.lower_try_into_mem(inner, hdr, &Ty::Buf(Box::new(elem_ty.clone())))?;
            let out = self.new_val();
            self.emit(SsaInst::SlotLoad { dst: out, slot: hdr_slot, ty: SsaTy::I64 });
            return Ok(out);
        }
        if let ExprKind::Match { scrutinee, arms } = &expr.kind {
            let hdr = self.new_val();
            self.emit(SsaInst::Alloca { dst: hdr, bytes: 24 });
            let hdr_slot = self.new_slot(SsaTy::I64);
            self.emit(SsaInst::SlotStore { slot: hdr_slot, val: hdr });
            let _ = self.lower_match_generic(scrutinee, arms, MatchTarget::Buf(hdr))?;
            let out = self.new_val();
            self.emit(SsaInst::SlotLoad { dst: out, slot: hdr_slot, ty: SsaTy::I64 });
            return Ok(out);
        }
        if let ExprKind::Call { callee, args, .. } = &expr.kind {
            let resolved = self.resolve_path_callee(callee);
            if self.fn_sigs.get(&resolved).is_some_and(|s| s.sret_buf) {
                let hdr = self.new_val();
                self.emit(SsaInst::Alloca { dst: hdr, bytes: 24 });
                let hdr_slot = self.new_slot(SsaTy::I64);
                self.emit(SsaInst::SlotStore { slot: hdr_slot, val: hdr });
                let mut flat = vec![hdr];
                let writebacks = self.flatten_call_args_for_callee(&resolved, None, args, &mut flat)?;
                self.emit_user_call(None, resolved, flat, SsaTy::Void);
                self.emit_inout_writebacks(writebacks)?;
                let out = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: out, slot: hdr_slot, ty: SsaTy::I64 });
                return Ok(out);
            }
        }
        if let ExprKind::MethodCall { receiver, method, args, .. } = &expr.kind {
            if let Some(mangled) = self.resolve_method_callee(receiver, method) {
                if self.fn_sigs.get(&mangled).is_some_and(|s| s.sret_buf) {
                    let hdr = self.new_val();
                    self.emit(SsaInst::Alloca { dst: hdr, bytes: 24 });
                    let hdr_slot = self.new_slot(SsaTy::I64);
                    self.emit(SsaInst::SlotStore { slot: hdr_slot, val: hdr });
                    let mut flat = vec![hdr];
                    let writebacks = self.flatten_call_args_for_callee(&mangled, Some(receiver), args, &mut flat)?;
                    self.emit_user_call(None, mangled, flat, SsaTy::Void);
                    self.emit_inout_writebacks(writebacks)?;
                    let out = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: out, slot: hdr_slot, ty: SsaTy::I64 });
                    return Ok(out);
                }
            }
            if method == "unbox" {
                let hdr = self.new_val();
                self.emit(SsaInst::Alloca { dst: hdr, bytes: 24 });
                let hdr_slot = self.new_slot(SsaTy::I64);
                self.emit(SsaInst::SlotStore { slot: hdr_slot, val: hdr });
                let ptr = self.lower_expr_scalar(receiver)?.ok_or("box unbox void")?;
                let p_slot = self.new_slot(SsaTy::I64);
                self.emit(SsaInst::SlotStore { slot: p_slot, val: ptr });
                let h = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: h, slot: hdr_slot, ty: SsaTy::I64 });
                self.emit_copy_words(h, ptr, 3);
                let p2 = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: p2, slot: p_slot, ty: SsaTy::I64 });
                self.emit(SsaInst::Free { ptr: p2 });
                let out = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: out, slot: hdr_slot, ty: SsaTy::I64 });
                return Ok(out);
            }
        }
        if let Ok((bp, bw, _)) = self.lower_buf_loc(expr) {
            return Ok(self.lower_buf_hdr_ptr(bp, bw));
        }
        self.lower_expr_scalar(expr)?.ok_or_else(|| "buf expr void".to_string())
    }

    /// Lower ANY enum-producing expression directly into `dst_ptr` (of size `enum_word_count(ename) * 8`).
    pub(super) fn lower_enum_into(
        &mut self,
        expr: &Expr,
        ename: &str,
        dst_ptr: ValId,
    ) -> Result<(), String> {
        let nwords = enum_word_count(self.checked, ename);
        let dst_slot = self.new_slot(SsaTy::Ptr);
        self.emit(SsaInst::SlotStore { slot: dst_slot, val: dst_ptr });
        match &expr.kind {
            ExprKind::EnumLit { enum_name, variant, payloads, .. } => {
                let einfo = self.checked.enums[enum_name].clone();
                let (_, ptys, tag) = einfo.variants.iter().find(|(n, _, _)| n == variant).unwrap();
                let tv = self.const_i64(*tag as u64);
                let c0 = self.const_i64(0);
                self.emit(SsaInst::MemStoreU64 { ptr: dst_ptr, idx: c0, val: tv });
                // Zero remaining words first for deterministic padding
                for wi in 1..nwords {
                    let idx = self.const_i64(wi as u64);
                    self.emit(SsaInst::MemStoreU64 { ptr: dst_ptr, idx, val: c0 });
                }
                let mut woff = 1u64;
                for (pexpr, pty) in payloads.iter().zip(ptys.iter()) {
                    if let ExprKind::Var(vn) = &pexpr.kind {
                        if ty_is_linear_checked(self.checked, pty) {
                            self.moved_vars.insert(vn.clone());
                        }
                    }
                    let dp = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: dp, slot: dst_slot, ty: SsaTy::Ptr });
                    self.store_expr_into_mem(pexpr, pty, dp, woff)?;
                    woff += field_ty_word_count_checked(self.checked, pty) as u64;
                }
                Ok(())
            }
            ExprKind::Var(v) => match self.vars.get(v).cloned() {
                Some(VarLoc::EnumPtr(_, src_slot)) => {
                    let src_ptr = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: src_ptr, slot: src_slot, ty: SsaTy::Ptr });
                    let dp = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: dp, slot: dst_slot, ty: SsaTy::Ptr });
                    self.emit_copy_words(dp, src_ptr, nwords);
                    Ok(())
                }
                _ => Err(format!("`{v}` is not an enum")),
            },
            ExprKind::Field { base, field } => {
                let Ty::Struct(st_name) = self.infer_expr_ty(base) else {
                    return Err("enum field base is not a struct".to_string());
                };
                let sinfo = self
                    .checked
                    .structs
                    .get(&st_name)
                    .ok_or_else(|| format!("unknown struct `{st_name}`"))?
                    .clone();
                let (fi, _) = sinfo
                    .fields
                    .iter()
                    .enumerate()
                    .find(|(_, (n, _, _))| n == field)
                    .ok_or_else(|| format!("unknown field `{st_name}.{field}`"))?;
                let woff = struct_field_word_off_checked(self.checked, &st_name, fi) as u64;
                let sp = self.lower_struct_base_ptr(base, &st_name)?;
                let fp = self.lower_buf_hdr_ptr(sp, woff);
                let dp = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: dp, slot: dst_slot, ty: SsaTy::Ptr });
                self.emit_copy_words(dp, fp, nwords);
                Ok(())
            }
            ExprKind::Index { base, index } => {
                let (ep, _) = self.lower_index_elem_ptr(base, index)?;
                let dp = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: dp, slot: dst_slot, ty: SsaTy::Ptr });
                self.emit_copy_words(dp, ep, nwords);
                Ok(())
            }
            ExprKind::Deref(inner) => {
                let bp = self.lower_expr_scalar(inner)?.ok_or("box deref void")?;
                let dp = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: dp, slot: dst_slot, ty: SsaTy::Ptr });
                self.emit_copy_words(dp, bp, nwords);
                Ok(())
            }
            ExprKind::Try(inner) => {
                self.lower_try_into_mem(inner, dst_ptr, &Ty::Enum(ename.to_string()))
            }
            ExprKind::Call { callee, args, .. } => {
                if let Some((head, tail)) = callee.rsplit_once("::") {
                    if let Some(einfo) = self.checked.enums.get(head).cloned() {
                        let (_, ptys, tag) = einfo
                            .variants
                            .iter()
                            .find(|(n, _, _)| n == tail)
                            .ok_or_else(|| format!("unknown enum variant `{head}::{tail}`"))?;
                        let tv = self.const_i64(*tag as u64);
                        let c0 = self.const_i64(0);
                        self.emit(SsaInst::MemStoreU64 { ptr: dst_ptr, idx: c0, val: tv });
                        for wi in 1..nwords {
                            let idx = self.const_i64(wi as u64);
                            self.emit(SsaInst::MemStoreU64 { ptr: dst_ptr, idx, val: c0 });
                        }
                        let mut woff = 1u64;
                        for (a, pty) in args.iter().zip(ptys.iter()) {
                            if a.mode == ArgMode::Move || ty_is_linear_checked(self.checked, pty) {
                                if let ExprKind::Var(vn) = &a.expr.kind {
                                    self.moved_vars.insert(vn.clone());
                                }
                            }
                            let dp = self.new_val();
                            self.emit(SsaInst::SlotLoad { dst: dp, slot: dst_slot, ty: SsaTy::Ptr });
                            self.store_expr_into_mem(&a.expr, pty, dp, woff)?;
                            woff += field_ty_word_count_checked(self.checked, pty) as u64;
                        }
                        return Ok(());
                    }
                }
                let resolved = self.resolve_path_callee(callee);
                let mut flat = vec![dst_ptr];
                let writebacks = self.flatten_call_args_for_callee(&resolved, None, args, &mut flat)?;
                self.emit_user_call(None, resolved, flat, SsaTy::Void);
                self.emit_inout_writebacks(writebacks)?;
                Ok(())
            }
            ExprKind::MethodCall { receiver, method, args, .. } => {
                // Box<Enum>.get() / as_ref() / unbox()
                if matches!(method.as_str(), "get" | "as_ref" | "unbox") {
                    if let Ty::Box(_) = self.infer_expr_ty(receiver) {
                        let bp = self.lower_expr_scalar(receiver)?.ok_or("box recv void")?;
                        let bp_slot = self.new_slot(SsaTy::I64);
                        self.emit(SsaInst::SlotStore { slot: bp_slot, val: bp });
                        let dp = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: dp, slot: dst_slot, ty: SsaTy::Ptr });
                        self.emit_copy_words(dp, bp, nwords);
                        if method == "unbox" {
                            let bp2 = self.new_val();
                            self.emit(SsaInst::SlotLoad { dst: bp2, slot: bp_slot, ty: SsaTy::I64 });
                            self.emit(SsaInst::Free { ptr: bp2 });
                        }
                        return Ok(());
                    }
                }
                // Buf<T>.pop() / pop_opt() / pop_move()
                if matches!(method.as_str(), "pop" | "pop_opt" | "pop_move") {
                    if let Ok((base_ptr, base_word, elem_ty)) = self.lower_buf_loc(receiver) {
                        let hdr = self.lower_buf_hdr_ptr(base_ptr, base_word);
                        let is_opt_return = matches!(method.as_str(), "pop_opt" | "pop_move")
                            || self.checked.enum_origins.get(ename).is_some_and(|(o, _)| o == "Option");
                        if is_opt_return {
                            let dp = self.new_val();
                            self.emit(SsaInst::SlotLoad { dst: dp, slot: dst_slot, ty: SsaTy::Ptr });
                            return self.lower_buf_pop_option_into(hdr, &elem_ty, ename, dp);
                        } else {
                            let esz = self.buf_elem_bytes(&elem_ty);
                            let tmp = self.lower_buf_pop_agg(hdr, esz)?;
                            let dp = self.new_val();
                            self.emit(SsaInst::SlotLoad { dst: dp, slot: dst_slot, ty: SsaTy::Ptr });
                            self.emit_copy_words(dp, tmp, nwords);
                            return Ok(());
                        }
                    }
                }
                if let Some(mangled) = self.resolve_method_callee(receiver, method) {
                    let mut flat = vec![dst_ptr];
                    let writebacks = self.flatten_call_args_for_callee(&mangled, Some(receiver), args, &mut flat)?;
                    self.emit_user_call(None, mangled, flat, SsaTy::Void);
                    self.emit_inout_writebacks(writebacks)?;
                    return Ok(());
                }
                Err(format!("unsupported enum method call `{method}`"))
            }
            ExprKind::Block(blk) => self.lower_block_enum_into(blk, ename, dst_ptr),
            ExprKind::If { cond, then_blk, else_blk } => {
                let c = self.lower_expr_scalar(cond)?.ok_or("if enum cond void")?;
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
                self.lower_block_enum_into(then_blk, ename, dp1)?;
                if !self.is_terminated() {
                    self.terminate(Terminator::Jump { target: join_bb, args: Vec::new() });
                }
                let then_moved = self.moved_vars.clone();
                self.moved_vars = saved_moved;
                self.cur_bb = else_bb;
                if let Some(eb) = else_blk {
                    let dp2 = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: dp2, slot: dst_slot, ty: SsaTy::Ptr });
                    self.lower_block_enum_into(eb, ename, dp2)?;
                    if !self.is_terminated() {
                        self.terminate(Terminator::Jump { target: join_bb, args: Vec::new() });
                    }
                } else {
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
                    MatchTarget::Enum(ename.to_string(), dst_ptr),
                )?;
                Ok(())
            }
            _ => Err(format!("unsupported enum expr `{:?}`", expr.kind)),
        }
    }

    pub(super) fn lower_block_enum_into(
        &mut self,
        blk: &Block,
        ename: &str,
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
                self.lower_enum_into(tail, ename, dst_ptr)?;
                if let ExprKind::Var(vn) = &tail.kind {
                    if matches!(self.vars.get(vn), Some(VarLoc::EnumPtr(_, _))) {
                        self.moved_vars.insert(vn.clone());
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

    /// Pop an element from `Buf<T>` into an `Option<T>` enum at `dst_ptr` (`tag=0` Some, `tag=1` None).
    pub(super) fn lower_buf_pop_option_into(
        &mut self,
        hdr: ValId,
        elem_ty: &Ty,
        opt_ename: &str,
        dst_ptr: ValId,
    ) -> Result<(), String> {
        let hdr_slot = self.new_slot(SsaTy::I64);
        let dst_slot = self.new_slot(SsaTy::Ptr);
        self.emit(SsaInst::SlotStore { slot: hdr_slot, val: hdr });
        self.emit(SsaInst::SlotStore { slot: dst_slot, val: dst_ptr });

        let nwords = enum_word_count(self.checked, opt_ename);
        let c0 = self.const_i64(0);
        let c1 = self.const_i64(1);
        // Default: None (tag = 1, zero payload)
        self.emit(SsaInst::MemStoreU64 { ptr: dst_ptr, idx: c0, val: c1 });
        for wi in 1..nwords {
            let idx = self.const_i64(wi as u64);
            self.emit(SsaInst::MemStoreU64 { ptr: dst_ptr, idx, val: c0 });
        }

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
        // Store Some tag = 0
        self.emit(SsaInst::MemStoreU64 { ptr: d2, idx: c0, val: c0 });

        let elem_words = field_ty_word_count_checked(self.checked, elem_ty);
        if matches!(elem_ty, Ty::Struct(_) | Ty::Enum(_) | Ty::Buf(_) | Ty::I128 | Ty::U128) {
            let src_p = self.emit_elem_ptr(dp, nl, elem_ty);
            let pay_dst = self.lower_buf_hdr_ptr(d2, 1);
            self.emit_copy_words(pay_dst, src_p, elem_words);
        } else {
            let ev = self.emit_typed_load(elem_ty, dp, nl);
            let packed = self.pack_field_to_u64(elem_ty, ev);
            self.emit(SsaInst::MemStoreU64 { ptr: d2, idx: c1, val: packed });
        }
        self.terminate(Terminator::Jump { target: done_bb, args: Vec::new() });
        self.cur_bb = done_bb;
        Ok(())
    }

    /// Lower `Box::new(val)` -> heap pointer (`SsaTy::I64`).
    pub(super) fn lower_box_new(&mut self, val_expr: &Expr, inner_ty: &Ty) -> Result<ValId, String> {
        let bytes = ty_mem_bytes(self.checked, inner_ty);
        let sz_v = self.const_i64(bytes);
        let ptr = self.new_val();
        self.emit(SsaInst::Alloc { dst: ptr, size: sz_v });
        let ptr_slot = self.new_slot(SsaTy::I64);
        self.emit(SsaInst::SlotStore { slot: ptr_slot, val: ptr });
        if ty_is_linear_checked(self.checked, inner_ty) {
            if let ExprKind::Var(vn) = &val_expr.kind {
                self.moved_vars.insert(vn.clone());
            }
        }
        self.store_expr_into_mem(val_expr, inner_ty, ptr, 0)?;
        let out = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: out, slot: ptr_slot, ty: SsaTy::I64 });
        Ok(out)
    }

    /// Lower `b.set(val)` on `Box<inner_ty>`.
    pub(super) fn lower_box_set(
        &mut self,
        box_expr: &Expr,
        val_expr: &Expr,
        inner_ty: &Ty,
    ) -> Result<(), String> {
        let ptr = self.lower_expr_scalar(box_expr)?.ok_or("box set recv void")?;
        let ptr_slot = self.new_slot(SsaTy::I64);
        self.emit(SsaInst::SlotStore { slot: ptr_slot, val: ptr });
        if ty_is_linear_checked(self.checked, inner_ty) {
            let helper = drop_helper_name(inner_ty);
            self.emit(SsaInst::Call {
                dst: None,
                callee: helper,
                args: vec![ptr],
                ret_ty: SsaTy::Void,
            });
            if let ExprKind::Var(vn) = &val_expr.kind {
                self.moved_vars.insert(vn.clone());
            }
        }
        let p2 = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: p2, slot: ptr_slot, ty: SsaTy::I64 });
        self.store_expr_into_mem(val_expr, inner_ty, p2, 0)
    }

    /// Lower `b.free()` on `Box<inner_ty>`: recursively drops inner linear payload, then frees heap block.
    pub(super) fn lower_box_free(&mut self, box_expr: &Expr, inner_ty: &Ty) -> Result<(), String> {
        let ptr = self.lower_expr_scalar(box_expr)?.ok_or("box free recv void")?;
        let ptr_slot = self.new_slot(SsaTy::I64);
        self.emit(SsaInst::SlotStore { slot: ptr_slot, val: ptr });
        if ty_is_linear_checked(self.checked, inner_ty) {
            let helper = drop_helper_name(inner_ty);
            self.emit(SsaInst::Call {
                dst: None,
                callee: helper,
                args: vec![ptr],
                ret_ty: SsaTy::Void,
            });
        }
        let p2 = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: p2, slot: ptr_slot, ty: SsaTy::I64 });
        self.emit(SsaInst::Free { ptr: p2 });
        Ok(())
    }

    /// Lower `*b` / `b.get()` / `b.as_ref()` / `b.unbox()` for scalar `inner_ty` (or `Box` / `Buf`).
    pub(super) fn lower_box_load_scalar(
        &mut self,
        box_expr: &Expr,
        inner_ty: &Ty,
        unbox: bool,
    ) -> Result<ValId, String> {
        let ptr = self.lower_expr_scalar(box_expr)?.ok_or("box recv void")?;
        let ptr_slot = self.new_slot(SsaTy::I64);
        self.emit(SsaInst::SlotStore { slot: ptr_slot, val: ptr });
        let c0 = self.const_i64(0);
        let raw = self.new_val();
        self.emit(SsaInst::MemLoadU64 { dst: raw, ptr, idx: c0 });
        let val = self.unpack_field_from_u64(inner_ty, raw);
        let v_ty = ty_to_ssa_scalar(inner_ty);
        let v_slot = self.new_slot(v_ty);
        self.emit(SsaInst::SlotStore { slot: v_slot, val });
        if unbox {
            let p2 = self.new_val();
            self.emit(SsaInst::SlotLoad { dst: p2, slot: ptr_slot, ty: SsaTy::I64 });
            self.emit(SsaInst::Free { ptr: p2 });
        }
        let out = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: out, slot: v_slot, ty: v_ty });
        Ok(out)
    }

    /// Lower `inner?` writing the unwrapped `Ok`/`Some` value of type `ok_ty` into `dst_ptr`
    /// (for aggregate `ok_ty`: `Struct`, `Enum`, `Buf`, `Slice`), or returning early with `Err`/`None`
    /// after executing ALL active lexical `defer` and `drop` cleanups!
    pub(super) fn lower_try_into_mem(
        &mut self,
        inner: &Expr,
        dst_ptr: ValId,
        ok_ty: &Ty,
    ) -> Result<(), String> {
        let Ty::Enum(ename) = self.infer_expr_ty(inner) else {
            return Err("`?` inner is not an enum".to_string());
        };
        let nwords = enum_word_count(self.checked, &ename);
        let tmp = self.new_val();
        self.emit(SsaInst::Alloca { dst: tmp, bytes: (nwords * 8) as u32 });
        let tmp_slot = self.new_slot(SsaTy::Ptr);
        let dst_slot = self.new_slot(SsaTy::Ptr);
        self.emit(SsaInst::SlotStore { slot: tmp_slot, val: tmp });
        self.emit(SsaInst::SlotStore { slot: dst_slot, val: dst_ptr });
        self.lower_enum_into(inner, &ename, tmp)?;
        if let ExprKind::Var(vn) = &inner.kind {
            self.moved_vars.insert(vn.clone());
        }

        let t0 = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: t0, slot: tmp_slot, ty: SsaTy::Ptr });
        let c0 = self.const_i64(0);
        let tag = self.new_val();
        self.emit(SsaInst::MemLoadU64 { dst: tag, ptr: t0, idx: c0 });
        let is_ok = self.new_val();
        self.emit(SsaInst::BinOp { dst: is_ok, op: SsaBinOp::Eq, lhs: tag, rhs: c0 });

        let ok_bb = self.new_block(false);
        let err_bb = self.new_block(false);
        self.terminate(Terminator::Branch {
            cond: is_ok,
            then_bb: ok_bb,
            then_args: Vec::new(),
            else_bb: err_bb,
            else_args: Vec::new(),
        });

        // Err / None early exit path
        self.cur_bb = err_bb;
        self.emit_try_early_return(&ename, tmp_slot)?;

        // Ok / Some path
        self.cur_bb = ok_bb;
        let t1 = self.new_val();
        let d1 = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: t1, slot: tmp_slot, ty: SsaTy::Ptr });
        self.emit(SsaInst::SlotLoad { dst: d1, slot: dst_slot, ty: SsaTy::Ptr });
        let pay_src = self.lower_buf_hdr_ptr(t1, 1);
        let ok_words = field_ty_word_count_checked(self.checked, ok_ty);
        self.emit_copy_words(d1, pay_src, ok_words);
        Ok(())
    }

    /// Lower `inner?` producing a scalar/Box value (or Void).
    pub(super) fn lower_try_scalar(
        &mut self,
        inner: &Expr,
        expected: Option<SsaTy>,
    ) -> Result<Option<ValId>, String> {
        let Ty::Enum(ename) = self.infer_expr_ty(inner) else {
            return Err("`?` inner is not an enum".to_string());
        };
        let ok_ty = self
            .checked
            .enum_origins
            .get(&ename)
            .and_then(|(_, args)| args.first().cloned())
            .unwrap_or(Ty::U64);
        let nwords = enum_word_count(self.checked, &ename);
        let tmp = self.new_val();
        self.emit(SsaInst::Alloca { dst: tmp, bytes: (nwords * 8) as u32 });
        let tmp_slot = self.new_slot(SsaTy::Ptr);
        self.emit(SsaInst::SlotStore { slot: tmp_slot, val: tmp });
        self.lower_enum_into(inner, &ename, tmp)?;
        if let ExprKind::Var(vn) = &inner.kind {
            self.moved_vars.insert(vn.clone());
        }

        let t0 = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: t0, slot: tmp_slot, ty: SsaTy::Ptr });
        let c0 = self.const_i64(0);
        let tag = self.new_val();
        self.emit(SsaInst::MemLoadU64 { dst: tag, ptr: t0, idx: c0 });
        let is_ok = self.new_val();
        self.emit(SsaInst::BinOp { dst: is_ok, op: SsaBinOp::Eq, lhs: tag, rhs: c0 });

        let ok_bb = self.new_block(false);
        let err_bb = self.new_block(false);
        self.terminate(Terminator::Branch {
            cond: is_ok,
            then_bb: ok_bb,
            then_args: Vec::new(),
            else_bb: err_bb,
            else_args: Vec::new(),
        });

        self.cur_bb = err_bb;
        self.emit_try_early_return(&ename, tmp_slot)?;

        self.cur_bb = ok_bb;
        let _ = expected;
        if ok_ty == Ty::Void {
            return Ok(None);
        }
        let t1 = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: t1, slot: tmp_slot, ty: SsaTy::Ptr });
        let c1 = self.const_i64(1);
        let raw = self.new_val();
        self.emit(SsaInst::MemLoadU64 { dst: raw, ptr: t1, idx: c1 });
        Ok(Some(self.unpack_field_from_u64(&ok_ty, raw)))
    }

    fn emit_try_early_return(&mut self, inner_ename: &str, tmp_slot: SlotId) -> Result<(), String> {
        let Some((sret_slot, _, _, Some(ret_ename), _, _, _)) = self.sret_slot.clone() else {
            return Err("`?` used in function without enum sret".to_string());
        };
        let sret_ptr = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: sret_ptr, slot: sret_slot, ty: SsaTy::Ptr });
        let ret_nwords = enum_word_count(self.checked, &ret_ename);
        let c0 = self.const_i64(0);
        let c1 = self.const_i64(1);
        // Tag 1 = Err / None
        self.emit(SsaInst::MemStoreU64 { ptr: sret_ptr, idx: c0, val: c1 });
        for wi in 1..ret_nwords {
            let idx = self.const_i64(wi as u64);
            self.emit(SsaInst::MemStoreU64 { ptr: sret_ptr, idx, val: c0 });
        }
        // If Result<T, E>, copy error payload words from inner's word 1.. into sret word 1..
        if let Some((orig, args)) = self.checked.enum_origins.get(inner_ename) {
            if orig == "Result" && args.len() == 2 {
                let err_words = field_ty_word_count_checked(self.checked, &args[1]);
                let t_ptr = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: t_ptr, slot: tmp_slot, ty: SsaTy::Ptr });
                let src_err = self.lower_buf_hdr_ptr(t_ptr, 1);
                let dst_err = self.lower_buf_hdr_ptr(sret_ptr, 1);
                self.emit_copy_words(dst_err, src_err, err_words);
            }
        }
        // Run ALL active defers and drop hooks in LIFO order before returning!
        let saved_moved = self.moved_vars.clone();
        self.emit_cleanups_down_to(0)?;
        self.moved_vars = saved_moved;
        if !self.is_terminated() {
            self.terminate(Terminator::Return(None));
        }
        Ok(())
    }

    /// Lower ANY expression into a `VarLoc` (used to materialize `match` scrutinees).
    fn lower_expr_to_varloc(&mut self, expr: &Expr) -> Result<(VarLoc, Ty), String> {
        self.lower_expr_to_varloc_mode(expr, true)
    }

    fn lower_expr_to_varloc_borrowed(&mut self, expr: &Expr) -> Result<(VarLoc, Ty), String> {
        self.lower_expr_to_varloc_mode(expr, false)
    }

    fn lower_expr_to_varloc_mode(&mut self, expr: &Expr, consume: bool) -> Result<(VarLoc, Ty), String> {
        let ty = self.infer_expr_ty(expr);
        if let ExprKind::Var(vn) = &expr.kind {
            if let Some(loc) = self.vars.get(vn).cloned() {
                if consume && ty_is_linear_checked(self.checked, &ty) {
                    self.moved_vars.insert(vn.clone());
                }
                return Ok((loc, ty));
            }
        }
        match &ty {
            Ty::I128 | Ty::U128 | Ty::IntLit128(_) => {
                let is_s = matches!(ty, Ty::I128);
                let (lo, hi) = self.lower_i128_expr(expr, is_s)?;
                let ls = self.new_slot(SsaTy::I64);
                let hs = self.new_slot(SsaTy::I64);
                self.emit(SsaInst::SlotStore { slot: ls, val: lo });
                self.emit(SsaInst::SlotStore { slot: hs, val: hi });
                Ok((VarLoc::Int128(ls, hs, is_s), if is_s { Ty::I128 } else { Ty::U128 }))
            }
            Ty::Enum(en) => {
                let nwords = enum_word_count(self.checked, en);
                let ptr = self.new_val();
                self.emit(SsaInst::Alloca { dst: ptr, bytes: (nwords * 8) as u32 });
                let slot = self.new_slot(SsaTy::Ptr);
                self.emit(SsaInst::SlotStore { slot, val: ptr });
                self.lower_enum_into(expr, en, ptr)?;
                Ok((VarLoc::EnumPtr(en.clone(), slot), ty))
            }
            Ty::Struct(sn) => {
                let nwords = struct_word_count_checked(self.checked, sn);
                let ptr = self.new_val();
                self.emit(SsaInst::Alloca { dst: ptr, bytes: (nwords * 8) as u32 });
                let slot = self.new_slot(SsaTy::Ptr);
                self.emit(SsaInst::SlotStore { slot, val: ptr });
                self.lower_struct_into(expr, sn, ptr)?;
                Ok((VarLoc::StructPtr(sn.clone(), slot), ty))
            }
            Ty::SliceU8 | Ty::Str => {
                let (p, l) = self.lower_slice_expr(expr)?;
                let ps = self.new_slot(SsaTy::Ptr);
                let ls = self.new_slot(SsaTy::I64);
                self.emit(SsaInst::SlotStore { slot: ps, val: p });
                self.emit(SsaInst::SlotStore { slot: ls, val: l });
                Ok((VarLoc::Slice(ps, ls, Ty::U8), ty))
            }
            Ty::Slice(et) => {
                let (p, l) = self.lower_slice_expr(expr)?;
                let ps = self.new_slot(SsaTy::Ptr);
                let ls = self.new_slot(SsaTy::I64);
                self.emit(SsaInst::SlotStore { slot: ps, val: p });
                self.emit(SsaInst::SlotStore { slot: ls, val: l });
                Ok((VarLoc::Slice(ps, ls, (**et).clone()), ty))
            }
            Ty::Buf(et) => {
                let h = self.lower_buf_hdr_value(expr, et)?;
                let hs = self.new_slot(SsaTy::I64);
                self.emit(SsaInst::SlotStore { slot: hs, val: h });
                Ok((VarLoc::Buf(hs, (**et).clone()), ty))
            }
            Ty::Box(inner) => {
                let p = self.lower_expr_scalar(expr)?.ok_or("box scrutinee void")?;
                let ps = self.new_slot(SsaTy::I64);
                self.emit(SsaInst::SlotStore { slot: ps, val: p });
                Ok((VarLoc::Box(ps, (**inner).clone()), ty))
            }
            other => {
                let st = ty_to_ssa_scalar(other);
                let v = self
                    .lower_expr_typed(expr, Some(st))?
                    .unwrap_or_else(|| self.const_zero(st));
                let s = self.new_slot(st);
                self.emit(SsaInst::SlotStore { slot: s, val: v });
                Ok((VarLoc::Scalar(s, st), ty))
            }
        }
    }

    /// Materialize a `VarLoc` reading from `base_ptr[word_off ..]` for pattern binding.
    fn materialize_mem_field_loc(
        &mut self,
        base_ptr: ValId,
        word_off: u64,
        ty: &Ty,
    ) -> VarLoc {
        match ty {
            Ty::I128 | Ty::U128 => {
                let w0 = self.const_i64(word_off);
                let w1 = self.const_i64(word_off + 1);
                let lo = self.new_val();
                let hi = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: lo, ptr: base_ptr, idx: w0 });
                self.emit(SsaInst::MemLoadU64 { dst: hi, ptr: base_ptr, idx: w1 });
                let ls = self.new_slot(SsaTy::I64);
                let hs = self.new_slot(SsaTy::I64);
                self.emit(SsaInst::SlotStore { slot: ls, val: lo });
                self.emit(SsaInst::SlotStore { slot: hs, val: hi });
                VarLoc::Int128(ls, hs, matches!(ty, Ty::I128))
            }
            Ty::Struct(sn) => {
                let fp = self.lower_buf_hdr_ptr(base_ptr, word_off);
                let slot = self.new_slot(SsaTy::Ptr);
                self.emit(SsaInst::SlotStore { slot, val: fp });
                VarLoc::StructPtr(sn.clone(), slot)
            }
            Ty::Enum(en) => {
                let fp = self.lower_buf_hdr_ptr(base_ptr, word_off);
                let slot = self.new_slot(SsaTy::Ptr);
                self.emit(SsaInst::SlotStore { slot, val: fp });
                VarLoc::EnumPtr(en.clone(), slot)
            }
            Ty::Buf(et) => {
                // Copy 3-word Buf header into a dedicated 24B stack alloca so the binding owns its header!
                let hdr = self.new_val();
                self.emit(SsaInst::Alloca { dst: hdr, bytes: 24 });
                let src = self.lower_buf_hdr_ptr(base_ptr, word_off);
                self.emit_copy_words(hdr, src, 3);
                let hs = self.new_slot(SsaTy::I64);
                self.emit(SsaInst::SlotStore { slot: hs, val: hdr });
                VarLoc::Buf(hs, (**et).clone())
            }
            Ty::Box(inner) => {
                let idx = self.const_i64(word_off);
                let p = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: p, ptr: base_ptr, idx });
                let ps = self.new_slot(SsaTy::I64);
                self.emit(SsaInst::SlotStore { slot: ps, val: p });
                VarLoc::Box(ps, (**inner).clone())
            }
            Ty::SliceU8 | Ty::Str => {
                let w0 = self.const_i64(word_off);
                let w1 = self.const_i64(word_off + 1);
                let p = self.new_val();
                let l = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: p, ptr: base_ptr, idx: w0 });
                self.emit(SsaInst::MemLoadU64 { dst: l, ptr: base_ptr, idx: w1 });
                let ps = self.new_slot(SsaTy::Ptr);
                let ls = self.new_slot(SsaTy::I64);
                self.emit(SsaInst::SlotStore { slot: ps, val: p });
                self.emit(SsaInst::SlotStore { slot: ls, val: l });
                VarLoc::Slice(ps, ls, Ty::U8)
            }
            Ty::Slice(et) => {
                let w0 = self.const_i64(word_off);
                let w1 = self.const_i64(word_off + 1);
                let p = self.new_val();
                let l = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: p, ptr: base_ptr, idx: w0 });
                self.emit(SsaInst::MemLoadU64 { dst: l, ptr: base_ptr, idx: w1 });
                let ps = self.new_slot(SsaTy::Ptr);
                let ls = self.new_slot(SsaTy::I64);
                self.emit(SsaInst::SlotStore { slot: ps, val: p });
                self.emit(SsaInst::SlotStore { slot: ls, val: l });
                VarLoc::Slice(ps, ls, (**et).clone())
            }
            other => {
                let idx = self.const_i64(word_off);
                let raw = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: raw, ptr: base_ptr, idx });
                let v = self.unpack_field_from_u64(other, raw);
                let st = ty_to_ssa_scalar(other);
                let s = self.new_slot(st);
                self.emit(SsaInst::SlotStore { slot: s, val: v });
                VarLoc::Scalar(s, st)
            }
        }
    }

    /// Emit structured pattern test + bindings for a single `MatchPat`.
    /// Sets `m_slot = 0` if pattern does NOT match; otherwise keeps `m_slot` as `1` and populates `bindings`!
    fn emit_pat_test(
        &mut self,
        pat: &MatchPat,
        val_loc: &VarLoc,
        ty: &Ty,
        m_slot: SlotId,
        bindings: &mut Vec<(String, VarLoc, Ty)>,
    ) -> Result<(), String> {
        match pat {
            MatchPat::Wildcard(_) => Ok(()),
            MatchPat::Bind(name, _) => {
                bindings.push((name.clone(), val_loc.clone(), ty.clone()));
                Ok(())
            }
            MatchPat::Int(k, _) => {
                let cur_m = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: cur_m, slot: m_slot, ty: SsaTy::I64 });
                let eq = match val_loc {
                    VarLoc::Int128(ls, hs, _) => {
                        let vlo = self.new_val();
                        let vhi = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: vlo, slot: *ls, ty: SsaTy::I64 });
                        self.emit(SsaInst::SlotLoad { dst: vhi, slot: *hs, ty: SsaTy::I64 });
                        let klo = self.const_i64(*k as u64);
                        let khi = self.const_i64((*k >> 64) as u64);
                        self.emit_i128_cmp(BinOp::Eq, false, (vlo, vhi), (klo, khi))
                    }
                    VarLoc::Scalar(slot, st) => {
                        let v = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: v, slot: *slot, ty: *st });
                        let kv = self.const_i64(*k as u64);
                        let eq = self.new_val();
                        self.emit(SsaInst::BinOp { dst: eq, op: SsaBinOp::Eq, lhs: v, rhs: kv });
                        eq
                    }
                    _ => return Err("int pattern on non-integer".to_string()),
                };
                let nm = self.new_val();
                self.emit(SsaInst::BinOp { dst: nm, op: SsaBinOp::BitAnd, lhs: cur_m, rhs: eq });
                self.emit(SsaInst::SlotStore { slot: m_slot, val: nm });
                Ok(())
            }
            MatchPat::Bool(b, _) => {
                let VarLoc::Scalar(slot, st) = val_loc else {
                    return Err("bool pattern on non-scalar".to_string());
                };
                let cur_m = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: cur_m, slot: m_slot, ty: SsaTy::I64 });
                let v = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: v, slot: *slot, ty: *st });
                let kv = self.const_i64(u64::from(*b));
                let eq = self.new_val();
                self.emit(SsaInst::BinOp { dst: eq, op: SsaBinOp::Eq, lhs: v, rhs: kv });
                let nm = self.new_val();
                self.emit(SsaInst::BinOp { dst: nm, op: SsaBinOp::BitAnd, lhs: cur_m, rhs: eq });
                self.emit(SsaInst::SlotStore { slot: m_slot, val: nm });
                Ok(())
            }
            MatchPat::Variant { variant, binds, .. } => {
                let VarLoc::EnumPtr(ename, ptr_slot) = val_loc else {
                    return Err(format!("variant pattern `{variant}` on non-enum"));
                };
                let einfo = self.checked.enums[ename].clone();
                let (_, ptys, tag) = einfo
                    .variants
                    .iter()
                    .find(|(n, _, _)| n == variant)
                    .ok_or_else(|| format!("unknown variant `{ename}::{variant}`"))?;
                let tag = *tag;
                let ptys = ptys.clone();

                // Guard the tag check + payload extraction with `if m_slot != 0` so we never
                // inspect invalid variant memory when an earlier sub-pattern already failed!
                let cur_m = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: cur_m, slot: m_slot, ty: SsaTy::I64 });
                let check_bb = self.new_block(false);
                let skip_bb = self.new_block(false);
                self.terminate(Terminator::Branch {
                    cond: cur_m,
                    then_bb: check_bb,
                    then_args: Vec::new(),
                    else_bb: skip_bb,
                    else_args: Vec::new(),
                });

                self.cur_bb = check_bb;
                let ep = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: ep, slot: *ptr_slot, ty: SsaTy::Ptr });
                let c0 = self.const_i64(0);
                let tv = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: tv, ptr: ep, idx: c0 });
                let tc = self.const_i64(tag as u64);
                let eq = self.new_val();
                self.emit(SsaInst::BinOp { dst: eq, op: SsaBinOp::Eq, lhs: tv, rhs: tc });
                self.emit(SsaInst::SlotStore { slot: m_slot, val: eq });

                if !binds.is_empty() {
                    let extract_bb = self.new_block(false);
                    self.terminate(Terminator::Branch {
                        cond: eq,
                        then_bb: extract_bb,
                        then_args: Vec::new(),
                        else_bb: skip_bb,
                        else_args: Vec::new(),
                    });
                    self.cur_bb = extract_bb;
                    let mut woff = 1u64;
                    for (bp, pty) in binds.iter().zip(ptys.iter()) {
                        let ep2 = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: ep2, slot: *ptr_slot, ty: SsaTy::Ptr });
                        let field_loc = self.materialize_mem_field_loc(ep2, woff, pty);
                        self.emit_pat_test(bp, &field_loc, pty, m_slot, bindings)?;
                        woff += field_ty_word_count_checked(self.checked, pty) as u64;
                    }
                    self.terminate(Terminator::Jump { target: skip_bb, args: Vec::new() });
                } else {
                    self.terminate(Terminator::Jump { target: skip_bb, args: Vec::new() });
                }

                self.cur_bb = skip_bb;
                Ok(())
            }
            MatchPat::Tuple(_, _) => Err("nested tuple pattern not supported".to_string()),
        }
    }

    /// Unified WASM32-safe `match` lowering supporting:
    /// - Single & 2/3-tuple scrutinees
    /// - Multi-field & nested enum variants, integer/bool literals, wildcards, variable bindings
    /// - Match guards (`if cond`)
    /// - Returning `Void`, scalars, `Box`, `Buf`, `Slice`, `Struct`, and `Enum`!
    pub(super) fn lower_match_generic(
        &mut self,
        scrutinee: &Expr,
        arms: &[MatchArm],
        target: MatchTarget,
    ) -> Result<Option<ValId>, String> {
        let scrut_locs: Vec<(VarLoc, Ty)> = match &scrutinee.kind {
            ExprKind::Tuple(elems) => {
                let mut v = Vec::with_capacity(elems.len());
                for el in elems {
                    v.push(self.lower_expr_to_varloc(el)?);
                }
                v
            }
            _ => vec![self.lower_expr_to_varloc(scrutinee)?],
        };
        let is_tuple = matches!(scrutinee.kind, ExprKind::Tuple(_));

        // Allocate result slots if needed
        let scalar_res_slot = match &target {
            MatchTarget::Scalar(st) if *st != SsaTy::Void => Some((self.new_slot(*st), *st)),
            MatchTarget::Box => Some((self.new_slot(SsaTy::I64), SsaTy::I64)),
            _ => None,
        };
        let slice_res_slots = match &target {
            MatchTarget::Slice => Some((self.new_slot(SsaTy::Ptr), self.new_slot(SsaTy::I64))),
            _ => None,
        };
        let dst_ptr_slot = match &target {
            MatchTarget::Struct(_, p) | MatchTarget::Enum(_, p) | MatchTarget::Int128(_, p) => {
                let s = self.new_slot(SsaTy::Ptr);
                self.emit(SsaInst::SlotStore { slot: s, val: *p });
                Some(s)
            }
            MatchTarget::Buf(p) => {
                let s = self.new_slot(SsaTy::I64);
                self.emit(SsaInst::SlotStore { slot: s, val: *p });
                Some(s)
            }
            _ => None,
        };

        // Wrap the entire match in a structured WASM32 `inline_exit = Some(join_bb)` block so
        // every arm's `Jump { target: join_bb }` lowers cleanly to `br $join_bb`!
        let wrap_bb = self.new_block(false);
        let dispatch_bb = self.new_block(false);
        let join_bb = self.new_block(false);
        self.terminate(Terminator::Jump { target: wrap_bb, args: Vec::new() });
        self.cur_bb = wrap_bb;
        self.blocks[wrap_bb.0 as usize].inline_exit = Some(join_bb);
        self.terminate(Terminator::Jump { target: dispatch_bb, args: Vec::new() });
        self.cur_bb = dispatch_bb;

        let saved_moved = self.moved_vars.clone();
        let mut merged_moved = saved_moved.clone();
        let mut any_reaches_join = false;

        for (i, arm) in arms.iter().enumerate() {
            let is_last = i + 1 == arms.len();
            self.moved_vars = saved_moved.clone();

            let m_slot = self.new_slot(SsaTy::I64);
            let c1 = self.const_i64(1);
            self.emit(SsaInst::SlotStore { slot: m_slot, val: c1 });

            let mut bindings: Vec<(String, VarLoc, Ty)> = Vec::new();
            if is_tuple {
                match &arm.pat {
                    MatchPat::Wildcard(_) => {}
                    MatchPat::Tuple(sub_pats, _) => {
                        for (sp, (vl, ty)) in sub_pats.iter().zip(scrut_locs.iter()) {
                            self.emit_pat_test(sp, vl, ty, m_slot, &mut bindings)?;
                        }
                    }
                    other => {
                        self.emit_pat_test(other, &scrut_locs[0].0, &scrut_locs[0].1, m_slot, &mut bindings)?;
                    }
                }
            } else {
                self.emit_pat_test(&arm.pat, &scrut_locs[0].0, &scrut_locs[0].1, m_slot, &mut bindings)?;
            }

            // Bind pattern variables before evaluating optional guard + arm body
            let saved_vars = self.vars.clone();
            let saved_var_tys = self.var_tys.clone();
            let sc_depth = self.push_scope();
            for (bname, bloc, bty) in &bindings {
                self.vars.insert(bname.clone(), bloc.clone());
                self.var_tys.insert(bname.clone(), bty.clone());
                if let Ty::Struct(sn) = bty {
                    self.register_drop_if_needed(bname, sn);
                }
            }

            // If arm has a guard, evaluate it only when pattern matched (`if m_slot != 0`)
            if let Some(guard) = &arm.guard {
                let m0 = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: m0, slot: m_slot, ty: SsaTy::I64 });
                let g_bb = self.new_block(false);
                let g_done = self.new_block(false);
                self.terminate(Terminator::Branch {
                    cond: m0,
                    then_bb: g_bb,
                    then_args: Vec::new(),
                    else_bb: g_done,
                    else_args: Vec::new(),
                });
                self.cur_bb = g_bb;
                let gv = self.lower_expr_scalar(guard)?.ok_or("match guard void")?;
                self.emit(SsaInst::SlotStore { slot: m_slot, val: gv });
                self.terminate(Terminator::Jump { target: g_done, args: Vec::new() });
                self.cur_bb = g_done;
            }

            let is_unconditional = arm.guard.is_none()
                && matches!(&arm.pat, MatchPat::Wildcard(_) | MatchPat::Bind(_, _));

            let next_bb = if is_last || is_unconditional {
                None
            } else {
                Some(self.new_block(false))
            };

            if let Some(nbb) = next_bb {
                let arm_bb = self.new_block(false);
                let m_final = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: m_final, slot: m_slot, ty: SsaTy::I64 });
                self.terminate(Terminator::Branch {
                    cond: m_final,
                    then_bb: arm_bb,
                    then_args: Vec::new(),
                    else_bb: nbb,
                    else_args: Vec::new(),
                });
                self.cur_bb = arm_bb;
            }

            // Lower arm body into target!
            match &target {
                MatchTarget::Void => {
                    let _ = self.lower_expr_typed(&arm.body, None)?;
                }
                MatchTarget::Scalar(st) => {
                    let v = self.lower_expr_typed(&arm.body, if *st == SsaTy::Void { None } else { Some(*st) })?;
                    if !self.is_terminated() {
                        if let (Some((rs, _)), Some(val)) = (scalar_res_slot, v) {
                            self.emit(SsaInst::SlotStore { slot: rs, val });
                        }
                    }
                }
                MatchTarget::Box => {
                    let v = self.lower_expr_scalar(&arm.body)?;
                    if !self.is_terminated() {
                        if let (Some((rs, _)), Some(val)) = (scalar_res_slot, v) {
                            self.emit(SsaInst::SlotStore { slot: rs, val });
                        }
                    }
                }
                MatchTarget::Int128(is_signed, _) => {
                    let (lo, hi) = self.lower_i128_expr(&arm.body, *is_signed)?;
                    if !self.is_terminated() {
                        let dp = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: dp, slot: dst_ptr_slot.unwrap(), ty: SsaTy::Ptr });
                        let c0 = self.const_i64(0);
                        let c1 = self.const_i64(1);
                        self.emit(SsaInst::MemStoreU64 { ptr: dp, idx: c0, val: lo });
                        self.emit(SsaInst::MemStoreU64 { ptr: dp, idx: c1, val: hi });
                    }
                }
                MatchTarget::Struct(sname, _) => {
                    let dp = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: dp, slot: dst_ptr_slot.unwrap(), ty: SsaTy::Ptr });
                    self.lower_struct_into(&arm.body, sname, dp)?;
                    if let ExprKind::Var(vn) = &arm.body.kind {
                        self.moved_vars.insert(vn.clone());
                    }
                }
                MatchTarget::Enum(ename, _) => {
                    let dp = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: dp, slot: dst_ptr_slot.unwrap(), ty: SsaTy::Ptr });
                    self.lower_enum_into(&arm.body, ename, dp)?;
                    if let ExprKind::Var(vn) = &arm.body.kind {
                        self.moved_vars.insert(vn.clone());
                    }
                }
                MatchTarget::Buf(_) => {
                    let ety = match self.infer_expr_ty(&arm.body) {
                        Ty::Buf(e) => *e,
                        _ => Ty::U8,
                    };
                    let src_hdr = self.lower_buf_hdr_value(&arm.body, &ety)?;
                    if !self.is_terminated() {
                        let dp = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: dp, slot: dst_ptr_slot.unwrap(), ty: SsaTy::I64 });
                        self.emit_copy_words(dp, src_hdr, 3);
                    }
                }
                MatchTarget::Slice => {
                    let (p, l) = self.lower_slice_expr(&arm.body)?;
                    if !self.is_terminated() {
                        let (ps, ls) = slice_res_slots.unwrap();
                        self.emit(SsaInst::SlotStore { slot: ps, val: p });
                        self.emit(SsaInst::SlotStore { slot: ls, val: l });
                    }
                }
            }

            if !self.is_terminated() {
                self.emit_cleanups_down_to(sc_depth)?;
            }
            self.pop_scope();
            self.vars = saved_vars;
            self.var_tys = saved_var_tys;
            merged_moved.extend(self.moved_vars.iter().cloned());

            if !self.is_terminated() {
                any_reaches_join = true;
                self.terminate(Terminator::Jump { target: join_bb, args: Vec::new() });
            }

            if let Some(nbb) = next_bb {
                self.cur_bb = nbb;
            } else {
                break;
            }
        }

        if !self.is_terminated() {
            any_reaches_join = true;
            self.terminate(Terminator::Jump { target: join_bb, args: Vec::new() });
        }

        self.moved_vars = merged_moved;
        self.cur_bb = join_bb;
        if !any_reaches_join {
            self.terminated.insert(join_bb);
            return Ok(None);
        }
        if let Some((rs, st)) = scalar_res_slot {
            let dst = self.new_val();
            self.emit(SsaInst::SlotLoad { dst, slot: rs, ty: st });
            Ok(Some(dst))
        } else if let Some((ps, _)) = slice_res_slots {
            // Slice results returned via dedicated helper below
            let _ = ps;
            Ok(None)
        } else {
            Ok(None)
        }
    }

    pub(super) fn lower_match_slice(
        &mut self,
        scrutinee: &Expr,
        arms: &[MatchArm],
    ) -> Result<(ValId, ValId), String> {
        let tmp = self.new_val();
        self.emit(SsaInst::Alloca { dst: tmp, bytes: 16 });
        let tmp_slot = self.new_slot(SsaTy::Ptr);
        self.emit(SsaInst::SlotStore { slot: tmp_slot, val: tmp });

        // Reuse lower_match_generic by storing into a 2-word alloca via Enum/Struct? No, even cleaner:
        // lower_match_generic into MatchTarget::Slice? Let's just store directly!
        let scrut_locs: Vec<(VarLoc, Ty)> = match &scrutinee.kind {
            ExprKind::Tuple(elems) => {
                let mut v = Vec::with_capacity(elems.len());
                for el in elems {
                    v.push(self.lower_expr_to_varloc(el)?);
                }
                v
            }
            _ => vec![self.lower_expr_to_varloc(scrutinee)?],
        };
        let is_tuple = matches!(scrutinee.kind, ExprKind::Tuple(_));
        let ps = self.new_slot(SsaTy::Ptr);
        let ls = self.new_slot(SsaTy::I64);
        let wrap_bb = self.new_block(false);
        let dispatch_bb = self.new_block(false);
        let join_bb = self.new_block(false);
        self.terminate(Terminator::Jump { target: wrap_bb, args: Vec::new() });
        self.cur_bb = wrap_bb;
        self.blocks[wrap_bb.0 as usize].inline_exit = Some(join_bb);
        self.terminate(Terminator::Jump { target: dispatch_bb, args: Vec::new() });
        self.cur_bb = dispatch_bb;

        for (i, arm) in arms.iter().enumerate() {
            let is_last = i + 1 == arms.len();
            let m_slot = self.new_slot(SsaTy::I64);
            let c1 = self.const_i64(1);
            self.emit(SsaInst::SlotStore { slot: m_slot, val: c1 });
            let mut bindings = Vec::new();
            if is_tuple {
                if let MatchPat::Tuple(sub_pats, _) = &arm.pat {
                    for (sp, (vl, ty)) in sub_pats.iter().zip(scrut_locs.iter()) {
                        self.emit_pat_test(sp, vl, ty, m_slot, &mut bindings)?;
                    }
                }
            } else {
                self.emit_pat_test(&arm.pat, &scrut_locs[0].0, &scrut_locs[0].1, m_slot, &mut bindings)?;
            }
            let saved_vars = self.vars.clone();
            let saved_var_tys = self.var_tys.clone();
            for (bname, bloc, bty) in &bindings {
                self.vars.insert(bname.clone(), bloc.clone());
                self.var_tys.insert(bname.clone(), bty.clone());
            }
            if let Some(guard) = &arm.guard {
                let m0 = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: m0, slot: m_slot, ty: SsaTy::I64 });
                let g_bb = self.new_block(false);
                let g_done = self.new_block(false);
                self.terminate(Terminator::Branch {
                    cond: m0,
                    then_bb: g_bb,
                    then_args: Vec::new(),
                    else_bb: g_done,
                    else_args: Vec::new(),
                });
                self.cur_bb = g_bb;
                let gv = self.lower_expr_scalar(guard)?.ok_or("guard void")?;
                self.emit(SsaInst::SlotStore { slot: m_slot, val: gv });
                self.terminate(Terminator::Jump { target: g_done, args: Vec::new() });
                self.cur_bb = g_done;
            }
            let next_bb = if is_last { None } else { Some(self.new_block(false)) };
            if let Some(nbb) = next_bb {
                let arm_bb = self.new_block(false);
                let m_final = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: m_final, slot: m_slot, ty: SsaTy::I64 });
                self.terminate(Terminator::Branch {
                    cond: m_final,
                    then_bb: arm_bb,
                    then_args: Vec::new(),
                    else_bb: nbb,
                    else_args: Vec::new(),
                });
                self.cur_bb = arm_bb;
            }
            let (p, l) = self.lower_slice_expr(&arm.body)?;
            if !self.is_terminated() {
                self.emit(SsaInst::SlotStore { slot: ps, val: p });
                self.emit(SsaInst::SlotStore { slot: ls, val: l });
                self.terminate(Terminator::Jump { target: join_bb, args: Vec::new() });
            }
            self.vars = saved_vars;
            self.var_tys = saved_var_tys;
            if let Some(nbb) = next_bb {
                self.cur_bb = nbb;
            }
        }
        self.cur_bb = join_bb;
        let p = self.new_val();
        let l = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: p, slot: ps, ty: SsaTy::Ptr });
        self.emit(SsaInst::SlotLoad { dst: l, slot: ls, ty: SsaTy::I64 });
        Ok((p, l))
    }

    // =========================================================================
    // Structural Intrinsics: `eq`, `cmp_ord`, `fast_hash_of`, `hash_of`, `sip_hash_of`
    // =========================================================================

    /// If `sname` defines a pure `fn as_slice(self) -> Slice<u8>` method, invoke it and return
    /// the resulting byte slice `VarLoc` so structural `eq`/`cmp_ord`/`hash_of` compare by bytes.
    fn try_struct_as_slice_loc(&mut self, sname: &str, sp: SlotId) -> Option<VarLoc> {
        let mname = flint_core::mangle_method_name(sname, "as_slice");
        let sig = self.checked.fns.get(&mname)?;
        if sig.params.len() != 1
            || sig.params[0].0 != ParamMode::Borrow
            || !matches!(sig.ret, Ty::SliceU8 | Ty::Str)
            || !sig.effects.is_empty()
        {
            return None;
        }
        let sret = self.new_val();
        self.emit(SsaInst::Alloca { dst: sret, bytes: 16 });
        let sret_slot = self.new_slot(SsaTy::Ptr);
        self.emit(SsaInst::SlotStore { slot: sret_slot, val: sret });
        let self_ptr = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: self_ptr, slot: sp, ty: SsaTy::Ptr });
        self.emit(SsaInst::Call {
            dst: None,
            callee: mname,
            args: vec![sret, self_ptr],
            ret_ty: SsaTy::Void,
        });
        let sr = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: sr, slot: sret_slot, ty: SsaTy::Ptr });
        let c0 = self.const_i64(0);
        let c1 = self.const_i64(1);
        let p = self.new_val();
        let l = self.new_val();
        self.emit(SsaInst::MemLoadU64 { dst: p, ptr: sr, idx: c0 });
        self.emit(SsaInst::MemLoadU64 { dst: l, ptr: sr, idx: c1 });
        let ps = self.new_slot(SsaTy::I64);
        let ls = self.new_slot(SsaTy::I64);
        self.emit(SsaInst::SlotStore { slot: ps, val: p });
        self.emit(SsaInst::SlotStore { slot: ls, val: l });
        Some(VarLoc::Slice(ps, ls, Ty::U8))
    }

    pub(super) fn lower_structural_eq(&mut self, a: &Expr, b: &Expr) -> Result<ValId, String> {
        let ta = self.infer_expr_ty(a);
        let tb = self.infer_expr_ty(b);
        if ta.is_int128() || tb.is_int128() {
            let is_s = ta == Ty::I128 || tb == Ty::I128;
            let va = self.lower_i128_expr(a, is_s)?;
            let vb = self.lower_i128_expr(b, is_s)?;
            return Ok(self.emit_i128_cmp(BinOp::Eq, is_s, va, vb));
        }
        let ty = if matches!(ta, Ty::RefinedUsize { .. } | Ty::FloatLit) { tb } else { ta };
        let (la, _) = self.lower_expr_to_varloc_borrowed(a)?;
        let (lb, _) = self.lower_expr_to_varloc_borrowed(b)?;
        self.emit_structural_eq_locs(&la, &lb, &ty)
    }

    fn emit_structural_eq_locs(&mut self, la: &VarLoc, lb: &VarLoc, ty: &Ty) -> Result<ValId, String> {
        match ty {
            Ty::I128 | Ty::U128 => {
                let (VarLoc::Int128(la_lo, la_hi, _), VarLoc::Int128(lb_lo, lb_hi, _)) = (la, lb) else {
                    return Err(format!("eq on non-int128 for `{ty}`"));
                };
                let alo = self.new_val();
                let ahi = self.new_val();
                let blo = self.new_val();
                let bhi = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: alo, slot: *la_lo, ty: SsaTy::I64 });
                self.emit(SsaInst::SlotLoad { dst: ahi, slot: *la_hi, ty: SsaTy::I64 });
                self.emit(SsaInst::SlotLoad { dst: blo, slot: *lb_lo, ty: SsaTy::I64 });
                self.emit(SsaInst::SlotLoad { dst: bhi, slot: *lb_hi, ty: SsaTy::I64 });
                Ok(self.emit_i128_cmp(BinOp::Eq, false, (alo, ahi), (blo, bhi)))
            }
            Ty::F32 | Ty::F64 | Ty::FloatLit => {
                let st = if *ty == Ty::F32 { SsaTy::F32 } else { SsaTy::F64 };
                let (VarLoc::Scalar(sa, _), VarLoc::Scalar(sb, _)) = (la, lb) else {
                    return Err("float eq on non-scalar".to_string());
                };
                let va = self.new_val();
                let vb = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: va, slot: *sa, ty: st });
                self.emit(SsaInst::SlotLoad { dst: vb, slot: *sb, ty: st });
                let dst = self.new_val();
                self.emit(SsaInst::FCmp { dst, op: SsaFCmpOp::Eq, ty: st, lhs: va, rhs: vb });
                Ok(dst)
            }
            Ty::SliceU8 | Ty::Str => {
                let (VarLoc::Slice(pa, la_s, _), VarLoc::Slice(pb, lb_s, _)) = (la, lb) else {
                    return Err("slice eq on non-slice".to_string());
                };
                let p1 = self.new_val();
                let l1 = self.new_val();
                let p2 = self.new_val();
                let l2 = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: p1, slot: *pa, ty: self.slots[pa.0 as usize] });
                self.emit(SsaInst::SlotLoad { dst: l1, slot: *la_s, ty: SsaTy::I64 });
                self.emit(SsaInst::SlotLoad { dst: p2, slot: *pb, ty: self.slots[pb.0 as usize] });
                self.emit(SsaInst::SlotLoad { dst: l2, slot: *lb_s, ty: SsaTy::I64 });
                let dst = self.new_val();
                self.emit(SsaInst::Call {
                    dst: Some(dst),
                    callee: "__flint_slice_u8_eq".to_string(),
                    args: vec![p1, l1, p2, l2],
                    ret_ty: SsaTy::I64,
                });
                Ok(dst)
            }
            Ty::Buf(elem) if **elem == Ty::U8 => {
                let (VarLoc::Buf(ha, _), VarLoc::Buf(hb, _)) = (la, lb) else {
                    return Err("buf eq on non-buf".to_string());
                };
                let c0 = self.const_i64(0);
                let c1 = self.const_i64(1);
                let h1 = self.new_val();
                let h2 = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: h1, slot: *ha, ty: SsaTy::I64 });
                self.emit(SsaInst::SlotLoad { dst: h2, slot: *hb, ty: SsaTy::I64 });
                let p1 = self.new_val();
                let l1 = self.new_val();
                let p2 = self.new_val();
                let l2 = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: p1, ptr: h1, idx: c0 });
                self.emit(SsaInst::MemLoadU64 { dst: l1, ptr: h1, idx: c1 });
                self.emit(SsaInst::MemLoadU64 { dst: p2, ptr: h2, idx: c0 });
                self.emit(SsaInst::MemLoadU64 { dst: l2, ptr: h2, idx: c1 });
                let dst = self.new_val();
                self.emit(SsaInst::Call {
                    dst: Some(dst),
                    callee: "__flint_slice_u8_eq".to_string(),
                    args: vec![p1, l1, p2, l2],
                    ret_ty: SsaTy::I64,
                });
                Ok(dst)
            }
            Ty::Struct(sname) => {
                let (VarLoc::StructPtr(_, sa), VarLoc::StructPtr(_, sb)) = (la, lb) else {
                    return Err("struct eq on non-struct".to_string());
                };
                if let (Some(sla), Some(slb)) = (
                    self.try_struct_as_slice_loc(sname, *sa),
                    self.try_struct_as_slice_loc(sname, *sb),
                ) {
                    return self.emit_structural_eq_locs(&sla, &slb, &Ty::SliceU8);
                }
                let sinfo = self.checked.structs[sname].clone();
                let res_slot = self.new_slot(SsaTy::I64);
                let c1 = self.const_i64(1);
                self.emit(SsaInst::SlotStore { slot: res_slot, val: c1 });
                for (fi, (_, fty, _)) in sinfo.fields.iter().enumerate() {
                    let woff = struct_field_word_off_checked(self.checked, sname, fi) as u64;
                    let cur = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: cur, slot: res_slot, ty: SsaTy::I64 });
                    let chk_bb = self.new_block(false);
                    let skip_bb = self.new_block(false);
                    self.terminate(Terminator::Branch {
                        cond: cur,
                        then_bb: chk_bb,
                        then_args: Vec::new(),
                        else_bb: skip_bb,
                        else_args: Vec::new(),
                    });
                    self.cur_bb = chk_bb;
                    let pa = self.new_val();
                    let pb = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: pa, slot: *sa, ty: SsaTy::Ptr });
                    self.emit(SsaInst::SlotLoad { dst: pb, slot: *sb, ty: SsaTy::Ptr });
                    let fla = self.materialize_mem_field_loc(pa, woff, fty);
                    let flb = self.materialize_mem_field_loc(pb, woff, fty);
                    let feq = self.emit_structural_eq_locs(&fla, &flb, fty)?;
                    self.emit(SsaInst::SlotStore { slot: res_slot, val: feq });
                    self.terminate(Terminator::Jump { target: skip_bb, args: Vec::new() });
                    self.cur_bb = skip_bb;
                }
                let out = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: out, slot: res_slot, ty: SsaTy::I64 });
                Ok(out)
            }
            Ty::Enum(ename) => {
                let (VarLoc::EnumPtr(_, sa), VarLoc::EnumPtr(_, sb)) = (la, lb) else {
                    return Err("enum eq on non-enum".to_string());
                };
                let einfo = self.checked.enums[ename].clone();
                let res_slot = self.new_slot(SsaTy::I64);
                let c0 = self.const_i64(0);
                self.emit(SsaInst::SlotStore { slot: res_slot, val: c0 });
                let pa = self.new_val();
                let pb = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: pa, slot: *sa, ty: SsaTy::Ptr });
                self.emit(SsaInst::SlotLoad { dst: pb, slot: *sb, ty: SsaTy::Ptr });
                let ta = self.new_val();
                let tb = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: ta, ptr: pa, idx: c0 });
                self.emit(SsaInst::MemLoadU64 { dst: tb, ptr: pb, idx: c0 });
                let tag_eq = self.new_val();
                self.emit(SsaInst::BinOp { dst: tag_eq, op: SsaBinOp::Eq, lhs: ta, rhs: tb });
                let same_bb = self.new_block(false);
                let done_bb = self.new_block(false);
                self.terminate(Terminator::Branch {
                    cond: tag_eq,
                    then_bb: same_bb,
                    then_args: Vec::new(),
                    else_bb: done_bb,
                    else_args: Vec::new(),
                });
                self.cur_bb = same_bb;
                let c1 = self.const_i64(1);
                self.emit(SsaInst::SlotStore { slot: res_slot, val: c1 });
                for (_, ptys, tag) in &einfo.variants {
                    if ptys.is_empty() {
                        continue;
                    }
                    let pa2 = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: pa2, slot: *sa, ty: SsaTy::Ptr });
                    let ta2 = self.new_val();
                    self.emit(SsaInst::MemLoadU64 { dst: ta2, ptr: pa2, idx: c0 });
                    let tc = self.const_i64(*tag as u64);
                    let is_v = self.new_val();
                    self.emit(SsaInst::BinOp { dst: is_v, op: SsaBinOp::Eq, lhs: ta2, rhs: tc });
                    let v_bb = self.new_block(false);
                    let next_v = self.new_block(false);
                    self.terminate(Terminator::Branch {
                        cond: is_v,
                        then_bb: v_bb,
                        then_args: Vec::new(),
                        else_bb: next_v,
                        else_args: Vec::new(),
                    });
                    self.cur_bb = v_bb;
                    let mut woff = 1u64;
                    for pty in ptys {
                        let pa3 = self.new_val();
                        let pb3 = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: pa3, slot: *sa, ty: SsaTy::Ptr });
                        self.emit(SsaInst::SlotLoad { dst: pb3, slot: *sb, ty: SsaTy::Ptr });
                        let fla = self.materialize_mem_field_loc(pa3, woff, pty);
                        let flb = self.materialize_mem_field_loc(pb3, woff, pty);
                        let feq = self.emit_structural_eq_locs(&fla, &flb, pty)?;
                        let prev = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: prev, slot: res_slot, ty: SsaTy::I64 });
                        let comb = self.new_val();
                        self.emit(SsaInst::BinOp { dst: comb, op: SsaBinOp::BitAnd, lhs: prev, rhs: feq });
                        self.emit(SsaInst::SlotStore { slot: res_slot, val: comb });
                        woff += field_ty_word_count_checked(self.checked, pty) as u64;
                    }
                    self.terminate(Terminator::Jump { target: next_v, args: Vec::new() });
                    self.cur_bb = next_v;
                }
                self.terminate(Terminator::Jump { target: done_bb, args: Vec::new() });
                self.cur_bb = done_bb;
                let out = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: out, slot: res_slot, ty: SsaTy::I64 });
                Ok(out)
            }
            _ => {
                let (VarLoc::Scalar(sa, sta), VarLoc::Scalar(sb, stb)) = (la, lb) else {
                    return Err(format!("eq unsupported for `{ty}`"));
                };
                let va = self.new_val();
                let vb = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: va, slot: *sa, ty: *sta });
                self.emit(SsaInst::SlotLoad { dst: vb, slot: *sb, ty: *stb });
                let dst = self.new_val();
                self.emit(SsaInst::BinOp { dst, op: SsaBinOp::Eq, lhs: va, rhs: vb });
                Ok(dst)
            }
        }
    }

    pub(super) fn lower_structural_cmp(&mut self, a: &Expr, b: &Expr) -> Result<ValId, String> {
        let ta = self.infer_expr_ty(a);
        let tb = self.infer_expr_ty(b);
        if ta.is_int128() || tb.is_int128() {
            let is_s = ta == Ty::I128 || tb == Ty::I128;
            let va = self.lower_i128_expr(a, is_s)?;
            let vb = self.lower_i128_expr(b, is_s)?;
            let lt = self.emit_i128_cmp(BinOp::Lt, is_s, va, vb);
            let gt = self.emit_i128_cmp(BinOp::Gt, is_s, va, vb);
            let dst = self.new_val();
            self.emit(SsaInst::BinOp { dst, op: SsaBinOp::Sub, lhs: gt, rhs: lt });
            return Ok(dst);
        }
        let ty = if matches!(ta, Ty::RefinedUsize { .. } | Ty::FloatLit) { tb } else { ta };
        let (la, _) = self.lower_expr_to_varloc_borrowed(a)?;
        let (lb, _) = self.lower_expr_to_varloc_borrowed(b)?;
        self.emit_structural_cmp_locs(&la, &lb, &ty)
    }

    fn emit_structural_cmp_locs(&mut self, la: &VarLoc, lb: &VarLoc, ty: &Ty) -> Result<ValId, String> {
        match ty {
            Ty::I128 | Ty::U128 => {
                let (VarLoc::Int128(la_lo, la_hi, _), VarLoc::Int128(lb_lo, lb_hi, _)) = (la, lb) else {
                    return Err(format!("cmp_ord on non-int128 for `{ty}`"));
                };
                let alo = self.new_val();
                let ahi = self.new_val();
                let blo = self.new_val();
                let bhi = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: alo, slot: *la_lo, ty: SsaTy::I64 });
                self.emit(SsaInst::SlotLoad { dst: ahi, slot: *la_hi, ty: SsaTy::I64 });
                self.emit(SsaInst::SlotLoad { dst: blo, slot: *lb_lo, ty: SsaTy::I64 });
                self.emit(SsaInst::SlotLoad { dst: bhi, slot: *lb_hi, ty: SsaTy::I64 });
                let is_s = matches!(ty, Ty::I128);
                let lt = self.emit_i128_cmp(BinOp::Lt, is_s, (alo, ahi), (blo, bhi));
                let gt = self.emit_i128_cmp(BinOp::Gt, is_s, (alo, ahi), (blo, bhi));
                let dst = self.new_val();
                self.emit(SsaInst::BinOp { dst, op: SsaBinOp::Sub, lhs: gt, rhs: lt });
                Ok(dst)
            }
            Ty::F32 | Ty::F64 | Ty::FloatLit => {
                let st = if *ty == Ty::F32 { SsaTy::F32 } else { SsaTy::F64 };
                let (VarLoc::Scalar(sa, _), VarLoc::Scalar(sb, _)) = (la, lb) else {
                    return Err("float cmp_ord on non-scalar".to_string());
                };
                let va = self.new_val();
                let vb = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: va, slot: *sa, ty: st });
                self.emit(SsaInst::SlotLoad { dst: vb, slot: *sb, ty: st });
                let lt = self.new_val();
                let gt = self.new_val();
                self.emit(SsaInst::FCmp { dst: lt, op: SsaFCmpOp::Lt, ty: st, lhs: va, rhs: vb });
                self.emit(SsaInst::FCmp { dst: gt, op: SsaFCmpOp::Gt, ty: st, lhs: va, rhs: vb });
                let diff = self.new_val();
                self.emit(SsaInst::BinOp { dst: diff, op: SsaBinOp::Sub, lhs: gt, rhs: lt });
                // Handle NaN deterministically: NaN > any non-NaN; NaN == NaN -> 0
                let a_eq_a = self.new_val();
                let b_eq_b = self.new_val();
                self.emit(SsaInst::FCmp { dst: a_eq_a, op: SsaFCmpOp::Eq, ty: st, lhs: va, rhs: va });
                self.emit(SsaInst::FCmp { dst: b_eq_b, op: SsaFCmpOp::Eq, ty: st, lhs: vb, rhs: vb });
                let a_nan = self.new_val();
                let b_nan = self.new_val();
                self.emit(SsaInst::Not { dst: a_nan, val: a_eq_a });
                self.emit(SsaInst::Not { dst: b_nan, val: b_eq_b });
                let nan_ord = self.new_val();
                self.emit(SsaInst::BinOp { dst: nan_ord, op: SsaBinOp::Sub, lhs: a_nan, rhs: b_nan });
                let either_nan = self.new_val();
                self.emit(SsaInst::BinOp { dst: either_nan, op: SsaBinOp::BitOr, lhs: a_nan, rhs: b_nan });
                let out = self.new_val();
                self.emit(SsaInst::Select { dst: out, cond: either_nan, if_true: nan_ord, if_false: diff });
                Ok(out)
            }
            Ty::SliceU8 | Ty::Str => {
                let (VarLoc::Slice(pa, la_s, _), VarLoc::Slice(pb, lb_s, _)) = (la, lb) else {
                    return Err("slice cmp_ord on non-slice".to_string());
                };
                let p1 = self.new_val();
                let l1 = self.new_val();
                let p2 = self.new_val();
                let l2 = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: p1, slot: *pa, ty: self.slots[pa.0 as usize] });
                self.emit(SsaInst::SlotLoad { dst: l1, slot: *la_s, ty: SsaTy::I64 });
                self.emit(SsaInst::SlotLoad { dst: p2, slot: *pb, ty: self.slots[pb.0 as usize] });
                self.emit(SsaInst::SlotLoad { dst: l2, slot: *lb_s, ty: SsaTy::I64 });
                let dst = self.new_val();
                self.emit(SsaInst::Call {
                    dst: Some(dst),
                    callee: "__flint_slice_u8_cmp".to_string(),
                    args: vec![p1, l1, p2, l2],
                    ret_ty: SsaTy::I64,
                });
                Ok(dst)
            }
            Ty::Buf(elem) if **elem == Ty::U8 => {
                let (VarLoc::Buf(ha, _), VarLoc::Buf(hb, _)) = (la, lb) else {
                    return Err("buf cmp_ord on non-buf".to_string());
                };
                let c0 = self.const_i64(0);
                let c1 = self.const_i64(1);
                let h1 = self.new_val();
                let h2 = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: h1, slot: *ha, ty: SsaTy::I64 });
                self.emit(SsaInst::SlotLoad { dst: h2, slot: *hb, ty: SsaTy::I64 });
                let p1 = self.new_val();
                let l1 = self.new_val();
                let p2 = self.new_val();
                let l2 = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: p1, ptr: h1, idx: c0 });
                self.emit(SsaInst::MemLoadU64 { dst: l1, ptr: h1, idx: c1 });
                self.emit(SsaInst::MemLoadU64 { dst: p2, ptr: h2, idx: c0 });
                self.emit(SsaInst::MemLoadU64 { dst: l2, ptr: h2, idx: c1 });
                let dst = self.new_val();
                self.emit(SsaInst::Call {
                    dst: Some(dst),
                    callee: "__flint_slice_u8_cmp".to_string(),
                    args: vec![p1, l1, p2, l2],
                    ret_ty: SsaTy::I64,
                });
                Ok(dst)
            }
            Ty::Struct(sname) => {
                let (VarLoc::StructPtr(_, sa), VarLoc::StructPtr(_, sb)) = (la, lb) else {
                    return Err("struct cmp_ord on non-struct".to_string());
                };
                if let (Some(sla), Some(slb)) = (
                    self.try_struct_as_slice_loc(sname, *sa),
                    self.try_struct_as_slice_loc(sname, *sb),
                ) {
                    return self.emit_structural_cmp_locs(&sla, &slb, &Ty::SliceU8);
                }
                let sinfo = self.checked.structs[sname].clone();
                let res_slot = self.new_slot(SsaTy::I64);
                let c0 = self.const_i64(0);
                self.emit(SsaInst::SlotStore { slot: res_slot, val: c0 });
                for (fi, (_, fty, _)) in sinfo.fields.iter().enumerate() {
                    let woff = struct_field_word_off_checked(self.checked, sname, fi) as u64;
                    let cur = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: cur, slot: res_slot, ty: SsaTy::I64 });
                    let is_eq = self.new_val();
                    self.emit(SsaInst::BinOp { dst: is_eq, op: SsaBinOp::Eq, lhs: cur, rhs: c0 });
                    let chk_bb = self.new_block(false);
                    let skip_bb = self.new_block(false);
                    self.terminate(Terminator::Branch {
                        cond: is_eq,
                        then_bb: chk_bb,
                        then_args: Vec::new(),
                        else_bb: skip_bb,
                        else_args: Vec::new(),
                    });
                    self.cur_bb = chk_bb;
                    let pa = self.new_val();
                    let pb = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: pa, slot: *sa, ty: SsaTy::Ptr });
                    self.emit(SsaInst::SlotLoad { dst: pb, slot: *sb, ty: SsaTy::Ptr });
                    let fla = self.materialize_mem_field_loc(pa, woff, fty);
                    let flb = self.materialize_mem_field_loc(pb, woff, fty);
                    let fc = self.emit_structural_cmp_locs(&fla, &flb, fty)?;
                    self.emit(SsaInst::SlotStore { slot: res_slot, val: fc });
                    self.terminate(Terminator::Jump { target: skip_bb, args: Vec::new() });
                    self.cur_bb = skip_bb;
                }
                let out = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: out, slot: res_slot, ty: SsaTy::I64 });
                Ok(out)
            }
            _ => {
                let (VarLoc::Scalar(sa, sta), VarLoc::Scalar(sb, stb)) = (la, lb) else {
                    return Err(format!("cmp_ord unsupported for `{ty}`"));
                };
                let va = self.new_val();
                let vb = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: va, slot: *sa, ty: *sta });
                self.emit(SsaInst::SlotLoad { dst: vb, slot: *sb, ty: *stb });
                let (lt_op, gt_op) = if ty.is_signed_int() {
                    (SsaBinOp::SLt, SsaBinOp::SGt)
                } else {
                    (SsaBinOp::Lt, SsaBinOp::Gt)
                };
                let lt = self.new_val();
                let gt = self.new_val();
                self.emit(SsaInst::BinOp { dst: lt, op: lt_op, lhs: va, rhs: vb });
                self.emit(SsaInst::BinOp { dst: gt, op: gt_op, lhs: va, rhs: vb });
                let dst = self.new_val();
                self.emit(SsaInst::BinOp { dst, op: SsaBinOp::Sub, lhs: gt, rhs: lt });
                Ok(dst)
            }
        }
    }

    pub(super) fn lower_fast_hash(&mut self, expr: &Expr) -> Result<ValId, String> {
        let ty = self.infer_expr_ty(expr);
        let (loc, _) = self.lower_expr_to_varloc_borrowed(expr)?;
        self.emit_fast_hash_loc(&loc, &ty)
    }

    fn emit_fast_hash_loc(&mut self, loc: &VarLoc, ty: &Ty) -> Result<ValId, String> {
        match ty {
            Ty::I128 | Ty::U128 => {
                let VarLoc::Int128(ls, hs, _) = loc else {
                    return Err("fast_hash on non-int128".to_string());
                };
                let lo = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: lo, slot: *ls, ty: SsaTy::I64 });
                let h0 = self.new_val();
                self.emit(SsaInst::Call {
                    dst: Some(h0),
                    callee: "__flint_fast_hash_u64".to_string(),
                    args: vec![lo],
                    ret_ty: SsaTy::I64,
                });
                let hi = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: hi, slot: *hs, ty: SsaTy::I64 });
                let x = self.new_val();
                self.emit(SsaInst::BinOp { dst: x, op: SsaBinOp::BitXor, lhs: h0, rhs: hi });
                let dst = self.new_val();
                self.emit(SsaInst::Call {
                    dst: Some(dst),
                    callee: "__flint_fast_hash_u64".to_string(),
                    args: vec![x],
                    ret_ty: SsaTy::I64,
                });
                Ok(dst)
            }
            Ty::SliceU8 | Ty::Str => {
                let VarLoc::Slice(ps, ls, _) = loc else {
                    return Err("fast_hash on non-slice".to_string());
                };
                let p = self.new_val();
                let l = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: p, slot: *ps, ty: self.slots[ps.0 as usize] });
                self.emit(SsaInst::SlotLoad { dst: l, slot: *ls, ty: SsaTy::I64 });
                let dst = self.new_val();
                self.emit(SsaInst::Call {
                    dst: Some(dst),
                    callee: "__flint_fast_hash_bytes".to_string(),
                    args: vec![p, l],
                    ret_ty: SsaTy::I64,
                });
                Ok(dst)
            }
            Ty::Buf(elem) if **elem == Ty::U8 => {
                let VarLoc::Buf(hs, _) = loc else {
                    return Err("fast_hash on non-buf".to_string());
                };
                let c0 = self.const_i64(0);
                let c1 = self.const_i64(1);
                let h = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: h, slot: *hs, ty: SsaTy::I64 });
                let p = self.new_val();
                let l = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: p, ptr: h, idx: c0 });
                self.emit(SsaInst::MemLoadU64 { dst: l, ptr: h, idx: c1 });
                let dst = self.new_val();
                self.emit(SsaInst::Call {
                    dst: Some(dst),
                    callee: "__flint_fast_hash_bytes".to_string(),
                    args: vec![p, l],
                    ret_ty: SsaTy::I64,
                });
                Ok(dst)
            }
            Ty::Struct(sname) => {
                let VarLoc::StructPtr(_, sp) = loc else {
                    return Err("fast_hash on non-struct".to_string());
                };
                if let Some(sl) = self.try_struct_as_slice_loc(sname, *sp) {
                    return self.emit_fast_hash_loc(&sl, &Ty::SliceU8);
                }
                let sinfo = self.checked.structs[sname].clone();
                let acc_slot = self.new_slot(SsaTy::I64);
                let seed = self.const_i64(0x517c_c1b7_2722_0a95);
                self.emit(SsaInst::SlotStore { slot: acc_slot, val: seed });
                for (fi, (_, fty, _)) in sinfo.fields.iter().enumerate() {
                    let woff = struct_field_word_off_checked(self.checked, sname, fi) as u64;
                    let ptr = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: ptr, slot: *sp, ty: SsaTy::Ptr });
                    let floc = self.materialize_mem_field_loc(ptr, woff, fty);
                    let fh = self.emit_fast_hash_loc(&floc, fty)?;
                    let acc = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: acc, slot: acc_slot, ty: SsaTy::I64 });
                    let x = self.new_val();
                    self.emit(SsaInst::BinOp { dst: x, op: SsaBinOp::BitXor, lhs: acc, rhs: fh });
                    let mixed = self.new_val();
                    self.emit(SsaInst::Call {
                        dst: Some(mixed),
                        callee: "__flint_fast_hash_u64".to_string(),
                        args: vec![x],
                        ret_ty: SsaTy::I64,
                    });
                    self.emit(SsaInst::SlotStore { slot: acc_slot, val: mixed });
                }
                let out = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: out, slot: acc_slot, ty: SsaTy::I64 });
                Ok(out)
            }
            _ => {
                let VarLoc::Scalar(s, st) = loc else {
                    return Err(format!("fast_hash_of unsupported for `{ty}`"));
                };
                let v = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: v, slot: *s, ty: *st });
                let bits = self.pack_field_to_u64(ty, v);
                let dst = self.new_val();
                self.emit(SsaInst::Call {
                    dst: Some(dst),
                    callee: "__flint_fast_hash_u64".to_string(),
                    args: vec![bits],
                    ret_ty: SsaTy::I64,
                });
                Ok(dst)
            }
        }
    }

    pub(super) fn lower_sip_hash(&mut self, expr: &Expr, k0: ValId, k1: ValId) -> Result<ValId, String> {
        let k0_s = self.new_slot(SsaTy::I64);
        let k1_s = self.new_slot(SsaTy::I64);
        self.emit(SsaInst::SlotStore { slot: k0_s, val: k0 });
        self.emit(SsaInst::SlotStore { slot: k1_s, val: k1 });
        let ty = self.infer_expr_ty(expr);
        let (loc, _) = self.lower_expr_to_varloc_borrowed(expr)?;
        self.emit_sip_hash_loc(&loc, &ty, k0_s, k1_s)
    }

    fn emit_sip_hash_loc(
        &mut self,
        loc: &VarLoc,
        ty: &Ty,
        k0_s: SlotId,
        k1_s: SlotId,
    ) -> Result<ValId, String> {
        match ty {
            Ty::I128 | Ty::U128 => {
                let VarLoc::Int128(ls, hs, _) = loc else {
                    return Err("sip_hash on non-int128".to_string());
                };
                let lo = self.new_val();
                let k0 = self.new_val();
                let k1 = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: lo, slot: *ls, ty: SsaTy::I64 });
                self.emit(SsaInst::SlotLoad { dst: k0, slot: k0_s, ty: SsaTy::I64 });
                self.emit(SsaInst::SlotLoad { dst: k1, slot: k1_s, ty: SsaTy::I64 });
                let h0 = self.new_val();
                self.emit(SsaInst::Call {
                    dst: Some(h0),
                    callee: "__flint_siphash13_u64".to_string(),
                    args: vec![lo, k0, k1],
                    ret_ty: SsaTy::I64,
                });
                let hi = self.new_val();
                let k0b = self.new_val();
                let k1b = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: hi, slot: *hs, ty: SsaTy::I64 });
                self.emit(SsaInst::SlotLoad { dst: k0b, slot: k0_s, ty: SsaTy::I64 });
                self.emit(SsaInst::SlotLoad { dst: k1b, slot: k1_s, ty: SsaTy::I64 });
                let x = self.new_val();
                self.emit(SsaInst::BinOp { dst: x, op: SsaBinOp::BitXor, lhs: h0, rhs: hi });
                let dst = self.new_val();
                self.emit(SsaInst::Call {
                    dst: Some(dst),
                    callee: "__flint_siphash13_u64".to_string(),
                    args: vec![x, k0b, k1b],
                    ret_ty: SsaTy::I64,
                });
                Ok(dst)
            }
            Ty::SliceU8 | Ty::Str => {
                let VarLoc::Slice(ps, ls, _) = loc else {
                    return Err("sip_hash on non-slice".to_string());
                };
                let p = self.new_val();
                let l = self.new_val();
                let k0 = self.new_val();
                let k1 = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: p, slot: *ps, ty: self.slots[ps.0 as usize] });
                self.emit(SsaInst::SlotLoad { dst: l, slot: *ls, ty: SsaTy::I64 });
                self.emit(SsaInst::SlotLoad { dst: k0, slot: k0_s, ty: SsaTy::I64 });
                self.emit(SsaInst::SlotLoad { dst: k1, slot: k1_s, ty: SsaTy::I64 });
                let dst = self.new_val();
                self.emit(SsaInst::Call {
                    dst: Some(dst),
                    callee: "__flint_siphash13_bytes".to_string(),
                    args: vec![p, l, k0, k1],
                    ret_ty: SsaTy::I64,
                });
                Ok(dst)
            }
            Ty::Buf(elem) if **elem == Ty::U8 => {
                let VarLoc::Buf(hs, _) = loc else {
                    return Err("sip_hash on non-buf".to_string());
                };
                let c0 = self.const_i64(0);
                let c1 = self.const_i64(1);
                let h = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: h, slot: *hs, ty: SsaTy::I64 });
                let p = self.new_val();
                let l = self.new_val();
                let k0 = self.new_val();
                let k1 = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: p, ptr: h, idx: c0 });
                self.emit(SsaInst::MemLoadU64 { dst: l, ptr: h, idx: c1 });
                self.emit(SsaInst::SlotLoad { dst: k0, slot: k0_s, ty: SsaTy::I64 });
                self.emit(SsaInst::SlotLoad { dst: k1, slot: k1_s, ty: SsaTy::I64 });
                let dst = self.new_val();
                self.emit(SsaInst::Call {
                    dst: Some(dst),
                    callee: "__flint_siphash13_bytes".to_string(),
                    args: vec![p, l, k0, k1],
                    ret_ty: SsaTy::I64,
                });
                Ok(dst)
            }
            Ty::Struct(sname) => {
                let VarLoc::StructPtr(_, sp) = loc else {
                    return Err("sip_hash on non-struct".to_string());
                };
                if let Some(sl) = self.try_struct_as_slice_loc(sname, *sp) {
                    return self.emit_sip_hash_loc(&sl, &Ty::SliceU8, k0_s, k1_s);
                }
                let sinfo = self.checked.structs[sname].clone();
                let acc_slot = self.new_slot(SsaTy::I64);
                let k0_init = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: k0_init, slot: k0_s, ty: SsaTy::I64 });
                self.emit(SsaInst::SlotStore { slot: acc_slot, val: k0_init });
                for (fi, (_, fty, _)) in sinfo.fields.iter().enumerate() {
                    let woff = struct_field_word_off_checked(self.checked, sname, fi) as u64;
                    let ptr = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: ptr, slot: *sp, ty: SsaTy::Ptr });
                    let floc = self.materialize_mem_field_loc(ptr, woff, fty);
                    let fh = self.emit_sip_hash_loc(&floc, fty, k0_s, k1_s)?;
                    let acc = self.new_val();
                    let k0 = self.new_val();
                    let k1 = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: acc, slot: acc_slot, ty: SsaTy::I64 });
                    self.emit(SsaInst::SlotLoad { dst: k0, slot: k0_s, ty: SsaTy::I64 });
                    self.emit(SsaInst::SlotLoad { dst: k1, slot: k1_s, ty: SsaTy::I64 });
                    let x = self.new_val();
                    self.emit(SsaInst::BinOp { dst: x, op: SsaBinOp::BitXor, lhs: acc, rhs: fh });
                    let mixed = self.new_val();
                    self.emit(SsaInst::Call {
                        dst: Some(mixed),
                        callee: "__flint_siphash13_u64".to_string(),
                        args: vec![x, k0, k1],
                        ret_ty: SsaTy::I64,
                    });
                    self.emit(SsaInst::SlotStore { slot: acc_slot, val: mixed });
                }
                let out = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: out, slot: acc_slot, ty: SsaTy::I64 });
                Ok(out)
            }
            _ => {
                let VarLoc::Scalar(s, st) = loc else {
                    return Err(format!("sip_hash_of unsupported for `{ty}`"));
                };
                let v = self.new_val();
                let k0 = self.new_val();
                let k1 = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: v, slot: *s, ty: *st });
                self.emit(SsaInst::SlotLoad { dst: k0, slot: k0_s, ty: SsaTy::I64 });
                self.emit(SsaInst::SlotLoad { dst: k1, slot: k1_s, ty: SsaTy::I64 });
                let bits = self.pack_field_to_u64(ty, v);
                let dst = self.new_val();
                self.emit(SsaInst::Call {
                    dst: Some(dst),
                    callee: "__flint_siphash13_u64".to_string(),
                    args: vec![bits, k0, k1],
                    ret_ty: SsaTy::I64,
                });
                Ok(dst)
            }
        }
    }
}

pub(super) fn buf_ctor_elem_ty_with_args(
    callee: &str,
    type_args: &[TypeExpr],
    checked: &CheckedProgram,
) -> Option<Ty> {
    if matches!(callee, "Buf::new" | "Buf::with_cap" | "Buf::zeros") {
        let te = type_args.first()?;
        return resolve_type_expr_ssa(te, checked);
    }
    buf_ctor_elem_ty(callee, checked)
}

pub(super) fn resolve_type_expr_ssa(te: &TypeExpr, checked: &CheckedProgram) -> Option<Ty> {
    match te {
        TypeExpr::Named(n) => match n.as_str() {
            "bool" => Some(Ty::Bool),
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
            "str" => Some(Ty::Str),
            "void" => Some(Ty::Void),
            "FnPtr" => Some(Ty::FnPtr(None)),
            "AtomicU32" => Some(Ty::AtomicU32),
            "AtomicU64" => Some(Ty::AtomicU64),
            "AtomicBool" => Some(Ty::AtomicBool),
            "u8x16" => Some(Ty::U8x16),
            "u8x32" => Some(Ty::U8x32),
            "u8x64" => Some(Ty::U8x64),
            "i16x8" => Some(Ty::I16x8),
            "f32x4" => Some(Ty::F32x4),
            "f32x8" => Some(Ty::F32x8),
            "f32x16" => Some(Ty::F32x16),
            "f64x2" => Some(Ty::F64x2),
            "f64x4" => Some(Ty::F64x4),
            "f64x8" => Some(Ty::F64x8),
            other => {
                if checked.structs.contains_key(other) {
                    Some(Ty::Struct(other.to_string()))
                } else if checked.enums.contains_key(other) {
                    Some(Ty::Enum(other.to_string()))
                } else {
                    None
                }
            }
        },
        TypeExpr::Slice(inner) => match resolve_type_expr_ssa(inner, checked)? {
            Ty::U8 => Some(Ty::SliceU8),
            other => Some(Ty::Slice(Box::new(other))),
        },
        TypeExpr::Buf(inner) => Some(Ty::Buf(Box::new(resolve_type_expr_ssa(inner, checked)?))),
        TypeExpr::Box(inner) => Some(Ty::Box(Box::new(resolve_type_expr_ssa(inner, checked)?))),
        TypeExpr::Array(inner, n) => {
            Some(Ty::Array(Box::new(resolve_type_expr_ssa(inner, checked)?), *n))
        }
        TypeExpr::Refined { base, lo, hi, inclusive } => {
            let hi_inc = if *inclusive { *hi } else { hi.saturating_sub(1) };
            let _ = base;
            Some(Ty::RefinedUsize { lo: *lo, hi: hi_inc })
        }
        TypeExpr::Generic { .. } => None,
        TypeExpr::FnPtr { params, ret, .. } => {
            let ps: Option<Vec<Ty>> = params
                .iter()
                .map(|p| resolve_type_expr_ssa(p, checked))
                .collect();
            let rt = resolve_type_expr_ssa(ret, checked)?;
            Some(Ty::FnPtr(Some((ps?, Box::new(rt)))))
        }
    }
}

// =============================================================================
// Shared Synthesized Runtime Helpers (pruned automatically if unreachable!)
// =============================================================================

pub(super) struct HelperBuilder {
    pub(super) name: String,
    pub(super) params: Vec<(String, SsaTy)>,
    pub(super) ret: SsaTy,
    pub(super) slots: Vec<SsaTy>,
    pub(super) blocks: Vec<SsaBlock>,
    pub(super) cur_bb: BlockId,
    pub(super) next_val: u32,
}

impl HelperBuilder {
    pub(super) fn new(name: &str, params: Vec<(&str, SsaTy)>, ret: SsaTy) -> (Self, Vec<ValId>) {
        let mut pvals = Vec::new();
        let mut bparams = Vec::new();
        let mut fparams = Vec::new();
        for (i, (pn, pt)) in params.into_iter().enumerate() {
            let v = ValId(i as u32);
            pvals.push(v);
            bparams.push((v, pt));
            fparams.push((pn.to_string(), pt));
        }
        let next_val = pvals.len() as u32;
        let bb0 = SsaBlock {
            id: BlockId(0),
            params: bparams,
            insts: Vec::new(),
            term: Terminator::Return(None),
            is_loop_header: false,
            inline_exit: None,
        };
        (
            Self {
                name: name.to_string(),
                params: fparams,
                ret,
                slots: Vec::new(),
                blocks: vec![bb0],
                cur_bb: BlockId(0),
                next_val,
            },
            pvals,
        )
    }

    pub(super) fn nv(&mut self) -> ValId {
        let v = ValId(self.next_val);
        self.next_val += 1;
        v
    }

    pub(super) fn slot(&mut self, ty: SsaTy) -> SlotId {
        let s = SlotId(self.slots.len() as u32);
        self.slots.push(ty);
        s
    }

    pub(super) fn bb(&mut self, is_loop: bool) -> BlockId {
        let id = BlockId(self.blocks.len() as u32);
        self.blocks.push(SsaBlock {
            id,
            params: Vec::new(),
            insts: Vec::new(),
            term: Terminator::Return(None),
            is_loop_header: is_loop,
            inline_exit: None,
        });
        id
    }

    pub(super) fn emit(&mut self, inst: SsaInst) {
        self.blocks[self.cur_bb.0 as usize].insts.push(inst);
    }

    pub(super) fn term(&mut self, t: Terminator) {
        self.blocks[self.cur_bb.0 as usize].term = t;
    }

    pub(super) fn ci(&mut self, v: u64) -> ValId {
        let d = self.nv();
        self.emit(SsaInst::ConstI64 { dst: d, val: v });
        d
    }

    pub(super) fn bin(&mut self, op: SsaBinOp, lhs: ValId, rhs: ValId) -> ValId {
        let d = self.nv();
        self.emit(SsaInst::BinOp { dst: d, op, lhs, rhs });
        d
    }

    pub(super) fn ld_slot(&mut self, slot: SlotId) -> ValId {
        let ty = self.slots[slot.0 as usize];
        let d = self.nv();
        self.emit(SsaInst::SlotLoad { dst: d, slot, ty });
        d
    }

    pub(super) fn st_slot(&mut self, slot: SlotId, val: ValId) {
        self.emit(SsaInst::SlotStore { slot, val });
    }

    fn rotl64(&mut self, x: ValId, k: u64) -> ValId {
        let ck = self.ci(k);
        let cr = self.ci(64 - k);
        let a = self.bin(SsaBinOp::Shl, x, ck);
        let b = self.bin(SsaBinOp::Shr, x, cr);
        self.bin(SsaBinOp::BitOr, a, b)
    }

    fn sipround(&mut self, v0: &mut ValId, v1: &mut ValId, v2: &mut ValId, v3: &mut ValId) {
        *v0 = self.bin(SsaBinOp::Add, *v0, *v1);
        *v1 = self.rotl64(*v1, 13);
        *v1 = self.bin(SsaBinOp::BitXor, *v1, *v0);
        *v0 = self.rotl64(*v0, 32);
        *v2 = self.bin(SsaBinOp::Add, *v2, *v3);
        *v3 = self.rotl64(*v3, 16);
        *v3 = self.bin(SsaBinOp::BitXor, *v3, *v2);
        *v0 = self.bin(SsaBinOp::Add, *v0, *v3);
        *v3 = self.rotl64(*v3, 21);
        *v3 = self.bin(SsaBinOp::BitXor, *v3, *v0);
        *v2 = self.bin(SsaBinOp::Add, *v2, *v1);
        *v1 = self.rotl64(*v1, 17);
        *v1 = self.bin(SsaBinOp::BitXor, *v1, *v2);
        *v2 = self.rotl64(*v2, 32);
    }

    pub(super) fn finish(self) -> SsaFn {
        SsaFn {
            name: self.name,
            export_name: None,
            params: self.params,
            ret: self.ret,
            c_abi: None,
            slots: self.slots,
            inline_hint: InlineHint::Never,
            blocks: self.blocks,
            next_val: self.next_val,
        }
    }
}

pub(super) fn synth_intrinsic_helpers() -> Vec<SsaFn> {
    vec![
        synth_slice_u8_eq_fn(),
        synth_slice_u8_cmp_fn(),
        synth_fast_hash_u64_fn(),
        synth_fast_hash_bytes_fn(),
        synth_siphash13_u64_fn(),
        synth_siphash13_bytes_fn(),
    ]
}

fn synth_slice_u8_eq_fn() -> SsaFn {
    let (mut h, ps) = HelperBuilder::new(
        "__flint_slice_u8_eq",
        vec![("p1", SsaTy::I64), ("l1", SsaTy::I64), ("p2", SsaTy::I64), ("l2", SsaTy::I64)],
        SsaTy::I64,
    );
    let sp1 = h.slot(SsaTy::I64);
    let sl1 = h.slot(SsaTy::I64);
    let sp2 = h.slot(SsaTy::I64);
    let si = h.slot(SsaTy::I64);
    h.st_slot(sp1, ps[0]);
    h.st_slot(sl1, ps[1]);
    h.st_slot(sp2, ps[2]);
    let c0 = h.ci(0);
    h.st_slot(si, c0);
    let len_eq = h.bin(SsaBinOp::Eq, ps[1], ps[3]);
    let loop_hdr = h.bb(true);
    let ret0_bb = h.bb(false);
    h.term(Terminator::Branch {
        cond: len_eq,
        then_bb: loop_hdr,
        then_args: Vec::new(),
        else_bb: ret0_bb,
        else_args: Vec::new(),
    });
    h.cur_bb = ret0_bb;
    let z = h.ci(0);
    h.term(Terminator::Return(Some(z)));

    h.cur_bb = loop_hdr;
    let iv = h.ld_slot(si);
    let lv = h.ld_slot(sl1);
    let cond = h.bin(SsaBinOp::Lt, iv, lv);
    let body = h.bb(false);
    let exit = h.bb(false);
    h.term(Terminator::Branch {
        cond,
        then_bb: body,
        then_args: Vec::new(),
        else_bb: exit,
        else_args: Vec::new(),
    });

    h.cur_bb = body;
    let p1v = h.ld_slot(sp1);
    let p2v = h.ld_slot(sp2);
    let iv2 = h.ld_slot(si);
    let b1 = h.nv();
    let b2 = h.nv();
    h.emit(SsaInst::MemLoadU8 { dst: b1, ptr: p1v, idx: iv2 });
    h.emit(SsaInst::MemLoadU8 { dst: b2, ptr: p2v, idx: iv2 });
    let ne = h.bin(SsaBinOp::Ne, b1, b2);
    let diff_bb = h.bb(false);
    let cont_bb = h.bb(false);
    h.term(Terminator::Branch {
        cond: ne,
        then_bb: diff_bb,
        then_args: Vec::new(),
        else_bb: cont_bb,
        else_args: Vec::new(),
    });
    h.cur_bb = diff_bb;
    let z2 = h.ci(0);
    h.term(Terminator::Return(Some(z2)));
    h.cur_bb = cont_bb;
    let c1 = h.ci(1);
    let nxt = h.bin(SsaBinOp::Add, iv2, c1);
    h.st_slot(si, nxt);
    h.term(Terminator::Jump { target: loop_hdr, args: Vec::new() });

    h.cur_bb = exit;
    let one = h.ci(1);
    h.term(Terminator::Return(Some(one)));
    h.finish()
}

fn synth_slice_u8_cmp_fn() -> SsaFn {
    let (mut h, ps) = HelperBuilder::new(
        "__flint_slice_u8_cmp",
        vec![("p1", SsaTy::I64), ("l1", SsaTy::I64), ("p2", SsaTy::I64), ("l2", SsaTy::I64)],
        SsaTy::I64,
    );
    let sp1 = h.slot(SsaTy::I64);
    let sl1 = h.slot(SsaTy::I64);
    let sp2 = h.slot(SsaTy::I64);
    let sl2 = h.slot(SsaTy::I64);
    let smin = h.slot(SsaTy::I64);
    let si = h.slot(SsaTy::I64);
    h.st_slot(sp1, ps[0]);
    h.st_slot(sl1, ps[1]);
    h.st_slot(sp2, ps[2]);
    h.st_slot(sl2, ps[3]);
    let lt_len = h.bin(SsaBinOp::Lt, ps[1], ps[3]);
    let min_l = h.nv();
    h.emit(SsaInst::Select { dst: min_l, cond: lt_len, if_true: ps[1], if_false: ps[3] });
    h.st_slot(smin, min_l);
    let c0 = h.ci(0);
    h.st_slot(si, c0);

    let hdr = h.bb(true);
    let body = h.bb(false);
    let exit = h.bb(false);
    h.term(Terminator::Jump { target: hdr, args: Vec::new() });

    h.cur_bb = hdr;
    let iv = h.ld_slot(si);
    let ml = h.ld_slot(smin);
    let cond = h.bin(SsaBinOp::Lt, iv, ml);
    h.term(Terminator::Branch {
        cond,
        then_bb: body,
        then_args: Vec::new(),
        else_bb: exit,
        else_args: Vec::new(),
    });

    h.cur_bb = body;
    let p1v = h.ld_slot(sp1);
    let p2v = h.ld_slot(sp2);
    let iv2 = h.ld_slot(si);
    let b1 = h.nv();
    let b2 = h.nv();
    h.emit(SsaInst::MemLoadU8 { dst: b1, ptr: p1v, idx: iv2 });
    h.emit(SsaInst::MemLoadU8 { dst: b2, ptr: p2v, idx: iv2 });
    let ne = h.bin(SsaBinOp::Ne, b1, b2);
    let diff_bb = h.bb(false);
    let cont_bb = h.bb(false);
    h.term(Terminator::Branch {
        cond: ne,
        then_bb: diff_bb,
        then_args: Vec::new(),
        else_bb: cont_bb,
        else_args: Vec::new(),
    });

    h.cur_bb = diff_bb;
    let blt = h.bin(SsaBinOp::Lt, b1, b2);
    let bgt = h.bin(SsaBinOp::Gt, b1, b2);
    let ord = h.bin(SsaBinOp::Sub, bgt, blt);
    h.term(Terminator::Return(Some(ord)));

    h.cur_bb = cont_bb;
    let c1 = h.ci(1);
    let nxt = h.bin(SsaBinOp::Add, iv2, c1);
    h.st_slot(si, nxt);
    h.term(Terminator::Jump { target: hdr, args: Vec::new() });

    h.cur_bb = exit;
    let l1v = h.ld_slot(sl1);
    let l2v = h.ld_slot(sl2);
    let llt = h.bin(SsaBinOp::Lt, l1v, l2v);
    let lgt = h.bin(SsaBinOp::Gt, l1v, l2v);
    let lord = h.bin(SsaBinOp::Sub, lgt, llt);
    h.term(Terminator::Return(Some(lord)));
    h.finish()
}

fn synth_fast_hash_u64_fn() -> SsaFn {
    let (mut h, ps) = HelperBuilder::new("__flint_fast_hash_u64", vec![("x", SsaTy::I64)], SsaTy::I64);
    let c30 = h.ci(30);
    let c27 = h.ci(27);
    let c31 = h.ci(31);
    let m1 = h.ci(0xbf58_476d_1ce4_e5b9);
    let m2 = h.ci(0x94d0_49bb_1331_11eb);
    let s1 = h.bin(SsaBinOp::Shr, ps[0], c30);
    let x1 = h.bin(SsaBinOp::BitXor, ps[0], s1);
    let p1 = h.bin(SsaBinOp::Mul, x1, m1);
    let s2 = h.bin(SsaBinOp::Shr, p1, c27);
    let x2 = h.bin(SsaBinOp::BitXor, p1, s2);
    let p2 = h.bin(SsaBinOp::Mul, x2, m2);
    let s3 = h.bin(SsaBinOp::Shr, p2, c31);
    let out = h.bin(SsaBinOp::BitXor, p2, s3);
    h.term(Terminator::Return(Some(out)));
    h.finish()
}

fn synth_fast_hash_bytes_fn() -> SsaFn {
    let (mut h, ps) = HelperBuilder::new(
        "__flint_fast_hash_bytes",
        vec![("ptr", SsaTy::I64), ("len", SsaTy::I64)],
        SsaTy::I64,
    );
    let sp = h.slot(SsaTy::I64);
    let sl = h.slot(SsaTy::I64);
    let si = h.slot(SsaTy::I64);
    let sh = h.slot(SsaTy::I64);
    h.st_slot(sp, ps[0]);
    h.st_slot(sl, ps[1]);
    let c0 = h.ci(0);
    h.st_slot(si, c0);
    let k = h.ci(0x517c_c1b7_2722_0a95);
    let h0 = h.bin(SsaBinOp::BitXor, k, ps[1]);
    h.st_slot(sh, h0);

    let hdr = h.bb(true);
    let body = h.bb(false);
    let exit = h.bb(false);
    h.term(Terminator::Jump { target: hdr, args: Vec::new() });

    h.cur_bb = hdr;
    let iv = h.ld_slot(si);
    let lv = h.ld_slot(sl);
    let cond = h.bin(SsaBinOp::Lt, iv, lv);
    h.term(Terminator::Branch {
        cond,
        then_bb: body,
        then_args: Vec::new(),
        else_bb: exit,
        else_args: Vec::new(),
    });

    h.cur_bb = body;
    let pv = h.ld_slot(sp);
    let iv2 = h.ld_slot(si);
    let hv = h.ld_slot(sh);
    let b = h.nv();
    h.emit(SsaInst::MemLoadU8 { dst: b, ptr: pv, idx: iv2 });
    let r = h.rotl64(hv, 5);
    let x = h.bin(SsaBinOp::BitXor, r, b);
    let km = h.ci(0x517c_c1b7_2722_0a95);
    let nh = h.bin(SsaBinOp::Mul, x, km);
    h.st_slot(sh, nh);
    let c1 = h.ci(1);
    let nxt = h.bin(SsaBinOp::Add, iv2, c1);
    h.st_slot(si, nxt);
    h.term(Terminator::Jump { target: hdr, args: Vec::new() });

    h.cur_bb = exit;
    let hfin = h.ld_slot(sh);
    let out = h.nv();
    h.emit(SsaInst::Call {
        dst: Some(out),
        callee: "__flint_fast_hash_u64".to_string(),
        args: vec![hfin],
        ret_ty: SsaTy::I64,
    });
    h.term(Terminator::Return(Some(out)));
    h.finish()
}

fn synth_siphash13_u64_fn() -> SsaFn {
    let (mut h, ps) = HelperBuilder::new(
        "__flint_siphash13_u64",
        vec![("val", SsaTy::I64), ("k0", SsaTy::I64), ("k1", SsaTy::I64)],
        SsaTy::I64,
    );
    let iv0 = h.ci(0x736f_6d65_7073_6575);
    let iv1 = h.ci(0x646f_7261_6e64_6f6d);
    let iv2 = h.ci(0x6c79_6765_6e65_7261);
    let iv3 = h.ci(0x7465_6462_7974_6573);
    let mut v0 = h.bin(SsaBinOp::BitXor, ps[1], iv0);
    let mut v1 = h.bin(SsaBinOp::BitXor, ps[2], iv1);
    let mut v2 = h.bin(SsaBinOp::BitXor, ps[1], iv2);
    let mut v3 = h.bin(SsaBinOp::BitXor, ps[2], iv3);

    // Block 0: m = val (8 bytes)
    v3 = h.bin(SsaBinOp::BitXor, v3, ps[0]);
    h.sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    v0 = h.bin(SsaBinOp::BitXor, v0, ps[0]);

    // Tail block: length = 8 -> b = 8u64 << 56
    let tail = h.ci(8u64 << 56);
    v3 = h.bin(SsaBinOp::BitXor, v3, tail);
    h.sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    v0 = h.bin(SsaBinOp::BitXor, v0, tail);

    // Finalization (3 rounds)
    let cff = h.ci(0xff);
    v2 = h.bin(SsaBinOp::BitXor, v2, cff);
    h.sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    h.sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    h.sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    let x01 = h.bin(SsaBinOp::BitXor, v0, v1);
    let x23 = h.bin(SsaBinOp::BitXor, v2, v3);
    let out = h.bin(SsaBinOp::BitXor, x01, x23);
    h.term(Terminator::Return(Some(out)));
    h.finish()
}

fn synth_siphash13_bytes_fn() -> SsaFn {
    let (mut h, ps) = HelperBuilder::new(
        "__flint_siphash13_bytes",
        vec![
            ("ptr", SsaTy::I64),
            ("len", SsaTy::I64),
            ("k0", SsaTy::I64),
            ("k1", SsaTy::I64),
        ],
        SsaTy::I64,
    );
    let sp = h.slot(SsaTy::I64);
    let sl = h.slot(SsaTy::I64);
    let si = h.slot(SsaTy::I64);
    let sv0 = h.slot(SsaTy::I64);
    let sv1 = h.slot(SsaTy::I64);
    let sv2 = h.slot(SsaTy::I64);
    let sv3 = h.slot(SsaTy::I64);
    let srem = h.slot(SsaTy::I64);
    let stail = h.slot(SsaTy::I64);
    let sj = h.slot(SsaTy::I64);

    h.st_slot(sp, ps[0]);
    h.st_slot(sl, ps[1]);
    let c0 = h.ci(0);
    h.st_slot(si, c0);
    let iv0 = h.ci(0x736f_6d65_7073_6575);
    let iv1 = h.ci(0x646f_7261_6e64_6f6d);
    let iv2 = h.ci(0x6c79_6765_6e65_7261);
    let iv3 = h.ci(0x7465_6462_7974_6573);
    let v0_0 = h.bin(SsaBinOp::BitXor, ps[2], iv0);
    let v1_0 = h.bin(SsaBinOp::BitXor, ps[3], iv1);
    let v2_0 = h.bin(SsaBinOp::BitXor, ps[2], iv2);
    let v3_0 = h.bin(SsaBinOp::BitXor, ps[3], iv3);
    h.st_slot(sv0, v0_0);
    h.st_slot(sv1, v1_0);
    h.st_slot(sv2, v2_0);
    h.st_slot(sv3, v3_0);
    let mask7 = h.ci(7);
    let rem_len = h.bin(SsaBinOp::BitAnd, ps[1], mask7);
    let nblocks_bytes = h.bin(SsaBinOp::Sub, ps[1], rem_len);
    h.st_slot(srem, nblocks_bytes);

    // Loop over full 8-byte blocks
    let hdr1 = h.bb(true);
    let body1 = h.bb(false);
    let tail_init = h.bb(false);
    h.term(Terminator::Jump { target: hdr1, args: Vec::new() });

    h.cur_bb = hdr1;
    let iv = h.ld_slot(si);
    let lim = h.ld_slot(srem);
    let cnd1 = h.bin(SsaBinOp::Lt, iv, lim);
    h.term(Terminator::Branch {
        cond: cnd1,
        then_bb: body1,
        then_args: Vec::new(),
        else_bb: tail_init,
        else_args: Vec::new(),
    });

    h.cur_bb = body1;
    let pv = h.ld_slot(sp);
    let iv2 = h.ld_slot(si);
    let mut m = h.ci(0);
    for k in 0..8u64 {
        let ck = h.ci(k);
        let idx = h.bin(SsaBinOp::Add, iv2, ck);
        let b = h.nv();
        h.emit(SsaInst::MemLoadU8 { dst: b, ptr: pv, idx });
        let sh = h.ci(k * 8);
        let bs = h.bin(SsaBinOp::Shl, b, sh);
        m = h.bin(SsaBinOp::BitOr, m, bs);
    }
    let mut v0 = h.ld_slot(sv0);
    let mut v1 = h.ld_slot(sv1);
    let mut v2 = h.ld_slot(sv2);
    let mut v3 = h.ld_slot(sv3);
    v3 = h.bin(SsaBinOp::BitXor, v3, m);
    h.sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    v0 = h.bin(SsaBinOp::BitXor, v0, m);
    h.st_slot(sv0, v0);
    h.st_slot(sv1, v1);
    h.st_slot(sv2, v2);
    h.st_slot(sv3, v3);
    let c8 = h.ci(8);
    let nxt = h.bin(SsaBinOp::Add, iv2, c8);
    h.st_slot(si, nxt);
    h.term(Terminator::Jump { target: hdr1, args: Vec::new() });

    // Build tail word: ((len & 0xff) << 56) | remaining bytes
    h.cur_bb = tail_init;
    let lv = h.ld_slot(sl);
    let cff = h.ci(0xff);
    let c56 = h.ci(56);
    let lb = h.bin(SsaBinOp::BitAnd, lv, cff);
    let t0 = h.bin(SsaBinOp::Shl, lb, c56);
    h.st_slot(stail, t0);
    let c0b = h.ci(0);
    h.st_slot(sj, c0b);

    let hdr2 = h.bb(true);
    let body2 = h.bb(false);
    let fin = h.bb(false);
    h.term(Terminator::Jump { target: hdr2, args: Vec::new() });

    h.cur_bb = hdr2;
    let jv = h.ld_slot(sj);
    let base = h.ld_slot(srem);
    let pos = h.bin(SsaBinOp::Add, base, jv);
    let lv2 = h.ld_slot(sl);
    let cnd2 = h.bin(SsaBinOp::Lt, pos, lv2);
    h.term(Terminator::Branch {
        cond: cnd2,
        then_bb: body2,
        then_args: Vec::new(),
        else_bb: fin,
        else_args: Vec::new(),
    });

    h.cur_bb = body2;
    let pv2 = h.ld_slot(sp);
    let jv2 = h.ld_slot(sj);
    let base2 = h.ld_slot(srem);
    let pos2 = h.bin(SsaBinOp::Add, base2, jv2);
    let b = h.nv();
    h.emit(SsaInst::MemLoadU8 { dst: b, ptr: pv2, idx: pos2 });
    let c8b = h.ci(8);
    let sh = h.bin(SsaBinOp::Mul, jv2, c8b);
    let bs = h.bin(SsaBinOp::Shl, b, sh);
    let tv = h.ld_slot(stail);
    let tv2 = h.bin(SsaBinOp::BitOr, tv, bs);
    h.st_slot(stail, tv2);
    let c1 = h.ci(1);
    let jnxt = h.bin(SsaBinOp::Add, jv2, c1);
    h.st_slot(sj, jnxt);
    h.term(Terminator::Jump { target: hdr2, args: Vec::new() });

    h.cur_bb = fin;
    let tail_w = h.ld_slot(stail);
    let mut fv0 = h.ld_slot(sv0);
    let mut fv1 = h.ld_slot(sv1);
    let mut fv2 = h.ld_slot(sv2);
    let mut fv3 = h.ld_slot(sv3);
    fv3 = h.bin(SsaBinOp::BitXor, fv3, tail_w);
    h.sipround(&mut fv0, &mut fv1, &mut fv2, &mut fv3);
    fv0 = h.bin(SsaBinOp::BitXor, fv0, tail_w);
    let cff2 = h.ci(0xff);
    fv2 = h.bin(SsaBinOp::BitXor, fv2, cff2);
    h.sipround(&mut fv0, &mut fv1, &mut fv2, &mut fv3);
    h.sipround(&mut fv0, &mut fv1, &mut fv2, &mut fv3);
    h.sipround(&mut fv0, &mut fv1, &mut fv2, &mut fv3);
    let x01 = h.bin(SsaBinOp::BitXor, fv0, fv1);
    let x23 = h.bin(SsaBinOp::BitXor, fv2, fv3);
    let out = h.bin(SsaBinOp::BitXor, x01, x23);
    h.term(Terminator::Return(Some(out)));
    h.finish()
}

/// Synthesize recursive linear drop helpers `__flint_drop__<T>(ptr: I64) -> Void`
/// for all linear types reachable from structs, enums, `Box<T>`, and `Buf<LinearT>`.
/// Unreachable helpers are pruned automatically by `opt_prune_unreachable_fns`.
pub(super) fn synth_all_drop_helpers(
    checked: &CheckedProgram,
    fn_sigs: &BTreeMap<String, LoweredSig>,
) -> Vec<SsaFn> {
    let mut worklist: Vec<Ty> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let enqueue = |ty: Ty, wl: &mut Vec<Ty>, sn: &mut BTreeSet<String>| {
        if ty_is_linear_checked(checked, &ty) {
            let name = drop_helper_name(&ty);
            if sn.insert(name) {
                wl.push(ty);
            }
        }
    };

    // Seed from all linear structs, linear enums, and all `Box`/`Buf` field/param/ret/body types
    for (sn, sinfo) in &checked.structs {
        if sinfo.is_linear {
            let st = Ty::Struct(sn.clone());
            enqueue(st.clone(), &mut worklist, &mut seen);
            enqueue(Ty::Box(Box::new(st.clone())), &mut worklist, &mut seen);
            enqueue(Ty::Buf(Box::new(st)), &mut worklist, &mut seen);
        }
        for (_, fty, _) in &sinfo.fields {
            collect_linear_tys(checked, fty, &mut worklist, &mut seen);
        }
    }
    for (en, einfo) in &checked.enums {
        if einfo.is_linear {
            let et = Ty::Enum(en.clone());
            enqueue(et.clone(), &mut worklist, &mut seen);
            enqueue(Ty::Box(Box::new(et.clone())), &mut worklist, &mut seen);
            enqueue(Ty::Buf(Box::new(et)), &mut worklist, &mut seen);
        }
        for (_, ptys, _) in &einfo.variants {
            for pty in ptys {
                collect_linear_tys(checked, pty, &mut worklist, &mut seen);
            }
        }
    }
    for sig in checked.fns.values() {
        for (_, _, pty) in &sig.params {
            collect_linear_tys(checked, pty, &mut worklist, &mut seen);
        }
        collect_linear_tys(checked, &sig.ret, &mut worklist, &mut seen);
    }
    // Also seed from any `Box<T>` / `Buf<T>` constructed in bodies (e.g. inside `test` blocks)
    collect_linear_tys_in_program(checked, &checked.mono_program, &mut worklist, &mut seen);

    let mut helpers = Vec::new();
    let mut idx = 0usize;
    while idx < worklist.len() {
        let ty = worklist[idx].clone();
        idx += 1;
        // Ensure nested linear child types are also queued
        match &ty {
            Ty::Box(inner) | Ty::Buf(inner) => {
                collect_linear_tys(checked, inner, &mut worklist, &mut seen);
            }
            Ty::Struct(sn) => {
                if let Some(sinfo) = checked.structs.get(sn) {
                    for (_, fty, _) in &sinfo.fields {
                        collect_linear_tys(checked, fty, &mut worklist, &mut seen);
                    }
                }
            }
            Ty::Enum(en) => {
                if let Some(einfo) = checked.enums.get(en) {
                    for (_, ptys, _) in &einfo.variants {
                        for pty in ptys {
                            collect_linear_tys(checked, pty, &mut worklist, &mut seen);
                        }
                    }
                }
            }
            _ => {}
        }
        helpers.push(synth_drop_helper_for_ty(&ty, checked, fn_sigs));
    }
    helpers
}

fn collect_linear_tys_in_program(
    checked: &CheckedProgram,
    prog: &Program,
    wl: &mut Vec<Ty>,
    seen: &mut BTreeSet<String>,
) {
    fn visit_te(checked: &CheckedProgram, te: &TypeExpr, wl: &mut Vec<Ty>, seen: &mut BTreeSet<String>) {
        if let Some(ty) = resolve_type_expr_ssa(te, checked) {
            collect_linear_tys(checked, &ty, wl, seen);
        }
    }
    fn visit_expr(checked: &CheckedProgram, e: &Expr, wl: &mut Vec<Ty>, seen: &mut BTreeSet<String>) {
        match &e.kind {
            ExprKind::Call { callee, type_args, args } => {
                if callee == "Box::new" {
                    if let Some(te) = type_args.first() {
                        if let Some(inner) = resolve_type_expr_ssa(te, checked) {
                            collect_linear_tys(checked, &Ty::Box(Box::new(inner)), wl, seen);
                        }
                    }
                } else if matches!(callee.as_str(), "Buf::new" | "Buf::with_cap" | "Buf::zeros") {
                    if let Some(te) = type_args.first() {
                        if let Some(inner) = resolve_type_expr_ssa(te, checked) {
                            collect_linear_tys(checked, &Ty::Buf(Box::new(inner)), wl, seen);
                        }
                    }
                }
                for a in args {
                    visit_expr(checked, &a.expr, wl, seen);
                }
            }
            ExprKind::MethodCall { receiver, args, .. } => {
                visit_expr(checked, receiver, wl, seen);
                for a in args {
                    visit_expr(checked, &a.expr, wl, seen);
                }
            }
            ExprKind::Block(b) => visit_block(checked, b, wl, seen),
            ExprKind::If { cond, then_blk, else_blk } => {
                visit_expr(checked, cond, wl, seen);
                visit_block(checked, then_blk, wl, seen);
                if let Some(eb) = else_blk {
                    visit_block(checked, eb, wl, seen);
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                visit_expr(checked, scrutinee, wl, seen);
                for arm in arms {
                    visit_expr(checked, &arm.body, wl, seen);
                }
            }
            ExprKind::StructLit { fields, .. } => {
                for (_, fe) in fields {
                    visit_expr(checked, fe, wl, seen);
                }
            }
            ExprKind::EnumLit { payloads, .. } => {
                for p in payloads {
                    visit_expr(checked, p, wl, seen);
                }
            }
            ExprKind::Binary { lhs, rhs, .. } | ExprKind::Index { base: lhs, index: rhs } => {
                visit_expr(checked, lhs, wl, seen);
                visit_expr(checked, rhs, wl, seen);
            }
            ExprKind::Not(x)
            | ExprKind::Neg(x)
            | ExprKind::Deref(x)
            | ExprKind::Try(x)
            | ExprKind::Field { base: x, .. }
            | ExprKind::Cast { expr: x, .. } => visit_expr(checked, x, wl, seen),
            _ => {}
        }
    }
    fn visit_block(checked: &CheckedProgram, b: &Block, wl: &mut Vec<Ty>, seen: &mut BTreeSet<String>) {
        for s in &b.stmts {
            match s {
                Stmt::Let { ty, init, .. } => {
                    if let Some(te) = ty {
                        visit_te(checked, te, wl, seen);
                    }
                    visit_expr(checked, init, wl, seen);
                }
                Stmt::Assign { value, .. } | Stmt::Expr { expr: value, .. } | Stmt::Check { cond: value, .. } => {
                    visit_expr(checked, value, wl, seen);
                }
                Stmt::Return { value: Some(v), .. } => visit_expr(checked, v, wl, seen),
                Stmt::While { cond, body, .. } => {
                    visit_expr(checked, cond, wl, seen);
                    visit_block(checked, body, wl, seen);
                }
                Stmt::ForRange { lo, hi, body, .. } => {
                    visit_expr(checked, lo, wl, seen);
                    visit_expr(checked, hi, wl, seen);
                    visit_block(checked, body, wl, seen);
                }
                Stmt::If { cond, then_blk, else_blk, .. } => {
                    visit_expr(checked, cond, wl, seen);
                    visit_block(checked, then_blk, wl, seen);
                    if let Some(eb) = else_blk {
                        visit_block(checked, eb, wl, seen);
                    }
                }
                Stmt::Defer { body, .. }
                | Stmt::Scope { body, .. }
                | Stmt::Spawn { body, .. }
                | Stmt::Provide { body, .. } => visit_block(checked, body, wl, seen),
                _ => {}
            }
        }
        if let Some(t) = &b.tail {
            visit_expr(checked, t, wl, seen);
        }
    }
    for item in &prog.items {
        match item {
            Item::Fn(f) => visit_block(checked, &f.body, wl, seen),
            Item::Impl(imp) => {
                for m in &imp.methods {
                    visit_block(checked, &m.body, wl, seen);
                }
            }
            Item::Test(t) => visit_block(checked, &t.body, wl, seen),
            _ => {}
        }
    }
}

fn collect_linear_tys(
    checked: &CheckedProgram,
    ty: &Ty,
    wl: &mut Vec<Ty>,
    seen: &mut BTreeSet<String>,
) {
    if ty_is_linear_checked(checked, ty) {
        let name = drop_helper_name(ty);
        if seen.insert(name) {
            wl.push(ty.clone());
        }
    }
    match ty {
        Ty::Box(inner) | Ty::Buf(inner) | Ty::Slice(inner) | Ty::Array(inner, _) => {
            collect_linear_tys(checked, inner, wl, seen);
        }
        _ => {}
    }
}

fn synth_drop_helper_for_ty(
    ty: &Ty,
    checked: &CheckedProgram,
    fn_sigs: &BTreeMap<String, LoweredSig>,
) -> SsaFn {
    let fname = drop_helper_name(ty);
    let (mut h, ps) = HelperBuilder::new(&fname, vec![("ptr", SsaTy::I64)], SsaTy::Void);
    let sptr = h.slot(SsaTy::I64);
    h.st_slot(sptr, ps[0]);

    match ty {
        Ty::Box(inner) => {
            let c0 = h.ci(0);
            let inner_p = h.nv();
            h.emit(SsaInst::MemLoadU64 { dst: inner_p, ptr: ps[0], idx: c0 });
            let sip = h.slot(SsaTy::I64);
            h.st_slot(sip, inner_p);
            let nonzero = h.bin(SsaBinOp::Ne, inner_p, c0);
            let free_bb = h.bb(false);
            let done_bb = h.bb(false);
            h.term(Terminator::Branch {
                cond: nonzero,
                then_bb: free_bb,
                then_args: Vec::new(),
                else_bb: done_bb,
                else_args: Vec::new(),
            });
            h.cur_bb = free_bb;
            let ip1 = h.ld_slot(sip);
            if ty_is_linear_checked(checked, inner) {
                h.emit(SsaInst::Call {
                    dst: None,
                    callee: drop_helper_name(inner),
                    args: vec![ip1],
                    ret_ty: SsaTy::Void,
                });
            }
            let ip2 = h.ld_slot(sip);
            h.emit(SsaInst::Free { ptr: ip2 });
            h.term(Terminator::Jump { target: done_bb, args: Vec::new() });
            h.cur_bb = done_bb;
            h.term(Terminator::Return(None));
        }
        Ty::Buf(elem) => {
            let c0 = h.ci(0);
            let c1 = h.ci(1);
            let dp = h.nv();
            let lv = h.nv();
            h.emit(SsaInst::MemLoadU64 { dst: dp, ptr: ps[0], idx: c0 });
            h.emit(SsaInst::MemLoadU64 { dst: lv, ptr: ps[0], idx: c1 });
            let sdp = h.slot(SsaTy::I64);
            let slv = h.slot(SsaTy::I64);
            h.st_slot(sdp, dp);
            h.st_slot(slv, lv);
            if ty_is_linear_checked(checked, elem) {
                let esz = buf_elem_bytes_checked(checked, elem);
                let si = h.slot(SsaTy::I64);
                h.st_slot(si, c0);
                let hdr = h.bb(true);
                let body = h.bb(false);
                let exit = h.bb(false);
                h.term(Terminator::Jump { target: hdr, args: Vec::new() });
                h.cur_bb = hdr;
                let iv = h.ld_slot(si);
                let lim = h.ld_slot(slv);
                let cond = h.bin(SsaBinOp::Lt, iv, lim);
                h.term(Terminator::Branch {
                    cond,
                    then_bb: body,
                    then_args: Vec::new(),
                    else_bb: exit,
                    else_args: Vec::new(),
                });
                h.cur_bb = body;
                let dp2 = h.ld_slot(sdp);
                let iv2 = h.ld_slot(si);
                let cesz = h.ci(esz);
                let bo = h.bin(SsaBinOp::Mul, iv2, cesz);
                let ep = h.bin(SsaBinOp::Add, dp2, bo);
                h.emit(SsaInst::Call {
                    dst: None,
                    callee: drop_helper_name(elem),
                    args: vec![ep],
                    ret_ty: SsaTy::Void,
                });
                let c1b = h.ci(1);
                let nxt = h.bin(SsaBinOp::Add, iv2, c1b);
                h.st_slot(si, nxt);
                h.term(Terminator::Jump { target: hdr, args: Vec::new() });
                h.cur_bb = exit;
            }
            let dp_end = h.ld_slot(sdp);
            let nonzero = h.bin(SsaBinOp::Ne, dp_end, c0);
            let fbb = h.bb(false);
            let dbb = h.bb(false);
            h.term(Terminator::Branch {
                cond: nonzero,
                then_bb: fbb,
                then_args: Vec::new(),
                else_bb: dbb,
                else_args: Vec::new(),
            });
            h.cur_bb = fbb;
            let dp_f = h.ld_slot(sdp);
            h.emit(SsaInst::Free { ptr: dp_f });
            h.term(Terminator::Jump { target: dbb, args: Vec::new() });
            h.cur_bb = dbb;
            h.term(Terminator::Return(None));
        }
        Ty::Struct(sn) => {
            let user_drop = flint_core::mangle_method_name(sn, "drop");
            if fn_sigs.contains_key(&user_drop) {
                h.emit(SsaInst::Call {
                    dst: None,
                    callee: user_drop,
                    args: vec![ps[0]],
                    ret_ty: SsaTy::Void,
                });
            } else if let Some(sinfo) = checked.structs.get(sn) {
                for (fi, (_, fty, _)) in sinfo.fields.iter().enumerate() {
                    if ty_is_linear_checked(checked, fty) {
                        let woff = struct_field_word_off_checked(checked, sn, fi) as u64;
                        let p = h.ld_slot(sptr);
                        let fp = if woff == 0 {
                            p
                        } else {
                            let co = h.ci(woff * 8);
                            h.bin(SsaBinOp::Add, p, co)
                        };
                        h.emit(SsaInst::Call {
                            dst: None,
                            callee: drop_helper_name(fty),
                            args: vec![fp],
                            ret_ty: SsaTy::Void,
                        });
                    }
                }
            }
            h.term(Terminator::Return(None));
        }
        Ty::Enum(en) => {
            if let Some(einfo) = checked.enums.get(en) {
                let c0 = h.ci(0);
                for (_, ptys, tag) in &einfo.variants {
                    if !ptys.iter().any(|pt| ty_is_linear_checked(checked, pt)) {
                        continue;
                    }
                    let p = h.ld_slot(sptr);
                    let tv = h.nv();
                    h.emit(SsaInst::MemLoadU64 { dst: tv, ptr: p, idx: c0 });
                    let tc = h.ci(*tag as u64);
                    let eq = h.bin(SsaBinOp::Eq, tv, tc);
                    let drop_bb = h.bb(false);
                    let next_bb = h.bb(false);
                    h.term(Terminator::Branch {
                        cond: eq,
                        then_bb: drop_bb,
                        then_args: Vec::new(),
                        else_bb: next_bb,
                        else_args: Vec::new(),
                    });
                    h.cur_bb = drop_bb;
                    let mut woff = 1u64;
                    for pty in ptys {
                        if ty_is_linear_checked(checked, pty) {
                            let p2 = h.ld_slot(sptr);
                            let co = h.ci(woff * 8);
                            let fp = h.bin(SsaBinOp::Add, p2, co);
                            h.emit(SsaInst::Call {
                                dst: None,
                                callee: drop_helper_name(pty),
                                args: vec![fp],
                                ret_ty: SsaTy::Void,
                            });
                        }
                        woff += field_ty_word_count_checked(checked, pty) as u64;
                    }
                    h.term(Terminator::Jump { target: next_bb, args: Vec::new() });
                    h.cur_bb = next_bb;
                }
            }
            h.term(Terminator::Return(None));
        }
        _ => {
            h.term(Terminator::Return(None));
        }
    }

    h.finish()
}

pub(super) fn buf_elem_bytes_checked(checked: &CheckedProgram, ty: &Ty) -> u64 {
    match ty {
        Ty::U8 | Ty::I8 => 1,
        Ty::U16 | Ty::I16 => 2,
        Ty::U32 | Ty::I32 | Ty::F32 | Ty::RefinedUsize { .. } => 4,
        Ty::Struct(sn) => (struct_word_count_checked(checked, sn) as u64) * 8,
        Ty::Enum(en) => (enum_word_count(checked, en) as u64) * 8,
        Ty::Buf(_) => 24,
        Ty::SliceU8 | Ty::Slice(_) | Ty::Str | Ty::I128 | Ty::U128 => 16,
        Ty::Array(inner, n) => (array_word_count_checked(checked, inner, *n) as u64) * 8,
        _ => 8,
    }
}
