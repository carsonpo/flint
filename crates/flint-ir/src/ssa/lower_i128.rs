//! Native 128-bit integer (`i128` / `u128`) 2-limb `(lo: I64, hi: I64)` SSA lowering
//! and synthesized portable runtime helpers (exact 128/128 division/remainder and float casts).
//!
//! Works identically across ARM64, x86-64, and WASM32.

use super::*;

impl<'a> FnBuilder<'a> {
    pub(super) fn emit_i128_add(
        &mut self,
        a: (ValId, ValId),
        b: (ValId, ValId),
    ) -> (ValId, ValId) {
        let lo = self.new_val();
        self.emit(SsaInst::BinOp { dst: lo, op: SsaBinOp::Add, lhs: a.0, rhs: b.0 });
        let carry = self.new_val();
        self.emit(SsaInst::BinOp { dst: carry, op: SsaBinOp::Lt, lhs: lo, rhs: a.0 });
        let hi_sum = self.new_val();
        self.emit(SsaInst::BinOp { dst: hi_sum, op: SsaBinOp::Add, lhs: a.1, rhs: b.1 });
        let hi = self.new_val();
        self.emit(SsaInst::BinOp { dst: hi, op: SsaBinOp::Add, lhs: hi_sum, rhs: carry });
        (lo, hi)
    }

    pub(super) fn emit_i128_sub(
        &mut self,
        a: (ValId, ValId),
        b: (ValId, ValId),
    ) -> (ValId, ValId) {
        let borrow = self.new_val();
        self.emit(SsaInst::BinOp { dst: borrow, op: SsaBinOp::Lt, lhs: a.0, rhs: b.0 });
        let lo = self.new_val();
        self.emit(SsaInst::BinOp { dst: lo, op: SsaBinOp::Sub, lhs: a.0, rhs: b.0 });
        let hi_diff = self.new_val();
        self.emit(SsaInst::BinOp { dst: hi_diff, op: SsaBinOp::Sub, lhs: a.1, rhs: b.1 });
        let hi = self.new_val();
        self.emit(SsaInst::BinOp { dst: hi, op: SsaBinOp::Sub, lhs: hi_diff, rhs: borrow });
        (lo, hi)
    }

    pub(super) fn emit_i128_neg(&mut self, a: (ValId, ValId)) -> (ValId, ValId) {
        let z0 = self.const_i64(0);
        let z1 = self.const_i64(0);
        self.emit_i128_sub((z0, z1), a)
    }

    pub(super) fn emit_i128_mul(
        &mut self,
        a: (ValId, ValId),
        b: (ValId, ValId),
    ) -> (ValId, ValId) {
        let lo = self.new_val();
        self.emit(SsaInst::BinOp { dst: lo, op: SsaBinOp::Mul, lhs: a.0, rhs: b.0 });
        let hi_prod = self.new_val();
        self.emit(SsaInst::BinOp { dst: hi_prod, op: SsaBinOp::UMulHi, lhs: a.0, rhs: b.0 });
        let cross1 = self.new_val();
        self.emit(SsaInst::BinOp { dst: cross1, op: SsaBinOp::Mul, lhs: a.0, rhs: b.1 });
        let cross2 = self.new_val();
        self.emit(SsaInst::BinOp { dst: cross2, op: SsaBinOp::Mul, lhs: a.1, rhs: b.0 });
        let hi1 = self.new_val();
        self.emit(SsaInst::BinOp { dst: hi1, op: SsaBinOp::Add, lhs: hi_prod, rhs: cross1 });
        let hi = self.new_val();
        self.emit(SsaInst::BinOp { dst: hi, op: SsaBinOp::Add, lhs: hi1, rhs: cross2 });
        (lo, hi)
    }

    pub(super) fn emit_i128_shl(&mut self, a: (ValId, ValId), s_raw: ValId) -> (ValId, ValId) {
        let c0 = self.const_i64(0);
        let c63 = self.const_i64(63);
        let c64 = self.const_i64(64);
        let c127 = self.const_i64(127);

        let s = self.new_val();
        self.emit(SsaInst::BinOp { dst: s, op: SsaBinOp::BitAnd, lhs: s_raw, rhs: c127 });
        let ge64 = self.new_val();
        self.emit(SsaInst::BinOp { dst: ge64, op: SsaBinOp::Ge, lhs: s, rhs: c64 });
        let s64 = self.new_val();
        self.emit(SsaInst::BinOp { dst: s64, op: SsaBinOp::BitAnd, lhs: s, rhs: c63 });
        let is_zero = self.new_val();
        self.emit(SsaInst::BinOp { dst: is_zero, op: SsaBinOp::Eq, lhs: s64, rhs: c0 });

        let inv = self.new_val();
        self.emit(SsaInst::BinOp { dst: inv, op: SsaBinOp::Sub, lhs: c64, rhs: s64 });
        let raw_carry = self.new_val();
        self.emit(SsaInst::BinOp { dst: raw_carry, op: SsaBinOp::Shr, lhs: a.0, rhs: inv });
        let carry = self.new_val();
        self.emit(SsaInst::Select { dst: carry, cond: is_zero, if_true: c0, if_false: raw_carry });

        let lo_sh = self.new_val();
        self.emit(SsaInst::BinOp { dst: lo_sh, op: SsaBinOp::Shl, lhs: a.0, rhs: s64 });
        let hi_sh = self.new_val();
        self.emit(SsaInst::BinOp { dst: hi_sh, op: SsaBinOp::Shl, lhs: a.1, rhs: s64 });
        let hi_small = self.new_val();
        self.emit(SsaInst::BinOp { dst: hi_small, op: SsaBinOp::BitOr, lhs: hi_sh, rhs: carry });

        let lo = self.new_val();
        self.emit(SsaInst::Select { dst: lo, cond: ge64, if_true: c0, if_false: lo_sh });
        let hi = self.new_val();
        self.emit(SsaInst::Select { dst: hi, cond: ge64, if_true: lo_sh, if_false: hi_small });
        (lo, hi)
    }

    pub(super) fn emit_i128_shr(
        &mut self,
        a: (ValId, ValId),
        s_raw: ValId,
        is_signed: bool,
    ) -> (ValId, ValId) {
        let c0 = self.const_i64(0);
        let c63 = self.const_i64(63);
        let c64 = self.const_i64(64);
        let c127 = self.const_i64(127);

        let s = self.new_val();
        self.emit(SsaInst::BinOp { dst: s, op: SsaBinOp::BitAnd, lhs: s_raw, rhs: c127 });
        let ge64 = self.new_val();
        self.emit(SsaInst::BinOp { dst: ge64, op: SsaBinOp::Ge, lhs: s, rhs: c64 });
        let s64 = self.new_val();
        self.emit(SsaInst::BinOp { dst: s64, op: SsaBinOp::BitAnd, lhs: s, rhs: c63 });
        let is_zero = self.new_val();
        self.emit(SsaInst::BinOp { dst: is_zero, op: SsaBinOp::Eq, lhs: s64, rhs: c0 });

        let inv = self.new_val();
        self.emit(SsaInst::BinOp { dst: inv, op: SsaBinOp::Sub, lhs: c64, rhs: s64 });
        let raw_borrow = self.new_val();
        self.emit(SsaInst::BinOp { dst: raw_borrow, op: SsaBinOp::Shl, lhs: a.1, rhs: inv });
        let borrow = self.new_val();
        self.emit(SsaInst::Select { dst: borrow, cond: is_zero, if_true: c0, if_false: raw_borrow });

        let hi_op = if is_signed { SsaBinOp::AShr } else { SsaBinOp::Shr };
        let lo_sh = self.new_val();
        self.emit(SsaInst::BinOp { dst: lo_sh, op: SsaBinOp::Shr, lhs: a.0, rhs: s64 });
        let lo_small = self.new_val();
        self.emit(SsaInst::BinOp { dst: lo_small, op: SsaBinOp::BitOr, lhs: lo_sh, rhs: borrow });
        let hi_sh = self.new_val();
        self.emit(SsaInst::BinOp { dst: hi_sh, op: hi_op, lhs: a.1, rhs: s64 });

        let hi_big = if is_signed {
            let sgn = self.new_val();
            self.emit(SsaInst::BinOp { dst: sgn, op: SsaBinOp::AShr, lhs: a.1, rhs: c63 });
            sgn
        } else {
            c0
        };

        let lo = self.new_val();
        self.emit(SsaInst::Select { dst: lo, cond: ge64, if_true: hi_sh, if_false: lo_small });
        let hi = self.new_val();
        self.emit(SsaInst::Select { dst: hi, cond: ge64, if_true: hi_big, if_false: hi_sh });
        (lo, hi)
    }

    pub(super) fn emit_i128_cmp(
        &mut self,
        op: BinOp,
        is_signed: bool,
        a: (ValId, ValId),
        b: (ValId, ValId),
    ) -> ValId {
        match op {
            BinOp::Eq => {
                let eq_lo = self.new_val();
                let eq_hi = self.new_val();
                self.emit(SsaInst::BinOp { dst: eq_lo, op: SsaBinOp::Eq, lhs: a.0, rhs: b.0 });
                self.emit(SsaInst::BinOp { dst: eq_hi, op: SsaBinOp::Eq, lhs: a.1, rhs: b.1 });
                let dst = self.new_val();
                self.emit(SsaInst::BinOp { dst, op: SsaBinOp::BitAnd, lhs: eq_lo, rhs: eq_hi });
                dst
            }
            BinOp::Ne => {
                let ne_lo = self.new_val();
                let ne_hi = self.new_val();
                self.emit(SsaInst::BinOp { dst: ne_lo, op: SsaBinOp::Ne, lhs: a.0, rhs: b.0 });
                self.emit(SsaInst::BinOp { dst: ne_hi, op: SsaBinOp::Ne, lhs: a.1, rhs: b.1 });
                let dst = self.new_val();
                self.emit(SsaInst::BinOp { dst, op: SsaBinOp::BitOr, lhs: ne_lo, rhs: ne_hi });
                dst
            }
            BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                let (hi_strict, lo_cmp) = match op {
                    BinOp::Lt => (
                        if is_signed { SsaBinOp::SLt } else { SsaBinOp::Lt },
                        SsaBinOp::Lt,
                    ),
                    BinOp::Le => (
                        if is_signed { SsaBinOp::SLt } else { SsaBinOp::Lt },
                        SsaBinOp::Le,
                    ),
                    BinOp::Gt => (
                        if is_signed { SsaBinOp::SGt } else { SsaBinOp::Gt },
                        SsaBinOp::Gt,
                    ),
                    _ => (
                        if is_signed { SsaBinOp::SGt } else { SsaBinOp::Gt },
                        SsaBinOp::Ge,
                    ),
                };
                let hi_lt = self.new_val();
                self.emit(SsaInst::BinOp { dst: hi_lt, op: hi_strict, lhs: a.1, rhs: b.1 });
                let hi_eq = self.new_val();
                self.emit(SsaInst::BinOp { dst: hi_eq, op: SsaBinOp::Eq, lhs: a.1, rhs: b.1 });
                let lo_ok = self.new_val();
                self.emit(SsaInst::BinOp { dst: lo_ok, op: lo_cmp, lhs: a.0, rhs: b.0 });
                let eq_and_lo = self.new_val();
                self.emit(SsaInst::BinOp {
                    dst: eq_and_lo,
                    op: SsaBinOp::BitAnd,
                    lhs: hi_eq,
                    rhs: lo_ok,
                });
                let dst = self.new_val();
                self.emit(SsaInst::BinOp {
                    dst,
                    op: SsaBinOp::BitOr,
                    lhs: hi_lt,
                    rhs: eq_and_lo,
                });
                dst
            }
            _ => self.const_i64(0),
        }
    }

    pub(super) fn emit_i128_divrem_call(
        &mut self,
        callee: &str,
        a: (ValId, ValId),
        b: (ValId, ValId),
    ) -> (ValId, ValId) {
        let tmp = self.new_val();
        self.emit(SsaInst::Alloca { dst: tmp, bytes: 16 });
        let tmp_slot = self.new_slot(SsaTy::Ptr);
        self.emit(SsaInst::SlotStore { slot: tmp_slot, val: tmp });
        self.emit(SsaInst::Call {
            dst: None,
            callee: callee.to_string(),
            args: vec![a.0, a.1, b.0, b.1, tmp],
            ret_ty: SsaTy::Void,
        });
        let p = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: p, slot: tmp_slot, ty: SsaTy::Ptr });
        let c0 = self.const_i64(0);
        let c1 = self.const_i64(1);
        let lo = self.new_val();
        let hi = self.new_val();
        self.emit(SsaInst::MemLoadU64 { dst: lo, ptr: p, idx: c0 });
        self.emit(SsaInst::MemLoadU64 { dst: hi, ptr: p, idx: c1 });
        (lo, hi)
    }

    pub(super) fn emit_i128_wrapping_or_saturating(
        &mut self,
        op_name: &str,
        is_signed: bool,
        a: (ValId, ValId),
        b: (ValId, ValId),
    ) -> (ValId, ValId) {
        match op_name {
            "wrapping_add" => self.emit_i128_add(a, b),
            "wrapping_sub" => self.emit_i128_sub(a, b),
            "wrapping_mul" => self.emit_i128_mul(a, b),
            "saturating_add" => {
                let sum = self.emit_i128_add(a, b);
                if !is_signed {
                    let ov = self.emit_i128_cmp(BinOp::Lt, false, sum, a);
                    let max_lo = self.const_i64(u64::MAX);
                    let max_hi = self.const_i64(u64::MAX);
                    let lo = self.new_val();
                    let hi = self.new_val();
                    self.emit(SsaInst::Select { dst: lo, cond: ov, if_true: max_lo, if_false: sum.0 });
                    self.emit(SsaInst::Select { dst: hi, cond: ov, if_true: max_hi, if_false: sum.1 });
                    (lo, hi)
                } else {
                    let c0 = self.const_i64(0);
                    let xab = self.new_val();
                    self.emit(SsaInst::BinOp { dst: xab, op: SsaBinOp::BitXor, lhs: a.1, rhs: b.1 });
                    let same_sign = self.new_val();
                    self.emit(SsaInst::BinOp { dst: same_sign, op: SsaBinOp::SGe, lhs: xab, rhs: c0 });
                    let xas = self.new_val();
                    self.emit(SsaInst::BinOp { dst: xas, op: SsaBinOp::BitXor, lhs: a.1, rhs: sum.1 });
                    let diff_sign = self.new_val();
                    self.emit(SsaInst::BinOp { dst: diff_sign, op: SsaBinOp::SLt, lhs: xas, rhs: c0 });
                    let ov = self.new_val();
                    self.emit(SsaInst::BinOp { dst: ov, op: SsaBinOp::BitAnd, lhs: same_sign, rhs: diff_sign });

                    let a_neg = self.new_val();
                    self.emit(SsaInst::BinOp { dst: a_neg, op: SsaBinOp::SLt, lhs: a.1, rhs: c0 });
                    let min_lo = self.const_i64(0);
                    let min_hi = self.const_i64(1u64 << 63);
                    let max_lo = self.const_i64(u64::MAX);
                    let max_hi = self.const_i64(i64::MAX as u64);
                    let sat_lo = self.new_val();
                    let sat_hi = self.new_val();
                    self.emit(SsaInst::Select { dst: sat_lo, cond: a_neg, if_true: min_lo, if_false: max_lo });
                    self.emit(SsaInst::Select { dst: sat_hi, cond: a_neg, if_true: min_hi, if_false: max_hi });
                    let lo = self.new_val();
                    let hi = self.new_val();
                    self.emit(SsaInst::Select { dst: lo, cond: ov, if_true: sat_lo, if_false: sum.0 });
                    self.emit(SsaInst::Select { dst: hi, cond: ov, if_true: sat_hi, if_false: sum.1 });
                    (lo, hi)
                }
            }
            "saturating_sub" => {
                let diff = self.emit_i128_sub(a, b);
                if !is_signed {
                    let uf = self.emit_i128_cmp(BinOp::Lt, false, a, b);
                    let z = self.const_i64(0);
                    let lo = self.new_val();
                    let hi = self.new_val();
                    self.emit(SsaInst::Select { dst: lo, cond: uf, if_true: z, if_false: diff.0 });
                    self.emit(SsaInst::Select { dst: hi, cond: uf, if_true: z, if_false: diff.1 });
                    (lo, hi)
                } else {
                    let c0 = self.const_i64(0);
                    let xab = self.new_val();
                    self.emit(SsaInst::BinOp { dst: xab, op: SsaBinOp::BitXor, lhs: a.1, rhs: b.1 });
                    let opp_sign = self.new_val();
                    self.emit(SsaInst::BinOp { dst: opp_sign, op: SsaBinOp::SLt, lhs: xab, rhs: c0 });
                    let xad = self.new_val();
                    self.emit(SsaInst::BinOp { dst: xad, op: SsaBinOp::BitXor, lhs: a.1, rhs: diff.1 });
                    let diff_sign = self.new_val();
                    self.emit(SsaInst::BinOp { dst: diff_sign, op: SsaBinOp::SLt, lhs: xad, rhs: c0 });
                    let ov = self.new_val();
                    self.emit(SsaInst::BinOp { dst: ov, op: SsaBinOp::BitAnd, lhs: opp_sign, rhs: diff_sign });

                    let a_neg = self.new_val();
                    self.emit(SsaInst::BinOp { dst: a_neg, op: SsaBinOp::SLt, lhs: a.1, rhs: c0 });
                    let min_lo = self.const_i64(0);
                    let min_hi = self.const_i64(1u64 << 63);
                    let max_lo = self.const_i64(u64::MAX);
                    let max_hi = self.const_i64(i64::MAX as u64);
                    let sat_lo = self.new_val();
                    let sat_hi = self.new_val();
                    self.emit(SsaInst::Select { dst: sat_lo, cond: a_neg, if_true: min_lo, if_false: max_lo });
                    self.emit(SsaInst::Select { dst: sat_hi, cond: a_neg, if_true: min_hi, if_false: max_hi });
                    let lo = self.new_val();
                    let hi = self.new_val();
                    self.emit(SsaInst::Select { dst: lo, cond: ov, if_true: sat_lo, if_false: diff.0 });
                    self.emit(SsaInst::Select { dst: hi, cond: ov, if_true: sat_hi, if_false: diff.1 });
                    (lo, hi)
                }
            }
            _ => a,
        }
    }

    pub(super) fn emit_i128_to_float(
        &mut self,
        v: (ValId, ValId),
        is_signed: bool,
        dst_is_f32: bool,
    ) -> ValId {
        let (mag_lo, mag_hi, is_neg) = if is_signed {
            let c0 = self.const_i64(0);
            let neg_flag = self.new_val();
            self.emit(SsaInst::BinOp { dst: neg_flag, op: SsaBinOp::SLt, lhs: v.1, rhs: c0 });
            let neg_v = self.emit_i128_neg(v);
            let mlo = self.new_val();
            let mhi = self.new_val();
            self.emit(SsaInst::Select { dst: mlo, cond: neg_flag, if_true: neg_v.0, if_false: v.0 });
            self.emit(SsaInst::Select { dst: mhi, cond: neg_flag, if_true: neg_v.1, if_false: v.1 });
            (mlo, mhi, Some(neg_flag))
        } else {
            (v.0, v.1, None)
        };

        let hi_f = self.new_val();
        self.emit(SsaInst::FCast { dst: hi_f, kind: SsaFCastKind::U64ToF64, val: mag_hi });
        let lo_f = self.new_val();
        self.emit(SsaInst::FCast { dst: lo_f, kind: SsaFCastKind::U64ToF64, val: mag_lo });
        let two64 = self.new_val();
        self.emit(SsaInst::ConstF64 { dst: two64, bits: 0x43F0_0000_0000_0000 }); // 2^64 exact
        let hi_scaled = self.new_val();
        self.emit(SsaInst::FBinOp {
            dst: hi_scaled,
            op: SsaFBinOp::Mul,
            ty: SsaTy::F64,
            lhs: hi_f,
            rhs: two64,
        });
        let mag_f = self.new_val();
        self.emit(SsaInst::FBinOp {
            dst: mag_f,
            op: SsaFBinOp::Add,
            ty: SsaTy::F64,
            lhs: hi_scaled,
            rhs: lo_f,
        });

        let f64_val = if let Some(nf) = is_neg {
            let neg_f = self.new_val();
            self.emit(SsaInst::FUnary { dst: neg_f, op: SsaFUnaryOp::Neg, ty: SsaTy::F64, val: mag_f });
            let out = self.new_val();
            self.emit(SsaInst::FSelect {
                dst: out,
                ty: SsaTy::F64,
                cond: nf,
                if_true: neg_f,
                if_false: mag_f,
            });
            out
        } else {
            mag_f
        };

        if dst_is_f32 {
            let out = self.new_val();
            self.emit(SsaInst::FCast { dst: out, kind: SsaFCastKind::F64ToF32, val: f64_val });
            out
        } else {
            f64_val
        }
    }

    pub(super) fn emit_float_to_i128(
        &mut self,
        val: ValId,
        src_is_f32: bool,
        dst_is_signed: bool,
    ) -> (ValId, ValId) {
        let f64_val = if src_is_f32 {
            let p = self.new_val();
            self.emit(SsaInst::FCast { dst: p, kind: SsaFCastKind::F32ToF64, val });
            p
        } else {
            val
        };
        let tmp = self.new_val();
        self.emit(SsaInst::Alloca { dst: tmp, bytes: 16 });
        let tmp_slot = self.new_slot(SsaTy::Ptr);
        self.emit(SsaInst::SlotStore { slot: tmp_slot, val: tmp });
        let callee = if dst_is_signed {
            "__flint_f64_to_i128"
        } else {
            "__flint_f64_to_u128"
        };
        self.emit(SsaInst::Call {
            dst: None,
            callee: callee.to_string(),
            args: vec![f64_val, tmp],
            ret_ty: SsaTy::Void,
        });
        let p = self.new_val();
        self.emit(SsaInst::SlotLoad { dst: p, slot: tmp_slot, ty: SsaTy::Ptr });
        let c0 = self.const_i64(0);
        let c1 = self.const_i64(1);
        let lo = self.new_val();
        let hi = self.new_val();
        self.emit(SsaInst::MemLoadU64 { dst: lo, ptr: p, idx: c0 });
        self.emit(SsaInst::MemLoadU64 { dst: hi, ptr: p, idx: c1 });
        (lo, hi)
    }

    pub(super) fn lower_block_i128(
        &mut self,
        blk: &Block,
        is_signed: bool,
    ) -> Result<(ValId, ValId), String> {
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
                Some(self.lower_i128_expr(tail, is_signed)?)
            } else {
                None
            }
        } else {
            None
        };
        let has_cleanups = !self.scope_stack[sc_depth].cleanups.is_empty();
        if !self.is_terminated() && has_cleanups {
            if let Some((lo, hi)) = pair {
                let ls = self.new_slot(SsaTy::I64);
                let hs = self.new_slot(SsaTy::I64);
                self.emit(SsaInst::SlotStore { slot: ls, val: lo });
                self.emit(SsaInst::SlotStore { slot: hs, val: hi });
                self.emit_cleanups_down_to(sc_depth)?;
                if !self.is_terminated() {
                    let lo2 = self.new_val();
                    let hi2 = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: lo2, slot: ls, ty: SsaTy::I64 });
                    self.emit(SsaInst::SlotLoad { dst: hi2, slot: hs, ty: SsaTy::I64 });
                    pair = Some((lo2, hi2));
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

    pub(super) fn lower_i128_expr(
        &mut self,
        expr: &Expr,
        is_signed: bool,
    ) -> Result<(ValId, ValId), String> {
        if expr.span.start > 0 {
            self.cur_span_start = expr.span.start as u32;
        }
        match &expr.kind {
            ExprKind::Int(v) => {
                let lo = self.const_i64(*v as u64);
                let hi = self.const_i64((*v >> 64) as u64);
                Ok((lo, hi))
            }
            ExprKind::Neg(inner) => {
                if let ExprKind::Int(v) = &inner.kind {
                    let neg_v = 0u128.wrapping_sub(*v);
                    let lo = self.const_i64(neg_v as u64);
                    let hi = self.const_i64((neg_v >> 64) as u64);
                    return Ok((lo, hi));
                }
                let a = self.lower_i128_expr(inner, true)?;
                Ok(self.emit_i128_neg(a))
            }
            ExprKind::Not(inner) => {
                let a = self.lower_i128_expr(inner, is_signed)?;
                let ones = self.const_i64(u64::MAX);
                let lo = self.new_val();
                let hi = self.new_val();
                self.emit(SsaInst::BinOp { dst: lo, op: SsaBinOp::BitXor, lhs: a.0, rhs: ones });
                self.emit(SsaInst::BinOp { dst: hi, op: SsaBinOp::BitXor, lhs: a.1, rhs: ones });
                Ok((lo, hi))
            }
            ExprKind::Var(name) => match self.vars.get(name).cloned() {
                Some(VarLoc::Int128(ls, hs, _)) => {
                    let lo = self.new_val();
                    let hi = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: lo, slot: ls, ty: SsaTy::I64 });
                    self.emit(SsaInst::SlotLoad { dst: hi, slot: hs, ty: SsaTy::I64 });
                    Ok((lo, hi))
                }
                Some(VarLoc::InoutInt128(ptr_slot, _)) => {
                    let cell = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: cell, slot: ptr_slot, ty: SsaTy::Ptr });
                    let c0 = self.const_i64(0);
                    let c1 = self.const_i64(1);
                    let lo = self.new_val();
                    let hi = self.new_val();
                    self.emit(SsaInst::MemLoadU64 { dst: lo, ptr: cell, idx: c0 });
                    self.emit(SsaInst::MemLoadU64 { dst: hi, ptr: cell, idx: c1 });
                    Ok((lo, hi))
                }
                Some(VarLoc::Scalar(slot, sty)) => {
                    let v = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: v, slot, ty: sty });
                    let vty = self.var_tys.get(name).cloned().unwrap_or(Ty::U64);
                    let hi = if vty.is_signed_int() {
                        let c63 = self.const_i64(63);
                        let h = self.new_val();
                        self.emit(SsaInst::BinOp { dst: h, op: SsaBinOp::AShr, lhs: v, rhs: c63 });
                        h
                    } else {
                        self.const_i64(0)
                    };
                    Ok((v, hi))
                }
                Some(VarLoc::InoutScalar(ptr_slot, sty)) => {
                    let v = self.emit_load_inout_scalar(ptr_slot, sty);
                    let vty = self.var_tys.get(name).cloned().unwrap_or(Ty::U64);
                    let hi = if vty.is_signed_int() {
                        let c63 = self.const_i64(63);
                        let h = self.new_val();
                        self.emit(SsaInst::BinOp { dst: h, op: SsaBinOp::AShr, lhs: v, rhs: c63 });
                        h
                    } else {
                        self.const_i64(0)
                    };
                    Ok((v, hi))
                }
                None => {
                    if let Some((cty, cexpr)) = self.checked.consts.get(name).cloned() {
                        return self.lower_i128_expr(&cexpr, matches!(cty, Ty::I128));
                    }
                    Err(format!("unknown i128/u128 variable `{name}`"))
                }
                _ => Err(format!("variable `{name}` is not a 128-bit integer")),
            },
            ExprKind::Cast { expr: inner, ty } => {
                let dst_ty = resolve_type_expr_ssa(ty, self.checked)
                    .unwrap_or_else(|| resolve_elem_ty(ty));
                let dst_signed = matches!(dst_ty, Ty::I128);
                let src_ty = self.infer_expr_ty(inner);
                if src_ty.is_int128() {
                    return self.lower_i128_expr(inner, matches!(src_ty, Ty::I128));
                }
                if src_ty.is_float() {
                    let src_is_f32 = src_ty == Ty::F32;
                    let exp = if src_is_f32 { SsaTy::F32 } else { SsaTy::F64 };
                    let fv = self.lower_expr_typed(inner, Some(exp))?.ok_or("float->i128 operand void")?;
                    return Ok(self.emit_float_to_i128(fv, src_is_f32, dst_signed));
                }
                // Narrower integer or bool -> i128/u128
                if let ExprKind::Int(v) = &inner.kind {
                    let lo = self.const_i64(*v as u64);
                    let hi = self.const_i64((*v >> 64) as u64);
                    return Ok((lo, hi));
                }
                if let ExprKind::Neg(neg_inner) = &inner.kind {
                    if let ExprKind::Int(v) = &neg_inner.kind {
                        let neg_v = 0u128.wrapping_sub(*v);
                        let lo = self.const_i64(neg_v as u64);
                        let hi = self.const_i64((neg_v >> 64) as u64);
                        return Ok((lo, hi));
                    }
                }
                let raw = self.lower_expr_scalar(inner)?.ok_or("int->i128 operand void")?;
                let normed = if src_ty == Ty::Bool {
                    let c1 = self.const_i64(1);
                    let d = self.new_val();
                    self.emit(SsaInst::BinOp { dst: d, op: SsaBinOp::BitAnd, lhs: raw, rhs: c1 });
                    d
                } else {
                    self.emit_int_norm(raw, &src_ty)
                };
                let hi = if src_ty.is_signed_int() {
                    let c63 = self.const_i64(63);
                    let h = self.new_val();
                    self.emit(SsaInst::BinOp { dst: h, op: SsaBinOp::AShr, lhs: normed, rhs: c63 });
                    h
                } else {
                    self.const_i64(0)
                };
                Ok((normed, hi))
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let lt = self.infer_expr_ty(lhs);
                let rt = self.infer_expr_ty(rhs);
                let op_signed = if lt == Ty::I128 || rt == Ty::I128 {
                    true
                } else if lt == Ty::U128 || rt == Ty::U128 {
                    false
                } else {
                    is_signed
                };
                match op {
                    BinOp::Shl => {
                        let a = self.lower_i128_expr(lhs, op_signed)?;
                        let s_raw = if rt.is_int128() {
                            self.lower_i128_expr(rhs, false)?.0
                        } else {
                            self.lower_expr_scalar(rhs)?.ok_or("shl rhs void")?
                        };
                        Ok(self.emit_i128_shl(a, s_raw))
                    }
                    BinOp::Shr => {
                        let a = self.lower_i128_expr(lhs, op_signed)?;
                        let s_raw = if rt.is_int128() {
                            self.lower_i128_expr(rhs, false)?.0
                        } else {
                            self.lower_expr_scalar(rhs)?.ok_or("shr rhs void")?
                        };
                        Ok(self.emit_i128_shr(a, s_raw, op_signed))
                    }
                    BinOp::Add => {
                        let a = self.lower_i128_expr(lhs, op_signed)?;
                        let b = self.lower_i128_expr(rhs, op_signed)?;
                        Ok(self.emit_i128_add(a, b))
                    }
                    BinOp::Sub => {
                        let a = self.lower_i128_expr(lhs, op_signed)?;
                        let b = self.lower_i128_expr(rhs, op_signed)?;
                        Ok(self.emit_i128_sub(a, b))
                    }
                    BinOp::Mul => {
                        let a = self.lower_i128_expr(lhs, op_signed)?;
                        let b = self.lower_i128_expr(rhs, op_signed)?;
                        Ok(self.emit_i128_mul(a, b))
                    }
                    BinOp::Div => {
                        let a = self.lower_i128_expr(lhs, op_signed)?;
                        let b = self.lower_i128_expr(rhs, op_signed)?;
                        let callee = if op_signed { "__flint_sdiv128" } else { "__flint_udiv128" };
                        Ok(self.emit_i128_divrem_call(callee, a, b))
                    }
                    BinOp::Mod => {
                        let a = self.lower_i128_expr(lhs, op_signed)?;
                        let b = self.lower_i128_expr(rhs, op_signed)?;
                        let callee = if op_signed { "__flint_srem128" } else { "__flint_urem128" };
                        Ok(self.emit_i128_divrem_call(callee, a, b))
                    }
                    BinOp::BitAnd => {
                        let a = self.lower_i128_expr(lhs, op_signed)?;
                        let b = self.lower_i128_expr(rhs, op_signed)?;
                        let lo = self.new_val();
                        let hi = self.new_val();
                        self.emit(SsaInst::BinOp { dst: lo, op: SsaBinOp::BitAnd, lhs: a.0, rhs: b.0 });
                        self.emit(SsaInst::BinOp { dst: hi, op: SsaBinOp::BitAnd, lhs: a.1, rhs: b.1 });
                        Ok((lo, hi))
                    }
                    BinOp::BitOr => {
                        let a = self.lower_i128_expr(lhs, op_signed)?;
                        let b = self.lower_i128_expr(rhs, op_signed)?;
                        let lo = self.new_val();
                        let hi = self.new_val();
                        self.emit(SsaInst::BinOp { dst: lo, op: SsaBinOp::BitOr, lhs: a.0, rhs: b.0 });
                        self.emit(SsaInst::BinOp { dst: hi, op: SsaBinOp::BitOr, lhs: a.1, rhs: b.1 });
                        Ok((lo, hi))
                    }
                    BinOp::BitXor => {
                        let a = self.lower_i128_expr(lhs, op_signed)?;
                        let b = self.lower_i128_expr(rhs, op_signed)?;
                        let lo = self.new_val();
                        let hi = self.new_val();
                        self.emit(SsaInst::BinOp { dst: lo, op: SsaBinOp::BitXor, lhs: a.0, rhs: b.0 });
                        self.emit(SsaInst::BinOp { dst: hi, op: SsaBinOp::BitXor, lhs: a.1, rhs: b.1 });
                        Ok((lo, hi))
                    }
                    _ => Err(format!("unsupported 128-bit binary operator {op:?}")),
                }
            }
            ExprKind::Block(blk) => self.lower_block_i128(blk, is_signed),
            ExprKind::If { cond, then_blk, else_blk } => {
                if let Some(cval) = self.eval_const_bool(cond) {
                    return if cval {
                        self.lower_block_i128(then_blk, is_signed)
                    } else if let Some(eb) = else_blk {
                        self.lower_block_i128(eb, is_signed)
                    } else {
                        Ok((self.const_i64(0), self.const_i64(0)))
                    };
                }
                let ls = self.new_slot(SsaTy::I64);
                let hs = self.new_slot(SsaTy::I64);
                let c = self.lower_expr_scalar(cond)?.ok_or("if i128 cond void")?;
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
                let (tlo, thi) = self.lower_block_i128(then_blk, is_signed)?;
                let then_term = self.is_terminated();
                let then_moved = self.moved_vars.clone();
                if !then_term {
                    self.emit(SsaInst::SlotStore { slot: ls, val: tlo });
                    self.emit(SsaInst::SlotStore { slot: hs, val: thi });
                    self.terminate(Terminator::Jump { target: join_bb, args: Vec::new() });
                }
                self.moved_vars = saved_moved;
                self.cur_bb = else_bb;
                if let Some(eb) = else_blk {
                    let (elo, ehi) = self.lower_block_i128(eb, is_signed)?;
                    if !self.is_terminated() {
                        self.emit(SsaInst::SlotStore { slot: ls, val: elo });
                        self.emit(SsaInst::SlotStore { slot: hs, val: ehi });
                        self.terminate(Terminator::Jump { target: join_bb, args: Vec::new() });
                    }
                } else {
                    self.terminate(Terminator::Jump { target: join_bb, args: Vec::new() });
                }
                let else_term = self.is_terminated();
                match (then_term, else_term) {
                    (false, false) => self.moved_vars.extend(then_moved),
                    (false, true) => self.moved_vars = then_moved,
                    (true, false) => {}
                    (true, true) => {
                        self.moved_vars.extend(then_moved);
                        self.cur_bb = join_bb;
                        self.terminated.insert(join_bb);
                        return Ok((self.const_i64(0), self.const_i64(0)));
                    }
                }
                self.cur_bb = join_bb;
                let lo = self.new_val();
                let hi = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: lo, slot: ls, ty: SsaTy::I64 });
                self.emit(SsaInst::SlotLoad { dst: hi, slot: hs, ty: SsaTy::I64 });
                Ok((lo, hi))
            }
            ExprKind::Match { scrutinee, arms } => {
                let tmp = self.new_val();
                self.emit(SsaInst::Alloca { dst: tmp, bytes: 16 });
                let tmp_slot = self.new_slot(SsaTy::Ptr);
                self.emit(SsaInst::SlotStore { slot: tmp_slot, val: tmp });
                let _ = self.lower_match_generic(
                    scrutinee,
                    arms,
                    MatchTarget::Int128(is_signed, tmp),
                )?;
                if self.is_terminated() {
                    return Ok((self.const_i64(0), self.const_i64(0)));
                }
                let p = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: p, slot: tmp_slot, ty: SsaTy::Ptr });
                let c0 = self.const_i64(0);
                let c1 = self.const_i64(1);
                let lo = self.new_val();
                let hi = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: lo, ptr: p, idx: c0 });
                self.emit(SsaInst::MemLoadU64 { dst: hi, ptr: p, idx: c1 });
                Ok((lo, hi))
            }
            ExprKind::Try(inner) => {
                let tmp = self.new_val();
                self.emit(SsaInst::Alloca { dst: tmp, bytes: 16 });
                let tmp_slot = self.new_slot(SsaTy::Ptr);
                self.emit(SsaInst::SlotStore { slot: tmp_slot, val: tmp });
                let ok_ty = if is_signed { Ty::I128 } else { Ty::U128 };
                self.lower_try_into_mem(inner, tmp, &ok_ty)?;
                let p = self.new_val();
                self.emit(SsaInst::SlotLoad { dst: p, slot: tmp_slot, ty: SsaTy::Ptr });
                let c0 = self.const_i64(0);
                let c1 = self.const_i64(1);
                let lo = self.new_val();
                let hi = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: lo, ptr: p, idx: c0 });
                self.emit(SsaInst::MemLoadU64 { dst: hi, ptr: p, idx: c1 });
                Ok((lo, hi))
            }
            ExprKind::Deref(inner) => {
                let bp = self.lower_expr_scalar(inner)?.ok_or("box deref i128 void")?;
                let c0 = self.const_i64(0);
                let c1 = self.const_i64(1);
                let lo = self.new_val();
                let hi = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: lo, ptr: bp, idx: c0 });
                self.emit(SsaInst::MemLoadU64 { dst: hi, ptr: bp, idx: c1 });
                Ok((lo, hi))
            }
            ExprKind::Index { base, index } => {
                let (ep, _) = self.lower_index_elem_ptr(base, index)?;
                let c0 = self.const_i64(0);
                let c1 = self.const_i64(1);
                let lo = self.new_val();
                let hi = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: lo, ptr: ep, idx: c0 });
                self.emit(SsaInst::MemLoadU64 { dst: hi, ptr: ep, idx: c1 });
                Ok((lo, hi))
            }
            ExprKind::Field { base, field } => {
                let Ty::Struct(sname) = self.infer_expr_ty(base) else {
                    return Err(format!("i128 field `.{field}` on non-struct"));
                };
                let sinfo = self.checked.structs[&sname].clone();
                let (fi, _) = sinfo
                    .fields
                    .iter()
                    .enumerate()
                    .find(|(_, (n, _, _))| n == field)
                    .ok_or_else(|| format!("unknown field `{sname}.{field}`"))?;
                let word_off = struct_field_off(self.checked, &sname, fi);
                let sptr = self.lower_struct_base_ptr(base, &sname)?;
                let w0 = self.const_i64(word_off.word());
                let w1 = self.const_i64(word_off.word() + 1);
                let lo = self.new_val();
                let hi = self.new_val();
                self.emit(SsaInst::MemLoadU64 { dst: lo, ptr: sptr, idx: w0 });
                self.emit(SsaInst::MemLoadU64 { dst: hi, ptr: sptr, idx: w1 });
                Ok((lo, hi))
            }
            ExprKind::MethodCall { receiver, method, args, .. } => {
                // `x.wrapping_add(y)`, `x.saturating_sub(y)`, etc.
                if matches!(
                    method.as_str(),
                    "wrapping_add" | "wrapping_sub" | "wrapping_mul" | "saturating_add" | "saturating_sub"
                ) {
                    let rty = self.infer_expr_ty(receiver);
                    let op_signed = if rty == Ty::I128 {
                        true
                    } else if rty == Ty::U128 {
                        false
                    } else {
                        is_signed
                    };
                    let a = self.lower_i128_expr(receiver, op_signed)?;
                    let b = self.lower_i128_expr(&args[0].expr, op_signed)?;
                    return Ok(self.emit_i128_wrapping_or_saturating(method, op_signed, a, b));
                }
                // `Box<i128>.get()` / `.as_ref()` / `.unbox()`
                if matches!(method.as_str(), "get" | "as_ref" | "unbox")
                    && matches!(self.infer_expr_ty(receiver), Ty::Box(_))
                {
                    let bp = self.lower_expr_scalar(receiver)?.ok_or("box i128 recv void")?;
                    let bp_slot = self.new_slot(SsaTy::I64);
                    self.emit(SsaInst::SlotStore { slot: bp_slot, val: bp });
                    let c0 = self.const_i64(0);
                    let c1 = self.const_i64(1);
                    let lo = self.new_val();
                    let hi = self.new_val();
                    self.emit(SsaInst::MemLoadU64 { dst: lo, ptr: bp, idx: c0 });
                    self.emit(SsaInst::MemLoadU64 { dst: hi, ptr: bp, idx: c1 });
                    if method == "unbox" {
                        let lo_s = self.new_slot(SsaTy::I64);
                        let hi_s = self.new_slot(SsaTy::I64);
                        self.emit(SsaInst::SlotStore { slot: lo_s, val: lo });
                        self.emit(SsaInst::SlotStore { slot: hi_s, val: hi });
                        let bp2 = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: bp2, slot: bp_slot, ty: SsaTy::I64 });
                        self.emit(SsaInst::Free { ptr: bp2 });
                        let rlo = self.new_val();
                        let rhi = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: rlo, slot: lo_s, ty: SsaTy::I64 });
                        self.emit(SsaInst::SlotLoad { dst: rhi, slot: hi_s, ty: SsaTy::I64 });
                        return Ok((rlo, rhi));
                    }
                    return Ok((lo, hi));
                }
                // `buf.pop()` on `Buf<i128>` / `Buf<u128>`
                if method == "pop" {
                    if let Ok((base_ptr, base_word, elem_ty)) = self.lower_buf_loc(receiver) {
                        let hdr = self.lower_buf_hdr_ptr(base_ptr, base_word);
                        let out_p = self.lower_buf_pop_agg(hdr, &elem_ty)?;
                        let c0 = self.const_i64(0);
                        let c1 = self.const_i64(1);
                        let lo = self.new_val();
                        let hi = self.new_val();
                        self.emit(SsaInst::MemLoadU64 { dst: lo, ptr: out_p, idx: c0 });
                        self.emit(SsaInst::MemLoadU64 { dst: hi, ptr: out_p, idx: c1 });
                        return Ok((lo, hi));
                    }
                }
                // Regular method returning i128/u128 via hidden __sret
                if let Some(mangled) = self.resolve_method_callee(receiver, method) {
                    if self.fn_sigs.get(&mangled).is_some_and(|s| s.sret_i128.is_some()) {
                        let tmp = self.new_val();
                        self.emit(SsaInst::Alloca { dst: tmp, bytes: 16 });
                        let tmp_slot = self.new_slot(SsaTy::Ptr);
                        self.emit(SsaInst::SlotStore { slot: tmp_slot, val: tmp });
                        let mut flat = vec![tmp];
                        let writebacks = self.flatten_call_args_for_callee(&mangled, Some(receiver), args, &mut flat)?;
                        self.emit_user_call(None, mangled, flat, SsaTy::Void);
                        self.emit_inout_writebacks(writebacks)?;
                        let p = self.new_val();
                        self.emit(SsaInst::SlotLoad { dst: p, slot: tmp_slot, ty: SsaTy::Ptr });
                        let c0 = self.const_i64(0);
                        let c1 = self.const_i64(1);
                        let lo = self.new_val();
                        let hi = self.new_val();
                        self.emit(SsaInst::MemLoadU64 { dst: lo, ptr: p, idx: c0 });
                        self.emit(SsaInst::MemLoadU64 { dst: hi, ptr: p, idx: c1 });
                        return Ok((lo, hi));
                    }
                }
                Err(format!("unsupported i128/u128 method call `.{method}`"))
            }
            ExprKind::Call { callee, args, .. } => {
                match callee.as_str() {
                    "wrapping_add" | "wrapping_sub" | "wrapping_mul" | "saturating_add" | "saturating_sub" => {
                        let ta = self.infer_expr_ty(&args[0].expr);
                        let tb = self.infer_expr_ty(&args[1].expr);
                        let op_signed = if ta == Ty::I128 || tb == Ty::I128 {
                            true
                        } else if ta == Ty::U128 || tb == Ty::U128 {
                            false
                        } else {
                            is_signed
                        };
                        let a = self.lower_i128_expr(&args[0].expr, op_signed)?;
                        let b = self.lower_i128_expr(&args[1].expr, op_signed)?;
                        return Ok(self.emit_i128_wrapping_or_saturating(callee, op_signed, a, b));
                    }
                    "min" | "max" => {
                        let ta = self.infer_expr_ty(&args[0].expr);
                        let tb = self.infer_expr_ty(&args[1].expr);
                        let op_signed = if ta == Ty::I128 || tb == Ty::I128 {
                            true
                        } else if ta == Ty::U128 || tb == Ty::U128 {
                            false
                        } else {
                            is_signed
                        };
                        let a = self.lower_i128_expr(&args[0].expr, op_signed)?;
                        let b = self.lower_i128_expr(&args[1].expr, op_signed)?;
                        let cmp_op = if callee == "min" { BinOp::Lt } else { BinOp::Gt };
                        let cond = self.emit_i128_cmp(cmp_op, op_signed, a, b);
                        let lo = self.new_val();
                        let hi = self.new_val();
                        self.emit(SsaInst::Select { dst: lo, cond, if_true: a.0, if_false: b.0 });
                        self.emit(SsaInst::Select { dst: hi, cond, if_true: a.1, if_false: b.1 });
                        return Ok((lo, hi));
                    }
                    "select" => {
                        let cond = self.lower_expr_scalar(&args[0].expr)?.ok_or("select cond void")?;
                        let a = self.lower_i128_expr(&args[1].expr, is_signed)?;
                        let b = self.lower_i128_expr(&args[2].expr, is_signed)?;
                        let lo = self.new_val();
                        let hi = self.new_val();
                        self.emit(SsaInst::Select { dst: lo, cond, if_true: a.0, if_false: b.0 });
                        self.emit(SsaInst::Select { dst: hi, cond, if_true: a.1, if_false: b.1 });
                        return Ok((lo, hi));
                    }
                    _ => {}
                }
                let resolved = self.resolve_path_callee(callee);
                if self.fn_sigs.get(&resolved).is_some_and(|s| s.sret_i128.is_some()) {
                    let tmp = self.new_val();
                    self.emit(SsaInst::Alloca { dst: tmp, bytes: 16 });
                    let tmp_slot = self.new_slot(SsaTy::Ptr);
                    self.emit(SsaInst::SlotStore { slot: tmp_slot, val: tmp });
                    let mut flat = vec![tmp];
                    let writebacks = self.flatten_call_args_for_callee(&resolved, None, args, &mut flat)?;
                    self.emit_user_call(None, resolved, flat, SsaTy::Void);
                    self.emit_inout_writebacks(writebacks)?;
                    let p = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: p, slot: tmp_slot, ty: SsaTy::Ptr });
                    let c0 = self.const_i64(0);
                    let c1 = self.const_i64(1);
                    let lo = self.new_val();
                    let hi = self.new_val();
                    self.emit(SsaInst::MemLoadU64 { dst: lo, ptr: p, idx: c0 });
                    self.emit(SsaInst::MemLoadU64 { dst: hi, ptr: p, idx: c1 });
                    return Ok((lo, hi));
                }
                Err(format!("unsupported i128/u128 call `{callee}`"))
            }
            _ => Err(format!("unsupported i128/u128 expression `{:?}`", expr.kind)),
        }
    }
}

// ---------------------------------------------------------------------------
// Synthesized Portable 128-bit SSA Helper Functions (pruned when unused)
// ---------------------------------------------------------------------------

pub(super) fn synth_i128_helpers() -> Vec<SsaFn> {
    vec![
        synth_udivrem128_fn(),
        synth_udiv128_fn(),
        synth_urem128_fn(),
        synth_sdiv128_fn(),
        synth_srem128_fn(),
        synth_f64_to_u128_fn(),
        synth_f64_to_i128_fn(),
    ]
}

fn h_i128_neg(h: &mut HelperBuilder, lo: ValId, hi: ValId) -> (ValId, ValId) {
    let z0 = h.ci(0);
    let borrow = h.bin(SsaBinOp::Lt, z0, lo);
    let nlo = h.bin(SsaBinOp::Sub, z0, lo);
    let hi_d = h.bin(SsaBinOp::Sub, z0, hi);
    let nhi = h.bin(SsaBinOp::Sub, hi_d, borrow);
    (nlo, nhi)
}

/// `__flint_udivrem128(n_lo, n_hi, d_lo, d_hi, out_ptr)` -> writes `[q_lo, q_hi, r_lo, r_hi]` (32 bytes).
fn synth_udivrem128_fn() -> SsaFn {
    let (mut h, ps) = HelperBuilder::new(
        "__flint_udivrem128",
        vec![
            ("n_lo", SsaTy::I64),
            ("n_hi", SsaTy::I64),
            ("d_lo", SsaTy::I64),
            ("d_hi", SsaTy::I64),
            ("out_ptr", SsaTy::Ptr),
        ],
        SsaTy::Void,
    );
    let (n_lo, n_hi, d_lo, d_hi, out_ptr) = (ps[0], ps[1], ps[2], ps[3], ps[4]);

    let c0 = h.ci(0);
    let d_or = h.bin(SsaBinOp::BitOr, d_lo, d_hi);
    let d_nz = h.bin(SsaBinOp::Ne, d_or, c0);
    h.emit(SsaInst::Check { cond: d_nz, id: 0x1280 });

    let sn_lo = h.slot(SsaTy::I64);
    let sn_hi = h.slot(SsaTy::I64);
    let sd_lo = h.slot(SsaTy::I64);
    let sd_hi = h.slot(SsaTy::I64);
    let sout = h.slot(SsaTy::Ptr);
    h.st_slot(sn_lo, n_lo);
    h.st_slot(sn_hi, n_hi);
    h.st_slot(sd_lo, d_lo);
    h.st_slot(sd_hi, d_hi);
    h.st_slot(sout, out_ptr);

    // Fast path when both operands fit in 64 bits: (n_hi | d_hi) == 0
    let hi_or = h.bin(SsaBinOp::BitOr, n_hi, d_hi);
    let is_fast = h.bin(SsaBinOp::Eq, hi_or, c0);
    let fast_bb = h.bb(false);
    let slow_bb = h.bb(false);
    h.term(Terminator::Branch {
        cond: is_fast,
        then_bb: fast_bb,
        then_args: Vec::new(),
        else_bb: slow_bb,
        else_args: Vec::new(),
    });

    h.cur_bb = fast_bb;
    let fn_lo = h.ld_slot(sn_lo);
    let fd_lo = h.ld_slot(sd_lo);
    let fp = h.ld_slot(sout);
    let fq = h.bin(SsaBinOp::UDiv, fn_lo, fd_lo);
    let fr = h.bin(SsaBinOp::URem, fn_lo, fd_lo);
    let f0 = h.ci(0);
    let f1 = h.ci(1);
    let f2 = h.ci(2);
    let f3 = h.ci(3);
    h.emit(SsaInst::MemStoreU64 { ptr: fp, idx: f0, val: fq });
    h.emit(SsaInst::MemStoreU64 { ptr: fp, idx: f1, val: f0 });
    h.emit(SsaInst::MemStoreU64 { ptr: fp, idx: f2, val: fr });
    h.emit(SsaInst::MemStoreU64 { ptr: fp, idx: f3, val: f0 });
    h.term(Terminator::Return(None));

    // General 128-bit restoring binary long division (branchless loop body)
    h.cur_bb = slow_bb;
    let sq_lo = h.slot(SsaTy::I64);
    let sq_hi = h.slot(SsaTy::I64);
    let sr_lo = h.slot(SsaTy::I64);
    let sr_hi = h.slot(SsaTy::I64);
    let si = h.slot(SsaTy::I64);
    let z = h.ci(0);
    let c128 = h.ci(128);
    h.st_slot(sq_lo, z);
    h.st_slot(sq_hi, z);
    h.st_slot(sr_lo, z);
    h.st_slot(sr_hi, z);
    h.st_slot(si, c128);

    let hdr_bb = h.bb(true);
    let body_bb = h.bb(false);
    let exit_bb = h.bb(false);
    h.term(Terminator::Jump { target: hdr_bb, args: Vec::new() });

    h.cur_bb = hdr_bb;
    let iv = h.ld_slot(si);
    let z_h = h.ci(0);
    let cond = h.bin(SsaBinOp::Gt, iv, z_h);
    h.term(Terminator::Branch {
        cond,
        then_bb: body_bb,
        then_args: Vec::new(),
        else_bb: exit_bb,
        else_args: Vec::new(),
    });

    h.cur_bb = body_bb;
    let b1 = h.ci(1);
    let b63 = h.ci(63);
    let cn_lo = h.ld_slot(sn_lo);
    let cn_hi = h.ld_slot(sn_hi);
    let cd_lo = h.ld_slot(sd_lo);
    let cd_hi = h.ld_slot(sd_hi);
    let cq_lo = h.ld_slot(sq_lo);
    let cq_hi = h.ld_slot(sq_hi);
    let cr_lo = h.ld_slot(sr_lo);
    let cr_hi = h.ld_slot(sr_hi);

    // Pop MSB of dividend and shift dividend left by 1
    let msb = h.bin(SsaBinOp::Shr, cn_hi, b63);
    let n_lo_top = h.bin(SsaBinOp::Shr, cn_lo, b63);
    let nn_hi_sh = h.bin(SsaBinOp::Shl, cn_hi, b1);
    let nn_hi = h.bin(SsaBinOp::BitOr, nn_hi_sh, n_lo_top);
    let nn_lo = h.bin(SsaBinOp::Shl, cn_lo, b1);
    h.st_slot(sn_lo, nn_lo);
    h.st_slot(sn_hi, nn_hi);

    // Shift remainder left by 1 and bring in `msb` (also capture r_top before shift)
    let r_top = h.bin(SsaBinOp::Shr, cr_hi, b63);
    let r_lo_top = h.bin(SsaBinOp::Shr, cr_lo, b63);
    let nr_hi_sh = h.bin(SsaBinOp::Shl, cr_hi, b1);
    let nr_hi = h.bin(SsaBinOp::BitOr, nr_hi_sh, r_lo_top);
    let nr_lo_sh = h.bin(SsaBinOp::Shl, cr_lo, b1);
    let nr_lo = h.bin(SsaBinOp::BitOr, nr_lo_sh, msb);

    // Shift quotient left by 1
    let q_lo_top = h.bin(SsaBinOp::Shr, cq_lo, b63);
    let nq_hi_sh = h.bin(SsaBinOp::Shl, cq_hi, b1);
    let nq_hi = h.bin(SsaBinOp::BitOr, nq_hi_sh, q_lo_top);
    let nq_lo = h.bin(SsaBinOp::Shl, cq_lo, b1);

    // Test r >= d (including overflow bit r_top)
    let r_hi_gt = h.bin(SsaBinOp::Gt, nr_hi, cd_hi);
    let r_hi_eq = h.bin(SsaBinOp::Eq, nr_hi, cd_hi);
    let r_lo_ge = h.bin(SsaBinOp::Ge, nr_lo, cd_lo);
    let eq_ge = h.bin(SsaBinOp::BitAnd, r_hi_eq, r_lo_ge);
    let ge0 = h.bin(SsaBinOp::BitOr, r_hi_gt, eq_ge);
    let ge = h.bin(SsaBinOp::BitOr, r_top, ge0);

    // Tentative r - d
    let borrow = h.bin(SsaBinOp::Lt, nr_lo, cd_lo);
    let sub_lo = h.bin(SsaBinOp::Sub, nr_lo, cd_lo);
    let sub_hi0 = h.bin(SsaBinOp::Sub, nr_hi, cd_hi);
    let sub_hi = h.bin(SsaBinOp::Sub, sub_hi0, borrow);

    let fin_r_lo = h.nv();
    let fin_r_hi = h.nv();
    h.emit(SsaInst::Select { dst: fin_r_lo, cond: ge, if_true: sub_lo, if_false: nr_lo });
    h.emit(SsaInst::Select { dst: fin_r_hi, cond: ge, if_true: sub_hi, if_false: nr_hi });
    let nq_lo_set = h.bin(SsaBinOp::BitOr, nq_lo, b1);
    let fin_q_lo = h.nv();
    h.emit(SsaInst::Select { dst: fin_q_lo, cond: ge, if_true: nq_lo_set, if_false: nq_lo });

    h.st_slot(sr_lo, fin_r_lo);
    h.st_slot(sr_hi, fin_r_hi);
    h.st_slot(sq_lo, fin_q_lo);
    h.st_slot(sq_hi, nq_hi);

    let iv2 = h.ld_slot(si);
    let ni = h.bin(SsaBinOp::Sub, iv2, b1);
    h.st_slot(si, ni);
    h.term(Terminator::Jump { target: hdr_bb, args: Vec::new() });

    h.cur_bb = exit_bb;
    let op = h.ld_slot(sout);
    let oq_lo = h.ld_slot(sq_lo);
    let oq_hi = h.ld_slot(sq_hi);
    let or_lo = h.ld_slot(sr_lo);
    let or_hi = h.ld_slot(sr_hi);
    let e0 = h.ci(0);
    let e1 = h.ci(1);
    let e2 = h.ci(2);
    let e3 = h.ci(3);
    h.emit(SsaInst::MemStoreU64 { ptr: op, idx: e0, val: oq_lo });
    h.emit(SsaInst::MemStoreU64 { ptr: op, idx: e1, val: oq_hi });
    h.emit(SsaInst::MemStoreU64 { ptr: op, idx: e2, val: or_lo });
    h.emit(SsaInst::MemStoreU64 { ptr: op, idx: e3, val: or_hi });
    h.term(Terminator::Return(None));
    h.finish()
}

fn synth_udiv128_fn() -> SsaFn {
    let (mut h, ps) = HelperBuilder::new(
        "__flint_udiv128",
        vec![
            ("n_lo", SsaTy::I64),
            ("n_hi", SsaTy::I64),
            ("d_lo", SsaTy::I64),
            ("d_hi", SsaTy::I64),
            ("out_ptr", SsaTy::Ptr),
        ],
        SsaTy::Void,
    );
    let sout = h.slot(SsaTy::Ptr);
    h.st_slot(sout, ps[4]);
    let tmp = h.nv();
    h.emit(SsaInst::Alloca { dst: tmp, bytes: 32 });
    let stmp = h.slot(SsaTy::Ptr);
    h.st_slot(stmp, tmp);
    h.emit(SsaInst::Call {
        dst: None,
        callee: "__flint_udivrem128".to_string(),
        args: vec![ps[0], ps[1], ps[2], ps[3], tmp],
        ret_ty: SsaTy::Void,
    });
    let tp = h.ld_slot(stmp);
    let op = h.ld_slot(sout);
    let c0 = h.ci(0);
    let c1 = h.ci(1);
    let q0 = h.nv();
    let q1 = h.nv();
    h.emit(SsaInst::MemLoadU64 { dst: q0, ptr: tp, idx: c0 });
    h.emit(SsaInst::MemLoadU64 { dst: q1, ptr: tp, idx: c1 });
    h.emit(SsaInst::MemStoreU64 { ptr: op, idx: c0, val: q0 });
    h.emit(SsaInst::MemStoreU64 { ptr: op, idx: c1, val: q1 });
    h.term(Terminator::Return(None));
    h.finish()
}

fn synth_urem128_fn() -> SsaFn {
    let (mut h, ps) = HelperBuilder::new(
        "__flint_urem128",
        vec![
            ("n_lo", SsaTy::I64),
            ("n_hi", SsaTy::I64),
            ("d_lo", SsaTy::I64),
            ("d_hi", SsaTy::I64),
            ("out_ptr", SsaTy::Ptr),
        ],
        SsaTy::Void,
    );
    let sout = h.slot(SsaTy::Ptr);
    h.st_slot(sout, ps[4]);
    let tmp = h.nv();
    h.emit(SsaInst::Alloca { dst: tmp, bytes: 32 });
    let stmp = h.slot(SsaTy::Ptr);
    h.st_slot(stmp, tmp);
    h.emit(SsaInst::Call {
        dst: None,
        callee: "__flint_udivrem128".to_string(),
        args: vec![ps[0], ps[1], ps[2], ps[3], tmp],
        ret_ty: SsaTy::Void,
    });
    let tp = h.ld_slot(stmp);
    let op = h.ld_slot(sout);
    let c0 = h.ci(0);
    let c1 = h.ci(1);
    let c2 = h.ci(2);
    let c3 = h.ci(3);
    let r0 = h.nv();
    let r1 = h.nv();
    h.emit(SsaInst::MemLoadU64 { dst: r0, ptr: tp, idx: c2 });
    h.emit(SsaInst::MemLoadU64 { dst: r1, ptr: tp, idx: c3 });
    h.emit(SsaInst::MemStoreU64 { ptr: op, idx: c0, val: r0 });
    h.emit(SsaInst::MemStoreU64 { ptr: op, idx: c1, val: r1 });
    h.term(Terminator::Return(None));
    h.finish()
}

fn synth_sdiv128_fn() -> SsaFn {
    let (mut h, ps) = HelperBuilder::new(
        "__flint_sdiv128",
        vec![
            ("n_lo", SsaTy::I64),
            ("n_hi", SsaTy::I64),
            ("d_lo", SsaTy::I64),
            ("d_hi", SsaTy::I64),
            ("out_ptr", SsaTy::Ptr),
        ],
        SsaTy::Void,
    );
    let (n_lo, n_hi, d_lo, d_hi, out_ptr) = (ps[0], ps[1], ps[2], ps[3], ps[4]);
    let c0 = h.ci(0);
    let n_neg = h.bin(SsaBinOp::SLt, n_hi, c0);
    let d_neg = h.bin(SsaBinOp::SLt, d_hi, c0);
    let q_neg = h.bin(SsaBinOp::BitXor, n_neg, d_neg);

    let (nn_lo, nn_hi) = h_i128_neg(&mut h, n_lo, n_hi);
    let an_lo = h.nv();
    let an_hi = h.nv();
    h.emit(SsaInst::Select { dst: an_lo, cond: n_neg, if_true: nn_lo, if_false: n_lo });
    h.emit(SsaInst::Select { dst: an_hi, cond: n_neg, if_true: nn_hi, if_false: n_hi });

    let (nd_lo, nd_hi) = h_i128_neg(&mut h, d_lo, d_hi);
    let ad_lo = h.nv();
    let ad_hi = h.nv();
    h.emit(SsaInst::Select { dst: ad_lo, cond: d_neg, if_true: nd_lo, if_false: d_lo });
    h.emit(SsaInst::Select { dst: ad_hi, cond: d_neg, if_true: nd_hi, if_false: d_hi });

    let sqn = h.slot(SsaTy::I64);
    let sout = h.slot(SsaTy::Ptr);
    h.st_slot(sqn, q_neg);
    h.st_slot(sout, out_ptr);

    let tmp = h.nv();
    h.emit(SsaInst::Alloca { dst: tmp, bytes: 32 });
    let stmp = h.slot(SsaTy::Ptr);
    h.st_slot(stmp, tmp);
    h.emit(SsaInst::Call {
        dst: None,
        callee: "__flint_udivrem128".to_string(),
        args: vec![an_lo, an_hi, ad_lo, ad_hi, tmp],
        ret_ty: SsaTy::Void,
    });

    let tp = h.ld_slot(stmp);
    let op = h.ld_slot(sout);
    let qn = h.ld_slot(sqn);
    let z0 = h.ci(0);
    let z1 = h.ci(1);
    let q0 = h.nv();
    let q1 = h.nv();
    h.emit(SsaInst::MemLoadU64 { dst: q0, ptr: tp, idx: z0 });
    h.emit(SsaInst::MemLoadU64 { dst: q1, ptr: tp, idx: z1 });
    let (nq0, nq1) = h_i128_neg(&mut h, q0, q1);
    let fq0 = h.nv();
    let fq1 = h.nv();
    h.emit(SsaInst::Select { dst: fq0, cond: qn, if_true: nq0, if_false: q0 });
    h.emit(SsaInst::Select { dst: fq1, cond: qn, if_true: nq1, if_false: q1 });
    h.emit(SsaInst::MemStoreU64 { ptr: op, idx: z0, val: fq0 });
    h.emit(SsaInst::MemStoreU64 { ptr: op, idx: z1, val: fq1 });
    h.term(Terminator::Return(None));
    h.finish()
}

fn synth_srem128_fn() -> SsaFn {
    let (mut h, ps) = HelperBuilder::new(
        "__flint_srem128",
        vec![
            ("n_lo", SsaTy::I64),
            ("n_hi", SsaTy::I64),
            ("d_lo", SsaTy::I64),
            ("d_hi", SsaTy::I64),
            ("out_ptr", SsaTy::Ptr),
        ],
        SsaTy::Void,
    );
    let (n_lo, n_hi, d_lo, d_hi, out_ptr) = (ps[0], ps[1], ps[2], ps[3], ps[4]);
    let c0 = h.ci(0);
    let n_neg = h.bin(SsaBinOp::SLt, n_hi, c0);
    let d_neg = h.bin(SsaBinOp::SLt, d_hi, c0);

    let (nn_lo, nn_hi) = h_i128_neg(&mut h, n_lo, n_hi);
    let an_lo = h.nv();
    let an_hi = h.nv();
    h.emit(SsaInst::Select { dst: an_lo, cond: n_neg, if_true: nn_lo, if_false: n_lo });
    h.emit(SsaInst::Select { dst: an_hi, cond: n_neg, if_true: nn_hi, if_false: n_hi });

    let (nd_lo, nd_hi) = h_i128_neg(&mut h, d_lo, d_hi);
    let ad_lo = h.nv();
    let ad_hi = h.nv();
    h.emit(SsaInst::Select { dst: ad_lo, cond: d_neg, if_true: nd_lo, if_false: d_lo });
    h.emit(SsaInst::Select { dst: ad_hi, cond: d_neg, if_true: nd_hi, if_false: d_hi });

    let snn = h.slot(SsaTy::I64);
    let sout = h.slot(SsaTy::Ptr);
    h.st_slot(snn, n_neg);
    h.st_slot(sout, out_ptr);

    let tmp = h.nv();
    h.emit(SsaInst::Alloca { dst: tmp, bytes: 32 });
    let stmp = h.slot(SsaTy::Ptr);
    h.st_slot(stmp, tmp);
    h.emit(SsaInst::Call {
        dst: None,
        callee: "__flint_udivrem128".to_string(),
        args: vec![an_lo, an_hi, ad_lo, ad_hi, tmp],
        ret_ty: SsaTy::Void,
    });

    let tp = h.ld_slot(stmp);
    let op = h.ld_slot(sout);
    let rn = h.ld_slot(snn);
    let z0 = h.ci(0);
    let z1 = h.ci(1);
    let z2 = h.ci(2);
    let z3 = h.ci(3);
    let r0 = h.nv();
    let r1 = h.nv();
    h.emit(SsaInst::MemLoadU64 { dst: r0, ptr: tp, idx: z2 });
    h.emit(SsaInst::MemLoadU64 { dst: r1, ptr: tp, idx: z3 });
    let (nr0, nr1) = h_i128_neg(&mut h, r0, r1);
    let fr0 = h.nv();
    let fr1 = h.nv();
    h.emit(SsaInst::Select { dst: fr0, cond: rn, if_true: nr0, if_false: r0 });
    h.emit(SsaInst::Select { dst: fr1, cond: rn, if_true: nr1, if_false: r1 });
    h.emit(SsaInst::MemStoreU64 { ptr: op, idx: z0, val: fr0 });
    h.emit(SsaInst::MemStoreU64 { ptr: op, idx: z1, val: fr1 });
    h.term(Terminator::Return(None));
    h.finish()
}

/// `__flint_f64_to_u128(x: F64, out_ptr: Ptr)` -> writes `[lo, hi]`.
/// Trap-free across ARM64, x86-64, and WASM32 (handles NaN, negatives, >= 2^128).
fn synth_f64_to_u128_fn() -> SsaFn {
    let (mut h, ps) = HelperBuilder::new(
        "__flint_f64_to_u128",
        vec![("x", SsaTy::F64), ("out_ptr", SsaTy::Ptr)],
        SsaTy::Void,
    );
    let sx = h.slot(SsaTy::F64);
    let sout = h.slot(SsaTy::Ptr);
    h.st_slot(sx, ps[0]);
    h.st_slot(sout, ps[1]);

    let fzero = h.nv();
    h.emit(SsaInst::ConstF64 { dst: fzero, bits: 0 });
    let is_pos = h.nv();
    h.emit(SsaInst::FCmp { dst: is_pos, op: SsaFCmpOp::Gt, ty: SsaTy::F64, lhs: ps[0], rhs: fzero });
    let pos_bb = h.bb(false);
    let zero_bb = h.bb(false);
    h.term(Terminator::Branch {
        cond: is_pos,
        then_bb: pos_bb,
        then_args: Vec::new(),
        else_bb: zero_bb,
        else_args: Vec::new(),
    });

    h.cur_bb = zero_bb;
    let zp = h.ld_slot(sout);
    let z0 = h.ci(0);
    let z1 = h.ci(1);
    h.emit(SsaInst::MemStoreU64 { ptr: zp, idx: z0, val: z0 });
    h.emit(SsaInst::MemStoreU64 { ptr: zp, idx: z1, val: z0 });
    h.term(Terminator::Return(None));

    h.cur_bb = pos_bb;
    let xv = h.ld_slot(sx);
    let two128 = h.nv();
    h.emit(SsaInst::ConstF64 { dst: two128, bits: 0x47F0_0000_0000_0000 }); // 2^128
    let ge_max = h.nv();
    h.emit(SsaInst::FCmp { dst: ge_max, op: SsaFCmpOp::Ge, ty: SsaTy::F64, lhs: xv, rhs: two128 });
    let max_bb = h.bb(false);
    let range_bb = h.bb(false);
    h.term(Terminator::Branch {
        cond: ge_max,
        then_bb: max_bb,
        then_args: Vec::new(),
        else_bb: range_bb,
        else_args: Vec::new(),
    });

    h.cur_bb = max_bb;
    let mp = h.ld_slot(sout);
    let m0 = h.ci(0);
    let m1 = h.ci(1);
    let ff = h.ci(u64::MAX);
    h.emit(SsaInst::MemStoreU64 { ptr: mp, idx: m0, val: ff });
    h.emit(SsaInst::MemStoreU64 { ptr: mp, idx: m1, val: ff });
    h.term(Terminator::Return(None));

    h.cur_bb = range_bb;
    let xv2 = h.ld_slot(sx);
    let two64 = h.nv();
    h.emit(SsaInst::ConstF64 { dst: two64, bits: 0x43F0_0000_0000_0000 }); // 2^64
    let lt64 = h.nv();
    h.emit(SsaInst::FCmp { dst: lt64, op: SsaFCmpOp::Lt, ty: SsaTy::F64, lhs: xv2, rhs: two64 });
    let small_bb = h.bb(false);
    let big_bb = h.bb(false);
    h.term(Terminator::Branch {
        cond: lt64,
        then_bb: small_bb,
        then_args: Vec::new(),
        else_bb: big_bb,
        else_args: Vec::new(),
    });

    h.cur_bb = small_bb;
    let sxv = h.ld_slot(sx);
    let sp = h.ld_slot(sout);
    let slo = h.nv();
    h.emit(SsaInst::FCast { dst: slo, kind: SsaFCastKind::F64ToU64, val: sxv });
    let s0 = h.ci(0);
    let s1 = h.ci(1);
    h.emit(SsaInst::MemStoreU64 { ptr: sp, idx: s0, val: slo });
    h.emit(SsaInst::MemStoreU64 { ptr: sp, idx: s1, val: s0 });
    h.term(Terminator::Return(None));

    h.cur_bb = big_bb;
    let bxv = h.ld_slot(sx);
    let bp = h.ld_slot(sout);
    let inv64 = h.nv();
    h.emit(SsaInst::ConstF64 { dst: inv64, bits: 0x3BF0_0000_0000_0000 }); // 2^-64
    let mul64 = h.nv();
    h.emit(SsaInst::ConstF64 { dst: mul64, bits: 0x43F0_0000_0000_0000 }); // 2^64
    let scaled = h.nv();
    h.emit(SsaInst::FBinOp { dst: scaled, op: SsaFBinOp::Mul, ty: SsaTy::F64, lhs: bxv, rhs: inv64 });
    let hi_f = h.nv();
    h.emit(SsaInst::FUnary { dst: hi_f, op: SsaFUnaryOp::Floor, ty: SsaTy::F64, val: scaled });
    let bhi = h.nv();
    h.emit(SsaInst::FCast { dst: bhi, kind: SsaFCastKind::F64ToU64, val: hi_f });
    let hi_back = h.nv();
    h.emit(SsaInst::FCast { dst: hi_back, kind: SsaFCastKind::U64ToF64, val: bhi });
    let hi_prod = h.nv();
    h.emit(SsaInst::FBinOp { dst: hi_prod, op: SsaFBinOp::Mul, ty: SsaTy::F64, lhs: hi_back, rhs: mul64 });
    let rem = h.nv();
    h.emit(SsaInst::FBinOp { dst: rem, op: SsaFBinOp::Sub, ty: SsaTy::F64, lhs: bxv, rhs: hi_prod });
    let blo = h.nv();
    h.emit(SsaInst::FCast { dst: blo, kind: SsaFCastKind::F64ToU64, val: rem });
    let b0 = h.ci(0);
    let b1 = h.ci(1);
    h.emit(SsaInst::MemStoreU64 { ptr: bp, idx: b0, val: blo });
    h.emit(SsaInst::MemStoreU64 { ptr: bp, idx: b1, val: bhi });
    h.term(Terminator::Return(None));
    h.finish()
}

/// `__flint_f64_to_i128(x: F64, out_ptr: Ptr)` -> writes `[lo, hi]`.
fn synth_f64_to_i128_fn() -> SsaFn {
    let (mut h, ps) = HelperBuilder::new(
        "__flint_f64_to_i128",
        vec![("x", SsaTy::F64), ("out_ptr", SsaTy::Ptr)],
        SsaTy::Void,
    );
    let sx = h.slot(SsaTy::F64);
    let sout = h.slot(SsaTy::Ptr);
    h.st_slot(sx, ps[0]);
    h.st_slot(sout, ps[1]);

    let fzero = h.nv();
    h.emit(SsaInst::ConstF64 { dst: fzero, bits: 0 });
    let is_ge0 = h.nv();
    h.emit(SsaInst::FCmp { dst: is_ge0, op: SsaFCmpOp::Ge, ty: SsaTy::F64, lhs: ps[0], rhs: fzero });
    let pos_bb = h.bb(false);
    let neg_chk_bb = h.bb(false);
    h.term(Terminator::Branch {
        cond: is_ge0,
        then_bb: pos_bb,
        then_args: Vec::new(),
        else_bb: neg_chk_bb,
        else_args: Vec::new(),
    });

    h.cur_bb = pos_bb;
    let px = h.ld_slot(sx);
    let two127 = h.nv();
    h.emit(SsaInst::ConstF64 { dst: two127, bits: 0x47E0_0000_0000_0000 }); // 2^127
    let ge_max = h.nv();
    h.emit(SsaInst::FCmp { dst: ge_max, op: SsaFCmpOp::Ge, ty: SsaTy::F64, lhs: px, rhs: two127 });
    let pmax_bb = h.bb(false);
    let pconv_bb = h.bb(false);
    h.term(Terminator::Branch {
        cond: ge_max,
        then_bb: pmax_bb,
        then_args: Vec::new(),
        else_bb: pconv_bb,
        else_args: Vec::new(),
    });

    h.cur_bb = pmax_bb;
    let mp = h.ld_slot(sout);
    let m0 = h.ci(0);
    let m1 = h.ci(1);
    let max_lo = h.ci(u64::MAX);
    let max_hi = h.ci(i64::MAX as u64);
    h.emit(SsaInst::MemStoreU64 { ptr: mp, idx: m0, val: max_lo });
    h.emit(SsaInst::MemStoreU64 { ptr: mp, idx: m1, val: max_hi });
    h.term(Terminator::Return(None));

    h.cur_bb = pconv_bb;
    let pcx = h.ld_slot(sx);
    let pcp = h.ld_slot(sout);
    h.emit(SsaInst::Call {
        dst: None,
        callee: "__flint_f64_to_u128".to_string(),
        args: vec![pcx, pcp],
        ret_ty: SsaTy::Void,
    });
    h.term(Terminator::Return(None));

    h.cur_bb = neg_chk_bb;
    let nx = h.ld_slot(sx);
    let fz2 = h.nv();
    h.emit(SsaInst::ConstF64 { dst: fz2, bits: 0 });
    let is_lt0 = h.nv();
    h.emit(SsaInst::FCmp { dst: is_lt0, op: SsaFCmpOp::Lt, ty: SsaTy::F64, lhs: nx, rhs: fz2 });
    let neg_bb = h.bb(false);
    let nan_bb = h.bb(false);
    h.term(Terminator::Branch {
        cond: is_lt0,
        then_bb: neg_bb,
        then_args: Vec::new(),
        else_bb: nan_bb,
        else_args: Vec::new(),
    });

    h.cur_bb = nan_bb;
    let np = h.ld_slot(sout);
    let n0 = h.ci(0);
    let n1 = h.ci(1);
    h.emit(SsaInst::MemStoreU64 { ptr: np, idx: n0, val: n0 });
    h.emit(SsaInst::MemStoreU64 { ptr: np, idx: n1, val: n0 });
    h.term(Terminator::Return(None));

    h.cur_bb = neg_bb;
    let nx2 = h.ld_slot(sx);
    let ax = h.nv();
    h.emit(SsaInst::FUnary { dst: ax, op: SsaFUnaryOp::Neg, ty: SsaTy::F64, val: nx2 });
    let sax = h.slot(SsaTy::F64);
    h.st_slot(sax, ax);
    let two127_n = h.nv();
    h.emit(SsaInst::ConstF64 { dst: two127_n, bits: 0x47E0_0000_0000_0000 });
    let ge_min = h.nv();
    h.emit(SsaInst::FCmp { dst: ge_min, op: SsaFCmpOp::Ge, ty: SsaTy::F64, lhs: ax, rhs: two127_n });
    let nmin_bb = h.bb(false);
    let nconv_bb = h.bb(false);
    h.term(Terminator::Branch {
        cond: ge_min,
        then_bb: nmin_bb,
        then_args: Vec::new(),
        else_bb: nconv_bb,
        else_args: Vec::new(),
    });

    h.cur_bb = nmin_bb;
    let mnp = h.ld_slot(sout);
    let mn0 = h.ci(0);
    let mn1 = h.ci(1);
    let min_hi = h.ci(1u64 << 63);
    h.emit(SsaInst::MemStoreU64 { ptr: mnp, idx: mn0, val: mn0 });
    h.emit(SsaInst::MemStoreU64 { ptr: mnp, idx: mn1, val: min_hi });
    h.term(Terminator::Return(None));

    h.cur_bb = nconv_bb;
    let axv = h.ld_slot(sax);
    let ncp = h.ld_slot(sout);
    h.emit(SsaInst::Call {
        dst: None,
        callee: "__flint_f64_to_u128".to_string(),
        args: vec![axv, ncp],
        ret_ty: SsaTy::Void,
    });
    let ncp2 = h.ld_slot(sout);
    let c0 = h.ci(0);
    let c1 = h.ci(1);
    let lo = h.nv();
    let hi = h.nv();
    h.emit(SsaInst::MemLoadU64 { dst: lo, ptr: ncp2, idx: c0 });
    h.emit(SsaInst::MemLoadU64 { dst: hi, ptr: ncp2, idx: c1 });
    let (nlo, nhi) = h_i128_neg(&mut h, lo, hi);
    h.emit(SsaInst::MemStoreU64 { ptr: ncp2, idx: c0, val: nlo });
    h.emit(SsaInst::MemStoreU64 { ptr: ncp2, idx: c1, val: nhi });
    h.term(Terminator::Return(None));
    h.finish()
}
