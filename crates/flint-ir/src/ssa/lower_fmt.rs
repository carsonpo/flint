//! Compile-time SSA lowering for `fmt(inout buf, "...")` and `fmt_ln(inout buf, "...")`.
//!
//! Expands each format call directly into a flat sequence of direct `StrBuf__push_*` calls
//! with zero runtime format-string parsing and zero overhead across ARM64, x86-64, and WASM32.

use super::*;
use flint_check::fmt_check::{
    classify_fmt_dispatch, effective_fmt_arg_ty, parse_fmt_template, FmtArgRef, FmtDispatchKind,
    FmtSegment,
};

impl<'a> FnBuilder<'a> {
    fn lower_fmt_dst_ptr(&mut self, expr: &Expr) -> Result<(String, ValId), String> {
        match &expr.kind {
            ExprKind::Var(name) => match self.vars.get(name).cloned() {
                Some(VarLoc::StructPtr(sname, slot)) => {
                    let p = self.new_val();
                    self.emit(SsaInst::SlotLoad { dst: p, slot, ty: SsaTy::Ptr });
                    Ok((sname, p))
                }
                _ => Err(format!("`fmt` destination `{name}` is not a struct")),
            },
            ExprKind::Field { base, field } => {
                let (outer_name, outer_ptr) = self.lower_fmt_dst_ptr(base)?;
                let sinfo = self
                    .checked
                    .structs
                    .get(&outer_name)
                    .ok_or_else(|| format!("unknown struct `{outer_name}`"))?;
                let (fi, (_, fty, _)) = sinfo
                    .fields
                    .iter()
                    .enumerate()
                    .find(|(_, (n, _, _))| n == field)
                    .ok_or_else(|| format!("unknown field `{outer_name}.{field}`"))?;
                let Ty::Struct(inner_name) = fty else {
                    return Err(format!("`{outer_name}.{field}` is not a struct"));
                };
                let word_off = struct_field_word_off_checked(self.checked, &outer_name, fi) as u64;
                let ptr = if word_off == 0 {
                    outer_ptr
                } else {
                    let off = self.const_i64(word_off * 8);
                    let p = self.new_val();
                    self.emit(SsaInst::BinOp {
                        dst: p,
                        op: SsaBinOp::Add,
                        lhs: outer_ptr,
                        rhs: off,
                    });
                    p
                };
                Ok((inner_name.clone(), ptr))
            }
            _ => Err("`fmt` destination must be a `StrBuf` variable or field".to_string()),
        }
    }

    pub(super) fn lower_fmt_call(&mut self, is_ln: bool, args: &[CallArg]) -> Result<(), String> {
        if args.len() < 2 {
            return Err("`fmt` expects at least 2 arguments".to_string());
        }
        let (dst_struct, out_ptr) = self.lower_fmt_dst_ptr(&args[0].expr)?;
        let ExprKind::Str(template) = &args[1].expr.kind else {
            return Err("`fmt` template must be a compile-time string literal".to_string());
        };
        let tpl_span = args[1].expr.span;
        let mut segments = parse_fmt_template(template).map_err(|e| e.message)?;

        // Merge trailing newline into final literal segment when possible (saves 1 call).
        let mut need_trailing_nl = is_ln;
        if is_ln {
            if let Some(FmtSegment::Literal(last_lit)) = segments.last_mut() {
                last_lit.push('\n');
                need_trailing_nl = false;
            }
        }

        let extra_args = &args[2..];
        let mut pos_cursor = 0usize;

        for seg in segments {
            match seg {
                FmtSegment::Literal(lit) => {
                    if lit.is_empty() {
                        continue;
                    }
                    let (p, l) = self.intern_str(&lit);
                    self.emit(SsaInst::Call {
                        dst: None,
                        callee: flint_core::mangle_method_name(&dst_struct, "push_str"),
                        args: vec![out_ptr, p, l],
                        ret_ty: SsaTy::Void,
                    });
                }
                FmtSegment::Placeholder { arg, spec, .. } => {
                    let owned_named: Expr;
                    let arg_expr: &Expr = match arg {
                        FmtArgRef::NextPositional => {
                            let idx = pos_cursor;
                            pos_cursor += 1;
                            &extra_args
                                .get(idx)
                                .ok_or("`fmt` missing positional argument")?
                                .expr
                        }
                        FmtArgRef::PositionalIndex(idx) => {
                            &extra_args
                                .get(idx)
                                .ok_or("`fmt` positional index out of bounds")?
                                .expr
                        }
                        FmtArgRef::Named(var_name) => {
                            owned_named = Expr {
                                kind: ExprKind::Var(var_name),
                                span: tpl_span,
                            };
                            &owned_named
                        }
                    };

                    let raw_ty = self.infer_expr_ty(arg_expr);
                    let arg_ty = effective_fmt_arg_ty(arg_expr, raw_ty);
                    let dispatch = classify_fmt_dispatch(&arg_ty, spec, &self.checked.fns)?;

                    let mask_narrow_unsigned = |builder: &mut FnBuilder<'a>, v: ValId, ty: &Ty| -> ValId {
                        match ty {
                            Ty::I8 | Ty::U8 => {
                                let m = builder.const_i64(0xFF);
                                let d = builder.new_val();
                                builder.emit(SsaInst::BinOp {
                                    dst: d,
                                    op: SsaBinOp::BitAnd,
                                    lhs: v,
                                    rhs: m,
                                });
                                d
                            }
                            Ty::I16 | Ty::U16 => {
                                let m = builder.const_i64(0xFFFF);
                                let d = builder.new_val();
                                builder.emit(SsaInst::BinOp {
                                    dst: d,
                                    op: SsaBinOp::BitAnd,
                                    lhs: v,
                                    rhs: m,
                                });
                                d
                            }
                            Ty::I32 | Ty::U32 => {
                                let m = builder.const_i64(0xFFFF_FFFF);
                                let d = builder.new_val();
                                builder.emit(SsaInst::BinOp {
                                    dst: d,
                                    op: SsaBinOp::BitAnd,
                                    lhs: v,
                                    rhs: m,
                                });
                                d
                            }
                            _ => v,
                        }
                    };

                    match dispatch {
                        FmtDispatchKind::Slice { debug, width, align } => {
                            let (p, l) = self.lower_slice_expr(arg_expr)?;
                            if width == 0 {
                                let method = if debug { "push_quoted" } else { "push_str" };
                                self.emit(SsaInst::Call {
                                    dst: None,
                                    callee: flint_core::mangle_method_name(&dst_struct, method),
                                    args: vec![out_ptr, p, l],
                                    ret_ty: SsaTy::Void,
                                });
                            } else {
                                let wv = self.const_i64(width as u64);
                                let av = self.const_i64(align);
                                let method = if debug { "push_quoted_fmt" } else { "push_str_fmt" };
                                self.emit(SsaInst::Call {
                                    dst: None,
                                    callee: flint_core::mangle_method_name(&dst_struct, method),
                                    args: vec![out_ptr, p, l, wv, av],
                                    ret_ty: SsaTy::Void,
                                });
                            }
                        }
                        FmtDispatchKind::StrBufLike { debug, width, align, .. } => {
                            let as_slice_expr = Expr {
                                kind: ExprKind::MethodCall {
                                    receiver: Box::new(arg_expr.clone()),
                                    method: "as_slice".to_string(),
                                    type_args: Vec::new(),
                                    args: Vec::new(),
                                },
                                span: arg_expr.span,
                            };
                            let (p, l) = self.lower_slice_expr(&as_slice_expr)?;
                            if width == 0 {
                                let method = if debug { "push_quoted" } else { "push_str" };
                                self.emit(SsaInst::Call {
                                    dst: None,
                                    callee: flint_core::mangle_method_name(&dst_struct, method),
                                    args: vec![out_ptr, p, l],
                                    ret_ty: SsaTy::Void,
                                });
                            } else {
                                let wv = self.const_i64(width as u64);
                                let av = self.const_i64(align);
                                let method = if debug { "push_quoted_fmt" } else { "push_str_fmt" };
                                self.emit(SsaInst::Call {
                                    dst: None,
                                    callee: flint_core::mangle_method_name(&dst_struct, method),
                                    args: vec![out_ptr, p, l, wv, av],
                                    ret_ty: SsaTy::Void,
                                });
                            }
                        }
                        FmtDispatchKind::UnsignedDec { width, align } => {
                            let v = self
                                .lower_expr_scalar(arg_expr)?
                                .ok_or("`fmt` unsigned argument produced void")?;
                            let v = self.emit_int_norm(v, &arg_ty);
                            if width == 0 {
                                self.emit(SsaInst::Call {
                                    dst: None,
                                    callee: flint_core::mangle_method_name(&dst_struct, "push_u64"),
                                    args: vec![out_ptr, v],
                                    ret_ty: SsaTy::Void,
                                });
                            } else {
                                let base = self.const_i64(10);
                                let upper = self.const_i64(0);
                                let wv = self.const_i64(width as u64);
                                let av = self.const_i64(align);
                                self.emit(SsaInst::Call {
                                    dst: None,
                                    callee: flint_core::mangle_method_name(&dst_struct, "push_u64_fmt"),
                                    args: vec![out_ptr, v, base, upper, wv, av],
                                    ret_ty: SsaTy::Void,
                                });
                            }
                        }
                        FmtDispatchKind::SignedDec { width, align } => {
                            let v = self
                                .lower_expr_scalar(arg_expr)?
                                .ok_or("`fmt` signed argument produced void")?;
                            let v = self.emit_int_norm(v, &arg_ty);
                            if width == 0 {
                                self.emit(SsaInst::Call {
                                    dst: None,
                                    callee: flint_core::mangle_method_name(&dst_struct, "push_i64"),
                                    args: vec![out_ptr, v],
                                    ret_ty: SsaTy::Void,
                                });
                            } else {
                                let wv = self.const_i64(width as u64);
                                let av = self.const_i64(align);
                                self.emit(SsaInst::Call {
                                    dst: None,
                                    callee: flint_core::mangle_method_name(&dst_struct, "push_i64_fmt"),
                                    args: vec![out_ptr, v, wv, av],
                                    ret_ty: SsaTy::Void,
                                });
                            }
                        }
                        FmtDispatchKind::U128Dec => {
                            let (lo, hi) = self.lower_i128_expr(arg_expr, false)?;
                            self.emit(SsaInst::Call {
                                dst: None,
                                callee: flint_core::mangle_method_name(&dst_struct, "push_u128"),
                                args: vec![out_ptr, lo, hi],
                                ret_ty: SsaTy::Void,
                            });
                        }
                        FmtDispatchKind::I128Dec => {
                            let (lo, hi) = self.lower_i128_expr(arg_expr, true)?;
                            self.emit(SsaInst::Call {
                                dst: None,
                                callee: flint_core::mangle_method_name(&dst_struct, "push_i128"),
                                args: vec![out_ptr, lo, hi],
                                ret_ty: SsaTy::Void,
                            });
                        }
                        FmtDispatchKind::U128Hex { upper } => {
                            let (lo, hi) = self.lower_i128_expr(arg_expr, false)?;
                            let method = if upper {
                                "push_u128_hex_upper"
                            } else {
                                "push_u128_hex"
                            };
                            self.emit(SsaInst::Call {
                                dst: None,
                                callee: flint_core::mangle_method_name(&dst_struct, method),
                                args: vec![out_ptr, lo, hi],
                                ret_ty: SsaTy::Void,
                            });
                        }
                        FmtDispatchKind::Hex { upper, width, align } => {
                            let v = self
                                .lower_expr_scalar(arg_expr)?
                                .ok_or("`fmt` hex argument produced void")?;
                            let masked = mask_narrow_unsigned(self, v, &arg_ty);
                            if width == 0 {
                                let method = if upper { "push_hex_upper" } else { "push_hex" };
                                self.emit(SsaInst::Call {
                                    dst: None,
                                    callee: flint_core::mangle_method_name(&dst_struct, method),
                                    args: vec![out_ptr, masked],
                                    ret_ty: SsaTy::Void,
                                });
                            } else {
                                let base = self.const_i64(16);
                                let uv = self.const_i64(if upper { 1 } else { 0 });
                                let wv = self.const_i64(width as u64);
                                let av = self.const_i64(align);
                                self.emit(SsaInst::Call {
                                    dst: None,
                                    callee: flint_core::mangle_method_name(&dst_struct, "push_u64_fmt"),
                                    args: vec![out_ptr, masked, base, uv, wv, av],
                                    ret_ty: SsaTy::Void,
                                });
                            }
                        }
                        FmtDispatchKind::Binary { width, align } => {
                            let v = self
                                .lower_expr_scalar(arg_expr)?
                                .ok_or("`fmt` binary argument produced void")?;
                            let masked = mask_narrow_unsigned(self, v, &arg_ty);
                            if width == 0 {
                                self.emit(SsaInst::Call {
                                    dst: None,
                                    callee: flint_core::mangle_method_name(&dst_struct, "push_bin"),
                                    args: vec![out_ptr, masked],
                                    ret_ty: SsaTy::Void,
                                });
                            } else {
                                let base = self.const_i64(2);
                                let uv = self.const_i64(0);
                                let wv = self.const_i64(width as u64);
                                let av = self.const_i64(align);
                                self.emit(SsaInst::Call {
                                    dst: None,
                                    callee: flint_core::mangle_method_name(&dst_struct, "push_u64_fmt"),
                                    args: vec![out_ptr, masked, base, uv, wv, av],
                                    ret_ty: SsaTy::Void,
                                });
                            }
                        }
                        FmtDispatchKind::Float {
                            is_f32,
                            precision,
                            width,
                            align,
                        } => {
                            let v64 = if is_f32 {
                                let v32 = self
                                    .lower_expr_typed(arg_expr, Some(SsaTy::F32))?
                                    .ok_or("`fmt` f32 argument produced void")?;
                                let promoted = self.new_val();
                                self.emit(SsaInst::FCast {
                                    dst: promoted,
                                    kind: SsaFCastKind::F32ToF64,
                                    val: v32,
                                });
                                promoted
                            } else {
                                self.lower_expr_typed(arg_expr, Some(SsaTy::F64))?
                                    .ok_or("`fmt` f64 argument produced void")?
                            };
                            match (precision, width) {
                                (None, 0) => {
                                    self.emit(SsaInst::Call {
                                        dst: None,
                                        callee: flint_core::mangle_method_name(&dst_struct, "push_f64"),
                                        args: vec![out_ptr, v64],
                                        ret_ty: SsaTy::Void,
                                    });
                                }
                                (Some(p), 0) => {
                                    let pv = self.const_i64(p as u64);
                                    self.emit(SsaInst::Call {
                                        dst: None,
                                        callee: flint_core::mangle_method_name(&dst_struct, "push_f64_fixed"),
                                        args: vec![out_ptr, v64, pv],
                                        ret_ty: SsaTy::Void,
                                    });
                                }
                                (prec_opt, w) => {
                                    let has_p = self.const_i64(if prec_opt.is_some() { 1 } else { 0 });
                                    let pv = self.const_i64(prec_opt.unwrap_or(0) as u64);
                                    let wv = self.const_i64(w as u64);
                                    let av = self.const_i64(align);
                                    self.emit(SsaInst::Call {
                                        dst: None,
                                        callee: flint_core::mangle_method_name(&dst_struct, "push_f64_fmt"),
                                        args: vec![out_ptr, v64, has_p, pv, wv, av],
                                        ret_ty: SsaTy::Void,
                                    });
                                }
                            }
                        }
                        FmtDispatchKind::Bool { width, align } => {
                            let v = self
                                .lower_expr_scalar(arg_expr)?
                                .ok_or("`fmt` bool argument produced void")?;
                            if width == 0 {
                                self.emit(SsaInst::Call {
                                    dst: None,
                                    callee: flint_core::mangle_method_name(&dst_struct, "push_bool"),
                                    args: vec![out_ptr, v],
                                    ret_ty: SsaTy::Void,
                                });
                            } else {
                                let wv = self.const_i64(width as u64);
                                let av = self.const_i64(align);
                                self.emit(SsaInst::Call {
                                    dst: None,
                                    callee: flint_core::mangle_method_name(&dst_struct, "push_bool_fmt"),
                                    args: vec![out_ptr, v, wv, av],
                                    ret_ty: SsaTy::Void,
                                });
                            }
                        }
                    }
                }
            }
        }

        if need_trailing_nl {
            let nl = self.const_i64(b'\n' as u64);
            self.emit(SsaInst::Call {
                dst: None,
                callee: flint_core::mangle_method_name(&dst_struct, "push_byte"),
                args: vec![out_ptr, nl],
                ret_ty: SsaTy::Void,
            });
        }

        Ok(())
    }
}
