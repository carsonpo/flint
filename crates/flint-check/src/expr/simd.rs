//! SIMD vector constructor, load, and method checking.

use super::method::MethodCallCtx;
use crate::*;

impl<'a> Checker<'a> {
    pub(super) fn check_simd_call(
        &mut self,
        callee: &str,
        args: &[CallArg],
        span: Span,
        env: &mut Env,
    ) -> Option<Ty> {
        match callee {
            "u8x16::splat" => {
                for a in args {
                    let _ = self.check_expr(&a.expr, env);
                }
                Some(Ty::U8x16)
            }
            "u8x16::load" => {
                if args.len() != 2 {
                    self.diags.push(Diag::error("F201", span, "`u8x16::load` expects 2 arguments (slice, index)"));
                    return Some(Ty::U8x16);
                }
                let t0 = self.check_expr(&args[0].expr, env);
                let t1 = self.check_expr(&args[1].expr, env);
                if !t0.is_error() && !t1.is_error() {
                    self.check_slice_index_bounds(&args[0].expr, &args[1].expr, 16, span, env);
                }
                Some(Ty::U8x16)
            }
            "u8x16::swizzle" => {
                if args.len() != 2 {
                    self.diags.push(Diag::error("F201", span, "`u8x16::swizzle` expects 2 arguments (v, idx)"));
                } else {
                    let t0 = self.check_expr(&args[0].expr, env);
                    let t1 = self.check_expr(&args[1].expr, env);
                    if !t0.is_error() && t0 != Ty::U8x16 {
                        self.diags.push(Diag::error("F201", args[0].expr.span, format!("`u8x16::swizzle` expects `u8x16`, got `{t0}`")));
                    }
                    if !t1.is_error() && t1 != Ty::U8x16 {
                        self.diags.push(Diag::error("F201", args[1].expr.span, format!("`u8x16::swizzle` expects `u8x16` index, got `{t1}`")));
                    }
                }
                Some(Ty::U8x16)
            }
            "u8x16::alignr" => {
                if args.len() != 3 {
                    self.diags.push(Diag::error("F201", span, "`u8x16::alignr` expects 3 arguments (hi, lo, imm)"));
                } else {
                    let t0 = self.check_expr(&args[0].expr, env);
                    let t1 = self.check_expr(&args[1].expr, env);
                    let _ = self.check_expr(&args[2].expr, env);
                    if !t0.is_error() && t0 != Ty::U8x16 {
                        self.diags.push(Diag::error("F201", args[0].expr.span, format!("`u8x16::alignr` expects `u8x16`, got `{t0}`")));
                    }
                    if !t1.is_error() && t1 != Ty::U8x16 {
                        self.diags.push(Diag::error("F201", args[1].expr.span, format!("`u8x16::alignr` expects `u8x16`, got `{t1}`")));
                    }
                    match &args[2].expr.kind {
                        ExprKind::Int(v) if *v <= 16 => {}
                        _ => self.diags.push(Diag::error("F201", args[2].expr.span, "`u8x16::alignr` immediate must be an integer constant in `0..=16`")),
                    }
                }
                Some(Ty::U8x16)
            }
            "i16x8::splat" => {
                for a in args {
                    let _ = self.check_expr(&a.expr, env);
                }
                Some(Ty::I16x8)
            }
            "i16x8::load" => {
                if args.len() != 2 {
                    self.diags.push(Diag::error("F201", span, "`i16x8::load` expects 2 arguments (slice, index)"));
                    return Some(Ty::I16x8);
                }
                let t0 = self.check_expr(&args[0].expr, env);
                let t1 = self.check_expr(&args[1].expr, env);
                if !t0.is_error() && !t1.is_error() {
                    self.check_slice_index_bounds(&args[0].expr, &args[1].expr, 8, span, env);
                }
                Some(Ty::I16x8)
            }
            "u8x32::splat" => {
                for a in args { let _ = self.check_expr(&a.expr, env); }
                Some(Ty::U8x32)
            }
            "u8x32::load" => {
                if args.len() == 2 {
                    let t0 = self.check_expr(&args[0].expr, env);
                    let t1 = self.check_expr(&args[1].expr, env);
                    if !t0.is_error() && !t1.is_error() {
                        self.check_slice_index_bounds(&args[0].expr, &args[1].expr, 32, span, env);
                    }
                }
                Some(Ty::U8x32)
            }
            "u8x64::splat" => {
                for a in args { let _ = self.check_expr(&a.expr, env); }
                Some(Ty::U8x64)
            }
            "u8x64::load" => {
                if args.len() == 2 {
                    let t0 = self.check_expr(&args[0].expr, env);
                    let t1 = self.check_expr(&args[1].expr, env);
                    if !t0.is_error() && !t1.is_error() {
                        self.check_slice_index_bounds(&args[0].expr, &args[1].expr, 64, span, env);
                    }
                }
                Some(Ty::U8x64)
            }
            "f32x4::splat" => {
                for a in args { let _ = self.check_expr(&a.expr, env); }
                Some(Ty::F32x4)
            }
            "f32x4::load" => {
                if args.len() == 2 {
                    let t0 = self.check_expr(&args[0].expr, env);
                    let t1 = self.check_expr(&args[1].expr, env);
                    if !t0.is_error() && !t1.is_error() {
                        self.check_slice_index_bounds(&args[0].expr, &args[1].expr, 4, span, env);
                    }
                }
                Some(Ty::F32x4)
            }
            "f32x8::splat" => {
                for a in args { let _ = self.check_expr(&a.expr, env); }
                Some(Ty::F32x8)
            }
            "f32x8::load" => {
                if args.len() == 2 {
                    let t0 = self.check_expr(&args[0].expr, env);
                    let t1 = self.check_expr(&args[1].expr, env);
                    if !t0.is_error() && !t1.is_error() {
                        self.check_slice_index_bounds(&args[0].expr, &args[1].expr, 8, span, env);
                    }
                }
                Some(Ty::F32x8)
            }
            "f32x16::splat" => {
                for a in args { let _ = self.check_expr(&a.expr, env); }
                Some(Ty::F32x16)
            }
            "f32x16::load" => {
                if args.len() == 2 {
                    let t0 = self.check_expr(&args[0].expr, env);
                    let t1 = self.check_expr(&args[1].expr, env);
                    if !t0.is_error() && !t1.is_error() {
                        self.check_slice_index_bounds(&args[0].expr, &args[1].expr, 16, span, env);
                    }
                }
                Some(Ty::F32x16)
            }
            "f64x4::splat" => {
                for a in args { let _ = self.check_expr(&a.expr, env); }
                Some(Ty::F64x4)
            }
            "f64x4::load" => {
                if args.len() == 2 {
                    let t0 = self.check_expr(&args[0].expr, env);
                    let t1 = self.check_expr(&args[1].expr, env);
                    if !t0.is_error() && !t1.is_error() {
                        self.check_slice_index_bounds(&args[0].expr, &args[1].expr, 4, span, env);
                    }
                }
                Some(Ty::F64x4)
            }
            "f64x8::splat" => {
                for a in args { let _ = self.check_expr(&a.expr, env); }
                Some(Ty::F64x8)
            }
            "u8xN::lanes" | "f32xN::lanes" | "f64xN::lanes" => {
                Some(Ty::Usize)
            }
            "u8xN::splat" => {
                for a in args { let _ = self.check_expr(&a.expr, env); }
                Some(match self.target.simd {
                    SimdWidth::W128 => Ty::U8x16,
                    SimdWidth::W256 => Ty::U8x32,
                    SimdWidth::W512 => Ty::U8x64,
                })
            }
            "u8xN::load" => {
                let w = self.target.u8_lanes() as u64;
                if args.len() == 2 {
                    let t0 = self.check_expr(&args[0].expr, env);
                    let t1 = self.check_expr(&args[1].expr, env);
                    if !t0.is_error() && !t1.is_error() {
                        self.check_slice_index_bounds(&args[0].expr, &args[1].expr, w, span, env);
                    }
                }
                Some(match self.target.simd {
                    SimdWidth::W128 => Ty::U8x16,
                    SimdWidth::W256 => Ty::U8x32,
                    SimdWidth::W512 => Ty::U8x64,
                })
            }
            "f32xN::splat" => {
                for a in args { let _ = self.check_expr(&a.expr, env); }
                Some(match self.target.simd {
                    SimdWidth::W128 => Ty::F32x4,
                    SimdWidth::W256 => Ty::F32x8,
                    SimdWidth::W512 => Ty::F32x16,
                })
            }
            "f32xN::load" => {
                let w = self.target.f32_lanes() as u64;
                if args.len() == 2 {
                    let t0 = self.check_expr(&args[0].expr, env);
                    let t1 = self.check_expr(&args[1].expr, env);
                    if !t0.is_error() && !t1.is_error() {
                        self.check_slice_index_bounds(&args[0].expr, &args[1].expr, w, span, env);
                    }
                }
                Some(match self.target.simd {
                    SimdWidth::W128 => Ty::F32x4,
                    SimdWidth::W256 => Ty::F32x8,
                    SimdWidth::W512 => Ty::F32x16,
                })
            }
            "f64x2::splat" => {
                for a in args { let _ = self.check_expr(&a.expr, env); }
                Some(Ty::F64x2)
            }
            "f64x2::load" => {
                if args.len() == 2 {
                    let t0 = self.check_expr(&args[0].expr, env);
                    let t1 = self.check_expr(&args[1].expr, env);
                    if !t0.is_error() && !t1.is_error() {
                        self.check_slice_index_bounds(&args[0].expr, &args[1].expr, 2, span, env);
                    }
                }
                Some(Ty::F64x2)
            }
            "f64xN::splat" => {
                for a in args { let _ = self.check_expr(&a.expr, env); }
                Some(match self.target.simd {
                    SimdWidth::W128 => Ty::F64x2,
                    SimdWidth::W256 => Ty::F64x4,
                    SimdWidth::W512 => Ty::F64x8,
                })
            }
            "f64xN::load" => {
                let w = self.target.f64_lanes() as u64;
                if args.len() == 2 {
                    let t0 = self.check_expr(&args[0].expr, env);
                    let t1 = self.check_expr(&args[1].expr, env);
                    if !t0.is_error() && !t1.is_error() {
                        self.check_slice_index_bounds(&args[0].expr, &args[1].expr, w, span, env);
                    }
                }
                Some(match self.target.simd {
                    SimdWidth::W128 => Ty::F64x2,
                    SimdWidth::W256 => Ty::F64x4,
                    SimdWidth::W512 => Ty::F64x8,
                })
            }
            "f64x8::load" => {
                if args.len() == 2 {
                    let t0 = self.check_expr(&args[0].expr, env);
                    let t1 = self.check_expr(&args[1].expr, env);
                    if !t0.is_error() && !t1.is_error() {
                        self.check_slice_index_bounds(&args[0].expr, &args[1].expr, 8, span, env);
                    }
                }
                Some(Ty::F64x8)
            }
            _ => None,
        }
    }

    pub(super) fn check_simd_method(
        &mut self,
        rty: &Ty,
        call: &MethodCallCtx<'_>,
        env: &mut Env,
    ) -> Option<Ty> {
        let MethodCallCtx { method, args, arg_tys, span, .. } = *call;
        let any_arg_err = arg_tys.iter().any(Ty::is_error);
        let ty = match (rty, method) {
            (Ty::U8x16, "eq") => Ty::U8x16Mask,
            (Ty::U8x16, "add" | "sub" | "avg" | "or" | "and" | "xor") => Ty::U8x16,
            (Ty::U8x16, "swizzle") => {
                if args.len() != 1 {
                    self.diags.push(Diag::error(
                        "F201",
                        span,
                        "`u8x16.swizzle` expects 1 argument (`idx: u8x16`)",
                    ));
                } else if !any_arg_err && arg_tys[0] != Ty::U8x16 {
                    self.diags.push(Diag::error(
                        "F201",
                        args[0].expr.span,
                        format!("`u8x16.swizzle` expects `u8x16`, got `{}`", arg_tys[0]),
                    ));
                }
                Ty::U8x16
            }
            (Ty::U8x16, "alignr") => {
                if args.len() != 2 {
                    self.diags.push(Diag::error(
                        "F201",
                        span,
                        "`u8x16.alignr` expects 2 arguments (`other: u8x16, imm: u8`)",
                    ));
                } else if !any_arg_err {
                    if arg_tys[0] != Ty::U8x16 {
                        self.diags.push(Diag::error(
                            "F201",
                            args[0].expr.span,
                            format!("`u8x16.alignr` first argument must be `u8x16`, got `{}`", arg_tys[0]),
                        ));
                    }
                    match &args[1].expr.kind {
                        ExprKind::Int(v) if *v <= 16 => {}
                        _ => {
                            self.diags.push(Diag::error(
                                "F201",
                                args[1].expr.span,
                                "`u8x16.alignr` immediate must be an integer constant in `0..=16`",
                            ));
                        }
                    }
                }
                Ty::U8x16
            }
            (Ty::U8x16, "count_eq") => Ty::Usize,
            (Ty::U8x16, "eq_mask" | "movemask") => Ty::U64,
            (Ty::U8x16, "any_nonzero") => Ty::Bool,
            (Ty::U8x16, "store") => {
                if args.len() == 2 && !any_arg_err {
                    self.check_buf_mut_and_alloc(&args[0].expr, "store", false, span, env);
                    self.check_slice_index_bounds(&args[0].expr, &args[1].expr, 16, span, env);
                }
                Ty::Void
            }
            (Ty::I16x8, "add" | "sub" | "mul") => {
                if args.len() != 1 {
                    self.diags.push(Diag::error(
                        "F201",
                        span,
                        format!("`i16x8.{method}` expects 1 argument (`i16x8`)"),
                    ));
                } else if !any_arg_err && arg_tys[0] != Ty::I16x8 {
                    self.diags.push(Diag::error(
                        "F201",
                        args[0].expr.span,
                        format!("`i16x8.{method}` expects `i16x8`, got `{}`", arg_tys[0]),
                    ));
                }
                Ty::I16x8
            }
            (Ty::I16x8, "shr_s") => {
                if args.len() != 1 {
                    self.diags.push(Diag::error(
                        "F201",
                        span,
                        "`i16x8.shr_s` expects 1 shift-amount argument",
                    ));
                } else if !any_arg_err && !arg_tys[0].is_int() {
                    self.diags.push(Diag::error(
                        "F201",
                        args[0].expr.span,
                        format!("`i16x8.shr_s` expects an integer shift amount, got `{}`", arg_tys[0]),
                    ));
                }
                Ty::I16x8
            }
            (Ty::I16x8, "pack_u8_sat") => {
                if args.len() != 1 {
                    self.diags.push(Diag::error(
                        "F201",
                        span,
                        "`i16x8.pack_u8_sat` expects 1 argument (`other: i16x8`)",
                    ));
                } else if !any_arg_err && arg_tys[0] != Ty::I16x8 {
                    self.diags.push(Diag::error(
                        "F201",
                        args[0].expr.span,
                        format!("`i16x8.pack_u8_sat` expects `i16x8`, got `{}`", arg_tys[0]),
                    ));
                }
                Ty::U8x16
            }
            (Ty::I16x8, "store") => {
                if args.len() == 2 && !any_arg_err {
                    self.check_buf_mut_and_alloc(&args[0].expr, "store", false, span, env);
                    self.check_slice_index_bounds(&args[0].expr, &args[1].expr, 8, span, env);
                }
                Ty::Void
            }
            (Ty::U8x16Mask, "count") | (Ty::U8x16Mask, "popcount") => Ty::Usize,
            (Ty::U8x32, "add" | "sub" | "avg" | "or" | "and" | "xor") => Ty::U8x32,
            (Ty::U8x32, "count_eq") => Ty::Usize,
            (Ty::U8x32, "eq_mask" | "movemask") => Ty::U64,
            (Ty::U8x32, "any_nonzero") => Ty::Bool,
            (Ty::U8x32, "store") => {
                if args.len() == 2 && !any_arg_err {
                    self.check_buf_mut_and_alloc(&args[0].expr, "store", false, span, env);
                    self.check_slice_index_bounds(&args[0].expr, &args[1].expr, 32, span, env);
                }
                Ty::Void
            }
            (Ty::U8x64, "add" | "sub" | "avg" | "or" | "and" | "xor") => Ty::U8x64,
            (Ty::U8x64, "count_eq") => Ty::Usize,
            (Ty::U8x64, "eq_mask" | "movemask") => Ty::U64,
            (Ty::U8x64, "any_nonzero") => Ty::Bool,
            (Ty::U8x64, "store") => {
                if args.len() == 2 && !any_arg_err {
                    self.check_buf_mut_and_alloc(&args[0].expr, "store", false, span, env);
                    self.check_slice_index_bounds(&args[0].expr, &args[1].expr, 64, span, env);
                }
                Ty::Void
            }
            (Ty::F32x4, "add" | "sub" | "mul" | "div" | "min" | "max" | "fma") => Ty::F32x4,
            (Ty::F32x4, "hsum") => Ty::F32,
            (Ty::F32x4, "store") => {
                if args.len() == 2 && !any_arg_err {
                    self.check_slice_index_bounds(&args[0].expr, &args[1].expr, 4, span, env);
                }
                Ty::Void
            }
            (Ty::F32x8, "add" | "sub" | "mul" | "div" | "min" | "max" | "fma") => Ty::F32x8,
            (Ty::F32x8, "hsum") => Ty::F32,
            (Ty::F32x8, "store") => {
                if args.len() == 2 && !any_arg_err {
                    self.check_slice_index_bounds(&args[0].expr, &args[1].expr, 8, span, env);
                }
                Ty::Void
            }
            (Ty::F32x16, "add" | "sub" | "mul" | "div" | "min" | "max" | "fma") => Ty::F32x16,
            (Ty::F32x16, "hsum") => Ty::F32,
            (Ty::F32x16, "store") => {
                if args.len() == 2 && !any_arg_err {
                    self.check_slice_index_bounds(&args[0].expr, &args[1].expr, 16, span, env);
                }
                Ty::Void
            }
            (Ty::F64x2, "add" | "sub" | "mul" | "div" | "min" | "max" | "fma") => Ty::F64x2,
            (Ty::F64x2, "hsum") => Ty::F64,
            (Ty::F64x2, "store") => {
                if args.len() == 2 && !any_arg_err {
                    self.check_slice_index_bounds(&args[0].expr, &args[1].expr, 2, span, env);
                }
                Ty::Void
            }
            (Ty::F64x4, "add" | "sub" | "mul" | "div" | "min" | "max" | "fma") => Ty::F64x4,
            (Ty::F64x4, "hsum") => Ty::F64,
            (Ty::F64x4, "store") => {
                if args.len() == 2 && !any_arg_err {
                    self.check_slice_index_bounds(&args[0].expr, &args[1].expr, 4, span, env);
                }
                Ty::Void
            }
            (Ty::F64x8, "add" | "sub" | "mul" | "div" | "min" | "max" | "fma") => Ty::F64x8,
            (Ty::F64x8, "hsum") => Ty::F64,
            (Ty::F64x8, "store") => {
                if args.len() == 2 && !any_arg_err {
                    self.check_slice_index_bounds(&args[0].expr, &args[1].expr, 8, span, env);
                }
                Ty::Void
            }
            _ => return None,
        };
        Some(ty)
    }
}
