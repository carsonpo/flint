//! Effect namespace builtins, scalar/math/hash/memory intrinsic calls, and suggestion tables.

use crate::*;

pub(super) const BUILTIN_FN_NAMES: &[&str] = &[
    "min",
    "max",
    "select",
    "trailing_zeros",
    "sqrt",
    "abs",
    "floor",
    "ceil",
    "round",
    "trunc",
    "fma",
    "fmt",
    "fmt_ln",
    "consume",
    "eq",
    "cmp_ord",
    "fast_hash_of",
    "hash_of",
    "sip_hash_of",
    "size_of",
    "Box::new",
    "f32_to_bits",
    "f32_from_bits",
    "f64_to_bits",
    "f64_from_bits",
    "AtomicU32::new",
    "AtomicU64::new",
    "AtomicBool::new",
    "BufU8::new",
    "BufU8::with_cap",
    "BufU8::zeros",
    "BufU32::new",
    "BufU32::with_cap",
    "BufU32::zeros",
    "BufU64::new",
    "BufU64::with_cap",
    "BufU64::zeros",
    "BufF32::new",
    "BufF32::with_cap",
    "BufF32::zeros",
    "BufF64::new",
    "BufF64::with_cap",
    "BufF64::zeros",
    "u8x16::splat",
    "u8x16::load",
    "u8x16::swizzle",
    "u8x16::alignr",
    "i16x8::splat",
    "i16x8::load",
    "u8x32::splat",
    "u8x32::load",
    "u8x64::splat",
    "u8x64::load",
    "u8xN::splat",
    "u8xN::load",
    "u8xN::lanes",
    "f32x4::splat",
    "f32x4::load",
    "f32x8::splat",
    "f32x8::load",
    "f32x16::splat",
    "f32x16::load",
    "f32xN::splat",
    "f32xN::load",
    "f32xN::lanes",
    "f64x2::splat",
    "f64x2::load",
    "f64x4::splat",
    "f64x4::load",
    "f64x8::splat",
    "f64x8::load",
    "f64xN::splat",
    "f64xN::load",
    "f64xN::lanes",
];

fn effect_ns_methods(ns: &str) -> &'static [&'static str] {
    match ns {
        "Fs" => &["mmap", "print_u64", "print_f64", "print_str"],
        "Args" => &["file_path", "threads"],
        "Clock" => &["now_ns"],
        "Cuda" => &["init", "load_cubin"],
        "Net" => &["serve_http"],
        "Os" => &["is_macos", "is_linux", "is_windows"],
        "Target" => &["is_x86_64", "is_arm64", "is_wasm32", "simd_bits"],
        "Cpu" => &["has_avx2", "has_avx512"],
        "Ffi" => &[
            "dlopen",
            "dlsym",
            "dlclose",
            "call0",
            "call1",
            "call2",
            "call3",
            "call4",
            "call5",
            "call6",
            "call1_f64",
            "call2_f64",
            "buf_ptr",
            "slice_ptr",
            "fn_ptr",
            "read_u8",
            "read_i8",
            "read_u16",
            "read_i16",
            "read_u32",
            "read_i32",
            "read_u64",
            "read_i64",
            "read_f32",
            "read_f64",
            "write_u8",
            "write_i8",
            "write_u16",
            "write_i16",
            "write_u32",
            "write_i32",
            "write_u64",
            "write_i64",
            "write_f32",
            "write_f64",
        ],
        _ => &[],
    }
}

impl<'a> Checker<'a> {
    pub(crate) fn check_effect_builtin(
        &mut self,
        ns: &str,
        method: &str,
        args: &[CallArg],
        span: Span,
        env: &mut Env,
    ) -> Ty {
        for (idx, a) in args.iter().enumerate() {
            // `Net.serve_http(port, cuda, cubin_ok, handler_fn)` dispatches directly to
            // `handler_fn` (not via C function-pointer ABI), so exempt its handler argument
            // from the non-`extern "C"` function-pointer check while still requiring it to exist.
            if ns == "Net" && method == "serve_http" && idx == 3 {
                if let ExprKind::Var(fn_name) = &a.expr.kind {
                    if !env.vars.contains_key(fn_name) && self.fns.contains_key(fn_name) {
                        continue;
                    }
                }
            }
            let _ = self.check_expr(&a.expr, env);
        }
        let req_eff = match (ns, method) {
            ("Fs", _) => "Fs",
            ("Args", _) => "Env",
            ("Clock", _) => "Clock",
            ("Net", _) => "Net",
            ("Cuda", _) => "Cuda",
            ("Os", _) => "",
            ("Ffi", "buf_ptr" | "slice_ptr") => {
                if !env.effects.contains("Ffi")
                    && !env.effects.contains("Net")
                    && !env.effects.contains("Thread")
                {
                    self.emit_missing_effect(span, &format!("`Ffi.{method}`"), "Ffi");
                }
                ""
            }
            ("Ffi", _) => "Ffi",
            _ => "",
        };
        if !req_eff.is_empty() && !env.effects.contains(req_eff) {
            self.emit_missing_effect(span, &format!("`{ns}.{method}`"), req_eff);
        }
        match (ns, method) {
            ("Fs", "mmap") => Ty::SliceU8,
            ("Fs", "print_u64") | ("Fs", "print_f64") | ("Fs", "print_str") => Ty::Void,
            ("Args", "file_path") => Ty::Str,
            ("Args", "threads") => Ty::RefinedUsize { lo: 1, hi: 64 },
            ("Clock", "now_ns") => Ty::U64,
            ("Cuda", "init") | ("Cuda", "load_cubin") => Ty::U64,
            ("Net", "serve_http") => Ty::Void,
            ("Os", "is_macos") | ("Os", "is_linux") | ("Os", "is_windows") => Ty::Bool,
            ("Target", "is_x86_64") | ("Target", "is_arm64") | ("Target", "is_wasm32") => Ty::Bool,
            ("Target", "simd_bits") => Ty::Usize,
            ("Cpu", "has_avx2") | ("Cpu", "has_avx512") => Ty::Bool,
            ("Ffi", "dlopen") | ("Ffi", "dlsym") => Ty::U64,
            ("Ffi", "dlclose") => Ty::I64,
            ("Ffi", "call0" | "call1" | "call2" | "call3" | "call4" | "call5" | "call6") => Ty::U64,
            ("Ffi", "call1_f64" | "call2_f64") => Ty::F64,
            ("Ffi", "buf_ptr" | "slice_ptr" | "fn_ptr") => Ty::U64,
            ("Ffi", "read_u8") => Ty::U8,
            ("Ffi", "read_i8") => Ty::I8,
            ("Ffi", "read_u16") => Ty::U16,
            ("Ffi", "read_i16") => Ty::I16,
            ("Ffi", "read_u32") => Ty::U32,
            ("Ffi", "read_i32") => Ty::I32,
            ("Ffi", "read_u64") => Ty::U64,
            ("Ffi", "read_i64") => Ty::I64,
            ("Ffi", "read_f32") => Ty::F32,
            ("Ffi", "read_f64") => Ty::F64,
            (
                "Ffi",
                "write_u8"
                | "write_i8"
                | "write_u16"
                | "write_i16"
                | "write_u32"
                | "write_i32"
                | "write_u64"
                | "write_i64"
                | "write_f32"
                | "write_f64",
            ) => Ty::Void,
            _ => {
                let avail = effect_ns_methods(ns);
                let mut d = Diag::error("F202", span, format!("unknown builtin `{ns}.{method}`"));
                if !avail.is_empty() {
                    let suggs = did_you_mean(method, avail.iter().copied());
                    if let Some(h) = format_did_you_mean(&suggs) {
                        d = d.with_help(h);
                    }
                    d = d.with_note(format!("available `{ns}` methods: {}", avail.join(", ")));
                }
                self.diags.push(d);
                Ty::Error
            }
        }
    }


    pub(super) fn check_builtin_call(
        &mut self,
        callee: &str,
        type_args: &[TypeExpr],
        args: &[CallArg],
        span: Span,
        env: &mut Env,
    ) -> Option<Ty> {
        if let Some(ty) = self.check_simd_call(callee, args, span, env) {
            return Some(ty);
        }
        if let Some(ty) = self.check_container_ctor(callee, type_args, args, span, env) {
            return Some(ty);
        }
        match callee {
            "AtomicU32::new" => {
                if !env.effects.contains("Alloc") {
                    self.emit_missing_effect(span, "`AtomicU32::new`", "Alloc");
                }
                if args.len() != 1 {
                    self.diags.push(Diag::error("F201", span, "`AtomicU32::new` expects 1 argument"));
                } else {
                    let t = self.check_expr(&args[0].expr, env);
                    if !t.is_error() && !types_compat(&t, &Ty::U32) {
                        self.diags.push(Diag::error("F201", args[0].expr.span, format!("`AtomicU32::new` expects `u32`, got `{t}`")));
                    }
                }
                Some(Ty::AtomicU32)
            }
            "AtomicU64::new" => {
                if !env.effects.contains("Alloc") {
                    self.emit_missing_effect(span, "`AtomicU64::new`", "Alloc");
                }
                if args.len() != 1 {
                    self.diags.push(Diag::error("F201", span, "`AtomicU64::new` expects 1 argument"));
                } else {
                    let t = self.check_expr(&args[0].expr, env);
                    if !t.is_error() && !types_compat(&t, &Ty::U64) {
                        self.diags.push(Diag::error("F201", args[0].expr.span, format!("`AtomicU64::new` expects `u64`, got `{t}`")));
                    }
                }
                Some(Ty::AtomicU64)
            }
            "AtomicBool::new" => {
                if !env.effects.contains("Alloc") {
                    self.emit_missing_effect(span, "`AtomicBool::new`", "Alloc");
                }
                if args.len() != 1 {
                    self.diags.push(Diag::error("F201", span, "`AtomicBool::new` expects 1 argument"));
                } else {
                    let t = self.check_expr(&args[0].expr, env);
                    if !t.is_error() && !types_compat(&t, &Ty::Bool) {
                        self.diags.push(Diag::error("F201", args[0].expr.span, format!("`AtomicBool::new` expects `bool`, got `{t}`")));
                    }
                }
                Some(Ty::AtomicBool)
            }
            "trailing_zeros" => {
                if args.len() != 1 {
                    self.diags.push(Diag::error("F201", span, "`trailing_zeros(x)` expects 1 argument"));
                } else {
                    let t = self.check_expr(&args[0].expr, env);
                    if !t.is_error() && !t.is_int() {
                        self.diags.push(Diag::error(
                            "F201",
                            args[0].expr.span,
                            format!("`trailing_zeros` expects an integer argument, got `{t}`"),
                        ));
                    }
                }
                Some(Ty::Usize)
            }
            "size_of" => {
                let [te] = type_args else {
                    let d = Diag::error("F201", span, "`size_of` takes 1 type and no values");
                    self.diags.push(d.with_help("write `size_of::<T>()`"));
                    return Some(Ty::Error);
                };
                if !args.is_empty() {
                    let d = Diag::error("F201", span, "`size_of` takes 1 type and no values");
                    self.diags.push(d.with_help("write `size_of::<T>()`"));
                }
                match resolve_ty(te, self.structs, self.enums, self.target) {
                    None => {
                        let msg = format!("unknown type `{}`", format_type_expr(te));
                        self.diags.push(Diag::error("F201", span, msg));
                    }
                    Some(
                        ty @ (Ty::Void | Ty::U8x16 | Ty::U8x32 | Ty::U8x64 | Ty::U8x16Mask | Ty::I16x8
                        | Ty::F32x4 | Ty::F32x8 | Ty::F32x16 | Ty::F64x2 | Ty::F64x4 | Ty::F64x8),
                    ) => {
                        let msg = format!("`{ty}` is not a type for memory");
                        self.diags.push(Diag::error("F201", span, msg));
                    }
                    Some(_) => {}
                }
                Some(Ty::Usize)
            }
            "fmt" | "fmt_ln" => Some(self.check_fmt_call(callee, args, span, env)),
            "consume" => {
                if args.len() != 1 || args[0].mode != ArgMode::Move {
                    self.diags.push(Diag::error(
                        "F222",
                        span,
                        "`consume` expects a single `move <linear_var>` argument",
                    ));
                }
                Some(Ty::Void)
            }
            "eq" => {
                if args.len() != 2 {
                    self.diags.push(Diag::error("F201", span, "`eq(a, b)` expects 2 arguments"));
                    return Some(Ty::Bool);
                }
                let ta = self.check_expr(&args[0].expr, env);
                let tb = self.check_expr(&args[1].expr, env);
                if !ta.is_error() && !tb.is_error() && !types_compat(&ta, &tb) {
                    self.diags.push(Diag::error(
                        "F201",
                        span,
                        format!("`eq(a, b)` requires compatible types, got `{ta}` and `{tb}`"),
                    ));
                }
                Some(Ty::Bool)
            }
            "cmp_ord" => {
                if args.len() != 2 {
                    self.diags.push(Diag::error("F201", span, "`cmp_ord(a, b)` expects 2 arguments"));
                    return Some(Ty::I32);
                }
                let ta = self.check_expr(&args[0].expr, env);
                let tb = self.check_expr(&args[1].expr, env);
                if !ta.is_error() && !tb.is_error() && !types_compat(&ta, &tb) {
                    self.diags.push(Diag::error(
                        "F201",
                        span,
                        format!("`cmp_ord(a, b)` requires compatible types, got `{ta}` and `{tb}`"),
                    ));
                }
                Some(Ty::I32)
            }
            "fast_hash_of" | "hash_of" => {
                if args.len() != 1 {
                    self.diags.push(Diag::error("F201", span, format!("`{callee}(x)` expects 1 argument")));
                } else {
                    let _ = self.check_expr(&args[0].expr, env);
                }
                Some(Ty::U64)
            }
            "sip_hash_of" => {
                if args.len() != 3 {
                    self.diags.push(Diag::error("F201", span, "`sip_hash_of(x, k0, k1)` expects 3 arguments"));
                } else {
                    let _ = self.check_expr(&args[0].expr, env);
                    let k0 = self.check_expr(&args[1].expr, env);
                    let k1 = self.check_expr(&args[2].expr, env);
                    if !k0.is_error() && !k0.is_int() {
                        self.diags.push(Diag::error("F201", args[1].expr.span, format!("`sip_hash_of` key `k0` must be `u64`, got `{k0}`")));
                    }
                    if !k1.is_error() && !k1.is_int() {
                        self.diags.push(Diag::error("F201", args[2].expr.span, format!("`sip_hash_of` key `k1` must be `u64`, got `{k1}`")));
                    }
                }
                Some(Ty::U64)
            }
            "wrapping_add" | "wrapping_sub" | "wrapping_mul" | "saturating_add" | "saturating_sub" => {
                if args.len() != 2 {
                    self.diags.push(Diag::error(
                        "F201",
                        span,
                        format!("`{callee}` expects 2 integer arguments"),
                    ));
                    return Some(Ty::U64);
                }
                let ta = self.check_expr(&args[0].expr, env);
                let tb = self.check_expr(&args[1].expr, env);
                if !ta.is_int() || !tb.is_int() {
                    self.diags.push(Diag::error(
                        "F201",
                        span,
                        format!("`{callee}` expects integer operands, got `{ta:?}` and `{tb:?}`"),
                    ));
                    return Some(Ty::U64);
                }
                Some(if !matches!(ta, Ty::RefinedUsize { .. } | Ty::IntLit128(_)) {
                    ta
                } else if !matches!(tb, Ty::RefinedUsize { .. } | Ty::IntLit128(_)) {
                    tb
                } else if matches!(ta, Ty::IntLit128(_)) || matches!(tb, Ty::IntLit128(_)) {
                    Ty::U128
                } else {
                    Ty::U64
                })
            }
            "min" | "max" => {
                let mut f_ty: Option<Ty> = None;
                let mut i128_ty: Option<Ty> = None;
                let mut arg_tys = Vec::with_capacity(args.len());
                for a in args {
                    let t = self.check_expr(&a.expr, env);
                    if t == Ty::F32 {
                        f_ty = Some(Ty::F32);
                    } else if t == Ty::F64 && f_ty != Some(Ty::F32) {
                        f_ty = Some(Ty::F64);
                    } else if t == Ty::FloatLit && f_ty.is_none() {
                        f_ty = Some(Ty::FloatLit);
                    } else if t == Ty::I128 {
                        i128_ty = Some(Ty::I128);
                    } else if matches!(t, Ty::U128 | Ty::IntLit128(_)) && i128_ty.is_none() {
                        i128_ty = Some(Ty::U128);
                    }
                    arg_tys.push(t);
                }
                if arg_tys.len() == 2
                    && !arg_tys[0].is_error()
                    && !arg_tys[1].is_error()
                    && (arg_tys[0].is_int128() || arg_tys[1].is_int128())
                    && !types_compat(&arg_tys[0], &arg_tys[1])
                {
                    self.diags.push(Diag::error(
                        "F201",
                        span,
                        format!("`{callee}` operand types mismatch: `{}` vs `{}`", arg_tys[0], arg_tys[1]),
                    ));
                }
                Some(f_ty.or(i128_ty).unwrap_or_else(|| {
                    let arms: Vec<(&Expr, &Ty)> = args.iter().map(|a| &a.expr).zip(arg_tys.iter()).collect();
                    match common_int_ty(&arms) {
                        Some(Ty::U64) | None => Ty::Usize,
                        Some(t) => t,
                    }
                }))
            }
            "select" => {
                if args.len() != 3 {
                    self.diags.push(Diag::error(
                        "F201",
                        span,
                        "`select(cond, if_true, if_false)` expects 3 arguments",
                    ));
                    return Some(Ty::U64);
                }
                let ct = self.check_expr(&args[0].expr, env);
                let ta = self.check_expr(&args[1].expr, env);
                let tb = self.check_expr(&args[2].expr, env);
                if ct.is_error() || ta.is_error() || tb.is_error() {
                    return Some(Ty::Error);
                }
                if ct != Ty::Bool && !ct.is_int() {
                    self.diags.push(Diag::error(
                        "F201",
                        args[0].expr.span,
                        format!("`select` condition must be `bool` or integer, got `{ct}`"),
                    ));
                }
                if !types_compat(&ta, &tb) {
                    self.diags.push(Diag::error(
                        "F201",
                        span,
                        format!("`select` branch types mismatch: `{ta}` vs `{tb}`"),
                    ));
                }
                if self.is_linear_ty(&ta) || self.is_linear_ty(&tb) || matches!(ta, Ty::Struct(_) | Ty::Slice(_) | Ty::SliceU8 | Ty::Str) {
                    self.diags.push(Diag::error(
                        "F201",
                        span,
                        format!("`select` only supports scalar values, got `{ta}`"),
                    ));
                }
                if let Some(t) = common_arm_ty(&[(&args[1].expr, &ta), (&args[2].expr, &tb)]) {
                    return Some(t);
                }
                Some(if matches!(ta, Ty::FloatLit | Ty::RefinedUsize { .. } | Ty::IntLit128(_))
                    && !matches!(tb, Ty::FloatLit | Ty::RefinedUsize { .. } | Ty::IntLit128(_))
                {
                    tb
                } else if matches!(ta, Ty::IntLit128(_)) {
                    Ty::U128
                } else {
                    ta
                })
            }
            "sqrt" | "abs" | "floor" | "ceil" | "round" | "trunc" => {
                if args.len() != 1 {
                    self.diags.push(Diag::error("F201", span, format!("`{callee}` expects 1 argument")));
                    return Some(Ty::F64);
                }
                let t = self.check_expr(&args[0].expr, env);
                if t.is_error() {
                    return Some(Ty::Error);
                }
                Some(if t == Ty::F32 { Ty::F32 } else { Ty::F64 })
            }
            "fma" => {
                if args.len() != 3 {
                    self.diags.push(Diag::error("F201", span, "`fma` expects 3 arguments (a, b, c)"));
                    return Some(Ty::F64);
                }
                let t0 = self.check_expr(&args[0].expr, env);
                let t1 = self.check_expr(&args[1].expr, env);
                let t2 = self.check_expr(&args[2].expr, env);
                if t0.is_error() || t1.is_error() || t2.is_error() {
                    return Some(Ty::Error);
                }
                Some(if t0 == Ty::F32 || t1 == Ty::F32 || t2 == Ty::F32 {
                    Ty::F32
                } else {
                    Ty::F64
                })
            }
            "f32_to_bits" => {
                for a in args { let _ = self.check_expr(&a.expr, env); }
                Some(Ty::U32)
            }
            "f32_from_bits" => {
                for a in args { let _ = self.check_expr(&a.expr, env); }
                Some(Ty::F32)
            }
            "f64_to_bits" => {
                for a in args { let _ = self.check_expr(&a.expr, env); }
                Some(Ty::U64)
            }
            "f64_from_bits" => {
                for a in args { let _ = self.check_expr(&a.expr, env); }
                Some(Ty::F64)
            }
            "__mem_alloc" => {
                for a in args { let _ = self.check_expr(&a.expr, env); }
                if !env.effects.contains("Alloc") {
                    self.emit_missing_effect(span, "`__mem_alloc`", "Alloc");
                }
                Some(Ty::Usize)
            }
            "__mem_free" => {
                for a in args { let _ = self.check_expr(&a.expr, env); }
                if !env.effects.contains("Alloc") {
                    self.emit_missing_effect(span, "`__mem_free`", "Alloc");
                }
                Some(Ty::Void)
            }
            "__mem_load_u8" => {
                for a in args { let _ = self.check_expr(&a.expr, env); }
                if !env.effects.contains("Unsafe") {
                    self.emit_missing_effect(span, "`__mem_load_u8`", "Unsafe");
                }
                Some(Ty::U8)
            }
            "__mem_load_u32" => {
                for a in args { let _ = self.check_expr(&a.expr, env); }
                if !env.effects.contains("Unsafe") {
                    self.emit_missing_effect(span, "`__mem_load_u32`", "Unsafe");
                }
                Some(Ty::U32)
            }
            "__mem_load_u64" => {
                for a in args { let _ = self.check_expr(&a.expr, env); }
                if !env.effects.contains("Unsafe") {
                    self.emit_missing_effect(span, "`__mem_load_u64`", "Unsafe");
                }
                Some(Ty::U64)
            }
            "__mem_store_u8" | "__mem_store_u32" | "__mem_store_u64" => {
                for a in args { let _ = self.check_expr(&a.expr, env); }
                if !env.effects.contains("Unsafe") {
                    self.emit_missing_effect(span, &format!("`{callee}`"), "Unsafe");
                }
                Some(Ty::Void)
            }
            "__slice_from_raw" => {
                for a in args { let _ = self.check_expr(&a.expr, env); }
                if !env.effects.contains("Unsafe") {
                    self.emit_missing_effect(span, "`__slice_from_raw`", "Unsafe");
                }
                Some(Ty::SliceU8)
            }
            "__array_from_raw" => {
                for a in args { let _ = self.check_expr(&a.expr, env); }
                if !env.effects.contains("Unsafe") {
                    self.emit_missing_effect(span, "`__array_from_raw`", "Unsafe");
                }
                Some(Ty::RawArray)
            }
            "__slice_ptr" | "__str_ptr" => {
                for a in args { let _ = self.check_expr(&a.expr, env); }
                Some(Ty::Usize)
            }
            _ => None,
        }
    }
}
