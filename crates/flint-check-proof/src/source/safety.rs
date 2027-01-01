//! Arithmetic, shift, bitwise, cast, indexing, and load-bounds safety obligation generation.

use crate::{BigInt, BinOp, CmpOp, Formula, Term};

use super::ast::{AstBin, AstExpr, IntTy, SpecInfo, SpecKind, SpecParamKind};
use super::lift::{EnumExprVal, LiftCtx, subst_ast_expr_cp};
use super::simd::SimdWidthSym;
use super::spec_unfold::subst_spec_formula;

impl<'a> LiftCtx<'a> {
    pub(super) fn collect_arith_safety(&self, e: &AstExpr, expected: Option<IntTy>, out: &mut Vec<Formula>) -> Result<(), String> {
        let mut bound = Vec::new();
        self.collect_arith_safety_bound(e, expected, &mut bound, out)?;
        if let Some(dst) = expected {
            self.push_fits(e, dst, &[], out)?;
        }
        Ok(())
    }

    fn collect_arith_safety_bound(&self, e: &AstExpr, expected: Option<IntTy>, forall_bound: &mut Vec<String>, out: &mut Vec<Formula>) -> Result<(), String> {
        match e {
            AstExpr::Logic { is_and, a, b } => {
                self.collect_arith_safety_bound(a, Some(IntTy::Bool), forall_bound, out)?;
                let mut rhs_obs = Vec::new();
                self.collect_arith_safety_bound(b, Some(IntTy::Bool), forall_bound, &mut rhs_obs)?;
                if !rhs_obs.is_empty() {
                    let lc = self.lift_formula_bound(a, forall_bound)?;
                    let guard = if *is_and { lc } else { Formula::not_f(lc) };
                    out.push(Formula::Implies(Box::new(guard), Box::new(Formula::and_f(rhs_obs))));
                }
            }
            AstExpr::Implies(a, b) => {
                self.collect_arith_safety_bound(a, Some(IntTy::Bool), forall_bound, out)?;
                let mut rhs_obs = Vec::new();
                self.collect_arith_safety_bound(b, Some(IntTy::Bool), forall_bound, &mut rhs_obs)?;
                if !rhs_obs.is_empty() {
                    let lc = self.lift_formula_bound(a, forall_bound)?;
                    out.push(Formula::Implies(Box::new(lc), Box::new(Formula::and_f(rhs_obs))));
                }
            }
            AstExpr::Cmp(op, a, b) => {
                if matches!(op, CmpOp::Eq | CmpOp::Ne) {
                    if let Some(schema) = self.infer_enum_schema(a, None).or_else(|| self.infer_enum_schema(b, None)) {
                        for side in [a, b] {
                            if let Some(EnumExprVal::Ctor { schema: cs, vi, payloads, .. }) = self.resolve_enum_expr(side, Some(&schema))? {
                                let ptys = &cs.variants[vi].1;
                                for (pe, &pit) in payloads.iter().zip(ptys.iter()) {
                                    self.collect_arith_safety_bound(pe, Some(pit), forall_bound, out)?;
                                    self.push_fits(pe, pit, forall_bound, out)?;
                                }
                            }
                        }
                        return Ok(());
                    }
                }
                let op_ty = match self.op_int_ty(None, a, b, None, forall_bound) {
                    Some(t) => t,
                    None if self.try_lift_simd_mask(a).is_some() || self.try_lift_simd_mask(b).is_some() => IntTy::U64,
                    None => {
                        if self.type_params.is_empty() {
                            return Err("cannot determine integer width for comparison in verified code".into());
                        }
                        return Err(format!(
                            "cannot determine integer width for comparison in uninstantiated generic verified function (abstract type parameter `{}` has no fixed bit-width or signedness)",
                            self.type_params.join(", ")
                        ));
                    }
                };
                self.collect_arith_safety_bound(a, Some(op_ty), forall_bound, out)?;
                self.collect_arith_safety_bound(b, Some(op_ty), forall_bound, out)?;
            }
            AstExpr::Bin(op, a, b) => {
                let Some(op_ty) = self.op_int_ty(Some(*op), a, b, expected, forall_bound) else {
                    let what = if matches!(op, AstBin::Shl | AstBin::Shr) { "shift" } else { "binary op" };
                    if self.type_params.is_empty() {
                        return Err(format!("cannot determine integer width for {what} in verified code"));
                    }
                    return Err(format!(
                        "cannot determine integer width for {what} in uninstantiated generic verified function (abstract type parameter `{}` has no fixed bit-width or signedness)",
                        self.type_params.join(", ")
                    ));
                };
                // `+`, `-` and `*` are exact modulo 2^bits; these operators need exact operands.
                if matches!(op, AstBin::Div | AstBin::Mod | AstBin::BitAnd | AstBin::BitOr | AstBin::BitXor) {
                    self.push_fits(a, op_ty, forall_bound, out)?;
                    self.push_fits(b, op_ty, forall_bound, out)?;
                }
                self.collect_arith_safety_bound(a, Some(op_ty), forall_bound, out)?;
                if matches!(op, AstBin::Shl | AstBin::Shr) {
                    self.collect_arith_safety_bound(b, Some(IntTy::U64), forall_bound, out)?;
                } else {
                    self.collect_arith_safety_bound(b, Some(op_ty), forall_bound, out)?;
                }
                let (lo, hi) = op_ty.bounds();
                let bits = op_ty.bits();
                let (lo_t, hi_t) = (Term::Int(lo), Term::Int(hi));
                match op {
                    AstBin::Add => {
                        let s = Term::Bin(BinOp::Add, Box::new(self.lift_term_bound(a, forall_bound)?), Box::new(self.lift_term_bound(b, forall_bound)?));
                        out.extend([Formula::Cmp(CmpOp::Ge, s.clone(), lo_t), Formula::Cmp(CmpOp::Le, s, hi_t)]);
                    }
                    AstBin::Sub => {
                        let d = Term::Bin(BinOp::Sub, Box::new(self.lift_term_bound(a, forall_bound)?), Box::new(self.lift_term_bound(b, forall_bound)?));
                        out.extend([Formula::Cmp(CmpOp::Ge, d.clone(), lo_t), Formula::Cmp(CmpOp::Le, d, hi_t)]);
                    }
                    AstBin::Mul => {
                        let p = Term::Bin(BinOp::Mul, Box::new(self.lift_term_bound(a, forall_bound)?), Box::new(self.lift_term_bound(b, forall_bound)?));
                        out.extend([Formula::Cmp(CmpOp::Ge, p.clone(), lo_t), Formula::Cmp(CmpOp::Le, p, hi_t)]);
                    }
                    AstBin::Div | AstBin::Mod => {
                        out.push(Formula::Cmp(CmpOp::Ge, self.lift_term_bound(b, forall_bound)?, Term::Int(BigInt::one())));
                    }
                    AstBin::Shr => {
                        out.push(Formula::Cmp(CmpOp::Ge, self.lift_term_bound(a, forall_bound)?, Term::Int(BigInt::zero())));
                        if let Some(k) = self.const_u64_bound(b, forall_bound) {
                            if k >= bits as u64 { return Err(format!("shift count `{k}` >= {bits} bits")); }
                        } else {
                            let st = self.lift_term_bound(b, forall_bound)?;
                            out.push(Formula::Cmp(CmpOp::Ge, st.clone(), Term::Int(BigInt::zero())));
                            out.push(Formula::Cmp(CmpOp::Lt, st, Term::Int(BigInt::from_i128(bits as i128))));
                        }
                    }
                    AstBin::Shl => {
                        let at = self.lift_term_bound(a, forall_bound)?;
                        out.push(Formula::Cmp(CmpOp::Ge, at.clone(), Term::Int(BigInt::zero())));
                        if let Some(k) = self.const_u64_bound(b, forall_bound) {
                            if k >= bits as u64 || k >= 63 { return Err(format!("left-shift count `{k}` out of range")); }
                            out.push(Formula::Cmp(CmpOp::Le, Term::Bin(BinOp::Mul, Box::new(at), Box::new(Term::Int(BigInt::pow2(k as u32)))), hi_t));
                        } else {
                            let st = self.lift_term_bound(b, forall_bound)?;
                            out.push(Formula::Cmp(CmpOp::Ge, st.clone(), Term::Int(BigInt::zero())));
                            out.push(Formula::Cmp(CmpOp::Lt, st.clone(), Term::Int(BigInt::from_i128(bits as i128))));
                            out.push(Formula::Cmp(CmpOp::Le, Term::Bin(BinOp::Shl, Box::new(at), Box::new(st)), hi_t));
                        }
                    }
                    AstBin::BitAnd | AstBin::BitOr | AstBin::BitXor => {}
                }
            }
            AstExpr::Neg(x) => {
                let op_ty = match self.infer_int_ty_bound(x, expected, forall_bound).or(expected) {
                    Some(t) => t,
                    None if matches!(x.as_ref(), AstExpr::Int(v) if *v > BigInt::from_i128((i64::MAX as i128) + 1)) => IntTy::I128,
                    None if Self::is_pure_lit(x) => IntTy::I64,
                    None => {
                        if self.type_params.is_empty() {
                            return Err("cannot determine integer width for unary `-` in verified code".into());
                        }
                        return Err(format!(
                            "cannot determine integer width for unary `-` in uninstantiated generic verified function (abstract type parameter `{}` has no fixed bit-width or signedness)",
                            self.type_params.join(", ")
                        ));
                    }
                };
                self.collect_arith_safety_bound(x, Some(op_ty), forall_bound, out)?;
                let (lo, hi) = op_ty.bounds();
                let n = Term::Bin(BinOp::Sub, Box::new(Term::Int(BigInt::zero())), Box::new(self.lift_term_bound(x, forall_bound)?));
                out.extend([Formula::Cmp(CmpOp::Ge, n.clone(), Term::Int(lo)), Formula::Cmp(CmpOp::Le, n, Term::Int(hi))]);
            }
            AstExpr::Cast(inner, ty_name) => {
                let dst = IntTy::from_name(ty_name).ok_or_else(|| format!("unsupported cast target `{ty_name}`"))?;
                self.collect_arith_safety_bound(inner, None, forall_bound, out)?;
                let t = self.lift_term_bound(inner, forall_bound)?;
                let (dlo, dhi) = dst.bounds();
                match dst {
                    IntTy::U8 | IntTy::U16 | IntTy::U32 => out.push(Formula::Cmp(CmpOp::Ge, t, Term::Int(BigInt::zero()))),
                    _ => out.extend([Formula::Cmp(CmpOp::Ge, t.clone(), Term::Int(dlo)), Formula::Cmp(CmpOp::Le, t, Term::Int(dhi))]),
                }
            }
            AstExpr::Not(x) => self.collect_arith_safety_bound(x, Some(IntTy::Bool), forall_bound, out)?,
            AstExpr::Index(base, idx) => {
                self.collect_arith_safety_bound(idx, Some(IntTy::Usize), forall_bound, out)?;
                let arr = self.resolve_slice_var(base).ok_or("indexing requires named slice/array variable")?;
                let it = self.lift_term_bound(idx, forall_bound)?;
                out.extend([Formula::Cmp(CmpOp::Ge, it.clone(), Term::Int(BigInt::zero())), Formula::Cmp(CmpOp::Lt, it, self.arr_len_term(&arr))]);
            }
            AstExpr::Min(a, b) | AstExpr::Max(a, b) => {
                self.collect_arith_safety_bound(a, None, forall_bound, out)?;
                self.collect_arith_safety_bound(b, None, forall_bound, out)?;
                if let Some(t) = self.arms_int_ty(&[a, b], forall_bound) {
                    self.push_fits(a, t, forall_bound, out)?;
                    self.push_fits(b, t, forall_bound, out)?;
                }
            }
            AstExpr::Call { callee, args, .. } => {
                for a in args {
                    if a.is_inout { return Err(format!("`inout` call `{callee}` not supported in expression")); }
                    self.collect_arith_safety_bound(&a.expr, None, forall_bound, out)?;
                }
                let arg_ty = match callee.as_str() {
                    "u8x16::splat" | "u8x32::splat" | "u8x64::splat" | "u8xN::splat" => Some(IntTy::U8),
                    "trailing_zeros" => Some(IntTy::U64),
                    _ => None,
                };
                if let (Some(t), [a]) = (arg_ty, args.as_slice()) {
                    self.push_fits(&a.expr, t, forall_bound, out)?;
                }
                if let Some(SpecInfo { kind, .. }) = self.specs.get(callee) {
                    if !self.in_contract {
                        return Err(format!("spec fn `{callee}` cannot be called in runtime code"));
                    }
                    if let SpecKind::General(def) = kind {
                        if args.len() != def.params.len() { return Err(format!("spec `{callee}` arity mismatch")); }
                        let (slice_args, scalar_args) = self.lift_spec_call_args_bound(def, args, forall_bound)?;
                        let (mut si, mut ai) = (0usize, 0usize);
                        for ((_, pk), arg) in def.params.iter().zip(args.iter()) {
                            match pk {
                                SpecParamKind::Scalar { lo, hi, .. } => {
                                    let at = &scalar_args[si];
                                    si += 1;
                                    let fits = self.infer_int_ty_bound(&arg.expr, None, forall_bound).is_some_and(|src| {
                                        let (slo, shi) = src.bounds();
                                        slo >= *lo && shi <= *hi
                                    });
                                    if !fits {
                                        out.push(Formula::Cmp(CmpOp::Ge, at.clone(), Term::Int(lo.clone())));
                                        out.push(Formula::Cmp(CmpOp::Le, at.clone(), Term::Int(hi.clone())));
                                    }
                                }
                                SpecParamKind::Slice { .. } => { ai += 1; }
                                SpecParamKind::Array { len, .. } => {
                                    let arr = &slice_args[ai];
                                    ai += 1;
                                    out.push(Formula::Cmp(CmpOp::Eq, self.arr_len_term(arr), Term::Int(BigInt::from_i128(*len as i128))));
                                }
                            }
                        }
                        for req in &def.requires {
                            out.push(subst_spec_formula(req, &def.params, &slice_args, &scalar_args));
                        }
                    }
                    return Ok(());
                }
                if self.is_enum_ctor_callee(callee) {
                    return Ok(());
                }
                let load_width = match callee.as_str() {
                    "u8x16::load" => Some(SimdWidthSym::Const(16)),
                    "u8x32::load" => Some(SimdWidthSym::Const(32)),
                    "u8x64::load" => Some(SimdWidthSym::Const(64)),
                    "u8xN::load" => Some(SimdWidthSym::Portable),
                    _ => None,
                };
                if let Some(w) = load_width {
                    if args.len() != 2 {
                        return Err(format!("`{callee}` expects 2 arguments in verified expression"));
                    }
                    let arr = self.resolve_slice_var(&args[0].expr)
                        .ok_or_else(|| format!("`{callee}` requires named slice/array variable"))?;
                    let idx = self.lift_term_bound(&args[1].expr, forall_bound)?;
                    out.push(Formula::Cmp(CmpOp::Ge, idx.clone(), Term::Int(BigInt::zero())));
                    out.push(Formula::Cmp(
                        CmpOp::Le,
                        Term::Bin(BinOp::Add, Box::new(idx), Box::new(w.to_term())),
                        self.arr_len_term(&arr),
                    ));
                } else if !matches!(
                    callee.as_str(),
                    "u8x16::splat" | "u8x32::splat" | "u8x64::splat" | "u8xN::splat" | "u8xN::lanes" | "trailing_zeros" | "cmp_ord"
                ) {
                    return Err(format!("unsupported call `{callee}` in verified expression"));
                }
            }
            AstExpr::MethodCall { recv, method, args } => {
                self.collect_arith_safety_bound(recv, None, forall_bound, out)?;
                for a in args {
                    if a.is_inout { return Err(format!("`inout` method call `.{method}` not supported")); }
                    self.collect_arith_safety_bound(&a.expr, None, forall_bound, out)?;
                }
                if method == "load_u32_le" || method == "load_u64_le" {
                    if args.len() != 1 {
                        return Err(format!("`.{method}()` expects 1 argument in verified expression"));
                    }
                    let arr = self.resolve_slice_var(recv)
                        .ok_or_else(|| format!("`.{method}()` requires named slice/array variable"))?;
                    let width: i128 = if method == "load_u32_le" { 4 } else { 8 };
                    let idx = self.lift_term_bound(&args[0].expr, forall_bound)?;
                    out.push(Formula::Cmp(CmpOp::Ge, idx.clone(), Term::Int(BigInt::zero())));
                    out.push(Formula::Cmp(CmpOp::Le, Term::Bin(BinOp::Add, Box::new(idx), Box::new(Term::Int(BigInt::from_i128(width)))), self.arr_len_term(&arr)));
                } else if !matches!(
                    method.as_str(),
                    "count" | "popcount" | "count_eq" | "eq" | "eq_mask" | "and" | "or" | "xor"
                    | "movemask" | "any_nonzero" | "trailing_zeros" | "as_slice" | "slice"
                    | "is_some" | "is_none" | "is_ok" | "is_err"
                ) {
                    return Err(format!("unsupported method call `.{method}()` in verified expression"));
                }
            }
            AstExpr::If { cond, then_b, else_b } => {
                self.check_value_arms(e, forall_bound)?;
                self.collect_arith_safety_bound(cond, Some(IntTy::Bool), forall_bound, out)?;
                let c = self.lift_formula_bound(cond, forall_bound)?;
                if !then_b.stmts.is_empty() { return Err("`if` in verified expression requires single tail expression".into()); }
                if let Some(tt) = &then_b.tail {
                    let mut tobs = Vec::new();
                    self.collect_arith_safety_bound(tt, expected, forall_bound, &mut tobs)?;
                    if !tobs.is_empty() {
                        out.push(Formula::Implies(Box::new(c.clone()), Box::new(Formula::and_f(tobs))));
                    }
                }
                if let Some(eb) = else_b {
                    if !eb.stmts.is_empty() { return Err("`if` `else` in verified expression requires single tail expression".into()); }
                    if let Some(et) = &eb.tail {
                        let mut eobs = Vec::new();
                        self.collect_arith_safety_bound(et, expected, forall_bound, &mut eobs)?;
                        if !eobs.is_empty() {
                            out.push(Formula::Implies(Box::new(Formula::not_f(c)), Box::new(Formula::and_f(eobs))));
                        }
                    }
                }
            }
            AstExpr::Block(b) if b.stmts.is_empty() => {
                if let Some(t) = &b.tail { self.collect_arith_safety_bound(t, expected, forall_bound, out)?; }
            }
            AstExpr::Forall { var, lo, hi, inc, body } | AstExpr::Exists { var, lo, hi, inc, body } => {
                self.collect_arith_safety_bound(lo, Some(IntTy::Usize), forall_bound, out)?;
                self.collect_arith_safety_bound(hi, Some(IntTy::Usize), forall_bound, out)?;
                let mut bobs = Vec::new();
                forall_bound.push(var.clone());
                let res = self.collect_arith_safety_bound(body, Some(IntTy::Bool), forall_bound, &mut bobs);
                forall_bound.pop();
                res?;
                if !bobs.is_empty() {
                    let lt = self.lift_term_bound(lo, forall_bound)?;
                    let hr = self.lift_term_bound(hi, forall_bound)?;
                    let ht = if *inc { Term::Bin(BinOp::Add, Box::new(hr), Box::new(Term::Int(BigInt::one()))) } else { hr };
                    out.push(Formula::Forall { var: var.clone(), lo: lt, hi: ht, body: Box::new(Formula::and_f(bobs)) });
                }
            }
            AstExpr::EnumLit { enum_name, variant, payloads } => {
                let val = match self.enums.get(enum_name) {
                    Some(s) if s.variant_info(variant).is_some() => self.resolve_enum_expr(e, Some(s))?,
                    _ => None,
                };
                let (payloads, ptys) = match val {
                    Some(EnumExprVal::Ctor { schema, vi, payloads, .. }) => (payloads, schema.variants[vi].1.clone()),
                    _ => (payloads.clone(), Vec::new()),
                };
                for (i, pe) in payloads.iter().enumerate() {
                    self.collect_arith_safety_bound(pe, ptys.get(i).copied(), forall_bound, out)?;
                    if let Some(&pit) = ptys.get(i) {
                        self.push_fits(pe, pit, forall_bound, out)?;
                    }
                }
            }
            AstExpr::Match { scrutinee, arms } => {
                self.check_value_arms(e, forall_bound)?;
                let enum_val = if let Some(s) = self.infer_enum_schema(scrutinee, None) { self.resolve_enum_expr(scrutinee, Some(&s))? } else { None };
                if let Some(EnumExprVal::Ctor { schema, vi, payloads, .. }) = &enum_val {
                    let ptys = &schema.variants[*vi].1;
                    for (pe, &pit) in payloads.iter().zip(ptys.iter()) {
                        self.collect_arith_safety_bound(pe, Some(pit), forall_bound, out)?;
                        self.push_fits(pe, pit, forall_bound, out)?;
                    }
                } else if enum_val.is_none() {
                    self.collect_arith_safety_bound(scrutinee, None, forall_bound, out)?;
                }
                let scalar_term = if enum_val.is_none() { Some(self.lift_term_bound(scrutinee, forall_bound)?) } else { None };
                let mut prev_no_match: Vec<Formula> = Vec::new();
                for arm in arms {
                    let (pat_cond, binds) = self.match_pat_cond_and_ast_binds(&arm.pat, scrutinee, enum_val.as_ref(), scalar_term.as_ref())?;
                    let pat_hit = if prev_no_match.is_empty() {
                        pat_cond.clone()
                    } else {
                        let mut v = prev_no_match.clone();
                        v.push(pat_cond.clone());
                        Formula::and_f(v)
                    };
                    let arm_hit = if let Some(g) = &arm.guard {
                        let g_sub = subst_ast_expr_cp(g, &binds);
                        let mut gobs = Vec::new();
                        self.collect_arith_safety_bound(&g_sub, Some(IntTy::Bool), forall_bound, &mut gobs)?;
                        if !gobs.is_empty() { out.push(Formula::Implies(Box::new(pat_hit.clone()), Box::new(Formula::and_f(gobs)))); }
                        let gf = self.lift_formula_bound(&g_sub, forall_bound)?;
                        prev_no_match.push(Formula::not_f(Formula::and_f(vec![pat_cond, gf.clone()])));
                        Formula::and_f(vec![pat_hit, gf])
                    } else {
                        prev_no_match.push(Formula::not_f(pat_cond));
                        pat_hit
                    };
                    let b_sub = subst_ast_expr_cp(&arm.body, &binds);
                    let mut bobs = Vec::new();
                    self.collect_arith_safety_bound(&b_sub, expected, forall_bound, &mut bobs)?;
                    if !bobs.is_empty() { out.push(Formula::Implies(Box::new(arm_hit), Box::new(Formula::and_f(bobs)))); }
                }
            }
            AstExpr::Int(_) | AstExpr::Byte(_) | AstExpr::Bool(_) | AstExpr::Var(_) | AstExpr::Old(_) | AstExpr::OldPath(..) | AstExpr::Field(..) => {}
            _ => return Err("unsupported expression in verified function body".into()),
        }
        Ok(())
    }

    fn is_const_int_expr(&self, e: &AstExpr, bound: &[String]) -> bool {
        match e {
            AstExpr::Int(_) | AstExpr::Byte(_) => true,
            AstExpr::Var(n) => self.resolve_const(n, bound).is_some_and(|cv| cv.ty != IntTy::Bool),
            AstExpr::Neg(x) => self.is_const_int_expr(x, bound),
            AstExpr::Bin(AstBin::Add | AstBin::Sub | AstBin::Mul | AstBin::Div | AstBin::Mod, a, b) => {
                self.is_const_int_expr(a, bound) && self.is_const_int_expr(b, bound)
            }
            _ => false,
        }
    }

    fn expr_has_nonlinear_arith(&self, e: &AstExpr, bound: &[String]) -> bool {
        match e {
            AstExpr::Bin(AstBin::Mul, a, b) => {
                (!self.is_const_int_expr(a, bound) && !self.is_const_int_expr(b, bound))
                    || self.expr_has_nonlinear_arith(a, bound)
                    || self.expr_has_nonlinear_arith(b, bound)
            }
            AstExpr::Bin(AstBin::Div | AstBin::Mod, a, b) => {
                self.const_u64_bound(b, bound).is_none_or(|v| v < 1)
                    || self.expr_has_nonlinear_arith(a, bound)
                    || self.expr_has_nonlinear_arith(b, bound)
            }
            AstExpr::Bin(_, a, b) | AstExpr::Min(a, b) | AstExpr::Max(a, b) => {
                self.expr_has_nonlinear_arith(a, bound) || self.expr_has_nonlinear_arith(b, bound)
            }
            AstExpr::Neg(x) | AstExpr::Not(x) | AstExpr::Cast(x, _) => self.expr_has_nonlinear_arith(x, bound),
            AstExpr::Index(_, idx) => self.expr_has_nonlinear_arith(idx, bound),
            _ => false,
        }
    }

    fn collect_contract_arith_safety(&self, e: &AstExpr, expected: Option<IntTy>, out: &mut Vec<Formula>) -> Result<(), String> {
        match e {
            AstExpr::Bin(op @ (AstBin::Add | AstBin::Sub | AstBin::Mul | AstBin::Div | AstBin::Mod), a, b) => {
                let op_ty = match self.op_int_ty(Some(*op), a, b, expected, &[]) {
                    Some(t) => t,
                    None if self.is_const_int_expr(a, &[]) && self.is_const_int_expr(b, &[]) => IntTy::U64,
                    None => return Err("cannot determine integer width for binary op in nonlinear contract".into()),
                };
                self.collect_contract_arith_safety(a, Some(op_ty), out)?;
                self.collect_contract_arith_safety(b, Some(op_ty), out)?;
                let (lo, hi) = op_ty.bounds();
                let (lo_t, hi_t) = (Term::Int(lo), Term::Int(hi));
                match op {
                    AstBin::Add => {
                        let s = Term::Bin(BinOp::Add, Box::new(self.lift_term(a)?), Box::new(self.lift_term(b)?));
                        out.extend([Formula::Cmp(CmpOp::Ge, s.clone(), lo_t), Formula::Cmp(CmpOp::Le, s, hi_t)]);
                    }
                    AstBin::Sub => {
                        let d = Term::Bin(BinOp::Sub, Box::new(self.lift_term(a)?), Box::new(self.lift_term(b)?));
                        out.extend([Formula::Cmp(CmpOp::Ge, d.clone(), lo_t), Formula::Cmp(CmpOp::Le, d, hi_t)]);
                    }
                    AstBin::Mul => {
                        let p = Term::Bin(BinOp::Mul, Box::new(self.lift_term(a)?), Box::new(self.lift_term(b)?));
                        out.extend([Formula::Cmp(CmpOp::Ge, p.clone(), lo_t), Formula::Cmp(CmpOp::Le, p, hi_t)]);
                    }
                    AstBin::Div | AstBin::Mod => {
                        out.push(Formula::Cmp(CmpOp::Ge, self.lift_term(b)?, Term::Int(BigInt::one())));
                    }
                    _ => {}
                }
            }
            AstExpr::Neg(x) => {
                let op_ty = match self.infer_int_ty(x, expected).or(expected) {
                    Some(t) => t,
                    None if self.is_const_int_expr(x, &[]) => IntTy::I64,
                    None => return Err("cannot determine integer width for unary `-` in nonlinear contract".into()),
                };
                self.collect_contract_arith_safety(x, Some(op_ty), out)?;
                let (lo, hi) = op_ty.bounds();
                let n = Term::Bin(BinOp::Sub, Box::new(Term::Int(BigInt::zero())), Box::new(self.lift_term(x)?));
                out.extend([
                    Formula::Cmp(CmpOp::Ge, n.clone(), Term::Int(lo)),
                    Formula::Cmp(CmpOp::Le, n, Term::Int(hi)),
                ]);
            }
            AstExpr::Cast(inner, _) => self.collect_contract_arith_safety(inner, None, out)?,
            AstExpr::Index(_, idx) => self.collect_contract_arith_safety(idx, Some(IntTy::Usize), out)?,
            AstExpr::Min(a, b) | AstExpr::Max(a, b) => {
                self.collect_contract_arith_safety(a, expected, out)?;
                self.collect_contract_arith_safety(b, expected, out)?;
            }
            _ => {}
        }
        Ok(())
    }

    pub(super) fn collect_contract_nonlinear_safety(&self, e: &AstExpr, out: &mut Vec<Formula>) -> Result<(), String> {
        match e {
            AstExpr::Logic { is_and, a, b } => {
                self.collect_contract_nonlinear_safety(a, out)?;
                let mut rhs_obs = Vec::new();
                self.collect_contract_nonlinear_safety(b, &mut rhs_obs)?;
                if !rhs_obs.is_empty() {
                    let lc = self.lift_formula(a)?;
                    let guard = if *is_and { lc } else { Formula::not_f(lc) };
                    out.push(Formula::Implies(Box::new(guard), Box::new(Formula::and_f(rhs_obs))));
                }
            }
            AstExpr::Implies(a, b) => {
                let mut rhs_obs = Vec::new();
                self.collect_contract_nonlinear_safety(b, &mut rhs_obs)?;
                if !rhs_obs.is_empty() {
                    let lc = self.lift_formula(a)?;
                    out.push(Formula::Implies(Box::new(lc), Box::new(Formula::and_f(rhs_obs))));
                }
            }
            AstExpr::Not(inner) => {
                if !matches!(inner.as_ref(), AstExpr::Forall { .. } | AstExpr::Exists { .. }) {
                    self.collect_contract_nonlinear_safety(inner, out)?;
                }
            }
            AstExpr::Forall { .. } | AstExpr::Exists { .. } => {}
            AstExpr::Cmp(_, a, b) => {
                if self.expr_has_nonlinear_arith(a, &[]) || self.expr_has_nonlinear_arith(b, &[]) {
                    let op_ty = match self.op_int_ty(None, a, b, None, &[]) {
                        Some(t) => t,
                        None if self.is_const_int_expr(a, &[]) && self.is_const_int_expr(b, &[]) => IntTy::U64,
                        None => return Err("cannot determine integer width for nonlinear comparison in contract".into()),
                    };
                    self.collect_contract_arith_safety(a, Some(op_ty), out)?;
                    self.collect_contract_arith_safety(b, Some(op_ty), out)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    pub(super) fn collect_contract_shift_safety(&self, e: &AstExpr, out: &mut Vec<Formula>) -> Result<(), String> {
        let mut bound = Vec::new();
        self.collect_contract_shift_safety_bound(e, &mut bound, out)
    }

    fn collect_contract_shift_safety_bound(&self, e: &AstExpr, bound: &mut Vec<String>, out: &mut Vec<Formula>) -> Result<(), String> {
        match e {
            AstExpr::Logic { is_and, a, b } => {
                self.collect_contract_shift_safety_bound(a, bound, out)?;
                let mut rhs_obs = Vec::new();
                self.collect_contract_shift_safety_bound(b, bound, &mut rhs_obs)?;
                if !rhs_obs.is_empty() {
                    let lc = self.lift_formula_bound(a, bound)?;
                    let guard = if *is_and { lc } else { Formula::not_f(lc) };
                    out.push(Formula::Implies(Box::new(guard), Box::new(Formula::and_f(rhs_obs))));
                }
            }
            AstExpr::Implies(a, b) => {
                self.collect_contract_shift_safety_bound(a, bound, out)?;
                let mut rhs_obs = Vec::new();
                self.collect_contract_shift_safety_bound(b, bound, &mut rhs_obs)?;
                if !rhs_obs.is_empty() {
                    let lc = self.lift_formula_bound(a, bound)?;
                    out.push(Formula::Implies(Box::new(lc), Box::new(Formula::and_f(rhs_obs))));
                }
            }
            AstExpr::Forall { var, lo, hi, inc, body } | AstExpr::Exists { var, lo, hi, inc, body } => {
                self.collect_contract_shift_safety_bound(lo, bound, out)?;
                self.collect_contract_shift_safety_bound(hi, bound, out)?;
                let mut body_obs = Vec::new();
                bound.push(var.clone());
                let res = self.collect_contract_shift_safety_bound(body, bound, &mut body_obs);
                bound.pop();
                res?;
                if !body_obs.is_empty() {
                    let lo_t = self.lift_term_bound(lo, bound)?;
                    let hi_raw = self.lift_term_bound(hi, bound)?;
                    let hi_t = if *inc {
                        Term::Bin(BinOp::Add, Box::new(hi_raw), Box::new(Term::Int(BigInt::one())))
                    } else {
                        hi_raw
                    };
                    out.push(Formula::Forall {
                        var: var.clone(),
                        lo: lo_t,
                        hi: hi_t,
                        body: Box::new(Formula::and_f(body_obs)),
                    });
                }
            }
            AstExpr::Bin(AstBin::Shr, a, b) => {
                self.collect_contract_shift_safety_bound(a, bound, out)?;
                self.collect_contract_shift_safety_bound(b, bound, out)?;
                if self.const_u64_bound(b, bound).is_some_and(|k| k < 63) {
                    return Ok(());
                }
                let op_ty = match self.op_int_ty(Some(AstBin::Shr), a, b, None, bound) {
                    Some(t) => t,
                    None => return Err("cannot determine integer width for `>>` in contract".into()),
                };
                let bits = op_ty.bits();
                let (at, st) = (self.lift_term_bound(a, bound)?, self.lift_term_bound(b, bound)?);
                out.extend([
                    Formula::Cmp(CmpOp::Ge, at, Term::Int(BigInt::zero())),
                    Formula::Cmp(CmpOp::Ge, st.clone(), Term::Int(BigInt::zero())),
                    Formula::Cmp(CmpOp::Lt, st, Term::Int(BigInt::from_i128(bits as i128))),
                ]);
            }
            AstExpr::Bin(AstBin::Shl, a, b) => {
                self.collect_contract_shift_safety_bound(a, bound, out)?;
                self.collect_contract_shift_safety_bound(b, bound, out)?;
                if self.const_u64_bound(a, bound).is_some() && self.const_u64_bound(b, bound).is_some_and(|k| k < 63) {
                    return Ok(());
                }
                let op_ty = match self.op_int_ty(Some(AstBin::Shr), a, b, None, bound) {
                    Some(t) => t,
                    None => return Err("cannot determine integer width for `<<` in contract".into()),
                };
                let bits = op_ty.bits();
                let (_, hi) = op_ty.bounds();
                let (at, st) = (self.lift_term_bound(a, bound)?, self.lift_term_bound(b, bound)?);
                let shl_t = self.lift_term_bound(e, bound)?;
                out.extend([
                    Formula::Cmp(CmpOp::Ge, at, Term::Int(BigInt::zero())),
                    Formula::Cmp(CmpOp::Ge, st.clone(), Term::Int(BigInt::zero())),
                    Formula::Cmp(CmpOp::Lt, st, Term::Int(BigInt::from_i128(bits as i128))),
                    Formula::Cmp(CmpOp::Le, shl_t, Term::Int(hi)),
                ]);
            }
            AstExpr::Bin(_, a, b) | AstExpr::Cmp(_, a, b) | AstExpr::Min(a, b) | AstExpr::Max(a, b) => {
                self.collect_contract_shift_safety_bound(a, bound, out)?;
                self.collect_contract_shift_safety_bound(b, bound, out)?;
            }
            AstExpr::Neg(x) | AstExpr::Not(x) | AstExpr::Cast(x, _) | AstExpr::Field(x, _) => {
                self.collect_contract_shift_safety_bound(x, bound, out)?;
            }
            AstExpr::Index(b, i) => {
                self.collect_contract_shift_safety_bound(b, bound, out)?;
                self.collect_contract_shift_safety_bound(i, bound, out)?;
            }
            AstExpr::Call { args, .. } => {
                for a in args { self.collect_contract_shift_safety_bound(&a.expr, bound, out)?; }
            }
            AstExpr::MethodCall { recv, args, .. } => {
                self.collect_contract_shift_safety_bound(recv, bound, out)?;
                for a in args { self.collect_contract_shift_safety_bound(&a.expr, bound, out)?; }
            }
            AstExpr::If { cond, then_b, else_b } => {
                self.collect_contract_shift_safety_bound(cond, bound, out)?;
                if let Some(t) = &then_b.tail { self.collect_contract_shift_safety_bound(t, bound, out)?; }
                if let Some(eb) = else_b {
                    if let Some(t) = &eb.tail { self.collect_contract_shift_safety_bound(t, bound, out)?; }
                }
            }
            AstExpr::Match { scrutinee, arms } => {
                self.collect_contract_shift_safety_bound(scrutinee, bound, out)?;
                let enum_val = if let Some(s) = self.infer_enum_schema(scrutinee, None) { self.resolve_enum_expr(scrutinee, Some(&s))? } else { None };
                let scalar_term = if enum_val.is_none() { Some(self.lift_term_bound(scrutinee, bound)?) } else { None };
                let mut prev_no_match: Vec<Formula> = Vec::new();
                for arm in arms {
                    let (pat_cond, binds) = self.match_pat_cond_and_ast_binds(&arm.pat, scrutinee, enum_val.as_ref(), scalar_term.as_ref())?;
                    let pat_hit = if prev_no_match.is_empty() {
                        pat_cond.clone()
                    } else {
                        let mut v = prev_no_match.clone();
                        v.push(pat_cond.clone());
                        Formula::and_f(v)
                    };
                    let arm_hit = if let Some(g) = &arm.guard {
                        let g_sub = subst_ast_expr_cp(g, &binds);
                        let mut gobs = Vec::new();
                        self.collect_contract_shift_safety_bound(&g_sub, bound, &mut gobs)?;
                        if !gobs.is_empty() { out.push(Formula::Implies(Box::new(pat_hit.clone()), Box::new(Formula::and_f(gobs)))); }
                        let gf = self.lift_formula_bound(&g_sub, bound)?;
                        prev_no_match.push(Formula::not_f(Formula::and_f(vec![pat_cond, gf.clone()])));
                        Formula::and_f(vec![pat_hit, gf])
                    } else {
                        prev_no_match.push(Formula::not_f(pat_cond));
                        pat_hit
                    };
                    let b_sub = subst_ast_expr_cp(&arm.body, &binds);
                    let mut bobs = Vec::new();
                    self.collect_contract_shift_safety_bound(&b_sub, bound, &mut bobs)?;
                    if !bobs.is_empty() { out.push(Formula::Implies(Box::new(arm_hit), Box::new(Formula::and_f(bobs)))); }
                }
            }
            AstExpr::ArrayRepeat(v, _) => self.collect_contract_shift_safety_bound(v, bound, out)?,
            AstExpr::EnumLit { payloads, .. } | AstExpr::ArrayLit(payloads) => { for p in payloads { self.collect_contract_shift_safety_bound(p, bound, out)?; } }
            AstExpr::Block(b) => {
                if let Some(t) = &b.tail { self.collect_contract_shift_safety_bound(t, bound, out)?; }
            }
            _ => {}
        }
        Ok(())
    }
}
