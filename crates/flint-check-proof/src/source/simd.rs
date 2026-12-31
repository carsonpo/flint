//! Symbolic SIMD vector and mask tracking for independent VC regeneration.
//! Mirrors `crates/flint-proof/src/vcg/simd.rs` with zero dependencies.

use crate::{BigInt, BinOp, CmpOp, Formula, Term};
use std::collections::{BTreeMap, BTreeSet};

use super::analysis::collect_modified;
use super::ast::{AstBin, AstBlock, AstExpr, AstStmt, is_pow2_u64};
use super::lift::LiftCtx;

pub(super) const SIMD_U8_LANES_SYM: &str = "__u8xN_lanes";
pub(super) type SimdEnvSnapshot = (BTreeMap<String, SimdVecSym>, BTreeMap<String, SimdMaskSym>);

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum SimdWidthSym {
    Const(u64),
    Portable,
}

impl SimdWidthSym {
    pub(super) fn to_term(&self) -> Term {
        match self {
            SimdWidthSym::Const(n) => Term::Int(BigInt::from_i128(*n as i128)),
            SimdWidthSym::Portable => Term::Var(SIMD_U8_LANES_SYM.to_string()),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SimdLaneBinOp {
    And,
    Or,
    Xor,
}

#[derive(Debug, Clone)]
pub(super) enum SimdVecSym {
    Splat { width: SimdWidthSym, val: Term },
    Load { width: SimdWidthSym, arr: String, base: Term },
    EqMask16 { arr: String, base: Term, needle: Term },
    BinOp {
        width: SimdWidthSym,
        op: SimdLaneBinOp,
        lhs: Box<SimdVecSym>,
        rhs: Box<SimdVecSym>,
    },
}

impl SimdVecSym {
    pub(super) fn width(&self) -> SimdWidthSym {
        match self {
            SimdVecSym::Splat { width, .. }
            | SimdVecSym::Load { width, .. }
            | SimdVecSym::BinOp { width, .. } => width.clone(),
            SimdVecSym::EqMask16 { .. } => SimdWidthSym::Const(16),
        }
    }

    pub(super) fn common_base(&self) -> Option<Term> {
        match self {
            SimdVecSym::Splat { .. } => None,
            SimdVecSym::Load { base, .. } | SimdVecSym::EqMask16 { base, .. } => Some(base.clone()),
            SimdVecSym::BinOp { lhs, rhs, .. } => match (lhs.common_base(), rhs.common_base()) {
                (Some(b1), Some(b2)) if b1 == b2 => Some(b1),
                (Some(b), None) | (None, Some(b)) => Some(b),
                _ => None,
            },
        }
    }

    pub(super) fn lane_term_at_abs(&self, abs_k: &Term, common_base: &Term) -> Option<Term> {
        match self {
            SimdVecSym::Splat { val, .. } => Some(val.clone()),
            SimdVecSym::Load { arr, base, .. } => {
                let idx = if base == common_base {
                    abs_k.clone()
                } else {
                    Term::Bin(
                        BinOp::Add,
                        Box::new(base.clone()),
                        Box::new(Term::Bin(BinOp::Sub, Box::new(abs_k.clone()), Box::new(common_base.clone()))),
                    )
                };
                Some(Term::Select(arr.clone(), Box::new(idx)))
            }
            SimdVecSym::EqMask16 { .. } | SimdVecSym::BinOp { .. } => None,
        }
    }

    pub(super) fn lane_is_nonzero(&self, abs_k: &Term, common_base: &Term) -> Option<Formula> {
        match self {
            SimdVecSym::Splat { val, .. } => Some(Formula::Cmp(CmpOp::Ne, val.clone(), Term::Int(BigInt::zero()))),
            SimdVecSym::Load { .. } => {
                let t = self.lane_term_at_abs(abs_k, common_base)?;
                Some(Formula::Cmp(CmpOp::Ne, t, Term::Int(BigInt::zero())))
            }
            SimdVecSym::EqMask16 { arr, base, needle } => {
                let idx = if base == common_base {
                    abs_k.clone()
                } else {
                    Term::Bin(
                        BinOp::Add,
                        Box::new(base.clone()),
                        Box::new(Term::Bin(BinOp::Sub, Box::new(abs_k.clone()), Box::new(common_base.clone()))),
                    )
                };
                Some(Formula::Cmp(CmpOp::Eq, Term::Select(arr.clone(), Box::new(idx)), needle.clone()))
            }
            SimdVecSym::BinOp { op: SimdLaneBinOp::Or, lhs, rhs, .. } => Some(Formula::or_f(vec![
                lhs.lane_is_nonzero(abs_k, common_base)?,
                rhs.lane_is_nonzero(abs_k, common_base)?,
            ])),
            SimdVecSym::BinOp { op: SimdLaneBinOp::Xor, lhs, rhs, .. } => {
                let lt = lhs.lane_term_at_abs(abs_k, common_base)?;
                let rt = rhs.lane_term_at_abs(abs_k, common_base)?;
                Some(Formula::Cmp(CmpOp::Ne, lt, rt))
            }
            SimdVecSym::BinOp { op: SimdLaneBinOp::And, lhs, rhs, .. } => {
                let (vec_side, mask_const) = match (lhs.as_ref(), rhs.as_ref()) {
                    (v, SimdVecSym::Splat { val: Term::Int(m), .. }) => {
                        let mv = m.to_i128()?;
                        if !(0..=255).contains(&mv) { return None; }
                        (v, mv)
                    }
                    (SimdVecSym::Splat { val: Term::Int(m), .. }, v) => {
                        let mv = m.to_i128()?;
                        if !(0..=255).contains(&mv) { return None; }
                        (v, mv)
                    }
                    _ => return None,
                };
                if mask_const == 0 { return Some(Formula::False); }
                if mask_const == 255 { return vec_side.lane_is_nonzero(abs_k, common_base); }
                let t = vec_side.lane_term_at_abs(abs_k, common_base)?;
                let top_thresh = 256 - mask_const;
                if top_thresh > 0 && is_pow2_u64(top_thresh as u64) {
                    return Some(Formula::Cmp(CmpOp::Ge, t, Term::Int(BigInt::from_i128(top_thresh))));
                }
                if is_pow2_u64((mask_const + 1) as u64) {
                    return Some(Formula::Cmp(
                        CmpOp::Ne,
                        Term::Bin(BinOp::Mod, Box::new(t), Box::new(Term::Int(BigInt::from_i128(mask_const + 1)))),
                        Term::Int(BigInt::zero()),
                    ));
                }
                None
            }
        }
    }

    pub(super) fn lane_msb_set(&self, abs_k: &Term, common_base: &Term) -> Option<Formula> {
        match self {
            SimdVecSym::Splat { val, .. } => Some(Formula::Cmp(CmpOp::Ge, val.clone(), Term::Int(BigInt::from_i128(128)))),
            SimdVecSym::Load { .. } => {
                let t = self.lane_term_at_abs(abs_k, common_base)?;
                Some(Formula::Cmp(CmpOp::Ge, t, Term::Int(BigInt::from_i128(128))))
            }
            SimdVecSym::EqMask16 { arr, base, needle } => {
                let idx = if base == common_base {
                    abs_k.clone()
                } else {
                    Term::Bin(
                        BinOp::Add,
                        Box::new(base.clone()),
                        Box::new(Term::Bin(BinOp::Sub, Box::new(abs_k.clone()), Box::new(common_base.clone()))),
                    )
                };
                Some(Formula::Cmp(CmpOp::Eq, Term::Select(arr.clone(), Box::new(idx)), needle.clone()))
            }
            SimdVecSym::BinOp { op: SimdLaneBinOp::Or, lhs, rhs, .. } => Some(Formula::or_f(vec![
                lhs.lane_msb_set(abs_k, common_base)?,
                rhs.lane_msb_set(abs_k, common_base)?,
            ])),
            SimdVecSym::BinOp { op: SimdLaneBinOp::And, lhs, rhs, .. } => Some(Formula::and_f(vec![
                lhs.lane_msb_set(abs_k, common_base)?,
                rhs.lane_msb_set(abs_k, common_base)?,
            ])),
            SimdVecSym::BinOp { op: SimdLaneBinOp::Xor, lhs, rhs, .. } => {
                let a = lhs.lane_msb_set(abs_k, common_base)?;
                let b = rhs.lane_msb_set(abs_k, common_base)?;
                Some(Formula::or_f(vec![
                    Formula::and_f(vec![a.clone(), Formula::not_f(b.clone())]),
                    Formula::and_f(vec![Formula::not_f(a), b]),
                ]))
            }
        }
    }

    pub(super) fn collect_deps(&self, vars: &mut BTreeSet<String>, slices: &mut BTreeSet<String>) {
        match self {
            SimdVecSym::Splat { val, .. } => val.vars(vars),
            SimdVecSym::Load { arr, base, .. } => {
                slices.insert(arr.clone());
                base.vars(vars);
            }
            SimdVecSym::EqMask16 { arr, base, needle } => {
                slices.insert(arr.clone());
                base.vars(vars);
                needle.vars(vars);
            }
            SimdVecSym::BinOp { lhs, rhs, .. } => {
                lhs.collect_deps(vars, slices);
                rhs.collect_deps(vars, slices);
            }
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct SimdMaskSym {
    pub(super) width: SimdWidthSym,
    pub(super) base: Term,
    pub(super) var: String,
    pub(super) pred: Formula,
}

impl SimdMaskSym {
    pub(super) fn collect_deps(&self, vars: &mut BTreeSet<String>, slices: &mut BTreeSet<String>) {
        self.base.vars(vars);
        let mut pv = BTreeSet::new();
        self.pred.vars(&mut pv);
        pv.remove(&self.var);
        vars.extend(pv);
        self.pred.slices(slices);
    }

    pub(super) fn axioms_for(&self, mask_term: &Term) -> Formula {
        let width_t = self.width.to_term();
        let hi_t = Term::Bin(BinOp::Add, Box::new(self.base.clone()), Box::new(width_t.clone()));
        let tz_t = Term::Uninterp("trailing_zeros".to_string(), vec![mask_term.clone()]);
        let hit_idx = Term::Bin(BinOp::Add, Box::new(self.base.clone()), Box::new(tz_t.clone()));
        let all_false = Formula::Forall {
            var: self.var.clone(),
            lo: self.base.clone(),
            hi: hi_t,
            body: Box::new(Formula::not_f(self.pred.clone())),
        };
        let prefix_false = Formula::Forall {
            var: self.var.clone(),
            lo: self.base.clone(),
            hi: hit_idx.clone(),
            body: Box::new(Formula::not_f(self.pred.clone())),
        };
        let hit_true = self.pred.subst(&self.var, &hit_idx);
        let ax_zero = Formula::Implies(
            Box::new(Formula::Cmp(CmpOp::Eq, mask_term.clone(), Term::Int(BigInt::zero()))),
            Box::new(all_false),
        );
        let ax_nonzero = Formula::Implies(
            Box::new(Formula::Cmp(CmpOp::Ne, mask_term.clone(), Term::Int(BigInt::zero()))),
            Box::new(Formula::and_f(vec![
                Formula::Cmp(CmpOp::Ge, tz_t.clone(), Term::Int(BigInt::zero())),
                Formula::Cmp(CmpOp::Lt, tz_t, width_t),
                hit_true,
                prefix_false,
            ])),
        );
        Formula::and_f(vec![
            Formula::Cmp(CmpOp::Ge, mask_term.clone(), Term::Int(BigInt::zero())),
            ax_zero,
            ax_nonzero,
        ])
    }
}

impl<'a> LiftCtx<'a> {
    pub(super) fn scan_simd_lets(
        &mut self,
        blk: &AstBlock,
        mod_vars: &BTreeSet<String>,
        mod_arrays: &BTreeSet<String>,
    ) {
        for s in &blk.stmts {
            if let AstStmt::Let { name, init, .. } = s {
                if mod_vars.contains(name) { continue; }
                if let Some(sym) = self.try_lift_simd(init) {
                    let mut dv = BTreeSet::new();
                    let mut ds = BTreeSet::new();
                    sym.collect_deps(&mut dv, &mut ds);
                    if dv.is_disjoint(mod_vars) && ds.is_disjoint(mod_arrays) {
                        self.simd_env.insert(name.clone(), sym);
                    }
                }
            }
        }
    }

    pub(super) fn try_lift_simd(&self, expr: &AstExpr) -> Option<SimdVecSym> {
        self.try_lift_simd_with(expr, &self.simd_env)
    }

    pub(super) fn try_lift_simd_mask(&self, expr: &AstExpr) -> Option<SimdMaskSym> {
        self.try_lift_simd_mask_with(expr, &self.simd_env, &self.mask_env)
    }

    pub(super) fn build_stmt_simd_snapshots(&self, stmts: &[AstStmt]) -> Vec<SimdEnvSnapshot> {
        let mut snaps = Vec::with_capacity(stmts.len() + 1);
        let mut cur_simd = self.simd_env.clone();
        let mut cur_mask = self.mask_env.clone();
        snaps.push((cur_simd.clone(), cur_mask.clone()));

        let invalidate = |simd: &mut BTreeMap<String, SimdVecSym>,
                          mask: &mut BTreeMap<String, SimdMaskSym>,
                          mv: &BTreeSet<String>,
                          ma: &BTreeSet<String>| {
            if mv.is_empty() && ma.is_empty() { return; }
            simd.retain(|k, v| {
                if mv.contains(k) { return false; }
                let (mut dv, mut ds) = (BTreeSet::new(), BTreeSet::new());
                v.collect_deps(&mut dv, &mut ds);
                dv.is_disjoint(mv) && ds.is_disjoint(ma)
            });
            mask.retain(|k, m| {
                if mv.contains(k) { return false; }
                let (mut dv, mut ds) = (BTreeSet::new(), BTreeSet::new());
                m.collect_deps(&mut dv, &mut ds);
                dv.is_disjoint(mv) && ds.is_disjoint(ma)
            });
        };

        for s in stmts {
            match s {
                AstStmt::Let { name, init, .. } => {
                    let (ts, tm) = (cur_simd.clone(), cur_mask.clone());
                    let lv = self.try_lift_simd_with(init, &ts);
                    let lm = if lv.is_none() { self.try_lift_simd_mask_with(init, &ts, &tm) } else { None };
                    cur_simd.remove(name);
                    cur_mask.remove(name);
                    if let Some(v) = lv { cur_simd.insert(name.clone(), v); }
                    else if let Some(m) = lm { cur_mask.insert(name.clone(), m); }
                }
                AstStmt::AssignVar { name, val } => {
                    let (ts, tm) = (cur_simd.clone(), cur_mask.clone());
                    let lv = self.try_lift_simd_with(val, &ts);
                    let lm = if lv.is_none() { self.try_lift_simd_mask_with(val, &ts, &tm) } else { None };
                    let mut mv = BTreeSet::new();
                    mv.insert(name.clone());
                    invalidate(&mut cur_simd, &mut cur_mask, &mv, &BTreeSet::new());
                    if let Some(v) = lv {
                        let (mut dv, mut ds) = (BTreeSet::new(), BTreeSet::new());
                        v.collect_deps(&mut dv, &mut ds);
                        if !dv.contains(name) { cur_simd.insert(name.clone(), v); }
                    } else if let Some(m) = lm {
                        let (mut dv, mut ds) = (BTreeSet::new(), BTreeSet::new());
                        m.collect_deps(&mut dv, &mut ds);
                        if !dv.contains(name) { cur_mask.insert(name.clone(), m); }
                    }
                }
                AstStmt::AssignIdx { arr, .. } => {
                    let mut ma = BTreeSet::new();
                    ma.insert(arr.clone());
                    invalidate(&mut cur_simd, &mut cur_mask, &BTreeSet::new(), &ma);
                }
                AstStmt::AssignFieldIdx { base, path, .. } => {
                    let mut ma = BTreeSet::new();
                    ma.insert(super::ast::struct_path_var(base, path));
                    invalidate(&mut cur_simd, &mut cur_mask, &BTreeSet::new(), &ma);
                }
                AstStmt::AssignField { base, path, .. } => {
                    let mut mv = BTreeSet::new();
                    mv.insert(super::ast::struct_path_var(base, path));
                    invalidate(&mut cur_simd, &mut cur_mask, &mv, &BTreeSet::new());
                }
                AstStmt::While { body, .. } | AstStmt::ForRange { body, .. } => {
                    let (mut mv, mut ma, mut mac) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
                    collect_modified(body, self.structs, self.methods, &self.var_struct_tys, &mut mv, &mut ma, &mut mac);
                    invalidate(&mut cur_simd, &mut cur_mask, &mv, &ma);
                }
                AstStmt::If { then_b, else_b, .. } => {
                    let (mut mv, mut ma, mut mac) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
                    collect_modified(then_b, self.structs, self.methods, &self.var_struct_tys, &mut mv, &mut ma, &mut mac);
                    if let Some(eb) = else_b {
                        collect_modified(eb, self.structs, self.methods, &self.var_struct_tys, &mut mv, &mut ma, &mut mac);
                    }
                    invalidate(&mut cur_simd, &mut cur_mask, &mv, &ma);
                }
                _ => {}
            }
            snaps.push((cur_simd.clone(), cur_mask.clone()));
        }
        snaps
    }

    pub(super) fn try_lift_simd_with(
        &self,
        expr: &AstExpr,
        simd_env: &BTreeMap<String, SimdVecSym>,
    ) -> Option<SimdVecSym> {
        match expr {
            AstExpr::Var(n) => simd_env.get(n).cloned(),
            AstExpr::Call { callee, args, .. } if args.len() == 1 => {
                let width = match callee.as_str() {
                    "u8x16::splat" => SimdWidthSym::Const(16),
                    "u8x32::splat" => SimdWidthSym::Const(32),
                    "u8x64::splat" => SimdWidthSym::Const(64),
                    "u8xN::splat" => SimdWidthSym::Portable,
                    _ => return None,
                };
                let val = self.lift_term(&args[0].expr).ok()?;
                Some(SimdVecSym::Splat { width, val })
            }
            AstExpr::Call { callee, args, .. } if args.len() == 2 => {
                let width = match callee.as_str() {
                    "u8x16::load" => SimdWidthSym::Const(16),
                    "u8x32::load" => SimdWidthSym::Const(32),
                    "u8x64::load" => SimdWidthSym::Const(64),
                    "u8xN::load" => SimdWidthSym::Portable,
                    _ => return None,
                };
                let AstExpr::Var(arr) = &args[0].expr else { return None; };
                let base = self.lift_term(&args[1].expr).ok()?;
                Some(SimdVecSym::Load { width, arr: arr.clone(), base })
            }
            AstExpr::MethodCall { recv, method, args } if args.len() == 1 => match method.as_str() {
                "eq" => {
                    let SimdVecSym::Load { width: SimdWidthSym::Const(16), arr, base } =
                        self.try_lift_simd_with(recv, simd_env)?
                    else { return None; };
                    let SimdVecSym::Splat { width: SimdWidthSym::Const(16), val: needle } =
                        self.try_lift_simd_with(&args[0].expr, simd_env)?
                    else { return None; };
                    Some(SimdVecSym::EqMask16 { arr, base, needle })
                }
                "and" | "or" | "xor" => {
                    let lhs = self.try_lift_simd_with(recv, simd_env)?;
                    let rhs = self.try_lift_simd_with(&args[0].expr, simd_env)?;
                    if lhs.width() != rhs.width() { return None; }
                    let op = match method.as_str() {
                        "and" => SimdLaneBinOp::And,
                        "or" => SimdLaneBinOp::Or,
                        _ => SimdLaneBinOp::Xor,
                    };
                    Some(SimdVecSym::BinOp { width: lhs.width(), op, lhs: Box::new(lhs), rhs: Box::new(rhs) })
                }
                _ => None,
            },
            _ => None,
        }
    }

    pub(super) fn try_lift_simd_mask_with(
        &self,
        expr: &AstExpr,
        simd_env: &BTreeMap<String, SimdVecSym>,
        mask_env: &BTreeMap<String, SimdMaskSym>,
    ) -> Option<SimdMaskSym> {
        match expr {
            AstExpr::Var(n) => mask_env.get(n).cloned(),
            AstExpr::MethodCall { recv, method, args } if method == "eq_mask" && args.len() == 1 => {
                let lhs = self.try_lift_simd_with(recv, simd_env)?;
                let rhs = self.try_lift_simd_with(&args[0].expr, simd_env)?;
                if lhs.width() != rhs.width() { return None; }
                let base = lhs.common_base().or_else(|| rhs.common_base()).unwrap_or_else(|| Term::Int(BigInt::zero()));
                let var = "__lane_k".to_string();
                let kt = Term::Var(var.clone());
                let lt = lhs.lane_term_at_abs(&kt, &base)?;
                let rt = rhs.lane_term_at_abs(&kt, &base)?;
                Some(SimdMaskSym { width: lhs.width(), base, var, pred: Formula::Cmp(CmpOp::Eq, lt, rt) })
            }
            AstExpr::MethodCall { recv, method, args } if method == "movemask" && args.is_empty() => {
                let v = self.try_lift_simd_with(recv, simd_env)?;
                let base = v.common_base().unwrap_or_else(|| Term::Int(BigInt::zero()));
                let var = "__lane_k".to_string();
                let kt = Term::Var(var.clone());
                let pred = v.lane_msb_set(&kt, &base)?;
                Some(SimdMaskSym { width: v.width(), base, var, pred })
            }
            AstExpr::Bin(op @ (AstBin::BitOr | AstBin::BitAnd), lhs, rhs) => {
                let m1 = self.try_lift_simd_mask_with(lhs, simd_env, mask_env)?;
                let m2 = self.try_lift_simd_mask_with(rhs, simd_env, mask_env)?;
                if m1.width != m2.width || m1.base != m2.base { return None; }
                let p2 = if m2.var == m1.var { m2.pred } else { m2.pred.subst(&m2.var, &Term::Var(m1.var.clone())) };
                let pred = if *op == AstBin::BitOr {
                    Formula::or_f(vec![m1.pred, p2])
                } else {
                    Formula::and_f(vec![m1.pred, p2])
                };
                Some(SimdMaskSym { width: m1.width, base: m1.base, var: m1.var, pred })
            }
            _ => None,
        }
    }
}

pub(super) fn expr_uses_portable_u8xn(expr: &AstExpr) -> bool {
    match expr {
        AstExpr::Call { callee, args, .. } => {
            matches!(callee.as_str(), "u8xN::lanes" | "u8xN::splat" | "u8xN::load")
                || args.iter().any(|a| expr_uses_portable_u8xn(&a.expr))
        }
        AstExpr::MethodCall { recv, args, .. } => {
            expr_uses_portable_u8xn(recv) || args.iter().any(|a| expr_uses_portable_u8xn(&a.expr))
        }
        AstExpr::Bin(_, a, b) | AstExpr::Cmp(_, a, b) | AstExpr::Logic { a, b, .. }
        | AstExpr::Implies(a, b) | AstExpr::Min(a, b) | AstExpr::Max(a, b) => {
            expr_uses_portable_u8xn(a) || expr_uses_portable_u8xn(b)
        }
        AstExpr::Not(e) | AstExpr::Neg(e) | AstExpr::Cast(e, _) | AstExpr::Field(e, _) => {
            expr_uses_portable_u8xn(e)
        }
        AstExpr::Index(b, i) => expr_uses_portable_u8xn(b) || expr_uses_portable_u8xn(i),
        AstExpr::If { cond, then_b, else_b } => {
            expr_uses_portable_u8xn(cond)
                || block_uses_portable_u8xn(then_b)
                || else_b.as_ref().is_some_and(block_uses_portable_u8xn)
        }
        AstExpr::Block(b) => block_uses_portable_u8xn(b),
        _ => false,
    }
}

pub(super) fn block_uses_portable_u8xn(blk: &AstBlock) -> bool {
    for s in &blk.stmts {
        let hit = match s {
            AstStmt::Let { init, .. } => expr_uses_portable_u8xn(init),
            AstStmt::AssignVar { val, .. } | AstStmt::AssignField { val, .. } => expr_uses_portable_u8xn(val),
            AstStmt::AssignIdx { idx, val, .. } | AstStmt::AssignFieldIdx { idx, val, .. } => {
                expr_uses_portable_u8xn(idx) || expr_uses_portable_u8xn(val)
            }
            AstStmt::Return(v) => v.as_ref().is_some_and(expr_uses_portable_u8xn),
            AstStmt::Expr(e) => expr_uses_portable_u8xn(e),
            AstStmt::If { cond, then_b, else_b } => {
                expr_uses_portable_u8xn(cond)
                    || block_uses_portable_u8xn(then_b)
                    || else_b.as_ref().is_some_and(block_uses_portable_u8xn)
            }
            AstStmt::While { cond, body, .. } => {
                expr_uses_portable_u8xn(cond) || block_uses_portable_u8xn(body)
            }
            AstStmt::ForRange { body, .. } => block_uses_portable_u8xn(body),
            _ => false,
        };
        if hit { return true; }
    }
    blk.tail.as_deref().is_some_and(expr_uses_portable_u8xn)
}
