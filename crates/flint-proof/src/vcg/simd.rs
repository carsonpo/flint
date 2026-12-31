use super::types::{VcgContext, is_power_of_two_u64};
use super::wp::collect_modified;
use crate::logic::{Formula, Term};
use flint_syntax::*;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum SimdWidthSym {
    Const(u64),
    Portable,
}

impl SimdWidthSym {
    pub(super) fn to_term(&self) -> Term {
        match self {
            SimdWidthSym::Const(n) => Term::int(*n as i128),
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
                    Term::add(base.clone(), Term::sub(abs_k.clone(), common_base.clone()))
                };
                Some(Term::Select { arr: arr.clone(), idx: Box::new(idx) })
            }
            SimdVecSym::EqMask16 { .. } | SimdVecSym::BinOp { .. } => None,
        }
    }

    pub(super) fn lane_is_nonzero(&self, abs_k: &Term, common_base: &Term) -> Option<Formula> {
        match self {
            SimdVecSym::Splat { val, .. } => Some(Formula::Ne(val.clone(), Term::int(0))),
            SimdVecSym::Load { .. } => {
                let t = self.lane_term_at_abs(abs_k, common_base)?;
                Some(Formula::Ne(t, Term::int(0)))
            }
            SimdVecSym::EqMask16 { arr, base, needle } => {
                let idx = if base == common_base {
                    abs_k.clone()
                } else {
                    Term::add(base.clone(), Term::sub(abs_k.clone(), common_base.clone()))
                };
                Some(Formula::Eq(
                    Term::Select { arr: arr.clone(), idx: Box::new(idx) },
                    needle.clone(),
                ))
            }
            SimdVecSym::BinOp { op: SimdLaneBinOp::Or, lhs, rhs, .. } => Some(Formula::or(vec![
                lhs.lane_is_nonzero(abs_k, common_base)?,
                rhs.lane_is_nonzero(abs_k, common_base)?,
            ])),
            SimdVecSym::BinOp { op: SimdLaneBinOp::Xor, lhs, rhs, .. } => {
                let lt = lhs.lane_term_at_abs(abs_k, common_base)?;
                let rt = rhs.lane_term_at_abs(abs_k, common_base)?;
                Some(Formula::Ne(lt, rt))
            }
            SimdVecSym::BinOp { op: SimdLaneBinOp::And, lhs, rhs, .. } => {
                let (vec_side, mask_const) = match (lhs.as_ref(), rhs.as_ref()) {
                    (v, SimdVecSym::Splat { val: Term::Int(m), .. })
                        if m.to_i128().is_some_and(|x| (0..=255).contains(&x)) =>
                    {
                        (v, m.to_i128().unwrap())
                    }
                    (SimdVecSym::Splat { val: Term::Int(m), .. }, v)
                        if m.to_i128().is_some_and(|x| (0..=255).contains(&x)) =>
                    {
                        (v, m.to_i128().unwrap())
                    }
                    _ => return None,
                };
                if mask_const == 0 {
                    return Some(Formula::False);
                }
                if mask_const == 255 {
                    return vec_side.lane_is_nonzero(abs_k, common_base);
                }
                let t = vec_side.lane_term_at_abs(abs_k, common_base)?;
                let top_thresh = 256 - mask_const;
                if top_thresh > 0 && is_power_of_two_u64(top_thresh as u64) {
                    // For u8 `t in 0..=255` and high-bit mask `256 - 2^b` (e.g. 0x80, 0xC0, 0xE0, 0xF0):
                    // `(t & mask) != 0` <==> `t >= 2^b`
                    return Some(Formula::Ge(t, Term::int(top_thresh)));
                }
                if is_power_of_two_u64((mask_const + 1) as u64) {
                    // For low-bit mask `2^b - 1`: `(t & mask) != 0` <==> `(t % 2^b) != 0`
                    return Some(Formula::Ne(Term::rem(t, Term::int(mask_const + 1)), Term::int(0)));
                }
                None
            }
        }
    }

    pub(super) fn lane_msb_set(&self, abs_k: &Term, common_base: &Term) -> Option<Formula> {
        match self {
            SimdVecSym::Splat { val, .. } => Some(Formula::Ge(val.clone(), Term::int(128))),
            SimdVecSym::Load { .. } => {
                let t = self.lane_term_at_abs(abs_k, common_base)?;
                Some(Formula::Ge(t, Term::int(128)))
            }
            SimdVecSym::EqMask16 { arr, base, needle } => {
                let idx = if base == common_base {
                    abs_k.clone()
                } else {
                    Term::add(base.clone(), Term::sub(abs_k.clone(), common_base.clone()))
                };
                Some(Formula::Eq(
                    Term::Select { arr: arr.clone(), idx: Box::new(idx) },
                    needle.clone(),
                ))
            }
            SimdVecSym::BinOp { op: SimdLaneBinOp::Or, lhs, rhs, .. } => Some(Formula::or(vec![
                lhs.lane_msb_set(abs_k, common_base)?,
                rhs.lane_msb_set(abs_k, common_base)?,
            ])),
            SimdVecSym::BinOp { op: SimdLaneBinOp::And, lhs, rhs, .. } => Some(Formula::and(vec![
                lhs.lane_msb_set(abs_k, common_base)?,
                rhs.lane_msb_set(abs_k, common_base)?,
            ])),
            SimdVecSym::BinOp { op: SimdLaneBinOp::Xor, lhs, rhs, .. } => {
                let a = lhs.lane_msb_set(abs_k, common_base)?;
                let b = rhs.lane_msb_set(abs_k, common_base)?;
                Some(Formula::or(vec![
                    Formula::and(vec![a.clone(), Formula::not(b.clone())]),
                    Formula::and(vec![Formula::not(a), b]),
                ]))
            }
        }
    }

    pub(super) fn collect_deps(&self, vars: &mut BTreeSet<String>, slices: &mut BTreeSet<String>) {
        match self {
            SimdVecSym::Splat { val, .. } => val.collect_vars(vars),
            SimdVecSym::Load { arr, base, .. } => {
                slices.insert(arr.clone());
                base.collect_vars(vars);
            }
            SimdVecSym::EqMask16 { arr, base, needle } => {
                slices.insert(arr.clone());
                base.collect_vars(vars);
                needle.collect_vars(vars);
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
        self.base.collect_vars(vars);
        let mut pv = BTreeSet::new();
        self.pred.collect_vars(&mut pv);
        pv.remove(&self.var);
        vars.extend(pv);
        self.pred.collect_slices(slices);
    }

    /// Build exact relational axioms for `mask_term = <SimdMaskSym>`:
    ///   - `mask >= 0`
    ///   - `(mask == 0) => forall k in base..(base + L): !pred(k)`
    ///   - `(mask != 0) => (0 <= tz < L && pred(base + tz) && forall k in base..(base + tz): !pred(k))`
    pub(super) fn axioms_for(&self, mask_term: &Term) -> Formula {
        let width_t = self.width.to_term();
        let hi_t = Term::add(self.base.clone(), width_t.clone());
        let tz_t = Term::Uninterp {
            name: "trailing_zeros".to_string(),
            args: vec![mask_term.clone()],
        };
        let hit_idx = Term::add(self.base.clone(), tz_t.clone());
        let all_false = Formula::forall(
            self.var.clone(),
            self.base.clone(),
            hi_t,
            Formula::not(self.pred.clone()),
        );
        let prefix_false = Formula::forall(
            self.var.clone(),
            self.base.clone(),
            hit_idx.clone(),
            Formula::not(self.pred.clone()),
        );
        let hit_true = self.pred.subst(&self.var, &hit_idx);
        let ax_zero = Formula::implies(Formula::Eq(mask_term.clone(), Term::int(0)), all_false);
        let ax_nonzero = Formula::implies(
            Formula::Ne(mask_term.clone(), Term::int(0)),
            Formula::and(vec![
                Formula::Ge(tz_t.clone(), Term::int(0)),
                Formula::Lt(tz_t, width_t),
                hit_true,
                prefix_false,
            ]),
        );
        Formula::and(vec![
            Formula::Ge(mask_term.clone(), Term::int(0)),
            ax_zero,
            ax_nonzero,
        ])
    }
}

pub(super) const SIMD_U8_LANES_SYM: &str = "__u8xN_lanes";
pub(super) type SimdEnvSnapshot = (BTreeMap<String, SimdVecSym>, BTreeMap<String, SimdMaskSym>);

impl<'a> VcgContext<'a> {
    pub(super) fn scan_simd_lets(
        &mut self,
        blk: &Block,
        mod_vars: &BTreeSet<String>,
        mod_arrays: &BTreeSet<String>,
    ) {
        for s in &blk.stmts {
            if let Stmt::Let { name, init, .. } = s {
                if mod_vars.contains(name) {
                    continue;
                }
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

    pub(super) fn try_lift_simd(&self, expr: &Expr) -> Option<SimdVecSym> {
        self.try_lift_simd_with(expr, &self.simd_env)
    }

    pub(super) fn try_lift_simd_mask(&self, expr: &Expr) -> Option<SimdMaskSym> {
        self.try_lift_simd_mask_with(expr, &self.simd_env, &self.mask_env)
    }

    pub(super) fn build_stmt_simd_snapshots(&self, stmts: &[Stmt]) -> Vec<SimdEnvSnapshot> {
        let mut snaps = Vec::with_capacity(stmts.len() + 1);
        let mut cur_simd = self.simd_env.clone();
        let mut cur_mask = self.mask_env.clone();
        snaps.push((cur_simd.clone(), cur_mask.clone()));

        let invalidate = |simd: &mut BTreeMap<String, SimdVecSym>,
                          mask: &mut BTreeMap<String, SimdMaskSym>,
                          mv: &BTreeSet<String>,
                          ma: &BTreeSet<String>| {
            if mv.is_empty() && ma.is_empty() {
                return;
            }
            simd.retain(|k, v| {
                if mv.contains(k) {
                    return false;
                }
                let mut dv = BTreeSet::new();
                let mut ds = BTreeSet::new();
                v.collect_deps(&mut dv, &mut ds);
                dv.is_disjoint(mv) && ds.is_disjoint(ma)
            });
            mask.retain(|k, m| {
                if mv.contains(k) {
                    return false;
                }
                let mut dv = BTreeSet::new();
                let mut ds = BTreeSet::new();
                m.collect_deps(&mut dv, &mut ds);
                dv.is_disjoint(mv) && ds.is_disjoint(ma)
            });
        };

        for s in stmts {
            match s {
                Stmt::Let { name, init, .. } => {
                    // Lift using current forward env
                    let tmp_ctx_simd = cur_simd.clone();
                    let tmp_ctx_mask = cur_mask.clone();
                    let lifted_v = self.try_lift_simd_with(init, &tmp_ctx_simd);
                    let lifted_m = if lifted_v.is_none() {
                        self.try_lift_simd_mask_with(init, &tmp_ctx_simd, &tmp_ctx_mask)
                    } else {
                        None
                    };
                    cur_simd.remove(name);
                    cur_mask.remove(name);
                    if let Some(v) = lifted_v {
                        cur_simd.insert(name.clone(), v);
                    } else if let Some(m) = lifted_m {
                        cur_mask.insert(name.clone(), m);
                    }
                }
                Stmt::Assign { target: LValue::Var(name, _), value, .. } => {
                    let tmp_ctx_simd = cur_simd.clone();
                    let tmp_ctx_mask = cur_mask.clone();
                    let lifted_v = self.try_lift_simd_with(value, &tmp_ctx_simd);
                    let lifted_m = if lifted_v.is_none() {
                        self.try_lift_simd_mask_with(value, &tmp_ctx_simd, &tmp_ctx_mask)
                    } else {
                        None
                    };
                    let mut mv = BTreeSet::new();
                    mv.insert(name.clone());
                    invalidate(&mut cur_simd, &mut cur_mask, &mv, &BTreeSet::new());
                    if let Some(v) = lifted_v {
                        let mut dv = BTreeSet::new();
                        let mut ds = BTreeSet::new();
                        v.collect_deps(&mut dv, &mut ds);
                        if !dv.contains(name) {
                            cur_simd.insert(name.clone(), v);
                        }
                    } else if let Some(m) = lifted_m {
                        let mut dv = BTreeSet::new();
                        let mut ds = BTreeSet::new();
                        m.collect_deps(&mut dv, &mut ds);
                        if !dv.contains(name) {
                            cur_mask.insert(name.clone(), m);
                        }
                    }
                }
                Stmt::Assign { target: LValue::Index { base, .. }, .. } => {
                    let mut ma = BTreeSet::new();
                    ma.insert(base.clone());
                    invalidate(&mut cur_simd, &mut cur_mask, &BTreeSet::new(), &ma);
                }
                Stmt::Assign { target: LValue::FieldIndex { base, field, .. }, .. } => {
                    let mut ma = BTreeSet::new();
                    ma.insert(super::types::struct_field_var(base, field));
                    invalidate(&mut cur_simd, &mut cur_mask, &BTreeSet::new(), &ma);
                }
                Stmt::Assign { target: LValue::Field { base, field, .. }, .. } => {
                    let mut mv = BTreeSet::new();
                    mv.insert(super::types::struct_field_var(base, field));
                    invalidate(&mut cur_simd, &mut cur_mask, &mv, &BTreeSet::new());
                }
                Stmt::Assign { target: LValue::Place(place, _), .. } => {
                    let mut mv = BTreeSet::new();
                    let mut ma = BTreeSet::new();
                    if let Some((root, path)) = super::types::extract_field_path(place) {
                        mv.insert(super::types::struct_path_var(&root, &path));
                    } else if let ExprKind::Index { base, .. } = &place.kind {
                        if let Some(arr) = self.extract_slice_var(base) {
                            ma.insert(arr);
                        }
                    }
                    invalidate(&mut cur_simd, &mut cur_mask, &mv, &ma);
                }
                Stmt::While { body, .. } | Stmt::ForRange { body, .. } | Stmt::Provide { body, .. } => {
                    let mut mv = BTreeSet::new();
                    let mut ma = BTreeSet::new();
                    let mut mac = BTreeSet::new();
                    collect_modified(body, &self.structs, &self.methods, &self.var_struct_tys, &mut mv, &mut ma, &mut mac);
                    invalidate(&mut cur_simd, &mut cur_mask, &mv, &ma);
                }
                Stmt::If { then_blk, else_blk, .. } => {
                    let mut mv = BTreeSet::new();
                    let mut ma = BTreeSet::new();
                    let mut mac = BTreeSet::new();
                    collect_modified(then_blk, &self.structs, &self.methods, &self.var_struct_tys, &mut mv, &mut ma, &mut mac);
                    if let Some(eb) = else_blk {
                        collect_modified(eb, &self.structs, &self.methods, &self.var_struct_tys, &mut mv, &mut ma, &mut mac);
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
        expr: &Expr,
        simd_env: &BTreeMap<String, SimdVecSym>,
    ) -> Option<SimdVecSym> {
        match &expr.kind {
            ExprKind::Var(n) => simd_env.get(n).cloned(),
            ExprKind::Call { callee, args, .. } if args.len() == 1 => {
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
            ExprKind::Call { callee, args, .. } if args.len() == 2 => {
                let width = match callee.as_str() {
                    "u8x16::load" => SimdWidthSym::Const(16),
                    "u8x32::load" => SimdWidthSym::Const(32),
                    "u8x64::load" => SimdWidthSym::Const(64),
                    "u8xN::load" => SimdWidthSym::Portable,
                    _ => return None,
                };
                let ExprKind::Var(arr) = &args[0].expr.kind else { return None };
                let base = self.lift_term(&args[1].expr).ok()?;
                Some(SimdVecSym::Load { width, arr: arr.clone(), base })
            }
            ExprKind::MethodCall { receiver, method, args, .. } if args.len() == 1 => {
                match method.as_str() {
                    "eq" => {
                        let SimdVecSym::Load { width: SimdWidthSym::Const(16), arr, base } =
                            self.try_lift_simd_with(receiver, simd_env)?
                        else {
                            return None;
                        };
                        let SimdVecSym::Splat { width: SimdWidthSym::Const(16), val: needle } =
                            self.try_lift_simd_with(&args[0].expr, simd_env)?
                        else {
                            return None;
                        };
                        Some(SimdVecSym::EqMask16 { arr, base, needle })
                    }
                    "and" | "or" | "xor" => {
                        let lhs = self.try_lift_simd_with(receiver, simd_env)?;
                        let rhs = self.try_lift_simd_with(&args[0].expr, simd_env)?;
                        if lhs.width() != rhs.width() {
                            return None;
                        }
                        let op = match method.as_str() {
                            "and" => SimdLaneBinOp::And,
                            "or" => SimdLaneBinOp::Or,
                            _ => SimdLaneBinOp::Xor,
                        };
                        Some(SimdVecSym::BinOp {
                            width: lhs.width(),
                            op,
                            lhs: Box::new(lhs),
                            rhs: Box::new(rhs),
                        })
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    pub(super) fn try_lift_simd_mask_with(
        &self,
        expr: &Expr,
        simd_env: &BTreeMap<String, SimdVecSym>,
        mask_env: &BTreeMap<String, SimdMaskSym>,
    ) -> Option<SimdMaskSym> {
        match &expr.kind {
            ExprKind::Var(n) => mask_env.get(n).cloned(),
            ExprKind::MethodCall { receiver, method, args, .. }
                if method == "eq_mask" && args.len() == 1 =>
            {
                let lhs = self.try_lift_simd_with(receiver, simd_env)?;
                let rhs = self.try_lift_simd_with(&args[0].expr, simd_env)?;
                if lhs.width() != rhs.width() {
                    return None;
                }
                let base = lhs.common_base().or_else(|| rhs.common_base()).unwrap_or_else(|| Term::int(0));
                let var = "__lane_k".to_string();
                let kt = Term::Var(var.clone());
                let lt = lhs.lane_term_at_abs(&kt, &base)?;
                let rt = rhs.lane_term_at_abs(&kt, &base)?;
                Some(SimdMaskSym {
                    width: lhs.width(),
                    base,
                    var,
                    pred: Formula::Eq(lt, rt),
                })
            }
            ExprKind::MethodCall { receiver, method, args, .. }
                if method == "movemask" && args.is_empty() =>
            {
                let v = self.try_lift_simd_with(receiver, simd_env)?;
                let base = v.common_base().unwrap_or_else(|| Term::int(0));
                let var = "__lane_k".to_string();
                let kt = Term::Var(var.clone());
                let pred = v.lane_msb_set(&kt, &base)?;
                Some(SimdMaskSym { width: v.width(), base, var, pred })
            }
            ExprKind::Binary { op: BinOp::BitOr | BinOp::BitAnd, lhs, rhs } => {
                let m1 = self.try_lift_simd_mask_with(lhs, simd_env, mask_env)?;
                let m2 = self.try_lift_simd_mask_with(rhs, simd_env, mask_env)?;
                if m1.width != m2.width || m1.base != m2.base {
                    return None;
                }
                let p2 = if m2.var == m1.var {
                    m2.pred
                } else {
                    m2.pred.subst(&m2.var, &Term::Var(m1.var.clone()))
                };
                let pred = if matches!(expr.kind, ExprKind::Binary { op: BinOp::BitOr, .. }) {
                    Formula::or(vec![m1.pred, p2])
                } else {
                    Formula::and(vec![m1.pred, p2])
                };
                Some(SimdMaskSym {
                    width: m1.width,
                    base: m1.base,
                    var: m1.var,
                    pred,
                })
            }
            _ => None,
        }
    }
}

pub(super) fn expr_uses_portable_u8xn(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Call { callee, args, .. } => {
            matches!(callee.as_str(), "u8xN::lanes" | "u8xN::splat" | "u8xN::load")
                || args.iter().any(|a| expr_uses_portable_u8xn(&a.expr))
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            expr_uses_portable_u8xn(receiver)
                || args.iter().any(|a| expr_uses_portable_u8xn(&a.expr))
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            expr_uses_portable_u8xn(lhs) || expr_uses_portable_u8xn(rhs)
        }
        ExprKind::Not(e) | ExprKind::Cast { expr: e, .. } => expr_uses_portable_u8xn(e),
        ExprKind::Index { base, index } => {
            expr_uses_portable_u8xn(base) || expr_uses_portable_u8xn(index)
        }
        ExprKind::If { cond, then_blk, else_blk } => {
            expr_uses_portable_u8xn(cond)
                || block_uses_portable_u8xn(then_blk)
                || else_blk.as_ref().is_some_and(block_uses_portable_u8xn)
        }
        ExprKind::Block(b) => block_uses_portable_u8xn(b),
        _ => false,
    }
}

pub(super) fn block_uses_portable_u8xn(blk: &Block) -> bool {
    for s in &blk.stmts {
        let hit = match s {
            Stmt::Let { init, .. } => expr_uses_portable_u8xn(init),
            Stmt::Assign { value, .. } => expr_uses_portable_u8xn(value),
            Stmt::Return { value, .. } => value.as_ref().is_some_and(expr_uses_portable_u8xn),
            Stmt::Expr { expr, .. } => expr_uses_portable_u8xn(expr),
            Stmt::If { cond, then_blk, else_blk, .. } => {
                expr_uses_portable_u8xn(cond)
                    || block_uses_portable_u8xn(then_blk)
                    || else_blk.as_ref().is_some_and(block_uses_portable_u8xn)
            }
            Stmt::While { cond, body, .. } => {
                expr_uses_portable_u8xn(cond) || block_uses_portable_u8xn(body)
            }
            Stmt::ForRange { body, .. } | Stmt::Provide { body, .. } => {
                block_uses_portable_u8xn(body)
            }
            _ => false,
        };
        if hit {
            return true;
        }
    }
    blk.tail.as_deref().is_some_and(expr_uses_portable_u8xn)
}

