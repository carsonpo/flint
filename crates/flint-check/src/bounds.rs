//! Tier-1 static bounds & interval prover, wraparound guards, and condition refinement.

use super::*;

/// Canonical structural representation of a pure integer expression for Tier-1 narrowing.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum SymExpr {
    Const(u64),
    Var(String),
    Field(Box<SymExpr>, String),
    /// Normalized flat sum of non-constant terms (sorted, same integer bit-width `bits`)
    /// plus a non-negative constant offset `const_off`.
    Sum {
        bits: u32,
        terms: Vec<SymExpr>,
        const_off: u64,
    },
    /// Difference `lhs - rhs` (non-commutative).
    Sub(Box<SymExpr>, Box<SymExpr>),
    /// Normalized flat product of non-constant factors (sorted, same integer bit-width `bits`)
    /// times a constant factor `coeff`.
    Mul {
        bits: u32,
        factors: Vec<SymExpr>,
        coeff: u64,
    },
    /// Other pure deterministic binary operations (`&`, `|`, `^`, `<<`, `>>`, `/`, `%`).
    Bin(u8, Box<SymExpr>, Box<SymExpr>),
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct SymBoundInfo {
    pub margin: u64,
    pub is_dynamic: bool,
    pub span: Span,
}

/// Upper bound that the Tier-1 prover uses for a length and for a loop counter.
///
/// No slice or buffer has more than `2^63 - 1` elements. A counter that starts at or below this
/// bound, and that grows by at most [`MAX_LOOP_STEP`] for each assignment, cannot get near
/// `u64::MAX`: that needs more than `2^50` assignments.
pub(crate) const COUNTER_MAX: u64 = i64::MAX as u64;
pub(crate) const MAX_LOOP_STEP: u64 = 4096;
/// A sum of values below [`COUNTER_MAX`] is accepted only with this margin before `u64::MAX`, so
/// that the growth above cannot make it wrap.
const COUNTER_MARGIN: u64 = 1 << 62;

/// `a + b` if the 64-bit sum cannot wrap.
fn add_no_wrap(a: u64, b: u64) -> Option<u64> {
    let sum = a.checked_add(b)?;
    (sum <= u64::MAX - COUNTER_MARGIN || a == 0 || b == 0).then_some(sum)
}

/// The part of `iv` that a value of type `ty` can have. A value above the maximum of the type
/// wraps, so then the result is each value of an unsigned type, or unknown for a signed type.
pub(crate) fn fit_interval(iv: Option<(u64, u64)>, ty: &Ty) -> Option<(u64, u64)> {
    let max = int_ty_max(ty);
    match iv {
        Some((_, hi)) if hi <= max => iv,
        _ if ty.is_signed_int() || !ty.is_int() => None,
        _ => Some((0, max)),
    }
}

fn max_for_bits(bits: u32) -> u64 {
    match bits {
        8 => u8::MAX as u64,
        16 => u16::MAX as u64,
        32 => u32::MAX as u64,
        _ => u64::MAX,
    }
}

impl SymExpr {
    pub(crate) fn collect_vars(&self, out: &mut BTreeSet<String>) {
        match self {
            SymExpr::Const(_) => {}
            SymExpr::Var(v) => {
                out.insert(v.clone());
            }
            SymExpr::Field(base, _) => base.collect_vars(out),
            SymExpr::Sum { terms, .. } => {
                for t in terms {
                    t.collect_vars(out);
                }
            }
            SymExpr::Sub(l, r) | SymExpr::Bin(_, l, r) => {
                l.collect_vars(out);
                r.collect_vars(out);
            }
            SymExpr::Mul { factors, .. } => {
                for f in factors {
                    f.collect_vars(out);
                }
            }
        }
    }

    pub(crate) fn mentions_var(&self, name: &str) -> bool {
        match self {
            SymExpr::Const(_) => false,
            SymExpr::Var(v) => v == name,
            SymExpr::Field(base, _) => base.mentions_var(name),
            SymExpr::Sum { terms, .. } => terms.iter().any(|t| t.mentions_var(name)),
            SymExpr::Sub(l, r) | SymExpr::Bin(_, l, r) => {
                l.mentions_var(name) || r.mentions_var(name)
            }
            SymExpr::Mul { factors, .. } => factors.iter().any(|f| f.mentions_var(name)),
        }
    }

    pub(crate) fn mentions_field(&self, base_name: &str, field_name: &str) -> bool {
        match self {
            SymExpr::Const(_) => false,
            SymExpr::Var(v) => v == base_name,
            SymExpr::Field(base, f) => {
                if matches!(base.as_ref(), SymExpr::Var(v) if v == base_name) {
                    f == field_name
                } else {
                    base.mentions_field(base_name, field_name)
                }
            }
            SymExpr::Sum { terms, .. } => {
                terms.iter().any(|t| t.mentions_field(base_name, field_name))
            }
            SymExpr::Sub(l, r) | SymExpr::Bin(_, l, r) => {
                l.mentions_field(base_name, field_name) || r.mentions_field(base_name, field_name)
            }
            SymExpr::Mul { factors, .. } => factors
                .iter()
                .any(|f| f.mentions_field(base_name, field_name)),
        }
    }

    pub(crate) fn all_vars_in(&self, allowed: &BTreeSet<String>) -> bool {
        let mut vars = BTreeSet::new();
        self.collect_vars(&mut vars);
        vars.iter().all(|v| allowed.contains(v))
    }

    pub(crate) fn split_const_offset(&self) -> Option<(SymExpr, u64, u32)> {
        match self {
            SymExpr::Sum { bits, terms, const_off } if *const_off > 0 => {
                let base = if terms.len() == 1 {
                    terms[0].clone()
                } else {
                    SymExpr::Sum {
                        bits: *bits,
                        terms: terms.clone(),
                        const_off: 0,
                    }
                };
                Some((base, *const_off, *bits))
            }
            _ => None,
        }
    }
}

/// Upper bound of `sym` from guards alone: `sym <= K`, `sym <= buf.len` or `sym <= var`.
fn guarded_upper_bound(sym: &SymExpr, env: &Env) -> Option<u64> {
    let konst = env.sym_upper_const.get(sym).map(|(hi, _)| *hi);
    let from = (sym.clone(), String::new());
    let is_sym = |k: &&(SymExpr, String)| k.0 == *sym;
    let le_len = env.sym_le_slice.range(from.clone()..).next().filter(is_sym).is_some()
        || matches!(sym, SymExpr::Var(v) if env.vars.get(v).is_some_and(|vi| {
            vi.le_slice.is_some() || !vi.slice_margin.is_empty()
        }));
    let le_var = env
        .sym_le_var
        .range(from.clone()..)
        .take_while(is_sym)
        .chain(env.sym_lt_var.range(from..).take_while(is_sym))
        .filter_map(|(_, v)| env.vars.get(v))
        .filter(|vi| !vi.ty.is_signed_int())
        .map(|vi| if vi.le_slice.is_some() { vi.interval.1.min(COUNTER_MAX) } else { vi.interval.1 })
        .min();
    [konst, le_len.then_some(COUNTER_MAX), le_var].into_iter().flatten().min()
}

fn sym_expr_upper_bound(sym: &SymExpr, env: &Env) -> Option<u64> {
    let mut best: Option<u64> = guarded_upper_bound(sym, env);
    let computed = match sym {
        SymExpr::Const(c) => Some(*c),
        SymExpr::Var(v) => env.vars.get(v).and_then(|vi| {
            if vi.ty.is_signed_int() || vi.ty.is_int128() {
                None
            } else {
                Some(vi.interval.1)
            }
        }),
        SymExpr::Field(_, _) | SymExpr::Sub(_, _) => None,
        SymExpr::Sum { bits, terms, const_off } => {
            if *bits < 64 {
                let max_w = max_for_bits(*bits);
                let exact = terms.iter().try_fold(*const_off, |acc, t| {
                    let th = sym_expr_upper_bound(t, env)?;
                    acc.checked_add(th).filter(|&s| s <= max_w)
                });
                Some(exact.unwrap_or(max_w))
            } else {
                terms.iter().try_fold(*const_off, |acc, t| {
                    let th = sym_expr_upper_bound(t, env)?;
                    add_no_wrap(acc, th)
                })
            }
        }
        SymExpr::Mul { bits, factors, coeff } => {
            if *bits < 64 {
                let max_w = max_for_bits(*bits);
                let exact = factors.iter().try_fold(*coeff, |acc, f| {
                    let fh = sym_expr_upper_bound(f, env)?;
                    acc.checked_mul(fh).filter(|&p| p <= max_w)
                });
                Some(exact.unwrap_or(max_w))
            } else {
                factors.iter().try_fold(*coeff, |acc, f| {
                    let fh = sym_expr_upper_bound(f, env)?;
                    acc.checked_mul(fh)
                })
            }
        }
        SymExpr::Bin(op_tag, l, r) => {
            if *op_tag == 1 {
                // BitAnd
                match (sym_expr_upper_bound(l, env), sym_expr_upper_bound(r, env)) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (Some(a), None) | (None, Some(a)) => Some(a),
                    (None, None) => None,
                }
            } else {
                None
            }
        }
    };
    if let Some(c) = computed {
        best = Some(best.map_or(c, |b| b.min(c)));
    }
    best
}

pub(crate) fn format_interval(lo: u64, hi: u64) -> String {
    if hi == u64::MAX {
        format!("[{lo}..∞)")
    } else if lo == hi {
        format!("[{lo}]")
    } else {
        format!("[{lo}..={hi}]")
    }
}

pub(crate) fn format_opt_interval(iv: Option<(u64, u64)>) -> String {
    match iv {
        Some((lo, hi)) => format_interval(lo, hi),
        None => "unknown".to_string(),
    }
}

pub(crate) fn format_expr_brief(expr: &Expr) -> String {
    match &expr.kind {
        ExprKind::Var(n) => n.clone(),
        ExprKind::Int(v) => v.to_string(),
        ExprKind::Byte(b) => b.to_string(),
        ExprKind::Bool(b) => b.to_string(),
        ExprKind::Field { base, field } => format!("{}.{field}", format_expr_brief(base)),
        ExprKind::Binary { op, lhs, rhs } => {
            let op_s = match op {
                BinOp::Add => "+",
                BinOp::Sub => "-",
                BinOp::Mul => "*",
                BinOp::Div => "/",
                BinOp::Mod => "%",
                BinOp::BitAnd => "&",
                BinOp::BitOr => "|",
                BinOp::BitXor => "^",
                BinOp::Shl => "<<",
                BinOp::Shr => ">>",
                BinOp::Eq => "==",
                BinOp::Ne => "!=",
                BinOp::Lt => "<",
                BinOp::Le => "<=",
                BinOp::Gt => ">",
                BinOp::Ge => ">=",
                BinOp::And => "&&",
                BinOp::Or => "||",
                BinOp::Implies => "=>",
            };
            format!("{} {op_s} {}", format_expr_brief(lhs), format_expr_brief(rhs))
        }
        ExprKind::Call { callee, args, .. } if args.is_empty() => format!("{callee}()"),
        ExprKind::Call { callee, .. } => format!("{callee}(...)"),
        _ => "idx".to_string(),
    }
}

impl<'a> Checker<'a> {
    pub(crate) fn check_slice_index_bounds(
        &mut self,
        slice_expr: &Expr,
        idx_expr: &Expr,
        width: u64,
        span: Span,
        env: &Env,
    ) {
        let Some(slice_path) = expr_buf_path(slice_expr) else {
            self.diags.push(
                Diag::error(
                    "F301",
                    span,
                    "indexing requires a named slice/buffer or struct buffer field for Tier-1 bounds proof",
                )
                .with_help("bind the slice/buffer to a local variable first (`let s = ...`)"),
            );
            return;
        };
        self.check_path_index_bounds(&slice_path, idx_expr, width, span, env);
    }

    pub(crate) fn check_path_index_bounds(
        &mut self,
        slice_name: &str,
        idx_expr: &Expr,
        width: u64,
        span: Span,
        env: &Env,
    ) {
        let (mut proven, mut is_runtime_guard, mut reason) = match &idx_expr.kind {
            ExprKind::Var(idx_name) => {
                if let Some(v) = env.vars.get(idx_name) {
                    let ok = v
                        .slice_margin
                        .get(slice_name)
                        .map(|margin| *margin >= width)
                        .unwrap_or(false);
                    let dyn_g = ok && v.dynamic_guard_margin.contains(slice_name);
                    let r = if dyn_g { "if/while guard" } else { "loop/refined margin" };
                    (ok, dyn_g, r)
                } else {
                    (false, false, "")
                }
            }
            ExprKind::Int(0) => {
                let ok = width == 1 && env.nonempty_bufs.contains(slice_name);
                (ok, ok, "non-empty check")
            }
            ExprKind::Binary { op: BinOp::Add, lhs, rhs } => {
                if let (ExprKind::Var(idx_name), Some(k)) =
                    (&lhs.kind, expr_const_u64(rhs, env, self.target))
                {
                    if let Some(v) = env.vars.get(idx_name) {
                        let ok = v
                            .slice_margin
                            .get(slice_name)
                            .map(|margin| *margin >= k.saturating_add(width))
                            .unwrap_or(false);
                        let dyn_g = ok && v.dynamic_guard_margin.contains(slice_name);
                        let r = if dyn_g { "if/while margin guard" } else { "loop stride margin" };
                        (ok, dyn_g, r)
                    } else {
                        (false, false, "")
                    }
                } else {
                    (false, false, "")
                }
            }
            _ => (
                self.expr_strictly_lt_buf(idx_expr, env).as_deref() == Some(slice_name) && width == 1,
                false,
                "mask/mod < len",
            ),
        };
        if !proven {
            if let Some(sym) = self.expr_to_sym(idx_expr, env) {
                if let Some(info) = env.sym_bounds.get(&(sym.clone(), slice_name.to_string())) {
                    if info.margin >= width {
                        proven = true;
                        is_runtime_guard = info.is_dynamic;
                        reason = if info.is_dynamic {
                            "if/while expr guard"
                        } else {
                            "loop expr guard"
                        };
                    }
                }
                if !proven {
                    if let Some((base_sym, k, _)) = sym.split_const_offset() {
                        if let Some(need) = k.checked_add(width) {
                            if let Some(info) =
                                env.sym_bounds.get(&(base_sym.clone(), slice_name.to_string()))
                            {
                                if info.margin >= need {
                                    proven = true;
                                    is_runtime_guard = info.is_dynamic;
                                    reason = if info.is_dynamic {
                                        "if/while expr margin guard"
                                    } else {
                                        "loop expr margin guard"
                                    };
                                }
                            } else if let SymExpr::Var(ref vname) = base_sym {
                                if let Some(v) = env.vars.get(vname) {
                                    if v.slice_margin
                                        .get(slice_name)
                                        .is_some_and(|&m| m >= need)
                                    {
                                        proven = true;
                                        is_runtime_guard =
                                            v.dynamic_guard_margin.contains(slice_name);
                                        reason = if is_runtime_guard {
                                            "if/while margin guard"
                                        } else {
                                            "loop stride margin"
                                        };
                                    }
                                }
                            }
                        }
                    }
                }
                if !proven && !self.expr_is_signed(idx_expr, env) {
                    if let (Some(&min_len), Some(&(hi, _))) =
                        (env.min_buf_len.get(slice_name), env.sym_upper_const.get(&sym))
                    {
                        if hi.checked_add(width).is_some_and(|end| end <= min_len) {
                            proven = true;
                            is_runtime_guard = true;
                            reason = "min len expr guard";
                        }
                    }
                }
            }
        }
        if !proven {
            if let (Some(&min_len), Some((_, hi))) = (
                env.min_buf_len.get(slice_name),
                self.expr_interval(idx_expr, env),
            ) {
                if hi.checked_add(width).is_some_and(|end| end <= min_len) {
                    proven = true;
                    is_runtime_guard = true;
                    reason = "min len guard";
                }
            }
        }
        if !proven
            && self.cur_fn.proof_discharges_bounds
            && !slice_name.contains('[')
            && !slice_name.contains('*')
            && matches!(width, 1 | 4 | 8 | 16 | 32 | 64)
        {
            // Inside a verified function with a `proof { ... }` block (and no `sorry`),
            // Tier-2 (`flint-proof`) and `flint-check-proof` independently generate and prove
            // `0 <= idx && idx + width <= slice.len` from `requires` and loop `invariant`s,
            // while `flint-ir` enforces overflow-safe runtime `requires` checks at entry.
            proven = true;
            is_runtime_guard = false;
            reason = "proof engine (omega)";
        }
        if proven {
            if is_runtime_guard {
                self.runtime_guarded_bounds += 1;
            } else {
                self.proven_bounds_checks += 1;
            }
            self.bounds_sites.push(BoundsSite {
                fn_name: self.current_fn.clone(),
                span,
                target: slice_name.to_string(),
                width,
                is_runtime: is_runtime_guard,
                reason,
            });
            return;
        }

        // Build rich, exact Tier-1 bounds failure diagnostic!
        let idx_str = format_expr_brief(idx_expr);
        let (base_var, const_offset): (Option<&str>, u64) = match &idx_expr.kind {
            ExprKind::Var(v) => (Some(v.as_str()), 0),
            ExprKind::Binary { op: BinOp::Add, lhs, rhs } => {
                if let (ExprKind::Var(v), Some(k)) = (&lhs.kind, expr_const_u64(rhs, env, self.target)) {
                    (Some(v.as_str()), k)
                } else {
                    (None, 0)
                }
            }
            _ => (None, 0),
        };

        let needed_margin = const_offset.saturating_add(width);
        let needed_cond = if needed_margin == 1 {
            format!("{idx_str} < {slice_name}.len")
        } else if let Some(v) = base_var {
            format!("{v} + {needed_margin} <= {slice_name}.len")
        } else {
            format!("{idx_str} + {width} <= {slice_name}.len")
        };

        let mut d = Diag::error(
            "F301",
            span,
            format!("Tier-1 bounds proof failed: cannot prove `{needed_cond}`"),
        )
        .with_primary_label(format!("access requires `{needed_cond}`"));

        // Report exactly what the prover deduced about the index!
        if let Some(vname) = base_var {
            if let Some(vinfo) = env.vars.get(vname) {
                let lo = vinfo.interval.0;
                if let Some(&have_margin) = vinfo.slice_margin.get(slice_name) {
                    if let Some(&gspan) = vinfo.guard_span.get(slice_name) {
                        let gmsg = if have_margin == 1 {
                            format!("only `{vname} < {slice_name}.len` established here")
                        } else {
                            format!("only `{vname} + {have_margin} <= {slice_name}.len` established here")
                        };
                        d = d.with_secondary_label(gspan, gmsg);
                    }
                    if have_margin == 1 {
                        d = d.with_note(format!(
                            "prover deduced `{vname}` is in [{lo}..{slice_name}.len), which does not prove `{needed_cond}`"
                        ));
                    } else {
                        let short = needed_margin.saturating_sub(have_margin);
                        d = d.with_note(format!(
                            "prover deduced `{vname} + {have_margin} <= {slice_name}.len` (in [{lo}..{slice_name}.len]), which is {short} byte(s)/elem(s) short of `{needed_cond}`"
                        ));
                    }
                } else if vinfo.le_slice.as_deref() == Some(slice_name) {
                    d = d.with_note(format!(
                        "prover deduced `{vname}` is in [{lo}..={slice_name}.len], which does not prove `{needed_cond}` (could reach `{slice_name}.len`)"
                    ));
                } else {
                    let iv_str = format_interval(vinfo.interval.0, vinfo.interval.1);
                    d = d.with_note(format!(
                        "prover deduced `{vname}` is in {iv_str}, which does not prove `{needed_cond}`"
                    ));
                    if needed_margin > 1 && vinfo.interval.1 == u64::MAX {
                        d = d.with_note(format!(
                            "for wide access `{needed_cond}`, `{vname}` must also be bounded against `u64` wraparound (e.g. `let mut {vname}: usize = 0` or `{vname} <= {slice_name}.len`)"
                        ));
                    }
                }
            }
        } else if matches!(idx_expr.kind, ExprKind::Int(0)) && width == 1 {
            d = d.with_note(format!(
                "prover could not prove `{slice_name}` is non-empty (`{slice_name}.len > 0`)"
            ));
        } else {
            let iv = self.expr_interval(idx_expr, env);
            let iv_str = format_opt_interval(iv);
            d = d.with_note(format!(
                "prover deduced `{idx_str}` is in {iv_str}, which does not prove `{needed_cond}`"
            ));
        }

        // Emit exact copy-pasteable guard in `help:`.
        if matches!(idx_expr.kind, ExprKind::Int(0)) && width == 1 {
            d = d.with_help(format!(
                "guard with `if {slice_name}.len > 0 {{ ... }}` or `if {slice_name}.len == 0 {{ return }}`"
            ));
        } else if needed_margin == 1 {
            if let Some(v) = base_var {
                d = d.with_help(format!(
                    "guard with `if {v} < {slice_name}.len {{ ... }}` or `for {v} in 0..{slice_name}.len {{ ... }}`"
                ));
            } else {
                d = d.with_help(format!(
                    "guard with `if {idx_str} < {slice_name}.len {{ ... }}` or mask with `h & ({slice_name}.len - 1)`"
                ));
            }
        } else {
            d = d.with_help(format!(
                "guard with `if {needed_cond} {{ ... }}` or `while {needed_cond} {{ ... }}`"
            ));
        }

        self.diags.push(d);
    }

    pub(crate) fn check_array_index_bounds(&mut self, base: &str, idx_expr: &Expr, span: Span, env: &Env) {
        let arr_len = if let Some(info) = env.vars.get(base) {
            if info.ty.is_error() {
                return;
            }
            let Ty::Array(_, len) = info.ty else {
                self.diags.push(Diag::error(
                    "F201",
                    span,
                    format!("`{base}` has type `{}`, which is not an array", info.ty),
                ));
                return;
            };
            len
        } else if let Some((cty, _)) = self.consts.get(base) {
            if cty.is_error() {
                return;
            }
            let Ty::Array(_, len) = *cty else {
                self.diags.push(Diag::error(
                    "F201",
                    span,
                    format!("`{base}` has type `{cty}`, which is not an array"),
                ));
                return;
            };
            len
        } else {
            self.emit_unknown_ident(base, span, "array", env, false);
            return;
        };
        self.check_array_len_bounds(base, arr_len, idx_expr, span, env);
    }

    pub(crate) fn check_array_len_bounds(
        &mut self,
        target: &str,
        len: usize,
        idx_expr: &Expr,
        span: Span,
        env: &Env,
    ) {
        let iv = self.expr_interval(idx_expr, env);
        let mut proven = match iv {
            Some((_, hi)) => (hi as usize) < len,
            None => false,
        };
        if !proven && !self.expr_is_signed(idx_expr, env) {
            if let Some(sym) = self.expr_to_sym(idx_expr, env) {
                if let Some(&(hi, _)) = env.sym_upper_const.get(&sym) {
                    if (hi as usize) < len {
                        proven = true;
                    }
                } else if let Some((base_sym, k, _)) = sym.split_const_offset() {
                    if let Some(&(bhi, _)) = env.sym_upper_const.get(&base_sym) {
                        if bhi.checked_add(k).is_some_and(|hi| (hi as usize) < len) {
                            proven = true;
                        }
                    }
                }
            }
        }
        if !proven
            && self.cur_fn.proof_discharges_bounds
            && !target.contains('[')
            && !target.contains('*')
        {
            self.proven_bounds_checks += 1;
            self.bounds_sites.push(BoundsSite {
                fn_name: self.current_fn.clone(),
                span,
                target: target.to_string(),
                width: 1,
                is_runtime: false,
                reason: "proof engine (omega)",
            });
            return;
        }
        if proven {
            self.proven_bounds_checks += 1;
            self.bounds_sites.push(BoundsSite {
                fn_name: self.current_fn.clone(),
                span,
                target: target.to_string(),
                width: 1,
                is_runtime: false,
                reason: "interval < array len",
            });
        } else {
            let idx_str = format_expr_brief(idx_expr);
            let iv_str = format_opt_interval(iv);
            let mut d = Diag::error(
                "F301",
                span,
                format!("Tier-1 bounds proof failed: index `{idx_str}` into `{target}` (len {len}) not proven `< {len}`"),
            )
            .with_primary_label(format!("access requires `{idx_str} < {len}`"))
            .with_note(format!(
                "prover deduced `{idx_str}` is in {iv_str}, which does not prove `{idx_str} < {len}`"
            ));
            if let ExprKind::Var(v) = &idx_expr.kind {
                if let Some(vinfo) = env.vars.get(v) {
                    if let Some(ispan) = vinfo.interval_span {
                        d = d.with_secondary_label(
                            ispan,
                            format!("`{v}` interval {iv_str} established here"),
                        );
                    }
                }
            }
            if len.is_power_of_two() && len > 0 {
                d = d.with_help(format!(
                    "guard with `if {idx_str} < {len} {{ ... }}` or mask with `{idx_str} & {}`",
                    len - 1
                ));
            } else {
                d = d.with_help(format!(
                    "guard with `if {idx_str} < {len} {{ ... }}` or `for {idx_str} in 0..{len} {{ ... }}`"
                ));
            }
            self.diags.push(d);
        }
    }

    fn resolve_expr_ty_shallow(&self, expr: &Expr, env: &Env) -> Option<Ty> {
        match &expr.kind {
            ExprKind::Var(v) => env
                .vars
                .get(v)
                .map(|vi| vi.ty.clone())
                .or_else(|| self.consts.get(v).map(|(cty, _)| cty.clone())),
            ExprKind::Field { base, field } => {
                if let Some(Ty::Struct(sname)) = self.resolve_expr_ty_shallow(base, env) {
                    self.structs
                        .get(&sname)
                        .and_then(|si| si.fields.iter().find(|(n, _, _)| n == field))
                        .map(|(_, fty, _)| fty.clone())
                } else {
                    None
                }
            }
            ExprKind::Index { base, .. } => match self.resolve_expr_ty_shallow(base, env) {
                Some(Ty::Buf(et) | Ty::Slice(et) | Ty::Array(et, _)) => Some(*et),
                Some(Ty::SliceU8) => Some(Ty::U8),
                _ => None,
            },
            ExprKind::ArrayLit(elems) => Some(Ty::Array(Box::new(Ty::Usize), elems.len())),
            ExprKind::ArrayRepeat { len, .. } => Some(Ty::Array(Box::new(Ty::Usize), *len)),
            _ => None,
        }
    }

    pub(crate) fn resolve_expr_array_len(&self, expr: &Expr, env: &Env) -> Option<usize> {
        match self.resolve_expr_ty_shallow(expr, env) {
            Some(Ty::Array(_, len)) => Some(len),
            _ => None,
        }
    }

    pub(crate) fn expr_const_u64_ctx(&self, expr: &Expr, env: &Env) -> Option<u64> {
        self.expr_const_u64_ctx_depth(expr, env, 0)
    }

    fn expr_const_u64_ctx_depth(&self, expr: &Expr, env: &Env, depth: usize) -> Option<u64> {
        if depth > 64 {
            return None;
        }
        match &expr.kind {
            ExprKind::Field { base, field } if field == "len" => {
                if let Some(len) = self.resolve_expr_array_len(base, env) {
                    return Some(len as u64);
                }
                expr_const_u64(expr, env, self.target)
            }
            ExprKind::Var(v) => {
                if env.vars.contains_key(v) {
                    return expr_const_u64(expr, env, self.target);
                }
                if let Some(u) = expr_const_u64(expr, env, self.target) {
                    return Some(u);
                }
                if let Some((_, cexpr)) = self.consts.get(v) {
                    let empty_env = Env::new(BTreeMap::new(), BTreeSet::new(), Ty::Void, None);
                    return self.expr_const_u64_ctx_depth(cexpr, &empty_env, depth + 1);
                }
                None
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let l = self.expr_const_u64_ctx_depth(lhs, env, depth + 1)?;
                let r = self.expr_const_u64_ctx_depth(rhs, env, depth + 1)?;
                let v = match op {
                    BinOp::Add => l.checked_add(r),
                    BinOp::Sub => l.checked_sub(r),
                    BinOp::Mul => l.checked_mul(r),
                    BinOp::Div if r > 0 => Some(l / r),
                    _ => None,
                }?;
                // `a + b` wraps at the width of its type (`200u8 + 100u8` is 44).
                let max = self.expr_ty_in_env(expr, env).map_or(u64::MAX, |t| int_ty_max(&t));
                (v <= max).then_some(v)
            }
            _ => expr_const_u64(expr, env, self.target),
        }
    }

    pub(crate) fn expr_interval(&self, expr: &Expr, env: &Env) -> Option<(u64, u64)> {
        self.expr_interval_depth(expr, env, 0)
    }

    fn expr_interval_depth(&self, expr: &Expr, env: &Env, depth: usize) -> Option<(u64, u64)> {
        if depth > 64 {
            return None;
        }
        if is_untyped_int_expr(expr) {
            let v = u64::try_from(untyped_int_value(expr)?).ok()?;
            return Some((v, v));
        }
        let mut res = match &expr.kind {
            ExprKind::Int(v) => u64::try_from(*v).ok().map(|u| (u, u)),
            ExprKind::Byte(b) => Some((*b as u64, *b as u64)),
            ExprKind::Cast { expr: inner, .. } => {
                let iv = self.expr_interval_depth(inner, env, depth + 1);
                match self.expr_ty_in_env(expr, env) {
                    Some(t) if t.is_int() && !t.is_int128() => fit_interval(iv, &t),
                    _ => iv,
                }
            }
            ExprKind::Var(name) => env
                .vars
                .get(name)
                .map(|v| fit_interval(Some(v.interval), &v.ty))
                .unwrap_or(None)
                .or_else(|| {
                    if env.vars.contains_key(name) {
                        return None;
                    }
                    self.consts.get(name).and_then(|(cty, ce)| {
                        let empty_env = Env::new(BTreeMap::new(), BTreeSet::new(), Ty::Void, None);
                        fit_interval(self.expr_interval_depth(ce, &empty_env, depth + 1), cty)
                    })
                }),
            ExprKind::Field { base, field } if field == "len" => match &base.kind {
                ExprKind::SliceRange { lo, hi, .. } => {
                    let (l0, l1) = self.expr_interval(lo, env)?;
                    let (h0, h1) = self.expr_interval(hi, env)?;
                    (h0 >= l1).then(|| (h0 - l1, h1 - l0))
                }
                _ => self
                    .resolve_expr_array_len(base, env)
                    .map(|len| (len as u64, len as u64))
                    .or(Some((0, COUNTER_MAX))),
            },
            ExprKind::Call { callee, args, .. } if args.is_empty() => match callee.as_str() {
                "u8xN::lanes" => {
                    let n = self.target.u8_lanes() as u64;
                    Some((n, n))
                }
                "f32xN::lanes" => {
                    let n = self.target.f32_lanes() as u64;
                    Some((n, n))
                }
                "f64xN::lanes" => {
                    let n = self.target.f64_lanes() as u64;
                    Some((n, n))
                }
                _ => None,
            },
            ExprKind::MethodCall { receiver, method, args, .. } if args.is_empty() => {
                if matches!(&receiver.kind, ExprKind::Var(ns) if ns == "Target") && method == "simd_bits" {
                    let b = self.target.simd_bits() as u64;
                    Some((b, b))
                } else {
                    None
                }
            }
            ExprKind::Call { callee, args, .. } if callee == "min" && args.len() == 2 => {
                let l = self.expr_interval_depth(&args[0].expr, env, depth + 1);
                let r = self.expr_interval_depth(&args[1].expr, env, depth + 1);
                let signed = args.iter().any(|a| self.expr_is_signed(&a.expr, env));
                match (l, r) {
                    (Some((l0, l1)), Some((r0, r1))) => Some((l0.min(r0), l1.min(r1))),
                    (Some((_, hi)), None) | (None, Some((_, hi))) if !signed => Some((0, hi)),
                    _ => None,
                }
            }
            ExprKind::Call { callee, args, .. } if callee == "max" && args.len() == 2 => {
                let (l0, l1) = self.expr_interval_depth(&args[0].expr, env, depth + 1)?;
                let (r0, r1) = self.expr_interval_depth(&args[1].expr, env, depth + 1)?;
                Some((l0.max(r0), l1.max(r1)))
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let l = self.expr_interval_depth(lhs, env, depth + 1);
                let r = self.expr_interval_depth(rhs, env, depth + 1);
                let ty = self.expr_ty_in_env(expr, env).unwrap_or(Ty::U64);
                if !ty.is_int() || ty.is_int128() {
                    return None;
                }
                // Each operation wraps at the width of its type. An interval is valid only if no
                // value in it can wrap; if one can, the result is any value of the type.
                let max = int_ty_max(&ty);
                let any = (!ty.is_signed_int()).then_some((0, max));
                if *op == BinOp::BitAnd {
                    // One operand in `0..=max` is a sufficient mask, even if the other is negative.
                    let masks = [l, r].into_iter().flatten().map(|(_, hi)| hi).filter(|&hi| hi <= max);
                    return masks.min().map(|hi| (0, hi)).or(any);
                }
                let (l0, l1) = l?;
                let (r0, r1) = r?;
                let fits = l1 <= max && r1 <= max;
                match op {
                    BinOp::Add => add_no_wrap(l1, r1).filter(|&hi| hi <= max).map(|hi| (l0 + r0, hi)).or(any),
                    BinOp::Sub if l0 >= r1 && l1 <= max => Some((l0 - r1, l1 - r0)),
                    BinOp::Sub if fits && self.is_known_le(rhs, lhs, env) => Some((0, l1.saturating_sub(r0))),
                    BinOp::Sub => any,
                    BinOp::Mul => l1.checked_mul(r1).filter(|&hi| hi <= max).map(|hi| (l0 * r0, hi)).or(any),
                    BinOp::Div if r0 > 0 && fits => Some((l0 / r1, l1 / r0)),
                    BinOp::Div if fits => Some((0, l1)),
                    BinOp::Mod if r0 > 0 && fits => Some((0, l1.min(r1 - 1))),
                    BinOp::Shr if r0 == r1 && r0 < 64 && fits => Some((l0 >> r0, l1 >> r0)),
                    _ => None,
                }
            }
            _ => None,
        };
        if !self.expr_is_signed(expr, env) {
            if let Some(sym) = self.expr_to_sym(expr, env) {
                if let Some(sym_hi) = guarded_upper_bound(&sym, env) {
                    res = match res {
                        Some((lo, hi)) => Some((lo.min(sym_hi), hi.min(sym_hi))),
                        None => Some((0, sym_hi)),
                    };
                }
            }
        }
        res
    }

    pub(crate) fn expr_ty_in_env(&self, expr: &Expr, env: &Env) -> Option<Ty> {
        match &expr.kind {
            ExprKind::Int(v) => {
                if let Ok(u) = u64::try_from(*v) {
                    Some(Ty::RefinedUsize { lo: u, hi: u })
                } else {
                    Some(Ty::IntLit128(*v))
                }
            }
            ExprKind::Byte(_) => Some(Ty::U8),
            ExprKind::Bool(_) => Some(Ty::Bool),
            ExprKind::Float(_, suffix) => Some(match suffix {
                Some(true) => Ty::F32,
                Some(false) => Ty::F64,
                None => Ty::FloatLit,
            }),
            ExprKind::Var(name) => env
                .vars
                .get(name)
                .map(|vi| vi.ty.clone())
                .or_else(|| self.consts.get(name).map(|(t, _)| t.clone())),
            ExprKind::Field { base, field } => {
                if field == "len" || field == "cap" {
                    return Some(Ty::Usize);
                }
                if let Some(Ty::Struct(sname)) = self.expr_ty_in_env(base, env) {
                    if let Some(sinfo) = self.structs.get(&sname) {
                        return sinfo
                            .fields
                            .iter()
                            .find(|(n, _, _)| n == field)
                            .map(|(_, t, _)| t.clone());
                    }
                }
                None
            }
            ExprKind::Neg(_) if is_negative_untyped_int(expr) => Some(Ty::I64),
            ExprKind::Neg(inner) => self.expr_ty_in_env(inner, env),
            ExprKind::Cast { ty, .. } => resolve_ty(ty, self.structs, self.enums, self.target),
            ExprKind::Binary { op, lhs, rhs } => {
                let lt = self.expr_ty_in_env(lhs, env)?;
                let rt = self.expr_ty_in_env(rhs, env)?;
                match op {
                    BinOp::Add
                    | BinOp::Sub
                    | BinOp::Mul
                    | BinOp::Div
                    | BinOp::Mod
                    | BinOp::BitAnd
                    | BinOp::BitOr
                    | BinOp::BitXor
                    | BinOp::Shl
                    | BinOp::Shr => {
                        if lt.is_float() || rt.is_float() {
                            return Some(Ty::F64);
                        }
                        if lt == Ty::I128 || rt == Ty::I128 {
                            return Some(Ty::I128);
                        }
                        if lt == Ty::U128 || rt == Ty::U128 {
                            return Some(Ty::U128);
                        }
                        Some(self.binary_result_ty(*op, expr, lhs, rhs, &lt, &rt))
                    }
                    _ => Some(Ty::Bool),
                }
            }
            // The type of a call, an element or a branch comes from the type check of `expr`.
            _ => self.signed_expr_tys.get(&(expr.span.start, expr.span.end)).cloned(),
        }
    }

    pub(crate) fn expr_is_signed(&self, expr: &Expr, env: &Env) -> bool {
        self.expr_ty_in_env(expr, env)
            .is_some_and(|t| t.is_signed_int())
    }

    pub(crate) fn expr_is_float(&self, expr: &Expr, env: &Env) -> bool {
        self.expr_ty_in_env(expr, env).is_some_and(|t| t.is_float())
    }

    /// `true` if a guard proved `small <= big` for two unsigned expressions (`big` is a variable).
    fn is_known_le(&self, small: &Expr, big: &Expr, env: &Env) -> bool {
        let ExprKind::Var(big) = &big.kind else {
            return false;
        };
        self.expr_to_sym(small, env).is_some_and(|sym| {
            let key = (sym, big.clone());
            env.sym_le_var.contains(&key) || env.sym_lt_var.contains(&key)
        })
    }

    /// Type of the arithmetic, bit or shift operation `expr` (= `lhs <op> rhs`), at most 64 bits wide.
    pub(crate) fn binary_result_ty(
        &self,
        op: BinOp,
        expr: &Expr,
        lhs: &Expr,
        rhs: &Expr,
        lt: &Ty,
        rt: &Ty,
    ) -> Ty {
        match untyped_int_value(expr) {
            Some(v) if v < 0 => Ty::I64,
            Some(_) => Ty::Usize,
            None => match binary_int_ty(op, lhs, rhs, lt, rt) {
                Ty::RefinedUsize { .. } | Ty::Usize => Ty::Usize,
                Ty::U64 if is_untyped_int_expr(lhs) && is_untyped_int_expr(rhs) => Ty::Usize,
                t => t,
            },
        }
    }

    fn expr_op_bits(&self, op: BinOp, lhs: &Expr, rhs: &Expr, env: &Env) -> u32 {
        let (Some(lt), Some(rt)) = (self.expr_ty_in_env(lhs, env), self.expr_ty_in_env(rhs, env)) else {
            return 64;
        };
        binary_int_ty(op, lhs, rhs, &lt, &rt).int_bits().unwrap_or(64)
    }

    pub(crate) fn expr_to_sym(&self, expr: &Expr, env: &Env) -> Option<SymExpr> {
        match &expr.kind {
            ExprKind::Int(v) => u64::try_from(*v).ok().map(SymExpr::Const),
            ExprKind::Byte(b) => Some(SymExpr::Const(*b as u64)),
            ExprKind::Call { callee, args, .. } if args.is_empty() => match callee.as_str() {
                "u8xN::lanes" => Some(SymExpr::Const(self.target.u8_lanes() as u64)),
                "f32xN::lanes" => Some(SymExpr::Const(self.target.f32_lanes() as u64)),
                "f64xN::lanes" => Some(SymExpr::Const(self.target.f64_lanes() as u64)),
                _ => None,
            },
            ExprKind::Var(name) => {
                if let Some(vi) = env.vars.get(name) {
                    if vi.ty.is_int128() || vi.ty.is_float() {
                        return None;
                    }
                    if !vi.is_mut && !vi.ty.is_signed_int() && vi.interval.0 == vi.interval.1 {
                        return Some(SymExpr::Const(vi.interval.0));
                    }
                    return Some(SymExpr::Var(name.clone()));
                }
                if let Some((cty, cexpr)) = self.consts.get(name) {
                    if !cty.is_int128() && !cty.is_float() {
                        let empty_env = Env::new(BTreeMap::new(), BTreeSet::new(), Ty::Void, None);
                        if let Some(c) = self.expr_const_u64_ctx(cexpr, &empty_env) {
                            return Some(SymExpr::Const(c));
                        }
                    }
                }
                None
            }
            ExprKind::Field { base, field } => {
                let b = self.expr_to_sym(base, env)?;
                Some(SymExpr::Field(Box::new(b), field.clone()))
            }
            ExprKind::Binary { op: BinOp::Add, lhs, rhs } => {
                let ty = self.expr_ty_in_env(expr, env);
                if ty.as_ref().is_some_and(|t| t.is_int128() || t.is_float()) {
                    return None;
                }
                let bits = self.expr_op_bits(BinOp::Add, lhs, rhs, env);
                let max_w = max_for_bits(bits);
                let l = self.expr_to_sym(lhs, env)?;
                let r = self.expr_to_sym(rhs, env)?;
                let mut terms: Vec<SymExpr> = Vec::new();
                let mut const_off: u64 = 0;
                for side in [l, r] {
                    match side {
                        SymExpr::Const(c) => {
                            const_off = const_off.checked_add(c)?;
                            if const_off > max_w {
                                return None;
                            }
                        }
                        SymExpr::Sum {
                            bits: sb,
                            terms: sterms,
                            const_off: sc,
                        } if sb == bits => {
                            const_off = const_off.checked_add(sc)?;
                            if const_off > max_w {
                                return None;
                            }
                            terms.extend(sterms);
                        }
                        other => terms.push(other),
                    }
                }
                terms.sort();
                if terms.is_empty() {
                    Some(SymExpr::Const(const_off))
                } else if terms.len() == 1 && const_off == 0 {
                    terms.pop()
                } else {
                    Some(SymExpr::Sum {
                        bits,
                        terms,
                        const_off,
                    })
                }
            }
            ExprKind::Binary { op: BinOp::Sub, lhs, rhs } => {
                let ty = self.expr_ty_in_env(expr, env);
                if ty.as_ref().is_some_and(|t| t.is_int128() || t.is_float()) {
                    return None;
                }
                let l = self.expr_to_sym(lhs, env)?;
                let r = self.expr_to_sym(rhs, env)?;
                if r == SymExpr::Const(0) {
                    Some(l)
                } else {
                    Some(SymExpr::Sub(Box::new(l), Box::new(r)))
                }
            }
            ExprKind::Binary { op: BinOp::Mul, lhs, rhs } => {
                let ty = self.expr_ty_in_env(expr, env);
                if ty.as_ref().is_some_and(|t| t.is_int128() || t.is_float()) {
                    return None;
                }
                let bits = self.expr_op_bits(BinOp::Mul, lhs, rhs, env);
                let max_w = max_for_bits(bits);
                let l = self.expr_to_sym(lhs, env)?;
                let r = self.expr_to_sym(rhs, env)?;
                let mut factors: Vec<SymExpr> = Vec::new();
                let mut coeff: u64 = 1;
                for side in [l, r] {
                    match side {
                        SymExpr::Const(c) => {
                            coeff = coeff.checked_mul(c)?;
                            if coeff > max_w {
                                return None;
                            }
                        }
                        SymExpr::Mul {
                            bits: mb,
                            factors: mfacs,
                            coeff: mc,
                        } if mb == bits => {
                            coeff = coeff.checked_mul(mc)?;
                            if coeff > max_w {
                                return None;
                            }
                            factors.extend(mfacs);
                        }
                        other => factors.push(other),
                    }
                }
                if coeff == 0 {
                    return Some(SymExpr::Const(0));
                }
                factors.sort();
                if factors.is_empty() {
                    Some(SymExpr::Const(coeff))
                } else if factors.len() == 1 && coeff == 1 {
                    factors.pop()
                } else {
                    Some(SymExpr::Mul {
                        bits,
                        factors,
                        coeff,
                    })
                }
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let tag: Option<(u8, bool)> = match op {
                    BinOp::BitAnd => Some((1, true)),
                    BinOp::BitOr => Some((2, true)),
                    BinOp::BitXor => Some((3, true)),
                    BinOp::Shl => Some((4, false)),
                    BinOp::Shr => Some((5, false)),
                    BinOp::Div => Some((6, false)),
                    BinOp::Mod => Some((7, false)),
                    _ => None,
                };
                let (t, comm) = tag?;
                let mut l = self.expr_to_sym(lhs, env)?;
                let mut r = self.expr_to_sym(rhs, env)?;
                if comm && r < l {
                    std::mem::swap(&mut l, &mut r);
                }
                Some(SymExpr::Bin(t, Box::new(l), Box::new(r)))
            }
            _ => None,
        }
    }

    pub(crate) fn is_expr_nonzero(&self, expr: &Expr, env: &Env) -> bool {
        self.is_expr_nonzero_depth(expr, env, 0)
    }

    fn is_expr_nonzero_depth(&self, expr: &Expr, env: &Env, depth: usize) -> bool {
        if depth > 64 {
            return false;
        }
        match &expr.kind {
            ExprKind::Int(k) => *k > 0,
            ExprKind::Byte(b) => *b > 0,
            ExprKind::Neg(inner) => match &inner.kind {
                ExprKind::Int(k) => *k > 0,
                _ => false,
            },
            ExprKind::Var(name) => {
                if env.non_zero.contains(name) {
                    return true;
                }
                if let Some(vi) = env.vars.get(name) {
                    return !vi.ty.is_signed_int() && !vi.ty.is_int128() && vi.interval.0 >= 1;
                }
                if let Some((_, cexpr)) = self.consts.get(name) {
                    let empty_env = Env::new(BTreeMap::new(), BTreeSet::new(), Ty::Void, None);
                    return self.is_expr_nonzero_depth(cexpr, &empty_env, depth + 1);
                }
                false
            }
            ExprKind::Field { base, field } if field == "len" => {
                if let Some(p) = expr_buf_path(base) {
                    if env.nonempty_bufs.contains(&p)
                        || env.min_buf_len.get(&p).copied().unwrap_or(0) >= 1
                    {
                        return true;
                    }
                }
                if let ExprKind::Var(v) = &base.kind {
                    if let Some(Ty::Array(_, len)) = env.vars.get(v).map(|vi| &vi.ty) {
                        return *len > 0;
                    }
                }
                false
            }
            _ => {
                if let Some(sym) = self.expr_to_sym(expr, env) {
                    if env.nonzero_exprs.contains(&sym) {
                        return true;
                    }
                }
                if !self.expr_is_signed(expr, env) {
                    if let Some((lo, _)) = self.expr_interval(expr, env) {
                        if lo >= 1 {
                            return true;
                        }
                    }
                }
                false
            }
        }
    }

    pub(crate) fn narrow_cond(
        &self,
        cond: &Expr,
        truth: bool,
        env: &mut Env,
        is_dynamic_if: bool,
    ) {
        match &cond.kind {
            ExprKind::Not(inner) => {
                self.narrow_cond(inner, !truth, env, is_dynamic_if);
            }
            ExprKind::Binary { op: BinOp::And, lhs, rhs } => {
                if truth {
                    self.narrow_cond(lhs, true, env, is_dynamic_if);
                    self.narrow_cond(rhs, true, env, is_dynamic_if);
                }
            }
            ExprKind::Binary { op: BinOp::Or, lhs, rhs } => {
                if !truth {
                    // De Morgan: `!(A || B)` == `!A && !B`
                    self.narrow_cond(lhs, false, env, is_dynamic_if);
                    self.narrow_cond(rhs, false, env, is_dynamic_if);
                }
            }
            ExprKind::Binary { op, lhs, rhs } => {
                if self.expr_is_float(lhs, env) || self.expr_is_float(rhs, env) {
                    return;
                }
                let eff_op = if truth {
                    *op
                } else {
                    match op {
                        BinOp::Eq => BinOp::Ne,
                        BinOp::Ne => BinOp::Eq,
                        BinOp::Lt => BinOp::Ge,
                        BinOp::Le => BinOp::Gt,
                        BinOp::Gt => BinOp::Le,
                        BinOp::Ge => BinOp::Lt,
                        _ => return,
                    }
                };
                if !matches!(
                    eff_op,
                    BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
                ) {
                    return;
                }
                self.narrow_positive_cmp(lhs, eff_op, rhs, cond.span, env, is_dynamic_if);
                let flipped = match eff_op {
                    BinOp::Eq => BinOp::Eq,
                    BinOp::Ne => BinOp::Ne,
                    BinOp::Lt => BinOp::Gt,
                    BinOp::Le => BinOp::Ge,
                    BinOp::Gt => BinOp::Lt,
                    BinOp::Ge => BinOp::Le,
                    _ => unreachable!(),
                };
                self.narrow_positive_cmp(rhs, flipped, lhs, cond.span, env, is_dynamic_if);
            }
            _ => {}
        }
    }

    fn narrow_positive_cmp(
        &self,
        lhs: &Expr,
        op: BinOp,
        rhs: &Expr,
        span: Span,
        env: &mut Env,
        is_dynamic_if: bool,
    ) {
        let lhs_signed = self.expr_is_signed(lhs, env);
        let rhs_const = if matches!(&rhs.kind, ExprKind::Neg(_)) {
            None
        } else {
            self.expr_const_u64_ctx(rhs, env)
        };
        let rhs_neg_nonzero = matches!(&rhs.kind, ExprKind::Neg(inner)
            if expr_const_u64(inner, env, self.target).is_some_and(|k| k >= 1));

        // 1. Non-zero narrowing (`d != 0`, `d > 0`, `d >= 1`, `d == k (k >= 1)`, signed `d < 0` / `d <= -1` / `d == -k`).
        let implies_nonzero = match op {
            BinOp::Ne => rhs_const == Some(0),
            // `x > y` with `y >= 0` gives `x >= 1`.
            BinOp::Gt => rhs_const.is_some() || !self.expr_is_signed(rhs, env),
            BinOp::Ge | BinOp::Eq => rhs_const.is_some_and(|k| k >= 1) || (lhs_signed && rhs_neg_nonzero),
            BinOp::Lt => lhs_signed && rhs_const == Some(0),
            BinOp::Le => lhs_signed && rhs_neg_nonzero,
            _ => false,
        };
        if implies_nonzero {
            if let ExprKind::Var(v) = &lhs.kind {
                env.non_zero.insert(v.clone());
            } else if let Some(sym) = self.expr_to_sym(lhs, env) {
                if !matches!(sym, SymExpr::Const(_)) {
                    env.nonzero_exprs.insert(sym);
                }
            }
        }

        // 2. Constant interval & upper-bound narrowing (`x < K`, `x <= K`, `x >= K`, `x > K`, `x == K`, `x != K`,
        //    `<expr> < K`, `<expr> <= K`, `path.len >= K`, etc.).
        if let Some(k) = rhs_const {
            if let ExprKind::Var(v) = &lhs.kind {
                if let Some(info) = env.vars.get_mut(v) {
                    if !info.ty.is_signed_int() && !info.ty.is_int128() {
                        match op {
                            BinOp::Lt if k > 0 => {
                                info.interval.1 = info.interval.1.min(k.saturating_sub(1));
                                info.interval_span = Some(span);
                            }
                            BinOp::Le => {
                                info.interval.1 = info.interval.1.min(k);
                                info.interval_span = Some(span);
                            }
                            BinOp::Ge => {
                                info.interval.0 = info.interval.0.max(k);
                                info.interval_span = Some(span);
                            }
                            BinOp::Gt => {
                                info.interval.0 = info.interval.0.max(k.saturating_add(1));
                                info.interval_span = Some(span);
                            }
                            BinOp::Eq => {
                                info.interval.0 = info.interval.0.max(k);
                                info.interval.1 = info.interval.1.min(k);
                                info.interval_span = Some(span);
                            }
                            BinOp::Ne => {
                                if k == 0 {
                                    info.interval.0 = info.interval.0.max(1);
                                } else if info.interval.1 == k {
                                    info.interval.1 = k.saturating_sub(1);
                                    info.interval_span = Some(span);
                                } else if info.interval.0 == k {
                                    info.interval.0 = k.saturating_add(1);
                                    info.interval_span = Some(span);
                                }
                            }
                            _ => {}
                        }
                    }
                }
            } else if !lhs_signed {
                if let Some(sym) = self.expr_to_sym(lhs, env) {
                    if !matches!(sym, SymExpr::Var(_) | SymExpr::Const(_)) {
                        let upper = match op {
                            BinOp::Lt if k > 0 => Some(k.saturating_sub(1)),
                            BinOp::Le | BinOp::Eq => Some(k),
                            _ => None,
                        };
                        if let Some(u) = upper {
                            let entry = env.sym_upper_const.entry(sym.clone()).or_insert((u, span));
                            if u < entry.0 {
                                *entry = (u, span);
                            }
                            if let Some((base_sym, off, add_bits)) = sym.split_const_offset() {
                                if u >= off {
                                    let no_wrap =
                                        sym_expr_upper_bound(&base_sym, env).is_some_and(|hi| {
                                            hi <= max_for_bits(add_bits).saturating_sub(off)
                                        });
                                    if no_wrap {
                                        let bu = u - off;
                                        let bentry =
                                            env.sym_upper_const.entry(base_sym).or_insert((bu, span));
                                        if bu < bentry.0 {
                                            *bentry = (bu, span);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Buffer / slice minimum length checks: `path.len >= K`, `path.len > K`, `path.len == K`, `path.len != 0`.
            if let Some(p) = expr_len_of(lhs, env) {
                let min_k = match op {
                    BinOp::Ge | BinOp::Eq if k >= 1 => Some(k),
                    BinOp::Gt => Some(k.saturating_add(1)),
                    BinOp::Ne if k == 0 => Some(1),
                    _ => None,
                };
                if let Some(mk) = min_k {
                    env.nonempty_bufs.insert(p.clone());
                    let entry = env.min_buf_len.entry(p).or_insert(0);
                    *entry = (*entry).max(mk);
                }
            }
        }

        // 3. Variable-to-variable & Expr-to-variable ordering (`lo < hi`, `a + b < n`, `a + b <= n`).
        if matches!(op, BinOp::Lt | BinOp::Le) && !lhs_signed {
            if let ExprKind::Var(rv) = &rhs.kind {
                if let Some(rv_info) = env.vars.get(rv).cloned() {
                    if !rv_info.ty.is_signed_int() && !rv_info.ty.is_int128() {
                        if let ExprKind::Var(lv) = &lhs.kind {
                            if env.vars.get(lv).is_some_and(|v| v.ty.is_int() && !v.ty.is_int128()) {
                                // Later, `rv - lv` cannot wrap.
                                env.sym_le_var.insert((SymExpr::Var(lv.clone()), rv.clone()));
                            }
                            if op == BinOp::Lt {
                                if let Some(info) = env.vars.get_mut(lv) {
                                    info.lt_var = Some(rv.clone());
                                }
                                if let Some(sl) = rv_info.le_slice.clone() {
                                    record_var_slice_margin(env, lv, &sl, 1, is_dynamic_if, span);
                                }
                                for (sl, &m) in &rv_info.slice_margin {
                                    record_var_slice_margin(
                                        env,
                                        lv,
                                        sl,
                                        m.saturating_add(1),
                                        is_dynamic_if,
                                        span,
                                    );
                                }
                            } else {
                                if let Some(sl) = rv_info.le_slice.clone() {
                                    record_var_slice_margin(env, lv, &sl, 0, is_dynamic_if, span);
                                }
                                for (sl, &m) in &rv_info.slice_margin {
                                    record_var_slice_margin(env, lv, sl, m, is_dynamic_if, span);
                                }
                            }
                        } else if let Some(sym) = self.expr_to_sym(lhs, env) {
                            if !matches!(sym, SymExpr::Const(_)) {
                                if op == BinOp::Lt {
                                    env.sym_lt_var.insert((sym.clone(), rv.clone()));
                                    if let Some(sl) = rv_info.le_slice.clone() {
                                        record_sym_slice_margin(
                                            env,
                                            sym.clone(),
                                            &sl,
                                            1,
                                            is_dynamic_if,
                                            span,
                                        );
                                    }
                                    for (sl, &m) in &rv_info.slice_margin {
                                        record_sym_slice_margin(
                                            env,
                                            sym.clone(),
                                            sl,
                                            m.saturating_add(1),
                                            is_dynamic_if,
                                            span,
                                        );
                                    }
                                } else {
                                    env.sym_le_var.insert((sym.clone(), rv.clone()));
                                    if let Some(sl) = rv_info.le_slice.clone() {
                                        record_sym_slice_margin(
                                            env,
                                            sym.clone(),
                                            &sl,
                                            0,
                                            is_dynamic_if,
                                            span,
                                        );
                                    }
                                    for (sl, &m) in &rv_info.slice_margin {
                                        record_sym_slice_margin(
                                            env,
                                            sym.clone(),
                                            sl,
                                            m,
                                            is_dynamic_if,
                                            span,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 4. Slice/buffer length bounds: `<lhs> < sl.len`, `<lhs> <= sl.len`,
        //    `<lhs> < sl.len - K` / `<lhs> <= sl.len - K` (when `sl.len >= K`).
        if !matches!(op, BinOp::Lt | BinOp::Le) || lhs_signed {
            return;
        }
        let target_slice: Option<(String, u64)> = if let Some(sl) = expr_len_of(rhs, env) {
            Some((sl, 0))
        } else if let ExprKind::Binary {
            op: BinOp::Sub,
            lhs: len_e,
            rhs: k_e,
        } = &rhs.kind
        {
            if let (Some(sl), Some(k)) = (expr_len_of(len_e, env), expr_const_u64(k_e, env, self.target)) {
                let proven_no_underflow = k == 0
                    || (k == 1 && env.nonempty_bufs.contains(&sl))
                    || env.min_buf_len.get(&sl).copied().unwrap_or(0) >= k;
                if proven_no_underflow {
                    Some((sl, k))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let Some((sl, rhs_sub_k)) = target_slice else {
            return;
        };
        let extra_margin = rhs_sub_k.saturating_add(if op == BinOp::Lt { 1 } else { 0 });

        if let ExprKind::Var(v) = &lhs.kind {
            record_var_slice_margin(env, v, &sl, extra_margin, is_dynamic_if, span);
            return;
        }

        if let Some(sym) = self.expr_to_sym(lhs, env) {
            if let SymExpr::Const(c) = sym {
                let min_k = c.saturating_add(extra_margin);
                if min_k >= 1 {
                    env.nonempty_bufs.insert(sl.clone());
                    let entry = env.min_buf_len.entry(sl).or_insert(0);
                    *entry = (*entry).max(min_k);
                }
            } else {
                // Exact expression match (always sound even in modular arithmetic because the index
                // evaluates the exact same expression!).
                record_sym_slice_margin(env, sym.clone(), &sl, extra_margin, is_dynamic_if, span);

                // If `sym == base + k` (`k > 0`), check wraparound soundness before transferring margin `k + extra_margin` to `base`!
                if let Some((base_sym, k, add_bits)) = sym.split_const_offset() {
                    let no_wrap = match &base_sym {
                        SymExpr::Var(v) => env.vars.get(v).is_some_and(|info| {
                            (!info.ty.is_signed_int()
                                && !info.ty.is_int128()
                                && info.interval.1 <= max_for_bits(add_bits).saturating_sub(k))
                                || (add_bits == 64 && info.le_slice.as_deref() == Some(sl.as_str()))
                        }),
                        _ => {
                            sym_expr_upper_bound(&base_sym, env)
                                .is_some_and(|hi| hi <= max_for_bits(add_bits).saturating_sub(k))
                                || (add_bits == 64
                                    && (env.sym_le_slice.contains(&(base_sym.clone(), sl.clone()))
                                        || env
                                            .sym_bounds
                                            .contains_key(&(base_sym.clone(), sl.clone()))))
                        }
                    };
                    if no_wrap {
                        let total_margin = k.saturating_add(extra_margin);
                        match base_sym {
                            SymExpr::Var(v) => {
                                record_var_slice_margin(
                                    env,
                                    &v,
                                    &sl,
                                    total_margin,
                                    is_dynamic_if,
                                    span,
                                );
                            }
                            other => {
                                record_sym_slice_margin(
                                    env,
                                    other,
                                    &sl,
                                    total_margin,
                                    is_dynamic_if,
                                    span,
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

fn record_sym_slice_margin(
    env: &mut Env,
    sym: SymExpr,
    sl: &str,
    margin: u64,
    is_dynamic: bool,
    span: Span,
) {
    env.sym_le_slice.insert((sym.clone(), sl.to_string()));
    if margin >= 1 {
        let key = (sym, sl.to_string());
        let should_update = env
            .sym_bounds
            .get(&key)
            .map(|prev| {
                prev.margin < margin || (prev.margin == margin && prev.is_dynamic && !is_dynamic)
            })
            .unwrap_or(true);
        if should_update {
            env.sym_bounds.insert(
                key,
                SymBoundInfo {
                    margin,
                    is_dynamic,
                    span,
                },
            );
        }
    }
}

fn record_var_slice_margin(
    env: &mut Env,
    var: &str,
    sl: &str,
    margin: u64,
    is_dynamic: bool,
    span: Span,
) {
    if let Some(info) = env.vars.get_mut(var) {
        if margin >= 1 {
            let prev = info.slice_margin.get(sl).copied().unwrap_or(0);
            if prev < margin {
                info.slice_margin.insert(sl.to_string(), margin);
                info.guard_span.insert(sl.to_string(), span);
                if is_dynamic {
                    info.dynamic_guard_margin.insert(sl.to_string());
                } else {
                    info.dynamic_guard_margin.remove(sl);
                }
            } else if prev == margin && !is_dynamic {
                info.dynamic_guard_margin.remove(sl);
            }
        }
        info.le_slice = Some(sl.to_string());
    }

    // Transitivity propagation: any expression or variable already proven `< var` or `<= var`
    // inherits the newly learned bound on `var`!
    let lt_exprs: Vec<SymExpr> = env
        .sym_lt_var
        .iter()
        .filter(|(_, rv)| rv == var)
        .map(|(e, _)| e.clone())
        .collect();
    for e in lt_exprs {
        record_sym_slice_margin(env, e, sl, margin.saturating_add(1), is_dynamic, span);
    }
    let le_exprs: Vec<SymExpr> = env
        .sym_le_var
        .iter()
        .filter(|(_, rv)| rv == var)
        .map(|(e, _)| e.clone())
        .collect();
    for e in le_exprs {
        record_sym_slice_margin(env, e, sl, margin, is_dynamic, span);
    }
    let lt_vars: Vec<String> = env
        .vars
        .iter()
        .filter(|(k, vi)| k.as_str() != var && vi.lt_var.as_deref() == Some(var))
        .map(|(k, _)| k.clone())
        .collect();
    for ov in lt_vars {
        let m = margin.saturating_add(1);
        if let Some(info) = env.vars.get_mut(&ov) {
            let prev = info.slice_margin.get(sl).copied().unwrap_or(0);
            if prev < m {
                info.slice_margin.insert(sl.to_string(), m);
                info.guard_span.insert(sl.to_string(), span);
                if is_dynamic {
                    info.dynamic_guard_margin.insert(sl.to_string());
                } else {
                    info.dynamic_guard_margin.remove(sl);
                }
            }
            info.le_slice = Some(sl.to_string());
        }
    }
}

pub(crate) fn invalidate_var_facts(name: &str, env: &mut Env) {
    env.non_zero.remove(name);
    env.nonzero_exprs.retain(|sym| !sym.mentions_var(name));
    env.sym_bounds.retain(|(sym, _), _| !sym.mentions_var(name));
    env.sym_le_slice.retain(|(sym, _)| !sym.mentions_var(name));
    env.sym_lt_var
        .retain(|(sym, rv)| rv != name && !sym.mentions_var(name));
    env.sym_le_var
        .retain(|(sym, rv)| rv != name && !sym.mentions_var(name));
    env.sym_upper_const.retain(|sym, _| !sym.mentions_var(name));
    for vi in env.vars.values_mut() {
        if vi.lt_var.as_deref() == Some(name) {
            vi.lt_var = None;
        }
    }
}

pub(crate) fn invalidate_field_facts(base: &str, field: &str, env: &mut Env) {
    env.nonzero_exprs
        .retain(|sym| !sym.mentions_field(base, field));
    env.sym_bounds
        .retain(|(sym, _), _| !sym.mentions_field(base, field));
    env.sym_le_slice
        .retain(|(sym, _)| !sym.mentions_field(base, field));
    env.sym_lt_var
        .retain(|(sym, _)| !sym.mentions_field(base, field));
    env.sym_le_var
        .retain(|(sym, _)| !sym.mentions_field(base, field));
    env.sym_upper_const
        .retain(|sym, _| !sym.mentions_field(base, field));
}

pub(crate) fn invalidate_buf_len_changed(path: &str, env: &mut Env) {
    let root = path.split('.').next().unwrap_or(path);
    env.sym_bounds.retain(|(sym, _), _| !sym.mentions_var(root));
    env.sym_le_slice.retain(|(sym, _)| !sym.mentions_var(root));
    env.sym_lt_var.retain(|(sym, _)| !sym.mentions_var(root));
    env.sym_le_var.retain(|(sym, _)| !sym.mentions_var(root));
    env.sym_upper_const.retain(|sym, _| !sym.mentions_var(root));
    env.nonzero_exprs.retain(|sym| !sym.mentions_var(root));
}

pub(crate) fn ty_may_contain_buf_len_in(
    ty: &Ty,
    structs: &BTreeMap<String, StructInfo>,
    enums: &BTreeMap<String, EnumInfo>,
) -> bool {
    match ty {
        Ty::Buf(_) | Ty::Slice(_) | Ty::SliceU8 | Ty::Str | Ty::Error => true,
        Ty::Struct(sn) => structs
            .get(sn)
            .is_none_or(|si| si.has_backing_buf || si.has_slice_field),
        Ty::Enum(en) => enums
            .get(en)
            .is_none_or(|ei| ei.has_backing_buf || ei.has_slice_field),
        Ty::Box(inner) | Ty::Array(inner, _) => ty_may_contain_buf_len_in(inner, structs, enums),
        Ty::Tuple(elems) => elems
            .iter()
            .any(|e| ty_may_contain_buf_len_in(e, structs, enums)),
        _ => false,
    }
}

fn is_len_preserving_builtin_method(method: &str) -> bool {
    matches!(
        method,
        "as_slice"
            | "slice"
            | "len"
            | "cap"
            | "is_empty"
            | "load_u16_le"
            | "load_u32_le"
            | "load_u64_le"
            | "store_u16_le"
            | "store_u32_le"
            | "store_u64_le"
            | "store"
            | "load"
            | "get"
            | "first"
            | "last"
            | "ptr"
            | "simd_bits"
            | "is_x86_64"
            | "is_arm64"
            | "is_wasm32"
            | "is_some"
            | "is_none"
            | "is_ok"
            | "is_err"
            | "unwrap_or"
            | "wrapping_add"
            | "wrapping_sub"
            | "saturating_sub"
            | "wrapping_mul"
            | "count_ones"
            | "leading_zeros"
            | "trailing_zeros"
            | "rotate_left"
            | "rotate_right"
            | "swap_bytes"
            | "swap"
    )
}

fn is_len_mutating_builtin_method(method: &str) -> bool {
    matches!(
        method,
        "push"
            | "pop"
            | "pop_opt"
            | "pop_move"
            | "clear"
            | "resize"
            | "truncate"
            | "extend_slice"
            | "free"
            | "reserve"
            | "shrink_to_fit"
            | "swap_remove"
            | "insert"
            | "remove"
            | "set_len"
            | "reset"
    )
}

/// `expr` starts at a SIMD built-in such as `u8xN::load(..)`. A SIMD value holds no buffer, its
/// built-in methods give only SIMD values and scalars, and `impl` accepts only structs and enums.
/// Thus a method call on it cannot be a user method of the same name, such as `Tally::add`.
fn is_simd_value(expr: &Expr, fns: &BTreeMap<String, FnSig>) -> bool {
    match &expr.kind {
        ExprKind::Call { callee, .. } => {
            !fns.contains_key(callee)
                && callee.split_once("::").is_some_and(|(ty, _)| {
                    matches!(
                        ty,
                        "u8x16" | "u8x32" | "u8x64" | "u8xN" | "i16x8" | "f32x4" | "f32x8"
                            | "f32x16" | "f32xN" | "f64x2" | "f64x4" | "f64x8" | "f64xN"
                    )
                })
        }
        ExprKind::MethodCall { receiver, .. } => is_simd_value(receiver, fns),
        _ => false,
    }
}

struct BufLenScan {
    direct: bool,
    callees: BTreeSet<String>,
    called_methods: BTreeSet<String>,
}

fn scan_block_buf_len(
    blk: &Block,
    inout_buf_params: &BTreeSet<String>,
    fields_with_buf_len: &BTreeSet<&str>,
    fns: &BTreeMap<String, FnSig>,
    out: &mut BufLenScan,
) {
    for stmt in &blk.stmts {
        match stmt {
            Stmt::Let { init, .. } => {
                scan_expr_buf_len(init, inout_buf_params, fields_with_buf_len, fns, out);
            }
            Stmt::Assign { target, value, .. } => {
                scan_expr_buf_len(value, inout_buf_params, fields_with_buf_len, fns, out);
                match target {
                    LValue::Var(name, _) => {
                        if inout_buf_params.contains(name) {
                            out.direct = true;
                        }
                    }
                    LValue::Field { base, field, .. } => {
                        if inout_buf_params.contains(base) && fields_with_buf_len.contains(field.as_str()) {
                            out.direct = true;
                        }
                    }
                    LValue::Index { index, .. } | LValue::FieldIndex { index, .. } => {
                        scan_expr_buf_len(index, inout_buf_params, fields_with_buf_len, fns, out);
                    }
                    LValue::Place(expr, _) => {
                        scan_expr_buf_len(expr, inout_buf_params, fields_with_buf_len, fns, out);
                        let touches_inout = expr_root_var(expr)
                            .is_none_or(|r| inout_buf_params.contains(&r));
                        if touches_inout {
                            match &expr.kind {
                                ExprKind::Field { field, .. }
                                    if !fields_with_buf_len.contains(field.as_str()) => {}
                                ExprKind::Index { .. } => {}
                                _ => out.direct = true,
                            }
                        }
                    }
                }
            }
            Stmt::Expr { expr, .. } => scan_expr_buf_len(expr, inout_buf_params, fields_with_buf_len, fns, out),
            Stmt::Return { value: Some(v), .. } => {
                scan_expr_buf_len(v, inout_buf_params, fields_with_buf_len, fns, out)
            }
            Stmt::If { cond, then_blk, else_blk, .. } => {
                scan_expr_buf_len(cond, inout_buf_params, fields_with_buf_len, fns, out);
                scan_block_buf_len(then_blk, inout_buf_params, fields_with_buf_len, fns, out);
                if let Some(eb) = else_blk {
                    scan_block_buf_len(eb, inout_buf_params, fields_with_buf_len, fns, out);
                }
            }
            Stmt::IfLet { scrutinee, then_blk, else_blk, .. } => {
                scan_expr_buf_len(scrutinee, inout_buf_params, fields_with_buf_len, fns, out);
                scan_block_buf_len(then_blk, inout_buf_params, fields_with_buf_len, fns, out);
                if let Some(eb) = else_blk {
                    scan_block_buf_len(eb, inout_buf_params, fields_with_buf_len, fns, out);
                }
            }
            Stmt::While { cond, body, .. } => {
                scan_expr_buf_len(cond, inout_buf_params, fields_with_buf_len, fns, out);
                scan_block_buf_len(body, inout_buf_params, fields_with_buf_len, fns, out);
            }
            Stmt::WhileLet { scrutinee, body, .. } => {
                scan_expr_buf_len(scrutinee, inout_buf_params, fields_with_buf_len, fns, out);
                scan_block_buf_len(body, inout_buf_params, fields_with_buf_len, fns, out);
            }
            Stmt::ForRange { lo, hi, body, .. } => {
                scan_expr_buf_len(lo, inout_buf_params, fields_with_buf_len, fns, out);
                scan_expr_buf_len(hi, inout_buf_params, fields_with_buf_len, fns, out);
                scan_block_buf_len(body, inout_buf_params, fields_with_buf_len, fns, out);
            }
            Stmt::Provide { effects, body, .. } => {
                if effects.iter().any(|e| e == "Unsafe") {
                    out.direct = true;
                }
                scan_block_buf_len(body, inout_buf_params, fields_with_buf_len, fns, out);
            }
            Stmt::Scope { body, .. } | Stmt::Spawn { body, .. } | Stmt::Defer { body, .. } => {
                scan_block_buf_len(body, inout_buf_params, fields_with_buf_len, fns, out);
            }
            Stmt::Check { cond, .. } => {
                scan_expr_buf_len(cond, inout_buf_params, fields_with_buf_len, fns, out);
            }
            _ => {}
        }
    }
    if let Some(tail) = &blk.tail {
        scan_expr_buf_len(tail, inout_buf_params, fields_with_buf_len, fns, out);
    }
}

fn scan_expr_buf_len(
    expr: &Expr,
    inout_buf_params: &BTreeSet<String>,
    fields_with_buf_len: &BTreeSet<&str>,
    fns: &BTreeMap<String, FnSig>,
    out: &mut BufLenScan,
) {
    match &expr.kind {
        ExprKind::Call { callee, args, .. } => {
            let mut passes_inout_buf = false;
            for a in args {
                scan_expr_buf_len(&a.expr, inout_buf_params, fields_with_buf_len, fns, out);
                if a.mode == ArgMode::Inout {
                    if expr_root_var(&a.expr).is_none_or(|r| inout_buf_params.contains(&r)) {
                        passes_inout_buf = true;
                    }
                }
            }
            if passes_inout_buf {
                if let Some(sig) = fns.get(callee) {
                    if sig.is_extern {
                        out.direct = true;
                    } else {
                        out.callees.insert(callee.clone());
                    }
                } else {
                    out.direct = true;
                }
            }
        }
        ExprKind::MethodCall { receiver, method, args, .. } => {
            scan_expr_buf_len(receiver, inout_buf_params, fields_with_buf_len, fns, out);
            let mut touches_inout = !is_simd_value(receiver, fns)
                && expr_root_var(receiver).is_none_or(|r| inout_buf_params.contains(&r));
            for a in args {
                scan_expr_buf_len(&a.expr, inout_buf_params, fields_with_buf_len, fns, out);
                if a.mode == ArgMode::Inout
                    && expr_root_var(&a.expr).is_none_or(|r| inout_buf_params.contains(&r))
                {
                    touches_inout = true;
                }
            }
            if touches_inout {
                if is_len_mutating_builtin_method(method) {
                    out.direct = true;
                } else if !is_len_preserving_builtin_method(method) {
                    out.called_methods.insert(method.clone());
                }
            }
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            scan_expr_buf_len(lhs, inout_buf_params, fields_with_buf_len, fns, out);
            scan_expr_buf_len(rhs, inout_buf_params, fields_with_buf_len, fns, out);
        }
        ExprKind::Not(e)
        | ExprKind::Neg(e)
        | ExprKind::Deref(e)
        | ExprKind::Try(e)
        | ExprKind::Cast { expr: e, .. }
        | ExprKind::Field { base: e, .. }
        | ExprKind::ArrayRepeat { val: e, .. } => {
            scan_expr_buf_len(e, inout_buf_params, fields_with_buf_len, fns, out);
        }
        ExprKind::Index { base, index } => {
            scan_expr_buf_len(base, inout_buf_params, fields_with_buf_len, fns, out);
            scan_expr_buf_len(index, inout_buf_params, fields_with_buf_len, fns, out);
        }
        ExprKind::SliceRange { base, lo, hi } => {
            scan_expr_buf_len(base, inout_buf_params, fields_with_buf_len, fns, out);
            scan_expr_buf_len(lo, inout_buf_params, fields_with_buf_len, fns, out);
            scan_expr_buf_len(hi, inout_buf_params, fields_with_buf_len, fns, out);
        }
        ExprKind::StructLit { fields, .. } => {
            for (_, fe) in fields {
                scan_expr_buf_len(fe, inout_buf_params, fields_with_buf_len, fns, out);
            }
        }
        ExprKind::EnumLit { payloads, .. }
        | ExprKind::Tuple(payloads)
        | ExprKind::ArrayLit(payloads) => {
            for p in payloads {
                scan_expr_buf_len(p, inout_buf_params, fields_with_buf_len, fns, out);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            scan_expr_buf_len(scrutinee, inout_buf_params, fields_with_buf_len, fns, out);
            for arm in arms {
                if let Some(g) = &arm.guard {
                    scan_expr_buf_len(g, inout_buf_params, fields_with_buf_len, fns, out);
                }
                scan_expr_buf_len(&arm.body, inout_buf_params, fields_with_buf_len, fns, out);
            }
        }
        ExprKind::If { cond, then_blk, else_blk } => {
            scan_expr_buf_len(cond, inout_buf_params, fields_with_buf_len, fns, out);
            scan_block_buf_len(then_blk, inout_buf_params, fields_with_buf_len, fns, out);
            if let Some(eb) = else_blk {
                scan_block_buf_len(eb, inout_buf_params, fields_with_buf_len, fns, out);
            }
        }
        ExprKind::IfLet { scrutinee, then_blk, else_blk, .. } => {
            scan_expr_buf_len(scrutinee, inout_buf_params, fields_with_buf_len, fns, out);
            scan_block_buf_len(then_blk, inout_buf_params, fields_with_buf_len, fns, out);
            if let Some(eb) = else_blk {
                scan_block_buf_len(eb, inout_buf_params, fields_with_buf_len, fns, out);
            }
        }
        ExprKind::Block(b) => scan_block_buf_len(b, inout_buf_params, fields_with_buf_len, fns, out),
        _ => {}
    }
}

/// Sound interprocedural fixed-point: returns the set of function/method names that may change
/// the length of any `Buf`/`Slice` reachable through an `inout` parameter. Any function NOT in
/// this set is statically guaranteed to preserve `.len` on all buffers reachable via its `inout`
/// arguments.
pub(crate) fn compute_fn_may_change_buf_len(
    prog: &Program,
    fns: &BTreeMap<String, FnSig>,
    structs: &BTreeMap<String, StructInfo>,
    enums: &BTreeMap<String, EnumInfo>,
) -> BTreeSet<String> {
    let mut may_change: BTreeSet<String> = BTreeSet::new();
    let mut method_impls: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (name, sig) in fns {
        if sig.is_extern {
            may_change.insert(name.clone());
        }
        if let Some((_, m)) = name.rsplit_once(flint_core::METHOD_MANGLE_SEP) {
            method_impls.entry(m.to_string()).or_default().push(name.clone());
        }
    }

    let mut fields_with_buf_len: BTreeSet<&str> = BTreeSet::new();
    for si in structs.values() {
        if si.has_backing_buf || si.has_slice_field {
            for (fname, fty, _) in &si.fields {
                if ty_may_contain_buf_len_in(fty, structs, enums) {
                    fields_with_buf_len.insert(fname.as_str());
                }
            }
        }
    }

    let mut scans: BTreeMap<String, BufLenScan> = BTreeMap::new();
    let mut collect_one = |name: String, body: &Block| {
        let mut inout_buf_params = BTreeSet::new();
        if let Some(sig) = fns.get(&name) {
            for (mode, pname, pty) in &sig.params {
                if *mode == ParamMode::Inout && ty_may_contain_buf_len_in(pty, structs, enums) {
                    inout_buf_params.insert(pname.clone());
                }
            }
        }
        if inout_buf_params.is_empty() {
            return;
        }
        let mut scan = BufLenScan {
            direct: false,
            callees: BTreeSet::new(),
            called_methods: BTreeSet::new(),
        };
        scan_block_buf_len(body, &inout_buf_params, &fields_with_buf_len, fns, &mut scan);
        if scan.direct {
            may_change.insert(name);
        } else {
            scans.insert(name, scan);
        }
    };

    for item in &prog.items {
        match item {
            Item::Fn(f) => collect_one(f.name.clone(), &f.body),
            Item::Impl(imp) => {
                for m in &imp.methods {
                    let mangled = flint_core::mangle_method_name(&imp.type_name, &m.name);
                    collect_one(mangled, &m.body);
                }
            }
            _ => {}
        }
    }

    loop {
        let mut changed = false;
        let pending: Vec<String> = scans
            .keys()
            .filter(|k| !may_change.contains(*k))
            .cloned()
            .collect();
        for name in pending {
            let scan = &scans[&name];
            let hits_callee = scan.callees.iter().any(|c| may_change.contains(c));
            let hits_method = scan.called_methods.iter().any(|m| {
                method_impls
                    .get(m)
                    .is_some_and(|impls| impls.iter().any(|im| may_change.contains(im)))
            });
            if hits_callee || hits_method {
                may_change.insert(name);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    may_change
}

impl<'a> Checker<'a> {
    pub(crate) fn method_name_may_change_buf_len(&self, method: &str) -> bool {
        if is_len_mutating_builtin_method(method) {
            return true;
        }
        if is_len_preserving_builtin_method(method) {
            return false;
        }
        self.method_names_may_change_buf_len.contains(method)
    }

    pub(crate) fn collect_block_mutations(
        &self,
        blk: &Block,
        env: &Env,
        mutated_vars: &mut BTreeSet<String>,
        mutated_fields: &mut BTreeSet<(String, String)>,
        shrunk_bufs: &mut BTreeSet<String>,
    ) {
        for stmt in &blk.stmts {
            match stmt {
                Stmt::Let { init, .. } => {
                    self.collect_expr_mutations(init, env, mutated_vars, mutated_fields, shrunk_bufs)
                }
                Stmt::Assign { target, value, .. } => {
                    self.collect_expr_mutations(value, env, mutated_vars, mutated_fields, shrunk_bufs);
                    match target {
                        LValue::Var(name, _) => {
                            mutated_vars.insert(name.clone());
                        }
                        LValue::Field { base, field, .. } => {
                            mutated_fields.insert((base.clone(), field.clone()));
                            let field_is_buf = env
                                .vars
                                .get(base)
                                .and_then(|vi| match &vi.ty {
                                    Ty::Struct(sn) => self.structs.get(sn),
                                    _ => None,
                                })
                                .and_then(|si| si.fields.iter().find(|(n, _, _)| n == field))
                                .is_none_or(|(_, fty, _)| ty_may_contain_buf_len_in(fty, self.structs, self.enums));
                            if field_is_buf {
                                shrunk_bufs.insert(format!("{base}.{field}"));
                            }
                        }
                        LValue::Index { index, .. } | LValue::FieldIndex { index, .. } => {
                            self.collect_expr_mutations(index, env, mutated_vars, mutated_fields, shrunk_bufs);
                        }
                        LValue::Place(expr, _) => {
                            if let Some(root) = expr_root_var(expr) {
                                mutated_vars.insert(root);
                            }
                            if let Some(path) = expr_buf_path(expr) {
                                shrunk_bufs.insert(path);
                            }
                            self.collect_expr_mutations(expr, env, mutated_vars, mutated_fields, shrunk_bufs);
                        }
                    }
                }
                Stmt::Expr { expr, .. } => {
                    self.collect_expr_mutations(expr, env, mutated_vars, mutated_fields, shrunk_bufs)
                }
                Stmt::Return { value: Some(v), .. } => {
                    self.collect_expr_mutations(v, env, mutated_vars, mutated_fields, shrunk_bufs)
                }
                Stmt::If { cond, then_blk, else_blk, .. } => {
                    self.collect_expr_mutations(cond, env, mutated_vars, mutated_fields, shrunk_bufs);
                    self.collect_block_mutations(then_blk, env, mutated_vars, mutated_fields, shrunk_bufs);
                    if let Some(eb) = else_blk {
                        self.collect_block_mutations(eb, env, mutated_vars, mutated_fields, shrunk_bufs);
                    }
                }
                Stmt::IfLet { scrutinee, then_blk, else_blk, .. } => {
                    self.collect_expr_mutations(scrutinee, env, mutated_vars, mutated_fields, shrunk_bufs);
                    self.collect_block_mutations(then_blk, env, mutated_vars, mutated_fields, shrunk_bufs);
                    if let Some(eb) = else_blk {
                        self.collect_block_mutations(eb, env, mutated_vars, mutated_fields, shrunk_bufs);
                    }
                }
                Stmt::While { cond, body, .. } => {
                    self.collect_expr_mutations(cond, env, mutated_vars, mutated_fields, shrunk_bufs);
                    self.collect_block_mutations(body, env, mutated_vars, mutated_fields, shrunk_bufs);
                }
                Stmt::WhileLet { scrutinee, body, .. } => {
                    self.collect_expr_mutations(scrutinee, env, mutated_vars, mutated_fields, shrunk_bufs);
                    self.collect_block_mutations(body, env, mutated_vars, mutated_fields, shrunk_bufs);
                }
                Stmt::ForRange { lo, hi, body, .. } => {
                    self.collect_expr_mutations(lo, env, mutated_vars, mutated_fields, shrunk_bufs);
                    self.collect_expr_mutations(hi, env, mutated_vars, mutated_fields, shrunk_bufs);
                    self.collect_block_mutations(body, env, mutated_vars, mutated_fields, shrunk_bufs);
                }
                Stmt::Scope { body, .. }
                | Stmt::Spawn { body, .. }
                | Stmt::Provide { body, .. }
                | Stmt::Defer { body, .. } => {
                    self.collect_block_mutations(body, env, mutated_vars, mutated_fields, shrunk_bufs);
                }
                Stmt::Check { cond, .. } => {
                    self.collect_expr_mutations(cond, env, mutated_vars, mutated_fields, shrunk_bufs)
                }
                _ => {}
            }
        }
        if let Some(tail) = &blk.tail {
            self.collect_expr_mutations(tail, env, mutated_vars, mutated_fields, shrunk_bufs);
        }
    }

    fn collect_expr_mutations(
        &self,
        expr: &Expr,
        env: &Env,
        mutated_vars: &mut BTreeSet<String>,
        mutated_fields: &mut BTreeSet<(String, String)>,
        shrunk_bufs: &mut BTreeSet<String>,
    ) {
        match &expr.kind {
            ExprKind::MethodCall { receiver, method, args, .. } => {
                let m_changes_len = self.method_name_may_change_buf_len(method);
                self.collect_expr_mutations(receiver, env, mutated_vars, mutated_fields, shrunk_bufs);
                for a in args {
                    self.collect_expr_mutations(&a.expr, env, mutated_vars, mutated_fields, shrunk_bufs);
                    if a.mode == ArgMode::Inout {
                        if let Some(r) = expr_root_var(&a.expr) {
                            mutated_vars.insert(r);
                        }
                        if m_changes_len {
                            if let Some(p) = expr_buf_path(&a.expr) {
                                shrunk_bufs.insert(p);
                            }
                        }
                    }
                }
                if matches!(method.as_str(), "pop" | "pop_opt" | "pop_move" | "clear" | "resize" | "free")
                    || (m_changes_len && !matches!(method.as_str(), "push" | "extend_slice"))
                {
                    if let Some(p) = expr_buf_path(receiver) {
                        shrunk_bufs.insert(p);
                    }
                    if let Some(r) = expr_root_var(receiver) {
                        mutated_vars.insert(r);
                    }
                } else if matches!(method.as_str(), "push" | "extend_slice") {
                    if let Some(r) = expr_root_var(receiver) {
                        mutated_vars.insert(r);
                    }
                }
            }
            ExprKind::Call { callee, args, .. } => {
                let c_changes_len = self.fn_may_change_buf_len.contains(callee)
                    || !self.fns.contains_key(callee);
                for a in args {
                    self.collect_expr_mutations(&a.expr, env, mutated_vars, mutated_fields, shrunk_bufs);
                    if a.mode == ArgMode::Inout {
                        if let Some(r) = expr_root_var(&a.expr) {
                            mutated_vars.insert(r);
                        }
                        if c_changes_len {
                            if let Some(p) = expr_buf_path(&a.expr) {
                                shrunk_bufs.insert(p);
                            }
                        }
                    }
                }
            }
            ExprKind::Binary { lhs, rhs, .. } => {
                self.collect_expr_mutations(lhs, env, mutated_vars, mutated_fields, shrunk_bufs);
                self.collect_expr_mutations(rhs, env, mutated_vars, mutated_fields, shrunk_bufs);
            }
            ExprKind::Not(e)
            | ExprKind::Neg(e)
            | ExprKind::Deref(e)
            | ExprKind::Try(e)
            | ExprKind::Cast { expr: e, .. }
            | ExprKind::Field { base: e, .. }
            | ExprKind::ArrayRepeat { val: e, .. } => {
                self.collect_expr_mutations(e, env, mutated_vars, mutated_fields, shrunk_bufs);
            }
            ExprKind::Index { base, index } => {
                self.collect_expr_mutations(base, env, mutated_vars, mutated_fields, shrunk_bufs);
                self.collect_expr_mutations(index, env, mutated_vars, mutated_fields, shrunk_bufs);
            }
            ExprKind::SliceRange { base, lo, hi } => {
                self.collect_expr_mutations(base, env, mutated_vars, mutated_fields, shrunk_bufs);
                self.collect_expr_mutations(lo, env, mutated_vars, mutated_fields, shrunk_bufs);
                self.collect_expr_mutations(hi, env, mutated_vars, mutated_fields, shrunk_bufs);
            }
            ExprKind::StructLit { fields, .. } => {
                for (_, fe) in fields {
                    self.collect_expr_mutations(fe, env, mutated_vars, mutated_fields, shrunk_bufs);
                }
            }
            ExprKind::EnumLit { payloads, .. }
            | ExprKind::Tuple(payloads)
            | ExprKind::ArrayLit(payloads) => {
                for p in payloads {
                    self.collect_expr_mutations(p, env, mutated_vars, mutated_fields, shrunk_bufs);
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                self.collect_expr_mutations(scrutinee, env, mutated_vars, mutated_fields, shrunk_bufs);
                for arm in arms {
                    if let Some(g) = &arm.guard {
                        self.collect_expr_mutations(g, env, mutated_vars, mutated_fields, shrunk_bufs);
                    }
                    self.collect_expr_mutations(&arm.body, env, mutated_vars, mutated_fields, shrunk_bufs);
                }
            }
            ExprKind::If { cond, then_blk, else_blk } => {
                self.collect_expr_mutations(cond, env, mutated_vars, mutated_fields, shrunk_bufs);
                self.collect_block_mutations(then_blk, env, mutated_vars, mutated_fields, shrunk_bufs);
                if let Some(eb) = else_blk {
                    self.collect_block_mutations(eb, env, mutated_vars, mutated_fields, shrunk_bufs);
                }
            }
            ExprKind::IfLet { scrutinee, then_blk, else_blk, .. } => {
                self.collect_expr_mutations(scrutinee, env, mutated_vars, mutated_fields, shrunk_bufs);
                self.collect_block_mutations(then_blk, env, mutated_vars, mutated_fields, shrunk_bufs);
                if let Some(eb) = else_blk {
                    self.collect_block_mutations(eb, env, mutated_vars, mutated_fields, shrunk_bufs);
                }
            }
            ExprKind::Block(b) => {
                self.collect_block_mutations(b, env, mutated_vars, mutated_fields, shrunk_bufs)
            }
            _ => {}
        }
    }
}

pub(crate) fn buf_path_in_outer(path: &str, outer_keys: &BTreeSet<String>) -> bool {
    let root = path.split('.').next().unwrap_or(path);
    outer_keys.contains(root)
}

pub(crate) fn merge_alias_owners_from(env: &mut Env, sub: &Env, outer_keys: &BTreeSet<String>) {
    for k in outer_keys {
        if let (Some(dst), Some(src)) = (env.vars.get_mut(k), sub.vars.get(k)) {
            for p in &src.alias_owners {
                if buf_path_in_outer(p, outer_keys) {
                    dst.alias_owners.insert(p.clone());
                }
            }
            if dst.borrow_local_owner.is_none() {
                dst.borrow_local_owner = src
                    .borrow_local_owner
                    .as_ref()
                    .filter(|o| outer_keys.contains(*o))
                    .cloned();
            }
            if dst.invalidated_by.is_none() {
                dst.invalidated_by = src.invalidated_by.clone();
            }
        }
    }
}

/// Merge all narrowed bounds and mutation invalidations from the sole surviving (non-exiting) branch
/// of an `if`/`else` back into the enclosing `env`.
pub(crate) fn merge_surviving_branch_facts(
    env: &mut Env,
    surviving: &Env,
    outer_keys: &BTreeSet<String>,
) {
    for k in outer_keys {
        if let (Some(dst), Some(src)) = (env.vars.get_mut(k), surviving.vars.get(k)) {
            dst.interval = src.interval;
            dst.interval_span = src.interval_span;
            dst.slice_margin = src
                .slice_margin
                .iter()
                .filter(|(p, _)| buf_path_in_outer(p, outer_keys))
                .map(|(p, m)| (p.clone(), *m))
                .collect();
            dst.guard_span = src
                .guard_span
                .iter()
                .filter(|(p, _)| buf_path_in_outer(p, outer_keys))
                .map(|(p, s)| (p.clone(), *s))
                .collect();
            dst.dynamic_guard_margin = src
                .dynamic_guard_margin
                .iter()
                .filter(|p| buf_path_in_outer(p, outer_keys))
                .cloned()
                .collect();
            dst.le_slice = src
                .le_slice
                .as_ref()
                .filter(|p| buf_path_in_outer(p, outer_keys))
                .cloned();
            dst.lt_var = src
                .lt_var
                .as_ref()
                .filter(|v| outer_keys.contains(*v))
                .cloned();
            dst.len_of = src
                .len_of
                .as_ref()
                .filter(|p| buf_path_in_outer(p, outer_keys))
                .cloned();
            dst.minus_one_of = src
                .minus_one_of
                .as_ref()
                .filter(|p| buf_path_in_outer(p, outer_keys))
                .cloned();
            dst.alias_owners = src
                .alias_owners
                .iter()
                .filter(|p| buf_path_in_outer(p, outer_keys))
                .cloned()
                .collect();
            dst.borrow_local_owner = src
                .borrow_local_owner
                .as_ref()
                .filter(|o| outer_keys.contains(*o))
                .cloned();
            dst.invalidated_by = src.invalidated_by.clone();
        }
    }
    env.nonempty_bufs = surviving
        .nonempty_bufs
        .iter()
        .filter(|p| buf_path_in_outer(p, outer_keys))
        .cloned()
        .collect();
    env.min_buf_len = surviving
        .min_buf_len
        .iter()
        .filter(|(p, _)| buf_path_in_outer(p, outer_keys))
        .map(|(p, m)| (p.clone(), *m))
        .collect();
    env.non_zero = surviving
        .non_zero
        .iter()
        .filter(|v| outer_keys.contains(*v))
        .cloned()
        .collect();
    env.nonzero_exprs = surviving
        .nonzero_exprs
        .iter()
        .filter(|e| e.all_vars_in(outer_keys))
        .cloned()
        .collect();
    env.sym_bounds = surviving
        .sym_bounds
        .iter()
        .filter(|((e, sl), _)| e.all_vars_in(outer_keys) && buf_path_in_outer(sl, outer_keys))
        .map(|(k, v)| (k.clone(), *v))
        .collect();
    env.sym_le_slice = surviving
        .sym_le_slice
        .iter()
        .filter(|(e, sl)| e.all_vars_in(outer_keys) && buf_path_in_outer(sl, outer_keys))
        .cloned()
        .collect();
    env.sym_lt_var = surviving
        .sym_lt_var
        .iter()
        .filter(|(e, rv)| e.all_vars_in(outer_keys) && outer_keys.contains(rv))
        .cloned()
        .collect();
    env.sym_le_var = surviving
        .sym_le_var
        .iter()
        .filter(|(e, rv)| e.all_vars_in(outer_keys) && outer_keys.contains(rv))
        .cloned()
        .collect();
    env.sym_upper_const = surviving
        .sym_upper_const
        .iter()
        .filter(|(e, _)| e.all_vars_in(outer_keys))
        .map(|(k, v)| (k.clone(), *v))
        .collect();
}

/// Join (intersect) facts from two fallthrough branches `a` and `b` back into `env`.
/// Any fact invalidated in EITHER branch is dropped so mutations in branches are 100% sound.
pub(crate) fn join_branch_facts(
    env: &mut Env,
    a: &Env,
    b: &Env,
    outer_keys: &BTreeSet<String>,
) {
    for k in outer_keys {
        if let (Some(dst), Some(va), Some(vb)) = (env.vars.get_mut(k), a.vars.get(k), b.vars.get(k))
        {
            dst.interval = (
                va.interval.0.min(vb.interval.0),
                va.interval.1.max(vb.interval.1),
            );
            dst.slice_margin = va
                .slice_margin
                .iter()
                .filter_map(|(p, &ma)| {
                    if !buf_path_in_outer(p, outer_keys) {
                        return None;
                    }
                    vb.slice_margin.get(p).map(|&mb| (p.clone(), ma.min(mb)))
                })
                .collect();
            dst.dynamic_guard_margin = dst
                .slice_margin
                .keys()
                .filter(|p| {
                    va.dynamic_guard_margin.contains(*p) || vb.dynamic_guard_margin.contains(*p)
                })
                .cloned()
                .collect();
            dst.le_slice = if va.le_slice == vb.le_slice {
                va.le_slice
                    .as_ref()
                    .filter(|p| buf_path_in_outer(p, outer_keys))
                    .cloned()
            } else {
                None
            };
            dst.lt_var = if va.lt_var == vb.lt_var {
                va.lt_var
                    .as_ref()
                    .filter(|v| outer_keys.contains(*v))
                    .cloned()
            } else {
                None
            };
            dst.len_of = if va.len_of == vb.len_of {
                va.len_of
                    .as_ref()
                    .filter(|p| buf_path_in_outer(p, outer_keys))
                    .cloned()
            } else {
                None
            };
            dst.minus_one_of = if va.minus_one_of == vb.minus_one_of {
                va.minus_one_of
                    .as_ref()
                    .filter(|p| buf_path_in_outer(p, outer_keys))
                    .cloned()
            } else {
                None
            };
            // Soundness (MVS view aliasing): union live view alias owners across BOTH branches
            // so `if c { s = a.as_slice() }; f(inout a, s)` always retains `"a"` in `s.alias_owners`.
            dst.alias_owners = va
                .alias_owners
                .union(&vb.alias_owners)
                .filter(|p| buf_path_in_outer(p, outer_keys))
                .cloned()
                .collect();
            dst.borrow_local_owner = va
                .borrow_local_owner
                .as_ref()
                .filter(|o| outer_keys.contains(*o))
                .or_else(|| vb.borrow_local_owner.as_ref().filter(|o| outer_keys.contains(*o)))
                .cloned();
            dst.invalidated_by = va.invalidated_by.clone().or_else(|| vb.invalidated_by.clone());
        }
    }
    env.nonempty_bufs = a
        .nonempty_bufs
        .intersection(&b.nonempty_bufs)
        .filter(|p| buf_path_in_outer(p, outer_keys))
        .cloned()
        .collect();
    env.min_buf_len = a
        .min_buf_len
        .iter()
        .filter_map(|(p, &ma)| {
            if !buf_path_in_outer(p, outer_keys) {
                return None;
            }
            b.min_buf_len.get(p).map(|&mb| (p.clone(), ma.min(mb)))
        })
        .collect();
    env.non_zero = a
        .non_zero
        .intersection(&b.non_zero)
        .filter(|v| outer_keys.contains(*v))
        .cloned()
        .collect();
    env.nonzero_exprs = a
        .nonzero_exprs
        .intersection(&b.nonzero_exprs)
        .filter(|e| e.all_vars_in(outer_keys))
        .cloned()
        .collect();
    env.sym_bounds = a
        .sym_bounds
        .iter()
        .filter_map(|((e, sl), ia)| {
            if !e.all_vars_in(outer_keys) || !buf_path_in_outer(sl, outer_keys) {
                return None;
            }
            b.sym_bounds.get(&(e.clone(), sl.clone())).map(|ib| {
                (
                    (e.clone(), sl.clone()),
                    SymBoundInfo {
                        margin: ia.margin.min(ib.margin),
                        is_dynamic: ia.is_dynamic || ib.is_dynamic,
                        span: ia.span,
                    },
                )
            })
        })
        .collect();
    env.sym_le_slice = a
        .sym_le_slice
        .intersection(&b.sym_le_slice)
        .filter(|(e, sl)| e.all_vars_in(outer_keys) && buf_path_in_outer(sl, outer_keys))
        .cloned()
        .collect();
    env.sym_lt_var = a
        .sym_lt_var
        .intersection(&b.sym_lt_var)
        .filter(|(e, rv)| e.all_vars_in(outer_keys) && outer_keys.contains(rv))
        .cloned()
        .collect();
    env.sym_le_var = a
        .sym_le_var
        .intersection(&b.sym_le_var)
        .filter(|(e, rv)| e.all_vars_in(outer_keys) && outer_keys.contains(rv))
        .cloned()
        .collect();
    env.sym_upper_const = a
        .sym_upper_const
        .iter()
        .filter_map(|(e, &(ua, sa))| {
            if !e.all_vars_in(outer_keys) {
                return None;
            }
            b.sym_upper_const
                .get(e)
                .map(|&(ub, _)| (e.clone(), (ua.max(ub), sa)))
        })
        .collect();
}

/// Return `true` if values of `got` and `expected` have the same representation in memory.
///
/// An integer VALUE converts implicitly between widths. An integer in memory (an array, `Buf`,
/// `Box` or slice element, or an `inout` place) cannot: reading a `[2]u8` as a `[2]u64` reads past
/// its end, and writing a `u32` through an `inout u8` stores a value that a `u8` cannot hold.
pub(crate) fn same_repr(got: &Ty, expected: &Ty) -> bool {
    if got.is_int() && expected.is_int() && !got.is_int128() && !expected.is_int128() {
        return got.int_bits().unwrap_or(64) == expected.int_bits().unwrap_or(64)
            && got.is_signed_int() == expected.is_signed_int();
    }
    types_compat(got, expected)
}

/// Like [`types_compat`], for the value of `expr`: a negative untyped literal has type `i64` when
/// nothing else is known, but it is also a value of type `i128`.
pub(crate) fn value_compat(expr: &Expr, got: &Ty, expected: &Ty) -> bool {
    types_compat(got, expected) || (*expected == Ty::I128 && is_negative_untyped_int(expr))
}

/// Return `true` if a value of type `got` can be used where `expected` is required.
pub(crate) fn types_compat(got: &Ty, expected: &Ty) -> bool {
    if got.is_error() || expected.is_error() {
        return true;
    }
    if got == expected {
        return true;
    }
    match (got, expected) {
        (Ty::IntLit128(_), Ty::U128) | (Ty::U128, Ty::IntLit128(_)) => return true,
        (Ty::IntLit128(v), Ty::I128) | (Ty::I128, Ty::IntLit128(v)) => {
            return *v <= i128::MAX as u128;
        }
        (Ty::IntLit128(_), Ty::IntLit128(_)) => return true,
        (Ty::IntLit128(_), _) | (_, Ty::IntLit128(_)) => return false,
        (Ty::I128, Ty::I128) | (Ty::U128, Ty::U128) => return true,
        (Ty::RefinedUsize { lo, hi }, Ty::I128 | Ty::U128)
        | (Ty::I128 | Ty::U128, Ty::RefinedUsize { lo, hi })
            if lo == hi =>
        {
            return true;
        }
        (Ty::I128 | Ty::U128, _) | (_, Ty::I128 | Ty::U128) => return false,
        _ => {}
    }
    if got.is_int() && expected.is_int() {
        return true;
    }
    if matches!(
        (got, expected),
        (Ty::FloatLit, Ty::F32 | Ty::F64 | Ty::FloatLit)
            | (Ty::F32 | Ty::F64, Ty::FloatLit)
    ) {
        return true;
    }
    if let (Ty::Array(ga, n1), Ty::Array(ea, n2)) = (got, expected) {
        return n1 == n2 && same_repr(ga, ea);
    }
    if let (Ty::Box(ga), Ty::Box(ea)) = (got, expected) {
        return same_repr(ga, ea);
    }
    if let (Ty::Buf(ga), Ty::Buf(ea)) = (got, expected) {
        return same_repr(ga, ea);
    }
    if let (Ty::Array(ga, _), Ty::Slice(se)) = (got, expected) {
        return same_repr(ga, se);
    }
    if let (Ty::Array(ga, _), Ty::SliceU8) = (got, expected) {
        return **ga == Ty::U8;
    }
    if matches!((got, expected), (Ty::RawArray, Ty::Array(_, _))) {
        return true;
    }
    if let (Ty::SliceU8, Ty::Slice(se)) = (got, expected) {
        return **se == Ty::U8;
    }
    if matches!((got, expected), (Ty::Str, Ty::SliceU8) | (Ty::SliceU8, Ty::Str)) {
        return true;
    }
    if matches!(
        (got, expected),
        (Ty::FnPtr(_), Ty::FnPtr(None))
            | (Ty::FnPtr(None), Ty::FnPtr(_))
            | (Ty::FnPtr(_), Ty::U64 | Ty::Usize)
            | (Ty::U64 | Ty::Usize | Ty::RefinedUsize { .. }, Ty::FnPtr(None))
    ) {
        return true;
    }
    if let (Ty::FnPtr(Some((gp, gr))), Ty::FnPtr(Some((ep, er)))) = (got, expected) {
        return gp.len() == ep.len()
            && gp.iter().zip(ep.iter()).all(|(a, b)| same_repr(a, b))
            && same_repr(gr, er);
    }
    false
}

pub(crate) fn expr_always_returns(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::If { then_blk, else_blk: Some(eb), .. } => {
            block_always_returns(then_blk) && block_always_returns(eb)
        }
        ExprKind::Match { arms, .. } => !arms.is_empty() && arms.iter().all(|a| expr_always_returns(&a.body)),
        ExprKind::Block(b) => block_always_returns(b),
        _ => false,
    }
}

pub(crate) fn expr_always_exits(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::If { then_blk, else_blk: Some(eb), .. } => {
            block_always_exits(then_blk) && block_always_exits(eb)
        }
        ExprKind::Match { arms, .. } => !arms.is_empty() && arms.iter().all(|a| expr_always_exits(&a.body)),
        ExprKind::Block(b) => block_always_exits(b),
        _ => false,
    }
}

pub(crate) fn block_always_returns(blk: &Block) -> bool {
    if let Some(t) = &blk.tail {
        if expr_always_returns(t) {
            return true;
        }
    }
    blk.stmts.last().is_some_and(|s| match s {
        Stmt::Return { .. } => true,
        Stmt::If { then_blk, else_blk: Some(eb), .. } => {
            block_always_returns(then_blk) && block_always_returns(eb)
        }
        Stmt::Provide { body, .. } => block_always_returns(body),
        Stmt::Expr { expr, .. } => expr_always_returns(expr),
        _ => false,
    })
}

pub(crate) fn stmt_always_exits(s: &Stmt) -> bool {
    match s {
        Stmt::Return { .. } | Stmt::Break(_, _) | Stmt::Continue(_, _) => true,
        Stmt::If { then_blk, else_blk: Some(eb), .. } => {
            block_always_exits(then_blk) && block_always_exits(eb)
        }
        Stmt::Provide { body, .. } | Stmt::Scope { body, .. } => block_always_exits(body),
        Stmt::Expr { expr, .. } => expr_always_exits(expr),
        _ => false,
    }
}

pub(crate) fn block_always_exits(blk: &Block) -> bool {
    blk.stmts.iter().any(stmt_always_exits)
        || blk.tail.as_deref().is_some_and(expr_always_exits)
}

pub(crate) fn expr_buf_path(expr: &Expr) -> Option<String> {
    match &expr.kind {
        ExprKind::Var(n) => Some(n.clone()),
        ExprKind::Field { base, field } => {
            let bp = expr_buf_path(base)?;
            Some(format!("{bp}.{field}"))
        }
        ExprKind::Deref(base) => {
            let bp = expr_buf_path(base)?;
            Some(format!("(*{bp})"))
        }
        _ => None,
    }
}

pub(crate) fn expr_len_of(expr: &Expr, env: &Env) -> Option<String> {
    match &expr.kind {
        ExprKind::Field { base, field } if field == "len" => expr_buf_path(base),
        ExprKind::Var(v) => env.vars.get(v).and_then(|vi| vi.len_of.clone()),
        _ => None,
    }
}

pub(crate) fn expr_minus_one_of(expr: &Expr, env: &Env) -> Option<String> {
    if let ExprKind::Binary { op: BinOp::Sub, lhs, rhs } = &expr.kind {
        if matches!(rhs.kind, ExprKind::Int(1)) {
            if let Some(p) = expr_len_of(lhs, env) {
                if env.nonempty_bufs.contains(&p) {
                    return Some(p);
                }
            }
        }
    }
    None
}

/// Sound bitmask & modulo upper-bound theorem:
/// - `h & mask` where `mask == path.len - 1` (and `path.len >= 1`) satisfies `0 <= (h & mask) < path.len`!
/// - `h % path.len` (and `path.len >= 1`) satisfies `0 <= (h % path.len) < path.len`!
fn strictly_lt_buf_unsigned(expr: &Expr, env: &Env) -> Option<String> {
    let ExprKind::Binary { op, lhs, rhs } = &expr.kind else {
        return None;
    };
    if *op == BinOp::BitAnd {
        for side in [rhs, lhs] {
            if let ExprKind::Var(v) = &side.kind {
                if let Some(p) = env.vars.get(v).and_then(|vi| vi.minus_one_of.clone()) {
                    return Some(p);
                }
            }
            if let Some(p) = expr_minus_one_of(side, env) {
                return Some(p);
            }
        }
    } else if *op == BinOp::Mod {
        if let Some(p) = expr_len_of(rhs, env) {
            if env.nonempty_bufs.contains(&p) {
                return Some(p);
            }
        }
    }
    None
}

impl Checker<'_> {
    /// Like [`strictly_lt_buf_unsigned`], for each operand type: a signed `h % len` can be negative.
    /// (`h & (len - 1)` is never negative because `len - 1` is not.)
    pub(crate) fn expr_strictly_lt_buf(&self, expr: &Expr, env: &Env) -> Option<String> {
        if let ExprKind::Binary { op: BinOp::Mod, lhs, .. } = &expr.kind {
            if self.expr_is_signed(expr, env) && self.expr_interval(lhs, env).is_none() {
                return None;
            }
        }
        strictly_lt_buf_unsigned(expr, env)
    }

    /// `min(a, xs.len) <= xs.len`, unless `a` can be negative (a huge value as `usize`).
    pub(crate) fn expr_bounded_by_slice_len(&self, expr: &Expr, env: &Env) -> Option<String> {
        if let ExprKind::Call { args, .. } = &expr.kind {
            let may_be_negative =
                |e: &Expr| self.expr_is_signed(e, env) && self.expr_interval(e, env).is_none();
            if args.iter().any(|a| may_be_negative(&a.expr)) {
                return None;
            }
        }
        bounded_by_slice_len_unsigned(expr)
    }
}

/// Sound midpoint theorem for overflow-free binary search:
/// Given `lo < hi` and `hi <= sl.len`, both `lo + ((hi - lo) >> 1)` and `lo + (hi - lo) / 2`
/// satisfy `lo <= mid < hi <= sl.len` without overflow!
pub(crate) fn expr_midpoint_lt_buf(expr: &Expr, env: &Env) -> Option<(String, String)> {
    let ExprKind::Binary { op: BinOp::Add, lhs, rhs } = &expr.kind else {
        return None;
    };
    let ExprKind::Var(lo_v) = &lhs.kind else {
        return None;
    };
    let half_diff = match &rhs.kind {
        ExprKind::Binary { op: BinOp::Shr, lhs: diff, rhs: sh }
            if matches!(sh.kind, ExprKind::Int(1)) =>
        {
            diff
        }
        ExprKind::Binary { op: BinOp::Div, lhs: diff, rhs: d }
            if matches!(d.kind, ExprKind::Int(2)) =>
        {
            diff
        }
        _ => return None,
    };
    let ExprKind::Binary { op: BinOp::Sub, lhs: hi_e, rhs: lo_e } = &half_diff.kind else {
        return None;
    };
    let (ExprKind::Var(hi_v), ExprKind::Var(lo_v2)) = (&hi_e.kind, &lo_e.kind) else {
        return None;
    };
    if lo_v != lo_v2 {
        return None;
    }
    let lo_lt_hi = env
        .vars
        .get(lo_v)
        .and_then(|vi| vi.lt_var.as_deref())
        == Some(hi_v.as_str());
    if !lo_lt_hi {
        return None;
    }
    let sl = env.vars.get(hi_v).and_then(|vi| vi.le_slice.clone())?;
    Some((sl, hi_v.clone()))
}

/// Checks whether every assignment to `var` inside a `while` loop body provably preserves
/// `var <= sl.len` (non-increasing `hi = mid` / `hi = hi - k`, bitmask/mod `< sl.len`,
/// or bounded forward advance `var = var + c` with total back-edge advance `<= K` under
/// loop guard `var + K <= sl.len` / `var + K < sl.len`).
pub(crate) fn loop_var_le_preserved(
    cx: &Checker<'_>,
    var: &str,
    sl: &str,
    cond: &Expr,
    blk: &Block,
    env: &Env,
) -> bool {
    let mut mid_vars = BTreeSet::new();
    let guard = LoopGuard::from_cond(cx, var, cond, env);
    collect_mid_vars_for_hi(var, blk, &guard, &mut mid_vars);
    if check_le_preserved_assigns(cx, var, sl, blk, &mid_vars, env, &mut guard.clone()) {
        return true;
    }
    if let Some(guard_margin) = cond_var_slice_margin(cond, var, sl, env, cx.target) {
        if let Some(max_adv) = max_backedge_var_advance(cx, var, blk, &mid_vars, sl, env) {
            return max_adv <= guard_margin;
        }
    }
    false
}

/// `true` if each assignment to `var` in the loop is `h & (sl.len - 1)` or `h % sl.len`.
pub(crate) fn loop_var_lt_preserved(cx: &Checker<'_>, var: &str, sl: &str, blk: &Block, env: &Env) -> bool {
    all_assignments(blk, var, &mut |value| cx.expr_strictly_lt_buf(value, env).as_deref() == Some(sl))
}

/// `true` if `var` changes in the loop only by operations that usually do not increase it
/// (`x - 1`, `x & m`, `x >> 1`, a constant): then its bound before the loop is worth a try.
pub(crate) fn loop_var_seems_to_shrink(var: &str, blk: &Block) -> bool {
    all_assignments(blk, var, &mut |value| match &value.kind {
        ExprKind::Int(_) => true,
        ExprKind::Binary { op, .. } => {
            matches!(op, BinOp::Sub | BinOp::BitAnd | BinOp::Mod | BinOp::Shr | BinOp::Div)
        }
        _ => false,
    })
}

/// `true` if `pred` accepts the value of each assignment to `var` in `blk` (nested blocks included).
pub(crate) fn all_assignments(blk: &Block, var: &str, pred: &mut dyn FnMut(&Expr) -> bool) -> bool {
    for s in &blk.stmts {
        let ok = match s {
            Stmt::Assign { target: LValue::Var(name, _), value, .. } if name == var => pred(value),
            Stmt::If { then_blk, else_blk, .. } => {
                all_assignments(then_blk, var, pred)
                    && else_blk.as_ref().is_none_or(|eb| all_assignments(eb, var, pred))
            }
            Stmt::While { body, .. }
            | Stmt::ForRange { body, .. }
            | Stmt::Provide { body, .. }
            | Stmt::Scope { body, .. } => all_assignments(body, var, pred),
            Stmt::Expr { expr, .. } => all_assignments_in_expr(expr, var, pred),
            Stmt::Let { init, .. } => all_assignments_in_expr(init, var, pred),
            _ => true,
        };
        if !ok {
            return false;
        }
    }
    blk.tail.as_ref().is_none_or(|t| all_assignments_in_expr(t, var, pred))
}

fn all_assignments_in_expr(expr: &Expr, var: &str, pred: &mut dyn FnMut(&Expr) -> bool) -> bool {
    match &expr.kind {
        ExprKind::If { then_blk, else_blk, .. } | ExprKind::IfLet { then_blk, else_blk, .. } => {
            all_assignments(then_blk, var, pred)
                && else_blk.as_ref().is_none_or(|eb| all_assignments(eb, var, pred))
        }
        ExprKind::Block(b) => all_assignments(b, var, pred),
        ExprKind::Match { arms, .. } => {
            arms.iter().all(|a| all_assignments_in_expr(&a.body, var, pred))
        }
        _ => true,
    }
}

/// What the conditions around an assignment prove about the assigned variable `hi`.
/// `hi - k` is a decrease only if `hi >= k`: otherwise it wraps to a huge value.
#[derive(Clone, Default)]
struct LoopGuard {
    /// `hi >= at_least` here.
    at_least: u64,
    /// Variables `lo` with `lo <= hi` here.
    not_above: BTreeSet<String>,
}

impl LoopGuard {
    fn from_cond(cx: &Checker<'_>, hi: &str, cond: &Expr, env: &Env) -> Self {
        let mut g = Self::default();
        g.learn(cx, hi, cond, env);
        g
    }

    fn learn(&mut self, cx: &Checker<'_>, hi: &str, cond: &Expr, env: &Env) {
        let ExprKind::Binary { op, lhs, rhs } = &cond.kind else {
            return;
        };
        if *op == BinOp::And {
            self.learn(cx, hi, lhs, env);
            self.learn(cx, hi, rhs, env);
            return;
        }
        let is_hi = |e: &Expr| matches!(&e.kind, ExprKind::Var(v) if v == hi);
        let (other, op) = if is_hi(lhs) {
            (rhs, *op)
        } else if is_hi(rhs) {
            let flipped = match op {
                BinOp::Lt => BinOp::Gt,
                BinOp::Le => BinOp::Ge,
                BinOp::Gt => BinOp::Lt,
                BinOp::Ge => BinOp::Le,
                other => *other,
            };
            (lhs, flipped)
        } else {
            return;
        };
        if cx.expr_is_signed(other, env) || env.vars.get(hi).is_none_or(|v| v.ty.is_signed_int()) {
            return;
        }
        let k = cx.expr_const_u64_ctx(other, env);
        let low = match op {
            BinOp::Gt => k.unwrap_or(0).saturating_add(1),
            BinOp::Ge | BinOp::Eq => k.unwrap_or(0),
            BinOp::Ne if k == Some(0) => 1,
            _ => return,
        };
        self.at_least = self.at_least.max(low);
        if let (BinOp::Gt | BinOp::Ge | BinOp::Eq, ExprKind::Var(lo)) = (op, &other.kind) {
            self.not_above.insert(lo.clone());
        }
    }

    /// Update the facts for `hi = value`. Return `false` if `value` is not proven `<= hi`.
    fn assign_hi(&mut self, cx: &Checker<'_>, hi: &str, value: &Expr, env: &Env) -> bool {
        self.not_above.clear();
        if let ExprKind::Binary { op: BinOp::Sub, lhs, rhs } = &value.kind {
            if matches!(&lhs.kind, ExprKind::Var(v) if v == hi) {
                return match cx.expr_const_u64_ctx(rhs, env) {
                    Some(k) if k <= self.at_least => {
                        self.at_least -= k;
                        true
                    }
                    _ => false,
                };
            }
        }
        self.at_least = 0;
        true
    }
}

fn cond_var_slice_margin(
    cond: &Expr,
    var: &str,
    sl: &str,
    env: &Env,
    target: TargetConfig,
) -> Option<u64> {
    let ExprKind::Binary { op, lhs, rhs } = &cond.kind else {
        return None;
    };
    if *op == BinOp::And {
        let a = cond_var_slice_margin(lhs, var, sl, env, target);
        let b = cond_var_slice_margin(rhs, var, sl, env, target);
        return match (a, b) {
            (Some(x), Some(y)) => Some(x.max(y)),
            (Some(x), None) | (None, Some(x)) => Some(x),
            (None, None) => None,
        };
    }
    if expr_len_of(rhs, env).as_deref() != Some(sl) {
        return None;
    }
    match (*op, &lhs.kind) {
        (BinOp::Lt, ExprKind::Var(v)) if v == var => Some(1),
        (BinOp::Le, ExprKind::Binary { op: BinOp::Add, lhs: a, rhs: b }) => {
            if matches!(&a.kind, ExprKind::Var(v) if v == var) {
                expr_const_u64(b, env, target)
            } else {
                None
            }
        }
        (BinOp::Lt, ExprKind::Binary { op: BinOp::Add, lhs: a, rhs: b }) => {
            if matches!(&a.kind, ExprKind::Var(v) if v == var) {
                expr_const_u64(b, env, target).map(|k| k.saturating_add(1))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Returns `(fallthrough_max_adv, continue_max_adv)` for paths in `blk`:
/// - `fallthrough_max_adv`: `Some(adv)` if control can fall through `blk` with max advance `adv` (`None` if `blk` always exits/breaks/returns/continues)
/// - `continue_max_adv`: max advance along any `continue` path inside `blk` (0 if none)
///
/// Returns `Err(())` if any path performs an unbounded assignment to `var`.
fn block_var_advance(
    cx: &Checker<'_>,
    var: &str,
    blk: &Block,
    mid_vars: &BTreeSet<String>,
    sl: &str,
    env: &Env,
) -> Result<(Option<u64>, u64), ()> {
    let mut cur: Option<u64> = Some(0);
    let mut cont_max: u64 = 0;
    for s in &blk.stmts {
        let Some(base_adv) = cur else {
            break;
        };
        match s {
            Stmt::Assign { target: LValue::Var(name, _), value, .. } if name == var => {
                if cx.expr_strictly_lt_buf(value, env).as_deref() == Some(sl) {
                    cur = Some(0);
                } else if let ExprKind::Binary { op: BinOp::Add, lhs, rhs } = &value.kind {
                    if matches!(&lhs.kind, ExprKind::Var(v) if v == var) {
                        if let Some(c) = cx.expr_const_u64_ctx(rhs, env) {
                            cur = Some(base_adv.checked_add(c).ok_or(())?);
                        } else {
                            return Err(());
                        }
                    } else {
                        return Err(());
                    }
                } else if matches!(&value.kind, ExprKind::Var(v) if v == var || mid_vars.contains(v))
                {
                    // Non-increasing assignment
                    cur = Some(base_adv);
                } else {
                    return Err(());
                }
            }
            Stmt::Break(_, _) | Stmt::Return { .. } => {
                cur = None;
            }
            Stmt::Continue(_, _) => {
                cont_max = cont_max.max(base_adv);
                cur = None;
            }
            Stmt::If { then_blk, else_blk, .. } => {
                let (t_ft, t_cont) = block_var_advance(cx, var, then_blk, mid_vars, sl, env)?;
                cont_max = cont_max.max(base_adv.saturating_add(t_cont));
                let (e_ft, e_cont) = if let Some(eb) = else_blk {
                    block_var_advance(cx, var, eb, mid_vars, sl, env)?
                } else {
                    (Some(0), 0)
                };
                cont_max = cont_max.max(base_adv.saturating_add(e_cont));
                cur = match (t_ft, e_ft) {
                    (Some(a), Some(b)) => Some(base_adv.checked_add(a.max(b)).ok_or(())?),
                    (Some(a), None) => Some(base_adv.checked_add(a).ok_or(())?),
                    (None, Some(b)) => Some(base_adv.checked_add(b).ok_or(())?),
                    (None, None) => None,
                };
            }
            Stmt::Provide { body, .. } => {
                let (b_ft, b_cont) = block_var_advance(cx, var, body, mid_vars, sl, env)?;
                cont_max = cont_max.max(base_adv.saturating_add(b_cont));
                cur = match b_ft {
                    Some(a) => Some(base_adv.checked_add(a).ok_or(())?),
                    None => None,
                };
            }
            Stmt::While { body, .. } | Stmt::ForRange { body, .. } => {
                // Only allow if nested loop preserves `<= sl.len` via non-increasing assigns (or doesn't touch `var`)
                if !check_le_preserved_assigns(cx, var, sl, body, mid_vars, env, &mut LoopGuard::default()) {
                    return Err(());
                }
            }
            Stmt::Expr { expr, .. } => {
                let (e_ft, e_cont) =
                    expr_var_advance(cx, var, expr, mid_vars, sl, env)?;
                cont_max = cont_max.max(base_adv.saturating_add(e_cont));
                cur = match e_ft {
                    Some(a) => Some(base_adv.checked_add(a).ok_or(())?),
                    None => None,
                };
            }
            _ => {}
        }
    }
    if let Some(base_adv) = cur {
        if let Some(tail) = &blk.tail {
            let (t_ft, t_cont) = expr_var_advance(cx, var, tail, mid_vars, sl, env)?;
            cont_max = cont_max.max(base_adv.saturating_add(t_cont));
            cur = match t_ft {
                Some(a) => Some(base_adv.checked_add(a).ok_or(())?),
                None => None,
            };
        }
    }
    Ok((cur, cont_max))
}

fn expr_var_advance(
    cx: &Checker<'_>,
    var: &str,
    expr: &Expr,
    mid_vars: &BTreeSet<String>,
    sl: &str,
    env: &Env,
) -> Result<(Option<u64>, u64), ()> {
    match &expr.kind {
        ExprKind::If { then_blk, else_blk, .. } => {
            let (t_ft, t_cont) = block_var_advance(cx, var, then_blk, mid_vars, sl, env)?;
            let (e_ft, e_cont) = if let Some(eb) = else_blk {
                block_var_advance(cx, var, eb, mid_vars, sl, env)?
            } else {
                (Some(0), 0)
            };
            let cont_max = t_cont.max(e_cont);
            let ft = match (t_ft, e_ft) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            };
            Ok((ft, cont_max))
        }
        ExprKind::Block(inner) => block_var_advance(cx, var, inner, mid_vars, sl, env),
        _ => {
            if check_le_preserved_in_expr(cx, var, sl, expr, mid_vars, env, &LoopGuard::default()) {
                Ok((Some(0), 0))
            } else {
                Err(())
            }
        }
    }
}

fn max_backedge_var_advance(
    cx: &Checker<'_>,
    var: &str,
    blk: &Block,
    mid_vars: &BTreeSet<String>,
    sl: &str,
    env: &Env,
) -> Option<u64> {
    let (ft, cont) = block_var_advance(cx, var, blk, mid_vars, sl, env).ok()?;
    Some(ft.unwrap_or(0).max(cont))
}

fn collect_mid_vars_for_hi(hi_var: &str, blk: &Block, guard: &LoopGuard, out: &mut BTreeSet<String>) {
    for s in &blk.stmts {
        match s {
            Stmt::Let { name, init, .. } => {
                if is_midpoint_of_hi(init, hi_var, guard) {
                    out.insert(name.clone());
                }
            }
            Stmt::If { then_blk, else_blk, .. } => {
                collect_mid_vars_for_hi(hi_var, then_blk, guard, out);
                if let Some(eb) = else_blk {
                    collect_mid_vars_for_hi(hi_var, eb, guard, out);
                }
                return;
            }
            Stmt::Expr { expr, .. } => {
                collect_mid_vars_in_expr(hi_var, expr, guard, out);
                return;
            }
            // After an assignment, `lo <= hi` from the loop condition may be false.
            Stmt::Assign { .. } | Stmt::While { .. } | Stmt::ForRange { .. } => return,
            _ => {}
        }
    }
    if let Some(tail) = &blk.tail {
        collect_mid_vars_in_expr(hi_var, tail, guard, out);
    }
}

fn collect_mid_vars_in_expr(hi_var: &str, expr: &Expr, guard: &LoopGuard, out: &mut BTreeSet<String>) {
    match &expr.kind {
        ExprKind::If { then_blk, else_blk, .. } => {
            collect_mid_vars_for_hi(hi_var, then_blk, guard, out);
            if let Some(eb) = else_blk {
                collect_mid_vars_for_hi(hi_var, eb, guard, out);
            }
        }
        ExprKind::Block(inner) => collect_mid_vars_for_hi(hi_var, inner, guard, out),
        _ => {}
    }
}

/// `lo + (hi - lo) / 2` with `lo <= hi` proven by `guard` (otherwise `hi - lo` wraps).
fn is_midpoint_of_hi(expr: &Expr, hi_var: &str, guard: &LoopGuard) -> bool {
    let ExprKind::Binary { op: BinOp::Add, lhs, rhs } = &expr.kind else {
        return false;
    };
    let ExprKind::Var(lo_v) = &lhs.kind else {
        return false;
    };
    if !guard.not_above.contains(lo_v) {
        return false;
    }
    let half_diff = match &rhs.kind {
        ExprKind::Binary { op: BinOp::Shr, lhs: diff, rhs: sh }
            if matches!(sh.kind, ExprKind::Int(1)) =>
        {
            diff
        }
        ExprKind::Binary { op: BinOp::Div, lhs: diff, rhs: d }
            if matches!(d.kind, ExprKind::Int(2)) =>
        {
            diff
        }
        _ => return false,
    };
    matches!(
        &half_diff.kind,
        ExprKind::Binary { op: BinOp::Sub, lhs: hi_e, rhs: lo_e }
            if matches!(&hi_e.kind, ExprKind::Var(h) if h == hi_var)
                && matches!(&lo_e.kind, ExprKind::Var(l) if l == lo_v)
    )
}

fn check_le_preserved_assigns(
    cx: &Checker<'_>,
    var: &str,
    sl: &str,
    blk: &Block,
    mid_vars: &BTreeSet<String>,
    env: &Env,
    guard: &mut LoopGuard,
) -> bool {
    for s in &blk.stmts {
        match s {
            Stmt::Assign { target: LValue::Var(name, _), value, .. } if name == var => {
                let known = cx.expr_strictly_lt_buf(value, env).as_deref() == Some(sl)
                    || match &value.kind {
                        ExprKind::Var(v) => v == var || mid_vars.contains(v),
                        ExprKind::Binary { op: BinOp::Sub, lhs, .. } => {
                            matches!(&lhs.kind, ExprKind::Var(v) if v == var)
                        }
                        _ => is_midpoint_of_hi(value, var, guard),
                    };
                if !guard.assign_hi(cx, var, value, env) || !known {
                    return false;
                }
            }
            Stmt::Assign { target: LValue::Var(name, _), .. } => {
                guard.not_above.remove(name);
            }
            Stmt::If { cond, then_blk, else_blk, .. } => {
                let mut then_guard = guard.clone();
                then_guard.learn(cx, var, cond, env);
                if !check_le_preserved_assigns(cx, var, sl, then_blk, mid_vars, env, &mut then_guard) {
                    return false;
                }
                if let Some(eb) = else_blk {
                    if !check_le_preserved_assigns(cx, var, sl, eb, mid_vars, env, &mut guard.clone()) {
                        return false;
                    }
                }
                *guard = LoopGuard::default();
            }
            Stmt::While { cond, body, .. } => {
                let mut inner = LoopGuard::from_cond(cx, var, cond, env);
                if !check_le_preserved_assigns(cx, var, sl, body, mid_vars, env, &mut inner) {
                    return false;
                }
                *guard = LoopGuard::default();
            }
            Stmt::ForRange { body, .. } | Stmt::Provide { body, .. } | Stmt::Scope { body, .. } => {
                if !check_le_preserved_assigns(cx, var, sl, body, mid_vars, env, &mut LoopGuard::default()) {
                    return false;
                }
                *guard = LoopGuard::default();
            }
            Stmt::Expr { expr, .. } => {
                if !check_le_preserved_in_expr(cx, var, sl, expr, mid_vars, env, guard) {
                    return false;
                }
                if !matches!(expr.kind, ExprKind::Call { .. } | ExprKind::MethodCall { .. }) {
                    *guard = LoopGuard::default();
                }
            }
            _ => {}
        }
    }
    if let Some(tail) = &blk.tail {
        if !check_le_preserved_in_expr(cx, var, sl, tail, mid_vars, env, guard) {
            return false;
        }
    }
    true
}

fn check_le_preserved_in_expr(
    cx: &Checker<'_>,
    var: &str,
    sl: &str,
    expr: &Expr,
    mid_vars: &BTreeSet<String>,
    env: &Env,
    guard: &LoopGuard,
) -> bool {
    match &expr.kind {
        ExprKind::If { cond, then_blk, else_blk } => {
            let mut then_guard = guard.clone();
            then_guard.learn(cx, var, cond, env);
            check_le_preserved_assigns(cx, var, sl, then_blk, mid_vars, env, &mut then_guard)
                && else_blk.as_ref().is_none_or(|eb| {
                    check_le_preserved_assigns(cx, var, sl, eb, mid_vars, env, &mut guard.clone())
                })
        }
        ExprKind::Block(inner) => {
            check_le_preserved_assigns(cx, var, sl, inner, mid_vars, env, &mut guard.clone())
        }
        ExprKind::Match { arms, .. } => arms
            .iter()
            .all(|a| check_le_preserved_in_expr(cx, var, sl, &a.body, mid_vars, env, guard)),
        _ => true,
    }
}

pub(crate) fn invalidate_buf_prefix(root: &str, env: &mut Env) {
    let prefix = format!("{root}.");
    let matches_path = |p: &str| p == root || p.starts_with(&prefix);
    env.nonempty_bufs.retain(|p| !matches_path(p));
    env.min_buf_len.retain(|p, _| !matches_path(p));
    env.sym_bounds
        .retain(|(sym, sl), _| !matches_path(sl) && !sym.mentions_var(root));
    env.sym_le_slice
        .retain(|(sym, sl)| !matches_path(sl) && !sym.mentions_var(root));
    env.sym_lt_var.retain(|(sym, _)| !sym.mentions_var(root));
    env.sym_le_var.retain(|(sym, _)| !sym.mentions_var(root));
    env.sym_upper_const.retain(|sym, _| !sym.mentions_var(root));
    env.nonzero_exprs.retain(|sym| !sym.mentions_var(root));
    for vi in env.vars.values_mut() {
        vi.slice_margin.retain(|p, _| !matches_path(p));
        vi.guard_span.retain(|p, _| !matches_path(p));
        vi.dynamic_guard_margin.retain(|p| !matches_path(p));
        if vi.le_slice.as_deref().is_some_and(matches_path) {
            vi.le_slice = None;
        }
        if vi.len_of.as_deref().is_some_and(matches_path) {
            vi.len_of = None;
        }
        if vi.minus_one_of.as_deref().is_some_and(matches_path) {
            vi.minus_one_of = None;
        }
    }
}

pub(crate) fn default_interval_for_ty(ty: &Ty) -> (u64, u64) {
    match ty {
        Ty::U8 => (0, 255),
        Ty::U16 => (0, 65535),
        Ty::U32 => (0, u32::MAX as u64),
        Ty::RefinedUsize { lo, hi } => (*lo, *hi),
        _ => (0, u64::MAX),
    }
}

pub(crate) fn invalidate_buf_bounds(path: &str, env: &mut Env) {
    let prefix = format!("{path}.");
    let matches_path = |k: &str| k == path || k.starts_with(&prefix);
    env.nonempty_bufs.retain(|k| !matches_path(k));
    env.min_buf_len.retain(|k, _| !matches_path(k));
    let mentions_path = |sym: &SymExpr| -> bool {
        if let Some((base, field)) = path.split_once('.') {
            sym.mentions_field(base, field)
        } else {
            sym.mentions_var(path)
        }
    };
    env.sym_bounds
        .retain(|(sym, sl), _| !matches_path(sl) && !mentions_path(sym));
    env.sym_le_slice
        .retain(|(sym, sl)| !matches_path(sl) && !mentions_path(sym));
    env.sym_lt_var.retain(|(sym, _)| !mentions_path(sym));
    env.sym_le_var.retain(|(sym, _)| !mentions_path(sym));
    env.sym_upper_const.retain(|sym, _| !mentions_path(sym));
    env.nonzero_exprs.retain(|sym| !mentions_path(sym));
    for vi in env.vars.values_mut() {
        vi.slice_margin.retain(|k, _| !matches_path(k));
        vi.guard_span.retain(|k, _| !matches_path(k));
        vi.dynamic_guard_margin.retain(|k| !matches_path(k));
        if vi.le_slice.as_deref().is_some_and(matches_path) {
            vi.le_slice = None;
        }
        if vi.len_of.as_deref().is_some_and(matches_path) {
            vi.len_of = None;
        }
        if vi.minus_one_of.as_deref().is_some_and(matches_path) {
            vi.minus_one_of = None;
        }
    }
}

pub(crate) fn expr_root_var(expr: &Expr) -> Option<String> {
    match &expr.kind {
        ExprKind::Var(n) => Some(n.clone()),
        ExprKind::Index { base, .. }
        | ExprKind::Field { base, .. }
        | ExprKind::Deref(base) => expr_root_var(base),
        _ => None,
    }
}

fn bounded_by_slice_len_unsigned(expr: &Expr) -> Option<String> {
    if let ExprKind::Call { callee, args, .. } = &expr.kind {
        if callee == "min" && args.len() == 2 {
            for a in args {
                if let ExprKind::Field { base, field } = &a.expr.kind {
                    if field == "len" {
                        if let ExprKind::Var(sl) = &base.kind {
                            return Some(sl.clone());
                        }
                    }
                }
            }
        }
    }
    None
}

pub(crate) fn expr_const_u64(expr: &Expr, env: &Env, target: TargetConfig) -> Option<u64> {
    match &expr.kind {
        ExprKind::Int(k) => u64::try_from(*k).ok(),
        ExprKind::Byte(b) => Some(*b as u64),
        ExprKind::Var(v) => env
            .vars
            .get(v)
            .and_then(|info| if info.interval.0 == info.interval.1 { Some(info.interval.0) } else { None }),
        ExprKind::Call { callee, args, .. } if args.is_empty() => match callee.as_str() {
            "u8xN::lanes" => Some(target.u8_lanes() as u64),
            "f32xN::lanes" => Some(target.f32_lanes() as u64),
            "f64xN::lanes" => Some(target.f64_lanes() as u64),
            _ => None,
        },
        ExprKind::MethodCall { receiver, method, args, .. } if args.is_empty() => {
            if matches!(&receiver.kind, ExprKind::Var(ns) if ns == "Target") && method == "simd_bits" {
                Some(target.simd_bits() as u64)
            } else {
                None
            }
        }
        ExprKind::Field { base, field } if field == "len" => match &base.kind {
            ExprKind::SliceRange { lo, hi, .. } => {
                let l = expr_const_u64(lo, env, target)?;
                let h = expr_const_u64(hi, env, target)?;
                h.checked_sub(l)
            }
            ExprKind::Var(v) => match env.vars.get(v).map(|vi| &vi.ty) {
                Some(Ty::Array(_, len)) => Some(*len as u64),
                _ => None,
            },
            _ => None,
        },
        ExprKind::Binary { op, lhs, rhs } => {
            let l = expr_const_u64(lhs, env, target)?;
            let r = expr_const_u64(rhs, env, target)?;
            let v = match op {
                BinOp::Add => l.checked_add(r),
                BinOp::Sub => l.checked_sub(r),
                BinOp::Mul => l.checked_mul(r),
                BinOp::Div if r > 0 => Some(l / r),
                _ => None,
            }?;
            // Conservative for typed variables: the operation wraps at the width of its type.
            let var_max = |e: &Expr| match &e.kind {
                ExprKind::Var(n) => env.vars.get(n).map_or(u64::MAX, |vi| int_ty_max(&vi.ty)),
                ExprKind::Byte(_) => u8::MAX as u64,
                ExprKind::Int(_) => u64::MAX,
                _ => i8::MAX as u64,
            };
            (v <= var_max(lhs).min(var_max(rhs)) || (l.max(r) == 0)).then_some(v)
        }
        _ => None,
    }
}
