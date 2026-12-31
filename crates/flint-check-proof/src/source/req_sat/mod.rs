//! Completely independent exact-`BigInt` 3-valued satisfiability checker for `requires`
//! preconditions inside the zero-dependency standalone `flint-check-proof` binary.
//!
//! Zero code shared with `flint-proof`. Uses exact arbitrary-precision `BigInt` throughout:
//! 1. `ReqSatVerdict::Unsat(reason)`: sound exact-`BigInt` DPLL(T), Gaussian elimination,
//!    GCD divisibility/cuts, Fourier-Motzkin, `Select` congruence, and `Forall` instantiation
//!    refuter proving `domain_axioms ∧ requires ⊢ False`.
//! 2. `ReqSatVerdict::Sat`: constructive exact-`BigInt` model finder (FM back-substitution,
//!    small-`Forall` unrolling, constant-array `Forall` evaluation, lazy `Select` congruence
//!    splitting, 1-round nonlinear pinning) verified by exact 3-valued evaluation on every
//!    domain axiom and `requires` clause.
//! 3. `ReqSatVerdict::Unknown(reason)`: neither UNSAT nor a concrete model confirmed -> caller
//!    MUST emit a clear warning.

mod eval;
mod lia;
mod model;
mod unsat;

use crate::{Atom, BigInt, BinOp, CmpOp, Formula, LinExpr, Term, simp_f};
use std::collections::{BTreeMap, BTreeSet};

const MAX_FM_CONSTRAINTS: usize = 384;
const MAX_FORALL_EVAL_SPAN: i128 = 128;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum ReqSatVerdict {
    Sat,
    Unsat(String),
    Unknown(String),
}

pub(super) fn check_requires_sat(
    domain_axioms: &[Formula],
    requires: &[Formula],
    arr_bounds: &BTreeMap<String, (BigInt, BigInt)>,
) -> ReqSatVerdict {
    if requires.is_empty() {
        return ReqSatVerdict::Sat;
    }

    // 1. Fast constructive SAT check FIRST: an exact verified BigInt model proves satisfiability
    //    (impossible to be UNSAT), avoiding expensive refutation on valid contracts!
    let mut all_hyps: Vec<Formula> = Vec::with_capacity(domain_axioms.len() + requires.len());
    for f in domain_axioms {
        all_hyps.push(simp_f(f));
    }
    for req in requires {
        all_hyps.push(simp_f(req));
    }
    if model::find_big_model(&all_hyps, arr_bounds) {
        return ReqSatVerdict::Sat;
    }

    // 2. Sound UNSAT check using exact BigInt LIA/Forall refutation.
    let mut unsat_hyps: Vec<Formula> = Vec::with_capacity(domain_axioms.len() + requires.len() + 4);
    for f in domain_axioms {
        unsat_hyps.push(simp_f(f));
    }
    for req in requires {
        let sr = simp_f(req);
        push_forall_boundary_consequences(&sr, &mut unsat_hyps);
        unsat_hyps.push(sr);
    }
    if unsat::refute_conjunction(&unsat_hyps, arr_bounds) {
        return ReqSatVerdict::Unsat(
            "contradiction proved independently by exact BigInt LIA/Forall refuter".to_string(),
        );
    }

    // 3. Undecided -> Unknown (must warn!).
    ReqSatVerdict::Unknown(diagnose_unknown(requires))
}

fn push_forall_boundary_consequences(f: &Formula, out: &mut Vec<Formula>) {
    match f {
        Formula::And(fs) => {
            for sub in fs {
                push_forall_boundary_consequences(sub, out);
            }
        }
        Formula::Forall { var, lo, hi, body } => {
            let nonempty = Formula::Cmp(CmpOp::Lt, lo.clone(), hi.clone());
            out.push(Formula::Implies(
                Box::new(nonempty.clone()),
                Box::new(body.subst(var, lo)),
            ));
            let last = Term::Bin(BinOp::Sub, Box::new(hi.clone()), Box::new(Term::Int(BigInt::one())));
            out.push(Formula::Implies(
                Box::new(nonempty),
                Box::new(body.subst(var, &last)),
            ));
        }
        _ => {}
    }
}

fn diagnose_unknown(requires: &[Formula]) -> String {
    let (mut has_forall, mut has_nl, mut has_uninterp) = (false, false, false);
    fn wt(t: &Term, fa: &mut bool, nl: &mut bool, ui: &mut bool) {
        match t {
            Term::Int(_) | Term::Var(_) | Term::Len(_) => {}
            Term::Select(_, i) => wt(i, fa, nl, ui),
            Term::Ite(c, tt, et) => {
                wf(c, fa, nl, ui);
                wt(tt, fa, nl, ui);
                wt(et, fa, nl, ui);
            }
            Term::RangeCount(_, n, l, h) => {
                wt(n, fa, nl, ui);
                wt(l, fa, nl, ui);
                wt(h, fa, nl, ui);
            }
            Term::RangeProd(_, l, h) => {
                *nl = true;
                wt(l, fa, nl, ui);
                wt(h, fa, nl, ui);
            }
            Term::Bin(op, a, b) => {
                match op {
                    BinOp::Mul => {
                        if !matches!(a.as_ref(), Term::Int(_)) && !matches!(b.as_ref(), Term::Int(_)) {
                            *nl = true;
                        }
                    }
                    BinOp::Div | BinOp::Mod => {
                        if !matches!(b.as_ref(), Term::Int(v) if v.is_pos()) {
                            *nl = true;
                        }
                    }
                    BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr => {
                        *nl = true;
                    }
                    BinOp::Add | BinOp::Sub => {}
                }
                wt(a, fa, nl, ui);
                wt(b, fa, nl, ui);
            }
            Term::Uninterp(_, args) => {
                *ui = true;
                for a in args {
                    wt(a, fa, nl, ui);
                }
            }
        }
    }
    fn wf(f: &Formula, fa: &mut bool, nl: &mut bool, ui: &mut bool) {
        match f {
            Formula::True | Formula::False => {}
            Formula::Cmp(_, a, b) => {
                wt(a, fa, nl, ui);
                wt(b, fa, nl, ui);
            }
            Formula::Not(x) => wf(x, fa, nl, ui),
            Formula::And(fs) | Formula::Or(fs) => {
                for x in fs {
                    wf(x, fa, nl, ui);
                }
            }
            Formula::Implies(a, b) => {
                wf(a, fa, nl, ui);
                wf(b, fa, nl, ui);
            }
            Formula::Forall { lo, hi, body, .. } | Formula::Exists { lo, hi, body, .. } => {
                *fa = true;
                wt(lo, fa, nl, ui);
                wt(hi, fa, nl, ui);
                wf(body, fa, nl, ui);
            }
        }
    }
    for r in requires {
        wf(r, &mut has_forall, &mut has_nl, &mut has_uninterp);
    }
    let mut parts = Vec::new();
    if has_forall {
        parts.push("universal quantifier (`forall`)");
    }
    if has_nl {
        parts.push("nonlinear arithmetic");
    }
    if has_uninterp {
        parts.push("uninterpreted function calls");
    }
    if parts.is_empty() {
        "independent checker could not confirm a satisfying assignment".to_string()
    } else {
        format!(
            "preconditions contain {} and no concrete satisfying model was confirmed",
            parts.join(" / ")
        )
    }
}

// ─── Exact BigInt Arithmetic Helpers ─────────────────────────────────────────────────

fn big_abs(x: &BigInt) -> BigInt {
    if x.is_neg() { x.neg_val() } else { x.clone() }
}

fn big_gcd(a: &BigInt, b: &BigInt) -> BigInt {
    let mut x = big_abs(a);
    let mut y = big_abs(b);
    while !y.is_zero() {
        let (_, r) = x.div_rem_pos(&y);
        x = y;
        y = r;
    }
    x
}

fn big_lcm(a: &BigInt, b: &BigInt) -> BigInt {
    if a.is_zero() || b.is_zero() {
        return BigInt::zero();
    }
    let g = big_gcd(a, b);
    let (q, _) = big_abs(a).div_rem_pos(&g);
    q.mul(&big_abs(b))
}

fn lin_subst_atom(e: &LinExpr, target: &Atom, repl: &LinExpr) -> LinExpr {
    let Some(c) = e.coeffs.get(target).cloned() else {
        return e.clone();
    };
    let mut base = e.clone();
    base.coeffs.remove(target);
    base.add(&repl.scale(&c))
}

fn normalize_le_big(l: &LinExpr) -> Result<Option<LinExpr>, ()> {
    if l.coeffs.is_empty() {
        return if l.constant.is_pos() { Err(()) } else { Ok(None) };
    }
    let mut g = BigInt::zero();
    for c in l.coeffs.values() {
        g = big_gcd(&g, c);
    }
    if g <= BigInt::one() {
        return Ok(Some(l.clone()));
    }
    let mut coeffs = Vec::with_capacity(l.coeffs.len());
    for (a, c) in &l.coeffs {
        let (q, _) = c.div_rem_pos(&g);
        coeffs.push((a.clone(), q));
    }
    Ok(Some(LinExpr {
        coeffs: crate::logic::VecMap::from_sorted(coeffs),
        constant: l.constant.div_ceil_pos(&g),
    }))
}

fn collect_atoms_in_lin(e: &LinExpr, out: &mut BTreeSet<Atom>) {
    for a in e.coeffs.keys() {
        if out.insert(a.clone()) {
            match a {
                Atom::Select { idx, .. } => collect_atoms_in_lin(idx, out),
                Atom::DivConst { num, .. } | Atom::ModConst { num, .. } => collect_atoms_in_lin(num, out),
                Atom::DivVar { num, denom } | Atom::ModVar { num, denom } => {
                    collect_atoms_in_lin(num, out);
                    collect_atoms_in_lin(denom, out);
                }
                Atom::MulVar { lhs, rhs }
                | Atom::BitAnd { lhs, rhs }
                | Atom::BitOr { lhs, rhs }
                | Atom::BitXor { lhs, rhs } => {
                    collect_atoms_in_lin(lhs, out);
                    collect_atoms_in_lin(rhs, out);
                }
                Atom::Shl { lhs, shift } | Atom::Shr { lhs, shift } => {
                    collect_atoms_in_lin(lhs, out);
                    collect_atoms_in_lin(shift, out);
                }
                Atom::RangeCount { needle, lo, hi, .. } => {
                    collect_atoms_in_lin(needle, out);
                    collect_atoms_in_lin(lo, out);
                    collect_atoms_in_lin(hi, out);
                }
                Atom::RangeProd { lo, hi, .. } => {
                    collect_atoms_in_lin(lo, out);
                    collect_atoms_in_lin(hi, out);
                }
                Atom::Ite { then_l, else_l, .. } => {
                    collect_atoms_in_lin(then_l, out);
                    collect_atoms_in_lin(else_l, out);
                }
                Atom::Uninterp { args, .. } => {
                    for x in args {
                        collect_atoms_in_lin(x, out);
                    }
                }
                Atom::Var(_) | Atom::Len(_) => {}
            }
        }
    }
}

