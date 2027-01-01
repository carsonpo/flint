//! Non-circular `omega` (Linear Integer Arithmetic via Gaussian elimination + GCD cuts +
//! Fourier-Motzkin elimination) + `simp` (algebraic linear normalization + inductive 1-step
//! `RangeCount` unfolding).
//!
//! Soundness invariant: `prove(hyps, goal)` returns `Ok(cert)` ONLY when EVERY disjunctive
//! branch of `hyps ∧ ¬goal` derives an explicit arithmetic contradiction (`0 + c <= 0` with `c > 0`).
//! No hardcoded loop shapes or circular SIMD axioms exist in this solver.

mod bitwise;
mod bounds;
mod congruence;
mod farkas;
mod forall;
mod lia;
mod lin;
mod nonlinear;
mod poly;
mod refute;
mod theory;
#[cfg(test)]
mod tests;

pub(crate) use self::bounds::{
    build_atom_const_bounds, eval_atomic_under_reduced, eval_formula_fast_under_bounds,
    eval_lin_interval, find_explicit_bounds, find_explicit_upper_bound, match_pow2_multiple,
    mul_interval_corners,
};
pub(crate) use self::forall::{
    collect_forall_candidates, collect_primary_forall_candidates, collect_seed_selects,
    is_atomic_conjunction, is_inst_directly_refuting, is_inst_trivially_satisfied,
    is_pure_skolem_lin,
};
pub(crate) use self::lia::{
    lia_unsat, lia_unsat_dense, reduce_eqs_once, DenseRow, FastBuild, FastMap, FastSet, ReducedLia,
};
pub(crate) use self::lin::{
    apply_lin_subst, atom_to_term, canonicalize_atom_cond, collect_atoms_in_lin, lin_to_term,
    mul_lin_expr, simplify_formula_basic, term_to_lin, Atom, LinExpr, SortedVecMap,
};
pub(crate) use self::congruence::uninterp_rounds;
pub(crate) use self::nonlinear::{has_products, open_divisions, order_to_split, plan_products, Product};
pub(crate) use self::poly::{atom_to_poly, find_exact_quotient, poly_to_canon_term, term_to_poly};

use self::refute::refute_formula;
use crate::bigint::BigInt;
use crate::logic::{Formula, Term};
use std::collections::{BTreeMap, BTreeSet};

const MAX_BRANCHES: usize = 512;

/// Each split on the order of two factors makes three cases.
pub(crate) const MAX_ORDER_SPLITS: usize = 24;

/// The equalities and the inequalities of a list of `(is_equality, fact)`.
pub(crate) fn split_eq_le(facts: &[(bool, LinExpr)]) -> (Vec<LinExpr>, Vec<LinExpr>) {
    let part = |eq: bool| facts.iter().filter(|(e, _)| *e == eq).map(|(_, l)| l.clone()).collect();
    (part(true), part(false))
}

#[derive(Debug, Clone)]
pub struct ProofCert {
    pub method: String,
    pub branches_closed: usize,
    pub unfolded_steps: usize,
    pub forall_insts: usize,
}

/// Attempt to prove `hyps ⊢ goal` by refuting `hyps ∧ ¬goal`.
pub fn prove(hyps: &[Formula], goal: &Formula) -> Result<ProofCert, String> {
    prove_with_bounds(hyps, goal, &BTreeMap::new())
}

/// Attempt to prove `hyps ⊢ goal` with element-range domain axioms for named slices/arrays
/// (e.g. `u8` slices have `0 <= arr[i] <= 255`).
pub fn prove_with_bounds(
    hyps: &[Formula],
    goal: &Formula,
    arr_bounds: &BTreeMap<String, (BigInt, BigInt)>,
) -> Result<ProofCert, String> {
    prove_with_bounds_and_witnesses_budget(hyps, goal, &[], arr_bounds, MAX_BRANCHES)
}

/// Same as `prove_with_bounds` with an explicit branch search budget.
pub fn prove_with_bounds_budget(
    hyps: &[Formula],
    goal: &Formula,
    arr_bounds: &BTreeMap<String, (BigInt, BigInt)>,
    max_branches: usize,
) -> Result<ProofCert, String> {
    prove_with_bounds_and_witnesses_budget(hyps, goal, &[], arr_bounds, max_branches)
}

/// Attempt to prove `hyps ⊢ goal` using explicit witness terms for existential subgoals.
pub fn prove_with_bounds_and_witnesses(
    hyps: &[Formula],
    goal: &Formula,
    witnesses: &[Term],
    arr_bounds: &BTreeMap<String, (BigInt, BigInt)>,
) -> Result<ProofCert, String> {
    prove_with_bounds_and_witnesses_budget(hyps, goal, witnesses, arr_bounds, MAX_BRANCHES)
}

fn prove_with_bounds_and_witnesses_budget(
    hyps: &[Formula],
    goal: &Formula,
    witnesses: &[Term],
    arr_bounds: &BTreeMap<String, (BigInt, BigInt)>,
    max_branches: usize,
) -> Result<ProofCert, String> {
    let mut used_vars = BTreeSet::new();
    for h in hyps {
        h.collect_all_vars(&mut used_vars);
    }
    goal.collect_all_vars(&mut used_vars);
    for w in witnesses {
        w.collect_vars(&mut used_vars);
    }
    let mut state = ProveState {
        branches_closed: 0,
        unfolded_steps: 0,
        forall_insts: 0,
        skolem_counter: 0,
        order_splits: 0,
        max_branches,
        used_vars,
        arr_bounds,
    };

    let base_hyps: Vec<Formula> = hyps.iter().map(simplify_formula_basic).collect();
    let goal_s = simplify_formula_basic(goal);
    if witnesses.is_empty() {
        prove_goal_rec(&base_hyps, &goal_s, &mut state)?;
    } else {
        let mut w_idx = 0usize;
        prove_goal_with_witnesses_rec(&base_hyps, &goal_s, witnesses, &mut w_idx, &mut state)?;
        if w_idx != witnesses.len() {
            return Err(format!(
                "`witness` requires an `exists` goal ({} witness(es) provided, {} matched)",
                witnesses.len(),
                w_idx
            ));
        }
    }

    let mut parts = Vec::new();
    if state.unfolded_steps > 0 {
        parts.push(format!("simp(RangeCount unfold x{})", state.unfolded_steps));
    }
    if state.forall_insts > 0 {
        parts.push(format!("forall(inst x{})", state.forall_insts));
    }
    if !witnesses.is_empty() {
        parts.push(format!("exists(witness x{})", witnesses.len()));
    }
    parts.push(format!("omega(LIA, {} branch(es))", state.branches_closed));
    Ok(ProofCert {
        method: parts.join(" + "),
        branches_closed: state.branches_closed,
        unfolded_steps: state.unfolded_steps,
        forall_insts: state.forall_insts,
    })
}

pub(crate) fn formula_contains_positive_exists(f: &Formula) -> bool {
    match f {
        Formula::Exists { .. } => true,
        Formula::And(fs) => fs.iter().any(formula_contains_positive_exists),
        Formula::Implies(_, b) => formula_contains_positive_exists(b),
        Formula::Forall { body, .. } => formula_contains_positive_exists(body),
        _ => false,
    }
}

struct ProveState<'a> {
    branches_closed: usize,
    unfolded_steps: usize,
    forall_insts: usize,
    skolem_counter: usize,
    order_splits: usize,
    max_branches: usize,
    used_vars: BTreeSet<String>,
    arr_bounds: &'a BTreeMap<String, (BigInt, BigInt)>,
}

impl<'a> ProveState<'a> {
    fn fresh_skolem(&mut self, base: &str) -> String {
        loop {
            self.skolem_counter += 1;
            let cand = format!("{base}__sk_{}", self.skolem_counter);
            if self.used_vars.insert(cand.clone()) {
                return cand;
            }
        }
    }
}

fn prove_goal_with_witnesses_rec(
    hyps: &[Formula],
    goal: &Formula,
    witnesses: &[Term],
    w_idx: &mut usize,
    state: &mut ProveState<'_>,
) -> Result<(), String> {
    if *w_idx >= witnesses.len() {
        return prove_goal_rec(hyps, goal, state);
    }
    match goal {
        Formula::True => {
            state.branches_closed += 1;
            Ok(())
        }
        Formula::And(fs) => {
            let max_br = state.max_branches;
            let arr_bounds = state.arr_bounds;
            let base_used = &state.used_vars;
            let base_sk = state.skolem_counter;
            for sub in fs {
                let mut sub_state = ProveState {
                    branches_closed: 0,
                    unfolded_steps: 0,
                    forall_insts: 0,
                    skolem_counter: base_sk,
                    order_splits: 0,
                    max_branches: max_br,
                    used_vars: base_used.clone(),
                    arr_bounds,
                };
                if *w_idx < witnesses.len() && formula_contains_positive_exists(sub) {
                    prove_goal_with_witnesses_rec(hyps, sub, witnesses, w_idx, &mut sub_state)?;
                } else {
                    prove_goal_rec(hyps, sub, &mut sub_state)?;
                }
                state.branches_closed += sub_state.branches_closed;
                state.unfolded_steps += sub_state.unfolded_steps;
                state.forall_insts += sub_state.forall_insts;
            }
            Ok(())
        }
        Formula::Implies(a, b) => {
            let mut next = hyps.to_vec();
            next.push(simplify_formula_basic(a));
            prove_goal_with_witnesses_rec(&next, b, witnesses, w_idx, state)
        }
        Formula::Forall { var, lo, hi, body } => {
            let sk = state.fresh_skolem(var);
            let sk_t = Term::var(&sk);
            let mut next = hyps.to_vec();
            next.push(Formula::Le(lo.clone(), sk_t.clone()));
            next.push(Formula::Lt(sk_t.clone(), hi.clone()));
            let body_sk = simplify_formula_basic(&body.subst(var, &sk_t));
            prove_goal_with_witnesses_rec(&next, &body_sk, witnesses, w_idx, state)
        }
        Formula::Exists { var, lo, hi, body } => {
            let w = &witnesses[*w_idx];
            *w_idx += 1;
            let sub_goal = Formula::and(vec![
                simplify_formula_basic(&Formula::Le(lo.clone(), w.clone())),
                simplify_formula_basic(&Formula::Lt(w.clone(), hi.clone())),
                simplify_formula_basic(&body.subst(var, w)),
            ]);
            prove_goal_with_witnesses_rec(hyps, &sub_goal, witnesses, w_idx, state)
        }
        other => prove_goal_rec(hyps, other, state),
    }
}

fn formula_contains_conjunct(f: &Formula, target: &Formula) -> bool {
    if f == target {
        return true;
    }
    if let Formula::And(fs) = f {
        return fs.iter().any(|sub| formula_contains_conjunct(sub, target));
    }
    false
}

pub(crate) fn hyps_contain_formula(hyps: &[Formula], target: &Formula) -> bool {
    hyps.iter().any(|h| formula_contains_conjunct(h, target))
}

fn prove_goal_rec(hyps: &[Formula], goal: &Formula, state: &mut ProveState<'_>) -> Result<(), String> {
    if hyps_contain_formula(hyps, goal) {
        state.branches_closed += 1;
        return Ok(());
    }
    match goal {
        Formula::True => {
            state.branches_closed += 1;
            Ok(())
        }
        Formula::And(fs) => {
            // Dynamically parallelize multi-arm conjunctive goals across idle cores
            // (e.g. multi-clause `ensures` or disjoint `if/else if` return arms) without oversubscribing.
            // Initialize every conjunct identically from `(base_sk, base_used.clone())` in both
            // serial and parallel paths so Skolem names and diagnostics are 100% deterministic.
            let max_br = state.max_branches;
            let arr_bounds = state.arr_bounds;
            let base_used = &state.used_vars;
            let base_sk = state.skolem_counter;
            let extra = if fs.len() >= 2 && state.max_branches >= 64 {
                crate::ActiveWorkerGuard::try_claim_idle(fs.len() - 1)
            } else {
                crate::ActiveWorkerGuard::new(0)
            };
            if extra.count() == 0 {
                for sub in fs {
                    let mut sub_state = ProveState {
                        branches_closed: 0,
                        unfolded_steps: 0,
                        forall_insts: 0,
                        skolem_counter: base_sk,
                        order_splits: 0,
                        max_branches: max_br,
                        used_vars: base_used.clone(),
                        arr_bounds,
                    };
                    prove_goal_rec(hyps, sub, &mut sub_state)?;
                    state.branches_closed += sub_state.branches_closed;
                    state.unfolded_steps += sub_state.unfolded_steps;
                    state.forall_insts += sub_state.forall_insts;
                }
                return Ok(());
            }
            let n_workers = 1 + extra.count();
            let next_i = std::sync::atomic::AtomicUsize::new(0);
            let failed = std::sync::atomic::AtomicBool::new(false);
            let first_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
            let total_br = std::sync::atomic::AtomicUsize::new(0);
            let total_unf = std::sync::atomic::AtomicUsize::new(0);
            let total_fi = std::sync::atomic::AtomicUsize::new(0);
            std::thread::scope(|s| {
                for _ in 0..n_workers {
                    let next_ref = &next_i;
                    let fail_ref = &failed;
                    let err_ref = &first_err;
                    let br_ref = &total_br;
                    let unf_ref = &total_unf;
                    let fi_ref = &total_fi;
                    s.spawn(move || {
                        let mut local_br = 0usize;
                        let mut local_unf = 0usize;
                        let mut local_fi = 0usize;
                        loop {
                            if fail_ref.load(std::sync::atomic::Ordering::Relaxed) {
                                break;
                            }
                            let i = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if i >= fs.len() {
                                break;
                            }
                            let mut sub_state = ProveState {
                                branches_closed: 0,
                                unfolded_steps: 0,
                                forall_insts: 0,
                                skolem_counter: base_sk,
                                order_splits: 0,
                                max_branches: max_br,
                                used_vars: base_used.clone(),
                                arr_bounds,
                            };
                            if let Err(e) = prove_goal_rec(hyps, &fs[i], &mut sub_state) {
                                fail_ref.store(true, std::sync::atomic::Ordering::Relaxed);
                                let mut g = err_ref.lock().unwrap();
                                if g.is_none() {
                                    *g = Some(e);
                                }
                                break;
                            }
                            local_br += sub_state.branches_closed;
                            local_unf += sub_state.unfolded_steps;
                            local_fi += sub_state.forall_insts;
                        }
                        br_ref.fetch_add(local_br, std::sync::atomic::Ordering::Relaxed);
                        unf_ref.fetch_add(local_unf, std::sync::atomic::Ordering::Relaxed);
                        fi_ref.fetch_add(local_fi, std::sync::atomic::Ordering::Relaxed);
                    });
                }
            });
            drop(extra);
            if let Some(e) = first_err.into_inner().unwrap() {
                return Err(e);
            }
            state.branches_closed += total_br.load(std::sync::atomic::Ordering::Relaxed);
            state.unfolded_steps += total_unf.load(std::sync::atomic::Ordering::Relaxed);
            state.forall_insts += total_fi.load(std::sync::atomic::Ordering::Relaxed);
            Ok(())
        }
        Formula::Implies(a, b) => {
            let mut next = hyps.to_vec();
            next.push(simplify_formula_basic(a));
            prove_goal_rec(&next, b, state)
        }
        Formula::Forall { var, lo, hi, body } => {
            // Sound universal introduction (Skolemization):
            // `H ⊢ ∀ var ∈ [lo, hi). body`  <==>  `H, lo <= sk, sk < hi ⊢ body[var := sk]`
            let sk = state.fresh_skolem(var);
            let sk_t = Term::var(&sk);
            let mut next = hyps.to_vec();
            next.push(Formula::Le(lo.clone(), sk_t.clone()));
            next.push(Formula::Lt(sk_t.clone(), hi.clone()));
            let body_sk = simplify_formula_basic(&body.subst(var, &sk_t));
            prove_goal_rec(&next, &body_sk, state)
        }
        other => {
            let mut conj = hyps.to_vec();
            conj.push(simplify_formula_basic(&Formula::not(other.clone())));
            let root = Formula::and(conj);
            let mut budget = state.max_branches;
            refute_formula(&root, state, &mut budget)
        }
    }
}
