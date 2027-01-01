//! Proof-trace-emitting mirror of `omega::prove_with_bounds`.
//!
//! Runs ONLY when `--emit-proof-trace` / `VerifyOptions::emit_trace` is enabled so normal builds
//! incur zero trace allocation overhead. Every proof step, theory axiom, `forall` instantiation,
//! case split, and LIA refutation (`farkas` / `eq_gcd` / `cut_step` / `int_split`) is recorded
//! in an exact, self-contained `GoalProof` checked independently by `flint-check-proof`.


mod bitwise;
mod mul;
mod query;
mod refute;
mod theory;

use crate::bigint::BigInt;
use crate::logic::{Formula, Term};
use crate::omega::{
    collect_seed_selects, formula_contains_positive_exists, simplify_formula_basic, LinExpr,
    ProofCert,
};
use crate::trace::GoalProof;
use refute::refute_rec;
use std::collections::{BTreeMap, BTreeSet};

pub(super) const MAX_BRANCHES: usize = 512;
pub(super) const MAX_UNFOLD_K: i128 = 32;
pub(super) const MAX_FORALL_INSTS: usize = 32;

pub(super) struct TraceState<'a> {
    pub(super) branches_closed: usize,
    pub(super) unfolded_steps: usize,
    pub(super) forall_insts: usize,
    pub(super) skolem_counter: usize,
    pub(super) order_splits: usize,
    pub(super) used_vars: BTreeSet<String>,
    pub(super) arr_bounds: &'a BTreeMap<String, (BigInt, BigInt)>,
}

impl<'a> TraceState<'a> {
    pub(super) fn fresh_skolem(&mut self, base: &str) -> String {
        loop {
            self.skolem_counter += 1;
            let cand = format!("{base}__sk_{}", self.skolem_counter);
            if self.used_vars.insert(cand.clone()) {
                return cand;
            }
        }
    }
}

pub(crate) fn prove_with_bounds_and_witnesses_traced(
    hyps: &[Formula],
    goal: &Formula,
    witnesses: &[Term],
    arr_bounds: &BTreeMap<String, (BigInt, BigInt)>,
) -> Result<(ProofCert, GoalProof), String> {
    let mut used_vars = BTreeSet::new();
    for h in hyps {
        h.collect_all_vars(&mut used_vars);
    }
    goal.collect_all_vars(&mut used_vars);
    for w in witnesses {
        w.collect_vars(&mut used_vars);
    }
    let mut state = TraceState {
        branches_closed: 0,
        unfolded_steps: 0,
        forall_insts: 0,
        skolem_counter: 0,
        order_splits: 0,
        used_vars,
        arr_bounds,
    };
    let base_hyps: Vec<Formula> = hyps.iter().map(simplify_formula_basic).collect();
    let goal_s = simplify_formula_basic(goal);
    let tree = if witnesses.is_empty() {
        prove_goal_rec(&base_hyps, &goal_s, &mut state)?
    } else {
        let mut w_idx = 0usize;
        let t = prove_goal_with_witnesses_rec(&base_hyps, &goal_s, witnesses, &mut w_idx, &mut state)?;
        if w_idx != witnesses.len() {
            return Err(format!(
                "`witness` requires an `exists` goal ({} witness(es) provided, {} matched)",
                witnesses.len(),
                w_idx
            ));
        }
        t
    };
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
    Ok((
        ProofCert {
            method: parts.join(" + "),
            branches_closed: state.branches_closed,
            unfolded_steps: state.unfolded_steps,
            forall_insts: state.forall_insts,
        },
        tree,
    ))
}

fn prove_goal_with_witnesses_rec(
    hyps: &[Formula],
    goal: &Formula,
    witnesses: &[Term],
    w_idx: &mut usize,
    state: &mut TraceState<'_>,
) -> Result<GoalProof, String> {
    if *w_idx >= witnesses.len() {
        return prove_goal_rec(hyps, goal, state);
    }
    match goal {
        Formula::True => {
            state.branches_closed += 1;
            Ok(GoalProof::TrueLeaf)
        }
        Formula::And(fs) => {
            let arr_bounds = state.arr_bounds;
            let base_used = &state.used_vars;
            let base_sk = state.skolem_counter;
            let mut subs = Vec::with_capacity(fs.len());
            for sub in fs {
                let mut sub_state = TraceState {
                    branches_closed: 0,
                    unfolded_steps: 0,
                    forall_insts: 0,
                    skolem_counter: base_sk,
                    order_splits: 0,
                    used_vars: base_used.clone(),
                    arr_bounds,
                };
                let gp = if *w_idx < witnesses.len() && formula_contains_positive_exists(sub) {
                    prove_goal_with_witnesses_rec(hyps, sub, witnesses, w_idx, &mut sub_state)?
                } else {
                    prove_goal_rec(hyps, sub, &mut sub_state)?
                };
                state.branches_closed += sub_state.branches_closed;
                state.unfolded_steps += sub_state.unfolded_steps;
                state.forall_insts += sub_state.forall_insts;
                subs.push(gp);
            }
            Ok(GoalProof::SplitAnd(subs))
        }
        Formula::Implies(a, b) => {
            let mut next = hyps.to_vec();
            next.push(simplify_formula_basic(a));
            let sub = prove_goal_with_witnesses_rec(&next, b, witnesses, w_idx, state)?;
            Ok(GoalProof::IntroImp(Box::new(sub)))
        }
        Formula::Forall { var, lo, hi, body } => {
            let sk = state.fresh_skolem(var);
            let sk_t = Term::var(&sk);
            let mut next = hyps.to_vec();
            next.push(Formula::Le(lo.clone(), sk_t.clone()));
            next.push(Formula::Lt(sk_t.clone(), hi.clone()));
            let body_sk = simplify_formula_basic(&body.subst(var, &sk_t));
            let sub = prove_goal_with_witnesses_rec(&next, &body_sk, witnesses, w_idx, state)?;
            Ok(GoalProof::IntroForall { sk, sub: Box::new(sub) })
        }
        Formula::Exists { var, lo, hi, body } => {
            let w = &witnesses[*w_idx];
            *w_idx += 1;
            let sub_goal = Formula::and(vec![
                simplify_formula_basic(&Formula::Le(lo.clone(), w.clone())),
                simplify_formula_basic(&Formula::Lt(w.clone(), hi.clone())),
                simplify_formula_basic(&body.subst(var, w)),
            ]);
            let sub = prove_goal_with_witnesses_rec(hyps, &sub_goal, witnesses, w_idx, state)?;
            Ok(GoalProof::IntroExists { witness: w.clone(), sub: Box::new(sub) })
        }
        other => prove_goal_rec(hyps, other, state),
    }
}

fn prove_goal_rec(
    hyps: &[Formula],
    goal: &Formula,
    state: &mut TraceState<'_>,
) -> Result<GoalProof, String> {
    if crate::omega::hyps_contain_formula(hyps, goal) {
        state.branches_closed += 1;
        return Ok(GoalProof::Assumed);
    }
    match goal {
        Formula::True => {
            state.branches_closed += 1;
            Ok(GoalProof::TrueLeaf)
        }
        Formula::And(fs) => {
            // Every conjunct is checked independently under the same `(hyps, base_used)` by
            // `flint-check-proof`'s `split_and` rule. Initialize each conjunct from the identical
            // `(base_sk, base_used.clone())` in BOTH serial and parallel paths so emitted Skolem
            // names (`*__sk_N`) and proof traces are 100% deterministic regardless of worker count
            // or thread scheduling.
            let arr_bounds = state.arr_bounds;
            let base_used = &state.used_vars;
            let base_sk = state.skolem_counter;
            let extra = if fs.len() >= 2 {
                crate::ActiveWorkerGuard::try_claim_idle(fs.len() - 1)
            } else {
                crate::ActiveWorkerGuard::new(0)
            };
            if extra.count() == 0 {
                let mut subs = Vec::with_capacity(fs.len());
                for sub in fs {
                    let mut sub_state = TraceState {
                        branches_closed: 0,
                        unfolded_steps: 0,
                        forall_insts: 0,
                        skolem_counter: base_sk,
                        order_splits: 0,
                        used_vars: base_used.clone(),
                        arr_bounds,
                    };
                    subs.push(prove_goal_rec(hyps, sub, &mut sub_state)?);
                    state.branches_closed += sub_state.branches_closed;
                    state.unfolded_steps += sub_state.unfolded_steps;
                    state.forall_insts += sub_state.forall_insts;
                }
                return Ok(GoalProof::SplitAnd(subs));
            }
            let n_workers = 1 + extra.count();
            let next_i = std::sync::atomic::AtomicUsize::new(0);
            let failed = std::sync::atomic::AtomicBool::new(false);
            let first_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
            let out_subs: std::sync::Mutex<Vec<(usize, GoalProof)>> =
                std::sync::Mutex::new(Vec::with_capacity(fs.len()));
            let total_br = std::sync::atomic::AtomicUsize::new(0);
            let total_unf = std::sync::atomic::AtomicUsize::new(0);
            let total_fi = std::sync::atomic::AtomicUsize::new(0);
            std::thread::scope(|s| {
                for _ in 0..n_workers {
                    let next_ref = &next_i;
                    let fail_ref = &failed;
                    let err_ref = &first_err;
                    let out_ref = &out_subs;
                    let br_ref = &total_br;
                    let unf_ref = &total_unf;
                    let fi_ref = &total_fi;
                    s.spawn(move || {
                        let mut local = Vec::new();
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
                            let mut sub_state = TraceState {
                                branches_closed: 0,
                                unfolded_steps: 0,
                                forall_insts: 0,
                                skolem_counter: base_sk,
                                order_splits: 0,
                                used_vars: base_used.clone(),
                                arr_bounds,
                            };
                            match prove_goal_rec(hyps, &fs[i], &mut sub_state) {
                                Ok(gp) => {
                                    local_br += sub_state.branches_closed;
                                    local_unf += sub_state.unfolded_steps;
                                    local_fi += sub_state.forall_insts;
                                    local.push((i, gp));
                                }
                                Err(e) => {
                                    fail_ref.store(true, std::sync::atomic::Ordering::Relaxed);
                                    let mut g = err_ref.lock().unwrap();
                                    if g.is_none() {
                                        *g = Some(e);
                                    }
                                    break;
                                }
                            }
                        }
                        out_ref.lock().unwrap().extend(local);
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
            let mut pairs = out_subs.into_inner().unwrap();
            pairs.sort_by_key(|(i, _)| *i);
            let subs: Vec<GoalProof> = pairs.into_iter().map(|(_, gp)| gp).collect();
            state.branches_closed += total_br.load(std::sync::atomic::Ordering::Relaxed);
            state.unfolded_steps += total_unf.load(std::sync::atomic::Ordering::Relaxed);
            state.forall_insts += total_fi.load(std::sync::atomic::Ordering::Relaxed);
            Ok(GoalProof::SplitAnd(subs))
        }
        Formula::Implies(a, b) => {
            let mut next = hyps.to_vec();
            next.push(simplify_formula_basic(a));
            let sub = prove_goal_rec(&next, b, state)?;
            Ok(GoalProof::IntroImp(Box::new(sub)))
        }
        Formula::Forall { var, lo, hi, body } => {
            let sk = state.fresh_skolem(var);
            let sk_t = Term::var(&sk);
            let mut next = hyps.to_vec();
            next.push(Formula::Le(lo.clone(), sk_t.clone()));
            next.push(Formula::Lt(sk_t.clone(), hi.clone()));
            let body_sk = simplify_formula_basic(&body.subst(var, &sk_t));
            let sub = prove_goal_rec(&next, &body_sk, state)?;
            Ok(GoalProof::IntroForall { sk, sub: Box::new(sub) })
        }
        other => {
            let mut conj = hyps.to_vec();
            conj.push(simplify_formula_basic(&Formula::not(other.clone())));
            let root = Formula::and(conj.clone());
            let mut seed_selects: Vec<(String, LinExpr)> = Vec::new();
            collect_seed_selects(&root, &mut seed_selects);
            let mut budget = MAX_BRANCHES;
            let tree = refute_rec(
                &conj,
                &BTreeSet::new(),
                &seed_selects,
                state,
                &mut budget,
            )?;
            Ok(GoalProof::Refute(Box::new(tree)))
        }
    }
}
