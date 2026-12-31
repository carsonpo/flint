//! Independent 3-valued satisfiability checker for `requires` preconditions in `flint-proof`.
//!
//! Given `domain_axioms`, `requires`, and `arr_bounds`, returns:
//! - `ReqSatResult::Unsat(reason)` ONLY when `domain_axioms ∧ requires ⊢ False` is soundly proved.
//! - `ReqSatResult::Sat` ONLY when an explicit concrete integer/array model `M` is constructed
//!   and verified by exact evaluation (`eval(M, domain_axioms ∧ requires) == Some(true)`).
//! - `ReqSatResult::Unknown(reason)` when neither UNSAT nor a satisfying model can be confirmed
//!   (callers MUST emit a warning, never silence).

mod eval;
mod lia;
mod model;
mod unsat;

#[cfg(test)]
mod tests;

use crate::bigint::BigInt;
use crate::logic::Formula;
use crate::omega::simplify_formula_basic;
use std::collections::BTreeMap;

const MAX_FORALL_EVAL_SPAN: i128 = 128;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReqSatResult {
    /// Confirmed satisfiable via an explicit concrete model verified by exact evaluation.
    Sat,
    /// Provably contradictory (`domain_axioms ∧ requires ⊢ False`).
    Unsat(String),
    /// Neither contradiction nor a concrete satisfying model could be confirmed.
    Unknown(String),
}

/// Check whether `domain_axioms ∧ requires` is satisfiable, contradictory, or undecidable.
pub fn check_requires_satisfiable(
    domain_axioms: &[Formula],
    requires: &[Formula],
    arr_bounds: &BTreeMap<String, (BigInt, BigInt)>,
) -> ReqSatResult {
    if requires.is_empty() {
        return ReqSatResult::Sat;
    }

    // 1. Fast constructive SAT check FIRST: a verified concrete model `M` with
    //    `eval(M, domain_axioms ∧ requires) == Some(true)` is a 100% mathematical proof of
    //    satisfiability (impossible to be UNSAT), avoiding expensive refutation on valid contracts!
    let mut all_hyps: Vec<Formula> = Vec::with_capacity(domain_axioms.len() + requires.len());
    for f in domain_axioms {
        all_hyps.push(simplify_formula_basic(f));
    }
    for f in requires {
        all_hyps.push(simplify_formula_basic(f));
    }
    if model::find_satisfying_model(&all_hyps, arr_bounds) {
        return ReqSatResult::Sat;
    }

    // 2. Sound UNSAT check: prove `domain_axioms ∧ requires ⊢ False` via `omega`.
    if let Some(reason) = unsat::prove_requires_unsat(domain_axioms, requires, arr_bounds) {
        return ReqSatResult::Unsat(reason);
    }

    // 3. Neither UNSAT nor a concrete witness confirmed -> Unknown (must warn!).
    ReqSatResult::Unknown(unsat::diagnose_unknown_reason(requires))
}
