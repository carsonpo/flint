use super::MAX_FORALL_EVAL_SPAN;
use super::eval::{Model, eval_formula, eval_term, verify_model};
use super::lia::solve_lia_model;
use crate::bigint::BigInt;
use crate::logic::{Formula, Term};
use crate::omega::{
    Atom, LinExpr, collect_atoms_in_lin, lin_to_term, simplify_formula_basic, term_to_lin,
};
use std::collections::{BTreeMap, BTreeSet};

const MAX_SEARCH_BRANCHES: usize = 160;
const MAX_FORALL_UNROLL_EACH: i128 = 16;
const MAX_FORALL_UNROLL_TOTAL: i128 = 32;
const MAX_UNROLL_DEPTH: u8 = 12;
const MAX_CONGRUENCE_SPLITS: u8 = 16;
const MAX_NL_PINS: u8 = 8;

// ─── Constructive DPLL(T) + Small-Forall Unrolling + Lazy Congruence Search ──────────

struct SearchBranch {
    formulas: Vec<Formula>,
    unroll_depth: u8,
    cong_splits: u8,
    nl_pins: u8,
}

fn select_depth(a: &Atom) -> usize {
    fn lin_depth(l: &LinExpr) -> usize {
        l.coeffs.keys().map(select_depth).max().unwrap_or(0)
    }
    match a {
        Atom::Select { idx_lin, .. } => 1 + lin_depth(idx_lin),
        Atom::Ite { then_lin, else_lin, .. } => lin_depth(then_lin).max(lin_depth(else_lin)),
        Atom::DivConst { num_lin, .. } | Atom::ModConst { num_lin, .. } => lin_depth(num_lin),
        Atom::DivVar { num_lin, denom_lin }
        | Atom::ModVar { num_lin, denom_lin }
        | Atom::MulVar { lhs_lin: num_lin, rhs_lin: denom_lin }
        | Atom::BitAnd { lhs_lin: num_lin, rhs_lin: denom_lin }
        | Atom::BitOr { lhs_lin: num_lin, rhs_lin: denom_lin }
        | Atom::BitXor { lhs_lin: num_lin, rhs_lin: denom_lin }
        | Atom::Shl { lhs_lin: num_lin, shift_lin: denom_lin }
        | Atom::Shr { lhs_lin: num_lin, shift_lin: denom_lin } => {
            lin_depth(num_lin).max(lin_depth(denom_lin))
        }
        Atom::RangeCount { needle_lin, lo_lin, hi_lin, .. } => {
            lin_depth(needle_lin).max(lin_depth(lo_lin)).max(lin_depth(hi_lin))
        }
        Atom::RangeProd { lo_lin, hi_lin, .. } => lin_depth(lo_lin).max(lin_depth(hi_lin)),
        Atom::Uninterp { args_lin, .. } => args_lin.iter().map(lin_depth).max().unwrap_or(0),
        Atom::Var(_) | Atom::Len(_) => 0,
    }
}

fn collect_all_vars_and_lens(all_hyps: &[Formula], vars: &mut BTreeSet<String>, lens: &mut BTreeSet<String>) {
    fn wt(t: &Term, vars: &mut BTreeSet<String>, lens: &mut BTreeSet<String>) {
        match t {
            Term::Int(_) => {}
            Term::Var(n) => {
                vars.insert(n.clone());
            }
            Term::Len(a) => {
                lens.insert(a.clone());
            }
            Term::Add(a, b)
            | Term::Sub(a, b)
            | Term::Mul(a, b)
            | Term::Div(a, b)
            | Term::Mod(a, b)
            | Term::BitAnd(a, b)
            | Term::BitOr(a, b)
            | Term::BitXor(a, b)
            | Term::Shl(a, b)
            | Term::Shr(a, b) => {
                wt(a, vars, lens);
                wt(b, vars, lens);
            }
            Term::Select { arr, idx } => {
                lens.insert(arr.clone());
                wt(idx, vars, lens);
            }
            Term::Ite { cond, then_t, else_t } => {
                wf(cond, vars, lens);
                wt(then_t, vars, lens);
                wt(else_t, vars, lens);
            }
            Term::RangeCount { arr, needle, lo, hi } => {
                lens.insert(arr.clone());
                wt(needle, vars, lens);
                wt(lo, vars, lens);
                wt(hi, vars, lens);
            }
            Term::RangeProd { arr, lo, hi } => {
                lens.insert(arr.clone());
                wt(lo, vars, lens);
                wt(hi, vars, lens);
            }
            Term::Uninterp { args, .. } => {
                for a in args {
                    wt(a, vars, lens);
                }
            }
        }
    }
    fn wf(f: &Formula, vars: &mut BTreeSet<String>, lens: &mut BTreeSet<String>) {
        match f {
            Formula::True | Formula::False => {}
            Formula::Eq(a, b)
            | Formula::Ne(a, b)
            | Formula::Lt(a, b)
            | Formula::Le(a, b)
            | Formula::Gt(a, b)
            | Formula::Ge(a, b) => {
                wt(a, vars, lens);
                wt(b, vars, lens);
            }
            Formula::Not(x) => wf(x, vars, lens),
            Formula::And(fs) | Formula::Or(fs) => {
                for x in fs {
                    wf(x, vars, lens);
                }
            }
            Formula::Implies(a, b) => {
                wf(a, vars, lens);
                wf(b, vars, lens);
            }
            Formula::Forall { var, lo, hi, body } | Formula::Exists { var, lo, hi, body } => {
                wt(lo, vars, lens);
                wt(hi, vars, lens);
                let mut inner = BTreeSet::new();
                wf(body, &mut inner, lens);
                inner.remove(var);
                vars.extend(inner);
            }
        }
    }
    for h in all_hyps {
        wf(h, vars, lens);
    }
}

pub(super) fn find_satisfying_model(
    all_hyps: &[Formula],
    arr_bounds: &BTreeMap<String, (BigInt, BigInt)>,
) -> bool {
    let mut base_vars = BTreeSet::new();
    let mut base_lens = BTreeSet::new();
    collect_all_vars_and_lens(all_hyps, &mut base_vars, &mut base_lens);

    let mut skolem_counter = 0usize;
    let mut worklist: Vec<SearchBranch> = vec![SearchBranch {
        formulas: all_hyps.to_vec(),
        unroll_depth: 0,
        cong_splits: 0,
        nl_pins: 0,
    }];
    let mut branch_budget = MAX_SEARCH_BRANCHES;

    while let Some(branch) = worklist.pop() {
        if branch_budget == 0 {
            break;
        }
        branch_budget -= 1;

        // Flatten conjunctions, Skolemize `Not(Forall)`, collect `Or` / `Ne` splits & `Forall`s.
        let mut atoms: Vec<Formula> = Vec::new();
        let mut foralls: Vec<(String, Term, Term, Formula)> = Vec::new();
        let mut first_split: Option<Vec<Formula>> = None;
        let mut rest_after_split: Vec<Formula> = Vec::new();
        let mut dead = false;

        let mut stack: Vec<Formula> = branch.formulas.into_iter().rev().collect();
        while let Some(cur) = stack.pop() {
            let cur = simplify_formula_basic(&cur);
            match cur {
                Formula::False => {
                    dead = true;
                    break;
                }
                Formula::True => {}
                Formula::And(sub) => {
                    for s in sub.into_iter().rev() {
                        stack.push(s);
                    }
                }
                Formula::Implies(a, b) => {
                    let expanded = Formula::or(vec![
                        simplify_formula_basic(&Formula::not(*a)),
                        simplify_formula_basic(&b),
                    ]);
                    stack.push(expanded);
                }
                Formula::Or(sub) => {
                    if first_split.is_none() {
                        first_split = Some(sub);
                    } else {
                        rest_after_split.push(Formula::Or(sub));
                    }
                }
                Formula::Ne(a, b) => {
                    let split = vec![Formula::Lt(a.clone(), b.clone()), Formula::Gt(a, b)];
                    if first_split.is_none() {
                        first_split = Some(split);
                    } else {
                        rest_after_split.push(Formula::Or(split));
                    }
                }
                Formula::Not(inner) => match *inner {
                    Formula::Exists { var, lo, hi, body } => {
                        foralls.push((
                            var,
                            lo,
                            hi,
                            simplify_formula_basic(&Formula::not(*body)),
                        ));
                    }
                    Formula::Forall { var, lo, hi, body } => {
                        skolem_counter += 1;
                        let sk = format!("__sat_sk_{skolem_counter}");
                        let sk_t = Term::var(&sk);
                        stack.push(simplify_formula_basic(&Formula::not(body.subst(&var, &sk_t))));
                        stack.push(Formula::Lt(sk_t.clone(), hi));
                        stack.push(Formula::Le(lo, sk_t));
                    }
                    other => {
                        let neg = simplify_formula_basic(&Formula::not(other));
                        if matches!(neg, Formula::Not(_)) {
                            dead = true;
                            break;
                        }
                        stack.push(neg);
                    }
                },
                Formula::Exists { var, lo, hi, body } => {
                    let mut sk;
                    loop {
                        skolem_counter += 1;
                        sk = format!("__sat_sk_{skolem_counter}");
                        if !base_vars.contains(&sk) {
                            break;
                        }
                    }
                    let sk_t = Term::var(&sk);
                    stack.push(simplify_formula_basic(&body.subst(&var, &sk_t)));
                    stack.push(Formula::Lt(sk_t.clone(), hi));
                    stack.push(Formula::Le(lo, sk_t));
                }
                Formula::Forall { var, lo, hi, body } => {
                    foralls.push((var, lo, hi, *body));
                }
                other => {
                    atoms.push(other);
                }
            }
        }
        if dead {
            continue;
        }

        // If there is a boolean disjunction split (`Or` / `Ne`), push alternatives onto worklist.
        if let Some(disj) = first_split {
            let mut base_fs = atoms;
            for (v, lo, hi, b) in foralls {
                base_fs.push(Formula::Forall {
                    var: v,
                    lo,
                    hi,
                    body: Box::new(b),
                });
            }
            base_fs.extend(rest_after_split);
            for alt in disj.into_iter().rev() {
                let mut next_fs = base_fs.clone();
                next_fs.push(alt);
                worklist.push(SearchBranch {
                    formulas: next_fs,
                    unroll_depth: branch.unroll_depth,
                    cong_splits: branch.cong_splits,
                    nl_pins: branch.nl_pins,
                });
            }
            continue;
        }

        // Convert atomic comparisons to linear equalities and inequalities.
        let mut eqs: Vec<LinExpr> = Vec::new();
        let mut les: Vec<LinExpr> = Vec::new();
        for at in &atoms {
            match at {
                Formula::Eq(a, b) => eqs.push(term_to_lin(a).sub(&term_to_lin(b))),
                Formula::Le(a, b) => les.push(term_to_lin(a).sub(&term_to_lin(b))),
                Formula::Lt(a, b) => les.push(term_to_lin(a).sub(&term_to_lin(b)).add(&LinExpr::from_const(1))),
                Formula::Ge(a, b) => les.push(term_to_lin(b).sub(&term_to_lin(a))),
                Formula::Gt(a, b) => les.push(term_to_lin(b).sub(&term_to_lin(a)).add(&LinExpr::from_const(1))),
                _ => {}
            }
        }

        // Collect all atoms appearing in `eqs`/`les`.
        let mut all_atoms: BTreeSet<Atom> = BTreeSet::new();
        for e in &eqs {
            collect_atoms_in_lin(e, &mut all_atoms);
        }
        for l in &les {
            collect_atoms_in_lin(l, &mut all_atoms);
        }

        // Split any `Ite` atom before solving LIA.
        if let Some(Atom::Ite { cond, then_lin, else_lin }) =
            all_atoms.iter().find(|a| matches!(a, Atom::Ite { .. })).cloned()
        {
            let ite_t = Term::ite(cond.clone(), lin_to_term(&then_lin), lin_to_term(&else_lin));
            let mut base_fs = atoms;
            for (v, lo, hi, b) in foralls {
                base_fs.push(Formula::Forall { var: v, lo, hi, body: Box::new(b) });
            }
            let mut b_false = base_fs.clone();
            b_false.push(Formula::not(cond.clone()));
            b_false.push(Formula::Eq(ite_t.clone(), lin_to_term(&else_lin)));
            worklist.push(SearchBranch {
                formulas: b_false,
                unroll_depth: branch.unroll_depth,
                cong_splits: branch.cong_splits,
                nl_pins: branch.nl_pins,
            });
            let mut b_true = base_fs;
            b_true.push(cond.clone());
            b_true.push(Formula::Eq(ite_t, lin_to_term(&then_lin)));
            worklist.push(SearchBranch {
                formulas: b_true,
                unroll_depth: branch.unroll_depth,
                cong_splits: branch.cong_splits,
                nl_pins: branch.nl_pins,
            });
            continue;
        }

        // Add `arr_bounds` for all `Select` atoms and Euclidean axioms for `DivConst`/`ModConst`.
        let mut extra_eqs = Vec::new();
        let mut extra_les = Vec::new();
        for a in &all_atoms {
            match a {
                Atom::Select { arr, .. } => {
                    if let Some((lo, hi)) = arr_bounds.get(arr) {
                        let s = LinExpr::from_atom(a.clone());
                        extra_les.push(LinExpr::from_big(lo.clone()).sub(&s));
                        extra_les.push(s.sub(&LinExpr::from_big(hi.clone())));
                    }
                }
                Atom::DivConst { num_lin, denom } if denom.is_pos() => {
                    let q = LinExpr::from_atom(a.clone());
                    let r = LinExpr::from_atom(Atom::ModConst {
                        num_lin: num_lin.clone(),
                        denom: denom.clone(),
                    });
                    extra_les.push(num_lin.scale(-1)); // num >= 0
                    extra_eqs.push(num_lin.sub(&q.scale_big(denom)).sub(&r));
                    extra_les.push(r.scale(-1));
                    extra_les.push(r.sub(&LinExpr::from_big(denom.sub(&BigInt::one()))));
                }
                Atom::ModConst { num_lin, denom } if denom.is_pos() => {
                    let r = LinExpr::from_atom(a.clone());
                    let q = LinExpr::from_atom(Atom::DivConst {
                        num_lin: num_lin.clone(),
                        denom: denom.clone(),
                    });
                    extra_les.push(num_lin.scale(-1));
                    extra_eqs.push(num_lin.sub(&q.scale_big(denom)).sub(&r));
                    extra_les.push(r.scale(-1));
                    extra_les.push(r.sub(&LinExpr::from_big(denom.sub(&BigInt::one()))));
                }
                _ => {}
            }
        }
        eqs.extend(extra_eqs);
        les.extend(extra_les);

        // Helper closure: attempt to turn an atom assignment into a verified `Model`,
        // or return a refinement (Select collision or nonlinear pin).
        let try_eval_assignment = |vals: &BTreeMap<Atom, BigInt>| -> EvalOutcome {
            let mut m = Model::default();
            for v in &base_vars {
                m.vars.insert(v.clone(), BigInt::zero());
            }
            for l in &base_lens {
                m.lens.insert(l.clone(), BigInt::zero());
            }
            for (arr, (lo, hi)) in arr_bounds {
                let def = BigInt::zero().max(lo.clone()).min(hi.clone());
                m.arr_defaults.insert(arr.clone(), def);
            }
            for (at, v) in vals {
                match at {
                    Atom::Var(n) => {
                        m.vars.insert(n.clone(), v.clone());
                    }
                    Atom::Len(a) => {
                        m.lens.insert(a.clone(), v.clone());
                    }
                    _ => {}
                }
            }

            // Populate `Select` overrides bottom-up by nesting depth, detecting collisions!
            let mut selects: Vec<(&String, &LinExpr, &BigInt)> = Vec::new();
            for (at, v) in vals {
                if let Atom::Select { arr, idx_lin } = at {
                    selects.push((arr, idx_lin, v));
                }
            }
            selects.sort_by_key(|(arr, idx_lin, _)| {
                select_depth(&Atom::Select {
                    arr: (*arr).clone(),
                    idx_lin: (*idx_lin).clone(),
                })
            });

            let mut seen_idx: BTreeMap<(String, BigInt), (LinExpr, BigInt)> = BTreeMap::new();
            let env = BTreeMap::new();
            for (arr, idx_lin, v) in selects {
                let idx_term = lin_to_term(idx_lin);
                let Some(iv) = eval_term(&m, &idx_term, &env) else {
                    continue;
                };
                if let Some((prev_idx, prev_v)) = seen_idx.get(&(arr.clone(), iv.clone())) {
                    if prev_v != v {
                        return EvalOutcome::SelectCollision {
                            arr: arr.clone(),
                            idx1: prev_idx.clone(),
                            idx2: idx_lin.clone(),
                        };
                    }
                } else {
                    seen_idx.insert((arr.clone(), iv.clone()), (idx_lin.clone(), v.clone()));
                    m.arr_overrides.entry(arr.clone()).or_default().insert(iv, v.clone());
                }
            }

            // Try verifying with default array fills (and a few alternate constant fills if needed).
            if verify_model(&m, all_hyps, arr_bounds) {
                return EvalOutcome::Verified;
            }
            // If there are constant arrays, try alternative constant default values (`1`, `lo`, `hi`)
            let const_arrs: Vec<String> = arr_bounds
                .keys()
                .filter(|a| m.is_const_array(a))
                .cloned()
                .collect();
            if !const_arrs.is_empty() && const_arrs.len() <= 4 {
                for cand in [1i128, 128, 255] {
                    let cand_b = BigInt::from_i128(cand);
                    let mut m2 = m.clone();
                    let mut changed = false;
                    for arr in &const_arrs {
                        let (lo, hi) = arr_bounds.get(arr).unwrap();
                        let v = cand_b.clone().max(lo.clone()).min(hi.clone());
                        if m2.arr_defaults.get(arr) != Some(&v) {
                            m2.arr_defaults.insert(arr.clone(), v);
                            changed = true;
                        }
                    }
                    if changed && verify_model(&m2, all_hyps, arr_bounds) {
                        return EvalOutcome::Verified;
                    }
                }
            }

            // Check if a nonlinear atom (`MulVar` / `DivVar` / `ModVar`) mismatched exact arithmetic.
            for (at, v) in vals {
                match at {
                    Atom::MulVar { lhs_lin, rhs_lin } => {
                        if let (Some(vl), Some(vr)) = (
                            eval_term(&m, &lin_to_term(lhs_lin), &env),
                            eval_term(&m, &lin_to_term(rhs_lin), &env),
                        ) {
                            if &vl.mul(&vr) != v {
                                let lt = lin_to_term(lhs_lin);
                                let rt = lin_to_term(rhs_lin);
                                return EvalOutcome::NonlinearPin(vec![
                                    Formula::Eq(lt.clone(), Term::Int(vl.clone())),
                                    Formula::Eq(Term::mul(lt, rt.clone()), Term::mul(Term::Int(vl), rt)),
                                ]);
                            }
                        }
                    }
                    Atom::DivVar { num_lin, denom_lin } | Atom::ModVar { num_lin, denom_lin } => {
                        if let (Some(vn), Some(vd)) = (
                            eval_term(&m, &lin_to_term(num_lin), &env),
                            eval_term(&m, &lin_to_term(denom_lin), &env),
                        ) {
                            let target_d = if vd.is_pos() { vd.clone() } else { BigInt::one() };
                            let exact = if vd.is_pos() && !vn.is_neg() {
                                match at {
                                    Atom::DivVar { .. } => Some(vn.div_floor_pos(&vd)),
                                    _ => Some(vn.div_rem_pos(&vd).1),
                                }
                            } else {
                                None
                            };
                            if exact.as_ref() != Some(v) {
                                let nt = lin_to_term(num_lin);
                                let dt = lin_to_term(denom_lin);
                                return EvalOutcome::NonlinearPin(vec![
                                    Formula::Eq(dt.clone(), Term::Int(target_d.clone())),
                                    Formula::Eq(
                                        Term::div(nt.clone(), dt.clone()),
                                        Term::div(nt.clone(), Term::Int(target_d.clone())),
                                    ),
                                    Formula::Eq(
                                        Term::rem(nt.clone(), dt),
                                        Term::rem(nt, Term::Int(target_d)),
                                    ),
                                ]);
                            }
                        }
                    }
                    _ => {}
                }
            }

            EvalOutcome::Failed(m)
        };

        // Case 1: If there are `Forall`s, FIRST try making all `Forall` ranges empty (`hi <= lo`).
        if !foralls.is_empty() {
            let mut empty_les = les.clone();
            for (_, lo, hi, _) in &foralls {
                empty_les.push(term_to_lin(hi).sub(&term_to_lin(lo)));
            }
            if let Some(vals) = solve_lia_model(&eqs, &empty_les) {
                match try_eval_assignment(&vals) {
                    EvalOutcome::Verified => return true,
                    EvalOutcome::SelectCollision { arr, idx1, idx2 }
                        if branch.cong_splits < MAX_CONGRUENCE_SPLITS =>
                    {
                        push_congruence_splits(
                            &mut worklist,
                            &atoms,
                            &foralls,
                            &arr,
                            &idx1,
                            &idx2,
                            branch.unroll_depth,
                            branch.cong_splits + 1,
                            branch.nl_pins,
                        );
                        continue;
                    }
                    EvalOutcome::NonlinearPin(pin_eq) if branch.nl_pins < MAX_NL_PINS => {
                        push_pin_branch(
                            &mut worklist,
                            &atoms,
                            &foralls,
                            pin_eq,
                            branch.unroll_depth,
                            branch.cong_splits,
                            branch.nl_pins + 1,
                        );
                        continue;
                    }
                    _ => {}
                }
            }
        }

        // Case 2: Solve the branch's LIA system directly (and if `foralls` have large spans, also
        // try probing small spans `hi - lo <= 2` or `<= 4`).
        let mut lias_to_try: Vec<Vec<LinExpr>> = vec![les.clone()];
        if !foralls.is_empty() {
            for cap in [2i128, 4i128] {
                let mut probe = les.clone();
                for (_, lo, hi, _) in &foralls {
                    probe.push(term_to_lin(hi).sub(&term_to_lin(lo)).sub(&LinExpr::from_const(cap)));
                }
                lias_to_try.push(probe);
            }
        }

        for cand_les in lias_to_try {
            let Some(vals) = solve_lia_model(&eqs, &cand_les) else {
                continue;
            };
            match try_eval_assignment(&vals) {
                EvalOutcome::Verified => return true,
                EvalOutcome::SelectCollision { arr, idx1, idx2 }
                    if branch.cong_splits < MAX_CONGRUENCE_SPLITS =>
                {
                    push_congruence_splits(
                        &mut worklist,
                        &atoms,
                        &foralls,
                        &arr,
                        &idx1,
                        &idx2,
                        branch.unroll_depth,
                        branch.cong_splits + 1,
                        branch.nl_pins,
                    );
                    break;
                }
                EvalOutcome::NonlinearPin(pin_eq) if branch.nl_pins < MAX_NL_PINS => {
                    push_pin_branch(
                        &mut worklist,
                        &atoms,
                        &foralls,
                        pin_eq,
                        branch.unroll_depth,
                        branch.cong_splits,
                        branch.nl_pins + 1,
                    );
                    break;
                }
                EvalOutcome::Failed(m) => {
                    if !foralls.is_empty() && branch.unroll_depth < MAX_UNROLL_DEPTH {
                        let env = BTreeMap::new();
                        // If all `forall` ranges are tiny (`total_insts <= 8`), unroll directly
                        // with concrete bounds (no extra `Implies` branch splits).
                        let mut concrete_ranges = Vec::with_capacity(foralls.len());
                        let mut total_insts = 0i128;
                        let mut can_small_unroll = true;
                        for (_, lo, hi, _) in &foralls {
                            let (Some(lv), Some(hv)) = (eval_term(&m, lo, &env), eval_term(&m, hi, &env)) else {
                                can_small_unroll = false;
                                break;
                            };
                            let span = if hv > lv {
                                match hv.sub(&lv).to_i128() {
                                    Some(s) => s,
                                    None => {
                                        can_small_unroll = false;
                                        break;
                                    }
                                }
                            } else {
                                0
                            };
                            if span > 8 {
                                can_small_unroll = false;
                                break;
                            }
                            total_insts += span;
                            if total_insts > 8 {
                                can_small_unroll = false;
                                break;
                            }
                            concrete_ranges.push((lv, hv));
                        }
                        if can_small_unroll && total_insts > 0 {
                            let mut next_fs = atoms.clone();
                            let one = BigInt::one();
                            for ((var, lo, hi, body), (lv, hv)) in foralls.iter().zip(concrete_ranges) {
                                next_fs.push(Formula::Eq(lo.clone(), Term::Int(lv.clone())));
                                next_fs.push(Formula::Eq(hi.clone(), Term::Int(hv.clone())));
                                let mut k = lv;
                                while k < hv {
                                    next_fs.push(body.subst(var, &Term::Int(k.clone())));
                                    k = k.add(&one);
                                }
                            }
                            worklist.push(SearchBranch {
                                formulas: next_fs,
                                unroll_depth: branch.unroll_depth + 1,
                                cong_splits: branch.cong_splits,
                                nl_pins: branch.nl_pins,
                            });
                            break;
                        }
                        // Otherwise, CEGAR `forall` instantiation: find the first concrete failing
                        // index `k` in any `Forall` and add ONLY the sound guarded instance
                        // `(lo <= k && k < hi) => body[var := k]`.
                        let mut cegar_insts: Vec<Formula> = Vec::new();
                        let one = BigInt::one();
                        for (var, lo, hi, body) in &foralls {
                            let (Some(lv), Some(hv)) = (eval_term(&m, lo, &env), eval_term(&m, hi, &env)) else {
                                continue;
                            };
                            if lv < hv && hv.sub(&lv).to_i128().is_some_and(|s| s <= MAX_FORALL_EVAL_SPAN) {
                                let mut inner_env = BTreeMap::new();
                                let mut k = lv;
                                while k < hv {
                                    inner_env.insert(var.clone(), k.clone());
                                    if eval_formula(&m, body, &inner_env) == Some(false) {
                                        let kt = Term::Int(k);
                                        let guard = Formula::and(vec![
                                            Formula::Le(lo.clone(), kt.clone()),
                                            Formula::Lt(kt.clone(), hi.clone()),
                                        ]);
                                        cegar_insts.push(simplify_formula_basic(&Formula::Implies(
                                            Box::new(guard),
                                            Box::new(body.subst(var, &kt)),
                                        )));
                                        break;
                                    }
                                    k = k.add(&one);
                                }
                            }
                        }
                        if !cegar_insts.is_empty() {
                            let mut next_fs = atoms.clone();
                            for (v, lo, hi, b) in &foralls {
                                next_fs.push(Formula::Forall {
                                    var: v.clone(),
                                    lo: lo.clone(),
                                    hi: hi.clone(),
                                    body: Box::new(b.clone()),
                                });
                            }
                            next_fs.extend(cegar_insts);
                            worklist.push(SearchBranch {
                                formulas: next_fs,
                                unroll_depth: branch.unroll_depth + 1,
                                cong_splits: branch.cong_splits,
                                nl_pins: branch.nl_pins,
                            });
                            break;
                        }
                        // Fallback: medium concrete range full unrolling (when `eval_formula` returned `None`).
                        let mut med_ranges = Vec::with_capacity(foralls.len());
                        let mut med_total = 0i128;
                        let mut can_unroll = true;
                        for (_, lo, hi, _) in &foralls {
                            let (Some(lv), Some(hv)) = (eval_term(&m, lo, &env), eval_term(&m, hi, &env)) else {
                                can_unroll = false;
                                break;
                            };
                            let span = if hv > lv {
                                match hv.sub(&lv).to_i128() {
                                    Some(s) => s,
                                    None => {
                                        can_unroll = false;
                                        break;
                                    }
                                }
                            } else {
                                0
                            };
                            if span > MAX_FORALL_UNROLL_EACH {
                                can_unroll = false;
                                break;
                            }
                            med_total += span;
                            if med_total > MAX_FORALL_UNROLL_TOTAL {
                                can_unroll = false;
                                break;
                            }
                            med_ranges.push((lv, hv));
                        }
                        if can_unroll && med_total > 0 {
                            let mut next_fs = atoms.clone();
                            for ((var, lo, hi, body), (lv, hv)) in foralls.iter().zip(med_ranges) {
                                next_fs.push(Formula::Eq(lo.clone(), Term::Int(lv.clone())));
                                next_fs.push(Formula::Eq(hi.clone(), Term::Int(hv.clone())));
                                let mut k = lv;
                                while k < hv {
                                    next_fs.push(body.subst(var, &Term::Int(k.clone())));
                                    k = k.add(&one);
                                }
                            }
                            worklist.push(SearchBranch {
                                formulas: next_fs,
                                unroll_depth: branch.unroll_depth + 1,
                                cong_splits: branch.cong_splits,
                                nl_pins: branch.nl_pins,
                            });
                            break;
                        }
                    }
                }
                _ => {}
            }
        }
    }

    false
}

enum EvalOutcome {
    Verified,
    SelectCollision { arr: String, idx1: LinExpr, idx2: LinExpr },
    NonlinearPin(Vec<Formula>),
    Failed(Model),
}

#[allow(clippy::too_many_arguments)]
fn push_congruence_splits(
    worklist: &mut Vec<SearchBranch>,
    atoms: &[Formula],
    foralls: &[(String, Term, Term, Formula)],
    arr: &str,
    idx1: &LinExpr,
    idx2: &LinExpr,
    unroll_depth: u8,
    cong_splits: u8,
    nl_pins: u8,
) {
    let t1 = lin_to_term(idx1);
    let t2 = lin_to_term(idx2);
    let s1 = Term::Select { arr: arr.to_string(), idx: Box::new(t1.clone()) };
    let s2 = Term::Select { arr: arr.to_string(), idx: Box::new(t2.clone()) };
    let mut base = atoms.to_vec();
    for (v, lo, hi, b) in foralls {
        base.push(Formula::Forall {
            var: v.clone(),
            lo: lo.clone(),
            hi: hi.clone(),
            body: Box::new(b.clone()),
        });
    }

    // Push `idx1 > idx2`, `idx1 < idx2`, then `idx1 == idx2 ∧ s1 == s2` (LIFO -> equality tried first!).
    let mut b_gt = base.clone();
    b_gt.push(Formula::Gt(t1.clone(), t2.clone()));
    worklist.push(SearchBranch { formulas: b_gt, unroll_depth, cong_splits, nl_pins });

    let mut b_lt = base.clone();
    b_lt.push(Formula::Lt(t1.clone(), t2.clone()));
    worklist.push(SearchBranch { formulas: b_lt, unroll_depth, cong_splits, nl_pins });

    let mut b_eq = base;
    b_eq.push(Formula::Eq(t1, t2));
    b_eq.push(Formula::Eq(s1, s2));
    worklist.push(SearchBranch { formulas: b_eq, unroll_depth, cong_splits, nl_pins });
}

fn push_pin_branch(
    worklist: &mut Vec<SearchBranch>,
    atoms: &[Formula],
    foralls: &[(String, Term, Term, Formula)],
    pin_eqs: Vec<Formula>,
    unroll_depth: u8,
    cong_splits: u8,
    nl_pins: u8,
) {
    let mut next = atoms.to_vec();
    for (v, lo, hi, b) in foralls {
        next.push(Formula::Forall {
            var: v.clone(),
            lo: lo.clone(),
            hi: hi.clone(),
            body: Box::new(b.clone()),
        });
    }
    next.extend(pin_eqs);
    worklist.push(SearchBranch { formulas: next, unroll_depth, cong_splits, nl_pins });
}

