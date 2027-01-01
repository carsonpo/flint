use super::{prove_vc_maybe_traced, prove_vc_with_witnesses_maybe_traced};
use super::spec::reveal_lemma;
use super::types::{ParamKind, VcgContext};
use crate::logic::{Formula, Term};
use crate::trace::VcTrace;
use crate::VerifyOptions;
use flint_core::{Diag, Span};
use flint_syntax::*;
use std::collections::BTreeSet;

pub(crate) fn proof_steps_contain_sorry(steps: &[ProofStep]) -> bool {
    for s in steps {
        match s {
            ProofStep::Sorry(_) => return true,
            ProofStep::ByCases { then_steps, else_steps, .. } => {
                if proof_steps_contain_sorry(then_steps) {
                    return true;
                }
                if let Some(es) = else_steps {
                    if proof_steps_contain_sorry(es) {
                        return true;
                    }
                }
            }
            ProofStep::Induction { base_steps, step_steps, .. } => {
                if proof_steps_contain_sorry(base_steps) || proof_steps_contain_sorry(step_steps) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

pub(super) fn first_sorry_span(steps: &[ProofStep]) -> Option<Span> {
    for s in steps {
        match s {
            ProofStep::Sorry(sp) => return Some(*sp),
            ProofStep::ByCases { then_steps, else_steps, .. } => {
                if let Some(sp) = first_sorry_span(then_steps) {
                    return Some(sp);
                }
                if let Some(es) = else_steps {
                    if let Some(sp) = first_sorry_span(es) {
                        return Some(sp);
                    }
                }
            }
            ProofStep::Induction { base_steps, step_steps, .. } => {
                if let Some(sp) = first_sorry_span(base_steps).or_else(|| first_sorry_span(step_steps)) {
                    return Some(sp);
                }
            }
            _ => {}
        }
    }
    None
}

impl<'a> VcgContext<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn exec_proof_steps(
        &mut self,
        steps: &[ProofStep],
        param_kinds: &[(String, ParamKind)],
        base_requires: &[Formula],
        hyps: Vec<Formula>,
        goal: Formula,
        item_kind: &str,
        item_name: &str,
        label_prefix: &str,
        opts: VerifyOptions,
        obligations: &mut Vec<String>,
        sorry_count: &mut usize,
        out_traces: &mut Vec<VcTrace>,
    ) -> Result<bool, Diag> {
        let saved_local_names = self.local_names.clone();
        let res = self.exec_proof_steps_inner(
            steps,
            param_kinds,
            base_requires,
            hyps,
            goal,
            item_kind,
            item_name,
            label_prefix,
            opts,
            obligations,
            sorry_count,
            out_traces,
        );
        self.local_names = saved_local_names;
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_proof_steps_inner(
        &mut self,
        steps: &[ProofStep],
        param_kinds: &[(String, ParamKind)],
        base_requires: &[Formula],
        mut hyps: Vec<Formula>,
        mut goal: Formula,
        item_kind: &str,
        item_name: &str,
        label_prefix: &str,
        opts: VerifyOptions,
        obligations: &mut Vec<String>,
        sorry_count: &mut usize,
        out_traces: &mut Vec<VcTrace>,
    ) -> Result<bool, Diag> {
        let mut closed = false;

        for (idx, step) in steps.iter().enumerate() {
            if closed {
                // Allow trailing harmless hints like `simp` after `omega` (e.g. `omega; simp`)
                if matches!(step, ProofStep::Tactic(t, _) if t == "omega" || t == "simp" || t == "induction_chunk16") {
                    continue;
                }
            }
            match step {
                ProofStep::Intro { var, span } => {
                    if self.marks.is_some() {
                        goal = super::explain::strip(&goal);
                    }
                    let Formula::Forall { var: bv, lo, hi, body } = goal.clone() else {
                        return Err(Diag::error(
                            "F401",
                            *span,
                            format!("`intro {var}` requires a `forall` goal, got `{goal}`"),
                        ));
                    };
                    super::types::check_plain_name(var).map_err(|m| Diag::error("F401", *span, m))?;
                    let mut in_scope = BTreeSet::new();
                    for h in &hyps {
                        h.collect_vars(&mut in_scope);
                    }
                    lo.collect_vars(&mut in_scope);
                    hi.collect_vars(&mut in_scope);
                    if var != &bv {
                        body.collect_vars(&mut in_scope);
                    }
                    if in_scope.contains(var) {
                        return Err(Diag::error(
                            "F401",
                            *span,
                            format!(
                                "`intro {var}` clashes with variable `{var}` already in scope (choose a fresh name)"
                            ),
                        ));
                    }
                    let vt = Term::var(var);
                    self.local_names.insert(var.clone());
                    hyps.push(Formula::Le(lo, vt.clone()));
                    hyps.push(Formula::Lt(vt.clone(), hi));
                    goal = body.subst(&bv, &vt);
                }

                ProofStep::Witness { expr, span } => {
                    if self.marks.is_some() {
                        goal = super::explain::strip(&goal);
                    }
                    // Check if all remaining steps from `idx` onward are `Witness*` followed by `omega`/`simp`.
                    // If so, discharge the original `Exists` goal directly via `GoalProof::IntroExists`!
                    let mut j = idx;
                    let mut witness_exprs: Vec<&Expr> = Vec::new();
                    while j < steps.len() {
                        if let ProofStep::Witness { expr: we, .. } = &steps[j] {
                            witness_exprs.push(we);
                            j += 1;
                        } else {
                            break;
                        }
                    }
                    let only_tactics_after = j < steps.len()
                        && steps[j..].iter().all(|s| {
                            matches!(
                                s,
                                ProofStep::Tactic(t, _)
                                    if t == "omega" || t == "simp" || t == "induction_chunk16"
                            )
                        })
                        && steps[j..]
                            .iter()
                            .any(|s| matches!(s, ProofStep::Tactic(t, _) if t == "omega" || t == "simp"));

                    if only_tactics_after {
                        let mut spec_reqs = Vec::new();
                        let mut ws = Vec::with_capacity(witness_exprs.len());
                        for we in witness_exprs {
                            self.collect_spec_call_reqs(we, &mut spec_reqs)
                                .map_err(|m| Diag::error("F401", we.span, m))?;
                            ws.push(
                                self.lift_term(we)
                                    .map_err(|m| Diag::error("F401", we.span, m))?,
                            );
                        }
                        let vc_goal = if spec_reqs.is_empty() {
                            goal.clone()
                        } else {
                            spec_reqs.push(goal.clone());
                            Formula::and(spec_reqs)
                        };
                        match prove_vc_with_witnesses_maybe_traced(
                            &hyps,
                            &vc_goal,
                            &ws,
                            &self.arr_bounds,
                            &self.specs,
                            opts,
                            item_kind,
                            item_name,
                            label_prefix,
                            out_traces,
                        ) {
                            Ok(cert) => {
                                obligations.push(format!("{label_prefix} [{}]", cert.method));
                                return Ok(true);
                            }
                            Err(reason) => {
                                let title = format!("verification condition `{label_prefix}`");
                                return Err(self.explain(&hyps, &goal, &title, *span).unwrap_or_else(|| {
                                    Diag::error("F401", *span, format!("{title} failed: {reason}"))
                                        .with_note(format!("goal: {goal}"))
                                }));
                            }
                        }
                    } else {
                        let Formula::Exists { var: bv, lo, hi, body } = goal.clone() else {
                            return Err(Diag::error(
                                "F401",
                                *span,
                                format!("`witness` requires an `exists` goal, got `{goal}`"),
                            ));
                        };
                        let mut bounds_parts = Vec::new();
                        self.collect_spec_call_reqs(expr, &mut bounds_parts)
                            .map_err(|m| Diag::error("F401", expr.span, m))?;
                        let wt = self
                            .lift_term(expr)
                            .map_err(|m| Diag::error("F401", expr.span, m))?;
                        bounds_parts.push(Formula::Le(lo, wt.clone()));
                        bounds_parts.push(Formula::Lt(wt.clone(), hi));
                        let bounds_goal = Formula::and(bounds_parts);
                        let ob_label = format!("{label_prefix}::witness_bounds({wt})");
                        match prove_vc_maybe_traced(
                            &hyps,
                            &bounds_goal,
                            &self.arr_bounds,
                            &self.specs,
                            opts,
                            item_kind,
                            item_name,
                            // The checker makes this name itself, so it has no term in it.
                            &format!("{label_prefix}::witness_bounds"),
                            out_traces,
                        ) {
                            Ok(cert) => {
                                obligations.push(format!("{ob_label} [{}]", cert.method));
                                goal = body.subst(&bv, &wt);
                            }
                            Err(reason) => {
                                return Err(Diag::error(
                                    "F401",
                                    *span,
                                    format!("`witness` bounds check failed: {reason}"),
                                )
                                .with_note(format!("required witness bounds: {bounds_goal}")));
                            }
                        }
                    }
                }

                ProofStep::Assert { pred, witnesses, span } => {
                    let mut spec_reqs = Vec::new();
                    self.collect_spec_call_reqs(pred, &mut spec_reqs)
                        .map_err(|m| Diag::error("F401", *span, m))?;
                    let p = self.lift_formula(pred).map_err(|m| Diag::error("F401", *span, m))?;
                    let mut ws = Vec::with_capacity(witnesses.len());
                    for w in witnesses {
                        self.collect_spec_call_reqs(w, &mut spec_reqs)
                            .map_err(|m| Diag::error("F401", w.span, m))?;
                        ws.push(
                            self.lift_term(w)
                                .map_err(|m| Diag::error("F401", w.span, m))?,
                        );
                    }
                    let vc_goal = if spec_reqs.is_empty() {
                        p.clone()
                    } else {
                        spec_reqs.push(p.clone());
                        Formula::and(spec_reqs)
                    };
                    let ob_label = format!("{label_prefix}::assert({p})");
                    match prove_vc_with_witnesses_maybe_traced(
                        &hyps,
                        &vc_goal,
                        &ws,
                        &self.arr_bounds,
                        &self.specs,
                        opts,
                        item_kind,
                        item_name,
                        &ob_label,
                        out_traces,
                    ) {
                        Ok(cert) => {
                            obligations.push(format!("{ob_label} [{}]", cert.method));
                            hyps.push(p);
                        }
                        Err(reason) => {
                            return Err(self.explain(&hyps, &vc_goal, "`assert`", *span).unwrap_or_else(|| {
                                Diag::error("F401", *span, format!("`assert` failed: {reason}"))
                                    .with_note(format!("asserted predicate: {p}"))
                            }));
                        }
                    }
                }

                ProofStep::UseLemma { name, args, span } => {
                    let (req_goal, ens_fact) = self
                        .instantiate_lemma(name, args, *span)
                        .map_err(|(sp, m)| Diag::error("F401", sp, m))?;
                    let what = match name.strip_prefix(REVEAL_PREFIX) {
                        Some(spec) => format!("reveal {spec}"),
                        None => format!("use_lemma {name}"),
                    };
                    let ob_label = format!("{label_prefix}::use_lemma({name})");
                    match prove_vc_maybe_traced(
                        &hyps,
                        &req_goal,
                        &self.arr_bounds,
                        &self.specs,
                        opts,
                        item_kind,
                        item_name,
                        &ob_label,
                        out_traces,
                    ) {
                        Ok(cert) => {
                            self.lemmas_used.insert(name.clone());
                            obligations.push(format!("{ob_label} [{}]", cert.method));
                            hyps.push(ens_fact);
                        }
                        Err(reason) => {
                            let title = format!("`{what}` precondition");
                            return Err(self.explain(&hyps, &req_goal, &title, *span).unwrap_or_else(|| {
                                Diag::error("F401", *span, format!("{title} failed: {reason}"))
                                    .with_note(format!("required: {req_goal}"))
                            }));
                        }
                    }
                }

                ProofStep::ByCases { cond, then_steps, else_steps, span } => {
                    let mut cond_spec_reqs = Vec::new();
                    self.collect_spec_call_reqs(cond, &mut cond_spec_reqs)
                        .map_err(|m| Diag::error("F401", *span, m))?;
                    if !cond_spec_reqs.is_empty() {
                        let req_goal = Formula::and(cond_spec_reqs);
                        let ob_label = format!("{label_prefix}::by_cases_spec_reqs");
                        match prove_vc_maybe_traced(
                            &hyps,
                            &req_goal,
                            &self.arr_bounds,
                            &self.specs,
                            opts,
                            item_kind,
                            item_name,
                            &ob_label,
                            out_traces,
                        ) {
                            Ok(cert) => {
                                obligations.push(format!("{ob_label} [{}]", cert.method));
                            }
                            Err(reason) => {
                                return Err(Diag::error(
                                    "F401",
                                    *span,
                                    format!("`by_cases` spec fn precondition failed: {reason}"),
                                )
                                .with_note(format!("required: {req_goal}")));
                            }
                        }
                    }
                    let c = self.lift_formula(cond).map_err(|m| Diag::error("F401", *span, m))?;
                    let mut h_then = hyps.clone();
                    h_then.push(c.clone());
                    let mut h_else = hyps.clone();
                    h_else.push(Formula::not(c));

                    if then_steps.is_empty() {
                        // Shorthand `by_cases cond`: run remaining steps in BOTH branches!
                        let rest = &steps[idx + 1..];
                        if rest.is_empty() {
                            return Err(Diag::error(
                                "F401",
                                *span,
                                "`by_cases` requires proof steps to close both branches",
                            ));
                        }
                        let ok_t = self.exec_proof_steps(
                            rest,
                            param_kinds,
                            base_requires,
                            h_then,
                            goal.clone(),
                            item_kind,
                            item_name,
                            &format!("{label_prefix}::case_true"),
                            opts,
                            obligations,
                            sorry_count,
                            out_traces,
                        )?;
                        let ok_e = self.exec_proof_steps(
                            rest,
                            param_kinds,
                            base_requires,
                            h_else,
                            goal,
                            item_kind,
                            item_name,
                            &format!("{label_prefix}::case_false"),
                            opts,
                            obligations,
                            sorry_count,
                            out_traces,
                        )?;
                        return Ok(ok_t && ok_e);
                    } else {
                        let Some(e_steps) = else_steps else {
                            return Err(Diag::error(
                                "F401",
                                *span,
                                "braced `by_cases cond { ... }` requires an `else { ... }` branch",
                            ));
                        };
                        let ok_t = self.exec_proof_steps(
                            then_steps,
                            param_kinds,
                            base_requires,
                            h_then,
                            goal.clone(),
                            item_kind,
                            item_name,
                            &format!("{label_prefix}::case_true"),
                            opts,
                            obligations,
                            sorry_count,
                            out_traces,
                        )?;
                        if !ok_t {
                            return Err(Diag::error(
                                "F401",
                                *span,
                                "`by_cases` true branch did not close the goal",
                            ));
                        }
                        let ok_e = self.exec_proof_steps(
                            e_steps,
                            param_kinds,
                            base_requires,
                            h_else,
                            goal.clone(),
                            item_kind,
                            item_name,
                            &format!("{label_prefix}::case_false"),
                            opts,
                            obligations,
                            sorry_count,
                            out_traces,
                        )?;
                        if !ok_e {
                            return Err(Diag::error(
                                "F401",
                                *span,
                                "`by_cases` else branch did not close the goal",
                            ));
                        }
                        closed = true;
                    }
                }

                ProofStep::Induction { var, base_steps, step_steps, span } => {
                    // Sound Peano induction over unsigned integer parameter `var` in `[0, hi]`:
                    //   P(0) ∧ (∀ k ∈ [0, hi). P(k) => P(k + 1))  ⊢  ∀ n ∈ [0, hi]. P(n)
                    // where `P(v) := (requires(v) => goal(v))`.
                    let Some((_, ParamKind::Scalar { lo, hi, is_unsigned })) =
                        param_kinds.iter().find(|(n, _)| n == var)
                    else {
                        return Err(Diag::error(
                            "F401",
                            *span,
                            format!("`induction {var}` requires `{var}` to be an unsigned scalar parameter"),
                        ));
                    };
                    if !*is_unsigned || !lo.is_zero() {
                        return Err(Diag::error(
                            "F401",
                            *span,
                            format!("`induction {var}` requires `{var}` to be non-negative starting at 0"),
                        ));
                    }
                    if base_steps.is_empty() || step_steps.is_empty() {
                        return Err(Diag::error(
                            "F401",
                            *span,
                            "`induction` requires both a base `{ ... }` block and a `step { ... }` block",
                        ));
                    }

                    // Filter domain axioms that constrain `var` so we can set exact base/step domains
                    let other_dom: Vec<Formula> = self
                        .domain_axioms
                        .iter()
                        .filter(|f| {
                            let mut vs = BTreeSet::new();
                            f.collect_vars(&mut vs);
                            !vs.contains(var)
                        })
                        .cloned()
                        .collect();

                    // 1. Base case (`var := 0`)
                    let zero = Term::int(0);
                    let mut base_h = other_dom.clone();
                    for r in base_requires {
                        base_h.push(r.subst(var, &zero));
                    }
                    let base_g = goal.subst(var, &zero);
                    let base_ok = self.exec_proof_steps(
                        base_steps,
                        param_kinds,
                        base_requires,
                        base_h,
                        base_g,
                        item_kind,
                        item_name,
                        &format!("{label_prefix}::induction_base({var}=0)"),
                        opts,
                        obligations,
                        sorry_count,
                        out_traces,
                    )?;
                    if !base_ok {
                        return Err(Diag::error(
                            "F401",
                            *span,
                            format!("induction base case `{var} = 0` did not close the goal"),
                        ));
                    }

                    // 2. Inductive step (`var >= 0, var < hi, P(var), requires(var + 1) ⊢ goal(var + 1)`)
                    let var_t = Term::var(var);
                    let next_t = Term::add(var_t.clone(), Term::int(1));
                    let ih = Formula::implies(Formula::and(base_requires.to_vec()), goal.clone());
                    let mut step_h = other_dom;
                    step_h.push(Formula::Ge(var_t.clone(), Term::int(0)));
                    step_h.push(Formula::Lt(var_t, Term::big(hi.clone())));
                    step_h.push(ih);
                    for r in base_requires {
                        step_h.push(r.subst(var, &next_t));
                    }
                    let step_g = goal.subst(var, &next_t);
                    let step_ok = self.exec_proof_steps(
                        step_steps,
                        param_kinds,
                        base_requires,
                        step_h,
                        step_g,
                        item_kind,
                        item_name,
                        &format!("{label_prefix}::induction_step({var}->{var}+1)"),
                        opts,
                        obligations,
                        sorry_count,
                        out_traces,
                    )?;
                    if !step_ok {
                        return Err(Diag::error(
                            "F401",
                            *span,
                            format!("induction step `{var} -> {var} + 1` did not close the goal"),
                        ));
                    }
                    closed = true;
                }

                ProofStep::Tactic(name, span) => match name.as_str() {
                    "induction_chunk16" => {}
                    "omega" | "simp" => {
                        match prove_vc_maybe_traced(
                            &hyps,
                            &goal,
                            &self.arr_bounds,
                            &self.specs,
                            opts,
                            item_kind,
                            item_name,
                            label_prefix,
                            out_traces,
                        ) {
                            Ok(cert) => {
                                obligations.push(format!("{label_prefix} [{}]", cert.method));
                                closed = true;
                            }
                            Err(reason) => {
                                let title = format!("verification condition `{label_prefix}`");
                                return Err(self.explain(&hyps, &goal, &title, *span).unwrap_or_else(|| {
                                    Diag::error("F401", *span, format!("{title} failed: {reason}"))
                                        .with_note(format!("goal: {goal}"))
                                }));
                            }
                        }
                    }
                    other => {
                        return Err(Diag::error(
                            "F401",
                            *span,
                            format!("unknown proof tactic `{other}`"),
                        ));
                    }
                },

                ProofStep::Sorry(span) => {
                    if !opts.allow_sorry {
                        return Err(Diag::error(
                            "F402",
                            *span,
                            "unverified `sorry` is forbidden in verified proofs",
                        ));
                    }
                    *sorry_count += 1;
                    obligations.push(format!("{label_prefix} [SORRY - UNVERIFIED AXIOM]"));
                    closed = true;
                }
            }
        }

        Ok(closed)
    }

    pub(super) fn instantiate_lemma(
        &self,
        name: &str,
        args: &[Expr],
        span: Span,
    ) -> Result<(Formula, Formula), (Span, String)> {
        let revealed;
        let thm = if let Some(spec) = name.strip_prefix(REVEAL_PREFIX) {
            revealed = reveal_lemma(spec, &self.specs).map_err(|m| (span, m))?;
            Some(&revealed)
        } else {
            self.theorems.get(name)
        };
        let Some(thm) = thm else {
            return Err((
                span,
                format!("unknown or forward/circular lemma `{name}` (lemmas must be declared and proven before use)"),
            ));
        };
        if args.len() != thm.params.len() {
            return Err((
                span,
                format!(
                    "lemma `{name}` expects {} argument(s), got {}",
                    thm.params.len(),
                    args.len()
                ),
            ));
        }

        let mut domain_checks: Vec<Formula> = Vec::new();
        let mut scalar_substs: Vec<(String, Term)> = Vec::new();
        let mut slice_substs: Vec<(String, String)> = Vec::new();

        // First the conditions of the spec calls in all arguments, then the ranges. `flint-check-proof`
        // makes them in this order.
        for arg_expr in args {
            self.collect_spec_call_reqs(arg_expr, &mut domain_checks)
                .map_err(|m| (arg_expr.span, m))?;
        }
        for ((pname, pkind), arg_expr) in thm.params.iter().zip(args.iter()) {
            match pkind {
                ParamKind::Scalar { lo, hi, .. } => {
                    let t = self.lift_term(arg_expr).map_err(|m| (arg_expr.span, m))?;
                    domain_checks.push(Formula::Ge(t.clone(), Term::big(lo.clone())));
                    domain_checks.push(Formula::Le(t.clone(), Term::big(hi.clone())));
                    scalar_substs.push((pname.clone(), t));
                }
                ParamKind::Slice | ParamKind::Array(_) => {
                    let ExprKind::Var(arg_arr) = &arg_expr.kind else {
                        return Err((
                            arg_expr.span,
                            format!("slice/array lemma argument for `{pname}` must be a named variable"),
                        ));
                    };
                    if let ParamKind::Array(expected_len) = pkind {
                        domain_checks.push(Formula::Eq(
                            self.arr_len_term(arg_arr),
                            Term::int(*expected_len as i128),
                        ));
                    }
                    slice_substs.push((pname.clone(), arg_arr.clone()));
                }
                ParamKind::Struct(_) | ParamKind::Enum(_) | ParamKind::TypeParam(_) => {
                    return Err((
                        span,
                        format!("lemma `{name}` struct/enum parameter `{pname}` is not yet supported in `use_lemma`"),
                    ));
                }
            }
        }

        // Simultaneous capture-safe substitution via temporary fresh names
        let subst_all = |mut f: Formula| -> Formula {
            for (i, (pname, _)) in scalar_substs.iter().enumerate() {
                f = f.subst(pname, &Term::var(format!("__lemma_tmp_s{i}")));
            }
            for (i, (pname, _)) in slice_substs.iter().enumerate() {
                f = f.subst_slice(pname, &format!("__lemma_tmp_a{i}"));
            }
            for (i, (_, t)) in scalar_substs.iter().enumerate() {
                f = f.subst(&format!("__lemma_tmp_s{i}"), t);
            }
            for (i, (_, arr)) in slice_substs.iter().enumerate() {
                f = f.subst_slice(&format!("__lemma_tmp_a{i}"), arr);
            }
            f
        };

        let mut reqs = domain_checks;
        for r in &thm.requires {
            reqs.push(subst_all(r.clone()));
        }
        let ens: Vec<Formula> = thm.ensures.iter().map(|e| subst_all(e.clone())).collect();
        Ok((Formula::and(reqs), Formula::and(ens)))
    }
}
