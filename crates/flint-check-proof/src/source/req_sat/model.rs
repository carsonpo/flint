use super::eval::{BigModel, eval_formula_big, eval_term_big, verify_big_model};
use super::lia::solve_lia_big_model;
use super::{MAX_FORALL_EVAL_SPAN, collect_atoms_in_lin};
use crate::{Atom, BigInt, BinOp, CmpOp, Formula, LinExpr, Term, lin_to_term, simp_f, term_to_lin};
use std::collections::{BTreeMap, BTreeSet};

const MAX_SAT_BRANCHES: usize = 160;
const MAX_FORALL_UNROLL_EACH: i128 = 16;
const MAX_FORALL_UNROLL_TOTAL: i128 = 32;
const MAX_UNROLL_DEPTH: u8 = 12;
const MAX_CONGRUENCE_SPLITS: u8 = 16;
const MAX_NL_PINS: u8 = 8;

// ─── Constructive DPLL(T) + Small-Forall Unrolling + Lazy Congruence Search ──────────

struct SatBranch {
    formulas: Vec<Formula>,
    unroll_depth: u8,
    cong_splits: u8,
    nl_pins: u8,
}

fn select_depth_big(a: &Atom) -> usize {
    fn ld(l: &LinExpr) -> usize {
        l.coeffs.keys().map(select_depth_big).max().unwrap_or(0)
    }
    match a {
        Atom::Select { idx, .. } => 1 + ld(idx),
        Atom::Ite { then_l, else_l, .. } => ld(then_l).max(ld(else_l)),
        Atom::DivConst { num, .. } | Atom::ModConst { num, .. } => ld(num),
        Atom::DivVar { num, denom }
        | Atom::ModVar { num, denom }
        | Atom::MulVar { lhs: num, rhs: denom }
        | Atom::BitAnd { lhs: num, rhs: denom }
        | Atom::BitOr { lhs: num, rhs: denom }
        | Atom::BitXor { lhs: num, rhs: denom }
        | Atom::Shl { lhs: num, shift: denom }
        | Atom::Shr { lhs: num, shift: denom } => ld(num).max(ld(denom)),
        Atom::RangeCount { needle, lo, hi, .. } => ld(needle).max(ld(lo)).max(ld(hi)),
        Atom::RangeProd { lo, hi, .. } => ld(lo).max(ld(hi)),
        Atom::Uninterp { args, .. } => args.iter().map(ld).max().unwrap_or(0),
        Atom::Var(_) | Atom::Len(_) => 0,
    }
}

fn clamp_big(v: BigInt, lo: &BigInt, hi: &BigInt) -> BigInt {
    if &v < lo {
        lo.clone()
    } else if &v > hi {
        hi.clone()
    } else {
        v
    }
}

fn collect_vars_and_lens_big(
    all_hyps: &[Formula],
    vars: &mut BTreeSet<String>,
    lens: &mut BTreeSet<String>,
) {
    for h in all_hyps {
        h.free_vars(vars);
        h.slices(lens);
    }
}

enum BigEvalOutcome {
    Verified,
    SelectCollision { arr: String, idx1: LinExpr, idx2: LinExpr },
    NonlinearPin(Vec<Formula>),
    Failed(BigModel),
}

pub(super) fn find_big_model(
    all_hyps: &[Formula],
    arr_bounds: &BTreeMap<String, (BigInt, BigInt)>,
) -> bool {
    let mut base_vars = BTreeSet::new();
    let mut base_lens = BTreeSet::new();
    collect_vars_and_lens_big(all_hyps, &mut base_vars, &mut base_lens);

    let mut sk_counter = 0usize;
    let mut worklist = vec![SatBranch {
        formulas: all_hyps.to_vec(),
        unroll_depth: 0,
        cong_splits: 0,
        nl_pins: 0,
    }];
    let mut budget = MAX_SAT_BRANCHES;

    while let Some(branch) = worklist.pop() {
        if budget == 0 {
            break;
        }
        budget -= 1;

        let mut atoms: Vec<Formula> = Vec::new();
        let mut foralls: Vec<(String, Term, Term, Formula)> = Vec::new();
        let mut first_split: Option<Vec<Formula>> = None;
        let mut rest_after_split: Vec<Formula> = Vec::new();
        let mut dead = false;

        let mut stack: Vec<Formula> = branch.formulas.into_iter().rev().collect();
        while let Some(cur) = stack.pop() {
            let cur = simp_f(&cur);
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
                    stack.push(Formula::or_f(vec![simp_f(&Formula::not_f(*a)), simp_f(&b)]));
                }
                Formula::Or(sub) => {
                    if first_split.is_none() {
                        first_split = Some(sub);
                    } else {
                        rest_after_split.push(Formula::Or(sub));
                    }
                }
                Formula::Cmp(CmpOp::Ne, a, b) => {
                    let split = vec![
                        Formula::Cmp(CmpOp::Lt, a.clone(), b.clone()),
                        Formula::Cmp(CmpOp::Gt, a, b),
                    ];
                    if first_split.is_none() {
                        first_split = Some(split);
                    } else {
                        rest_after_split.push(Formula::Or(split));
                    }
                }
                Formula::Not(inner) => match *inner {
                    Formula::Forall { var, lo, hi, body } => {
                        sk_counter += 1;
                        let sk = format!("__sat_sk_{sk_counter}");
                        let sk_t = Term::Var(sk);
                        stack.push(simp_f(&Formula::not_f(body.subst(&var, &sk_t))));
                        stack.push(Formula::Cmp(CmpOp::Lt, sk_t.clone(), hi));
                        stack.push(Formula::Cmp(CmpOp::Le, lo, sk_t));
                    }
                    other => {
                        let neg = simp_f(&Formula::not_f(other));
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
                        sk_counter += 1;
                        sk = format!("__sat_sk_{sk_counter}");
                        if !base_vars.contains(&sk) {
                            break;
                        }
                    }
                    let sk_t = Term::Var(sk);
                    stack.push(simp_f(&body.subst(&var, &sk_t)));
                    stack.push(Formula::Cmp(CmpOp::Lt, sk_t.clone(), hi));
                    stack.push(Formula::Cmp(CmpOp::Le, lo, sk_t));
                }
                Formula::Forall { var, lo, hi, body } => foralls.push((var, lo, hi, *body)),
                other => atoms.push(other),
            }
        }
        if dead {
            continue;
        }

        if let Some(disj) = first_split {
            let mut base = atoms;
            for (v, lo, hi, b) in foralls {
                base.push(Formula::Forall { var: v, lo, hi, body: Box::new(b) });
            }
            base.extend(rest_after_split);
            for alt in disj.into_iter().rev() {
                let mut next = base.clone();
                next.push(alt);
                worklist.push(SatBranch {
                    formulas: next,
                    unroll_depth: branch.unroll_depth,
                    cong_splits: branch.cong_splits,
                    nl_pins: branch.nl_pins,
                });
            }
            continue;
        }

        let mut eqs: Vec<LinExpr> = Vec::new();
        let mut les: Vec<LinExpr> = Vec::new();
        for at in &atoms {
            if let Formula::Cmp(op, a, b) = at {
                let (la, lb) = (term_to_lin(a), term_to_lin(b));
                match op {
                    CmpOp::Eq => eqs.push(la.sub(&lb)),
                    CmpOp::Le => les.push(la.sub(&lb)),
                    CmpOp::Lt => les.push(la.sub(&lb).add(&LinExpr::i(1))),
                    CmpOp::Ge => les.push(lb.sub(&la)),
                    CmpOp::Gt => les.push(lb.sub(&la).add(&LinExpr::i(1))),
                    CmpOp::Ne => {}
                }
            }
        }

        let mut all_atoms = BTreeSet::new();
        for e in &eqs {
            collect_atoms_in_lin(e, &mut all_atoms);
        }
        for l in &les {
            collect_atoms_in_lin(l, &mut all_atoms);
        }

        if let Some(Atom::Ite { cond, then_l, else_l }) =
            all_atoms.iter().find(|a| matches!(a, Atom::Ite { .. })).cloned()
        {
            let ite_t = Term::Ite(
                Box::new(cond.clone()),
                Box::new(lin_to_term(&then_l)),
                Box::new(lin_to_term(&else_l)),
            );
            let mut base = atoms;
            for (v, lo, hi, b) in foralls {
                base.push(Formula::Forall { var: v, lo, hi, body: Box::new(b) });
            }
            let mut b_false = base.clone();
            b_false.push(Formula::not_f(cond.clone()));
            b_false.push(Formula::Cmp(CmpOp::Eq, ite_t.clone(), lin_to_term(&else_l)));
            worklist.push(SatBranch {
                formulas: b_false,
                unroll_depth: branch.unroll_depth,
                cong_splits: branch.cong_splits,
                nl_pins: branch.nl_pins,
            });
            let mut b_true = base;
            b_true.push(cond);
            b_true.push(Formula::Cmp(CmpOp::Eq, ite_t, lin_to_term(&then_l)));
            worklist.push(SatBranch {
                formulas: b_true,
                unroll_depth: branch.unroll_depth,
                cong_splits: branch.cong_splits,
                nl_pins: branch.nl_pins,
            });
            continue;
        }

        let mut extra_eqs = Vec::new();
        let mut extra_les = Vec::new();
        for a in &all_atoms {
            match a {
                Atom::Select { arr, .. } => {
                    if let Some((lo, hi)) = arr_bounds.get(arr) {
                        let s = LinExpr::atom(a.clone());
                        extra_les.push(LinExpr::from_c(lo.clone()).sub(&s));
                        extra_les.push(s.sub(&LinExpr::from_c(hi.clone())));
                    }
                }
                Atom::DivConst { num, denom } if denom.is_pos() => {
                    let q = LinExpr::atom(a.clone());
                    let r = LinExpr::atom(Atom::ModConst { num: num.clone(), denom: denom.clone() });
                    extra_les.push(num.neg());
                    extra_eqs.push(num.sub(&q.scale(denom)).sub(&r));
                    extra_les.push(r.neg());
                    extra_les.push(r.sub(&LinExpr::from_c(denom.sub(&BigInt::one()))));
                }
                Atom::ModConst { num, denom } if denom.is_pos() => {
                    let r = LinExpr::atom(a.clone());
                    let q = LinExpr::atom(Atom::DivConst { num: num.clone(), denom: denom.clone() });
                    extra_les.push(num.neg());
                    extra_eqs.push(num.sub(&q.scale(denom)).sub(&r));
                    extra_les.push(r.neg());
                    extra_les.push(r.sub(&LinExpr::from_c(denom.sub(&BigInt::one()))));
                }
                _ => {}
            }
        }
        eqs.extend(extra_eqs);
        les.extend(extra_les);

        let try_eval = |vals: &BTreeMap<Atom, BigInt>| -> BigEvalOutcome {
            let mut m = BigModel::default();
            for v in &base_vars {
                m.vars.insert(v.clone(), BigInt::zero());
            }
            for l in &base_lens {
                m.lens.insert(l.clone(), BigInt::zero());
            }
            for (arr, (lo, hi)) in arr_bounds {
                m.arr_defaults.insert(arr.clone(), clamp_big(BigInt::zero(), lo, hi));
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

            let mut selects: Vec<(&String, &LinExpr, &BigInt)> = Vec::new();
            for (at, v) in vals {
                if let Atom::Select { arr, idx } = at {
                    selects.push((arr, idx, v));
                }
            }
            selects.sort_by_key(|(arr, idx, _)| {
                select_depth_big(&Atom::Select {
                    arr: (*arr).clone(),
                    idx: (*idx).clone(),
                })
            });

            let mut seen_idx: BTreeMap<(String, BigInt), (LinExpr, BigInt)> = BTreeMap::new();
            let env = BTreeMap::new();
            for (arr, idx, v) in selects {
                let Some(iv) = eval_term_big(&m, &lin_to_term(idx), &env) else {
                    continue;
                };
                if let Some((prev_idx, prev_v)) = seen_idx.get(&(arr.clone(), iv.clone())) {
                    if prev_v != v {
                        return BigEvalOutcome::SelectCollision {
                            arr: arr.clone(),
                            idx1: prev_idx.clone(),
                            idx2: idx.clone(),
                        };
                    }
                } else {
                    seen_idx.insert((arr.clone(), iv.clone()), (idx.clone(), v.clone()));
                    m.arr_overrides.entry(arr.clone()).or_default().insert(iv, v.clone());
                }
            }

            if verify_big_model(&m, all_hyps, arr_bounds) {
                return BigEvalOutcome::Verified;
            }

            let const_arrs: Vec<String> = arr_bounds
                .keys()
                .filter(|a| m.is_const_array(a))
                .cloned()
                .collect();
            if !const_arrs.is_empty() && const_arrs.len() <= 4 {
                for cand in [1i128, 128, 255] {
                    let mut m2 = m.clone();
                    let mut changed = false;
                    for arr in &const_arrs {
                        let (lo, hi) = arr_bounds.get(arr).unwrap();
                        let v = clamp_big(BigInt::from_i128(cand), lo, hi);
                        if m2.arr_defaults.get(arr) != Some(&v) {
                            m2.arr_defaults.insert(arr.clone(), v);
                            changed = true;
                        }
                    }
                    if changed && verify_big_model(&m2, all_hyps, arr_bounds) {
                        return BigEvalOutcome::Verified;
                    }
                }
            }

            for (at, v) in vals {
                match at {
                    Atom::MulVar { lhs, rhs } => {
                        if let (Some(vl), Some(vr)) = (
                            eval_term_big(&m, &lin_to_term(lhs), &env),
                            eval_term_big(&m, &lin_to_term(rhs), &env),
                        ) {
                            if &vl.mul(&vr) != v {
                                let lt = lin_to_term(lhs);
                                let rt = lin_to_term(rhs);
                                return BigEvalOutcome::NonlinearPin(vec![
                                    Formula::Cmp(CmpOp::Eq, lt.clone(), Term::Int(vl.clone())),
                                    Formula::Cmp(
                                        CmpOp::Eq,
                                        Term::Bin(BinOp::Mul, Box::new(lt), Box::new(rt.clone())),
                                        Term::Bin(BinOp::Mul, Box::new(Term::Int(vl)), Box::new(rt)),
                                    ),
                                ]);
                            }
                        }
                    }
                    Atom::DivVar { num, denom } | Atom::ModVar { num, denom } => {
                        if let (Some(vn), Some(vd)) = (
                            eval_term_big(&m, &lin_to_term(num), &env),
                            eval_term_big(&m, &lin_to_term(denom), &env),
                        ) {
                            let td = if vd.is_pos() { vd.clone() } else { BigInt::one() };
                            let exact = if vd.is_pos() && !vn.is_neg() {
                                let (q, r) = vn.div_rem_pos(&vd);
                                Some(if matches!(at, Atom::DivVar { .. }) { q } else { r })
                            } else {
                                None
                            };
                            if exact.as_ref() != Some(v) {
                                let nt = lin_to_term(num);
                                let dt = lin_to_term(denom);
                                return BigEvalOutcome::NonlinearPin(vec![
                                    Formula::Cmp(CmpOp::Eq, dt.clone(), Term::Int(td.clone())),
                                    Formula::Cmp(
                                        CmpOp::Eq,
                                        Term::Bin(BinOp::Div, Box::new(nt.clone()), Box::new(dt.clone())),
                                        Term::Bin(BinOp::Div, Box::new(nt.clone()), Box::new(Term::Int(td.clone()))),
                                    ),
                                    Formula::Cmp(
                                        CmpOp::Eq,
                                        Term::Bin(BinOp::Mod, Box::new(nt.clone()), Box::new(dt)),
                                        Term::Bin(BinOp::Mod, Box::new(nt), Box::new(Term::Int(td))),
                                    ),
                                ]);
                            }
                        }
                    }
                    _ => {}
                }
            }

            BigEvalOutcome::Failed(m)
        };

        if !foralls.is_empty() {
            let mut empty_les = les.clone();
            for (_, lo, hi, _) in &foralls {
                empty_les.push(term_to_lin(hi).sub(&term_to_lin(lo)));
            }
            if let Some(vals) = solve_lia_big_model(&eqs, &empty_les) {
                match try_eval(&vals) {
                    BigEvalOutcome::Verified => return true,
                    BigEvalOutcome::SelectCollision { arr, idx1, idx2 }
                        if branch.cong_splits < MAX_CONGRUENCE_SPLITS =>
                    {
                        push_cong_splits_big(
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
                    BigEvalOutcome::NonlinearPin(pins) if branch.nl_pins < MAX_NL_PINS => {
                        push_pins_big(
                            &mut worklist,
                            &atoms,
                            &foralls,
                            pins,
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

        let mut lias_to_try = vec![les.clone()];
        if !foralls.is_empty() {
            for cap in [2i128, 4i128] {
                let mut probe = les.clone();
                for (_, lo, hi, _) in &foralls {
                    probe.push(term_to_lin(hi).sub(&term_to_lin(lo)).sub(&LinExpr::i(cap)));
                }
                lias_to_try.push(probe);
            }
        }

        for cand_les in lias_to_try {
            let Some(vals) = solve_lia_big_model(&eqs, &cand_les) else {
                continue;
            };
            match try_eval(&vals) {
                BigEvalOutcome::Verified => return true,
                BigEvalOutcome::SelectCollision { arr, idx1, idx2 }
                    if branch.cong_splits < MAX_CONGRUENCE_SPLITS =>
                {
                    push_cong_splits_big(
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
                BigEvalOutcome::NonlinearPin(pins) if branch.nl_pins < MAX_NL_PINS => {
                    push_pins_big(
                        &mut worklist,
                        &atoms,
                        &foralls,
                        pins,
                        branch.unroll_depth,
                        branch.cong_splits,
                        branch.nl_pins + 1,
                    );
                    break;
                }
                BigEvalOutcome::Failed(m) => {
                    if !foralls.is_empty() && branch.unroll_depth < MAX_UNROLL_DEPTH {
                        let env = BTreeMap::new();
                        let one = BigInt::one();
                        // Tiny concrete `forall` ranges (`total <= 8`): unroll directly without `Implies` overhead.
                        let mut small_ranges = Vec::with_capacity(foralls.len());
                        let mut small_total = 0i128;
                        let mut can_small = true;
                        for (_, lo, hi, _) in &foralls {
                            let (Some(lv), Some(hv)) =
                                (eval_term_big(&m, lo, &env), eval_term_big(&m, hi, &env))
                            else {
                                can_small = false;
                                break;
                            };
                            let span = if hv > lv {
                                match hv.sub(&lv).to_i128() {
                                    Some(s) if s <= 8 => s,
                                    _ => {
                                        can_small = false;
                                        break;
                                    }
                                }
                            } else {
                                0
                            };
                            small_total += span;
                            if small_total > 8 {
                                can_small = false;
                                break;
                            }
                            small_ranges.push((lv, hv));
                        }
                        if can_small && small_total > 0 {
                            let mut next_fs = atoms.clone();
                            for ((var, lo, hi, body), (lv, hv)) in foralls.iter().zip(small_ranges) {
                                next_fs.push(Formula::Cmp(CmpOp::Eq, lo.clone(), Term::Int(lv.clone())));
                                next_fs.push(Formula::Cmp(CmpOp::Eq, hi.clone(), Term::Int(hv.clone())));
                                let mut k = lv;
                                while k < hv {
                                    next_fs.push(body.subst(var, &Term::Int(k.clone())));
                                    k = k.add(&one);
                                }
                            }
                            worklist.push(SatBranch {
                                formulas: next_fs,
                                unroll_depth: branch.unroll_depth + 1,
                                cong_splits: branch.cong_splits,
                                nl_pins: branch.nl_pins,
                            });
                            break;
                        }
                        // Otherwise, CEGAR `forall` instantiation: add ONLY the first concrete failing
                        // index `k` as a sound guarded implication `(lo <= k && k < hi) => body[var := k]`.
                        let mut cegar_insts: Vec<Formula> = Vec::new();
                        for (var, lo, hi, body) in &foralls {
                            let (Some(lv), Some(hv)) =
                                (eval_term_big(&m, lo, &env), eval_term_big(&m, hi, &env))
                            else {
                                continue;
                            };
                            if lv < hv && hv.sub(&lv).to_i128().is_some_and(|s| s <= MAX_FORALL_EVAL_SPAN) {
                                let mut inner_env = BTreeMap::new();
                                let mut k = lv;
                                while k < hv {
                                    inner_env.insert(var.clone(), k.clone());
                                    if eval_formula_big(&m, body, &inner_env) == Some(false) {
                                        let kt = Term::Int(k);
                                        let guard = Formula::and_f(vec![
                                            Formula::Cmp(CmpOp::Le, lo.clone(), kt.clone()),
                                            Formula::Cmp(CmpOp::Lt, kt.clone(), hi.clone()),
                                        ]);
                                        cegar_insts.push(simp_f(&Formula::Implies(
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
                            worklist.push(SatBranch {
                                formulas: next_fs,
                                unroll_depth: branch.unroll_depth + 1,
                                cong_splits: branch.cong_splits,
                                nl_pins: branch.nl_pins,
                            });
                            break;
                        }
                        let mut ranges = Vec::with_capacity(foralls.len());
                        let mut total = 0i128;
                        let mut ok = true;
                        for (_, lo, hi, _) in &foralls {
                            let (Some(lv), Some(hv)) =
                                (eval_term_big(&m, lo, &env), eval_term_big(&m, hi, &env))
                            else {
                                ok = false;
                                break;
                            };
                            let span = if hv > lv {
                                match hv.sub(&lv).to_i128() {
                                    Some(s) if s <= MAX_FORALL_UNROLL_EACH => s,
                                    _ => {
                                        ok = false;
                                        break;
                                    }
                                }
                            } else {
                                0
                            };
                            total += span;
                            if total > MAX_FORALL_UNROLL_TOTAL {
                                ok = false;
                                break;
                            }
                            ranges.push((lv, hv));
                        }
                        if ok && total > 0 {
                            let mut next_fs = atoms.clone();
                            for ((var, lo, hi, body), (lv, hv)) in foralls.iter().zip(ranges) {
                                next_fs.push(Formula::Cmp(CmpOp::Eq, lo.clone(), Term::Int(lv.clone())));
                                next_fs.push(Formula::Cmp(CmpOp::Eq, hi.clone(), Term::Int(hv.clone())));
                                let mut k = lv;
                                while k < hv {
                                    next_fs.push(body.subst(var, &Term::Int(k.clone())));
                                    k = k.add(&one);
                                }
                            }
                            worklist.push(SatBranch {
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

#[allow(clippy::too_many_arguments)]
fn push_cong_splits_big(
    worklist: &mut Vec<SatBranch>,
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
    let s1 = Term::Select(arr.to_string(), Box::new(t1.clone()));
    let s2 = Term::Select(arr.to_string(), Box::new(t2.clone()));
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
    b_gt.push(Formula::Cmp(CmpOp::Gt, t1.clone(), t2.clone()));
    worklist.push(SatBranch { formulas: b_gt, unroll_depth, cong_splits, nl_pins });

    let mut b_lt = base.clone();
    b_lt.push(Formula::Cmp(CmpOp::Lt, t1.clone(), t2.clone()));
    worklist.push(SatBranch { formulas: b_lt, unroll_depth, cong_splits, nl_pins });

    let mut b_eq = base;
    b_eq.push(Formula::Cmp(CmpOp::Eq, t1, t2));
    b_eq.push(Formula::Cmp(CmpOp::Eq, s1, s2));
    worklist.push(SatBranch { formulas: b_eq, unroll_depth, cong_splits, nl_pins });
}

fn push_pins_big(
    worklist: &mut Vec<SatBranch>,
    atoms: &[Formula],
    foralls: &[(String, Term, Term, Formula)],
    pins: Vec<Formula>,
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
    next.extend(pins);
    worklist.push(SatBranch { formulas: next, unroll_depth, cong_splits, nl_pins });
}
