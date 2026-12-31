use super::*;

#[test]
fn omega_proves_valid_and_rejects_invalid_lia() {
    let x = Term::var("x");
    let lo = Term::var("lo");
    let hi = Term::var("hi");
    // Valid: `lo <= hi && x < lo => lo <= hi`
    assert!(prove(
        &[Formula::Le(lo.clone(), hi.clone()), Formula::Lt(x.clone(), lo.clone())],
        &Formula::Le(lo.clone(), hi.clone())
    )
    .is_ok());
    // Invalid: `lo <= hi` does NOT imply `x <= hi`
    assert!(prove(&[Formula::Le(lo.clone(), hi.clone())], &Formula::Le(x, hi)).is_err());
    // Integer cut: `2*a == 1` is UNSAT over Z
    let a = Term::var("a");
    assert!(prove(
        &[Formula::Eq(Term::mul(Term::int(2), a), Term::int(1))],
        &Formula::False
    )
    .is_ok());
}

#[test]
fn simp_derives_simd16_equivalence_from_1step_unfolding() {
    let i = Term::var("i");
    let len = Term::Len("xs".into());
    let needle = Term::var("needle");
    let total = Term::var("total");

    // Build 16-lane symbolic SIMD sum: Σ_{k=0..15} ite(xs[i+k] == needle, 1, 0)
    let mut lane_sum = Term::int(0);
    for k in 0..16i128 {
        let sel = Term::Select {
            arr: "xs".into(),
            idx: Box::new(Term::add(i.clone(), Term::int(k))),
        };
        lane_sum = Term::add(lane_sum, Term::ite(Formula::Eq(sel, needle.clone()), Term::int(1), Term::int(0)));
    }

    let hyps = vec![
        Formula::Ge(i.clone(), Term::int(0)),
        Formula::Le(i.clone(), len.clone()),
        Formula::Le(Term::add(i.clone(), Term::int(16)), len.clone()),
        Formula::Eq(
            total.clone(),
            Term::RangeCount {
                arr: "xs".into(),
                needle: Box::new(needle.clone()),
                lo: Box::new(Term::int(0)),
                hi: Box::new(i.clone()),
            },
        ),
    ];

    // Exact step `i + 16` MUST prove!
    let good_goal = Formula::Eq(
        Term::add(total.clone(), lane_sum.clone()),
        Term::RangeCount {
            arr: "xs".into(),
            needle: Box::new(needle.clone()),
            lo: Box::new(Term::int(0)),
            hi: Box::new(Term::add(i.clone(), Term::int(16))),
        },
    );
    let cert = prove(&hyps, &good_goal).expect("16-lane step must prove via 16-step unfolding");
    assert!(cert.unfolded_steps >= 16);

    // Wrong stride `i + 15` MUST FAIL!
    let bad_goal = Formula::Eq(
        Term::add(total, lane_sum),
        Term::RangeCount {
            arr: "xs".into(),
            needle: Box::new(needle),
            lo: Box::new(Term::int(0)),
            hi: Box::new(Term::add(i, Term::int(15))),
        },
    );
    assert!(prove(&hyps, &bad_goal).is_err(), "wrong stride 15 must NOT prove!");
}

#[test]
fn forall_extension_instantiation_monotonicity_and_soundness() {
    let k = Term::var("k");
    let j = Term::var("j");
    let lo = Term::var("lo");
    let hi = Term::var("hi");
    let lo2 = Term::var("lo2");
    let hi2 = Term::var("hi2");
    let target = Term::var("target");

    // 1. Range extension: `forall i in 0..k: xs[i] < target` + `xs[k] < target` + `k >= 0`
    //    proves `forall i in 0..k+1: xs[i] < target`
    let fa_k = Formula::forall(
        "i",
        Term::int(0),
        k.clone(),
        Formula::Lt(Term::Select { arr: "xs".into(), idx: Box::new(Term::var("i")) }, target.clone()),
    );
    let fa_k1 = Formula::forall(
        "i",
        Term::int(0),
        Term::add(k.clone(), Term::int(1)),
        Formula::Lt(Term::Select { arr: "xs".into(), idx: Box::new(Term::var("i")) }, target.clone()),
    );
    let at_k = Formula::Lt(Term::Select { arr: "xs".into(), idx: Box::new(k.clone()) }, target.clone());
    assert!(prove(&[Formula::Ge(k.clone(), Term::int(0)), fa_k.clone(), at_k], &fa_k1).is_ok());

    // Off-by-one mutant: WITHOUT `xs[k] < target`, `0..k+1` MUST FAIL!
    assert!(prove(&[Formula::Ge(k.clone(), Term::int(0)), fa_k.clone()], &fa_k1).is_err());

    // 2. Instantiation at in-bounds index `j`: `0 <= j < k` proves `xs[j] < target`
    let at_j = Formula::Lt(Term::Select { arr: "xs".into(), idx: Box::new(j.clone()) }, target.clone());
    assert!(prove(
        &[fa_k.clone(), Formula::Ge(j.clone(), Term::int(0)), Formula::Lt(j.clone(), k.clone())],
        &at_j
    )
    .is_ok());
    // Out-of-bounds mutant (`j <= k` instead of `j < k`) MUST FAIL!
    assert!(prove(
        &[fa_k, Formula::Ge(j.clone(), Term::int(0)), Formula::Le(j, k)],
        &at_j
    )
    .is_err());

    // 3. Monotonicity: `lo <= lo2 && hi2 <= hi` proves subrange
    let fa_wide = Formula::forall(
        "i",
        lo.clone(),
        hi.clone(),
        Formula::Lt(Term::Select { arr: "xs".into(), idx: Box::new(Term::var("i")) }, target.clone()),
    );
    let fa_sub = Formula::forall(
        "i",
        lo2.clone(),
        hi2.clone(),
        Formula::Lt(Term::Select { arr: "xs".into(), idx: Box::new(Term::var("i")) }, target),
    );
    assert!(prove(&[fa_wide.clone(), Formula::Le(lo.clone(), lo2.clone()), Formula::Le(hi2.clone(), hi.clone())], &fa_sub).is_ok());
    // Mutant: missing `hi2 <= hi` MUST FAIL!
    assert!(prove(&[fa_wide, Formula::Le(lo, lo2)], &fa_sub).is_err());
}

#[test]
fn range_count_additivity_symbolic_lanes_and_soundness() {
    let i = Term::var("i");
    let lanes = Term::var("__u8xN_lanes");
    let len = Term::Len("xs".into());
    let needle = Term::var("needle");
    let total = Term::var("total");
    let i_plus_l = Term::add(i.clone(), lanes.clone());

    let hyps = vec![
        Formula::Ge(i.clone(), Term::int(0)),
        Formula::Ge(lanes.clone(), Term::int(1)),
        Formula::Le(lanes.clone(), Term::int(64)),
        Formula::Le(i_plus_l.clone(), len),
        Formula::Eq(
            total.clone(),
            Term::RangeCount {
                arr: "xs".into(),
                needle: Box::new(needle.clone()),
                lo: Box::new(Term::int(0)),
                hi: Box::new(i.clone()),
            },
        ),
    ];

    let chunk_cnt = Term::RangeCount {
        arr: "xs".into(),
        needle: Box::new(needle.clone()),
        lo: Box::new(i.clone()),
        hi: Box::new(i_plus_l.clone()),
    };

    // Exact symbolic lane step `i + lanes` MUST prove!
    let good = Formula::Eq(
        Term::add(total.clone(), chunk_cnt.clone()),
        Term::RangeCount {
            arr: "xs".into(),
            needle: Box::new(needle.clone()),
            lo: Box::new(Term::int(0)),
            hi: Box::new(i_plus_l.clone()),
        },
    );
    assert!(prove(&hyps, &good).is_ok());

    // Off-by-one step `i + lanes - 1` MUST FAIL!
    let bad_m1 = Formula::Eq(
        Term::add(total, chunk_cnt),
        Term::RangeCount {
            arr: "xs".into(),
            needle: Box::new(needle),
            lo: Box::new(Term::int(0)),
            hi: Box::new(Term::sub(i_plus_l, Term::int(1))),
        },
    );
    assert!(prove(&hyps, &bad_m1).is_err());
}
