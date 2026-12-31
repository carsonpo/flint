use super::*;
use crate::logic::Term;

#[test]
fn contradictory_requires_is_unsat() {
    let dom = vec![
        Formula::Ge(Term::var("n"), Term::int(0)),
        Formula::Le(Term::var("n"), Term::int(u64::MAX as i128)),
    ];
    let reqs = vec![
        Formula::Gt(Term::var("n"), Term::int(5)),
        Formula::Lt(Term::var("n"), Term::int(3)),
    ];
    assert!(matches!(
        check_requires_satisfiable(&dom, &reqs, &BTreeMap::new()),
        ReqSatResult::Unsat(_)
    ));
}

#[test]
fn satisfiable_lia_and_forall_are_sat() {
    let dom = vec![
        Formula::Ge(Term::Len("xs".into()), Term::int(0)),
        Formula::Le(Term::Len("xs".into()), Term::int(u64::MAX as i128)),
        Formula::Ge(Term::var("n"), Term::int(0)),
        Formula::Le(Term::var("n"), Term::int(u64::MAX as i128)),
    ];
    let mut ab = BTreeMap::new();
    ab.insert("xs".into(), (BigInt::zero(), BigInt::from_i128(255)));
    let reqs = vec![
        Formula::Ge(Term::var("n"), Term::int(2)),
        Formula::Eq(Term::Len("xs".into()), Term::var("n")),
        Formula::Forall {
            var: "k".into(),
            lo: Term::int(0),
            hi: Term::var("n"),
            body: Box::new(Formula::Lt(
                Term::Select { arr: "xs".into(), idx: Box::new(Term::var("k")) },
                Term::int(128),
            )),
        },
    ];
    assert_eq!(check_requires_satisfiable(&dom, &reqs, &ab), ReqSatResult::Sat);
}

#[test]
fn undecidable_nonlinear_is_unknown() {
    let dom = vec![
        Formula::Ge(Term::var("x"), Term::int(0)),
        Formula::Le(Term::var("x"), Term::int(u64::MAX as i128)),
    ];
    let reqs = vec![Formula::Eq(
        Term::mul(Term::var("x"), Term::var("x")),
        Term::int(2),
    )];
    assert!(matches!(
        check_requires_satisfiable(&dom, &reqs, &BTreeMap::new()),
        ReqSatResult::Unknown(_)
    ));
}

#[test]
fn forall_select_index_contradictions_are_unsat() {
    let u64_max = Term::int(u64::MAX as i128);
    let dom_xs_i = vec![
        Formula::Ge(Term::Len("xs".into()), Term::int(0)),
        Formula::Le(Term::Len("xs".into()), u64_max.clone()),
        Formula::Ge(Term::var("i"), Term::int(0)),
        Formula::Le(Term::var("i"), u64_max.clone()),
    ];
    // 1. forall k in 0..xs.len: xs[k] > 0  AND  i < xs.len && xs[i] == 0
    let reqs1 = vec![
        Formula::Forall {
            var: "k".into(),
            lo: Term::int(0),
            hi: Term::Len("xs".into()),
            body: Box::new(Formula::Gt(
                Term::Select { arr: "xs".into(), idx: Box::new(Term::var("k")) },
                Term::int(0),
            )),
        },
        Formula::and(vec![
            Formula::Lt(Term::var("i"), Term::Len("xs".into())),
            Formula::Eq(
                Term::Select { arr: "xs".into(), idx: Box::new(Term::var("i")) },
                Term::int(0),
            ),
        ]),
    ];
    assert!(matches!(
        check_requires_satisfiable(&dom_xs_i, &reqs1, &BTreeMap::new()),
        ReqSatResult::Unsat(_)
    ));

    // 2. forall k in 0..n: a[k] < 10  AND  0 <= j && j < n && a[j] >= 10
    let dom_n_j = vec![
        Formula::Ge(Term::var("n"), Term::int(0)),
        Formula::Le(Term::var("n"), u64_max.clone()),
        Formula::Ge(Term::var("j"), Term::int(0)),
        Formula::Le(Term::var("j"), u64_max.clone()),
    ];
    let reqs2 = vec![
        Formula::Forall {
            var: "k".into(),
            lo: Term::int(0),
            hi: Term::var("n"),
            body: Box::new(Formula::Lt(
                Term::Select { arr: "a".into(), idx: Box::new(Term::var("k")) },
                Term::int(10),
            )),
        },
        Formula::and(vec![
            Formula::Le(Term::int(0), Term::var("j")),
            Formula::Lt(Term::var("j"), Term::var("n")),
            Formula::Ge(
                Term::Select { arr: "a".into(), idx: Box::new(Term::var("j")) },
                Term::int(10),
            ),
        ]),
    ];
    assert!(matches!(
        check_requires_satisfiable(&dom_n_j, &reqs2, &BTreeMap::new()),
        ReqSatResult::Unsat(_)
    ));

    // 3. Shifted index: forall k in 0..n: a[base + k] == 1  AND  base <= j && j < base + n && a[j] == 2
    let dom_shifted = vec![
        Formula::Ge(Term::var("n"), Term::int(0)),
        Formula::Le(Term::var("n"), u64_max.clone()),
        Formula::Ge(Term::var("base"), Term::int(0)),
        Formula::Le(Term::var("base"), u64_max.clone()),
        Formula::Ge(Term::var("j"), Term::int(0)),
        Formula::Le(Term::var("j"), u64_max.clone()),
        Formula::Ge(Term::var("i"), Term::int(0)),
        Formula::Le(Term::var("i"), u64_max),
    ];
    let reqs3 = vec![
        Formula::Forall {
            var: "k".into(),
            lo: Term::int(0),
            hi: Term::var("n"),
            body: Box::new(Formula::Eq(
                Term::Select {
                    arr: "a".into(),
                    idx: Box::new(Term::add(Term::var("base"), Term::var("k"))),
                },
                Term::int(1),
            )),
        },
        Formula::and(vec![
            Formula::Le(Term::var("base"), Term::var("j")),
            Formula::Lt(Term::var("j"), Term::add(Term::var("base"), Term::var("n"))),
            Formula::Eq(
                Term::Select { arr: "a".into(), idx: Box::new(Term::var("j")) },
                Term::int(2),
            ),
        ]),
    ];
    assert!(matches!(
        check_requires_satisfiable(&dom_shifted, &reqs3, &BTreeMap::new()),
        ReqSatResult::Unsat(_)
    ));

    // 4. Shifted index with explicit offset in QF select:
    //    forall k in 0..n: a[base + k] > 0  AND  0 <= i && i < n && a[base + i] == 0
    let reqs4 = vec![
        Formula::Forall {
            var: "k".into(),
            lo: Term::int(0),
            hi: Term::var("n"),
            body: Box::new(Formula::Gt(
                Term::Select {
                    arr: "a".into(),
                    idx: Box::new(Term::add(Term::var("base"), Term::var("k"))),
                },
                Term::int(0),
            )),
        },
        Formula::and(vec![
            Formula::Le(Term::int(0), Term::var("i")),
            Formula::Lt(Term::var("i"), Term::var("n")),
            Formula::Eq(
                Term::Select {
                    arr: "a".into(),
                    idx: Box::new(Term::add(Term::var("base"), Term::var("i"))),
                },
                Term::int(0),
            ),
        ]),
    ];
    assert!(matches!(
        check_requires_satisfiable(&dom_shifted, &reqs4, &BTreeMap::new()),
        ReqSatResult::Unsat(_)
    ));

    // 5. Reversed index: forall k in 0..n: a[n - 1 - k] > 0  AND  0 <= j && j < n && a[j] == 0
    let reqs5 = vec![
        Formula::Forall {
            var: "k".into(),
            lo: Term::int(0),
            hi: Term::var("n"),
            body: Box::new(Formula::Gt(
                Term::Select {
                    arr: "a".into(),
                    idx: Box::new(Term::sub(
                        Term::sub(Term::var("n"), Term::int(1)),
                        Term::var("k"),
                    )),
                },
                Term::int(0),
            )),
        },
        Formula::and(vec![
            Formula::Le(Term::int(0), Term::var("j")),
            Formula::Lt(Term::var("j"), Term::var("n")),
            Formula::Eq(
                Term::Select { arr: "a".into(), idx: Box::new(Term::var("j")) },
                Term::int(0),
            ),
        ]),
    ];
    assert!(matches!(
        check_requires_satisfiable(&dom_n_j, &reqs5, &BTreeMap::new()),
        ReqSatResult::Unsat(_)
    ));
}

#[test]
fn forall_select_satisfiable_and_out_of_range_controls() {
    let u64_max = Term::int(u64::MAX as i128);
    let dom = vec![
        Formula::Ge(Term::var("n"), Term::int(0)),
        Formula::Le(Term::var("n"), u64_max.clone()),
        Formula::Ge(Term::var("i"), Term::int(0)),
        Formula::Le(Term::var("i"), u64_max.clone()),
        Formula::Ge(Term::var("x"), Term::int(0)),
        Formula::Le(Term::var("x"), u64_max),
    ];

    // Satisfiable: forall k in 0..n: a[k] > 0  AND  i < n && a[i] > 5
    let sat_in_range = vec![
        Formula::Forall {
            var: "k".into(),
            lo: Term::int(0),
            hi: Term::var("n"),
            body: Box::new(Formula::Gt(
                Term::Select { arr: "a".into(), idx: Box::new(Term::var("k")) },
                Term::int(0),
            )),
        },
        Formula::and(vec![
            Formula::Lt(Term::var("i"), Term::var("n")),
            Formula::Gt(
                Term::Select { arr: "a".into(), idx: Box::new(Term::var("i")) },
                Term::int(5),
            ),
        ]),
    ];
    assert_eq!(
        check_requires_satisfiable(&dom, &sat_in_range, &BTreeMap::new()),
        ReqSatResult::Sat
    );

    // Satisfiable (out of range): forall k in 0..n: a[k] > 0  AND  i >= n && a[i] == 0
    let sat_out_of_range = vec![
        Formula::Forall {
            var: "k".into(),
            lo: Term::int(0),
            hi: Term::var("n"),
            body: Box::new(Formula::Gt(
                Term::Select { arr: "a".into(), idx: Box::new(Term::var("k")) },
                Term::int(0),
            )),
        },
        Formula::and(vec![
            Formula::Ge(Term::var("i"), Term::var("n")),
            Formula::Eq(
                Term::Select { arr: "a".into(), idx: Box::new(Term::var("i")) },
                Term::int(0),
            ),
        ]),
    ];
    assert_eq!(
        check_requires_satisfiable(&dom, &sat_out_of_range, &BTreeMap::new()),
        ReqSatResult::Sat
    );

    // Soundness check bypassing constructive SAT (via nonlinear `x * x == 2`):
    // out-of-range `i >= n && a[i] == 0` MUST NOT be falsely instantiated as UNSAT!
    let mut unknown_out_of_range = sat_out_of_range;
    unknown_out_of_range.push(Formula::Eq(
        Term::mul(Term::var("x"), Term::var("x")),
        Term::int(2),
    ));
    assert!(matches!(
        check_requires_satisfiable(&dom, &unknown_out_of_range, &BTreeMap::new()),
        ReqSatResult::Unknown(_)
    ));
}
