//! Sound theory axiom checker (all theory rules and congruence verification).

use std::collections::BTreeMap;

use crate::bigint::BigInt;
use crate::check::check_refute_on_facts;
use crate::json::Json;
use crate::lia::{check_eq, check_le, check_lt};
use crate::logic::{
    Atom, BinOp, CmpOp, Formula, LinExpr, Term, atom_to_term, canon_cond, jl, jt, lin_to_term,
    mul_lin, parse_formula, parse_term, simp_f, term_to_lin, term_to_poly,
};

pub(crate) fn check_axioms(
    facts: &mut Vec<(bool, LinExpr)>,
    nes: &[(Term, Term)],
    ab: &BTreeMap<String, (BigInt, BigInt)>,
    axs: &Json<'_>,
) -> Result<(), String> {
    let (zero, one) = (LinExpr::zero(), LinExpr::i(1));
    for ax in axs.a()? {
        match ax.get("k")?.s()? {
            "ne_tighten" => {
                let (x, y) = (jt(ax, "x")?, jt(ax, "y")?);
                if !nes.iter().any(|(a, b)| (a == &x && b == &y) || (a == &y && b == &x)) { return Err("ne_tighten missing Ne".into()); }
                let (lo, hi) = if ax.get("x_le_y")?.b()? { (term_to_lin(&x), term_to_lin(&y)) } else { (term_to_lin(&y), term_to_lin(&x)) };
                check_le(facts, &lo, &hi, ax.get("p")?)?; facts.push((false, lo.sub(&hi).add(&one)));
            }
            "len_nn" => facts.push((false, LinExpr::atom(Atom::Len(ax.get("a")?.s()?.into())).neg())),
            "arr_b" => {
                let arr = ax.get("a")?.s()?; let (lo, hi) = ab.get(arr).ok_or("arr_b unknown")?;
                let s = LinExpr::atom(Atom::Select { arr: arr.into(), idx: jl(ax, "i")? });
                facts.extend([(false, LinExpr::from_c(lo.clone()).sub(&s)), (false, s.sub(&LinExpr::from_c(hi.clone())))]);
            }
            "u64_b" => {
                let n = ax.get("n")?.s()?; if !n.starts_with("__load_u64_le_") { return Err("u64_b bad symbol".into()); }
                let args = ax.get("args")?.a()?.iter().map(|t| Ok(term_to_lin(&parse_term(t)?))).collect::<Result<_, String>>()?;
                let u = LinExpr::atom(Atom::Uninterp { name: n.into(), args });
                facts.extend([(false, u.neg()), (false, u.sub(&LinExpr::i(u64::MAX as i128)))]);
            }
            "dm_c" => {
                let (num, d) = (jl(ax, "n")?, ax.get("d")?.big()?); if !d.is_pos() { return Err("dm_c d <= 0".into()); }
                check_le(facts, &zero, &num, ax.get("p_nn")?)?;
                let (q, r) = (LinExpr::atom(Atom::DivConst { num: num.clone(), denom: d.clone() }), LinExpr::atom(Atom::ModConst { num: num.clone(), denom: d.clone() }));
                facts.extend([(true, num.sub(&q.scale(&d)).sub(&r)), (false, r.neg()), (false, r.sub(&LinExpr::from_c(d.sub(&BigInt::one()))))]);
            }
            "dc_ex" => {
                let (num, d, k) = (jl(ax, "n")?, ax.get("d")?.big()?, ax.get("v")?.big()?);
                if !d.is_pos() || k.is_neg() { return Err("dc_ex bad args".into()); }
                check_eq(facts, &num, &LinExpr::from_c(k.clone()), ax.get("p")?)?;
                let (qv, rv) = k.div_rem_pos(&d);
                facts.extend([(true, LinExpr::atom(Atom::DivConst { num: num.clone(), denom: d.clone() }).sub(&LinExpr::from_c(qv))), (true, LinExpr::atom(Atom::ModConst { num, denom: d }).sub(&LinExpr::from_c(rv)))]);
            }
            "mc_per" => {
                let (num, d, k) = (jl(ax, "n")?, ax.get("d")?.big()?, ax.get("v")?.big()?);
                if !d.is_pos() || k.is_neg() { return Err("mc_per d <= 0 or k < 0".into()); }
                let base = num.sub(&LinExpr::from_c(k.mul(&d)));
                check_le(facts, &zero, &base, ax.get("p1")?)?; check_lt(facts, &base, &LinExpr::from_c(d.clone()), ax.get("p2")?)?;
                facts.extend([(true, LinExpr::atom(Atom::ModConst { num: num.clone(), denom: d.clone() }).sub(&base)), (true, LinExpr::atom(Atom::DivConst { num, denom: d }).sub(&LinExpr::from_c(k)))]);
            }
            "dv_b" | "mv_b" => {
                let (is_d, n, d) = (ax.get("k")?.s()? == "dv_b", jl(ax, "n")?, jl(ax, "d")?);
                check_le(facts, &one, &d, ax.get("p1")?)?; check_le(facts, &zero, &n, ax.get("p2")?)?;
                if is_d { let q = LinExpr::atom(Atom::DivVar { num: n.clone(), denom: d }); facts.extend([(false, q.neg()), (false, q.sub(&n))]); }
                else { let r = LinExpr::atom(Atom::ModVar { num: n.clone(), denom: d.clone() }); facts.extend([(false, r.neg()), (false, r.sub(&d).add(&one)), (false, r.sub(&n))]); }
            }
            "dm_v" => {
                let (n, d) = (jl(ax, "n")?, jl(ax, "d")?);
                check_le(facts, &one, &d, ax.get("p1")?)?; check_le(facts, &zero, &n, ax.get("p2")?)?;
                let q = LinExpr::atom(Atom::DivVar { num: n.clone(), denom: d.clone() });
                let r = LinExpr::atom(Atom::ModVar { num: n.clone(), denom: d.clone() });
                let qd = mul_lin(&q, &d);
                facts.extend([(true, n.sub(&qd).sub(&r)), (false, r.neg()), (false, r.sub(&d).add(&one))]);
            }
            "dv_c" | "mv_c" => {
                let (is_d, n, d, k) = (ax.get("k")?.s()? == "dv_c", jl(ax, "n")?, jl(ax, "d")?, ax.get("v")?.big()?);
                if !k.is_pos() { return Err("dv_c/mv_c k <= 0".into()); }
                check_eq(facts, &d, &LinExpr::from_c(k.clone()), ax.get("p")?)?;
                check_le(facts, &zero, &n, ax.get("p_nn")?)?;
                let (dc, mc) = (LinExpr::atom(Atom::DivConst { num: n.clone(), denom: k.clone() }), LinExpr::atom(Atom::ModConst { num: n.clone(), denom: k.clone() }));
                let (eq_e, q_e, r_e) = if is_d { let q = LinExpr::atom(Atom::DivVar { num: n.clone(), denom: d }); (q.sub(&dc), q, mc) }
                                       else { let r = LinExpr::atom(Atom::ModVar { num: n.clone(), denom: d }); (r.sub(&mc), dc, r) };
                facts.extend([(true, eq_e), (true, n.sub(&q_e.scale(&k)).sub(&r_e)), (false, r_e.neg()), (false, r_e.sub(&LinExpr::from_c(k.sub(&BigInt::one()))))]);
            }
            "mv_al" => {
                let (a, d) = (jl(ax, "a")?, jl(ax, "d")?);
                check_le(facts, &zero, &a, ax.get("p1")?)?; check_le(facts, &one, &d, ax.get("p2")?)?;
                let ra = LinExpr::atom(Atom::ModVar { num: a.clone(), denom: d.clone() });
                facts.push((true, LinExpr::atom(Atom::ModVar { num: a.add(&d).sub(&ra), denom: d })));
            }
            "mv_mu" => {
                let (k, d, sw) = (jl(ax, "a")?, jl(ax, "d")?, ax.get("sw")?.b()?);
                check_le(facts, &zero, &k, ax.get("p1")?)?; check_le(facts, &one, &d, ax.get("p2")?)?;
                let m = if sw { Atom::MulVar { lhs: d.clone(), rhs: k } } else { Atom::MulVar { lhs: k, rhs: d.clone() } };
                facts.push((true, LinExpr::atom(Atom::ModVar { num: LinExpr::atom(m), denom: d })));
            }
            "mv_sp" => {
                let (n1, n2, d) = (jl(ax, "n1")?, jl(ax, "n2")?, jl(ax, "d")?);
                check_le(facts, &one, &d, ax.get("dp")?)?;
                check_eq(facts, &LinExpr::atom(Atom::ModVar { num: n1.clone(), denom: d.clone() }), &zero, ax.get("r1")?)?;
                check_eq(facts, &LinExpr::atom(Atom::ModVar { num: n2.clone(), denom: d.clone() }), &zero, ax.get("r2")?)?;
                check_lt(facts, &n1, &n2, ax.get("lt")?)?; facts.push((false, n1.add(&d).sub(&n2)));
            }
            "m_nn" => {
                let (a, b) = (jl(ax, "a")?, jl(ax, "b")?);
                check_le(facts, &zero, &a, ax.get("p1")?)?; check_le(facts, &zero, &b, ax.get("p2")?)?;
                facts.push((false, mul_lin(&a, &b).neg()));
            }
            "m_c" => {
                let (a, b, k, lhs) = (jl(ax, "a")?, jl(ax, "b")?, ax.get("v")?.big()?, ax.get("lhs")?.b()?);
                let tgt = if lhs { check_eq(facts, &a, &LinExpr::from_c(k.clone()), ax.get("p")?)?; b.scale(&k) }
                          else { check_eq(facts, &b, &LinExpr::from_c(k.clone()), ax.get("p")?)?; a.scale(&k) };
                facts.push((true, mul_lin(&a, &b).sub(&tgt)));
            }
            "md_le" | "md_conv" => {
                let (is_le, a, b, num, cd, sw) = (ax.get("k")?.s()? == "md_le", jl(ax, "a")?, jl(ax, "b")?, jl(ax, "n")?, ax.get("cd")?.b()?, ax.get("sw")?.b()?);
                check_le(facts, &one, &b, ax.get("p1")?)?; check_le(facts, &zero, &a, ax.get("p2")?)?; check_le(facts, &zero, &num, ax.get("p3")?)?;
                let q = if cd { LinExpr::atom(Atom::DivConst { num: num.clone(), denom: b.is_const().ok_or("md_le non-const b")?.clone() }) } else { LinExpr::atom(Atom::DivVar { num: num.clone(), denom: b.clone() }) };
                let m = LinExpr::atom(if sw { Atom::MulVar { lhs: b, rhs: a.clone() } } else { Atom::MulVar { lhs: a.clone(), rhs: b } });
                if is_le { check_le(facts, &a, &q, ax.get("p4")?)?; facts.push((false, m.sub(&num))); } else { check_le(facts, &m, &num, ax.get("p4")?)?; facts.push((false, a.sub(&q))); }
            }
            "m_ub" => {
                let (a, b, ua, ub) = (jl(ax, "a")?, jl(ax, "b")?, ax.get("ua")?.big()?, ax.get("ub")?.big()?);
                if ua.is_neg() || ub.is_neg() { return Err("m_ub neg".into()); }
                check_le(facts, &zero, &a, ax.get("p1")?)?; check_le(facts, &zero, &b, ax.get("p2")?)?;
                check_le(facts, &a, &LinExpr::from_c(ua.clone()), ax.get("p3")?)?; check_le(facts, &b, &LinExpr::from_c(ub.clone()), ax.get("p4")?)?;
                facts.push((false, mul_lin(&a, &b).sub(&LinExpr::from_c(ua.mul(&ub)))));
            }
            "m_dist_c" => {
                let (a, b, c) = (jl(ax, "a")?, jl(ax, "b")?, ax.get("c")?.big()?);
                let shifted = a.add(&LinExpr::from_c(c.clone()));
                facts.push((true, mul_lin(&shifted, &b).sub(&mul_lin(&a, &b)).sub(&b.scale(&c))));
            }
            "poly_eq" => {
                let (lhs, rhs) = (jt(ax, "lhs")?, jt(ax, "rhs")?);
                let (p1, p2) = (term_to_poly(&lhs)?, term_to_poly(&rhs)?);
                if p1 != p2 { return Err("poly_eq: polynomial canonical forms differ".into()); }
                facts.push((true, term_to_lin(&lhs).sub(&term_to_lin(&rhs))));
            }
            "dm_exact" => {
                let (nt, dt, qt) = (jt(ax, "n")?, jt(ax, "d")?, jt(ax, "q")?);
                let (n, d, q) = (term_to_lin(&nt), term_to_lin(&dt), term_to_lin(&qt));
                check_le(facts, &one, &d, ax.get("dp")?)?;
                let qd = mul_lin(&q, &d);
                check_eq(facts, &n, &qd, ax.get("eq")?)?;
                let div_l = term_to_lin(&Term::Bin(BinOp::Div, Box::new(nt.clone()), Box::new(dt.clone())));
                let mod_l = term_to_lin(&Term::Bin(BinOp::Mod, Box::new(nt), Box::new(dt)));
                facts.extend([(true, div_l.sub(&q)), (true, mod_l)]);
            }
            "m_bounds" => {
                let (a, b) = (jl(ax, "a")?, jl(ax, "b")?);
                let (la, ua, lb, ub) = (ax.get("la")?.big()?, ax.get("ua")?.big()?, ax.get("lb")?.big()?, ax.get("ub")?.big()?);
                if la > ua || lb > ub { return Err("m_bounds inverted interval".into()); }
                check_le(facts, &LinExpr::from_c(la.clone()), &a, ax.get("p1")?)?;
                check_le(facts, &a, &LinExpr::from_c(ua.clone()), ax.get("p2")?)?;
                check_le(facts, &LinExpr::from_c(lb.clone()), &b, ax.get("p3")?)?;
                check_le(facts, &b, &LinExpr::from_c(ub.clone()), ax.get("p4")?)?;
                let (c1, c2, c3, c4) = (la.mul(&lb), la.mul(&ub), ua.mul(&lb), ua.mul(&ub));
                let lo = c1.clone().min(c2.clone()).min(c3.clone()).min(c4.clone());
                let hi = c1.max(c2).max(c3).max(c4);
                let prod = mul_lin(&a, &b);
                facts.extend([(false, LinExpr::from_c(lo).sub(&prod)), (false, prod.sub(&LinExpr::from_c(hi)))]);
            }
            "m_mono" => {
                let (a1, a2, b, strict) = (jl(ax, "a1")?, jl(ax, "a2")?, jl(ax, "b")?, ax.get("st")?.b()?);
                if strict { check_lt(facts, &a1, &a2, ax.get("p1")?)?; } else { check_le(facts, &a1, &a2, ax.get("p1")?)?; }
                check_le(facts, &zero, &b, ax.get("p2")?)?;
                let lhs = if strict { mul_lin(&a1, &b).add(&b) } else { mul_lin(&a1, &b) };
                facts.push((false, lhs.sub(&mul_lin(&a2, &b))));
            }
            "ite_b" => {
                let (t, lo, hi) = (jt(ax, "t")?, ax.get("lo")?.big()?, ax.get("hi")?.big()?);
                let Term::Ite(_, tt, et) = &t else { return Err("ite_b non-Ite".into()); };
                let (lt, le) = (term_to_lin(tt), term_to_lin(et));
                let (Some(a), Some(b)) = (lt.is_const(), le.is_const()) else { return Err("ite_b non-const".into()); };
                if &lo != a.min(b) || &hi != a.max(b) { return Err("ite_b bounds".into()); }
                let tl = term_to_lin(&t); facts.extend([(false, LinExpr::from_c(lo).sub(&tl)), (false, tl.sub(&LinExpr::from_c(hi)))]);
            }
            "ite_ev" => {
                let (t, cond, tt, et, th) = (jt(ax, "t")?, parse_formula(ax.get("c")?)?, jt(ax, "tt")?, jt(ax, "et")?, ax.get("th")?.b()?);
                let tl = term_to_lin(&t);
                if tl != term_to_lin(&Term::Ite(Box::new(cond.clone()), Box::new(tt.clone()), Box::new(et.clone()))) { return Err("ite_ev mismatch".into()); }
                check_refute_on_facts(facts, &[if th { simp_f(&Formula::not_f(cond)) } else { simp_f(&cond) }], ab, ax.get("p")?)?;
                facts.push((true, tl.sub(&term_to_lin(if th { &tt } else { &et }))));
            }
            "rc_b" => {
                let (a, n, lo, hi) = (ax.get("a")?.s()?.to_string(), jl(ax, "n")?, jl(ax, "lo")?, jl(ax, "hi")?);
                let rc = LinExpr::atom(Atom::RangeCount { arr: a, needle: n, lo: lo.clone(), hi: hi.clone() });
                let ub = if let Some(p) = ax.opt("p") { check_le(facts, &lo, &hi, p)?; true } else { false };
                facts.push((false, rc.neg())); if ub { facts.push((false, rc.sub(&hi.sub(&lo)))); }
            }
            "rc_e" => {
                let (a, n, lo, hi) = (ax.get("a")?.s()?.to_string(), jl(ax, "n")?, jl(ax, "lo")?, jl(ax, "hi")?);
                check_le(facts, &hi, &lo, ax.get("p")?)?; facts.push((true, LinExpr::atom(Atom::RangeCount { arr: a, needle: n, lo, hi })));
            }
            "rc_u" => {
                let (a, n, lo, hi1) = (ax.get("a")?.s()?.to_string(), jl(ax, "n")?, jl(ax, "lo")?, jl(ax, "hi1")?);
                let k = ax.get("steps")?.big()?.to_i128().ok_or("rc_u overflow")?; if !(1..=64).contains(&k) { return Err("rc_u steps".into()); }
                check_le(facts, &lo, &hi1, ax.get("p")?)?;
                let mut rhs = LinExpr::atom(Atom::RangeCount { arr: a.clone(), needle: n.clone(), lo: lo.clone(), hi: hi1.clone() });
                for j in 0..k {
                    let sel = Atom::Select { arr: a.clone(), idx: hi1.add(&LinExpr::i(j)) };
                    let cond = canon_cond(&Formula::Cmp(CmpOp::Eq, atom_to_term(&sel), lin_to_term(&n)));
                    rhs = rhs.add(&LinExpr::atom(Atom::Ite { cond, then_l: one.clone(), else_l: zero.clone() }));
                }
                facts.push((true, LinExpr::atom(Atom::RangeCount { arr: a, needle: n, lo, hi: hi1.add(&LinExpr::i(k)) }).sub(&rhs)));
            }
            "rc_add" => {
                let (a, n) = (ax.get("a")?.s()?.to_string(), jl(ax, "n")?);
                let (l1, h1, l2, h2, l3, h3) = (jl(ax, "lo1")?, jl(ax, "hi1")?, jl(ax, "lo2")?, jl(ax, "hi2")?, jl(ax, "lo3")?, jl(ax, "hi3")?);
                check_eq(facts, &h1, &l2, ax.get("pm")?)?; check_eq(facts, &l1, &l3, ax.get("pl")?)?; check_eq(facts, &h2, &h3, ax.get("ph")?)?;
                check_le(facts, &l1, &h1, ax.get("p1")?)?; check_le(facts, &l2, &h2, ax.get("p2")?)?;
                let rc = |lo, hi| LinExpr::atom(Atom::RangeCount { arr: a.clone(), needle: n.clone(), lo, hi });
                facts.push((true, rc(l1, h1).add(&rc(l2, h2)).sub(&rc(l3, h3))));
            }
            "rp_nn" => {
                let a = ax.get("a")?.s()?; if ab.get(a).ok_or("rp_nn unknown")?.0.is_neg() { return Err("rp_nn neg".into()); }
                facts.push((false, LinExpr::atom(Atom::RangeProd { arr: a.into(), lo: jl(ax, "lo")?, hi: jl(ax, "hi")? }).neg()));
            }
            "rp_e" => {
                let (a, lo, hi) = (ax.get("a")?.s()?.to_string(), jl(ax, "lo")?, jl(ax, "hi")?);
                check_le(facts, &hi, &lo, ax.get("p")?)?; facts.push((true, LinExpr::atom(Atom::RangeProd { arr: a, lo, hi }).sub(&one)));
            }
            "rp_u" => {
                let (a, l1, h1, l2) = (ax.get("a")?.s()?.to_string(), jl(ax, "lo1")?, jl(ax, "hi1")?, jl(ax, "lo2")?);
                check_eq(facts, &l1, &l2, ax.get("pe")?)?; check_le(facts, &l1, &h1, ax.get("p")?)?;
                let pa = LinExpr::atom(Atom::RangeProd { arr: a.clone(), lo: l1, hi: h1.clone() });
                let pb = LinExpr::atom(Atom::RangeProd { arr: a.clone(), lo: l2, hi: h1.add(&one) });
                facts.push((true, pb.sub(&mul_lin(&pa, &LinExpr::atom(Atom::Select { arr: a, idx: h1 })))));
            }
            "cong" => {
                let (t1, t2, ps) = (jt(ax, "t1")?, jt(ax, "t2")?, ax.get("ps")?.a()?);
                check_cong(facts, &t1, &t2, ps)?; facts.push((true, term_to_lin(&t1).sub(&term_to_lin(&t2))));
            }
            "band_r" => {
                let (at, bt) = (jt(ax, "a")?, jt(ax, "b")?);
                let (a, b) = (term_to_lin(&at), term_to_lin(&bt));
                check_le(facts, &zero, &a, ax.get("p1")?)?; check_le(facts, &zero, &b, ax.get("p2")?)?;
                let r = term_to_lin(&Term::Bin(BinOp::BitAnd, Box::new(at), Box::new(bt)));
                facts.extend([(false, r.neg()), (false, r.sub(&a)), (false, r.sub(&b))]);
            }
            "bor_r" => {
                let (at, bt) = (jt(ax, "a")?, jt(ax, "b")?);
                let (a, b) = (term_to_lin(&at), term_to_lin(&bt));
                check_le(facts, &zero, &a, ax.get("p1")?)?; check_le(facts, &zero, &b, ax.get("p2")?)?;
                let r = term_to_lin(&Term::Bin(BinOp::BitOr, Box::new(at), Box::new(bt)));
                facts.extend([(false, a.sub(&r)), (false, b.sub(&r)), (false, r.sub(&a.add(&b)))]);
            }
            "bxor_r" => {
                let (at, bt) = (jt(ax, "a")?, jt(ax, "b")?);
                let (a, b) = (term_to_lin(&at), term_to_lin(&bt));
                check_le(facts, &zero, &a, ax.get("p1")?)?; check_le(facts, &zero, &b, ax.get("p2")?)?;
                let r = term_to_lin(&Term::Bin(BinOp::BitXor, Box::new(at), Box::new(bt)));
                facts.extend([(false, r.neg()), (false, r.sub(&a.add(&b))), (false, a.sub(&b).sub(&r)), (false, b.sub(&a).sub(&r))]);
            }
            "b_p2ub" => {
                let (is_xor, at, bt, k) = (ax.get("xor")?.b()?, jt(ax, "a")?, jt(ax, "b")?, ax.get("bits")?.u()?);
                if k > 64 { return Err("b_p2ub bits > 64".into()); }
                let (a, b) = (term_to_lin(&at), term_to_lin(&bt));
                let p = BigInt::one().shl_nn(k as u32);
                let p_lin = LinExpr::from_c(p.clone());
                check_le(facts, &zero, &a, ax.get("p1")?)?; check_le(facts, &zero, &b, ax.get("p2")?)?;
                check_lt(facts, &a, &p_lin, ax.get("p3")?)?; check_lt(facts, &b, &p_lin, ax.get("p4")?)?;
                let op = if is_xor { BinOp::BitXor } else { BinOp::BitOr };
                let r = term_to_lin(&Term::Bin(op, Box::new(at), Box::new(bt)));
                facts.push((false, r.sub(&LinExpr::from_c(p.sub(&BigInt::one())))));
            }
            "b_add" => {
                let (at, bt) = (jt(ax, "a")?, jt(ax, "b")?);
                let (a, b) = (term_to_lin(&at), term_to_lin(&bt));
                check_le(facts, &zero, &a, ax.get("p1")?)?; check_le(facts, &zero, &b, ax.get("p2")?)?;
                let band = term_to_lin(&Term::Bin(BinOp::BitAnd, Box::new(at.clone()), Box::new(bt.clone())));
                let bor = term_to_lin(&Term::Bin(BinOp::BitOr, Box::new(at.clone()), Box::new(bt.clone())));
                let bxor = term_to_lin(&Term::Bin(BinOp::BitXor, Box::new(at), Box::new(bt)));
                let sum = a.add(&b);
                facts.extend([(true, band.add(&bor).sub(&sum)), (true, bxor.add(&band.scale(&BigInt::from_i128(2))).sub(&sum))]);
            }
            "b_disj" => {
                let (at, bt, qt, k) = (jt(ax, "a")?, jt(ax, "b")?, jt(ax, "q")?, ax.get("bits")?.u()?);
                if !(1..=63).contains(&k) { return Err("b_disj bits out of 1..=63".into()); }
                let (a, b, q) = (term_to_lin(&at), term_to_lin(&bt), term_to_lin(&qt));
                let p = BigInt::one().shl_nn(k as u32);
                check_le(facts, &zero, &a, ax.get("p1")?)?;
                check_lt(facts, &a, &LinExpr::from_c(p.clone()), ax.get("p2")?)?;
                check_le(facts, &zero, &q, ax.get("p3")?)?;
                check_eq(facts, &b, &q.scale(&p), ax.get("pe")?)?;
                let band = term_to_lin(&Term::Bin(BinOp::BitAnd, Box::new(at.clone()), Box::new(bt.clone())));
                let bor = term_to_lin(&Term::Bin(BinOp::BitOr, Box::new(at.clone()), Box::new(bt.clone())));
                let bxor = term_to_lin(&Term::Bin(BinOp::BitXor, Box::new(at), Box::new(bt)));
                let sum = a.add(&b);
                facts.extend([(true, bor.sub(&sum)), (true, bxor.sub(&sum)), (true, band)]);
            }
            "b_eqid" => {
                let (op_c, at, bt) = (ax.get("op")?.u()?, jt(ax, "a")?, jt(ax, "b")?);
                let (a, b) = (term_to_lin(&at), term_to_lin(&bt));
                check_eq(facts, &a, &b, ax.get("p")?)?;
                match op_c {
                    0 => facts.push((true, term_to_lin(&Term::Bin(BinOp::BitAnd, Box::new(at), Box::new(bt))).sub(&a))),
                    1 => facts.push((true, term_to_lin(&Term::Bin(BinOp::BitOr, Box::new(at), Box::new(bt))).sub(&a))),
                    2 => facts.push((true, term_to_lin(&Term::Bin(BinOp::BitXor, Box::new(at), Box::new(bt))))),
                    _ => return Err("b_eqid bad op".into()),
                }
            }
            "b_zid" => {
                let (op_c, at, bt, on_lhs) = (ax.get("op")?.u()?, jt(ax, "a")?, jt(ax, "b")?, ax.get("lhs")?.b()?);
                let (a, b) = (term_to_lin(&at), term_to_lin(&bt));
                let (z_arg, other) = if on_lhs { (&a, &b) } else { (&b, &a) };
                check_eq(facts, z_arg, &zero, ax.get("p")?)?;
                match op_c {
                    0 => facts.push((true, term_to_lin(&Term::Bin(BinOp::BitAnd, Box::new(at), Box::new(bt))))),
                    1 => facts.push((true, term_to_lin(&Term::Bin(BinOp::BitOr, Box::new(at), Box::new(bt))).sub(other))),
                    2 => facts.push((true, term_to_lin(&Term::Bin(BinOp::BitXor, Box::new(at), Box::new(bt))).sub(other))),
                    _ => return Err("b_zid bad op".into()),
                }
            }
            "shr_r" => {
                let (at, st) = (jt(ax, "a")?, jt(ax, "s")?);
                let (a, s) = (term_to_lin(&at), term_to_lin(&st));
                check_le(facts, &zero, &a, ax.get("p1")?)?; check_le(facts, &zero, &s, ax.get("p2")?)?;
                let r = term_to_lin(&Term::Bin(BinOp::Shr, Box::new(at), Box::new(st)));
                facts.extend([(false, r.neg()), (false, r.sub(&a))]);
            }
            "shr_b" => {
                let (at, st, k) = (jt(ax, "a")?, jt(ax, "s")?, ax.get("bits")?.u()?);
                if !(1..=63).contains(&k) { return Err("shr_b bits out of 1..=63".into()); }
                let (a, s) = (term_to_lin(&at), term_to_lin(&st));
                check_le(facts, &zero, &a, ax.get("p1")?)?;
                check_le(facts, &LinExpr::i(k as i128), &s, ax.get("p2")?)?;
                let r = term_to_lin(&Term::Bin(BinOp::Shr, Box::new(at), Box::new(st)));
                facts.push((false, r.scale(&BigInt::one().shl_nn(k as u32)).sub(&a)));
            }
            "shr_c" => {
                let (at, st, k) = (jt(ax, "a")?, jt(ax, "s")?, ax.get("bits")?.u()?);
                if k > 63 { return Err("shr_c bits > 63".into()); }
                let (a, s) = (term_to_lin(&at), term_to_lin(&st));
                check_le(facts, &zero, &a, ax.get("p1")?)?;
                check_eq(facts, &s, &LinExpr::i(k as i128), ax.get("pe")?)?;
                let r = term_to_lin(&Term::Bin(BinOp::Shr, Box::new(at), Box::new(st)));
                if k == 0 {
                    facts.push((true, r.sub(&a)));
                } else {
                    let p = BigInt::one().shl_nn(k as u32);
                    let rp = r.scale(&p);
                    facts.extend([
                        (false, rp.sub(&a)),
                        (false, a.sub(&rp).sub(&LinExpr::from_c(p.sub(&BigInt::one())))),
                        (true, r.sub(&LinExpr::atom(Atom::DivConst { num: a, denom: p }))),
                    ]);
                }
            }
            "shl_r" => {
                let (at, st) = (jt(ax, "a")?, jt(ax, "s")?);
                let (a, s) = (term_to_lin(&at), term_to_lin(&st));
                check_le(facts, &zero, &a, ax.get("p1")?)?; check_le(facts, &zero, &s, ax.get("p2")?)?;
                let r = term_to_lin(&Term::Bin(BinOp::Shl, Box::new(at), Box::new(st)));
                facts.push((false, a.sub(&r)));
            }
            "shl_b" => {
                let (at, st, k, ub) = (jt(ax, "a")?, jt(ax, "s")?, ax.get("bits")?.u()?, ax.get("ub")?.b()?);
                if k > 63 { return Err("shl_b bits > 63".into()); }
                let (a, s) = (term_to_lin(&at), term_to_lin(&st));
                check_le(facts, &zero, &a, ax.get("p1")?)?; check_le(facts, &zero, &s, ax.get("p2")?)?;
                let kl = LinExpr::i(k as i128);
                if ub { check_le(facts, &s, &kl, ax.get("p3")?)?; } else { check_le(facts, &kl, &s, ax.get("p3")?)?; }
                let r = term_to_lin(&Term::Bin(BinOp::Shl, Box::new(at), Box::new(st)));
                let ap = a.scale(&BigInt::one().shl_nn(k as u32));
                facts.push((false, if ub { r.sub(&ap) } else { ap.sub(&r) }));
            }
            "shl_c" => {
                let (at, st, k) = (jt(ax, "a")?, jt(ax, "s")?, ax.get("bits")?.u()?);
                if k > 63 { return Err("shl_c bits > 63".into()); }
                let (a, s) = (term_to_lin(&at), term_to_lin(&st));
                check_le(facts, &zero, &a, ax.get("p1")?)?;
                check_eq(facts, &s, &LinExpr::i(k as i128), ax.get("pe")?)?;
                let r = term_to_lin(&Term::Bin(BinOp::Shl, Box::new(at), Box::new(st)));
                facts.push((true, r.sub(&a.scale(&BigInt::one().shl_nn(k as u32)))));
            }
            "shl_shr" => {
                let (xt, st) = (jt(ax, "x")?, jt(ax, "s")?);
                let (x, s) = (term_to_lin(&xt), term_to_lin(&st));
                check_le(facts, &zero, &x, ax.get("p1")?)?; check_le(facts, &zero, &s, ax.get("p2")?)?;
                let shl_shr = term_to_lin(&Term::Bin(BinOp::Shl, Box::new(Term::Bin(BinOp::Shr, Box::new(xt.clone()), Box::new(st.clone()))), Box::new(st.clone())));
                let shr_shl = term_to_lin(&Term::Bin(BinOp::Shr, Box::new(Term::Bin(BinOp::Shl, Box::new(xt), Box::new(st.clone()))), Box::new(st)));
                facts.extend([(false, shl_shr.sub(&x)), (true, shr_shl.sub(&x))]);
            }
            "shr_div" => {
                let (xt, st) = (jt(ax, "x")?, jt(ax, "s")?);
                let (x, s) = (term_to_lin(&xt), term_to_lin(&st));
                check_le(facts, &zero, &x, ax.get("p1")?)?; check_le(facts, &zero, &s, ax.get("p2")?)?;
                let p2_t = Term::Bin(BinOp::Shl, Box::new(Term::Int(BigInt::one())), Box::new(st.clone()));
                let lhs = term_to_lin(&Term::Bin(BinOp::Shr, Box::new(xt.clone()), Box::new(st)));
                let rhs = term_to_lin(&Term::Bin(BinOp::Div, Box::new(xt), Box::new(p2_t.clone())));
                facts.extend([(true, lhs.sub(&rhs)), (false, one.sub(&term_to_lin(&p2_t)))]);
            }
            "shl_mul" => {
                let (xt, st) = (jt(ax, "x")?, jt(ax, "s")?);
                let (x, s) = (term_to_lin(&xt), term_to_lin(&st));
                check_le(facts, &zero, &x, ax.get("p1")?)?; check_le(facts, &zero, &s, ax.get("p2")?)?;
                let p2_t = Term::Bin(BinOp::Shl, Box::new(Term::Int(BigInt::one())), Box::new(st.clone()));
                let lhs = term_to_lin(&Term::Bin(BinOp::Shl, Box::new(xt.clone()), Box::new(st)));
                let rhs = term_to_lin(&Term::Bin(BinOp::Mul, Box::new(xt), Box::new(p2_t)));
                facts.push((true, lhs.sub(&rhs)));
            }
            o => return Err(format!("unknown axiom `{o}`")),
        }
    }
    Ok(())
}

fn check_cong(facts: &[(bool, LinExpr)], t1: &Term, t2: &Term, ps: &[Json<'_>]) -> Result<(), String> {
    let chk = |a: &[LinExpr], b: &[LinExpr]| -> Result<(), String> {
        if a.len() != b.len() || a.len() != ps.len() { return Err("cong arity".into()); }
        for ((x, y), p) in a.iter().zip(b).zip(ps) { check_eq(facts, x, y, p)?; }
        Ok(())
    };
    match (t1, t2) {
        (Term::Select(a1, i1), Term::Select(a2, i2)) if a1 == a2 => chk(&[term_to_lin(i1)], &[term_to_lin(i2)]),
        (Term::RangeCount(a1, n1, l1, h1), Term::RangeCount(a2, n2, l2, h2)) if a1 == a2 => chk(&[term_to_lin(n1), term_to_lin(l1), term_to_lin(h1)], &[term_to_lin(n2), term_to_lin(l2), term_to_lin(h2)]),
        (Term::RangeProd(a1, l1, h1), Term::RangeProd(a2, l2, h2)) if a1 == a2 => chk(&[term_to_lin(l1), term_to_lin(h1)], &[term_to_lin(l2), term_to_lin(h2)]),
        (Term::Bin(o1 @ (BinOp::Div | BinOp::Mod), n1, d1), Term::Bin(o2, n2, d2)) if o1 == o2 => {
            if ps.len() == 1 {
                if term_to_lin(d1) != term_to_lin(d2) { return Err("cong const div/mod denom mismatch".into()); }
                chk(&[term_to_lin(n1)], &[term_to_lin(n2)])
            } else {
                chk(&[term_to_lin(n1), term_to_lin(d1)], &[term_to_lin(n2), term_to_lin(d2)])
            }
        }
        (Term::Bin(o1 @ (BinOp::Mul | BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor), l1, r1), Term::Bin(o2, l2, r2)) if o1 == o2 && ps.len() == 2 => {
            let (a1, b1, a2, b2) = (term_to_lin(l1), term_to_lin(r1), term_to_lin(l2), term_to_lin(r2));
            check_eq(facts, &a1, &a2, &ps[0]).and_then(|_| check_eq(facts, &b1, &b2, &ps[1]))
                .or_else(|_| { check_eq(facts, &a1, &b2, &ps[0])?; check_eq(facts, &b1, &a2, &ps[1]) })
        }
        (Term::Bin(o1 @ (BinOp::Shl | BinOp::Shr), l1, s1), Term::Bin(o2, l2, s2)) if o1 == o2 => {
            chk(&[term_to_lin(l1), term_to_lin(s1)], &[term_to_lin(l2), term_to_lin(s2)])
        }
        (Term::Uninterp(n1, a1), Term::Uninterp(n2, a2)) if n1 == n2 => chk(&a1.iter().map(term_to_lin).collect::<Vec<_>>(), &a2.iter().map(term_to_lin).collect::<Vec<_>>()),
        _ => Err("cong incompatible terms".into()),
    }
}
