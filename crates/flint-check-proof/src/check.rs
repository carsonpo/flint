//! Refutation & goal proof tree checker, VC bundle verification, SHA-256, and CLI report helpers.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::axioms::check_axioms;
use crate::bigint::BigInt;
use crate::bv_rup;
use crate::json::{Json, parse_bundle_shell, parse_json};
use crate::lia::{check_le, check_lia, check_lt};
use crate::logic::{CmpOp, Formula, LinExpr, Term, jt, lin_to_term, parse_formula, simp_f, term_to_lin};
use crate::source::SourceBindReport;

fn flatten(items: &[Formula], out: &mut Vec<Formula>) {
    for cur in items {
        match simp_f(cur) {
            Formula::True => {}
            Formula::And(s) => flatten(&s, out),
            Formula::Implies(a, b) => flatten(&[Formula::or_f(vec![simp_f(&Formula::not_f(*a)), simp_f(&b)])], out),
            o => out.push(o),
        }
    }
}

struct RefuteState {
    flat: Vec<Formula>,
    facts: Vec<(bool, LinExpr)>,
    nes: Vec<(Term, Term)>,
}

impl RefuteState {
    fn new() -> Self {
        Self { flat: Vec::new(), facts: Vec::new(), nes: Vec::new() }
    }

    #[inline]
    fn mark(&self) -> (usize, usize, usize) {
        (self.flat.len(), self.facts.len(), self.nes.len())
    }

    #[inline]
    fn rewind(&mut self, mark: (usize, usize, usize)) {
        self.flat.truncate(mark.0);
        self.facts.truncate(mark.1);
        self.nes.truncate(mark.2);
    }

    fn extend(&mut self, items: &[Formula]) {
        let start = self.flat.len();
        flatten(items, &mut self.flat);
        let one = LinExpr::i(1);
        for f in &self.flat[start..] {
            if let Formula::Cmp(op, a, b) = f {
                match op {
                    CmpOp::Eq => self.facts.push((true, term_to_lin(a).sub(&term_to_lin(b)))),
                    CmpOp::Le => self.facts.push((false, term_to_lin(a).sub(&term_to_lin(b)))),
                    CmpOp::Lt => self.facts.push((false, term_to_lin(a).sub(&term_to_lin(b)).add(&one))),
                    CmpOp::Ge => self.facts.push((false, term_to_lin(b).sub(&term_to_lin(a)))),
                    CmpOp::Gt => self.facts.push((false, term_to_lin(b).sub(&term_to_lin(a)).add(&one))),
                    CmpOp::Ne => self.nes.push((a.clone(), b.clone())),
                }
            }
        }
    }
}

pub(crate) fn check_refute_on_facts(
    base: &[(bool, LinExpr)],
    extra: &[Formula],
    ab: &BTreeMap<String, (BigInt, BigInt)>,
    node: &Json<'_>,
) -> Result<(), String> {
    let mut hyps: Vec<Formula> = base.iter().map(|(eq, l)| Formula::Cmp(if *eq { CmpOp::Eq } else { CmpOp::Le }, lin_to_term(l), Term::Int(BigInt::zero()))).collect();
    hyps.extend_from_slice(extra);
    let mut st = RefuteState::new();
    st.extend(&hyps);
    check_refute_state(&mut st, ab, node, &mut 0)
}

fn check_refute_state(
    st: &mut RefuteState,
    ab: &BTreeMap<String, (BigInt, BigInt)>,
    node: &Json<'_>,
    br: &mut usize,
) -> Result<(), String> {
    let m0 = st.mark();
    let res = match node.get("k")?.s()? {
        "false" => {
            if !st.flat.contains(&Formula::False) {
                Err("false leaf without False".into())
            } else {
                *br += 1;
                Ok(())
            }
        }
        "lia" => {
            check_axioms(&mut st.facts, &st.nes, ab, node.get("ax")?)?;
            check_lia(&st.facts, node.get("p")?)?;
            *br += 1;
            Ok(())
        }
        "ne_ref" => {
            let (x, y) = (jt(node, "x")?, jt(node, "y")?);
            if !st.nes.iter().any(|(a, b)| (a == &x && b == &y) || (a == &y && b == &x)) {
                Err("ne_ref missing Ne".into())
            } else {
                check_axioms(&mut st.facts, &st.nes, ab, node.get("ax")?)?;
                let (lx, ly) = (term_to_lin(&x), term_to_lin(&y));
                check_le(&st.facts, &ly, &lx, node.get("lt")?)?;
                check_le(&st.facts, &lx, &ly, node.get("gt")?)?;
                *br += 1;
                Ok(())
            }
        }
        "skolem" => {
            let (fa, sk) = (parse_formula(node.get("f")?)?, node.get("sk")?.s()?);
            let mut vs = BTreeSet::new();
            st.flat.iter().for_each(|f| f.vars(&mut vs));
            if vs.contains(sk) {
                Err(format!("skolem `{sk}` not fresh"))
            } else if let Some(pos) = st.flat.iter().position(|f| f == &Formula::Not(Box::new(fa.clone()))) {
                let Formula::Forall { var, lo, hi, body } = fa else {
                    return Err("skolem non-Forall".into());
                };
                let sk_t = Term::Var(sk.into());
                let saved = std::mem::replace(&mut st.flat[pos], Formula::True);
                st.extend(&[
                    Formula::Cmp(CmpOp::Le, lo, sk_t.clone()),
                    Formula::Cmp(CmpOp::Lt, sk_t.clone(), hi),
                    simp_f(&Formula::not_f(body.subst(&var, &sk_t))),
                ]);
                let r = check_refute_state(st, ab, node.get("sub")?, br);
                st.rewind(m0);
                st.flat[pos] = saved;
                return r;
            } else {
                Err("skolem !forall not in hyps".into())
            }
        }
        "exists_elim" => {
            let (ex, sk) = (parse_formula(node.get("f")?)?, node.get("sk")?.s()?);
            let mut vs = BTreeSet::new();
            st.flat.iter().for_each(|f| f.vars(&mut vs));
            if vs.contains(sk) {
                Err(format!("exists_elim `{sk}` not fresh"))
            } else if let Some(pos) = st.flat.iter().position(|f| f == &ex) {
                let Formula::Exists { var, lo, hi, body } = ex else {
                    return Err("exists_elim non-Exists".into());
                };
                let sk_t = Term::Var(sk.into());
                let saved = std::mem::replace(&mut st.flat[pos], Formula::True);
                st.extend(&[
                    Formula::Cmp(CmpOp::Le, lo, sk_t.clone()),
                    Formula::Cmp(CmpOp::Lt, sk_t.clone(), hi),
                    simp_f(&body.subst(&var, &sk_t)),
                ]);
                let r = check_refute_state(st, ab, node.get("sub")?, br);
                st.rewind(m0);
                st.flat[pos] = saved;
                return r;
            } else {
                Err("exists_elim exists not in hyps".into())
            }
        }
        "finst" => {
            let fa = parse_formula(node.get("f")?)?;
            if !st.flat.contains(&fa) {
                Err("finst forall not in hyps".into())
            } else {
                let Formula::Forall { var, lo, hi, body } = fa else {
                    return Err("finst non-Forall".into());
                };
                check_axioms(&mut st.facts, &st.nes, ab, node.get("ax")?)?;
                let w = jt(node, "w")?;
                let wl = term_to_lin(&w);
                check_le(&st.facts, &term_to_lin(&lo), &wl, node.get("lo_p")?)?;
                check_lt(&st.facts, &wl, &term_to_lin(&hi), node.get("hi_p")?)?;
                st.facts.truncate(m0.1);
                st.extend(&[simp_f(&body.subst(&var, &w))]);
                check_refute_state(st, ab, node.get("sub")?, br)
            }
        }
        "case_or" => {
            let or_f = parse_formula(node.get("f")?)?;
            let Some(pos) = st.flat.iter().position(|f| f == &or_f) else {
                return Err("case_or not in hyps".into());
            };
            let Formula::Or(disj) = or_f else {
                return Err("case_or non-Or".into());
            };
            let brs = node.get("br")?.a()?;
            if brs.len() != disj.len() {
                return Err("case_or arity".into());
            }
            check_axioms(&mut st.facts, &st.nes, ab, node.get("ax")?)?;
            let saved = std::mem::replace(&mut st.flat[pos], Formula::True);
            if st.facts.len() > m0.1 {
                let added: Vec<(bool, LinExpr)> = st.facts.drain(m0.1..).collect();
                for (eq, l) in added {
                    let f = Formula::Cmp(
                        if eq { CmpOp::Eq } else { CmpOp::Le },
                        lin_to_term(&l),
                        Term::Int(BigInt::zero()),
                    );
                    if l.coeffs.is_empty() {
                        st.extend(&[f]);
                    } else {
                        st.flat.push(f);
                        st.facts.push((eq, l));
                    }
                }
            }
            let m_after_ax = st.mark();
            let mut r = Ok(());
            for (d, b) in disj.into_iter().zip(brs) {
                st.extend(&[d]);
                if let Err(e) = check_refute_state(st, ab, b, br) {
                    r = Err(e);
                    break;
                }
                st.rewind(m_after_ax);
            }
            st.rewind(m0);
            st.flat[pos] = saved;
            return r;
        }
        "case_ne" => {
            let (x, y) = (jt(node, "x")?, jt(node, "y")?);
            if !st.nes.iter().any(|(a, b)| (a == &x && b == &y) || (a == &y && b == &x)) {
                return Err("case_ne missing Ne".into());
            }
            let mut saved_flat: Vec<(usize, Formula)> = Vec::new();
            for (i, f) in st.flat.iter_mut().enumerate() {
                if matches!(f, Formula::Cmp(CmpOp::Ne, a, b) if (a == &x && b == &y) || (a == &y && b == &x)) {
                    saved_flat.push((i, std::mem::replace(f, Formula::True)));
                }
            }
            let saved_nes = st.nes.clone();
            st.nes.retain(|(a, b)| !((a == &x && b == &y) || (a == &y && b == &x)));
            let m_base = st.mark();
            st.extend(&[Formula::Cmp(CmpOp::Lt, x.clone(), y.clone())]);
            let mut r = check_refute_state(st, ab, node.get("lt")?, br);
            st.rewind(m_base);
            if r.is_ok() {
                st.extend(&[Formula::Cmp(CmpOp::Gt, x, y)]);
                r = check_refute_state(st, ab, node.get("gt")?, br);
            }
            st.rewind(m0);
            for (i, f) in saved_flat {
                st.flat[i] = f;
            }
            st.nes = saved_nes;
            return r;
        }
        "case_cut" => {
            let c = parse_formula(node.get("c")?)?;
            st.extend(std::slice::from_ref(&c));
            let mut r = check_refute_state(st, ab, node.get("pos")?, br);
            st.rewind(m0);
            if r.is_ok() {
                st.extend(&[simp_f(&Formula::not_f(c))]);
                r = check_refute_state(st, ab, node.get("neg")?, br);
            }
            st.rewind(m0);
            return r;
        }
        "case_ite" => {
            let (t, c, tt, et) = (jt(node, "t")?, parse_formula(node.get("c")?)?, jt(node, "tt")?, jt(node, "et")?);
            if term_to_lin(&t) != term_to_lin(&Term::Ite(Box::new(c.clone()), Box::new(tt.clone()), Box::new(et.clone()))) {
                return Err("case_ite mismatch".into());
            }
            st.extend(&[c.clone(), Formula::Cmp(CmpOp::Eq, t.clone(), tt)]);
            let mut r = check_refute_state(st, ab, node.get("ts")?, br);
            st.rewind(m0);
            if r.is_ok() {
                st.extend(&[simp_f(&Formula::not_f(c)), Formula::Cmp(CmpOp::Eq, t, et)]);
                r = check_refute_state(st, ab, node.get("es")?, br);
            }
            st.rewind(m0);
            return r;
        }
        "bv_rup" => {
            check_axioms(&mut st.facts, &st.nes, ab, node.get("ax")?)?;
            bv_rup::check_bv_rup(&st.facts, &st.nes, node)?;
            *br += 1;
            Ok(())
        }
        o => Err(format!("unknown refute node `{o}`")),
    };
    st.rewind(m0);
    res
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

fn check_goal(
    hyps: &[Formula],
    goal: &Formula,
    ab: &BTreeMap<String, (BigInt, BigInt)>,
    gp: &Json<'_>,
    br: &mut usize,
) -> Result<(), String> {
    match gp.get("k")?.s()? {
        "true" => { if *goal != Formula::True { return Err("true leaf on non-True goal".into()); } *br += 1; Ok(()) }
        "assumed" => {
            if !hyps.iter().any(|h| formula_contains_conjunct(h, goal)) {
                return Err("assumed leaf: goal not found in flattened hypotheses".into());
            }
            *br += 1;
            Ok(())
        }
        "split_and" => {
            let Formula::And(fs) = goal else { return Err("split_and non-And".into()); };
            let subs = gp.get("subs")?.a()?; if subs.len() != fs.len() { return Err("split_and arity".into()); }
            for (g, s) in fs.iter().zip(subs) { check_goal(hyps, g, ab, s, br)?; }
            Ok(())
        }
        "intro_imp" => {
            let Formula::Implies(a, b) = goal else { return Err("intro_imp non-Implies".into()); };
            let mut next = hyps.to_vec(); next.push(simp_f(a)); check_goal(&next, b, ab, gp.get("sub")?, br)
        }
        "intro_forall" => {
            let Formula::Forall { var, lo, hi, body } = goal else { return Err("intro_forall non-Forall".into()); };
            let sk = gp.get("sk")?.s()?;
            let mut vs = BTreeSet::new(); hyps.iter().for_each(|h| h.vars(&mut vs)); goal.vars(&mut vs);
            if vs.contains(sk) { return Err(format!("intro_forall `{sk}` not fresh")); }
            let sk_t = Term::Var(sk.into());
            let mut next = hyps.to_vec(); next.extend([Formula::Cmp(CmpOp::Le, lo.clone(), sk_t.clone()), Formula::Cmp(CmpOp::Lt, sk_t.clone(), hi.clone())]);
            check_goal(&next, &simp_f(&body.subst(var, &sk_t)), ab, gp.get("sub")?, br)
        }
        "intro_exists" => {
            let Formula::Exists { var, lo, hi, body } = goal else { return Err("intro_exists non-Exists".into()); };
            let w = jt(gp, "w")?;
            let sub_goal = Formula::and_f(vec![
                simp_f(&Formula::Cmp(CmpOp::Le, lo.clone(), w.clone())),
                simp_f(&Formula::Cmp(CmpOp::Lt, w.clone(), hi.clone())),
                simp_f(&body.subst(var, &w)),
            ]);
            check_goal(hyps, &sub_goal, ab, gp.get("sub")?, br)
        }
        "refute" => {
            let mut st = RefuteState::new();
            st.extend(hyps);
            st.extend(&[simp_f(&Formula::not_f(goal.clone()))]);
            check_refute_state(&mut st, ab, gp.get("tree")?, br)
        }
        o => Err(format!("unknown goal proof `{o}`")),
    }
}

pub(crate) struct VerifiedVc {
    pub(crate) kind: String,
    pub(crate) item: String,
    pub(crate) obligation: String,
    pub(crate) arr_bounds: BTreeMap<String, (BigInt, BigInt)>,
    pub(crate) hyps: Vec<Formula>,
    pub(crate) goal: Formula,
    pub(crate) branches: usize,
}

pub(crate) fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let mut msg = data.to_vec();
    let bit_len = (data.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while (msg.len() % 64) != 56 { msg.push(0); }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for blk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 { w[i] = u32::from_be_bytes([blk[4*i], blk[4*i+1], blk[4*i+2], blk[4*i+3]]); }
        for i in 16..64 {
            let s0 = w[i-15].rotate_right(7) ^ w[i-15].rotate_right(18) ^ (w[i-15] >> 3);
            let s1 = w[i-2].rotate_right(17) ^ w[i-2].rotate_right(19) ^ (w[i-2] >> 10);
            w[i] = w[i-16].wrapping_add(s0).wrapping_add(w[i-7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g; g = f; f = e; e = d.wrapping_add(t1); d = c; c = b; b = a; a = t1.wrapping_add(t2);
        }
        for (hv, dv) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) { *hv = hv.wrapping_add(dv); }
    }
    let mut out = String::with_capacity(64);
    for w in h { use fmt::Write; let _ = write!(out, "{w:08x}"); }
    out
}

fn checker_worker_count() -> usize {
    if let Ok(v) = std::env::var("FLINT_PROOF_JOBS") {
        if let Ok(n) = v.trim().parse::<usize>() {
            return n.clamp(1, 32);
        }
    }
    std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 24))
        .unwrap_or(4)
}

fn check_vc(vi: usize, vc: &Json<'_>) -> Result<VerifiedVc, String> {
    let (kind, item, ob) = (
        vc.get("kind")?.s()?.to_string(),
        vc.get("item")?.s()?.to_string(),
        vc.get("obligation")?.s()?.to_string(),
    );
    let mut ab = BTreeMap::new();
    let Json::Obj(fs) = vc.get("arr_bounds")?.real() else { return Err("arr_bounds must be object".into()); };
    for (k, v) in fs {
        let p = v.a()?;
        if p.len() != 2 { return Err("arr_bounds pair".into()); }
        ab.insert(k.to_string(), (p[0].big()?, p[1].big()?));
    }
    let hyps: Vec<_> = vc.get("hyps")?.a()?.iter().map(|h| Ok(simp_f(&parse_formula(h)?))).collect::<Result<_, String>>()?;
    let goal = simp_f(&parse_formula(vc.get("goal")?)?);
    let mut br = 0;
    check_goal(&hyps, &goal, &ab, vc.get("proof")?, &mut br)
        .map_err(|e| format!("VC #{vi} `{item}::{ob}` INVALID: {e}"))?;
    Ok(VerifiedVc { kind, item, obligation: ob, arr_bounds: ab, hyps, goal, branches: br })
}

fn check_vc_raw(vi: usize, raw_vc: &str) -> Result<VerifiedVc, String> {
    let vc = parse_json(raw_vc)?;
    check_vc(vi, &vc)
}

/// With `allow_empty` (`--allow-sorry`), a trace can have no conditions: the source binding then
/// makes sure that gaps are the only reason.
pub(crate) fn check_bundle(raw: &str, allow_empty: bool) -> Result<(Vec<VerifiedVc>, usize, Option<String>), String> {
    let shell = parse_bundle_shell(raw)?;
    // v2 can share the parts that occur more than once (`defs`). The rest is the same.
    if !matches!(shell.format.as_ref(), "flint-proof-trace-v1" | "flint-proof-trace-v2") {
        return Err("unsupported format".into());
    }
    let source_sha256 = shell.source_sha256.map(|c| c.into_owned());
    let vcs = shell.vc_slices;
    if vcs.is_empty() && !allow_empty { return Err("trace contains 0 verification conditions (empty trace rejected)".into()); }
    let workers = checker_worker_count().min(vcs.len());
    let results: Vec<Result<VerifiedVc, String>> = if workers <= 1 {
        vcs.iter().enumerate().map(|(vi, s)| check_vc_raw(vi, s)).collect()
    } else {
        // Schedule heaviest VCs first (LPT by raw byte size) so parsing + checking both run in parallel
        // and each VC's parsed DOM is dropped immediately upon completion.
        let mut order: Vec<usize> = (0..vcs.len()).collect();
        order.sort_by_key(|&vi| std::cmp::Reverse(vcs[vi].len()));
        let next = std::sync::atomic::AtomicUsize::new(0);
        let collected: std::sync::Mutex<Vec<(usize, Result<VerifiedVc, String>)>> =
            std::sync::Mutex::new(Vec::with_capacity(vcs.len()));
        std::thread::scope(|s| {
            for _ in 0..workers {
                let vcs_ref = &vcs;
                let order_ref = &order;
                let next_ref = &next;
                let collected_ref = &collected;
                s.spawn(move || {
                    let mut local = Vec::new();
                    loop {
                        let k = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if k >= order_ref.len() { break; }
                        let vi = order_ref[k];
                        local.push((vi, check_vc_raw(vi, vcs_ref[vi])));
                    }
                    collected_ref.lock().unwrap().extend(local);
                });
            }
        });
        let mut pairs = collected.into_inner().unwrap();
        pairs.sort_by_key(|(vi, _)| *vi);
        pairs.into_iter().map(|(_, r)| r).collect()
    };
    let (mut verified, mut total_br) = (Vec::with_capacity(vcs.len()), 0usize);
    for r in results {
        let v = r?;
        total_br += v.branches;
        verified.push(v);
    }
    Ok((verified, total_br, source_sha256))
}

pub(crate) fn print_report(
    verified: &[VerifiedVc],
    total_br: usize,
    ms: f64,
    source_path: Option<&str>,
    bound_report: Option<&SourceBindReport>,
) {
    let mut out = std::io::stdout().lock();
    use std::io::Write;
    if let Some(rep) = bound_report {
        if !rep.gaps.is_empty() {
            let _ = writeln!(out, "NOT A FULL PROOF: {} gap(s) allowed via --allow-sorry. The result below is correct only if each gap is true.", rep.gaps.len());
            for g in &rep.gaps { let _ = writeln!(out, "  [gap] {} {}: {}", g.kind, g.item, g.obligation); }
        }
        let ok = if rep.gaps.is_empty() { "OK" } else { "OK EXCEPT GAPS" };
        if rep.unbound_fns.is_empty() {
            let _ = writeln!(out, "{} (source-bound): verified {} VC(s) ({total_br} branch(es)) in {ms:.2} ms", ok, verified.len());
        } else {
            let _ = writeln!(out, "{ok} (source-bound with {} unbound fn(s) allowed via --allow-unbound-fn): verified {} VC(s) ({total_br} branch(es)) in {ms:.2} ms", rep.unbound_fns.len(), verified.len());
        }
        for thm in &rep.theorems {
            let kw = if thm.is_lemma { "lemma" } else { "theorem" };
            let n_vc = verified.iter().filter(|v| (v.kind == "theorem" || v.kind == "lemma") && v.item == thm.name).count();
            let n_br: usize = verified.iter().filter(|v| (v.kind == "theorem" || v.kind == "lemma") && v.item == thm.name).map(|v| v.branches).sum();
            let _ = writeln!(out, "  [{kw}] {}({})  [{} VC(s), {} branch(es)]", thm.name, thm.param_sig, n_vc, n_br);
            for r in &thm.requires { let _ = writeln!(out, "    requires: {r}"); }
            for e in &thm.ensures { let _ = writeln!(out, "    ensures:  {e}"); }
        }
        for pfn in &rep.bound_fns {
            let n_vc = verified.iter().filter(|v| v.kind == "fn" && v.item == pfn.name).count();
            let n_br: usize = verified.iter().filter(|v| v.kind == "fn" && v.item == pfn.name).map(|v| v.branches).sum();
            let _ = writeln!(out, "  [fn (source-bound)] {}({}) -> {}  [{} VC(s), {} branch(es)]", pfn.name, pfn.param_sig, pfn.ret_sig, n_vc, n_br);
            for r in &pfn.requires { let _ = writeln!(out, "    requires: {r}"); }
            for e in &pfn.ensures { let _ = writeln!(out, "    ensures:  {e}"); }
            if let Some(deps) = rep.unproven_termination_deps.get(&pfn.name) {
                let _ = writeln!(out, "    ends only if these unproven functions end: {}", deps.join(", "));
            }
        }
        for (fname, reason) in &rep.unbound_fns {
            let n_vc = verified.iter().filter(|v| v.kind == "fn" && v.item == *fname).count();
            let n_br: usize = verified.iter().filter(|v| v.kind == "fn" && v.item == *fname).map(|v| v.branches).sum();
            let _ = writeln!(out, "  [fn (NOT SOURCE-BOUND; VCG-trusted)] {fname}  [{} VC(s), {} branch(es)]  ({reason})", n_vc, n_br);
            if let Some(deps) = rep.unproven_termination_deps.get(fname) {
                let _ = writeln!(out, "    ends only if these unproven functions end: {}", deps.join(", "));
            }
        }
        if !rep.undefined_specs.is_empty() {
            let _ = writeln!(out, "Not defined: {} spec fn(s) with no body: {}", rep.undefined_specs.len(), rep.undefined_specs.join(", "));
        }
        if !rep.unproven_termination_deps.is_empty() {
            let mut all_deps: BTreeSet<&str> = BTreeSet::new();
            for deps in rep.unproven_termination_deps.values() {
                for d in deps {
                    all_deps.insert(d.as_str());
                }
            }
            let list: Vec<&str> = all_deps.into_iter().collect();
            let _ = writeln!(
                out,
                "Termination dependencies: {} verified fn(s) end only if these unproven functions end: {} (pass --strict-termination to reject)",
                rep.unproven_termination_deps.len(),
                list.join(", ")
            );
        }
        if rep.unbound_fns.is_empty() {
            let _ = writeln!(out, "TCB: flint-check-proof (zero-dep checker; all theorem/lemma and fn VCs regenerated directly from `{}`; Flint VCG not trusted) + Flint type checker, borrow/no-alias checker (`inout` disjoint from live views), and code generation.", source_path.unwrap_or(""));
        } else {
            let _ = writeln!(out, "TCB: flint-check-proof (zero-dep checker; theorem/lemma and source-bound fn VCs regenerated directly from `{}`; {} fn(s) allowed unbound via --allow-unbound-fn rely on Flint VCG) + Flint type checker, borrow/no-alias checker (`inout` disjoint from live views), and code generation.", source_path.unwrap_or(""), rep.unbound_fns.len());
        }
    } else {
        let _ = writeln!(out, "UNBOUND OK (trace not bound to a source file; pass --source <file.fl> to bind statements): verified {} VC(s) ({total_br} branch(es)) in {ms:.2} ms", verified.len());
        let mut seen = BTreeSet::new();
        for v in verified {
            if seen.insert((v.kind.as_str(), v.item.as_str())) {
                let n_vc = verified.iter().filter(|x| x.kind == v.kind && x.item == v.item).count();
                let n_br: usize = verified.iter().filter(|x| x.kind == v.kind && x.item == v.item).map(|x| x.branches).sum();
                let _ = writeln!(out, "  [{}] {}  [{} VC(s), {} branch(es)]", v.kind, v.item, n_vc, n_br);
                if v.kind == "theorem" || v.kind == "lemma" {
                    let _ = writeln!(out, "    goal: {}", v.goal);
                }
            }
        }
        let _ = writeln!(out, "TCB: flint-check-proof (zero-dep checker) + trace VCG statements (UNBOUND; pass --source <file.fl> to bind statements directly to source) + Flint type checker, borrow/no-alias checker, and code generation.");
    }
}
