use super::json_axiom::write_axiom;
use super::share::share;
use super::{GoalProof, LiaProof, RefuteNode, TheoryAxiom, TraceBundle, VcTrace};
use crate::cache::run_parallel;
use crate::logic::{Formula, Term};

// ============================================================================
// 4. Zero-Dependency Compact JSON Serializer
// ============================================================================

pub(super) fn json_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

pub(super) fn write_term(t: &Term, out: &mut String) {
    match t {
        Term::Int(n) => {
            out.push_str("{\"k\":\"int\",\"v\":");
            json_str(&n.to_string(), out);
            out.push('}');
        }
        Term::Var(v) => {
            out.push_str("{\"k\":\"var\",\"n\":");
            json_str(v, out);
            out.push('}');
        }
        Term::Len(a) => {
            out.push_str("{\"k\":\"len\",\"a\":");
            json_str(a, out);
            out.push('}');
        }
        Term::Select { arr, idx } => {
            out.push_str("{\"k\":\"sel\",\"a\":");
            json_str(arr, out);
            out.push_str(",\"i\":");
            write_term(idx, out);
            out.push('}');
        }
        Term::RangeCount { arr, needle, lo, hi } => {
            out.push_str("{\"k\":\"rc\",\"a\":");
            json_str(arr, out);
            out.push_str(",\"n\":");
            write_term(needle, out);
            out.push_str(",\"lo\":");
            write_term(lo, out);
            out.push_str(",\"hi\":");
            write_term(hi, out);
            out.push('}');
        }
        Term::RangeProd { arr, lo, hi } => {
            out.push_str("{\"k\":\"rp\",\"a\":");
            json_str(arr, out);
            out.push_str(",\"lo\":");
            write_term(lo, out);
            out.push_str(",\"hi\":");
            write_term(hi, out);
            out.push('}');
        }
        Term::Ite { cond, then_t, else_t } => {
            out.push_str("{\"k\":\"ite\",\"c\":");
            write_formula(cond, out);
            out.push_str(",\"t\":");
            write_term(then_t, out);
            out.push_str(",\"e\":");
            write_term(else_t, out);
            out.push('}');
        }
        Term::Add(a, b) => write_bin_term("add", a, b, out),
        Term::Sub(a, b) => write_bin_term("sub", a, b, out),
        Term::Mul(a, b) => write_bin_term("mul", a, b, out),
        Term::Div(a, b) => write_bin_term("div", a, b, out),
        Term::Mod(a, b) => write_bin_term("rem", a, b, out),
        Term::BitAnd(a, b) => write_bin_term("band", a, b, out),
        Term::BitOr(a, b) => write_bin_term("bor", a, b, out),
        Term::BitXor(a, b) => write_bin_term("bxor", a, b, out),
        Term::Shl(a, b) => write_bin_term("shl", a, b, out),
        Term::Shr(a, b) => write_bin_term("shr", a, b, out),
        Term::Uninterp { name, args } => {
            out.push_str("{\"k\":\"uf\",\"n\":");
            json_str(name, out);
            out.push_str(",\"args\":[");
            for (i, a) in args.iter().enumerate() {
                if i > 0 { out.push(','); }
                write_term(a, out);
            }
            out.push_str("]}");
        }
    }
}

fn write_bin_term(tag: &str, a: &Term, b: &Term, out: &mut String) {
    out.push_str("{\"k\":");
    json_str(tag, out);
    out.push_str(",\"a\":");
    write_term(a, out);
    out.push_str(",\"b\":");
    write_term(b, out);
    out.push('}');
}

pub(super) fn write_formula(f: &Formula, out: &mut String) {
    match f {
        Formula::True => out.push_str("{\"k\":\"T\"}"),
        Formula::False => out.push_str("{\"k\":\"F\"}"),
        Formula::Eq(a, b) => write_cmp_formula("eq", a, b, out),
        Formula::Ne(a, b) => write_cmp_formula("ne", a, b, out),
        Formula::Lt(a, b) => write_cmp_formula("lt", a, b, out),
        Formula::Le(a, b) => write_cmp_formula("le", a, b, out),
        Formula::Gt(a, b) => write_cmp_formula("gt", a, b, out),
        Formula::Ge(a, b) => write_cmp_formula("ge", a, b, out),
        Formula::Not(x) => {
            out.push_str("{\"k\":\"not\",\"x\":");
            write_formula(x, out);
            out.push('}');
        }
        Formula::And(fs) => {
            out.push_str("{\"k\":\"and\",\"fs\":[");
            for (i, s) in fs.iter().enumerate() {
                if i > 0 { out.push(','); }
                write_formula(s, out);
            }
            out.push_str("]}");
        }
        Formula::Or(fs) => {
            out.push_str("{\"k\":\"or\",\"fs\":[");
            for (i, s) in fs.iter().enumerate() {
                if i > 0 { out.push(','); }
                write_formula(s, out);
            }
            out.push_str("]}");
        }
        Formula::Implies(a, b) => {
            out.push_str("{\"k\":\"imp\",\"a\":");
            write_formula(a, out);
            out.push_str(",\"b\":");
            write_formula(b, out);
            out.push('}');
        }
        Formula::Forall { var, lo, hi, body } => {
            out.push_str("{\"k\":\"forall\",\"v\":");
            json_str(var, out);
            out.push_str(",\"lo\":");
            write_term(lo, out);
            out.push_str(",\"hi\":");
            write_term(hi, out);
            out.push_str(",\"body\":");
            write_formula(body, out);
            out.push('}');
        }
        Formula::Exists { var, lo, hi, body } => {
            out.push_str("{\"k\":\"exists\",\"v\":");
            json_str(var, out);
            out.push_str(",\"lo\":");
            write_term(lo, out);
            out.push_str(",\"hi\":");
            write_term(hi, out);
            out.push_str(",\"body\":");
            write_formula(body, out);
            out.push('}');
        }
    }
}

fn write_cmp_formula(tag: &str, a: &Term, b: &Term, out: &mut String) {
    out.push_str("{\"k\":");
    json_str(tag, out);
    out.push_str(",\"a\":");
    write_term(a, out);
    out.push_str(",\"b\":");
    write_term(b, out);
    out.push('}');
}

fn write_terms_list(terms: &[(usize, String)], out: &mut String) {
    out.push('[');
    for (i, (idx, coeff)) in terms.iter().enumerate() {
        if i > 0 { out.push(','); }
        out.push('[');
        out.push_str(&idx.to_string());
        out.push(',');
        json_str(coeff, out);
        out.push(']');
    }
    out.push(']');
}

pub(super) fn write_lia_proof(p: &LiaProof, out: &mut String) {
    match p {
        LiaProof::Farkas { terms } => {
            out.push_str("{\"k\":\"farkas\",\"terms\":");
            write_terms_list(terms, out);
            out.push('}');
        }
        LiaProof::EqGcd { terms, g } => {
            out.push_str("{\"k\":\"eq_gcd\",\"terms\":");
            write_terms_list(terms, out);
            out.push_str(",\"g\":");
            json_str(g, out);
            out.push('}');
        }
        LiaProof::CutStep { terms, g, is_eq, sub } => {
            out.push_str("{\"k\":\"cut_step\",\"terms\":");
            write_terms_list(terms, out);
            out.push_str(",\"g\":");
            json_str(g, out);
            out.push_str(",\"is_eq\":");
            out.push_str(if *is_eq { "true" } else { "false" });
            out.push_str(",\"sub\":");
            write_lia_proof(sub, out);
            out.push('}');
        }
        LiaProof::IntSplit { var, lo, hi, lo_proof, hi_proof, cases } => {
            out.push_str("{\"k\":\"int_split\",\"var\":");
            write_term(var, out);
            out.push_str(",\"lo\":");
            json_str(lo, out);
            out.push_str(",\"hi\":");
            json_str(hi, out);
            out.push_str(",\"lo_p\":");
            write_lia_proof(lo_proof, out);
            out.push_str(",\"hi_p\":");
            write_lia_proof(hi_proof, out);
            out.push_str(",\"cases\":[");
            for (i, c) in cases.iter().enumerate() {
                if i > 0 { out.push(','); }
                write_lia_proof(c, out);
            }
            out.push_str("]}");
        }
    }
}

pub(super) fn write_eq_pair(p: &(LiaProof, LiaProof), out: &mut String) {
    out.push('[');
    write_lia_proof(&p.0, out);
    out.push(',');
    write_lia_proof(&p.1, out);
    out.push(']');
}

fn write_axioms(axioms: &[TheoryAxiom], out: &mut String) {
    out.push('[');
    for (i, ax) in axioms.iter().enumerate() {
        if i > 0 { out.push(','); }
        write_axiom(ax, out);
    }
    out.push(']');
}

pub(super) fn write_refute(node: &RefuteNode, out: &mut String) {
    match node {
        RefuteNode::FalseLeaf => out.push_str("{\"k\":\"false\"}"),
        RefuteNode::LiaLeaf { axioms, lia } => {
            out.push_str("{\"k\":\"lia\",\"ax\":");
            write_axioms(axioms, out);
            out.push_str(",\"p\":");
            write_lia_proof(lia, out);
            out.push('}');
        }
        RefuteNode::NeRefute { axioms, x, y, lt_proof, gt_proof } => {
            out.push_str("{\"k\":\"ne_ref\",\"ax\":");
            write_axioms(axioms, out);
            out.push_str(",\"x\":");
            write_term(x, out);
            out.push_str(",\"y\":");
            write_term(y, out);
            out.push_str(",\"lt\":");
            write_lia_proof(lt_proof, out);
            out.push_str(",\"gt\":");
            write_lia_proof(gt_proof, out);
            out.push('}');
        }
        RefuteNode::Skolem { forall_formula, sk, sub } => {
            out.push_str("{\"k\":\"skolem\",\"f\":");
            write_formula(forall_formula, out);
            out.push_str(",\"sk\":");
            json_str(sk, out);
            out.push_str(",\"sub\":");
            write_refute(sub, out);
            out.push('}');
        }
        RefuteNode::ExistsElim { exists_formula, sk, sub } => {
            out.push_str("{\"k\":\"exists_elim\",\"f\":");
            write_formula(exists_formula, out);
            out.push_str(",\"sk\":");
            json_str(sk, out);
            out.push_str(",\"sub\":");
            write_refute(sub, out);
            out.push('}');
        }
        RefuteNode::ForallInst { axioms, forall_formula, witness, lo_proof, hi_proof, sub } => {
            out.push_str("{\"k\":\"finst\",\"ax\":");
            write_axioms(axioms, out);
            out.push_str(",\"f\":");
            write_formula(forall_formula, out);
            out.push_str(",\"w\":");
            write_term(witness, out);
            out.push_str(",\"lo_p\":");
            write_lia_proof(lo_proof, out);
            out.push_str(",\"hi_p\":");
            write_lia_proof(hi_proof, out);
            out.push_str(",\"sub\":");
            write_refute(sub, out);
            out.push('}');
        }
        RefuteNode::CaseOr { axioms, or_formula, branches } => {
            out.push_str("{\"k\":\"case_or\",\"ax\":");
            write_axioms(axioms, out);
            out.push_str(",\"f\":");
            write_formula(or_formula, out);
            out.push_str(",\"br\":[");
            for (i, b) in branches.iter().enumerate() {
                if i > 0 { out.push(','); }
                write_refute(b, out);
            }
            out.push_str("]}");
        }
        RefuteNode::CaseNe { x, y, lt, gt } => {
            out.push_str("{\"k\":\"case_ne\",\"x\":");
            write_term(x, out);
            out.push_str(",\"y\":");
            write_term(y, out);
            out.push_str(",\"lt\":");
            write_refute(lt, out);
            out.push_str(",\"gt\":");
            write_refute(gt, out);
            out.push('}');
        }
        RefuteNode::CaseCut { cond, pos, neg } => {
            out.push_str("{\"k\":\"case_cut\",\"c\":");
            write_formula(cond, out);
            out.push_str(",\"pos\":");
            write_refute(pos, out);
            out.push_str(",\"neg\":");
            write_refute(neg, out);
            out.push('}');
        }
        RefuteNode::CaseIte { ite_term, cond, then_term, else_term, then_sub, else_sub } => {
            out.push_str("{\"k\":\"case_ite\",\"t\":");
            write_term(ite_term, out);
            out.push_str(",\"c\":");
            write_formula(cond, out);
            out.push_str(",\"tt\":");
            write_term(then_term, out);
            out.push_str(",\"et\":");
            write_term(else_term, out);
            out.push_str(",\"ts\":");
            write_refute(then_sub, out);
            out.push_str(",\"es\":");
            write_refute(else_sub, out);
            out.push('}');
        }
        RefuteNode::BvRup { axioms, cert } => {
            out.push_str("{\"k\":\"bv_rup\",\"ax\":");
            write_axioms(axioms, out);
            out.push_str(",\"vb\":[");
            for (i, (t, w, lo_p, hi_p)) in cert.var_bounds.iter().enumerate() {
                if i > 0 { out.push(','); }
                out.push_str("{\"t\":");
                write_term(t, out);
                out.push_str(",\"w\":");
                out.push_str(&w.to_string());
                out.push_str(",\"lo\":");
                write_lia_proof(lo_p, out);
                out.push_str(",\"hi\":");
                write_lia_proof(hi_p, out);
                out.push('}');
            }
            out.push_str("],\"sb\":[");
            for (i, (t, sm, lo_p, hi_p)) in cert.shl_bounds.iter().enumerate() {
                if i > 0 { out.push(','); }
                out.push_str("{\"t\":");
                write_term(t, out);
                out.push_str(",\"m\":");
                out.push_str(&sm.to_string());
                out.push_str(",\"lo\":");
                write_lia_proof(lo_p, out);
                out.push_str(",\"hi\":");
                write_lia_proof(hi_p, out);
                out.push('}');
            }
            out.push_str("],\"nn\":[");
            for (i, (t, p)) in cert.nonneg_subexprs.iter().enumerate() {
                if i > 0 { out.push(','); }
                out.push_str("{\"t\":");
                write_term(t, out);
                out.push_str(",\"p\":");
                write_lia_proof(p, out);
                out.push('}');
            }
            out.push_str("],\"fi\":[");
            for (i, &idx) in cert.fact_idxs.iter().enumerate() {
                if i > 0 { out.push(','); }
                out.push_str(&idx.to_string());
            }
            out.push_str("],\"ni\":[");
            for (i, &idx) in cert.ne_idxs.iter().enumerate() {
                if i > 0 { out.push(','); }
                out.push_str(&idx.to_string());
            }
            out.push_str("],\"rup\":[");
            for (i, cl) in cert.rup_clauses.iter().enumerate() {
                if i > 0 { out.push(','); }
                out.push('[');
                for (j, &l) in cl.iter().enumerate() {
                    if j > 0 { out.push(','); }
                    out.push_str(&l.to_string());
                }
                out.push(']');
            }
            out.push_str("]}");
        }
    }
}

fn write_goal_proof(gp: &GoalProof, out: &mut String) {
    match gp {
        GoalProof::TrueLeaf => out.push_str("{\"k\":\"true\"}"),
        GoalProof::Assumed => out.push_str("{\"k\":\"assumed\"}"),
        GoalProof::SplitAnd(subs) => {
            out.push_str("{\"k\":\"split_and\",\"subs\":[");
            for (i, s) in subs.iter().enumerate() {
                if i > 0 { out.push(','); }
                write_goal_proof(s, out);
            }
            out.push_str("]}");
        }
        GoalProof::IntroImp(sub) => {
            out.push_str("{\"k\":\"intro_imp\",\"sub\":");
            write_goal_proof(sub, out);
            out.push('}');
        }
        GoalProof::IntroForall { sk, sub } => {
            out.push_str("{\"k\":\"intro_forall\",\"sk\":");
            json_str(sk, out);
            out.push_str(",\"sub\":");
            write_goal_proof(sub, out);
            out.push('}');
        }
        GoalProof::IntroExists { witness, sub } => {
            out.push_str("{\"k\":\"intro_exists\",\"w\":");
            write_term(witness, out);
            out.push_str(",\"sub\":");
            write_goal_proof(sub, out);
            out.push('}');
        }
        GoalProof::Refute(r) => {
            out.push_str("{\"k\":\"refute\",\"tree\":");
            write_refute(r, out);
            out.push('}');
        }
    }
}

impl TraceBundle {
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(4096);
        out.push_str("{\"format\":");
        json_str(&self.format_version, &mut out);
        out.push_str(",\"kernel\":");
        json_str(&self.kernel_version, &mut out);
        out.push_str(",\"compiler\":");
        json_str(&self.compiler_fingerprint, &mut out);
        out.push_str(",\"source\":");
        json_str(&self.source_file, &mut out);
        out.push_str(",\"source_sha256\":");
        json_str(&self.source_sha256, &mut out);
        out.push_str(",\"vcs\":[");
        let vcs = run_parallel(
            self.vcs.len(),
            crate::proof_worker_count(),
            |i| self.vcs[i].hyps.len(),
            |i| share(&self.vcs[i].to_json()),
        );
        for (i, vc) in vcs.iter().enumerate() {
            if i > 0 { out.push(','); }
            out.push_str(vc);
        }
        out.push_str("]}\n");
        out
    }
}

impl VcTrace {
    fn to_json(&self) -> String {
        let (vc, mut buf) = (self, String::with_capacity(4096));
        let out = &mut buf;
        out.push_str("{\"kind\":");
        json_str(&vc.item_kind, out);
        out.push_str(",\"item\":");
        json_str(&vc.item_name, out);
        out.push_str(",\"obligation\":");
        json_str(&vc.obligation, out);
        out.push_str(",\"arr_bounds\":{");
        for (bi, (arr, (lo, hi))) in vc.arr_bounds.iter().enumerate() {
            if bi > 0 { out.push(','); }
            json_str(arr, out);
            out.push_str(":[");
            json_str(&lo.to_string(), out);
            out.push(',');
            json_str(&hi.to_string(), out);
            out.push(']');
        }
        out.push_str("},\"hyps\":[");
        for (hi, h) in vc.hyps.iter().enumerate() {
            if hi > 0 { out.push(','); }
            write_formula(h, out);
        }
        out.push_str("],\"goal\":");
        write_formula(&vc.goal, out);
        out.push_str(",\"proof\":");
        write_goal_proof(&vc.proof, out);
        out.push('}');
        buf
    }
}
