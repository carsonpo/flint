use super::json::{json_str, write_eq_pair, write_formula, write_lia_proof, write_refute, write_term};
use super::TheoryAxiom;

pub(super) fn write_axiom(ax: &TheoryAxiom, out: &mut String) {
    match ax {
        TheoryAxiom::NeTighten { x, y, x_le_y, le_proof } => {
            out.push_str("{\"k\":\"ne_tighten\",\"x\":");
            write_term(x, out);
            out.push_str(",\"y\":");
            write_term(y, out);
            out.push_str(",\"x_le_y\":");
            out.push_str(if *x_le_y { "true" } else { "false" });
            out.push_str(",\"p\":");
            write_lia_proof(le_proof, out);
            out.push('}');
        }
        TheoryAxiom::LenNonNeg { arr } => {
            out.push_str("{\"k\":\"len_nn\",\"a\":");
            json_str(arr, out);
            out.push('}');
        }
        TheoryAxiom::ArrBounds { arr, idx } => {
            out.push_str("{\"k\":\"arr_b\",\"a\":");
            json_str(arr, out);
            out.push_str(",\"i\":");
            write_term(idx, out);
            out.push('}');
        }
        TheoryAxiom::LoadU64Bounds { name, args } => {
            out.push_str("{\"k\":\"u64_b\",\"n\":");
            json_str(name, out);
            out.push_str(",\"args\":[");
            for (i, a) in args.iter().enumerate() {
                if i > 0 { out.push(','); }
                write_term(a, out);
            }
            out.push_str("]}");
        }
        TheoryAxiom::DivModConst { num, denom, n_nn } => {
            out.push_str("{\"k\":\"dm_c\",\"n\":");
            write_term(num, out);
            out.push_str(",\"d\":");
            json_str(&denom.to_string(), out);
            out.push_str(",\"p_nn\":");
            write_lia_proof(n_nn, out);
            out.push('}');
        }
        TheoryAxiom::DivConstExact { num, denom, k, eq_lo, eq_hi } => {
            out.push_str("{\"k\":\"dc_ex\",\"n\":");
            write_term(num, out);
            out.push_str(",\"d\":");
            json_str(&denom.to_string(), out);
            out.push_str(",\"v\":");
            json_str(&k.to_string(), out);
            out.push_str(",\"p\":");
            write_eq_pair(&(eq_lo.clone(), eq_hi.clone()), out);
            out.push('}');
        }
        TheoryAxiom::ModConstPeriod { num, denom, k, base_nn, base_lt } => {
            out.push_str("{\"k\":\"mc_per\",\"n\":");
            write_term(num, out);
            out.push_str(",\"d\":");
            json_str(&denom.to_string(), out);
            out.push_str(",\"v\":");
            json_str(&k.to_string(), out);
            out.push_str(",\"p1\":");
            write_lia_proof(base_nn, out);
            out.push_str(",\"p2\":");
            write_lia_proof(base_lt, out);
            out.push('}');
        }
        TheoryAxiom::DivVarBounds { num, denom, d_pos, n_nn } => {
            out.push_str("{\"k\":\"dv_b\",\"n\":");
            write_term(num, out);
            out.push_str(",\"d\":");
            write_term(denom, out);
            out.push_str(",\"p1\":");
            write_lia_proof(d_pos, out);
            out.push_str(",\"p2\":");
            write_lia_proof(n_nn, out);
            out.push('}');
        }
        TheoryAxiom::DivModVar { num, denom, d_pos, n_nn } => {
            out.push_str("{\"k\":\"dm_v\",\"n\":");
            write_term(num, out);
            out.push_str(",\"d\":");
            write_term(denom, out);
            out.push_str(",\"p1\":");
            write_lia_proof(d_pos, out);
            out.push_str(",\"p2\":");
            write_lia_proof(n_nn, out);
            out.push('}');
        }
        TheoryAxiom::DivVarConst { num, denom, k, eq_lo, eq_hi, n_nn } => {
            out.push_str("{\"k\":\"dv_c\",\"n\":");
            write_term(num, out);
            out.push_str(",\"d\":");
            write_term(denom, out);
            out.push_str(",\"v\":");
            json_str(&k.to_string(), out);
            out.push_str(",\"p\":");
            write_eq_pair(&(eq_lo.clone(), eq_hi.clone()), out);
            out.push_str(",\"p_nn\":");
            write_lia_proof(n_nn, out);
            out.push('}');
        }
        TheoryAxiom::ModVarBounds { num, denom, d_pos, n_nn } => {
            out.push_str("{\"k\":\"mv_b\",\"n\":");
            write_term(num, out);
            out.push_str(",\"d\":");
            write_term(denom, out);
            out.push_str(",\"p1\":");
            write_lia_proof(d_pos, out);
            out.push_str(",\"p2\":");
            write_lia_proof(n_nn, out);
            out.push('}');
        }
        TheoryAxiom::ModVarConst { num, denom, k, eq_lo, eq_hi, n_nn } => {
            out.push_str("{\"k\":\"mv_c\",\"n\":");
            write_term(num, out);
            out.push_str(",\"d\":");
            write_term(denom, out);
            out.push_str(",\"v\":");
            json_str(&k.to_string(), out);
            out.push_str(",\"p\":");
            write_eq_pair(&(eq_lo.clone(), eq_hi.clone()), out);
            out.push_str(",\"p_nn\":");
            write_lia_proof(n_nn, out);
            out.push('}');
        }
        TheoryAxiom::ModVarAlign { a, d, a_nn, d_pos } => {
            out.push_str("{\"k\":\"mv_al\",\"a\":");
            write_term(a, out);
            out.push_str(",\"d\":");
            write_term(d, out);
            out.push_str(",\"p1\":");
            write_lia_proof(a_nn, out);
            out.push_str(",\"p2\":");
            write_lia_proof(d_pos, out);
            out.push('}');
        }
        TheoryAxiom::ModVarMult { k, d, swapped, k_nn, d_pos } => {
            out.push_str("{\"k\":\"mv_mu\",\"a\":");
            write_term(k, out);
            out.push_str(",\"d\":");
            write_term(d, out);
            out.push_str(",\"sw\":");
            out.push_str(if *swapped { "true" } else { "false" });
            out.push_str(",\"p1\":");
            write_lia_proof(k_nn, out);
            out.push_str(",\"p2\":");
            write_lia_proof(d_pos, out);
            out.push('}');
        }
        TheoryAxiom::ModVarSpacing { n1, n2, d, d_pos, r1_lo, r1_hi, r2_lo, r2_hi, lt_pf } => {
            out.push_str("{\"k\":\"mv_sp\",\"n1\":");
            write_term(n1, out);
            out.push_str(",\"n2\":");
            write_term(n2, out);
            out.push_str(",\"d\":");
            write_term(d, out);
            out.push_str(",\"dp\":");
            write_lia_proof(d_pos, out);
            out.push_str(",\"r1\":");
            write_eq_pair(&(r1_lo.clone(), r1_hi.clone()), out);
            out.push_str(",\"r2\":");
            write_eq_pair(&(r2_lo.clone(), r2_hi.clone()), out);
            out.push_str(",\"lt\":");
            write_lia_proof(lt_pf, out);
            out.push('}');
        }
        TheoryAxiom::MulNonNeg { a, b, a_nn, b_nn } => {
            out.push_str("{\"k\":\"m_nn\",\"a\":");
            write_term(a, out);
            out.push_str(",\"b\":");
            write_term(b, out);
            out.push_str(",\"p1\":");
            write_lia_proof(a_nn, out);
            out.push_str(",\"p2\":");
            write_lia_proof(b_nn, out);
            out.push('}');
        }
        TheoryAxiom::MulConst { a, b, k, on_lhs, eq_lo, eq_hi } => {
            out.push_str("{\"k\":\"m_c\",\"a\":");
            write_term(a, out);
            out.push_str(",\"b\":");
            write_term(b, out);
            out.push_str(",\"v\":");
            json_str(&k.to_string(), out);
            out.push_str(",\"lhs\":");
            out.push_str(if *on_lhs { "true" } else { "false" });
            out.push_str(",\"p\":");
            write_eq_pair(&(eq_lo.clone(), eq_hi.clone()), out);
            out.push('}');
        }
        TheoryAxiom::MulDivLe { a, b, num, is_const_div, swapped, b_pos, a_nn, num_nn, le_q } => {
            out.push_str("{\"k\":\"md_le\",\"a\":");
            write_term(a, out);
            out.push_str(",\"b\":");
            write_term(b, out);
            out.push_str(",\"n\":");
            write_term(num, out);
            out.push_str(",\"cd\":");
            out.push_str(if *is_const_div { "true" } else { "false" });
            out.push_str(",\"sw\":");
            out.push_str(if *swapped { "true" } else { "false" });
            out.push_str(",\"p1\":");
            write_lia_proof(b_pos, out);
            out.push_str(",\"p2\":");
            write_lia_proof(a_nn, out);
            out.push_str(",\"p3\":");
            write_lia_proof(num_nn, out);
            out.push_str(",\"p4\":");
            write_lia_proof(le_q, out);
            out.push('}');
        }
        TheoryAxiom::MulDivConverse { a, b, num, is_const_div, swapped, b_pos, a_nn, num_nn, le_num } => {
            out.push_str("{\"k\":\"md_conv\",\"a\":");
            write_term(a, out);
            out.push_str(",\"b\":");
            write_term(b, out);
            out.push_str(",\"n\":");
            write_term(num, out);
            out.push_str(",\"cd\":");
            out.push_str(if *is_const_div { "true" } else { "false" });
            out.push_str(",\"sw\":");
            out.push_str(if *swapped { "true" } else { "false" });
            out.push_str(",\"p1\":");
            write_lia_proof(b_pos, out);
            out.push_str(",\"p2\":");
            write_lia_proof(a_nn, out);
            out.push_str(",\"p3\":");
            write_lia_proof(num_nn, out);
            out.push_str(",\"p4\":");
            write_lia_proof(le_num, out);
            out.push('}');
        }
        TheoryAxiom::MulUb { a, b, ua, ub, a_nn, b_nn, a_le, b_le } => {
            out.push_str("{\"k\":\"m_ub\",\"a\":");
            write_term(a, out);
            out.push_str(",\"b\":");
            write_term(b, out);
            out.push_str(",\"ua\":");
            json_str(&ua.to_string(), out);
            out.push_str(",\"ub\":");
            json_str(&ub.to_string(), out);
            out.push_str(",\"p1\":");
            write_lia_proof(a_nn, out);
            out.push_str(",\"p2\":");
            write_lia_proof(b_nn, out);
            out.push_str(",\"p3\":");
            write_lia_proof(a_le, out);
            out.push_str(",\"p4\":");
            write_lia_proof(b_le, out);
            out.push('}');
        }
        TheoryAxiom::MulDistConst { a, b, c } => {
            out.push_str("{\"k\":\"m_dist_c\",\"a\":");
            write_term(a, out);
            out.push_str(",\"b\":");
            write_term(b, out);
            out.push_str(",\"c\":");
            json_str(&c.to_string(), out);
            out.push('}');
        }
        TheoryAxiom::PolyEq { lhs, rhs } => {
            out.push_str("{\"k\":\"poly_eq\",\"lhs\":");
            write_term(lhs, out);
            out.push_str(",\"rhs\":");
            write_term(rhs, out);
            out.push('}');
        }
        TheoryAxiom::DivModExact { num, denom, quot, d_pos, eq_lo, eq_hi } => {
            out.push_str("{\"k\":\"dm_exact\",\"n\":");
            write_term(num, out);
            out.push_str(",\"d\":");
            write_term(denom, out);
            out.push_str(",\"q\":");
            write_term(quot, out);
            out.push_str(",\"dp\":");
            write_lia_proof(d_pos, out);
            out.push_str(",\"eq\":");
            write_eq_pair(&(eq_lo.clone(), eq_hi.clone()), out);
            out.push('}');
        }
        TheoryAxiom::MulBounds { a, b, la, ua, lb, ub, a_ge, a_le, b_ge, b_le } => {
            out.push_str("{\"k\":\"m_bounds\",\"a\":");
            write_term(a, out);
            out.push_str(",\"b\":");
            write_term(b, out);
            out.push_str(",\"la\":");
            json_str(&la.to_string(), out);
            out.push_str(",\"ua\":");
            json_str(&ua.to_string(), out);
            out.push_str(",\"lb\":");
            json_str(&lb.to_string(), out);
            out.push_str(",\"ub\":");
            json_str(&ub.to_string(), out);
            out.push_str(",\"p1\":");
            write_lia_proof(a_ge, out);
            out.push_str(",\"p2\":");
            write_lia_proof(a_le, out);
            out.push_str(",\"p3\":");
            write_lia_proof(b_ge, out);
            out.push_str(",\"p4\":");
            write_lia_proof(b_le, out);
            out.push('}');
        }
        TheoryAxiom::MulMono { a1, a2, b, strict, a_cmp, b_nn } => {
            out.push_str("{\"k\":\"m_mono\",\"a1\":");
            write_term(a1, out);
            out.push_str(",\"a2\":");
            write_term(a2, out);
            out.push_str(",\"b\":");
            write_term(b, out);
            out.push_str(",\"st\":");
            out.push_str(if *strict { "true" } else { "false" });
            out.push_str(",\"p1\":");
            write_lia_proof(a_cmp, out);
            out.push_str(",\"p2\":");
            write_lia_proof(b_nn, out);
            out.push('}');
        }
        TheoryAxiom::IteBounds { ite_term, cond, lo, hi } => {
            out.push_str("{\"k\":\"ite_b\",\"t\":");
            write_term(ite_term, out);
            out.push_str(",\"c\":");
            write_formula(cond, out);
            out.push_str(",\"lo\":");
            json_str(&lo.to_string(), out);
            out.push_str(",\"hi\":");
            json_str(&hi.to_string(), out);
            out.push('}');
        }
        TheoryAxiom::IteEval { ite_term, cond, then_term, else_term, is_then, cond_proof } => {
            out.push_str("{\"k\":\"ite_ev\",\"t\":");
            write_term(ite_term, out);
            out.push_str(",\"c\":");
            write_formula(cond, out);
            out.push_str(",\"tt\":");
            write_term(then_term, out);
            out.push_str(",\"et\":");
            write_term(else_term, out);
            out.push_str(",\"th\":");
            out.push_str(if *is_then { "true" } else { "false" });
            out.push_str(",\"p\":");
            write_refute(cond_proof, out);
            out.push('}');
        }
        TheoryAxiom::RangeCountBounds { arr, needle, lo, hi, le_pf } => {
            out.push_str("{\"k\":\"rc_b\",\"a\":");
            json_str(arr, out);
            out.push_str(",\"n\":");
            write_term(needle, out);
            out.push_str(",\"lo\":");
            write_term(lo, out);
            out.push_str(",\"hi\":");
            write_term(hi, out);
            if let Some(p) = le_pf {
                out.push_str(",\"p\":");
                write_lia_proof(p, out);
            }
            out.push('}');
        }
        TheoryAxiom::RangeCountEmpty { arr, needle, lo, hi, le_pf } => {
            out.push_str("{\"k\":\"rc_e\",\"a\":");
            json_str(arr, out);
            out.push_str(",\"n\":");
            write_term(needle, out);
            out.push_str(",\"lo\":");
            write_term(lo, out);
            out.push_str(",\"hi\":");
            write_term(hi, out);
            out.push_str(",\"p\":");
            write_lia_proof(le_pf, out);
            out.push('}');
        }
        TheoryAxiom::RangeCountUnfold { arr, needle, lo, hi1, k, lo_le_hi1 } => {
            out.push_str("{\"k\":\"rc_u\",\"a\":");
            json_str(arr, out);
            out.push_str(",\"n\":");
            write_term(needle, out);
            out.push_str(",\"lo\":");
            write_term(lo, out);
            out.push_str(",\"hi1\":");
            write_term(hi1, out);
            out.push_str(",\"steps\":");
            json_str(&k.to_string(), out);
            out.push_str(",\"p\":");
            write_lia_proof(lo_le_hi1, out);
            out.push('}');
        }
        TheoryAxiom::RangeCountAdd {
            arr, needle, lo1, hi1, lo2, hi2, lo3, hi3, mid_eq, lo_eq, hi_eq, le1, le2,
        } => {
            out.push_str("{\"k\":\"rc_add\",\"a\":");
            json_str(arr, out);
            out.push_str(",\"n\":");
            write_term(needle, out);
            out.push_str(",\"lo1\":");
            write_term(lo1, out);
            out.push_str(",\"hi1\":");
            write_term(hi1, out);
            out.push_str(",\"lo2\":");
            write_term(lo2, out);
            out.push_str(",\"hi2\":");
            write_term(hi2, out);
            out.push_str(",\"lo3\":");
            write_term(lo3, out);
            out.push_str(",\"hi3\":");
            write_term(hi3, out);
            out.push_str(",\"pm\":");
            write_eq_pair(mid_eq, out);
            out.push_str(",\"pl\":");
            write_eq_pair(lo_eq, out);
            out.push_str(",\"ph\":");
            write_eq_pair(hi_eq, out);
            out.push_str(",\"p1\":");
            write_lia_proof(le1, out);
            out.push_str(",\"p2\":");
            write_lia_proof(le2, out);
            out.push('}');
        }
        TheoryAxiom::RangeProdNonNeg { arr, lo, hi } => {
            out.push_str("{\"k\":\"rp_nn\",\"a\":");
            json_str(arr, out);
            out.push_str(",\"lo\":");
            write_term(lo, out);
            out.push_str(",\"hi\":");
            write_term(hi, out);
            out.push('}');
        }
        TheoryAxiom::RangeProdEmpty { arr, lo, hi, le_pf } => {
            out.push_str("{\"k\":\"rp_e\",\"a\":");
            json_str(arr, out);
            out.push_str(",\"lo\":");
            write_term(lo, out);
            out.push_str(",\"hi\":");
            write_term(hi, out);
            out.push_str(",\"p\":");
            write_lia_proof(le_pf, out);
            out.push('}');
        }
        TheoryAxiom::RangeProdUnfold { arr, lo1, hi1, lo2, lo_eq, lo_le_hi1 } => {
            out.push_str("{\"k\":\"rp_u\",\"a\":");
            json_str(arr, out);
            out.push_str(",\"lo1\":");
            write_term(lo1, out);
            out.push_str(",\"hi1\":");
            write_term(hi1, out);
            out.push_str(",\"lo2\":");
            write_term(lo2, out);
            out.push_str(",\"pe\":");
            write_eq_pair(lo_eq, out);
            out.push_str(",\"p\":");
            write_lia_proof(lo_le_hi1, out);
            out.push('}');
        }
        TheoryAxiom::Congruence { t1, t2, arg_eqs } => {
            out.push_str("{\"k\":\"cong\",\"t1\":");
            write_term(t1, out);
            out.push_str(",\"t2\":");
            write_term(t2, out);
            out.push_str(",\"ps\":[");
            for (i, p) in arg_eqs.iter().enumerate() {
                if i > 0 { out.push(','); }
                write_eq_pair(p, out);
            }
            out.push_str("]}");
        }
        TheoryAxiom::BitAndRange { a, b, a_nn, b_nn } => {
            out.push_str("{\"k\":\"band_r\",\"a\":");
            write_term(a, out);
            out.push_str(",\"b\":");
            write_term(b, out);
            out.push_str(",\"p1\":");
            write_lia_proof(a_nn, out);
            out.push_str(",\"p2\":");
            write_lia_proof(b_nn, out);
            out.push('}');
        }
        TheoryAxiom::BitOrRange { a, b, a_nn, b_nn } => {
            out.push_str("{\"k\":\"bor_r\",\"a\":");
            write_term(a, out);
            out.push_str(",\"b\":");
            write_term(b, out);
            out.push_str(",\"p1\":");
            write_lia_proof(a_nn, out);
            out.push_str(",\"p2\":");
            write_lia_proof(b_nn, out);
            out.push('}');
        }
        TheoryAxiom::BitXorRange { a, b, a_nn, b_nn } => {
            out.push_str("{\"k\":\"bxor_r\",\"a\":");
            write_term(a, out);
            out.push_str(",\"b\":");
            write_term(b, out);
            out.push_str(",\"p1\":");
            write_lia_proof(a_nn, out);
            out.push_str(",\"p2\":");
            write_lia_proof(b_nn, out);
            out.push('}');
        }
        TheoryAxiom::BitPow2Ub { is_xor, a, b, k, a_nn, b_nn, a_lt, b_lt } => {
            out.push_str("{\"k\":\"b_p2ub\",\"xor\":");
            out.push_str(if *is_xor { "true" } else { "false" });
            out.push_str(",\"a\":");
            write_term(a, out);
            out.push_str(",\"b\":");
            write_term(b, out);
            out.push_str(",\"bits\":");
            out.push_str(&k.to_string());
            out.push_str(",\"p1\":");
            write_lia_proof(a_nn, out);
            out.push_str(",\"p2\":");
            write_lia_proof(b_nn, out);
            out.push_str(",\"p3\":");
            write_lia_proof(a_lt, out);
            out.push_str(",\"p4\":");
            write_lia_proof(b_lt, out);
            out.push('}');
        }
        TheoryAxiom::BitAddIdentity { a, b, a_nn, b_nn } => {
            out.push_str("{\"k\":\"b_add\",\"a\":");
            write_term(a, out);
            out.push_str(",\"b\":");
            write_term(b, out);
            out.push_str(",\"p1\":");
            write_lia_proof(a_nn, out);
            out.push_str(",\"p2\":");
            write_lia_proof(b_nn, out);
            out.push('}');
        }
        TheoryAxiom::BitDisjoint { a, b, q, k, a_nn, a_lt, q_nn, b_eq } => {
            out.push_str("{\"k\":\"b_disj\",\"a\":");
            write_term(a, out);
            out.push_str(",\"b\":");
            write_term(b, out);
            out.push_str(",\"q\":");
            write_term(q, out);
            out.push_str(",\"bits\":");
            out.push_str(&k.to_string());
            out.push_str(",\"p1\":");
            write_lia_proof(a_nn, out);
            out.push_str(",\"p2\":");
            write_lia_proof(a_lt, out);
            out.push_str(",\"p3\":");
            write_lia_proof(q_nn, out);
            out.push_str(",\"pe\":");
            write_eq_pair(b_eq, out);
            out.push('}');
        }
        TheoryAxiom::BitEqId { op, a, b, eq_p } => {
            out.push_str("{\"k\":\"b_eqid\",\"op\":");
            out.push_str(&op.to_string());
            out.push_str(",\"a\":");
            write_term(a, out);
            out.push_str(",\"b\":");
            write_term(b, out);
            out.push_str(",\"p\":");
            write_eq_pair(eq_p, out);
            out.push('}');
        }
        TheoryAxiom::BitZeroId { op, a, b, on_lhs, eq_p } => {
            out.push_str("{\"k\":\"b_zid\",\"op\":");
            out.push_str(&op.to_string());
            out.push_str(",\"a\":");
            write_term(a, out);
            out.push_str(",\"b\":");
            write_term(b, out);
            out.push_str(",\"lhs\":");
            out.push_str(if *on_lhs { "true" } else { "false" });
            out.push_str(",\"p\":");
            write_eq_pair(eq_p, out);
            out.push('}');
        }
        TheoryAxiom::ShrRange { a, s, a_nn, s_nn } => {
            out.push_str("{\"k\":\"shr_r\",\"a\":");
            write_term(a, out);
            out.push_str(",\"s\":");
            write_term(s, out);
            out.push_str(",\"p1\":");
            write_lia_proof(a_nn, out);
            out.push_str(",\"p2\":");
            write_lia_proof(s_nn, out);
            out.push('}');
        }
        TheoryAxiom::ShrBound { a, s, k, a_nn, s_ge_k } => {
            out.push_str("{\"k\":\"shr_b\",\"a\":");
            write_term(a, out);
            out.push_str(",\"s\":");
            write_term(s, out);
            out.push_str(",\"bits\":");
            out.push_str(&k.to_string());
            out.push_str(",\"p1\":");
            write_lia_proof(a_nn, out);
            out.push_str(",\"p2\":");
            write_lia_proof(s_ge_k, out);
            out.push('}');
        }
        TheoryAxiom::ShrConst { a, s, k, a_nn, s_eq } => {
            out.push_str("{\"k\":\"shr_c\",\"a\":");
            write_term(a, out);
            out.push_str(",\"s\":");
            write_term(s, out);
            out.push_str(",\"bits\":");
            out.push_str(&k.to_string());
            out.push_str(",\"p1\":");
            write_lia_proof(a_nn, out);
            out.push_str(",\"pe\":");
            write_eq_pair(s_eq, out);
            out.push('}');
        }
        TheoryAxiom::ShlRange { a, s, a_nn, s_nn } => {
            out.push_str("{\"k\":\"shl_r\",\"a\":");
            write_term(a, out);
            out.push_str(",\"s\":");
            write_term(s, out);
            out.push_str(",\"p1\":");
            write_lia_proof(a_nn, out);
            out.push_str(",\"p2\":");
            write_lia_proof(s_nn, out);
            out.push('}');
        }
        TheoryAxiom::ShlBound { a, s, k, is_ub, a_nn, s_nn, s_cmp } => {
            out.push_str("{\"k\":\"shl_b\",\"a\":");
            write_term(a, out);
            out.push_str(",\"s\":");
            write_term(s, out);
            out.push_str(",\"bits\":");
            out.push_str(&k.to_string());
            out.push_str(",\"ub\":");
            out.push_str(if *is_ub { "true" } else { "false" });
            out.push_str(",\"p1\":");
            write_lia_proof(a_nn, out);
            out.push_str(",\"p2\":");
            write_lia_proof(s_nn, out);
            out.push_str(",\"p3\":");
            write_lia_proof(s_cmp, out);
            out.push('}');
        }
        TheoryAxiom::ShlConst { a, s, k, a_nn, s_eq } => {
            out.push_str("{\"k\":\"shl_c\",\"a\":");
            write_term(a, out);
            out.push_str(",\"s\":");
            write_term(s, out);
            out.push_str(",\"bits\":");
            out.push_str(&k.to_string());
            out.push_str(",\"p1\":");
            write_lia_proof(a_nn, out);
            out.push_str(",\"pe\":");
            write_eq_pair(s_eq, out);
            out.push('}');
        }
        TheoryAxiom::ShlShrRoundtrip { x, s, x_nn, s_nn } => {
            out.push_str("{\"k\":\"shl_shr\",\"x\":");
            write_term(x, out);
            out.push_str(",\"s\":");
            write_term(s, out);
            out.push_str(",\"p1\":");
            write_lia_proof(x_nn, out);
            out.push_str(",\"p2\":");
            write_lia_proof(s_nn, out);
            out.push('}');
        }
        TheoryAxiom::ShrDivPow2 { x, s, x_nn, s_nn } => {
            out.push_str("{\"k\":\"shr_div\",\"x\":");
            write_term(x, out);
            out.push_str(",\"s\":");
            write_term(s, out);
            out.push_str(",\"p1\":");
            write_lia_proof(x_nn, out);
            out.push_str(",\"p2\":");
            write_lia_proof(s_nn, out);
            out.push('}');
        }
        TheoryAxiom::ShlMulPow2 { x, s, x_nn, s_nn } => {
            out.push_str("{\"k\":\"shl_mul\",\"x\":");
            write_term(x, out);
            out.push_str(",\"s\":");
            write_term(s, out);
            out.push_str(",\"p1\":");
            write_lia_proof(x_nn, out);
            out.push_str(",\"p2\":");
            write_lia_proof(s_nn, out);
            out.push('}');
        }
    }
}
