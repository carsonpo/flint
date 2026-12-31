//! Exact LIA certificate checker (`farkas`, `eq_gcd`, `cut_step`, `int_split`).

use crate::bigint::BigInt;
use crate::json::Json;
use crate::logic::{LinExpr, VecMap, jl};

fn combine(facts: &[(bool, LinExpr)], terms_j: &Json<'_>, only_eq: bool) -> Result<(bool, LinExpr), String> {
    let (mut all_eq, mut sum) = (true, LinExpr::zero());
    for pair in terms_j.a()? {
        let arr = pair.a()?; if arr.len() != 2 { return Err("term must be [idx, coeff]".into()); }
        let (idx, coeff) = (arr[0].u()?, arr[1].big()?);
        let (is_eq, lin) = facts.get(idx).ok_or_else(|| format!("fact index {idx} out of bounds"))?;
        if !*is_eq {
            if only_eq { return Err(format!("fact {idx} is inequality, expected equality")); }
            if coeff.is_neg() { return Err(format!("negative Farkas multiplier on fact {idx}")); }
            all_eq = false;
        }
        sum.add_scaled_assign(lin, &coeff);
    }
    Ok((all_eq, sum))
}

pub(crate) fn check_lia(facts: &[(bool, LinExpr)], j: &Json<'_>) -> Result<(), String> {
    match j.get("k")?.s()? {
        "farkas" => {
            let (all_eq, sum) = combine(facts, j.get("terms")?, false)?;
            if !sum.coeffs.is_empty() { return Err(format!("farkas did not cancel {} atom(s)", sum.coeffs.len())); }
            if all_eq { if sum.constant.is_zero() { return Err("farkas eq yielded 0 == 0".into()); } }
            else if !sum.constant.is_pos() { return Err("farkas le constant <= 0".into()); }
            Ok(())
        }
        "eq_gcd" => {
            let g = j.get("g")?.big()?; if g <= BigInt::one() { return Err("eq_gcd g <= 1".into()); }
            let (_, sum) = combine(facts, j.get("terms")?, true)?;
            if sum.coeffs.values().any(|v| !v.div_rem_pos(&g).1.is_zero()) { return Err("eq_gcd g does not divide coeff".into()); }
            if sum.constant.div_rem_pos(&g).1.is_zero() { return Err("eq_gcd constant divisible by g".into()); }
            Ok(())
        }
        "cut_step" => {
            let (g, is_eq) = (j.get("g")?.big()?, j.get("is_eq")?.b()?);
            if g <= BigInt::one() { return Err("cut_step g <= 1".into()); }
            let (all_eq, sum) = combine(facts, j.get("terms")?, is_eq)?;
            if is_eq && !all_eq { return Err("cut_step eq from inequality".into()); }
            let mut nc = Vec::with_capacity(sum.coeffs.len());
            for (a, v) in &sum.coeffs {
                let (q, r) = v.div_rem_pos(&g);
                if !r.is_zero() { return Err("cut_step g does not divide coeff".into()); }
                if !q.is_zero() { nc.push((a.clone(), q)); }
            }
            let c = if is_eq { let (q, r) = sum.constant.div_rem_pos(&g); if !r.is_zero() { return Err("cut_step eq const".into()); } q }
                    else { sum.constant.div_ceil_pos(&g) };
            let mut next = facts.to_vec(); next.push((is_eq, LinExpr { coeffs: VecMap::from_sorted(nc), constant: c }));
            check_lia(&next, j.get("sub")?)
        }
        "int_split" => {
            let (vl, lo, hi, cases) = (jl(j, "var")?, j.get("lo")?.big()?, j.get("hi")?.big()?, j.get("cases")?.a()?);
            if lo > hi || hi.sub(&lo).add(&BigInt::one()).to_i128() != Some(cases.len() as i128) { return Err("int_split range mismatch".into()); }
            check_le(facts, &LinExpr::from_c(lo.clone()), &vl, j.get("lo_p")?)?;
            check_le(facts, &vl, &LinExpr::from_c(hi), j.get("hi_p")?)?;
            for (idx, pf) in cases.iter().enumerate() {
                let mut next = facts.to_vec(); next.push((true, vl.sub(&LinExpr::from_c(lo.add(&BigInt::from_i128(idx as i128))))));
                check_lia(&next, pf)?;
            }
            Ok(())
        }
        o => Err(format!("unknown LIA proof `{o}`")),
    }
}

pub(crate) fn check_le(f: &[(bool, LinExpr)], a: &LinExpr, b: &LinExpr, p: &Json<'_>) -> Result<(), String> {
    let mut t = f.to_vec();
    t.push((false, b.sub(a).add(&LinExpr::i(1))));
    check_lia(&t, p)
}

pub(crate) fn check_lt(f: &[(bool, LinExpr)], a: &LinExpr, b: &LinExpr, p: &Json<'_>) -> Result<(), String> {
    let mut t = f.to_vec();
    t.push((false, b.sub(a)));
    check_lia(&t, p)
}

pub(crate) fn check_eq(f: &[(bool, LinExpr)], a: &LinExpr, b: &LinExpr, pair: &Json<'_>) -> Result<(), String> {
    let arr = pair.a()?;
    if arr.len() != 2 { return Err("expected [le, ge]".into()); }
    check_le(f, a, b, &arr[0])?;
    check_le(f, b, a, &arr[1])
}
