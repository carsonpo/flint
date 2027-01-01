//! Independent `spec fn` verifier, termination (`decreases`) obligation generator,
//! and bounded definitional unfolding module for `flint-check-proof`.

use crate::{BigInt, BinOp, CmpOp, Formula, Term};
use std::collections::{BTreeMap, BTreeSet};

use super::ast::{
    AstArg, AstBin, AstBlock, AstExpr, AstStmt, ConstVal, EnumSchema, ExpectedVc, IntTy, ParamKind,
    ParsedSpecRaw, RetTy, SpecBody, SpecDef, SpecInfo, SpecKind, SpecMode, SpecParamKind, U64_MAX,
    decode_specfn_symbol, encode_specfn_symbol,
};
use super::lift::LiftCtx;
use super::req_sat::{ReqSatVerdict, check_requires_sat};

pub(super) fn subst_spec_term(
    t: &Term,
    params: &[(String, SpecParamKind)],
    slice_args: &[String],
    scalar_args: &[Term],
) -> Term {
    let mut scalar_pairs: Vec<(&str, &Term)> = Vec::new();
    let mut slice_pairs: Vec<(&str, &str)> = Vec::new();
    let (mut si, mut ai) = (0usize, 0usize);
    for (pname, pk) in params {
        match pk {
            SpecParamKind::Scalar { .. } => {
                if let Some(arg) = scalar_args.get(si) {
                    scalar_pairs.push((pname.as_str(), arg));
                }
                si += 1;
            }
            SpecParamKind::Slice { .. } | SpecParamKind::Array { .. } => {
                if let Some(arr) = slice_args.get(ai) {
                    slice_pairs.push((pname.as_str(), arr.as_str()));
                }
                ai += 1;
            }
        }
    }
    let mut used = BTreeSet::new();
    t.vars(&mut used);
    for (_, a) in &scalar_pairs {
        a.vars(&mut used);
    }
    let mut s_tmps = Vec::with_capacity(scalar_pairs.len());
    for i in 0..scalar_pairs.len() {
        let mut cand = format!("__sp_s{i}");
        while used.contains(&cand) {
            cand.push('_');
        }
        used.insert(cand.clone());
        s_tmps.push(cand);
    }
    let mut res = t.clone();
    for ((pn, _), tmp) in scalar_pairs.iter().zip(&s_tmps) {
        res = res.subst(pn, &Term::Var(tmp.clone()));
    }
    for (i, (pn, _)) in slice_pairs.iter().enumerate() {
        res = res.subst_slice(pn, &format!("__sp_a{i}"));
    }
    for ((_, av), tmp) in scalar_pairs.iter().zip(&s_tmps) {
        res = res.subst(tmp, av);
    }
    for (i, (_, arr)) in slice_pairs.iter().enumerate() {
        res = res.subst_slice(&format!("__sp_a{i}"), arr);
    }
    res
}

pub(super) fn subst_spec_formula(
    f: &Formula,
    params: &[(String, SpecParamKind)],
    slice_args: &[String],
    scalar_args: &[Term],
) -> Formula {
    let mut scalar_pairs: Vec<(&str, &Term)> = Vec::new();
    let mut slice_pairs: Vec<(&str, &str)> = Vec::new();
    let (mut si, mut ai) = (0usize, 0usize);
    for (pname, pk) in params {
        match pk {
            SpecParamKind::Scalar { .. } => {
                if let Some(arg) = scalar_args.get(si) {
                    scalar_pairs.push((pname.as_str(), arg));
                }
                si += 1;
            }
            SpecParamKind::Slice { .. } | SpecParamKind::Array { .. } => {
                if let Some(arr) = slice_args.get(ai) {
                    slice_pairs.push((pname.as_str(), arr.as_str()));
                }
                ai += 1;
            }
        }
    }
    let mut used = BTreeSet::new();
    f.vars(&mut used);
    for (_, a) in &scalar_pairs {
        a.vars(&mut used);
    }
    let mut s_tmps = Vec::with_capacity(scalar_pairs.len());
    for i in 0..scalar_pairs.len() {
        let mut cand = format!("__sp_s{i}");
        while used.contains(&cand) {
            cand.push('_');
        }
        used.insert(cand.clone());
        s_tmps.push(cand);
    }
    let mut res = f.clone();
    for ((pn, _), tmp) in scalar_pairs.iter().zip(&s_tmps) {
        res = res.subst(pn, &Term::Var(tmp.clone()));
    }
    for (i, (pn, _)) in slice_pairs.iter().enumerate() {
        res = res.subst_slice(pn, &format!("__sp_a{i}"));
    }
    for ((_, av), tmp) in scalar_pairs.iter().zip(&s_tmps) {
        res = res.subst(tmp, av);
    }
    for (i, (_, arr)) in slice_pairs.iter().enumerate() {
        res = res.subst_slice(&format!("__sp_a{i}"), arr);
    }
    res
}

pub(super) fn build_requires_spec_wf_goal(
    lctx: &LiftCtx<'_>,
    req_exprs: &[AstExpr],
    req_formulas: &[Formula],
) -> Result<Option<Formula>, String> {
    let mut wfs = Vec::with_capacity(req_exprs.len());
    let mut any = false;
    for r in req_exprs {
        let mut obs = Vec::new();
        lctx.collect_spec_call_reqs(r, &mut obs)?;
        if !obs.is_empty() {
            any = true;
        }
        wfs.push(Formula::and_f(obs));
    }
    if !any {
        return Ok(None);
    }
    let mut acc = Formula::True;
    for i in (0..req_exprs.len()).rev() {
        let mut parts = Vec::new();
        if wfs[i] != Formula::True {
            parts.push(wfs[i].clone());
        }
        if acc != Formula::True {
            parts.push(Formula::Implies(Box::new(req_formulas[i].clone()), Box::new(acc)));
        }
        acc = Formula::and_f(parts);
    }
    if acc == Formula::True { Ok(None) } else { Ok(Some(acc)) }
}

fn try_classify_legacy_spec(
    params: &[(String, ParamKind)],
    ret_ty: Option<IntTy>,
    body: &AstBlock,
) -> Option<SpecInfo> {
    enum SingleItem<'a> { If(&'a AstExpr, &'a AstBlock), Stmt(&'a AstStmt) }
    fn single_if_or_stmt(fb: &AstBlock) -> Option<SingleItem<'_>> {
        if fb.stmts.len() == 1 && fb.tail.is_none() {
            if let AstStmt::If { cond, then_b, else_b: None } = &fb.stmts[0] {
                return Some(SingleItem::If(cond, then_b));
            }
            return Some(SingleItem::Stmt(&fb.stmts[0]));
        }
        if fb.stmts.is_empty() {
            if let Some(t) = &fb.tail {
                if let AstExpr::If { cond, then_b, else_b: None } = t.as_ref() {
                    return Some(SingleItem::If(cond, then_b));
                }
            }
        }
        None
    }
    if params.len() == 2 && body.stmts.len() == 2 {
        let (arr_p, ndl_p) = (&params[0].0, &params[1].0);
        if let (
            AstStmt::Let { name: acc, init: AstExpr::Int(z), .. },
            AstStmt::ForRange { var, lo: AstExpr::Int(loz), hi: AstExpr::Field(hb, hf), body: fb, .. },
            Some(t),
        ) = (&body.stmts[0], &body.stmts[1], &body.tail)
        {
            if z.is_zero()
                && loz.is_zero()
                && hf == "len"
                && matches!(hb.as_ref(), AstExpr::Var(a) if a == arr_p)
                && matches!(t.as_ref(), AstExpr::Var(v) if v == acc)
            {
                if let Some(SingleItem::If(AstExpr::Cmp(CmpOp::Eq, ca, cb), then_b)) = single_if_or_stmt(fb) {
                    let is_idx = |e: &AstExpr| {
                        matches!(e, AstExpr::Index(b, i)
                            if matches!(b.as_ref(), AstExpr::Var(a) if a == arr_p)
                            && matches!(i.as_ref(), AstExpr::Var(v) if v == var))
                    };
                    let is_ndl = |e: &AstExpr| matches!(e, AstExpr::Var(n) if n == ndl_p);
                    if ((is_idx(ca) && is_ndl(cb)) || (is_idx(cb) && is_ndl(ca))) && then_b.stmts.len() == 1 {
                        if let AstStmt::AssignVar { name: an, val: AstExpr::Bin(AstBin::Add, a1, a2) } = &then_b.stmts[0] {
                            let ok_inc = (matches!(a1.as_ref(), AstExpr::Var(v) if v == acc)
                                && matches!(a2.as_ref(), AstExpr::Int(o) if o.to_i128() == Some(1)))
                                || (matches!(a2.as_ref(), AstExpr::Var(v) if v == acc)
                                    && matches!(a1.as_ref(), AstExpr::Int(o) if o.to_i128() == Some(1)));
                            if an == acc && ok_inc {
                                return Some(SpecInfo { kind: SpecKind::ByteCount, ret_ty });
                            }
                        }
                    }
                }
            }
        }
    }
    if params.len() == 3 && body.stmts.len() == 2 {
        let (arr_p, lo_p, hi_p) = (&params[0].0, &params[1].0, &params[2].0);
        if let (
            AstStmt::Let { name: acc, init: AstExpr::Int(o), .. },
            AstStmt::ForRange { var, lo: AstExpr::Var(lv), hi: AstExpr::Var(hv), body: fb, .. },
            Some(t),
        ) = (&body.stmts[0], &body.stmts[1], &body.tail)
        {
            if o.to_i128() == Some(1)
                && lv == lo_p
                && hv == hi_p
                && matches!(t.as_ref(), AstExpr::Var(v) if v == acc)
            {
                let is_len = |e: &AstExpr| {
                    matches!(e, AstExpr::Field(b, f) if f == "len" && matches!(b.as_ref(), AstExpr::Var(a) if a == arr_p))
                };
                let is_var = |e: &AstExpr| matches!(e, AstExpr::Var(v) if v == var);
                let inner = match single_if_or_stmt(fb) {
                    Some(SingleItem::If(cond, then_b)) if then_b.stmts.len() == 1 => {
                        let guard_ok = matches!(cond, AstExpr::Cmp(CmpOp::Lt, l, r) if is_var(l) && is_len(r))
                            || matches!(cond, AstExpr::Cmp(CmpOp::Gt, l, r) if is_len(l) && is_var(r));
                        if guard_ok { Some(&then_b.stmts[0]) } else { None }
                    }
                    Some(SingleItem::Stmt(st)) => Some(st),
                    _ => None,
                };
                if let Some(AstStmt::AssignVar { name: an, val: AstExpr::Bin(AstBin::Mul, lhs, rhs) }) = inner {
                    let lhs_ok = matches!(lhs.as_ref(), AstExpr::Var(v) if v == acc);
                    let rhs_ok = matches!(rhs.as_ref(), AstExpr::Index(b, i)
                        if matches!(b.as_ref(), AstExpr::Var(a) if a == arr_p)
                        && matches!(i.as_ref(), AstExpr::Var(v) if v == var));
                    if an == acc && lhs_ok && rhs_ok {
                        return Some(SpecInfo { kind: SpecKind::RangeProd, ret_ty });
                    }
                }
            }
        }
    }
    None
}

fn collect_ast_callees(e: &AstExpr, out: &mut BTreeSet<String>) {
    match e {
        AstExpr::Call { callee, args, .. } => {
            out.insert(callee.clone());
            for a in args {
                collect_ast_callees(&a.expr, out);
            }
        }
        AstExpr::MethodCall { recv, args, .. } => {
            collect_ast_callees(recv, out);
            for a in args {
                collect_ast_callees(&a.expr, out);
            }
        }
        AstExpr::Bin(_, a, b)
        | AstExpr::Cmp(_, a, b)
        | AstExpr::Logic { a, b, .. }
        | AstExpr::Implies(a, b)
        | AstExpr::Min(a, b)
        | AstExpr::Max(a, b)
        | AstExpr::Index(a, b) => {
            collect_ast_callees(a, out);
            collect_ast_callees(b, out);
        }
        AstExpr::Neg(x) | AstExpr::Not(x) | AstExpr::Cast(x, _) | AstExpr::Field(x, _) => {
            collect_ast_callees(x, out);
        }
        AstExpr::SliceRange(a, b, c) => {
            collect_ast_callees(a, out);
            collect_ast_callees(b, out);
            collect_ast_callees(c, out);
        }
        AstExpr::Forall { lo, hi, body, .. } | AstExpr::Exists { lo, hi, body, .. } => {
            collect_ast_callees(lo, out);
            collect_ast_callees(hi, out);
            collect_ast_callees(body, out);
        }
        AstExpr::If { cond, then_b, else_b } => {
            collect_ast_callees(cond, out);
            if let Some(t) = &then_b.tail {
                collect_ast_callees(t, out);
            }
            if let Some(eb) = else_b {
                if let Some(t) = &eb.tail {
                    collect_ast_callees(t, out);
                }
            }
        }
        AstExpr::Block(b) => {
            if let Some(t) = &b.tail {
                collect_ast_callees(t, out);
            }
        }
        _ => {}
    }
}

struct RecCallSite<'a> {
    callee: String,
    args: &'a [AstArg],
    path_conds: Vec<Formula>,
    forall_binders: Vec<(String, Term, Term)>,
}

fn collect_scc_rec_calls<'a>(
    lctx: &LiftCtx<'_>,
    e: &'a AstExpr,
    scc: &BTreeSet<String>,
    path: &mut Vec<Formula>,
    binders: &mut Vec<(String, Term, Term)>,
    out: &mut Vec<RecCallSite<'a>>,
) -> Result<(), String> {
    match e {
        AstExpr::Call { callee, args, .. } => {
            for a in args {
                collect_scc_rec_calls(lctx, &a.expr, scc, path, binders, out)?;
            }
            if scc.contains(callee) {
                out.push(RecCallSite {
                    callee: callee.clone(),
                    args,
                    path_conds: path.clone(),
                    forall_binders: binders.clone(),
                });
            }
        }
        AstExpr::MethodCall { recv, args, .. } => {
            collect_scc_rec_calls(lctx, recv, scc, path, binders, out)?;
            for a in args {
                collect_scc_rec_calls(lctx, &a.expr, scc, path, binders, out)?;
            }
        }
        AstExpr::Logic { is_and: true, a, b } => {
            collect_scc_rec_calls(lctx, a, scc, path, binders, out)?;
            let bnames: Vec<String> = binders.iter().map(|(v, _, _)| v.clone()).collect();
            path.push(lctx.lift_formula_bound(a, &bnames)?);
            collect_scc_rec_calls(lctx, b, scc, path, binders, out)?;
            path.pop();
        }
        AstExpr::Logic { is_and: false, a, b } => {
            collect_scc_rec_calls(lctx, a, scc, path, binders, out)?;
            let bnames: Vec<String> = binders.iter().map(|(v, _, _)| v.clone()).collect();
            path.push(Formula::not_f(lctx.lift_formula_bound(a, &bnames)?));
            collect_scc_rec_calls(lctx, b, scc, path, binders, out)?;
            path.pop();
        }
        AstExpr::Implies(a, b) => {
            collect_scc_rec_calls(lctx, a, scc, path, binders, out)?;
            let bnames: Vec<String> = binders.iter().map(|(v, _, _)| v.clone()).collect();
            path.push(lctx.lift_formula_bound(a, &bnames)?);
            collect_scc_rec_calls(lctx, b, scc, path, binders, out)?;
            path.pop();
        }
        AstExpr::Bin(_, a, b)
        | AstExpr::Cmp(_, a, b)
        | AstExpr::Min(a, b)
        | AstExpr::Max(a, b)
        | AstExpr::Index(a, b) => {
            collect_scc_rec_calls(lctx, a, scc, path, binders, out)?;
            collect_scc_rec_calls(lctx, b, scc, path, binders, out)?;
        }
        AstExpr::Neg(x) | AstExpr::Not(x) | AstExpr::Cast(x, _) | AstExpr::Field(x, _) => {
            collect_scc_rec_calls(lctx, x, scc, path, binders, out)?;
        }
        AstExpr::If { cond, then_b, else_b } => {
            collect_scc_rec_calls(lctx, cond, scc, path, binders, out)?;
            let bnames: Vec<String> = binders.iter().map(|(v, _, _)| v.clone()).collect();
            let cf = lctx.lift_formula_bound(cond, &bnames)?;
            if then_b.stmts.is_empty() {
                if let Some(t) = &then_b.tail {
                    path.push(cf.clone());
                    collect_scc_rec_calls(lctx, t, scc, path, binders, out)?;
                    path.pop();
                }
            }
            if let Some(eb) = else_b {
                if eb.stmts.is_empty() {
                    if let Some(t) = &eb.tail {
                        path.push(Formula::not_f(cf));
                        collect_scc_rec_calls(lctx, t, scc, path, binders, out)?;
                        path.pop();
                    }
                }
            }
        }
        AstExpr::Block(b) => {
            if b.stmts.is_empty() {
                if let Some(t) = &b.tail {
                    collect_scc_rec_calls(lctx, t, scc, path, binders, out)?;
                }
            }
        }
        AstExpr::Forall { var, lo, hi, inc, body } | AstExpr::Exists { var, lo, hi, inc, body } => {
            collect_scc_rec_calls(lctx, lo, scc, path, binders, out)?;
            collect_scc_rec_calls(lctx, hi, scc, path, binders, out)?;
            let bnames: Vec<String> = binders.iter().map(|(v, _, _)| v.clone()).collect();
            let lt = lctx.lift_term_bound(lo, &bnames)?;
            let hr = lctx.lift_term_bound(hi, &bnames)?;
            let ht = if *inc { Term::Bin(BinOp::Add, Box::new(hr), Box::new(Term::Int(BigInt::one()))) } else { hr };
            binders.push((var.clone(), lt, ht));
            collect_scc_rec_calls(lctx, body, scc, path, binders, out)?;
            binders.pop();
        }
        _ => {}
    }
    Ok(())
}

fn wrap_path_and_binders(
    path_conds: &[Formula],
    binders: &[(String, Term, Term)],
    inner: Formula,
) -> Formula {
    let mut f = if path_conds.is_empty() {
        inner
    } else {
        Formula::Implies(Box::new(Formula::and_f(path_conds.to_vec())), Box::new(inner))
    };
    for (v, lo, hi) in binders.iter().rev() {
        f = Formula::Forall {
            var: v.clone(),
            lo: lo.clone(),
            hi: hi.clone(),
            body: Box::new(f),
        };
    }
    f
}

type SpecDomainInfo = (Vec<Formula>, BTreeMap<String, (BigInt, BigInt)>, Vec<(String, SpecParamKind)>);

fn build_spec_domain(
    name: &str,
    params: &[(String, ParamKind)],
) -> Result<SpecDomainInfo, String> {
    let mut dom = Vec::new();
    let mut ab = BTreeMap::new();
    let mut sp_params = Vec::with_capacity(params.len());
    for (pn, pk) in params {
        match pk {
            ParamKind::Scalar { ty, lo, hi } => {
                dom.push(Formula::Cmp(CmpOp::Ge, Term::Var(pn.clone()), Term::Int(lo.clone())));
                dom.push(Formula::Cmp(CmpOp::Le, Term::Var(pn.clone()), Term::Int(hi.clone())));
                sp_params.push((pn.clone(), SpecParamKind::Scalar { ty: *ty, lo: lo.clone(), hi: hi.clone() }));
            }
            ParamKind::Slice(et) => {
                dom.push(Formula::Cmp(CmpOp::Ge, Term::Len(pn.clone()), Term::Int(BigInt::zero())));
                dom.push(Formula::Cmp(CmpOp::Le, Term::Len(pn.clone()), Term::Int(BigInt::from_i128(U64_MAX))));
                let (lo, hi) = et.bounds();
                ab.insert(pn.clone(), (lo.clone(), hi.clone()));
                sp_params.push((pn.clone(), SpecParamKind::Slice { lo, hi }));
            }
            ParamKind::Array(n, et) => {
                dom.push(Formula::Cmp(CmpOp::Eq, Term::Len(pn.clone()), Term::Int(BigInt::from_i128(*n as i128))));
                let (lo, hi) = et.bounds();
                ab.insert(pn.clone(), (lo.clone(), hi.clone()));
                sp_params.push((pn.clone(), SpecParamKind::Array { len: *n, lo, hi }));
            }
            ParamKind::Struct(_) | ParamKind::Enum(_) | ParamKind::TypeParam(_) | ParamKind::OpaqueSlice(_) | ParamKind::OpaqueBuf(_) | ParamKind::OpaqueArray(_, _) => {
                return Err(format!("source-binding FAIL: struct/enum/generic parameter not supported in spec fn `{name}`"));
            }
        }
    }
    Ok((dom, ab, sp_params))
}

pub(super) fn verify_and_classify_specs(
    raw_specs: &[ParsedSpecRaw],
    consts: &BTreeMap<String, ConstVal>,
    specs: &mut BTreeMap<String, SpecInfo>,
    spec_vcs: &mut Vec<ExpectedVc>,
    warnings: &mut Vec<String>,
) -> Result<(), String> {
    let mut all_names: BTreeSet<String> = BTreeSet::new();
    let mut general_raw: BTreeMap<String, &ParsedSpecRaw> = BTreeMap::new();
    for rs in raw_specs {
        all_names.insert(rs.name.clone());
        if rs.mode == SpecMode::NoBody {
            let ret_ty = rs.ret_ty.ok_or_else(|| format!("source-binding FAIL: spec fn `{}` has no return type", rs.name))?;
            let (_, _, params) = build_spec_domain(&rs.name, &rs.params)?;
            let def = SpecDef {
                name: rs.name.clone(),
                params,
                ret_ty,
                is_recursive: false,
                mode: SpecMode::NoBody,
                requires: Vec::new(),
                ensures: Vec::new(),
                decreases: None,
                body: SpecBody::Term(Term::Int(BigInt::zero())),
            };
            specs.insert(rs.name.clone(), SpecInfo { kind: SpecKind::General(def), ret_ty: Some(ret_ty) });
            continue;
        }
        if rs.mode == SpecMode::Open && rs.requires.is_empty() && rs.ensures.is_empty() && rs.decreases.is_none() {
            if let Some(legacy) = try_classify_legacy_spec(&rs.params, rs.ret_ty, &rs.body) {
                specs.insert(rs.name.clone(), legacy);
                continue;
            }
        }
        if !rs.body.stmts.is_empty() || rs.body.tail.is_none() {
            return Err(format!("source-binding FAIL: spec fn `{}` rejected: unsupported body", rs.name));
        }
        if rs.ret_ty.is_none() {
            return Err(format!("source-binding FAIL: spec fn `{}` rejected: return type must be scalar integer or `bool`", rs.name));
        }
        general_raw.insert(rs.name.clone(), rs);
    }

    let mut body_callees: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut header_callees: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let nodes: BTreeSet<String> = general_raw.keys().cloned().collect();

    for (name, rs) in &general_raw {
        let mut bc = BTreeSet::new();
        if let Some(t) = &rs.body.tail {
            collect_ast_callees(t, &mut bc);
        }
        let mut hc = BTreeSet::new();
        for r in &rs.requires { collect_ast_callees(r, &mut hc); }
        for e in &rs.ensures { collect_ast_callees(e, &mut hc); }
        if let Some(d) = &rs.decreases { collect_ast_callees(d, &mut hc); }

        let pnames: BTreeSet<&str> = rs.params.iter().map(|(n, _)| n.as_str()).collect();
        for callee in bc.union(&hc) {
            if pnames.contains(callee.as_str()) {
                return Err(format!("source-binding FAIL: spec fn `{name}` rejected: cannot call parameter `{callee}`"));
            }
            if matches!(callee.as_str(), "min" | "max") {
                continue;
            }
            if !all_names.contains(callee) {
                return Err(format!("source-binding FAIL: spec fn `{name}` rejected: unsupported call to non-spec function `{callee}`"));
            }
        }
        bc.retain(|c| general_raw.contains_key(c));
        hc.retain(|c| general_raw.contains_key(c));
        body_callees.insert(name.clone(), bc);
        header_callees.insert(name.clone(), hc);
    }

    let mut reach: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for n in &nodes {
        let mut vis = BTreeSet::new();
        let mut st = Vec::new();
        for c in body_callees.get(n).into_iter().flatten().chain(header_callees.get(n).into_iter().flatten()) {
            if nodes.contains(c) && vis.insert(c.clone()) { st.push(c.clone()); }
        }
        while let Some(cur) = st.pop() {
            for nxt in body_callees.get(&cur).into_iter().flatten().chain(header_callees.get(&cur).into_iter().flatten()) {
                if nodes.contains(nxt) && vis.insert(nxt.clone()) { st.push(nxt.clone()); }
            }
        }
        reach.insert(n.clone(), vis);
    }

    let mut assigned = BTreeSet::new();
    let mut sccs = Vec::new();
    for n in &nodes {
        if assigned.contains(n) { continue; }
        let mut comp = BTreeSet::new();
        comp.insert(n.clone());
        let rn = &reach[n];
        for m in &nodes {
            if m != n && rn.contains(m) && reach[m].contains(n) {
                comp.insert(m.clone());
            }
        }
        for m in &comp { assigned.insert(m.clone()); }
        sccs.push(comp);
    }

    let mut ordered_sccs = Vec::with_capacity(sccs.len());
    let mut placed = BTreeSet::new();
    let mut rem = sccs;
    while !rem.is_empty() {
        let idx = rem.iter().position(|comp| {
            comp.iter().all(|u| {
                body_callees.get(u).into_iter().flatten()
                    .chain(header_callees.get(u).into_iter().flatten())
                    .all(|v| !nodes.contains(v) || comp.contains(v) || placed.contains(v))
            })
        }).unwrap_or(0);
        let comp = rem.remove(idx);
        for m in &comp { placed.insert(m.clone()); }
        ordered_sccs.push(comp);
    }

    let (es, efc, em) = (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
    for comp in ordered_sccs {
        let is_recursive = comp.len() > 1
            || comp.iter().next().is_some_and(|n| reach.get(n).is_some_and(|r| r.contains(n)));

        for name in &comp {
            let rs = general_raw[name];
            for hc in header_callees.get(name).into_iter().flatten() {
                if comp.contains(hc) {
                    return Err(format!("source-binding FAIL: spec fn `{name}` rejected: header recursively references `{hc}`"));
                }
            }
            if is_recursive && rs.decreases.is_none() {
                return Err(format!("source-binding FAIL: recursive spec fn `{name}` requires a `decreases` termination measure"));
            }
        }

        struct LiftedHeader {
            name: String,
            params: Vec<(String, SpecParamKind)>,
            ret_ty: IntTy,
            requires: Vec<Formula>,
            ensures: Vec<Formula>,
            decreases: Option<Term>,
            dom: Vec<Formula>,
            ab: BTreeMap<String, (BigInt, BigInt)>,
        }

        let ee: BTreeMap<String, EnumSchema> = BTreeMap::new();
        let mut headers: BTreeMap<String, LiftedHeader> = BTreeMap::new();
        for name in &comp {
            let rs = general_raw[name];
            let ret_ty = rs.ret_ty.unwrap();
            let (dom, ab, sp_params) = build_spec_domain(name, &rs.params)?;
            let hctx = LiftCtx::from_params(&rs.params, RetTy::Scalar(ret_ty), true, &es, &ee, consts, specs, &efc, &em);
            let mut req_formulas = Vec::with_capacity(rs.requires.len());
            for r in &rs.requires {
                req_formulas.push(hctx.lift_formula(r).map_err(|e| format!("source-binding FAIL: spec fn `{name}` requires: {e}"))?);
            }
            if let Some(wf_goal) = build_requires_spec_wf_goal(&hctx, &rs.requires, &req_formulas)
                .map_err(|e| format!("source-binding FAIL: spec fn `{name}` requires: {e}"))?
            {
                let aug_hyps = augment_hyps_with_recursive_spec_axioms(&dom, &wf_goal, specs);
                spec_vcs.push(ExpectedVc {
                    kind: "spec",
                    item: name.clone(),
                    obligation: "spec_requires".to_string(),
                    arr_bounds: ab.clone(),
                    hyps: aug_hyps,
                    goal: wf_goal,
                });
            }
            match check_requires_sat(&dom, &req_formulas, &ab) {
                ReqSatVerdict::Sat => {}
                ReqSatVerdict::Unsat(reason) => {
                    return Err(format!("source-binding FAIL: contradictory `requires` in spec fn `{name}`: {reason}"));
                }
                ReqSatVerdict::Unknown(reason) => {
                    warnings.push(format!("warning: satisfiability of `requires` in spec fn `{name}` could not be confirmed: {reason}"));
                }
            }
            let mut ens_formulas = Vec::with_capacity(rs.ensures.len());
            for e in &rs.ensures {
                ens_formulas.push(hctx.lift_formula(e).map_err(|err| format!("source-binding FAIL: spec fn `{name}` ensures: {err}"))?);
            }
            let dec_term = if let Some(d) = &rs.decreases {
                Some(hctx.lift_term(d).map_err(|err| format!("source-binding FAIL: spec fn `{name}` decreases: {err}"))?)
            } else {
                None
            };
            headers.insert(name.clone(), LiftedHeader {
                name: name.clone(),
                params: sp_params,
                ret_ty,
                requires: req_formulas,
                ensures: ens_formulas,
                decreases: dec_term,
                dom,
                ab,
            });
        }

        let mut scc_specs = specs.clone();
        if is_recursive {
            for (name, hdr) in &headers {
                scc_specs.insert(name.clone(), SpecInfo {
                    kind: SpecKind::General(SpecDef {
                        name: hdr.name.clone(),
                        params: hdr.params.clone(),
                        ret_ty: hdr.ret_ty,
                        is_recursive: true,
                        mode: SpecMode::Open,
                        requires: hdr.requires.clone(),
                        ensures: hdr.ensures.clone(),
                        decreases: hdr.decreases.clone(),
                        body: SpecBody::Term(Term::Int(BigInt::zero())),
                    }),
                    ret_ty: Some(hdr.ret_ty),
                });
            }
        }

        let mut finished = Vec::with_capacity(comp.len());
        for name in &comp {
            let rs = general_raw[name];
            let hdr = &headers[name];
            let tail = rs.body.tail.as_deref().unwrap();
            let bctx = LiftCtx::from_params(&rs.params, RetTy::Scalar(hdr.ret_ty), true, &es, &ee, consts, &scc_specs, &efc, &em);

            let body = if hdr.ret_ty == IntTy::Bool {
                SpecBody::Formula(bctx.lift_formula(tail).map_err(|e| format!("source-binding FAIL: spec fn `{name}` rejected: {e}"))?)
            } else {
                SpecBody::Term(bctx.lift_term(tail).map_err(|e| format!("source-binding FAIL: spec fn `{name}` rejected: {e}"))?)
            };

            let mut rec_sites = Vec::new();
            if is_recursive {
                let mut path = Vec::new();
                let mut binders = Vec::new();
                collect_scc_rec_calls(&bctx, tail, &comp, &mut path, &mut binders, &mut rec_sites)
                    .map_err(|e| format!("source-binding FAIL: spec fn `{name}` rejected: {e}"))?;
            }

            if let Some(dec_expr) = &rs.decreases {
                let dec_self = hdr.decreases.clone().unwrap();
                let mut term_goals = Vec::new();
                bctx.collect_arith_safety(dec_expr, None, &mut term_goals)
                    .map_err(|e| format!("source-binding FAIL: spec fn `{name}` decreases safety: {e}"))?;
                term_goals.push(Formula::Cmp(CmpOp::Ge, dec_self.clone(), Term::Int(BigInt::zero())));

                for site in &rec_sites {
                    let chdr = &headers[&site.callee];
                    if site.args.len() != chdr.params.len() {
                        return Err(format!("source-binding FAIL: spec fn `{name}` arity mismatch calling `{}`", site.callee));
                    }
                    let mut site_obs = Vec::new();
                    let mut slice_args = Vec::new();
                    let mut scalar_args = Vec::new();
                    for ((_, pk), arg) in chdr.params.iter().zip(site.args.iter()) {
                        match pk {
                            SpecParamKind::Scalar { ty, lo, hi } => {
                                bctx.collect_arith_safety(&arg.expr, Some(*ty), &mut site_obs)
                                    .map_err(|e| format!("source-binding FAIL: spec fn `{name}` recursive call arg: {e}"))?;
                                let at = bctx.lift_term(&arg.expr)
                                    .map_err(|e| format!("source-binding FAIL: spec fn `{name}` recursive call arg: {e}"))?;
                                let needs_dom = bctx.infer_int_ty(&arg.expr, None).is_none_or(|src| {
                                    let (slo, shi) = src.bounds();
                                    slo < *lo || shi > *hi
                                });
                                if needs_dom {
                                    site_obs.push(Formula::Cmp(CmpOp::Ge, at.clone(), Term::Int(lo.clone())));
                                    site_obs.push(Formula::Cmp(CmpOp::Le, at.clone(), Term::Int(hi.clone())));
                                }
                                scalar_args.push(at);
                            }
                            SpecParamKind::Slice { .. } | SpecParamKind::Array { .. } => {
                                let arr = LiftCtx::extract_slice_var(&arg.expr)
                                    .ok_or_else(|| format!("source-binding FAIL: spec fn `{name}` recursive call slice arg must be var"))?;
                                if let SpecParamKind::Array { len, .. } = pk {
                                    site_obs.push(Formula::Cmp(CmpOp::Eq, bctx.arr_len_term(&arr), Term::Int(BigInt::from_i128(*len as i128))));
                                }
                                slice_args.push(arr);
                            }
                        }
                    }
                    let dec_callee = subst_spec_term(chdr.decreases.as_ref().unwrap(), &chdr.params, &slice_args, &scalar_args);
                    site_obs.push(Formula::Cmp(CmpOp::Ge, dec_callee.clone(), Term::Int(BigInt::zero())));
                    site_obs.push(Formula::Cmp(CmpOp::Lt, dec_callee, dec_self.clone()));
                    for r in &chdr.requires {
                        site_obs.push(subst_spec_formula(r, &chdr.params, &slice_args, &scalar_args));
                    }
                    term_goals.push(wrap_path_and_binders(&site.path_conds, &site.forall_binders, Formula::and_f(site_obs)));
                }

                let mut term_hyps = hdr.dom.clone();
                term_hyps.extend(hdr.requires.iter().cloned());
                let term_goal = Formula::and_f(term_goals);
                let aug_hyps = augment_hyps_with_recursive_spec_axioms(&term_hyps, &term_goal, specs);
                spec_vcs.push(ExpectedVc {
                    kind: "spec",
                    item: name.clone(),
                    obligation: "spec_termination".to_string(),
                    arr_bounds: hdr.ab.clone(),
                    hyps: aug_hyps,
                    goal: term_goal,
                });
            }

            let mut safety_obs = Vec::new();
            bctx.collect_arith_safety(tail, Some(hdr.ret_ty), &mut safety_obs)
                .map_err(|e| format!("source-binding FAIL: spec fn `{name}` rejected: {e}"))?;
            for e in &rs.ensures {
                bctx.collect_spec_call_reqs(e, &mut safety_obs)
                    .map_err(|err| format!("source-binding FAIL: spec fn `{name}` ensures: {err}"))?;
            }
            let body_as_term = match &body {
                SpecBody::Term(t) => t.clone(),
                SpecBody::Formula(f) => Term::ite(f.clone(), Term::Int(BigInt::one()), Term::Int(BigInt::zero())),
            };
            for ef in &hdr.ensures {
                safety_obs.push(ef.subst("result", &body_as_term));
            }
            let safety_goal = Formula::and_f(safety_obs);
            if safety_goal != Formula::True {
                let mut safety_hyps = hdr.dom.clone();
                safety_hyps.extend(hdr.requires.iter().cloned());
                for site in &rec_sites {
                    let chdr = &headers[&site.callee];
                    let mut slice_args = Vec::new();
                    let mut scalar_args = Vec::new();
                    for ((_, pk), arg) in chdr.params.iter().zip(site.args.iter()) {
                        match pk {
                            SpecParamKind::Scalar { .. } => scalar_args.push(bctx.lift_term(&arg.expr)?),
                            SpecParamKind::Slice { .. } | SpecParamKind::Array { .. } => {
                                slice_args.push(LiftCtx::extract_slice_var(&arg.expr).ok_or("recursive call slice arg")?);
                            }
                        }
                    }
                    let uf = Term::Uninterp(encode_specfn_symbol(&site.callee, &slice_args), scalar_args.clone());
                    let (rlo, rhi) = chdr.ret_ty.bounds();
                    let mut ih_parts = vec![
                        Formula::Cmp(CmpOp::Ge, uf.clone(), Term::Int(rlo)),
                        Formula::Cmp(CmpOp::Le, uf.clone(), Term::Int(rhi)),
                    ];
                    for ef in &chdr.ensures {
                        let inst = subst_spec_formula(ef, &chdr.params, &slice_args, &scalar_args);
                        ih_parts.push(inst.subst("result", &uf));
                    }
                    safety_hyps.push(wrap_path_and_binders(&site.path_conds, &site.forall_binders, Formula::and_f(ih_parts)));
                }
                let aug_hyps = augment_hyps_with_recursive_spec_axioms(&safety_hyps, &safety_goal, specs);
                spec_vcs.push(ExpectedVc {
                    kind: "spec",
                    item: name.clone(),
                    obligation: "spec_safety".to_string(),
                    arr_bounds: hdr.ab.clone(),
                    hyps: aug_hyps,
                    goal: safety_goal,
                });
            }

            finished.push(SpecDef {
                name: hdr.name.clone(),
                params: hdr.params.clone(),
                ret_ty: hdr.ret_ty,
                is_recursive,
                mode: rs.mode,
                requires: hdr.requires.clone(),
                ensures: hdr.ensures.clone(),
                decreases: hdr.decreases.clone(),
                body,
            });
        }

        for def in finished {
            let rt = def.ret_ty;
            specs.insert(def.name.clone(), SpecInfo { kind: SpecKind::General(def), ret_ty: Some(rt) });
        }
    }

    Ok(())
}

// ─── Bounded Definitional Unfolding (matches flint-proof deterministically) ─────────

type UnfoldKey = (Vec<(String, Term, Term)>, String, Vec<String>, Vec<Term>);

fn eval_const_term(t: &Term) -> Option<BigInt> {
    match t {
        Term::Int(v) => Some(v.clone()),
        Term::Bin(op, a, b) => {
            let av = eval_const_term(a)?;
            let bv = eval_const_term(b)?;
            match op {
                BinOp::Add => Some(av.add(&bv)),
                BinOp::Sub => Some(av.sub(&bv)),
                BinOp::Mul => {
                    if av.bit_len() + bv.bit_len() > 512 {
                        return None;
                    }
                    Some(av.mul(&bv))
                }
                BinOp::Div => if !av.is_neg() && bv.is_pos() { Some(av.div_rem_pos(&bv).0) } else { None },
                BinOp::Mod => if !av.is_neg() && bv.is_pos() { Some(av.div_rem_pos(&bv).1) } else { None },
                BinOp::BitAnd => if !av.is_neg() && !bv.is_neg() { Some(av.bitand_nn(&bv)) } else { None },
                BinOp::BitOr => if !av.is_neg() && !bv.is_neg() { Some(av.bitor_nn(&bv)) } else { None },
                BinOp::BitXor => if !av.is_neg() && !bv.is_neg() { Some(av.bitxor_nn(&bv)) } else { None },
                BinOp::Shl => {
                    let sh = bv.to_i128().filter(|&k| (0..=127).contains(&k))? as u32;
                    if !av.is_neg() && av.bit_len() + (sh as usize) <= 512 { Some(av.shl_nn(sh)) } else { None }
                }
                BinOp::Shr => {
                    let sh = bv.to_i128().filter(|&k| (0..=127).contains(&k))? as u32;
                    if !av.is_neg() { Some(av.shr_nn(sh)) } else { None }
                }
            }
        }
        _ => None,
    }
}

fn filter_needed_binders(binders: &[(String, Term, Term)], args: &[Term]) -> Vec<(String, Term, Term)> {
    let mut needed = BTreeSet::new();
    for a in args { a.vars(&mut needed); }
    let mut keep = vec![false; binders.len()];
    for i in (0..binders.len()).rev() {
        if needed.contains(&binders[i].0) {
            keep[i] = true;
            binders[i].1.vars(&mut needed);
            binders[i].2.vars(&mut needed);
        }
    }
    binders.iter().enumerate().filter(|(i, _)| keep[*i]).map(|(_, b)| b.clone()).collect()
}

fn collect_rec_in_term(
    t: &Term,
    specs: &BTreeMap<String, SpecInfo>,
    binders: &mut Vec<(String, Term, Term)>,
    out: &mut BTreeSet<UnfoldKey>,
) {
    match t {
        Term::Int(_) | Term::Var(_) | Term::Len(_) => {}
        Term::Select(_, i) => collect_rec_in_term(i, specs, binders, out),
        Term::Bin(_, a, b) => {
            collect_rec_in_term(a, specs, binders, out);
            collect_rec_in_term(b, specs, binders, out);
        }
        Term::Ite(c, tt, et) => {
            collect_rec_in_formula(c, specs, binders, out);
            collect_rec_in_term(tt, specs, binders, out);
            collect_rec_in_term(et, specs, binders, out);
        }
        Term::RangeCount(_, n, l, h) => {
            collect_rec_in_term(n, specs, binders, out);
            collect_rec_in_term(l, specs, binders, out);
            collect_rec_in_term(h, specs, binders, out);
        }
        Term::RangeProd(_, l, h) => {
            collect_rec_in_term(l, specs, binders, out);
            collect_rec_in_term(h, specs, binders, out);
        }
        Term::Uninterp(name, args) => {
            for a in args { collect_rec_in_term(a, specs, binders, out); }
            if let Some((sname, sargs)) = decode_specfn_symbol(name) {
                if let Some(SpecInfo { kind: SpecKind::General(def), .. }) = specs.get(sname) {
                    if def.is_symbol() {
                        let nb = filter_needed_binders(binders, args);
                        out.insert((nb, sname.to_string(), sargs.into_iter().map(|s| s.to_string()).collect(), args.clone()));
                    }
                }
            }
        }
    }
}

fn collect_rec_in_formula(
    f: &Formula,
    specs: &BTreeMap<String, SpecInfo>,
    binders: &mut Vec<(String, Term, Term)>,
    out: &mut BTreeSet<UnfoldKey>,
) {
    match f {
        Formula::True | Formula::False => {}
        Formula::Cmp(_, a, b) => {
            collect_rec_in_term(a, specs, binders, out);
            collect_rec_in_term(b, specs, binders, out);
        }
        Formula::Not(x) => collect_rec_in_formula(x, specs, binders, out),
        Formula::And(fs) | Formula::Or(fs) => {
            for x in fs { collect_rec_in_formula(x, specs, binders, out); }
        }
        Formula::Implies(a, b) => {
            collect_rec_in_formula(a, specs, binders, out);
            collect_rec_in_formula(b, specs, binders, out);
        }
        Formula::Forall { var, lo, hi, body } | Formula::Exists { var, lo, hi, body } => {
            collect_rec_in_term(lo, specs, binders, out);
            collect_rec_in_term(hi, specs, binders, out);
            binders.push((var.clone(), lo.clone(), hi.clone()));
            collect_rec_in_formula(body, specs, binders, out);
            binders.pop();
        }
    }
}

/// `uf`, the symbol of `def` for these arguments, is equal to the body of `def`.
fn definition_fact(def: &SpecDef, uf: &Term, slice_args: &[String], scalar_args: &[Term]) -> Formula {
    match &def.body {
        SpecBody::Term(bt) => {
            Formula::Cmp(CmpOp::Eq, uf.clone(), subst_spec_term(bt, &def.params, slice_args, scalar_args))
        }
        SpecBody::Formula(bf) => {
            let bf_inst = subst_spec_formula(bf, &def.params, slice_args, scalar_args);
            let uf_true = Formula::Cmp(CmpOp::Eq, uf.clone(), Term::Int(BigInt::one()));
            Formula::and_f(vec![
                Formula::Implies(Box::new(uf_true.clone()), Box::new(bf_inst.clone())),
                Formula::Implies(Box::new(bf_inst), Box::new(uf_true)),
            ])
        }
    }
}

/// The parameters, conditions and conclusion of `reveal name(..)`: the definition of an opaque
/// `spec fn`. `verify_and_classify_specs` made obligations for that definition.
#[allow(clippy::type_complexity)]
pub(super) fn reveal_lemma(
    name: &str,
    specs: &BTreeMap<String, SpecInfo>,
) -> Result<(Vec<(String, SpecParamKind)>, Vec<Formula>, Vec<Formula>), String> {
    let def = match specs.get(name) {
        Some(SpecInfo { kind: SpecKind::General(def), .. }) if def.mode == SpecMode::Opaque => def,
        _ => return Err(format!("source-binding FAIL: `reveal {name}`: not an opaque spec fn")),
    };
    let (mut slices, mut scalars) = (Vec::new(), Vec::new());
    for (p, kind) in &def.params {
        match kind {
            SpecParamKind::Scalar { .. } => scalars.push(Term::Var(p.clone())),
            SpecParamKind::Slice { .. } | SpecParamKind::Array { .. } => slices.push(p.clone()),
        }
    }
    let uf = Term::Uninterp(encode_specfn_symbol(name, &slices), scalars.clone());
    let fact = definition_fact(def, &uf, &slices, &scalars);
    Ok((def.params.clone(), def.requires.clone(), vec![fact]))
}

pub(super) fn augment_hyps_with_recursive_spec_axioms(
    hyps: &[Formula],
    goal: &Formula,
    specs: &BTreeMap<String, SpecInfo>,
) -> Vec<Formula> {
    let has_rec = specs.values().any(|si| matches!(&si.kind, SpecKind::General(d) if d.is_symbol()));
    if !has_rec {
        return hyps.to_vec();
    }

    let mut initial = BTreeSet::new();
    let mut binders = Vec::new();
    for h in hyps { collect_rec_in_formula(h, specs, &mut binders, &mut initial); }
    collect_rec_in_formula(goal, specs, &mut binders, &mut initial);
    if initial.is_empty() {
        return hyps.to_vec();
    }

    let mut seen: BTreeSet<UnfoldKey> = initial.clone();
    let mut queue: Vec<(UnfoldKey, usize)> = initial.into_iter().map(|k| (k, 0)).collect();
    let mut out_hyps = hyps.to_vec();
    let mut qi = 0usize;

    while qi < queue.len() {
        let ((nb, sname, slice_args, scalar_args), depth) = queue[qi].clone();
        qi += 1;
        let Some(SpecInfo { kind: SpecKind::General(def), .. }) = specs.get(&sname) else { continue; };
        let uf = Term::Uninterp(encode_specfn_symbol(&sname, &slice_args), scalar_args.clone());
        let reqs_inst: Vec<Formula> = def.requires.iter()
            .map(|r| subst_spec_formula(r, &def.params, &slice_args, &scalar_args))
            .collect();
        // The definition is a fact here only if the spec fn is open.
        let body_eq = (def.mode == SpecMode::Open).then(|| definition_fact(def, &uf, &slice_args, &scalar_args));
        let (rlo, rhi) = def.ret_ty.bounds();
        let mut concl_parts: Vec<Formula> = body_eq.iter().cloned().collect();
        concl_parts.push(Formula::Cmp(CmpOp::Ge, uf.clone(), Term::Int(rlo)));
        concl_parts.push(Formula::Cmp(CmpOp::Le, uf.clone(), Term::Int(rhi)));
        for ef in &def.ensures {
            let inst = subst_spec_formula(ef, &def.params, &slice_args, &scalar_args);
            concl_parts.push(inst.subst("result", &uf));
        }
        let concl = Formula::and_f(concl_parts);
        let mut axiom = if reqs_inst.is_empty() {
            concl
        } else {
            Formula::Implies(Box::new(Formula::and_f(reqs_inst)), Box::new(concl))
        };
        for (v, lo, hi) in nb.iter().rev() {
            axiom = Formula::Forall { var: v.clone(), lo: lo.clone(), hi: hi.clone(), body: Box::new(axiom) };
        }
        out_hyps.push(axiom);

        let Some(body_eq) = body_eq else { continue };
        let parent_dec_const = def.decreases.as_ref().and_then(|d| {
            eval_const_term(&subst_spec_term(d, &def.params, &slice_args, &scalar_args))
        });
        if nb.is_empty() && depth < 4 {
            if let Some(pdec) = parent_dec_const.filter(|v| v.is_pos()) {
                let mut sub_calls = BTreeSet::new();
                let mut sb = Vec::new();
                collect_rec_in_formula(&body_eq, specs, &mut sb, &mut sub_calls);
                for (cnb, cname, cslices, cscalars) in sub_calls {
                    if !cnb.is_empty() { continue; }
                    let Some(SpecInfo { kind: SpecKind::General(cdef), .. }) = specs.get(&cname) else { continue; };
                    let norm_scalars: Vec<Term> = cscalars
                        .iter()
                        .map(|a| eval_const_term(a).map(Term::Int).unwrap_or_else(|| a.clone()))
                        .collect();
                    let child_dec = cdef.decreases.as_ref().and_then(|d| {
                        eval_const_term(&subst_spec_term(d, &cdef.params, &cslices, &norm_scalars))
                    });
                    if let Some(cdec) = child_dec {
                        if !cdec.is_neg() && cdec < pdec {
                            let key = (Vec::new(), cname, cslices, norm_scalars);
                            if seen.insert(key.clone()) {
                                queue.push((key, depth + 1));
                            }
                        }
                    }
                }
            }
        }
    }

    out_hyps
}
