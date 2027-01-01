//! Top-level Flint declaration parsing (`struct`, `spec fn`, `theorem`/`lemma`, `fn`, `impl`).

use crate::Formula;
use std::collections::{BTreeMap, BTreeSet};

use super::ast::{
    AstBlock, SpecMode,
    ConstVal, EnumSchema, ExpectedVc, FnContract, IntTy, LeafFieldKind, ParamKind, ParsedGenericFn, PayTy,
    ParsedPureFn, ParsedSource, ParsedSpecRaw, ParsedStruct, ParsedTheorem, RawTy, RetTy, SpecInfo,
    StructFieldTy, flatten_struct_fields, old_struct_path_var,
};
use super::consts::{RawConst, eval_raw_consts};
use super::generic::monomorphize_and_bind_generics;
use super::generic::types::lower_concrete_param_ty;
use super::lex::{Tok, end_of_spec_without_body, lex};
use super::lift::LiftCtx;
use super::parse::Sp;
use super::spec_unfold::{build_requires_spec_wf_goal, verify_and_classify_specs};

impl Sp {
    #[allow(clippy::too_many_arguments)]
    fn parse_theorem(
        &mut self,
        is_lemma: bool,
        structs: &BTreeMap<String, ParsedStruct>,
        enums: &BTreeMap<String, EnumSchema>,
        consts: &BTreeMap<String, ConstVal>,
        specs: &BTreeMap<String, SpecInfo>,
        fn_contracts: &BTreeMap<String, FnContract>,
        methods: &BTreeMap<(String, String), FnContract>,
    ) -> Result<ParsedTheorem, String> {
        let name = self.expect_ident()?;
        self.expect(&Tok::LParen)?;
        let (mut params, mut sig_parts, mut seen) = (Vec::new(), Vec::new(), BTreeSet::new());
        if !self.eat(&Tok::RParen) {
            loop {
                if matches!(self.peek(), Tok::RParen) { self.next(); break; }
                let pn = self.expect_ident()?;
                super::ast::check_plain_name(&pn)?;
                if !seen.insert(pn.clone()) {
                    return Err(format!("source-binding FAIL: duplicate parameter `{pn}` in theorem `{name}`"));
                }
                self.expect(&Tok::Colon)?;
                let (pk, ty_s) = self.parse_strict_type(structs, enums)?;
                sig_parts.push(format!("{pn}: {ty_s}"));
                params.push((pn, pk));
                if !self.eat(&Tok::Comma) { self.expect(&Tok::RParen)?; break; }
            }
        }
        let lctx = LiftCtx::from_params(&params, RetTy::Void, true, structs, enums, consts, specs, fn_contracts, methods);
        let (mut req_exprs, mut ens_exprs) = (Vec::new(), Vec::new());
        let (mut requires, mut ensures, mut ensures_safety, mut shift_goals) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        while !matches!(self.peek(), Tok::LBrace | Tok::Eof) {
            if self.eat_kw("requires") {
                let e = self.parse_expr(structs)?;
                let mut s_obs = Vec::new();
                lctx.collect_contract_shift_safety(&e, &mut s_obs)?;
                if !s_obs.is_empty() {
                    shift_goals.push(Formula::Implies(Box::new(Formula::and_f(requires.clone())), Box::new(Formula::and_f(s_obs))));
                }
                requires.push(lctx.lift_formula(&e)?);
                req_exprs.push(e);
            } else if self.eat_kw("ensures") {
                let e = self.parse_expr(structs)?;
                lctx.collect_contract_nonlinear_safety(&e, &mut ensures_safety)?;
                let mut s_obs = Vec::new();
                lctx.collect_contract_shift_safety(&e, &mut s_obs)?;
                if !s_obs.is_empty() {
                    shift_goals.push(Formula::Implies(Box::new(Formula::and_f(requires.clone())), Box::new(Formula::and_f(s_obs))));
                }
                ensures.push(lctx.lift_formula(&e)?);
                ens_exprs.push(e);
            } else { return Err(format!("unexpected token `{:?}` in header of `{name}`", self.peek())); }
        }
        let requires_spec_wf = build_requires_spec_wf_goal(&lctx, &req_exprs, &requires)?;
        let mut ens_wf_obs = Vec::new();
        for e in &ens_exprs { lctx.collect_spec_call_reqs(e, &mut ens_wf_obs)?; }
        let ensures_spec_wf = if ens_wf_obs.is_empty() { None } else { Some(Formula::and_f(ens_wf_obs)) };
        let shift_safety_goal = if shift_goals.is_empty() { None } else { Some(Formula::and_f(shift_goals)) };
        let steps = self.parse_proof_steps(&lctx, structs)?;
        Ok(ParsedTheorem { is_lemma, name, param_sig: sig_parts.join(", "), params, requires, requires_spec_wf, ensures, ensures_spec_wf, ensures_safety, shift_safety_goal, steps })
    }

    fn parse_generic_fn_decl(
        &mut self,
        structs: &BTreeMap<String, ParsedStruct>,
        enums: &BTreeMap<String, EnumSchema>,
    ) -> Result<ParsedGenericFn, String> {
        let name = self.expect_ident()?;
        self.expect(&Tok::Lt)?;
        let mut type_params = Vec::new();
        let mut seen_tp = BTreeSet::new();
        if !self.eat_gt() {
            loop {
                let tp = self.expect_ident()?;
                if !seen_tp.insert(tp.clone()) {
                    return Err(format!("source-binding FAIL: duplicate type parameter `{tp}` in generic fn `{name}`"));
                }
                type_params.push(tp);
                if !self.eat(&Tok::Comma) {
                    self.expect_gt()?;
                    break;
                }
                if self.eat_gt() {
                    break;
                }
            }
        }
        self.expect(&Tok::LParen)?;
        let mut params = Vec::new();
        let mut seen = BTreeSet::new();
        if !self.eat(&Tok::RParen) {
            loop {
                if matches!(self.peek(), Tok::RParen) { self.next(); break; }
                let is_inout = self.eat_kw("inout");
                if !is_inout { let _ = self.eat_kw("move"); }
                let pn = self.expect_ident()?;
                super::ast::check_plain_name(&pn)?;
                if !seen.insert(pn.clone()) {
                    return Err(format!("duplicate parameter `{pn}` in generic fn `{name}`"));
                }
                self.expect(&Tok::Colon)?;
                let pty = self.parse_raw_type()?;
                params.push((pn, pty, is_inout));
                if !self.eat(&Tok::Comma) { self.expect(&Tok::RParen)?; break; }
            }
        }
        let ret_ty = if self.eat(&Tok::Arrow) {
            self.parse_raw_type()?
        } else {
            RawTy::Void
        };
        let mut effects: Vec<String> = Vec::new();
        if self.eat_kw("with") {
            self.expect(&Tok::LBrace)?;
            while !matches!(self.peek(), Tok::RBrace | Tok::Eof) {
                if let Tok::Ident(ef) = self.next() {
                    effects.push(ef);
                    let _ = self.eat(&Tok::Comma);
                } else {
                    effects.push("<invalid>".into());
                }
            }
            let _ = self.eat(&Tok::RBrace);
        }
        let has_effects = !effects.is_empty();
        let has_disallowed_effects = effects.iter().any(|e| e != "Alloc");
        let (mut requires, mut ensures, mut decreases) = (Vec::new(), Vec::new(), None);
        while !matches!(self.peek(), Tok::LBrace | Tok::Eof) {
            if self.eat_kw("requires") { requires.push(self.parse_expr(structs)?); }
            else if self.eat_kw("ensures") { ensures.push(self.parse_expr(structs)?); }
            else if self.eat_kw("decreases") {
                if decreases.is_some() {
                    return Err(format!("duplicate `decreases` clause on generic fn `{name}`"));
                }
                decreases = Some(self.parse_expr(structs)?);
            } else {
                return Err(format!("unexpected token `{:?}` in generic fn `{name}` header", self.peek()));
            }
        }
        let body_start = self.i;
        self.type_params = type_params.clone();
        let body_res = self.parse_block_with_enums(structs, enums);
        self.type_params.clear();
        if body_res.is_err() {
            self.i = body_start;
            self.skip_balanced_braces();
        }
        let has_proof = matches!(self.peek(), Tok::Ident(s) if s == "proof");
        let mut proof_toks = Vec::new();
        if has_proof {
            let _ = self.eat_kw("proof");
            let p_start = self.i;
            self.skip_balanced_braces();
            let p_end = self.i;
            proof_toks = self.toks[p_start..p_end].to_vec();
        }
        Ok(ParsedGenericFn {
            type_params,
            params,
            ret_ty,
            has_effects,
            has_disallowed_effects,
            has_proof,
            requires,
            ensures,
            decreases,
            body: body_res,
            proof_toks,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn parse_fn_decl(
        &mut self,
        impl_ty: Option<&str>,
        structs: &BTreeMap<String, ParsedStruct>,
        enums: &BTreeMap<String, EnumSchema>,
        consts: &BTreeMap<String, ConstVal>,
        specs: &BTreeMap<String, SpecInfo>,
        fn_contracts: &BTreeMap<String, FnContract>,
        methods: &BTreeMap<(String, String), FnContract>,
    ) -> Result<(FnContract, Result<Option<ParsedPureFn>, String>), String> {
        let short_name = self.expect_ident()?;
        let display_name = match impl_ty { Some(t) => format!("{t}::{short_name}"), None => short_name.clone() };
        self.expect(&Tok::LParen)?;
        let (mut params, mut sig_parts, mut seen) = (Vec::new(), Vec::new(), BTreeSet::new());
        if !self.eat(&Tok::RParen) {
            loop {
                if matches!(self.peek(), Tok::RParen) { self.next(); break; }
                let is_inout = self.eat_kw("inout");
                if !is_inout { let _ = self.eat_kw("move"); }
                let pn = self.expect_ident()?;
                super::ast::check_plain_name(&pn)?;
                if !seen.insert(pn.clone()) {
                    return Err(format!("duplicate parameter `{pn}` in fn `{display_name}`"));
                }
                let (pk, ty_s) = if pn == "self" && !matches!(self.peek(), Tok::Colon) {
                    let st = impl_ty.ok_or("`self` outside impl")?;
                    if !structs.contains_key(st) { return Err(format!("struct `{st}` has non-scalar fields")); }
                    (ParamKind::Struct(st.to_string()), st.to_string())
                } else {
                    self.expect(&Tok::Colon)?;
                    self.parse_strict_type(structs, enums)?
                };
                sig_parts.push(if is_inout { format!("inout {pn}: {ty_s}") } else { format!("{pn}: {ty_s}") });
                params.push((pn, pk, is_inout));
                if !self.eat(&Tok::Comma) { self.expect(&Tok::RParen)?; break; }
            }
        }
        let (ret_ty, ret_sig) = if self.eat(&Tok::Arrow) {
            if matches!(self.peek(), Tok::Ident(s) if matches!(s.as_str(), "void" | "unit")) {
                let rn = self.expect_ident()?;
                (RetTy::Void, rn)
            } else if self.eat(&Tok::LParen) {
                self.expect(&Tok::RParen)?;
                (RetTy::Void, "()".into())
            } else {
                let (pk, sig) = self.parse_strict_type(structs, enums)?;
                match pk {
                    ParamKind::Scalar { ty, .. } => (RetTy::Scalar(ty), sig),
                    ParamKind::Enum(es) => (RetTy::Enum(es), sig),
                    ParamKind::Struct(st) => (RetTy::Struct(st), sig),
                    ParamKind::Array(n, et) => (RetTy::Array(n, et), sig),
                    ParamKind::Slice(et) if sig.starts_with("Buf<") => (RetTy::Buf(et), sig),
                    _ => return Err(format!("unsupported return type `{sig}`")),
                }
            }
        } else { (RetTy::Void, "void".into()) };
        let mut effects: Vec<String> = Vec::new();
        if self.eat_kw("with") {
            self.expect(&Tok::LBrace)?;
            while !matches!(self.peek(), Tok::RBrace | Tok::Eof) {
                if let Tok::Ident(ef) = self.next() {
                    effects.push(ef);
                    let _ = self.eat(&Tok::Comma);
                } else {
                    effects.push("<invalid>".into());
                }
            }
            let _ = self.eat(&Tok::RBrace);
        }
        let has_effects = !effects.is_empty();
        let has_disallowed_effects = effects.iter().any(|e| e != "Alloc");
        let (mut requires, mut ensures, mut decreases) = (Vec::new(), Vec::new(), None);
        while !matches!(self.peek(), Tok::LBrace | Tok::Eof) {
            if self.eat_kw("requires") { requires.push(self.parse_expr(structs)?); }
            else if self.eat_kw("ensures") { ensures.push(self.parse_expr(structs)?); }
            else if self.eat_kw("decreases") {
                if decreases.is_some() {
                    return Err(format!("duplicate `decreases` clause on fn `{display_name}`"));
                }
                decreases = Some(self.parse_expr(structs)?);
            }
            else { return Err(format!("unexpected token `{:?}` in fn `{display_name}` header", self.peek())); }
        }
        let body_start = self.i;
        let body_res = self.parse_block_with_enums(structs, enums);
        if body_res.is_err() {
            self.i = body_start;
            self.skip_balanced_braces();
        }
        let has_proof = matches!(self.peek(), Tok::Ident(s) if s == "proof");
        let contract = FnContract {
            display_name: display_name.clone(),
            short_name: short_name.clone(),
            params: params.clone(),
            ret_ty: ret_ty.clone(),
            has_effects,
            has_proof,
            requires: requires.clone(),
            ensures: ensures.clone(),
            decreases: decreases.clone(),
        };
        if !has_proof {
            if decreases.is_some() {
                return Err(format!("source-binding FAIL: `decreases` on fn `{display_name}` requires a `proof` block"));
            }
            return Ok((contract, Ok(None)));
        }
        if has_disallowed_effects { return Ok((contract, Err("verified fn may only declare `with {}` or `with { Alloc }`".into()))); }
        let body = match body_res {
            Ok(b) => b,
            Err(e) => return Ok((contract, Err(e))),
        };
        let _ = self.eat_kw("proof");
        let base_params: Vec<(String, ParamKind)> = params.iter().map(|(n, pk, _)| (n.clone(), pk.clone())).collect();
        let mut lctx = LiftCtx::from_params(&base_params, ret_ty.clone(), true, structs, enums, consts, specs, fn_contracts, methods);
        for (pn, pk, is_io) in &params {
            if *is_io {
                match pk {
                    ParamKind::Scalar { ty, .. } => { lctx.var_tys.insert(format!("__old_{pn}"), *ty); }
                    ParamKind::Enum(es) => { lctx.register_old_enum_slot_tys(pn, es); }
                    ParamKind::Slice(et) => { lctx.arr_elem_tys.insert(format!("__old_{pn}"), *et); }
                    ParamKind::Array(n, et) => {
                        let oa = format!("__old_{pn}");
                        lctx.arr_lens.insert(oa.clone(), *n);
                        lctx.arr_elem_tys.insert(oa, *et);
                    }
                    ParamKind::Struct(st) => {
                        if let Some(leaves) = flatten_struct_fields(st, structs) {
                            for (path, fk) in leaves {
                                let ofv = old_struct_path_var(pn, &path);
                                match fk {
                                    LeafFieldKind::Scalar { ty, .. } => { lctx.var_tys.insert(ofv, ty); }
                                    LeafFieldKind::Slice(et) => { lctx.arr_elem_tys.insert(ofv, et); }
                                    LeafFieldKind::Array(n, et) => {
                                        lctx.arr_lens.insert(ofv.clone(), n);
                                        lctx.arr_elem_tys.insert(ofv, et);
                                    }
                                }
                            }
                        }
                    }
                    ParamKind::TypeParam(_) | ParamKind::OpaqueSlice(_) | ParamKind::OpaqueBuf(_) => {}
                    ParamKind::OpaqueArray(n, _) => { lctx.arr_lens.insert(format!("__old_{pn}"), *n); }
                }
            }
        }
        let steps = match self.parse_proof_steps(&lctx, structs) {
            Ok(s) => s,
            Err(e) => return Ok((contract, Err(e))),
        };
        Ok((contract, Ok(Some(ParsedPureFn {
            display_name, type_params: Vec::new(), param_sig: sig_parts.join(", "), ret_sig, params, ret_ty, requires, ensures, decreases, body, steps,
        }))))
    }
}

fn is_contract_continuation_tok(t: &Tok) -> bool {
    matches!(
        t,
        Tok::LBrace
            | Tok::AndAnd | Tok::OrOr | Tok::FatArrow
            | Tok::EqEq | Tok::Ne | Tok::Lt | Tok::Le | Tok::Gt | Tok::Ge
            | Tok::Plus | Tok::Minus | Tok::Star | Tok::Slash | Tok::Percent
            | Tok::Amp | Tok::Pipe | Tok::Caret | Tok::Shl | Tok::Shr
            | Tok::Dot | Tok::LBracket | Tok::RParen
    ) || matches!(t, Tok::Ident(k) if matches!(k.as_str(), "requires" | "ensures" | "decreases" | "with" | "else" | "as"))
}

fn skip_fn_header_and_body(p: &mut Sp) -> bool {
    let mut has_contract = false;
    while !matches!(p.peek(), Tok::Eof) {
        if p.eat_kw("with") {
            if matches!(p.peek(), Tok::LBrace) {
                p.skip_balanced_braces();
            }
            continue;
        }
        if p.eat_kw("ensures") || p.eat_kw("decreases") {
            has_contract = true;
            continue;
        }
        if matches!(p.peek(), Tok::LBrace) {
            p.skip_balanced_braces();
            if is_contract_continuation_tok(p.peek()) {
                continue;
            }
            break;
        }
        // An `extern fn` has no body, and ends where the next item starts.
        if p.eat(&Tok::Semi) || is_top_level_item_start(p) {
            return has_contract;
        }
        p.next();
    }
    if p.eat_kw("proof") {
        has_contract = true;
        p.skip_balanced_braces();
    }
    has_contract
}

fn is_top_level_item_start(p: &Sp) -> bool {
    match p.peek() {
        Tok::At => true,
        Tok::Ident(k) => match k.as_str() {
            "pub" | "fn" | "spec" | "extern" | "struct" | "enum" | "linear" | "const" | "impl"
            | "theorem" | "lemma" => true,
            "use" | "test" => matches!(p.peek_at(1), Tok::Str(_)),
            _ => false,
        },
        _ => false,
    }
}

fn skip_balanced_delims(p: &mut Sp, open: &Tok, close: &Tok) {
    if p.peek() != open {
        return;
    }
    p.next();
    let mut depth = 1usize;
    while depth > 0 && !matches!(p.peek(), Tok::Eof) {
        let t = p.next();
        if &t == open {
            depth += 1;
        } else if &t == close {
            depth -= 1;
        }
    }
}

fn skip_const_rest(p: &mut Sp) {
    while !matches!(p.peek(), Tok::Eof) {
        match p.peek() {
            Tok::Semi => {
                p.next();
                break;
            }
            Tok::LBrace => p.skip_balanced_braces(),
            Tok::LBracket => skip_balanced_delims(p, &Tok::LBracket, &Tok::RBracket),
            Tok::LParen => skip_balanced_delims(p, &Tok::LParen, &Tok::RParen),
            _ if is_top_level_item_start(p) => break,
            _ => {
                p.next();
            }
        }
    }
}

pub(super) fn parse_source_file(src: &str) -> Result<ParsedSource, String> {
    let toks = lex(src)?;
    // Pass 1: collect verified `struct` / `linear struct` declarations (scalars, refined scalars,
    // `Buf<T>`, `Slice<T>`, `[N]T`, and nested acyclic structs thereof), scalar-payload `enum`s,
    // top-level scalar `const`s, & `spec fn` declarations first.
    let mut raw_structs: BTreeMap<String, ParsedStruct> = BTreeMap::new();
    let mut raw_enums: BTreeMap<String, Vec<(String, Vec<RawTy>)>> = BTreeMap::new();
    let mut raw_consts: BTreeMap<String, RawConst> = BTreeMap::new();
    let mut ambiguous_consts: BTreeSet<String> = BTreeSet::new();
    let mut specs: BTreeMap<String, SpecInfo> = BTreeMap::new();
    let mut spec_vcs: Vec<ExpectedVc> = Vec::new();
    let mut spec_warnings: Vec<String> = Vec::new();
    {
        let mut p = Sp { toks: toks.clone(), i: 0, struct_names: BTreeSet::new(), enums: BTreeMap::new(), type_params: Vec::new() };
        while !matches!(p.peek(), Tok::Eof) {
            if p.eat_kw("pub") || p.eat_kw("linear") { continue; }
            if p.eat_kw("const") {
                if let Tok::Ident(cname) = p.peek().clone() {
                    p.next();
                    let is_dup = raw_consts.contains_key(&cname) || ambiguous_consts.contains(&cname);
                    if is_dup {
                        ambiguous_consts.insert(cname.clone());
                        raw_consts.remove(&cname);
                    }
                    let mut parsed_rc: Option<RawConst> = None;
                    if !is_dup && p.eat(&Tok::Colon) {
                        if let Tok::Ident(tyn) = p.peek().clone() {
                            if let Some(it) = IntTy::from_name(&tyn) {
                                p.next();
                                let mut bounds_opt = Some(it.bounds());
                                if p.eat_kw("in") {
                                    let lo_opt = match p.next() { Tok::Int(v) => Some(v), _ => None };
                                    let inc = if p.eat(&Tok::DotDotEq) { Some(true) } else if p.eat(&Tok::DotDot) { Some(false) } else { None };
                                    let hi_opt = match p.next() { Tok::Int(v) => Some(v), _ => None };
                                    bounds_opt = match (lo_opt, inc, hi_opt) {
                                        (Some(lo), Some(inc), Some(hi)) => {
                                            let hi_inc = if inc { hi } else { hi.sub(&crate::BigInt::one()) };
                                            let (blo, bhi) = it.bounds();
                                            if lo >= blo && hi_inc <= bhi && lo <= hi_inc {
                                                Some((lo, hi_inc))
                                            } else {
                                                None
                                            }
                                        }
                                        _ => None,
                                    };
                                }
                                if let (Some((lo, hi)), true) = (bounds_opt, p.eat(&Tok::Eq)) {
                                    let val_start = p.i;
                                    let empty_structs = BTreeMap::new();
                                    if let Ok(expr) = p.parse_expr(&empty_structs) {
                                        if p.eat(&Tok::Semi) || matches!(p.peek(), Tok::Eof) || is_top_level_item_start(&p) {
                                            parsed_rc = Some(RawConst { ty: it, lo, hi, expr });
                                        } else {
                                            p.i = val_start;
                                            skip_const_rest(&mut p);
                                        }
                                    } else {
                                        p.i = val_start;
                                        skip_const_rest(&mut p);
                                    }
                                } else {
                                    skip_const_rest(&mut p);
                                }
                            } else {
                                skip_const_rest(&mut p);
                            }
                        } else {
                            skip_const_rest(&mut p);
                        }
                    } else {
                        skip_const_rest(&mut p);
                    }
                    if let Some(rc) = parsed_rc {
                        raw_consts.insert(cname, rc);
                    }
                } else {
                    skip_const_rest(&mut p);
                }
                continue;
            }
            if p.eat_kw("struct") {
                if let Tok::Ident(sname) = p.next() {
                    if p.eat(&Tok::LBrace) {
                        let mut fields = Vec::new();
                        let mut all_supported = true;
                        while !matches!(p.peek(), Tok::RBrace | Tok::Eof) {
                            let _ = p.eat_kw("pub");
                            if let Tok::Ident(fnm) = p.next() {
                                if p.eat(&Tok::Colon) {
                                    let fty = if p.eat(&Tok::LBracket) {
                                        let len_opt = match p.next() {
                                            Tok::Int(v) => v.to_i128().filter(|&x| x >= 0).map(|x| x as usize),
                                            _ => None,
                                        };
                                        if let (Some(n), true) = (len_opt, p.eat(&Tok::RBracket)) {
                                            if let Tok::Ident(et) = p.next() {
                                                IntTy::from_name(&et).map(|eit| StructFieldTy::Array(n, eit))
                                            } else { None }
                                        } else { None }
                                    } else if let Tok::Ident(tyn) = p.next() {
                                        if (tyn == "Buf" || tyn == "Slice") && p.eat(&Tok::Lt) {
                                            if let Tok::Ident(et) = p.next() {
                                                if p.eat(&Tok::Gt) {
                                                    IntTy::from_name(&et).map(StructFieldTy::Slice)
                                                } else { None }
                                            } else { None }
                                        } else if let Some(it) = IntTy::from_name(&tyn) {
                                            if p.eat_kw("in") {
                                                let lo_opt = match p.next() { Tok::Int(v) => Some(v), _ => None };
                                                let inc = if p.eat(&Tok::DotDotEq) { Some(true) } else if p.eat(&Tok::DotDot) { Some(false) } else { None };
                                                let hi_opt = match p.next() { Tok::Int(v) => Some(v), _ => None };
                                                if let (Some(lo), Some(inc), Some(hi)) = (lo_opt, inc, hi_opt) {
                                                    let hi_inc = if inc { hi } else { hi.sub(&crate::BigInt::one()) };
                                                    let (blo, bhi) = it.bounds();
                                                    if lo >= blo && hi_inc <= bhi && lo <= hi_inc {
                                                        Some(StructFieldTy::Scalar { ty: it, lo, hi: hi_inc })
                                                    } else { None }
                                                } else { None }
                                            } else {
                                                let (lo, hi) = it.bounds();
                                                Some(StructFieldTy::Scalar { ty: it, lo, hi })
                                            }
                                        } else if !matches!(p.peek(), Tok::Lt) {
                                            Some(StructFieldTy::Struct(tyn))
                                        } else {
                                            None
                                        }
                                    } else { None };
                                    if let Some(ft) = fty {
                                        fields.push((fnm, ft));
                                        let _ = p.eat(&Tok::Comma);
                                        continue;
                                    }
                                }
                            }
                            all_supported = false;
                            while !matches!(p.peek(), Tok::RBrace | Tok::Eof) { p.next(); }
                        }
                        let _ = p.eat(&Tok::RBrace);
                        if all_supported && !fields.is_empty() {
                            raw_structs.insert(sname, ParsedStruct { fields });
                        }
                    }
                }
                continue;
            }
            if p.eat_kw("enum") {
                if let Tok::Ident(ename) = p.next() {
                    if matches!(p.peek(), Tok::Lt) {
                        // Skip generic user enum declarations
                        while !matches!(p.peek(), Tok::LBrace | Tok::Eof) { p.next(); }
                        p.skip_balanced_braces();
                        continue;
                    }
                    if p.eat(&Tok::LBrace) {
                        let mut variants = Vec::new();
                        let mut ok = true;
                        while !matches!(p.peek(), Tok::RBrace | Tok::Eof) {
                            if let Tok::Ident(vname) = p.next() {
                                let mut ptys = Vec::new();
                                if p.eat(&Tok::LParen) {
                                    while !matches!(p.peek(), Tok::RParen | Tok::Eof) {
                                        match p.parse_raw_type() {
                                            Ok(ty) => ptys.push(ty),
                                            Err(_) => ok = false,
                                        }
                                        if !ok || !p.eat(&Tok::Comma) { break; }
                                    }
                                    ok = ok && p.eat(&Tok::RParen);
                                    if !ok { break; }
                                }
                                variants.push((vname, ptys));
                                let _ = p.eat(&Tok::Comma);
                                continue;
                            }
                            ok = false;
                            break;
                        }
                        while !matches!(p.peek(), Tok::RBrace | Tok::Eof) { p.next(); }
                        let _ = p.eat(&Tok::RBrace);
                        if ok && !variants.is_empty() {
                            raw_enums.insert(ename, variants);
                        }
                    }
                }
                continue;
            }
            if matches!(p.peek(), Tok::LBrace) { p.skip_balanced_braces(); continue; }
            p.next();
        }
    }
    let mut structs: BTreeMap<String, ParsedStruct> = BTreeMap::new();
    for (sname, ps) in &raw_structs {
        if flatten_struct_fields(sname, &raw_structs).is_some() {
            structs.insert(sname.clone(), ps.clone());
        }
    }
    // An enum can contain other enums. Each turn adds the enums for which all the parts are known, so
    // an enum that contains itself is never added.
    let mut enums: BTreeMap<String, EnumSchema> = BTreeMap::new();
    loop {
        let before = enums.len();
        for (name, raw) in &raw_enums {
            if enums.contains_key(name) { continue; }
            let pay = |ty: &RawTy| {
                let (pk, _) = lower_concrete_param_ty(ty, &structs, &enums).ok()?;
                PayTy::from_kind(&pk, &structs)
            };
            let vs: Option<Vec<_>> = raw.iter()
                .map(|(vn, tys)| Some((vn.clone(), tys.iter().map(pay).collect::<Option<Vec<_>>>()?)))
                .collect();
            if let Some(vs) = vs { enums.insert(name.clone(), EnumSchema::new(name.clone(), name, vs)); }
        }
        if enums.len() == before { break; }
    }
    let consts = eval_raw_consts(&raw_consts, &ambiguous_consts);
    let struct_names: BTreeSet<String> = structs.keys().cloned().collect();
    let mut raw_specs: Vec<ParsedSpecRaw> = Vec::new();
    {
        let mut p = Sp { toks: toks.clone(), i: 0, struct_names: struct_names.clone(), enums: enums.clone(), type_params: Vec::new() };
        while !matches!(p.peek(), Tok::Eof) {
            if p.eat_kw("pub") { continue; }
            if p.eat_kw("const") { skip_const_rest(&mut p); continue; }
            if p.eat_kw("spec") {
                let opaque = p.i >= 2 && matches!(&p.toks[p.i - 2], Tok::Ident(w) if w == "opaque");
                let end_without_body = end_of_spec_without_body(&p.toks, p.i);
                if p.eat_kw("fn") {
                    let sname = p.expect_ident()?;
                    p.expect(&Tok::LParen)?;
                    let (mut params, mut seen) = (Vec::new(), BTreeSet::new());
                    if !p.eat(&Tok::RParen) {
                        loop {
                            if matches!(p.peek(), Tok::RParen) { p.next(); break; }
                            if p.eat_kw("inout") || p.eat_kw("move") {
                                return Err(format!("source-binding FAIL: spec fn `{sname}` parameter cannot be `inout` or `move`"));
                            }
                            let pn = p.expect_ident()?;
                            super::ast::check_plain_name(&pn)?;
                            if !seen.insert(pn.clone()) {
                                return Err(format!("source-binding FAIL: duplicate parameter `{pn}` in spec fn `{sname}`"));
                            }
                            p.expect(&Tok::Colon)?;
                            let (pk, _) = p.parse_strict_type(&structs, &enums)?;
                            params.push((pn, pk));
                            if !p.eat(&Tok::Comma) { p.expect(&Tok::RParen)?; break; }
                        }
                    }
                    let ret_ty = if p.eat(&Tok::Arrow) {
                        let rn = p.expect_ident()?;
                        Some(IntTy::from_name(&rn).ok_or_else(|| format!("source-binding FAIL: unsupported return type `{rn}` in spec fn `{sname}`"))?)
                    } else { None };
                    if p.eat_kw("with") {
                        p.expect(&Tok::LBrace)?;
                        if !p.eat(&Tok::RBrace) {
                            return Err(format!("source-binding FAIL: spec fn `{sname}` must be pure (`with {{}}`)"));
                        }
                    }
                    if let Some(end) = end_without_body {
                        if opaque {
                            return Err(format!("source-binding FAIL: opaque spec fn `{sname}` has no body"));
                        }
                        p.i = end;
                        let body = AstBlock { stmts: Vec::new(), tail: None };
                        raw_specs.push(ParsedSpecRaw { name: sname, mode: SpecMode::NoBody, params, ret_ty, requires: Vec::new(), ensures: Vec::new(), decreases: None, body });
                        continue;
                    }
                    let mode = if opaque { SpecMode::Opaque } else { SpecMode::Open };
                    let (mut requires, mut ensures, mut decreases) = (Vec::new(), Vec::new(), None);
                    while !matches!(p.peek(), Tok::LBrace | Tok::Eof) {
                        if p.eat_kw("requires") { requires.push(p.parse_expr(&structs)?); }
                        else if p.eat_kw("ensures") { ensures.push(p.parse_expr(&structs)?); }
                        else if p.eat_kw("decreases") {
                            if decreases.is_some() {
                                return Err(format!("source-binding FAIL: duplicate `decreases` in spec fn `{sname}`"));
                            }
                            decreases = Some(p.parse_expr(&structs)?);
                        } else {
                            return Err(format!("source-binding FAIL: unexpected token `{:?}` in spec fn `{sname}` header", p.peek()));
                        }
                    }
                    let body = p.parse_block_with_enums(&structs, &enums)?;
                    if p.eat_kw("proof") {
                        return Err(format!("source-binding FAIL: spec fn `{sname}` cannot have a `proof` block"));
                    }
                    raw_specs.push(ParsedSpecRaw { name: sname, mode, params, ret_ty, requires, ensures, decreases, body });
                }
                continue;
            }
            if matches!(p.peek(), Tok::LBrace) { p.skip_balanced_braces(); continue; }
            p.next();
        }
    }
    verify_and_classify_specs(&raw_specs, &consts, &mut specs, &mut spec_vcs, &mut spec_warnings)?;

    // Pass 2: parse all theorems, fns, and impl methods (recording fn contracts before bodies are VCG'd).
    let mut p = Sp { toks, i: 0, struct_names, enums: enums.clone(), type_params: Vec::new() };
    let (mut theorems, mut fn_contracts, mut methods) = (Vec::new(), BTreeMap::new(), BTreeMap::new());
    let (mut pure_fns, mut fn_parse_reasons) = (BTreeMap::new(), BTreeMap::new());
    let (mut fn_names, mut verified_fn_names) = (BTreeSet::new(), BTreeSet::new());
    let mut generic_fns: BTreeMap<String, ParsedGenericFn> = BTreeMap::new();
    while !matches!(p.peek(), Tok::Eof) {
        if p.eat_kw("pub") { continue; }
        if p.eat_kw("const") { skip_const_rest(&mut p); continue; }
        if p.eat_kw("spec") {
            if let Some(end) = end_of_spec_without_body(&p.toks, p.i) {
                p.i = end;
                continue;
            }
            while !matches!(p.peek(), Tok::LBrace | Tok::Eof) {
                if p.eat_kw("with") { p.skip_balanced_braces(); continue; }
                p.next();
            }
            p.skip_balanced_braces();
            continue;
        }
        if p.eat_kw("theorem") { theorems.push(p.parse_theorem(false, &structs, &enums, &consts, &specs, &fn_contracts, &methods)?); continue; }
        if p.eat_kw("lemma") { theorems.push(p.parse_theorem(true, &structs, &enums, &consts, &specs, &fn_contracts, &methods)?); continue; }
        if p.eat_kw("fn") {
            let save_i = p.i;
            let fname = if let Tok::Ident(n) = p.peek().clone() { Some(n) } else { None };
            let is_generic = fname.is_some() && matches!(p.toks.get(save_i + 1), Some(Tok::Lt));
            let has_contract = skip_fn_header_and_body(&mut p);
            let end_i = p.i;
            if let Some(n) = fname {
                p.i = save_i;
                if is_generic {
                    match p.parse_generic_fn_decl(&structs, &enums) {
                        Ok(gf) => {
                            generic_fns.insert(n.clone(), gf);
                        }
                        Err(reason) => {
                            if reason.starts_with("source-binding FAIL:") {
                                return Err(reason);
                            }
                            if has_contract {
                                verified_fn_names.insert(n.clone());
                                fn_parse_reasons.insert(n.clone(), reason);
                            }
                        }
                    }
                    p.i = end_i;
                    if !has_contract {
                        fn_names.insert(n);
                    }
                } else {
                    match p.parse_fn_decl(None, &structs, &enums, &consts, &specs, &fn_contracts, &methods) {
                        Ok((contract, pf_res)) => {
                            fn_contracts.insert(n.clone(), contract);
                            if has_contract {
                                verified_fn_names.insert(n.clone());
                                match pf_res {
                                    Ok(Some(pf)) => { pure_fns.insert(n.clone(), pf); }
                                    Ok(None) => { fn_parse_reasons.insert(n.clone(), "fn missing proof block".into()); }
                                    Err(reason) => { fn_parse_reasons.insert(n.clone(), reason); }
                                }
                            }
                        }
                        Err(reason) => {
                            if reason.starts_with("source-binding FAIL:") {
                                return Err(reason);
                            }
                            if has_contract {
                                verified_fn_names.insert(n.clone());
                                fn_parse_reasons.insert(n.clone(), reason);
                            }
                        }
                    }
                    p.i = end_i;
                    fn_names.insert(n);
                }
            }
            continue;
        }
        if p.eat_kw("impl") {
            let mut ty_name = String::new();
            while !matches!(p.peek(), Tok::LBrace | Tok::Eof) {
                if let Tok::Ident(s) = p.next() { if ty_name.is_empty() { ty_name = s; } }
            }
            if p.eat(&Tok::LBrace) {
                let mut d = 1usize;
                while d > 0 && !matches!(p.peek(), Tok::Eof) {
                    if d == 1 && p.eat_kw("pub") { continue; }
                    if d == 1 && p.eat_kw("fn") {
                        let save_i = p.i;
                        let mn = if let Tok::Ident(s) = p.peek().clone() { Some(s) } else { None };
                        let has_contract = skip_fn_header_and_body(&mut p);
                        let end_i = p.i;
                        if let Some(mn) = mn {
                            let q = format!("{ty_name}::{mn}");
                            p.i = save_i;
                            match p.parse_fn_decl(Some(&ty_name), &structs, &enums, &consts, &specs, &fn_contracts, &methods) {
                                Ok((contract, pf_res)) => {
                                    methods.insert((ty_name.clone(), mn.clone()), contract);
                                    if has_contract {
                                        verified_fn_names.insert(q.clone());
                                        match pf_res {
                                            Ok(Some(pf)) => { pure_fns.insert(q.clone(), pf); }
                                            Ok(None) => { fn_parse_reasons.insert(q.clone(), "method missing proof block".into()); }
                                            Err(reason) => { fn_parse_reasons.insert(q.clone(), reason); }
                                        }
                                    }
                                }
                                Err(reason) => {
                                    if reason.starts_with("source-binding FAIL:") {
                                        return Err(reason);
                                    }
                                    if has_contract {
                                        verified_fn_names.insert(q.clone());
                                        fn_parse_reasons.insert(q.clone(), reason);
                                    }
                                }
                            }
                            p.i = end_i;
                            fn_names.insert(q);
                        }
                        continue;
                    }
                    match p.next() { Tok::LBrace => d += 1, Tok::RBrace => d -= 1, _ => {} }
                }
            }
            continue;
        }
        if matches!(p.peek(), Tok::LBrace) { p.skip_balanced_braces(); continue; }
        p.next();
    }
    let mut parsed = ParsedSource {
        structs,
        enums,
        consts,
        specs,
        spec_vcs,
        spec_warnings,
        theorems,
        fn_contracts,
        methods,
        pure_fns,
        fn_parse_reasons,
        fn_names,
        verified_fn_names,
        generic_fns,
        generic_instance_origins: BTreeMap::new(),
    };
    monomorphize_and_bind_generics(src, &mut parsed)?;
    Ok(parsed)
}
