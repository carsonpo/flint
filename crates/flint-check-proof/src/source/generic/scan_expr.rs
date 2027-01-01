//! Token-level block, operator-precedence, and postfix call scanning for `TokenCallScanner`.

use std::collections::BTreeMap;

use crate::BigInt;

use super::super::ast::RawTy;
use super::super::lex::Tok;
use super::scan::{ScannedArg, TokenCallScanner};
use super::subst::subst_raw_ty;
use super::types::unify_raw;

impl<'a, 'b> TokenCallScanner<'a, 'b> {
    pub(super) fn scan_block(
        &mut self,
        env: &mut BTreeMap<String, RawTy>,
        expected: Option<&RawTy>,
    ) -> Result<Option<RawTy>, String> {
        if !self.eat(&Tok::LBrace) {
            return Ok(None);
        }
        let saved = env.clone();
        let mut last_ty = None;
        while !matches!(self.peek(), Tok::RBrace | Tok::Eof) {
            while self.eat(&Tok::Semi) {}
            if matches!(self.peek(), Tok::RBrace | Tok::Eof) {
                break;
            }
            if self.eat_kw("let") {
                let _ = self.eat_kw("mut");
                let vname = match self.next() {
                    Tok::Ident(s) => s,
                    _ => String::new(),
                };
                let annot = if self.eat(&Tok::Colon) {
                    self.parse_ty_opt()
                } else {
                    None
                };
                if self.eat(&Tok::Eq) {
                    let start_i = self.i;
                    let inf = self.scan_expr(env, annot.as_ref())?;
                    let end_i = self.i;
                    let defaulted = inf.or_else(|| {
                        if end_i == start_i + 2 && matches!(self.toks.get(start_i), Some(Tok::Minus)) {
                            if let Some(Tok::Int(v)) = self.toks.get(start_i + 1) {
                                let name = if *v > BigInt::from_i128(1i128 << 63) { "i128" } else { "i64" };
                                return Some(RawTy::Named(name.to_string()));
                            }
                        } else if end_i == start_i + 1 {
                            if let Some(Tok::Int(v)) = self.toks.get(start_i) {
                                let name = if *v > BigInt::u64_max() { "u128" } else { "u64" };
                                return Some(RawTy::Named(name.to_string()));
                            }
                        }
                        None
                    });
                    if !vname.is_empty() {
                        if let Some(t) = annot.or(defaulted) {
                            env.insert(vname, t);
                        }
                    }
                }
                let _ = self.eat(&Tok::Semi);
                last_ty = None;
                continue;
            }
            if self.eat_kw("return") {
                if !matches!(self.peek(), Tok::Semi | Tok::RBrace | Tok::Eof) {
                    let r = env.get("__ret__").cloned();
                    let _ = self.scan_expr(env, r.as_ref())?;
                }
                let _ = self.eat(&Tok::Semi);
                last_ty = None;
                continue;
            }
            if self.eat_kw("for") {
                let v = match self.next() {
                    Tok::Ident(s) => s,
                    _ => String::new(),
                };
                let _ = self.eat_kw("in");
                let _ = self.scan_expr(env, None)?;
                if self.eat(&Tok::DotDot) || self.eat(&Tok::DotDotEq) {
                    let _ = self.scan_expr(env, None)?;
                }
                while !matches!(self.peek(), Tok::LBrace | Tok::Eof) {
                    self.next();
                }
                let saved_for = env.clone();
                if !v.is_empty() {
                    env.insert(v, RawTy::Named("usize".to_string()));
                }
                self.scan_block(env, None)?;
                *env = saved_for;
                last_ty = None;
                continue;
            }
            if self.eat_kw("while") {
                let mut pat_toks = Vec::new();
                let is_let = self.eat_kw("let");
                if is_let {
                    while !matches!(self.peek(), Tok::Eq | Tok::LBrace | Tok::Eof) {
                        pat_toks.push(self.next());
                    }
                    let _ = self.eat(&Tok::Eq);
                }
                let scr_ty = self.scan_expr(env, None)?;
                while !matches!(self.peek(), Tok::LBrace | Tok::Eof) {
                    self.next();
                }
                let saved_w = env.clone();
                if is_let {
                    if let Some(ref st) = scr_ty {
                        self.bind_pat_tokens(&pat_toks, st, env);
                    }
                }
                self.scan_block(env, None)?;
                *env = saved_w;
                last_ty = None;
                continue;
            }
            if matches!(self.peek(), Tok::Label(_)) && self.peek_at(1) == &Tok::Colon {
                self.next();
                self.next();
                continue;
            }
            if self.eat_kw("break") || self.eat_kw("continue") {
                if matches!(self.peek(), Tok::Label(_)) {
                    self.next();
                }
                let _ = self.eat(&Tok::Semi);
                last_ty = None;
                continue;
            }
            if matches!(self.peek(), Tok::Ident(s) if s == "reveal") && matches!(self.peek_at(1), Tok::Ident(_)) {
                self.next();
                let _ = self.scan_expr(env, None)?;
                let _ = self.eat(&Tok::Semi);
                last_ty = None;
                continue;
            }
            if self.eat_kw("assert") || self.eat_kw("check") || self.eat_kw("use_lemma") {
                let _ = self.scan_expr(env, None)?;
                let _ = self.eat(&Tok::Semi);
                last_ty = None;
                continue;
            }
            if matches!(self.peek(), Tok::Ident(s) if s == "witness")
                && !matches!(
                    self.peek_at(1),
                    Tok::LParen
                        | Tok::Eq
                        | Tok::Dot
                        | Tok::LBracket
                        | Tok::ColonColon
                        | Tok::Semi
                        | Tok::RBrace
                        | Tok::RParen
                        | Tok::Comma
                        | Tok::Eof
                )
            {
                self.next();
                let _ = self.scan_expr(env, None)?;
                let _ = self.eat(&Tok::Semi);
                last_ty = None;
                continue;
            }
            let e_ty = self.scan_expr(env, expected)?;
            if self.eat(&Tok::Eq) {
                let _ = self.scan_expr(env, e_ty.as_ref())?;
                let _ = self.eat(&Tok::Semi);
                last_ty = None;
            } else if self.eat(&Tok::Semi) {
                last_ty = None;
            } else {
                last_ty = e_ty;
            }
        }
        let _ = self.eat(&Tok::RBrace);
        *env = saved;
        Ok(last_ty)
    }

    pub(super) fn scan_expr_until(
        &mut self,
        env: &mut BTreeMap<String, RawTy>,
        expected: Option<&RawTy>,
        stops: &[Tok],
    ) -> Result<Option<RawTy>, String> {
        let ty = self.scan_expr(env, expected)?;
        while !stops.contains(self.peek()) && !matches!(self.peek(), Tok::Eof | Tok::RBrace) {
            self.next();
        }
        Ok(ty)
    }

    pub(super) fn scan_expr(
        &mut self,
        env: &mut BTreeMap<String, RawTy>,
        expected: Option<&RawTy>,
    ) -> Result<Option<RawTy>, String> {
        self.scan_bin(env, expected, 0)
    }

    fn bin_prec(t: &Tok) -> Option<u8> {
        match t {
            Tok::FatArrow => Some(1),
            Tok::OrOr => Some(2),
            Tok::AndAnd => Some(3),
            Tok::EqEq | Tok::Ne | Tok::Lt | Tok::Le | Tok::Gt | Tok::Ge => Some(4),
            Tok::Pipe => Some(5),
            Tok::Caret => Some(6),
            Tok::Amp => Some(7),
            Tok::Shl | Tok::Shr => Some(8),
            Tok::Plus | Tok::Minus => Some(9),
            Tok::Star | Tok::Slash | Tok::Percent => Some(10),
            _ => None,
        }
    }

    fn scan_bin(
        &mut self,
        env: &mut BTreeMap<String, RawTy>,
        expected: Option<&RawTy>,
        min_prec: u8,
    ) -> Result<Option<RawTy>, String> {
        let mut lhs_ty = self.scan_unary(env, expected)?;
        loop {
            if self.eat_kw("as") {
                if let Some(t) = self.parse_ty_opt() {
                    lhs_ty = Some(t);
                }
                continue;
            }
            let Some(prec) = Self::bin_prec(self.peek()) else {
                break;
            };
            if prec < min_prec {
                break;
            }
            let op = self.next();
            let is_cmp_or_logic = matches!(
                op,
                Tok::EqEq | Tok::Ne | Tok::Lt | Tok::Le | Tok::Gt | Tok::Ge | Tok::AndAnd | Tok::OrOr | Tok::FatArrow
            );
            let rhs_exp = if is_cmp_or_logic { None } else { lhs_ty.as_ref().or(expected) };
            let rhs_ty = self.scan_bin(env, rhs_exp, prec + 1)?;
            lhs_ty = if is_cmp_or_logic {
                Some(RawTy::Named("bool".to_string()))
            } else {
                lhs_ty.or(rhs_ty)
            };
        }
        Ok(lhs_ty)
    }

    fn scan_unary(
        &mut self,
        env: &mut BTreeMap<String, RawTy>,
        expected: Option<&RawTy>,
    ) -> Result<Option<RawTy>, String> {
        if self.eat(&Tok::Minus) {
            let is_int = matches!(self.peek(), Tok::Int(_));
            let t = self.scan_unary(env, expected)?;
            return Ok(if is_int { None } else { t });
        }
        if self.eat(&Tok::Bang) {
            let t = self.scan_unary(env, expected)?;
            return Ok(t.or_else(|| Some(RawTy::Named("bool".to_string()))));
        }
        if self.eat(&Tok::Star) {
            let t = self.scan_unary(env, None)?;
            return Ok(t);
        }
        self.scan_postfix(env, expected)
    }

    fn scan_postfix(
        &mut self,
        env: &mut BTreeMap<String, RawTy>,
        expected: Option<&RawTy>,
    ) -> Result<Option<RawTy>, String> {
        let mut ty = self.scan_primary(env, expected)?;
        loop {
            if self.eat(&Tok::Dot) {
                let Tok::Ident(field) = self.next() else {
                    break;
                };
                if self.eat(&Tok::LParen) {
                    let arg_infos = self.scan_call_args_list(env)?;
                    ty = match (field.as_str(), &ty) {
                        ("as_slice" | "slice", Some(RawTy::Buf(et) | RawTy::Slice(et) | RawTy::Array(_, et))) => {
                            Some(RawTy::Slice(et.clone()))
                        }
                        ("pop", Some(RawTy::Buf(et))) => Some(self.state.popped_ty(et)),
                        ("pop_opt", Some(RawTy::Buf(et))) => Some(RawTy::Generic {
                            name: "Option".to_string(),
                            args: vec![(**et).clone()],
                        }),
                        ("as_bytes", Some(RawTy::Named(s))) if s == "str" => {
                            Some(RawTy::Slice(Box::new(RawTy::Named("u8".to_string()))))
                        }
                        ("load_u32_le", _) => Some(RawTy::Named("u32".to_string())),
                        ("load_u64_le", _) => Some(RawTy::Named("u64".to_string())),
                        ("is_some" | "is_none" | "is_ok" | "is_err", _) => {
                            Some(RawTy::Named("bool".to_string()))
                        }
                        (_, Some(RawTy::Named(sn))) => {
                            if let Some(gm) = self.state.generic_methods.get(&(sn.clone(), field.clone())).cloned() {
                                let mut subst = BTreeMap::new();
                                for ((at_opt, bare_fb), (_, pty)) in arg_infos.iter().zip(gm.params.iter().skip(1)) {
                                    if bare_fb.is_none() {
                                        if let Some(at) = at_opt {
                                            unify_raw(pty, at, &gm.fn_tparams, &mut subst);
                                        }
                                    }
                                }
                                for ((at_opt, bare_fb), (_, pty)) in arg_infos.iter().zip(gm.params.iter().skip(1)) {
                                    if at_opt.is_none() {
                                        if let Some(fb) = bare_fb {
                                            unify_raw(pty, &RawTy::Named((*fb).to_string()), &gm.fn_tparams, &mut subst);
                                        }
                                    }
                                }
                                let mut cargs = Vec::new();
                                for tp in &gm.fn_tparams {
                                    if let Some(t) = subst.get(tp) {
                                        cargs.push(t.clone());
                                    } else {
                                        return Err(format!(
                                            "cannot infer concrete type argument `{tp}` for call to generic method `{sn}::{field}`"
                                        ));
                                    }
                                }
                                self.scan_unproven_generic_method(sn, &field, &cargs)?;
                                Some(subst_raw_ty(&gm.ret_ty, &subst))
                            } else {
                                self.state
                                    .method_sigs
                                    .get(&(sn.clone(), field))
                                    .map(|(_, r)| r.clone())
                            }
                        }
                        (_, Some(RawTy::Generic { name: sn, args: rargs })) => {
                            if let Some(gm) = self.state.generic_methods.get(&(sn.clone(), field.clone())).cloned() {
                                if gm.impl_tparams.len() != rargs.len() {
                                    return Err(format!(
                                        "generic impl `{sn}` expects {} type arg(s), got {}",
                                        gm.impl_tparams.len(),
                                        rargs.len()
                                    ));
                                }
                                let mut subst: BTreeMap<String, RawTy> =
                                    gm.impl_tparams.iter().cloned().zip(rargs.iter().cloned()).collect();
                                for ((at_opt, bare_fb), (_, pty)) in arg_infos.iter().zip(gm.params.iter().skip(1)) {
                                    if bare_fb.is_none() {
                                        if let Some(at) = at_opt {
                                            unify_raw(pty, at, &gm.fn_tparams, &mut subst);
                                        }
                                    }
                                }
                                for ((at_opt, bare_fb), (_, pty)) in arg_infos.iter().zip(gm.params.iter().skip(1)) {
                                    if at_opt.is_none() {
                                        if let Some(fb) = bare_fb {
                                            unify_raw(pty, &RawTy::Named((*fb).to_string()), &gm.fn_tparams, &mut subst);
                                        }
                                    }
                                }
                                let mut all_args = rargs.clone();
                                for tp in &gm.fn_tparams {
                                    if let Some(t) = subst.get(tp) {
                                        all_args.push(t.clone());
                                    } else {
                                        return Err(format!(
                                            "cannot infer concrete type argument `{tp}` for call to generic method `{sn}::{field}`"
                                        ));
                                    }
                                }
                                self.scan_unproven_generic_method(sn, &field, &all_args)?;
                                Some(subst_raw_ty(&gm.ret_ty, &subst))
                            } else {
                                None
                            }
                        }
                        (_, None) => {
                            if self.state.generic_methods.keys().any(|(_, mn)| mn == &field) {
                                return Err(format!(
                                    "cannot infer receiver type for call to generic method `.{field}()`"
                                ));
                            }
                            None
                        }
                        _ => None,
                    };
                } else {
                    ty = match (&ty, field.as_str()) {
                        (Some(RawTy::Slice(_) | RawTy::Buf(_) | RawTy::Array(_, _)), "len")
                        | (Some(RawTy::Buf(_)), "cap") => Some(RawTy::Named("usize".to_string())),
                        (Some(RawTy::Named(s)), "len") if s == "str" => {
                            Some(RawTy::Named("usize".to_string()))
                        }
                        (Some(RawTy::Named(sn)), fname) => self
                            .state
                            .struct_fields
                            .get(sn)
                            .and_then(|fs| fs.iter().find(|(n, _)| n == fname).map(|(_, t)| t.clone())),
                        (Some(RawTy::Generic { name: sn, args: sargs }), fname) => {
                            self.state.generic_structs.get(sn).and_then(|(tps, fs)| {
                                if tps.len() != sargs.len() {
                                    return None;
                                }
                                let subst: BTreeMap<String, RawTy> =
                                    tps.iter().cloned().zip(sargs.iter().cloned()).collect();
                                fs.iter()
                                    .find(|(n, _)| n == fname)
                                    .map(|(_, ft)| subst_raw_ty(ft, &subst))
                            })
                        }
                        _ => None,
                    };
                }
            } else if self.eat(&Tok::LBracket) {
                let _ = self.scan_expr(env, None)?;
                let is_range = self.eat(&Tok::DotDot) || self.eat(&Tok::DotDotEq);
                if is_range {
                    let _ = self.scan_expr(env, None)?;
                }
                let _ = self.eat(&Tok::RBracket);
                ty = if is_range {
                    match ty {
                        Some(RawTy::Buf(et) | RawTy::Slice(et) | RawTy::Array(_, et)) => Some(RawTy::Slice(et)),
                        other => other,
                    }
                } else {
                    match ty {
                        Some(RawTy::Buf(et) | RawTy::Slice(et) | RawTy::Array(_, et)) => Some(*et),
                        Some(RawTy::Named(s)) if s == "str" => Some(RawTy::Named("u8".to_string())),
                        _ => None,
                    }
                };
            } else if self.eat(&Tok::Question) {
                // unwrap Option<T> / Result<T, E>
                ty = match ty {
                    Some(RawTy::Generic { name, mut args }) if (name == "Option" || name == "Result") && !args.is_empty() => {
                        Some(args.remove(0))
                    }
                    _ => None,
                };
            } else {
                break;
            }
        }
        Ok(ty)
    }

    pub(super) fn scan_call_args_list(
        &mut self,
        env: &mut BTreeMap<String, RawTy>,
    ) -> Result<Vec<ScannedArg>, String> {
        let mut out = Vec::new();
        if !self.eat(&Tok::RParen) {
            loop {
                if self.eat(&Tok::RParen) {
                    break;
                }
                let _ = self.eat_kw("inout") || self.eat_kw("move");
                let start_i = self.i;
                let t = self.scan_expr(env, None)?;
                let end_i = self.i;
                let bare_fallback = if t.is_some() {
                    None
                } else if end_i == start_i + 2 && matches!(self.toks.get(start_i), Some(Tok::Minus)) {
                    if let Some(Tok::Int(v)) = self.toks.get(start_i + 1) {
                        Some(if *v > BigInt::from_i128(1i128 << 63) { "i128" } else { "i64" })
                    } else {
                        None
                    }
                } else if end_i == start_i + 1 {
                    if let Some(Tok::Int(v)) = self.toks.get(start_i) {
                        Some(if *v > BigInt::u64_max() { "u128" } else { "u64" })
                    } else {
                        None
                    }
                } else {
                    None
                };
                out.push((t, bare_fallback));
                if !self.eat(&Tok::Comma) {
                    let _ = self.eat(&Tok::RParen);
                    break;
                }
            }
        }
        Ok(out)
    }
}
