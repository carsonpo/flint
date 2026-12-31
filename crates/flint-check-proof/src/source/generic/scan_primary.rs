//! Token-level primary expression and generic call-site scanning for `TokenCallScanner`.

use std::collections::BTreeMap;

use crate::BigInt;

use super::super::ast::RawTy;
use super::super::lex::Tok;
use super::scan::TokenCallScanner;
use super::subst::subst_raw_ty;
use super::types::{normalize_raw_ty, unify_raw};

impl<'a, 'b> TokenCallScanner<'a, 'b> {
    pub(super) fn scan_primary(
        &mut self,
        env: &mut BTreeMap<String, RawTy>,
        expected: Option<&RawTy>,
    ) -> Result<Option<RawTy>, String> {
        match self.next() {
            Tok::Int(_) => Ok(None), // untyped integer literal!
            Tok::Float => Ok(Some(RawTy::Named("f64".to_string()))),
            Tok::Str(_) => Ok(Some(RawTy::Named("str".to_string()))),
            Tok::LParen => {
                if self.eat(&Tok::RParen) {
                    return Ok(Some(RawTy::Void));
                }
                let t = self.scan_expr(env, expected)?;
                while self.eat(&Tok::Comma) {
                    let _ = self.scan_expr(env, None)?;
                }
                let _ = self.eat(&Tok::RParen);
                Ok(t)
            }
            Tok::LBracket => {
                if self.eat(&Tok::RBracket) {
                    return Ok(None);
                }
                let first_ty = self.scan_expr(env, None)?;
                if self.eat(&Tok::Semi) {
                    let len = match self.next() {
                        Tok::Int(v) => v.to_i128().unwrap_or(0).max(0) as usize,
                        _ => 0,
                    };
                    let _ = self.eat(&Tok::RBracket);
                    return Ok(first_ty.map(|ft| RawTy::Array(len, Box::new(ft))));
                }
                let mut count = 1usize;
                let mut elem_ty = first_ty;
                while self.eat(&Tok::Comma) {
                    if matches!(self.peek(), Tok::RBracket | Tok::Eof) {
                        break;
                    }
                    let et = self.scan_expr(env, None)?;
                    if elem_ty.is_none() {
                        elem_ty = et;
                    }
                    count += 1;
                }
                let _ = self.eat(&Tok::RBracket);
                Ok(elem_ty.map(|ft| RawTy::Array(count, Box::new(ft))))
            }
            Tok::LBrace => {
                self.i -= 1;
                self.scan_block(env, expected)
            }
            Tok::Ident(s) if s == "true" || s == "false" => Ok(Some(RawTy::Named("bool".to_string()))),
            Tok::Ident(s) if s == "if" => {
                let mut pat_toks = Vec::new();
                let is_let = self.eat_kw("let");
                let scr_ty = if is_let {
                    while !matches!(self.peek(), Tok::Eq | Tok::LBrace | Tok::Eof) {
                        pat_toks.push(self.next());
                    }
                    let _ = self.eat(&Tok::Eq);
                    self.scan_expr(env, None)?
                } else {
                    let _ = self.scan_expr(env, None)?;
                    None
                };
                let saved_if = env.clone();
                if is_let {
                    if let Some(ref st) = scr_ty {
                        self.bind_pat_tokens(&pat_toks, st, env);
                    }
                }
                let t1 = self.scan_block(env, expected)?;
                *env = saved_if;
                let mut t2 = None;
                if self.eat_kw("else") {
                    if matches!(self.peek(), Tok::Ident(k) if k == "if") {
                        t2 = self.scan_primary(env, expected)?;
                    } else {
                        t2 = self.scan_block(env, expected)?;
                    }
                }
                Ok(t1.or(t2))
            }
            Tok::Ident(s) if s == "match" => {
                let scr_ty = self.scan_expr(env, None)?;
                let mut arm_ty = None;
                if self.eat(&Tok::LBrace) {
                    while !matches!(self.peek(), Tok::RBrace | Tok::Eof) {
                        let mut pat_toks = Vec::new();
                        let mut in_guard = false;
                        while !matches!(self.peek(), Tok::FatArrow | Tok::RBrace | Tok::Eof) {
                            let tok = self.next();
                            if matches!(&tok, Tok::Ident(k) if k == "if") {
                                in_guard = true;
                            }
                            if !in_guard {
                                pat_toks.push(tok);
                            }
                        }
                        if !self.eat(&Tok::FatArrow) {
                            break;
                        }
                        let saved_arm = env.clone();
                        if let Some(ref st) = scr_ty {
                            self.bind_pat_tokens(&pat_toks, st, env);
                        }
                        let t = if matches!(self.peek(), Tok::LBrace) {
                            self.scan_block(env, expected)?
                        } else {
                            self.scan_expr(env, expected)?
                        };
                        *env = saved_arm;
                        if arm_ty.is_none() {
                            arm_ty = t;
                        }
                        let _ = self.eat(&Tok::Comma);
                    }
                    let _ = self.eat(&Tok::RBrace);
                }
                Ok(arm_ty)
            }
            Tok::Ident(s)
                if s == "forall"
                    || (s == "exists"
                        && matches!(self.peek(), Tok::Ident(_))
                        && matches!(self.peek_at(1), Tok::Ident(i) if i == "in")) =>
            {
                let _ = self.next();
                let _ = self.eat_kw("in");
                let _ = self.scan_expr(env, None)?;
                if self.eat(&Tok::DotDot) || self.eat(&Tok::DotDotEq) {
                    let _ = self.scan_expr(env, None)?;
                }
                let _ = self.eat(&Tok::Colon);
                let _ = self.scan_expr(env, None)?;
                Ok(Some(RawTy::Named("bool".to_string())))
            }
            Tok::Ident(name) => {
                // Path / turbofish: `foo::<T>(...)`, `Buf::<u8>::new()`, `Buf<u8>::new()`,
                // `Type<T>::method(...)`, or `Type::method(...)`
                let mut explicit_targs: Vec<RawTy> = Vec::new();
                let mut full_name = name.clone();
                if self.eat(&Tok::ColonColon) {
                    if self.eat(&Tok::Lt) {
                        if !self.eat_gt() {
                            loop {
                                if let Some(t) = self.parse_ty_opt() {
                                    explicit_targs.push(t);
                                }
                                if !self.eat(&Tok::Comma) {
                                    let _ = self.eat_gt();
                                    break;
                                }
                                if self.eat_gt() {
                                    break;
                                }
                            }
                        }
                        if self.eat(&Tok::ColonColon) {
                            if let Tok::Ident(sub) = self.next() {
                                full_name = format!("{name}::{sub}");
                            }
                        }
                    } else if let Tok::Ident(sub) = self.next() {
                        full_name = format!("{name}::{sub}");
                    }
                } else if self.lookahead_angled_path() {
                    self.next(); // consume `<`
                    if !self.eat_gt() {
                        loop {
                            if let Some(t) = self.parse_ty_opt() {
                                explicit_targs.push(t);
                            }
                            if !self.eat(&Tok::Comma) {
                                let _ = self.eat_gt();
                                break;
                            }
                            if self.eat_gt() {
                                break;
                            }
                        }
                    }
                    if self.eat(&Tok::ColonColon) {
                        if let Tok::Ident(sub) = self.next() {
                            full_name = format!("{name}::{sub}");
                            if self.eat(&Tok::ColonColon) && self.eat(&Tok::Lt) && !self.eat_gt() {
                                loop {
                                    if let Some(t) = self.parse_ty_opt() {
                                        explicit_targs.push(t);
                                    }
                                    if !self.eat(&Tok::Comma) {
                                        let _ = self.eat_gt();
                                        break;
                                    }
                                    if self.eat_gt() {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                if self.eat(&Tok::LParen) {
                    let arg_infos = self.scan_call_args_list(env)?;
                    if let Some(tmpl) = self.state.verified_templates.get(&full_name).cloned() {
                        let cargs: Vec<RawTy> = if !explicit_targs.is_empty() {
                            explicit_targs.iter().map(normalize_raw_ty).collect()
                        } else {
                            let mut subst = BTreeMap::new();
                            if let Some(exp) = expected {
                                unify_raw(&tmpl.ret_ty, exp, &tmpl.type_params, &mut subst);
                            }
                            // Pass 1: non-bare-int args
                            for ((at_opt, bare_fb), (_, pty, _)) in arg_infos.iter().zip(tmpl.params.iter()) {
                                if bare_fb.is_none() {
                                    if let Some(at) = at_opt {
                                        unify_raw(pty, at, &tmpl.type_params, &mut subst);
                                    }
                                }
                            }
                            // Pass 2: bare-int args default to u64 (or i64 for negative literals)
                            for ((at_opt, bare_fb), (_, pty, _)) in arg_infos.iter().zip(tmpl.params.iter()) {
                                if at_opt.is_none() {
                                    if let Some(fb) = bare_fb {
                                        unify_raw(pty, &RawTy::Named((*fb).to_string()), &tmpl.type_params, &mut subst);
                                    }
                                }
                            }
                            let mut cargs = Vec::with_capacity(tmpl.type_params.len());
                            for tp in &tmpl.type_params {
                                if let Some(t) = subst.get(tp) {
                                    cargs.push(t.clone());
                                } else {
                                    return Err(format!(
                                        "cannot infer concrete type argument `{tp}` for call to generic verified function `{full_name}`"
                                    ));
                                }
                            }
                            cargs
                        };
                        let mangled = self.state.instantiate_verified_template(&full_name, &cargs)?;
                        return Ok(self.state.fn_sigs.get(&mangled).map(|(_, r)| r.clone()));
                    }
                    // Unproven generic free function: follow instantiation transitively!
                    if let Some(ug) = self.state.unproven_generic_fns.get(&full_name).cloned() {
                        let cargs: Vec<RawTy> = if !explicit_targs.is_empty() {
                            explicit_targs.iter().map(normalize_raw_ty).collect()
                        } else {
                            let mut subst = BTreeMap::new();
                            if let Some(exp) = expected {
                                unify_raw(&ug.ret_ty, exp, &ug.type_params, &mut subst);
                            }
                            for ((at_opt, bare_fb), (_, pty)) in arg_infos.iter().zip(ug.params.iter()) {
                                if bare_fb.is_none() {
                                    if let Some(at) = at_opt {
                                        unify_raw(pty, at, &ug.type_params, &mut subst);
                                    }
                                }
                            }
                            for ((at_opt, bare_fb), (_, pty)) in arg_infos.iter().zip(ug.params.iter()) {
                                if at_opt.is_none() {
                                    if let Some(fb) = bare_fb {
                                        unify_raw(pty, &RawTy::Named((*fb).to_string()), &ug.type_params, &mut subst);
                                    }
                                }
                            }
                            let mut cargs = Vec::with_capacity(ug.type_params.len());
                            for tp in &ug.type_params {
                                if let Some(t) = subst.get(tp) {
                                    cargs.push(t.clone());
                                } else {
                                    return Err(format!(
                                        "cannot infer concrete type argument `{tp}` for call to generic function `{full_name}`"
                                    ));
                                }
                            }
                            cargs
                        };
                        self.scan_unproven_generic_fn(&full_name, &cargs)?;
                        let subst: BTreeMap<String, RawTy> = ug
                            .type_params
                            .iter()
                            .cloned()
                            .zip(cargs)
                            .collect();
                        return Ok(Some(subst_raw_ty(&ug.ret_ty, &subst)));
                    }
                    // Static generic method call `Type::method(...)` or `Type::<T>::method(...)`:
                    if let Some((ty_name, mname)) = full_name.split_once("::") {
                        if let Some(gm) = self
                            .state
                            .generic_methods
                            .get(&(ty_name.to_string(), mname.to_string()))
                            .cloned()
                        {
                            let mut all_tps = gm.impl_tparams.clone();
                            all_tps.extend(gm.fn_tparams.clone());
                            let mut subst = BTreeMap::new();
                            if !explicit_targs.is_empty() && explicit_targs.len() == all_tps.len() {
                                for (tp, ta) in all_tps.iter().zip(explicit_targs.iter()) {
                                    subst.insert(tp.clone(), normalize_raw_ty(ta));
                                }
                            } else {
                                if let Some(exp) = expected {
                                    unify_raw(&gm.ret_ty, exp, &all_tps, &mut subst);
                                }
                                for ((at_opt, bare_fb), (_, pty)) in arg_infos.iter().zip(gm.params.iter()) {
                                    if bare_fb.is_none() {
                                        if let Some(at) = at_opt {
                                            unify_raw(pty, at, &all_tps, &mut subst);
                                        }
                                    }
                                }
                                for ((at_opt, bare_fb), (_, pty)) in arg_infos.iter().zip(gm.params.iter()) {
                                    if at_opt.is_none() {
                                        if let Some(fb) = bare_fb {
                                            unify_raw(pty, &RawTy::Named((*fb).to_string()), &all_tps, &mut subst);
                                        }
                                    }
                                }
                            }
                            let mut cargs = Vec::with_capacity(all_tps.len());
                            for tp in &all_tps {
                                if let Some(t) = subst.get(tp) {
                                    cargs.push(t.clone());
                                } else {
                                    return Err(format!(
                                        "cannot infer concrete type argument `{tp}` for call to generic method `{full_name}`"
                                    ));
                                }
                            }
                            self.scan_unproven_generic_method(ty_name, mname, &cargs)?;
                            return Ok(Some(subst_raw_ty(&gm.ret_ty, &subst)));
                        }
                    }
                    // Built-in return types for accurate inference in unverified code
                    let ret = match full_name.as_str() {
                        "Buf::new" | "Buf::with_cap" | "Buf::zeros" => {
                            explicit_targs.first().map(|t| RawTy::Buf(Box::new(normalize_raw_ty(t))))
                        }
                        "BufU8::new" | "BufU8::with_cap" | "BufU8::zeros" => {
                            Some(RawTy::Buf(Box::new(RawTy::Named("u8".to_string()))))
                        }
                        "BufU16::new" | "BufU16::with_cap" | "BufU16::zeros" => {
                            Some(RawTy::Buf(Box::new(RawTy::Named("u16".to_string()))))
                        }
                        "BufU32::new" | "BufU32::with_cap" | "BufU32::zeros" => {
                            Some(RawTy::Buf(Box::new(RawTy::Named("u32".to_string()))))
                        }
                        "BufU64::new" | "BufU64::with_cap" | "BufU64::zeros" => {
                            Some(RawTy::Buf(Box::new(RawTy::Named("u64".to_string()))))
                        }
                        "BufU128::new" | "BufU128::with_cap" | "BufU128::zeros" => {
                            Some(RawTy::Buf(Box::new(RawTy::Named("u128".to_string()))))
                        }
                        "BufUsize::new" | "BufUsize::with_cap" | "BufUsize::zeros" => {
                            Some(RawTy::Buf(Box::new(RawTy::Named("usize".to_string()))))
                        }
                        "BufI8::new" | "BufI8::with_cap" | "BufI8::zeros" => {
                            Some(RawTy::Buf(Box::new(RawTy::Named("i8".to_string()))))
                        }
                        "BufI16::new" | "BufI16::with_cap" | "BufI16::zeros" => {
                            Some(RawTy::Buf(Box::new(RawTy::Named("i16".to_string()))))
                        }
                        "BufI32::new" | "BufI32::with_cap" | "BufI32::zeros" => {
                            Some(RawTy::Buf(Box::new(RawTy::Named("i32".to_string()))))
                        }
                        "BufI64::new" | "BufI64::with_cap" | "BufI64::zeros" => {
                            Some(RawTy::Buf(Box::new(RawTy::Named("i64".to_string()))))
                        }
                        "BufI128::new" | "BufI128::with_cap" | "BufI128::zeros" => {
                            Some(RawTy::Buf(Box::new(RawTy::Named("i128".to_string()))))
                        }
                        "BufF32::new" | "BufF32::with_cap" | "BufF32::zeros" => {
                            Some(RawTy::Buf(Box::new(RawTy::Named("f32".to_string()))))
                        }
                        "BufF64::new" | "BufF64::with_cap" | "BufF64::zeros" => {
                            Some(RawTy::Buf(Box::new(RawTy::Named("f64".to_string()))))
                        }
                        "cmp_ord" => Some(RawTy::Named("i32".to_string())),
                        "eq" => Some(RawTy::Named("bool".to_string())),
                        "Some" | "Option::Some" if arg_infos.len() == 1 => arg_infos[0]
                            .0
                            .clone()
                            .map(|it| RawTy::Generic { name: "Option".to_string(), args: vec![it] }),
                        _ => self.state.fn_sigs.get(&full_name).map(|(_, r)| r.clone()).or_else(|| {
                            full_name.split_once("::").and_then(|(tn, mn)| {
                                self.state
                                    .method_sigs
                                    .get(&(tn.to_string(), mn.to_string()))
                                    .map(|(_, r)| r.clone())
                            })
                        }),
                    };
                    return Ok(ret);
                }
                if let Some((tps, gfields)) = self.state.generic_structs.get(&full_name).cloned() {
                    if self.eat(&Tok::LBrace) {
                        let mut subst = BTreeMap::new();
                        let mut fvals = Vec::new();
                        while !matches!(self.peek(), Tok::RBrace | Tok::Eof) {
                            let fname = match self.next() {
                                Tok::Ident(s) => s,
                                _ => String::new(),
                            };
                            if self.eat(&Tok::Colon) {
                                let start_i = self.i;
                                let ft = self.scan_expr(env, None)?;
                                let end_i = self.i;
                                let bare_fb = if ft.is_some() {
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
                                fvals.push((fname, ft, bare_fb));
                            }
                            let _ = self.eat(&Tok::Comma);
                        }
                        let _ = self.eat(&Tok::RBrace);
                        for (fnm, ft, bare_fb) in &fvals {
                            if bare_fb.is_none() {
                                if let (Some(t), Some((_, pty))) =
                                    (ft, gfields.iter().find(|(n, _)| n == fnm))
                                {
                                    unify_raw(pty, t, &tps, &mut subst);
                                }
                            }
                        }
                        for (fnm, ft, bare_fb) in &fvals {
                            if ft.is_none() {
                                if let (Some(fb), Some((_, pty))) =
                                    (bare_fb, gfields.iter().find(|(n, _)| n == fnm))
                                {
                                    unify_raw(pty, &RawTy::Named((*fb).to_string()), &tps, &mut subst);
                                }
                            }
                        }
                        if tps.iter().all(|tp| subst.contains_key(tp)) {
                            let args = tps.iter().map(|tp| subst[tp].clone()).collect();
                            return Ok(Some(RawTy::Generic { name: full_name, args }));
                        }
                        return Ok(None);
                    }
                }
                if (self.state.parsed.structs.contains_key(&full_name)
                    || self.state.struct_fields.contains_key(&full_name))
                    && self.eat(&Tok::LBrace)
                {
                    while !matches!(self.peek(), Tok::RBrace | Tok::Eof) {
                        let _ = self.next();
                        if self.eat(&Tok::Colon) {
                            let _ = self.scan_expr(env, None)?;
                        }
                        let _ = self.eat(&Tok::Comma);
                    }
                    let _ = self.eat(&Tok::RBrace);
                    return Ok(Some(RawTy::Named(full_name)));
                }
                Ok(env.get(&full_name).cloned().or_else(|| self.state.const_tys.get(&full_name).cloned()))
            }
            _ => Ok(None),
        }
    }
}
