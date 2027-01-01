//! Lightweight token-level call scanner over all items and signatures in a source file.

use std::collections::{BTreeMap, BTreeSet};

use super::super::ast::RawTy;
use super::super::dups::is_item_start;
use super::super::lex::{Tok, end_of_spec_without_body};
use super::expand::{MAX_CHECKER_MONO_DEPTH, MonoState, UnprovenGenericFn, UnprovenGenericMethod};
use super::subst::subst_raw_ty;
use super::types::{pay_ty_to_raw_ty, mangle_generic_name, normalize_raw_ty};

/// Lightweight token-level scanner over ALL non-generic functions, impl methods, consts,
/// and tests in `src` (including UNVERIFIED functions such as `fn main()`, which may contain
/// floats, strings, `Fs.print_u64`, `Buf::new()`, array literals, etc.). Discovers every
/// call site to any verified generic template so NO instantiation can ever be dropped or
/// smuggle an unsupported concrete type (`f64`/`f32`/`str`/`Box`)!
pub(super) struct TokenCallScanner<'a, 'b> {
    pub(super) toks: Vec<Tok>,
    pub(super) i: usize,
    pub(super) state: &'a mut MonoState<'b>,
    pub(super) scanned_unproven: BTreeSet<String>,
    pub(super) scan_depth: usize,
}

pub(super) type ScannedArg = (Option<RawTy>, Option<&'static str>);

impl<'a, 'b> TokenCallScanner<'a, 'b> {
    pub(super) fn peek(&self) -> &Tok {
        self.toks.get(self.i).unwrap_or(&Tok::Eof)
    }
    pub(super) fn peek_at(&self, off: usize) -> &Tok {
        self.toks.get(self.i + off).unwrap_or(&Tok::Eof)
    }
    pub(super) fn next(&mut self) -> Tok {
        let t = self.peek().clone();
        if self.i < self.toks.len() {
            self.i += 1;
        }
        t
    }
    pub(super) fn eat(&mut self, t: &Tok) -> bool {
        if self.peek() == t {
            self.i += 1;
            true
        } else {
            false
        }
    }
    pub(super) fn eat_kw(&mut self, k: &str) -> bool {
        if matches!(self.peek(), Tok::Ident(s) if s == k) {
            self.i += 1;
            true
        } else {
            false
        }
    }
    pub(super) fn eat_gt(&mut self) -> bool {
        match self.peek() {
            Tok::Gt => {
                self.i += 1;
                true
            }
            Tok::Shr => {
                self.toks[self.i] = Tok::Gt;
                true
            }
            _ => false,
        }
    }

    /// Read-only lookahead for `Name<T, ...>::method` without mutating `Tok::Shr` or
    /// misreading comparisons such as `a < b`, `a < b && c > d`, `a < b >> 1`, or `a < b > c`.
    pub(super) fn lookahead_angled_path(&self) -> bool {
        if self.peek() != &Tok::Lt {
            return false;
        }
        let mut j = self.i + 1;
        let mut depth: usize = 1;
        while j < self.toks.len() && depth > 0 {
            match &self.toks[j] {
                Tok::Lt => depth += 1,
                Tok::Gt => depth -= 1,
                Tok::Shr => {
                    if depth >= 2 {
                        depth -= 2;
                    } else {
                        return false;
                    }
                }
                Tok::Ident(_)
                | Tok::Comma
                | Tok::ColonColon
                | Tok::LBracket
                | Tok::RBracket
                | Tok::LParen
                | Tok::RParen
                | Tok::Int(_) => {}
                _ => return false,
            }
            j += 1;
        }
        depth == 0
            && matches!(self.toks.get(j), Some(Tok::ColonColon))
            && matches!(self.toks.get(j + 1), Some(Tok::Ident(_)))
    }

    pub(super) fn parse_ty_opt(&mut self) -> Option<RawTy> {
        let save = self.i;
        if self.eat(&Tok::LBracket) {
            let n = match self.next() {
                Tok::Int(v) => v.to_i128().filter(|&x| x >= 0)? as usize,
                _ => {
                    self.i = save;
                    return None;
                }
            };
            if !self.eat(&Tok::RBracket) {
                self.i = save;
                return None;
            }
            let inner = self.parse_ty_opt()?;
            return Some(RawTy::Array(n, Box::new(inner)));
        }
        if self.eat(&Tok::LParen) {
            if self.eat(&Tok::RParen) {
                return Some(RawTy::Void);
            }
            self.i = save;
            return None;
        }
        let Tok::Ident(name) = self.next() else {
            self.i = save;
            return None;
        };
        if matches!(name.as_str(), "void" | "unit") {
            return Some(RawTy::Void);
        }
        if self.eat(&Tok::Lt) {
            let mut args = Vec::new();
            if !self.eat_gt() {
                loop {
                    let Some(a) = self.parse_ty_opt() else {
                        self.i = save;
                        return None;
                    };
                    args.push(a);
                    if !self.eat(&Tok::Comma) {
                        if !self.eat_gt() {
                            self.i = save;
                            return None;
                        }
                        break;
                    }
                    if self.eat_gt() {
                        break;
                    }
                }
            }
            if name == "Slice" && args.len() == 1 {
                return Some(RawTy::Slice(Box::new(args.remove(0))));
            }
            if name == "Buf" && args.len() == 1 {
                return Some(RawTy::Buf(Box::new(args.remove(0))));
            }
            return Some(RawTy::Generic { name, args });
        }
        if self.eat_kw("in") {
            let _ = self.next();
            if self.eat(&Tok::DotDotEq) || self.eat(&Tok::DotDot) {
                let _ = self.next();
            }
        }
        Some(RawTy::Named(name))
    }

    fn parse_type_params_list(&mut self) -> Vec<String> {
        let mut tps = Vec::new();
        if self.eat(&Tok::Lt) {
            if !self.eat_gt() {
                loop {
                    if let Tok::Ident(tp) = self.next() {
                        tps.push(tp);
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
        tps
    }

    fn parse_fn_param_names_and_types(&mut self, impl_ty: Option<&RawTy>) -> (Vec<(String, RawTy)>, RawTy) {
        let mut params = Vec::new();
        if self.eat(&Tok::LParen) {
            while !matches!(self.peek(), Tok::RParen | Tok::Eof) {
                let _ = self.eat_kw("inout") || self.eat_kw("move");
                if let Tok::Ident(pn) = self.next() {
                    if pn == "self" && !matches!(self.peek(), Tok::Colon) {
                        if let Some(st) = impl_ty {
                            params.push(("self".to_string(), st.clone()));
                        }
                    } else if self.eat(&Tok::Colon) {
                        if let Some(t) = self.parse_ty_opt() {
                            params.push((pn, t));
                        }
                    }
                }
                if !self.eat(&Tok::Comma) {
                    break;
                }
            }
            let _ = self.eat(&Tok::RParen);
        }
        let rty = if self.eat(&Tok::Arrow) {
            self.parse_ty_opt().unwrap_or(RawTy::Void)
        } else {
            RawTy::Void
        };
        (params, rty)
    }

    fn skip_to_fn_body_brace(&mut self) -> Option<usize> {
        while !matches!(self.peek(), Tok::LBrace | Tok::Eof) {
            if self.eat_kw("with") && matches!(self.peek(), Tok::LBrace) {
                self.skip_balanced_braces();
                continue;
            }
            if self.eat(&Tok::Semi) {
                return None;
            }
            self.next();
        }
        if matches!(self.peek(), Tok::LBrace) {
            Some(self.i)
        } else {
            None
        }
    }

    pub(super) fn scan_unproven_generic_fn(&mut self, fname: &str, cargs: &[RawTy]) -> Result<(), String> {
        let norm_args: Vec<RawTy> = cargs.iter().map(normalize_raw_ty).collect();
        let key = mangle_generic_name(fname, &norm_args);
        if self.scanned_unproven.contains(&key) {
            return Ok(());
        }
        if self.scan_depth >= MAX_CHECKER_MONO_DEPTH {
            return Err(format!("generic call depth limit exceeded while scanning `{fname}`"));
        }
        let Some(ug) = self.state.unproven_generic_fns.get(fname).cloned() else {
            return Ok(());
        };
        if ug.type_params.len() != norm_args.len() {
            return Err(format!(
                "generic function `{fname}` expects {} type argument(s), got {}",
                ug.type_params.len(),
                norm_args.len()
            ));
        }
        self.scanned_unproven.insert(key);
        let subst: BTreeMap<String, RawTy> = ug
            .type_params
            .iter()
            .cloned()
            .zip(norm_args)
            .collect();
        let mut sub_env = BTreeMap::new();
        for (pn, pty) in &ug.params {
            sub_env.insert(pn.clone(), subst_raw_ty(pty, &subst));
        }
        let ret_ty = subst_raw_ty(&ug.ret_ty, &subst);
        if !matches!(ret_ty, RawTy::Void) {
            sub_env.insert("__ret__".to_string(), ret_ty.clone());
        }
        let ret_exp = if matches!(ret_ty, RawTy::Void) { None } else { Some(ret_ty) };
        let saved_i = self.i;
        self.i = ug.body_start;
        self.scan_depth += 1;
        let res = self.scan_block(&mut sub_env, ret_exp.as_ref());
        self.scan_depth -= 1;
        self.i = saved_i;
        res.map(|_| ())
    }

    pub(super) fn scan_unproven_generic_method(
        &mut self,
        ty_name: &str,
        mname: &str,
        all_args: &[RawTy],
    ) -> Result<(), String> {
        let norm_args: Vec<RawTy> = all_args.iter().map(normalize_raw_ty).collect();
        let key = mangle_generic_name(&format!("{ty_name}::{mname}"), &norm_args);
        if self.scanned_unproven.contains(&key) {
            return Ok(());
        }
        if self.scan_depth >= MAX_CHECKER_MONO_DEPTH {
            return Err(format!("generic method scan depth limit exceeded for `{ty_name}::{mname}`"));
        }
        let Some(gm) = self.state.generic_methods.get(&(ty_name.to_string(), mname.to_string())).cloned() else {
            return Ok(());
        };
        let mut all_tps = gm.impl_tparams.clone();
        all_tps.extend(gm.fn_tparams.clone());
        if all_tps.len() != norm_args.len() {
            return Err(format!(
                "generic method `{ty_name}::{mname}` expects {} type argument(s), got {}",
                all_tps.len(),
                norm_args.len()
            ));
        }
        self.scanned_unproven.insert(key);
        let subst: BTreeMap<String, RawTy> = all_tps.into_iter().zip(norm_args).collect();
        let mut sub_env = BTreeMap::new();
        for (pn, pty) in &gm.params {
            sub_env.insert(pn.clone(), subst_raw_ty(pty, &subst));
        }
        let ret_ty = subst_raw_ty(&gm.ret_ty, &subst);
        if !matches!(ret_ty, RawTy::Void) {
            sub_env.insert("__ret__".to_string(), ret_ty.clone());
        }
        let ret_exp = if matches!(ret_ty, RawTy::Void) { None } else { Some(ret_ty) };
        let saved_i = self.i;
        self.i = gm.body_start;
        self.scan_depth += 1;
        let res = self.scan_block(&mut sub_env, ret_exp.as_ref());
        self.scan_depth -= 1;
        self.i = saved_i;
        res.map(|_| ())
    }

    pub(super) fn bind_pat_tokens(&self, pat_toks: &[Tok], scr_ty: &RawTy, env: &mut BTreeMap<String, RawTy>) {
        // Handle `Some(k)`, `Option::Some(k)`, `Ok(k)`, `Result::Ok(k)`, `Err(e)`, `Result::Err(e)`,
        // `Enum::Variant(a, b)`, or bare bind `k`.
        let mut idx = 0usize;
        if pat_toks.len() == 1 {
            if let Tok::Ident(n) = &pat_toks[0] {
                if n != "_" && n != "None" && n != "true" && n != "false" {
                    env.insert(n.clone(), scr_ty.clone());
                }
            }
            return;
        }
        let mut variant = String::new();
        while idx < pat_toks.len() {
            if let Tok::Ident(s) = &pat_toks[idx] {
                variant = s.clone();
                idx += 1;
                if matches!(pat_toks.get(idx), Some(Tok::ColonColon)) {
                    idx += 1;
                    continue;
                }
                break;
            }
            idx += 1;
        }
        if !matches!(pat_toks.get(idx), Some(Tok::LParen)) {
            return;
        }
        idx += 1;
        let mut binds = Vec::new();
        while idx < pat_toks.len() && !matches!(pat_toks[idx], Tok::RParen) {
            if let Tok::Ident(b) = &pat_toks[idx] {
                binds.push(b.clone());
            }
            idx += 1;
        }
        match scr_ty {
            RawTy::Generic { name, args } if name == "Option" && args.len() == 1 => {
                if variant == "Some" {
                    if let Some(b0) = binds.first() {
                        if b0 != "_" {
                            env.insert(b0.clone(), args[0].clone());
                        }
                    }
                }
            }
            RawTy::Generic { name, args } if name == "Result" && args.len() == 2 => {
                if variant == "Ok" {
                    if let Some(b0) = binds.first() {
                        if b0 != "_" {
                            env.insert(b0.clone(), args[0].clone());
                        }
                    }
                } else if variant == "Err" {
                    if let Some(b0) = binds.first() {
                        if b0 != "_" {
                            env.insert(b0.clone(), args[1].clone());
                        }
                    }
                }
            }
            RawTy::Named(en) => {
                if let Some(schema) = self.state.parsed.enums.get(en) {
                    if let Some((_, ptys)) = schema.variant_info(&variant) {
                        for (b, pt) in binds.iter().zip(ptys.iter()) {
                            if b != "_" {
                                env.insert(b.clone(), pay_ty_to_raw_ty(pt));
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    pub(super) fn drain_pending_unproven(&mut self) -> Result<(), String> {
        while let Some((fname, cargs)) = self.state.pending_unproven_calls.pop_front() {
            self.scan_unproven_generic_fn(&fname, &cargs)?;
        }
        Ok(())
    }

    pub(super) fn scan_all_items(&mut self) -> Result<(), String> {
        self.i = 0;
        while !matches!(self.peek(), Tok::Eof) {
            if self.eat_kw("pub") || self.eat_kw("linear") || self.eat_kw("extern") {
                continue;
            }
            if self.skip_spec_without_body() {
                continue;
            }
            if self.eat_kw("spec") || self.eat_kw("theorem") || self.eat_kw("lemma") || self.eat_kw("struct") || self.eat_kw("enum") {
                self.skip_item_body();
                continue;
            }
            if self.eat_kw("const") {
                let _ = self.next();
                let mut exp = None;
                if self.eat(&Tok::Colon) {
                    exp = self.parse_ty_opt();
                }
                if self.eat(&Tok::Eq) {
                    let mut env = BTreeMap::new();
                    let _ = self.scan_expr_until(&mut env, exp.as_ref(), &[Tok::Semi]);
                    let _ = self.eat(&Tok::Semi);
                }
                continue;
            }
            if self.eat_kw("test") {
                let _ = self.next(); // string name
                if matches!(self.peek(), Tok::LBrace) {
                    let mut env = BTreeMap::new();
                    self.scan_block(&mut env, None)?;
                }
                continue;
            }
            if self.eat_kw("fn") {
                self.scan_fn_item(None)?;
                continue;
            }
            if self.eat_kw("impl") {
                let mut ty_name = String::new();
                let mut is_generic_impl = false;
                if self.eat(&Tok::Lt) {
                    is_generic_impl = true;
                    let mut d = 1usize;
                    while d > 0 && !matches!(self.peek(), Tok::Eof) {
                        match self.next() {
                            Tok::Lt => d += 1,
                            Tok::Gt => d -= 1,
                            Tok::Shr => d = d.saturating_sub(2),
                            _ => {}
                        }
                    }
                }
                if let Tok::Ident(n) = self.peek().clone() {
                    ty_name = n;
                    self.next();
                }
                if matches!(self.peek(), Tok::Lt) {
                    is_generic_impl = true;
                    let mut d = 0usize;
                    while !matches!(self.peek(), Tok::LBrace | Tok::Eof) {
                        match self.next() {
                            Tok::Lt => d += 1,
                            Tok::Gt => d = d.saturating_sub(1),
                            _ => {}
                        }
                    }
                    let _ = d;
                }
                if is_generic_impl {
                    self.skip_balanced_braces();
                    continue;
                }
                if self.eat(&Tok::LBrace) {
                    while !matches!(self.peek(), Tok::RBrace | Tok::Eof) {
                        if self.eat_kw("pub") {
                            continue;
                        }
                        if self.eat_kw("fn") {
                            self.scan_fn_item(Some(&ty_name))?;
                            continue;
                        }
                        if matches!(self.peek(), Tok::LBrace) {
                            self.skip_balanced_braces();
                            continue;
                        }
                        self.next();
                    }
                    let _ = self.eat(&Tok::RBrace);
                }
                continue;
            }
            if matches!(self.peek(), Tok::LBrace) {
                self.skip_balanced_braces();
                continue;
            }
            self.next();
        }
        Ok(())
    }

    pub(super) fn prescan_signatures(&mut self) {
        self.i = 0;
        for w in self.toks.windows(3) {
            if let [Tok::Ident(l), Tok::Ident(k), Tok::Ident(name)] = w {
                if l == "linear" && (k == "struct" || k == "enum") {
                    self.state.linear_types.insert(name.clone());
                }
            }
        }
        while !matches!(self.peek(), Tok::Eof) {
            if self.eat_kw("pub") || self.eat_kw("linear") || self.eat_kw("extern") {
                continue;
            }
            if self.skip_spec_without_body() {
                continue;
            }
            if self.eat_kw("spec") || self.eat_kw("theorem") || self.eat_kw("lemma") || self.eat_kw("enum") {
                self.skip_item_body();
                continue;
            }
            if self.eat_kw("struct") {
                if let Tok::Ident(sname) = self.next() {
                    let tps = self.parse_type_params_list();
                    let mut fields = Vec::new();
                    if self.eat(&Tok::LBrace) {
                        while !matches!(self.peek(), Tok::RBrace | Tok::Eof) {
                            let _ = self.eat_kw("pub");
                            if let Tok::Ident(fnm) = self.next() {
                                if self.eat(&Tok::Colon) {
                                    if let Some(ft) = self.parse_ty_opt() {
                                        fields.push((fnm, ft));
                                    }
                                }
                            }
                            let _ = self.eat(&Tok::Comma) || self.eat(&Tok::Semi);
                        }
                        let _ = self.eat(&Tok::RBrace);
                    }
                    if tps.is_empty() {
                        self.state.struct_fields.entry(sname).or_insert(fields);
                    } else {
                        self.state.generic_structs.insert(sname, (tps, fields));
                    }
                }
                continue;
            }
            if self.eat_kw("const") {
                if let Tok::Ident(cname) = self.next() {
                    if self.eat(&Tok::Colon) {
                        if let Some(ty) = self.parse_ty_opt() {
                            self.state.const_tys.insert(cname, ty);
                        }
                    }
                }
                continue;
            }
            if self.eat_kw("fn") {
                if let Tok::Ident(fname) = self.next() {
                    if matches!(self.peek(), Tok::Lt) {
                        let tps = self.parse_type_params_list();
                        let (params, rty) = self.parse_fn_param_names_and_types(None);
                        if let Some(body_start) = self.skip_to_fn_body_brace() {
                            if !self.state.verified_templates.contains_key(&fname) {
                                self.state.unproven_generic_fns.insert(
                                    fname,
                                    UnprovenGenericFn {
                                        type_params: tps,
                                        params,
                                        ret_ty: rty,
                                        body_start,
                                    },
                                );
                            }
                            self.skip_balanced_braces();
                            if self.eat_kw("proof") {
                                self.skip_balanced_braces();
                            }
                        }
                        continue;
                    }
                    let (ptys, rty) = self.parse_fn_sig_types(None);
                    self.state.fn_sigs.entry(fname).or_insert((ptys, rty));
                    if !is_item_start(&self.toks, self.i) {
                        self.skip_item_body();
                    }
                }
                continue;
            }
            if self.eat_kw("impl") {
                let impl_tps = self.parse_type_params_list();
                let ty_name = if let Tok::Ident(s) = self.peek().clone() {
                    self.next();
                    s
                } else {
                    continue;
                };
                let mut impl_args = Vec::new();
                if self.eat(&Tok::Lt) {
                    if !self.eat_gt() {
                        loop {
                            if let Some(a) = self.parse_ty_opt() {
                                impl_args.push(a);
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
                let self_ty = if impl_args.is_empty() {
                    RawTy::Named(ty_name.clone())
                } else {
                    RawTy::Generic { name: ty_name.clone(), args: impl_args }
                };
                if self.eat(&Tok::LBrace) {
                    while !matches!(self.peek(), Tok::RBrace | Tok::Eof) {
                        if self.eat_kw("pub") {
                            continue;
                        }
                        if self.eat_kw("fn") {
                            if let Tok::Ident(mn) = self.next() {
                                let fn_tps = self.parse_type_params_list();
                                let (params, rty) = self.parse_fn_param_names_and_types(Some(&self_ty));
                                if impl_tps.is_empty() && fn_tps.is_empty() {
                                    let ptys: Vec<RawTy> = params.into_iter().map(|(_, t)| t).collect();
                                    self.state
                                        .method_sigs
                                        .entry((ty_name.clone(), mn))
                                        .or_insert((ptys, rty));
                                    self.skip_item_body();
                                } else if let Some(body_start) = self.skip_to_fn_body_brace() {
                                    self.state.generic_methods.insert(
                                        (ty_name.clone(), mn),
                                        UnprovenGenericMethod {
                                            impl_tparams: impl_tps.clone(),
                                            fn_tparams: fn_tps,
                                            params,
                                            ret_ty: rty,
                                            body_start,
                                        },
                                    );
                                    self.skip_balanced_braces();
                                    if self.eat_kw("proof") {
                                        self.skip_balanced_braces();
                                    }
                                }
                            }
                            continue;
                        }
                        if matches!(self.peek(), Tok::LBrace) {
                            self.skip_balanced_braces();
                            continue;
                        }
                        self.next();
                    }
                    let _ = self.eat(&Tok::RBrace);
                }
                continue;
            }
            if matches!(self.peek(), Tok::LBrace) {
                self.skip_balanced_braces();
                continue;
            }
            self.next();
        }
    }

    fn parse_fn_sig_types(&mut self, impl_ty: Option<&str>) -> (Vec<RawTy>, RawTy) {
        let mut ptys = Vec::new();
        if self.eat(&Tok::LParen) {
            while !matches!(self.peek(), Tok::RParen | Tok::Eof) {
                let _ = self.eat_kw("inout") || self.eat_kw("move");
                if let Tok::Ident(pn) = self.next() {
                    if pn == "self" && !matches!(self.peek(), Tok::Colon) {
                        if let Some(st) = impl_ty {
                            ptys.push(RawTy::Named(st.to_string()));
                        }
                    } else if self.eat(&Tok::Colon) {
                        if let Some(t) = self.parse_ty_opt() {
                            ptys.push(t);
                        }
                    }
                }
                if !self.eat(&Tok::Comma) {
                    break;
                }
            }
            let _ = self.eat(&Tok::RParen);
        }
        let rty = if self.eat(&Tok::Arrow) {
            self.parse_ty_opt().unwrap_or(RawTy::Void)
        } else {
            RawTy::Void
        };
        (ptys, rty)
    }

    fn skip_balanced_braces(&mut self) {
        if !self.eat(&Tok::LBrace) {
            return;
        }
        let mut d = 1usize;
        while d > 0 && !matches!(self.peek(), Tok::Eof) {
            match self.next() {
                Tok::LBrace => d += 1,
                Tok::RBrace => d -= 1,
                _ => {}
            }
        }
    }

    fn skip_spec_without_body(&mut self) -> bool {
        if !matches!(self.peek(), Tok::Ident(w) if w == "spec") {
            return false;
        }
        match end_of_spec_without_body(&self.toks, self.i + 1) {
            Some(end) => {
                self.i = end;
                true
            }
            None => false,
        }
    }

    /// Goes to the end of an item. One without a body (`extern fn`) ends where the next one starts.
    fn skip_item_body(&mut self) {
        let start = self.i;
        while !matches!(self.peek(), Tok::Eof) {
            if self.eat_kw("with") && matches!(self.peek(), Tok::LBrace) {
                self.skip_balanced_braces();
                continue;
            }
            if matches!(self.peek(), Tok::LBrace) {
                self.skip_balanced_braces();
                break;
            }
            if self.eat(&Tok::Semi) || self.i > start && is_item_start(&self.toks, self.i) {
                break;
            }
            self.next();
        }
        if self.eat_kw("proof") {
            self.skip_balanced_braces();
        }
    }

    fn scan_fn_item(&mut self, impl_ty: Option<&str>) -> Result<(), String> {
        let Tok::Ident(_fname) = self.next() else {
            return Ok(());
        };
        // Skip generic fn templates (their instantiations are scanned via AST worklist!).
        if matches!(self.peek(), Tok::Lt) {
            self.skip_item_body();
            return Ok(());
        }
        let mut env: BTreeMap<String, RawTy> = BTreeMap::new();
        if self.eat(&Tok::LParen) {
            while !matches!(self.peek(), Tok::RParen | Tok::Eof) {
                let _ = self.eat_kw("inout") || self.eat_kw("move");
                if let Tok::Ident(pn) = self.next() {
                    if pn == "self" && !matches!(self.peek(), Tok::Colon) {
                        if let Some(st) = impl_ty {
                            env.insert("self".to_string(), RawTy::Named(st.to_string()));
                        }
                    } else if self.eat(&Tok::Colon) {
                        if let Some(t) = self.parse_ty_opt() {
                            env.insert(pn, t);
                        }
                    }
                }
                if !self.eat(&Tok::Comma) {
                    break;
                }
            }
            let _ = self.eat(&Tok::RParen);
        }
        let ret_ty = if self.eat(&Tok::Arrow) {
            self.parse_ty_opt().unwrap_or(RawTy::Void)
        } else {
            RawTy::Void
        };
        if !matches!(ret_ty, RawTy::Void) {
            env.insert("__ret__".to_string(), ret_ty.clone());
        }
        // Skip `with { ... }`, `requires ...`, `ensures ...`, `decreases ...` until body `{`
        while !matches!(self.peek(), Tok::LBrace | Tok::Eof) {
            if self.eat_kw("with") && matches!(self.peek(), Tok::LBrace) {
                self.skip_balanced_braces();
                continue;
            }
            // An `extern fn` has no body: what follows is the next item, with calls of its own.
            if self.eat(&Tok::Semi) || is_item_start(&self.toks, self.i) {
                return Ok(());
            }
            self.next();
        }
        let ret_exp = if matches!(ret_ty, RawTy::Void) { None } else { Some(ret_ty) };
        if matches!(self.peek(), Tok::LBrace) {
            self.scan_block(&mut env, ret_exp.as_ref())?;
        }
        if self.eat_kw("proof") {
            self.skip_balanced_braces();
        }
        Ok(())
    }
}
