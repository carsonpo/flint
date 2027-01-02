use crate::ast::*;
use crate::lexer::{lex_with_offset, Token, TokenKind};
use flint_core::{Applicability, Diag, Span};

pub fn parse(src: &str) -> Result<Program, Diag> {
    parse_with_offset(src, 0)
}

pub fn parse_with_offset(src: &str, base_offset: usize) -> Result<Program, Diag> {
    let tokens = lex_with_offset(src, base_offset)?;
    let mut p = Parser { tokens, pos: 0, in_proven_fn: false };
    p.parse_program()
}

struct WithClause {
    effects: Vec<String>,
    effect_spans: Vec<Span>,
    with_span: Option<Span>,
    with_effects_end: Option<usize>,
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    in_proven_fn: bool,
}

impl Parser {
    fn block_followed_by_proof(&self) -> bool {
        if *self.peek_kind() != TokenKind::LBrace {
            return false;
        }
        let mut depth = 0usize;
        let mut i = self.pos;
        while i < self.tokens.len() {
            match &self.tokens[i].kind {
                TokenKind::LBrace => depth += 1,
                TokenKind::RBrace => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return self.tokens.get(i + 1).is_some_and(|t| t.kind == TokenKind::Proof);
                    }
                }
                TokenKind::Eof => return false,
                _ => {}
            }
            i += 1;
        }
        false
    }

    fn is_contextual_exists_quantifier(&self) -> bool {
        matches!(self.peek_kind(), TokenKind::Ident(s) if s == "exists")
            && matches!(self.peek_at(1), Some(TokenKind::Ident(_)))
            && matches!(self.peek_at(2), Some(TokenKind::In))
    }

    fn is_contextual_witness_stmt(&self) -> bool {
        if !self.in_proven_fn {
            return false;
        }
        if !matches!(self.peek_kind(), TokenKind::Ident(s) if s == "witness") {
            return false;
        }
        !matches!(
            self.peek_at(1),
            None | Some(
                TokenKind::Eq
                    | TokenKind::LParen
                    | TokenKind::Dot
                    | TokenKind::LBracket
                    | TokenKind::ColonColon
                    | TokenKind::Semi
                    | TokenKind::RBrace
                    | TokenKind::RParen
                    | TokenKind::Comma
                    | TokenKind::Plus
                    | TokenKind::Star
                    | TokenKind::Slash
                    | TokenKind::Percent
                    | TokenKind::EqEq
                    | TokenKind::BangEq
                    | TokenKind::Lt
                    | TokenKind::Le
                    | TokenKind::Gt
                    | TokenKind::Ge
                    | TokenKind::AndAnd
                    | TokenKind::OrOr
                    | TokenKind::Amp
                    | TokenKind::Pipe
                    | TokenKind::Caret
                    | TokenKind::Shl
                    | TokenKind::Shr
                    | TokenKind::FatArrow
                    | TokenKind::Question
                    | TokenKind::As
                    | TokenKind::Eof
            )
        )
    }
    fn peek(&self) -> &Token {
        &self.tokens[self.pos.min(self.tokens.len() - 1)]
    }

    fn peek_kind(&self) -> &TokenKind {
        &self.peek().kind
    }

    fn peek_at(&self, offset: usize) -> Option<&TokenKind> {
        self.tokens.get(self.pos + offset).map(|t| &t.kind)
    }

    fn advance(&mut self) -> Token {
        let tok = self.peek().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn eat(&mut self, kind: &TokenKind) -> bool {
        if self.peek_kind() == kind {
            self.advance();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, kind: &TokenKind, what: &str) -> Result<Token, Diag> {
        if self.peek_kind() == kind {
            Ok(self.advance())
        } else {
            Err(Diag::error(
                "F101",
                self.peek().span,
                format!("expected {what}, found {}", self.peek_kind().display()),
            ))
        }
    }

    fn expect_closing(
        &mut self,
        kind: &TokenKind,
        what: &str,
        open_span: Span,
        open_name: &str,
    ) -> Result<Token, Diag> {
        if self.peek_kind() == kind {
            Ok(self.advance())
        } else {
            Err(Diag::error(
                "F101",
                self.peek().span,
                format!("expected {what}, found {}", self.peek_kind().display()),
            )
            .with_primary_label(format!("expected {what} here"))
            .with_secondary_label(open_span, format!("unclosed {open_name} opened here"))
            .with_help(format!("add a matching {what}")))
        }
    }

    fn expect_ident(&mut self, what: &str) -> Result<(String, Span), Diag> {
        let tok = self.peek().clone();
        if let TokenKind::Ident(s) = tok.kind {
            self.advance();
            Ok((s, tok.span))
        } else {
            Err(not_a_name(what, &tok))
        }
    }

    fn expect_member_ident(&mut self, what: &str) -> Result<(String, Span), Diag> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Ident(s) => {
                self.advance();
                Ok((s, tok.span))
            }
            TokenKind::Spawn => {
                self.advance();
                Ok(("spawn".to_string(), tok.span))
            }
            _ => Err(not_a_name(what, &tok)),
        }
    }

    /// Consume a closing `>` in a type argument / parameter list, splitting `>>` (`TokenKind::Shr`)
    /// into two `>` tokens so nested generics like `Option<Box<Expr>>` parse seamlessly.
    fn expect_gt_in_type(&mut self, open_span: Span) -> Result<Span, Diag> {
        if *self.peek_kind() == TokenKind::Gt {
            return Ok(self.advance().span);
        }
        if *self.peek_kind() == TokenKind::Shr {
            let sp = self.peek().span;
            let mid = (sp.start + 1).min(sp.end);
            let first_sp = Span::new(sp.start, mid);
            let second_sp = Span::new(mid, sp.end);
            self.tokens[self.pos] = Token {
                kind: TokenKind::Gt,
                span: first_sp,
                newline_before: self.tokens[self.pos].newline_before,
            };
            self.tokens.insert(
                self.pos + 1,
                Token {
                    kind: TokenKind::Gt,
                    span: second_sp,
                    newline_before: false,
                },
            );
            self.pos += 1;
            return Ok(first_sp);
        }
        Err(Diag::error(
            "F101",
            self.peek().span,
            format!("expected `>`, found {}", self.peek_kind().display()),
        )
        .with_primary_label("expected `>` here")
        .with_secondary_label(open_span, "unclosed `<` opened here"))
    }

    fn parse_type_params(&mut self) -> Result<Vec<String>, Diag> {
        if !self.eat(&TokenKind::Lt) {
            return Ok(Vec::new());
        }
        let open = self.tokens[self.pos - 1].span;
        let mut params = Vec::new();
        while !matches!(self.peek_kind(), TokenKind::Gt | TokenKind::Shr | TokenKind::Eof) {
            let (tp, _) = self.expect_ident("type parameter")?;
            params.push(tp);
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect_gt_in_type(open)?;
        Ok(params)
    }

    fn parse_type_args(&mut self) -> Result<(Vec<TypeExpr>, Span), Diag> {
        let open = self.expect(&TokenKind::Lt, "`<`")?.span;
        let mut args = Vec::new();
        while !matches!(self.peek_kind(), TokenKind::Gt | TokenKind::Shr | TokenKind::Eof) {
            args.push(self.parse_type()?);
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        let close = self.expect_gt_in_type(open)?;
        Ok((args, open.merge(close)))
    }

    fn parse_one_attr(&mut self) -> Result<Attr, Diag> {
        let start = self.advance().span;
        let (name, mut end) = self.expect_ident("attribute name")?;
        let mut args = Vec::new();
        if self.eat(&TokenKind::LParen) {
            while *self.peek_kind() != TokenKind::RParen {
                let tok = self.advance();
                match tok.kind {
                    TokenKind::Str(s) => args.push(s),
                    TokenKind::Ident(s) => {
                        if self.eat(&TokenKind::Eq) {
                            let val_tok = self.advance();
                            match val_tok.kind {
                                TokenKind::Str(v) => args.push(format!("{s}={v}")),
                                TokenKind::Ident(v) => args.push(format!("{s}={v}")),
                                _ => {
                                    return Err(Diag::error(
                                        "F101",
                                        val_tok.span,
                                        "expected string or identifier after `=` in attribute",
                                    ));
                                }
                            }
                        } else if s == "not" && self.eat(&TokenKind::LParen) {
                            let (inner, _) = self.expect_ident("cfg flag name")?;
                            self.expect(&TokenKind::RParen, "`)`")?;
                            args.push(format!("!{inner}"));
                        } else {
                            args.push(s);
                        }
                    }
                    _ => {
                        return Err(Diag::error(
                            "F101",
                            tok.span,
                            "expected string or identifier in attribute",
                        ));
                    }
                }
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            end = self.expect(&TokenKind::RParen, "`)`")?.span;
        }
        Ok(Attr { name, args, span: start.merge(end) })
    }

    fn parse_attrs(&mut self) -> Result<Vec<Attr>, Diag> {
        let mut attrs = Vec::new();
        while *self.peek_kind() == TokenKind::At {
            attrs.push(self.parse_one_attr()?);
        }
        Ok(attrs)
    }

    fn parse_link_specs(attr: &Attr) -> Result<Vec<(LinkKind, String)>, Diag> {
        if attr.args.is_empty() {
            return Err(Diag::error(
                "F101",
                attr.span,
                "expected `@link(framework = \"...\")` or `@link(lib = \"...\")`",
            ));
        }
        let mut out = Vec::with_capacity(attr.args.len());
        for arg in &attr.args {
            if let Some((k, v)) = arg.split_once('=') {
                let kind = match k {
                    "framework" => LinkKind::Framework,
                    "lib" => LinkKind::Lib,
                    _ => {
                        return Err(Diag::error(
                            "F101",
                            attr.span,
                            format!("unknown `@link` key `{k}`; expected `framework` or `lib`"),
                        ));
                    }
                };
                if v.is_empty() {
                    return Err(Diag::error(
                        "F101",
                        attr.span,
                        "`@link` library or framework name cannot be empty",
                    ));
                }
                out.push((kind, v.to_string()));
            } else {
                if arg.is_empty() {
                    return Err(Diag::error(
                        "F101",
                        attr.span,
                        "`@link` library name cannot be empty",
                    ));
                }
                out.push((LinkKind::Lib, arg.clone()));
            }
        }
        Ok(out)
    }

    fn parse_program(&mut self) -> Result<Program, Diag> {
        let mut items = Vec::new();
        while *self.peek_kind() != TokenKind::Eof {
            while self.eat(&TokenKind::Semi) {}
            if *self.peek_kind() == TokenKind::Eof {
                break;
            }
            let mut attrs: Vec<Attr> = Vec::new();
            let mut link_lib: Option<String> = None;
            let mut emitted_standalone_link = false;
            while *self.peek_kind() == TokenKind::At {
                let a = self.parse_one_attr()?;
                if a.name == "link" {
                    let specs = Self::parse_link_specs(&a)?;
                    if let [(LinkKind::Lib, lib)] = specs.as_slice() {
                        // `@cfg(windows) @link(lib = "...")` in front of an `extern fn` names the
                        // DLL of that function, and `@cfg` stays with the function.
                        if Self::is_windows_only(&attrs) && self.extern_fn_follows() {
                            link_lib = Some(lib.clone());
                            continue;
                        }
                        if attrs.iter().any(|x| x.name != "cfg") {
                            link_lib = Some(lib.clone());
                        }
                    }
                    let link_cfg_attrs: Vec<Attr> =
                        attrs.iter().filter(|x| x.name == "cfg").cloned().collect();
                    for (kind, name) in specs {
                        items.push(Item::Link(LinkDecl {
                            attrs: link_cfg_attrs.clone(),
                            kind,
                            name,
                            span: a.span,
                        }));
                    }
                    self.eat(&TokenKind::Semi);
                    if attrs.iter().all(|x| x.name == "cfg") {
                        attrs.clear();
                        emitted_standalone_link = true;
                        break;
                    }
                } else {
                    attrs.push(a);
                }
            }
            if emitted_standalone_link {
                continue;
            }
            let is_pub = self.eat(&TokenKind::Pub);
            match self.peek_kind() {
                TokenKind::Use => {
                    let start = self.advance().span;
                    let tok = self.advance();
                    let path = match tok.kind {
                        TokenKind::Str(s) => s,
                        _ => {
                            return Err(Diag::error(
                                "F101",
                                tok.span,
                                "expected module path string after `use`",
                            ));
                        }
                    };
                    let mut end = tok.span;
                    let alias = if self.eat(&TokenKind::As) {
                        let (a, aspan) = self.expect_ident("module alias")?;
                        end = aspan;
                        Some(a)
                    } else {
                        None
                    };
                    self.eat(&TokenKind::Semi);
                    items.push(Item::Use { attrs, path, alias, span: start.merge(end) });
                }
                TokenKind::Ident(_) if self.at_opaque_spec() => {
                    items.push(Item::Fn(self.parse_fn(attrs, is_pub, None)?))
                }
                TokenKind::Spec | TokenKind::Fn => {
                    items.push(Item::Fn(self.parse_fn(attrs, is_pub, None)?))
                }
                TokenKind::Theorem | TokenKind::Lemma => {
                    items.push(Item::Theorem(self.parse_theorem()?))
                }
                TokenKind::Extern => items.push(self.parse_extern_item(attrs, is_pub, link_lib)?),
                TokenKind::Linear | TokenKind::Struct => {
                    items.push(Item::Struct(self.parse_struct(attrs, is_pub)?))
                }
                TokenKind::Enum => items.push(Item::Enum(self.parse_enum(attrs, is_pub)?)),
                TokenKind::Impl => items.push(Item::Impl(self.parse_impl(attrs)?)),
                TokenKind::Const => items.push(Item::Const(self.parse_const(attrs, is_pub)?)),
                TokenKind::Test => items.push(Item::Test(self.parse_test(attrs)?)),
                TokenKind::Ident(kw) if matches!(kw.as_str(), "func" | "function" | "def") => {
                    let sp = self.peek().span;
                    return Err(Diag::error(
                        "F101",
                        sp,
                        format!("unexpected keyword `{kw}` at top level"),
                    )
                    .with_help("Flint uses `fn` to declare functions")
                    .with_fix("replace with `fn`", sp, "fn"));
                }
                _ => {
                    return Err(Diag::error(
                        "F101",
                        self.peek().span,
                        format!(
                            "expected `fn`, `spec fn`, `extern fn`, `struct`, `enum`, `impl`, `const`, or `test`, found {}",
                            self.peek_kind().display()
                        ),
                    ));
                }
            }
        }
        Ok(Program { items })
    }

    fn parse_struct(&mut self, attrs: Vec<Attr>, is_pub: bool) -> Result<StructDecl, Diag> {
        let start = self.peek().span;
        let is_linear = self.eat(&TokenKind::Linear);
        self.expect(&TokenKind::Struct, "`struct`")?;
        let (name, name_span) = self.expect_ident("struct name")?;
        let type_params = self.parse_type_params()?;
        let open = self.expect(&TokenKind::LBrace, "`{`")?.span;
        let mut fields = Vec::new();
        while *self.peek_kind() != TokenKind::RBrace && *self.peek_kind() != TokenKind::Eof {
            let _fpub = self.eat(&TokenKind::Pub);
            let (fname, fstart) = self.expect_ident("field name")?;
            self.expect(&TokenKind::Colon, "`:`")?;
            let fty = self.parse_type()?;
            let fend = self.tokens[self.pos.saturating_sub(1)].span;
            fields.push((fname, fty, fstart.merge(fend)));
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        let end = self.expect_closing(&TokenKind::RBrace, "`}`", open, "`{`")?.span;
        Ok(StructDecl {
            attrs,
            is_pub,
            is_linear,
            name,
            name_span,
            type_params,
            fields,
            span: start.merge(end),
        })
    }

    fn parse_enum(&mut self, attrs: Vec<Attr>, is_pub: bool) -> Result<EnumDecl, Diag> {
        let start = self.expect(&TokenKind::Enum, "`enum`")?.span;
        let (name, name_span) = self.expect_ident("enum name")?;
        let type_params = self.parse_type_params()?;
        let open = self.expect(&TokenKind::LBrace, "`{`")?.span;
        let mut variants = Vec::new();
        while *self.peek_kind() != TokenKind::RBrace && *self.peek_kind() != TokenKind::Eof {
            let (vname, vstart) = self.expect_ident("variant name")?;
            let (payloads, vend) = if self.eat(&TokenKind::LParen) {
                let p_open = self.tokens[self.pos - 1].span;
                let mut ptys = Vec::new();
                while *self.peek_kind() != TokenKind::RParen && *self.peek_kind() != TokenKind::Eof {
                    ptys.push(self.parse_type()?);
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                let end = self.expect_closing(&TokenKind::RParen, "`)`", p_open, "`(`")?.span;
                (ptys, end)
            } else {
                (Vec::new(), vstart)
            };
            variants.push(EnumVariant { name: vname, payloads, span: vstart.merge(vend) });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        let end = self.expect_closing(&TokenKind::RBrace, "`}`", open, "`{`")?.span;
        Ok(EnumDecl { attrs, is_pub, name, name_span, type_params, variants, span: start.merge(end) })
    }

    fn parse_impl(&mut self, attrs: Vec<Attr>) -> Result<ImplDecl, Diag> {
        let start = self.expect(&TokenKind::Impl, "`impl`")?.span;
        let type_params = self.parse_type_params()?;
        let (mut type_name, _) = self.expect_ident("type name after `impl`")?;
        while self.eat(&TokenKind::ColonColon) {
            let (seg, _) = self.expect_ident("qualified type name")?;
            type_name = format!("{type_name}::{seg}");
        }
        let type_args = if *self.peek_kind() == TokenKind::Lt {
            self.parse_type_args()?.0
        } else {
            Vec::new()
        };
        let self_ty = if type_args.is_empty() {
            TypeExpr::Named(type_name.clone())
        } else {
            TypeExpr::Generic { name: type_name.clone(), args: type_args.clone() }
        };
        self.expect(&TokenKind::LBrace, "`{`")?;
        let mut methods = Vec::new();
        while *self.peek_kind() != TokenKind::RBrace && *self.peek_kind() != TokenKind::Eof {
            while self.eat(&TokenKind::Semi) {}
            if *self.peek_kind() == TokenKind::RBrace {
                break;
            }
            let mattrs = self.parse_attrs()?;
            let mpub = self.eat(&TokenKind::Pub);
            methods.push(self.parse_fn(mattrs, mpub, Some(&self_ty))?);
        }
        let end = self.expect(&TokenKind::RBrace, "`}`")?.span;
        Ok(ImplDecl { attrs, type_params, type_name, type_args, methods, span: start.merge(end) })
    }

    fn parse_const(&mut self, attrs: Vec<Attr>, is_pub: bool) -> Result<ConstDecl, Diag> {
        let start = self.expect(&TokenKind::Const, "`const`")?.span;
        let (name, _) = self.expect_ident("constant name")?;
        self.expect(&TokenKind::Colon, "`:`")?;
        let ty = self.parse_type()?;
        self.expect(&TokenKind::Eq, "`=`")?;
        let value = self.parse_expr()?;
        let end = value.span;
        self.eat(&TokenKind::Semi);
        Ok(ConstDecl { attrs, is_pub, name, ty, value, span: start.merge(end) })
    }

    fn is_windows_only(attrs: &[Attr]) -> bool {
        attrs.iter().any(|a| a.name == "cfg" && a.args.iter().any(|c| c == "windows"))
    }

    /// Whether the next item is an `extern fn`, after attributes that say nothing about `@cfg` or
    /// `@link` (those start the next item).
    fn extern_fn_follows(&self) -> bool {
        let mut i = self.pos;
        let kind = |at: usize| self.tokens.get(at).map_or(&TokenKind::Eof, |t| &t.kind);
        while *kind(i) == TokenKind::At {
            if matches!(kind(i + 1), TokenKind::Ident(n) if n == "cfg" || n == "link") {
                return false;
            }
            i += 2;
            if *kind(i) == TokenKind::LParen {
                while !matches!(kind(i), TokenKind::RParen | TokenKind::Eof) {
                    i += 1;
                }
                i += 1;
            }
        }
        if *kind(i) == TokenKind::Pub {
            i += 1;
        }
        *kind(i) == TokenKind::Extern
    }

    fn parse_extern_item(
        &mut self,
        attrs: Vec<Attr>,
        is_pub: bool,
        link_lib: Option<String>,
    ) -> Result<Item, Diag> {
        let start = self.expect(&TokenKind::Extern, "`extern`")?.span;
        // Accept optional C ABI specifier: `extern "C" fn ...` or `extern fn ...`
        if let TokenKind::Str(_) = self.peek_kind() {
            self.advance();
        }
        self.expect(&TokenKind::Fn, "`fn`")?;
        let (name, name_span) = self.expect_ident("extern function name")?;
        let params = self.parse_params(None)?;
        let ret_ty = if self.eat(&TokenKind::Arrow) {
            let arrow_span = self.tokens[self.pos - 1].span;
            self.parse_return_type(arrow_span)?
        } else {
            TypeExpr::Named("void".to_string())
        };
        let sig_end_pos = self.tokens[self.pos.saturating_sub(1)].span.end;
        let wc = self.parse_with_clause()?;
        let sig_end = self.tokens[self.pos.saturating_sub(1)].span;

        // If followed by `{` or `requires`/`ensures`, this is a Flint C-ABI callback definition!
        if matches!(
            self.peek_kind(),
            TokenKind::LBrace | TokenKind::Requires | TokenKind::Ensures
        ) {
            let mut requires = Vec::new();
            let mut ensures = Vec::new();
            loop {
                if self.eat(&TokenKind::Requires) {
                    requires.push(self.parse_expr()?);
                } else if self.eat(&TokenKind::Ensures) {
                    ensures.push(self.parse_expr()?);
                } else {
                    break;
                }
            }
            let prev_proven = self.in_proven_fn;
            self.in_proven_fn = self.block_followed_by_proof();
            let body = self.parse_block();
            self.in_proven_fn = prev_proven;
            let body = body?;
            let mut end_span = body.span;
            let proof = if self.eat(&TokenKind::Proof) {
                let (steps, end) = self.parse_proof_block()?;
                end_span = end;
                Some(steps)
            } else {
                None
            };
            return Ok(Item::Fn(FnDecl {
                attrs,
                is_pub,
                is_spec: false,
                spec_mode: SpecMode::Open,
                is_extern_c: true,
                name,
                name_span,
                type_params: Vec::new(),
                sig_span: start.merge(sig_end),
                sig_end_pos,
                params,
                ret_ty,
                effects: wc.effects,
                effect_spans: wc.effect_spans,
                with_span: wc.with_span,
                with_effects_end: wc.with_effects_end,
                requires,
                ensures,
                decreases: None,
                body,
                proof,
                span: start.merge(end_span),
            }));
        }

        self.eat(&TokenKind::Semi);
        let end = self.tokens[self.pos.saturating_sub(1)].span;

        let mut import_module = "env".to_string();
        let mut import_name = name.clone();
        for a in &attrs {
            if a.name == "import" {
                if let Some(m) = a.args.first() {
                    import_module = m.clone();
                }
                if let Some(n) = a.args.get(1) {
                    import_name = n.clone();
                }
            } else if a.name == "link_name" {
                if let Some(n) = a.args.first() {
                    import_name = n.clone();
                }
            }
        }

        Ok(Item::ExternFn(ExternFnDecl {
            attrs,
            is_pub,
            import_module,
            import_name,
            link_lib,
            name,
            name_span,
            sig_span: start.merge(sig_end),
            params,
            ret_ty,
            effects: wc.effects,
            effect_spans: wc.effect_spans,
            span: start.merge(end),
        }))
    }

    fn parse_return_type(&mut self, arrow_span: Span) -> Result<TypeExpr, Diag> {
        if let TokenKind::Ident(s) = self.peek_kind() {
            if s == "void" {
                let void_span = self.peek().span;
                let full_span = arrow_span.merge(void_span);
                return Err(Diag::error(
                    "F101",
                    full_span,
                    "explicit `-> void` return type is not used in Flint",
                )
                .with_primary_label("omit `-> void`")
                .with_help("functions without a return value omit the `-> ...` return type")
                .with_fix("remove `-> void`", full_span, ""));
            }
        }
        self.parse_type()
    }

    fn parse_test(&mut self, attrs: Vec<Attr>) -> Result<TestDecl, Diag> {
        let start = self.expect(&TokenKind::Test, "`test`")?.span;
        let name_tok = self.advance();
        let name = match name_tok.kind {
            TokenKind::Str(s) => s,
            _ => return Err(Diag::error("F101", name_tok.span, "expected test name string")),
        };
        let body = self.parse_block()?;
        let span = start.merge(body.span);
        Ok(TestDecl { attrs, name, body, span })
    }

    fn parse_params(&mut self, self_type: Option<&TypeExpr>) -> Result<Vec<Param>, Diag> {
        let open = self.expect(&TokenKind::LParen, "`(`")?.span;
        let mut params = Vec::new();
        while *self.peek_kind() != TokenKind::RParen && *self.peek_kind() != TokenKind::Eof {
            let p_start = self.peek().span;
            let mode = if self.eat(&TokenKind::Inout) {
                ParamMode::Inout
            } else if self.eat(&TokenKind::Move) {
                ParamMode::Move
            } else {
                ParamMode::Borrow
            };
            let (pname, p_name_span) = self.expect_ident("parameter name")?;
            let ty = if let (true, Some(st), true) = (
                pname == "self",
                self_type,
                *self.peek_kind() != TokenKind::Colon,
            ) {
                st.clone()
            } else {
                self.expect(&TokenKind::Colon, "`:`")?;
                self.parse_type()?
            };
            let p_end = if self.pos > 0 {
                self.tokens[self.pos - 1].span
            } else {
                p_name_span
            };
            params.push(Param { mode, name: pname, ty, span: p_start.merge(p_end) });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect_closing(&TokenKind::RParen, "`)`", open, "`(`")?;
        Ok(params)
    }

    fn parse_with_clause(&mut self) -> Result<WithClause, Diag> {
        let mut effects = Vec::new();
        let mut effect_spans = Vec::new();
        if self.eat(&TokenKind::With) {
            let with_start = self.tokens[self.pos - 1].span;
            let open = self.expect(&TokenKind::LBrace, "`{`")?.span;
            let mut last_eff_end = open.end;
            while *self.peek_kind() != TokenKind::RBrace && *self.peek_kind() != TokenKind::Eof {
                let (eff, esp) = self.expect_ident("effect name")?;
                last_eff_end = esp.end;
                effects.push(eff);
                effect_spans.push(esp);
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            let close = self.expect_closing(&TokenKind::RBrace, "`}`", open, "`{`")?.span;
            return Ok(WithClause {
                effects,
                effect_spans,
                with_span: Some(with_start.merge(close)),
                with_effects_end: Some(last_eff_end),
            });
        }
        Ok(WithClause {
            effects,
            effect_spans,
            with_span: None,
            with_effects_end: None,
        })
    }

    fn parse_fn(
        &mut self,
        attrs: Vec<Attr>,
        is_pub: bool,
        self_type: Option<&TypeExpr>,
    ) -> Result<FnDecl, Diag> {
        let start = self.peek().span;
        let opaque = self.at_opaque_spec();
        if opaque {
            self.advance();
        }
        let is_spec = self.eat(&TokenKind::Spec);
        self.expect(&TokenKind::Fn, "`fn`")?;
        let (name, name_span) = self.expect_member_ident("function name")?;
        let type_params = self.parse_type_params()?;
        let params = self.parse_params(self_type)?;
        if *self.peek_kind() == TokenKind::Colon {
            let sp = self.peek().span;
            return Err(Diag::error(
                "F101",
                sp,
                "expected `->` before return type, found `:`",
            )
            .with_help("Flint uses `-> Type` for function return types")
            .with_fix("replace `:` with `->`", sp, "->"));
        }
        let ret_ty = if self.eat(&TokenKind::Arrow) {
            let arrow_span = self.tokens[self.pos - 1].span;
            self.parse_return_type(arrow_span)?
        } else {
            TypeExpr::Named("void".to_string())
        };
        let sig_end_pos = self.tokens[self.pos.saturating_sub(1)].span.end;
        let wc = self.parse_with_clause()?;
        let sig_end_tok = self.tokens[self.pos.saturating_sub(1)].span;
        let sig_span = start.merge(sig_end_tok);

        let mut requires = Vec::new();
        let mut ensures = Vec::new();
        let mut decreases: Option<Expr> = None;
        loop {
            if self.eat(&TokenKind::Requires) {
                requires.push(self.parse_expr()?);
            } else if self.eat(&TokenKind::Ensures) {
                ensures.push(self.parse_expr()?);
            } else if self.eat(&TokenKind::Decreases) {
                let dec_sp = self.tokens[self.pos - 1].span;
                let expr = self.parse_expr()?;
                if decreases.is_some() {
                    return Err(Diag::error(
                        "F101",
                        dec_sp.merge(expr.span),
                        "duplicate `decreases` clause on function declaration",
                    ));
                }
                decreases = Some(expr);
            } else {
                break;
            }
        }

        let no_body = is_spec && *self.peek_kind() != TokenKind::LBrace;
        let spec_mode = match (no_body, opaque) {
            (true, _) => SpecMode::NoBody,
            (false, true) => SpecMode::Opaque,
            (false, false) => SpecMode::Open,
        };
        if no_body {
            let why = if opaque {
                Some("an `opaque spec fn` needs a body: `reveal` shows it")
            } else if !requires.is_empty() || !ensures.is_empty() || decreases.is_some() {
                // Nothing proves such a condition, so it would be an axiom.
                Some("a `spec fn` with no body cannot have `requires`, `ensures` or `decreases`")
            } else if self_type.is_some() {
                Some("a `spec fn` with no body cannot be in an `impl`")
            } else {
                None
            };
            if let Some(why) = why {
                return Err(Diag::error("F101", sig_span, why)
                    .with_help("give the facts about it as the `requires` of a theorem"));
            }
        }
        let prev_proven = self.in_proven_fn;
        self.in_proven_fn = !no_body && self.block_followed_by_proof();
        let body = if no_body {
            self.eat(&TokenKind::Semi);
            Ok(Block { stmts: Vec::new(), tail: None, span: sig_span })
        } else {
            self.parse_block()
        };
        self.in_proven_fn = prev_proven;
        let body = body?;
        let mut end_span = body.span;

        let proof = if self.eat(&TokenKind::Proof) {
            let (steps, end) = self.parse_proof_block()?;
            end_span = end;
            Some(steps)
        } else {
            None
        };

        Ok(FnDecl {
            attrs,
            is_pub,
            is_spec,
            spec_mode,
            is_extern_c: false,
            name,
            name_span,
            type_params,
            sig_span,
            sig_end_pos,
            params,
            ret_ty,
            effects: wc.effects,
            effect_spans: wc.effect_spans,
            with_span: wc.with_span,
            with_effects_end: wc.with_effects_end,
            requires,
            ensures,
            decreases,
            body,
            proof,
            span: start.merge(end_span),
        })
    }

    /// `opaque spec fn`. `opaque` is not a reserved word.
    fn at_opaque_spec(&self) -> bool {
        matches!(self.peek_kind(), TokenKind::Ident(w) if w == "opaque")
            && self.tokens.get(self.pos + 1).is_some_and(|t| t.kind == TokenKind::Spec)
    }

    /// `reveal f(..)`. `reveal` is not a reserved word.
    fn at_reveal(&self) -> bool {
        matches!(self.peek_kind(), TokenKind::Ident(w) if w == "reveal")
            && self.tokens.get(self.pos + 1).is_some_and(|t| matches!(t.kind, TokenKind::Ident(_)))
            && self.tokens.get(self.pos + 2).is_some_and(|t| {
                matches!(t.kind, TokenKind::LParen | TokenKind::ColonColon)
            })
    }

    /// `name`, or `alias::name` for an item of a file that has a name (`use ".." as alias`).
    fn expect_item_name(&mut self, what: &str) -> Result<String, Diag> {
        let (mut name, _) = self.expect_ident(what)?;
        if self.eat(&TokenKind::ColonColon) {
            name = format!("{name}::{}", self.expect_ident(what)?.0);
        }
        Ok(name)
    }

    fn parse_theorem(&mut self) -> Result<TheoremDecl, Diag> {
        let start = self.peek().span;
        let is_lemma = if self.eat(&TokenKind::Lemma) {
            true
        } else {
            self.expect(&TokenKind::Theorem, "`theorem` or `lemma`")?;
            false
        };
        let (name, name_span) = self.expect_ident("theorem name")?;
        let params = self.parse_params(None)?;
        let mut requires = Vec::new();
        let mut ensures = Vec::new();
        loop {
            if self.eat(&TokenKind::Requires) {
                requires.push(self.parse_expr()?);
            } else if self.eat(&TokenKind::Ensures) {
                ensures.push(self.parse_expr()?);
            } else {
                break;
            }
        }
        let (proof, end_span) = self.parse_proof_block()?;
        Ok(TheoremDecl {
            is_lemma,
            name,
            name_span,
            params,
            requires,
            ensures,
            proof,
            span: start.merge(end_span),
        })
    }

    fn parse_proof_block(&mut self) -> Result<(Vec<ProofStep>, Span), Diag> {
        self.expect(&TokenKind::LBrace, "`{`")?;
        let mut steps = Vec::new();
        while *self.peek_kind() != TokenKind::RBrace && *self.peek_kind() != TokenKind::Eof {
            while self.eat(&TokenKind::Semi) || self.eat(&TokenKind::Comma) {}
            if *self.peek_kind() == TokenKind::RBrace {
                break;
            }
            steps.push(self.parse_proof_step()?);
            while self.eat(&TokenKind::Semi) || self.eat(&TokenKind::Comma) {}
        }
        let end = self.expect(&TokenKind::RBrace, "`}`")?.span;
        Ok((steps, end))
    }

    fn parse_proof_step(&mut self) -> Result<ProofStep, Diag> {
        let tok = self.peek().clone();
        match &tok.kind {
            TokenKind::Assert => {
                let start = self.advance().span;
                let pred = self.parse_expr()?;
                let (witnesses, end_span) = self.parse_optional_by_witness(pred.span)?;
                let span = start.merge(end_span);
                Ok(ProofStep::Assert { pred, witnesses, span })
            }
            TokenKind::Ident(s) if s == "witness" => {
                let start = self.advance().span;
                let expr = self.parse_expr()?;
                let span = start.merge(expr.span);
                Ok(ProofStep::Witness { expr, span })
            }
            TokenKind::Ident(_) if self.at_reveal() => {
                let start = self.advance().span;
                let name = self.expect_item_name("spec function name")?;
                let (call_args, end) = self.parse_call_args()?;
                let args = call_args.into_iter().map(|a| a.expr).collect();
                let name = format!("{REVEAL_PREFIX}{name}");
                Ok(ProofStep::UseLemma { name, args, span: start.merge(end) })
            }
            TokenKind::UseLemma => {
                let start = self.advance().span;
                let name = self.expect_item_name("lemma name")?;
                let (call_args, end) = self.parse_call_args()?;
                let args = call_args.into_iter().map(|a| a.expr).collect();
                Ok(ProofStep::UseLemma { name, args, span: start.merge(end) })
            }
            TokenKind::ByCases => {
                let start = self.advance().span;
                let cond = self.parse_expr()?;
                let mut end = cond.span;
                let (then_steps, else_steps) = if *self.peek_kind() == TokenKind::LBrace {
                    let (ts, te) = self.parse_proof_block()?;
                    end = te;
                    let es = if self.eat(&TokenKind::Else) {
                        let (e_steps, ee) = self.parse_proof_block()?;
                        end = ee;
                        Some(e_steps)
                    } else {
                        None
                    };
                    (ts, es)
                } else {
                    (Vec::new(), None)
                };
                Ok(ProofStep::ByCases {
                    cond,
                    then_steps,
                    else_steps,
                    span: start.merge(end),
                })
            }
            TokenKind::Sorry => {
                let sp = self.advance().span;
                Ok(ProofStep::Sorry(sp))
            }
            TokenKind::Ident(s) if s == "intro" => {
                let start = self.advance().span;
                let (var, vspan) = self.expect_ident("introduced variable name")?;
                Ok(ProofStep::Intro { var, span: start.merge(vspan) })
            }
            TokenKind::Ident(s) if s == "induction" => {
                let start = self.advance().span;
                let (var, _) = self.expect_ident("induction variable")?;
                let (base_steps, mut end) = self.parse_proof_block()?;
                let mut step_steps = Vec::new();
                if matches!(self.peek_kind(), TokenKind::Ident(k) if k == "step") {
                    self.advance();
                    let (ss, se) = self.parse_proof_block()?;
                    step_steps = ss;
                    end = se;
                }
                Ok(ProofStep::Induction {
                    var,
                    base_steps,
                    step_steps,
                    span: start.merge(end),
                })
            }
            TokenKind::Ident(_) => {
                let (t, sp) = self.expect_ident("proof tactic")?;
                Ok(ProofStep::Tactic(t, sp))
            }
            _ => Err(Diag::error(
                "F101",
                tok.span,
                format!("expected proof step (`omega`, `simp`, `assert`, `use_lemma`, `by_cases`, `induction`, `sorry`), found `{:?}`", tok.kind),
            )),
        }
    }

    fn parse_type(&mut self) -> Result<TypeExpr, Diag> {
        if matches!(self.peek_kind(), TokenKind::Extern | TokenKind::Fn) {
            let is_extern_c = self.eat(&TokenKind::Extern);
            if is_extern_c {
                if let TokenKind::Str(_) = self.peek_kind() {
                    self.advance();
                }
            }
            self.expect(&TokenKind::Fn, "`fn`")?;
            let open = self.expect(&TokenKind::LParen, "`(`")?.span;
            let mut params = Vec::new();
            while *self.peek_kind() != TokenKind::RParen && *self.peek_kind() != TokenKind::Eof {
                // Accept optional parameter name `name: Type` or bare `Type`
                if matches!(self.peek_kind(), TokenKind::Ident(_))
                    && matches!(self.peek_at(1), Some(TokenKind::Colon))
                {
                    self.advance();
                    self.advance();
                }
                params.push(self.parse_type()?);
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect_closing(&TokenKind::RParen, "`)`", open, "`(`")?;
            let ret = if self.eat(&TokenKind::Arrow) {
                let arrow_span = self.tokens[self.pos - 1].span;
                self.parse_return_type(arrow_span)?
            } else {
                TypeExpr::Named("void".to_string())
            };
            return Ok(TypeExpr::FnPtr {
                params,
                ret: Box::new(ret),
                is_extern_c,
            });
        }

        if *self.peek_kind() == TokenKind::Amp {
            let amp_span = self.peek().span;
            let is_mut = matches!(self.peek_at(1), Some(TokenKind::Mut));
            let is_slice = matches!(self.peek_at(1), Some(TokenKind::LBracket));
            let mut d = Diag::error(
                "F101",
                amp_span,
                "Flint does not use `&` reference types",
            )
            .with_primary_label("reference sigil `&` is not valid in Flint");
            if is_slice {
                d = d.with_help("use `Slice<T>` (e.g. `Slice<u8>`) instead of `&[T]`");
            } else if is_mut {
                d = d.with_help("Flint uses Mutable Value Semantics: write `inout name: T` on the parameter instead of `&mut T`");
            } else {
                d = d.with_help("Flint parameters are borrowed by default — write `T` directly (or `inout name: T` for mutation)");
            }
            return Err(d);
        }

        if self.eat(&TokenKind::LBracket) {
            let open = self.tokens[self.pos - 1].span;
            // Friendly error for Rust-style `[T; N]` array syntax!
            if matches!(self.peek_kind(), TokenKind::Ident(_))
                && matches!(self.peek_at(1), Some(TokenKind::Semi))
            {
                let (elem_name, _) = self.expect_ident("element type")?;
                self.advance(); // `;`
                if let TokenKind::Int(n) = self.peek_kind().clone() {
                    self.advance();
                    let close = if *self.peek_kind() == TokenKind::RBracket {
                        self.advance().span
                    } else {
                        self.tokens[self.pos - 1].span
                    };
                    let full = open.merge(close);
                    let repl = format!("[{n}]{elem_name}");
                    return Err(Diag::error(
                        "F101",
                        full,
                        format!("array type syntax in Flint is `[{n}]{elem_name}`, not `[{elem_name}; {n}]`"),
                    )
                    .with_primary_label("Flint puts the array length before the element type")
                    .with_fix(format!("replace with `{repl}`"), full, repl));
                }
            }
            let n_tok = self.advance();
            let n = match n_tok.kind {
                TokenKind::Int(v) => v as usize,
                _ => {
                    return Err(Diag::error(
                        "F101",
                        n_tok.span,
                        format!("expected array length integer, found {}", n_tok.kind.display()),
                    )
                    .with_help("Flint fixed-size arrays use `[N]T` (e.g. `[16]u64`)"));
                }
            };
            self.expect_closing(&TokenKind::RBracket, "`]`", open, "`[`")?;
            let elem = self.parse_type()?;
            return Ok(TypeExpr::Array(Box::new(elem), n));
        }

        let (mut name, name_span) = self.expect_ident("type name")?;
        if *self.peek_kind() == TokenKind::ColonColon {
            while self.eat(&TokenKind::ColonColon) {
                let (seg, _) = self.expect_ident("qualified type name")?;
                name = format!("{name}::{seg}");
            }
        } else {
            // Catch common C/C++/Rust/Python muscle-memory primitive type slips immediately with actionable fixes!
            let slip: Option<(&str, &str, Option<&str>)> = match name.as_str() {
                "int" => Some(("Flint has no `int` type; use `i64` (signed) or `usize` (index/unsigned)", "i64", Some("use `i64` (or `usize` for indices/lengths)"))),
                "int32_t" => Some(("Flint uses `i32` instead of `int32_t`", "i32", None)),
                "int16_t" => Some(("Flint uses `i16` instead of `int16_t`", "i16", None)),
                "uint16_t" => Some(("Flint uses `u16` instead of `uint16_t`", "u16", None)),
                "int8_t" => Some(("Flint uses `i8` instead of `int8_t`", "i8", None)),
                "int64_t" => Some(("Flint uses `i64` instead of `int64_t`", "i64", None)),
                "uint64_t" => Some(("Flint uses `u64` instead of `uint64_t`", "u64", None)),
                "uint32_t" => Some(("Flint uses `u32` instead of `uint32_t`", "u32", None)),
                "uint8_t" => Some(("Flint uses `u8` instead of `uint8_t`", "u8", None)),
                "size_t" => Some(("Flint uses `usize` instead of `size_t`", "usize", None)),
                "ptrdiff_t" | "ssize_t" => Some(("Flint uses `isize` instead of `ssize_t`/`ptrdiff_t`", "isize", None)),
                "float" => Some(("Flint uses `f32` instead of `float`", "f32", None)),
                "double" => Some(("Flint uses `f64` instead of `double`", "f64", None)),
                "string" | "String" => Some(("Flint uses `str` (or `Slice<u8>` / `Buf<u8>`) for strings", "str", None)),
                "char" => Some(("Flint uses `u8` for bytes instead of `char`", "u8", None)),
                _ => None,
            };
            if let Some((msg, repl, extra_help)) = slip {
                let mut d = Diag::error("F101", name_span, format!("unknown primitive type `{name}`"))
                    .with_primary_label(msg);
                if let Some(h) = extra_help {
                    d = d.with_help(h);
                }
                let app = if name == "int" {
                    Applicability::MaybeIncorrect
                } else {
                    Applicability::MachineApplicable
                };
                d = d.with_suggestion(format!("replace `{name}` with `{repl}`"), name_span, repl, app);
                return Err(d);
            }

            if name == "Vec" && *self.peek_kind() == TokenKind::Lt {
                return Err(Diag::error(
                    "F101",
                    name_span,
                    "Flint uses linear `Buf<T>` instead of `Vec<T>`",
                )
                .with_primary_label("use `Buf<T>` for growable heap buffers")
                .with_fix("replace `Vec` with `Buf`", name_span, "Buf"));
            }
        }
        if name == "Slice" && *self.peek_kind() == TokenKind::Lt {
            let open = self.advance().span;
            let inner = self.parse_type()?;
            self.expect_gt_in_type(open)?;
            return Ok(TypeExpr::Slice(Box::new(inner)));
        }
        if name == "Buf" && *self.peek_kind() == TokenKind::Lt {
            let open = self.advance().span;
            let inner = self.parse_type()?;
            self.expect_gt_in_type(open)?;
            return Ok(TypeExpr::Buf(Box::new(inner)));
        }
        if name == "Box" && *self.peek_kind() == TokenKind::Lt {
            let open = self.advance().span;
            let inner = self.parse_type()?;
            self.expect_gt_in_type(open)?;
            return Ok(TypeExpr::Box(Box::new(inner)));
        }
        if *self.peek_kind() == TokenKind::Lt {
            let (args, _) = self.parse_type_args()?;
            return Ok(TypeExpr::Generic { name, args });
        }

        if self.eat(&TokenKind::In) {
            let lo_tok = self.advance();
            let lo = match lo_tok.kind {
                TokenKind::Int(v) => u64::try_from(v).map_err(|_| {
                    Diag::error("F101", lo_tok.span, "range lower bound exceeds `u64::MAX`")
                })?,
                _ => return Err(Diag::error("F101", lo_tok.span, "expected range lower bound")),
            };
            let inclusive = if self.eat(&TokenKind::DotDotEq) {
                true
            } else {
                self.expect(&TokenKind::DotDot, "`..` or `..=`")?;
                false
            };
            let hi_tok = self.advance();
            let hi = match hi_tok.kind {
                TokenKind::Int(v) => u64::try_from(v).map_err(|_| {
                    Diag::error("F101", hi_tok.span, "range upper bound exceeds `u64::MAX`")
                })?,
                _ => return Err(Diag::error("F101", hi_tok.span, "expected range upper bound")),
            };
            return Ok(TypeExpr::Refined { base: name, lo, hi, inclusive });
        }

        Ok(TypeExpr::Named(name))
    }

    fn parse_block(&mut self) -> Result<Block, Diag> {
        let start = self.expect(&TokenKind::LBrace, "`{`")?.span;
        let mut stmts = Vec::new();
        let mut tail = None;

        while *self.peek_kind() != TokenKind::RBrace && *self.peek_kind() != TokenKind::Eof {
            while self.eat(&TokenKind::Semi) {}
            if *self.peek_kind() == TokenKind::RBrace {
                break;
            }
            match self.peek_kind() {
                TokenKind::Let => stmts.push(self.parse_let()?),
                TokenKind::Defer => stmts.push(self.parse_defer()?),
                TokenKind::Label(_) => {
                    let lbl_tok = self.advance();
                    let lbl = match lbl_tok.kind {
                        TokenKind::Label(s) => s,
                        _ => unreachable!(),
                    };
                    self.expect(&TokenKind::Colon, "`:` after loop label")?;
                    match self.peek_kind() {
                        TokenKind::While => {
                            stmts.push(self.parse_while(Some(lbl), Some(lbl_tok.span))?)
                        }
                        TokenKind::For => {
                            stmts.push(self.parse_for(Some(lbl), Some(lbl_tok.span))?)
                        }
                        _ => {
                            return Err(Diag::error(
                                "F101",
                                self.peek().span,
                                "expected `while` or `for` after loop label",
                            ));
                        }
                    }
                }
                TokenKind::While => stmts.push(self.parse_while(None, None)?),
                TokenKind::For => stmts.push(self.parse_for(None, None)?),
                TokenKind::If => {
                    let expr = self.parse_if_expr()?;
                    let had_semi = self.eat(&TokenKind::Semi);
                    let is_tail_if = !had_semi
                        && *self.peek_kind() == TokenKind::RBrace
                        && matches!(
                            &expr.kind,
                            ExprKind::If { else_blk: Some(_), .. }
                                | ExprKind::IfLet { else_blk: Some(_), .. }
                        );
                    if is_tail_if {
                        tail = Some(Box::new(expr));
                    } else {
                        match expr.kind {
                            ExprKind::If { cond, then_blk, else_blk } => {
                                stmts.push(Stmt::If {
                                    cond: *cond,
                                    then_blk,
                                    else_blk,
                                    span: expr.span,
                                });
                            }
                            ExprKind::IfLet { pat, scrutinee, then_blk, else_blk } => {
                                stmts.push(Stmt::IfLet {
                                    pat,
                                    scrutinee: *scrutinee,
                                    then_blk,
                                    else_blk,
                                    span: expr.span,
                                });
                            }
                            _ => unreachable!(),
                        }
                    }
                }
                TokenKind::Scope => stmts.push(self.parse_scope()?),
                TokenKind::Spawn => stmts.push(self.parse_spawn()?),
                TokenKind::Provide => stmts.push(self.parse_provide()?),
                TokenKind::Check => stmts.push(self.parse_check()?),
                TokenKind::Assert => stmts.push(self.parse_assert()?),
                TokenKind::Ident(_) if self.is_contextual_witness_stmt() => {
                    stmts.push(self.parse_witness()?)
                }
                TokenKind::UseLemma => stmts.push(self.parse_use_lemma()?),
                TokenKind::Ident(_) if self.at_reveal() => {
                    let start = self.advance().span;
                    let name = self.expect_item_name("spec function name")?;
                    let (call_args, end) = self.parse_call_args()?;
                    self.eat(&TokenKind::Semi);
                    let args = call_args.into_iter().map(|a| a.expr).collect();
                    let name = format!("{REVEAL_PREFIX}{name}");
                    stmts.push(Stmt::UseLemma { name, args, span: start.merge(end) });
                }
                TokenKind::Return => stmts.push(self.parse_return()?),
                TokenKind::Break => {
                    let start = self.advance().span;
                    let (label, end) = if let TokenKind::Label(lbl) = self.peek_kind().clone() {
                        let t = self.advance();
                        (Some(lbl), t.span)
                    } else {
                        (None, start)
                    };
                    self.eat(&TokenKind::Semi);
                    stmts.push(Stmt::Break(label, start.merge(end)));
                }
                TokenKind::Continue => {
                    let start = self.advance().span;
                    let (label, end) = if let TokenKind::Label(lbl) = self.peek_kind().clone() {
                        let t = self.advance();
                        (Some(lbl), t.span)
                    } else {
                        (None, start)
                    };
                    self.eat(&TokenKind::Semi);
                    stmts.push(Stmt::Continue(label, start.merge(end)));
                }
                _ => {
                    let save = self.pos;
                    if let Ok(lv) = self.try_parse_assign_lhs() {
                        let rhs = self.parse_expr()?;
                        let span = match &lv {
                            LValue::Var(_, s)
                            | LValue::Field { span: s, .. }
                            | LValue::Index { span: s, .. }
                            | LValue::FieldIndex { span: s, .. }
                            | LValue::Place(_, s) => s.merge(rhs.span),
                        };
                        stmts.push(Stmt::Assign { target: lv, value: rhs, span });
                    } else {
                        self.pos = save;
                        let expr = self.parse_expr()?;
                        let had_semi = self.eat(&TokenKind::Semi);
                        if !had_semi && *self.peek_kind() == TokenKind::RBrace {
                            tail = Some(Box::new(expr));
                        } else {
                            let span = expr.span;
                            stmts.push(Stmt::Expr { expr, span });
                        }
                    }
                }
            }
        }
        let end = self.expect_closing(&TokenKind::RBrace, "`}`", start, "`{`")?.span;
        Ok(Block { stmts, tail, span: start.merge(end) })
    }

    fn try_parse_assign_lhs(&mut self) -> Result<LValue, Diag> {
        let mut cur = if *self.peek_kind() == TokenKind::LParen
            && matches!(self.peek_at(1), Some(TokenKind::Star))
        {
            let lp = self.advance().span;
            self.advance(); // `*`
            let inner = self.parse_expr()?;
            let rp = self.expect(&TokenKind::RParen, "`)`")?.span;
            Expr {
                kind: ExprKind::Deref(Box::new(inner)),
                span: lp.merge(rp),
            }
        } else {
            let (name, span) = self.expect_ident("identifier")?;
            Expr { kind: ExprKind::Var(name), span }
        };

        loop {
            if self.eat(&TokenKind::Dot) {
                let (field, fspan) = self.expect_ident("field")?;
                // Method calls (`a.b.foo(...)`) are expressions, not lvalues.
                if *self.peek_kind() == TokenKind::LParen {
                    return Err(Diag::error("F101", fspan, "not an assignment target"));
                }
                let sp = cur.span.merge(fspan);
                cur = Expr {
                    kind: ExprKind::Field { base: Box::new(cur), field },
                    span: sp,
                };
            } else if self.eat(&TokenKind::LBracket) {
                let idx = self.parse_expr()?;
                let rb = self.expect(&TokenKind::RBracket, "`]`")?.span;
                let sp = cur.span.merge(rb);
                cur = Expr {
                    kind: ExprKind::Index { base: Box::new(cur), index: Box::new(idx) },
                    span: sp,
                };
            } else {
                break;
            }
        }

        if !self.eat(&TokenKind::Eq) {
            return Err(Diag::error("F101", cur.span, "not an assignment"));
        }

        let sp = cur.span;
        match cur.kind {
            ExprKind::Var(name) => Ok(LValue::Var(name, sp)),
            ExprKind::Field { base, field } if matches!(base.kind, ExprKind::Var(_)) => {
                let ExprKind::Var(bname) = base.kind else { unreachable!() };
                Ok(LValue::Field { base: bname, field, span: sp })
            }
            ExprKind::Index { base, index } if matches!(base.kind, ExprKind::Var(_)) => {
                let ExprKind::Var(bname) = base.kind else { unreachable!() };
                Ok(LValue::Index { base: bname, index, span: sp })
            }
            ExprKind::Index { base, index }
                if matches!(
                    &base.kind,
                    ExprKind::Field { base: inner, .. } if matches!(inner.kind, ExprKind::Var(_))
                ) =>
            {
                let ExprKind::Field { base: inner, field } = base.kind else { unreachable!() };
                let ExprKind::Var(bname) = inner.kind else { unreachable!() };
                Ok(LValue::FieldIndex { base: bname, field, index, span: sp })
            }
            _ => Ok(LValue::Place(Box::new(cur), sp)),
        }
    }

    fn parse_let(&mut self) -> Result<Stmt, Diag> {
        let start = self.expect(&TokenKind::Let, "`let`")?.span;
        let is_mut = self.eat(&TokenKind::Mut);
        let (name, _) = self.expect_ident("variable name")?;
        let ty = if *self.peek_kind() == TokenKind::Colon {
            let colon_sp = self.peek().span;
            if matches!(self.peek_at(1), Some(TokenKind::Eq)) {
                let eq_sp = self.tokens[self.pos + 1].span;
                let full = colon_sp.merge(eq_sp);
                return Err(Diag::error(
                    "F101",
                    full,
                    "unexpected `:=` in `let` binding",
                )
                .with_help("Flint uses `=` for variable initialization")
                .with_fix("replace `:=` with `=`", full, "="));
            }
            self.advance();
            Some(self.parse_type()?)
        } else {
            None
        };
        if *self.peek_kind() == TokenKind::EqEq {
            let sp = self.peek().span;
            return Err(Diag::error(
                "F101",
                sp,
                "expected `=` in `let` binding, found `==`",
            )
            .with_help("use single `=` to assign a value")
            .with_fix("replace `==` with `=`", sp, "="));
        }
        self.expect(&TokenKind::Eq, "`=`")?;
        let init = self.parse_expr()?;
        let span = start.merge(init.span);
        self.eat(&TokenKind::Semi);
        Ok(Stmt::Let { is_mut, name, ty, init, span })
    }

    fn parse_defer(&mut self) -> Result<Stmt, Diag> {
        let start = self.expect(&TokenKind::Defer, "`defer`")?.span;
        let body = if *self.peek_kind() == TokenKind::LBrace {
            self.parse_block()?
        } else {
            let expr = self.parse_expr()?;
            let sp = expr.span;
            self.eat(&TokenKind::Semi);
            Block { stmts: vec![Stmt::Expr { expr, span: sp }], tail: None, span: sp }
        };
        let span = start.merge(body.span);
        Ok(Stmt::Defer { body, span })
    }

    fn parse_while(&mut self, label: Option<String>, label_span: Option<Span>) -> Result<Stmt, Diag> {
        let wstart = self.expect(&TokenKind::While, "`while`")?.span;
        let start = label_span.unwrap_or(wstart);
        if self.eat(&TokenKind::Let) {
            let pat = self.parse_match_pat()?;
            self.expect(&TokenKind::Eq, "`=`")?;
            let scrutinee = self.parse_expr()?;
            let body = self.parse_block()?;
            let span = start.merge(body.span);
            return Ok(Stmt::WhileLet { label, pat, scrutinee, body, span });
        }
        let cond = self.parse_expr()?;
        let mut invariants = Vec::new();
        let mut decreases = None;
        loop {
            if self.eat(&TokenKind::Invariant) {
                invariants.push(self.parse_expr()?);
            } else if self.eat(&TokenKind::Decreases) {
                decreases = Some(self.parse_expr()?);
            } else {
                break;
            }
        }
        let body = self.parse_block()?;
        let span = start.merge(body.span);
        Ok(Stmt::While { label, cond, invariants, decreases, body, span })
    }

    fn parse_for(&mut self, label: Option<String>, label_span: Option<Span>) -> Result<Stmt, Diag> {
        let fstart = self.expect(&TokenKind::For, "`for`")?.span;
        let start = label_span.unwrap_or(fstart);
        let (var, _) = self.expect_ident("loop variable")?;
        self.expect(&TokenKind::In, "`in`")?;
        let lo = self.parse_expr()?;
        if *self.peek_kind() == TokenKind::DotDotEq {
            let sp = self.peek().span;
            return Err(Diag::error(
                "F101",
                sp,
                "`for` range loops use exclusive `..` (not `..=`)",
            )
            .with_help("use `for i in lo..hi` (exclusive upper bound), e.g. `0..xs.len`")
            .with_suggestion("replace `..=` with `..` (and adjust upper bound by +1 if needed)", sp, "..", Applicability::MaybeIncorrect));
        }
        self.expect(&TokenKind::DotDot, "`..`")?;
        let hi = self.parse_expr()?;
        let mut invariants = Vec::new();
        while self.eat(&TokenKind::Invariant) {
            invariants.push(self.parse_expr()?);
        }
        let body = self.parse_block()?;
        let span = start.merge(body.span);
        Ok(Stmt::ForRange { label, var, lo, hi, invariants, body, span })
    }

    fn parse_if_expr(&mut self) -> Result<Expr, Diag> {
        let start = self.expect(&TokenKind::If, "`if`")?.span;
        if self.eat(&TokenKind::Let) {
            let pat = self.parse_match_pat()?;
            self.expect(&TokenKind::Eq, "`=`")?;
            let scrutinee = self.parse_expr()?;
            let then_blk = self.parse_block()?;
            let else_blk = if self.eat(&TokenKind::Else) {
                if *self.peek_kind() == TokenKind::If {
                    let nested = self.parse_if_expr()?;
                    let s = nested.span;
                    Some(Block { stmts: Vec::new(), tail: Some(Box::new(nested)), span: s })
                } else {
                    Some(self.parse_block()?)
                }
            } else {
                None
            };
            let end = else_blk.as_ref().map(|b| b.span).unwrap_or(then_blk.span);
            return Ok(Expr {
                kind: ExprKind::IfLet {
                    pat,
                    scrutinee: Box::new(scrutinee),
                    then_blk,
                    else_blk,
                },
                span: start.merge(end),
            });
        }
        let cond = self.parse_expr()?;
        let then_blk = self.parse_block()?;
        let else_blk = if self.eat(&TokenKind::Else) {
            if *self.peek_kind() == TokenKind::If {
                let nested = self.parse_if_expr()?;
                let s = nested.span;
                Some(Block { stmts: Vec::new(), tail: Some(Box::new(nested)), span: s })
            } else {
                Some(self.parse_block()?)
            }
        } else {
            None
        };
        let end = else_blk.as_ref().map(|b| b.span).unwrap_or(then_blk.span);
        Ok(Expr {
            kind: ExprKind::If { cond: Box::new(cond), then_blk, else_blk },
            span: start.merge(end),
        })
    }

    fn parse_scope(&mut self) -> Result<Stmt, Diag> {
        let start = self.expect(&TokenKind::Scope, "`scope`")?.span;
        let body = self.parse_block()?;
        let span = start.merge(body.span);
        Ok(Stmt::Scope { body, span })
    }

    fn parse_spawn(&mut self) -> Result<Stmt, Diag> {
        let start = self.expect(&TokenKind::Spawn, "`spawn`")?.span;
        let body = self.parse_block()?;
        let span = start.merge(body.span);
        Ok(Stmt::Spawn { body, span })
    }

    fn parse_provide(&mut self) -> Result<Stmt, Diag> {
        let start = self.expect(&TokenKind::Provide, "`provide`")?.span;
        let open = self.expect(&TokenKind::LBrace, "`{`")?.span;
        let mut effects = Vec::new();
        let mut effect_spans = Vec::new();
        while *self.peek_kind() != TokenKind::RBrace && *self.peek_kind() != TokenKind::Eof {
            let (eff, esp) = self.expect_ident("effect name")?;
            if self.eat(&TokenKind::Eq) {
                let _ = self.parse_expr()?;
            }
            effects.push(eff);
            effect_spans.push(esp);
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect_closing(&TokenKind::RBrace, "`}`", open, "`{`")?;
        let body = self.parse_block()?;
        let span = start.merge(body.span);
        Ok(Stmt::Provide { effects, effect_spans, body, span })
    }

    fn parse_check(&mut self) -> Result<Stmt, Diag> {
        let start = self.expect(&TokenKind::Check, "`check`")?.span;
        let cond = self.parse_expr()?;
        let span = start.merge(cond.span);
        self.eat(&TokenKind::Semi);
        Ok(Stmt::Check { cond, span })
    }

    fn parse_optional_by_witness(&mut self, default_end: Span) -> Result<(Vec<Expr>, Span), Diag> {
        let has_by_witness = (matches!(self.peek_kind(), TokenKind::Ident(s) if s == "by")
            || *self.peek_kind() == TokenKind::With)
            && matches!(self.peek_at(1), Some(TokenKind::Ident(s)) if s == "witness");
        if !has_by_witness {
            return Ok((Vec::new(), default_end));
        }
        self.advance(); // `by` or `with`
        self.advance(); // `witness`
        let first = self.parse_expr()?;
        let mut end = first.span;
        let mut ws = vec![first];
        while self.eat(&TokenKind::Comma) {
            let next = self.parse_expr()?;
            end = next.span;
            ws.push(next);
        }
        Ok((ws, end))
    }

    fn parse_assert(&mut self) -> Result<Stmt, Diag> {
        let start = self.expect(&TokenKind::Assert, "`assert`")?.span;
        let pred = self.parse_expr()?;
        let (witnesses, end_span) = self.parse_optional_by_witness(pred.span)?;
        let span = start.merge(end_span);
        self.eat(&TokenKind::Semi);
        Ok(Stmt::Assert { pred, witnesses, span })
    }

    fn parse_witness(&mut self) -> Result<Stmt, Diag> {
        let start = self.advance().span;
        let first = self.parse_expr()?;
        let mut end = first.span;
        let mut exprs = vec![first];
        while self.eat(&TokenKind::Comma) {
            let next = self.parse_expr()?;
            end = next.span;
            exprs.push(next);
        }
        self.eat(&TokenKind::Semi);
        Ok(Stmt::Witness { exprs, span: start.merge(end) })
    }

    fn parse_use_lemma(&mut self) -> Result<Stmt, Diag> {
        let start = self.expect(&TokenKind::UseLemma, "`use_lemma`")?.span;
        let name = self.expect_item_name("lemma name")?;
        let (call_args, end) = self.parse_call_args()?;
        self.eat(&TokenKind::Semi);
        let args = call_args.into_iter().map(|a| a.expr).collect();
        Ok(Stmt::UseLemma { name, args, span: start.merge(end) })
    }

    fn parse_return(&mut self) -> Result<Stmt, Diag> {
        let start = self.expect(&TokenKind::Return, "`return`")?.span;
        if *self.peek_kind() == TokenKind::RBrace || *self.peek_kind() == TokenKind::Semi {
            self.eat(&TokenKind::Semi);
            return Ok(Stmt::Return { value: None, span: start });
        }
        let val = self.parse_expr()?;
        let span = start.merge(val.span);
        self.eat(&TokenKind::Semi);
        Ok(Stmt::Return { value: Some(val), span })
    }

    // ---- Pratt expression parser ----

    fn parse_expr(&mut self) -> Result<Expr, Diag> {
        self.parse_bin(1)
    }

    fn parse_bin(&mut self, min_prec: u8) -> Result<Expr, Diag> {
        let mut lhs = self.parse_unary()?;
        while let Some((op, prec)) = self.peek_binop() {
            if prec < min_prec {
                break;
            }
            let op_tok = self.advance();
            // Detect triple-character operator typos (`===`, `!==`, `&&&`, `|||`)!
            let slip = match (&op_tok.kind, self.peek_kind()) {
                (TokenKind::EqEq, TokenKind::Eq) if op_tok.span.end == self.peek().span.start => {
                    Some(("===", "==", "Flint uses `==` for equality (there is no `===` operator)"))
                }
                (TokenKind::BangEq, TokenKind::Eq) if op_tok.span.end == self.peek().span.start => {
                    Some(("!==", "!=", "Flint uses `!=` for inequality (there is no `!==` operator)"))
                }
                (TokenKind::AndAnd, TokenKind::Amp) if op_tok.span.end == self.peek().span.start => {
                    Some(("&&&", "&&", "use `&&` for logical AND or `&` for bitwise AND"))
                }
                (TokenKind::OrOr, TokenKind::Pipe) if op_tok.span.end == self.peek().span.start => {
                    Some(("|||", "||", "use `||` for logical OR or `|` for bitwise OR"))
                }
                _ => None,
            };
            if let Some((bad, good, help)) = slip {
                let bad_span = op_tok.span.merge(self.peek().span);
                return Err(Diag::error(
                    "F101",
                    bad_span,
                    format!("invalid operator `{bad}`"),
                )
                .with_primary_label(format!("expected `{good}`"))
                .with_help(help)
                .with_fix(format!("replace `{bad}` with `{good}`"), bad_span, good));
            }
            let next_min = if op == BinOp::Implies { prec } else { prec + 1 };
            let rhs = self.parse_bin(next_min)?;
            let span = lhs.span.merge(rhs.span);
            lhs = Expr {
                kind: ExprKind::Binary { op, lhs: Box::new(lhs), rhs: Box::new(rhs) },
                span,
            };
        }
        Ok(lhs)
    }

    /// A larger number binds tighter. The bitwise operators bind tighter than the comparisons, so
    /// `raw & 128 != 0` is `(raw & 128) != 0`. `flint-check-proof` has its own copy of this order.
    fn peek_binop(&self) -> Option<(BinOp, u8)> {
        match self.peek_kind() {
            TokenKind::FatArrow => Some((BinOp::Implies, 1)),
            TokenKind::OrOr => Some((BinOp::Or, 2)),
            TokenKind::AndAnd => Some((BinOp::And, 3)),
            TokenKind::Pipe => Some((BinOp::BitOr, 6)),
            TokenKind::Caret => Some((BinOp::BitXor, 7)),
            TokenKind::Amp => Some((BinOp::BitAnd, 8)),
            TokenKind::EqEq => Some((BinOp::Eq, 4)),
            TokenKind::BangEq => Some((BinOp::Ne, 4)),
            TokenKind::Lt => Some((BinOp::Lt, 5)),
            TokenKind::Le => Some((BinOp::Le, 5)),
            TokenKind::Gt => Some((BinOp::Gt, 5)),
            TokenKind::Ge => Some((BinOp::Ge, 5)),
            TokenKind::Shl => Some((BinOp::Shl, 9)),
            TokenKind::Shr => Some((BinOp::Shr, 9)),
            TokenKind::Plus => Some((BinOp::Add, 10)),
            TokenKind::Minus => Some((BinOp::Sub, 10)),
            TokenKind::Star => Some((BinOp::Mul, 11)),
            TokenKind::Slash => Some((BinOp::Div, 11)),
            TokenKind::Percent => Some((BinOp::Mod, 11)),
            _ => None,
        }
    }

    fn parse_unary(&mut self) -> Result<Expr, Diag> {
        if self.eat(&TokenKind::Bang) {
            let start = self.tokens[self.pos - 1].span;
            let inner = self.parse_unary()?;
            let span = start.merge(inner.span);
            return Ok(Expr { kind: ExprKind::Not(Box::new(inner)), span });
        }
        if self.eat(&TokenKind::Minus) {
            let start = self.tokens[self.pos - 1].span;
            let inner = self.parse_unary()?;
            let span = start.merge(inner.span);
            return Ok(Expr { kind: ExprKind::Neg(Box::new(inner)), span });
        }
        if self.eat(&TokenKind::Star) {
            let start = self.tokens[self.pos - 1].span;
            let inner = self.parse_unary()?;
            let span = start.merge(inner.span);
            return Ok(Expr { kind: ExprKind::Deref(Box::new(inner)), span });
        }
        self.parse_postfix()
    }

    fn parse_postfix(&mut self) -> Result<Expr, Diag> {
        let mut expr = self.parse_primary()?;
        loop {
            if self.eat(&TokenKind::Question) {
                let qspan = self.tokens[self.pos - 1].span;
                let span = expr.span.merge(qspan);
                expr = Expr { kind: ExprKind::Try(Box::new(expr)), span };
            } else if self.eat(&TokenKind::As) {
                let ty = self.parse_type()?;
                let end = self.tokens[self.pos - 1].span;
                let span = expr.span.merge(end);
                expr = Expr { kind: ExprKind::Cast { expr: Box::new(expr), ty }, span };
            } else if self.eat(&TokenKind::Dot) {
                let (field, fspan) = self.expect_member_ident("field or method name")?;
                let method_targs = if *self.peek_kind() == TokenKind::ColonColon
                    && matches!(self.peek_at(1), Some(TokenKind::Lt))
                {
                    self.advance(); // `::`
                    self.parse_type_args()?.0
                } else {
                    Vec::new()
                };
                if *self.peek_kind() == TokenKind::LParen {
                    let (args, end) = self.parse_call_args()?;
                    let span = expr.span.merge(end);
                    expr = Expr {
                        kind: ExprKind::MethodCall {
                            receiver: Box::new(expr),
                            method: field,
                            type_args: method_targs,
                            args,
                        },
                        span,
                    };
                } else {
                    let span = expr.span.merge(fspan);
                    expr = Expr { kind: ExprKind::Field { base: Box::new(expr), field }, span };
                }
            } else if self.eat(&TokenKind::LBracket) {
                let first = self.parse_expr()?;
                if self.eat(&TokenKind::DotDot) {
                    let hi = self.parse_expr()?;
                    let end = self.expect(&TokenKind::RBracket, "`]`")?.span;
                    let span = expr.span.merge(end);
                    expr = Expr {
                        kind: ExprKind::SliceRange {
                            base: Box::new(expr),
                            lo: Box::new(first),
                            hi: Box::new(hi),
                        },
                        span,
                    };
                } else {
                    let end = self.expect(&TokenKind::RBracket, "`]`")?.span;
                    let span = expr.span.merge(end);
                    expr = Expr {
                        kind: ExprKind::Index { base: Box::new(expr), index: Box::new(first) },
                        span,
                    };
                }
            } else if *self.peek_kind() == TokenKind::LParen
                && !self.peek().newline_before
                && !matches!(
                    expr.kind,
                    ExprKind::Block(_)
                        | ExprKind::If { .. }
                        | ExprKind::IfLet { .. }
                        | ExprKind::Match { .. }
                )
            {
                // Indirect call on an expression value, e.g. `(t.g)(n)` or `arr[i](n)`.
                // Desugar into `{ let __indirect_callee_<off> = <expr>; __indirect_callee_<off>(args...) }`
                // so typechecking, `Ffi` effect checking, view aliasing, recursion checking,
                // and native/WASM codegen all apply identically to `g(n)`.
                let (args, end) = self.parse_call_args()?;
                let call_span = expr.span.merge(end);
                let tmp_name = format!("__indirect_callee_{}", expr.span.start);
                let let_stmt = Stmt::Let {
                    is_mut: false,
                    name: tmp_name.clone(),
                    ty: None,
                    init: expr,
                    span: call_span,
                };
                let call_expr = Expr {
                    kind: ExprKind::Call { callee: tmp_name, type_args: Vec::new(), args },
                    span: call_span,
                };
                expr = Expr {
                    kind: ExprKind::Block(Block {
                        stmts: vec![let_stmt],
                        tail: Some(Box::new(call_expr)),
                        span: call_span,
                    }),
                    span: call_span,
                };
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_match_pat(&mut self) -> Result<MatchPat, Diag> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::LParen => {
                let open = self.advance().span;
                let mut pats = Vec::new();
                while *self.peek_kind() != TokenKind::RParen && *self.peek_kind() != TokenKind::Eof {
                    pats.push(self.parse_match_pat()?);
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                let close = self.expect_closing(&TokenKind::RParen, "`)`", open, "`(`")?.span;
                if pats.len() == 1 {
                    Ok(pats.pop().unwrap())
                } else {
                    Ok(MatchPat::Tuple(pats, open.merge(close)))
                }
            }
            TokenKind::Int(v) => {
                self.advance();
                Ok(MatchPat::Int(v, tok.span))
            }
            TokenKind::True => {
                self.advance();
                Ok(MatchPat::Bool(true, tok.span))
            }
            TokenKind::False => {
                self.advance();
                Ok(MatchPat::Bool(false, tok.span))
            }
            TokenKind::Ident(first) => {
                let pstart = tok.span;
                self.advance();
                if first == "_" {
                    return Ok(MatchPat::Wildcard(pstart));
                }
                if *self.peek_kind() == TokenKind::ColonColon {
                    let mut segs = vec![first];
                    let mut type_args = Vec::new();
                    let mut pend = pstart;
                    while self.eat(&TokenKind::ColonColon) {
                        if *self.peek_kind() == TokenKind::Lt {
                            let (ta, tspan) = self.parse_type_args()?;
                            type_args = ta;
                            pend = tspan;
                        } else {
                            let (seg, sp) = self.expect_ident("variant or enum name")?;
                            pend = sp;
                            segs.push(seg);
                        }
                    }
                    let variant = segs.pop().unwrap();
                    let enum_name = segs.join("::");
                    let binds = if self.eat(&TokenKind::LParen) {
                        let p_open = self.tokens[self.pos - 1].span;
                        let mut bs = Vec::new();
                        while *self.peek_kind() != TokenKind::RParen
                            && *self.peek_kind() != TokenKind::Eof
                        {
                            bs.push(self.parse_match_pat()?);
                            if !self.eat(&TokenKind::Comma) {
                                break;
                            }
                        }
                        pend = self.expect_closing(&TokenKind::RParen, "`)`", p_open, "`(`")?.span;
                        bs
                    } else {
                        Vec::new()
                    };
                    return Ok(MatchPat::Variant {
                        enum_name,
                        type_args,
                        variant,
                        binds,
                        span: pstart.merge(pend),
                    });
                }
                if *self.peek_kind() == TokenKind::LParen {
                    let p_open = self.advance().span;
                    let mut bs = Vec::new();
                    while *self.peek_kind() != TokenKind::RParen
                        && *self.peek_kind() != TokenKind::Eof
                    {
                        bs.push(self.parse_match_pat()?);
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    let pend = self.expect_closing(&TokenKind::RParen, "`)`", p_open, "`(`")?.span;
                    return Ok(MatchPat::Variant {
                        enum_name: String::new(),
                        type_args: Vec::new(),
                        variant: first,
                        binds: bs,
                        span: pstart.merge(pend),
                    });
                }
                if first == "None" {
                    return Ok(MatchPat::Variant {
                        enum_name: String::new(),
                        type_args: Vec::new(),
                        variant: first,
                        binds: Vec::new(),
                        span: pstart,
                    });
                }
                Ok(MatchPat::Bind(first, pstart))
            }
            _ => Err(Diag::error(
                "F101",
                tok.span,
                format!("expected match pattern, found {}", tok.kind.display()),
            )),
        }
    }

    fn parse_match(&mut self) -> Result<Expr, Diag> {
        let start = self.expect(&TokenKind::Match, "`match`")?.span;
        let scrutinee = self.parse_expr()?;
        let open = self.expect(&TokenKind::LBrace, "`{`")?.span;
        let mut arms = Vec::new();
        while *self.peek_kind() != TokenKind::RBrace && *self.peek_kind() != TokenKind::Eof {
            let pstart = self.peek().span;
            let pat = self.parse_match_pat()?;
            let guard = if self.eat(&TokenKind::If) {
                Some(self.parse_bin(2)?)
            } else {
                None
            };
            if *self.peek_kind() == TokenKind::Colon {
                let sp = self.peek().span;
                return Err(Diag::error(
                    "F101",
                    sp,
                    "expected `=>` in `match` arm, found `:`",
                )
                .with_help("Flint `match` arms use `=>` (e.g. `Enum::Var => expr`)")
                .with_fix("replace `:` with `=>`", sp, "=>"));
            }
            self.expect(&TokenKind::FatArrow, "`=>`")?;
            let body = if *self.peek_kind() == TokenKind::LBrace {
                let blk = self.parse_block()?;
                let sp = blk.span;
                Expr { kind: ExprKind::Block(blk), span: sp }
            } else {
                self.parse_expr()?
            };
            let aspan = pstart.merge(body.span);
            arms.push(MatchArm { pat, guard, body, span: aspan });
            self.eat(&TokenKind::Comma);
        }
        let end = self.expect_closing(&TokenKind::RBrace, "`}`", open, "`{`")?.span;
        Ok(Expr {
            kind: ExprKind::Match { scrutinee: Box::new(scrutinee), arms },
            span: start.merge(end),
        })
    }

    fn parse_primary(&mut self) -> Result<Expr, Diag> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Int(v) => {
                self.advance();
                Ok(Expr { kind: ExprKind::Int(v), span: tok.span })
            }
            TokenKind::Float(bits, suffix) => {
                self.advance();
                Ok(Expr { kind: ExprKind::Float(bits, suffix), span: tok.span })
            }
            TokenKind::Byte(b) => {
                self.advance();
                Ok(Expr { kind: ExprKind::Byte(b), span: tok.span })
            }
            TokenKind::True => {
                self.advance();
                Ok(Expr { kind: ExprKind::Bool(true), span: tok.span })
            }
            TokenKind::False => {
                self.advance();
                Ok(Expr { kind: ExprKind::Bool(false), span: tok.span })
            }
            TokenKind::Str(s) => {
                self.advance();
                Ok(Expr { kind: ExprKind::Str(s), span: tok.span })
            }
            TokenKind::Forall => {
                let start = self.advance().span;
                let (var, _) = self.expect_ident("quantified variable")?;
                self.expect(&TokenKind::In, "`in`")?;
                let lo = self.parse_expr()?;
                let inclusive = if self.eat(&TokenKind::DotDotEq) {
                    true
                } else {
                    self.expect(&TokenKind::DotDot, "`..` or `..=`")?;
                    false
                };
                let hi = self.parse_expr()?;
                self.expect(&TokenKind::Colon, "`:`")?;
                let body = self.parse_expr()?;
                let span = start.merge(body.span);
                Ok(Expr {
                    kind: ExprKind::Forall {
                        var,
                        lo: Box::new(lo),
                        hi: Box::new(hi),
                        inclusive,
                        body: Box::new(body),
                    },
                    span,
                })
            }
            TokenKind::Ident(_) if self.is_contextual_exists_quantifier() => {
                let start = self.advance().span;
                let (var, _) = self.expect_ident("quantified variable")?;
                self.expect(&TokenKind::In, "`in`")?;
                let lo = self.parse_expr()?;
                let inclusive = if self.eat(&TokenKind::DotDotEq) {
                    true
                } else {
                    self.expect(&TokenKind::DotDot, "`..` or `..=`")?;
                    false
                };
                let hi = self.parse_expr()?;
                self.expect(&TokenKind::Colon, "`:`")?;
                let body = self.parse_expr()?;
                let span = start.merge(body.span);
                Ok(Expr {
                    kind: ExprKind::Exists {
                        var,
                        lo: Box::new(lo),
                        hi: Box::new(hi),
                        inclusive,
                        body: Box::new(body),
                    },
                    span,
                })
            }
            TokenKind::Match => self.parse_match(),
            TokenKind::If => self.parse_if_expr(),
            TokenKind::At => {
                let start = self.advance().span;
                let (name, _) = self.expect_ident("compile-time builtin name")?;
                let is_str = match name.as_str() {
                    "embed_bytes" => false,
                    "embed_str" => true,
                    other => {
                        return Err(Diag::error(
                            "F101",
                            start,
                            format!("unknown compile-time expression `@{other}` (expected `@embed_bytes` or `@embed_str`)"),
                        ));
                    }
                };
                self.expect(&TokenKind::LParen, "`(`")?;
                let ptok = self.advance();
                let path = match ptok.kind {
                    TokenKind::Str(s) => s,
                    _ => {
                        return Err(Diag::error(
                            "F101",
                            ptok.span,
                            "expected relative file path string literal in `@embed_*`",
                        ));
                    }
                };
                let end = self.expect(&TokenKind::RParen, "`)`")?.span;
                Ok(Expr {
                    kind: ExprKind::Embed { path, is_str, data: None },
                    span: start.merge(end),
                })
            }
            TokenKind::LBrace => {
                let blk = self.parse_block()?;
                let sp = blk.span;
                Ok(Expr { kind: ExprKind::Block(blk), span: sp })
            }
            TokenKind::LParen => {
                self.advance();
                let first = self.parse_expr()?;
                if self.eat(&TokenKind::Comma) {
                    let mut elems = vec![first];
                    while *self.peek_kind() != TokenKind::RParen
                        && *self.peek_kind() != TokenKind::Eof
                    {
                        elems.push(self.parse_expr()?);
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    let end = self.expect_closing(&TokenKind::RParen, "`)`", tok.span, "`(`")?.span;
                    Ok(Expr { kind: ExprKind::Tuple(elems), span: tok.span.merge(end) })
                } else {
                    let end = self.expect_closing(&TokenKind::RParen, "`)`", tok.span, "`(`")?.span;
                    Ok(Expr { kind: first.kind, span: tok.span.merge(end) })
                }
            }
            TokenKind::LBracket => {
                self.advance();
                if *self.peek_kind() == TokenKind::RBracket {
                    let end = self.advance().span;
                    return Ok(Expr {
                        kind: ExprKind::ArrayLit(Vec::new()),
                        span: tok.span.merge(end),
                    });
                }
                let first = self.parse_expr()?;
                if *self.peek_kind() == TokenKind::Semi {
                    self.advance();
                    let len_tok = self.advance();
                    let len = match len_tok.kind {
                        TokenKind::Int(v) => v as usize,
                        _ => return Err(Diag::error("F101", len_tok.span, "expected array repeat length")),
                    };
                    let end = self.expect_closing(&TokenKind::RBracket, "`]`", tok.span, "`[`")?.span;
                    Ok(Expr {
                        kind: ExprKind::ArrayRepeat { val: Box::new(first), len },
                        span: tok.span.merge(end),
                    })
                } else {
                    let mut elems = vec![first];
                    while *self.peek_kind() == TokenKind::Comma {
                        self.advance();
                        if *self.peek_kind() == TokenKind::RBracket {
                            break;
                        }
                        elems.push(self.parse_expr()?);
                    }
                    let end = self.expect_closing(&TokenKind::RBracket, "`]`", tok.span, "`[`")?.span;
                    Ok(Expr {
                        kind: ExprKind::ArrayLit(elems),
                        span: tok.span.merge(end),
                    })
                }
            }
            TokenKind::Ident(name) => {
                self.advance();
                // Typed `Buf<T>::new()` / `Buf<T>::with_cap(n)` / `Buf<T>::zeros(n)` constructor
                // (supports arbitrary generic/nested `TypeExpr` like `Buf<Pair<u64, u32>>::new()` or `Buf<Box<Expr>>::new()`!)
                if name == "Buf" && *self.peek_kind() == TokenKind::Lt {
                    let open = self.advance().span; // `<`
                    let elem_ty = self.parse_type()?;
                    self.expect_gt_in_type(open)?;
                    self.expect(&TokenKind::ColonColon, "`::`")?;
                    let (seg, _) = self.expect_ident("Buf constructor (`new`, `with_cap`, `zeros`)")?;
                    let (args, cend) = self.parse_call_args()?;
                    return Ok(Expr {
                        kind: ExprKind::Call {
                            callee: format!("Buf::{seg}"),
                            type_args: vec![elem_ty],
                            args,
                        },
                        span: tok.span.merge(cend),
                    });
                }
                // Check for `Path::Item` (module fn, Type::assoc, turbofish `fn::<T>(...)`, `Type::<T>::assoc(...)`, `Enum::<T>::Var`, qualified struct lit)
                if *self.peek_kind() == TokenKind::ColonColon {
                    let mut segs = vec![name];
                    let mut type_args = Vec::new();
                    let mut last_span = tok.span;
                    while self.eat(&TokenKind::ColonColon) {
                        if *self.peek_kind() == TokenKind::Lt {
                            let (ta, tsp) = self.parse_type_args()?;
                            type_args = ta;
                            last_span = tsp;
                        } else {
                            let (seg, sp) = self.expect_member_ident("associated item, function, type, or variant")?;
                            last_span = sp;
                            segs.push(seg);
                        }
                    }
                    let full = segs.join("::");
                    if *self.peek_kind() == TokenKind::LParen {
                        let (args, cend) = self.parse_call_args()?;
                        return Ok(Expr {
                            kind: ExprKind::Call { callee: full, type_args, args },
                            span: tok.span.merge(cend),
                        });
                    }
                    let last_seg = segs.last().unwrap();
                    let is_struct_lit = last_seg.chars().next().is_some_and(|c| c.is_ascii_uppercase())
                        && *self.peek_kind() == TokenKind::LBrace
                        && matches!(self.peek_at(1), Some(TokenKind::Ident(_)) | Some(TokenKind::RBrace))
                        && (matches!(self.peek_at(1), Some(TokenKind::RBrace))
                            || matches!(self.peek_at(2), Some(TokenKind::Colon)));
                    if is_struct_lit {
                        self.advance(); // consume `{`
                        let mut fields = Vec::new();
                        while *self.peek_kind() != TokenKind::RBrace {
                            let (fname, _) = self.expect_ident("field name")?;
                            self.expect(&TokenKind::Colon, "`:`")?;
                            let fval = self.parse_expr()?;
                            fields.push((fname, fval));
                            if !self.eat(&TokenKind::Comma) {
                                break;
                            }
                        }
                        let end = self.expect(&TokenKind::RBrace, "`}`")?.span;
                        return Ok(Expr {
                            kind: ExprKind::StructLit { name: full, type_args, fields },
                            span: tok.span.merge(end),
                        });
                    }
                    let variant = segs.pop().unwrap();
                    let enum_name = segs.join("::");
                    return Ok(Expr {
                        kind: ExprKind::EnumLit {
                            enum_name,
                            type_args,
                            variant,
                            payloads: Vec::new(),
                        },
                        span: tok.span.merge(last_span),
                    });
                }

                // Check for struct literal: `CapitalizedIdent { field: expr, ... }`
                let is_struct_lit = name.chars().next().is_some_and(|c| c.is_ascii_uppercase())
                    && *self.peek_kind() == TokenKind::LBrace
                    && matches!(self.peek_at(1), Some(TokenKind::Ident(_)) | Some(TokenKind::RBrace))
                    && (matches!(self.peek_at(1), Some(TokenKind::RBrace))
                        || matches!(self.peek_at(2), Some(TokenKind::Colon)));
                if is_struct_lit {
                    let open = self.advance().span; // consume `{`
                    let mut fields = Vec::new();
                    while *self.peek_kind() != TokenKind::RBrace && *self.peek_kind() != TokenKind::Eof {
                        let (fname, _) = self.expect_ident("field name")?;
                        self.expect(&TokenKind::Colon, "`:`")?;
                        let fval = self.parse_expr()?;
                        fields.push((fname, fval));
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    let end = self.expect_closing(&TokenKind::RBrace, "`}`", open, "`{`")?.span;
                    return Ok(Expr {
                        kind: ExprKind::StructLit { name, type_args: Vec::new(), fields },
                        span: tok.span.merge(end),
                    });
                }

                // Function call (only when `(` is on the same line, preventing newline ambiguity)
                if *self.peek_kind() == TokenKind::LParen && !self.peek().newline_before {
                    let (args, cend) = self.parse_call_args()?;
                    return Ok(Expr {
                        kind: ExprKind::Call { callee: name, type_args: Vec::new(), args },
                        span: tok.span.merge(cend),
                    });
                }

                Ok(Expr { kind: ExprKind::Var(name), span: tok.span })
            }
            _ => Err(Diag::error(
                "F101",
                tok.span,
                format!("unexpected {} in expression", tok.kind.display()),
            )),
        }
    }

    fn parse_call_args(&mut self) -> Result<(Vec<CallArg>, Span), Diag> {
        let open = self.expect(&TokenKind::LParen, "`(`")?.span;
        let mut args = Vec::new();
        while *self.peek_kind() != TokenKind::RParen && *self.peek_kind() != TokenKind::Eof {
            let a_start = self.peek().span;
            let mode = if self.eat(&TokenKind::Inout) {
                ArgMode::Inout
            } else if self.eat(&TokenKind::Move) {
                ArgMode::Move
            } else {
                ArgMode::Borrow
            };
            let expr = self.parse_expr()?;
            let span = a_start.merge(expr.span);
            args.push(CallArg { mode, expr, span });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        let end = self.expect_closing(&TokenKind::RParen, "`)`", open, "`(`")?.span;
        Ok((args, end))
    }
}

/// The error for a token that is not a name. If the token is a word, it is a keyword.
fn not_a_name(what: &str, tok: &Token) -> Diag {
    let found = tok.kind.display().to_string();
    let word = found.trim_matches('`');
    let d = Diag::error("F101", tok.span, format!("expected {what}, found {found}"));
    if word.is_empty() || !word.bytes().all(|b| b.is_ascii_lowercase() || b == b'_') || !found.starts_with('`') {
        return d;
    }
    d.with_note(format!("{found} is a keyword, so it cannot be a name"))
        .with_help(format!("use a different name, for example `{word}_`"))
}
