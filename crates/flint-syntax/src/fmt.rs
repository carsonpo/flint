//! Zero-dependency, comment-preserving, deterministic canonical formatter for Flint.
//!
//! Enforces Flint's idiomatic 2-space indentation, context-aware operator/generic spacing,
//! contract/proof layout, attribute separation, and 100% lossless comment preservation.
//! Always validates input with `crate::parse` first so syntactically invalid code is never
//! mangled.

use crate::lexer::{lex, Token, TokenKind};
use flint_core::Diag;

/// Format a Flint source file into canonical style.
///
/// Validates `src` with `crate::parse` first so syntax errors return the exact parser
/// diagnostic without modifying or corrupting code.
pub fn format_source(src: &str) -> Result<String, Diag> {
    // Validate syntax against the original source first so diagnostic spans are exact.
    crate::parse(src)?;

    // Normalize line endings (`\r\n` and bare `\r` -> `\n`).
    let norm = normalize_newlines(src);
    let raw_tokens = lex(&norm)?;

    let (mut toks, eof_gap) = build_stream(&norm, &raw_tokens);

    // Purely empty / whitespace-only file.
    if toks.is_empty() && eof_gap.inline_comment.is_none() && eof_gap.leading_comments.is_empty() {
        return Ok(String::new());
    }

    // Comment-only file.
    if toks.is_empty() {
        let mut out = String::new();
        for (idx, c) in eof_gap.leading_comments.iter().enumerate() {
            if idx > 0 && c.blank_before {
                out.push('\n');
            }
            out.push_str(&c.text);
            out.push('\n');
        }
        if let Some(ref ic) = eof_gap.inline_comment {
            out.push_str(ic);
            out.push('\n');
        }
        return Ok(out);
    }

    // Context-aware classification pass (generics, unary ops, array types, item attributes).
    tag_tokens(&mut toks);

    // Match brace/paren/bracket pairs and classify braces (empty vs single-line vs multi-line).
    let brace_kinds = classify_braces(&toks);

    // Emit formatted output.
    let mut out = emit_formatted(&toks, &eof_gap, &brace_kinds);

    // Guarantee single trailing newline for non-empty output.
    while out.ends_with("\n\n") {
        out.pop();
    }
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }

    Ok(out)
}

fn normalize_newlines(src: &str) -> String {
    if !src.contains('\r') {
        return src.to_string();
    }
    let mut out = String::with_capacity(src.len());
    let mut chars = src.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\r' {
            if chars.peek() == Some(&'\n') {
                chars.next();
            }
            out.push('\n');
        } else {
            out.push(ch);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Lossless Token + Trivia Stream
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct LeadingComment {
    blank_before: bool,
    text: String,
}

#[derive(Debug, Clone, Default)]
struct GapTrivia {
    /// Inline trailing comment on the same line as the previous token.
    inline_comment: Option<String>,
    /// Number of `\n` characters in the gap (0 means same line as previous token).
    newlines: usize,
    /// Standalone line comments before the next token.
    leading_comments: Vec<LeadingComment>,
    /// Whether at least one blank line separated the last comment (or previous token) from next token.
    blank_before_tok: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokRole {
    Normal,
    GenericLt,
    GenericGt,
    GenericShr,
    UnaryOp,
    ArrayTypeRBracket,
    ItemAttrAt,
    ItemAttrEnd,
}

#[derive(Debug, Clone)]
struct FmtTok {
    kind: TokenKind,
    raw: String,
    gap_before: GapTrivia,
    role: TokRole,
}

fn parse_gap(gap: &str, has_prev_tok: bool, is_eof: bool) -> GapTrivia {
    let mut trivia = GapTrivia::default();
    if gap.is_empty() {
        return trivia;
    }

    let lines: Vec<&str> = gap.split('\n').collect();
    let nl_count = lines.len().saturating_sub(1);
    trivia.newlines = nl_count;

    if nl_count == 0 {
        let t = lines[0].trim();
        if !t.is_empty() {
            if has_prev_tok {
                trivia.inline_comment = Some(t.to_string());
            } else {
                trivia.leading_comments.push(LeadingComment {
                    blank_before: false,
                    text: t.to_string(),
                });
            }
        }
        return trivia;
    }

    let mut start_idx = 0usize;
    if has_prev_tok {
        let first = lines[0].trim();
        if !first.is_empty() {
            trivia.inline_comment = Some(first.to_string());
        }
        start_idx = 1;
    }

    // The final segment after the last `\n` is horizontal indentation for the next token,
    // UNLESS we're at EOF where a trailing comment without a final newline can live there.
    let end_idx = if is_eof { lines.len() } else { lines.len() - 1 };

    let mut empty_lines = 0usize;
    for &line in &lines[start_idx..end_idx] {
        let t = line.trim();
        if t.is_empty() {
            empty_lines += 1;
        } else {
            let blank_before =
                empty_lines > 0 && (has_prev_tok || !trivia.leading_comments.is_empty());
            trivia.leading_comments.push(LeadingComment {
                blank_before,
                text: t.to_string(),
            });
            empty_lines = 0;
        }
    }

    trivia.blank_before_tok =
        empty_lines > 0 && (has_prev_tok || !trivia.leading_comments.is_empty());

    trivia
}

fn build_stream(norm: &str, raw_tokens: &[Token]) -> (Vec<FmtTok>, GapTrivia) {
    let mut toks = Vec::with_capacity(raw_tokens.len());
    let mut prev_end = 0usize;
    let mut has_prev = false;

    for tok in raw_tokens {
        if tok.kind == TokenKind::Eof {
            let gap_str = &norm[prev_end..norm.len()];
            let eof_gap = parse_gap(gap_str, has_prev, true);
            return (toks, eof_gap);
        }
        let gap_str = &norm[prev_end..tok.span.start];
        let gap_before = parse_gap(gap_str, has_prev, false);
        let raw = norm[tok.span.start..tok.span.end].to_string();
        toks.push(FmtTok {
            kind: tok.kind.clone(),
            raw,
            gap_before,
            role: TokRole::Normal,
        });
        prev_end = tok.span.end;
        has_prev = true;
    }

    let eof_gap = parse_gap(&norm[prev_end..norm.len()], has_prev, true);
    (toks, eof_gap)
}

// ---------------------------------------------------------------------------
// Context-Aware Token Tagger (Generics, Array Types, Item Attributes, Unary Ops)
// ---------------------------------------------------------------------------

struct Tagger<'a> {
    toks: &'a mut [FmtTok],
    pos: usize,
    pending_gt: usize,
}

impl<'a> Tagger<'a> {
    fn new(toks: &'a mut [FmtTok]) -> Self {
        Self { toks, pos: 0, pending_gt: 0 }
    }

    fn peek_kind(&self) -> Option<&TokenKind> {
        self.toks.get(self.pos).map(|t| &t.kind)
    }

    fn peek_at(&self, offset: usize) -> Option<&TokenKind> {
        self.toks.get(self.pos + offset).map(|t| &t.kind)
    }

    fn eat(&mut self, kind: &TokenKind) -> bool {
        if self.peek_kind() == Some(kind) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn tag_program(&mut self) {
        while self.pos < self.toks.len() {
            while self.eat(&TokenKind::Semi) {}
            if self.pos >= self.toks.len() {
                break;
            }
            self.tag_item();
        }
    }

    fn tag_item_attrs(&mut self) {
        while self.peek_kind() == Some(&TokenKind::At) {
            self.toks[self.pos].role = TokRole::ItemAttrAt;
            self.pos += 1; // `@`
            if self.pos < self.toks.len() {
                let name_idx = self.pos;
                self.pos += 1; // attr name ident
                if self.peek_kind() == Some(&TokenKind::LParen) {
                    let close_idx = self.skip_balanced_parens();
                    if let Some(ci) = close_idx {
                        self.toks[ci].role = TokRole::ItemAttrEnd;
                    }
                } else {
                    self.toks[name_idx].role = TokRole::ItemAttrEnd;
                }
            }
            // Standalone `@link(...)` can have an optional trailing `;`.
            self.eat(&TokenKind::Semi);
        }
    }

    fn skip_balanced_parens(&mut self) -> Option<usize> {
        if self.peek_kind() != Some(&TokenKind::LParen) {
            return None;
        }
        let mut depth = 0usize;
        while self.pos < self.toks.len() {
            match self.toks[self.pos].kind {
                TokenKind::LParen => depth += 1,
                TokenKind::RParen => {
                    depth = depth.saturating_sub(1);
                    let idx = self.pos;
                    self.pos += 1;
                    if depth == 0 {
                        return Some(idx);
                    }
                    continue;
                }
                _ => {}
            }
            self.pos += 1;
        }
        None
    }

    fn tag_item(&mut self) {
        self.tag_item_attrs();
        if self.pos >= self.toks.len() {
            return;
        }
        self.eat(&TokenKind::Pub);
        match self.peek_kind().cloned() {
            Some(TokenKind::Use) => {
                self.pos += 1; // `use`
                if matches!(self.peek_kind(), Some(TokenKind::Str(_))) {
                    self.pos += 1;
                }
                if self.eat(&TokenKind::As) && matches!(self.peek_kind(), Some(TokenKind::Ident(_)))
                {
                    self.pos += 1;
                }
                self.eat(&TokenKind::Semi);
            }
            Some(TokenKind::Linear | TokenKind::Struct) => self.tag_struct(),
            Some(TokenKind::Enum) => self.tag_enum(),
            Some(TokenKind::Impl) => self.tag_impl(),
            Some(TokenKind::Const) => self.tag_const(),
            Some(TokenKind::Extern) => self.tag_extern_fn(),
            Some(TokenKind::Spec | TokenKind::Fn) => self.tag_fn(),
            Some(TokenKind::Theorem | TokenKind::Lemma) => self.tag_theorem(),
            Some(TokenKind::Test) => {
                self.pos += 1; // `test`
                if matches!(self.peek_kind(), Some(TokenKind::Str(_))) {
                    self.pos += 1;
                }
                self.tag_block();
            }
            Some(_) => {
                // Defensive fallback: advance by 1 so we never infinite-loop.
                self.pos += 1;
            }
            None => {}
        }
    }

    fn tag_type_params(&mut self) {
        if self.peek_kind() != Some(&TokenKind::Lt) {
            return;
        }
        self.toks[self.pos].role = TokRole::GenericLt;
        self.pos += 1;
        while self.pos < self.toks.len() {
            match self.toks[self.pos].kind {
                TokenKind::Gt => {
                    self.toks[self.pos].role = TokRole::GenericGt;
                    self.pos += 1;
                    break;
                }
                TokenKind::Shr => {
                    self.toks[self.pos].role = TokRole::GenericShr;
                    self.pos += 1;
                    break;
                }
                _ => self.pos += 1,
            }
        }
    }

    fn consume_generic_gt(&mut self) {
        if self.pending_gt > 0 {
            self.pending_gt -= 1;
            return;
        }
        match self.peek_kind() {
            Some(TokenKind::Gt) => {
                self.toks[self.pos].role = TokRole::GenericGt;
                self.pos += 1;
            }
            Some(TokenKind::Shr) => {
                self.toks[self.pos].role = TokRole::GenericShr;
                self.pending_gt += 1;
                self.pos += 1;
            }
            _ => {}
        }
    }

    fn tag_type_args(&mut self) {
        if self.peek_kind() != Some(&TokenKind::Lt) {
            return;
        }
        self.toks[self.pos].role = TokRole::GenericLt;
        self.pos += 1;
        while self.pos < self.toks.len()
            && self.pending_gt == 0
            && !matches!(self.peek_kind(), Some(TokenKind::Gt | TokenKind::Shr))
        {
            let before = self.pos;
            self.tag_type();
            if self.pending_gt > 0 || !self.eat(&TokenKind::Comma) {
                break;
            }
            if self.pos == before {
                break;
            }
        }
        self.consume_generic_gt();
    }

    fn tag_type(&mut self) {
        if self.pos >= self.toks.len() {
            return;
        }
        // Function pointer type: `[extern ["C"]] fn([name:] Type, ...) [-> RetType]`
        if matches!(self.peek_kind(), Some(TokenKind::Extern | TokenKind::Fn)) {
            if self.eat(&TokenKind::Extern) && matches!(self.peek_kind(), Some(TokenKind::Str(_))) {
                self.pos += 1;
            }
            if !self.eat(&TokenKind::Fn) {
                return;
            }
            if self.eat(&TokenKind::LParen) {
                while self.pos < self.toks.len() && self.peek_kind() != Some(&TokenKind::RParen) {
                    if matches!(self.peek_kind(), Some(TokenKind::Ident(_)))
                        && self.peek_at(1) == Some(&TokenKind::Colon)
                    {
                        self.pos += 2;
                    }
                    let before = self.pos;
                    self.tag_type();
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                    if self.pos == before {
                        break;
                    }
                }
                self.eat(&TokenKind::RParen);
            }
            if self.eat(&TokenKind::Arrow) {
                self.tag_type();
            }
            return;
        }

        // Fixed-size array type: `[N]ElemType`
        if self.eat(&TokenKind::LBracket) {
            if matches!(self.peek_kind(), Some(TokenKind::Int(_))) {
                self.pos += 1;
            }
            if self.peek_kind() == Some(&TokenKind::RBracket) {
                self.toks[self.pos].role = TokRole::ArrayTypeRBracket;
                self.pos += 1;
            }
            self.tag_type();
            return;
        }

        // Named / qualified / generic / refined type
        if matches!(self.peek_kind(), Some(TokenKind::Ident(_))) {
            self.pos += 1;
            while self.eat(&TokenKind::ColonColon) {
                if matches!(self.peek_kind(), Some(TokenKind::Ident(_))) {
                    self.pos += 1;
                }
            }
            if self.peek_kind() == Some(&TokenKind::Lt) {
                self.tag_type_args();
            } else if self.eat(&TokenKind::In) {
                // Refined integer range: `u64 in 0..10` or `u64 in 0..=10`
                if matches!(self.peek_kind(), Some(TokenKind::Int(_))) {
                    self.pos += 1;
                }
                if matches!(self.peek_kind(), Some(TokenKind::DotDot | TokenKind::DotDotEq)) {
                    self.pos += 1;
                }
                if matches!(self.peek_kind(), Some(TokenKind::Int(_))) {
                    self.pos += 1;
                }
            }
        }
    }

    fn tag_struct(&mut self) {
        self.eat(&TokenKind::Linear);
        self.eat(&TokenKind::Struct);
        if matches!(self.peek_kind(), Some(TokenKind::Ident(_))) {
            self.pos += 1;
        }
        self.tag_type_params();
        if !self.eat(&TokenKind::LBrace) {
            return;
        }
        while self.pos < self.toks.len() && self.peek_kind() != Some(&TokenKind::RBrace) {
            let before = self.pos;
            self.eat(&TokenKind::Pub);
            if matches!(self.peek_kind(), Some(TokenKind::Ident(_))) {
                self.pos += 1;
            }
            if self.eat(&TokenKind::Colon) {
                self.tag_type();
            }
            self.eat(&TokenKind::Comma);
            if self.pos == before {
                self.pos += 1;
            }
        }
        self.eat(&TokenKind::RBrace);
    }

    fn tag_enum(&mut self) {
        self.eat(&TokenKind::Enum);
        if matches!(self.peek_kind(), Some(TokenKind::Ident(_))) {
            self.pos += 1;
        }
        self.tag_type_params();
        if !self.eat(&TokenKind::LBrace) {
            return;
        }
        while self.pos < self.toks.len() && self.peek_kind() != Some(&TokenKind::RBrace) {
            let before = self.pos;
            if matches!(self.peek_kind(), Some(TokenKind::Ident(_))) {
                self.pos += 1;
            }
            if self.eat(&TokenKind::LParen) {
                while self.pos < self.toks.len() && self.peek_kind() != Some(&TokenKind::RParen) {
                    let inner_before = self.pos;
                    self.tag_type();
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                    if self.pos == inner_before {
                        self.pos += 1;
                    }
                }
                self.eat(&TokenKind::RParen);
            }
            self.eat(&TokenKind::Comma);
            if self.pos == before {
                self.pos += 1;
            }
        }
        self.eat(&TokenKind::RBrace);
    }

    fn tag_impl(&mut self) {
        self.eat(&TokenKind::Impl);
        self.tag_type_params();
        if matches!(self.peek_kind(), Some(TokenKind::Ident(_))) {
            self.pos += 1;
            while self.eat(&TokenKind::ColonColon) {
                if matches!(self.peek_kind(), Some(TokenKind::Ident(_))) {
                    self.pos += 1;
                }
            }
        }
        if self.peek_kind() == Some(&TokenKind::Lt) {
            self.tag_type_args();
        }
        if !self.eat(&TokenKind::LBrace) {
            return;
        }
        while self.pos < self.toks.len() && self.peek_kind() != Some(&TokenKind::RBrace) {
            while self.eat(&TokenKind::Semi) {}
            if self.peek_kind() == Some(&TokenKind::RBrace) {
                break;
            }
            let before = self.pos;
            self.tag_item_attrs();
            self.eat(&TokenKind::Pub);
            self.tag_fn();
            if self.pos == before {
                self.pos += 1;
            }
        }
        self.eat(&TokenKind::RBrace);
    }

    fn tag_const(&mut self) {
        self.eat(&TokenKind::Const);
        if matches!(self.peek_kind(), Some(TokenKind::Ident(_))) {
            self.pos += 1;
        }
        if self.eat(&TokenKind::Colon) {
            self.tag_type();
        }
        if self.eat(&TokenKind::Eq) {
            self.tag_expr_until_top_level();
        }
        self.eat(&TokenKind::Semi);
    }

    fn tag_params(&mut self) {
        if !self.eat(&TokenKind::LParen) {
            return;
        }
        while self.pos < self.toks.len() && self.peek_kind() != Some(&TokenKind::RParen) {
            let before = self.pos;
            self.eat(&TokenKind::Inout);
            self.eat(&TokenKind::Move);
            if matches!(self.peek_kind(), Some(TokenKind::Ident(_))) {
                self.pos += 1;
            }
            if self.eat(&TokenKind::Colon) {
                self.tag_type();
            }
            if !self.eat(&TokenKind::Comma) {
                break;
            }
            if self.pos == before {
                self.pos += 1;
            }
        }
        self.eat(&TokenKind::RParen);
    }

    fn tag_with_clause(&mut self) {
        if !self.eat(&TokenKind::With) {
            return;
        }
        if self.eat(&TokenKind::LBrace) {
            while self.pos < self.toks.len() && self.peek_kind() != Some(&TokenKind::RBrace) {
                self.pos += 1;
            }
            self.eat(&TokenKind::RBrace);
        }
    }

    fn tag_fn_contracts_and_body(&mut self) {
        while matches!(
            self.peek_kind(),
            Some(TokenKind::Requires | TokenKind::Ensures | TokenKind::Decreases)
        ) {
            self.pos += 1;
            self.tag_expr_until_contract_end();
        }
        if self.peek_kind() == Some(&TokenKind::LBrace) {
            self.tag_block();
            if self.eat(&TokenKind::Proof) {
                self.tag_block();
            }
        }
    }

    fn tag_fn(&mut self) {
        self.eat(&TokenKind::Spec);
        if !self.eat(&TokenKind::Fn) {
            return;
        }
        if matches!(self.peek_kind(), Some(TokenKind::Ident(_))) {
            self.pos += 1;
        }
        self.tag_type_params();
        self.tag_params();
        if self.eat(&TokenKind::Arrow) {
            self.tag_type();
        }
        self.tag_with_clause();
        self.tag_fn_contracts_and_body();
    }

    fn tag_extern_fn(&mut self) {
        self.eat(&TokenKind::Extern);
        if matches!(self.peek_kind(), Some(TokenKind::Str(_))) {
            self.pos += 1;
        }
        if !self.eat(&TokenKind::Fn) {
            return;
        }
        if matches!(self.peek_kind(), Some(TokenKind::Ident(_))) {
            self.pos += 1;
        }
        self.tag_params();
        if self.eat(&TokenKind::Arrow) {
            self.tag_type();
        }
        self.tag_with_clause();
        if matches!(
            self.peek_kind(),
            Some(TokenKind::LBrace | TokenKind::Requires | TokenKind::Ensures)
        ) {
            self.tag_fn_contracts_and_body();
        } else {
            self.eat(&TokenKind::Semi);
        }
    }

    fn tag_theorem(&mut self) {
        if !matches!(self.peek_kind(), Some(TokenKind::Theorem | TokenKind::Lemma)) {
            return;
        }
        self.pos += 1;
        if matches!(self.peek_kind(), Some(TokenKind::Ident(_))) {
            self.pos += 1;
        }
        self.tag_params();
        self.tag_fn_contracts_and_body();
    }

    fn tag_block(&mut self) {
        if !self.eat(&TokenKind::LBrace) {
            return;
        }
        let mut depth = 1usize;
        while self.pos < self.toks.len() && depth > 0 {
            match self.toks[self.pos].kind.clone() {
                TokenKind::LBrace => {
                    depth += 1;
                    self.pos += 1;
                }
                TokenKind::RBrace => {
                    depth -= 1;
                    self.pos += 1;
                }
                _ => self.tag_expr_step(),
            }
        }
    }

    fn tag_expr_until_contract_end(&mut self) {
        let mut paren_depth = 0usize;
        let mut bracket_depth = 0usize;
        let mut brace_depth = 0usize;
        while self.pos < self.toks.len() {
            if paren_depth == 0
                && bracket_depth == 0
                && brace_depth == 0
                && matches!(
                    self.peek_kind(),
                    Some(TokenKind::LBrace | TokenKind::Requires | TokenKind::Ensures)
                )
            {
                break;
            }
            match self.toks[self.pos].kind {
                TokenKind::LParen => {
                    paren_depth += 1;
                    self.pos += 1;
                }
                TokenKind::RParen => {
                    paren_depth = paren_depth.saturating_sub(1);
                    self.pos += 1;
                }
                TokenKind::LBracket => {
                    bracket_depth += 1;
                    self.pos += 1;
                }
                TokenKind::RBracket => {
                    bracket_depth = bracket_depth.saturating_sub(1);
                    self.pos += 1;
                }
                TokenKind::LBrace => {
                    brace_depth += 1;
                    self.pos += 1;
                }
                TokenKind::RBrace => {
                    brace_depth = brace_depth.saturating_sub(1);
                    self.pos += 1;
                }
                _ => self.tag_expr_step(),
            }
        }
    }

    fn tag_expr_until_top_level(&mut self) {
        let mut paren_depth = 0usize;
        let mut bracket_depth = 0usize;
        let mut brace_depth = 0usize;
        while self.pos < self.toks.len() {
            if paren_depth == 0 && bracket_depth == 0 && brace_depth == 0 {
                let is_top_start = match self.peek_kind() {
                    Some(
                        TokenKind::Pub
                        | TokenKind::Use
                        | TokenKind::Fn
                        | TokenKind::Spec
                        | TokenKind::Extern
                        | TokenKind::Struct
                        | TokenKind::Linear
                        | TokenKind::Enum
                        | TokenKind::Impl
                        | TokenKind::Const
                        | TokenKind::Theorem
                        | TokenKind::Lemma
                        | TokenKind::Test
                        | TokenKind::Semi,
                    ) => true,
                    Some(TokenKind::At) => !matches!(
                        self.peek_at(1),
                        Some(TokenKind::Ident(s)) if s == "embed_bytes" || s == "embed_str"
                    ),
                    _ => false,
                };
                if is_top_start {
                    break;
                }
            }
            match self.toks[self.pos].kind {
                TokenKind::LParen => {
                    paren_depth += 1;
                    self.pos += 1;
                }
                TokenKind::RParen => {
                    paren_depth = paren_depth.saturating_sub(1);
                    self.pos += 1;
                }
                TokenKind::LBracket => {
                    bracket_depth += 1;
                    self.pos += 1;
                }
                TokenKind::RBracket => {
                    bracket_depth = bracket_depth.saturating_sub(1);
                    self.pos += 1;
                }
                TokenKind::LBrace => {
                    brace_depth += 1;
                    self.pos += 1;
                }
                TokenKind::RBrace => {
                    brace_depth = brace_depth.saturating_sub(1);
                    self.pos += 1;
                }
                _ => self.tag_expr_step(),
            }
        }
    }

    /// Tag a single expression-region token (type annotations in `let`, casts `as Type`,
    /// turbofish `::<Type>`, `Buf<Type>::`, and unary `-`/`!`/`*`).
    fn tag_expr_step(&mut self) {
        let idx = self.pos;
        match self.toks[idx].kind.clone() {
            // `let [mut] name: Type = ...`
            TokenKind::Let => {
                self.pos += 1;
                self.eat(&TokenKind::Mut);
                if matches!(self.peek_kind(), Some(TokenKind::Ident(_)))
                    && self.peek_at(1) == Some(&TokenKind::Colon)
                {
                    self.pos += 2; // ident + `:`
                    self.tag_type();
                }
            }
            // Cast: `expr as Type`
            TokenKind::As => {
                self.pos += 1;
                self.tag_type();
            }
            // Turbofish: `::<Type, ...>`
            TokenKind::ColonColon => {
                self.pos += 1;
                if self.peek_kind() == Some(&TokenKind::Lt) {
                    self.tag_type_args();
                }
            }
            // Typed `Buf<T>::new()` / `Buf<T>::zeros(n)` / `Buf<T>::with_cap(n)` in expr position
            TokenKind::Ident(ref name) if name == "Buf" && self.peek_at(1) == Some(&TokenKind::Lt) => {
                if self.looks_like_buf_generic_ctor(idx + 1) {
                    self.pos += 1; // `Buf`
                    self.tag_type_args();
                } else {
                    self.pos += 1;
                }
            }
            // Unary `!` is always unary in Flint
            TokenKind::Bang => {
                self.toks[idx].role = TokRole::UnaryOp;
                self.pos += 1;
            }
            // Unary `-` or `*` depends on whether the previous token ends a value
            TokenKind::Minus | TokenKind::Star => {
                if self.is_unary_position(idx) {
                    self.toks[idx].role = TokRole::UnaryOp;
                }
                self.pos += 1;
            }
            _ => {
                self.pos += 1;
            }
        }
    }

    fn looks_like_buf_generic_ctor(&self, lt_idx: usize) -> bool {
        // Scan balanced `< ... >` (handling `>>` as two `>`) and check whether `::` follows!
        let mut depth = 0isize;
        let mut i = lt_idx;
        while i < self.toks.len() {
            match self.toks[i].kind {
                TokenKind::Lt => depth += 1,
                TokenKind::Gt => {
                    depth -= 1;
                    if depth == 0 {
                        return self.toks.get(i + 1).map(|t| &t.kind) == Some(&TokenKind::ColonColon);
                    }
                }
                TokenKind::Shr => {
                    depth -= 2;
                    if depth <= 0 {
                        return depth == 0
                            && self.toks.get(i + 1).map(|t| &t.kind)
                                == Some(&TokenKind::ColonColon);
                    }
                }
                TokenKind::Ident(_)
                | TokenKind::Comma
                | TokenKind::ColonColon
                | TokenKind::LBracket
                | TokenKind::RBracket
                | TokenKind::Int(_)
                | TokenKind::LParen
                | TokenKind::RParen
                | TokenKind::Arrow
                | TokenKind::Fn
                | TokenKind::Extern
                | TokenKind::Str(_)
                | TokenKind::Colon
                | TokenKind::In
                | TokenKind::DotDot
                | TokenKind::DotDotEq => {}
                _ => return false,
            }
            i += 1;
        }
        false
    }

    fn is_unary_position(&self, idx: usize) -> bool {
        if idx == 0 {
            return true;
        }
        let prev = &self.toks[idx - 1];
        let curr = &self.toks[idx];
        let prev_ends_value = match prev.kind {
            TokenKind::Ident(_)
            | TokenKind::Int(_)
            | TokenKind::Float(_, _)
            | TokenKind::Byte(_)
            | TokenKind::Str(_)
            | TokenKind::True
            | TokenKind::False
            | TokenKind::RParen
            | TokenKind::RBracket
            | TokenKind::Question => true,
            TokenKind::RBrace => curr.gap_before.newlines == 0,
            TokenKind::Gt | TokenKind::Shr => {
                matches!(prev.role, TokRole::GenericGt | TokRole::GenericShr)
            }
            _ => false,
        };
        !prev_ends_value
    }
}

fn tag_tokens(toks: &mut [FmtTok]) {
    let mut tagger = Tagger::new(toks);
    tagger.tag_program();
}

// ---------------------------------------------------------------------------
// Brace Classification (Empty vs Single-Line vs Multi-Line)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BraceKind {
    Empty,
    SingleLine,
    MultiLine,
}

fn classify_braces(toks: &[FmtTok]) -> Vec<Option<BraceKind>> {
    let mut kinds = vec![None; toks.len()];
    let mut stack: Vec<usize> = Vec::new();

    for (i, tok) in toks.iter().enumerate() {
        match tok.kind {
            TokenKind::LBrace => stack.push(i),
            TokenKind::RBrace => {
                if let Some(open) = stack.pop() {
                    let has_comments_inside = toks[open + 1..=i].iter().any(|t| {
                        t.gap_before.inline_comment.is_some()
                            || !t.gap_before.leading_comments.is_empty()
                    });
                    let has_newlines_inside =
                        toks[open + 1..=i].iter().any(|t| t.gap_before.newlines > 0);

                    let bk = if open + 1 == i && !has_comments_inside {
                        BraceKind::Empty
                    } else if !has_newlines_inside && !has_comments_inside {
                        BraceKind::SingleLine
                    } else {
                        BraceKind::MultiLine
                    };
                    kinds[open] = Some(bk);
                    kinds[i] = Some(bk);
                }
            }
            _ => {}
        }
    }

    kinds
}

// ---------------------------------------------------------------------------
// Spacing Rules
// ---------------------------------------------------------------------------

fn needs_space(prev: &FmtTok, curr: &FmtTok) -> bool {
    // Empty `{}` has no internal space.
    if prev.kind == TokenKind::LBrace && curr.kind == TokenKind::RBrace {
        return false;
    }

    // No space around `.`, `::`, `..`, `..=`.
    if matches!(
        prev.kind,
        TokenKind::Dot | TokenKind::ColonColon | TokenKind::DotDot | TokenKind::DotDotEq
    ) || matches!(
        curr.kind,
        TokenKind::Dot | TokenKind::ColonColon | TokenKind::DotDot | TokenKind::DotDotEq
    ) {
        return false;
    }

    // No space after `@`.
    if prev.kind == TokenKind::At {
        return false;
    }

    // No space after unary prefix operators (`-x`, `!flag`, `*ptr`).
    if prev.role == TokRole::UnaryOp {
        return false;
    }

    // No space before postfix `?`, `,`, `;`, `:`.
    if matches!(
        curr.kind,
        TokenKind::Question | TokenKind::Comma | TokenKind::Semi | TokenKind::Colon
    ) {
        return false;
    }

    // Generic angle brackets: no space before/after `<`, no space before `>`/`>>`.
    if curr.role == TokRole::GenericLt || prev.role == TokRole::GenericLt {
        return false;
    }
    if matches!(curr.role, TokRole::GenericGt | TokRole::GenericShr) {
        return false;
    }
    if matches!(prev.role, TokRole::GenericGt | TokRole::GenericShr) {
        return !matches!(
            curr.kind,
            TokenKind::LParen
                | TokenKind::RParen
                | TokenKind::LBracket
                | TokenKind::RBracket
                | TokenKind::Comma
                | TokenKind::Colon
                | TokenKind::ColonColon
                | TokenKind::Semi
                | TokenKind::Dot
                | TokenKind::Question
        );
    }

    // No space after `(` or `[`, and no space before `)` or `]`.
    if matches!(prev.kind, TokenKind::LParen | TokenKind::LBracket) {
        return false;
    }
    if matches!(curr.kind, TokenKind::RParen | TokenKind::RBracket) {
        return false;
    }

    // No space after `]` of an array type `[N]T`.
    if prev.role == TokRole::ArrayTypeRBracket {
        return false;
    }

    // Space before `(` only after keywords/operators/punctuation (not after call/variant/fn-ptr targets).
    if curr.kind == TokenKind::LParen {
        return !matches!(
            prev.kind,
            TokenKind::Ident(_)
                | TokenKind::Fn
                | TokenKind::Spawn
                | TokenKind::RParen
                | TokenKind::RBracket
                | TokenKind::Question
        );
    }

    // Space before `[` only when starting an array literal or array type (not indexing).
    if curr.kind == TokenKind::LBracket {
        return !matches!(
            prev.kind,
            TokenKind::Ident(_) | TokenKind::RParen | TokenKind::RBracket | TokenKind::Question
        );
    }

    // Single-line `{ ... }` has internal space after `{` and before `}`.
    if prev.kind == TokenKind::LBrace || curr.kind == TokenKind::RBrace {
        return true;
    }

    // Before `{`: no space directly after `(` or `[`.
    if curr.kind == TokenKind::LBrace {
        return !matches!(prev.kind, TokenKind::LParen | TokenKind::LBracket);
    }

    // Default: single space (covers keywords, identifiers, literals, binary ops, `,`, `;`, `:`, `->`, `=>`, `=`, `}` followed by token).
    true
}

// ---------------------------------------------------------------------------
// Emitter (Line-Breaking, 2-Space Indentation, Comments & Blank Lines)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct DelimFrame {
    kind: DelimKind,
    close_indent: usize,
    inner_indent: usize,
    opened_on_line: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DelimKind {
    Brace,
    Paren,
    Bracket,
}

fn is_contract_kw(kind: &TokenKind) -> bool {
    matches!(
        kind,
        TokenKind::Requires | TokenKind::Ensures | TokenKind::Invariant | TokenKind::Decreases
    )
}

fn is_continuation_starter(tok: &FmtTok) -> bool {
    if matches!(
        tok.role,
        TokRole::UnaryOp | TokRole::GenericLt | TokRole::GenericGt | TokRole::GenericShr
    ) {
        return false;
    }
    matches!(
        tok.kind,
        TokenKind::Dot
            | TokenKind::OrOr
            | TokenKind::AndAnd
            | TokenKind::Pipe
            | TokenKind::Caret
            | TokenKind::Amp
            | TokenKind::EqEq
            | TokenKind::BangEq
            | TokenKind::Lt
            | TokenKind::Le
            | TokenKind::Gt
            | TokenKind::Ge
            | TokenKind::Shl
            | TokenKind::Shr
            | TokenKind::Plus
            | TokenKind::Minus
            | TokenKind::Star
            | TokenKind::Slash
            | TokenKind::Percent
            | TokenKind::As
            | TokenKind::Question
    )
}

fn is_unfinished_line_ender(tok: &FmtTok) -> bool {
    if matches!(tok.role, TokRole::GenericGt | TokRole::GenericShr) {
        return false;
    }
    matches!(
        tok.kind,
        TokenKind::Eq
            | TokenKind::Arrow
            | TokenKind::FatArrow
            | TokenKind::OrOr
            | TokenKind::AndAnd
            | TokenKind::Pipe
            | TokenKind::Caret
            | TokenKind::Amp
            | TokenKind::EqEq
            | TokenKind::BangEq
            | TokenKind::Lt
            | TokenKind::Le
            | TokenKind::Gt
            | TokenKind::Ge
            | TokenKind::Shl
            | TokenKind::Shr
            | TokenKind::Plus
            | TokenKind::Minus
            | TokenKind::Star
            | TokenKind::Slash
            | TokenKind::Percent
            | TokenKind::DotDot
            | TokenKind::DotDotEq
    )
}

fn is_stmt_or_item_starter(tok: &FmtTok) -> bool {
    if tok.role == TokRole::ItemAttrAt {
        return true;
    }
    matches!(
        tok.kind,
        TokenKind::Pub
            | TokenKind::Use
            | TokenKind::Fn
            | TokenKind::Spec
            | TokenKind::Extern
            | TokenKind::Struct
            | TokenKind::Linear
            | TokenKind::Enum
            | TokenKind::Impl
            | TokenKind::Const
            | TokenKind::Theorem
            | TokenKind::Lemma
            | TokenKind::Test
            | TokenKind::Let
            | TokenKind::While
            | TokenKind::For
            | TokenKind::If
            | TokenKind::Return
            | TokenKind::Break
            | TokenKind::Continue
            | TokenKind::Defer
            | TokenKind::Scope
            | TokenKind::Spawn
            | TokenKind::Provide
            | TokenKind::Check
            | TokenKind::Assert
            | TokenKind::UseLemma
            | TokenKind::ByCases
            | TokenKind::Label(_)
    )
}

fn push_indent(out: &mut String, level: usize) {
    for _ in 0..(level * 2) {
        out.push(' ');
    }
}

fn emit_formatted(toks: &[FmtTok], eof_gap: &GapTrivia, brace_kinds: &[Option<BraceKind>]) -> String {
    let mut out = String::with_capacity(toks.len() * 6);
    let mut stack: Vec<DelimFrame> = Vec::new();
    let mut out_line: usize = 0;
    let mut cur_line_indent: usize = 0;
    let mut cur_line_started_with_cont_assign: bool = false;
    let mut brace_depth: usize = 0;
    // When inside `requires`/`ensures`/`invariant`/`decreases`, records the `brace_depth` of the enclosing header.
    let mut contract_brace_depth: Option<usize> = None;

    for i in 0..toks.len() {
        let tok = &toks[i];
        let prev = if i > 0 { Some(&toks[i - 1]) } else { None };
        let prev_brace_kind = if i > 0 { brace_kinds[i - 1] } else { None };
        let curr_brace_kind = brace_kinds[i];

        let gap = &tok.gap_before;
        let has_gap_comments = gap.inline_comment.is_some() || !gap.leading_comments.is_empty();

        // 1. Emit inline trailing comment on the previous line (if any).
        if let Some(ref ic) = gap.inline_comment {
            out.push_str("  ");
            out.push_str(ic);
        }

        // 2. Decide whether `tok` starts a new line.
        let mut start_new_line = if i == 0 || has_gap_comments {
            true
        } else {
            let p = prev.unwrap();
            let force_same_line =
                // Forced attachment: `} else` (for multi-line/empty blocks) and `} proof`.
                (p.kind == TokenKind::RBrace
                    && (tok.kind == TokenKind::Proof
                        || (tok.kind == TokenKind::Else
                            && (prev_brace_kind != Some(BraceKind::SingleLine)
                                || gap.newlines == 0))))
                // Empty `{}` always stays on one line.
                || (p.kind == TokenKind::LBrace
                    && tok.kind == TokenKind::RBrace
                    && prev_brace_kind == Some(BraceKind::Empty));

            if force_same_line {
                false
            } else {
                let force_break =
                    // Multi-line `{` always breaks after `{`.
                    (p.kind == TokenKind::LBrace && prev_brace_kind == Some(BraceKind::MultiLine))
                    // Multi-line `}` always starts on its own line.
                    || (tok.kind == TokenKind::RBrace && curr_brace_kind == Some(BraceKind::MultiLine))
                    // Item attributes always end their line before the next attribute or item.
                    || p.role == TokRole::ItemAttrEnd
                    // Contract clauses (`requires`/`ensures`/`invariant`/`decreases`) start on their own line.
                    || is_contract_kw(&tok.kind)
                    // Opening `{` right after contract clauses starts on its own line.
                    || (tok.kind == TokenKind::LBrace
                        && contract_brace_depth == Some(brace_depth)
                        && !matches!(curr_brace_kind, Some(BraceKind::SingleLine | BraceKind::Empty)))
                    // Multi-line `}` followed directly by a new statement/item breaks to a new line.
                    || (p.kind == TokenKind::RBrace
                        && prev_brace_kind == Some(BraceKind::MultiLine)
                        && is_stmt_or_item_starter(tok));

                force_break || gap.newlines > 0
            }
        };

        // Never start line 0 with an extra `\n` unless leading comments precede tok 0.
        if i == 0 && gap.leading_comments.is_empty() {
            start_new_line = false;
        }

        // Determine blank-line stripping immediately after `{` or immediately before `}`.
        let prev_is_multiline_lbrace =
            prev.is_some_and(|p| p.kind == TokenKind::LBrace) && prev_brace_kind == Some(BraceKind::MultiLine);
        let curr_is_multiline_rbrace =
            tok.kind == TokenKind::RBrace && curr_brace_kind == Some(BraceKind::MultiLine);

        // 3. Emit standalone leading comments before `tok`.
        if !gap.leading_comments.is_empty() {
            let base_indent = stack.last().map_or(0, |f| f.inner_indent);
            let indent_for_contract = (is_contract_kw(&tok.kind)
                && contract_brace_depth.is_none_or(|d| d == brace_depth))
                || (contract_brace_depth == Some(brace_depth)
                    && tok.kind != TokenKind::LBrace
                    && !curr_is_multiline_rbrace);
            let comment_indent = if indent_for_contract {
                base_indent + 1
            } else {
                base_indent
            };

            for (ci, c) in gap.leading_comments.iter().enumerate() {
                if i > 0 || ci > 0 {
                    out.push('\n');
                    out_line += 1;
                }
                let suppress_blank = ci == 0 && prev_is_multiline_lbrace;
                if c.blank_before && !suppress_blank && (i > 0 || ci > 0) {
                    out.push('\n');
                    out_line += 1;
                }
                push_indent(&mut out, comment_indent);
                out.push_str(&c.text);
            }
            start_new_line = true;
        }

        // 4. Emit newline + indentation (or space) before `tok`.
        if i == 0 {
            if !gap.leading_comments.is_empty() {
                out.push('\n');
                out_line += 1;
                if gap.blank_before_tok {
                    out.push('\n');
                    out_line += 1;
                }
            }
            cur_line_indent = 0;
            cur_line_started_with_cont_assign = false;
        } else if start_new_line {
            out.push('\n');
            out_line += 1;

            let suppress_blank = (prev_is_multiline_lbrace && gap.leading_comments.is_empty())
                || curr_is_multiline_rbrace;
            if gap.blank_before_tok && !suppress_blank {
                out.push('\n');
                out_line += 1;
            }

            // Update contract state if `{` opens the body at the contract's brace depth.
            if tok.kind == TokenKind::LBrace && contract_brace_depth == Some(brace_depth) {
                contract_brace_depth = None;
            }

            // Compute indentation for this new line.
            let line_indent = compute_line_indent(
                tok,
                prev,
                curr_brace_kind,
                &stack,
                brace_depth,
                contract_brace_depth,
            );
            cur_line_indent = line_indent;
            cur_line_started_with_cont_assign = contract_brace_depth.is_none()
                && prev.is_some_and(|p| matches!(p.kind, TokenKind::Eq | TokenKind::FatArrow))
                && !matches!(tok.kind, TokenKind::RBrace | TokenKind::RParen | TokenKind::RBracket);
            push_indent(&mut out, line_indent);
        } else if let Some(p) = prev {
            // Same line: emit 0 or 1 space.
            if tok.kind == TokenKind::LBrace && contract_brace_depth == Some(brace_depth) {
                contract_brace_depth = None;
            }
            if needs_space(p, tok) {
                out.push(' ');
            }
        }

        // 5. Update contract state when entering a contract clause.
        if is_contract_kw(&tok.kind) && contract_brace_depth.is_none() {
            contract_brace_depth = Some(brace_depth);
        }

        // 6. Emit the exact raw token text.
        out.push_str(&tok.raw);

        // 7. Update delimiter stack and brace depth.
        match tok.kind {
            TokenKind::LBrace => {
                brace_depth += 1;
                if curr_brace_kind == Some(BraceKind::MultiLine) {
                    let base = stack.last().map_or(0, |f| f.inner_indent);
                    let (close_indent, inner_indent) =
                        if let Some(top) = stack.last().filter(|f| f.opened_on_line == out_line) {
                            (top.close_indent, top.inner_indent)
                        } else if cur_line_started_with_cont_assign {
                            (cur_line_indent, cur_line_indent + 1)
                        } else {
                            (base, base + 1)
                        };
                    stack.push(DelimFrame {
                        kind: DelimKind::Brace,
                        close_indent,
                        inner_indent,
                        opened_on_line: out_line,
                    });
                }
            }
            TokenKind::RBrace => {
                brace_depth = brace_depth.saturating_sub(1);
                if curr_brace_kind == Some(BraceKind::MultiLine) {
                    if let Some(pos) = stack.iter().rposition(|f| f.kind == DelimKind::Brace) {
                        stack.truncate(pos);
                    }
                }
            }
            TokenKind::LParen => {
                let (close_indent, inner_indent) =
                    if let Some(top) = stack.last().filter(|f| f.opened_on_line == out_line) {
                        (top.close_indent, top.inner_indent)
                    } else {
                        (cur_line_indent, cur_line_indent + 1)
                    };
                stack.push(DelimFrame {
                    kind: DelimKind::Paren,
                    close_indent,
                    inner_indent,
                    opened_on_line: out_line,
                });
            }
            TokenKind::RParen => {
                if let Some(pos) = stack.iter().rposition(|f| f.kind == DelimKind::Paren) {
                    stack.truncate(pos);
                }
            }
            TokenKind::LBracket => {
                let (close_indent, inner_indent) =
                    if let Some(top) = stack.last().filter(|f| f.opened_on_line == out_line) {
                        (top.close_indent, top.inner_indent)
                    } else {
                        (cur_line_indent, cur_line_indent + 1)
                    };
                stack.push(DelimFrame {
                    kind: DelimKind::Bracket,
                    close_indent,
                    inner_indent,
                    opened_on_line: out_line,
                });
            }
            TokenKind::RBracket => {
                if let Some(pos) = stack.iter().rposition(|f| f.kind == DelimKind::Bracket) {
                    stack.truncate(pos);
                }
            }
            _ => {}
        }
    }

    // 8. Emit EOF trivia (trailing inline comment and/or trailing standalone comments).
    if let Some(ref ic) = eof_gap.inline_comment {
        out.push_str("  ");
        out.push_str(ic);
    }
    if !eof_gap.leading_comments.is_empty() {
        for c in &eof_gap.leading_comments {
            out.push('\n');
            if c.blank_before {
                out.push('\n');
            }
            out.push_str(&c.text);
        }
    }
    out.push('\n');
    out
}

fn compute_line_indent(
    tok: &FmtTok,
    prev: Option<&FmtTok>,
    curr_brace_kind: Option<BraceKind>,
    stack: &[DelimFrame],
    brace_depth: usize,
    contract_brace_depth: Option<usize>,
) -> usize {
    // Closing delimiters align with their matching opener's `close_indent`.
    if tok.kind == TokenKind::RBrace && curr_brace_kind == Some(BraceKind::MultiLine) {
        return stack
            .iter()
            .rev()
            .find(|f| f.kind == DelimKind::Brace)
            .map_or(0, |f| f.close_indent);
    }
    if tok.kind == TokenKind::RParen {
        return stack
            .iter()
            .rev()
            .find(|f| f.kind == DelimKind::Paren)
            .map_or(0, |f| f.close_indent);
    }
    if tok.kind == TokenKind::RBracket {
        return stack
            .iter()
            .rev()
            .find(|f| f.kind == DelimKind::Bracket)
            .map_or(0, |f| f.close_indent);
    }

    let base = stack.last().map_or(0, |f| f.inner_indent);

    // Contract clause keyword (`requires`, `ensures`, `invariant`, `decreases`): +1 under header.
    if is_contract_kw(&tok.kind) {
        return base + 1;
    }

    // Wrapped continuation inside a contract clause.
    if contract_brace_depth == Some(brace_depth) {
        let has_open_non_brace = stack
            .iter()
            .rev()
            .take_while(|f| f.kind != DelimKind::Brace)
            .any(|f| matches!(f.kind, DelimKind::Paren | DelimKind::Bracket));
        return if has_open_non_brace {
            base
        } else {
            base + 2
        };
    }

    // Opening `{` on its own line (after contracts or multi-line condition) aligns at `base`.
    if tok.kind == TokenKind::LBrace {
        return base;
    }

    // Expression continuation lines (leading binary op / `.` / `as` or previous line ended with op).
    if is_continuation_starter(tok) || prev.is_some_and(is_unfinished_line_ender) {
        return base + 1;
    }

    base
}
