//! Shared zero-dependency lexer for `flint-check-proof --source`.
//!
//! Used uniformly by declaration/VC parsing (`parse_decl.rs`), import extraction (`mod.rs`),
//! duplicate/collision checking (`dups.rs`), and call-graph analysis (`callgraph.rs`).
//! Matches `flint-syntax/src/lexer.rs`:
//! - Only `// ...` line comments (Flint has NO `/* ... */` block comments; `/*` is rejected).
//! - Byte literals `b'x'` / `b'\n'` / `b'\xNN'` -> `Tok::Byte` (typed `u8`, unlike an integer literal).
//! - Loop labels `'ident` -> `Tok::Label` (never mis-lexed as character literals).
//! - Raw strings `r"..."`, `r#"..."#` and escaped strings `"..."` -> `Tok::Str(String)`.

use crate::BigInt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Tok {
    Ident(String),
    Label(String),
    Byte(u8), Int(BigInt),
    Float,
    Str(String),
    At,
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Colon,
    ColonColon,
    Semi,
    Dot,
    DotDot,
    DotDotEq,
    Arrow,
    FatArrow,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    EqEq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    AndAnd,
    OrOr,
    Bang,
    Amp,
    Pipe,
    Caret,
    Question,
    Shl,
    Shr,
    Eq,
    Unknown(char),
    Eof,
}

#[derive(Clone, Debug)]
pub(super) struct LexItem {
    pub(super) tok: Tok,
    pub(super) line: usize,
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn parse_byte_char(b: &[u8], i: &mut usize) -> Result<u8, String> {
    if *i >= b.len() {
        return Err("source-binding FAIL: unterminated byte literal".into());
    }
    if b[*i] == b'\\' {
        *i += 1;
        if *i >= b.len() {
            return Err("source-binding FAIL: unterminated byte escape".into());
        }
        let val = match b[*i] {
            b'n' => { *i += 1; b'\n' }
            b'r' => { *i += 1; b'\r' }
            b't' => { *i += 1; b'\t' }
            b'0' => { *i += 1; 0 }
            b'\\' => { *i += 1; b'\\' }
            b'\'' => { *i += 1; b'\'' }
            b'"' => { *i += 1; b'"' }
            b'x' => {
                *i += 1;
                let (Some(hi), Some(lo)) = (b.get(*i).copied().and_then(hex_val), b.get(*i + 1).copied().and_then(hex_val)) else {
                    return Err("source-binding FAIL: invalid \\xNN byte escape".into());
                };
                *i += 2;
                (hi << 4) | lo
            }
            other => { *i += 1; other }
        };
        Ok(val)
    } else {
        let v = b[*i];
        *i += 1;
        Ok(v)
    }
}

pub(super) fn lex_with_lines(src: &str) -> Result<Vec<LexItem>, String> {
    lex_all(src, &mut Vec::new())
}

/// The first byte of a token, and the byte after it.
type Span = (usize, usize);

/// The tokens with no `Eof`, and the bytes of `src` that each one has.
pub(super) fn lex_with_spans(src: &str) -> Result<(Vec<Tok>, Vec<Span>), String> {
    let mut spans = Vec::new();
    let toks = lex_all(src, &mut spans)?;
    let toks: Vec<Tok> = toks.into_iter().map(|t| t.tok).filter(|t| *t != Tok::Eof).collect();
    if toks.len() != spans.len() {
        return Err("source-binding FAIL: a token has no position".into());
    }
    Ok((toks, spans))
}

fn lex_all(src: &str, spans: &mut Vec<Span>) -> Result<Vec<LexItem>, String> {
    let b = src.as_bytes();
    let (mut i, mut line, mut out) = (0usize, 1usize, Vec::new());
    // Each turn of the loop makes one token, or none.
    let mut from = 0;
    while i < b.len() {
        if out.len() > spans.len() {
            spans.push((from, i));
        }
        from = i;
        let c = b[i];
        if c == b'\n' {
            line += 1;
            i += 1;
            continue;
        }
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if c == b'/' && b.get(i + 1) == Some(&b'/') {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if c == b'/' && b.get(i + 1) == Some(&b'*') {
            return Err(format!(
                "source-binding FAIL: unsupported `/*` at line {line} (Flint has no block comments)"
            ));
        }

        // Byte literal `b'x'` / `b'\n'` / `b'\xNN'` (matches flint-syntax/src/lexer.rs)
        if c == b'b' && b.get(i + 1) == Some(&b'\'') {
            i += 2;
            let val = parse_byte_char(b, &mut i)?;
            if b.get(i) != Some(&b'\'') {
                return Err(format!("source-binding FAIL: unterminated byte literal at line {line}"));
            }
            i += 1;
            out.push(LexItem { tok: Tok::Byte(val), line });
            continue;
        }

        // Loop label `'ident` (matches flint-syntax/src/lexer.rs)
        if c == b'\'' {
            if b.get(i + 1).is_some_and(|&x| x.is_ascii_alphabetic() || x == b'_') {
                i += 1;
                let st = i;
                while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                    i += 1;
                }
                out.push(LexItem { tok: Tok::Label(src[st..i].to_string()), line });
                continue;
            }
            return Err(format!("source-binding FAIL: unexpected `'` at line {line}"));
        }

        // Raw string literal `r"..."`, `r#"..."#`, etc.
        if c == b'r' && matches!(b.get(i + 1), Some(b'"' | b'#')) {
            let mut j = i + 1;
            let mut hashes = 0usize;
            while b.get(j) == Some(&b'#') {
                hashes += 1;
                j += 1;
            }
            if b.get(j) == Some(&b'"') {
                let start_line = line;
                j += 1;
                let content_start = j;
                let mut found = None;
                while j < b.len() {
                    if b[j] == b'\n' {
                        line += 1;
                    }
                    if b[j] == b'"'
                        && j + 1 + hashes <= b.len()
                        && b[j + 1..j + 1 + hashes].iter().all(|&x| x == b'#')
                    {
                        found = Some((j, j + 1 + hashes));
                        break;
                    }
                    j += 1;
                }
                let Some((content_end, next_i)) = found else {
                    return Err(format!("source-binding FAIL: unterminated raw string at line {start_line}"));
                };
                i = next_i;
                out.push(LexItem { tok: Tok::Str(src[content_start..content_end].to_string()), line: start_line });
                continue;
            }
        }

        // Escaped string literal `"..."`
        if c == b'"' {
            let start_line = line;
            i += 1;
            let mut s = String::new();
            let mut closed = false;
            while i < b.len() {
                if b[i] == b'\n' {
                    line += 1;
                }
                if b[i] == b'\\' {
                    i += 1;
                    if i >= b.len() {
                        break;
                    }
                    if b[i] == b'\n' {
                        line += 1;
                    }
                    match b[i] {
                        b'n' => s.push('\n'),
                        b't' => s.push('\t'),
                        b'r' => s.push('\r'),
                        b'\\' => s.push('\\'),
                        b'"' => s.push('"'),
                        other => s.push(other as char),
                    }
                    i += 1;
                    continue;
                }
                if b[i] == b'"' {
                    i += 1;
                    closed = true;
                    break;
                }
                let ch = src[i..].chars().next().unwrap();
                s.push(ch);
                i += ch.len_utf8();
            }
            if !closed {
                return Err(format!("source-binding FAIL: unterminated string literal at line {start_line}"));
            }
            out.push(LexItem { tok: Tok::Str(s), line: start_line });
            continue;
        }

        // Integer & float literals (hex, binary, octal, decimal, float)
        if c.is_ascii_digit() {
            let st = i;
            if c == b'0' && matches!(b.get(i + 1), Some(b'x' | b'X')) {
                i += 2;
                let mut acc = BigInt::zero();
                let sixteen = BigInt::from_i128(16);
                while i < b.len() && (b[i].is_ascii_hexdigit() || b[i] == b'_') {
                    if b[i] != b'_' {
                        let d = hex_val(b[i]).unwrap();
                        acc = acc.mul(&sixteen).add(&BigInt::from_i128(d as i128));
                    }
                    i += 1;
                }
                out.push(LexItem { tok: Tok::Int(acc), line });
                continue;
            }
            if c == b'0' && matches!(b.get(i + 1), Some(b'b' | b'B')) {
                i += 2;
                let mut acc = BigInt::zero();
                let two = BigInt::from_i128(2);
                while i < b.len() && matches!(b[i], b'0' | b'1' | b'_') {
                    if b[i] != b'_' {
                        acc = acc.mul(&two).add(&BigInt::from_i128((b[i] - b'0') as i128));
                    }
                    i += 1;
                }
                out.push(LexItem { tok: Tok::Int(acc), line });
                continue;
            }
            if c == b'0' && matches!(b.get(i + 1), Some(b'o' | b'O')) {
                i += 2;
                let mut acc = BigInt::zero();
                let eight = BigInt::from_i128(8);
                while i < b.len() && ((b'0'..=b'7').contains(&b[i]) || b[i] == b'_') {
                    if b[i] != b'_' {
                        acc = acc.mul(&eight).add(&BigInt::from_i128((b[i] - b'0') as i128));
                    }
                    i += 1;
                }
                out.push(LexItem { tok: Tok::Int(acc), line });
                continue;
            }
            while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'_') {
                i += 1;
            }
            let mut is_float = false;
            if b.get(i) == Some(&b'.') && b.get(i + 1).is_some_and(u8::is_ascii_digit) {
                is_float = true;
                i += 1;
                while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'_') {
                    i += 1;
                }
            }
            if matches!(b.get(i), Some(b'e' | b'E')) {
                let mut j = i + 1;
                if matches!(b.get(j), Some(b'+' | b'-')) {
                    j += 1;
                }
                if b.get(j).is_some_and(u8::is_ascii_digit) {
                    is_float = true;
                    i = j;
                    while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'_') {
                        i += 1;
                    }
                }
            }
            if b.get(i..i + 3) == Some(b"f32") || b.get(i..i + 3) == Some(b"f64") {
                is_float = true;
                i += 3;
            }
            if is_float {
                out.push(LexItem { tok: Tok::Float, line });
                continue;
            }
            let digits: String = src[st..i].chars().filter(|&ch| ch != '_').collect();
            out.push(LexItem { tok: Tok::Int(BigInt::parse(&digits)?), line });
            continue;
        }

        // Identifiers
        if c.is_ascii_alphabetic() || c == b'_' {
            let st = i;
            // No source has `$` in a name (`modules::load` makes sure): it is only in full names.
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_' || b[i] == b'$') {
                i += 1;
            }
            out.push(LexItem { tok: Tok::Ident(src[st..i].to_string()), line });
            continue;
        }

        // Multi-char and single-char punctuation/operators
        let two = (c, b.get(i + 1).copied().unwrap_or(0));
        let tok = match two {
            (b'.', b'.') if b.get(i + 2) == Some(&b'=') => { i += 3; Tok::DotDotEq }
            (b'.', b'.') => { i += 2; Tok::DotDot }
            (b'=', b'>') => { i += 2; Tok::FatArrow }
            (b'-', b'>') => { i += 2; Tok::Arrow }
            (b'=', b'=') => { i += 2; Tok::EqEq }
            (b'!', b'=') => { i += 2; Tok::Ne }
            (b'<', b'=') => { i += 2; Tok::Le }
            (b'>', b'=') => { i += 2; Tok::Ge }
            (b'&', b'&') => { i += 2; Tok::AndAnd }
            (b'|', b'|') => { i += 2; Tok::OrOr }
            (b'<', b'<') => { i += 2; Tok::Shl }
            (b'>', b'>') => { i += 2; Tok::Shr }
            (b':', b':') => { i += 2; Tok::ColonColon }
            _ => {
                i += 1;
                match c {
                    b'@' => Tok::At,
                    b'(' => Tok::LParen,
                    b')' => Tok::RParen,
                    b'{' => Tok::LBrace,
                    b'}' => Tok::RBrace,
                    b'[' => Tok::LBracket,
                    b']' => Tok::RBracket,
                    b',' => Tok::Comma,
                    b':' => Tok::Colon,
                    b';' => Tok::Semi,
                    b'.' => Tok::Dot,
                    b'+' => Tok::Plus,
                    b'-' => Tok::Minus,
                    b'*' => Tok::Star,
                    b'/' => Tok::Slash,
                    b'%' => Tok::Percent,
                    b'<' => Tok::Lt,
                    b'>' => Tok::Gt,
                    b'!' => Tok::Bang,
                    b'&' => Tok::Amp,
                    b'|' => Tok::Pipe,
                    b'^' => Tok::Caret,
                    b'?' => Tok::Question,
                    b'=' => Tok::Eq,
                    _ => Tok::Unknown(c as char),
                }
            }
        };
        out.push(LexItem { tok, line });
    }
    if out.len() > spans.len() {
        spans.push((from, i));
    }
    out.push(LexItem { tok: Tok::Eof, line });
    Ok(out)
}

/// For a `spec fn` with no body, the position after it. `i` is the position of its `fn`.
///
/// Each pass over the tokens uses this, so that no pass takes the body of the next item for it.
pub(super) fn end_of_spec_without_body(toks: &[Tok], i: usize) -> Option<usize> {
    let word = |i: usize, w: &str| matches!(toks.get(i), Some(Tok::Ident(s)) if s == w);
    if !word(i, "fn") || !matches!(toks.get(i + 1), Some(Tok::Ident(_))) || toks.get(i + 2) != Some(&Tok::LParen) {
        return None;
    }
    let mut p = i + 3;
    while toks.get(p)? != &Tok::RParen {
        if matches!(toks.get(p), Some(Tok::LParen | Tok::LBrace | Tok::Eof)) {
            return None;
        }
        p += 1;
    }
    if toks.get(p + 1) != Some(&Tok::Arrow) || !matches!(toks.get(p + 2), Some(Tok::Ident(_))) {
        return None;
    }
    p += 3;
    if word(p, "with") && toks.get(p + 1) == Some(&Tok::LBrace) && toks.get(p + 2) == Some(&Tok::RBrace) {
        p += 3;
    }
    if toks.get(p) == Some(&Tok::Semi) {
        return Some(p + 1);
    }
    let goes_on = toks.get(p) == Some(&Tok::LBrace)
        || ["with", "requires", "ensures", "decreases"].iter().any(|w| word(p, w));
    (!goes_on).then_some(p)
}

pub(super) fn lex(src: &str) -> Result<Vec<Tok>, String> {
    Ok(lex_with_lines(src)?.into_iter().map(|it| it.tok).collect())
}
