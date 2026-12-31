use flint_core::{Diag, Span};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenKind {
    // Keywords
    Pub,
    Impl,
    Const,
    Defer,
    Spec,
    Fn,
    Extern,
    Use,
    Struct,
    Linear,
    Enum,
    Match,
    Let,
    Mut,
    Inout,
    Move,
    With,
    Requires,
    Ensures,
    Invariant,
    Decreases,
    Proof,
    Theorem,
    Lemma,
    Forall,
    Assert,
    UseLemma,
    ByCases,
    Sorry,
    While,
    For,
    In,
    Break,
    Continue,
    If,
    Else,
    Return,
    Scope,
    Spawn,
    Test,
    Provide,
    Check,
    True,
    False,
    As,

    // Literals & identifiers
    Ident(String),
    Label(String),
    Int(u128),
    /// IEEE-754 `f64` bits + optional suffix (`Some(true)` = `f32`, `Some(false)` = `f64`, `None` = unsuffixed)
    Float(u64, Option<bool>),
    Byte(u8),
    Str(String),

    // Punctuation & operators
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
    Amp,
    Pipe,
    Caret,
    Shl,
    Shr,
    Eq,
    EqEq,
    BangEq,
    Lt,
    Le,
    Gt,
    Ge,
    AndAnd,
    OrOr,
    Bang,
    Question,

    Eof,
}

impl TokenKind {
    /// Human-readable token description for parser diagnostics.
    pub fn display(&self) -> String {
        match self {
            TokenKind::Pub => "`pub`".to_string(),
            TokenKind::Impl => "`impl`".to_string(),
            TokenKind::Const => "`const`".to_string(),
            TokenKind::Defer => "`defer`".to_string(),
            TokenKind::Spec => "`spec`".to_string(),
            TokenKind::Fn => "`fn`".to_string(),
            TokenKind::Extern => "`extern`".to_string(),
            TokenKind::Use => "`use`".to_string(),
            TokenKind::Struct => "`struct`".to_string(),
            TokenKind::Linear => "`linear`".to_string(),
            TokenKind::Enum => "`enum`".to_string(),
            TokenKind::Match => "`match`".to_string(),
            TokenKind::Let => "`let`".to_string(),
            TokenKind::Mut => "`mut`".to_string(),
            TokenKind::Inout => "`inout`".to_string(),
            TokenKind::Move => "`move`".to_string(),
            TokenKind::With => "`with`".to_string(),
            TokenKind::Requires => "`requires`".to_string(),
            TokenKind::Ensures => "`ensures`".to_string(),
            TokenKind::Invariant => "`invariant`".to_string(),
            TokenKind::Decreases => "`decreases`".to_string(),
            TokenKind::Proof => "`proof`".to_string(),
            TokenKind::Theorem => "`theorem`".to_string(),
            TokenKind::Lemma => "`lemma`".to_string(),
            TokenKind::Forall => "`forall`".to_string(),
            TokenKind::Assert => "`assert`".to_string(),
            TokenKind::UseLemma => "`use_lemma`".to_string(),
            TokenKind::ByCases => "`by_cases`".to_string(),
            TokenKind::Sorry => "`sorry`".to_string(),
            TokenKind::While => "`while`".to_string(),
            TokenKind::For => "`for`".to_string(),
            TokenKind::In => "`in`".to_string(),
            TokenKind::Break => "`break`".to_string(),
            TokenKind::Continue => "`continue`".to_string(),
            TokenKind::If => "`if`".to_string(),
            TokenKind::Else => "`else`".to_string(),
            TokenKind::Return => "`return`".to_string(),
            TokenKind::Scope => "`scope`".to_string(),
            TokenKind::Spawn => "`spawn`".to_string(),
            TokenKind::Test => "`test`".to_string(),
            TokenKind::Provide => "`provide`".to_string(),
            TokenKind::Check => "`check`".to_string(),
            TokenKind::True => "`true`".to_string(),
            TokenKind::False => "`false`".to_string(),
            TokenKind::As => "`as`".to_string(),
            TokenKind::Ident(s) => format!("`{s}`"),
            TokenKind::Label(s) => format!("`'{s}`"),
            TokenKind::Int(v) => format!("`{v}`"),
            TokenKind::Float(bits, _) => format!("`{}`", f64::from_bits(*bits)),
            TokenKind::Byte(b) => format!("byte `{b}`"),
            TokenKind::Str(_) => "string literal".to_string(),
            TokenKind::At => "`@`".to_string(),
            TokenKind::LParen => "`(`".to_string(),
            TokenKind::RParen => "`)`".to_string(),
            TokenKind::LBrace => "`{`".to_string(),
            TokenKind::RBrace => "`}`".to_string(),
            TokenKind::LBracket => "`[`".to_string(),
            TokenKind::RBracket => "`]`".to_string(),
            TokenKind::Comma => "`,`".to_string(),
            TokenKind::Colon => "`:`".to_string(),
            TokenKind::ColonColon => "`::`".to_string(),
            TokenKind::Semi => "`;`".to_string(),
            TokenKind::Dot => "`.`".to_string(),
            TokenKind::DotDot => "`..`".to_string(),
            TokenKind::DotDotEq => "`..=`".to_string(),
            TokenKind::Arrow => "`->`".to_string(),
            TokenKind::FatArrow => "`=>`".to_string(),
            TokenKind::Plus => "`+`".to_string(),
            TokenKind::Minus => "`-`".to_string(),
            TokenKind::Star => "`*`".to_string(),
            TokenKind::Slash => "`/`".to_string(),
            TokenKind::Percent => "`%`".to_string(),
            TokenKind::Amp => "`&`".to_string(),
            TokenKind::Pipe => "`|`".to_string(),
            TokenKind::Caret => "`^`".to_string(),
            TokenKind::Shl => "`<<`".to_string(),
            TokenKind::Shr => "`>>`".to_string(),
            TokenKind::Eq => "`=`".to_string(),
            TokenKind::EqEq => "`==`".to_string(),
            TokenKind::BangEq => "`!=`".to_string(),
            TokenKind::Lt => "`<`".to_string(),
            TokenKind::Le => "`<=`".to_string(),
            TokenKind::Gt => "`>`".to_string(),
            TokenKind::Ge => "`>=`".to_string(),
            TokenKind::AndAnd => "`&&`".to_string(),
            TokenKind::OrOr => "`||`".to_string(),
            TokenKind::Bang => "`!`".to_string(),
            TokenKind::Question => "`?`".to_string(),
            TokenKind::Eof => "end of file".to_string(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
    pub newline_before: bool,
}

pub fn lex(src: &str) -> Result<Vec<Token>, Diag> {
    lex_with_offset(src, 0)
}

pub fn lex_with_offset(src: &str, base_offset: usize) -> Result<Vec<Token>, Diag> {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut tokens = Vec::new();
    let mut saw_nl = false;
    let sp = |start: usize, end: usize| Span::new(base_offset + start, base_offset + end);

    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            if b == b'\n' {
                saw_nl = true;
            }
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }

        let start = i;
        let nl = saw_nl;
        saw_nl = false;

        // Byte literal b'x' or b'\n'
        if b == b'b' && i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
            i += 2;
            let val = parse_char_byte(bytes, &mut i, start, base_offset)?;
            if i >= bytes.len() || bytes[i] != b'\'' {
                return Err(Diag::error("F101", sp(start, i), "unterminated byte literal"));
            }
            i += 1;
            tokens.push(Token { kind: TokenKind::Byte(val), span: sp(start, i), newline_before: nl });
            continue;
        }

        // Loop label 'outer
        if b == b'\'' && i + 1 < bytes.len() && (bytes[i + 1].is_ascii_alphabetic() || bytes[i + 1] == b'_') {
            i += 1;
            let lbl_start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            tokens.push(Token {
                kind: TokenKind::Label(src[lbl_start..i].to_string()),
                span: sp(start, i),
                newline_before: nl,
            });
            continue;
        }

        // Raw string literal r"...", r#"..."#, r##"..."##
        if b == b'r' {
            let mut j = i + 1;
            let mut hashes = 0usize;
            while j < bytes.len() && bytes[j] == b'#' {
                hashes += 1;
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'"' {
                j += 1; // skip opening '"'
                let content_start = j;
                let mut found_end = None;
                while j < bytes.len() {
                    if bytes[j] == b'"' {
                        let mut k = 0;
                        while k < hashes && j + 1 + k < bytes.len() && bytes[j + 1 + k] == b'#' {
                            k += 1;
                        }
                        if k == hashes {
                            found_end = Some((j, j + 1 + hashes));
                            break;
                        }
                    }
                    j += 1;
                }
                let Some((content_end, next_i)) = found_end else {
                    return Err(Diag::error(
                        "F101",
                        sp(start, bytes.len()),
                        "unterminated raw string literal",
                    ));
                };
                let s = src[content_start..content_end].to_string();
                i = next_i;
                tokens.push(Token {
                    kind: TokenKind::Str(s),
                    span: sp(start, i),
                    newline_before: nl,
                });
                continue;
            }
        }

        // String literal "..."
        if b == b'"' {
            i += 1;
            let mut s = String::new();
            while i < bytes.len() && bytes[i] != b'"' {
                if bytes[i] == b'\\' {
                    i += 1;
                    if i >= bytes.len() {
                        return Err(Diag::error("F101", sp(start, i), "unterminated string"));
                    }
                    match bytes[i] {
                        b'n' => s.push('\n'),
                        b't' => s.push('\t'),
                        b'r' => s.push('\r'),
                        b'\\' => s.push('\\'),
                        b'"' => s.push('"'),
                        other => s.push(other as char),
                    }
                    i += 1;
                } else {
                    let ch = src[i..].chars().next().unwrap();
                    s.push(ch);
                    i += ch.len_utf8();
                }
            }
            if i >= bytes.len() {
                return Err(Diag::error("F101", sp(start, i), "unterminated string literal"));
            }
            i += 1;
            tokens.push(Token { kind: TokenKind::Str(s), span: sp(start, i), newline_before: nl });
            continue;
        }

        // Hex (`0x...`), binary (`0b...`), or octal (`0o...`) integer literal
        if b == b'0' && i + 1 < bytes.len() && matches!(bytes[i + 1], b'x' | b'X' | b'b' | b'B' | b'o' | b'O') {
            let prefix = bytes[i + 1];
            let (radix, label, prefix_str): (u32, &str, &str) = match prefix {
                b'x' | b'X' => (16, "hex", "0x"),
                b'b' | b'B' => (2, "binary", "0b"),
                _ => (8, "octal", "0o"),
            };
            i += 2;
            let digits_start = i;
            while i < bytes.len()
                && (bytes[i] == b'_'
                    || match radix {
                        16 => bytes[i].is_ascii_hexdigit(),
                        2 => bytes[i] == b'0' || bytes[i] == b'1',
                        _ => (b'0'..=b'7').contains(&bytes[i]),
                    })
            {
                i += 1;
            }
            let raw: String = src[digits_start..i].chars().filter(|c| *c != '_').collect();
            let val = if raw.is_empty() {
                return Err(Diag::error(
                    "F101",
                    sp(start, i),
                    format!("invalid {label} integer `{prefix_str}{raw}`"),
                ));
            } else {
                u128::from_str_radix(&raw, radix).map_err(|_| {
                    Diag::error(
                        "F101",
                        sp(start, i),
                        format!("invalid or overflowing {label} integer `{prefix_str}{raw}` (exceeds `u128::MAX`)"),
                    )
                })?
            };
            tokens.push(Token { kind: TokenKind::Int(val), span: sp(start, i), newline_before: nl });
            continue;
        }

        // Decimal integer or floating-point literal (e.g. `3.14`, `1.0e-5`, `2.5f32`, `10f64`)
        if b.is_ascii_digit() {
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                i += 1;
            }
            let mut is_float = false;
            // Fractional part: `.` followed by digit (never swallow `..` range or `.method()`!)
            if i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
                is_float = true;
                i += 1;
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                    i += 1;
                }
            }
            // Optional exponent `e`/`E` with optional `+`/`-`
            if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
                let save = i;
                i += 1;
                if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                    i += 1;
                }
                let exp_start = i;
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                    i += 1;
                }
                if i > exp_start {
                    is_float = true;
                } else {
                    i = save;
                }
            }
            let num_end = i;
            let mut float_suffix: Option<bool> = None;
            if src[i..].starts_with("f32")
                && !bytes.get(i + 3).is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_')
            {
                is_float = true;
                float_suffix = Some(true);
                i += 3;
            } else if src[i..].starts_with("f64")
                && !bytes.get(i + 3).is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_')
            {
                is_float = true;
                float_suffix = Some(false);
                i += 3;
            }
            let raw: String = src[start..num_end].chars().filter(|c| *c != '_').collect();
            if is_float {
                let val = raw.parse::<f64>().map_err(|_| {
                    Diag::error("F101", sp(start, i), format!("invalid float literal `{raw}`"))
                })?;
                tokens.push(Token {
                    kind: TokenKind::Float(val.to_bits(), float_suffix),
                    span: sp(start, i),
                    newline_before: nl,
                });
            } else {
                let val = raw.parse::<u128>().map_err(|_| {
                    Diag::error(
                        "F101",
                        sp(start, i),
                        format!("invalid or overflowing integer literal `{raw}` (exceeds `u128::MAX`)"),
                    )
                })?;
                tokens.push(Token { kind: TokenKind::Int(val), span: sp(start, i), newline_before: nl });
            }
            continue;
        }

        // Identifier or keyword
        if b.is_ascii_alphabetic() || b == b'_' {
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let text = &src[start..i];
            let kind = match text {
                "pub" => TokenKind::Pub,
                "impl" => TokenKind::Impl,
                "const" => TokenKind::Const,
                "defer" => TokenKind::Defer,
                "spec" => TokenKind::Spec,
                "fn" => TokenKind::Fn,
                "extern" => TokenKind::Extern,
                "use" => TokenKind::Use,
                "struct" => TokenKind::Struct,
                "linear" => TokenKind::Linear,
                "enum" => TokenKind::Enum,
                "match" => TokenKind::Match,
                "let" => TokenKind::Let,
                "mut" => TokenKind::Mut,
                "inout" => TokenKind::Inout,
                "move" => TokenKind::Move,
                "with" => TokenKind::With,
                "requires" => TokenKind::Requires,
                "ensures" => TokenKind::Ensures,
                "invariant" => TokenKind::Invariant,
                "decreases" => TokenKind::Decreases,
                "proof" => TokenKind::Proof,
                "theorem" => TokenKind::Theorem,
                "lemma" => TokenKind::Lemma,
                "forall" => TokenKind::Forall,
                "assert" => TokenKind::Assert,
                "use_lemma" => TokenKind::UseLemma,
                "by_cases" => TokenKind::ByCases,
                "sorry" => TokenKind::Sorry,
                "while" => TokenKind::While,
                "for" => TokenKind::For,
                "in" => TokenKind::In,
                "break" => TokenKind::Break,
                "continue" => TokenKind::Continue,
                "if" => TokenKind::If,
                "else" => TokenKind::Else,
                "return" => TokenKind::Return,
                "scope" => TokenKind::Scope,
                "spawn" => TokenKind::Spawn,
                "test" => TokenKind::Test,
                "provide" => TokenKind::Provide,
                "check" => TokenKind::Check,
                "true" => TokenKind::True,
                "false" => TokenKind::False,
                "as" => TokenKind::As,
                _ => TokenKind::Ident(text.to_string()),
            };
            tokens.push(Token { kind, span: sp(start, i), newline_before: nl });
            continue;
        }

        // Multi-char & single-char operators
        let next = bytes.get(i + 1).copied();
        let next2 = bytes.get(i + 2).copied();
        let (kind, len) = match (b, next, next2) {
            (b'.', Some(b'.'), Some(b'=')) => (TokenKind::DotDotEq, 3),
            (b'.', Some(b'.'), _) => (TokenKind::DotDot, 2),
            (b':', Some(b':'), _) => (TokenKind::ColonColon, 2),
            (b'-', Some(b'>'), _) => (TokenKind::Arrow, 2),
            (b'=', Some(b'>'), _) => (TokenKind::FatArrow, 2),
            (b'=', Some(b'='), _) => (TokenKind::EqEq, 2),
            (b'!', Some(b'='), _) => (TokenKind::BangEq, 2),
            (b'<', Some(b'<'), _) => (TokenKind::Shl, 2),
            (b'>', Some(b'>'), _) => (TokenKind::Shr, 2),
            (b'<', Some(b'='), _) => (TokenKind::Le, 2),
            (b'>', Some(b'='), _) => (TokenKind::Ge, 2),
            (b'&', Some(b'&'), _) => (TokenKind::AndAnd, 2),
            (b'|', Some(b'|'), _) => (TokenKind::OrOr, 2),
            (b'@', _, _) => (TokenKind::At, 1),
            (b'(', _, _) => (TokenKind::LParen, 1),
            (b')', _, _) => (TokenKind::RParen, 1),
            (b'{', _, _) => (TokenKind::LBrace, 1),
            (b'}', _, _) => (TokenKind::RBrace, 1),
            (b'[', _, _) => (TokenKind::LBracket, 1),
            (b']', _, _) => (TokenKind::RBracket, 1),
            (b',', _, _) => (TokenKind::Comma, 1),
            (b':', _, _) => (TokenKind::Colon, 1),
            (b';', _, _) => (TokenKind::Semi, 1),
            (b'.', _, _) => (TokenKind::Dot, 1),
            (b'+', _, _) => (TokenKind::Plus, 1),
            (b'-', _, _) => (TokenKind::Minus, 1),
            (b'*', _, _) => (TokenKind::Star, 1),
            (b'/', _, _) => (TokenKind::Slash, 1),
            (b'%', _, _) => (TokenKind::Percent, 1),
            (b'&', _, _) => (TokenKind::Amp, 1),
            (b'|', _, _) => (TokenKind::Pipe, 1),
            (b'^', _, _) => (TokenKind::Caret, 1),
            (b'=', _, _) => (TokenKind::Eq, 1),
            (b'<', _, _) => (TokenKind::Lt, 1),
            (b'>', _, _) => (TokenKind::Gt, 1),
            (b'!', _, _) => (TokenKind::Bang, 1),
            (b'?', _, _) => (TokenKind::Question, 1),
            _ => {
                return Err(Diag::error(
                    "F101",
                    sp(start, start + 1),
                    format!("unexpected character `{}`", b as char),
                ));
            }
        };
        i += len;
        tokens.push(Token { kind, span: sp(start, i), newline_before: nl });
    }

    tokens.push(Token { kind: TokenKind::Eof, span: sp(src.len(), src.len()), newline_before: saw_nl });
    Ok(tokens)
}

fn parse_char_byte(bytes: &[u8], i: &mut usize, start: usize, base_offset: usize) -> Result<u8, Diag> {
    if *i >= bytes.len() {
        return Err(Diag::error(
            "F101",
            Span::new(base_offset + start, base_offset + *i),
            "unterminated byte literal",
        ));
    }
    if bytes[*i] == b'\\' {
        *i += 1;
        if *i >= bytes.len() {
            return Err(Diag::error(
                "F101",
                Span::new(base_offset + start, base_offset + *i),
                "unterminated escape",
            ));
        }
        let val = match bytes[*i] {
            b'n' => b'\n',
            b't' => b'\t',
            b'r' => b'\r',
            b'0' => 0,
            b'\\' => b'\\',
            b'\'' => b'\'',
            other => other,
        };
        *i += 1;
        Ok(val)
    } else {
        let val = bytes[*i];
        *i += 1;
        Ok(val)
    }
}
