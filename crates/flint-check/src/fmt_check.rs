//! Compile-time format string parser & type checker for `fmt(inout buf, "...")` and `fmt_ln(...)`.
//!
//! Zero runtime format-string parsing: every placeholder is parsed, resolved (positional or named),
//! type-checked, effect-checked, and ownership/aliasing-checked at compile time, then lowered in
//! `flint-ir::ssa::lower_fmt` into a flat sequence of direct `StrBuf::push_*` calls.

use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FmtAlign {
    /// `<` (left-align, pad on right)
    Left,
    /// `>` (right-align, pad on left)
    Right,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FmtType {
    /// Default decimal / string / bool presentation
    Default,
    /// `:x` lowercase hexadecimal (integers)
    HexLower,
    /// `:X` uppercase hexadecimal (integers)
    HexUpper,
    /// `:b` binary (integers)
    Binary,
    /// `:?` debug / quoted
    Debug,
}

impl FmtType {
    pub fn as_str(self) -> &'static str {
        match self {
            FmtType::Default => "",
            FmtType::HexLower => ":x",
            FmtType::HexUpper => ":X",
            FmtType::Binary => ":b",
            FmtType::Debug => ":?",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FmtSpec {
    pub align: Option<FmtAlign>,
    pub zero_pad: bool,
    pub width: Option<usize>,
    pub precision: Option<usize>,
    pub ty: FmtType,
}

impl FmtSpec {
    pub const fn default_spec() -> Self {
        Self {
            align: None,
            zero_pad: false,
            width: None,
            precision: None,
            ty: FmtType::Default,
        }
    }

    /// Encode alignment/padding mode for `StrBuf::push_*_fmt`:
    /// `0` = left-align (`<`), `1` = right-align (`>`), `2` = zero-pad (`0`).
    pub fn align_code(self, default_right: bool) -> u64 {
        if self.zero_pad {
            2
        } else {
            match self.align {
                Some(FmtAlign::Left) => 0,
                Some(FmtAlign::Right) => 1,
                None => {
                    if default_right {
                        1
                    } else {
                        0
                    }
                }
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FmtArgRef {
    /// Implicit positional argument (`{}` or `{:x}`)
    NextPositional,
    /// Explicit positional index (`{0}` or `{1:X}`)
    PositionalIndex(usize),
    /// Named local variable or constant (`{name}` or `{code:x}`)
    Named(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FmtSegment {
    Literal(String),
    Placeholder {
        arg: FmtArgRef,
        spec: FmtSpec,
        /// Byte offset of `{` inside the decoded template string.
        offset: usize,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FmtParseError {
    pub message: String,
    pub note: Option<String>,
    pub help: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FmtDispatchKind {
    /// `Slice<u8>` or `str`
    Slice { debug: bool, width: usize, align: u64 },
    /// `StrBuf` (or any struct exposing `as_slice(self) -> Slice<u8>`)
    StrBufLike {
        struct_name: String,
        debug: bool,
        width: usize,
        align: u64,
    },
    /// Unsigned integer (`u8`/`u16`/`u32`/`u64`/`usize`)
    UnsignedDec { width: usize, align: u64 },
    /// Signed integer (`i8`/`i16`/`i32`/`i64`/`isize`)
    SignedDec { width: usize, align: u64 },
    /// 128-bit unsigned integer (`u128`)
    U128Dec,
    /// 128-bit signed integer (`i128`)
    I128Dec,
    /// Integer formatted as hex (`{:x}` or `{:X}`)
    Hex { upper: bool, width: usize, align: u64 },
    /// 128-bit integer formatted as hex (`{:x}` or `{:X}`)
    U128Hex { upper: bool },
    /// Integer formatted as binary (`{:b}`)
    Binary { width: usize, align: u64 },
    /// Floating-point (`f32` promoted to `f64`, or `f64`)
    Float {
        is_f32: bool,
        precision: Option<usize>,
        width: usize,
        align: u64,
    },
    /// Boolean (`true` / `false`)
    Bool { width: usize, align: u64 },
}

impl FmtDispatchKind {
    pub fn push_method(&self) -> &'static str {
        match self {
            FmtDispatchKind::Slice { debug: false, width: 0, .. }
            | FmtDispatchKind::StrBufLike { debug: false, width: 0, .. } => "push_str",
            FmtDispatchKind::Slice { debug: true, width: 0, .. }
            | FmtDispatchKind::StrBufLike { debug: true, width: 0, .. } => "push_quoted",
            FmtDispatchKind::Slice { debug: false, .. }
            | FmtDispatchKind::StrBufLike { debug: false, .. } => "push_str_fmt",
            FmtDispatchKind::Slice { debug: true, .. }
            | FmtDispatchKind::StrBufLike { debug: true, .. } => "push_quoted_fmt",
            FmtDispatchKind::UnsignedDec { width: 0, .. } => "push_u64",
            FmtDispatchKind::UnsignedDec { .. } => "push_u64_fmt",
            FmtDispatchKind::SignedDec { width: 0, .. } => "push_i64",
            FmtDispatchKind::SignedDec { .. } => "push_i64_fmt",
            FmtDispatchKind::U128Dec => "push_u128",
            FmtDispatchKind::I128Dec => "push_i128",
            FmtDispatchKind::Hex { upper: false, width: 0, .. } => "push_hex",
            FmtDispatchKind::Hex { upper: true, width: 0, .. } => "push_hex_upper",
            FmtDispatchKind::Hex { .. } => "push_u64_fmt",
            FmtDispatchKind::U128Hex { upper: false } => "push_u128_hex",
            FmtDispatchKind::U128Hex { upper: true } => "push_u128_hex_upper",
            FmtDispatchKind::Binary { width: 0, .. } => "push_bin",
            FmtDispatchKind::Binary { .. } => "push_u64_fmt",
            FmtDispatchKind::Float { precision: None, width: 0, .. } => "push_f64",
            FmtDispatchKind::Float { precision: Some(_), width: 0, .. } => "push_f64_fixed",
            FmtDispatchKind::Float { .. } => "push_f64_fmt",
            FmtDispatchKind::Bool { width: 0, .. } => "push_bool",
            FmtDispatchKind::Bool { .. } => "push_bool_fmt",
        }
    }
}

/// Normalize untyped negated integer literals (`-42`) to `Ty::I64` so `fmt(inout out, "{}", -42)`
/// dispatches to `push_i64` rather than unsigned `push_u64`.
pub fn effective_fmt_arg_ty(expr: &Expr, ty: Ty) -> Ty {
    if matches!(&expr.kind, ExprKind::Neg(_)) && ty.is_int() && !ty.is_signed_int() {
        if ty.is_int128() {
            return Ty::I128;
        }
        return Ty::I64;
    }
    ty
}

const MAX_FMT_WIDTH: usize = 4096;
const MAX_FMT_PRECISION: usize = 64;

fn parse_fmt_spec(raw: &str) -> Result<FmtSpec, FmtParseError> {
    let spec_note = Some(
        "supported format specifier syntax: `:[<|>][0][width][.precision][x|X|b|?]` (e.g. `{:08x}`, `{:>10}`, `{:.2}`, `{:08b}`, `{:?}`)"
            .to_string(),
    );
    if raw.is_empty() {
        return Err(FmtParseError {
            message: "invalid format specifier `:` (empty specifier after `:`)".to_string(),
            note: spec_note,
            help: Some("remove `:` for default formatting (`{}`) or add a specifier such as `{:x}` or `{:.2}`".to_string()),
        });
    }

    let bytes = raw.as_bytes();
    let len = bytes.len();
    let mut pos = 0usize;

    // 1. Optional alignment (`<` or `>`)
    let align = if pos < len && (bytes[pos] == b'<' || bytes[pos] == b'>') {
        let a = if bytes[pos] == b'<' {
            FmtAlign::Left
        } else {
            FmtAlign::Right
        };
        pos += 1;
        Some(a)
    } else {
        None
    };

    // 2. Optional zero-padding + positive width
    let mut zero_pad = false;
    let mut width = None;
    if pos < len && bytes[pos] == b'0' {
        if align.is_some() {
            return Err(FmtParseError {
                message: format!(
                    "invalid format specifier `:{raw}`: cannot combine alignment with zero-padding or leading zero width"
                ),
                note: spec_note,
                help: Some("use `{:08}` for zero-padding or `{:>8}` / `{:<8}` for space alignment".to_string()),
            });
        }
        zero_pad = true;
        pos += 1;
        let w_start = pos;
        while pos < len && bytes[pos].is_ascii_digit() {
            pos += 1;
        }
        if pos == w_start {
            return Err(FmtParseError {
                message: format!(
                    "invalid format specifier `:{raw}`: zero-padding requires a positive width"
                ),
                note: spec_note,
                help: Some("specify a positive width after `0`, e.g. `{:04}` or `{:08x}`".to_string()),
            });
        }
        let w = raw[w_start..pos].parse::<usize>().map_err(|_| FmtParseError {
            message: format!("invalid format width in `:{raw}`"),
            note: spec_note.clone(),
            help: None,
        })?;
        if w == 0 {
            return Err(FmtParseError {
                message: format!(
                    "invalid format specifier `:{raw}`: width must be greater than 0"
                ),
                note: spec_note,
                help: None,
            });
        }
        if w > MAX_FMT_WIDTH {
            return Err(FmtParseError {
                message: format!(
                    "invalid format specifier `:{raw}`: width `{w}` exceeds maximum `{MAX_FMT_WIDTH}`"
                ),
                note: spec_note,
                help: None,
            });
        }
        width = Some(w);
    } else if pos < len && bytes[pos].is_ascii_digit() {
        let w_start = pos;
        while pos < len && bytes[pos].is_ascii_digit() {
            pos += 1;
        }
        let w = raw[w_start..pos].parse::<usize>().map_err(|_| FmtParseError {
            message: format!("invalid format width in `:{raw}`"),
            note: spec_note.clone(),
            help: None,
        })?;
        if w == 0 || w > MAX_FMT_WIDTH {
            return Err(FmtParseError {
                message: format!(
                    "invalid format specifier `:{raw}`: width must be in 1..={MAX_FMT_WIDTH}"
                ),
                note: spec_note,
                help: None,
            });
        }
        width = Some(w);
    } else if align.is_some() {
        return Err(FmtParseError {
            message: format!(
                "invalid format specifier `:{raw}`: alignment requires a positive width"
            ),
            note: spec_note,
            help: Some("specify a width after `<` or `>`, e.g. `{:<10}` or `{:>8}`".to_string()),
        });
    }

    // 3. Optional `.precision`
    let mut precision = None;
    if pos < len && bytes[pos] == b'.' {
        pos += 1;
        let p_start = pos;
        while pos < len && bytes[pos].is_ascii_digit() {
            pos += 1;
        }
        if pos == p_start {
            return Err(FmtParseError {
                message: format!(
                    "invalid format specifier `:{raw}`: expected precision digits after `.`"
                ),
                note: spec_note,
                help: Some("specify a decimal precision such as `{:.2}` or `{:.0}`".to_string()),
            });
        }
        let p = raw[p_start..pos].parse::<usize>().map_err(|_| FmtParseError {
            message: format!("invalid format precision in `:{raw}`"),
            note: spec_note.clone(),
            help: None,
        })?;
        if p > MAX_FMT_PRECISION {
            return Err(FmtParseError {
                message: format!(
                    "invalid format specifier `:{raw}`: precision `.{p}` exceeds maximum `.{MAX_FMT_PRECISION}`"
                ),
                note: spec_note,
                help: None,
            });
        }
        precision = Some(p);
    }

    // 4. Optional presentation type (`x`, `X`, `b`, `?`)
    let ty = if pos < len {
        let t = match bytes[pos] {
            b'x' => FmtType::HexLower,
            b'X' => FmtType::HexUpper,
            b'b' => FmtType::Binary,
            b'?' => FmtType::Debug,
            _ => {
                return Err(FmtParseError {
                    message: format!("invalid format specifier `:{raw}` in format string"),
                    note: spec_note,
                    help: None,
                });
            }
        };
        pos += 1;
        t
    } else {
        FmtType::Default
    };

    if pos != len {
        return Err(FmtParseError {
            message: format!("invalid format specifier `:{raw}` in format string"),
            note: spec_note,
            help: None,
        });
    }

    if precision.is_some() && ty != FmtType::Default {
        return Err(FmtParseError {
            message: format!(
                "invalid format specifier `:{raw}`: precision `.N` cannot be combined with `{}`",
                ty.as_str()
            ),
            note: spec_note,
            help: None,
        });
    }

    if zero_pad && ty == FmtType::Debug {
        return Err(FmtParseError {
            message: format!(
                "invalid format specifier `:{raw}`: zero-padding cannot be combined with `:?`"
            ),
            note: spec_note,
            help: None,
        });
    }

    Ok(FmtSpec {
        align,
        zero_pad,
        width,
        precision,
        ty,
    })
}

/// Parse a compile-time format template string into literal runs and typed placeholders.
/// Handles `{{` and `}}` literal brace escapes, `{}` / `{0}` / `{var}`, and full format specifiers
/// `:[<|>][0][width][.precision][x|X|b|?]`.
pub fn parse_fmt_template(template: &str) -> Result<Vec<FmtSegment>, FmtParseError> {
    let bytes = template.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut out = Vec::new();
    let mut lit = String::new();

    while i < len {
        match bytes[i] {
            b'{' => {
                if i + 1 < len && bytes[i + 1] == b'{' {
                    lit.push('{');
                    i += 2;
                    continue;
                }
                if !lit.is_empty() {
                    out.push(FmtSegment::Literal(std::mem::take(&mut lit)));
                }
                let start = i;
                i += 1;
                let mut close_pos = None;
                while i < len {
                    if bytes[i] == b'}' {
                        close_pos = Some(i);
                        break;
                    }
                    if bytes[i] == b'{' {
                        return Err(FmtParseError {
                            message: "unclosed `{` in format string (nested `{` found)".to_string(),
                            note: None,
                            help: Some(
                                "close the placeholder with `}` or escape a literal brace as `{{`"
                                    .to_string(),
                            ),
                        });
                    }
                    i += 1;
                }
                let Some(end) = close_pos else {
                    return Err(FmtParseError {
                        message: "unclosed `{` in format string".to_string(),
                        note: None,
                        help: Some(
                            "close the placeholder with `}` or escape a literal brace as `{{`"
                                .to_string(),
                        ),
                    });
                };
                let inner = &template[start + 1..end];
                let (arg_part, spec_part) = match inner.split_once(':') {
                    Some((a, s)) => (a, Some(s)),
                    None => (inner, None),
                };
                let spec = match spec_part {
                    None => FmtSpec::default_spec(),
                    Some(raw) => parse_fmt_spec(raw)?,
                };
                let arg = if arg_part.is_empty() {
                    FmtArgRef::NextPositional
                } else if arg_part.bytes().all(|b| b.is_ascii_digit()) {
                    let idx = arg_part.parse::<usize>().map_err(|_| FmtParseError {
                        message: format!("invalid positional argument index `{arg_part}`"),
                        note: None,
                        help: None,
                    })?;
                    FmtArgRef::PositionalIndex(idx)
                } else if is_valid_ident(arg_part) {
                    FmtArgRef::Named(arg_part.to_string())
                } else {
                    return Err(FmtParseError {
                        message: format!("invalid format placeholder `{{{inner}}}`"),
                        note: Some(
                            "placeholders must be empty (`{}`), a positional index (`{0}`), or a variable name (`{var}`)"
                                .to_string(),
                        ),
                        help: Some(
                            "for arbitrary expressions, pass them as positional arguments: `fmt(inout out, \"{}\", a + b)`"
                                .to_string(),
                        ),
                    });
                };
                out.push(FmtSegment::Placeholder {
                    arg,
                    spec,
                    offset: start,
                });
                i = end + 1;
            }
            b'}' => {
                if i + 1 < len && bytes[i + 1] == b'}' {
                    lit.push('}');
                    i += 2;
                    continue;
                }
                return Err(FmtParseError {
                    message: "unmatched `}` in format string".to_string(),
                    note: None,
                    help: Some("escape a literal `}` as `}}`".to_string()),
                });
            }
            _ => {
                let ch = template[i..].chars().next().unwrap();
                lit.push(ch);
                i += ch.len_utf8();
            }
        }
    }

    if !lit.is_empty() {
        out.push(FmtSegment::Literal(lit));
    }
    Ok(out)
}

fn is_valid_ident(s: &str) -> bool {
    let mut bytes = s.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return false;
    }
    bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

/// Resolve the compile-time push dispatch strategy for `(ty, spec)`.
pub fn classify_fmt_dispatch(
    ty: &Ty,
    spec: FmtSpec,
    fns: &BTreeMap<String, FnSig>,
) -> Result<FmtDispatchKind, String> {
    let width = spec.width.unwrap_or(0);
    match ty {
        Ty::SliceU8 | Ty::Str => {
            if let Some(p) = spec.precision {
                return Err(format!(
                    "format precision `.{p}` requires a floating-point value, got `{ty}`"
                ));
            }
            if spec.zero_pad {
                return Err(format!(
                    "zero-padding format specifier requires a numeric value, got `{ty}`"
                ));
            }
            match spec.ty {
                FmtType::Default => Ok(FmtDispatchKind::Slice {
                    debug: false,
                    width,
                    align: spec.align_code(false),
                }),
                FmtType::Debug => Ok(FmtDispatchKind::Slice {
                    debug: true,
                    width,
                    align: spec.align_code(false),
                }),
                FmtType::HexLower | FmtType::HexUpper | FmtType::Binary => Err(format!(
                    "format specifier `{}` requires an integer, got `{ty}`",
                    spec.ty.as_str()
                )),
            }
        }
        Ty::Struct(sn) => {
            let as_slice = flint_core::mangle_method_name(sn, "as_slice");
            let is_strbuf_like = fns.get(&as_slice).is_some_and(|sig| {
                sig.params.len() == 1
                    && sig.params[0].0 == ParamMode::Borrow
                    && matches!(sig.ret, Ty::SliceU8 | Ty::Str)
            });
            if !is_strbuf_like {
                return Err(format!(
                    "cannot format value of struct type `{sn}` (expected `StrBuf`, `Slice<u8>`, `str`, integer, float, or `bool`)"
                ));
            }
            if let Some(p) = spec.precision {
                return Err(format!(
                    "format precision `.{p}` requires a floating-point value, got `{sn}`"
                ));
            }
            if spec.zero_pad {
                return Err(format!(
                    "zero-padding format specifier requires a numeric value, got `{sn}`"
                ));
            }
            match spec.ty {
                FmtType::Default => Ok(FmtDispatchKind::StrBufLike {
                    struct_name: sn.clone(),
                    debug: false,
                    width,
                    align: spec.align_code(false),
                }),
                FmtType::Debug => Ok(FmtDispatchKind::StrBufLike {
                    struct_name: sn.clone(),
                    debug: true,
                    width,
                    align: spec.align_code(false),
                }),
                FmtType::HexLower | FmtType::HexUpper | FmtType::Binary => Err(format!(
                    "format specifier `{}` requires an integer, got `{sn}`",
                    spec.ty.as_str()
                )),
            }
        }
        Ty::U8 | Ty::U16 | Ty::U32 | Ty::U64 | Ty::Usize | Ty::RefinedUsize { .. } => {
            if let Some(p) = spec.precision {
                return Err(format!(
                    "format precision `.{p}` requires a floating-point value, got `{ty}`"
                ));
            }
            let align = spec.align_code(true);
            match spec.ty {
                FmtType::Default | FmtType::Debug => Ok(FmtDispatchKind::UnsignedDec { width, align }),
                FmtType::HexLower => Ok(FmtDispatchKind::Hex {
                    upper: false,
                    width,
                    align,
                }),
                FmtType::HexUpper => Ok(FmtDispatchKind::Hex {
                    upper: true,
                    width,
                    align,
                }),
                FmtType::Binary => Ok(FmtDispatchKind::Binary { width, align }),
            }
        }
        Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64 | Ty::Isize => {
            if let Some(p) = spec.precision {
                return Err(format!(
                    "format precision `.{p}` requires a floating-point value, got `{ty}`"
                ));
            }
            let align = spec.align_code(true);
            match spec.ty {
                FmtType::Default | FmtType::Debug => Ok(FmtDispatchKind::SignedDec { width, align }),
                FmtType::HexLower => Ok(FmtDispatchKind::Hex {
                    upper: false,
                    width,
                    align,
                }),
                FmtType::HexUpper => Ok(FmtDispatchKind::Hex {
                    upper: true,
                    width,
                    align,
                }),
                FmtType::Binary => Ok(FmtDispatchKind::Binary { width, align }),
            }
        }
        Ty::U128 | Ty::IntLit128(_) => {
            if let Some(p) = spec.precision {
                return Err(format!(
                    "format precision `.{p}` requires a floating-point value, got `{ty}`"
                ));
            }
            match spec.ty {
                FmtType::Default | FmtType::Debug => Ok(FmtDispatchKind::U128Dec),
                FmtType::HexLower => Ok(FmtDispatchKind::U128Hex { upper: false }),
                FmtType::HexUpper => Ok(FmtDispatchKind::U128Hex { upper: true }),
                FmtType::Binary => Err("format specifier `:b` is not yet supported for `u128`".to_string()),
            }
        }
        Ty::I128 => {
            if let Some(p) = spec.precision {
                return Err(format!(
                    "format precision `.{p}` requires a floating-point value, got `{ty}`"
                ));
            }
            match spec.ty {
                FmtType::Default | FmtType::Debug => Ok(FmtDispatchKind::I128Dec),
                FmtType::HexLower => Ok(FmtDispatchKind::U128Hex { upper: false }),
                FmtType::HexUpper => Ok(FmtDispatchKind::U128Hex { upper: true }),
                FmtType::Binary => Err("format specifier `:b` is not yet supported for `i128`".to_string()),
            }
        }
        Ty::F32 => match spec.ty {
            FmtType::Default | FmtType::Debug => Ok(FmtDispatchKind::Float {
                is_f32: true,
                precision: spec.precision,
                width,
                align: spec.align_code(true),
            }),
            FmtType::HexLower | FmtType::HexUpper | FmtType::Binary => Err(format!(
                "format specifier `{}` requires an integer, got `f32`",
                spec.ty.as_str()
            )),
        },
        Ty::F64 | Ty::FloatLit => match spec.ty {
            FmtType::Default | FmtType::Debug => Ok(FmtDispatchKind::Float {
                is_f32: false,
                precision: spec.precision,
                width,
                align: spec.align_code(true),
            }),
            FmtType::HexLower | FmtType::HexUpper | FmtType::Binary => Err(format!(
                "format specifier `{}` requires an integer, got `f64`",
                spec.ty.as_str()
            )),
        },
        Ty::Bool => {
            if let Some(p) = spec.precision {
                return Err(format!(
                    "format precision `.{p}` requires a floating-point value, got `bool`"
                ));
            }
            if spec.zero_pad {
                return Err(
                    "zero-padding format specifier requires a numeric value, got `bool`"
                        .to_string(),
                );
            }
            match spec.ty {
                FmtType::Default | FmtType::Debug => Ok(FmtDispatchKind::Bool {
                    width,
                    align: spec.align_code(false),
                }),
                FmtType::HexLower | FmtType::HexUpper | FmtType::Binary => Err(format!(
                    "format specifier `{}` requires an integer, got `bool`",
                    spec.ty.as_str()
                )),
            }
        }
        other => Err(format!(
            "cannot format value of type `{other}` (supported: `Slice<u8>`, `str`, `StrBuf`, integers, `f32`/`f64`, `bool`)"
        )),
    }
}

impl<'a> Checker<'a> {
    pub(crate) fn check_fmt_call(
        &mut self,
        callee: &str,
        args: &[CallArg],
        span: Span,
        env: &mut Env,
    ) -> Ty {
        if args.len() < 2 {
            self.diags.push(
                Diag::error(
                    "F201",
                    span,
                    format!(
                        "`{callee}` expects at least 2 arguments: `(inout buf: StrBuf, \"template\", ...)`"
                    ),
                )
                .with_primary_label(format!("expected at least 2 arguments, found {}", args.len()))
                .with_help(format!("example: `{callee}(inout out, \"value = {{x}}\")`")),
            );
            for a in args {
                let _ = self.check_expr(&a.expr, env);
            }
            return Ty::Void;
        }

        // 1. Validate destination buffer (`inout out: StrBuf`)
        let dst_arg = &args[0];
        let dst_ty = self.check_expr(&dst_arg.expr, env);
        if dst_arg.mode != ArgMode::Inout && !dst_ty.is_error() {
            let mut d = Diag::error(
                "F220",
                dst_arg.span,
                format!(
                    "`{callee}` destination buffer must be passed as `inout`, found `{}`",
                    format_arg_mode(dst_arg.mode)
                ),
            )
            .with_primary_label("expected `inout` here");
            if dst_arg.mode == ArgMode::Borrow {
                d = d.with_fix(
                    format!("add `inout ` before `{}`", format_expr_brief(&dst_arg.expr)),
                    Span::new(dst_arg.span.start, dst_arg.span.start),
                    "inout ",
                );
            }
            self.diags.push(d);
        }

        let dst_root = expr_root_var(&dst_arg.expr);
        if let Some(ref root) = dst_root {
            if let Some(vi) = env.vars.get(root) {
                if !vi.is_mut {
                    self.diags.push(
                        Diag::error(
                            "F220",
                            dst_arg.span,
                            format!("cannot format into immutable `{root}`"),
                        )
                        .with_secondary_label(vi.decl_span, format!("`{root}` declared immutable here"))
                        .with_help(format!("declare `{root}` as `let mut` or `inout`")),
                    );
                }
            }
        }
        Self::invalidate_views_of_receiver(&dst_arg.expr, env);

        let dst_struct = match &dst_ty {
            Ty::Struct(sn) if self.fns.contains_key(&flint_core::mangle_method_name(sn, "push_str")) => Some(sn.clone()),
            Ty::Error => None,
            other => {
                let mut d = Diag::error(
                    "F201",
                    dst_arg.span,
                    format!("`{callee}` first argument must be a `StrBuf`, got `{other}`"),
                )
                .with_primary_label(format!("expected `StrBuf`, found `{other}`"));
                if !self.structs.contains_key("StrBuf") {
                    d = d.with_help("import `use \"std/string.fl\"` to bring `StrBuf` into scope");
                }
                self.diags.push(d);
                None
            }
        };

        // 2. Validate compile-time string literal template (`args[1]`)
        let tpl_arg = &args[1];
        if tpl_arg.mode != ArgMode::Borrow {
            self.diags.push(Diag::error(
                "F220",
                tpl_arg.span,
                format!("`{callee}` format template must be borrowed, not `{}`", format_arg_mode(tpl_arg.mode)),
            ));
        }
        let template = match &tpl_arg.expr.kind {
            ExprKind::Str(s) => s.clone(),
            _ => {
                let got = self.check_expr(&tpl_arg.expr, env);
                if !got.is_error() {
                    self.diags.push(
                        Diag::error(
                            "F201",
                            tpl_arg.span,
                            format!("`{callee}` format template must be a compile-time string literal"),
                        )
                        .with_primary_label("expected a string literal here")
                        .with_note("Flint compiles `fmt` / `fmt_ln` at compile time with zero runtime format-string parsing"),
                    );
                }
                for a in &args[2..] {
                    let _ = self.check_expr(&a.expr, env);
                }
                return Ty::Void;
            }
        };

        // Check all positional arguments upfront so nested errors are always reported.
        let extra_args = &args[2..];
        let mut extra_tys = Vec::with_capacity(extra_args.len());
        for a in extra_args {
            if a.mode != ArgMode::Borrow {
                self.diags.push(Diag::error(
                    "F220",
                    a.span,
                    format!(
                        "`{callee}` format argument must be borrowed, found `{}`",
                        format_arg_mode(a.mode)
                    ),
                ));
            }
            let raw_ty = self.check_expr(&a.expr, env);
            extra_tys.push(effective_fmt_arg_ty(&a.expr, raw_ty));
        }

        // 3. Parse format template
        let segments = match parse_fmt_template(&template) {
            Ok(segs) => segs,
            Err(err) => {
                let mut d = Diag::error("F201", tpl_arg.span, err.message)
                    .with_primary_label("invalid format string");
                if let Some(n) = err.note {
                    d = d.with_note(n);
                }
                if let Some(h) = err.help {
                    d = d.with_help(h);
                }
                self.diags.push(d);
                return Ty::Void;
            }
        };

        // 4. Resolve each placeholder, verify positional counts, types, aliasing, and required methods/effects.
        let mut required_methods: BTreeSet<&'static str> = BTreeSet::new();
        let mut has_literal = false;
        let mut pos_cursor = 0usize;
        let mut used_pos: Vec<bool> = vec![false; extra_args.len()];
        let mut max_needed_pos = 0usize;

        for seg in &segments {
            match seg {
                FmtSegment::Literal(_) => {
                    has_literal = true;
                    required_methods.insert("push_str");
                }
                FmtSegment::Placeholder { arg, spec, .. } => {
                    let (arg_ty, arg_span) = match arg {
                        FmtArgRef::NextPositional => {
                            let idx = pos_cursor;
                            pos_cursor += 1;
                            max_needed_pos = max_needed_pos.max(idx + 1);
                            if idx < extra_args.len() {
                                used_pos[idx] = true;
                                (extra_tys[idx].clone(), extra_args[idx].span)
                            } else {
                                continue;
                            }
                        }
                        FmtArgRef::PositionalIndex(idx) => {
                            max_needed_pos = max_needed_pos.max(*idx + 1);
                            if *idx < extra_args.len() {
                                used_pos[*idx] = true;
                                (extra_tys[*idx].clone(), extra_args[*idx].span)
                            } else {
                                continue;
                            }
                        }
                        FmtArgRef::Named(vname) => {
                            if dst_root.as_deref() == Some(vname.as_str()) {
                                self.diags.push(
                                    Diag::error(
                                        "F220",
                                        tpl_arg.span,
                                        format!(
                                            "aliasing violation: `{vname}` referenced in format string while passed as `inout` destination"
                                        ),
                                    )
                                    .with_primary_label(format!("conflicts with `inout {vname}`"))
                                    .with_note("Mutable Value Semantics forbids reading a buffer while mutating it"),
                                );
                                continue;
                            }
                            if let Some(info) = env.vars.get(vname).cloned() {
                                if info.moved {
                                    self.emit_use_after_move(tpl_arg.span, vname, &info);
                                }
                                if let Some(ref owner) = info.invalidated_by {
                                    self.diags.push(
                                        Diag::error(
                                            "F223",
                                            tpl_arg.span,
                                            format!(
                                                "use of invalidated view `{vname}` in format string (owner `{owner}` was mutated or freed)"
                                            ),
                                        )
                                        .with_primary_label("view is no longer valid"),
                                    );
                                }
                                (info.ty, tpl_arg.span)
                            } else if let Some((cty, _)) = self.consts.get(vname) {
                                (cty.clone(), tpl_arg.span)
                            } else {
                                let mut d = Diag::error(
                                    "F202",
                                    tpl_arg.span,
                                    format!("unknown variable `{vname}` in format string"),
                                )
                                .with_primary_label(format!("`{vname}` not found in scope"));
                                let mut cands: Vec<&str> = env.vars.keys().map(String::as_str).collect();
                                cands.extend(self.consts.keys().map(String::as_str));
                                let suggs = did_you_mean(vname, cands);
                                if let Some(h) = format_did_you_mean(&suggs) {
                                    d = d.with_help(h);
                                }
                                self.diags.push(d);
                                continue;
                            }
                        }
                    };

                    if arg_ty.is_error() {
                        continue;
                    }
                    match classify_fmt_dispatch(&arg_ty, *spec, self.fns) {
                        Ok(kind) => {
                            required_methods.insert(kind.push_method());
                        }
                        Err(msg) => {
                            self.diags.push(
                                Diag::error("F201", arg_span, msg)
                                    .with_primary_label("cannot format with this specifier/type"),
                            );
                        }
                    }
                }
            }
        }

        if callee == "fmt_ln" {
            if matches!(segments.last(), Some(FmtSegment::Literal(_))) {
                required_methods.insert("push_str");
            } else {
                required_methods.insert("push_byte");
            }
        } else if !has_literal && required_methods.is_empty() {
            required_methods.insert("push_str");
        }

        // Verify positional argument counts
        if max_needed_pos > extra_args.len() {
            self.diags.push(
                Diag::error(
                    "F201",
                    span,
                    format!(
                        "`{callee}` format string expects {max_needed_pos} positional argument(s), got {}",
                        extra_args.len()
                    ),
                )
                .with_primary_label(format!(
                    "missing {} positional argument(s)",
                    max_needed_pos - extra_args.len()
                )),
            );
        } else {
            let unused_count = used_pos.iter().filter(|&&u| !u).count();
            if unused_count > 0 {
                let first_unused = used_pos.iter().position(|&u| !u).unwrap_or(0);
                let used_count = extra_args.len() - unused_count;
                self.diags.push(
                    Diag::error(
                        "F201",
                        extra_args[first_unused].span,
                        format!(
                            "`{callee}` received {} positional argument(s), but format string uses {used_count}",
                            extra_args.len()
                        ),
                    )
                    .with_primary_label("unused format argument"),
                );
            }
        }

        // 5. Verify required methods exist on destination struct and propagate their effects (e.g. `Alloc`)
        if let Some(sn) = dst_struct {
            let mut missing_effs: BTreeSet<String> = BTreeSet::new();
            for m in required_methods {
                let mangled = flint_core::mangle_method_name(&sn, m);
                if let Some(sig) = self.fns.get(&mangled) {
                    for eff in &sig.effects {
                        if !env.effects.contains(eff) {
                            missing_effs.insert(eff.clone());
                        }
                    }
                } else {
                    self.diags.push(
                        Diag::error(
                            "F202",
                            span,
                            format!("`{callee}` requires method `{sn}.{m}`, which is not defined"),
                        )
                        .with_help("import `use \"std/string.fl\"` to use the standard `StrBuf`"),
                    );
                }
            }
            for eff in missing_effs {
                self.emit_missing_effect(span, &format!("`{callee}`"), &eff);
            }
        }

        Ty::Void
    }
}
