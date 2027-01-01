//! Independent fail-closed call-graph cycle detector for `flint-check-proof`.
//!
//! Operates directly on the source token stream (covering ALL `fn` and `impl`
//! methods in the program and its imports — verified, unverified, and generic).
//!
//! Soundness invariant: a method-call edge is narrowed or dropped ONLY when the
//! receiver type is known with certainty AND either:
//!   1. the method is a real built-in of that exact built-in type, or
//!   2. the receiver is a non-generic user struct/enum `S` and `S::method` exists.
//!
//! In EVERY other case (shadowed `let`, match/`if let`/`while let` bindings,
//! generic type parameters, generic structs, built-in method results like `.pop()`,
//! built-in fields, `if`/`else`, indexing, or unknown receiver), this checker
//! conservatively adds an edge to every `impl` method with that name.

use std::collections::{BTreeMap, BTreeSet};

use super::lex::{Tok, lex_with_lines};

#[derive(Clone, Debug, PartialEq, Eq)]
enum CgTok {
    Ident(String),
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
    Lt,
    Gt,
    Shr,
    Eq,
    FatArrow,
    Lit,
    Op,
}

#[derive(Clone, Debug)]
struct TokItem {
    tok: CgTok,
    line: usize,
}

fn lex_cg(src: &str) -> Result<Vec<TokItem>, String> {
    let items = lex_with_lines(src)?;
    let mut out = Vec::with_capacity(items.len());
    for it in items {
        let tok = match it.tok {
            Tok::Eof => continue,
            Tok::Ident(s) => CgTok::Ident(s),
            Tok::LParen => CgTok::LParen,
            Tok::RParen => CgTok::RParen,
            Tok::LBrace => CgTok::LBrace,
            Tok::RBrace => CgTok::RBrace,
            Tok::LBracket => CgTok::LBracket,
            Tok::RBracket => CgTok::RBracket,
            Tok::Comma => CgTok::Comma,
            Tok::Colon => CgTok::Colon,
            Tok::ColonColon => CgTok::ColonColon,
            Tok::Semi => CgTok::Semi,
            Tok::Dot => CgTok::Dot,
            Tok::Lt => CgTok::Lt,
            Tok::Gt => CgTok::Gt,
            Tok::Shr => CgTok::Shr,
            Tok::Eq => CgTok::Eq,
            Tok::FatArrow => CgTok::FatArrow,
            Tok::Int(_) | Tok::Byte(_) | Tok::Float | Tok::Str(_) | Tok::Label(_) => CgTok::Lit,
            _ => CgTok::Op,
        };
        out.push(TokItem { tok, line: it.line });
    }
    Ok(out)
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum CertainTy {
    Buf,
    Slice,
    Box,
    Str,
    Array,
    SimdVec,
    SimdMask,
    Float,
    Atomic,
    Option,
    Result,
    User(String),
}

fn is_real_builtin_method(ty: &CertainTy, m: &str) -> bool {
    match ty {
        CertainTy::Buf => matches!(
            m,
            "push"
                | "pop"
                | "pop_opt"
                | "pop_move"
                | "clear"
                | "fill"
                | "resize"
                | "extend_slice"
                | "as_slice"
                | "slice"
                | "free"
                | "load_u64_le"
                | "load_u32_le"
                | "store_u64_le"
                | "store_u32_le"
        ),
        CertainTy::Slice => matches!(m, "load_u64_le" | "load_u32_le" | "as_slice" | "slice"),
        CertainTy::Box => matches!(m, "get" | "as_ref" | "set" | "unbox" | "free"),
        CertainTy::Str => matches!(m, "as_bytes" | "load_u64_le" | "load_u32_le"),
        CertainTy::Array => matches!(m, "as_slice" | "slice"),
        CertainTy::SimdVec => matches!(
            m,
            "eq" | "add"
                | "sub"
                | "mul"
                | "div"
                | "min"
                | "max"
                | "fma"
                | "hsum"
                | "avg"
                | "or"
                | "and"
                | "xor"
                | "swizzle"
                | "alignr"
                | "count_eq"
                | "eq_mask"
                | "movemask"
                | "any_nonzero"
                | "shr_s"
                | "pack_u8_sat"
                | "store"
        ),
        CertainTy::SimdMask => matches!(m, "count" | "popcount"),
        CertainTy::Float => matches!(m, "floor" | "ceil" | "round" | "trunc" | "abs" | "sqrt"),
        CertainTy::Atomic => matches!(
            m,
            "load"
                | "load_acquire"
                | "store"
                | "store_release"
                | "fetch_add"
                | "fetch_sub"
                | "compare_exchange"
                | "swap"
                | "free"
        ),
        CertainTy::Option => matches!(m, "is_some" | "is_none"),
        CertainTy::Result => matches!(m, "is_ok" | "is_err"),
        CertainTy::User(_) => false,
    }
}

fn is_effect_ns(name: &str) -> bool {
    matches!(name, "Fs" | "Args" | "Clock" | "Net" | "Cuda" | "Ffi" | "Os" | "Target" | "Cpu")
}

fn is_buf_alias(name: &str) -> bool {
    matches!(
        name,
        "Buf"
            | "BufU8"
            | "BufU16"
            | "BufU32"
            | "BufU64"
            | "BufUsize"
            | "BufI8"
            | "BufI16"
            | "BufI32"
            | "BufI64"
            | "BufIsize"
            | "BufF32"
            | "BufF64"
            | "BufBool"
    )
}

fn is_slice_alias(name: &str) -> bool {
    matches!(
        name,
        "Slice"
            | "SliceU8"
            | "SliceU16"
            | "SliceU32"
            | "SliceU64"
            | "SliceUsize"
            | "SliceI8"
            | "SliceI16"
            | "SliceI32"
            | "SliceI64"
            | "SliceIsize"
            | "SliceF32"
            | "SliceF64"
            | "SliceBool"
    )
}

fn is_simd_vec(name: &str) -> bool {
    matches!(
        name,
        "u8x16"
            | "u8x32"
            | "u8x64"
            | "u8xN"
            | "i16x8"
            | "f32x4"
            | "f32x8"
            | "f32x16"
            | "f64x2"
            | "f64x4"
            | "f64x8"
    )
}

/// The same as `lex::end_of_spec_without_body`, for the tokens of this module.
fn end_of_spec_without_body(toks: &[TokItem], i: usize) -> Option<usize> {
    let at = |i: usize| toks.get(i).map(|t| &t.tok);
    let word = |i: usize, w: &str| matches!(at(i), Some(CgTok::Ident(s)) if s == w);
    if !word(i, "fn") || !matches!(at(i + 1), Some(CgTok::Ident(_))) || at(i + 2) != Some(&CgTok::LParen) {
        return None;
    }
    let mut p = i + 3;
    while at(p)? != &CgTok::RParen {
        if matches!(at(p), Some(CgTok::LParen | CgTok::LBrace)) {
            return None;
        }
        p += 1;
    }
    // `->` is an `Op` here.
    if at(p + 1) != Some(&CgTok::Op) || !matches!(at(p + 2), Some(CgTok::Ident(_))) {
        return None;
    }
    p += 3;
    if word(p, "with") && at(p + 1) == Some(&CgTok::LBrace) && at(p + 2) == Some(&CgTok::RBrace) {
        p += 3;
    }
    if at(p) == Some(&CgTok::Semi) {
        return Some(p + 1);
    }
    let goes_on = at(p) == Some(&CgTok::LBrace)
        || ["with", "requires", "ensures", "decreases"].iter().any(|w| word(p, w));
    (!goes_on).then_some(p)
}

fn skip_balanced(
    toks: &[TokItem],
    start: usize,
    open: &CgTok,
    close: &CgTok,
) -> Result<usize, String> {
    if toks.get(start).map(|t| &t.tok) != Some(open) {
        return Ok(start);
    }
    let is_angles = open == &CgTok::Lt && close == &CgTok::Gt;
    let mut i = start + 1;
    let mut depth = 1usize;
    while i < toks.len() && depth > 0 {
        if &toks[i].tok == open {
            depth += 1;
        } else if &toks[i].tok == close {
            depth -= 1;
        } else if is_angles && toks[i].tok == CgTok::Shr {
            if depth < 2 {
                return Err(
                    "source-binding FAIL: unbalanced `>>` in generic arguments (callgraph)"
                        .to_string(),
                );
            }
            depth -= 2;
        }
        i += 1;
    }
    if depth != 0 {
        return Err(format!(
            "source-binding FAIL: unbalanced delimiter `{open:?}` reached end of file (callgraph)"
        ));
    }
    Ok(i)
}

/// Speculative generic-argument skip at expression positions where `<` may be a
/// comparison operator (`a < b`). Handles `>>` (`CgTok::Shr`) as two `>` closers
/// and bails with `None` if it encounters a statement/block delimiter or EOF.
fn try_skip_generic_args(toks: &[TokItem], start: usize) -> Option<usize> {
    if toks.get(start).map(|t| &t.tok) != Some(&CgTok::Lt) {
        return None;
    }
    let mut i = start + 1;
    let mut depth = 1usize;
    while i < toks.len() && depth > 0 {
        match toks[i].tok {
            CgTok::Lt => depth += 1,
            CgTok::Gt => depth -= 1,
            CgTok::Shr => {
                if depth < 2 {
                    return None;
                }
                depth -= 2;
            }
            CgTok::Semi | CgTok::LBrace | CgTok::RBrace => return None,
            _ => {}
        }
        i += 1;
    }
    if depth == 0 { Some(i) } else { None }
}

/// Parse a type expression starting at `pos`, advancing `pos` past it.
/// Returns `Some(CertainTy)` ONLY when the type is unambiguously a known built-in
/// or a non-generic user struct/enum (never a type parameter or generic user type).
fn parse_type_toks(
    toks: &[TokItem],
    pos: &mut usize,
    tparams: &BTreeSet<String>,
    non_generic_types: &BTreeSet<String>,
) -> Result<Option<CertainTy>, String> {
    let Some(cur) = toks.get(*pos) else {
        return Ok(None);
    };
    match &cur.tok {
        CgTok::LBracket => {
            // Fixed-size array `[N]T`
            *pos = skip_balanced(toks, *pos, &CgTok::LBracket, &CgTok::RBracket)?;
            let _ = parse_type_toks(toks, pos, tparams, non_generic_types)?;
            Ok(Some(CertainTy::Array))
        }
        CgTok::LParen => {
            *pos = skip_balanced(toks, *pos, &CgTok::LParen, &CgTok::RParen)?;
            Ok(None)
        }
        CgTok::Ident(name) => {
            let name = name.clone();
            *pos += 1;
            let has_generics = if toks.get(*pos).map(|t| &t.tok) == Some(&CgTok::Lt) {
                *pos = skip_balanced(toks, *pos, &CgTok::Lt, &CgTok::Gt)?;
                true
            } else {
                false
            };
            if tparams.contains(&name) {
                return Ok(None);
            }
            if is_buf_alias(&name) {
                return Ok(Some(CertainTy::Buf));
            }
            if is_slice_alias(&name) {
                return Ok(Some(CertainTy::Slice));
            }
            if name == "Box" {
                return Ok(Some(CertainTy::Box));
            }
            if name == "Option" {
                return Ok(Some(CertainTy::Option));
            }
            if name == "Result" {
                return Ok(Some(CertainTy::Result));
            }
            if has_generics {
                return Ok(None);
            }
            Ok(match name.as_str() {
                "str" => Some(CertainTy::Str),
                "f32" | "f64" => Some(CertainTy::Float),
                "AtomicU32" | "AtomicU64" | "AtomicBool" => Some(CertainTy::Atomic),
                n if is_simd_vec(n) => Some(CertainTy::SimdVec),
                "u8x16_mask" | "u8x32_mask" | "u8x64_mask" | "u8xN_mask" => {
                    Some(CertainTy::SimdMask)
                }
                _ if non_generic_types.contains(&name) => Some(CertainTy::User(name)),
                _ => None,
            })
        }
        _ => Ok(None),
    }
}

fn parse_type_params(toks: &[TokItem], pos: &mut usize) -> Result<BTreeSet<String>, String> {
    let mut out = BTreeSet::new();
    if toks.get(*pos).map(|t| &t.tok) != Some(&CgTok::Lt) {
        return Ok(out);
    }
    let end = skip_balanced(toks, *pos, &CgTok::Lt, &CgTok::Gt)?;
    for item in &toks[*pos + 1..end.saturating_sub(1)] {
        if let CgTok::Ident(tp) = &item.tok {
            out.insert(tp.clone());
        }
    }
    *pos = end;
    Ok(out)
}

struct FnEntry {
    name: String,
    params: BTreeMap<String, CertainTy>,
    param_names: BTreeSet<String>,
    tparams: BTreeSet<String>,
    header_start: usize,
    body_start: usize,
    body_end: usize,
    has_complete_proof: bool,
    has_sorry: bool,
    has_decreases: bool,
}

struct EdgeSink {
    direct: BTreeSet<String>,
    cons: BTreeSet<String>,
    force_cons: bool,
}

impl EdgeSink {
    fn push_direct(&mut self, name: String) {
        if self.force_cons {
            self.cons.insert(name);
        } else {
            self.direct.insert(name);
        }
    }
    fn push_cons(&mut self, name: String) {
        self.cons.insert(name);
    }
}

pub(super) struct CgAnalysis {
    pub(super) unproven_deps: BTreeMap<String, Vec<String>>,
    pub(super) recursive_sccs: BTreeMap<String, BTreeSet<String>>,
    /// Each function whose `proof` block has the word `sorry`.
    pub(super) sorry_fns: BTreeSet<String>,
}

enum ParsedCgFn {
    Body(FnEntry),
    ExternDecl(String),
    None,
}

struct CgEnv {
    all_fns: BTreeSet<String>,
    all_methods: BTreeSet<(String, String)>,
    non_generic_types: BTreeSet<String>,
    struct_fields: BTreeMap<(String, String), CertainTy>,
    fn_values: BTreeSet<String>,
    enum_variants: BTreeSet<String>,
    non_callable_decls: BTreeSet<String>,
    extern_fns: BTreeSet<String>,
}

fn is_builtin_call_name(name: &str) -> bool {
    super::dups::is_reserved_builtin_fn_name(name)
}

fn is_non_indirect_call_ident(name: &str) -> bool {
    is_builtin_call_name(name)
        || matches!(
            name,
            "if" | "else"
                | "while"
                | "for"
                | "forall"
                | "exists"
                | "witness"
                | "match"
                | "return"
                | "let"
                | "mut"
                | "in"
                | "as"
                | "move"
                | "inout"
                | "break"
                | "continue"
                | "defer"
                | "scope"
                | "spawn"
                | "provide"
                | "check"
                | "use_lemma"
                | "requires"
                | "ensures"
                | "decreases"
                | "invariant"
        )
}

fn parse_fn_header_and_body(
    toks: &[TokItem],
    pos: &mut usize,
    impl_ty: Option<&str>,
    impl_tparams: &BTreeSet<String>,
    impl_non_generic: bool,
    non_generic_types: &BTreeSet<String>,
) -> Result<ParsedCgFn, String> {
    let short_name = match toks.get(*pos).map(|t| &t.tok) {
        Some(CgTok::Ident(n)) => n.clone(),
        _ => return Ok(ParsedCgFn::None),
    };
    *pos += 1;
    let mut tparams = impl_tparams.clone();
    tparams.extend(parse_type_params(toks, pos)?);
    if toks.get(*pos).map(|t| &t.tok) != Some(&CgTok::LParen) {
        return Ok(ParsedCgFn::None);
    }
    let params_end = skip_balanced(toks, *pos, &CgTok::LParen, &CgTok::RParen)?;
    let mut params = BTreeMap::new();
    let mut param_names = BTreeSet::new();
    let mut pi = *pos + 1;
    let p_limit = params_end.saturating_sub(1);
    while pi < p_limit {
        if matches!(&toks[pi].tok, CgTok::Ident(k) if k == "inout" || k == "move" || k == "mut") {
            pi += 1;
            continue;
        }
        let pname = match &toks[pi].tok {
            CgTok::Ident(n) => n.clone(),
            _ => {
                pi += 1;
                continue;
            }
        };
        if pname != "_" {
            param_names.insert(pname.clone());
        }
        pi += 1;
        if pname == "self" && toks.get(pi).map(|t| &t.tok) != Some(&CgTok::Colon) {
            if let Some(st) = impl_ty {
                if impl_non_generic {
                    params.insert("self".to_string(), CertainTy::User(st.to_string()));
                }
            }
        } else if toks.get(pi).map(|t| &t.tok) == Some(&CgTok::Colon) {
            pi += 1;
            if let Some(ct) = parse_type_toks(toks, &mut pi, &tparams, non_generic_types)? {
                params.insert(pname, ct);
            }
        }
        let mut depth = 0usize;
        let mut angle_depth = 0usize;
        while pi < p_limit {
            match toks[pi].tok {
                CgTok::LParen | CgTok::LBracket | CgTok::LBrace => depth += 1,
                CgTok::RParen | CgTok::RBracket | CgTok::RBrace => {
                    depth = depth.saturating_sub(1);
                }
                CgTok::Lt => angle_depth += 1,
                CgTok::Gt => angle_depth = angle_depth.saturating_sub(1),
                CgTok::Shr => angle_depth = angle_depth.saturating_sub(2),
                CgTok::Comma if depth == 0 && angle_depth == 0 => {
                    pi += 1;
                    break;
                }
                _ => {}
            }
            pi += 1;
        }
    }
    *pos = params_end;
    // Advance to function body `{`, skipping `with { ... }`, return type, `requires`, `ensures`, `decreases`
    // (including contract `match ... { ... }` / `if ... { ... }` blocks).
    let is_cg_contract_cont = |t: Option<&CgTok>| -> bool {
        matches!(
            t,
            Some(
                CgTok::LBrace | CgTok::Op | CgTok::FatArrow | CgTok::Lt | CgTok::Gt | CgTok::Shr
                    | CgTok::Dot | CgTok::LBracket | CgTok::RParen
            )
        ) || matches!(
            t,
            Some(CgTok::Ident(k))
                if matches!(k.as_str(), "requires" | "ensures" | "decreases" | "with" | "else" | "as")
        )
    };
    let mut has_effects = false;
    let mut has_decreases = false;
    let mut header_start: Option<usize> = None;
    let mut h_depth = 0usize;
    while *pos < toks.len() {
        match &toks[*pos].tok {
            CgTok::LParen | CgTok::LBracket => {
                h_depth += 1;
                *pos += 1;
            }
            CgTok::RParen | CgTok::RBracket => {
                h_depth = h_depth.saturating_sub(1);
                *pos += 1;
            }
            CgTok::Ident(k) if h_depth == 0 && k == "with" => {
                *pos += 1;
                if toks.get(*pos).map(|t| &t.tok) == Some(&CgTok::LBrace) {
                    let w_start = *pos;
                    let w_end = skip_balanced(toks, *pos, &CgTok::LBrace, &CgTok::RBrace)?;
                    let inner = &toks[w_start + 1..w_end.saturating_sub(1)];
                    let disallowed = inner.iter().any(|t| {
                        !matches!(&t.tok, CgTok::Comma)
                            && !matches!(&t.tok, CgTok::Ident(id) if id == "Alloc")
                    });
                    if disallowed {
                        has_effects = true;
                    }
                    *pos = w_end;
                }
            }
            CgTok::Ident(k) if h_depth == 0 && matches!(k.as_str(), "requires" | "ensures" | "decreases") => {
                if header_start.is_none() {
                    header_start = Some(*pos);
                }
                if k == "decreases" {
                    has_decreases = true;
                }
                *pos += 1;
            }
            CgTok::LBrace => {
                let end = skip_balanced(toks, *pos, &CgTok::LBrace, &CgTok::RBrace)?;
                if is_cg_contract_cont(toks.get(end).map(|t| &t.tok)) {
                    *pos = end;
                    continue;
                }
                break;
            }
            CgTok::Semi => {
                *pos += 1;
                return Ok(if impl_ty.is_none() {
                    ParsedCgFn::ExternDecl(short_name)
                } else {
                    ParsedCgFn::None
                });
            }
            CgTok::Ident(k)
                if h_depth == 0
                    && matches!(
                        k.as_str(),
                        "fn" | "pub" | "struct" | "enum" | "impl" | "theorem" | "lemma" | "extern" | "const" | "use" | "test" | "spec"
                    ) =>
            {
                return Ok(ParsedCgFn::None);
            }
            _ => *pos += 1,
        }
    }
    if toks.get(*pos).map(|t| &t.tok) != Some(&CgTok::LBrace) {
        return Ok(ParsedCgFn::None);
    }
    let body_start = *pos;
    let body_end = skip_balanced(toks, body_start, &CgTok::LBrace, &CgTok::RBrace)?;
    *pos = body_end;
    let mut has_complete_proof = false;
    let mut has_sorry = false;
    if matches!(toks.get(*pos).map(|t| &t.tok), Some(CgTok::Ident(k)) if k == "proof") {
        *pos += 1;
        if toks.get(*pos).map(|t| &t.tok) == Some(&CgTok::LBrace) {
            let p_start = *pos;
            let p_end = skip_balanced(toks, p_start, &CgTok::LBrace, &CgTok::RBrace)?;
            has_sorry = toks[p_start + 1..p_end.saturating_sub(1)]
                .iter()
                .any(|t| matches!(&t.tok, CgTok::Ident(id) if id == "sorry"));
            if !has_effects && p_end > p_start + 2 && !has_sorry {
                has_complete_proof = true;
            }
            *pos = p_end;
        }
    }
    let name = match impl_ty {
        Some(st) => format!("{st}::{short_name}"),
        None => short_name,
    };
    Ok(ParsedCgFn::Body(FnEntry {
        name,
        params,
        param_names,
        tparams,
        header_start: header_start.unwrap_or(body_start),
        body_start,
        body_end,
        has_complete_proof,
        has_sorry,
        has_decreases,
    }))
}

/// Resolve the receiver immediately preceding `dot_idx` ONLY if it is a simple variable
/// or a field chain `v.f1.f2` starting from a variable in `scope` through non-generic structs.
/// Returns `None` for any complex receiver (indexing, calls, parens, generic fields, etc.).
fn resolve_receiver_before_dot(
    toks: &[TokItem],
    dot_idx: usize,
    scope: &BTreeMap<String, CertainTy>,
    env: &CgEnv,
) -> Option<CertainTy> {
    if dot_idx == 0 {
        return None;
    }
    // Walk backwards over `Ident (. Ident)*`.
    let mut chain: Vec<&str> = Vec::new();
    let mut cur = dot_idx - 1;
    loop {
        match &toks[cur].tok {
            CgTok::Ident(name) => chain.push(name.as_str()),
            _ => return None,
        }
        if cur >= 2 && toks[cur - 1].tok == CgTok::Dot {
            cur -= 2;
        } else {
            break;
        }
    }
    // Ensure the chain isn't preceded by `.`, `::`, `]`, `)`, or `}` (which would mean
    // this identifier is a field/method/path segment on a larger expression).
    if cur > 0 {
        if matches!(
            toks[cur - 1].tok,
            CgTok::Dot | CgTok::ColonColon | CgTok::RBracket | CgTok::RParen | CgTok::RBrace
        ) {
            return None;
        }
    }
    chain.reverse();
    let root = *chain.first()?;
    let mut ty = scope.get(root)?.clone();
    for &field in &chain[1..] {
        match ty {
            CertainTy::User(st) => {
                ty = env.struct_fields.get(&(st, field.to_string()))?.clone();
            }
            _ => return None,
        }
    }
    Some(ty)
}

fn is_effect_receiver(toks: &[TokItem], dot_idx: usize) -> bool {
    if dot_idx == 0 {
        return false;
    }
    if let CgTok::Ident(ns) = &toks[dot_idx - 1].tok {
        if is_effect_ns(ns) {
            let prev_ok = dot_idx < 2
                || !matches!(
                    toks[dot_idx - 2].tok,
                    CgTok::Dot | CgTok::ColonColon | CgTok::RBracket | CgTok::RParen
                );
            return prev_ok;
        }
    }
    false
}

/// Infer a `CertainTy` for a simple `let` initializer ONLY for trivially unambiguous forms.
/// Returns `None` for everything else (`if`, `match`, index, `.pop()`, calls, etc.).
fn infer_simple_init(
    init: &[TokItem],
    scope: &BTreeMap<String, CertainTy>,
    env: &CgEnv,
) -> Option<CertainTy> {
    if init.is_empty() {
        return None;
    }
    // Single variable `x`
    if init.len() == 1 {
        if let CgTok::Ident(v) = &init[0].tok {
            return scope.get(v).cloned();
        }
        return None;
    }
    // Non-generic struct literal `S { ... }` covering the whole init
    if let CgTok::Ident(s) = &init[0].tok {
        if init.get(1).map(|t| &t.tok) == Some(&CgTok::LBrace)
            && skip_balanced(init, 1, &CgTok::LBrace, &CgTok::RBrace).ok() == Some(init.len())
            && env.non_generic_types.contains(s)
        {
            return Some(CertainTy::User(s.clone()));
        }
    }
    // Built-in constructors: `Buf[<T>]::(new|with_cap|zeros)(...)` or `Box[<T>]::new(...)`
    if let CgTok::Ident(tn) = &init[0].tok {
        let mut p = 1;
        if let Some(after_g) = try_skip_generic_args(init, p) {
            p = after_g;
        }
        if init.get(p).map(|t| &t.tok) == Some(&CgTok::ColonColon) {
            p += 1;
            if let Some(CgTok::Ident(mn)) = init.get(p).map(|t| &t.tok) {
                p += 1;
                if init.get(p).map(|t| &t.tok) == Some(&CgTok::LParen)
                    && skip_balanced(init, p, &CgTok::LParen, &CgTok::RParen).ok()
                        == Some(init.len())
                {
                    if is_buf_alias(tn) && matches!(mn.as_str(), "new" | "with_cap" | "zeros") {
                        return Some(CertainTy::Buf);
                    }
                    if tn == "Box" && mn == "new" {
                        return Some(CertainTy::Box);
                    }
                    if is_simd_vec(tn) && matches!(mn.as_str(), "load" | "splat") {
                        return Some(CertainTy::SimdVec);
                    }
                }
            }
        }
    }
    // Simple field access `v.f` (only through non-generic structs)
    if init.len() >= 3
        && init.len() % 2 == 1
        && matches!(init[0].tok, CgTok::Ident(_))
        && (1..init.len()).step_by(2).all(|k| init[k].tok == CgTok::Dot)
        && (2..init.len()).step_by(2).all(|k| matches!(init[k].tok, CgTok::Ident(_)))
    {
        let CgTok::Ident(root) = &init[0].tok else { return None };
        let mut ty = scope.get(root)?.clone();
        for k in (2..init.len()).step_by(2) {
            let CgTok::Ident(f) = &init[k].tok else { return None };
            match ty {
                CertainTy::User(st) => {
                    ty = env.struct_fields.get(&(st, f.clone()))?.clone();
                }
                _ => return None,
            }
        }
        return Some(ty);
    }
    None
}

/// Find the end index (exclusive) of a `let` initializer starting at `start` within `toks[..limit]`.
fn find_let_init_end(toks: &[TokItem], start: usize, limit: usize) -> usize {
    let mut i = start;
    let mut depth = 0usize;
    let mut last_line = toks.get(start).map(|t| t.line).unwrap_or(0);
    while i < limit {
        let t = &toks[i];
        if depth == 0 && t.tok == CgTok::Semi {
            return i;
        }
        if depth == 0 && i > start && t.line > last_line {
            let prev = &toks[i - 1].tok;
            let prev_ends_val = matches!(
                prev,
                CgTok::Ident(_) | CgTok::RParen | CgTok::RBracket | CgTok::RBrace | CgTok::Lit
            );
            let cur_continues = matches!(
                t.tok,
                CgTok::Dot | CgTok::ColonColon | CgTok::LParen | CgTok::LBracket | CgTok::Op
            ) || matches!(&t.tok, CgTok::Ident(k) if k == "else" || k == "as");
            if prev_ends_val && !cur_continues {
                return i;
            }
        }
        match t.tok {
            CgTok::LParen | CgTok::LBracket | CgTok::LBrace => depth += 1,
            CgTok::RParen | CgTok::RBracket | CgTok::RBrace => {
                if depth == 0 {
                    return i;
                }
                depth -= 1;
            }
            _ => {}
        }
        last_line = t.line;
        i += 1;
    }
    limit
}

fn unbind_pattern_idents(
    toks: &[TokItem],
    start: usize,
    end: usize,
    scope: &mut BTreeMap<String, CertainTy>,
    bound: &mut BTreeSet<String>,
    env: &CgEnv,
) {
    let mut depth = 0usize;
    for k in start..end {
        match &toks[k].tok {
            CgTok::LParen | CgTok::LBracket => depth += 1,
            CgTok::RParen | CgTok::RBracket => depth = depth.saturating_sub(1),
            CgTok::Ident(id) => {
                scope.remove(id);
                if id == "_" || matches!(id.as_str(), "true" | "false" | "None") {
                    continue;
                }
                let prev = if k > start { Some(&toks[k - 1].tok) } else { None };
                let next = if k + 1 < end { Some(&toks[k + 1].tok) } else { None };
                let adjacent_path = matches!(prev, Some(CgTok::ColonColon))
                    || matches!(next, Some(CgTok::ColonColon | CgTok::LParen | CgTok::LBrace));
                if adjacent_path {
                    continue;
                }
                if depth > 0
                    || (!matches!(id.as_str(), "Some" | "Ok" | "Err")
                        && !env.enum_variants.contains(id))
                {
                    bound.insert(id.clone());
                }
            }
            _ => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn scan_range(
    toks: &[TokItem],
    start: usize,
    end: usize,
    scope: &mut BTreeMap<String, CertainTy>,
    bound: &mut BTreeSet<String>,
    tparams: &BTreeSet<String>,
    env: &CgEnv,
    out: &mut EdgeSink,
    shadow_errs: &mut Vec<String>,
) {
    let mut i = start;
    while i < end {
        match &toks[i].tok {
            CgTok::LBrace => {
                let blk_end = match skip_balanced(toks, i, &CgTok::LBrace, &CgTok::RBrace) {
                    Ok(e) => e.min(end),
                    Err(msg) => {
                        shadow_errs.push(msg);
                        return;
                    }
                };
                let mut inner = scope.clone();
                let mut inner_b = bound.clone();
                scan_range(
                    toks,
                    i + 1,
                    blk_end.saturating_sub(1),
                    &mut inner,
                    &mut inner_b,
                    tparams,
                    env,
                    out,
                    shadow_errs,
                );
                i = blk_end;
                continue;
            }
            CgTok::Ident(kw) if kw == "if" || kw == "while" => {
                if matches!(toks.get(i + 1).map(|t| &t.tok), Some(CgTok::Ident(l)) if l == "let") {
                    let pat_start = i + 2;
                    let mut eq_idx = pat_start;
                    let mut depth = 0usize;
                    while eq_idx < end {
                        match toks[eq_idx].tok {
                            CgTok::LParen | CgTok::LBracket | CgTok::LBrace => depth += 1,
                            CgTok::RParen | CgTok::RBracket | CgTok::RBrace => {
                                depth = depth.saturating_sub(1);
                            }
                            CgTok::Eq if depth == 0 => break,
                            _ => {}
                        }
                        eq_idx += 1;
                    }
                    let mut brace_idx = (eq_idx + 1).min(end);
                    let mut sdepth = 0usize;
                    while brace_idx < end {
                        match toks[brace_idx].tok {
                            CgTok::LParen | CgTok::LBracket => sdepth += 1,
                            CgTok::RParen | CgTok::RBracket => sdepth = sdepth.saturating_sub(1),
                            CgTok::LBrace if sdepth == 0 => break,
                            _ => {}
                        }
                        brace_idx += 1;
                    }
                    if eq_idx < brace_idx {
                        scan_range(toks, eq_idx + 1, brace_idx, scope, bound, tparams, env, out, shadow_errs);
                    }
                    if brace_idx < end && toks[brace_idx].tok == CgTok::LBrace {
                        let blk_end = match skip_balanced(
                            toks,
                            brace_idx,
                            &CgTok::LBrace,
                            &CgTok::RBrace,
                        ) {
                            Ok(e) => e.min(end),
                            Err(msg) => {
                                shadow_errs.push(msg);
                                return;
                            }
                        };
                        let mut inner = scope.clone();
                        let mut inner_b = bound.clone();
                        unbind_pattern_idents(toks, pat_start, eq_idx, &mut inner, &mut inner_b, env);
                        scan_range(
                            toks,
                            brace_idx + 1,
                            blk_end.saturating_sub(1),
                            &mut inner,
                            &mut inner_b,
                            tparams,
                            env,
                            out,
                            shadow_errs,
                        );
                        i = blk_end;
                        continue;
                    }
                }
                i += 1;
                continue;
            }
            CgTok::Ident(kw) if kw == "for" || kw == "forall" || kw == "exists" => {
                if let Some(CgTok::Ident(v)) = toks.get(i + 1).map(|t| &t.tok) {
                    let v = v.clone();
                    if kw == "for" {
                        // Scan range expr up to `invariant`/`{` with outer scope, then `invariant` & body with `v` bound.
                        let mut brace_idx = i + 2;
                        let mut inv_idx: Option<usize> = None;
                        let mut depth = 0usize;
                        while brace_idx < end {
                            match &toks[brace_idx].tok {
                                CgTok::LParen | CgTok::LBracket => depth += 1,
                                CgTok::RParen | CgTok::RBracket => depth = depth.saturating_sub(1),
                                CgTok::Ident(k) if depth == 0 && k == "invariant" && inv_idx.is_none() => {
                                    inv_idx = Some(brace_idx);
                                }
                                CgTok::LBrace if depth == 0 => break,
                                _ => {}
                            }
                            brace_idx += 1;
                        }
                        let range_end = inv_idx.unwrap_or(brace_idx);
                        scan_range(toks, i + 2, range_end, scope, bound, tparams, env, out, shadow_errs);
                        let mut inner = scope.clone();
                        let mut inner_b = bound.clone();
                        inner.remove(&v);
                        if v != "_" {
                            inner_b.insert(v);
                        }
                        if let Some(ii) = inv_idx {
                            scan_range(toks, ii, brace_idx, &mut inner, &mut inner_b, tparams, env, out, shadow_errs);
                        }
                        if brace_idx < end && toks[brace_idx].tok == CgTok::LBrace {
                            let blk_end = match skip_balanced(
                                toks,
                                brace_idx,
                                &CgTok::LBrace,
                                &CgTok::RBrace,
                            ) {
                                Ok(e) => e.min(end),
                                Err(msg) => {
                                    shadow_errs.push(msg);
                                    return;
                                }
                            };
                            scan_range(
                                toks,
                                brace_idx + 1,
                                blk_end.saturating_sub(1),
                                &mut inner,
                                &mut inner_b,
                                tparams,
                                env,
                                out,
                                shadow_errs,
                            );
                            i = blk_end;
                            continue;
                        }
                    } else {
                        // `forall v in lo..hi: body`: conservatively track `v` in scope.
                        scope.remove(&v);
                        if v != "_" {
                            bound.insert(v);
                        }
                    }
                }
                i += 1;
                continue;
            }
            CgTok::Ident(kw) if kw == "match" => {
                let mut brace_idx = i + 1;
                let mut depth = 0usize;
                while brace_idx < end {
                    match toks[brace_idx].tok {
                        CgTok::LParen | CgTok::LBracket => depth += 1,
                        CgTok::RParen | CgTok::RBracket => depth = depth.saturating_sub(1),
                        CgTok::LBrace if depth == 0 => break,
                        _ => {}
                    }
                    brace_idx += 1;
                }
                scan_range(toks, i + 1, brace_idx, scope, bound, tparams, env, out, shadow_errs);
                if brace_idx < end && toks[brace_idx].tok == CgTok::LBrace {
                    let match_end = match skip_balanced(
                        toks,
                        brace_idx,
                        &CgTok::LBrace,
                        &CgTok::RBrace,
                    ) {
                        Ok(e) => e.min(end),
                        Err(msg) => {
                            shadow_errs.push(msg);
                            return;
                        }
                    };
                    // Scan each match arm `pat [if guard] => body` with all pattern idents tracked.
                    let mut arm_i = brace_idx + 1;
                    let body_limit = match_end.saturating_sub(1);
                    while arm_i < body_limit {
                        // Find `=>` at depth 0
                        let mut arrow = arm_i;
                        let mut ad = 0usize;
                        while arrow < body_limit {
                            match toks[arrow].tok {
                                CgTok::LParen | CgTok::LBracket | CgTok::LBrace => ad += 1,
                                CgTok::RParen | CgTok::RBracket | CgTok::RBrace => {
                                    ad = ad.saturating_sub(1);
                                }
                                CgTok::FatArrow if ad == 0 => break,
                                _ => {}
                            }
                            arrow += 1;
                        }
                        if arrow >= body_limit {
                            break;
                        }
                        // Pattern is `arm_i..guard_or_arrow`; any `if` at depth 0 starts a guard.
                        let mut guard_pos = None;
                        let mut pd = 0usize;
                        for (k, item) in toks.iter().enumerate().take(arrow).skip(arm_i) {
                            match &item.tok {
                                CgTok::LParen | CgTok::LBracket | CgTok::LBrace => pd += 1,
                                CgTok::RParen | CgTok::RBracket | CgTok::RBrace => {
                                    pd = pd.saturating_sub(1);
                                }
                                CgTok::Ident(id) if pd == 0 && id == "if" => {
                                    guard_pos = Some(k);
                                    break;
                                }
                                _ => {}
                            }
                        }
                        let pat_end = guard_pos.unwrap_or(arrow);
                        let mut arm_scope = scope.clone();
                        let mut arm_bound = bound.clone();
                        unbind_pattern_idents(toks, arm_i, pat_end, &mut arm_scope, &mut arm_bound, env);
                        if let Some(gp) = guard_pos {
                            scan_range(toks, gp + 1, arrow, &mut arm_scope, &mut arm_bound, tparams, env, out, shadow_errs);
                        }
                        // Find end of arm body: comma at depth 0, or after `{ ... }` block.
                        let body_start = arrow + 1;
                        let mut arm_end = body_start;
                        let mut bd = 0usize;
                        while arm_end < body_limit {
                            match toks[arm_end].tok {
                                CgTok::LParen | CgTok::LBracket | CgTok::LBrace => bd += 1,
                                CgTok::RParen | CgTok::RBracket => bd = bd.saturating_sub(1),
                                CgTok::RBrace => {
                                    bd = bd.saturating_sub(1);
                                    if bd == 0 && toks.get(body_start).map(|t| &t.tok) == Some(&CgTok::LBrace) {
                                        arm_end += 1;
                                        if toks.get(arm_end).map(|t| &t.tok) == Some(&CgTok::Comma) {
                                            arm_end += 1;
                                        }
                                        break;
                                    }
                                }
                                CgTok::Comma if bd == 0 => {
                                    arm_end += 1;
                                    break;
                                }
                                _ => {}
                            }
                            arm_end += 1;
                        }
                        scan_range(toks, body_start, arm_end, &mut arm_scope, &mut arm_bound, tparams, env, out, shadow_errs);
                        arm_i = arm_end;
                    }
                    i = match_end;
                    continue;
                }
                i += 1;
                continue;
            }
            CgTok::Ident(kw) if kw == "let" => {
                let mut p = i + 1;
                if matches!(toks.get(p).map(|t| &t.tok), Some(CgTok::Ident(m)) if m == "mut") {
                    p += 1;
                }
                let mut tuple_binds: Vec<String> = Vec::new();
                let bind_name = if let Some(CgTok::Ident(n)) = toks.get(p).map(|t| &t.tok) {
                    p += 1;
                    Some(n.clone())
                } else if toks.get(p).map(|t| &t.tok) == Some(&CgTok::LParen) {
                    let pend = match skip_balanced(toks, p, &CgTok::LParen, &CgTok::RParen) {
                        Ok(e) => e.min(end),
                        Err(msg) => {
                            shadow_errs.push(msg);
                            return;
                        }
                    };
                    for item in &toks[(p + 1)..pend.saturating_sub(1)] {
                        if let CgTok::Ident(n) = &item.tok {
                            if n != "_" && n != "mut" {
                                tuple_binds.push(n.clone());
                            }
                        }
                    }
                    p = pend;
                    None
                } else {
                    None
                };
                let explicit_ty = if toks.get(p).map(|t| &t.tok) == Some(&CgTok::Colon) {
                    p += 1;
                    match parse_type_toks(toks, &mut p, tparams, &env.non_generic_types) {
                        Ok(ty) => Some(ty),
                        Err(msg) => {
                            shadow_errs.push(msg);
                            return;
                        }
                    }
                } else {
                    None
                };
                while p < end && toks[p].tok != CgTok::Eq && toks[p].tok != CgTok::Semi {
                    p += 1;
                }
                if p < end && toks[p].tok == CgTok::Eq {
                    let init_start = p + 1;
                    let init_end = find_let_init_end(toks, init_start, end);
                    // Scan RHS with the OLD scope & bound set (before binding `bind_name`).
                    scan_range(toks, init_start, init_end, scope, bound, tparams, env, out, shadow_errs);
                    if let Some(name) = bind_name {
                        let new_ty = match explicit_ty {
                            Some(t) => t,
                            None => infer_simple_init(&toks[init_start..init_end], scope, env),
                        };
                        if let Some(t) = new_ty {
                            scope.insert(name.clone(), t);
                        } else {
                            // Critical: shadowed variable with unknown type MUST drop its old type!
                            scope.remove(&name);
                        }
                        if name != "_" {
                            bound.insert(name);
                        }
                    }
                    for tb in tuple_binds {
                        scope.remove(&tb);
                        bound.insert(tb);
                    }
                    i = if toks.get(init_end).map(|t| &t.tok) == Some(&CgTok::Semi) {
                        init_end + 1
                    } else {
                        init_end
                    };
                    continue;
                } else if let Some(name) = bind_name {
                    scope.remove(&name);
                    if name != "_" {
                        bound.insert(name);
                    }
                } else {
                    for tb in tuple_binds {
                        scope.remove(&tb);
                        bound.insert(tb);
                    }
                }
                i += 1;
                continue;
            }
            CgTok::Dot => {
                if let Some(CgTok::Ident(method)) = toks.get(i + 1).map(|t| &t.tok) {
                    let mut after = i + 2;
                    if let Some(next_after) = try_skip_generic_args(toks, after) {
                        after = next_after;
                    }
                    if toks.get(after).map(|t| &t.tok) == Some(&CgTok::LParen) {
                        if !is_effect_receiver(toks, i) {
                            match resolve_receiver_before_dot(toks, i, scope, env) {
                                Some(ty) if is_real_builtin_method(&ty, method) => {}
                                Some(CertainTy::User(st))
                                    if env.all_methods.contains(&(st.clone(), method.clone())) =>
                                {
                                    out.push_direct(format!("{st}::{method}"));
                                }
                                _ => {
                                    for (st, mn) in &env.all_methods {
                                        if mn == method {
                                            out.push_cons(format!("{st}::{mn}"));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                i += 1;
                continue;
            }
            CgTok::Ident(name) => {
                let prev = if i > start { Some(&toks[i - 1].tok) } else { None };
                let is_plain_ident = !matches!(prev, Some(CgTok::Dot | CgTok::ColonColon));
                if is_plain_ident {
                    // Static method call: `Type::method(...)` or `Type::<...>::method(...)`
                    let mut p = i + 1;
                    if toks.get(p).map(|t| &t.tok) == Some(&CgTok::ColonColon) {
                        p += 1;
                        if let Some(next_p) = try_skip_generic_args(toks, p) {
                            p = next_p;
                            if toks.get(p).map(|t| &t.tok) == Some(&CgTok::ColonColon) {
                                p += 1;
                            }
                        }
                        if let Some(CgTok::Ident(mn)) = toks.get(p).map(|t| &t.tok) {
                            let mut after = p + 1;
                            if let Some(next_after) = try_skip_generic_args(toks, after) {
                                after = next_after;
                            }
                            if toks.get(after).map(|t| &t.tok) == Some(&CgTok::LParen)
                                && env.all_methods.contains(&(name.clone(), mn.clone()))
                            {
                                out.push_direct(format!("{name}::{mn}"));
                            }
                        }
                    } else {
                        // Direct call: `foo(...)` or `foo<...>(...)`, OR indirect call `g(...)`!
                        if let Some(next_p) = try_skip_generic_args(toks, p) {
                            p = next_p;
                        }
                        if toks.get(p).map(|t| &t.tok) == Some(&CgTok::LParen) {
                            if bound.contains(name) {
                                // Local variable or parameter shadows a callee name:
                                // reject if it collides with a function, builtin, or enum variant,
                                // and ALWAYS treat it as an indirect call (never a direct global call).
                                if env.all_fns.contains(name)
                                    || env.enum_variants.contains(name)
                                    || is_builtin_call_name(name)
                                {
                                    shadow_errs.push(format!(
                                        "cannot call local variable or parameter `{name}` because it shadows a function, builtin, or enum variant"
                                    ));
                                }
                                for fv in &env.fn_values {
                                    out.push_cons(fv.clone());
                                }
                            } else if env.all_fns.contains(name) || env.extern_fns.contains(name) {
                                out.push_direct(name.clone());
                            } else if !is_non_indirect_call_ident(name)
                                && !env.enum_variants.contains(name)
                                && !env.non_callable_decls.contains(name)
                            {
                                // Indirect call through a function pointer variable/param `g(...)`:
                                // conservatively connect to every function used as a value.
                                for fv in &env.fn_values {
                                    out.push_cons(fv.clone());
                                }
                            }
                        }
                    }
                }
                i += 1;
                continue;
            }
            CgTok::RParen | CgTok::RBracket => {
                // Indirect call on an expression value on the same line, e.g. `(t.g)(n)` or `arr[i](n)`.
                if let Some(next) = toks.get(i + 1) {
                    if next.tok == CgTok::LParen && next.line == toks[i].line {
                        for fv in &env.fn_values {
                            out.push_cons(fv.clone());
                        }
                    }
                }
                i += 1;
                continue;
            }
            _ => {
                i += 1;
                continue;
            }
        }
    }
}

/// Independently verify that:
/// 1. No verified function/method in `src` can reach a direct or mutual recursion cycle
///    (even through unverified or generic helpers).
/// 2. Compute the exact sorted transitive set of unproven functions/methods (those lacking
///    a complete, `sorry`-free `proof { ... }`, excluding pure modeled built-ins and `spec fn`s)
///    reachable from each verified function/method.
/// 3. When `strict_termination` is `true`, reject any verified function/method with non-empty
///    unproven termination dependencies.
pub(super) fn check_callgraph_and_termination(
    src: &str,
    verified_roots: &BTreeSet<String>,
    strict_termination: bool,
) -> Result<CgAnalysis, String> {
    let toks = lex_cg(src)?;

    // Pass 1: collect all non-generic struct and enum names, plus enum variant names.
    let mut non_generic_types = BTreeSet::new();
    let mut enum_variants = BTreeSet::new();
    let mut i = 0;
    while i < toks.len() {
        match &toks[i].tok {
            CgTok::Ident(k) if k == "struct" => {
                if let Some(CgTok::Ident(name)) = toks.get(i + 1).map(|t| &t.tok) {
                    if toks.get(i + 2).map(|t| &t.tok) == Some(&CgTok::LBrace) {
                        non_generic_types.insert(name.clone());
                    }
                }
                i += 1;
            }
            CgTok::Ident(k) if k == "enum" => {
                if let Some(CgTok::Ident(name)) = toks.get(i + 1).map(|t| &t.tok) {
                    let mut p = i + 2;
                    if toks.get(p).map(|t| &t.tok) == Some(&CgTok::LBrace) {
                        non_generic_types.insert(name.clone());
                    } else if toks.get(p).map(|t| &t.tok) == Some(&CgTok::Lt) {
                        p = skip_balanced(&toks, p, &CgTok::Lt, &CgTok::Gt)?;
                    }
                    if toks.get(p).map(|t| &t.tok) == Some(&CgTok::LBrace) {
                        let e_end = skip_balanced(&toks, p, &CgTok::LBrace, &CgTok::RBrace)?;
                        let mut vi = p + 1;
                        let vlim = e_end.saturating_sub(1);
                        while vi < vlim {
                            if let CgTok::Ident(vname) = &toks[vi].tok {
                                enum_variants.insert(vname.clone());
                                vi += 1;
                                if toks.get(vi).map(|t| &t.tok) == Some(&CgTok::LParen) {
                                    vi = skip_balanced(&toks, vi, &CgTok::LParen, &CgTok::RParen)?;
                                }
                            } else {
                                vi += 1;
                            }
                        }
                    }
                }
                i += 1;
            }
            CgTok::LBrace => i = skip_balanced(&toks, i, &CgTok::LBrace, &CgTok::RBrace)?,
            _ => i += 1,
        }
    }

    // Pass 2: collect non-generic struct fields, all fn/method names, and all fn/method bodies.
    let empty_tp = BTreeSet::new();
    let mut struct_fields: BTreeMap<(String, String), CertainTy> = BTreeMap::new();
    let mut all_fns: BTreeSet<String> = BTreeSet::new();
    let mut all_methods: BTreeSet<(String, String)> = BTreeSet::new();
    let mut non_callable_decls: BTreeSet<String> = BTreeSet::new();
    let mut extern_fns: BTreeSet<String> = BTreeSet::new();
    let mut entries: Vec<FnEntry> = Vec::new();

    i = 0;
    while i < toks.len() {
        match &toks[i].tok {
            CgTok::Ident(k) if k == "pub" || k == "linear" => {
                i += 1;
            }
            CgTok::Ident(k) if k == "spec" || k == "theorem" || k == "lemma" || k == "test" => {
                if k == "spec" {
                    if let Some(end) = end_of_spec_without_body(&toks, i + 1) {
                        if let Some(CgTok::Ident(sname)) = toks.get(i + 2).map(|t| &t.tok) {
                            non_callable_decls.insert(sname.clone());
                        }
                        i = end;
                        continue;
                    }
                    if matches!(toks.get(i + 1).map(|t| &t.tok), Some(CgTok::Ident(f)) if f == "fn")
                    {
                        if let Some(CgTok::Ident(sname)) = toks.get(i + 2).map(|t| &t.tok) {
                            non_callable_decls.insert(sname.clone());
                        }
                    }
                } else if k == "theorem" || k == "lemma" {
                    if let Some(CgTok::Ident(tname)) = toks.get(i + 1).map(|t| &t.tok) {
                        non_callable_decls.insert(tname.clone());
                    }
                }
                i += 1;
                while i < toks.len() && toks[i].tok != CgTok::LBrace {
                    if matches!(&toks[i].tok, CgTok::Ident(w) if w == "with")
                        && toks.get(i + 1).map(|t| &t.tok) == Some(&CgTok::LBrace)
                    {
                        i = skip_balanced(&toks, i + 1, &CgTok::LBrace, &CgTok::RBrace)?;
                        continue;
                    }
                    i += 1;
                }
                if i < toks.len() {
                    i = skip_balanced(&toks, i, &CgTok::LBrace, &CgTok::RBrace)?;
                }
            }
            CgTok::Ident(k) if k == "struct" => {
                i += 1;
                if let Some(CgTok::Ident(sname)) = toks.get(i).map(|t| &t.tok).cloned() {
                    i += 1;
                    if toks.get(i).map(|t| &t.tok) == Some(&CgTok::LBrace)
                        && non_generic_types.contains(&sname)
                    {
                        let end = skip_balanced(&toks, i, &CgTok::LBrace, &CgTok::RBrace)?;
                        let mut fi = i + 1;
                        let flim = end.saturating_sub(1);
                        while fi < flim {
                            if matches!(&toks[fi].tok, CgTok::Ident(p) if p == "pub") {
                                fi += 1;
                                continue;
                            }
                            if let CgTok::Ident(fname) = &toks[fi].tok {
                                let fname = fname.clone();
                                fi += 1;
                                if toks.get(fi).map(|t| &t.tok) == Some(&CgTok::Colon) {
                                    fi += 1;
                                    if let Some(ct) = parse_type_toks(
                                        &toks,
                                        &mut fi,
                                        &empty_tp,
                                        &non_generic_types,
                                    )? {
                                        struct_fields.insert((sname.clone(), fname), ct);
                                    }
                                }
                            }
                            let mut d = 0usize;
                            let mut ad = 0usize;
                            while fi < flim {
                                match toks[fi].tok {
                                    CgTok::LParen | CgTok::LBracket => d += 1,
                                    CgTok::RParen | CgTok::RBracket => {
                                        d = d.saturating_sub(1);
                                    }
                                    CgTok::Lt => ad += 1,
                                    CgTok::Gt => ad = ad.saturating_sub(1),
                                    CgTok::Shr => ad = ad.saturating_sub(2),
                                    CgTok::Comma if d == 0 && ad == 0 => {
                                        fi += 1;
                                        break;
                                    }
                                    _ => {}
                                }
                                fi += 1;
                            }
                        }
                        i = end;
                    }
                }
            }
            CgTok::Ident(k) if k == "fn" => {
                i += 1;
                match parse_fn_header_and_body(
                    &toks,
                    &mut i,
                    None,
                    &empty_tp,
                    false,
                    &non_generic_types,
                )? {
                    ParsedCgFn::Body(ent) => {
                        all_fns.insert(ent.name.clone());
                        entries.push(ent);
                    }
                    ParsedCgFn::ExternDecl(name) => {
                        extern_fns.insert(name);
                    }
                    ParsedCgFn::None => {}
                }
            }
            CgTok::Ident(k) if k == "impl" => {
                i += 1;
                let impl_tparams = parse_type_params(&toks, &mut i)?;
                let ty_name = match toks.get(i).map(|t| &t.tok) {
                    Some(CgTok::Ident(n)) => {
                        i += 1;
                        n.clone()
                    }
                    _ => continue,
                };
                let has_type_args = toks.get(i).map(|t| &t.tok) == Some(&CgTok::Lt);
                if has_type_args {
                    i = skip_balanced(&toks, i, &CgTok::Lt, &CgTok::Gt)?;
                }
                while i < toks.len() && toks[i].tok != CgTok::LBrace {
                    i += 1;
                }
                if i >= toks.len() {
                    return Err(format!(
                        "source-binding FAIL: expected `{{` in `impl {ty_name}` (callgraph)"
                    ));
                }
                let impl_end = skip_balanced(&toks, i, &CgTok::LBrace, &CgTok::RBrace)?;
                let impl_non_generic = impl_tparams.is_empty()
                    && !has_type_args
                    && non_generic_types.contains(&ty_name);
                let mut mi = i + 1;
                let mlim = impl_end.saturating_sub(1);
                while mi < mlim {
                    match &toks[mi].tok {
                        CgTok::Ident(k) if k == "pub" => mi += 1,
                        CgTok::Ident(k) if k == "spec" => {
                            if end_of_spec_without_body(&toks, mi + 1).is_some() {
                                return Err(format!(
                                    "source-binding FAIL: a `spec fn` with no body cannot be in `impl {ty_name}`"
                                ));
                            }
                            mi += 1;
                            while mi < mlim && toks[mi].tok != CgTok::LBrace {
                                mi += 1;
                            }
                            if mi < mlim {
                                mi = skip_balanced(&toks, mi, &CgTok::LBrace, &CgTok::RBrace)?;
                            }
                        }
                        CgTok::Ident(k) if k == "fn" => {
                            mi += 1;
                            if let ParsedCgFn::Body(ent) = parse_fn_header_and_body(
                                &toks,
                                &mut mi,
                                Some(&ty_name),
                                &impl_tparams,
                                impl_non_generic,
                                &non_generic_types,
                            )? {
                                if let Some((_, short)) = ent.name.split_once("::") {
                                    all_methods.insert((ty_name.clone(), short.to_string()));
                                }
                                entries.push(ent);
                            }
                        }
                        CgTok::LBrace => {
                            mi = skip_balanced(&toks, mi, &CgTok::LBrace, &CgTok::RBrace)?;
                        }
                        _ => mi += 1,
                    }
                }
                i = impl_end;
            }
            CgTok::LBrace => i = skip_balanced(&toks, i, &CgTok::LBrace, &CgTok::RBrace)?,
            _ => i += 1,
        }
    }

    // Pass 2b: collect every function name used as a value (not directly called with `(`)
    // anywhere inside any function or method body.
    let mut fn_values: BTreeSet<String> = BTreeSet::new();
    for ent in &entries {
        let mut k = ent.body_start + 1;
        let lim = ent.body_end.saturating_sub(1);
        while k < lim {
            if let CgTok::Ident(name) = &toks[k].tok {
                if all_fns.contains(name) {
                    let prev = if k > ent.body_start { Some(&toks[k - 1].tok) } else { None };
                    let is_plain = !matches!(prev, Some(CgTok::Dot | CgTok::ColonColon));
                    let is_let_bind = matches!(prev, Some(CgTok::Ident(kw)) if kw == "let" || kw == "mut");
                    let mut p = k + 1;
                    if let Some(next_p) = try_skip_generic_args(&toks, p) {
                        p = next_p;
                    }
                    let is_direct_call = toks.get(p).map(|t| &t.tok) == Some(&CgTok::LParen);
                    if is_plain && !is_let_bind && !is_direct_call {
                        fn_values.insert(name.clone());
                    }
                }
            }
            k += 1;
        }
    }

    let env = CgEnv {
        all_fns,
        all_methods,
        non_generic_types,
        struct_fields,
        fn_values,
        enum_variants,
        non_callable_decls,
        extern_fns,
    };
    let mut proven_fns: BTreeSet<String> = BTreeSet::new();
    let mut decreases_fns: BTreeSet<String> = BTreeSet::new();
    let mut edges: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut cons_edges: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut runtime_edges: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut shadow_errs: Vec<String> = Vec::new();
    for ent in &entries {
        if ent.has_complete_proof {
            proven_fns.insert(ent.name.clone());
        }
        if ent.has_decreases {
            decreases_fns.insert(ent.name.clone());
        }
        let mut hdr_sink = EdgeSink { direct: BTreeSet::new(), cons: BTreeSet::new(), force_cons: true };
        if ent.header_start < ent.body_start {
            let mut h_scope = ent.params.clone();
            let mut h_bound = ent.param_names.clone();
            scan_range(
                &toks,
                ent.header_start,
                ent.body_start,
                &mut h_scope,
                &mut h_bound,
                &ent.tparams,
                &env,
                &mut hdr_sink,
                &mut shadow_errs,
            );
        }
        let mut scope = ent.params.clone();
        let mut bound = ent.param_names.clone();
        let mut body_sink = EdgeSink { direct: BTreeSet::new(), cons: BTreeSet::new(), force_cons: false };
        scan_range(
            &toks,
            ent.body_start + 1,
            ent.body_end.saturating_sub(1),
            &mut scope,
            &mut bound,
            &ent.tparams,
            &env,
            &mut body_sink,
            &mut shadow_errs,
        );
        let r_entry = runtime_edges.entry(ent.name.clone()).or_default();
        r_entry.extend(body_sink.direct.iter().cloned());
        r_entry.extend(body_sink.cons.iter().cloned());

        let c_entry = cons_edges.entry(ent.name.clone()).or_default();
        c_entry.extend(hdr_sink.cons.iter().cloned());
        c_entry.extend(body_sink.cons.iter().cloned());

        let e_entry = edges.entry(ent.name.clone()).or_default();
        e_entry.extend(body_sink.direct);
        e_entry.extend(hdr_sink.cons);
        e_entry.extend(body_sink.cons);
    }
    if let Some(msg) = shadow_errs.first() {
        return Err(format!("source-binding FAIL: {msg}"));
    }

    // Compute SCCs over `edges` using Tarjan's algorithm.
    let mut all_nodes: BTreeSet<&str> = BTreeSet::new();
    for (u, vs) in &edges {
        all_nodes.insert(u.as_str());
        for v in vs {
            all_nodes.insert(v.as_str());
        }
    }
    struct Tarjan<'a> {
        edges: &'a BTreeMap<String, BTreeSet<String>>,
        index: usize,
        indices: BTreeMap<&'a str, usize>,
        lowlink: BTreeMap<&'a str, usize>,
        stack: Vec<&'a str>,
        on_stack: BTreeSet<&'a str>,
        sccs: Vec<BTreeSet<String>>,
    }
    impl<'a> Tarjan<'a> {
        fn strongconnect(&mut self, v: &'a str) {
            self.indices.insert(v, self.index);
            self.lowlink.insert(v, self.index);
            self.index += 1;
            self.stack.push(v);
            self.on_stack.insert(v);
            if let Some(ws) = self.edges.get(v) {
                for w in ws {
                    let w_str = w.as_str();
                    if !self.indices.contains_key(w_str) {
                        self.strongconnect(w_str);
                        let lw = self.lowlink[w_str];
                        if lw < self.lowlink[v] {
                            self.lowlink.insert(v, lw);
                        }
                    } else if self.on_stack.contains(w_str) {
                        let iw = self.indices[w_str];
                        if iw < self.lowlink[v] {
                            self.lowlink.insert(v, iw);
                        }
                    }
                }
            }
            if self.lowlink[v] == self.indices[v] {
                let mut comp = BTreeSet::new();
                while let Some(w) = self.stack.pop() {
                    self.on_stack.remove(w);
                    comp.insert(w.to_string());
                    if w == v {
                        break;
                    }
                }
                self.sccs.push(comp);
            }
        }
    }
    let mut tarjan = Tarjan {
        edges: &edges,
        index: 0,
        indices: BTreeMap::new(),
        lowlink: BTreeMap::new(),
        stack: Vec::new(),
        on_stack: BTreeSet::new(),
        sccs: Vec::new(),
    };
    for &n in &all_nodes {
        if !tarjan.indices.contains_key(n) {
            tarjan.strongconnect(n);
        }
    }

    let mut recursive_sccs: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut invalid_sccs: Vec<BTreeSet<String>> = Vec::new();
    for comp in tarjan.sccs {
        let is_cyclic = comp.len() > 1
            || comp
                .iter()
                .next()
                .is_some_and(|u| edges.get(u).is_some_and(|ns| ns.contains(u)));
        if !is_cyclic {
            continue;
        }
        let all_proven = comp.iter().all(|u| proven_fns.contains(u));
        let all_decreases = comp.iter().all(|u| decreases_fns.contains(u));
        let no_cons_intra = comp.iter().all(|u| {
            cons_edges
                .get(u)
                .is_none_or(|cs| cs.iter().all(|v| !comp.contains(v)))
        });
        if all_proven && all_decreases && no_cons_intra {
            for u in &comp {
                recursive_sccs.insert(u.clone(), comp.clone());
            }
        } else {
            invalid_sccs.push(comp);
        }
    }

    fn find_cycle_in_scc<'a>(
        start: &'a str,
        scc: &BTreeSet<String>,
        edges: &'a BTreeMap<String, BTreeSet<String>>,
    ) -> Option<String> {
        fn dfs<'a>(
            node: &'a str,
            scc: &BTreeSet<String>,
            edges: &'a BTreeMap<String, BTreeSet<String>>,
            state: &mut BTreeMap<&'a str, u8>,
            stack: &mut Vec<&'a str>,
        ) -> Option<String> {
            state.insert(node, 1);
            stack.push(node);
            if let Some(nxts) = edges.get(node) {
                for nx in nxts {
                    if !scc.contains(nx.as_str()) {
                        continue;
                    }
                    let s = state.get(nx.as_str()).copied().unwrap_or(0);
                    if s == 1 {
                        let pos = stack.iter().position(|&x| x == nx.as_str()).unwrap_or(0);
                        let mut cyc: Vec<&str> = stack[pos..].to_vec();
                        cyc.push(nx.as_str());
                        return Some(cyc.join(" -> "));
                    }
                    if s == 0 {
                        if let Some(c) = dfs(nx.as_str(), scc, edges, state, stack) {
                            return Some(c);
                        }
                    }
                }
            }
            stack.pop();
            state.insert(node, 2);
            None
        }
        let mut state = BTreeMap::new();
        let mut stack = Vec::new();
        dfs(start, scc, edges, &mut state, &mut stack)
    }

    let mut unproven_deps: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for root in verified_roots {
        let mut reach_all: BTreeSet<&str> = BTreeSet::new();
        let mut rq: std::collections::VecDeque<&str> = std::collections::VecDeque::new();
        reach_all.insert(root.as_str());
        rq.push_back(root.as_str());
        while let Some(cur) = rq.pop_front() {
            if let Some(nxts) = edges.get(cur) {
                for nxt in nxts {
                    if reach_all.insert(nxt.as_str()) {
                        rq.push_back(nxt.as_str());
                    }
                }
            }
        }
        for bad_scc in &invalid_sccs {
            if let Some(entry) = bad_scc
                .contains(root)
                .then_some(root.as_str())
                .or_else(|| bad_scc.iter().map(|s| s.as_str()).find(|n| reach_all.contains(n)))
            {
                let cyc = find_cycle_in_scc(entry, bad_scc, &edges)
                    .unwrap_or_else(|| format!("{entry} -> {entry}"));
                return Err(format!(
                    "source-binding FAIL: verified fn `{root}` reaches recursive call cycle `{cyc}` without a termination proof"
                ));
            }
        }

        let mut visited: BTreeSet<&str> = BTreeSet::new();
        let mut queue: std::collections::VecDeque<&str> = std::collections::VecDeque::new();
        if let Some(direct) = runtime_edges.get(root.as_str()) {
            for nxt in direct {
                if visited.insert(nxt.as_str()) {
                    queue.push_back(nxt.as_str());
                }
            }
        }
        let mut unproven: BTreeSet<String> = BTreeSet::new();
        while let Some(cur) = queue.pop_front() {
            if cur != root.as_str() && !proven_fns.contains(cur) {
                unproven.insert(cur.to_string());
            }
            if let Some(nxts) = runtime_edges.get(cur) {
                for nxt in nxts {
                    if visited.insert(nxt.as_str()) {
                        queue.push_back(nxt.as_str());
                    }
                }
            }
        }
        if !unproven.is_empty() {
            let deps: Vec<String> = unproven.into_iter().collect();
            if strict_termination {
                return Err(format!(
                    "source-binding FAIL: verified fn `{root}` depends on unproven function(s) for termination: {} (--strict-termination)",
                    deps.join(", ")
                ));
            }
            unproven_deps.insert(root.clone(), deps);
        }
    }
    let sorry_fns = entries.iter().filter(|e| e.has_sorry).map(|e| e.name.clone()).collect();
    Ok(CgAnalysis { unproven_deps, recursive_sccs, sorry_fns })
}
