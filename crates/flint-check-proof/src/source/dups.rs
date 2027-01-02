//! Independent duplicate-definition and flattened-symbol-collision checker for `flint-check-proof --source`.
//!
//! Uses the single shared lexer (`super::lex::lex`) over the combined source (entry file + all
//! `use`-imported files) and rejects:
//! - duplicate functions (`fn`, `extern fn`, `spec fn`, `theorem`, `lemma`), generic or not
//! - duplicate structs / enums (shared type namespace), generic or not
//! - duplicate fields within a struct and duplicate variants within an enum
//! - duplicate constants
//! - duplicate methods per type across all `impl` blocks, generic or not
//! - mixed verified/unverified `@cfg` pairs for the same function or method
//! - collisions between flattened method names (`Type__method`) and free function names, or
//!   between two distinct `(Type, method)` pairs flattening to the same `Type__method`
//!
//! Only duplicates whose `@cfg(...)` conditions are provably mutually exclusive
//! (e.g. `@cfg(macos)` vs `@cfg(linux)`, or `@cfg(x)` vs `@cfg(!x)` / `@cfg(not(x))`)
//! are permitted.

use super::lex::{Tok, lex};
use std::collections::{BTreeMap, BTreeSet};

/// Independent reserved builtin free-function list for `flint-check-proof` (zero imports
/// from the compiler). User free functions (`fn`, `extern fn`, `spec fn`, `theorem`, `lemma`,
/// generic or not, including imported files) may not use these names or the `__flint_` prefix.
/// Methods inside `impl` blocks are unaffected.
const RESERVED_BUILTIN_FNS: &[&str] = &[
    "min",
    "max",
    "select",
    "trailing_zeros",
    "leading_zeros",
    "count_ones",
    "wrapping_add",
    "wrapping_sub",
    "wrapping_mul",
    "saturating_add",
    "saturating_sub",
    "sqrt",
    "abs",
    "floor",
    "ceil",
    "round",
    "trunc",
    "fma",
    "f32_to_bits",
    "f32_from_bits",
    "f64_to_bits",
    "f64_from_bits",
    "fmt",
    "fmt_ln",
    "consume",
    "eq",
    "cmp_ord",
    "fast_hash_of",
    "hash_of",
    "sip_hash_of",
    "size_of",
    "__mem_alloc",
    "__mem_free",
    "__mem_load_u8",
    "__mem_load_u32",
    "__mem_load_u64",
    "__mem_store_u8",
    "__mem_store_u32",
    "__mem_store_u64",
    "__slice_from_raw",
    "__array_from_raw",
    "__slice_ptr",
    "__str_ptr",
    "Some",
    "None",
    "Ok",
    "Err",
    "old",
    "assert",
    "assert_eq",
    "print",
    "println",
    "panic",
    "sizeof",
    "alignof",
    "load_u16_le",
    "load_u32_le",
    "load_u64_le",
    "store_u16_le",
    "store_u32_le",
    "store_u64_le",
];

pub(super) fn is_reserved_builtin_fn_name(name: &str) -> bool {
    name.starts_with("__flint_") || RESERVED_BUILTIN_FNS.contains(&name)
}

#[derive(Clone, Debug, Default)]
struct CfgCond {
    pos: BTreeSet<String>,
    neg: BTreeSet<String>,
}

impl CfgCond {
    fn merge(&self, other: &CfgCond) -> CfgCond {
        let mut out = self.clone();
        out.pos.extend(other.pos.iter().cloned());
        out.neg.extend(other.neg.iter().cloned());
        out
    }
}

/// Whether no target has both flags: two architectures, two systems, or a system that does not
/// run on that architecture.
fn no_target_has_both(a: &str, b: &str) -> bool {
    const TARGETS: [&[&str]; 5] = [
        &["arm64", "macos"],
        &["arm64", "linux"],
        &["x86_64", "linux"],
        &["x86_64", "windows"],
        &["wasm32"],
    ];
    let known = |f: &str| TARGETS.iter().any(|t| t.contains(&f));
    known(a) && known(b) && !TARGETS.iter().any(|t| t.contains(&a) && t.contains(&b))
}

fn cfgs_mutually_exclusive(a: &CfgCond, b: &CfgCond) -> bool {
    if a.pos.iter().any(|f| b.neg.contains(f)) || b.pos.iter().any(|f| a.neg.contains(f)) {
        return true;
    }
    for fa in &a.pos {
        if b.pos.iter().any(|fb| no_target_has_both(fa, fb)) {
            return true;
        }
    }
    false
}

fn skip_bal(toks: &[Tok], start: usize, open: &Tok, close: &Tok) -> Result<usize, String> {
    if toks.get(start) != Some(open) {
        return Ok(start);
    }
    let is_angles = open == &Tok::Lt && close == &Tok::Gt;
    let mut depth = 0usize;
    let mut i = start;
    while i < toks.len() {
        if &toks[i] == open {
            depth += 1;
        } else if &toks[i] == close {
            depth -= 1;
            if depth == 0 {
                return Ok(i + 1);
            }
        } else if is_angles && toks[i] == Tok::Shr {
            // Nested generics like `P<P<u8>>` lex `>>` as a single `Tok::Shr`.
            if depth < 2 {
                return Err("source-binding FAIL: unbalanced `>>` in generic arguments".to_string());
            }
            depth -= 2;
            if depth == 0 {
                return Ok(i + 1);
            }
        }
        i += 1;
    }
    Err(format!(
        "source-binding FAIL: unbalanced delimiter `{open:?}` reached end of file"
    ))
}

fn parse_attr(toks: &[Tok], i: &mut usize, cfg: &mut CfgCond) -> Result<(), String> {
    *i += 1;
    let Some(Tok::Ident(aname)) = toks.get(*i) else {
        return Ok(());
    };
    let is_cfg = aname == "cfg";
    *i += 1;
    if toks.get(*i) != Some(&Tok::LParen) {
        return Ok(());
    }
    let end = skip_bal(toks, *i, &Tok::LParen, &Tok::RParen)?;
    if is_cfg {
        let mut p = *i + 1;
        let lim = end.saturating_sub(1);
        while p < lim {
            match toks.get(p) {
                Some(Tok::Bang) => {
                    if let Some(Tok::Ident(f)) = toks.get(p + 1) {
                        cfg.neg.insert(f.clone());
                        p += 2;
                        continue;
                    }
                }
                Some(Tok::Ident(k)) if k == "not" && toks.get(p + 1) == Some(&Tok::LParen) => {
                    let nend = skip_bal(toks, p + 1, &Tok::LParen, &Tok::RParen)?;
                    if let Some(Tok::Ident(f)) = toks.get(p + 2) {
                        cfg.neg.insert(f.clone());
                    }
                    p = nend;
                    continue;
                }
                // `key = "value"` is one flag, and not the two flags `key` and `value`.
                Some(Tok::Ident(k)) if toks.get(p + 1) == Some(&Tok::Eq) => {
                    if let Some(Tok::Ident(v) | Tok::Str(v)) = toks.get(p + 2) {
                        cfg.pos.insert(format!("{k}={v}"));
                    }
                    p += 3;
                    continue;
                }
                Some(Tok::Ident(f)) => {
                    cfg.pos.insert(f.clone());
                }
                // The compiler reads `"linux"` as `linux`, and `"!linux"` as `not(linux)`.
                Some(Tok::Str(f)) => {
                    match f.strip_prefix('!') {
                        Some(f) => cfg.neg.insert(f.to_string()),
                        None => cfg.pos.insert(f.clone()),
                    };
                }
                _ => {}
            }
            p += 1;
        }
    }
    *i = end;
    Ok(())
}

pub(super) fn is_item_start(toks: &[Tok], i: usize) -> bool {
    match toks.get(i) {
        Some(Tok::At) => true,
        Some(Tok::Ident(k)) => match k.as_str() {
            "pub" | "fn" | "spec" | "extern" | "struct" | "enum" | "linear" | "const" | "impl"
            | "theorem" | "lemma" => true,
            "use" | "test" => matches!(toks.get(i + 1), Some(Tok::Str(_))),
            _ => false,
        },
        _ => false,
    }
}

fn skip_fn_tail(toks: &[Tok], i: &mut usize, is_thm: bool) -> Result<bool, String> {
    let mut verified = is_thm;
    if toks.get(*i) == Some(&Tok::Lt) {
        *i = skip_bal(toks, *i, &Tok::Lt, &Tok::Gt)?;
    }
    if toks.get(*i) == Some(&Tok::LParen) {
        *i = skip_bal(toks, *i, &Tok::LParen, &Tok::RParen)?;
    }
    while *i < toks.len() {
        match &toks[*i] {
            Tok::Ident(k) if k == "with" => {
                *i += 1;
                if toks.get(*i) == Some(&Tok::LBrace) {
                    *i = skip_bal(toks, *i, &Tok::LBrace, &Tok::RBrace)?;
                }
            }
            Tok::Ident(k) if k == "ensures" => {
                verified = true;
                *i += 1;
            }
            Tok::LBrace => {
                *i = skip_bal(toks, *i, &Tok::LBrace, &Tok::RBrace)?;
                let is_cont = matches!(
                    toks.get(*i),
                    Some(
                        Tok::LBrace
                            | Tok::AndAnd | Tok::OrOr | Tok::FatArrow
                            | Tok::EqEq | Tok::Ne | Tok::Lt | Tok::Le | Tok::Gt | Tok::Ge
                            | Tok::Plus | Tok::Minus | Tok::Star | Tok::Slash | Tok::Percent
                            | Tok::Amp | Tok::Pipe | Tok::Caret | Tok::Shl | Tok::Shr
                            | Tok::Dot | Tok::LBracket | Tok::RParen
                    )
                ) || matches!(
                    toks.get(*i),
                    Some(Tok::Ident(k))
                        if matches!(k.as_str(), "requires" | "ensures" | "decreases" | "with" | "else" | "as")
                );
                if is_cont {
                    continue;
                }
                if matches!(toks.get(*i), Some(Tok::Ident(k)) if k == "proof") {
                    verified = true;
                    *i += 1;
                    if toks.get(*i) == Some(&Tok::LBrace) {
                        *i = skip_bal(toks, *i, &Tok::LBrace, &Tok::RBrace)?;
                    }
                }
                return Ok(verified);
            }
            Tok::Semi | Tok::Eof => {
                *i += 1;
                return Ok(verified);
            }
            _ if is_item_start(toks, *i) => return Ok(verified),
            _ => *i += 1,
        }
    }
    Ok(verified)
}

fn check_struct_fields(sname: &str, toks: &[Tok], body_start: usize, body_end: usize) -> Result<(), String> {
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut p = body_start + 1;
    let lim = body_end.saturating_sub(1);
    while p < lim {
        if matches!(toks.get(p), Some(Tok::Ident(k)) if k == "pub") {
            p += 1;
            continue;
        }
        if let Some(Tok::Ident(fname)) = toks.get(p) {
            if toks.get(p + 1) == Some(&Tok::Colon) {
                if !seen.insert(fname.clone()) {
                    return Err(format!(
                        "source-binding FAIL: duplicate field `{fname}` in struct `{sname}`"
                    ));
                }
                p += 2;
                let mut depth = 0usize;
                let mut angle_depth = 0usize;
                while p < lim {
                    match toks[p] {
                        Tok::LParen | Tok::LBracket | Tok::LBrace => depth += 1,
                        Tok::RParen | Tok::RBracket | Tok::RBrace => {
                            if depth == 0 {
                                return Err(format!(
                                    "source-binding FAIL: unbalanced closing delimiter in field `{fname}` of struct `{sname}`"
                                ));
                            }
                            depth -= 1;
                        }
                        Tok::Lt => angle_depth += 1,
                        Tok::Gt => {
                            if angle_depth == 0 {
                                return Err(format!(
                                    "source-binding FAIL: unbalanced `>` in field `{fname}` of struct `{sname}`"
                                ));
                            }
                            angle_depth -= 1;
                        }
                        Tok::Shr => {
                            if angle_depth < 2 {
                                return Err(format!(
                                    "source-binding FAIL: unbalanced `>>` in field `{fname}` of struct `{sname}`"
                                ));
                            }
                            angle_depth -= 2;
                        }
                        Tok::Comma if depth == 0 && angle_depth == 0 => {
                            p += 1;
                            break;
                        }
                        _ => {}
                    }
                    p += 1;
                }
                if depth != 0 || angle_depth != 0 {
                    return Err(format!(
                        "source-binding FAIL: unbalanced generic/type delimiters in field `{fname}` of struct `{sname}`"
                    ));
                }
                continue;
            }
        }
        p += 1;
    }
    Ok(())
}

fn check_enum_variants(ename: &str, toks: &[Tok], body_start: usize, body_end: usize) -> Result<(), String> {
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut p = body_start + 1;
    let lim = body_end.saturating_sub(1);
    while p < lim {
        if let Some(Tok::Ident(vname)) = toks.get(p) {
            if !seen.insert(vname.clone()) {
                return Err(format!(
                    "source-binding FAIL: duplicate variant `{vname}` in enum `{ename}`"
                ));
            }
            p += 1;
            if toks.get(p) == Some(&Tok::LParen) {
                p = skip_bal(toks, p, &Tok::LParen, &Tok::RParen)?;
            }
            while p < lim && toks[p] != Tok::Comma {
                p += 1;
            }
            if p < lim && toks[p] == Tok::Comma {
                p += 1;
            }
            continue;
        }
        p += 1;
    }
    Ok(())
}

pub(super) fn check_no_duplicate_definitions(src: &str) -> Result<(), String> {
    let toks = lex(src)?;
    let mut fns: BTreeMap<String, Vec<(CfgCond, bool)>> = BTreeMap::new();
    let mut types: BTreeMap<String, Vec<CfgCond>> = BTreeMap::new();
    let mut consts: BTreeMap<String, Vec<CfgCond>> = BTreeMap::new();
    let mut methods: BTreeMap<(String, String), Vec<(CfgCond, bool)>> = BTreeMap::new();
    // Track flattened `Type__method` and free function symbols to catch any cross-namespace collision.
    let mut flattened: BTreeMap<String, Vec<(CfgCond, String)>> = BTreeMap::new();
    // Track generic functions so `fn g<T>` colliding with a legacy `g__<type>` name is caught independently.
    let mut generic_fns: Vec<(String, CfgCond)> = Vec::new();

    let mut i = 0usize;
    let mut cur_cfg = CfgCond::default();
    while i < toks.len() {
        match &toks[i] {
            Tok::Eof => break,
            Tok::At => {
                parse_attr(&toks, &mut i, &mut cur_cfg)?;
            }
            Tok::Ident(k) if k == "pub" || k == "linear" => {
                i += 1;
            }
            Tok::Ident(k) if k == "extern" => {
                i += 1;
                if matches!(toks.get(i), Some(Tok::Str(_))) {
                    i += 1;
                }
            }
            Tok::Ident(k) if k == "spec" => {
                i += 1;
            }
            Tok::Ident(k) if k == "fn" || k == "theorem" || k == "lemma" => {
                let is_thm = k == "theorem" || k == "lemma";
                let cfg = std::mem::take(&mut cur_cfg);
                i += 1;
                let Some(Tok::Ident(name)) = toks.get(i).cloned() else {
                    continue;
                };
                if is_reserved_builtin_fn_name(&name) {
                    return Err(format!(
                        "source-binding FAIL: cannot define function `{name}`: name is reserved for a compiler builtin or internal symbol"
                    ));
                }
                i += 1;
                let is_generic = toks.get(i) == Some(&Tok::Lt);
                if is_generic {
                    generic_fns.push((name.clone(), cfg.clone()));
                }
                let is_ver = skip_fn_tail(&toks, &mut i, is_thm)?;
                let prevs = fns.entry(name.clone()).or_default();
                for (pcfg, pver) in prevs.iter() {
                    if !cfgs_mutually_exclusive(pcfg, &cfg) {
                        return Err(format!("source-binding FAIL: duplicate function `{name}`"));
                    }
                    if *pver != is_ver {
                        return Err(format!(
                            "source-binding FAIL: mixed verified/unverified `@cfg` definitions for `{name}`"
                        ));
                    }
                }
                prevs.push((cfg.clone(), is_ver));
                let fprevs = flattened.entry(name.clone()).or_default();
                for (pcfg, origin) in fprevs.iter() {
                    if origin != &name && !cfgs_mutually_exclusive(pcfg, &cfg) {
                        return Err(format!(
                            "source-binding FAIL: function `{name}` collides with flattened method `{origin}`"
                        ));
                    }
                }
                fprevs.push((cfg, name));
            }
            Tok::Ident(k) if k == "struct" => {
                let cfg = std::mem::take(&mut cur_cfg);
                i += 1;
                let Some(Tok::Ident(name)) = toks.get(i).cloned() else {
                    continue;
                };
                i += 1;
                if toks.get(i) == Some(&Tok::Lt) {
                    i = skip_bal(&toks, i, &Tok::Lt, &Tok::Gt)?;
                }
                let prevs = types.entry(name.clone()).or_default();
                if prevs.iter().any(|pc| !cfgs_mutually_exclusive(pc, &cfg)) {
                    return Err(format!("source-binding FAIL: duplicate struct/type `{name}`"));
                }
                prevs.push(cfg);
                if toks.get(i) == Some(&Tok::LBrace) {
                    let end = skip_bal(&toks, i, &Tok::LBrace, &Tok::RBrace)?;
                    check_struct_fields(&name, &toks, i, end)?;
                    i = end;
                }
            }
            Tok::Ident(k) if k == "enum" => {
                let cfg = std::mem::take(&mut cur_cfg);
                i += 1;
                let Some(Tok::Ident(name)) = toks.get(i).cloned() else {
                    continue;
                };
                i += 1;
                if toks.get(i) == Some(&Tok::Lt) {
                    i = skip_bal(&toks, i, &Tok::Lt, &Tok::Gt)?;
                }
                let prevs = types.entry(name.clone()).or_default();
                if prevs.iter().any(|pc| !cfgs_mutually_exclusive(pc, &cfg)) {
                    return Err(format!("source-binding FAIL: duplicate enum/type `{name}`"));
                }
                prevs.push(cfg);
                if toks.get(i) == Some(&Tok::LBrace) {
                    let end = skip_bal(&toks, i, &Tok::LBrace, &Tok::RBrace)?;
                    check_enum_variants(&name, &toks, i, end)?;
                    i = end;
                }
            }
            Tok::Ident(k) if k == "const" => {
                let cfg = std::mem::take(&mut cur_cfg);
                i += 1;
                let Some(Tok::Ident(name)) = toks.get(i).cloned() else {
                    continue;
                };
                i += 1;
                let prevs = consts.entry(name.clone()).or_default();
                if prevs.iter().any(|pc| !cfgs_mutually_exclusive(pc, &cfg)) {
                    return Err(format!("source-binding FAIL: duplicate constant `{name}`"));
                }
                prevs.push(cfg);
                while i < toks.len() {
                    match &toks[i] {
                        Tok::Semi | Tok::Eof => {
                            i += 1;
                            break;
                        }
                        Tok::LBrace => i = skip_bal(&toks, i, &Tok::LBrace, &Tok::RBrace)?,
                        Tok::LBracket => i = skip_bal(&toks, i, &Tok::LBracket, &Tok::RBracket)?,
                        Tok::LParen => i = skip_bal(&toks, i, &Tok::LParen, &Tok::RParen)?,
                        _ if is_item_start(&toks, i) => break,
                        _ => i += 1,
                    }
                }
            }
            Tok::Ident(k) if k == "impl" => {
                let icfg = std::mem::take(&mut cur_cfg);
                i += 1;
                if toks.get(i) == Some(&Tok::Lt) {
                    i = skip_bal(&toks, i, &Tok::Lt, &Tok::Gt)?;
                }
                let Some(Tok::Ident(ty_name)) = toks.get(i).cloned() else {
                    continue;
                };
                i += 1;
                if toks.get(i) == Some(&Tok::Lt) {
                    i = skip_bal(&toks, i, &Tok::Lt, &Tok::Gt)?;
                }
                while i < toks.len() && toks[i] != Tok::LBrace && toks[i] != Tok::Eof {
                    i += 1;
                }
                if toks.get(i) != Some(&Tok::LBrace) {
                    return Err(format!(
                        "source-binding FAIL: expected `{{` in `impl {ty_name}`"
                    ));
                }
                let impl_end = skip_bal(&toks, i, &Tok::LBrace, &Tok::RBrace)?;
                let mut mi = i + 1;
                let mlim = impl_end.saturating_sub(1);
                let mut mcfg_cur = CfgCond::default();
                while mi < mlim {
                    match &toks[mi] {
                        Tok::At => parse_attr(&toks, &mut mi, &mut mcfg_cur)?,
                        Tok::Ident(mk) if mk == "pub" || mk == "spec" => mi += 1,
                        Tok::Ident(mk) if mk == "extern" => {
                            mi += 1;
                            if matches!(toks.get(mi), Some(Tok::Str(_))) {
                                mi += 1;
                            }
                        }
                        Tok::Ident(mk) if mk == "fn" => {
                            let mcfg = icfg.merge(&std::mem::take(&mut mcfg_cur));
                            mi += 1;
                            let Some(Tok::Ident(mname)) = toks.get(mi).cloned() else {
                                continue;
                            };
                            mi += 1;
                            let is_ver = skip_fn_tail(&toks, &mut mi, false)?;
                            let key = (ty_name.clone(), mname.clone());
                            let prevs = methods.entry(key).or_default();
                            for (pcfg, pver) in prevs.iter() {
                                if !cfgs_mutually_exclusive(pcfg, &mcfg) {
                                    return Err(format!(
                                        "source-binding FAIL: duplicate method `{ty_name}::{mname}`"
                                    ));
                                }
                                if *pver != is_ver {
                                    return Err(format!(
                                        "source-binding FAIL: mixed verified/unverified `@cfg` definitions for `{ty_name}::{mname}`"
                                    ));
                                }
                            }
                            prevs.push((mcfg.clone(), is_ver));
                            let flat = format!("{ty_name}__{mname}");
                            let label = format!("{ty_name}::{mname}");
                            let fprevs = flattened.entry(flat).or_default();
                            for (pcfg, origin) in fprevs.iter() {
                                if origin != &label && !cfgs_mutually_exclusive(pcfg, &mcfg) {
                                    return Err(format!(
                                        "source-binding FAIL: flattened method `{label}` collides with `{origin}`"
                                    ));
                                }
                            }
                            fprevs.push((mcfg, label));
                        }
                        Tok::LBrace => mi = skip_bal(&toks, mi, &Tok::LBrace, &Tok::RBrace)?,
                        _ => mi += 1,
                    }
                }
                i = impl_end;
            }
            Tok::Ident(k) if k == "test" => {
                cur_cfg = CfgCond::default();
                i += 1;
                while i < toks.len() && toks[i] != Tok::LBrace && toks[i] != Tok::Eof {
                    i += 1;
                }
                if toks.get(i) == Some(&Tok::LBrace) {
                    i = skip_bal(&toks, i, &Tok::LBrace, &Tok::RBrace)?;
                }
            }
            Tok::Ident(k) if k == "use" => {
                cur_cfg = CfgCond::default();
                i += 1;
                if matches!(toks.get(i), Some(Tok::Str(_))) {
                    i += 1;
                }
                if matches!(toks.get(i), Some(Tok::Ident(a)) if a == "as") {
                    i += 2;
                }
            }
            Tok::LBrace => {
                cur_cfg = CfgCond::default();
                i = skip_bal(&toks, i, &Tok::LBrace, &Tok::RBrace)?;
            }
            _ => {
                i += 1;
            }
        }
    }
    for (gname, gcfg) in &generic_fns {
        let pfx = format!("{gname}__");
        for (fname, entries) in &fns {
            if fname.starts_with(&pfx)
                && entries.iter().any(|(fcfg, _)| !cfgs_mutually_exclusive(gcfg, fcfg))
            {
                return Err(format!(
                    "source-binding FAIL: generic function `{gname}` collides with flattened name `{fname}`"
                ));
            }
        }
    }
    Ok(())
}
