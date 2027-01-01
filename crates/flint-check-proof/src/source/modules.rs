//! Files with a name (`use "x.fl" as x`) for `flint-check-proof --source`.
//!
//! The rest of the checker reads one text with all items in it. This module makes that text. The
//! items of a file with a name get a prefix that no source can contain: item `f` of the first such
//! file becomes `__m0$q$f`. This is also the name in the trace. If the two are not the same, the
//! names in the trace do not exist in the source, and the checker rejects it.
//!
//! A name in a file means one of these, in this order:
//! 1. `alias::name`: the item `name` of the file `alias`.
//! 2. The item with that name in the same file.
//! 3. An item of a file with no name.
//!
//! It works on tokens, so it does not know the scope of a local variable. If a constant and a
//! local variable in one item have the same name, it stops: a wrong guess could change the value.

use super::lex::{Tok, lex_with_spans};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// The file that an alias refers to: `None` if the items of that file have no prefix.
pub(super) type Aliases = BTreeMap<String, Option<String>>;

pub(super) struct Use {
    pub(super) path: String,
    pub(super) alias: Option<String>,
}

/// Each `use` at the top of a file.
pub(super) fn uses(toks: &[Tok]) -> Vec<Use> {
    let (mut i, mut depth, mut out) = (0usize, 0usize, Vec::new());
    while i < toks.len() {
        match &toks[i] {
            Tok::LBrace => depth += 1,
            Tok::RBrace => depth = depth.saturating_sub(1),
            Tok::Ident(k) if depth == 0 && k == "use" => {
                if let Some(Tok::Str(path)) = toks.get(i + 1) {
                    let alias = match (toks.get(i + 2), toks.get(i + 3)) {
                        (Some(Tok::Ident(a)), Some(Tok::Ident(n))) if a == "as" => Some(n.clone()),
                        _ => None,
                    };
                    out.push(Use { path: path.clone(), alias });
                    i += 2;
                    continue;
                }
            }
            _ => {}
        }
        i += 1;
    }
    out
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Type,
    Const,
    /// `fn`, `extern fn`, `spec fn`, `theorem`, `lemma`.
    Fn,
}

fn item_kind(word: &str) -> Option<Kind> {
    match word {
        "struct" | "enum" => Some(Kind::Type),
        "const" => Some(Kind::Const),
        "fn" | "theorem" | "lemma" => Some(Kind::Fn),
        _ => None,
    }
}

fn ident(t: Option<&Tok>) -> Option<&str> {
    match t {
        Some(Tok::Ident(s)) => Some(s),
        _ => None,
    }
}

/// The items of one file, and the position of the word (`fn`, `impl`, ..) that starts each one.
fn items(toks: &[Tok]) -> (BTreeMap<&str, Kind>, Vec<usize>) {
    let (mut names, mut starts, mut depth) = (BTreeMap::new(), Vec::new(), 0usize);
    for (i, t) in toks.iter().enumerate() {
        match t {
            Tok::LBrace | Tok::LParen | Tok::LBracket => depth += 1,
            Tok::RBrace | Tok::RParen | Tok::RBracket => depth = depth.saturating_sub(1),
            Tok::Ident(w) if depth == 0 => {
                let name = ident(toks.get(i + 1));
                if let (Some(k), Some(n)) = (item_kind(w), name) {
                    names.insert(n, k);
                    starts.push(i);
                } else if w == "impl" && name.is_some() || w == "test" {
                    starts.push(i);
                }
            }
            _ => {}
        }
    }
    (names, starts)
}

/// Is token `i` followed by `:` because it is the name of a parameter or a field? In
/// `forall i in 0..N: ..`, the token before `:` is a value, and `const N: u64` is an item.
fn is_label(toks: &[Tok], i: usize, in_struct: bool) -> bool {
    toks.get(i + 1) == Some(&Tok::Colon)
        && !(i > 0 && ident(toks.get(i - 1)) == Some("const"))
        && (in_struct
            || i == 0
            || matches!(toks[i - 1], Tok::LBrace | Tok::LParen | Tok::Comma | Tok::Ident(_)))
}

/// Does the source give this name to a local variable at token `i`?
fn is_binder(toks: &[Tok], i: usize, in_struct: bool) -> bool {
    let word = |k: usize| i.checked_sub(k).and_then(|j| ident(toks.get(j)));
    is_label(toks, i, in_struct)
        || matches!(word(1), Some("let" | "mut" | "for" | "forall" | "exists" | "intro"))
}

/// Give the full name to each item that `src` uses or defines. `src` must have no `$` in a name.
pub(super) fn rename(src: &str, prefix: Option<&str>, aliases: &Aliases) -> Result<String, String> {
    if prefix.is_none() && aliases.is_empty() {
        return Ok(src.to_string());
    }
    let (toks, spans) = lex_with_spans(src)?;
    let (names, starts) = items(&toks);
    let full = |p: Option<&str>, n: &str| p.map_or_else(|| n.to_string(), |p| format!("{p}$q${n}"));

    let mut out = String::with_capacity(src.len() + src.len() / 8);
    let (mut copied, mut next_item) = (0usize, 0usize);
    let (mut word, mut parens) = ("", 0usize);
    let mut bound: BTreeSet<&str> = BTreeSet::new();
    let mut i = 0;
    while i < toks.len() {
        if starts.get(next_item) == Some(&i) {
            word = ident(toks.get(i)).unwrap_or("");
            next_item += 1;
            parens = 0;
            let end = starts.get(next_item).copied().unwrap_or(toks.len());
            bound = (i..end)
                .filter(|&j| is_binder(&toks, j, word == "struct"))
                .filter_map(|j| ident(toks.get(j)))
                .collect();
        }
        match toks[i] {
            Tok::LParen => parens += 1,
            Tok::RParen => parens = parens.saturating_sub(1),
            _ => {}
        }
        let Some(name) = ident(toks.get(i)) else {
            i += 1;
            continue;
        };
        let before = i.checked_sub(1).map(|j| &toks[j]);
        if matches!(before, Some(Tok::Dot | Tok::ColonColon | Tok::At)) {
            i += 1;
            continue;
        }
        if toks.get(i + 1) == Some(&Tok::ColonColon) {
            if let (Some(p), Some(item)) = (aliases.get(name), ident(toks.get(i + 2))) {
                out.push_str(&src[copied..spans[i].0]);
                out.push_str(&full(p.as_deref(), item));
                copied = spans[i + 2].1;
                i += 3;
                continue;
            }
        }
        let called = toks.get(i + 1) == Some(&Tok::LParen);
        // A method has the name of its type in front of it, and not the name of the file.
        let is_method = word == "impl" && matches!(before, Some(Tok::Ident(w)) if w == "fn");
        // A variant can have the name of a type. In `enum E { A(B) }`, only `B` is a type.
        let is_variant = word == "enum" && parens == 0 && !matches!(before, Some(Tok::Ident(w)) if w == "enum");
        let rename = match names.get(name) {
            _ if prefix.is_none() || is_method || is_variant || is_label(&toks, i, word == "struct") => false,
            None => false,
            Some(Kind::Type) => true,
            Some(Kind::Fn) => called || !bound.contains(name),
            Some(Kind::Const) if bound.contains(name) => {
                return Err(format!(
                    "source-binding FAIL: a constant and a local variable have the name `{name}` in a file that has a name (`use .. as`)"
                ));
            }
            Some(Kind::Const) => true,
        };
        if rename {
            out.push_str(&src[copied..spans[i].0]);
            out.push_str(&full(prefix, name));
            copied = spans[i].1;
        }
        i += 1;
    }
    out.push_str(&src[copied..]);
    Ok(out)
}

/// The files that the loader has read, in the order of the compiler.
#[derive(Default)]
pub(super) struct Loaded {
    prefixes: BTreeMap<PathBuf, Option<String>>,
    active: BTreeSet<PathBuf>,
    next_id: usize,
    pub(super) text: String,
}

/// Add `file`, and first the files that it uses, to `st.text`. Gives the prefix of its items.
pub(super) fn load(
    file: &Path,
    src: &str,
    prefix: Option<String>,
    resolve: &dyn Fn(&str, &Path) -> Result<PathBuf, String>,
    st: &mut Loaded,
) -> Result<Option<String>, String> {
    if let Some(p) = st.prefixes.get(file) {
        return Ok(p.clone());
    }
    if !st.active.insert(file.to_path_buf()) {
        return Err(format!("source-binding FAIL: circular `use` of `{}`", file.display()));
    }
    let (toks, _) = lex_with_spans(src)?;
    if toks.iter().any(|t| matches!(t, Tok::Ident(n) if n.contains('$'))) {
        return Err(format!("source-binding FAIL: a name in `{}` contains `$`", file.display()));
    }
    let dir = file.parent().unwrap_or_else(|| Path::new("."));
    let mut aliases = Aliases::new();
    for u in uses(&toks) {
        let target = resolve(&u.path, dir)?;
        let target = std::fs::canonicalize(&target).unwrap_or(target);
        let p = if let Some(p) = st.prefixes.get(&target) {
            p.clone()
        } else {
            let text = std::fs::read_to_string(&target).map_err(|e| {
                format!("source-binding FAIL: failed to load import `{}` (`{}`): {e}", u.path, target.display())
            })?;
            let p = u.alias.as_ref().map(|_| {
                st.next_id += 1;
                format!("__m{}", st.next_id - 1)
            });
            load(&target, &text, p, resolve, st)?
        };
        if let Some(a) = u.alias {
            aliases.insert(a, p);
        }
    }
    let text = rename(src, prefix.as_deref(), &aliases)?;
    if !st.text.is_empty() {
        st.text.push('\n');
    }
    st.text.push_str(&text);
    st.active.remove(file);
    st.prefixes.insert(file.to_path_buf(), prefix.clone());
    Ok(prefix)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn named(src: &str) -> String {
        rename(src, Some("M"), &Aliases::from([("a".into(), Some("A".into())), ("g".into(), None)])).unwrap()
    }

    #[test]
    fn items_of_the_file_get_its_prefix() {
        assert_eq!(
            named("const K: u64 = 1\nfn f(x: P) -> u64 { h(x.f) + K }\nstruct P { f: u64 }\nfn h(f: u64) -> u64 { f }"),
            "const M$q$K: u64 = 1\nfn M$q$f(x: M$q$P) -> u64 { M$q$h(x.f) + M$q$K }\nstruct M$q$P { f: u64 }\nfn M$q$h(f: u64) -> u64 { f }"
        );
    }

    #[test]
    fn an_alias_gives_the_prefix_of_its_file() {
        assert_eq!(named("fn f() -> u64 { a::x(1) + a::K + a::T::new(2).a + g::y(3) }"),
            "fn M$q$f() -> u64 { A$q$x(1) + A$q$K + A$q$T::new(2).a + y(3) }");
    }

    #[test]
    fn local_variables_methods_and_text_stay() {
        assert_eq!(
            named("fn n(x: u64) -> u64 { let n = x // n(K)\n n + n(1) }\nimpl P { fn n(self) -> u64 { \"n\" self.n() } }"),
            "fn M$q$n(x: u64) -> u64 { let n = x // n(K)\n n + M$q$n(1) }\nimpl P { fn n(self) -> u64 { \"n\" self.n() } }"
        );
    }

    #[test]
    fn a_variant_can_have_the_name_of_a_type() {
        assert_eq!(named("struct T { x: u64 }\nenum E { T(T), N }"), "struct M$q$T { x: u64 }\nenum M$q$E { T(M$q$T), N }");
    }

    #[test]
    fn a_value_before_a_colon_is_not_a_label() {
        assert_eq!(named("const K: u64 = 1\ntheorem t() ensures forall i in 0..K: i < K { omega }"),
            "const M$q$K: u64 = 1\ntheorem M$q$t() ensures forall i in 0..M$q$K: i < M$q$K { omega }");
    }

    #[test]
    fn a_constant_with_the_name_of_a_local_variable_is_an_error() {
        for f in ["fn f(k: u64) -> u64 { k }", "fn f() -> u64 { let mut k = 2 k }", "fn f() -> u64 { for k in 0..2 {} k }"] {
            assert!(rename(&format!("const k: u64 = 1\n{f}"), Some("M"), &Aliases::new()).is_err(), "{f}");
        }
    }
}
