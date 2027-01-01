//! Content hash of one proof and of everything that proof can look up.
//!
//! The prover looks up specs, theorems, functions, methods, types and constants by name only. So
//! the facts available to one item are a subset of the declarations whose names occur in it,
//! directly or through those declarations. `DepIndex` computes that set from the words in the
//! syntax tree. A word that is not really a reference (for example a local variable with the name
//! of a function) only adds a dependency, which can cause an extra proof but never a stale one.
//!
//! What a dependency adds to the hash:
//! - a spec function, type or constant: all of it;
//! - a function or method with a contract: its signature, its contract, and if it has a proof;
//! - a function or method with no contract: all of it;
//! - a theorem: its statement, and only if it is declared before the item that uses it.
//!
//! Source positions are not part of the hash, so an edit above an item does not change its hash.

use crate::{vcg, KERNEL_VERSION};
use flint_core::Sha256;
use flint_syntax::*;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::{Debug, Write};
use std::sync::OnceLock;

/// Debug text without the source positions. Text in string literals stays as it is.
pub(crate) fn text_of(v: &impl Debug) -> String {
    let mut raw = String::new();
    let _ = write!(raw, "{v:?}");
    let bytes = raw.as_bytes();
    let mut out = String::with_capacity(raw.len() / 2);
    let (mut i, mut from) = (0, 0);
    let mut quote: Option<u8> = None;
    while i < bytes.len() {
        match quote {
            Some(q) => {
                if bytes[i] == b'\\' {
                    i += 1;
                } else if bytes[i] == q {
                    quote = None;
                }
                i += 1;
            }
            None if bytes[i] == b'"' || bytes[i] == b'\'' => {
                quote = Some(bytes[i]);
                i += 1;
            }
            None if bytes[i..].starts_with(b"Span { ") => {
                out.push_str(&raw[from..i]);
                while bytes[i] != b'}' {
                    i += 1;
                }
                i += 1;
                from = i;
            }
            None => i += 1,
        }
    }
    out.push_str(&raw[from.min(raw.len())..]);
    out
}

fn for_each_word<'t>(text: &'t str, mut f: impl FnMut(&'t str)) {
    for w in text.split(|c: char| !(c.is_alphanumeric() || c == '_' || c == '$')) {
        if w.is_empty() {
            continue;
        }
        f(w);
        if w.contains('$') {
            // A generic instance, `name$g$u64$e`, also depends on `name` and on its type arguments.
            for part in w.split('$').filter(|p| !p.is_empty()) {
                f(part);
            }
        }
    }
}

fn hash_str(h: &mut Sha256, s: &str) {
    h.update(&(s.len() as u64).to_le_bytes());
    h.update(s.as_bytes());
}

fn sha(s: &str) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(s.as_bytes());
    h.finalize()
}

fn has_contract(f: &FnDecl) -> bool {
    !f.requires.is_empty() || !f.ensures.is_empty() || f.decreases.is_some() || f.proof.is_some()
}

/// The part of a function that its callers can see.
fn fn_text(f: &FnDecl) -> String {
    if !has_contract(f) {
        // `sig_end_pos` and `with_effects_end` are source positions, so name the other fields.
        return format!("{} {}", fn_head_text(f), text_of(&f.body));
    }
    let proof = match &f.proof {
        None => "no proof",
        Some(steps) if steps.is_empty() => "empty proof",
        Some(steps) if vcg::proof_steps_contain_sorry(steps) => "sorry proof",
        Some(_) => "proof",
    };
    format!("{} {proof}", fn_head_text(f))
}

fn fn_head_text(f: &FnDecl) -> String {
    text_of(&(
        (&f.attrs, f.is_spec, f.spec_mode, f.is_extern_c, &f.name, &f.type_params),
        (&f.params, &f.ret_ty, &f.effects),
        (&f.requires, &f.ensures, &f.decreases),
    ))
}

fn fn_full_text(f: &FnDecl) -> String {
    format!("{} {} {}", fn_head_text(f), text_of(&f.body), text_of(&f.proof))
}

fn theorem_statement_text(t: &TheoremDecl) -> String {
    text_of(&(t.is_lemma, &t.name, &t.params, &t.requires, &t.ensures))
}

/// A declaration. Its text is read only when a proof reaches it, because most programs have many
/// more functions than proofs.
#[derive(Clone, Copy)]
enum Decl<'a> {
    Spec(&'a FnDecl),
    Fn(&'a FnDecl),
    Method(&'a str, &'a FnDecl),
    Struct(&'a StructDecl),
    Enum(&'a EnumDecl),
    Const(&'a ConstDecl, Option<&'a vcg::ConstVal>),
    Theorem(&'a TheoremDecl),
}

impl Decl<'_> {
    fn text(&self) -> String {
        match self {
            Decl::Spec(f) => fn_full_text(f),
            Decl::Fn(f) => fn_text(f),
            Decl::Method(ty, f) => format!("{ty} {}", fn_text(f)),
            Decl::Struct(s) => text_of(&(&s.attrs, s.is_linear, &s.name, &s.type_params, &s.fields)),
            Decl::Enum(e) => text_of(&(&e.attrs, &e.name, &e.type_params, &e.variants)),
            Decl::Const(c, v) => {
                let value = v.map(|cv| format!("{} {}", cv.ty.as_str(), cv.val.to_decimal()));
                format!("{} {}", text_of(&(&c.attrs, &c.ty, &c.value)), value.unwrap_or_default())
            }
            Decl::Theorem(t) => theorem_statement_text(t),
        }
    }
}

struct Node<'a> {
    /// What is declared, so that a struct and a function with equal text are not equal.
    kind: &'static str,
    name: String,
    decl: Decl<'a>,
    /// The digest of the text, and the declarations whose names are in it.
    read: OnceLock<([u8; 32], Vec<u32>)>,
}

pub(crate) struct DepIndex<'a> {
    nodes: Vec<Node<'a>>,
    by_name: HashMap<&'a str, Vec<u32>>,
    /// Theorem name -> (node, position among the items of the program).
    theorems: HashMap<&'a str, (u32, usize)>,
}

/// The declarations that one proof can use. The prover gets only these, so that a dependency that
/// is not in the hash is also not available to the proof.
#[derive(Default)]
pub(crate) struct Closure {
    pub hash: String,
    used: BTreeMap<&'static str, BTreeSet<String>>,
    pub theorems: BTreeSet<String>,
}

impl Closure {
    pub(crate) fn names(&self, kind: &str) -> impl Iterator<Item = &String> {
        self.used.get(kind).into_iter().flatten()
    }

    /// The part of `all` that is in the closure.
    pub(crate) fn part<V: Clone>(&self, kind: &str, all: &BTreeMap<String, V>) -> BTreeMap<String, V> {
        self.names(kind).filter_map(|n| all.get(n).map(|v| (n.clone(), v.clone()))).collect()
    }

    pub(crate) fn methods<'a>(
        &self,
        all: &BTreeMap<(String, String), &'a FnDecl>,
    ) -> BTreeMap<(String, String), &'a FnDecl> {
        self.names("method")
            .filter_map(|n| {
                let (ty, m) = n.rsplit_once("::")?;
                let key = (ty.to_string(), m.to_string());
                all.get(&key).map(|f| (key, *f))
            })
            .collect()
    }
}

/// The item whose proof is hashed.
#[derive(Clone, Copy)]
pub(crate) enum Root<'a> {
    Spec(&'a FnDecl),
    Theorem(&'a TheoremDecl),
    Fn { f: &'a FnDecl, qname: &'a str, rec_scc: &'a BTreeSet<String> },
    /// Only the check that `requires` can be true, for a function with no proof.
    Requires { f: &'a FnDecl, qname: &'a str },
}

impl<'a> DepIndex<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        prog: &'a Program,
        specs: &'a BTreeMap<String, &'a FnDecl>,
        fns: &'a BTreeMap<String, &'a FnDecl>,
        structs: &'a BTreeMap<String, &'a StructDecl>,
        enums: &'a BTreeMap<String, &'a EnumDecl>,
        methods: &'a BTreeMap<(String, String), &'a FnDecl>,
        const_decls: &'a BTreeMap<String, &'a ConstDecl>,
        consts: &'a BTreeMap<String, vcg::ConstVal>,
    ) -> Self {
        let mut ix = DepIndex { nodes: Vec::new(), by_name: HashMap::new(), theorems: HashMap::new() };
        for (name, f) in specs {
            ix.add("spec", name.clone(), Decl::Spec(f), [name.as_str()]);
        }
        for (name, f) in fns {
            ix.add("fn", name.clone(), Decl::Fn(f), [name.as_str()]);
        }
        for ((ty, m), f) in methods {
            // The receiver type is often not written at the call, so the method name is enough.
            ix.add("method", format!("{ty}::{m}"), Decl::Method(ty, f), [m.as_str()]);
        }
        for (name, s) in structs {
            ix.add("struct", name.clone(), Decl::Struct(s), [name.as_str()]);
        }
        for (name, e) in enums {
            let variants = e.variants.iter().map(|v| v.name.as_str());
            ix.add("enum", name.clone(), Decl::Enum(e), [name.as_str()].into_iter().chain(variants));
        }
        for (name, c) in const_decls {
            ix.add("const", name.clone(), Decl::Const(c, consts.get(name)), [name.as_str()]);
        }
        for (pos, item) in prog.items.iter().enumerate() {
            if let Item::Theorem(t) = item {
                if !ix.theorems.contains_key(t.name.as_str()) {
                    let id = ix.add("theorem", t.name.clone(), Decl::Theorem(t), []);
                    ix.theorems.insert(&t.name, (id, pos));
                }
            }
        }
        ix
    }

    fn add(
        &mut self,
        kind: &'static str,
        name: String,
        decl: Decl<'a>,
        keys: impl IntoIterator<Item = &'a str>,
    ) -> u32 {
        let id = self.nodes.len() as u32;
        self.nodes.push(Node { kind, name, decl, read: OnceLock::new() });
        for k in keys {
            self.by_name.entry(k).or_default().push(id);
        }
        id
    }

    fn read(&self, id: u32) -> &([u8; 32], Vec<u32>) {
        let n = &self.nodes[id as usize];
        n.read.get_or_init(|| {
            let text = n.decl.text();
            (sha(&text), self.refs_in(&text))
        })
    }

    fn refs_in(&self, text: &str) -> Vec<u32> {
        let mut refs = BTreeSet::new();
        for_each_word(text, |w| {
            if let Some(ids) = self.by_name.get(w) {
                refs.extend(ids.iter().copied());
            }
        });
        refs.into_iter().collect()
    }

    /// `pos` is the position of the item in the program: a proof can use only earlier theorems.
    pub(crate) fn closure(&self, root: Root<'_>, pos: usize) -> Closure {
        let (kind, qname, text) = match root {
            Root::Spec(f) => ("spec", f.name.as_str(), fn_full_text(f)),
            Root::Theorem(t) => {
                ("theorem", t.name.as_str(), format!("{} {}", theorem_statement_text(t), text_of(&t.proof)))
            }
            Root::Fn { f, qname, .. } => ("fn", qname, fn_full_text(f)),
            Root::Requires { f, qname } => ("requires", qname, fn_head_text(f)),
        };
        let mut h = Sha256::new();
        hash_str(&mut h, "flint-proof-deps-v1");
        hash_str(&mut h, KERNEL_VERSION);
        hash_str(&mut h, flint_core::COMPILER_FINGERPRINT);
        hash_str(&mut h, kind);
        hash_str(&mut h, qname);
        hash_str(&mut h, &text);

        let mut seen: BTreeSet<u32> = BTreeSet::new();
        let mut stack = self.refs_in(&text);
        // `Type::method` names its type even when the body does not.
        for_each_word(qname, |w| stack.extend(self.by_name.get(w).into_iter().flatten()));
        let mut theorems = BTreeSet::new();
        for_each_word(&text, |w| {
            if let Some(&(id, at)) = self.theorems.get(w) {
                if at < pos && theorems.insert(w.to_string()) {
                    stack.push(id);
                }
            }
        });
        if let Root::Fn { rec_scc, .. } = root {
            h.update(&(rec_scc.len() as u64).to_le_bytes());
            for m in rec_scc {
                hash_str(&mut h, m);
                for_each_word(m, |w| stack.extend(self.by_name.get(w).into_iter().flatten()));
            }
        }
        while let Some(id) = stack.pop() {
            if seen.insert(id) {
                stack.extend(&self.read(id).1);
            }
        }
        // Node ids change when a declaration is added, so order the nodes by kind and name.
        let mut used: Vec<(&Node, &[u8; 32])> =
            seen.iter().map(|&id| (&self.nodes[id as usize], &self.read(id).0)).collect();
        used.sort_by(|(a, _), (b, _)| (a.kind, &a.name).cmp(&(b.kind, &b.name)));
        h.update(&(used.len() as u64).to_le_bytes());
        let mut by_kind: BTreeMap<&'static str, BTreeSet<String>> = BTreeMap::new();
        for (n, digest) in used {
            hash_str(&mut h, n.kind);
            hash_str(&mut h, &n.name);
            h.update(digest);
            by_kind.entry(n.kind).or_default().insert(n.name.clone());
        }
        Closure { hash: Sha256::hex(&h.finalize()), used: by_kind, theorems }
    }
}
