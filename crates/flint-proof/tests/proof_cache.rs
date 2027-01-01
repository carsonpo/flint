//! The proof cache must never accept an edit that makes a proof false.
//!
//! Each case proves a program, changes one declaration, and verifies again with the same cache.
//! The change makes one contract false, so a result from the cache would be wrong.

use flint_proof::{verify_only, verify_program_with_options, ProofReport, VerifyOptions};
use flint_syntax::parse;
use std::collections::BTreeSet;
use std::path::PathBuf;

struct Cache(PathBuf);

impl Cache {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("flint_proof_cache_{}_{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        Cache(dir)
    }

    fn verify_opts(&self, src: &str, opts: VerifyOptions) -> Result<ProofReport, String> {
        let prog = parse(src).unwrap_or_else(|d| panic!("parse: {d:?}\n{src}"));
        verify_program_with_options(&prog, Some(&self.0), opts)
            .map_err(|ds| {
                let text = ds.iter().map(|d| format!("{}: {}", item_at(src, d.span.start), d.message));
                text.collect::<Vec<_>>().join("\n")
            })
    }

    fn verify(&self, src: &str) -> Result<ProofReport, String> {
        self.verify_opts(src, VerifyOptions::default())
    }

    /// The names of the items that were proved now, not read from the cache.
    fn proved_now(&self, src: &str) -> BTreeSet<String> {
        let r = self.verify(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        let fns = r.records.iter().filter(|r| !r.cache_hit).map(|r| r.fn_name.clone());
        fns.chain(r.spec_times.iter().filter(|s| !s.cache_hit).map(|s| s.name.clone())).collect()
    }
}

/// The name of the last item that starts before `pos`.
fn item_at(src: &str, pos: usize) -> &str {
    let heads = ["fn ", "\nlemma "].iter().flat_map(|k| src[..(pos + 5).min(src.len())].rmatch_indices(k).next());
    let Some((at, key)) = heads.max() else { return "?" };
    let name = &src[at + key.len()..];
    &name[..name.find('(').unwrap_or(name.len())]
}

impl Drop for Cache {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn set(names: &[&str]) -> BTreeSet<String> {
    names.iter().map(|s| (*s).to_string()).collect()
}

const BASE: &str = "
const LIMIT: u64 = 10
struct Pair { a: u64, b: u64 }
spec fn twice(x: u64) -> u64
  requires x < 1000
{ x + x }
spec fn four(x: u64) -> u64
  requires x < 100
{ twice(twice(x)) }
lemma small(x: u64)
  requires x < 10
  ensures twice(x) < 20
{ simp omega }
spec fn count(n: u64) -> u64
  requires n < 100
  ensures result <= n
  decreases n
{ if n == 0 { 0 } else { count(n - 1) + 1 } }
lemma exact(n: u64)
  requires n < 50
  ensures count(n) == n
{ induction n { omega } step { omega } }
lemma user(x: u64)
  requires x < 50
  ensures count(x) + 1 > x
{ use_lemma exact(x) omega }
lemma deep(x: u64)
  requires x < 10
  ensures four(x) < 40
{ simp omega }
lemma alone(x: u64)
  requires x < 5
  ensures x + 1 <= 5
{ omega }
fn clamp(x: u64) -> u64 with {}
  requires x < 1000
  ensures result <= LIMIT
{ if x < LIMIT { x } else { LIMIT } }
proof { simp omega }
fn caller(x: u64) -> u64 with {}
  requires x < 1000
  ensures result <= 11
{ let y = clamp(x)
  y + 1 }
proof { simp omega }
";

#[test]
fn a_change_that_makes_a_proof_false_is_never_hidden_by_the_cache() {
    let cases: &[(&str, &str, &str, &str)] = &[
        ("the statement of a lemma", "ensures count(n) == n\n", "ensures count(n) <= n\n", "user"),
        ("the requires of a lemma", "lemma exact(n: u64)\n  requires n < 50", "lemma exact(n: u64)\n  requires n < 49", "user"),
        ("the body of a spec", "{ x + x }", "{ x + x + 2 }", "small"),
        ("a spec used through a spec", "{ twice(twice(x)) }", "{ twice(twice(x)) + 30 }", "deep"),
        ("the requires of a spec", "spec fn twice(x: u64) -> u64\n  requires x < 1000", "spec fn twice(x: u64) -> u64\n  requires x < 5", "small"),
        ("a constant", "LIMIT: u64 = 10", "LIMIT: u64 = 12", "caller"),
        ("the ensures of a callee", "ensures result <= LIMIT", "ensures result <= LIMIT + 1", "caller"),
        ("the requires of a callee", "fn clamp(x: u64) -> u64 with {}\n  requires x < 1000", "fn clamp(x: u64) -> u64 with {}\n  requires x < 999", "caller"),
        ("the item itself", "{ let y = clamp(x)\n  y + 1 }", "{ let y = clamp(x)\n  y + 2 }", "caller"),
    ];
    for (what, from, to, victim) in cases {
        let cache = Cache::new("false");
        cache.verify(BASE).unwrap_or_else(|e| panic!("base: {e}"));
        assert_eq!(BASE.matches(from).count(), 1, "{what}");
        let edited = BASE.replace(from, to);
        let none = Cache::new("none");
        assert!(none.verify(&edited).is_err(), "{what}: the edit does not make a proof false");
        let err = cache.verify(&edited).err().unwrap_or_else(|| panic!("{what}: a stale proof was accepted"));
        assert!(err.contains(&format!("{victim}:")), "{what}: the error must name `{victim}`:\n{err}");
        // A failure is not kept, and the good program is still good.
        assert!(cache.verify(&edited).is_err(), "{what}: the second run accepted it");
        assert!(cache.proved_now(BASE).is_empty(), "{what}");
    }
}

#[test]
fn a_lemma_can_not_come_after_its_user() {
    let cache = Cache::new("order");
    cache.verify(BASE).unwrap();
    let small = &BASE[BASE.find("lemma exact").unwrap()..BASE.find("lemma user").unwrap()];
    let moved = format!("{}{small}", BASE.replace(small, ""));
    assert!(cache.verify(&moved).is_err(), "a lemma after its user was accepted");
}

#[test]
fn a_method_contract_and_a_struct_are_dependencies() {
    let src = "
struct Counter { n: u64 }
impl Counter {
  fn cap(self, x: u64) -> u64 with {}
    requires x < 100
    ensures result <= 7
  { if x < 7 { x } else { 7 } }
  proof { simp omega }
}
fn use_cap(c: Counter, x: u64) -> u64 with {}
  requires x < 100
  ensures result <= 8
{ let y = c.cap(x)
  y + 1 }
proof { simp omega }
";
    let cache = Cache::new("method");
    cache.verify(src).unwrap_or_else(|e| panic!("{e}"));
    assert!(cache.proved_now(src).is_empty());
    let edited = src.replace("ensures result <= 7", "ensures result <= 9");
    let err = cache.verify(&edited).expect_err("a stale proof was accepted");
    assert!(err.contains("use_cap:"), "{err}");
}

#[test]
fn an_edit_proves_only_what_it_can_change() {
    let cache = Cache::new("only");
    assert_eq!(cache.proved_now(BASE).len(), 10);
    assert!(cache.proved_now(BASE).is_empty());
    // Comments and new declarations move every position in the file.
    let moved = format!("// a comment\n\nfn other() -> u64 {{ 1 }}\n{BASE}");
    assert!(cache.proved_now(&moved).is_empty());
    for (from, to, expected) in [
        // The proof of a lemma is not a part of its statement.
        ("ensures twice(x) < 20\n{ simp omega }", "ensures twice(x) < 20\n{ assert x < 10 simp omega }", &["small"][..]),
        ("ensures x + 1 <= 5", "ensures x < 5", &["alone"]),
        ("ensures twice(x) < 20\n", "ensures twice(x) <= 19\n", &["small"]),
        ("ensures count(n) == n\n", "ensures n == count(n)\n", &["exact", "user"]),
        ("{ twice(twice(x)) }", "{ twice(x + x) }", &["four", "deep"]),
        ("struct Pair { a: u64, b: u64 }", "struct Pair { a: u64 }", &[]),
    ] {
        assert_eq!(BASE.matches(from).count(), 1, "{from}");
        assert_eq!(cache.proved_now(&BASE.replace(from, to)), set(expected), "{from}");
    }
}

#[test]
fn a_sorry_is_not_kept() {
    let src = BASE.replace("ensures x + 1 <= 5\n{ omega }", "ensures x + 1 <= 4\n{ sorry }");
    let cache = Cache::new("sorry");
    let allow = VerifyOptions { allow_sorry: true, ..Default::default() };
    for _ in 0..2 {
        let r = cache.verify_opts(&src, allow).unwrap();
        assert_eq!(r.sorry_count, 1);
        let alone = r.records.iter().find(|r| r.fn_name == "alone").unwrap();
        assert!(!alone.cache_hit && alone.sorry_count == 1);
    }
    assert!(cache.verify(&src).is_err(), "a sorry was accepted without --allow-sorry");
}

#[test]
fn a_record_from_the_cache_is_equal_to_the_first_record() {
    let cache = Cache::new("equal");
    let text = |r: &ProofReport| -> Vec<String> {
        r.records
            .iter()
            .map(|r| {
                format!(
                    "{:?} {} {} {:?} {:?} {:?} {:?} {:?} {}",
                    r.kind, r.fn_name, r.signature, r.requires, r.ensures, r.loops, r.lemmas_used, r.obligations, r.content_hash
                )
            })
            .collect()
    };
    let first = cache.verify(BASE).unwrap();
    let second = cache.verify(BASE).unwrap();
    assert!(first.records.iter().all(|r| !r.cache_hit) && second.records.iter().all(|r| r.cache_hit));
    assert_eq!(text(&first), text(&second));
}

#[test]
fn a_spec_that_fails_is_not_available_to_the_next_ones() {
    // `bad` does not end. With it as a fact, `next` could prove anything.
    let src = "
spec fn bad(n: u64) -> u64
  requires n < 100
  decreases n
{ if n == 99 { 0 } else { bad(n + 1) } }
spec fn next(n: u64) -> u64
  requires n < 100
{ bad(n) }
lemma wrong()
  ensures 1 == 2
{ omega }
";
    let cache = Cache::new("badspec");
    for _ in 0..2 {
        let err = cache.verify(src).expect_err("a spec fn that does not end was accepted");
        assert!(err.contains("bad:") && err.contains("wrong:"), "{err}");
    }
}

#[test]
fn verify_only_proves_one_item_and_says_what_it_did_not_prove() {
    // `alone` is false, and nothing that `user` needs.
    let src = BASE.replace("ensures x + 1 <= 5", "ensures x + 1 <= 4");
    let prog = parse(&src).unwrap();
    let only = |name: &str| verify_only(&prog, None, VerifyOptions::default(), &[name.to_string()]);
    let r = only("user").unwrap_or_else(|d| panic!("{d:?}"));
    assert_eq!(r.records.len(), 1);
    assert_eq!(r.not_proved, 6);
    assert_eq!(r.spec_times.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(), ["count"]);
    assert!(only("alone").is_err(), "a false lemma was accepted");
    assert!(only("no_such_item").is_err(), "an unknown name was accepted");
    assert!(verify_program_with_options(&prog, None, VerifyOptions::default()).is_err());
}
