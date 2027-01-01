#![forbid(unsafe_code)]
//! `spec fn` with no body, `opaque spec fn`, `reveal`, and the order of the conditions of `use_lemma`.
//! Each true case has a false twin.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn run(bin: &str, args: &[&str]) -> Output {
    let exe = Path::new(env!("CARGO_BIN_EXE_flint")).with_file_name(bin);
    Command::new(exe).current_dir(root()).args(args).output().unwrap()
}

fn text(out: &Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr))
}

/// The output of `flint explain --proof`, and of the checker if the proof passed.
fn prove(name: &str, src: &str) -> (bool, String) {
    let dir = std::env::temp_dir().join(format!("flint_symbols_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (fl, trace) = (dir.join(format!("{name}.fl")), dir.join(format!("{name}.json")));
    std::fs::write(&fl, src).unwrap();
    let (fl, trace) = (fl.to_str().unwrap(), trace.to_str().unwrap());
    let out = run("flint", &["explain", "--proof", "--no-cache", "--emit-proof-trace", trace, fl]);
    if !out.status.success() {
        return (false, text(&out));
    }
    let check = run("flint-check-proof", &[trace, "--source", fl]);
    assert!(check.status.success(), "{name}: the checker rejects the trace\n{}", text(&check));
    (true, text(&out) + &text(&check))
}

fn all(decls: &str, cases: &[(&str, &str, bool)]) {
    for (name, item, ok) in cases {
        let (got, msg) = prove(name, &format!("{decls}\n{item}"));
        assert_eq!(got, *ok, "{name}\n{msg}");
        assert!(got || msg.contains("error[F"), "{name}\n{msg}");
    }
}

#[test]
fn a_spec_fn_with_no_body_gives_only_equal_outputs_for_equal_inputs() {
    let decls = "spec fn f(a: u64) -> u64\nspec fn g(a: u64) -> u64;\nspec fn p(a: u64) -> bool\n\
                 spec fn s(xs: Slice<u8>, n: u64) -> u64\n";
    all(decls, &[
        ("same", "theorem t(a: u64, b: u64)\n  requires a == b\n  ensures f(a) == f(b)\n{ omega }\n", true),
        ("not_same", "theorem t(a: u64, b: u64)\n  ensures f(a) == f(b)\n{ omega }\n", false),
        ("nested", "theorem t(a: u64, b: u64)\n  requires a == b + 1 && b < 9\n  ensures f(f(a)) == f(f(b + 1))\n{ omega }\n", true),
        ("nested_false", "theorem t(a: u64, b: u64)\n  requires a == b + 1 && b < 9\n  ensures f(f(a)) == f(f(b))\n{ omega }\n", false),
        ("backwards", "theorem t(a: u64, b: u64)\n  requires f(a) == f(b)\n  ensures a == b\n{ omega }\n", false),
        ("two_functions", "theorem t(a: u64)\n  ensures f(a) == g(a)\n{ omega }\n", false),
        ("range", "theorem t(a: u64)\n  ensures f(a) <= 18446744073709551615\n{ omega }\n", true),
        ("range_false", "theorem t(a: u64)\n  ensures f(a) <= 18446744073709551614\n{ omega }\n", false),
        ("bool", "theorem t(a: u64, b: u64)\n  requires a == b && p(a)\n  ensures p(b)\n{ omega }\n", true),
        ("bool_false", "theorem t(a: u64, b: u64)\n  requires p(a)\n  ensures p(b)\n{ omega }\n", false),
        ("slice", "theorem t(xs: Slice<u8>, a: u64, b: u64)\n  requires a == b\n  ensures s(xs, a) == s(xs, b)\n{ omega }\n", true),
        ("slice_false", "theorem t(xs: Slice<u8>, ys: Slice<u8>, a: u64)\n  ensures s(xs, a) == s(ys, a)\n{ omega }\n", false),
        ("known", "theorem t(a: u64)\n  requires a < 9 && forall i in 0..9: f(i) <= 5\n  ensures f(a) <= 5\n{ omega }\n", true),
        ("known_false", "theorem t(a: u64)\n  requires a <= 9 && forall i in 0..9: f(i) <= 5\n  ensures f(a) <= 5\n{ omega }\n", false),
        ("reveal_no_body", "theorem t(a: u64)\n  ensures f(a) == 0\n{\n  reveal f(a)\n  omega\n}\n", false),
    ]);
}

#[test]
fn a_spec_fn_with_no_body_is_reported_and_cannot_hide_an_axiom_or_the_next_item() {
    let (ok, msg) = prove("report", "spec fn f(a: u64) -> u64\nspec fn g() -> u64\ntheorem t(a: u64)\n  ensures f(a) >= 0\n{ omega }\n");
    assert!(ok && msg.contains("0 @trusted, 2 spec fn(s) with no body: f, g"), "{msg}");
    assert!(msg.contains("Not defined: 2 spec fn(s) with no body: f, g"), "{msg}");

    for clause in ["ensures 1 == 2", "requires a < 1", "decreases a"] {
        let (ok, msg) = prove("axiom", &format!("spec fn f(a: u64) -> u64\n  {clause}\ntheorem t(a: u64)\n  ensures a >= 0\n{{ omega }}\n"));
        assert!(!ok && msg.contains("with no body cannot have"), "{msg}");
    }
    // The body of the next function is not the body of `f`.
    all("spec fn f(a: u64) -> u64", &[
        ("next", "fn id(a: u64) -> u64\n  requires f(a) == 3\n  ensures f(result) == 3\n{ a } proof { omega }\n", true),
        ("next_false", "fn id(a: u64) -> u64\n  requires f(a) == 3 && a < 9\n  ensures f(result) == 3\n{ a + 1 } proof { omega }\n", false),
        ("next_recursion", "fn spin(a: u64) -> u64\n  ensures result == 0\n{ spin(a) } proof { omega }\n", false),
    ]);
}

#[test]
fn the_checker_finds_recursion_after_a_spec_fn_with_no_body() {
    // The trace is for a file in which `spin` does not call itself. The checker reads the other file.
    let dir = std::env::temp_dir().join(format!("flint_symbols_swap_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (fl, trace) = (dir.join("a.fl"), dir.join("a.json"));
    let src = |call: &str| format!(
        "spec fn f(a: u64) -> u64\nfn help(a: u64) -> u64 {{ {call} }}\n\
         fn spin(a: u64) -> u64\n  ensures result <= 18446744073709551615\n{{ help(a) }} proof {{ omega }}\n"
    );
    std::fs::write(&fl, src("a")).unwrap();
    let (flp, tp) = (fl.to_str().unwrap(), trace.to_str().unwrap());
    let out = run("flint", &["explain", "--proof", "--no-cache", "--emit-proof-trace", tp, flp]);
    assert!(out.status.success(), "{}", text(&out));
    let first = run("flint-check-proof", &[tp, "--source", flp]);
    assert!(first.status.success(), "{}", text(&first));
    std::fs::write(&fl, src("spin(a)")).unwrap();
    // Also give the trace the hash of the other file, so that only the recursion is wrong.
    let msg = text(&run("flint-check-proof", &[tp, "--source", flp]));
    let hash = |key: &str| msg.split(key).nth(1).unwrap()[..64].to_string();
    let forged = std::fs::read_to_string(&trace).unwrap().replace(&hash("trace="), &hash("file="));
    std::fs::write(&trace, forged).unwrap();
    let out = run("flint-check-proof", &[tp, "--source", flp]);
    assert!(!out.status.success() && text(&out).contains("recursive call cycle"), "{}", text(&out));
}

#[test]
fn opaque_hides_the_definition_and_reveal_shows_it_for_its_arguments() {
    let decls = "opaque spec fn sq(a: u64) -> u64\n  requires a <= 1000\n{ a * a }\n\
                 opaque spec fn small(a: u64) -> bool { a < 10 }\n\
                 opaque spec fn sum(n: u64) -> u64\n  requires n <= 1000\n  ensures result <= n * 1000\n  decreases n\n\
                 { if n == 0 { 0 } else { n + sum(n - 1) } }\n\
                 opaque spec fn first(xs: Slice<u8>) -> u64\n  requires xs.len >= 1\n{ xs[0] as u64 }\n\
                 spec fn open(a: u64) -> u64 { a }\n";
    let t = |req: &str, ens: &str, proof: &str| {
        format!("theorem t(a: u64, b: u64)\n  requires {req}\n  ensures {ens}\n{{\n  {proof}\n  omega\n}}\n")
    };
    let fun = |body: &str| {
        format!("fn area(a: u64) -> u64\n  requires a <= 30\n  ensures result == sq(a)\n{{\n  {body}\n}} proof {{ omega }}\n")
    };
    let slice = |n: u32| {
        format!("theorem t(xs: Slice<u8>)\n  requires xs.len >= 1 && xs[0] == 7\n  ensures first(xs) == {n}\n{{\n  reveal first(xs)\n  omega\n}}\n")
    };
    let cases = [
        ("hidden", t("a <= 30", "sq(a) <= 900", ""), false),
        ("hidden_number", t("a == 3", "sq(a) == 9", ""), false),
        ("same", t("a == b && a <= 30", "sq(a) == sq(b)", ""), true),
        ("shown", t("a <= 30", "sq(a) <= 900", "reveal sq(a)"), true),
        ("shown_false", t("a <= 30", "sq(a) <= 899", "reveal sq(a)"), false),
        ("other_argument", t("a <= 30 && b <= 30", "sq(b) <= 900", "reveal sq(a)"), false),
        ("no_precondition", t("a <= 1001", "a <= 1001", "reveal sq(a)"), false),
        ("expression", t("a <= 30", "sq(a + 1) <= 961", "reveal sq(a + 1)"), true),
        ("arity", t("a <= 30", "sq(a) <= 900", "reveal sq(a, b)"), false),
        ("not_opaque", t("a <= 30", "open(a) == a", "reveal open(a)"), false),
        ("bool", t("a < 5", "small(a)", "reveal small(a)"), true),
        ("bool_hidden", t("a < 5", "small(a)", ""), false),
        ("bool_false", t("a < 15", "small(a)", "reveal small(a)"), false),
        ("contract", t("a <= 10", "sum(a) <= 10000", ""), true),
        ("recursive", t("a == 2", "sum(2) == 3", "reveal sum(2)\n  reveal sum(1)\n  reveal sum(0)"), true),
        ("recursive_one_step", t("a == 2", "sum(2) == 3", "reveal sum(2)"), false),
        ("one_case", t("a <= 30", "sq(a) <= 900", "by_cases a < 5 { reveal sq(a)\n omega } else { omega }"), false),
        ("two_cases", t("a <= 30", "sq(a) <= 900", "by_cases a < 5 { reveal sq(a)\n omega } else { reveal sq(a)\n omega }"), true),
        ("slice", slice(7), true),
        ("slice_false", slice(8), false),
        ("fn_shown", fun("reveal sq(a)\n  a * a"), true),
        ("fn_hidden", fun("a * a"), false),
        ("fn_false", fun("reveal sq(a)\n  a * a + 1"), false),
    ];
    let cases: Vec<(&str, &str, bool)> = cases.iter().map(|(n, s, ok)| (*n, s.as_str(), *ok)).collect();
    all(decls, &cases);
}

#[test]
fn an_opaque_definition_is_still_proved() {
    all("theorem t(a: u64)\n  ensures a >= 0\n{ omega }\n", &[
        ("overflow", "opaque spec fn q(a: u64) -> u64 { a * a }\n", false),
        ("no_overflow", "opaque spec fn q(a: u64) -> u64\n  requires a <= 9\n{ a * a }\n", true),
        ("ensures", "opaque spec fn q(a: u64) -> u64\n  ensures result == 1\n{ 0 }\n", false),
        ("no_end", "opaque spec fn q(a: u64) -> u64 { q(a) + 1 }\n", false),
        ("no_body", "opaque spec fn q(a: u64) -> u64\n", false),
    ]);
}

#[test]
fn opaque_and_reveal_are_not_reserved_words() {
    let (ok, msg) = prove("words", "fn reveal(opaque: u64) -> u64 { opaque }\nfn m() -> u64 {\n  let r = reveal(3)\n  r\n}\ntheorem t(opaque: u64)\n  ensures opaque >= 0\n{ omega }\n");
    assert!(ok, "{msg}");
}

#[test]
fn use_lemma_can_have_more_than_one_spec_call_as_an_argument() {
    let decls = "spec fn f(s: Slice<u64>, i: u64) -> u64\n  requires i < s.len\n{ s[i] }\n\
                 theorem l(s: Slice<u64>, a: u64, b: u64)\n  requires a <= 10 && b <= 10\n  ensures a + b <= 20\n{ omega }\n";
    let t = |limit: &str| {
        format!("theorem t(s: Slice<u64>, i: u64, j: u64, a: u64)\n  requires i < s.len && {limit} && a <= 10\n  \
                 requires s[i] <= 10 && s[j] <= 10\n  ensures a + s[j] <= 20 && s[i] + s[j] <= 20\n{{\n  \
                 use_lemma l(s, a, f(s, j))\n  use_lemma l(s, f(s, i), f(s, j))\n  omega\n}}\n")
    };
    let body = |limit: &str| {
        format!("fn b(s: Slice<u64>, i: u64, a: u64) -> u64\n  requires {limit} && a <= 10 && s[i] <= 10\n  ensures result <= 20\n{{\n  \
                 use_lemma l(s, a, f(s, i))\n  use_lemma l(s, f(s, i), f(s, i))\n  a\n}} proof {{ omega }}\n")
    };
    all(decls, &[
        ("lemma_args", &t("j < s.len"), true),
        ("lemma_args_false", &t("j <= s.len"), false),
        ("lemma_body", &body("i < s.len"), true),
        ("lemma_body_false", &body("i <= s.len"), false),
    ]);
}
