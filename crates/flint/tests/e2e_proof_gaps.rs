#![forbid(unsafe_code)]
//! `flint check-proof --allow-sorry`, the shared parts of a trace, and the name of a `witness` condition.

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

struct Case {
    fl: PathBuf,
    trace: PathBuf,
}

impl Case {
    /// Write `src`, and the trace of its proofs. Each `sorry` is permitted.
    fn new(name: &str, src: &str) -> Case {
        let dir = std::env::temp_dir().join(format!("flint_gaps_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let c = Case { fl: dir.join(format!("{name}.fl")), trace: dir.join(format!("{name}.json")) };
        std::fs::write(&c.fl, src).unwrap();
        let out = run("flint", &[
            "explain", "--proof", "--no-cache", "--allow-sorry", "--emit-proof-trace",
            c.trace.to_str().unwrap(), c.fl.to_str().unwrap(),
        ]);
        assert!(out.status.success(), "{name}\n{}", text(&out));
        c
    }

    fn check(&self, flags: &[&str]) -> (bool, String) {
        let mut args = vec![self.trace.to_str().unwrap(), "--source", self.fl.to_str().unwrap()];
        args.extend(flags);
        let out = run("flint-check-proof", &args);
        (out.status.success(), text(&out))
    }

    /// Put `src` in place of the source, and its hash in the trace.
    fn set_source(&self, src: &str) {
        let old = std::fs::read_to_string(&self.trace).unwrap();
        let other = Case::new(&format!("{}_new", self.fl.file_stem().unwrap().to_str().unwrap()), src);
        let (from, to) = (hash(&old), hash(&std::fs::read_to_string(&other.trace).unwrap()));
        std::fs::write(&self.trace, old.replace(&from, &to)).unwrap();
        std::fs::write(&self.fl, src).unwrap();
    }

    fn change_trace(&self, from: &str, to: &str) -> (bool, String) {
        let old = std::fs::read_to_string(&self.trace).unwrap();
        assert!(old.contains(from), "no {from} in {old}");
        std::fs::write(&self.trace, old.replacen(from, to, 1)).unwrap();
        let r = self.check(&[]);
        std::fs::write(&self.trace, old).unwrap();
        r
    }
}

fn hash(trace: &str) -> String {
    let at = trace.find("\"source_sha256\":\"").unwrap() + 17;
    trace[at..at + 64].to_string()
}

const GOOD: &str = "theorem good(x: u64)\n  requires x < 9\n  ensures x < 10\n{ omega }\n";

#[test]
fn each_sorry_is_a_gap_in_the_report() {
    let x = "theorem t(x: u64)\n  requires x < 5\n  ensures x < 7\n";
    let f = "fn f(x: u64) -> u64\n  requires x < 9\n  ensures result == x + 1\n{ x + 1 } proof ";
    let cases: &[(&str, String, &[&str])] = &[
        ("whole", format!("{x}{{ sorry }}\n"), &["theorem t: goal"]),
        ("after_assert", format!("{x}{{ assert x < 6 sorry }}\n"), &["theorem t: goal"]),
        ("one_case", format!("{x}{{ by_cases (x == 0) {{ omega }} else {{ sorry }} }}\n"), &["theorem t: goal::case_false"]),
        ("both_cases", format!("{x}{{ by_cases (x == 0) sorry }}\n"), &["theorem t: goal::case_true", "theorem t: goal::case_false"]),
        ("step", "theorem t(n: u64)\n  ensures n >= 0\n{ induction n { omega } step { sorry } }\n".into(), &["theorem t: goal::induction_step(n->n+1)"]),
        ("lemma", "lemma l(x: u64)\n  ensures x / 2 <= x\n{ sorry }\ntheorem t(x: u64)\n  ensures x / 2 < x + 1\n{ use_lemma l(x) omega }\n".into(), &["lemma l: goal"]),
        ("function", format!("{f}{{ sorry }}\nfn g(x: u64) -> u64\n  requires x < 8\n  ensures result == x + 2\n{{ f(x) + 1 }} proof {{ omega }}\n"), &["fn f: all obligations"]),
        ("part_of_function", format!("{f}{{ by_cases (x == 0) {{ omega }} else {{ sorry }} }}\n"), &["fn f: entry_and_postcondition::case_false"]),
        ("method", "struct P { x: u64 }\nimpl P { fn g(self) -> u64\n  requires self.x < 9\n  ensures result == self.x + 1\n{ self.x + 1 } proof { sorry } }\n".into(), &["fn P::g: all obligations"]),
        ("generic", "fn same<T>(x: T) -> T\n  ensures result == x\n{ x } proof { sorry }\nfn h(x: u64) -> u64\n  ensures result == x\n{ same(x) } proof { omega }\n".into(), &["fn same$g$u64$e: all obligations"]),
        ("generic_not_used", "fn same<T>(x: T) -> T\n  ensures result == x\n{ x } proof { sorry }\n".into(), &["fn same: "]),
    ];
    for (name, src, gaps) in cases {
        let c = Case::new(name, &format!("{src}{GOOD}"));
        let (ok, msg) = c.check(&["--allow-sorry"]);
        assert!(ok, "{name}\n{msg}");
        let got: Vec<&str> = msg.lines().filter_map(|l| l.trim().strip_prefix("[gap] ")).collect();
        assert_eq!(got.len(), gaps.len(), "{name}\n{msg}");
        assert!(got.iter().zip(*gaps).all(|(g, w)| g.starts_with(w)), "{name}\n{msg}");
        assert!(msg.contains(&format!("NOT A FULL PROOF: {} gap(s)", gaps.len())), "{name}\n{msg}");
        assert!(msg.contains("OK EXCEPT GAPS") && !msg.contains("OK (source-bound)"), "{name}\n{msg}");

        let (ok, msg) = c.check(&[]);
        assert!(!ok && msg.contains("forbidden `sorry`"), "{name}: accepted without the flag\n{msg}");
    }
}

#[test]
fn a_proof_with_no_gap_has_the_usual_report() {
    let (ok, msg) = Case::new("no_gap", GOOD).check(&["--allow-sorry"]);
    assert!(ok && msg.contains("OK (source-bound)") && !msg.contains("[gap]") && !msg.contains("FULL PROOF"), "{msg}");
}

/// The flag permits `sorry`, and nothing else.
#[test]
fn the_other_proofs_must_be_complete_and_correct() {
    let gap = "theorem gap(x: u64)\n  ensures x / 2 <= x\n{ sorry }\n";
    for (name, new) in [
        // A statement that has no proof in the trace.
        ("false_statement", format!("{gap}{}", GOOD.replace("x < 10", "x < 8").replace("omega", "sorry"))),
        ("no_sorry_now", format!("{}{GOOD}", gap.replace("sorry", "omega"))),
        ("one_more_theorem", format!("{gap}{GOOD}{}", GOOD.replace("good", "more"))),
    ] {
        let c = Case::new(name, &format!("{gap}{GOOD}"));
        c.set_source(&new);
        let (ok, msg) = c.check(&["--allow-sorry"]);
        assert!(!ok && (msg.contains("proof obligation") || msg.contains("extra/unmatched")), "{name}\n{msg}");
    }
    // `--allow-sorry` with no source cannot find the gaps.
    let c = Case::new("no_source", &format!("{gap}{GOOD}"));
    let out = run("flint-check-proof", &[c.trace.to_str().unwrap(), "--allow-sorry"]);
    assert!(!out.status.success() && text(&out).contains("requires --source"), "{}", text(&out));
}

/// The prover put the value in the name of the condition, and the checker did not.
#[test]
fn a_witness_can_have_more_steps_after_it() {
    let decl = "theorem t(n: u64)\n  requires n > 3\n  ensures exists i in 0..n: i == 2\n";
    for (name, steps) in [("witness_assert", "witness 2 assert n > 2 omega"), ("witness_twice", "assert n > 2 witness 2 omega")] {
        let (ok, msg) = Case::new(name, &format!("{decl}{{ {steps} }}\n")).check(&[]);
        assert!(ok, "{name}\n{msg}");
    }
    let (ok, msg) = Case::new("witness_gap", &format!("{decl}{{ witness 2 sorry }}\n")).check(&["--allow-sorry"]);
    assert!(ok && msg.contains("[gap] theorem t: goal"), "{msg}");

    let fl = Case::new("witness_false", GOOD).fl;
    for steps in ["witness 3 assert n > 2 omega", "witness 4 assert n > 2 omega"] {
        std::fs::write(&fl, format!("{decl}{{ {steps} }}\n")).unwrap();
        let out = run("flint", &["check", "--no-cache", fl.to_str().unwrap()]);
        assert!(!out.status.success(), "{steps} passed");
    }
}

const SHARED: &str = "theorem t(first_number: u64, second_number: u64)
  requires first_number + second_number < 100 && first_number > second_number
  ensures first_number + second_number < 101 && second_number < first_number
{ omega }
";

#[test]
fn a_repeated_part_is_in_the_trace_one_time() {
    let c = Case::new("shared", SHARED);
    let trace = std::fs::read_to_string(&c.trace).unwrap();
    assert!(trace.contains("flint-proof-trace-v2") && trace.contains("{\"defs\":["), "{trace}");
    assert_eq!(trace.matches(r#"{"k":"var","n":"first_number"}"#).count(), 1, "{trace}");
    let (ok, msg) = c.check(&[]);
    assert!(ok, "{msg}");
}

#[test]
fn the_checker_rejects_a_bad_or_changed_shared_part() {
    let c = Case::new("bad_shared", SHARED);
    let first = r#"{"k":"var","n":"first_number"}"#;
    for (to, why) in [
        // The entry has a different value: the steps or the question are not the same.
        (r#"{"k":"var","n":"second_number"}"#, ""),
        (r#"{"k":"int","v":"0"}"#, ""),
        // An entry can use only the entries before it.
        (r#"{"$":0}"#, "no entry 0 before"),
        (r#"{"$":1}"#, "no entry 1 before"),
        (r#"{"$":-1}"#, "bad usize"),
        (r#"{"$":"0"}"#, "expected usize"),
        (r#"{"k":"var","$":0}"#, "only key"),
        (r#"{"$":0,"k":"var"}"#, "expected `}`"),
    ] {
        let (ok, msg) = c.change_trace(first, to);
        assert!(!ok && msg.contains("FAIL") && msg.contains(why), "{to}\n{msg}");
    }
    let (ok, msg) = c.change_trace(r#"{"$":0}"#, r#"{"$":9999}"#);
    assert!(!ok && msg.contains("no entry 9999"), "{msg}");
}
