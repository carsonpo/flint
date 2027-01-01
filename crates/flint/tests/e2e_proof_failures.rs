#![forbid(unsafe_code)]
//! What the compiler says when a proof fails: the part that is not proved, and values that make it
//! false. Each program has a twin that passes.

#[path = "common/proofs.rs"]
mod proofs;
use proofs::twin;
use std::process::Command;

/// `template` passes with `yes` in place of `@`. With `no`, the error marks the text `part` and
/// contains each text of `says`.
fn fails(name: &str, template: &str, yes: &str, no: &str, part: &str, says: &[&str]) -> String {
    twin(name, template, yes, no);
    let bad = template.replace('@', no);
    let d = std::env::temp_dir().join(format!("flint_failures_{}_{name}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join("main.fl"), &bad).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_flint")).current_dir(&d).args(["check", "--no-cache", "main.fl"]).output();
    let msg = String::from_utf8_lossy(&out.unwrap().stderr).into_owned();
    let at = bad.find(part).unwrap();
    assert_eq!(bad.matches(part).count(), 1, "{name}: `{part}` is not clear");
    let line = bad[..at].matches('\n').count() + 1;
    let col = at - bad[..at].rfind('\n').map_or(0, |i| i + 1) + 1;
    assert!(msg.contains(&format!("main.fl:{line}:{col}\n")), "{name}: not at {line}:{col}\n{msg}");
    for s in says {
        assert!(msg.contains(s), "{name}: no `{s}`\n{msg}");
    }
    msg
}

const NO_EXAMPLE: &str = "no example was found";

#[test]
fn the_part_of_an_ensures() {
    fails(
        "ensures",
        "fn f(a: u32, b: u32) -> u32\n  requires a < 10\n  ensures result >= a\n  ensures result <= 10 && result != @\n\
         { if b > 3 { a } else { a + 1 } } proof { omega }\n",
        "11",
        "5",
        "result != 5",
        &["cannot prove this `ensures` condition", "must be true here: a != 5", "it is false for: a = 5, b = 4"],
    );
    fails(
        "theorem",
        "theorem t(a: u64, b: u64)\n  requires a < b\n  ensures a + 1 <= b && a + @ <= b + 1\n{ omega }\n",
        "2",
        "3",
        "a + 3 <= b + 1",
        &["it is false for: a = 0, b = 1"],
    );
}

#[test]
fn the_part_of_an_invariant() {
    let msg = fails(
        "turn",
        "fn f(n: u32) -> u32\n  requires n < 100\n  ensures result == n\n{\n  let mut i: u32 = 0\n  while i < n\n\
         \x20   invariant i <= n && i < @\n    decreases n - i\n  { i = i + 1 }\n  i\n} proof { omega }\n",
        "100",
        "50",
        "i < 50",
        &["each turn of the loop keeps this `invariant`", "it is false for: i = 49, n = 50", "these values agree with each `invariant`"],
    );
    assert!(!msg.contains("__"), "{msg}");
    fails(
        "start",
        "fn f(n: u32) -> u32\n  requires n < 100 && n > 0\n{\n  let mut i: u32 = @\n  while i < n\n\
         \x20   invariant i <= n\n    invariant i >= 1\n    decreases n - i\n  { i = i + 1 }\n  i\n} proof { omega }\n",
        "1",
        "0",
        "i >= 1",
        &["this `invariant` at the start of the loop"],
    );
    fails(
        "decreases",
        "fn f(n: u32) -> u32\n{\n  let mut i = n\n  while i > 0\n    invariant i <= n\n    decreases i + 0\n  { i = i - @ }\n  i\n} proof { omega }\n",
        "1",
        "0",
        "i + 0",
        &["this `decreases` value becomes smaller"],
    );
}

#[test]
fn a_call_and_the_safety_of_an_expression() {
    fails(
        "call",
        "fn add(a: u32, b: u32) -> u32\n  requires b < 100 && a < 100\n{ a + b } proof { omega }\n\
         fn f(n: u32) -> u32\n  requires n < 100\n{ add(n + @, 7) } proof { omega }\n",
        "0",
        "1",
        "add(n + 1, 7)",
        &["a condition that this call requires", "the call requires this", "it is false for: n = 99"],
    );
    fails(
        "result",
        "fn g(a: u32) -> u32\n  requires a < 9\n  ensures result @ a + 1\n{ a + 1 } proof { omega }\n\
         fn f(a: u32) -> u32\n  requires a < 9\n  ensures result == 1 + a\n{ g(a) } proof { omega }\n",
        "==",
        "<=",
        "result == 1 + a",
        &["g(...) = 0", "the proof knows only the `ensures` of a called function"],
    );
    fails(
        "index",
        "fn f(a: Slice<u8>, i: usize) -> u8\n  requires i @ a.len\n{ a[i] } proof { omega }\n",
        "<",
        "<=",
        "a[i]",
        &["the index is always in the range", "it is false for: i = 0, a.len = 0"],
    );
    fails(
        "overflow",
        "fn f(a: u8, b: u8) -> u8\n  requires a < 100 && b < @\n{ a + b } proof { omega }\n",
        "150",
        "158",
        "a + b",
        &["the result always fits in its type", "a = 99, b = 157"],
    );
}

#[test]
fn the_value_of_an_enum() {
    fails(
        "enum",
        "struct P { x: u32, y: u32 }\nenum E { Z, Pt(P), N(u32) }\nfn f(e: E) -> u32\n  ensures result < 10\n\
         { match e { E::Z => 1, E::Pt(p) => p.x % 10, E::N(n) => n % @ } } proof { omega }\n",
        "10",
        "11",
        "result < 10",
        &["it is false for: e = E::N(10)"],
    );
}

/// The message must not give values for a condition that is true.
#[test]
fn a_true_condition_that_is_too_difficult_has_no_example() {
    for (name, no) in [
        ("square", "2 * a * b <= a * a + b * b"),
        ("cube", "a > b || a * a * a <= b * b * b"),
        ("even", "a * (a + 1) % 2 == 0"),
    ] {
        let src = "fn f(a: u64, b: u64) -> u64\n  requires a < 1000 && b < 1000\n  ensures @\n{ 0 } proof { omega }\n";
        let msg = fails(name, src, "a + b < 1999", no, no, &[]);
        assert!(!msg.contains("it is false for"), "{name}\n{msg}");
        assert!(msg.contains(NO_EXAMPLE) || msg.contains("stopped at its limit"), "{name}\n{msg}");
    }
}
