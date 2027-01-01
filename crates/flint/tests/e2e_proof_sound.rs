#![forbid(unsafe_code)]
//! Statements that are false, which an earlier version of the prover and the checker accepted.

#[path = "common/proofs.rs"]
mod proofs;
use proofs::twin;

const P: &str = "struct P { x: u64, y: u64 }\n";

/// The fields of the new value can read the old value, so they all change together.
#[test]
fn the_fields_of_a_struct_change_together() {
    let src = format!(
        "{P}struct Q {{ p: P, r: P }}\n\
         fn whole(a: u64, b: u64) -> u64\n  ensures result == @\n{{\n  let mut p = P {{ x: a, y: b }}\n  p = P {{ x: p.y, y: p.x }}\n  p.x\n}} proof {{ omega }}\n\
         fn part(a: u64, b: u64) -> u64\n  ensures result == @\n{{\n  let mut q = Q {{ p: P {{ x: a, y: b }}, r: P {{ x: a, y: b }} }}\n  q.p = P {{ x: q.p.y, y: q.p.x }}\n  q = Q {{ p: q.r, r: q.p }}\n  q.r.x\n}} proof {{ omega }}\n"
    );
    twin("struct_swap", &src, "b", "a");
    let arrays = "struct A { x: [2]u8, y: [2]u8 }\nfn f(q: A) -> u8\n  ensures result == @\n{\n  let mut p = q\n  p = A { x: p.y, y: p.x }\n  p.x[0]\n} proof { omega }\n";
    twin("array_swap", arrays, "q.y[0]", "q.x[0]");
}

#[test]
fn the_payloads_of_an_enum_change_together() {
    let src = "enum E { V(u64, u64), N }\n\
               fn f(a: u64, b: u64) -> u64\n  ensures result == @\n{\n  let mut e = E::V(a, b)\n\
               \x20 e = E::V(match e { E::V(c, d) => d, E::N => 0 }, match e { E::V(c, d) => c, E::N => 0 })\n\
               \x20 match e { E::V(c, d) => c, E::N => b }\n} proof { omega }\n";
    twin("enum_swap", src, "b", "a");
}

/// In a formula, `p.x` has the name `p__f_x`. A name from the program cannot be equal to it.
#[test]
fn a_name_from_the_program_is_not_a_name_from_the_prover() {
    let field = format!("{P}fn f(p: P, @: u64) -> u64\n  requires p.x == @\n  ensures result == @\n{{ p.x }} proof {{ omega }}\n");
    twin("name_field", &field, "q", "p__f_x");
    let old = "fn f(inout p: u64, @: u64)\n  requires p == @\n  ensures p == @\n{ } proof { omega }\n";
    twin("name_old", old, "q", "__old_p");
    let local = "fn f(a: u64, @: u64) -> u64\n  requires a == @\n  ensures result == @\n{\n  let x = a\n  x\n} proof { omega }\n";
    twin("name_local", local, "q", "x__let_0");
    let bound = format!("{P}fn f(p: P) -> u64\n  ensures forall @ in 0..10: @ <= 9\n{{ 0 }} proof {{ omega }}\n");
    twin("name_bound", &bound, "k", "p__f_x");
    let part = "struct Q { b: u64 }\nstruct R { a: Q, @: u64 }\nfn f(p: R) -> u64\n  requires p.@ == p.a.b\n  ensures result == p.@\n{ p.a.b } proof { omega }\n";
    twin("name_part", part, "c", "a__f_b");
    let tag = "enum E { A(u64), B }\ntheorem t(e: E, @: u64)\n  requires @ == 1\n  ensures @ <= 1\n{ omega }\n";
    twin("name_tag", tag, "q", "e__tag");
}

/// In a contract, `result` is the value that the function returns. With a parameter of that name,
/// the caller read the contract as a statement about its argument.
#[test]
fn a_parameter_cannot_have_the_name_result() {
    let src = "fn g(@: u64) -> u64\n  ensures result == 3\n{ 3 } proof { omega }\nfn f(a: u64) -> u64\n  ensures result == 3\n{ g(7) } proof { omega }\n";
    twin("name_result", src, "q", "result");
}
