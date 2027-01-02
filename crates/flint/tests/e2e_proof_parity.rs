#![forbid(unsafe_code)]
//! `check`, `explain --proof` and `flint-check-proof` must accept the same programs.

#[path = "common/proofs.rs"]
mod proofs;
use proofs::{accept, twin};

/// Many choices with no effect on the goal, and in the middle the only one that is important. The
/// fast search of `check` splits on the others first and reaches its limit.
#[test]
fn check_proves_what_explain_proof_proves() {
    let args: String = (0..24).map(|i| format!(", a{i}: u64")).collect();
    let choices: String = (0..24)
        .map(|i| match i {
            12 => "  requires (p == 1 && r == 5) || (p == 2 && r == 7)\n  requires a12 == 0\n".to_string(),
            _ => format!("  requires a{i} <= 5 && (a{i} == 0 || a{i} == 3 || a{i} > 5)\n"),
        })
        .collect();
    let src = format!("theorem t(p: u64, r: u64{args})\n{choices}  ensures r == @ + 2 * p\n{{ omega }}\n");
    twin("choices", &src, "3", "4");
}

/// The branch of the `if` in `value` needs two facts together, `a < i && b < i`. If the search that
/// writes the trace does not see that, it splits on each operation.
#[test]
fn a_trace_decides_an_if_with_two_conditions() {
    const OPS: usize = 8;
    let ops: String = (0..OPS)
        .map(|k| format!("if op == {k} {{ (a % {} + b % {}) % 65536 }} else {{ ", k + 3, 2 * k + 5))
        .collect();
    let src = format!(
        "spec fn arg(n: Slice<u64>, i: u64, k: u64) -> u64\n  requires n.len < 4096\n\
         {{ if i < 1000 && k < 4 && i * 4 + k < n.len as u64 {{ n[i * 4 + k] }} else {{ 0 }} }}\n\
         spec fn step(op: u64, a: u64, b: u64, k: u64) -> u64\n  decreases k\n\
         {{ if k > 0 {{ step(op, a, b, k - 1) }} else {{ {ops}0{} }} }}\n\
         spec fn value(n: Slice<u64>, i: u64) -> u64\n  requires n.len < 4096\n  decreases i\n\
         {{ if i == 0 {{ 0 }} else {{ if arg(n, i, 1) < i && arg(n, i, 2) < i {{\n\
         \x20   step(arg(n, i, 0), value(n, arg(n, i, 1)), value(n, arg(n, i, 2)), 0) }} else {{ 0 }} }} }}\n\
         theorem value_step(n: Slice<u64>, i: u64)\n  requires n.len < 4096 && i != 0 && arg(n, i, 1) < i && arg(n, i, 2) < i\n\
         \x20 ensures value(n, i) == step(arg(n, i, 0), value(n, arg(n, i, 1)), value(n, arg(n, i, @)), 0)\n{{ omega }}\n",
        " }".repeat(OPS)
    );
    twin("two_conditions", &src, "2", "1");
}

/// `.pop()` gives an `Option` if the element is linear. The checker needs that type to find the
/// generic methods that the program uses.
#[test]
fn pop_of_a_linear_element_is_an_option() {
    let src = "linear struct Bag<T> { xs: Buf<T> }
impl<T> Bag<T> {
  pub fn drop(move self) with { Alloc } { self.xs.free() }
}
fn same<T>(a: T) -> T
  ensures result == a
{ a } proof { omega }
fn bag() -> Bag<u8> with { Alloc } { Bag { xs: Buf<u8>::new() } }
fn main() -> i32 with { Alloc } {
  let mut all = Buf<Bag<u8>>::new()
  all.push(move bag())
  while all.len > 0 { if let Some(t) = all.pop() { t.drop() } }
  all.free()
  same::<i32>(0)
}
";
    accept("bag", src);
}

/// The prover keeps `!(p && q)` in the value of the function, and the checker writes `!p || !q`.
#[test]
fn a_negated_choice_can_be_a_value() {
    let src = |body: &str, spec: &str| {
        format!(
            "spec fn s(a: u64, b: u64, c: u64, k: u64) -> bool\n  decreases k\n\
             {{ if k > 0 {{ s(a, b, c, k - 1) }} else {{ {spec} }} }}\n\
             fn g(a: u64, b: u64, c: u64) -> bool\n  ensures result == s(a, b, c, 0)\n\
             {{\n  {body}\n}} proof {{ omega }}\n"
        )
    };
    for (name, body, yes, no) in [
        ("not_and", "!(a == 2 && c == 1)", "2", "3"),
        ("not_or", "!(a == 2 || c == 1)", "2", "3"),
        ("and_not_and", "a == 1 && b < c && !(a == 1 && c == 1)", "1", "0"),
        ("nested", "!(a == 2 && (c == 1 || !(b < c && a < c)))", "2", "3"),
    ] {
        let first = body.find("a == ").unwrap();
        let spec = format!("{}a == @{}", &body[..first], &body[first + 6..]);
        twin(name, &src(body, &spec), yes, no);
    }
    // `&&` in place of `||` must not become the same condition.
    let not = |op: &str| format!("!(a == 2 {op} c == 1)");
    twin("not_op", &src(&not("&&"), "!(a == 2 @ c == 1)"), "&&", "||");
}
