#![forbid(unsafe_code)]
//! Values that a proof can use: comparisons as `bool` values.

#[path = "common/proofs.rs"]
mod proofs;
use proofs::twin;

#[test]
fn a_result_that_is_a_comparison() {
    twin("cmp", "fn f(x: u64) -> bool\n  ensures result == (x > 3)\n{ x @ 3 } proof { omega }\n", ">", ">=");
    twin("cmp_left", "fn f(x: u64) -> bool\n  ensures (x > 3) == result\n{ x > @ } proof { omega }\n", "3", "4");
    twin("cmp_ne", "fn f(x: u64) -> bool\n  ensures result != (x > 3)\n{ x @ 3 } proof { omega }\n", "<=", "<");
    twin("signed", "fn f(x: i64) -> bool\n  ensures result == (x < 0)\n{ x @ 0 } proof { omega }\n", "<", "<=");
    twin(
        "and",
        "fn f(x: u64, y: u64) -> bool\n  ensures result == (x > 3 && y < 2)\n{ x > 3 @ y < 2 } proof { omega }\n",
        "&&",
        "||",
    );
    twin(
        "two_comparisons",
        "fn f(a: bool, b: bool) -> bool\n  ensures result == (a && !b || !a && b)\n{ a @ b } proof { omega }\n",
        "!=",
        "==",
    );
}

#[test]
fn a_comparison_in_a_local_an_argument_and_an_invariant() {
    twin(
        "local",
        "fn f(x: u64) -> bool\n  ensures result == (x > 3 || x == 1)\n{\n  let mut b = x > 3\n  b = b || x == @\n  b\n} proof { omega }\n",
        "1",
        "2",
    );
    twin(
        "argument",
        "fn pick(b: bool, n: u64) -> u64\n  ensures result == (if b { n } else { 0 })\n{ if b { n } else { 0 } } proof { omega }\n\
         fn f(x: u64) -> u64\n  ensures result <= @\n{ pick(x <= 3 && x != 1, x) } proof { omega }\n",
        "3",
        "2",
    );
    twin(
        "invariant",
        "fn f(n: u64) -> bool\n  requires n < 50\n  ensures result == (n > 3)\n{\n  let mut i: u64 = 0\n  let mut b = false\n\
         \x20 while i < n\n    invariant i <= n\n    invariant b == (i > 3)\n    decreases n - i\n  {\n    i = i + 1\n    if i > @ { b = true }\n  }\n  b\n} proof { omega }\n",
        "3",
        "2",
    );
    twin(
        "quantified",
        "fn f(xs: Slice<u8>) -> bool\n  requires xs.len == 0\n  ensures result == (forall i in 0..xs.len: xs[i] < 9)\n{ @ } proof { omega }\n",
        "true",
        "false",
    );
}

/// The index and the sum in a comparison still need their own proofs.
#[test]
fn a_comparison_keeps_its_safety_conditions() {
    twin(
        "short",
        "fn f(xs: Slice<u8>, i: usize) -> bool\n  ensures result == (i < xs.len && xs[i] == 7)\n{ i @ xs.len && xs[i] == 7 } proof { omega }\n",
        "<",
        "<=",
    );
    twin(
        "overflow",
        "fn f(x: u64) -> bool\n  ensures result == (x > 3)\n{\n  let b = @\n  b\n} proof { omega }\n",
        "x > 3",
        "x + 1 > 4",
    );
}

/// `!` changes each bit of an integer. It is "not" for a `bool` only.
#[test]
fn not_of_an_integer_is_not_a_truth_value() {
    twin("not", "fn f(b: bool) -> bool\n  ensures result == !b\n{\n  let c = !b\n  @c\n} proof { omega }\n", "!!", "!");
    twin("not_int", "theorem t(x: u64)\n  requires x == 5\n  ensures @ == 5\n{ omega }\n", "x", "!x");
    twin("not_not_int", "theorem t(x: u64)\n  requires x == 5\n  ensures @ == 1\n{ omega }\n", "x - 4", "(!!x)");
}

const PAIR: &str = "struct P { x: u64, y: u64 }\n\
                    fn mk(a: u64, b: u64) -> P\n  ensures result.x == a && result.y == b\n{ P { x: a, y: b } } proof { omega }\n";

#[test]
fn a_contract_about_the_fields_of_a_returned_struct() {
    let src = format!(
        "{PAIR}fn sort(a: u64, b: u64) -> P\n  ensures result.x <= result.y && result.x + result.y == a + b\n  ensures result.y == @\n\
         {{\n  if a <= b {{ return mk(a, b) }}\n  let mut p = mk(a, b)\n  p = P {{ x: p.y, y: p.x }}\n  p\n}} proof {{ omega }}\n"
    );
    let src = src.replace("  ensures result.x <= result.y && ", "  requires a < 1000 && b < 1000\n  ensures result.x <= result.y && ");
    twin("struct_result", &src, "(if a <= b { b } else { a })", "(if a <= b { a } else { b })");
}

#[test]
fn a_call_that_returns_a_struct_in_each_place() {
    let src = format!(
        "{PAIR}struct Q {{ p: P, z: u64 }}\n\
         impl P {{\n  fn flip(self) -> P\n    ensures result.x == self.y && result.y == self.x\n  {{ P {{ x: self.y, y: self.x }} }} proof {{ omega }}\n}}\n\
         fn nest(a: u64) -> Q\n  ensures result.p.x == a && result.p.y == 2 && result.z == 1\n{{ Q {{ p: mk(a, 2), z: 1 }} }} proof {{ omega }}\n\
         fn f(a: u64) -> u64\n  requires a < 100\n  ensures result == @\n{{\n  let mut q = nest(a)\n  q.p = mk(q.p.y, q.p.x)\n  let r = q.p.flip()\n  \
         let s = r.flip().flip()\n  s.x * 10 + mk(5, 6).y + q.p.x\n}} proof {{ omega }}\n"
    );
    twin("struct_calls", &src, "a * 10 + 8", "a * 10 + 7");
}

#[test]
fn a_struct_result_with_buffers_slices_and_arrays() {
    let buf = "linear struct B { xs: Buf<u8>, n: u64 }\n\
               impl B {\n  fn drop(move self) with { Alloc } { self.xs.free() }\n}\n\
               fn mk(a: u8) -> B with { Alloc }\n  ensures result.n == 1 && result.xs.len == 1 && result.xs[0] == a\n\
               {\n  let mut xs = Buf<u8>::new()\n  xs.push(a)\n  B { xs: xs, n: 1 }\n} proof { omega }\n\
               fn f(a: u8) -> u8 with { Alloc }\n  ensures result == @\n{\n  let b = mk(a)\n  let r = b.xs[0]\n  b.drop()\n  r\n} proof { omega }\n";
    twin("struct_buf", buf, "a", "0");
    let array = "struct A { k: [4]u8, n: usize }\n\
                 fn same(a: A) -> A\n  ensures result.n == 3 && forall i in 0..4: result.k[i] == a.k[i]\n{ A { k: a.k, n: 3 } } proof { omega }\n\
                 fn f(a: A) -> u8\n  requires a.k[3] == 7\n  ensures result == @\n{\n  let b = same(a)\n  b.k[b.n]\n} proof { omega }\n";
    twin("struct_array", array, "7", "8");
}

#[test]
fn a_struct_result_in_a_loop_and_in_recursion() {
    let src = format!(
        "{PAIR}fn step(p: P) -> P\n  requires p.x < 1000 && p.y < 1000\n  ensures result.x == p.x + 1 && result.y == p.y\n{{ mk(p.x + 1, p.y) }} proof {{ omega }}\n\
         fn down(n: u64) -> P\n  requires n < 1000\n  ensures result.x == n && result.y == 0\n  decreases n\n\
         {{\n  if n == 0 {{ return mk(0, 0) }}\n  step(down(n - 1))\n}} proof {{ omega }}\n\
         fn f(n: u64) -> u64\n  requires n < 1000\n  ensures result == @\n{{\n  let mut p = mk(0, 4)\n  while p.x < n\n    invariant p.x <= n && p.y == 4\n    decreases n - p.x\n  {{ p = step(p) }}\n  p.x + p.y + down(n).x\n}} proof {{ omega }}\n"
    );
    twin("struct_loop", &src, "2 * n + 4", "2 * n");
}

/// Without a `proof`, the caller knows only the types of the fields.
#[test]
fn a_struct_from_a_function_with_no_proof() {
    let src = "struct S { a: u8, b: u64 }\nfn g(x: u8) -> S { S { a: x, b: 5 } }\n\
               fn f(x: u8) -> u64\n  ensures result <= @\n{\n  let s = g(x)\n  s.a as u64\n} proof { omega }\n";
    twin("struct_no_proof", src, "255", "254");
}

#[test]
fn the_elements_of_an_array_literal() {
    let list = "fn f(a: u64, i: usize) -> u64\n  requires a < 100 && i < 3\n  ensures result == @\n\
                {\n  let mut t: [3]u64 = [a, 7, a + 1]\n  t = [t[2], t[0], t[1]]\n  t[0] * 100 + t[1]\n} proof { omega }\n";
    twin("array_list", list, "101 * a + 100", "101 * a + 1");
    let range = "fn f(i: usize) -> u64\n  requires i < 3\n  ensures result <= @\n{\n  let t: [3]u64 = [5, 9, 7]\n  t[i]\n} proof { omega }\n";
    twin("array_range", range, "9", "8");
    let fill = "struct S { k: [64]u8, n: u64 }\nfn f(inout s: S, v: u8, i: usize) -> u8\n  requires i < 64\n  \
                ensures result == v && s.k[3] == @ && forall j in 0..64: s.k[j] <= v\n\
                {\n  s.k = [v; 64]\n  let r = s.k[i]\n  s.k[3] = 0\n  r\n} proof { omega }\n";
    twin("array_fill", fill, "0", "v");
}

/// A value that is not in the range of the element type is an error.
#[test]
fn the_elements_of_an_array_literal_are_checked() {
    let src = "fn f(a: u64) -> u8\n  requires a <= @\n  ensures result as u64 == a + 1\n{\n  let t: [2]u8 = [0, (a + 1) as u8]\n  t[1]\n} proof { omega }\n";
    twin("array_safe", src, "254", "255");
}

#[test]
fn a_function_that_returns_an_array() {
    let src = "fn two(a: u8) -> [2]u8\n  ensures result[0] == a && result[1] == 7\n{ [a, 7] } proof { omega }\n\
               fn swap(x: [2]u8) -> [2]u8\n  ensures result[0] == x[1] && result[1] == x[0]\n{ [x[1], x[0]] } proof { omega }\n\
               fn f(a: u8) -> u8\n  ensures result == @\n{\n  let mut t = two(a)\n  t = swap(t)\n  t[1]\n} proof { omega }\n";
    twin("array_result", src, "a", "7");
}

const NESTED: &str = "struct P { x: u32, y: u32 }\nenum In { A, B(u32), C(u32, u8) }\nenum E { Z, Pt(P), I(In), M(u8, P, In) }\n";

/// A variant can contain a struct or an enum.
#[test]
fn an_enum_that_contains_structs_and_enums() {
    let t = |name: &str, body: &str, good: &str, bad: &str| twin(name, &format!("{NESTED}{body}"), good, bad);
    t("nested_make", "fn f(p: P) -> E\n  ensures result == @\n{ E::M(1, P { x: p.y, y: 2 }, In::C(p.x, 9)) } proof { omega }\n",
      "E::M(1, P { x: p.y, y: 2 }, In::C(p.x, 9))", "E::M(1, P { x: p.x, y: 2 }, In::C(p.x, 9))");
    t("nested_match", "fn f(e: E) -> u64\n  ensures match e { E::M(_, p, In::C(a, _)) => result == @, E::I(i) => i == In::A => result == 7, _ => true }\n\
       {\n  match e {\n    E::Z => 0,\n    E::Pt(p) => p.x as u64,\n    E::I(In::B(n)) => n as u64,\n    E::I(i) => 7,\n    \
       E::M(k, p, In::C(a, b)) => p.x as u64 + a as u64,\n    E::M(k, p, q) => 5\n  }\n} proof { omega }\n", "p.x + a", "p.y + a");
    t("nested_call", "fn g(p: P) -> u32\n  requires p.x < 100\n{ p.x + 1 } proof { omega }\n\
       fn f(e: E) -> u32\n  requires match e { E::Pt(p) => @, _ => true }\n{\n  match e { E::Pt(p) => g(p), _ => 3 }\n} proof { omega }\n",
      "p.x < 50", "p.x < 500");
    t("nested_swap", "fn f(a: u32) -> u32\n  ensures result == @\n{\n  let mut e = E::Pt(P { x: a, y: 5 })\n  \
       match e {\n    E::Pt(p) => { e = E::Pt(P { x: p.y, y: p.x }) },\n    _ => { }\n  }\n  match e { E::Pt(q) => q.y, _ => 1 }\n} proof { omega }\n", "a", "5");
    t("nested_loop", "fn f(n: u32) -> u32\n  ensures result == @\n{\n  let mut e = E::I(In::B(0))\n  let mut i: u32 = 0\n  while i < n\n    \
       invariant i <= n\n    invariant e == E::I(In::B(i))\n    decreases n - i\n  {\n    i = i + 1\n    e = E::I(In::B(i))\n  }\n  \
       match e { E::I(In::B(k)) => k, _ => 9 }\n} proof { omega }\n", "n", "9");
    t("nested_inout", "fn s(inout e: E, v: u32)\n  ensures e == E::I(In::B(v))\n{ e = E::I(In::B(v)) } proof { omega }\n\
       fn f() -> bool\n  ensures result == @\n{\n  let mut e = E::Z\n  s(inout e, 4)\n  e == E::I(In::B(4))\n} proof { omega }\n", "true", "false");
    t("nested_safe", "fn f(a: u32) -> E\n  requires a <= @\n{ E::Pt(P { x: a + 1, y: 0 }) } proof { omega }\n", "4294967294", "4294967295");
}

/// The values of a variant that an enum does not have at this time do not change a comparison.
#[test]
fn a_comparison_ignores_the_values_of_other_variants() {
    let src = format!("{NESTED}fn f() -> bool\n  ensures result == @\n{{\n  let mut e = E::I(In::C(7, 7))\n  e = E::I(In::A)\n  e == E::I(In::A)\n}} proof {{ omega }}\n");
    twin("nested_stale", &src, "true", "false");
    let src = format!("{NESTED}fn g(i: In) -> In\n  ensures result == i\n{{ i }} proof {{ omega }}\n\
                       fn f() -> bool\n  ensures result == @\n{{\n  let i = g(In::A)\n  i == In::A\n}} proof {{ omega }}\n");
    twin("nested_unused", &src, "true", "false");
}

#[test]
fn an_option_or_a_result_that_contains_structs_and_enums() {
    let src = format!("{NESTED}fn o(a: u32) -> Option<P>\n  ensures match result {{ Some(p) => p.x == a && p.y == 1, None => a <= 3 }}\n\
                       {{ if a > 3 {{ Some(P {{ x: a, y: 1 }}) }} else {{ None }} }} proof {{ omega }}\n\
                       fn f() -> u32\n  ensures result == @\n{{\n  let r = o(7)\n  if let Some(p) = r {{ p.x + p.y }} else {{ 0 }}\n}} proof {{ omega }}\n");
    twin("option_struct", &src, "8", "9");
    let src = format!("{NESTED}fn f(a: u32) -> Result<P, In>\n  ensures match result {{ Ok(p) => p.x == a, Err(e) => e == @ }}\n\
                       {{ if a > 3 {{ Ok(P {{ x: a, y: 1 }}) }} else {{ Err(In::B(a)) }} }} proof {{ omega }}\n");
    twin("result_enum", &src, "In::B(a)", "In::A");
}

/// The program calculates the right side of `&&` and `||` only if the left side does not decide.
/// This is also true for an `if` at the end of a block, with or without `else`.
#[test]
fn a_call_in_the_right_side_of_a_condition() {
    let g = "fn g(p: Slice<u64>, x: usize) -> u64\n  requires x < p.len\n  ensures result == p[x]\n{ p[x] } proof { omega }\n\
             fn f(p: Slice<u64>, x: usize, y: usize) -> u64\n  requires p.len == 9\n";
    for (name, ensures, body, yes, no) in [
        (
            "or_last_statement",
            "ensures result == 1 => (x >= 9 || p[x] == 1)",
            "if x < 9 { if g(p, x) != 1 @ g(p, x) > 7 { return 0 } }\n  1",
            "||",
            "&&",
        ),
        (
            "and_last_statement",
            "ensures result == 1 => (x >= 9 || p[x] != 5)",
            "if x < 9 { if y < 3 && g(p, x) == 5 || g(p, x) == @ { return 0 } }\n  1",
            "5",
            "6",
        ),
        ("or_tail", "ensures result == (if x >= 9 || p[x] == 5 { 1 } else { 0 })", "if x @ 9 || g(p, x) == 5 { 1 } else { 0 }", ">=", ">"),
        (
            "or_in_and",
            "ensures result == 1 => p[0] == 1 && (p[1] == 2 || p[2] == 3)",
            "if g(p, 0) == 1 && (g(p, 1) == 2 || g(p, 2) == @) { 1 } else { 0 }",
            "3",
            "4",
        ),
        (
            "else_if",
            "ensures result == 2 => p[1] == 5 || p[2] == 5",
            "if y < 5 { return 0 } else if g(p, 1) == 5 || g(p, @) == 5 { return 2 }\n  1",
            "2",
            "3",
        ),
    ] {
        twin(name, &format!("{g}  {ensures}\n{{\n  {body}\n}} proof {{ omega }}\n"), yes, no);
    }
}

#[test]
fn masks_and_remainders_are_the_same() {
    for bits in [8, 10, 12, 16, 18, 31] {
        let src = format!(
            "theorem t(a: u64, b: u64)\n  requires b == {} && a <= 4294967295\n  ensures a & b == a % @\n{{ omega }}\n",
            (1u64 << bits) - 1
        );
        twin(&format!("mask_{bits}"), &src, &(1u64 << bits).to_string(), &(1u64 << (bits - 1)).to_string());
    }
}

/// An element that the program changes, then reads in an array literal.
#[test]
fn an_array_literal_after_an_assignment_to_an_element() {
    twin(
        "literal_after_store",
        "fn f(a: i64) -> i64\n  requires a >= 0 && a <= 5\n  ensures result == 2 + a\n{\n  let mut v: [3]i64 = [a, 1, 2]\n\
         \x20 v[0] = v[@] + a\n  v = [v[2], v[1], v[0]]\n  v[2] + v[1] - 1 + v[0] - v[0]\n} proof { omega }\n",
        "2",
        "1",
    );
}

/// The checker reads `@cfg("!x")` as the compiler does, so that it can tell the two apart.
#[test]
fn one_function_for_each_system() {
    let pair = |a: &str, b: &str, value: &str| {
        let f = |cfg: &str, v: &str| {
            format!("@cfg({cfg})\nfn f(x: u64) -> u64\n  ensures result == 2\n{{ {v} }} proof {{ omega }}\n")
        };
        format!("{}{}", f(a, "2"), f(b, value))
    };
    // This system is the second of each pair, which is the one with a proof to make.
    let (here, other) = if cfg!(target_os = "macos") { ("macos", "linux") } else { ("linux", "macos") };
    for (i, (a, b)) in [
        (format!("\"!{here}\""), format!("\"{here}\"")),
        (format!("\"{other}\""), format!("\"!{other}\"")),
        ("windows".to_string(), "\"!windows\"".to_string()),
        ("windows".to_string(), "not(windows)".to_string()),
    ]
    .iter()
    .enumerate()
    {
        let good = pair(a, b, "2");
        proofs::accept(&format!("cfg_{i}"), &good);
        proofs::reject(&format!("cfg_{i}_false"), &good, &pair(a, b, "3"));
    }
}

/// Each file of `std` that has a part for Windows, with a name and without, in a program that has a
/// proof of a generic function (the checker then finds the type of each call in all files).
#[test]
fn a_proof_in_a_program_that_uses_the_system() {
    for name in ["env", "fs", "io", "net", "process", "sync", "thread", "tls"] {
        for (i, alias) in ["", " as part"].iter().enumerate() {
            twin(
                &format!("std_{name}_{i}"),
                &format!(
                    "use \"std/{name}.fl\"{alias}\nfn same<T>(x: T) -> T\n  ensures result == x\n{{ x }} proof {{ omega }}\n\
                     fn f(x: u64) -> u64\n  requires x < 9\n  ensures result == x + 1\n{{ same(x) + @ }} proof {{ omega }}\n"
                ),
                "1",
                "2",
            );
        }
    }
}

/// An `extern fn` has no body. The checker must not read the next function as one.
#[test]
fn a_generic_function_after_an_extern_function() {
    for (i, signature) in ["a(x: u64)", "a(x: u64) with { Ffi }", "a(x: u64) -> i32", "a(x: u64) -> i32 with { Ffi }"]
        .iter()
        .enumerate()
    {
        twin(
            &format!("extern_{i}"),
            &format!(
                "extern \"C\" fn {signature}\nfn f(x: u64) -> u64\n  requires x < 9\n  ensures result == x + 1\n{{ same(x) + @ }} proof {{ omega }}\n\
                 extern \"C\" fn b() -> i32\nfn same<T>(x: T) -> T\n  ensures result == x\n{{ x }} proof {{ omega }}\n"
            ),
            "1",
            "2",
        );
    }
}
