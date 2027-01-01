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
