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
