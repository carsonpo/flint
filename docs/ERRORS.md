# Error codes

Each error has a code. For a short description in the terminal, use `flint explain F301`.

| Code | Problem |
|---|---|
| [F101](#f101-syntax) | The syntax is incorrect. |
| [F102](#f102-import) | The compiler cannot find an imported file. |
| [F201](#f201-type) | A value has the wrong type. |
| [F202](#f202-unknown-name) | The compiler does not know a name. |
| [F203](#f203-match-is-not-complete) | A `match` does not have an arm for each variant. |
| [F210](#f210-missing-effect) | A function does not declare an effect that it uses. |
| [F220](#f220-value-in-use) | You use a value after a move, or in two places. |
| [F221](#f221-threads-write-to-the-same-element) | Two threads can write to the same element. |
| [F222](#f222-value-not-released) | A value is not released on each path. |
| [F223](#f223-old-view) | You use a view after its buffer changed. |
| [F301](#f301-index-not-proven) | The compiler cannot prove that an index is in range. |
| [F302](#f302-number-not-in-range) | The compiler cannot prove that a number is in range. |
| [F401](#f401-proof-failed) | The compiler cannot prove a condition. |
| [F402](#f402-sorry) | A proof contains `sorry`. |

## F101: syntax

The compiler found text that it did not expect. The error points to the location. If the location looks correct, examine the line before it.

## F102: import

Examine the path after `use`. Write `"pkg:name/file.fl"` for a package, and make sure that `name` is in `flint.toml`. If the compiler cannot find `std/`, set `FLINT_STD`.

## F201: type

Convert the value with `as`, or correct the type. A common cause is `Str` or `string`. The text type is `str`.

These causes are also possible:

- `?` is in a function that does not return the same type, `Option` or `Result`. Refer to [Option and Result](RESULTS.md#pass-an-error-to-the-caller).
- The template of `fmt` has an expression, or a type that `fmt` cannot write. Refer to [Text](TEXT.md#make-text).
- A generic function uses an operation that the type does not have.
- Two functions, types or methods have the same name.
- A function has the name of a built-in function, such as `select`, or a name that starts with `__flint_`.
- A local variable has the name of a function, and you call it. Give the variable a different name.
- A generic type is more than 64 levels deep. This occurs when a generic function calls itself with a larger type each time.

## F202: unknown name

The error suggests names that are almost the same. For a name from an aliased module, write `::`, as in `hash::fnv1a_64(...)`.

## F203: match is not complete

```flint error=F203
enum Mode { Read, Write, Verify }

fn code(m: Mode) -> u64 {
  match m {
    Mode::Read => 1,
    Mode::Write => 2,
  }
}
```

Add an arm for `Mode::Verify`. To handle all other variants in one arm, use `_`.

An arm with a guard, such as `Mode::Write if ready`, does not count. Add an arm without a guard.

## F210: missing effect

```flint error=F210
fn now() -> u64 {
  Clock.now_ns()
}
```

Add `with { Clock }` after the result type. Each caller must also declare the effect. [Effects](LANGUAGE.md#effects) lists them all.

## F220: value in use

```flint error=F220
fn swap(inout a: u64, inout b: u64) {
  let t = a
  a = b
  b = t
}

test "swap" {
  let mut x: u64 = 1
  swap(inout x, inout x)
}
```

Do not pass the same value two times if one use is `inout`. If you moved a value, do not use it again. Pass it as a borrow, or move it later.

You cannot copy a linear value. To put one in a buffer, write `items.push(move item)`. To take one out, use `items.pop()`.

## F221: threads write to the same element

In a `spawn` block, the array index must be the variable of the `for` loop. Refer to [Parallel loops](THREADS.md#parallel-loops).

## F222: value not released

```flint error=F222
fn leak() -> usize with { Alloc } {
  let mut b = Buf<u8>::new()
  b.push(1)
  b.len
}
```

Add `defer { b.free() }` on the line after `let`. You can also return the value, or move it to another function.

The operator `?` can end a function early. If a value is not released at that point, the compiler gives this error. `defer` corrects it.

## F223: old view

```flint error=F223
fn stale() -> usize with { Alloc } {
  let mut b = Buf<u8>::new()
  let view = b.as_slice()
  b.push(1)
  let n = view.len
  b.free()
  n
}
```

Make the view after you change the buffer. Do not return a view of a buffer that the function owns. Return the buffer.

## F301: index not proven

```flint error=F301
fn first(xs: Slice<u8>) -> u8 {
  xs[0]
}
```

Test the length before you use the index: `if xs.len > 0 { return xs[0] }`. [Bounds checks](BOUNDS.md) shows more patterns.

## F302: number not in range

```flint error=F302
fn half(total: u64, n: u64) -> u64 {
  total / n
}
```

A divisor must not be zero. Test it first: `if n > 0 { return total / n }`. The same code applies to a type with a range, such as `usize in 0..16`.

## F401: proof failed

```flint error=F401
fn midpoint(lo: usize, hi: usize) -> usize
  requires lo < hi
  ensures lo <= result && result < hi
{
  (lo + hi) / 2
} proof { omega }
```

The error gives the values that break the condition. In this example, `lo + hi` can be larger than 64 bits. Write `lo + (hi - lo) / 2`. If the code is correct, the proof can need a stronger `invariant` or `requires`. Refer to [Proofs](VERIFICATION.md).

You also get this error in these conditions:

- The `requires` conditions contradict each other. No call is possible, so the proof has no value.
- The proof uses a part of the language that proofs do not have. Refer to [What you cannot use in a proof](VERIFICATION.md#what-you-cannot-use-in-a-proof).
- A `while` loop has no `decreases`.
- With `--strict-termination`, the function calls one that has no proof.

`W401` is a warning, not an error. It tells you that the compiler could not make sure that the `requires` conditions agree with each other.

## F402: sorry

`sorry` marks a proof that is not finished. Complete the proof. While you work, you can use `flint explain --proof --allow-sorry file.fl`. To do the other proofs again with the second program, refer to [Examine a proof with a second program](VERIFICATION.md#examine-a-proof-with-a-second-program).
