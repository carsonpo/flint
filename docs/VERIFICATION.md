# Proofs

You can state what a function must do. The compiler then proves the statement for all inputs, or rejects the program. The proof has no cost at run time.

You do not need proofs to use Flint. [Bounds checks](BOUNDS.md) and [memory rules](MEMORY.md) always apply. Use a proof when a test is not sufficient.

This function finds a value. The three lines after `ensures` tell all that a caller must know: if there is a result, the value is at that position. If there is none, the value is not in the list.

```flint title="find.fl"
fn find(xs: Slice<u8>, v: u8) -> Option<usize>
  ensures match result {
    Some(i) => i < xs.len && xs[i] == v,
    None => forall k in 0..xs.len: xs[k] != v
  }
{
  for i in 0..xs.len
    invariant forall k in 0..i: xs[k] != v
  {
    if xs[i] == v { return Some(i) }
  }
  None
} proof { omega }
```

If you start the loop at 1, the program does not compile, because the first value is not examined.

## State a condition

- `requires` is a condition that the caller must meet.
- `ensures` is a condition that the function must meet. `result` is the value that it returns.
- `proof { omega }` tells the compiler to prove the conditions with integer arithmetic.

```flint title="midpoint.fl"
fn midpoint(lo: usize, hi: usize) -> usize
  requires lo < hi
  ensures lo <= result && result < hi
{
  lo + (hi - lo) / 2
} proof { omega }
```

```bash
flint explain --proof midpoint.fl
```

The usual formula, `(lo + hi) / 2`, does not pass. The sum can be larger than 64 bits:

```flint error=F401
fn midpoint(lo: usize, hi: usize) -> usize
  requires lo < hi
  ensures lo <= result && result < hi
{
  (lo + hi) / 2
} proof { omega }
```

## Prove a loop

A loop needs an `invariant`. This is a condition that is true before the loop, and after each iteration. In `find`, the invariant tells that no earlier position has the value.

A `while` loop also needs `decreases`. This is a number that becomes smaller in each iteration. It proves that the loop ends. A `for` loop always ends, so it does not need one.

```flint
fn fill_zero(inout b: Buf<u64>)
  ensures forall k in 0..b.len: b[k] == 0
{
  let mut i: usize = 0
  while i < b.len
    invariant i <= b.len
    invariant forall k in 0..i: b[k] == 0
    decreases b.len - i
  {
    b[i] = 0
    i = i + 1
  }
} proof { omega }
```

If the proof of a loop fails, find the fact that the next iteration needs. Add that fact as an `invariant`.

## Find why a proof fails

The error marks the part of the condition that is not proved. If it can, it also gives values that make this part false:

```flint title="count.fl" error=F401
fn count_up(n: u32) -> u32
  requires n < 100
  ensures result == n
{
  let mut i: u32 = 0
  while i < n
    invariant i <= n && i < 50
    decreases n - i
  {
    i = i + 1
  }
  i
} proof { omega }
```

```text
error[F401]: … cannot prove that each turn of the loop keeps this `invariant`
 7 |     invariant i <= n && i < 50
   |                         ^^^^^^
   = note: must be true here: (i + 1) < 50
   = note: it is false for: i = 49, n = 50
```

| The note | What to do |
|---|---|
| `it is false for: …` | Examine the values. If they are possible, correct the code or the condition. |
| `it is false for: …`, but the values are not possible | The proof knows only the `invariant` of a loop, and the `ensures` of a called function. Add the fact that is missing there. |
| `no example was found` | The condition can be true, but the prover needs more facts. Add an `assert`, or use a theorem. |
| `the search stopped at its limit` | The step is too large. Prove smaller steps with `assert` first. |

`f(...)` is the result of a call of `f`. If the condition contains more than one call, `f(...)#2` is the result of the second one.

## Compare the old and the new values

For an `inout` parameter, `old(...)` is the value before the call. Also state what does **not** change. If you do not, a caller cannot know it.

```flint
fn swap(inout b: Buf<u64>, i: usize, j: usize)
  requires i < b.len && j < b.len
  ensures b.len == old(b).len && b[i] == old(b)[j] && b[j] == old(b)[i]
  ensures forall k in 0..b.len: (k != i && k != j) => (b[k] == old(b)[k])
{
  let t = b[i]
  b[i] = b[j]
  b[j] = t
} proof { omega }
```

The function does not test `i` and `j`. The caller must prove `requires`, so the [bounds check](BOUNDS.md) uses it.

## Define your own words

A `spec fn` is a function for conditions only. It makes no machine code. Use it to tell what the correct answer is in the most simple form. Then prove that the fast loop gives the same answer.

```flint
spec fn total(xs: Slice<u32>, n: usize) -> u64
  requires n <= xs.len && n <= 1000000
  ensures result <= n * 4294967295
  decreases n
{
  if n == 0 { 0 } else { total(xs, n - 1) + (xs[n - 1] as u64) }
}

fn sum(xs: Slice<u32>, n: usize) -> u64
  requires n <= xs.len && n <= 1000000
  ensures result == total(xs, n)
{
  let mut s: u64 = 0
  for i in 0..n
    invariant s == total(xs, i) && s <= i * 4294967295
  {
    s = s + (xs[i] as u64)
  }
  s
} proof { omega }
```

The limits are necessary. Without them, the sum can be larger than 64 bits, and the compiler rejects the addition.

### Hide a definition

A proof sees the definition of each `spec fn` that it uses. If a definition is large, this makes each proof slow. Write `opaque` to hide it:

```flint
opaque spec fn square(a: u64) -> u64
  requires a <= 1000
{ a * a }

theorem same_input(a: u64, b: u64)
  requires a == b && b <= 30
  ensures square(a) == square(b)
{ omega }

theorem small(a: u64)
  requires a <= 30
  ensures square(a) <= 900
{
  reveal square(a)
  omega
}
```

- Without `reveal`, a proof knows that equal inputs give equal outputs, and it knows the `ensures` of the function.
- `reveal square(a)` shows the definition for the argument `a` only. You can also use it as a statement in the body of a function.

### Leave out a definition

A `spec fn` with no body is a function that the proof knows nothing about:

```flint
spec fn checksum(block: u64) -> u64

theorem same_block(a: u64, b: u64)
  requires a == b
  ensures checksum(a) == checksum(b)
{ omega }
```

- Equal inputs give equal outputs, and the result is in the range of its type. There are no other facts.
- It cannot have `requires`, `ensures` or `decreases`. If a theorem needs a fact about it, write that fact as a `requires` of the theorem.
- `flint explain --proof` shows the name of each one in the line `Axioms / Unchecked`.
- A program cannot call it.

## Use a theorem again

A `theorem` or a `lemma` has a proof but makes no machine code. `use_lemma` applies one that is earlier in the file. `induction` proves a statement for 0, and then for each next number.

```flint
theorem sorted_step(xs: Slice<u64>, i: usize, d: usize)
  requires i + d < xs.len
  requires forall k in 0..xs.len - 1: xs[k] <= xs[k + 1]
  ensures xs[i] <= xs[i + d]
{
  induction d {
    omega
  } step {
    assert xs[i + d] <= xs[i + d + 1]
    omega
  }
}

theorem sorted_all(xs: Slice<u64>)
  requires forall k in 0..xs.len - 1: xs[k] <= xs[k + 1]
  ensures forall i in 0..xs.len: forall j in i..xs.len: xs[i] <= xs[j]
{
  intro i
  intro j
  use_lemma sorted_step(xs, i, j - i)
  omega
}
```

## Proof words

| Word | Use |
|---|---|
| `omega` | Prove a statement about integers. |
| `assert` | Prove a fact, then use it in the next steps. In a test or a function with no proof, use `check`: an `assert` there is an error. |
| `intro i` | Take one value from a `forall`. |
| `induction d { } step { }` | Prove a statement for all values of `d`. |
| `by_cases` | Prove each side of a condition. |
| `witness i` | Give the value for an `exists`. |
| `use_lemma name(...)` | Apply an earlier theorem. |
| `reveal f(...)` | Show the definition of an `opaque spec fn` for these arguments. |
| `sorry` | Mark a gap. The program does not compile until you remove it. |

## What you can use in a proof

| Part of the language | Supported in a proof |
|---|---|
| Numbers | All integers, from 8 to 128 bits, with and without a sign. An overflow is an error. A value that does not fit in a smaller type is also an error. |
| Data | `Slice`, `Buf`, arrays, structs and their methods, `Option`, `Result`, and an `enum`. A variant can contain integers, structs of integers, and other enums of these. |
| Control | `if`, `match`, `if let`, `while`, `for`, `break`, `continue`, `return`, and loops in loops. |
| Functions | Functions that call themselves or each other, with `decreases`. Generic functions, for each type that the program uses. The program must use the function one time or more. |
| Conditions | `forall`, `exists`, `match`, `old`, `=>`, "and", "or", and your own `spec fn`. |
| Structs as results | A function can return a struct. Its contract can use each field, for example `ensures result.lo <= result.hi`. |
| Arrays as values | `let t: [3]u8 = [1, 2, 3]`, `[0; 64]`, and a function that returns an array. The elements are integers. Write the type of the array. |
| Comparisons as values | A comparison can be a `bool` value, for example `result == (x > 3)` or `let big = x > 3`. |
| Effects | `Alloc`, for example to `push` to a buffer. |
| Names | Each name that does not contain `__`. The prover uses names with `__` for fields and old values. A parameter of a verified function cannot have the name `result`. |

### Products of variables

`omega` can prove a condition that multiplies two variables. The usual case is the index of a cell in a grid:

```flint
fn cell(grid: Slice<u32>, rows: usize, cols: usize, r: usize, c: usize) -> u32
  requires rows <= 65536 && cols <= 65536 && grid.len == rows * cols
  requires r < rows && c < cols
{
  grid[r * cols + c]
} proof { omega }
```

| Statement | `omega` proves it if |
|---|---|
| `a * c + b < n * c` | `a < n` and `b < c` |
| `a * b <= n * c` | `a <= n` and `b <= c` |
| `a * (b + c) == a * b + a * c` | nothing more is necessary |
| `(a * c + b) / c == a` and `(a * c + b) % c == b` | `b < c` |

Give a limit for each size, such as `rows <= 65536`. Without a limit, the product can overflow, and the compiler rejects the proof.

`omega` multiplies two known facts at a time. It does not find each proof that is possible. If it fails, prove a smaller step with `assert` first.

## What you cannot use in a proof

The compiler rejects a proof that uses one of these. It does not ignore them.

| Not possible in a proof | What to do |
|---|---|
| `f32`, `f64` and `str` | Use integers, and `Slice<u8>` for text. |
| `?`, `defer` and `while let` | Use `match` and `while`. |
| `swap` | Use three assignments: `let t = b[i]`, `b[i] = b[j]` and `b[j] = t`. |
| `size_of` | Write the number, and examine it in a test. |
| `Buf<T>::zeros` | Use `Buf<T>::new` and `push`. Or let the caller make the buffer, and use it as `inout`. |
| A `const` that is an array | Put the array in the function: `let t: [3]u8 = [1, 2, 3]`. |
| An `enum` that contains a `Buf`, a `Slice`, an array or a field with a limited range | Keep these in a struct, and put only numbers in the `enum`. |
| A struct as a parameter of a theorem | Use one parameter for each field. |
| Input and output, such as `Fs`, and function values | Do this work in the caller. |

A proof knows the value of a `const` that is an integer or a `bool`. You can use its name or its number:

```flint
const HEADER: usize = 4 * 2

fn last_header_byte(file: Slice<u8>) -> u8
  requires file.len >= 8
{
  file[HEADER - 1]
} proof { omega }
```

## Call a function that has conditions

Code without a proof can call a function that has a `requires` condition:

- If the call always breaks the condition, the program does not compile.
- If the compiler cannot know, the program examines the condition when it runs. If the condition is false, the program stops. From Python, you get a `ValueError`.
- If a program cannot examine the condition when it runs, the call does not compile. An example is a condition with `forall`.

## What a proof does not cover

- **A wrong condition.** A proof covers the conditions that you write. If the condition is not the one that you need, the proof does not help. To examine a condition, change the code to make an error in it. If the proof still passes, the condition is too weak.
- **The machine code.** The proof is about the source. The compiler that makes the machine code is tested, but it is not proven.
- **Other functions that do not end.** If a proven function calls one without a proof, the call can continue without end. To reject such calls, add `--strict-termination` to `flint check`, `flint build` or `flint explain --proof`.

If the `requires` conditions contradict each other, no call is possible, and each proof passes. The compiler finds this:

```flint error=F401
fn never(x: u64) -> u64
  requires x < 5 && x > 10
  ensures result == 99
{
  1
} proof { omega }
```

If the conditions are too difficult to examine, you get the warning `W401`. Then call the function from a test to make sure that a call is possible.

## Work on one proof

Flint keeps each proof that passes in `.flint/`. If you change a function or a theorem, Flint proves it again. It also proves again the items that use something you changed:

| You change | Flint proves again |
|---|---|
| The code or the proof of a function | That function |
| The `requires` or `ensures` of a function or theorem | That item, and each item that uses it |
| A `spec fn`, a type or a constant | Each item that uses it, also through other items |
| A comment, or the position of an item | Nothing |

An example with 784 proofs took 12 seconds the first time and 0.4 seconds the second time. After a change to one lemma, it took less than 1 second.

To prove only one item, give its name. Write a method as `Type::name`. You can use `--fn` more than one time:

```bash
flint explain --proof --fn find find.fl
```

Flint then accepts the conditions of the other items, and tells you how many it did not prove. Thus, the result is not a proof of the file. To get one, run the command again without `--fn`.

The output shows the time of each proof, and a list of the slowest ones. To prove all items again, add `--no-cache`.

## Examine a proof with a second program

The compiler can write each step of its proofs to a file. A [second program](VERIFIED.md#can-you-trust-the-prover) does the steps again, and makes the questions from your source:

```bash
flint explain --proof --emit-proof-trace find.json find.fl
flint check-proof find.json --source find.fl
```

Flint does not use its cache when it writes this file.

If the second program cannot make a question, it stops with `source-binding FAIL`. This does not mean that the code is wrong.

In an error message and in the file, `__m0$q$find` is the item `find` of the first file that has a name (`use "find.fl" as search`).

The second program does not accept `sorry`. To examine the other proofs before you remove each `sorry`, add `--allow-sorry` to the two commands. The result then starts with a list of the gaps:

```text
NOT A FULL PROOF: 1 gap(s) allowed via --allow-sorry. The result below is correct only if each gap is true.
  [gap] theorem sum_is_even: goal::case_false
OK EXCEPT GAPS (source-bound): verified 12 VC(s) (31 branch(es)) in 1.20 ms
```

In the file, each part that occurs more than one time is in a list with the name `defs`. `{"$":3}` refers to entry 3 of that list, and the first entry is 0.

## Proofs in the standard library

To see proofs in complete code, read these files:

| File | What is proven |
|---|---|
| [verified_binary_search_varint.fl](../examples/verified_binary_search_varint.fl) | A search and a number format. Start here. [Read more](VERIFIED_BASICS.md). |
| `std/arith_lemmas.fl` | 10 lemmas about multiplication and division, for use in your proofs. |
| `std/sort.fl` | Binary search on `u64` values. The generic `sort` has no complete proof. |
| `std/utf8.fl` | The ranges of UTF-8 characters and their lengths. |
| `std/collections/deque.fl` | Each position in the ring stays in range. |
| `std/collections/heap.fl` | The positions of the parent and the children. |

For larger proofs, refer to [What is proven](VERIFIED.md).
