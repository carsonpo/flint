# Language

This page describes the syntax of Flint. [Memory](MEMORY.md), [Option and Result](RESULTS.md), [Text](TEXT.md), [Bounds checks](BOUNDS.md), [SIMD](SIMD.md), [Threads](THREADS.md) and [Proofs](VERIFICATION.md) have their own pages.

## Functions

Parameters and results have types. The last expression is the result. Use `return` to leave early. A new line ends a statement.

```flint
fn clamp(x: u64, lo: u64, hi: u64) -> u64 {
  if x < lo { return lo }
  if x > hi { return hi }
  x
}
```

The compiler inlines small functions that have no loops and no calls. To control this, write an attribute before `fn`:

| Attribute | Result |
|---|---|
| `@inline` | The compiler always inlines the function. A recursive function is an error. |
| `@noinline` | The compiler does not inline the function. |
| `@export` | Python, JavaScript, C and Rust can call the function. |

## Variables

`let` makes a value that you cannot change. `let mut` makes a value that you can change.

```flint
const LIMIT: usize = 64

fn fill() -> u64 {
  let step: u64 = 3
  let mut total: u64 = 0
  for i in 0..LIMIT {
    total = total + step
  }
  total
}
```

## Types

| Type | Values |
|---|---|
| `u8` `u16` `u32` `u64` `u128` `usize` | Unsigned integers. |
| `i8` `i16` `i32` `i64` `i128` `isize` | Signed integers. |
| `f32` `f64` | Floating-point numbers. |
| `bool` | `true` or `false`. |
| `usize in 0..16` | An integer in a range. The compiler proves the range. |
| `Slice<T>` | A read-only view of elements in memory. |
| `str` | [Text](TEXT.md). You can use `str` where a function needs `Slice<u8>`. |
| `StrBuf` | [Text](TEXT.md#strbuf) that can grow. It is in `std/string.fl`. |
| `Buf<T>` | A growable [array](MEMORY.md#heap-memory) on the heap. |
| `Box<T>` | One value on the [heap](MEMORY.md#one-value-on-the-heap). |
| `Option<T>` | [A value or nothing](RESULTS.md): `Some(value)` or `None`. |
| `Result<T, E>` | [A value or an error](RESULTS.md): `Ok(value)` or `Err(error)`. |
| `[16]u64` | An array of 16 elements on the stack. |
| `u8xN` `f32xN` `f64xN` | A [vector](SIMD.md). The target sets the number of lanes. |
| `AtomicU32` `AtomicU64` `AtomicBool` | A value that [threads can share](THREADS.md#atomics). |

`usize` has 64 bits on ARM64, x86-64 and WebAssembly.

`i128` and `u128` work on ARM64, x86-64, and WebAssembly. They support literals larger than 64 bits (decimal, hex, binary, and octal), arithmetic, shifts across bit 64, comparisons, `as` casts with all integer and float types, `Buf<T>`, `HashMap<K, V>`, `BTreeMap<K, V>`, `std/sort.fl`, and `fmt`.

**Integer width.** Every integer type wraps and truncates at its exact bit width across ARM64, x86-64, and WebAssembly (`u8` at 8 bits, `u16` at 16 bits, `u32` at 32 bits, `u64` at 64 bits, and the signed types sign-extend at their width). Shift counts mask to `width - 1`.

**Mixed integer types.** You can use two integer types in one operation. The compiler selects the type of the result:

| Source | Type of the result |
|---|---|
| A variable and a number: `x + 1` | The type of the variable. |
| Two numbers: `4 - 9` | `u64`, or `i64` if the result is negative. |
| `+` `-` `*` `/` `%` `&` `\|` `^` on two types | The type with more bits. If the bits are equal, the type with a sign. |
| `<<` `>>` | The type on the left. |
| `if`, `match`, `select`, `min`, `max` | A type that can hold all the values. If there is none, `i64`. |
| `==` `!=` `<` `<=` `>` `>=` | `bool`. The comparison is exact for all types: `-1` is always less than `1`. One exception: for a `u64`, `x == -1` is true if all the bits of `x` are 1. |

**Order of the operators.** From the tightest: `*` `/` `%`, then `+` `-`, `<<` `>>`, `&`, `^`, `|`, the comparisons, `&&`, `||`. Thus `raw & 128 != 0` is `(raw & 128) != 0`.

**Conversion.** If you put an integer in a smaller type, the program keeps only the low bits. For example, 300 in a `u8` becomes 44. In a function with a proof, you must prove that the value fits.

An `inout` argument must have exactly the type of the parameter. The elements of an array, a slice or a `Buf` must also have the same type.

**Division.** The compiler must prove that the divisor is not zero. Early-return guards narrow the fallthrough path:

```flint
fn mean(total: u64, n: u64) -> u64 {
  if n == 0 { return 0 }
  total / n
}
```

**Rounding.** `floor`, `ceil`, `round` and `trunc` are built in for floating-point numbers. `round` moves a half to the nearest even number, so `round(2.5)` is 2.

## Conditions and loops

```flint
fn sum_until(xs: Slice<u8>, stop: u8) -> u64 {
  let mut total: u64 = 0
  let mut i: usize = 0
  while i < xs.len {
    let x = xs[i]
    i = i + 1
    if x == 0 {
      continue
    } else if x == stop {
      break
    }
    total = total + x
  }
  total
}
```

`for i in 0..n` counts from 0 to `n - 1`.

`while let` and `if let` test a pattern. Refer to [Option and Result](RESULTS.md#return-an-option).

`select(condition, a, b)` returns `a` or `b` without a branch. It always calculates both values.

## Structs and methods

A `struct` is plain data. An assignment copies it. Put its methods in an `impl` block.

```flint
struct Point { x: f64, y: f64 }

impl Point {
  fn new(x: f64, y: f64) -> Point {
    Point { x: x, y: y }
  }

  fn length(self) -> f64 {
    sqrt(self.x * self.x + self.y * self.y)
  }
}

test "3-4-5 triangle" {
  let p = Point::new(3.0, 4.0)
  check p.length() == 5.0
}
```

If a struct owns memory, declare it as `linear struct`. Refer to [Memory](MEMORY.md).

Nested field reads and writes work directly (`a.b.c`, `items[i].span.file`), and you can call `inout self` methods or pass `inout` arguments directly on `Buf<T>` elements (`items[i].bump()`).

### Size in memory

A struct has the same layout as in C. Each field uses only the bytes that its type needs, and the fields stay in the order of the source. `size_of::<T>()` gives the distance in bytes between two elements of a `Buf<T>`.

```flint
struct Token { kind: u8, flags: u8, width: u16, offset: u32 }

test "the size of a token" {
  check size_of::<Token>() == 8
  check size_of::<bool>() == 1
}
```

| Type | Bytes |
|---|---|
| `bool`, `u8`, `i8` | 1 |
| `u16`, `i16` | 2 |
| `u32`, `i32`, `f32` | 4 |
| `u64`, `i64`, `usize`, `isize`, `f64`, `Box<T>` | 8 |
| `u128`, `i128`, `Slice<T>`, `str` | 16 |
| `Buf<T>` | 24, and the elements are on the heap |
| `[N]T` | `N` elements |
| `enum` | 8 for the variant, and then the largest set of values. Each value starts at a multiple of 8 bytes. |

To make a struct small, put its largest fields first. A proof cannot use `size_of`.

## Fixed-size arrays

An array `[N]T` can be initialized with a repeat value (`[0; 16]`) or a list literal (`[1, 2, 3, 4]`), stored inside a struct, returned by value, or declared as a read-only `const` table packed directly into read-only data (`.rodata` / `__const` / WASM data segment) with zero startup code:

```flint
const WEIGHTS: [4]u32 = [2, 3, 5, 7]

struct Header {
  magic: [4]u8,
  count: u32,
}

fn sum_weights() -> u32 {
  let mut total: u32 = 0
  for i in 0..WEIGHTS.len {
    total = total + WEIGHTS[i]
  }
  total
}
```

To change an element, declare the array with `let mut` or `inout`. `a.swap(i, j)` exchanges two elements, as for a [buffer](MEMORY.md#buffer-operations).

## Enums and match

An enum value is one of a set of variants. A variant can hold values of any type. A `match` must have an arm for each variant.

```flint
enum Shape { Point, Circle(f64), Rect(f64, f64) }

fn area(s: Shape) -> f64 {
  match s {
    Shape::Point => 0.0,
    Shape::Circle(r) => 3.14159 * r * r,
    Shape::Rect(w, h) => w * h,
  }
}

test "area of a rectangle" {
  check area(Shape::Rect(2.0, 3.0)) == 6.0
}
```

### Patterns

| Pattern | Matches |
|---|---|
| `Shape::Rect(w, h)` | One variant. It gives a name to each value. |
| `Shape::Circle(_)` | One variant. It ignores the value. |
| `0`, `true` | One integer, or one `bool`. |
| `n` | All values. It gives the value a name. |
| `_` | All values. |

To add a condition to an arm, write `if` after the pattern. This is a guard.

```flint
fn grade(points: u64) -> u64 {
  match points {
    0 => 0,
    n if n > 100 => 100,
    n => n,
  }
}

test "guards" {
  check grade(0) == 0
  check grade(55) == 55
  check grade(900) == 100
}
```

An arm with a guard does not complete a `match`. Add an arm without a guard for the same variant.

A pattern cannot be a range, a byte such as `b'a'`, text, or two values with `|`. Use a guard or `if`.

### Match two values

Put two or three values in parentheses to test them together.

```flint
enum Value { Int(i64), Float(f64), Missing }

fn same(a: Value, b: Value) -> bool {
  match (a, b) {
    (Value::Int(x), Value::Int(y)) => x == y,
    (Value::Float(x), Value::Float(y)) => x == y,
    (Value::Missing, Value::Missing) => true,
    _ => false,
  }
}

test "compare two values" {
  check same(Value::Int(4), Value::Int(4))
  check !same(Value::Int(4), Value::Missing)
}
```

## Generic functions and types

A generic function works with more than one type. Write the type parameters between `<` and `>`.

```flint
struct Pair<A, B> { first: A, second: B }

impl<A, B> Pair<A, B> {
  fn new(first: A, second: B) -> Pair<A, B> {
    Pair { first: first, second: second }
  }
}

fn largest<T>(xs: Slice<T>, start: T) -> T {
  let mut best = start
  for i in 0..xs.len {
    if xs[i] > best { best = xs[i] }
  }
  best
}

test "generics" {
  let p = Pair::<u64, bool>::new(7, true)
  check p.first == 7

  provide { Alloc } {
    let mut xs = Buf<f32>::new()
    defer { xs.free() }
    xs.push(1.5)
    xs.push(3.5)
    check largest(xs.as_slice(), 0.0) == 3.5
  }
}
```

The compiler usually finds the type from the arguments. To set the type, write `::<` and `>` after the name, as in `largest::<f32>(...)`.

The compiler makes a separate copy of the code for each type. A generic function has the same speed as a function that you write for one type.

You do not declare what a type parameter must do. The compiler examines the body for each type that you use. If `T` has no `>` operation, the error is in the generic function.

### Compare and hash any type

These built-in functions compare all fields of a plain struct. They also work on numbers and on `Slice<u8>`.

| Function | Result |
|---|---|
| `eq(a, b)` | `true` if the values are the same. |
| `cmp_ord(a, b)` | -1, 0 or 1. It compares the fields in order. |
| `hash_of(a)` | A 64-bit hash. |
| `fast_hash_of(a)` | A faster hash. Use it only for keys that you trust. |
| `sip_hash_of(a, k0, k1)` | A hash with a secret key. |

With `eq` and generics, one table can hold all types of keys and values. This example shows the method. For a real program, use a [collection](COLLECTIONS.md).

```flint
struct Cell { row: u32, col: u32 }

linear struct Table<K, V> { keys: Buf<K>, vals: Buf<V> }

impl<K, V> Table<K, V> {
  fn new() -> Table<K, V> with { Alloc } {
    Table { keys: Buf<K>::new(), vals: Buf<V>::new() }
  }

  fn put(inout self, key: K, val: V) with { Alloc } {
    self.keys.push(key)
    self.vals.push(val)
  }

  fn get(self, key: K) -> Option<V> {
    for i in 0..self.keys.len {
      if i < self.vals.len && eq(self.keys[i], key) {
        return Some(self.vals[i])
      }
    }
    None
  }

  fn drop(move self) with { Alloc } {
    self.keys.free()
    self.vals.free()
  }
}

test "a table with struct keys" {
  provide { Alloc } {
    let mut t = Table::<Cell, u64>::new()
    t.put(Cell { row: 1, col: 2 }, 30)
    check t.get(Cell { row: 1, col: 2 }).is_some()
    check t.get(Cell { row: 9, col: 9 }).is_none()
  }
}
```

## Text and bytes

| Literal | Meaning |
|---|---|
| `"line\n"` | Text with escapes. |
| `r#"{"id": 1}"#` | Raw text. The compiler does not read escapes. |
| `b'\n'` | One byte, as a `u8`. |

[Text](TEXT.md) shows how to put values in text.

## Effects

An effect is a permission. A function must list each effect that it uses, and each effect that its callees use.

```flint error=F210
fn make() -> Buf<u8> {
  Buf<u8>::new()
}
```

The compiler gives the correction: add `with { Alloc }`.

```flint
fn make() -> Buf<u8> with { Alloc } {
  Buf<u8>::new()
}
```

| Effect | Permits |
|---|---|
| `Alloc` | `Buf`, `Box`, `StrBuf`, `fmt` and atomics. |
| `Fs` | [Files](FILES.md), standard input and standard output. |
| `Env` | Arguments, environment variables and [other programs](FILES.md#start-another-program). |
| `Clock` | `Clock.now_ns()`, and `sleep_ms` from `std/env.fl`. |
| `Tasks` | `scope` and `spawn`. |
| `Thread` | [Locks and channels](THREADS.md) from `std/sync.fl`. |
| `Net` | The [network](NETWORK.md) modules. |
| `Ffi` | Calls to C functions, and calls through a function value. |
| `Cuda` | CUDA calls. |
| `Unsafe` | Raw memory access. |

To grant an effect in one block, use `provide`. This is usual in tests, because a `test` block starts with no effects.

## Modules

`use` adds the names in a file to your file. With `as`, you must write the alias and `::` before each name.

```flint
use "std/bytes.fl"
use "std/hash.fl" as hash

test "imports" {
  check slice_eq("abc", "abc")
  check hash::fnv1a_64("a") != hash::fnv1a_64("b")
}
```

| Path | File |
|---|---|
| `"std/bytes.fl"` | A file in the standard library. |
| `"./util.fl"` | A file relative to this file. |
| `"pkg:tokenizer/bpe.fl"` | A file in a package from `flint.toml`. |

In a proof, write the alias before a lemma also: `use_lemma hash::name(x)` or `reveal hash::name(x)`.

You can write `pub` before `fn`, `struct` or `const` to show that other files can use the item. Flint 0.1 does not hide items without `pub`.

`flint.toml` gives the location of each package:

```toml title="flint.toml"
[packages]
tokenizer = "packages/tokenizer"
```

## Compile for one target

`@cfg` keeps an item only if the flag is set. The compiler sets these flags: `arm64` or `x86_64` for the processor and `macos`, `linux` or `windows` for the system, or `wasm32`. To add a flag, use `--cfg name`. To reverse a flag, write `@cfg("!name")`.

```flint
@cfg(arm64)
fn arch() -> u64 { 1 }
@cfg(x86_64)
fn arch() -> u64 { 2 }
@cfg(wasm32)
fn arch() -> u64 { 3 }

test "one definition remains" {
  check arch() > 0
}
```

`@cfg` goes before a function, a type, a constant, a `test`, an `impl` block, a method or a `use`:

```text
@cfg(windows)
use "./registry.fl"
```

In a function, `Os.is_windows()`, `Os.is_linux()` and `Os.is_macos()` give the system. The compiler keeps only the branch for that system, but it examines all of them, so a function that exists on one system only needs `@cfg`.

## Tests

A `test` block has a name and one or more `check` statements.

```flint
test "push increases the length" {
  provide { Alloc } {
    let mut b = Buf<u32>::new()
    defer { b.free() }
    b.push(42)
    check b.len == 1
  }
}
```

```bash
flint test file.fl
flint test file.fl --target wasm32
```

The WebAssembly target runs the tests in Node.js. For Windows, refer to [Windows programs on other systems](CLI.md#windows-programs-on-other-systems).

## Reserved keywords

Do not use these words as variable, field, function, or type names:

| Group | Keywords |
|---|---|
| Declarations | `fn`, `struct`, `enum`, `impl`, `linear`, `const`, `extern`, `pub`, `use`, `as`, `test` |
| Bindings and modes | `let`, `mut`, `inout`, `move`, `defer` |
| Control flow | `if`, `else`, `match`, `while`, `for`, `in`, `return`, `break`, `continue` |
| Effects and tasks | `with`, `provide`, `scope`, `spawn`, `check` |
| Literals | `true`, `false` |
| Proofs | `spec`, `theorem`, `lemma`, `proof`, `requires`, `ensures`, `invariant`, `decreases`, `forall`, `assert`, `use_lemma`, `by_cases`, `sorry` |
