# Option and Result

Flint has no exceptions and no null. A function that can fail returns an `Option` or a `Result`. Both types are built in.

| Type | Values | Use it when |
|---|---|---|
| `Option<T>` | `Some(value)` or `None` | A value can be absent. |
| `Result<T, E>` | `Ok(value)` or `Err(error)` | The caller must know the cause of the failure. |

## Return an Option

```flint
fn find(xs: Slice<u8>, needle: u8) -> Option<usize> {
  for i in 0..xs.len {
    if xs[i] == needle { return Some(i) }
  }
  None
}

fn find_or_zero(xs: Slice<u8>, needle: u8) -> usize {
  if let Some(i) = find(xs, needle) { i } else { 0 }
}

test "find a byte" {
  check find_or_zero("flint", b'n') == 3
  check find("flint", b'z').is_none()
}
```

`if let` runs its block only if the pattern matches. `while let` repeats its block until the pattern does not match.

## Return a Result

An enum is a good error type, because each variant can hold the details.

```flint
enum ParseError { Empty, BadByte(usize) }

fn parse(s: Slice<u8>) -> Result<u64, ParseError> {
  if s.len == 0 { return Err(ParseError::Empty) }
  let mut n: u64 = 0
  for i in 0..s.len {
    let c = s[i]
    if c < b'0' || c > b'9' { return Err(ParseError::BadByte(i)) }
    n = n * 10 + ((c - b'0') as u64)
  }
  Ok(n)
}

fn error_position(e: ParseError) -> usize {
  match e {
    ParseError::Empty => 0,
    ParseError::BadByte(at) => at,
  }
}

test "parse a number" {
  match parse("42") {
    Ok(n) => { check n == 42 }
    Err(_) => { check false }
  }
  match parse("4x") {
    Ok(_) => { check false }
    Err(e) => { check error_position(e) == 1 }
  }
}
```

| Method | Result |
|---|---|
| `o.is_some()`, `o.is_none()` | Tests an `Option`. |
| `r.is_ok()`, `r.is_err()` | Tests a `Result`. |

There are no other methods. To get the value, use `match`, `if let` or `?`.

## Pass an error to the caller

Write `?` after a call. If the call is successful, `?` gives you the value. If it is not, the function returns the error immediately.

```flint
fn checked(n: u64) -> Result<u64, u32> {
  if n > 100 { return Err(1) }
  Ok(n)
}

fn sum(a: u64, b: u64) -> Result<u64, u32> {
  let x = checked(a)?
  let y = checked(b)?
  Ok(x + y)
}

test "the first error stops the function" {
  check sum(3, 4).is_ok()
  check sum(3, 400).is_err()
}
```

Use `?` on an `Option` only in a function that returns an `Option`. Use `?` on a `Result` only in a function that returns a `Result`. For other combinations, the compiler gives [F201](ERRORS.md#f201-type).

## Release memory when a call fails

`?` can end the function early. Before it returns, it runs each `defer` block, in reverse order. It also calls each `drop` method.

```flint
fn checked(n: u64) -> Result<u64, u32> {
  if n > 100 { return Err(1) }
  Ok(n)
}

fn sum(a: u64, b: u64) -> Result<u64, u32> with { Alloc } {
  let mut kept = Buf<u64>::new()
  defer { kept.free() }
  kept.push(checked(a)?)
  kept.push(checked(b)?)

  let mut total: u64 = 0
  for i in 0..kept.len { total = total + kept[i] }
  Ok(total)
}

test "the buffer is released on each path" {
  provide { Alloc } {
    check sum(3, 4).is_ok()
    check sum(3, 400).is_err()
  }
}
```

If you release the buffer only at the end, `?` can skip the release. The compiler finds this error:

```flint error=F222
fn checked(n: u64) -> Result<u64, u32> {
  if n > 100 { return Err(1) }
  Ok(n)
}

fn first(a: u64) -> Result<u64, u32> with { Alloc } {
  let mut kept = Buf<u64>::new()
  let x = checked(a)?
  kept.push(x)
  kept.free()
  Ok(x)
}
```

## Return a value that owns memory

An `Option` or a `Result` can hold a buffer. The caller must then release the buffer.

```flint
fn copy(xs: Slice<u8>) -> Option<Buf<u8>> with { Alloc } {
  if xs.len == 0 { return None }
  let mut b = Buf<u8>::new()
  b.extend_slice(xs)
  Some(b)
}

test "release the buffer in the match" {
  provide { Alloc } {
    if let Some(b) = copy("flint") {
      check b.len == 5
      b.free()
    }
  }
}
```

## Functions for other languages

Do not return an `Option` or a `Result` from an `@export` function. Python, JavaScript and C receive only a number that they cannot read. Return a number, a `bool` or a struct.
