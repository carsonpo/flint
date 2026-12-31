# Text

`str` is text that does not change. `StrBuf` is text that can grow. You can use a `str` where a function needs `Slice<u8>`.

## Make text

`fmt` adds text to a `StrBuf`. Put the name of a variable in braces.

```flint
use "std/string.fl"

fn greeting(name: str, items: u64) -> StrBuf with { Alloc } {
  let mut out = StrBuf::new()
  fmt(inout out, "Hello {name}. You have {items} items.")
  out
}

test "greeting" {
  provide { Alloc } {
    let text = greeting("Ada", 3)
    check str_eq(text.as_slice(), "Hello Ada. You have 3 items.")
  }
}
```

The compiler reads the template when it builds the program. An incorrect name or type is a compile error. `fmt_ln` does the same and adds a new line.

| In the template | Result |
|---|---|
| `{name}` | The value of a variable. |
| `{}` | The next argument after the template. |
| `{0}`, `{1}` | An argument, by its position. |
| `{n:x}`, `{n:X}`, `{n:b}` | Hexadecimal (small or capital letters) or binary for integers. |
| `{n:08x}`, `{n:016x}`, `{n:04}` | Zero-padded minimum width for integers and floats. |
| `{v:>10}`, `{v:<10}` | Right-aligned or left-aligned minimum width (space-padded). |
| `{f:.2}`, `{f:.4}`, `{f:>8.2}` | Fixed decimal precision (and optional width/alignment) for `f32`/`f64`. |
| `{s:?}` | Text in quotation marks, with escapes. |
| `{{`, `}}` | One brace. |

```flint
use "std/string.fl"

test "arguments and format specifiers" {
  provide { Alloc } {
    let mut out = StrBuf::new()
    let code: u64 = 255
    let pi: f64 = 3.14159
    fmt(inout out, "{} of {}: 0x{code:04x} {:b} {pi:>6.2}", 1, 2, 5 as u64)
    check str_eq(out.as_slice(), "1 of 2: 0x00ff 101   3.14")
  }
}
```

- `fmt` accepts integers (including `i128` and `u128`), floating-point numbers, `bool`, `str`, `Slice<u8>` and `StrBuf`. It does not accept a struct.
- An expression in braces is an error. Write `let next = n + 1`, then `{next}`.
- The compiler checks format specifiers at compile time (for example, `{:x}` on `f64` or `{:.2}` on `u64` is a compile error).

## Print text

`Fs.print_str` prints text. It does not add a new line.

```flint title="hello.fl"
use "std/string.fl"

fn main() with { Fs, Alloc } {
  let name = "Ada"
  let mut out = StrBuf::new()
  fmt_ln(inout out, "Hello {name}")
  Fs.print_str(out.as_slice())
}
```

`Fs.print_u64(n)` and `Fs.print_f64(x)` print a number and a new line. To find out if a write was successful, use `stdout_write_all` from [`std/io.fl`](FILES.md#read-and-write-text).

## StrBuf

A `StrBuf` owns memory. The compiler releases it at the end of the scope, so you do not need `defer`.

| Operation | Result |
|---|---|
| `StrBuf::new()`, `StrBuf::with_cap(n)` | Empty text. |
| `StrBuf::from_slice(s)` | A copy of `s`. |
| `t.len()`, `t.is_empty()` | The number of bytes, and a test for no bytes. |
| `t.as_slice()` | A read-only view of the bytes. |
| `t.push_str(s)`, `t.push_byte(b)`, `t.push_char(c)` | Add text, one byte or one character. |
| `t.push_u64(n)`, `t.push_i64(n)`, `t.push_f64(x)` | Add a number. |
| `t.push_hex(n)`, `t.push_bool(b)` | Add hexadecimal, or `true` or `false`. |
| `t.push_quoted(s)`, `t.push_escaped_json(s)` | Add text with escapes. |
| `t.clone_buf()`, `t.clear()` | Make a copy, or remove all text. |

## Examine text

These functions take a `Slice<u8>` and do not allocate.

| Function | Result |
|---|---|
| `str_eq(a, b)` | `true` if the bytes are the same. |
| `str_cmp(a, b)` | -1, 0 or 1. |
| `str_starts_with(s, p)`, `str_ends_with(s, p)` | Tests the start or the end. |
| `str_find(s, p)` | The position of `p`. If `p` is absent, the result is `s.len`. |
| `str_contains(s, p)` | `true` if `p` is in `s`. |
| `str_trim(s)` | A view without the spaces at each end. |
| `str_split_count(s, b)` | The number of parts between separators. `b` is one byte, such as `b','`. |

`str_replace` makes new text, so it needs `Alloc` and returns a `StrBuf`.

## Read a number

Test `ok` before you use `val`.

```flint
use "std/string.fl"

test "read numbers" {
  let n = str_parse_u64("42")
  check n.ok && n.val == 42

  let x = str_parse_f64("2.5e1")
  check x.ok && x.val == 25.0

  let bad = str_parse_u64("4x")
  check !bad.ok
}
```

`str_parse_i64` reads a number that can have a minus sign.
