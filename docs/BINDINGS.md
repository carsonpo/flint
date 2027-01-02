# C and Rust

Build a library and a C header from the functions that have `@export`. Other functions stay private to the library.

<!-- figure: emit -->

## Build a static library

Save the [`dot` kernel](SIMD.md#a-portable-kernel) as `dot.fl`. Then build the library and the header:

```bash
flint build --emit staticlib dot.fl -o libdot.a
flint build --emit header dot.fl -o dot.h
```

A slice becomes two C parameters: a pointer and a number of elements.

```c title="dot.h"
float dot(const float* a_ptr, size_t a_len, const float* b_ptr, size_t b_len);
```

## Call it from C

```c title="main.c"
#include <stdio.h>
#include "dot.h"

int main(void) {
  float a[4] = {1, 2, 3, 4};
  float b[4] = {5, 6, 7, 8};
  printf("%.1f\n", dot(a, 4, b, 4)); /* 70.0 */
}
```

```bash
clang -O2 main.c libdot.a -o main
./main
```

## Call it from Rust

```rust title="main.rs"
unsafe extern "C" {
    fn dot(a: *const f32, a_len: usize, b: *const f32, b_len: usize) -> f32;
}

fn fast_dot(a: &[f32], b: &[f32]) -> f32 {
    unsafe { dot(a.as_ptr(), a.len(), b.as_ptr(), b.len()) }
}

fn main() {
    println!("{}", fast_dot(&[1.0, 2.0], &[3.0, 4.0])); // 11
}
```

```bash
rustc --edition 2024 -O -L . -l static=dot main.rs -o main
./main
```

## Structs

| Flint | C |
|---|---|
| Return a `struct` | The first parameter is a pointer to the result. |
| Return a `linear struct` | The first parameter is a pointer to the result. |
| `inout h: Hist` | `Hist* h` |
| `h: Hist` | `const Hist* h` |
| `move h: Hist` | `Hist* h`. Do not use the value after the call. |

Use the generated header. A Flint struct has the same layout as the C struct in the header: a `u8` field is a `uint8_t`, and a `[3]u16` field is a `uint16_t[3]`. Thus you can also give an array of structs to a `Slice<T>` parameter with no copy.

## Shared libraries and other targets

```bash
flint build --emit cdylib dot.fl -o libdot.dylib
flint build --emit staticlib --target x86_64-linux --simd avx2 dot.fl -o libdot_x64.a
```

You can build for Linux on a Mac without other tools.

## Call C from Flint

Declare the function with `extern "C"`. A C call needs an effect.

```flint
@link_name("getpid")
extern "C" fn process_id() -> i64 with { Ffi }

test "the process has an id" {
  provide { Ffi } {
    check process_id() > 0
  }
}
```

### Link a library

Put `@link` at the top of the file. Use `framework` for a macOS framework, and `lib` for a library. To link on one system only, put `@cfg` before it.

#### Windows

A Windows program contains the name of the DLL for each C function. Put `@link` before the function:

```text
@cfg(windows)
@link(lib = "user32")
extern "C" fn GetSystemMetrics(index: i32) -> i32 with { Ffi }
```

The functions of the C library, such as `strlen` and `qsort`, need no `@link`: they come from `ucrtbase.dll`, which is part of Windows. If a library exports a function with another name, such as `_isatty`, use `@link_name`. A function that no library contains is an error only if the program calls it.

`extern "C"` has the calling convention of Microsoft on Windows, in both directions. Thus you can give a window procedure or a table of COM methods to Windows.

C structs go to and from a function by value:

```flint title="inset.fl"
@cfg(macos)
@link(framework = "CoreGraphics")

struct CGPoint { x: f64, y: f64 }
struct CGSize { width: f64, height: f64 }
struct CGRect { origin: CGPoint, size: CGSize }

extern "C" fn CGRectInset(r: CGRect, dx: f64, dy: f64) -> CGRect with { Ffi }

test "inset a rectangle" {
  provide { Ffi } {
    let r = CGRect {
      origin: CGPoint { x: 0.0, y: 0.0 },
      size: CGSize { width: 100.0, height: 60.0 },
    }
    let small = CGRectInset(r, 10.0, 5.0)
    check small.origin.x == 10.0
    check small.size.width == 80.0
  }
}
```

For a larger example, read [canary_desktop_webview.fl](../examples/canary_desktop_webview.fl). It makes a macOS web view from Flint.

### Give C a function to call

Write `extern "C"` before a Flint function, and give it a body. You can then pass its name to C.

```flint title="sort.fl"
extern "C" fn qsort(
  base: u64, count: usize, size: usize,
  compare: extern "C" fn(u64, u64) -> i32
) with { Ffi }

extern "C" fn ascending(a: u64, b: u64) -> i32 with { Ffi } {
  cmp_ord(Ffi.read_i64(a), Ffi.read_i64(b))
}

test "sort with the C library" {
  provide { Alloc, Ffi } {
    let mut xs = Buf<i64>::new()
    defer { xs.free() }
    xs.push(42)
    xs.push(-17)
    xs.push(7)
    qsort(Ffi.buf_ptr(xs), xs.len, 8, ascending)
    check xs.len == 3 && xs[0] == -17 && xs[2] == 42
  }
}
```

### Pointers

A C pointer is a `u64` in Flint.

| Operation | Result |
|---|---|
| `Ffi.buf_ptr(b)`, `Ffi.slice_ptr(s)` | The address of the first element. |
| `Ffi.fn_ptr(f)` | The address of a function. |
| `Ffi.read_i64(p)`, `Ffi.read_u8(p)` | The value at an address. |

Do not keep the address of a buffer after a `push`, because the buffer can move.

The compiler cannot examine C code. Make sure that the declaration agrees with the C function.
