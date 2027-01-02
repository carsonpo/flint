# Python

`flint build --emit py` writes a Python module and a native library. You do not need `Python.h`, `setup.py` or a C compiler.

## Make a module

Save the [`dot` kernel](SIMD.md#a-portable-kernel) as `dot.fl`. Then build it:

```bash
flint build --emit py dot.fl -o dot.py
```

The command writes two files. Keep them in the same directory.

| File | Contents |
|---|---|
| `dot.py` | The Python functions, with type hints. |
| `_dot.dylib` or `_dot.so` | The machine code, for macOS or Linux. |

Call the function:

```python
import numpy as np
import dot

a = np.ones(1_000_000, dtype=np.float32)
b = np.full(1_000_000, 2.5, dtype=np.float32)
print(dot.dot(a, b))  # 2500000.0
```

NumPy is optional. The module reads the array memory directly and does not copy it.

## Return a struct

A plain struct becomes a Python class with the same fields. A field that is an array takes a list or a tuple.

```flint title="stats.fl"
struct Stats { len: usize, sum: f32, peak: f32 }

@export
fn stats(xs: Slice<f32>) -> Stats {
  let mut sum: f32 = 0.0
  let mut peak: f32 = 0.0
  for i in 0..xs.len {
    sum = sum + xs[i]
    peak = max(peak, abs(xs[i]))
  }
  Stats { len: xs.len, sum: sum, peak: peak }
}
```

```python
import array, stats

s = stats.stats(array.array("f", [1.0, -4.0, 2.0]))
print(s.len, s.sum, s.peak)  # 3 -1.0 4.0
```

## Keep state

A `linear struct` becomes an object that you use in a `with` block. Export a function that makes it, and a function that takes it with `move`. Python calls the `move` function when the block ends.

```flint title="hist.fl"
linear struct Hist { bins: Buf<u64> }

@export
fn hist_new() -> Hist with { Alloc } {
  Hist { bins: BufU64::zeros(256) }
}

@export
fn hist_add(inout h: Hist, data: Slice<u8>) {
  for i in 0..data.len {
    let b = data[i] as usize
    if b < h.bins.len { h.bins[b] = h.bins[b] + 1 }
  }
}

@export
fn hist_get(h: Hist, b: usize) -> u64 {
  if b < h.bins.len { return h.bins[b] }
  0
}

@export
fn hist_free(move h: Hist) with { Alloc } {
  h.bins.free()
  consume(move h)
}
```

```python
import hist

with hist.hist_new() as h:
    hist.hist_add(h, b"banana")
    print(hist.hist_get(h, ord("a")))  # 3
```

If you use `h` after the block, Python raises `ValueError`.

Export functions, not methods. The module does not include `@export` methods from an `impl` block.

## Types

| Flint | Python |
|---|---|
| Integers | `int` |
| `f32`, `f64` | `float` |
| `bool` | `bool` |
| `Slice<u8>` | `bytes`, `bytearray`, `memoryview`, `uint8` array |
| `Slice<f32>`, `Slice<f64>` | `float32` or `float64` array, `array.array` |
| `Slice<u32>`, `Slice<u64>` | `uint32` or `uint64` array, `array.array` |
| `struct` | A generated class |
| `linear struct` | An object with `close()` and `with` |

## Correct an error

| Error | Correction |
|---|---|
| `ValueError: array must be C-contiguous` | Pass `np.ascontiguousarray(a)`. |
| `ValueError: Flint precondition failed` | The call breaks a `requires` condition. The message shows the function and the condition. |
| `TypeError: incompatible array dtype` | Convert the array: `a.astype(np.float32)`. |
| `TypeError: a bytes-like object is required, not 'str'` | Pass `text.encode()`. |

## Build for Linux on a Mac

```bash
flint build --target x86_64-linux --simd avx2 --emit py dot.fl -o dot.py
```
