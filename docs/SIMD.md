# SIMD

Write one kernel. The compiler sets the vector width for the target.

<!-- figure: lanes -->

## A portable kernel

`f32xN::lanes()` is a constant for each target. The first loop uses full vectors. The second loop does the elements that remain.

```flint title="dot.fl"
@export
fn dot(a: Slice<f32>, b: Slice<f32>) -> f32 {
  let lanes = f32xN::lanes()
  let mut acc = f32xN::splat(0.0)
  let mut i: usize = 0
  while i + lanes <= a.len && i + lanes <= b.len {
    acc = acc.fma(f32xN::load(a, i), f32xN::load(b, i))
    i = i + lanes
  }
  let mut sum = acc.hsum()
  while i < a.len && i < b.len {
    sum = fma(a[i], b[i], sum)
    i = i + 1
  }
  sum
}

test "dot product" {
  provide { Alloc } {
    let mut a = BufF32::zeros(9)
    defer { a.free() }
    a.fill(2.0)
    check dot(a.as_slice(), a.as_slice()) == 36.0
  }
}
```

## Set the width

| Target | Flag | `u8xN` | `f32xN` | `f64xN` |
|---|---|---:|---:|---:|
| ARM64 (NEON) | none | 16 | 4 | 2 |
| WebAssembly (SIMD128) | none | 16 | 4 | 2 |
| x86-64 (SSE2) | `--simd sse2` | 16 | 4 | 2 |
| x86-64 (AVX2, FMA3) | `--simd avx2` | 32 | 8 | 4 |
| x86-64 (AVX-512) | `--simd avx512` | 64 | 16 | 8 |

`--simd auto` uses the widest vectors that the build computer has. Do not use it for a binary that must run on other computers.

## Vector operations

| Type | Operations |
|---|---|
| All | `splat(x)`, `load(slice, i)`, `store(buf, i)`, `lanes()`, `add`, `sub` |
| `u8xN` | `avg`, `or`, `count_eq(v)`, `eq_mask(v)`, `any_nonzero()` |
| `f32xN`, `f64xN` | `mul`, `div`, `min`, `max`, `fma(a, b)`, `hsum()` |

`acc.fma(a, b)` calculates `acc + a * b` and rounds one time. On WebAssembly it rounds two times. `hsum()` adds all lanes.

You can also use a type with a fixed width, such as `u8x16` or `f32x8`. A fixed-width type must be available on the target.

### Move bytes in a vector

These operations are for `u8x16`. They are useful in parsers and decoders.

| Operation | Result |
|---|---|
| `v.swizzle(idx)` | Selects bytes from `v`. Each byte of `idx` is a position in `v`. |
| `v.alignr(prev, n)` | Joins `prev` and `v`, then takes 16 bytes. `n` must be a constant. |

```flint
fn reorder(src: Slice<u8>, order: Slice<u8>, inout out: Buf<u8>) {
  if src.len >= 16 && order.len >= 16 && out.len >= 16 {
    let v = u8x16::load(src, 0)
    v.swizzle(u8x16::load(order, 0)).store(out, 0)
  }
}

test "reverse 16 bytes" {
  provide { Alloc } {
    let mut order = Buf<u8>::new()
    defer { order.free() }
    for i in 0..16 { order.push((15 - i) as u8) }
    let mut out = Buf<u8>::zeros(16)
    defer { out.free() }
    reorder("0123456789abcdef", order.as_slice(), inout out)
    if out.len > 0 { check out[0] == b'f' }
  }
}
```

`i16x8` has eight signed 16-bit lanes. It has `splat`, `load`, `store`, `add`, `sub`, `mul` and `shr_s`. `pack_u8_sat` changes two `i16x8` vectors into one `u8x16`, and limits each lane to 0..255.

## Count bytes

```flint
@export
fn count_byte(xs: Slice<u8>, needle: u8) -> usize {
  let v = u8xN::splat(needle)
  let lanes = u8xN::lanes()
  let mut n: usize = 0
  let mut i: usize = 0
  while i + lanes <= xs.len {
    n = n + u8xN::load(xs, i).count_eq(v)
    i = i + lanes
  }
  while i < xs.len {
    if xs[i] == needle { n = n + 1 }
    i = i + 1
  }
  n
}

test "count" {
  check count_byte("banana", b'a') == 3
}
```

## Test the CPU

`Target.*` is known at compile time, so the compiler removes the branches that cannot run. `Cpu.*` asks the CPU at run time. On ARM64 and WebAssembly, `Cpu.*` is always `false`.

```flint
fn vector_bits() -> u64 {
  if Target.is_x86_64() && Cpu.has_avx512() { return 512 }
  if Target.is_x86_64() && Cpu.has_avx2() { return 256 }
  128
}
```
