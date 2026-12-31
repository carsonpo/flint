# Bounds checks

Flint does not add hidden bounds checks. For each index, the compiler must prove that the index is in range. If it cannot, the program does not compile.

<!-- figure: bounds -->

## Patterns that the compiler can prove

### Loop over the length

```flint
fn sum(xs: Slice<u8>) -> u64 {
  let mut total: u64 = 0
  for i in 0..xs.len {
    total = total + xs[i]
  }
  total
}
```

### Test the index or expression first

The test is in your source, so you can see its cost. Early-return guards narrow the fallthrough path, and compound index expressions work directly without binding a temporary variable:

```flint
fn get_or_zero(xs: Slice<u8>, i: usize) -> u8 {
  if i >= xs.len { return 0 }
  xs[i]
}

fn get_offset(xs: Slice<u8>, base: usize, off: usize) -> u8 {
  if base + off < xs.len { return xs[base + off] }
  0
}
```

### Test and index in one condition

```flint
fn find_zero(xs: Slice<u8>) -> usize {
  let mut i: usize = 0
  while i < xs.len && xs[i] != 0 {
    i = i + 1
  }
  i
}
```

### Mask the index

`i & (len - 1)` is always less than `len`, if `len` is not zero.

```flint
fn slot(table: Slice<u64>, hash: usize) -> u64 {
  if table.len == 0 { return 0 }
  table[hash & (table.len - 1)]
}
```

### Put the range in the type

The caller must prove the range. The function has no check.

```flint
fn lookup(i: usize in 0..16) -> u8 {
  let table: [16]u8 = [7; 16]
  table[i]
}
```

### Step through blocks

Start `i` at zero. Compare the end of the block with the length.

```flint
fn sum_words(xs: Slice<u8>) -> u64 {
  let mut total: u64 = 0
  let mut i: usize = 0
  while i + 8 <= xs.len {
    total = total + xs.load_u64_le(i)
    i = i + 8
  }
  total
}
```

### Use two slices in one loop

Compare the index with each length. A shared minimum is not sufficient, because the compiler does not connect it to both lengths.

```flint
fn dot(a: Slice<f32>, b: Slice<f32>) -> f32 {
  let mut sum: f32 = 0.0
  let mut i: usize = 0
  while i < a.len && i < b.len {
    sum = fma(a[i], b[i], sum)
    i = i + 1
  }
  sum
}
```

## Patterns that fail

| Source | Why it fails | Correction |
|---|---|---|
| `xs[i]` with no test | `i` can have any value. | Add `if i < xs.len` or `if i >= xs.len { return 0 }`. |
| `let n = min(a.len, b.len)`, then `while i + 4 <= n` | The compiler does not connect `n` to `a.len`. | Compare `i + 4` with each length. |
| `if i + 8 <= xs.len` for an unknown `i` | `i + 8` can wrap to a small number. | Start `i` at zero, or also test `i <= xs.len`. |
| `if a + b + 4 <= xs.len` with two `u32` values | `a + b` can wrap at 32 bits. | First test that `a` and `b` are small, or change them to `usize`. |
| `xs[i % n]` with a signed `i` | `i % n` can be negative. | Use an unsigned type. |
| `xs[0..i]` after a loop that does not test `xs.len` | `i` can be more than `xs.len`. | Use `while i < xs.len`, or `xs[0..min(i, xs.len)]`. |

### The start of a range

The compiler proves that the end of `xs[a..b]` is not more than `xs.len`. If `a` can be more than `b`, the program examines this when it runs. If `a` is more than `b`, the program stops.

## See the result

`--assumptions` counts each type of access in a file:

```bash
flint explain --assumptions dot.fl
```

```text
Assumptions audit for `dot.fl`:
  Statically eliminated bounds: 4
  Runtime-guarded safe accesses: 0
  `provide { Unsafe }` blocks:   0
  `@trusted` functions:          0
  Disjoint parallel spawns:      0
```

- **Statically eliminated**: the compiler proved the index from the loop or the type.
- **Runtime-guarded**: a test in your source makes the index safe.
- **`provide { Unsafe }`**: you turned off the checks for a block.

`flint explain --bounds file.fl` gives the line of each guarded access.
