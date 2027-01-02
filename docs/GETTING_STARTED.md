# Get started

Download or build the compiler, then write, test and run a program.

## Download the compiler

Each [release](https://github.com/carsonpo/flint/releases) has one file for macOS on Apple silicon and one for Linux on x86-64. The two files can appear some minutes apart:

```bash
version=v0.1.1
system=macos-arm64  # or linux-x86_64
curl -fLO "https://github.com/carsonpo/flint/releases/download/$version/flint-$version-$system.tar.gz"
tar xzf "flint-$version-$system.tar.gz"
export PATH="$PWD/flint-$version-$system:$PATH"
flint --version
```

The directory contains `flint`, `flint-check-proof` and the standard library. Keep them together: `flint` finds the library next to itself. `SHA256SUMS` in the release has the checksum of each file. In a script that runs again and again, use one version and compare its checksum.

The Linux version needs glibc 2.31 or later. There is no compiler for Windows, but the compiler [makes programs for Windows](CLI.md#windows).

## Build the compiler

You need Git and Rust 1.89 or later. The compiler has no external crates. After the clone, the build does not use the network.

```bash
git clone https://github.com/carsonpo/flint.git
cd flint
cargo build --release
export PATH="$PWD/target/release:$PATH"
flint --help
```

Keep the `flint` binary in the repository. It finds the standard library in the `std/` directory there. If you move the binary, set `FLINT_STD` to the path of `std/`.

## Write a program

Save this text as `squares.fl`:

```flint title="squares.fl"
fn sum_squares(n: u64) -> u64 {
  let mut total: u64 = 0
  for i in 0..n {
    total = total + i * i
  }
  total
}

fn main() with { Fs } {
  Fs.print_u64(sum_squares(1000))
}

test "sum of the first five squares" {
  check sum_squares(5) == 30
}
```

The last expression in a function is its result. `with { Fs }` tells the compiler that `main` can use files and standard output. A function without `with` has no side effects.

## Test and run it

```bash
flint test squares.fl
flint build squares.fl -o squares
./squares
```

The program prints `332833500`.

`flint test` runs each `test` block. `flint build` writes a native executable. On macOS, the executable is already signed.

To set the layout of your code, run [`flint fmt`](CLI.md#fmt). Your [editor](EDITORS.md#format-the-code) can also do this.

## Read an error

The compiler stops if it cannot prove that an index is safe:

```flint error=F301
fn at(xs: Slice<u8>, i: usize) -> u8 {
  xs[i]
}
```

```text
error[F301]: Tier-1 bounds proof failed: cannot prove `i < xs.len`
 2 |   xs[i]
   |   ^^^^^ access requires `i < xs.len`
   = help: guard with `if i < xs.len { ... }` or `for i in 0..xs.len { ... }`
```

Do what the `help` line tells you:

```flint
fn at(xs: Slice<u8>, i: usize) -> u8 {
  if i < xs.len { return xs[i] }
  0
}
```

[Error codes](ERRORS.md) gives a cause and a correction for each code.

## Read a file

`Args.file_path()` returns the first argument of the program. `Fs.mmap` maps the file into memory.

```flint title="lines.fl"
fn count(xs: Slice<u8>, needle: u8) -> u64 {
  let mut n: u64 = 0
  for i in 0..xs.len {
    if xs[i] == needle { n = n + 1 }
  }
  n
}

fn main() with { Fs, Env } {
  let data = Fs.mmap(Args.file_path())
  Fs.print_u64(count(data, b'\n'))
}
```

```bash
flint build lines.fl -o lines
./lines README.md
```

## Next

- To read a program with 2,000 lines, open [canary_compiler_frontend.fl](../examples/canary_compiler_frontend.fl). It compiles a small language to JavaScript.
- To print text and read files, read [Files and processes](FILES.md).
- To learn the syntax, read [Language](LANGUAGE.md).
- To call Flint from Python, read [Python](PYTHON.md).
- To call Flint from JavaScript, read [JavaScript](JS.md).
