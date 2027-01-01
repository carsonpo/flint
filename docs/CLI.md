# Commands

Most commands take one `.fl` file. The compiler finds the other files from `use`. `flint fmt` can take many files and directories.

| Command | Result |
|---|---|
| [`flint check`](#check) | Find errors. Do not write a program. |
| [`flint build`](#build) | Write a program, a library or a module. |
| [`flint test`](#test) | Run the `test` blocks. |
| [`flint fmt`](#fmt) | Set the layout of the source code. |
| [`flint profile`](#profile) | Find the functions that use the most time. |
| [`flint explain`](#explain) | Show what the compiler knows. |
| [`flint lsp`](EDITORS.md) | Start the language server. |

The exit code is 0 if the command is successful, and 1 if it is not. Pass `--help` or `-h` to any subcommand (`flint test --help`, `flint build --help`, etc.) for usage and flags. `flint --version` prints the version.

Diagnostics across multi-file projects (`use`, `pkg:*`) report the exact imported file path, line, column, and source snippet where the error occurred.

## check

```bash
flint check file.fl
```

This finds errors in syntax, types, memory, effects, bounds and proofs.

## build

```bash
flint build file.fl -o program
```

`--emit` sets the type of output:

| `--emit` | Output | Guide |
|---|---|---|
| `exe` (default) | An executable. The file must have a `main` function. | [Get started](GETTING_STARTED.md) |
| `py` | A Python module and a native library. | [Python](PYTHON.md) |
| `js` | A WebAssembly module, JavaScript and types. | [JavaScript](JS.md) |
| `staticlib` | A static library, `.a`. | [C and Rust](BINDINGS.md) |
| `cdylib` | A shared library, `.dylib` or `.so`. | [C and Rust](BINDINGS.md) |
| `header` | A C header, `.h`. | [C and Rust](BINDINGS.md) |
| `obj` | An object file, `.o`. | |

| Flag | Result |
|---|---|
| `-o <path>` | Set the output file. |
| `--target arm64` | Build for macOS on Apple silicon. |
| `--target x86_64-linux` | Build for Linux on x86-64. |
| `--target arm64-linux` | Build a program for Linux on ARM64. |
| `--target x86_64-windows`, `windows` | Build for [Windows](#windows) on x86-64. |
| `--gui` | Make a Windows program that opens no console. |
| `--target wasm32` | Build for WebAssembly. |
| `--simd sse2`, `avx2`, `avx512`, `auto` | Set the [vector width](SIMD.md#set-the-width) on x86-64. |
| `--no-glue` | Write only the `.wasm` file. |
| `--stack-size <bytes>` | Set the [stack size](JS.md#set-the-stack-size) of a WebAssembly module. The default is 65536. |
| `-O0`, `-O1` | Turn the optimizer off or on. The default is `-O1`. |
| `-Os`, `-Oz` | Make a [smaller WebAssembly file](JS.md#make-the-file-smaller). |
| `--timings` | Print the time of each phase. |

If you do not set `--target`, the compiler builds for your computer.

### Windows

```bash
flint build file.fl --target x86_64-windows -o program.exe
```

The compiler writes the `.exe` file itself, on each system, without a linker. The program runs on Windows 10 and later, and needs only the libraries that are part of Windows. `--emit` can only be `exe` or `header`.

A program has a console if you do not use `--gui`. With `--gui`, Windows starts it without one, and its output goes nowhere unless the other program gives it a pipe.

### The cache

`flint build` keeps its work in `.flint/`. The next build for ARM64 compiles only the file that changed, if these conditions are true:

- You changed only one file, and other files import it with `as`.
- You changed only the body of a function.

If not, Flint does a full build. [Benchmarks](BENCHMARKS.md#a-large-program) gives the times.

## test

```bash
flint test file.fl --target wasm32
flint test file.fl --filter parse --jobs 4
flint test file.fl --list
```

`flint test` takes `--target`, `--simd`, `--cfg`, `--error-format`, and these test flags:

| Flag | Result |
|---|---|
| `--filter <text>`, `-f <text>` | Run only tests whose name contains `<text>`. Repeat this flag to match more than one pattern. |
| `--jobs <N>`, `-j <N>` | Run up to `N` tests at the same time in separate processes, with ordered, non-interleaved output. |
| `--list` | Print the names of matching tests without compiling or running them. |

### Linux programs on other systems

On Linux, `flint test` starts each test directly if the target has the processor of the computer. If not, it starts a Docker container with the image `debian:bookworm-slim` for each test.

### Windows programs on other systems

On Windows, `flint test --target x86_64-windows` starts each test directly. On other systems, one of these programs must do it:

- `FLINT_WINDOWS_RUNNER` is a command. Flint adds the program and the number of the test to it. For example, with `FLINT_WINDOWS_RUNNER=wine`, Flint runs `wine test.exe 0`.
- If there is no such command, Flint starts one Docker container for all tests. `FLINT_WINE_IMAGE` is the name of the image, and `flint-wine-test` is the default.

This makes the image:

```dockerfile
FROM --platform=linux/amd64 debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends wine64 wine ca-certificates
ENV WINEDEBUG=-all WINEPREFIX=/wp
RUN (wineboot -i || true) && (wineserver -w || true)
```

On Apple silicon, the emulator sometimes stops a program before it starts, with the text `x86_avx_state_ptr`. Flint then starts that test again.

## fmt

```bash
flint fmt
```

This writes all `.fl` files in the current directory, and in the directories below it, in the standard layout. To select files or directories, add their paths:

```bash
flint fmt src/ main.fl
```

- `--check` prints the name of each file that is not in the standard layout. It does not change files. The exit code is 1 if there is such a file.
- `--diff` prints the changes. It does not change files. Add `--check` to get exit code 1 if there are changes.
- `--stdin` reads source code from standard input, and writes the result to standard output.

If a file has a syntax error, `flint fmt` prints the error, does not change that file, and continues with the other files. Then the exit code is 1.

`flint fmt` does not read the directories `.git`, `target`, `.flint` and `node_modules`.

### The standard layout

There are no options for the layout. For example, `flint fmt` changes this:

```text
@export fn   sum(xs:Slice<u64>)->u64{
    let mut total:u64=0 // the result
    for i in 0..xs.len {
        total=total+xs[i]
    }


    total
}
```

to this:

```flint
@export
fn sum(xs: Slice<u64>) -> u64 {
  let mut total: u64 = 0  // the result
  for i in 0..xs.len {
    total = total + xs[i]
  }

  total
}
```

- Each level of indentation is 2 spaces.
- Each attribute, such as `@export`, is on its own line.
- `requires`, `ensures`, `invariant` and `decreases` are each on their own line.
- There is a maximum of one empty line between two lines of code.
- All comments stay in the file.

`flint fmt` does not divide long lines and does not join short lines.

### Use it in CI

```bash
flint fmt --check
```

This step fails if a file is not in the standard layout.

## profile

```bash
flint profile --svg flame.svg file.fl -- input.txt
```

Refer to [Find slow code](TOOLING.md).

## explain

| Command | Output |
|---|---|
| `flint explain F301` | The meaning of an error code. |
| `flint explain --api simd` | A summary of the built-in operations. Topics: `ops`, `buf`, `slice`, `simd`, `bounds`, `perf`, `all`. |
| `flint explain --perf file.fl [fn]` | Registers, spills and instructions for each loop. |
| `flint explain --asm --fn name file.fl` | The machine code of one function. |
| `flint explain --assumptions file.fl` | The number of proven, guarded and unsafe accesses. |
| `flint explain --bounds file.fl [fn]` | The line of each guarded access. |
| `flint explain --proof file.fl` | The result and the time of each proof. |
| `flint explain --proof --fn name file.fl` | The same for one function or theorem. Refer to [Work on one proof](VERIFICATION.md#work-on-one-proof). |
| `flint explain --proof --emit-proof-trace out.json file.fl` | A file with each step of the proofs. |
| `flint check-proof out.json --source file.fl` | Does the steps again with a [second program](VERIFIED.md#can-you-trust-the-prover). |
| `flint check-proof out.json --source file.fl --allow-sorry` | The same for proofs that are not finished. It lists each `sorry`. |

## Common flags

| Flag | Result |
|---|---|
| `--cfg <name>` | Set a flag for `@cfg(name)`. |
| `--strict-termination` | Reject a proven function that calls a function without a proof. For `check`, `build`, `explain --proof` and `check-proof`. |
| `--no-cache` | Ignore the cache in `.flint/`. `test` does not take this flag, and it uses the cache only for proofs. |
| `--json` | Print errors as one JSON array (`check` only). |
| `--error-format=json` | Print one JSON object for each error. |

## Environment

`FLINT_STD` sets the path of the standard library. Use it if `flint` cannot find `std/`.
