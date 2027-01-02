# Known limits

This page is for Flint 0.1. Examine it before you select Flint for a project.

## Not in the language

| Feature | Use this instead |
|---|---|
| Closures | An enum and a `match`, or a function with more parameters. |
| Function values without `Ffi` | A call through a function value needs the `Ffi` effect. |
| Traits, interfaces and limits on type parameters | [Generic functions](LANGUAGE.md#generic-functions-and-types). The compiler examines each type that you use. |
| Tuples as values or results | A struct. A `match` can take two or three values. |
| `match` on text, bytes or ranges | A guard, or `if` and `else if`. |
| `let ... else` | `if let ... else` |
| A pointer to an element | An index. Refer to [Memory](MEMORY.md#graphs). |

## Targets

| Target | Status |
|---|---|
| macOS on ARM64 | Supported. |
| Linux on x86-64 | Supported. |
| Linux on ARM64 | Supported, for programs. `--emit` can only be `exe` or `header`. |
| WebAssembly | Supported. It has no files and no threads. |
| Windows on x86-64 | Supported, for programs. Refer to [Windows](#windows). |
| Windows on ARM64, macOS on Intel | Not supported. |

## Windows

- The compiler makes programs, but no libraries: `--emit` can only be `exe` or `header`.
- A program has no icon, version or manifest. A program that needs one must add it with another tool.
- `@http_server` and functions that C calls with SIMD values do not compile.
- Each C function outside of the C library needs the name of its DLL. Refer to [Link a library](BINDINGS.md#link-a-library).
- An error in `std/fs.fl`, `std/io.fl`, `std/env.fl` and `std/process.fl` is the number from `GetLastError`, and not an `errno` number. 2 means on all systems that the file does not exist.
- Text that a person types in a console must be ASCII. Text from a file or a pipe has no such limit.
- A name on the disk that is not correct UTF-16 cannot be opened.
- `pread` moves the position of the file for a moment. Do not use one `File` in two threads.
- `kill` and `kill_signal` stop a program immediately. A program cannot receive a signal.
- `tcp_bind_any` does not let a second program use the same port.

## Build

- Generic types can be 64 levels deep. For example, `P<P<u64>>` has two levels. If a generic function makes a deeper type each time it calls itself, the compiler gives [F201](ERRORS.md#f201-type).

## Library

- The HTTP client does not use TLS. `std/tls.fl` has a TLS client, but no TLS server.
- TLS needs OpenSSL 3 on the computer.
- There is no HTTP/2.
- The compiler does not find each data race in `spawn`. Refer to [Threads](THREADS.md#what-the-compiler-examines).
- The compiler does not examine locks. Refer to [Threads](THREADS.md#mutexes).
- The decompressors have no limit for the size of the result.

## Proofs

- The prover works with integers. It cannot prove facts about `f32` and `f64`.
- A proof cannot use `swap`, `size_of`, text (`str`), `?` or `defer`. Refer to [What you cannot use in a proof](VERIFICATION.md#what-you-cannot-use-in-a-proof).
- The second program that examines a proof cannot make the question for some correct functions. Then it stops with an error.
- A large proof takes time. [The largest proofs](VERIFIED.md#the-time-for-a-proof) in this repository take approximately 4 seconds on an M3 Ultra. The compiler keeps the result in a cache.
