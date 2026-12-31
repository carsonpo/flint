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
| WebAssembly | Supported. It has no files and no threads. |
| Windows, Linux on ARM64, macOS on Intel | Not supported. |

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
- A proof cannot use text (`str`), `?`, `defer` or array literals. Refer to [What you cannot use in a proof](VERIFICATION.md#what-you-cannot-use-in-a-proof).
- The second program that examines a proof cannot make the question for some correct functions. Then it stops with an error.
- A large proof takes time. [The largest proofs](VERIFIED.md#the-time-for-a-proof) in this repository take approximately 4 seconds on an M3 Ultra. The compiler keeps the result in a cache.
