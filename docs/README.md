# Flint

Flint is a systems language. It compiles to ARM64, x86-64 and WebAssembly machine code. A small program builds in about 4 milliseconds. If you change one function in a program with 100,000 lines, it builds again in 40 milliseconds.

The compiler finds memory errors before the program runs. Flint has no garbage collector and no lifetime annotations. The compiler does not use LLVM, a C compiler or an external linker.

Flint is version 0.1. Read [Known limits](LIMITS.md) before you start a project.

## Start

- [Get started](GETTING_STARTED.md): build the compiler, then write, test and run a program.
- [Language](LANGUAGE.md): syntax, types, generics, enums, modules, effects and tests.
- [Memory](MEMORY.md): who owns a value, who can change it, and when it is released.
- [Option and Result](RESULTS.md): how a function tells its caller that it failed.
- [Text](TEXT.md): make, print, examine and read text.
- [Bounds checks](BOUNDS.md): how to write an index that the compiler can prove.
- [SIMD](SIMD.md): one kernel for all vector widths.
- [Threads](THREADS.md): parallel loops, atomics, channels and mutexes.

## Library

- [Collections](COLLECTIONS.md): maps, sets, queues, heaps, ordered trees and sort.
- [Files and processes](FILES.md): files, paths, arguments, standard input and other programs.
- [JSON](JSON.md): read and write JSON.
- [Network](NETWORK.md): HTTP, WebSocket, TLS and TCP.
- [More modules](STDLIB.md): compression, images, math, hashes, and a list of all modules.

## Call Flint from

- [Python](PYTHON.md): build a module that reads NumPy arrays without a copy.
- [JavaScript](JS.md): build a WebAssembly module for Node.js, Bun and browsers.
- [C and Rust](BINDINGS.md): build a library and a C header, or call C from Flint.

## Tools

- [Find slow code](TOOLING.md): flame graphs, register pressure, machine code and safety audits.
- [Proofs](VERIFICATION.md): state what a function must do, and let the compiler prove it.
- [Editors](EDITORS.md): set up VS Code, Cursor, Neovim or Zed, and format the code.

## Proven code

- [What is proven](VERIFIED.md): the libraries that have proofs, how fast they are, and what the proofs do not cover.
- [Safetensors and GGUF](VERIFIED_WEIGHTS.md): open model files, with a proof of the file layout checks.
- [SIMD text functions](VERIFIED_SIMD.md): find bytes and examine UTF-8, with one proof for all vector widths.
- [KV-cache blocks](VERIFIED_KV.md): share, copy and release the blocks of a model server, with a proof for any number of users.
- [eBPF programs](VERIFIED_EBPF.md): accept a small program only if its memory use is safe, then run it.
- [Tokenizer check](VERIFIED_TOKENIZER.md): make sure that the tokens decode to exactly the same text.
- [Speculative decoding](VERIFIED_SPECDEC.md): use a small model for a draft, and get the same tokens as without it.
- [Ring all-reduce](VERIFIED_RING.md): add the numbers of many GPUs, with each GPU counted one time.
- [Proof checker arithmetic](VERIFIED_CHECKER.md): examine a proof that some conditions cannot all be true.
- [Search, varints and UTF-8](VERIFIED_BASICS.md): short proofs of small functions. Start here to learn.

## Reference

- [Commands](CLI.md): each `flint` command and each flag.
- [Error codes](ERRORS.md): the cause of each error, and how to correct it.
- [Benchmarks](BENCHMARKS.md): build time and run time against C, Rust and Blood.
- [Known limits](LIMITS.md): what Flint 0.1 cannot do.
