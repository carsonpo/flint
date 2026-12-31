# What is proven

A test examines some inputs. A proof is about all inputs. This section shows the Flint code that has proofs, and tells you what the proofs do not cover.

There are 270 theorems and 461 functions with proofs. Each page has tables that tell you what they mean.

| Code | The primary result | Theorems | Functions |
|---|---|---:|---:|
| [Safetensors and GGUF](VERIFIED_WEIGHTS.md) | In an accepted file, each tensor is in the file and no two tensors share a byte. The positions and shapes are the exact numbers in the file. | 10 | 54 |
| [SIMD text functions](VERIFIED_SIMD.md) | The fast code gives the same result as a simple loop, for all vector widths. | 37 | 27 |
| [KV-cache blocks](VERIFIED_KV.md) | For any number of users and any sequence of operations, no user gets a private block of a different user. | 16 | 61 |
| [eBPF programs](VERIFIED_EBPF.md) | An accepted program runs to its end, and each load and store is in the packet. | 27 | 111 |
| [Tokenizer check](VERIFIED_TOKENIZER.md) | If the check accepts the tokens, they decode to exactly the same text. | 8 | 11 |
| [Speculative decoding](VERIFIED_SPECDEC.md) | The tokens are the same as without the draft model, and the number of rounds is the real number. | 15 | 38 |
| [Ring all-reduce](VERIFIED_RING.md) | All GPUs send at the same time, and each one gets the sum of all the inputs. | 134 | 114 |
| [Proof checker arithmetic](VERIFIED_CHECKER.md) | If a list of conditions has a solution, the check never accepts a proof that it has none. | 16 | 33 |
| [Search, varints and UTF-8](VERIFIED_BASICS.md) | A binary search finds the value, or the value is not there. | 7 | 8 |

Each result has limits, for example a maximum number of users. The page of each result shows them.

The first one is a package that you can use from Flint and Python. It opens a Safetensors file 1.6 to 2.9 times as fast as the official Rust crate. For the SIMD text functions, most Rust libraries are faster. The others are source files in `examples/`. They have the algorithm, but not a complete product.

The Flint compiler does the proofs when it builds the program. It does not use an external solver. If a proof fails, there is no program.

## Files from the internet

A model file comes from a person that you do not know. The file tells the program where each tensor is. If the program believes a wrong position, it can read memory that is not its own.

<!-- figure: layout -->

[Read about the file checks](VERIFIED_WEIGHTS.md).

## The time for a proof

<!-- figure: proof-time -->

The compiler keeps the result of a proof. If you do not change a function, the next build does not prove it again.

## Do the proofs find errors?

A proof with a weak condition can pass and tell you nothing. To examine this, we made 3,890 versions of the proven code. Each version has one change: a different operator, number or condition. Then we ran the proofs again.

<!-- figure: mutants -->

The compiler rejected 3,376 versions and accepted 514. We examined the accepted versions. An accepted version is one of these:

- **It gives the same result.** For example, it does not use a fast path, or it does not do a test that a different line does again.
- **It is stricter.** It refuses good input. A usual test can find this type of error.
- **It changes something that the proof does not cover.** For example, in the KV-cache list, it does a different operation from the one in the list. The state of the cache stays correct. The page of each library tells you about these limits.

For eBPF, we ran the 178 accepted versions with 150,000 random programs each. No version accepted a program that breaks the rules.

## Can you trust the prover?

The prover is approximately 34,000 lines of Rust. It is tested, but it is not proven. If it has an error, it can accept a false statement.

This occurred. We gave the prover small programs with false statements, and it accepted some of them. For example, it accepted that `a + 1` is always larger than `a` for a `u8`, but 255 + 1 gives 0. Other programs used one name for two functions, so the proof was about one function and the program used the other. We corrected all the errors that we found and did all the proofs again. Many of the false programs are now tests in [`tests/fv_gaps`](../tests/fv_gaps).

For this reason, there is a second program. The compiler can write each step of a proof to a file. `flint check-proof` starts a program that reads the steps and does each one again. It is approximately 22,000 lines, and it uses no code from the compiler and no other libraries.

```bash
flint explain --proof --emit-proof-trace kv.json examples/verified_paged_kv.fl
flint check-proof kv.json --source examples/verified_paged_kv.fl
```

The checker confirms two different things:

- **The steps.** It does all the steps again, for all proofs.
- **The question.** The steps can be correct for the wrong question. The checker reads your source and makes the question itself.

It does the two for each of the 270 theorems and 461 functions. It also confirms that each function ends, and that each function that it calls has a proof (`--strict-termination`).

<!-- figure: checker -->

We also tried to deceive the two programs. We gave them 24,000 random statements about integers, and compared each answer with the correct one. The prover accepted no false statement. Then we changed 5,000 correct proof files. The checker accepted none of the changed proofs.

The two programs can have the same error. We found and corrected two:

- **Negative numbers.** The rule for the division of negative numbers was incorrect.
- **Different integer types.** The rules did not agree with the compiled program when a function mixed integer types, or put a value in a smaller type. A false statement could pass. Now the compiler and the two programs use the same rules. We compared proofs with programs for more than 10,000 generated functions and constants. No proof contradicted its program. All the proofs on this site passed again.

For this reason, we also wrote the [primary arithmetic of the checker](VERIFIED_CHECKER.md) in Flint and proved it.

## What the proofs do not cover

- **The compiler.** The proofs are about the source code. The parts that examine types and memory, and the part that makes machine code, have tests.
- **The processor.** The SIMD proofs use 11 rules that tell what each vector instruction does. The rules are [proven from the arithmetic of bytes](VERIFIED_SIMD.md#the-vector-instructions). That the processor obeys them is only tested, on ARM64, x86-64 and WebAssembly.
- **The conditions.** A person writes each condition. If the condition is not the one that you need, the proof does not help. For this reason, each page has a table and a list of limits.
- **All of a parser.** For model files, the positions, shapes and types are proven from the bytes. The names and the metadata have tests.
- **The meaning of the data.** A proven loader does not know if the weights in a model are good.

## Do the proofs on your computer

```bash
flint explain --proof packages/verified_weights/proofs.fl
flint explain --proof packages/safetensors/safetensors.fl
flint explain --proof examples/verified_simd_kernels.fl
flint explain --proof examples/verified_simd_rules.fl
flint explain --proof examples/verified_paged_kv.fl
flint explain --proof examples/verified_ebpf_verifier.fl
flint explain --proof examples/verified_bpe_tokenizer.fl
flint explain --proof examples/verified_speculative_decoding.fl
flint explain --proof examples/verified_ring_allreduce.fl
flint explain --proof examples/verified_checker_arith.fl
flint explain --proof examples/verified_binary_search_varint.fl
python3 benchmarks/verified/checks/mutate.py examples/verified_simd_kernels.fl
```

To write a proof, read [Proofs](VERIFICATION.md).
