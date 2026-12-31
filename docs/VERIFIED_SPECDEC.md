# Speculative decoding

A large language model makes one token at a time, and each token is slow. With speculative decoding, a small model first makes a draft of some tokens. The large model then examines all of them in one operation, and keeps the draft up to the first error.

The large model must give the same text with the draft as without it. This module has a proof of that, for each draft, good or bad.

The source is [`examples/verified_speculative_decoding.fl`](../examples/verified_speculative_decoding.fl). It is a model of the algorithm. It does not run a real language model.

<!-- figure: spec-round -->

## What is proven

There are 15 theorems and 38 functions. "Usual decoding" makes one token at a time, and always takes the most probable token. A "round" is one operation of the large model.

### The result

| Theorem or function | What it means |
|---|---|
| `spec_equals_ar` | **The tokens are the same as with usual decoding.** This is true for each draft. |
| `spec_equals_ar`, number of rounds | **If each draft token is correct, the number of rounds is `n / (k + 1)`, rounded up.** `n` is the number of tokens, and `k` is the length of the draft. For each draft, there are no more rounds than tokens. |
| `spec_equals_ar`, record of the rounds | The code records each operation of the large model. The result is the number of records. Each record starts at the correct state and has the correct draft length, and each token of the text is in one round. |
| `spec_equals_ar_checked` | All of this, for code that has no proofs. It examines the input first. If the input is not correct, it returns 0. |

This is the primary condition:

```text
ensures forall i in 0..spec_out.len: spec_out[i] == ar_out[i]
```

The record of the rounds is important. Without it, a program can ignore the draft, calculate the same number of rounds, and pass. An earlier version had this problem. We made such a program, and the proof accepted it. With the record, the compiler rejects it.

### One round

| Theorem or function | What it means |
|---|---|
| `target_batch` and its parts | The large model examines the draft tokens, correct or not. It does not get the answer. Each operation adds one record. |
| `target_batch_matches_draft_rollout` | The states in the operation are those that the draft tokens give, one after the other. |
| `count_matching_prefix`, `accept_prefix` | The number of accepted tokens is as large as possible. Only an error in the draft or the end of the text stops it. |
| `emit_next` | After the accepted tokens, the large model adds one token of its own. |
| `spec_round`, `spec_round_emit` | One round keeps all earlier tokens and adds one token or more. |
| `spec_kv_rollback_len` | After a round, the KV cache keeps the correct number of positions. It removes only the rejected tokens. |
| `spec_decode`, `spec_decode_const_k`, `spec_decode_general` | The full loop, for a constant or a variable draft length. |

### Only one answer

| Theorem or function | What it means |
|---|---|
| `run_unique` | From one start state, there is only one correct sequence of tokens. |
| `batch_trace_unique`, `batch_pos_unique` | For one text and one draft, there is only one correct number of rounds, and only one place where each round starts. |
| `prove_trace_speedup`, `check_round_full` | The number of rounds comes from the records, not from a separate counter. |
| `ar_decode` | Usual decoding takes the token of the model at each step. |
| `verify_model`, `verify_draft_tokens`, `verify_k_sched` | The input checks accept only correct input, and all correct input. |

The other theorems and functions are induction steps and helper steps.

## The model in the proof

The proof uses two tables in place of a neural network. For each state, `arg` gives the most probable token. For each state and token, `next` gives the next state. The proof is for all tables with these limits:

| Quantity | Limit |
|---|---:|
| Tokens in the vocabulary | 1,000,000 |
| States | 1,000,000 |
| Tokens in the output | 1,000,000 |
| Tokens in the full draft | 1,000,000 |

One of the tests uses 100,277 tokens, which is the size of the GPT-4 vocabulary.

## Does the proof find errors?

We made versions with the errors that a person can make, and the compiler rejected all of these:

- Accept one token too many, or one too few.
- Do not add the token of the large model.
- Use the state from a rejected token.
- Ignore the draft in each round.
- Count a round two times.
- Ignore the draft, but report the smaller number of rounds.

## What the proofs do not cover

- **The time.** The proof is about the number of operations of the large model. It does not tell you how long one operation takes.
- **Random selection.** The proof is for the most probable token. It does not cover a temperature larger than 0.
- **Real numbers on a GPU.** The proof assumes that the model gives the same answer each time. A GPU can give a small difference when the batch size changes.
- **A partly correct draft.** The exact number of rounds is proven only when the draft length is constant and each draft token is correct.

## Do the proofs on your computer

```bash
flint explain --proof examples/verified_speculative_decoding.fl
flint build examples/verified_speculative_decoding.fl -o spec && ./spec
```

The program does 9 tests and prints one number for each. The number is 1,000 plus the number of rounds. A result of 0 is an error.
