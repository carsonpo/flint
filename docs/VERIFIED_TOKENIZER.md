# Tokenizer check

A tokenizer divides text into tokens before a language model reads it. If the tokenizer has an error, the model reads different text, and no program tells you.

This module does not prove a tokenizer. It examines the output of any tokenizer, each time. If the check returns 1, the tokens decode to exactly the same bytes as the text. The tokenizer can use any language or method, because the proof does not trust it.

The source is [`examples/verified_bpe_tokenizer.fl`](../examples/verified_bpe_tokenizer.fl).

<!-- figure: tokens -->

## What is proven

There are 8 theorems and 11 functions. "Check" is a function that returns 1 to accept and 0 to reject.

| Theorem or function | What it means |
|---|---|
| `bpe_verify_vocab` | The bytes of each token are in the vocabulary data. You do this check one time for each vocabulary. |
| `bpe_verify_no_special` | Each token ID is in the vocabulary. If you do not permit special tokens, there are none. |
| `bpe_verify_spans` | The tokens cover the text from the first byte to the last, with no gaps and no overlap. No token is empty. |
| `bpe_verify_token_bytes`, `bpe_verify_all_token_bytes` | The bytes of each token are the same as the bytes of the text at that position. |
| `bpe_verify_encoding` | The three checks above are true together, for one text. |
| `bpe_decode_verified` | The decoder writes the correct bytes for each token. It does not see the initial text. |
| `bpe_certified_decode_equals_input` | **If the check accepts the tokens, the decoded text is the same as the initial text, for each byte.** |
| `bpe_verify_and_decode` | The check and the decoder in one function. If the result is 1, the output is the same as the text. |
| `bpe_span_monotone`, `bpe_span_prefix_roundtrip` | Induction steps for the theorem above. |
| `bpe_extend_span`, `bpe_extend_tok_bytes`, `bpe_extend_decoded_bytes`, `bpe_extend_no_special`, `bpe_inst_token_roundtrip` | Helper steps for one more token. |
| `bpe_copy_token_bytes`, `bpe_copy_token_framed`, `bpe_verify_and_decode_with_vocab` | Helper functions. The last one also does the check of the vocabulary. |

The checks have proofs in the two directions. They accept only correct tokens, and they do not reject correct tokens.

This is the condition of the main theorem:

```text
ensures forall p in 0..input.len: out[p] == input[p]
```

## Special tokens

A special token, such as `<|endoftext|>`, tells the model to do something. If text from a user can make this token, the user can change how the model operates.

You give the check a table that marks each special token. If `allow_special` is 0, the check rejects each list that contains one. The marks can be at any ID.

## Test with a real vocabulary

We used `cl100k_base`, the vocabulary of GPT-4, with 100,277 IDs. The text has 512 KB, which is 167,576 tokens.

| Tokens | Result |
|---|---|
| The correct tokens | Accepted |
| One token changed | Rejected |
| A special token that is not permitted | Rejected |
| The same special token, permitted | Accepted |
| An ID that the vocabulary does not use | Rejected |

On an Apple M3 Ultra, the check of the full text takes 2.0 milliseconds. For a text of 40 tokens, it takes less than 1 microsecond. The check of the vocabulary takes 0.14 milliseconds, one time.

## What the proofs do not cover

- **The same tokens as the official tokenizer.** A text can have more than one correct list of tokens. The check accepts each list that decodes to the text. It does not know which list `tiktoken` makes.
- **The meaning of the bytes.** The check does not examine if the text is valid UTF-8.
- **The table of special tokens.** If you do not mark a special token, the check cannot find it.
- **Text that changes before the tokenizer.** Some tokenizers change the text first. The check compares with the text that you give it.

## Do the proofs on your computer

```bash
flint explain --proof examples/verified_bpe_tokenizer.fl
flint build examples/verified_bpe_tokenizer.fl -o tok && ./tok
```

On an Apple M3 Ultra, the proof takes approximately 1 second. The program uses a small vocabulary. It prints `1` for each of 5 correct lists, and `0` for each of 9 incorrect lists.
