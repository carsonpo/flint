# Flint for VS Code, Cursor & Antigravity

Zero-dependency extension providing full TextMate syntax highlighting and live LSP intelligence powered by `flint lsp`.

## Features

- **Syntax highlighting** for `.fl` files: MVS modifiers (`linear`, `inout`, `move`, `defer`), algebraic effects (`with { Alloc, Fs, ... }`), portable SIMD types (`u8xN`, `f32xN`, `f64xN`), Lean-style proof clauses (`requires`, `ensures`, `invariant`, `decreases`, `forall`, `theorem`, `proof`), `@attributes`, raw strings (`r#"..."#`), and byte literals (`b'x'`).
- **Real-time diagnostics** (`~1–5 ms` per keystroke) with error codes (`F1xx`/`F2xx`/`F3xx`/`F4xx`) and clickable related spans (`moved here`, `defined here`).
- **One-click Quick Fixes** directly from Flint's machine-applicable `CodeSuggestion`s (e.g., *add `with { Alloc }` to `fn foo`*, typo replacements).
- **Hover cards**, **Go-to-Definition** (including across `use` imports), **Document Symbols**, **Context-Aware Completions** (`.` fields/methods, `::` static/enum/module items, `@` attributes, `with { ... }` effects), and **Semantic Tokens**.

## Install (No `npm install` Required)

1. Make sure `flint` is built and on your `PATH` (or configure `flint.serverPath` in Settings):
   ```sh
   cargo build --release -p flint
   export PATH="$PWD/target/release:$PATH"
   ```
2. Symlink this folder into your editor's extensions directory and reload:
   ```sh
   # VS Code
   ln -s "$PWD/editors/vscode" ~/.vscode/extensions/flint-lang

   # Cursor
   ln -s "$PWD/editors/vscode" ~/.cursor/extensions/flint-lang
   ```
3. Open any `.fl` file! If `flint` is not on your `PATH`, set `"flint.serverPath": "/path/to/flint"` in User Settings.
