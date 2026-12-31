# Editors

`flint lsp` is a language server. It is in the `flint` binary. It gives errors, corrections, hover text, completion, go to definition, an outline, colors and [formatting](#format-the-code).

Before you start, build the compiler and add it to `PATH`. Refer to [Get started](GETTING_STARTED.md). Run the commands on this page in the `flint` repository.

## VS Code and Cursor

1. Link the extension:

```sh
# VS Code
ln -s "$PWD/editors/vscode" ~/.vscode/extensions/flint-lang

# Cursor
ln -s "$PWD/editors/vscode" ~/.cursor/extensions/flint-lang
```

2. Reload the window.
3. Open a `.fl` file.

If the editor does not find `flint`, set the full path in `settings.json`:

```json
{
  "flint.serverPath": "/path/to/flint/target/release/flint"
}
```

## Neovim

Copy two files:

```sh
mkdir -p ~/.config/nvim/after/plugin ~/.config/nvim/syntax
cp editors/nvim/flint.lua ~/.config/nvim/after/plugin/flint.lua
cp editors/nvim/syntax/flint.vim ~/.config/nvim/syntax/flint.vim
```

If you have Neovim 0.11 or later, you can put this in `init.lua` instead of the first file:

```lua
vim.filetype.add({ extension = { fl = "flint" } })
vim.lsp.config("flint", {
  cmd = { "flint", "lsp" },
  filetypes = { "flint" },
  root_markers = { "flint.toml", ".git" },
})
vim.lsp.enable("flint")
```

## Zed

1. Open **Extensions**, then select **Install Dev Extension**.
2. Select the `editors/zed/` directory.
3. Add this to `~/.config/zed/settings.json`:

```json
{
  "lsp": {
    "flint-lsp": {
      "binary": { "path": "flint", "arguments": ["lsp"] }
    }
  },
  "languages": {
    "Flint": { "language_servers": ["flint-lsp"], "tab_size": 2 }
  }
}
```

## Format the code

The language server formats a file with the same rules as [`flint fmt`](CLI.md#fmt). If the file has a syntax error, the server does not change it.

**VS Code and Cursor.** The extension does not send the format command to the server at this time. Use the terminal:

```sh
flint fmt file.fl
```

**Neovim.** Run `:lua vim.lsp.buf.format()`. To format each file when you save it, add this to `init.lua`:

```lua
vim.api.nvim_create_autocmd("BufWritePre", {
  pattern = "*.fl",
  callback = function() vim.lsp.buf.format() end,
})
```

**Zed.** To format each file when you save it, add two settings to `"Flint"` in `settings.json`:

```json
{
  "languages": {
    "Flint": {
      "language_servers": ["flint-lsp"],
      "tab_size": 2,
      "formatter": "language_server",
      "format_on_save": "on"
    }
  }
}
```

## Other editors

Start `flint lsp` for `.fl` files. The server uses standard input and output.

| Feature | LSP method |
|---|---|
| Errors | `textDocument/publishDiagnostics` |
| Corrections | `textDocument/codeAction` |
| Hover text | `textDocument/hover` |
| Go to definition | `textDocument/definition` |
| Completion | `textDocument/completion` |
| Formatting | `textDocument/formatting` |
| Outline | `textDocument/documentSymbol` |
| Colors | `textDocument/semanticTokens/full` |

## Coding agents

An agent does not need the language server. Use `flint check --json file.fl`. [Find slow code](TOOLING.md#use-errors-in-a-script) describes the output.
