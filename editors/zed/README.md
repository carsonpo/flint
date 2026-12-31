# Flint for Zed

Configuration for the Flint language (`.fl`) and the built-in `flint lsp` language server in Zed.

## Quick Setup

1. Ensure `flint` is on your `PATH`.
2. In Zed, open **Extensions** → **Install Dev Extension** and select `editors/zed/`.
3. Add the language server binary configuration to your `~/.config/zed/settings.json`:

```json
{
  "lsp": {
    "flint-lsp": {
      "binary": {
        "path": "flint",
        "arguments": ["lsp"]
      }
    }
  },
  "languages": {
    "Flint": {
      "language_servers": ["flint-lsp"],
      "tab_size": 2
    }
  }
}
```
