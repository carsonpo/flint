-- Flint language filetype + built-in `flint lsp` setup for Neovim.
-- Drop this file into `~/.config/nvim/after/plugin/flint.lua` (or require it from `init.lua`).

vim.filetype.add({
  extension = {
    fl = "flint",
  },
})

-- Neovim 0.11+ native `vim.lsp.config` / `vim.lsp.enable`
if vim.lsp and vim.lsp.config then
  vim.lsp.config("flint", {
    cmd = { "flint", "lsp" },
    filetypes = { "flint" },
    root_markers = { "flint.toml", ".git" },
  })
  vim.lsp.enable("flint")
else
  -- Neovim 0.9 / 0.10 fallback (no nvim-lspconfig required)
  vim.api.nvim_create_autocmd("FileType", {
    pattern = "flint",
    callback = function(ev)
      local root = vim.fs.root(ev.buf, { "flint.toml", ".git" })
        or vim.fs.dirname(vim.api.nvim_buf_get_name(ev.buf))
      vim.lsp.start({
        name = "flint",
        cmd = { "flint", "lsp" },
        root_dir = root,
      })
    end,
  })
end
