// Zero-dependency VS Code / Cursor / Antigravity LSP client for `flint lsp`.
// Requires no `npm install`: drop or symlink `editors/vscode` into your extensions directory.

const vscode = require("vscode");
const { spawn } = require("child_process");

class FlintLspClient {
  constructor(serverPath, output) {
    this.serverPath = serverPath;
    this.output = output;
    this.proc = null;
    this.nextId = 1;
    this.pending = new Map();
    this.buffer = Buffer.alloc(0);
    this.diagnostics = vscode.languages.createDiagnosticCollection("flint");
    this.legend = null;
    this.initialized = false;
  }

  async start() {
    this.proc = spawn(this.serverPath, ["lsp"], { stdio: ["pipe", "pipe", "pipe"] });
    this.proc.stdout.on("data", (chunk) => this._onData(chunk));
    this.proc.stderr.on("data", (chunk) => this.output.append(chunk.toString("utf8")));
    this.proc.on("error", (err) => {
      this.output.appendLine(`[flint-lsp] failed to start "${this.serverPath} lsp": ${err.message}`);
      vscode.window.showWarningMessage(
        `Flint LSP could not start "${this.serverPath} lsp". Set flint.serverPath in Settings.`
      );
    });
    this.proc.on("exit", (code) => {
      this.output.appendLine(`[flint-lsp] exited with code ${code}`);
      for (const { reject } of this.pending.values()) {
        reject(new Error("flint lsp exited"));
      }
      this.pending.clear();
    });

    const rootUri = vscode.workspace.workspaceFolders?.[0]?.uri.toString() ?? null;
    const initResult = await this.request("initialize", {
      processId: process.pid,
      rootUri,
      capabilities: {
        textDocument: {
          hover: { contentFormat: ["markdown", "plaintext"] },
          completion: { completionItem: { documentationFormat: ["markdown", "plaintext"] } },
          publishDiagnostics: { relatedInformation: true },
          codeAction: { codeActionLiteralSupport: { codeActionKind: { valueSet: ["quickfix"] } } },
          semanticTokens: { requests: { full: true } }
        }
      }
    });

    const sem = initResult?.capabilities?.semanticTokensProvider?.legend;
    if (sem) {
      this.legend = new vscode.SemanticTokensLegend(sem.tokenTypes, sem.tokenModifiers);
    }
    this.notify("initialized", {});
    this.initialized = true;
  }

  async stop() {
    if (this.proc) {
      try {
        await this.request("shutdown", null);
        this.notify("exit", null);
      } catch (_) {}
      this.proc.kill();
      this.proc = null;
    }
    this.diagnostics.dispose();
  }

  request(method, params) {
    if (!this.proc || !this.proc.stdin.writable) {
      return Promise.reject(new Error("flint lsp is not running"));
    }
    const id = this.nextId++;
    const payload = JSON.stringify({ jsonrpc: "2.0", id, method, params });
    this._writeMessage(payload);
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
    });
  }

  notify(method, params) {
    if (!this.proc || !this.proc.stdin.writable) return;
    const payload = JSON.stringify({ jsonrpc: "2.0", method, params });
    this._writeMessage(payload);
  }

  _writeMessage(body) {
    const bytes = Buffer.from(body, "utf8");
    const header = `Content-Length: ${bytes.length}\r\n\r\n`;
    this.proc.stdin.write(header, "ascii");
    this.proc.stdin.write(bytes);
  }

  _onData(chunk) {
    this.buffer = Buffer.concat([this.buffer, chunk]);
    while (true) {
      const headerEnd = this.buffer.indexOf("\r\n\r\n");
      if (headerEnd === -1) return;
      const headerStr = this.buffer.slice(0, headerEnd).toString("ascii");
      const match = /Content-Length:\s*(\d+)/i.exec(headerStr);
      if (!match) {
        this.buffer = this.buffer.slice(headerEnd + 4);
        continue;
      }
      const len = parseInt(match[1], 10);
      const total = headerEnd + 4 + len;
      if (this.buffer.length < total) return;
      const bodyStr = this.buffer.slice(headerEnd + 4, total).toString("utf8");
      this.buffer = this.buffer.slice(total);
      try {
        this._handleMessage(JSON.parse(bodyStr));
      } catch (err) {
        this.output.appendLine(`[flint-lsp] JSON parse error: ${err.message}`);
      }
    }
  }

  _handleMessage(msg) {
    if (msg.id !== undefined && this.pending.has(msg.id)) {
      const { resolve, reject } = this.pending.get(msg.id);
      this.pending.delete(msg.id);
      if (msg.error) reject(new Error(msg.error.message || "LSP error"));
      else resolve(msg.result);
      return;
    }
    if (msg.method === "textDocument/publishDiagnostics" && msg.params) {
      const uri = vscode.Uri.parse(msg.params.uri);
      const list = (msg.params.diagnostics || []).map(toVsDiagnostic);
      this.diagnostics.set(uri, list);
    }
  }
}

function toVsRange(r) {
  return new vscode.Range(
    new vscode.Position(r.start.line, r.start.character),
    new vscode.Position(r.end.line, r.end.character)
  );
}

function fromVsRange(r) {
  return {
    start: { line: r.start.line, character: r.start.character },
    end: { line: r.end.line, character: r.end.character }
  };
}

function toVsDiagnostic(d) {
  const sev =
    d.severity === 2
      ? vscode.DiagnosticSeverity.Warning
      : d.severity === 3
      ? vscode.DiagnosticSeverity.Information
      : vscode.DiagnosticSeverity.Error;
  const diag = new vscode.Diagnostic(toVsRange(d.range), d.message, sev);
  diag.source = d.source || "flint";
  if (d.code !== undefined) diag.code = d.code;
  if (Array.isArray(d.relatedInformation)) {
    diag.relatedInformation = d.relatedInformation.map(
      (ri) =>
        new vscode.DiagnosticRelatedInformation(
          new vscode.Location(vscode.Uri.parse(ri.location.uri), toVsRange(ri.location.range)),
          ri.message
        )
    );
  }
  return diag;
}

function toVsSymbol(sym) {
  const kindMap = {
    5: vscode.SymbolKind.Class,
    6: vscode.SymbolKind.Method,
    8: vscode.SymbolKind.Field,
    10: vscode.SymbolKind.Enum,
    12: vscode.SymbolKind.Function,
    14: vscode.SymbolKind.Constant,
    22: vscode.SymbolKind.EnumMember,
    23: vscode.SymbolKind.Struct
  };
  const s = new vscode.DocumentSymbol(
    sym.name,
    sym.detail || "",
    kindMap[sym.kind] ?? vscode.SymbolKind.Function,
    toVsRange(sym.range),
    toVsRange(sym.selectionRange)
  );
  if (Array.isArray(sym.children)) {
    s.children = sym.children.map(toVsSymbol);
  }
  return s;
}

function toVsCompletionKind(k) {
  const map = {
    2: vscode.CompletionItemKind.Method,
    3: vscode.CompletionItemKind.Function,
    5: vscode.CompletionItemKind.Field,
    6: vscode.CompletionItemKind.Variable,
    7: vscode.CompletionItemKind.Class,
    9: vscode.CompletionItemKind.Module,
    13: vscode.CompletionItemKind.Enum,
    14: vscode.CompletionItemKind.Keyword,
    20: vscode.CompletionItemKind.EnumMember,
    21: vscode.CompletionItemKind.Constant,
    22: vscode.CompletionItemKind.Struct,
    23: vscode.CompletionItemKind.Event
  };
  return map[k] ?? vscode.CompletionItemKind.Text;
}

let client = null;

async function activate(context) {
  const cfg = vscode.workspace.getConfiguration("flint");
  if (!cfg.get("lsp.enabled", true)) return;

  const serverPath = cfg.get("serverPath", "flint");
  const output = vscode.window.createOutputChannel("Flint LSP");
  client = new FlintLspClient(serverPath, output);
  context.subscriptions.push(output, { dispose: () => client && client.stop() });

  try {
    await client.start();
  } catch (err) {
    output.appendLine(`[flint-lsp] startup error: ${err.message}`);
    return;
  }

  const selector = { language: "flint", scheme: "file" };

  // Sync open documents
  const sendOpen = (doc) => {
    if (doc.languageId !== "flint") return;
    client.notify("textDocument/didOpen", {
      textDocument: {
        uri: doc.uri.toString(),
        languageId: "flint",
        version: doc.version,
        text: doc.getText()
      }
    });
  };
  vscode.workspace.textDocuments.forEach(sendOpen);

  context.subscriptions.push(
    vscode.workspace.onDidOpenTextDocument(sendOpen),
    vscode.workspace.onDidChangeTextDocument((e) => {
      if (e.document.languageId !== "flint") return;
      client.notify("textDocument/didChange", {
        textDocument: { uri: e.document.uri.toString(), version: e.document.version },
        contentChanges: [{ text: e.document.getText() }]
      });
    }),
    vscode.workspace.onDidSaveTextDocument((doc) => {
      if (doc.languageId !== "flint") return;
      client.notify("textDocument/didSave", {
        textDocument: { uri: doc.uri.toString() },
        text: doc.getText()
      });
    }),
    vscode.workspace.onDidCloseTextDocument((doc) => {
      if (doc.languageId !== "flint") return;
      client.notify("textDocument/didClose", {
        textDocument: { uri: doc.uri.toString() }
      });
    })
  );

  // Hover
  context.subscriptions.push(
    vscode.languages.registerHoverProvider(selector, {
      async provideHover(doc, pos) {
        const res = await client.request("textDocument/hover", {
          textDocument: { uri: doc.uri.toString() },
          position: { line: pos.line, character: pos.character }
        });
        if (!res || !res.contents) return null;
        const md = new vscode.MarkdownString(
          typeof res.contents === "string" ? res.contents : res.contents.value
        );
        return new vscode.Hover(md, res.range ? toVsRange(res.range) : undefined);
      }
    })
  );

  // Go-to-Definition
  context.subscriptions.push(
    vscode.languages.registerDefinitionProvider(selector, {
      async provideDefinition(doc, pos) {
        const res = await client.request("textDocument/definition", {
          textDocument: { uri: doc.uri.toString() },
          position: { line: pos.line, character: pos.character }
        });
        if (!res) return null;
        const locs = Array.isArray(res) ? res : [res];
        return locs.map((l) => new vscode.Location(vscode.Uri.parse(l.uri), toVsRange(l.range)));
      }
    })
  );

  // Document Symbols
  context.subscriptions.push(
    vscode.languages.registerDocumentSymbolProvider(selector, {
      async provideDocumentSymbols(doc) {
        const res = await client.request("textDocument/documentSymbol", {
          textDocument: { uri: doc.uri.toString() }
        });
        return Array.isArray(res) ? res.map(toVsSymbol) : [];
      }
    })
  );

  // Completion
  context.subscriptions.push(
    vscode.languages.registerCompletionItemProvider(
      selector,
      {
        async provideCompletionItems(doc, pos) {
          const res = await client.request("textDocument/completion", {
            textDocument: { uri: doc.uri.toString() },
            position: { line: pos.line, character: pos.character }
          });
          if (!Array.isArray(res)) return [];
          return res.map((it) => {
            const item = new vscode.CompletionItem(it.label, toVsCompletionKind(it.kind));
            if (it.detail) item.detail = it.detail;
            if (it.documentation) {
              const val = typeof it.documentation === "string" ? it.documentation : it.documentation.value;
              item.documentation = new vscode.MarkdownString(val);
            }
            return item;
          });
        }
      },
      ".",
      ":",
      "@",
      "{"
    )
  );

  // Code Actions (Quick Fixes)
  context.subscriptions.push(
    vscode.languages.registerCodeActionsProvider(
      selector,
      {
        async provideCodeActions(doc, range) {
          const res = await client.request("textDocument/codeAction", {
            textDocument: { uri: doc.uri.toString() },
            range: fromVsRange(range),
            context: { diagnostics: [], only: ["quickfix"] }
          });
          if (!Array.isArray(res)) return [];
          return res.map((a) => {
            const action = new vscode.CodeAction(a.title, vscode.CodeActionKind.QuickFix);
            action.isPreferred = Boolean(a.isPreferred);
            if (a.edit && a.edit.changes) {
              const we = new vscode.WorkspaceEdit();
              for (const [u, edits] of Object.entries(a.edit.changes)) {
                const uri = vscode.Uri.parse(u);
                for (const ed of edits) {
                  we.replace(uri, toVsRange(ed.range), ed.newText);
                }
              }
              action.edit = we;
            }
            return action;
          });
        }
      },
      { providedCodeActionKinds: [vscode.CodeActionKind.QuickFix] }
    )
  );

  // Semantic Tokens
  if (client.legend) {
    context.subscriptions.push(
      vscode.languages.registerDocumentSemanticTokensProvider(
        selector,
        {
          async provideDocumentSemanticTokens(doc) {
            const res = await client.request("textDocument/semanticTokens/full", {
              textDocument: { uri: doc.uri.toString() }
            });
            const data = Array.isArray(res?.data) ? Uint32Array.from(res.data) : new Uint32Array(0);
            return new vscode.SemanticTokens(data);
          }
        },
        client.legend
      )
    );
  }
}

function deactivate() {
  return client ? client.stop() : undefined;
}

module.exports = { activate, deactivate };
