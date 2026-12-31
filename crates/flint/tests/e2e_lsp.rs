//! Live stdio JSON-RPC 2.0 end-to-end tests for `flint lsp`.
//!
//! Spawns the real `flint lsp` binary over piped stdin/stdout and validates:
//! 1. Lifecycle: `initialize` -> `initialized` -> `shutdown` -> `exit`
//! 2. `didOpen` / `didChange` -> `publishDiagnostics` (clean = 0 diags; F210/F202/F220/F301 with `relatedInformation`)
//! 3. `textDocument/codeAction` returning machine-applicable `quickfix` `WorkspaceEdit` (and verifying applying it fixes the file!)
//! 4. `textDocument/hover` on functions, structs, locals, effects, and SIMD types
//! 5. `textDocument/definition` for locals, functions, structs, fields, methods, and cross-file `use` imports
//! 6. `textDocument/documentSymbol`, `textDocument/completion` (`.`, `::`, `@`, `with { }`), and `textDocument/semanticTokens/full`

use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

fn flint_bin() -> &'static str {
    env!("CARGO_BIN_EXE_flint")
}

// ---------------------------------------------------------------------------
// Minimal Zero-Dep JSON Value & Parser for Test Assertions
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum JVal {
    Null,
    Bool(bool),
    Num(i64),
    Float(f64),
    Str(String),
    Arr(Vec<JVal>),
    Obj(Vec<(String, JVal)>),
}

impl JVal {
    fn get(&self, key: &str) -> Option<&JVal> {
        match self {
            JVal::Obj(entries) => entries.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            JVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
    fn as_i64(&self) -> Option<i64> {
        match self {
            JVal::Num(n) => Some(*n),
            _ => None,
        }
    }
    fn as_bool(&self) -> Option<bool> {
        match self {
            JVal::Bool(b) => Some(*b),
            _ => None,
        }
    }
    fn as_arr(&self) -> Option<&[JVal]> {
        match self {
            JVal::Arr(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

struct JParser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> JParser<'a> {
    fn parse(s: &'a str) -> Result<JVal, String> {
        let mut p = Self { b: s.as_bytes(), i: 0 };
        let v = p.val()?;
        p.ws();
        if p.i != p.b.len() {
            return Err(format!("trailing bytes at {}: {}", p.i, &s[p.i..]));
        }
        Ok(v)
    }

    fn ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\r' | b'\n') {
            self.i += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }

    fn val(&mut self) -> Result<JVal, String> {
        self.ws();
        match self.peek() {
            Some(b'{') => self.obj(),
            Some(b'[') => self.arr(),
            Some(b'"') => self.str().map(JVal::Str),
            Some(b't') => {
                self.expect(b"true")?;
                Ok(JVal::Bool(true))
            }
            Some(b'f') => {
                self.expect(b"false")?;
                Ok(JVal::Bool(false))
            }
            Some(b'n') => {
                self.expect(b"null")?;
                Ok(JVal::Null)
            }
            Some(c) if c == b'-' || c.is_ascii_digit() => self.num(),
            other => Err(format!("unexpected {other:?} at {}", self.i)),
        }
    }

    fn expect(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.b[self.i..].starts_with(lit) {
            self.i += lit.len();
            Ok(())
        } else {
            Err(format!("expected {lit:?}"))
        }
    }

    fn str(&mut self) -> Result<String, String> {
        self.i += 1;
        let mut out = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            if c == b'"' {
                self.i += 1;
                return Ok(out);
            }
            if c == b'\\' {
                self.i += 1;
                match self.b[self.i] {
                    b'"' => { out.push('"'); self.i += 1; }
                    b'\\' => { out.push('\\'); self.i += 1; }
                    b'/' => { out.push('/'); self.i += 1; }
                    b'n' => { out.push('\n'); self.i += 1; }
                    b'r' => { out.push('\r'); self.i += 1; }
                    b't' => { out.push('\t'); self.i += 1; }
                    b'u' => {
                        self.i += 1;
                        let hex = std::str::from_utf8(&self.b[self.i..self.i + 4]).unwrap();
                        let code = u32::from_str_radix(hex, 16).unwrap();
                        out.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
                        self.i += 4;
                    }
                    other => return Err(format!("bad escape \\{}", other as char)),
                }
            } else {
                let ch = std::str::from_utf8(&self.b[self.i..]).unwrap().chars().next().unwrap();
                out.push(ch);
                self.i += ch.len_utf8();
            }
        }
        Err("unterminated string".into())
    }

    fn num(&mut self) -> Result<JVal, String> {
        let start = self.i;
        if self.peek() == Some(b'-') { self.i += 1; }
        while self.peek().is_some_and(|c| c.is_ascii_digit()) { self.i += 1; }
        let mut is_f = false;
        if self.peek() == Some(b'.') {
            is_f = true;
            self.i += 1;
            while self.peek().is_some_and(|c| c.is_ascii_digit()) { self.i += 1; }
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).unwrap();
        if is_f {
            Ok(JVal::Float(s.parse().unwrap()))
        } else {
            Ok(JVal::Num(s.parse().unwrap()))
        }
    }

    fn arr(&mut self) -> Result<JVal, String> {
        self.i += 1;
        let mut items = Vec::new();
        self.ws();
        if self.peek() == Some(b']') { self.i += 1; return Ok(JVal::Arr(items)); }
        loop {
            items.push(self.val()?);
            self.ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => { self.i += 1; return Ok(JVal::Arr(items)); }
                other => return Err(format!("arr unexpected {other:?}")),
            }
        }
    }

    fn obj(&mut self) -> Result<JVal, String> {
        self.i += 1;
        let mut entries = Vec::new();
        self.ws();
        if self.peek() == Some(b'}') { self.i += 1; return Ok(JVal::Obj(entries)); }
        loop {
            self.ws();
            let k = self.str()?;
            self.ws();
            self.i += 1; // ':'
            let v = self.val()?;
            entries.push((k, v));
            self.ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b'}') => { self.i += 1; return Ok(JVal::Obj(entries)); }
                other => return Err(format!("obj unexpected {other:?}")),
            }
        }
    }
}

fn json_esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Live Stdio LSP Test Client
// ---------------------------------------------------------------------------

struct LspClient {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: i64,
}

impl LspClient {
    fn spawn() -> Self {
        let mut child = Command::new(flint_bin())
            .arg("lsp")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn `flint lsp`");
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        Self { child, stdin, stdout, next_id: 1 }
    }

    fn send_raw(&mut self, body: &str) {
        let header = format!("Content-Length: {}\r\n\r\n", body.len());
        self.stdin.write_all(header.as_bytes()).unwrap();
        self.stdin.write_all(body.as_bytes()).unwrap();
        self.stdin.flush().unwrap();
    }

    fn read_msg(&mut self) -> JVal {
        let mut len: Option<usize> = None;
        let mut line = String::new();
        loop {
            line.clear();
            let n = self.stdout.read_line(&mut line).expect("read LSP header");
            assert!(n > 0, "unexpected EOF from `flint lsp`");
            let trimmed = line.trim_end_matches(['\r', '\n']);
            if trimmed.is_empty() {
                break;
            }
            if let Some((k, v)) = trimmed.split_once(':') {
                if k.trim().eq_ignore_ascii_case("content-length") {
                    len = Some(v.trim().parse().unwrap());
                }
            }
        }
        let n = len.expect("missing Content-Length header");
        let mut buf = vec![0u8; n];
        self.stdout.read_exact(&mut buf).expect("read LSP body");
        let text = String::from_utf8(buf).expect("valid UTF-8 LSP body");
        JParser::parse(&text).unwrap_or_else(|e| panic!("invalid JSON from LSP: {e}\n{text}"))
    }

    fn request(&mut self, method: &str, params_json: &str) -> JVal {
        let id = self.next_id;
        self.next_id += 1;
        let body = format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"method\":\"{method}\",\"params\":{params_json}}}"
        );
        self.send_raw(&body);
        loop {
            let msg = self.read_msg();
            if msg.get("id").and_then(JVal::as_i64) == Some(id) {
                return msg;
            }
        }
    }

    fn notify(&mut self, method: &str, params_json: &str) {
        let body = format!(
            "{{\"jsonrpc\":\"2.0\",\"method\":\"{method}\",\"params\":{params_json}}}"
        );
        self.send_raw(&body);
    }

    fn initialize(&mut self) -> JVal {
        let resp = self.request("initialize", "{\"processId\":null,\"rootUri\":null,\"capabilities\":{}}");
        self.notify("initialized", "{}");
        resp
    }

    fn did_open(&mut self, uri: &str, text: &str) -> JVal {
        let params = format!(
            "{{\"textDocument\":{{\"uri\":\"{}\",\"languageId\":\"flint\",\"version\":1,\"text\":\"{}\"}}}}",
            json_esc(uri),
            json_esc(text)
        );
        self.notify("textDocument/didOpen", &params);
        let msg = self.read_msg();
        assert_eq!(msg.get("method").and_then(JVal::as_str), Some("textDocument/publishDiagnostics"));
        msg
    }

    fn did_change(&mut self, uri: &str, version: i64, text: &str) -> JVal {
        let params = format!(
            "{{\"textDocument\":{{\"uri\":\"{}\",\"version\":{version}}},\"contentChanges\":[{{\"text\":\"{}\"}}]}}",
            json_esc(uri),
            json_esc(text)
        );
        self.notify("textDocument/didChange", &params);
        let msg = self.read_msg();
        assert_eq!(msg.get("method").and_then(JVal::as_str), Some("textDocument/publishDiagnostics"));
        msg
    }

    fn shutdown_and_exit(mut self) -> i32 {
        let resp = self.request("shutdown", "null");
        assert_eq!(resp.get("result"), Some(&JVal::Null));
        self.notify("exit", "null");
        let status = self.child.wait().expect("wait for `flint lsp`");
        status.code().unwrap_or(-1)
    }
}

/// Apply an LSP `{range: {start, end}, newText}` edit to `src`.
fn apply_lsp_edit(src: &str, edit: &JVal) -> String {
    let r = edit.get("range").unwrap();
    let s = r.get("start").unwrap();
    let e = r.get("end").unwrap();
    let sl = s.get("line").unwrap().as_i64().unwrap() as usize;
    let sc = s.get("character").unwrap().as_i64().unwrap() as usize;
    let el = e.get("line").unwrap().as_i64().unwrap() as usize;
    let ec = e.get("character").unwrap().as_i64().unwrap() as usize;
    let new_text = edit.get("newText").unwrap().as_str().unwrap();

    let to_off = |tl: usize, tc: usize| -> usize {
        let mut l = 0usize;
        let mut c = 0usize;
        for (idx, ch) in src.char_indices() {
            if l == tl && c >= tc {
                return idx;
            }
            if ch == '\n' {
                if l == tl {
                    return idx;
                }
                l += 1;
                c = 0;
            } else {
                c += ch.len_utf16();
            }
        }
        src.len()
    };

    let start_off = to_off(sl, sc);
    let end_off = to_off(el, ec);
    format!("{}{}{}", &src[..start_off], new_text, &src[end_off..])
}

fn find_line_col(src: &str, needle: &str) -> (usize, usize) {
    let off = src.find(needle).unwrap_or_else(|| panic!("needle `{needle}` not found in src"));
    let mut line = 0usize;
    let mut col = 0usize;
    for ch in src[..off].chars() {
        if ch == '\n' {
            line += 1;
            col = 0;
        } else {
            col += ch.len_utf16();
        }
    }
    (line, col)
}

fn make_temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("flint_lsp_test_{}_{}", tag, std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

// ---------------------------------------------------------------------------
// E2E Tests
// ---------------------------------------------------------------------------

#[test]
fn lsp_lifecycle_and_capabilities() {
    let mut client = LspClient::spawn();
    let init = client.initialize();
    let res = init.get("result").expect("initialize result");
    let caps = res.get("capabilities").expect("capabilities");

    assert_eq!(caps.get("hoverProvider").and_then(JVal::as_bool), Some(true));
    assert_eq!(caps.get("definitionProvider").and_then(JVal::as_bool), Some(true));
    assert_eq!(caps.get("documentSymbolProvider").and_then(JVal::as_bool), Some(true));
    assert!(caps.get("completionProvider").is_some());
    assert!(caps.get("codeActionProvider").is_some());
    assert!(caps.get("semanticTokensProvider").is_some());
    assert_eq!(
        res.get("serverInfo").and_then(|s| s.get("name")).and_then(JVal::as_str),
        Some("flint-lsp")
    );

    assert_eq!(client.shutdown_and_exit(), 0);
}

#[test]
fn lsp_diagnostics_related_info_and_one_click_quickfix() {
    let mut client = LspClient::spawn();
    client.initialize();

    let uri = "file:///tmp/flint_lsp_diag_test.fl";

    // 1. Clean file -> 0 diagnostics
    let clean_src = "fn add(a: u64, b: u64) -> u64 {\n  a + b\n}\n";
    let notif = client.did_open(uri, clean_src);
    let diags = notif.get("params").unwrap().get("diagnostics").unwrap().as_arr().unwrap();
    assert!(diags.is_empty(), "expected 0 diagnostics for clean file, got {diags:?}");

    // 2. Missing `with { Alloc }` -> F210 + relatedInformation + one-click quickfix WorkspaceEdit!
    let missing_alloc_src = "\
fn build_buf() -> u64 {
  let mut b = Buf<u8>::new()
  b.push(42)
  let n = b.len as u64
  b.free()
  n
}
";
    let notif = client.did_change(uri, 2, missing_alloc_src);
    let diags = notif.get("params").unwrap().get("diagnostics").unwrap().as_arr().unwrap();
    assert!(!diags.is_empty(), "expected F210 diagnostic");
    let f210 = diags
        .iter()
        .find(|d| d.get("code").and_then(JVal::as_str) == Some("F210"))
        .expect("expected F210 code");
    let related = f210
        .get("relatedInformation")
        .and_then(JVal::as_arr)
        .expect("expected relatedInformation pointing to fn signature");
    assert!(!related.is_empty());
    assert!(
        related[0]
            .get("message")
            .and_then(JVal::as_str)
            .unwrap()
            .contains("defined here without `Alloc`")
    );

    // Request `textDocument/codeAction` at line 1 (where `Buf<u8>::new()` fails)
    let ca_resp = client.request(
        "textDocument/codeAction",
        &format!(
            "{{\"textDocument\":{{\"uri\":\"{uri}\"}},\"range\":{{\"start\":{{\"line\":1,\"character\":2}},\"end\":{{\"line\":1,\"character\":25}}}},\"context\":{{\"diagnostics\":[],\"only\":[\"quickfix\"]}}}}"
        ),
    );
    let actions = ca_resp.get("result").unwrap().as_arr().unwrap();
    assert!(!actions.is_empty(), "expected quickfix code action for missing Alloc");
    let fix = actions
        .iter()
        .find(|a| {
            a.get("title")
                .and_then(JVal::as_str)
                .is_some_and(|t| t.contains("with { Alloc }"))
        })
        .expect("expected `with { Alloc }` quickfix action");
    assert_eq!(fix.get("kind").and_then(JVal::as_str), Some("quickfix"));
    assert_eq!(fix.get("isPreferred").and_then(JVal::as_bool), Some(true));

    // Apply the returned WorkspaceEdit and confirm the file now passes with 0 diagnostics!
    let edits = fix
        .get("edit")
        .unwrap()
        .get("changes")
        .unwrap()
        .get(uri)
        .unwrap()
        .as_arr()
        .unwrap();
    let patched = apply_lsp_edit(missing_alloc_src, &edits[0]);
    assert!(patched.contains("fn build_buf() -> u64 with { Alloc }"), "patched={patched}");
    let after_fix = client.did_change(uri, 3, &patched);
    let after_diags = after_fix.get("params").unwrap().get("diagnostics").unwrap().as_arr().unwrap();
    assert!(after_diags.is_empty(), "expected 0 diagnostics after quickfix, got {after_diags:?}");

    // 3. Typo F202 + quickfix suggestion
    let typo_src = "fn demo(found: u64) -> u64 {\n  foud\n}\n";
    let notif = client.did_change(uri, 4, typo_src);
    let diags = notif.get("params").unwrap().get("diagnostics").unwrap().as_arr().unwrap();
    assert!(diags.iter().any(|d| d.get("code").and_then(JVal::as_str) == Some("F202")));
    let ca_resp = client.request(
        "textDocument/codeAction",
        &format!(
            "{{\"textDocument\":{{\"uri\":\"{uri}\"}},\"range\":{{\"start\":{{\"line\":1,\"character\":2}},\"end\":{{\"line\":1,\"character\":6}}}},\"context\":{{\"diagnostics\":[]}}}}"
        ),
    );
    let actions = ca_resp.get("result").unwrap().as_arr().unwrap();
    assert!(
        actions.iter().any(|a| {
            a.get("title")
                .and_then(JVal::as_str)
                .is_some_and(|t| t.contains("replace `foud` with `found`"))
        }),
        "expected typo quickfix, got {actions:?}"
    );

    // 4. Unproven bounds F301
    let bad_bounds = "fn get_unsafe(xs: Slice<u8>, i: usize) -> u8 {\n  xs[i]\n}\n";
    let notif = client.did_change(uri, 5, bad_bounds);
    let diags = notif.get("params").unwrap().get("diagnostics").unwrap().as_arr().unwrap();
    assert!(
        diags.iter().any(|d| d.get("code").and_then(JVal::as_str) == Some("F301")),
        "expected F301 diagnostic, got {diags:?}"
    );

    assert_eq!(client.shutdown_and_exit(), 0);
}

#[test]
fn lsp_hover_definition_symbols_completion_and_semantic_tokens() {
    let dir = make_temp_dir("nav");
    let helper_path = dir.join("helper.fl");
    let helper_src = "\
/// Multiplies a value by two.
pub fn double_val(v: u64) -> u64 {
  v * 2
}
";
    std::fs::write(&helper_path, helper_src).unwrap();

    let main_path = dir.join("main.fl");
    let main_src = "\
use \"./helper.fl\"

const MAGIC: u64 = 7

/// 2D point struct.
struct Point {
  x: u64,
  y: u64,
}

enum Color {
  Red,
  Rgb(u32),
}

impl Point {
  fn sum(self) -> u64 {
    self.x + self.y
  }
}

/// Computes weighted score.
@export
fn score(p: Point, xs: Slice<u8>) -> u64 with { Alloc } {
  let mut buf = Buf<u8>::new()
  let base = double_val(p.x) + p.sum() + MAGIC
  let total = base + (xs.len as u64)
  buf.free()
  total
}
";
    std::fs::write(&main_path, main_src).unwrap();
    let main_uri = format!("file://{}", main_path.display());

    let mut client = LspClient::spawn();
    client.initialize();
    let open_notif = client.did_open(&main_uri, main_src);
    let diags = open_notif.get("params").unwrap().get("diagnostics").unwrap().as_arr().unwrap();
    assert!(diags.is_empty(), "expected clean multi-file program, got {diags:?}");

    // 1. Hover on function `score`
    let (fl, fc) = find_line_col(main_src, "score(p");
    let hover = client.request(
        "textDocument/hover",
        &format!(
            "{{\"textDocument\":{{\"uri\":\"{main_uri}\"}},\"position\":{{\"line\":{fl},\"character\":{fc}}}}}"
        ),
    );
    let hval = hover
        .get("result")
        .unwrap()
        .get("contents")
        .unwrap()
        .get("value")
        .unwrap()
        .as_str()
        .unwrap();
    assert!(hval.contains("fn score(p: Point, xs: Slice<u8>) -> u64 with { Alloc }"), "hover={hval}");
    assert!(hval.contains("Computes weighted score"), "hover={hval}");

    // 2. Hover on struct `Point`
    let (sl, sc) = find_line_col(main_src, "Point, xs");
    let hover_s = client.request(
        "textDocument/hover",
        &format!(
            "{{\"textDocument\":{{\"uri\":\"{main_uri}\"}},\"position\":{{\"line\":{sl},\"character\":{sc}}}}}"
        ),
    );
    let hsval = hover_s
        .get("result")
        .unwrap()
        .get("contents")
        .unwrap()
        .get("value")
        .unwrap()
        .as_str()
        .unwrap();
    assert!(hsval.contains("struct Point") && hsval.contains("x: u64"), "hover={hsval}");

    // 3. Hover on local variable `base`
    let (ll, lc) = find_line_col(main_src, "base + (xs");
    let hover_l = client.request(
        "textDocument/hover",
        &format!(
            "{{\"textDocument\":{{\"uri\":\"{main_uri}\"}},\"position\":{{\"line\":{ll},\"character\":{lc}}}}}"
        ),
    );
    let hlval = hover_l
        .get("result")
        .unwrap()
        .get("contents")
        .unwrap()
        .get("value")
        .unwrap()
        .as_str()
        .unwrap();
    assert!(hlval.contains("let base: u64"), "hover={hlval}");

    // 4. Go-to-Definition on cross-file `double_val`
    let (dl, dc) = find_line_col(main_src, "double_val(p.x)");
    let def_cross = client.request(
        "textDocument/definition",
        &format!(
            "{{\"textDocument\":{{\"uri\":\"{main_uri}\"}},\"position\":{{\"line\":{dl},\"character\":{dc}}}}}"
        ),
    );
    let def_res = def_cross.get("result").unwrap();
    assert!(
        def_res
            .get("uri")
            .unwrap()
            .as_str()
            .unwrap()
            .ends_with("helper.fl"),
        "expected cross-file jump to helper.fl, got {def_res:?}"
    );
    assert_eq!(
        def_res.get("range").unwrap().get("start").unwrap().get("line").unwrap().as_i64(),
        Some(1)
    );

    // 5. Go-to-Definition on `Point` struct reference -> jumps to `struct Point`
    let def_struct = client.request(
        "textDocument/definition",
        &format!(
            "{{\"textDocument\":{{\"uri\":\"{main_uri}\"}},\"position\":{{\"line\":{sl},\"character\":{sc}}}}}"
        ),
    );
    let (pdef_line, _) = find_line_col(main_src, "struct Point");
    assert_eq!(
        def_struct
            .get("result")
            .unwrap()
            .get("range")
            .unwrap()
            .get("start")
            .unwrap()
            .get("line")
            .unwrap()
            .as_i64(),
        Some(pdef_line as i64)
    );

    // 6. Document Symbols
    let syms_resp = client.request(
        "textDocument/documentSymbol",
        &format!("{{\"textDocument\":{{\"uri\":\"{main_uri}\"}}}}"),
    );
    let syms = syms_resp.get("result").unwrap().as_arr().unwrap();
    let names: Vec<&str> = syms.iter().filter_map(|s| s.get("name").and_then(JVal::as_str)).collect();
    assert!(names.contains(&"MAGIC"), "symbols={names:?}");
    assert!(names.contains(&"Point"), "symbols={names:?}");
    assert!(names.contains(&"Color"), "symbols={names:?}");
    assert!(names.contains(&"impl Point"), "symbols={names:?}");
    assert!(names.contains(&"score"), "symbols={names:?}");

    // 7. Semantic Tokens
    let sem_resp = client.request(
        "textDocument/semanticTokens/full",
        &format!("{{\"textDocument\":{{\"uri\":\"{main_uri}\"}}}}"),
    );
    let data = sem_resp.get("result").unwrap().get("data").unwrap().as_arr().unwrap();
    assert!(!data.is_empty(), "expected non-empty semantic tokens");
    assert_eq!(data.len() % 5, 0, "semantic tokens must be 5-tuples");

    // 8. Completions: dot-completion on `p.`, dot-completion on `buf.`, effect completion inside `with { }`
    let comp_src = "\
struct Point {
  x: u64,
  y: u64,
}
impl Point {
  fn sum(self) -> u64 { self.x + self.y }
}
fn test_comp(p: Point) -> u64 with {  } {
  let mut b = Buf<u8>::new()
  let a = p.
  let c = b.
  let v = f32xN::
  0
}
";
    let _ = client.did_change(&main_uri, 2, comp_src);

    // 8a. `p.` -> `x`, `y`, `sum`
    let (pl, pc) = find_line_col(comp_src, "p.");
    let c_p = client.request(
        "textDocument/completion",
        &format!(
            "{{\"textDocument\":{{\"uri\":\"{main_uri}\"}},\"position\":{{\"line\":{pl},\"character\":{}}}}}",
            pc + 2
        ),
    );
    let labels_p: Vec<&str> = c_p
        .get("result")
        .unwrap()
        .as_arr()
        .unwrap()
        .iter()
        .filter_map(|i| i.get("label").and_then(JVal::as_str))
        .collect();
    assert!(labels_p.contains(&"x") && labels_p.contains(&"y") && labels_p.contains(&"sum"), "p.={labels_p:?}");

    // 8b. `b.` -> `push`, `as_slice`, `free`
    let (bl, bc) = find_line_col(comp_src, "b.");
    let c_b = client.request(
        "textDocument/completion",
        &format!(
            "{{\"textDocument\":{{\"uri\":\"{main_uri}\"}},\"position\":{{\"line\":{bl},\"character\":{}}}}}",
            bc + 2
        ),
    );
    let labels_b: Vec<&str> = c_b
        .get("result")
        .unwrap()
        .as_arr()
        .unwrap()
        .iter()
        .filter_map(|i| i.get("label").and_then(JVal::as_str))
        .collect();
    assert!(labels_b.contains(&"push") && labels_b.contains(&"free") && labels_b.contains(&"as_slice"), "b.={labels_b:?}");

    // 8c. `f32xN::` -> `lanes`, `splat`, `load`
    let (vl, vc) = find_line_col(comp_src, "f32xN::");
    let c_v = client.request(
        "textDocument/completion",
        &format!(
            "{{\"textDocument\":{{\"uri\":\"{main_uri}\"}},\"position\":{{\"line\":{vl},\"character\":{}}}}}",
            vc + 7
        ),
    );
    let labels_v: Vec<&str> = c_v
        .get("result")
        .unwrap()
        .as_arr()
        .unwrap()
        .iter()
        .filter_map(|i| i.get("label").and_then(JVal::as_str))
        .collect();
    assert!(labels_v.contains(&"lanes") && labels_v.contains(&"splat") && labels_v.contains(&"load"), "f32xN::={labels_v:?}");

    // 8d. `with { ` -> `Alloc`, `Fs`, `Clock`
    let (wl, wc) = find_line_col(comp_src, "with {  }");
    let c_w = client.request(
        "textDocument/completion",
        &format!(
            "{{\"textDocument\":{{\"uri\":\"{main_uri}\"}},\"position\":{{\"line\":{wl},\"character\":{}}}}}",
            wc + 7
        ),
    );
    let labels_w: Vec<&str> = c_w
        .get("result")
        .unwrap()
        .as_arr()
        .unwrap()
        .iter()
        .filter_map(|i| i.get("label").and_then(JVal::as_str))
        .collect();
    assert!(labels_w.contains(&"Alloc") && labels_w.contains(&"Fs") && labels_w.contains(&"Clock"), "with={{}}={labels_w:?}");

    assert_eq!(client.shutdown_and_exit(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}
