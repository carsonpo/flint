//! Built-in zero-dependency Language Server Protocol (`flint lsp`) over stdio.
//!
//! Speaks standard JSON-RPC 2.0 with `Content-Length` framing and powers:
//! - Real-time multi-file diagnostics (`F1xx`/`F2xx`/`F3xx`/`F4xx`) with `relatedInformation`
//! - One-click `quickfix` CodeActions from `CodeSuggestion` (`MachineApplicable` / `MaybeIncorrect`)
//! - Markdown Hover cards (functions, structs, enums, consts, locals, effects, builtins, SIMD)
//! - Go-to-Definition (locals, fields, methods, top-level items, and cross-file `use` imports)
//! - Hierarchical Document Symbols (`DocumentSymbol`)
//! - Context-aware Completions (`.`, `::`, `@`, `with { ... }`, locals, items, types, keywords)
//! - Full Semantic Tokens (`textDocument/semanticTokens/full`)

use flint_check::{check_for_target, CheckedProgram};
use flint_core::{Applicability, Diag, DiagLevel, LabelStyle, SourceMap, Span, TargetConfig};
use flint_proof::verify_program;
use flint_syntax::{
    load_program_with_overlay_map, parse, Block, Expr, ExprKind, ExternFnDecl, FnDecl, Item,
    LoadedWorkspace, MatchPat, ParamMode, Program, Stmt, TheoremDecl, TypeExpr,
};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------------------
// Entry Point
// ---------------------------------------------------------------------------

pub(crate) fn cmd_lsp(args: &[String]) -> i32 {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        eprintln!(
            "usage: flint lsp\n\n\
             Starts the Flint Language Server Protocol (LSP) server over stdin/stdout."
        );
        return 0;
    }
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = BufWriter::new(stdout.lock());
    let mut server = LspServer::new();
    server.run(&mut reader, &mut writer)
}

// ---------------------------------------------------------------------------
// Zero-Dependency RFC-8259 JSON Value, Parser & Serializer
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    fn str(s: impl Into<String>) -> Self {
        Json::Str(s.into())
    }

    fn int(n: i64) -> Self {
        Json::Int(n)
    }

    fn u32(n: u32) -> Self {
        Json::Int(i64::from(n))
    }

    fn bool(b: bool) -> Self {
        Json::Bool(b)
    }

    fn arr(items: Vec<Json>) -> Self {
        Json::Arr(items)
    }

    fn obj(entries: Vec<(&str, Json)>) -> Self {
        Json::Obj(entries.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
    }

    fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(entries) => entries.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_u32(&self) -> Option<u32> {
        match self {
            Json::Int(n) if *n >= 0 => u32::try_from(*n).ok(),
            _ => None,
        }
    }

    fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    fn to_json_string(&self) -> String {
        let mut out = String::with_capacity(128);
        self.write_to(&mut out);
        out
    }

    fn write_to(&self, out: &mut String) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(true) => out.push_str("true"),
            Json::Bool(false) => out.push_str("false"),
            Json::Int(n) => out.push_str(&n.to_string()),
            Json::Float(f) => {
                if f.is_finite() {
                    out.push_str(&f.to_string());
                } else {
                    out.push_str("null");
                }
            }
            Json::Str(s) => {
                out.push('"');
                write_json_escaped(s, out);
                out.push('"');
            }
            Json::Arr(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_to(out);
                }
                out.push(']');
            }
            Json::Obj(entries) => {
                out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push('"');
                    write_json_escaped(k, out);
                    out.push_str("\":");
                    v.write_to(out);
                }
                out.push('}');
            }
        }
    }
}

fn write_json_escaped(s: &str, out: &mut String) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
}

struct JsonParser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> JsonParser<'a> {
    fn parse(s: &'a str) -> Result<Json, String> {
        let mut p = Self { b: s.as_bytes(), i: 0 };
        let v = p.parse_val()?;
        p.skip_ws();
        if p.i != p.b.len() {
            return Err(format!("trailing bytes at offset {}", p.i));
        }
        Ok(v)
    }

    fn skip_ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\r' | b'\n') {
            self.i += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }

    fn parse_val(&mut self) -> Result<Json, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_obj(),
            Some(b'[') => self.parse_arr(),
            Some(b'"') => self.parse_str().map(Json::Str),
            Some(b't') => {
                self.expect(b"true")?;
                Ok(Json::Bool(true))
            }
            Some(b'f') => {
                self.expect(b"false")?;
                Ok(Json::Bool(false))
            }
            Some(b'n') => {
                self.expect(b"null")?;
                Ok(Json::Null)
            }
            Some(c) if c == b'-' || c.is_ascii_digit() => self.parse_num(),
            other => Err(format!("unexpected token {other:?} at {}", self.i)),
        }
    }

    fn expect(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.b[self.i..].starts_with(lit) {
            self.i += lit.len();
            Ok(())
        } else {
            Err(format!("expected {:?} at {}", lit, self.i))
        }
    }

    fn parse_str(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("expected '\"' at {}", self.i));
        }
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
                if self.i >= self.b.len() {
                    return Err("unterminated escape".into());
                }
                match self.b[self.i] {
                    b'"' => {
                        out.push('"');
                        self.i += 1;
                    }
                    b'\\' => {
                        out.push('\\');
                        self.i += 1;
                    }
                    b'/' => {
                        out.push('/');
                        self.i += 1;
                    }
                    b'b' => {
                        out.push('\u{08}');
                        self.i += 1;
                    }
                    b'f' => {
                        out.push('\u{0C}');
                        self.i += 1;
                    }
                    b'n' => {
                        out.push('\n');
                        self.i += 1;
                    }
                    b'r' => {
                        out.push('\r');
                        self.i += 1;
                    }
                    b't' => {
                        out.push('\t');
                        self.i += 1;
                    }
                    b'u' => {
                        self.i += 1;
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code)
                            && self.i + 6 <= self.b.len()
                            && self.b[self.i] == b'\\'
                            && self.b[self.i + 1] == b'u'
                        {
                            self.i += 2;
                            let low = self.parse_hex4()?;
                            if (0xDC00..=0xDFFF).contains(&low) {
                                let cp = 0x10000
                                    + (((u32::from(code) - 0xD800) << 10)
                                        | (u32::from(low) - 0xDC00));
                                out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                            } else {
                                out.push('\u{FFFD}');
                            }
                        } else {
                            out.push(char::from_u32(u32::from(code)).unwrap_or('\u{FFFD}'));
                        }
                    }
                    other => return Err(format!("invalid escape \\{}", other as char)),
                }
            } else {
                let rest = std::str::from_utf8(&self.b[self.i..])
                    .map_err(|_| "invalid UTF-8 in JSON string".to_string())?;
                let ch = rest.chars().next().ok_or("unexpected EOF")?;
                out.push(ch);
                self.i += ch.len_utf8();
            }
        }
        Err("unterminated JSON string".into())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.i + 4 > self.b.len() {
            return Err("truncated \\uXXXX escape".into());
        }
        let hex = std::str::from_utf8(&self.b[self.i..self.i + 4])
            .map_err(|_| "invalid UTF-8 in \\u escape".to_string())?;
        let val = u16::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
        self.i += 4;
        Ok(val)
    }

    fn parse_num(&mut self) -> Result<Json, String> {
        let start = self.i;
        if self.peek() == Some(b'-') {
            self.i += 1;
        }
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.i += 1;
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.i += 1;
            while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                self.i += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.i += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.i += 1;
            }
            while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                self.i += 1;
            }
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|e| e.to_string())?;
        if is_float {
            let f = s.parse::<f64>().map_err(|e| e.to_string())?;
            Ok(Json::Float(f))
        } else if let Ok(n) = s.parse::<i64>() {
            Ok(Json::Int(n))
        } else {
            let f = s.parse::<f64>().map_err(|e| e.to_string())?;
            Ok(Json::Float(f))
        }
    }

    fn parse_arr(&mut self) -> Result<Json, String> {
        self.i += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(Json::Arr(items));
        }
        loop {
            items.push(self.parse_val()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    return Ok(Json::Arr(items));
                }
                other => return Err(format!("expected ',' or ']', got {other:?}")),
            }
        }
    }

    fn parse_obj(&mut self) -> Result<Json, String> {
        self.i += 1; // '{'
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.i += 1;
            return Ok(Json::Obj(entries));
        }
        loop {
            self.skip_ws();
            let key = self.parse_str()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' at {}", self.i));
            }
            self.i += 1;
            let val = self.parse_val()?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    return Ok(Json::Obj(entries));
                }
                other => return Err(format!("expected ',' or '}}', got {other:?}")),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Stdio `Content-Length` Framing
// ---------------------------------------------------------------------------

fn read_lsp_message(reader: &mut impl BufRead) -> io::Result<Option<String>> {
    let mut content_length: Option<usize> = None;
    let mut line = String::new();
    let mut saw_any = false;

    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            if !saw_any {
                return Ok(None);
            }
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "EOF in LSP headers"));
        }
        saw_any = true;
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse::<usize>().ok();
            }
        }
    }

    let len = content_length.ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, "missing Content-Length header")
    })?;
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf)?;
    String::from_utf8(buf).map(Some).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn write_lsp_message(writer: &mut impl Write, msg: &Json) -> io::Result<()> {
    let body = msg.to_json_string();
    write!(writer, "Content-Length: {}\r\n\r\n{}", body.len(), body)?;
    writer.flush()
}

// ---------------------------------------------------------------------------
// URI <-> Path & Exact UTF-16 Position Helpers
// ---------------------------------------------------------------------------

fn uri_to_path(uri: &str) -> PathBuf {
    if let Some(rest) = uri.strip_prefix("file://") {
        let stripped = if let Some(after_host) = rest.strip_prefix("localhost") {
            after_host
        } else {
            rest
        };
        PathBuf::from(percent_decode(stripped))
    } else {
        PathBuf::from(uri)
    }
}

fn path_to_uri(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let mut out = String::from("file://");
    if !raw.starts_with('/') {
        out.push('/');
    }
    for b in raw.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' | b'/' | b':' => {
                out.push(b as char);
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn clamp_char_boundary(src: &str, mut off: usize) -> usize {
    off = off.min(src.len());
    while off > 0 && !src.is_char_boundary(off) {
        off -= 1;
    }
    off
}

/// Convert a byte offset in `src` to 0-based LSP `(line, utf16_character)`.
fn offset_to_pos(src: &str, byte_offset: usize) -> (u32, u32) {
    let target = clamp_char_boundary(src, byte_offset);
    let mut line = 0u32;
    let mut col = 0u32;
    for ch in src[..target].chars() {
        if ch == '\n' {
            line += 1;
            col = 0;
        } else if ch != '\r' {
            col += ch.len_utf16() as u32;
        }
    }
    (line, col)
}

/// Convert 0-based LSP `(line, utf16_character)` to a valid byte offset in `src`.
fn pos_to_offset(src: &str, target_line: u32, target_col: u32) -> usize {
    let mut line = 0u32;
    let mut col = 0u32;
    for (idx, ch) in src.char_indices() {
        if line == target_line && col >= target_col {
            return idx;
        }
        if ch == '\n' {
            if line == target_line {
                return idx;
            }
            line += 1;
            col = 0;
        } else if ch != '\r' {
            col += ch.len_utf16() as u32;
        }
    }
    src.len()
}

fn pos_json(line: u32, character: u32) -> Json {
    Json::obj(vec![("line", Json::u32(line)), ("character", Json::u32(character))])
}

fn range_json(sl: u32, sc: u32, el: u32, ec: u32) -> Json {
    Json::obj(vec![("start", pos_json(sl, sc)), ("end", pos_json(el, ec))])
}

/// Exact UTF-16 range preserving zero-width insertion spans (required for `TextEdit`).
fn span_to_exact_range(src: &str, span: Span) -> Json {
    let start = clamp_char_boundary(src, span.start);
    let end = clamp_char_boundary(src, span.end.max(span.start));
    let (sl, sc) = offset_to_pos(src, start);
    let (el, ec) = offset_to_pos(src, end);
    range_json(sl, sc, el, ec)
}

/// Diagnostic UTF-16 range (expands empty spans by 1 char when not at EOF so squiggles render).
fn span_to_diag_range(src: &str, span: Span) -> Json {
    let start = clamp_char_boundary(src, span.start);
    let mut end = clamp_char_boundary(src, span.end.max(span.start));
    if end == start && start < src.len() {
        if let Some(ch) = src[start..].chars().next() {
            if ch != '\n' && ch != '\r' {
                end = start + ch.len_utf8();
            }
        }
    }
    let (sl, sc) = offset_to_pos(src, start);
    let (el, ec) = offset_to_pos(src, end);
    range_json(sl, sc, el, ec)
}

/// Ensure `inner` is contained within `outer` (required by LSP `DocumentSymbol`).
fn clamp_span_inside(inner: Span, outer: Span) -> Span {
    let s = inner.start.max(outer.start).min(outer.end);
    let e = inner.end.max(s).min(outer.end);
    Span::new(s, e)
}

// ---------------------------------------------------------------------------
// Document State & Symbol Index
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct FnSymbol {
    name: String,
    impl_type: Option<String>,
    uri: String,
    name_span: Span,
    signature: String,
    ret_ty: String,
    doc: Option<String>,
}

#[derive(Debug, Clone)]
struct StructSymbol {
    name: String,
    is_linear: bool,
    uri: String,
    name_span: Span,
    fields: Vec<(String, String, Span)>,
    doc: Option<String>,
}

#[derive(Debug, Clone)]
struct EnumSymbol {
    name: String,
    uri: String,
    name_span: Span,
    variants: Vec<(String, Option<String>, Span)>,
    doc: Option<String>,
}

#[derive(Debug, Clone)]
struct ConstSymbol {
    name: String,
    ty: String,
    uri: String,
    span: Span,
    doc: Option<String>,
}

#[derive(Debug, Clone)]
struct LocalVar {
    name: String,
    ty: String,
    mode_label: &'static str,
    span: Span,
}

#[derive(Debug, Clone, Default)]
struct DocIndex {
    /// Unqualified and aliased files: uri -> source text
    file_sources: BTreeMap<String, String>,
    /// Direct `use` statements in entry file: (span, target_uri, optional alias)
    imports: Vec<(Span, String, Option<String>)>,
    /// Alias -> target file URI
    alias_uris: BTreeMap<String, String>,
    /// Top-level functions & extern functions (entry file overrides imported on name clash)
    fns: BTreeMap<String, FnSymbol>,
    /// Per-file functions (for `alias::fn` lookup): (uri, name) -> FnSymbol
    file_fns: BTreeMap<(String, String), FnSymbol>,
    /// Impl methods: (type_name, method_name) -> FnSymbol
    methods: BTreeMap<(String, String), FnSymbol>,
    /// Structs
    structs: BTreeMap<String, StructSymbol>,
    file_structs: BTreeMap<(String, String), StructSymbol>,
    /// Enums
    enums: BTreeMap<String, EnumSymbol>,
    file_enums: BTreeMap<(String, String), EnumSymbol>,
    /// Consts
    consts: BTreeMap<String, ConstSymbol>,
    file_consts: BTreeMap<(String, String), ConstSymbol>,
    /// Custom effects declared on `extern fn`s
    custom_effects: BTreeSet<String>,
}

struct DocState {
    uri: String,
    path: PathBuf,
    text: String,
    entry_prog: Option<Program>,
    checked: Option<CheckedProgram>,
    index: DocIndex,
    source_map: Option<SourceMap>,
    raw_diags: Vec<Diag>,
    lsp_diags: Vec<Json>,
}

// ---------------------------------------------------------------------------
// LSP Server Core
// ---------------------------------------------------------------------------

struct LspServer {
    target: TargetConfig,
    documents: BTreeMap<String, DocState>,
    overlays: BTreeMap<PathBuf, String>,
    shutdown_requested: bool,
}

impl LspServer {
    fn new() -> Self {
        Self {
            target: TargetConfig::default_host(),
            documents: BTreeMap::new(),
            overlays: BTreeMap::new(),
            shutdown_requested: false,
        }
    }

    fn run(&mut self, reader: &mut impl BufRead, writer: &mut impl Write) -> i32 {
        loop {
            let raw = match read_lsp_message(reader) {
                Ok(Some(m)) => m,
                Ok(None) => return 0,
                Err(_) => return 1,
            };
            let msg = match JsonParser::parse(&raw) {
                Ok(v) => v,
                Err(_) => continue,
            };
            let method = msg.get("method").and_then(Json::as_str).unwrap_or("");
            let id = msg.get("id").cloned();
            let params = msg.get("params");

            match method {
                "initialize" => {
                    if let Some(id) = id {
                        let resp = self.handle_initialize(id);
                        let _ = write_lsp_message(writer, &resp);
                    }
                }
                "initialized" => {}
                "shutdown" => {
                    self.shutdown_requested = true;
                    if let Some(id) = id {
                        let resp = jsonrpc_result(id, Json::Null);
                        let _ = write_lsp_message(writer, &resp);
                    }
                }
                "exit" => {
                    return if self.shutdown_requested { 0 } else { 1 };
                }
                "textDocument/didOpen" => {
                    if let Some(p) = params {
                        self.handle_did_open(p, writer);
                    }
                }
                "textDocument/didChange" => {
                    if let Some(p) = params {
                        self.handle_did_change(p, writer);
                    }
                }
                "textDocument/didSave" => {
                    if let Some(p) = params {
                        self.handle_did_save(p, writer);
                    }
                }
                "textDocument/didClose" => {
                    if let Some(p) = params {
                        self.handle_did_close(p, writer);
                    }
                }
                "textDocument/hover" => {
                    if let Some(id) = id {
                        let res = params.map(|p| self.handle_hover(p)).unwrap_or(Json::Null);
                        let _ = write_lsp_message(writer, &jsonrpc_result(id, res));
                    }
                }
                "textDocument/definition" => {
                    if let Some(id) = id {
                        let res = params.map(|p| self.handle_definition(p)).unwrap_or(Json::Null);
                        let _ = write_lsp_message(writer, &jsonrpc_result(id, res));
                    }
                }
                "textDocument/documentSymbol" => {
                    if let Some(id) = id {
                        let res = params
                            .map(|p| self.handle_document_symbol(p))
                            .unwrap_or_else(|| Json::arr(Vec::new()));
                        let _ = write_lsp_message(writer, &jsonrpc_result(id, res));
                    }
                }
                "textDocument/completion" => {
                    if let Some(id) = id {
                        let res = params
                            .map(|p| self.handle_completion(p))
                            .unwrap_or_else(|| Json::arr(Vec::new()));
                        let _ = write_lsp_message(writer, &jsonrpc_result(id, res));
                    }
                }
                "textDocument/codeAction" => {
                    if let Some(id) = id {
                        let res = params
                            .map(|p| self.handle_code_action(p))
                            .unwrap_or_else(|| Json::arr(Vec::new()));
                        let _ = write_lsp_message(writer, &jsonrpc_result(id, res));
                    }
                }
                "textDocument/semanticTokens/full" => {
                    if let Some(id) = id {
                        let res = params
                            .map(|p| self.handle_semantic_tokens_full(p))
                            .unwrap_or_else(|| Json::obj(vec![("data", Json::arr(Vec::new()))]));
                        let _ = write_lsp_message(writer, &jsonrpc_result(id, res));
                    }
                }
                "textDocument/formatting" => {
                    if let Some(id) = id {
                        let res = params
                            .map(|p| self.handle_formatting(p))
                            .unwrap_or_else(|| Json::arr(Vec::new()));
                        let _ = write_lsp_message(writer, &jsonrpc_result(id, res));
                    }
                }
                _ => {
                    if let Some(id) = id {
                        let resp = jsonrpc_error(id, -32601, &format!("method not found: {method}"));
                        let _ = write_lsp_message(writer, &resp);
                    }
                }
            }
        }
    }

    fn handle_initialize(&self, id: Json) -> Json {
        let token_types: Vec<Json> = SEMANTIC_TOKEN_TYPES.iter().map(|s| Json::str(*s)).collect();
        let token_mods: Vec<Json> = SEMANTIC_TOKEN_MODIFIERS.iter().map(|s| Json::str(*s)).collect();

        let capabilities = Json::obj(vec![
            ("positionEncoding", Json::str("utf-16")),
            (
                "textDocumentSync",
                Json::obj(vec![
                    ("openClose", Json::bool(true)),
                    ("change", Json::int(1)), // Full document sync
                    ("save", Json::obj(vec![("includeText", Json::bool(true))])),
                ]),
            ),
            ("hoverProvider", Json::bool(true)),
            ("definitionProvider", Json::bool(true)),
            ("documentSymbolProvider", Json::bool(true)),
            ("documentFormattingProvider", Json::bool(true)),
            (
                "completionProvider",
                Json::obj(vec![(
                    "triggerCharacters",
                    Json::arr(vec![
                        Json::str("."),
                        Json::str(":"),
                        Json::str("@"),
                        Json::str("{"),
                    ]),
                )]),
            ),
            (
                "codeActionProvider",
                Json::obj(vec![("codeActionKinds", Json::arr(vec![Json::str("quickfix")]))]),
            ),
            (
                "semanticTokensProvider",
                Json::obj(vec![
                    (
                        "legend",
                        Json::obj(vec![
                            ("tokenTypes", Json::arr(token_types)),
                            ("tokenModifiers", Json::arr(token_mods)),
                        ]),
                    ),
                    ("full", Json::bool(true)),
                ]),
            ),
        ]);

        jsonrpc_result(
            id,
            Json::obj(vec![
                ("capabilities", capabilities),
                (
                    "serverInfo",
                    Json::obj(vec![
                        ("name", Json::str("flint-lsp")),
                        ("version", Json::str(env!("CARGO_PKG_VERSION"))),
                    ]),
                ),
            ]),
        )
    }

    fn handle_did_open(&mut self, params: &Json, writer: &mut impl Write) {
        let Some(td) = params.get("textDocument") else { return };
        let Some(uri) = td.get("uri").and_then(Json::as_str) else { return };
        let Some(text) = td.get("text").and_then(Json::as_str) else { return };
        self.update_document(uri.to_string(), text.to_string(), writer);
    }

    fn handle_formatting(&self, params: &Json) -> Json {
        let Some(uri) = params
            .get("textDocument")
            .and_then(|td| td.get("uri"))
            .and_then(Json::as_str)
        else {
            return Json::arr(Vec::new());
        };
        let Some(doc) = self.documents.get(uri) else {
            return Json::arr(Vec::new());
        };
        let Ok(formatted) = flint_syntax::fmt::format_source(&doc.text) else {
            return Json::arr(Vec::new());
        };
        if formatted == doc.text {
            return Json::arr(Vec::new());
        }
        let (end_line, end_char) = offset_to_pos(&doc.text, doc.text.len());
        Json::arr(vec![Json::obj(vec![
            ("range", range_json(0, 0, end_line, end_char)),
            ("newText", Json::str(formatted)),
        ])])
    }

    fn handle_did_change(&mut self, params: &Json, writer: &mut impl Write) {
        let Some(td) = params.get("textDocument") else { return };
        let Some(uri) = td.get("uri").and_then(Json::as_str) else { return };
        let Some(changes) = params.get("contentChanges").and_then(Json::as_arr) else { return };
        let Some(last_text) = changes.last().and_then(|c| c.get("text")).and_then(Json::as_str) else {
            return;
        };
        self.update_document(uri.to_string(), last_text.to_string(), writer);
    }

    fn handle_did_save(&mut self, params: &Json, writer: &mut impl Write) {
        let Some(td) = params.get("textDocument") else { return };
        let Some(uri) = td.get("uri").and_then(Json::as_str) else { return };
        let text = if let Some(t) = params.get("text").and_then(Json::as_str) {
            t.to_string()
        } else if let Some(doc) = self.documents.get(uri) {
            doc.text.clone()
        } else {
            return;
        };
        self.update_document(uri.to_string(), text, writer);
    }

    fn handle_did_close(&mut self, params: &Json, writer: &mut impl Write) {
        let Some(td) = params.get("textDocument") else { return };
        let Some(uri) = td.get("uri").and_then(Json::as_str) else { return };
        if let Some(doc) = self.documents.remove(uri) {
            self.overlays.remove(&doc.path);
        }
        let notif = jsonrpc_notification(
            "textDocument/publishDiagnostics",
            Json::obj(vec![
                ("uri", Json::str(uri)),
                ("diagnostics", Json::arr(Vec::new())),
            ]),
        );
        let _ = write_lsp_message(writer, &notif);
    }

    fn update_document(&mut self, uri: String, text: String, writer: &mut impl Write) {
        let path = uri_to_path(&uri);
        self.overlays.insert(path.clone(), text.clone());

        let prev = self.documents.get(&uri);
        let (mut entry_prog, checked, mut index, source_map, raw_diags) =
            self.analyze_document(&uri, &path, &text);

        // If the current keystroke has a transient syntax error, preserve the last good index
        // so hover / go-to-def / completions remain rock-solid while typing.
        if entry_prog.is_none() {
            if let Some(prev_doc) = prev {
                if index.fns.is_empty() && index.structs.is_empty() && index.enums.is_empty() {
                    index = prev_doc.index.clone();
                    entry_prog = prev_doc.entry_prog.clone();
                }
            }
        }

        let lsp_diags: Vec<Json> = raw_diags
            .iter()
            .map(|d| diag_to_lsp(d, &uri, &path, &text, source_map.as_ref(), &index))
            .collect();

        let notif = jsonrpc_notification(
            "textDocument/publishDiagnostics",
            Json::obj(vec![
                ("uri", Json::str(&uri)),
                ("diagnostics", Json::arr(lsp_diags.clone())),
            ]),
        );
        let _ = write_lsp_message(writer, &notif);

        self.documents.insert(
            uri.clone(),
            DocState {
                uri,
                path,
                text,
                entry_prog,
                checked,
                index,
                source_map,
                raw_diags,
                lsp_diags,
            },
        );
    }

    fn analyze_document(
        &self,
        uri: &str,
        path: &Path,
        text: &str,
    ) -> (
        Option<Program>,
        Option<CheckedProgram>,
        DocIndex,
        Option<SourceMap>,
        Vec<Diag>,
    ) {
        match load_program_with_overlay_map(path, text, &self.overlays, self.target, &[]) {
            Ok(ws) => {
                let index = build_doc_index(uri, text, Some(&ws), None);
                let entry_prog = ws
                    .files
                    .iter()
                    .find(|f| f.path == ws.entry_path)
                    .map(|f| f.program.clone())
                    .or_else(|| parse(text).ok());
                let sm = ws.source_map;
                match check_for_target(&ws.program, self.target) {
                    Ok(checked) => {
                        let diags = match verify_program(&ws.program, None) {
                            Ok(r) => {
                                let mut ds = flint_proof::verify_compiled_generic_coverage(
                                    &ws.program,
                                    &r,
                                    &checked.fn_origins,
                                );
                                ds.extend(r.warnings);
                                ds
                            }
                            Err(ds) => ds,
                        };
                        (entry_prog, Some(checked), index, Some(sm), diags)
                    }
                    Err(diags) => (entry_prog, None, index, Some(sm), diags),
                }
            }
            Err(load_err) => {
                // If an import failed (F102) or syntax error occurred mid-edit (F101), try standalone
                // parse and a byte-offset-preserving tolerant parse (blanking dangling `.` / `::`)
                // so document symbols, hover, and dot/path completions work seamlessly mid-keystroke!
                let standalone = parse(text).ok().or_else(|| {
                    let sanitized = sanitize_for_tolerant_parse(text);
                    parse(&sanitized).ok()
                });
                let index = build_doc_index(uri, text, None, standalone.as_ref());
                let sm = if load_err.source_map.is_empty() {
                    None
                } else {
                    Some(load_err.source_map)
                };
                (standalone, None, index, sm, vec![load_err.diag])
            }
        }
    }

    // -----------------------------------------------------------------------
    // Code Actions (`textDocument/codeAction`)
    // -----------------------------------------------------------------------

    fn handle_code_action(&self, params: &Json) -> Json {
        let Some(uri) = params
            .get("textDocument")
            .and_then(|td| td.get("uri"))
            .and_then(Json::as_str)
        else {
            return Json::arr(Vec::new());
        };
        let Some(doc) = self.documents.get(uri) else {
            return Json::arr(Vec::new());
        };

        // Respect `context.only` filter if client specifically excluded `"quickfix"`.
        if let Some(only) = params
            .get("context")
            .and_then(|c| c.get("only"))
            .and_then(Json::as_arr)
        {
            if !only.is_empty()
                && !only.iter().any(|k| {
                    k.as_str().is_some_and(|s| s == "quickfix" || s.starts_with("quickfix."))
                })
            {
                return Json::arr(Vec::new());
            }
        }

        let req_range = params.get("range").and_then(|r| extract_lsp_range(r, &doc.text));

        let mut actions = Vec::new();
        for (i, diag) in doc.raw_diags.iter().enumerate() {
            let Some(sugg) = &diag.suggestion else { continue };
            let local_diag_span = doc
                .source_map
                .as_ref()
                .and_then(|sm| sm.lookup_span(diag.span))
                .map(|(_, sp)| sp)
                .unwrap_or(diag.span);
            if let Some((req_start, req_end)) = req_range {
                if !spans_overlap_or_same_line(&doc.text, local_diag_span, req_start, req_end) {
                    continue;
                }
            }
            let (target_uri, edit_range) = if let Some((sf, local_sugg_span)) =
                doc.source_map.as_ref().and_then(|sm| sm.lookup_span(sugg.span))
            {
                let u = if sf.base_offset == 0 {
                    doc.uri.clone()
                } else {
                    path_to_uri(Path::new(&sf.path))
                };
                (u, span_to_exact_range(&sf.src, local_sugg_span))
            } else {
                (doc.uri.clone(), span_to_exact_range(&doc.text, sugg.span))
            };
            let text_edit = Json::obj(vec![
                ("range", edit_range),
                ("newText", Json::str(&sugg.replacement)),
            ]);
            let changes = Json::Obj(vec![(target_uri, Json::arr(vec![text_edit]))]);
            let workspace_edit = Json::obj(vec![("changes", changes)]);
            let diag_arr = doc
                .lsp_diags
                .get(i)
                .map(|d| vec![d.clone()])
                .unwrap_or_default();

            actions.push(Json::obj(vec![
                ("title", Json::str(&sugg.message)),
                ("kind", Json::str("quickfix")),
                (
                    "isPreferred",
                    Json::bool(sugg.applicability == Applicability::MachineApplicable),
                ),
                ("diagnostics", Json::arr(diag_arr)),
                ("edit", workspace_edit),
            ]));
        }

        Json::arr(actions)
    }

    // -----------------------------------------------------------------------
    // Hover (`textDocument/hover`)
    // -----------------------------------------------------------------------

    fn handle_hover(&self, params: &Json) -> Json {
        let Some((doc, offset)) = self.doc_and_offset(params) else {
            return Json::Null;
        };
        let Some((word, word_span)) = ident_at_offset(&doc.text, offset) else {
            return Json::Null;
        };

        // 1. `@attribute`
        if word_span.start > 0 && doc.text.as_bytes()[word_span.start - 1] == b'@' {
            if let Some(md) = attr_hover_doc(&word) {
                return hover_response(
                    &md,
                    span_to_exact_range(&doc.text, Span::new(word_span.start - 1, word_span.end)),
                );
            }
        }

        // 2. Effect inside `with { ... }` or `provide { ... }`
        if is_inside_effect_braces(&doc.text, word_span.start) {
            if let Some(md) = effect_hover_doc(&word) {
                return hover_response(&md, span_to_exact_range(&doc.text, word_span));
            }
        }

        let locals = collect_locals_at(doc, offset);

        // 3. Dot-access `receiver.member`
        if let Some(recv_expr) = dot_receiver_before(&doc.text, word_span.start) {
            if let Some(recv_ty) = resolve_expr_type_text(&recv_expr, &locals, &doc.index) {
                let base_ty = strip_type_wrappers(&recv_ty);
                // Struct field
                if let Some(s) = doc.index.structs.get(base_ty) {
                    if let Some((fname, fty, _)) = s.fields.iter().find(|(n, _, _)| n == &word) {
                        let md = format!("```flint\n{}.{fname}: {fty}\n```", s.name);
                        return hover_response(&md, span_to_exact_range(&doc.text, word_span));
                    }
                }
                // Impl method
                if let Some(m) = doc.index.methods.get(&(base_ty.to_string(), word.clone())) {
                    let md = format_fn_hover(m, doc.checked.as_ref());
                    return hover_response(&md, span_to_exact_range(&doc.text, word_span));
                }
                // Builtin methods on Buf/Slice/SIMD/Target/Cpu
                if let Some(md) = builtin_method_hover(&recv_ty, &word) {
                    return hover_response(&md, span_to_exact_range(&doc.text, word_span));
                }
            }
            if recv_expr == "Target" || recv_expr == "Cpu" {
                if let Some(md) = builtin_method_hover(&recv_expr, &word) {
                    return hover_response(&md, span_to_exact_range(&doc.text, word_span));
                }
            }
        }

        // 4. Path access `Prefix::member`
        if let Some(prefix) = colon_prefix_before(&doc.text, word_span.start) {
            // Qualified import alias
            if let Some(target_uri) = doc.index.alias_uris.get(&prefix) {
                if let Some(f) = doc.index.file_fns.get(&(target_uri.clone(), word.clone())) {
                    return hover_response(
                        &format_fn_hover(f, doc.checked.as_ref()),
                        span_to_exact_range(&doc.text, word_span),
                    );
                }
                if let Some(s) = doc.index.file_structs.get(&(target_uri.clone(), word.clone())) {
                    return hover_response(
                        &format_struct_hover(s, doc.checked.as_ref()),
                        span_to_exact_range(&doc.text, word_span),
                    );
                }
                if let Some(e) = doc.index.file_enums.get(&(target_uri.clone(), word.clone())) {
                    return hover_response(
                        &format_enum_hover(e),
                        span_to_exact_range(&doc.text, word_span),
                    );
                }
                if let Some(c) = doc.index.file_consts.get(&(target_uri.clone(), word.clone())) {
                    return hover_response(
                        &format_const_hover(c),
                        span_to_exact_range(&doc.text, word_span),
                    );
                }
            }
            // Impl associated fn
            if let Some(m) = doc.index.methods.get(&(prefix.clone(), word.clone())) {
                return hover_response(
                    &format_fn_hover(m, doc.checked.as_ref()),
                    span_to_exact_range(&doc.text, word_span),
                );
            }
            // Enum variant
            if let Some(e) = doc.index.enums.get(&prefix) {
                if let Some((vname, payload, _)) = e.variants.iter().find(|(n, _, _)| n == &word) {
                    let md = match payload {
                        Some(p) => format!("```flint\n{}::{vname}({p})\n```", e.name),
                        None => format!("```flint\n{}::{vname}\n```", e.name),
                    };
                    return hover_response(&md, span_to_exact_range(&doc.text, word_span));
                }
            }
            // Builtin static methods (`u8xN::splat`, `f32xN::load`, `Buf<T>::new`, `BufU8::zeros`)
            if let Some(md) = builtin_assoc_hover(&prefix, &word) {
                return hover_response(&md, span_to_exact_range(&doc.text, word_span));
            }
        }

        // 5. Local variable or parameter in scope
        if let Some(local) = locals.iter().rev().find(|l| l.name == word) {
            let md = format!("```flint\n{} {}: {}\n```", local.mode_label, local.name, local.ty);
            return hover_response(&md, span_to_exact_range(&doc.text, word_span));
        }

        // 6. Top-level function, struct, enum, const
        if let Some(f) = doc.index.fns.get(&word) {
            return hover_response(
                &format_fn_hover(f, doc.checked.as_ref()),
                span_to_exact_range(&doc.text, word_span),
            );
        }
        if let Some(s) = doc.index.structs.get(&word) {
            return hover_response(
                &format_struct_hover(s, doc.checked.as_ref()),
                span_to_exact_range(&doc.text, word_span),
            );
        }
        if let Some(e) = doc.index.enums.get(&word) {
            return hover_response(
                &format_enum_hover(e),
                span_to_exact_range(&doc.text, word_span),
            );
        }
        if let Some(c) = doc.index.consts.get(&word) {
            return hover_response(
                &format_const_hover(c),
                span_to_exact_range(&doc.text, word_span),
            );
        }

        // 7. Builtin functions, types, effects
        if let Some(md) = builtin_ident_hover(&word) {
            return hover_response(&md, span_to_exact_range(&doc.text, word_span));
        }

        Json::Null
    }

    // -----------------------------------------------------------------------
    // Go-to-Definition (`textDocument/definition`)
    // -----------------------------------------------------------------------

    fn handle_definition(&self, params: &Json) -> Json {
        let Some((doc, offset)) = self.doc_and_offset(params) else {
            return Json::Null;
        };

        // 1. Clicking inside a `use "..."` statement jumps to the imported file!
        for (use_span, target_uri, _) in &doc.index.imports {
            if offset >= use_span.start && offset <= use_span.end {
                return Json::obj(vec![
                    ("uri", Json::str(target_uri)),
                    ("range", range_json(0, 0, 0, 0)),
                ]);
            }
        }

        let Some((word, word_span)) = ident_at_offset(&doc.text, offset) else {
            return Json::Null;
        };

        let locals = collect_locals_at(doc, offset);

        // 2. Dot-access `receiver.member` -> struct field or `impl` method
        if let Some(recv_expr) = dot_receiver_before(&doc.text, word_span.start) {
            if let Some(recv_ty) = resolve_expr_type_text(&recv_expr, &locals, &doc.index) {
                let base_ty = strip_type_wrappers(&recv_ty);
                if let Some(s) = doc.index.structs.get(base_ty) {
                    if let Some((_, _, fspan)) = s.fields.iter().find(|(n, _, _)| n == &word) {
                        return location_for_span(&s.uri, *fspan, &doc.index, &doc.text);
                    }
                }
                if let Some(m) = doc.index.methods.get(&(base_ty.to_string(), word.clone())) {
                    return location_for_span(&m.uri, m.name_span, &doc.index, &doc.text);
                }
            }
        }

        // 3. Path access `Prefix::member` -> aliased module item, `impl` method, or enum variant
        if let Some(prefix) = colon_prefix_before(&doc.text, word_span.start) {
            if let Some(target_uri) = doc.index.alias_uris.get(&prefix) {
                if let Some(f) = doc.index.file_fns.get(&(target_uri.clone(), word.clone())) {
                    return location_for_span(&f.uri, f.name_span, &doc.index, &doc.text);
                }
                if let Some(s) = doc.index.file_structs.get(&(target_uri.clone(), word.clone())) {
                    return location_for_span(&s.uri, s.name_span, &doc.index, &doc.text);
                }
                if let Some(e) = doc.index.file_enums.get(&(target_uri.clone(), word.clone())) {
                    return location_for_span(&e.uri, e.name_span, &doc.index, &doc.text);
                }
                if let Some(c) = doc.index.file_consts.get(&(target_uri.clone(), word.clone())) {
                    return location_for_span(&c.uri, c.span, &doc.index, &doc.text);
                }
            }
            if let Some(m) = doc.index.methods.get(&(prefix.clone(), word.clone())) {
                return location_for_span(&m.uri, m.name_span, &doc.index, &doc.text);
            }
            if let Some(e) = doc.index.enums.get(&prefix) {
                if let Some((_, _, vspan)) = e.variants.iter().find(|(n, _, _)| n == &word) {
                    return location_for_span(&e.uri, *vspan, &doc.index, &doc.text);
                }
            }
        }

        // 4. Local variable or parameter
        if let Some(local) = locals.iter().rev().find(|l| l.name == word) {
            return Json::obj(vec![
                ("uri", Json::str(&doc.uri)),
                ("range", span_to_exact_range(&doc.text, local.span)),
            ]);
        }

        // 5. Top-level fn, struct, enum, const (entry file + imported files)
        if let Some(f) = doc.index.fns.get(&word) {
            return location_for_span(&f.uri, f.name_span, &doc.index, &doc.text);
        }
        if let Some(s) = doc.index.structs.get(&word) {
            return location_for_span(&s.uri, s.name_span, &doc.index, &doc.text);
        }
        if let Some(e) = doc.index.enums.get(&word) {
            return location_for_span(&e.uri, e.name_span, &doc.index, &doc.text);
        }
        if let Some(c) = doc.index.consts.get(&word) {
            return location_for_span(&c.uri, c.span, &doc.index, &doc.text);
        }
        // Fallback: method name in impl blocks
        for ((_, mname), m) in &doc.index.methods {
            if mname == &word {
                return location_for_span(&m.uri, m.name_span, &doc.index, &doc.text);
            }
        }

        Json::Null
    }

    // -----------------------------------------------------------------------
    // Document Symbols (`textDocument/documentSymbol`)
    // -----------------------------------------------------------------------

    fn handle_document_symbol(&self, params: &Json) -> Json {
        let Some(uri) = params
            .get("textDocument")
            .and_then(|td| td.get("uri"))
            .and_then(Json::as_str)
        else {
            return Json::arr(Vec::new());
        };
        let Some(doc) = self.documents.get(uri) else {
            return Json::arr(Vec::new());
        };
        let Some(prog) = &doc.entry_prog else {
            return Json::arr(Vec::new());
        };

        let mut out = Vec::new();
        for item in &prog.items {
            match item {
                Item::Fn(f) => {
                    let sel = clamp_span_inside(f.name_span, f.span);
                    out.push(Json::obj(vec![
                        ("name", Json::str(&f.name)),
                        ("detail", Json::str(format_fn_decl_sig(f, None))),
                        ("kind", Json::int(12)), // Function
                        ("range", span_to_exact_range(&doc.text, f.span)),
                        ("selectionRange", span_to_exact_range(&doc.text, sel)),
                    ]));
                }
                Item::Theorem(t) => {
                    let sel = clamp_span_inside(t.name_span, t.span);
                    out.push(Json::obj(vec![
                        ("name", Json::str(&t.name)),
                        ("detail", Json::str(format_theorem_decl_sig(t))),
                        ("kind", Json::int(12)), // Function
                        ("range", span_to_exact_range(&doc.text, t.span)),
                        ("selectionRange", span_to_exact_range(&doc.text, sel)),
                    ]));
                }
                Item::ExternFn(ef) => {
                    let sel = clamp_span_inside(ef.name_span, ef.span);
                    out.push(Json::obj(vec![
                        ("name", Json::str(&ef.name)),
                        ("detail", Json::str(format_extern_fn_sig(ef))),
                        ("kind", Json::int(12)), // Function
                        ("range", span_to_exact_range(&doc.text, ef.span)),
                        ("selectionRange", span_to_exact_range(&doc.text, sel)),
                    ]));
                }
                Item::Struct(s) => {
                    let sel = clamp_span_inside(s.name_span, s.span);
                    let children: Vec<Json> = s
                        .fields
                        .iter()
                        .map(|(fname, fty, fspan)| {
                            let fsel = clamp_span_inside(*fspan, s.span);
                            Json::obj(vec![
                                ("name", Json::str(fname)),
                                ("detail", Json::str(fmt_type_expr(fty))),
                                ("kind", Json::int(8)), // Field
                                ("range", span_to_exact_range(&doc.text, fsel)),
                                ("selectionRange", span_to_exact_range(&doc.text, fsel)),
                            ])
                        })
                        .collect();
                    out.push(Json::obj(vec![
                        ("name", Json::str(&s.name)),
                        (
                            "detail",
                            Json::str(if s.is_linear { "linear struct" } else { "struct" }),
                        ),
                        ("kind", Json::int(23)), // Struct
                        ("range", span_to_exact_range(&doc.text, s.span)),
                        ("selectionRange", span_to_exact_range(&doc.text, sel)),
                        ("children", Json::arr(children)),
                    ]));
                }
                Item::Enum(e) => {
                    let sel = clamp_span_inside(e.name_span, e.span);
                    let children: Vec<Json> = e
                        .variants
                        .iter()
                        .map(|v| {
                            let vsel = clamp_span_inside(v.span, e.span);
                            let detail = if v.payloads.is_empty() {
                                String::new()
                            } else {
                                v.payloads.iter().map(fmt_type_expr).collect::<Vec<_>>().join(", ")
                            };
                            Json::obj(vec![
                                ("name", Json::str(&v.name)),
                                ("detail", Json::str(detail)),
                                ("kind", Json::int(22)), // EnumMember
                                ("range", span_to_exact_range(&doc.text, vsel)),
                                ("selectionRange", span_to_exact_range(&doc.text, vsel)),
                            ])
                        })
                        .collect();
                    out.push(Json::obj(vec![
                        ("name", Json::str(&e.name)),
                        ("detail", Json::str("enum")),
                        ("kind", Json::int(10)), // Enum
                        ("range", span_to_exact_range(&doc.text, e.span)),
                        ("selectionRange", span_to_exact_range(&doc.text, sel)),
                        ("children", Json::arr(children)),
                    ]));
                }
                Item::Impl(imp) => {
                    let children: Vec<Json> = imp
                        .methods
                        .iter()
                        .map(|m| {
                            let mrange = clamp_span_inside(m.span, imp.span);
                            let msel = clamp_span_inside(m.name_span, mrange);
                            Json::obj(vec![
                                ("name", Json::str(&m.name)),
                                ("detail", Json::str(format_fn_decl_sig(m, Some(&imp.type_name)))),
                                ("kind", Json::int(6)), // Method
                                ("range", span_to_exact_range(&doc.text, mrange)),
                                ("selectionRange", span_to_exact_range(&doc.text, msel)),
                            ])
                        })
                        .collect();
                    out.push(Json::obj(vec![
                        ("name", Json::str(format!("impl {}", imp.type_name))),
                        ("kind", Json::int(5)), // Class
                        ("range", span_to_exact_range(&doc.text, imp.span)),
                        ("selectionRange", span_to_exact_range(&doc.text, imp.span)),
                        ("children", Json::arr(children)),
                    ]));
                }
                Item::Const(c) => {
                    out.push(Json::obj(vec![
                        ("name", Json::str(&c.name)),
                        ("detail", Json::str(fmt_type_expr(&c.ty))),
                        ("kind", Json::int(14)), // Constant
                        ("range", span_to_exact_range(&doc.text, c.span)),
                        ("selectionRange", span_to_exact_range(&doc.text, c.span)),
                    ]));
                }
                Item::Test(t) => {
                    out.push(Json::obj(vec![
                        ("name", Json::str(format!("test \"{}\"", t.name))),
                        ("kind", Json::int(12)), // Function
                        ("range", span_to_exact_range(&doc.text, t.span)),
                        ("selectionRange", span_to_exact_range(&doc.text, t.span)),
                    ]));
                }
                Item::Use { .. } | Item::Link(_) => {}
            }
        }
        Json::arr(out)
    }

    // -----------------------------------------------------------------------
    // Context-Aware Completion (`textDocument/completion`)
    // -----------------------------------------------------------------------

    fn handle_completion(&self, params: &Json) -> Json {
        let Some((doc, offset)) = self.doc_and_offset(params) else {
            return Json::arr(Vec::new());
        };
        let prefix = typed_ident_prefix(&doc.text, offset);
        let ident_start = offset - prefix.len();
        let mut items: Vec<Json> = Vec::new();
        let mut seen: BTreeSet<String> = BTreeSet::new();

        let push_item = |items: &mut Vec<Json>,
                         seen: &mut BTreeSet<String>,
                         label: &str,
                         kind: i64,
                         detail: &str,
                         doc_md: Option<&str>| {
            if !prefix.is_empty()
                && !label
                    .to_ascii_lowercase()
                    .starts_with(&prefix.to_ascii_lowercase())
            {
                return;
            }
            if !seen.insert(label.to_string()) {
                return;
            }
            let mut entries = vec![
                ("label", Json::str(label)),
                ("kind", Json::int(kind)),
                ("detail", Json::str(detail)),
            ];
            if let Some(d) = doc_md {
                entries.push((
                    "documentation",
                    Json::obj(vec![("kind", Json::str("markdown")), ("value", Json::str(d))]),
                ));
            }
            items.push(Json::obj(entries));
        };

        // 1. Attribute completion after `@`
        if ident_start > 0 && doc.text.as_bytes()[ident_start - 1] == b'@' {
            for (name, detail, desc) in ATTRIBUTE_COMPLETIONS {
                push_item(&mut items, &mut seen, name, 14, detail, Some(desc));
            }
            return Json::arr(items);
        }

        // 2. Effect completion inside `with { ... }` or `provide { ... }`
        if is_inside_effect_braces(&doc.text, ident_start) {
            for (eff, desc) in BUILTIN_EFFECT_DOCS {
                push_item(&mut items, &mut seen, eff, 23, "algebraic effect", Some(desc));
            }
            for eff in &doc.index.custom_effects {
                push_item(&mut items, &mut seen, eff, 23, "custom extern effect", None);
            }
            return Json::arr(items);
        }

        let locals = collect_locals_at(doc, offset);

        // 3. Dot-completion: `receiver.`
        if let Some(recv_expr) = dot_receiver_before(&doc.text, ident_start) {
            if recv_expr == "Target" {
                for (m, det, d) in TARGET_MEMBERS {
                    push_item(&mut items, &mut seen, m, 5, det, Some(d));
                }
                return Json::arr(items);
            }
            if recv_expr == "Cpu" {
                for (m, det, d) in CPU_MEMBERS {
                    push_item(&mut items, &mut seen, m, 2, det, Some(d));
                }
                return Json::arr(items);
            }
            if let Some(recv_ty) = resolve_expr_type_text(&recv_expr, &locals, &doc.index) {
                let base_ty = strip_type_wrappers(&recv_ty);
                // Struct fields
                if let Some(s) = doc.index.structs.get(base_ty) {
                    for (fname, fty, _) in &s.fields {
                        push_item(&mut items, &mut seen, fname, 5, fty, None); // Field = 5
                    }
                }
                // Impl methods
                for ((tname, mname), m) in &doc.index.methods {
                    if tname == base_ty {
                        push_item(&mut items, &mut seen, mname, 2, &m.signature, m.doc.as_deref());
                    }
                }
                // Buf<T> / Slice<T> / str / SIMD methods
                if recv_ty.starts_with("Buf<") || recv_ty.starts_with("Buf") {
                    for (m, det, d) in BUF_METHODS {
                        push_item(&mut items, &mut seen, m, 2, det, Some(d));
                    }
                    if recv_ty == "Buf<u8>" || recv_ty == "BufU8" {
                        for (m, det, d) in WIDE_BYTE_LOAD_METHODS {
                            push_item(&mut items, &mut seen, m, 2, det, Some(d));
                        }
                        for (m, det, d) in WIDE_BYTE_STORE_METHODS {
                            push_item(&mut items, &mut seen, m, 2, det, Some(d));
                        }
                    }
                } else if recv_ty.starts_with("Slice<") || recv_ty == "str" || recv_ty == "Str" {
                    for (m, det, d) in SLICE_METHODS {
                        push_item(&mut items, &mut seen, m, 2, det, Some(d));
                    }
                    if recv_ty == "Slice<u8>" || recv_ty == "str" || recv_ty == "Str" {
                        for (m, det, d) in WIDE_BYTE_LOAD_METHODS {
                            push_item(&mut items, &mut seen, m, 2, det, Some(d));
                        }
                    }
                } else if is_u8_simd_ty(&recv_ty) {
                    for (m, det, d) in U8_SIMD_METHODS {
                        push_item(&mut items, &mut seen, m, 2, det, Some(d));
                    }
                } else if is_float_simd_ty(&recv_ty) {
                    for (m, det, d) in FLOAT_SIMD_METHODS {
                        push_item(&mut items, &mut seen, m, 2, det, Some(d));
                    }
                }
                if !items.is_empty() {
                    return Json::arr(items);
                }
            }
            // Fallback dot completions when receiver type cannot be statically deduced mid-edit
            for (m, det, d) in SLICE_METHODS {
                push_item(&mut items, &mut seen, m, 2, det, Some(d));
            }
            for (m, det, d) in BUF_METHODS {
                push_item(&mut items, &mut seen, m, 2, det, Some(d));
            }
            return Json::arr(items);
        }

        // 4. Path completion: `Prefix::`
        if let Some(col_prefix) = colon_prefix_before(&doc.text, ident_start) {
            if let Some(target_uri) = doc.index.alias_uris.get(&col_prefix) {
                for ((u, name), f) in &doc.index.file_fns {
                    if u == target_uri {
                        push_item(&mut items, &mut seen, name, 3, &f.signature, f.doc.as_deref());
                    }
                }
                for ((u, name), s) in &doc.index.file_structs {
                    if u == target_uri {
                        let det = if s.is_linear { "linear struct" } else { "struct" };
                        push_item(&mut items, &mut seen, name, 22, det, s.doc.as_deref());
                    }
                }
                for ((u, name), e) in &doc.index.file_enums {
                    if u == target_uri {
                        push_item(&mut items, &mut seen, name, 13, "enum", e.doc.as_deref());
                    }
                }
                for ((u, name), c) in &doc.index.file_consts {
                    if u == target_uri {
                        push_item(&mut items, &mut seen, name, 21, &c.ty, c.doc.as_deref());
                    }
                }
                return Json::arr(items);
            }
            if let Some(e) = doc.index.enums.get(&col_prefix) {
                for (vname, payload, _) in &e.variants {
                    let det = payload
                        .as_ref()
                        .map(|p| format!("{}::{vname}({p})", e.name))
                        .unwrap_or_else(|| format!("{}::{vname}", e.name));
                    push_item(&mut items, &mut seen, vname, 20, &det, None); // EnumMember = 20
                }
                return Json::arr(items);
            }
            if col_prefix.starts_with("Buf<") || col_prefix.starts_with("Buf") {
                for (m, det, d) in BUF_ASSOC_FNS {
                    push_item(&mut items, &mut seen, m, 3, det, Some(d));
                }
                return Json::arr(items);
            }
            if is_u8_simd_ty(&col_prefix) || is_float_simd_ty(&col_prefix) {
                for (m, det, d) in SIMD_ASSOC_FNS {
                    push_item(&mut items, &mut seen, m, 3, det, Some(d));
                }
                return Json::arr(items);
            }
            for ((tname, mname), m) in &doc.index.methods {
                if tname == &col_prefix {
                    push_item(&mut items, &mut seen, mname, 3, &m.signature, m.doc.as_deref());
                }
            }
            return Json::arr(items);
        }

        // 5. General identifier completion: locals, items, types, builtins, keywords
        for local in locals.iter().rev() {
            push_item(&mut items, &mut seen, &local.name, 6, &local.ty, None); // Variable = 6
        }
        for (name, f) in &doc.index.fns {
            push_item(&mut items, &mut seen, name, 3, &f.signature, f.doc.as_deref());
        }
        for (name, s) in &doc.index.structs {
            let det = if s.is_linear { "linear struct" } else { "struct" };
            push_item(&mut items, &mut seen, name, 22, det, s.doc.as_deref());
        }
        for (name, e) in &doc.index.enums {
            push_item(&mut items, &mut seen, name, 13, "enum", e.doc.as_deref());
        }
        for (name, c) in &doc.index.consts {
            push_item(&mut items, &mut seen, name, 21, &c.ty, c.doc.as_deref());
        }
        for alias in doc.index.alias_uris.keys() {
            push_item(&mut items, &mut seen, alias, 9, "module alias", None);
        }
        for (ty, desc) in BUILTIN_TYPE_DOCS {
            push_item(&mut items, &mut seen, ty, 7, "type", Some(desc));
        }
        for (bfn, sig, desc) in BUILTIN_FN_DOCS {
            push_item(&mut items, &mut seen, bfn, 3, sig, Some(desc));
        }
        for kw in FLINT_KEYWORDS {
            push_item(&mut items, &mut seen, kw, 14, "keyword", None);
        }

        Json::arr(items)
    }

    // -----------------------------------------------------------------------
    // Semantic Tokens (`textDocument/semanticTokens/full`)
    // -----------------------------------------------------------------------

    fn handle_semantic_tokens_full(&self, params: &Json) -> Json {
        let Some(uri) = params
            .get("textDocument")
            .and_then(|td| td.get("uri"))
            .and_then(Json::as_str)
        else {
            return Json::obj(vec![("data", Json::arr(Vec::new()))]);
        };
        let Some(doc) = self.documents.get(uri) else {
            return Json::obj(vec![("data", Json::arr(Vec::new()))]);
        };
        let data = compute_semantic_tokens(&doc.text, &doc.index, doc.entry_prog.as_ref());
        Json::obj(vec![(
            "data",
            Json::arr(data.into_iter().map(Json::u32).collect()),
        )])
    }

    fn doc_and_offset(&self, params: &Json) -> Option<(&DocState, usize)> {
        let uri = params
            .get("textDocument")
            .and_then(|td| td.get("uri"))
            .and_then(Json::as_str)?;
        let pos = params.get("position")?;
        let line = pos.get("line").and_then(Json::as_u32)?;
        let character = pos.get("character").and_then(Json::as_u32)?;
        let doc = self.documents.get(uri)?;
        let offset = pos_to_offset(&doc.text, line, character);
        Some((doc, offset))
    }
}

fn jsonrpc_result(id: Json, result: Json) -> Json {
    Json::obj(vec![
        ("jsonrpc", Json::str("2.0")),
        ("id", id),
        ("result", result),
    ])
}

fn jsonrpc_error(id: Json, code: i64, message: &str) -> Json {
    Json::obj(vec![
        ("jsonrpc", Json::str("2.0")),
        ("id", id),
        (
            "error",
            Json::obj(vec![
                ("code", Json::int(code)),
                ("message", Json::str(message)),
            ]),
        ),
    ])
}

fn jsonrpc_notification(method: &str, params: Json) -> Json {
    Json::obj(vec![
        ("jsonrpc", Json::str("2.0")),
        ("method", Json::str(method)),
        ("params", params),
    ])
}

// ---------------------------------------------------------------------------
// Diagnostics Mapping (`Diag` -> LSP `Diagnostic` + `relatedInformation`)
// ---------------------------------------------------------------------------

fn diag_to_lsp(
    diag: &Diag,
    entry_uri: &str,
    _entry_path: &Path,
    entry_src: &str,
    source_map: Option<&SourceMap>,
    index: &DocIndex,
) -> Json {
    let severity = match diag.level {
        DiagLevel::Error => 1,
        DiagLevel::Warning => 2,
    };

    let mut message = diag.message.clone();
    if let Some(pl) = diag
        .labels
        .iter()
        .find(|l| l.style == LabelStyle::Primary && !l.message.is_empty())
    {
        if !message.contains(&pl.message) {
            message.push_str(&format!(" ({})", pl.message));
        }
    }
    for note in diag.notes.iter() {
        message.push_str(&format!("\nnote: {note}"));
    }
    for help in diag.helps.iter() {
        message.push_str(&format!("\nhelp: {help}"));
    }

    let mut related = Vec::new();

    // Resolve primary span through SourceMap (entry file is always registered at base_offset == 0).
    let primary_range = if let Some((sf, local_sp)) =
        source_map.and_then(|sm| sm.lookup_span(diag.span))
    {
        if sf.base_offset == 0 {
            span_to_diag_range(entry_src, local_sp)
        } else {
            let target_uri = path_to_uri(Path::new(&sf.path));
            related.push(Json::obj(vec![
                (
                    "location",
                    Json::obj(vec![
                        ("uri", Json::str(&target_uri)),
                        ("range", span_to_diag_range(&sf.src, local_sp)),
                    ]),
                ),
                ("message", Json::str(&diag.message)),
            ]));
            let (ln, col) = local_sp.line_col(&sf.src);
            message = format!("{}:{ln}:{col}: {message}", sf.path);
            let anchor = index
                .imports
                .iter()
                .find(|(_, u, _)| u == &target_uri)
                .map(|(sp, _, _)| *sp)
                .unwrap_or_default();
            span_to_diag_range(entry_src, anchor)
        }
    } else {
        span_to_diag_range(entry_src, diag.span)
    };

    for lbl in &diag.labels {
        if lbl.style != LabelStyle::Secondary {
            continue;
        }
        let (target_uri, target_range) = if let Some((sf, local_sp)) =
            source_map.and_then(|sm| sm.lookup_span(lbl.span))
        {
            let u = if sf.base_offset == 0 {
                entry_uri.to_string()
            } else {
                path_to_uri(Path::new(&sf.path))
            };
            (u, span_to_diag_range(&sf.src, local_sp))
        } else {
            let (u, s) = resolve_label_source(lbl, entry_uri, entry_src, index);
            (u.to_string(), span_to_diag_range(s, lbl.span))
        };
        related.push(Json::obj(vec![
            (
                "location",
                Json::obj(vec![("uri", Json::str(&target_uri)), ("range", target_range)]),
            ),
            ("message", Json::str(&lbl.message)),
        ]));
    }

    let mut entries = vec![
        ("range", primary_range),
        ("severity", Json::int(severity)),
        ("code", Json::str(diag.code)),
        ("source", Json::str("flint")),
        ("message", Json::str(message)),
    ];
    if !related.is_empty() {
        entries.push(("relatedInformation", Json::arr(related)));
    }
    Json::obj(entries)
}

fn resolve_label_source<'a>(
    lbl: &flint_core::Label,
    entry_uri: &'a str,
    entry_src: &'a str,
    index: &'a DocIndex,
) -> (&'a str, &'a str) {
    if let Some(ref fpath) = lbl.file {
        let u = path_to_uri(Path::new(fpath));
        if let Some((k, v)) = index.file_sources.get_key_value(&u) {
            return (k.as_str(), v.as_str());
        }
    }
    // Check if the label mentions a struct/fn defined in an imported file.
    if let Some(rest) = lbl.message.strip_prefix("struct `") {
        if let Some((sname, _)) = rest.split_once('`') {
            if let Some(s) = index.structs.get(sname) {
                if let Some((k, v)) = index.file_sources.get_key_value(&s.uri) {
                    return (k.as_str(), v.as_str());
                }
            }
        }
    }
    if let Some(rest) = lbl.message.strip_prefix("function `") {
        if let Some((fname, _)) = rest.split_once('`') {
            if let Some(f) = index.fns.get(fname) {
                if let Some((k, v)) = index.file_sources.get_key_value(&f.uri) {
                    return (k.as_str(), v.as_str());
                }
            }
        }
    }
    (entry_uri, entry_src)
}

fn extract_lsp_range(r: &Json, src: &str) -> Option<(usize, usize)> {
    let s = r.get("start")?;
    let e = r.get("end")?;
    let sl = s.get("line").and_then(Json::as_u32)?;
    let sc = s.get("character").and_then(Json::as_u32)?;
    let el = e.get("line").and_then(Json::as_u32)?;
    let ec = e.get("character").and_then(Json::as_u32)?;
    Some((pos_to_offset(src, sl, sc), pos_to_offset(src, el, ec)))
}

fn spans_overlap_or_same_line(src: &str, diag_span: Span, req_start: usize, req_end: usize) -> bool {
    if diag_span.start <= req_end && req_start <= diag_span.end {
        return true;
    }
    let (dl_start, _) = offset_to_pos(src, diag_span.start);
    let (dl_end, _) = offset_to_pos(src, diag_span.end);
    let (rl_start, _) = offset_to_pos(src, req_start);
    let (rl_end, _) = offset_to_pos(src, req_end);
    dl_start <= rl_end && rl_start <= dl_end
}

/// Byte-offset-preserving sanitizer for mid-edit tolerant parsing:
/// blanks dangling `.` or `::` (at end-of-line / before `}` / `;` / EOF) with ASCII spaces
/// so the real Flint parser recovers structs, impls, functions, and local `let` bindings
/// at identical byte offsets while the user is actively typing a member completion.
fn sanitize_for_tolerant_parse(src: &str) -> String {
    let mut bytes = src.as_bytes().to_vec();
    let n = bytes.len();
    let mut i = 0usize;
    let mut in_str = false;
    while i < n {
        let b = bytes[i];
        if in_str {
            if b == b'\\' && i + 1 < n {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < n && bytes[i + 1] == b'/' {
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'"' {
            in_str = true;
            i += 1;
            continue;
        }
        // Dangling `::` not followed by an identifier start
        if b == b':' && i + 1 < n && bytes[i + 1] == b':' {
            let mut j = i + 2;
            while j < n && matches!(bytes[j], b' ' | b'\t') {
                j += 1;
            }
            let next_ok = j < n && (bytes[j].is_ascii_alphabetic() || bytes[j] == b'_');
            if !next_ok {
                bytes[i] = b' ';
                bytes[i + 1] = b' ';
            }
            i += 2;
            continue;
        }
        // Dangling `.` (not `..`, not float digit) not followed by an identifier start
        if b == b'.' && !(i + 1 < n && bytes[i + 1] == b'.') && !(i > 0 && bytes[i - 1] == b'.') {
            let mut j = i + 1;
            while j < n && matches!(bytes[j], b' ' | b'\t') {
                j += 1;
            }
            let next_ok = j < n
                && (bytes[j].is_ascii_alphabetic()
                    || bytes[j] == b'_'
                    || bytes[j].is_ascii_digit());
            if !next_ok {
                bytes[i] = b' ';
            }
        }
        i += 1;
    }
    String::from_utf8(bytes).unwrap_or_else(|_| src.to_string())
}

// ---------------------------------------------------------------------------
// AST Indexing & Doc Comment Extraction
// ---------------------------------------------------------------------------

fn build_doc_index(
    entry_uri: &str,
    entry_src: &str,
    ws: Option<&LoadedWorkspace>,
    standalone_prog: Option<&Program>,
) -> DocIndex {
    let mut index = DocIndex::default();
    index
        .file_sources
        .insert(entry_uri.to_string(), entry_src.to_string());

    if let Some(ws) = ws {
        for (span, target_path, alias) in &ws.entry_imports {
            let target_uri = path_to_uri(target_path);
            if let Some(al) = alias {
                index.alias_uris.insert(al.clone(), target_uri.clone());
            }
            index.imports.push((*span, target_uri, alias.clone()));
        }
        // Index imported files first, then entry file last so entry-file items take precedence.
        for lf in &ws.files {
            if lf.path != ws.entry_path {
                let u = path_to_uri(&lf.path);
                index.file_sources.insert(u.clone(), lf.source.clone());
                index_file_program(&u, &lf.source, lf.base_offset, &lf.program, &mut index);
            }
        }
        if let Some(entry_lf) = ws.files.iter().find(|f| f.path == ws.entry_path) {
            index_file_program(
                entry_uri,
                entry_src,
                entry_lf.base_offset,
                &entry_lf.program,
                &mut index,
            );
        }
    } else if let Some(prog) = standalone_prog {
        index_file_program(entry_uri, entry_src, 0, prog, &mut index);
    }

    index
}

fn to_local_span(span: Span, base_offset: usize) -> Span {
    Span::new(
        span.start.saturating_sub(base_offset),
        span.end.saturating_sub(base_offset),
    )
}

fn index_file_program(
    uri: &str,
    src: &str,
    base_offset: usize,
    prog: &Program,
    index: &mut DocIndex,
) {
    for item in &prog.items {
        match item {
            Item::Fn(f) => {
                let sym = fn_decl_to_symbol(f, None, uri, src, base_offset);
                index.file_fns.insert((uri.to_string(), f.name.clone()), sym.clone());
                index.fns.insert(f.name.clone(), sym);
            }
            Item::Theorem(t) => {
                let sym = theorem_decl_to_symbol(t, uri, src, base_offset);
                index.file_fns.insert((uri.to_string(), t.name.clone()), sym.clone());
                index.fns.insert(t.name.clone(), sym);
            }
            Item::ExternFn(ef) => {
                for eff in &ef.effects {
                    if !BUILTIN_EFFECT_DOCS.iter().any(|(b, _)| b == eff) {
                        index.custom_effects.insert(eff.clone());
                    }
                }
                let sym = extern_fn_to_symbol(ef, uri, src, base_offset);
                index.file_fns.insert((uri.to_string(), ef.name.clone()), sym.clone());
                index.fns.insert(ef.name.clone(), sym);
            }
            Item::Struct(s) => {
                let local_span = to_local_span(s.span, base_offset);
                let sym = StructSymbol {
                    name: s.name.clone(),
                    is_linear: s.is_linear,
                    uri: uri.to_string(),
                    name_span: to_local_span(s.name_span, base_offset),
                    fields: s
                        .fields
                        .iter()
                        .map(|(n, ty, sp)| {
                            (n.clone(), fmt_type_expr(ty), to_local_span(*sp, base_offset))
                        })
                        .collect(),
                    doc: extract_doc_comment(src, local_span.start),
                };
                index.file_structs.insert((uri.to_string(), s.name.clone()), sym.clone());
                index.structs.insert(s.name.clone(), sym);
            }
            Item::Enum(e) => {
                let local_span = to_local_span(e.span, base_offset);
                let sym = EnumSymbol {
                    name: e.name.clone(),
                    uri: uri.to_string(),
                    name_span: to_local_span(e.name_span, base_offset),
                    variants: e
                        .variants
                        .iter()
                        .map(|v| {
                            let pay = if v.payloads.is_empty() {
                                None
                            } else {
                                Some(v.payloads.iter().map(fmt_type_expr).collect::<Vec<_>>().join(", "))
                            };
                            (v.name.clone(), pay, to_local_span(v.span, base_offset))
                        })
                        .collect(),
                    doc: extract_doc_comment(src, local_span.start),
                };
                index.file_enums.insert((uri.to_string(), e.name.clone()), sym.clone());
                index.enums.insert(e.name.clone(), sym);
            }
            Item::Impl(imp) => {
                for m in &imp.methods {
                    let sym = fn_decl_to_symbol(m, Some(&imp.type_name), uri, src, base_offset);
                    index
                        .methods
                        .insert((imp.type_name.clone(), m.name.clone()), sym);
                }
            }
            Item::Const(c) => {
                let local_span = to_local_span(c.span, base_offset);
                let sym = ConstSymbol {
                    name: c.name.clone(),
                    ty: fmt_type_expr(&c.ty),
                    uri: uri.to_string(),
                    span: local_span,
                    doc: extract_doc_comment(src, local_span.start),
                };
                index.file_consts.insert((uri.to_string(), c.name.clone()), sym.clone());
                index.consts.insert(c.name.clone(), sym);
            }
            Item::Use { .. } | Item::Link(_) | Item::Test(_) => {}
        }
    }
}

fn fn_decl_to_symbol(
    f: &FnDecl,
    impl_type: Option<&str>,
    uri: &str,
    src: &str,
    base_offset: usize,
) -> FnSymbol {
    let local_span = to_local_span(f.span, base_offset);
    FnSymbol {
        name: f.name.clone(),
        impl_type: impl_type.map(str::to_string),
        uri: uri.to_string(),
        name_span: to_local_span(f.name_span, base_offset),
        signature: format_fn_decl_sig(f, impl_type),
        ret_ty: fmt_type_expr(&f.ret_ty),
        doc: extract_doc_comment(src, local_span.start),
    }
}

fn extern_fn_to_symbol(
    ef: &ExternFnDecl,
    uri: &str,
    src: &str,
    base_offset: usize,
) -> FnSymbol {
    let local_span = to_local_span(ef.span, base_offset);
    FnSymbol {
        name: ef.name.clone(),
        impl_type: None,
        uri: uri.to_string(),
        name_span: to_local_span(ef.name_span, base_offset),
        signature: format_extern_fn_sig(ef),
        ret_ty: fmt_type_expr(&ef.ret_ty),
        doc: extract_doc_comment(src, local_span.start),
    }
}

fn theorem_decl_to_symbol(
    t: &TheoremDecl,
    uri: &str,
    src: &str,
    base_offset: usize,
) -> FnSymbol {
    let local_span = to_local_span(t.span, base_offset);
    FnSymbol {
        name: t.name.clone(),
        impl_type: None,
        uri: uri.to_string(),
        name_span: to_local_span(t.name_span, base_offset),
        signature: format_theorem_decl_sig(t),
        ret_ty: "Prop".to_string(),
        doc: extract_doc_comment(src, local_span.start),
    }
}

fn format_theorem_decl_sig(t: &TheoremDecl) -> String {
    let kw = if t.is_lemma { "lemma" } else { "theorem" };
    let params: Vec<String> = t
        .params
        .iter()
        .map(|p| format!("{}: {}", p.name, fmt_type_expr(&p.ty)))
        .collect();
    format!("{kw} {}({})", t.name, params.join(", "))
}

fn format_fn_decl_sig(f: &FnDecl, impl_type: Option<&str>) -> String {
    let prefix = if f.is_spec { "spec fn" } else { "fn" };
    let params: Vec<String> = f
        .params
        .iter()
        .map(|p| {
            let ty = fmt_type_expr(&p.ty);
            match p.mode {
                ParamMode::Borrow => format!("{}: {ty}", p.name),
                ParamMode::Inout => format!("inout {}: {ty}", p.name),
                ParamMode::Move => format!("move {}: {ty}", p.name),
            }
        })
        .collect();
    let ret = fmt_type_expr(&f.ret_ty);
    let ret_part = if ret == "void" {
        String::new()
    } else {
        format!(" -> {ret}")
    };
    let eff_part = if f.effects.is_empty() {
        String::new()
    } else {
        format!(" with {{ {} }}", f.effects.join(", "))
    };
    if let Some(ty) = impl_type {
        format!("{prefix} {ty}::{}({}){ret_part}{eff_part}", f.name, params.join(", "))
    } else {
        format!("{prefix} {}({}){ret_part}{eff_part}", f.name, params.join(", "))
    }
}

fn format_extern_fn_sig(ef: &ExternFnDecl) -> String {
    let params: Vec<String> = ef
        .params
        .iter()
        .map(|p| {
            let ty = fmt_type_expr(&p.ty);
            match p.mode {
                ParamMode::Borrow => format!("{}: {ty}", p.name),
                ParamMode::Inout => format!("inout {}: {ty}", p.name),
                ParamMode::Move => format!("move {}: {ty}", p.name),
            }
        })
        .collect();
    let ret = fmt_type_expr(&ef.ret_ty);
    let ret_part = if ret == "void" {
        String::new()
    } else {
        format!(" -> {ret}")
    };
    let eff_part = if ef.effects.is_empty() {
        String::new()
    } else {
        format!(" with {{ {} }}", ef.effects.join(", "))
    };
    format!(
        "extern \"{}\" fn {}({}){ret_part}{eff_part}",
        ef.import_module,
        ef.name,
        params.join(", ")
    )
}

fn fmt_type_expr(te: &TypeExpr) -> String {
    match te {
        TypeExpr::Named(n) => n.clone(),
        TypeExpr::Slice(inner) => format!("Slice<{}>", fmt_type_expr(inner)),
        TypeExpr::Buf(inner) => format!("Buf<{}>", fmt_type_expr(inner)),
        TypeExpr::Box(inner) => format!("Box<{}>", fmt_type_expr(inner)),
        TypeExpr::Generic { name, args } => {
            let ps: Vec<String> = args.iter().map(fmt_type_expr).collect();
            format!("{name}<{}>", ps.join(", "))
        }
        TypeExpr::Array(inner, n) => format!("[{n}]{}", fmt_type_expr(inner)),
        TypeExpr::FnPtr { params, ret, is_extern_c } => {
            let pfx = if *is_extern_c { "extern \"C\" fn" } else { "fn" };
            let ps: Vec<String> = params.iter().map(fmt_type_expr).collect();
            let rs = fmt_type_expr(ret);
            if rs == "void" {
                format!("{pfx}({})", ps.join(", "))
            } else {
                format!("{pfx}({}) -> {rs}", ps.join(", "))
            }
        }
        TypeExpr::Refined { base, lo, hi, inclusive } => {
            let op = if *inclusive { "..=" } else { ".." };
            format!("{base} in {lo}{op}{hi}")
        }
    }
}

fn extract_doc_comment(src: &str, item_start: usize) -> Option<String> {
    let clamped = clamp_char_boundary(src, item_start);
    let before = &src[..clamped];
    let mut lines: Vec<&str> = before.lines().collect();
    // If item_start is mid-line (e.g. indentation on the item's line), drop the partial line.
    if !before.ends_with('\n') {
        lines.pop();
    }
    let mut doc_lines = Vec::new();
    while let Some(line) = lines.pop() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("///") {
            doc_lines.push(rest.trim_start());
        } else if let Some(rest) = trimmed.strip_prefix("//") {
            doc_lines.push(rest.trim_start());
        } else if trimmed.starts_with('@') {
            // Skip attributes like `@export` / `@inline` between comment and `fn`.
            continue;
        } else {
            break;
        }
    }
    if doc_lines.is_empty() {
        None
    } else {
        doc_lines.reverse();
        Some(doc_lines.join("\n"))
    }
}

// ---------------------------------------------------------------------------
// Local Scope Collection & Lightweight Type Inference
// ---------------------------------------------------------------------------

fn collect_locals_at(doc: &DocState, offset: usize) -> Vec<LocalVar> {
    let Some(prog) = &doc.entry_prog else {
        return Vec::new();
    };
    let mut locals = Vec::new();
    for item in &prog.items {
        match item {
            Item::Fn(f) if offset >= f.span.start && offset <= f.span.end => {
                collect_fn_locals(f, None, offset, &doc.index, &mut locals);
                return locals;
            }
            Item::Impl(imp) if offset >= imp.span.start && offset <= imp.span.end => {
                for m in &imp.methods {
                    if offset >= m.span.start && offset <= m.span.end {
                        collect_fn_locals(m, Some(&imp.type_name), offset, &doc.index, &mut locals);
                        return locals;
                    }
                }
            }
            Item::Test(t) if offset >= t.span.start && offset <= t.span.end => {
                collect_block_locals(&t.body, offset, &doc.index, &mut locals);
                return locals;
            }
            _ => {}
        }
    }
    locals
}

fn collect_fn_locals(
    f: &FnDecl,
    impl_type: Option<&str>,
    offset: usize,
    index: &DocIndex,
    out: &mut Vec<LocalVar>,
) {
    for p in &f.params {
        let mode_label = match p.mode {
            ParamMode::Borrow => "param",
            ParamMode::Inout => "inout param",
            ParamMode::Move => "move param",
        };
        let mut ty = fmt_type_expr(&p.ty);
        if p.name == "self" && ty == "Self" {
            if let Some(t) = impl_type {
                ty = t.to_string();
            }
        }
        out.push(LocalVar {
            name: p.name.clone(),
            ty,
            mode_label,
            span: p.span,
        });
    }
    collect_block_locals(&f.body, offset, index, out);
}

fn collect_block_locals(blk: &Block, offset: usize, index: &DocIndex, out: &mut Vec<LocalVar>) {
    for stmt in &blk.stmts {
        match stmt {
            Stmt::Let { is_mut, name, ty, init, span } => {
                if span.start <= offset {
                    let inferred = ty
                        .as_ref()
                        .map(fmt_type_expr)
                        .unwrap_or_else(|| infer_expr_ty(init, out, index));
                    out.push(LocalVar {
                        name: name.clone(),
                        ty: inferred,
                        mode_label: if *is_mut { "let mut" } else { "let" },
                        span: *span,
                    });
                }
            }
            Stmt::ForRange { var, body, span, .. } => {
                if offset >= span.start && offset <= span.end {
                    out.push(LocalVar {
                        name: var.clone(),
                        ty: "usize".to_string(),
                        mode_label: "for",
                        span: *span,
                    });
                    collect_block_locals(body, offset, index, out);
                }
            }
            Stmt::While { body, span, .. }
            | Stmt::Defer { body, span }
            | Stmt::Scope { body, span }
            | Stmt::Spawn { body, span }
            | Stmt::Provide { body, span, .. } => {
                if offset >= span.start && offset <= span.end {
                    collect_block_locals(body, offset, index, out);
                }
            }
            Stmt::If { then_blk, else_blk, span, .. } => {
                if offset >= span.start && offset <= span.end {
                    if offset >= then_blk.span.start && offset <= then_blk.span.end {
                        collect_block_locals(then_blk, offset, index, out);
                    } else if let Some(eb) = else_blk {
                        if offset >= eb.span.start && offset <= eb.span.end {
                            collect_block_locals(eb, offset, index, out);
                        }
                    }
                }
            }
            Stmt::Expr { expr, span } => {
                if offset >= span.start && offset <= span.end {
                    collect_expr_locals(expr, offset, index, out);
                }
            }
            _ => {}
        }
    }
    if let Some(tail) = &blk.tail {
        if offset >= tail.span.start && offset <= tail.span.end {
            collect_expr_locals(tail, offset, index, out);
        }
    }
}

fn collect_expr_locals(expr: &Expr, offset: usize, index: &DocIndex, out: &mut Vec<LocalVar>) {
    match &expr.kind {
        ExprKind::Block(b) => collect_block_locals(b, offset, index, out),
        ExprKind::If { then_blk, else_blk, .. } => {
            if offset >= then_blk.span.start && offset <= then_blk.span.end {
                collect_block_locals(then_blk, offset, index, out);
            } else if let Some(eb) = else_blk {
                if offset >= eb.span.start && offset <= eb.span.end {
                    collect_block_locals(eb, offset, index, out);
                }
            }
        }
        ExprKind::Match { arms, .. } => {
            for arm in arms {
                if offset >= arm.span.start && offset <= arm.span.end {
                    if let MatchPat::Variant { enum_name, variant, binds, span, .. } = &arm.pat {
                        let ty = index
                            .enums
                            .get(enum_name)
                            .and_then(|e| {
                                e.variants
                                    .iter()
                                    .find(|(vn, _, _)| vn == variant)
                                    .and_then(|(_, p, _)| p.clone())
                            })
                            .unwrap_or_else(|| "unknown".to_string());
                        for bp in binds {
                            if let MatchPat::Bind(b, _) = bp {
                                out.push(LocalVar {
                                    name: b.clone(),
                                    ty: ty.clone(),
                                    mode_label: "match",
                                    span: *span,
                                });
                            }
                        }
                    }
                    collect_expr_locals(&arm.body, offset, index, out);
                }
            }
        }
        _ => {}
    }
}

fn infer_expr_ty(expr: &Expr, locals: &[LocalVar], index: &DocIndex) -> String {
    match &expr.kind {
        ExprKind::Int(v) => {
            if *v > u64::MAX as u128 {
                "u128".to_string()
            } else {
                "u64".to_string()
            }
        }
        ExprKind::Float(_, Some(true)) => "f32".to_string(),
        ExprKind::Float(_, _) => "f64".to_string(),
        ExprKind::Byte(_) => "u8".to_string(),
        ExprKind::Bool(_) => "bool".to_string(),
        ExprKind::Str(_) => "str".to_string(),
        ExprKind::Embed { is_str: true, .. } => "str".to_string(),
        ExprKind::Embed { is_str: false, .. } => "Slice<u8>".to_string(),
        ExprKind::StructLit { name, .. } => name.clone(),
        ExprKind::EnumLit { enum_name, .. } => enum_name.clone(),
        ExprKind::Cast { ty, .. } => fmt_type_expr(ty),
        ExprKind::ArrayLit(elems) => {
            let et = elems
                .first()
                .map(|e| infer_expr_ty(e, locals, index))
                .unwrap_or_else(|| "unknown".to_string());
            format!("[{}]{et}", elems.len())
        }
        ExprKind::ArrayRepeat { val, len } => {
            format!("[{len}]{}", infer_expr_ty(val, locals, index))
        }
        ExprKind::Var(name) => locals
            .iter()
            .rev()
            .find(|l| l.name == *name)
            .map(|l| l.ty.clone())
            .or_else(|| index.consts.get(name).map(|c| c.ty.clone()))
            .unwrap_or_else(|| "unknown".to_string()),
        ExprKind::Field { base, field } => {
            let bty = infer_expr_ty(base, locals, index);
            if field == "len" || field == "cap" {
                return "usize".to_string();
            }
            if let Some(s) = index.structs.get(strip_type_wrappers(&bty)) {
                if let Some((_, fty, _)) = s.fields.iter().find(|(n, _, _)| n == field) {
                    return fty.clone();
                }
            }
            "unknown".to_string()
        }
        ExprKind::Index { base, .. } => {
            let bty = infer_expr_ty(base, locals, index);
            if let Some(inner) = bty
                .strip_prefix("Slice<")
                .and_then(|s| s.strip_suffix('>'))
                .or_else(|| bty.strip_prefix("Buf<").and_then(|s| s.strip_suffix('>')))
            {
                inner.to_string()
            } else if bty == "str" || bty == "Str" {
                "u8".to_string()
            } else {
                "unknown".to_string()
            }
        }
        ExprKind::SliceRange { base, .. } => {
            let bty = infer_expr_ty(base, locals, index);
            if let Some(inner) = bty.strip_prefix("Buf<").and_then(|s| s.strip_suffix('>')) {
                format!("Slice<{inner}>")
            } else {
                bty
            }
        }
        ExprKind::Call { callee, type_args, args } => {
            if matches!(callee.as_str(), "Buf::new" | "Buf::with_cap" | "Buf::zeros") {
                if let Some(te) = type_args.first() {
                    return format!("Buf<{}>", fmt_type_expr(te));
                }
            }
            if callee == "Box::new" {
                if let Some(te) = type_args.first() {
                    return format!("Box<{}>", fmt_type_expr(te));
                }
            }
            if let Some(rest) = callee.strip_prefix("Buf<") {
                if let Some((elem, _)) = rest.split_once(">::") {
                    return format!("Buf<{elem}>");
                }
            }
            if let Some((prefix, method)) = callee.split_once("::") {
                if let Some(buf_elem) = buf_alias_elem(prefix) {
                    return format!("Buf<{buf_elem}>");
                }
                if is_u8_simd_ty(prefix) || is_float_simd_ty(prefix) {
                    return if method == "lanes" {
                        "usize".to_string()
                    } else {
                        prefix.to_string()
                    };
                }
                if let Some(m) = index.methods.get(&(prefix.to_string(), method.to_string())) {
                    return m.ret_ty.clone();
                }
                if let Some(target_uri) = index.alias_uris.get(prefix) {
                    if let Some(f) = index.file_fns.get(&(target_uri.clone(), method.to_string())) {
                        return f.ret_ty.clone();
                    }
                }
            }
            if callee == "select" && args.len() >= 2 {
                return infer_expr_ty(&args[1].expr, locals, index);
            }
            if let Some(f) = index.fns.get(callee) {
                return f.ret_ty.clone();
            }
            "unknown".to_string()
        }
        ExprKind::MethodCall { receiver, method, .. } => {
            let rty = infer_expr_ty(receiver, locals, index);
            let base = strip_type_wrappers(&rty);
            if let Some(m) = index.methods.get(&(base.to_string(), method.clone())) {
                return m.ret_ty.clone();
            }
            match method.as_str() {
                "as_slice" | "slice" => {
                    if let Some(inner) = rty.strip_prefix("Buf<").and_then(|s| s.strip_suffix('>')) {
                        format!("Slice<{inner}>")
                    } else {
                        rty
                    }
                }
                "load_u64_le" | "count" | "count_eq" => "u64".to_string(),
                "load_u32_le" => "u32".to_string(),
                "hsum" => {
                    if rty.starts_with("f64") {
                        "f64".to_string()
                    } else {
                        "f32".to_string()
                    }
                }
                "any_nonzero" => "bool".to_string(),
                "add" | "sub" | "mul" | "div" | "min" | "max" | "fma" | "avg" | "or" => rty,
                _ => "unknown".to_string(),
            }
        }
        ExprKind::Binary { op, lhs, .. } => {
            use flint_syntax::BinOp::*;
            match op {
                Eq | Ne | Lt | Le | Gt | Ge | And | Or => "bool".to_string(),
                _ => infer_expr_ty(lhs, locals, index),
            }
        }
        ExprKind::Not(_) => "bool".to_string(),
        ExprKind::Neg(inner) => infer_expr_ty(inner, locals, index),
        _ => "unknown".to_string(),
    }
}

fn buf_alias_elem(name: &str) -> Option<&'static str> {
    match name {
        "BufU8" => Some("u8"),
        "BufU16" => Some("u16"),
        "BufU32" => Some("u32"),
        "BufU64" => Some("u64"),
        "BufI128" => Some("i128"),
        "BufU128" => Some("u128"),
        "BufI32" => Some("i32"),
        "BufI64" => Some("i64"),
        "BufF32" => Some("f32"),
        "BufF64" => Some("f64"),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Cursor Text Context Helpers
// ---------------------------------------------------------------------------

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn ident_at_offset(src: &str, offset: usize) -> Option<(String, Span)> {
    let bytes = src.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut pos = offset.min(bytes.len());
    if pos == bytes.len() || !is_ident_byte(bytes[pos]) {
        if pos > 0 && is_ident_byte(bytes[pos - 1]) {
            pos -= 1;
        } else {
            return None;
        }
    }
    let mut start = pos;
    while start > 0 && is_ident_byte(bytes[start - 1]) {
        start -= 1;
    }
    let mut end = pos + 1;
    while end < bytes.len() && is_ident_byte(bytes[end]) {
        end += 1;
    }
    let word = &src[start..end];
    if word.as_bytes()[0].is_ascii_digit() {
        return None;
    }
    Some((word.to_string(), Span::new(start, end)))
}

fn typed_ident_prefix(src: &str, offset: usize) -> String {
    let bytes = src.as_bytes();
    let end = offset.min(bytes.len());
    let mut start = end;
    while start > 0 && is_ident_byte(bytes[start - 1]) {
        start -= 1;
    }
    src[start..end].to_string()
}

/// If `ident_start` is immediately preceded by `.`, return the receiver expression (e.g. `self.data`, `p`).
fn dot_receiver_before(src: &str, ident_start: usize) -> Option<String> {
    let bytes = src.as_bytes();
    let mut i = ident_start;
    while i > 0 && matches!(bytes[i - 1], b' ' | b'\t') {
        i -= 1;
    }
    if i == 0 || bytes[i - 1] != b'.' {
        return None;
    }
    // Reject range operator `..`
    if i >= 2 && bytes[i - 2] == b'.' {
        return None;
    }
    let end = i - 1;
    let mut start = end;
    while start > 0
        && (is_ident_byte(bytes[start - 1]) || bytes[start - 1] == b'.')
    {
        start -= 1;
    }
    if start == end {
        return None;
    }
    Some(src[start..end].to_string())
}

/// If `ident_start` is immediately preceded by `::`, return the prefix (e.g. `Buf<u8>`, `u8xN`, `bytes`).
fn colon_prefix_before(src: &str, ident_start: usize) -> Option<String> {
    let bytes = src.as_bytes();
    let mut i = ident_start;
    while i > 0 && matches!(bytes[i - 1], b' ' | b'\t') {
        i -= 1;
    }
    if i < 2 || bytes[i - 1] != b':' || bytes[i - 2] != b':' {
        return None;
    }
    let end = i - 2;
    let mut start = end;
    let mut angle_depth = 0usize;
    while start > 0 {
        let b = bytes[start - 1];
        if b == b'>' {
            angle_depth += 1;
            start -= 1;
        } else if b == b'<' && angle_depth > 0 {
            angle_depth -= 1;
            start -= 1;
        } else if is_ident_byte(b) || (angle_depth > 0 && (b == b' ' || b == b',')) {
            start -= 1;
        } else {
            break;
        }
    }
    if start == end {
        return None;
    }
    Some(src[start..end].to_string())
}

/// Resolve dotted expression chain like `self.data` or `p` to a Flint type string.
fn resolve_expr_type_text(expr: &str, locals: &[LocalVar], index: &DocIndex) -> Option<String> {
    let mut parts = expr.split('.');
    let root = parts.next()?;
    let mut cur_ty = locals
        .iter()
        .rev()
        .find(|l| l.name == root)
        .map(|l| l.ty.clone())
        .or_else(|| index.consts.get(root).map(|c| c.ty.clone()))?;

    for field in parts {
        if field == "len" || field == "cap" {
            cur_ty = "usize".to_string();
            continue;
        }
        let base = strip_type_wrappers(&cur_ty);
        let s = index.structs.get(base)?;
        let (_, fty, _) = s.fields.iter().find(|(n, _, _)| n == field)?;
        cur_ty = fty.clone();
    }
    Some(cur_ty)
}

fn strip_type_wrappers(ty: &str) -> &str {
    ty.trim()
}

fn is_inside_effect_braces(src: &str, offset: usize) -> bool {
    let clamped = clamp_char_boundary(src, offset);
    let before = &src[..clamped];
    // Find the last unmatched `{` before `offset`
    let mut depth = 0i32;
    let mut open_pos = None;
    for (idx, ch) in before.char_indices().rev() {
        match ch {
            '}' => depth += 1,
            '{' => {
                if depth == 0 {
                    open_pos = Some(idx);
                    break;
                }
                depth -= 1;
            }
            '\n' if depth == 0 => {
                // Effects clauses are typically on one line, but allow a newline inside `{ ... }`
            }
            _ => {}
        }
    }
    let Some(brace_idx) = open_pos else {
        return false;
    };
    let head = before[..brace_idx].trim_end();
    let is_with = head.ends_with("with")
        && (head.len() == 4 || !is_ident_byte(head.as_bytes()[head.len() - 5]));
    let is_provide = head.ends_with("provide")
        && (head.len() == 7 || !is_ident_byte(head.as_bytes()[head.len() - 8]));
    is_with || is_provide
}

fn location_for_span(uri: &str, span: Span, index: &DocIndex, fallback_src: &str) -> Json {
    let src = index
        .file_sources
        .get(uri)
        .map(String::as_str)
        .unwrap_or(fallback_src);
    Json::obj(vec![
        ("uri", Json::str(uri)),
        ("range", span_to_exact_range(src, span)),
    ])
}

fn hover_response(markdown: &str, range: Json) -> Json {
    Json::obj(vec![
        (
            "contents",
            Json::obj(vec![
                ("kind", Json::str("markdown")),
                ("value", Json::str(markdown)),
            ]),
        ),
        ("range", range),
    ])
}

// ---------------------------------------------------------------------------
// Hover Formatting & Builtin Reference Tables
// ---------------------------------------------------------------------------

fn format_fn_hover(f: &FnSymbol, checked: Option<&CheckedProgram>) -> String {
    let mut md = format!("```flint\n{}\n```", f.signature);
    if let Some(doc) = &f.doc {
        md.push_str("\n\n");
        md.push_str(doc);
    }
    let lookup_name = match &f.impl_type {
        Some(t) => flint_core::mangle_method_name(t, &f.name),
        None => f.name.clone(),
    };
    if let Some(ck) = checked {
        if let Some((sb, rb)) = ck.fn_bounds.get(&lookup_name) {
            if *sb > 0 || *rb > 0 {
                md.push_str(&format!(
                    "\n\n*Tier-1 bounds:* {sb} statically proven, {rb} runtime-guarded"
                ));
            }
        }
    }
    md
}

fn format_struct_hover(s: &StructSymbol, checked: Option<&CheckedProgram>) -> String {
    let kw = if s.is_linear { "linear struct" } else { "struct" };
    let mut code = format!("{kw} {} {{\n", s.name);
    for (fname, fty, _) in &s.fields {
        code.push_str(&format!("  {fname}: {fty},\n"));
    }
    code.push('}');
    let mut md = format!("```flint\n{code}\n```");
    if let Some(ck) = checked {
        if let Some(info) = ck.structs.get(&s.name) {
            md.push_str(&format!("\n\n*Size:* {} bytes", info.byte_size));
            if info.is_linear {
                md.push_str(" · *linear resource (must be consumed once)*");
            }
        }
    }
    if let Some(doc) = &s.doc {
        md.push_str("\n\n");
        md.push_str(doc);
    }
    md
}

fn format_enum_hover(e: &EnumSymbol) -> String {
    let mut code = format!("enum {} {{\n", e.name);
    for (vname, payload, _) in &e.variants {
        match payload {
            Some(p) => code.push_str(&format!("  {vname}({p}),\n")),
            None => code.push_str(&format!("  {vname},\n")),
        }
    }
    code.push('}');
    let mut md = format!("```flint\n{code}\n```");
    if let Some(doc) = &e.doc {
        md.push_str("\n\n");
        md.push_str(doc);
    }
    md
}

fn format_const_hover(c: &ConstSymbol) -> String {
    let mut md = format!("```flint\nconst {}: {}\n```", c.name, c.ty);
    if let Some(doc) = &c.doc {
        md.push_str("\n\n");
        md.push_str(doc);
    }
    md
}

fn attr_hover_doc(name: &str) -> Option<String> {
    ATTRIBUTE_COMPLETIONS
        .iter()
        .find(|(n, _, _)| *n == name)
        .map(|(n, det, desc)| format!("```flint\n@{n}\n```\n\n{det} — {desc}"))
}

fn effect_hover_doc(name: &str) -> Option<String> {
    BUILTIN_EFFECT_DOCS
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(n, desc)| format!("```flint\neffect {n}\n```\n\n{desc}"))
}

fn builtin_method_hover(recv_ty: &str, method: &str) -> Option<String> {
    if recv_ty == "Target" {
        return TARGET_MEMBERS
            .iter()
            .find(|(m, _, _)| *m == method)
            .map(|(m, det, d)| format!("```flint\nTarget.{m}: {det}\n```\n\n{d}"));
    }
    if recv_ty == "Cpu" {
        return CPU_MEMBERS
            .iter()
            .find(|(m, _, _)| *m == method)
            .map(|(m, det, d)| format!("```flint\nCpu.{m} -> {det}\n```\n\n{d}"));
    }
    let lists: &[&[(&str, &str, &str)]] = if recv_ty.starts_with("Buf") {
        &[BUF_METHODS, WIDE_BYTE_LOAD_METHODS, WIDE_BYTE_STORE_METHODS]
    } else if recv_ty.starts_with("Slice") || recv_ty == "str" || recv_ty == "Str" {
        &[SLICE_METHODS, WIDE_BYTE_LOAD_METHODS]
    } else if is_u8_simd_ty(recv_ty) {
        &[U8_SIMD_METHODS]
    } else if is_float_simd_ty(recv_ty) {
        &[FLOAT_SIMD_METHODS]
    } else {
        return None;
    };
    for list in lists {
        if let Some((m, det, desc)) = list.iter().find(|(n, _, _)| *n == method) {
            return Some(format!("```flint\n{recv_ty}.{m} {det}\n```\n\n{desc}"));
        }
    }
    None
}

fn builtin_assoc_hover(prefix: &str, member: &str) -> Option<String> {
    if prefix.starts_with("Buf") {
        return BUF_ASSOC_FNS
            .iter()
            .find(|(m, _, _)| *m == member)
            .map(|(m, det, d)| format!("```flint\n{prefix}::{m}{det}\n```\n\n{d}"));
    }
    if is_u8_simd_ty(prefix) || is_float_simd_ty(prefix) {
        return SIMD_ASSOC_FNS
            .iter()
            .find(|(m, _, _)| *m == member)
            .map(|(m, det, d)| format!("```flint\n{prefix}::{m}{det}\n```\n\n{d}"));
    }
    None
}

fn builtin_ident_hover(word: &str) -> Option<String> {
    if let Some((name, sig, desc)) = BUILTIN_FN_DOCS.iter().find(|(n, _, _)| *n == word) {
        return Some(format!("```flint\nfn {name}{sig}\n```\n\n{desc}"));
    }
    if let Some((name, desc)) = BUILTIN_TYPE_DOCS.iter().find(|(n, _)| *n == word) {
        return Some(format!("```flint\ntype {name}\n```\n\n{desc}"));
    }
    if let Some((name, desc)) = BUILTIN_EFFECT_DOCS.iter().find(|(n, _)| *n == word) {
        return Some(format!("```flint\neffect {name}\n```\n\n{desc}"));
    }
    None
}

fn is_u8_simd_ty(ty: &str) -> bool {
    matches!(ty, "u8xN" | "u8x16" | "u8x32" | "u8x64" | "u8x16Mask")
}

fn is_float_simd_ty(ty: &str) -> bool {
    matches!(
        ty,
        "f32xN" | "f32x4" | "f32x8" | "f32x16" | "f64xN" | "f64x2" | "f64x4" | "f64x8"
    )
}

// ---------------------------------------------------------------------------
// Semantic Tokens Scanner & Delta Encoder
// ---------------------------------------------------------------------------

const SEMANTIC_TOKEN_TYPES: &[&str] = &[
    "keyword",    // 0
    "type",       // 1
    "struct",     // 2
    "enum",       // 3
    "function",   // 4
    "method",     // 5
    "parameter",  // 6
    "variable",   // 7
    "property",   // 8
    "number",     // 9
    "string",     // 10
    "comment",    // 11
    "decorator",  // 12
    "event",      // 13 (algebraic effects)
    "namespace",  // 14 (module aliases)
    "enumMember", // 15
];

const SEMANTIC_TOKEN_MODIFIERS: &[&str] = &[
    "declaration",    // bit 0 (1)
    "readonly",       // bit 1 (2)
    "modification",   // bit 2 (4)
    "defaultLibrary", // bit 3 (8)
];

const TOK_KEYWORD: u32 = 0;
const TOK_TYPE: u32 = 1;
const TOK_STRUCT: u32 = 2;
const TOK_ENUM: u32 = 3;
const TOK_FUNCTION: u32 = 4;
const TOK_METHOD: u32 = 5;
const TOK_PARAMETER: u32 = 6;
const TOK_VARIABLE: u32 = 7;
const TOK_PROPERTY: u32 = 8;
const TOK_NUMBER: u32 = 9;
const TOK_STRING: u32 = 10;
const TOK_COMMENT: u32 = 11;
const TOK_DECORATOR: u32 = 12;
const TOK_EFFECT: u32 = 13;
const TOK_NAMESPACE: u32 = 14;
const TOK_ENUM_MEMBER: u32 = 15;

const MOD_DECLARATION: u32 = 1 << 0;
const MOD_READONLY: u32 = 1 << 1;
const MOD_DEFAULT_LIB: u32 = 1 << 3;

#[derive(Debug, Clone, Copy)]
struct RawSemToken {
    line: u32,
    start: u32,
    len: u32,
    ty: u32,
    mods: u32,
}

fn compute_semantic_tokens(src: &str, index: &DocIndex, prog: Option<&Program>) -> Vec<u32> {
    let mut param_names: BTreeSet<String> = BTreeSet::new();
    if let Some(p) = prog {
        for item in &p.items {
            match item {
                Item::Fn(f) => {
                    for param in &f.params {
                        param_names.insert(param.name.clone());
                    }
                }
                Item::Impl(imp) => {
                    for m in &imp.methods {
                        for param in &m.params {
                            param_names.insert(param.name.clone());
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let bytes = src.as_bytes();
    let mut raw: Vec<RawSemToken> = Vec::new();
    let mut i = 0usize;
    let mut prev_kw: Option<String> = None;
    let mut prev_punct: Option<u8> = None;
    let mut prev_ident: Option<String> = None;
    let mut in_effect_braces = false;
    let mut expect_effect_brace = false;

    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }

        // Line comment `// ...`
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            let start = i;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            push_multiline_token(&mut raw, src, start, i, TOK_COMMENT, 0);
            continue;
        }

        // Block comment `/* ... */`
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            let start = i;
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            push_multiline_token(&mut raw, src, start, i, TOK_COMMENT, 0);
            continue;
        }

        // Raw string `r#"..."#`
        if b == b'r' {
            let mut j = i + 1;
            let mut hashes = 0usize;
            while j < bytes.len() && bytes[j] == b'#' {
                hashes += 1;
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'"' {
                let start = i;
                j += 1;
                while j < bytes.len() {
                    if bytes[j] == b'"' {
                        let mut k = 0;
                        while k < hashes && j + 1 + k < bytes.len() && bytes[j + 1 + k] == b'#' {
                            k += 1;
                        }
                        if k == hashes {
                            j = j + 1 + hashes;
                            break;
                        }
                    }
                    j += 1;
                }
                i = j;
                push_multiline_token(&mut raw, src, start, i, TOK_STRING, 0);
                prev_kw = None;
                prev_punct = None;
                continue;
            }
        }

        // Byte literal `b'x'`
        if b == b'b' && i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
            let start = i;
            i += 2;
            if i < bytes.len() && bytes[i] == b'\\' {
                i = (i + 2).min(bytes.len());
            } else if i < bytes.len() {
                i += 1;
            }
            if i < bytes.len() && bytes[i] == b'\'' {
                i += 1;
            }
            push_multiline_token(&mut raw, src, start, i, TOK_STRING, 0);
            prev_kw = None;
            prev_punct = None;
            continue;
        }

        // String literal `"..."`
        if b == b'"' {
            let start = i;
            i += 1;
            while i < bytes.len() && bytes[i] != b'"' {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                } else {
                    i += 1;
                }
            }
            if i < bytes.len() {
                i += 1;
            }
            push_multiline_token(&mut raw, src, start, i, TOK_STRING, 0);
            prev_kw = None;
            prev_punct = None;
            continue;
        }

        // Attribute `@name`
        if b == b'@' {
            let start = i;
            i += 1;
            while i < bytes.len() && is_ident_byte(bytes[i]) {
                i += 1;
            }
            push_multiline_token(&mut raw, src, start, i, TOK_DECORATOR, 0);
            prev_kw = None;
            prev_punct = None;
            continue;
        }

        // Numbers (hex / bin / float / dec)
        if b.is_ascii_digit() {
            let start = i;
            if b == b'0'
                && i + 1 < bytes.len()
                && matches!(bytes[i + 1], b'x' | b'X' | b'b' | b'B')
            {
                i += 2;
                while i < bytes.len() && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
                    i += 1;
                }
            } else {
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                    i += 1;
                }
                if i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
                    i += 1;
                    while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                        i += 1;
                    }
                }
                if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
                    i += 1;
                    if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
                        i += 1;
                    }
                    while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                        i += 1;
                    }
                }
                if src[i..].starts_with("f32") || src[i..].starts_with("f64") {
                    i += 3;
                }
            }
            push_multiline_token(&mut raw, src, start, i, TOK_NUMBER, 0);
            prev_kw = None;
            prev_punct = None;
            continue;
        }

        // Loop label `'outer`
        if b == b'\''
            && i + 1 < bytes.len()
            && (bytes[i + 1].is_ascii_alphabetic() || bytes[i + 1] == b'_')
        {
            let start = i;
            i += 1;
            while i < bytes.len() && is_ident_byte(bytes[i]) {
                i += 1;
            }
            push_multiline_token(&mut raw, src, start, i, TOK_KEYWORD, 0);
            prev_kw = None;
            prev_punct = None;
            continue;
        }

        // Identifier or keyword
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && is_ident_byte(bytes[i]) {
                i += 1;
            }
            let text = &src[start..i];
            let next_non_ws = bytes[i..].iter().find(|c| !c.is_ascii_whitespace()).copied();

            if is_flint_keyword(text) {
                push_multiline_token(&mut raw, src, start, i, TOK_KEYWORD, 0);
                expect_effect_brace = text == "with" || text == "provide";
                prev_kw = Some(text.to_string());
                prev_punct = None;
                prev_ident = None;
                continue;
            }

            let (tok_ty, tok_mod) = if in_effect_braces {
                let is_builtin_eff = BUILTIN_EFFECT_DOCS.iter().any(|(e, _)| *e == text);
                (TOK_EFFECT, if is_builtin_eff { MOD_DEFAULT_LIB } else { 0 })
            } else if prev_kw.as_deref() == Some("fn") {
                (TOK_FUNCTION, MOD_DECLARATION)
            } else if prev_kw.as_deref() == Some("struct") {
                (TOK_STRUCT, MOD_DECLARATION)
            } else if prev_kw.as_deref() == Some("enum") {
                (TOK_ENUM, MOD_DECLARATION)
            } else if prev_kw.as_deref() == Some("impl") {
                if index.enums.contains_key(text) {
                    (TOK_ENUM, 0)
                } else {
                    (TOK_STRUCT, 0)
                }
            } else if prev_kw.as_deref() == Some("const") {
                (TOK_VARIABLE, MOD_DECLARATION | MOD_READONLY)
            } else if prev_punct == Some(b'.') {
                if next_non_ws == Some(b'(') {
                    (TOK_METHOD, 0)
                } else {
                    (TOK_PROPERTY, 0)
                }
            } else if prev_punct == Some(b':') {
                if prev_ident
                    .as_deref()
                    .is_some_and(|p| index.enums.contains_key(p))
                {
                    (TOK_ENUM_MEMBER, 0)
                } else if next_non_ws == Some(b'(') {
                    (TOK_FUNCTION, 0)
                } else if index.structs.contains_key(text) {
                    (TOK_STRUCT, 0)
                } else if index.enums.contains_key(text) {
                    (TOK_ENUM, 0)
                } else {
                    (TOK_ENUM_MEMBER, 0)
                }
            } else if index.alias_uris.contains_key(text) {
                (TOK_NAMESPACE, 0)
            } else if is_builtin_type_name(text) {
                (TOK_TYPE, MOD_DEFAULT_LIB)
            } else if index.structs.contains_key(text) {
                (TOK_STRUCT, 0)
            } else if index.enums.contains_key(text) {
                (TOK_ENUM, 0)
            } else if BUILTIN_FN_DOCS.iter().any(|(n, _, _)| *n == text) {
                (TOK_FUNCTION, MOD_DEFAULT_LIB)
            } else if index.fns.contains_key(text) || next_non_ws == Some(b'(') {
                (TOK_FUNCTION, 0)
            } else if index.consts.contains_key(text) {
                (TOK_VARIABLE, MOD_READONLY)
            } else if param_names.contains(text) || text == "self" {
                (TOK_PARAMETER, 0)
            } else {
                (TOK_VARIABLE, 0)
            };

            push_multiline_token(&mut raw, src, start, i, tok_ty, tok_mod);
            prev_ident = Some(text.to_string());
            prev_kw = None;
            prev_punct = None;
            expect_effect_brace = false;
            continue;
        }

        // Punctuation tracking
        if b == b'{' && expect_effect_brace {
            in_effect_braces = true;
            expect_effect_brace = false;
            prev_punct = None;
            i += 1;
            continue;
        }
        if b == b'}' && in_effect_braces {
            in_effect_braces = false;
            prev_punct = None;
            i += 1;
            continue;
        }
        if b == b':' && i + 1 < bytes.len() && bytes[i + 1] == b':' {
            prev_punct = Some(b':');
            prev_kw = None;
            i += 2;
            continue;
        }
        if b == b'.' && !(i + 1 < bytes.len() && bytes[i + 1] == b'.') {
            prev_punct = Some(b'.');
            prev_kw = None;
            i += 1;
            continue;
        }
        prev_punct = None;
        prev_kw = None;
        i += 1;
    }

    // Delta-encode tokens strictly in document order.
    raw.sort_by_key(|t| (t.line, t.start));
    let mut encoded = Vec::with_capacity(raw.len() * 5);
    let mut prev_line = 0u32;
    let mut prev_start = 0u32;
    for tok in raw {
        if tok.len == 0 {
            continue;
        }
        let delta_line = tok.line - prev_line;
        let delta_start = if delta_line == 0 {
            tok.start.saturating_sub(prev_start)
        } else {
            tok.start
        };
        encoded.push(delta_line);
        encoded.push(delta_start);
        encoded.push(tok.len);
        encoded.push(tok.ty);
        encoded.push(tok.mods);
        prev_line = tok.line;
        prev_start = tok.start;
    }
    encoded
}

fn push_multiline_token(
    out: &mut Vec<RawSemToken>,
    src: &str,
    start: usize,
    end: usize,
    ty: u32,
    mods: u32,
) {
    let s = clamp_char_boundary(src, start);
    let e = clamp_char_boundary(src, end);
    if e <= s {
        return;
    }
    let slice = &src[s..e];
    let (mut line, mut col) = offset_to_pos(src, s);
    for (idx, part) in slice.split('\n').enumerate() {
        if idx > 0 {
            line += 1;
            col = 0;
        }
        let clean = part.strip_suffix('\r').unwrap_or(part);
        let len_utf16: u32 = clean.chars().map(|c| c.len_utf16() as u32).sum();
        if len_utf16 > 0 {
            out.push(RawSemToken { line, start: col, len: len_utf16, ty, mods });
        }
    }
}

fn is_flint_keyword(w: &str) -> bool {
    FLINT_KEYWORDS.contains(&w)
}

fn is_builtin_type_name(w: &str) -> bool {
    BUILTIN_TYPE_DOCS.iter().any(|(t, _)| *t == w)
}

// ---------------------------------------------------------------------------
// Static Language Metadata Tables (Keywords, Effects, Types, Methods, Builtins)
// ---------------------------------------------------------------------------

const FLINT_KEYWORDS: &[&str] = &[
    "pub",
    "impl",
    "const",
    "defer",
    "spec",
    "fn",
    "extern",
    "use",
    "struct",
    "linear",
    "enum",
    "match",
    "let",
    "mut",
    "inout",
    "move",
    "with",
    "requires",
    "ensures",
    "invariant",
    "decreases",
    "proof",
    "while",
    "for",
    "in",
    "break",
    "continue",
    "if",
    "else",
    "return",
    "scope",
    "spawn",
    "test",
    "provide",
    "check",
    "true",
    "false",
    "as",
    "forall",
    "theorem",
    "lemma",
    "assert",
    "use_lemma",
    "opaque",
    "reveal",
    "by_cases",
    "induction",
    "sorry",
];

const BUILTIN_EFFECT_DOCS: &[(&str, &str)] = &[
    ("Alloc", "Heap allocation & deallocation (`Buf<T>`, `Vec`, dynamic buffers)."),
    ("Fs", "Filesystem I/O operations (reading, writing, `mmap`)."),
    ("Clock", "Monotonic and wall-clock time queries (`now_ns`)."),
    ("Env", "Environment variables and process CLI arguments."),
    ("Net", "TCP/UDP socket and networking operations."),
    ("Thread", "OS thread spawning and synchronization."),
    ("Tasks", "Structured concurrent `scope` / `spawn` task execution."),
    ("Unsafe", "Explicitly audited low-level escape hatch (`provide { Unsafe }`)."),
    ("Ffi", "Foreign function interface calls (`extern fn`)."),
    ("Cuda", "GPU / CUDA kernel dispatch."),
];

const ATTRIBUTE_COMPLETIONS: &[(&str, &str, &str)] = &[
    ("export", "@export / @export(\"name\")", "Export function symbol for C, Python (`--emit py`), or JS/WASM (`--emit js`)."),
    ("inline", "@inline", "Force-inline this function at every call site (compile error if recursive)."),
    ("noinline", "@noinline", "Prevent inlining to keep cold error paths out of hot register frames."),
    ("cfg", "@cfg(arm64 | x86_64 | wasm32 | !flag)", "Conditionally compile this item for matching target/user cfg flags."),
    ("trusted", "@trusted", "Mark a function as audited by `flint explain --assumptions`."),
    ("embed_bytes", "@embed_bytes(\"rel/path\")", "Embed a static file at compile time as `Slice<u8>`."),
    ("embed_str", "@embed_str(\"rel/path\")", "Embed a UTF-8 text file at compile time as `str`."),
    ("link", "@link(framework = \"...\" | lib = \"...\")", "Link a macOS framework (`LC_LOAD_DYLIB`) or shared library (`DT_NEEDED`)."),
];

const BUILTIN_TYPE_DOCS: &[(&str, &str)] = &[
    ("bool", "Boolean primitive (`true` or `false`)."),
    ("u8", "Unsigned 8-bit integer (`0..=255`)."),
    ("u16", "Unsigned 16-bit integer."),
    ("u32", "Unsigned 32-bit integer."),
    ("u64", "Unsigned 64-bit integer."),
    ("u128", "Unsigned 128-bit integer (`0..=340282366920938463463374607431768211455`)."),
    ("usize", "Pointer-sized unsigned integer used for lengths and indices."),
    ("i8", "Signed 8-bit integer."),
    ("i16", "Signed 16-bit integer."),
    ("i32", "Signed 32-bit integer."),
    ("i64", "Signed 64-bit integer."),
    ("i128", "Signed 128-bit integer (`-2^127..=2^127-1`)."),
    ("isize", "Pointer-sized signed integer."),
    ("f32", "IEEE-754 32-bit floating-point scalar."),
    ("f64", "IEEE-754 64-bit floating-point scalar."),
    ("str", "Borrowed UTF-8 byte slice."),
    ("void", "Empty unit return type."),
    ("Slice", "Borrowed contiguous view `Slice<T>` with bounds-checked `.len`."),
    ("Buf", "Owned linear growable buffer `Buf<T>` (must be `.free()`d once)."),
    ("Box", "Owned linear single-object heap allocation `Box<T>` (supports recursive enums)."),
    ("Option", "Built-in optional value `Option<T>` (`Some(T)` | `None`), linear when `T` is linear."),
    ("Result", "Built-in fallible result `Result<T, E>` (`Ok(T)` | `Err(E)`), usable with `?`."),
    ("AtomicU32", "Linear hardware-atomic 32-bit unsigned integer (`ldar`/`stlr`, `lock xadd`/`cmpxchg`)."),
    ("AtomicU64", "Linear hardware-atomic 64-bit unsigned integer."),
    ("AtomicBool", "Linear hardware-atomic boolean."),
    ("FnPtr", "C-ABI function pointer (`FnPtr` or `extern \"C\" fn(...) -> ...`)."),
    ("BufU8", "Alias for `Buf<u8>`."),
    ("BufU16", "Alias for `Buf<u16>`."),
    ("BufU32", "Alias for `Buf<u32>`."),
    ("BufU64", "Alias for `Buf<u64>`."),
    ("BufI128", "Alias for `Buf<i128>`."),
    ("BufU128", "Alias for `Buf<u128>`."),
    ("BufI32", "Alias for `Buf<i32>`."),
    ("BufI64", "Alias for `Buf<i64>`."),
    ("BufF32", "Alias for `Buf<f32>`."),
    ("BufF64", "Alias for `Buf<f64>`."),
    ("u8xN", "Portable native-width `u8` SIMD vector: 16B (NEON/SSE2/WASM128), 32B (AVX2), 64B (AVX-512)."),
    ("f32xN", "Portable native-width `f32` SIMD vector: 4 (NEON/SSE2/WASM128), 8 (AVX2), 16 (AVX-512) lanes."),
    ("f64xN", "Portable native-width `f64` SIMD vector: 2 (NEON/SSE2/WASM128), 4 (AVX2), 8 (AVX-512) lanes."),
    ("u8x16", "Fixed 128-bit vector of 16 `u8` lanes."),
    ("u8x16Mask", "16-lane byte comparison mask for `u8x16`."),
    ("u8x32", "Fixed 256-bit AVX2 vector of 32 `u8` lanes."),
    ("u8x64", "Fixed 512-bit AVX-512 vector of 64 `u8` lanes."),
    ("i16x8", "Fixed 128-bit SIMD vector of 8 signed `i16` lanes (`add`, `sub`, `mul`, `shr_s`, `pack_u8_sat`)."),
    ("f32x4", "Fixed 128-bit vector of 4 `f32` lanes."),
    ("f32x8", "Fixed 256-bit AVX2 vector of 8 `f32` lanes."),
    ("f32x16", "Fixed 512-bit AVX-512 vector of 16 `f32` lanes."),
    ("f64x2", "Fixed 128-bit vector of 2 `f64` lanes."),
    ("f64x4", "Fixed 256-bit AVX2 vector of 4 `f64` lanes."),
    ("f64x8", "Fixed 512-bit AVX-512 vector of 8 `f64` lanes."),
    ("Target", "Compile-time target architecture queries (`Target.is_arm64`, `Target.is_x86_64`, `Target.is_wasm32`)."),
    ("Cpu", "Runtime CPU feature detection (`Cpu.has_avx2()`, `Cpu.has_avx512()`)."),
];

const BUILTIN_FN_DOCS: &[(&str, &str, &str)] = &[
    ("select", "(cond: bool, if_true: T, if_false: T) -> T", "Branchless conditional select (`csel` / `cmov`); evaluates both arms."),
    ("consume", "(move val: T)", "Explicitly consume a `linear struct` after releasing its inner resources."),
    ("fma", "(a: F, b: F, c: F) -> F", "Fused multiply-add `a * b + c` in a single hardware instruction."),
    ("sqrt", "(x: F) -> F", "Hardware square root (`fsqrt` / `sqrts`)."),
    ("floor", "(x: F) -> F", "Hardware IEEE-754 floor rounding."),
    ("ceil", "(x: F) -> F", "Hardware IEEE-754 ceiling rounding."),
    ("round", "(x: F) -> F", "Hardware IEEE-754 round-to-nearest-even."),
    ("trunc", "(x: F) -> F", "Hardware IEEE-754 truncation toward zero."),
    ("fmt", "(inout out: StrBuf, template: str, ...)", "Compile-time zero-overhead string formatting into a `StrBuf`."),
    ("fmt_ln", "(inout out: StrBuf, template: str, ...)", "Compile-time zero-overhead string formatting with trailing newline."),
    ("eq", "(a: T, b: T) -> bool", "Structural equality intrinsic for scalars, POD structs, and byte slices/StrBuf."),
    ("cmp_ord", "(a: T, b: T) -> i32", "Structural three-way ordering (`-1`, `0`, `+1`) intrinsic."),
    ("fast_hash_of", "(x: T) -> u64", "Fast wyhash/FxHash structural hash for trusted keys."),
    ("sip_hash_of", "(x: T, k0: u64, k1: u64) -> u64", "Keyed SipHash-1-3 DoS-resistant structural hash."),
    ("abs", "(x: F) -> F", "Floating-point absolute value."),
    ("min", "(a: T, b: T) -> T", "Minimum of two scalar values."),
    ("max", "(a: T, b: T) -> T", "Maximum of two scalar values."),
    ("f32_to_bits", "(x: f32) -> u32", "Bitcast IEEE-754 `f32` to raw `u32` bits."),
    ("f32_from_bits", "(u: u32) -> f32", "Bitcast raw `u32` bits to IEEE-754 `f32`."),
    ("f64_to_bits", "(x: f64) -> u64", "Bitcast IEEE-754 `f64` to raw `u64` bits."),
    ("f64_from_bits", "(u: u64) -> f64", "Bitcast raw `u64` bits to IEEE-754 `f64`."),
    ("now_ns", "() -> u64 with { Clock }", "Monotonic high-resolution clock timestamp in nanoseconds."),
    ("print_u64", "(val: u64)", "Print an unsigned 64-bit integer to stdout."),
    ("print_f64", "(val: f64)", "Print a 64-bit floating-point number to stdout."),
    ("print_str", "(s: str)", "Print a string slice to stdout."),
];

const BUF_ASSOC_FNS: &[(&str, &str, &str)] = &[
    ("new", "() -> Buf<T> with { Alloc }", "Allocate an empty growable buffer."),
    ("with_cap", "(cap: usize) -> Buf<T> with { Alloc }", "Allocate a buffer with reserved capacity `cap`."),
    ("zeros", "(len: usize) -> Buf<T> with { Alloc }", "Allocate a zero-initialized buffer of length `len`."),
];

const BUF_METHODS: &[(&str, &str, &str)] = &[
    ("len", "-> usize", "Current number of elements in the buffer."),
    ("cap", "-> usize", "Allocated element capacity of the buffer."),
    ("push", "(val: T) with { Alloc }", "Append one element to the end of the buffer."),
    ("pop", "() -> T", "Remove and return the last element."),
    ("clear", "()", "Reset buffer length to 0 while keeping allocated capacity."),
    ("fill", "(val: T)", "Fill every element in `0..self.len` with `val`."),
    ("swap", "(i: usize, j: usize)", "Exchange two elements (requires Tier-1 proof `i < len` and `j < len`)."),
    ("resize", "(new_len: usize, val: T) with { Alloc }", "Resize buffer to `new_len`, filling new slots with `val`."),
    ("extend_slice", "(s: Slice<T>) with { Alloc }", "Append all elements from `s` onto the buffer."),
    ("as_slice", "() -> Slice<T>", "Borrow the entire buffer as a read-only `Slice<T>`."),
    ("slice", "(lo: usize, hi: usize) -> Slice<T>", "Borrow sub-range `lo..hi` as a `Slice<T>`."),
    ("free", "() with { Alloc }", "Consume the linear buffer and release its backing memory."),
];

const SLICE_METHODS: &[(&str, &str, &str)] = &[
    ("len", "-> usize", "Number of elements in the slice."),
    ("slice", "(lo: usize, hi: usize) -> Slice<T>", "Borrow sub-range `lo..hi` as a `Slice<T>`."),
];

const WIDE_BYTE_LOAD_METHODS: &[(&str, &str, &str)] = &[
    ("load_u32_le", "(i: usize) -> u32", "Safe unaligned little-endian `u32` load (requires Tier-1 proof `i + 4 <= len`)."),
    ("load_u64_le", "(i: usize) -> u64", "Safe unaligned little-endian `u64` load (requires Tier-1 proof `i + 8 <= len`)."),
];

const WIDE_BYTE_STORE_METHODS: &[(&str, &str, &str)] = &[
    ("store_u32_le", "(i: usize, val: u32)", "Safe unaligned little-endian `u32` store (requires Tier-1 proof `i + 4 <= len`)."),
    ("store_u64_le", "(i: usize, val: u64)", "Safe unaligned little-endian `u64` store (requires Tier-1 proof `i + 8 <= len`)."),
];

const SIMD_ASSOC_FNS: &[(&str, &str, &str)] = &[
    ("lanes", "() -> usize", "Compile-time lane count for the active target SIMD width."),
    ("splat", "(val) -> Self", "Broadcast scalar `val` into every SIMD lane."),
    ("load", "(buf, i: usize) -> Self", "Bounds-proven vector load starting at element index `i`."),
];

const U8_SIMD_METHODS: &[(&str, &str, &str)] = &[
    ("add", "(rhs) -> Self", "Lane-wise wrapping byte addition."),
    ("sub", "(rhs) -> Self", "Lane-wise wrapping byte subtraction."),
    ("avg", "(rhs) -> Self", "Lane-wise unsigned average `(a + b) >> 1`."),
    ("or", "(rhs) -> Self", "Bitwise OR across all lanes."),
    ("eq", "(rhs) -> Mask", "Lane-wise equality comparison mask."),
    ("count_eq", "(rhs) -> u64", "Count lanes where `self[k] == rhs[k]`."),
    ("eq_mask", "(rhs) -> u64", "Bitmask of lanes where `self[k] == rhs[k]`."),
    ("any_nonzero", "() -> bool", "Returns `true` if any lane is non-zero."),
    ("store", "(inout buf, i: usize)", "Bounds-proven vector store at index `i`."),
];

const FLOAT_SIMD_METHODS: &[(&str, &str, &str)] = &[
    ("add", "(rhs) -> Self", "Lane-wise floating-point addition."),
    ("sub", "(rhs) -> Self", "Lane-wise floating-point subtraction."),
    ("mul", "(rhs) -> Self", "Lane-wise floating-point multiplication."),
    ("div", "(rhs) -> Self", "Lane-wise floating-point division."),
    ("min", "(rhs) -> Self", "Lane-wise floating-point minimum."),
    ("max", "(rhs) -> Self", "Lane-wise floating-point maximum."),
    ("fma", "(a, b) -> Self", "Fused multiply-add `a * b + self` across all lanes."),
    ("hsum", "() -> f32|f64", "Horizontal sum reduction across all SIMD lanes."),
    ("store", "(inout buf, i: usize)", "Bounds-proven vector store at index `i`."),
];

const TARGET_MEMBERS: &[(&str, &str, &str)] = &[
    ("is_arm64", "bool", "Compile-time constant `true` when targeting ARM64."),
    ("is_x86_64", "bool", "Compile-time constant `true` when targeting x86-64."),
    ("is_wasm32", "bool", "Compile-time constant `true` when targeting WebAssembly."),
    ("simd_bits", "usize", "Active SIMD register width in bits (`128`, `256`, or `512`)."),
];

const CPU_MEMBERS: &[(&str, &str, &str)] = &[
    ("has_avx2", "() -> bool", "Runtime CPUID + XGETBV check for AVX2 + FMA support."),
    ("has_avx512", "() -> bool", "Runtime CPUID + XGETBV check for AVX-512F/BW/VL support."),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_roundtrip_escapes_and_surrogates() {
        let raw = r#"{"msg":"hello \"world\"\n\t\u0041\uD83D\uDE00","n":-42,"ok":true,"nil":null,"arr":[1,2.5]}"#;
        let parsed = JsonParser::parse(raw).expect("parse json");
        assert_eq!(parsed.get("msg").and_then(Json::as_str), Some("hello \"world\"\n\tA😀"));
        assert_eq!(parsed.get("n"), Some(&Json::Int(-42)));
        assert_eq!(parsed.get("ok"), Some(&Json::Bool(true)));
        assert_eq!(parsed.get("nil"), Some(&Json::Null));
        let re = JsonParser::parse(&parsed.to_json_string()).expect("reparse");
        assert_eq!(re, parsed);
    }

    #[test]
    fn utf16_position_conversion() {
        let src = "fn main() {\n  // 😀 ok\n  let x = 1\n}\n";
        let emoji_off = src.find('😀').unwrap();
        let ok_off = src.find("ok").unwrap();
        // Emoji is 4 UTF-8 bytes and 2 UTF-16 code units.
        assert_eq!(offset_to_pos(src, emoji_off), (1, 5));
        assert_eq!(offset_to_pos(src, ok_off), (1, 8));
        assert_eq!(pos_to_offset(src, 1, 8), ok_off);
    }
}
