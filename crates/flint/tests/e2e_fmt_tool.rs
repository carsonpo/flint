//! Exhaustive tests for `flint fmt` formatter engine, CLI subcommand, repo-wide stress testing,
//! semantic/proof preservation, and LSP `textDocument/formatting`.

use flint_syntax::fmt::format_source;
use flint_syntax::lexer::{lex, TokenKind};
use flint_syntax::parse;
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

fn flint_bin() -> &'static str {
    env!("CARGO_BIN_EXE_flint")
}

fn repo_root() -> PathBuf {
    // CARGO_MANIFEST_DIR = <repo>/crates/flint
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn unique_temp_dir(prefix: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("flint_fmt_test_{prefix}_{pid}_{n}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Extract every trimmed `//...` comment outside string literals via the Flint lexer.
fn extract_comments(src: &str) -> BTreeMap<String, usize> {
    let norm = src.replace("\r\n", "\n").replace('\r', "\n");
    let tokens = lex(&norm).expect("extract_comments requires lexable source");
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut prev_end = 0usize;
    for tok in &tokens {
        let gap_end = if tok.kind == TokenKind::Eof {
            norm.len()
        } else {
            tok.span.start
        };
        let gap = &norm[prev_end..gap_end];
        for line in gap.split('\n') {
            let trimmed = line.trim();
            if trimmed.starts_with("//") {
                *counts.entry(trimmed.to_string()).or_insert(0) += 1;
            }
        }
        if tok.kind == TokenKind::Eof {
            break;
        }
        prev_end = tok.span.end;
    }
    counts
}

fn collect_fl_files_under(dir: &Path, out: &mut Vec<PathBuf>) {
    if !dir.exists() {
        return;
    }
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|x| x.path()))
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect_fl_files_under(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("fl") {
            out.push(path);
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Canonical Formatting Rules & Edge Cases
// ---------------------------------------------------------------------------

#[test]
fn fmt_canonical_rules_and_edge_cases() {
    let ugly = "@cfg(not(wasm32))\r\n\
@link(lib=\"m\")\r\n\
@cfg(macos) @inline pub fn   compute<T,U>(  x:Map < u64 , Option < Box < Expr > > > ,  inout  buf : Buf < u8 > ,  arr : [ 16 ] u64 ,  n : u64 in 0 ..= 10 ) -> Result < u64 , Err > with{Alloc,Fs}\r\n\
requires n>=0&&n<=10\r\n\
ensures result>=0\r\n\
{\r\n\
\r\n\
let   mut   acc : i64 = - x + ! b as i64 + * p\r\n\
let raw = r#\"hello \"world\"  raw\"#\r\n\
let hex = 0xDEAD_BEEF\r\n\
let flt = 1.0e-5\r\n\
let emb = @embed_bytes( \"fixtures/a.bin\" )\r\n\
let val = parse( x )?.y\r\n\
let tf = helper :: < u64 , i32 >( acc as u64 )\r\n\
let b0 = Buf < Pair < u64 , u32 > > :: new( )\r\n\
let pt = Point{x:1,y:2}\r\n\
let empty_pt = Point{ }\r\n\
'outer : while acc < 100\r\n\
invariant acc>=0\r\n\
decreases 100-acc\r\n\
{\r\n\
for   i   in   0 .. n {\r\n\
if   i == 5 { continue 'outer }\r\n\
if   i == 9 { break 'outer }\r\n\
}\r\n\
acc = acc + 1\r\n\
}\r\n\
if   let   Option :: Some( v ) = opt {\r\n\
fmt_ln( inout buf , \"v={}\" , v )\r\n\
}\r\n\
else   if   flag {\r\n\
fmt( inout buf , \"flag\" )\r\n\
}\r\n\
else {\r\n\
let m = match ( a , b ) {\r\n\
( 0 , y ) if y > 0 => { y + 1 } ,\r\n\
( _ , _ ) => 0 ,\r\n\
}\r\n\
}\r\n\
while   let   Option :: Some( item ) = next( ) {\r\n\
use_item( item )\r\n\
}\r\n\
return   Ok( tf )\r\n\
\r\n\
}\r\n\
proof{\r\n\
omega\r\n\
}\r\n\
\r\n\
\r\n\
extern  \"C\"  fn  puts( s : Slice < u8 > ) -> i32 with { Ffi }\r\n";

    let formatted = format_source(ugly).expect("ugly valid Flint should format cleanly");

    let expected = "@cfg(not(wasm32))
@link(lib = \"m\")
@cfg(macos)
@inline
pub fn compute<T, U>(x: Map<u64, Option<Box<Expr>>>, inout buf: Buf<u8>, arr: [16]u64, n: u64 in 0..=10) -> Result<u64, Err> with { Alloc, Fs }
  requires n >= 0 && n <= 10
  ensures result >= 0
{
  let mut acc: i64 = -x + !b as i64 + *p
  let raw = r#\"hello \"world\"  raw\"#
  let hex = 0xDEAD_BEEF
  let flt = 1.0e-5
  let emb = @embed_bytes(\"fixtures/a.bin\")
  let val = parse(x)?.y
  let tf = helper::<u64, i32>(acc as u64)
  let b0 = Buf<Pair<u64, u32>>::new()
  let pt = Point { x: 1, y: 2 }
  let empty_pt = Point {}
  'outer: while acc < 100
    invariant acc >= 0
    decreases 100 - acc
  {
    for i in 0..n {
      if i == 5 { continue 'outer }
      if i == 9 { break 'outer }
    }
    acc = acc + 1
  }
  if let Option::Some(v) = opt {
    fmt_ln(inout buf, \"v={}\", v)
  } else if flag {
    fmt(inout buf, \"flag\")
  } else {
    let m = match (a, b) {
      (0, y) if y > 0 => { y + 1 },
      (_, _) => 0,
    }
  }
  while let Option::Some(item) = next() {
    use_item(item)
  }
  return Ok(tf)
} proof {
  omega
}

extern \"C\" fn puts(s: Slice<u8>) -> i32 with { Ffi }
";

    assert_eq!(formatted, expected);
    assert!(parse(&formatted).is_ok(), "formatted output must parse cleanly");
    assert_eq!(
        format_source(&formatted).unwrap(),
        formatted,
        "formatting must be strictly idempotent"
    );
}

#[test]
fn fmt_rejects_syntax_error_with_exact_diag() {
    let bad = "fn broken(x: u64 -> u64 {\n  x + 1\n}\n";
    let expected_err = parse(bad).unwrap_err();
    let fmt_err = format_source(bad).unwrap_err();
    assert_eq!(fmt_err.code, expected_err.code);
    assert_eq!(fmt_err.span, expected_err.span);
    assert_eq!(fmt_err.message, expected_err.message);
}

#[test]
fn fmt_empty_and_comment_only_files() {
    assert_eq!(format_source("").unwrap(), "");
    assert_eq!(format_source("   \r\n\t\n\n  ").unwrap(), "");
    let comment_only = "  // first line  \r\n\r\n\r\n  /// doc line  ";
    let formatted = format_source(comment_only).unwrap();
    assert_eq!(formatted, "// first line\n\n/// doc line\n");
    assert_eq!(format_source(&formatted).unwrap(), formatted);
}

// ---------------------------------------------------------------------------
// 2. Comment Preservation Torture Test
// ---------------------------------------------------------------------------

#[test]
fn fmt_comment_preservation_torture() {
    let src = "// ============================================================================\r\n\
// Banner Comment\r\n\
// ============================================================================\r\n\
\r\n\
/// Doc comment on struct\r\n\
/// Second doc line\r\n\
pub struct Foo {\r\n\
    // field a comment\r\n\
    a: u64,    // inline field a\r\n\
\r\n\
\r\n\
    // field b comment after collapsed blanks\r\n\
    b: u64, // inline field b\r\n\
}\r\n\
\r\n\
/// Doc comment on empty-body fn with inner comment\r\n\
fn empty_with_comment() {\r\n\
\r\n\
    // TODO: implement me\r\n\
\r\n\
}\r\n\
\r\n\
fn branches(x: i64) -> i64 {\r\n\
    let a = 1   // inline let\r\n\
    if x > 0 {\r\n\
        // positive path\r\n\
        a + 1\r\n\
    }\r\n\
    // comment between if and else must not be dropped!\r\n\
    else {\r\n\
        // match with comments between arms\r\n\
        match x {\r\n\
            // arm zero\r\n\
            0 => 10, // inline arm zero\r\n\
            // arm fallback\r\n\
            _ => -a,\r\n\
            // trailing comment before match close\r\n\
        }\r\n\
    }\r\n\
    // trailing comment before fn close\r\n\
} // inline after fn close\r\n\
// final EOF comment\r\n";

    let formatted = format_source(src).expect("comment torture test should format");
    assert!(parse(&formatted).is_ok(), "formatted output must parse");

    let orig_comments = extract_comments(src);
    let fmt_comments = extract_comments(&formatted);
    assert_eq!(orig_comments, fmt_comments, "ZERO comments may be dropped or altered");

    // Verify canonical inline spacing (`  //`) and comment alignment inside empty block
    assert!(formatted.contains("  a: u64,  // inline field a\n"));
    assert!(formatted.contains("fn empty_with_comment() {\n  // TODO: implement me\n}\n"));
    assert!(formatted.contains("  }\n  // comment between if and else must not be dropped!\n  else {\n"));
    assert!(formatted.contains("}  // inline after fn close\n// final EOF comment\n"));

    // Strictly idempotent
    let second = format_source(&formatted).unwrap();
    assert_eq!(second, formatted, "comment torture formatting must be idempotent");
}

// ---------------------------------------------------------------------------
// 3. Repo-Wide Stress Test (std/, packages/, examples/, benchmarks/)
// ---------------------------------------------------------------------------

#[test]
fn fmt_repo_wide_stress_and_idempotence() {
    let root = repo_root();
    let mut files = Vec::new();
    for dir in ["std", "packages", "examples", "benchmarks"] {
        collect_fl_files_under(&root.join(dir), &mut files);
    }
    assert!(
        files.len() >= 50,
        "expected >= 50 .fl files across std/packages/examples/benchmarks, found {}",
        files.len()
    );

    let mut tested_count = 0usize;
    let mut total_loc = 0usize;

    for path in &files {
        let rel = path.strip_prefix(&root).unwrap_or(path);
        let src = std::fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", rel.display()));

        if parse(&src).is_err() {
            // Skip intentionally invalid test fixtures (if any).
            continue;
        }
        tested_count += 1;
        total_loc += src.lines().count();

        let formatted = format_source(&src)
            .unwrap_or_else(|e| panic!("format_source failed on {}: {e:?}", rel.display()));

        // 1. Formatted code MUST parse cleanly.
        if let Err(e) = parse(&formatted) {
            panic!(
                "formatted output failed to parse for {}: {} (span {:?})",
                rel.display(),
                e.message,
                e.span
            );
        }

        // 2. Strict idempotence: format(format(x)) == format(x).
        let second = format_source(&formatted)
            .unwrap_or_else(|e| panic!("second format_source failed on {}: {e:?}", rel.display()));
        if second != formatted {
            // Show first differing line for easy diagnosis.
            let mut diff_info = String::new();
            for (idx, (l1, l2)) in formatted.lines().zip(second.lines()).enumerate() {
                if l1 != l2 {
                    diff_info = format!("line {}:\n  pass1: {:?}\n  pass2: {:?}", idx + 1, l1, l2);
                    break;
                }
            }
            panic!(
                "non-idempotent formatting on {} ({} lines vs {} lines): {}",
                rel.display(),
                formatted.lines().count(),
                second.lines().count(),
                diff_info
            );
        }

        // 3. Zero comments lost or duplicated.
        let orig_comments = extract_comments(&src);
        let fmt_comments = extract_comments(&formatted);
        assert_eq!(
            orig_comments,
            fmt_comments,
            "comment mismatch on {}",
            rel.display()
        );
    }

    assert!(tested_count >= 50, "expected >= 50 parsed .fl files, tested {tested_count}");
    eprintln!(
        "[fmt_repo_wide_stress] verified {tested_count}/{} .fl files ({total_loc} LOC): 100% parse, 100% idempotent, 0 comments lost",
        files.len()
    );
}

#[test]
fn fmt_preserves_typecheck_bounds_and_formal_proofs() {
    let root = repo_root();
    let tmp = unique_temp_dir("semantic_check");
    let std_dir = root.join("std");

    let targets = [
        "std/string.fl",
        "std/collections/hashmap.fl",
        "std/utf8.fl",
        "examples/canary_compiler_frontend.fl",
    ];

    for rel in targets {
        let src = std::fs::read_to_string(root.join(rel)).unwrap();
        let formatted = format_source(&src).unwrap();
        let fname = rel.replace('/', "_");
        let tmp_file = tmp.join(&fname);
        std::fs::write(&tmp_file, &formatted).unwrap();

        let out = Command::new(flint_bin())
            .args(["check", "--no-cache"])
            .arg(&tmp_file)
            .env("FLINT_STD", &std_dir)
            .output()
            .expect("failed to run flint check");

        assert!(
            out.status.success(),
            "flint check failed on formatted {rel}:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // Also run `flint explain --proof` on formatted `std/utf8.fl`!
    let utf8_tmp = tmp.join("std_utf8.fl");
    let proof_out = Command::new(flint_bin())
        .args(["explain", "--proof"])
        .arg(&utf8_tmp)
        .env("FLINT_STD", &std_dir)
        .output()
        .expect("failed to run flint explain --proof");

    assert!(
        proof_out.status.success(),
        "flint explain --proof failed on formatted std/utf8.fl:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&proof_out.stdout),
        String::from_utf8_lossy(&proof_out.stderr)
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

// ---------------------------------------------------------------------------
// 4. CLI E2E Tests (`flint fmt`)
// ---------------------------------------------------------------------------

#[test]
fn cli_fmt_check_diff_inplace_stdin_and_recursive() {
    let tmp = unique_temp_dir("cli");
    let sample = tmp.join("sample.fl");
    let ugly = "fn   add( a:i64 , b:i64 )->i64{\nlet c=a+b\nreturn c\n}\n";
    let expected = "fn add(a: i64, b: i64) -> i64 {\n  let c = a + b\n  return c\n}\n";
    std::fs::write(&sample, ugly).unwrap();

    // 1. `--check` exits 1 on unformatted file and does NOT modify it.
    let out = Command::new(flint_bin())
        .args(["fmt", "--check"])
        .arg(&sample)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("sample.fl"),
        "expected unformatted file path on stdout, got: {}",
        String::from_utf8_lossy(&out.stdout)
    );
    assert_eq!(std::fs::read_to_string(&sample).unwrap(), ugly);

    // 2. `--diff` prints unified diff and does NOT modify file.
    let out = Command::new(flint_bin())
        .args(["fmt", "--diff"])
        .arg(&sample)
        .output()
        .unwrap();
    assert!(out.status.success());
    let diff_text = String::from_utf8_lossy(&out.stdout);
    assert!(diff_text.contains("--- a/"), "missing --- header: {diff_text}");
    assert!(diff_text.contains("+++ b/"), "missing +++ header: {diff_text}");
    assert!(diff_text.contains("@@ "), "missing @@ hunk header: {diff_text}");
    assert!(diff_text.contains("-fn   add("), "missing deleted line: {diff_text}");
    assert!(diff_text.contains("+fn add(a: i64, b: i64) -> i64 {"), "missing added line: {diff_text}");
    assert_eq!(std::fs::read_to_string(&sample).unwrap(), ugly);

    // 3. `--check --diff` prints unified diff, does NOT modify file, and exits 1.
    let out = Command::new(flint_bin())
        .args(["fmt", "--check", "--diff"])
        .arg(&sample)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stdout).contains("@@ "));
    assert_eq!(std::fs::read_to_string(&sample).unwrap(), ugly);

    // 4. Default `flint fmt` formats in-place.
    let out = Command::new(flint_bin())
        .args(["fmt"])
        .arg(&sample)
        .output()
        .unwrap();
    assert!(out.status.success());
    assert_eq!(std::fs::read_to_string(&sample).unwrap(), expected);

    // 5. `--check` now exits 0 and second `flint fmt` preserves mtime (does not rewrite).
    let mtime_before = std::fs::metadata(&sample).unwrap().modified().unwrap();
    let out = Command::new(flint_bin())
        .args(["fmt", "--check"])
        .arg(&sample)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0));

    let out = Command::new(flint_bin())
        .args(["fmt"])
        .arg(&sample)
        .output()
        .unwrap();
    assert!(out.status.success());
    let mtime_after = std::fs::metadata(&sample).unwrap().modified().unwrap();
    assert_eq!(mtime_before, mtime_after, "already-formatted file must not be rewritten");

    // 6. `--stdin` formats stdin to stdout.
    let mut child = Command::new(flint_bin())
        .args(["fmt", "--stdin"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(ugly.as_bytes()).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    assert_eq!(String::from_utf8_lossy(&out.stdout), expected);

    // 7. `--stdin` on syntax error returns non-zero and prints diagnostic to stderr.
    let mut child = Command::new(flint_bin())
        .args(["fmt", "--stdin"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(b"fn bad(x: {\n").unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("F101") || stderr.contains("error"), "expected diagnostic on stderr: {stderr}");

    // 8. Recursive directory formatting skips `.git`, `target`, `.flint`, `node_modules`.
    let tree = tmp.join("tree");
    let nested = tree.join("src/nested");
    let skip_git = tree.join(".git");
    let skip_target = tree.join("target");
    let skip_flint = tree.join(".flint");
    let skip_nm = tree.join("node_modules");
    for d in [&nested, &skip_git, &skip_target, &skip_flint, &skip_nm] {
        std::fs::create_dir_all(d).unwrap();
    }
    let nested_file = nested.join("mod.fl");
    let git_file = skip_git.join("ignored.fl");
    let target_file = skip_target.join("ignored.fl");
    let flint_file = skip_flint.join("ignored.fl");
    let nm_file = skip_nm.join("ignored.fl");
    for f in [&nested_file, &git_file, &target_file, &flint_file, &nm_file] {
        std::fs::write(f, ugly).unwrap();
    }

    let out = Command::new(flint_bin())
        .args(["fmt"])
        .arg(&tree)
        .output()
        .unwrap();
    assert!(out.status.success());
    assert_eq!(std::fs::read_to_string(&nested_file).unwrap(), expected);
    // Skipped directories must be completely untouched!
    assert_eq!(std::fs::read_to_string(&git_file).unwrap(), ugly);
    assert_eq!(std::fs::read_to_string(&target_file).unwrap(), ugly);
    assert_eq!(std::fs::read_to_string(&flint_file).unwrap(), ugly);
    assert_eq!(std::fs::read_to_string(&nm_file).unwrap(), ugly);

    let _ = std::fs::remove_dir_all(&tmp);
}

// ---------------------------------------------------------------------------
// 5. LSP `textDocument/formatting` E2E Test
// ---------------------------------------------------------------------------

struct LspClient {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl LspClient {
    fn spawn() -> Self {
        let mut child = Command::new(flint_bin())
            .arg("lsp")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("failed to spawn flint lsp");
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        Self { child, stdin, stdout }
    }

    fn send(&mut self, body: &str) {
        let header = format!("Content-Length: {}\r\n\r\n", body.len());
        self.stdin.write_all(header.as_bytes()).unwrap();
        self.stdin.write_all(body.as_bytes()).unwrap();
        self.stdin.flush().unwrap();
    }

    fn read_msg(&mut self) -> String {
        let mut content_len = 0usize;
        let mut line = String::new();
        loop {
            line.clear();
            let n = self.stdout.read_line(&mut line).unwrap();
            assert!(n > 0, "unexpected EOF from flint lsp");
            let t = line.trim_end_matches(['\r', '\n']);
            if t.is_empty() {
                break;
            }
            if let Some((k, v)) = t.split_once(':') {
                if k.trim().eq_ignore_ascii_case("content-length") {
                    content_len = v.trim().parse().unwrap();
                }
            }
        }
        let mut buf = vec![0u8; content_len];
        self.stdout.read_exact(&mut buf).unwrap();
        String::from_utf8(buf).unwrap()
    }

    fn read_response(&mut self, id: u64) -> String {
        let needle = format!("\"id\":{id}");
        loop {
            let msg = self.read_msg();
            if msg.contains(&needle) {
                return msg;
            }
        }
    }

    fn shutdown(mut self) {
        self.send(r#"{"jsonrpc":"2.0","id":999,"method":"shutdown","params":null}"#);
        let _ = self.read_response(999);
        self.send(r#"{"jsonrpc":"2.0","method":"exit","params":null}"#);
        let status = self.child.wait().unwrap();
        assert!(status.success());
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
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
    out.push('"');
    out
}

/// Minimal extractor for `"newText":"..."` inside a JSON response.
fn extract_json_string_field(json: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\":\"");
    let start = json.find(&pat)? + pat.len();
    let bytes = json.as_bytes();
    let mut i = start;
    let mut out = String::new();
    while i < bytes.len() {
        match bytes[i] {
            b'"' => return Some(out),
            b'\\' => {
                i += 1;
                match bytes[i] {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    other => out.push(other as char),
                }
                i += 1;
            }
            _ => {
                let ch = json[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
            }
        }
    }
    None
}

#[test]
fn lsp_text_document_formatting_e2e() {
    let tmp = unique_temp_dir("lsp_fmt");
    let file_path = tmp.join("fmt_demo.fl");
    let uri = format!("file://{}", file_path.display());

    let ugly = "fn   double( x:i64 )->i64{\nlet y=x*2 // double it\nreturn y\n}";
    let expected = "fn double(x: i64) -> i64 {\n  let y = x * 2  // double it\n  return y\n}\n";

    let mut client = LspClient::spawn();

    // 1. `initialize` advertises `documentFormattingProvider: true`.
    client.send(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"capabilities":{}}}"#);
    let init_resp = client.read_response(1);
    assert!(
        init_resp.contains("\"documentFormattingProvider\":true"),
        "initialize response missing documentFormattingProvider: {init_resp}"
    );
    client.send(r#"{"jsonrpc":"2.0","method":"initialized","params":{}}"#);

    // 2. `didOpen` with unformatted source (no trailing newline: 4 lines, end at line 3, char 1).
    let open_msg = format!(
        r#"{{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{{"textDocument":{{"uri":{},"languageId":"flint","version":1,"text":{}}}}}}}"#,
        json_escape(&uri),
        json_escape(ugly)
    );
    client.send(&open_msg);

    // 3. `textDocument/formatting` returns a single TextEdit replacing (0,0)..(3,1) with formatted text.
    let fmt_req = format!(
        r#"{{"jsonrpc":"2.0","id":2,"method":"textDocument/formatting","params":{{"textDocument":{{"uri":{}}},"options":{{"tabSize":2,"insertSpaces":true}}}}}}"#,
        json_escape(&uri)
    );
    client.send(&fmt_req);
    let fmt_resp = client.read_response(2);
    assert!(
        fmt_resp.contains(r#""start":{"line":0,"character":0}"#),
        "unexpected edit start: {fmt_resp}"
    );
    assert!(
        fmt_resp.contains(r#""end":{"line":3,"character":1}"#),
        "unexpected edit end: {fmt_resp}"
    );
    let new_text = extract_json_string_field(&fmt_resp, "newText")
        .expect("missing newText in formatting response");
    assert_eq!(new_text, expected);

    // 4. Apply edit via `didChange` and re-request `textDocument/formatting` -> returns `[]`!
    let change_msg = format!(
        r#"{{"jsonrpc":"2.0","method":"textDocument/didChange","params":{{"textDocument":{{"uri":{},"version":2}},"contentChanges":[{{"text":{}}}]}}}}"#,
        json_escape(&uri),
        json_escape(&new_text)
    );
    client.send(&change_msg);

    let fmt_req2 = format!(
        r#"{{"jsonrpc":"2.0","id":3,"method":"textDocument/formatting","params":{{"textDocument":{{"uri":{}}},"options":{{"tabSize":2,"insertSpaces":true}}}}}}"#,
        json_escape(&uri)
    );
    client.send(&fmt_req2);
    let fmt_resp2 = client.read_response(3);
    assert!(
        fmt_resp2.contains(r#""result":[]"#),
        "already-formatted document should return empty edit list, got: {fmt_resp2}"
    );

    // 5. Syntax error while typing -> returns `[]` cleanly without crashing.
    let bad_msg = format!(
        r#"{{"jsonrpc":"2.0","method":"textDocument/didChange","params":{{"textDocument":{{"uri":{},"version":3}},"contentChanges":[{{"text":"fn broken(x: "}}]}}}}"#,
        json_escape(&uri)
    );
    client.send(&bad_msg);

    let fmt_req3 = format!(
        r#"{{"jsonrpc":"2.0","id":4,"method":"textDocument/formatting","params":{{"textDocument":{{"uri":{}}},"options":{{"tabSize":2,"insertSpaces":true}}}}}}"#,
        json_escape(&uri)
    );
    client.send(&fmt_req3);
    let fmt_resp3 = client.read_response(4);
    assert!(
        fmt_resp3.contains(r#""result":[]"#),
        "syntax-invalid document should return empty edit list, got: {fmt_resp3}"
    );

    client.shutdown();
    let _ = std::fs::remove_dir_all(&tmp);
}
