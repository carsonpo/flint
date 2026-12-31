//! End-to-end verification for multi-file diagnostic file/line/snippet attribution
//! (`SourceMap` disjoint virtual span offsets) and subcommand `--help` / `-h`.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static DIR_SEQ: AtomicU64 = AtomicU64::new(0);

fn flint_bin() -> &'static str {
    env!("CARGO_BIN_EXE_flint")
}

fn make_temp_ws(tag: &str) -> PathBuf {
    let seq = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "flint_multifile_diag_{tag}_{}_{seq}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("src/core")).unwrap();
    std::fs::create_dir_all(dir.join("src/ir")).unwrap();
    std::fs::create_dir_all(dir.join("tests")).unwrap();
    std::fs::write(
        dir.join("flint.toml"),
        "[packages]\ncore = \"src/core\"\nir = \"src/ir\"\n",
    )
    .unwrap();
    dir
}

/// Find 1-based `(line, col)` of the first occurrence of `needle` inside `src`.
fn find_line_col(src: &str, needle: &str) -> (usize, usize) {
    let idx = src
        .find(needle)
        .unwrap_or_else(|| panic!("needle `{needle}` not found in:\n{src}"));
    let mut line = 1usize;
    let mut col = 1usize;
    for b in src.as_bytes()[..idx].iter() {
        if *b == b'\n' {
            line += 1;
            col = 1;
        } else {
            col += 1;
        }
    }
    (line, col)
}

/// Minimal zero-dependency RFC-8259 JSON parser for validating `--error-format=json`.
#[derive(Debug, PartialEq)]
enum JVal {
    Null,
    Bool(bool),
    Num(i64),
    Str(String),
    Arr(Vec<JVal>),
    Obj(Vec<(String, JVal)>),
}

impl JVal {
    fn get(&self, key: &str) -> Option<&JVal> {
        match self {
            JVal::Obj(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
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
        let mut p = Self {
            b: s.as_bytes(),
            i: 0,
        };
        let v = p.val()?;
        p.ws();
        if p.i != p.b.len() {
            return Err(format!("trailing bytes at {}", p.i));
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
            Err(format!("expected {lit:?} at {}", self.i))
        }
    }

    fn str(&mut self) -> Result<String, String> {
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
                        let hex = std::str::from_utf8(&self.b[self.i..self.i + 4]).unwrap();
                        let cp = u32::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
                        out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                        self.i += 4;
                    }
                    other => return Err(format!("bad escape \\{}", other as char)),
                }
            } else {
                let ch = std::str::from_utf8(&self.b[self.i..])
                    .map_err(|e| e.to_string())?
                    .chars()
                    .next()
                    .unwrap();
                out.push(ch);
                self.i += ch.len_utf8();
            }
        }
        Err("unterminated string".into())
    }

    fn num(&mut self) -> Result<JVal, String> {
        let start = self.i;
        if self.peek() == Some(b'-') {
            self.i += 1;
        }
        while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
            self.i += 1;
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).unwrap();
        Ok(JVal::Num(s.parse::<i64>().map_err(|e| e.to_string())?))
    }

    fn arr(&mut self) -> Result<JVal, String> {
        self.i += 1;
        let mut items = Vec::new();
        self.ws();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(JVal::Arr(items));
        }
        loop {
            items.push(self.val()?);
            self.ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    return Ok(JVal::Arr(items));
                }
                other => return Err(format!("arr unexpected {other:?}")),
            }
        }
    }

    fn obj(&mut self) -> Result<JVal, String> {
        self.i += 1;
        let mut entries = Vec::new();
        self.ws();
        if self.peek() == Some(b'}') {
            self.i += 1;
            return Ok(JVal::Obj(entries));
        }
        loop {
            self.ws();
            let k = self.str()?;
            self.ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' at {}", self.i));
            }
            self.i += 1;
            let v = self.val()?;
            entries.push((k, v));
            self.ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    return Ok(JVal::Obj(entries));
                }
                other => return Err(format!("obj unexpected {other:?}")),
            }
        }
    }
}

fn run_flint(cwd: &Path, args: &[&str]) -> std::process::Output {
    Command::new(flint_bin())
        .current_dir(cwd)
        .args(args)
        .output()
        .expect("spawn flint")
}

#[test]
fn multifile_type_error_in_imported_pkg_attributes_exact_file_line_and_json() {
    let ws = make_temp_ws("f201");

    let span_src = "\
// core/span.fl header comment
pub struct SrcSpan {
  start: usize,
  end: usize,
}

pub fn span_len(s: SrcSpan) -> usize {
  let bad_flag: bool = s.end - s.start
  s.end - s.start
}
";
    let types_src = "\
pub struct IrType {
  id: u32,
}
";
    let tests_src = "\
use \"pkg:core/span.fl\" as sp
use \"pkg:ir/types.fl\" as ty

test \"span_smoke\" {
  let s = sp::SrcSpan { start: 2, end: 10 }
  let t = ty::IrType { id: 1 }
  check sp::span_len(s) == 8
  check t.id == 1
}
";

    std::fs::write(ws.join("src/core/span.fl"), span_src).unwrap();
    std::fs::write(ws.join("src/ir/types.fl"), types_src).unwrap();
    std::fs::write(ws.join("tests/core_tests.fl"), tests_src).unwrap();

    let (exp_line, exp_col) = find_line_col(span_src, "s.end - s.start");

    // Verify `flint check`, `flint test`, and `flint build` all attribute to src/core/span.fl!
    for subcmd in ["check", "test", "build"] {
        let mut args = vec![subcmd, "tests/core_tests.fl"];
        if subcmd != "test" {
            args.push("--no-cache");
        }
        let out = run_flint(&ws, &args);
        assert!(
            !out.status.success(),
            "`flint {subcmd}` should fail on F201 in imported span.fl"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("error[F201]"), "stderr for {subcmd}:\n{stderr}");

        let expected_loc = format!("/src/core/span.fl:{exp_line}:{exp_col}");
        assert!(
            stderr.contains("--> ") && stderr.contains(&expected_loc),
            "expected `--> ...{expected_loc}` in `flint {subcmd}` output, got:\n{stderr}"
        );
        assert!(
            !stderr.contains("--> tests/core_tests.fl"),
            "must NOT misattribute primary error to entry file `tests/core_tests.fl`:\n{stderr}"
        );
        assert!(
            stderr.contains("let bad_flag: bool = s.end - s.start"),
            "expected exact buggy snippet from span.fl, got:\n{stderr}"
        );
    }

    // Verify `--error-format=json` emits exact imported file path, line, col, and local byte offsets
    let json_out = run_flint(
        &ws,
        &["check", "tests/core_tests.fl", "--no-cache", "--error-format=json"],
    );
    assert!(!json_out.status.success());
    let stderr = String::from_utf8(json_out.stderr).unwrap();
    let lines: Vec<&str> = stderr.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(lines.len(), 1, "expected 1 JSONL diag, got:\n{stderr}");
    let val = JParser::parse(lines[0]).unwrap_or_else(|e| panic!("invalid JSON: {e}\n{}", lines[0]));
    assert_eq!(val.get("code").and_then(JVal::as_str), Some("F201"));
    let file_field = val.get("file").and_then(JVal::as_str).unwrap();
    assert!(
        file_field.ends_with("/src/core/span.fl"),
        "expected JSON file ending with `/src/core/span.fl`, got `{file_field}`"
    );
    assert_eq!(val.get("line").and_then(JVal::as_i64), Some(exp_line as i64));
    assert_eq!(val.get("col").and_then(JVal::as_i64), Some(exp_col as i64));
    let sb = val.get("start_byte").and_then(JVal::as_i64).unwrap() as usize;
    let eb = val.get("end_byte").and_then(JVal::as_i64).unwrap() as usize;
    assert_eq!(
        span_src.get(sb..eb),
        Some("s.end - s.start"),
        "expected local byte slice in span.fl to cover `s.end - s.start`, got {:?} ({sb}..{eb})",
        span_src.get(sb..eb)
    );

    let _ = std::fs::remove_dir_all(&ws);
}

#[test]
fn multifile_tier1_bounds_error_in_imported_ir_types_attributes_exact_file_and_line() {
    let ws = make_temp_ws("f301");

    let span_src = "\
pub struct SrcSpan {
  start: usize,
  end: usize,
}
";
    let types_src = "\
// ir/types.fl
pub fn read_tag_unchecked(bytes: Slice<u8>, idx: usize) -> u64 {
  let mut acc: u64 = 0
  for i in 0..bytes.len {
    acc = acc + bytes.load_u64_le(i)
  }
  acc + idx
}
";
    let tests_src = "\
use \"pkg:core/span.fl\" as sp
use \"pkg:ir/types.fl\" as ty

test \"ir_bounds\" {
  let s = sp::SrcSpan { start: 0, end: 1 }
  check s.end == 1
}
";

    std::fs::write(ws.join("src/core/span.fl"), span_src).unwrap();
    std::fs::write(ws.join("src/ir/types.fl"), types_src).unwrap();
    std::fs::write(ws.join("tests/core_tests.fl"), tests_src).unwrap();

    let (exp_line, exp_col) = find_line_col(types_src, "bytes.load_u64_le(i)");

    let out = run_flint(&ws, &["check", "tests/core_tests.fl", "--no-cache"]);
    assert!(!out.status.success(), "F301 in src/ir/types.fl must fail check");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("error[F301]"), "stderr:\n{stderr}");
    let expected_loc = format!("/src/ir/types.fl:{exp_line}:{exp_col}");
    assert!(
        stderr.contains("--> ") && stderr.contains(&expected_loc),
        "expected `--> ...{expected_loc}`, got:\n{stderr}"
    );
    assert!(
        stderr.contains("acc = acc + bytes.load_u64_le(i)"),
        "expected exact buggy line from types.fl, got:\n{stderr}"
    );
    assert!(
        !stderr.contains("--> tests/core_tests.fl"),
        "must not point to entry file:\n{stderr}"
    );

    let _ = std::fs::remove_dir_all(&ws);
}

#[test]
fn multifile_parse_error_in_imported_module_attributes_exact_file_line_and_json() {
    let ws = make_temp_ws("f101");

    let span_src = "\
// line 1
// line 2
pub fn broken_syntax(x: u64) -> u64 {
  let y = x === 1
  y
}
";
    let tests_src = "\
use \"pkg:core/span.fl\" as sp

test \"parse_err\" {
  check sp::broken_syntax(1) == 1
}
";

    std::fs::write(ws.join("src/core/span.fl"), span_src).unwrap();
    std::fs::write(ws.join("tests/core_tests.fl"), tests_src).unwrap();

    let (exp_line, exp_col) = find_line_col(span_src, "=== 1");

    // Human format
    let out = run_flint(&ws, &["check", "tests/core_tests.fl", "--no-cache"]);
    assert!(!out.status.success(), "F101 in imported module must fail");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("error[F101]"), "stderr:\n{stderr}");
    let expected_loc = format!("/src/core/span.fl:{exp_line}:{exp_col}");
    assert!(
        stderr.contains("--> ") && stderr.contains(&expected_loc),
        "expected `--> ...{expected_loc}`, got:\n{stderr}"
    );
    assert!(
        stderr.contains("let y = x === 1"),
        "expected exact parse-error snippet from span.fl, got:\n{stderr}"
    );

    // JSON format
    let json_out = run_flint(
        &ws,
        &["test", "tests/core_tests.fl", "--error-format=json"],
    );
    assert!(!json_out.status.success());
    let json_err = String::from_utf8(json_out.stderr).unwrap();
    let line = json_err.lines().find(|l| !l.trim().is_empty()).unwrap();
    let val = JParser::parse(line).unwrap_or_else(|e| panic!("invalid JSON: {e}\n{line}"));
    assert_eq!(val.get("code").and_then(JVal::as_str), Some("F101"));
    assert!(
        val.get("file")
            .and_then(JVal::as_str)
            .unwrap()
            .ends_with("/src/core/span.fl"),
        "expected span.fl in JSON: {line}"
    );
    assert_eq!(val.get("line").and_then(JVal::as_i64), Some(exp_line as i64));
    assert_eq!(val.get("col").and_then(JVal::as_i64), Some(exp_col as i64));

    let _ = std::fs::remove_dir_all(&ws);
}

#[test]
fn multifile_cross_file_arg_mismatch_renders_both_files_human_and_json() {
    let ws = make_temp_ws("crossfile");

    let span_src = "\
// core/span.fl
pub struct SrcSpan {
  start: usize,
  end: usize,
}

pub fn make_span(start: usize, end: usize) -> SrcSpan {
  SrcSpan { start: start, end: end }
}
";
    let tests_src = "\
use \"pkg:core/span.fl\" as sp

test \"arg_mismatch\" {
  let bad = sp::make_span(42)
  check bad.start == 42
}
";

    std::fs::write(ws.join("src/core/span.fl"), span_src).unwrap();
    std::fs::write(ws.join("tests/core_tests.fl"), tests_src).unwrap();

    let (call_line, call_col) = find_line_col(tests_src, "sp::make_span(42)");
    let (def_line, def_col) = find_line_col(
        span_src,
        "fn make_span(start: usize, end: usize) -> SrcSpan",
    );

    // Human format: primary in tests/core_tests.fl + secondary in src/core/span.fl!
    let out = run_flint(&ws, &["check", "tests/core_tests.fl", "--no-cache"]);
    assert!(!out.status.success(), "arg mismatch must fail");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("error[F201]"), "stderr:\n{stderr}");

    let primary_hdr = format!("--> tests/core_tests.fl:{call_line}:{call_col}");
    assert!(
        stderr.contains(&primary_hdr),
        "expected primary `{primary_hdr}`, got:\n{stderr}"
    );
    assert!(
        stderr.contains("let bad = sp::make_span(42)"),
        "expected caller line from core_tests.fl, got:\n{stderr}"
    );

    let secondary_hdr = format!("/src/core/span.fl:{def_line}:{def_col}");
    assert!(
        stderr.contains("::: ") && stderr.contains(&secondary_hdr),
        "expected cross-file secondary `::: ...{secondary_hdr}`, got:\n{stderr}"
    );
    assert!(
        stderr.contains("pub fn make_span(start: usize, end: usize) -> SrcSpan"),
        "expected callee definition line from span.fl, got:\n{stderr}"
    );

    // JSON format: primary in tests/core_tests.fl + secondary label in src/core/span.fl!
    let json_out = run_flint(
        &ws,
        &["check", "tests/core_tests.fl", "--no-cache", "--error-format=json"],
    );
    assert!(!json_out.status.success());
    let json_err = String::from_utf8(json_out.stderr).unwrap();
    let line = json_err.lines().find(|l| !l.trim().is_empty()).unwrap();
    let val = JParser::parse(line).unwrap_or_else(|e| panic!("invalid JSON: {e}\n{line}"));
    assert_eq!(val.get("code").and_then(JVal::as_str), Some("F201"));
    assert_eq!(
        val.get("file").and_then(JVal::as_str),
        Some("tests/core_tests.fl")
    );
    assert_eq!(val.get("line").and_then(JVal::as_i64), Some(call_line as i64));
    assert_eq!(val.get("col").and_then(JVal::as_i64), Some(call_col as i64));

    let labels = val.get("labels").and_then(JVal::as_arr).expect("labels");
    let sec = labels
        .iter()
        .find(|l| l.get("style").and_then(JVal::as_str) == Some("secondary"))
        .expect("expected secondary label in JSON");
    assert!(
        sec.get("file")
            .and_then(JVal::as_str)
            .unwrap()
            .ends_with("/src/core/span.fl"),
        "expected secondary label file in span.fl, got: {sec:?}"
    );
    assert_eq!(sec.get("line").and_then(JVal::as_i64), Some(def_line as i64));
    assert_eq!(sec.get("col").and_then(JVal::as_i64), Some(def_col as i64));

    let _ = std::fs::remove_dir_all(&ws);
}

#[test]
fn multifile_parallel_preparse_batch_preserves_exact_spans() {
    // 6 sibling imports triggers `preparse_batch` (>= 4 imports) across worker threads.
    let ws = make_temp_ws("batch");
    for k in 0..5 {
        std::fs::write(
            ws.join(format!("src/core/m{k}.fl")),
            format!("pub fn val_{k}() -> u64 {{\n  {}\n}}\n", k + 1),
        )
        .unwrap();
    }
    let m5_src = "\
// module 5 (parallel preparsed)
pub fn val_5() -> u64 {
  let wrong: bool = 12345
  5
}
";
    std::fs::write(ws.join("src/core/m5.fl"), m5_src).unwrap();

    let entry_src = "\
use \"pkg:core/m0.fl\" as m0
use \"pkg:core/m1.fl\" as m1
use \"pkg:core/m2.fl\" as m2
use \"pkg:core/m3.fl\" as m3
use \"pkg:core/m4.fl\" as m4
use \"pkg:core/m5.fl\" as m5

fn main() -> u64 {
  m0::val_0() + m1::val_1() + m2::val_2() + m3::val_3() + m4::val_4() + m5::val_5()
}
";
    std::fs::write(ws.join("tests/core_tests.fl"), entry_src).unwrap();

    let (exp_line, exp_col) = find_line_col(m5_src, "12345");
    let out = run_flint(&ws, &["check", "tests/core_tests.fl", "--no-cache"]);
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    let expected_loc = format!("/src/core/m5.fl:{exp_line}:{exp_col}");
    assert!(
        stderr.contains("--> ") && stderr.contains(&expected_loc),
        "expected parallel-preparsed diag at `--> ...{expected_loc}`, got:\n{stderr}"
    );
    assert!(
        stderr.contains("let wrong: bool = 12345"),
        "expected exact line from m5.fl, got:\n{stderr}"
    );

    let _ = std::fs::remove_dir_all(&ws);
}

#[test]
fn subcommand_help_flags_exit_zero_and_print_usage() {
    let cases: &[(&[&str], &[&str])] = &[
        (&["--help"], &["flint check", "flint test", "flint build"]),
        (&["-h"], &["flint check", "flint test", "flint build"]),
        (&["test", "--help"], &["usage: flint test", "--filter", "--jobs", "--list"]),
        (&["test", "-h"], &["usage: flint test", "--filter"]),
        (&["build", "--help"], &["usage: flint build", "--target", "--emit", "--error-format"]),
        (&["build", "-h"], &["usage: flint build", "--target"]),
        (&["check", "--help"], &["usage: flint check", "--cfg", "--error-format", "--no-cache"]),
        (&["check", "-h"], &["usage: flint check", "--no-cache"]),
        (&["fmt", "--help"], &["usage: flint fmt", "--check", "--diff", "--stdin"]),
        (&["fmt", "-h"], &["usage: flint fmt", "--check"]),
        (&["explain", "--help"], &["usage: flint explain", "--perf", "--bounds", "--asm", "--proof"]),
        (&["explain", "-h"], &["usage: flint explain", "--bounds"]),
        (&["profile", "--help"], &["usage: flint profile", "--duration", "--folded", "--svg"]),
        (&["profile", "-h"], &["usage: flint profile", "--duration"]),
        (&["lsp", "--help"], &["usage: flint lsp", "Language Server Protocol"]),
        (&["lsp", "-h"], &["usage: flint lsp"]),
    ];

    for (args, expected_snippets) in cases {
        let out = Command::new(flint_bin())
            .args(*args)
            .output()
            .unwrap_or_else(|e| panic!("failed to run `flint {:?}`: {e}", args));
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let combined = format!("{stdout}{stderr}");
        assert!(
            out.status.success(),
            "`flint {}` must exit 0, got {:?}\noutput:\n{combined}",
            args.join(" "),
            out.status.code()
        );
        assert!(
            !combined.contains("unknown option") && !combined.contains("unknown flag"),
            "`flint {}` printed unknown option error:\n{combined}",
            args.join(" ")
        );
        for snippet in *expected_snippets {
            assert!(
                combined.contains(snippet),
                "`flint {}` missing expected help text `{snippet}`:\n{combined}",
                args.join(" ")
            );
        }
    }
}
