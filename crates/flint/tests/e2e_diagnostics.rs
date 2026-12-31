//! End-to-end & snapshot tests for Flint's above-Rust human and JSONL diagnostics.

use flint_check::check;
use flint_core::{did_you_mean, Applicability, Diag, LabelStyle};
use flint_syntax::parse;
use std::process::Command;

fn flint_bin() -> &'static str {
    env!("CARGO_BIN_EXE_flint")
}

/// Apply a `CodeSuggestion` byte-patch directly to `src`.
fn apply_suggestion(src: &str, d: &Diag) -> String {
    let sugg = d.suggestion.as_ref().expect("expected CodeSuggestion");
    let mut out = String::with_capacity(src.len() + sugg.replacement.len());
    out.push_str(&src[..sugg.span.start]);
    out.push_str(&sugg.replacement);
    out.push_str(&src[sugg.span.end..]);
    out
}

/// Strict, zero-dependency JSON value & recursive-descent validator so we prove
/// `--error-format=json` emits 100% RFC-8259 valid JSONL without external crates.
#[derive(Debug, PartialEq)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(i64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    fn get(&self, key: &str) -> Option<&JsonVal> {
        match self {
            JsonVal::Obj(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            JsonVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
    fn as_i64(&self) -> Option<i64> {
        match self {
            JsonVal::Num(n) => Some(*n),
            _ => None,
        }
    }
    fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            JsonVal::Arr(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> JsonParser<'a> {
    fn parse(s: &'a str) -> Result<JsonVal, String> {
        let mut p = Self { b: s.as_bytes(), i: 0 };
        let v = p.val()?;
        p.ws();
        if p.i != p.b.len() {
            return Err(format!("trailing bytes at {}: {:?}", p.i, &s[p.i..]));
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

    fn val(&mut self) -> Result<JsonVal, String> {
        self.ws();
        match self.peek() {
            Some(b'{') => self.obj(),
            Some(b'[') => self.arr(),
            Some(b'"') => self.str().map(JsonVal::Str),
            Some(b't') => {
                self.expect_bytes(b"true")?;
                Ok(JsonVal::Bool(true))
            }
            Some(b'f') => {
                self.expect_bytes(b"false")?;
                Ok(JsonVal::Bool(false))
            }
            Some(b'n') => {
                self.expect_bytes(b"null")?;
                Ok(JsonVal::Null)
            }
            Some(c) if c == b'-' || c.is_ascii_digit() => self.num(),
            other => Err(format!("unexpected byte {other:?} at {}", self.i)),
        }
    }

    fn expect_bytes(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.b[self.i..].starts_with(lit) {
            self.i += lit.len();
            Ok(())
        } else {
            Err(format!("expected {:?} at {}", lit, self.i))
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
                if self.i >= self.b.len() {
                    return Err("unterminated escape".into());
                }
                match self.b[self.i] {
                    b'"' => { out.push('"'); self.i += 1; }
                    b'\\' => { out.push('\\'); self.i += 1; }
                    b'/' => { out.push('/'); self.i += 1; }
                    b'n' => { out.push('\n'); self.i += 1; }
                    b'r' => { out.push('\r'); self.i += 1; }
                    b't' => { out.push('\t'); self.i += 1; }
                    b'u' => {
                        self.i += 1;
                        if self.i + 4 > self.b.len() {
                            return Err("short \\u escape".into());
                        }
                        let hex = std::str::from_utf8(&self.b[self.i..self.i + 4]).unwrap();
                        let code = u32::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
                        out.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
                        self.i += 4;
                    }
                    other => return Err(format!("invalid escape \\{}", other as char)),
                }
            } else {
                let s = std::str::from_utf8(&self.b[self.i..]).map_err(|e| e.to_string())?;
                let ch = s.chars().next().unwrap();
                out.push(ch);
                self.i += ch.len_utf8();
            }
        }
        Err("unterminated string".into())
    }

    fn num(&mut self) -> Result<JsonVal, String> {
        let start = self.i;
        if self.peek() == Some(b'-') {
            self.i += 1;
        }
        while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
            self.i += 1;
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).unwrap();
        let n = s.parse::<i64>().map_err(|e| e.to_string())?;
        Ok(JsonVal::Num(n))
    }

    fn arr(&mut self) -> Result<JsonVal, String> {
        self.i += 1; // '['
        let mut items = Vec::new();
        self.ws();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.val()?);
            self.ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    return Ok(JsonVal::Arr(items));
                }
                other => return Err(format!("expected ',' or ']' at {}, got {other:?}", self.i)),
            }
        }
    }

    fn obj(&mut self) -> Result<JsonVal, String> {
        self.i += 1; // '{'
        let mut entries = Vec::new();
        self.ws();
        if self.peek() == Some(b'}') {
            self.i += 1;
            return Ok(JsonVal::Obj(entries));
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
                    return Ok(JsonVal::Obj(entries));
                }
                other => return Err(format!("expected ',' or '}}' at {}, got {other:?}", self.i)),
            }
        }
    }
}

#[test]
fn fuzzy_did_you_mean_ranks_closest_and_case_bonus() {
    let cands = ["Alloc", "Fs", "Clock", "Env", "Net", "Thread", "Tasks", "Unsafe"];
    assert_eq!(did_you_mean("Aloc", cands), vec!["Alloc"]);
    assert_eq!(did_you_mean("alloc", cands), vec!["Alloc"]);
    assert_eq!(did_you_mean("Colck", cands), vec!["Clock"]);
    assert_eq!(did_you_mean("Thraed", cands), vec!["Thread"]);
    assert!(did_you_mean("zzzzzzzz", cands).is_empty());
}

#[test]
fn diag_misspelled_ident_fn_field_and_zero_cascading_void_errors() {
    // 1. Misspelled variable used in typed binding & arithmetic -> ONLY 1 error (no cascading F201 Void!)
    let src_var = r#"fn compute(total_count: u32) -> u32 {
  let next: u32 = total_cnt + 1
  next
}
"#;
    let prog = parse(src_var).unwrap();
    let errs = check(&prog).expect_err("should fail on typo");
    assert_eq!(errs.len(), 1, "expected ZERO cascading errors, got: {errs:?}");
    let rendered = errs[0].render("typo_var.fl", src_var);
    assert_eq!(errs[0].code, "F202");
    assert!(rendered.contains("did you mean `total_count`?"), "got:\n{rendered}");
    let patched = apply_suggestion(src_var, &errs[0]);
    check(&parse(&patched).unwrap()).expect("auto-applied var fix must pass check");

    // 2. Misspelled function used in typed binding & return -> ONLY 1 error (no cascading Void!)
    let src_fn = r#"fn compute_sum(a: u32, b: u32) -> u32 {
  a + b
}

fn caller() -> u32 {
  let res: u32 = compute_suum(1, 2)
  res
}
"#;
    let prog = parse(src_fn).unwrap();
    let errs = check(&prog).expect_err("should fail on fn typo");
    assert_eq!(errs.len(), 1, "expected ZERO cascading errors, got: {errs:?}");
    let rendered = errs[0].render("typo_fn.fl", src_fn);
    assert_eq!(errs[0].code, "F202");
    assert!(rendered.contains("did you mean `compute_sum`?"), "got:\n{rendered}");
    let patched = apply_suggestion(src_fn, &errs[0]);
    check(&parse(&patched).unwrap()).expect("auto-applied fn fix must pass check");

    // 3. Misspelled struct field -> lists available fields + did you mean + ZERO cascading bool error!
    let src_field = r#"struct TensorInfo {
  dtype: u32,
  ndim: u32,
  dim0: u64,
  found: bool,
}

fn is_valid(info: TensorInfo) -> u64 {
  if info.foud {
    return 1
  }
  0
}
"#;
    let prog = parse(src_field).unwrap();
    let errs = check(&prog).expect_err("should fail on field typo");
    assert_eq!(errs.len(), 1, "expected ZERO cascading errors, got: {errs:?}");
    let rendered = errs[0].render("typo_field.fl", src_field);
    assert_eq!(errs[0].code, "F202");
    assert!(rendered.contains("struct `TensorInfo` has no field `foud`"), "got:\n{rendered}");
    assert!(rendered.contains("available fields: dtype, ndim, dim0, found"), "got:\n{rendered}");
    assert!(rendered.contains("did you mean `found`?"), "got:\n{rendered}");
    assert!(rendered.contains("struct `TensorInfo` defined here"), "got:\n{rendered}");
    let patched = apply_suggestion(src_field, &errs[0]);
    check(&parse(&patched).unwrap()).expect("auto-applied field fix must pass check");

    // 4. Misspelled effect name in `with { Aloc }` -> F210 + did you mean `Alloc`
    let src_eff = r#"fn make_buf() -> Buf<u64> with { Aloc } {
  BufU64::zeros(4)
}
"#;
    let prog = parse(src_eff).unwrap();
    let errs = check(&prog).expect_err("should fail on effect typo");
    assert_eq!(errs.len(), 1, "got: {errs:?}");
    let rendered = errs[0].render("typo_eff.fl", src_eff);
    assert_eq!(errs[0].code, "F210");
    assert!(rendered.contains("did you mean `Alloc`?"), "got:\n{rendered}");
    assert!(rendered.contains("available effects:"), "got:\n{rendered}");
    let patched = apply_suggestion(src_eff, &errs[0]);
    check(&parse(&patched).unwrap()).expect("auto-applied effect fix must pass check");
}

#[test]
fn diag_linear_use_after_move_shows_both_move_and_use_spans() {
    let src = r#"linear struct GpuBuf {
  ptr: u64,
}

fn gpu_free(move b: GpuBuf) {
  consume(move b)
}

fn bad_uaf() -> u64 {
  let buf = GpuBuf { ptr: 42 }
  gpu_free(move buf)
  buf.ptr
}
"#;
    let prog = parse(src).unwrap();
    let errs = check(&prog).expect_err("use after move must fail");
    assert_eq!(errs.len(), 1, "got: {errs:?}");
    let d = &errs[0];
    assert_eq!(d.code, "F220");
    assert!(
        d.labels.iter().any(|l| l.style == LabelStyle::Secondary && l.message.contains("moved here")),
        "expected secondary moved-here label, got: {:?}",
        d.labels
    );
    let rendered = d.render("uaf.fl", src);
    assert!(rendered.contains("linear value `buf` moved here"), "got:\n{rendered}");
    assert!(rendered.contains("value used here after move"), "got:\n{rendered}");
    assert!(rendered.contains("pass by borrow instead of `move`"), "got:\n{rendered}");
}

#[test]
fn diag_linear_drop_shows_created_here_and_suggests_matching_free_fn() {
    // Case A: linear struct dropped at scope exit with matching `tensor_free(move ...)` in scope
    let src = r#"linear struct Tensor {
  ptr: u64,
}

fn tensor_free(move t: Tensor) {
  consume(move t)
}

fn leaky() -> u64 {
  let t = Tensor { ptr: 99 }
  let x = t.ptr
  x
}
"#;
    let prog = parse(src).unwrap();
    let errs = check(&prog).expect_err("leaked linear struct must fail");
    assert_eq!(errs.len(), 1, "got: {errs:?}");
    let d = &errs[0];
    assert_eq!(d.code, "F222");
    let rendered = d.render("leak.fl", src);
    assert!(rendered.contains("scope exits here without consuming `t`"), "got:\n{rendered}");
    assert!(rendered.contains("linear value `t` created here"), "got:\n{rendered}");
    assert!(rendered.contains("tensor_free(move t)"), "got:\n{rendered}");

    // Case B: `Buf<u64>` leaked at early `return`
    let src_early = r#"fn early_leak(flag: bool) -> u64 with { Alloc } {
  let buf = BufU64::zeros(8)
  if flag {
    return 0
  }
  buf.free()
  1
}
"#;
    let prog = parse(src_early).unwrap();
    let errs = check(&prog).expect_err("early return leak must fail");
    assert_eq!(errs.len(), 1, "got: {errs:?}");
    let rendered = errs[0].render("early_leak.fl", src_early);
    assert_eq!(errs[0].code, "F222");
    assert!(rendered.contains("early `return` here without consuming `buf`"), "got:\n{rendered}");
    assert!(rendered.contains("linear value `buf` created here"), "got:\n{rendered}");
    assert!(rendered.contains("buf.free()"), "got:\n{rendered}");
}

#[test]
fn diag_missing_effect_has_fn_sig_label_and_machine_applicable_fix() {
    // Case 1: function without any `with` clause
    let src1 = r#"fn alloc_table(n: usize) -> Buf<u64> {
  let b = BufU64::zeros(n)
  b
}
"#;
    let prog = parse(src1).unwrap();
    let errs = check(&prog).expect_err("missing Alloc must fail");
    assert_eq!(errs.len(), 1, "got: {errs:?}");
    let d = &errs[0];
    assert_eq!(d.code, "F210");
    assert_eq!(
        d.suggestion.as_ref().map(|s| s.applicability),
        Some(Applicability::MachineApplicable)
    );
    let rendered = d.render("eff1.fl", src1);
    assert!(rendered.contains("function `alloc_table` defined here without `Alloc`"), "got:\n{rendered}");
    assert!(rendered.contains("with { Alloc }"), "got:\n{rendered}");
    let patched1 = apply_suggestion(src1, d);
    assert!(
        patched1.contains("fn alloc_table(n: usize) -> Buf<u64> with { Alloc } {"),
        "patched:\n{patched1}"
    );
    check(&parse(&patched1).unwrap()).expect("auto-applied `with { Alloc }` fix must pass check!");

    // Case 2: function WITH an existing `with { Fs }` clause -> inserts `, Alloc`!
    let src2 = r#"fn log_and_alloc(n: usize) -> Buf<u64> with { Fs } {
  Fs.print_u64(n)
  BufU64::zeros(n)
}
"#;
    let prog = parse(src2).unwrap();
    let errs = check(&prog).expect_err("missing Alloc alongside Fs must fail");
    assert_eq!(errs.len(), 1, "got: {errs:?}");
    let patched2 = apply_suggestion(src2, &errs[0]);
    assert!(
        patched2.contains("with { Fs, Alloc }"),
        "expected `, Alloc` inserted into existing with clause, got:\n{patched2}"
    );
    check(&parse(&patched2).unwrap()).expect("auto-applied `, Alloc` fix must pass check!");
}

#[test]
fn diag_tier1_bounds_failure_reports_deduced_interval_and_exact_guard() {
    // 1. Wide load inside `for i in 0..xs.len` -> only `i < xs.len`, needs `i + 8 <= xs.len`
    let src_wide = r#"fn sum_u64(xs: Slice<u8>) -> u64 {
  let mut acc: u64 = 0
  for i in 0..xs.len {
    acc = acc + xs.load_u64_le(i)
  }
  acc
}
"#;
    let prog = parse(src_wide).unwrap();
    let errs = check(&prog).expect_err("wide load with only i < xs.len must fail");
    assert_eq!(errs.len(), 1, "got: {errs:?}");
    let rendered = errs[0].render("bounds_wide.fl", src_wide);
    assert_eq!(errs[0].code, "F301");
    assert!(rendered.contains("only `i < xs.len` established here"), "got:\n{rendered}");
    assert!(
        rendered.contains("prover deduced `i` is in [0..xs.len), which does not prove `i + 8 <= xs.len`"),
        "got:\n{rendered}"
    );
    assert!(
        rendered.contains("guard with `if i + 8 <= xs.len { ... }` or `while i + 8 <= xs.len { ... }`"),
        "got:\n{rendered}"
    );

    // 2. Off-by-one SIMD margin `while i + 15 <= xs.len` for `u8x16::load`
    let src_simd = r#"fn bad_simd(xs: Slice<u8>) -> usize {
  let mut i: usize = 0
  let mut total: usize = 0
  while i + 15 <= xs.len {
    let v = u8x16::load(xs, i)
    total = total + v.count_eq(0)
    i = i + 16
  }
  total
}
"#;
    let prog = parse(src_simd).unwrap();
    let errs = check(&prog).expect_err("off-by-one SIMD load must fail");
    assert_eq!(errs.len(), 1, "got: {errs:?}");
    let rendered = errs[0].render("bounds_simd.fl", src_simd);
    assert_eq!(errs[0].code, "F301");
    assert!(rendered.contains("only `i + 15 <= xs.len` established here"), "got:\n{rendered}");
    assert!(rendered.contains("1 byte(s)/elem(s) short of `i + 16 <= xs.len`"), "got:\n{rendered}");
    assert!(rendered.contains("while i + 16 <= xs.len { ... }"), "got:\n{rendered}");
}

#[test]
fn diag_arg_mismatch_shows_callee_definition_span() {
    let src = r#"fn foo(x: u32, y: Slice<u8>) -> u64 {
  y.len + x
}

fn caller(s: Slice<u8>) -> u64 {
  foo(1)
}
"#;
    let prog = parse(src).unwrap();
    let errs = check(&prog).expect_err("wrong arg count must fail");
    assert_eq!(errs.len(), 1, "got: {errs:?}");
    let rendered = errs[0].render("args.fl", src);
    assert_eq!(errs[0].code, "F201");
    assert!(rendered.contains("defined here: `fn foo(x: u32, y: Slice<u8>) -> u64`"), "got:\n{rendered}");
}

#[test]
fn diag_actionable_parse_errors_for_muscle_memory_slips() {
    // 1. `let mut x: int = 0` -> suggest `i64` / `usize`
    let src_int = "fn main() {\n  let mut x: int = 0\n}\n";
    let err = parse(src_int).expect_err("`int` should be rejected with hint");
    let rendered = err.render("slip_int.fl", src_int);
    assert_eq!(err.code, "F101");
    assert!(rendered.contains("i64") && rendered.contains("usize"), "got:\n{rendered}");

    // 2. `fn foo() -> void {}` -> omit return type + machine-applicable fix
    let src_void = "fn foo() -> void {\n  let x = 1\n}\n";
    let err = parse(src_void).expect_err("`-> void` should be rejected with hint");
    let rendered = err.render("slip_void.fl", src_void);
    assert!(rendered.contains("omit `-> void`"), "got:\n{rendered}");
    let patched = apply_suggestion(src_void, &err);
    parse(&patched).expect("auto-applied `-> void` removal must parse");

    // 3. Missing closing `}` points to opening `{` span
    let src_brace = "fn unclosed() {\n  let x = 1\n";
    let err = parse(src_brace).expect_err("unclosed brace must fail");
    let rendered = err.render("slip_brace.fl", src_brace);
    assert!(rendered.contains("unclosed `{` opened here"), "got:\n{rendered}");

    // 4. `===` and `&&&` operator slips
    let src_eq = "fn f(a: u64, b: u64) -> bool {\n  a === b\n}\n";
    let err = parse(src_eq).expect_err("`===` must fail");
    let patched = apply_suggestion(src_eq, &err);
    check(&parse(&patched).unwrap()).expect("`===` -> `==` fix must pass check");

    let src_and = "fn f(a: bool, b: bool) -> bool {\n  a &&& b\n}\n";
    let err = parse(src_and).expect_err("`&&&` must fail");
    let patched = apply_suggestion(src_and, &err);
    check(&parse(&patched).unwrap()).expect("`&&&` -> `&&` fix must pass check");

    // 5. Rust-style `[u64; 16]` array type
    let src_arr = "fn f() {\n  let a: [u64; 16] = [0; 16]\n}\n";
    let err = parse(src_arr).expect_err("`[u64; 16]` must fail");
    let patched = apply_suggestion(src_arr, &err);
    check(&parse(&patched).unwrap()).expect("`[u64; 16]` -> `[16]u64` fix must pass check");
}

#[test]
fn cli_error_format_json_emits_valid_jsonl_and_auto_applicable_fix() {
    let tmp = std::env::temp_dir().join(format!("flint_diag_json_{}.fl", std::process::id()));
    let src = r#"fn make_buf(n: usize) -> Buf<u64> {
  let b = BufU64::zeros(n)
  b
}
"#;
    std::fs::write(&tmp, src).unwrap();

    // Test `--error-format=json` on `flint check`, `flint build`, and `flint test`!
    for subcmd in ["check", "build", "test"] {
        let mut cmd = Command::new(flint_bin());
        cmd.arg(subcmd).arg(&tmp).arg("--error-format=json");
        if subcmd == "check" || subcmd == "build" {
            cmd.arg("--no-cache");
        }
        let out = cmd.output().expect("run flint CLI");
        assert!(!out.status.success(), "`flint {subcmd}` should exit non-zero on error");
        let stderr = String::from_utf8(out.stderr).expect("utf8 stderr");
        let lines: Vec<&str> = stderr.lines().filter(|l| !l.trim().is_empty()).collect();
        assert_eq!(lines.len(), 1, "expected 1 JSONL line for `flint {subcmd}`, got:\n{stderr}");

        let val = JsonParser::parse(lines[0])
            .unwrap_or_else(|e| panic!("invalid JSON from `flint {subcmd}`: {e}\nline: {}", lines[0]));
        assert_eq!(val.get("code").and_then(JsonVal::as_str), Some("F210"));
        assert_eq!(val.get("severity").and_then(JsonVal::as_str), Some("error"));
        assert!(val.get("message").and_then(JsonVal::as_str).unwrap().contains("Alloc"));
        assert_eq!(val.get("line").and_then(JsonVal::as_i64), Some(2));
        assert!(val.get("col").and_then(JsonVal::as_i64).unwrap() >= 1);
        assert!(val.get("end_line").and_then(JsonVal::as_i64).unwrap() >= 2);
        assert!(val.get("end_col").and_then(JsonVal::as_i64).unwrap() >= 1);

        let labels = val.get("labels").and_then(JsonVal::as_arr).expect("labels array");
        assert!(labels.len() >= 2, "expected primary + secondary label, got: {labels:?}");
        assert!(val.get("notes").and_then(JsonVal::as_arr).is_some());
        assert!(!val.get("helps").and_then(JsonVal::as_arr).unwrap().is_empty());

        let sugg = val.get("suggestion").expect("suggestion object");
        assert_eq!(
            sugg.get("applicability").and_then(JsonVal::as_str),
            Some("machine_applicable")
        );
        let sb = sugg.get("start_byte").and_then(JsonVal::as_i64).unwrap() as usize;
        let eb = sugg.get("end_byte").and_then(JsonVal::as_i64).unwrap() as usize;
        let repl = sugg.get("replacement").and_then(JsonVal::as_str).unwrap();
        assert_eq!(repl, " with { Alloc }");

        // Auto-apply the JSON suggestion directly and verify `flint check` succeeds!
        if subcmd == "check" {
            let mut fixed = String::new();
            fixed.push_str(&src[..sb]);
            fixed.push_str(repl);
            fixed.push_str(&src[eb..]);
            let fixed_path = std::env::temp_dir()
                .join(format!("flint_diag_json_fixed_{}.fl", std::process::id()));
            std::fs::write(&fixed_path, &fixed).unwrap();
            let ok_out = Command::new(flint_bin())
                .args(["check", fixed_path.to_str().unwrap(), "--no-cache"])
                .output()
                .expect("run flint check on fixed file");
            let _ = std::fs::remove_file(&fixed_path);
            assert!(
                ok_out.status.success(),
                "auto-fixed file failed `flint check`: {}",
                String::from_utf8_lossy(&ok_out.stderr)
            );
        }
    }

    // Also verify `--error-format=human` emits crisp multi-span output on stderr
    let human_out = Command::new(flint_bin())
        .args(["check", tmp.to_str().unwrap(), "--error-format=human", "--no-cache"])
        .output()
        .expect("run flint human");
    assert!(!human_out.status.success());
    let human_err = String::from_utf8_lossy(&human_out.stderr);
    assert!(human_err.contains("error[F210]"), "got:\n{human_err}");
    assert!(human_err.contains("--> "), "got:\n{human_err}");
    assert!(human_err.contains("+++"), "got:\n{human_err}");

    let _ = std::fs::remove_file(&tmp);
}
