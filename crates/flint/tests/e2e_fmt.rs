//! End-to-end verification suite for compile-time string formatting sugar (`fmt` / `fmt_ln`)
//! and production zero-`Unsafe` `std/string.fl` (`StrBuf` + string utilities) across:
//! - ARM64 (live Mach-O execution)
//! - WASM32 (live Node.js execution)
//! - x86-64 Linux ELF64 (valid ELF64 + clean disassembly)

use flint_arm64::compile_ssa_arm64;
use flint_check::{check, check_for_target};
use flint_core::{SimdWidth, TargetConfig};
use flint_ir::{lower_to_ssa_with_tests_for_target, SsaInst};
use flint_syntax::{load_program, Program};
use flint_wasm::compile_wasm;
use flint_x86_64::compile_ssa_x86_64;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn std_dir() -> PathBuf {
    repo_root().join("std")
}

fn flint_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_flint"))
}

fn load_inline_program(tag: &str, src: &str) -> Program {
    let dir = std::env::temp_dir().join(format!("flint_e2e_fmt_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    let fl_path = dir.join("main.fl");
    std::fs::write(&fl_path, src).expect("write temp fl");
    let prog = load_program(&fl_path, Some(&std_dir()))
        .unwrap_or_else(|d| panic!("[{tag}] load/parse failed: {d:?}"));
    let _ = std::fs::remove_dir_all(&dir);
    prog
}

/// Compile and execute a Flint test program live on ARM64 + live on WASM32 (Node),
/// AND verify a valid Linux x86-64 ELF64 binary (+ clean `objdump -d` when available).
fn run_program_all_three_backends(tag: &str, prog: &Program) {
    // 1. ARM64 live execution
    let arm_t = TargetConfig::arm64();
    let checked_arm = check_for_target(prog, arm_t)
        .unwrap_or_else(|ds| panic!("[{tag}] arm64 check failed: {ds:?}"));
    let ssa_arm = lower_to_ssa_with_tests_for_target(prog, &checked_arm, 1, arm_t)
        .unwrap_or_else(|e| panic!("[{tag}] arm64 SSA lower failed: {e}"));
    assert!(
        !ssa_arm.test_names.is_empty(),
        "[{tag}] expected at least one `test` block"
    );
    let art_arm = compile_ssa_arm64(&ssa_arm, tag)
        .unwrap_or_else(|e| panic!("[{tag}] arm64 codegen failed: {e}"));
    let arm_bin = std::env::temp_dir().join(format!("flint_fmt_{tag}_arm64_{}", std::process::id()));
    std::fs::write(&arm_bin, &art_arm.binary).expect("write arm64 bin");
    std::fs::set_permissions(&arm_bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    let arm_out = Command::new(&arm_bin).output().expect("execute arm64 bin");
    let _ = std::fs::remove_file(&arm_bin);
    assert!(
        arm_out.status.success(),
        "[{tag}] ARM64 live test failed (exit {:?}): {}",
        arm_out.status.code(),
        String::from_utf8_lossy(&arm_out.stderr)
    );

    // 2. WASM32 live execution via Node
    let wasm_t = TargetConfig::wasm32();
    let checked_wasm = check_for_target(prog, wasm_t)
        .unwrap_or_else(|ds| panic!("[{tag}] wasm32 check failed: {ds:?}"));
    let ssa_wasm = lower_to_ssa_with_tests_for_target(prog, &checked_wasm, 1, wasm_t)
        .unwrap_or_else(|e| panic!("[{tag}] wasm32 SSA lower failed: {e}"));
    let art_wasm = compile_wasm(&ssa_wasm)
        .unwrap_or_else(|e| panic!("[{tag}] wasm32 codegen failed: {e}"));
    let wasm_p = std::env::temp_dir().join(format!("flint_fmt_{tag}_{}.wasm", std::process::id()));
    let js_p = std::env::temp_dir().join(format!("flint_fmt_{tag}_{}.mjs", std::process::id()));
    std::fs::write(&wasm_p, &art_wasm.wasm).expect("write wasm");
    let js = format!(
        "import fs from 'node:fs';\nconst {{ instance }} = await WebAssembly.instantiate(fs.readFileSync({:?}));\nconst n = instance.exports.main();\nif (n !== {}n) {{ throw new Error('expected {} tests, got ' + n); }}\n",
        wasm_p.to_str().unwrap(),
        ssa_wasm.test_names.len(),
        ssa_wasm.test_names.len(),
    );
    std::fs::write(&js_p, js).expect("write mjs");
    let node_out = Command::new("node").arg(&js_p).output().expect("run node");
    let _ = std::fs::remove_file(&wasm_p);
    let _ = std::fs::remove_file(&js_p);
    assert!(
        node_out.status.success(),
        "[{tag}] WASM32 live test failed: {}",
        String::from_utf8_lossy(&node_out.stderr)
    );

    // 3. x86-64 Linux ELF64 verification
    let x64_t = TargetConfig::x86_64(SimdWidth::W128);
    let checked_x64 = check_for_target(prog, x64_t)
        .unwrap_or_else(|ds| panic!("[{tag}] x86_64 check failed: {ds:?}"));
    let ssa_x64 = lower_to_ssa_with_tests_for_target(prog, &checked_x64, 1, x64_t)
        .unwrap_or_else(|e| panic!("[{tag}] x86_64 SSA lower failed: {e}"));
    let art_x64 = compile_ssa_x86_64(&ssa_x64)
        .unwrap_or_else(|e| panic!("[{tag}] x86_64 codegen failed: {e}"));
    assert_eq!(&art_x64.binary[0..4], b"\x7FELF", "[{tag}] invalid ELF magic");
    assert_eq!(art_x64.binary[4], 2, "[{tag}] expected ELF64");
    assert_eq!(
        u16::from_le_bytes([art_x64.binary[18], art_x64.binary[19]]),
        62,
        "[{tag}] expected EM_X86_64"
    );
    assert!(art_x64.code_bytes > 0, "[{tag}] x86_64 code empty");

    let x64_elf =
        std::env::temp_dir().join(format!("flint_fmt_{tag}_x64_{}.elf", std::process::id()));
    std::fs::write(&x64_elf, &art_x64.binary).expect("write x64 elf");
    if let Ok(dis) = Command::new("objdump")
        .args(["-d", x64_elf.to_str().unwrap()])
        .output()
    {
        if dis.status.success() {
            let txt = String::from_utf8_lossy(&dis.stdout);
            assert!(
                !txt.contains("<unknown>") && !txt.contains("(bad)"),
                "[{tag}] x86_64 disassembly contained invalid instruction:\n{txt}"
            );
        }
    }
    let _ = std::fs::remove_file(&x64_elf);
}

fn assert_fmt_error(tag: &str, src: &str, expected_code: &str, expected_substr: &str) {
    let prog = load_inline_program(tag, src);
    let Err(ds) = check(&prog) else {
        panic!("[{tag}] expected diagnostic `{expected_code}`, but check succeeded!");
    };
    let matching = ds.iter().any(|d| {
        d.code == expected_code
            && (d.message.contains(expected_substr)
                || d.helps.iter().any(|h| h.contains(expected_substr))
                || d.notes.iter().any(|n| n.contains(expected_substr)))
    });
    assert!(
        matching,
        "[{tag}] expected `{expected_code}` containing `{expected_substr}`, got:\n{ds:#?}"
    );
}

#[test]
fn std_string_tests_all_three_backends_and_zero_unsafe_audit() {
    let test_file = std_dir().join("string_tests.fl");
    let prog = load_program(&test_file, Some(&std_dir()))
        .unwrap_or_else(|d| panic!("load std/string_tests.fl failed: {d:?}"));
    run_program_all_three_backends("std_string_suite", &prog);

    // Verify `flint explain --assumptions std/string.fl` reports 0 Unsafe blocks and 0 @trusted
    let string_fl = std_dir().join("string.fl");
    let out = Command::new(flint_bin())
        .args(["explain", "--assumptions", string_fl.to_str().unwrap()])
        .output()
        .expect("run flint explain --assumptions");
    assert!(
        out.status.success(),
        "flint explain --assumptions failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("`provide { Unsafe }` blocks:   0"),
        "expected 0 Unsafe blocks in std/string.fl:\n{stdout}"
    );
    assert!(
        stdout.contains("`@trusted` functions:          0"),
        "expected 0 @trusted functions in std/string.fl:\n{stdout}"
    );
}

#[test]
fn fmt_and_fmt_ln_named_positional_specifiers_types_all_three_backends() {
    let src = r####"
use "std/string.fl"

const APP_NAME: str = "flint"
const APP_VER: u64 = 2

linear struct CodegenCtx {
    indent: u64,
    out: StrBuf,
}

impl CodegenCtx {
    fn new() -> CodegenCtx with { Alloc } {
        CodegenCtx { indent: 2, out: StrBuf::new() }
    }
    fn drop(move self) with { Alloc } {
        self.out.free()
    }
}

test "fmt named and positional interpolation with specifiers and brace escaping" {
    provide { Alloc } {
        let mut out = StrBuf::new()

        let name = "answer"
        let val: i64 = -42
        let code: u64 = 0xdeadbeef
        fmt(inout out, "let {name} = {val}; // hex=0x{code:x} HEX=0x{code:X}\n")
        check str_eq(out.as_slice(), "let answer = -42; // hex=0xdeadbeef HEX=0xDEADBEEF\n")

        // Positional args + expressions + explicit indices
        out.clear()
        let fn_name = "add"
        let arg_count: usize = 2
        let ret_ty = "i64"
        fmt(inout out, "fn {}({}) -> {}", fn_name, arg_count, ret_ty)
        check str_eq(out.as_slice(), "fn add(2) -> i64")

        out.clear()
        fmt(inout out, "{1} then {0} and {1:X}", 10, 255)
        check str_eq(out.as_slice(), "255 then 10 and FF")

        // Brace escaping {{ and }} + mixed named/positional
        out.clear()
        let tag = "div"
        fmt(inout out, "<{tag}>{{key: {}}}</{tag}>", 99)
        check str_eq(out.as_slice(), "<div>{key: 99}</div>")

        // fmt_ln ending with placeholder vs literal vs empty
        out.clear()
        let i: usize = 7
        let score: f64 = 98.5
        fmt_ln(inout out, "line {i}: {score}")
        fmt_ln(inout out, "done!")
        fmt_ln(inout out, "")
        check str_eq(out.as_slice(), "line 7: 98.5\ndone!\n\n")
    }
}

test "fmt auto-dispatch across every primitive type, StrBuf, Slice, debug, and const" {
    provide { Alloc } {
        let mut out = StrBuf::new()

        let vu8: u8 = 250
        let vu16: u16 = 60000
        let vu32: u32 = 3000000000
        let vu64: u64 = 9000000000000
        let vusz: usize = 123
        fmt(inout out, "{vu8},{vu16},{vu32},{vu64},{vusz}")
        check str_eq(out.as_slice(), "250,60000,3000000000,9000000000000,123")

        out.clear()
        let vi8: i8 = -12 as i8
        let vi16: i16 = -3000 as i16
        let vi32: i32 = -70000 as i32
        let vi64: i64 = -9223372036854775807 - 1
        let visz: isize = -55 as isize
        fmt(inout out, "{vi8},{vi16},{vi32},{vi64},{visz},{}", -99)
        check str_eq(out.as_slice(), "-12,-3000,-70000,-9223372036854775808,-55,-99")

        // Hex masking for narrow signed integers (-1 as i8 -> ff, -1 as i16 -> FFFF)
        out.clear()
        let neg_b: i8 = -1 as i8
        let neg_s: i16 = -1 as i16
        fmt(inout out, "{neg_b:x}:{neg_s:X}")
        check str_eq(out.as_slice(), "ff:FFFF")

        // Floats (f32 promoted to f64, f64, unsuffixed float literal) and bools
        out.clear()
        let f32v: f32 = 1.5f32
        let f64v: f64 = -3.25
        let ok: bool = true
        let no: bool = false
        fmt(inout out, "{f32v} {f64v} {} {ok} {no}", 0.0)
        check str_eq(out.as_slice(), "1.5 -3.25 0.0 true false")

        // StrBuf formatted directly + debug/quoted specifier `{:?}` + constants
        let mut inner = StrBuf::from_slice("hi \"flint\"\n")
        out.clear()
        fmt(inout out, "{APP_NAME}@{APP_VER}: {inner}| {inner:?} | {:?}", "a\\b")
        check str_eq(out.as_slice(), "flint@2: hi \"flint\"\n| \"hi \\\"flint\\\"\\n\" | \"a\\\\b\"")
        inner.free()

        // Formatting into a StrBuf field inside a struct
        let mut ctx = CodegenCtx::new()
        let ind = ctx.indent
        fmt_ln(inout ctx.out, "indent={ind}")
        check str_eq(ctx.out.as_slice(), "indent=2\n")
    }
}

test "fmt with multi-line raw string r#\"...\"# JS/HTML/SQL templates" {
    provide { Alloc } {
        let mut js = StrBuf::new()
        let fn_name = "greet"
        let msg = "hello \"world\""
        let retries: u64 = 3
        fmt(inout js, r#"export function {fn_name}() {{
  const msg = {msg:?};
  return {{ msg, retries: {retries} }};
}}
"#)
        check str_eq(
            js.as_slice(),
            "export function greet() {\n  const msg = \"hello \\\"world\\\"\";\n  return { msg, retries: 3 };\n}\n"
        )
    }
}
"####;
    let prog = load_inline_program("core_fmt", src);

    // Also verify ZERO runtime format-string parsing in lowered SSA IR:
    // the lowered IR must contain direct `StrBuf__push_*` calls and ZERO calls named `fmt` / `fmt_ln`.
    let checked = check(&prog).expect("check ok");
    let ssa = lower_to_ssa_with_tests_for_target(&prog, &checked, 0, TargetConfig::arm64())
        .expect("lower ok");
    let mut saw_push_str = false;
    let mut saw_push_i64 = false;
    let mut saw_push_hex = false;
    let mut saw_push_hex_upper = false;
    let mut saw_push_f64 = false;
    let mut saw_push_bool = false;
    let mut saw_push_quoted = false;
    for f in &ssa.funcs {
        for blk in &f.blocks {
            for inst in &blk.insts {
                if let SsaInst::Call { callee, .. } = inst {
                    assert!(
                        callee != "fmt" && callee != "fmt_ln",
                        "runtime call to `{callee}` leaked into SSA IR!"
                    );
                    match callee.as_str() {
                        "StrBuf$m$push_str" => saw_push_str = true,
                        "StrBuf$m$push_i64" => saw_push_i64 = true,
                        "StrBuf$m$push_hex" => saw_push_hex = true,
                        "StrBuf$m$push_hex_upper" => saw_push_hex_upper = true,
                        "StrBuf$m$push_f64" => saw_push_f64 = true,
                        "StrBuf$m$push_bool" => saw_push_bool = true,
                        "StrBuf$m$push_quoted" => saw_push_quoted = true,
                        _ => {}
                    }
                }
            }
        }
    }
    assert!(saw_push_str, "expected direct StrBuf$m$push_str call");
    assert!(saw_push_i64, "expected direct StrBuf$m$push_i64 call");
    assert!(saw_push_hex, "expected direct StrBuf$m$push_hex call");
    assert!(saw_push_hex_upper, "expected direct StrBuf$m$push_hex_upper call");
    assert!(saw_push_f64, "expected direct StrBuf$m$push_f64 call");
    assert!(saw_push_bool, "expected direct StrBuf$m$push_bool call");
    assert!(saw_push_quoted, "expected direct StrBuf$m$push_quoted call");

    // Verify no unparsed template string `let {name} = {val}` appears in rodata
    let has_raw_tpl = ssa
        .rodata_strs
        .iter()
        .any(|bytes| bytes.windows(6).any(|w| w == b"{name}"));
    assert!(
        !has_raw_tpl,
        "template string `{{name}}` should be compiled away at compile time, never emitted into rodata!"
    );

    run_program_all_three_backends("core_fmt", &prog);
}

#[test]
fn fmt_works_with_qualified_std_string_import() {
    let src = r#"
use "std/string.fl" as s

test "fmt with qualified import `use \"std/string.fl\" as s`" {
    provide { Alloc } {
        let mut out = s::StrBuf::new()
        let x: u64 = 42
        let ok = true
        fmt_ln(inout out, "qualified: x={x}, hex=0x{x:x}, ok={ok}")
        check s::str_eq(out.as_slice(), "qualified: x=42, hex=0x2a, ok=true\n")
    }
}
"#;
    let prog = load_inline_program("qualified_fmt", src);
    run_program_all_three_backends("qualified_fmt", &prog);
}

#[test]
fn fmt_negative_compile_time_diagnostics() {
    // 1. Unclosed `{`
    assert_fmt_error(
        "neg_unclosed_brace",
        r#"
use "std/string.fl"
fn f() with { Alloc } {
    let mut out = StrBuf::new()
    let name = "x"
    fmt(inout out, "hello {name")
}
"#,
        "F201",
        "unclosed `{`",
    );

    // 2. Nested `{` inside placeholder
    assert_fmt_error(
        "neg_nested_brace",
        r#"
use "std/string.fl"
fn f() with { Alloc } {
    let mut out = StrBuf::new()
    fmt(inout out, "bad {a{b}")
}
"#,
        "F201",
        "unclosed `{`",
    );

    // 3. Unmatched `}`
    assert_fmt_error(
        "neg_unmatched_rbrace",
        r#"
use "std/string.fl"
fn f() with { Alloc } {
    let mut out = StrBuf::new()
    fmt(inout out, "stray } brace")
}
"#,
        "F201",
        "unmatched `}`",
    );

    // 4. Unknown variable inside `{var}` (with did-you-mean suggestion!)
    assert_fmt_error(
        "neg_unknown_var",
        r#"
use "std/string.fl"
fn f() with { Alloc } {
    let mut out = StrBuf::new()
    let count: u64 = 10
    fmt(inout out, "total={coutn}")
}
"#,
        "F202",
        "unknown variable `coutn`",
    );

    // 5. Missing positional argument count
    assert_fmt_error(
        "neg_too_few_args",
        r#"
use "std/string.fl"
fn f() with { Alloc } {
    let mut out = StrBuf::new()
    fmt(inout out, "{} and {}", 1)
}
"#,
        "F201",
        "expects 2 positional argument(s), got 1",
    );

    // 6. Extra unused positional argument
    assert_fmt_error(
        "neg_too_many_args",
        r#"
use "std/string.fl"
fn f() with { Alloc } {
    let mut out = StrBuf::new()
    fmt(inout out, "only {}", 1, 2)
}
"#,
        "F201",
        "received 2 positional argument(s), but format string uses 1",
    );

    // 7. Invalid format specifier
    assert_fmt_error(
        "neg_bad_spec",
        r#"
use "std/string.fl"
fn f() with { Alloc } {
    let mut out = StrBuf::new()
    let n: u64 = 5
    fmt(inout out, "{n:q}")
}
"#,
        "F201",
        "invalid format specifier `:q`",
    );

    // 8. Hex specifier on non-integer (`Slice<u8>` / `str`)
    assert_fmt_error(
        "neg_hex_on_str",
        r#"
use "std/string.fl"
fn f() with { Alloc } {
    let mut out = StrBuf::new()
    let s = "abc"
    fmt(inout out, "{s:x}")
}
"#,
        "F201",
        "requires an integer",
    );

    // 9. Non-literal format template
    assert_fmt_error(
        "neg_non_literal_tpl",
        r#"
use "std/string.fl"
fn f(tpl: Slice<u8>) with { Alloc } {
    let mut out = StrBuf::new()
    fmt(inout out, tpl)
}
"#,
        "F201",
        "compile-time string literal",
    );

    // 10. Missing `inout` on target buffer
    assert_fmt_error(
        "neg_missing_inout",
        r#"
use "std/string.fl"
fn f() with { Alloc } {
    let mut out = StrBuf::new()
    fmt(out, "hi")
}
"#,
        "F220",
        "must be passed as `inout`",
    );

    // 11. Aliasing destination buffer via named placeholder `{out}`
    assert_fmt_error(
        "neg_alias_named_out",
        r#"
use "std/string.fl"
fn f() with { Alloc } {
    let mut out = StrBuf::new()
    fmt(inout out, "self={out}")
}
"#,
        "F220",
        "aliasing violation",
    );

    // 12. Missing `Alloc` effect
    assert_fmt_error(
        "neg_missing_alloc",
        r#"
use "std/string.fl"
fn pure_fn(inout out: StrBuf) {
    fmt(inout out, "needs alloc")
}
"#,
        "F210",
        "Alloc",
    );

    // 13. Unsupported arbitrary struct type
    assert_fmt_error(
        "neg_unsupported_struct",
        r#"
use "std/string.fl"
struct Point { x: i64, y: i64 }
fn f() with { Alloc } {
    let mut out = StrBuf::new()
    let p = Point { x: 1, y: 2 }
    fmt(inout out, "{p}")
}
"#,
        "F201",
        "cannot format value of struct type `Point`",
    );

    // Also sanity-check path helper compiles cleanly
    assert!(Path::new(&std_dir()).join("string.fl").exists());
}
