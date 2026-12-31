//! End-to-end verification suite for:
//! 1. Extended compile-time format specifiers (`:x`, `:X`, `:b`, `:08x`, `:016x`, `:08b`, `:04`,
//!    `:>10`, `:<10`, `:>10x`, `:<8b`, `:.0`, `:.2`, `:.4`, `:>8.2`, `:<8.2`, `:08.2`,
//!    negative zero-padding, `NaN`/`inf`/`-inf`, named & positional args, and 15+ negative checks).
//! 2. Pure-Flint FIPS 180-4 `SHA-256` (`Sha256` streaming hasher + `sha256` -> `[32]u8` + `sha256_hex`)
//!    with all NIST test vectors and multi-chunk boundary tests across ARM64, WASM32, and x86-64.
//! 3. Zero `Unsafe` / zero `@trusted` audit on both `std/string.fl` and `std/hash.fl`.

use flint_arm64::compile_ssa_arm64;
use flint_check::{check, check_for_target};
use flint_core::{SimdWidth, TargetConfig};
use flint_ir::{lower_to_ssa_with_tests_for_target, SsaInst};
use flint_syntax::{load_program, Program};
use flint_wasm::compile_wasm;
use flint_x86_64::compile_ssa_x86_64;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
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
    let dir = std::env::temp_dir().join(format!("flint_e2e_f5_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    let fl_path = dir.join("main.fl");
    std::fs::write(&fl_path, src).expect("write temp fl");
    let prog = load_program(&fl_path, Some(&std_dir()))
        .unwrap_or_else(|d| panic!("[{tag}] load/parse failed: {d:?}"));
    let _ = std::fs::remove_dir_all(&dir);
    prog
}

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
    let arm_bin = std::env::temp_dir().join(format!("flint_f5_{tag}_arm64_{}", std::process::id()));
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

    // 2. WASM32 live execution via Node.js
    let wasm_t = TargetConfig::wasm32();
    let checked_wasm = check_for_target(prog, wasm_t)
        .unwrap_or_else(|ds| panic!("[{tag}] wasm32 check failed: {ds:?}"));
    let ssa_wasm = lower_to_ssa_with_tests_for_target(prog, &checked_wasm, 1, wasm_t)
        .unwrap_or_else(|e| panic!("[{tag}] wasm32 SSA lower failed: {e}"));
    let art_wasm = compile_wasm(&ssa_wasm)
        .unwrap_or_else(|e| panic!("[{tag}] wasm32 codegen failed: {e}"));
    let wasm_p = std::env::temp_dir().join(format!("flint_f5_{tag}_{}.wasm", std::process::id()));
    let js_p = std::env::temp_dir().join(format!("flint_f5_{tag}_{}.mjs", std::process::id()));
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
        std::env::temp_dir().join(format!("flint_f5_{tag}_x64_{}.elf", std::process::id()));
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
fn extended_format_specifiers_all_three_backends() {
    let src = r####"
use "std/string.fl"

test "hex, uppercase hex, binary, and zero-padding" {
    provide { Alloc } {
        let mut s = StrBuf::new()

        let v: u64 = 0x2a
        fmt(inout s, "{:x}|{:X}|{:b}", v, v, 5 as u64)
        check str_eq(s.as_slice(), "2a|2A|101")

        s.clear()
        fmt(inout s, "{:08x}|{:016x}|{:08X}|{:08b}|{:04}", 0xdead as u64, 0x1234abcd as u64, 0xbeef as u64, 5 as u64, 7 as u64)
        check str_eq(s.as_slice(), "0000dead|000000001234abcd|0000BEEF|00000101|0007")

        // Negative integer zero-padding puts '-' before leading zeros!
        s.clear()
        fmt(inout s, "{:05}|{:03}|{:02}|{:05}", -42, -42, -42, 0 as i64)
        check str_eq(s.as_slice(), "-0042|-42|-42|00000")

        // Narrow signed integers masked cleanly in :b and :x
        s.clear()
        let nb: i8 = -1 as i8
        let zero: u64 = 0
        fmt(inout s, "{nb:b}|{zero:b}|{zero:04b}")
        check str_eq(s.as_slice(), "11111111|0|0000")
    }
}

test "alignment width padding across strings, StrBuf, bools, and integers" {
    provide { Alloc } {
        let mut s = StrBuf::new()

        let name = "flint"
        fmt(inout s, "[{name:<10}]|[{name:>10}]|[{:>10}]|[{:<10}]", 42 as u64, 42 as u64)
        check str_eq(s.as_slice(), "[flint     ]|[     flint]|[        42]|[42        ]")

        s.clear()
        fmt(inout s, "[{:>10x}]|[{:<8b}]|[{:>6}]|[{:<6}]", 0xab as u64, 5 as u64, -42, -42)
        check str_eq(s.as_slice(), "[        ab]|[101     ]|[   -42]|[-42   ]")

        // Width narrower than value never truncates
        s.clear()
        fmt(inout s, "[{:>3}]|[{:<3}]|[{:03x}]", "abcdef", 12345 as u64, 0x1234 as u64)
        check str_eq(s.as_slice(), "[abcdef]|[12345]|[1234]")

        // StrBuf, quoted debug with width, and bool with width
        let mut inner = StrBuf::from_slice("hi")
        s.clear()
        fmt(inout s, "[{inner:>5}]|[{inner:<5}]|[{inner:>6?}]|[{:>6}]|[{:<6}]", true, false)
        check str_eq(s.as_slice(), "[   hi]|[hi   ]|[  \"hi\"]|[  true]|[false ]")
        inner.free()
    }
}

test "float precision, rounding, alignment, zero-pad, negative zero, large, and NaN/inf" {
    provide { Alloc } {
        let mut s = StrBuf::new()

        let pi: f64 = 3.14159265
        fmt(inout s, "{:.2}|{:.4}|{:.0}|{:.6}", pi, pi, pi, 1.5)
        check str_eq(s.as_slice(), "3.14|3.1416|3|1.500000")

        // Rounding carry across integer boundary & half-up
        s.clear()
        fmt(inout s, "{:.2}|{:.0}|{:.0}|{:.2}", 9.999, 2.5, -2.5, -3.14159)
        check str_eq(s.as_slice(), "10.00|3|-3|-3.14")

        // Width + precision + alignment + zero-pad
        s.clear()
        fmt(inout s, "[{:>8.2}]|[{:<8.2}]|[{:08.2}]|[{:08.2}]", 3.14159, 3.14159, 3.14159, -3.14159)
        check str_eq(s.as_slice(), "[    3.14]|[3.14    ]|[00003.14]|[-0003.14]")

        // Negative zero, positive zero, f32 promotion
        s.clear()
        let neg_zero: f64 = f64_from_bits(0x8000_0000_0000_0000)
        let f32v: f32 = 2.25f32
        fmt(inout s, "{neg_zero:.2}|{neg_zero:.0}|{:.3}|{f32v:.2}", 0.0)
        check str_eq(s.as_slice(), "-0.00|-0|0.000|2.25")

        // Special IEEE-754 values: NaN, inf, -inf (never zero-padded with '0')
        s.clear()
        let nan_v: f64 = f64_from_bits(0x7FF8_0000_0000_0000)
        let inf_v: f64 = f64_from_bits(0x7FF0_0000_0000_0000)
        let ninf_v: f64 = f64_from_bits(0xFFF0_0000_0000_0000)
        fmt(inout s, "{nan_v:.2}|{inf_v:.2}|{ninf_v:.2}|[{inf_v:06.2}]|[{nan_v:>6.2}]")
        check str_eq(s.as_slice(), "NaN|inf|-inf|[   inf]|[   NaN]")

        // Large magnitude float (>= 1e18) formats cleanly without integer overflow or WASM trap
        s.clear()
        let big: f64 = 100000000000000000000.0
        fmt(inout s, "{big:.2}")
        check str_eq(s.as_slice(), "100000000000000000000.00")
    }
}

test "named and explicit positional args combined with extended specifiers" {
    provide { Alloc } {
        let mut s = StrBuf::new()
        let val: u32 = 0x1a2b
        let name = "sha"
        fmt_ln(inout s, "{name:<12}{val:08x} {0:>8.2} {1:08b}", 12.345, 9 as u64)
        check str_eq(s.as_slice(), "sha         00001a2b    12.35 00001001\n")
    }
}
"####;

    let prog = load_inline_program("ext_specs", src);

    // Verify direct compile-time lowering into StrBuf__push_* methods (zero runtime fmt calls)
    let checked = check(&prog).expect("check ok");
    let ssa = lower_to_ssa_with_tests_for_target(&prog, &checked, 0, TargetConfig::arm64())
        .expect("lower ok");
    let mut saw_push_bin = false;
    let mut saw_push_u64_fmt = false;
    let mut saw_push_i64_fmt = false;
    let mut saw_push_f64_fixed = false;
    let mut saw_push_f64_fmt = false;
    let mut saw_push_str_fmt = false;
    for f in &ssa.funcs {
        for blk in &f.blocks {
            for inst in &blk.insts {
                if let SsaInst::Call { callee, .. } = inst {
                    assert!(callee != "fmt" && callee != "fmt_ln");
                    match callee.as_str() {
                        "StrBuf$m$push_bin" => saw_push_bin = true,
                        "StrBuf$m$push_u64_fmt" => saw_push_u64_fmt = true,
                        "StrBuf$m$push_i64_fmt" => saw_push_i64_fmt = true,
                        "StrBuf$m$push_f64_fixed" => saw_push_f64_fixed = true,
                        "StrBuf$m$push_f64_fmt" => saw_push_f64_fmt = true,
                        "StrBuf$m$push_str_fmt" => saw_push_str_fmt = true,
                        _ => {}
                    }
                }
            }
        }
    }
    assert!(saw_push_bin, "expected StrBuf__push_bin fast path");
    assert!(saw_push_u64_fmt, "expected StrBuf__push_u64_fmt");
    assert!(saw_push_i64_fmt, "expected StrBuf__push_i64_fmt");
    assert!(saw_push_f64_fixed, "expected StrBuf__push_f64_fixed fast path");
    assert!(saw_push_f64_fmt, "expected StrBuf__push_f64_fmt");
    assert!(saw_push_str_fmt, "expected StrBuf__push_str_fmt");

    run_program_all_three_backends("ext_specs", &prog);
}

#[test]
fn extended_format_specifiers_negative_diagnostics() {
    // 1. Unknown type specifier `:z`
    assert_fmt_error(
        "neg_spec_z",
        "use \"std/string.fl\"\nfn f() with { Alloc } { let mut o = StrBuf::new(); fmt(inout o, \"{:z}\", 1 as u64) }\n",
        "F201",
        "invalid format specifier `:z`",
    );

    // 2. Empty specifier `:`
    assert_fmt_error(
        "neg_spec_empty",
        "use \"std/string.fl\"\nfn f() with { Alloc } { let mut o = StrBuf::new(); fmt(inout o, \"{:}\", 1 as u64) }\n",
        "F201",
        "invalid format specifier `:`",
    );

    // 3. Double dot `:..2`
    assert_fmt_error(
        "neg_spec_dotdot",
        "use \"std/string.fl\"\nfn f() with { Alloc } { let mut o = StrBuf::new(); fmt(inout o, \"{:..2}\", 1.5) }\n",
        "F201",
        "expected precision digits",
    );

    // 4. Trailing dot `:.`
    assert_fmt_error(
        "neg_spec_dot_empty",
        "use \"std/string.fl\"\nfn f() with { Alloc } { let mut o = StrBuf::new(); fmt(inout o, \"{:.}\", 1.5) }\n",
        "F201",
        "expected precision digits",
    );

    // 5. Double align `:<<4`
    assert_fmt_error(
        "neg_spec_double_align",
        "use \"std/string.fl\"\nfn f() with { Alloc } { let mut o = StrBuf::new(); fmt(inout o, \"{:<<4}\", 1 as u64) }\n",
        "F201",
        "alignment requires a positive width",
    );

    // 6. Zero-pad with no width `{:0}`
    assert_fmt_error(
        "neg_spec_zero_only",
        "use \"std/string.fl\"\nfn f() with { Alloc } { let mut o = StrBuf::new(); fmt(inout o, \"{:0}\", 1 as u64) }\n",
        "F201",
        "zero-padding requires a positive width",
    );

    // 7. Zero-pad with width 0 `{:00}`
    assert_fmt_error(
        "neg_spec_zero_width",
        "use \"std/string.fl\"\nfn f() with { Alloc } { let mut o = StrBuf::new(); fmt(inout o, \"{:00}\", 1 as u64) }\n",
        "F201",
        "width must be greater than 0",
    );

    // 8. Align without width `{:<}`
    assert_fmt_error(
        "neg_spec_align_no_width",
        "use \"std/string.fl\"\nfn f() with { Alloc } { let mut o = StrBuf::new(); fmt(inout o, \"{:<}\", \"hi\") }\n",
        "F201",
        "alignment requires a positive width",
    );

    // 9. Combine align and zero-pad `{:>08}`
    assert_fmt_error(
        "neg_spec_align_zero",
        "use \"std/string.fl\"\nfn f() with { Alloc } { let mut o = StrBuf::new(); fmt(inout o, \"{:>08}\", 1 as u64) }\n",
        "F201",
        "cannot combine alignment with zero-padding",
    );

    // 10. Binary `:b` on float
    assert_fmt_error(
        "neg_bin_on_f64",
        "use \"std/string.fl\"\nfn f() with { Alloc } { let mut o = StrBuf::new(); fmt(inout o, \"{:b}\", 1.5) }\n",
        "F201",
        "requires an integer",
    );

    // 11. Hex `:X` on f32
    assert_fmt_error(
        "neg_hex_on_f32",
        "use \"std/string.fl\"\nfn f() with { Alloc } { let mut o = StrBuf::new(); let v: f32 = 1.5f32; fmt(inout o, \"{v:X}\") }\n",
        "F201",
        "requires an integer",
    );

    // 12. Binary `:b` on bool
    assert_fmt_error(
        "neg_bin_on_bool",
        "use \"std/string.fl\"\nfn f() with { Alloc } { let mut o = StrBuf::new(); fmt(inout o, \"{:b}\", true) }\n",
        "F201",
        "requires an integer",
    );

    // 13. Precision `:.2` on integer
    assert_fmt_error(
        "neg_prec_on_int",
        "use \"std/string.fl\"\nfn f() with { Alloc } { let mut o = StrBuf::new(); fmt(inout o, \"{:.2}\", 42 as u64) }\n",
        "F201",
        "requires a floating-point value",
    );

    // 14. Precision `:.2` on string
    assert_fmt_error(
        "neg_prec_on_str",
        "use \"std/string.fl\"\nfn f() with { Alloc } { let mut o = StrBuf::new(); fmt(inout o, \"{:.2}\", \"abc\") }\n",
        "F201",
        "requires a floating-point value",
    );

    // 15. Precision `:.2` on bool
    assert_fmt_error(
        "neg_prec_on_bool",
        "use \"std/string.fl\"\nfn f() with { Alloc } { let mut o = StrBuf::new(); fmt(inout o, \"{:.2}\", true) }\n",
        "F201",
        "requires a floating-point value",
    );

    // 16. Zero-padding `:08` on string
    assert_fmt_error(
        "neg_zpad_on_str",
        "use \"std/string.fl\"\nfn f() with { Alloc } { let mut o = StrBuf::new(); fmt(inout o, \"{:08}\", \"hi\") }\n",
        "F201",
        "zero-padding format specifier requires a numeric value",
    );

    // 17. Zero-padding `:08` on StrBuf
    assert_fmt_error(
        "neg_zpad_on_strbuf",
        "use \"std/string.fl\"\nfn f() with { Alloc } { let mut o = StrBuf::new(); let mut b = StrBuf::from_slice(\"hi\"); fmt(inout o, \"{b:08}\"); b.free() }\n",
        "F201",
        "zero-padding format specifier requires a numeric value",
    );

    // 18. Zero-padding `:08` on bool
    assert_fmt_error(
        "neg_zpad_on_bool",
        "use \"std/string.fl\"\nfn f() with { Alloc } { let mut o = StrBuf::new(); fmt(inout o, \"{:08}\", false) }\n",
        "F201",
        "zero-padding format specifier requires a numeric value",
    );

    // 19. Precision combined with hex `{:.2x}`
    assert_fmt_error(
        "neg_prec_with_hex",
        "use \"std/string.fl\"\nfn f() with { Alloc } { let mut o = StrBuf::new(); fmt(inout o, \"{:.2x}\", 1 as u64) }\n",
        "F201",
        "cannot be combined",
    );
}

#[test]
fn std_hash_sha256_all_three_backends_and_zero_unsafe_audit() {
    let test_file = std_dir().join("hash_tests.fl");
    let prog = load_program(&test_file, Some(&std_dir()))
        .unwrap_or_else(|d| panic!("load std/hash_tests.fl failed: {d:?}"));
    run_program_all_three_backends("std_hash_sha256", &prog);

    // Verify `flint explain --assumptions` reports 0 Unsafe blocks and 0 @trusted on BOTH std/hash.fl and std/string.fl
    for fname in ["hash.fl", "string.fl"] {
        let path = std_dir().join(fname);
        let out = Command::new(flint_bin())
            .args(["explain", "--assumptions", path.to_str().unwrap()])
            .output()
            .expect("run flint explain --assumptions");
        assert!(
            out.status.success(),
            "flint explain --assumptions {fname} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains("`provide { Unsafe }` blocks:   0"),
            "expected 0 Unsafe blocks in std/{fname}:\n{stdout}"
        );
        assert!(
            stdout.contains("`@trusted` functions:          0"),
            "expected 0 @trusted functions in std/{fname}:\n{stdout}"
        );
    }
}
