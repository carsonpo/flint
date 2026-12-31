//! End-to-end verification suite for the core language — 
//! 1. Complete integer widths (`i8`, `i16`, `u16`, `i32`, `isize`) + wrapping/saturating arithmetic
//! 2. Lexical `defer { ... }` & deterministic `fn drop(move self)` hooks (LIFO + effect + F222)
//! 3. Expression-oriented `if`/`match`, labeled loops (`'outer`), & raw/multiline strings
//! 4. Inherent methods (`impl Type { ... }`) & qualified module imports (`use "..." as alias`, `pub`, `const`)
//! 5. Compile-time asset embedding (`@embed_bytes`, `@embed_str`) & conditional compilation (`@cfg`, `--cfg`)

use flint_arm64::compile_ssa_arm64;
use flint_check::{check, check_for_target};
use flint_core::{SimdWidth, TargetConfig};
use flint_ir::lower_to_ssa_with_tests_for_target;
use flint_syntax::{load_program_with_options, parse};
use flint_wasm::compile_wasm;
use flint_x86_64::compile_ssa_x86_64;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::Command;

fn flint_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_flint"))
}

fn unique_tmp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("flint_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

/// Compile and execute a Flint test program live on ARM64 + live on WASM32 (Node),
/// AND compile a valid Linux x86-64 ELF64 binary (verifying ELF magic + non-empty code).
fn run_tests_all_three_backends(tag: &str, src: &str) {
    let prog = parse(src).unwrap_or_else(|d| panic!("[{tag}] parse failed: {d:?}"));

    // 1. ARM64 live execution
    let arm_t = TargetConfig::arm64();
    let checked_arm = check_for_target(&prog, arm_t)
        .unwrap_or_else(|ds| panic!("[{tag}] arm64 check failed: {ds:?}"));
    let ssa_arm = lower_to_ssa_with_tests_for_target(&prog, &checked_arm, 1, arm_t)
        .unwrap_or_else(|e| panic!("[{tag}] arm64 SSA lower failed: {e}"));
    assert!(
        !ssa_arm.test_names.is_empty(),
        "[{tag}] expected at least one `test` block"
    );
    let art_arm = compile_ssa_arm64(&ssa_arm, tag)
        .unwrap_or_else(|e| panic!("[{tag}] arm64 codegen failed: {e}"));
    let arm_bin = std::env::temp_dir().join(format!("flint_w1a_{tag}_arm64_{}", std::process::id()));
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
    let checked_wasm = check_for_target(&prog, wasm_t)
        .unwrap_or_else(|ds| panic!("[{tag}] wasm32 check failed: {ds:?}"));
    let ssa_wasm = lower_to_ssa_with_tests_for_target(&prog, &checked_wasm, 1, wasm_t)
        .unwrap_or_else(|e| panic!("[{tag}] wasm32 SSA lower failed: {e}"));
    let art_wasm = compile_wasm(&ssa_wasm)
        .unwrap_or_else(|e| panic!("[{tag}] wasm32 codegen failed: {e}"));
    let wasm_p = std::env::temp_dir().join(format!("flint_w1a_{tag}_{}.wasm", std::process::id()));
    let js_p = std::env::temp_dir().join(format!("flint_w1a_{tag}_{}.mjs", std::process::id()));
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

    // 3. x86-64 Linux ELF64 verification (valid ELF64 header + code emitted)
    let x64_t = TargetConfig::x86_64(SimdWidth::W128);
    let checked_x64 = check_for_target(&prog, x64_t)
        .unwrap_or_else(|ds| panic!("[{tag}] x86_64 check failed: {ds:?}"));
    let ssa_x64 = lower_to_ssa_with_tests_for_target(&prog, &checked_x64, 1, x64_t)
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

    // Verify clean x86-64 disassembly (no invalid/unknown opcodes) if `objdump` is available.
    let x64_elf = std::env::temp_dir().join(format!("flint_w1a_{tag}_x64_{}.elf", std::process::id()));
    std::fs::write(&x64_elf, &art_x64.binary).expect("write x64 elf");
    if let Ok(dis) = Command::new("objdump").args(["-d", x64_elf.to_str().unwrap()]).output() {
        if dis.status.success() {
            let txt = String::from_utf8_lossy(&dis.stdout);
            assert!(
                !txt.contains("<unknown>") && !txt.contains("(bad)"),
                "[{tag}] x86_64 disassembly contained invalid instruction:\n{txt}"
            );
            if tag == "int_widths" {
                assert!(txt.contains("cqo") || txt.contains("cqto"), "missing cqo/cqto in x86-64 disasm");
                assert!(txt.contains("idiv"), "missing idiv in x86-64 disasm");
                assert!(txt.contains("sar"), "missing sar in x86-64 disasm");
                assert!(txt.contains("movzwq"), "missing movzwq in x86-64 disasm");
                assert!(txt.contains("movw"), "missing movw in x86-64 disasm");
            }
        }
    }
    let _ = std::fs::remove_file(&x64_elf);
}

fn assert_check_error(tag: &str, src: &str, expected_code: &str) {
    let prog = parse(src).unwrap_or_else(|d| panic!("[{tag}] expected parse ok, got {d:?}"));
    let Err(ds) = check(&prog) else {
        panic!("[{tag}] expected diagnostic `{expected_code}`, but check succeeded!");
    };
    let codes: Vec<&str> = ds.iter().map(|d| d.code).collect();
    assert!(
        codes.contains(&expected_code),
        "[{tag}] expected `{expected_code}`, got {codes:?} ({ds:?})"
    );
}

#[test]
fn integer_widths_and_wrapping_saturating_arm64_wasm32_x86_64() {
    let src = r#"
struct NarrowPack {
    a: i8,
    b: i16,
    c: u16,
    d: i32,
    e: isize,
}

@export
fn abi_narrow(x: i8, y: i16, z: u16, w: i32, p: isize) -> isize {
    (x as isize) + (y as isize) + (z as isize) + (w as isize) + p
}

fn sum_i16_slice(s: Slice<i16>) -> i64 {
    let mut acc: i64 = 0
    for i in 0..s.len {
        acc = acc + (s[i] as i64)
    }
    acc
}

fn sum_u16_slice(s: Slice<u16>) -> u64 {
    let mut acc: u64 = 0
    for i in 0..s.len {
        acc = acc + (s[i] as u64)
    }
    acc
}

fn test_signed_ops_helper() -> i64 {
    let a: i8 = 200 as i8
    check a == -56
    check a < 0
    check !(a > 0)
    let sh8: i8 = (-16 as i8) >> 2
    check sh8 == -4
    let d8: i8 = (-100 as i8) / (-3 as i8)
    check d8 == 33
    let r8: i8 = (-100 as i8) % (-3 as i8)
    check r8 == -1

    let b: i16 = -1024 as i16
    let sh16: i16 = b >> 3
    check sh16 == -128
    check b / (7 as i16) == -146
    check b % (7 as i16) == -2

    let u: u16 = (-1 as i16) as u16
    check u == 65535
    check (u >> 4) == 4095
    check u > (100 as u16)

    let c: i32 = -25 as i32
    let k: i32 = 2
    check (c / 4) == -6
    check (c % 4) == -1
    check ((-100 as i32) >> k) == -25

    let p: isize = -1000000 as isize
    check (p / 13) == -76923
    check (p % 13) == -1

    let f: f64 = (-42 as i16) as f64
    check f == -42.0
    let back_i8: i8 = (-7.9f64) as i8
    check back_i8 == -7
    let back_u16: u16 = (300.5f32) as u16
    check back_u16 == 300

    let mut pk = NarrowPack {
        a: -12 as i8,
        b: -3000 as i16,
        c: 50000 as u16,
        d: -70000 as i32,
        e: -999999 as isize,
    }
    check pk.a == -12
    check pk.b == -3000
    check pk.c == 50000
    check pk.d == -70000
    check pk.e == -999999
    pk.b = -1234 as i16
    check pk.b == -1234

    abi_narrow(-10 as i8, -20 as i16, 100 as u16, -30 as i32, 5 as isize) as i64
}

fn test_bufs_and_wrapping() -> i64 with { Alloc } {
    // Buf<i8>, Buf<i16>, Buf<u16>, Buf<i32>, Buf<isize>
    let mut bi8 = Buf<i8>::new()
    defer { bi8.free() }
    bi8.push(-128 as i8)
    bi8.push(127 as i8)
    bi8.push(-1 as i8)
    check bi8.len == 3
    if bi8.len >= 3 {
        let i0: usize = 0
        let i1: usize = 1
        let i2: usize = 2
        check bi8[i0] == -128
        check bi8[i1] == 127
        check bi8[i2] == -1
    }

    let mut bi16 = Buf<i16>::new()
    defer { bi16.free() }
    bi16.push(-30000 as i16)
    bi16.push(10000 as i16)
    bi16.push(-500 as i16)
    check sum_i16_slice(bi16.as_slice()) == -20500

    let mut bu16 = Buf<u16>::new()
    defer { bu16.free() }
    bu16.push(60000 as u16)
    bu16.push(5535 as u16)
    check sum_u16_slice(bu16.as_slice()) == 65535

    let mut bi32 = Buf<i32>::new()
    defer { bi32.free() }
    bi32.push(-100000 as i32)
    bi32.push(25000 as i32)
    let mut sum32: i64 = 0
    for i in 0..bi32.len {
        sum32 = sum32 + (bi32[i] as i64)
    }
    check sum32 == -75000

    let mut bisz = Buf<isize>::new()
    defer { bisz.free() }
    bisz.push(-500000 as isize)
    bisz.push(123456 as isize)
    let mut sum_is: isize = 0
    for i in 0..bisz.len {
        sum_is = sum_is + bisz[i]
    }
    check sum_is == -376544

    // Wrapping arithmetic (method + intrinsic forms)
    let u8_max: u8 = 255
    check u8_max.wrapping_add(1) == 0
    check (0 as u8).wrapping_sub(1) == 255
    check (200 as u8).wrapping_mul(2) == 144

    let i8_max: i8 = 127
    check i8_max.wrapping_add(1) == -128
    let i8_min: i8 = -128
    check i8_min.wrapping_sub(1) == 127
    check wrapping_mul(16 as i8, 10 as i8) == -96

    let u16_max: u16 = 65535
    check u16_max.wrapping_add(2) == 1
    let i16_max: i16 = 32767
    check i16_max.wrapping_add(1) == -32768

    let i32_max: i32 = 2147483647
    check i32_max.wrapping_add(1) == -2147483648

    // Saturating arithmetic across all widths (unsigned & signed)
    check u8_max.saturating_add(10) == 255
    check (5 as u8).saturating_sub(20) == 0
    check u16_max.saturating_add(500) == 65535
    check (10 as u16).saturating_sub(100) == 0
    check (4294967290 as u32).saturating_add(100) == 4294967295
    check (10 as u32).saturating_sub(50) == 0

    check i8_max.saturating_add(10) == 127
    check i8_min.saturating_sub(10) == -128
    check saturating_add(i8_min, -5 as i8) == -128
    check saturating_sub(i8_max, -5 as i8) == 127

    check i16_max.saturating_add(1000) == 32767
    check (-32768 as i16).saturating_sub(1000) == -32768

    check i32_max.saturating_add(999) == 2147483647
    check (-2147483648 as i32).saturating_sub(999) == -2147483648

    let u64_max: u64 = 0xFFFF_FFFF_FFFF_FFFF
    check u64_max.saturating_add(1) == u64_max
    check (5 as u64).saturating_sub(99) == 0

    let i64_max: i64 = 0x7FFF_FFFF_FFFF_FFFF as i64
    let i64_min: i64 = (-1 as i64) - i64_max
    check i64_max.saturating_add(1) == i64_max
    check i64_min.saturating_add(-1) == i64_min
    check i64_min.saturating_sub(1) == i64_min
    check i64_max.saturating_sub(-1) == i64_max
    check (0 as i64).saturating_sub(i64_min) == i64_max
    check (10 as i64).saturating_add(-3) == 7

    42
}

test "int widths and wrapping/saturating" {
    check test_signed_ops_helper() == 45
    provide { Alloc } {
        check test_bufs_and_wrapping() == 42
    }
}
"#;
    run_tests_all_three_backends("int_widths", src);

    // Also verify generated C header contains exact narrow integer C types
    let dir = unique_tmp_dir("c_header_ints");
    let fl_path = dir.join("narrow_abi.fl");
    let h_path = dir.join("narrow_abi.h");
    std::fs::write(&fl_path, src).unwrap();
    let out = Command::new(flint_bin())
        .args([
            "build",
            fl_path.to_str().unwrap(),
            "--emit",
            "header",
            "-o",
            h_path.to_str().unwrap(),
        ])
        .output()
        .expect("run flint build --emit header");
    assert!(
        out.status.success(),
        "header emit failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let hdr = std::fs::read_to_string(&h_path).unwrap();
    assert!(hdr.contains("int8_t x"), "missing int8_t in header:\n{hdr}");
    assert!(hdr.contains("int16_t y"), "missing int16_t in header:\n{hdr}");
    assert!(hdr.contains("uint16_t z"), "missing uint16_t in header:\n{hdr}");
    assert!(hdr.contains("int32_t w"), "missing int32_t in header:\n{hdr}");
    assert!(hdr.contains("ptrdiff_t p"), "missing ptrdiff_t in header:\n{hdr}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn defer_and_linear_drop_lifo_and_f222_arm64_wasm32_x86_64() {
    let src = r#"
linear struct ManagedBuf {
    data: Buf<u8>,
    tag: u64,
}

impl ManagedBuf {
    fn new(tag: u64) -> ManagedBuf with { Alloc } {
        let mut d = BufU8::new()
        d.push((tag & 255) as u8)
        ManagedBuf { data: d, tag: tag }
    }

    fn first(self) -> u64 {
        if self.data.len > 0 {
            self.data[0] as u64
        } else {
            0
        }
    }

    fn close(move self) -> u64 with { Alloc } {
        let t = self.tag
        self.data.free()
        consume(move self)
        t
    }

    fn drop(move self) with { Alloc } {
        self.data.free()
    }
}

fn defer_lifo_and_early_return(inout log: Buf<u64>, early: bool) -> u64 with { Alloc } {
    let mut b = BufU8::new()
    defer {
        log.push(100)
        b.free()
    }
    b.push(77)
    defer {
        log.push(200)
    }
    if early {
        defer {
            log.push(300)
        }
        return b[0] as u64
    }
    let m = ManagedBuf::new(55)
    defer {
        log.push(400)
    }
    m.first() + (b[0] as u64)
}

fn defer_and_drop_in_labeled_loops(inout log: Buf<u64>) -> u64 with { Alloc } {
    let mut total: u64 = 0
    'outer: for i in 0..5 {
        let mut row = BufU8::new()
        defer {
            log.push(10 + i)
            row.free()
        }
        row.push(i as u8)
        for j in 0..5 {
            let m = ManagedBuf::new(j)
            defer {
                log.push(100 + j)
            }
            total = total + m.first()
            if i == 2 && j == 1 {
                break 'outer
            }
            if j == 1 {
                continue 'outer
            }
        }
    }
    total
}

fn make_and_return_managed(tag: u64) -> ManagedBuf with { Alloc } {
    let r = ManagedBuf::new(tag)
    r
}

fn test_drop_transfer_and_manual_close() -> u64 with { Alloc } {
    let a = make_and_return_managed(42)
    let v1 = a.first()
    // `a` is automatically dropped on scope exit!
    let b = make_and_return_managed(99)
    // `b` is explicitly consumed via `close(move self)` — must NOT double-drop!
    let v2 = b.close()
    v1 + v2
}

test "defer LIFO, early return, labeled loops, and linear drop" {
    provide { Alloc } {
        let mut log1 = Buf<u64>::new()
        defer { log1.free() }
        let r1 = defer_lifo_and_early_return(inout log1, true)
        check r1 == 77
        // Expected LIFO order on early return: 300 -> 200 -> 100
        check log1.len == 3
        if log1.len >= 3 {
            let i0: usize = 0
            let i1: usize = 1
            let i2: usize = 2
            check log1[i0] == 300
            check log1[i1] == 200
            check log1[i2] == 100
        }

        let mut log2 = Buf<u64>::new()
        defer { log2.free() }
        let r2 = defer_lifo_and_early_return(inout log2, false)
        check r2 == 132
        // Expected LIFO order on normal exit: 400 -> (m dropped) -> 200 -> 100
        check log2.len == 3
        if log2.len >= 3 {
            let i0: usize = 0
            let i1: usize = 1
            let i2: usize = 2
            check log2[i0] == 400
            check log2[i1] == 200
            check log2[i2] == 100
        }

        let mut log3 = Buf<u64>::new()
        defer { log3.free() }
        let tot = defer_and_drop_in_labeled_loops(inout log3)
        // i=0: j=0 (tot+=0, defer 100), j=1 (tot+=1, continue 'outer -> defer 101, defer 10)
        // i=1: j=0 (tot+=0, defer 100), j=1 (tot+=1, continue 'outer -> defer 101, defer 11)
        // i=2: j=0 (tot+=0, defer 100), j=1 (tot+=1, break 'outer -> defer 101, defer 12)
        check tot == 3
        check log3.len == 9
        if log3.len >= 9 {
            let k0: usize = 0
            let k1: usize = 1
            let k2: usize = 2
            let k7: usize = 7
            let k8: usize = 8
            check log3[k0] == 100
            check log3[k1] == 101
            check log3[k2] == 10
            check log3[k7] == 101
            check log3[k8] == 12
        }

        check test_drop_transfer_and_manual_close() == 141
    }
}
"#;
    run_tests_all_three_backends("defer_drop", src);

    // Negative 1: linear struct WITHOUT drop and WITHOUT defer MUST still fail F222!
    assert_check_error(
        "f222_no_drop_no_defer",
        r#"
linear struct RawHandle { fd: u64 }
fn leak() {
    let h = RawHandle { fd: 3 }
}
"#,
        "F222",
    );

    // Negative 2: Buf<u8> WITHOUT defer or manual .free() MUST still fail F222!
    assert_check_error(
        "f222_buf_leak",
        r#"
fn leak_buf() with { Alloc } {
    let mut b = BufU8::new()
    b.push(1)
}
"#,
        "F222",
    );

    // Negative 3: linear struct WITH `fn drop(move self) with { Alloc }` used in pure fn MUST fail F210!
    assert_check_error(
        "f210_drop_effect",
        r#"
linear struct Owned { x: u64 }
impl Owned {
    fn drop(move self) with { Alloc } {
        consume(move self)
    }
}
fn pure_fn() {
    let o = Owned { x: 1 }
}
"#,
        "F210",
    );

    // Negative 4: double-free (defer { b.free() } after manual b.free()) MUST fail F220!
    assert_check_error(
        "f220_defer_double_free",
        r#"
fn double_free() with { Alloc } {
    let mut b = BufU8::new()
    defer { b.free() }
    b.free()
}
"#,
        "F220",
    );

    // Negative 5: `return` inside `defer` MUST fail F201!
    assert_check_error(
        "f201_return_in_defer",
        r#"
fn bad_defer() -> u64 {
    defer { return 1 }
    0
}
"#,
        "F201",
    );
}

#[test]
fn expr_if_match_labeled_loops_and_raw_strings_arm64_wasm32_x86_64() {
    let src = r####"
enum Tok {
    Num(i64),
    Neg(i64),
    Eof,
}

struct Pair {
    a: i64,
    b: i64,
}

fn make_tok(k: i64) -> Tok {
    if k < 0 {
        Tok::Neg(-k)
    } else if k == 0 {
        Tok::Eof
    } else {
        Tok::Num(k * 10)
    }
}

fn eval_tok(k: i64) -> i64 {
    match make_tok(k) {
        Tok::Num(v) => v + 1,
        Tok::Neg(v) => -(v + 2),
        Tok::Eof => 0,
    }
}

fn add2(a: i64, b: i64) -> i64 {
    a + b
}

fn make_pair(flag: bool) -> Pair {
    if flag {
        Pair { a: 10, b: 20 }
    } else {
        Pair { a: 30, b: 40 }
    }
}

fn classify(x: i64) -> i64 {
    return if x > 10 {
        100
    } else if x > 0 {
        50
    } else {
        -1
    }
}

fn labeled_matrix_search(target: u64) -> u64 {
    let mut found: u64 = 0
    let mut r: u64 = 0
    'rows: while r < 6 {
        r = r + 1
        'cols: for c in 0..6 {
            if c == 2 {
                continue 'cols
            }
            let val = r * 10 + c
            if val == target {
                found = val
                break 'rows
            }
            if c == 4 {
                continue 'rows
            }
        }
    }
    found
}

test "expr if/match, labeled loops, and raw/multiline strings" {
    // `let x = if ...` (scalar, float, struct, slice)
    let x: i64 = if 3 < 5 { 42 } else { 99 }
    check x == 42
    let y: f64 = if x == 42 { 1.5 } else { 2.5 }
    check y == 1.5
    let p = make_pair(false)
    check p.a == 30
    check p.b == 40
    let s = if x == 42 { "yes" } else { "no" }
    check s.len == 3

    // `if` as call argument & return value
    check add2(if x == 42 { 10 } else { 1 }, if x != 42 { 2 } else { 20 }) == 30
    check classify(25) == 100
    check classify(5) == 50
    check classify(-3) == -1

    // `match` in expression position with non-var scrutinee & as call argument
    let m1 = eval_tok(4)
    let m2 = eval_tok(-3)
    let m3 = eval_tok(0)
    check m1 == 41
    check m2 == -5
    check m3 == 0
    let m4 = add2(
        match make_tok(2) {
            Tok::Num(v) => v,
            _ => 0,
        },
        7,
    )
    check m4 == 27

    // Labeled `while` and `for` with `break 'rows` and `continue 'rows` / `continue 'cols`
    check labeled_matrix_search(33) == 33
    check labeled_matrix_search(32) == 0
    check labeled_matrix_search(35) == 0

    // Raw & multiline string literals: r"...", r#"..."#, r##"..."##
    let raw1 = r"a\nb\t"
    check raw1.len == 6
    let b1 = raw1.as_bytes()
    if b1.len >= 6 {
        let i1: usize = 1
        let i2: usize = 2
        check b1[i1] == b'\\'
        check b1[i2] == b'n'
    }

    let raw2 = r#"say "hi" \n"#
    check raw2.len == 11
    let b2 = raw2.as_bytes()
    if b2.len >= 11 {
        let i4: usize = 4
        let i7: usize = 7
        check b2[i4] == 34
        check b2[i7] == 34
    }

    let raw3 = r##"line1 "# still
line2"##
    check raw3.len == 20
    let b3 = raw3.as_bytes()
    if b3.len >= 15 {
        let i14: usize = 14
        check b3[i14] == b'\n'
    }
}
"####;
    run_tests_all_three_backends("expr_ctrl_raw", src);

    // Negative: mismatched `if` expression branches -> F201
    assert_check_error(
        "f201_if_branch_mismatch",
        r#"
fn bad(c: bool) -> i64 {
    let x = if c { 1 } else { true }
    0
}
"#,
        "F201",
    );

    // Negative: unknown loop label -> F201
    assert_check_error(
        "f201_unknown_label",
        r#"
fn bad() {
    while true {
        break 'missing
    }
}
"#,
        "F201",
    );
}

#[test]
fn inherent_methods_and_qualified_module_imports_arm64_wasm32_x86_64() {
    let dir = unique_tmp_dir("mod_impl");
    let mod_a = dir.join("math_a.fl");
    let mod_b = dir.join("math_b.fl");
    let entry = dir.join("main.fl");

    std::fs::write(
        &mod_a,
        r#"
pub const SCALE: i64 = 10

pub enum Mode {
    Fast,
    Weighted(i64),
}

pub linear struct Counter {
    val: i64,
}

impl Counter {
    pub fn new(init: i64) -> Counter {
        Counter { val: init }
    }

    pub fn get(self) -> i64 {
        self.val
    }

    pub fn add(inout self, delta: i64) {
        self.val = self.val + delta
    }

    pub fn close(move self) -> i64 {
        let out = self.val * SCALE
        consume(move self)
        out
    }
}

pub fn compute(m: Mode) -> i64 {
    match m {
        Mode::Fast => SCALE,
        Mode::Weighted(w) => w * SCALE,
    }
}
"#,
    )
    .unwrap();

    // Colliding names in second module (`Counter`, `SCALE`, `Mode`, `compute`)
    std::fs::write(
        &mod_b,
        r#"
pub const SCALE: i64 = 100

pub enum Mode {
    Fast,
    Weighted(i64),
}

pub struct Counter {
    val: i64,
}

impl Counter {
    pub fn new(init: i64) -> Counter {
        Counter { val: init + 1 }
    }

    pub fn get(self) -> i64 {
        self.val
    }

    pub fn add(inout self, delta: i64) {
        self.val = self.val + delta * 2
    }
}

pub fn compute(m: Mode) -> i64 {
    match m {
        Mode::Fast => SCALE,
        Mode::Weighted(w) => w * SCALE,
    }
}
"#,
    )
    .unwrap();

    std::fs::write(
        &entry,
        r#"
use "./math_a.fl" as ma
use "./math_b.fl" as mb

test "inherent methods and qualified module imports" {
    let mut ca: ma::Counter = ma::Counter::new(3)
    ca.add(4)
    check ca.get() == 7
    let closed = ca.close()
    check closed == 70

    let mut cb: mb::Counter = mb::Counter::new(3)
    cb.add(5)
    check cb.get() == 14

    check ma::SCALE == 10
    check mb::SCALE == 100
    check ma::compute(ma::Mode::Fast) == 10
    check ma::compute(ma::Mode::Weighted(6)) == 60
    check mb::compute(mb::Mode::Fast) == 100
    check mb::compute(mb::Mode::Weighted(6)) == 600
}
"#,
    )
    .unwrap();

    // Run live on ARM64 via `flint test`
    let arm_out = Command::new(flint_bin())
        .args(["test", entry.to_str().unwrap(), "--target", "arm64"])
        .output()
        .expect("flint test arm64");
    assert!(
        arm_out.status.success(),
        "qualified modules ARM64 failed: {}",
        String::from_utf8_lossy(&arm_out.stderr)
    );

    // Run live on WASM32 via `flint test --target wasm32`
    let wasm_out = Command::new(flint_bin())
        .args(["test", entry.to_str().unwrap(), "--target", "wasm32"])
        .output()
        .expect("flint test wasm32");
    assert!(
        wasm_out.status.success(),
        "qualified modules WASM32 failed: {}",
        String::from_utf8_lossy(&wasm_out.stderr)
    );

    // Verify x86-64 Linux ELF64 build
    let x64_t = TargetConfig::x86_64(SimdWidth::W128);
    let (prog_x64, _, _) = load_program_with_options(&entry, None, x64_t, &[]).expect("load x64");
    let chk_x64 = check_for_target(&prog_x64, x64_t).expect("check x64");
    let ssa_x64 = lower_to_ssa_with_tests_for_target(&prog_x64, &chk_x64, 1, x64_t).expect("ssa x64");
    let art_x64 = compile_ssa_x86_64(&ssa_x64).expect("x64 codegen");
    assert_eq!(&art_x64.binary[0..4], b"\x7FELF");

    let _ = std::fs::remove_dir_all(&dir);

    // Negative 1: calling `inout self` method on immutable variable -> F220
    assert_check_error(
        "f220_inout_self_immut",
        r#"
struct Boxed { x: u64 }
impl Boxed {
    fn bump(inout self) { self.x = self.x + 1 }
}
fn bad() {
    let b = Boxed { x: 1 }
    b.bump()
}
"#,
        "F220",
    );

    // Negative 2: use after `move self` method call -> F220
    assert_check_error(
        "f220_use_after_move_self",
        r#"
linear struct Res { x: u64 }
impl Res {
    fn get(self) -> u64 { self.x }
    fn close(move self) { consume(move self) }
}
fn bad() -> u64 {
    let r = Res { x: 9 }
    r.close()
    r.get()
}
"#,
        "F220",
    );

    // Negative 3: calling method requiring `Alloc` from pure fn -> F210
    assert_check_error(
        "f210_method_effect",
        r#"
struct S { x: u64 }
impl S {
    fn alloc_work(self) -> u64 with { Alloc } {
        let mut b = BufU8::new()
        defer { b.free() }
        b.push(1)
        b.len
    }
}
fn pure_caller() -> u64 {
    let s = S { x: 0 }
    s.alloc_work()
}
"#,
        "F210",
    );
}

#[test]
fn embed_assets_and_cfg_compilation_arm64_wasm32_x86_64() {
    let dir = unique_tmp_dir("embed_cfg");
    let assets_dir = dir.join("assets");
    let sub_dir = dir.join("sub");
    std::fs::create_dir_all(&assets_dir).unwrap();
    std::fs::create_dir_all(&sub_dir).unwrap();

    // Binary asset with embedded NUL bytes
    let magic_bytes: &[u8] = &[0x00, 0xFF, 0x42, 0x00, 0x7F, 0x13];
    std::fs::write(assets_dir.join("magic.bin"), magic_bytes).unwrap();
    std::fs::write(assets_dir.join("greeting.txt"), "Hello from rodata!\n").unwrap();
    std::fs::write(assets_dir.join("bad_utf8.bin"), [0xFF, 0xFE, 0x80]).unwrap();

    // Submodule resolving relative to `sub/loader.fl` (`../assets/magic.bin`)
    std::fs::write(
        sub_dir.join("loader.fl"),
        r#"
pub fn embedded_magic() -> Slice<u8> {
    @embed_bytes("../assets/magic.bin")
}
"#,
    )
    .unwrap();

    let main_fl = dir.join("main.fl");
    std::fs::write(
        &main_fl,
        r#"
use "./sub/loader.fl" as sub

@cfg(arm64)
@cfg(macos)
fn platform_code() -> u64 { 101 }

@cfg(wasm32)
fn platform_code() -> u64 { 202 }

@cfg(x86_64)
@cfg(linux)
fn platform_code() -> u64 { 303 }

@cfg(feature_x)
fn feature_val() -> u64 { 999 }

@cfg(not(feature_x))
fn feature_val() -> u64 { 111 }

fn main() -> u64 {
    let b = sub::embedded_magic()
    let s = @embed_str("./assets/greeting.txt")
    platform_code() + feature_val() + b.len + s.len
}

test "embed bytes/str and cfg" {
    let b = sub::embedded_magic()
    check b.len == 6
    if b.len >= 6 {
        let i0: usize = 0
        let i1: usize = 1
        let i2: usize = 2
        let i3: usize = 3
        let i4: usize = 4
        let i5: usize = 5
        check b[i0] == 0x00
        check b[i1] == 0xFF
        check b[i2] == 0x42
        check b[i3] == 0x00
        check b[i4] == 0x7F
        check b[i5] == 0x13
    }

    let g = @embed_str("./assets/greeting.txt")
    check g.len == 19
    if g.len >= 5 {
        let i0: usize = 0
        let i4: usize = 4
        check g[i0] == b'H'
        check g[i4] == b'o'
    }

    @cfg(arm64)
    fn expect_plat() -> u64 { 101 }
    check platform_code() > 0
}
"#,
    )
    .unwrap();

    // Wait: remove nested fn inside test (Flint fns are top-level); write clean test file!
    std::fs::write(
        &main_fl,
        r#"
use "./sub/loader.fl" as sub

@cfg(arm64)
@cfg(macos)
fn platform_code() -> u64 { 101 }

@cfg(wasm32)
fn platform_code() -> u64 { 202 }

@cfg(x86_64)
@cfg(linux)
fn platform_code() -> u64 { 303 }

@cfg(feature_x)
fn feature_val() -> u64 { 999 }

@cfg(not(feature_x))
fn feature_val() -> u64 { 111 }

@cfg(arm64)
fn expected_plat() -> u64 { 101 }

@cfg(wasm32)
fn expected_plat() -> u64 { 202 }

@cfg(x86_64)
fn expected_plat() -> u64 { 303 }

@cfg(feature_x)
fn expected_feat() -> u64 { 999 }

@cfg(not(feature_x))
fn expected_feat() -> u64 { 111 }

fn main() -> u64 {
    let b = sub::embedded_magic()
    let s = @embed_str("./assets/greeting.txt")
    platform_code() + feature_val() + b.len + s.len
}

test "embed bytes/str and cfg" {
    let b = sub::embedded_magic()
    check b.len == 6
    if b.len >= 6 {
        let i0: usize = 0
        let i1: usize = 1
        let i2: usize = 2
        let i3: usize = 3
        let i4: usize = 4
        let i5: usize = 5
        check b[i0] == 0x00
        check b[i1] == 0xFF
        check b[i2] == 0x42
        check b[i3] == 0x00
        check b[i4] == 0x7F
        check b[i5] == 0x13
    }

    let g = @embed_str("./assets/greeting.txt")
    check g.len == 19
    if g.len >= 5 {
        let i0: usize = 0
        let i4: usize = 4
        check g[i0] == b'H'
        check g[i4] == b'o'
    }

    check platform_code() == expected_plat()
    check feature_val() == expected_feat()
}
"#,
    )
    .unwrap();

    // 1. ARM64 test without and with `--cfg feature_x`
    for extra in [&[][..], &["--cfg", "feature_x"][..]] {
        let mut cmd = Command::new(flint_bin());
        cmd.args(["test", main_fl.to_str().unwrap(), "--target", "arm64"]);
        cmd.args(extra);
        let out = cmd.output().expect("flint test arm64");
        assert!(
            out.status.success(),
            "embed+cfg ARM64 ({extra:?}) failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // 2. WASM32 test without and with `--cfg feature_x`
    for extra in [&[][..], &["--cfg", "feature_x"][..]] {
        let mut cmd = Command::new(flint_bin());
        cmd.args(["test", main_fl.to_str().unwrap(), "--target", "wasm32"]);
        cmd.args(extra);
        let out = cmd.output().expect("flint test wasm32");
        assert!(
            out.status.success(),
            "embed+cfg WASM32 ({extra:?}) failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // 3. Build Linux x86-64 ELF with `--cfg feature_x` and verify embedded bytes live in binary `.rodata`
    let elf_out = dir.join("embed_x64.elf");
    let x64_cmd = Command::new(flint_bin())
        .args([
            "build",
            main_fl.to_str().unwrap(),
            "--target",
            "x86_64-linux",
            "--cfg",
            "feature_x",
            "-o",
            elf_out.to_str().unwrap(),
        ])
        .output()
        .expect("flint build x86_64-linux");
    assert!(
        x64_cmd.status.success(),
        "embed+cfg x86_64 build failed: {}",
        String::from_utf8_lossy(&x64_cmd.stderr)
    );
    let elf_bytes = std::fs::read(&elf_out).unwrap();
    assert_eq!(&elf_bytes[0..4], b"\x7FELF");
    assert!(
        elf_bytes.windows(magic_bytes.len()).any(|w| w == magic_bytes),
        "embedded magic bytes not found in x86-64 ELF .rodata"
    );
    assert!(
        elf_bytes
            .windows(b"Hello from rodata!\n".len())
            .any(|w| w == b"Hello from rodata!\n"),
        "embedded greeting string not found in x86-64 ELF .rodata"
    );

    // 4. Negative: `@embed_str` on non-UTF8 binary file fails with F102
    let bad_utf8_fl = dir.join("bad_utf8.fl");
    std::fs::write(
        &bad_utf8_fl,
        r#"
fn main() -> u64 {
    let s = @embed_str("./assets/bad_utf8.bin")
    s.len
}
"#,
    )
    .unwrap();
    let bad_res = load_program_with_options(&bad_utf8_fl, None, TargetConfig::arm64(), &[]);
    match bad_res {
        Err(d) => assert_eq!(d.code, "F102", "expected F102, got {d:?}"),
        Ok(_) => panic!("expected invalid UTF-8 @embed_str to fail"),
    }

    // 5. Negative: `@embed_bytes` on missing file fails with F102
    let missing_fl = dir.join("missing.fl");
    std::fs::write(
        &missing_fl,
        r#"
fn main() -> u64 {
    let s = @embed_bytes("./assets/does_not_exist.bin")
    s.len
}
"#,
    )
    .unwrap();
    let miss_res = load_program_with_options(&missing_fl, None, TargetConfig::arm64(), &[]);
    match miss_res {
        Err(d) => assert_eq!(d.code, "F102", "expected F102, got {d:?}"),
        Ok(_) => panic!("expected missing @embed_bytes to fail"),
    }

    let _ = std::fs::remove_dir_all(&dir);
}
