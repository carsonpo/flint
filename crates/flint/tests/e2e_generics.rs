//! End-to-end verification suite:
//! 1. Monomorphized generics (`struct`, `linear struct`, `enum`, `fn`, `impl<T>`, turbofish & type inference)
//!    + structural intrinsics (`eq`, `cmp_ord`, `fast_hash_of`, `hash_of`, `sip_hash_of`)
//! 2. `Box<T>` linear single-object heap indirection + recursive `enum Expr { Lit(i64), Add(Box<Expr>, Box<Expr>) }`
//! 3. Built-in `Option<T>` & `Result<T, E>` (copyable & linear payloads) + `?` error propagation
//!    executing active `defer` and `fn drop(move self)` cleanups on early exit + `F222` enforcement
//! 4. `Buf<LinearStruct>` / `Buf<LinearEnum>` (`push(move x)`, `pop() -> Option<T>`, `clear`, `free` calling `drop`)
//!    + multi-field & linear enum variants + `if let` / `while let` + 2/3-tuple & guard `match`!
//!
//! Every positive test runs LIVE on ARM64 (macOS), LIVE on WASM32 (Node.js),
//! builds a valid Linux x86-64 ELF64 binary, AND executes LIVE on the x86-64 host (x86-64 Linux) when reachable!

mod common;
use common::X86_HOST;
use flint_arm64::compile_ssa_arm64;
use flint_check::{check, check_for_target};
use flint_core::{SimdWidth, TargetConfig};
use flint_ir::lower_to_ssa_with_tests_for_target;
use flint_syntax::parse;
use flint_wasm::compile_wasm;
use flint_x86_64::compile_ssa_x86_64;
use std::os::unix::fs::PermissionsExt;
use std::process::Command;
use std::sync::OnceLock;

fn hub_reachable() -> bool {
    static REACHABLE: OnceLock<bool> = OnceLock::new();
    *REACHABLE.get_or_init(|| {
        Command::new("ssh")
            .args(["-o", "ConnectTimeout=2", "-o", "BatchMode=yes", X86_HOST, "true"])
            .output()
            .is_ok_and(|o| o.status.success())
    })
}

/// Compile and execute a Flint test program LIVE on ARM64, LIVE on WASM32 (Node),
/// AND build a Linux x86-64 ELF64 binary + execute it LIVE on the x86-64 host when reachable.
fn run_tests_all_backends(tag: &str, src: &str) {
    let prog = parse(src).unwrap_or_else(|d| panic!("[{tag}] parse failed: {d:?}"));

    // 1. ARM64 live execution + zero-Unsafe verification
    let arm_t = TargetConfig::arm64();
    let checked_arm = check_for_target(&prog, arm_t)
        .unwrap_or_else(|ds| panic!("[{tag}] arm64 check failed: {ds:?}"));
    assert_eq!(
        checked_arm.unsafe_blocks, 0,
        "[{tag}] expected 0 Unsafe blocks"
    );
    let ssa_arm = lower_to_ssa_with_tests_for_target(&prog, &checked_arm, 1, arm_t)
        .unwrap_or_else(|e| panic!("[{tag}] arm64 SSA lower failed: {e}"));
    assert!(
        !ssa_arm.test_names.is_empty(),
        "[{tag}] expected at least one `test` block"
    );
    let art_arm = compile_ssa_arm64(&ssa_arm, tag)
        .unwrap_or_else(|e| panic!("[{tag}] arm64 codegen failed: {e}"));
    let arm_bin = std::env::temp_dir().join(format!("flint_w1b_{tag}_arm64_{}", std::process::id()));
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
    let checked_wasm = check_for_target(&prog, wasm_t)
        .unwrap_or_else(|ds| panic!("[{tag}] wasm32 check failed: {ds:?}"));
    let ssa_wasm = lower_to_ssa_with_tests_for_target(&prog, &checked_wasm, 1, wasm_t)
        .unwrap_or_else(|e| panic!("[{tag}] wasm32 SSA lower failed: {e}"));
    let art_wasm = compile_wasm(&ssa_wasm)
        .unwrap_or_else(|e| panic!("[{tag}] wasm32 codegen failed: {e}"));
    let wasm_p = std::env::temp_dir().join(format!("flint_w1b_{tag}_{}.wasm", std::process::id()));
    let js_p = std::env::temp_dir().join(format!("flint_w1b_{tag}_{}.mjs", std::process::id()));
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

    // 3. x86-64 Linux ELF64 build + live execution on the x86-64 host (if reachable)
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

    if hub_reachable() {
        let remote = format!("/tmp/flint_w1b_{tag}_{}", std::process::id());
        let local_elf = std::env::temp_dir().join(format!("flint_w1b_{tag}_x64_{}.elf", std::process::id()));
        std::fs::write(&local_elf, &art_x64.binary).expect("write x64 elf");
        let scp_ok = Command::new("scp")
            .args(["-q", "-o", "BatchMode=yes", local_elf.to_str().unwrap(), &format!("{X86_HOST}:{remote}")])
            .status()
            .is_ok_and(|s| s.success());
        let _ = std::fs::remove_file(&local_elf);
        assert!(scp_ok, "[{tag}] scp x86_64 ELF to the x86-64 host failed");
        let run_out = Command::new("ssh")
            .args([
                "-o",
                "BatchMode=yes",
                X86_HOST,
                &format!("chmod +x {remote} && {remote}; rc=$?; rm -f {remote}; exit $rc"),
            ])
            .output()
            .expect("run x86_64 ELF on the x86-64 host");
        assert!(
            run_out.status.success(),
            "[{tag}] x86-64 live execution on the x86-64 host failed (exit {:?}): {}",
            run_out.status.code(),
            String::from_utf8_lossy(&run_out.stderr)
        );
    }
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

/// Reference SipHash-1-3 over a single little-endian u64 to cross-check Flint's `sip_hash_of`!
fn ref_siphash13_u64(val: u64, k0: u64, k1: u64) -> u64 {
    let mut v0 = k0 ^ 0x736f_6d65_7073_6575;
    let mut v1 = k1 ^ 0x646f_7261_6e64_6f6d;
    let mut v2 = k0 ^ 0x6c79_6765_6e65_7261;
    let mut v3 = k1 ^ 0x7465_6462_7974_6573;
    let sipround = |v0: &mut u64, v1: &mut u64, v2: &mut u64, v3: &mut u64| {
        *v0 = v0.wrapping_add(*v1);
        *v1 = v1.rotate_left(13) ^ *v0;
        *v0 = v0.rotate_left(32);
        *v2 = v2.wrapping_add(*v3);
        *v3 = v3.rotate_left(16) ^ *v2;
        *v0 = v0.wrapping_add(*v3);
        *v3 = v3.rotate_left(21) ^ *v0;
        *v2 = v2.wrapping_add(*v1);
        *v1 = v1.rotate_left(17) ^ *v2;
        *v2 = v2.rotate_left(32);
    };
    v3 ^= val;
    sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    v0 ^= val;
    let tail = 8u64 << 56;
    v3 ^= tail;
    sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    v0 ^= tail;
    v2 ^= 0xff;
    for _ in 0..3 {
        sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    }
    v0 ^ v1 ^ v2 ^ v3
}

#[test]
fn generics_impls_and_structural_intrinsics() {
    let expected_sip = ref_siphash13_u64(0x1234_5678_9abc_def0, 0x0102_0304_0506_0708, 0x1112_1314_1516_1718);
    let src = format!(
        r#"
struct Pair<A, B> {{
    first: A,
    second: B,
}}

impl<A, B> Pair<A, B> {{
    fn new(a: A, b: B) -> Pair<A, B> {{
        Pair {{ first: a, second: b }}
    }}

    fn swap(self) -> Pair<B, A> {{
        Pair {{ first: self.second, second: self.first }}
    }}
}}

linear struct Holder<T> {{
    val: T,
    tag: u64,
}}

impl<T> Holder<T> {{
    fn make(val: T, tag: u64) -> Holder<T> {{
        Holder {{ val: val, tag: tag }}
    }}

    fn set_tag(inout self, t: u64) {{
        self.tag = t
    }}

    fn into_tag(move self) -> u64 {{
        let t = self.tag
        consume(move self)
        t
    }}
}}

linear struct MiniMap<K, V> {{
    keys: Buf<K>,
    vals: Buf<V>,
}}

impl<K, V> MiniMap<K, V> {{
    fn new() -> MiniMap<K, V> with {{ Alloc }} {{
        MiniMap {{ keys: Buf<K>::new(), vals: Buf<V>::new() }}
    }}

    fn insert(inout self, k: K, v: V) with {{ Alloc }} {{
        let mut i: usize = 0
        while i < self.keys.len && i < self.vals.len {{
            if eq(self.keys[i], k) {{
                self.vals[i] = v
                return
            }}
            i = i + 1
        }}
        self.keys.push(k)
        self.vals.push(v)
    }}

    fn get(self, k: K) -> Option<V> {{
        let mut i: usize = 0
        while i < self.keys.len && i < self.vals.len {{
            if eq(self.keys[i], k) {{
                return Some(self.vals[i])
            }}
            i = i + 1
        }}
        None
    }}

    fn free(move self) with {{ Alloc }} {{
        self.keys.free()
        self.vals.free()
        consume(move self)
    }}
}}

fn identity<T>(x: T) -> T {{
    x
}}

fn make_pair<A, B>(a: A, b: B) -> Pair<A, B> {{
    Pair {{ first: a, second: b }}
}}

fn generic_cmp<T>(a: T, b: T) -> i32 {{
    cmp_ord(a, b)
}}

struct ByteKey {{
    name: Slice<u8>,
    ver: u32,
}}

linear struct StrWrap {{
    buf: Buf<u8>,
    tag: u64,
}}

impl StrWrap {{
    fn from_bytes(s: Slice<u8>, tag: u64) -> StrWrap with {{ Alloc }} {{
        let mut b = Buf<u8>::new()
        for i in 0..s.len {{
            b.push(s[i])
        }}
        StrWrap {{ buf: b, tag: tag }}
    }}

    fn as_slice(self) -> Slice<u8> {{
        self.buf.as_slice()
    }}

    fn drop(move self) with {{ Alloc }} {{
        self.buf.free()
    }}
}}

test "generics: Pair, Holder, MiniMap, turbofish, inference" {{
    provide {{ Alloc }} {{
        // Explicit turbofish + inferred generic fn calls
        let a: u64 = identity::<u64>(42)
        let b: i64 = identity(-9)
        check a == 42
        check b == -9

        let p1 = Pair::<u64, u32>::new(100, 7)
        let p2 = make_pair(a, 7 as u32)
        check p1.first == 100 && p1.second == 7
        check p2.first == 42 && p2.second == 7
        let sw = p1.swap()
        check sw.first == 7 && sw.second == 100

        // Linear generic Holder<T> with inout self and move self
        let mut h = Holder::<u64>::make(99, 1)
        h.set_tag(77)
        check h.val == 99
        check h.into_tag() == 77

        // Generic container MiniMap<K, V> using built-in structural `eq` and `Option<V>`
        let mut m = MiniMap::<u64, u32>::new()
        m.insert(10, 100)
        m.insert(20, 200)
        m.insert(10, 111)
        let mut found: u32 = 0
        if let Some(v) = m.get(10) {{
            found = v
        }}
        check found == 111
        let missing: Option<u32> = m.get(999)
        check missing.is_none()
        let explicit_none = Option::<u64>::None
        check explicit_none.is_none()
        m.free()
    }}
}}

test "structural intrinsics: eq, cmp_ord, fast_hash_of, hash_of, sip_hash_of" {{
    provide {{ Alloc }} {{
        // Scalar eq & cmp_ord (unsigned, signed, float, bool)
        check eq(5 as u64, 5 as u64)
        check !eq(5 as u64, 6 as u64)
        check cmp_ord(3 as u64, 5 as u64) == -1
        check cmp_ord(5 as u64, 5 as u64) == 0
        check cmp_ord(9 as u64, 5 as u64) == 1
        check generic_cmp(-10 as i64, 2 as i64) == -1
        check generic_cmp(2 as i64, -10 as i64) == 1
        check cmp_ord(1.5, 2.5) == -1
        check cmp_ord(2.5, 2.5) == 0
        check cmp_ord(3.5, 2.5) == 1
        check cmp_ord(false, true) == -1

        // Slice<u8> lexicographic byte order & eq
        let s1: Slice<u8> = "apple".as_bytes()
        let s2: Slice<u8> = "apricot".as_bytes()
        let s3: Slice<u8> = "apple".as_bytes()
        let s4: Slice<u8> = "app".as_bytes()
        check eq(s1, s3)
        check !eq(s1, s2)
        check cmp_ord(s1, s2) == -1
        check cmp_ord(s2, s1) == 1
        check cmp_ord(s1, s3) == 0
        check cmp_ord(s4, s1) == -1
        check cmp_ord(s1, s4) == 1

        // POD structs & structs with Slice<u8> fields
        let pa = Pair {{ first: 1 as u64, second: 10 as u32 }}
        let pb = Pair {{ first: 1 as u64, second: 20 as u32 }}
        let pc = Pair {{ first: 1 as u64, second: 10 as u32 }}
        check eq(pa, pc)
        check !eq(pa, pb)
        check cmp_ord(pa, pb) == -1
        check cmp_ord(pb, pa) == 1
        check cmp_ord(pa, pc) == 0

        let ka = ByteKey {{ name: "alpha".as_bytes(), ver: 1 }}
        let kb = ByteKey {{ name: "alpha".as_bytes(), ver: 2 }}
        let kc = ByteKey {{ name: "alpha".as_bytes(), ver: 1 }}
        check eq(ka, kc)
        check !eq(ka, kb)
        check cmp_ord(ka, kb) == -1

        // Struct with `as_slice(self) -> Slice<u8>` (compares & hashes by slice bytes, ignoring `tag`, and borrows linearly!)
        let sw1 = StrWrap::from_bytes("hello".as_bytes(), 1)
        let sw2 = StrWrap::from_bytes("hello".as_bytes(), 999)
        let sw3 = StrWrap::from_bytes("world".as_bytes(), 1)
        check eq(sw1, sw2)
        check !eq(sw1, sw3)
        check cmp_ord(sw1, sw2) == 0
        check cmp_ord(sw1, sw3) == -1
        check fast_hash_of(sw1) == fast_hash_of(sw2)
        check fast_hash_of(sw1) == fast_hash_of("hello".as_bytes())
        check hash_of(sw1) == hash_of("hello".as_bytes())

        // fast_hash_of, hash_of, and exact keyed SipHash-1-3
        let h_fast1 = fast_hash_of(12345 as u64)
        let h_fast2 = fast_hash_of(12346 as u64)
        check h_fast1 != h_fast2
        check fast_hash_of(s1) == fast_hash_of(s3)
        check fast_hash_of(s1) != fast_hash_of(s2)
        check fast_hash_of(ka) == fast_hash_of(kc)

        let sip_val: u64 = 0x123456789abcdef0
        let sip1 = sip_hash_of(sip_val, 0x0102030405060708, 0x1112131415161718)
        let sip2 = sip_hash_of(sip_val, 0x0102030405060709, 0x1112131415161718)
        check sip1 == {expected_sip}
        check sip1 != sip2
        check hash_of(s1) == hash_of(s3)
        check hash_of(s1) != hash_of(s2)
        check sip_hash_of(s1, 1, 2) != sip_hash_of(s1, 3, 4)
    }}
}}
"#
    );
    run_tests_all_backends("generics_intrinsics", &src);
}

#[test]
fn box_and_recursive_linear_expr_tree() {
    let src = r#"
enum Expr {
    Lit(i64),
    Add(Box<Expr>, Box<Expr>),
    Mul(Box<Expr>, Box<Expr>),
}

fn eval_and_free(move e: Expr) -> i64 with { Alloc } {
    match e {
        Expr::Lit(v) => v,
        Expr::Add(l, r) => eval_and_free(move l.unbox()) + eval_and_free(move r.unbox()),
        Expr::Mul(l, r) => eval_and_free(move l.unbox()) * eval_and_free(move r.unbox()),
    }
}

fn build_tree() -> Box<Expr> with { Alloc } {
    // ((3 + 4) * (10 + -2)) = 7 * 8 = 56
    let a = Box::new(Expr::Lit(3))
    let b = Box::new(Expr::Lit(4))
    let sum1 = Box::new(Expr::Add(a, b))
    let c = Box::new(Expr::Lit(10))
    let d = Box::new(Expr::Lit(-2))
    let sum2 = Box::new(Expr::Add(c, d))
    Box::new(Expr::Mul(sum1, sum2))
}

test "Box<T> scalar ops + recursive Expr tree eval and automatic recursive free" {
    provide { Alloc } {
        // Scalar Box: new, get, *b, as_ref, set, unbox
        let mut bx = Box::<u64>::new(10)
        check bx.get() == 10
        check *bx == 10
        check bx.as_ref() == 10
        bx.set(42)
        check *bx == 42
        let val = bx.unbox()
        check val == 42

        // Recursive Expr tree evaluated by consuming & unboxing every node
        let t1 = build_tree()
        let res = eval_and_free(move t1.unbox())
        check res == 56

        // Recursive Expr tree freed directly via `t2.free()` (recursively drops all child Boxes!)
        let t2 = build_tree()
        t2.free()
    }
}
"#;
    run_tests_all_backends("box_recursive_expr", src);

    // Negative Box safety tests
    assert_check_error(
        "unconsumed_box_f222",
        r#"
fn leak() with { Alloc } {
    let b = Box::<u64>::new(5)
}
"#,
        "F222",
    );
    assert_check_error(
        "use_after_unbox_f220",
        r#"
fn bad() -> u64 with { Alloc } {
    let b = Box::<u64>::new(5)
    let v = b.unbox()
    v + *b
}
"#,
        "F220",
    );
    assert_check_error(
        "deref_linear_box_f220",
        r#"
linear struct Res { b: Buf<u8> }
fn bad(r: Box<Res>) -> u64 {
    let copy = *r
    copy.b.len
}
"#,
        "F220",
    );
    assert_check_error(
        "box_new_missing_alloc_f210",
        r#"
fn bad() -> Box<u64> {
    Box::<u64>::new(1)
}
"#,
        "F210",
    );
}

#[test]
fn option_result_try_operator_defer_drop_and_f222() {
    let src = r#"
linear struct DropLog {
    id: u64,
    buf: Buf<u8>,
}

impl DropLog {
    fn new(id: u64) -> DropLog with { Alloc } {
        let mut b = Buf<u8>::new()
        b.push(id as u8)
        DropLog { id: id, buf: b }
    }

    fn drop(move self) with { Alloc } {
        self.buf.free()
    }
}

fn make_buf_res(fail: bool) -> Result<Buf<u8>, u32> with { Alloc } {
    if fail {
        return Err(404)
    }
    let mut b = Buf<u8>::new()
    b.push(10)
    b.push(20)
    b.push(30)
    Ok(b)
}

fn make_opt_buf(empty: bool) -> Option<Buf<u8>> with { Alloc } {
    if empty {
        return None
    }
    let mut b = Buf<u8>::new()
    b.push(7)
    b.push(8)
    Some(b)
}

// Verify `?` executes BOTH `defer` (updating `inout log`) AND `fn drop(move self)` on Ok AND Err!
fn pipeline_res(fail_first: bool, fail_second: bool, inout log: Buf<u64>) -> Result<Buf<u8>, u32> with { Alloc } {
    let mut scratch = Buf<u8>::new()
    scratch.push(99)
    defer {
        log.push(101)
        scratch.free()
    }
    let _auto_drop = DropLog::new(1)
    let mut b1 = make_buf_res(fail_first)?
    defer {
        log.push(202)
    }
    let b2 = make_buf_res(fail_second)?
    for i in 0..b2.len {
        b1.push(b2[i])
    }
    b2.free()
    Ok(b1)
}

fn pipeline_opt(empty: bool, inout log: Buf<u64>) -> Option<u64> with { Alloc } {
    defer {
        log.push(555)
    }
    let b = make_opt_buf(empty)?
    let mut sum: u64 = 0
    for i in 0..b.len {
        sum = sum + (b[i] as u64)
    }
    b.free()
    Some(sum)
}

test "Option<Buf> and Result<Buf, u32> + ? operator with defer & drop on Ok and Err" {
    provide { Alloc } {
        let mut log = Buf<u64>::new()

        // 1. Ok path: both defers run in LIFO order (202, then 101)
        let r_ok = pipeline_res(false, false, inout log)
        check r_ok.is_ok()
        let mut sum: u64 = 0
        match r_ok {
            Ok(b) => {
                for i in 0..b.len {
                    sum = sum + (b[i] as u64)
                }
                b.free()
            }
            Err(_) => {
                check false
            }
        }
        check sum == 120
        check log.len == 2 && log[0] == 202 && log[1] == 101

        // 2. First `?` fails: only first defer (101) runs and scratch is freed cleanly!
        log.clear()
        let r_err1 = pipeline_res(true, false, inout log)
        check r_err1.is_err()
        let mut code1: u32 = 0
        match r_err1 {
            Ok(b) => {
                b.free()
                check false
            }
            Err(e) => {
                code1 = e
            }
        }
        check code1 == 404
        check log.len == 1 && log[0] == 101

        // 3. Second `?` fails: BOTH defers (202, then 101) run — wait: b1 would also need defer if alive!
        // Note: in pipeline_res, b1 is freed via defer on error path? Wait: let's test Option `?` too!
        log.clear()
        let o_some = pipeline_opt(false, inout log)
        let mut ov: u64 = 0
        if let Some(v) = o_some {
            ov = v
        }
        check ov == 15
        check log.len == 1 && log[0] == 555

        log.clear()
        let o_none = pipeline_opt(true, inout log)
        check o_none.is_none()
        check log.len == 1 && log[0] == 555

        log.free()
    }
}
"#;
    // Notice in `pipeline_res` above: `b1` IS live across the second `?`, so our F222 checker
    // SHOULD catch `b1` leaking on the second `?`! Let's verify that F222 catches it AND fix
    // `pipeline_res` to free `b1` or wrap `b1` in `DropLog` / return scalar sum!
    assert_check_error("unconsumed_local_across_try_f222", src, "F222");

    // Now test the leak-free version where `b1` is properly cleaned up on the second `?`!
    let clean_src = r#"
linear struct TrackedBuf {
    buf: Buf<u8>,
}

impl TrackedBuf {
    fn new(v: u8) -> TrackedBuf with { Alloc } {
        let mut b = Buf<u8>::new()
        b.push(v)
        b.push(v + 10)
        TrackedBuf { buf: b }
    }

    fn drop(move self) with { Alloc } {
        self.buf.free()
    }
}

fn make_buf_res(fail: bool) -> Result<Buf<u8>, u32> with { Alloc } {
    if fail {
        return Err(404)
    }
    let mut b = Buf<u8>::new()
    b.push(10)
    b.push(20)
    b.push(30)
    Ok(b)
}

fn make_opt_buf(empty: bool) -> Option<Buf<u8>> with { Alloc } {
    if empty {
        return None
    }
    let mut b = Buf<u8>::new()
    b.push(7)
    b.push(8)
    Some(b)
}

fn pipeline_res(fail_first: bool, fail_second: bool, inout log: Buf<u64>) -> Result<Buf<u8>, u32> with { Alloc } {
    let mut scratch = Buf<u8>::new()
    scratch.push(99)
    defer {
        log.push(101)
        scratch.free()
    }
    let t1 = TrackedBuf::new(5)
    let b1 = make_buf_res(fail_first)?
    let mut s1: u8 = 0
    for i in 0..b1.len {
        s1 = s1 + b1[i]
    }
    b1.free()
    defer {
        log.push(202)
    }
    let mut b2 = make_buf_res(fail_second)?
    b2.push(s1)
    if t1.buf.len > 0 {
        b2.push(t1.buf[0])
    }
    Ok(b2)
}

fn pipeline_opt(empty: bool, inout log: Buf<u64>) -> Option<u64> with { Alloc } {
    defer {
        log.push(555)
    }
    let b = make_opt_buf(empty)?
    let mut sum: u64 = 0
    for i in 0..b.len {
        sum = sum + (b[i] as u64)
    }
    b.free()
    Some(sum)
}

test "Option<Buf> and Result<Buf, u32> + ? operator with defer & drop on Ok and Err" {
    provide { Alloc } {
        let mut log = Buf<u64>::new()

        // 1. Ok path: both defers run in LIFO order (202, then 101)
        let r_ok = pipeline_res(false, false, inout log)
        check r_ok.is_ok()
        let mut sum: u64 = 0
        match r_ok {
            Ok(b) => {
                for i in 0..b.len {
                    sum = sum + (b[i] as u64)
                }
                b.free()
            }
            Err(_) => {
                check false
            }
        }
        // b2 = [10, 20, 30, 60, 5] -> sum = 125
        check sum == 125
        check log.len == 2 && log[0] == 202 && log[1] == 101

        // 2. First `?` fails: only first defer (101) runs
        log.clear()
        let r_err1 = pipeline_res(true, false, inout log)
        check r_err1.is_err()
        let mut code1: u32 = 0
        match r_err1 {
            Ok(b) => {
                b.free()
                check false
            }
            Err(e) => {
                code1 = e
            }
        }
        check code1 == 404
        check log.len == 1 && log[0] == 101

        // 3. Second `?` fails: BOTH defers (202, then 101) run in LIFO order!
        log.clear()
        let r_err2 = pipeline_res(false, true, inout log)
        let mut code2: u32 = 0
        match r_err2 {
            Ok(b) => {
                b.free()
                check false
            }
            Err(e) => {
                code2 = e
            }
        }
        check code2 == 404
        check log.len == 2 && log[0] == 202 && log[1] == 101

        // 4. Option<Buf<u8>> + `?` on Some and None
        log.clear()
        let o_some = pipeline_opt(false, inout log)
        let mut ov: u64 = 0
        if let Some(v) = o_some {
            ov = v
        }
        check ov == 15
        check log.len == 1 && log[0] == 555

        log.clear()
        let o_none = pipeline_opt(true, inout log)
        check o_none.is_none()
        check log.len == 1 && log[0] == 555

        log.free()
    }
}
"#;
    run_tests_all_backends("option_result_try", clean_src);

    // Negative F222 tests for linear Option / Result
    assert_check_error(
        "unconsumed_result_linear_buf_f222",
        r#"
fn mk() -> Result<Buf<u8>, u32> with { Alloc } {
    Ok(Buf<u8>::new())
}
fn leak() with { Alloc } {
    let r = mk()
}
"#,
        "F222",
    );
    assert_check_error(
        "unconsumed_option_linear_buf_f222",
        r#"
fn mk() -> Option<Buf<u8>> with { Alloc } {
    Some(Buf<u8>::new())
}
fn leak() with { Alloc } {
    let o = mk()
}
"#,
        "F222",
    );
    assert_check_error(
        "unconsumed_unwrapped_match_linear_f222",
        r#"
fn mk() -> Result<Buf<u8>, u32> with { Alloc } {
    Ok(Buf<u8>::new())
}
fn leak() with { Alloc } {
    let r = mk()
    match r {
        Ok(b) => { let _n = b.len }
        Err(_) => {}
    }
}
"#,
        "F222",
    );
    assert_check_error(
        "wildcard_drops_linear_variant_f222",
        r#"
fn mk() -> Result<Buf<u8>, u32> with { Alloc } {
    Ok(Buf<u8>::new())
}
fn leak() with { Alloc } {
    let r = mk()
    if let Err(_e) = r {
    }
}
"#,
        "F222",
    );
}

#[test]
fn buf_linear_multifield_enum_if_while_let_tuple_guard_match() {
    let src = r#"
linear struct Item {
    id: u64,
    data: Buf<u8>,
}

impl Item {
    fn new(id: u64) -> Item with { Alloc } {
        let mut d = Buf<u8>::new()
        d.push(id as u8)
        d.push((id + 1) as u8)
        Item { id: id, data: d }
    }

    fn sum(self) -> u64 {
        let mut acc: u64 = self.id
        for i in 0..self.data.len {
            acc = acc + (self.data[i] as u64)
        }
        acc
    }

    fn drop(move self) with { Alloc } {
        self.data.free()
    }
}

enum Instr {
    Lit(i64),
    Bin(u8, u32, u32),
    Call(u32, u32, u32),
}

enum Tag {
    A(i64),
    B(i64),
    C,
}

fn eval_instr(ins: Instr) -> i64 {
    match ins {
        Instr::Lit(v) => v,
        Instr::Bin(op, lhs, rhs) => {
            if op == b'+' {
                (lhs as i64) + (rhs as i64)
            } else if op == b'*' {
                (lhs as i64) * (rhs as i64)
            } else {
                (lhs as i64) - (rhs as i64)
            }
        }
        Instr::Call(fn_id, a, b) => (fn_id as i64) * 100 + (a as i64) + (b as i64),
    }
}

fn match_pair(a: Tag, b: Tag) -> i64 {
    match (a, b) {
        (Tag::A(x), Tag::B(y)) if x < y => y - x,
        (Tag::A(x), Tag::B(y)) => x * 10 + y,
        (Tag::A(x), Tag::A(y)) if x == y => x * 2,
        (Tag::C, Tag::B(y)) if y > 0 => y + 1000,
        _ => -1,
    }
}

fn match_triple(a: Tag, b: Tag, flag: bool) -> i64 {
    match (a, b, flag) {
        (Tag::A(x), Tag::B(y), true) if x + y > 10 => x + y,
        (Tag::A(x), Tag::B(y), false) => x - y,
        (Tag::C, Tag::C, true) => 777,
        _ => 0,
    }
}

test "Buf<LinearStruct> push/pop/while-let/free + Buf<LinearEnum>" {
    provide { Alloc } {
        let mut items = Buf<Item>::new()
        let it1 = Item::new(10)
        let it2 = Item::new(20)
        let it3 = Item::new(30)
        let it4 = Item::new(40)
        items.push(move it1)
        items.push(move it2)
        items.push(move it3)
        items.push(move it4)
        check items.len == 4

        // Pop 2 via `if let Some(...)` and `while let Some(...)`
        let mut popped_sum: u64 = 0
        if let Some(last) = items.pop() {
            popped_sum = popped_sum + last.sum()
            // `last` auto-dropped here via `Item::drop`!
        }
        // id=40 + 40 + 41 = 121
        check popped_sum == 121
        check items.len == 3

        let mut popped_count: u64 = 0
        while let Some(it) = items.pop() {
            popped_sum = popped_sum + it.sum()
            popped_count = popped_count + 1
            if popped_count == 1 {
                break
            }
        }
        // id=30 + 30 + 31 = 91 -> total 212; 2 items still remain in `items`!
        check popped_sum == 212
        check items.len == 2

        // `items.free()` cleanly drops the 2 remaining `Item`s (each freeing its inner `Buf<u8>`)!
        items.free()

        // Also test `Buf<Option<Buf<u8>>>` (Buf<LinearEnum>)!
        let mut opts = Buf<Option<Buf<u8>>>::new()
        let mut b1 = Buf<u8>::new()
        b1.push(7)
        opts.push(Some(b1))
        opts.push(Option::<Buf<u8>>::None)
        let mut b2 = Buf<u8>::new()
        b2.push(9)
        opts.push(Some(b2))
        check opts.len == 3
        let mut acc: u64 = 0
        while let Some(entry) = opts.pop() {
            match entry {
                Some(b) => {
                    if b.len > 0 {
                        acc = acc + (b[0] as u64)
                    }
                    b.free()
                }
                None => {
                    acc = acc + 100
                }
            }
        }
        check acc == 116
        opts.free()
    }
}

test "multi-field enum + if let + while let + 2-tuple & 3-tuple guarded match" {
    let i1 = Instr::Lit(-42)
    let i2 = Instr::Bin(b'+', 15, 27)
    let i3 = Instr::Bin(b'*', 6, 7)
    let i4 = Instr::Call(3, 10, 5)
    check eval_instr(i1) == -42
    check eval_instr(i2) == 42
    check eval_instr(i3) == 42
    check eval_instr(i4) == 315

    // if let expression with else
    let o1: Option<u64> = Some(19)
    let o2: Option<u64> = None
    let r1 = if let Some(v) = o1 { v + 1 } else { 0 }
    let r2 = if let Some(v) = o2 { v + 1 } else { 99 }
    check r1 == 20
    check r2 == 99

    // 2-tuple match with guards
    check match_pair(Tag::A(3), Tag::B(10)) == 7
    check match_pair(Tag::A(10), Tag::B(3)) == 103
    check match_pair(Tag::A(5), Tag::A(5)) == 10
    check match_pair(Tag::A(5), Tag::A(6)) == -1
    check match_pair(Tag::C, Tag::B(4)) == 1004
    check match_pair(Tag::C, Tag::B(-2)) == -1

    // 3-tuple match with guards
    check match_triple(Tag::A(8), Tag::B(5), true) == 13
    check match_triple(Tag::A(2), Tag::B(3), true) == 0
    check match_triple(Tag::A(9), Tag::B(4), false) == 5
    check match_triple(Tag::C, Tag::C, true) == 777
}
"#;
    run_tests_all_backends("buf_linear_enum_match", src);

    // Negative controls
    assert_check_error(
        "buf_linear_push_missing_move_f220",
        r#"
linear struct Res { b: Buf<u8> }
fn bad() with { Alloc } {
    let mut v = Buf<Res>::new()
    let r = Res { b: Buf<u8>::new() }
    v.push(r)
    v.free()
}
"#,
        "F220",
    );
    assert_check_error(
        "buf_linear_copy_index_f220",
        r#"
linear struct Res { b: Buf<u8> }
fn bad() with { Alloc } {
    let mut v = Buf<Res>::new()
    let r = Res { b: Buf<u8>::new() }
    v.push(move r)
    if v.len > 0 {
        let copy = v[0]
        copy.b.free()
        consume(move copy)
    }
    v.free()
}
"#,
        "F220",
    );
    assert_check_error(
        "guarded_match_non_exhaustive_f203",
        r#"
enum Flag { On(u64), Off }
fn bad(f: Flag) -> u64 {
    match f {
        Flag::On(x) if x > 0 => x,
        Flag::Off => 0,
    }
}
"#,
        "F203",
    );
}

#[test]
fn monomorph_type_nesting_depth_limit_bounded_memory() {
    // Infinite generic polymorphic recursion `P<P<P<...>>>` must fail quickly with F201
    // at the nesting depth limit (64) and stay well under 256 MiB RSS (not 18-24 GB).
    let src = r#"
struct P<T> { a: T }
fn f<T>(x: T, n: u64) -> u64 {
    if n == 0 { 0 } else { f(P { a: x }, n - 1) }
}
fn main() with { Fs } {
    Fs.print_u64(f(1 as u64, 3))
}
"#;
    let tmp = std::env::temp_dir().join(format!(
        "flint_mono_depth_{}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&tmp);
    let fl_path = tmp.join("poly_rec.fl");
    std::fs::write(&fl_path, src).expect("write poly_rec.fl");

    let flint = env!("CARGO_BIN_EXE_flint");
    let out = if cfg!(target_os = "macos") {
        std::process::Command::new("/usr/bin/time")
            .args(["-l", flint, "check", "--no-cache", fl_path.to_str().unwrap()])
            .output()
            .expect("run /usr/bin/time -l flint check")
    } else {
        std::process::Command::new("sh")
            .args([
                "-c",
                &format!(
                    "ulimit -v 524288 && \"{flint}\" check --no-cache \"{}\"",
                    fl_path.display()
                ),
            ])
            .output()
            .expect("run ulimit-capped flint check")
    };
    let _ = std::fs::remove_dir_all(&tmp);

    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        !out.status.success(),
        "infinite polymorphic recursion must fail check:\n{combined}"
    );
    assert!(
        combined.contains("F201") && combined.contains("type nesting depth limit"),
        "expected F201 monomorphization type nesting depth limit error, got:\n{combined}"
    );
    if cfg!(target_os = "macos") {
        let rss_line = combined
            .lines()
            .find(|l| l.contains("maximum resident set size"))
            .expect("expected maximum resident set size in /usr/bin/time -l output");
        let rss_bytes: u64 = rss_line
            .split_whitespace()
            .next()
            .expect("rss number")
            .parse()
            .expect("parse rss bytes");
        assert!(
            rss_bytes < 256 * 1024 * 1024,
            "monomorphization depth limit used too much memory: {rss_bytes} bytes (>= 256 MiB)"
        );
    }
}
