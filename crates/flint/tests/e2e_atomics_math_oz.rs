//! End-to-end verification suite:
//! 1. Hardware Atomics (`AtomicU32`, `AtomicU64`, `AtomicBool`) across ARM64, x86-64, and WASM32
//! 2. Native Float Rounding (`floor`/`ceil`/`round`/`trunc`/`abs`/`sqrt`) + pure-Flint `0`-Unsafe `std/math.fl`
//! 3. WASM32 `-Oz` / `-Os` size optimization (dead-fn/rodata pruning, dedup, compact locals, `local.tee`/elision)
//! 4. Zero-`Unsafe` Codec SIMD primitives (`u8x16::swizzle`, `u8x16::alignr`, `i16x8`)

mod common;
use common::X86_HOST;
use flint_arm64::compile_ssa_arm64;
use flint_check::{check, check_for_target};
use flint_core::{SimdWidth, TargetConfig};
use flint_ir::{lower_to_ssa_for_target, lower_to_ssa_with_tests_for_target};
use flint_syntax::{load_program_with_options, parse};
use flint_wasm::{compile_wasm, compile_wasm_with_options, WasmOptOptions};
use flint_x86_64::compile_ssa_x86_64;
use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

fn flint_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_flint"))
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn hub_is_reachable() -> bool {
    Command::new("ssh")
        .args(["-o", "ConnectTimeout=2", "-o", "BatchMode=yes", X86_HOST, "true"])
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

/// If Linux x86-64 host the x86-64 host is reachable, scp & execute the ELF64 binary live on real x86-64 hardware!
fn run_x64_on_hub_if_reachable(tag: &str, elf_bytes: &[u8]) {
    if !hub_is_reachable() {
        return;
    }
    let pid = std::process::id();
    let local_p = std::env::temp_dir().join(format!("flint_1b_{tag}_{pid}.elf"));
    let remote_p = format!("/tmp/flint_1b_{tag}_{pid}.elf");
    std::fs::write(&local_p, elf_bytes).expect("write local elf");
    let scp = Command::new("scp")
        .args(["-q", "-o", "BatchMode=yes", local_p.to_str().unwrap(), &format!("{X86_HOST}:{remote_p}")])
        .status()
        .expect("scp to the x86-64 host");
    let _ = std::fs::remove_file(&local_p);
    assert!(scp.success(), "[{tag}] scp to the x86-64 host failed");

    let run = Command::new("ssh")
        .args([
            "-o",
            "BatchMode=yes",
            X86_HOST,
            &format!("chmod +x {remote_p} && {remote_p}; rc=$?; rm -f {remote_p}; exit $rc"),
        ])
        .output()
        .expect("ssh run on the x86-64 host");
    assert!(
        run.status.success(),
        "[{tag}] live x86-64 execution on the x86-64 host failed (exit {:?}): stdout={} stderr={}",
        run.status.code(),
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
}

struct DisasmOutputs {
    arm64_otool: String,
    x64_objdump: String,
}

/// Compile and execute a Flint test program live on ARM64, live on WASM32 (Node, both default & `-Oz`),
/// compile & disassemble Linux x86-64 ELF64 (and run live on the x86-64 host if reachable!).
fn run_tests_all_backends(tag: &str, src: &str, base_dir: Option<&Path>) -> DisasmOutputs {
    let pid = std::process::id();

    let load_prog = |tcfg: TargetConfig| {
        if let Some(dir) = base_dir {
            let tmp_fl = dir.join(format!("__tmp_1b_{tag}_{pid}.fl"));
            std::fs::write(&tmp_fl, src).expect("write temp fl");
            let res = load_program_with_options(&tmp_fl, None, tcfg, &[]);
            let _ = std::fs::remove_file(&tmp_fl);
            res.unwrap_or_else(|d| panic!("[{tag}] load failed: {d:?}")).0
        } else {
            parse(src).unwrap_or_else(|d| panic!("[{tag}] parse failed: {d:?}"))
        }
    };

    // 1. ARM64 live execution + otool disassembly
    let arm_t = TargetConfig::arm64();
    let prog_arm = load_prog(arm_t);
    let checked_arm = check_for_target(&prog_arm, arm_t)
        .unwrap_or_else(|ds| panic!("[{tag}] arm64 check failed: {ds:?}"));
    let ssa_arm = lower_to_ssa_with_tests_for_target(&prog_arm, &checked_arm, 1, arm_t)
        .unwrap_or_else(|e| panic!("[{tag}] arm64 SSA lower failed: {e}"));
    assert!(!ssa_arm.test_names.is_empty(), "[{tag}] expected tests");
    let art_arm = compile_ssa_arm64(&ssa_arm, tag)
        .unwrap_or_else(|e| panic!("[{tag}] arm64 codegen failed: {e}"));
    let arm_bin = std::env::temp_dir().join(format!("flint_1b_{tag}_arm64_{pid}"));
    std::fs::write(&arm_bin, &art_arm.binary).expect("write arm64 bin");
    std::fs::set_permissions(&arm_bin, std::fs::Permissions::from_mode(0o755)).unwrap();

    let arm_out = Command::new(&arm_bin).output().expect("execute arm64 bin");
    let otool_out = Command::new("/usr/bin/otool")
        .args(["-tV", arm_bin.to_str().unwrap()])
        .output()
        .expect("run /usr/bin/otool");
    let _ = std::fs::remove_file(&arm_bin);
    assert!(
        arm_out.status.success(),
        "[{tag}] ARM64 live test failed (exit {:?}): {}",
        arm_out.status.code(),
        String::from_utf8_lossy(&arm_out.stderr)
    );
    let arm64_otool = String::from_utf8_lossy(&otool_out.stdout).into_owned();

    // 2. WASM32 live execution via Node (both default AND `-Oz`!)
    for (opt_lvl, oz) in [(1u8, false), (3u8, true)] {
        let wasm_t = TargetConfig::wasm32();
        let prog_wasm = load_prog(wasm_t);
        let checked_wasm = check_for_target(&prog_wasm, wasm_t)
            .unwrap_or_else(|ds| panic!("[{tag}] wasm32 check failed: {ds:?}"));
        let ssa_wasm = lower_to_ssa_with_tests_for_target(&prog_wasm, &checked_wasm, opt_lvl, wasm_t)
            .unwrap_or_else(|e| panic!("[{tag}] wasm32 SSA lower failed: {e}"));
        let art_wasm = compile_wasm_with_options(
            &ssa_wasm,
            &BTreeMap::new(),
            WasmOptOptions { opt_size: oz, strip_unused_runtime: oz, ..Default::default() },
        )
        .unwrap_or_else(|e| panic!("[{tag}] wasm32 codegen failed (oz={oz}): {e}"));
        let wasm_p = std::env::temp_dir().join(format!("flint_1b_{tag}_oz{oz}_{pid}.wasm"));
        let js_p = std::env::temp_dir().join(format!("flint_1b_{tag}_oz{oz}_{pid}.mjs"));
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
            "[{tag}] WASM32 live test failed (oz={oz}): {}",
            String::from_utf8_lossy(&node_out.stderr)
        );
    }

    // 3. x86-64 Linux ELF64 codegen + objdump disassembly + live execution on the x86-64 host
    let x64_t = TargetConfig::x86_64(SimdWidth::W128);
    let prog_x64 = load_prog(x64_t);
    let checked_x64 = check_for_target(&prog_x64, x64_t)
        .unwrap_or_else(|ds| panic!("[{tag}] x86_64 check failed: {ds:?}"));
    let ssa_x64 = lower_to_ssa_with_tests_for_target(&prog_x64, &checked_x64, 1, x64_t)
        .unwrap_or_else(|e| panic!("[{tag}] x86_64 SSA lower failed: {e}"));
    let art_x64 = compile_ssa_x86_64(&ssa_x64)
        .unwrap_or_else(|e| panic!("[{tag}] x86_64 codegen failed: {e}"));
    assert_eq!(&art_x64.binary[0..4], b"\x7FELF", "[{tag}] invalid ELF magic");
    assert!(art_x64.code_bytes > 0, "[{tag}] x86_64 code empty");

    let x64_elf = std::env::temp_dir().join(format!("flint_1b_{tag}_x64_{pid}.elf"));
    std::fs::write(&x64_elf, &art_x64.binary).expect("write x64 elf");
    let mut x64_objdump = String::new();
    if let Ok(dis) = Command::new("objdump").args(["-d", x64_elf.to_str().unwrap()]).output() {
        if dis.status.success() {
            x64_objdump = String::from_utf8_lossy(&dis.stdout).into_owned();
            assert!(
                !x64_objdump.contains("<unknown>") && !x64_objdump.contains("(bad)"),
                "[{tag}] x86_64 disassembly contained invalid instruction:\n{x64_objdump}"
            );
        }
    }
    let _ = std::fs::remove_file(&x64_elf);

    run_x64_on_hub_if_reachable(tag, &art_x64.binary);

    DisasmOutputs { arm64_otool, x64_objdump }
}

#[test]
fn atomics_multithreaded_contention_arm64_x86_64_wasm32() {
    let src = r#"
fn atomic_worker(counter: AtomicU64, cas_counter: AtomicU64, iters: u64) -> u64 {
    let mut i: u64 = 0
    while i < iters {
        let _ = counter.fetch_add(1)
        // Contended CAS increment loop
        let mut done = false
        while !done {
            let cur = cas_counter.load_acquire()
            if cas_counter.compare_exchange(cur, cur + 1) {
                done = true
            }
        }
        i = i + 1
    }
    iters
}

test "4-thread x 50,000 AtomicU64 fetch_add + CAS contention (exact 200,000)" {
    provide { Alloc, Tasks } {
        let counter = AtomicU64::new(0)
        defer { counter.free() }
        let cas_counter = AtomicU64::new(0)
        defer { cas_counter.free() }
        let mut results: [4]u64 = [0; 4]

        scope {
            for t in 0..4 {
                spawn {
                    results[t] = atomic_worker(counter, cas_counter, 50000)
                }
            }
        }

        check results[0] == 50000
        check results[1] == 50000
        check results[2] == 50000
        check results[3] == 50000
        check counter.load() == 200000
        check cas_counter.load() == 200000

        // Verify fetch_sub, swap, store_release, load_acquire, CAS hit & miss
        let prev_sub = counter.fetch_sub(500)
        check prev_sub == 200000
        check counter.load() == 199500
        let prev_swap = counter.swap(42)
        check prev_swap == 199500
        check counter.load() == 42
        check !counter.compare_exchange(99, 100)
        check counter.load() == 42
        check counter.compare_exchange(42, 777)
        check counter.load() == 777
        counter.store_release(123456789012345)
        check counter.load_acquire() == 123456789012345
    }
}

test "AtomicU32 and AtomicBool operations" {
    provide { Alloc } {
        let a32 = AtomicU32::new(10)
        defer { a32.free() }
        check a32.load() == 10
        check a32.fetch_add(5) == 10
        check a32.load() == 15
        check a32.fetch_sub(3) == 15
        check a32.load() == 12
        check a32.swap(0xFFFFFFFF) == 12
        // 32-bit unsigned wraparound
        check a32.fetch_add(1) == 0xFFFFFFFF
        check a32.load() == 0
        check !a32.compare_exchange(1, 2)
        check a32.compare_exchange(0, 99)
        check a32.load() == 99
        a32.store(7)
        check a32.load_acquire() == 7

        let flag = AtomicBool::new(false)
        defer { flag.free() }
        check !flag.load()
        check !flag.compare_exchange(true, false)
        check flag.compare_exchange(false, true)
        check flag.load()
        check flag.swap(false)
        check !flag.load()
        flag.store_release(true)
        check flag.load_acquire()
    }
}
"#;

    let dis = run_tests_all_backends("atomics", src, None);

    // Verify REAL hardware ARM64 atomic instructions via /usr/bin/otool -tV!
    assert!(dis.arm64_otool.contains("ldar"), "ARM64 missing ldar:\n{}", dis.arm64_otool);
    assert!(dis.arm64_otool.contains("stlr"), "ARM64 missing stlr:\n{}", dis.arm64_otool);
    assert!(dis.arm64_otool.contains("ldaxr"), "ARM64 missing ldaxr:\n{}", dis.arm64_otool);
    assert!(dis.arm64_otool.contains("stlxr"), "ARM64 missing stlxr:\n{}", dis.arm64_otool);
    assert!(dis.arm64_otool.contains("clrex"), "ARM64 missing clrex:\n{}", dis.arm64_otool);

    // Verify REAL hardware x86-64 atomic instructions via objdump -d!
    if !dis.x64_objdump.is_empty() {
        assert!(dis.x64_objdump.contains("lock") && dis.x64_objdump.contains("xadd"), "x86-64 missing lock xadd");
        assert!(dis.x64_objdump.contains("cmpxchg"), "x86-64 missing lock cmpxchg");
        assert!(dis.x64_objdump.contains("xchg"), "x86-64 missing xchg");
    }

    // Verify static safety checks: linear leak caught (F222) and missing Alloc caught (F210)
    let leak_src = r#"
fn leak_atomic() with { Alloc } {
    let a = AtomicU64::new(1)
    let _ = a.load()
}
"#;
    let prog = parse(leak_src).expect("parse leak");
    let errs = check(&prog).expect_err("expected linear leak error");
    assert!(errs.iter().any(|d| d.code == "F222"), "expected F222, got {errs:?}");

    let no_alloc_src = r#"
fn no_alloc() {
    let a = AtomicU64::new(1)
    a.free()
}
"#;
    let prog2 = parse(no_alloc_src).expect("parse no_alloc");
    let errs2 = check(&prog2).expect_err("expected missing Alloc error");
    assert!(errs2.iter().any(|d| d.code == "F210"), "expected F210, got {errs2:?}");
}

#[test]
fn float_rounding_and_std_math_arm64_wasm32_x86_64() {
    let root = repo_root();
    let math_tests_src =
        std::fs::read_to_string(root.join("std/math_tests.fl")).expect("read std/math_tests.fl");

    // Verify `std/math.fl` has ZERO `Unsafe` blocks!
    let (math_prog, _, _) = load_program_with_options(
        &root.join("std/math.fl"),
        None,
        TargetConfig::arm64(),
        &[],
    )
    .expect("load std/math.fl");
    let math_checked = check(&math_prog).expect("check std/math.fl");
    assert_eq!(math_checked.unsafe_blocks, 0, "std/math.fl must have 0 Unsafe blocks!");

    let dis = run_tests_all_backends("math", &math_tests_src, Some(&root));

    // Verify native ARM64 float rounding instructions via otool -tV
    assert!(dis.arm64_otool.contains("frintm"), "ARM64 missing frintm");
    assert!(dis.arm64_otool.contains("frintp"), "ARM64 missing frintp");
    assert!(dis.arm64_otool.contains("frintn"), "ARM64 missing frintn");
    assert!(dis.arm64_otool.contains("frintz"), "ARM64 missing frintz");
    assert!(dis.arm64_otool.contains("fabs"), "ARM64 missing fabs");
    assert!(dis.arm64_otool.contains("fsqrt"), "ARM64 missing fsqrt");

    // Verify native x86-64 SSE4.1 float rounding instructions via objdump -d
    if !dis.x64_objdump.is_empty() {
        assert!(dis.x64_objdump.contains("roundsd"), "x86-64 missing roundsd");
        assert!(dis.x64_objdump.contains("roundss"), "x86-64 missing roundss");
        assert!(dis.x64_objdump.contains("sqrtsd"), "x86-64 missing sqrtsd");
        assert!(dis.x64_objdump.contains("sqrtss"), "x86-64 missing sqrtss");
    }
}

#[test]
fn wasm32_oz_size_reduction_and_live_parity() {
    let pid = std::process::id();
    let src = r#"
fn dead_helper(x: u64) -> u64 {
    let s = "THIS_DEAD_STRING_MUST_BE_PRUNED_BY_OZ_DEAD_DATA_ELIMINATION_0123456789"
    let mut acc = x + s.len
    for i in 0..20 {
        acc = acc * 31 + i
    }
    acc
}

fn poly_step(x: u64, k: u64) -> u64 {
    let a = (x ^ (x >> 7)) * 0x9E3779B97F4A7C15
    let b = (a + k) ^ (a >> 13)
    b + (k * 3)
}

@export
fn compute(n: u64) -> u64 {
    // Duplicate identical string literals should deduplicate to a single rodata offset under -Oz!
    let s1 = "DUPLICATE_RODATA_PAYLOAD_FOR_DEDUP_VERIFICATION_ABCDEFGH"
    let s2 = "DUPLICATE_RODATA_PAYLOAD_FOR_DEDUP_VERIFICATION_ABCDEFGH"
    let s3 = "DUPLICATE_RODATA_PAYLOAD_FOR_DEDUP_VERIFICATION_ABCDEFGH"
    let b1 = s1.as_bytes()
    let b2 = s2.as_bytes()
    let b3 = s3.as_bytes()
    let mut acc: u64 = 0
    if b1.len >= 3 && b2.len >= 3 && b3.len >= 3 {
        acc = (b1[0] as u64) + (b2[1] as u64) + (b3[2] as u64)
    }
    for i in 0..n {
        acc = poly_step(acc, i) + poly_step(i, acc)
    }
    acc
}
"#;

    let prog = parse(src).expect("parse");
    let wt = TargetConfig::wasm32();
    let checked = check_for_target(&prog, wt).expect("check");

    let ssa_def = lower_to_ssa_for_target(&prog, &checked, 1, wt).expect("ssa O1");
    let art_def = compile_wasm(&ssa_def).expect("wasm default");

    let ssa_oz = lower_to_ssa_for_target(&prog, &checked, 3, wt).expect("ssa Oz");
    let art_oz = compile_wasm_with_options(
        &ssa_oz,
        &BTreeMap::new(),
        WasmOptOptions { opt_size: true, strip_unused_runtime: true, ..Default::default() },
    )
    .expect("wasm Oz");

    assert!(
        art_oz.wasm.len() < art_def.wasm.len(),
        "expected -Oz ({} B) < default ({} B)",
        art_oz.wasm.len(),
        art_def.wasm.len()
    );
    // Dead string must not appear in -Oz binary!
    let dead_needle = b"THIS_DEAD_STRING_MUST_BE_PRUNED";
    assert!(
        !art_oz.wasm.windows(dead_needle.len()).any(|w| w == dead_needle),
        "-Oz binary should prune unreachable rodata string!"
    );
    // Duplicate string must appear ONLY ONCE in -Oz binary!
    let dup_needle = b"DUPLICATE_RODATA_PAYLOAD_FOR_DEDUP";
    let dup_count = art_oz.wasm.windows(dup_needle.len()).filter(|w| *w == dup_needle).count();
    assert_eq!(dup_count, 1, "expected deduplicated rodata string count == 1, got {dup_count}");

    // Verify identical live execution in Node!
    let p_def = std::env::temp_dir().join(format!("flint_oz_def_{pid}.wasm"));
    let p_oz = std::env::temp_dir().join(format!("flint_oz_opt_{pid}.wasm"));
    std::fs::write(&p_def, &art_def.wasm).unwrap();
    std::fs::write(&p_oz, &art_oz.wasm).unwrap();
    let js = format!(
        "const fs = require('fs');\n(async () => {{\n  const d = (await WebAssembly.instantiate(fs.readFileSync({:?}))).instance.exports;\n  const z = (await WebAssembly.instantiate(fs.readFileSync({:?}))).instance.exports;\n  for (const n of [0n, 1n, 7n, 100n]) {{\n    const r1 = d.compute(n), r2 = z.compute(n);\n    if (r1 !== r2) throw new Error('mismatch for ' + n + ': ' + r1 + ' vs ' + r2);\n  }}\n}})().catch(e => {{ console.error(e); process.exit(1); }});",
        p_def.to_str().unwrap(),
        p_oz.to_str().unwrap()
    );
    let node_out = Command::new("node").args(["-e", &js]).output().expect("run node");
    let _ = std::fs::remove_file(&p_def);
    let _ = std::fs::remove_file(&p_oz);
    assert!(
        node_out.status.success(),
        "WASM -Oz parity failed: {}",
        String::from_utf8_lossy(&node_out.stderr)
    );

    // Also verify real-world CLI `flint build --target wasm32 --no-glue` vs `-Oz --no-glue` on `std/math.fl`
    // and `examples/bench_tokenizer.fl`, plus live execution of `std/math.fl` `-Oz` in Node!
    let root = repo_root();
    let math_def = std::env::temp_dir().join(format!("flint_math_def_{pid}.wasm"));
    let math_oz = std::env::temp_dir().join(format!("flint_math_oz_{pid}.wasm"));
    let st1 = Command::new(flint_bin())
        .current_dir(&root)
        .args(["build", "std/math.fl", "--target", "wasm32", "--no-glue", "-o", math_def.to_str().unwrap()])
        .status()
        .expect("flint build std/math.fl default");
    let st2 = Command::new(flint_bin())
        .current_dir(&root)
        .args(["build", "std/math.fl", "--target", "wasm32", "-Oz", "--no-glue", "-o", math_oz.to_str().unwrap()])
        .status()
        .expect("flint build std/math.fl -Oz");
    assert!(st1.success() && st2.success());
    let sz_def = std::fs::metadata(&math_def).unwrap().len();
    let sz_oz = std::fs::metadata(&math_oz).unwrap().len();
    assert!(
        sz_oz * 100 < sz_def * 80,
        "expected std/math.fl -Oz ({sz_oz} B) to be >20% smaller than default ({sz_def} B)"
    );
    let js_math = format!(
        "const fs = require('fs');\n(async () => {{\n  const d = (await WebAssembly.instantiate(fs.readFileSync({:?}))).instance.exports;\n  const z = (await WebAssembly.instantiate(fs.readFileSync({:?}))).instance.exports;\n  for (const x of [0.5, 1.25, -2.7, 10.0]) {{\n    if (d.sin(x) !== z.sin(x)) throw new Error('sin mismatch');\n    if (d.cos(x) !== z.cos(x)) throw new Error('cos mismatch');\n    if (d.exp(x) !== z.exp(x)) throw new Error('exp mismatch');\n  }}\n  if (d.ln(2.5) !== z.ln(2.5)) throw new Error('ln mismatch');\n}})().catch(e => {{ console.error(e); process.exit(1); }});",
        math_def.to_str().unwrap(),
        math_oz.to_str().unwrap()
    );
    let m_out = Command::new("node").args(["-e", &js_math]).output().expect("run node math");
    let _ = std::fs::remove_file(&math_def);
    let _ = std::fs::remove_file(&math_oz);
    assert!(
        m_out.status.success(),
        "WASM -Oz std/math.fl parity failed: {}",
        String::from_utf8_lossy(&m_out.stderr)
    );
}

#[test]
fn codec_simd_swizzle_alignr_i16x8_arm64_wasm32_x86_64() {
    let src = r#"
test "u8x16::swizzle and u8x16::alignr (PNG wavefront + RGBA->BGRA)" {
    provide { Alloc } {
        let mut prev_b = BufU8::zeros(16)
        defer { prev_b.free() }
        let mut cur_b = BufU8::zeros(16)
        defer { cur_b.free() }
        let mut idx_b = BufU8::zeros(16)
        defer { idx_b.free() }
        let mut out_b = BufU8::zeros(16)
        defer { out_b.free() }

        if prev_b.len >= 16 && cur_b.len >= 16 {
            for i in 0..16 {
                prev_b[i] = (10 + i) as u8
                cur_b[i] = (100 + i) as u8
            }
        }
        // RGBA -> BGRA swizzle + zeroing lane 15 with 0x80
        if idx_b.len >= 16 {
            idx_b[0] = 2; idx_b[1] = 1; idx_b[2] = 0; idx_b[3] = 3
            idx_b[4] = 6; idx_b[5] = 5; idx_b[6] = 4; idx_b[7] = 7
            idx_b[8] = 10; idx_b[9] = 9; idx_b[10] = 8; idx_b[11] = 11
            idx_b[12] = 14; idx_b[13] = 13; idx_b[14] = 12; idx_b[15] = 0x80
        }

        if prev_b.len >= 16 && cur_b.len >= 16 && idx_b.len >= 16 && out_b.len >= 16 {
            let v_prev = u8x16::load(prev_b, 0)
            let v_cur = u8x16::load(cur_b, 0)
            let v_idx = u8x16::load(idx_b, 0)

            // 1. swizzle (method + associated fn forms)
            let sw = v_cur.swizzle(v_idx)
            sw.store(out_b, 0)
            check out_b[0] == 102
            check out_b[1] == 101
            check out_b[2] == 100
            check out_b[3] == 103
            check out_b[12] == 114
            check out_b[13] == 113
            check out_b[14] == 112
            check out_b[15] == 0

            let sw2 = u8x16::swizzle(v_prev, v_idx)
            sw2.store(out_b, 0)
            check out_b[0] == 12
            check out_b[1] == 11
            check out_b[2] == 10
            check out_b[15] == 0

            // 2. alignr(prev, 12): shift right by 4 bytes (4-bpp PNG left-neighbor!)
            //    out[0..4] = prev[12..16] = [22, 23, 24, 25]
            //    out[4..16] = cur[0..12]  = [100..111]
            let al12 = v_cur.alignr(v_prev, 12)
            al12.store(out_b, 0)
            check out_b[0] == 22
            check out_b[1] == 23
            check out_b[2] == 24
            check out_b[3] == 25
            check out_b[4] == 100
            check out_b[15] == 111

            // alignr with imm=1, imm=0, imm=16
            let al1 = u8x16::alignr(v_cur, v_prev, 1)
            al1.store(out_b, 0)
            check out_b[0] == 11
            check out_b[14] == 25
            check out_b[15] == 100

            let al0 = v_cur.alignr(v_prev, 0)
            al0.store(out_b, 0)
            check out_b[0] == 10
            check out_b[15] == 25

            let al16 = v_cur.alignr(v_prev, 16)
            al16.store(out_b, 0)
            check out_b[0] == 100
            check out_b[15] == 115
        }
    }
}

fn dyn_shift_i16x8(v: i16x8, sh: u64) -> i16x8 {
    v.shr_s(sh)
}

test "i16x8 splat/load/store/add/sub/mul/shr_s/pack_u8_sat (JPEG IDCT & YCbCr->RGBA8)" {
    provide { Alloc } {
        let mut a = Buf<i16>::zeros(8)
        defer { a.free() }
        let mut b = Buf<i16>::zeros(8)
        defer { b.free() }
        let mut c = Buf<i16>::zeros(8)
        defer { c.free() }
        let mut px = BufU8::zeros(16)
        defer { px.free() }

        if a.len >= 8 && b.len >= 8 && c.len >= 8 && px.len >= 16 {
            a[0] = -100 as i16
            a[1] = 0 as i16
            a[2] = 128 as i16
            a[3] = 255 as i16
            a[4] = 300 as i16
            a[5] = -32768 as i16
            a[6] = 1024 as i16
            a[7] = -64 as i16

            b[0] = 10 as i16
            b[1] = 20 as i16
            b[2] = 30 as i16
            b[3] = -5 as i16
            b[4] = 50 as i16
            b[5] = 0 as i16
            b[6] = 2 as i16
            b[7] = 3 as i16

            let va = i16x8::load(a, 0)
            let vb = i16x8::load(b, 0)
            let vsplat = i16x8::splat(7 as i16)

            // add
            va.add(vb).store(c, 0)
            check c[0] == -90
            check c[1] == 20
            check c[2] == 158
            check c[3] == 250
            check c[4] == 350

            // sub
            va.sub(vsplat).store(c, 0)
            check c[0] == -107
            check c[1] == -7
            check c[2] == 121

            // mul
            va.mul(vb).store(c, 0)
            check c[0] == -1000
            check c[1] == 0
            check c[2] == 3840
            check c[3] == -1275
            check c[6] == 2048
            check c[7] == -192

            // shr_s (compile-time constant shift = 6, like JPEG IDCT >> 6!)
            va.shr_s(6).store(c, 0)
            check c[0] == -2
            check c[1] == 0
            check c[2] == 2
            check c[3] == 3
            check c[4] == 4
            check c[5] == -512
            check c[6] == 16
            check c[7] == -1

            // shr_s (runtime shift amount = 3)
            dyn_shift_i16x8(va, 3).store(c, 0)
            check c[0] == -13
            check c[2] == 16
            check c[6] == 128
            check c[7] == -8

            // pack_u8_sat: clamps signed i16 lanes to unsigned [0, 255]!
            let packed = va.pack_u8_sat(vb)
            packed.store(px, 0)
            check px[0] == 0     // -100 -> 0
            check px[1] == 0     // 0 -> 0
            check px[2] == 128   // 128 -> 128
            check px[3] == 255   // 255 -> 255
            check px[4] == 255   // 300 -> 255
            check px[5] == 0     // -32768 -> 0
            check px[6] == 255   // 1024 -> 255
            check px[7] == 0     // -64 -> 0
            check px[8] == 10
            check px[9] == 20
            check px[10] == 30
            check px[11] == 0    // -5 -> 0
            check px[12] == 50
            check px[13] == 0
            check px[14] == 2
            check px[15] == 3
        }
    }
}
"#;

    let dis = run_tests_all_backends("codec_simd", src, None);

    // Verify ARM64 NEON instructions via otool -tV
    assert!(dis.arm64_otool.contains("tbl"), "ARM64 missing tbl:\n{}", dis.arm64_otool);
    assert!(dis.arm64_otool.contains("ext"), "ARM64 missing ext:\n{}", dis.arm64_otool);
    assert!(dis.arm64_otool.contains("sshr"), "ARM64 missing sshr:\n{}", dis.arm64_otool);
    assert!(dis.arm64_otool.contains("sqxtun"), "ARM64 missing sqxtun:\n{}", dis.arm64_otool);
    assert!(dis.arm64_otool.contains("sqxtun2"), "ARM64 missing sqxtun2:\n{}", dis.arm64_otool);

    // Verify x86-64 SSE2/SSSE3 instructions via objdump -d
    if !dis.x64_objdump.is_empty() {
        assert!(dis.x64_objdump.contains("pshufb"), "x86-64 missing pshufb");
        assert!(dis.x64_objdump.contains("palignr"), "x86-64 missing palignr");
        assert!(dis.x64_objdump.contains("paddw"), "x86-64 missing paddw");
        assert!(dis.x64_objdump.contains("psubw"), "x86-64 missing psubw");
        assert!(dis.x64_objdump.contains("pmullw"), "x86-64 missing pmullw");
        assert!(dis.x64_objdump.contains("psraw"), "x86-64 missing psraw");
        assert!(dis.x64_objdump.contains("packuswb"), "x86-64 missing packuswb");
    }
}
