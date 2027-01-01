//! End-to-end verification suite for first-class fixed-size arrays `[N]T`:
//! 1. `[a, b, c]` array list literals (const rodata packing & runtime non-const).
//! 2. Top-level `const` rodata array tables (`u8`, `i8`, `u16`, `i16`, `u32`, `i32`, `u64`, `i64`,
//!    `usize`, `f32`, `f64`, `bool`, `i128`, `u128`, SHA-256 `K`, Keccak `RC`) with 0 runtime
//!    bounds checks (`flint explain --assumptions`) and significant `.wasm` size savings.
//! 3. Fixed-size `[N]T` struct fields (read/write, `inout s.arr`, `s.arr` as `Slice<T>`,
//!    `s.arr[lo..hi]`, return by value, nested `o.inner.arr[i]`, odd-sized fields, `Buf<Sponge>`).
//! 4. `flint fmt` idempotence on single-line/multi-line `[a, b, c]` and `const` arrays.
//! 5. Negative compile-error diagnostics (length mismatch, element type mismatch, F301, F220).
//!
//! Verified LIVE on macOS ARM64, WASM32 (Node.js default & `-Oz`), and Linux x86-64 (the x86-64 host).

mod common;
use common::X86_HOST;
use flint_arm64::compile_ssa_arm64;
use flint_check::{check, check_for_target};
use flint_core::{SimdWidth, TargetConfig};
use flint_ir::{lower_to_ssa_for_target, lower_to_ssa_with_tests_for_target, SsaInst};
use flint_syntax::fmt::format_source;
use flint_syntax::{load_program, Program};
use flint_wasm::{compile_wasm, compile_wasm_with_options, WasmOptOptions};
use flint_x86_64::compile_ssa_x86_64;
use std::collections::BTreeMap;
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
    let dir = std::env::temp_dir().join(format!("flint_e2e_arr_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    let fl_path = dir.join("main.fl");
    std::fs::write(&fl_path, src).expect("write temp fl");
    let prog = load_program(&fl_path, Some(&std_dir()))
        .unwrap_or_else(|d| panic!("[{tag}] load/parse failed: {d:?}"));
    let _ = std::fs::remove_dir_all(&dir);
    prog
}

fn run_wasm_bytes_in_node(tag: &str, wasm_bytes: &[u8], expected_tests: usize) {
    let wasm_p = std::env::temp_dir().join(format!("flint_arr_{tag}_{}.wasm", std::process::id()));
    let js_p = std::env::temp_dir().join(format!("flint_arr_{tag}_{}.mjs", std::process::id()));
    std::fs::write(&wasm_p, wasm_bytes).expect("write wasm");
    let js = format!(
        "import fs from 'node:fs';\nconst {{ instance }} = await WebAssembly.instantiate(fs.readFileSync({:?}));\nconst n = instance.exports.main();\nif (n !== {}n) {{ throw new Error('expected {} tests, got ' + n); }}\n",
        wasm_p.to_str().unwrap(),
        expected_tests,
        expected_tests,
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
}

fn run_program_all_backends(tag: &str, prog: &Program) {
    // 1. macOS ARM64 live execution
    let arm_t = TargetConfig::arm64();
    let checked_arm = check_for_target(prog, arm_t)
        .unwrap_or_else(|ds| panic!("[{tag}] arm64 check failed: {ds:?}"));
    let ssa_arm = lower_to_ssa_with_tests_for_target(prog, &checked_arm, 1, arm_t)
        .unwrap_or_else(|e| panic!("[{tag}] arm64 SSA lower failed: {e}"));
    assert!(!ssa_arm.test_names.is_empty(), "[{tag}] expected at least one test");
    let art_arm = compile_ssa_arm64(&ssa_arm, tag)
        .unwrap_or_else(|e| panic!("[{tag}] arm64 codegen failed: {e}"));
    let arm_bin = std::env::temp_dir().join(format!("flint_arr_{tag}_arm64_{}", std::process::id()));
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

    // 2. WASM32 live execution via Node.js (both default AND `-Oz` compact rodata packing!)
    let wasm_t = TargetConfig::wasm32();
    let checked_wasm = check_for_target(prog, wasm_t)
        .unwrap_or_else(|ds| panic!("[{tag}] wasm32 check failed: {ds:?}"));
    let ssa_wasm = lower_to_ssa_with_tests_for_target(prog, &checked_wasm, 1, wasm_t)
        .unwrap_or_else(|e| panic!("[{tag}] wasm32 SSA lower failed: {e}"));
    let art_wasm_def = compile_wasm(&ssa_wasm)
        .unwrap_or_else(|e| panic!("[{tag}] wasm32 default codegen failed: {e}"));
    run_wasm_bytes_in_node(&format!("{tag}_def"), &art_wasm_def.wasm, ssa_wasm.test_names.len());

    let oz_opts = WasmOptOptions { opt_size: true, strip_unused_runtime: true, ..Default::default() };
    let art_wasm_oz = compile_wasm_with_options(&ssa_wasm, &BTreeMap::new(), oz_opts)
        .unwrap_or_else(|e| panic!("[{tag}] wasm32 -Oz codegen failed: {e}"));
    run_wasm_bytes_in_node(&format!("{tag}_oz"), &art_wasm_oz.wasm, ssa_wasm.test_names.len());

    // 3. Linux x86-64 ELF64 verification (+ live execution on the x86-64 host when reachable via ssh)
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
        std::env::temp_dir().join(format!("flint_arr_{tag}_x64_{}.elf", std::process::id()));
    std::fs::write(&x64_elf, &art_x64.binary).expect("write x64 elf");
    let remote_path = format!("/tmp/flint_arr_{tag}_{}.elf", std::process::id());
    if let Ok(scp) = Command::new("scp")
        .args(["-q", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5"])
        .arg(&x64_elf)
        .arg(format!("{X86_HOST}:{remote_path}"))
        .output()
    {
        if scp.status.success() {
            let run = Command::new("ssh")
                .args([
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ConnectTimeout=5",
                    X86_HOST,
                    &format!("chmod +x {remote_path} && {remote_path}; st=$?; rm -f {remote_path}; exit $st"),
                ])
                .output()
                .expect("run x86-64 elf on the x86-64 host");
            assert!(
                run.status.success(),
                "[{tag}] LIVE Linux x86-64 execution on the x86-64 host failed (exit {:?}): stdout={} stderr={}",
                run.status.code(),
                String::from_utf8_lossy(&run.stdout),
                String::from_utf8_lossy(&run.stderr)
            );
        }
    }
    let _ = std::fs::remove_file(&x64_elf);
}

fn assert_check_error(tag: &str, src: &str, expected_code: &str, expected_substr: &str) {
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
fn const_rodata_arrays_all_types_and_zero_bounds_checks() {
    let src = r#"
// 1-byte string right before typed rodata tables exercises odd byte offsets under WASM `-Oz`!
const ODD_STR: str = "x"

const U8_TBL: [5]u8 = [1, 2, 3, 250, 255]
const I8_TBL: [4]i8 = [-128, -1, 0, 127]
const U16_TBL: [4]u16 = [0, 256, 1024, 65535]
const I16_TBL: [4]i16 = [-32768, -7, 0, 32767]
const I32_TBL: [4]i32 = [-100000, -1, 0, 2000000]
const U64_TBL: [3]u64 = [0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210, 42]
const I64_TBL: [3]i64 = [-9000000000000, 0, 9000000000000]
const USIZE_TBL: [4]usize = [10, 20, 30, 40]
const F32_TBL: [3]f32 = [-0.5, 1.25, 4.0]
const F64_TBL: [4]f64 = [-1.5, 0.0, 2.25, 3.5]
const BOOL_TBL: [4]bool = [true, false, true, false]
const I128_TBL: [2]i128 = [-100000000000000000000, 100000000000000000000]
const U128_TBL: [2]u128 = [1, 340282366920938463463374607431768211455]
const REPEAT_TBL: [8]u32 = [0xCAFE_BABE; 8]

const SHA256_K: [64]u32 = [
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]

const KECCAK_RC: [24]u64 = [
  0x0000000000000001, 0x0000000000008082, 0x800000000000808a, 0x8000000080008000,
  0x000000000000808b, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
  0x000000000000008a, 0x0000000000000088, 0x0000000080008009, 0x000000008000000a,
  0x000000008000808b, 0x800000000000008b, 0x8000000000008089, 0x8000000000008003,
  0x8000000000008002, 0x8000000000000080, 0x000000000000800a, 0x800000008000000a,
  0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
]

fn lookup_k(idx: usize) -> u32 {
  if idx < SHA256_K.len {
    SHA256_K[idx]
  } else {
    0
  }
}

fn sum_slice_u32(xs: Slice<u32>) -> u64 {
  let mut acc: u64 = 0
  for i in 0..xs.len {
    acc = acc + (xs[i] as u64)
  }
  acc
}

fn sum_arr_u32_4(a: [4]u32) -> u64 {
  let mut acc: u64 = 0
  for i in 0..a.len {
    acc = acc + (a[i] as u64)
  }
  acc
}

test "const rodata tables all scalar types + SHA256_K + KECCAK_RC" {
  check ODD_STR.len == 1
  check U8_TBL[0] == 1 && U8_TBL[3] == 250 && U8_TBL[4] == 255
  check I8_TBL[0] == -128 && I8_TBL[1] == -1 && I8_TBL[3] == 127
  check U16_TBL[1] == 256 && U16_TBL[3] == 65535
  check I16_TBL[0] == -32768 && I16_TBL[1] == -7 && I16_TBL[3] == 32767
  check I32_TBL[0] == -100000 && I32_TBL[1] == -1 && I32_TBL[3] == 2000000
  check U64_TBL[0] == 0x0123_4567_89ab_cdef && U64_TBL[1] == 0xfedc_ba98_7654_3210 && U64_TBL[2] == 42
  check I64_TBL[0] == -9000000000000 && I64_TBL[2] == 9000000000000
  check USIZE_TBL[0] == 10 && USIZE_TBL[3] == 40
  check F32_TBL[0] == -0.5f32 && F32_TBL[1] == 1.25f32 && F32_TBL[2] == 4.0f32
  check F64_TBL[0] == -1.5 && F64_TBL[2] == 2.25 && F64_TBL[3] == 3.5
  check BOOL_TBL[0] && !BOOL_TBL[1] && BOOL_TBL[2] && !BOOL_TBL[3]
  check I128_TBL[0] == -100000000000000000000 && I128_TBL[1] == 100000000000000000000
  check U128_TBL[0] == 1 && U128_TBL[1] == 340282366920938463463374607431768211455
  check REPEAT_TBL[0] == 0xCAFE_BABE && REPEAT_TBL[7] == 0xCAFE_BABE

  // SHA-256 K & Keccak RC indexed in statically proven loops (0 runtime bounds checks!)
  let mut k_xor: u32 = 0
  for i in 0..SHA256_K.len {
    k_xor = k_xor ^ SHA256_K[i]
  }
  check SHA256_K[0] == 0x428a2f98
  check SHA256_K[63] == 0xc67178f2
  check lookup_k(0) == 0x428a2f98
  check lookup_k(63) == 0xc67178f2
  check lookup_k(64) == 0
  check k_xor != 0

  let mut rc_xor: u64 = 0
  for r in 0..KECCAK_RC.len {
    rc_xor = rc_xor ^ KECCAK_RC[r]
  }
  check KECCAK_RC[0] == 1
  check KECCAK_RC[23] == 0x8000000080008008
  check rc_xor != 0

  // Passing const arrays as Slice<T>, slice range, and [N]T
  let first4_sum = sum_slice_u32(SHA256_K[0..4])
  let expected4: u64 = (0x428a2f98 as u64) + (0x71374491 as u64) + (0xb5c0fbcf as u64) + (0xe9b5dba5 as u64)
  check first4_sum == expected4
  let full_sum = sum_slice_u32(SHA256_K)
  check full_sum > expected4
  check sum_arr_u32_4([10, 20, 30, 40]) == 100
}
"#;
    let prog = load_inline_program("const_rodata", src);

    // Verify zero stack Alloca in `lookup_k` (pure StrPtr + MemLoadU32!)
    let checked = check(&prog).expect("check const_rodata");
    let ssa = lower_to_ssa_for_target(&prog, &checked, 1, TargetConfig::wasm32()).expect("ssa lower");
    let lookup_fn = ssa.funcs.iter().find(|f| f.name == "lookup_k").expect("lookup_k fn");
    let mut saw_alloca = false;
    let mut saw_str_ptr = false;
    let mut saw_load_u32 = false;
    for blk in &lookup_fn.blocks {
        for inst in &blk.insts {
            match inst {
                SsaInst::Alloca { .. } => saw_alloca = true,
                SsaInst::StrPtr { .. } => saw_str_ptr = true,
                SsaInst::MemLoadU32 { .. } => saw_load_u32 = true,
                _ => {}
            }
        }
    }
    assert!(!saw_alloca, "const rodata array indexing must NOT emit stack Alloca!");
    assert!(saw_str_ptr, "const rodata array indexing must emit StrPtr!");
    assert!(saw_load_u32, "const rodata `[64]u32` indexing must emit MemLoadU32!");

    // Verify `flint explain --assumptions` reports 0 runtime-guarded bounds!
    let tmp_fl = std::env::temp_dir().join(format!("flint_arr_explain_{}.fl", std::process::id()));
    std::fs::write(&tmp_fl, src).expect("write explain fl");
    let exp = Command::new(flint_bin())
        .args(["explain", "--assumptions", tmp_fl.to_str().unwrap()])
        .output()
        .expect("run flint explain --assumptions");
    let _ = std::fs::remove_file(&tmp_fl);
    assert!(exp.status.success(), "flint explain failed: {}", String::from_utf8_lossy(&exp.stderr));
    let exp_txt = String::from_utf8_lossy(&exp.stdout);
    assert!(
        exp_txt.contains("Runtime-guarded safe accesses: 0"),
        "expected 0 runtime-guarded bounds for const arrays, got:\n{exp_txt}"
    );

    // Run live on ARM64, WASM32 (default + -Oz), and Linux x86-64 (the x86-64 host)
    run_program_all_backends("const_rodata", &prog);
}

#[test]
fn const_rodata_table_shrinks_wasm_vs_code_init() {
    let rodata_src = r#"
const K: [64]u32 = [
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]

@export
fn sum_k() -> u32 {
  let mut acc: u32 = 0
  for i in 0..64 {
    acc = acc.wrapping_add(K[i])
  }
  acc
}
"#;
    let code_init_src = r#"
fn init_k() -> [64]u32 {
  let mut k: [64]u32 = [0; 64]
  k[0] = 0x428a2f98
  k[1] = 0x71374491
  k[2] = 0xb5c0fbcf
  k[3] = 0xe9b5dba5
  k[4] = 0x3956c25b
  k[5] = 0x59f111f1
  k[6] = 0x923f82a4
  k[7] = 0xab1c5ed5
  k[8] = 0xd807aa98
  k[9] = 0x12835b01
  k[10] = 0x243185be
  k[11] = 0x550c7dc3
  k[12] = 0x72be5d74
  k[13] = 0x80deb1fe
  k[14] = 0x9bdc06a7
  k[15] = 0xc19bf174
  k[16] = 0xe49b69c1
  k[17] = 0xefbe4786
  k[18] = 0x0fc19dc6
  k[19] = 0x240ca1cc
  k[20] = 0x2de92c6f
  k[21] = 0x4a7484aa
  k[22] = 0x5cb0a9dc
  k[23] = 0x76f988da
  k[24] = 0x983e5152
  k[25] = 0xa831c66d
  k[26] = 0xb00327c8
  k[27] = 0xbf597fc7
  k[28] = 0xc6e00bf3
  k[29] = 0xd5a79147
  k[30] = 0x06ca6351
  k[31] = 0x14292967
  k[32] = 0x27b70a85
  k[33] = 0x2e1b2138
  k[34] = 0x4d2c6dfc
  k[35] = 0x53380d13
  k[36] = 0x650a7354
  k[37] = 0x766a0abb
  k[38] = 0x81c2c92e
  k[39] = 0x92722c85
  k[40] = 0xa2bfe8a1
  k[41] = 0xa81a664b
  k[42] = 0xc24b8b70
  k[43] = 0xc76c51a3
  k[44] = 0xd192e819
  k[45] = 0xd6990624
  k[46] = 0xf40e3585
  k[47] = 0x106aa070
  k[48] = 0x19a4c116
  k[49] = 0x1e376c08
  k[50] = 0x2748774c
  k[51] = 0x34b0bcb5
  k[52] = 0x391c0cb3
  k[53] = 0x4ed8aa4a
  k[54] = 0x5b9cca4f
  k[55] = 0x682e6ff3
  k[56] = 0x748f82ee
  k[57] = 0x78a5636f
  k[58] = 0x84c87814
  k[59] = 0x8cc70208
  k[60] = 0x90befffa
  k[61] = 0xa4506ceb
  k[62] = 0xbef9a3f7
  k[63] = 0xc67178f2
  k
}

@export
fn sum_k() -> u32 {
  let k: [64]u32 = init_k()
  let mut acc: u32 = 0
  for i in 0..64 {
    acc = acc.wrapping_add(k[i])
  }
  acc
}
"#;

    let build_oz = |tag: &str, src: &str| -> usize {
        let prog = load_inline_program(tag, src);
        let t = TargetConfig::wasm32();
        let checked = check_for_target(&prog, t).expect("check");
        let ssa = lower_to_ssa_for_target(&prog, &checked, 1, t).expect("ssa");
        let art = compile_wasm_with_options(
            &ssa,
            &BTreeMap::new(),
            WasmOptOptions { opt_size: true, strip_unused_runtime: true, ..Default::default() },
        )
        .expect("wasm");
        art.wasm.len()
    };

    let rodata_sz = build_oz("wasm_rodata_k", rodata_src);
    let code_sz = build_oz("wasm_code_k", code_init_src);
    assert!(
        rodata_sz + 500 < code_sz,
        "expected rodata const table ({rodata_sz} B) to be significantly smaller than code-initialized table ({code_sz} B)"
    );
}

#[test]
fn runtime_non_const_array_literals_all_backends() {
    let src = r#"
fn make_arr(x: u32) -> [4]u32 {
  [x, x + 1, x * 2, x ^ 0xFF]
}

fn dot3(a: [3]i64, b: [3]i64) -> i64 {
  let mut s: i64 = 0
  for i in 0..3 {
    s = s + a[i] * b[i]
  }
  s
}

fn sum_u32_slice(xs: Slice<u32>) -> u32 {
  let mut s: u32 = 0
  for i in 0..xs.len {
    s = s + xs[i]
  }
  s
}

test "runtime non-const array literals, args, returns, and mutation" {
  let x: u32 = 10
  let y: u32 = 20
  let z: u32 = 30
  let mut a: [4]u32 = [x + 1, y + 2, z + 3, x + y + z]
  check a[0] == 11 && a[1] == 22 && a[2] == 33 && a[3] == 60
  a = [100, 200, 300, 400]
  check a[0] == 100 && a[3] == 400

  let r = make_arr(7)
  check r[0] == 7 && r[1] == 8 && r[2] == 14 && r[3] == (7 ^ 0xFF)
  check sum_u32_slice(r) == 7 + 8 + 14 + (7 ^ 0xFF)

  // Direct rvalue non-const array literal passed as [N]T and Slice<T>
  let p: i64 = 3
  let q: i64 = -4
  check dot3([p, q, 5], [2, -3, p + 1]) == 6 + 12 + 20
  check sum_u32_slice([x, y, z]) == 60

  // Direct rvalue indexing
  let idx: usize = 2
  check [x + 1, y + 2, z + 3][idx] == 33

  // Inferred f64 array literal
  let f: f64 = 2.5
  let fs = [f, f * 2.0, -f]
  check fs[0] == 2.5 && fs[1] == 5.0 && fs[2] == -2.5
}
"#;
    let prog = load_inline_program("runtime_arr_lit", src);
    run_program_all_backends("runtime_arr_lit", &prog);
}

#[test]
fn struct_fixed_size_array_fields_and_buf_all_backends() {
    let src = r#"
struct Sponge {
  state: [8]u64,
  buf: [64]u8,
  small: [5]u8,
  pos: usize,
}

struct Outer {
  inner: Sponge,
  tag: u64,
}

fn make_init_state(seed: u64) -> [8]u64 {
  [seed, seed + 1, seed + 2, seed + 3, seed + 4, seed + 5, seed + 6, seed + 7]
}

fn bump_state(inout st: [8]u64, delta: u64) {
  for i in 0..st.len {
    st[i] = st[i] + delta
  }
}

fn sum_bytes(xs: Slice<u8>) -> u64 {
  let mut acc: u64 = 0
  for i in 0..xs.len {
    acc = acc + (xs[i] as u64)
  }
  acc
}

fn sum_u64_slice(xs: Slice<u64>) -> u64 {
  let mut acc: u64 = 0
  for i in 0..xs.len {
    acc = acc + xs[i]
  }
  acc
}

impl Sponge {
  fn new(seed: u64) -> Sponge {
    Sponge {
      state: make_init_state(seed),
      buf: [0; 64],
      small: [1, 2, 3, 4, 5],
      pos: 99,
    }
  }

  fn digest(self) -> [8]u64 {
    self.state
  }
}

test "struct [N]T fields: init, read/write, inout, Slice<T>, slice range, return, nested, Buf<Sponge>" {
  let mut s = Sponge::new(100)
  check s.pos == 99
  check s.state.len == 8
  check s.buf.len == 64
  check s.small.len == 5
  check s.state[0] == 100 && s.state[7] == 107
  check s.small[0] == 1 && s.small[4] == 5

  // Write individual elements & whole odd-sized field; verify adjacent `s.pos` is untouched!
  for i in 0..s.buf.len {
    s.buf[i] = (i & 255) as u8
  }
  s.small = [10, 20, 30, 40, 50]
  check s.pos == 99
  check s.small[0] == 10 && s.small[4] == 50

  // Pass s.buf as Slice<u8> and s.buf[0..16] as slice range
  check sum_bytes(s.buf) == 63 * 64 / 2
  check sum_bytes(s.buf[0..16]) == 15 * 16 / 2
  check sum_bytes(s.buf[0..s.buf.len]) == 63 * 64 / 2

  // Mutate s.state in-place via `inout s.state`!
  bump_state(inout s.state, 10)
  check s.state[0] == 110 && s.state[7] == 117
  check sum_u64_slice(s.state) == 110 + 111 + 112 + 113 + 114 + 115 + 116 + 117

  // Return `[8]u64` field by value from method!
  let dig: [8]u64 = s.digest()
  check dig[0] == 110 && dig[7] == 117

  // Nested struct with `[N]T` fields!
  let outer = Outer { inner: s, tag: 0xDEAD_BEEF }
  check outer.tag == 0xDEAD_BEEF
  check outer.inner.pos == 99
  check outer.inner.state[3] == 113
  check outer.inner.buf[15] == 15
  check outer.inner.buf.len == 64

  // `Buf<Sponge>` push, index, field read, overwrite, pop!
  provide { Alloc } {
    let mut bs = Buf<Sponge>::new()
    bs.push(Sponge::new(10))
    bs.push(Sponge::new(20))
    bs.push(Sponge::new(30))
    check bs.len == 3
    check bs[0].state[0] == 10 && bs[0].small[4] == 5 && bs[0].pos == 99
    check bs[1].state[7] == 27 && bs[1].pos == 99
    check bs[2].state[0] == 30

    let copied = bs[1]
    check copied.state[0] == 20 && copied.small[2] == 3 && copied.pos == 99

    bs[0] = Sponge::new(500)
    check bs[0].state[0] == 500 && bs[1].state[0] == 20 && bs[2].state[0] == 30

    let popped = bs.pop()
    check popped.state[0] == 30 && popped.pos == 99
    check bs.len == 2
    bs.free()
  }
}
"#;
    let prog = load_inline_program("struct_arr_fields", src);
    run_program_all_backends("struct_arr_fields", &prog);
}

#[test]
fn fmt_array_literals_and_const_tables_idempotent() {
    let cases = [
        // Single-line const & local array literals with ugly spacing
        "const   A : [ 4 ] u32 = [ 1 , 2 , 3 , 4 ]\n\nfn f() -> [3]i32 {\nlet x=[  -1,  0 ,  42 ]\nx\n}\n",
        // Multi-line table with trailing comma
        "const TABLE: [8]u32 = [\n0x1111,0x2222,0x3333,0x4444,\n0x5555,0x6666,0x7777,0x8888,\n]\n",
        // Struct with [N]T fields & literal init
        "struct S {\narr: [4]u32,\nbuf: [16]u8,\n}\n\nfn mk() -> S {\nS { arr: [1, 2, 3, 4], buf: [0; 16] }\n}\n",
    ];
    for (idx, raw) in cases.iter().enumerate() {
        let once = format_source(raw).unwrap_or_else(|d| panic!("case {idx} fmt 1 failed: {d:?}"));
        let twice = format_source(&once).unwrap_or_else(|d| panic!("case {idx} fmt 2 failed: {d:?}"));
        assert_eq!(once, twice, "case {idx} format not idempotent!\n--- once ---\n{once}\n--- twice ---\n{twice}");
    }

    // Verify canonical spacing on single-line array literal
    let f0 = format_source(cases[0]).unwrap();
    assert!(f0.contains("const A: [4]u32 = [1, 2, 3, 4]"), "got:\n{f0}");
    assert!(f0.contains("let x = [-1, 0, 42]"), "got:\n{f0}");

    // Verify multi-line const table indentation
    let f1 = format_source(cases[1]).unwrap();
    assert!(
        f1.contains("const TABLE: [8]u32 = [\n  0x1111, 0x2222, 0x3333, 0x4444,\n  0x5555, 0x6666, 0x7777, 0x8888,\n]"),
        "got:\n{f1}"
    );

    // Verify std/hash.fl itself formats idempotently
    let hash_src = std::fs::read_to_string(std_dir().join("hash.fl")).expect("read std/hash.fl");
    let hash_fmt = format_source(&hash_src).expect("format std/hash.fl");
    assert_eq!(hash_src, hash_fmt, "std/hash.fl must stay canonically formatted");
}

#[test]
fn negative_array_literal_and_struct_field_diagnostics() {
    assert_check_error(
        "neg_len_mismatch_let",
        "fn f() {\n  let a: [3]u32 = [1, 2]\n}\n",
        "F201",
        "expected `3`",
    );
    assert_check_error(
        "neg_len_mismatch_const",
        "const K: [4]u32 = [1, 2, 3, 4, 5]\n",
        "F201",
        "expected `4`",
    );
    assert_check_error(
        "neg_len_mismatch_struct",
        "struct S { a: [3]u32 }\nfn f() -> S { S { a: [1, 2] } }\n",
        "F201",
        "expected `3`",
    );
    assert_check_error(
        "neg_elem_ty_annotated",
        "fn f() {\n  let a: [3]u32 = [1, true, 3]\n}\n",
        "F201",
        "expects `u32`",
    );
    assert_check_error(
        "neg_elem_ty_inferred",
        "fn f() {\n  let a = [1, true]\n}\n",
        "F201",
        "type mismatch",
    );
    assert_check_error(
        "neg_empty_array_lit",
        "fn f() {\n  let a = []\n}\n",
        "F201",
        "empty array literal",
    );
    assert_check_error(
        "neg_const_oob_f301",
        "const K: [4]u32 = [1, 2, 3, 4]\nfn f(i: usize) -> u32 { K[i] }\n",
        "F301",
        "not proven `< 4`",
    );
    assert_check_error(
        "neg_struct_arr_oob_f301",
        "struct S { buf: [8]u8 }\nfn f(s: S, i: usize) -> u8 { s.buf[i] }\n",
        "F301",
        "not proven `< 8`",
    );
    assert_check_error(
        "neg_struct_arr_immut_f220",
        "struct S { buf: [8]u8 }\nfn f(s: S) { s.buf[0] = 1 }\n",
        "F220",
        "immutable",
    );
}
