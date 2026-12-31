#![forbid(unsafe_code)]
//! Regression & mutation test suite for `packages/safetensors/safetensors.fl`:
//!   1. Strict proof & source-bound `flint-check-proof` verification of `st_parse_dec_u64_val`
//!      (exact base-10 value when valid & fitting in `u64`, and `0` otherwise) and the
//!      byte-exact `shape` array verifiers (`st_verify_shape_*`).
//!   2. Positive & negative runtime tests on valid/invalid Safetensors files (0D, 1D, 2D, 4D,
//!      large `u64::MAX` dimensions, whitespace, leading zeros, overflow, trailing/bad commas,
//!      non-digit bytes).
//!   3. Negative prover + source-bound checker mutation tests on both `st_parse_dec_u64_val`
//!      and `st_verify_shape_*`, asserting BOTH `flint check --strict-termination` AND
//!      `flint-check-proof --source --strict-termination` reject every mutant.

use flint_arm64::compile_ssa_arm64;
use flint_check::check_for_target;
use flint_core::TargetConfig;
use flint_ir::lower_to_ssa_with_tests_for_target;
use flint_syntax::load_program;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static TMP_ID: AtomicUsize = AtomicUsize::new(0);

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn flint_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_flint"))
}

fn check_proof_bin() -> PathBuf {
    let mut p = flint_bin();
    p.set_file_name("flint-check-proof");
    assert!(
        p.exists(),
        "flint-check-proof binary missing at `{}` (build with `cargo build --release --bin flint-check-proof`)",
        p.display()
    );
    p
}

fn unique_tmp_dir(tag: &str) -> PathBuf {
    let id = TMP_ID.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!(
        "flint_st_item5_{tag}_{}_{}",
        std::process::id(),
        id
    ));
    let _ = std::fs::create_dir_all(&d);
    d
}

fn emit_valid_trace_for_src(tag: &str, src: &str) -> (PathBuf, PathBuf) {
    let dir = unique_tmp_dir(tag);
    let fl_path = dir.join("valid.fl");
    let trace_path = dir.join("valid.trace.json");
    std::fs::write(&fl_path, src).expect("write valid baseline");
    let out = Command::new(flint_bin())
        .current_dir(repo_root())
        .env("FLINT_PROOF_JOBS", "4")
        .args([
            "explain",
            "--proof",
            "--strict-termination",
            "--emit-proof-trace",
            trace_path.to_str().unwrap(),
            fl_path.to_str().unwrap(),
        ])
        .output()
        .expect("run flint explain --emit-proof-trace");
    assert!(
        out.status.success(),
        "[{tag}] valid baseline explain failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let chk = Command::new(check_proof_bin())
        .current_dir(repo_root())
        .env("FLINT_PROOF_JOBS", "4")
        .args([
            "--source",
            fl_path.to_str().unwrap(),
            "--strict-termination",
            trace_path.to_str().unwrap(),
        ])
        .output()
        .expect("run flint-check-proof on valid baseline");
    assert!(
        chk.status.success(),
        "[{tag}] valid baseline flint-check-proof failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&chk.stdout),
        String::from_utf8_lossy(&chk.stderr)
    );
    (dir, trace_path)
}

fn assert_mutant_rejected_by_flint_check_and_check_proof(
    name: &str,
    mutated_src: &str,
    valid_trace_path: &Path,
) {
    let dir = unique_tmp_dir(name);
    let mut_fl = dir.join("mutated.fl");
    std::fs::write(&mut_fl, mutated_src).expect("write mutated source");

    // 1. `flint check --strict-termination` must reject the mutant with F401
    let chk_cli = Command::new(flint_bin())
        .current_dir(repo_root())
        .env("FLINT_PROOF_JOBS", "2")
        .args(["check", "--strict-termination", mut_fl.to_str().unwrap()])
        .output()
        .expect("run flint check --strict-termination");
    let cli_out = format!(
        "{}\n{}",
        String::from_utf8_lossy(&chk_cli.stdout),
        String::from_utf8_lossy(&chk_cli.stderr)
    );
    assert!(
        !chk_cli.status.success() && cli_out.contains("F401"),
        "[{name}] expected `flint check --strict-termination` to fail with F401, got exit={:?}:\n{cli_out}",
        chk_cli.status.code()
    );

    // 2. Standalone `flint-check-proof --source --strict-termination` must reject mutated source against valid trace
    let chk_proof = Command::new(check_proof_bin())
        .current_dir(repo_root())
        .env("FLINT_PROOF_JOBS", "2")
        .args([
            "--source",
            mut_fl.to_str().unwrap(),
            "--strict-termination",
            valid_trace_path.to_str().unwrap(),
        ])
        .output()
        .expect("run flint-check-proof on mutated source");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        !chk_proof.status.success(),
        "[{name}] standalone `flint-check-proof --source --strict-termination` unexpectedly accepted mutant!\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&chk_proof.stdout),
        String::from_utf8_lossy(&chk_proof.stderr)
    );
}

#[test]
fn safetensors_item5_strict_proof_and_check_proof() {
    let root = repo_root();
    let dir = unique_tmp_dir("strict_st");
    let trace_path = dir.join("safetensors.trace.json");

    let explain = Command::new(flint_bin())
        .current_dir(&root)
        .env("FLINT_PROOF_JOBS", "4")
        .args([
            "explain",
            "--proof",
            "--strict-termination",
            "--emit-proof-trace",
            trace_path.to_str().unwrap(),
            "packages/safetensors/safetensors.fl",
        ])
        .output()
        .expect("run flint explain on safetensors.fl");
    let exp_stdout = String::from_utf8_lossy(&explain.stdout);
    let exp_stderr = String::from_utf8_lossy(&explain.stderr);
    assert!(
        explain.status.success(),
        "flint explain failed:\nstdout:\n{exp_stdout}\nstderr:\n{exp_stderr}"
    );
    assert!(
        exp_stdout.contains("Axioms / Unchecked: 0 sorry, 0 Unsafe, 0 @trusted"),
        "expected 0 sorry / 0 Unsafe / 0 @trusted:\n{exp_stdout}"
    );
    let combined_exp = format!("{exp_stdout}\n{exp_stderr}");
    let w401_count = combined_exp.matches("warning[W401]").count();
    assert!(
        w401_count <= 1,
        "expected no new W401 regressions (<= 1 pre-existing on st_parse_dec_exact), got {w401_count}:\n{exp_stderr}"
    );

    let chk = Command::new(check_proof_bin())
        .current_dir(&root)
        .env("FLINT_PROOF_JOBS", "4")
        .args([
            "--source",
            "packages/safetensors/safetensors.fl",
            "--strict-termination",
            trace_path.to_str().unwrap(),
        ])
        .output()
        .expect("run flint-check-proof on safetensors.fl");
    let chk_stdout = String::from_utf8_lossy(&chk.stdout);
    let chk_stderr = String::from_utf8_lossy(&chk.stderr);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        chk.status.success(),
        "flint-check-proof failed:\nstdout:\n{chk_stdout}\nstderr:\n{chk_stderr}"
    );
    assert!(
        chk_stdout.contains("OK (source-bound):"),
        "expected OK (source-bound):\n{chk_stdout}"
    );
    for fn_name in [
        "st_scan_dec_span_end(",
        "st_parse_dec_u64_ok(",
        "st_parse_dec_u64_val(",
        "st_verify_shape_empty_bytes(",
        "st_verify_shape_1d_bytes(",
        "st_verify_shape_2d_bytes(",
        "st_verify_shape_dim_digits(",
        "st_verify_dec_val_only(",
        "st_verify_shape_dim_vals(",
        "st_verify_shape_commas(",
        "st_verify_shape_bytes(",
    ] {
        assert!(
            chk_stdout.contains(fn_name),
            "missing source-bound proof for `{fn_name}` in check-proof output:\n{chk_stdout}"
        );
    }
    assert!(
        !chk_stdout.contains("result <= 18446744073709551615"),
        "vacuous `result <= u64::MAX` contract must not remain in safetensors.fl"
    );
}

#[test]
fn safetensors_item5_runtime_positive_and_negative_shapes_and_dec() {
    let root = repo_root();
    let dir = unique_tmp_dir("runtime");
    let st_abs = root.join("packages/safetensors/safetensors.fl");
    let test_fl = dir.join("st_shape_runtime_test.fl");

    let src = format!(
        r#"use "{st_path}"

fn make_st_file(hdr: Slice<u8>, payload_len: usize) -> Buf<u8> with {{ Alloc }} {{
  let hlen: u64 = hdr.len as u64
  let mut b = BufU8::with_cap(8 + hdr.len + payload_len)
  b.push((hlen & 255) as u8)
  b.push(((hlen >> 8) & 255) as u8)
  b.push(((hlen >> 16) & 255) as u8)
  b.push(((hlen >> 24) & 255) as u8)
  b.push(((hlen >> 32) & 255) as u8)
  b.push(((hlen >> 40) & 255) as u8)
  b.push(((hlen >> 48) & 255) as u8)
  b.push(((hlen >> 56) & 255) as u8)
  b.extend_slice(hdr)
  let mut i: usize = 0
  while i < payload_len {{
    b.push((i & 255) as u8)
    i = i + 1
  }}
  b
}}

test "dec_u64_val_and_ok_exact_semantics" {{
  // Valid canonical decimals including 0 and u64::MAX boundary
  assert st_parse_dec_u64_ok("0", 0) == 1
  assert st_parse_dec_u64_val("0", 0) == 0

  assert st_parse_dec_u64_ok("12345,99", 0) == 1
  assert st_parse_dec_u64_val("12345,99", 0) == 12345

  assert st_parse_dec_u64_ok("18446744073709551610", 0) == 1
  assert st_parse_dec_u64_val("18446744073709551610", 0) == 18446744073709551610

  assert st_parse_dec_u64_ok("18446744073709551615]", 0) == 1
  assert st_parse_dec_u64_val("18446744073709551615]", 0) == 18446744073709551615

  // Invalid / overflowing inputs must return ok=0 and val=0
  assert st_parse_dec_u64_ok("18446744073709551616", 0) == 0
  assert st_parse_dec_u64_val("18446744073709551616", 0) == 0

  assert st_parse_dec_u64_ok("99999999999999999999", 0) == 0
  assert st_parse_dec_u64_val("99999999999999999999", 0) == 0

  assert st_parse_dec_u64_ok("01", 0) == 0
  assert st_parse_dec_u64_val("01", 0) == 0

  assert st_parse_dec_u64_ok("00", 0) == 0
  assert st_parse_dec_u64_val("00", 0) == 0

  assert st_parse_dec_u64_ok("", 0) == 0
  assert st_parse_dec_u64_val("", 0) == 0

  assert st_parse_dec_u64_ok("abc", 0) == 0
  assert st_parse_dec_u64_val("abc", 0) == 0

  assert st_parse_dec_u64_ok("-5", 0) == 0
  assert st_parse_dec_u64_val("-5", 0) == 0
}}

test "positive_valid_shapes_fast_and_slow_paths" {{
  provide {{ Alloc }} {{
  // 1. 0D scalar `[]` (compact fast path)
  let b0 = make_st_file("{{\"s\":{{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[0,4]}}}}", 4)
  let st0 = st_parse(b0.slice(0, b0.len))
  assert st0.valid
  assert st0.count == 1
  let info0 = st_find(st0, "s")
  assert info0.ok && info0.ndim == 0 && st_tensor_numel(st0, info0) == 1
  st_free(move st0)
  b0.free()

  // 2. 0D scalar with whitespace `[ \t\n ]` (slow path)
  let b0w = make_st_file("{{ \"s\" : {{ \"dtype\" : \"F32\" , \"shape\" : [ \t\n ] , \"data_offsets\" : [ 0 , 4 ] }} }}", 4)
  let st0w = st_parse(b0w.slice(0, b0w.len))
  assert st0w.valid && st0w.count == 1
  let info0w = st_find(st0w, "s")
  assert info0w.ok && info0w.ndim == 0
  st_free(move st0w)
  b0w.free()

  // 3. 1D `[0]` (zero-sized tensor, compact fast path)
  let b1z = make_st_file("{{\"z\":{{\"dtype\":\"F32\",\"shape\":[0],\"data_offsets\":[0,0]}}}}", 0)
  let st1z = st_parse(b1z.slice(0, b1z.len))
  assert st1z.valid && st1z.count == 1
  let info1z = st_find(st1z, "z")
  assert info1z.ok && info1z.ndim == 1 && info1z.dim0 == 0
  st_free(move st1z)
  b1z.free()

  // 4. 1D `[12345]` (U8, 12345 bytes, compact fast path)
  let b1 = make_st_file("{{\"v\":{{\"dtype\":\"U8\",\"shape\":[12345],\"data_offsets\":[0,12345]}}}}", 12345)
  let st1 = st_parse(b1.slice(0, b1.len))
  assert st1.valid && st1.count == 1
  let info1 = st_find(st1, "v")
  assert info1.ok && info1.ndim == 1 && info1.dim0 == 12345
  st_free(move st1)
  b1.free()

  // 5. 2D `[3,4]` (fast path)
  let b2 = make_st_file("{{\"m\":{{\"dtype\":\"U8\",\"shape\":[3,4],\"data_offsets\":[0,12]}}}}", 12)
  let st2 = st_parse(b2.slice(0, b2.len))
  assert st2.valid && st2.count == 1
  let info2 = st_find(st2, "m")
  assert info2.ok && info2.ndim == 2 && info2.dim0 == 3 && info2.dim1 == 4
  st_free(move st2)
  b2.free()

  // 6. 4D `[2, 3, 4, 5]` with whitespace (slow path + `st_verify_shape_bytes`)
  let b4 = make_st_file("{{\"t\":{{\"dtype\":\"U8\",\"shape\": [ 2 , \t 3 ,\n 4 ,  5 ],\"data_offsets\":[0,120]}}}}", 120)
  let st4 = st_parse(b4.slice(0, b4.len))
  assert st4.valid && st4.count == 1
  let info4 = st_find(st4, "t")
  assert info4.ok && info4.ndim == 4
  assert st_shape_dim(st4, info4, 0) == 2
  assert st_shape_dim(st4, info4, 1) == 3
  assert st_shape_dim(st4, info4, 2) == 4
  assert st_shape_dim(st4, info4, 3) == 5
  st_free(move st4)
  b4.free()

  // 7. Large u64 values (`u64::MAX` in 20-digit slow path, zero total elements)
  let bbig = make_st_file("{{\"big\":{{\"dtype\":\"U8\",\"shape\":[18446744073709551615,0],\"data_offsets\":[0,0]}}}}", 0)
  let stbig = st_parse(bbig.slice(0, bbig.len))
  assert stbig.valid && stbig.count == 1
  let infobig = st_find(stbig, "big")
  assert infobig.ok && infobig.ndim == 2
  assert st_shape_dim(stbig, infobig, 0) == 18446744073709551615
  assert st_shape_dim(stbig, infobig, 1) == 0
  st_free(move stbig)
  bbig.free()
  }}
}}

test "negative_invalid_shapes_rejected" {{
  provide {{ Alloc }} {{
  // Leading zero `[01]` (compact fast path falls back to slow path -> rejected)
  let b_lz1 = make_st_file("{{\"a\":{{\"dtype\":\"U8\",\"shape\":[01],\"data_offsets\":[0,1]}}}}", 1)
  let st_lz1 = st_parse(b_lz1.slice(0, b_lz1.len))
  assert !st_lz1.valid
  st_free(move st_lz1)
  b_lz1.free()

  // Leading zero `[ 01 ]` (spaced slow path)
  let b_lz2 = make_st_file("{{\"a\":{{\"dtype\":\"U8\",\"shape\": [ 01 ] ,\"data_offsets\":[0,1]}}}}", 1)
  let st_lz2 = st_parse(b_lz2.slice(0, b_lz2.len))
  assert !st_lz2.valid
  st_free(move st_lz2)
  b_lz2.free()

  // Leading zero in 2nd dim `[2,03]`
  let b_lz3 = make_st_file("{{\"a\":{{\"dtype\":\"U8\",\"shape\":[2,03],\"data_offsets\":[0,6]}}}}", 6)
  let st_lz3 = st_parse(b_lz3.slice(0, b_lz3.len))
  assert !st_lz3.valid
  st_free(move st_lz3)
  b_lz3.free()

  // Overflow `[18446744073709551616]` and `[18446744073709551616,0]`
  let b_ov1 = make_st_file("{{\"a\":{{\"dtype\":\"U8\",\"shape\":[18446744073709551616],\"data_offsets\":[0,0]}}}}", 0)
  let st_ov1 = st_parse(b_ov1.slice(0, b_ov1.len))
  assert !st_ov1.valid
  st_free(move st_ov1)
  b_ov1.free()

  let b_ov2 = make_st_file("{{\"a\":{{\"dtype\":\"U8\",\"shape\":[18446744073709551616,0],\"data_offsets\":[0,0]}}}}", 0)
  let st_ov2 = st_parse(b_ov2.slice(0, b_ov2.len))
  assert !st_ov2.valid
  st_free(move st_ov2)
  b_ov2.free()

  // Trailing comma `[2,]` and `[ 2 , ]`
  let b_tc1 = make_st_file("{{\"a\":{{\"dtype\":\"U8\",\"shape\":[2,],\"data_offsets\":[0,2]}}}}", 2)
  let st_tc1 = st_parse(b_tc1.slice(0, b_tc1.len))
  assert !st_tc1.valid
  st_free(move st_tc1)
  b_tc1.free()

  let b_tc2 = make_st_file("{{\"a\":{{\"dtype\":\"U8\",\"shape\": [ 2 , ] ,\"data_offsets\":[0,2]}}}}", 2)
  let st_tc2 = st_parse(b_tc2.slice(0, b_tc2.len))
  assert !st_tc2.valid
  st_free(move st_tc2)
  b_tc2.free()

  // Double comma `[2,,3]` and leading comma `[,2]`
  let b_dc = make_st_file("{{\"a\":{{\"dtype\":\"U8\",\"shape\":[2,,3],\"data_offsets\":[0,6]}}}}", 6)
  let st_dc = st_parse(b_dc.slice(0, b_dc.len))
  assert !st_dc.valid
  st_free(move st_dc)
  b_dc.free()

  let b_lc = make_st_file("{{\"a\":{{\"dtype\":\"U8\",\"shape\":[,2],\"data_offsets\":[0,2]}}}}", 2)
  let st_lc = st_parse(b_lc.slice(0, b_lc.len))
  assert !st_lc.valid
  st_free(move st_lc)
  b_lc.free()

  // Non-digit bytes `[2a]`, `[2, 3b]`, `[-1]`
  let b_nd1 = make_st_file("{{\"a\":{{\"dtype\":\"U8\",\"shape\":[2a],\"data_offsets\":[0,2]}}}}", 2)
  let st_nd1 = st_parse(b_nd1.slice(0, b_nd1.len))
  assert !st_nd1.valid
  st_free(move st_nd1)
  b_nd1.free()

  let b_nd2 = make_st_file("{{\"a\":{{\"dtype\":\"U8\",\"shape\":[2, 3b],\"data_offsets\":[0,6]}}}}", 6)
  let st_nd2 = st_parse(b_nd2.slice(0, b_nd2.len))
  assert !st_nd2.valid
  st_free(move st_nd2)
  b_nd2.free()

  let b_neg = make_st_file("{{\"a\":{{\"dtype\":\"U8\",\"shape\":[-1],\"data_offsets\":[0,0]}}}}", 0)
  let st_neg = st_parse(b_neg.slice(0, b_neg.len))
  assert !st_neg.valid
  st_free(move st_neg)
  b_neg.free()
  }}
}}

test "direct_shape_bytes_verifier_rejects_mismatched_values" {{
  provide {{ Alloc }} {{
  let hdr = "[12, 345]"
  let mut los = BufU64::new()
  let mut his = BufU64::new()
  let mut dims = BufU64::new()
  let mut commas = BufU64::new()
  los.push(1)
  his.push(3)
  los.push(5)
  his.push(8)
  dims.push(12)
  dims.push(345)
  commas.push(3)

  assert st_verify_shape_bytes(hdr, 0, los.slice(0, los.len), his.slice(0, his.len), dims.slice(0, dims.len), commas.slice(0, commas.len), 8) == 1

  // Tampered dimension value (346 != 345) must be rejected
  if 1 < dims.len {{
    dims[1] = 346
  }}
  assert st_verify_shape_bytes(hdr, 0, los.slice(0, los.len), his.slice(0, his.len), dims.slice(0, dims.len), commas.slice(0, commas.len), 8) == 0

  // Restore value, tamper comma position -> rejected
  if 1 < dims.len {{
    dims[1] = 345
  }}
  if 0 < commas.len {{
    commas[0] = 4
  }}
  assert st_verify_shape_bytes(hdr, 0, los.slice(0, los.len), his.slice(0, his.len), dims.slice(0, dims.len), commas.slice(0, commas.len), 8) == 0

  los.free()
  his.free()
  dims.free()
  commas.free()
  }}
}}
"#,
        st_path = st_abs.to_string_lossy()
    );
    std::fs::write(&test_fl, &src).expect("write runtime test file");

    let std_dir = root.join("std");
    let prog = load_program(&test_fl, Some(&std_dir)).expect("load runtime test program");
    let arm_t = TargetConfig::arm64();
    let checked = check_for_target(&prog, arm_t).expect("check runtime test program");
    assert_eq!(checked.unsafe_blocks, 0);
    let ssa = lower_to_ssa_with_tests_for_target(&prog, &checked, 1, arm_t)
        .expect("lower runtime test program");
    assert_eq!(ssa.test_names.len(), 4, "expected 4 runtime test cases");
    let art = compile_ssa_arm64(&ssa, "st_item5_runtime").expect("compile arm64 runtime test");
    let bin = dir.join("st_item5_runtime_bin");
    std::fs::write(&bin, &art.binary).expect("write runtime test binary");
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755))
        .expect("chmod +x runtime test binary");
    let out = Command::new(&bin).output().expect("exec runtime test binary");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        out.status.success(),
        "ARM64 safetensors runtime tests failed (exit {:?}):\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn safetensors_item5_dec_and_shape_mutants_rejected() {
    let root = repo_root();
    let st_src = std::fs::read_to_string(root.join("packages/safetensors/safetensors.fl"))
        .expect("read safetensors.fl");

    let extract_fn = |sig: &str| -> String {
        let start = st_src
            .find(sig)
            .unwrap_or_else(|| panic!("missing `{sig}` in safetensors.fl"));
        let rest = &st_src[start..];
        let end = rest
            .find("\n} proof {\n  omega\n}")
            .unwrap_or_else(|| panic!("missing proof end for `{sig}`"));
        rest[..end + "\n} proof {\n  omega\n}".len()].to_string()
    };
    let extract_spec = |sig: &str| -> String {
        let start = st_src
            .find(sig)
            .unwrap_or_else(|| panic!("missing `{sig}` in safetensors.fl"));
        let rest = &st_src[start..];
        let end = rest
            .find("\n}\n")
            .unwrap_or_else(|| panic!("missing spec end for `{sig}`"));
        rest[..end + 2].to_string()
    };

    let spec_digits = extract_spec("pub spec fn st_dec_digits_val(");
    let spec_span_end = extract_spec("pub spec fn st_dec_span_end(");

    let fn_ws = extract_fn("fn st_skip_ws_slow(");
    let fn_fits = extract_fn("pub fn st_dec_fits_u64(");
    let fn_dec_exact = extract_fn("pub fn st_parse_dec_exact(");
    let fn_scan_span = extract_fn("pub fn st_scan_dec_span_end(");
    let fn_dec_val = extract_fn("pub fn st_parse_dec_u64_val(");
    let fn_dec_field = extract_fn("pub fn st_verify_dec_field_bytes(");
    let fn_offsets = extract_fn("pub fn st_verify_data_offsets_bytes(");
    let fn_shape_empty = extract_fn("pub fn st_verify_shape_empty_bytes(");
    let fn_shape_1d = extract_fn("pub fn st_verify_shape_1d_bytes(");
    let fn_shape_2d = extract_fn("pub fn st_verify_shape_2d_bytes(");
    let fn_shape_digits = extract_fn("pub fn st_verify_shape_dim_digits(");
    let fn_dec_val_only = extract_fn("pub fn st_verify_dec_val_only(");
    let fn_shape_vals = extract_fn("pub fn st_verify_shape_dim_vals(");
    let fn_shape_commas = extract_fn("pub fn st_verify_shape_commas(");
    let fn_shape_bytes = extract_fn("pub fn st_verify_shape_bytes(");

    let mod_dec_val = format!(
        "{spec_digits}\n\n{spec_span_end}\n\n{fn_fits}\n\n{fn_dec_exact}\n\n{fn_scan_span}\n\n{fn_dec_val}\n"
    );
    let mod_shape = format!(
        "{fn_ws}\n\n{spec_digits}\n\n{fn_dec_field}\n\n{fn_offsets}\n\n{fn_shape_empty}\n\n{fn_shape_1d}\n\n{fn_shape_2d}\n\n{fn_shape_digits}\n\n{fn_dec_val_only}\n\n{fn_shape_vals}\n\n{fn_shape_commas}\n\n{fn_shape_bytes}\n"
    );

    type MutantCase = (&'static str, &'static str, &'static str);
    let groups: Vec<(&str, String, Vec<MutantCase>)> = vec![
        (
            "item5_dec_val",
            mod_dec_val,
            vec![
                (
                    "dec_val_return_zero_unconditionally",
                    "  st_parse_dec_exact(xs, start, len)\n} proof {",
                    "  0\n} proof {",
                ),
                (
                    "dec_val_wrong_base10_to_base9",
                    "    acc = acc * 10 + d\n    k = k + 1\n  }\n  let last_d",
                    "    acc = acc * 9 + d\n    k = k + 1\n  }\n  let last_d",
                ),
                (
                    "dec_val_ascii_48_to_49",
                    "  let last_d: u64 = (xs[lo + len - 1] - 48) as u64",
                    "  let last_d: u64 = (xs[lo + len - 1] - 49) as u64",
                ),
                (
                    "dec_val_return_1_on_overflow",
                    "  if st_dec_fits_u64(xs, start, len) == 0 {\n    return 0\n  }",
                    "  if st_dec_fits_u64(xs, start, len) == 0 {\n    return 1\n  }",
                ),
                (
                    "dec_val_return_1_on_oob_start",
                    "  if start >= xs.len {\n    return 0\n  }\n  let first = xs[start]",
                    "  if start >= xs.len {\n    return 1\n  }\n  let first = xs[start]",
                ),
                (
                    "dec_val_return_1_on_leading_zero",
                    "    if nxt >= 48 && nxt <= 57 {\n      return 0\n    }\n  }\n  let end = st_scan_dec_span_end",
                    "    if nxt >= 48 && nxt <= 57 {\n      return 1\n    }\n  }\n  let end = st_scan_dec_span_end",
                ),
            ],
        ),
        (
            "item5_shape_bytes",
            mod_shape,
            vec![
                (
                    "shape_bytes_skip_decimal_vals_check",
                    "  if st_verify_shape_dim_vals(header, dim_los, dim_his, dims) == 0 {\n    return 0\n  }",
                    "  let _ = dims.len",
                ),
                (
                    "shape_bytes_drop_open_bracket",
                    "  if header[open_br] != 91 || header[close_br] != 93 {\n    return 0\n  }\n  if st_verify_shape_dim_digits",
                    "  if header[close_br] != 93 {\n    return 0\n  }\n  if st_verify_shape_dim_digits",
                ),
                (
                    "shape_bytes_drop_close_bracket",
                    "  if header[open_br] != 91 || header[close_br] != 93 {\n    return 0\n  }\n  if st_verify_shape_dim_digits",
                    "  if header[open_br] != 91 {\n    return 0\n  }\n  if st_verify_shape_dim_digits",
                ),
                (
                    "shape_commas_drop_comma_byte_check",
                    "    if header[cpos] != 44 {\n      return 0\n    }",
                    "    let _ = cpos",
                ),
                (
                    "shape_1d_skip_dec_field_bytes",
                    "  if st_verify_dec_field_bytes(header, d0_lo, d0_hi, d0_val) == 0 {\n    return 0\n  }",
                    "  let _ = d0_val",
                ),
                (
                    "shape_empty_skip_ws_check",
                    "  if st_skip_ws_slow(header, open_br + 1) != close_br {\n    return 0\n  }\n  1\n} proof {\n  omega\n}\n\npub fn st_verify_shape_1d_bytes(",
                    "  let _ = close_br\n  1\n} proof {\n  omega\n}\n\npub fn st_verify_shape_1d_bytes(",
                ),
            ],
        ),
    ];

    for (tag, base_src, muts) in &groups {
        let (valid_dir, valid_trace) = emit_valid_trace_for_src(tag, base_src);
        let m_idx = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| loop {
                    let i = m_idx.fetch_add(1, Ordering::Relaxed);
                    if i >= muts.len() {
                        break;
                    }
                    let (name, from, to) = muts[i];
                    assert!(
                        base_src.contains(from),
                        "[{name}] mutation pattern not found in `{tag}`: {from}"
                    );
                    let mutated = base_src.replacen(from, to, 1);
                    assert_mutant_rejected_by_flint_check_and_check_proof(
                        name,
                        &mutated,
                        &valid_trace,
                    );
                });
            }
        });
        let _ = std::fs::remove_dir_all(&valid_dir);
    }
}
