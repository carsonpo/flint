#![forbid(unsafe_code)]
//! End-to-end verification, negative prover soundness, cross-target execution, and Python `--emit py`
//! integration tests for `packages/verified_weights/` (Verified Zero-Copy Safetensors + GGUF v2/v3).

mod common;
use common::X86_HOST;
use flint_arm64::compile_ssa_arm64;
use flint_check::check_for_target;
use flint_core::{SimdWidth, TargetConfig};
use flint_ir::lower_to_ssa_with_tests_for_target;
use flint_proof::{verify_program, verify_program_with_options, VerifyOptions};
use flint_syntax::{
    load_program, parse, BinOp, Block, Expr, ExprKind, FnDecl, Item, LValue, Program, Stmt,
};
use flint_wasm::compile_wasm;
use flint_x86_64::compile_ssa_x86_64;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

static TMP_ID: AtomicUsize = AtomicUsize::new(0);

fn assert_valid_elf64_x86_64(tag: &str, elf_bytes: &[u8]) {
    assert!(elf_bytes.len() >= 20, "[{tag}] ELF64 binary too short");
    assert_eq!(&elf_bytes[0..4], b"\x7FELF", "[{tag}] invalid ELF magic");
    assert_eq!(elf_bytes[4], 2, "[{tag}] expected ELF64 class");
    assert_eq!(
        u16::from_le_bytes([elf_bytes[18], elf_bytes[19]]),
        62,
        "[{tag}] expected EM_X86_64 (62)"
    );
}

fn hub_is_reachable() -> bool {
    static REACHABLE: OnceLock<bool> = OnceLock::new();
    *REACHABLE.get_or_init(|| {
        Command::new("ssh")
            .args(["-o", "ConnectTimeout=2", "-o", "BatchMode=yes", X86_HOST, "true"])
            .status()
            .is_ok_and(|s| s.success())
    })
}

fn docker_amd64_available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        Command::new("docker")
            .args(["info"])
            .output()
            .is_ok_and(|o| o.status.success())
    })
}

fn run_x64_live_if_available(tag: &str, elf_bytes: &[u8], allow_docker: bool) -> Option<String> {
    assert_valid_elf64_x86_64(tag, elf_bytes);
    let pid = std::process::id();
    let seq = TMP_ID.fetch_add(1, Ordering::Relaxed);

    if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        let local_p = std::env::temp_dir().join(format!("flint_vw_x64_{tag}_{pid}_{seq}.elf"));
        std::fs::write(&local_p, elf_bytes).expect("write local x86_64 elf");
        std::fs::set_permissions(&local_p, std::fs::Permissions::from_mode(0o755))
            .expect("chmod +x x86_64 elf");
        let run = Command::new(&local_p).output().expect("exec native x86_64 elf");
        let _ = std::fs::remove_file(&local_p);
        assert!(
            run.status.success(),
            "[{tag}] live native x86-64 execution failed (exit {:?}): stdout={} stderr={}",
            run.status.code(),
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr),
        );
        eprintln!("[x86-64 live via native] {tag} OK");
        return Some(String::from_utf8_lossy(&run.stdout).into_owned());
    }

    if hub_is_reachable() {
        let local_p = std::env::temp_dir().join(format!("flint_vw_x64_{tag}_{pid}_{seq}.elf"));
        let remote_p = format!("/tmp/flint_vw_x64_{tag}_{pid}_{seq}.elf");
        std::fs::write(&local_p, elf_bytes).expect("write local elf");
        let scp = Command::new("scp")
            .args([
                "-q",
                "-o",
                "BatchMode=yes",
                local_p.to_str().unwrap(),
                &format!("{X86_HOST}:{remote_p}"),
            ])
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
            String::from_utf8_lossy(&run.stderr),
        );
        eprintln!("[x86-64 live over ssh] {tag} OK");
        return Some(String::from_utf8_lossy(&run.stdout).into_owned());
    }

    if allow_docker && docker_amd64_available() {
        let work_dir = std::env::temp_dir().join(format!("flint_vw_x64_docker_{tag}_{pid}_{seq}"));
        std::fs::create_dir_all(&work_dir).expect("create docker work dir");
        let bin_p = work_dir.join("run.elf");
        std::fs::write(&bin_p, elf_bytes).expect("write docker elf");
        std::fs::set_permissions(&bin_p, std::fs::Permissions::from_mode(0o755))
            .expect("chmod +x docker elf");
        let run = Command::new("docker")
            .args([
                "run",
                "--rm",
                "--platform",
                "linux/amd64",
                "-v",
                &format!("{}:/work:ro", work_dir.display()),
                "debian:bookworm-slim",
                "/work/run.elf",
            ])
            .output()
            .expect("docker run linux/amd64");
        let _ = std::fs::remove_dir_all(&work_dir);
        assert!(
            run.status.success(),
            "[{tag}] live x86-64 execution via docker failed (exit {:?}): stdout={} stderr={}",
            run.status.code(),
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr),
        );
        eprintln!("[x86-64 live via docker] {tag} OK");
        return Some(String::from_utf8_lossy(&run.stdout).into_owned());
    }

    None
}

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
        "flint_vw_{tag}_{}_{}",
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
    std::fs::write(&fl_path, src).expect("write valid probe");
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
        "[{tag}] valid baseline explain failed:\n{}\n{}",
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
        "[{tag}] valid baseline flint-check-proof failed:\n{}\n{}",
        String::from_utf8_lossy(&chk.stdout),
        String::from_utf8_lossy(&chk.stderr)
    );
    (dir, trace_path)
}

fn assert_mutant_rejected_by_prover_and_checker(
    name: &str,
    mutated_src: &str,
    valid_trace_path: &Path,
) {
    // 1. In-process `flint_proof` must reject with F401
    let prog = parse(mutated_src).unwrap_or_else(|e| panic!("[{name}] parse failed: {e:?}"));
    let _ = check_for_target(&prog, TargetConfig::arm64())
        .unwrap_or_else(|e| panic!("[{name}] check failed: {e:?}"));
    let res = verify_program_with_options(&prog, None, VerifyOptions::default());
    assert!(
        res.is_err(),
        "[{name}] expected F401 proof rejection, but prover unexpectedly accepted!"
    );
    let errs = res.unwrap_err();
    assert!(
        errs.iter().any(|d| d.code == "F401"),
        "[{name}] expected F401 error code, got: {errs:?}"
    );

    // 2. Standalone `flint-check-proof --source --strict-termination` must reject mutated source against valid trace
    let dir = unique_tmp_dir(name);
    let mut_fl = dir.join("mutated.fl");
    std::fs::write(&mut_fl, mutated_src).expect("write mutated probe");
    let chk = Command::new(check_proof_bin())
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
        !chk.status.success(),
        "[{name}] standalone flint-check-proof unexpectedly accepted mutated source!\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&chk.stdout),
        String::from_utf8_lossy(&chk.stderr)
    );
}

#[test]
fn verified_weights_all_proofs_qed_zero_sorry_zero_unsafe() {
    let root = repo_root();
    let proofs_path = root.join("packages/verified_weights/proofs.fl");
    let std_dir = root.join("std");
    let prog = load_program(&proofs_path, Some(&std_dir)).expect("load proofs.fl");
    let checked = check_for_target(&prog, TargetConfig::arm64()).expect("check proofs.fl");
    assert_eq!(checked.unsafe_blocks, 0, "expected 0 Unsafe blocks in proofs.fl");

    let report = verify_program(&prog, None).expect("verify proofs.fl");
    assert_eq!(report.sorry_count, 0, "expected 0 sorry in proofs.fl");
    assert!(
        report.records.len() >= 38,
        "expected >= 38 [QED] items in proofs.fl, got {}",
        report.records.len()
    );
    let names: Vec<&str> = report.records.iter().map(|r| r.fn_name.as_str()).collect();
    for expected in [
        "vw_u32_le_roundtrip",
        "vw_u64_le_roundtrip",
        "vw_read_u32_le",
        "vw_read_u64_le",
        "vw_spans_pairwise_disjoint",
        "vw_zero_sized_tensor_tiling",
        "vw_sorted_keys_pairwise_unique",
        "vw_gguf_pairwise_disjoint",
        "st_verify_raw_frame",
        "st_verify_table_contiguous_disjoint",
        "st_verify_end_to_end",
        "gguf_verify_header_frame",
        "gguf_parse_nonempty_str_end",
        "gguf_parse_str_end",
        "gguf_parse_tensor_body_end",
        "gguf_parse_tensor_dim",
        "gguf_verify_tensor_dims_bytes",
        "gguf_verify_tensor_tail",
        "gguf_verify_tensor_info_bytes",
        "gguf_quant_block_elems",
        "gguf_quant_block_bytes",
        "gguf_align_offset",
        "gguf_align_idempotent_check",
        "gguf_verify_quant_row_bytes",
        "gguf_verify_table_quant_rows",
        "gguf_verify_layout_end_to_end",
    ] {
        assert!(
            names.contains(&expected),
            "missing verified proof record `{expected}` in {names:?}"
        );
    }

    // Confirm all Safetensors JSON byte-exact parser proofs are [QED] with 0 sorry and 0 Unsafe.
    let st_path = root.join("packages/safetensors/safetensors.fl");
    let st_prog = load_program(&st_path, Some(&std_dir)).expect("load safetensors.fl");
    let st_checked = check_for_target(&st_prog, TargetConfig::arm64()).expect("check safetensors.fl");
    assert_eq!(st_checked.unsafe_blocks, 0, "expected 0 Unsafe blocks in safetensors.fl");
    let st_report = verify_program(&st_prog, None).expect("verify safetensors.fl");
    assert_eq!(st_report.sorry_count, 0, "expected 0 sorry in safetensors.fl");
    let st_names: Vec<&str> = st_report.records.iter().map(|r| r.fn_name.as_str()).collect();
    for expected in [
        "dtype_bit_size",
        "st_dtype_at",
        "st_skip_ws_slow",
        "st_parse_header_frame",
        "st_scan_dec_end",
        "st_dec_fits_u64",
        "st_parse_dec_exact",
        "st_parse_dec_u64_ok",
        "st_parse_dec_u64_val",
        "st_verify_dec_field_bytes",
        "st_verify_header_open_close",
        "st_verify_key_colon_span",
        "st_verify_data_offsets_bytes",
    ] {
        assert!(
            st_names.contains(&expected),
            "missing verified Safetensors proof `{expected}` in {st_names:?}"
        );
    }

    // Confirm GGUF parser (`gguf.fl`) verifies with 0 Unsafe and 0 sorry (including `gguf_scalar_type_size`).
    let gguf_path = root.join("packages/verified_weights/gguf.fl");
    let gguf_prog = load_program(&gguf_path, Some(&std_dir)).expect("load gguf.fl");
    let gguf_checked = check_for_target(&gguf_prog, TargetConfig::arm64()).expect("check gguf.fl");
    assert_eq!(gguf_checked.unsafe_blocks, 0, "expected 0 Unsafe blocks in gguf.fl");
    let gguf_report = verify_program(&gguf_prog, None).expect("verify gguf.fl");
    assert_eq!(gguf_report.sorry_count, 0, "expected 0 sorry in gguf.fl");
    assert!(
        gguf_report.records.iter().any(|r| r.fn_name == "gguf_scalar_type_size"),
        "missing verified GGUF proof `gguf_scalar_type_size`"
    );

    // Confirm 0 Unsafe blocks across the entire py_api.fl closure (safetensors + gguf + proofs).
    let py_api_path = root.join("packages/verified_weights/py_api.fl");
    let py_prog = load_program(&py_api_path, Some(&std_dir)).expect("load py_api.fl");
    let py_checked = check_for_target(&py_prog, TargetConfig::arm64()).expect("check py_api.fl");
    assert_eq!(py_checked.unsafe_blocks, 0, "expected 0 Unsafe blocks in py_api.fl");
}

#[test]
#[ignore = "slow: verified weights negative proof mutation suite (run with -- --include-ignored)"]
fn verified_weights_negative_prover_mutations_rejected_with_f401() {
    let bad_cases = [
        (
            "wrong_gguf_magic_bytes",
            r#"
fn bad_magic(raw: Slice<u8>) -> u64
  ensures (result == 1) => (raw.len >= 24 && raw[0] == 71 && raw[1] == 71 && raw[2] == 85 && raw[3] == 70)
{
  if raw.len < 24 { return 0 }
  if raw.load_u32_le(0) != 1179993928 { return 0 }
  1
} proof {
  omega
}
"#,
        ),
        (
            "missing_hdr_len_overflow_check",
            r#"
fn bad_frame(raw: Slice<u8>) -> u64
  ensures (result == 1) => (raw.len >= 8 && 8 + raw.load_u64_le(0) <= raw.len)
{
  if raw.len < 8 { return 0 }
  let hdr_len = raw.load_u64_le(0)
  if hdr_len > 104857600 { return 0 }
  1
} proof {
  omega
}
"#,
        ),
        (
            "missing_gguf_row_divisibility",
            r#"
fn bad_row_div(dim0: u64, block_elems: u64) -> u64
  ensures (result == 1) => (block_elems >= 1 && dim0 % block_elems == 0)
{
  if block_elems == 0 { return 0 }
  1
} proof {
  omega
}
"#,
        ),
        (
            "missing_gguf_alignment_guarantee",
            r#"
fn bad_align(pos: u64, align: u64) -> u64
  requires align >= 1 && pos <= 18446744073709551615 - align
  ensures result % align == 0
{
  pos + 1
} proof {
  omega
}
"#,
        ),
    ];

    for (name, src) in bad_cases {
        let prog = parse(src).unwrap_or_else(|e| panic!("[{name}] parse failed: {e:?}"));
        let _ = check_for_target(&prog, TargetConfig::arm64())
            .unwrap_or_else(|e| panic!("[{name}] check failed: {e:?}"));
        let res = flint_proof::verify_program_with_options(&prog, None, VerifyOptions::default());
        assert!(
            res.is_err(),
            "[{name}] expected F401 proof rejection, but prover unexpectedly accepted!"
        );
        let errs = res.unwrap_err();
        assert!(
            errs.iter().any(|d| d.code == "F401"),
            "[{name}] expected F401 error code, got: {errs:?}"
        );
    }
}

#[test]
fn verified_weights_cross_target_arm64_wasm32_and_x86_64() {
    let root = repo_root();
    let test_fl = root.join("packages/verified_weights/tests.fl");
    let std_dir = root.join("std");
    let prog = load_program(&test_fl, Some(&std_dir)).expect("load tests.fl");

    // 1. ARM64 live execution
    let arm_t = TargetConfig::arm64();
    let checked_arm = check_for_target(&prog, arm_t).expect("check arm64");
    assert_eq!(checked_arm.unsafe_blocks, 0);
    let ssa_arm = lower_to_ssa_with_tests_for_target(&prog, &checked_arm, 1, arm_t).expect("lower arm64");
    assert_eq!(ssa_arm.test_names.len(), 4, "expected 4 verified_weights test cases");
    let art_arm = compile_ssa_arm64(&ssa_arm, "vw_tests").expect("compile arm64");
    let bin = std::env::temp_dir().join(format!("flint_vw_tests_arm64_{}", std::process::id()));
    std::fs::write(&bin, &art_arm.binary).unwrap();
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    let out = Command::new(&bin).output().expect("run arm64 bin");
    let _ = std::fs::remove_file(&bin);
    assert!(
        out.status.success(),
        "ARM64 verified_weights tests failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let arm_stdout = String::from_utf8_lossy(&out.stdout).into_owned();

    // 2. WASM32 live execution via Node.js
    let wasm_t = TargetConfig::wasm32();
    let checked_wasm = check_for_target(&prog, wasm_t).expect("check wasm32");
    let ssa_wasm = lower_to_ssa_with_tests_for_target(&prog, &checked_wasm, 1, wasm_t).expect("lower wasm32");
    let art_wasm = compile_wasm(&ssa_wasm).expect("compile wasm32");
    let wasm_p = std::env::temp_dir().join(format!("flint_vw_tests_{}.wasm", std::process::id()));
    let js_p = std::env::temp_dir().join(format!("flint_vw_tests_{}.mjs", std::process::id()));
    std::fs::write(&wasm_p, &art_wasm.wasm).unwrap();
    let js = format!(
        "import fs from 'fs';\nconst buf = fs.readFileSync({});\nconst {{ instance }} = await WebAssembly.instantiate(buf, {{ env: {{ flint_print_u64(){{}}, flint_print_i64(){{}}, flint_print_f64(){{}}, flint_print_str(){{}}, flint_trap(c){{ throw new Error('trap '+c); }} }} }});\nconst n = instance.exports.main();\nif (n !== {}n) {{ throw new Error('expected {} tests, got ' + n); }}\n",
        serde_json_str(&wasm_p.to_string_lossy()),
        ssa_wasm.test_names.len(),
        ssa_wasm.test_names.len(),
    );
    std::fs::write(&js_p, js).unwrap();
    let node_out = Command::new("node").arg(&js_p).output().expect("run node wasm");
    let _ = std::fs::remove_file(&wasm_p);
    let _ = std::fs::remove_file(&js_p);
    assert!(
        node_out.status.success(),
        "WASM32 verified_weights tests failed: {}",
        String::from_utf8_lossy(&node_out.stderr)
    );

    // 3. x86-64 Linux ELF64 compilation + live execution across SSE2, AVX2, and AVX-512
    for &(label, width, allow_docker) in &[
        ("verified_weights_sse2_16b", SimdWidth::W128, true),
        ("verified_weights_avx2_32b", SimdWidth::W256, true),
        ("verified_weights_avx512_64b", SimdWidth::W512, false),
    ] {
        let x64_t = TargetConfig::x86_64(width);
        let checked_x64 = check_for_target(&prog, x64_t)
            .unwrap_or_else(|e| panic!("[{label}] check x86_64 failed: {e:?}"));
        let ssa_x64 = lower_to_ssa_with_tests_for_target(&prog, &checked_x64, 1, x64_t)
            .unwrap_or_else(|e| panic!("[{label}] lower x86_64 failed: {e}"));
        assert_eq!(ssa_x64.test_names.len(), ssa_arm.test_names.len());
        let art_x64 = compile_ssa_x86_64(&ssa_x64)
            .unwrap_or_else(|e| panic!("[{label}] compile x86_64 failed: {e}"));
        assert_valid_elf64_x86_64(label, &art_x64.binary);
        if let Some(x64_stdout) = run_x64_live_if_available(label, &art_x64.binary, allow_docker) {
            assert_eq!(
                x64_stdout, arm_stdout,
                "[{label}] x86-64 live output diverged from ARM64:\nx86-64: {x64_stdout:?}\nARM64: {arm_stdout:?}"
            );
        }
    }
}

fn serde_json_str(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}

#[test]
fn verified_weights_python_emit_py_mmap_e2e() {
    let root = repo_root();
    let py_api = root.join("packages/verified_weights/py_api.fl");
    let tmp_dir = std::env::temp_dir().join(format!("flint_vw_py_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let out_py = tmp_dir.join("vw_native.py");

    let build = Command::new(flint_bin())
        .current_dir(&root)
        .args(["build", "--emit", "py", py_api.to_str().unwrap(), "-o", out_py.to_str().unwrap()])
        .output()
        .expect("run flint build --emit py");
    assert!(
        build.status.success(),
        "flint build --emit py failed:\n{}\n{}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );

    let script = format!(
        r#"
import json, struct, sys, tempfile
sys.path.insert(0, {tmp_dir})
sys.path.insert(0, {pkg_dir})
import vw_native as vw
import loader

def build_st(meta, payload):
    h = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(h)) + h + payload

def build_gguf(ver, kvs, tensors, align, payload):
    out = bytearray(b"GGUF") + struct.pack("<IQQ", ver, len(tensors), len(kvs))
    for k, vt, v in kvs:
        kb = k.encode()
        out += struct.pack("<Q", len(kb)) + kb + struct.pack("<I", vt)
        if vt == 4: out += struct.pack("<I", v)
        elif vt == 8:
            vb = v.encode()
            out += struct.pack("<Q", len(vb)) + vb
    for name, dims, gt, off in tensors:
        nb = name.encode()
        out += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims))
        for d in dims: out += struct.pack("<Q", d)
        out += struct.pack("<IQ", gt, off)
    if len(out) % align: out += b"\x00" * (align - (len(out) % align))
    return bytes(out) + payload

# Valid safetensors w/ [1,0] zero-sized tensor + escaped key + mmap zero-copy read
p = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0) + bytes([7, 8, 9, 10])
st_raw = build_st({{
    "b": {{"dtype": "U8", "shape": [4], "data_offsets": [16, 20]}},
    "z": {{"dtype": "F32", "shape": [1, 0], "data_offsets": [16, 16]}},
    "a": {{"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}},
}}, p)
with tempfile.NamedTemporaryFile(suffix=".safetensors") as tf:
    tf.write(st_raw); tf.flush()
    with loader.open_safetensors(vw, tf.name, require_align=True) as f:
        assert f.count == 3
        assert bytes(f.get_view("a")) == p[:16]
        assert len(f.get_view("z")) == 0
        assert bytes(f.get_view("b")) == p[16:20]

# Hole rejected
hole = build_st({{"a": {{"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}}}, b"\x00" * 12)
h = vw.vw_st_open(hole, 0); assert not vw.vw_st_is_valid(h); vw.vw_st_free(h)

# Valid GGUF v3 F32 + Q4_K mmap zero-copy read (strict sequential packed aligned matching llama.cpp)
gp = bytes([i & 255 for i in range(64 + 144)])
g_raw = build_gguf(3, [("general.alignment", 4, 64)], [("w_f32", [4], 0, 0), ("w_q4k", [256, 1], 12, 64)], 64, gp)
with tempfile.NamedTemporaryFile(suffix=".gguf") as tf:
    tf.write(g_raw); tf.flush()
    with loader.open_gguf(vw, tf.name) as g:
        assert g.version == 3 and g.alignment == 64 and g.count == 2
        assert bytes(g.get_view("w_f32")) == gp[:16]
        assert bytes(g.get_view("w_q4k")) == gp[64:208]

# Out-of-order GGUF rejected (matching llama.cpp)
bad_order = build_gguf(3, [("general.alignment", 4, 64)], [("w_q4k", [256, 1], 12, 64), ("w_f32", [4], 0, 0)], 64, gp)
h_ord = vw.vw_gguf_open(bad_order); assert not vw.vw_gguf_is_valid(h_ord); vw.vw_gguf_free(h_ord)

# Row-divisibility trap rejected ([16,2] Q4_0: numel=32 divisible by 32, dim0=16 NOT divisible by 32!)
bad_row = build_gguf(3, [], [("bad", [16, 2], 2, 0)], 32, b"\x00" * 64)
gh = vw.vw_gguf_open(bad_row); assert not vw.vw_gguf_is_valid(gh); vw.vw_gguf_free(gh)
print("PY_E2E_OK")
"#,
        tmp_dir = serde_json_str(&tmp_dir.to_string_lossy()),
        pkg_dir = serde_json_str(&root.join("packages/verified_weights").to_string_lossy()),
    );

    let py_out = Command::new("python3")
        .args(["-c", &script])
        .output()
        .expect("run python3 e2e");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    assert!(
        py_out.status.success(),
        "Python verified_weights e2e failed:\n{}\n{}",
        String::from_utf8_lossy(&py_out.stdout),
        String::from_utf8_lossy(&py_out.stderr)
    );
    assert!(String::from_utf8_lossy(&py_out.stdout).contains("PY_E2E_OK"));
}

// ============================================================================
// Exhaustive GGUF Block Table Mutation Suite (100% of all one-change
// AST mutations killed) + Safetensors & GGUF Byte-Exact Parser Mutant Suites
// ============================================================================

#[derive(Debug, Clone)]
enum TableMut {
    IntLit { site: usize, to: u128 },
    BinOp { site: usize, to: BinOp },
}

fn collect_expr_muts(e: &Expr, site: &mut usize, out: &mut Vec<(String, TableMut)>) {
    match &e.kind {
        ExprKind::Int(k) => {
            let s = *site;
            *site += 1;
            if *k < u128::MAX {
                out.push((format!("int#{s}:{k}->{}", k + 1), TableMut::IntLit { site: s, to: k + 1 }));
            }
            if *k > 0 {
                out.push((format!("int#{s}:{k}->{}", k - 1), TableMut::IntLit { site: s, to: k - 1 }));
            }
        }
        ExprKind::Binary { op, lhs, rhs } => {
            let s = *site;
            *site += 1;
            let alts: &[BinOp] = match op {
                BinOp::Eq => &[BinOp::Ne],
                BinOp::Ne => &[BinOp::Eq],
                BinOp::Lt => &[BinOp::Le, BinOp::Gt],
                BinOp::Le => &[BinOp::Lt, BinOp::Ge],
                BinOp::Gt => &[BinOp::Ge, BinOp::Lt],
                BinOp::Ge => &[BinOp::Gt, BinOp::Le],
                _ => &[],
            };
            for &to in alts {
                out.push((format!("bin#{s}:{op:?}->{to:?}"), TableMut::BinOp { site: s, to }));
            }
            collect_expr_muts(lhs, site, out);
            collect_expr_muts(rhs, site, out);
        }
        ExprKind::Not(inner) | ExprKind::Cast { expr: inner, .. } => collect_expr_muts(inner, site, out),
        ExprKind::If { cond, then_blk, else_blk } => {
            collect_expr_muts(cond, site, out);
            collect_block_muts(then_blk, site, out);
            if let Some(eb) = else_blk {
                collect_block_muts(eb, site, out);
            }
        }
        ExprKind::Block(b) => collect_block_muts(b, site, out),
        _ => {}
    }
}

fn collect_block_muts(blk: &Block, site: &mut usize, out: &mut Vec<(String, TableMut)>) {
    for stmt in &blk.stmts {
        match stmt {
            Stmt::Let { init, .. } => collect_expr_muts(init, site, out),
            Stmt::Assign { target, value, .. } => {
                if let LValue::Index { index, .. } | LValue::FieldIndex { index, .. } = target {
                    collect_expr_muts(index, site, out);
                }
                collect_expr_muts(value, site, out);
            }
            Stmt::If { cond, then_blk, else_blk, .. } => {
                collect_expr_muts(cond, site, out);
                collect_block_muts(then_blk, site, out);
                if let Some(eb) = else_blk {
                    collect_block_muts(eb, site, out);
                }
            }
            Stmt::Return { value: Some(v), .. } => collect_expr_muts(v, site, out),
            Stmt::Expr { expr, .. } | Stmt::Check { cond: expr, .. } => collect_expr_muts(expr, site, out),
            _ => {}
        }
    }
    if let Some(tail) = &blk.tail {
        collect_expr_muts(tail, site, out);
    }
}

fn apply_expr_mut(e: &mut Expr, site: &mut usize, target: &TableMut) {
    match &mut e.kind {
        ExprKind::Int(k) => {
            let s = *site;
            *site += 1;
            if let TableMut::IntLit { site: ts, to } = target {
                if s == *ts {
                    *k = *to;
                }
            }
        }
        ExprKind::Binary { op, lhs, rhs } => {
            let s = *site;
            *site += 1;
            if let TableMut::BinOp { site: ts, to } = target {
                if s == *ts {
                    *op = *to;
                }
            }
            apply_expr_mut(lhs, site, target);
            apply_expr_mut(rhs, site, target);
        }
        ExprKind::Not(inner) | ExprKind::Cast { expr: inner, .. } => apply_expr_mut(inner, site, target),
        ExprKind::If { cond, then_blk, else_blk } => {
            apply_expr_mut(cond, site, target);
            apply_block_mut(then_blk, site, target);
            if let Some(eb) = else_blk {
                apply_block_mut(eb, site, target);
            }
        }
        ExprKind::Block(b) => apply_block_mut(b, site, target),
        _ => {}
    }
}

fn apply_block_mut(blk: &mut Block, site: &mut usize, target: &TableMut) {
    for stmt in &mut blk.stmts {
        match stmt {
            Stmt::Let { init, .. } => apply_expr_mut(init, site, target),
            Stmt::Assign { target: lv, value, .. } => {
                if let LValue::Index { index, .. } | LValue::FieldIndex { index, .. } = lv {
                    apply_expr_mut(index, site, target);
                }
                apply_expr_mut(value, site, target);
            }
            Stmt::If { cond, then_blk, else_blk, .. } => {
                apply_expr_mut(cond, site, target);
                apply_block_mut(then_blk, site, target);
                if let Some(eb) = else_blk {
                    apply_block_mut(eb, site, target);
                }
            }
            Stmt::Return { value: Some(v), .. } => apply_expr_mut(v, site, target),
            Stmt::Expr { expr, .. } | Stmt::Check { cond: expr, .. } => apply_expr_mut(expr, site, target),
            _ => {}
        }
    }
    if let Some(tail) = &mut blk.tail {
        apply_expr_mut(tail, site, target);
    }
}

fn mutate_table_fn(f: &FnDecl, m: &TableMut) -> FnDecl {
    let mut c = f.clone();
    let mut site = 0usize;
    apply_block_mut(&mut c.body, &mut site, m);
    c
}

#[test]
fn verified_weights_gguf_block_table_all_one_change_mutants_killed() {
    let root = repo_root();
    let proofs_path = root.join("packages/verified_weights/proofs.fl");
    let std_dir = root.join("std");
    let prog = load_program(&proofs_path, Some(&std_dir)).expect("load proofs.fl");

    let target_fns: Vec<FnDecl> = prog
        .items
        .iter()
        .filter_map(|it| match it {
            Item::Fn(f) if f.name == "gguf_quant_block_elems" || f.name == "gguf_quant_block_bytes" => {
                Some(f.clone())
            }
            _ => None,
        })
        .collect();
    assert_eq!(target_fns.len(), 2, "expected both GGUF block table functions");

    // Collect EVERY single one-change AST mutation across both GGUF block size table functions.
    let mut work: Vec<(String, FnDecl)> = Vec::new();
    for f in &target_fns {
        let mut muts = Vec::new();
        let mut site = 0usize;
        collect_block_muts(&f.body, &mut site, &mut muts);
        for (label, mk) in muts {
            work.push((format!("{}::{label}", f.name), mutate_table_fn(f, &mk)));
        }
    }
    assert!(
        work.len() >= 126,
        "expected >= 126 one-change mutations across GGUF block tables, got {}",
        work.len()
    );

    // Run all mutations in parallel via work-stealing queue (6 workers).
    let next_idx = AtomicUsize::new(0);
    let survivors: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let num_workers = 6usize;
    std::thread::scope(|s| {
        for _ in 0..num_workers {
            s.spawn(|| loop {
                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                if idx >= work.len() {
                    break;
                }
                let (label, mutated_fn) = &work[idx];
                let mini = Program {
                    items: vec![Item::Fn(mutated_fn.clone())],
                };
                if check_for_target(&mini, TargetConfig::arm64()).is_err() {
                    continue;
                }
                let res = verify_program_with_options(&mini, None, VerifyOptions::default());
                let killed = match res {
                    Err(errs) => errs.iter().any(|d| d.code == "F401"),
                    Ok(_) => false,
                };
                if !killed {
                    survivors.lock().unwrap().push(label.clone());
                }
            });
        }
    });

    let surv = survivors.into_inner().unwrap();
    assert!(
        surv.is_empty(),
        "GGUF block size table had {}/{} surviving one-change mutants: {surv:?}",
        surv.len(),
        work.len()
    );

    // Also verify key GGUF block-table mutants against standalone `flint-check-proof --source --strict-termination`.
    let proofs_src = std::fs::read_to_string(&proofs_path).expect("read proofs.fl");
    let elems_start = proofs_src.find("pub fn gguf_quant_block_elems(").expect("elems fn");
    let outer_start = proofs_src.find("pub fn gguf_verify_outer_product(").expect("outer fn");
    let tables_src = &proofs_src[elems_start..outer_start];
    let (valid_dir, valid_trace) = emit_valid_trace_for_src("gguf_tables", tables_src);

    let checker_muts = [
        ("tbl_elems_q4k_wrong_256_to_128", "return 256", "return 128"),
        ("tbl_elems_nvfp4_wrong_64_to_32", "if ggml_type == 40 || ggml_type == 42 { return 64 }", "if ggml_type == 40 || ggml_type == 42 { return 32 }"),
        ("tbl_elems_missing_ptq1", "ggml_type == 143", "ggml_type == 144"),
        ("tbl_bytes_q4k_144_to_143", "if ggml_type == 12 { return 144 }", "if ggml_type == 12 { return 143 }"),
        ("tbl_bytes_mxfp4_17_to_18", "if ggml_type == 39 { return 17 }", "if ggml_type == 39 { return 18 }"),
        ("tbl_bytes_default_0_to_1", "if ggml_type == 143 { return 28 }  // PTQ1_0\n  0", "if ggml_type == 143 { return 28 }  // PTQ1_0\n  1"),
    ];
    let c_idx = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| loop {
                let i = c_idx.fetch_add(1, Ordering::Relaxed);
                if i >= checker_muts.len() {
                    break;
                }
                let (name, from, to) = checker_muts[i];
                assert!(tables_src.contains(from), "[{name}] pattern not found: {from}");
                let mutated = tables_src.replacen(from, to, 1);
                assert_mutant_rejected_by_prover_and_checker(name, &mutated, &valid_trace);
            });
        }
    });
    let _ = std::fs::remove_dir_all(&valid_dir);
}

#[test]
fn verified_weights_safetensors_parser_byte_exact_mutants_rejected() {
    let root = repo_root();
    let st_src = std::fs::read_to_string(root.join("packages/safetensors/safetensors.fl"))
        .expect("read safetensors.fl");

    // Extract minimal self-contained slices per parser component so each mutant proves/rejects in < 2s.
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
    let spec_start = st_src.find("pub spec fn st_dec_digits_val(").expect("spec fn");
    let spec_end = st_src[spec_start..].find("\n}\n").expect("spec end") + 2;
    let spec_fn_src = &st_src[spec_start..spec_start + spec_end];

    let fn_dtype = extract_fn("fn st_dtype_at(");
    let fn_ws = extract_fn("fn st_skip_ws_slow(");
    let fn_hdr = extract_fn("pub fn st_parse_header_frame(");
    let fn_scan_dec = extract_fn("pub fn st_scan_dec_end(");
    let fn_dec_exact = extract_fn("pub fn st_parse_dec_exact(");
    let fn_dec_field = extract_fn("pub fn st_verify_dec_field_bytes(");
    let fn_open_close = extract_fn("pub fn st_verify_header_open_close(");
    let fn_key_colon = extract_fn("pub fn st_verify_key_colon_span(");
    let fn_offsets = extract_fn("pub fn st_verify_data_offsets_bytes(");

    let mod_hdr = format!("{fn_hdr}\n");
    let mod_dtype = format!("{fn_dtype}\n");
    let mod_scan = format!("{fn_scan_dec}\n");
    let mod_dec = format!("{spec_fn_src}\n\n{fn_dec_exact}\n");
    let mod_framing = format!("{fn_ws}\n\n{fn_open_close}\n\n{fn_key_colon}\n");
    let mod_offsets = format!("{fn_ws}\n\n{spec_fn_src}\n\n{fn_dec_field}\n\n{fn_offsets}\n");

    type MutantCase = (&'static str, &'static str, &'static str);
    let groups: Vec<(&str, String, Vec<MutantCase>)> = vec![
        (
            "st_hdr",
            mod_hdr,
            vec![
                (
                    "st_header_len_wrong_endian_shift",
                    "b0 + b1 * 256 + b2 * 65536",
                    "b0 + b1 * 512 + b2 * 65536",
                ),
                (
                    "st_header_len_wrong_byte_index",
                    "let b1: u64 = raw[1] as u64",
                    "let b1: u64 = raw[2] as u64",
                ),
            ],
        ),
        (
            "st_dtype",
            mod_dtype,
            vec![
                (
                    "st_dtype_wrong_ascii_f32",
                    "if b1 == 51 && b2 == 50 { return 12 }",
                    "if b1 == 51 && b2 == 51 { return 12 }",
                ),
                (
                    "st_dtype_wrong_tag_bf16",
                    "if b1 == 70 && xs[off + 2] == 49 && xs[off + 3] == 54 {\n        return 9\n      }",
                    "if b1 == 70 && xs[off + 2] == 49 && xs[off + 3] == 54 {\n        return 8\n      }",
                ),
            ],
        ),
        (
            "st_scan",
            mod_scan,
            vec![(
                "st_dec_allow_leading_zero",
                "if nxt >= 48 && nxt <= 57 {\n        return start\n      }",
                "if nxt >= 48 && nxt <= 57 {\n        return start + 1\n      }",
            )],
        ),
        (
            "st_dec",
            mod_dec,
            vec![
                (
                    "st_dec_wrong_base9",
                    "acc = acc * 10 + d\n    k = k + 1\n  }\n  let last_d",
                    "acc = acc * 9 + d\n    k = k + 1\n  }\n  let last_d",
                ),
                (
                    "st_dec_off_by_one_ascii",
                    "let last_d: u64 = (xs[lo + len - 1] - 48) as u64",
                    "let last_d: u64 = (xs[lo + len - 1] - 47) as u64",
                ),
                (
                    "st_dec_hardcoded_zero",
                    "acc * 10 + last_d\n} proof {",
                    "0\n} proof {",
                ),
            ],
        ),
        (
            "st_framing",
            mod_framing,
            vec![
                (
                    "st_key_span_skip_colon",
                    "if p_col != colon_pos || header[colon_pos] != 58 {",
                    "if p_col != colon_pos {",
                ),
                (
                    "st_header_skip_trailing_ws",
                    "let p_end = st_skip_ws_slow(header, close_pos + 1)\n  if p_end != header.len {\n    return 0\n  }",
                    "let _ = close_pos",
                ),
            ],
        ),
        (
            "st_offsets",
            mod_offsets,
            vec![(
                "st_offsets_skip_comma_check",
                "if header[open_br] != 91 || header[comma_pos] != 44 || header[close_br] != 93 {",
                "if header[open_br] != 91 || header[close_br] != 93 {",
            )],
        ),
    ];

    // Emit valid traces per component group in parallel, then check all 11 mutants in parallel.
    let g_idx = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| loop {
                let gi = g_idx.fetch_add(1, Ordering::Relaxed);
                if gi >= groups.len() {
                    break;
                }
                let (tag, base_src, muts) = &groups[gi];
                let (valid_dir, valid_trace) = emit_valid_trace_for_src(tag, base_src);
                for &(name, from, to) in muts {
                    assert!(base_src.contains(from), "[{name}] pattern not found: {from}");
                    let mutated = base_src.replacen(from, to, 1);
                    assert_mutant_rejected_by_prover_and_checker(name, &mutated, &valid_trace);
                }
                let _ = std::fs::remove_dir_all(&valid_dir);
            });
        }
    });
}

#[test]
fn verified_weights_gguf_parser_byte_exact_mutants_rejected() {
    let root = repo_root();
    let proofs_src = std::fs::read_to_string(root.join("packages/verified_weights/proofs.fl"))
        .expect("read proofs.fl");
    let gguf_src = std::fs::read_to_string(root.join("packages/verified_weights/gguf.fl"))
        .expect("read gguf.fl");

    let extract_from = |src: &str, sig: &str| -> String {
        let start = src.find(sig).unwrap_or_else(|| panic!("missing `{sig}`"));
        let rest = &src[start..];
        let end = rest
            .find("\n} proof {\n  omega\n}")
            .unwrap_or_else(|| panic!("missing proof end for `{sig}`"));
        rest[..end + "\n} proof {\n  omega\n}".len()].to_string()
    };

    let core_src = format!(
        "{}\n\n{}\n\n{}\n\n{}\n\n{}\n\n{}\n\n{}\n\n{}\n\n{}\n\n{}\n",
        extract_from(&proofs_src, "pub fn vw_read_u32_le("),
        extract_from(&proofs_src, "pub fn vw_read_u64_le("),
        extract_from(&proofs_src, "pub fn gguf_verify_header_frame("),
        extract_from(&proofs_src, "pub fn gguf_parse_nonempty_str_end("),
        extract_from(&proofs_src, "pub fn gguf_parse_str_end("),
        extract_from(&proofs_src, "pub fn gguf_parse_tensor_body_end("),
        extract_from(&proofs_src, "pub fn gguf_parse_tensor_dim("),
        extract_from(&proofs_src, "pub fn gguf_verify_tensor_dims_bytes("),
        extract_from(&proofs_src, "pub fn gguf_verify_tensor_tail("),
        extract_from(&gguf_src, "fn gguf_scalar_type_size("),
    );

    let (valid_dir, valid_trace) = emit_valid_trace_for_src("gguf_parser_core", &core_src);

    let mutants: &[(&str, &str, &str)] = &[
        (
            "gguf_wrong_magic_byte",
            "if magic != 1179993927 {",
            "if magic != 1179993928 {",
        ),
        (
            "gguf_wrong_u32_le_shift",
            "(b0 + b1 * 256 + b2 * 65536 + b3 * 16777216) as u32",
            "(b0 + b1 * 512 + b2 * 65536 + b3 * 16777216) as u32",
        ),
        (
            "gguf_wrong_u64_le_shift",
            "b4 * 4294967296",
            "b4 * 4294967295",
        ),
        (
            "gguf_wrong_u64_byte_swap",
            "let b1: u64 = buf[off + 1] as u64\n  let b2: u64 = buf[off + 2] as u64\n  let b3: u64 = buf[off + 3] as u64\n  let b4",
            "let b1: u64 = buf[off + 2] as u64\n  let b2: u64 = buf[off + 1] as u64\n  let b3: u64 = buf[off + 3] as u64\n  let b4",
        ),
        (
            "gguf_str_wrong_cursor_advance",
            "p_str + (slen as usize)\n} proof {",
            "p_str\n} proof {",
        ),
        (
            "gguf_str_skip_nul_check",
            "if raw[i] == 0 {\n      return 0\n    }",
            "if raw[i] == 255 {\n      return 0\n    }",
        ),
        (
            "gguf_dim_wrong_stride",
            "return vw_read_u64_le(raw, p_dims + axis * 8)",
            "return vw_read_u64_le(raw, p_dims + axis * 4)",
        ),
        (
            "gguf_dim_wrong_default",
            "return vw_read_u64_le(raw, p_dims + axis * 8)\n  }\n  1",
            "return vw_read_u64_le(raw, p_dims + axis * 8)\n  }\n  0",
        ),
        (
            "gguf_tail_wrong_offset_pos",
            "if offset != vw_read_u64_le(raw, p_tail + 4) {",
            "if offset != vw_read_u64_le(raw, p_tail) {",
        ),
        (
            "gguf_tail_wrong_cursor_advance",
            "if next_pos != p_tail + 12 {",
            "if next_pos != p_tail + 8 {",
        ),
        (
            "gguf_body_wrong_cursor_advance",
            "let tail_bytes = n_dims * 8 + 12",
            "let tail_bytes = n_dims * 8 + 8",
        ),
        (
            "gguf_scalar_type_size_wrong_f64",
            "if vtype == 10 || vtype == 11 || vtype == 12 { return 8 }",
            "if vtype == 10 || vtype == 11 || vtype == 12 { return 4 }",
        ),
    ];

    let idx = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| loop {
                let i = idx.fetch_add(1, Ordering::Relaxed);
                if i >= mutants.len() {
                    break;
                }
                let (name, from, to) = mutants[i];
                assert!(core_src.contains(from), "[{name}] pattern not found: {from}");
                let mutated = core_src.replacen(from, to, 1);
                assert_mutant_rejected_by_prover_and_checker(name, &mutated, &valid_trace);
            });
        }
    });
    let _ = std::fs::remove_dir_all(&valid_dir);
}

#[test]
fn verified_weights_gguf_general_alignment_rejects_non_u32() {
    let root = repo_root();
    let dir = unique_tmp_dir("gguf_general_alignment");
    let pkg_dir = root.join("packages/verified_weights");
    let toml_path = dir.join("flint.toml");
    let fl_path = dir.join("test_gguf_align.fl");

    std::fs::write(
        &toml_path,
        format!(
            "[packages]\nverified_weights = {}\n",
            serde_json_str(&pkg_dir.to_string_lossy())
        ),
    )
    .expect("write temp flint.toml");

    let test_src = r#"use "pkg:verified_weights/gguf.fl"

fn push_u16_le(inout b: Buf<u8>, v: u16) with { Alloc } {
  b.push((v & 255) as u8)
  b.push(((v >> 8) & 255) as u8)
}

fn push_u32_le(inout b: Buf<u8>, v: u32) with { Alloc } {
  b.push((v & 255) as u8)
  b.push(((v >> 8) & 255) as u8)
  b.push(((v >> 16) & 255) as u8)
  b.push(((v >> 24) & 255) as u8)
}

fn push_u64_le(inout b: Buf<u8>, v: u64) with { Alloc } {
  b.push((v & 255) as u8)
  b.push(((v >> 8) & 255) as u8)
  b.push(((v >> 16) & 255) as u8)
  b.push(((v >> 24) & 255) as u8)
  b.push(((v >> 32) & 255) as u8)
  b.push(((v >> 40) & 255) as u8)
  b.push(((v >> 48) & 255) as u8)
  b.push(((v >> 56) & 255) as u8)
}

fn push_gguf_str(inout b: Buf<u8>, s: Slice<u8>) with { Alloc } {
  push_u64_le(inout b, s.len as u64)
  b.extend_slice(s)
}

fn push_gguf_header(inout b: Buf<u8>, tcount: u64, kvcount: u64) with { Alloc } {
  b.push(b'G'); b.push(b'G'); b.push(b'U'); b.push(b'F')
  push_u32_le(inout b, 3)
  push_u64_le(inout b, tcount)
  push_u64_le(inout b, kvcount)
}

// Appends one valid F32 [4] tensor at offset 0 and pads data_base to a multiple of 64
// (which is also a multiple of default alignment 32, so any ignored alignment KV would
// otherwise pass layout verification with alignment == 32).
fn finish_single_tensor_gguf(inout b: Buf<u8>) with { Alloc } {
  push_gguf_str(inout b, "w")
  push_u32_le(inout b, 1)
  push_u64_le(inout b, 4)
  push_u32_le(inout b, 0)
  push_u64_le(inout b, 0)
  let aligned_base = gguf_align_offset(b.len as u64, 64) as usize
  while b.len < aligned_base {
    b.push(0)
  }
  for i in 0..16 {
    b.push(i as u8)
  }
}

test "GGUF general.alignment accepts u32 and rejects non-u32 and duplicate keys" {
  provide { Alloc } {
    // 1. Valid baseline: general.alignment as u32 (vtype == 4), value 64
    let mut ok_buf = BufU8::new()
    defer { ok_buf.free() }
    push_gguf_header(inout ok_buf, 1, 1)
    push_gguf_str(inout ok_buf, "general.alignment")
    push_u32_le(inout ok_buf, 4)
    push_u32_le(inout ok_buf, 64)
    finish_single_tensor_gguf(inout ok_buf)
    let gf_ok = gguf_open(ok_buf.as_slice())
    check gf_ok.valid && gf_ok.alignment == 64 && gf_ok.tensor_count == 1
    gguf_free(move gf_ok)

    // 2. Rejected: general.alignment as u64 (vtype == 10), value 64
    let mut u64_buf = BufU8::new()
    defer { u64_buf.free() }
    push_gguf_header(inout u64_buf, 1, 1)
    push_gguf_str(inout u64_buf, "general.alignment")
    push_u32_le(inout u64_buf, 10)
    push_u64_le(inout u64_buf, 64)
    finish_single_tensor_gguf(inout u64_buf)
    let gf_u64 = gguf_open(u64_buf.as_slice())
    check !gf_u64.valid
    gguf_free(move gf_u64)

    // 3. Rejected: general.alignment as i32 (vtype == 5), value 64
    let mut i32_buf = BufU8::new()
    defer { i32_buf.free() }
    push_gguf_header(inout i32_buf, 1, 1)
    push_gguf_str(inout i32_buf, "general.alignment")
    push_u32_le(inout i32_buf, 5)
    push_u32_le(inout i32_buf, 64)
    finish_single_tensor_gguf(inout i32_buf)
    let gf_i32 = gguf_open(i32_buf.as_slice())
    check !gf_i32.valid
    gguf_free(move gf_i32)

    // 4. Rejected: general.alignment as u8 (vtype == 0), value 64
    let mut u8_buf = BufU8::new()
    defer { u8_buf.free() }
    push_gguf_header(inout u8_buf, 1, 1)
    push_gguf_str(inout u8_buf, "general.alignment")
    push_u32_le(inout u8_buf, 0)
    u8_buf.push(64)
    finish_single_tensor_gguf(inout u8_buf)
    let gf_u8 = gguf_open(u8_buf.as_slice())
    check !gf_u8.valid
    gguf_free(move gf_u8)

    // 5. Rejected: general.alignment as string (vtype == 8), value "64"
    let mut str_buf = BufU8::new()
    defer { str_buf.free() }
    push_gguf_header(inout str_buf, 1, 1)
    push_gguf_str(inout str_buf, "general.alignment")
    push_u32_le(inout str_buf, 8)
    push_gguf_str(inout str_buf, "64")
    finish_single_tensor_gguf(inout str_buf)
    let gf_str = gguf_open(str_buf.as_slice())
    check !gf_str.valid
    gguf_free(move gf_str)

    // 6. Rejected: general.alignment as u16 (vtype == 2), value 64
    let mut u16_buf = BufU8::new()
    defer { u16_buf.free() }
    push_gguf_header(inout u16_buf, 1, 1)
    push_gguf_str(inout u16_buf, "general.alignment")
    push_u32_le(inout u16_buf, 2)
    push_u16_le(inout u16_buf, 64)
    finish_single_tensor_gguf(inout u16_buf)
    let gf_u16 = gguf_open(u16_buf.as_slice())
    check !gf_u16.valid
    gguf_free(move gf_u16)

    // 7. Rejected: general.alignment as array of u32 (vtype == 9), [64]
    let mut arr_buf = BufU8::new()
    defer { arr_buf.free() }
    push_gguf_header(inout arr_buf, 1, 1)
    push_gguf_str(inout arr_buf, "general.alignment")
    push_u32_le(inout arr_buf, 9)
    push_u32_le(inout arr_buf, 4)
    push_u64_le(inout arr_buf, 1)
    push_u32_le(inout arr_buf, 64)
    finish_single_tensor_gguf(inout arr_buf)
    let gf_arr = gguf_open(arr_buf.as_slice())
    check !gf_arr.valid
    gguf_free(move gf_arr)

    // 8. Rejected: duplicate general.alignment (even when both are u32)
    let mut dup_align_buf = BufU8::new()
    defer { dup_align_buf.free() }
    push_gguf_header(inout dup_align_buf, 1, 2)
    push_gguf_str(inout dup_align_buf, "general.alignment")
    push_u32_le(inout dup_align_buf, 4)
    push_u32_le(inout dup_align_buf, 64)
    push_gguf_str(inout dup_align_buf, "general.alignment")
    push_u32_le(inout dup_align_buf, 4)
    push_u32_le(inout dup_align_buf, 64)
    finish_single_tensor_gguf(inout dup_align_buf)
    let gf_dup = gguf_open(dup_align_buf.as_slice())
    check !gf_dup.valid
    gguf_free(move gf_dup)

    // 9. Rejected: general.architecture with non-string vtype (u32)
    let mut bad_arch_buf = BufU8::new()
    defer { bad_arch_buf.free() }
    push_gguf_header(inout bad_arch_buf, 1, 1)
    push_gguf_str(inout bad_arch_buf, "general.architecture")
    push_u32_le(inout bad_arch_buf, 4)
    push_u32_le(inout bad_arch_buf, 1)
    finish_single_tensor_gguf(inout bad_arch_buf)
    let gf_arch = gguf_open(bad_arch_buf.as_slice())
    check !gf_arch.valid
    gguf_free(move gf_arch)

    // 10. Rejected: duplicate general.architecture
    let mut dup_arch_buf = BufU8::new()
    defer { dup_arch_buf.free() }
    push_gguf_header(inout dup_arch_buf, 1, 2)
    push_gguf_str(inout dup_arch_buf, "general.architecture")
    push_u32_le(inout dup_arch_buf, 8)
    push_gguf_str(inout dup_arch_buf, "llama")
    push_gguf_str(inout dup_arch_buf, "general.architecture")
    push_u32_le(inout dup_arch_buf, 8)
    push_gguf_str(inout dup_arch_buf, "llama")
    finish_single_tensor_gguf(inout dup_arch_buf)
    let gf_dup_arch = gguf_open(dup_arch_buf.as_slice())
    check !gf_dup_arch.valid
    gguf_free(move gf_dup_arch)
  }
}
"#;
    std::fs::write(&fl_path, test_src).expect("write test_gguf_align.fl");

    let out = Command::new(flint_bin())
        .current_dir(&dir)
        .env("FLINT_STD", root.join("std"))
        .args(["test", fl_path.to_str().unwrap()])
        .output()
        .expect("run flint test for GGUF general.alignment regression");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        out.status.success(),
        "GGUF general.alignment regression test failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}
