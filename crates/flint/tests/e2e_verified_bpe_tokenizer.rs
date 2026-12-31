#![forbid(unsafe_code)]
//! End-to-end verification, standalone proof-trace checking, negative prover mutation suite,
//! cross-target (ARM64, WASM32, x86-64 Linux ELF) corpus execution, and real `pkg:tokenizer`
//! (`CoreBPE`) integration tests for `examples/verified_bpe_tokenizer.fl`.

mod common;
use common::X86_HOST;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

static TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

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

fn run_x64_live_if_available(tag: &str, elf_bytes: &[u8]) -> Option<String> {
    assert_valid_elf64_x86_64(tag, elf_bytes);
    let pid = std::process::id();
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);

    if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        let local_p = std::env::temp_dir().join(format!("flint_bpe_x64_{tag}_{pid}_{seq}.elf"));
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
        let local_p = std::env::temp_dir().join(format!("flint_bpe_x64_{tag}_{pid}_{seq}.elf"));
        let remote_p = format!("/tmp/flint_bpe_x64_{tag}_{pid}_{seq}.elf");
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

    if docker_amd64_available() {
        let work_dir = std::env::temp_dir().join(format!("flint_bpe_x64_docker_{tag}_{pid}_{seq}"));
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

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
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
        "flint-check-proof binary missing at `{}` (build with `cargo build --bin flint-check-proof`)",
        p.display()
    );
    p
}

fn unique_tmp_dir(tag: &str) -> PathBuf {
    let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!(
        "flint_bpe_tokenizer_{tag}_{}_{}",
        std::process::id(),
        id
    ));
    let _ = std::fs::create_dir_all(&d);
    d
}

fn js_string_literal(s: &str) -> String {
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
fn verified_bpe_tokenizer_proves_and_passes_standalone_checker() {
    let root = workspace_root();
    let fl_path = root.join("examples/verified_bpe_tokenizer.fl");
    let tmp = unique_tmp_dir("proof_trace");
    let trace_path = tmp.join("bpe_trace.json");

    let out = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "explain",
            "--proof",
            "--emit-proof-trace",
            trace_path.to_str().unwrap(),
            fl_path.to_str().unwrap(),
        ])
        .output()
        .expect("spawn flint explain --proof");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "flint explain --proof failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("0 sorry, 0 Unsafe, 0 @trusted"),
        "expected zero axioms/unchecked in proof report:\n{stdout}"
    );

    let chk = Command::new(check_proof_bin())
        .args([
            "--source",
            fl_path.to_str().unwrap(),
            trace_path.to_str().unwrap(),
        ])
        .output()
        .expect("spawn flint-check-proof");
    let chk_out = String::from_utf8_lossy(&chk.stdout);
    let chk_err = String::from_utf8_lossy(&chk.stderr);
    let _ = std::fs::remove_dir_all(&tmp);
    assert!(
        chk.status.success(),
        "flint-check-proof rejected valid BPE tokenizer trace:\nstdout:\n{chk_out}\nstderr:\n{chk_err}"
    );
    assert!(
        chk_out.starts_with("OK (source-bound): verified "),
        "unexpected flint-check-proof output:\n{chk_out}"
    );
}

#[test]
fn verified_bpe_tokenizer_mutation_kills_all_broken_proofs() {
    let root = workspace_root();
    let fl_path = root.join("examples/verified_bpe_tokenizer.fl");
    let orig = std::fs::read_to_string(&fl_path).expect("read verified_bpe_tokenizer.fl");
    let tmp = unique_tmp_dir("mutants");

    let mutants: [(&str, &str, &str); 17] = [
        (
            "skip_vocab_bounds_check",
            "if off > vocab_bytes.len || len > vocab_bytes.len - off { return 0 }",
            "if off > vocab_bytes.len { return 0 }",
        ),
        (
            "skip_vocab_off_oob_check",
            "if off > vocab_bytes.len || len > vocab_bytes.len - off { return 0 }",
            "if len > vocab_bytes.len - off { return 0 }",
        ),
        (
            "off_by_one_vocab_size",
            "if tid >= vocab_size { return 0 }",
            "if tid > vocab_size { return 0 }",
        ),
        (
            "drop_allow_special_check",
            "      if tid >= is_special.len || is_special[tid] != 0 { return 0 }\n",
            "      if tid >= is_special.len { return 0 }\n",
        ),
        (
            "weaken_is_special_flag_check",
            "if tid >= is_special.len || is_special[tid] != 0 { return 0 }",
            "if tid >= is_special.len || is_special[tid] > 1 { return 0 }",
        ),
        (
            "drop_used_token_nonempty_check",
            "    if tlen < 1 { return 0 }\n",
            "",
        ),
        (
            "drop_span_start_zero_check",
            "  if span_off[0] != 0 { return 0 }\n",
            "",
        ),
        (
            "drop_span_end_input_len_check",
            "  if span_off[toks.len] != input_len { return 0 }\n",
            "",
        ),
        (
            "drop_span_contiguity_check",
            "if tlen > input_len - cur || nxt != cur + tlen { return 0 }",
            "if tlen > input_len - cur { return 0 }",
        ),
        (
            "drop_token_byte_eq_check",
            "    if vocab_bytes[vi] != input[ii] { return 0 }\n",
            "",
        ),
        (
            "skip_no_special_call_in_verify_encoding",
            "  if bpe_verify_no_special(toks, tok_off.len, is_special.as_slice(), allow_special) == 0 { return 0 }\n",
            "",
        ),
        (
            "skip_spans_call_in_verify_encoding",
            "  if bpe_verify_spans(input.len, toks, span_off, tok_len.as_slice()) == 0 { return 0 }\n",
            "",
        ),
        (
            "skip_bytes_call_in_verify_encoding",
            "  if bpe_verify_all_token_bytes(input, toks, span_off, tok_off, tok_len, vocab_bytes) == 0 { return 0 }\n",
            "",
        ),
        (
            "corrupt_decode_byte_write",
            "    out[di] = vocab_bytes[vi]\n",
            "    out[di] = 0\n",
        ),
        (
            "skip_decode_call_in_verify_and_decode",
            "  let _ = bpe_decode_verified(\n    toks.as_slice(), span_off.as_slice(),\n    tok_off, tok_len, vocab_bytes, inout out\n  )\n",
            "",
        ),
        (
            "skip_verify_call_in_verify_and_decode",
            "  let ok = bpe_verify_encoding(\n    input.as_slice(), toks.as_slice(), span_off.as_slice(),\n    tok_off, tok_len, vocab_bytes, is_special, allow_special\n  )",
            "  let ok: u64 = 1",
        ),
        (
            "skip_vocab_call_in_with_vocab_wrapper",
            "  if bpe_verify_vocab(tok_off.as_slice(), tok_len.as_slice(), vocab_bytes.as_slice()) == 0 { return 0 }\n",
            "",
        ),
    ];

    let bin = flint_bin();
    for chunk in mutants.chunks(6) {
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for &(name, needle, replacement) in chunk {
                let orig = &orig;
                let root = &root;
                let tmp = &tmp;
                let bin = &bin;
                handles.push(s.spawn(move || {
                    assert!(
                        orig.contains(needle),
                        "[{name}] mutation target snippet not found in verified_bpe_tokenizer.fl"
                    );
                    let mutated = orig.replacen(needle, replacement, 1);
                    assert_ne!(mutated, *orig, "[{name}] mutation produced identical source");
                    let mut_path = tmp.join(format!("mutant_{name}.fl"));
                    std::fs::write(&mut_path, &mutated).expect("write mutant file");

                    let out = Command::new(bin)
                        .current_dir(root)
                        .args(["check", "--no-cache", mut_path.to_str().unwrap()])
                        .output()
                        .expect("spawn flint check on mutant");
                    let combined = format!(
                        "{}\n{}",
                        String::from_utf8_lossy(&out.stdout),
                        String::from_utf8_lossy(&out.stderr)
                    );
                    assert!(
                        !out.status.success(),
                        "[{name}] broken mutant unexpectedly passed verification:\n{combined}"
                    );
                    assert!(
                        combined.contains("F401"),
                        "[{name}] expected F401 proof failure diagnostic, got:\n{combined}"
                    );
                }));
            }
            for h in handles {
                h.join().expect("mutant worker panicked");
            }
        });
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn verified_bpe_tokenizer_corpus_and_cross_target() {
    let root = workspace_root();
    let fl_path = root.join("examples/verified_bpe_tokenizer.fl");
    let tmp = unique_tmp_dir("cross_target");

    // 1. Audit assumptions: 0 Unsafe blocks, 0 @trusted functions
    let audit = Command::new(flint_bin())
        .current_dir(&root)
        .args(["explain", "--assumptions", fl_path.to_str().unwrap()])
        .output()
        .expect("spawn flint explain --assumptions");
    let audit_out = String::from_utf8_lossy(&audit.stdout);
    let audit_err = String::from_utf8_lossy(&audit.stderr);
    assert!(
        audit.status.success(),
        "flint explain --assumptions failed:\n{audit_out}\n{audit_err}"
    );
    assert!(
        audit_out.contains("`provide { Unsafe }` blocks:   0"),
        "expected 0 Unsafe blocks in assumptions audit:\n{audit_out}"
    );
    assert!(
        audit_out.contains("`@trusted` functions:          0"),
        "expected 0 @trusted functions in assumptions audit:\n{audit_out}"
    );

    // 2. Native ARM64 build + live 14-case corpus execution
    let arm_bin = tmp.join("bpe_tokenizer_arm64");
    let build_arm = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "build",
            "--no-cache",
            fl_path.to_str().unwrap(),
            "-o",
            arm_bin.to_str().unwrap(),
        ])
        .output()
        .expect("build ARM64 binary");
    assert!(
        build_arm.status.success(),
        "ARM64 build failed:\n{}\n{}",
        String::from_utf8_lossy(&build_arm.stdout),
        String::from_utf8_lossy(&build_arm.stderr)
    );
    let run_arm = Command::new(&arm_bin).output().expect("run ARM64 binary");
    assert!(
        run_arm.status.success(),
        "ARM64 execution failed:\n{}",
        String::from_utf8_lossy(&run_arm.stderr)
    );
    let arm_stdout = String::from_utf8_lossy(&run_arm.stdout);
    // Cases 1..=5 valid encodings PASS (1), cases 6..=14 adversarial/corrupt REJECT (0)
    assert_eq!(
        arm_stdout.trim(),
        "1\n1\n1\n1\n1\n0\n0\n0\n0\n0\n0\n0\n0\n0",
        "unexpected ARM64 corpus output:\n{arm_stdout}"
    );

    // 3. WASM32 build + live Node.js execution across all 14 cases
    let wasm_path = tmp.join("bpe_tokenizer.wasm");
    let mjs_path = tmp.join("bpe_tokenizer.mjs");
    let build_wasm = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "build",
            "--no-cache",
            "--target",
            "wasm32",
            fl_path.to_str().unwrap(),
            "-o",
            wasm_path.to_str().unwrap(),
        ])
        .output()
        .expect("build WASM32 module");
    assert!(
        build_wasm.status.success(),
        "WASM32 build failed:\n{}\n{}",
        String::from_utf8_lossy(&build_wasm.stdout),
        String::from_utf8_lossy(&build_wasm.stderr)
    );
    let runner_script = format!(
        "import * as m from {};\nconst out = [];\nfor (let cid = 1n; cid <= 14n; cid++) out.push(m.run_suite_case(cid).toString());\nconsole.log(out.join(','));\n",
        js_string_literal(mjs_path.to_str().unwrap())
    );
    let runner_path = tmp.join("run_wasm.mjs");
    std::fs::write(&runner_path, runner_script).expect("write wasm runner");
    let node_out = Command::new("node")
        .arg(&runner_path)
        .output()
        .expect("run node on WASM32 module");
    assert!(
        node_out.status.success(),
        "WASM32 execution failed:\n{}\n{}",
        String::from_utf8_lossy(&node_out.stdout),
        String::from_utf8_lossy(&node_out.stderr)
    );
    let wasm_stdout = String::from_utf8_lossy(&node_out.stdout);
    assert_eq!(
        wasm_stdout.trim(),
        "1,1,1,1,1,0,0,0,0,0,0,0,0,0",
        "unexpected WASM32 corpus output:\n{wasm_stdout}"
    );

    // 4. Linux x86-64 ELF64 cross-target build + live execution parity with ARM64/WASM32
    let x64_path = tmp.join("bpe_tokenizer_x86_64");
    let build_x64 = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "build",
            "--no-cache",
            "--target",
            "x86_64-linux",
            fl_path.to_str().unwrap(),
            "-o",
            x64_path.to_str().unwrap(),
        ])
        .output()
        .expect("build x86_64-linux ELF");
    assert!(
        build_x64.status.success(),
        "x86_64-linux build failed:\n{}\n{}",
        String::from_utf8_lossy(&build_x64.stdout),
        String::from_utf8_lossy(&build_x64.stderr)
    );
    let elf_bytes = std::fs::read(&x64_path).expect("read x86_64 ELF");
    assert_valid_elf64_x86_64("verified_bpe_tokenizer", &elf_bytes);
    if let Some(x64_stdout) = run_x64_live_if_available("verified_bpe_tokenizer", &elf_bytes) {
        assert_eq!(
            x64_stdout.trim(),
            arm_stdout.trim(),
            "x86-64 live BPE tokenizer corpus output diverged from ARM64:\nx86-64:\n{x64_stdout}\nARM64:\n{arm_stdout}"
        );
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn verified_bpe_tokenizer_real_pkg_tokenizer_integration() {
    let root = workspace_root();
    let fl_path = root.join("examples/verified_bpe_tokenizer.fl");
    let pkg_tok_dir = root.join("packages/tokenizer");
    let tmp = unique_tmp_dir("pkg_tokenizer");

    let flint_toml = format!(
        "[packages]\ntokenizer = {}\n",
        js_string_literal(pkg_tok_dir.to_str().unwrap())
    );
    std::fs::write(tmp.join("flint.toml"), flint_toml).expect("write temp flint.toml");

    let test_src = format!(
        r#"use "std/bytes.fl"
use "std/vec.fl"
use "pkg:tokenizer/bpe.fl"
use {}

fn set_vocab_entry(
  inout tok_off: Buf<usize>, inout tok_len: Buf<usize>, inout vb: Buf<u8>,
  inout is_special: Buf<u8>, id: usize, s: Slice<u8>, spec_flag: u8
) with {{ Alloc }} {{
  if id < tok_off.len && id < tok_len.len && id < is_special.len {{
    tok_off[id] = vb.len
    tok_len[id] = s.len
    is_special[id] = spec_flag
    let mut i: usize = 0
    while i < s.len {{ vb.push(s[i]); i = i + 1 }}
  }}
}}

fn vec32_to_toks_and_spans(
  ids: VecU32, tok_len: Buf<usize>, inout toks: Buf<u32>, inout span_off: Buf<usize>
) with {{ Alloc }} {{
  span_off.push(0)
  let mut pos: usize = 0
  let mut i: usize = 0
  while i < ids.len {{
    let tid = vec32_get(ids, i)
    toks.push(tid)
    let tid_u = tid as usize
    if tid_u < tok_len.len {{
      pos = pos + tok_len[tid_u]
    }}
    span_off.push(pos)
    i = i + 1
  }}
}}

// 11 GPRs (<= 12): validates the entire vocab ONCE, then runs 3 hot-path O(toks + input)
// checks (valid ordinary decode, 1-token mutation reject, unused empty gap ID reject) without re-scanning vocab!
fn verify_once_then_check_three(
  text: Buf<u8>, toks_ok: Buf<u32>, spans_ok: Buf<usize>,
  toks_mut: Buf<u32>, toks_gap: Buf<u32>, spans_gap: Buf<usize>,
  tok_off: Buf<usize>, tok_len: Buf<usize>, vb: Buf<u8>, is_special: Buf<u8>,
  inout out: Buf<u8>
) -> u64
  requires tok_off.len == tok_len.len && is_special.len == tok_off.len
  requires spans_ok.len == toks_ok.len + 1 && spans_ok.len == toks_mut.len + 1
  requires spans_gap.len == toks_gap.len + 1 && out.len == text.len
  ensures result == 0 || result == 1
{{
  if bpe_verify_vocab(tok_off.as_slice(), tok_len.as_slice(), vb.as_slice()) == 0 {{ return 0 }}
  let dec_ok = bpe_verify_and_decode(text, toks_ok, spans_ok, tok_off, tok_len, vb, is_special, 0, inout out)
  if dec_ok != 1 {{ return 0 }}
  if bpe_verify_encoding(text.as_slice(), toks_mut.as_slice(), spans_ok.as_slice(), tok_off, tok_len, vb, is_special, 0) != 0 {{ return 0 }}
  if bpe_verify_encoding(text.as_slice(), toks_gap.as_slice(), spans_gap.as_slice(), tok_off, tok_len, vb, is_special, 0) != 0 {{ return 0 }}
  1
}} proof {{ omega }}

// 8 GPRs (<= 12): validates vocab ONCE, then verifies that a special-containing token sequence
// is REJECTED under allow_special == 0 and ACCEPTED + losslessly decoded under allow_special == 1.
fn verify_once_then_check_special_policy(
  text: Buf<u8>, toks: Buf<u32>, spans: Buf<usize>,
  tok_off: Buf<usize>, tok_len: Buf<usize>, vb: Buf<u8>, is_special: Buf<u8>,
  inout out: Buf<u8>
) -> u64
  requires tok_off.len == tok_len.len && is_special.len == tok_off.len
  requires spans.len == toks.len + 1 && out.len == text.len
  ensures result == 0 || result == 1
{{
  if bpe_verify_vocab(tok_off.as_slice(), tok_len.as_slice(), vb.as_slice()) == 0 {{ return 0 }}
  if bpe_verify_encoding(text.as_slice(), toks.as_slice(), spans.as_slice(), tok_off, tok_len, vb, is_special, 0) != 0 {{ return 0 }}
  let dec_ok = bpe_verify_and_decode(text, toks, spans, tok_off, tok_len, vb, is_special, 1, inout out)
  if dec_ok != 1 {{ return 0 }}
  1
}} proof {{ omega }}

fn copy_slice_to_buf(s: Slice<u8>) -> Buf<u8> with {{ Alloc }} {{
  let mut b = BufU8::new()
  let mut i: usize = 0
  while i < s.len {{ b.push(s[i]); i = i + 1 }}
  b
}}

test "real pkg:tokenizer CoreBPE cl100k gaps (100256, 100261..100275) + scattered specials (100257..100260, 100276)" {{
  provide {{ Alloc }} {{
    // 1. Build a real CoreBPE with 100,277 ID space matching OpenAI cl100k_base special/gap layout
    let vocab_size: usize = 100277
    let mut tok_off = Buf<usize>::zeros(vocab_size)
    let mut tok_len = Buf<usize>::zeros(vocab_size)
    let mut is_special = BufU8::zeros(vocab_size)
    let mut vb = BufU8::new()

    let mut t = core_bpe_new()
    tok_add_all_single_bytes(inout t)
    let mut b: usize = 0
    while b < 256 && b < tok_off.len && b < tok_len.len {{
      tok_off[b] = vb.len
      tok_len[b] = 1
      vb.push(b as u8)
      b = b + 1
    }}

    // Realistic BPE merge entries (IDs 256..268); IDs 268..100257 and 100261..100276 remain empty gaps (`tok_len == 0`)!
    tok_add_merge(inout t, "he", 256); set_vocab_entry(inout tok_off, inout tok_len, inout vb, inout is_special, 256, "he", 0)
    tok_add_merge(inout t, "ll", 257); set_vocab_entry(inout tok_off, inout tok_len, inout vb, inout is_special, 257, "ll", 0)
    tok_add_merge(inout t, "lo", 258); set_vocab_entry(inout tok_off, inout tok_len, inout vb, inout is_special, 258, "lo", 0)
    tok_add_merge(inout t, "hel", 259); set_vocab_entry(inout tok_off, inout tok_len, inout vb, inout is_special, 259, "hel", 0)
    tok_add_merge(inout t, "hello", 260); set_vocab_entry(inout tok_off, inout tok_len, inout vb, inout is_special, 260, "hello", 0)
    tok_add_merge(inout t, " wo", 261); set_vocab_entry(inout tok_off, inout tok_len, inout vb, inout is_special, 261, " wo", 0)
    tok_add_merge(inout t, " wor", 262); set_vocab_entry(inout tok_off, inout tok_len, inout vb, inout is_special, 262, " wor", 0)
    tok_add_merge(inout t, " world", 263); set_vocab_entry(inout tok_off, inout tok_len, inout vb, inout is_special, 263, " world", 0)
    tok_add_merge(inout t, "Fl", 264); set_vocab_entry(inout tok_off, inout tok_len, inout vb, inout is_special, 264, "Fl", 0)
    tok_add_merge(inout t, "Fli", 265); set_vocab_entry(inout tok_off, inout tok_len, inout vb, inout is_special, 265, "Fli", 0)
    tok_add_merge(inout t, "Flin", 266); set_vocab_entry(inout tok_off, inout tok_len, inout vb, inout is_special, 266, "Flin", 0)
    tok_add_merge(inout t, "Flint", 267); set_vocab_entry(inout tok_off, inout tok_len, inout vb, inout is_special, 267, "Flint", 0)

    // Real cl100k_base scattered special tokens (leaving unused gap 100256 and gaps 100261..100275 with tok_len == 0!)
    tok_add_special(inout t, "<|endoftext|>", 100257); set_vocab_entry(inout tok_off, inout tok_len, inout vb, inout is_special, 100257, "<|endoftext|>", 1)
    tok_add_special(inout t, "<|fim_prefix|>", 100258); set_vocab_entry(inout tok_off, inout tok_len, inout vb, inout is_special, 100258, "<|fim_prefix|>", 1)
    tok_add_special(inout t, "<|fim_middle|>", 100259); set_vocab_entry(inout tok_off, inout tok_len, inout vb, inout is_special, 100259, "<|fim_middle|>", 1)
    tok_add_special(inout t, "<|fim_suffix|>", 100260); set_vocab_entry(inout tok_off, inout tok_len, inout vb, inout is_special, 100260, "<|fim_suffix|>", 1)
    tok_add_special(inout t, "<|endofprompt|>", 100276); set_vocab_entry(inout tok_off, inout tok_len, inout vb, inout is_special, 100276, "<|endofprompt|>", 1)

    check (100256 < tok_len.len && 100265 < tok_len.len)
    if 100256 < tok_len.len {{ check (tok_len[100256] == 0) }}
    if 100265 < tok_len.len {{ check (tok_len[100265] == 0) }}

    // 2. Real CoreBPE ordinary encoding of text literally containing `"<|endoftext|>"` & `"<|endofprompt|>"`
    let user_text = "hello world! Flint handles <|endoftext|> and <|endofprompt|> safely."
    let text1 = copy_slice_to_buf(user_text)
    let ord_ids = core_bpe_encode_ordinary(t, user_text)
    check (ord_ids.len > 4)
    let mut toks1 = BufU32::new()
    let mut spans1 = Buf<usize>::new()
    vec32_to_toks_and_spans(ord_ids, tok_len, inout toks1, inout spans1)

    // 3. Clone with 1 mutated token in the middle
    let mut toks_mut = BufU32::new()
    let mut k: usize = 0
    while k < toks1.len {{ toks_mut.push(toks1[k]); k = k + 1 }}
    let mid = toks_mut.len / 2
    if mid < toks_mut.len {{
      toks_mut[mid] = if toks_mut[mid] == 65 {{ 66 }} else {{ 65 }}
    }}

    // 4. Clone with prepended unused empty cl100k gap ID (`100256`, and then `100265`)
    let mut toks_gap = BufU32::new()
    let mut spans_gap = Buf<usize>::new()
    toks_gap.push(100256)
    spans_gap.push(0); spans_gap.push(0)
    let mut g: usize = 0
    while g < toks1.len {{
      toks_gap.push(toks1[g])
      if g + 1 < spans1.len {{ spans_gap.push(spans1[g + 1]) }}
      g = g + 1
    }}

    let mut out1 = BufU8::zeros(text1.len)
    check (verify_once_then_check_three(
      text1, toks1, spans1, toks_mut, toks_gap, spans_gap,
      tok_off, tok_len, vb, is_special, inout out1
    ) == 1)
    check (bufs_equal(out1, text1) == 1)

    // Also verify unused gap ID `100265` (in 100261..100275 range) is rejected
    if 0 < toks_gap.len {{ toks_gap[0] = 100265 }}
    check (verify_once_then_check_three(
      text1, toks1, spans1, toks_mut, toks_gap, spans_gap,
      tok_off, tok_len, vb, is_special, inout out1
    ) == 1)

    // 5. Real CoreBPE `encode_with_special` containing scattered high specials (100257, 100276)
    let spec_text = "<|endoftext|>hello world<|endofprompt|>"
    let text2 = copy_slice_to_buf(spec_text)
    let spec_ids = core_bpe_encode_with_special(t, spec_text)
    let mut stoks = BufU32::new()
    let mut sspans = Buf<usize>::new()
    vec32_to_toks_and_spans(spec_ids, tok_len, inout stoks, inout sspans)
    let mut out2 = BufU8::zeros(text2.len)
    check (verify_once_then_check_special_policy(
      text2, stoks, sspans, tok_off, tok_len, vb, is_special, inout out2
    ) == 1)
    check (bufs_equal(out2, text2) == 1)

    out1.free(); out2.free(); text1.free(); text2.free()
    stoks.free(); sspans.free(); toks_gap.free(); spans_gap.free()
    toks_mut.free(); toks1.free(); spans1.free()
    vec32_free(move ord_ids); vec32_free(move spec_ids)
    core_bpe_free(move t)
    tok_off.free(); tok_len.free(); is_special.free(); vb.free()
  }}
}}

test "real pkg:tokenizer CoreBPE with LOW special IDs (0=<|bos|>, 1=<|eos|>) and scattered high special (500)" {{
  provide {{ Alloc }} {{
    let vocab_size: usize = 501
    let mut tok_off = Buf<usize>::zeros(vocab_size)
    let mut tok_len = Buf<usize>::zeros(vocab_size)
    let mut is_special = BufU8::zeros(vocab_size)
    let mut vb = BufU8::new()

    let mut t = core_bpe_new()
    // Low special IDs at 0 and 1!
    tok_add_special(inout t, "<|bos|>", 0); set_vocab_entry(inout tok_off, inout tok_len, inout vb, inout is_special, 0, "<|bos|>", 1)
    tok_add_special(inout t, "<|eos|>", 1); set_vocab_entry(inout tok_off, inout tok_len, inout vb, inout is_special, 1, "<|eos|>", 1)
    // Single-byte tokens at IDs 2..258
    let mut b: usize = 0
    while b < 256 {{
      let mut one = BufU8::new()
      one.push(b as u8)
      let id = b + 2
      tok_add_vocab_entry(inout t, one.as_slice(), b as u32, id as u32)
      set_vocab_entry(inout tok_off, inout tok_len, inout vb, inout is_special, id, one.as_slice(), 0)
      one.free()
      b = b + 1
    }}
    // Scattered high special ID at 500 (leaving 258..500 as empty gaps)
    tok_add_special(inout t, "<|endoftext|>", 500); set_vocab_entry(inout tok_off, inout tok_len, inout vb, inout is_special, 500, "<|endoftext|>", 1)

    let raw_s = "<|bos|>hello<|endoftext|><|eos|>"
    let raw = copy_slice_to_buf(raw_s)
    let ord_ids = core_bpe_encode_ordinary(t, raw_s)
    let mut toks_ord = BufU32::new()
    let mut spans_ord = Buf<usize>::new()
    vec32_to_toks_and_spans(ord_ids, tok_len, inout toks_ord, inout spans_ord)
    let mut out_ord = BufU8::zeros(raw.len)
    check (bpe_verify_and_decode_with_vocab(raw, toks_ord, spans_ord, tok_off, tok_len, vb, is_special, 0, inout out_ord) == 1)
    check (bufs_equal(out_ord, raw) == 1)

    let spec_ids = core_bpe_encode_with_special(t, raw_s)
    let mut stoks = BufU32::new()
    let mut sspans = Buf<usize>::new()
    vec32_to_toks_and_spans(spec_ids, tok_len, inout stoks, inout sspans)
    let mut out_spec = BufU8::zeros(raw.len)
    check (verify_once_then_check_special_policy(raw, stoks, sspans, tok_off, tok_len, vb, is_special, inout out_spec) == 1)
    check (bufs_equal(out_spec, raw) == 1)

    // Verify low special ID 0 alone and low special ID 1 alone are each blocked under allow_special == 0 and allowed under allow_special == 1!
    let bos_txt = copy_slice_to_buf("<|bos|>")
    let mut low0 = BufU32::new(); low0.push(0)
    let mut sp0 = Buf<usize>::new(); sp0.push(0); sp0.push(7)
    let mut out0 = BufU8::zeros(bos_txt.len)
    check (verify_once_then_check_special_policy(bos_txt, low0, sp0, tok_off, tok_len, vb, is_special, inout out0) == 1)
    check (bufs_equal(out0, bos_txt) == 1)

    let eos_txt = copy_slice_to_buf("<|eos|>")
    let mut low1 = BufU32::new(); low1.push(1)
    let mut sp1 = Buf<usize>::new(); sp1.push(0); sp1.push(7)
    let mut out1 = BufU8::zeros(eos_txt.len)
    check (verify_once_then_check_special_policy(eos_txt, low1, sp1, tok_off, tok_len, vb, is_special, inout out1) == 1)
    check (bufs_equal(out1, eos_txt) == 1)

    out0.free(); out1.free(); out_ord.free(); out_spec.free(); bos_txt.free(); eos_txt.free(); raw.free()
    low0.free(); sp0.free(); low1.free(); sp1.free()
    stoks.free(); sspans.free(); toks_ord.free(); spans_ord.free()
    vec32_free(move ord_ids); vec32_free(move spec_ids)
    core_bpe_free(move t)
    tok_off.free(); tok_len.free(); is_special.free(); vb.free()
  }}
}}
"#,
        js_string_literal(fl_path.to_str().unwrap())
    );

    let test_file = tmp.join("pkg_tokenizer_integration.fl");
    std::fs::write(&test_file, test_src).expect("write pkg_tokenizer_integration.fl");

    let out = Command::new(flint_bin())
        .current_dir(&root)
        .args(["test", test_file.to_str().unwrap()])
        .output()
        .expect("spawn flint test on pkg:tokenizer integration");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let _ = std::fs::remove_dir_all(&tmp);
    assert!(
        out.status.success(),
        "pkg:tokenizer integration test failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("2 test(s) passed; 0 failed"),
        "expected 2 passing pkg:tokenizer integration tests:\n{stdout}"
    );
}
