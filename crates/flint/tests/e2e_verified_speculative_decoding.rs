#![forbid(unsafe_code)]
//! End-to-end verification, standalone proof-trace checking, negative prover mutation suite,
//! and cross-target (ARM64, WASM32, x86-64 Linux ELF) equivalence tests for
//! `examples/verified_speculative_decoding.fl`.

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
        let local_p = std::env::temp_dir().join(format!("flint_spec_x64_{tag}_{pid}_{seq}.elf"));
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
        let local_p = std::env::temp_dir().join(format!("flint_spec_x64_{tag}_{pid}_{seq}.elf"));
        let remote_p = format!("/tmp/flint_spec_x64_{tag}_{pid}_{seq}.elf");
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
        let work_dir =
            std::env::temp_dir().join(format!("flint_spec_x64_docker_{tag}_{pid}_{seq}"));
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
        "flint_spec_decoding_{tag}_{}_{}",
        std::process::id(),
        id
    ));
    let _ = std::fs::create_dir_all(&d);
    d
}

fn copy_dir_recursive(src: &Path, dst: &Path) {
    std::fs::create_dir_all(dst).expect("create target proof cache dir");
    for entry in std::fs::read_dir(src).expect("read proof cache dir") {
        let entry = entry.expect("proof cache entry");
        let ty = entry.file_type().expect("entry file type");
        let dst_path = dst.join(entry.file_name());
        if ty.is_dir() {
            copy_dir_recursive(&entry.path(), &dst_path);
        } else {
            std::fs::copy(entry.path(), dst_path).expect("copy proof cache file");
        }
    }
}

/// Warm a fresh per-test temp dir's `.flint/proof_cache` once from the unmodified baseline so
/// unchanged sibling functions hit ONLY this fresh run's cache while every mutated function
/// (whose AST/body/signature digest changed) always re-proves 100% cold from scratch.
fn warm_baseline_proof_cache(
    root: &Path,
    tmp: &Path,
    base_src: &str,
    strict_termination: bool,
    jobs: Option<&str>,
) -> PathBuf {
    let base_dir = tmp.join("baseline");
    std::fs::create_dir_all(&base_dir).expect("create baseline dir");
    let base_fl = base_dir.join("verified_speculative_decoding.fl");
    std::fs::write(&base_fl, base_src).expect("write baseline source");
    let mut cmd = Command::new(flint_bin());
    cmd.current_dir(root);
    if let Some(j) = jobs {
        cmd.env("FLINT_PROOF_JOBS", j);
    }
    cmd.arg("check");
    if strict_termination {
        cmd.arg("--strict-termination");
    }
    cmd.arg(base_fl.to_str().unwrap());
    let out = cmd.output().expect("spawn baseline flint check");
    assert!(
        out.status.success(),
        "baseline flint check failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let cache_dir = base_dir.join(".flint").join("proof_cache");
    assert!(
        cache_dir.exists(),
        "expected warmed baseline proof cache at `{}`",
        cache_dir.display()
    );
    cache_dir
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
fn verified_speculative_decoding_proves_and_passes_standalone_checker() {
    let root = workspace_root();
    let fl_path = root.join("examples/verified_speculative_decoding.fl");
    let tmp = unique_tmp_dir("proof_trace");
    let trace_path = tmp.join("spec_decoding_trace.json");

    // Run both 100% cold `flint check --no-cache --strict-termination` and
    // `flint explain --proof --strict-termination --emit-proof-trace` in parallel (2x12 = 24 jobs).
    let bin = flint_bin();
    std::thread::scope(|s| {
        let h_chk = s.spawn(|| {
            let chk = Command::new(&bin)
                .current_dir(&root)
                .env("FLINT_PROOF_JOBS", "12")
                .args([
                    "check",
                    "--no-cache",
                    "--strict-termination",
                    fl_path.to_str().unwrap(),
                ])
                .output()
                .expect("spawn flint check --no-cache --strict-termination");
            assert!(
                chk.status.success(),
                "flint check --no-cache --strict-termination failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&chk.stdout),
                String::from_utf8_lossy(&chk.stderr)
            );
        });
        let h_exp = s.spawn(|| {
            let out = Command::new(&bin)
                .current_dir(&root)
                .env("FLINT_PROOF_JOBS", "12")
                .args([
                    "explain",
                    "--proof",
                    "--strict-termination",
                    "--emit-proof-trace",
                    trace_path.to_str().unwrap(),
                    fl_path.to_str().unwrap(),
                ])
                .output()
                .expect("spawn flint explain --proof --strict-termination");
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                out.status.success(),
                "flint explain --proof --strict-termination failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
            );
            assert!(
                stdout.contains("0 sorry, 0 Unsafe, 0 @trusted"),
                "expected zero axioms/unchecked in proof report:\n{stdout}"
            );
        });
        h_chk.join().expect("flint check thread panicked");
        h_exp.join().expect("flint explain thread panicked");
    });

    let chk = Command::new(check_proof_bin())
        .args([
            "--source",
            fl_path.to_str().unwrap(),
            "--strict-termination",
            trace_path.to_str().unwrap(),
        ])
        .output()
        .expect("spawn flint-check-proof");
    let chk_out = String::from_utf8_lossy(&chk.stdout);
    let chk_err = String::from_utf8_lossy(&chk.stderr);
    let _ = std::fs::remove_dir_all(&tmp);
    assert!(
        chk.status.success(),
        "flint-check-proof rejected valid speculative decoding trace:\nstdout:\n{chk_out}\nstderr:\n{chk_err}"
    );
    assert!(
        chk_out.starts_with("OK (source-bound): verified "),
        "unexpected flint-check-proof output:\n{chk_out}"
    );
}

#[test]
#[ignore = "slow: adversarial draft-ignoring & forged-meter attack tests against both flint and flint-check-proof (run with -- --include-ignored)"]
fn verified_speculative_decoding_item17_attacks_rejected_by_prover_and_checker() {
    let root = workspace_root();
    let fl_path = root.join("examples/verified_speculative_decoding.fl");
    let orig = std::fs::read_to_string(&fl_path).expect("read verified_speculative_decoding.fl");
    let tmp = unique_tmp_dir("item17_attacks");

    // Emit a real valid proof trace for the unmutated source AND warm ONE fresh baseline
    // `.flint/proof_cache` in parallel so unchanged sibling functions hit ONLY this fresh run's
    // cache while every mutated/attacked function re-proves 100% cold from scratch.
    let valid_trace = tmp.join("valid_trace.json");
    let base_cache = std::thread::scope(|s| {
        let h_emit = s.spawn(|| {
            let emit = Command::new(flint_bin())
                .current_dir(&root)
                .env("FLINT_PROOF_JOBS", "12")
                .args([
                    "explain",
                    "--proof",
                    "--strict-termination",
                    "--emit-proof-trace",
                    valid_trace.to_str().unwrap(),
                    fl_path.to_str().unwrap(),
                ])
                .output()
                .expect("emit valid proof trace");
            assert!(
                emit.status.success(),
                "failed to emit baseline proof trace:\n{}\n{}",
                String::from_utf8_lossy(&emit.stdout),
                String::from_utf8_lossy(&emit.stderr)
            );
        });
        let h_cache = s.spawn(|| {
            warm_baseline_proof_cache(&root, &tmp, &orig, true, Some("12"))
        });
        h_emit.join().expect("emit trace thread panicked");
        h_cache.join().expect("warm baseline cache thread panicked")
    });

    let ck_start = orig
        .find("pub fn spec_decode_const_k(")
        .expect("spec_decode_const_k");
    let ck_body_start = orig[ck_start..]
        .find("\n{\n  let n = out.len\n  trace.pos[0] = 0")
        .map(|o| ck_start + o)
        .expect("spec_decode_const_k body start");
    let ck_body_end = orig[ck_body_start..]
        .find("\n} proof { omega }")
        .map(|o| ck_body_start + o)
        .expect("spec_decode_const_k body end");
    let ck_body_orig = orig[ck_body_start..ck_body_end].to_string();

    let sre_start = orig.find("fn spec_round_emit(").expect("spec_round_emit");
    let sre_body_start = orig[sre_start..]
        .find("\n{\n  let n = out.len\n  let m = spec_batch_and_accept(")
        .map(|o| sre_start + o)
        .expect("spec_round_emit body start");
    let sre_body_end = orig[sre_body_start..]
        .find("\n} proof { omega }")
        .map(|o| sre_body_start + o)
        .expect("spec_round_emit body end");
    let sre_body_orig = orig[sre_body_start..sre_body_end].to_string();

    let attacks: Vec<(&str, String, &str)> = vec![
        // Attack A1: Replace `spec_decode_const_k` with `ar_decode` + dummy `pos += k + 1` loop
        // counting `rounds = ceil(n / (k + 1))` without touching `meter` or `trace`.
        (
            "attack_A1_ar_decode_plus_dummy_k_plus_1_loop",
            ck_body_orig.clone(),
            r#"
{
  let n = out.len
  ar_decode(v, next, arg, n, inout out, inout st)
  let mut pos: usize = 0
  let mut rounds: usize = 0
  while pos < n
    invariant pos <= n && n == out.len && n >= 1 && n <= 1000000 && k >= 1 && k <= 1000000
    invariant rounds <= pos && ((pos > 0) => (rounds >= 1))
    invariant (pos < n) => (pos == rounds * (k + 1))
    invariant (pos == n) => ((rounds - 1) * (k + 1) < n && n <= rounds * (k + 1))
    decreases n - pos
  {
    let next_p = if pos + k + 1 <= n { pos + k + 1 } else { n }
    pos = next_p
    rounds = rounds + 1
  }
  rounds"#,
        ),
        // Attack A2: `ar_decode` + dummy `pos += k + 1` loop that ALSO manually populates
        // `meter.calls`, `meter.s0`, `meter.off`, `meter.k`, `trace.pos`, `trace.tok_batch`
        // without checking `draft` or calling `target_batch`.
        (
            "attack_A2_ar_decode_plus_forged_meter_and_trace",
            ck_body_orig.clone(),
            r#"
{
  let n = out.len
  ar_decode(v, next, arg, n, inout out, inout st)
  trace.pos[0] = 0
  let mut pos: usize = 0
  let mut rounds: usize = 0
  while pos < n
    invariant pos <= n && n == out.len && n >= 1 && n <= 1000000 && k >= 1 && k <= 1000000
    invariant rounds <= pos && meter.calls == rounds
    invariant trace.pos.len >= n + 1 && trace.tok_batch.len >= n
    invariant meter.s0.len >= n && meter.off.len >= n && meter.k.len >= n
    invariant st.len == n + 1 && draft.len >= n * k
    decreases n - pos
  {
    let next_p = if pos + k + 1 <= n { pos + k + 1 } else { n }
    meter.s0[rounds] = st[pos]
    meter.off[rounds] = rounds * k
    meter.k[rounds] = k
    meter.calls = rounds + 1
    trace.pos[rounds + 1] = next_p
    let mut i: usize = pos
    while i < next_p
      invariant pos <= i && i <= next_p && next_p <= n && trace.tok_batch.len >= n
      decreases next_p - i
    {
      trace.tok_batch[i] = rounds
      i = i + 1
    }
    pos = next_p
    rounds = rounds + 1
  }
  meter.calls"#,
        ),
        // Attack B1: `spec_round_emit` ignores draft and skips `target_batch`, emitting 1 token.
        (
            "attack_B1_spec_round_ignores_draft_skips_target_batch",
            sre_body_orig,
            r#"
{
  let n = out.len
  let m: usize = 0
  let sm = st[ra.pos]
  let su = sm as usize
  let tm = arg[su]
  emit_next(v, next, arg, ra.pos + m, sm, tm, inout out, inout st)
  spec_kv_rollback_len(ra.pos, ra.k, m, n)"#,
        ),
        // Attack B2: `spec_batch_and_accept` calls real `target_batch` (updating `meter`) but
        // ignores the draft and forces `0` accepted tokens (1 token emitted per round).
        (
            "attack_B2_calls_target_batch_but_ignores_draft_emits_one",
            "  target_batch(v, next, arg, s0, draft, off, k, inout bufs, inout meter)\n  accept_prefix(v, next, arg, pos, draft, off, k, bufs.ds, bufs.bt, inout out, inout st)".to_string(),
            "  target_batch(v, next, arg, s0, draft, off, k, inout bufs, inout meter)\n  0",
        ),
        // Attack C1: `ar_decode` + post-hoc draft scan forging `trace.pos` and `meter.calls`
        // without calling `target_batch` to evaluate diverged draft rollout `(ds1, bt1)`.
        (
            "attack_C1_forged_trace_without_diverged_ds1_bt1",
            ck_body_orig,
            r#"
{
  let n = out.len
  ar_decode(v, next, arg, n, inout out, inout st)
  trace.pos[0] = 0
  let mut pos: usize = 0
  let mut rounds: usize = 0
  while pos < n
    invariant pos <= n && n == out.len && n >= 1 && n <= 1000000 && k >= 1 && k <= 1000000
    invariant rounds <= pos && meter.calls == rounds
    invariant trace.pos.len >= n + 1 && trace.tok_batch.len >= n
    invariant meter.s0.len >= n && meter.off.len >= n && meter.k.len >= n
    invariant st.len == n + 1 && draft.len >= n * k
    decreases n - pos
  {
    let mut m: usize = 0
    while m < k && pos + m + 1 < n
      invariant m <= k && pos + m < n && rounds * k + k <= draft.len
      decreases k - m
    {
      if draft[rounds * k + m] != out[pos + m] { break }
      m = m + 1
    }
    let next_p = pos + m + 1
    meter.s0[rounds] = st[pos]
    meter.off[rounds] = rounds * k
    meter.k[rounds] = k
    meter.calls = rounds + 1
    trace.pos[rounds + 1] = next_p
    pos = next_p
    rounds = rounds + 1
  }
  meter.calls"#,
        ),
        // Attack C2: `spec_decode_const_k` returns fabricated `(out.len + k) / (k + 1)` instead of `meter.calls`.
        (
            "attack_C2_returns_fabricated_ceil_not_meter_calls",
            "  prove_trace_speedup(out.len, k, meter.calls, draft, out, trace.pos, meter.off, meter.k)\n  meter.calls".to_string(),
            "  prove_trace_speedup(out.len, k, meter.calls, draft, out, trace.pos, meter.off, meter.k)\n  (out.len + k) / (k + 1)",
        ),
    ];

    let bin = flint_bin();
    let chk_bin = check_proof_bin();
    let next_idx = AtomicUsize::new(0);
    let workers = 6usize.min(attacks.len().max(1));
    std::thread::scope(|s| {
        for _ in 0..workers {
            let attacks_ref = &attacks;
            let idx_ref = &next_idx;
            let orig = &orig;
            let root = &root;
            let tmp = &tmp;
            let base_cache = &base_cache;
            let bin = &bin;
            let chk_bin = &chk_bin;
            let valid_trace = &valid_trace;
            s.spawn(move || loop {
                let i = idx_ref.fetch_add(1, Ordering::Relaxed);
                if i >= attacks_ref.len() {
                    break;
                }
                let (name, needle, replacement) = &attacks_ref[i];
                assert!(
                    orig.contains(needle.as_str()),
                    "[{name}] attack target snippet not found"
                );
                let mutated = orig.replacen(needle.as_str(), replacement, 1);
                assert_ne!(mutated, *orig, "[{name}] attack produced identical source");
                let att_dir = tmp.join(format!("a_{name}"));
                copy_dir_recursive(base_cache, &att_dir.join(".flint").join("proof_cache"));
                let att_path = att_dir.join(format!("{name}.fl"));
                std::fs::write(&att_path, &mutated).expect("write attack file");

                // 1. Prover (`flint check --strict-termination`) MUST fail with F401.
                let out = Command::new(bin)
                    .current_dir(root)
                    .env("FLINT_PROOF_JOBS", "4")
                    .args([
                        "check",
                        "--strict-termination",
                        att_path.to_str().unwrap(),
                    ])
                    .output()
                    .expect("spawn flint check on attack");
                let combined = format!(
                    "{}\n{}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
                assert!(
                    !out.status.success(),
                    "[{name}] adversarial attack unexpectedly passed flint check:\n{combined}"
                );
                assert!(
                    combined.contains("F401"),
                    "[{name}] expected F401 proof failure diagnostic, got:\n{combined}"
                );

                // 2. Standalone checker (`flint-check-proof --source --strict-termination`) MUST reject.
                let chk = Command::new(chk_bin)
                    .args([
                        "--source",
                        att_path.to_str().unwrap(),
                        "--strict-termination",
                        valid_trace.to_str().unwrap(),
                    ])
                    .output()
                    .expect("spawn flint-check-proof on attack");
                assert!(
                    !chk.status.success(),
                    "[{name}] flint-check-proof unexpectedly accepted mutated source:\n{}\n{}",
                    String::from_utf8_lossy(&chk.stdout),
                    String::from_utf8_lossy(&chk.stderr)
                );
            });
        }
    });

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
#[ignore = "slow: 23-mutant speculative decoding proof mutation suite (run with -- --include-ignored)"]
fn verified_speculative_decoding_mutation_kills_all_broken_proofs() {
    let root = workspace_root();
    let fl_path = root.join("examples/verified_speculative_decoding.fl");
    let orig = std::fs::read_to_string(&fl_path).expect("read verified_speculative_decoding.fl");
    let tmp = unique_tmp_dir("mutants");

    let mutants: [(&str, &str, &str); 23] = [
        // (a) Decoder that does NOT stop at the first wrong draft token:
        (
            "accept_does_not_stop_at_first_wrong_draft",
            "    if draft[off + j] != bt[j] { return j }\n",
            "",
        ),
        (
            "accept_prefix_copies_all_k_ignoring_mismatch",
            "  copy_accepted_prefix(v, next, arg, pos, draft, off, m, ds, bt, inout out, inout st)\n  m",
            "  let bad_m = if k <= max_acc { k } else { max_acc }\n  copy_accepted_prefix(v, next, arg, pos, draft, off, bad_m, ds, bt, inout out, inout st)\n  bad_m",
        ),
        // (b) Decoder that uses target results from AFTER a wrong draft token:
        (
            "emit_uses_bt_k_after_mismatch",
            "  let tm = bufs.bt[m]",
            "  let tm = if ra.k < bufs.bt.len { bufs.bt[ra.k] } else { bufs.bt[m] }",
        ),
        (
            "emit_uses_bt_m_plus_1_after_mismatch",
            "  let tm = bufs.bt[m]",
            "  let tm = if m + 1 < bufs.bt.len { bufs.bt[m + 1] } else { bufs.bt[m] }",
        ),
        (
            "emit_uses_ds_k_state_after_mismatch",
            "  let sm = bufs.ds[m]",
            "  let sm = if ra.k < bufs.ds.len { bufs.ds[ra.k] } else { bufs.ds[m] }",
        ),
        // (c) Anti-draft-ignoring & end-to-end ceil(n / (k + 1)) speedup mutants (including w2):
        (
            "w2_spec_round_ignores_draft_emits_one",
            "  let n = out.len\n  let m = spec_batch_and_accept(v, next, arg, ra.pos, draft, ra.off, ra.k, inout out, inout st, inout bufs, inout meter)\n  let sm = bufs.ds[m]\n  let tm = bufs.bt[m]\n  emit_next(v, next, arg, ra.pos + m, sm, tm, inout out, inout st)\n  spec_kv_rollback_len(ra.pos, ra.k, m, n)",
            "  let n = out.len\n  let m: usize = 0\n  let sm = st[ra.pos]\n  let su = sm as usize\n  let tm = arg[su]\n  emit_next(v, next, arg, ra.pos + m, sm, tm, inout out, inout st)\n  spec_kv_rollback_len(ra.pos, ra.k, m, n)",
        ),
        (
            "w2_spec_round_drops_maximality_breaks_spec_decode",
            "  ensures (result < ra.pos + ra.k + 1 && result < out.len) => (draft[ra.off + (result - ra.pos - 1)] != out[result - 1])\n",
            "",
        ),
        (
            "spec_decode_skips_const_k_speedup_path",
            "  if const_k == 1 && draft.len >= n * k0 {\n    return spec_decode_const_k(v, next, arg, draft, k0, inout out, inout st, inout bufs, inout meter, inout trace)\n  }\n",
            "",
        ),
        (
            "draft_ignoring_decoder_returns_zero_acc",
            "  let mut j: usize = 0\n  while j < k && j < max_acc",
            "  return 0\n  let mut j: usize = 0\n  while j < k && j < max_acc",
        ),
        (
            "off_by_one_maximal_acceptance",
            "  while j < k && j < max_acc",
            "  while j + 1 < k && j < max_acc",
        ),
        // Batched target pass (`target_batch`) soundness:
        (
            "target_batch_wrong_initial_state",
            "  ds[0] = s0",
            "  ds[0] = 0",
        ),
        (
            "target_batch_follows_zero_instead_of_draft",
            "    target_batch_state_step(v, next, num_states, j, s_cur, draft[off + j], draft, off, inout ds)",
            "    target_batch_state_step(v, next, num_states, j, s_cur, 0, draft, off, inout ds)",
        ),
        (
            "target_batch_tokens_writes_zero",
            "    bt[j] = arg[s]",
            "    bt[j] = 0",
        ),
        // `emit_next`, `ar_decode`, `spec_decode`, `spec_equals_ar`:
        (
            "emit_next_writes_wrong_token",
            "  out[p] = t\n  let s_next = next[q]",
            "  out[p] = 0\n  let s_next = next[q]",
        ),
        (
            "emit_next_skips_state_transition",
            "  out[p] = t\n  let s_next = next[q]",
            "  out[p] = t\n  let s_next = s",
        ),
        (
            "ar_decode_emits_zero_token",
            "    emit_next(v, next, arg, i, s, arg[su], inout out, inout st)",
            "    emit_next(v, next, arg, i, s, 0, inout out, inout st)",
        ),
        (
            "spec_decode_skips_spec_round",
            "    pos = spec_round(v, next, arg, ra, draft, inout out, inout st, inout bufs, inout meter, inout trace)",
            "    pos = pos + 1",
        ),
        (
            "spec_equals_ar_skips_ar_decode",
            "  ar_decode(v, next, arg, n, inout ar_out, inout ar_st)\n",
            "",
        ),
        // KV-cache rollback exactness & model/draft validators:
        (
            "kv_rollback_discards_all_k",
            "  let rejected = k - accepted",
            "  let rejected = k",
        ),
        (
            "kv_rollback_drops_bonus_slot",
            "  let kept = (pos + k) - rejected\n  kept + 1",
            "  let kept = (pos + k) - rejected\n  kept",
        ),
        (
            "verify_model_skips_state_range_check",
            "  { if next[x] >= (arg.len as u64) { return 0 }; x = x + 1 }",
            "  { x = x + 1 }",
        ),
        (
            "verify_model_skips_arg_token_range_check",
            "  { if (arg[s] as usize) >= v { return 0 }; s = s + 1 }",
            "  { s = s + 1 }",
        ),
        (
            "verify_draft_tokens_skips_range_check",
            "  { if (draft[i] as usize) >= v { return 0 }; i = i + 1 }",
            "  { i = i + 1 }",
        ),
    ];

    let base_cache = warm_baseline_proof_cache(&root, &tmp, &orig, false, None);
    let bin = flint_bin();
    let next_idx = AtomicUsize::new(0);
    let workers = 6usize.min(mutants.len().max(1));
    std::thread::scope(|s| {
        for _ in 0..workers {
            let idx_ref = &next_idx;
            let orig = &orig;
            let root = &root;
            let tmp = &tmp;
            let base_cache = &base_cache;
            let bin = &bin;
            s.spawn(move || loop {
                let i = idx_ref.fetch_add(1, Ordering::Relaxed);
                if i >= mutants.len() {
                    break;
                }
                let (name, needle, replacement) = mutants[i];
                assert!(
                    orig.contains(needle),
                    "[{name}] mutation target snippet not found in verified_speculative_decoding.fl"
                );
                let mutated = orig.replacen(needle, replacement, 1);
                assert_ne!(mutated, *orig, "[{name}] mutation produced identical source");
                let mut_dir = tmp.join(format!("m_{name}"));
                copy_dir_recursive(base_cache, &mut_dir.join(".flint").join("proof_cache"));
                let mut_path = mut_dir.join(format!("mutant_{name}.fl"));
                std::fs::write(&mut_path, &mutated).expect("write mutant file");

                let out = Command::new(bin)
                    .current_dir(root)
                    .env("FLINT_PROOF_JOBS", "4")
                    .args(["check", mut_path.to_str().unwrap()])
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
            });
        }
    });

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
#[ignore = "slow: cross-target speculative decoding builds re-proving 82 VCs (~40s; run with -- --include-ignored)"]
fn verified_speculative_decoding_corpus_and_cross_target() {
    let root = workspace_root();
    let fl_path = root.join("examples/verified_speculative_decoding.fl");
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

    // Copy into fresh per-test temp dir so target #1 proves 100% cold into `tmp/.flint/proof_cache`
    // and targets #2/#3 reuse ONLY that fresh temp dir's proof cache while running 100% cold codegen.
    let cached_fl = tmp.join("verified_speculative_decoding.fl");
    std::fs::copy(&fl_path, &cached_fl).expect("copy verified_speculative_decoding.fl to tmp");

    // 2. Native ARM64 build + live execution across all 9 stateful target-model scenarios
    let arm_bin = tmp.join("spec_decoding_arm64");
    let build_arm = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "build",
            cached_fl.to_str().unwrap(),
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
    // Expected `1000 + rounds` for cases 1..=9:
    //   1..=8: 32-state deterministic target automaton with v=256:
    //     1: 100% wrong adversarial draft (n=12, K=4 -> 12 rounds)
    //     2: 100% oracle draft (n=15, K=4 -> 3 rounds)
    //     3: partial matches (n=14, K=4 -> 5 rounds)
    //     4: varying K=[1,2,4,8,2,...] (n=20 -> 5 rounds)
    //     5: tail boundary (n=7 < K=8 -> 1 round, no overrun)
    //     6: single-token n=1, wrong draft (K=3 -> 1 round)
    //     7: single-token n=1, matching draft (K=3 -> 1 round)
    //     8: oscillating adversarial + explicit target_batch post-mismatch divergence check (n=10 -> 5 rounds)
    //   9: real ~100k vocabulary (v=100277, num_states=4 -> next.len=401,108, u32 tokens > 65535,
    //      out-of-vocab draft rejection check, non-wrapping oracle n=15, K=4 -> 3 rounds)
    assert_eq!(
        arm_stdout.trim(),
        "1012\n1003\n1005\n1005\n1001\n1001\n1001\n1005\n1003",
        "unexpected ARM64 speculative decoding suite output:\n{arm_stdout}"
    );

    // 3. WASM32 build + live Node.js execution across all 9 cases
    let wasm_path = tmp.join("spec_decoding.wasm");
    let mjs_path = tmp.join("spec_decoding.mjs");
    let build_wasm = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "build",
            "--target",
            "wasm32",
            cached_fl.to_str().unwrap(),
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
        "import * as m from {};\nconst out = [];\nfor (let cid = 1n; cid <= 9n; cid++) out.push(m.run_suite_case(cid).toString());\nconsole.log(out.join(','));\n",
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
        "1012,1003,1005,1005,1001,1001,1001,1005,1003",
        "unexpected WASM32 speculative decoding suite output:\n{wasm_stdout}"
    );

    // 4. Linux x86-64 ELF64 cross-target build + live execution parity with ARM64/WASM32
    let x64_path = tmp.join("spec_decoding_x86_64");
    let build_x64 = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "build",
            "--target",
            "x86_64-linux",
            cached_fl.to_str().unwrap(),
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
    assert_valid_elf64_x86_64("verified_speculative_decoding", &elf_bytes);
    if let Some(x64_stdout) =
        run_x64_live_if_available("verified_speculative_decoding", &elf_bytes)
    {
        assert_eq!(
            x64_stdout.trim(),
            arm_stdout.trim(),
            "x86-64 live speculative decoding suite output diverged from ARM64:\nx86-64:\n{x64_stdout}\nARM64:\n{arm_stdout}"
        );
    }

    let _ = std::fs::remove_dir_all(&tmp);
}
