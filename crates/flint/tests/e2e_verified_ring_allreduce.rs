#![forbid(unsafe_code)]
//! End-to-end verification, standalone proof-trace checking, negative prover mutation suite,
//! and cross-target (ARM64, WASM32, x86-64 Linux ELF) corpus execution tests for
//! `examples/verified_ring_allreduce.fl` (Formally Verified Parameterized Ring All-Reduce
//! for arbitrary N >= 2 GPUs and arbitrary buffer size M >= 0).

mod common;
use common::X86_HOST;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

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
        let local_p = std::env::temp_dir().join(format!("flint_ring_x64_{tag}_{pid}_{seq}.elf"));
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
        let local_p = std::env::temp_dir().join(format!("flint_ring_x64_{tag}_{pid}_{seq}.elf"));
        let remote_p = format!("/tmp/flint_ring_x64_{tag}_{pid}_{seq}.elf");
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
            std::env::temp_dir().join(format!("flint_ring_x64_docker_{tag}_{pid}_{seq}"));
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

struct CachedRingEnv {
    dir: PathBuf,
    fl_path: PathBuf,
    trace_path: PathBuf,
}

fn cached_ring_env() -> &'static CachedRingEnv {
    static ENV: OnceLock<CachedRingEnv> = OnceLock::new();
    ENV.get_or_init(|| {
        let root = workspace_root();
        let src_path = root.join("examples/verified_ring_allreduce.fl");
        let dir = unique_tmp_dir("cached_env");
        let fl_path = dir.join("verified_ring_allreduce.fl");
        let trace_path = dir.join("ring_allreduce_trace.json");
        std::fs::copy(&src_path, &fl_path).expect("copy verified_ring_allreduce.fl to tmp");

        // Run `flint check --strict-termination` (cold into fresh `dir/.flint/proof_cache`) and
        // `flint explain --proof --strict-termination --emit-proof-trace` in parallel (2x12 = 24 jobs)
        // so the test binary pays only one wall-clock prove pass without oversubscription.
        // `explain` runs with `--no-cache`: with a shared cache, `check` can find proofs that
        // `explain` saved first, and then it is not a cold run.
        let bin = flint_bin();
        std::thread::scope(|s| {
            let h_chk = s.spawn(|| {
                let chk = Command::new(&bin)
                    .current_dir(&root)
                    .env("FLINT_PROOF_JOBS", "12")
                    .args(["check", "--strict-termination", fl_path.to_str().unwrap()])
                    .output()
                    .expect("spawn flint check --strict-termination");
                let stdout = String::from_utf8_lossy(&chk.stdout);
                assert!(
                    chk.status.success(),
                    "flint check --strict-termination failed:\nstdout:\n{stdout}\nstderr:\n{}",
                    String::from_utf8_lossy(&chk.stderr)
                );
                assert!(
                    !stdout.contains("[CACHED]"),
                    "baseline check in fresh temp dir must run 100% cold:\n{stdout}"
                );
            });
            let h_exp = s.spawn(|| {
                let exp = Command::new(&bin)
                    .current_dir(&root)
                    .env("FLINT_PROOF_JOBS", "12")
                    .args([
                        "explain",
                        "--proof",
                        "--no-cache",
                        "--strict-termination",
                        "--emit-proof-trace",
                        trace_path.to_str().unwrap(),
                        fl_path.to_str().unwrap(),
                    ])
                    .output()
                    .expect("spawn flint explain --proof --strict-termination");
                let stdout = String::from_utf8_lossy(&exp.stdout);
                let stderr = String::from_utf8_lossy(&exp.stderr);
                assert!(
                    exp.status.success(),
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

        CachedRingEnv {
            dir,
            fl_path,
            trace_path,
        }
    })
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
        "flint-check-proof binary missing at `{}` (build with `cargo build --release --bin flint-check-proof`)",
        p.display()
    );
    p
}

fn unique_tmp_dir(tag: &str) -> PathBuf {
    let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!(
        "flint_ring_allreduce_{tag}_{}_{}",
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
fn warm_baseline_proof_cache(root: &Path, tmp: &Path, base_src: &str) -> PathBuf {
    let base_dir = tmp.join("baseline");
    std::fs::create_dir_all(&base_dir).expect("create baseline dir");
    let base_fl = base_dir.join("verified_ring_allreduce.fl");
    std::fs::write(&base_fl, base_src).expect("write baseline source");
    let out = Command::new(flint_bin())
        .current_dir(root)
        .args(["check", base_fl.to_str().unwrap()])
        .output()
        .expect("spawn baseline flint check");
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
fn verified_ring_allreduce_proves_and_passes_standalone_checker() {
    let root = workspace_root();
    let fl_path = root.join("examples/verified_ring_allreduce.fl");
    let env = cached_ring_env();

    // Run explicit 100% cold `flint check --no-cache --strict-termination` alongside
    // strict standalone `flint-check-proof --source --strict-termination` (NO --allow-unbound-fn!).
    std::thread::scope(|s| {
        let h_nocache = s.spawn(|| {
            let chk = Command::new(flint_bin())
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
        let h_proof = s.spawn(|| {
            let t0 = Instant::now();
            let chk = Command::new(check_proof_bin())
                .args([
                    "--source",
                    env.fl_path.to_str().unwrap(),
                    "--strict-termination",
                    env.trace_path.to_str().unwrap(),
                ])
                .output()
                .expect("spawn flint-check-proof");
            let elapsed = t0.elapsed();
            let chk_out = String::from_utf8_lossy(&chk.stdout);
            let chk_err = String::from_utf8_lossy(&chk.stderr);
            assert!(
                chk.status.success(),
                "flint-check-proof rejected valid Ring All-Reduce trace ({elapsed:?}):\nstdout:\n{chk_out}\nstderr:\n{chk_err}"
            );
            assert!(
                chk_out.starts_with("OK (source-bound): verified "),
                "unexpected flint-check-proof output:\n{chk_out}"
            );
        });
        h_nocache.join().expect("flint check --no-cache thread panicked");
        h_proof.join().expect("flint-check-proof thread panicked");
    });
}

#[test]
fn verified_ring_allreduce_interleaved_matches_full_buf_runtime() {
    let root = workspace_root();
    let env = cached_ring_env();
    let wasm_path = env.dir.join("ring_interleaved_runtime.wasm");
    let mjs_path = env.dir.join("ring_interleaved_runtime.mjs");

    // Build WASM32 reusing the warmed per-function proof cache inside `env.dir/.flint/proof_cache`.
    let build_wasm = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "build",
            "--strict-termination",
            "--target",
            "wasm32",
            env.fl_path.to_str().unwrap(),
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

    // Run both `ring_allreduce_interleaved_checked` and `ring_allreduce_full_buf_checked` across
    // varied `(n, m)` shapes (including `m = 0`, `m < n`, `m == n`, `m % n != 0`, `m > n`, and
    // `n = 1, 2, 3, 4, 7, 8`) and assert bit-for-bit equality on every coordinate & flat index.
    let runner_script = format!(
        r#"import * as m from {};
const cases = [
  [1, 0], [1, 1], [1, 5],
  [2, 0], [2, 1], [2, 5],
  [3, 0], [3, 2], [3, 3], [3, 7],
  [4, 0], [4, 3], [4, 16], [4, 19],
  [7, 0], [7, 5], [7, 13], [7, 50],
  [8, 0], [8, 3], [8, 8], [8, 25],
];
const failures = [];
for (const [n, mv] of cases) {{
  const res = m.ring_interleaved_vs_full_buf_sim(n, mv);
  if (res !== 1n) failures.push(`(${{n}},${{mv}})=>${{res}}`);
}}
if (failures.length > 0) {{
  console.error("INTERLEAVED_MISMATCH:" + failures.join(","));
  process.exit(1);
}}
const suite = [];
for (let cid = 1n; cid <= 15n; cid++) suite.push(m.run_suite_case(cid).toString());
console.log("OK:" + cases.length + ":" + suite.join(","));
"#,
        js_string_literal(mjs_path.to_str().unwrap())
    );
    let runner_path = env.dir.join("run_interleaved_runtime.mjs");
    std::fs::write(&runner_path, runner_script).expect("write interleaved runtime runner");
    let node_out = Command::new("node")
        .arg(&runner_path)
        .output()
        .expect("run node on WASM32 interleaved module");
    let stdout = String::from_utf8_lossy(&node_out.stdout);
    let stderr = String::from_utf8_lossy(&node_out.stderr);
    assert!(
        node_out.status.success(),
        "WASM32 interleaved vs full_buf runtime test failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert_eq!(
        stdout.trim(),
        "OK:22:1,1,1,1,1,1,1,0,0,1,1,1,1,0,0",
        "unexpected interleaved runtime output:\n{stdout}"
    );

    // Also run the exact same 22 `(n, m)` interleaved-vs-full_buf shapes + 15 suite cases
    // live on ARM64 AND x86-64 Linux (reusing `env.dir/.flint/proof_cache`)!
    let orig_src = std::fs::read_to_string(&env.fl_path).expect("read cached ring_allreduce.fl");
    let main_needle = "fn main() with { Fs } {\n  let mut cid: u64 = 1\n  while cid <= 15 { Fs.print_u64(run_suite_case(cid)); cid = cid + 1 }\n}";
    assert!(
        orig_src.contains(main_needle),
        "expected main() in examples/verified_ring_allreduce.fl"
    );
    let interleaved_main = r#"fn main() with { Fs } {
  let mut ok_count: u64 = 0
  ok_count = ok_count + ring_interleaved_vs_full_buf_sim(1, 0)
  ok_count = ok_count + ring_interleaved_vs_full_buf_sim(1, 1)
  ok_count = ok_count + ring_interleaved_vs_full_buf_sim(1, 5)
  ok_count = ok_count + ring_interleaved_vs_full_buf_sim(2, 0)
  ok_count = ok_count + ring_interleaved_vs_full_buf_sim(2, 1)
  ok_count = ok_count + ring_interleaved_vs_full_buf_sim(2, 5)
  ok_count = ok_count + ring_interleaved_vs_full_buf_sim(3, 0)
  ok_count = ok_count + ring_interleaved_vs_full_buf_sim(3, 2)
  ok_count = ok_count + ring_interleaved_vs_full_buf_sim(3, 3)
  ok_count = ok_count + ring_interleaved_vs_full_buf_sim(3, 7)
  ok_count = ok_count + ring_interleaved_vs_full_buf_sim(4, 0)
  ok_count = ok_count + ring_interleaved_vs_full_buf_sim(4, 3)
  ok_count = ok_count + ring_interleaved_vs_full_buf_sim(4, 16)
  ok_count = ok_count + ring_interleaved_vs_full_buf_sim(4, 19)
  ok_count = ok_count + ring_interleaved_vs_full_buf_sim(7, 0)
  ok_count = ok_count + ring_interleaved_vs_full_buf_sim(7, 5)
  ok_count = ok_count + ring_interleaved_vs_full_buf_sim(7, 13)
  ok_count = ok_count + ring_interleaved_vs_full_buf_sim(7, 50)
  ok_count = ok_count + ring_interleaved_vs_full_buf_sim(8, 0)
  ok_count = ok_count + ring_interleaved_vs_full_buf_sim(8, 3)
  ok_count = ok_count + ring_interleaved_vs_full_buf_sim(8, 8)
  ok_count = ok_count + ring_interleaved_vs_full_buf_sim(8, 25)
  Fs.print_u64(ok_count)
  let mut cid: u64 = 1
  while cid <= 15 { Fs.print_u64(run_suite_case(cid)); cid = cid + 1 }
}"#;
    let harness_fl = env.dir.join("ring_interleaved_harness.fl");
    std::fs::write(&harness_fl, orig_src.replacen(main_needle, interleaved_main, 1))
        .expect("write ring_interleaved_harness.fl");
    let expected_native = "22\n1\n1\n1\n1\n1\n1\n1\n0\n0\n1\n1\n1\n1\n0\n0";

    // Build & execute all 22 `(n, m)` interleaved-vs-full_buf shapes + 15 suite cases live on ARM64 AND x86-64 Linux!
    let arm_bin = env.dir.join("ring_interleaved_arm64");
    let build_arm = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "build",
            "--strict-termination",
            harness_fl.to_str().unwrap(),
            "-o",
            arm_bin.to_str().unwrap(),
        ])
        .output()
        .expect("build ARM64 interleaved harness");
    assert!(
        build_arm.status.success(),
        "ARM64 interleaved harness build failed:\n{}\n{}",
        String::from_utf8_lossy(&build_arm.stdout),
        String::from_utf8_lossy(&build_arm.stderr)
    );
    let run_arm = Command::new(&arm_bin)
        .output()
        .expect("run ARM64 interleaved harness");
    assert!(
        run_arm.status.success(),
        "ARM64 interleaved harness failed: {}",
        String::from_utf8_lossy(&run_arm.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run_arm.stdout).trim(),
        expected_native,
        "unexpected ARM64 interleaved 22-shape runtime output"
    );

    let x64_bin = env.dir.join("ring_interleaved_x86_64.elf");
    let build_x64 = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "build",
            "--strict-termination",
            "--target",
            "x86_64-linux",
            harness_fl.to_str().unwrap(),
            "-o",
            x64_bin.to_str().unwrap(),
        ])
        .output()
        .expect("build x86_64-linux interleaved harness");
    assert!(
        build_x64.status.success(),
        "x86_64-linux interleaved harness build failed:\n{}\n{}",
        String::from_utf8_lossy(&build_x64.stdout),
        String::from_utf8_lossy(&build_x64.stderr)
    );
    let x64_elf = std::fs::read(&x64_bin).expect("read ring_interleaved_x86_64.elf");
    if let Some(x64_out) =
        run_x64_live_if_available("verified_ring_allreduce_interleaved22", &x64_elf)
    {
        assert_eq!(
            x64_out.trim(),
            expected_native,
            "x86-64 live interleaved 22-shape output diverged from WASM32:\n{x64_out}"
        );
    }
}

#[test]
fn verified_ring_allreduce_interleaved_mutants_rejected_in_both_tools() {
    let root = workspace_root();
    let env = cached_ring_env();
    let orig = std::fs::read_to_string(&env.fl_path).expect("read verified_ring_allreduce.fl");
    let orig_trace =
        std::fs::read_to_string(&env.trace_path).expect("read valid ring_allreduce_trace.json");

    // 5 core interleaved schedule mutants tested in BOTH `flint check --strict-termination` (F401)
    // AND `flint-check-proof --source --strict-termination` (both original trace & forged-SHA trace):
    let mutants: [(&str, &str, &str, &str); 5] = [
        (
            "interleaved_rs_send_off_by_one_chunk",
            "    let sc = ring_rs_send_chunk(r, s, n)\n    let cs = starts[sc] as usize\n    let cl = lens[sc] as usize\n    use_lemma ring_row_slice_inbounds(r, cs, cl, n, m)\n    ring_copy_chunk_slice(buf, inout stage, r * m + cs, cs, cl)\n    use_lemma ring_rs_send_extend_lo",
            "    let sc = ring_rs_recv_chunk(r, s, n)\n    let cs = starts[sc] as usize\n    let cl = lens[sc] as usize\n    use_lemma ring_row_slice_inbounds(r, cs, cl, n, m)\n    ring_copy_chunk_slice(buf, inout stage, r * m + cs, cs, cl)\n    use_lemma ring_rs_send_extend_lo",
            "ring_interleaved_rs_send_all",
        ),
        (
            "interleaved_rs_phase_skips_last_step",
            "  let mut s: usize = 0\n  while s < n - 1\n    invariant s <= n - 1 && n >= 2 && n <= 1000000 && m <= 1000000\n    invariant starts.len == n + 1 && lens.len == n && starts[0] == 0 && starts[n] == m\n    invariant inputs_rm.len == n * m && canon_grid.len == m * (n + 1) && buf.len == n * m && stage.len == m",
            "  let mut s: usize = 0\n  while s < n - 2\n    invariant s <= n - 1 && n >= 2 && n <= 1000000 && m <= 1000000\n    invariant starts.len == n + 1 && lens.len == n && starts[0] == 0 && starts[n] == m\n    invariant inputs_rm.len == n * m && canon_grid.len == m * (n + 1) && buf.len == n * m && stage.len == m",
            "ring_interleaved_rs_loop",
        ),
        (
            "interleaved_ag_phase_skips_last_step",
            "  let mut s: usize = 0\n  while s < n - 1\n    invariant s <= n - 1 && n >= 2 && n <= 1000000 && m <= 1000000\n    invariant starts.len == n + 1 && lens.len == n && starts[0] == 0 && starts[n] == m\n    invariant canon_grid.len == m * (n + 1) && buf.len == n * m && stage.len == m",
            "  let mut s: usize = 0\n  while s < n - 2\n    invariant s <= n - 1 && n >= 2 && n <= 1000000 && m <= 1000000\n    invariant starts.len == n + 1 && lens.len == n && starts[0] == 0 && starts[n] == m\n    invariant canon_grid.len == m * (n + 1) && buf.len == n * m && stage.len == m",
            "ring_interleaved_ag_phase",
        ),
        (
            "interleaved_rs_send_reads_dst_instead_of_src_rank",
            "    use_lemma ring_row_slice_inbounds(r, cs, cl, n, m)\n    ring_copy_chunk_slice(buf, inout stage, r * m + cs, cs, cl)\n    use_lemma ring_rs_send_extend_lo",
            "    let nr = ring_next_rank(r, n)\n    use_lemma ring_row_slice_inbounds(nr, cs, cl, n, m)\n    ring_copy_chunk_slice(buf, inout stage, nr * m + cs, cs, cl)\n    use_lemma ring_rs_send_extend_lo",
            "ring_interleaved_rs_send_all",
        ),
        (
            "interleaved_ag_send_off_by_one_chunk",
            "  let sc = ring_ag_send_chunk(r, 0, n)\n  let cs = starts[sc] as usize\n  let cl = lens[sc] as usize",
            "  let sc = ring_ag_recv_chunk(r, 0, n)\n  let cs = starts[sc] as usize\n  let cl = lens[sc] as usize",
            "ring_interleaved_ag_send_s0_one",
        ),
    ];

    let bin = flint_bin();
    let chk_bin = check_proof_bin();
    let base_cache = env.dir.join(".flint").join("proof_cache");

    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for &(name, needle, replacement, expected_fn) in &mutants {
            let root = &root;
            let orig = &orig;
            let orig_trace = &orig_trace;
            let base_cache = &base_cache;
            let bin = &bin;
            let chk_bin = &chk_bin;
            handles.push(s.spawn(move || {
                assert_eq!(
                    orig.matches(needle).count(),
                    1,
                    "[{name}] expected unique mutation target snippet in verified_ring_allreduce.fl"
                );
                let mutated = orig.replacen(needle, replacement, 1);
                assert_ne!(mutated, *orig, "[{name}] mutation produced identical source");
                let mut_dir = env.dir.join(format!("im_{name}"));
                copy_dir_recursive(base_cache, &mut_dir.join(".flint").join("proof_cache"));
                let mut_path = mut_dir.join(format!("mutant_{name}.fl"));
                std::fs::write(&mut_path, &mutated).expect("write mutant file");

                // 1. `flint check --strict-termination` must reject with F401 (reusing cached proofs for
                //    unchanged functions inside the isolated copied cache so only the mutated fn re-proves).
                let out = Command::new(bin)
                    .current_dir(root)
                    .env("FLINT_PROOF_JOBS", "4")
                    .args(["check", "--strict-termination", mut_path.to_str().unwrap()])
                    .output()
                    .expect("spawn flint check on interleaved mutant");
                let combined = format!(
                    "{}\n{}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
                assert!(
                    !out.status.success(),
                    "[{name}] broken interleaved mutant unexpectedly passed `flint check`:\n{combined}"
                );
                assert!(
                    combined.contains("F401"),
                    "[{name}] expected F401 diagnostic from `flint check`, got:\n{combined}"
                );

                // 2. `flint-check-proof --source --strict-termination` must reject the valid trace on the
                //    mutated source (SHA-256 source-binding check).
                let chk_orig = Command::new(chk_bin)
                    .args([
                        "--source",
                        mut_path.to_str().unwrap(),
                        "--strict-termination",
                        env.trace_path.to_str().unwrap(),
                    ])
                    .output()
                    .expect("spawn flint-check-proof on mutant with original trace");
                let chk_orig_text = format!(
                    "{}\n{}",
                    String::from_utf8_lossy(&chk_orig.stdout),
                    String::from_utf8_lossy(&chk_orig.stderr)
                );
                assert!(
                    !chk_orig.status.success(),
                    "[{name}] flint-check-proof unexpectedly accepted mutated source with original trace:\n{chk_orig_text}"
                );

                // 3. Even if the trace's `source_sha256` is forged to match the mutated file,
                //    `flint-check-proof --source --strict-termination` must still reject on the regenerated VC!
                if let (Some(t_idx), Some(f_idx)) = (
                    chk_orig_text.find("trace="),
                    chk_orig_text.find(", file="),
                ) {
                    let orig_sha = &chk_orig_text[t_idx + 6..f_idx];
                    let rest = &chk_orig_text[f_idx + 7..];
                    let mut_sha = rest.split(')').next().unwrap_or("");
                    assert_eq!(orig_sha.len(), 64, "[{name}] unexpected orig_sha: {orig_sha}");
                    assert_eq!(mut_sha.len(), 64, "[{name}] unexpected mut_sha: {mut_sha}");
                    let forged_trace = orig_trace.replace(orig_sha, mut_sha);
                    let forged_path = env.dir.join(format!("forged_trace_{name}.json"));
                    std::fs::write(&forged_path, forged_trace).expect("write forged trace");
                    let chk_forged = Command::new(chk_bin)
                        .args([
                            "--source",
                            mut_path.to_str().unwrap(),
                            "--strict-termination",
                            forged_path.to_str().unwrap(),
                        ])
                        .output()
                        .expect("spawn flint-check-proof on mutant with forged trace");
                    let chk_forged_text = format!(
                        "{}\n{}",
                        String::from_utf8_lossy(&chk_forged.stdout),
                        String::from_utf8_lossy(&chk_forged.stderr)
                    );
                    assert!(
                        !chk_forged.status.success(),
                        "[{name}] flint-check-proof unexpectedly accepted forged-SHA trace:\n{chk_forged_text}"
                    );
                    assert!(
                        chk_forged_text.contains(expected_fn),
                        "[{name}] expected flint-check-proof rejection to identify `{expected_fn}`, got:\n{chk_forged_text}"
                    );
                }
            }));
        }
        for h in handles {
            h.join().expect("interleaved mutant worker panicked");
        }
    });
}

#[test]
#[ignore = "slow: 30-mutant ring all-reduce proof mutation suite (run with -- --include-ignored)"]
fn verified_ring_allreduce_mutation_kills_all_broken_proofs() {
    let root = workspace_root();
    let fl_path = root.join("examples/verified_ring_allreduce.fl");
    let orig = std::fs::read_to_string(&fl_path).expect("read verified_ring_allreduce.fl");
    let tmp = unique_tmp_dir("mutants");

    let mutants: [(&str, &str, &str); 30] = [
        (
            "broken_chunk_len_rem_off_by_one",
            "if c < rem { return base + 1 }",
            "if c <= rem { return base + 1 }",
        ),
        (
            "broken_chunk_len_drop_rem",
            "if c < rem { return base + 1 }",
            "if c < 0 { return base + 1 }",
        ),
        (
            "broken_build_partition_all_in_chunk0",
            "    let clen = ring_chunk_len(c, n, m)",
            "    let mut clen: usize = 0\n    if c == 0 { clen = m }",
        ),
        (
            "broken_verify_partition_drops_balance_check",
            "    if lens[c] != (expected as u64) { return 0 }\n",
            "",
        ),
        (
            "broken_full_buf_skips_elem_allreduce",
            "  ring_allreduce_for_elem_idx(starts, lens, n, m, idx, col, canon, inout psum, inout elem_buf)\n",
            "",
        ),
        (
            "broken_build_partition_skip_cur_advance",
            "let nxt = cur + clen",
            "let nxt = cur",
        ),
        (
            "broken_verify_partition_drop_zero_start",
            "if starts[0] != 0 || starts[n] != (m as u64) { return 0 }",
            "if starts[n] != (m as u64) { return 0 }",
        ),
        (
            "broken_verify_partition_drop_contiguity",
            "    if starts[c + 1] - starts[c] != lens[c] { return 0 }\n",
            "",
        ),
        (
            "broken_find_element_chunk_off_by_one",
            "if idx < end_c { return c }",
            "if idx <= end_c { return c }",
        ),
        (
            "broken_next_rank_self_loop",
            "{ if r + 1 < n { return r + 1 }; 0 }",
            "{ if r + 1 < n { return r }; 0 }",
        ),
        (
            "broken_rs_send_chunk_off_by_one",
            "pub fn ring_rs_send_chunk(r: usize, s: usize, n: usize) -> usize\n  requires n >= 2 && r < n && s < n - 1 && n <= 1000000000000\n  ensures result < n && ((r >= s && result == r - s) || (r < s && result == r + n - s))\n{ ring_mod_sub(r, s, n) }",
            "pub fn ring_rs_send_chunk(r: usize, s: usize, n: usize) -> usize\n  requires n >= 2 && r < n && s < n - 1 && n <= 1000000000000\n  ensures result < n && ((r >= s && result == r - s) || (r < s && result == r + n - s))\n{ ring_mod_sub(r, s + 1, n) }",
        ),
        (
            "broken_rs_recv_chunk_self_race",
            "{ ring_mod_sub(r, s + 1, n) }",
            "{ ring_mod_sub(r, s, n) }",
        ),
        (
            "broken_ag_send_chunk_wrong_owner_offset",
            "{ let nr = ring_next_rank(r, n); ring_mod_sub(nr, s, n) }",
            "{ ring_mod_sub(r, s, n) }",
        ),
        (
            "broken_rs_missing_last_step",
            "  let mut s: usize = 0; let mut cur_rank: usize = c; let mut count: usize = 1\n  while s < n - 1",
            "  let mut s: usize = 0; let mut cur_rank: usize = c; let mut count: usize = 1\n  while s < n - 2",
        ),
        (
            "broken_rs_wrong_initial_rank",
            "let mut s: usize = 0; let mut cur_rank: usize = c; let mut count: usize = 1",
            "let mut s: usize = 0; let mut cur_rank: usize = 0; let mut count: usize = 1",
        ),
        (
            "broken_ag_wrong_owner_start",
            "let owner = ring_prev_rank(c, n); let mut s: usize = 0; let mut frontier: usize = 1",
            "let owner = ring_next_rank(c, n); let mut s: usize = 0; let mut frontier: usize = 1",
        ),
        (
            "broken_ag_missing_last_step",
            "  let owner = ring_prev_rank(c, n); let mut s: usize = 0; let mut frontier: usize = 1\n  while s < n - 1",
            "  let owner = ring_prev_rank(c, n); let mut s: usize = 0; let mut frontier: usize = 1\n  while s < n - 2",
        ),
        (
            "broken_reduce_slice_overflow_guard_dropped",
            "if src[si] > max_val || dst[di] > max_val { return 0 }",
            "if dst[di] > max_val { return 0 }",
        ),
        (
            "broken_prev_rank_self_wrap",
            "{ if r == 0 { return n - 1 }; r - 1 }",
            "{ if r == 0 { return 0 }; r - 1 }",
        ),
        (
            "broken_copy_slice_zeroes_dst",
            "dst[di] = src[si]",
            "dst[di] = 0",
        ),
        // Parameterized buffer-sum proof mutants:
        (
            "broken_rs_elem_buf_missing_last_step",
            "  let mut s: usize = 0\n  let mut cur: usize = c\n  while s < n - 1",
            "  let mut s: usize = 0\n  let mut cur: usize = c\n  while s < n - 2",
        ),
        (
            "broken_rs_elem_buf_drops_local_add",
            "  let a = buf[cur]\n  let b = buf[nxt]\n  buf[nxt] = a + b",
            "  let a = buf[cur]\n  let b = buf[nxt]\n  buf[nxt] = a",
        ),
        (
            "broken_ag_elem_buf_missing_last_step",
            "  let owner = ring_prev_rank(c, n)\n  let mut s: usize = 0\n  let mut cur: usize = owner\n  while s < n - 1",
            "  let owner = ring_prev_rank(c, n)\n  let mut s: usize = 0\n  let mut cur: usize = owner\n  while s < n - 2",
        ),
        (
            "broken_ag_elem_buf_corrupts_copy",
            "    buf[nxt] = buf[cur]\n    cur = nxt; s = s + 1",
            "    buf[nxt] = 0\n    cur = nxt; s = s + 1",
        ),
        (
            "broken_compute_psum_wrong_init",
            "  psum[0] = 0\n  let mut k: usize = 0",
            "  psum[0] = 1\n  let mut k: usize = 0",
        ),
        (
            "broken_allreduce_for_elem_skips_allgather",
            "  ring_all_gather_elem_buf(c, n, psum.as_slice(), inout buf)\n",
            "",
        ),
        // Checked full-buffer validator & entrypoint mutants:
        (
            "broken_verify_elem_row_drops_input_bound",
            "    if v > 1000000000000 { return 0 }\n",
            "",
        ),
        (
            "broken_verify_elem_row_drops_canon_recurrence",
            "    if next - prev != v { return 0 }\n",
            "",
        ),
        (
            "broken_verify_elem_row_drops_canon_zero",
            "  if canon_grid[c_base] != 0 { return 0 }\n",
            "",
        ),
        (
            "broken_full_buf_checked_skips_input_validator",
            "  if ring_verify_full_buf_inputs(n, m, inputs_flat, canon_grid) == 0 { return 0 }\n",
            "",
        ),
    ];

    let base_cache = warm_baseline_proof_cache(&root, &tmp, &orig);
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
                    "[{name}] mutation target snippet not found in verified_ring_allreduce.fl"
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
#[ignore = "slow: cross-target ring all-reduce builds re-proving 134 VCs (~65s; run with -- --include-ignored)"]
fn verified_ring_allreduce_corpus_and_cross_target() {
    let root = workspace_root();
    let fl_path = root.join("examples/verified_ring_allreduce.fl");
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

    // 2. Copy into unique temp dir so the first build proves all VCs from scratch into
    //    `tmp/.flint/proof_cache` (cleaned up on exit) and WASM32/x86-64 reuse the verified proofs.
    let cached_fl = tmp.join("verified_ring_allreduce.fl");
    std::fs::copy(&fl_path, &cached_fl).expect("copy verified_ring_allreduce.fl to tmp");

    // 2a. Native ARM64 build + live Ring All-Reduce corpus execution
    let arm_bin = tmp.join("ring_allreduce_arm64");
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
    // Cases 1..=7 valid Ring All-Reduce sim PASS (1); cases 8..=9 invalid partition/ring REJECT (0);
    // cases 10..=13 valid checked full_buf PASS (1); cases 14..=15 corrupted canon_grid / oversized input REJECT (0)
    assert_eq!(
        arm_stdout.trim(),
        "1\n1\n1\n1\n1\n1\n1\n0\n0\n1\n1\n1\n1\n0\n0",
        "unexpected ARM64 Ring All-Reduce corpus output:\n{arm_stdout}"
    );

    // 3. WASM32 build + live Node.js execution across all 15 cases
    let wasm_path = tmp.join("ring_allreduce.wasm");
    let mjs_path = tmp.join("ring_allreduce.mjs");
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
        "import * as m from {};\nconst out = [];\nfor (let cid = 1n; cid <= 15n; cid++) out.push(m.run_suite_case(cid).toString());\nconsole.log(out.join(','));\n",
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
        "1,1,1,1,1,1,1,0,0,1,1,1,1,0,0",
        "unexpected WASM32 Ring All-Reduce corpus output:\n{wasm_stdout}"
    );

    // 4. Linux x86-64 ELF64 cross-target build + live execution parity with ARM64/WASM32
    let x64_path = tmp.join("ring_allreduce_x86_64");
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
    assert_valid_elf64_x86_64("verified_ring_allreduce", &elf_bytes);
    if let Some(x64_stdout) = run_x64_live_if_available("verified_ring_allreduce", &elf_bytes) {
        assert_eq!(
            x64_stdout.trim(),
            arm_stdout.trim(),
            "x86-64 live Ring All-Reduce corpus output diverged from ARM64:\nx86-64:\n{x64_stdout}\nARM64:\n{arm_stdout}"
        );
    }

    let _ = std::fs::remove_dir_all(&tmp);
}
