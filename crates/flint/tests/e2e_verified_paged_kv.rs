#![forbid(unsafe_code)]
//! End-to-end verification, mutation soundness, standalone proof-certificate checking,
//! and cross-target execution tests for `examples/verified_paged_kv.fl`
//! (Formally Verified PagedAttention / KV-Cache Block-Table, Refcount Conservation,
//! Prefix-Sharing, Copy-on-Write, and Cross-Tenant Isolation).

mod common;
use common::X86_HOST;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::Instant;

static TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

/// Ensures uncached wall-clock proof-budget tests run alone inside this binary.
static TIMING_ISOLATION: RwLock<()> = RwLock::new(());

fn timing_solo_guard() -> RwLockWriteGuard<'static, ()> {
    TIMING_ISOLATION.write().unwrap_or_else(|e| e.into_inner())
}

fn non_timing_guard() -> RwLockReadGuard<'static, ()> {
    TIMING_ISOLATION.read().unwrap_or_else(|e| e.into_inner())
}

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
        let local_p = std::env::temp_dir().join(format!("flint_kv_x64_{tag}_{pid}_{seq}.elf"));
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
        let local_p = std::env::temp_dir().join(format!("flint_kv_x64_{tag}_{pid}_{seq}.elf"));
        let remote_p = format!("/tmp/flint_kv_x64_{tag}_{pid}_{seq}.elf");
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
        let work_dir = std::env::temp_dir().join(format!("flint_kv_x64_docker_{tag}_{pid}_{seq}"));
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
        "flint-check-proof binary missing at `{}` (build with `cargo build --release --bin flint-check-proof`)",
        p.display()
    );
    p
}

fn unique_tmp_dir(tag: &str) -> PathBuf {
    let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!(
        "flint_paged_kv_{tag}_{}_{}",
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
    let base_fl = base_dir.join("verified_paged_kv.fl");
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

#[test]
fn verified_paged_kv_proves_and_passes_standalone_checker() {
    let _solo = timing_solo_guard();
    let root = workspace_root();
    let fl_path = root.join("examples/verified_paged_kv.fl");
    let tmp = unique_tmp_dir("proof");
    let trace_path = tmp.join("paged_kv_trace.json");

    // 1. Uncached `flint check --no-cache` must succeed quickly (< 25 s for all 72 verified fns)
    let t0 = Instant::now();
    let chk = Command::new(flint_bin())
        .current_dir(&root)
        .args(["check", "--no-cache", fl_path.to_str().unwrap()])
        .output()
        .expect("spawn flint check --no-cache");
    let uncached_ms = t0.elapsed().as_millis();
    let chk_stdout = String::from_utf8_lossy(&chk.stdout);
    let chk_stderr = String::from_utf8_lossy(&chk.stderr);
    assert!(
        chk.status.success(),
        "flint check --no-cache failed:\nstdout:\n{chk_stdout}\nstderr:\n{chk_stderr}"
    );
    assert!(
        uncached_ms < 25000,
        "uncached prove time {uncached_ms} ms exceeded 25000 ms budget"
    );

    // 2. Emit full proof certificate + machine-checkable proof trace under --strict-termination
    let exp = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "explain",
            "--proof",
            "--strict-termination",
            "--emit-proof-trace",
            trace_path.to_str().unwrap(),
            fl_path.to_str().unwrap(),
        ])
        .output()
        .expect("spawn flint explain --proof --strict-termination --emit-proof-trace");
    let exp_stdout = String::from_utf8_lossy(&exp.stdout);
    let exp_stderr = String::from_utf8_lossy(&exp.stderr);
    assert!(
        exp.status.success(),
        "flint explain --proof failed:\nstdout:\n{exp_stdout}\nstderr:\n{exp_stderr}"
    );
    assert!(
        exp_stdout.contains("Axioms / Unchecked: 0 sorry, 0 Unsafe, 0 @trusted"),
        "expected 0 sorry, 0 Unsafe, 0 @trusted in proof certificate:\n{exp_stdout}"
    );
    for expected in [
        "kv_active_not_in_free_stack",
        "kv_free_stack_shrink_distinct",
        "kv_verify_block_table",
        "kv_translate_slot",
        "kv_translate_slot_checked",
        "kv_verify_tenant_isolation",
        "kv_verify_free_stack",
        "kv_alloc_block",
        "kv_fork_prefix_block",
        "kv_release_block",
        "kv_cow_block",
        "KvPoolMeta::alloc_checked",
        "KvPoolMeta::release_checked",
        "KvPoolMeta::cow_checked",
        "kv_multi_inv_implies_isolation",
        "kv_multi_init",
        "kv_multi_find_free",
        "kv_multi_alloc",
        "kv_multi_release_last",
        "kv_multi_fork_prefix",
        "kv_multi_cow_boundary",
        "kv_multi_cow",
        "kv_multi_exec_sequence",
        "kv_multi_init_and_exec_sequence",
        "kv_multi_init_and_exec_checked",
    ] {
        assert!(
            exp_stdout.contains(expected),
            "missing `{expected}` in proof certificate"
        );
    }

    // 3. Independently verify trace with zero-dep `flint-check-proof` bound to source under --strict-termination
    let verify = Command::new(check_proof_bin())
        .args([
            "--source",
            fl_path.to_str().unwrap(),
            "--strict-termination",
            trace_path.to_str().unwrap(),
        ])
        .output()
        .expect("spawn flint-check-proof");
    let v_stdout = String::from_utf8_lossy(&verify.stdout);
    let v_stderr = String::from_utf8_lossy(&verify.stderr);
    let _ = std::fs::remove_dir_all(&tmp);
    assert!(
        verify.status.success(),
        "flint-check-proof rejected trace:\nstdout:\n{v_stdout}\nstderr:\n{v_stderr}"
    );
    assert!(
        v_stdout.starts_with("OK (source-bound): verified "),
        "unexpected flint-check-proof output:\n{v_stdout}"
    );
}

#[test]
#[ignore = "slow: paged KV-cache proof mutation suite (run with -- --include-ignored)"]
fn verified_paged_kv_mutation_kills_all_broken_proofs() {
    let _shared = non_timing_guard();
    let root = workspace_root();
    let base_src = std::fs::read_to_string(root.join("examples/verified_paged_kv.fl"))
        .expect("read verified_paged_kv.fl");
    let tmp = unique_tmp_dir("mutants");

    let mutants: &[(&str, &str, &str)] = &[
        // 1. Off-by-one `<` vs `<=` on `num_phys_blocks` in `kv_verify_block_table`
        (
            "block_table_off_by_one",
            "if bt[i] >= (num_phys_blocks as u64) { return 0 }",
            "if bt[i] > (num_phys_blocks as u64) { return 0 }",
        ),
        // 2. Drop `refcounts[b] != 0` free-stack invariant guard
        (
            "free_stack_drop_rc_zero_guard",
            "if refcounts[b] != 0 { return 0 }",
            "if refcounts[b] > 999999 { return 0 }",
        ),
        // 3. Drop duplicate-entry detection in `kv_verify_free_stack`
        (
            "free_stack_drop_dup_check",
            "if kv_find_dup_after(free_stack, a, free_top) < free_top { return 0 }",
            "let _dup_skipped = a",
        ),
        // 4. Drop cross-tenant private-block disjointness check (`priv_bt[i] != other_bt[j]`)
        (
            "tenant_isolation_drop_disjoint_check",
            "if kv_find_block_in_table(priv_bt[i], other_bt) < other_bt.len { return 0 }",
            "let _iso_skipped = i",
        ),
        // 5. Skip shared-prefix `refcounts[bt_a[k]] >= 2` guard
        (
            "tenant_isolation_drop_shared_rc_ge_2",
            "if refcounts[ba] < 2 { return 0 }",
            "if refcounts[ba] < 1 { return 0 }",
        ),
        // 6. Break COW in-place check (allow in-place mutation when refcount == 2!)
        (
            "cow_in_place_on_shared_block",
            "if refcounts[old_blk] == 1 { return old_blk }",
            "if refcounts[old_blk] <= 2 { return old_blk }",
        ),
        // 7. Drop `active_blocks` conservation update in `kv_alloc_block`
        (
            "alloc_drop_conservation_update",
            "free_top = next_top\n  active_blocks = active_blocks + 1",
            "free_top = next_top",
        ),
        // 8. Premature free of shared block in `kv_release_block` (`next_rc == 0` -> `next_rc <= 1`)
        (
            "release_premature_free_shared",
            "if next_rc == 0 {",
            "if next_rc <= 1 {",
        ),
    ];

    let base_cache = warm_baseline_proof_cache(&root, &tmp, &base_src);
    let bin = flint_bin();
    let next_idx = AtomicUsize::new(0);
    let workers = 6usize.min(mutants.len().max(1));

    std::thread::scope(|s| {
        for _ in 0..workers {
            let idx_ref = &next_idx;
            let root_ref = &root;
            let base_src_ref = &base_src;
            let tmp_ref = &tmp;
            let base_cache_ref = &base_cache;
            let bin_ref = &bin;
            s.spawn(move || loop {
                let i = idx_ref.fetch_add(1, Ordering::Relaxed);
                if i >= mutants.len() {
                    break;
                }
                let (name, needle, replacement) = mutants[i];
                assert!(
                    base_src_ref.contains(needle),
                    "mutant `{name}` target snippet not found in verified_paged_kv.fl: `{needle}`"
                );
                let mutated = base_src_ref.replacen(needle, replacement, 1);
                assert_ne!(mutated, *base_src_ref, "mutant `{name}` did not modify source");

                let mut_dir = tmp_ref.join(format!("m_{name}"));
                copy_dir_recursive(base_cache_ref, &mut_dir.join(".flint").join("proof_cache"));
                let mut_path = mut_dir.join(format!("{name}.fl"));
                std::fs::write(&mut_path, &mutated).expect("write mutant");
                let out = Command::new(bin_ref)
                    .current_dir(root_ref)
                    .env("FLINT_PROOF_JOBS", "4")
                    .args(["check", mut_path.to_str().unwrap()])
                    .output()
                    .expect("spawn flint check on mutant");
                let combined = format!(
                    "{}{}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
                assert!(
                    !out.status.success(),
                    "UNSOUND: mutant `{name}` unexpectedly passed `flint check`!"
                );
                assert!(
                    combined.contains("F401"),
                    "mutant `{name}` failed without expected F401 proof error:\n{combined}"
                );
            });
        }
    });

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn verified_paged_kv_runs_cross_target_arm64_wasm32_and_x86_64() {
    let _shared = non_timing_guard();
    let root = workspace_root();
    let fl_path = root.join("examples/verified_paged_kv.fl");
    let tmp = unique_tmp_dir("targets");
    let expected_checksum = "10355343251";

    // 1. Audit assumptions: 0 Unsafe, 0 @trusted
    let audit = Command::new(flint_bin())
        .current_dir(&root)
        .args(["explain", "--assumptions", fl_path.to_str().unwrap()])
        .output()
        .expect("spawn flint explain --assumptions");
    let audit_out = String::from_utf8_lossy(&audit.stdout);
    assert!(
        audit.status.success(),
        "flint explain --assumptions failed:\n{audit_out}\n{}",
        String::from_utf8_lossy(&audit.stderr)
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
    let cached_fl = tmp.join("verified_paged_kv.fl");
    std::fs::copy(&fl_path, &cached_fl).expect("copy verified_paged_kv.fl to tmp");

    // 2. ARM64 native build + live execution
    let arm_bin = tmp.join("paged_kv_arm64");
    let arm_build = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "build",
            cached_fl.to_str().unwrap(),
            "-o",
            arm_bin.to_str().unwrap(),
        ])
        .output()
        .expect("build arm64");
    assert!(
        arm_build.status.success(),
        "ARM64 build failed:\n{}\n{}",
        String::from_utf8_lossy(&arm_build.stdout),
        String::from_utf8_lossy(&arm_build.stderr)
    );
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        let arm_run = Command::new(&arm_bin).output().expect("run arm64 bin");
        assert!(
            arm_run.status.success(),
            "ARM64 live run failed: {}",
            String::from_utf8_lossy(&arm_run.stderr)
        );
        let stdout = String::from_utf8_lossy(&arm_run.stdout);
        assert_eq!(
            stdout.trim(),
            expected_checksum,
            "unexpected ARM64 checksum output: {stdout}"
        );
    }

    // 3. WASM32 build + live execution via `node` or `bun` (fallback: verify valid `.wasm`)
    let wasm_path = tmp.join("paged_kv.wasm");
    let wasm_build = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "build",
            "--target",
            "wasm32",
            "--no-glue",
            cached_fl.to_str().unwrap(),
            "-o",
            wasm_path.to_str().unwrap(),
        ])
        .output()
        .expect("build wasm32");
    assert!(
        wasm_build.status.success(),
        "WASM32 build failed:\n{}\n{}",
        String::from_utf8_lossy(&wasm_build.stdout),
        String::from_utf8_lossy(&wasm_build.stderr)
    );
    let wasm_bytes = std::fs::read(&wasm_path).expect("read paged_kv.wasm");
    assert!(
        wasm_bytes.starts_with(b"\x00asm"),
        "expected valid WebAssembly binary header"
    );

    let js_script = format!(
        "import fs from 'node:fs';\n\
const {{ instance }} = await WebAssembly.instantiate(fs.readFileSync({:?}));\n\
console.log([\n\
  instance.exports.kv_run_lifecycle_checksum().toString(),\n\
  instance.exports.kv_multi_verify_runtime_scenarios().toString(),\n\
  instance.exports.kv_multi_run_scenario(1, 6, 8).toString(),\n\
  instance.exports.kv_multi_run_scenario(3, 6, 16).toString(),\n\
  instance.exports.kv_multi_run_scenario(5, 6, 24).toString(),\n\
  instance.exports.kv_multi_run_scenario(16, 6, 64).toString(),\n\
].join(','));\n",
        wasm_path.to_str().unwrap()
    );
    let js_path = tmp.join("run_wasm.mjs");
    std::fs::write(&js_path, &js_script).expect("write run_wasm.mjs");
    let js_runner = ["bun", "node"].into_iter().find(|cmd| {
        Command::new(cmd)
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
    });
    if let Some(runner) = js_runner {
        let wasm_run = Command::new(runner)
            .arg(&js_path)
            .output()
            .expect("run wasm via js runtime");
        assert!(
            wasm_run.status.success(),
            "WASM32 live run via `{runner}` failed:\n{}\n{}",
            String::from_utf8_lossy(&wasm_run.stdout),
            String::from_utf8_lossy(&wasm_run.stderr)
        );
        let expected_wasm = format!("{expected_checksum},9213186,9,21,31,86");
        assert_eq!(
            String::from_utf8_lossy(&wasm_run.stdout).trim(),
            expected_wasm,
            "WASM32 lifecycle / multi-tenant (1,3,5,16 users) mismatch"
        );
    }

    // 4. Linux x86-64 ELF64 compilation + live execution parity with ARM64/WASM32
    let elf_path = tmp.join("paged_kv_x86_64.elf");
    let x64_build = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "build",
            "--target",
            "x86_64-linux",
            cached_fl.to_str().unwrap(),
            "-o",
            elf_path.to_str().unwrap(),
        ])
        .output()
        .expect("build x86_64-linux");
    assert!(
        x64_build.status.success(),
        "x86-64 Linux build failed:\n{}\n{}",
        String::from_utf8_lossy(&x64_build.stdout),
        String::from_utf8_lossy(&x64_build.stderr)
    );
    let elf_bytes = std::fs::read(&elf_path).expect("read paged_kv_x86_64.elf");
    assert_valid_elf64_x86_64("verified_paged_kv", &elf_bytes);
    if let Some(x64_stdout) = run_x64_live_if_available("verified_paged_kv", &elf_bytes) {
        assert_eq!(
            x64_stdout.trim(),
            expected_checksum,
            "x86-64 live Paged KV checksum output diverged from ARM64/WASM32:\n{x64_stdout}"
        );
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn verified_paged_kv_multi_tenant_runtime_1_3_5_16_users() {
    let _shared = non_timing_guard();
    // Compile and run native binary reporting exact per-scenario step-verified counts for
    // 1, 3, 5, and 16 users with interleaved alloc / fork / COW / release sequences.
    let root = workspace_root();
    let base_src = std::fs::read_to_string(root.join("examples/verified_paged_kv.fl"))
        .expect("read verified_paged_kv.fl");
    let needle = "fn main() with { Fs } {\n  let multi_ok = kv_multi_verify_runtime_scenarios()\n  if multi_ok > 0 {\n    Fs.print_u64(kv_run_lifecycle_checksum())\n  } else {\n    Fs.print_u64(0)\n  }\n}";
    assert!(
        base_src.contains(needle),
        "expected main() in examples/verified_paged_kv.fl"
    );
    let harness_main = "fn main() with { Fs } {\n  Fs.print_u64(kv_multi_run_scenario(1, 6, 8))\n  Fs.print_u64(kv_multi_run_scenario(3, 6, 16))\n  Fs.print_u64(kv_multi_run_scenario(5, 6, 24))\n  Fs.print_u64(kv_multi_run_scenario(16, 6, 64))\n  Fs.print_u64(kv_multi_verify_runtime_scenarios())\n}";
    let harness_src = base_src.replacen(needle, harness_main, 1);

    let tmp = unique_tmp_dir("multi_runtime");
    let fl_path = tmp.join("multi_runtime_harness.fl");
    let bin_path = tmp.join("multi_runtime_bin");
    std::fs::write(&fl_path, &harness_src).expect("write multi_runtime_harness.fl");

    let build = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "build",
            fl_path.to_str().unwrap(),
            "-o",
            bin_path.to_str().unwrap(),
        ])
        .output()
        .expect("build multi-tenant runtime harness");
    assert!(
        build.status.success(),
        "multi-tenant runtime harness build failed:\n{}\n{}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );

    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        let run = Command::new(&bin_path)
            .output()
            .expect("run multi-tenant runtime harness");
        assert!(
            run.status.success(),
            "multi-tenant runtime harness execution failed: {}",
            String::from_utf8_lossy(&run.stderr)
        );
        let lines: Vec<String> = String::from_utf8_lossy(&run.stdout)
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect();
        assert_eq!(
            lines,
            vec!["9", "21", "31", "86", "9213186"],
            "unexpected 1/3/5/16-user multi-tenant runtime outputs: {lines:?}"
        );
    }

    // Also build & execute the 1/3/5/16-user runtime harness live on x86-64 Linux!
    let x64_bin = tmp.join("multi_runtime_x86_64.elf");
    let build_x64 = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "build",
            "--target",
            "x86_64-linux",
            fl_path.to_str().unwrap(),
            "-o",
            x64_bin.to_str().unwrap(),
        ])
        .output()
        .expect("build x86_64-linux multi-tenant runtime harness");
    assert!(
        build_x64.status.success(),
        "x86_64-linux multi-tenant runtime harness build failed:\n{}\n{}",
        String::from_utf8_lossy(&build_x64.stdout),
        String::from_utf8_lossy(&build_x64.stderr)
    );
    let x64_elf = std::fs::read(&x64_bin).expect("read multi_runtime_x86_64.elf");
    if let Some(x64_stdout) =
        run_x64_live_if_available("verified_paged_kv_multi_1_3_5_16", &x64_elf)
    {
        let x64_lines: Vec<String> = x64_stdout
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect();
        assert_eq!(
            x64_lines,
            vec!["9", "21", "31", "86", "9213186"],
            "unexpected x86-64 1/3/5/16-user multi-tenant runtime outputs: {x64_lines:?}"
        );
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
#[ignore = "slow: multi-tenant KV-cache proof mutation suite (run with -- --include-ignored)"]
fn verified_paged_kv_multi_tenant_mutations_killed_by_flint_and_checker() {
    let _shared = non_timing_guard();
    let root = workspace_root();
    let base_src = std::fs::read_to_string(root.join("examples/verified_paged_kv.fl"))
        .expect("read verified_paged_kv.fl");
    let tmp = unique_tmp_dir("multi_mutants");
    let stub_trace = tmp.join("forged_stub.json");
    std::fs::write(
        &stub_trace,
        r#"{
  "format": "flint-proof-trace-v1",
  "source": "mutant.fl",
  "vcs": [{
    "kind": "fn",
    "item": "kv_multi_alloc",
    "obligation": "entry_and_postcondition",
    "arr_bounds": {},
    "hyps": [],
    "goal": {"k": "T"},
    "proof": {"k": "true"}
  }]
}"#,
    )
    .expect("write forged stub trace");

    let mutants: &[(&str, &str, &str)] = &[
        // 1. Allocating a physical block whose refcount is not 0 (`rc[new_b] == 0` -> `rc[new_b] <= 1`)
        (
            "multi_alloc_nonzero_rc",
            "if slot_kind[flat] == 2 && tables[flat] == (num_blocks as u64) && rc[new_b] == 0 {",
            "if slot_kind[flat] == 2 && tables[flat] == (num_blocks as u64) && rc[new_b] <= 1 {",
        ),
        // 2. Skipping `rc[old_b] -= 1` during COW copy (breaks exact refcount conservation!)
        (
            "multi_cow_skip_old_rc_dec",
            "let dec_rc = rc[old_b] - 1",
            "let dec_rc = rc[old_b]",
        ),
        // 3. Omitting `owner[new_b] = flat` update on alloc (breaks exclusive ownership / isolation!)
        (
            "multi_alloc_skip_owner_update",
            "kv_d1_set_pair(inout rc, inout owner, new_b, 1, flat as u64)",
            "kv_d1_set_u64(inout rc, new_b, 1)",
        ),
        // 4. Allowing in-place COW on a shared block (`rc[old_b] == 1` -> `rc[old_b] <= 2`),
        //    which would assign a shared block as private to one user while another user aliases it!
        (
            "multi_cow_inplace_on_shared_block",
            "if slot_kind[flat] == 2 && tables[flat] == (old_b as u64) && rc[old_b] == 1 {",
            "if slot_kind[flat] == 2 && tables[flat] == (old_b as u64) && rc[old_b] <= 2 {",
        ),
        // 5. Leaving a promoted shared block tagged with private owner (`owner[blk] = flat` instead of `total`)
        (
            "multi_promote_corrupt_owner",
            "kv_d1_set_u64(inout owner, blk, total as u64)",
            "kv_d1_set_u64(inout owner, blk, flat as u64)",
        ),
        // 6. Returning a block with `rc[b] == 1` as free in `kv_multi_find_free`
        (
            "multi_find_free_returns_in_use_block",
            "if rc[b] == 0 { return b }",
            "if rc[b] <= 1 { return b }",
        ),
        // 7. Corrupting `owner[old_b]` on free in release (leaving shared tag instead of free tag `total + 1`)
        (
            "multi_release_corrupt_owner",
            "kv_d1_set_pair(inout rc, inout owner, old_b, 0, (total + 1) as u64)",
            "kv_d1_set_pair(inout rc, inout owner, old_b, 0, total as u64)",
        ),
        // 8. Corrupting `kv_multi_exec_sequence` by clobbering `tables[0]` without preserving `kv_multi_inv`
        (
            "multi_exec_sequence_corrupt_isolation",
            "    i = i + 1\n  }\n  use_lemma kv_multi_inv_implies_isolation(",
            "    if tables.len > 0 && num_blocks > 0 { kv_d1_set_u64(inout tables, 0, 0) }\n    i = i + 1\n  }\n  use_lemma kv_multi_inv_implies_isolation(",
        ),
        // 9. Audit Finding 4 mutant: fork always copies source's slot 0 (`+ 0` instead of `+ k`)
        //    even after dropping the helper's `tables[dst_base + k] == tables[src_base + k]`
        //    ensures line — `kv_multi_copy_prefix` and `kv_multi_fork_prefix` MUST reject with F401!
        (
            "multi_fork_copy_always_slot_zero",
            "  ensures tables[dst_base + k] == tables[src_base + k]\n  ensures forall idx in 0..dst_base: tables[idx] == old(tables)[idx]\n  ensures forall idx in (dst_base + k + 1)..tables.len: tables[idx] == old(tables)[idx]\n  ensures user_lens.len == old(user_lens).len && rc.len == old(rc).len && tables.len == old(tables).len\n  ensures user_lens[dst_u] == k + 1 && shared_lens[dst_u] == k + 1\n  ensures user_lens[src_u] == old(user_lens)[src_u] && shared_lens[src_u] == old(shared_lens)[src_u]\n  ensures kv_multi_inv(tables, slot_kind, slot_user, user_offsets, user_lens, shared_lens, rc, owner, user_lens.len, rc.len)\n{\n  let n_users = user_lens.len\n  let num_blocks = rc.len\n  let src_flat = src_base + k",
            "  ensures forall idx in 0..dst_base: tables[idx] == old(tables)[idx]\n  ensures forall idx in (dst_base + k + 1)..tables.len: tables[idx] == old(tables)[idx]\n  ensures user_lens.len == old(user_lens).len && rc.len == old(rc).len && tables.len == old(tables).len\n  ensures user_lens[dst_u] == k + 1 && shared_lens[dst_u] == k + 1\n  ensures user_lens[src_u] == old(user_lens)[src_u] && shared_lens[src_u] == old(shared_lens)[src_u]\n  ensures kv_multi_inv(tables, slot_kind, slot_user, user_offsets, user_lens, shared_lens, rc, owner, user_lens.len, rc.len)\n{\n  let n_users = user_lens.len\n  let num_blocks = rc.len\n  let src_flat = src_base + 0",
        ),
    ];

    let base_cache = warm_baseline_proof_cache(&root, &tmp, &base_src);
    let bin = flint_bin();
    let chk_bin = check_proof_bin();
    let next_idx = AtomicUsize::new(0);
    let workers = 6usize.min(mutants.len().max(1));

    std::thread::scope(|s| {
        for _ in 0..workers {
            let idx_ref = &next_idx;
            let root_ref = &root;
            let base_src_ref = &base_src;
            let tmp_ref = &tmp;
            let base_cache_ref = &base_cache;
            let stub_trace_ref = &stub_trace;
            let bin_ref = &bin;
            let chk_bin_ref = &chk_bin;
            s.spawn(move || loop {
                let i = idx_ref.fetch_add(1, Ordering::Relaxed);
                if i >= mutants.len() {
                    break;
                }
                let (name, needle, replacement) = mutants[i];
                assert!(
                    base_src_ref.contains(needle),
                    "mutant `{name}` target snippet not found in verified_paged_kv.fl: `{needle}`"
                );
                let mutated = base_src_ref.replacen(needle, replacement, 1);
                assert_ne!(mutated, *base_src_ref, "mutant `{name}` did not modify source");

                let mut_dir = tmp_ref.join(format!("m_{name}"));
                copy_dir_recursive(base_cache_ref, &mut_dir.join(".flint").join("proof_cache"));
                let mut_path = mut_dir.join(format!("{name}.fl"));
                std::fs::write(&mut_path, &mutated).expect("write mutant");

                // 1. `flint check` MUST fail with F401 (mutated fn always misses copied baseline cache)
                let out = Command::new(bin_ref)
                    .current_dir(root_ref)
                    .env("FLINT_PROOF_JOBS", "4")
                    .args(["check", mut_path.to_str().unwrap()])
                    .output()
                    .expect("spawn flint check on multi-tenant mutant");
                let combined = format!(
                    "{}\n{}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
                assert!(
                    !out.status.success(),
                    "UNSOUND: multi-tenant mutant `{name}` unexpectedly passed `flint check`!"
                );
                assert!(
                    combined.contains("F401"),
                    "multi-tenant mutant `{name}` failed without expected F401 proof error:\n{combined}"
                );

                // 2. Standalone `flint-check-proof --source --strict-termination` MUST also reject!
                let chk = Command::new(chk_bin_ref)
                    .args([
                        "--source",
                        mut_path.to_str().unwrap(),
                        "--strict-termination",
                        stub_trace_ref.to_str().unwrap(),
                    ])
                    .output()
                    .expect("spawn flint-check-proof on multi-tenant mutant");
                assert!(
                    !chk.status.success(),
                    "UNSOUND: `flint-check-proof --source --strict-termination` accepted multi-tenant mutant `{name}`!\nstdout:\n{}\nstderr:\n{}",
                    String::from_utf8_lossy(&chk.stdout),
                    String::from_utf8_lossy(&chk.stderr)
                );
            });
        }
    });

    let _ = std::fs::remove_dir_all(&tmp);
}
