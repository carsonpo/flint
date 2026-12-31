//! End-to-End Verification Suite for `flint test`:
//! - `--list` (with `@cfg` filtering, single & repeated `--filter`/`-f`, zero execution)
//! - `--filter` / `-f` / `--filter=<substr>` (repeatable OR matching, skips failing non-matches,
//!   0-match handling, exact `passed / failed / filtered out` counts)
//! - `--jobs` / `-j` true parallel speedup (`--jobs 4` vs `-j 1` with `std/env.fl` `sleep_ms(150)`)
//! - Crash/trap failure isolation & deterministic non-interleaved output under `--jobs 4`
//! - Cross-target verification on `wasm32` (Node.js) and `x86_64-linux` (ELF64 + live the x86-64 host / Docker)

#![forbid(unsafe_code)]

mod common;
use common::X86_HOST;
use flint_check::check_for_target;
use flint_core::{SimdWidth, TargetConfig};
use flint_ir::lower_to_ssa_with_selected_tests_for_target;
use flint_syntax::load_program_with_options;
use flint_x86_64::compile_ssa_x86_64;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::Instant;

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

/// Ensures timing-sensitive speedup tests run completely alone inside this binary.
static TIMING_ISOLATION: RwLock<()> = RwLock::new(());

fn timing_solo_guard() -> RwLockWriteGuard<'static, ()> {
    TIMING_ISOLATION.write().unwrap_or_else(|e| e.into_inner())
}

fn non_timing_guard() -> RwLockReadGuard<'static, ()> {
    TIMING_ISOLATION.read().unwrap_or_else(|e| e.into_inner())
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn flint_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_flint"))
}

fn make_temp_dir(tag: &str) -> PathBuf {
    let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "flint_e2e_test_runner_{tag}_{}_{seq}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn hub_reachable() -> bool {
    static REACHABLE: OnceLock<bool> = OnceLock::new();
    *REACHABLE.get_or_init(|| {
        Command::new("ssh")
            .args(["-o", "ConnectTimeout=2", "-o", "BatchMode=yes", X86_HOST, "true"])
            .output()
            .is_ok_and(|o| o.status.success())
    })
}

fn docker_available() -> bool {
    static DOCKER_OK: OnceLock<bool> = OnceLock::new();
    *DOCKER_OK.get_or_init(|| {
        Command::new("docker")
            .arg("info")
            .output()
            .is_ok_and(|o| o.status.success())
    })
}

fn run_elf_on_hub(tag: &str, local_elf: &Path, arg: Option<&str>) -> std::process::Output {
    let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let remote = format!("/tmp/flint_tr_{tag}_{}_{seq}", std::process::id());
    let scp = Command::new("scp")
        .args([
            "-q",
            "-o",
            "BatchMode=yes",
            local_elf.to_str().unwrap(),
            &format!("{X86_HOST}:{remote}"),
        ])
        .status()
        .expect("scp to the x86-64 host");
    assert!(scp.success(), "[{tag}] scp to the x86-64 host failed");

    let invoke = match arg {
        Some(a) => format!("chmod +x {remote} && {remote} '{a}'; rc=$?; rm -f {remote}; exit $rc"),
        None => format!("chmod +x {remote} && {remote}; rc=$?; rm -f {remote}; exit $rc"),
    };
    Command::new("ssh")
        .args(["-o", "BatchMode=yes", X86_HOST, &invoke])
        .output()
        .expect("ssh run")
}

#[test]
fn test_runner_1_list_with_filters_and_cfg() {
    let _shared = non_timing_guard();
    let dir = make_temp_dir("list_cfg");
    let src_path = dir.join("suite.fl");
    std::fs::write(
        &src_path,
        r#"
test "alpha math add" {
  check 1 + 1 == 2
}

test "beta failing would abort if executed" {
  check false
}

test "gamma string check" {
  check 3 * 4 == 12
}

@cfg(extra_suite)
test "delta cfg gated test" {
  check true
}

@cfg(linux)
test "epsilon linux only test" {
  check true
}
"#,
    )
    .unwrap();

    // 1. `--list` without filters on host arm64: excludes `@cfg(extra_suite)` and `@cfg(linux)`
    //    and succeeds (exit 0) even though "beta failing..." has `check false`.
    let out = Command::new(flint_bin())
        .args(["test", "--list", src_path.to_str().unwrap()])
        .output()
        .expect("run flint test --list");
    assert!(
        out.status.success(),
        "--list should succeed without executing:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(
        lines,
        vec![
            "alpha math add",
            "beta failing would abort if executed",
            "gamma string check",
            "3 test(s) listed",
        ],
        "unexpected --list output:\n{stdout}"
    );

    // 2. `--list` with `--cfg extra_suite`: includes delta
    let out_cfg = Command::new(flint_bin())
        .args([
            "test",
            "--list",
            "--cfg",
            "extra_suite",
            src_path.to_str().unwrap(),
        ])
        .output()
        .expect("run flint test --list --cfg");
    assert!(out_cfg.status.success());
    let stdout_cfg = String::from_utf8_lossy(&out_cfg.stdout);
    assert!(stdout_cfg.contains("delta cfg gated test"), "{stdout_cfg}");
    assert!(stdout_cfg.contains("4 test(s) listed"), "{stdout_cfg}");

    // 3. `--list` with repeatable `-f` and `--filter=`
    let out_f = Command::new(flint_bin())
        .args([
            "test",
            "--list",
            "-f",
            "alpha",
            "--filter=gamma",
            src_path.to_str().unwrap(),
        ])
        .output()
        .expect("run flint test --list -f");
    assert!(out_f.status.success());
    let stdout_f = String::from_utf8_lossy(&out_f.stdout);
    let lines_f: Vec<&str> = stdout_f.lines().collect();
    assert_eq!(
        lines_f,
        vec![
            "alpha math add",
            "gamma string check",
            "2 test(s) listed (1 filtered out, 3 total)",
        ],
        "unexpected filtered --list output:\n{stdout_f}"
    );

    // 4. Verify `flint --help` advertises `--filter`, `--list`, and `--jobs`
    let help = Command::new(flint_bin())
        .arg("--help")
        .output()
        .expect("run flint --help");
    let help_txt = String::from_utf8_lossy(&help.stderr);
    assert!(help_txt.contains("--filter|-f"), "help missing --filter:\n{help_txt}");
    assert!(help_txt.contains("--list"), "help missing --list:\n{help_txt}");
    assert!(help_txt.contains("--jobs|-j"), "help missing --jobs:\n{help_txt}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_runner_2_filter_skips_failing_and_handles_zero_matches() {
    let _shared = non_timing_guard();
    let dir = make_temp_dir("filter");
    let src_path = dir.join("filter_suite.fl");
    std::fs::write(
        &src_path,
        r#"
test "foo_one" {
  check 10 + 5 == 15
}

test "boom_unmatched_1" {
  check false
}

test "bar_two" {
  check 7 * 6 == 42
}

test "boom_unmatched_2" {
  check false
}

test "baz_three" {
  check 100 - 1 == 99
}
"#,
    )
    .unwrap();

    // Repeatable `-f foo -f bar` must run ONLY foo_one and bar_two (skipping both `check false` tests!).
    let out = Command::new(flint_bin())
        .args([
            "test",
            "-f",
            "foo",
            "-f",
            "bar",
            src_path.to_str().unwrap(),
        ])
        .output()
        .expect("run flint test -f foo -f bar");
    assert!(
        out.status.success(),
        "filtered test run should pass:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("[PASS arm64] foo_one"), "{stdout}");
    assert!(stdout.contains("[PASS arm64] bar_two"), "{stdout}");
    assert!(!stdout.contains("boom_unmatched"), "{stdout}");
    assert!(!stdout.contains("baz_three"), "{stdout}");
    assert!(
        stdout.contains("2 test(s) passed; 0 failed; 3 filtered out"),
        "expected exact passed/failed/filtered summary:\n{stdout}"
    );

    // 0-match filter exits 0 cleanly without compiling or failing
    let out_zero = Command::new(flint_bin())
        .args([
            "test",
            "--filter=does_not_match_anything",
            src_path.to_str().unwrap(),
        ])
        .output()
        .expect("run flint test 0-match");
    assert!(
        out_zero.status.success(),
        "0-match filter should exit 0:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out_zero.stdout),
        String::from_utf8_lossy(&out_zero.stderr)
    );
    let stdout_zero = String::from_utf8_lossy(&out_zero.stdout);
    assert!(
        stdout_zero.contains("0 test(s) passed; 0 failed; 5 filtered out"),
        "expected 0-match summary:\n{stdout_zero}"
    );

    // Invalid `--jobs 0` returns exit code 1 with clear diagnostic
    let out_bad_j = Command::new(flint_bin())
        .args(["test", "--jobs", "0", src_path.to_str().unwrap()])
        .output()
        .expect("run flint test --jobs 0");
    assert!(!out_bad_j.status.success(), "--jobs 0 must fail");
    let bad_err = String::from_utf8_lossy(&out_bad_j.stderr);
    assert!(bad_err.contains("--jobs"), "expected --jobs error:\n{bad_err}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_runner_3_true_parallel_speedup_jobs_4_vs_1() {
    let _solo = timing_solo_guard();
    let root = workspace_root();
    let dir = make_temp_dir("par_speed");
    let src_path = dir.join("sleep_suite.fl");
    std::fs::write(
        &src_path,
        r#"
use "std/env.fl"

test "sleep_worker_0" {
  provide { Clock, Ffi, Alloc } {
    sleep_ms(400)
    check true
  }
}

test "sleep_worker_1" {
  provide { Clock, Ffi, Alloc } {
    sleep_ms(400)
    check true
  }
}

test "sleep_worker_2" {
  provide { Clock, Ffi, Alloc } {
    sleep_ms(400)
    check true
  }
}

test "sleep_worker_3" {
  provide { Clock, Ffi, Alloc } {
    sleep_ms(400)
    check true
  }
}
"#,
    )
    .unwrap();

    // Sequential (-j 1): the four sleeps add up to 1600 ms.
    let t_seq = Instant::now();
    let out_seq = Command::new(flint_bin())
        .current_dir(&root)
        .args(["test", "-j", "1", src_path.to_str().unwrap()])
        .output()
        .expect("run flint test -j 1");
    let seq_ms = t_seq.elapsed().as_secs_f64() * 1000.0;
    assert!(
        out_seq.status.success(),
        "-j 1 failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out_seq.stdout),
        String::from_utf8_lossy(&out_seq.stderr)
    );
    let seq_out = String::from_utf8_lossy(&out_seq.stdout);
    assert!(seq_out.contains("4 test(s) passed; 0 failed"), "{seq_out}");

    // Parallel (--jobs 4): a run without overlap cannot finish in less than 1600 ms.
    let t_par = Instant::now();
    let out_par = Command::new(flint_bin())
        .current_dir(&root)
        .args(["test", "--jobs", "4", src_path.to_str().unwrap()])
        .output()
        .expect("run flint test --jobs 4");
    let par_ms = t_par.elapsed().as_secs_f64() * 1000.0;
    assert!(
        out_par.status.success(),
        "--jobs 4 failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out_par.stdout),
        String::from_utf8_lossy(&out_par.stderr)
    );
    let par_out = String::from_utf8_lossy(&out_par.stdout);
    assert!(par_out.contains("4 test(s) passed; 0 failed"), "{par_out}");
    assert!(par_out.contains("jobs 4"), "{par_out}");

    eprintln!(
        "[timing] 4x400ms suite: -j 1 = {seq_ms:.1} ms, --jobs 4 = {par_ms:.1} ms (speedup {:.2}x)",
        seq_ms / par_ms.max(1.0)
    );
    assert!(
        seq_ms >= 1600.0,
        "expected -j 1 to take >= 1600 ms, got {seq_ms:.1} ms\n{seq_out}"
    );
    assert!(
        par_ms < 1600.0,
        "expected --jobs 4 to finish in < 1600 ms, got {par_ms:.1} ms\n{par_out}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_runner_4_failure_isolation_and_deterministic_output_jobs_4() {
    let _shared = non_timing_guard();
    let dir = make_temp_dir("fail_iso");
    let src_path = dir.join("mixed_suite.fl");
    std::fs::write(
        &src_path,
        r#"
test "case_0_pass" {
  check 2 + 2 == 4
}

test "case_1_fail" {
  check false
}

test "case_2_pass" {
  check 3 * 3 == 9
}

test "case_3_pass" {
  check 4 * 4 == 16
}

test "case_4_fail" {
  check 1 == 2
}

test "case_5_pass" {
  check 5 * 5 == 25
}

test "case_6_pass" {
  check 6 * 6 == 36
}
"#,
    )
    .unwrap();

    let out = Command::new(flint_bin())
        .args(["test", "--jobs", "4", src_path.to_str().unwrap()])
        .output()
        .expect("run flint test --jobs 4 on mixed suite");
    assert_eq!(
        out.status.code(),
        Some(1),
        "expected exit code 1 on failing suite, got {:?}\nstdout: {}\nstderr: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let stdout = String::from_utf8_lossy(&out.stdout);
    let status_lines: Vec<&str> = stdout
        .lines()
        .filter(|l| l.starts_with("  [PASS ") || l.starts_with("  [FAIL "))
        .collect();
    assert_eq!(
        status_lines.len(),
        7,
        "all 7 tests must run despite 2 failures:\n{stdout}"
    );

    // Deterministic source order & exact PASS/FAIL status with zero interleaving
    let expected_prefixes = [
        "  [PASS arm64] case_0_pass (",
        "  [FAIL arm64] case_1_fail (",
        "  [PASS arm64] case_2_pass (",
        "  [PASS arm64] case_3_pass (",
        "  [FAIL arm64] case_4_fail (",
        "  [PASS arm64] case_5_pass (",
        "  [PASS arm64] case_6_pass (",
    ];
    for (got, want) in status_lines.iter().zip(expected_prefixes.iter()) {
        assert!(
            got.starts_with(want),
            "expected deterministic line starting with `{want}`, got `{got}`\nfull:\n{stdout}"
        );
    }

    assert!(
        stdout.contains("FAIL: 5 test(s) passed; 2 failed"),
        "expected 5 passed + 2 failed summary:\n{stdout}"
    );
    assert!(stdout.contains("Failures:"), "{stdout}");
    assert!(stdout.contains("  - case_1_fail:"), "{stdout}");
    assert!(stdout.contains("  - case_4_fail:"), "{stdout}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_runner_5_cross_target_wasm32_and_x86_64_linux() {
    let _shared = non_timing_guard();
    let dir = make_temp_dir("cross_target");
    let src_path = dir.join("cross_suite.fl");
    std::fs::write(
        &src_path,
        r#"
test "cross_ok_a" {
  check 10 + 20 == 30
}

test "cross_fail_b" {
  check false
}

test "cross_ok_c" {
  check 7 * 8 == 56
}

@cfg(linux)
test "cross_linux_only" {
  check 99 - 9 == 90
}

@cfg(macos)
test "cross_macos_only" {
  check 42 == 42
}
"#,
    )
    .unwrap();

    // ---- A. WASM32: --list, --filter, --jobs 2 (pass & failure isolation) ----
    let wasm_list = Command::new(flint_bin())
        .args([
            "test",
            "--target",
            "wasm32",
            "--list",
            "-f",
            "cross_ok",
            src_path.to_str().unwrap(),
        ])
        .output()
        .expect("wasm32 --list");
    assert!(wasm_list.status.success());
    let wl_out = String::from_utf8_lossy(&wasm_list.stdout);
    assert!(wl_out.contains("cross_ok_a"), "{wl_out}");
    assert!(wl_out.contains("cross_ok_c"), "{wl_out}");
    assert!(!wl_out.contains("cross_linux_only"), "{wl_out}");
    assert!(!wl_out.contains("cross_macos_only"), "{wl_out}");
    assert!(wl_out.contains("2 test(s) listed (1 filtered out, 3 total)"), "{wl_out}");

    let wasm_pass = Command::new(flint_bin())
        .args([
            "test",
            "--target",
            "wasm32",
            "--jobs",
            "2",
            "-f",
            "cross_ok",
            src_path.to_str().unwrap(),
        ])
        .output()
        .expect("wasm32 -j 2 -f cross_ok");
    assert!(
        wasm_pass.status.success(),
        "wasm32 filtered -j 2 failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&wasm_pass.stdout),
        String::from_utf8_lossy(&wasm_pass.stderr)
    );
    let wp_out = String::from_utf8_lossy(&wasm_pass.stdout);
    assert!(wp_out.contains("[PASS wasm32] cross_ok_a"), "{wp_out}");
    assert!(wp_out.contains("[PASS wasm32] cross_ok_c"), "{wp_out}");
    assert!(
        wp_out.contains("OK: 2 test(s) passed; 0 failed; 1 filtered out on wasm32"),
        "{wp_out}"
    );

    // WASM32 failure isolation under --jobs 2: runs all 3 tests, reports 2 passed + 1 failed, exit 1
    let wasm_fail = Command::new(flint_bin())
        .args([
            "test",
            "--target",
            "wasm32",
            "--jobs",
            "2",
            src_path.to_str().unwrap(),
        ])
        .output()
        .expect("wasm32 -j 2 mixed");
    assert_eq!(wasm_fail.status.code(), Some(1));
    let wf_out = String::from_utf8_lossy(&wasm_fail.stdout);
    assert!(wf_out.contains("[PASS wasm32] cross_ok_a"), "{wf_out}");
    assert!(wf_out.contains("[FAIL wasm32] cross_fail_b"), "{wf_out}");
    assert!(wf_out.contains("[PASS wasm32] cross_ok_c"), "{wf_out}");
    assert!(wf_out.contains("FAIL: 2 test(s) passed; 1 failed"), "{wf_out}");

    // ---- B. Linux x86-64: --list (verifies @cfg(linux) included & @cfg(macos) excluded) ----
    let x64_list = Command::new(flint_bin())
        .args([
            "test",
            "--target",
            "x86_64-linux",
            "--list",
            src_path.to_str().unwrap(),
        ])
        .output()
        .expect("x86_64-linux --list");
    assert!(x64_list.status.success());
    let xl_out = String::from_utf8_lossy(&x64_list.stdout);
    assert!(xl_out.contains("cross_linux_only"), "{xl_out}");
    assert!(!xl_out.contains("cross_macos_only"), "{xl_out}");
    assert!(xl_out.contains("4 test(s) listed"), "{xl_out}");

    // Compile x86-64 Linux ELF64 test harness directly & verify ELF magic + live run on the x86-64 host if reachable
    let x64_tcfg = TargetConfig::x86_64(SimdWidth::W128);
    let (prog_x64, _, _) = load_program_with_options(&src_path, None, x64_tcfg, &[]).expect("load x64");
    let chk_x64 = check_for_target(&prog_x64, x64_tcfg).expect("check x64");
    // Select all 4 Linux tests: 0=ok_a, 1=fail_b, 2=ok_c, 3=linux_only
    let ssa_x64 = lower_to_ssa_with_selected_tests_for_target(&prog_x64, &chk_x64, 1, x64_tcfg, None)
        .expect("ssa x64");
    assert_eq!(ssa_x64.test_names.len(), 4);
    let art_x64 = compile_ssa_x86_64(&ssa_x64).expect("x64 codegen");
    assert_eq!(&art_x64.binary[0..4], b"\x7FELF");
    let elf_p = dir.join("cross_test_x64.elf");
    std::fs::write(&elf_p, &art_x64.binary).unwrap();

    if hub_reachable() {
        // Test index 0 (ok_a) -> pass
        let r0 = run_elf_on_hub("idx0", &elf_p, Some("0"));
        assert!(r0.status.success(), "x86-64 idx 0 failed: {}", String::from_utf8_lossy(&r0.stderr));
        // Test index 1 (fail_b) -> fail (non-zero)
        let r1 = run_elf_on_hub("idx1", &elf_p, Some("1"));
        assert!(!r1.status.success(), "x86-64 idx 1 (check false) must fail!");
        // Test index 3 (cross_linux_only) -> pass
        let r3 = run_elf_on_hub("idx3", &elf_p, Some("3"));
        assert!(r3.status.success(), "x86-64 idx 3 failed: {}", String::from_utf8_lossy(&r3.stderr));

        // Filtered x86-64 ELF selecting only passing tests [0, 2, 3] -> no-arg run passes & prints 3
        let ssa_filt = lower_to_ssa_with_selected_tests_for_target(
            &prog_x64,
            &chk_x64,
            1,
            x64_tcfg,
            Some(&[0, 2, 3]),
        )
        .expect("ssa x64 filtered");
        assert_eq!(ssa_filt.test_names.len(), 3);
        let art_filt = compile_ssa_x86_64(&ssa_filt).expect("x64 filtered codegen");
        let elf_filt = dir.join("cross_test_x64_filt.elf");
        std::fs::write(&elf_filt, &art_filt.binary).unwrap();
        let rf = run_elf_on_hub("filt_all", &elf_filt, None);
        assert!(
            rf.status.success(),
            "x86-64 filtered no-arg run failed: {}",
            String::from_utf8_lossy(&rf.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&rf.stdout).trim(), "3");
    }

    // Also run `flint test --target x86_64-linux --jobs 2 -f cross_ok -f linux` via Docker if available
    if docker_available() {
        let x64_cli = Command::new(flint_bin())
            .args([
                "test",
                "--target",
                "x86_64-linux",
                "--jobs",
                "2",
                "-f",
                "cross_ok",
                "-f",
                "linux",
                src_path.to_str().unwrap(),
            ])
            .output()
            .expect("x86_64-linux CLI test");
        assert!(
            x64_cli.status.success(),
            "x86_64-linux CLI --jobs 2 failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&x64_cli.stdout),
            String::from_utf8_lossy(&x64_cli.stderr)
        );
        let xc_out = String::from_utf8_lossy(&x64_cli.stdout);
        assert!(
            xc_out.contains("OK: 3 test(s) passed; 0 failed; 1 filtered out on x86_64-linux"),
            "{xc_out}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}
