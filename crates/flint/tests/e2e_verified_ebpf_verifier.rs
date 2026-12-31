#![forbid(unsafe_code)]
//! End-to-end verification, standalone proof-trace checking, negative prover mutation suite,
//! and cross-target (ARM64, WASM32, x86-64 Linux ELF) CVE corpus execution tests for
//! `examples/verified_ebpf_verifier.fl`.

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
        let local_p = std::env::temp_dir().join(format!("flint_ebpf_x64_{tag}_{pid}_{seq}.elf"));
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
        let local_p = std::env::temp_dir().join(format!("flint_ebpf_x64_{tag}_{pid}_{seq}.elf"));
        let remote_p = format!("/tmp/flint_ebpf_x64_{tag}_{pid}_{seq}.elf");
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
            std::env::temp_dir().join(format!("flint_ebpf_x64_docker_{tag}_{pid}_{seq}"));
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
        "flint_ebpf_verifier_{tag}_{}_{}",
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
    let base_fl = base_dir.join("verified_ebpf_verifier.fl");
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
#[ignore = "slow: full eBPF verifier formal proof + certificate check (run with -- --include-ignored)"]
fn verified_ebpf_verifier_proves_and_passes_standalone_checker() {
    let root = workspace_root();
    let fl_path = root.join("examples/verified_ebpf_verifier.fl");
    let tmp = unique_tmp_dir("proof_trace");
    let trace_path = tmp.join("ebpf_trace.json");

    let out = Command::new(flint_bin())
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
        "flint-check-proof rejected valid eBPF verifier trace:\nstdout:\n{chk_out}\nstderr:\n{chk_err}"
    );
    assert!(
        chk_out.starts_with("OK (source-bound): verified "),
        "unexpected flint-check-proof output:\n{chk_out}"
    );
}

#[test]
#[ignore = "slow: eBPF verifier mutation suite re-proving many mutants (run with -- --include-ignored)"]
fn verified_ebpf_verifier_mutation_kills_all_broken_proofs() {
    let root = workspace_root();
    let fl_path = root.join("examples/verified_ebpf_verifier.fl");
    let orig = std::fs::read_to_string(&fl_path).expect("read verified_ebpf_verifier.fl");
    let tmp = unique_tmp_dir("mutants");

    let mutants: [(&str, &str, &str); 26] = [
        (
            "allow_zero_offset_backedge",
            "if offs[i] < 1 || offs[i] >= ((n - 1 - i) as u64)",
            "if offs[i] < 0 || offs[i] >= ((n - 1 - i) as u64)",
        ),
        (
            "allow_r10_frame_ptr_write",
            "if (opcodes[i] <= 8 || opcodes[i] == 12) && dsts[i] >= 10",
            "if (opcodes[i] <= 8 || opcodes[i] == 12) && dsts[i] > 10",
        ),
        (
            "drop_alu64_add_wrap_check",
            "if a_max <= 18446744073709551615 - b_max { out_min = a_min + b_min; out_max = a_max + b_max; return 1 }",
            "if a_max <= 18446744073709551615 { out_min = a_min + b_min; out_max = a_max + b_max; return 1 }",
        ),
        (
            "drop_alu64_sub_underflow_check",
            "if a_min >= b_max { out_min = a_min - b_max; out_max = a_max - b_min; return 1 }",
            "if a_max >= b_min { out_min = a_min - b_max; out_max = a_max - b_min; return 1 }",
        ),
        (
            "drop_alu32_zext_widening_check",
            "{ if a_max <= 4294967295 { out_min = a_min; out_max = a_max } else { out_min = 0; out_max = 4294967295 } }",
            "{ out_min = a_min; out_max = a_max }",
        ),
        (
            "weaken_mem_access_width_guard",
            "if width > rem || off_max > rem - width { return 0 }; 1",
            "if width > rem || off_max > rem { return 0 }; 1",
        ),
        (
            "break_branch_lt_bound_zero_check",
            "if bound == 0 || umin >= bound { new_min = 0; new_max = 0; return 0 }",
            "if umin > bound { new_min = 0; new_max = 0; return 0 }",
        ),
        // Adversarial audit mutants (formerly accepted when ebpf_verify_program lacked concrete safety contracts):
        (
            "loads_never_bounds_checked",
            "  let mok = ebpf_check_mem_access(st_min[sri], st_max[sri], off, imm, ctx_len)\n  if mok == 0 { return 0 }\n",
            "",
        ),
        (
            "stores_never_bounds_checked",
            "  let mok = ebpf_check_mem_access(st_min[dri], st_max[dri], off, imm, ctx_len)\n  if mok == 0 { return 0 }\n",
            "",
        ),
        (
            "uninit_reg_read_op2_allowed",
            "if op == 2 { if sk == 0 { return 0 };",
            "if op == 2 {",
        ),
        (
            "every_step_accepted_main_loop",
            "      if ok == 0 { return 0 }\n",
            "",
        ),
        (
            "table_stores_bounds_check_deleted",
            "      if ebpf_check_mem_access(0, st_max[dri], offs[p], imms[p], ctx_len) == 0 { return 0 }\n",
            "",
        ),
        (
            "table_init_dst_check_deleted",
            "      if op >= 3 && op <= 10 && st_meta[dmi] == 0 { return 0 }\n",
            "",
        ),
        (
            "table_init_src_check_deleted",
            "      if (op == 2 || op == 4 || op == 6 || op == 13) && st_meta[smi] == 0 { return 0 }\n",
            "",
        ),
        (
            "table_exit_r0_check_deleted",
            "      if op == 14 && st_meta[r0i] != 1 { return 0 }\n",
            "",
        ),
        // Adversarial audit round-7 mutants (table entry + abstract-step + closure coverage):
        (
            "alu_step_never_marks_next_reachable",
            "ebpf_merge_state_upd(pc, pc + 1, dst, nk, nlo, nhi, n, inout st_meta, inout st_min, inout st_max); 1",
            "1",
        ),
        (
            "alu_step_records_zero_range",
            "ebpf_merge_state_upd(pc, pc + 1, dst, nk, nlo, nhi, n, inout st_meta, inout st_min, inout st_max); 1",
            "ebpf_merge_state_upd(pc, pc + 1, dst, nk, 0, 0, n, inout st_meta, inout st_min, inout st_max); 1",
        ),
        (
            "load_step_records_zero_range",
            "dst, 1, 0, ebpf_load_width_max(imm), n",
            "dst, 1, 0, 0, n",
        ),
        (
            "branch_taken_path_deleted",
            "  if tf == 1 { ebpf_merge_state_upd(pc, target, dst, 1, tmin, tmax, n, inout st_meta, inout st_min, inout st_max) }\n",
            "",
        ),
        (
            "branch_fallthrough_path_deleted",
            "  if ff == 1 { ebpf_merge_state_upd(pc, pc + 1, dst, 1, fmin, fmax, n, inout st_meta, inout st_min, inout st_max) }\n",
            "",
        ),
        (
            "init_state_deleted_in_driver",
            "  ebpf_init_state(n, inout st_meta, inout st_min, inout st_max)\n",
            "",
        ),
        (
            "abstract_interp_skipped_in_driver",
            "let run_ok = ebpf_run_abstract_interp(opcodes, dsts, srcs, offs, imms, ctx_len, inout st_meta, inout st_min, inout st_max)",
            "let run_ok: u64 = 1",
        ),
        (
            "table_entry_regs_check_deleted",
            "  if ebpf_verify_table_entry_regs(st_meta, st_min, st_max) == 0 { return 0 }\n",
            "",
        ),
        (
            "closure_alu_mem_check_deleted",
            "  if ebpf_verify_closure_alu_mem(opcodes, dsts, srcs, imms, st_meta, st_min, st_max) == 0 { return 0 }\n",
            "",
        ),
        (
            "closure_ctrl_check_deleted",
            "  if ebpf_verify_closure_ctrl(opcodes, dsts, offs, imms, st_meta, st_min, st_max) == 0 { return 0 }\n",
            "",
        ),
        (
            "closure_load_dst_check_deleted",
            "  if ebpf_verify_closure_op12_dst(opcodes, dsts, imms, st_meta, st_min, st_max) == 0 { return 0 }\n",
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
                    "[{name}] mutation target snippet not found in verified_ebpf_verifier.fl"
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
#[ignore = "slow: builds verified_ebpf_verifier.fl across targets (triggers full eBPF proof; run with -- --include-ignored)"]
fn verified_ebpf_verifier_cve_corpus_and_cross_target() {
    let root = workspace_root();
    let fl_path = root.join("examples/verified_ebpf_verifier.fl");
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

    // 2. Copy into temp dir so the first build warms `tmp/.flint/proof_cache` (cleaned up on exit)
    //    and subsequent cross-target + Item-15 full-run harness builds reuse the verified proofs.
    let cached_fl = tmp.join("verified_ebpf_verifier.fl");
    std::fs::copy(&fl_path, &cached_fl).expect("copy verified_ebpf_verifier.fl to tmp");

    // 2a. Native ARM64 build + live CVE corpus execution
    let arm_bin = tmp.join("ebpf_verifier_arm64");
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
    // Cases 1..=2 valid filters PASS (1), cases 3..=10 exploits/CVEs REJECT (0)
    assert_eq!(
        arm_stdout.trim(),
        "1\n1\n0\n0\n0\n0\n0\n0\n0\n0",
        "unexpected ARM64 CVE corpus output:\n{arm_stdout}"
    );

    // 3. WASM32 build + live Node.js execution across all 10 valid + CVE cases and 11 Item-15 exec cases
    let wasm_path = tmp.join("ebpf_verifier.wasm");
    let mjs_path = tmp.join("ebpf_verifier.mjs");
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
        "import * as m from {};\n\
         const verifyOut = [];\n\
         for (let cid = 1n; cid <= 10n; cid++) verifyOut.push(m.run_suite_case(cid).toString());\n\
         const execOut = [];\n\
         for (let cid = 1n; cid <= 11n; cid++) execOut.push(m.run_exec_case(cid).toString());\n\
         console.log(verifyOut.join(','));\n\
         console.log(execOut.join(','));\n",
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
    let wasm_lines: Vec<&str> = wasm_stdout.trim().lines().collect();
    assert_eq!(
        wasm_lines.len(),
        2,
        "expected 2 lines of WASM32 output (verify + exec):\n{wasm_stdout}"
    );
    assert_eq!(
        wasm_lines[0],
        "1,1,0,0,0,0,0,0,0,0",
        "unexpected WASM32 CVE corpus verifier output:\n{wasm_stdout}"
    );
    // Concrete execution of `ebpf_verify_and_run` across valid filters (1, 2, 11) and CVE exploits (3..=10):
    //   cid=1:  r0=0x1234 (4660), pkt[16]=8 (from STX_MEM), steps=6 -> 4660*65536 + 8*256 + 6 = 305399814
    //   cid=2:  r0=0x5678 (22136), fall-through 8B LDX_MEM, steps=6 -> 22136*256 + 6 = 5666822
    //   cid=3..10: all 8 CVE exploits rejected -> 0
    //   cid=11: branch-taken path skipping 8B load, r0=0, steps=4   -> 10000 + 0 + 4 = 10004
    assert_eq!(
        wasm_lines[1],
        "305399814,5666822,0,0,0,0,0,0,0,0,10004",
        "unexpected WASM32 full-run interpreter output:\n{wasm_stdout}"
    );

    // 4. Linux x86-64 ELF64 cross-target build + live execution parity with ARM64/WASM32
    let x64_path = tmp.join("ebpf_verifier_x86_64");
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
    assert_valid_elf64_x86_64("verified_ebpf_verifier", &elf_bytes);
    if let Some(x64_stdout) = run_x64_live_if_available("verified_ebpf_verifier", &elf_bytes) {
        assert_eq!(
            x64_stdout.trim(),
            arm_stdout.trim(),
            "x86-64 live eBPF verifier corpus output diverged from ARM64:\nx86-64:\n{x64_stdout}\nARM64:\n{arm_stdout}"
        );
    }

    // 5. Full-run concrete interpreter parity (`run_exec_case(1..=11)`) across ARM64 & live x86-64
    let orig_src = std::fs::read_to_string(&cached_fl).expect("read cached verified_ebpf_verifier.fl");
    let main_needle = "fn main() with { Fs } {\n  provide { Alloc } {\n    let mut cid: u64 = 1\n    while cid <= 10 { Fs.print_u64(run_suite_case(cid)); cid = cid + 1 }\n    let _exec_smoke = run_exec_case(1)\n  }\n}";
    assert!(
        orig_src.contains(main_needle),
        "expected main() in examples/verified_ebpf_verifier.fl"
    );
    let exec_main = "fn main() with { Fs } {\n  provide { Alloc } {\n    let mut cid: u64 = 1\n    while cid <= 11 { Fs.print_u64(run_exec_case(cid)); cid = cid + 1 }\n  }\n}";
    let exec_fl = tmp.join("ebpf_exec_cases.fl");
    std::fs::write(&exec_fl, orig_src.replacen(main_needle, exec_main, 1))
        .expect("write ebpf_exec_cases.fl");
    let expected_exec_lines = "305399814\n5666822\n0\n0\n0\n0\n0\n0\n0\n0\n10004";

    let exec_arm_bin = tmp.join("ebpf_exec_arm64");
    let build_exec_arm = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "build",
            exec_fl.to_str().unwrap(),
            "-o",
            exec_arm_bin.to_str().unwrap(),
        ])
        .output()
        .expect("build ARM64 exec harness");
    assert!(
        build_exec_arm.status.success(),
        "ARM64 exec harness build failed:\n{}\n{}",
        String::from_utf8_lossy(&build_exec_arm.stdout),
        String::from_utf8_lossy(&build_exec_arm.stderr)
    );
    let run_exec_arm = Command::new(&exec_arm_bin).output().expect("run ARM64 exec harness");
    assert!(
        run_exec_arm.status.success(),
        "ARM64 exec harness failed: {}",
        String::from_utf8_lossy(&run_exec_arm.stderr)
    );
    let exec_arm_out = String::from_utf8_lossy(&run_exec_arm.stdout);
    assert_eq!(
        exec_arm_out.trim(),
        expected_exec_lines,
        "unexpected ARM64 full-run output:\n{exec_arm_out}"
    );

    let exec_x64_path = tmp.join("ebpf_exec_x86_64");
    let build_exec_x64 = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "build",
            "--target",
            "x86_64-linux",
            exec_fl.to_str().unwrap(),
            "-o",
            exec_x64_path.to_str().unwrap(),
        ])
        .output()
        .expect("build x86_64-linux exec harness");
    assert!(
        build_exec_x64.status.success(),
        "x86_64-linux exec harness build failed:\n{}\n{}",
        String::from_utf8_lossy(&build_exec_x64.stdout),
        String::from_utf8_lossy(&build_exec_x64.stderr)
    );
    let exec_elf_bytes = std::fs::read(&exec_x64_path).expect("read x86_64 exec ELF");
    if let Some(exec_x64_out) =
        run_x64_live_if_available("verified_ebpf_verifier_exec11", &exec_elf_bytes)
    {
        assert_eq!(
            exec_x64_out.trim(),
            expected_exec_lines,
            "x86-64 live full-run output diverged from ARM64/WASM32:\n{exec_x64_out}"
        );
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn verified_ebpf_full_run_interpreter_mutation_kills_broken_proofs() {
    let root = workspace_root();
    let fl_path = root.join("examples/verified_ebpf_verifier.fl");
    let full_src = std::fs::read_to_string(&fl_path).expect("read verified_ebpf_verifier.fl");

    // Extract the real Section 4B full-run interpreter directly from `examples/verified_ebpf_verifier.fl`
    // and pair it with a specification-identical stub of `ebpf_verify_program` so each negative
    // mutation runs fast without re-proving Sections 1..3.
    let vp_start = full_src
        .find("pub fn ebpf_verify_program(")
        .expect("ebpf_verify_program start");
    let vp_body = full_src[vp_start..]
        .find("\n{\n  if ebpf_verify_cfg(")
        .expect("ebpf_verify_program body")
        + vp_start;
    let vp_sig = &full_src[vp_start..vp_body];

    let sec4b_start = full_src
        .find("// --- 4B. Full-Run Multi-Step Concrete Interpreter Theorem")
        .expect("Section 4B start");
    let sec5_start = full_src
        .find("// --- 5. Runnable Packet Filter")
        .expect("Section 5 start");
    let sec4b = &full_src[sec4b_start..sec5_start];

    // Slice 1: fast isolated step functions (no ebpf_verify_and_run) for per-opcode step mutants
    let grp_start = sec4b
        .find("// 4 thin opcode-group dispatchers")
        .expect("group dispatchers start");
    let steps_slice = format!("{}\nfn main() {{}}\n", &sec4b[..grp_start]);

    // Slice 2: minimal `ebpf_verify_and_run` slice (only exit + LDX/STX group) for verifier-contract mutants
    let prefix_end = sec4b
        .find("// Isolated per-opcode concrete step functions")
        .expect("isolated steps start");
    let ldx_start = sec4b
        .find("fn ebpf_exec_op_ldx_addr(")
        .expect("ebpf_exec_op_ldx_addr start");
    let g12_start = sec4b
        .find("fn ebpf_exec_group_12_13(")
        .expect("ebpf_exec_group_12_13 start");
    let vr_start = sec4b
        .find("pub fn ebpf_verify_and_run(")
        .expect("ebpf_verify_and_run start");
    let vr_body = &sec4b[vr_start..];
    let if_start = vr_body.find("    if op <= 4 {").expect("if op <= 4");
    let if_g12 = vr_body.find("    } else if op <= 13 {").expect("else if op <= 13");
    let vr_mini = format!(
        "{}    if op <= 11 {{\n      return 0\n{}",
        &vr_body[..if_start],
        &vr_body[if_g12..]
    );
    let verifier_slice = format!(
        "{}\n{}\n{}\n{vp_sig}\n{{ 0 }} proof {{ omega }}\n\n{vr_mini}\nfn main() {{}}\n",
        &sec4b[..prefix_end],
        &sec4b[ldx_start..grp_start],
        &sec4b[g12_start..vr_start],
    );

    let tmp = unique_tmp_dir("fullrun_mutants");
    let empty_trace = tmp.join("forged_trace.json");
    std::fs::write(&empty_trace, r#"{"version":1,"items":[]}"#).expect("write forged trace");

    let mutants: [(&str, bool, &str, &str); 6] = [
        // (name, use_verifier_slice, needle, replacement)
        (
            "drop_ldx_pkt_bounds_guard",
            false,
            "requires forall p in 0..opcodes.len: (st_meta[p * 12 + 11] == 1 && opcodes[p] == 12) => (st_meta[p * 12 + srcs[p]] == 2 && imms[p] >= 1 && imms[p] <= 8 && st_max[p * 11 + srcs[p]] + offs[p] + imms[p] <= ctx_len)",
            "requires forall p in 0..opcodes.len: (st_meta[p * 12 + 11] == 1 && opcodes[p] == 12) => (st_meta[p * 12 + srcs[p]] == 2 && imms[p] >= 1 && imms[p] <= 8)",
        ),
        (
            "drop_stx_pkt_bounds_guard",
            false,
            "requires forall p in 0..opcodes.len: (st_meta[p * 12 + 11] == 1 && opcodes[p] == 13) => (st_meta[p * 12 + dsts[p]] == 2 && st_meta[p * 12 + srcs[p]] != 0 && imms[p] >= 1 && imms[p] <= 8 && st_max[p * 11 + dsts[p]] + offs[p] + imms[p] <= ctx_len)",
            "requires forall p in 0..opcodes.len: (st_meta[p * 12 + 11] == 1 && opcodes[p] == 13) => (st_meta[p * 12 + dsts[p]] == 2 && st_meta[p * 12 + srcs[p]] != 0 && imms[p] >= 1 && imms[p] <= 8)",
        ),
        (
            "drop_mov_reg_init_check",
            false,
            "requires forall p in 0..opcodes.len: (st_meta[p * 12 + 11] == 1 && (opcodes[p] == 2 || opcodes[p] == 4 || opcodes[p] == 6)) => (st_meta[p * 12 + srcs[p]] != 0)",
            "requires pc < n",
        ),
        (
            "allow_ja_self_loop_nontermination",
            false,
            "  let q = pc + 1 + (offs[pc] as usize)\n  assert st_meta[q * 12 + 11] == 1\n  q",
            "  let q = pc\n  assert st_meta[q * 12 + 11] == 1\n  q",
        ),
        (
            "drop_verifier_exit_r0_postcond",
            true,
            "    && (forall p in 0..opcodes.len: (st_meta[p * 12 + 11] == 1 && opcodes[p] == 14) => (st_meta[p * 12] == 1))\n",
            "",
        ),
        (
            "drop_verifier_ldx_bounds_postcond",
            true,
            "    && (forall p in 0..opcodes.len: (st_meta[p * 12 + 11] == 1 && opcodes[p] == 12) => (st_meta[p * 12 + srcs[p]] == 2 && imms[p] >= 1 && imms[p] <= 8 && st_max[p * 11 + srcs[p]] + offs[p] + imms[p] <= ctx_len))\n",
            "",
        ),
    ];

    let bin = flint_bin();
    let chk_bin = check_proof_bin();
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for &(name, use_verifier_slice, needle, replacement) in &mutants {
            let base = if use_verifier_slice {
                &verifier_slice
            } else {
                &steps_slice
            };
            let root = &root;
            let tmp = &tmp;
            let bin = &bin;
            let chk_bin = &chk_bin;
            let empty_trace = &empty_trace;
            handles.push(s.spawn(move || {
                assert!(
                    base.contains(needle),
                    "[{name}] mutation target snippet not found in extracted Section 4B slice"
                );
                let mutated = base.replacen(needle, replacement, 1);
                assert_ne!(mutated, *base, "[{name}] mutation produced identical source");
                let mut_path = tmp.join(format!("fullrun_mutant_{name}.fl"));
                std::fs::write(&mut_path, &mutated).expect("write fullrun mutant file");

                // 1. Prover MUST reject with F401
                let out = Command::new(bin)
                    .current_dir(root)
                    .env("FLINT_PROOF_JOBS", "4")
                    .args(["check", "--no-cache", mut_path.to_str().unwrap()])
                    .output()
                    .expect("spawn flint check on fullrun mutant");
                let combined = format!(
                    "{}\n{}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
                assert!(
                    !out.status.success(),
                    "[{name}] broken full-run mutant unexpectedly passed verification:\n{combined}"
                );
                assert!(
                    combined.contains("F401"),
                    "[{name}] expected F401 proof failure diagnostic, got:\n{combined}"
                );

                // 2. Strict standalone checker MUST reject any forged trace for the mutated source
                let chk = Command::new(chk_bin)
                    .args([
                        "--source",
                        mut_path.to_str().unwrap(),
                        "--strict-termination",
                        empty_trace.to_str().unwrap(),
                    ])
                    .output()
                    .expect("spawn flint-check-proof on fullrun mutant");
                assert!(
                    !chk.status.success(),
                    "[{name}] flint-check-proof unexpectedly accepted forged trace for mutant"
                );
            }));
        }
        for h in handles {
            h.join().expect("fullrun mutant worker panicked");
        }
    });

    let _ = std::fs::remove_dir_all(&tmp);
}
