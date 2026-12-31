//! End-to-end verification suite for `std/sync.fl`:
//! - `SpinLock` (hardware atomic CAS + `sched_yield` backoff)
//! - `RawMutex`, `Condvar`, `WaitGroup` (OS-backed POSIX pthreads, 64B aligned storage)
//! - Generic `Mutex<T>` (`get_copy`, `set`, `lock_raw`/`unlock_raw`/`raw_mutex_ptr`, `drop`/`free`)
//! - Thread-safe MPSC/MPMC bounded & unbounded `Channel<T>` (growable power-of-two ring buffer)
//!   + ownership-transferring `LinearChannel<T>`
//!
//! Verifies:
//! 1. `0` `Unsafe` blocks and `0` `@trusted` functions via both checker and `flint explain --assumptions`
//! 2. LIVE multi-threaded execution on macOS ARM64 (+ real hardware atomic instructions via `otool -tV`)
//! 3. Linux x86-64 ELF64 codegen (+ clean `objdump -d`) + LIVE multi-threaded execution on the x86-64 host via SSH
//! 4. Static capability (`F210` missing `Thread`/`Alloc`) and linearity (`F220` use-after-`free`) enforcement

mod common;
use common::X86_HOST;
use flint_arm64::compile_ssa_arm64;
use flint_check::check_for_target;
use flint_core::{SimdWidth, TargetConfig};
use flint_ir::lower_to_ssa_with_tests_for_target;
use flint_syntax::{load_program_with_options, Item};
use flint_x86_64::compile_ssa_x86_64;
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

fn flint_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_flint"))
}

fn hub_is_reachable() -> bool {
    Command::new("ssh")
        .args(["-o", "ConnectTimeout=2", "-o", "BatchMode=yes", X86_HOST, "true"])
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn run_x64_on_hub_if_reachable(tag: &str, elf_bytes: &[u8]) {
    if !hub_is_reachable() {
        return;
    }
    let pid = std::process::id();
    let local_p = std::env::temp_dir().join(format!("flint_sync_{tag}_{pid}.elf"));
    let remote_p = format!("/tmp/flint_sync_{tag}_{pid}.elf");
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
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn std_sync_zero_unsafe_and_zero_trusted() {
    let root = repo_root();
    let sync_path = root.join("std/sync.fl");

    // 1. Verify via checker directly
    let arm_t = TargetConfig::arm64();
    let (prog, _, _) =
        load_program_with_options(&sync_path, None, arm_t, &[]).expect("load std/sync.fl");
    let checked = check_for_target(&prog, arm_t).expect("check std/sync.fl");
    assert_eq!(checked.unsafe_blocks, 0, "std/sync.fl must have 0 Unsafe blocks");
    let trusted_count: usize = prog
        .items
        .iter()
        .map(|it| match it {
            Item::Fn(f) => usize::from(f.attrs.iter().any(|a| a.name == "trusted")),
            Item::Impl(imp) => imp
                .methods
                .iter()
                .filter(|m| m.attrs.iter().any(|a| a.name == "trusted"))
                .count(),
            _ => 0,
        })
        .sum();
    assert_eq!(trusted_count, 0, "std/sync.fl must have 0 @trusted functions");

    // 2. Verify via CLI `flint explain --assumptions std/sync.fl`
    let out = Command::new(flint_bin())
        .current_dir(&root)
        .args(["explain", "--assumptions", "std/sync.fl"])
        .output()
        .expect("run flint explain --assumptions");
    assert!(
        out.status.success(),
        "flint explain --assumptions failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("`provide { Unsafe }` blocks:   0"),
        "expected 0 Unsafe blocks in assumptions output:\n{stdout}"
    );
    assert!(
        stdout.contains("`@trusted` functions:          0"),
        "expected 0 @trusted functions in assumptions output:\n{stdout}"
    );
}

#[test]
fn std_sync_multithreaded_stress_arm64_and_x86_64_live() {
    let root = repo_root();
    let tests_path = root.join("std/sync_tests.fl");
    let pid = std::process::id();

    // 1. macOS ARM64 live multi-threaded execution + otool hardware atomic verification
    let arm_t = TargetConfig::arm64();
    let (prog_arm, _, _) = load_program_with_options(&tests_path, None, arm_t, &[])
        .expect("load std/sync_tests.fl (arm64)");
    let checked_arm = check_for_target(&prog_arm, arm_t).expect("check std/sync_tests.fl (arm64)");
    assert_eq!(checked_arm.unsafe_blocks, 0, "std/sync_tests.fl must have 0 Unsafe blocks");

    let ssa_arm = lower_to_ssa_with_tests_for_target(&prog_arm, &checked_arm, 1, arm_t)
        .expect("lower std/sync_tests.fl (arm64)");
    assert_eq!(ssa_arm.test_names.len(), 6, "expected 6 tests in std/sync_tests.fl");

    let art_arm = compile_ssa_arm64(&ssa_arm, "std_sync_tests").expect("arm64 codegen");
    let arm_bin = std::env::temp_dir().join(format!("flint_std_sync_arm64_{pid}"));
    std::fs::write(&arm_bin, &art_arm.binary).expect("write arm64 bin");
    std::fs::set_permissions(&arm_bin, std::fs::Permissions::from_mode(0o755)).unwrap();

    // Execute live twice to stress thread interleavings
    for iter in 0..2 {
        let arm_out = Command::new(&arm_bin).output().expect("execute arm64 bin");
        assert!(
            arm_out.status.success(),
            "ARM64 live stress run #{iter} failed (exit {:?}): stdout={} stderr={}",
            arm_out.status.code(),
            String::from_utf8_lossy(&arm_out.stdout),
            String::from_utf8_lossy(&arm_out.stderr)
        );
    }

    let otool_out = Command::new("/usr/bin/otool")
        .args(["-tV", arm_bin.to_str().unwrap()])
        .output()
        .expect("run /usr/bin/otool");
    let _ = std::fs::remove_file(&arm_bin);
    let arm_dis = String::from_utf8_lossy(&otool_out.stdout);
    assert!(arm_dis.contains("ldaxr"), "ARM64 missing ldaxr");
    assert!(arm_dis.contains("stlxr"), "ARM64 missing stlxr");
    assert!(arm_dis.contains("stlr"), "ARM64 missing stlr");
    assert!(arm_dis.contains("ldar"), "ARM64 missing ldar");

    // 2. Linux x86-64 ELF64 codegen + objdump check + LIVE execution on the x86-64 host
    let x64_t = TargetConfig::x86_64(SimdWidth::W128);
    let (prog_x64, _, _) = load_program_with_options(&tests_path, None, x64_t, &[])
        .expect("load std/sync_tests.fl (x86_64)");
    let checked_x64 = check_for_target(&prog_x64, x64_t).expect("check std/sync_tests.fl (x86_64)");
    let ssa_x64 = lower_to_ssa_with_tests_for_target(&prog_x64, &checked_x64, 1, x64_t)
        .expect("lower std/sync_tests.fl (x86_64)");
    let art_x64 = compile_ssa_x86_64(&ssa_x64).expect("x86_64 codegen");
    assert_eq!(&art_x64.binary[0..4], b"\x7FELF", "invalid ELF magic");
    assert_eq!(art_x64.binary[4], 2, "expected ELF64");
    assert_eq!(
        u16::from_le_bytes([art_x64.binary[18], art_x64.binary[19]]),
        62,
        "expected EM_X86_64"
    );
    assert!(art_x64.code_bytes > 0, "x86_64 code empty");

    let x64_elf = std::env::temp_dir().join(format!("flint_std_sync_x64_{pid}.elf"));
    std::fs::write(&x64_elf, &art_x64.binary).expect("write x64 elf");
    if let Ok(dis) = Command::new("objdump")
        .args(["-d", "--arch-name=x86-64", x64_elf.to_str().unwrap()])
        .output()
    {
        if dis.status.success() {
            let txt = String::from_utf8_lossy(&dis.stdout);
            assert!(
                !txt.contains("<unknown>") && !txt.contains("(bad)"),
                "invalid x86-64 instruction in disassembly"
            );
            assert!(txt.contains("cmpxchg"), "x86-64 missing lock cmpxchg");
            assert!(txt.contains("xadd"), "x86-64 missing lock xadd");
        }
    }
    let _ = std::fs::remove_file(&x64_elf);

    run_x64_on_hub_if_reachable("std_sync_tests", &art_x64.binary);
}

#[test]
fn std_sync_static_effect_and_linearity_safety() {
    let root = repo_root();
    let pid = std::process::id();
    let arm_t = TargetConfig::arm64();

    let assert_err = |tag: &str, src: &str, expected_code: &str| {
        let tmp = root.join(format!("__tmp_sync_neg_{tag}_{pid}.fl"));
        std::fs::write(&tmp, src).expect("write tmp fl");
        let res = load_program_with_options(&tmp, None, arm_t, &[]);
        let _ = std::fs::remove_file(&tmp);
        let (prog, _, _) = res.unwrap_or_else(|d| panic!("[{tag}] load failed: {d:?}"));
        let Err(ds) = check_for_target(&prog, arm_t) else {
            panic!("[{tag}] expected diagnostic `{expected_code}`, but check succeeded!");
        };
        let codes: Vec<&str> = ds.iter().map(|d| d.code).collect();
        assert!(
            codes.contains(&expected_code),
            "[{tag}] expected `{expected_code}`, got {codes:?} ({ds:?})"
        );
    };

    // 1. Missing `Thread` effect when calling `Mutex::new` or `Channel::send` -> F210
    assert_err(
        "missing_thread_mutex",
        r#"
use "std/sync.fl"
fn bad() with { Alloc } {
    let m = Mutex::<u64>::new(1)
    m.free()
}
"#,
        "F210",
    );

    assert_err(
        "missing_thread_spinlock",
        r#"
use "std/sync.fl"
fn bad() with { Alloc } {
    let s = SpinLock::new()
    s.lock()
    s.unlock()
    s.free()
}
"#,
        "F210",
    );

    // 2. Missing `Alloc` effect when creating `SpinLock` -> F210
    assert_err(
        "missing_alloc_spinlock",
        r#"
use "std/sync.fl"
fn bad() with { Thread } {
    let s = SpinLock::new()
    s.free()
}
"#,
        "F210",
    );

    // 3. Use-after-free on `Channel<u64>` -> F220
    assert_err(
        "use_after_free_channel",
        r#"
use "std/sync.fl"
fn bad() with { Alloc, Thread } {
    let ch = Channel::<u64>::new()
    ch.free()
    let _ = ch.send(1)
}
"#,
        "F220",
    );

    // 4. Use-after-free on `Mutex<u64>` -> F220
    assert_err(
        "use_after_free_mutex",
        r#"
use "std/sync.fl"
fn bad() with { Alloc, Thread } {
    let m = Mutex::<u64>::new(10)
    m.free()
    let _ = m.get_copy()
}
"#,
        "F220",
    );
}
