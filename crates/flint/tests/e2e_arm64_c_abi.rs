mod common;
use common::X86_HOST;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn flint_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_flint"))
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn tmp_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "flint_arm64_c_abi_{tag}_{}_{n}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn hub_is_reachable() -> bool {
    Command::new("ssh")
        .args(["-o", "ConnectTimeout=2", "-o", "BatchMode=yes", X86_HOST, "true"])
        .output()
        .is_ok_and(|o| o.status.success())
}

fn run_x64_live_if_available(elf_path: &Path, tag: &str) -> Option<String> {
    if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        let out = Command::new(elf_path)
            .output()
            .expect("run x86-64 ELF natively");
        assert!(
            out.status.success(),
            "[{tag}] native x86-64 execution failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        return Some(String::from_utf8_lossy(&out.stdout).into_owned());
    }
    if hub_is_reachable() {
        let remote = format!("/tmp/flint_cabi_{}_{tag}.elf", std::process::id());
        let cp = Command::new("scp")
            .args(["-q", elf_path.to_str().unwrap(), &format!("{X86_HOST}:{remote}")])
            .output()
            .expect("scp to the x86-64 host");
        assert!(cp.status.success(), "[{tag}] scp to the x86-64 host failed");
        let run = Command::new("ssh")
            .args([
                X86_HOST,
                &format!("chmod +x {remote} && {remote}; rc=$?; rm -f {remote}; exit $rc"),
            ])
            .output()
            .expect("ssh run");
        assert!(
            run.status.success(),
            "[{tag}] x86-64 execution failed (rc={:?}):\nstdout:\n{}\nstderr:\n{}",
            run.status.code(),
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr)
        );
        println!("[x86-64 live over ssh] {tag} OK");
        return Some(String::from_utf8_lossy(&run.stdout).into_owned());
    }
    let docker_ok = Command::new("docker")
        .args(["info"])
        .output()
        .is_ok_and(|o| o.status.success());
    if docker_ok {
        let parent = elf_path.parent().unwrap();
        let fname = elf_path.file_name().unwrap().to_str().unwrap();
        let run = Command::new("docker")
            .args([
                "run",
                "--rm",
                "--platform",
                "linux/amd64",
                "-v",
                &format!("{}:/work:ro", parent.display()),
                "debian:bookworm-slim",
                &format!("/work/{fname}"),
            ])
            .output()
            .expect("docker run x86-64 ELF");
        assert!(
            run.status.success(),
            "[{tag}] docker x86-64 execution failed:\n{}",
            String::from_utf8_lossy(&run.stderr)
        );
        println!("[x86-64 live via docker] {tag} OK");
        return Some(String::from_utf8_lossy(&run.stdout).into_owned());
    }
    println!("[x86-64 live SKIPPED] {tag}: neither FLINT_X86_HOST nor docker reachable");
    None
}

/// Function pointers (`FnAddr` / `CallIndirectC`), `extern "C" fn`, and `@export`
/// with 8, 9, 14, 15, 16, and 20 parameters must all use C-ABI entry prologues and agree
/// with direct calls on both ARM64 and x86-64.
#[test]
fn item1_fn_ptr_extern_c_and_export_8_9_14_15_16_20_params_arm64_and_x86_64() {
    let dir = tmp_dir("item1_fnptr");
    let root = workspace_root();

    let fl_src = r#"
fn cb8(a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64, a7: u64) -> u64 {
  a0*1 + a1*2 + a2*3 + a3*4 + a4*5 + a5*6 + a6*7 + a7*8
}

fn cb9(a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64, a7: u64, a8: u64) -> u64 {
  a0*1 + a1*2 + a2*3 + a3*4 + a4*5 + a5*6 + a6*7 + a7*8 + a8*9
}

fn cb14(
  a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64,
  a7: u64, a8: u64, a9: u64, a10: u64, a11: u64, a12: u64, a13: u64
) -> u64 {
  a0*1 + a1*2 + a2*3 + a3*4 + a4*5 + a5*6 + a6*7 + a7*8 + a8*9 + a9*10 + a10*11 + a11*12 + a12*13 + a13*14
}

fn cb15(
  a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64,
  a7: u64, a8: u64, a9: u64, a10: u64, a11: u64, a12: u64, a13: u64, a14: u64
) -> u64 {
  a0*1 + a1*2 + a2*3 + a3*4 + a4*5 + a5*6 + a6*7 + a7*8 + a8*9 + a9*10 + a10*11 + a11*12 + a12*13 + a13*14 + a14*15
}

extern "C" fn ext16(
  a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64, a7: u64,
  a8: u64, a9: u64, a10: u64, a11: u64, a12: u64, a13: u64, a14: u64, a15: u64
) -> u64 {
  a0*1 + a1*2 + a2*3 + a3*4 + a4*5 + a5*6 + a6*7 + a7*8 + a8*9 + a9*10 + a10*11 + a11*12 + a12*13 + a13*14 + a14*15 + a15*16
}

fn cb20_mix_f64(
  a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64, a7: u64,
  a8: u64, a9: u64, a10: u64, a11: u64,
  f0: f64, f1: f64, f2: f64, f3: f64, f4: f64, f5: f64, f6: f64, f7: f64, f8: f64, f9: f64
) -> u64 {
  let gs = a0*1 + a1*2 + a2*3 + a3*4 + a4*5 + a5*6 + a6*7 + a7*8 + a8*9 + a9*10 + a10*11 + a11*12
  let fs = f0 + f1*2.0 + f2*3.0 + f3*4.0 + f4*5.0 + f5*6.0 + f6*7.0 + f7*8.0 + f8*9.0 + f9*10.0
  gs + (fs as u64)
}

@export
pub fn exp9_slices_and_scalar(
  s0: Slice<u64>, s1: Slice<u64>, s2: Slice<u64>, s3: Slice<u64>, extra: u64
) -> u64 {
  let mut acc = extra * 100
  if s0.len > 0 { acc = acc + s0[0] }
  if s1.len > 0 { acc = acc + s1[0] * 2 }
  if s2.len > 0 { acc = acc + s2[0] * 3 }
  if s3.len > 0 { acc = acc + s3[0] * 4 }
  acc
}

struct Dispatch {
  f9: fn(u64, u64, u64, u64, u64, u64, u64, u64, u64) -> u64,
  f15: fn(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64) -> u64,
}

fn call_via_param9(
  g: fn(u64, u64, u64, u64, u64, u64, u64, u64, u64) -> u64
) -> u64 with { Ffi } {
  g(1, 2, 3, 4, 5, 6, 7, 8, 9)
}

fn call_via_param20(
  g: fn(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64) -> u64
) -> u64 with { Ffi } {
  g(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0)
}

fn main() with { Alloc, Fs, Ffi } {
  let g8: fn(u64, u64, u64, u64, u64, u64, u64, u64) -> u64 = cb8
  let g9: fn(u64, u64, u64, u64, u64, u64, u64, u64, u64) -> u64 = cb9
  let g14: fn(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64) -> u64 = cb14
  let g15: fn(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64) -> u64 = cb15
  let g16: extern "C" fn(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64) -> u64 = ext16
  let d = Dispatch { f9: cb9, f15: cb15 }

  // Indirect calls through local fn pointers, callback params, and struct fields
  Fs.print_u64(g8(1, 2, 3, 4, 5, 6, 7, 8))
  Fs.print_u64(g9(1, 2, 3, 4, 5, 6, 7, 8, 9))
  Fs.print_u64(call_via_param9(cb9))
  Fs.print_u64((d.f9)(1, 2, 3, 4, 5, 6, 7, 8, 9))
  Fs.print_u64(g14(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14))
  Fs.print_u64(g15(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15))
  Fs.print_u64((d.f15)(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15))
  Fs.print_u64(g16(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16))
  Fs.print_u64(call_via_param20(cb20_mix_f64))

  // Matching direct calls to the exact same functions (must agree 100%)
  Fs.print_u64(cb8(1, 2, 3, 4, 5, 6, 7, 8))
  Fs.print_u64(cb9(1, 2, 3, 4, 5, 6, 7, 8, 9))
  Fs.print_u64(cb14(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14))
  Fs.print_u64(cb15(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15))
  Fs.print_u64(ext16(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16))
  Fs.print_u64(cb20_mix_f64(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0))

  // Direct call to @export function with 9 flattened GPR params (4 slices + 1 scalar)
  let mut b0 = Buf<u64>::new(); b0.push(11)
  let mut b1 = Buf<u64>::new(); b1.push(22)
  let mut b2 = Buf<u64>::new(); b2.push(33)
  let mut b3 = Buf<u64>::new(); b3.push(44)
  Fs.print_u64(exp9_slices_and_scalar(b0.as_slice(), b1.as_slice(), b2.as_slice(), b3.as_slice(), 7))
  b0.free(); b1.free(); b2.free(); b3.free()
}
"#;

    let fl_path = dir.join("fnptr_item1.fl");
    std::fs::write(&fl_path, fl_src).unwrap();
    let arm_bin = dir.join("fnptr_arm64");
    let x64_elf = dir.join("fnptr_x64.elf");

    let b_arm = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "build",
            "--no-cache",
            fl_path.to_str().unwrap(),
            "-o",
            arm_bin.to_str().unwrap(),
        ])
        .output()
        .expect("build ARM64");
    assert!(
        b_arm.status.success(),
        "ARM64 build failed:\n{}{}",
        String::from_utf8_lossy(&b_arm.stdout),
        String::from_utf8_lossy(&b_arm.stderr)
    );
    let b_x64 = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "build",
            "--no-cache",
            "--target",
            "x86_64-linux",
            fl_path.to_str().unwrap(),
            "-o",
            x64_elf.to_str().unwrap(),
        ])
        .output()
        .expect("build x86-64");
    assert!(
        b_x64.status.success(),
        "x86-64 build failed:\n{}{}",
        String::from_utf8_lossy(&b_x64.stdout),
        String::from_utf8_lossy(&b_x64.stderr)
    );

    // Exact mathematical sums:
    // sum(1..=8 sq)=204, sum(1..=9 sq)=285, sum(1..=14 sq)=1015, sum(1..=15 sq)=1240,
    // sum(1..=16 sq)=1496, cb20=sum(1..=12 sq)+sum(1..=10 sq)=650+385=1035,
    // exp9=700 + 11 + 44 + 99 + 176 = 1030
    let expected = "\
204
285
285
285
1015
1240
1240
1496
1035
204
285
1015
1240
1496
1035
1030
";

    let arm_out = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        let run = Command::new(&arm_bin).output().expect("run ARM64");
        assert!(
            run.status.success(),
            "ARM64 run failed:\n{}",
            String::from_utf8_lossy(&run.stderr)
        );
        let s = String::from_utf8_lossy(&run.stdout).into_owned();
        assert_eq!(s, expected, "ARM64 wrong values!");
        Some(s)
    } else {
        None
    };

    let x64_out = run_x64_live_if_available(&x64_elf, "item1_fnptr");
    if let Some(x) = &x64_out {
        assert_eq!(x, expected, "x86-64 wrong values!");
    }
    if let (Some(a), Some(x)) = (&arm_out, &x64_out) {
        assert_eq!(a, x, "ARM64 vs x86-64 mismatch!");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Bidirectional C interop with a clang-built dylib on native host:
/// - Flint calls C functions with 9, 15, and 20 u64 parameters
/// - C dylib invokes Flint `extern "C" fn` and plain address-taken `fn` callbacks with 9, 15, and 20 u64 parameters
/// - C host calls Flint `@export` function with 9+ flattened GPR parameters (compiled via `--dylib`)
#[test]
fn item1_clang_dylib_bidirectional_9_15_20_u64_callbacks_and_exports() {
    if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return;
    }
    let dir = tmp_dir("item1_clang");
    let root = workspace_root();

    // 1. Build a C helper dylib that both exports 9/15/20-param functions AND calls back into Flint!
    let c_lib_src = r#"
#include <stdint.h>

typedef uint64_t (*cb9_t)(uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t);
typedef uint64_t (*cb15_t)(uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,
                           uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t);
typedef uint64_t (*cb20_t)(uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,
                           uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,
                           uint64_t,uint64_t,uint64_t,uint64_t);

uint64_t c_sum9(
    uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4,
    uint64_t a5, uint64_t a6, uint64_t a7, uint64_t a8
) {
    return a0*1 + a1*2 + a2*3 + a3*4 + a4*5 + a5*6 + a6*7 + a7*8 + a8*9;
}

uint64_t c_sum20(
    uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4,
    uint64_t a5, uint64_t a6, uint64_t a7, uint64_t a8, uint64_t a9,
    uint64_t a10, uint64_t a11, uint64_t a12, uint64_t a13, uint64_t a14,
    uint64_t a15, uint64_t a16, uint64_t a17, uint64_t a18, uint64_t a19
) {
    return a0*1 + a1*2 + a2*3 + a3*4 + a4*5 + a5*6 + a6*7 + a7*8 + a8*9 + a9*10
         + a10*11 + a11*12 + a12*13 + a13*14 + a14*15 + a15*16 + a16*17 + a17*18 + a18*19 + a19*20;
}

uint64_t c_invoke_cb9(cb9_t cb) {
    return cb(1, 2, 3, 4, 5, 6, 7, 8, 9);
}

uint64_t c_invoke_cb15(cb15_t cb) {
    return cb(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}

uint64_t c_invoke_cb20(cb20_t cb) {
    return cb(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20);
}
"#;
    let c_lib_path = dir.join("c_bridge.c");
    let dylib_path = dir.join("libc_bridge.dylib");
    std::fs::write(&c_lib_path, c_lib_src).unwrap();
    let cc = Command::new("clang")
        .args([
            "-O2",
            "-shared",
            "-fPIC",
            c_lib_path.to_str().unwrap(),
            "-o",
            dylib_path.to_str().unwrap(),
        ])
        .output()
        .expect("clang build dylib");
    assert!(
        cc.status.success(),
        "clang dylib build failed:\n{}",
        String::from_utf8_lossy(&cc.stderr)
    );

    let dylib_str = dylib_path.to_str().unwrap();
    let fl_src = format!(
        r#"
extern "C" fn flint_ext_cb9(
  a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64, a7: u64, a8: u64
) -> u64 {{
  a0*1 + a1*2 + a2*3 + a3*4 + a4*5 + a5*6 + a6*7 + a7*8 + a8*9
}}

fn flint_plain_cb15(
  a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64, a7: u64,
  a8: u64, a9: u64, a10: u64, a11: u64, a12: u64, a13: u64, a14: u64
) -> u64 {{
  a0*1 + a1*2 + a2*3 + a3*4 + a4*5 + a5*6 + a6*7 + a7*8 + a8*9 + a9*10 + a10*11 + a11*12 + a12*13 + a13*14 + a14*15
}}

extern "C" fn flint_ext_cb20(
  a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64, a7: u64, a8: u64, a9: u64,
  a10: u64, a11: u64, a12: u64, a13: u64, a14: u64, a15: u64, a16: u64, a17: u64, a18: u64, a19: u64
) -> u64 {{
  a0*1 + a1*2 + a2*3 + a3*4 + a4*5 + a5*6 + a6*7 + a7*8 + a8*9 + a9*10 + a10*11 + a11*12 + a12*13 + a13*14 + a14*15 + a15*16 + a16*17 + a17*18 + a18*19 + a19*20
}}

fn main() with {{ Fs, Ffi }} {{
  let h = Ffi.dlopen("{dylib_str}", 2)
  let p_sum9 = Ffi.dlsym(h, "c_sum9") as extern "C" fn(u64,u64,u64,u64,u64,u64,u64,u64,u64) -> u64
  let p_sum20 = Ffi.dlsym(h, "c_sum20") as extern "C" fn(u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64,u64) -> u64
  let p_cb9 = Ffi.dlsym(h, "c_invoke_cb9") as extern "C" fn(FnPtr) -> u64
  let p_cb15 = Ffi.dlsym(h, "c_invoke_cb15") as extern "C" fn(FnPtr) -> u64
  let p_cb20 = Ffi.dlsym(h, "c_invoke_cb20") as extern "C" fn(FnPtr) -> u64

  Fs.print_u64(p_sum9(1, 2, 3, 4, 5, 6, 7, 8, 9))
  Fs.print_u64(p_sum20(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20))
  Fs.print_u64(p_cb9(flint_ext_cb9 as FnPtr))
  Fs.print_u64(p_cb15(flint_plain_cb15 as FnPtr))
  Fs.print_u64(p_cb20(flint_ext_cb20 as FnPtr))
  let _ = Ffi.dlclose(h)
}}
"#
    );
    let fl_path = dir.join("flint_calls_c.fl");
    let fl_bin = dir.join("flint_calls_c");
    std::fs::write(&fl_path, fl_src).unwrap();
    let b = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "build",
            "--no-cache",
            fl_path.to_str().unwrap(),
            "-o",
            fl_bin.to_str().unwrap(),
        ])
        .output()
        .expect("build flint_calls_c");
    assert!(
        b.status.success(),
        "flint_calls_c build failed:\n{}{}",
        String::from_utf8_lossy(&b.stdout),
        String::from_utf8_lossy(&b.stderr)
    );
    let run = Command::new(&fl_bin).output().expect("run flint_calls_c");
    assert!(
        run.status.success(),
        "flint_calls_c failed:\n{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "285\n2870\n285\n1240\n2870\n",
        "Flint <-> C dylib 9/15/20 u64 mismatch!"
    );

    // 2. Also build a Flint dylib with `@export` 12-GPR function and call it directly from a clang-built C host!
    let exp_fl_src = r#"
@export
pub fn flint_exp_12(
  a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64,
  a6: u64, a7: u64, a8: u64, a9: u64, a10: u64, a11: u64
) -> u64 {
  a0*1 + a1*2 + a2*3 + a3*4 + a4*5 + a5*6 + a6*7 + a7*8 + a8*9 + a9*10 + a10*11 + a11*12
}
"#;
    let exp_fl_path = dir.join("flint_exp.fl");
    let exp_dylib = dir.join("libflint_exp.dylib");
    std::fs::write(&exp_fl_path, exp_fl_src).unwrap();
    let bd = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "build",
            "--no-cache",
            "--emit",
            "cdylib",
            exp_fl_path.to_str().unwrap(),
            "-o",
            exp_dylib.to_str().unwrap(),
        ])
        .output()
        .expect("build flint dylib");
    assert!(
        bd.status.success(),
        "flint dylib build failed:\n{}{}",
        String::from_utf8_lossy(&bd.stdout),
        String::from_utf8_lossy(&bd.stderr)
    );
    let c_host_src = format!(
        r#"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
typedef uint64_t (*exp12_t)(uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,
                            uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t);
int main(void) {{
    void *h = dlopen("{}", RTLD_NOW);
    if (!h) {{ fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 1; }}
    exp12_t f = (exp12_t)dlsym(h, "flint_exp_12");
    if (!f) {{ fprintf(stderr, "dlsym failed\n"); return 2; }}
    printf("%llu\n", (unsigned long long)f(1,2,3,4,5,6,7,8,9,10,11,12));
    dlclose(h);
    return 0;
}}
"#,
        exp_dylib.to_str().unwrap()
    );
    let c_host_path = dir.join("c_host.c");
    let c_host_bin = dir.join("c_host");
    std::fs::write(&c_host_path, c_host_src).unwrap();
    let cc2 = Command::new("clang")
        .args([
            "-O2",
            c_host_path.to_str().unwrap(),
            "-o",
            c_host_bin.to_str().unwrap(),
        ])
        .output()
        .expect("clang build c_host");
    assert!(cc2.status.success(), "c_host build failed");
    let run2 = Command::new(&c_host_bin).output().expect("run c_host");
    assert!(
        run2.status.success(),
        "c_host failed: {}",
        String::from_utf8_lossy(&run2.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run2.stdout), "650\n");

    let _ = std::fs::remove_dir_all(&dir);
}

/// Function pointers with 8, 9, 14, 15, 16, and 20 parameters mixing
/// u8, i8, u16, i16, u32, i32, u64, bool, f32, and f64 — comparing exact results
/// between ARM64 (packed Apple Darwin stack args) and x86-64 (8-byte Linux SysV slots).
#[test]
fn item2_mixed_sub8_fn_ptrs_8_9_14_15_16_20_arm64_and_x86_64() {
    let dir = tmp_dir("item2_mixed");
    let root = workspace_root();

    let fl_src = r#"
fn mix8(a0: u8, a1: bool, a2: u32, a3: f32, a4: u64, a5: f64, a6: u8, a7: u32) -> u64 {
  let b1: u64 = if a1 { 10 } else { 0 }
  (a0 as u64) + b1 + (a2 as u64) + (a3 as u64) + a4 + (a5 as u64) + (a6 as u64) + (a7 as u64)
}

fn mix9(
  a0: u32, a1: u32, a2: u32, a3: u32, a4: u32, a5: u32, a6: u32, a7: u32, a8: u32
) -> u64 {
  (a0 as u64)*1 + (a1 as u64)*2 + (a2 as u64)*3 + (a3 as u64)*4 + (a4 as u64)*5
    + (a5 as u64)*6 + (a6 as u64)*7 + (a7 as u64)*8 + (a8 as u64)*9
}

fn mix14_sub8(
  g0: u64, g1: u64, g2: u64, g3: u64, g4: u64, g5: u64, g6: u64, g7: u64,
  b8: u8, fl9: bool, h10: u16, w11: u32, sb12: i8, sw13: i32
) -> u64 {
  let bf: u64 = if fl9 { 100 } else { 0 }
  let s12: i64 = (sb12 as i64) + 50
  let s13: i64 = (sw13 as i64) + 500
  g0 + g1 + g2 + g3 + g4 + g5 + g6 + g7
    + (b8 as u64)*2 + bf + (h10 as u64)*3 + (w11 as u64)*4
    + (s12 as u64)*5 + (s13 as u64)*6
}

fn mix15_f32_and_u32(
  f0: f32, f1: f32, f2: f32, f3: f32, f4: f32, f5: f32, f6: f32, f7: f32,
  f8: f32, f9: f32, f10: f32,
  u0: u32, u1: u32, u2: u32, u3: u32
) -> u64 {
  let fs = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8*10.0 + f9*20.0 + f10*30.0
  (fs as u64) + (u0 as u64) + (u1 as u64)*2 + (u2 as u64)*3 + (u3 as u64)*4
}

fn mix16_interleaved(
  a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64, a7: u64,
  a8: u8, a9: u32, a10: u8, a11: bool, a12: u16, a13: u8, a14: u64, a15: u32
) -> u64 {
  let b11: u64 = if a11 { 77 } else { 0 }
  a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7
    + (a8 as u64)*11 + (a9 as u64)*13 + (a10 as u64)*17 + b11
    + (a12 as u64)*19 + (a13 as u64)*23 + a14*29 + (a15 as u64)*31
}

fn mix20_all_types(
  g0: u8, g1: u32, g2: u64, g3: bool, g4: u8, g5: u32, g6: u64, g7: u8,
  f0: f32, f1: f64, f2: f32, f3: f64, f4: f32, f5: f64, f6: f32, f7: f64,
  s0: u8, s1: f32, s2: bool, s3: u32
) -> u64 {
  let b3: u64 = if g3 { 5 } else { 0 }
  let b2: u64 = if s2 { 9 } else { 0 }
  let gs = (g0 as u64) + (g1 as u64) + g2 + b3 + (g4 as u64) + (g5 as u64) + g6 + (g7 as u64)
  let fs = (f0 as f64) + f1 + (f2 as f64) + f3 + (f4 as f64) + f5 + (f6 as f64) + f7 + (s1 as f64)*10.0
  gs + (fs as u64) + (s0 as u64)*100 + b2 + (s3 as u64)*1000
}

fn main() with { Fs, Ffi } {
  let p8: fn(u8, bool, u32, f32, u64, f64, u8, u32) -> u64 = mix8
  let p9: fn(u32, u32, u32, u32, u32, u32, u32, u32, u32) -> u64 = mix9
  let p14: fn(u64, u64, u64, u64, u64, u64, u64, u64, u8, bool, u16, u32, i8, i32) -> u64 = mix14_sub8
  let p15: fn(f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, u32, u32, u32, u32) -> u64 = mix15_f32_and_u32
  let p16: fn(u64, u64, u64, u64, u64, u64, u64, u64, u8, u32, u8, bool, u16, u8, u64, u32) -> u64 = mix16_interleaved
  let p20: fn(u8, u32, u64, bool, u8, u32, u64, u8, f32, f64, f32, f64, f32, f64, f32, f64, u8, f32, bool, u32) -> u64 = mix20_all_types

  // Indirect calls through function pointers
  Fs.print_u64(p8(3 as u8, true, 7 as u32, 2.0 as f32, 11, 5.0, 13 as u8, 17 as u32))
  Fs.print_u64(p9(1 as u32, 2 as u32, 3 as u32, 4 as u32, 5 as u32, 6 as u32, 7 as u32, 8 as u32, 9 as u32))
  Fs.print_u64(p14(1, 2, 3, 4, 5, 6, 7, 8, 9 as u8, true, 1000 as u16, 2000 as u32, (0 - 7) as i8, (0 - 123) as i32))
  Fs.print_u64(p15(1.0 as f32, 2.0 as f32, 3.0 as f32, 4.0 as f32, 5.0 as f32, 6.0 as f32, 7.0 as f32, 8.0 as f32, 9.0 as f32, 10.0 as f32, 11.0 as f32, 100 as u32, 200 as u32, 300 as u32, 400 as u32))
  Fs.print_u64(p16(1, 2, 3, 4, 5, 6, 7, 8, 3 as u8, 500 as u32, 7 as u8, true, 300 as u16, 11 as u8, 1000, 400 as u32))
  Fs.print_u64(p20(1 as u8, 2 as u32, 3, true, 4 as u8, 5 as u32, 6, 7 as u8, 1.0 as f32, 2.0, 3.0 as f32, 4.0, 5.0 as f32, 6.0, 7.0 as f32, 8.0, 9 as u8, 11.0 as f32, true, 13 as u32))

  // Matching direct calls (must agree 100%)
  Fs.print_u64(mix8(3 as u8, true, 7 as u32, 2.0 as f32, 11, 5.0, 13 as u8, 17 as u32))
  Fs.print_u64(mix9(1 as u32, 2 as u32, 3 as u32, 4 as u32, 5 as u32, 6 as u32, 7 as u32, 8 as u32, 9 as u32))
  Fs.print_u64(mix14_sub8(1, 2, 3, 4, 5, 6, 7, 8, 9 as u8, true, 1000 as u16, 2000 as u32, (0 - 7) as i8, (0 - 123) as i32))
  Fs.print_u64(mix15_f32_and_u32(1.0 as f32, 2.0 as f32, 3.0 as f32, 4.0 as f32, 5.0 as f32, 6.0 as f32, 7.0 as f32, 8.0 as f32, 9.0 as f32, 10.0 as f32, 11.0 as f32, 100 as u32, 200 as u32, 300 as u32, 400 as u32))
  Fs.print_u64(mix16_interleaved(1, 2, 3, 4, 5, 6, 7, 8, 3 as u8, 500 as u32, 7 as u8, true, 300 as u16, 11 as u8, 1000, 400 as u32))
  Fs.print_u64(mix20_all_types(1 as u8, 2 as u32, 3, true, 4 as u8, 5 as u32, 6, 7 as u8, 1.0 as f32, 2.0, 3.0 as f32, 4.0, 5.0 as f32, 6.0, 7.0 as f32, 8.0, 9 as u8, 11.0 as f32, true, 13 as u32))
}
"#;

    let fl_path = dir.join("mixed_sub8.fl");
    std::fs::write(&fl_path, fl_src).unwrap();
    let arm_bin = dir.join("mixed_arm64");
    let x64_elf = dir.join("mixed_x64.elf");

    let b_arm = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "build",
            "--no-cache",
            fl_path.to_str().unwrap(),
            "-o",
            arm_bin.to_str().unwrap(),
        ])
        .output()
        .expect("build ARM64");
    assert!(
        b_arm.status.success(),
        "ARM64 build failed:\n{}{}",
        String::from_utf8_lossy(&b_arm.stdout),
        String::from_utf8_lossy(&b_arm.stderr)
    );
    let b_x64 = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "build",
            "--no-cache",
            "--target",
            "x86_64-linux",
            fl_path.to_str().unwrap(),
            "-o",
            x64_elf.to_str().unwrap(),
        ])
        .output()
        .expect("build x86-64");
    assert!(
        b_x64.status.success(),
        "x86-64 build failed:\n{}{}",
        String::from_utf8_lossy(&b_x64.stdout),
        String::from_utf8_lossy(&b_x64.stderr)
    );

    // Exact expected sums:
    // mix8  = 3 + 10 + 7 + 2 + 11 + 5 + 13 + 17 = 68
    // mix9  = 285
    // mix14 = 36 + 18 + 100 + 3000 + 8000 + 43*5 + 377*6 = 11154 + 215 + 2262 = 13631
    // mix15 = (36 + 90 + 200 + 330) + (100 + 400 + 900 + 1600) = 656 + 3000 = 3656
    // mix16 = 36 + 33 + 6500 + 119 + 77 + 5700 + 253 + 29000 + 12400 = 54118
    // mix20 = (1+2+3+5+4+5+6+7) + (36+110) + 900 + 9 + 13000 = 33 + 146 + 900 + 9 + 13000 = 14088
    let expected = "\
68
285
13631
3656
54118
14088
68
285
13631
3656
54118
14088
";

    let arm_out = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        let run = Command::new(&arm_bin).output().expect("run ARM64");
        assert!(
            run.status.success(),
            "ARM64 run failed:\n{}",
            String::from_utf8_lossy(&run.stderr)
        );
        let s = String::from_utf8_lossy(&run.stdout).into_owned();
        assert_eq!(s, expected, "ARM64 mixed sub-8-byte wrong values!");
        Some(s)
    } else {
        None
    };

    let x64_out = run_x64_live_if_available(&x64_elf, "item2_mixed_sub8");
    if let Some(x) = &x64_out {
        assert_eq!(x, expected, "x86-64 mixed sub-8-byte wrong values!");
    }
    if let (Some(a), Some(x)) = (&arm_out, &x64_out) {
        assert_eq!(a, x, "ARM64 vs x86-64 mixed sub-8-byte mismatch!");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Apple ARM64 bidirectional clang-built C dylib interop for packed sub-8-byte stack args:
/// - 11 u32 parameters (Flint -> C direct & indirect, and C -> Flint callback)
/// - 11 f32 parameters (Flint -> C direct & indirect, and C -> Flint callback)
/// - Interleaved u8/bool/u16/i8/u32/i32/f32/u64 on stack (both directions)
/// - Small structs (S2, S12) and HFAs (HFA3f, HFA2d) spilled to stack between u8/f32 args (both directions)
/// - `@export` function with 11 u32 + 11 f32 parameters called from clang-built C host via `--emit cdylib`
#[test]
fn item2_apple_arm64_clang_dylib_packed_u32_f32_scalars_structs_hfa_both_directions() {
    if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return;
    }
    let dir = tmp_dir("item2_clang_packed");
    let root = workspace_root();

    let c_lib_src = r#"
#include <stdint.h>
#include <stdbool.h>

typedef struct { uint8_t a; uint8_t b; } S2;
typedef struct { uint32_t a; uint32_t b; uint32_t c; } S12;
typedef struct { float a; float b; float c; } HFA3f;
typedef struct { double a; double b; } HFA2d;

uint64_t c_u32_11(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t a4, uint32_t a5, uint32_t a6, uint32_t a7,
    uint32_t a8, uint32_t a9, uint32_t a10
) {
    return (uint64_t)a0*1 + (uint64_t)a1*2 + (uint64_t)a2*3 + (uint64_t)a3*4
         + (uint64_t)a4*5 + (uint64_t)a5*6 + (uint64_t)a6*7 + (uint64_t)a7*8
         + (uint64_t)a8*9 + (uint64_t)a9*10 + (uint64_t)a10*11;
}

uint64_t c_f32_11(
    float f0, float f1, float f2, float f3,
    float f4, float f5, float f6, float f7,
    float f8, float f9, float f10
) {
    float s = f0*1.0f + f1*2.0f + f2*3.0f + f3*4.0f
            + f4*5.0f + f5*6.0f + f6*7.0f + f7*8.0f
            + f8*9.0f + f9*10.0f + f10*11.0f;
    return (uint64_t)s;
}

uint64_t c_packed_mix(
    uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3,
    uint64_t g4, uint64_t g5, uint64_t g6, uint64_t g7,
    uint8_t b8, bool fl9, uint16_t h10, uint32_t w11,
    int8_t sb12, int32_t sw13, uint64_t x14
) {
    uint64_t bf = fl9 ? 100 : 0;
    int64_t s12 = (int64_t)sb12 + 50;
    int64_t s13 = (int64_t)sw13 + 500;
    return g0 + g1 + g2 + g3 + g4 + g5 + g6 + g7
         + (uint64_t)b8*2 + bf + (uint64_t)h10*3 + (uint64_t)w11*4
         + (uint64_t)s12*5 + (uint64_t)s13*6 + x14*7;
}

uint64_t c_u8_s2_s12_u8(
    uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3,
    uint64_t g4, uint64_t g5, uint64_t g6, uint64_t g7,
    uint8_t pre, S2 s2, S12 s12, uint8_t post
) {
    return g0 + g7 + (uint64_t)pre*10
         + (uint64_t)s2.a*100 + (uint64_t)s2.b*200
         + (uint64_t)s12.a*3 + (uint64_t)s12.b*5 + (uint64_t)s12.c*7
         + (uint64_t)post*1000;
}

uint64_t c_u8_hfa3f_f32_hfa2d_u8(
    uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3,
    uint64_t g4, uint64_t g5, uint64_t g6, uint64_t g7,
    float f0, float f1, float f2, float f3, float f4, float f5,
    uint8_t pre, HFA3f h3, float mid, HFA2d h2, uint8_t post
) {
    double sum = (double)(g0 + g7) + (double)(f0 + f5)
               + (double)pre*10.0
               + (double)h3.a*2.0 + (double)h3.b*3.0 + (double)h3.c*5.0
               + (double)mid*7.0
               + h2.a*11.0 + h2.b*13.0
               + (double)post*100.0;
    return (uint64_t)sum;
}

typedef uint64_t (*cb_u32_11_t)(uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t);
typedef uint64_t (*cb_f32_11_t)(float,float,float,float,float,float,float,float,float,float,float);
typedef uint64_t (*cb_mix_t)(uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint8_t,bool,uint16_t,uint32_t,int8_t,int32_t,uint64_t);
typedef uint64_t (*cb_s2_s12_t)(uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint8_t,S2,S12,uint8_t);
typedef uint64_t (*cb_hfa_t)(uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,float,float,float,float,float,float,uint8_t,HFA3f,float,HFA2d,uint8_t);

uint64_t c_call_u32_11(cb_u32_11_t f) { return f(1,2,3,4,5,6,7,8,9,10,11); }
uint64_t c_call_f32_11(cb_f32_11_t f) { return f(1.0f,2.0f,3.0f,4.0f,5.0f,6.0f,7.0f,8.0f,9.0f,10.0f,11.0f); }
uint64_t c_call_mix(cb_mix_t f) { return f(1,2,3,4,5,6,7,8, 9, true, 1000, 2000, -7, -123, 50); }
uint64_t c_call_s2_s12(cb_s2_s12_t f) {
    S2 s2 = { 3, 4 };
    S12 s12 = { 10, 20, 30 };
    return f(1,2,3,4,5,6,7,8, 5, s2, s12, 9);
}
uint64_t c_call_hfa(cb_hfa_t f) {
    HFA3f h3 = { 2.0f, 3.0f, 4.0f };
    HFA2d h2 = { 5.0, 6.0 };
    return f(1,2,3,4,5,6,7,8, 1.0f,2.0f,3.0f,4.0f,5.0f,6.0f, 7, h3, 8.0f, h2, 9);
}
"#;

    let c_lib_path = dir.join("c_packed.c");
    let dylib_path = dir.join("libc_packed.dylib");
    std::fs::write(&c_lib_path, c_lib_src).unwrap();
    let cc = Command::new("clang")
        .args([
            "-O2",
            "-shared",
            "-fPIC",
            c_lib_path.to_str().unwrap(),
            "-o",
            dylib_path.to_str().unwrap(),
        ])
        .output()
        .expect("clang build packed dylib");
    assert!(
        cc.status.success(),
        "clang packed dylib failed:\n{}",
        String::from_utf8_lossy(&cc.stderr)
    );

    let dylib_str = dylib_path.to_str().unwrap();
    let fl_src = format!(
        r#"
struct S2 {{ a: u8, b: u8 }}
struct S12 {{ a: u32, b: u32, c: u32 }}
struct HFA3f {{ a: f32, b: f32, c: f32 }}
struct HFA2d {{ a: f64, b: f64 }}

extern "C" fn fl_u32_11(
  a0: u32, a1: u32, a2: u32, a3: u32, a4: u32, a5: u32, a6: u32, a7: u32,
  a8: u32, a9: u32, a10: u32
) -> u64 {{
  (a0 as u64)*1 + (a1 as u64)*2 + (a2 as u64)*3 + (a3 as u64)*4
    + (a4 as u64)*5 + (a5 as u64)*6 + (a6 as u64)*7 + (a7 as u64)*8
    + (a8 as u64)*9 + (a9 as u64)*10 + (a10 as u64)*11
}}

extern "C" fn fl_f32_11(
  f0: f32, f1: f32, f2: f32, f3: f32, f4: f32, f5: f32, f6: f32, f7: f32,
  f8: f32, f9: f32, f10: f32
) -> u64 {{
  let s = f0*1.0 + f1*2.0 + f2*3.0 + f3*4.0 + f4*5.0 + f5*6.0 + f6*7.0 + f7*8.0
        + f8*9.0 + f9*10.0 + f10*11.0
  s as u64
}}

extern "C" fn fl_packed_mix(
  g0: u64, g1: u64, g2: u64, g3: u64, g4: u64, g5: u64, g6: u64, g7: u64,
  b8: u8, fl9: bool, h10: u16, w11: u32, sb12: i8, sw13: i32, x14: u64
) -> u64 {{
  let bf: u64 = if fl9 {{ 100 }} else {{ 0 }}
  let s12: i64 = (sb12 as i64) + 50
  let s13: i64 = (sw13 as i64) + 500
  g0 + g1 + g2 + g3 + g4 + g5 + g6 + g7
    + (b8 as u64)*2 + bf + (h10 as u64)*3 + (w11 as u64)*4
    + (s12 as u64)*5 + (s13 as u64)*6 + x14*7
}}

extern "C" fn fl_u8_s2_s12_u8(
  g0: u64, g1: u64, g2: u64, g3: u64, g4: u64, g5: u64, g6: u64, g7: u64,
  pre: u8, s2: S2, s12: S12, post: u8
) -> u64 {{
  g0 + g7 + (pre as u64)*10
    + (s2.a as u64)*100 + (s2.b as u64)*200
    + (s12.a as u64)*3 + (s12.b as u64)*5 + (s12.c as u64)*7
    + (post as u64)*1000
}}

extern "C" fn fl_u8_hfa3f_f32_hfa2d_u8(
  g0: u64, g1: u64, g2: u64, g3: u64, g4: u64, g5: u64, g6: u64, g7: u64,
  f0: f32, f1: f32, f2: f32, f3: f32, f4: f32, f5: f32,
  pre: u8, h3: HFA3f, mid: f32, h2: HFA2d, post: u8
) -> u64 {{
  let sum = ((g0 + g7) as f64) + ((f0 + f5) as f64)
          + ((pre as u64) as f64)*10.0
          + (h3.a as f64)*2.0 + (h3.b as f64)*3.0 + (h3.c as f64)*5.0
          + (mid as f64)*7.0
          + h2.a*11.0 + h2.b*13.0
          + ((post as u64) as f64)*100.0
  sum as u64
}}

fn main() with {{ Fs, Ffi }} {{
  let h = Ffi.dlopen("{dylib_str}", 2)
  let c_u32 = Ffi.dlsym(h, "c_u32_11") as extern "C" fn(u32,u32,u32,u32,u32,u32,u32,u32,u32,u32,u32) -> u64
  let c_f32 = Ffi.dlsym(h, "c_f32_11") as extern "C" fn(f32,f32,f32,f32,f32,f32,f32,f32,f32,f32,f32) -> u64
  let c_mix = Ffi.dlsym(h, "c_packed_mix") as extern "C" fn(u64,u64,u64,u64,u64,u64,u64,u64,u8,bool,u16,u32,i8,i32,u64) -> u64
  let c_st  = Ffi.dlsym(h, "c_u8_s2_s12_u8") as extern "C" fn(u64,u64,u64,u64,u64,u64,u64,u64,u8,S2,S12,u8) -> u64
  let c_hfa = Ffi.dlsym(h, "c_u8_hfa3f_f32_hfa2d_u8") as extern "C" fn(u64,u64,u64,u64,u64,u64,u64,u64,f32,f32,f32,f32,f32,f32,u8,HFA3f,f32,HFA2d,u8) -> u64

  let inv_u32 = Ffi.dlsym(h, "c_call_u32_11") as extern "C" fn(FnPtr) -> u64
  let inv_f32 = Ffi.dlsym(h, "c_call_f32_11") as extern "C" fn(FnPtr) -> u64
  let inv_mix = Ffi.dlsym(h, "c_call_mix") as extern "C" fn(FnPtr) -> u64
  let inv_st  = Ffi.dlsym(h, "c_call_s2_s12") as extern "C" fn(FnPtr) -> u64
  let inv_hfa = Ffi.dlsym(h, "c_call_hfa") as extern "C" fn(FnPtr) -> u64

  // Flint -> C (via CallIndirectC)
  Fs.print_u64(c_u32(1 as u32,2 as u32,3 as u32,4 as u32,5 as u32,6 as u32,7 as u32,8 as u32,9 as u32,10 as u32,11 as u32))
  Fs.print_u64(c_f32(1.0 as f32,2.0 as f32,3.0 as f32,4.0 as f32,5.0 as f32,6.0 as f32,7.0 as f32,8.0 as f32,9.0 as f32,10.0 as f32,11.0 as f32))
  Fs.print_u64(c_mix(1,2,3,4,5,6,7,8, 9 as u8, true, 1000 as u16, 2000 as u32, (0 - 7) as i8, (0 - 123) as i32, 50))
  Fs.print_u64(c_st(1,2,3,4,5,6,7,8, 5 as u8, S2 {{ a: 3 as u8, b: 4 as u8 }}, S12 {{ a: 10 as u32, b: 20 as u32, c: 30 as u32 }}, 9 as u8))
  Fs.print_u64(c_hfa(1,2,3,4,5,6,7,8, 1.0 as f32,2.0 as f32,3.0 as f32,4.0 as f32,5.0 as f32,6.0 as f32, 7 as u8, HFA3f {{ a: 2.0 as f32, b: 3.0 as f32, c: 4.0 as f32 }}, 8.0 as f32, HFA2d {{ a: 5.0, b: 6.0 }}, 9 as u8))

  // C -> Flint callback (via C-ABI prologue)
  Fs.print_u64(inv_u32(fl_u32_11 as FnPtr))
  Fs.print_u64(inv_f32(fl_f32_11 as FnPtr))
  Fs.print_u64(inv_mix(fl_packed_mix as FnPtr))
  Fs.print_u64(inv_st(fl_u8_s2_s12_u8 as FnPtr))
  Fs.print_u64(inv_hfa(fl_u8_hfa3f_f32_hfa2d_u8 as FnPtr))

  // Flint -> Flint direct CallC (must agree 100%)
  Fs.print_u64(fl_u32_11(1 as u32,2 as u32,3 as u32,4 as u32,5 as u32,6 as u32,7 as u32,8 as u32,9 as u32,10 as u32,11 as u32))
  Fs.print_u64(fl_f32_11(1.0 as f32,2.0 as f32,3.0 as f32,4.0 as f32,5.0 as f32,6.0 as f32,7.0 as f32,8.0 as f32,9.0 as f32,10.0 as f32,11.0 as f32))
  Fs.print_u64(fl_packed_mix(1,2,3,4,5,6,7,8, 9 as u8, true, 1000 as u16, 2000 as u32, (0 - 7) as i8, (0 - 123) as i32, 50))
  Fs.print_u64(fl_u8_s2_s12_u8(1,2,3,4,5,6,7,8, 5 as u8, S2 {{ a: 3 as u8, b: 4 as u8 }}, S12 {{ a: 10 as u32, b: 20 as u32, c: 30 as u32 }}, 9 as u8))
  Fs.print_u64(fl_u8_hfa3f_f32_hfa2d_u8(1,2,3,4,5,6,7,8, 1.0 as f32,2.0 as f32,3.0 as f32,4.0 as f32,5.0 as f32,6.0 as f32, 7 as u8, HFA3f {{ a: 2.0 as f32, b: 3.0 as f32, c: 4.0 as f32 }}, 8.0 as f32, HFA2d {{ a: 5.0, b: 6.0 }}, 9 as u8))
  let _ = Ffi.dlclose(h)
}}
"#
    );

    let fl_path = dir.join("packed_interop.fl");
    let fl_bin = dir.join("packed_interop");
    std::fs::write(&fl_path, fl_src).unwrap();
    let b = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "build",
            "--no-cache",
            fl_path.to_str().unwrap(),
            "-o",
            fl_bin.to_str().unwrap(),
        ])
        .output()
        .expect("build packed_interop");
    assert!(
        b.status.success(),
        "packed_interop build failed:\n{}{}",
        String::from_utf8_lossy(&b.stdout),
        String::from_utf8_lossy(&b.stderr)
    );
    let run = Command::new(&fl_bin).output().expect("run packed_interop");
    assert!(
        run.status.success(),
        "packed_interop failed:\n{}",
        String::from_utf8_lossy(&run.stderr)
    );

    // Exact expected values:
    // u32_11 = sum(1..=11 sq) = 506
    // f32_11 = 506
    // mix    = 13631 + 50*7 = 13981
    // st     = 9 + 50 + 300 + 800 + 30 + 100 + 210 + 9000 = 10499
    // hfa    = 9 + 7 + 70 + (4 + 9 + 20) + 56 + (55 + 78) + 900 = 1208
    let expected = "\
506
506
13981
10499
1208
506
506
13981
10499
1208
506
506
13981
10499
1208
";
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        expected,
        "Apple ARM64 packed C dylib bidirectional mismatch!"
    );

    // Also test direct `extern "C" fn` imports (CallC) linked against the clang-built dylib via `@link`?
    // And test `@export` with 11 u32 + 11 f32 params built via `--emit cdylib` called from clang C host!
    let exp_fl_src = r#"
@export
pub fn exp_u32_11(
  a0: u32, a1: u32, a2: u32, a3: u32, a4: u32, a5: u32, a6: u32, a7: u32,
  a8: u32, a9: u32, a10: u32
) -> u64 {
  (a0 as u64)*1 + (a1 as u64)*2 + (a2 as u64)*3 + (a3 as u64)*4
    + (a4 as u64)*5 + (a5 as u64)*6 + (a6 as u64)*7 + (a7 as u64)*8
    + (a8 as u64)*9 + (a9 as u64)*10 + (a10 as u64)*11
}

@export
pub fn exp_f32_11(
  f0: f32, f1: f32, f2: f32, f3: f32, f4: f32, f5: f32, f6: f32, f7: f32,
  f8: f32, f9: f32, f10: f32
) -> u64 {
  let s = f0*1.0 + f1*2.0 + f2*3.0 + f3*4.0 + f4*5.0 + f5*6.0 + f6*7.0 + f7*8.0
        + f8*9.0 + f9*10.0 + f10*11.0
  s as u64
}
"#;
    let exp_fl_path = dir.join("exp_packed.fl");
    let exp_dylib = dir.join("libexp_packed.dylib");
    std::fs::write(&exp_fl_path, exp_fl_src).unwrap();
    let bd = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "build",
            "--no-cache",
            "--emit",
            "cdylib",
            exp_fl_path.to_str().unwrap(),
            "-o",
            exp_dylib.to_str().unwrap(),
        ])
        .output()
        .expect("build exp_packed dylib");
    assert!(
        bd.status.success(),
        "exp_packed dylib build failed:\n{}{}",
        String::from_utf8_lossy(&bd.stdout),
        String::from_utf8_lossy(&bd.stderr)
    );
    let c_host_src = format!(
        r#"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
typedef uint64_t (*u32_11_t)(uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t);
typedef uint64_t (*f32_11_t)(float,float,float,float,float,float,float,float,float,float,float);
int main(void) {{
    void *h = dlopen("{}", RTLD_NOW);
    if (!h) {{ fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 1; }}
    u32_11_t fu = (u32_11_t)dlsym(h, "exp_u32_11");
    f32_11_t ff = (f32_11_t)dlsym(h, "exp_f32_11");
    if (!fu || !ff) {{ fprintf(stderr, "dlsym failed\n"); return 2; }}
    printf("%llu\n%llu\n",
        (unsigned long long)fu(1,2,3,4,5,6,7,8,9,10,11),
        (unsigned long long)ff(1.0f,2.0f,3.0f,4.0f,5.0f,6.0f,7.0f,8.0f,9.0f,10.0f,11.0f));
    dlclose(h);
    return 0;
}}
"#,
        exp_dylib.to_str().unwrap()
    );
    let c_host_path = dir.join("c_host_packed.c");
    let c_host_bin = dir.join("c_host_packed");
    std::fs::write(&c_host_path, c_host_src).unwrap();
    let cc2 = Command::new("clang")
        .args([
            "-O2",
            c_host_path.to_str().unwrap(),
            "-o",
            c_host_bin.to_str().unwrap(),
        ])
        .output()
        .expect("clang build c_host_packed");
    assert!(cc2.status.success(), "c_host_packed build failed");
    let run2 = Command::new(&c_host_bin).output().expect("run c_host_packed");
    assert!(
        run2.status.success(),
        "c_host_packed failed: {}",
        String::from_utf8_lossy(&run2.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run2.stdout), "506\n506\n");

    let _ = std::fs::remove_dir_all(&dir);
}
