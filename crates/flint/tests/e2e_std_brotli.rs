#![forbid(unsafe_code)]
//! End-to-end verification suite for `std/compress/brotli.fl` (RFC 7932 Decode + Encode)
//! and ergonomics across `std/compress/{lz4,deflate,zip}.fl`:
//!   1. `std/compress/brotli_tests.fl` live on ARM64, WASM32 (Node.js), and live the x86-64 host x86-64.
//!   2. `flint explain --assumptions std/compress/brotli.fl` asserts 0 `Unsafe`, 0 `@trusted`.
//!   3. Cross-validation of `brotli_compress` & `brotli_decompress` against system `brotli`
//!      (`libbrotlidec`/`libbrotlienc`) on synthetic inputs and all 11 Canterbury corpus files.
//!   4. `Result`/`Option` wrappers for `lz4.fl`, `deflate.fl`, and `zip.fl` on all 3 targets.

mod common;
use common::X86_HOST;
use flint_arm64::compile_ssa_arm64;
use flint_check::check_for_target;
use flint_core::{SimdWidth, TargetConfig};
use flint_ir::lower_to_ssa_with_tests_for_target;
use flint_syntax::{load_program, Program};
use flint_wasm::compile_wasm;
use flint_x86_64::compile_ssa_x86_64;
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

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

fn hub_reachable() -> bool {
    static REACHABLE: OnceLock<bool> = OnceLock::new();
    *REACHABLE.get_or_init(|| {
        Command::new("ssh")
            .args(["-o", "ConnectTimeout=2", "-o", "BatchMode=yes", X86_HOST, "true"])
            .output()
            .is_ok_and(|o| o.status.success())
    })
}

fn find_brotli_cli() -> Option<PathBuf> {
    for candidate in ["/opt/homebrew/bin/brotli", "/usr/local/bin/brotli", "/usr/bin/brotli"] {
        let p = PathBuf::from(candidate);
        if p.exists() {
            return Some(p);
        }
    }
    Command::new("which")
        .arg("brotli")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| PathBuf::from(String::from_utf8_lossy(&o.stdout).trim()))
}

fn run_program_all_backends(tag: &str, prog: &Program) {
    // 1. ARM64 live execution + zero-Unsafe verification
    let arm_t = TargetConfig::arm64();
    let checked_arm = check_for_target(prog, arm_t)
        .unwrap_or_else(|ds| panic!("[{tag}] arm64 check failed: {ds:?}"));
    assert_eq!(
        checked_arm.unsafe_blocks, 0,
        "[{tag}] expected 0 Unsafe blocks"
    );
    let ssa_arm = lower_to_ssa_with_tests_for_target(prog, &checked_arm, 1, arm_t)
        .unwrap_or_else(|e| panic!("[{tag}] arm64 SSA lower failed: {e}"));
    assert!(
        !ssa_arm.test_names.is_empty(),
        "[{tag}] expected at least one `test` block"
    );
    let art_arm = compile_ssa_arm64(&ssa_arm, tag)
        .unwrap_or_else(|e| panic!("[{tag}] arm64 codegen failed: {e}"));
    let arm_bin = std::env::temp_dir().join(format!("flint_br_{tag}_arm64_{}", std::process::id()));
    std::fs::write(&arm_bin, &art_arm.binary).expect("write arm64 bin");
    std::fs::set_permissions(&arm_bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    let arm_out = Command::new(&arm_bin).output().expect("execute arm64 bin");
    let _ = std::fs::remove_file(&arm_bin);
    assert!(
        arm_out.status.success(),
        "[{tag}] ARM64 live test failed (exit {:?}): {}",
        arm_out.status.code(),
        String::from_utf8_lossy(&arm_out.stderr)
    );

    // 2. WASM32 live execution via Node.js
    let wasm_t = TargetConfig::wasm32();
    let checked_wasm = check_for_target(prog, wasm_t)
        .unwrap_or_else(|ds| panic!("[{tag}] wasm32 check failed: {ds:?}"));
    let ssa_wasm = lower_to_ssa_with_tests_for_target(prog, &checked_wasm, 1, wasm_t)
        .unwrap_or_else(|e| panic!("[{tag}] wasm32 SSA lower failed: {e}"));
    let art_wasm = compile_wasm(&ssa_wasm)
        .unwrap_or_else(|e| panic!("[{tag}] wasm32 codegen failed: {e}"));
    let wasm_p = std::env::temp_dir().join(format!("flint_br_{tag}_{}.wasm", std::process::id()));
    let js_p = std::env::temp_dir().join(format!("flint_br_{tag}_{}.mjs", std::process::id()));
    std::fs::write(&wasm_p, &art_wasm.wasm).expect("write wasm");
    let js = format!(
        "import fs from 'node:fs';\nconst {{ instance }} = await WebAssembly.instantiate(fs.readFileSync({:?}));\nconst n = instance.exports.main();\nif (n !== {}n) {{ throw new Error('expected {} tests, got ' + n); }}\n",
        wasm_p.to_str().unwrap(),
        ssa_wasm.test_names.len(),
        ssa_wasm.test_names.len(),
    );
    std::fs::write(&js_p, js).expect("write mjs");
    let node_out = Command::new("node").arg(&js_p).output().expect("run node");
    let _ = std::fs::remove_file(&wasm_p);
    let _ = std::fs::remove_file(&js_p);
    assert!(
        node_out.status.success(),
        "[{tag}] WASM32 live test failed: {}",
        String::from_utf8_lossy(&node_out.stderr)
    );

    // 3. x86-64 Linux ELF64 build + live execution on the x86-64 host when reachable
    let x64_t = TargetConfig::x86_64(SimdWidth::W128);
    let checked_x64 = check_for_target(prog, x64_t)
        .unwrap_or_else(|ds| panic!("[{tag}] x86_64 check failed: {ds:?}"));
    let ssa_x64 = lower_to_ssa_with_tests_for_target(prog, &checked_x64, 1, x64_t)
        .unwrap_or_else(|e| panic!("[{tag}] x86_64 SSA lower failed: {e}"));
    let art_x64 = compile_ssa_x86_64(&ssa_x64)
        .unwrap_or_else(|e| panic!("[{tag}] x86_64 codegen failed: {e}"));
    assert_eq!(&art_x64.binary[0..4], b"\x7FELF", "[{tag}] invalid ELF magic");
    assert_eq!(art_x64.binary[4], 2, "[{tag}] expected ELF64");
    assert_eq!(
        u16::from_le_bytes([art_x64.binary[18], art_x64.binary[19]]),
        62,
        "[{tag}] expected EM_X86_64"
    );
    assert!(art_x64.code_bytes > 0, "[{tag}] x86_64 code empty");

    if hub_reachable() {
        let remote = format!("/tmp/flint_br_{tag}_{}", std::process::id());
        let local_elf = std::env::temp_dir().join(format!("flint_br_{tag}_x64_{}.elf", std::process::id()));
        std::fs::write(&local_elf, &art_x64.binary).expect("write x64 elf");
        let scp_ok = Command::new("scp")
            .args([
                "-q",
                "-o",
                "BatchMode=yes",
                local_elf.to_str().unwrap(),
                &format!("{X86_HOST}:{remote}"),
            ])
            .status()
            .is_ok_and(|s| s.success());
        let _ = std::fs::remove_file(&local_elf);
        assert!(scp_ok, "[{tag}] scp x86_64 ELF to the x86-64 host failed");
        let run_out = Command::new("ssh")
            .args([
                "-o",
                "BatchMode=yes",
                X86_HOST,
                &format!("chmod +x {remote} && {remote}; rc=$?; rm -f {remote}; exit $rc"),
            ])
            .output()
            .expect("run x86_64 ELF on the x86-64 host");
        assert!(
            run_out.status.success(),
            "[{tag}] x86-64 live execution on the x86-64 host failed (exit {:?}): {}",
            run_out.status.code(),
            String::from_utf8_lossy(&run_out.stderr)
        );
    }
}

fn decode_u64_dump(stdout: &str) -> Vec<u8> {
    let mut vals = stdout
        .split_whitespace()
        .map(|s| s.parse::<u64>().expect("parse u64 line"));
    let byte_len = vals.next().expect("byte length header") as usize;
    let mut out = Vec::with_capacity(byte_len + 8);
    for w in vals {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out.truncate(byte_len);
    out
}

fn run_brotli_cli(brotli_cli: &Path, args: &[&str], input: &[u8]) -> Vec<u8> {
    let mut child = Command::new(brotli_cli)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn brotli cli");
    child
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(input)
        .expect("write stdin");
    let out = child.wait_with_output().expect("wait brotli");
    assert!(
        out.status.success(),
        "brotli {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

#[test]
fn std_brotli_tests_and_assumptions_arm64_wasm32_hub_x86_64() {
    let root = repo_root();
    let brotli_fl = root.join("std/compress/brotli.fl");
    let tests_fl = root.join("std/compress/brotli_tests.fl");

    // Verify `flint explain --assumptions std/compress/brotli.fl` reports 0 Unsafe and 0 @trusted
    let exp = Command::new(flint_bin())
        .current_dir(&root)
        .args(["explain", "--assumptions", brotli_fl.to_str().unwrap()])
        .output()
        .expect("run flint explain --assumptions");
    assert!(
        exp.status.success(),
        "explain --assumptions failed: {}",
        String::from_utf8_lossy(&exp.stderr)
    );
    let exp_txt = String::from_utf8_lossy(&exp.stdout);
    assert!(
        exp_txt.contains("`provide { Unsafe }` blocks:   0"),
        "expected 0 Unsafe blocks:\n{exp_txt}"
    );
    assert!(
        exp_txt.contains("`@trusted` functions:          0"),
        "expected 0 @trusted functions:\n{exp_txt}"
    );

    let prog = load_program(&tests_fl, Some(&root.join("std"))).expect("load brotli_tests.fl");
    run_program_all_backends("std_brotli_tests", &prog);
}

#[test]
fn std_brotli_cross_validate_with_system_brotli_canterbury() {
    let Some(brotli_cli) = find_brotli_cli() else {
        return;
    };

    let root = repo_root();
    let driver_src = r#"
use "std/compress/brotli.fl"

fn dump_u64_words(xs: Slice<u8>) with { Fs } {
  Fs.print_u64(xs.len as u64)
  let mut i: usize = 0
  while i + 8 <= xs.len {
    Fs.print_u64(xs.load_u64_le(i))
    i = i + 8
  }
  if i < xs.len {
    let mut tail: u64 = 0
    let mut sh: u64 = 0
    while i < xs.len {
      tail = tail | ((xs[i] as u64) << sh)
      sh = sh + 8
      i = i + 1
    }
    Fs.print_u64(tail)
  }
}

fn main() with { Alloc, Fs, Env } {
  let path = Args.file_path()
  let mode = Args.threads()
  let src = Fs.mmap(path)
  if mode == 1 {
    let r = brotli_compress(src)
    match r {
      Ok(cb) => {
        defer { cb.free() }
        dump_u64_words(cb.as_slice())
      }
      Err(_) => {
        Fs.print_u64(0)
      }
    }
  } else {
    let r = brotli_decompress(src)
    match r {
      Ok(db) => {
        defer { db.free() }
        dump_u64_words(db.as_slice())
      }
      Err(_) => {
        Fs.print_u64(0)
      }
    }
  }
}
"#;

    let tmp_dir = std::env::temp_dir().join(format!("flint_br_xval_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).expect("mkdir");
    let driver_fl = root.join(format!("target/_br_xval_{}.fl", std::process::id()));
    let _ = std::fs::create_dir_all(root.join("target"));
    let driver_bin = tmp_dir.join("br_xval");
    std::fs::write(&driver_fl, driver_src).expect("write driver");

    let build = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "build",
            driver_fl.to_str().unwrap(),
            "-o",
            driver_bin.to_str().unwrap(),
        ])
        .output()
        .expect("build br_xval");
    let _ = std::fs::remove_file(&driver_fl);
    assert!(
        build.status.success(),
        "build br_xval failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );

    // Build test list: always include synthetic payloads + all 11 Canterbury files when present
    let mut payloads: Vec<(String, PathBuf)> = Vec::new();
    let synth_path = tmp_dir.join("synth.txt");
    let mut synth = Vec::new();
    for i in 0..500u32 {
        synth.extend_from_slice(
            format!("Row {i:04}: RFC 7932 Brotli pure Flint verified compression roundtrip!\n").as_bytes(),
        );
    }
    std::fs::write(&synth_path, &synth).expect("write synth");
    payloads.push(("synth.txt".to_string(), synth_path));

    let canterbury_dir = Path::new("/tmp/std_corpora/canterbury");
    let canterbury_files = [
        "alice29.txt",
        "asyoulik.txt",
        "cp.html",
        "fields.c",
        "grammar.lsp",
        "kennedy.xls",
        "lcet10.txt",
        "plrabn12.txt",
        "ptt5",
        "sum",
        "xargs.1",
    ];
    let have_canterbury = canterbury_dir.join("alice29.txt").exists();
    if have_canterbury {
        for f in canterbury_files {
            payloads.push((f.to_string(), canterbury_dir.join(f)));
        }
    }

    let mut cant_raw_total: usize = 0;
    let mut cant_comp_total: usize = 0;

    for (name, path) in &payloads {
        let raw = std::fs::read(path).expect("read payload");

        // 1. Compress with Flint `brotli_compress`
        let enc_out = Command::new(&driver_bin)
            .args([path.to_str().unwrap(), "1"])
            .output()
            .expect("run flint brotli_compress");
        assert!(enc_out.status.success(), "flint encode failed on {name}");
        let flint_br = decode_u64_dump(&String::from_utf8_lossy(&enc_out.stdout));
        assert!(
            flint_br.len() < raw.len(),
            "expected real compression on {name}: {} >= {}",
            flint_br.len(),
            raw.len()
        );

        // 2. Decompress Flint output with system `brotli -d` (libbrotlidec) -> 100% bit-exact!
        let dec_sys = run_brotli_cli(&brotli_cli, &["-d"], &flint_br);
        assert_eq!(
            dec_sys, raw,
            "system brotli -d mismatch on Flint-compressed {name}"
        );

        // 3. Decompress Flint output with Flint `brotli_decompress` -> 100% bit-exact!
        let br_path = tmp_dir.join(format!("{name}.flint.br"));
        std::fs::write(&br_path, &flint_br).expect("write flint br");
        let dec_out = Command::new(&driver_bin)
            .args([br_path.to_str().unwrap(), "2"])
            .output()
            .expect("run flint brotli_decompress");
        assert!(dec_out.status.success(), "flint decode failed on {name}");
        let dec_flint = decode_u64_dump(&String::from_utf8_lossy(&dec_out.stdout));
        assert_eq!(dec_flint, raw, "self round-trip mismatch on {name}");

        // 4. Compress with system `brotli -q 6` and decode with Flint `brotli_decompress`!
        let sys_br = run_brotli_cli(&brotli_cli, &["-q", "6"], &raw);
        let sys_br_path = tmp_dir.join(format!("{name}.sys.br"));
        std::fs::write(&sys_br_path, &sys_br).expect("write sys br");
        let dec_sys_out = Command::new(&driver_bin)
            .args([sys_br_path.to_str().unwrap(), "2"])
            .output()
            .expect("run flint decode on sys br");
        assert!(dec_sys_out.status.success(), "flint decode sys br failed on {name}");
        let dec_from_sys = decode_u64_dump(&String::from_utf8_lossy(&dec_sys_out.stdout));
        assert_eq!(
            dec_from_sys, raw,
            "flint brotli_decompress mismatch on system brotli -q 6 stream for {name}"
        );

        if have_canterbury && name != "synth.txt" {
            cant_raw_total += raw.len();
            cant_comp_total += flint_br.len();
        }
    }

    if have_canterbury {
        assert!(
            cant_comp_total * 4 < cant_raw_total,
            "expected > 4.0x aggregate Canterbury compression, got {cant_comp_total} / {cant_raw_total}"
        );
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn std_compress_wave1b_result_wrappers_arm64_wasm32_hub_x86_64() {
    let root = repo_root();
    let test_src = r#"
use "std/bytes.fl"
use "std/compress/lz4.fl"
use "std/compress/deflate.fl"
use "std/compress/zip.fl"

test "lz4, deflate, zlib, gzip, and zip Result/Option wrappers" {
  provide { Alloc } {
    let mut payload = BufU8::with_cap(4096)
    defer { payload.free() }
    for i in 0..80 {
      payload.extend_slice("Flint Result<Buf<u8>, u32> compression ergonomics test! ")
      payload.push(b'0' + (i % 10) as u8)
      payload.push(b'\n')
    }
    let raw = payload.as_slice()

    // 1. LZ4 block & frame Result wrappers + error rejection
    match lz4_compress_block_result(raw) {
      Ok(cb) => {
        defer { cb.free() }
        check cb.len < raw.len
        match lz4_decompress_block_result(cb.as_slice(), raw.len + 64) {
          Ok(db) => {
            defer { db.free() }
            check slice_eq(db.as_slice(), raw)
          }
          Err(_) => { check false }
        }
      }
      Err(_) => { check false }
    }
    match lz4_compress_frame_result(raw) {
      Ok(fb) => {
        defer { fb.free() }
        check fb.len < raw.len
        match lz4_decompress_frame_result(fb.as_slice()) {
          Ok(db) => {
            defer { db.free() }
            check slice_eq(db.as_slice(), raw)
          }
          Err(_) => { check false }
        }
      }
      Err(_) => { check false }
    }
    let bad_lz4 = lz4_decompress_frame_result("not-an-lz4-frame")
    check bad_lz4.is_err()
    match bad_lz4 {
      Ok(b) => { b.free(); check false }
      Err(e) => { check e == LZ4_ERR_BAD_MAGIC }
    }

    // 2. Raw DEFLATE, Zlib, and Gzip Result wrappers + error rejection
    match deflate_compress_result(raw, 6) {
      Ok(cb) => {
        defer { cb.free() }
        check cb.len < raw.len
        match deflate_decompress_result(cb.as_slice()) {
          Ok(db) => {
            defer { db.free() }
            check slice_eq(db.as_slice(), raw)
          }
          Err(_) => { check false }
        }
      }
      Err(_) => { check false }
    }
    match zlib_compress_result(raw, 6) {
      Ok(cb) => {
        defer { cb.free() }
        check cb.len < raw.len
        match zlib_decompress_result(cb.as_slice()) {
          Ok(db) => {
            defer { db.free() }
            check slice_eq(db.as_slice(), raw)
          }
          Err(_) => { check false }
        }
      }
      Err(_) => { check false }
    }
    match gzip_compress_result(raw, 6) {
      Ok(cb) => {
        defer { cb.free() }
        check cb.len < raw.len
        match gzip_decompress_result(cb.as_slice()) {
          Ok(db) => {
            defer { db.free() }
            check slice_eq(db.as_slice(), raw)
          }
          Err(_) => { check false }
        }
      }
      Err(_) => { check false }
    }
    let bad_gz = gzip_decompress_result("not a valid gzip archive at all!")
    check bad_gz.is_err()
    match bad_gz {
      Ok(b) => { b.free(); check false }
      Err(e) => { check e == DEFLATE_ERR_BAD_HEADER() }
    }

    // 3. ZIP Result/Option wrappers
    let mut zw = zip_writer_new(6)
    defer { zip_writer_free(move zw) }
    check zip_writer_add(inout zw, "doc.txt", raw)
    check zip_writer_add_stored(inout zw, "tiny.bin", "abc")
    check zip_writer_finish(inout zw)
    let zsl = zip_writer_as_slice(zw)

    match zip_open_result(zsl) {
      Ok(za) => {
        defer { zip_archive_free(move za) }
        check zip_find_option(za, zsl, "missing.txt").is_none()
        match zip_find_option(za, zsl, "doc.txt") {
          Some(idx) => {
            let e = zip_entry_at(za, idx)
            match zip_extract_result(zsl, e) {
              Ok(ex) => {
                defer { ex.free() }
                check slice_eq(ex.as_slice(), raw)
              }
              Err(_) => { check false }
            }
          }
          None => { check false }
        }
      }
      Err(_) => { check false }
    }
    let bad_zip = zip_open_result("not-a-zip-archive-at-all")
    check bad_zip.is_err()
    match bad_zip {
      Ok(za) => { zip_archive_free(move za); check false }
      Err(e) => { check e == ZIP_ERR_NOT_ZIP() }
    }
  }
}
"#;
    let tmp_fl = root.join(format!("target/_w1b_compress_test_{}.fl", std::process::id()));
    let _ = std::fs::create_dir_all(root.join("target"));
    std::fs::write(&tmp_fl, test_src).expect("write tmp test");
    let prog = load_program(&tmp_fl, Some(&root.join("std"))).expect("load compress test");
    let _ = std::fs::remove_file(&tmp_fl);
    run_program_all_backends("std_compress_wave1b_wrappers", &prog);
}
