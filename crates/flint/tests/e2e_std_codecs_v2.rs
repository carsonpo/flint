//! End-to-end verification suite for Stdlib Codecs (v2):
//! - `std/image/png.fl` (`u8x16::swizzle`/`alignr`/`avg` SIMD unfilter & encoder, `Result`/`defer`)
//! - `std/image/jpeg.fl` (`i16x8` SIMD AAN IDCT decoder + Baseline SOF0 `i16x8` FDCT encoder)
//! - `std/compress/zstd.fl` (RFC 8878 decoder + LZ77/FSE/RLE/XXH64 encoder)
//!
//! Verifies:
//! 1. `0` `Unsafe` blocks and `0` `@trusted` functions on all codec modules.
//! 2. All codec test suites pass live on ARM64, WASM32 (Node), and x86-64 (live on the x86-64 host if reachable).
//! 3. Zero symbol collisions when importing `png.fl`, `jpeg.fl`, and `zstd.fl` together.
//! 4. Real-world external interop against system `zstd -d` and `djpeg` (`libjpeg-turbo`) when installed.

mod common;
use common::X86_HOST;
use flint_arm64::compile_ssa_arm64;
use flint_check::check_for_target;
use flint_core::{SimdWidth, TargetConfig};
use flint_ir::{lower_to_ssa_for_target, lower_to_ssa_with_tests_for_target};
use flint_syntax::load_program_with_options;
use flint_wasm::{compile_wasm_with_options, WasmOptOptions};
use flint_x86_64::compile_ssa_x86_64;
use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

fn flint_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_flint"))
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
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
    let local_p = std::env::temp_dir().join(format!("flint_1c6_{tag}_{pid}.elf"));
    let remote_p = format!("/tmp/flint_1c6_{tag}_{pid}.elf");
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

fn run_fl_test_file_all_backends(tag: &str, rel_path: &str) -> String {
    let root = repo_root();
    let fl_path = root.join(rel_path);
    let pid = std::process::id();

    // 1. ARM64 live execution + otool disassembly
    let arm_t = TargetConfig::arm64();
    let (prog_arm, _, _) = load_program_with_options(&fl_path, None, arm_t, &[])
        .unwrap_or_else(|d| panic!("[{tag}] arm64 load failed: {d:?}"));
    let checked_arm = check_for_target(&prog_arm, arm_t)
        .unwrap_or_else(|ds| panic!("[{tag}] arm64 check failed: {ds:?}"));
    let ssa_arm = lower_to_ssa_with_tests_for_target(&prog_arm, &checked_arm, 1, arm_t)
        .unwrap_or_else(|e| panic!("[{tag}] arm64 SSA lower failed: {e}"));
    assert!(!ssa_arm.test_names.is_empty(), "[{tag}] expected tests");
    let art_arm = compile_ssa_arm64(&ssa_arm, tag)
        .unwrap_or_else(|e| panic!("[{tag}] arm64 codegen failed: {e}"));
    let arm_bin = std::env::temp_dir().join(format!("flint_1c6_{tag}_arm64_{pid}"));
    std::fs::write(&arm_bin, &art_arm.binary).expect("write arm64 bin");
    std::fs::set_permissions(&arm_bin, std::fs::Permissions::from_mode(0o755)).unwrap();

    let arm_out = Command::new(&arm_bin).output().expect("execute arm64 bin");
    let otool_out = Command::new("/usr/bin/otool")
        .args(["-tV", arm_bin.to_str().unwrap()])
        .output()
        .expect("run /usr/bin/otool");
    let _ = std::fs::remove_file(&arm_bin);
    assert!(
        arm_out.status.success(),
        "[{tag}] ARM64 live test failed (exit {:?}): {}",
        arm_out.status.code(),
        String::from_utf8_lossy(&arm_out.stderr)
    );
    let arm64_otool = String::from_utf8_lossy(&otool_out.stdout).into_owned();

    // 2. WASM32 live execution via Node
    let wasm_t = TargetConfig::wasm32();
    let (prog_wasm, _, _) = load_program_with_options(&fl_path, None, wasm_t, &[])
        .unwrap_or_else(|d| panic!("[{tag}] wasm32 load failed: {d:?}"));
    let checked_wasm = check_for_target(&prog_wasm, wasm_t)
        .unwrap_or_else(|ds| panic!("[{tag}] wasm32 check failed: {ds:?}"));
    let ssa_wasm = lower_to_ssa_with_tests_for_target(&prog_wasm, &checked_wasm, 1, wasm_t)
        .unwrap_or_else(|e| panic!("[{tag}] wasm32 SSA lower failed: {e}"));
    let art_wasm = compile_wasm_with_options(
        &ssa_wasm,
        &BTreeMap::new(),
        WasmOptOptions {
            opt_size: false,
            strip_unused_runtime: false,
            ..Default::default()
        },
    )
    .unwrap_or_else(|e| panic!("[{tag}] wasm32 codegen failed: {e}"));
    let wasm_p = std::env::temp_dir().join(format!("flint_1c6_{tag}_{pid}.wasm"));
    let js_p = std::env::temp_dir().join(format!("flint_1c6_{tag}_{pid}.mjs"));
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

    // 3. Linux x86-64 ELF64 codegen + live execution on the x86-64 host when reachable
    let x64_t = TargetConfig::x86_64(SimdWidth::W128);
    let (prog_x64, _, _) = load_program_with_options(&fl_path, None, x64_t, &[])
        .unwrap_or_else(|d| panic!("[{tag}] x86_64 load failed: {d:?}"));
    let checked_x64 = check_for_target(&prog_x64, x64_t)
        .unwrap_or_else(|ds| panic!("[{tag}] x86_64 check failed: {ds:?}"));
    let ssa_x64 = lower_to_ssa_with_tests_for_target(&prog_x64, &checked_x64, 1, x64_t)
        .unwrap_or_else(|e| panic!("[{tag}] x86_64 SSA lower failed: {e}"));
    let art_x64 = compile_ssa_x86_64(&ssa_x64)
        .unwrap_or_else(|e| panic!("[{tag}] x86_64 codegen failed: {e}"));
    assert_eq!(&art_x64.binary[0..4], b"\x7FELF", "[{tag}] invalid ELF magic");
    assert!(art_x64.code_bytes > 0, "[{tag}] x86_64 code empty");
    run_x64_on_hub_if_reachable(tag, &art_x64.binary);

    arm64_otool
}

fn find_tool(candidates: &[&str]) -> Option<PathBuf> {
    for c in candidates {
        let p = Path::new(c);
        if p.is_absolute() {
            if p.exists() {
                return Some(p.to_path_buf());
            }
        } else if let Ok(out) = Command::new("which").arg(c).output() {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !s.is_empty() {
                    return Some(PathBuf::from(s));
                }
            }
        }
    }
    None
}

#[test]
fn zero_unsafe_and_zero_trusted_on_all_v2_codecs() {
    let root = repo_root();
    let flint = flint_bin();
    for rel in [
        "std/image/png.fl",
        "std/image/jpeg.fl",
        "std/compress/zstd.fl",
    ] {
        let out = Command::new(&flint)
            .args(["explain", "--assumptions", rel])
            .current_dir(&root)
            .output()
            .expect("run flint explain --assumptions");
        assert!(
            out.status.success(),
            "flint explain --assumptions {rel} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains("`provide { Unsafe }` blocks:   0"),
            "{rel} must have 0 Unsafe blocks:\n{stdout}"
        );
        assert!(
            stdout.contains("`@trusted` functions:          0"),
            "{rel} must have 0 @trusted functions:\n{stdout}"
        );
    }
}

#[test]
fn png_v2_tests_all_backends_and_simd_codegen() {
    let dis = run_fl_test_file_all_backends("png_v2", "std/image/png_tests.fl");
    // Verify `u8x16::swizzle` (`tbl`) and `u8x16::alignr` (`ext`) emitted on ARM64
    assert!(
        dis.contains("\ttbl\t") || dis.contains("tbl.16b"),
        "expected ARM64 NEON `tbl` from u8x16::swizzle in png_v2"
    );
    assert!(
        dis.contains("\text\t") || dis.contains("ext.16b"),
        "expected ARM64 NEON `ext` from u8x16::alignr in png_v2"
    );
}

#[test]
fn jpeg_v2_tests_all_backends_and_i16x8_codegen() {
    let dis = run_fl_test_file_all_backends("jpeg_v2", "std/image/jpeg_tests.fl");
    // Verify `i16x8::pack_u8_sat` (`sqxtun`) emitted on ARM64
    assert!(
        dis.contains("sqxtun"),
        "expected ARM64 NEON `sqxtun` from i16x8::pack_u8_sat in jpeg_v2"
    );
}

#[test]
fn zstd_v2_tests_all_backends() {
    let _dis = run_fl_test_file_all_backends("zstd_v2", "std/compress/zstd_tests.fl");
}

#[test]
fn multi_codec_combined_import_all_backends() {
    let root = repo_root();
    let pid = std::process::id();
    let tmp_fl = std::env::temp_dir().join(format!("flint_1c6_combined_{pid}.fl"));
    let src = format!(
        r#"
use "{}/std/image/png.fl"
use "{}/std/image/jpeg.fl"
use "{}/std/compress/zstd.fl"

test "Combined PNG + JPEG + Zstd zero symbol collisions" {{
  provide {{ Alloc }} {{
    // 1. PNG encode -> decode
    let w: usize = 16
    let h: usize = 16
    let mut rgba = BufU8::zeros(w * h * 4)
    defer {{ rgba.free() }}
    for y in 0..h {{
      for x in 0..w {{
        let p = (y * w + x) * 4
        if p + 3 < rgba.len {{
          rgba[p] = ((x * 16) & 255) as u8
          rgba[p + 1] = ((y * 16) & 255) as u8
          rgba[p + 2] = (((x + y) * 8) & 255) as u8
          rgba[p + 3] = 255
        }}
      }}
    }}
    let mut png_ok = false
    let mut pinfo = png_info_empty()
    match png_encode_rgba_result(rgba.as_slice(), w, h) {{
      Ok(pb) => {{
        defer {{ pb.free() }}
        match png_decode_result(pb.as_slice(), inout pinfo) {{
          Ok(dec) => {{
            defer {{ dec.free() }}
            png_ok = dec.len == w * h * 4 && pinfo.w == w && pinfo.h == h
          }}
          Err(_) => {{ png_ok = false }}
        }}
      }}
      Err(_) => {{ png_ok = false }}
    }}
    check (png_ok)

    // 2. JPEG encode -> decode
    let mut jpg_ok = false
    let mut jinfo = jpeg_info_empty()
    match encode_jpeg_rgba(rgba.as_slice(), w, h, 85) {{
      Ok(jb) => {{
        defer {{ jb.free() }}
        match decode_jpeg(jb.as_slice(), inout jinfo) {{
          Ok(jdec) => {{
            defer {{ jdec.free() }}
            jpg_ok = jdec.len == w * h * 4 && jinfo.w == w && jinfo.h == h
          }}
          Err(_) => {{ jpg_ok = false }}
        }}
      }}
      Err(_) => {{ jpg_ok = false }}
    }}
    check (jpg_ok)

    // 3. Zstd compress -> decompress of the raw RGBA payload
    let mut zst_ok = false
    match zstd_compress(rgba.as_slice()) {{
      Ok(zb) => {{
        defer {{ zb.free() }}
        match zstd_decompress(zb.as_slice()) {{
          Ok(zdec) => {{
            defer {{ zdec.free() }}
            zst_ok = zdec.len == rgba.len
            for i in 0..zdec.len {{
              if i < rgba.len {{
                if zdec[i] != rgba[i] {{ zst_ok = false }}
              }}
            }}
          }}
          Err(_) => {{ zst_ok = false }}
        }}
      }}
      Err(_) => {{ zst_ok = false }}
    }}
    check (zst_ok)
  }}
}}
"#,
        root.display(),
        root.display(),
        root.display(),
    );
    std::fs::write(&tmp_fl, src).expect("write combined test fl");
    let _dis = run_fl_test_file_all_backends("combined_v2", tmp_fl.to_str().unwrap());
    let _ = std::fs::remove_file(&tmp_fl);
}

#[test]
fn zstd_and_jpeg_external_interop_with_system_decoders() {
    let root = repo_root();
    let pid = std::process::id();
    let tmp_fl = std::env::temp_dir().join(format!("flint_1c6_interop_{pid}.fl"));
    let src = format!(
        r#"
use "{}/std/image/jpeg.fl"
use "{}/std/compress/zstd.fl"

fn dump_bytes(sl: Slice<u8>) with {{ Fs }} {{
  Fs.print_u64(sl.len)
  let mut i: usize = 0
  while i + 8 <= sl.len {{
    Fs.print_u64(sl.load_u64_le(i))
    i = i + 8
  }}
  if i < sl.len {{
    let mut tail: u64 = 0
    let mut sh: u64 = 0
    while i < sl.len {{
      tail = tail | ((sl[i] as u64) << sh)
      sh = sh + 8
      i = i + 1
    }}
    Fs.print_u64(tail)
  }}
}}

fn main() with {{ Alloc, Fs, Env }} {{
  let mode = Args.threads()
  if mode == 1 {{
    // Zstd encode 8192 bytes of structured repetitive text
    let n: usize = 8192
    let mut data = BufU8::zeros(n)
    defer {{ data.free() }}
    for i in 0..n {{
      if i < data.len {{
        data[i] = (32 + ((i * 7 + (i >> 6) * 13) % 91)) as u8
      }}
    }}
    match zstd_compress(data.as_slice()) {{
      Ok(cb) => {{
        defer {{ cb.free() }}
        dump_bytes(cb.as_slice())
      }}
      Err(_) => {{ Fs.print_u64(0) }}
    }}
  }} else {{
    // JPEG Q85 encode 64x48 smooth RGB gradient
    let w: usize = 64
    let h: usize = 48
    let mut rgb = BufU8::zeros(w * h * 3)
    defer {{ rgb.free() }}
    for y in 0..h {{
      for x in 0..w {{
        let p = (y * w + x) * 3
        if p + 2 < rgb.len {{
          rgb[p] = ((x * 4) & 255) as u8
          rgb[p + 1] = ((y * 5) & 255) as u8
          rgb[p + 2] = (((x + y) * 2) & 255) as u8
        }}
      }}
    }}
    match encode_jpeg(rgb.as_slice(), w, h, 85) {{
      Ok(jb) => {{
        defer {{ jb.free() }}
        dump_bytes(jb.as_slice())
      }}
      Err(_) => {{ Fs.print_u64(0) }}
    }}
  }}
}}
"#,
        root.display(),
        root.display(),
    );
    std::fs::write(&tmp_fl, src).expect("write interop fl");

    let arm_t = TargetConfig::arm64();
    let (prog, _, _) = load_program_with_options(&tmp_fl, None, arm_t, &[]).expect("load interop");
    let checked = check_for_target(&prog, arm_t).expect("check interop");
    let ssa = lower_to_ssa_for_target(&prog, &checked, 1, arm_t).expect("lower interop");
    let art = compile_ssa_arm64(&ssa, "interop_v2").expect("compile interop");
    let bin = std::env::temp_dir().join(format!("flint_1c6_interop_bin_{pid}"));
    std::fs::write(&bin, &art.binary).expect("write interop bin");
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    let _ = std::fs::remove_file(&tmp_fl);

    let parse_dump = |stdout: &str| -> Vec<u8> {
        let mut it = stdout.split_whitespace();
        let n: usize = it.next().expect("len").parse().expect("parse len");
        let mut out = Vec::with_capacity(n + 8);
        for tok in it {
            let w: u64 = tok.parse().expect("parse u64");
            out.extend_from_slice(&w.to_le_bytes());
        }
        out.truncate(n);
        out
    };

    // 1. Zstd interop with system `zstd -d`
    let z_out = Command::new(&bin)
        .args(["unused", "1"])
        .output()
        .expect("run zstd enc");
    assert!(z_out.status.success());
    let zst_bytes = parse_dump(&String::from_utf8_lossy(&z_out.stdout));
    assert!(
        zst_bytes.len() > 16 && zst_bytes.len() < 4096,
        "expected real Zstd compression (< 4096 B), got {} B",
        zst_bytes.len()
    );
    if let Some(zstd_cli) = find_tool(&["/opt/homebrew/bin/zstd", "/usr/bin/zstd", "zstd"]) {
        let zst_p = std::env::temp_dir().join(format!("flint_1c6_test_{pid}.zst"));
        let raw_p = std::env::temp_dir().join(format!("flint_1c6_test_{pid}.raw"));
        std::fs::write(&zst_p, &zst_bytes).expect("write .zst");
        let st = Command::new(&zstd_cli)
            .args([
                "-d",
                "-f",
                "-q",
                zst_p.to_str().unwrap(),
                "-o",
                raw_p.to_str().unwrap(),
            ])
            .status()
            .expect("run zstd -d");
        assert!(st.success(), "system `zstd -d` rejected Flint Zstd frame!");
        let dec = std::fs::read(&raw_p).expect("read decoded raw");
        let _ = std::fs::remove_file(&zst_p);
        let _ = std::fs::remove_file(&raw_p);
        let expected: Vec<u8> = (0usize..8192)
            .map(|i| (32 + ((i * 7 + (i >> 6) * 13) % 91)) as u8)
            .collect();
        assert_eq!(dec, expected, "system `zstd -d` output mismatch!");
    }

    // 2. JPEG interop with system `djpeg` (libjpeg-turbo)
    let j_out = Command::new(&bin)
        .args(["unused", "2"])
        .output()
        .expect("run jpeg enc");
    assert!(j_out.status.success());
    let jpg_bytes = parse_dump(&String::from_utf8_lossy(&j_out.stdout));
    let _ = std::fs::remove_file(&bin);
    assert!(
        jpg_bytes.len() > 200 && jpg_bytes[0] == 0xFF && jpg_bytes[1] == 0xD8,
        "invalid JPEG output ({} bytes)",
        jpg_bytes.len()
    );
    if let Some(djpeg_cli) = find_tool(&["/opt/homebrew/bin/djpeg", "/usr/bin/djpeg", "djpeg"]) {
        let jpg_p = std::env::temp_dir().join(format!("flint_1c6_test_{pid}.jpg"));
        std::fs::write(&jpg_p, &jpg_bytes).expect("write .jpg");
        let dec = Command::new(&djpeg_cli)
            .arg(&jpg_p)
            .output()
            .expect("run djpeg");
        let _ = std::fs::remove_file(&jpg_p);
        assert!(
            dec.status.success(),
            "system `djpeg` rejected Flint JPEG: {}",
            String::from_utf8_lossy(&dec.stderr)
        );
        // Parse P6 PPM header: "P6\n64 48\n255\n"
        let ppm = &dec.stdout;
        let hdr = b"P6\n64 48\n255\n";
        assert!(ppm.starts_with(hdr), "unexpected djpeg PPM header");
        let pix = &ppm[hdr.len()..];
        assert_eq!(pix.len(), 64 * 48 * 3);
        let mut sse: f64 = 0.0;
        for y in 0..48usize {
            for x in 0..64usize {
                let p = (y * 64 + x) * 3;
                let er = ((x * 4) & 255) as f64;
                let eg = ((y * 5) & 255) as f64;
                let eb = (((x + y) * 2) & 255) as f64;
                sse += (pix[p] as f64 - er).powi(2)
                    + (pix[p + 1] as f64 - eg).powi(2)
                    + (pix[p + 2] as f64 - eb).powi(2);
            }
        }
        let mse = sse / (64.0 * 48.0 * 3.0);
        let psnr = 10.0 * (255.0_f64 * 255.0 / mse.max(1e-9)).log10();
        assert!(
            psnr > 35.0,
            "djpeg decoded PSNR too low: {psnr:.2} dB (mse={mse:.2})"
        );
    }
}
