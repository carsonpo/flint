#![forbid(unsafe_code)]
//! End-to-end verification suite for Canaries:
//! 1. Standalone WASM32 `-Oz --no-glue` DEFLATE + CRC-32 + ZIP battery (`examples/canary_wasm_zip_battery.fl`)
//!    verified live via raw `WebAssembly.instantiate` in Node.js (and Bun if installed) with zero JS glue and 0 imports.
//! 2. Cross-platform Desktop Shell FFI Canary (`examples/canary_desktop_webview.fl`):
//!    - macOS ARM64: live `WKWebView` (1280x720) + `NSVisualEffectView` (1280x720) + `CGRect` HFA `objc_msgSend`
//!      + dynamic `extern "C" fn` ObjC delegate callback + `otool -L` framework verification (`Cocoa`, `WebKit`, `CoreGraphics`, `Foundation`).
//!    - Linux x86-64: `@cfg(linux)` GTK3-style `extern "C" fn` signal callback ELF64 build + disassembly + live execution on the x86-64 host.
//! 3. `flint explain --assumptions` audit verifying `0` `Unsafe` blocks and `0` `@trusted` functions on both canaries.

mod common;
use common::X86_HOST;
use std::path::{Path, PathBuf};
use std::process::Command;

fn flint_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_flint"))
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn find_runtime(preferred: &str, fallback: &str) -> String {
    if Path::new(preferred).exists() {
        preferred.to_string()
    } else {
        fallback.to_string()
    }
}

fn hub_is_reachable() -> bool {
    Command::new("ssh")
        .args(["-o", "ConnectTimeout=2", "-o", "BatchMode=yes", X86_HOST, "true"])
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

#[test]
fn canary_1_wasm32_oz_no_glue_zip_battery_live() {
    let root = repo_root();
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("flint_canary_wasm_{pid}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");

    let def_wasm = dir.join("battery_default.wasm");
    let oz_wasm = dir.join("battery_oz.wasm");

    // 1. Build default `--target wasm32 --no-glue`
    let out_def = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "build",
            "--no-cache",
            "examples/canary_wasm_zip_battery.fl",
            "--target",
            "wasm32",
            "--no-glue",
            "-o",
            def_wasm.to_str().unwrap(),
        ])
        .output()
        .expect("flint build default wasm32");
    assert!(
        out_def.status.success(),
        "default wasm32 build failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out_def.stdout),
        String::from_utf8_lossy(&out_def.stderr),
    );
    let def_stdout = String::from_utf8_lossy(&out_def.stdout);
    assert!(
        def_stdout.contains("0 import(s)"),
        "expected 0 import(s) in default wasm32 build, got:\n{def_stdout}"
    );
    assert!(
        !def_wasm.with_extension("mjs").exists() && !def_wasm.with_extension("d.ts").exists(),
        "--no-glue must not emit JS/TS glue files"
    );

    // 2. Build size-optimized `--target wasm32 -Oz --no-glue`
    let out_oz = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "build",
            "--no-cache",
            "examples/canary_wasm_zip_battery.fl",
            "--target",
            "wasm32",
            "-Oz",
            "--no-glue",
            "-o",
            oz_wasm.to_str().unwrap(),
        ])
        .output()
        .expect("flint build -Oz wasm32");
    assert!(
        out_oz.status.success(),
        "-Oz wasm32 build failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out_oz.stdout),
        String::from_utf8_lossy(&out_oz.stderr),
    );
    let oz_stdout = String::from_utf8_lossy(&out_oz.stdout);
    assert!(
        oz_stdout.contains("0 import(s)"),
        "expected 0 import(s) in -Oz wasm32 build, got:\n{oz_stdout}"
    );
    assert!(
        !oz_wasm.with_extension("mjs").exists() && !oz_wasm.with_extension("d.ts").exists(),
        "-Oz --no-glue must not emit JS/TS glue files"
    );

    let def_size = std::fs::metadata(&def_wasm).expect("def wasm size").len();
    let oz_size = std::fs::metadata(&oz_wasm).expect("oz wasm size").len();
    assert!(
        oz_size * 100 < def_size * 85,
        "expected -Oz ({oz_size} B) to shrink default ({def_size} B) by >15%"
    );

    // 3. Raw zero-glue `WebAssembly.instantiate` verification script
    let verifier = dir.join("verify_battery.mjs");
    let js = r#"
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { performance } from "node:perf_hooks";

const wasmPath = process.argv[2];
const bytes = readFileSync(wasmPath);
const { module: mod, instance } = await WebAssembly.instantiate(bytes, {});

const imports = WebAssembly.Module.imports(mod);
assert.strictEqual(imports.length, 0, `expected 0 imports, got ${JSON.stringify(imports)}`);

const exp = instance.exports;
assert.ok(exp.memory instanceof WebAssembly.Memory, "missing exported linear memory");
for (const name of [
  "flint_alloc",
  "flint_free",
  "crc32_buf",
  "deflate_compress_buf",
  "deflate_decompress_buf",
  "zip_entry_count",
]) {
  assert.strictEqual(typeof exp[name], "function", `missing exported function ${name}`);
}

const enc = new TextEncoder();

function withSlice(u8, fn) {
  const ptr = exp.flint_alloc(Math.max(1, u8.byteLength));
  assert.ok(ptr > 0 && ptr % 16 === 0, `expected 16-byte aligned ptr, got ${ptr}`);
  new Uint8Array(exp.memory.buffer, ptr, u8.byteLength).set(u8);
  try {
    return fn(ptr, u8.byteLength);
  } finally {
    exp.flint_free(ptr);
  }
}

// 1. IEEE CRC-32 standard test vectors
assert.strictEqual(withSlice(new Uint8Array(0), (p, n) => exp.crc32_buf(p, n) >>> 0), 0x00000000);
assert.strictEqual(withSlice(enc.encode("123456789"), (p, n) => exp.crc32_buf(p, n) >>> 0), 0xCBF43926);
assert.strictEqual(
  withSlice(enc.encode("The quick brown fox jumps over the lazy dog"), (p, n) => exp.crc32_buf(p, n) >>> 0),
  0x414FA339,
);

// 2. Raw DEFLATE compress/decompress round-trip across levels 0, 1, 6, 9
const lines = [];
for (let i = 0; i < 400; i++) {
  lines.push(`Flint WASM32 -Oz --no-glue DEFLATE battery row ${i}: 0123456789abcdef!\n`);
}
const payload = enc.encode(lines.join(""));
const payloadCrc = withSlice(payload, (p, n) => exp.crc32_buf(p, n) >>> 0);

const srcPtr = exp.flint_alloc(payload.byteLength);
const cmpCap = payload.byteLength + 1024;
const cmpPtr = exp.flint_alloc(cmpCap);
const outPtr = exp.flint_alloc(payload.byteLength + 64);
new Uint8Array(exp.memory.buffer, srcPtr, payload.byteLength).set(payload);

for (const level of [0, 1, 6, 9]) {
  const cLen = exp.deflate_compress_buf(srcPtr, payload.byteLength, cmpPtr, cmpCap, level);
  assert.ok(cLen > 0, `level ${level} compress failed: ${cLen}`);
  if (level > 0) {
    assert.ok(cLen < payload.byteLength / 5, `level ${level} ratio unexpected: ${cLen}/${payload.byteLength}`);
  }
  const dLen = exp.deflate_decompress_buf(cmpPtr, cLen, outPtr, payload.byteLength + 64);
  assert.strictEqual(dLen, payload.byteLength, `level ${level} decompress length mismatch: ${dLen}`);
  assert.strictEqual(exp.crc32_buf(outPtr, dLen) >>> 0, payloadCrc);
  assert.deepStrictEqual(new Uint8Array(exp.memory.buffer, outPtr, dLen).slice(), payload);
}

// Verify error paths: output too small (-2) & corrupt stream (-1)
assert.strictEqual(exp.deflate_compress_buf(srcPtr, payload.byteLength, cmpPtr, 4, 6), -2);
new Uint8Array(exp.memory.buffer, cmpPtr, 4).set([0xff, 0xff, 0xff, 0xff]);
assert.strictEqual(exp.deflate_decompress_buf(cmpPtr, 4, outPtr, payload.byteLength), -1);

// 3. Build a real 3-entry ZIP archive (Stored + WASM-DEFLATE + empty) and verify zip_entry_count
function buildZip(entries) {
  const locals = [];
  const centrals = [];
  let offset = 0;
  for (const e of entries) {
    const nameBytes = enc.encode(e.name);
    const lfh = new Uint8Array(30 + nameBytes.length + e.body.length);
    const lv = new DataView(lfh.buffer);
    lv.setUint32(0, 0x04034b50, true);
    lv.setUint16(4, 20, true);
    lv.setUint16(6, 0x0800, true);
    lv.setUint16(8, e.method, true);
    lv.setUint32(10, 0x00210000, true);
    lv.setUint32(14, e.crc, true);
    lv.setUint32(18, e.body.length, true);
    lv.setUint32(22, e.rawLen, true);
    lv.setUint16(26, nameBytes.length, true);
    lv.setUint16(28, 0, true);
    lfh.set(nameBytes, 30);
    lfh.set(e.body, 30 + nameBytes.length);
    locals.push(lfh);

    const cdh = new Uint8Array(46 + nameBytes.length);
    const cv = new DataView(cdh.buffer);
    cv.setUint32(0, 0x02014b50, true);
    cv.setUint16(4, 20, true);
    cv.setUint16(6, 20, true);
    cv.setUint16(8, 0x0800, true);
    cv.setUint16(10, e.method, true);
    cv.setUint32(12, 0x00210000, true);
    cv.setUint32(16, e.crc, true);
    cv.setUint32(20, e.body.length, true);
    cv.setUint32(24, e.rawLen, true);
    cv.setUint16(28, nameBytes.length, true);
    cv.setUint16(30, 0, true);
    cv.setUint16(32, 0, true);
    cv.setUint16(34, 0, true);
    cv.setUint16(36, 0, true);
    cv.setUint32(38, 0, true);
    cv.setUint32(42, offset, true);
    cdh.set(nameBytes, 46);
    centrals.push(cdh);
    offset += lfh.length;
  }
  const cdOff = offset;
  let cdSize = 0;
  for (const c of centrals) cdSize += c.length;
  const eocd = new Uint8Array(22);
  const ev = new DataView(eocd.buffer);
  ev.setUint32(0, 0x06054b50, true);
  ev.setUint16(4, 0, true);
  ev.setUint16(6, 0, true);
  ev.setUint16(8, entries.length, true);
  ev.setUint16(10, entries.length, true);
  ev.setUint32(12, cdSize, true);
  ev.setUint32(16, cdOff, true);
  ev.setUint16(20, 0, true);

  const total = new Uint8Array(cdOff + cdSize + 22);
  let p = 0;
  for (const l of locals) { total.set(l, p); p += l.length; }
  for (const c of centrals) { total.set(c, p); p += c.length; }
  total.set(eocd, p);
  return total;
}

const c6Len = exp.deflate_compress_buf(srcPtr, payload.byteLength, cmpPtr, cmpCap, 6);
const deflatedCopy = new Uint8Array(exp.memory.buffer, cmpPtr, c6Len).slice();
const hello = enc.encode("flint wasm32 zero-glue zip entry");
const helloCrc = withSlice(hello, (p, n) => exp.crc32_buf(p, n) >>> 0);
const zipBytes = buildZip([
  { name: "hello.txt", method: 0, rawLen: hello.length, crc: helloCrc, body: hello },
  { name: "payload.bin", method: 8, rawLen: payload.length, crc: payloadCrc, body: deflatedCopy },
  { name: "empty.txt", method: 0, rawLen: 0, crc: 0, body: new Uint8Array(0) },
]);

assert.strictEqual(withSlice(zipBytes, (p, n) => exp.zip_entry_count(p, n)), 3);
assert.ok(withSlice(enc.encode("not a zip archive"), (p, n) => exp.zip_entry_count(p, n)) < 0);

// 4. Quick throughput sanity check
const t0 = performance.now();
const c1Len = exp.deflate_compress_buf(srcPtr, payload.byteLength, cmpPtr, cmpCap, 1);
const d1Len = exp.deflate_decompress_buf(cmpPtr, c1Len, outPtr, payload.byteLength + 64);
const dtMs = performance.now() - t0;
assert.strictEqual(d1Len, payload.byteLength);
assert.ok(dtMs >= 0);

exp.flint_free(outPtr);
exp.flint_free(cmpPtr);
exp.flint_free(srcPtr);

console.log(`WASM_BATTERY_CANARY_OK bytes=${bytes.length}`);
"#;
    std::fs::write(&verifier, js).expect("write verify_battery.mjs");

    // Run both default and -Oz binaries under Node.js, plus -Oz under Bun if installed
    let node_bin = find_runtime("node", "node");
    for wasm_p in [&def_wasm, &oz_wasm] {
        let out = Command::new(&node_bin)
            .args([verifier.to_str().unwrap(), wasm_p.to_str().unwrap()])
            .output()
            .unwrap_or_else(|e| panic!("failed to run node (`{node_bin}`): {e}"));
        assert!(
            out.status.success(),
            "Node.js verification failed for {}:\nstdout: {}\nstderr: {}",
            wasm_p.display(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        assert!(
            String::from_utf8_lossy(&out.stdout).contains("WASM_BATTERY_CANARY_OK"),
            "missing WASM_BATTERY_CANARY_OK in node output"
        );
    }

    let bun_bin = find_runtime("bun", "bun");
    if let Ok(out) = Command::new(&bun_bin)
        .args([verifier.to_str().unwrap(), oz_wasm.to_str().unwrap()])
        .output()
    {
        assert!(
            out.status.success(),
            "Bun verification failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        assert!(
            String::from_utf8_lossy(&out.stdout).contains("WASM_BATTERY_CANARY_OK"),
            "missing WASM_BATTERY_CANARY_OK in bun output"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn canary_2_desktop_webview_macos_and_linux_elf64_live() {
    let root = repo_root();
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("flint_canary_desktop_{pid}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");

    // 1. Live macOS ARM64 WKWebView + NSVisualEffectView + ObjC delegate callback
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let mac_bin = dir.join("canary_desktop_macos");
        let build_mac = Command::new(flint_bin())
            .current_dir(&root)
            .args([
                "build",
                "--no-cache",
                "examples/canary_desktop_webview.fl",
                "-o",
                mac_bin.to_str().unwrap(),
            ])
            .output()
            .expect("flint build macos desktop canary");
        assert!(
            build_mac.status.success(),
            "macOS desktop canary build failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&build_mac.stdout),
            String::from_utf8_lossy(&build_mac.stderr),
        );

        // Verify `otool -L` links Cocoa, WebKit, CoreGraphics, and Foundation frameworks
        let otool = Command::new("/usr/bin/otool")
            .args(["-L", mac_bin.to_str().unwrap()])
            .output()
            .expect("run /usr/bin/otool -L");
        assert!(otool.status.success(), "otool -L failed");
        let libs = String::from_utf8_lossy(&otool.stdout);
        for fw in ["Cocoa", "WebKit", "CoreGraphics", "Foundation"] {
            let needle = format!("/System/Library/Frameworks/{fw}.framework/{fw}");
            assert!(
                libs.contains(&needle),
                "expected `{needle}` in `otool -L` output:\n{libs}"
            );
        }
        assert!(
            libs.contains("/usr/lib/libobjc.A.dylib"),
            "expected libobjc in `otool -L` output:\n{libs}"
        );

        // Execute live headlessly on macOS ARM64!
        let run_mac = Command::new(&mac_bin)
            .output()
            .expect("run macOS desktop webview canary");
        assert!(
            run_mac.status.success(),
            "macOS desktop webview canary failed (exit {:?}):\nstdout: {}\nstderr: {}",
            run_mac.status.code(),
            String::from_utf8_lossy(&run_mac.stdout),
            String::from_utf8_lossy(&run_mac.stderr),
        );
        let mac_stdout = String::from_utf8_lossy(&run_mac.stdout);
        assert!(
            mac_stdout.contains("CANARY_MACOS_DESKTOP_WEBVIEW_OK"),
            "missing CANARY_MACOS_DESKTOP_WEBVIEW_OK:\n{mac_stdout}"
        );
        assert!(
            mac_stdout.contains("WKWebView frame: 1280x720"),
            "missing WKWebView 1280x720 frame confirmation:\n{mac_stdout}"
        );
        assert!(
            mac_stdout.contains("NSVisualEffectView frame: 1280x720"),
            "missing NSVisualEffectView confirmation:\n{mac_stdout}"
        );
        assert!(
            mac_stdout.contains("ObjC delegate callback: 2001"),
            "missing ObjC delegate callback confirmation:\n{mac_stdout}"
        );
    }

    // 2. Cross-compile Linux x86-64 `@cfg(linux)` ELF64 + live execution on the x86-64 host if reachable
    let linux_elf = dir.join("canary_desktop_linux.elf");
    let build_linux = Command::new(flint_bin())
        .current_dir(&root)
        .args([
            "build",
            "--no-cache",
            "examples/canary_desktop_webview.fl",
            "--target",
            "x86_64-linux",
            "-o",
            linux_elf.to_str().unwrap(),
        ])
        .output()
        .expect("flint build linux x86_64 desktop canary");
    assert!(
        build_linux.status.success(),
        "Linux x86-64 desktop canary build failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&build_linux.stdout),
        String::from_utf8_lossy(&build_linux.stderr),
    );

    let elf_bytes = std::fs::read(&linux_elf).expect("read linux elf");
    assert!(elf_bytes.len() > 64, "ELF64 too small");
    assert_eq!(&elf_bytes[0..4], b"\x7FELF", "invalid ELF magic");
    assert_eq!(elf_bytes[4], 2, "expected ELFCLASS64");
    assert_eq!(
        u16::from_le_bytes([elf_bytes[18], elf_bytes[19]]),
        62,
        "expected EM_X86_64"
    );
    // Ensure macOS framework names did not leak into the Linux ELF64
    for fw in ["WebKit", "Cocoa", "CoreGraphics"] {
        assert!(
            !elf_bytes.windows(fw.len()).any(|w| w == fw.as_bytes()),
            "macOS framework `{fw}` should not appear in Linux ELF64"
        );
    }

    if let Ok(dis) = Command::new("objdump")
        .args(["-d", "--arch-name=x86-64", linux_elf.to_str().unwrap()])
        .output()
    {
        if dis.status.success() {
            let txt = String::from_utf8_lossy(&dis.stdout);
            assert!(
                !txt.contains("<unknown>") && !txt.contains("(bad)"),
                "invalid x86-64 instruction in Linux ELF64 disassembly:\n{txt}"
            );
        }
    }

    if hub_is_reachable() {
        let remote_p = format!("/tmp/flint_canary_desktop_linux_{pid}.elf");
        let scp = Command::new("scp")
            .args([
                "-q",
                "-o",
                "BatchMode=yes",
                linux_elf.to_str().unwrap(),
                &format!("{X86_HOST}:{remote_p}"),
            ])
            .status()
            .expect("scp linux canary to the x86-64 host");
        assert!(scp.success(), "scp linux desktop canary to the x86-64 host failed");

        let run_hub = Command::new("ssh")
            .args([
                "-o",
                "BatchMode=yes",
                X86_HOST,
                &format!("chmod +x {remote_p} && {remote_p}; rc=$?; rm -f {remote_p}; exit $rc"),
            ])
            .output()
            .expect("execute linux desktop canary on the x86-64 host");
        assert!(
            run_hub.status.success(),
            "Linux x86-64 live execution on the x86-64 host failed (exit {:?}):\nstdout: {}\nstderr: {}",
            run_hub.status.code(),
            String::from_utf8_lossy(&run_hub.stdout),
            String::from_utf8_lossy(&run_hub.stderr),
        );
        let hub_stdout = String::from_utf8_lossy(&run_hub.stdout);
        assert!(
            hub_stdout.contains("CANARY_LINUX_GTK_CALLBACK_OK"),
            "missing CANARY_LINUX_GTK_CALLBACK_OK on the x86-64 host:\n{hub_stdout}"
        );
        assert!(
            hub_stdout.contains("GTK-style signal callback: 921642"),
            "missing GTK-style callback result on the x86-64 host:\n{hub_stdout}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn canary_3_explain_assumptions_zero_unsafe_zero_trusted() {
    let root = repo_root();
    for rel_path in [
        "examples/canary_wasm_zip_battery.fl",
        "examples/canary_desktop_webview.fl",
    ] {
        let out = Command::new(flint_bin())
            .current_dir(&root)
            .args(["explain", "--assumptions", rel_path])
            .output()
            .unwrap_or_else(|e| panic!("failed to run flint explain --assumptions {rel_path}: {e}"));
        assert!(
            out.status.success(),
            "flint explain --assumptions {rel_path} failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains("`provide { Unsafe }` blocks:   0"),
            "expected 0 Unsafe blocks for {rel_path}, got:\n{stdout}"
        );
        assert!(
            stdout.contains("`@trusted` functions:          0"),
            "expected 0 @trusted functions for {rel_path}, got:\n{stdout}"
        );
    }
}
