#![forbid(unsafe_code)]
//! End-to-end verification suite for:
//! 1. Full RFC 8259 `std/json.fl` DOM/Tape (`JsonDoc`) + streaming `JsonWriter` + SSE framing (`0` `Unsafe`, `0` `@trusted`)
//! 2. Formally verified strict RFC 3629 `std/utf8.fl` (`flint-vcg-omega-v4`, all VCs & theorems `[QED]`, `0` `Unsafe`, `0` `@trusted`)
//! 3. DeepSeek 3-stage `Sequence` pre-tokenizer parity (`packages/tokenizer/`) with `cl100k_base` / `o200k_base` 100% intact
//!
//! Every test executes LIVE on ARM64, LIVE on WASM32 (Node.js), builds Linux x86-64 ELF64,
//! and executes LIVE on the x86-64 host via ssh when reachable.

mod common;
use common::X86_HOST;
use flint_arm64::compile_ssa_arm64;
use flint_check::check_for_target;
use flint_core::{SimdWidth, TargetConfig};
use flint_ir::lower_to_ssa_with_tests_for_target;
use flint_syntax::load_program_with_options;
use flint_wasm::{compile_wasm_with_options, WasmOptOptions};
use flint_x86_64::compile_ssa_x86_64;
use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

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
    static REACHABLE: OnceLock<bool> = OnceLock::new();
    *REACHABLE.get_or_init(|| {
        Command::new("ssh")
            .args(["-o", "ConnectTimeout=2", "-o", "BatchMode=yes", X86_HOST, "true"])
            .status()
            .is_ok_and(|s| s.success())
    })
}

fn run_x64_on_hub_if_reachable(tag: &str, elf_bytes: &[u8]) {
    if !hub_is_reachable() {
        return;
    }
    let pid = std::process::id();
    let local_p = std::env::temp_dir().join(format!("flint_1c5_{tag}_{pid}.elf"));
    let remote_p = format!("/tmp/flint_1c5_{tag}_{pid}.elf");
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
}

/// Compile and execute a `.fl` test file LIVE on ARM64, LIVE on WASM32 (Node, default & `-Oz`),
/// and build Linux x86-64 ELF64 (with `objdump` validation + live execution on the x86-64 host if reachable).
fn run_fl_tests_all_backends(tag: &str, fl_path: &Path, also_test_oz: bool) {
    let pid = std::process::id();

    let load_prog = |tcfg: TargetConfig| {
        load_program_with_options(fl_path, None, tcfg, &[])
            .unwrap_or_else(|d| panic!("[{tag}] load failed for {}: {d:?}", fl_path.display()))
            .0
    };

    // 1. ARM64 live execution
    let arm_t = TargetConfig::arm64();
    let prog_arm = load_prog(arm_t);
    let checked_arm = check_for_target(&prog_arm, arm_t)
        .unwrap_or_else(|ds| panic!("[{tag}] arm64 check failed: {ds:?}"));
    assert_eq!(checked_arm.unsafe_blocks, 0, "[{tag}] expected 0 Unsafe blocks");
    let ssa_arm = lower_to_ssa_with_tests_for_target(&prog_arm, &checked_arm, 1, arm_t)
        .unwrap_or_else(|e| panic!("[{tag}] arm64 SSA lower failed: {e}"));
    assert!(!ssa_arm.test_names.is_empty(), "[{tag}] expected tests");
    let art_arm = compile_ssa_arm64(&ssa_arm, tag)
        .unwrap_or_else(|e| panic!("[{tag}] arm64 codegen failed: {e}"));
    let arm_bin = std::env::temp_dir().join(format!("flint_1c5_{tag}_arm64_{pid}"));
    std::fs::write(&arm_bin, &art_arm.binary).expect("write arm64 bin");
    std::fs::set_permissions(&arm_bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    let arm_out = Command::new(&arm_bin).output().expect("execute arm64 bin");
    let _ = std::fs::remove_file(&arm_bin);
    assert!(
        arm_out.status.success(),
        "[{tag}] ARM64 live test failed (exit {:?}): {}",
        arm_out.status.code(),
        String::from_utf8_lossy(&arm_out.stderr),
    );

    // 2. WASM32 live execution via Node.js (default and optionally `-Oz`)
    let wasm_modes: &[(u8, bool)] = if also_test_oz {
        &[(1, false), (3, true)]
    } else {
        &[(1, false)]
    };
    for &(opt_lvl, oz) in wasm_modes {
        let wasm_t = TargetConfig::wasm32();
        let prog_wasm = load_prog(wasm_t);
        let checked_wasm = check_for_target(&prog_wasm, wasm_t)
            .unwrap_or_else(|ds| panic!("[{tag}] wasm32 check failed: {ds:?}"));
        let ssa_wasm = lower_to_ssa_with_tests_for_target(&prog_wasm, &checked_wasm, opt_lvl, wasm_t)
            .unwrap_or_else(|e| panic!("[{tag}] wasm32 SSA lower failed: {e}"));
        let art_wasm = compile_wasm_with_options(
            &ssa_wasm,
            &BTreeMap::new(),
            WasmOptOptions { opt_size: oz, strip_unused_runtime: oz, ..Default::default() },
        )
        .unwrap_or_else(|e| panic!("[{tag}] wasm32 codegen failed (oz={oz}): {e}"));
        let wasm_p = std::env::temp_dir().join(format!("flint_1c5_{tag}_oz{oz}_{pid}.wasm"));
        let js_p = std::env::temp_dir().join(format!("flint_1c5_{tag}_oz{oz}_{pid}.mjs"));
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
            "[{tag}] WASM32 live test failed (oz={oz}): {}",
            String::from_utf8_lossy(&node_out.stderr),
        );
    }

    // 3. x86-64 Linux ELF64 build + objdump validation + live execution on the x86-64 host
    let x64_t = TargetConfig::x86_64(SimdWidth::W128);
    let prog_x64 = load_prog(x64_t);
    let checked_x64 = check_for_target(&prog_x64, x64_t)
        .unwrap_or_else(|ds| panic!("[{tag}] x86_64 check failed: {ds:?}"));
    let ssa_x64 = lower_to_ssa_with_tests_for_target(&prog_x64, &checked_x64, 1, x64_t)
        .unwrap_or_else(|e| panic!("[{tag}] x86_64 SSA lower failed: {e}"));
    let art_x64 = compile_ssa_x86_64(&ssa_x64)
        .unwrap_or_else(|e| panic!("[{tag}] x86_64 codegen failed: {e}"));
    assert_eq!(&art_x64.binary[0..4], b"\x7FELF", "[{tag}] invalid ELF magic");
    assert_eq!(art_x64.binary[4], 2, "[{tag}] expected ELF64");
    assert_eq!(
        u16::from_le_bytes([art_x64.binary[18], art_x64.binary[19]]),
        62,
        "[{tag}] expected EM_X86_64",
    );
    assert!(art_x64.code_bytes > 0, "[{tag}] x86_64 code empty");

    let x64_elf = std::env::temp_dir().join(format!("flint_1c5_{tag}_x64_{pid}.elf"));
    std::fs::write(&x64_elf, &art_x64.binary).expect("write x64 elf");
    if let Ok(dis) = Command::new("objdump").args(["-d", x64_elf.to_str().unwrap()]).output() {
        if dis.status.success() {
            let dis_s = String::from_utf8_lossy(&dis.stdout);
            assert!(
                !dis_s.contains("<unknown>") && !dis_s.contains("(bad)"),
                "[{tag}] x86_64 disassembly contained invalid instruction",
            );
        }
    }
    let _ = std::fs::remove_file(&x64_elf);

    run_x64_on_hub_if_reachable(tag, &art_x64.binary);
}

fn assert_zero_unsafe_and_trusted(rel_path: &str) {
    let root = repo_root();
    let out = Command::new(flint_bin())
        .current_dir(&root)
        .args(["explain", "--assumptions", rel_path])
        .output()
        .expect("run flint explain --assumptions");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "flint explain --assumptions {rel_path} failed: {stderr}"
    );
    assert!(
        stdout.contains("`provide { Unsafe }` blocks:   0"),
        "expected 0 Unsafe blocks for {rel_path}, got:\n{stdout}"
    );
    assert!(
        stdout.contains("`@trusted` functions:          0"),
        "expected 0 @trusted functions for {rel_path}, got:\n{stdout}"
    );
}

#[test]
fn std_utf8_formal_proofs_and_all_backends() {
    let root = repo_root();

    // 1. Formal proof certificate via `flint explain --proof std/utf8.fl`
    let proof_out = Command::new(flint_bin())
        .current_dir(&root)
        .args(["explain", "--proof", "std/utf8.fl"])
        .output()
        .expect("run flint explain --proof std/utf8.fl");
    let stdout = String::from_utf8_lossy(&proof_out.stdout);
    let stderr = String::from_utf8_lossy(&proof_out.stderr);
    assert!(
        proof_out.status.success(),
        "flint explain --proof std/utf8.fl failed: {stderr}"
    );
    assert!(
        stdout.contains("Axioms / Unchecked: 0 sorry, 0 Unsafe, 0 @trusted"),
        "expected 0 sorry / 0 Unsafe / 0 @trusted in proof certificate:\n{stdout}"
    );
    for sym in [
        "theorem utf8_1byte_bounds",
        "theorem utf8_2byte_non_overlong",
        "theorem utf8_3byte_non_surrogate_non_overlong",
        "theorem utf8_4byte_max_unicode",
        "theorem utf8_width_in_1_4",
        "lemma utf8_roundtrip_2byte",
        "lemma utf8_roundtrip_3byte",
        "lemma utf8_roundtrip_4byte",
        "fn utf8_lead_len",
        "fn utf8_first_invalid_pos",
        "fn utf8_encoded_len",
        "fn utf8_complete_prefix_len",
        "fn utf8_count_chars",
    ] {
        assert!(
            stdout.contains(sym),
            "proof certificate missing `{sym}`:\n{stdout}"
        );
    }
    assert!(
        stdout.contains("[QED]") && !stdout.contains("[FAIL]") && !stdout.contains("[SORRY]"),
        "unexpected non-QED result in proof certificate:\n{stdout}"
    );

    // 2. Assumptions audit
    assert_zero_unsafe_and_trusted("std/utf8.fl");

    // 3. Execute exhaustive `std/utf8_tests.fl` live on ARM64, WASM32 (default & -Oz), and x86-64 (the x86-64 host)
    run_fl_tests_all_backends("std_utf8", &root.join("std/utf8_tests.fl"), true);
}

#[test]
fn std_json_dom_writer_sse_all_backends_and_assumptions() {
    let root = repo_root();
    assert_zero_unsafe_and_trusted("std/json.fl");
    run_fl_tests_all_backends("std_json", &root.join("std/json_tests.fl"), true);
}

#[test]
fn tokenizer_deepseek_cl100k_o200k_all_backends_and_assumptions() {
    let root = repo_root();
    assert_zero_unsafe_and_trusted("packages/tokenizer/bpe.fl");
    run_fl_tests_all_backends("tokenizer_suite", &root.join("packages/tokenizer/tests.fl"), false);
    run_fl_tests_all_backends(
        "tokenizer_deepseek",
        &root.join("packages/tokenizer/deepseek_tests.fl"),
        true,
    );
}

#[test]
fn deepseek_pretokenizer_differential_parity_against_unicode_regex() {
    let root = repo_root();
    let samples: &[&str] = &[
        "",
        "Hello, world! 1234567",
        "I'm don't we're YOU'VE they'LL he'd IT'S",
        "你好世界！こんにちはカタカナ1234",
        "   foo\n\n  bar   ",
        "foo_bar.baz(x, y) + 42 == 100",
        "café résumé 😀🎉!! \t\n",
        "世界hello世界 123",
        "\x01\x02abc 9999",
        "!é !abé ?hello (world) [test] {key: val}",
        "  !  ?\n\r\n   \t\tx",
        "١٢٣٤٥ αβγ Привет мир 한국어",
        "a\u{0301}b \u{0301} \u{0301}x",
        "fn main() -> i32 {\n    let x = 42;\n    return x + 1;\n}\n",
        "https://example.com/v1/chat/completions?a=1&b=2#frag",
        "日本語とEnglishと12345の混合テスト！",
        "emoji😀word 🎉123 🔥🔥\n",
    ];

    // Query Node.js V8 Unicode RegExp oracle for DeepSeek's exact 3-stage Sequence pre-tokenizer.
    let node_script = r##"
const samples = JSON.parse(process.argv[1]);
const r1 = /\p{N}{1,3}/gu;
const r2 = /[一-龥぀-ゟ゠-ヿ]+/gu;
const r3 = /[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;
function splitIso(segs, re) {
  const out = [];
  for (const s of segs) {
    let last = 0;
    re.lastIndex = 0;
    let m;
    while ((m = re.exec(s)) !== null) {
      if (m.index > last) out.push(s.slice(last, m.index));
      if (m[0].length > 0) out.push(m[0]);
      last = m.index + m[0].length;
      if (m[0].length === 0) re.lastIndex++;
    }
    if (last < s.length) out.push(s.slice(last));
  }
  return out;
}
for (const s of samples) {
  const pieces = splitIso(splitIso(splitIso([s], r1), r2), r3);
  const pairs = [];
  let off = 0;
  for (const p of pieces) {
    const blen = Buffer.byteLength(p, 'utf8');
    pairs.push(off + ':' + (off + blen));
    off += blen;
  }
  console.log(pairs.join(','));
}
"##;

    // Minimal JSON array serialization of `samples` without external crates.
    let mut json_arg = String::from("[");
    for (idx, s) in samples.iter().enumerate() {
        if idx > 0 {
            json_arg.push(',');
        }
        json_arg.push('"');
        for ch in s.chars() {
            match ch {
                '"' => json_arg.push_str("\\\""),
                '\\' => json_arg.push_str("\\\\"),
                '\n' => json_arg.push_str("\\n"),
                '\r' => json_arg.push_str("\\r"),
                '\t' => json_arg.push_str("\\t"),
                c if (c as u32) < 0x20 => {
                    json_arg.push_str(&format!("\\u{:04x}", c as u32));
                }
                c => json_arg.push(c),
            }
        }
        json_arg.push('"');
    }
    json_arg.push(']');

    let node_out = Command::new("node")
        .args(["-e", node_script, &json_arg])
        .output()
        .expect("run node oracle");
    assert!(
        node_out.status.success(),
        "node oracle failed: {}",
        String::from_utf8_lossy(&node_out.stderr)
    );
    let oracle_stdout = String::from_utf8_lossy(&node_out.stdout);
    let oracle_lines: Vec<&str> = oracle_stdout.lines().collect();
    assert_eq!(oracle_lines.len(), samples.len());

    // Build a Flint test asserting exact byte-span parity on every sample.
    let mut fl_src = String::from(
        "use \"regex.fl\"\n\
         use \"std/bytes.fl\"\n\
         test \"deepseek exact parity with unicode regex oracle\" {\n\
           provide { Alloc } {\n",
    );
    for (idx, (sample, line)) in samples.iter().zip(oracle_lines.iter()).enumerate() {
        let bytes = sample.as_bytes();
        fl_src.push_str(&format!(
            "    let mut b{idx} = BufU8::with_cap({})\n",
            bytes.len().max(4)
        ));
        for &byte in bytes {
            fl_src.push_str(&format!("    b{idx}.push({byte})\n"));
        }
        fl_src.push_str(&format!(
            "    let sp{idx} = pretokenize_deepseek(b{idx}.as_slice())\n"
        ));
        let pairs: Vec<(usize, usize)> = if line.is_empty() {
            Vec::new()
        } else {
            line.split(',')
                .map(|pair| {
                    let mut it = pair.split(':');
                    let s: usize = it.next().unwrap().parse().unwrap();
                    let e: usize = it.next().unwrap().parse().unwrap();
                    (s, e)
                })
                .collect()
        };
        fl_src.push_str(&format!("    check sp{idx}.len == {}\n", pairs.len() * 2));
        for (j, (s, e)) in pairs.iter().enumerate() {
            fl_src.push_str(&format!(
                "    check vec32_get(sp{idx}, {}) == {s} && vec32_get(sp{idx}, {}) == {e}\n",
                j * 2,
                j * 2 + 1
            ));
        }
        fl_src.push_str(&format!(
            "    vec32_free(move sp{idx})\n    b{idx}.free()\n"
        ));
    }
    fl_src.push_str("  }\n}\n");

    let tmp_fl = root
        .join("packages/tokenizer")
        .join(format!("__tmp_ds_parity_{}.fl", std::process::id()));
    std::fs::write(&tmp_fl, fl_src).expect("write temp parity fl");
    let result = std::panic::catch_unwind(|| {
        run_fl_tests_all_backends("deepseek_parity", &tmp_fl, false);
    });
    let _ = std::fs::remove_file(&tmp_fl);
    if let Err(payload) = result {
        std::panic::resume_unwind(payload);
    }
}
