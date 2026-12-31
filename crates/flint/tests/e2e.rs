use flint_arm64::compile_ssa_arm64;
use flint_check::check;
use flint_ir::{lower_to_ssa, lower_to_ssa_with_tests};
use flint_proof::verify_program;
use flint_syntax::{load_program, parse};
use flint_wasm::{compile_wasm, generate_mjs};
use flint_x86_64::compile_ssa_x86_64;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn check_example_error(name: &str, expected_code: &str) {
    let path = repo_root().join("examples").join(name);
    let src = std::fs::read_to_string(&path).expect("read fixture");
    let prog = parse(&src).expect("parse fixture");
    let mut codes = Vec::new();
    match check(&prog) {
        Err(ds) => codes.extend(ds.into_iter().map(|d| d.code)),
        Ok(_) => {
            if let Err(ds) = verify_program(&prog, None) {
                codes.extend(ds.into_iter().map(|d| d.code));
            }
        }
    }
    assert!(
        codes.contains(&expected_code),
        "fixture `{name}` expected diagnostic `{expected_code}`, got {codes:?}"
    );
}

#[test]
fn negative_controls_rejected_with_exact_codes() {
    check_example_error("bad_bounds.fl", "F301");
    check_example_error("bad_gather.fl", "F301");
    check_example_error("bad_proof.fl", "F401");
    check_example_error("bad_proof_stride.fl", "F401");
    check_example_error("bad_proof_clamp.fl", "F401");
    check_example_error("bad_proof_term.fl", "F401");
    check_example_error("bad_proof_call_req.fl", "F401");
    check_example_error("bad_effect.fl", "F210");
    check_example_error("bad_alias.fl", "F220");
    check_example_error("bad_spawn.fl", "F221");
    check_example_error("bad_linear.fl", "F222");
    check_example_error("bad_if_move.fl", "F220");
    check_example_error("bad_if_linear_leak.fl", "F222");
    check_example_error("bad_loop_move.fl", "F220");
    check_example_error("bad_linear_param_leak.fl", "F222");
    check_example_error("bad_early_return_linear.fl", "F222");
    check_example_error("bad_move_borrowed.fl", "F220");
    check_example_error("bad_refined_assign.fl", "F302");
    check_example_error("bad_match.fl", "F203");
    check_example_error("bad_cuda_effect.fl", "F210");
}

#[test]
fn fscan_compiles_proves_and_matches_oracle_on_all_edge_sizes() {
    let path = repo_root().join("examples/fscan.fl");
    let src = std::fs::read_to_string(&path).expect("read fscan.fl");
    let prog = parse(&src).expect("parse fscan.fl");
    let checked = check(&prog).expect("check fscan.fl");
    let proof = verify_program(&prog, None).expect("verify fscan.fl");
    assert_eq!(proof.records.len(), 1);
    assert!(checked.proven_bounds_checks >= 4);
    assert_eq!(checked.proven_disjoint_spawns, 1);

    let ssa = lower_to_ssa(&prog, &checked, 1).expect("lower_to_ssa");
    let artifact = compile_ssa_arm64(&ssa, "fscan_e2e").expect("compile_ssa_arm64");
    assert_eq!(artifact.bounds_checks_emitted, 0);

    let bin_path = std::env::temp_dir().join("flint_e2e_fscan");
    std::fs::write(&bin_path, &artifact.binary).expect("write bin");
    std::fs::set_permissions(&bin_path, std::fs::Permissions::from_mode(0o755)).unwrap();

    // Test every boundary around 16B, 64B, 255*64=16320B batch rollover, and multi-thread shards!
    let sizes = [0usize, 1, 7, 15, 16, 17, 63, 64, 65, 127, 128, 129, 16_319, 16_320, 16_321, 50_003];
    let data_path = std::env::temp_dir().join("flint_e2e_input.bin");

    for &sz in &sizes {
        // Deterministic pseudo-random pattern with dense newlines to stress u8 accumulator batching
        let data: Vec<u8> = (0..sz)
            .map(|i| if (i * 31 + 7) % 5 == 0 { b'\n' } else { b'a' + (i % 26) as u8 })
            .collect();
        let expected = data.iter().filter(|&&b| b == b'\n').count();
        std::fs::write(&data_path, &data).expect("write input");

        for threads in ["1", "4", "16"] {
            let out = Command::new(&bin_path)
                .args([data_path.to_str().unwrap(), threads])
                .output()
                .expect("run fscan");
            assert!(
                out.status.success(),
                "fscan failed for size={sz} threads={threads}: {:?}",
                out.status
            );
            let got: usize = String::from_utf8_lossy(&out.stdout)
                .trim()
                .parse()
                .expect("parse stdout");
            assert_eq!(
                got, expected,
                "count mismatch for size={sz} threads={threads}: got {got}, expected {expected}"
            );
        }
    }

    // Stress all-0x0A buffer > 16,320 bytes (tests exact 255-iter u8 accumulator saturation!)
    let all_nl = vec![b'\n'; 40_000];
    std::fs::write(&data_path, &all_nl).expect("write all_nl");
    let out = Command::new(&bin_path)
        .args([data_path.to_str().unwrap(), "8"])
        .output()
        .expect("run all_nl");
    assert!(out.status.success());
    let got: usize = String::from_utf8_lossy(&out.stdout).trim().parse().unwrap();
    assert_eq!(got, 40_000, "255-iter u8 accumulator overflowed!");

    let _ = std::fs::remove_file(&bin_path);
    let _ = std::fs::remove_file(&data_path);
}

#[test]
fn mote_kernel_runs_identically_in_wasm32_v8_bun_and_native_arm64() {
    let path = repo_root().join("examples/mote_kernel.fl");
    let src = std::fs::read_to_string(&path).expect("read mote_kernel.fl");
    let prog = parse(&src).expect("parse mote_kernel.fl");
    let checked = check(&prog).expect("check mote_kernel.fl");
    let ssa = lower_to_ssa(&prog, &checked, 1).expect("lower_to_ssa");

    // 1. Compile to WASM32 + SIMD128 and execute in Node (V8)
    let wasm_art = compile_wasm(&ssa).expect("compile_wasm");
    let tmp = std::env::temp_dir();
    let wasm_path = tmp.join("flint_mote_kernel.wasm");
    let mjs_path = tmp.join("flint_mote_kernel.mjs");
    let runner_path = tmp.join("flint_mote_runner.mjs");

    std::fs::write(&wasm_path, &wasm_art.wasm).unwrap();
    std::fs::write(&mjs_path, generate_mjs(&ssa, "flint_mote_kernel.wasm")).unwrap();

    let runner = format!(
        r#"
import fs from "node:fs";
import {{ instantiate }} from "{}";

const metrics = [];
const bytes = fs.readFileSync("{}");
const inst = await instantiate(bytes, {{
  env: {{
    emit_metric(id, val) {{ metrics.push([id, val]); }},
  }},
}});

// Test 1: SIMD128 JSON structural counter
const sample = new TextEncoder().encode('{{"model":"dsv41f","tokens":[1,2,3,4,5],"meta":{{"ok":true,"n":42}}}}');
const [ptr, len] = inst.writeBytes(sample);
const structCount = inst.exports.json_count_structural(ptr, len);
let jsCount = 0n;
for (const b of sample) {{
  if (b === 123 || b === 125 || b === 91 || b === 93 || b === 58 || b === 44) jsCount++;
}}
if (structCount !== jsCount) throw new Error(`json mismatch: ${{structCount}} vs ${{jsCount}}`);

// Test 2: FNV-1a 64-bit hash
const h = BigInt.asUintN(64, inst.exports.fnv1a_64(ptr, len));
let jh = 0xcbf29ce484222325n;
for (const b of sample) {{
  jh = BigInt.asUintN(64, (jh ^ BigInt(b)) * 0x100000001b3n);
}}
if (h !== jh) throw new Error(`fnv1a mismatch: ${{h}} vs ${{jh}}`);

// Test 3: struct + enum/match + linear resource + Telemetry effect import
const r = inst.exports.run_reducer(10n, 2n, 1n, 5n);
if (r !== ((25n << 16n) | 3n)) throw new Error(`reducer mismatch: ${{r}}`);
if (metrics.length !== 1 || metrics[0][0] !== 7n || metrics[0][1] !== r) {{
  throw new Error(`effect import mismatch: ${{JSON.stringify(metrics)}}`);
}}

// Test 4: Reset branch of exhaustive match
const r2 = inst.exports.reduce_pure(99n, 5n, 2n, 1n);
if (r2 !== 0n) throw new Error(`reset mismatch: ${{r2}}`);

console.log(`WASM_OK:${{r}}:${{structCount}}`);
"#,
        mjs_path.display(),
        wasm_path.display()
    );
    std::fs::write(&runner_path, runner).unwrap();

    // Run in Node (V8)
    let out = Command::new("node").arg(&runner_path).output().expect("run node");
    assert!(
        out.status.success(),
        "node WASM failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let node_stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
    assert!(node_stdout.starts_with("WASM_OK:1638403:"), "got {node_stdout}");

    // 2. Compile the EXACT same SSA to native ARM64 Mach-O and execute!
    let native_art = compile_ssa_arm64(&ssa, "mote_native").expect("compile_ssa_arm64");
    let native_bin = tmp.join("flint_mote_native");
    std::fs::write(&native_bin, &native_art.binary).unwrap();
    std::fs::set_permissions(&native_bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    let nout = Command::new(&native_bin).output().expect("run native");
    assert!(nout.status.success(), "native ARM64 failed: {:?}", nout.status);
    assert_eq!(String::from_utf8_lossy(&nout.stdout).trim(), "1638403");

    let _ = std::fs::remove_file(&wasm_path);
    let _ = std::fs::remove_file(&mjs_path);
    let _ = std::fs::remove_file(&runner_path);
    let _ = std::fs::remove_file(&native_bin);
}

#[test]
fn cubin_http_sse_server_runs_live_on_macos_and_builds_valid_linux_x86_64_elf() {
    let path = repo_root().join("examples/cubin_server.fl");
    let src = std::fs::read_to_string(&path).expect("read cubin_server.fl");
    let prog = parse(&src).expect("parse cubin_server.fl");
    let checked = check(&prog).expect("check cubin_server.fl");
    let ssa = lower_to_ssa(&prog, &checked, 1).expect("lower_to_ssa");
    assert!(ssa.http_server.is_some());

    let tmp = std::env::temp_dir();

    // ---- Part 1: Build & validate Linux x86-64 ELF64 (for H100/B200 servers) ----
    let x64_art = compile_ssa_x86_64(&ssa).expect("compile_ssa_x86_64");
    for req_sym in ["dlopen", "dlsym", "socket", "setsockopt", "bind", "listen", "accept", "read", "write", "mmap"] {
        assert!(
            x64_art.imports.iter().any(|s| s == req_sym),
            "Linux ELF missing required dynamic import `{req_sym}`"
        );
    }
    let elf_path = tmp.join("flint_e2e_cubin_server.elf");
    std::fs::write(&elf_path, &x64_art.binary).unwrap();
    let f_out = Command::new("file").arg(&elf_path).output().expect("file");
    let f_desc = String::from_utf8_lossy(&f_out.stdout);
    assert!(
        f_desc.contains("ELF 64-bit LSB executable")
            && f_desc.contains("x86-64")
            && f_desc.contains("/lib64/ld-linux-x86-64.so.2"),
        "unexpected ELF description: {f_desc}"
    );
    let _ = std::fs::remove_file(&elf_path);

    // ---- Part 2: Build self-signed macOS ARM64 Mach-O & run LIVE HTTP/1.1 + SSE server! ----
    let arm_art = compile_ssa_arm64(&ssa, "cubin_server").expect("compile_ssa_arm64");
    let srv_bin = tmp.join("flint_e2e_cubin_server");
    std::fs::write(&srv_bin, &arm_art.binary).unwrap();
    std::fs::set_permissions(&srv_bin, std::fs::Permissions::from_mode(0o755)).unwrap();

    // Verify Apple codesign accepts our built-in SHA-256 signature
    let cs = Command::new("codesign").args(["-v", "--strict", srv_bin.to_str().unwrap()]).status().expect("codesign");
    assert!(cs.success(), "codesign rejected cubin_server binary");

    let port = 18923u16;
    let mut child = Command::new(&srv_bin)
        .arg(port.to_string())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn cubin_server");

    // Wait for readiness line "flint-serve listening"
    let mut reader = BufReader::new(child.stdout.take().unwrap());
    let mut ready_line = String::new();
    reader.read_line(&mut ready_line).expect("read ready line");
    assert!(ready_line.contains("flint-serve listening"), "unexpected stdout: {ready_line}");

    let http_req = |raw: &str| -> String {
        let mut s = TcpStream::connect(("127.0.0.1", port)).expect("connect");
        s.write_all(raw.as_bytes()).expect("write req");
        let mut resp = String::new();
        s.read_to_string(&mut resp).expect("read resp");
        resp
    };

    // 1. GET /health
    let r_health = http_req("GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(r_health.contains("200 OK") && r_health.contains("\"server\":\"flint\""), "health={r_health}");

    // 2. GET /stream (SSE)
    let r_sse = http_req("GET /stream HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(
        r_sse.contains("text/event-stream")
            && r_sse.contains("\"tok\":0")
            && r_sse.contains("\"tok\":1")
            && r_sse.contains("\"tok\":2"),
        "sse={r_sse}"
    );

    // 3. POST /launch (dlopen libcuda.so.1 -> safe cpu_fallback on macOS)
    let r_launch = http_req("POST /launch HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n");
    assert!(r_launch.contains("200 OK") && r_launch.contains("cpu_fallback"), "launch={r_launch}");

    // 4. GET /missing -> 404
    let r_404 = http_req("GET /missing HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(r_404.contains("404 Not Found"), "404={r_404}");

    // 5. GET /quit -> graceful shutdown
    let r_quit = http_req("GET /quit HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(r_quit.contains("\"shutdown\":true"), "quit={r_quit}");

    let status = child.wait().expect("wait server");
    assert!(status.success(), "server exited abnormally: {status:?}");
    let _ = std::fs::remove_file(&srv_bin);
}

#[test]
fn stdlib_and_packages_pass_on_arm64_wasm32_and_build_x86_64_elf() {
    let path = repo_root().join("examples/std_test.fl");
    let prog = load_program(&path, Some(&repo_root().join("std"))).expect("load std_test.fl");
    let checked = check(&prog).expect("check std_test.fl");
    let ssa = lower_to_ssa_with_tests(&prog, &checked, 1).expect("lower std_test.fl");
    assert_eq!(ssa.test_names.len(), 8);

    let tmp = std::env::temp_dir();

    // 1. Execute all 8 std/ + pkg: tests natively on ARM64 Mach-O!
    let arm_art = compile_ssa_arm64(&ssa, "std_test").expect("arm64 std_test");
    let arm_bin = tmp.join("flint_e2e_std_test_arm64");
    std::fs::write(&arm_bin, &arm_art.binary).unwrap();
    std::fs::set_permissions(&arm_bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    let out = Command::new(&arm_bin).output().expect("run arm64 std_test");
    let _ = std::fs::remove_file(&arm_bin);
    assert!(out.status.success(), "arm64 std_test failed: {:?}", out.status);
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "8");

    // 2. Execute all 8 std/ + pkg: tests in Node v24 (V8) on WASM32 + SIMD128!
    let wasm_art = compile_wasm(&ssa).expect("wasm32 std_test");
    let wasm_p = tmp.join("flint_e2e_std_test.wasm");
    let js_p = tmp.join("flint_e2e_std_test.mjs");
    std::fs::write(&wasm_p, &wasm_art.wasm).unwrap();
    let js = format!(
        "import fs from 'node:fs';\nconst {{ instance }} = await WebAssembly.instantiate(fs.readFileSync({:?}));\nconsole.log(instance.exports.main().toString());\n",
        wasm_p.to_str().unwrap()
    );
    std::fs::write(&js_p, js).unwrap();
    let wout = Command::new("node").arg(&js_p).output().expect("run wasm32 std_test");
    let _ = std::fs::remove_file(&wasm_p);
    let _ = std::fs::remove_file(&js_p);
    assert!(
        wout.status.success(),
        "wasm32 std_test failed: {}",
        String::from_utf8_lossy(&wout.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&wout.stdout).trim(), "8");

    // 3. Cross-compile all 8 std/ + pkg: tests to Linux x86-64 ELF64!
    let x64_art = compile_ssa_x86_64(&ssa).expect("x86_64 std_test");
    let elf_p = tmp.join("flint_e2e_std_test.elf");
    std::fs::write(&elf_p, &x64_art.binary).unwrap();
    let fout = Command::new("file").arg(&elf_p).output().expect("file");
    let _ = std::fs::remove_file(&elf_p);
    let desc = String::from_utf8_lossy(&fout.stdout);
    assert!(
        desc.contains("ELF 64-bit LSB executable") && desc.contains("x86-64"),
        "bad std_test ELF: {desc}"
    );
}

#[test]
fn verified_algorithms_prove_via_wp_omega_and_run_on_arm64_and_wasm32() {
    let path = repo_root().join("examples/verified_algorithms.fl");
    let prog = load_program(&path, Some(&repo_root().join("std"))).expect("load verified_algorithms.fl");
    let checked = check(&prog).expect("check verified_algorithms.fl");
    let proof = verify_program(&prog, None).expect("verify verified_algorithms.fl");
    assert_eq!(proof.records.len(), 12, "expected 12 formally verified functions");

    let ssa = lower_to_ssa_with_tests(&prog, &checked, 1).expect("lower verified_algorithms.fl");
    let tmp = std::env::temp_dir();

    // ARM64
    let arm_art = compile_ssa_arm64(&ssa, "verified_algos").expect("arm64");
    let arm_bin = tmp.join("flint_e2e_verified_algos_arm64");
    std::fs::write(&arm_bin, &arm_art.binary).unwrap();
    std::fs::set_permissions(&arm_bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    let out = Command::new(&arm_bin).output().expect("run arm64");
    let _ = std::fs::remove_file(&arm_bin);
    assert!(out.status.success(), "arm64 failed: {:?}", out.status);
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "1");

    // WASM32
    let wasm_art = compile_wasm(&ssa).expect("wasm32");
    let wasm_p = tmp.join("flint_e2e_verified_algos.wasm");
    let js_p = tmp.join("flint_e2e_verified_algos.mjs");
    std::fs::write(&wasm_p, &wasm_art.wasm).unwrap();
    let js = format!(
        "import fs from 'node:fs';\nconst {{ instance }} = await WebAssembly.instantiate(fs.readFileSync({:?}));\nconsole.log(instance.exports.main().toString());\n",
        wasm_p.to_str().unwrap()
    );
    std::fs::write(&js_p, js).unwrap();
    let wout = Command::new("node").arg(&js_p).output().expect("run wasm32");
    let _ = std::fs::remove_file(&wasm_p);
    let _ = std::fs::remove_file(&js_p);
    assert!(
        wout.status.success(),
        "wasm32 failed: {}",
        String::from_utf8_lossy(&wout.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&wout.stdout).trim(), "1");
}

#[test]
fn packages_pass_on_arm64_and_wasm32() {
    let cases = [
        ("packages/safetensors/tests.fl", 7usize),
        ("packages/tokenizer/tests.fl", 21usize),
        ("packages/grammar/tests.fl", 11usize),
        ("examples/packages_test.fl", 1usize),
    ];
    let tmp = std::env::temp_dir();

    for (rel, expected_tests) in cases {
        let path = repo_root().join(rel);
        let prog = load_program(&path, Some(&repo_root().join("std")))
            .unwrap_or_else(|d| panic!("load {rel}: {d:?}"));
        let checked = check(&prog).unwrap_or_else(|ds| panic!("check {rel}: {ds:?}"));
        let ssa = lower_to_ssa_with_tests(&prog, &checked, 1)
            .unwrap_or_else(|e| panic!("lower {rel}: {e}"));
        assert_eq!(ssa.test_names.len(), expected_tests, "test count mismatch in {rel}");

        let tag = rel.replace(['/', '.'], "_");

        // ARM64 native execution
        let arm_art = compile_ssa_arm64(&ssa, &tag).unwrap_or_else(|e| panic!("arm64 {rel}: {e}"));
        let arm_bin = tmp.join(format!("flint_e2e_{tag}_arm64"));
        std::fs::write(&arm_bin, &arm_art.binary).unwrap();
        std::fs::set_permissions(&arm_bin, std::fs::Permissions::from_mode(0o755)).unwrap();
        let out = Command::new(&arm_bin).output().expect("run arm64");
        let _ = std::fs::remove_file(&arm_bin);
        assert!(out.status.success(), "arm64 {rel} failed: {:?}", out.status);
        assert_eq!(
            String::from_utf8_lossy(&out.stdout).trim(),
            expected_tests.to_string(),
            "arm64 {rel} unexpected count"
        );

        // WASM32 Node execution
        let wasm_art = compile_wasm(&ssa).unwrap_or_else(|e| panic!("wasm32 {rel}: {e}"));
        let wasm_p = tmp.join(format!("flint_e2e_{tag}.wasm"));
        let js_p = tmp.join(format!("flint_e2e_{tag}.mjs"));
        std::fs::write(&wasm_p, &wasm_art.wasm).unwrap();
        let js = format!(
            "import fs from 'node:fs';\nconst {{ instance }} = await WebAssembly.instantiate(fs.readFileSync({:?}));\nconsole.log(instance.exports.main().toString());\n",
            wasm_p.to_str().unwrap()
        );
        std::fs::write(&js_p, js).unwrap();
        let wout = Command::new("node").arg(&js_p).output().expect("run wasm32");
        let _ = std::fs::remove_file(&wasm_p);
        let _ = std::fs::remove_file(&js_p);
        assert!(
            wout.status.success(),
            "wasm32 {rel} failed: {}",
            String::from_utf8_lossy(&wout.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&wout.stdout).trim(),
            expected_tests.to_string(),
            "wasm32 {rel} unexpected count"
        );
    }
}

#[test]
fn hard_gate_three_soundness_and_integrity_checks() {
    let tmp = std::env::temp_dir();

    // ---- Gate 1: `i < len && buf[i] == x` (in BOTH `if` and `while`) short-circuits and NEVER reads OOB ----
    let gate1_src = r#"
fn trap_if_oob(i: usize, len: usize) -> bool {
  check i < len
  true
}

fn test_if_guard(buf: Slice<u8>, i: usize, x: u8) -> bool {
  if i < buf.len && buf[i] == x {
    return true
  }
  false
}

fn test_while_guard(buf: Slice<u8>, x: u8) -> usize {
  let mut i: usize = 0
  while i < buf.len && buf[i] == x {
    i = i + 1
  }
  i
}

fn test_while_side_effect(len: usize) -> usize {
  let mut i: usize = 0
  while i < len && trap_if_oob(i, len) {
    i = i + 1
  }
  i
}

test "short-circuit if and while never evaluate RHS at i == len" {
  check !test_if_guard("abc", 3, b'a')
  check test_if_guard("abc", 0, b'a')
  check test_while_guard("aaa", b'a') == 3
  check test_while_guard("aab", b'a') == 2
  check test_while_guard("", b'a') == 0
  check test_while_side_effect(5) == 5
  check test_while_side_effect(0) == 0
}
"#;
    let g1_prog = parse(gate1_src).expect("parse gate1");
    let g1_chk = check(&g1_prog).expect("check gate1 (LHS->RHS refinement)");
    let g1_ssa = lower_to_ssa_with_tests(&g1_prog, &g1_chk, 1).expect("lower gate1");

    // Verify Gate 1 on ARM64
    let g1_arm = compile_ssa_arm64(&g1_ssa, "gate1_arm64").expect("arm64 gate1");
    let g1_bin = tmp.join("flint_e2e_gate1_arm64");
    std::fs::write(&g1_bin, &g1_arm.binary).unwrap();
    std::fs::set_permissions(&g1_bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    let g1_out = Command::new(&g1_bin).output().expect("run gate1 arm64");
    let _ = std::fs::remove_file(&g1_bin);
    assert!(g1_out.status.success(), "gate1 arm64 failed: {:?}", g1_out.status);
    assert_eq!(String::from_utf8_lossy(&g1_out.stdout).trim(), "1");

    // Verify Gate 1 on WASM32
    let g1_wasm = compile_wasm(&g1_ssa).expect("wasm32 gate1");
    let g1_wp = tmp.join("flint_e2e_gate1.wasm");
    let g1_js = tmp.join("flint_e2e_gate1.mjs");
    std::fs::write(&g1_wp, &g1_wasm.wasm).unwrap();
    std::fs::write(
        &g1_js,
        format!(
            "import fs from 'node:fs';\nconst {{ instance }} = await WebAssembly.instantiate(fs.readFileSync({:?}));\nconsole.log(instance.exports.main().toString());\n",
            g1_wp.to_str().unwrap()
        ),
    )
    .unwrap();
    let g1_wout = Command::new("node").arg(&g1_js).output().expect("run gate1 wasm32");
    let _ = std::fs::remove_file(&g1_wp);
    let _ = std::fs::remove_file(&g1_js);
    assert!(g1_wout.status.success(), "gate1 wasm32 failed: {}", String::from_utf8_lossy(&g1_wout.stderr));
    assert_eq!(String::from_utf8_lossy(&g1_wout.stdout).trim(), "1");

    // ---- Gate 2: `fn f(x: u64) -> u64 ensures result > x { x + 1 }` MUST NOT verify (u64::MAX wraps!) ----
    let gate2_bad = r#"
fn f(x: u64) -> u64
  ensures result > x
{
  x + 1
} proof {
  omega
}
"#;
    let g2_bad_prog = parse(gate2_bad).expect("parse gate2 bad");
    let _ = check(&g2_bad_prog).expect("typecheck gate2 bad");
    let g2_err = verify_program(&g2_bad_prog, None);
    assert!(
        g2_err.is_err(),
        "SOUNDNESS FAILURE: `fn f(x: u64) -> u64 ensures result > x {{ x + 1 }}` must be REJECTED (u64::MAX wraps to 0)!"
    );
    assert!(
        g2_err.unwrap_err().iter().any(|d| d.code == "F401"),
        "expected F401 rejection on u64 overflow"
    );

    // With explicit no-overflow precondition, it MUST verify soundly!
    let gate2_good = r#"
fn f(x: u64) -> u64
  requires x < 18446744073709551615
  ensures result > x
{
  x + 1
} proof {
  omega
}
"#;
    let g2_good_prog = parse(gate2_good).expect("parse gate2 good");
    let _ = check(&g2_good_prog).expect("typecheck gate2 good");
    verify_program(&g2_good_prog, None).expect("guarded x + 1 must verify soundly");

    // ---- Gate 3: `fscan`'s binary is generated directly from the proven source AST (mutation test!) ----
    let fscan_src = std::fs::read_to_string(repo_root().join("examples/fscan.fl")).expect("read fscan.fl");
    // Mutate `total = total + mask.count()` -> `total = total + 7` (dropping contracts so mutated source builds)
    let mutated_src = fscan_src
        .replace("  requires xs.len <= 18446744073709551599\n", "")
        .replace("  ensures result == count_byte_spec(xs, needle)\n", "")
        .replace("    invariant i <= xs.len\n", "")
        .replace("    invariant total == count_byte_spec(xs[0..i], needle)\n", "")
        .replace("    decreases xs.len - i\n", "")
        .replace("total = total + mask.count()", "total = total + 7")
        .replace("} proof {\n  induction_chunk16; omega; simp\n}", "}");
    assert!(mutated_src.contains("total = total + 7"), "mutation replacement failed");

    let mut_prog = parse(&mutated_src).expect("parse mutated fscan");
    let mut_chk = check(&mut_prog).expect("check mutated fscan");
    let mut_ssa = lower_to_ssa(&mut_prog, &mut_chk, 1).expect("lower mutated fscan");
    let mut_art = compile_ssa_arm64(&mut_ssa, "fscan_mutated").expect("compile mutated fscan");
    let mut_bin = tmp.join("flint_e2e_fscan_mutated");
    let mut_in = tmp.join("flint_e2e_fscan_mutated.bin");
    std::fs::write(&mut_bin, &mut_art.binary).unwrap();
    std::fs::set_permissions(&mut_bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    // 32 bytes with ZERO newlines -> real fscan outputs 0; mutated fscan (+7 per 16B chunk) MUST output 14!
    std::fs::write(&mut_in, vec![b'x'; 32]).unwrap();
    let mout = Command::new(&mut_bin)
        .args([mut_in.to_str().unwrap(), "2"])
        .output()
        .expect("run mutated fscan");
    let _ = std::fs::remove_file(&mut_bin);
    let _ = std::fs::remove_file(&mut_in);
    assert!(mout.status.success(), "mutated fscan failed: {:?}", mout.status);
    assert_eq!(
        String::from_utf8_lossy(&mout.stdout).trim(),
        "14",
        "mutated fscan source must change binary output (proves binary comes from source AST, not template)"
    );
}

#[test]
fn soundness_tier1_wraparound_and_licm_aliasing() {
    let tmp = std::env::temp_dir();

    // ---- Soundness 1: Tier-1 MUST reject `if i + 16 <= xs.len { xs[i] }` for unconstrained `i: usize` ----
    // (At `i = u64::MAX - 11`, `i + 16` wraps to `4 <= xs.len`, causing an OOB read in safe code!)
    let wrap_bad = r#"
fn oob_wrap(xs: Slice<u8>, i: usize) -> u8 {
  if i + 16 <= xs.len {
    return xs[i]
  }
  0
}
"#;
    let p_bad = parse(wrap_bad).expect("parse wrap_bad");
    let err = check(&p_bad).expect_err("Tier-1 must reject unconstrained `i + 16 <= xs.len` wraparound");
    assert!(
        err.iter().any(|d| d.code == "F301"),
        "expected F301 on unconstrained wraparound guard, got {err:?}"
    );

    // Guarding `i <= xs.len && i + 16 <= xs.len` (or `i < 1000000 && i + 16 <= xs.len`) IS sound and accepted:
    let wrap_good = r#"
fn safe_guarded(xs: Slice<u8>, i: usize) -> u8 {
  if i <= xs.len && i + 16 <= xs.len {
    return xs[i]
  }
  0
}
"#;
    let p_good = parse(wrap_good).expect("parse wrap_good");
    check(&p_good).expect("guarded wrap-free `i <= xs.len && i + 16 <= xs.len` must pass Tier-1");

    // ---- Soundness 2: LICM MUST NOT hoist a borrowed struct's field across a raw-pointer write ----
    // Construct a heap buffer acting as a `Cell`, pass a raw alias pointer AND a borrowed `Cell`
    // (or write via raw pointer in a function that reads a struct field twice across a raw store).
    let licm_src = r#"
struct Boxed {
  ptr: usize,
}

fn read_twice_around_raw_store(b: Boxed, alias: usize) -> u64 with { Unsafe } {
  let first = __mem_load_u64(b.ptr, 0)
  // Mutate the backing cell AND test that struct field reads aren't hoisted across raw stores
  let p1 = b.ptr
  __mem_store_u64(alias, 0, 999)
  let p2 = b.ptr
  first + __mem_load_u64(p2, 0) + (p1 - p2)
}

test "licm_does_not_hoist_across_raw_mem_store" {
  provide { Alloc, Unsafe } {
    let buf = __mem_alloc(16)
    __mem_store_u64(buf, 0, 10)
    let b = Boxed { ptr: buf }
    let res = read_twice_around_raw_store(b, buf)
    check res == 1009
    __mem_free(buf)
  }
}
"#;
    let lp = parse(licm_src).expect("parse licm_src");
    let lc = check(&lp).expect("check licm_src");
    let lssa = lower_to_ssa_with_tests(&lp, &lc, 1).expect("lower licm_src");
    // Verify `opt_licm_readonly_fields` did NOT hoist `b.ptr` in `read_twice_around_raw_store`!
    let rfn = lssa
        .funcs
        .iter()
        .find(|f| f.name == "read_twice_around_raw_store")
        .expect("find fn");
    let field_loads = rfn
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| matches!(i, flint_ir::SsaInst::MemLoadU64 { .. }))
        .count();
    assert!(
        field_loads >= 5,
        "expected un-hoisted struct field loads across raw store, got {field_loads}"
    );

    // Execute on ARM64 & WASM32
    let arm = compile_ssa_arm64(&lssa, "licm_alias").expect("arm64 licm");
    let bin = tmp.join("flint_e2e_licm_alias");
    std::fs::write(&bin, &arm.binary).unwrap();
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    let out = Command::new(&bin).output().expect("run licm arm64");
    let _ = std::fs::remove_file(&bin);
    assert!(out.status.success(), "licm arm64 failed: {:?}", out.status);
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "1");
}

#[test]
fn safe_struct_owned_buf_type_safety_and_execution() {
    let tmp = std::env::temp_dir();

    // Negative 1: leaking standalone Buf<u64> -> F222
    let leak_src = r#"
fn leak() with { Alloc } {
  let b = BufU64::new()
}
"#;
    let p1 = parse(leak_src).unwrap();
    let e1 = check(&p1).expect_err("leaking Buf<u64> must fail");
    assert!(e1.iter().any(|d| d.code == "F222"), "got {e1:?}");

    // Negative 2: Buf<u64> inside non-linear struct -> F222
    let nonlin_src = r#"
struct Bad {
  data: Buf<u64>,
}
"#;
    let p2 = parse(nonlin_src).unwrap();
    let e2 = check(&p2).expect_err("Buf in non-linear struct must fail");
    assert!(e2.iter().any(|d| d.code == "F222"), "got {e2:?}");

    // Negative 3: unguarded s.data[i] -> F301
    let unguarded_src = r#"
linear struct Holder {
  data: Buf<u64>,
}
fn bad_read(h: Holder, i: usize) -> u64 {
  h.data[i]
}
"#;
    let p3 = parse(unguarded_src).unwrap();
    let e3 = check(&p3).expect_err("unguarded s.data[i] must fail");
    assert!(e3.iter().any(|d| d.code == "F301"), "got {e3:?}");

    // Negative 4: bitmask `h & (s.data.len - 1)` WITHOUT proving `s.data.len > 0` -> F301!
    let empty_mask_src = r#"
linear struct Holder {
  data: Buf<u64>,
}
fn bad_mask(h: Holder, k: u64) -> u64 {
  let mask = h.data.len - 1
  let slot: usize = k & mask
  h.data[slot]
}
"#;
    let p4 = parse(empty_mask_src).unwrap();
    let e4 = check(&p4).expect_err("bitmask on potentially empty Buf must fail");
    assert!(e4.iter().any(|d| d.code == "F301"), "got {e4:?}");

    // Negative 5 (Guardrail 1): copying an owned linear struct containing unboxed Buf -> F220!
    let copy_owned_src = r#"
linear struct Holder {
  data: Buf<u64>,
}
fn bad_copy_owned() with { Alloc } {
  let h1 = Holder { data: BufU64::zeros(4) }
  let h2 = h1
  let _ = h1.data.len
  h2.data.free()
  consume(move h2)
}
"#;
    let p5 = parse(copy_owned_src).unwrap();
    let e5 = check(&p5).expect_err("use after move on linear struct with Buf must fail");
    assert!(e5.iter().any(|d| d.code == "F220"), "got {e5:?}");

    // Negative 6 (Guardrail 1): copying a borrowed linear struct parameter -> F220 (prevents double free)!
    let copy_borrowed_src = r#"
linear struct Holder {
  data: Buf<u64>,
}
fn bad_copy_borrowed(h: Holder) with { Alloc } {
  let h2 = h
  h2.data.free()
  consume(move h2)
}
"#;
    let p6 = parse(copy_borrowed_src).unwrap();
    let e6 = check(&p6).expect_err("copying borrowed linear struct with Buf must fail");
    assert!(e6.iter().any(|d| d.code == "F220"), "got {e6:?}");

    // Negative 7 (Guardrail 1): extracting a Buf field out of a struct -> F220 (prevents double free)!
    let extract_field_src = r#"
linear struct Holder {
  data: Buf<u64>,
}
fn bad_extract(h: Holder) with { Alloc } {
  let b = h.data
  b.free()
}
"#;
    let p7 = parse(extract_field_src).unwrap();
    let e7 = check(&p7).expect_err("extracting linear Buf field from struct must fail");
    assert!(e7.iter().any(|d| d.code == "F220"), "got {e7:?}");

    // Positive: full safe hash table + slice view with ZERO `provide { Unsafe }` on ARM64 & WASM32
    let pos_src = r#"
linear struct Table {
  keys: Buf<u64>,
  vals: Buf<u32>,
  text: Buf<u8>,
}

fn table_new(cap: usize) -> Table with { Alloc } {
  let k = BufU64::zeros(cap)
  let v = BufU32::zeros(cap)
  let t = BufU8::with_cap(16)
  Table { keys: k, vals: v, text: t }
}

fn table_put(inout tbl: Table, key: u64, val: u32) {
  if tbl.keys.len == 0 {
    return
  }
  let mask = tbl.keys.len - 1
  let mut slot: usize = key & mask
  while true {
    let cur = tbl.keys[slot]
    if cur == 0 || cur == key {
      tbl.keys[slot] = key
      if slot < tbl.vals.len {
        tbl.vals[slot] = val
      }
      return
    }
    slot = (slot + 1) & mask
  }
}

fn table_get(tbl: Table, key: u64) -> u32 {
  if tbl.keys.len == 0 {
    return 0
  }
  let mask = tbl.keys.len - 1
  let mut slot: usize = key & mask
  while true {
    let cur = tbl.keys[slot]
    if cur == 0 {
      return 0
    }
    if cur == key {
      if slot < tbl.vals.len {
        return tbl.vals[slot]
      }
      return 0
    }
    slot = (slot + 1) & mask
  }
  0
}

fn table_free(move tbl: Table) with { Alloc } {
  tbl.keys.free()
  tbl.vals.free()
  tbl.text.free()
  consume(move tbl)
}

test "safe Buf<T> table zero unsafe" {
  provide { Alloc } {
    let mut tbl = table_new(16)
    table_put(inout tbl, 42, 777)
    table_put(inout tbl, 99, 1234)
    check table_get(tbl, 42) == 777
    check table_get(tbl, 99) == 1234
    check table_get(tbl, 7) == 0
    tbl.text.extend_slice("hello world")
    let sub = tbl.text.slice(6, 11)
    check sub.len == 5
    if sub.len > 0 {
      check sub[0] == b'w'
    }
    table_free(move tbl)
  }
}
"#;
    let pp = parse(pos_src).expect("parse pos");
    let pc = check(&pp).expect("check pos");
    assert_eq!(pc.unsafe_blocks, 0, "expected 0 unsafe blocks");
    assert!(
        pc.proven_bounds_checks >= 3,
        "expected >= 3 static bitmask/algebraic bounds proofs, got {}",
        pc.proven_bounds_checks
    );
    assert!(
        pc.runtime_guarded_bounds >= 3,
        "expected >= 3 explicit runtime-guarded bounds accesses, got {}",
        pc.runtime_guarded_bounds
    );
    let pssa = lower_to_ssa_with_tests(&pp, &pc, 1).expect("lower pos");

    let arm = compile_ssa_arm64(&pssa, "buf_safe_arm64").expect("arm64");
    let bin = tmp.join("flint_e2e_buf_safe");
    std::fs::write(&bin, &arm.binary).unwrap();
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    let out = Command::new(&bin).output().expect("run arm64");
    let _ = std::fs::remove_file(&bin);
    assert!(out.status.success(), "arm64 failed: {:?}", out.status);
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "1");

    let wasm = compile_wasm(&pssa).expect("wasm32");
    let wp = tmp.join("flint_e2e_buf_safe.wasm");
    let jp = tmp.join("flint_e2e_buf_safe.mjs");
    std::fs::write(&wp, &wasm.wasm).unwrap();
    std::fs::write(
        &jp,
        format!(
            "import fs from 'node:fs';\nconst {{ instance }} = await WebAssembly.instantiate(fs.readFileSync({:?}));\nconsole.log(instance.exports.main().toString());\n",
            wp.to_str().unwrap()
        ),
    )
    .unwrap();
    let wout = Command::new("node").arg(&jp).output().expect("run node");
    let _ = std::fs::remove_file(&wp);
    let _ = std::fs::remove_file(&jp);
    assert!(wout.status.success(), "wasm32 failed: {}", String::from_utf8_lossy(&wout.stderr));
    assert_eq!(String::from_utf8_lossy(&wout.stdout).trim(), "1");
}

#[test]
fn incremental_check_and_arm64_fn_cache_are_byte_identical_and_invalidate() {
    let flint_bin = env!("CARGO_BIN_EXE_flint");
    let dir = std::env::temp_dir().join(format!("flint_e2e_inc_cache_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let src_v1 = r#"
fn helper_a(x: u64) -> u64 {
  let mut acc: u64 = 1
  let mut i: u64 = 0
  while i < x {
    acc = acc * 3 + i + 7
    i = i + 1
  }
  acc
}

fn helper_b(op: u64, x: u64) -> u64 {
  if op == 10 {
    return x + 11
  } else if op == 11 {
    return x * 3 + 2
  } else if op == 12 {
    return x * 5 + 3
  } else if op == 13 {
    return x * 7 + 4
  } else if op == 14 {
    return x * 9 + 5
  } else if op == 15 {
    return x ^ 0x55
  }
  x + 99
}

fn main() -> u64 {
  let a = helper_a(12)
  let b = helper_b(13, a) + helper_b(10, 5) + helper_b(99, 1)
  b
}
"#;
    let fl_path = dir.join("prog.fl");
    let bin_cold = dir.join("bin_cold");
    let bin_fill = dir.join("bin_fill");
    let bin_hit = dir.join("bin_hit");
    std::fs::write(&fl_path, src_v1).unwrap();

    // 1. Cold `--no-cache` build
    let r_cold = Command::new(flint_bin)
        .args(["build", fl_path.to_str().unwrap(), "--no-cache", "-o", bin_cold.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(r_cold.status.success(), "cold build failed: {}", String::from_utf8_lossy(&r_cold.stderr));

    // 2. Cached build (cold fill) -> MUST be 100% byte-identical to `--no-cache`!
    let r_fill = Command::new(flint_bin)
        .args(["build", fl_path.to_str().unwrap(), "-o", bin_fill.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(r_fill.status.success(), "fill build failed: {}", String::from_utf8_lossy(&r_fill.stderr));
    let bytes_cold = std::fs::read(&bin_cold).unwrap();
    let bytes_fill = std::fs::read(&bin_fill).unwrap();
    assert_eq!(bytes_cold, bytes_fill, "cached fill build must be byte-identical to --no-cache");

    // 3. Cached build (warm full hit) -> MUST hit `[cached]` and remain 100% byte-identical!
    let r_hit = Command::new(flint_bin)
        .args(["build", fl_path.to_str().unwrap(), "-o", bin_hit.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(r_hit.status.success());
    let hit_stdout = String::from_utf8_lossy(&r_hit.stdout);
    assert!(hit_stdout.contains("[cached]"), "expected full cache hit, got: {hit_stdout}");
    let bytes_hit = std::fs::read(&bin_hit).unwrap();
    assert_eq!(bytes_cold, bytes_hit, "warm cache hit must be byte-identical to --no-cache");

    // 4. Edit ONLY `helper_a` -> rebuild with cache vs `--no-cache`:
    //    MUST invalidate stale cache and produce a 100% byte-identical updated binary!
    let src_v2 = src_v1.replace("acc = acc * 3 + i + 7", "acc = acc * 5 + i + 13");
    std::fs::write(&fl_path, &src_v2).unwrap();
    let bin_v2_cold = dir.join("bin_v2_cold");
    let bin_v2_inc = dir.join("bin_v2_inc");

    let r_v2_inc = Command::new(flint_bin)
        .args(["build", fl_path.to_str().unwrap(), "-o", bin_v2_inc.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(r_v2_inc.status.success(), "inc v2 failed: {}", String::from_utf8_lossy(&r_v2_inc.stderr));
    let inc_stdout = String::from_utf8_lossy(&r_v2_inc.stdout);
    assert!(
        !inc_stdout.contains("[cached]"),
        "source edit must invalidate whole-program build cache, got: {inc_stdout}"
    );

    let r_v2_cold = Command::new(flint_bin)
        .args(["build", fl_path.to_str().unwrap(), "--no-cache", "-o", bin_v2_cold.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(r_v2_cold.status.success());
    assert_eq!(
        std::fs::read(&bin_v2_cold).unwrap(),
        std::fs::read(&bin_v2_inc).unwrap(),
        "partial per-function cached rebuild must be byte-identical to --no-cache"
    );

    // Execute both v1 and v2 binaries to confirm behavior updated accurately
    let out_v1 = Command::new(&bin_cold).output().unwrap();
    let out_v2 = Command::new(&bin_v2_inc).output().unwrap();
    assert!(out_v1.status.success() && out_v2.status.success());
    assert_ne!(out_v1.stdout, out_v2.stdout);

    // 5. Incremental `flint check`: cold fill -> warm `[cached]` hit -> 1-byte type-error invalidation!
    let c1 = Command::new(flint_bin)
        .args(["check", fl_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(c1.status.success());
    let c2 = Command::new(flint_bin)
        .args(["check", fl_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(c2.status.success());
    assert!(
        String::from_utf8_lossy(&c2.stdout).contains("[cached]"),
        "expected warm check cache hit, got: {}",
        String::from_utf8_lossy(&c2.stdout)
    );

    let src_bad = src_v2.replace("let a = helper_a(12)", "let a = helper_a(12, 99)");
    std::fs::write(&fl_path, &src_bad).unwrap();
    let c_bad = Command::new(flint_bin)
        .args(["check", fl_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!c_bad.status.success(), "1-byte edit with error MUST invalidate check cache!");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn predictable_inline_noinline_and_select() {
    // 1. `@inline` forces inlining of a loopy helper; `@noinline` prevents inlining of a 1-line leaf;
    //    `select(cond, a, b)` lowers to branchless `SsaInst::Select` (`csel` on ARM64) & runs identically on ARM64 + WASM32.
    let src = r#"
@inline
fn sum_up_to(n: u64) -> u64 {
  let mut acc: u64 = 0
  let mut i: u64 = 0
  while i < n {
    acc = acc + select((i & 1) == 0, i * 2, i + 3)
    i = i + 1
  }
  acc
}

@noinline
fn tiny_kept(x: u64) -> u64 {
  x + 1
}

fn tiny_auto(x: u64) -> u64 {
  x + 2
}

fn main() -> u64 {
  let a = sum_up_to(10)
  let b = tiny_kept(a)
  tiny_auto(b)
}
"#;
    let prog = parse(src).expect("parse predictable_inline");
    let checked = check(&prog).expect("check predictable_inline");
    let ssa = lower_to_ssa(&prog, &checked, 1).expect("ssa predictable_inline");

    let main_rep = ssa.fn_reports.get("main").expect("main report");
    assert!(
        main_rep.inlined_callees.contains_key("sum_up_to"),
        "@inline `sum_up_to` must be inlined into `main`: {main_rep:?}"
    );
    assert!(
        main_rep.inlined_callees.contains_key("tiny_auto"),
        "tiny leaf `tiny_auto` must auto-inline into `main`: {main_rep:?}"
    );
    assert!(
        main_rep.kept_calls.get("tiny_kept").is_some_and(|(_, r)| r == "@noinline"),
        "@noinline `tiny_kept` must NOT be inlined: {main_rep:?}"
    );

    let arm = flint_arm64::compile_ssa_arm64_with_asm(&ssa, "pred_inline").expect("arm64");
    assert!(
        arm.asm_listing.contains("csel "),
        "expected `select(...)` to emit ARM64 `csel`:\n{}",
        arm.asm_listing
    );
    let tmp = std::env::temp_dir();
    let bin = tmp.join(format!("flint_e2e_pred_inline_{}", std::process::id()));
    std::fs::write(&bin, &arm.binary).unwrap();
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    let out = Command::new(&bin).output().unwrap();
    let _ = std::fs::remove_file(&bin);
    assert!(out.status.success());
    // sum_{i=0..10} (even: i*2, odd: i+3) = (0+4+8+12+16) + (4+6+8+10+12) = 40 + 40 = 80; +1 +2 = 83
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "83");

    let wasm = compile_wasm(&ssa).expect("wasm32");
    let wp = tmp.join(format!("flint_e2e_pred_inline_{}.wasm", std::process::id()));
    std::fs::write(&wp, &wasm.wasm).unwrap();
    let wout = Command::new("node")
        .args([
            "-e",
            &format!(
                "const fs=require('fs'); WebAssembly.instantiate(fs.readFileSync({:?}), {{}}).then(r=>console.log(r.instance.exports.main().toString()));",
                wp
            ),
        ])
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&wp);
    assert!(wout.status.success(), "wasm failed: {}", String::from_utf8_lossy(&wout.stderr));
    assert_eq!(String::from_utf8_lossy(&wout.stdout).trim(), "83");

    // 2. `@inline` on a recursive function MUST be rejected with F201
    let rec_src = r#"
@inline
fn bad_rec(n: u64) -> u64 {
  if n == 0 { return 0 }
  bad_rec(n - 1) + 1
}
fn main() -> u64 { bad_rec(5) }
"#;
    let rp = parse(rec_src).expect("parse rec");
    let errs = check(&rp).expect_err("recursive @inline must fail");
    assert!(
        errs.iter().any(|d| d.code == "F201" && d.message.contains("recursive")),
        "expected recursive @inline F201 error, got: {errs:?}"
    );

    // 3. `@inline` + `@noinline` together MUST be rejected with F201
    let both_src = r#"
@inline
@noinline
fn bad_both(x: u64) -> u64 { x }
fn main() -> u64 { bad_both(1) }
"#;
    let bp = parse(both_src).expect("parse both");
    let errs = check(&bp).expect_err("conflicting @inline/@noinline must fail");
    assert!(
        errs.iter().any(|d| d.code == "F201" && d.message.contains("both")),
        "expected conflicting attr F201 error, got: {errs:?}"
    );
}

#[test]
fn fp_simd_arm64_wasm32_and_x86_avx_objdump_e2e() {
    // 1. Compile and execute `examples/bench_fp_simd.fl` on native ARM64 (0 Unsafe blocks!)
    let fp_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/bench_fp_simd.fl");
    let prog = load_program(&fp_path, None).expect("load bench_fp_simd");
    let checked = check(&prog).expect("check bench_fp_simd");
    assert_eq!(checked.unsafe_blocks, 0, "bench_fp_simd must have 0 Unsafe blocks");
    let ssa = lower_to_ssa(&prog, &checked, 1).expect("ssa bench_fp_simd");
    let arm = compile_ssa_arm64(&ssa, "bench_fp_simd").expect("arm64 bench_fp_simd");

    let tmp = std::env::temp_dir();
    let bin = tmp.join(format!("flint_e2e_fp_simd_{}", std::process::id()));
    std::fs::write(&bin, &arm.binary).unwrap();
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    let out = Command::new(&bin).output().unwrap();
    let _ = std::fs::remove_file(&bin);
    assert!(out.status.success(), "bench_fp_simd failed: {:?}", out.status);
    let lines: Vec<u64> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|l| l.trim().parse::<u64>().unwrap())
        .collect();
    assert_eq!(lines.len(), 4, "expected 4 lines from bench_fp_simd, got {lines:?}");
    let f_scalar = f32::from_bits(lines[0] as u32);
    let f_simd = f32::from_bits(lines[1] as u32);
    let rel_err = (f_scalar - f_simd).abs() / f_scalar.abs().max(1.0);
    assert!(
        f_scalar.is_finite() && f_simd.is_finite() && rel_err < 1e-3,
        "scalar ({f_scalar}) and NEON f32x4 ({f_simd}) RMSNorm+MatVec results diverged (rel_err={rel_err})!"
    );

    // 2. Compile `examples/avx_kernels.fl` to Linux x86-64 ELF64 and verify AVX2 + AVX-512 via `/usr/bin/objdump`!
    let avx_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/avx_kernels.fl");
    let aprog = load_program(&avx_path, None).expect("load avx_kernels");
    let achecked = check(&aprog).expect("check avx_kernels");
    assert_eq!(achecked.unsafe_blocks, 0, "avx_kernels must have 0 Unsafe blocks");
    let assa = lower_to_ssa(&aprog, &achecked, 1).expect("ssa avx_kernels");
    let elf = flint_x86_64::compile_ssa_x86_64(&assa).expect("x86_64 avx_kernels");
    let elf_p = tmp.join(format!("flint_e2e_avx_kernels_{}.elf", std::process::id()));
    std::fs::write(&elf_p, &elf.binary).unwrap();

    let od = Command::new("/usr/bin/objdump")
        .args(["-d", "--arch-name=x86-64", elf_p.to_str().unwrap()])
        .output()
        .expect("run /usr/bin/objdump");
    let _ = std::fs::remove_file(&elf_p);
    assert!(od.status.success(), "objdump failed: {}", String::from_utf8_lossy(&od.stderr));
    let dis = String::from_utf8_lossy(&od.stdout);
    for bad in ["<unknown>", ".byte", "(bad)"] {
        assert!(!dis.contains(bad), "invalid x86-64 encoding `{bad}` in avx_kernels.fl:\n{dis}");
    }
    for req in [
        "vfmadd231ps",
        "vfmadd231pd",
        "ymm",
        "zmm",
        "vpcmpeqb",
        "vpmovmskb",
        "k1",
        "kmovq",
        "popcnt",
        "vzeroupper",
    ] {
        assert!(dis.contains(req), "expected `{req}` in x86-64 AVX2/AVX-512 disassembly:\n{dis}");
    }
}

#[test]
fn x86_64_linux_live_packages_and_avx2_e2e() {
    let has_linux_x64 = cfg!(all(target_os = "linux", target_arch = "x86_64"))
        || Command::new("docker")
            .args(["info", "--format", "{{.ServerVersion}}"])
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
    if !has_linux_x64 {
        eprintln!("skipping x86_64_linux_live_packages_and_avx2_e2e (Docker not running)");
        return;
    }

    let work_dir = std::env::temp_dir().join(format!("flint_e2e_x64_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work_dir);
    std::fs::create_dir_all(&work_dir).unwrap();

    // 1. Live AVX2 + FMA3 kernel (`f32x8`, `f64x4`, `u8x32`) + 9-arg SysV stack overflow call
    let avx2_src = r#"
fn sum9(a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64, a7: u64, a8: u64) -> u64 {
  a0 + a1 * 2 + a2 * 3 + a3 * 4 + a4 * 5 + a5 * 6 + a6 * 7 + a7 * 8 + a8 * 9
}
fn dot_f32x8(a: Slice<f32>, b: Slice<f32>, n: usize) -> f32 {
  let mut acc = f32x8::splat(0.0)
  let mut i: usize = 0
  while i + 8 <= n && i + 8 <= a.len && i + 8 <= b.len {
    acc = acc.fma(f32x8::load(a, i), f32x8::load(b, i))
    i = i + 8
  }
  acc.hsum()
}
fn dot_f64x4(a: Slice<f64>, b: Slice<f64>, n: usize) -> f64 {
  let mut acc = f64x4::splat(0.0)
  let mut i: usize = 0
  while i + 4 <= n && i + 4 <= a.len && i + 4 <= b.len {
    acc = acc.fma(f64x4::load(a, i), f64x4::load(b, i))
    i = i + 4
  }
  acc.hsum()
}
fn count_u8x32(xs: Slice<u8>, needle: u8) -> usize {
  let v = u8x32::splat(needle)
  let mut tot: usize = 0
  let mut i: usize = 0
  while i + 32 <= xs.len {
    tot = tot + u8x32::load(xs, i).count_eq(v)
    i = i + 32
  }
  tot
}
fn main() with { Alloc, Fs } {
  let mut a32 = BufF32::zeros(64)
  let mut b32 = BufF32::zeros(64)
  let mut a64 = BufF64::zeros(32)
  let mut b64 = BufF64::zeros(32)
  let mut raw = BufU8::zeros(128)
  for i in 0..a32.len {
    a32[i] = (i as f32) * 0.5f32
    if i < b32.len { b32[i] = 1.0f32 }
  }
  for i in 0..a64.len {
    a64[i] = (i as f64) * 0.25
    if i < b64.len { b64[i] = 2.0 }
  }
  for i in 0..raw.len {
    raw[i] = select((i & 7) == 0, 10, 65)
  }
  let s = dot_f32x8(a32.as_slice(), b32.as_slice(), 64)
  let d = dot_f64x4(a64.as_slice(), b64.as_slice(), 32)
  let c = count_u8x32(raw.as_slice(), 10)
  let k = sum9(1, 2, 3, 4, 5, 6, 7, 8, 9)
  a32.free(); b32.free(); a64.free(); b64.free(); raw.free()
  Fs.print_u64(f32_to_bits(s))
  Fs.print_u64(f64_to_bits(d))
  Fs.print_u64(c)
  Fs.print_u64(k)
}
"#;
    let ap = parse(avx2_src).expect("parse avx2");
    let ac = check(&ap).expect("check avx2");
    let assa = lower_to_ssa(&ap, &ac, 1).expect("ssa avx2");
    let aelf = flint_x86_64::compile_ssa_x86_64(&assa).expect("x64 avx2");
    let avx_bin = work_dir.join("avx2_e2e");
    std::fs::write(&avx_bin, &aelf.binary).unwrap();
    std::fs::set_permissions(&avx_bin, std::fs::Permissions::from_mode(0o755)).unwrap();

    // 2. Compile full package test to Linux x86-64 ELF64
    let td_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/packages_test.fl");
    let td_prog = load_program(&td_path, None).expect("load package test");
    let td_chk = check(&td_prog).expect("check package test");
    let td_ssa = flint_ir::lower_to_ssa_with_tests(&td_prog, &td_chk, 1).expect("ssa td test");
    let td_elf = flint_x86_64::compile_ssa_x86_64(&td_ssa).expect("x64 td test");
    let td_bin = work_dir.join("td_e2e");
    std::fs::write(&td_bin, &td_elf.binary).unwrap();
    std::fs::set_permissions(&td_bin, std::fs::Permissions::from_mode(0o755)).unwrap();

    let run = if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        Command::new("sh")
            .args([
                "-c",
                &format!(
                    "{}/avx2_e2e && {}/td_e2e",
                    work_dir.display(),
                    work_dir.display()
                ),
            ])
            .output()
            .expect("run native linux x64 e2e")
    } else {
        Command::new("docker")
            .args([
                "run",
                "--rm",
                "--platform",
                "linux/amd64",
                "-v",
                &format!("{}:/work:ro", work_dir.display()),
                "debian:bookworm-slim",
                "sh",
                "-c",
                "/work/avx2_e2e && /work/td_e2e",
            ])
            .output()
            .expect("run docker linux x64 e2e")
    };
    let _ = std::fs::remove_dir_all(&work_dir);
    assert!(
        run.status.success(),
        "live x86-64 e2e failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let out = String::from_utf8_lossy(&run.stdout);
    let lines: Vec<&str> = out.lines().map(str::trim).collect();
    assert_eq!(
        lines,
        vec!["1148977152", "4642929740842270720", "16", "285", "1"],
        "unexpected live x86-64 AVX2 + packages output: {lines:?}"
    );
}

#[test]
fn staticlib_c_abi_clang_rustc_and_x86_64_et_rel_e2e() {
    let flint_bin = env!("CARGO_BIN_EXE_flint");
    let dir = std::env::temp_dir().join(format!("flint_e2e_staticlib_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Library A: value structs, slices, narrow scalars (`u8`/`u32`/`bool`), floats, rodata,
    // and an internal helper named `internal_mix` (intentionally duplicated in Library B!).
    let lib_a_src = r#"
struct Vec2Stats {
  count: u64,
  checksum: u64,
  scale: f64,
}

fn internal_mix(x: u64) -> u64 {
  let tag: Slice<u8> = "flint-lib-a"
  let mut acc = x * 3 + tag.len
  let idx: usize = 0
  if idx < tag.len {
    acc = acc + (tag[idx] as u64)
  }
  acc
}

@export fn lib_a_eval(xs: Slice<u8>, k: u8, mask: u32, flag: bool, gain: f64) -> Vec2Stats {
  let mut sum: u64 = 0
  for i in 0..xs.len {
    sum = sum + (xs[i] as u64) * ((k as u64) + 1)
  }
  if flag {
    sum = sum + (mask as u64)
  }
  Vec2Stats {
    count: xs.len,
    checksum: internal_mix(sum),
    scale: gain * 2.5,
  }
}

@export fn lib_a_dot_f32(a: Slice<f32>, b: Slice<f32>) -> f32 {
  let mut acc: f32 = 0.0
  let mut n = a.len
  if b.len < n {
    n = b.len
  }
  for i in 0..n {
    if i < a.len && i < b.len {
      acc = acc + a[i] * b[i]
    }
  }
  acc
}
"#;

    // Library B: opaque linear handle containing `Buf<u64>` + `Buf<u8>` (`Alloc`),
    // rodata, and an identically-named internal helper `internal_mix`!
    let lib_b_src = r#"
linear struct AccumHandle {
  nums: Buf<u64>,
  bytes: Buf<u8>,
  seed: u64,
}

fn internal_mix(x: u64) -> u64 {
  let tag = "flint-lib-b-different"
  x * 7 + tag.len
}

@export fn lib_b_new(seed: u64) -> AccumHandle {
  provide { Alloc } {
    let nums = BufU64::new()
    let bytes = BufU8::new()
    AccumHandle { nums: nums, bytes: bytes, seed: seed }
  }
}

@export fn lib_b_push(inout h: AccumHandle, val: u64, chunk: Slice<u8>) {
  provide { Alloc } {
    h.nums.push(val)
    h.bytes.extend_slice(chunk)
  }
}

@export fn lib_b_digest(h: AccumHandle) -> u64 {
  let mut acc = h.seed
  for i in 0..h.nums.len {
    acc = acc + h.nums[i] * 13
  }
  for i in 0..h.bytes.len {
    acc = acc + (h.bytes[i] as u64)
  }
  internal_mix(acc)
}

@export fn lib_b_free(move h: AccumHandle) {
  provide { Alloc } {
    h.nums.free()
    h.bytes.free()
    consume(move h)
  }
}
"#;

    let a_fl = dir.join("flint_a.fl");
    let b_fl = dir.join("flint_b.fl");
    std::fs::write(&a_fl, lib_a_src).unwrap();
    std::fs::write(&b_fl, lib_b_src).unwrap();

    // 1. Build BOTH libraries as macOS ARM64 static libraries (`.a` + auto `.h`) AND `.o`
    let lib_a_a = dir.join("libflint_a.a");
    let lib_b_a = dir.join("libflint_b.a");
    let lib_a_h = dir.join("libflint_a.h");
    let lib_b_h = dir.join("libflint_b.h");
    let lib_a_o = dir.join("flint_a.o");

    for (args, desc) in [
        (
            vec!["build", a_fl.to_str().unwrap(), "--emit", "staticlib", "-o", lib_a_a.to_str().unwrap()],
            "build libflint_a.a",
        ),
        (
            vec!["build", b_fl.to_str().unwrap(), "--emit", "staticlib", "-o", lib_b_a.to_str().unwrap()],
            "build libflint_b.a",
        ),
        (
            vec!["build", a_fl.to_str().unwrap(), "--emit", "obj", "-o", lib_a_o.to_str().unwrap()],
            "build flint_a.o",
        ),
    ] {
        let out = Command::new(flint_bin).args(&args).output().expect(desc);
        assert!(
            out.status.success(),
            "{desc} failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
    assert!(lib_a_h.exists() && lib_b_h.exists(), "auto-generated .h headers must exist");
    let hdr_b = std::fs::read_to_string(&lib_b_h).unwrap();
    assert!(hdr_b.contains("uint64_t _opaque["), "linear handle must be opaque in C header:\n{hdr_b}");

    // Compute exact expected results independently in Rust
    let msg: &[u8] = b"hello_flint_abi";
    let mut sum_a: u64 = 0;
    for &b in msg {
        sum_a += (b as u64) * (5u64 + 1);
    }
    sum_a += 1000; // flag == true, mask == 1000
    let exp_checksum = sum_a * 3 + 11 + (b'f' as u64);
    let exp_count = msg.len() as u64;
    let exp_scale = 3.25f64 * 2.5f64;
    let exp_dot: f32 = 1.5 * 2.0 + (-4.0) * 0.5 + 3.0 * 3.0; // 3.0 - 2.0 + 9.0 = 10.0

    let mut acc_b: u64 = 42;
    acc_b += 10 * 13 + 25 * 13;
    for &b in b"abcXYZ" {
        acc_b += b as u64;
    }
    let exp_digest = acc_b * 7 + 21;

    // 2. Link BOTH `.a` archives into a `clang -O2` C harness using the auto-generated `.h` headers!
    let c_host = dir.join("host.c");
    let c_exe = dir.join("host_c");
    std::fs::write(
        &c_host,
        r#"
#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include "libflint_a.h"
#include "libflint_b.h"

int main(void) {
    const uint8_t msg[] = "hello_flint_abi";
    Vec2Stats st;
    lib_a_eval(&st, msg, sizeof(msg) - 1, 5, 1000, true, 3.25);

    const float va[3] = { 1.5f, -4.0f, 3.0f };
    const float vb[3] = { 2.0f,  0.5f, 3.0f };
    float dot = lib_a_dot_f32(va, 3, vb, 3);

    AccumHandle h;
    lib_b_new(&h, 42);
    lib_b_push(&h, 10, (const uint8_t*)"abc", 3);
    lib_b_push(&h, 25, (const uint8_t*)"XYZ", 3);
    uint64_t dig = lib_b_digest(&h);
    lib_b_free(&h);

    printf("%llu %llu %.4f %.4f %llu\n",
           (unsigned long long)st.count,
           (unsigned long long)st.checksum,
           st.scale,
           (double)dot,
           (unsigned long long)dig);
    return 0;
}
"#,
    )
    .unwrap();

    let cc = Command::new("clang")
        .args([
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            dir.to_str().unwrap(),
            c_host.to_str().unwrap(),
            lib_a_a.to_str().unwrap(),
            lib_b_a.to_str().unwrap(),
            "-o",
            c_exe.to_str().unwrap(),
        ])
        .output()
        .expect("clang link flint staticlibs");
    assert!(
        cc.status.success(),
        "clang link failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&cc.stdout),
        String::from_utf8_lossy(&cc.stderr)
    );
    let c_run = Command::new(&c_exe).output().expect("run clang host");
    assert!(c_run.status.success(), "clang host exited {:?}", c_run.status);
    let exp_line = format!("{exp_count} {exp_checksum} {exp_scale:.4} {exp_dot:.4} {exp_digest}");
    assert_eq!(
        String::from_utf8_lossy(&c_run.stdout).trim(),
        exp_line,
        "C host parity mismatch!"
    );

    // 3. Link BOTH `.a` archives into a `rustc -O` Rust binary via `extern "C"`!
    let rs_host = dir.join("host.rs");
    let rs_exe = dir.join("host_rs");
    std::fs::write(
        &rs_host,
        r#"
#[repr(C)]
struct Vec2Stats {
    count: u64,
    checksum: u64,
    scale: f64,
}

#[repr(C)]
struct AccumHandle {
    _opaque: [u64; 7],
}

unsafe extern "C" {
    fn lib_a_eval(
        out_ret: *mut Vec2Stats,
        xs_ptr: *const u8,
        xs_len: usize,
        k: u8,
        mask: u32,
        flag: bool,
        gain: f64,
    );
    fn lib_a_dot_f32(a_ptr: *const f32, a_len: usize, b_ptr: *const f32, b_len: usize) -> f32;
    fn lib_b_new(out_ret: *mut AccumHandle, seed: u64);
    fn lib_b_push(h: *mut AccumHandle, val: u64, chunk_ptr: *const u8, chunk_len: usize);
    fn lib_b_digest(h: *const AccumHandle) -> u64;
    fn lib_b_free(h: *mut AccumHandle);
}

fn main() {
    let msg = b"hello_flint_abi";
    let mut st = Vec2Stats { count: 0, checksum: 0, scale: 0.0 };
    unsafe {
        lib_a_eval(&mut st, msg.as_ptr(), msg.len(), 5, 1000, true, 3.25);
    }
    let va = [1.5f32, -4.0, 3.0];
    let vb = [2.0f32, 0.5, 3.0];
    let dot = unsafe { lib_a_dot_f32(va.as_ptr(), va.len(), vb.as_ptr(), vb.len()) };

    let mut h = AccumHandle { _opaque: [0; 7] };
    let dig = unsafe {
        lib_b_new(&mut h, 42);
        lib_b_push(&mut h, 10, b"abc".as_ptr(), 3);
        lib_b_push(&mut h, 25, b"XYZ".as_ptr(), 3);
        let d = lib_b_digest(&h);
        lib_b_free(&mut h);
        d
    };
    println!("{} {} {:.4} {:.4} {}", st.count, st.checksum, st.scale, dot as f64, dig);
}
"#,
    )
    .unwrap();

    let rc = Command::new("rustc")
        .args([
            "--edition=2024",
            "-O",
            rs_host.to_str().unwrap(),
            "-L",
            &format!("native={}", dir.display()),
            "-l",
            "static=flint_a",
            "-l",
            "static=flint_b",
            "-o",
            rs_exe.to_str().unwrap(),
        ])
        .output()
        .expect("rustc link flint staticlibs");
    assert!(
        rc.status.success(),
        "rustc link failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&rc.stdout),
        String::from_utf8_lossy(&rc.stderr)
    );
    let rs_run = Command::new(&rs_exe).output().expect("run rustc host");
    assert!(rs_run.status.success(), "rustc host exited {:?}", rs_run.status);
    assert_eq!(
        String::from_utf8_lossy(&rs_run.stdout).trim(),
        exp_line,
        "Rust host parity mismatch!"
    );

    // 4. Emit Linux x86-64 `ET_REL` `.o` and SysV `.a` for BOTH libraries and validate
    //    ELF64 relocations, symbol visibility (`STB_GLOBAL` vs `STB_LOCAL`), and machine code!
    let x64_a_o = dir.join("flint_a_x64.o");
    let x64_a_a = dir.join("libflint_a_x64.a");
    let x64_b_a = dir.join("libflint_b_x64.a");
    for (args, desc) in [
        (
            vec!["build", a_fl.to_str().unwrap(), "--target", "x86_64-linux", "--emit", "obj", "-o", x64_a_o.to_str().unwrap()],
            "build x64 flint_a.o",
        ),
        (
            vec!["build", a_fl.to_str().unwrap(), "--target", "x86_64-linux", "--emit", "staticlib", "-o", x64_a_a.to_str().unwrap()],
            "build x64 libflint_a.a",
        ),
        (
            vec!["build", b_fl.to_str().unwrap(), "--target", "x86_64-linux", "--emit", "staticlib", "-o", x64_b_a.to_str().unwrap()],
            "build x64 libflint_b.a",
        ),
    ] {
        let out = Command::new(flint_bin).args(&args).output().expect(desc);
        assert!(
            out.status.success(),
            "{desc} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // Verify ELF64 ET_REL header, relocations, and symbols via `file` + `/usr/bin/objdump`
    let f_out = Command::new("file").arg(&x64_a_o).output().expect("file x64 .o");
    let f_desc = String::from_utf8_lossy(&f_out.stdout);
    assert!(
        f_desc.contains("ELF 64-bit LSB relocatable") && f_desc.contains("x86-64"),
        "unexpected x64 .o file type: {f_desc}"
    );
    let obj_out = Command::new("/usr/bin/objdump")
        .args(["-d", "-r", "-t", "--arch-name=x86-64"])
        .arg(&x64_a_o)
        .output()
        .expect("objdump x64 .o");
    assert!(obj_out.status.success());
    let dump = String::from_utf8_lossy(&obj_out.stdout);
    assert!(dump.contains("lib_a_eval") && dump.contains("lib_a_dot_f32"), "missing exported symbols:\n{dump}");
    assert!(dump.contains("R_X86_64_PC32"), "expected .rodata PC32 relocation:\n{dump}");
    for line in dump.lines() {
        assert!(!line.contains("<unknown>") && !line.contains("(bad)"), "bad x64 disasm: {line}");
    }
    // Check SysV archive magic + `/` symbol table
    let ar_bytes = std::fs::read(&x64_b_a).unwrap();
    assert_eq!(&ar_bytes[0..8], b"!<arch>\n");
    assert_eq!(&ar_bytes[8..24], b"/               ");

    // Link BOTH Linux x86-64 SysV `.a` archives together into an x86-64 ELF64 `.so` via `rust-lld`
    // (proving zero symbol collisions on duplicate `internal_mix` + valid `ET_REL` relocations + `/` index).
    if let Ok(sr) = Command::new("rustc").args(["--print", "sysroot"]).output() {
        let sysroot = String::from_utf8_lossy(&sr.stdout).trim().to_string();
        let host_triple = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            "aarch64-apple-darwin"
        } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            "x86_64-unknown-linux-gnu"
        } else {
            ""
        };
        let lld = std::path::PathBuf::from(sysroot)
            .join("lib/rustlib")
            .join(host_triple)
            .join("bin/rust-lld");
        if lld.exists() {
            let so_path = dir.join("combined_x64.so");
            let lld_out = Command::new(&lld)
                .args([
                    "-flavor",
                    "gnu",
                    "-m",
                    "elf_x86_64",
                    "-shared",
                    "--whole-archive",
                    x64_a_a.to_str().unwrap(),
                    x64_b_a.to_str().unwrap(),
                    "--no-whole-archive",
                    "-o",
                    so_path.to_str().unwrap(),
                ])
                .output()
                .expect("rust-lld link x64 staticlibs");
            assert!(
                lld_out.status.success(),
                "rust-lld failed linking Linux x86-64 staticlibs:\n{}",
                String::from_utf8_lossy(&lld_out.stderr)
            );
            let sym_out = Command::new("/usr/bin/objdump")
                .args(["-T", so_path.to_str().unwrap()])
                .output()
                .expect("objdump -T x64 .so");
            let syms = String::from_utf8_lossy(&sym_out.stdout);
            for exp in ["lib_a_eval", "lib_a_dot_f32", "lib_b_new", "lib_b_push", "lib_b_digest", "lib_b_free"] {
                assert!(syms.contains(exp), "missing dynamic export `{exp}` in linked x64 .so:\n{syms}");
            }
            assert!(
                !syms.contains("internal_mix"),
                "internal helper must stay local, not leaked to .dynsym:\n{syms}"
            );
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn typed_buf_struct_enum_and_slice_view_safety_e2e() {
    let tmp = std::env::temp_dir();

    // 1. Negative controls: linear/view in Buf, slice in linear struct, dangling view return, invalidated view use, push type mismatch
    let neg_cases: &[(&str, &str, &str)] = &[
        (
            "buf_of_linear_zeros_rejected",
            r#"
linear struct Owned { b: Buf<u8> }
fn main() -> u64 with { Alloc } {
  let mut v = Buf<Owned>::zeros(4)
  v.free()
  0
}
"#,
            "F222",
        ),
        (
            "buf_of_linear_unfreed_rejected",
            r#"
linear struct Owned { b: Buf<u8> }
fn main() -> u64 with { Alloc } {
  let mut v = Buf<Owned>::new()
  0
}
"#,
            "F222",
        ),
        (
            "buf_of_view_struct_rejected",
            r#"
struct View { s: Slice<u8> }
fn main() -> u64 with { Alloc } {
  let mut v = Buf<View>::new()
  v.free()
  0
}
"#,
            "F222",
        ),
        (
            "linear_struct_with_slice_field_rejected",
            r#"
linear struct BadOwner {
  buf: Buf<u8>,
  view: Slice<u8>,
}
fn main() -> u64 { 0 }
"#,
            "F222",
        ),
        (
            "dangling_view_return_rejected",
            r#"
struct Split { head: Slice<u8>, tail: Slice<u8> }
fn bad_return() -> Split with { Alloc } {
  let mut b = BufU8::new()
  b.extend_slice("hello")
  let res = Split { head: b.as_slice(), tail: "" }
  b.free()
  res
}
fn main() -> u64 { 0 }
"#,
            "F223",
        ),
        (
            "view_invalidated_by_buf_push_rejected",
            r#"
struct View { s: Slice<u8> }
fn main() -> u64 with { Alloc } {
  let mut b = BufU8::new()
  b.extend_slice("hi")
  let v = View { s: b.as_slice() }
  b.push(b'!')
  let n = v.s.len
  b.free()
  n
}
"#,
            "F223",
        ),
        (
            "typed_buf_push_mismatch_rejected",
            r#"
struct Point { x: u64, y: u64 }
fn main() -> u64 with { Alloc } {
  let mut pts = Buf<Point>::new()
  pts.push(42)
  pts.free()
  0
}
"#,
            "F201",
        ),
    ];

    for (name, src, want_code) in neg_cases {
        let p = parse(src).unwrap_or_else(|e| panic!("neg `{name}` parse failed: {e:?}"));
        let errs = check(&p).expect_err(&format!("neg `{name}` should have failed with {want_code}"));
        assert!(
            errs.iter().any(|d| d.code == *want_code),
            "neg `{name}` expected `{want_code}`, got: {errs:?}"
        );
    }

    // 2. Positive test: Buf<Struct> + Buf<Enum> + view struct Slice<u8> fields + std/arena.fl SymArena
    //    Executed live on ARM64, WASM32, and Linux x86-64!
    let pos_path = tmp.join(format!("flint_e2e_p1_1_{}.fl", std::process::id()));
    let repo_root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let arena_path = repo_root.join("std/arena.fl");
    let pos_src = format!(
        r#"
use "{arena}"

struct AstNode {{
  kind: u64,
  lhs: u32,
  rhs: u32,
  weight: f64,
}}

enum IrTok {{
  Add,
  Imm(u64),
  Reg(u64),
}}

struct PairView {{
  left: Slice<u8>,
  right: Slice<u8>,
  sep_pos: usize,
}}

fn split_at_colon(s: Slice<u8>) -> PairView {{
  let mut i: usize = 0
  while i < s.len {{
    if s[i] == b':' {{
      return PairView {{
        left: s[0..i],
        right: s[i + 1..s.len],
        sep_pos: i,
      }}
    }}
    i = i + 1
  }}
  PairView {{ left: s, right: "", sep_pos: s.len }}
}}

fn sum_node(n: AstNode) -> u64 {{
  n.kind * 100 + (n.lhs as u64) * 10 + (n.rhs as u64) + (n.weight as u64)
}}

@export fn main() -> u64 {{
  provide {{ Alloc }} {{
    // A. Typed Buf<AstNode> with push, growth, index read/write, direct `.field`, pop, resize
    let mut nodes = Buf<AstNode>::with_cap(2)
    for i in 0..12 {{
      nodes.push(AstNode {{
        kind: i + 1,
        lhs: (i * 2) as u32,
        rhs: (i * 3 + 1) as u32,
        weight: (i as f64) + 2.0,
      }})
    }}
    let idx3: usize = 3
    if idx3 < nodes.len {{
      nodes[idx3] = AstNode {{ kind: 9, lhs: 4, rhs: 5, weight: 7.0 }}
    }}
    let mut node_acc: u64 = 0
    for i in 0..nodes.len {{
      let direct_k = nodes[i].kind
      let cur = nodes[i]
      node_acc = node_acc + direct_k + sum_node(cur)
    }}
    let popped = nodes.pop()
    node_acc = node_acc + popped.kind * 1000
    nodes.resize(14, AstNode {{ kind: 2, lhs: 1, rhs: 1, weight: 3.0 }})
    for i in 0..nodes.len {{
      node_acc = node_acc + nodes[i].lhs as u64
    }}
    nodes.free()

    // B. Typed Buf<IrTok> enum collection
    let mut toks = Buf<IrTok>::new()
    toks.push(IrTok::Add)
    toks.push(IrTok::Imm(42))
    toks.push(IrTok::Reg(7))
    let idx1: usize = 1
    if idx1 < toks.len {{
      toks[idx1] = IrTok::Imm(99)
    }}
    let mut tok_acc: u64 = 0
    for i in 0..toks.len {{
      let tk = toks[i]
      let v = match tk {{
        IrTok::Add => 1,
        IrTok::Imm(x) => x * 2,
        IrTok::Reg(r) => r * 10,
      }}
      tok_acc = tok_acc + v
    }}
    let last_tok = toks.pop()
    let last_v = match last_tok {{
      IrTok::Add => 1,
      IrTok::Imm(x) => x,
      IrTok::Reg(r) => r,
    }}
    toks.free()

    // C. Borrowed Slice<u8> fields in PairView struct (0 Unsafe)
    let pv = split_at_colon("alpha:omega")
    let mut view_acc: u64 = pv.left.len * 100 + pv.right.len * 10 + pv.sep_pos
    let z: usize = 0
    if z < pv.left.len && z < pv.right.len {{
      view_acc = view_acc + (pv.left[z] as u64) + (pv.right[z] as u64)
    }}

    // D. std/arena.fl SymArena using inline Buf<SymSlot> + Buf<SymMeta> across rehashes
    let mut arena = sym_arena_new(16)
    let id_a = sym_arena_intern(inout arena, "fn_alpha")
    let id_b = sym_arena_intern(inout arena, "fn_beta")
    let id_a2 = sym_arena_intern(inout arena, "fn_alpha")
    let mut extra_ok: u64 = 0
    if id_a == id_a2 && id_a != id_b {{
      extra_ok = 1
    }}
    let s_b = sym_arena_get(arena, id_b)
    let lu_b = sym_arena_lookup(arena, "fn_beta")
    let lu_miss = sym_arena_lookup(arena, "missing_sym")
    let mut arena_acc: u64 = extra_ok * 1000 + s_b.len * 10 + lu_b
    if lu_miss == 0xFFFF_FFFF_FFFF_FFFF {{
      arena_acc = arena_acc + 77
    }}
    sym_arena_free(move arena)

    node_acc + tok_acc + last_v + view_acc + arena_acc
  }}
}}
"#,
        arena = arena_path.display()
    );
    std::fs::write(&pos_path, &pos_src).unwrap();

    let prog = load_program(&pos_path, None).expect("load p1_1 pos");
    let _ = std::fs::remove_file(&pos_path);
    let chk = check(&prog).expect("check p1_1 pos");
    assert_eq!(chk.unsafe_blocks, 0, "P1-1 positive test must use 0 Unsafe blocks");
    let ssa = lower_to_ssa(&prog, &chk, 1).expect("ssa p1_1 pos");

    // Run ARM64
    let arm = compile_ssa_arm64(&ssa, "p1_1_arm64").expect("arm64 p1_1");
    let arm_bin = tmp.join(format!("flint_e2e_p1_1_arm64_{}", std::process::id()));
    std::fs::write(&arm_bin, &arm.binary).unwrap();
    std::fs::set_permissions(&arm_bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    let arm_out = Command::new(&arm_bin).output().expect("run arm64 p1_1");
    let _ = std::fs::remove_file(&arm_bin);
    assert!(arm_out.status.success(), "arm64 p1_1 failed: {:?}", arm_out.status);
    let arm_val = String::from_utf8_lossy(&arm_out.stdout).trim().to_string();

    // Run WASM32
    let wasm = compile_wasm(&ssa).expect("wasm p1_1");
    let wp = tmp.join(format!("flint_e2e_p1_1_{}.wasm", std::process::id()));
    let jp = tmp.join(format!("flint_e2e_p1_1_{}.mjs", std::process::id()));
    std::fs::write(&wp, &wasm.wasm).unwrap();
    std::fs::write(
        &jp,
        format!(
            "import fs from 'node:fs';\nconst {{ instance }} = await WebAssembly.instantiate(fs.readFileSync({:?}));\nconsole.log(instance.exports.main().toString());\n",
            wp.to_str().unwrap()
        ),
    )
    .unwrap();
    let wout = Command::new("node").arg(&jp).output().expect("run node p1_1");
    let _ = std::fs::remove_file(&wp);
    let _ = std::fs::remove_file(&jp);
    assert!(wout.status.success(), "wasm p1_1 failed: {}", String::from_utf8_lossy(&wout.stderr));
    let wasm_val = String::from_utf8_lossy(&wout.stdout).trim().to_string();
    assert_eq!(arm_val, wasm_val, "ARM64 vs WASM32 mismatch on P1-1");

    // Run live Linux x86-64 (via Docker or native Linux)
    let x64 = flint_x86_64::compile_ssa_x86_64(&ssa).expect("x64 p1_1");
    if Command::new("docker").args(["info", "--format", "{{.ServerVersion}}"]).output().is_ok_and(|o| o.status.success()) {
        let xdir = tmp.join(format!("flint_e2e_p1_1_x64_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&xdir);
        std::fs::create_dir_all(&xdir).unwrap();
        let xbin = xdir.join("p1_1");
        std::fs::write(&xbin, &x64.binary).unwrap();
        std::fs::set_permissions(&xbin, std::fs::Permissions::from_mode(0o755)).unwrap();
        let xout = Command::new("docker")
            .args([
                "run", "--rm", "--platform", "linux/amd64",
                "-v", &format!("{}:/work:ro", xdir.display()),
                "debian:bookworm-slim", "/work/p1_1",
            ])
            .output()
            .expect("run docker x64 p1_1");
        let _ = std::fs::remove_dir_all(&xdir);
        assert!(xout.status.success(), "x64 p1_1 failed: {}", String::from_utf8_lossy(&xout.stderr));
        let x64_val = String::from_utf8_lossy(&xout.stdout).trim().to_string();
        assert_eq!(arm_val, x64_val, "ARM64 vs Linux x86-64 mismatch on P1-1");
    }
}

#[test]
fn general_ffi_posix_net_kqueue_epoll_and_thread_e2e() {
    // 1. Negative controls: Ffi/Net/Thread effects must be enforced (`F210`)
    for (name, src) in [
        (
            "ffi_without_effect",
            r#"
fn main() -> u64 {
  Ffi.dlopen("libm.so.6", 1)
}
"#,
        ),
        (
            "extern_net_without_effect",
            r#"
@link_name("socket")
extern "C" fn c_socket(d: u32, t: u32, p: u32) -> i64 with { Net }
fn main() -> u64 {
  c_socket(2, 1, 0) as u64
}
"#,
        ),
        (
            "extern_thread_without_effect",
            r#"
@link_name("pthread_mutex_destroy")
extern "C" fn c_mtx_destroy(p: u64) -> i64 with { Thread }
fn main() -> u64 {
  c_mtx_destroy(0) as u64
}
"#,
        ),
    ] {
        let p = parse(src).unwrap_or_else(|e| panic!("neg `{name}` parse failed: {e:?}"));
        let errs = check(&p).expect_err(&format!("neg `{name}` should fail F210"));
        assert!(
            errs.iter().any(|d| d.code == "F210"),
            "neg `{name}` expected F210, got: {errs:?}"
        );
    }

    // 2. Live program exercising `extern "C"`, `Ffi.dlopen`/`dlsym`/`call1_f64`/`dlclose`,
    //    `std/net.fl` TCP loopback + `poll` + `kqueue`/`epoll`, and `std/thread.fl` Mutex + CondVar (`0` Unsafe).
    let tmp = std::env::temp_dir();
    let repo_root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let net_path = repo_root.join("std/net.fl");
    let thread_path = repo_root.join("std/thread.fl");
    let bytes_path = repo_root.join("std/bytes.fl");

    let src_path = tmp.join(format!("flint_e2e_p2_1_{}.fl", std::process::id()));
    let src = format!(
        r#"
use "{net}"
use "{thread}"
use "{bytes}"

@link_name("strlen")
extern "C" fn c_strlen(s: u64) -> usize with {{ Ffi }}

@export fn main() -> u64 {{
  provide {{ Alloc, Ffi, Net, Thread }} {{
    // A. Direct `extern "C"` call (`strlen`)
    let slen = c_strlen(Ffi.slice_ptr("hello_c_ffi"))

    // B. Dynamic `Ffi.dlopen` + `Ffi.dlsym` + `Ffi.call1_f64` (`cos(0.0) == 1.0`)
    let mut lib_h: u64 = 0
    if Os.is_macos() {{
      lib_h = Ffi.dlopen("/usr/lib/libSystem.B.dylib", 1)
    }} else {{
      lib_h = Ffi.dlopen("libm.so.6", 1)
    }}
    let mut cos_ok: u64 = 0
    if lib_h != 0 {{
      let cos_fp = Ffi.dlsym(lib_h, "cos")
      if cos_fp != 0 {{
        let v = Ffi.call1_f64(cos_fp, 0.0)
        if v > 0.999 && v < 1.001 {{
          cos_ok = 1
        }}
      }}
      let _ = Ffi.dlclose(lib_h)
    }}

    // C. Real POSIX TCP loopback socket + `kqueue` (macOS) / `epoll` (Linux) + `poll` + read/write
    let lfd = tcp_listen_loopback(0)
    let port = tcp_local_port(lfd)
    let ev_fd = event_loop_create()
    let _ = event_loop_add_read(ev_fd, lfd)

    let cfd = tcp_connect_loopback(port)
    let ev_ready = event_loop_wait_one(ev_fd, 2000)
    let sfd = tcp_accept(lfd)

    let w1 = fd_write_slice(cfd, "ping_from_flint")
    let pr1 = fd_poll_readable(sfd, 2000)
    let mut srv_buf = BufU8::new()
    let r1 = fd_read_into(sfd, inout srv_buf, 64)

    let w2 = fd_write_slice(sfd, "pong_from_flint")
    let pr2 = fd_poll_readable(cfd, 2000)
    let mut cli_buf = BufU8::new()
    let r2 = fd_read_into(cfd, inout cli_buf, 64)

    let mut net_ok: u64 = 0
    if port > 0 && ev_ready >= 1 && pr1 >= 1 && pr2 >= 1 && w1 == 15 && r1 == 15 && w2 == 15 && r2 == 15 {{
      if slice_eq(srv_buf.as_slice(), "ping_from_flint") && slice_eq(cli_buf.as_slice(), "pong_from_flint") {{
        net_ok = 1
      }}
    }}
    srv_buf.free()
    cli_buf.free()
    let _ = fd_close(cfd)
    let _ = fd_close(sfd)
    let _ = fd_close(ev_fd)
    let _ = fd_close(lfd)

    // D. Real POSIX pthread Mutex + CondVar lifecycle
    let mut mtx = mutex_new()
    let mut cv = condvar_new()
    let lrc = mutex_lock(inout mtx)
    let src1 = condvar_signal(inout cv)
    let brc = condvar_broadcast(inout cv)
    let urc = mutex_unlock(inout mtx)
    condvar_free(move cv)
    mutex_free(move mtx)
    let mut thr_ok: u64 = 0
    if lrc == 0 && src1 == 0 && brc == 0 && urc == 0 {{
      thr_ok = 1
    }}

    slen * 1000 + cos_ok * 100 + net_ok * 10 + thr_ok
  }}
}}
"#,
        net = net_path.display(),
        thread = thread_path.display(),
        bytes = bytes_path.display(),
    );
    std::fs::write(&src_path, &src).unwrap();

    let prog = load_program(&src_path, None).expect("load p2_1");
    let _ = std::fs::remove_file(&src_path);
    let chk = check(&prog).expect("check p2_1");
    assert_eq!(chk.unsafe_blocks, 0, "P2-1 POSIX net/thread/ffi must have 0 Unsafe blocks");
    let ssa = lower_to_ssa(&prog, &chk, 1).expect("ssa p2_1");

    // 2a. Run live on macOS ARM64 (`kqueue` + TCP loopback + `libSystem.B.dylib` `cos` + pthread mutex/condvar)
    let arm = compile_ssa_arm64(&ssa, "p2_1_arm64").expect("arm64 p2_1");
    let arm_bin = tmp.join(format!("flint_e2e_p2_1_arm64_{}", std::process::id()));
    std::fs::write(&arm_bin, &arm.binary).unwrap();
    std::fs::set_permissions(&arm_bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    let arm_out = Command::new(&arm_bin).output().expect("run arm64 p2_1");
    let _ = std::fs::remove_file(&arm_bin);
    assert!(arm_out.status.success(), "arm64 p2_1 failed: {:?}", arm_out.status);
    assert_eq!(
        String::from_utf8_lossy(&arm_out.stdout).trim(),
        "11111",
        "macOS ARM64 P2-1 FFI/TCP/kqueue/pthread check failed!"
    );

    // 2b. Run live on Linux x86-64 (`epoll` + TCP loopback + `libm.so.6` `cos` + pthread mutex/condvar)
    let x64 = flint_x86_64::compile_ssa_x86_64(&ssa).expect("x64 p2_1");
    if Command::new("docker")
        .args(["info", "--format", "{{.ServerVersion}}"])
        .output()
        .is_ok_and(|o| o.status.success())
    {
        let xdir = tmp.join(format!("flint_e2e_p2_1_x64_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&xdir);
        std::fs::create_dir_all(&xdir).unwrap();
        let xbin = xdir.join("p2_1");
        std::fs::write(&xbin, &x64.binary).unwrap();
        std::fs::set_permissions(&xbin, std::fs::Permissions::from_mode(0o755)).unwrap();
        let xout = Command::new("docker")
            .args([
                "run",
                "--rm",
                "--platform",
                "linux/amd64",
                "-v",
                &format!("{}:/work:ro", xdir.display()),
                "debian:bookworm-slim",
                "/work/p2_1",
            ])
            .output()
            .expect("run docker x64 p2_1");
        let _ = std::fs::remove_dir_all(&xdir);
        assert!(
            xout.status.success(),
            "Linux x86-64 p2_1 failed: {}",
            String::from_utf8_lossy(&xout.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&xout.stdout).trim(),
            "11111",
            "Linux x86-64 P2-1 FFI/TCP/epoll/pthread check failed!"
        );
    }
}

#[test]
fn x86_64_elf_symtab_and_profiler_parity_e2e() {
    let flint_bin = env!("CARGO_BIN_EXE_flint");
    let repo_root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let fk_path = repo_root.join("benchmarks/blood_suite/clbg_fannkuch.fl");
    let dir = std::env::temp_dir().join(format!("flint_e2e_p2_2_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let elf_path = dir.join("fannkuch_x64");

    // 1. Build Linux x86-64 executable and verify full `.symtab`/`.strtab` function symbols via `objdump -t -d`!
    let b_out = Command::new(flint_bin)
        .args([
            "build",
            "--no-cache",
            "--target",
            "x86_64-linux",
            fk_path.to_str().unwrap(),
            "-o",
            elf_path.to_str().unwrap(),
        ])
        .output()
        .expect("build x64 fannkuch");
    assert!(
        b_out.status.success(),
        "x64 build failed: {}",
        String::from_utf8_lossy(&b_out.stderr)
    );

    let sym_out = Command::new("/usr/bin/objdump")
        .args(["-t", elf_path.to_str().unwrap()])
        .output()
        .expect("objdump -t");
    assert!(sym_out.status.success());
    let syms = String::from_utf8_lossy(&sym_out.stdout);
    assert!(syms.contains("_start"), "missing `_start` in ELF64 .symtab:\n{syms}");
    assert!(syms.contains("main"), "missing `main` in ELF64 .symtab:\n{syms}");
    assert!(syms.contains("fannkuch"), "missing `fannkuch` in ELF64 .symtab:\n{syms}");

    let dis_out = Command::new("/usr/bin/objdump")
        .args(["-d", "--arch-name=x86-64", elf_path.to_str().unwrap()])
        .output()
        .expect("objdump -d");
    assert!(dis_out.status.success());
    let dis = String::from_utf8_lossy(&dis_out.stdout);
    assert!(
        dis.contains("<fannkuch_kernel>:") && dis.contains("<_start>:"),
        "expected symbolic function headers in `objdump -d`:\n{}",
        &dis[..dis.len().min(1200)]
    );

    // 2. Verify `flint explain --perf --target x86_64-linux` reports x86-64 frame, regs, spills, and bounds!
    let perf_out = Command::new(flint_bin)
        .args([
            "explain",
            "--perf",
            "--target",
            "x86_64-linux",
            fk_path.to_str().unwrap(),
            "fannkuch_kernel",
        ])
        .output()
        .expect("explain --perf x86_64-linux");
    assert!(
        perf_out.status.success(),
        "explain --perf x64 failed: {}",
        String::from_utf8_lossy(&perf_out.stderr)
    );
    let perf_txt = String::from_utf8_lossy(&perf_out.stdout);
    assert!(
        perf_txt.contains("[x86_64-linux]")
            && perf_txt.contains("fannkuch")
            && perf_txt.contains("B frame")
            && perf_txt.contains("B code")
            && (perf_txt.contains("rbx") || perf_txt.contains("r12") || perf_txt.contains("callee-saved")),
        "unexpected explain --perf x86_64-linux output:\n{perf_txt}"
    );

    // 3. Verify `flint profile --target x86_64-linux` executes live and prints causal x86-64 diagnostics!
    let prof_out = Command::new(flint_bin)
        .args([
            "profile",
            "--target",
            "x86_64-linux",
            fk_path.to_str().unwrap(),
        ])
        .output()
        .expect("profile x86_64-linux");
    assert!(
        prof_out.status.success(),
        "profile x64 failed: {}",
        String::from_utf8_lossy(&prof_out.stderr)
    );
    let prof_txt = String::from_utf8_lossy(&prof_out.stdout);
    assert!(
        prof_txt.contains("Flint Profile [x86_64-linux]")
            && prof_txt.contains("ELF64 .symtab fns")
            && prof_txt.contains("fannkuch"),
        "unexpected profile x86_64-linux output:\n{prof_txt}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn portable_simd_target_and_cpuid_e2e() {
    let dir = std::env::temp_dir().join(format!("flint_e2e_psimd_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let src_path = dir.join("portable_simd.fl");

    // One single source file exercising:
    //  1. Portable `u8xN` (`lanes()`, `splat`, `load`, `store`, `add`, `avg`, `or`, `any_nonzero`, `count_eq`, `eq_mask`)
    //  2. Portable `f32xN` and `f64xN` (`lanes()`, `splat`, `load`, `store`, `fma`, `hsum`) with Tier-1 static bounds proofs
    //  3. Compile-time `Target.is_x86_64()` dead-branch pruning + runtime `Cpu.has_avx512()` / `Cpu.has_avx2()` dispatch
    //     calling explicit `f32x16` / `u8x64` without failing ARM64 or WASM32 codegen!
    let src = r#"
fn x64_avx512_only_dot(a: Slice<f32>, b: Slice<f32>) -> f32 {
  let mut acc = f32x16::splat(0.0)
  let mut i: usize = 0
  while i + 16 <= a.len && i + 16 <= b.len {
    acc = acc.fma(f32x16::load(a, i), f32x16::load(b, i))
    i = i + 16
  }
  acc.hsum()
}

fn x64_avx2_only_dot(a: Slice<f32>, b: Slice<f32>) -> f32 {
  let mut acc = f32x8::splat(0.0)
  let mut i: usize = 0
  while i + 8 <= a.len && i + 8 <= b.len {
    acc = acc.fma(f32x8::load(a, i), f32x8::load(b, i))
    i = i + 8
  }
  acc.hsum()
}

fn portable_dot_f32(a: Slice<f32>, b: Slice<f32>) -> f32 {
  let lanes = f32xN::lanes()
  let step = 2 * lanes
  let mut acc0 = f32xN::splat(0.0)
  let mut acc1 = f32xN::splat(0.0)
  let mut i: usize = 0
  while i + step <= a.len && i + step <= b.len {
    acc0 = acc0.fma(f32xN::load(a, i), f32xN::load(b, i))
    acc1 = acc1.fma(f32xN::load(a, i + lanes), f32xN::load(b, i + lanes))
    i = i + step
  }
  acc0.add(acc1).hsum()
}

fn portable_dot_f64(a: Slice<f64>, b: Slice<f64>) -> f64 {
  let lanes = f64xN::lanes()
  let mut acc = f64xN::splat(0.0)
  let mut i: usize = 0
  while i + lanes <= a.len && i + lanes <= b.len {
    acc = acc.fma(f64xN::load(a, i), f64xN::load(b, i))
    i = i + lanes
  }
  acc.hsum()
}

fn dispatch_dot_f32(a: Slice<f32>, b: Slice<f32>) -> f32 {
  if Target.is_x86_64() && Cpu.has_avx512() {
    return x64_avx512_only_dot(a, b)
  }
  if Target.is_x86_64() && Cpu.has_avx2() {
    return x64_avx2_only_dot(a, b)
  }
  portable_dot_f32(a, b)
}

@export
fn run_portable_simd() -> u64 with { Alloc } {
  let mut a32 = BufF32::zeros(64)
  let mut b32 = BufF32::zeros(64)
  let mut a64 = BufF64::zeros(64)
  let mut b64 = BufF64::zeros(64)
  let mut u1 = BufU8::zeros(64)
  let mut u2 = BufU8::zeros(64)
  let mut uout = BufU8::zeros(64)
  for i in 0..64 {
    if i < a32.len && i < b32.len {
      a32[i] = ((i & 7) + 1) as f32
      b32[i] = 2.0f32
    }
    if i < a64.len && i < b64.len {
      a64[i] = ((i & 7) + 1) as f64
      b64[i] = 3.0
    }
    if i < u1.len && i < u2.len {
      u1[i] = (i & 15) as u8
      u2[i] = ((i + 3) & 15) as u8
    }
  }
  let d32 = portable_dot_f32(a32.as_slice(), b32.as_slice()) as u64
  let d32_disp = dispatch_dot_f32(a32.as_slice(), b32.as_slice()) as u64
  let d64 = portable_dot_f64(a64.as_slice(), b64.as_slice()) as u64

  let ul = u8xN::lanes()
  let mut eq_cnt: u64 = 0
  let mut mask_bits: u64 = 0
  let mut any_nz: u64 = 0
  let mut j: usize = 0
  let v3 = u8xN::splat(3)
  let s1 = u1.as_slice()
  let s2 = u2.as_slice()
  while j + ul <= s1.len && j + ul <= s2.len && j + ul <= uout.len {
    let x = u8xN::load(s1, j)
    let y = u8xN::load(s2, j)
    eq_cnt = eq_cnt + x.count_eq(v3)
    if x.eq_mask(v3) != 0 {
      mask_bits = mask_bits + 1
    }
    let z = x.avg(y).or(x.add(y))
    if z.any_nonzero() {
      any_nz = any_nz + 1
    }
    z.store(inout uout, j)
    j = j + ul
  }
  let mut out_sum: u64 = 0
  for k in 0..uout.len {
    out_sum = out_sum + (uout[k] as u64)
  }

  a32.free()
  b32.free()
  a64.free()
  b64.free()
  u1.free()
  u2.free()
  uout.free()

  // d32 = 8 * (1+2+3+4+5+6+7+8) * 2 = 576
  // d32_disp = 576
  // d64 = 8 * 36 * 3 = 864
  // eq_cnt = 4 (i = 3, 19, 35, 51)
  // mask_bits = 64 / ul (every chunk contains one 3), normalize by multiplying by ul -> always 64!
  // any_nz * ul -> always 64!
  d32 * 1000000 + d32_disp * 1000 + d64 + eq_cnt * 1000000000 + (mask_bits * ul) + (any_nz * ul) + out_sum
}

fn main() -> u64 with { Alloc } {
  run_portable_simd()
}
"#;
    std::fs::write(&src_path, src).unwrap();
    let flint_bin = env!("CARGO_BIN_EXE_flint");

    // 1. ARM64 native build + live execution (proves `if Target.is_x86_64() && Cpu.has_avx512()` dead-pruned!)
    let arm_bin = dir.join("psimd_arm64");
    let b_arm = Command::new(flint_bin)
        .args(["build", "--no-cache", src_path.to_str().unwrap(), "-o", arm_bin.to_str().unwrap()])
        .output()
        .expect("build arm64 psimd");
    assert!(
        b_arm.status.success(),
        "arm64 psimd build failed:\n{}",
        String::from_utf8_lossy(&b_arm.stderr)
    );
    let arm_out = Command::new(&arm_bin).output().expect("run arm64 psimd");
    assert!(arm_out.status.success());
    let arm_val = String::from_utf8_lossy(&arm_out.stdout).trim().to_string();
    assert!(!arm_val.is_empty());

    // 2. WASM32 SIMD128 build + live Node.js execution (exact parity with ARM64!)
    let wasm_out = dir.join("psimd.wasm");
    let b_wasm = Command::new(flint_bin)
        .args([
            "build",
            "--no-cache",
            "--target",
            "wasm32",
            src_path.to_str().unwrap(),
            "-o",
            wasm_out.to_str().unwrap(),
        ])
        .output()
        .expect("build wasm32 psimd");
    assert!(
        b_wasm.status.success(),
        "wasm32 psimd build failed:\n{}",
        String::from_utf8_lossy(&b_wasm.stderr)
    );
    if Command::new("node").arg("--version").output().is_ok_and(|o| o.status.success()) {
        let js = format!(
            "const fs=require('fs'); WebAssembly.instantiate(fs.readFileSync({:?})).then(({{instance}})=>console.log(instance.exports.run_portable_simd().toString()));",
            wasm_out.to_str().unwrap()
        );
        let n_out = Command::new("node").args(["-e", &js]).output().expect("run node psimd");
        assert!(n_out.status.success(), "node psimd failed: {}", String::from_utf8_lossy(&n_out.stderr));
        assert_eq!(
            String::from_utf8_lossy(&n_out.stdout).trim(),
            arm_val,
            "WASM32 portable SIMD result diverged from ARM64!"
        );
    }

    // 3. Linux x86-64 builds across ALL 3 SIMD levels: SSE2 (128), AVX2 (256), AVX-512 (512)!
    for simd in ["sse2", "avx2", "avx512"] {
        let elf = dir.join(format!("psimd_{simd}.elf"));
        let b_x64 = Command::new(flint_bin)
            .args([
                "build",
                "--no-cache",
                "--target",
                "x86_64-linux",
                "--simd",
                simd,
                src_path.to_str().unwrap(),
                "-o",
                elf.to_str().unwrap(),
            ])
            .output()
            .expect("build x64 psimd");
        assert!(
            b_x64.status.success(),
            "x86_64-linux --simd {simd} build failed:\n{}",
            String::from_utf8_lossy(&b_x64.stderr)
        );
    }

    // 4. Live execution of SSE2 + AVX2 ELF64 (including runtime CPUID dispatch!) on Docker linux/amd64
    if Command::new("docker")
        .args(["info", "--format", "{{.ServerVersion}}"])
        .output()
        .is_ok_and(|o| o.status.success())
    {
        for simd in ["sse2", "avx2"] {
            let xout = Command::new("docker")
                .args([
                    "run",
                    "--rm",
                    "--platform",
                    "linux/amd64",
                    "-v",
                    &format!("{}:/work:ro", dir.display()),
                    "debian:bookworm-slim",
                    &format!("/work/psimd_{simd}.elf"),
                ])
                .output()
                .expect("run docker psimd");
            assert!(
                xout.status.success(),
                "Linux x86-64 --simd {simd} failed: {}",
                String::from_utf8_lossy(&xout.stderr)
            );
            assert_eq!(
                String::from_utf8_lossy(&xout.stdout).trim(),
                arm_val,
                "Linux x86-64 --simd {simd} diverged from ARM64!"
            );
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn verified_safetensors_and_binary_search_varint_prove_and_run_cross_target() {
    let cases = [
        ("examples/verified_safetensors_validator.fl", 7usize, 4usize),
        ("examples/verified_binary_search_varint.fl", 12usize, 16usize),
    ];
    let tmp = std::env::temp_dir();
    let bin = env!("CARGO_BIN_EXE_flint");

    for (rel, min_records, min_static_bounds) in cases {
        let path = repo_root().join(rel);
        let prog = load_program(&path, Some(&repo_root().join("std")))
            .unwrap_or_else(|e| panic!("load {rel}: {e:?}"));
        let checked = check(&prog).unwrap_or_else(|e| panic!("check {rel}: {e:?}"));
        assert_eq!(
            checked.runtime_guarded_bounds, 0,
            "{rel} must have 0 runtime-guarded bounds checks!"
        );
        assert_eq!(checked.unsafe_blocks, 0, "{rel} must have 0 Unsafe blocks!");
        assert!(
            checked.proven_bounds_checks >= min_static_bounds,
            "{rel} expected >= {min_static_bounds} static bounds proofs, got {}",
            checked.proven_bounds_checks
        );

        let report = verify_program(&prog, None)
            .unwrap_or_else(|e| panic!("verify {rel}: {e:?}"));
        assert_eq!(report.sorry_count, 0, "{rel} must have 0 sorry axioms!");
        assert!(
            report.records.len() >= min_records,
            "{rel} expected >= {min_records} verified items, got {}",
            report.records.len()
        );

        // 1. CLI `flint explain --proof` audit output
        let exp = Command::new(bin)
            .args(["explain", "--proof", path.to_str().unwrap()])
            .output()
            .expect("flint explain --proof");
        assert!(
            exp.status.success(),
            "explain --proof {rel} failed: {}",
            String::from_utf8_lossy(&exp.stderr)
        );
        let cert_out = String::from_utf8_lossy(&exp.stdout);
        assert!(cert_out.contains("[theorem]") || cert_out.contains("[lemma]"), "{cert_out}");
        assert!(cert_out.contains("[fn]"), "{cert_out}");
        assert!(cert_out.contains("invariant:"), "{cert_out}");
        assert!(cert_out.contains("decreases:"), "{cert_out}");
        assert!(cert_out.contains("[QED]"), "{cert_out}");
        assert!(
            cert_out.contains("Axioms / Unchecked: 0 sorry, 0 Unsafe, 0 @trusted"),
            "missing zero-axiom footer:\n{cert_out}"
        );

        // 2. Compile & execute on native ARM64
        let ssa = lower_to_ssa_with_tests(&prog, &checked, 1)
            .unwrap_or_else(|e| panic!("lower {rel}: {e}"));
        let stem = path.file_stem().unwrap().to_str().unwrap();
        let arm_art = compile_ssa_arm64(&ssa, stem).expect("arm64");
        let arm_bin = tmp.join(format!("flint_e2e_{stem}_arm64"));
        std::fs::write(&arm_bin, &arm_art.binary).unwrap();
        std::fs::set_permissions(&arm_bin, std::fs::Permissions::from_mode(0o755)).unwrap();
        let out = Command::new(&arm_bin).output().expect("run arm64");
        let _ = std::fs::remove_file(&arm_bin);
        assert!(out.status.success(), "{rel} arm64 failed: {:?}", out.status);
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "1", "{rel} arm64 test failed");

        // 3. Compile & execute on WASM32 (Node V8)
        let wasm_art = compile_wasm(&ssa).expect("wasm32");
        let wasm_p = tmp.join(format!("flint_e2e_{stem}.wasm"));
        let js_p = tmp.join(format!("flint_e2e_{stem}.mjs"));
        std::fs::write(&wasm_p, &wasm_art.wasm).unwrap();
        let js = format!(
            "import fs from 'node:fs';\nconst {{ instance }} = await WebAssembly.instantiate(fs.readFileSync({:?}));\nconsole.log(instance.exports.main().toString());\n",
            wasm_p.to_str().unwrap()
        );
        std::fs::write(&js_p, js).unwrap();
        let wout = Command::new("node").arg(&js_p).output().expect("run wasm32");
        let _ = std::fs::remove_file(&wasm_p);
        let _ = std::fs::remove_file(&js_p);
        assert!(
            wout.status.success(),
            "{rel} wasm32 failed: {}",
            String::from_utf8_lossy(&wout.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&wout.stdout).trim(), "1", "{rel} wasm32 test failed");

        // 4. Compile to Linux x86-64 ELF64 (and execute if on Linux x86-64)
        let x64_art = compile_ssa_x86_64(&ssa).unwrap_or_else(|e| panic!("x86_64 {rel}: {e}"));
        assert!(
            x64_art.binary.len() > 64 && &x64_art.binary[0..4] == b"\x7fELF",
            "{rel} did not emit valid ELF64"
        );
        if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            let elf_p = tmp.join(format!("flint_e2e_{stem}_x64"));
            std::fs::write(&elf_p, &x64_art.binary).unwrap();
            std::fs::set_permissions(&elf_p, std::fs::Permissions::from_mode(0o755)).unwrap();
            let xout = Command::new(&elf_p).output().expect("run x86_64");
            let _ = std::fs::remove_file(&elf_p);
            assert!(xout.status.success(), "{rel} x86_64 failed: {:?}", xout.status);
            assert_eq!(String::from_utf8_lossy(&xout.stdout).trim(), "1");
        }
    }

    // 5. Verify `sorry` is strictly rejected by default and explicitly audited under `--allow-sorry`
    let sorry_file = tmp.join("flint_e2e_wip_sorry.fl");
    std::fs::write(
        &sorry_file,
        "theorem wip(x: u64) ensures x == x + 1 { sorry }\n",
    )
    .unwrap();
    let rej = Command::new(bin)
        .args(["explain", "--proof", sorry_file.to_str().unwrap()])
        .output()
        .expect("explain sorry default");
    assert!(!rej.status.success(), "default `flint explain --proof` MUST reject `sorry`!");
    let rej_err = String::from_utf8_lossy(&rej.stderr);
    assert!(rej_err.contains("F402"), "expected F402 error for `sorry`, got:\n{rej_err}");

    let aud = Command::new(bin)
        .args(["explain", "--proof", "--allow-sorry", sorry_file.to_str().unwrap()])
        .output()
        .expect("explain sorry audit");
    let _ = std::fs::remove_file(&sorry_file);
    assert!(aud.status.success(), "--allow-sorry audit failed: {}", String::from_utf8_lossy(&aud.stderr));
    let aud_out = String::from_utf8_lossy(&aud.stdout);
    assert!(
        aud_out.contains("Axioms / Unchecked: 1 sorry, 0 Unsafe, 0 @trusted"),
        "expected `1 sorry` in audit footer:\n{aud_out}"
    );
}
